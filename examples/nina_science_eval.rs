//! Native science evaluation around the `nina_arc_choice` readout.
//!
//! ```text
//! nina_science_eval prepare --cases dev.jsonl --config student-config.json \
//!     --threads 12 --layouts all-positions --controls --out-dir run/dev
//! RAYON_NUM_THREADS=12 MATMUL_NUM_THREADS=12 nina_arc_choice --config student-config.json \
//!     --checkpoint student.mpk < run/dev/readout-input.json > run/dev/logits.json
//! nina_science_eval analyze --plan run/dev/plan.json --logits run/dev/logits.json --out run/dev/report.json
//! ```
//!
//! `analyze` and both audits read saved files only; they never load a model.
//! See `docs/Training-Guide.md`, "Native research controls".

/// The allocator `dblocks` installs, so a seeded run of this example
/// computes the same bits in every process: without it the CPU backend's
/// reciprocal depends on where each buffer happens to be allocated (see
/// [`diffusionblocks::experiment::run::SimdAlignedAllocator`]).
#[global_allocator]
static ALLOCATOR: diffusionblocks::experiment::run::SimdAlignedAllocator =
    diffusionblocks::experiment::run::SimdAlignedAllocator;

use std::path::{Path, PathBuf};

use anyhow::{ensure, Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use diffusionblocks::nina::science::{
    self,
    audit::{self, DataAuditOptions, OverlapThresholds},
    AnalyzeOptions, JournalChunk, LayoutSet, PrepareOptions, Provenance, RuntimePins,
    ScienceJournal, SciencePlan, ScoredSplit, Variant,
};
use serde_json::{json, Value};

#[derive(Parser)]
#[command(
    about = "Native science evaluation: canonical and all-position letter scoring, question controls, \
             calibrated abstention, paired statistics, comparators and split audits"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Render the readout input (`readout-input.json`) and the run contract (`plan.json`).
    Prepare(PrepareArgs),
    /// Append one chunk of readout output to a resumable, contract-checked journal.
    Journal(JournalArgs),
    /// Score saved readout values offline (no model load).
    Analyze(Box<AnalyzeArgs>),
    /// Paired comparison of two saved prediction reports on the same cases.
    Compare(CompareArgs),
    /// Cross-split duplicate audit: exact, normalized stem, near-lexical and source identity.
    AuditSplits(AuditSplitsArgs),
    /// Training-data audit: gold-position skew gate, families and exposure, domain and length coverage.
    AuditData(AuditDataArgs),
}

#[derive(Clone, Copy, ValueEnum)]
enum Layouts {
    /// The canonical order and its reverse (the historical protocol).
    Canonical,
    /// Every cyclic rotation plus the reverse.
    AllPositions,
}

#[derive(clap::Args)]
struct PrepareArgs {
    /// JSONL cases: `id`, `question`, `options`, `correct`, optional `source`.
    #[arg(long)]
    cases: PathBuf,
    /// Directory for `plan.json` and `readout-input.json`.
    #[arg(long)]
    out_dir: PathBuf,
    /// Student config; supplies the byte context and the config pin.
    #[arg(long)]
    config: Option<PathBuf>,
    /// Byte context (overrides --config; 256 when neither is given).
    #[arg(long)]
    context: Option<usize>,
    /// Option layouts. Unset: the layouts of the plan already in
    /// `--out-dir` (a resume keeps its contract), else the quality
    /// profile's (`all-positions` under `q1`, which adds the debiased score
    /// and leaves the canonical score unchanged; `canonical` under `legacy`).
    #[arg(long, value_enum)]
    layouts: Option<Layouts>,
    /// Also score the blank- and swapped-question controls. Unset: as the
    /// existing plan, else the profile (on under `q1`); `--controls false`
    /// turns them off.
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    controls: Option<bool>,
    /// Quality profile for a new plan (`legacy` or `q1`, the default).
    #[arg(long, value_enum)]
    profile: Option<diffusionblocks::defaults::QualityProfile>,
    /// Ask the readout for full-vocabulary letter log-probabilities.
    #[arg(long)]
    log_probs: bool,
    /// Readout thread count (`RAYON_NUM_THREADS` and `MATMUL_NUM_THREADS`).
    #[arg(long)]
    threads: usize,
    /// `science-model.json`-style pins (`checkpoint_sha256`, `binary_sha256`, `config_sha256`).
    #[arg(long)]
    model_manifest: Option<PathBuf>,
    #[arg(long)]
    readout_sha256: Option<String>,
    #[arg(long)]
    checkpoint_sha256: Option<String>,
}

#[derive(clap::Args)]
struct JournalArgs {
    #[arg(long)]
    plan: PathBuf,
    #[arg(long)]
    journal: PathBuf,
    /// First plan row of this chunk.
    #[arg(long)]
    start: usize,
    /// Readout output for the chunk (a JSON array of value arrays).
    #[arg(long)]
    logits: PathBuf,
    /// Thread count the chunk was scored with.
    #[arg(long)]
    threads: usize,
    #[arg(long)]
    model_manifest: Option<PathBuf>,
    #[arg(long)]
    readout_sha256: Option<String>,
    #[arg(long)]
    checkpoint_sha256: Option<String>,
}

#[derive(clap::Args)]
struct AnalyzeArgs {
    /// Native plan; pair with --logits or --journal.
    #[arg(long)]
    plan: Option<PathBuf>,
    #[arg(long)]
    logits: Option<PathBuf>,
    #[arg(long)]
    journal: Option<PathBuf>,
    /// A probe file (`layout_probe.py` output or a native --write-probe file).
    #[arg(long, conflicts_with_all = ["plan", "logits", "journal"])]
    probe: Option<PathBuf>,
    /// Context used to recompute truncation for probes.
    #[arg(long, default_value_t = 256)]
    context: usize,
    /// Development split for calibration: a plan (with --fit-logits) ...
    #[arg(long)]
    fit_plan: Option<PathBuf>,
    #[arg(long)]
    fit_logits: Option<PathBuf>,
    /// ... or a probe file.
    #[arg(long, conflicts_with_all = ["fit_plan", "fit_logits"])]
    fit_probe: Option<PathBuf>,
    /// Incumbent report with `predictions: [{id, choice}]`.
    #[arg(long)]
    incumbent: Option<PathBuf>,
    /// Training cases (JSONL) for the prespecified position comparator.
    #[arg(long)]
    train: Option<PathBuf>,
    /// Probe whose real-question rows supply a non-hindsight letter prior.
    #[arg(long)]
    prior_probe: Option<PathBuf>,
    /// Utility cost of a wrong answer when fitting the abstention threshold.
    #[arg(long, default_value_t = 1.0)]
    wrong_penalty: f64,
    /// Name of the answer provider for attribution.
    #[arg(long)]
    provider: Option<String>,
    #[arg(long)]
    model_manifest: Option<PathBuf>,
    /// Report path (stdout when absent).
    #[arg(long)]
    out: Option<PathBuf>,
    /// Also write the joined split in probe format.
    #[arg(long)]
    write_probe: Option<PathBuf>,
}

#[derive(clap::Args)]
struct CompareArgs {
    /// JSONL cases both reports answered.
    #[arg(long)]
    cases: PathBuf,
    /// Report with `predictions: [{id, choice}]`.
    #[arg(long)]
    challenger: PathBuf,
    #[arg(long)]
    incumbent: PathBuf,
    /// Context for the truncation strata.
    #[arg(long, default_value_t = 256)]
    context: usize,
    #[arg(long)]
    out: Option<PathBuf>,
}

#[derive(clap::Args)]
struct AuditSplitsArgs {
    #[arg(long)]
    train: PathBuf,
    #[arg(long)]
    eval: PathBuf,
    #[arg(long, default_value_t = 0.5)]
    jaccard: f64,
    #[arg(long, default_value_t = 0.85)]
    edit: f64,
    #[arg(long)]
    out: Option<PathBuf>,
    /// Exit with an error when any group crosses the split. Unset, the
    /// quality profile decides (on under `q1`, off under `legacy`); the
    /// report is written either way.
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    fail_on_overlap: Option<bool>,
    /// Quality profile (`legacy` or `q1`, the default).
    #[arg(long, value_enum)]
    profile: Option<diffusionblocks::defaults::QualityProfile>,
}

#[derive(clap::Args)]
struct AuditDataArgs {
    #[arg(long)]
    records: PathBuf,
    #[arg(long, default_value_t = 256)]
    context: usize,
    #[arg(long, default_value_t = 1.25)]
    max_share_ratio: f64,
    #[arg(long, default_value_t = 0.01)]
    alpha: f64,
    /// Comma-separated length-bucket upper bounds.
    #[arg(long, default_value = "128,256,512,1024")]
    buckets: String,
    /// Admit science records whose prompts had to be clipped.
    #[arg(long)]
    keep_clipped: bool,
    #[arg(long)]
    out: Option<PathBuf>,
    /// Exit with an error when a source fails the skew gate. Unset, the
    /// quality profile decides (on under `q1`, off under `legacy`); the
    /// report is written either way.
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    fail_on_skew: Option<bool>,
    /// Quality profile (`legacy` or `q1`, the default).
    #[arg(long, value_enum)]
    profile: Option<diffusionblocks::defaults::QualityProfile>,
}

fn read(path: &Path) -> Result<Vec<u8>> {
    std::fs::read(path).with_context(|| format!("read {}", path.display()))
}

fn scorer_sha256() -> Result<String> {
    science::file_sha256(&std::env::current_exe().context("locate this executable")?)
}

#[derive(Default)]
struct Pins {
    checkpoint: Option<String>,
    readout: Option<String>,
    config: Option<String>,
}

fn manifest_pins(path: Option<&Path>) -> Result<Pins> {
    let Some(path) = path else {
        return Ok(Pins::default());
    };
    let value: Value = serde_json::from_slice(&read(path)?)
        .with_context(|| format!("parse {}", path.display()))?;
    let model = value.get("model").unwrap_or(&value);
    let field = |name: &str| model.get(name).and_then(Value::as_str).map(str::to_owned);
    Ok(Pins {
        checkpoint: field("checkpoint_sha256"),
        readout: field("binary_sha256"),
        config: field("config_sha256"),
    })
}

fn write_output(path: Option<&Path>, value: &Value) -> Result<()> {
    let text = serde_json::to_string_pretty(value)?;
    match path {
        Some(path) => {
            std::fs::write(path, text + "\n").with_context(|| format!("write {}", path.display()))
        }
        None => {
            println!("{text}");
            Ok(())
        }
    }
}

/// The layouts and controls a `prepare` uses: explicit flags first; then the
/// plan already in `out_dir` (resuming it must not change its contract,
/// which `prepare_into` would refuse); then the quality profile's.
fn resolve_protocol(
    out_dir: &Path,
    layouts: Option<Layouts>,
    controls: Option<bool>,
    profile: Option<diffusionblocks::defaults::QualityProfile>,
) -> Result<(LayoutSet, bool)> {
    let plan_path = out_dir.join("plan.json");
    let existing = if plan_path.try_exists()? {
        let plan: SciencePlan = serde_json::from_slice(&read(&plan_path)?)
            .with_context(|| format!("parse {}", plan_path.display()))?;
        Some(plan.contract)
    } else {
        None
    };
    let table =
        diffusionblocks::defaults::defaults(diffusionblocks::defaults::resolve(profile, None)?)
            .science_eval;
    let layouts = match (layouts, &existing) {
        (Some(Layouts::Canonical), _) => LayoutSet::Canonical,
        (Some(Layouts::AllPositions), _) => LayoutSet::AllPositions,
        (None, Some(contract)) => contract.layouts,
        (None, None) if table.layouts == "all-positions" => LayoutSet::AllPositions,
        (None, None) => LayoutSet::Canonical,
    };
    let controls = match (controls, &existing) {
        (Some(controls), _) => controls,
        (None, Some(contract)) => contract.variants.len() > 1,
        (None, None) => table.controls,
    };
    Ok((layouts, controls))
}

/// `--fail-on-overlap` / `--fail-on-skew`: explicit, else the profile's.
fn audit_gate(
    explicit: Option<bool>,
    profile: Option<diffusionblocks::defaults::QualityProfile>,
    pick: fn(&diffusionblocks::defaults::ScienceEvalDefaults) -> bool,
) -> Result<bool> {
    Ok(match explicit {
        Some(explicit) => explicit,
        None => pick(
            &diffusionblocks::defaults::defaults(diffusionblocks::defaults::resolve(
                profile, None,
            )?)
            .science_eval,
        ),
    })
}

fn prepare(args: PrepareArgs) -> Result<()> {
    let bytes = read(&args.cases)?;
    let cases = science::parse_cases(std::str::from_utf8(&bytes).context("cases are not UTF-8")?)?;
    let config_context = match &args.config {
        Some(path) => {
            let config: Value = serde_json::from_slice(&read(path)?)?;
            Some(
                config
                    .get("context")
                    .and_then(Value::as_u64)
                    .context("config has no context")?,
            )
        }
        None => None,
    };
    let context = match (args.context, config_context) {
        (Some(c), _) => c,
        (None, Some(c)) => usize::try_from(c).context("context overflows")?,
        (None, None) => 256,
    };
    let pins = manifest_pins(args.model_manifest.as_deref())?;
    let config_sha256 = match &args.config {
        Some(path) => Some(science::file_sha256(path)?),
        None => pins.config.clone(),
    };
    let (layouts, controls) =
        resolve_protocol(&args.out_dir, args.layouts, args.controls, args.profile)?;
    let options = PrepareOptions {
        context,
        layouts,
        variants: if controls {
            vec![Variant::Real, Variant::Blank, Variant::Swap]
        } else {
            vec![Variant::Real]
        },
        log_probs: args.log_probs,
        threads: args.threads,
        cases_sha256: science::sha256_hex(&bytes),
        scorer_sha256: scorer_sha256()?,
        readout_sha256: args.readout_sha256.or(pins.readout),
        checkpoint_sha256: args.checkpoint_sha256.or(pins.checkpoint),
        config_sha256,
    };
    let (plan, payload) = science::prepare(cases, &options)?;
    let written = science::prepare_into(&args.out_dir, &plan, &payload)?;
    let errors: Vec<&science::CaseRendering> = plan
        .renderings
        .iter()
        .filter(|r| r.error.is_some())
        .collect();
    write_output(
        None,
        &json!({
            "plan": args.out_dir.join("plan.json"),
            "readout_input": args.out_dir.join("readout-input.json"),
            "written": written, "cases": plan.cases.len(), "rows": plan.rows.len(),
            "render_errors": errors, "contract": plan.contract,
        }),
    )
}

fn read_plan(path: &Path) -> Result<(SciencePlan, String)> {
    let bytes = read(path)?;
    let plan =
        serde_json::from_slice(&bytes).with_context(|| format!("parse {}", path.display()))?;
    Ok((plan, science::sha256_hex(&bytes)))
}

fn journal(args: JournalArgs) -> Result<()> {
    let (plan, plan_sha256) = read_plan(&args.plan)?;
    let values: Vec<Vec<serde_json::Number>> = serde_json::from_slice(&read(&args.logits)?)
        .with_context(|| format!("parse {}", args.logits.display()))?;
    let pins = manifest_pins(args.model_manifest.as_deref())?;
    let runtime = RuntimePins {
        threads: args.threads,
        scorer_sha256: scorer_sha256()?,
        readout_sha256: args.readout_sha256.or(pins.readout),
        checkpoint_sha256: args.checkpoint_sha256.or(pins.checkpoint),
    };
    let progress = science::journal_append(
        &args.journal,
        &plan,
        &plan_sha256,
        &runtime,
        JournalChunk {
            start: args.start,
            values,
        },
    )?;
    write_output(None, &serde_json::to_value(progress)?)
}

struct SplitInputs<'a> {
    plan: Option<&'a Path>,
    logits: Option<&'a Path>,
    journal: Option<&'a Path>,
    probe: Option<&'a Path>,
}

fn load_split(inputs: &SplitInputs<'_>, context: usize, base: &Provenance) -> Result<ScoredSplit> {
    let mut provenance = base.clone();
    if let Some(probe) = inputs.probe {
        let bytes = read(probe)?;
        provenance.input_sha256 = Some(science::sha256_hex(&bytes));
        provenance.logits_sha256 = provenance.input_sha256.clone();
        return science::parse_probe(&bytes, context, provenance);
    }
    let plan_path = inputs
        .plan
        .context("pass --probe, or --plan with --logits or --journal")?;
    let (plan, plan_sha256) = read_plan(plan_path)?;
    provenance.input_sha256 = Some(plan_sha256.clone());
    if provenance.provider.is_empty() {
        provenance.provider = "native:nina_arc_choice".to_owned();
    }
    let values: Vec<Vec<serde_json::Number>> = match (inputs.logits, inputs.journal) {
        (Some(path), None) => {
            let bytes = read(path)?;
            provenance.logits_sha256 = Some(science::sha256_hex(&bytes));
            serde_json::from_slice(&bytes).with_context(|| format!("parse {}", path.display()))?
        }
        (None, Some(path)) => {
            let bytes = read(path)?;
            provenance.logits_sha256 = Some(science::sha256_hex(&bytes));
            let journal: ScienceJournal = serde_json::from_slice(&bytes)
                .with_context(|| format!("parse {}", path.display()))?;
            ensure!(
                journal.plan_sha256 == plan_sha256,
                "journal {} belongs to a different plan",
                path.display()
            );
            ensure!(
                journal.contract == plan.contract,
                "journal {} was recorded under a different contract",
                path.display()
            );
            journal.values(&plan)?
        }
        _ => anyhow::bail!("pass exactly one of --logits or --journal with --plan"),
    };
    science::join_plan(&plan, &values, provenance)
}

fn summary(report: &Value) -> Value {
    json!({
        "cases": report["cases"],
        "canonical": report["accuracy"]["canonical"],
        "debiased": report["accuracy"]["debiased"],
        "outer_pair": report["position"]["outer_pair"],
        "conditioning_claim": report["conditioning"]["claim"],
        "selective": {
            "answered": report["calibration"]["answered"],
            "abstained": report["calibration"]["abstained"],
            "selective_accuracy": report["calibration"]["selective_accuracy"],
            "in_sample": report["calibration"]["fit"]["in_sample"],
        },
        "reconciled": report["accounting"]["canonical"]["reconciled"],
    })
}

fn analyze(args: &AnalyzeArgs) -> Result<()> {
    let pins = manifest_pins(args.model_manifest.as_deref())?;
    let base = Provenance {
        provider: args.provider.clone().unwrap_or_default(),
        checkpoint_sha256: pins.checkpoint,
        readout_sha256: pins.readout,
        ..Provenance::default()
    };
    let split = load_split(
        &SplitInputs {
            plan: args.plan.as_deref(),
            logits: args.logits.as_deref(),
            journal: args.journal.as_deref(),
            probe: args.probe.as_deref(),
        },
        args.context,
        &base,
    )?;
    let fit = if args.fit_plan.is_some() || args.fit_probe.is_some() {
        Some(load_split(
            &SplitInputs {
                plan: args.fit_plan.as_deref(),
                logits: args.fit_logits.as_deref(),
                journal: None,
                probe: args.fit_probe.as_deref(),
            },
            args.context,
            &Provenance::default(),
        )?)
    } else {
        None
    };
    if let Some(fit) = &fit {
        let eval_ids: std::collections::BTreeSet<&str> =
            split.cases.iter().map(|c| c.id.as_str()).collect();
        let shared = fit
            .cases
            .iter()
            .filter(|c| eval_ids.contains(c.id.as_str()))
            .count();
        ensure!(
            shared == 0,
            "the calibration split shares {shared} case IDs with the evaluated split"
        );
    }
    let incumbent = args
        .incumbent
        .as_deref()
        .map(|path| science::parse_incumbent(&read(path)?))
        .transpose()?;
    let train = args
        .train
        .as_deref()
        .map(|path| -> Result<_> {
            science::parse_cases(std::str::from_utf8(&read(path)?).context("train is not UTF-8")?)
        })
        .transpose()?;
    let prior = args
        .prior_probe
        .as_deref()
        .map(|path| science::parse_probe(&read(path)?, args.context, Provenance::default()))
        .transpose()?;
    let mut report = science::analyze(
        &split,
        &AnalyzeOptions {
            fit: fit.as_ref(),
            incumbent: incumbent.as_ref(),
            incumbent_name: args.incumbent.as_ref().map(|p| p.display().to_string()),
            train: train.as_deref(),
            prior: prior.as_ref(),
            wrong_penalty: args.wrong_penalty,
        },
    )?;
    report["attribution"]["scorer_sha256"] = json!(scorer_sha256()?);
    if let Some(path) = &args.write_probe {
        std::fs::write(path, serde_json::to_vec(&science::probe_json(&split))?)
            .with_context(|| format!("write {}", path.display()))?;
    }
    match &args.out {
        Some(path) => {
            write_output(Some(path), &report)?;
            write_output(None, &summary(&report))
        }
        None => write_output(None, &report),
    }
}

fn compare(args: &CompareArgs) -> Result<()> {
    let bytes = read(&args.cases)?;
    let cases = science::parse_cases(std::str::from_utf8(&bytes).context("cases are not UTF-8")?)?;
    let mut report = science::compare_predictions(
        &cases,
        &science::parse_incumbent(&read(&args.challenger)?)?,
        &science::parse_incumbent(&read(&args.incumbent)?)?,
        args.context,
    );
    report["inputs"] = json!({
        "cases_sha256": science::sha256_hex(&bytes),
        "challenger": args.challenger, "challenger_sha256": science::file_sha256(&args.challenger)?,
        "incumbent": args.incumbent, "incumbent_sha256": science::file_sha256(&args.incumbent)?,
        "scorer_sha256": scorer_sha256()?,
    });
    write_output(args.out.as_deref(), &report)
}

fn audit_splits(args: &AuditSplitsArgs) -> Result<()> {
    let parse = |path: &Path| -> Result<Vec<audit::AuditRecord>> {
        audit::parse_records(std::str::from_utf8(&read(path)?).context("records are not UTF-8")?)
    };
    let report = audit::split_overlap(
        &parse(&args.train)?,
        &parse(&args.eval)?,
        &OverlapThresholds {
            jaccard: args.jaccard,
            edit: args.edit,
            ..OverlapThresholds::default()
        },
    );
    write_output(args.out.as_deref(), &report)?;
    let fail_on_overlap = audit_gate(args.fail_on_overlap, args.profile, |t| t.fail_on_overlap)?;
    ensure!(
        !fail_on_overlap || report["clean"] == true,
        "{} evaluation records overlap training ({} crossing groups)",
        report["eval_records_flagged"],
        report["crossing_groups"]
    );
    Ok(())
}

fn audit_data(args: &AuditDataArgs) -> Result<()> {
    let records = audit::parse_records(
        std::str::from_utf8(&read(&args.records)?).context("records are not UTF-8")?,
    )?;
    let buckets = args
        .buckets
        .split(',')
        .filter(|s| !s.trim().is_empty())
        .map(|s| {
            s.trim()
                .parse::<usize>()
                .with_context(|| format!("bucket {s:?}"))
        })
        .collect::<Result<Vec<_>>>()?;
    let report = audit::data_audit(
        &records,
        &DataAuditOptions {
            context: args.context,
            max_share_ratio: args.max_share_ratio,
            alpha: args.alpha,
            buckets,
            keep_clipped: args.keep_clipped,
        },
    )?;
    write_output(args.out.as_deref(), &report)?;
    let fail_on_skew = audit_gate(args.fail_on_skew, args.profile, |t| t.fail_on_skew)?;
    ensure!(
        !fail_on_skew || report["target_positions"]["gate_passed"] == true,
        "a source failed the gold-position skew gate"
    );
    Ok(())
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Prepare(args) => prepare(args),
        Command::Journal(args) => journal(args),
        Command::Analyze(args) => analyze(&args),
        Command::Compare(args) => compare(&args),
        Command::AuditSplits(args) => audit_splits(&args),
        Command::AuditData(args) => audit_data(&args),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use diffusionblocks::defaults::QualityProfile;

    fn scratch(label: &str) -> Result<PathBuf> {
        static COUNTER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "nina-science-eval-{label}-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, std::sync::atomic::Ordering::SeqCst)
        ));
        std::fs::create_dir_all(&dir)?;
        Ok(dir)
    }

    #[test]
    fn a_new_plan_takes_the_profile_and_explicit_flags_win() -> Result<()> {
        let dir = scratch("new")?;
        assert_eq!(
            resolve_protocol(&dir, None, None, None)?,
            (LayoutSet::AllPositions, true)
        );
        assert_eq!(
            resolve_protocol(&dir, None, None, Some(QualityProfile::Legacy))?,
            (LayoutSet::Canonical, false),
            "--profile legacy is the historical canonical protocol"
        );
        assert_eq!(
            resolve_protocol(&dir, Some(Layouts::Canonical), Some(false), None)?,
            (LayoutSet::Canonical, false)
        );
        assert!(audit_gate(None, None, |t| t.fail_on_overlap)?);
        assert!(!audit_gate(None, Some(QualityProfile::Legacy), |t| t.fail_on_skew)?);
        assert!(!audit_gate(Some(false), None, |t| t.fail_on_skew)?);
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn a_resumed_plan_keeps_its_recorded_contract() -> Result<()> {
        let dir = scratch("resume")?;
        let cases = science::parse_cases(concat!(
            r#"{"id":"a","question":"Which is a gas?","options":["oxygen","iron","salt","wood"],"correct":0}"#,
            "\n",
            r#"{"id":"b","question":"Which is a metal?","options":["water","copper","glass","air"],"correct":1}"#,
            "\n"
        ))?;
        let options = PrepareOptions {
            context: 256,
            layouts: LayoutSet::Canonical,
            variants: vec![Variant::Real],
            log_probs: false,
            threads: 1,
            cases_sha256: "2".repeat(64),
            scorer_sha256: "1".repeat(64),
            readout_sha256: None,
            checkpoint_sha256: None,
            config_sha256: None,
        };
        let (plan, payload) = science::prepare(cases, &options)?;
        science::prepare_into(&dir, &plan, &payload)?;
        // A canonical plan written before profiles: resuming it with no
        // flags keeps it canonical without controls, whatever the newest
        // profile says, so the contract (and its pinned results) holds.
        assert_eq!(
            resolve_protocol(&dir, None, None, None)?,
            (LayoutSet::Canonical, false)
        );
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }
}
