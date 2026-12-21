//! Data provenance checks for staged downloads, rebuilt corpora, family
//! splits and filter decisions (research-2026 findings D03, D04, D05, D07,
//! R03). Reads and writes files only; never loads a model.
//!
//! ```text
//! data_provenance inventory --plan datasets/manifest.json --root datasets \
//!     --out inventory.json --verified-out verified.json --name staging-2026-11
//! data_provenance require-verified --manifest verified.json --name staging-2026-11 FILE...
//! data_provenance lock --dir corpus --name corpus-v1 --ingest-provenance ingest.json --out corpus.lock.json
//! data_provenance rebuild-check --lock corpus.lock.json --dir rebuilt --require-pinned --out check.json
//! data_provenance family-split --input train=train.jsonl --input validation=validation.jsonl \
//!     --assignments-out assignments.jsonl --report-out family-report.json --decisions-out decisions.jsonl
//! data_provenance decisions-report --decisions dataset/.decisions/*.jsonl --out decisions.json
//! data_provenance review-queue --decisions dataset/.decisions/*.jsonl --per-stratum 20 --seed 2026 --out queue.jsonl
//! data_provenance review-score --queue reviewed.jsonl --out review-score.json
//! ```
//!
//! See `docs/Training-Guide.md`, "Data provenance controls".

/// The allocator `dblocks` installs, so a seeded run of this example
/// computes the same bits in every process: without it the CPU backend's
/// reciprocal depends on where each buffer happens to be allocated (see
/// [`diffusionblocks::experiment::run::SimdAlignedAllocator`]).
#[global_allocator]
static ALLOCATOR: diffusionblocks::experiment::run::SimdAlignedAllocator =
    diffusionblocks::experiment::run::SimdAlignedAllocator;

use std::path::PathBuf;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use diffusionblocks::provenance::{
    family::{family_split, records_from_rows, FamilyOptions},
    inventory::{
        inventory, read_plan, require_verified, verified_subset, InventoryOptions,
        VerifiedRequirement,
    },
    read_jsonl_values,
    rebuild::{check_rebuild, lock_dir, read_lock, LockOptions},
    review::{decision_report, read_decisions, read_queue, review_queue, score_reviewed},
    write_json, write_jsonl,
};
use serde_json::{json, Value};

#[derive(Parser)]
#[command(
    about = "Download inventory, verified manifests, corpus pins, family splits and filter review queues"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Report every plan entry as verified, found, partial, corrupt or absent (D04).
    Inventory(InventoryArgs),
    /// Fail unless every input is listed in the named verified manifest (D04).
    RequireVerified(RequireArgs),
    /// Pin a build: packed digests, approved IDs per source, ingest provenance (D03).
    Lock(LockArgs),
    /// Compare a rebuilt directory with a pin (D03).
    RebuildCheck(RebuildArgs),
    /// Group families before the hash split; record near-duplicate decisions (D05, R03).
    FamilySplit(Box<FamilyArgs>),
    /// Per-source keep/quarantine/reject counts and reasons (D07).
    DecisionsReport(DecisionsArgs),
    /// Seeded, stratified review queue with false-accept fields (D07).
    ReviewQueue(QueueArgs),
    /// False-accept and false-reject estimates from a reviewed queue (D07).
    ReviewScore(ScoreArgs),
}

#[derive(clap::Args)]
struct InventoryArgs {
    #[arg(long)]
    plan: PathBuf,
    /// Directory the plan's paths are relative to.
    #[arg(long)]
    root: PathBuf,
    #[arg(long)]
    out: PathBuf,
    /// Do not compute checksums (present files stay `found`).
    #[arg(long)]
    no_verify: bool,
    /// Do not hash files larger than this many bytes.
    #[arg(long)]
    max_verify_bytes: Option<u64>,
    /// Also write the verified subset manifest here (requires --name).
    #[arg(long, requires = "name")]
    verified_out: Option<PathBuf>,
    /// Name carried by the verified subset manifest.
    #[arg(long)]
    name: Option<String>,
}

#[derive(clap::Args)]
struct RequireArgs {
    #[arg(long)]
    manifest: PathBuf,
    #[arg(long)]
    name: String,
    /// Input files the fit or ingest will read.
    #[arg(required = true)]
    inputs: Vec<PathBuf>,
}

#[derive(clap::Args)]
struct LockArgs {
    #[arg(long)]
    dir: PathBuf,
    #[arg(long)]
    name: String,
    #[arg(long)]
    out: PathBuf,
    /// Provenance written by `cybercorpus/ingest_hf.py --provenance`.
    #[arg(long)]
    ingest_provenance: Option<PathBuf>,
    /// Relative path prefixes to leave out (repeatable).
    #[arg(long)]
    ignore: Vec<String>,
    /// Store ID digests only (no ID lists; diffs then show counts only).
    #[arg(long)]
    no_ids: bool,
}

#[derive(clap::Args)]
struct RebuildArgs {
    #[arg(long)]
    lock: PathBuf,
    #[arg(long)]
    dir: PathBuf,
    #[arg(long)]
    out: PathBuf,
    /// The rebuild's ingest provenance.
    #[arg(long)]
    ingest_provenance: Option<PathBuf>,
    #[arg(long)]
    ignore: Vec<String>,
    /// Fail when the pin's ingest streams an unpinned head revision.
    #[arg(long)]
    require_pinned: bool,
}

#[derive(clap::Args)]
struct FamilyArgs {
    /// `[split=]path.jsonl`, repeatable; the split labels rows without a `split` field.
    #[arg(long, required = true)]
    input: Vec<String>,
    #[arg(long)]
    assignments_out: PathBuf,
    #[arg(long)]
    report_out: PathBuf,
    /// Cross-source near-duplicate and exception decision records.
    #[arg(long)]
    decisions_out: Option<PathBuf>,
    #[arg(long, default_value_t = 15)]
    val_permille: u32,
    #[arg(long, default_value = "")]
    salt: String,
    #[arg(long, default_value_t = 0.5)]
    near_dup_jaccard: f64,
    #[arg(long, default_value_t = 0.3)]
    review_floor: f64,
    #[arg(long, default_value_t = 1000)]
    max_postings: usize,
    #[arg(long, default_value_t = 4)]
    min_template_tokens: usize,
    /// Extra record fields used as family keys (repeatable).
    #[arg(long)]
    group_by: Vec<String>,
    /// Sources held out of training (repeatable).
    #[arg(long)]
    holdout_source: Vec<String>,
    /// JSONL of reviewed `{"a": id, "b": id}` pairs whose direct link is suppressed.
    #[arg(long)]
    exceptions: Option<PathBuf>,
    #[arg(long, default_value_t = 1000)]
    max_decisions_listed: usize,
    /// A signature shared by more than this many records is a task format:
    /// its records link only to same-source records with the same digits
    /// (and through explicit keys), not on the signature or by similarity.
    #[arg(long, default_value_t = FamilyOptions::default().max_template_family)]
    max_template_family: usize,
}

#[derive(clap::Args)]
struct DecisionsArgs {
    #[arg(long, required = true, num_args = 1..)]
    decisions: Vec<PathBuf>,
    #[arg(long)]
    out: PathBuf,
}

#[derive(clap::Args)]
struct QueueArgs {
    #[arg(long, required = true, num_args = 1..)]
    decisions: Vec<PathBuf>,
    #[arg(long, default_value_t = 20)]
    per_stratum: usize,
    #[arg(long, default_value = "2026")]
    seed: String,
    #[arg(long)]
    out: PathBuf,
}

#[derive(clap::Args)]
struct ScoreArgs {
    #[arg(long)]
    queue: PathBuf,
    #[arg(long)]
    out: PathBuf,
}

fn read(path: &PathBuf) -> Result<String> {
    std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))
}

fn read_all_decisions(
    paths: &[PathBuf],
) -> Result<Vec<diffusionblocks::provenance::review::DecisionRecord>> {
    let mut out = Vec::new();
    for path in paths {
        out.extend(read_decisions(&read(path)?).with_context(|| path.display().to_string())?);
    }
    Ok(out)
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Inventory(args) => {
            let (plan, plan_sha256) = read_plan(&args.plan)?;
            let options = InventoryOptions {
                verify: !args.no_verify,
                max_verify_bytes: args.max_verify_bytes,
            };
            let report = inventory(&plan, &args.root, options)?;
            let value = report.to_json(&args.plan.display().to_string(), &plan_sha256);
            write_json(&args.out, &value)?;
            println!("{}", serde_json::to_string_pretty(&value["summary"])?);
            if let (Some(out), Some(name)) = (&args.verified_out, &args.name) {
                let manifest = verified_subset(&report, name, &plan_sha256)?;
                write_json(out, &serde_json::to_value(&manifest)?)?;
                println!(
                    "verified subset {name:?}: {} entries -> {}",
                    manifest.entries.len(),
                    out.display()
                );
            }
        }
        Command::RequireVerified(args) => {
            let requirement = VerifiedRequirement {
                path: args.manifest,
                name: args.name,
            };
            let accepted = require_verified(&requirement, &args.inputs)?;
            println!("{}", serde_json::to_string_pretty(&accepted)?);
        }
        Command::Lock(args) => {
            let options = LockOptions {
                include_ids: !args.no_ids,
                ignore: args.ignore,
            };
            let lock = lock_dir(
                &args.dir,
                &args.name,
                args.ingest_provenance.as_deref(),
                &options,
            )?;
            write_json(&args.out, &serde_json::to_value(&lock)?)?;
            println!(
                "pinned {} files, {} JSONL files{}",
                lock.files.len(),
                lock.approved.len(),
                lock.ingest
                    .as_ref()
                    .map(|i| format!(", {} unpinned ingest spec(s)", i.unpinned.len()))
                    .unwrap_or_default()
            );
        }
        Command::RebuildCheck(args) => {
            let pinned = read_lock(&args.lock)?;
            let options = LockOptions {
                include_ids: pinned
                    .approved
                    .values()
                    .flat_map(|m| m.values())
                    .any(|s| !s.ids.is_empty()),
                ignore: args.ignore,
            };
            let fresh = lock_dir(
                &args.dir,
                &pinned.name,
                args.ingest_provenance.as_deref(),
                &options,
            )?;
            let check = check_rebuild(&pinned, &fresh, args.require_pinned);
            write_json(&args.out, &check)?;
            println!("{}", serde_json::to_string_pretty(&check["problems"])?);
            if check["same"] != json!(true) {
                bail!(
                    "the rebuild differs from {} (see {})",
                    args.lock.display(),
                    args.out.display()
                );
            }
        }
        Command::FamilySplit(args) => {
            let mut exceptions = Vec::new();
            if let Some(path) = &args.exceptions {
                for row in read_jsonl_values(&read(path)?)? {
                    let id = |key: &str| row.get(key).and_then(Value::as_str).map(str::to_owned);
                    match (id("a"), id("b")) {
                        (Some(a), Some(b)) => exceptions.push((a, b)),
                        _ => bail!(
                            "{}: every exception needs string `a` and `b`",
                            path.display()
                        ),
                    }
                }
            }
            let options = FamilyOptions {
                val_permille: args.val_permille,
                salt: args.salt,
                near_dup_jaccard: args.near_dup_jaccard,
                review_floor: args.review_floor,
                max_postings: args.max_postings,
                min_template_tokens: args.min_template_tokens,
                group_by: args.group_by,
                holdout_sources: args.holdout_source,
                exceptions,
                max_decisions_listed: args.max_decisions_listed,
                max_template_family: args.max_template_family,
                ..FamilyOptions::default()
            };
            let mut records = Vec::new();
            let mut inputs = Vec::new();
            for spec in &args.input {
                let (split, path) = match spec.split_once('=') {
                    Some((split, path)) => (Some(split), PathBuf::from(path)),
                    None => (None, PathBuf::from(spec)),
                };
                let text = read(&path)?;
                let rows = read_jsonl_values(&text).with_context(|| path.display().to_string())?;
                inputs.push(
                    json!({"path": path.display().to_string(), "split": split, "rows": rows.len(),
                    "sha256": diffusionblocks::provenance::sha256_hex(text.as_bytes())}),
                );
                records.extend(records_from_rows(&rows, split, &options)?);
            }
            let split = family_split(&records, &options)?;
            let mut report = split.report;
            report["inputs"] = json!(inputs);
            write_jsonl(&args.assignments_out, &split.assignments)?;
            write_json(&args.report_out, &report)?;
            if let Some(out) = &args.decisions_out {
                write_jsonl(out, &split.decisions)?;
            }
            println!(
                "{} records in {} families; {} cross the split; validation strata {}",
                report["records"],
                report["families"],
                report["families_crossing_split"],
                report["validation_strata"]
            );
        }
        Command::DecisionsReport(args) => {
            let report = decision_report(&read_all_decisions(&args.decisions)?);
            write_json(&args.out, &report)?;
            println!("{}", serde_json::to_string_pretty(&report["total"])?);
        }
        Command::ReviewQueue(args) => {
            let queue = review_queue(
                &read_all_decisions(&args.decisions)?,
                args.per_stratum,
                &args.seed,
            );
            write_jsonl(&args.out, &queue)?;
            println!("{} rows -> {}", queue.len(), args.out.display());
        }
        Command::ReviewScore(args) => {
            let score = score_reviewed(&read_queue(&read(&args.queue)?)?)?;
            write_json(&args.out, &score)?;
            println!("{}", serde_json::to_string_pretty(&score["by_source"])?);
        }
    }
    Ok(())
}
