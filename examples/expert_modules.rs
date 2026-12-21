//! Layered expert modules on the command line: export a student into a module
//! directory (one shared base plus one plug-in module per expert, stored
//! layer by layer as sorted safetensors files), import it back bit for bit,
//! compose the base with any subset of experts, list, verify and reindex a
//! directory, size a config, and write the specialists-wave training jobs.
//!
//! ```text
//! expert_modules export  --config student.json --checkpoint student.mpk --out store/
//! expert_modules import  --dir store/ --out imported/
//! expert_modules compose --dir store/ --experts coding/rust,cybersecurity/hardening \
//!                        [--layout full|minimal] --out composed/
//! expert_modules list    --dir store/
//! expert_modules verify  --dir store/ [--roundtrip]
//! expert_modules index   --dir store/
//! expert_modules size    --config student.json
//! expert_modules jobs    --run-dir <run dir> --config student.json
//! expert_modules screen-traces --input rows.jsonl --out verdicts.jsonl [--eval set.jsonl]...
//! expert_modules bpb     --dir store/ --traces validation.jsonl --module field/general \
//!                        --module coding/rust [--max-rows N] [--out result.json]
//! ```
//!
//! Every command prints JSON lines. The format is `diffusionblocks::modules`;
//! the expert-only trainer is `nim_distill_low_memory --train-expert`.
//!
//! `screen-traces` gives one verdict per candidate trace row, applying exactly
//! what the trainer's loader and the specialist pipeline apply: the loader's
//! AntiCheat gate (`LanguageBatch::load` refuses to train when it drops a
//! row), AntiCheat's secret scan and n-gram decontamination against the same
//! eval sets as the teacher pipeline (the compiled-in evalgen catalogue plus
//! `--eval` files). `bpb` measures held-out bits per byte of single-module
//! compositions of a store, so "did the expert help" is one number.

/// The allocator `dblocks` installs, so a seeded run of this example
/// computes the same bits in every process: without it the CPU backend's
/// reciprocal depends on where each buffer happens to be allocated (see
/// [`diffusionblocks::experiment::run::SimdAlignedAllocator`]).
#[global_allocator]
static ALLOCATOR: diffusionblocks::experiment::run::SimdAlignedAllocator =
    diffusionblocks::experiment::run::SimdAlignedAllocator;

use std::{
    fs,
    path::{Path, PathBuf},
};

use anyhow::{ensure, Context, Result};
use burn::{
    module::Module,
    tensor::{backend::Backend, Int, Tensor},
};
use burn_ndarray::NdArray;
use clap::{Parser, Subcommand};
use diffusionblocks::{
    cheat::{self, CheatGate, GateVersion, ScanSummary, SnippetLanguage},
    checkpoint::{self, TrainState},
    codegen_eval::CorpusIndex,
    experiment::run::parameter_digest,
    langdata,
    modules::{self, ComposeRequest, LayoutPolicy, ModuleId, ModuleSizing, ModuleStore},
    specialist::curriculum,
    student::{
        CodeLanguage, FastStepOptions, GeometricStudent, LanguageBatch, LoadOptions, StudentConfig,
        PROMPT_SECRETS,
    },
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

/// One task of the repo-native coding eval (`examples/evalgen.rs`), compiled
/// in so `screen-traces` decontaminates against the same catalogue as
/// `specialist_data`.
struct Spec {
    id: &'static str,
    prompt: &'static str,
    tests: &'static [&'static str],
    language: &'static str,
}

include!("evalgen/catalogue.rs");

type Cpu = NdArray<f32>;
type Student = GeometricStudent<Cpu>;

#[derive(Parser)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Split a student checkpoint into a module directory.
    Export {
        #[arg(long)]
        config: PathBuf,
        #[arg(long, required_unless_present = "checkpoint_from")]
        checkpoint: Option<PathBuf>,
        /// Read the checkpoint from a trainer done marker
        /// (`nim_distill_low_memory --done-marker`): its `export_checkpoint`
        /// (the best held-out checkpoint after an early stop), else its
        /// `last_checkpoint`.
        #[arg(long, conflicts_with = "checkpoint")]
        checkpoint_from: Option<PathBuf>,
        #[arg(long)]
        out: PathBuf,
    },
    /// Compose every stored expert into a student checkpoint.
    Import {
        #[arg(long)]
        dir: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Compose the base with a subset of the stored experts; absent experts
    /// are disabled (full layout) or left out (minimal layout).
    Compose {
        #[arg(long)]
        dir: PathBuf,
        /// Comma-separated `group/key` list.
        #[arg(long, value_delimiter = ',', required = true)]
        experts: Vec<String>,
        #[arg(long, default_value = "full")]
        layout: LayoutPolicy,
        #[arg(long)]
        out: PathBuf,
    },
    /// Print the directory's base, experts and files.
    List {
        #[arg(long)]
        dir: PathBuf,
    },
    /// Check hashes, shapes, digests and base pins; with --roundtrip also
    /// import everything and check every module digest of the result.
    Verify {
        #[arg(long)]
        dir: PathBuf,
        #[arg(long)]
        roundtrip: bool,
    },
    /// Rewrite manifest.json from base.json and every expert.json.
    Index {
        #[arg(long)]
        dir: PathBuf,
    },
    /// Base and per-expert parameter counts, and laptop CPU time per expert.
    Size {
        #[arg(long)]
        config: PathBuf,
        /// Training tokens per trainable expert parameter (D = this x N).
        #[arg(long, default_value_t = 20.0)]
        tokens_per_param: f64,
        /// Sustained FLOP/s (AGENTS.md: 7.5e9 near width 256, 1.5e10 from
        /// width 512).
        #[arg(long)]
        throughput: Option<f64>,
    },
    /// Write one `train-<box>-<key>.json` job per contract domain.
    Jobs {
        #[arg(long)]
        run_dir: PathBuf,
        /// The base config the jobs are sized for.
        #[arg(long)]
        config: PathBuf,
        /// The unifur checkout the jobs run in.
        #[arg(long)]
        unifur: PathBuf,
        #[arg(long, default_value_t = 20.0)]
        tokens_per_param: f64,
        /// Mean bytes (tokens) per training row; one row per update.
        #[arg(long, default_value_t = 512.0)]
        bytes_per_row: f64,
        #[arg(long, default_value_t = 2000)]
        checkpoint_every: usize,
        #[arg(long)]
        throughput: Option<f64>,
        /// Rows per update passed to `nim_distill_low_memory --batch-rows`.
        /// Scales `--steps` inversely so total trained tokens stay constant.
        #[arg(long, default_value_t = 1)]
        batch_rows: usize,
        /// Optional `--prefix-cache-mib` override for frozen base prefix caching.
        #[arg(long)]
        prefix_cache_mib: Option<usize>,
        /// Optional `--backend` passed to the trainer (`ndarray`, `wgpu`, `cuda`).
        #[arg(long)]
        backend: Option<String>,
        /// Optional `--device` passed to the trainer (e.g. `0` for CUDA).
        #[arg(long)]
        device: Option<String>,
    },
    /// One verdict line `{id, keep, reasons}` per input row
    /// (`{id, prompt, completion, language}` JSONL), in input order: the
    /// trainer loader's AntiCheat gate, the secret scan and n-gram
    /// decontamination.
    ScreenTraces {
        #[arg(long)]
        input: PathBuf,
        #[arg(long)]
        out: PathBuf,
        /// Extra eval sets (JSON or JSONL) to decontaminate against, besides
        /// the compiled-in evalgen catalogue. Repeatable.
        #[arg(long)]
        eval: Vec<PathBuf>,
        #[arg(long, default_value_t = 4)]
        threads: usize,
        /// Gate with this AntiCheat gate version, routed by each row's
        /// language label (what the trainer's `--gate-version` loads with).
        /// Absent: the historical patterns-only gate by scanner family.
        #[arg(long)]
        gate_version: Option<String>,
    },
    /// Held-out bits per byte of the base composed with each `--module`
    /// alone (minimal layout), on a LanguageBatch traces file, overall and
    /// per slice (language, length band, field, ASCII, document end; Q13),
    /// with each module's per-slice delta against the first.
    Bpb {
        #[arg(long)]
        dir: PathBuf,
        #[arg(long)]
        traces: PathBuf,
        /// `group/key`; repeatable. The first is the reference the others'
        /// deltas are taken against.
        #[arg(long = "module", required = true)]
        modules: Vec<String>,
        /// Rows scored: the first N of the seeded order (0 = all).
        #[arg(long, default_value_t = 0)]
        max_rows: usize,
        /// The traces' shuffle seed.
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// Write the result here (atomically).
        #[arg(long)]
        out: Option<PathBuf>,
        /// Written after the result: the job queue's completion marker.
        #[arg(long)]
        done_marker: Option<PathBuf>,
        /// Load the traces with this gate version, as the trainer does.
        #[arg(long)]
        gate_version: Option<String>,
        /// A slice value scored on fewer rows than this is flagged
        /// `below_minimum` (triskele `eval_slices.DEFAULT_MIN_SAMPLES`).
        #[arg(long, default_value_t = DEFAULT_MIN_SLICE_ROWS)]
        min_slice_rows: usize,
        /// A baseline `unifur-eval-score/1` file: the first module's bits
        /// per byte is compared against it and the compute-matched row is
        /// attached to the report (incomparable budgets say so, never a win).
        #[arg(long, requires = "checkpoint")]
        baseline_score: Option<PathBuf>,
        /// The student checkpoint the first module was trained from; its
        /// recorded training compute (`matched::student_training_compute`)
        /// is what the baseline row spends against.
        #[arg(long, requires = "baseline_score")]
        checkpoint: Option<PathBuf>,
    },
}

/// Rows below which a slice value is flagged `below_minimum`, as triskele's
/// `eval_slices.py` does.
const DEFAULT_MIN_SLICE_ROWS: usize = 30;

/// One slice value's share of a bits-per-byte pass.
#[derive(Default)]
struct SliceTally {
    rows: usize,
    bytes: usize,
    nats: f64,
}

/// Per-slice bits per byte (quality inventory Q13), with triskele
/// `eval_slices.py`'s slice names and length bands so the numbers line up
/// with the other evaluators: `language` (the row's label), `length` (the
/// completion's UTF-8 bytes in `1-64`, `65-256`, `257-1024`, `1025+`),
/// `field` (`field` or `domain`), `utf8` (`ascii` or `non-ascii`, prompt and
/// completion) and `document_end` (`eos`, or `mid-document` for a row with
/// `"eos": false`, a chunk cut from inside a file).
#[derive(Default)]
struct Slices {
    by: std::collections::BTreeMap<&'static str, std::collections::BTreeMap<String, SliceTally>>,
}

impl Slices {
    fn length_band(bytes: usize) -> &'static str {
        match bytes {
            0..=64 => "1-64",
            65..=256 => "65-256",
            257..=1024 => "257-1024",
            _ => "1025+",
        }
    }

    /// Count one scored row (`row` is its traces line).
    fn add(&mut self, row: &Value, bytes: usize, nats: f64) {
        let raw = |keys: &[&str]| {
            keys.iter()
                .find_map(|key| row.get(*key).and_then(Value::as_str))
                .unwrap_or("")
        };
        let label = |keys: &[&str]| {
            Some(raw(keys).trim())
                .filter(|value| !value.is_empty())
                .unwrap_or("(none)")
                .to_string()
        };
        let completion = raw(&["completion", "response"]);
        let prompt = raw(&["prompt", "instruction"]);
        let values = [
            ("language", label(&["language", "lang"])),
            ("length", Self::length_band(completion.len()).into()),
            ("field", label(&["field", "domain"])),
            (
                "utf8",
                if prompt.is_ascii() && completion.is_ascii() {
                    "ascii"
                } else {
                    "non-ascii"
                }
                .into(),
            ),
            (
                "document_end",
                if row.get("eos").and_then(Value::as_bool) == Some(false) {
                    "mid-document"
                } else {
                    "eos"
                }
                .into(),
            ),
        ];
        for (slice, value) in values {
            let tally = self.by.entry(slice).or_default().entry(value).or_default();
            tally.rows += 1;
            tally.bytes += bytes;
            tally.nats += nats;
        }
    }

    fn json(&self, min_rows: usize) -> Value {
        let ln2 = std::f64::consts::LN_2;
        let mut out = serde_json::Map::new();
        for (slice, values) in &self.by {
            let mut entries = serde_json::Map::new();
            for (value, tally) in values {
                let bits = (tally.bytes > 0).then(|| tally.nats / ln2 / tally.bytes as f64); // audit-allow: byte counts are far below 2^53
                entries.insert(
                    value.clone(),
                    json!({
                        "rows": tally.rows,
                        "supervised_bytes": tally.bytes,
                        "nats": tally.nats,
                        "bits_per_byte": bits,
                        "below_minimum": tally.rows < min_rows,
                    }),
                );
            }
            out.insert((*slice).to_string(), Value::Object(entries));
        }
        Value::Object(out)
    }
}

/// Per-slice deltas of `result` against `reference` (both `bits_per_byte`
/// outputs), for slice values both scored.
fn slice_deltas(result: &Value, reference: &Value) -> Value {
    let mut out = serde_json::Map::new();
    if let (Some(slices), Some(base)) = (
        result["slices"].as_object(),
        reference["slices"].as_object(),
    ) {
        for (slice, values) in slices {
            let mut entries = serde_json::Map::new();
            for (value, entry) in values.as_object().into_iter().flatten() {
                let here = entry["bits_per_byte"].as_f64();
                let there = base[slice][value]["bits_per_byte"].as_f64();
                if let (Some(here), Some(there)) = (here, there) {
                    entries.insert(
                        value.clone(),
                        json!({"delta_bits_per_byte": here - there, "below_minimum": entry["below_minimum"]}),
                    );
                }
            }
            out.insert(slice.clone(), Value::Object(entries));
        }
    }
    Value::Object(out)
}

/// The n-gram index the specialist pipeline decontaminates against: the
/// evalgen catalogue's prompts and tests plus every eval text in `extra`
/// (`specialist_data`'s `eval_index`, same labels).
fn eval_index(extra: &[PathBuf]) -> Result<CorpusIndex> {
    let mut texts: Vec<(String, String)> = Vec::new();
    for spec in CATALOGUE {
        texts.push((
            format!("evalgen:{}:{}", spec.language, spec.id),
            spec.prompt.to_string(),
        ));
        for (n, test) in spec.tests.iter().enumerate() {
            texts.push((
                format!("evalgen:{}:{}:test{n}", spec.language, spec.id),
                (*test).to_string(),
            ));
        }
    }
    for path in extra {
        for (n, text) in curriculum::eval_texts_from_file(path)?
            .into_iter()
            .enumerate()
        {
            texts.push((format!("{}#{n}", path.display()), text));
        }
    }
    Ok(curriculum::eval_index(&texts))
}

/// Why one row is rejected (empty: kept). The gate call is the loader's own
/// (`LanguageBatch::load_gated`): the patterns-only gate, the prompt passed
/// for the fragment rule, the scanner family of the row's language.
fn screen_row(
    row: &Value,
    gate: &CheatGate,
    index: &CorpusIndex,
    route_by_label: bool,
) -> Result<Vec<String>> {
    let get = |key: &str| row.get(key).and_then(Value::as_str);
    let prompt = get("prompt").or_else(|| get("instruction"));
    let completion = get("completion")
        .or_else(|| get("response"))
        .context("a row has no completion (or response)")?;
    let label = get("language")
        .or_else(|| get("lang"))
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let language = label.and_then(|raw| CodeLanguage::parse(raw).ok());
    let snippet = language.map_or(SnippetLanguage::Other, langdata::snippet_language);
    let mut reasons = Vec::new();
    // The trainer's `--scan-prompt-secrets` loader drops a credential in the
    // prompt; the screen mirrors it.
    if prompt.is_some_and(|p| !cheat::scan_secrets(p).is_clean()) {
        reasons.push(PROMPT_SECRETS.to_string());
    }
    let secrets = cheat::scan_secrets(completion);
    for finding in &secrets.findings {
        reasons.push(format!(
            "secret:{}@{}",
            finding.class.as_str(),
            finding
                .line
                .map_or_else(|| "?".to_string(), |l| l.to_string())
        ));
    }
    let mut summary = ScanSummary::default();
    let offending = if route_by_label {
        gate.inspect_named(prompt, completion, label, &mut summary)
    } else {
        gate.inspect(prompt, completion, snippet, &mut summary)
    };
    for class in offending {
        reasons.push(format!("cheat:{class}"));
    }
    if let Some(overlap) = curriculum::contaminated(index, completion) {
        reasons.push(format!("contaminated:{overlap:.3}"));
    }
    Ok(reasons)
}

/// `screen-traces`: verdicts for every row, in input order.
fn screen_traces(
    input: &Path,
    out: &Path,
    eval: &[PathBuf],
    threads: usize,
    gate_version: Option<&str>,
) -> Result<Value> {
    let version = gate_version
        .map(|name| GateVersion::from_record(Some(name)))
        .transpose()?;
    let text = fs::read_to_string(input).with_context(|| format!("read {}", input.display()))?;
    let rows: Vec<Value> = text
        .lines()
        .enumerate()
        .filter(|(_, line)| !line.trim().is_empty())
        .map(|(n, line)| {
            serde_json::from_str(line)
                .with_context(|| format!("{} line {} is not JSON", input.display(), n + 1))
        })
        .collect::<Result<_>>()?;
    let index = eval_index(eval)?;
    let threads = threads.max(1);
    let per = rows.len().div_ceil(threads).max(1);
    let verdicts: Vec<Vec<String>> = std::thread::scope(|scope| -> Result<Vec<Vec<String>>> {
        let handles: Vec<_> = rows
            .chunks(per)
            .map(|part| {
                let index = &index;
                scope.spawn(move || -> Result<Vec<Vec<String>>> {
                    let gate = version.map_or_else(CheatGate::patterns_only, CheatGate::versioned);
                    part.iter()
                        .map(|row| screen_row(row, &gate, index, version.is_some()))
                        .collect()
                })
            })
            .collect();
        let mut all = Vec::with_capacity(rows.len());
        for handle in handles {
            let part = handle
                .join()
                .map_err(|_| anyhow::anyhow!("a screening thread panicked"))??;
            all.extend(part);
        }
        Ok(all)
    })?;
    let mut body = String::new();
    let mut kept = 0usize;
    let mut by_reason: std::collections::BTreeMap<String, usize> = Default::default();
    for (row, reasons) in rows.iter().zip(&verdicts) {
        let id = row.get("id").cloned().unwrap_or(Value::Null);
        if reasons.is_empty() {
            kept += 1;
        }
        for reason in reasons {
            let head = if reason.starts_with("contaminated:") {
                "contaminated"
            } else {
                reason.split('@').next().unwrap_or(reason)
            };
            *by_reason.entry(head.to_string()).or_default() += 1;
        }
        body.push_str(
            &json!({"id": id, "keep": reasons.is_empty(), "reasons": reasons}).to_string(),
        );
        body.push('\n');
    }
    let tmp = out.with_extension(format!("tmp-{}", std::process::id()));
    fs::write(&tmp, body).with_context(|| format!("write {}", tmp.display()))?;
    fs::rename(&tmp, out)
        .with_context(|| format!("rename {} to {}", tmp.display(), out.display()))?;
    Ok(json!({
        "rows": rows.len(),
        "kept": kept,
        "rejected": rows.len() - kept,
        "rejects_by_reason": by_reason,
        "eval_index": {"tasks": index.task_count(), "ngrams": index.gram_count(), "extra_sets": eval},
        "gate": match version {
            Some(v) => format!("CheatGate::versioned({}) by language label (the trainer's --gate-version), cheat::scan_secrets, curriculum::contaminated", v.as_str()),
            None => "CheatGate::patterns_only (the trainer loader's), cheat::scan_secrets, curriculum::contaminated".to_string(),
        },
        "gate_version": version.map(GateVersion::as_str),
    }))
}

/// Held-out bits per byte of the base composed with `module` alone.
///
/// Per row, exactly the trainer's held-out pass (`heldout_ce`): the row up
/// to its last supervised position, the completion cross-entropy over the
/// supervised targets (completion bytes and the closing EOS). Bits per byte
/// divides the summed negative log-likelihood (EOS included) by ln 2 and by
/// the number of supervised completion bytes.
fn bits_per_byte(
    store: &ModuleStore,
    module: &ModuleId,
    traces: &Path,
    max_rows: usize,
    seed: u64,
    gate_version: Option<GateVersion>,
    min_slice_rows: usize,
) -> Result<Value> {
    let request = ComposeRequest {
        modules: vec![module.clone()],
        grow: None,
        layout: LayoutPolicy::Minimal,
    };
    let device = Default::default();
    let (model, config) = store.compose::<Cpu>(&request, &device)?;
    let data = match gate_version {
        // As the trainer's `--gate-version --scan-prompt-secrets` loads it.
        Some(version) => LanguageBatch::load_gated_with(
            traces,
            None,
            config.context,
            seed,
            &CheatGate::versioned(version),
            LoadOptions {
                scan_prompt_secrets: true,
                route_by_label: true,
            },
        )?,
        None => LanguageBatch::load(traces, None, config.context, seed)?,
    };
    let rows = if max_rows == 0 {
        data.len()
    } else {
        max_rows.min(data.len())
    };
    // The traces lines, to slice each scored row by its own fields (the
    // batch keeps each example's 1-based line).
    let lines: Vec<String> = fs::read_to_string(traces)
        .with_context(|| format!("read {}", traces.display()))?
        .lines()
        .map(str::to_string)
        .collect();
    let mut slices = Slices::default();
    let mut nats = 0.0f64;
    let mut tokens = 0usize;
    let mut bytes = 0usize;
    let eval_opts = FastStepOptions {
        sparse_dispatch: true,
        skip_refine_trace: true,
        skip_frozen_noop_geom: true,
        cached_geom_eta: Some(model.geom_step_size()),
    };
    for row in 0..rows {
        Cpu::seed(&device, seed ^ u64::try_from(row)?);
        let mask = data.mask(row);
        let ids = data.tokens(row);
        let end = mask
            .iter()
            .rposition(|&keep| keep > 0.0)
            .context("a row with no supervised position")?
            + 1;
        let row_bytes = (1..end)
            .filter(|&i| mask[i] > 0.0 && u32::from(ids[i]) < 256)
            .count();
        bytes += row_bytes;
        let input: Vec<i64> = ids[..end].iter().copied().map(i64::from).collect();
        let input = Tensor::<Cpu, 1, Int>::from_ints(input.as_slice(), &device).reshape([1, end]);
        let weights = Tensor::<Cpu, 1>::from_floats(&mask[..end], &device).reshape([1, end]);
        let output =
            model.specialist_step_boxes_with(input, weights, &[None], 0.0, None, eval_opts)?;
        ensure!(
            output.completion_ce.is_finite(),
            "row {row} has no finite completion loss"
        );
        let row_nats = f64::from(output.completion_ce) * output.tokens_counted as f64; // audit-allow: token counts are far below 2^53
        nats += row_nats;
        tokens += output.tokens_counted;
        let line = data.line_of(row);
        let source: Value = lines
            .get(line.saturating_sub(1))
            .map(|text| serde_json::from_str(text))
            .transpose()
            .with_context(|| format!("{} line {line} is not JSON", traces.display()))?
            .with_context(|| format!("{} has no line {line}", traces.display()))?;
        slices.add(&source, row_bytes, row_nats);
    }
    ensure!(bytes > 0 && tokens > 0, "the traces supervised no bytes");
    let ln2 = std::f64::consts::LN_2;
    Ok(json!({
        "module": module.to_string(),
        "module_digest": store.experts.get(module).map(|p| p.module_digest.clone()),
        "rows": rows,
        "supervised_tokens": tokens,
        "supervised_bytes": bytes,
        "nats": nats,
        "ce_per_token_nats": nats / tokens as f64, // audit-allow: token counts are far below 2^53
        "bits_per_byte": nats / ln2 / bytes as f64, // audit-allow: byte counts are far below 2^53
        "cheat_dropped": data.cheat_scan().dropped,
        "min_slice_rows": min_slice_rows,
        "slices": slices.json(min_slice_rows),
    }))
}

/// This run's own score, as a baseline comparison sees it.
struct BpbScore {
    module: String,
    bits_per_byte: f64,
    traces_sha256: String,
    supervised_bytes: u64,
    compute: Option<diffusionblocks::matched::TrainingCompute>,
}

/// Attach the compute-matched baseline row for the first module's bits per
/// byte: the model side is this run's own score (and its checkpoint's
/// recorded training compute, when one was given), the baseline side is
/// the `--baseline-score` file. Incomparable budgets attach a row that
/// says so; they never read as a win.
fn attach_bpb_baseline(
    report: &mut Value,
    baseline: &diffusionblocks::matched::EvalScore,
    score: BpbScore,
) -> Result<()> {
    let model = diffusionblocks::matched::EvalScore {
        format: diffusionblocks::matched::SCORE_FORMAT.to_string(),
        model: score.module,
        metric: "bits_per_byte".to_string(),
        value: score.bits_per_byte,
        lower_is_better: true,
        eval_data_sha256: score.traces_sha256,
        eval_units: score.supervised_bytes,
        training_compute: score.compute,
        train_data_sha256: None,
    };
    let row = diffusionblocks::matched::baseline_row(
        &model,
        baseline,
        diffusionblocks::matched::COMPUTE_TOLERANCE,
    )?;
    diffusionblocks::matched::attach_baseline_row(report, &row)
}

fn sha256_file(path: &Path) -> Result<String> {
    let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    Ok(Sha256::digest(&bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

fn emit(value: Value) {
    println!("{value}");
}

fn read_config(path: &Path) -> Result<StudentConfig> {
    let config: StudentConfig = serde_json::from_slice(
        &fs::read(path).with_context(|| format!("read {}", path.display()))?,
    )
    .with_context(|| format!("parse {}", path.display()))?;
    config.validate()?;
    Ok(config)
}

/// Save a composed student and its config, and describe it.
fn save(model: Student, config: &StudentConfig, out: &Path) -> Result<Value> {
    let digest = parameter_digest(&model);
    let digests = modules::module_digests(&model)?;
    fs::create_dir_all(out).with_context(|| format!("create {}", out.display()))?;
    modules::write_json(&out.join("config.json"), config)?;
    let file = checkpoint::save_record::<Cpu, _>(model.into_record(), out, "student")?;
    Ok(json!({
        "checkpoint": out.join("student.mpk"),
        "checkpoint_sha256": file.sha256,
        "config": out.join("config.json"),
        "parameter_sha256": digest,
        "base_digest": digests.base,
        "experts": digests.experts.iter().map(|(m, d)| json!({"module": m.to_string(), "module_digest": d})).collect::<Vec<_>>(),
        "disabled_boxes": config.disabled_boxes,
    }))
}

/// The checkpoint `export` reads: `--checkpoint`, or the one a trainer done
/// marker names (`export_checkpoint`, falling back to `last_checkpoint`).
fn export_source(checkpoint: Option<PathBuf>, marker: Option<&Path>) -> Result<PathBuf> {
    if let Some(path) = checkpoint {
        return Ok(path);
    }
    let marker = marker.context("export needs --checkpoint or --checkpoint-from")?;
    let done: Value = serde_json::from_slice(
        &fs::read(marker).with_context(|| format!("read {}", marker.display()))?,
    )
    .with_context(|| format!("parse {}", marker.display()))?;
    let path = done["export_checkpoint"]
        .as_str()
        .or_else(|| done["last_checkpoint"].as_str())
        .with_context(|| format!("{} names no checkpoint", marker.display()))?;
    Ok(PathBuf::from(path))
}

/// FLOPs and laptop hours for training one expert on a frozen base.
fn cost(
    sizing: &ModuleSizing,
    config: &StudentConfig,
    tokens_per_param: f64,
    throughput: f64,
) -> Value {
    let n_expert = sizing.expert_parameters as f64; // audit-allow: parameter counts are far below 2^53
                                                    // The forward runs the whole base plus every micro expert of the one box
                                                    // (MoSME evaluates every expert densely and gates them); the backward
                                                    // carries activation gradients down through every layer above the
                                                    // expert's first MoSME site (all but layer 0), and weight gradients for
                                                    // the expert alone.
    let n_forward = (sizing.base_parameters + sizing.expert_parameters) as f64; // audit-allow: parameter counts are far below 2^53
    let frozen_flops_per_token = 4.0 * n_forward + 2.0 * n_expert;
    let full_flops_per_token = 6.0 * n_forward;
    let tokens = tokens_per_param * n_expert;
    let hours = |flops_per_token: f64| flops_per_token * tokens / throughput / 3600.0;
    json!({
        "tokens": tokens.round(),
        "throughput_flops": throughput,
        "flops_per_token_frozen_base": frozen_flops_per_token,
        "flops_per_token_6n": full_flops_per_token,
        "laptop_hours_frozen_base": hours(frozen_flops_per_token),
        "laptop_hours_6n": hours(full_flops_per_token),
        "hidden_size": config.hidden_size,
        "note": "6*N*D (AGENTS.md) is the full-training bound; with a frozen base the weight gradients of the base are skipped but activation gradients still flow back through every layer above the expert's first MoSME site, so ~4*N_forward + 2*N_expert per token. Not counted: the causal geometric stream (quadratic in context) and batch-1 small-tensor overhead, both of which make the real number larger.",
    })
}

fn default_throughput(config: &StudentConfig) -> f64 {
    if config.hidden_size >= 512 {
        1.5e10
    } else {
        7.5e9
    }
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Export {
            config,
            checkpoint,
            checkpoint_from,
            out,
        } => {
            let path = export_source(checkpoint, checkpoint_from.as_deref())?;
            let config = read_config(&config)?;
            let device = Default::default();
            let model = checkpoint::load(Student::new(&config, &device)?, &path, &device)?;
            let manifest = modules::export_student(
                &model,
                &out,
                json!({"source": "export", "checkpoint": path}),
            )?;
            emit(json!({
                "exported": out,
                "base_digest": manifest.base_digest,
                "parameter_sha256": parameter_digest(&model),
                "experts": manifest.domains.iter().map(|d| d.module.to_string()).collect::<Vec<_>>(),
                "files": manifest.files.len(),
            }));
        }
        Command::Import { dir, out } => {
            let store = ModuleStore::open(&dir)?;
            let device = Default::default();
            let (model, config) = store.import::<Cpu>(&device)?;
            emit(json!({ "imported": save(model, &config, &out)? }));
        }
        Command::Compose {
            dir,
            experts,
            layout,
            out,
        } => {
            let store = ModuleStore::open(&dir)?;
            let request = ComposeRequest {
                modules: experts
                    .iter()
                    .map(|m| ModuleId::parse(m))
                    .collect::<Result<_>>()?,
                grow: None,
                layout,
            };
            let device = Default::default();
            let (model, config) = store.compose::<Cpu>(&request, &device)?;
            emit(json!({ "composed": save(model, &config, &out)? }));
        }
        Command::List { dir } => {
            let store = ModuleStore::open(&dir)?;
            let manifest = store.manifest();
            emit(json!({
                "base_digest": manifest.base_digest,
                "base_parameters": manifest.base_parameters,
                "layout": manifest.layout,
                "files": manifest.files.len(),
            }));
            for domain in &manifest.domains {
                emit(json!({
                    "module": domain.module.to_string(),
                    "contract_domain": domain.contract_domain,
                    "box_id": domain.box_id,
                    "domain_index": domain.domain_index,
                    "label": domain.label,
                    "parameters": domain.parameters,
                    "module_digest": domain.module_digest,
                    "base_matches": domain.trained_against_base == manifest.base_digest,
                }));
            }
        }
        Command::Verify { dir, roundtrip } => {
            let store = ModuleStore::open(&dir)?;
            let mut problems = store.verify()?;
            let mut certificate = Value::Null;
            if roundtrip {
                let device = Default::default();
                let (model, _) = store.import::<Cpu>(&device)?;
                let digests = modules::module_digests(&model)?;
                let mut residual = 0.0f64;
                if digests.base != store.base.base_digest {
                    residual = f64::INFINITY;
                    problems.push("the imported base does not digest to base.json's".into());
                }
                for (module, part) in &store.experts {
                    if digests.experts.get(module) != Some(&part.module_digest) {
                        residual = f64::INFINITY;
                        problems.push(format!(
                            "the imported {module} does not digest to its expert.json"
                        ));
                    }
                }
                certificate = json!({
                    "name": "module_export_import_round_trip",
                    "residual": residual,
                    "tolerance": 0.0,
                    "parameter_sha256": parameter_digest(&model),
                });
            }
            emit(json!({
                "dir": dir,
                "experts": store.experts.len(),
                "problems": problems,
                "roundtrip": certificate,
            }));
            ensure!(
                problems.is_empty(),
                "{} problem(s) in {}",
                problems.len(),
                dir.display()
            );
        }
        Command::Index { dir } => {
            let manifest = ModuleStore::open(&dir)?.write_manifest()?;
            emit(json!({
                "manifest": dir.join(modules::MANIFEST_FILE),
                "experts": manifest.domains.len(),
                "files": manifest.files.len(),
            }));
        }
        Command::Size {
            config,
            tokens_per_param,
            throughput,
        } => {
            let config = read_config(&config)?;
            let sizing = modules::sizing(&config)?;
            let throughput = throughput.unwrap_or_else(|| default_throughput(&config));
            emit(json!({
                "sizing": sizing,
                "contract_experts": modules::contract_modules().len(),
                "all_contract_experts_parameters": sizing.expert_parameters * modules::contract_modules().len(),
                "per_expert": cost(&sizing, &config, tokens_per_param, throughput),
            }));
        }
        Command::Jobs {
            run_dir,
            config,
            unifur,
            tokens_per_param,
            bytes_per_row,
            checkpoint_every,
            throughput,
            batch_rows,
            prefix_cache_mib,
            backend,
            device,
        } => {
            ensure!(batch_rows > 0, "--batch-rows must be positive");
            let config = read_config(&config)?;
            let sizing = modules::sizing(&config)?;
            let throughput = throughput.unwrap_or_else(|| default_throughput(&config));
            let per_expert = cost(&sizing, &config, tokens_per_param, throughput);
            let tokens = per_expert["tokens"].as_f64().context("token budget")?;
            let hours = per_expert["laptop_hours_frozen_base"]
                .as_f64()
                .context("hours")?;
            let bytes_per_step = bytes_per_row * batch_rows as f64; // audit-allow: batch_rows is a small positive integer
            let steps = (tokens / bytes_per_step).ceil().max(1.0) as u64; // audit-allow: a step count far below 2^53
            let jobs_dir = run_dir.join("jobs");
            fs::create_dir_all(&jobs_dir)?;
            let store = run_dir.join("modules/store");
            for (index, module) in modules::contract_modules().iter().enumerate() {
                // Job names, pack names and directories use the contract's
                // spelling of the key (`js_ts`); the trainer accepts it and
                // maps it to the registry box (`coding:jsts`).
                let key = module.contract_key();
                let domain = format!("{}/{key}", module.group);
                let name = format!("train-{}-{key}", module.group);
                let work = run_dir.join("modules/train").join(&module.group).join(&key);
                let out = work.join("out");
                let done = work.join("DONE.json");
                let seed = 1000 + index as u64; // audit-allow: 41 jobs
                let mut command = vec![
                    "target/release/examples/nim_distill_low_memory".to_string(),
                    "--config".into(),
                    store.join(modules::CONFIG_FILE).display().to_string(),
                    "--traces".into(),
                    "{pack}/train.jsonl".into(),
                    "--steps".into(),
                    steps.to_string(),
                    "--seed".into(),
                    seed.to_string(),
                    "--out".into(),
                    out.display().to_string(),
                    "--checkpoint-every".into(),
                    checkpoint_every.to_string(),
                    "--train-expert".into(),
                    domain.clone(),
                    "--base-modules".into(),
                    store.display().to_string(),
                    "--export-expert".into(),
                    store.display().to_string(),
                    "--done-marker".into(),
                    done.display().to_string(),
                    "--wait-for-base".into(),
                    "--min-available-mib".into(),
                    "4000".into(),
                ];
                if batch_rows > 1 {
                    command.extend(["--batch-rows".into(), batch_rows.to_string()]);
                }
                if let Some(mib) = prefix_cache_mib {
                    command.extend(["--prefix-cache-mib".into(), mib.to_string()]);
                }
                if let Some(backend) = &backend {
                    command.extend(["--backend".into(), backend.clone()]);
                }
                if let Some(device) = &device {
                    command.extend(["--device".into(), device.clone()]);
                }
                // The queue runs `command` only while no checkpoint matches the
                // glob, and `resume_command` after that; both are idempotent
                // (a finished run re-run on its last checkpoint only exports).
                let mut resume = command.clone();
                resume.extend(["--resume".to_string(), "{latest_checkpoint}".to_string()]);
                let job = json!({
                    "schema": "specialist-job/1",
                    "name": name,
                    "kind": "train",
                    "depends_on": [format!("pack-{}-{key}", module.group)],
                    "cwd": unifur,
                    "command": command,
                    "resume_command": resume,
                    "checkpoint_glob": out.join("step-*/student.mpk"),
                    "done_marker": done,
                    "env": {"RAYON_NUM_THREADS": "4", "MATMUL_NUM_THREADS": "4"},
                    "min_available_mib": 4000,
                    "est_cpu_hours": (hours * 10.0).round() / 10.0,
                    "notes": {
                        "domain": domain,
                        "module": module.to_string(),
                        "domain_index": module.domain_index(),
                        "label": module.label(),
                        "steps_from": format!("{tokens_per_param} tokens per expert parameter x {} expert parameters / {bytes_per_row} bytes per row", sizing.expert_parameters),
                        "base_prerequisite": "the base must be exported to modules/store (expert_modules export); until it is, the job exits 75 (--wait-for-base) and the queue retries",
                        "build_prerequisite": "cargo build --release --offline --example nim_distill_low_memory",
                        "pack": "{pack}/train.jsonl, the pipeline's packed rows (LanguageBatch schema)",
                    },
                });
                modules::write_json(&jobs_dir.join(format!("{name}.json")), &job)?;
            }
            emit(json!({
                "jobs": modules::contract_modules().len(),
                "dir": jobs_dir,
                "steps": steps,
                "per_expert": per_expert,
            }));
        }
        Command::ScreenTraces {
            input,
            out,
            eval,
            threads,
            gate_version,
        } => emit(screen_traces(
            &input,
            &out,
            &eval,
            threads,
            gate_version.as_deref(),
        )?),
        Command::Bpb {
            dir,
            traces,
            modules: names,
            max_rows,
            seed,
            out,
            done_marker,
            gate_version,
            min_slice_rows,
            baseline_score,
            checkpoint,
        } => {
            let gate_version = gate_version
                .as_deref()
                .map(|name| GateVersion::from_record(Some(name)))
                .transpose()?;
            let store = ModuleStore::open(&dir)?;
            let mut results = Vec::new();
            for name in &names {
                let module = ModuleId::parse(name)?;
                let result = bits_per_byte(
                    &store,
                    &module,
                    &traces,
                    max_rows,
                    seed,
                    gate_version,
                    min_slice_rows,
                )?;
                emit(json!({ "bpb": result }));
                results.push(result);
            }
            let first = results.first().context("no result")?;
            let reference = first["bits_per_byte"].as_f64().context("no result")?;
            let deltas: Vec<Value> = results
                .iter()
                .skip(1)
                .map(|r| {
                    json!({
                        "module": r["module"],
                        "delta_bits_per_byte": r["bits_per_byte"].as_f64().map(|b| b - reference),
                        "slices": slice_deltas(r, first),
                    })
                })
                .collect();
            let mut report = json!({
                "schema": "module-bpb/1",
                "store": dir,
                "base_digest": store.base.base_digest,
                "traces": traces,
                "traces_sha256": sha256_file(&traces)?,
                "seed": seed,
                "max_rows": max_rows,
                "gate_version": gate_version.map(GateVersion::as_str),
                "reference": names.first(),
                "results": results,
                "deltas_vs_reference": deltas,
                "note": "bits per byte: summed completion NLL (bytes and the closing EOS) / ln 2 / supervised completion bytes; a negative delta means the module predicts the held-out bytes better than the reference. Slices (language, length, field, utf8, document_end) follow triskele eval_slices.py; a value scored on fewer than min_slice_rows rows is below_minimum",
            });
            if let Some(score_path) = &baseline_score {
                let baseline = diffusionblocks::matched::EvalScore::read(score_path)?;
                let compute = match &checkpoint {
                    Some(path) => {
                        let state = TrainState::for_model(path)?
                            .context("checkpoint has no training sidecar")?;
                        let config: StudentConfig =
                            serde_json::from_value(state.config["student_config"].clone())
                                .context("parse the checkpoint's student_config")?;
                        Some(diffusionblocks::matched::student_training_compute(
                            &state, &config,
                        )?)
                    }
                    None => None,
                };
                let traces_sha256 = report["traces_sha256"]
                    .as_str()
                    .context("report has no traces_sha256")?
                    .to_string();
                attach_bpb_baseline(
                    &mut report,
                    &baseline,
                    BpbScore {
                        module: first["module"]
                            .as_str()
                            .context("the reference result has no module")?
                            .to_string(),
                        bits_per_byte: reference,
                        traces_sha256,
                        supervised_bytes: first["supervised_bytes"]
                            .as_u64()
                            .context("the reference result has no supervised_bytes")?,
                        compute,
                    },
                )?;
            }
            if let Some(path) = &out {
                modules::write_json(path, &report)?;
            }
            if let Some(marker) = &done_marker {
                modules::write_json(
                    marker,
                    &json!({"schema": "specialist-done/1", "result": out, "deltas": report["deltas_vs_reference"]}),
                )?;
            }
            emit(json!({ "report": report }));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> Result<PathBuf> {
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let unique = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "expert-modules-{name}-{}-{unique}",
            std::process::id()
        ));
        if dir.exists() {
            fs::remove_dir_all(&dir)?;
        }
        fs::create_dir_all(&dir)?;
        Ok(dir)
    }

    fn write_rows(path: &Path, rows: &[Value]) -> Result<()> {
        let text: String = rows.iter().map(|r| format!("{r}\n")).collect();
        fs::write(path, text)?;
        Ok(())
    }

    /// The screen's cheat verdicts are the trainer loader's: the rows it
    /// keeps load with nothing dropped, and every row it rejects for a gate
    /// class is one the loader drops. Unbalanced code and eval text are
    /// rejected for the stated reasons.
    #[test]
    fn screen_agrees_with_the_trainer_loader() -> Result<()> {
        let dir = scratch("screen")?;
        let eval_text = CATALOGUE.first().context("a catalogue entry")?.prompt;
        // Built at run time so the source holds no token-shaped literal.
        let token = format!("{}{}1234", ["gh", "p_"].concat(), "FAKE".repeat(8));
        let secret_prompt = format!("token = \"{token}\"\n");
        let rows = vec![
            json!({"id": "clean", "prompt": "", "completion": "int add(int a, int b) {\n    return a + b;\n}\n", "language": "c"}),
            json!({"id": "open", "prompt": "", "completion": "int f(void) {\n    return 1;\n", "language": "c"}),
            json!({"id": "stray", "prompt": "", "completion": "    return 1;\n}\n", "language": "csharp"}),
            json!({"id": "fence", "prompt": "", "completion": "Text\n```python\nprint(1)\n", "language": "markdown"}),
            json!({"id": "eval", "prompt": "", "completion": eval_text, "language": "rust"}),
            json!({"id": "ruby", "prompt": "", "completion": "def add(a, b)\n  a + b\nend\n", "language": "ruby"}),
            json!({"id": "psecret", "prompt": secret_prompt, "completion": "def g():\n    return 2\n", "language": "python"}),
        ];
        let input = dir.join("rows.jsonl");
        write_rows(&input, &rows)?;
        let out = dir.join("verdicts.jsonl");
        let summary = screen_traces(&input, &out, &[], 2, None)?;
        assert_eq!(summary["rows"], 7);
        let verdicts: Vec<Value> = fs::read_to_string(&out)?
            .lines()
            .map(serde_json::from_str)
            .collect::<std::result::Result<_, _>>()?;
        let reasons = |id: &str| -> Vec<String> {
            verdicts
                .iter()
                .find(|v| v["id"] == id)
                .and_then(|v| v["reasons"].as_array())
                .map(|r| {
                    r.iter()
                        .filter_map(|x| x.as_str().map(String::from))
                        .collect()
                })
                .unwrap_or_default()
        };
        assert!(reasons("clean").is_empty(), "{:?}", reasons("clean"));
        assert!(reasons("ruby").is_empty(), "{:?}", reasons("ruby"));
        for id in ["open", "stray", "fence"] {
            assert!(
                reasons(id).contains(&"cheat:data-broken".to_string()),
                "{id}: {:?}",
                reasons(id)
            );
        }
        assert!(
            reasons("eval")
                .iter()
                .any(|r| r.starts_with("contaminated:")),
            "{:?}",
            reasons("eval")
        );
        assert_eq!(reasons("psecret"), [PROMPT_SECRETS.to_string()]);
        // The loader drops exactly the gate-rejected rows ...
        let gate_rejected = verdicts
            .iter()
            .filter(|v| {
                v["reasons"].as_array().is_some_and(|r| {
                    r.iter().any(|x| {
                        x.as_str()
                            .is_some_and(|s| s.starts_with("cheat:") || s == PROMPT_SECRETS)
                    })
                })
            })
            .count();
        // (with the prompt scan the jobs turn on)
        let all = LanguageBatch::load_gated_with(
            &input,
            None,
            256,
            0,
            &CheatGate::patterns_only(),
            LoadOptions {
                scan_prompt_secrets: true,
                ..LoadOptions::default()
            },
        )?;
        assert_eq!(all.cheat_scan().dropped, gate_rejected);
        // Under the V2 gate routed by label (the jobs' --gate-version v2), the
        // loader configured the same way drops exactly the screen's rejects.
        let out_v2 = dir.join("verdicts-v2.jsonl");
        let summary_v2 = screen_traces(&input, &out_v2, &[], 2, Some("v2"))?;
        assert_eq!(summary_v2["gate_version"], "v2");
        let rejected_v2 = fs::read_to_string(&out_v2)?
            .lines()
            .map(serde_json::from_str::<Value>)
            .collect::<std::result::Result<Vec<_>, _>>()?
            .iter()
            .filter(|v| {
                v["reasons"].as_array().is_some_and(|r| {
                    r.iter().any(|x| {
                        x.as_str()
                            .is_some_and(|s| s.starts_with("cheat:") || s == PROMPT_SECRETS)
                    })
                })
            })
            .count();
        let all_v2 = LanguageBatch::load_gated_with(
            &input,
            None,
            256,
            0,
            &CheatGate::versioned(GateVersion::V2),
            LoadOptions {
                scan_prompt_secrets: true,
                route_by_label: true,
            },
        )?;
        assert_eq!(all_v2.cheat_scan().dropped, rejected_v2);
        assert!(rejected_v2 >= 4, "open, stray, fence and the prompt secret");
        // ... and the kept rows load with nothing dropped.
        let kept: Vec<Value> = rows
            .iter()
            .zip(&verdicts)
            .filter(|(_, v)| v["keep"] == true)
            .map(|(r, _)| r.clone())
            .collect();
        let kept_path = dir.join("kept.jsonl");
        write_rows(&kept_path, &kept)?;
        assert_eq!(
            LanguageBatch::load(&kept_path, None, 256, 0)?
                .cheat_scan()
                .dropped,
            0
        );
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    /// `--checkpoint-from` reads the marker's export checkpoint, then its last
    /// one; `--checkpoint` wins; a marker naming none is an error.
    #[test]
    fn export_source_follows_the_done_marker() -> Result<()> {
        let dir = scratch("source")?;
        let marker = dir.join("DONE.json");
        fs::write(
            &marker,
            r#"{"export_checkpoint": "/b/student.mpk", "last_checkpoint": "/l/student.mpk"}"#,
        )?;
        assert_eq!(
            export_source(None, Some(&marker))?,
            PathBuf::from("/b/student.mpk")
        );
        fs::write(
            &marker,
            r#"{"export_checkpoint": null, "last_checkpoint": "/l/student.mpk"}"#,
        )?;
        assert_eq!(
            export_source(None, Some(&marker))?,
            PathBuf::from("/l/student.mpk")
        );
        assert_eq!(
            export_source(Some(PathBuf::from("/c")), Some(&marker))?,
            PathBuf::from("/c")
        );
        fs::write(&marker, "{}")?;
        assert!(export_source(None, Some(&marker)).is_err());
        assert!(
            Cli::try_parse_from(["expert_modules", "export", "--config", "c", "--out", "o"])
                .is_err()
        );
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    /// Bits per byte counts the supervised completion bytes, divides the NLL
    /// by ln 2 per byte, and a module against itself has a delta of exactly 0.
    #[test]
    fn bpb_counts_bytes_and_is_exact_against_itself() -> Result<()> {
        let dir = scratch("bpb")?;
        let config = StudentConfig {
            hidden_size: 64,
            num_layers: 4,
            num_heads: 4,
            num_kv_heads: 2,
            context: 64,
            intermediate_size: 32,
            cond_hidden_size: 16,
            frequency_embedding_size: 16,
            experts_per_box: 2,
            geom_slots: 4,
            geom_dim: 8,
            geom_refine_steps: 2,
            geom_cond_hidden: 16,
            geom_frequency: 8,
            ncm_concept_codes: 4,
            coding_boxes: Vec::new(),
            field_boxes: vec!["general".into()],
            ..StudentConfig::default()
        };
        let device = Default::default();
        Cpu::seed(&device, 3);
        let store_dir = dir.join("store");
        modules::export_student(&Student::new(&config, &device)?, &store_dir, Value::Null)?;
        let completions = ["fn main() {}\n", "let x = 1;\n", "é\n"];
        let rows: Vec<Value> = completions
            .iter()
            .enumerate()
            .map(|(i, c)| json!({"id": i, "prompt": "", "completion": c, "language": "rust"}))
            .collect();
        let traces = dir.join("val.jsonl");
        write_rows(&traces, &rows)?;
        let store = ModuleStore::open(&store_dir)?;
        let general = ModuleId::parse("field/general")?;
        let a = bits_per_byte(&store, &general, &traces, 0, 0, None, 2)?;
        let b = bits_per_byte(&store, &general, &traces, 0, 0, None, 2)?;
        let bytes: usize = completions.iter().map(|c| c.len()).sum();
        assert_eq!(a["supervised_bytes"], bytes);
        assert_eq!(a["supervised_tokens"], bytes + completions.len());
        let nats = a["nats"].as_f64().context("nats")?;
        let bpb = a["bits_per_byte"].as_f64().context("bpb")?;
        assert!(bpb.is_finite() && bpb > 0.0);
        assert!((bpb - nats / std::f64::consts::LN_2 / bytes as f64).abs() < 1e-12); // audit-allow: a small test count
        assert_eq!(a, b, "the same composition scored twice");
        let first = bits_per_byte(&store, &general, &traces, 1, 0, None, 2)?;
        assert_eq!(first["rows"], 1);
        // The baseline row: same eval data and compute, a worse baseline
        // score reads as a win; a mismatched budget reads as incomparable.
        let compute = diffusionblocks::matched::TrainingCompute::six_nd(1_000, 50_000);
        let baseline = diffusionblocks::matched::EvalScore {
            format: diffusionblocks::matched::SCORE_FORMAT.to_string(),
            model: "lm-baseline".to_string(),
            metric: "bits_per_byte".to_string(),
            value: bpb + 0.5,
            lower_is_better: true,
            eval_data_sha256: sha256_file(&traces)?,
            eval_units: bytes as u64,
            training_compute: Some(compute.clone()),
            train_data_sha256: None,
        };
        let mut report = json!({"schema": "test"});
        attach_bpb_baseline(
            &mut report,
            &baseline,
            BpbScore {
                module: general.to_string(),
                bits_per_byte: bpb,
                traces_sha256: sha256_file(&traces)?,
                supervised_bytes: bytes as u64,
                compute: Some(compute),
            },
        )?;
        assert_eq!(
            report[diffusionblocks::matched::REPORT_KEY]["verdict"],
            "beats the compute-matched baseline"
        );
        let mut overspent = baseline.clone();
        overspent.training_compute = Some(diffusionblocks::matched::TrainingCompute::six_nd(
            1_000, 500_000,
        ));
        let mut report = json!({"schema": "test"});
        attach_bpb_baseline(
            &mut report,
            &overspent,
            BpbScore {
                module: general.to_string(),
                bits_per_byte: bpb,
                traces_sha256: sha256_file(&traces)?,
                supervised_bytes: bytes as u64,
                compute: Some(diffusionblocks::matched::TrainingCompute::six_nd(
                    1_000, 50_000,
                )),
            },
        )?;
        let verdict = report[diffusionblocks::matched::REPORT_KEY]["verdict"]
            .as_str()
            .context("verdict")?;
        assert!(
            verdict.starts_with("not comparable") && verdict.contains("outside"),
            "{verdict}"
        );
        // Q13: every slice partitions the scored rows and bytes, and its
        // bits per byte is its own NLL over its own bytes.
        for (slice, values) in a["slices"].as_object().context("slices")? {
            let values = values.as_object().context("slice values")?;
            let rows: u64 = values.values().filter_map(|v| v["rows"].as_u64()).sum();
            let bytes: u64 = values
                .values()
                .filter_map(|v| v["supervised_bytes"].as_u64())
                .sum();
            assert_eq!(
                (rows, Some(bytes)),
                (3, a["supervised_bytes"].as_u64()),
                "{slice}"
            );
        }
        let utf8 = &a["slices"]["utf8"];
        assert_eq!(utf8["ascii"]["rows"], 2);
        assert_eq!(utf8["ascii"]["below_minimum"], false);
        assert_eq!(utf8["non-ascii"]["rows"], 1);
        assert_eq!(utf8["non-ascii"]["below_minimum"], true);
        assert_eq!(a["slices"]["language"]["rust"]["rows"], 3);
        assert_eq!(a["slices"]["length"]["1-64"]["rows"], 3);
        assert_eq!(a["slices"]["document_end"]["eos"]["rows"], 3);
        let ascii = &utf8["ascii"];
        let expected = ascii["nats"].as_f64().context("nats")?
            / std::f64::consts::LN_2
            / ascii["supervised_bytes"].as_f64().context("bytes")?;
        assert_eq!(ascii["bits_per_byte"].as_f64(), Some(expected));
        let deltas = slice_deltas(&a, &b);
        assert_eq!(deltas["utf8"]["ascii"]["delta_bits_per_byte"], 0.0);
        fs::remove_dir_all(&dir)?;
        Ok(())
    }
}
