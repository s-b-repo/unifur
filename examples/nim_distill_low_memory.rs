//! Resumable next-byte distillation with one trainable trunk layer per update.
//!
//! All weights stay resident and the full causal model computes each loss.
//! A deterministic rotation makes each layer, and then the shared embedding
//! and geometric modules, eligible for gradients. Within that group, a
//! momentum-free Adafactor update stores only row and column statistics.
//!
//! Every run control below is opt-in; without it the trainer's arguments,
//! stdout and update arithmetic are the historical ones, made bit-reproducible
//! by the global allocator below. The checkpoint state's `extras` always
//! record the group cursor, the sampler contract, dataset events and build
//! provenance (`docs/Training-Guide.md`, "Low-memory trainer run controls",
//! which also covers determinism):
//!
//! - `--group-offset`, `--continue-group-cursor`, `--require-full-cycles`:
//!   where the group rotation starts and whether the window covers it evenly.
//! - `--trace-preflight`: answer-letter counts per source, refusing skew.
//! - `--telemetry`: relative parameter change, finite-update check, step
//!   time and peak RSS on each step line; write time and size per checkpoint.
//! - `--min-available-mib`: refuse to start below a stated memory budget.
//! - `--run-dir`: heartbeat, run record (with a weight digest per
//!   checkpoint that identical runs share), exposure ledger and its summary.
//! - `--early-stop-*`, `--heldout-traces`: stop after windows that fail to
//!   beat the incumbent.
//! - `--train-expert <box>/<key>` with `--base-modules <dir>`: expert-only
//!   training on a frozen base read from a layered module directory
//!   (`diffusionblocks::modules`). The run composes the base with that one
//!   expert (grown with fresh weights when the directory lacks it), trains
//!   only the expert's parameters and its box-router column, keeps optimizer
//!   state for those alone, and `--export-expert` writes just that expert's
//!   module files when the run reaches `--steps`.

use std::{
    collections::BTreeMap,
    fs,
    io::Write,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use anyhow::{ensure, Context, Result};
use burn::{
    module::{AutodiffModule, Module, ModuleVisitor, Param, ParamId},
    record::Record,
    tensor::{backend::Backend, Int, Tensor},
};
use burn_autodiff::Autodiff;
use burn_ndarray::NdArray;
use burn_optim::{adaptor::OptimizerAdaptor, Optimizer, SimpleOptimizer};
use clap::Parser;
use diffusionblocks::{
    checkpoint::{self, BuildProvenance, TrainState},
    experiment::run::{
        self as runs, CheckpointRecord, EarlyStop, Exposure, ExposureTally, GroupSchedule,
        Heartbeat, MetricGoal, ParentRef, ResourceRecord, RunRecord, RunState, TraceRow,
    },
    modules::{self, ComposeRequest, ExpertTrainingPlan, LayoutPolicy, ModuleId, ModuleStore},
    mosme::TrainableSet,
    quality,
    student::{GeometricStudent, LanguageBatch, StudentConfig},
    train::step_seed,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

type Cpu = NdArray<f32>;
type Training = Autodiff<Cpu>;
type Student = GeometricStudent<Training>;

/// Makes two runs with the same seed, inputs and thread count compute the
/// same bits: without it the backend's reciprocal depends on where each
/// buffer happens to be allocated (see [`runs::SimdAlignedAllocator`]).
#[global_allocator]
static ALLOCATOR: runs::SimdAlignedAllocator = runs::SimdAlignedAllocator;

/// This trainer's own source, so a run record names the exact trainer code
/// even when the library's source digest predates an edit to this file.
const TRAINER_SOURCE: &[u8] = include_bytes!("nim_distill_low_memory.rs");

/// Mixed into the held-out evaluation seed so it never equals a training
/// step's seed.
const HELDOUT_SEED_SALT: u64 = 0x6865_6c64_6f75_7421;

#[derive(Parser)]
struct Args {
    #[arg(long)]
    config: PathBuf,
    #[arg(long)]
    traces: PathBuf,
    #[arg(long)]
    steps: usize,
    #[arg(long, default_value_t = 0.01)]
    lr: f64,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    /// Number of consecutive updates before rotating to the next group.
    #[arg(long, default_value_t = 4)]
    steps_per_group: usize,
    #[arg(long)]
    out: Option<PathBuf>,
    #[arg(long, requires = "out")]
    checkpoint_every: Option<usize>,
    #[arg(long, conflicts_with = "init_weights")]
    resume: Option<PathBuf>,
    /// Restore the optimizer while admitting additional verified lesson rows.
    #[arg(long, requires = "resume")]
    extend_traces: bool,
    /// Warm-start weights with fresh optimizer statistics and sampler.
    #[arg(long)]
    init_weights: Option<PathBuf>,
    /// Group the window's first group slot trains: 0 is the last trunk layer,
    /// the layer count is the shared group. A resume keeps the saved offset.
    #[arg(long)]
    group_offset: Option<usize>,
    /// With --init-weights, start at the group the parent would train next
    /// instead of the last trunk layer.
    #[arg(long, requires = "init_weights", conflicts_with = "group_offset")]
    continue_group_cursor: bool,
    /// Refuse a window in which the groups would not all receive the same
    /// positive number of updates.
    #[arg(long)]
    require_full_cycles: bool,
    /// Report target answer letters per source and refuse the traces when one
    /// letter's share exceeds --max-letter-share.
    #[arg(long)]
    trace_preflight: bool,
    /// Largest share one answer letter may have (overall and per source with
    /// at least 20 lettered rows) under --trace-preflight.
    #[arg(long, default_value_t = 0.40)]
    max_letter_share: f64,
    /// Report a skewed letter distribution without refusing the traces.
    #[arg(long, requires = "trace_preflight")]
    allow_letter_skew: bool,
    /// Add update telemetry to each step line and write cost to each
    /// checkpoint line.
    #[arg(long)]
    telemetry: bool,
    /// Refuse to start unless MemAvailable is at least this many MiB.
    #[arg(long)]
    min_available_mib: Option<u64>,
    /// Write heartbeat.json, run.json, exposure.jsonl and
    /// exposure-summary.json for this run here.
    #[arg(long)]
    run_dir: Option<PathBuf>,
    /// Record label; part of the run id.
    #[arg(long, requires = "run_dir")]
    label: Option<String>,
    /// The hypothesis this run tests, for the run record.
    #[arg(long, requires = "run_dir")]
    hypothesis: Option<String>,
    /// Evaluate the early-stop metric at every multiple of this step.
    #[arg(long)]
    early_stop_window: Option<usize>,
    /// Consecutive windows without improvement before stopping.
    #[arg(long, default_value_t = 2)]
    early_stop_patience: usize,
    /// Improvement smaller than this does not count.
    #[arg(long, default_value_t = 0.0)]
    early_stop_min_delta: f64,
    /// JSONL of `{"step": N, "value": x}` an evaluator writes for each
    /// window's checkpoint.
    #[arg(long, conflicts_with = "heldout_traces")]
    early_stop_metric_file: Option<PathBuf>,
    /// Whether the metric file's value is better larger (`max`) or smaller.
    #[arg(long, default_value = "max")]
    early_stop_goal: MetricGoal,
    /// How long to wait for the metric of a window's checkpoint.
    #[arg(long, default_value_t = 0)]
    early_stop_wait_secs: u64,
    /// Held-out traces whose completion cross-entropy (smaller is better) is
    /// the early-stop metric.
    #[arg(long)]
    heldout_traces: Option<PathBuf>,
    /// Held-out rows scored per window (the first rows of the seeded order).
    #[arg(long, default_value_t = 32)]
    heldout_rows: usize,
    /// Recovery drill: fail after staging this step's checkpoint and before
    /// publishing it, as an interrupted write would.
    #[arg(long, requires = "out")]
    fail_before_publish: Option<usize>,
    /// Train only this expert module (`<box>/<key>`, e.g. `coding/ruby` or
    /// `cybersecurity/hardening`) on the frozen base of --base-modules. The
    /// expert is loaded from the directory, or grown with fresh weights when
    /// the directory lacks it.
    #[arg(
        long,
        requires = "base_modules",
        conflicts_with_all = ["init_weights", "group_offset", "continue_group_cursor"]
    )]
    train_expert: Option<String>,
    /// Layered module directory holding the base (and the expert, if it
    /// exists). --config must be its `config.json`.
    #[arg(long, requires = "train_expert")]
    base_modules: Option<PathBuf>,
    /// When the run reaches --steps, write the trained expert's module files
    /// (and nothing else) into this module directory. Re-running a completed
    /// run with --resume on its last checkpoint only exports.
    #[arg(long, requires = "train_expert")]
    export_expert: Option<PathBuf>,
    /// Write this JSON marker after the expert is exported.
    #[arg(long, requires = "export_expert")]
    done_marker: Option<PathBuf>,
    /// When --base-modules holds no base yet, print
    /// `{"paused_until_unix": ...}` and exit 75 (the job queue's pause)
    /// instead of failing.
    #[arg(long, requires = "base_modules")]
    wait_for_base: bool,
}

/// Seconds a job waits before the queue retries it when its base is missing.
const BASE_WAIT_SECS: u64 = 1800;

/// The expert-only run: the store, the module and the composition.
struct ExpertRun {
    store: ModuleStore,
    module: ModuleId,
    request: ComposeRequest,
}

/// One tensor's update, as the optimizer computed it.
#[derive(Clone, Copy)]
struct TensorUpdate {
    values: usize,
    update_rms: f32,
    parameter_rms: f32,
    scale: f64,
    updated_rms: f32,
}

#[derive(Clone)]
struct Factored {
    /// Collects per-tensor update statistics when telemetry is on. `None`
    /// keeps the historical update with no extra reductions.
    stats: Option<Arc<Mutex<Vec<TensorUpdate>>>>,
}

#[derive(Clone, Record)]
struct Moments<B: Backend> {
    rows: Tensor<B, 1>,
    columns: Tensor<B, 1>,
    updates: usize,
}

impl<B: Backend<FloatElem = f32>> SimpleOptimizer<B> for Factored {
    type State<const D: usize> = Moments<B>;

    fn step<const D: usize>(
        &self,
        lr: f64,
        tensor: Tensor<B, D>,
        gradient: Tensor<B, D>,
        state: Option<Moments<B>>,
    ) -> (Tensor<B, D>, Option<Moments<B>>) {
        let shape = gradient.dims();
        let columns = shape.last().copied().unwrap_or(1);
        let rows = shape.iter().product::<usize>() / columns;
        let gradient = gradient.reshape([rows, columns]);
        let squared = gradient.clone().square() + 1e-30;
        let row_mean = squared.clone().mean_dim(1).reshape([rows]);
        let column_mean = squared.mean_dim(0).reshape([columns]);
        let (row_moment, column_moment, updates) = match state {
            None => (row_mean, column_mean, 1),
            Some(old) => {
                let updates = old.updates + 1;
                let weight = (updates as f64).powf(-0.8);
                (
                    old.rows * (1.0 - weight) + row_mean * weight,
                    old.columns * (1.0 - weight) + column_mean * weight,
                    updates,
                )
            }
        };
        let normalized_rows = row_moment.clone() / row_moment.clone().mean();
        let row_scale = normalized_rows.sqrt().recip().reshape([rows, 1]);
        let column_scale = column_moment.clone().sqrt().recip().reshape([1, columns]);
        let update = gradient * row_scale * column_scale;
        let rms: f32 = update.clone().square().mean().sqrt().into_scalar();
        let parameter_rms: f32 = tensor.clone().square().mean().sqrt().into_scalar();
        let scale = lr * f64::from(parameter_rms.max(1e-3)) / f64::from(rms.max(1.0));
        let updated = tensor - update.reshape(shape) * scale;
        if let Some(stats) = &self.stats {
            let entry = TensorUpdate {
                values: rows * columns,
                update_rms: rms,
                parameter_rms,
                scale,
                updated_rms: updated.clone().square().mean().sqrt().into_scalar(),
            };
            // A poisoned lock only means another step panicked mid-push; the
            // vector itself is still a list of finished entries.
            match stats.lock() {
                Ok(mut guard) => guard.push(entry),
                Err(poisoned) => poisoned.into_inner().push(entry),
            }
        }
        (
            updated,
            Some(Moments {
                rows: row_moment,
                columns: column_moment,
                updates,
            }),
        )
    }

    fn to_device<const D: usize>(state: Moments<B>, device: &B::Device) -> Moments<B> {
        Moments {
            rows: state.rows.to_device(device),
            columns: state.columns.to_device(device),
            updates: state.updates,
        }
    }
}

/// What one optimizer step did to the trained group.
struct UpdateTelemetry {
    tensors: usize,
    /// `||delta|| / ||theta||` over the whole group.
    relative_update_rms: f64,
    max_tensor_relative_update: f64,
    /// Tensors whose preconditioned step hit the RMS cap of 1.
    rms_capped_tensors: usize,
    nonfinite_tensors: usize,
}

impl UpdateTelemetry {
    fn of(updates: &[TensorUpdate]) -> Self {
        let mut change = 0.0f64;
        let mut parameters = 0.0f64;
        let mut max_relative = 0.0f64;
        let mut capped = 0;
        let mut nonfinite = 0;
        for update in updates {
            let values = update.values as f64; // audit-allow: tensor sizes are far below 2^53
            let delta_rms = update.scale * f64::from(update.update_rms);
            let parameter_rms = f64::from(update.parameter_rms);
            if !(delta_rms.is_finite()
                && parameter_rms.is_finite()
                && update.updated_rms.is_finite())
            {
                nonfinite += 1;
                continue;
            }
            change += values * delta_rms * delta_rms;
            parameters += values * parameter_rms * parameter_rms;
            // Relative to the same 1e-3 RMS floor the step size uses, so a
            // zero-initialized tensor does not report an infinite change.
            max_relative = max_relative.max(delta_rms / parameter_rms.max(1e-3));
            if update.update_rms > 1.0 {
                capped += 1;
            }
        }
        Self {
            tensors: updates.len(),
            relative_update_rms: if parameters > 0.0 {
                (change / parameters).sqrt()
            } else {
                0.0
            },
            max_tensor_relative_update: max_relative,
            rms_capped_tensors: capped,
            nonfinite_tensors: nonfinite,
        }
    }

    fn finite(&self) -> bool {
        self.tensors > 0 && self.nonfinite_tensors == 0
    }

    fn json(&self) -> Value {
        json!({
            "relative_update_rms": self.relative_update_rms,
            "max_tensor_relative_update": self.max_tensor_relative_update,
            "rms_capped_tensors": self.rms_capped_tensors,
            "updated_tensors": self.tensors,
            "finite_update": self.finite(),
        })
    }
}

#[derive(Default)]
struct Group {
    ids: Vec<ParamId>,
    values: usize,
    moment_values: usize,
    /// `(values, moment values)` of each entry of `ids`.
    sizes: Vec<(usize, usize)>,
}

#[derive(Default)]
struct Groups {
    path: Vec<String>,
    layers: BTreeMap<usize, Group>,
    shared: Group,
}

fn verified_extension(
    old: &[checkpoint::DatasetIdentity],
    traces: &Path,
    current: &checkpoint::DatasetIdentity,
) -> Result<bool> {
    let [previous] = old else {
        return Ok(false);
    };
    let Some(path) = previous.path.as_deref().map(Path::new) else {
        return Ok(false);
    };
    if previous.files != 1 || current.files != 1 || current.bytes <= previous.bytes {
        return Ok(false);
    }
    let original = checkpoint::DatasetIdentity::of_path(path, &previous.description)?;
    if !original.matches(previous) {
        return Ok(false);
    }
    let prefix = fs::read(path)?;
    Ok(prefix.ends_with(b"\n") && fs::read(traces)?.starts_with(&prefix))
}

impl ModuleVisitor<Training> for Groups {
    fn enter_module(&mut self, name: &str, _container_type: &str) {
        self.path.push(name.to_owned());
    }

    fn exit_module(&mut self, _name: &str, _container_type: &str) {
        self.path.truncate(self.path.len().saturating_sub(1));
    }

    fn visit_float<const D: usize>(&mut self, parameter: &Param<Tensor<Training, D>>) {
        let group = match self.path.as_slice() {
            [trunk, layers, index, ..] if trunk == "trunk" && layers == "layers" => {
                match index.parse() {
                    Ok(index) => self.layers.entry(index).or_default(),
                    Err(_) => &mut self.shared,
                }
            }
            _ => &mut self.shared,
        };
        let shape = parameter.val().dims();
        let values = shape.iter().product::<usize>();
        let columns = shape.last().copied().unwrap_or(1);
        group.ids.push(parameter.id);
        group.values += values;
        group.moment_values += values / columns + columns;
        group.sizes.push((values, values / columns + columns));
    }
}

/// Prints each JSON line as it is produced and keeps it for the caller.
#[derive(Default)]
struct Emitter {
    lines: Vec<String>,
}

impl Emitter {
    fn emit(&mut self, value: Value) {
        let line = value.to_string();
        println!("{line}");
        self.lines.push(line);
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// The `--run-dir` files of one run.
struct Lifecycle {
    dir: PathBuf,
    heartbeat: Heartbeat,
    record: RunRecord,
    ledger: fs::File,
    tally: ExposureTally,
    started: Instant,
}

impl Lifecycle {
    /// Claim `dir` for this run: refuse it while another live process holds
    /// it, archive an earlier run record, and write `running` state.
    fn start(dir: &Path, mut record: RunRecord, tally: ExposureTally) -> Result<Self> {
        fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
        let heartbeat_path = Heartbeat::path(dir);
        if heartbeat_path.exists() {
            let previous = Heartbeat::read(&heartbeat_path)?;
            let status = runs::classify(
                &previous,
                checkpoint::unix_now(),
                &runs::hostname(),
                runs::probe_process,
                u64::MAX,
            );
            ensure!(
                status.state != RunState::Running,
                "run directory {} is held by running process {} ({})",
                dir.display(),
                previous.pid,
                status.reason
            );
        }
        let record_path = RunRecord::path(dir);
        if record_path.exists() {
            let previous = RunRecord::read(&record_path)?;
            let history = dir.join("history");
            fs::create_dir_all(&history)?;
            let archived = history.join(format!(
                "{}-{}.json",
                previous.run_id, previous.started_unix_secs
            ));
            fs::rename(&record_path, &archived).with_context(|| {
                format!(
                    "archive {} to {}",
                    record_path.display(),
                    archived.display()
                )
            })?;
        }
        record.state = RunState::Running;
        record.write(&record_path)?;
        let mut heartbeat = Heartbeat::start(&record.run_id, record.start_step, record.target_step);
        heartbeat.write(&heartbeat_path)?;
        let ledger_path = dir.join("exposure.jsonl");
        let ledger = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&ledger_path)
            .with_context(|| format!("open {}", ledger_path.display()))?;
        Ok(Self {
            dir: dir.to_path_buf(),
            heartbeat,
            record,
            ledger,
            tally,
            started: Instant::now(),
        })
    }

    fn exposure(&mut self, exposure: &Exposure) -> Result<()> {
        let line = serde_json::to_string(exposure).context("serialize exposure")? + "\n";
        self.ledger
            .write_all(line.as_bytes())
            .and_then(|()| self.ledger.flush())
            .context("append to the exposure ledger")?;
        self.tally.record(exposure);
        Ok(())
    }

    fn step(&mut self, completed: usize, metrics: Value) -> Result<()> {
        self.record.completed_step = completed;
        self.record.last_metrics = metrics;
        self.heartbeat.last_completed_step = completed;
        self.heartbeat.write(&Heartbeat::path(&self.dir))
    }

    fn checkpoint(&mut self, entry: CheckpointRecord) -> Result<()> {
        self.heartbeat.last_durable_step = Some(entry.step);
        self.heartbeat.last_checkpoint = Some(entry.path.clone());
        self.record.resources.checkpoint_write_secs += entry.write_secs;
        self.record.resources.storage_written_bytes += entry.bytes;
        self.record.checkpoints.push(entry);
        self.record.write(&RunRecord::path(&self.dir))?;
        self.heartbeat.write(&Heartbeat::path(&self.dir))
    }

    fn finish(&mut self, state: RunState, reason: String, early: Option<Value>) -> Result<Value> {
        let summary = self.tally.summary();
        runs::write_json_atomic(&self.dir.join("exposure-summary.json"), &summary)?;
        let now = checkpoint::unix_now();
        self.record.state = state;
        self.record.stop_reason = reason.clone();
        self.record.exposure = Some(summary);
        self.record.early_stop = early;
        self.record.resources.peak_rss_kib = runs::process_memory().peak_rss_kib;
        self.record.finished_unix_secs = Some(now);
        self.record.wall_secs = Some(self.started.elapsed().as_secs_f64());
        self.record.write(&RunRecord::path(&self.dir))?;
        self.heartbeat.state = state;
        self.heartbeat.message = Some(reason.clone());
        self.heartbeat.write(&Heartbeat::path(&self.dir))?;
        Ok(json!({
            "run_id": self.record.run_id,
            "state": state,
            "stop_reason": reason,
            "record": RunRecord::path(&self.dir),
        }))
    }
}

/// The early-stop metric's source.
enum MetricSource {
    Heldout(Box<LanguageBatch>),
    File(PathBuf),
}

/// Token-weighted completion CE of the first `rows` held-out rows, on the
/// inner backend (no gradient graph) and a reseeded RNG.
fn heldout_ce(
    model: &Student,
    data: &LanguageBatch,
    rows: usize,
    seed: u64,
    step: usize,
) -> Result<f64> {
    let model = model.valid();
    let device = Default::default();
    Cpu::seed(&device, step_seed(seed ^ HELDOUT_SEED_SALT, step));
    let mut total = 0.0f64;
    let mut weight = 0usize;
    for row in 0..rows.min(data.len()) {
        let mask = data.mask(row);
        let end = mask
            .iter()
            .rposition(|&keep| keep > 0.0)
            .context("empty held-out completion mask")?
            + 1;
        let ids: Vec<_> = data.tokens(row)[..end]
            .iter()
            .copied()
            .map(i64::from)
            .collect();
        let input = Tensor::<Cpu, 1, Int>::from_ints(ids.as_slice(), &device).reshape([1, end]);
        let mask = Tensor::<Cpu, 1>::from_floats(&mask[..end], &device).reshape([1, end]);
        let output = model.specialist_step_boxes(input, mask, &[None], 0.0)?;
        total += f64::from(output.completion_ce) * output.tokens_counted as f64; // audit-allow: token counts are far below 2^53
        weight += output.tokens_counted;
    }
    ensure!(weight > 0, "the held-out traces supervised no tokens");
    Ok(total / weight as f64) // audit-allow: token counts are far below 2^53
}

/// The metric file's value for `step`, waiting up to `wait_secs` for an
/// evaluator to write it.
fn wait_for_metric(path: &Path, step: usize, wait_secs: u64) -> Result<f64> {
    let deadline = Instant::now() + Duration::from_secs(wait_secs);
    loop {
        if let Some(value) = runs::metric_at_step(path, step)? {
            return Ok(value);
        }
        let now = Instant::now();
        ensure!(
            now < deadline,
            "no early-stop metric for step {step} in {} after waiting {wait_secs} s",
            path.display()
        );
        std::thread::sleep((deadline - now).min(Duration::from_millis(500)));
    }
}

fn main() -> Result<std::process::ExitCode> {
    let args = Args::parse();
    if let Some(paused_until) = base_pause(&args, checkpoint::unix_now()) {
        println!("{}", json!({ "paused_until_unix": paused_until }));
        return Ok(std::process::ExitCode::from(75));
    }
    run(args)?;
    Ok(std::process::ExitCode::SUCCESS)
}

/// With --wait-for-base, the time until which the queue should pause this
/// job because --base-modules holds no base yet; `None` otherwise.
fn base_pause(args: &Args, now: u64) -> Option<u64> {
    let dir = args.base_modules.as_ref()?;
    (args.wait_for_base && !modules::has_base(dir)).then_some(now + BASE_WAIT_SECS)
}

fn run(args: Args) -> Result<Vec<String>> {
    let mut out = Emitter::default();
    ensure!(
        args.steps > 0 && args.steps_per_group > 0,
        "step counts must be positive"
    );
    ensure!(
        args.checkpoint_every != Some(0),
        "checkpoint interval must be positive"
    );
    ensure!(
        args.lr.is_finite() && args.lr > 0.0,
        "lr must be finite and positive"
    );
    let early_stop = match args.early_stop_window {
        None => {
            ensure!(
                args.early_stop_metric_file.is_none() && args.heldout_traces.is_none(),
                "--early-stop-metric-file and --heldout-traces need --early-stop-window"
            );
            None
        }
        Some(window) => {
            ensure!(window > 0, "early-stop window must be positive");
            ensure!(
                args.early_stop_metric_file.is_some() != args.heldout_traces.is_some(),
                "--early-stop-window needs exactly one of --early-stop-metric-file or \
                 --heldout-traces"
            );
            if args.early_stop_metric_file.is_some() {
                ensure!(
                    args.checkpoint_every
                        .is_some_and(|every| window % every == 0),
                    "--early-stop-metric-file scores checkpoints, so the window must be a \
                     multiple of --checkpoint-every"
                );
            }
            let goal = if args.heldout_traces.is_some() {
                ensure!(args.heldout_rows > 0, "--heldout-rows must be positive");
                MetricGoal::Min
            } else {
                args.early_stop_goal
            };
            Some(EarlyStop::new(
                goal,
                args.early_stop_patience,
                args.early_stop_min_delta,
            )?)
        }
    };
    let mem_available_at_start = match args.min_available_mib {
        Some(budget) => {
            let available = runs::mem_available_kib()?;
            runs::check_memory_budget(budget, available)?;
            Some(available)
        }
        None => None,
    };
    let config: StudentConfig = serde_json::from_slice(&fs::read(&args.config)?)?;
    ensure!(
        config.ncm_concept_codes >= 2,
        "the causal mode requires nested concept codebooks"
    );
    let expert = match (&args.train_expert, &args.base_modules) {
        (Some(module), Some(dir)) => {
            let module = ModuleId::parse(module)?;
            let store = ModuleStore::open(dir)?;
            ensure!(
                store.base.student_config == config,
                "--config must be the base config of {} (its config.json)",
                dir.display()
            );
            let present = store.experts.contains_key(&module);
            let request = ComposeRequest {
                modules: if present {
                    vec![module.clone()]
                } else {
                    Vec::new()
                },
                grow: (!present).then(|| module.clone()),
                layout: LayoutPolicy::Minimal,
            };
            Some(ExpertRun {
                store,
                module,
                request,
            })
        }
        _ => None,
    };
    // An expert run trains a composition of the base and its one expert.
    let config = match &expert {
        Some(run) => run.store.composed_config(&run.request)?,
        None => config,
    };
    let data = LanguageBatch::load(&args.traces, None, config.context, args.seed)?;
    ensure!(
        data.cheat_scan().dropped == 0,
        "AntiCheat rejected rows in the prepared traces"
    );
    let datasets = vec![data.identity()?];
    // The source rows behind each table index, only when something reads them.
    let trace_rows = if args.trace_preflight || args.run_dir.is_some() {
        Some(runs::read_trace_rows(&args.traces)?)
    } else {
        None
    };
    let table_row = |index: usize| -> Result<&TraceRow> {
        let line = data.line_of(index);
        trace_rows
            .as_ref()
            .and_then(|rows| rows.get(&line))
            .with_context(|| format!("traces line {line} was not read"))
    };
    let mut preflight = Value::Null;
    if args.trace_preflight {
        let rows = (0..data.len()).map(table_row).collect::<Result<Vec<_>>>()?;
        let report =
            runs::letter_preflight(rows, args.max_letter_share, runs::PREFLIGHT_MIN_SOURCE_ROWS)?;
        out.emit(json!({ "trace_preflight": report }));
        ensure!(
            report.violations.is_empty() || args.allow_letter_skew,
            "trace preflight: {} (pass --allow-letter-skew to train anyway)",
            report.violations.join("; ")
        );
        preflight = json!({
            "max_letter_share": args.max_letter_share,
            "violations": report.violations,
            "overridden": !report.violations.is_empty(),
        });
    }
    let mut recipe = json!({
        "training_mode": "causal-ncm-rotating-factored-v1",
        "student_config": config,
        "lr": args.lr,
        "steps_per_group": args.steps_per_group,
    });
    if let Some(run) = &expert {
        recipe["training_mode"] = json!("causal-ncm-expert-factored-v1");
        recipe["expert_training"] = json!({
            "module": run.module.to_string(),
            "base_digest": run.store.base.base_digest,
        });
    }

    let device = Default::default();
    Training::seed(&device, args.seed);
    let mut model = Student::new(&config, &device)?;
    if let (Some(run), None) = (&expert, &args.resume) {
        // The base (and a stored expert) from the module files; a grown
        // expert keeps the seeded constructor's weights.
        model = run.store.load_into(model, &run.request)?;
    }
    let stats = (args.telemetry || args.run_dir.is_some()).then(Arc::default);
    let mut optimizer = OptimizerAdaptor::<Factored, Student, Training>::from(Factored {
        stats: stats.clone(),
    });
    let mut start = 0;
    let group_count = config.num_layers + 1;
    let mut group_offset = args.group_offset.unwrap_or(0);
    let mut parent = None;
    let mut dataset_events: Vec<Value> = Vec::new();
    if let (Some(run), None) = (&expert, &args.resume) {
        dataset_events.push(json!({
            "kind": "expert-compose",
            "at_step": 0,
            "module": run.module.to_string(),
            "grown": run.request.grow.is_some(),
            "base_digest": run.store.base.base_digest,
            "rows": data.len(),
            "sampler_version": runs::SAMPLER_VERSION,
        }));
    }
    if let Some(path) = args.resume.as_ref().or(args.init_weights.as_ref()) {
        let state = TrainState::for_model(path)?.context("checkpoint has no training sidecar")?;
        ensure!(
            state.kind == "student" && state.config["student_config"] == recipe["student_config"],
            "checkpoint architecture differs from the requested student"
        );
        let state_dir = TrainState::dir_for(path);
        state.verify_files(&state_dir)?;
        if args.resume.is_some() {
            if let Some(Value::Array(events)) = state.extras.get("dataset_events") {
                dataset_events.clone_from(events);
            }
            let saved_offset = match state.config.get("group_offset") {
                None => 0,
                Some(value) => usize::try_from(
                    value
                        .as_u64()
                        .context("the saved group_offset is not an integer")?,
                )?,
            };
            if let Some(requested) = args.group_offset {
                ensure!(
                    requested == saved_offset,
                    "resume keeps the saved group offset {saved_offset}, got --group-offset \
                     {requested}"
                );
            }
            group_offset = saved_offset;
            if group_offset != 0 {
                recipe["group_offset"] = json!(group_offset);
            }
            ensure!(
                state.config == recipe && state.seed == args.seed,
                "resume requires the saved training recipe and seed"
            );
            let same = checkpoint::same_datasets(&state.datasets, &datasets);
            ensure!(same || (args.extend_traces && verified_extension(&state.datasets, &args.traces, &datasets[0])?),
                "resume traces must match the checkpoint or append to its verified frozen lesson snapshot");
            if !same {
                dataset_events.push(json!({
                    "kind": "prefix-extension",
                    "at_step": state.step,
                    "previous_rows": state.extras["sampler"]["rows"],
                    "rows": data.len(),
                    "previous": state.datasets,
                    "current": datasets,
                    "sampler_version": runs::SAMPLER_VERSION,
                }));
            }
            let page = state
                .optimizer
                .as_ref()
                .context("checkpoint has no optimizer state")?;
            optimizer = optimizer.load_record(checkpoint::load_record(&state_dir, page, &device)?);
            start = state.step;
        } else {
            if args.continue_group_cursor {
                group_offset =
                    runs::parent_next_group(&state.config, &state.extras, state.step, group_count)?;
            }
            dataset_events.push(json!({
                "kind": "warm-start",
                "at_step": 0,
                "parent_step": state.step,
                "parent_model_sha256": state.model.sha256,
                "parent_datasets": state.datasets,
                "rows": data.len(),
                "sampler_version": runs::SAMPLER_VERSION,
            }));
        }
        parent = Some(ParentRef {
            path: path.display().to_string(),
            model_sha256: state.model.sha256.clone(),
            step: state.step,
            mode: if args.resume.is_some() {
                "resume"
            } else {
                "init-weights"
            }
            .into(),
            recipe: state.config.clone(),
            datasets: state.datasets.clone(),
        });
        model = checkpoint::load(model, path, &device)?;
    }
    if args.resume.is_none() && group_offset != 0 {
        recipe["group_offset"] = json!(group_offset);
    }
    // A finished expert run re-run on its last checkpoint only exports, so a
    // queue that lost the export (or the done marker) can finish the job.
    let export_only = start == args.steps && expert.is_some() && args.export_expert.is_some();
    ensure!(
        start < args.steps || export_only,
        "checkpoint already reached the requested step count"
    );

    // The expert plan is built from the live model, after every load: Burn's
    // load adopts the record's parameter ids.
    let expert_plan = match &expert {
        Some(run) => Some(ExpertTrainingPlan::new(&model, &run.module)?),
        None => None,
    };
    let mut groups = Groups::default();
    model.visit(&mut groups);
    let groups: Vec<_> = match &expert_plan {
        Some(plan) => {
            // One group: the expert's own parameters plus the shared
            // box-router tensors (gradient-masked to its column).
            let allowed: std::collections::BTreeSet<ParamId> = plan
                .exclusive_ids()
                .iter()
                .copied()
                .chain(plan.shared_ids())
                .collect();
            let mut selected = Group::default();
            for group in groups
                .layers
                .into_values()
                .chain(std::iter::once(groups.shared))
            {
                for (id, (values, moments)) in group.ids.into_iter().zip(group.sizes) {
                    if allowed.contains(&id) {
                        selected.ids.push(id);
                        selected.values += values;
                        selected.moment_values += moments;
                    }
                }
            }
            ensure!(
                selected.ids.len() == allowed.len(),
                "the expert plan names parameters the model does not have"
            );
            vec![selected]
        }
        None => {
            ensure!(
                groups.layers.len() == config.num_layers && !groups.shared.ids.is_empty(),
                "could not partition the requested trunk into trainable layers"
            );
            groups
                .layers
                .into_values()
                .rev()
                .chain(std::iter::once(groups.shared))
                .collect()
        }
    };
    let schedule = GroupSchedule::new(groups.len(), args.steps_per_group, group_offset)?;
    let full_cycles = if args.require_full_cycles {
        Some(schedule.require_full_cycles(start, args.steps)?)
    } else {
        None
    };
    let values: usize = groups.iter().map(|group| group.values).sum();
    let peak_group = groups
        .iter()
        .map(|group| group.values)
        .max()
        .context("no groups")?;
    let moments: usize = groups.iter().map(|group| group.moment_values).sum();
    out.emit(json!({
        "parameters": values, "selected_parameters_at_most": peak_group,
        "fp32_resident_weight_bytes": 4 * values,
        "fp32_gradient_bytes_at_most": 4 * peak_group,
        "fp32_factored_moment_bytes_at_most": 4 * moments,
        "groups": groups.len(), "rows": data.len(), "resumed_from": start,
    }));
    if args.telemetry || group_offset != 0 || args.require_full_cycles || args.continue_group_cursor
    {
        out.emit(json!({
            "group_schedule": {
                "schedule": runs::GROUP_SCHEDULE,
                "groups": schedule.groups,
                "steps_per_group": schedule.steps_per_group,
                "group_offset": schedule.offset,
                "first_group": schedule.group_at(start),
                "updates_per_group": schedule.updates_per_group(start, args.steps),
                "full_cycles": full_cycles,
            }
        }));
    }
    let groups: Vec<_> = groups
        .into_iter()
        .map(|group| TrainableSet::from_ids(group.ids))
        .collect();

    let trainer_source_sha256 = sha256_hex(TRAINER_SOURCE);
    let build = BuildProvenance::current();
    let mut early_stop = early_stop;
    let metric_source = match (&args.heldout_traces, &args.early_stop_metric_file) {
        (Some(path), _) => Some(MetricSource::Heldout(Box::new(LanguageBatch::load(
            path,
            None,
            config.context,
            args.seed,
        )?))),
        (None, Some(path)) => Some(MetricSource::File(path.clone())),
        (None, None) => None,
    };
    let parent_digest = parent.as_ref().map(|p: &ParentRef| p.model_sha256.clone());
    let label = args.label.clone().unwrap_or_else(|| "unlabeled".into());
    let mut life = match &args.run_dir {
        None => None,
        Some(dir) => {
            let manifest = json!({
                "trainer": "nim_distill_low_memory",
                "recipe": recipe,
                "seed": args.seed,
                "start_step": start,
                "target_step": args.steps,
                "traces": datasets,
                "parent_mode": parent.as_ref().map(|p: &ParentRef| p.mode.clone()),
                "parent_model_sha256": parent_digest,
                "sampler_version": runs::SAMPLER_VERSION,
                "intervention": {
                    "group_offset": group_offset,
                    "continue_group_cursor": args.continue_group_cursor,
                    "require_full_cycles": args.require_full_cycles,
                    "extend_traces": args.extend_traces,
                    "checkpoint_every": args.checkpoint_every,
                    "trace_preflight": preflight,
                    "early_stop": early_stop.as_ref().map(|stop| json!({
                        "window": args.early_stop_window,
                        "patience": stop.patience,
                        "min_delta": stop.min_delta,
                        "goal": stop.goal,
                        "metric_file": args.early_stop_metric_file,
                        "heldout_traces": args.heldout_traces,
                        "heldout_rows": args.heldout_traces.as_ref().map(|_| args.heldout_rows),
                    })),
                },
            });
            let manifest_digest = runs::manifest_digest(&manifest)?;
            let run_id = runs::run_id(&manifest_digest, parent_digest.as_deref(), &label);
            let record = RunRecord {
                format_version: runs::RUN_RECORD_FORMAT_VERSION,
                run_id,
                manifest_digest,
                label: label.clone(),
                hypothesis: args.hypothesis.clone(),
                state: RunState::Running,
                stop_reason: "running".into(),
                trainer: "nim_distill_low_memory".into(),
                command_line: std::env::args().collect(),
                build: build.clone(),
                trainer_source_sha256: Some(trainer_source_sha256.clone()),
                manifest,
                parent: parent.clone(),
                seed: args.seed,
                start_step: start,
                target_step: args.steps,
                completed_step: start,
                exposure: None,
                early_stop: None,
                checkpoints: Vec::new(),
                resources: ResourceRecord {
                    mem_available_kib_at_start: mem_available_at_start,
                    min_available_mib: args.min_available_mib,
                    ..ResourceRecord::default()
                },
                last_metrics: Value::Null,
                started_unix_secs: checkpoint::unix_now(),
                finished_unix_secs: None,
                wall_secs: None,
            };
            let tally = ExposureTally::new(groups.len(), data.len());
            let life = Lifecycle::start(dir, record, tally)?;
            out.emit(json!({"run": {"run_id": life.record.run_id, "dir": dir}}));
            Some(life)
        }
    };

    // Everything after the run directory is claimed reports its failure there.
    let outcome = (|| -> Result<String> {
        if let (Some(stop), Some(source)) = (early_stop.as_mut(), metric_source.as_ref()) {
            let incumbent = match source {
                MetricSource::Heldout(heldout) => Some(heldout_ce(
                    &model,
                    heldout,
                    args.heldout_rows,
                    args.seed,
                    start,
                )?),
                MetricSource::File(path) => runs::metric_at_step(path, start)?,
            };
            if let Some(value) = incumbent {
                stop.baseline(start, value)?;
                out.emit(json!({"early_stop": {"step": start, "baseline": value}}));
            }
        }
        let mut active = None;
        let rows = u64::try_from(data.len())?;
        let mut resources = ResourceRecord::default();
        for step in start..args.steps {
            let timer = Instant::now();
            let index = schedule.group_at(step);
            let trainable = &groups[index];
            if active != Some(index) {
                model = trainable.freeze(model);
                active = Some(index);
            }
            let seed = step_seed(args.seed, step);
            Training::seed(&device, seed);
            let row = usize::try_from(seed % rows)?;
            let mask = data.mask(row);
            let target_bytes = mask.iter().filter(|&&keep| keep > 0.0).count();
            let end = mask
                .iter()
                .rposition(|&keep| keep > 0.0)
                .context("empty completion mask")?
                + 1;
            let ids: Vec<_> = data.tokens(row)[..end]
                .iter()
                .copied()
                .map(i64::from)
                .collect();
            let input =
                Tensor::<Training, 1, Int>::from_ints(ids.as_slice(), &device).reshape([1, end]);
            let mask = Tensor::<Training, 1>::from_floats(&mask[..end], &device).reshape([1, end]);
            let output = model.specialist_step_boxes(input, mask, &[None], 0.0)?;
            ensure!(
                output.completion_ce.is_finite() && output.tokens_counted > 0,
                "step {} has no finite completion loss",
                step + 1
            );
            let mut grads = trainable.gradients::<Training, _>(&mut output.loss.backward(), &model);
            if let Some(plan) = &expert_plan {
                plan.mask_gradients::<Training>(&mut grads);
            }
            let norm = quality::global_grad_norm(&model, &grads);
            ensure!(
                norm.is_finite() && norm > 0.0,
                "step {} has invalid gradients",
                step + 1
            );
            if let Some(stats) = &stats {
                stats
                    .lock()
                    .map_err(|_| anyhow::anyhow!("the update statistics lock was poisoned"))?
                    .clear();
            }
            let frozen = match &expert_plan {
                Some(plan) => Some(plan.snapshot(&model)?),
                None => None,
            };
            model = optimizer.step(args.lr, model, grads);
            if let (Some(plan), Some(frozen)) = (&expert_plan, &frozen) {
                model = plan.restore_frozen(model, frozen)?;
            }
            let completed = step + 1;
            let update =
                match &stats {
                    Some(stats) => Some(UpdateTelemetry::of(&stats.lock().map_err(|_| {
                        anyhow::anyhow!("the update statistics lock was poisoned")
                    })?)),
                    None => None,
                };
            if let Some(update) = &update {
                ensure!(
                    update.finite(),
                    "step {completed} produced a non-finite update in {} of {} tensors; the \
                     weights in memory are not checkpointed",
                    update.nonfinite_tensors,
                    update.tensors
                );
            }
            let step_secs = timer.elapsed().as_secs_f64();
            resources.time_step(step_secs);
            let memory = runs::process_memory();
            let mut line = json!({
                "step": completed, "group": index, "completion_ce": output.completion_ce,
                "gradient_norm": norm, "sequence_bytes_and_markers": end,
            });
            let mut telemetry = update.as_ref().map_or(Value::Null, UpdateTelemetry::json);
            if let Some(fields) = telemetry.as_object_mut() {
                fields.insert("step_secs".into(), json!(step_secs));
                fields.insert("peak_rss_kib".into(), json!(memory.peak_rss_kib));
            }
            if args.telemetry {
                if let (Some(line), Some(fields)) = (line.as_object_mut(), telemetry.as_object()) {
                    line.extend(fields.clone());
                }
            }
            out.emit(line);
            if let Some(life) = life.as_mut() {
                let mut exposure =
                    Exposure::new(completed, row, table_row(row)?, target_bytes, index);
                if let Some(fields) = telemetry.as_object_mut() {
                    fields.insert("completion_ce".into(), json!(output.completion_ce));
                    fields.insert("gradient_norm".into(), json!(norm));
                }
                exposure.telemetry = telemetry.clone();
                life.exposure(&exposure)?;
                life.record.resources.updates_timed = resources.updates_timed;
                life.record.resources.step_secs_mean = resources.step_secs_mean;
                life.record.resources.step_secs_max = resources.step_secs_max;
                life.step(completed, telemetry)?;
            }
            if let Some(out_dir) = &args.out {
                if completed == args.steps
                    || args.checkpoint_every.is_some_and(|n| completed % n == 0)
                {
                    let write_timer = Instant::now();
                    fs::create_dir_all(out_dir)?;
                    let final_dir = out_dir.join(format!("step-{completed:08}"));
                    ensure!(
                        !final_dir.exists(),
                        "checkpoint directory already exists: {}",
                        final_dir.display()
                    );
                    let staging =
                        out_dir.join(format!(".step-{completed:08}-{}", std::process::id()));
                    fs::create_dir(&staging)?;
                    let model_file = checkpoint::save_record::<Training, _>(
                        model.clone().into_record(),
                        &staging,
                        "student",
                    )?;
                    let optimizer_file = checkpoint::save_record::<Training, _>(
                        optimizer.to_record(),
                        &staging.join("student.state"),
                        "optimizer",
                    )?;
                    let cursor = schedule.cursor_after(completed);
                    let mut extras = json!({
                        "group_cursor": {
                            "schedule": runs::GROUP_SCHEDULE,
                            "groups": schedule.groups,
                            "steps_per_group": schedule.steps_per_group,
                            "group_offset": schedule.offset,
                            "next_group": cursor.next_group,
                            "updates_into_group": cursor.updates_into_group,
                        },
                        "sampler": {
                            "version": runs::SAMPLER_VERSION,
                            "rows": data.len(),
                            "shuffle_seed": args.seed,
                        },
                        "dataset_events": dataset_events,
                        "build_provenance": build,
                        "trainer_source_sha256": trainer_source_sha256,
                    });
                    let release_id =
                        runs::release_id(&model_file.sha256, parent_digest.as_deref(), &label);
                    if let Some(life) = &life {
                        extras["run"] = json!({
                            "run_id": life.record.run_id,
                            "label": label,
                            "release_id": release_id,
                        });
                    }
                    let optimizer_sha256 = optimizer_file.sha256.clone();
                    let model_sha256 = model_file.sha256.clone();
                    TrainState {
                        format_version: checkpoint::STATE_FORMAT_VERSION,
                        kind: "student".into(),
                        step: completed,
                        seed: args.seed,
                        host_rng: json!(null),
                        config: recipe.clone(),
                        build: checkpoint::BuildInfo::current(),
                        datasets: datasets.clone(),
                        model: model_file,
                        optimizer: Some(optimizer_file),
                        ema: None,
                        head: None,
                        head_optimizer: None,
                        extras,
                        saved_unix_secs: checkpoint::unix_now(),
                    }
                    .write(&staging.join("student.state"))?;
                    ensure!(
                        args.fail_before_publish != Some(completed),
                        "recovery drill: failing after staging step {completed} and before \
                         publishing it"
                    );
                    fs::rename(&staging, &final_dir)?;
                    fs::File::open(out_dir)?.sync_all()?;
                    let mut line = json!({"checkpoint": final_dir.join("student.mpk")});
                    let write_secs = write_timer.elapsed().as_secs_f64();
                    let bytes = runs::dir_bytes(&final_dir)?;
                    let mem_available_kib = runs::mem_available_kib().ok();
                    if args.telemetry {
                        if let Some(fields) = line.as_object_mut() {
                            fields.insert("write_secs".into(), json!(write_secs));
                            fields.insert("bytes".into(), json!(bytes));
                            fields.insert("mem_available_kib".into(), json!(mem_available_kib));
                            fields.insert(
                                "peak_rss_kib".into(),
                                json!(runs::process_memory().peak_rss_kib),
                            );
                        }
                    }
                    out.emit(line);
                    if let Some(life) = life.as_mut() {
                        life.checkpoint(CheckpointRecord {
                            step: completed,
                            path: final_dir.join("student.mpk").display().to_string(),
                            model_sha256,
                            optimizer_sha256: Some(optimizer_sha256),
                            release_id,
                            bytes,
                            write_secs,
                            mem_available_kib,
                            parameter_sha256: Some(runs::parameter_digest(&model)),
                        })?;
                    }
                }
            }
            if let (Some(stop), Some(source), Some(window)) = (
                early_stop.as_mut(),
                metric_source.as_ref(),
                args.early_stop_window,
            ) {
                if completed % window == 0 {
                    let value = match source {
                        MetricSource::Heldout(heldout) => {
                            heldout_ce(&model, heldout, args.heldout_rows, args.seed, completed)?
                        }
                        MetricSource::File(path) => {
                            wait_for_metric(path, completed, args.early_stop_wait_secs)?
                        }
                    };
                    let verdict = stop.observe(completed, value);
                    out.emit(json!({"early_stop": {
                        "step": completed,
                        "value": value.is_finite().then_some(value),
                        "stale_windows": stop.stale_windows,
                        "best_step": stop.best.map(|(at, _)| at),
                    }}));
                    if let Some(reason) = verdict {
                        out.emit(json!({"stop": reason}));
                        return Ok(reason);
                    }
                }
            }
        }
        if let (Some(run), Some(dir)) = (&expert, &args.export_expert) {
            let part = modules::export_expert(
                &model,
                &run.module,
                dir,
                &run.store.base.base_digest,
                json!({
                    "trainer": "nim_distill_low_memory",
                    "step": args.steps,
                    "seed": args.seed,
                    "recipe": recipe,
                    "traces": datasets,
                    "trainer_source_sha256": trainer_source_sha256,
                }),
            )?;
            let exported = json!({
                "module": run.module.to_string(),
                "dir": dir.join(run.module.rel_dir()),
                "module_digest": part.module_digest,
                "trained_against_base": part.trained_against_base,
                "parameters": part.parameters,
                "files": part.files.len(),
            });
            if let Some(marker) = &args.done_marker {
                modules::write_json(
                    marker,
                    &json!({
                        "schema": "specialist-done/1",
                        "step": args.steps,
                        "exported": exported,
                        "finished_unix_secs": checkpoint::unix_now(),
                    }),
                )?;
            }
            out.emit(json!({ "exported_expert": exported }));
        }
        Ok("target-step-reached".into())
    })();

    let early_report = early_stop.as_ref().map(EarlyStop::report);
    match (outcome, life.as_mut()) {
        (Ok(reason), Some(life)) => {
            let summary = life.finish(RunState::Complete, reason, early_report)?;
            out.emit(json!({ "run": summary }));
        }
        (Ok(_), None) => {}
        (Err(err), Some(life)) => {
            let reason = format!("error: {err:#}");
            if let Err(record_err) = life.finish(RunState::Failed, reason, early_report) {
                return Err(err.context(format!(
                    "the run record could not be updated either: {record_err:#}"
                )));
            }
            return Err(err);
        }
        (Err(err), None) => return Err(err),
    }
    Ok(out.lines)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Burn's backend RNG is process-global: seeded runs must not overlap.
    fn serial() -> std::sync::MutexGuard<'static, ()> {
        static LOCK: Mutex<()> = Mutex::new(());
        LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn scratch(name: &str) -> Result<PathBuf> {
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let unique = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "nim-low-memory-{name}-{}-{unique}",
            std::process::id()
        ));
        if dir.exists() {
            fs::remove_dir_all(&dir)?;
        }
        fs::create_dir_all(&dir)?;
        Ok(dir)
    }

    /// A four-layer student small enough to train in a debug test.
    fn tiny_config(dir: &Path) -> Result<PathBuf> {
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
            ..StudentConfig::default()
        };
        let path = dir.join("config.json");
        fs::write(&path, serde_json::to_vec(&config)?)?;
        Ok(path)
    }

    /// Four-choice lessons; `skewed` makes every answer `A`.
    fn traces(dir: &Path, name: &str, rows: usize, skewed: bool) -> Result<PathBuf> {
        let mut text = String::new();
        for k in 0..rows {
            let letter = if skewed {
                'A'
            } else {
                ['A', 'B', 'C', 'D'][k % 4]
            };
            let prompt = format!("Q{k}?\nA. a{k}\nB. b\nC. c\nD. d\nAnswer:\n");
            text.push_str(
                &json!({"id": format!("q{k}"), "prompt": prompt, "completion": letter.to_string(), "source": "unit"})
                    .to_string(),
            );
            text.push('\n');
        }
        let path = dir.join(name);
        fs::write(&path, text)?;
        Ok(path)
    }

    fn args(config: &Path, traces: &Path, extra: &[&str]) -> Result<Args> {
        let mut argv = vec![
            "nim_distill_low_memory".to_string(),
            "--config".into(),
            config.display().to_string(),
            "--traces".into(),
            traces.display().to_string(),
            "--steps-per-group".into(),
            "1".into(),
        ];
        argv.extend(extra.iter().map(|a| a.to_string()));
        Ok(Args::try_parse_from(argv)?)
    }

    fn parsed(lines: &[String]) -> Result<Vec<Value>> {
        lines
            .iter()
            .map(|line| serde_json::from_str(line).context("stdout line is JSON"))
            .collect()
    }

    fn steps_of(lines: &[Value]) -> Vec<Value> {
        lines
            .iter()
            .filter(|line| line.get("step").is_some())
            .cloned()
            .collect()
    }

    /// Same updates, to the bit: identical step, group, sequence, loss and
    /// gradient norm. The floats are printed in their shortest round-trip
    /// form, so equal text is equal bits.
    fn assert_same_updates(a: &[Value], b: &[Value]) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            for key in [
                "step",
                "group",
                "sequence_bytes_and_markers",
                "completion_ce",
                "gradient_norm",
            ] {
                assert_eq!(x[key], y[key], "{key}: {x} vs {y}");
            }
        }
    }

    /// A checkpoint's weights by value, independent of the random parameter
    /// ids its file embeds.
    fn weights_digest(config: &Path, checkpoint: &Path) -> Result<String> {
        let config: StudentConfig = serde_json::from_slice(&fs::read(config)?)?;
        let device = Default::default();
        let model = checkpoint::load(Student::new(&config, &device)?, checkpoint, &device)?;
        Ok(runs::parameter_digest(&model))
    }

    #[test]
    fn test_default_output_keeps_the_historical_shape() -> Result<()> {
        let _guard = serial();
        let dir = scratch("default")?;
        let config = tiny_config(&dir)?;
        let traces = traces(&dir, "t.jsonl", 8, false)?;
        let lines = parsed(&run(args(&config, &traces, &["--steps", "3"])?)?)?;
        assert_eq!(lines.len(), 4, "{lines:?}");
        let keys: Vec<&String> = lines[0].as_object().context("object")?.keys().collect();
        assert_eq!(keys.len(), 8);
        for line in &lines[1..] {
            let mut keys: Vec<&str> = line
                .as_object()
                .context("object")?
                .keys()
                .map(String::as_str)
                .collect();
            keys.sort_unstable();
            assert_eq!(
                keys,
                [
                    "completion_ce",
                    "gradient_norm",
                    "group",
                    "sequence_bytes_and_markers",
                    "step"
                ]
            );
        }
        let groups: Vec<u64> = lines[1..]
            .iter()
            .filter_map(|l| l["group"].as_u64())
            .collect();
        assert_eq!(groups, [0, 1, 2]);
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn test_group_cursor_continues_and_full_cycles_are_enforced() -> Result<()> {
        let _guard = serial();
        let dir = scratch("cursor")?;
        let config = tiny_config(&dir)?;
        let traces = traces(&dir, "t.jsonl", 8, false)?;
        let out = dir.join("parent");
        let out_text = out.display().to_string();
        run(args(
            &config,
            &traces,
            &["--steps", "3", "--out", &out_text],
        )?)?;
        let parent = out.join("step-00000003/student.mpk");
        let state = TrainState::for_model(&parent)?.context("state")?;
        assert_eq!(state.extras["group_cursor"]["next_group"], 3);
        assert_eq!(state.extras["sampler"]["version"], runs::SAMPLER_VERSION);
        assert_eq!(
            state.config.get("group_offset"),
            None,
            "default recipe unchanged"
        );

        // A fresh warm start restarts at group 0; a continued one picks up at 3.
        let parent_text = parent.display().to_string();
        let child = dir.join("child");
        let child_text = child.display().to_string();
        let lines = parsed(&run(args(
            &config,
            &traces,
            &[
                "--steps",
                "3",
                "--init-weights",
                &parent_text,
                "--continue-group-cursor",
                "--out",
                &child_text,
            ],
        )?)?)?;
        let groups: Vec<u64> = steps_of(&lines)
            .iter()
            .filter_map(|l| l["group"].as_u64())
            .collect();
        assert_eq!(groups, [3, 4, 0]);
        let child_state =
            TrainState::for_model(&child.join("step-00000003/student.mpk"))?.context("state")?;
        assert_eq!(child_state.config["group_offset"], 3);
        assert_eq!(child_state.extras["group_cursor"]["next_group"], 1);
        assert_eq!(
            child_state.extras["dataset_events"][0]["kind"],
            "warm-start"
        );

        // Resuming the offset run keeps its offset without being told.
        let resumed = parsed(&run(args(
            &config,
            &traces,
            &[
                "--steps",
                "5",
                "--resume",
                &child
                    .join("step-00000003/student.mpk")
                    .display()
                    .to_string(),
            ],
        )?)?)?;
        let groups: Vec<u64> = steps_of(&resumed)
            .iter()
            .filter_map(|l| l["group"].as_u64())
            .collect();
        assert_eq!(groups, [1, 2]);

        let err = run(args(
            &config,
            &traces,
            &["--steps", "3", "--require-full-cycles"],
        )?)
        .err()
        .context("3 updates over 5 groups must be refused")?
        .to_string();
        assert!(err.contains("end at step 5"), "{err}");
        let lines = parsed(&run(args(
            &config,
            &traces,
            &["--steps", "5", "--require-full-cycles"],
        )?)?)?;
        assert_eq!(lines[1]["group_schedule"]["full_cycles"], 1);
        assert!(run(args(
            &config,
            &traces,
            &["--steps", "2", "--group-offset", "5"]
        )?)
        .is_err());
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn test_preflight_memory_budget_and_telemetry() -> Result<()> {
        let _guard = serial();
        let dir = scratch("preflight")?;
        let config = tiny_config(&dir)?;
        let skewed = traces(&dir, "skewed.jsonl", 24, true)?;
        let err = run(args(
            &config,
            &skewed,
            &["--steps", "1", "--trace-preflight"],
        )?)
        .err()
        .context("an all-A lesson set must be refused")?
        .to_string();
        assert!(
            err.contains("source unit") && err.contains("100.0%"),
            "{err}"
        );
        let lines = parsed(&run(args(
            &config,
            &skewed,
            &["--steps", "1", "--trace-preflight", "--allow-letter-skew"],
        )?)?)?;
        assert_eq!(
            lines[0]["trace_preflight"]["overall"]["majority_share"],
            1.0
        );
        let balanced = traces(&dir, "balanced.jsonl", 24, false)?;
        run(args(
            &config,
            &balanced,
            &["--steps", "1", "--trace-preflight"],
        )?)?;

        let err = run(args(
            &config,
            &balanced,
            &["--steps", "1", "--min-available-mib", "999999999"],
        )?)
        .err()
        .context("an impossible budget must be refused")?
        .to_string();
        assert!(err.contains("memory preflight"), "{err}");

        let plain = parsed(&run(args(&config, &balanced, &["--steps", "2"])?)?)?;
        let out = dir.join("telemetry").display().to_string();
        let measured = parsed(&run(args(
            &config,
            &balanced,
            &["--steps", "2", "--telemetry", "--out", &out],
        )?)?)?;
        let (plain, measured) = (steps_of(&plain), steps_of(&measured));
        // Telemetry observes the update; it does not change it.
        assert_same_updates(&plain, &measured);
        for b in &measured {
            assert_eq!(b["finite_update"], true);
            let relative = b["relative_update_rms"].as_f64().context("relative")?;
            assert!(relative > 0.0 && relative < 0.05, "{relative}");
            assert!(b["peak_rss_kib"].as_u64().is_some_and(|kib| kib > 0));
        }
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn test_run_dir_records_exposure_lifecycle_and_identity() -> Result<()> {
        let _guard = serial();
        let dir = scratch("rundir")?;
        let config = tiny_config(&dir)?;
        let traces = traces(&dir, "t.jsonl", 12, false)?;
        let run_dir = dir.join("run");
        let run_text = run_dir.display().to_string();
        let out = dir.join("out").display().to_string();
        let extra = [
            "--steps",
            "5",
            "--run-dir",
            &run_text,
            "--label",
            "unit",
            "--hypothesis",
            "records work",
            "--out",
            &out,
            "--checkpoint-every",
            "5",
        ];
        let lines = parsed(&run(args(&config, &traces, &extra)?)?)?;
        let record = RunRecord::read(&RunRecord::path(&run_dir))?;
        assert_eq!(record.state, RunState::Complete);
        assert_eq!(record.stop_reason, "target-step-reached");
        assert_eq!(record.completed_step, 5);
        assert_eq!(record.hypothesis.as_deref(), Some("records work"));
        assert!(record.run_id.starts_with("run-"));
        assert_eq!(
            lines.last().context("run line")?["run"]["run_id"],
            record.run_id
        );
        let exposure = record.exposure.as_ref().context("exposure")?;
        assert_eq!(exposure.updates, 5);
        assert_eq!(exposure.untouched_groups, 0);
        assert!(exposure.group_updates.values().all(|count| *count == 1));
        assert_eq!(exposure.target_letters.values().sum::<usize>(), 5);
        // Single-letter answers: each update supervises the letter and EOS.
        assert_eq!(exposure.nonpad_target_bytes, 10);
        assert_eq!(record.checkpoints.len(), 1);
        let checkpoint = &record.checkpoints[0];
        assert!(checkpoint.release_id.starts_with("rel-") && checkpoint.bytes > 0);
        assert_eq!(
            checkpoint.parameter_sha256.as_deref(),
            Some(weights_digest(&config, Path::new(&checkpoint.path))?.as_str())
        );
        assert!(record.resources.step_secs_mean.is_some());
        assert!(record.build.source_diff_digest.len() > 4);
        assert_eq!(
            record.trainer_source_sha256.as_deref(),
            Some(sha256_hex(TRAINER_SOURCE).as_str())
        );
        let ledger = fs::read_to_string(run_dir.join("exposure.jsonl"))?;
        let entries: Vec<Exposure> = ledger
            .lines()
            .map(serde_json::from_str)
            .collect::<std::result::Result<_, _>>()?;
        assert_eq!(entries.len(), 5);
        assert!(entries
            .iter()
            .all(|e| e.sampler_version == runs::SAMPLER_VERSION
                && e.target_bytes == 2
                && e.telemetry["finite_update"] == true));
        let heartbeat = Heartbeat::read(&Heartbeat::path(&run_dir))?;
        assert_eq!(heartbeat.state, RunState::Complete);
        assert_eq!(heartbeat.last_durable_step, Some(5));
        let state = TrainState::for_model(Path::new(&checkpoint.path))?.context("state")?;
        assert_eq!(
            state.extras["run"]["release_id"],
            checkpoint.release_id.as_str()
        );
        assert_eq!(
            state.extras["build_provenance"]["build"]["crate_version"],
            "0.1.0"
        );

        // The same experiment under the same label gets the same id; the
        // earlier record is archived, not overwritten.
        let out2 = dir.join("out2").display().to_string();
        let again = [
            "--steps",
            "5",
            "--run-dir",
            &run_text,
            "--label",
            "unit",
            "--hypothesis",
            "records work",
            "--out",
            &out2,
            "--checkpoint-every",
            "5",
        ];
        run(args(&config, &traces, &again)?)?;
        let repeat = RunRecord::read(&RunRecord::path(&run_dir))?;
        assert_eq!(repeat.run_id, record.run_id);
        // The repeat trained the same weights; only the file's random
        // parameter ids differ.
        assert_eq!(
            repeat.checkpoints[0].parameter_sha256,
            checkpoint.parameter_sha256
        );
        assert_eq!(fs::read_dir(run_dir.join("history"))?.count(), 1);
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn test_interrupted_publish_leaves_the_last_durable_step_resumable() -> Result<()> {
        let _guard = serial();
        let dir = scratch("fault")?;
        let config = tiny_config(&dir)?;
        let traces = traces(&dir, "t.jsonl", 12, false)?;
        let whole = dir.join("whole").display().to_string();
        let reference = steps_of(&parsed(&run(args(
            &config,
            &traces,
            &["--steps", "6", "--out", &whole, "--checkpoint-every", "2"],
        )?)?)?);

        let broken = dir.join("broken");
        let broken_text = broken.display().to_string();
        let run_dir = dir.join("run").display().to_string();
        let err = run(args(
            &config,
            &traces,
            &[
                "--steps",
                "6",
                "--out",
                &broken_text,
                "--checkpoint-every",
                "2",
                "--run-dir",
                &run_dir,
                "--fail-before-publish",
                "4",
            ],
        )?)
        .err()
        .context("the drill must fail the run")?
        .to_string();
        assert!(err.contains("recovery drill"), "{err}");
        // The weight file of step 4 never became discoverable.
        assert!(broken.join("step-00000002/student.mpk").exists());
        assert!(!broken.join("step-00000004").exists());
        let entries = fs::read_dir(&broken)?.collect::<std::io::Result<Vec<_>>>()?;
        let staged = entries
            .iter()
            .filter(|entry| {
                entry
                    .file_name()
                    .to_string_lossy()
                    .starts_with(".step-00000004")
            })
            .count();
        assert_eq!(staged, 1, "the unpublished staging directory stays hidden");
        let heartbeat = Heartbeat::read(&Heartbeat::path(Path::new(&run_dir)))?;
        assert_eq!(heartbeat.state, RunState::Failed);
        assert_eq!(heartbeat.last_durable_step, Some(2));
        assert_eq!(heartbeat.last_completed_step, 4);
        let record = RunRecord::read(&RunRecord::path(Path::new(&run_dir)))?;
        assert_eq!(record.state, RunState::Failed);
        assert!(record.stop_reason.contains("recovery drill"));

        // A corrupt optimizer is refused before anything is written.
        let durable = broken.join("step-00000002/student.mpk");
        let optimizer = broken.join("step-00000002/student.state/optimizer.mpk");
        let original = fs::read(&optimizer)?;
        let mut corrupt = original.clone();
        if let Some(byte) = corrupt.last_mut() {
            *byte ^= 0xff;
        }
        fs::write(&optimizer, &corrupt)?;
        let resumed_out = dir.join("resumed").display().to_string();
        let durable_text = durable.display().to_string();
        let err = run(args(
            &config,
            &traces,
            &[
                "--steps",
                "6",
                "--resume",
                &durable_text,
                "--out",
                &resumed_out,
            ],
        )?)
        .err()
        .context("a corrupt optimizer must be refused")?
        .to_string();
        assert!(err.contains("corrupted"), "{err}");
        assert!(!Path::new(&resumed_out).exists());
        fs::write(&optimizer, &original)?;

        // Resuming from the last durable step replays the uninterrupted run
        // to the bit: rows, groups, losses, gradient norms and weights.
        let resumed = steps_of(&parsed(&run(args(
            &config,
            &traces,
            &[
                "--steps",
                "6",
                "--resume",
                &durable_text,
                "--out",
                &resumed_out,
                "--checkpoint-every",
                "2",
            ],
        )?)?)?);
        assert_same_updates(&resumed, reference.get(2..).context("reference steps")?);
        let last = "step-00000006/student.mpk";
        assert_eq!(
            weights_digest(&config, &Path::new(&resumed_out).join(last))?,
            weights_digest(&config, &Path::new(&whole).join(last))?
        );
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn test_early_stop_on_heldout_ce_and_metric_file() -> Result<()> {
        let _guard = serial();
        let dir = scratch("early")?;
        let config = tiny_config(&dir)?;
        let heldout = traces(&dir, "heldout.jsonl", 6, false)?;
        let traces = traces(&dir, "t.jsonl", 12, false)?;
        let run_dir = dir.join("run").display().to_string();
        let heldout_text = heldout.display().to_string();
        // An absurd min delta means no window can improve: stop after two.
        let lines = parsed(&run(args(
            &config,
            &traces,
            &[
                "--steps",
                "10",
                "--early-stop-window",
                "2",
                "--early-stop-patience",
                "2",
                "--early-stop-min-delta",
                "1000",
                "--heldout-traces",
                &heldout_text,
                "--heldout-rows",
                "4",
                "--run-dir",
                &run_dir,
            ],
        )?)?)?;
        assert_eq!(steps_of(&lines).len(), 4);
        let record = RunRecord::read(&RunRecord::path(Path::new(&run_dir)))?;
        assert_eq!(record.state, RunState::Complete);
        assert!(
            record.stop_reason.starts_with("early-stop"),
            "{}",
            record.stop_reason
        );
        assert_eq!(record.completed_step, 4);
        let early = record.early_stop.context("early-stop report")?;
        assert_eq!(early["history"][0]["baseline"], true);

        // An evaluator's file: dev score 16 at the parent, then 17, 15, 15.
        let metric = dir.join("dev.jsonl");
        fs::write(
            &metric,
            "{\"step\":0,\"value\":16}\n{\"step\":2,\"value\":17}\n{\"step\":4,\"value\":15}\n{\"step\":6,\"value\":15}\n",
        )?;
        let out = dir.join("out").display().to_string();
        let metric_text = metric.display().to_string();
        let lines = parsed(&run(args(
            &config,
            &traces,
            &[
                "--steps",
                "10",
                "--early-stop-window",
                "2",
                "--early-stop-metric-file",
                &metric_text,
                "--out",
                &out,
                "--checkpoint-every",
                "2",
            ],
        )?)?)?;
        assert_eq!(steps_of(&lines).len(), 6);
        let stop = lines
            .iter()
            .find_map(|l| l["stop"].as_str())
            .context("stop line")?;
        assert!(stop.contains("17 at step 2"), "{stop}");
        // A missing score for a window's checkpoint is an error, not a pass.
        let out = dir.join("out-missing").display().to_string();
        let err = run(args(
            &config,
            &traces,
            &[
                "--steps",
                "10",
                "--early-stop-window",
                "4",
                "--early-stop-metric-file",
                &metric_text,
                "--out",
                &out,
                "--checkpoint-every",
                "2",
            ],
        )?)
        .err()
        .context("missing metric must fail")?
        .to_string();
        assert!(err.contains("no early-stop metric for step 8"), "{err}");
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn test_identical_runs_and_a_resume_are_bit_identical() -> Result<()> {
        let _guard = serial();
        let dir = scratch("bits")?;
        let config = tiny_config(&dir)?;
        let traces = traces(&dir, "t.jsonl", 12, false)?;
        let train = |name: &str, extra: &[&str]| -> Result<Vec<Value>> {
            let out = dir.join(name).display().to_string();
            let mut all = vec!["--steps", "6", "--out", &out, "--checkpoint-every", "3"];
            all.extend_from_slice(extra);
            Ok(steps_of(&parsed(&run(args(&config, &traces, &all)?)?)?))
        };
        // Six updates over five groups: group 0 comes round again, so the
        // second visit reads optimizer moments the first one wrote.
        let first = train("first", &[])?;
        let second = train("second", &[])?;
        assert_eq!(first.len(), 6);
        assert_same_updates(&first, &second);
        let last = "step-00000006/student.mpk";
        let weights = weights_digest(&config, &dir.join("first").join(last))?;
        assert_eq!(
            weights,
            weights_digest(&config, &dir.join("second").join(last))?
        );

        // A resume from step 3 continues the first run exactly. It keeps the
        // checkpoint's parameter ids, so even the weight file is the same.
        let parent = dir.join("first/step-00000003/student.mpk");
        let resumed = train("resumed", &["--resume", &parent.display().to_string()])?;
        assert_same_updates(&resumed, first.get(3..).context("first run steps")?);
        assert_eq!(
            weights,
            weights_digest(&config, &dir.join("resumed").join(last))?
        );
        assert!(
            fs::read(dir.join("resumed").join(last))? == fs::read(dir.join("first").join(last))?,
            "the resumed weight file differs from the uninterrupted one"
        );
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    /// Where [`child_run_for_the_process_test`] writes its result. Unset, the
    /// child does nothing.
    const CHILD_OUT: &str = "NIM_LOW_MEMORY_DETERMINISM_CHILD_OUT";

    /// Five updates on the fixture: the step lines and the final weights.
    fn fixture_run(dir: &Path) -> Result<Value> {
        fs::create_dir_all(dir)?;
        let config = tiny_config(dir)?;
        let traces = traces(dir, "t.jsonl", 12, false)?;
        let out = dir.join("out");
        let out_text = out.display().to_string();
        let lines = run(args(
            &config,
            &traces,
            &["--steps", "5", "--out", &out_text],
        )?)?;
        let weights = weights_digest(&config, &out.join("step-00000005/student.mpk"))?;
        Ok(json!({ "steps": steps_of(&parsed(&lines)?), "weights": weights }))
    }

    /// The child half of `test_runs_match_across_processes_and_thread_counts`,
    /// which re-runs this test binary on it alone. A plain test run (no
    /// `CHILD_OUT`) has nothing to do.
    #[test]
    fn child_run_for_the_process_test() -> Result<()> {
        let Some(path) = std::env::var_os(CHILD_OUT) else {
            return Ok(());
        };
        let _guard = serial();
        let dir = scratch("child")?;
        fs::write(path, fixture_run(&dir)?.to_string())?;
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    /// Each process has its own address layout, hash seeds and parameter
    /// ids, and this one has also run other tests first; the bits depend on
    /// none of that. The contract is per thread count.
    #[test]
    fn test_runs_match_across_processes_and_thread_counts() -> Result<()> {
        let _guard = serial();
        let dir = scratch("processes")?;
        let exe = std::env::current_exe().context("locate the test binary")?;
        let child = |label: &str, threads: Option<&str>| -> Result<Value> {
            let out = dir.join(format!("{label}.json"));
            let mut command = std::process::Command::new(&exe);
            command
                .args([
                    "--exact",
                    "tests::child_run_for_the_process_test",
                    "--test-threads=1",
                ])
                .env(CHILD_OUT, &out);
            if let Some(threads) = threads {
                command
                    .env("RAYON_NUM_THREADS", threads)
                    .env("MATMUL_NUM_THREADS", threads);
            }
            let output = command.output().context("run the child test")?;
            ensure!(
                output.status.success(),
                "child {label} failed: {}",
                String::from_utf8_lossy(&output.stdout)
            );
            Ok(serde_json::from_slice(&fs::read(&out)?)?)
        };
        for threads in ["1", "4"] {
            assert_eq!(
                child(&format!("{threads}-a"), Some(threads))?,
                child(&format!("{threads}-b"), Some(threads))?,
                "{threads} threads, two processes"
            );
        }
        // Inheriting this process's thread settings, a fresh process matches
        // a run made here after the other tests.
        let here = fixture_run(&dir.join("here"))?;
        assert_eq!(here["steps"].as_array().map(Vec::len), Some(5));
        assert_eq!(child("inherited", None)?, here);
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    /// A trained checkpoint's per-module digests, built from the run's own
    /// training config.
    fn checkpoint_digests(
        config: &StudentConfig,
        checkpoint: &Path,
    ) -> Result<modules::ModuleDigests> {
        let device = Default::default();
        let model = checkpoint::load(Student::new(config, &device)?, checkpoint, &device)?;
        modules::module_digests(&model)
    }

    #[test]
    fn test_wait_for_base_pauses_until_the_base_exists() -> Result<()> {
        let dir = scratch("wait")?;
        let config = tiny_config(&dir)?;
        let traces = traces(&dir, "t.jsonl", 4, false)?;
        let store = dir.join("store").display().to_string();
        let parsed = args(
            &config,
            &traces,
            &[
                "--steps",
                "1",
                "--train-expert",
                "coding/ruby",
                "--base-modules",
                &store,
                "--wait-for-base",
            ],
        )?;
        assert_eq!(base_pause(&parsed, 100), Some(100 + BASE_WAIT_SECS));
        let base: StudentConfig = serde_json::from_slice(&fs::read(&config)?)?;
        let device = Default::default();
        modules::export_student(
            &Student::new(&base, &device)?,
            &dir.join("store"),
            Value::Null,
        )?;
        assert_eq!(base_pause(&parsed, 100), None);
        let plain = args(&config, &traces, &["--steps", "1"])?;
        assert_eq!(base_pause(&plain, 100), None);
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    /// Expert-only training on a frozen base: three updates to a grown
    /// `coding/ruby`, the base and every stored expert bit-identical, the
    /// expert changed, a resume bit-identical, and an export of the expert's
    /// files alone.
    #[test]
    fn test_expert_only_training_freezes_the_rest_and_resumes_exactly() -> Result<()> {
        let _guard = serial();
        let dir = scratch("expert")?;
        let base_config_path = tiny_config(&dir)?;
        let traces = traces(&dir, "t.jsonl", 12, false)?;
        let base_config: StudentConfig = serde_json::from_slice(&fs::read(&base_config_path)?)?;
        // Two stores of one base: the second run must grow ruby afresh, as
        // the first did, rather than load the first run's export.
        let store_dir = dir.join("store");
        let twin_dir = dir.join("twin");
        let device = Default::default();
        Training::seed(&device, 3);
        let base_model = Student::new(&base_config, &device)?;
        modules::export_student(&base_model, &store_dir, Value::Null)?;
        modules::export_student(&base_model, &twin_dir, Value::Null)?;
        let store = ModuleStore::open(&store_dir)?;
        let before = store.manifest();
        let config = store_dir.join(modules::CONFIG_FILE);
        let train_in = |store: &Path, name: &str, extra: &[&str]| -> Result<Vec<Value>> {
            let store_text = store.display().to_string();
            let out = dir.join(name).display().to_string();
            let marker = dir.join(name).join("DONE.json").display().to_string();
            let mut all = vec![
                "--steps",
                "3",
                "--out",
                &out,
                "--checkpoint-every",
                "1",
                "--train-expert",
                "coding/ruby",
                "--base-modules",
                &store_text,
                "--export-expert",
                &store_text,
                "--done-marker",
                &marker,
            ];
            all.extend_from_slice(extra);
            parsed(&run(args(&config, &traces, &all)?)?)
        };
        let train = |name: &str, extra: &[&str]| train_in(&store_dir, name, extra);
        let store_text = store_dir.display().to_string();
        let lines = train("first", &[])?;
        let first = steps_of(&lines);
        assert_eq!(first.len(), 3);
        assert!(first.iter().all(|line| line["group"] == 0));
        assert!(lines
            .iter()
            .any(|line| line.get("exported_expert").is_some()));
        assert!(dir.join("first/DONE.json").is_file());

        // The training config: the base composed with ruby alone.
        let ruby = ModuleId::parse("coding/ruby")?;
        let request = ComposeRequest {
            modules: Vec::new(),
            grow: Some(ruby.clone()),
            layout: LayoutPolicy::Minimal,
        };
        let train_config = store.composed_config(&request)?;
        Training::seed(&device, 42);
        let grown = store.load_into(Student::new(&train_config, &device)?, &request)?;
        let start = modules::module_digests(&grown)?;
        assert_eq!(start.base, store.base.base_digest);
        for step in 1..=3 {
            let digests = checkpoint_digests(
                &train_config,
                &dir.join(format!("first/step-{step:08}/student.mpk")),
            )?;
            assert_eq!(digests.base, store.base.base_digest, "base at step {step}");
            assert_ne!(
                digests.experts.get(&ruby),
                start.experts.get(&ruby),
                "ruby moved by step {step}"
            );
        }

        // Only ruby's files appeared; every earlier file is untouched.
        let after = ModuleStore::open(&store_dir)?;
        assert_eq!(after.experts.len(), before.domains.len() + 1);
        let now = after.manifest();
        for file in &before.files {
            assert!(now.files.contains(file), "{} changed", file.path);
        }
        let added: Vec<&str> = now
            .files
            .iter()
            .filter(|f| !before.files.contains(f))
            .map(|f| f.path.as_str())
            .collect();
        assert!(!added.is_empty());
        assert!(
            added.iter().all(|p| p.starts_with("experts/coding/ruby/")),
            "{added:?}"
        );
        let exported = after.experts.get(&ruby).context("ruby exported")?;
        let last = checkpoint_digests(&train_config, &dir.join("first/step-00000003/student.mpk"))?;
        assert_eq!(Some(&exported.module_digest), last.experts.get(&ruby));

        // A second identical run and a resume from step 1 are bit-identical.
        let second = steps_of(&train_in(&twin_dir, "second", &[])?);
        assert_same_updates(&first, &second);
        assert_eq!(
            checkpoint_digests(&train_config, &dir.join("second/step-00000003/student.mpk"))?,
            last
        );
        let parent = dir.join("first/step-00000001/student.mpk");
        let resumed = steps_of(&train(
            "resumed",
            &["--resume", &parent.display().to_string()],
        )?);
        assert_same_updates(&resumed, first.get(1..).context("first run steps")?);
        let resumed_last = checkpoint_digests(
            &train_config,
            &dir.join("resumed/step-00000003/student.mpk"),
        )?;
        assert_eq!(resumed_last, last);

        // Re-running the finished job on its last checkpoint only exports.
        fs::remove_file(dir.join("first/DONE.json"))?;
        let final_checkpoint = dir.join("first/step-00000003/student.mpk");
        let out = dir.join("first").display().to_string();
        let marker = dir.join("first/DONE.json").display().to_string();
        let again = parsed(&run(args(
            &config,
            &traces,
            &[
                "--steps",
                "3",
                "--out",
                &out,
                "--train-expert",
                "coding/ruby",
                "--base-modules",
                &store_text,
                "--export-expert",
                &store_text,
                "--done-marker",
                &marker,
                "--resume",
                &final_checkpoint.display().to_string(),
            ],
        )?)?)?;
        assert!(steps_of(&again).is_empty());
        assert!(dir.join("first/DONE.json").is_file());
        assert_eq!(
            ModuleStore::open(&store_dir)?
                .experts
                .get(&ruby)
                .map(|p| p.module_digest.clone()),
            Some(exported.module_digest.clone())
        );
        fs::remove_dir_all(&dir)?;
        Ok(())
    }
}
