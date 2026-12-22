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
//! - `--init-expert-from <box>/<key>`: start a grown expert from another
//!   stored module's weights (sparse upcycling from the base's generic box)
//!   instead of fresh ones.
//! - `--all-groups`: every parameter trains on every update (one group), for
//!   a model small enough to hold all its gradients (pretraining a base).
//! - `--done-marker` without `--export-expert`: a completion marker once the
//!   run stops (the target step or an early stop), for the job queue.
//! - `--keep-checkpoints N`: keep only the newest N published checkpoints
//!   (and the best held-out one, see below).
//! - With early stopping and `--out`, the best window's checkpoint is pinned in
//!   `best.json` beside the checkpoints; an early stop exports the expert from
//!   it (with `--export-expert`) or names it `export_checkpoint` in the done
//!   marker. `--heldout-bits-per-byte` makes the held-out metric bits per byte.
//!   The final step is scored too, and the best checkpoint is what is exported.
//! - `--sampler epoch-permutation`: rows without replacement, a seeded
//!   permutation per epoch indexed by the step (resume-exact).
//! - `--scan-prompt-secrets`: the loader also drops rows whose prompt holds a
//!   credential (`LoadOptions::scan_prompt_secrets`); saved in the recipe.
//! - `--gate-version v2`: the loader gates with `CheatGate::versioned` of that
//!   version, routed by each row's language label (`inspect_named`); saved in
//!   the recipe, so a resume gates exactly as the run did.
//! - `--lr-schedule wsd`: the constant `--lr` as the stable phase, then a linear
//!   decay to `--wsd-floor` x lr over the final `--wsd-decay-fraction` of the
//!   steps (`schedule::Wsd`, no warmup unless `--warmup-steps N`).
//! - `--relative-step`: cap update t's rate at 1/sqrt(t) (Adafactor's
//!   relative step) on top of the schedule. With `--warmup-steps`, saved in the
//!   recipe; a recipe without them resumes without them.
//! - `--tensor-telemetry FILE`: every step's per-tensor statistics as one
//!   JSON line (read-only diagnostics).
//! - `--divergence-guard` (q1 default): rolling gradient-norm and train-CE
//!   statistics, and every loss, gradient and update for non-finite values.
//!   On a divergence the run rolls back to the newest healthy checkpoint,
//!   multiplies the rate by `--guard-lr-factor` and continues, at most
//!   `--guard-max-rollbacks` times, then stops with exit 86 and
//!   `<out>/diverged.json`. Checkpoints also at `--guard-early-checkpoints`.
//!   Saved in the recipe and, with each rollback, in the checkpoint extras and
//!   the run record; a recipe without it resumes without it.
//! - `--backend ndarray|wgpu|cuda` with `--device`: the compute backend
//!   (ndarray is the CPU default and the historical path, bit-identical).
//!   `wgpu`/`cuda` are cfg-gated on their Cargo features exactly as
//!   `dblocks lm`'s backend is; a GPU run builds the model on the CPU
//!   backend with the run's seed and moves it over by record, and names
//!   the backend in the checkpoint host record (a cross-backend resume
//!   is a refused host change unless `--allow-host-change`).
//! - `--batch-rows N`: each update trains on the next N sampler slots
//!   (`slot(step,j)=step*N+j`), right-padded, on the mean of the rows'
//!   batch-1 objectives (`diffusionblocks::batchrows`). The default 1 is the
//!   historical batch-1 step op for op. Saved in the recipe when above 1.
//! - `--disk-guard` (q1 default): before each checkpoint write, the `--out`
//!   filesystem must hold 3x the last checkpoint plus
//!   `--disk-guard-reserve-mib` (default 1024) MiB free (`statvfs`); below
//!   that the run prints `paused_until_unix` and exits 75 with nothing
//!   staged. Saved in the recipe; a resume keeps the recorded rule.
//! - `--ema-decay D`: shadow EMA of the weights (`schedule::Ema`), updated
//!   after every update and scored beside the raw weights at held-out
//!   windows. The shadow and its update count are checkpointed with the
//!   run (a resume of an older checkpoint without them restarts the shadow
//!   from the resumed weights). Saved in the recipe.
//!
//! Quality profiles (`--profile legacy|q1`, `diffusionblocks::defaults`): the
//! controls above that `defaults(profile).low_memory_trainer` names get their
//! default from the run's profile. A new run (and a warm start) takes the
//! newest profile, `q1`; a resume takes the profile its checkpoint recorded,
//! and a checkpoint without `quality_profile` is `legacy`, whose defaults are
//! every historical value above, so it resumes exactly as before. An explicit
//! flag always wins, and a non-legacy profile is saved in the recipe.
//!
//! Every checkpoint also records the host it was computed on (`extras.host`:
//! backend, CPU model, vector extensions, compute threads). A resume on a
//! different backend or CPU class is refused unless `--allow-host-change` is
//! given (a later move to another machine, or to a GPU backend, then needs
//! only that flag); the change is recorded in `extras.host_changes` and the
//! run record. A different thread count alone is reported and recorded, not
//! refused.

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
    record::{FullPrecisionSettings, NamedMpkBytesRecorder, Record, Recorder},
    tensor::{
        backend::{AutodiffBackend, Backend},
        Int, Tensor,
    },
};
use burn_autodiff::Autodiff;
use burn_ndarray::NdArray;
use burn_optim::{adaptor::OptimizerAdaptor, Optimizer, SimpleOptimizer};
use clap::Parser;
use diffusionblocks::{
    checkpoint::{self, BuildProvenance, TrainState},
    defaults::{self, QualityProfile},
    experiment::guard::{Divergence, GuardRules, GuardState},
    experiment::run::{
        self as runs, CheckpointRecord, EarlyStop, Exposure, ExposureTally, GroupSchedule,
        Heartbeat, HostRecord, MetricGoal, ParentRef, ResourceRecord, RunRecord, RunState,
        TraceRow,
    },
    modules::{self, ComposeRequest, ExpertTrainingPlan, LayoutPolicy, ModuleId, ModuleStore},
    mosme::TrainableSet,
    quality,
    schedule::{Ema, Wsd},
    student::{FastStepOptions, GeometricStudent, LanguageBatch, StudentConfig},
    tokenizer::Special,
    train::step_seed,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

type Cpu = NdArray<f32>;
type Training = Autodiff<Cpu>;
/// The CPU student the tests build; production code names
/// `GeometricStudent<Training>` for its own backend parameter instead.
#[cfg(test)]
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
    /// Learning rate. Unset: the recorded rate on a resume, the profile's
    /// warm-start rate with --init-weights (q1: 0.001), otherwise the
    /// profile's from-scratch rate (0.01 under both legacy and q1).
    #[arg(long)]
    lr: Option<f64>,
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
    /// positive number of updates (`--require-full-cycles false` turns the
    /// q1 default off). Unset: the profile's, for a new rotating run.
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    require_full_cycles: Option<bool>,
    /// Report target answer letters per source and refuse the traces when one
    /// letter's share exceeds --max-letter-share (`--trace-preflight false`
    /// turns the q1 default off). Unset: the profile's.
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    trace_preflight: Option<bool>,
    /// Largest share one answer letter may have (overall and per source with
    /// at least 20 lettered rows) under --trace-preflight.
    #[arg(long, default_value_t = 0.40)]
    max_letter_share: f64,
    /// Report a skewed letter distribution without refusing the traces.
    #[arg(long)]
    allow_letter_skew: bool,
    /// Add update telemetry to each step line and write cost to each
    /// checkpoint line.
    #[arg(long)]
    telemetry: bool,
    /// Refuse to start unless MemAvailable is at least this many MiB.
    #[arg(long)]
    min_available_mib: Option<u64>,
    /// Write heartbeat.json, run.json, exposure.jsonl and
    /// exposure-summary.json for this run here. Unset: `<out>/run` under a
    /// profile that keeps a run directory (q1), otherwise none.
    #[arg(long)]
    run_dir: Option<PathBuf>,
    /// Record label; part of the run id (needs a run directory).
    #[arg(long)]
    label: Option<String>,
    /// The hypothesis this run tests, for the run record (needs a run
    /// directory).
    #[arg(long)]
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
    /// Unset: the profile's (legacy 32, q1 512; never more than there are).
    #[arg(long)]
    heldout_rows: Option<usize>,
    /// The held-out metric is bits per byte (summed completion NLL / ln 2 /
    /// supervised completion bytes) instead of the per-token CE
    /// (`--heldout-bits-per-byte false` keeps CE under q1). Unset: the
    /// profile's.
    #[arg(long, requires = "heldout_traces", num_args = 0..=1, default_missing_value = "true")]
    heldout_bits_per_byte: Option<bool>,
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
    /// Write this JSON marker after the expert is exported (with
    /// --export-expert), or otherwise once the run stops at --steps or by
    /// early stopping. A run resumed on its --steps checkpoint only writes it.
    #[arg(long)]
    done_marker: Option<PathBuf>,
    /// When --base-modules holds no base yet, print
    /// `{"paused_until_unix": ...}` and exit 75 (the job queue's pause)
    /// instead of failing.
    #[arg(long, requires = "base_modules")]
    wait_for_base: bool,
    /// With --train-expert, when the store lacks the module: start it from
    /// this stored module's weights (`<box>/<key>`, e.g. `field/general`, the
    /// base's generic box) instead of fresh seeded ones, so the run starts
    /// from exactly what the base composed with that module computes. Saved
    /// in the recipe.
    #[arg(long, requires = "train_expert")]
    init_expert_from: Option<String>,
    /// Train every parameter on every update (one group) instead of rotating
    /// one trunk layer, then the shared group, per update. For a model whose
    /// gradients all fit in memory at once (pretraining a base). Saved in the
    /// recipe.
    #[arg(
        long,
        conflicts_with_all = ["train_expert", "group_offset", "continue_group_cursor"]
    )]
    all_groups: bool,
    /// How each update picks its row: `with-replacement` (historical:
    /// `splitmix64(seed, step) % rows`) or `epoch-permutation` (every row once
    /// per epoch, in a seeded per-epoch order). Saved in the recipe. Unset:
    /// the profile's (legacy with-replacement, q1 epoch-permutation).
    #[arg(long, value_enum)]
    sampler: Option<Sampler>,
    /// Learning-rate schedule: `constant` (historical) or `wsd`. Saved in the
    /// recipe. Unset: the profile's (legacy constant, q1 wsd).
    #[arg(long, value_enum)]
    lr_schedule: Option<LrSchedule>,
    /// With `--lr-schedule wsd`: the share of --steps the final linear decay
    /// lasts (default 0.2).
    #[arg(long)]
    wsd_decay_fraction: Option<f64>,
    /// With `--lr-schedule wsd`: the decay ends at this multiple of --lr
    /// (default 0.1).
    #[arg(long)]
    wsd_floor: Option<f64>,
    /// With `--lr-schedule wsd`: ramp the rate linearly from lr/N to lr over
    /// the first N updates (`schedule::Wsd`'s warmup). Saved in the recipe.
    /// Unset: the recorded value on a resume (absent = 0), otherwise 0.
    #[arg(long)]
    warmup_steps: Option<usize>,
    /// Cap update t's rate at 1/sqrt(t) on top of the schedule (Adafactor's
    /// relative step, rho_t = min(lr_t, 1/sqrt(t))). Saved in the recipe.
    /// Unset: the recorded value on a resume (absent = off), otherwise off.
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    relative_step: Option<bool>,
    /// Diagnostics: append every step's per-tensor statistics (parameter and
    /// gradient RMS, largest magnitude and subnormal count, preconditioned
    /// update RMS, step scale, second-moment extremes) to this JSONL file.
    /// Read-only: the update arithmetic is the same with or without it.
    #[arg(long)]
    tensor_telemetry: Option<PathBuf>,
    /// Leave every single-option router out of training: a router parameter
    /// whose output has one column (a MoSME box router over one box) feeds a
    /// constant gate of 1, so its true gradient is zero. What remains is the
    /// SIMD reciprocal's error in the softmax and renormalization backward,
    /// of constant sign, which Adafactor's normalized step turns into growth
    /// by (1 + lr) per update; the grown weights then inject that error into
    /// the trunk's gradients (the 2026-11-29 base divergence). Saved in the
    /// recipe (`frozen_degenerate_routers`, the frozen tensors). Unset: the
    /// recorded value on a resume (absent = off), otherwise the profile's.
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    freeze_degenerate_routers: Option<bool>,
    /// Watch the run for divergence (rolling gradient-norm and train-CE
    /// statistics, and any non-finite loss, gradient or update); on one, roll
    /// back to the newest healthy checkpoint, multiply the rate by
    /// --guard-lr-factor and continue, at most --guard-max-rollbacks times,
    /// then stop with exit 86 (`diverged`). Saved in the recipe;
    /// `--divergence-guard false` turns the q1 default off. Unset: the
    /// recorded value on a resume (absent = off), otherwise the profile's.
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    divergence_guard: Option<bool>,
    /// Guard: diverged when the EMA of ln(gradient norm) exceeds its floor
    /// by ln of this factor (q1: 20).
    #[arg(long)]
    guard_grad_factor: Option<f64>,
    /// Guard: diverged when the train-CE EMA stays this many nats above its
    /// floor (q1: 0.5) for --guard-ce-patience updates.
    #[arg(long)]
    guard_ce_rise: Option<f64>,
    /// Guard: consecutive updates of the CE rule (q1: 200).
    #[arg(long)]
    guard_ce_patience: Option<usize>,
    /// Guard: updates before the floors arm (q1: 200).
    #[arg(long)]
    guard_warmup: Option<usize>,
    /// Guard: rollbacks before the run stops as diverged (q1: 2).
    #[arg(long)]
    guard_max_rollbacks: Option<usize>,
    /// Guard: rate multiplier per rollback (q1: 0.5).
    #[arg(long)]
    guard_lr_factor: Option<f64>,
    /// Guard: extra checkpoint steps with --out, comma-separated (q1:
    /// 500,1000,2000).
    #[arg(long, value_delimiter = ',', requires = "out")]
    guard_early_checkpoints: Option<Vec<usize>>,
    /// Guard drill: from completed step STEP on, scale the loss by 1e6 while
    /// fewer than PASSES rollbacks have happened (`STEP[:PASSES]`, PASSES 1),
    /// so the gradient-norm rule fires on a real update.
    #[arg(long, hide = true)]
    divergence_drill: Option<String>,
    /// Wall-clock budget for the p95 step time, in seconds. A run whose p95
    /// exceeds it by more than 10% records `step_time_alert` in its run record,
    /// prints the alert and emits it as a `step_time_alert` line; the run
    /// itself keeps going, because a slow step is a fact to report rather than
    /// a reason to abandon a 200,000-step run. Absent: no budget, no alert.
    #[arg(long)]
    step_p95_budget: Option<f64>,
    /// Gate the traces with this AntiCheat gate version (`v1`, `v2`, ...),
    /// routed by each row's language label. Absent: the profile's gate
    /// (Q1: V2 by label with calibrated mixing; legacy: V1 patterns-only).
    /// Saved in the recipe when by-label routing is on.
    #[arg(long)]
    gate_version: Option<String>,
    /// An [`MlCheatModel`](diffusionblocks::mlcheat::MlCheatModel) JSON
    /// artifact stacked behind the pattern gate as a learned second
    /// opinion: a trace the patterns pass whose learned score reaches
    /// `--learned-threshold` is dropped anyway. Opt-in: no artifact ships
    /// with the repo, and the threshold is the operator's calibrated
    /// operating point, recorded with the model's sha256 in the recipe.
    #[arg(long)]
    learned_model: Option<PathBuf>,
    /// The learned layer's operating point in [0, 1]. Required with
    /// `--learned-model`.
    #[arg(long)]
    learned_threshold: Option<f64>,
    /// The loader also runs AntiCheat's secret scan over every prompt and
    /// drops rows whose prompt holds a credential. Saved in the recipe.
    #[arg(long)]
    scan_prompt_secrets: bool,
    /// Keep only the newest N published checkpoints in --out: after each
    /// new checkpoint is published, older `step-*` directories are deleted.
    /// Unset: the profile's (legacy keeps all, q1 keeps 12).
    #[arg(long, requires = "out")]
    keep_checkpoints: Option<usize>,
    /// The quality profile whose defaults fill the unset controls
    /// (`legacy`, `q1`). Unset: the newest for a new run, the recorded one
    /// on a resume (absent = legacy). A resume refuses a different one.
    #[arg(long, value_enum)]
    profile: Option<QualityProfile>,
    /// Train even though --traces (or --heldout-traces) does not match the
    /// sha256 a `manifest.json` beside it records (the q1 check). Recorded.
    #[arg(long)]
    unverified_traces: bool,
    /// Resume on a different backend or CPU class than the checkpoint was
    /// computed on. The continuation is then not bit-identical to an
    /// uninterrupted run; the change is recorded in the checkpoints and the
    /// run record.
    #[arg(long, requires = "resume")]
    allow_host_change: bool,
    /// Compute backend: `ndarray` (the CPU backend, every recipe so far) or,
    /// behind their Cargo features, `wgpu` and `cuda`.
    #[arg(long, value_enum, default_value = "ndarray")]
    backend: TrainerBackend,
    /// The GPU of `--backend wgpu` (`discrete:N`, the default, or
    /// `integrated:N`/`virtual:N`) or `--backend cuda` (the CUDA ordinal,
    /// default 0). `--backend ndarray` accepts only `cpu` or none.
    #[arg(long)]
    device: Option<String>,
    /// Rows per update: sampler slots `step*N .. step*N+N-1`, right-padded
    /// with `<pad>`, trained on the mean of the rows' batch-1 objectives.
    /// The default 1 is the historical batch-1 step.
    #[arg(long, default_value_t = 1)]
    batch_rows: usize,
    /// Before each checkpoint write, refuse to stage it unless the `--out`
    /// filesystem holds three times the last checkpoint's size plus
    /// `--disk-guard-reserve-mib` free; below that, print
    /// `{"paused_until_unix": ...}` and exit 75 (the job queue's pause)
    /// instead of writing (`--disk-guard false` turns the q1 default off).
    /// Saved in the recipe. Unset: a resume keeps what its recipe recorded
    /// (absent = off); a new run takes the profile's.
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    disk_guard: Option<bool>,
    /// With the disk guard: the fixed reserve, MiB (default 1024).
    #[arg(long)]
    disk_guard_reserve_mib: Option<u64>,
    /// Shadow EMA decay in (0, 1): an exponential moving average of the
    /// weights, updated after every update and scored beside the raw weights
    /// at held-out windows. Checkpointed with the run (shadow record plus
    /// update count in the checkpoint extras; a resume of a checkpoint
    /// saved without them restarts the shadow from the resumed weights),
    /// and saved in the recipe. Unset: the recorded value on a resume
    /// (absent = off), otherwise off.
    #[arg(long)]
    ema_decay: Option<f64>,
    /// Gather only routed tokens per active expert in hierarchical MoSME
    /// layers instead of evaluating every expert on every token. Unset:
    /// enabled for `--train-expert` and `--batch-rows > 1`, disabled on
    /// historical single-row dense runs.
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    sparse_dispatch: Option<bool>,
    /// Bounded FIFO cache (MiB) for the frozen base prefix (`embed +
    /// layers[0..first_mosme_layer]`) during `--train-expert`. Unset: 128 MiB
    /// for `--train-expert`, 0 otherwise. Set to 0 to disable caching while
    /// still running the frozen prefix on the inner non-autodiff backend.
    #[arg(long)]
    prefix_cache_mib: Option<usize>,
}

/// The compute backend `--backend` names, as `dblocks lm`'s does.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
enum TrainerBackend {
    /// Burn's NdArray CPU backend: every recipe so far.
    Ndarray,
    /// Burn's WGPU backend; needs `--features wgpu`.
    Wgpu,
    /// Burn's CUDA backend; needs `--features cuda`.
    Cuda,
}

/// Every control a quality profile can default, resolved: an explicit flag,
/// else what the run's profile says ([`defaults::LowMemoryTrainerDefaults`]).
#[derive(Debug, Clone)]
struct Settings {
    profile: QualityProfile,
    resumed: bool,
    lr: f64,
    sampler: Sampler,
    lr_schedule: LrSchedule,
    wsd_decay_fraction: f64,
    wsd_floor: f64,
    warmup_steps: usize,
    relative_step: bool,
    /// `--divergence-guard`: the rules, when on.
    guard: Option<GuardRules>,
    /// `--disk-guard`: the free-space rule, when on.
    disk_guard: Option<DiskGuard>,
    /// `--ema-decay`: the shadow EMA's decay, when on.
    ema_decay: Option<f64>,
    freeze_degenerate_routers: bool,
    heldout_bits_per_byte: bool,
    heldout_rows: usize,
    keep_checkpoints: Option<usize>,
    run_dir: Option<PathBuf>,
    /// Collect update statistics so every step's update is checked finite.
    check_finite_updates: bool,
    trace_preflight: bool,
    require_full_cycles: bool,
    verify_traces: bool,
}

impl Settings {
    /// Resolve `args` against its profile: the recorded one on a resume
    /// (absent = legacy), else `--profile` or the newest.
    fn resolve(args: &Args) -> Result<Self> {
        let saved = match &args.resume {
            Some(path) => Some(TrainState::for_model(path)?),
            None => None,
        };
        let recorded = match &saved {
            Some(Some(state)) => Some(QualityProfile::of_record(&state.config)?),
            Some(None) => Some(QualityProfile::Legacy),
            None => None,
        };
        let profile = defaults::resolve(args.profile, recorded)?;
        let table = defaults::defaults(profile).low_memory_trainer;
        let recorded_lr = saved
            .as_ref()
            .and_then(Option::as_ref)
            .and_then(|state| state.config.get("lr").and_then(Value::as_f64));
        let lr = match (args.lr, recorded_lr, &args.init_weights) {
            (Some(lr), _, _) => lr,
            (None, Some(lr), _) => lr,
            (None, None, Some(_)) => table.warm_start_lr.unwrap_or(DEFAULT_LR),
            (None, None, None) => table.from_scratch_lr.unwrap_or(DEFAULT_LR),
        };
        let sampler = match args.sampler {
            Some(sampler) => sampler,
            None => <Sampler as clap::ValueEnum>::from_str(table.sampler, false)
                .map_err(|err| anyhow::anyhow!("profile sampler {}: {err}", table.sampler))?,
        };
        let lr_schedule = match args.lr_schedule {
            Some(schedule) => schedule,
            None => <LrSchedule as clap::ValueEnum>::from_str(table.lr_schedule, false)
                .map_err(|err| anyhow::anyhow!("profile schedule {}: {err}", table.lr_schedule))?,
        };
        let rotating = !args.all_groups && args.train_expert.is_none();
        // Controls newer than a recorded recipe: a resume takes what its
        // recipe says, and a recipe without the field is the historical
        // behaviour (off), whatever the profile's table says today.
        let saved_recipe = saved.as_ref().and_then(Option::as_ref).map(|s| &s.config);
        let warmup_steps = match (args.warmup_steps, saved_recipe) {
            (Some(steps), _) => steps,
            (None, Some(recipe)) => recipe
                .pointer("/lr_schedule/wsd/warmup_steps")
                .and_then(Value::as_u64)
                .map(usize::try_from)
                .transpose()?
                .unwrap_or(0),
            (None, None) => 0,
        };
        let relative_step = match (args.relative_step, saved_recipe) {
            (Some(on), _) => on,
            (None, Some(recipe)) => recipe.get("relative_step").is_some(),
            (None, None) => false,
        };
        let freeze_degenerate_routers = match (args.freeze_degenerate_routers, saved_recipe) {
            (Some(on), _) => on,
            (None, Some(recipe)) => recipe.get("frozen_degenerate_routers").is_some(),
            (None, None) => table.freeze_degenerate_routers,
        };
        let recorded_guard = saved_recipe
            .and_then(|recipe| recipe.get("divergence_guard"))
            .map(|value| {
                serde_json::from_value::<GuardRules>(value.clone())
                    .context("parse the recorded divergence_guard")
            })
            .transpose()?;
        let table_guard = || {
            GuardRules::of(
                table
                    .divergence_guard
                    .as_ref()
                    .unwrap_or(&defaults::DivergenceGuardDefaults::Q1),
            )
        };
        let guard = match (args.divergence_guard, saved_recipe.is_some()) {
            (Some(false), _) => None,
            // A resume keeps the recorded guard; asking for one on a recipe
            // without it is refused by the recipe comparison.
            (on, true) => recorded_guard.or_else(|| on.is_some().then(table_guard)),
            (Some(true), false) => Some(table_guard()),
            (None, false) => table.divergence_guard.as_ref().map(GuardRules::of),
        };
        let overrides = args.guard_grad_factor.is_some()
            || args.guard_ce_rise.is_some()
            || args.guard_ce_patience.is_some()
            || args.guard_warmup.is_some()
            || args.guard_max_rollbacks.is_some()
            || args.guard_lr_factor.is_some()
            || args.guard_early_checkpoints.is_some()
            || args.divergence_drill.is_some();
        ensure!(
            guard.is_some() || !overrides,
            "--guard-* and --divergence-drill need the divergence guard (--divergence-guard)"
        );
        let guard = guard
            .map(|rules| guard_with_overrides(rules, args))
            .transpose()?;
        // The disk guard's default is the profile table's
        // (`LowMemoryTrainerDefaults::disk_guard`, Q1 on / legacy off); a
        // resume keeps the rule its recipe recorded instead.
        let recorded_disk = saved_recipe
            .and_then(|recipe| recipe.get("disk_guard"))
            .map(DiskGuard::of_record)
            .transpose()?;
        let profile_disk_guard = || DiskGuard {
            reserve_mib: table.disk_guard_reserve_mib,
            ..DiskGuard::default()
        };
        let disk_guard = match (args.disk_guard, saved_recipe.is_some()) {
            (Some(false), _) => None,
            // A resume keeps the recorded rule; asking for one on a recipe
            // without it is refused by the recipe comparison.
            (on, true) => recorded_disk.or_else(|| on.is_some().then(DiskGuard::default)),
            (Some(true), false) => Some(profile_disk_guard()),
            (None, false) => table.disk_guard.then(profile_disk_guard),
        };
        let disk_guard = match (disk_guard, args.disk_guard_reserve_mib) {
            (Some(rule), Some(reserve_mib)) => Some(DiskGuard {
                reserve_mib,
                ..rule
            }),
            (None, Some(_)) => anyhow::bail!("--disk-guard-reserve-mib needs --disk-guard"),
            (rule, None) => rule,
        };
        let ema_decay = match (args.ema_decay, saved_recipe) {
            (Some(decay), _) => Some(decay),
            (None, Some(recipe)) => recipe.get("ema_decay").and_then(Value::as_f64),
            (None, None) => None,
        };
        if let Some(decay) = ema_decay {
            ensure!(
                decay.is_finite() && (0.0..1.0).contains(&decay),
                "--ema-decay must lie in (0, 1), got {decay}"
            );
        }
        Ok(Self {
            profile,
            resumed: args.resume.is_some(),
            lr,
            sampler,
            lr_schedule,
            wsd_decay_fraction: args.wsd_decay_fraction.unwrap_or(table.wsd_decay_fraction),
            wsd_floor: args.wsd_floor.unwrap_or(table.wsd_floor),
            warmup_steps,
            relative_step,
            guard,
            disk_guard,
            ema_decay,
            freeze_degenerate_routers,
            heldout_bits_per_byte: args.heldout_traces.is_some()
                && args
                    .heldout_bits_per_byte
                    .unwrap_or(table.heldout_bits_per_byte),
            heldout_rows: args.heldout_rows.unwrap_or(table.heldout_rows),
            keep_checkpoints: args
                .keep_checkpoints
                .or(args.out.as_ref().and(table.keep_checkpoints_at_least)),
            run_dir: args.run_dir.clone().or_else(|| {
                table
                    .run_dir_under_out
                    .then(|| args.out.as_ref().map(|out| out.join("run")))
                    .flatten()
            }),
            check_finite_updates: table.always_check_finite_updates,
            trace_preflight: args.trace_preflight.unwrap_or(table.trace_preflight),
            // A resume continues a window its new run already checked.
            require_full_cycles: args
                .require_full_cycles
                .unwrap_or(table.require_full_cycles && rotating && args.resume.is_none()),
            verify_traces: table.verify_traces_against_manifest && !args.unverified_traces,
        })
    }

    /// What the profile resolved, for the profile's stdout line and the run
    /// record.
    fn json(&self) -> Value {
        let mut resolved = json!({
            "profile": self.profile,
            "why": defaults::describe(self.profile, self.resumed),
            "lr": self.lr,
            "sampler": value_name(&self.sampler),
            "lr_schedule": value_name(&self.lr_schedule),
            "heldout_bits_per_byte": self.heldout_bits_per_byte,
            "heldout_rows": self.heldout_rows,
            "keep_checkpoints": self.keep_checkpoints,
            "run_dir": self.run_dir,
            "check_finite_updates": self.check_finite_updates,
            "trace_preflight": self.trace_preflight,
            "require_full_cycles": self.require_full_cycles,
            "verify_traces": self.verify_traces,
        });
        // Newer controls appear only when on, so a run without them resolves
        // to the manifest (and run id) an older build computed.
        if self.warmup_steps > 0 {
            resolved["warmup_steps"] = json!(self.warmup_steps);
        }
        if self.relative_step {
            resolved["relative_step"] = json!(true);
        }
        if let Some(rules) = &self.guard {
            resolved["divergence_guard"] = json!(rules);
        }
        if self.freeze_degenerate_routers {
            resolved["freeze_degenerate_routers"] = json!(true);
        }
        if let Some(rule) = &self.disk_guard {
            resolved["disk_guard"] = rule.json();
        }
        if let Some(decay) = self.ema_decay {
            resolved["ema_decay"] = json!(decay);
        }
        resolved
    }
}

/// `--lr` of a from-scratch run under a profile that names none (legacy).
const DEFAULT_LR: f64 = 0.01;

/// The recipe's name for `--relative-step`.
const RELATIVE_STEP_RULE: &str = "min(lr_t,1/sqrt(t))";

/// The rate update `step` (0-based) uses: the schedule's (or the constant
/// `lr`), capped at `1/sqrt(step + 1)` under `--relative-step`.
fn scheduled_lr(lr: f64, schedule: Option<&Wsd>, relative_step: bool, step: usize) -> f64 {
    let scheduled = schedule.map_or(lr, |wsd| wsd.at(step));
    if relative_step {
        let updates = (step + 1) as f64; // audit-allow: step counts are far below 2^53
        scheduled.min(updates.sqrt().recip())
    } else {
        scheduled
    }
}

/// The command-line spelling of a value-enum flag's value.
fn value_name<T: clap::ValueEnum>(value: &T) -> String {
    value
        .to_possible_value()
        .map(|possible| possible.get_name().to_string())
        .unwrap_or_default()
}

/// The compute backend a checkpoint's `extras.host` names. A host record
/// from another backend is a different class: resuming on it needs
/// `--allow-host-change`.
const BACKEND: &str = "ndarray-cpu";

/// What a run computes on, as its checkpoint `extras.host.backend` names
/// it (`ndarray-cpu`, `wgpu-<api>` or `cuda`): a resume on a different
/// backend is a host change, refused like a CPU-class change.
#[derive(Clone, Debug)]
struct Compute {
    backend: String,
    device_name: Option<String>,
}

impl Compute {
    fn ndarray() -> Self {
        Self {
            backend: BACKEND.to_string(),
            device_name: None,
        }
    }

    /// Whether the model is built on the CPU backend and moved over by
    /// record (every GPU backend), so a fresh run starts from exactly the
    /// weights the CPU run with the same seed would.
    fn builds_on_cpu(&self) -> bool {
        self.backend != BACKEND
    }
}

/// Move a CPU-built student onto another backend's device by record: the
/// same values, forced first (a lazy parameter would otherwise draw a
/// different value on the target backend while keeping its id).
fn transfer_student<B: Backend<FloatElem = f32>>(
    model: GeometricStudent<Autodiff<Cpu>>,
    config: &StudentConfig,
    device: &B::Device,
) -> Result<GeometricStudent<B>> {
    diffusionblocks::tensor_ext::force_initialization::<Autodiff<Cpu>, _>(&model);
    let recorder = NamedMpkBytesRecorder::<FullPrecisionSettings>::new();
    let bytes = recorder
        .record(model.into_record(), ())
        .map_err(|err| anyhow::anyhow!("serialize the student record: {err}"))?;
    let record = recorder
        .load(bytes, device)
        .map_err(|err| anyhow::anyhow!("load the student record on the device: {err}"))?;
    Ok(GeometricStudent::<B>::new(config, device)?.load_record(record))
}

#[cfg(any(feature = "wgpu", feature = "cuda"))]
fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "non-string panic payload".to_string()
    }
}

/// This process's host, as a checkpoint records it.
fn host_json(host: &HostRecord, backend: &str) -> Result<Value> {
    let mut value = serde_json::to_value(host)?;
    if let Some(fields) = value.as_object_mut() {
        fields.insert("backend".into(), json!(backend));
    }
    Ok(value)
}

/// How the host a resume runs on differs from the one its checkpoint was
/// computed on: `None` when the checkpoint names no host (written before
/// host records) or the same one; otherwise the change, refused for a
/// different backend or CPU class unless `allow` (`--allow-host-change`).
fn host_change(
    recorded: Option<&Value>,
    here: &HostRecord,
    at_step: usize,
    allow: bool,
    backend: &str,
) -> Result<Option<Value>> {
    let Some(recorded) = recorded else {
        return Ok(None);
    };
    let recorded_backend = recorded
        .get("backend")
        .and_then(Value::as_str)
        .unwrap_or(backend);
    let previous: HostRecord = serde_json::from_value(recorded.clone())
        .context("the checkpoint's extras.host is not a host record")?;
    let mut differences = previous.determinism_differences(here);
    if recorded_backend != backend {
        differences.insert(0, "backend");
    }
    if differences.is_empty() {
        return Ok(None);
    }
    let class_change = differences.iter().any(|field| *field != "compute_threads");
    ensure!(
        !class_change || allow,
        "refusing to resume on a different {} ({recorded_backend} {} -> {backend} {}): the run is bit-reproducible only on the class it was computed on. Pass --allow-host-change to continue anyway (recorded in the checkpoints and the run record)",
        differences.join(", "),
        previous.cpu_model,
        here.cpu_model,
    );
    Ok(Some(json!({
        "at_step": at_step,
        "from": recorded,
        "to": host_json(here, backend)?,
        "differences": differences,
        "allowed_by": class_change.then_some("--allow-host-change"),
    })))
}

/// The sha256 a `manifest.json` beside `path` records for it (`files.<name>`
/// as a digest or `{sha256}`, or `records_hashes`/`corpus_hashes.<name>`), with
/// the manifest's path; `None` when there is no such manifest or it does not
/// name the file.
fn manifest_sha256(path: &Path) -> Result<Option<(PathBuf, String)>> {
    let manifest = path.with_file_name("manifest.json");
    if !manifest.is_file() {
        return Ok(None);
    }
    let value: Value = serde_json::from_slice(&fs::read(&manifest)?)
        .with_context(|| format!("parse {}", manifest.display()))?;
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .with_context(|| format!("{} has no file name", path.display()))?;
    let digest = ["files", "records_hashes", "corpus_hashes"]
        .iter()
        .find_map(|table| {
            let entry = value.get(*table)?.get(name)?;
            entry
                .as_str()
                .or_else(|| entry.get("sha256").and_then(Value::as_str))
                .map(str::to_string)
        });
    Ok(digest.map(|digest| (manifest, digest)))
}

/// sha256 of a file's bytes, hex.
fn file_sha256(path: &Path) -> Result<String> {
    let mut sha = Sha256::new();
    let mut file = fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    std::io::copy(&mut file, &mut sha).with_context(|| format!("read {}", path.display()))?;
    Ok(format!("{:x}", sha.finalize()))
}

/// Bytes an unprivileged process can still write on the filesystem that
/// holds `path` (`statvfs`: available blocks times the fragment size). The
/// branch kept this in `experiment::run` behind a `libc` dependency; this
/// trainer declares the two C entry points it needs itself, so no new
/// dependency edge is added here.
#[cfg(unix)]
fn disk_available_bytes(path: &Path) -> Result<u64> {
    use std::os::unix::ffi::OsStrExt;
    #[repr(C)]
    struct Statvfs {
        f_bsize: std::os::raw::c_ulong,
        f_frsize: std::os::raw::c_ulong,
        f_blocks: std::os::raw::c_ulong,
        f_bfree: std::os::raw::c_ulong,
        f_bavail: std::os::raw::c_ulong,
        f_files: std::os::raw::c_ulong,
        f_ffree: std::os::raw::c_ulong,
        f_favail: std::os::raw::c_ulong,
        f_fsid: std::os::raw::c_ulong,
        f_flag: std::os::raw::c_ulong,
        f_namemax: std::os::raw::c_ulong,
        f_spare: [std::os::raw::c_ulong; 6],
    }
    extern "C" {
        fn statvfs(path: *const std::os::raw::c_char, buf: *mut Statvfs) -> std::os::raw::c_int;
    }
    let c_path = std::ffi::CString::new(path.as_os_str().as_bytes())
        .with_context(|| format!("{} contains a NUL byte", path.display()))?;
    let mut stat = std::mem::MaybeUninit::<Statvfs>::uninit();
    // SAFETY: `c_path` is NUL-terminated and outlives the call; `stat` points
    // to writable memory of the struct's size, which statvfs fills when it
    // returns 0 and which is not read otherwise.
    let code = unsafe { statvfs(c_path.as_ptr(), stat.as_mut_ptr()) };
    if code != 0 {
        return Err(std::io::Error::last_os_error())
            .with_context(|| format!("statvfs {}", path.display()));
    }
    // SAFETY: statvfs returned 0, so it initialized `stat`.
    let stat = unsafe { stat.assume_init() };
    let available = stat.f_bavail;
    let fragment = stat.f_frsize;
    Ok(available.saturating_mul(fragment))
}

/// No free-space query off Unix: the caller is told so, not misled.
#[cfg(not(unix))]
fn disk_available_bytes(path: &Path) -> Result<u64> {
    anyhow::bail!(
        "free disk space of {} is only measured on Unix",
        path.display()
    )
}

/// How an update picks its training row.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
enum Sampler {
    WithReplacement,
    EpochPermutation,
    /// Seeded epoch permutation sorted by token length inside mega-batches of
    /// `16 * batch_rows`, eliminating random right-padding waste on CPU/GPU
    /// while visiting every row once per epoch and staying resume-exact.
    LengthBucketed,
}

/// The learning-rate schedule of a run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
enum LrSchedule {
    Constant,
    Wsd,
}

/// How `--batch-rows N` reads the sampler: update `step` trains on the rows
/// in slots `step*N .. step*N+N-1`, so the epoch order is consumed in groups
/// of N and a resume draws exactly what the uninterrupted run would.
const BATCH_SLOTS: &str = "slot(step,j)=step*batch_rows+j";

/// The epoch-permutation sampler's contract, recorded wherever the historical
/// `runs::SAMPLER_VERSION` is.
const EPOCH_SAMPLER_VERSION: &str =
    "chacha12-shuffle(seed)+chacha12-permutation(splitmix64(seed^salt,epoch))[step%rows]-v2";

/// Mixed into the epoch seed so an epoch's order never reuses a step's seed.
const EPOCH_SEED_SALT: u64 = 0x6570_6f63_682d_7065;

/// The row update `step` trains on under the epoch-permutation sampler: the
/// position `step % rows` of epoch `step / rows`'s seeded permutation. A pure
/// function of `(seed, step, rows)`, so a resume draws exactly what the
/// uninterrupted run would; `cache` keeps the current epoch's order.
fn epoch_row(
    seed: u64,
    step: usize,
    rows: usize,
    cache: &mut Option<(usize, Vec<usize>)>,
) -> Result<usize> {
    use rand::{seq::SliceRandom, SeedableRng};
    ensure!(rows > 0, "the epoch sampler needs at least one row");
    let epoch = step / rows;
    if cache.as_ref().map(|(e, _)| *e) != Some(epoch) {
        let mut order: Vec<usize> = (0..rows).collect();
        let epoch_seed = step_seed(seed ^ EPOCH_SEED_SALT, epoch);
        order.shuffle(&mut rand_chacha::ChaCha12Rng::seed_from_u64(epoch_seed));
        *cache = Some((epoch, order));
    }
    cache
        .as_ref()
        .and_then(|(_, order)| order.get(step % rows).copied())
        .context("the epoch order has no row for this step")
}

const LENGTH_BUCKET_SAMPLER_VERSION: &str = "length-bucketed-epoch-v1";

fn row_effective_len(data: &LanguageBatch, row: usize) -> usize {
    data.mask(row)
        .iter()
        .rposition(|&keep| keep > 0.0)
        .map_or(0, |i| i + 1)
}

fn bucketed_epoch_row(
    seed: u64,
    slot: usize,
    batch_rows: usize,
    data: &LanguageBatch,
    cache: &mut Option<(usize, Vec<usize>)>,
) -> Result<usize> {
    use rand::{seq::SliceRandom, SeedableRng};
    let rows = data.len();
    ensure!(
        rows > 0,
        "the length-bucketed sampler needs at least one row"
    );
    let epoch = slot / rows;
    if cache.as_ref().map(|(e, _)| *e) != Some(epoch) {
        let mut order: Vec<usize> = (0..rows).collect();
        let epoch_seed = step_seed(seed ^ EPOCH_SEED_SALT, epoch);
        order.shuffle(&mut rand_chacha::ChaCha12Rng::seed_from_u64(epoch_seed));
        let mega = (16usize.saturating_mul(batch_rows.max(1))).max(batch_rows.max(1));
        for chunk in order.chunks_mut(mega) {
            chunk.sort_by_key(|&r| (row_effective_len(data, r), r));
        }
        *cache = Some((epoch, order));
    }
    cache
        .as_ref()
        .and_then(|(_, order)| order.get(slot % rows).copied())
        .context("the length-bucketed epoch order has no row for this slot")
}

/// The rows of one update, right-padded with `<pad>` to the longest. Row `r`
/// holds exactly the tokens and mask the batch-1 step would train on (the
/// row up to its last supervised position), so a batch of one row is that
/// step's input.
struct RowBatch {
    /// `[rows, width]`, row-major.
    ids: Vec<i64>,
    /// `[rows, width]`; zero on padding.
    mask: Vec<f32>,
    /// Each row's real length (the batch-1 step's sequence length).
    lengths: Vec<usize>,
    width: usize,
    /// Each row's supervised mask positions (the exposure ledger's target
    /// bytes, as the batch-1 step counts them).
    target_bytes: Vec<usize>,
    /// Each row's supervised next-token targets (mask set, target not
    /// `<pad>`): what its loss averages over.
    supervised: Vec<usize>,
}

impl RowBatch {
    fn gather(data: &LanguageBatch, rows: &[usize]) -> Result<Self> {
        ensure!(!rows.is_empty(), "an update needs at least one row");
        let pad = Special::Pad.id();
        let mut lengths = Vec::with_capacity(rows.len());
        let mut target_bytes = Vec::with_capacity(rows.len());
        let mut supervised = Vec::with_capacity(rows.len());
        for &row in rows {
            let mask = data.mask(row);
            let tokens = data.tokens(row);
            let end = mask
                .iter()
                .rposition(|&keep| keep > 0.0)
                .context("empty completion mask")?
                + 1;
            ensure!(
                end >= 2 && end <= tokens.len(),
                "row {row} has {end} positions"
            );
            lengths.push(end);
            target_bytes.push(mask.iter().filter(|&&keep| keep > 0.0).count());
            supervised.push(
                (1..end)
                    .filter(|&i| mask[i] > 0.0 && tokens[i] != pad)
                    .count(),
            );
        }
        let width = lengths.iter().copied().max().unwrap_or(0);
        let mut ids = Vec::with_capacity(rows.len() * width);
        let mut masks = Vec::with_capacity(rows.len() * width);
        for (&row, &end) in rows.iter().zip(&lengths) {
            ids.extend(data.tokens(row)[..end].iter().copied().map(i64::from));
            ids.extend(std::iter::repeat_n(i64::from(pad), width - end));
            masks.extend_from_slice(&data.mask(row)[..end]);
            masks.extend(std::iter::repeat_n(0.0f32, width - end));
        }
        Ok(Self {
            ids,
            mask: masks,
            lengths,
            width,
            target_bytes,
            supervised,
        })
    }

    fn rows(&self) -> usize {
        self.lengths.len()
    }
}

/// Bounded FIFO cache for the frozen base prefix hidden states
/// (`embed + layers[0..first_mosme_layer]`) during `--train-expert`.
///
/// Each entry holds one trace row's exact inner-backend hidden tensor at its
/// true unpadded length `[1, len, hidden]` so repeat visits across epochs pay
/// zero FLOPs and zero autodiff graph nodes for the frozen prefix.
struct PrefixCache {
    max_bytes: usize,
    used_bytes: usize,
    entries: std::collections::HashMap<(usize, usize), Vec<f32>>,
    order: std::collections::VecDeque<(usize, usize)>,
}

impl PrefixCache {
    fn new(max_mib: usize) -> Self {
        Self {
            max_bytes: max_mib.saturating_mul(1024 * 1024),
            used_bytes: 0,
            entries: std::collections::HashMap::new(),
            order: std::collections::VecDeque::new(),
        }
    }

    fn row_hidden<B: Backend<FloatElem = f32>>(
        &mut self,
        inner_model: &GeometricStudent<B>,
        data: &LanguageBatch,
        row_idx: usize,
        len: usize,
        upto_layer: usize,
        device: &B::Device,
    ) -> Result<Vec<f32>> {
        let key = (row_idx, len);
        if let Some(cached) = self.entries.get(&key) {
            return Ok(cached.clone());
        }
        let ids: Vec<i64> = data.tokens(row_idx)[..len]
            .iter()
            .copied()
            .map(i64::from)
            .collect();
        let tokens = Tensor::<B, 1, Int>::from_ints(ids.as_slice(), device).reshape([1, len]);
        let hidden = inner_model.prefix_hidden(tokens, upto_layer)?;
        let values: Vec<f32> = hidden.into_data().convert::<f32>().iter::<f32>().collect();
        let entry_bytes = values.len().saturating_mul(std::mem::size_of::<f32>());
        if self.max_bytes > 0 && entry_bytes <= self.max_bytes {
            while self.used_bytes.saturating_add(entry_bytes) > self.max_bytes {
                let Some(oldest) = self.order.pop_front() else {
                    break;
                };
                if let Some(removed) = self.entries.remove(&oldest) {
                    self.used_bytes = self
                        .used_bytes
                        .saturating_sub(removed.len().saturating_mul(std::mem::size_of::<f32>()));
                }
            }
            self.used_bytes = self.used_bytes.saturating_add(entry_bytes);
            self.order.push_back(key);
            self.entries.insert(key, values.clone());
        }
        Ok(values)
    }

    fn batch_prefix<Training: AutodiffBackend<FloatElem = f32>>(
        &mut self,
        model: &GeometricStudent<Training>,
        data: &LanguageBatch,
        picked: &[usize],
        batch: &RowBatch,
        upto_layer: usize,
        device: &Training::Device,
    ) -> Result<Tensor<Training, 3>> {
        let inner_model = model.valid();
        let hidden = model.config().hidden_size;
        let rows = picked.len();
        let width = batch.width;
        if rows == 1 && batch.lengths[0] == width {
            let values =
                self.row_hidden(&inner_model, data, picked[0], width, upto_layer, device)?;
            let inner = Tensor::<Training::InnerBackend, 1>::from_floats(values.as_slice(), device)
                .reshape([1, width, hidden]);
            return Ok(Tensor::<Training, 3>::from_inner(inner));
        }
        let mut flat = Vec::with_capacity(rows * width * hidden);
        for (&row_idx, &len) in picked.iter().zip(batch.lengths.iter()) {
            let values = self.row_hidden(&inner_model, data, row_idx, len, upto_layer, device)?;
            flat.extend_from_slice(&values);
            if width > len {
                flat.extend(std::iter::repeat_n(0.0f32, (width - len) * hidden));
            }
        }
        let inner = Tensor::<Training::InnerBackend, 1>::from_floats(flat.as_slice(), device)
            .reshape([rows, width, hidden]);
        Ok(Tensor::<Training, 3>::from_inner(inner))
    }
}

/// The WSD schedule of `--lr-schedule wsd` over `steps` updates: no warmup,
/// the constant `lr` until the final `decay_fraction` of the steps, then
/// `schedule::Wsd`'s linear decay to `floor * lr` at the last step.
fn wsd_schedule(lr: f64, steps: usize, decay_fraction: f64, floor: f64) -> Result<Wsd> {
    ensure!(
        decay_fraction.is_finite() && decay_fraction > 0.0 && decay_fraction <= 1.0,
        "--wsd-decay-fraction must lie in (0, 1], got {decay_fraction}"
    );
    ensure!(
        floor.is_finite() && (0.0..=1.0).contains(&floor),
        "--wsd-floor must lie in [0, 1], got {floor}"
    );
    // audit-allow: a fraction in (0, 1] of a step count, rounded to a step index
    let decay_steps = ((decay_fraction * steps as f64).round() as usize).clamp(1, steps.max(1));
    Ok(Wsd {
        peak: lr,
        min_lr: lr * floor,
        warmup_steps: 0,
        decay_start: steps.saturating_sub(decay_steps),
        decay_steps,
    })
}

/// The best held-out checkpoint of an early-stopping run, kept in
/// `<out>/best.json` so a resume and the checkpoint pruning know it.
const BEST_FILE: &str = "best.json";

/// `(step, value, checkpoint)` from `<out>/best.json`, when it names a
/// checkpoint that still exists.
fn read_best(out_dir: &Path) -> Result<Option<(usize, f64, PathBuf)>> {
    let path = out_dir.join(BEST_FILE);
    if !path.is_file() {
        return Ok(None);
    }
    let value: Value = serde_json::from_slice(&fs::read(&path)?)
        .with_context(|| format!("parse {}", path.display()))?;
    let step = value["step"].as_u64().map(usize::try_from).transpose()?;
    let metric = value["value"].as_f64();
    let checkpoint = value["checkpoint"].as_str().map(PathBuf::from);
    Ok(match (step, metric, checkpoint) {
        (Some(step), Some(metric), Some(checkpoint)) if checkpoint.is_file() => {
            Some((step, metric, checkpoint))
        }
        _ => None,
    })
}

/// Delete all but the newest `keep` published checkpoints (`step-NNNNNNNN`
/// directories) in `out_dir`, never the one `best.json` pins; staging
/// directories are left alone. Returns the deleted directories.
fn prune_checkpoints(out_dir: &Path, keep: usize) -> Result<Vec<PathBuf>> {
    let pinned = read_best(out_dir)?
        .and_then(|(_, _, checkpoint)| checkpoint.parent().map(Path::to_path_buf));
    let published = published_checkpoints(out_dir)?;
    let excess = published.len().saturating_sub(keep);
    let mut removed = Vec::new();
    for (_, path) in published.into_iter().take(excess) {
        if pinned.as_deref() == Some(path.as_path()) {
            continue;
        }
        fs::remove_dir_all(&path).with_context(|| format!("remove {}", path.display()))?;
        removed.push(path);
    }
    Ok(removed)
}

/// Seconds a job waits before the queue retries it when its base is missing.
const BASE_WAIT_SECS: u64 = 1800;

/// The expert-only run: the store, the module and the composition.
struct ExpertRun {
    store: ModuleStore,
    module: ModuleId,
    request: ComposeRequest,
    /// `--init-expert-from`: the stored module a grown expert starts from.
    init_from: Option<ModuleId>,
}

/// Start a grown expert from a stored module's weights (sparse upcycling).
///
/// The donor is the base composed with `source` alone, in the minimal layout
/// the expert run uses, so both students hold exactly one box and every
/// parameter has the same place and shape; loading the donor's record
/// therefore copies the source's box into the expert's. Checked, not
/// assumed: the base must still digest to the store's base, and the expert
/// must digest to the source's stored module (module digests are over
/// box-relative tensor names, so an exact copy digests the same).
fn upcycle<B: Backend<FloatElem = f32>>(
    model: GeometricStudent<B>,
    run: &ExpertRun,
    source: &ModuleId,
    device: &B::Device,
) -> Result<GeometricStudent<B>> {
    let part =
        run.store.experts.get(source).with_context(|| {
            format!("--init-expert-from {source}: the store holds no such module")
        })?;
    let request = ComposeRequest {
        modules: vec![source.clone()],
        grow: None,
        layout: LayoutPolicy::Minimal,
    };
    let (donor, donor_config) = run.store.compose::<B>(&request, device)?;
    let config = model.config().clone();
    ensure!(
        config.box_ids().len() == 1 && donor_config.box_ids().len() == 1,
        "upcycling copies one box into one box; the expert run has {} and the donor {}",
        config.box_ids().len(),
        donor_config.box_ids().len()
    );
    ensure!(
        config.experts_per_box == donor_config.experts_per_box,
        "{source} holds {} micro experts per box, {} needs {}",
        donor_config.experts_per_box,
        run.module,
        config.experts_per_box
    );
    let model = model.load_record(donor.into_record());
    let digests = modules::module_digests(&model)?;
    ensure!(
        digests.base == run.store.base.base_digest,
        "upcycling moved the base: it digests to {}, the store's base is {}",
        digests.base,
        run.store.base.base_digest
    );
    ensure!(
        digests.experts.get(&run.module) == Some(&part.module_digest),
        "{} is not an exact copy of {source} after upcycling",
        run.module
    );
    Ok(model)
}

/// One tensor's update, as the optimizer computed it.
#[derive(Clone, Copy)]
struct TensorUpdate {
    values: usize,
    update_rms: f32,
    parameter_rms: f32,
    scale: f64,
    updated_rms: f32,
    /// `--tensor-telemetry`: the factored second moment's largest row and
    /// column statistic and its smallest column statistic after this update.
    moments: Option<[f32; 3]>,
}

#[derive(Clone)]
struct Factored {
    /// Collects per-tensor update statistics when telemetry is on. `None`
    /// keeps the historical update with no extra reductions.
    stats: Option<Arc<Mutex<Vec<TensorUpdate>>>>,
    /// Also reduce the second moments for `--tensor-telemetry` (read-only:
    /// the update itself is the same either way).
    moment_stats: bool,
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
            let moments = self.moment_stats.then(|| {
                [
                    row_moment.clone().max().into_scalar(),
                    column_moment.clone().max().into_scalar(),
                    column_moment.clone().min().into_scalar(),
                ]
            });
            let entry = TensorUpdate {
                values: rows * columns,
                update_rms: rms,
                parameter_rms,
                scale,
                updated_rms: updated.clone().square().mean().sqrt().into_scalar(),
                moments,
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

impl<B: Backend> ModuleVisitor<B> for Groups {
    fn enter_module(&mut self, name: &str, _container_type: &str) {
        self.path.push(name.to_owned());
    }

    fn exit_module(&mut self, _name: &str, _container_type: &str) {
        self.path.truncate(self.path.len().saturating_sub(1));
    }

    fn visit_float<const D: usize>(&mut self, parameter: &Param<Tensor<B, D>>) {
        // TrainableSet::freeze re-enables gradients for every selected ID.
        // Keep additive routing masks and load-balancing state out of every
        // group, including --all-groups and single-option router ablations.
        if self
            .path
            .iter()
            .any(|name| matches!(name.as_str(), "masks" | "box_mask" | "balance_bias"))
        {
            return;
        }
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

/// `--freeze-degenerate-routers`: every router parameter (a module path with
/// a `router` component) whose last dimension is 1, found from shapes alone
/// (`lazy_shape`), so finding them initializes nothing.
#[derive(Default)]
struct DegenerateRouters {
    path: Vec<String>,
    /// `(id, path, values, factored moment values)` per tensor.
    found: Vec<(ParamId, String, usize, usize)>,
}

impl<B: Backend> ModuleVisitor<B> for DegenerateRouters {
    fn enter_module(&mut self, name: &str, _container_type: &str) {
        self.path.push(name.to_owned());
    }

    fn exit_module(&mut self, _name: &str, _container_type: &str) {
        self.path.truncate(self.path.len().saturating_sub(1));
    }

    fn visit_float<const D: usize>(&mut self, parameter: &Param<Tensor<B, D>>) {
        let shape = parameter.lazy_shape();
        let columns = shape.as_slice().last().copied().unwrap_or(1);
        let router = self.path.iter().any(|part| part.contains("router"));
        if router && columns == 1 {
            let values = shape.num_elements();
            self.found.push((
                parameter.id,
                self.path.join("."),
                values,
                values / columns + columns,
            ));
        }
    }
}

/// One trained tensor before its update, for `--tensor-telemetry`.
struct ProbeEntry {
    name: String,
    values: usize,
    parameter_rms: f64,
    parameter_absmax: f32,
    gradient_rms: f64,
    gradient_absmax: f32,
    subnormal_parameters: usize,
    subnormal_gradients: usize,
}

/// RMS, largest magnitude and subnormal count of `values`.
fn value_stats(values: &[f32]) -> (f64, f32, usize) {
    let mut squares = 0.0f64;
    let mut absmax = 0.0f32;
    let mut subnormal = 0;
    for &value in values {
        squares += f64::from(value) * f64::from(value);
        absmax = absmax.max(value.abs());
        subnormal += usize::from(value.is_subnormal());
    }
    let count = values.len().max(1) as f64; // audit-allow: tensor sizes are far below 2^53
    ((squares / count).sqrt(), absmax, subnormal)
}

/// Visits the trained tensors in the order the optimizer adaptor updates
/// them (module order, tensors with a gradient only), so its entries line up
/// with the optimizer's [`TensorUpdate`]s.
struct TensorProbe<'a> {
    grads: &'a burn_optim::GradientsParams,
    path: Vec<String>,
    entries: Vec<ProbeEntry>,
    /// Tensors whose values could not be read back (reported, not hidden).
    unreadable: usize,
}

impl<B: AutodiffBackend<FloatElem = f32>> ModuleVisitor<B> for TensorProbe<'_> {
    fn enter_module(&mut self, name: &str, _container_type: &str) {
        self.path.push(name.to_owned());
    }

    fn exit_module(&mut self, _name: &str, _container_type: &str) {
        self.path.truncate(self.path.len().saturating_sub(1));
    }

    fn visit_float<const D: usize>(&mut self, parameter: &Param<Tensor<B, D>>) {
        let Some(gradient) = self.grads.get::<B::InnerBackend, D>(parameter.id) else {
            return;
        };
        let read = |tensor: Tensor<B::InnerBackend, D>| tensor.into_data().to_vec::<f32>();
        match (read(parameter.val().inner()), read(gradient)) {
            (Ok(weights), Ok(gradient)) => {
                let (parameter_rms, parameter_absmax, subnormal_parameters) = value_stats(&weights);
                let (gradient_rms, gradient_absmax, subnormal_gradients) = value_stats(&gradient);
                self.entries.push(ProbeEntry {
                    name: self.path.join("."),
                    values: weights.len(),
                    parameter_rms,
                    parameter_absmax,
                    gradient_rms,
                    gradient_absmax,
                    subnormal_parameters,
                    subnormal_gradients,
                });
            }
            _ => self.unreadable += 1,
        }
    }
}

/// `--tensor-telemetry`: one JSON line per step with every trained tensor's
/// statistics, column-wise (the names once, in the first line).
fn tensor_telemetry_line(
    step: usize,
    lr: f64,
    (entries, unreadable): &(Vec<ProbeEntry>, usize),
    updates: &[TensorUpdate],
    with_names: bool,
) -> Value {
    let aligned = entries.len() == updates.len()
        && entries
            .iter()
            .zip(updates)
            .all(|(entry, update)| entry.values == update.values);
    let column = |f: &dyn Fn(&ProbeEntry) -> Value| -> Value {
        Value::Array(entries.iter().map(f).collect())
    };
    let update_column = |f: &dyn Fn(&TensorUpdate) -> Value| -> Value {
        if aligned {
            Value::Array(updates.iter().map(f).collect())
        } else {
            Value::Null
        }
    };
    let mut line = json!({
        "step": step,
        "lr": lr,
        "aligned": aligned,
        "unreadable": unreadable,
        "p_rms": column(&|e| json!(e.parameter_rms)),
        "p_max": column(&|e| json!(e.parameter_absmax)),
        "g_rms": column(&|e| json!(e.gradient_rms)),
        "g_max": column(&|e| json!(e.gradient_absmax)),
        "sub_p": column(&|e| json!(e.subnormal_parameters)),
        "sub_g": column(&|e| json!(e.subnormal_gradients)),
        "u_rms": update_column(&|u| json!(u.update_rms)),
        "scale": update_column(&|u| json!(u.scale)),
        "row_max": update_column(&|u| json!(u.moments.map(|m| m[0]))),
        "col_max": update_column(&|u| json!(u.moments.map(|m| m[1]))),
        "col_min": update_column(&|u| json!(u.moments.map(|m| m[2]))),
    });
    if with_names {
        line["names"] = column(&|e| json!(e.name));
        line["values"] = column(&|e| json!(e.values));
    }
    line
}

/// Exit status of a run its divergence guard stopped, distinct from a
/// failure (1) and the job queue's pause (75).
const DIVERGED_EXIT: u8 = 86;

/// `<out>/diverged.json`: written when the guard stops a run. A resume of
/// that run is refused while it exists.
const DIVERGED_FILE: &str = "diverged.json";

/// The loss multiplier of `--divergence-drill`.
const DRILL_LOSS_SCALE: f64 = 1e6;

/// `--disk-guard`: before each checkpoint write, the `--out` filesystem must
/// hold `checkpoint_factor` times the last checkpoint's size plus the
/// reserve free, or the run pauses (exit 75) instead of writing (Q08).
#[derive(Debug, Clone)]
struct DiskGuard {
    checkpoint_factor: u64,
    reserve_mib: u64,
}

impl Default for DiskGuard {
    fn default() -> Self {
        Self {
            checkpoint_factor: 3,
            reserve_mib: 1024,
        }
    }
}

/// The disk guard's rule, as the recipe records it.
const DISK_GUARD_RULE: &str =
    "statvfs(out).available >= checkpoint_factor x last checkpoint bytes + reserve_mib MiB \
     before each checkpoint write, else exit 75 with paused_until_unix";

/// Seconds the queue waits before retrying a run the disk guard paused.
const DISK_WAIT_SECS: u64 = 1800;

impl DiskGuard {
    fn json(&self) -> Value {
        json!({
            "rule": DISK_GUARD_RULE,
            "checkpoint_factor": self.checkpoint_factor,
            "reserve_mib": self.reserve_mib,
        })
    }

    fn of_record(value: &Value) -> Result<Self> {
        let field = |name: &str| {
            value
                .get(name)
                .and_then(Value::as_u64)
                .with_context(|| format!("the recorded disk_guard has no {name}"))
        };
        Ok(Self {
            checkpoint_factor: field("checkpoint_factor")?,
            reserve_mib: field("reserve_mib")?,
        })
    }

    /// Free bytes the next checkpoint needs, given the last one's size.
    fn needed_bytes(&self, checkpoint_bytes: u64) -> u64 {
        checkpoint_bytes
            .saturating_mul(self.checkpoint_factor)
            .saturating_add(self.reserve_mib.saturating_mul(1 << 20))
    }
}

/// The disk guard stopped the run before a checkpoint write: the queue's
/// pause (exit 75), not a failure.
#[derive(Debug)]
struct DiskLow {
    paused_until_unix: u64,
    message: String,
}

impl std::fmt::Display for DiskLow {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "disk guard: {}", self.message)
    }
}

impl std::error::Error for DiskLow {}

/// The error a guarded run stops with once its rollbacks are spent.
#[derive(Debug)]
struct Diverged(String);

impl std::fmt::Display for Diverged {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "diverged: {}", self.0)
    }
}

impl std::error::Error for Diverged {}

/// `rules` with the `--guard-*` overrides of `args`, validated.
fn guard_with_overrides(mut rules: GuardRules, args: &Args) -> Result<GuardRules> {
    if let Some(value) = args.guard_grad_factor {
        rules.grad_norm_factor = value;
    }
    if let Some(value) = args.guard_ce_rise {
        rules.ce_rise_nats = value;
    }
    if let Some(value) = args.guard_ce_patience {
        rules.ce_patience = value;
    }
    if let Some(value) = args.guard_warmup {
        rules.warmup = value;
    }
    if let Some(value) = args.guard_max_rollbacks {
        rules.max_rollbacks = value;
    }
    if let Some(value) = args.guard_lr_factor {
        rules.lr_factor = value;
    }
    if let Some(steps) = &args.guard_early_checkpoints {
        rules.early_checkpoints.clone_from(steps);
    }
    rules.validate()?;
    Ok(rules)
}

/// `extras.divergence_guard` of a checkpoint: `(state, rollbacks)`, or
/// `None` when the checkpoint has none (written without the guard).
fn saved_guard(extras: &Value) -> Result<Option<(GuardState, Vec<Value>)>> {
    let Some(saved) = extras.get("divergence_guard") else {
        return Ok(None);
    };
    let state: GuardState = serde_json::from_value(saved["state"].clone())
        .context("parse extras.divergence_guard.state")?;
    let rollbacks = match saved.get("rollbacks") {
        Some(Value::Array(list)) => list.clone(),
        _ => Vec::new(),
    };
    Ok(Some((state, rollbacks)))
}

/// The published `step-NNNNNNNN` checkpoints in `out_dir`, oldest first.
fn published_checkpoints(out_dir: &Path) -> Result<Vec<(usize, PathBuf)>> {
    let mut published = Vec::new();
    if !out_dir.is_dir() {
        return Ok(published);
    }
    for entry in fs::read_dir(out_dir).with_context(|| format!("list {}", out_dir.display()))? {
        let path = entry?.path();
        let step = path
            .file_name()
            .and_then(|name| name.to_str())
            .and_then(|name| name.strip_prefix("step-"))
            .filter(|digits| digits.len() == 8)
            .and_then(|digits| digits.parse::<usize>().ok());
        if let (Some(step), true) = (step, path.is_dir()) {
            published.push((step, path));
        }
    }
    published.sort();
    Ok(published)
}

/// The newest published checkpoint before `step` whose guard state was
/// healthy: `(step, student.mpk, state)`.
fn rollback_target(
    out_dir: &Path,
    step: usize,
    rules: &GuardRules,
) -> Result<Option<(usize, PathBuf, GuardState)>> {
    for (at, dir) in published_checkpoints(out_dir)?.into_iter().rev() {
        if at >= step {
            continue;
        }
        let model = dir.join("student.mpk");
        let Some(state) = TrainState::for_model(&model)? else {
            continue;
        };
        if let Some((guard, _)) = saved_guard(&state.extras)? {
            if guard.healthy(rules) {
                return Ok(Some((at, model, guard)));
            }
        }
    }
    Ok(None)
}

/// Move the published checkpoints after `step` (the diverged stretch) to
/// `<out>/diverged-<rollback>/`, so the replay can publish those steps again
/// and the evidence is kept. Returns the new paths.
fn move_diverged_checkpoints(out_dir: &Path, step: usize, rollback: usize) -> Result<Vec<PathBuf>> {
    let mut moved = Vec::new();
    let target = out_dir.join(format!("diverged-{rollback}"));
    for (at, dir) in published_checkpoints(out_dir)? {
        if at <= step {
            continue;
        }
        fs::create_dir_all(&target).with_context(|| format!("create {}", target.display()))?;
        let name = dir
            .file_name()
            .context("a checkpoint directory has a name")?;
        let destination = target.join(name);
        fs::rename(&dir, &destination)
            .with_context(|| format!("move {} to {}", dir.display(), destination.display()))?;
        moved.push(destination);
    }
    if !moved.is_empty() {
        fs::File::open(out_dir)?.sync_all()?;
    }
    Ok(moved)
}

/// `--divergence-drill STEP[:PASSES]`.
fn parse_drill(spec: &str) -> Result<(usize, usize)> {
    let (step, passes) = match spec.split_once(':') {
        Some((step, passes)) => (step, passes),
        None => (spec, "1"),
    };
    let step = step
        .parse()
        .with_context(|| format!("--divergence-drill step {step:?}"))?;
    let passes = passes
        .parse()
        .with_context(|| format!("--divergence-drill passes {passes:?}"))?;
    ensure!(step > 0, "--divergence-drill step must be positive");
    Ok((step, passes))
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
    /// The run's emitted lines. Held here so a `finish`-time event — the
    /// step-time alert above all — is emitted on the same stream the caller
    /// reads, rather than on a private one it cannot see.
    lines: Vec<String>,
    dir: PathBuf,
    heartbeat: Heartbeat,
    record: RunRecord,
    ledger: fs::File,
    tally: ExposureTally,
    sampler_version: &'static str,
    started: Instant,
    /// Exact step-time percentiles, so the record carries a p95 over every
    /// update this process timed (not a mean over the first window), and the
    /// budget the p95 is checked against when the record is written.
    step_times: diffusionblocks::experiment::timing::StepTimes,
    step_p95_budget: Option<f64>,
    /// The p95 alert, once one has been raised: the run keeps going, but the
    /// record says so exactly once rather than on every later checkpoint.
    step_time_alert: Option<String>,
    /// The last update whose step time was folded, so an emitted alert can
    /// name the step it fired on.
    last_step: Option<usize>,
}

impl Lifecycle {
    /// Fold one update's step time and the tensors its update statistics
    /// RMS-capped into what the record will carry.
    fn timed_update(&mut self, secs: f64, rms_capped_tensors: usize) -> Result<()> {
        self.step_times.push(secs)?;
        self.last_step = Some(self.step_times.updates());
        self.record.resources.time_step(secs, rms_capped_tensors);
        Ok(())
    }

    /// The percentiles, cap counts and p95 alert, written when the record is:
    /// a percentile over the run is a summary, so it is computed at a
    /// checkpoint or at the end, never per update.
    fn record_step_time(&mut self) {
        self.record.resources.step_time = Some(self.step_times.summary());
        if self.step_time_alert.is_none() {
            if let Some(alert) = self.step_times.alert(self.step_p95_budget.unwrap_or(0.0)) {
                self.step_time_alert = Some(alert.message());
                self.record.resources.step_time_alert = self.step_time_alert.clone();
                let _ = self.last_step;
            }
        }
    }
    /// Claim `dir` for this run: refuse it while another live process holds
    /// it, archive an earlier run record, and write `running` state.
    fn start(
        lines: Vec<String>,
        dir: &Path,
        mut record: RunRecord,
        tally: ExposureTally,
        sampler_version: &'static str,
        step_p95_budget: Option<f64>,
    ) -> Result<Self> {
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
            sampler_version,
            lines,
            step_times: diffusionblocks::experiment::timing::StepTimes::default(),
            step_p95_budget,
            step_time_alert: None,
            last_step: None,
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

    /// Record the guard's rules, rollbacks and rate scale (after a rollback).
    fn guard(&mut self, value: Value) -> Result<()> {
        self.record.divergence_guard = Some(value);
        self.record.write(&RunRecord::path(&self.dir))?;
        self.heartbeat.write(&Heartbeat::path(&self.dir))
    }

    fn checkpoint(&mut self, entry: CheckpointRecord) -> Result<()> {
        self.heartbeat.last_durable_step = Some(entry.step);
        self.heartbeat.last_checkpoint = Some(entry.path.clone());
        self.record.resources.checkpoint_write_secs += entry.write_secs;
        self.record.resources.storage_written_bytes += entry.bytes;
        self.record.checkpoints.push(entry);
        self.record_step_time();
        self.record.write(&RunRecord::path(&self.dir))?;
        self.heartbeat.write(&Heartbeat::path(&self.dir))
    }

    fn finish(&mut self, state: RunState, reason: String, early: Option<Value>) -> Result<Value> {
        let mut summary = self.tally.summary();
        summary.sampler_version = self.sampler_version.into();
        runs::write_json_atomic(&self.dir.join("exposure-summary.json"), &summary)?;
        self.record_step_time();
        if let Some(alert) = &self.step_time_alert {
            eprintln!("step-time: {alert}");
            // Emitted on the run's own stream, so the caller reading the lines
            // sees it: a tail regression is the one resource event a watcher is
            // meant to act on while the run is still going.
            let line = json!({
                "step_time_alert": alert,
                "step": self.last_step,
                "budget_secs": self.step_p95_budget.unwrap_or(0.0),
            });
            println!("{}", line);
            self.lines.push(line.to_string());
        }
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
fn heldout_ce<B: Backend<FloatElem = f32>>(
    model: &GeometricStudent<B>,
    data: &LanguageBatch,
    rows: usize,
    seed: u64,
    step: usize,
    bits_per_byte: bool,
    device: &B::Device,
) -> Result<f64> {
    B::seed(device, step_seed(seed ^ HELDOUT_SEED_SALT, step));
    let mut total = 0.0f64;
    let mut weight = 0usize;
    let mut bytes = 0usize;
    for row in 0..rows.min(data.len()) {
        let mask = data.mask(row);
        let end = mask
            .iter()
            .rposition(|&keep| keep > 0.0)
            .context("empty held-out completion mask")?
            + 1;
        let tokens = data.tokens(row);
        bytes += (1..end)
            .filter(|&i| mask[i] > 0.0 && u32::from(tokens[i]) < 256)
            .count();
        let ids: Vec<_> = data.tokens(row)[..end]
            .iter()
            .copied()
            .map(i64::from)
            .collect();
        let input = Tensor::<B, 1, Int>::from_ints(ids.as_slice(), device).reshape([1, end]);
        let mask = Tensor::<B, 1>::from_floats(&mask[..end], device).reshape([1, end]);
        let output = model.specialist_step_boxes(input, mask, &[None], 0.0)?;
        total += f64::from(output.completion_ce) * output.tokens_counted as f64; // audit-allow: token counts are far below 2^53
        weight += output.tokens_counted;
    }
    ensure!(weight > 0, "the held-out traces supervised no tokens");
    if bits_per_byte {
        ensure!(bytes > 0, "the held-out traces supervised no bytes");
        return Ok(total / std::f64::consts::LN_2 / bytes as f64); // audit-allow: byte counts are far below 2^53
    }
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
    match run(args) {
        Ok(_) => Ok(std::process::ExitCode::SUCCESS),
        Err(err) => match err.downcast_ref::<Diverged>() {
            Some(diverged) => {
                println!("{}", json!({ "diverged": diverged.0 }));
                eprintln!("Error: {err:#}");
                Ok(std::process::ExitCode::from(DIVERGED_EXIT))
            }
            None => match err.downcast_ref::<DiskLow>() {
                Some(low) => {
                    println!("{}", json!({ "paused_until_unix": low.paused_until_unix }));
                    Ok(std::process::ExitCode::from(75))
                }
                None => Err(err),
            },
        },
    }
}

/// Train on the backend `--backend` names. The device selector is checked
/// first, then the Cargo feature, as in `dblocks lm`'s runtime validation.
/// A GPU backend builds the model on the CPU backend with the run's seed
/// and moves it over by record (see [`Compute::builds_on_cpu`]), so a fresh
/// GPU run starts from exactly the weights the CPU run would.
///
/// The body runs on a worker thread with a large stack: checkpoint record
/// deserialization nests serde visitors tens of frames deep, which in a
/// debug build can exceed a test harness thread's stack (the same reason
/// `cli_stack_tests` in `dblocks` spawns a sized thread). Results and
/// panics propagate unchanged.
fn run(args: Args) -> Result<Vec<String>> {
    let worker = std::thread::Builder::new()
        .name("nim-distill-low-memory".into())
        .stack_size(64 * 1024 * 1024)
        .spawn(move || run_dispatch(args))
        .context("spawn the training thread")?;
    match worker.join() {
        Ok(result) => result,
        Err(payload) => std::panic::resume_unwind(payload),
    }
}

fn run_dispatch(args: Args) -> Result<Vec<String>> {
    match args.backend {
        TrainerBackend::Ndarray => {
            if let Some(device) = args.device.as_deref() {
                ensure!(
                    device == "cpu",
                    "--backend ndarray takes no --device (or `cpu`), got {device}"
                );
            }
            run_on::<Training>(args, Default::default(), Compute::ndarray())
        }
        TrainerBackend::Wgpu => run_wgpu(args),
        TrainerBackend::Cuda => run_cuda(args),
    }
}

/// Parse `--device` for WGPU: `discrete:N`, `integrated:N` or `virtual:N`
/// (default `discrete:0`), the index a `u16`.
fn parse_wgpu_selector(device: Option<&str>) -> Result<(String, usize)> {
    let selector = device.unwrap_or("discrete:0");
    let (kind, index) = selector.split_once(':').with_context(|| {
        "WGPU device must be discrete:N, integrated:N or virtual:N (zero-based index)"
    })?;
    ensure!(
        matches!(kind, "discrete" | "integrated" | "virtual"),
        "WGPU device must be discrete:N, integrated:N or virtual:N; CPU adapters are not accepted"
    );
    let index: usize = index
        .parse()
        .context("WGPU device index must be a non-negative integer")?;
    ensure!(
        index <= u16::MAX as usize,
        "WGPU device index must be at most {}",
        u16::MAX
    );
    Ok((kind.to_string(), index))
}

/// Train on the WGPU adapter `--device` names, refusing any fallback
/// adapter: the selected device type must match the requested class.
fn run_wgpu(args: Args) -> Result<Vec<String>> {
    let (kind, index) = parse_wgpu_selector(args.device.as_deref())?;
    #[cfg(feature = "wgpu")]
    {
        use burn_wgpu::{graphics::AutoGraphicsApi, init_setup, WgpuDevice};
        use wgpu_types::DeviceType;
        let (device, expected) = match kind.as_str() {
            "discrete" => (WgpuDevice::DiscreteGpu(index), DeviceType::DiscreteGpu),
            "integrated" => (WgpuDevice::IntegratedGpu(index), DeviceType::IntegratedGpu),
            _ => (WgpuDevice::VirtualGpu(index), DeviceType::VirtualGpu),
        };
        let setup =
            std::panic::catch_unwind(|| init_setup::<AutoGraphicsApi>(&device, Default::default()))
                .map_err(|err| {
                    anyhow::anyhow!(
                        "WGPU initialization failed for {kind}:{index}: {}",
                        panic_message(err.as_ref())
                    )
                })?;
        let info = setup.adapter.get_info();
        ensure!(
            info.device_type == expected,
            "WGPU requested {kind}:{index}, but selected {:?} adapter '{}'; refusing fallback",
            info.device_type,
            info.name
        );
        let api = format!("{:?}", info.backend).to_lowercase();
        let compute = Compute {
            backend: format!("wgpu-{api}"),
            device_name: Some(info.name.clone()),
        };
        run_on::<Autodiff<burn_wgpu::Wgpu<f32, i32>>>(args, device, compute)
    }
    #[cfg(not(feature = "wgpu"))]
    {
        let _ = (kind, index);
        anyhow::bail!(
            "WGPU support is not compiled in; rebuild with cargo build --features wgpu --example nim_distill_low_memory"
        )
    }
}

/// Train on CUDA device `--device N` (default 0), checked usable (driver
/// and NVRTC) with a probe sum before anything is trained.
fn run_cuda(args: Args) -> Result<Vec<String>> {
    let selector = args.device.clone().unwrap_or_else(|| "0".to_string());
    let index: usize = selector
        .trim_start_matches("cuda:")
        .parse()
        .with_context(|| format!("--device {selector}: a CUDA ordinal is a number"))?;
    #[cfg(feature = "cuda")]
    {
        use burn_cuda::{Cuda, CudaDevice};
        let device = CudaDevice { index };
        let probe = std::panic::catch_unwind(|| {
            let values = Tensor::<Cuda<f32, i32>, 1>::from_floats([1.0f32, 2.0, 3.0], &device);
            values.sum().into_scalar()
        })
        .map_err(|err| {
            anyhow::anyhow!(
                "CUDA device {index} is not usable (driver, libcuda or NVRTC): {}",
                panic_message(err.as_ref())
            )
        })?;
        ensure!(
            (probe - 6.0).abs() < 1e-6,
            "CUDA device {index} computed 1 + 2 + 3 = {probe}"
        );
        let compute = Compute {
            backend: "cuda".to_string(),
            device_name: Some(format!("cuda:{index}")),
        };
        run_on::<Autodiff<burn_cuda::Cuda<f32, i32>>>(args, device, compute)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = index;
        anyhow::bail!(
            "CUDA support is not compiled in; rebuild with cargo build --features cuda --example nim_distill_low_memory"
        )
    }
}

/// With --wait-for-base, the time until which the queue should pause this
/// job because --base-modules holds no base yet; `None` otherwise.
fn base_pause(args: &Args, now: u64) -> Option<u64> {
    let dir = args.base_modules.as_ref()?;
    (args.wait_for_base && !modules::has_base(dir)).then_some(now + BASE_WAIT_SECS)
}

/// The trainer body on `device` of the autodiff backend `Training` (which
/// shadows the module's ndarray alias of that name; on the CPU backend the
/// two are the same type). `compute` names the backend for the checkpoint
/// host record and whether the model is built on the CPU and transferred.
fn run_on<Training: AutodiffBackend<FloatElem = f32>>(
    args: Args,
    device: Training::Device,
    compute: Compute,
) -> Result<Vec<String>> {
    let mut out = Emitter::default();
    ensure!(
        args.steps > 0 && args.steps_per_group > 0,
        "step counts must be positive"
    );
    ensure!(args.batch_rows > 0, "--batch-rows must be positive");
    ensure!(
        args.checkpoint_every != Some(0),
        "checkpoint interval must be positive"
    );
    let settings = Settings::resolve(&args)?;
    ensure!(
        settings.keep_checkpoints != Some(0),
        "--keep-checkpoints must keep at least one checkpoint"
    );
    ensure!(
        settings.lr.is_finite() && settings.lr > 0.0,
        "lr must be finite and positive"
    );
    ensure!(
        settings.run_dir.is_some() || (args.label.is_none() && args.hypothesis.is_none()),
        "--label and --hypothesis go into a run record: pass --run-dir"
    );
    ensure!(
        settings.trace_preflight || !args.allow_letter_skew,
        "--allow-letter-skew overrides the trace preflight, which this run does not run"
    );
    // A legacy run prints exactly the historical lines; any other profile
    // says first what it resolved.
    if !settings.profile.is_legacy() {
        out.emit(json!({ "quality_profile": settings.json() }));
    }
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
                ensure!(settings.heldout_rows > 0, "--heldout-rows must be positive");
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
            let init_from = args
                .init_expert_from
                .as_deref()
                .map(ModuleId::parse)
                .transpose()?;
            if let Some(source) = &init_from {
                ensure!(
                    *source != module,
                    "--init-expert-from names the trained module itself"
                );
                ensure!(
                    store.experts.contains_key(source),
                    "--init-expert-from {source}: {} holds no such module",
                    dir.display()
                );
            }
            Some(ExpertRun {
                store,
                module,
                request,
                init_from,
            })
        }
        _ => None,
    };
    // An expert run trains a composition of the base and its one expert.
    let config = match &expert {
        Some(run) => run.store.composed_config(&run.request)?,
        None => config,
    };
    // The gate the profile names (Q1: V2 by label with calibrated mixing;
    // legacy: V1 patterns-only), with an explicit --gate-version winning.
    let (mut gate, load_options) = LanguageBatch::gate_for_profile(
        settings.profile,
        args.gate_version.as_deref(),
        args.scan_prompt_secrets,
    )?;
    let learned_record = match &args.learned_model {
        Some(path) => {
            let threshold = args.learned_threshold.context(
                "--learned-model needs --learned-threshold, the calibrated operating point",
            )?;
            ensure!(
                threshold.is_finite() && (0.0..=1.0).contains(&threshold),
                "--learned-threshold {threshold} is not a probability in [0, 1]"
            );
            let model = diffusionblocks::mlcheat::MlCheatModel::load(path)?;
            gate.learned = Some((model, threshold));
            Some(json!({
                "model_sha256": file_sha256(path)?,
                "threshold": threshold,
            }))
        }
        None => {
            ensure!(
                args.learned_threshold.is_none(),
                "--learned-threshold needs --learned-model"
            );
            None
        }
    };
    let load = |path: &Path| {
        LanguageBatch::load_gated_with(path, None, config.context, args.seed, &gate, load_options)
    };
    // q1: the traces must be the bytes their pack manifest records.
    let mut traces_verification = Vec::new();
    if settings.verify_traces {
        for path in std::iter::once(&args.traces).chain(args.heldout_traces.as_ref()) {
            let sha256 = file_sha256(path)?;
            let entry = match manifest_sha256(path)? {
                Some((manifest, recorded)) => {
                    ensure!(
                        sha256 == recorded,
                        "{} is not the file {} records (sha256 {sha256}, recorded {recorded}); \
                         pass --unverified-traces to train on it anyway (recorded)",
                        path.display(),
                        manifest.display()
                    );
                    json!({"traces": path, "sha256": sha256, "manifest": manifest, "verified": true})
                }
                None => json!({
                    "traces": path, "sha256": sha256, "verified": false,
                    "reason": "no manifest.json beside it records its sha256",
                }),
            };
            traces_verification.push(entry);
        }
        out.emit(json!({ "traces_verification": traces_verification }));
    }
    let data = load(&args.traces)?;
    ensure!(
        data.cheat_scan().dropped == 0,
        "AntiCheat rejected rows in the prepared traces"
    );
    let datasets = vec![data.identity()?];
    // The source rows behind each table index, only when something reads them.
    let trace_rows = if settings.trace_preflight || settings.run_dir.is_some() {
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
    if settings.trace_preflight {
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
        "lr": settings.lr,
        "steps_per_group": args.steps_per_group,
    });
    if !settings.profile.is_legacy() {
        recipe["quality_profile"] = json!(settings.profile);
    }
    // Opt-in recipe fields, absent unless set, so a default recipe (and every
    // checkpoint saved before them) compares equal on resume.
    let sampler_version = match settings.sampler {
        Sampler::WithReplacement => runs::SAMPLER_VERSION,
        Sampler::EpochPermutation => {
            recipe["sampler"] = json!(EPOCH_SAMPLER_VERSION);
            EPOCH_SAMPLER_VERSION
        }
        Sampler::LengthBucketed => {
            recipe["sampler"] = json!(LENGTH_BUCKET_SAMPLER_VERSION);
            LENGTH_BUCKET_SAMPLER_VERSION
        }
    };
    let lr_schedule = match settings.lr_schedule {
        LrSchedule::Constant => {
            ensure!(
                settings.warmup_steps == 0,
                "--warmup-steps is the WSD warmup: pass --lr-schedule wsd"
            );
            None
        }
        LrSchedule::Wsd => {
            let mut wsd = wsd_schedule(
                settings.lr,
                args.steps,
                settings.wsd_decay_fraction,
                settings.wsd_floor,
            )?;
            ensure!(
                settings.warmup_steps <= wsd.decay_start,
                "--warmup-steps {} must end before the decay starts at step {}",
                settings.warmup_steps,
                wsd.decay_start
            );
            wsd.warmup_steps = settings.warmup_steps;
            recipe["lr_schedule"] = json!({"kind": "wsd", "shape": "linear", "wsd": wsd});
            Some(wsd)
        }
    };
    if settings.relative_step {
        recipe["relative_step"] = json!(RELATIVE_STEP_RULE);
    }
    if let Some(rules) = &settings.guard {
        recipe["divergence_guard"] = json!(rules);
    }
    let drill = args
        .divergence_drill
        .as_deref()
        .map(parse_drill)
        .transpose()?;
    if settings.heldout_bits_per_byte {
        recipe["heldout_metric"] =
            json!({"metric": "bits-per-byte", "rows": settings.heldout_rows});
    }
    if args.scan_prompt_secrets {
        recipe["prompt_scan"] = json!("secrets");
    }
    if load_options.route_by_label {
        recipe["gate"] = json!({"version": gate.version().as_str(), "routing": "label"});
    }
    if let Some(record) = &learned_record {
        recipe["learned_gate"] = record.clone();
    }
    if let Some(run) = &expert {
        recipe["training_mode"] = json!("causal-ncm-expert-factored-v1");
        recipe["expert_training"] = json!({
            "module": run.module.to_string(),
            "base_digest": run.store.base.base_digest,
        });
        if let Some(source) = &run.init_from {
            recipe["expert_training"]["init_from"] = json!(source.to_string());
        }
    }
    if args.all_groups {
        recipe["all_groups"] = json!(true);
    }
    if args.batch_rows > 1 {
        recipe["batch_rows"] = json!(args.batch_rows);
    }
    if let Some(rule) = &settings.disk_guard {
        recipe["disk_guard"] = rule.json();
    }
    if let Some(decay) = settings.ema_decay {
        recipe["ema_decay"] = json!(decay);
    }
    if compute.backend != BACKEND {
        recipe["compute"] = json!({
            "backend": compute.backend,
            "device": compute.device_name,
        });
    }

    // A GPU backend builds on the CPU backend with this run's seed and
    // moves over by record, so the initial weights are the CPU run's.
    let mut model = if compute.builds_on_cpu() {
        let cpu_device = burn_ndarray::NdArrayDevice::Cpu;
        Autodiff::<Cpu>::seed(&cpu_device, args.seed);
        let cpu_model = GeometricStudent::<Autodiff<Cpu>>::new(&config, &cpu_device)?;
        transfer_student::<Training>(cpu_model, &config, &device)?
    } else {
        Training::seed(&device, args.seed);
        GeometricStudent::<Training>::new(&config, &device)?
    };
    if let (Some(run), None) = (&expert, &args.resume) {
        // The base (and a stored expert) from the module files; a grown
        // expert keeps the seeded constructor's weights unless it is
        // upcycled from another stored module.
        model = run.store.load_into(model, &run.request)?;
        if let (Some(source), Some(_)) = (&run.init_from, &run.request.grow) {
            model = upcycle(model, run, source, &device)?;
        }
    }
    // Single-option routers to leave out of training; named in the recipe
    // (before a resume compares it), their ids taken after every load.
    if settings.freeze_degenerate_routers {
        let mut finder = DegenerateRouters::default();
        model.visit(&mut finder);
        let names: Vec<&String> = finder.found.iter().map(|(_, name, _, _)| name).collect();
        recipe["frozen_degenerate_routers"] = json!(names);
    }
    let stats = (args.telemetry
        || settings.run_dir.is_some()
        || settings.check_finite_updates
        || args.tensor_telemetry.is_some())
    .then(Arc::default);
    let mut optimizer =
        OptimizerAdaptor::<Factored, GeometricStudent<Training>, Training>::from(Factored {
            stats: stats.clone(),
            moment_stats: args.tensor_telemetry.is_some(),
        });
    let mut start = 0;
    let group_count = config.num_layers + 1;
    let mut group_offset = args.group_offset.unwrap_or(0);
    let mut parent = None;
    let mut dataset_events: Vec<Value> = Vec::new();
    let host = HostRecord::current();
    let mut host_changes: Vec<Value> = Vec::new();
    let mut resumed_host_change = None;
    // Supervised tokens counted over every accepted update, resumes and
    // rollbacks included (a rollback restores its checkpoint's count);
    // recorded in each checkpoint's extras as its training compute, so a
    // later evaluation can spend the same budget on a baseline.
    let active_params = diffusionblocks::matched::student_active_params(&config)?;
    let mut supervised_tokens_seen: u64 = 0;
    // A resumed run's checkpointed EMA shadow and its update count, when
    // the checkpoint recorded them.
    let mut resumed_shadow: Option<GeometricStudent<Training>> = None;
    let mut resumed_ema_updates: u64 = 0;
    // The guard's statistics and rollbacks so far (a resume continues them).
    let mut guard_state = settings.guard.as_ref().map(|_| GuardState::default());
    let mut rollbacks: Vec<Value> = Vec::new();
    if let (Some(_), Some(_), Some(out_dir)) = (&settings.guard, &args.resume, &args.out) {
        let marker = out_dir.join(DIVERGED_FILE);
        if marker.is_file() {
            return Err(anyhow::Error::new(Diverged(format!(
                "{} records that this run diverged; delete it to resume anyway",
                marker.display()
            ))));
        }
    }
    if let (Some(run), None) = (&expert, &args.resume) {
        dataset_events.push(json!({
            "kind": "expert-compose",
            "at_step": 0,
            "module": run.module.to_string(),
            "grown": run.request.grow.is_some(),
            "init_from": run
                .init_from
                .as_ref()
                .filter(|_| run.request.grow.is_some())
                .map(ToString::to_string),
            "base_digest": run.store.base.base_digest,
            "rows": data.len(),
            "sampler_version": sampler_version,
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
            if let Some(Value::Array(changes)) = state.extras.get("host_changes") {
                host_changes.clone_from(changes);
            }
            supervised_tokens_seen =
                diffusionblocks::matched::student_training_compute(&state, &config)
                    .map_or(0, |compute| compute.tokens);
            if let (Some(_), Some((saved, saved_rollbacks))) =
                (&settings.guard, saved_guard(&state.extras)?)
            {
                guard_state = Some(saved);
                rollbacks = saved_rollbacks;
            }
            resumed_host_change = host_change(
                state.extras.get("host"),
                &host,
                state.step,
                args.allow_host_change,
                &compute.backend,
            )?;
            if let Some(change) = &resumed_host_change {
                out.emit(json!({ "host_change": change }));
                host_changes.push(change.clone());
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
                    "sampler_version": sampler_version,
                }));
            }
            let page = state
                .optimizer
                .as_ref()
                .context("checkpoint has no optimizer state")?;
            optimizer = optimizer.load_record(checkpoint::load_record(&state_dir, page, &device)?);
            if let Some(ema_file) = &state.ema {
                let shadow = checkpoint::load_record(&state_dir, ema_file, &device)?;
                resumed_shadow =
                    Some(GeometricStudent::<Training>::new(&config, &device)?.load_record(shadow));
                resumed_ema_updates = state.extras["ema_updates"].as_u64().unwrap_or(0);
            }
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
                "sampler_version": sampler_version,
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
    // Likewise a finished run with a done marker only writes the marker.
    let marker_only =
        start == args.steps && args.export_expert.is_none() && args.done_marker.is_some();
    ensure!(
        start < args.steps || export_only || marker_only,
        "checkpoint already reached the requested step count"
    );

    // The shadow EMA starts from the checkpointed shadow when the resumed
    // checkpoint recorded one, else from the loaded weights (forced first:
    // cloning a lazy parameter would draw different values under the same
    // id). It is checkpointed with the run from here on.
    let mut ema_model = settings.ema_decay.map(|decay| match resumed_shadow.take() {
        Some(shadow) => Ema::from_parts(
            shadow,
            decay,
            usize::try_from(resumed_ema_updates).unwrap_or(0),
        ),
        None => {
            diffusionblocks::tensor_ext::force_initialization(&model);
            Ema::new(&model, decay)
        }
    });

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
            let rotation = groups
                .layers
                .into_values()
                .rev()
                .chain(std::iter::once(groups.shared));
            if args.all_groups {
                // One group: every parameter, in the rotation's order.
                let mut all = Group::default();
                for group in rotation {
                    all.ids.extend(group.ids);
                    all.values += group.values;
                    all.moment_values += group.moment_values;
                    all.sizes.extend(group.sizes);
                }
                vec![all]
            } else {
                rotation.collect()
            }
        }
    };
    let groups = if settings.freeze_degenerate_routers {
        let mut finder = DegenerateRouters::default();
        model.visit(&mut finder);
        let frozen: BTreeMap<ParamId, (usize, usize)> = finder
            .found
            .iter()
            .map(|(id, _, values, moments)| (*id, (*values, *moments)))
            .collect();
        out.emit(json!({ "frozen_degenerate_routers": {
            "tensors": finder.found.iter().map(|(_, name, _, _)| name).collect::<Vec<_>>(),
            "values": frozen.values().map(|(values, _)| values).sum::<usize>(),
        }}));
        groups
            .into_iter()
            .map(|group| {
                let mut sizes = group.sizes.into_iter();
                let mut kept = Group {
                    values: group.values,
                    moment_values: group.moment_values,
                    ..Group::default()
                };
                for id in group.ids {
                    let size = sizes.next();
                    match frozen.get(&id) {
                        Some((values, moments)) => {
                            kept.values -= values;
                            kept.moment_values -= moments;
                        }
                        None => {
                            kept.ids.push(id);
                            kept.sizes.extend(size);
                        }
                    }
                }
                kept
            })
            .collect::<Vec<_>>()
    } else {
        groups
    };
    let schedule = GroupSchedule::new(groups.len(), args.steps_per_group, group_offset)?;
    let full_cycles = if settings.require_full_cycles {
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
    // The disk guard's measure of a checkpoint: the resumed one's size, else
    // the f32 bytes of the parameters and their factored moments.
    let mut last_checkpoint_bytes = match args.resume.as_deref().and_then(Path::parent) {
        Some(dir) => runs::dir_bytes(dir)?,
        None => u64::try_from(4 * (values + moments))?,
    };
    out.emit(json!({
        "parameters": values, "selected_parameters_at_most": peak_group,
        "fp32_resident_weight_bytes": 4 * values,
        "fp32_gradient_bytes_at_most": 4 * peak_group,
        "fp32_factored_moment_bytes_at_most": 4 * moments,
        "groups": groups.len(), "rows": data.len(), "resumed_from": start,
    }));
    if args.telemetry
        || group_offset != 0
        || settings.require_full_cycles
        || args.continue_group_cursor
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
        (Some(path), _) => Some(MetricSource::Heldout(Box::new(load(path)?))),
        (None, Some(path)) => Some(MetricSource::File(path.clone())),
        (None, None) => None,
    };
    let parent_digest = parent.as_ref().map(|p: &ParentRef| p.model_sha256.clone());
    let label = args.label.clone().unwrap_or_else(|| "unlabeled".into());
    let mut life = match &settings.run_dir {
        None => None,
        Some(dir) => {
            let mut manifest = json!({
                "trainer": "nim_distill_low_memory",
                "recipe": recipe,
                "seed": args.seed,
                "start_step": start,
                "target_step": args.steps,
                "traces": datasets,
                "parent_mode": parent.as_ref().map(|p: &ParentRef| p.mode.clone()),
                "parent_model_sha256": parent_digest,
                "sampler_version": sampler_version,
                "intervention": {
                    "group_offset": group_offset,
                    "continue_group_cursor": args.continue_group_cursor,
                    "require_full_cycles": settings.require_full_cycles,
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
                        "heldout_rows": args.heldout_traces.as_ref().map(|_| settings.heldout_rows),
                    })),
                },
            });
            // Keys a legacy run without a host change or a traces check never
            // had, so its manifest (and run id) is the historical one.
            if !settings.profile.is_legacy() {
                manifest["quality_profile"] = settings.json();
            }
            if let Some(change) = &resumed_host_change {
                manifest["intervention"]["host_change"] = change.clone();
            }
            if let Some(spec) = &args.divergence_drill {
                manifest["intervention"]["divergence_drill"] = json!(spec);
            }
            if settings.verify_traces || args.unverified_traces {
                manifest["intervention"]["traces_verification"] = json!({
                    "checked": traces_verification,
                    "unverified_traces": args.unverified_traces,
                });
            }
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
                    host: Some(host.clone()),
                    ..ResourceRecord::default()
                },
                last_metrics: Value::Null,
                started_unix_secs: checkpoint::unix_now(),
                finished_unix_secs: None,
                wall_secs: None,
                divergence_guard: settings.guard.as_ref().map(|rules| {
                    json!({
                        "rules": rules,
                        "rollbacks": rollbacks,
                        "lr_scale": rules.lr_scale(rollbacks.len()),
                    })
                }),
            };
            let tally = ExposureTally::new(groups.len(), data.len());
            let life = Lifecycle::start(
                Vec::new(),
                dir,
                record,
                tally,
                sampler_version,
                args.step_p95_budget,
            )?;
            out.emit(json!({"run": {"run_id": life.record.run_id, "dir": dir}}));
            Some(life)
        }
    };

    // The last completed step and the last checkpoint this run published,
    // for the done marker.
    let mut progress: (usize, Option<PathBuf>) = (start, None);
    // Everything after the run directory is claimed reports its failure there.
    let outcome = (|| -> Result<String> {
        if let (Some(stop), Some(source)) = (early_stop.as_mut(), metric_source.as_ref()) {
            let incumbent = match source {
                MetricSource::Heldout(heldout) => Some(heldout_ce(
                    &model.valid(),
                    heldout,
                    settings.heldout_rows,
                    args.seed,
                    start,
                    settings.heldout_bits_per_byte,
                    &device,
                )?),
                MetricSource::File(path) => runs::metric_at_step(path, start)?,
            };
            if let Some(value) = incumbent {
                stop.baseline(start, value)?;
                out.emit(json!({"early_stop": {"step": start, "baseline": value}}));
            }
            // A resumed run keeps the best checkpoint an earlier attempt pinned,
            // or pins the resumed checkpoint when it is the best so far.
            if let Some(out_dir) = &args.out {
                let earlier = read_best(out_dir)?;
                let better = |a: f64, b: f64| match stop.goal {
                    MetricGoal::Min => a < b,
                    MetricGoal::Max => a > b,
                };
                match (earlier, stop.best, &args.resume) {
                    (Some((at, value, _)), Some((_, now)), _) if better(value, now) => {
                        stop.best = Some((at, value));
                    }
                    (_, Some((at, value)), Some(resumed)) if at == start => {
                        modules::write_json(
                            &out_dir.join(BEST_FILE),
                            &json!({"step": at, "value": value, "checkpoint": resumed}),
                        )?;
                    }
                    _ => {}
                }
            }
        }
        // The guard's fallback target: the state this process started from.
        let start_guard = guard_state.clone().unwrap_or_default();
        let start_healthy = settings
            .guard
            .as_ref()
            .is_none_or(|rules| start_guard.healthy(rules));
        let initial_tokens = supervised_tokens_seen;
        let initial_model = match (&settings.guard, &args.resume) {
            (Some(_), None) => {
                diffusionblocks::tensor_ext::force_initialization(&model);
                Some(model.clone())
            }
            _ => None,
        };
        // The early-stop state at each checkpoint, for a rollback to restore.
        let mut early_snapshots: BTreeMap<usize, Option<EarlyStop>> = BTreeMap::new();
        if settings.guard.is_some() {
            early_snapshots.insert(start, early_stop.clone());
        }
        let mut stopped_early: Option<String> = None;
        let sparse_dispatch = args
            .sparse_dispatch
            .unwrap_or(expert_plan.is_some() || args.batch_rows > 1);
        let prefix_layer = if expert_plan.is_some() && !model.trunk().has_routing_state() {
            model.first_mosme_layer().filter(|&layer| layer > 0)
        } else {
            None
        };
        let prefix_cache_mib =
            args.prefix_cache_mib
                .unwrap_or(if prefix_layer.is_some() { 128 } else { 0 });
        let mut prefix_cache = PrefixCache::new(prefix_cache_mib);
        let mut cached_geom_eta: Option<f32> = None;
        let mut active = None;
        let rows = u64::try_from(data.len())?;
        let mut epoch_order = None;
        let mut tensor_file = match &args.tensor_telemetry {
            Some(path) => Some(
                fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(path)
                    .with_context(|| format!("open {}", path.display()))?,
            ),
            None => None,
        };
        let mut tensor_names = false;
        let mut step = start;
        while step < args.steps {
            let timer = Instant::now();
            let index = schedule.group_at(step);
            let trainable = &groups[index];
            if active != Some(index) {
                model = trainable.freeze(model);
                active = Some(index);
                // When the geometric stream is frozen (every `--train-expert`
                // step, and every rotating trunk-layer group before `shared`),
                // the metric's Lipschitz step size `eta` is constant across
                // the whole group — compute it once instead of 24 power
                // iterations on every step.
                let geom_frozen =
                    expert_plan.is_some() || (!args.all_groups && index + 1 < groups.len());
                cached_geom_eta = geom_frozen.then(|| model.geom_step_size());
            }
            let seed = step_seed(args.seed, step);
            Training::seed(&device, seed);
            // The update's rows are sampler slots `step * N .. step * N + N`;
            // with one row the slot is the step, the historical draw.
            let picked = (0..args.batch_rows)
                .map(|j| {
                    let slot = step * args.batch_rows + j;
                    Ok(match settings.sampler {
                        Sampler::WithReplacement => {
                            usize::try_from(step_seed(args.seed, slot) % rows)?
                        }
                        Sampler::EpochPermutation => {
                            epoch_row(args.seed, slot, data.len(), &mut epoch_order)?
                        }
                        Sampler::LengthBucketed => bucketed_epoch_row(
                            args.seed,
                            slot,
                            args.batch_rows,
                            &data,
                            &mut epoch_order,
                        )?,
                    })
                })
                .collect::<Result<Vec<usize>>>()?;
            let batch = RowBatch::gather(&data, &picked)?;
            let shape = [batch.rows(), batch.width];
            let input =
                Tensor::<Training, 1, Int>::from_ints(batch.ids.as_slice(), &device).reshape(shape);
            let mask =
                Tensor::<Training, 1>::from_floats(batch.mask.as_slice(), &device).reshape(shape);
            let prefix = match prefix_layer {
                Some(upto_layer) => Some((
                    upto_layer,
                    prefix_cache
                        .batch_prefix(&model, &data, &picked, &batch, upto_layer, &device)?,
                )),
                None => None,
            };
            let fast_opts = FastStepOptions {
                sparse_dispatch,
                skip_refine_trace: true,
                skip_frozen_noop_geom: true,
                cached_geom_eta,
            };
            // The update's loss, its completion CE (with several rows, the
            // mean of theirs), each row's CE, and whether every row
            // supervised a target.
            let (output_loss, completion_ce, row_ce, supervised, step_tokens) = if batch.rows() == 1
            {
                let output = model.specialist_step_boxes_with(
                    input,
                    mask,
                    &[None],
                    0.0,
                    prefix,
                    fast_opts,
                )?;
                let ce = output.completion_ce;
                (
                    output.loss,
                    ce,
                    vec![ce],
                    output.tokens_counted > 0,
                    u64::try_from(output.tokens_counted)?,
                )
            } else {
                let output = model.specialist_step_rows_with(
                    input,
                    mask,
                    &batch.lengths,
                    prefix,
                    fast_opts,
                )?;
                let row_ce: Vec<f32> = output
                    .row_ce
                    .into_data()
                    .convert::<f32>()
                    .iter::<f32>()
                    .collect();
                // audit-allow: a batch holds far fewer than 2^24 rows
                let mean =
                    row_ce.iter().map(|&ce| f64::from(ce)).sum::<f64>() / row_ce.len() as f64;
                let supervised = batch.supervised.iter().all(|&targets| targets > 0);
                let counted: usize = batch.supervised.iter().sum();
                (
                    output.loss,
                    mean as f32, // audit-allow: a CE is far inside f32
                    row_ce,
                    supervised,
                    u64::try_from(counted)?,
                )
            };
            let completed = step + 1;
            let lr_scale = settings
                .guard
                .as_ref()
                .map_or(1.0, |rules| rules.lr_scale(rollbacks.len()));
            // Every way an update can go wrong under the guard ends this block
            // with the divergence; without the guard it is an error, as before.
            let diverged: Option<Divergence> = 'update: {
                if !(completion_ce.is_finite() && supervised) {
                    ensure!(
                        settings.guard.is_some(),
                        "step {} has no finite completion loss",
                        step + 1
                    );
                    break 'update Some(Divergence::non_finite(
                        completed,
                        "completion_ce",
                        Some(f64::from(completion_ce)),
                    ));
                }
                let loss = match drill {
                    Some((at, passes)) if completed >= at && rollbacks.len() < passes => {
                        output_loss.clone() * DRILL_LOSS_SCALE
                    }
                    _ => output_loss.clone(),
                };
                let mut grads = trainable.gradients::<Training, _>(&mut loss.backward(), &model);
                if let Some(plan) = &expert_plan {
                    plan.mask_gradients::<Training>(&mut grads);
                }
                let norm = quality::global_grad_norm(&model, &grads);
                if !(norm.is_finite() && norm > 0.0) {
                    ensure!(
                        settings.guard.is_some(),
                        "step {} has invalid gradients",
                        step + 1
                    );
                    break 'update Some(Divergence::non_finite(
                        completed,
                        "gradient_norm",
                        Some(f64::from(norm)),
                    ));
                }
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
                let lr = scheduled_lr(
                    settings.lr,
                    lr_schedule.as_ref(),
                    settings.relative_step,
                    step,
                ) * lr_scale;
                let probed = match &tensor_file {
                    Some(_) => {
                        let mut probe = TensorProbe {
                            grads: &grads,
                            path: Vec::new(),
                            entries: Vec::new(),
                            unreadable: 0,
                        };
                        model.visit(&mut probe);
                        Some((probe.entries, probe.unreadable))
                    }
                    None => None,
                };
                model = optimizer.step(lr, model, grads);
                if let (Some(plan), Some(frozen)) = (&expert_plan, &frozen) {
                    model = plan.restore_frozen(model, frozen)?;
                }
                if let Some(ema) = ema_model.as_mut() {
                    ema.update::<Training>(&model);
                }
                supervised_tokens_seen = supervised_tokens_seen
                    .checked_add(step_tokens)
                    .context("the supervised token count overflowed u64")?;
                progress.0 = completed;
                let update = match &stats {
                    Some(stats) => Some(UpdateTelemetry::of(&stats.lock().map_err(|_| {
                        anyhow::anyhow!("the update statistics lock was poisoned")
                    })?)),
                    None => None,
                };
                if let Some(update) = &update {
                    if !update.finite() {
                        ensure!(
                        settings.guard.is_some(),
                        "step {completed} produced a non-finite update in {} of {} tensors; the \
                         weights in memory are not checkpointed",
                        update.nonfinite_tensors,
                        update.tensors
                    );
                        break 'update Some(Divergence::non_finite(completed, "update", None));
                    }
                }
                if let (Some(file), Some(probed), Some(stats)) =
                    (tensor_file.as_mut(), &probed, &stats)
                {
                    let updates = stats
                        .lock()
                        .map_err(|_| anyhow::anyhow!("the update statistics lock was poisoned"))?;
                    let line =
                        tensor_telemetry_line(completed, lr, probed, &updates, !tensor_names);
                    tensor_names = true;
                    writeln!(file, "{line}").context("append to --tensor-telemetry")?;
                }
                let step_secs = timer.elapsed().as_secs_f64();
                let capped_now = update.as_ref().map_or(0, |u| u.rms_capped_tensors);
                let memory = runs::process_memory();
                let mut line = json!({
                    "step": completed, "group": index, "completion_ce": completion_ce,
                    "gradient_norm": norm,
                    "sequence_bytes_and_markers": batch.lengths.iter().sum::<usize>(),
                });
                if let (true, Some(fields)) = (batch.rows() > 1, line.as_object_mut()) {
                    fields.insert("rows".into(), json!(batch.rows()));
                    fields.insert("padded_length".into(), json!(batch.width));
                    fields.insert(
                        "supervised_targets".into(),
                        json!(batch.supervised.iter().sum::<usize>()),
                    );
                }
                if let (true, Some(fields)) = (
                    lr_schedule.is_some() || settings.relative_step || settings.guard.is_some(),
                    line.as_object_mut(),
                ) {
                    fields.insert("lr".into(), json!(lr));
                }
                let mut telemetry = update.as_ref().map_or(Value::Null, UpdateTelemetry::json);
                if let Some(fields) = telemetry.as_object_mut() {
                    fields.insert("step_secs".into(), json!(step_secs));
                    fields.insert("peak_rss_kib".into(), json!(memory.peak_rss_kib));
                }
                if args.telemetry {
                    if let (Some(line), Some(fields)) =
                        (line.as_object_mut(), telemetry.as_object())
                    {
                        line.extend(fields.clone());
                    }
                }
                out.emit(line);
                if let Some(life) = life.as_mut() {
                    if let Some(fields) = telemetry.as_object_mut() {
                        fields.insert("completion_ce".into(), json!(completion_ce));
                        fields.insert("gradient_norm".into(), json!(norm));
                    }
                    // One exposure per row; a row of a batch carries its own CE.
                    for (j, &row) in picked.iter().enumerate() {
                        let mut exposure = Exposure::new(
                            completed,
                            row,
                            table_row(row)?,
                            batch.target_bytes[j],
                            index,
                        );
                        exposure.sampler_version = sampler_version.into();
                        exposure.telemetry = telemetry.clone();
                        if let (true, Some(fields)) =
                            (batch.rows() > 1, exposure.telemetry.as_object_mut())
                        {
                            fields.insert("row_completion_ce".into(), json!(row_ce[j]));
                            fields.insert("batch_slot".into(), json!(j));
                        }
                        life.exposure(&exposure)?;
                    }
                    life.timed_update(step_secs, capped_now)?;
                    if let Some(alert) = &life.step_time_alert {
                        out.emit(json!({ "step_time_alert": alert }));
                    }
                    life.step(completed, telemetry)?;
                }
                match (&settings.guard, guard_state.as_mut()) {
                    (Some(rules), Some(state)) => {
                        state.observe(rules, completed, f64::from(completion_ce), f64::from(norm))
                    }
                    _ => None,
                }
            };
            if let Some(divergence) = diverged {
                let rules = settings
                    .guard
                    .as_ref()
                    .context("a divergence was called without a guard")?;
                out.emit(json!({ "divergence": divergence.json() }));
                let disk = match &args.out {
                    Some(dir) => rollback_target(dir, completed, rules)?,
                    None => None,
                };
                // The newest healthy state before the divergence: a published
                // checkpoint, or the state this process started from.
                let target = match (disk, start_healthy) {
                    (Some((at, path, state)), _) if at >= start => Some((at, Some(path), state)),
                    (_, true) => Some((start, None, start_guard.clone())),
                    (Some((at, path, state)), false) => Some((at, Some(path), state)),
                    (None, false) => None,
                };
                let exhausted = rollbacks.len() >= rules.max_rollbacks;
                let Some((to_step, to_path, restored)) = target.filter(|_| !exhausted) else {
                    let why = if exhausted {
                        format!(
                            "{} rule at step {completed} after {} rollback(s)",
                            divergence.rule,
                            rollbacks.len()
                        )
                    } else {
                        format!(
                            "{} rule at step {completed} with no healthy checkpoint to roll back to",
                            divergence.rule
                        )
                    };
                    if let Some(dir) = &args.out {
                        modules::write_json(
                            &dir.join(DIVERGED_FILE),
                            &json!({
                                "schema": "nim-distill-diverged/1",
                                "message": why,
                                "divergence": divergence.json(),
                                "rollbacks": rollbacks,
                                "unix_secs": checkpoint::unix_now(),
                            }),
                        )?;
                    }
                    return Err(anyhow::Error::new(Diverged(why)));
                };
                let number = rollbacks.len() + 1;
                let moved = match &args.out {
                    Some(dir) => move_diverged_checkpoints(dir, to_step, number)?,
                    None => Vec::new(),
                };
                let mut rollback_shadow: Option<GeometricStudent<Training>> = None;
                let mut rollback_ema_updates: u64 = 0;
                match to_path.as_ref().or(args.resume.as_ref()) {
                    Some(path) => {
                        let state = TrainState::for_model(path)?
                            .context("the rollback checkpoint has no training sidecar")?;
                        let state_dir = TrainState::dir_for(path);
                        state.verify_files(&state_dir)?;
                        let page = state
                            .optimizer
                            .as_ref()
                            .context("the rollback checkpoint has no optimizer state")?;
                        model = checkpoint::load(model, path, &device)?;
                        optimizer = OptimizerAdaptor::from(Factored {
                            stats: stats.clone(),
                            moment_stats: args.tensor_telemetry.is_some(),
                        })
                        .load_record(checkpoint::load_record(&state_dir, page, &device)?);
                        supervised_tokens_seen =
                            diffusionblocks::matched::student_training_compute(&state, &config)
                                .map_or(0, |compute| compute.tokens);
                        if let Some(ema_file) = &state.ema {
                            let shadow = checkpoint::load_record(&state_dir, ema_file, &device)?;
                            rollback_shadow = Some(
                                GeometricStudent::<Training>::new(&config, &device)?
                                    .load_record(shadow),
                            );
                            rollback_ema_updates =
                                state.extras["ema_updates"].as_u64().unwrap_or(0);
                        }
                    }
                    None => {
                        model = initial_model
                            .clone()
                            .context("the guard kept no start state to roll back to")?;
                        supervised_tokens_seen = initial_tokens;
                        optimizer = OptimizerAdaptor::from(Factored {
                            stats: stats.clone(),
                            moment_stats: args.tensor_telemetry.is_some(),
                        });
                    }
                }
                // The shadow follows the weights a rollback restored: the
                // checkpointed shadow and its update count when the target
                // recorded them, else a fresh shadow of the restored
                // weights keeping the current update count (and its ramp).
                if let (Some(ema), Some(decay)) = (ema_model.as_mut(), settings.ema_decay) {
                    *ema = match rollback_shadow.take() {
                        Some(shadow) => Ema::from_parts(
                            shadow,
                            decay,
                            usize::try_from(rollback_ema_updates).unwrap_or(0),
                        ),
                        None => Ema::from_parts(model.clone(), decay, ema.updates()),
                    };
                }
                guard_state = Some(restored);
                let record = json!({
                    "rollback": number,
                    "detected_at_step": completed,
                    "rule": divergence.rule,
                    "detail": divergence.detail,
                    "to_step": to_step,
                    "to_checkpoint": to_path
                        .as_ref()
                        .map_or_else(|| "start".to_string(), |p| p.display().to_string()),
                    "lr_scale": rules.lr_scale(number),
                    "moved_checkpoints": moved,
                    "unix_secs": checkpoint::unix_now(),
                });
                out.emit(json!({ "rollback": record }));
                rollbacks.push(record);
                // The early-stop state as it was at the target, and a best.json
                // that names no checkpoint of the diverged stretch.
                if let Some((_, snapshot)) = early_snapshots.range(..=to_step).next_back() {
                    early_stop = snapshot.clone();
                }
                if let (Some(dir), Some(stop)) = (&args.out, early_stop.as_ref()) {
                    let best_path = dir.join(BEST_FILE);
                    if best_path.is_file() && read_best(dir)?.is_none() {
                        let kept = stop.best.and_then(|(at, value)| {
                            let path = dir.join(format!("step-{at:08}")).join("student.mpk");
                            path.is_file().then_some((at, value, path))
                        });
                        match kept {
                            Some((at, value, path)) => modules::write_json(
                                &best_path,
                                &json!({"step": at, "value": value, "checkpoint": path}),
                            )?,
                            None => fs::remove_file(&best_path)
                                .with_context(|| format!("remove {}", best_path.display()))?,
                        }
                    }
                }
                progress = (to_step, to_path.or_else(|| args.resume.clone()));
                active = None;
                if let Some(life) = life.as_mut() {
                    life.guard(json!({
                        "rules": rules,
                        "rollbacks": rollbacks,
                        "lr_scale": rules.lr_scale(rollbacks.len()),
                    }))?;
                }
                step = to_step;
                continue;
            }
            let mut wrote_checkpoint = false;
            if let Some(out_dir) = &args.out {
                if completed == args.steps
                    || args.checkpoint_every.is_some_and(|n| completed % n == 0)
                    || settings
                        .guard
                        .as_ref()
                        .is_some_and(|rules| rules.early_checkpoints.contains(&completed))
                {
                    wrote_checkpoint = true;
                    let write_timer = Instant::now();
                    fs::create_dir_all(out_dir)?;
                    if let Some(rule) = &settings.disk_guard {
                        let needed = rule.needed_bytes(last_checkpoint_bytes);
                        let free = disk_available_bytes(out_dir)?;
                        if free < needed {
                            let paused_until_unix = checkpoint::unix_now() + DISK_WAIT_SECS;
                            out.emit(json!({"disk_guard": {
                                "step": completed,
                                "out": out_dir,
                                "free_bytes": free,
                                "needed_bytes": needed,
                                "last_checkpoint_bytes": last_checkpoint_bytes,
                                "paused_until_unix": paused_until_unix,
                            }}));
                            return Err(anyhow::Error::new(DiskLow {
                                paused_until_unix,
                                message: format!(
                                    "{} has {free} bytes free, the step {completed} checkpoint \
                                     needs {needed}; pausing instead of writing",
                                    out_dir.display()
                                ),
                            }));
                        }
                    }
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
                    let ema_file = match &ema_model {
                        Some(ema) => Some(checkpoint::save_record::<Training, _>(
                            ema.shadow().clone().into_record(),
                            &staging.join("student.state"),
                            "ema",
                        )?),
                        None => None,
                    };
                    let cursor = schedule.cursor_after(completed);
                    let training_compute =
                        serde_json::to_value(diffusionblocks::matched::TrainingCompute::six_nd(
                            active_params,
                            supervised_tokens_seen,
                        ))?;
                    let mut extras = json!({
                        "training_compute": training_compute,
                        "group_cursor": {
                            "schedule": runs::GROUP_SCHEDULE,
                            "groups": schedule.groups,
                            "steps_per_group": schedule.steps_per_group,
                            "group_offset": schedule.offset,
                            "next_group": cursor.next_group,
                            "updates_into_group": cursor.updates_into_group,
                        },
                        "sampler": {
                            "version": sampler_version,
                            "rows": data.len(),
                            "shuffle_seed": args.seed,
                        },
                        "dataset_events": dataset_events,
                        "build_provenance": build,
                        "trainer_source_sha256": trainer_source_sha256,
                        "host": host_json(&host, &compute.backend)?,
                    });
                    if !host_changes.is_empty() {
                        extras["host_changes"] = json!(host_changes);
                    }
                    if let Some(ema) = &ema_model {
                        extras["ema_updates"] = json!(ema.updates());
                    }
                    if let (Some(rules), Some(state)) = (&settings.guard, &guard_state) {
                        extras["divergence_guard"] = json!({
                            "state": state,
                            "healthy": state.healthy(rules),
                            "rollbacks": rollbacks,
                            "lr_scale": rules.lr_scale(rollbacks.len()),
                        });
                    }
                    if args.batch_rows > 1 {
                        extras["sampler"]["batch_rows"] = json!(args.batch_rows);
                        extras["sampler"]["slots"] = json!(BATCH_SLOTS);
                    }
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
                        ema: ema_file,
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
                    progress.1 = Some(final_dir.join("student.mpk"));
                    let mut line = json!({"checkpoint": final_dir.join("student.mpk")});
                    let write_secs = write_timer.elapsed().as_secs_f64();
                    let bytes = runs::dir_bytes(&final_dir)?;
                    last_checkpoint_bytes = bytes;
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
                    if let Some(keep) = settings.keep_checkpoints {
                        let pruned = prune_checkpoints(out_dir, keep)?;
                        if !pruned.is_empty() {
                            out.emit(json!({ "pruned_checkpoints": pruned }));
                        }
                    }
                }
            }
            if let (Some(stop), Some(source), Some(window)) = (
                early_stop.as_mut(),
                metric_source.as_ref(),
                args.early_stop_window,
            ) {
                let final_heldout =
                    completed == args.steps && matches!(source, MetricSource::Heldout(_));
                if completed % window == 0 || final_heldout {
                    let value = match source {
                        MetricSource::Heldout(heldout) => heldout_ce(
                            &model.valid(),
                            heldout,
                            settings.heldout_rows,
                            args.seed,
                            completed,
                            settings.heldout_bits_per_byte,
                            &device,
                        )?,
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
                    // The shadow EMA scored beside the raw weights (diagnostic
                    // only: the verdict above is the raw weights').
                    if let (Some(ema), MetricSource::Heldout(heldout)) = (&ema_model, &source) {
                        let shadow = heldout_ce(
                            &ema.shadow().valid(),
                            heldout,
                            settings.heldout_rows,
                            args.seed,
                            completed,
                            settings.heldout_bits_per_byte,
                            &device,
                        )?;
                        out.emit(json!({"ema_heldout": {
                            "step": completed,
                            "value": shadow.is_finite().then_some(shadow),
                            "ema_updates": ema.updates(),
                        }}));
                    }
                    // Pin this window's checkpoint when it is the new best.
                    let published = args
                        .out
                        .as_ref()
                        .map(|dir| dir.join(format!("step-{completed:08}")).join("student.mpk"))
                        .filter(|path| path.is_file());
                    if let (Some(path), Some(dir), true) = (
                        &published,
                        &args.out,
                        stop.best.map(|(at, _)| at) == Some(completed),
                    ) {
                        modules::write_json(
                            &dir.join(BEST_FILE),
                            &json!({"step": completed, "value": value, "checkpoint": path}),
                        )?;
                    }
                    if let Some(reason) = verdict {
                        out.emit(json!({"stop": reason}));
                        stopped_early = Some(reason);
                        break;
                    }
                }
            }
            if wrote_checkpoint && settings.guard.is_some() {
                early_snapshots.insert(completed, early_stop.clone());
            }
            step += 1;
        }
        // With early stopping, the export is the best held-out checkpoint (an
        // early stop's, or the final step's when it scored best), not the last
        // update; without a pinned checkpoint it is the model as it is.
        let best = match (early_stop.is_some(), &args.out) {
            (true, Some(dir)) => read_best(dir)?,
            _ => None,
        };
        if let (Some(run), Some(dir)) = (&expert, &args.export_expert) {
            let (export_model, exported_step) = match &best {
                Some((at, _, path)) => (
                    checkpoint::load(
                        GeometricStudent::<Training>::new(&config, &device)?,
                        path,
                        &device,
                    )?,
                    *at,
                ),
                None => (model.clone(), progress.0),
            };
            let part = modules::export_expert(
                &export_model,
                &run.module,
                dir,
                &run.store.base.base_digest,
                json!({
                    "trainer": "nim_distill_low_memory",
                    "step": exported_step,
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
            let exported = if early_stop.is_some() {
                let mut exported = exported;
                if let Some(map) = exported.as_object_mut() {
                    map.insert("exported_step".into(), json!(exported_step));
                    map.insert(
                        "stop_reason".into(),
                        json!(stopped_early.as_deref().unwrap_or("target-step-reached")),
                    );
                    map.insert(
                        "selected".into(),
                        json!(if best.is_some() {
                            "best-heldout-checkpoint"
                        } else {
                            "last-update"
                        }),
                    );
                    map.insert(
                        "best_checkpoint".into(),
                        json!(best.as_ref().map(|(_, _, p)| p)),
                    );
                    map.insert("last_checkpoint".into(), json!(progress.1));
                }
                exported
            } else {
                exported
            };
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
        Ok(stopped_early.unwrap_or_else(|| "target-step-reached".into()))
    })();
    // Without an export, the done marker says the run stopped and where.
    let outcome = outcome.and_then(|reason| {
        if let (None, Some(marker)) = (&args.export_expert, &args.done_marker) {
            let last_checkpoint = match (&progress.1, &args.resume) {
                (Some(path), _) => Some(path.clone()),
                (None, Some(resumed)) if progress.0 == start => Some(resumed.clone()),
                _ => None,
            };
            // The checkpoint to export: the pinned best held-out one when early
            // stopping scored the run, the last one otherwise.
            let best = match &args.out {
                Some(dir) if early_stop.is_some() => read_best(dir)?,
                _ => None,
            };
            let export_checkpoint = match &best {
                Some((_, _, path)) => Some(path.clone()),
                None => last_checkpoint.clone(),
            };
            modules::write_json(
                marker,
                &json!({
                    "schema": "specialist-done/1",
                    "step": progress.0,
                    "target_step": args.steps,
                    "stop_reason": reason,
                    "last_checkpoint": last_checkpoint,
                    "best_checkpoint": best.as_ref().map(|(_, _, path)| path),
                    "best_step": best.as_ref().map(|(at, _, _)| at),
                    "export_checkpoint": export_checkpoint,
                    "finished_unix_secs": checkpoint::unix_now(),
                }),
            )?;
            out.emit(json!({ "done_marker": marker }));
        }
        Ok(reason)
    });

    // A run the divergence guard stopped is a *recorded* stop, not a failure that
    // left no trace: the done marker names the rule, the rollback ledger and the
    // exit status (86) the job queue sees, so a caller that reads the marker
    // learns the run diverged instead of inferring it from a missing file.
    // `rollbacks`' last entry is the rollback that preceded the stop, which
    // carries the rule and the checkpoint it went back to.
    if let Some(message) = outcome
        .as_ref()
        .err()
        .and_then(|err| err.downcast_ref::<Diverged>())
        .map(|diverged| diverged.0.clone())
    {
        if let (None, Some(marker)) = (&args.export_expert, &args.done_marker) {
            let last_rollback = rollbacks.last().cloned();
            let field = |name: &str| {
                last_rollback
                    .as_ref()
                    .and_then(|record| record.get(name))
                    .cloned()
                    .unwrap_or(Value::Null)
            };
            // The divergence itself, not only its message: a caller reading the
            // marker learns *where* the run was called divergent, which is the
            // step a resubmission starts from.
            let divergence = || {
                let mut value = json!({
                    "rule": field("rule"),
                    "detail": field("detail"),
                });
                let step = last_rollback
                    .as_ref()
                    .and_then(|record| record.get("detected_at_step"))
                    .cloned()
                    .unwrap_or(Value::Null);
                if let (Some(object), Some(step)) = (value.as_object_mut(), Some(step)) {
                    object.insert("step".into(), step);
                }
                value
            };
            // The divergence itself, not only its message: a caller reading the
            // marker learns *where* the run was called divergent, which is the
            // step a resubmission starts from.
            modules::write_json(
                marker,
                &json!({
                    "schema": "specialist-done/1",
                    "step": progress.0,
                    "target_step": args.steps,
                    "stop_reason": "diverged",
                    "message": message,
                    "rule": field("rule"),
                    "divergence": divergence(),
                    "rollbacks": rollbacks,
                    "rollback_checkpoint": field("to_checkpoint"),
                    "rollback_count": rollbacks.len(),
                    "last_checkpoint": progress.1,
                    "exit_status": DIVERGED_EXIT,
                    "finished_unix_secs": checkpoint::unix_now(),
                }),
            )?;
            out.emit(json!({ "done_marker": marker }));
        }
    }

    let early_report = early_stop.as_ref().map(EarlyStop::report);
    match (outcome, life.as_mut()) {
        (Ok(reason), Some(life)) => {
            let summary = life.finish(RunState::Complete, reason, early_report)?;
            out.lines.extend(std::mem::take(&mut life.lines));
            out.emit(json!({ "run": summary }));
        }
        (Ok(_), None) => {}
        (Err(err), Some(life)) => {
            let reason = format!("error: {err:#}");
            // A disk-guard pause is an interruption the queue retries, not a
            // failure: the record says `interrupted`.
            let state = if err.downcast_ref::<DiskLow>().is_some() {
                RunState::Interrupted
            } else {
                RunState::Failed
            };
            if let Err(record_err) = life.finish(state, reason, early_report) {
                return Err(err.context(format!(
                    "the run record could not be updated either: {record_err:#}"
                )));
            }
            out.lines.extend(std::mem::take(&mut life.lines));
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

    /// The trainer's arguments under the legacy profile (the historical
    /// defaults every test below was written against) unless `extra` names a
    /// profile.
    fn args(config: &Path, traces: &Path, extra: &[&str]) -> Result<Args> {
        let mut extra = extra.to_vec();
        if !extra.contains(&"--profile") {
            extra.extend(["--profile", "legacy"]);
        }
        raw_args(config, traces, &extra)
    }

    /// The trainer's arguments exactly as given (a new run gets the newest
    /// profile, a resume its recorded one).
    fn raw_args(config: &Path, traces: &Path, extra: &[&str]) -> Result<Args> {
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
        // The record carries percentiles over every timed update, not a mean
        // over a window: the p95 is what a wall-clock budget is checked against.
        let step_time = record.resources.step_time.as_ref().context("step time")?;
        assert_eq!(step_time.updates, 5);
        assert!(step_time.p50_secs.is_some_and(|secs| secs > 0.0));
        assert!(step_time
            .p95_secs
            .is_some_and(|secs| secs >= step_time.p50_secs.unwrap_or(0.0)));
        assert!(step_time
            .max_secs
            .is_some_and(|secs| secs >= step_time.p95_secs.unwrap_or(0.0)));
        assert!(
            record.resources.step_time_alert.is_none(),
            "no budget, no alert"
        );
        assert!(record.resources.rms_capped_tensors_max.is_some());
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
        // It builds a student, which draws from Burn's process-global RNG:
        // without the lock it races the seeded runs of the other tests.
        let _guard = serial();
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

    /// Per-file digests of a checkpoint's base, keyed by module file path
    /// (`base/layer-000.safetensors`, ...).
    fn base_file_digests(
        config: &StudentConfig,
        checkpoint: &Path,
    ) -> Result<BTreeMap<String, String>> {
        let device = Default::default();
        let model = checkpoint::load(Student::new(config, &device)?, checkpoint, &device)?;
        let split = modules::split_student(&model)?;
        Ok(split
            .base
            .iter()
            .map(|file| {
                let mut sha = Sha256::new();
                for tensor in &file.tensors {
                    sha.update(tensor.name.as_bytes());
                    for value in &tensor.data {
                        sha.update(value.to_le_bytes());
                    }
                }
                let digest: String = sha.finalize().iter().map(|b| format!("{b:02x}")).collect();
                (file.path.clone(), digest)
            })
            .collect())
    }

    /// `--all-groups`: one group, every trunk layer and the shared tensors
    /// move on every update, the recipe says so, a resume is bit-identical,
    /// and resuming without the flag is refused.
    #[test]
    fn test_all_groups_trains_every_parameter_and_resumes_exactly() -> Result<()> {
        let _guard = serial();
        let dir = scratch("all-groups")?;
        let config_path = tiny_config(&dir)?;
        let config: StudentConfig = serde_json::from_slice(&fs::read(&config_path)?)?;
        let traces = traces(&dir, "t.jsonl", 12, false)?;
        let train = |name: &str, extra: &[&str]| -> Result<Vec<Value>> {
            let out = dir.join(name).display().to_string();
            let mut all = vec!["--steps", "3", "--out", &out, "--checkpoint-every", "1"];
            all.extend_from_slice(extra);
            parsed(&run(args(&config_path, &traces, &all)?)?)
        };
        let lines = train("all", &["--all-groups"])?;
        assert_eq!(lines[0]["groups"], 1);
        let first = steps_of(&lines);
        assert_eq!(first.len(), 3);
        assert!(first.iter().all(|line| line["group"] == 0));
        let step = |n: usize| dir.join(format!("all/step-{n:08}/student.mpk"));
        let one = base_file_digests(&config, &step(1))?;
        let two = base_file_digests(&config, &step(2))?;
        assert_eq!(one.len(), config.num_layers + 3, "{one:?}");
        for (path, digest) in &one {
            assert_ne!(Some(digest), two.get(path), "{path} did not move");
        }
        let state = TrainState::for_model(&step(3))?.context("state")?;
        assert_eq!(state.config["all_groups"], true);

        // The rotating trainer moves only one layer group per update.
        train("rotating", &[])?;
        let rotating = |n: usize| dir.join(format!("rotating/step-{n:08}/student.mpk"));
        let (a, b) = (
            base_file_digests(&config, &rotating(1))?,
            base_file_digests(&config, &rotating(2))?,
        );
        let moved = a
            .iter()
            .filter(|(path, d)| b.get(*path) != Some(*d))
            .count();
        assert_eq!(moved, 1, "rotation moved {moved} base files in one update");

        let resumed = steps_of(&train(
            "resumed",
            &["--all-groups", "--resume", &step(1).display().to_string()],
        )?);
        assert_same_updates(&resumed, first.get(1..).context("first run steps")?);
        assert!(
            fs::read(dir.join("resumed/step-00000003/student.mpk"))? == fs::read(step(3))?,
            "the resumed weight file differs from the uninterrupted one"
        );
        let refused = train("plain", &["--resume", &step(1).display().to_string()]);
        assert!(
            refused.is_err(),
            "resuming an all-groups run without the flag"
        );
        assert!(Args::try_parse_from([
            "nim_distill_low_memory",
            "--config",
            "c",
            "--traces",
            "t",
            "--steps",
            "1",
            "--all-groups",
            "--group-offset",
            "1",
        ])
        .is_err());
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    /// `--step-p95-budget`: a run whose p95 step time is over its budget
    /// records the alert and emits it, and keeps going -- a slow step is a
    /// fact to report, not a reason to abandon a long run. Without a budget
    /// the same run records none.
    #[test]
    fn test_a_step_time_over_budget_is_recorded_and_emitted() -> Result<()> {
        let _guard = serial();
        let dir = scratch("step-time")?;
        let config = tiny_config(&dir)?;
        let traces = traces(&dir, "t.jsonl", 12, false)?;
        let run_dir = dir.join("run").display().to_string();
        let extra = [
            "--steps",
            "5",
            "--run-dir",
            &run_dir,
            "--step-p95-budget",
            "1e-9",
        ];
        let lines = parsed(&run(args(&config, &traces, &extra)?)?)?;
        // The record is not called `run`: that name is the function this
        // example calls, and a local of the same name shadows it — which is
        // exactly what broke the gate's `test-examples` step here.
        let budgeted = RunRecord::read(&RunRecord::path(&dir.join("run")))?;
        let alert = budgeted
            .resources
            .step_time_alert
            .as_ref()
            .context("a 1e-9 s budget is always over")?;
        assert!(alert.contains("p95"), "{alert}");
        assert!(
            lines
                .iter()
                .any(|line| line.get("step_time_alert").is_some()),
            "the alert is emitted, not only recorded"
        );
        // The same run without a budget records no alert, and the percentiles
        // are there either way.
        let free = dir.join("free").display().to_string();
        run(args(
            &config,
            &traces,
            &["--steps", "5", "--run-dir", &free],
        )?)?;
        let free_record = RunRecord::read(&RunRecord::path(&dir.join("free")))?;
        assert!(free_record.resources.step_time_alert.is_none());
        assert_eq!(
            free_record
                .resources
                .step_time
                .as_ref()
                .map(|summary| summary.updates),
            Some(5)
        );
        Ok(())
    }

    /// `--done-marker` without an export: written when the run stops, with
    /// the step and the last checkpoint; a resume on the final checkpoint
    /// only rewrites it.
    #[test]
    fn test_done_marker_without_export_records_the_stop() -> Result<()> {
        let _guard = serial();
        let dir = scratch("marker")?;
        let config = tiny_config(&dir)?;
        let traces = traces(&dir, "t.jsonl", 8, false)?;
        let out = dir.join("out").display().to_string();
        let marker = dir.join("DONE.json");
        let marker_text = marker.display().to_string();
        let lines = parsed(&run(args(
            &config,
            &traces,
            &[
                "--steps",
                "2",
                "--out",
                &out,
                "--checkpoint-every",
                "1",
                "--done-marker",
                &marker_text,
            ],
        )?)?)?;
        assert!(lines.iter().any(|line| line.get("done_marker").is_some()));
        let done: Value = serde_json::from_slice(&fs::read(&marker)?)?;
        let last = dir.join("out/step-00000002/student.mpk");
        assert_eq!(done["step"], 2);
        assert_eq!(done["stop_reason"], "target-step-reached");
        assert_eq!(done["last_checkpoint"], json!(last));
        fs::remove_file(&marker)?;
        let again = parsed(&run(args(
            &config,
            &traces,
            &[
                "--steps",
                "2",
                "--done-marker",
                &marker_text,
                "--resume",
                &last.display().to_string(),
            ],
        )?)?)?;
        assert!(steps_of(&again).is_empty());
        let done: Value = serde_json::from_slice(&fs::read(&marker)?)?;
        assert_eq!(done["step"], 2);
        assert_eq!(done["last_checkpoint"], json!(last));
        // Without a marker, a finished checkpoint is still refused.
        assert!(run(args(
            &config,
            &traces,
            &["--steps", "2", "--resume", &last.display().to_string()],
        )?)
        .is_err());
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    /// A base with one generic box, `field:general`, the way the code
    /// pretraining builds it.
    fn generic_base_config(dir: &Path) -> Result<StudentConfig> {
        let path = tiny_config(dir)?;
        let mut config: StudentConfig = serde_json::from_slice(&fs::read(path)?)?;
        config.coding_boxes = Vec::new();
        config.field_boxes = vec!["general".into()];
        config.validate()?;
        Ok(config)
    }

    /// `--init-expert-from field/general`: the grown expert starts as an
    /// exact copy of the generic box (same loss as base + general), trains
    /// away from it on a frozen base, records the source, and resumes
    /// bit-identically; a missing source is refused.
    #[test]
    fn test_upcycled_expert_starts_as_its_source_and_trains() -> Result<()> {
        let _guard = serial();
        let dir = scratch("upcycle")?;
        let base_config = generic_base_config(&dir)?;
        let traces = traces(&dir, "t.jsonl", 12, false)?;
        let store_dir = dir.join("store");
        let device = Default::default();
        Training::seed(&device, 5);
        modules::export_student(
            &Student::new(&base_config, &device)?,
            &store_dir,
            Value::Null,
        )?;
        let store = ModuleStore::open(&store_dir)?;
        let general = ModuleId::parse("field/general")?;
        let ruby = ModuleId::parse("coding/ruby")?;
        let general_digest = store
            .experts
            .get(&general)
            .map(|p| p.module_digest.clone())
            .context("the export holds field/general")?;
        let config = store_dir.join(modules::CONFIG_FILE);

        // Upcycled by hand: the same loss, to the bit, as base + general.
        let request = ComposeRequest {
            modules: Vec::new(),
            grow: Some(ruby.clone()),
            layout: LayoutPolicy::Minimal,
        };
        let expert_run = ExpertRun {
            store: ModuleStore::open(&store_dir)?,
            module: ruby.clone(),
            request: request.clone(),
            init_from: Some(general.clone()),
        };
        let train_config = store.composed_config(&request)?;
        Training::seed(&device, 9);
        let grown = store.load_into(Student::new(&train_config, &device)?, &request)?;
        let upcycled = upcycle(grown, &expert_run, &general, &device)?;
        let (donor, _) = store.compose::<Training>(
            &ComposeRequest {
                modules: vec![general.clone()],
                grow: None,
                layout: LayoutPolicy::Minimal,
            },
            &device,
        )?;
        let loss = |model: &Student| -> Result<f32> {
            let ids: Vec<i64> = (0..24).map(|i| (i * 37 + 11) % 256).collect();
            let input =
                Tensor::<Training, 1, Int>::from_ints(ids.as_slice(), &device).reshape([1, 24]);
            let mask = Tensor::<Training, 1>::from_floats([1.0f32; 24].as_slice(), &device)
                .reshape([1, 24]);
            Ok(model
                .specialist_step_boxes(input, mask, &[None], 0.0)?
                .completion_ce)
        };
        assert_eq!(loss(&upcycled)?.to_bits(), loss(&donor)?.to_bits());

        let store_text = store_dir.display().to_string();
        let train = |name: &str, extra: &[&str]| -> Result<Vec<Value>> {
            let out = dir.join(name).display().to_string();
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
                "--init-expert-from",
                "field/general",
            ];
            all.extend_from_slice(extra);
            parsed(&run(args(&config, &traces, &all)?)?)
        };
        let first = steps_of(&train("first", &[])?);
        assert_eq!(first.len(), 3);
        let state = TrainState::for_model(&dir.join("first/step-00000003/student.mpk"))?
            .context("state")?;
        assert_eq!(
            state.config["expert_training"]["init_from"],
            "field/general"
        );
        assert_eq!(
            state.extras["dataset_events"][0]["init_from"],
            "field/general"
        );
        let digests =
            checkpoint_digests(&train_config, &dir.join("first/step-00000003/student.mpk"))?;
        assert_eq!(
            digests.base, store.base.base_digest,
            "the base stayed frozen"
        );
        assert_ne!(
            digests.experts.get(&ruby),
            Some(&general_digest),
            "ruby moved"
        );

        let parent = dir
            .join("first/step-00000001/student.mpk")
            .display()
            .to_string();
        let resumed = steps_of(&train("resumed", &["--resume", &parent])?);
        assert_same_updates(&resumed, first.get(1..).context("first run steps")?);
        assert_eq!(
            checkpoint_digests(
                &train_config,
                &dir.join("resumed/step-00000003/student.mpk")
            )?,
            digests
        );
        let missing = run(args(
            &config,
            &traces,
            &[
                "--steps",
                "1",
                "--train-expert",
                "coding/ruby",
                "--base-modules",
                &store_text,
                "--init-expert-from",
                "field/absent",
            ],
        )?);
        assert!(missing.is_err());
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    /// `--keep-checkpoints 2`: only the two newest step directories stay,
    /// staging leftovers are untouched, a resume from the newest continues
    /// and prunes again; 0 is refused.
    #[test]
    fn test_keep_checkpoints_prunes_older_steps_and_resume_continues() -> Result<()> {
        let _guard = serial();
        let dir = scratch("keep")?;
        let config = tiny_config(&dir)?;
        let traces = traces(&dir, "t.jsonl", 8, false)?;
        let out = dir.join("out");
        let out_text = out.display().to_string();
        fs::create_dir_all(out.join(".step-00000001-999"))?;
        let steps = |n: &str, extra: &[&str]| -> Result<Vec<Value>> {
            let mut all = vec![
                "--steps",
                n,
                "--out",
                &out_text,
                "--checkpoint-every",
                "1",
                "--keep-checkpoints",
                "2",
            ];
            all.extend_from_slice(extra);
            parsed(&run(args(&config, &traces, &all)?)?)
        };
        let lines = steps("4", &[])?;
        assert!(lines.iter().any(|l| l.get("pruned_checkpoints").is_some()));
        let mut left: Vec<String> = fs::read_dir(&out)?
            .map(|e| e.map(|e| e.file_name().to_string_lossy().to_string()))
            .collect::<std::io::Result<_>>()?;
        left.sort();
        assert_eq!(
            left,
            [".step-00000001-999", "step-00000003", "step-00000004"]
        );
        let latest = out.join("step-00000004/student.mpk").display().to_string();
        assert_eq!(steps_of(&steps("5", &["--resume", &latest])?).len(), 1);
        assert!(out.join("step-00000005").is_dir() && out.join("step-00000004").is_dir());
        assert!(!out.join("step-00000003").exists());
        assert!(run(args(
            &config,
            &traces,
            &[
                "--steps",
                "1",
                "--out",
                &out_text,
                "--keep-checkpoints",
                "0"
            ],
        )?)
        .is_err());
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    /// An early stop exports the best held-out checkpoint: the expert from
    /// it, the base run's done marker names it; pruning keeps it; and
    /// `--heldout-bits-per-byte` is the CE rescaled by tokens / (bytes ln 2).
    #[test]
    fn test_early_stop_exports_the_best_checkpoint() -> Result<()> {
        let _guard = serial();
        let dir = scratch("best")?;
        let base_config = generic_base_config(&dir)?;
        let traces = traces(&dir, "t.jsonl", 12, false)?;
        let store_dir = dir.join("store");
        let device = Default::default();
        Training::seed(&device, 5);
        modules::export_student(
            &Student::new(&base_config, &device)?,
            &store_dir,
            Value::Null,
        )?;
        let config = store_dir.join(modules::CONFIG_FILE);
        // Dev score 16 at the start, then 17 (the best, step 2), 15, 15: stop at 6.
        let metric = dir.join("dev.jsonl");
        fs::write(
            &metric,
            "{\"step\":0,\"value\":16}\n{\"step\":2,\"value\":17}\n{\"step\":4,\"value\":15}\n{\"step\":6,\"value\":15}\n",
        )?;
        let metric_text = metric.display().to_string();
        let store_text = store_dir.display().to_string();
        let out = dir.join("expert");
        let out_text = out.display().to_string();
        let marker = dir.join("expert-DONE.json");
        let marker_text = marker.display().to_string();
        let lines = parsed(&run(args(
            &config,
            &traces,
            &[
                "--steps",
                "10",
                "--out",
                &out_text,
                "--checkpoint-every",
                "2",
                "--keep-checkpoints",
                "1",
                "--early-stop-window",
                "2",
                "--early-stop-metric-file",
                &metric_text,
                "--train-expert",
                "coding/ruby",
                "--base-modules",
                &store_text,
                "--init-expert-from",
                "field/general",
                "--export-expert",
                &store_text,
                "--done-marker",
                &marker_text,
            ],
        )?)?)?;
        assert_eq!(steps_of(&lines).len(), 6);
        assert!(
            out.join("step-00000002").is_dir(),
            "the pinned best was pruned"
        );
        assert!(out.join("step-00000006").is_dir());
        assert!(!out.join("step-00000004").exists());
        let done: Value = serde_json::from_slice(&fs::read(&marker)?)?;
        assert_eq!(done["exported"]["exported_step"], 2);
        assert_eq!(done["exported"]["selected"], "best-heldout-checkpoint");
        let ruby = ModuleId::parse("coding/ruby")?;
        let store = ModuleStore::open(&store_dir)?;
        let train_config = store.composed_config(&ComposeRequest {
            modules: vec![ruby.clone()],
            grow: None,
            layout: LayoutPolicy::Minimal,
        })?;
        let at_best = checkpoint_digests(&train_config, &out.join("step-00000002/student.mpk"))?;
        assert_eq!(
            store.experts.get(&ruby).map(|p| p.module_digest.clone()),
            at_best.experts.get(&ruby).cloned()
        );

        // The base run: the done marker names the best checkpoint to export.
        let tiny = tiny_config(&dir)?;
        let base_out = dir.join("base");
        let base_out_text = base_out.display().to_string();
        let base_marker = dir.join("base-DONE.json");
        let base_marker_text = base_marker.display().to_string();
        run(args(
            &tiny,
            &traces,
            &[
                "--steps",
                "10",
                "--all-groups",
                "--out",
                &base_out_text,
                "--checkpoint-every",
                "2",
                "--early-stop-window",
                "2",
                "--early-stop-metric-file",
                &metric_text,
                "--done-marker",
                &base_marker_text,
            ],
        )?)?;
        let done: Value = serde_json::from_slice(&fs::read(&base_marker)?)?;
        assert_eq!(done["best_step"], 2);
        assert_eq!(
            done["export_checkpoint"],
            json!(base_out.join("step-00000002/student.mpk"))
        );
        assert_eq!(
            done["last_checkpoint"],
            json!(base_out.join("step-00000006/student.mpk"))
        );

        // Bits per byte: each held-out row supervises one letter and EOS.
        let heldout = dir.join("t.jsonl").display().to_string();
        let baseline = |extra: &[&str]| -> Result<f64> {
            let mut all = vec![
                "--steps",
                "1",
                "--early-stop-window",
                "1",
                "--heldout-traces",
                &heldout,
                "--heldout-rows",
                "4",
            ];
            all.extend_from_slice(extra);
            let lines = parsed(&run(args(&tiny, &traces, &all)?)?)?;
            lines
                .iter()
                .find_map(|l| l["early_stop"]["baseline"].as_f64())
                .context("baseline line")
        };
        let ce = baseline(&[])?;
        let bpb = baseline(&["--heldout-bits-per-byte"])?;
        assert!(
            (bpb - ce * 2.0 / std::f64::consts::LN_2).abs() < 1e-9,
            "{bpb} vs {ce}"
        );
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    /// The epoch sampler draws every row exactly once per epoch, in a seeded
    /// order that differs between epochs and does not depend on the cache.
    #[test]
    fn test_epoch_sampler_visits_every_row_once_per_epoch() -> Result<()> {
        let rows = 7;
        let mut cache = None;
        let draws: Vec<usize> = (0..3 * rows)
            .map(|step| epoch_row(9, step, rows, &mut cache))
            .collect::<Result<_>>()?;
        for epoch in draws.chunks(rows) {
            let mut seen = epoch.to_vec();
            seen.sort_unstable();
            assert_eq!(seen, (0..rows).collect::<Vec<_>>(), "{draws:?}");
        }
        assert_ne!(
            draws[..rows],
            draws[rows..2 * rows],
            "epochs share an order"
        );
        for (step, row) in draws.iter().enumerate() {
            assert_eq!(epoch_row(9, step, rows, &mut None)?, *row, "step {step}");
        }
        assert_ne!(
            epoch_row(10, 0, 1000, &mut None)?,
            epoch_row(9, 0, 1000, &mut None)?
        );
        Ok(())
    }

    /// WSD: the constant lr until the final fraction, then linear down to the
    /// floor, which the last step reaches; bad fractions are refused.
    #[test]
    fn test_wsd_schedule_values() -> Result<()> {
        let wsd = wsd_schedule(0.01, 100, 0.2, 0.1)?;
        assert_eq!(
            (wsd.decay_start, wsd.decay_steps, wsd.warmup_steps),
            (80, 20, 0)
        );
        for step in 0..80 {
            assert_eq!(wsd.at(step).to_bits(), 0.01f64.to_bits(), "step {step}");
        }
        assert!((wsd.at(80) - (0.01 - 0.009 / 20.0)).abs() < 1e-15);
        assert!((wsd.at(89) - (0.01 - 0.009 * 10.0 / 20.0)).abs() < 1e-15);
        assert!((wsd.at(99) - 0.001).abs() < 1e-15);
        for pair in (80..100).collect::<Vec<_>>().windows(2) {
            assert!(wsd.at(pair[1]) < wsd.at(pair[0]));
        }
        assert!(wsd_schedule(0.01, 100, 0.0, 0.1).is_err());
        assert!(wsd_schedule(0.01, 100, 0.2, 1.5).is_err());
        Ok(())
    }

    /// `--sampler epoch-permutation --lr-schedule wsd`: recorded in the recipe,
    /// every row once per epoch in the exposure ledger, the lr decays on the
    /// step lines, two runs are bit-identical and a resume from mid-run
    /// continues exactly; resuming without the flags is refused.
    #[test]
    fn test_epoch_sampler_and_wsd_resume_exactly() -> Result<()> {
        let _guard = serial();
        let dir = scratch("sampler")?;
        let config = tiny_config(&dir)?;
        let traces = traces(&dir, "t.jsonl", 4, false)?;
        let flags = [
            "--sampler",
            "epoch-permutation",
            "--lr-schedule",
            "wsd",
            "--wsd-decay-fraction",
            "0.5",
        ];
        let train = |name: &str, extra: &[&str]| -> Result<Vec<Value>> {
            let out = dir.join(name).display().to_string();
            let run_dir = dir.join(format!("{name}-run")).display().to_string();
            let mut all = vec![
                "--steps",
                "8",
                "--out",
                &out,
                "--checkpoint-every",
                "3",
                "--run-dir",
                &run_dir,
            ];
            all.extend_from_slice(extra);
            Ok(steps_of(&parsed(&run(args(&config, &traces, &all)?)?)?))
        };
        let first = train("first", &flags)?;
        assert_eq!(first.len(), 8);
        let lrs: Vec<f64> = first.iter().filter_map(|l| l["lr"].as_f64()).collect();
        assert_eq!(lrs.len(), 8);
        assert!(lrs[..4].iter().all(|&lr| lr == 0.01));
        assert!(lrs[4..].windows(2).all(|w| w[1] < w[0]), "{lrs:?}");
        let ledger = fs::read_to_string(dir.join("first-run").join("exposure.jsonl"))?;
        let rows: Vec<u64> = ledger
            .lines()
            .map(|line| {
                serde_json::from_str::<Value>(line).map(|v| v["row"].as_u64().unwrap_or(99))
            })
            .collect::<std::result::Result<_, _>>()?;
        for epoch in rows.chunks(4) {
            let mut seen = epoch.to_vec();
            seen.sort_unstable();
            assert_eq!(seen, [0, 1, 2, 3], "{rows:?}");
        }
        assert!(ledger.contains(EPOCH_SAMPLER_VERSION));
        let state = TrainState::for_model(&dir.join("first/step-00000008/student.mpk"))?
            .context("state")?;
        assert_eq!(state.config["sampler"], EPOCH_SAMPLER_VERSION);
        assert_eq!(state.config["lr_schedule"]["kind"], "wsd");
        assert_eq!(state.extras["sampler"]["version"], EPOCH_SAMPLER_VERSION);

        let second = train("second", &flags)?;
        assert_same_updates(&first, &second);
        let parent = dir
            .join("first/step-00000003/student.mpk")
            .display()
            .to_string();
        let mut resume_flags = flags.to_vec();
        resume_flags.extend(["--resume", parent.as_str()]);
        let resumed = train("resumed", &resume_flags)?;
        assert_same_updates(&resumed, first.get(3..).context("first run steps")?);
        let last = "step-00000008/student.mpk";
        assert!(
            fs::read(dir.join("resumed").join(last))? == fs::read(dir.join("first").join(last))?,
            "the resumed weight file differs from the uninterrupted one"
        );
        assert!(train("plain", &["--resume", parent.as_str()]).is_err());
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    /// With held-out early stopping the final step is scored too and the done
    /// marker exports the best scored checkpoint even without an early stop.
    #[test]
    fn test_target_step_exports_the_best_scored_checkpoint() -> Result<()> {
        let _guard = serial();
        let dir = scratch("final-best")?;
        let config = tiny_config(&dir)?;
        let traces = traces(&dir, "t.jsonl", 8, false)?;
        let out = dir.join("out");
        let out_text = out.display().to_string();
        let marker = dir.join("DONE.json");
        let marker_text = marker.display().to_string();
        let heldout = traces.display().to_string();
        let lines = parsed(&run(args(
            &config,
            &traces,
            &[
                "--steps",
                "3",
                "--out",
                &out_text,
                "--checkpoint-every",
                "1",
                "--early-stop-window",
                "2",
                "--heldout-traces",
                &heldout,
                "--heldout-rows",
                "4",
                "--heldout-bits-per-byte",
                "--scan-prompt-secrets",
                "--gate-version",
                "v2",
                "--done-marker",
                &marker_text,
            ],
        )?)?)?;
        let scored: Vec<u64> = lines
            .iter()
            .filter_map(|l| {
                l["early_stop"]["value"]
                    .as_f64()
                    .and(l["early_stop"]["step"].as_u64())
            })
            .collect();
        assert_eq!(scored, [2, 3]);
        let done: Value = serde_json::from_slice(&fs::read(&marker)?)?;
        assert_eq!(done["stop_reason"], "target-step-reached");
        // The best scored point is pinned when it has a checkpoint (a window
        // or the final step); the untrained start has none to export.
        match read_best(&out)? {
            Some((step, _, checkpoint)) => {
                assert!(step == 2 || step == 3, "{step}");
                assert_eq!(done["export_checkpoint"], json!(checkpoint));
                assert_eq!(done["best_step"], step);
            }
            None => assert_eq!(done["export_checkpoint"], done["last_checkpoint"]),
        }
        let state =
            TrainState::for_model(&out.join("step-00000003/student.mpk"))?.context("state")?;
        assert_eq!(state.config["heldout_metric"]["metric"], "bits-per-byte");
        assert_eq!(state.config["prompt_scan"], "secrets");
        assert_eq!(state.config["gate"]["version"], "v2");
        assert_eq!(state.config["gate"]["routing"], "label");
        // An unknown gate version is refused, never silently read as another.
        assert!(run(args(
            &config,
            &traces,
            &["--steps", "1", "--gate-version", "v9"]
        )?)
        .is_err());
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    /// `--profile q1` (the default of a new run) fills every control the
    /// command line leaves unset from `defaults(q1).low_memory_trainer` and
    /// saves the profile in the recipe; explicit flags win; a resume keeps the
    /// recorded profile and refuses another; a legacy record resumes as legacy.
    #[test]
    fn test_profiles_fill_unset_controls_and_resumes_keep_the_recorded_one() -> Result<()> {
        let _guard = serial();
        let dir = scratch("profiles")?;
        let config = tiny_config(&dir)?;
        let traces = traces(&dir, "t.jsonl", 12, false)?;
        let heldout = traces.display().to_string();
        let path = |name: &str| dir.join(name).display().to_string();
        // Five groups (four layers and the shared one) at one update each:
        // five steps are one full rotation, which q1 requires of a new run.
        let q1_flags = |out: &str| -> Vec<String> {
            [
                "--steps",
                "5",
                "--out",
                out,
                "--checkpoint-every",
                "1",
                "--heldout-traces",
                &heldout,
                "--early-stop-window",
                "5",
            ]
            .iter()
            .map(|s| s.to_string())
            .collect()
        };
        let run_with = |extra: &[String]| -> Result<Vec<Value>> {
            let extra: Vec<&str> = extra.iter().map(String::as_str).collect();
            parsed(&run(raw_args(&config, &traces, &extra)?)?)
        };
        let q1_out = path("q1");
        let lines = run_with(&q1_flags(&q1_out))?;
        let profile = &lines[0]["quality_profile"];
        assert_eq!(profile["profile"], "q1", "{profile}");
        assert_eq!(profile["sampler"], "epoch-permutation");
        assert_eq!(profile["lr_schedule"], "wsd");
        assert_eq!(profile["heldout_rows"], 512);
        assert_eq!(profile["keep_checkpoints"], 12);
        assert_eq!(profile["require_full_cycles"], true);
        assert!(lines.iter().any(|l| l.get("trace_preflight").is_some()));
        assert_eq!(lines[1]["traces_verification"][0]["verified"], false);
        let step =
            |out: &str, n: usize| PathBuf::from(out).join(format!("step-{n:08}/student.mpk"));
        let state = TrainState::for_model(&step(&q1_out, 5))?.context("state")?;
        assert_eq!(state.config["quality_profile"], "q1");
        assert_eq!(state.config["sampler"], EPOCH_SAMPLER_VERSION);
        assert_eq!(state.config["lr_schedule"]["kind"], "wsd");
        assert_eq!(state.config["heldout_metric"]["rows"], 512);
        assert_eq!(state.extras["host"]["backend"], BACKEND);
        let record = RunRecord::read(&RunRecord::path(&PathBuf::from(&q1_out).join("run")))?;
        assert_eq!(record.resources.host, Some(HostRecord::current()));
        assert_eq!(record.manifest["quality_profile"]["profile"], "q1");

        // Explicit flags win over the profile.
        let explicit_out = path("explicit");
        let mut explicit = q1_flags(&explicit_out);
        explicit.extend(
            [
                "--sampler",
                "with-replacement",
                "--lr-schedule",
                "constant",
                "--heldout-bits-per-byte",
                "false",
                "--keep-checkpoints",
                "1",
                "--require-full-cycles",
                "false",
                "--lr",
                "0.02",
            ]
            .map(String::from),
        );
        explicit[1] = "3".into();
        run_with(&explicit)?;
        let state = TrainState::for_model(&step(&explicit_out, 3))?.context("state")?;
        assert_eq!(state.config["quality_profile"], "q1");
        assert_eq!(state.config["lr"], 0.02);
        for key in ["sampler", "lr_schedule", "heldout_metric"] {
            assert!(state.config.get(key).is_none(), "{key}: {}", state.config);
        }
        assert!(
            !step(&explicit_out, 2).exists(),
            "--keep-checkpoints 1 pruned"
        );

        // A resume keeps q1 without naming it and continues bit for bit.
        let resumed_out = path("q1-resumed");
        let mut resume = q1_flags(&resumed_out);
        resume.extend([
            "--resume".to_string(),
            step(&q1_out, 3).display().to_string(),
        ]);
        let resumed = run_with(&resume)?;
        assert_eq!(resumed[0]["quality_profile"]["profile"], "q1");
        assert_same_updates(&steps_of(&resumed), &steps_of(&lines)[3..]);
        let mut refused = resume.clone();
        refused.extend(["--profile".to_string(), "legacy".to_string()]);
        refused[3] = path("q1-refused");
        let err = run_with(&refused)
            .err()
            .context("a different profile on resume")?;
        assert!(
            format!("{err:#}").contains("recorded under --profile q1"),
            "{err:#}"
        );

        // A legacy record (no quality_profile) resumes as legacy without --profile.
        let legacy_out = path("legacy");
        run(args(
            &config,
            &traces,
            &[
                "--steps",
                "2",
                "--out",
                &legacy_out,
                "--checkpoint-every",
                "1",
            ],
        )?)?;
        let continued = parsed(&run(raw_args(
            &config,
            &traces,
            &[
                "--steps",
                "3",
                "--out",
                &path("legacy-resumed"),
                "--resume",
                &step(&legacy_out, 2).display().to_string(),
            ],
        )?)?)?;
        assert!(
            continued[0].get("quality_profile").is_none(),
            "{:?}",
            continued[0]
        );
        let state = TrainState::for_model(&step(&path("legacy-resumed"), 3))?.context("state")?;
        assert!(state.config.get("quality_profile").is_none());
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    /// A resume on another CPU class is refused unless --allow-host-change,
    /// which is then recorded; a thread-count change is recorded only; a
    /// checkpoint from before host records resumes as before.
    #[test]
    fn test_a_resume_on_another_cpu_class_needs_the_override() -> Result<()> {
        let _guard = serial();
        let dir = scratch("host")?;
        let config = tiny_config(&dir)?;
        let traces = traces(&dir, "t.jsonl", 8, false)?;
        let out = dir.join("out").display().to_string();
        run(args(
            &config,
            &traces,
            &["--steps", "2", "--out", &out, "--checkpoint-every", "1"],
        )?)?;
        let first = PathBuf::from(&out).join("step-00000001/student.mpk");
        let original = TrainState::for_model(&first)?.context("state")?;
        let here = HostRecord::current();
        assert_eq!(
            serde_json::from_value::<HostRecord>(original.extras["host"].clone())?,
            here
        );
        let edit = |host: Option<Value>| -> Result<()> {
            let mut state = original.clone();
            match (host, state.extras.as_object_mut()) {
                (Some(host), Some(extras)) => {
                    extras.insert("host".into(), host);
                }
                (None, Some(extras)) => {
                    extras.remove("host");
                }
                _ => anyhow::bail!("extras is not an object"),
            }
            state.write(&TrainState::dir_for(&first))?;
            Ok(())
        };
        let resume = |name: &str, extra: &[&str]| -> Result<Vec<Value>> {
            let target = dir.join(name).display().to_string();
            let first = first.display().to_string();
            let mut all = vec![
                "--steps",
                "2",
                "--out",
                &target,
                "--checkpoint-every",
                "1",
                "--resume",
                &first,
            ];
            all.extend_from_slice(extra);
            parsed(&run(args(&config, &traces, &all)?)?)
        };
        let mut other = original.extras["host"].clone();
        other["cpu_model"] = json!("Some Other CPU @ 1.0GHz");
        edit(Some(other))?;
        let err = resume("refused", &[]).err().context("another CPU class")?;
        assert!(
            format!("{err:#}").contains("--allow-host-change"),
            "{err:#}"
        );
        let lines = resume("allowed", &["--allow-host-change"])?;
        let change = lines
            .iter()
            .find_map(|line| line.get("host_change"))
            .context("the change is reported")?;
        assert_eq!(change["differences"], json!(["cpu_model"]));
        assert_eq!(change["allowed_by"], "--allow-host-change");
        let next = TrainState::for_model(&dir.join("allowed/step-00000002/student.mpk"))?
            .context("state")?;
        assert_eq!(next.extras["host_changes"][0]["at_step"], 1);

        let mut threads = original.extras["host"].clone();
        threads["compute_threads"] = json!(here.compute_threads + 1);
        edit(Some(threads))?;
        let lines = resume("threads", &[])?;
        let change = lines
            .iter()
            .find_map(|line| line.get("host_change"))
            .context("a thread change is reported")?;
        assert_eq!(change["differences"], json!(["compute_threads"]));
        assert!(change["allowed_by"].is_null());

        edit(None)?;
        let lines = resume("pre-host", &[])?;
        assert!(lines.iter().all(|line| line.get("host_change").is_none()));
        assert!(
            Args::try_parse_from([
                "nim_distill_low_memory",
                "--config",
                "c",
                "--traces",
                "t",
                "--steps",
                "1",
                "--allow-host-change",
            ])
            .is_err(),
            "--allow-host-change needs --resume"
        );
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    /// q1 checks --traces against the sha256 its pack manifest records;
    /// --unverified-traces trains anyway and says so in the run record.
    #[test]
    fn test_q1_verifies_traces_against_their_manifest() -> Result<()> {
        let _guard = serial();
        let dir = scratch("verify")?;
        let config = tiny_config(&dir)?;
        let traces = traces(&dir, "train.jsonl", 8, false)?;
        let manifest = dir.join("manifest.json");
        let run_q1 = |name: &str, extra: &[&str]| -> Result<Vec<Value>> {
            let out = dir.join(name).display().to_string();
            let mut all = vec!["--steps", "1", "--all-groups", "--out", &out];
            all.extend_from_slice(extra);
            parsed(&run(raw_args(&config, &traces, &all)?)?)
        };
        fs::write(
            &manifest,
            json!({"files": {"train.jsonl": {"sha256": "0".repeat(64)}}}).to_string(),
        )?;
        let err = run_q1("wrong", &[]).err().context("a changed pack")?;
        assert!(
            format!("{err:#}").contains("--unverified-traces"),
            "{err:#}"
        );
        run_q1("waived", &["--unverified-traces"])?;
        let record = RunRecord::read(&RunRecord::path(&dir.join("waived/run")))?;
        assert_eq!(
            record.manifest["intervention"]["traces_verification"]["unverified_traces"],
            true
        );
        fs::write(
            &manifest,
            json!({"files": {"train.jsonl": {"sha256": file_sha256(&traces)?}}}).to_string(),
        )?;
        let lines = run_q1("right", &[])?;
        assert_eq!(lines[1]["traces_verification"][0]["verified"], true);
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    /// The guard's rules on synthetic series: a calm run and an isolated
    /// spike stay quiet, a sustained gradient-norm rise and a sustained CE
    /// rise fire, and a checkpoint taken mid-rise is not a rollback target.
    #[test]
    fn test_guard_rules_fire_on_sustained_rises_only() -> Result<()> {
        let rules = GuardRules::of(&defaults::DivergenceGuardDefaults::Q1);
        let feed = |series: &dyn Fn(usize) -> (f64, f64), steps: usize| {
            let mut state = GuardState::default();
            for step in 1..=steps {
                let (ce, norm) = series(step);
                if let Some(divergence) = state.observe(&rules, step, ce, norm) {
                    return (Some((divergence.step, divergence.rule)), state);
                }
            }
            (None, state)
        };
        // Calm, with the noise of one-row updates (norm 2-6, CE 2.5-3.5).
        let calm = |step: usize| {
            let wobble = ((step * 7919) % 13) as f64 / 12.0;
            (2.5 + wobble, 2.0 + 4.0 * wobble)
        };
        let (fired, state) = feed(&calm, 3000);
        assert!(fired.is_none(), "{fired:?}");
        assert!(state.healthy(&rules));
        // One 10,000x spike (and a few 100x ones) is not a divergence.
        let spiky = |step: usize| match step {
            1200 => (3.0, 30_000.0),
            1500 | 1700 | 1900 => (3.0, 300.0),
            _ => calm(step),
        };
        assert!(feed(&spiky, 3000).0.is_none());
        // The 2026-11-29 base run: the norm rose from ~3 to ~100 by step
        // 1,200 and to thousands after; the rule fires on the way up.
        let base_run = |step: usize| {
            let (ce, norm) = calm(step);
            let rise = if step > 1150 {
                1.06f64.powi((step - 1150) as i32).min(1e5)
            } else {
                1.0
            };
            (ce, norm * rise)
        };
        let (fired, _) = feed(&base_run, 3000);
        let (at, rule) = fired.context("the gradient-norm rise was missed")?;
        assert_eq!(rule, "gradient-norm");
        assert!((1150..1300).contains(&at), "fired at {at}");
        let base_run_fired_at = at;
        // A CE that climbs 0.8 nats and stays there fires after the patience.
        let ce_rise = |step: usize| {
            let (ce, norm) = calm(step);
            (ce + if step > 1000 { 0.8 } else { 0.0 }, norm)
        };
        let (fired, _) = feed(&ce_rise, 3000);
        let (at, rule) = fired.context("the CE rise was missed")?;
        assert_eq!(rule, "train-ce");
        assert!((1200..1600).contains(&at), "fired at {at}");
        // Before the rise the state is a rollback target; just before the
        // rule fires it is not.
        let mut state = GuardState::default();
        for step in 1..base_run_fired_at {
            let (ce, norm) = base_run(step);
            assert!(state.observe(&rules, step, ce, norm).is_none());
            if step == 1100 {
                assert!(state.healthy(&rules), "{state:?}");
            }
        }
        assert!(!state.healthy(&rules), "{state:?}");
        Ok(())
    }

    /// A planted gradient spike (`--divergence-drill`, the loss scaled by
    /// 1e6 from a step on) trips the gradient-norm rule. The guard rolls back
    /// to the newest healthy checkpoint, moves the diverged ones aside,
    /// halves the rate and continues; the whole run, rollback included, is
    /// bit-reproducible, and a resume after the rollback continues it
    /// exactly.
    #[test]
    fn test_guard_rolls_back_a_planted_spike_and_resumes_exactly() -> Result<()> {
        let _guard = serial();
        let dir = scratch("guard-rollback")?;
        let config = tiny_config(&dir)?;
        let traces = traces(&dir, "t.jsonl", 12, false)?;
        let train = |name: &str, steps: &str, extra: &[&str]| -> Result<Vec<Value>> {
            let out = dir.join(name).display().to_string();
            let run_dir = dir.join(format!("{name}-run")).display().to_string();
            let mut all = vec![
                "--steps",
                steps,
                "--all-groups",
                "--out",
                &out,
                "--checkpoint-every",
                "4",
                "--run-dir",
                &run_dir,
                "--divergence-guard",
                "--guard-warmup",
                "4",
                "--divergence-drill",
                "14",
            ];
            all.extend_from_slice(extra);
            parsed(&run(args(&config, &traces, &all)?)?)
        };
        let lines = train("a", "40", &[])?;
        let rollbacks: Vec<&Value> = lines.iter().filter_map(|l| l.get("rollback")).collect();
        assert_eq!(rollbacks.len(), 1, "{lines:?}");
        let rollback = rollbacks[0];
        let detected = rollback["detected_at_step"].as_u64().context("detected")?;
        let to = rollback["to_step"].as_u64().context("to_step")?;
        assert_eq!(rollback["rule"], "gradient-norm");
        assert!(detected > 14 && to < detected && to % 4 == 0, "{rollback}");
        assert!(
            to >= 12,
            "rolled back further than the last calm checkpoint: {rollback}"
        );
        assert_eq!(rollback["lr_scale"], 0.5);
        // The checkpoints of the diverged stretch were moved, not deleted.
        let moved = rollback["moved_checkpoints"].as_array().context("moved")?;
        assert!(!moved.is_empty());
        for path in moved {
            assert!(PathBuf::from(path.as_str().context("path")?)
                .join("student.mpk")
                .is_file());
        }
        let step_path = |name: &str, n: u64| dir.join(format!("{name}/step-{n:08}/student.mpk"));
        assert!(step_path("a", 40).is_file());
        let steps = steps_of(&lines);
        let last = steps.last().context("steps")?;
        assert_eq!(last["step"], 40);
        let base_lr = steps[0]["lr"].as_f64().context("lr")?;
        assert_eq!(last["lr"].as_f64(), Some(base_lr * 0.5));
        let state = TrainState::for_model(&step_path("a", 40))?.context("state")?;
        assert_eq!(
            state.extras["divergence_guard"]["rollbacks"][0]["to_step"],
            to
        );
        assert_eq!(state.extras["divergence_guard"]["lr_scale"], 0.5);
        assert!(state.config.get("divergence_guard").is_some());
        let record = RunRecord::read(&RunRecord::path(&dir.join("a-run")))?;
        let guard = record.divergence_guard.context("run record guard")?;
        assert_eq!(guard["rollbacks"].as_array().map(Vec::len), Some(1));
        assert_eq!(record.state, RunState::Complete);

        // The same command computes the same bits, rollback included.
        let again = train("b", "40", &[])?;
        assert_same_updates(&steps_of(&again), &steps);
        assert_eq!(
            weights_digest(&config, &step_path("a", 40))?,
            weights_digest(&config, &step_path("b", 40))?
        );

        // Stopped after the rollback and resumed, the run continues exactly.
        train("c", "32", &[])?;
        let resumed = train(
            "c",
            "40",
            &["--resume", &step_path("c", 32).display().to_string()],
        )?;
        assert!(resumed.iter().all(|l| l.get("rollback").is_none()));
        let tail = steps.get(steps.len() - 8..).context("tail")?;
        assert_same_updates(&steps_of(&resumed), tail);
        // Run c is a fresh run with its own parameter ids: compare values.
        assert_eq!(
            weights_digest(&config, &step_path("c", 40))?,
            weights_digest(&config, &step_path("a", 40))?
        );
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    /// A drill that fires on every pass spends the rollbacks and stops the
    /// run as `diverged`: the error is [`Diverged`], `diverged.json` says
    /// why, the run record is failed, and a resume is refused.
    #[test]
    fn test_guard_stops_as_diverged_after_its_rollbacks() -> Result<()> {
        let _guard = serial();
        let dir = scratch("guard-diverged")?;
        let config = tiny_config(&dir)?;
        let traces = traces(&dir, "t.jsonl", 12, false)?;
        let out = dir.join("out").display().to_string();
        let run_dir = dir.join("run").display().to_string();
        let done_marker = dir.join("done.json").display().to_string();
        let flags = |extra: &[&str]| -> Result<Args> {
            let mut all = vec![
                "--steps",
                "60",
                "--all-groups",
                "--out",
                &out,
                "--checkpoint-every",
                "4",
                "--run-dir",
                &run_dir,
                "--divergence-guard",
                "--guard-warmup",
                "4",
                "--divergence-drill",
                "14:9",
                "--done-marker",
                &done_marker,
            ];
            all.extend_from_slice(extra);
            args(&config, &traces, &all)
        };
        let err = run(flags(&[])?).err().context("the run should stop")?;
        assert!(err.downcast_ref::<Diverged>().is_some(), "{err:#}");
        assert!(
            format!("{err:#}").contains("after 2 rollback(s)"),
            "{err:#}"
        );
        // The done marker names the stop: a caller reading the marker learns
        // the run diverged, from which rule, and where it rolled back to,
        // instead of finding no marker and re-submitting the run.
        let done: Value = serde_json::from_slice(&fs::read(dir.join("done.json"))?)?;
        assert_eq!(done["stop_reason"], "diverged");
        assert_eq!(done["rule"], "gradient-norm");
        assert_eq!(done["rollback_count"], 2);
        assert!(done["rollbacks"].as_array().map(Vec::len) == Some(2));
        assert!(done["divergence"]["step"].as_u64().is_some());
        assert!(done["exit_status"] == json!(u8::from(DIVERGED_EXIT)));
        let marker: Value =
            serde_json::from_slice(&fs::read(dir.join("out").join(DIVERGED_FILE))?)?;
        assert_eq!(marker["rollbacks"].as_array().map(Vec::len), Some(2));
        let record = RunRecord::read(&RunRecord::path(&dir.join("run")))?;
        assert_eq!(record.state, RunState::Failed);
        assert!(
            record.stop_reason.contains("diverged"),
            "{}",
            record.stop_reason
        );
        let latest = published_checkpoints(&dir.join("out"))?
            .last()
            .map(|(_, path)| path.join("student.mpk"))
            .context("a checkpoint")?;
        let refused = run(flags(&["--resume", &latest.display().to_string()])?)
            .err()
            .context("a resume of a diverged run")?;
        assert!(refused.downcast_ref::<Diverged>().is_some(), "{refused:#}");
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    /// Compatibility: a checkpoint whose recipe has no guard (every
    /// checkpoint before it, and q1 runs of bin-v3) resumes without one under
    /// today's q1 defaults, at its recorded rate, bit for bit.
    #[test]
    fn test_a_recipe_without_the_guard_resumes_unchanged() -> Result<()> {
        let _guard = serial();
        let dir = scratch("guard-compat")?;
        let config = tiny_config(&dir)?;
        let traces = traces(&dir, "t.jsonl", 12, false)?;
        let out = |name: &str| dir.join(name).display().to_string();
        let common = |name: &str| -> Vec<String> {
            [
                "--steps",
                "6",
                "--all-groups",
                "--out",
                &out(name),
                "--checkpoint-every",
                "2",
            ]
            .map(String::from)
            .to_vec()
        };
        let run_with = |extra: Vec<String>| -> Result<Vec<Value>> {
            let extra: Vec<&str> = extra.iter().map(String::as_str).collect();
            parsed(&run(raw_args(&config, &traces, &extra)?)?)
        };
        // What a q1 run of the previous build recorded: no guard, lr 0.01.
        let mut old = common("old");
        old.extend(["--divergence-guard", "false", "--lr", "0.01"].map(String::from));
        let uninterrupted = run_with(old)?;
        let step = |name: &str, n: usize| dir.join(format!("{name}/step-{n:08}/student.mpk"));
        let state = TrainState::for_model(&step("old", 2))?.context("state")?;
        assert!(state.config.get("divergence_guard").is_none());
        assert!(state.extras.get("divergence_guard").is_none());
        // Its resume command names neither.
        let mut resume = common("resumed");
        resume.extend(["--resume".to_string(), step("old", 2).display().to_string()]);
        let resumed = run_with(resume)?;
        assert!(resumed[0]["quality_profile"]
            .get("divergence_guard")
            .is_none());
        assert_same_updates(
            &steps_of(&resumed),
            steps_of(&uninterrupted).get(2..).context("tail")?,
        );
        assert!(
            fs::read(step("resumed", 6))? == fs::read(step("old", 6))?,
            "the resumed weight file differs from the uninterrupted one"
        );
        let state = TrainState::for_model(&step("resumed", 6))?.context("state")?;
        assert!(state.config.get("divergence_guard").is_none());
        assert_eq!(state.config["lr"], 0.01);
        // A new q1 run gets the guard and the q1 rate.
        let fresh = run_with(common("fresh"))?;
        let resolved = &fresh[0]["quality_profile"];
        assert!(resolved.get("divergence_guard").is_some(), "{resolved}");
        assert_eq!(resolved["lr"], defaults::Q1_FROM_SCRATCH_LR);
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    /// Every float parameter whose path names a router, by path, with its
    /// values (for the freeze test).
    fn router_values(
        config: &StudentConfig,
        checkpoint: &Path,
    ) -> Result<BTreeMap<String, Vec<f32>>> {
        struct Collect {
            path: Vec<String>,
            out: BTreeMap<String, Vec<f32>>,
            unreadable: usize,
        }
        impl ModuleVisitor<Training> for Collect {
            fn enter_module(&mut self, name: &str, _container_type: &str) {
                self.path.push(name.to_owned());
            }
            fn exit_module(&mut self, _name: &str, _container_type: &str) {
                self.path.truncate(self.path.len().saturating_sub(1));
            }
            fn visit_float<const D: usize>(&mut self, parameter: &Param<Tensor<Training, D>>) {
                if self.path.iter().any(|part| part.contains("router")) {
                    match parameter.val().inner().into_data().to_vec::<f32>() {
                        Ok(values) => {
                            self.out.insert(self.path.join("."), values);
                        }
                        Err(_) => self.unreadable += 1,
                    }
                }
            }
        }
        let device = Default::default();
        let model = checkpoint::load(Student::new(config, &device)?, checkpoint, &device)?;
        let mut collect = Collect {
            path: Vec::new(),
            out: BTreeMap::new(),
            unreadable: 0,
        };
        model.visit(&mut collect);
        ensure!(collect.unreadable == 0, "unreadable router tensors");
        Ok(collect.out)
    }

    /// `--freeze-degenerate-routers` on a one-box base (`field/general`
    /// only): the box routers (one output column) are named in the recipe and
    /// never move, the two-expert routers and everything else train, and a
    /// resume continues bit for bit. An expert run, whose minimal layout also
    /// has one box, freezes its box-router column and trains.
    #[test]
    fn test_freezing_single_option_routers_keeps_them_fixed() -> Result<()> {
        let _guard = serial();
        let dir = scratch("freeze-routers")?;
        let config = generic_base_config(&dir)?;
        let config_path = dir.join("generic.json");
        fs::write(&config_path, serde_json::to_vec(&config)?)?;
        let traces = traces(&dir, "t.jsonl", 12, false)?;
        let train = |name: &str, extra: &[&str]| -> Result<Vec<Value>> {
            let out = dir.join(name).display().to_string();
            let mut all = vec![
                "--steps",
                "4",
                "--all-groups",
                "--out",
                &out,
                "--checkpoint-every",
                "1",
            ];
            all.extend_from_slice(extra);
            parsed(&run(args(&config_path, &traces, &all)?)?)
        };
        let lines = train("frozen", &["--freeze-degenerate-routers"])?;
        let frozen = lines
            .iter()
            .find_map(|l| l.get("frozen_degenerate_routers"))
            .context("the frozen routers line")?;
        let names: Vec<&str> = frozen["tensors"]
            .as_array()
            .context("tensors")?
            .iter()
            .filter_map(Value::as_str)
            .collect();
        assert!(
            !names.is_empty() && names.iter().all(|n| n.contains("box_router")),
            "{names:?}"
        );
        let step = |name: &str, n: usize| dir.join(format!("{name}/step-{n:08}/student.mpk"));
        let state = TrainState::for_model(&step("frozen", 4))?.context("state")?;
        assert_eq!(
            state.config["frozen_degenerate_routers"]
                .as_array()
                .map(Vec::len),
            Some(names.len())
        );
        let (one, four) = (
            router_values(&config, &step("frozen", 1))?,
            router_values(&config, &step("frozen", 4))?,
        );
        for (path, values) in &four {
            let frozen = names
                .iter()
                .any(|n| path.ends_with(n) || n.ends_with(path.as_str()));
            if frozen {
                assert_eq!(Some(values), one.get(path), "{path} moved");
            }
        }
        assert!(
            four.iter()
                .any(|(path, values)| path.contains("expert_routers")
                    && one.get(path) != Some(values)),
            "the two-expert routers should train"
        );
        // Without the freeze the box routers do move (their gradient is the
        // reciprocal's error, normalized to a full step).
        train("trained", &[])?;
        let (a, b) = (
            router_values(&config, &step("trained", 1))?,
            router_values(&config, &step("trained", 4))?,
        );
        assert!(
            b.iter()
                .any(|(path, values)| path.contains("box_router") && a.get(path) != Some(values)),
            "unfrozen, a box router should move"
        );
        for values in [&one, &four, &a, &b] {
            let masks: Vec<_> = values
                .iter()
                .filter(|(path, _)| path.contains(".masks."))
                .collect();
            assert!(!masks.is_empty(), "the fixture must exercise expert masks");
            for (path, mask) in masks {
                assert!(mask.iter().all(|value| *value == 0.0), "{path} moved");
            }
        }
        // A resume keeps the freeze from the recipe and continues exactly.
        let resumed = train(
            "resumed",
            &["--resume", &step("frozen", 2).display().to_string()],
        )?;
        assert!(resumed
            .iter()
            .any(|l| l.get("frozen_degenerate_routers").is_some()));
        assert_same_updates(
            &steps_of(&resumed),
            steps_of(&lines).get(2..).context("tail")?,
        );
        assert!(fs::read(step("resumed", 4))? == fs::read(step("frozen", 4))?);

        // An expert run on a one-box minimal layout freezes its column too.
        let store_dir = dir.join("store");
        let device = Default::default();
        Training::seed(&device, 5);
        modules::export_student(&Student::new(&config, &device)?, &store_dir, Value::Null)?;
        let store_config = store_dir.join(modules::CONFIG_FILE);
        let store_text = store_dir.display().to_string();
        let out = dir.join("expert").display().to_string();
        let lines = parsed(&run(args(
            &store_config,
            &traces,
            &[
                "--steps",
                "2",
                "--out",
                &out,
                "--checkpoint-every",
                "1",
                "--train-expert",
                "coding/ruby",
                "--base-modules",
                &store_text,
                "--init-expert-from",
                "field/general",
                "--freeze-degenerate-routers",
            ],
        )?)?)?;
        assert_eq!(steps_of(&lines).len(), 2);
        let frozen = lines
            .iter()
            .find_map(|l| l.get("frozen_degenerate_routers"))
            .context("the expert run's frozen routers line")?;
        assert!(frozen["values"].as_u64().is_some_and(|v| v > 0), "{frozen}");
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn test_batch_rows_read_the_sampler_in_groups_and_resume_exactly() -> Result<()> {
        let _guard = serial();
        let dir = scratch("batch-rows")?;
        let config = tiny_config(&dir)?;
        let traces = traces(&dir, "t.jsonl", 8, false)?;
        let train = |name: &str, steps: &str, extra: &[&str]| -> Result<Vec<Value>> {
            let out = dir.join(name).display().to_string();
            let mut all = vec!["--steps", steps, "--out", &out, "--checkpoint-every", "1"];
            all.extend_from_slice(extra);
            Ok(parsed(&run(args(&config, &traces, &all)?)?)?)
        };
        let lines = train("grouped", "4", &["--batch-rows", "2"])?;
        assert_eq!(steps_of(&lines).len(), 4);
        for step in steps_of(&lines) {
            assert_eq!(step["rows"], 2, "{step}");
            assert!(
                step["padded_length"].as_u64().is_some_and(|v| v > 0),
                "{step}"
            );
        }
        let grouped = dir.join("grouped/step-00000004/student.mpk");
        let state = TrainState::for_model(&grouped)?.context("state")?;
        assert_eq!(state.config["batch_rows"], 2);
        assert_eq!(state.extras["sampler"]["batch_rows"], 2);
        assert_eq!(state.extras["sampler"]["slots"], BATCH_SLOTS);
        // The default records neither field.
        train("plain", "1", &[])?;
        let plain_state = TrainState::for_model(&dir.join("plain/step-00000001/student.mpk"))?
            .context("state")?;
        assert!(plain_state.config.get("batch_rows").is_none());
        assert!(plain_state.extras["sampler"].get("batch_rows").is_none());
        // A resume draws the same slots, to the bit.
        train("whole", "6", &["--batch-rows", "2"])?;
        let resumed_from = grouped.display().to_string();
        let resumed_out = dir.join("resumed").display().to_string();
        run(args(
            &config,
            &traces,
            &[
                "--steps",
                "6",
                "--out",
                &resumed_out,
                "--checkpoint-every",
                "1",
                "--batch-rows",
                "2",
                "--resume",
                &resumed_from,
            ],
        )?)?;
        assert_eq!(
            weights_digest(&config, &dir.join("whole/step-00000006/student.mpk"))?,
            weights_digest(&config, &dir.join("resumed/step-00000006/student.mpk"))?
        );
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    /// The training-compute record counts supervised tokens over every
    /// accepted update, resumes included: a resumed run's total at step 5
    /// equals the uninterrupted run's, and the record validates against
    /// the config through `matched::student_training_compute`.
    #[test]
    fn test_training_compute_counts_supervised_targets_across_resumes() -> Result<()> {
        let _guard = serial();
        let dir = scratch("training-compute")?;
        let config_path = tiny_config(&dir)?;
        let traces = traces(&dir, "t.jsonl", 8, false)?;
        let config: StudentConfig = serde_json::from_slice(&fs::read(&config_path)?)?;
        let train = |name: &str, steps: &str, extra: &[&str]| -> Result<Vec<Value>> {
            let out = dir.join(name).display().to_string();
            let mut all = vec!["--steps", steps, "--out", &out, "--checkpoint-every", "1"];
            all.extend_from_slice(extra);
            Ok(parsed(&run(args(&config_path, &traces, &all)?)?)?)
        };
        train("part", "3", &[])?;
        let part =
            TrainState::for_model(&dir.join("part/step-00000003/student.mpk"))?.context("state")?;
        let part_compute = diffusionblocks::matched::student_training_compute(&part, &config)?;
        assert!(part_compute.tokens > 0, "{part_compute:?}");
        let expected_flops = 6.0 * part_compute.active_params as f64 * part_compute.tokens as f64;
        assert!((part_compute.flops - expected_flops).abs() <= 1e-9 * expected_flops);
        train("whole", "5", &[])?;
        let whole = TrainState::for_model(&dir.join("whole/step-00000005/student.mpk"))?
            .context("state")?;
        let whole_compute = diffusionblocks::matched::student_training_compute(&whole, &config)?;
        let resumed_from = dir
            .join("part/step-00000003/student.mpk")
            .display()
            .to_string();
        let resumed_out = dir.join("resumed").display().to_string();
        run(args(
            &config_path,
            &traces,
            &[
                "--steps",
                "5",
                "--out",
                &resumed_out,
                "--checkpoint-every",
                "1",
                "--resume",
                &resumed_from,
            ],
        )?)?;
        let resumed = TrainState::for_model(&dir.join("resumed/step-00000005/student.mpk"))?
            .context("state")?;
        let resumed_compute =
            diffusionblocks::matched::student_training_compute(&resumed, &config)?;
        assert_eq!(resumed_compute.tokens, whole_compute.tokens);
        assert!(resumed_compute.tokens > part_compute.tokens);
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    /// `--batch-rows 1` is the default step op for op: identical updates and
    /// identical weights, and the library certifies the one-row objective
    /// equals the batch-1 objective (`student/one_row_is_the_batch_one_step`).
    #[test]
    fn test_batch_rows_one_is_bit_identical_to_the_default() -> Result<()> {
        let _guard = serial();
        let dir = scratch("batch-rows-one")?;
        let config = tiny_config(&dir)?;
        let traces = traces(&dir, "t.jsonl", 8, false)?;
        let train = |name: &str, extra: &[&str]| -> Result<Vec<Value>> {
            let out = dir.join(name).display().to_string();
            let mut all = vec!["--steps", "3", "--out", &out, "--checkpoint-every", "3"];
            all.extend_from_slice(extra);
            Ok(steps_of(&parsed(&run(args(&config, &traces, &all)?)?)?))
        };
        let default = train("default", &[])?;
        let one = train("one", &["--batch-rows", "1"])?;
        assert_same_updates(&default, &one);
        assert_eq!(
            weights_digest(&config, &dir.join("default/step-00000003/student.mpk"))?,
            weights_digest(&config, &dir.join("one/step-00000003/student.mpk"))?
        );
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn test_batch_rows_zero_is_refused() -> Result<()> {
        let _guard = serial();
        let dir = scratch("batch-rows-zero")?;
        let config = tiny_config(&dir)?;
        let traces = traces(&dir, "t.jsonl", 8, false)?;
        let err = run(args(
            &config,
            &traces,
            &["--steps", "1", "--batch-rows", "0"],
        )?)
        .err()
        .context("zero batch rows must be refused")?
        .to_string();
        assert!(err.contains("--batch-rows must be positive"), "{err}");
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn test_disk_guard_pauses_instead_of_writing_a_checkpoint_the_disk_cannot_hold() -> Result<()> {
        let _guard = serial();
        let dir = scratch("disk-guard")?;
        let config = tiny_config(&dir)?;
        let traces = traces(&dir, "t.jsonl", 8, false)?;
        let out = dir.join("out");
        let out_text = out.display().to_string();
        let run_dir = dir.join("run");
        let run_text = run_dir.display().to_string();
        // A reserve no disk holds: the first checkpoint pauses the run.
        let err = run(args(
            &config,
            &traces,
            &[
                "--steps",
                "2",
                "--out",
                &out_text,
                "--checkpoint-every",
                "1",
                "--run-dir",
                &run_text,
                "--disk-guard",
                "--disk-guard-reserve-mib",
                "1000000000000",
            ],
        )?)
        .err()
        .context("the disk guard pauses the run")?;
        let low = err.downcast_ref::<DiskLow>().context("a disk pause")?;
        assert!(low.paused_until_unix > checkpoint::unix_now());
        assert!(
            fs::read_dir(&out)?.next().is_none(),
            "nothing is staged or published"
        );
        let record = RunRecord::read(&RunRecord::path(&run_dir))?;
        assert_eq!(record.state, RunState::Interrupted);
        // The default reserve fits; the recipe records the rule.
        let out2 = dir.join("out2").display().to_string();
        run(args(
            &config,
            &traces,
            &[
                "--steps",
                "1",
                "--out",
                &out2,
                "--checkpoint-every",
                "1",
                "--disk-guard",
            ],
        )?)?;
        let state =
            TrainState::for_model(&dir.join("out2/step-00000001/student.mpk"))?.context("state")?;
        assert_eq!(state.config["disk_guard"]["reserve_mib"], 1024);
        assert_eq!(state.config["disk_guard"]["checkpoint_factor"], 3);
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn test_disk_available_bytes_reads_the_filesystem() -> Result<()> {
        let here = disk_available_bytes(Path::new("."))?;
        assert!(
            here > 0,
            "the working directory's filesystem reports no space"
        );
        assert!(disk_available_bytes(Path::new("/no/such/dir/for/statvfs")).is_err());
        assert!(disk_available_bytes(Path::new("bad\0path")).is_err());
        Ok(())
    }

    #[test]
    fn test_gpu_backend_flags_are_validated_and_refused() -> Result<()> {
        let _guard = serial();
        let dir = scratch("backend-flags")?;
        let config = tiny_config(&dir)?;
        let traces = traces(&dir, "t.jsonl", 8, false)?;
        // The dispatch validates the selector before the feature, exactly
        // as `dblocks lm`'s runtime validation does; without the feature
        // compiled in, a well-formed GPU request is refused as not
        // compiled in (with it, the same call would train).
        let refusal = |extra: &[&str]| -> Result<String> {
            let parsed = args(&config, &traces, extra)?;
            Ok(run(parsed)
                .err()
                .context("the GPU backend request must be refused")?
                .to_string())
        };
        // Device selectors are checked before the feature, as in `dblocks lm`'s.
        assert!(
            refusal(&["--steps", "1", "--backend", "wgpu", "--device", "bogus"])?
                .contains("discrete:N")
        );
        assert!(
            refusal(&["--steps", "1", "--backend", "cuda", "--device", "bogus"])?
                .contains("CUDA ordinal")
        );
        if !cfg!(feature = "wgpu") {
            assert!(refusal(&["--steps", "1", "--backend", "wgpu"])?.contains("not compiled in"));
        }
        if !cfg!(feature = "cuda") {
            assert!(refusal(&["--steps", "1", "--backend", "cuda"])?.contains("not compiled in"));
        }
        // The ndarray backend takes no device but `cpu`.
        let err = run(args(
            &config,
            &traces,
            &[
                "--steps",
                "1",
                "--backend",
                "ndarray",
                "--device",
                "discrete:0",
            ],
        )?)
        .err()
        .context("ndarray with a GPU device must be refused")?
        .to_string();
        assert!(err.contains("--backend ndarray takes no --device"), "{err}");
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn test_learned_gate_flags_are_validated() -> Result<()> {
        let _guard = serial();
        let dir = scratch("learned-flags")?;
        let config = tiny_config(&dir)?;
        let traces = traces(&dir, "t.jsonl", 8, false)?;
        let model = dir.join("model.json");
        fs::write(&model, "{}")?;
        let model_arg = model.display().to_string();
        let refusal = |extra: &[&str]| -> Result<String> {
            let mut all = vec!["--steps", "1", "--learned-model", &model_arg];
            all.extend_from_slice(extra);
            Ok(run(args(&config, &traces, &all)?)
                .err()
                .context("the learned-gate request must be refused")?
                .to_string())
        };
        assert!(refusal(&[])?.contains("needs --learned-threshold"));
        assert!(refusal(&["--learned-threshold", "1.5"])?.contains("not a probability"));
        assert!(refusal(&["--learned-threshold=-0.1"])?.contains("not a probability"));
        // A threshold with no model is refused too.
        let err = run(args(
            &config,
            &traces,
            &["--steps", "1", "--learned-threshold", "0.5"],
        )?)
        .err()
        .context("a threshold with no model must be refused")?
        .to_string();
        assert!(err.contains("needs --learned-model"), "{err}");
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn test_ema_decay_is_recorded_and_validated() -> Result<()> {
        let _guard = serial();
        let dir = scratch("ema-decay")?;
        let config = tiny_config(&dir)?;
        let traces = traces(&dir, "t.jsonl", 8, false)?;
        let out = dir.join("out").display().to_string();
        run(args(
            &config,
            &traces,
            &[
                "--steps",
                "2",
                "--out",
                &out,
                "--checkpoint-every",
                "2",
                "--ema-decay",
                "0.5",
            ],
        )?)?;
        let state =
            TrainState::for_model(&dir.join("out/step-00000002/student.mpk"))?.context("state")?;
        assert_eq!(state.config["ema_decay"], 0.5);
        assert!(
            state.ema.is_some(),
            "the shadow EMA is checkpointed with the run"
        );
        assert_eq!(state.extras["ema_updates"], 2);
        // A resume restores the shadow and its count: two more updates land
        // on 4, not on a restarted shadow's 2.
        let resumed_out = dir.join("resumed").display().to_string();
        let resumed_from = dir
            .join("out/step-00000002/student.mpk")
            .display()
            .to_string();
        run(args(
            &config,
            &traces,
            &[
                "--steps",
                "4",
                "--out",
                &resumed_out,
                "--checkpoint-every",
                "4",
                "--ema-decay",
                "0.5",
                "--resume",
                &resumed_from,
            ],
        )?)?;
        let resumed = TrainState::for_model(&dir.join("resumed/step-00000004/student.mpk"))?
            .context("state")?;
        assert!(resumed.ema.is_some());
        assert_eq!(resumed.extras["ema_updates"], 4);
        let err = run(args(
            &config,
            &traces,
            &["--steps", "1", "--ema-decay", "1.5"],
        )?)
        .err()
        .context("an out-of-range decay must be refused")?
        .to_string();
        assert!(err.contains("--ema-decay must lie in (0, 1)"), "{err}");
        fs::remove_dir_all(&dir)?;
        Ok(())
    }
}
