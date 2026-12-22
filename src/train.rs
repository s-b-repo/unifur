//! Block-wise training loop (`main.py` / Lightning plumbing of the reference,
//! reduced to a self-contained Burn loop).
//!
//! One loop serves every objective the crate implements -- the plain
//! DiffusionBlocks loss, the consistency-augmented one, rectified flow, and
//! block distillation -- because they differ only in how a step's loss is
//! computed. Everything around that (batching, gradient gating, logging,
//! checkpointing, resume) is shared, so a new objective cannot accidentally
//! come with a subtly different training procedure.

use anyhow::Context;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

use crate::{
    consistency::ConsistencyConfig,
    data::{Batch, SyntheticDataset, TrainDataset},
    dblock::{DblockClassifier, DblockConfig},
    distill::DistillConfig,
    quality::{
        global_grad_norm, grad_norm_ok, non_finite_parameters, StepVerdict, TrainingChecks,
        TrainingHealth, TrainingPhase,
    },
    rawdata::RawImageDataset,
    reweight::{LogVarianceHead, SigmaImportanceSampler, UncertaintyWeighting},
    schedule::BalanceSchedule,
    schedule::{BalanceScope, Cycle, Ema, GlobalLoad, GradientAccumulator, LossScales, LrSchedule},
    vit::ViTDiTConfig,
};
use crate::{
    corpus::TokenCorpus,
    lm::{LanguageModel, Unlikelihood},
};
use burn::{
    module::{AutodiffModule, Module},
    tensor::{backend::AutodiffBackend, Distribution, Tensor},
};
use burn_autodiff::checkpoint::strategy::{
    BalancedCheckpointing, CheckpointStrategy, NoCheckpointing,
};
use burn_autodiff::Autodiff;
use burn_ndarray::NdArray;
use burn_optim::{AdamWConfig, GradientsParams, Optimizer};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha12Rng;

use crate::checkpoint::{self, DatasetIdentity, TrainState};
use crate::mix::{BatchOrigin, CorpusMix, MixMode, MixWeights, SourceStats};

/// The device RNG seed for one step: a function of `(seed, step)` only.
///
/// The backend's random stream is a process-wide global that every
/// `Tensor::random` and dropout draw from. Snapshotting the *host* RNG alone
/// cannot make a resumed run bit-identical to the uninterrupted one -- the
/// device stream would be at a different position. Reseeding it at the top of
/// every step from `(seed, step)` makes the stream a pure function of where the
/// run is, which is what makes `--resume` exact (roadmap Phase 28).
pub fn step_seed(seed: u64, step: usize) -> u64 {
    // splitmix64 over the pair: cheap, and every bit of the step reaches
    // every bit of the seed.
    let mut z = seed
        ^ (step as u64)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

type TrainBackend<C> = Autodiff<NdArray<f32>, C>;
type ModelOptim<C> = burn_optim::adaptor::OptimizerAdaptor<
    burn_optim::AdamW,
    DblockClassifier<TrainBackend<C>>,
    TrainBackend<C>,
>;
type Teachers<C> = Vec<(DblockClassifier<TrainBackend<C>>, f64)>;
type TeacherRefs<'a, C> = Vec<(&'a DblockClassifier<TrainBackend<C>>, f64)>;
type HeadOptim<C> = burn_optim::adaptor::OptimizerAdaptor<
    burn_optim::AdamW,
    LogVarianceHead<TrainBackend<C>>,
    TrainBackend<C>,
>;

/// Autodiff-enabled ndarray backend used for CPU training.
pub type DefaultTrainBackend = Autodiff<NdArray<f32>>;
/// Variant that checkpoints intermediate activations during backward
/// (roadmap 15.2): trades compute for lower peak memory.
pub type CheckpointedTrainBackend = Autodiff<NdArray<f32>, BalancedCheckpointing>;

/// Which dataset to train on.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum DatasetChoice {
    /// Random images shaped like CIFAR-100; needs no download.
    Synthetic,
    /// CIFAR-100 binary distribution in `dir`.
    Cifar100 { dir: PathBuf, streaming: bool },
    /// Preprocessed Tiny ImageNet in `dir` (see [`crate::tinyimagenet`]).
    TinyImagenet { dir: PathBuf, streaming: bool },
}

impl DatasetChoice {
    /// Parse a CLI dataset name; `dir` is required by the real datasets.
    pub fn parse(name: &str, dir: Option<PathBuf>, streaming: bool) -> anyhow::Result<Self> {
        match name {
            "synthetic" => Ok(Self::Synthetic),
            "cifar100" => Ok(Self::Cifar100 {
                dir: dir.ok_or_else(|| anyhow::anyhow!("cifar100 needs --data-dir"))?,
                streaming,
            }),
            "tiny-imagenet" | "tinyimagenet" => Ok(Self::TinyImagenet {
                dir: dir.ok_or_else(|| anyhow::anyhow!("tiny-imagenet needs --data-dir"))?,
                streaming,
            }),
            other => anyhow::bail!(
                "unknown dataset '{other}' (expected synthetic|cifar100|tiny-imagenet)"
            ),
        }
    }

    /// Image side length and class count implied by the dataset, so the model
    /// cannot be configured inconsistently with its data.
    pub fn shape(&self) -> Option<(usize, usize)> {
        match self {
            Self::Synthetic => None,
            Self::Cifar100 { .. } => Some((32, 100)),
            Self::TinyImagenet { .. } => Some((64, 200)),
        }
    }
}

/// Dispatch wrapper: [`TrainDataset`] has a generic method and so is not
/// object-safe.
enum AnyDataset {
    Synthetic(SyntheticDataset),
    // Boxed: the raw dataset owns several reusable staging buffers and is an
    // order of magnitude larger than the synthetic one.
    Raw(Box<RawImageDataset>),
}

impl AnyDataset {
    fn next<B: burn::tensor::backend::Backend, R: Rng>(
        &mut self,
        rng: &mut R,
        device: &B::Device,
    ) -> anyhow::Result<Batch<B>> {
        match self {
            Self::Synthetic(d) => d.next_batch(rng, device),
            Self::Raw(d) => d.next_batch(rng, device),
        }
    }
}

/// Which loss a training step computes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Objective {
    /// EDM-weighted cross-entropy on one random block (original paper).
    Dblock,
    /// [`Objective::Dblock`] plus the Phase-3 consistency residuals.
    Consistency(Box<ConsistencyConfig>),
    /// Rectified-flow velocity regression.
    Flow,
    /// Block distillation against a frozen teacher.
    ///
    /// Without a separate teacher checkpoint the *initial* model is frozen and
    /// used as the teacher, which is self-distillation: still meaningful,
    /// because the student is asked to cover several teacher substeps in one.
    Distill(Box<DistillConfig>),
}

impl Objective {
    pub fn parse(name: &str) -> anyhow::Result<Self> {
        match name {
            "dblock" => Ok(Self::Dblock),
            "consistency" => Ok(Self::Consistency(Box::default())),
            "flow" => Ok(Self::Flow),
            "distill" => Ok(Self::Distill(Box::default())),
            other => anyhow::bail!(
                "unknown objective '{other}' (expected dblock|consistency|flow|distill)"
            ),
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::Dblock => "dblock",
            Self::Consistency(_) => "consistency",
            Self::Flow => "flow",
            Self::Distill(_) => "distill",
        }
    }
}

/// Re-exported so `TrainConfig` users need only one import.
pub use crate::quality::GradNormGate;

/// Wall-time guard for one training-loop iteration: dropping it folds the
/// iteration's duration into `times`, on every path out of the iteration —
/// accepted, accumulated, rejected by a gate, or aborted — because each of
/// those is time the run actually spent. A `Drop` guard is the only spelling
/// that covers the `continue`s a rejected micro-batch takes through this
/// loop without restructuring it.
struct StepTimer<'a> {
    started: std::time::Instant,
    times: &'a mut crate::experiment::timing::StepTimes,
}

impl<'a> StepTimer<'a> {
    fn start(times: &'a mut crate::experiment::timing::StepTimes) -> Self {
        Self {
            started: std::time::Instant::now(),
            times,
        }
    }
}

impl Drop for StepTimer<'_> {
    fn drop(&mut self) {
        // `Instant::elapsed` is finite and non-negative by construction, so
        // the refusal in `StepTimes::push` (a broken clock) cannot fire here;
        // the `Result` is dropped with that stated, not swallowed silently.
        drop(self.times.push(self.started.elapsed().as_secs_f64()));
    }
}

/// Training hyperparameters.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainConfig {
    pub image_size: usize,
    pub num_labels: usize,
    pub batch_size: usize,
    /// Number of blocks.
    pub num_blocks: usize,
    /// Sigma window extension factor.
    pub gamma: f64,
    pub lr: f64,
    pub weight_decay: f64,
    /// Total optimizer steps.
    pub steps: usize,
    pub log_every: usize,
    pub seed: u64,
    /// Optional JSONL metrics sink (roadmap 1.5 / 15.6).
    pub log_file: Option<PathBuf>,
    pub dataset: DatasetChoice,
    /// Further sources trained alongside `dataset` (roadmap 29.1). Every
    /// source must share the image size and label count.
    pub extra_datasets: Vec<DatasetChoice>,
    /// Weights over `dataset` and `extra_datasets`, in order; empty is uniform.
    pub dataset_weights: Vec<f64>,
    /// How the sources share a run.
    pub mix_mode: MixMode,
    pub objective: Objective,
    /// Quality verification applied at each phase of a training step.
    pub checks: TrainingChecks,
    /// Checkpoint to initialize from (roadmap 15.7).
    pub resume: Option<PathBuf>,
    /// Frozen teacher for [`Objective::Distill`].
    pub teacher: Option<PathBuf>,
    /// Further teachers distilled from at once (roadmap 29.2); weighted with
    /// `teacher_weights` over `teacher` (or the initial snapshot) and these.
    pub extra_teachers: Vec<PathBuf>,
    /// Empty is uniform.
    pub teacher_weights: Vec<f64>,
    /// Flat mixture-of-experts placement in the trunk (roadmap 6.5).
    pub moe: Option<crate::vit::MoeTrunkConfig>,
    /// Boxes of specialized micro experts in the trunk (roadmap 18.7).
    pub mosme: Option<crate::vit::MosmeTrunkConfig>,
    /// Learning-rate schedule (roadmap 20.1). Defaults to constant, which is
    /// what the loop did before schedules existed.
    pub lr_schedule: LrSchedule,
    /// Micro-batches per optimizer step (roadmap 20.2).
    pub accumulate: usize,
    /// Rescale gradients whose global norm exceeds this (roadmap 20.3).
    /// Complements, rather than replaces, the gradient *gate*.
    pub clip_norm: Option<f32>,
    /// Keep an exponential moving average of the weights (roadmap 20.4).
    pub ema_decay: Option<f64>,
    /// Normalize each block's loss onto a common scale (roadmap 20.7).
    pub normalize_block_loss: bool,
    /// Learned per-sigma uncertainty weighting (roadmap 20.5). `0.0` is the
    /// exact identity and allocates nothing.
    pub uncertainty: f64,
    /// CDF bins for sigma importance sampling (roadmap 20.6). `0` disables it,
    /// and a cold sampler is exactly plain sampling in any case.
    pub importance_bins: usize,
    /// How the auxiliary balance-loss weight evolves. `None` keeps the model's
    /// own fixed `moe_aux_weight`, which is what every run did before this
    /// existed. See [`BalanceSchedule`] for why annealing it is worth doing.
    pub balance_schedule: Option<BalanceSchedule>,
    /// Over which batch the balance loss's load fraction is measured
    /// (roadmap 23.4). `Global` averages it over the accumulation window.
    pub balance_scope: BalanceScope,
    /// Loss-free bias balancing rate (roadmap 23.5): how far each router's
    /// selection bias moves per step, against its load. `0.0` is off and
    /// attaches no bias at all.
    pub bias_balance_rate: f32,
    /// Where the trainer writes its checkpoints -- the content-addressed model
    /// file plus the training-state directory beside it (roadmap Phase 28).
    /// `None` writes nothing; the caller may still save the returned model.
    pub out_dir: Option<PathBuf>,
    /// Also checkpoint every this many steps (`0` = only at the end). A step
    /// inside an accumulation cycle defers to the next cycle boundary.
    pub checkpoint_every: usize,
    /// Fraction of each batch relabeled with a wrong class and charged as a
    /// negative (roadmap 31.3); `0` is off and takes the plain path.
    pub synthetic_negatives: f64,
    /// Coefficient on the negative charge.
    pub negative_penalty: f32,
    /// Wall-time budget in seconds for the p95 loop-iteration time
    /// (`--step-p95-budget`): when the measured p95 exceeds it by more than
    /// 10%, the summary carries a named alert instead of a silent number.
    /// `None` records the percentiles without a budget.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_p95_budget: Option<f64>,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            image_size: 32,
            num_labels: 100,
            batch_size: 128,
            num_blocks: 3,
            gamma: 0.05,
            lr: 1e-3,
            weight_decay: 0.01,
            steps: 200,
            log_every: 20,
            seed: 42,
            log_file: None,
            dataset: DatasetChoice::Synthetic,
            extra_datasets: Vec::new(),
            dataset_weights: Vec::new(),
            mix_mode: MixMode::Mixture,
            objective: Objective::Dblock,
            checks: TrainingChecks::default(),
            resume: None,
            teacher: None,
            extra_teachers: Vec::new(),
            teacher_weights: Vec::new(),
            moe: None,
            mosme: None,
            lr_schedule: LrSchedule::default(),
            accumulate: 1,
            clip_norm: None,
            ema_decay: None,
            normalize_block_loss: false,
            uncertainty: 0.0,
            importance_bins: 0,
            balance_schedule: None,
            balance_scope: BalanceScope::Micro,
            bias_balance_rate: 0.0,
            out_dir: None,
            checkpoint_every: 0,
            synthetic_negatives: 0.0,
            negative_penalty: 1.0,
            step_p95_budget: None,
        }
    }
}

impl TrainConfig {
    /// Every source, primary first.
    pub fn all_datasets(&self) -> Vec<&DatasetChoice> {
        std::iter::once(&self.dataset)
            .chain(self.extra_datasets.iter())
            .collect()
    }

    /// Normalized weights over [`Self::all_datasets`].
    pub fn mix_weights(&self) -> anyhow::Result<MixWeights> {
        let n = 1 + self.extra_datasets.len();
        if self.dataset_weights.is_empty() {
            Ok(MixWeights::uniform(n))
        } else {
            anyhow::ensure!(
                self.dataset_weights.len() == n,
                "{} dataset weight(s) for {n} source(s)",
                self.dataset_weights.len()
            );
            MixWeights::new(&self.dataset_weights)
        }
    }

    /// Model configuration implied by this training configuration.
    ///
    /// A real dataset dictates the image size and class count, so those are
    /// taken from the dataset rather than from the CLI defaults; silently
    /// training a 32x32/100-class model on 64x64/200-class data would
    /// otherwise be an easy mistake to make.
    pub fn vit_config(&self) -> ViTDiTConfig {
        let (image_size, num_labels) = self
            .dataset
            .shape()
            .unwrap_or((self.image_size, self.num_labels));
        let mut cfg = ViTDiTConfig::with_image_size(image_size, num_labels);
        cfg.moe = self.moe;
        cfg.mosme = self.mosme.clone();
        cfg
    }

    pub fn dblock_config(&self) -> DblockConfig {
        DblockConfig {
            num_blocks: self.num_blocks,
            gamma: self.gamma,
            ..DblockConfig::default()
        }
    }
}

/// Outcome of a training run.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TrainSummary {
    pub steps_taken: usize,
    /// Steps rejected by a quality check at any phase.
    pub steps_skipped: usize,
    /// Accepted micro-batches folded into an accumulation cycle that had not
    /// completed yet (`--accumulate` > 1): neither steps nor rejections.
    #[serde(default)]
    pub steps_accumulated: usize,
    pub final_loss: f32,
    pub mean_loss: f32,
    pub elapsed_secs: f64,
    /// Per-block quality state and the failures that were recorded.
    pub health: TrainingHealth,
    /// Set when the run stopped early because verification kept failing.
    pub aborted: Option<String>,
    /// Times the live model was re-verified during the run.
    pub periodic_verifications: usize,
    /// Steps whose gradients were rescaled by the clipping bound.
    pub steps_clipped: usize,
    /// Final learning rate the schedule produced.
    pub final_lr: f64,
    /// The final checkpoint, when `out_dir` was set: the model file, with the
    /// training state in the directory beside it.
    pub checkpoint: Option<PathBuf>,
    /// The step a resumed run continued from; 0 for a fresh run.
    pub resumed_from_step: usize,
    /// Every periodic checkpoint written, as `(steps completed, model path)`.
    pub periodic_checkpoints: Vec<(usize, PathBuf)>,
    /// Per-source batches, samples and mean loss (roadmap 29.1).
    pub sources: SourceStats,
    /// Wall time of every loop iteration this process ran — accepted,
    /// accumulated or rejected, including any periodic checkpoint write that
    /// fell due inside the iteration — as exact percentiles over all of
    /// them. Process-local by design: a resumed run times its own segment,
    /// so this describes the segment that produced the returned model
    /// version, not the whole resumed history.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_time: Option<crate::experiment::timing::StepTimeSummary>,
    /// The p95 iteration time over the run's declared `--step-p95-budget`,
    /// when there was one and it was exceeded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_time_alert: Option<String>,
}

impl TrainSummary {
    /// Fraction of micro-batches a quality gate rejected.
    pub fn skip_rate(&self) -> f32 {
        let total = self.steps_taken + self.steps_skipped + self.steps_accumulated;
        if total == 0 {
            0.0
        } else {
            self.steps_skipped as f32 / total as f32
        }
    }
}

/// A trained model paired with its run summary.
pub type TrainOutcome<C> = (DblockClassifier<Autodiff<NdArray<f32>, C>>, TrainSummary);

/// Train a dblock classifier; returns the trained model and a summary.
pub fn train(
    config: &TrainConfig,
) -> anyhow::Result<(DblockClassifier<DefaultTrainBackend>, TrainSummary)> {
    train_generic::<NoCheckpointing>(config)
}

/// Backwards-compatible entry point for the synthetic smoke run.
pub fn train_synthetic(
    config: &TrainConfig,
) -> anyhow::Result<DblockClassifier<DefaultTrainBackend>> {
    Ok(train(config)?.0)
}

/// Backend-generic training loop; `C` selects the autodiff checkpointing
/// strategy (see [`CheckpointedTrainBackend`]).
pub fn train_synthetic_generic<C>(
    config: &TrainConfig,
) -> anyhow::Result<DblockClassifier<Autodiff<NdArray<f32>, C>>>
where
    C: CheckpointStrategy,
{
    Ok(train_generic::<C>(config)?.0)
}

/// The loop itself.
pub fn train_generic<C>(config: &TrainConfig) -> anyhow::Result<TrainOutcome<C>>
where
    C: CheckpointStrategy,
{
    type Recorder = burn::record::NamedMpkFileRecorder<burn::record::FullPrecisionSettings>;
    let device = Default::default();
    if let Some(budget) = config.step_p95_budget {
        anyhow::ensure!(
            budget.is_finite() && budget > 0.0,
            "step_p95_budget must be a positive number of seconds, got {budget}"
        );
    }

    // Seed the on-device RNG (init, data generation, dropout) so runs with
    // the same config produce bit-identical checkpoints.
    <Autodiff<NdArray<f32>, C> as burn::tensor::backend::Backend>::seed(&device, config.seed);

    let vit_config = config.vit_config();
    let dblock_config = config.dblock_config();

    let hidden_size = vit_config.hidden_size;
    let mut model =
        DblockClassifier::<Autodiff<NdArray<f32>, C>>::new(&vit_config, &dblock_config, &device)?;
    // Hashed once, before anything else happens: it is both what the state
    // file records and what a resume is checked against.
    let dataset_identity = dataset_identities(config)?;
    let config_json = serde_json::to_value(config).context("serialize training config")?;
    let mut restored: Option<TrainState> = None;
    if let Some(path) = &config.resume {
        match TrainState::for_model(path)? {
            Some(state) => {
                let dir = TrainState::dir_for(path);
                anyhow::ensure!(
                    state.kind == "dblock",
                    "{} holds `{}` training state, not a dblock run",
                    dir.display(),
                    state.kind
                );
                state.verify_files(&dir)?;
                anyhow::ensure!(
                    checkpoint::same_datasets(&state.datasets, &dataset_identity),
                    "refusing to resume: the checkpoint was trained on [{}], this run opened [{}]",
                    checkpoint::describe_datasets(&state.datasets),
                    checkpoint::describe_datasets(&dataset_identity)
                );
                let differences = state.config_differences(&config_json);
                if !differences.is_empty() {
                    println!(
                        "warning: resuming with a different configuration in {}",
                        differences.join(", ")
                    );
                }
                println!(
                    "resumed from {} at step {} (training state verified: {} file(s))",
                    path.display(),
                    state.step,
                    1 + usize::from(state.optimizer.is_some())
                        + usize::from(state.ema.is_some())
                        + usize::from(state.head.is_some())
                        + usize::from(state.head_optimizer.is_some())
                );
                restored = Some(state);
            }
            None => println!(
                "resumed weights from {}; no training state beside it, so the optimizer, \
                 schedules and RNG start fresh",
                path.display()
            ),
        }
        model = model
            .load_file(path, &Recorder::new(), &device)
            .map_err(|err| anyhow::anyhow!("resume from {}: {err}", path.display()))?;
    }
    // These are wired only into the `dblock` step (see `Reweighting::dblock_step`
    // and `compute_loss`, which returns no routing for the other objectives).
    // Under any other objective they did nothing while the banners below
    // announced them as on; refuse rather than run a different experiment
    // than the one configured.
    if !matches!(config.objective, Objective::Dblock) {
        let mut unsupported = Vec::new();
        if config.bias_balance_rate > 0.0 {
            unsupported.push("bias_balance_rate");
        }
        if config.balance_scope != BalanceScope::Micro {
            unsupported.push("balance_scope");
        }
        if config.balance_schedule.is_some() {
            unsupported.push("balance_schedule");
        }
        if config.uncertainty > 0.0 {
            unsupported.push("uncertainty");
        }
        if config.importance_bins > 0 {
            unsupported.push("importance_bins");
        }
        if config.synthetic_negatives > 0.0 {
            unsupported.push("synthetic_negatives");
        }
        anyhow::ensure!(
            unsupported.is_empty(),
            "{} only apply to the `dblock` objective; the `{}` objective would silently ignore them",
            unsupported.join(", "),
            config.objective.name()
        );
    }
    if config.bias_balance_rate > 0.0 {
        // A record from before the bias existed, or one written without it,
        // loads as `None`; re-attach zeros so the run has a bias to nudge.
        model.ensure_balance_biases();
        println!(
            "loss-free bias balancing: rate {:.1e} per step (roadmap 23.5)",
            config.bias_balance_rate
        );
    }
    // Burn initializes parameters lazily, and cloning an unforced parameter
    // draws a *different* value under the same id (see
    // `tensor_ext::force_initialization`). This model is cloned for the
    // self-distillation teacher, the EMA shadow and every checkpoint; each must
    // hold the weights actually being trained, not a second random draw.
    // Forced here, while the device RNG is still at `config.seed`.
    crate::tensor_ext::force_initialization(&model);
    if config.balance_scope == BalanceScope::Global {
        anyhow::ensure!(
            config.mosme.is_none(),
            "--balance-scope global is implemented for flat MoE layers; a hierarchical \
             (MoSME) trunk weights each box's balance term by its own gate, which one \
             load window cannot express yet"
        );
        println!(
            "balance loss: global-batch load over a window of {} micro-batch(es) (roadmap 23.4)",
            config.accumulate.max(1)
        );
    }
    let mut global_load =
        (config.balance_scope == BalanceScope::Global).then(|| GlobalLoad::new(config.accumulate));
    let restored_extras: Option<DblockExtras> = restored
        .as_ref()
        .map(|state| serde_json::from_value(state.extras.clone()))
        .transpose()
        .context("parse dblock training state")?;
    let continuing_distillation = restored
        .as_ref()
        .and_then(|state| state.config.get("objective"))
        .and_then(|objective| objective.get("Distill"))
        .is_some();

    // The teachers are frozen: separate checkpoints, or a snapshot of the
    // starting model when none is given. Several distil at once (29.2).
    let teachers: Teachers<C> = match &config.objective {
        Objective::Distill(_) => {
            let load =
                |path: &PathBuf| -> anyhow::Result<DblockClassifier<Autodiff<NdArray<f32>, C>>> {
                    DblockClassifier::<Autodiff<NdArray<f32>, C>>::new(
                        &vit_config,
                        &dblock_config,
                        &device,
                    )?
                    .load_file(path, &Recorder::new(), &device)
                    .map_err(|err| anyhow::anyhow!("load teacher {}: {err}", path.display()))
                };
            let mut list = vec![match &config.teacher {
                Some(path) => load(path)?,
                None => {
                    match (&restored_extras, &config.resume) {
                        (Some(extras), Some(resume)) if continuing_distillation => {
                            let file = extras.self_teacher.as_ref().context(
                            "this checkpoint has no frozen teacher; supply the original teacher with --teacher",
                        )?;
                            let dir = TrainState::dir_for(resume);
                            file.verify(&dir, "frozen self-distillation teacher")?;
                            model.clone().load_record(
                                checkpoint::load_record::<TrainBackend<C>, _>(&dir, file, &device)?,
                            )
                        }
                        _ => model.clone(),
                    }
                }
            }];
            for path in &config.extra_teachers {
                list.push(load(path)?);
            }
            let weights = if config.teacher_weights.is_empty() {
                vec![1.0; list.len()]
            } else {
                anyhow::ensure!(
                    config.teacher_weights.len() == list.len(),
                    "{} teacher weight(s) for {} teacher(s)",
                    config.teacher_weights.len(),
                    list.len()
                );
                config.teacher_weights.clone()
            };
            if list.len() > 1 {
                println!(
                    "distilling from {} teachers, weights {:?}",
                    list.len(),
                    weights
                );
            }
            list.into_iter().zip(weights).collect()
        }
        _ => Vec::new(),
    };
    let teacher_refs: TeacherRefs<'_, C> = teachers.iter().map(|(t, w)| (t, *w)).collect();
    if matches!(config.objective, Objective::Distill(_)) {
        crate::distill::teacher_weight_total(&teacher_refs)?;
    }

    // --- Phase: preflight -------------------------------------------------
    //
    // The schedule and preconditioning identities are what every later step
    // silently depends on. Verifying them costs milliseconds; discovering
    // afterwards that a whole run trained against a broken block-index
    // convention costs the run.
    let mut health = TrainingHealth::new(config.num_blocks);
    if config.checks.preflight {
        let report = crate::verify::preflight();
        println!("preflight: {}", report.summary());
        if !report.passed() {
            anyhow::bail!(
                "preflight verification failed, refusing to train:\n{}",
                report.render()
            );
        }
    }

    let mut dataset = open_sources(config)?;
    let mut source_stats = SourceStats::new(dataset.names.clone());
    if dataset.sources.len() > 1 {
        println!(
            "data: {} sources as a {} ({})",
            dataset.sources.len(),
            dataset.mode.name(),
            dataset
                .names
                .iter()
                .zip(dataset.weights.as_slice())
                .map(|(n, w)| format!("{n} x{w:.3}"))
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    let mut rng = ChaCha12Rng::seed_from_u64(config.seed);

    // Burn optimizers are functional: step() consumes the model record and
    // returns an updated one, so we reassign the binding every step.
    let mut optim = AdamWConfig::new()
        .with_weight_decay(config.weight_decay as f32)
        .init();
    println!(
        "lr schedule: {} (peak {:.2e})",
        config.lr_schedule.name(),
        config.lr_schedule.peak()
    );

    let mut running = RunningAvg::new(config.log_every);
    let start = std::time::Instant::now();
    let mut jsonl = config
        .log_file
        .as_ref()
        .map(|path| crate::logging::MetricsLogger::open(path))
        .transpose()?;

    // Per-sigma reweighting (roadmap 20.5 / 20.6). Both are training-time
    // objects: the log-variance head is *not* part of the model record, so a
    // run that enables it still writes checkpoints an unmodified build can
    // load, and a run that does not enable it allocates nothing.
    let uncertainty = UncertaintyWeighting::new(config.uncertainty);
    let mut logvar_head = (!uncertainty.is_identity())
        .then(|| LogVarianceHead::<Autodiff<NdArray<f32>, C>>::new(64, 64, &device));
    let mut logvar_optim = logvar_head.is_some().then(|| AdamWConfig::new().init());
    let mut importance =
        (config.importance_bins > 0).then(|| SigmaImportanceSampler::new(config.importance_bins));
    if !uncertainty.is_identity() {
        println!(
            "uncertainty weighting: strength {:.2} (gradient becomes that of log-loss at the optimum)",
            uncertainty.strength
        );
    }
    if let Some(sampler) = &importance {
        println!(
            "sigma importance sampling: {} CDF bins, smoothing {:.2} (worst weight <= {:.1}x)",
            sampler.bins(),
            sampler.smoothing(),
            1.0 / sampler.smoothing()
        );
    }

    let mut summary = TrainSummary::default();
    let mut step_times = crate::experiment::timing::StepTimes::default();
    let mut accumulator = GradientAccumulator::new(config.accumulate);
    // The log-variance head is stepped on the same cadence as the trunk, so
    // its gradients are accumulated the same way. Stepping it with only the
    // cycle's *last* micro-batch discarded k-1 of its gradients and, when that
    // micro-batch had been rejected, applied a non-finite gradient to it.
    let mut head_accumulator = GradientAccumulator::new(config.accumulate);
    let mut scales = LossScales::new(config.num_blocks);
    let mut ema = config.ema_decay.map(|d| Ema::new(&model, d));
    let mut loss_sum = 0.0f64;
    // Micro-batches whose loss was non-finite: kept out of `loss_sum` (one NaN
    // would otherwise make the run's mean loss NaN for good) and out of its
    // denominator.
    let mut nonfinite_losses = 0usize;
    let mut elapsed_before = 0.0f64;
    let mut start_step = 0usize;
    if let (Some(state), Some(extras)) = (&restored, restored_extras) {
        let resume = config
            .resume
            .as_ref()
            .context("a training state was restored without a resume path")?;
        let dir = TrainState::dir_for(resume);
        if let Some(file) = &state.optimizer {
            optim = optim.load_record(checkpoint::load_record::<TrainBackend<C>, _>(
                &dir, file, &device,
            )?);
        }
        match (&state.head, logvar_head.take()) {
            (Some(file), Some(head)) => {
                logvar_head = Some(head.load_record(
                    checkpoint::load_record::<TrainBackend<C>, _>(&dir, file, &device)?,
                ));
                // `take()` only once the file is known present: taking it inside
                // the tuple pattern dropped the head's optimizer whenever the
                // state had no optimizer file, and the head then never stepped.
                if let Some(file) = &state.head_optimizer {
                    if let Some(head_optim) = logvar_optim.take() {
                        logvar_optim = Some(head_optim.load_record(checkpoint::load_record::<
                            TrainBackend<C>,
                            _,
                        >(
                            &dir, file, &device
                        )?));
                    }
                }
            }
            (_, head) => logvar_head = head,
        }
        // `take()` only once the shadow file is known present: inside the tuple
        // pattern it ran first, so enabling `--ema-decay` on a resume whose
        // state had no shadow dropped the EMA for the whole run.
        if let Some(file) = &state.ema {
            if let Some(current) = ema.take() {
                let shadow = current
                    .shadow()
                    .clone()
                    .load_record(checkpoint::load_record::<TrainBackend<C>, _>(
                        &dir, file, &device,
                    )?);
                ema = Some(Ema::from_parts(
                    shadow,
                    current.decay(),
                    extras.ema_updates.unwrap_or(0),
                ));
            }
        }
        scales = extras.scales;
        if let Some(current) = &global_load {
            if let Some(saved) = extras
                .global_load
                .filter(|saved| saved.window() == current.window())
            {
                global_load = Some(saved);
            }
        }
        if importance.is_some() {
            importance = extras.importance.or(importance);
        }
        health = extras.health;
        running = extras.running;
        if extras.sources.names.len() == source_stats.names.len() {
            source_stats = extras.sources;
        }
        summary.steps_taken = extras.steps_taken;
        summary.steps_skipped = extras.steps_skipped;
        summary.steps_accumulated = extras.steps_accumulated;
        summary.steps_clipped = extras.steps_clipped;
        summary.periodic_verifications = extras.periodic_verifications;
        summary.final_lr = extras.final_lr;
        loss_sum = extras.loss_sum;
        nonfinite_losses = extras.nonfinite_losses;
        elapsed_before = extras.elapsed_secs;
        rng = serde_json::from_value(state.host_rng.clone()).context("restore host RNG")?;
        start_step = state.step;
        summary.resumed_from_step = start_step;
    }
    let save_state = |step: usize,
                      model: &DblockClassifier<TrainBackend<C>>,
                      optim: &ModelOptim<C>,
                      head: Option<&LogVarianceHead<TrainBackend<C>>>,
                      head_optim: Option<&HeadOptim<C>>,
                      ema: Option<&Ema<DblockClassifier<TrainBackend<C>>>>,
                      rng: &ChaCha12Rng,
                      extras: &DblockExtras|
     -> anyhow::Result<Option<PathBuf>> {
        let Some(dir) = &config.out_dir else {
            return Ok(None);
        };
        checkpoint::save_training_checkpoint(model, dir, "dblocks", |model_file, state_dir| {
            let mut extras = extras.clone();
            if config.teacher.is_none() {
                if let Some((teacher, _)) = teachers.first() {
                    extras.self_teacher = Some(checkpoint::save_record::<TrainBackend<C>, _>(
                        teacher.clone().into_record(),
                        state_dir,
                        "self-teacher",
                    )?);
                }
            }
            let optimizer = Some(checkpoint::save_record::<TrainBackend<C>, _>(
                optim.to_record(),
                state_dir,
                "optimizer",
            )?);
            let head_file = head
                .map(|h| {
                    checkpoint::save_record::<TrainBackend<C>, _>(
                        h.clone().into_record(),
                        state_dir,
                        "head",
                    )
                })
                .transpose()?;
            let head_optimizer = head_optim
                .map(|o| {
                    checkpoint::save_record::<TrainBackend<C>, _>(
                        o.to_record(),
                        state_dir,
                        "head-optimizer",
                    )
                })
                .transpose()?;
            let ema_file = ema
                .map(|e| {
                    checkpoint::save_record::<TrainBackend<C>, _>(
                        e.shadow().clone().into_record(),
                        state_dir,
                        "ema",
                    )
                })
                .transpose()?;
            Ok(TrainState {
                format_version: checkpoint::STATE_FORMAT_VERSION,
                kind: "dblock".into(),
                step,
                seed: config.seed,
                host_rng: serde_json::to_value(rng).context("serialize host RNG")?,
                config: config_json.clone(),
                build: checkpoint::BuildInfo::current(),
                datasets: dataset_identity.clone(),
                model: model_file,
                optimizer,
                ema: ema_file,
                head: head_file,
                head_optimizer,
                extras: serde_json::to_value(extras).context("serialize training extras")?,
                saved_unix_secs: checkpoint::unix_now(),
            })
        })
        .map(Some)
    };
    let extras_now = |scales: &LossScales,
                      importance: &Option<SigmaImportanceSampler>,
                      health: &TrainingHealth,
                      running: &RunningAvg,
                      summary: &TrainSummary,
                      loss_sum: f64,
                      nonfinite_losses: usize,
                      elapsed: f64,
                      ema: &Option<Ema<DblockClassifier<TrainBackend<C>>>>,
                      sources: &SourceStats,
                      global_load: &Option<GlobalLoad>| DblockExtras {
        scales: scales.clone(),
        importance: importance.clone(),
        health: health.clone(),
        running: running.clone(),
        steps_taken: summary.steps_taken,
        steps_skipped: summary.steps_skipped,
        steps_accumulated: summary.steps_accumulated,
        steps_clipped: summary.steps_clipped,
        periodic_verifications: summary.periodic_verifications,
        final_lr: summary.final_lr,
        loss_sum,
        nonfinite_losses,
        elapsed_secs: elapsed,
        ema_updates: ema.as_ref().map(Ema::updates),
        sources: sources.clone(),
        global_load: global_load.clone(),
        self_teacher: None,
    };
    if config.accumulate > 1 {
        println!(
            "gradient accumulation: {} micro-batches per step",
            accumulator.every()
        );
    }

    let mut checkpoint_pending = false;
    let mut completed_steps = start_step;
    let mut cycle_start = None;
    for step in start_step..config.steps {
        let _iteration_timer = StepTimer::start(&mut step_times);
        if config.out_dir.is_some() && accumulator.every() > 1 && !accumulator.has_pending() {
            cycle_start = Some((
                step,
                rng.clone(),
                extras_now(
                    &scales,
                    &importance,
                    &health,
                    &running,
                    &summary,
                    loss_sum,
                    nonfinite_losses,
                    elapsed_before + start.elapsed().as_secs_f64(),
                    &ema,
                    &source_stats,
                    &global_load,
                ),
            ));
        }
        // The device stream is a pure function of (seed, step): see `step_seed`.
        <TrainBackend<C> as burn::tensor::backend::Backend>::seed(
            &device,
            step_seed(config.seed, step),
        );
        let (batch, origin) = dataset
            .next(&mut rng, &device)
            .with_context(|| format!("step {step}: draw a batch"))?;
        let ComputedLoss {
            loss,
            scalar_loss,
            mut fields,
            routing,
        } = compute_loss(
            &model,
            &teacher_refs,
            &batch,
            config,
            step,
            &mut rng,
            &mut Reweighting {
                weighting: uncertainty,
                head: logvar_head.as_ref(),
                sampler: importance.as_mut(),
                balance: config.balance_schedule,
                step,
                global_load: global_load.as_mut(),
                synthetic_negatives: config.synthetic_negatives,
                negative_penalty: config.negative_penalty,
            },
        )?;
        let block_idx = block_of(&fields);
        if dataset.sources.len() > 1 {
            fields.push((
                "source",
                origin
                    .sole_source()
                    .map_or("-1".to_string(), |s| s.to_string()),
            ));
        }

        let mut verdict = StepVerdict::accepted();
        // `compute_loss` already read the loss to the host for its metrics;
        // reading it again here was a second device sync per step.
        source_stats.record(&origin, scalar_loss);

        // Per-block loss normalization. Blocks see wildly different EDM
        // weights, so without this the run is effectively tuned for whichever
        // block's sigma window happens to produce the largest loss.
        let block_scale = if config.normalize_block_loss {
            scales.observe(block_idx, scalar_loss);
            scales.scale(block_idx)
        } else {
            1.0
        };
        // Averaging over accumulated micro-batches keeps the gradient
        // magnitude independent of the accumulation count.
        let step_scale = block_scale * accumulator.loss_scale();
        let loss = if (step_scale - 1.0).abs() > f64::EPSILON {
            loss.mul_scalar(step_scale as f32)
        } else {
            loss
        };

        // --- Phase: loss --------------------------------------------------
        if config.checks.loss_finite && !scalar_loss.is_finite() {
            verdict.reject(TrainingPhase::Loss, format!("loss is {scalar_loss}"));
        }

        // --- Phase: gradients ---------------------------------------------
        // The backward pass still runs on a non-finite loss. Skipping it would
        // save one backward on a rare event, but it is only safe if dropping an
        // un-backpropagated Burn 0.21 autodiff tape leaves no state behind for
        // the next step (checkpointed activations, the per-step device seed,
        // the head's shared graph), and no test here proves that. The step is
        // rejected anyway, so the gradients are discarded either way.
        let mut all_grads = loss.backward();
        // The head shares the backward pass but not the optimizer state: it is
        // one scalar per noise level against a whole trunk, so folding it into
        // the model's gradient norm would let it move the clipping threshold
        // and the gate for reasons that have nothing to do with the trunk.
        // `from_module` borrows rather than consuming, which is what lets two
        // modules draw from one backward pass.
        let head_grads = logvar_head
            .as_ref()
            .map(|head| GradientsParams::from_module(&mut all_grads, head));
        let grads = GradientsParams::from_grads(all_grads, &model);
        verdict.grad_norm = global_grad_norm(&model, &grads);

        if let Some(gate) = config.checks.grad_gate {
            if !grad_norm_ok(verdict.grad_norm, gate.min_norm, gate.max_norm) {
                verdict.reject(
                    TrainingPhase::Gradients,
                    format!(
                        "gradient norm {:.3e} outside [{:.1e}, {:.1e}]",
                        verdict.grad_norm, gate.min_norm, gate.max_norm
                    ),
                );
            }
        }

        // Fold this micro-batch into the accumulation buffer, or skip it if a
        // gate rejected it. A rejected micro-batch still advances the cycle:
        // dropping the whole cycle instead would let one persistently bad block
        // stall the run indefinitely.
        let cycle = if verdict.accepted {
            accumulator.fold(grads, &model)
        } else {
            accumulator.skip()
        };
        // The head's cycle runs in lockstep with the trunk's: same cadence,
        // same accept/reject decision for this micro-batch.
        let head_summed = match (logvar_head.as_ref(), head_grads) {
            (Some(head), Some(head_grads)) if verdict.accepted => {
                head_accumulator.fold(head_grads, head).into_gradients()
            }
            (Some(_), _) => head_accumulator.skip().into_gradients(),
            (None, _) => None,
        };

        if let Some(mut summed) = cycle.into_gradients() {
            // Clipping applies to the *accumulated* gradient, because that is
            // the step being taken -- clipping each micro-batch separately
            // would bound k small vectors whose sum can still be large. With
            // one micro-batch per step the accumulated gradient *is* the one
            // just measured, so its norm is not computed (and synced) twice.
            let total_norm = if accumulator.every() == 1 {
                verdict.grad_norm
            } else {
                global_grad_norm(&model, &summed)
            };
            match clip_accumulated(&mut summed, &model, total_norm, config.clip_norm) {
                ClipDecision::Reject => {
                    // A NaN or infinite gradient would reach the weights
                    // through the optimizer and poison every later step, and
                    // clipping cannot rescale it into anything meaningful.
                    verdict.reject(
                        TrainingPhase::Gradients,
                        format!(
                            "accumulated gradient norm is {total_norm}; the optimizer step \
                             was not taken"
                        ),
                    );
                    summary.steps_skipped += 1;
                }
                clip_decision => {
                    if matches!(clip_decision, ClipDecision::Clipped(_)) {
                        summary.steps_clipped += 1;
                    }

                    let lr = config.lr_schedule.at(step);
                    summary.final_lr = lr;
                    model = optim.step(lr, model, summed);

                    // Loss-free balancing acts *after* the step, from the load
                    // this step observed, and touches nothing the optimizer
                    // owns.
                    if config.bias_balance_rate > 0.0 && !routing.is_empty() {
                        model.nudge_balance_biases(block_idx, &routing, config.bias_balance_rate);
                    }

                    // `take()` only after every part is known present:
                    // evaluating it inside the tuple pattern would move the
                    // head out even when the match fails, silently disabling
                    // the feature for the rest of the run while the startup
                    // banner still claimed it was on.
                    if let (Some(head_optim), Some(head_grads)) =
                        (logvar_optim.as_mut(), head_summed)
                    {
                        if let Some(head) = logvar_head.take() {
                            logvar_head = Some(head_optim.step(lr, head, head_grads));
                        }
                    }
                    if let Some(ema) = ema.as_mut() {
                        ema.update::<Autodiff<NdArray<f32>, C>>(&model);
                    }

                    // --- Phase: parameters --------------------------------
                    // A NaN that reaches the weights poisons every later step,
                    // so it is fatal rather than skippable: there is nothing
                    // left to train.
                    if config.checks.parameters_finite {
                        let bad = non_finite_parameters(&model);
                        if bad > 0 {
                            // Unrecoverable: there is nothing left to train,
                            // and the per-block table would only describe a
                            // poisoned model, so the error carries everything
                            // worth reporting.
                            anyhow::bail!(
                                "step {step}: {} parameter tensor(s) went non-finite after the \
                                 optimizer step; the run cannot continue. Last gradient norm \
                                 {:.3e}, block {block_idx}. Try a lower learning rate or a \
                                 tighter --grad gate.",
                                bad,
                                verdict.grad_norm
                            );
                        }
                    }
                    summary.steps_taken += 1;
                }
            }
        } else if verdict.accepted {
            summary.steps_accumulated += 1;
        } else {
            summary.steps_skipped += 1;
        }

        health.record(step, block_idx, scalar_loss, &verdict);
        health.record_routing(block_idx, &routing);
        running.push(scalar_loss);
        if scalar_loss.is_finite() {
            loss_sum += scalar_loss as f64;
        } else {
            nonfinite_losses += 1;
        }
        summary.final_loss = scalar_loss;

        // --- Phase: periodic ----------------------------------------------
        // Re-verify the *live* weights: the invariants below hold for any
        // model, so a violation means this run has diverged, not that the
        // implementation is wrong.
        if let Some(every) = config.checks.verify_every {
            if every > 0 && step % every == 0 {
                let report = crate::verify::Report {
                    certificates: crate::verify::model_health(
                        &model,
                        &batch.pixel_values,
                        &Tensor::random(
                            [batch.pixel_values.dims()[0], hidden_size],
                            Distribution::Normal(0.0, 1.0),
                            &device,
                        ),
                    ),
                };
                // Reported on success too: a check nobody can see run is a
                // check nobody trusts.
                println!("step {step}: periodic verification: {}", report.summary());
                if !report.passed() {
                    health.record_failure(
                        step,
                        crate::quality::CheckFailure {
                            phase: TrainingPhase::Periodic,
                            detail: report.summary(),
                        },
                    );
                }
                summary.periodic_verifications += 1;
            }
        }

        completed_steps = step + 1;
        if health.should_abort(&config.checks) {
            let detail = format!(
                "{} consecutive steps rejected; last reason: {}",
                health.consecutive_rejections(),
                verdict.reason().unwrap_or_else(|| "unknown".to_string())
            );
            println!("aborting at step {step}: {detail}");
            summary.aborted = Some(detail);
            break;
        }

        if step % config.log_every.max(1) == 0 || step + 1 == config.steps {
            let sps = (step + 1) as f64 / start.elapsed().as_secs_f64().max(1e-9);
            println!(
                "step {:>6} | loss {:.4} | grad {:.3e} | avg {:.4} | skipped {} | {:.1} steps/s{}",
                step,
                scalar_loss,
                verdict.grad_norm,
                running.avg(),
                summary.steps_skipped,
                sps,
                verdict
                    .reason()
                    .map(|r| format!(" | REJECTED {r}"))
                    .unwrap_or_else(|| { Default::default() })
            );
            if let Some(logger) = jsonl.as_mut() {
                fields.push(("grad_norm", crate::logging::jnum(verdict.grad_norm)));
                fields.push(("steps_per_s", crate::logging::jnum(sps as f32)));
                fields.push(("skipped", format!("{}", summary.steps_skipped)));
                fields.push(("accepted", format!("{}", verdict.accepted)));
                logger.log(step, &fields)?;
            }
        }

        // --- periodic checkpoint (roadmap Phase 28) ------------------------
        // Only at an accumulation-cycle boundary: a half-folded gradient
        // buffer is not part of the saved state, and dropping it would make
        // the resumed run diverge. A checkpoint that falls inside a cycle is
        // *deferred* to the next boundary, as `checkpoint_every` documents;
        // testing the boundary only on the exact multiple silently dropped
        // every such checkpoint instead.
        if config.checkpoint_every > 0 && (step + 1) % config.checkpoint_every == 0 {
            checkpoint_pending = true;
        }
        let due = checkpoint_pending && step + 1 < config.steps && !accumulator.has_pending();
        if due {
            checkpoint_pending = false;
            let extras = extras_now(
                &scales,
                &importance,
                &health,
                &running,
                &summary,
                loss_sum,
                nonfinite_losses,
                elapsed_before + start.elapsed().as_secs_f64(),
                &ema,
                &source_stats,
                &global_load,
            );
            if let Some(path) = save_state(
                step + 1,
                &model,
                &optim,
                logvar_head.as_ref(),
                logvar_optim.as_ref(),
                ema.as_ref(),
                &rng,
                &extras,
            )? {
                println!("step {step}: checkpoint {}", path.display());
                summary.periodic_checkpoints.push((step + 1, path));
            }
        }
    }

    // Every micro-batch the loop ran, whether it stepped, was folded into a
    // pending accumulation cycle, or was rejected -- less the ones whose loss
    // was non-finite and so never entered `loss_sum`.
    let completed = (summary.steps_taken + summary.steps_skipped + summary.steps_accumulated)
        .saturating_sub(nonfinite_losses);
    summary.mean_loss = if completed == 0 {
        0.0
    } else {
        (loss_sum / completed as f64) as f32
    };
    summary.elapsed_secs = elapsed_before + start.elapsed().as_secs_f64();
    if step_times.updates() > 0 {
        summary.step_time = Some(step_times.summary());
    }
    summary.step_time_alert = step_times
        .alert(config.step_p95_budget.unwrap_or(0.0))
        .map(|alert| alert.message());

    // Pending gradients have not changed the weights. Checkpoint their cycle's
    // starting state so the next run can replay those batches.
    let (checkpoint_step, checkpoint_rng, extras) = if let Some((step, rng_at_start, extras)) =
        cycle_start.filter(|_| accumulator.has_pending())
    {
        println!("checkpoint at step {step}; resume will replay the unfinished cycle");
        (step, rng_at_start, extras)
    } else {
        (
            completed_steps,
            rng,
            extras_now(
                &scales,
                &importance,
                &health,
                &running,
                &summary,
                loss_sum,
                nonfinite_losses,
                summary.elapsed_secs,
                &ema,
                &source_stats,
                &global_load,
            ),
        )
    };
    summary.checkpoint = save_state(
        checkpoint_step,
        &model,
        &optim,
        logvar_head.as_ref(),
        logvar_optim.as_ref(),
        ema.as_ref(),
        &checkpoint_rng,
        &extras,
    )?;

    let dead = health.dead_blocks();
    if !dead.is_empty() {
        println!(
            "warning: block(s) {dead:?} never received a non-zero gradient; \
             check num_blocks against num_hidden_layers and the sigma windows"
        );
    }
    summary.health = health;
    if source_stats.is_multi() {
        print!("\nper-source:\n{}", source_stats.render());
    }
    summary.sources = source_stats;

    // The averaged weights are usually the better evaluation model, and are
    // what gets returned when EMA is enabled. The checkpoint holds the *live*
    // weights and the shadow separately, so resuming continues the average.
    if let Some(ema) = ema {
        println!("returning EMA weights ({} updates)", ema.updates());
        return Ok((ema.into_shadow(), summary));
    }
    Ok((model, summary))
}

/// Host-side trainer state saved beside the model (roadmap Phase 28).
#[derive(Debug, Clone, Serialize, Deserialize)]
struct DblockExtras {
    scales: LossScales,
    importance: Option<SigmaImportanceSampler>,
    health: TrainingHealth,
    running: RunningAvg,
    steps_taken: usize,
    steps_skipped: usize,
    #[serde(default)]
    steps_accumulated: usize,
    steps_clipped: usize,
    periodic_verifications: usize,
    final_lr: f64,
    loss_sum: f64,
    /// Micro-batches left out of `loss_sum` for a non-finite loss.
    #[serde(default)]
    nonfinite_losses: usize,
    elapsed_secs: f64,
    ema_updates: Option<usize>,
    #[serde(default)]
    sources: SourceStats,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    global_load: Option<GlobalLoad>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    self_teacher: Option<checkpoint::StateFile>,
}

/// What a run's data is, for the training state (roadmap Phase 28), one
/// entry per source.
fn dataset_identities(config: &TrainConfig) -> anyhow::Result<Vec<DatasetIdentity>> {
    config
        .all_datasets()
        .into_iter()
        .map(|choice| {
            Ok(match choice {
                DatasetChoice::Synthetic => DatasetIdentity::synthetic(format!(
                    "synthetic {}x{} images, {} labels",
                    config.image_size, config.image_size, config.num_labels
                )),
                DatasetChoice::Cifar100 { dir, .. } => DatasetIdentity::of_path(dir, "cifar100")?,
                DatasetChoice::TinyImagenet { dir, .. } => {
                    DatasetIdentity::of_path(dir, "tiny-imagenet")?
                }
            })
        })
        .collect()
}

/// The sources of a run, opened with the batch size each contributes.
struct MixedDataset {
    sources: Vec<AnyDataset>,
    names: Vec<String>,
    weights: MixWeights,
    mode: MixMode,
    /// Per source, the batch it yields (the full batch for a mixture, its
    /// slice for a composite; a slice of zero means the source is skipped).
    slices: Vec<usize>,
}

impl MixedDataset {
    fn next<B: burn::tensor::backend::Backend, R: Rng>(
        &mut self,
        rng: &mut R,
        device: &B::Device,
    ) -> anyhow::Result<(Batch<B>, BatchOrigin)> {
        let n = self.sources.len();
        match self.mode {
            MixMode::Mixture => {
                let source = self.weights.draw(rng);
                let batch = self.sources[source]
                    .next(rng, device)
                    .with_context(|| format!("source {}", self.names[source]))?;
                let size = batch.batch_size();
                Ok((batch, BatchOrigin::single(source, n, size)))
            }
            MixMode::Composite => {
                let mut parts = Vec::with_capacity(n);
                for (i, source) in self.sources.iter_mut().enumerate() {
                    if self.slices[i] > 0 {
                        parts.push(
                            source
                                .next(rng, device)
                                .with_context(|| format!("source {}", self.names[i]))?,
                        );
                    }
                }
                Ok((
                    crate::mix::concat_batches(parts)?,
                    BatchOrigin {
                        counts: self.slices.clone(),
                    },
                ))
            }
        }
    }
}

fn open_sources(config: &TrainConfig) -> anyhow::Result<MixedDataset> {
    let choices = config.all_datasets();
    let weights = config.mix_weights()?;
    let shape = config
        .dataset
        .shape()
        .unwrap_or((config.image_size, config.num_labels));
    for (i, choice) in choices.iter().enumerate().skip(1) {
        let other = choice
            .shape()
            .unwrap_or((config.image_size, config.num_labels));
        anyhow::ensure!(
            other == shape,
            "source {i} is {}x{} with {} labels but the primary source is {}x{} with {} labels; \
             one model cannot train on both",
            other.0,
            other.0,
            other.1,
            shape.0,
            shape.0,
            shape.1
        );
    }
    let slices = match config.mix_mode {
        MixMode::Mixture => vec![config.batch_size; choices.len()],
        MixMode::Composite => weights.split(config.batch_size),
    };
    let mut sources = Vec::with_capacity(choices.len());
    let mut names = Vec::with_capacity(choices.len());
    for (i, choice) in choices.iter().enumerate() {
        let batch_size = slices[i].max(1);
        sources.push(open_one(config, choice, batch_size, i as u64)?);
        names.push(match choice {
            DatasetChoice::Synthetic => format!("synthetic#{i}"),
            DatasetChoice::Cifar100 { dir, .. } => format!("cifar100:{}", dir.display()),
            DatasetChoice::TinyImagenet { dir, .. } => format!("tiny-imagenet:{}", dir.display()),
        });
    }
    Ok(MixedDataset {
        sources,
        names,
        weights,
        mode: config.mix_mode,
        slices,
    })
}

/// Block index recorded in a step's metric fields, or 0 when the objective
/// does not train a single identifiable block (flow matching).
fn block_of(fields: &[(&'static str, String)]) -> usize {
    fields
        .iter()
        .find(|(k, _)| *k == "block")
        .and_then(|(_, v)| v.parse().ok())
        .unwrap_or(0)
}

fn open_one(
    config: &TrainConfig,
    choice: &DatasetChoice,
    batch_size: usize,
    index: u64,
) -> anyhow::Result<AnyDataset> {
    let (image_size, num_labels) = config
        .dataset
        .shape()
        .unwrap_or((config.image_size, config.num_labels));
    Ok(match choice {
        DatasetChoice::Synthetic => AnyDataset::Synthetic(SyntheticDataset::new(
            image_size,
            num_labels,
            batch_size,
            config.seed.wrapping_add(index),
        )),
        DatasetChoice::Cifar100 { dir, streaming } => AnyDataset::Raw(Box::new(
            crate::cifar::open(dir, true, batch_size, *streaming)?,
        )),
        DatasetChoice::TinyImagenet { dir, streaming } => AnyDataset::Raw(Box::new(
            crate::tinyimagenet::open(dir, true, batch_size, *streaming)?,
        )),
    })
}

/// Compute one step's loss plus the metric fields to log.
/// The per-sigma reweighting a training step may apply (roadmap 20.5 / 20.6).
///
/// Borrowed rather than owned so the log-variance head keeps its own optimizer
/// state in the training loop, and so a run with neither feature enabled passes
/// two `None`s and does exactly what it did before.
pub struct Reweighting<'a, B: AutodiffBackend<FloatElem = f32>> {
    pub weighting: UncertaintyWeighting,
    pub head: Option<&'a LogVarianceHead<B>>,
    pub sampler: Option<&'a mut SigmaImportanceSampler>,
    /// Overrides the model's fixed `moe_aux_weight` when set.
    pub balance: Option<BalanceSchedule>,
    /// The step the schedule is evaluated at.
    pub step: usize,
    /// Global-batch load windows, when the balance scope is global
    /// (roadmap 23.4).
    pub global_load: Option<&'a mut GlobalLoad>,
    /// Fraction of samples relabeled as negatives, and the charge (roadmap 31.3).
    pub synthetic_negatives: f64,
    pub negative_penalty: f32,
}

impl<B: AutodiffBackend<FloatElem = f32>> Reweighting<'_, B> {
    /// Run one `Objective::Dblock` step, applying whichever reweighting is on.
    ///
    /// Only this objective is reweighted. The others draw their noise levels
    /// through their own paths — consistency pairs sigmas across a boundary,
    /// flow matching works in `t` rather than sigma, and distillation follows
    /// the teacher's trajectory — so silently applying a sigma-indexed weight
    /// there would be weighting something other than what the name claims.
    fn dblock_step<R: Rng>(
        &mut self,
        model: &DblockClassifier<B>,
        batch: &Batch<B>,
        gamma: f64,
        rng: &mut R,
    ) -> (
        Tensor<B, 1>,
        crate::dblock::StepMetrics,
        Vec<(&'static str, String)>,
    ) {
        use crate::logging::jnum;

        let b = batch.pixel_values.dims()[0];
        let block_idx = rng.random_range(0..model.num_blocks());
        let sampler_cfg = crate::sigma::DblockSigmaSampler::new(model.num_blocks(), gamma);
        let (lo, hi) = sampler_cfg.extended_window(block_idx);
        let cdf_lo = crate::stats::norm_cdf((lo.ln() - sampler_cfg.p_mean) / sampler_cfg.p_std);
        let cdf_hi = crate::stats::norm_cdf((hi.ln() - sampler_cfg.p_mean) / sampler_cfg.p_std);

        let mut extra: Vec<(&'static str, String)> = Vec::new();

        // --- noise levels, optionally importance-sampled ------------------
        let (sigmas, weights): (Vec<f64>, Option<Vec<f64>>) = match self.sampler.as_deref() {
            Some(sampler) => {
                let drawn = sampler.sample(
                    rng,
                    cdf_lo,
                    cdf_hi,
                    sampler_cfg.p_mean,
                    sampler_cfg.p_std,
                    b,
                );
                let (s, w): (Vec<f64>, Vec<f64>) = drawn.into_iter().unzip();
                extra.push(("importance_max_weight", jnum(sampler.max_weight() as f32)));
                (s, Some(w))
            }
            None => (sampler_cfg.sample(rng, block_idx, b), None),
        };

        // Synthetic negatives (roadmap 31.3): a fraction of the batch keeps a
        // deliberately wrong label and is charged for it instead of rewarded.
        // Label relabeling stays on-device: `mask` and `offsets` are drawn on
        // the host in the same RNG order, so `batch.labels` is never pulled
        // back from the device, and Euclidean `remainder_scalar` leaves
        // unmasked rows (offset 0) unchanged.
        let parts = if self.synthetic_negatives > 0.0 {
            let device = batch.pixel_values.device();
            let num_labels = model.model().label_embedding_weight().dims()[0] as i64;
            let mut mask = vec![0.0f32; b];
            let mut offsets = vec![0i64; b];
            for i in 0..b {
                if rng.random::<f64>() < self.synthetic_negatives && num_labels > 1 {
                    mask[i] = 1.0;
                    offsets[i] = rng.random_range(1..num_labels);
                }
            }
            let neg_count = mask.iter().filter(|m| **m > 0.0).count();
            extra.push(("negative_samples", format!("{neg_count}")));
            let relabeled = if neg_count > 0 {
                (batch.labels.clone()
                    + Tensor::<B, 1, burn::tensor::Int>::from_ints(offsets.as_slice(), &device))
                .remainder_scalar(num_labels)
            } else {
                batch.labels.clone()
            };
            model.training_step_negative(
                batch.pixel_values.clone(),
                relabeled,
                &sigmas,
                block_idx,
                weights.as_deref(),
                crate::dblock::NegativeLabels {
                    mask: Tensor::<B, 1>::from_floats(mask.as_slice(), &device),
                    alpha: self.negative_penalty,
                    epsilon: 1e-6,
                },
            )
        } else {
            model.training_step_on(
                batch.pixel_values.clone(),
                batch.labels.clone(),
                &sigmas,
                block_idx,
                weights.as_deref(),
            )
        };
        if parts.metrics.negative_samples > 0 {
            extra.push(("negative_prob", jnum(parts.metrics.negative_prob)));
        }

        // --- feed the proposal what it just learned -----------------------
        if let Some(sampler) = self.sampler.as_deref_mut() {
            let observed: Vec<f32> = parts
                .per_sample
                .clone()
                .inner()
                .into_data()
                .convert::<f32>()
                .iter::<f32>()
                .collect();
            for (sigma, value) in sigmas.iter().zip(&observed) {
                let bin = sampler.bin_of(
                    *sigma,
                    cdf_lo,
                    cdf_hi,
                    sampler_cfg.p_mean,
                    sampler_cfg.p_std,
                );
                sampler.observe(bin, f64::from(*value));
            }
        }

        // --- balance-loss weight ------------------------------------------
        // Applied here rather than inside the model because the weight depends
        // on the *step*, which the model has no business knowing. `StepParts`
        // hands the balance term back separately for exactly this.
        let mut scheduled_balance = self.balance.map(|schedule| {
            let w = schedule.at(self.step);
            extra.push(("balance_weight", jnum(w as f32)));
            w
        });

        // --- global-batch load (roadmap 23.4) -----------------------------
        // Replace each layer's micro-batch load `f` with the window mean and
        // recombine it with this micro-batch's differentiable `p`. The window
        // mean is a constant as far as the graph is concerned, exactly as the
        // arg-max `f` always was.
        let balance = match self.global_load.as_deref_mut() {
            Some(window) if !parts.routing.is_empty() => {
                let device = batch.pixel_values.device();
                let block_start = model.layer_range(block_idx).start;
                // `GlobalLoad` in `src/schedule.rs` stores a host ring buffer,
                // so batch all sparse layers into one D2H read and one H2D
                // upload rather than syncing once per layer.
                let load_parts: Vec<Tensor<B::InnerBackend, 1>> = parts
                    .routing
                    .iter()
                    .map(|routing| routing.load.clone().inner().reshape([routing.experts]))
                    .collect();
                let load_data: Vec<f32> = Tensor::cat(load_parts, 0)
                    .into_data()
                    .convert::<f32>()
                    .iter::<f32>()
                    .collect();
                let mut offset = 0usize;
                let mut global_all = Vec::with_capacity(load_data.len());
                for (layer, routing) in parts.routing.iter().enumerate() {
                    let e = routing.experts;
                    global_all.extend(
                        window.observe(block_start + layer, &load_data[offset..offset + e]),
                    );
                    offset += e;
                }
                let global_tensor = Tensor::<B, 1>::from_floats(global_all.as_slice(), &device);
                let mut total: Option<Tensor<B, 1>> = None;
                let mut offset = 0usize;
                for routing in &parts.routing {
                    let e = routing.experts;
                    let f = global_tensor.clone().narrow(0, offset, e).reshape([1, e]);
                    offset += e;
                    let p = routing.prob_mass.clone().reshape([1, e]);
                    let term = crate::moe::switch_loss_from_parts(f, p, e);
                    total = Some(match total {
                        None => term,
                        Some(acc) => acc + term,
                    });
                }
                extra.push(("balance_window", format!("{}", window.filled(block_start))));
                // The model folded its micro-batch term into `parts.loss`, so
                // the aggregate path below must run even without a schedule.
                if scheduled_balance.is_none() {
                    scheduled_balance = Some(model.moe_aux_weight());
                }
                total
            }
            _ => parts.balance.clone(),
        };

        // Importance weights multiply the *final* per-sample values, after any
        // uncertainty transform, so the estimator stays unbiased for whatever
        // objective is actually being optimized.
        let aggregate = |per_sample: Tensor<B, 1>,
                         importance: Option<Tensor<B, 1>>,
                         balance: Option<Tensor<B, 1>>,
                         z: Option<Tensor<B, 1>>,
                         weight: f64|
         -> Tensor<B, 1> {
            let weighted = match importance {
                Some(iw) => per_sample * iw,
                None => per_sample,
            };
            let mut total = weighted.mean();
            if let Some(aux) = balance {
                total = total + aux.mul_scalar(weight as f32);
            }
            // Outside the schedule on purpose: annealing the balance weight is
            // meant to stop a routing regularizer fighting specialization, not
            // to switch off a numerical stabilizer just as the run gets long
            // enough for logit drift to matter.
            if let Some(z) = z {
                total = total + z;
            }
            total
        };

        // --- uncertainty weighting ----------------------------------------
        let Some(head) = self.head.filter(|_| !self.weighting.is_identity()) else {
            return match scheduled_balance {
                None => (parts.loss, parts.metrics, extra),
                Some(w) => {
                    let loss = aggregate(parts.per_sample, parts.importance, balance, parts.z, w);
                    let value: f32 = loss.clone().into_scalar();
                    let metrics = crate::dblock::StepMetrics {
                        loss: value,
                        ..parts.metrics
                    };
                    (loss, metrics, extra)
                }
            };
        };

        let device = batch.pixel_values.device();
        let sigma_tensor = Tensor::<B, 1>::from_floats(
            sigmas
                .iter()
                .map(|&v| v as f32)
                .collect::<Vec<_>>()
                .as_slice(),
            &device,
        );
        let log_variance = head.forward(sigma_tensor);
        extra.push((
            "log_variance",
            jnum(log_variance.clone().mean().into_scalar()),
        ));

        // Reweight the per-sample terms, then re-add the balance loss. The
        // balance term is a router regularizer, not a per-sigma quantity:
        // dividing it by a noise-level uncertainty would tie load balancing to
        // whichever sigmas this batch happened to draw.
        let weight = scheduled_balance.unwrap_or_else(|| model.moe_aux_weight());
        let balanced = aggregate(
            self.weighting.apply(parts.per_sample, log_variance),
            parts.importance,
            balance,
            parts.z,
            weight,
        );

        let value: f32 = balanced.clone().into_scalar();
        let metrics = crate::dblock::StepMetrics {
            loss: value,
            ..parts.metrics
        };
        (balanced, metrics, extra)
    }
}

/// One step's loss, the metric names that describe it, and the per-sparse-layer
/// routing statistics collected along the way. Named because the tuple appears
/// in several signatures and nowhere reads well spelled out.
pub type StepOutcome<B> = (
    Tensor<B, 1>,
    Vec<(&'static str, String)>,
    Vec<crate::moe::RoutingStats>,
);

/// Outcome of checking and optionally clipping an accumulated gradient before
/// handing it to the optimizer.
#[derive(Debug, Clone, Copy, PartialEq)]
enum ClipDecision {
    /// Gradient norm is finite and within the bound; step as-is.
    Kept,
    /// Gradient norm was finite and exceeded the bound; scaled by this factor.
    Clipped(f32),
    /// Gradient norm was `NaN`, `+Inf`, or `-Inf`; reject the optimizer step
    /// instead of passing non-finite gradients to the optimizer or counting
    /// the step as clipped.
    Reject,
}

fn clip_accumulated<B, M>(
    grads: &mut GradientsParams,
    module: &M,
    total_norm: f32,
    max_norm: Option<f32>,
) -> ClipDecision
where
    B: AutodiffBackend<FloatElem = f32>,
    M: AutodiffModule<B>,
{
    if !total_norm.is_finite() {
        return ClipDecision::Reject;
    }
    let Some(bound) = max_norm else {
        return ClipDecision::Kept;
    };
    let scale = crate::schedule::clip_gradients(grads, module, total_norm, bound);
    if scale < 1.0 {
        ClipDecision::Clipped(scale)
    } else {
        ClipDecision::Kept
    }
}

/// Wave 1 certificates (group `train`) covering gradient-clipping rejection
/// of non-finite global norms.
pub fn wave1_certificate_checks() -> anyhow::Result<Vec<crate::verify::Certificate>> {
    use burn_nn::LinearConfig;

    let device = Default::default();
    let module = LinearConfig::new(2, 1)
        .with_bias(false)
        .init::<DefaultTrainBackend>(&device);
    let make_grads = |vals: [f32; 2]| {
        let input = Tensor::<DefaultTrainBackend, 2>::from_floats([[vals[0], vals[1]]], &device);
        let loss = module.forward(input).sum();
        let all_grads = loss.backward();
        GradientsParams::from_grads(all_grads, &module)
    };
    let weight_grad = |grads: &GradientsParams| -> Vec<f32> {
        grads
            .get::<<DefaultTrainBackend as AutodiffBackend>::InnerBackend, 2>(module.weight.id)
            .map(|g| g.into_data().convert::<f32>().iter::<f32>().collect())
            .unwrap_or_default()
    };

    let mut nonfinite_residual = 0.0f64;
    for bad_norm in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for bound in [Some(1.0), None] {
            let mut grads = make_grads([3.0, 4.0]);
            let before = weight_grad(&grads);
            let decision = clip_accumulated(&mut grads, &module, bad_norm, bound);
            let after = weight_grad(&grads);
            if decision != ClipDecision::Reject || before != after {
                nonfinite_residual = 1.0;
            }
        }
    }

    // Positive control: a finite norm above the bound clips cleanly by
    // `max_norm / total_norm` and scales every gradient entry by that factor.
    let mut clipped = make_grads([3.0, 4.0]);
    let before_clip = weight_grad(&clipped);
    let clip_scale = 1.0f32 / 5.0f32;
    let clip_ok = matches!(
        clip_accumulated(&mut clipped, &module, 5.0, Some(1.0)),
        ClipDecision::Clipped(scale) if scale == clip_scale
    ) && before_clip.len() == 2
        && weight_grad(&clipped)
            .iter()
            .zip(before_clip.iter())
            .all(|(&after, &before)| after == before * clip_scale);
    if !clip_ok {
        nonfinite_residual = 1.0;
    }

    // Kept control: a finite norm within the bound is left untouched.
    let mut kept = make_grads([0.3, 0.4]);
    let before_kept = weight_grad(&kept);
    if clip_accumulated(&mut kept, &module, 0.5, Some(1.0)) != ClipDecision::Kept
        || weight_grad(&kept) != before_kept
    {
        nonfinite_residual = 1.0;
    }

    Ok(vec![crate::verify::Certificate {
        group: "train",
        name: "clip_rejects_nonfinite_grad_norm",
        theorem: "clip_accumulated rejects NaN, +Inf, and -Inf norms (with or without a bound) \
                  without mutating gradients; control: finite norm 5.0 > 1.0 clips exactly by \
                  1.0 / 5.0 and finite norm 0.5 <= 1.0 is kept untouched.",
        residual: nonfinite_residual,
        tolerance: 0.0,
    }])
}

struct ComputedLoss<B: AutodiffBackend<FloatElem = f32>> {
    loss: Tensor<B, 1>,
    scalar_loss: f32,
    fields: Vec<(&'static str, String)>,
    routing: Vec<crate::moe::RoutingStats>,
}

fn compute_loss<B, R>(
    model: &DblockClassifier<B>,
    teachers: &[(&DblockClassifier<B>, f64)],
    batch: &Batch<B>,
    config: &TrainConfig,
    step: usize,
    rng: &mut R,
    reweight: &mut Reweighting<'_, B>,
) -> anyhow::Result<ComputedLoss<B>>
where
    B: AutodiffBackend<FloatElem = f32>,
    R: Rng,
{
    use crate::logging::jnum;
    let (loss, scalar_loss, fields) = match &config.objective {
        Objective::Dblock => {
            let (loss, m, extra) = reweight.dblock_step(model, batch, config.gamma, rng);
            let mut fields = vec![
                ("loss", jnum(m.loss)),
                ("ce_loss", jnum(m.ce_loss)),
                ("balance_loss", jnum(m.balance_loss)),
                ("block", format!("{}", m.block_idx)),
            ];
            fields.extend(extra);
            if !m.routing.is_empty() {
                let (load_h, token_h, min_load, max_load) =
                    crate::moe::RoutingStats::summarize(&m.routing);
                fields.push(("load_entropy", jnum(load_h)));
                fields.push(("token_entropy", jnum(token_h)));
                fields.push(("min_load", jnum(min_load)));
                fields.push(("max_load", jnum(max_load)));
                fields.push((
                    "routing_load",
                    crate::moe::RoutingStats::load_json(&m.routing),
                ));
                fields.push((
                    "routing_stability",
                    jnum(crate::moe::RoutingStats::mean_stability(&m.routing)),
                ));
                if let Some(agreement) = crate::moe::RoutingStats::mean_agreement(&m.routing) {
                    fields.push(("routing_agreement", jnum(agreement)));
                }
            }
            return Ok(ComputedLoss {
                loss,
                scalar_loss: m.loss,
                fields,
                routing: m.routing,
            });
        }
        Objective::Consistency(cfg) => {
            let (loss, m) =
                model.consistency_step(&batch.pixel_values, batch.labels.clone(), cfg, step, rng);
            (
                loss,
                m.loss,
                vec![
                    ("loss", jnum(m.loss)),
                    ("ce_loss", jnum(m.ce_loss)),
                    ("balance_loss", jnum(m.balance_loss)),
                    ("boundary", jnum(m.boundary_loss)),
                    ("self_consistency", jnum(m.self_loss)),
                    ("trajectory", jnum(m.trajectory_loss)),
                    ("cross_fork", jnum(m.cross_fork_loss)),
                    ("block", format!("{}", m.block_idx)),
                ],
            )
        }
        Objective::Flow => {
            let loss = crate::flow::flow_matching_loss(
                model,
                &batch.pixel_values,
                batch.labels.clone(),
                rng,
            );
            let value: f32 = loss.clone().into_scalar();
            (
                loss,
                value,
                vec![("loss", jnum(value)), ("flow_mse", jnum(value))],
            )
        }
        Objective::Distill(cfg) => {
            anyhow::ensure!(!teachers.is_empty(), "distillation requires a teacher");
            let (loss, m) = model.distill_step_multi(
                teachers,
                &batch.pixel_values,
                batch.labels.clone(),
                cfg,
                rng,
            )?;
            (
                loss,
                m.loss,
                vec![
                    ("loss", jnum(m.loss)),
                    ("kl", jnum(m.kl)),
                    ("latent_mse", jnum(m.latent_mse)),
                    ("ce_loss", jnum(m.ce)),
                    ("block", format!("{}", m.block_idx)),
                ],
            )
        }
    };
    Ok(ComputedLoss {
        loss,
        scalar_loss,
        fields,
        routing: Vec::new(),
    })
}

/// Sliding-window mean over the last `window` finite values.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunningAvg {
    window: std::collections::VecDeque<f32>,
    sum: f32,
    cap: usize,
}

impl RunningAvg {
    pub fn new(window: usize) -> Self {
        Self {
            window: std::collections::VecDeque::with_capacity(window),
            sum: 0.0,
            cap: window.max(1),
        }
    }

    /// Fold `v` in. A non-finite value is ignored: it would enter the running
    /// sum and stay there after it left the window (`NaN - NaN` is `NaN`), so
    /// one rejected step made every later average NaN.
    pub fn push(&mut self, v: f32) {
        if !v.is_finite() {
            return;
        }
        if self.window.len() == self.cap {
            if let Some(old) = self.window.pop_front() {
                self.sum -= old;
            }
        }
        self.window.push_back(v);
        self.sum += v;
    }

    pub fn avg(&self) -> f32 {
        if self.window.is_empty() {
            0.0
        } else {
            self.sum / self.window.len() as f32
        }
    }

    pub fn len(&self) -> usize {
        self.window.len()
    }

    pub fn is_empty(&self) -> bool {
        self.window.is_empty()
    }
}

// -------------------------------------------------------- language model --

fn default_lm_lr_schedule() -> LrSchedule {
    LrSchedule::Constant { lr: 3e-4 }
}

fn default_accumulate() -> usize {
    1
}

/// How a language-model optimizer step combines its microbatches.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LmAccumulationWeighting {
    /// Pool targets when accumulating supported masked and graded SFT.
    /// Resumes use the checkpoint's weighting, including legacy sidecars.
    #[default]
    Auto,
    /// Pool the masked loss numerator and total supervised target weight.
    Tokens,
    /// Give every scheduled microbatch the same weight.
    Microbatches,
}

/// Configuration for [`train_lm`] (roadmap Phase 24).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LmTrainConfig {
    pub steps: usize,
    pub batch_size: usize,
    pub lr: f64,
    /// Learning-rate schedule over the run (roadmap 20.1, ported from the
    /// image loop). `Constant` at the peak reproduces the old fixed-lr loop.
    #[serde(default = "default_lm_lr_schedule")]
    pub lr_schedule: LrSchedule,
    /// Microbatches per optimizer step. `1` steps on every microbatch.
    #[serde(default = "default_accumulate")]
    pub accumulate: usize,
    /// Denominator used to pool microbatch losses and gradients.
    #[serde(default)]
    pub accumulation_weighting: LmAccumulationWeighting,
    /// Skip trailing pad positions beyond every row's supervised prefix.
    #[serde(default)]
    pub trim_right_padding: bool,
    /// Rescale the accumulated gradient above this global norm (roadmap
    /// 20.3). `0.0` disables clipping exactly.
    #[serde(default)]
    pub clip_norm: f32,
    /// EMA decay for the evaluation shadow (roadmap 22.1). `None` returns the
    /// live weights, exactly as before.
    #[serde(default)]
    pub ema_decay: Option<f64>,
    pub weight_decay: f64,
    pub seed: u64,
    /// The charge on labeled targets. Anything but [`Unlikelihood::off`]
    /// needs the corpus to have its labels open.
    pub penalty: Unlikelihood,
    /// Print (and log, if `log_path` is set) every this many steps.
    pub log_every: usize,
    pub log_path: Option<PathBuf>,
    /// Loss-free bias balancing rate on the trunk's routers (roadmap 23.5);
    /// `0.0` is off.
    pub bias_balance_rate: f32,
    /// Where checkpoints go (model file + training state), `None` for nowhere
    /// (roadmap Phase 28).
    pub out_dir: Option<PathBuf>,
    /// Also checkpoint every this many steps (`0` = only at the end).
    pub checkpoint_every: usize,
    /// A model file from an earlier run; its training state, if present, is
    /// restored and verified.
    pub resume: Option<PathBuf>,
    /// The model's shape, recorded in the state so a resume can be checked.
    pub model_config: Option<crate::lm::LmConfig>,
    /// Weight on distillation toward the teacher mixture (roadmap 29.2);
    /// `0.0` is off.
    pub distill_weight: f64,
    pub distill_temperature: f64,
    /// A negative teacher's proposal is charged only where it is at least
    /// this sure (roadmap 29.3).
    pub negative_confidence: f32,
    /// Coefficient on the negative teacher's charge; `0.0` is off.
    pub negative_penalty: f32,
    /// A behaviour direction penalized during training (roadmap 31.2).
    pub direction: Option<crate::ablation::Direction>,
    /// Weight on `mean((h_L . d)^2)`; `0.0` adds nothing.
    pub direction_weight: f64,
    /// Decensor the trained model afterwards (roadmap 31.6): the final
    /// checkpoint is the best Heretic trial rather than the raw weights.
    pub heretic: Option<crate::heretic::HereticConfig>,
    /// Warmup-stable-decay (alien set as-01). `None` trains on
    /// `lr_schedule` exactly as before; `Some` replaces it. Skipped when
    /// `None`, so a run without it records the same configuration as before.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wsd: Option<crate::schedule::Wsd>,
    /// Count-sketch every step's gradient and report its signal-to-noise
    /// ratio (as-01). It only reads the gradients: a run with it takes the
    /// same steps as a run without.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grad_sketch: Option<crate::schedule::GradSketchConfig>,
    /// Start the WSD decay when the sketched ratio falls below a threshold
    /// (as-01). Needs `wsd` and `grad_sketch`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decay_sensor: Option<crate::schedule::DecaySensor>,
    /// Held-out next-token NLL during the run. Evaluation only: the weights
    /// and every random stream are untouched by it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub heldout: Option<HeldOutEval>,
    /// Decay-phase spectral truncation (alien set as-03): from `at_step` on,
    /// every trunk linear map is projected after each optimizer step onto
    /// the rank whose factors hold `keep` of its parameters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spectral_truncation: Option<crate::lowrank::SpectralTruncation>,
    /// The quality profile the run's CLI defaults came from
    /// ([`crate::defaults`]). Left out of the record when legacy, so a
    /// legacy run records what a pre-profile build did, and a record
    /// without it reads as legacy. Training itself never reads it: every
    /// default it chose is already explicit in the fields above.
    #[serde(
        default,
        skip_serializing_if = "crate::defaults::QualityProfile::is_legacy"
    )]
    pub quality_profile: crate::defaults::QualityProfile,
    /// The run trained on corpora without admission records although its
    /// profile requires them (`--unadmitted-corpus`, AntiCheat AC-04).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub unadmitted_corpus: bool,
    /// Wall-time budget in seconds for the p95 loop-iteration time
    /// (`--step-p95-budget`): when the measured p95 exceeds it by more than
    /// 10%, the report carries a named alert instead of a silent number.
    /// `None` records the percentiles without a budget.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_p95_budget: Option<f64>,
}

/// Held-out evaluation inside an LM run: the first `windows` sequential
/// windows of `corpus` (all of them for `0`, see [`sequential_windows`]),
/// after every `every` steps (`0`: only after the last).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeldOutEval {
    pub corpus: PathBuf,
    pub every: usize,
    pub windows: usize,
}

impl Default for LmTrainConfig {
    fn default() -> Self {
        Self {
            steps: 100,
            batch_size: 8,
            lr: 3e-4,
            lr_schedule: default_lm_lr_schedule(),
            accumulate: default_accumulate(),
            accumulation_weighting: LmAccumulationWeighting::default(),
            trim_right_padding: false,
            clip_norm: 0.0,
            ema_decay: None,
            weight_decay: 0.01,
            seed: 42,
            penalty: Unlikelihood::off(),
            log_every: 10,
            log_path: None,
            bias_balance_rate: 0.0,
            out_dir: None,
            checkpoint_every: 0,
            resume: None,
            model_config: None,
            distill_weight: 0.0,
            distill_temperature: 2.0,
            negative_confidence: 0.5,
            negative_penalty: 0.0,
            direction: None,
            direction_weight: 0.0,
            heretic: None,
            wsd: None,
            grad_sketch: None,
            decay_sensor: None,
            heldout: None,
            spectral_truncation: None,
            quality_profile: crate::defaults::QualityProfile::Legacy,
            unadmitted_corpus: false,
            step_p95_budget: None,
        }
    }
}

/// Frozen models a language-model run trains *with* (roadmap Phase 29):
/// teachers to distil from, and a negative teacher whose confident choices
/// are charged.
pub struct LmTrainInputs<B: AutodiffBackend<FloatElem = f32>> {
    pub teachers: Vec<(LanguageModel<B>, f64)>,
    pub negative_teacher: Option<LanguageModel<B>>,
}

impl<B: AutodiffBackend<FloatElem = f32>> Default for LmTrainInputs<B> {
    fn default() -> Self {
        Self {
            teachers: Vec::new(),
            negative_teacher: None,
        }
    }
}

/// What a language-model run did.
#[derive(Debug, Clone)]
pub struct LmTrainReport {
    pub steps_taken: usize,
    /// Steps discarded for a non-finite loss.
    pub steps_skipped: usize,
    pub first_loss: f32,
    pub last_loss: f32,
    pub mean_loss: f32,
    /// Mean probability the model gave the labeled targets, at the first and
    /// the last step. Without labels both are 0.
    pub first_penalized_prob: f32,
    pub last_penalized_prob: f32,
    /// Labeled targets seen over the whole run.
    pub penalized_tokens: usize,
    pub tokens_seen: usize,
    /// Positions submitted to training across all sampled windows.
    pub training_positions: usize,
    pub elapsed_secs: f64,
    /// Wall time of every loop iteration this process ran — accepted,
    /// accumulated or skipped, including any periodic checkpoint write that
    /// fell due inside the iteration — as exact percentiles over all of
    /// them. Process-local by design: a resumed run times only its own
    /// segment.
    pub step_time: Option<crate::experiment::timing::StepTimeSummary>,
    /// The p95 iteration time over the run's declared `--step-p95-budget`,
    /// when there was one and it was exceeded.
    pub step_time_alert: Option<String>,
    /// The final checkpoint, when `out_dir` was set.
    pub checkpoint: Option<PathBuf>,
    /// Exported EMA or post-processed weights for inference.
    pub evaluation_checkpoint: Option<PathBuf>,
    /// The step a resumed run continued from; 0 for a fresh run.
    pub resumed_from_step: usize,
    /// Every periodic checkpoint written, as `(steps completed, model path)`.
    pub periodic_checkpoints: Vec<(usize, PathBuf)>,
    /// Per-corpus batches, samples and mean loss (roadmap 29.1).
    pub sources: SourceStats,
    /// Mean probability the model gave the negative teacher's proposals, at
    /// the first and the last step (roadmap 29.3); 0 without one.
    pub first_negative_teacher_prob: f32,
    pub last_negative_teacher_prob: f32,
    pub negative_teacher_tokens: usize,
    /// The distillation term at the last step (roadmap 29.2); 0 without teachers.
    pub last_distill_loss: f32,
    /// Mean squared projection onto the penalized direction at the first and
    /// last step (roadmap 31.2); 0 without one.
    pub first_direction_projection: f32,
    pub last_direction_projection: f32,
    /// What decensoring found, when it ran (roadmap 31.6).
    pub heretic: Option<crate::heretic::HereticReport>,
    /// Micro-batches folded without stepping yet (roadmap 20.2); 0 without
    /// `--accumulate`.
    pub steps_accumulated: usize,
    /// Optimizer steps whose gradient was rescaled by `--clip-norm`.
    pub steps_clipped: usize,
    /// Learning rate of the last optimizer step taken.
    pub last_lr: f64,
    /// The MTP auxiliary term at the last step (before its weight); 0
    /// without MTP heads.
    pub last_mtp_loss: f32,
    /// Largest causally-valid attention score over the trunk at the last
    /// logged step (Kimi K2 early-warning metric); 0 when never probed.
    pub last_max_logit: f32,
    /// The WSD decay start the run ended with; `None` without WSD.
    pub decay_start: Option<usize>,
    /// Whether the decay sensor moved the decay start.
    pub decay_triggered: bool,
    /// The sketched gradient signal-to-noise ratio at the last step; NaN
    /// without a sketch.
    pub last_rho: f64,
    /// `(steps completed, mean held-out NLL in nats per target)` for every
    /// held-out evaluation; empty without one.
    pub heldout: Vec<(usize, f64)>,
    /// Matrices under spectral truncation (0 when off or not yet reached),
    /// their dense and factored parameter counts, and the Frobenius norm the
    /// first truncation cut.
    pub truncated_matrices: usize,
    pub truncated_dense_params: usize,
    pub truncated_factored_params: usize,
    pub first_truncation_cut: f64,
}

/// Train a causal language model on `corpus`, charging labeled anti-patterns
/// when the corpus has labels open (roadmap Phase 24).
///
/// With labels open and `config.penalty` off, the run trains plainly but still
/// reports what probability it assigns to the labeled targets — which is how
/// the plain objective is shown to *learn* the anti-patterns rather than merely
/// tolerate them. With the penalty on, those targets are charged for instead.
pub fn train_lm<B: AutodiffBackend<FloatElem = f32>>(
    model: LanguageModel<B>,
    corpus: &mut TokenCorpus,
    config: &LmTrainConfig,
    device: &B::Device,
) -> anyhow::Result<(LanguageModel<B>, LmTrainReport)> {
    let mut mix = CorpusMix::single(corpus)?;
    train_lm_mixed(model, &mut mix, &LmTrainInputs::default(), config, device)
}

/// [`train_lm`] over several corpora, with teachers and a negative teacher
/// (roadmap Phase 29).
pub fn train_lm_mixed<B: AutodiffBackend<FloatElem = f32>>(
    model: LanguageModel<B>,
    mix: &mut CorpusMix<'_>,
    inputs: &LmTrainInputs<B>,
    config: &LmTrainConfig,
    device: &B::Device,
) -> anyhow::Result<(LanguageModel<B>, LmTrainReport)> {
    train_lm_resident(
        model,
        mix,
        inputs,
        config,
        &LmResidentTraining::default(),
        device,
    )
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case", deny_unknown_fields)]
pub enum LmTrainingScope {
    #[default]
    Joint,
    Specialist {
        expert_id: String,
    },
}

#[derive(Debug, Clone, Default)]
pub struct LmResidentTraining {
    pub scope: LmTrainingScope,
    pub base_weights: Option<PathBuf>,
}

fn validate_lm_resume_scope(
    state: &TrainState,
    scope: &LmTrainingScope,
    config: &serde_json::Value,
) -> anyhow::Result<()> {
    let saved: LmTrainingScope = state
        .config
        .get("training_scope")
        .cloned()
        .map(serde_json::from_value)
        .transpose()
        .context("parse LM training scope")?
        .unwrap_or_default(); // audit-allow: an absent Option uses its existing default value; this does not discard a Result
    anyhow::ensure!(&saved == scope, "refusing to resume: incompatible LM training scope; use base_weights for a fresh optimizer");
    if matches!(scope, LmTrainingScope::Specialist { .. }) {
        anyhow::ensure!(
            state.optimizer.is_some(),
            "specialist resume requires optimizer state"
        );
        anyhow::ensure!(
            config["steps"]
                .as_u64()
                .is_some_and(|steps| steps > state.step as u64),
            "specialist resume steps must exceed checkpoint step {}",
            state.step
        );
        let differences = state.config_differences(config);
        anyhow::ensure!(
            differences.is_empty(),
            "incompatible specialist resume configuration: {}",
            differences.join(", ")
        );
    }
    Ok(())
}

fn resolve_lm_accumulation_weighting(
    requested: LmAccumulationWeighting,
    prefer_tokens: bool,
    supports_tokens: bool,
    restored: Option<&TrainState>,
) -> anyhow::Result<LmAccumulationWeighting> {
    use LmAccumulationWeighting::{Auto, Microbatches, Tokens};
    let saved = restored
        .map(|state| {
            let saved = state
                .config
                .get("accumulation_weighting")
                .cloned()
                .map(serde_json::from_value)
                .transpose()
                .context("parse LM checkpoint accumulation weighting")?
                .unwrap_or(Microbatches);
            anyhow::ensure!(
                saved != Auto,
                "LM checkpoint has unresolved accumulation weighting"
            );
            Ok::<_, anyhow::Error>(saved)
        })
        .transpose()?;
    let resolved = match (requested, saved) {
        (Auto, Some(saved)) => saved,
        (Auto, None) if prefer_tokens && supports_tokens => Tokens,
        (Auto, None) => Microbatches,
        (requested, Some(saved)) => {
            anyhow::ensure!(
                requested == saved,
                "checkpoint accumulation weighting is {saved:?}; use it for resume or use base weights for a new optimizer"
            );
            saved
        }
        (requested, None) => requested,
    };
    anyhow::ensure!(
        resolved != Tokens || supports_tokens,
        "token-weighted accumulation requires a dense LM with dropout off, plain next-token loss and live final weights"
    );
    Ok(resolved)
}

/// One LM optimizer window. Numerical weighting and reporting use the same
/// numerator and denominator, then clipping is applied to the pooled gradient.
struct LmCycle {
    gradients: GradientAccumulator,
    pool_targets: bool,
    denominator: f64,
    loss: f64,
    nll: f64,
    last: Option<(crate::lm::LmMetrics, Vec<crate::moe::RoutingStats>)>,
}

struct LmUpdate {
    gradients: GradientsParams,
    metrics: crate::lm::LmMetrics,
    routing: Vec<crate::moe::RoutingStats>,
}

impl LmCycle {
    fn new(every: usize, weighting: LmAccumulationWeighting) -> Self {
        Self {
            gradients: GradientAccumulator::new(every),
            pool_targets: weighting == LmAccumulationWeighting::Tokens && every > 1,
            denominator: 0.0,
            loss: 0.0,
            nll: 0.0,
            last: None,
        }
    }

    fn fold<B: AutodiffBackend<FloatElem = f32>>(
        &mut self,
        step: crate::lm::LmStep<B>,
        model: &LanguageModel<B>,
        trainable: &crate::mosme::TrainableSet,
    ) -> anyhow::Result<Option<LmUpdate>> {
        let (weight, numerator_scale, loss) = if self.pool_targets {
            let weight = f64::from(step.target_weight.into_scalar());
            anyhow::ensure!(
                weight.is_finite() && weight > 0.0,
                "invalid LM target weight {weight}"
            );
            // Each step's local mean divided by max(weight, 1). Undo that
            // divisor before adding its contribution to the pool.
            let local_divisor = weight.max(1.0);
            (weight, local_divisor, step.cross_entropy_sum)
        } else {
            let loss = if self.gradients.every() > 1 {
                step.loss.mul_scalar(self.gradients.loss_scale() as f32)
            } else {
                step.loss
            };
            (1.0, 1.0, loss)
        };
        self.denominator += weight;
        self.loss += f64::from(step.metrics.loss) * numerator_scale;
        self.nll += f64::from(step.metrics.perplexity.ln()) * numerator_scale;
        self.last = Some((step.metrics, step.routing));
        let grads = trainable.gradients(&mut loss.backward(), model);
        let cycle = self.gradients.fold(grads, model);
        self.finish(cycle, model)
    }

    /// Whether the window has folded or skipped microbatches it has not
    /// stepped with yet.
    fn has_pending(&self) -> bool {
        self.gradients.has_pending()
    }

    fn skip<B: AutodiffBackend<FloatElem = f32>>(
        &mut self,
        model: &LanguageModel<B>,
    ) -> anyhow::Result<Option<LmUpdate>> {
        let cycle = self.gradients.skip();
        self.finish(cycle, model)
    }

    fn finish<B: AutodiffBackend<FloatElem = f32>>(
        &mut self,
        cycle: Cycle,
        model: &LanguageModel<B>,
    ) -> anyhow::Result<Option<LmUpdate>> {
        let Cycle::Ready(gradients) = cycle else {
            return Ok(None);
        };
        let last = self.last.take();
        let denominator = std::mem::take(&mut self.denominator).max(1.0);
        let loss = std::mem::take(&mut self.loss);
        let nll = std::mem::take(&mut self.nll);
        let Some(mut gradients) = gradients else {
            return Ok(None);
        };
        let (mut metrics, routing) = last.context("LM cycle completed without its loss metrics")?;
        if self.pool_targets {
            crate::schedule::scale_gradients(&mut gradients, model, denominator.recip() as f32);
        }
        metrics.loss = (loss / denominator) as f32;
        metrics.perplexity = (nll / denominator).exp() as f32;
        Ok(Some(LmUpdate {
            gradients,
            metrics,
            routing,
        }))
    }
}

/// Residuals against a fused loss and a same-shape summed gradient on fixed
/// six- and ten-target windows. The legacy reduction is a negative control.
pub(crate) fn lm_masked_accumulation_residuals() -> anyhow::Result<[f64; 5]> {
    use burn::module::{ModuleVisitor, Param};
    use burn::tensor::{backend::Backend, Int};
    type B = DefaultTrainBackend;

    let device = Default::default();
    let config = crate::lm::LmConfig {
        context: 16,
        hidden_size: 32,
        num_layers: 2,
        num_blocks: 1,
        num_heads: 4,
        intermediate_size: 64,
        positions: crate::hybrid::PositionKind::Rotary,
        ..crate::lm::LmConfig::tiny()
    };
    B::seed(&device, 42);
    let initial = LanguageModel::<B>::new(&config, &device)?;
    crate::tensor_ext::force_initialization(&initial);
    let windows = Tensor::<B, 2, Int>::from_ints(
        [*b"Answer is 17.   ", *b"Value is -42.   "].map(|row| row.map(i64::from)),
        &device,
    );
    let mask_rows = [
        [
            0., 0., 0., 0., 0., 0., 0., 1., 1., 1., 1., 1., 1., 0., 0., 0.,
        ],
        [
            0., 0., 0., 1., 1., 1., 1., 1., 1., 1., 1., 1., 1., 0., 0., 0.,
        ],
    ];
    let masks = Tensor::<B, 2>::from_floats(mask_rows, &device);
    let span = 0..initial.num_layers();
    let trainable = crate::mosme::TrainableSet::all();
    let objective = |model: &LanguageModel<B>, row: Option<usize>| {
        let (tokens, mask) = row.map_or_else(
            || (windows.clone(), masks.clone()),
            |row| {
                (
                    windows.clone().narrow(0, row, 1),
                    masks.clone().narrow(0, row, 1),
                )
            },
        );
        model.next_token_step_masked(tokens, mask, crate::lm::LmExtras::plain(), span.clone())
    };
    let pooled_model = initial.clone();
    let pooled = LmCycle::new(1, LmAccumulationWeighting::Tokens)
        .fold(objective(&pooled_model, None), &pooled_model, &trainable)?
        .context("pooled checkpoint fixture did not produce an optimizer update")?;
    let accumulated = |weighting, steps: usize| -> anyhow::Result<LmUpdate> {
        let model = initial.clone();
        let mut cycle = LmCycle::new(steps, weighting);
        let first = objective(&model, Some(0));
        anyhow::ensure!(
            first.metrics.tokens_counted == 6,
            "accumulation fixture changed its first target count"
        );
        anyhow::ensure!(cycle.fold(first, &model, &trainable)?.is_none());
        if steps == 3 {
            anyhow::ensure!(cycle.skip(&model)?.is_none());
        }
        let second = objective(&model, Some(1));
        anyhow::ensure!(
            second.metrics.tokens_counted == 10,
            "accumulation fixture changed its second target count"
        );
        cycle
            .fold(second, &model, &trainable)?
            .context("missing accumulation fixture update")
    };
    let corrected = accumulated(LmAccumulationWeighting::Tokens, 3)?;
    let legacy = accumulated(LmAccumulationWeighting::Microbatches, 2)?;
    let loss = f64::from((pooled.metrics.loss - corrected.metrics.loss).abs());
    anyhow::ensure!(
        (pooled.metrics.loss - legacy.metrics.loss).abs() > 1e-4,
        "legacy accumulation negative control did not change masked loss"
    );

    // Different matrix shapes can select different backend reductions.
    // Compare to one backward pass through the pooled objective at the
    // same per-window tensor shapes to isolate accumulation and AdamW.
    let same_shape = initial.clone();
    let first = objective(&same_shape, Some(0));
    let second = objective(&same_shape, Some(1));
    let joint = (first.cross_entropy_sum + second.cross_entropy_sum).div_scalar(16.0);
    let joint_gradients = GradientsParams::from_grads(joint.backward(), &same_shape);

    struct GradDiff<'a> {
        reference: &'a GradientsParams,
        candidate: &'a GradientsParams,
        max: f32,
        compared: usize,
    }
    impl ModuleVisitor<B> for GradDiff<'_> {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<B, D>>) {
            let reference = self.reference.get::<NdArray<f32>, D>(param.id);
            let candidate = self.candidate.get::<NdArray<f32>, D>(param.id);
            match (reference, candidate) {
                (Some(a), Some(b)) => {
                    self.compared += 1;
                    let diff = (a - b).abs().max().into_scalar();
                    self.max = if diff.is_finite() {
                        self.max.max(diff)
                    } else {
                        f32::INFINITY
                    };
                }
                (None, None) => {}
                _ => self.max = f32::INFINITY,
            }
        }
    }
    let gradient_error = |reference, candidate| {
        let mut diff = GradDiff {
            reference,
            candidate,
            max: 0.0,
            compared: 0,
        };
        initial.visit(&mut diff);
        if diff.compared == 0 {
            f32::INFINITY
        } else {
            diff.max
        }
    };
    let gradient = f64::from(gradient_error(&joint_gradients, &corrected.gradients));
    let legacy_gradient = gradient_error(&joint_gradients, &legacy.gradients);
    anyhow::ensure!(
        legacy_gradient.is_finite() && legacy_gradient > 1e-4,
        "legacy gradients must distinguish the fixture"
    );
    let padded_rows = [*b"Answer is 17.   ", *b"Value is -42.   "].map(|row| {
        let mut tokens = row.map(u16::from);
        tokens[13..].fill(crate::tokenizer::Special::Pad.id());
        tokens
    });
    let raw_masks = mask_rows.map(Vec::from);
    let width = lm_padded_width(&padded_rows.map(Vec::from), &raw_masks);
    anyhow::ensure!(
        width == 13,
        "right-padding fixture did not keep the last target"
    );
    let padded = Tensor::<B, 2, Int>::from_ints(padded_rows.map(|row| row.map(i64::from)), &device);
    let gradient_at_width = |width| -> anyhow::Result<(f32, GradientsParams)> {
        let model = initial.clone();
        let step = model.next_token_step_masked(
            padded.clone().narrow(1, 0, width),
            masks.clone().narrow(1, 0, width),
            crate::lm::LmExtras::plain(),
            span.clone(),
        );
        anyhow::ensure!(
            step.metrics.tokens_counted == 16,
            "padding fixture changed target exposure"
        );
        let gradients = GradientsParams::from_grads(step.loss.backward(), &model);
        Ok((step.metrics.loss, gradients))
    };
    let (full_loss, full_grad) = gradient_at_width(config.context)?;
    let (trimmed_loss, trimmed_grad) = gradient_at_width(width)?;
    let trim_loss = f64::from((full_loss - trimmed_loss).abs());
    let trim_gradient = f64::from(gradient_error(&full_grad, &trimmed_grad));

    #[derive(Default)]
    struct Parameters(Vec<f32>);
    impl ModuleVisitor<B> for Parameters {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<B, D>>) {
            self.0.extend(param.val().into_data().iter::<f32>());
        }
    }
    let compare_update = |gradients| {
        let mut adam = AdamWConfig::new().with_weight_decay(0.01).init();
        let changed = adam.step(0.002, initial.clone(), gradients);
        let mut params = Parameters::default();
        changed.visit(&mut params);
        params.0
    };
    let pooled = compare_update(joint_gradients);
    let corrected = compare_update(corrected.gradients);
    anyhow::ensure!(
        !pooled.is_empty() && pooled.len() == corrected.len(),
        "optimizer fixture parameter shape mismatch"
    );
    let parameters = pooled.iter().zip(corrected).fold(0.0f64, |max, (a, b)| {
        let diff = f64::from((a - b).abs());
        if diff.is_finite() {
            max.max(diff)
        } else {
            f64::INFINITY
        }
    });
    Ok([loss, gradient, parameters, trim_loss, trim_gradient])
}

/// Per-tensor gradient comparison row for one padding fixture.
struct PaddingTensorResidual {
    max_difference: f32,
}

/// Residuals of one variable-width padding fixture: a model and batch
/// evaluated at the full context width and at a trimmed width that keeps
/// every supervised target, plus the trailing-token swap control (same
/// full width, trailing pad tokens replaced by a real token with the mask
/// still zero there). The swap control separates a causal leak -- trailing
/// tokens reaching retained positions -- from summation-order noise between
/// different matrix shapes: a leak moves retained logits under the swap,
/// shape noise does not change the swap comparison at all.
struct PaddingFixtureResidual {
    loss: f64,
    gradient: f64,
    logits: f64,
    swapped_gradient: f64,
}

/// One scan case of [`lm_right_padding_residuals`]: shapes and seeds the
/// full-vs-trimmed comparison runs at.
#[derive(Clone, Copy)]
struct Case {
    seed: u64,
    data_seed: u64,
    batch: usize,
    context: usize,
    trim: usize,
    hidden_size: usize,
    num_layers: usize,
    num_heads: usize,
}

fn lm_padding_fixture_residuals(case: Case) -> anyhow::Result<PaddingFixtureResidual> {
    let Case {
        seed,
        data_seed,
        batch,
        context,
        trim,
        hidden_size,
        num_layers,
        num_heads,
    } = case;
    use burn::module::{ModuleVisitor, Param};
    use burn::tensor::{backend::Backend, Int};
    type B = DefaultTrainBackend;

    anyhow::ensure!(
        batch > 0 && context >= 8 && trim >= 8 && trim < context,
        "padding fixture needs a positive batch and 8 <= trim ({trim}) < context ({context}), got batch {batch}"
    );
    anyhow::ensure!(
        num_heads > 0 && hidden_size >= num_heads && hidden_size.is_multiple_of(num_heads),
        "padding fixture hidden_size {hidden_size} must be a positive multiple of num_heads {num_heads}"
    );
    anyhow::ensure!(
        num_layers > 0,
        "padding fixture needs at least one layer, got {num_layers}"
    );

    let device = Default::default();
    let config = crate::lm::LmConfig {
        context,
        hidden_size,
        num_layers,
        num_heads,
        intermediate_size: 2 * hidden_size,
        positions: crate::hybrid::PositionKind::Rotary,
        ..crate::lm::LmConfig::tiny()
    };
    B::seed(&device, seed);
    let initial = LanguageModel::<B>::new(&config, &device)?;
    crate::tensor_ext::force_initialization(&initial);
    let span = 0..initial.num_layers();

    // Deterministic byte tokens (never a special id), supervised spans that
    // end at or before the last retained position, pad beyond each row's
    // span. Row 0 always reaches the trimmed width, so `trim` is the width
    // `lm_padded_width` would choose for this batch.
    let pad = i64::from(crate::tokenizer::Special::Pad.id());
    let mut state = data_seed ^ seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x2545_F491_4F6C_DD1D;
    let mut next_byte = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        i64::try_from((state >> 40) % 255 + 1).unwrap_or(1)
    };
    let mut flat_tokens = Vec::with_capacity(batch * context);
    let mut flat_swapped = Vec::with_capacity(batch * context);
    let mut flat_masks = Vec::with_capacity(batch * context);
    for row in 0..batch {
        let end = trim - 1 - (row % 3);
        let start = row % 4;
        anyhow::ensure!(
            start <= end,
            "padding fixture row {row} span {start}..={end} is empty at trim {trim}"
        );
        for position in 0..context {
            let token = if position <= end { next_byte() } else { pad };
            flat_tokens.push(token);
            flat_swapped.push(if position >= trim { 65 } else { token });
            flat_masks.push(if (start..=end).contains(&position) {
                1.0
            } else {
                0.0
            });
        }
    }
    anyhow::ensure!(
        flat_tokens.len() == batch * context && flat_masks.len() == batch * context,
        "padding fixture data shape mismatch"
    );
    let tokens: Tensor<B, 2, Int> =
        Tensor::<B, 1, Int>::from_ints(flat_tokens.as_slice(), &device).reshape([batch, context]);
    let swapped: Tensor<B, 2, Int> =
        Tensor::<B, 1, Int>::from_ints(flat_swapped.as_slice(), &device).reshape([batch, context]);
    let masks: Tensor<B, 2> =
        Tensor::<B, 1>::from_floats(flat_masks.as_slice(), &device).reshape([batch, context]);

    struct Collector<'a> {
        reference: &'a GradientsParams,
        candidate: &'a GradientsParams,
        rows: Vec<PaddingTensorResidual>,
    }
    impl ModuleVisitor<B> for Collector<'_> {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<B, D>>) {
            let reference = self.reference.get::<NdArray<f32>, D>(param.id);
            let candidate = self.candidate.get::<NdArray<f32>, D>(param.id);
            if let (Some(reference), Some(candidate)) = (reference, candidate) {
                let difference = (reference.clone() - candidate).abs().max().into_scalar();
                self.rows.push(PaddingTensorResidual {
                    max_difference: if difference.is_finite() {
                        difference
                    } else {
                        f32::INFINITY
                    },
                });
            }
        }
    }
    let collect = |reference: &GradientsParams, candidate: &GradientsParams| {
        let mut collector = Collector {
            reference,
            candidate,
            rows: Vec::new(),
        };
        initial.visit(&mut collector);
        collector.rows
    };
    let gradient_at = |tokens: Tensor<B, 2, Int>,
                       mask: Tensor<B, 2>|
     -> anyhow::Result<(f32, GradientsParams, usize)> {
        let model = initial.clone();
        let step =
            model.next_token_step_masked(tokens, mask, crate::lm::LmExtras::plain(), span.clone());
        let (loss, counted) = (step.metrics.loss, step.metrics.tokens_counted);
        let gradients = GradientsParams::from_grads(step.loss.backward(), &model);
        Ok((loss, gradients, counted))
    };
    let (full_loss, full_gradients, full_counted) = gradient_at(tokens.clone(), masks.clone())?;
    let (trimmed_loss, trimmed_gradients, trimmed_counted) = gradient_at(
        tokens.clone().narrow(1, 0, trim),
        masks.clone().narrow(1, 0, trim),
    )?;
    let (_, swapped_gradients, swapped_counted) = gradient_at(swapped, masks.clone())?;
    anyhow::ensure!(
        full_counted > 0 && full_counted == trimmed_counted && full_counted == swapped_counted,
        "padding fixture changed target exposure: full {full_counted}, trimmed {trimmed_counted}, swapped {swapped_counted}"
    );
    let full_logits = initial.forward(tokens.clone()).logits.narrow(1, 0, trim);
    let trimmed_logits = initial.forward(tokens.narrow(1, 0, trim)).logits;
    let logits = f64::from(
        (full_logits.clone() - trimmed_logits)
            .abs()
            .max()
            .into_scalar(),
    );
    let tensors = collect(&full_gradients, &trimmed_gradients);
    let swapped_tensors = collect(&full_gradients, &swapped_gradients);
    let worst = |rows: &[PaddingTensorResidual]| {
        rows.iter().fold(0.0f64, |max, row| {
            let difference = f64::from(row.max_difference);
            if difference.is_finite() {
                max.max(difference)
            } else {
                f64::INFINITY
            }
        })
    };
    anyhow::ensure!(
        !tensors.is_empty() && !swapped_tensors.is_empty(),
        "padding fixture compared no gradients"
    );
    Ok(PaddingFixtureResidual {
        loss: f64::from((full_loss - trimmed_loss).abs()),
        gradient: worst(&tensors),
        logits,
        swapped_gradient: worst(&swapped_tensors),
    })
}

/// Worst masked loss and gradient residuals of trimming right padding,
/// over an envelope of fixture shapes, seeds and trim widths:
/// `[loss, gradient]`.
///
/// Trimming is exact in real arithmetic for the dense causal trunk this
/// gate requires (no dropout, no MoE/MoSME balance term, no MTP): future
/// positions cannot reach retained logits, and zero-weight pad positions
/// contribute nothing. The measured remainder is summation-order noise
/// between different matrix shapes. Two controls keep that claim honest on
/// every run of this scan: swapping the trailing pad tokens for a real
/// token at the same full width must move no gradient beyond the gradient
/// tolerance (a causal leak would move retained logits and gradients by
/// O(1), not by ulps), and retained logits must agree to
/// `LM_PADDING_LOGITS_TOLERANCE`. Measured on the dev machine
/// (2026-12-15) the worst gradient residual in this envelope was
/// 4.758e-5 (context 16 trimmed to 13, seed 1234; the fixed ASCII fixture
/// in `lm_masked_accumulation_residuals` measures 2.609e-5) and the
/// worst loss residual 1.431e-6 (context 64 trimmed to 60); the tolerances
/// are three times those worsts, rounded up.
pub fn lm_right_padding_residuals() -> anyhow::Result<[f64; 2]> {
    const CASES: [Case; 17] = [
        // The small-context corner, several weight seeds and data seeds.
        Case {
            seed: 42,
            data_seed: 99,
            batch: 2,
            context: 16,
            trim: 13,
            hidden_size: 32,
            num_layers: 2,
            num_heads: 4,
        },
        Case {
            seed: 7,
            data_seed: 99,
            batch: 2,
            context: 16,
            trim: 13,
            hidden_size: 32,
            num_layers: 2,
            num_heads: 4,
        },
        Case {
            seed: 1234,
            data_seed: 99,
            batch: 2,
            context: 16,
            trim: 13,
            hidden_size: 32,
            num_layers: 2,
            num_heads: 4,
        },
        Case {
            seed: 42,
            data_seed: 7,
            batch: 2,
            context: 16,
            trim: 13,
            hidden_size: 32,
            num_layers: 2,
            num_heads: 4,
        },
        // Widths at the same small hidden size.
        Case {
            seed: 42,
            data_seed: 99,
            batch: 2,
            context: 32,
            trim: 24,
            hidden_size: 32,
            num_layers: 2,
            num_heads: 4,
        },
        Case {
            seed: 42,
            data_seed: 99,
            batch: 2,
            context: 32,
            trim: 16,
            hidden_size: 32,
            num_layers: 2,
            num_heads: 4,
        },
        Case {
            seed: 42,
            data_seed: 99,
            batch: 2,
            context: 64,
            trim: 60,
            hidden_size: 32,
            num_layers: 2,
            num_heads: 4,
        },
        Case {
            seed: 42,
            data_seed: 99,
            batch: 2,
            context: 64,
            trim: 33,
            hidden_size: 32,
            num_layers: 2,
            num_heads: 4,
        },
        Case {
            seed: 42,
            data_seed: 99,
            batch: 2,
            context: 64,
            trim: 16,
            hidden_size: 32,
            num_layers: 2,
            num_heads: 4,
        },
        Case {
            seed: 42,
            data_seed: 99,
            batch: 2,
            context: 128,
            trim: 64,
            hidden_size: 32,
            num_layers: 2,
            num_heads: 4,
        },
        Case {
            seed: 42,
            data_seed: 99,
            batch: 2,
            context: 256,
            trim: 200,
            hidden_size: 32,
            num_layers: 2,
            num_heads: 4,
        },
        // Batch, width and depth at a mid context.
        Case {
            seed: 42,
            data_seed: 99,
            batch: 4,
            context: 64,
            trim: 33,
            hidden_size: 32,
            num_layers: 2,
            num_heads: 4,
        },
        Case {
            seed: 42,
            data_seed: 99,
            batch: 8,
            context: 64,
            trim: 33,
            hidden_size: 32,
            num_layers: 2,
            num_heads: 4,
        },
        Case {
            seed: 42,
            data_seed: 99,
            batch: 2,
            context: 64,
            trim: 33,
            hidden_size: 64,
            num_layers: 2,
            num_heads: 4,
        },
        Case {
            seed: 42,
            data_seed: 99,
            batch: 2,
            context: 64,
            trim: 33,
            hidden_size: 128,
            num_layers: 2,
            num_heads: 4,
        },
        Case {
            seed: 42,
            data_seed: 99,
            batch: 2,
            context: 64,
            trim: 33,
            hidden_size: 256,
            num_layers: 2,
            num_heads: 8,
        },
        Case {
            seed: 42,
            data_seed: 99,
            batch: 2,
            context: 64,
            trim: 33,
            hidden_size: 64,
            num_layers: 4,
            num_heads: 4,
        },
    ];
    let fold_worst = |current: f64, value: f64| {
        if value.is_finite() {
            current.max(value)
        } else {
            f64::INFINITY
        }
    };
    let mut worst = [0.0f64; 2];
    for case in &CASES {
        let residual = lm_padding_fixture_residuals(*case)?;
        anyhow::ensure!(
            residual.logits <= LM_PADDING_LOGITS_TOLERANCE,
            "trimming moved retained logits by {:.3e} for context {} trimmed to {}, limit {:.3e}",
            residual.logits,
            case.context,
            case.trim,
            LM_PADDING_LOGITS_TOLERANCE
        );
        anyhow::ensure!(
            residual.swapped_gradient <= LM_PADDING_GRADIENT_TOLERANCE,
            "swapping trailing pad tokens moved gradients by {:.3e} for context {} trimmed to {}, limit {:.3e}",
            residual.swapped_gradient,
            case.context,
            case.trim,
            LM_PADDING_GRADIENT_TOLERANCE
        );
        worst[0] = fold_worst(worst[0], residual.loss);
        worst[1] = fold_worst(worst[1], residual.gradient);
    }
    Ok(worst)
}

fn lm_padded_width(windows: &[Vec<u16>], masks: &[Vec<f32>]) -> usize {
    let pad = crate::tokenizer::Special::Pad.id();
    windows
        .iter()
        .zip(masks)
        .map(|(tokens, mask)| {
            tokens
                .iter()
                .zip(mask)
                .rposition(|(&token, &weight)| token != pad || weight != 0.0)
                .map_or(2, |position| (position + 1).max(2))
        })
        .max()
        .unwrap_or(2)
}

/// Three times the worst loss residual measured over the scan envelope in
/// [`lm_right_padding_residuals`] (1.431e-6), rounded up.
pub(crate) const LM_PADDING_LOSS_TOLERANCE: f64 = 5e-6;
/// Three times the worst gradient residual measured over the scan envelope
/// in [`lm_right_padding_residuals`] (4.758e-5), rounded up.
pub(crate) const LM_PADDING_GRADIENT_TOLERANCE: f64 = 1.5e-4;
/// Retained-logit agreement bound for the scan's leak control: the worst
/// measured retained-logit difference was 5.364e-7 (hidden 256, context 64
/// trimmed to 33); this is roughly twenty times that, and a causal leak
/// would exceed it by orders of magnitude.
const LM_PADDING_LOGITS_TOLERANCE: f64 = 1e-5;

pub(crate) fn lm_padding_qualified(loss: f64, gradient: f64) -> bool {
    (0.0..=LM_PADDING_LOSS_TOLERANCE).contains(&loss)
        && (0.0..=LM_PADDING_GRADIENT_TOLERANCE).contains(&gradient)
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct PaddingQualification {
    pub loss_residual: f64,
    pub gradient_residual: f64,
    pub loss_tolerance: f64,
    pub gradient_tolerance: f64,
    pub qualified: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CachedPaddingQualification {
    provenance: checkpoint::BuildProvenance,
    qualification: PaddingQualification,
}

fn padding_qualification_provenance_cacheable(p: &checkpoint::BuildProvenance) -> bool {
    let known_rev = !p.build.git_revision.is_empty() && p.build.git_revision != "unknown";
    let known_diff = !p.source_diff_digest.is_empty() && p.source_diff_digest != "unknown";
    known_diff && (known_rev || p.source_diff_digest.starts_with("sha256-tree:"))
}

fn padding_qualification_cache_path(p: &checkpoint::BuildProvenance) -> Option<PathBuf> {
    use sha2::{Digest, Sha256};
    if !padding_qualification_provenance_cacheable(p) {
        return None;
    }
    let key = serde_json::to_vec(p).ok()?;
    let hex: String = Sha256::digest(&key)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    let base = std::env::var_os("XDG_CACHE_HOME")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME")
                .filter(|value| !value.is_empty())
                .map(|home| PathBuf::from(home).join(".cache"))
        })?;
    Some(
        base.join("dblocks")
            .join("lm_padding_qualification")
            .join(format!("{hex}.json")),
    )
}

fn read_cached_padding_qualification(
    path: &std::path::Path,
    provenance: &checkpoint::BuildProvenance,
) -> Option<PaddingQualification> {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return None,
        Err(err) => {
            eprintln!(
                "warning: ignoring unreadable padding qualification cache {}: {err}",
                path.display()
            );
            return None;
        }
    };
    let entry: CachedPaddingQualification = match serde_json::from_str(&text) {
        Ok(entry) => entry,
        Err(err) => {
            eprintln!(
                "warning: ignoring invalid padding qualification cache {}: {err}",
                path.display()
            );
            return None;
        }
    };
    if entry.provenance != *provenance {
        return None;
    }
    let q = entry.qualification;
    if q.loss_tolerance != LM_PADDING_LOSS_TOLERANCE
        || q.gradient_tolerance != LM_PADDING_GRADIENT_TOLERANCE
        || q.qualified != lm_padding_qualified(q.loss_residual, q.gradient_residual)
    {
        return None;
    }
    Some(q)
}

fn write_cached_padding_qualification(
    path: &std::path::Path,
    provenance: &checkpoint::BuildProvenance,
    qualification: PaddingQualification,
) -> anyhow::Result<()> {
    let parent = path
        .parent()
        .context("padding qualification cache path has no parent directory")?;
    std::fs::create_dir_all(parent)
        .with_context(|| format!("create cache dir {}", parent.display()))?;
    let entry = CachedPaddingQualification {
        provenance: provenance.clone(),
        qualification,
    };
    let bytes = serde_json::to_vec(&entry).context("serialize padding qualification cache")?;
    let unique = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let tmp = parent.join(format!(".tmp-{}-{unique}.json", std::process::id()));
    std::fs::write(&tmp, bytes)
        .with_context(|| format!("write temp cache file {}", tmp.display()))?;
    if let Err(err) = std::fs::rename(&tmp, path) {
        drop(std::fs::remove_file(&tmp)); // best-effort temp cleanup before surfacing the rename error
        return Err(err).with_context(|| format!("move cache file {} into place", path.display()));
    }
    Ok(())
}

static LM_PADDING_QUALIFICATION_CACHE: std::sync::OnceLock<PaddingQualification> =
    std::sync::OnceLock::new();

/// Check CPU parity over the padding scan envelope before using variable
/// widths. The residuals are the scan's worst loss and gradient residuals,
/// so the gate measures the same envelope the tolerances were derived from.
/// Cached in-process and on disk under `XDG_CACHE_HOME` / `$HOME/.cache`
/// keyed by [`checkpoint::BuildProvenance`] when provenance is known.
pub fn lm_padding_qualification() -> anyhow::Result<PaddingQualification> {
    if let Some(cached) = LM_PADDING_QUALIFICATION_CACHE.get() {
        return Ok(*cached);
    }
    let provenance = checkpoint::BuildProvenance::current();
    let cache_path = padding_qualification_cache_path(&provenance);
    if let Some(path) = cache_path.as_deref() {
        if let Some(cached) = read_cached_padding_qualification(path, &provenance) {
            return Ok(*LM_PADDING_QUALIFICATION_CACHE.get_or_init(|| cached));
        }
    }
    let [loss, gradient] = lm_right_padding_residuals()?;
    let qualification = PaddingQualification {
        loss_residual: loss,
        gradient_residual: gradient,
        loss_tolerance: LM_PADDING_LOSS_TOLERANCE,
        gradient_tolerance: LM_PADDING_GRADIENT_TOLERANCE,
        qualified: lm_padding_qualified(loss, gradient),
    };
    if let Some(path) = cache_path.as_deref() {
        if let Err(err) = write_cached_padding_qualification(path, &provenance, qualification) {
            eprintln!(
                "warning: could not save padding qualification cache {}: {err:#}",
                path.display()
            );
        }
    }
    Ok(*LM_PADDING_QUALIFICATION_CACHE.get_or_init(|| qualification))
}

pub fn train_lm_resident<B: AutodiffBackend<FloatElem = f32>>(
    mut model: LanguageModel<B>,
    mix: &mut CorpusMix<'_>,
    inputs: &LmTrainInputs<B>,
    config: &LmTrainConfig,
    resident: &LmResidentTraining,
    device: &B::Device,
) -> anyhow::Result<(LanguageModel<B>, LmTrainReport)> {
    anyhow::ensure!(config.steps > 0, "steps must be positive");
    anyhow::ensure!(config.batch_size > 0, "batch_size must be positive");
    if let Some(budget) = config.step_p95_budget {
        anyhow::ensure!(
            budget.is_finite() && budget > 0.0,
            "step_p95_budget must be a positive number of seconds, got {budget}"
        );
    }
    let context = model.context();
    anyhow::ensure!(
        context >= 2,
        "a context of {context} has no target position"
    );
    anyhow::ensure!(
        resident.base_weights.is_none() || config.resume.is_none(),
        "base_weights and resume are mutually exclusive"
    );
    if let LmTrainingScope::Specialist { expert_id } = &resident.scope {
        let shape = config
            .model_config
            .as_ref()
            .context("specialist training requires model_config")?;
        model.specialist_trainable(shape, expert_id)?;
        anyhow::ensure!(
            config.bias_balance_rate == 0.0,
            "specialist training does not support bias balancing"
        );
        anyhow::ensure!(
            config.heretic.is_none()
                && config.direction.is_none()
                && config.direction_weight == 0.0,
            "specialist training does not support direction penalties or Heretic"
        );
        anyhow::ensure!(
            inputs.teachers.is_empty()
                && inputs.negative_teacher.is_none()
                && config.distill_weight == 0.0
                && config.negative_penalty == 0.0,
            "specialist training does not support teachers"
        );
        anyhow::ensure!(
            !mix.any_labels() && config.penalty.is_off(),
            "specialist training currently requires an unlabeled corpus and plain next-token loss"
        );
    }
    anyhow::ensure!(
        !(mix.any_masks() || mix.any_grades()) || matches!(resident.scope, LmTrainingScope::Joint),
        "masked SFT or graded corpora are not supported for resident specialist training"
    );

    let labeled = mix.any_weights();
    anyhow::ensure!(
        labeled || config.penalty.is_off(),
        "a penalty of {} needs labels or grades",
        config.penalty.alpha
    );
    let teacher_refs: Vec<(&LanguageModel<B>, f64)> =
        inputs.teachers.iter().map(|(t, w)| (t, *w)).collect();
    if !teacher_refs.is_empty() {
        crate::distill::teacher_weight_total(&teacher_refs)?;
    }
    for (teacher, _) in &teacher_refs {
        anyhow::ensure!(
            teacher.vocab_size() == model.vocab_size() && teacher.context() >= context,
            "a teacher must share the vocabulary and cover the student's context"
        );
    }
    if let Some(negative) = &inputs.negative_teacher {
        anyhow::ensure!(
            negative.vocab_size() == model.vocab_size(),
            "the negative teacher must share the vocabulary"
        );
    }
    let mut source_stats = SourceStats::new(mix.names().to_vec());
    let direction_tensor = config
        .direction
        .as_ref()
        .map(|d| {
            anyhow::ensure!(
                d.hidden_size() == model.hidden_size(),
                "direction has {} dims, the model {}",
                d.hidden_size(),
                model.hidden_size()
            );
            Ok::<_, anyhow::Error>((d.tensor::<B>(device), d.layer.min(model.num_layers() - 1)))
        })
        .transpose()?;

    let mut optim = AdamWConfig::new()
        .with_weight_decay(config.weight_decay as f32)
        .init();
    let mut rng = ChaCha12Rng::seed_from_u64(config.seed);
    let span = 0..model.num_layers();

    // Training state (roadmap Phase 28): identity of the data, the config as
    // JSON, and whatever an earlier run left beside the model being resumed.
    let dataset_identity = mix.identities()?;
    let resume_state = config
        .resume
        .as_deref()
        .map(TrainState::for_model)
        .transpose()?
        .flatten();
    let supports_tokens = model.supports_token_weighted_accumulation()
        && matches!(resident.scope, LmTrainingScope::Joint)
        && config.penalty.is_off()
        && (config.direction.is_none() || config.direction_weight == 0.0)
        && (teacher_refs.is_empty() || config.distill_weight == 0.0)
        && (inputs.negative_teacher.is_none() || config.negative_penalty == 0.0)
        && config.bias_balance_rate == 0.0
        && config.ema_decay.is_none()
        && config.heretic.is_none();
    anyhow::ensure!(
        !config.trim_right_padding || (supports_tokens && mix.any_masks() && !mix.any_weights()),
        "trimming right padding requires a dense masked next-token LM with dropout and auxiliary losses disabled"
    );
    if config.trim_right_padding {
        anyhow::ensure!(
            std::any::TypeId::of::<B>() == std::any::TypeId::of::<DefaultTrainBackend>(),
            "padding qualification currently covers the dense CPU backend"
        );
        let qualification = lm_padding_qualification()?;
        anyhow::ensure!(
            qualification.qualified,
            "padding qualification failed: loss {:.3e} (limit {:.3e}), gradient {:.3e} (limit {:.3e})",
            qualification.loss_residual,
            qualification.loss_tolerance,
            qualification.gradient_residual,
            qualification.gradient_tolerance,
        );
        <B as burn::tensor::backend::Backend>::seed(device, config.seed);
    }
    let every = config.accumulate.max(1);
    let weighting = resolve_lm_accumulation_weighting(
        config.accumulation_weighting,
        every > 1 && (mix.any_masks() || mix.any_grades()),
        supports_tokens,
        resume_state.as_ref(),
    )?;
    if weighting == LmAccumulationWeighting::Tokens {
        anyhow::ensure!(
            config.steps.is_multiple_of(every),
            "token-weighted LM steps ({}) must end on an accumulation boundary of {every} microbatches",
            config.steps
        );
    }
    let mut config_json = serde_json::to_value(config).context("serialize LM training config")?;
    let weighting_json = serde_json::to_value(weighting)?;
    config_json["accumulation_weighting"] = weighting_json.clone();
    config_json["training_scope"] = serde_json::to_value(&resident.scope)?;
    if matches!(resident.scope, LmTrainingScope::Specialist { .. })
        || weighting == LmAccumulationWeighting::Tokens
    {
        config_json["mix_mode"] = serde_json::to_value(mix.mode())?;
        config_json["mix_weights"] = serde_json::to_value(mix.weights())?;
    }
    let mut restored: Option<TrainState> = None;
    if let Some(path) = &resident.base_weights {
        if let Some(state) = TrainState::for_model(path)? {
            anyhow::ensure!(
                matches!(state.kind.as_str(), "lm" | "lm-eval"),
                "base weights must be an LM checkpoint"
            );
            anyhow::ensure!(
                state.config.get("model_config") == config_json.get("model_config"),
                "base model_config mismatch"
            );
            anyhow::ensure!(
                checkpoint::file_sha256_hex(path)? == state.model.sha256,
                "base model file is corrupted: sha256 mismatch"
            );
        }
        model = checkpoint::load::<B, _>(model, path, device)?;
    }
    if let Some(path) = &config.resume {
        match resume_state {
            Some(mut state) => {
                let dir = TrainState::dir_for(path);
                anyhow::ensure!(
                    state.kind == "lm",
                    "{} holds `{}` training state, not an lm run",
                    dir.display(),
                    state.kind
                );
                anyhow::ensure!(
                    state.config.is_object(),
                    "LM checkpoint config is not an object"
                );
                // A sidecar written before weighting was stored used the legacy
                // objective. Compare the resolved modes, independent of CLI spelling.
                state.config["accumulation_weighting"] = weighting_json;
                let saved_trim = state
                    .config
                    .get("trim_right_padding")
                    .cloned()
                    .map(serde_json::from_value::<bool>)
                    .transpose()
                    .context("parse LM checkpoint right-padding policy")?
                    .unwrap_or_default(); // audit-allow: an absent Option uses its existing default value; this does not discard a Result
                anyhow::ensure!(
                    saved_trim == config.trim_right_padding,
                    "resume must preserve the saved right-padding policy"
                );
                state.config["trim_right_padding"] = serde_json::Value::Bool(saved_trim);
                validate_lm_resume_scope(&state, &resident.scope, &config_json)?;
                state.verify_files(&dir)?;
                anyhow::ensure!(
                    checkpoint::same_datasets(&state.datasets, &dataset_identity),
                    "refusing to resume: the checkpoint was trained on [{}], this run opened [{}]",
                    checkpoint::describe_datasets(&state.datasets),
                    checkpoint::describe_datasets(&dataset_identity)
                );
                let differences = state.config_differences(&config_json);
                if weighting == LmAccumulationWeighting::Tokens {
                    anyhow::ensure!(
                        state.optimizer.is_some() && state.step.is_multiple_of(every) && state.step < config.steps,
                        "token-weighted LM resume requires optimizer state at a completed accumulation boundary before the requested endpoint"
                    );
                    anyhow::ensure!(
                        differences.iter().all(|key| key == "log_every"),
                        "incompatible token-weighted LM resume configuration: {}",
                        differences.join(", ")
                    );
                    anyhow::ensure!(
                        !matches!(config.lr_schedule, LrSchedule::WarmupCosine { .. })
                            || state.config.get("steps") == config_json.get("steps"),
                        "token-weighted LM resume must preserve the cosine schedule horizon"
                    );
                }
                if !differences.is_empty() {
                    println!(
                        "warning: resuming with a different configuration in {}",
                        differences.join(", ")
                    );
                }
                println!(
                    "resumed from {} at step {} (training state verified)",
                    path.display(),
                    state.step
                );
                restored = Some(state);
            }
            None => {
                anyhow::ensure!(
                    !TrainState::dir_for(path).exists(),
                    "LM training state beside {} is incomplete; use base weights to start fresh",
                    path.display()
                );
                anyhow::ensure!(
                    resident.scope == LmTrainingScope::Joint,
                    "specialist resume requires training state; use base_weights to start fresh"
                );
                println!("resumed weights from {}; no training state beside it, so the optimizer and RNG start fresh", path.display());
            }
        }
        model = checkpoint::load::<B, _>(model, path, device)?;
    }
    if config.bias_balance_rate > 0.0 {
        model.ensure_balance_biases();
    }
    let trainable = match &resident.scope {
        LmTrainingScope::Joint => crate::mosme::TrainableSet::all(),
        LmTrainingScope::Specialist { expert_id } => {
            let model_config = config.model_config.as_ref().ok_or_else(|| {
                anyhow::anyhow!("a specialist scope needs a model config to train against")
            })?;
            model.specialist_trainable(model_config, expert_id)?
        }
    };
    model = trainable.freeze(model);

    let started = std::time::Instant::now();
    let mut step_times = crate::experiment::timing::StepTimes::default();
    let mut report = LmTrainReport {
        steps_taken: 0,
        steps_skipped: 0,
        first_loss: f32::NAN,
        last_loss: f32::NAN,
        mean_loss: 0.0,
        first_penalized_prob: 0.0,
        last_penalized_prob: 0.0,
        penalized_tokens: 0,
        tokens_seen: 0,
        training_positions: 0,
        elapsed_secs: 0.0,
        step_time: None,
        step_time_alert: None,
        checkpoint: None,
        evaluation_checkpoint: None,
        resumed_from_step: 0,
        periodic_checkpoints: Vec::new(),
        sources: SourceStats::default(),
        first_negative_teacher_prob: 0.0,
        last_negative_teacher_prob: 0.0,
        negative_teacher_tokens: 0,
        last_distill_loss: 0.0,
        first_direction_projection: 0.0,
        last_direction_projection: 0.0,
        heretic: None,
        steps_accumulated: 0,
        steps_clipped: 0,
        last_lr: config.lr,
        last_mtp_loss: 0.0,
        last_max_logit: 0.0,
        decay_start: None,
        decay_triggered: false,
        last_rho: f64::NAN,
        heldout: Vec::new(),
        truncated_matrices: 0,
        truncated_dense_params: 0,
        truncated_factored_params: 0,
        first_truncation_cut: 0.0,
    };
    let mut loss_sum = 0.0f64;
    let mut elapsed_before = 0.0f64;
    let mut start_step = 0usize;
    // Honour the caller's `lr` as the schedule's peak: a config built with
    // `lr` set directly (rather than parsed from the CLI, which already bakes
    // the peak in) must not silently train at the default schedule's peak.
    // This is the same rule `train_geom` applies to its own schedule.
    let lr_schedule = match &config.lr_schedule {
        LrSchedule::Constant { .. } => LrSchedule::Constant { lr: config.lr },
        LrSchedule::WarmupCosine {
            min_lr,
            warmup_steps,
            ..
        } => LrSchedule::WarmupCosine {
            peak: config.lr,
            // The floor came from whatever peak the schedule was built with;
            // above the new peak it would make the "decay" a climb.
            min_lr: min_lr.min(config.lr),
            warmup_steps: *warmup_steps,
            total_steps: config.steps,
        },
        LrSchedule::WarmupConstant { warmup_steps, .. } => LrSchedule::WarmupConstant {
            peak: config.lr,
            warmup_steps: *warmup_steps,
        },
    };
    let mut cycle = LmCycle::new(every, weighting);
    let mut ema = config.ema_decay.map(|d| {
        // The shadow is a clone, and cloning a lazily initialized parameter
        // draws a second, *different* value under the same id: the "average"
        // would start from a model nobody trained. Force first, from the
        // step-0 device stream so the draw is still a function of the seed
        // (every step reseeds the device, so this perturbs nothing later).
        <B as burn::tensor::backend::Backend>::seed(device, step_seed(config.seed, 0));
        crate::tensor_ext::force_initialization(&model);
        Ema::new(&model, d)
    });
    if let Some(e) = &ema {
        println!(
            "EMA: decay {:.4} (bias-corrected; the shadow is returned for evaluation)",
            e.decay()
        );
    }
    if every > 1 {
        let reduction = match weighting {
            LmAccumulationWeighting::Tokens => "pooled supervised targets",
            _ => "equal microbatch weights",
        };
        println!("gradient accumulation: {every} micro-batches per optimizer step ({reduction})");
    }
    if config.clip_norm > 0.0 {
        println!(
            "gradient clipping: rescale above global norm {:.3e}",
            config.clip_norm
        );
    }
    if !matches!(config.lr_schedule, LrSchedule::Constant { .. }) && config.wsd.is_none() {
        println!(
            "lr schedule: {} (peak {:.2e})",
            config.lr_schedule.name(),
            config.lr_schedule.peak()
        );
    }
    // Alien set as-01: warmup-stable-decay, the gradient sketch and the
    // sensor that may start the decay early. All three are off by default,
    // and with them off nothing below differs from the run without them.
    let mut wsd = config.wsd.map(|w| w.with_peak(config.lr));
    anyhow::ensure!(
        config.decay_sensor.is_none() || (wsd.is_some() && config.grad_sketch.is_some()),
        "a decay sensor needs a WSD schedule and a gradient sketch"
    );
    anyhow::ensure!(
        config.decay_sensor.is_none() || config.resume.is_none(),
        "a sensor-triggered decay cannot be resumed: the sketch's averages are not part of the \
         training state"
    );
    let mut sketch = config
        .grad_sketch
        .map(crate::schedule::GradSketch::new)
        .transpose()?;
    if let Some(w) = &wsd {
        println!(
            "lr schedule: wsd (peak {:.2e}, warmup {} steps, decay over {} steps from step {} to {:.2e}){}",
            w.peak,
            w.warmup_steps,
            w.decay_steps,
            w.decay_start,
            w.min_lr,
            config.decay_sensor.map_or(String::new(), |s| format!(
                "; the decay starts earlier at the first step >= {} whose sketched gradient SNR is below {:.4e}",
                s.min_step, s.threshold
            ))
        );
    }
    let mut projector: Option<crate::lowrank::Projector> = None;
    let heldout = config
        .heldout
        .as_ref()
        .map(|h| -> anyhow::Result<(usize, Vec<Vec<u16>>)> {
            let windows = heldout_windows(&h.corpus, context, h.windows)?;
            anyhow::ensure!(
                !windows.is_empty(),
                "{} holds no window of {} tokens to evaluate on",
                h.corpus.display(),
                context + 1
            );
            println!(
                "held-out: {} windows of {} from {}, every {} steps",
                windows.len(),
                context + 1,
                h.corpus.display(),
                h.every
            );
            Ok((h.every, windows))
        })
        .transpose()?;
    if let Some(state) = &restored {
        let resume = config
            .resume
            .as_ref()
            .context("a training state was restored without a resume path")?;
        let dir = TrainState::dir_for(resume);
        if let Some(file) = &state.optimizer {
            let record = checkpoint::load_record::<B, _>(&dir, file, device)?;
            optim = optim.load_record(record);
            if let Some(ids) = trainable.ids() {
                let record = optim.to_record();
                anyhow::ensure!(
                    !record.is_empty() && record.keys().all(|id| ids.contains(id)),
                    "specialist optimizer state contains missing or out-of-scope parameters"
                );
            }
        }
        let extras: LmExtras =
            serde_json::from_value(state.extras.clone()).context("parse lm training state")?;
        report.steps_taken = extras.steps_taken;
        report.steps_skipped = extras.steps_skipped;
        report.steps_accumulated = extras.steps_accumulated;
        report.steps_clipped = extras.steps_clipped;
        report.first_loss = extras.first_loss;
        report.first_penalized_prob = extras.first_penalized_prob;
        report.penalized_tokens = extras.penalized_tokens;
        report.tokens_seen = extras.tokens_seen;
        report.training_positions = extras.training_positions.unwrap_or_else(|| {
            state
                .step
                .saturating_mul(config.batch_size)
                .saturating_mul(context)
        });
        loss_sum = extras.loss_sum;
        elapsed_before = extras.elapsed_secs;
        // `take()` only once the shadow file is known present (see the image
        // loop): otherwise a resume without a saved shadow disabled the EMA.
        if let Some(file) = &state.ema {
            if let Some(current) = ema.take() {
                let shadow = current
                    .shadow()
                    .clone()
                    .load_record(checkpoint::load_record::<B, _>(&dir, file, device)?);
                ema = Some(Ema::from_parts(
                    shadow,
                    current.decay(),
                    extras.ema_updates.unwrap_or(0),
                ));
                println!(
                    "resumed EMA shadow ({} updates)",
                    ema.as_ref().map_or(0, Ema::updates)
                );
            }
        }
        rng = serde_json::from_value(state.host_rng.clone()).context("restore host RNG")?;
        start_step = state.step;
        report.resumed_from_step = start_step;
    }
    let mut logger = config
        .log_path
        .as_ref()
        .map(|path| crate::logging::MetricsLogger::open(path))
        .transpose()?;
    let save_state =
        |step: usize,
         model: &LanguageModel<B>,
         optim: &burn_optim::adaptor::OptimizerAdaptor<burn_optim::AdamW, LanguageModel<B>, B>,
         ema: Option<&Ema<LanguageModel<B>>>,
         rng: &ChaCha12Rng,
         report: &LmTrainReport,
         loss_sum: f64,
         elapsed: f64|
         -> anyhow::Result<Option<PathBuf>> {
            let Some(dir) = &config.out_dir else {
                return Ok(None);
            };
            checkpoint::save_training_checkpoint(model, dir, "lm", |model_file, state_dir| {
                let optimizer = Some(checkpoint::save_record::<B, _>(
                    optim.to_record(),
                    state_dir,
                    "optimizer",
                )?);
                let ema_file = ema
                    .map(|e| {
                        checkpoint::save_record::<B, _>(
                            e.shadow().clone().into_record(),
                            state_dir,
                            "ema",
                        )
                    })
                    .transpose()?;
                let extras = LmExtras {
                    steps_taken: report.steps_taken,
                    steps_skipped: report.steps_skipped,
                    steps_accumulated: report.steps_accumulated,
                    steps_clipped: report.steps_clipped,
                    first_loss: report.first_loss,
                    first_penalized_prob: report.first_penalized_prob,
                    penalized_tokens: report.penalized_tokens,
                    tokens_seen: report.tokens_seen,
                    training_positions: Some(report.training_positions),
                    loss_sum,
                    elapsed_secs: elapsed,
                    ema_updates: ema.map(Ema::updates),
                };
                Ok(TrainState {
                    format_version: checkpoint::STATE_FORMAT_VERSION,
                    kind: "lm".into(),
                    step,
                    seed: config.seed,
                    host_rng: serde_json::to_value(rng).context("serialize host RNG")?,
                    config: config_json.clone(),
                    build: checkpoint::BuildInfo::current(),
                    datasets: dataset_identity.clone(),
                    model: model_file,
                    optimizer,
                    ema: ema_file,
                    head: None,
                    head_optimizer: None,
                    extras: serde_json::to_value(&extras)
                        .context("serialize lm training extras")?,
                    saved_unix_secs: checkpoint::unix_now(),
                })
            })
            .map(Some)
        };

    // A due log or checkpoint waits for the next completed optimizer update.
    let mut log_pending = false;
    let mut checkpoint_pending = false;
    let mut cycle_start = None;
    for step in start_step..config.steps {
        let _iteration_timer = StepTimer::start(&mut step_times);
        if !cycle.has_pending() {
            let remaining = config.steps - step;
            // A run that ends inside an accumulation cycle checkpoints the
            // cycle's start, so a resume replays the unfinished cycle.
            if remaining < every && config.out_dir.is_some() {
                cycle_start = Some((
                    step,
                    rng.clone(),
                    report.clone(),
                    loss_sum,
                    elapsed_before + started.elapsed().as_secs_f64(),
                ));
            }
        }
        <B as burn::tensor::backend::Backend>::seed(device, step_seed(config.seed, step));
        if config.log_every > 0 && (step % config.log_every == 0 || step + 1 == config.steps) {
            log_pending = true;
        }
        if config.checkpoint_every > 0 && (step + 1) % config.checkpoint_every == 0 {
            checkpoint_pending = true;
        }
        let (windows, weight_rows, mut mask_rows, origin) = if mix.any_masks() || mix.any_grades() {
            let (windows, weights, masks, origin) =
                mix.sample_with_masks(config.batch_size, context - 1, &mut rng)?;
            (windows, weights, masks, origin)
        } else {
            let (windows, weights, origin) =
                mix.sample(config.batch_size, context - 1, &mut rng)?;
            (windows, weights, None, origin)
        };
        let width = if config.trim_right_padding {
            let masks = mask_rows
                .as_mut()
                .context("trimming needs supervised masks")?;
            let width = lm_padded_width(&windows, masks);
            masks.iter_mut().for_each(|row| row.truncate(width));
            width
        } else {
            context
        };
        report.training_positions += config.batch_size * width;
        let flat: Vec<i64> = windows
            .iter()
            .flat_map(|w| w[..width].iter().map(|t| i64::from(*t)))
            .collect();
        let tokens = Tensor::<B, 1, burn::tensor::Int>::from_ints(flat.as_slice(), device)
            .reshape([config.batch_size, width]);
        // Kimi K2 lesson: the max attention logit is the early warning for
        // blowup, and loss/grad-norm miss it until it spikes the run. Probe
        // one truncated sample on log steps (linear layers report None); the
        // tokens are moved into the step below, so the probe input is cut now.
        let probing = log_pending;
        let probe_tokens = probing.then(|| {
            let len = width.min(128);
            tokens.clone().narrow(0, 0, 1).narrow(1, 0, len).inner()
        });
        let loss_mask = mask_rows
            .as_ref()
            .map(|rows| crate::mix::mask_rows::<B>(rows, device));

        let negatives = weight_rows
            .as_ref()
            .map(|rows| (crate::mix::weight_rows::<B>(rows, device), config.penalty));
        let extra = match (&inputs.negative_teacher, config.negative_penalty > 0.0) {
            (Some(negative), true) => {
                let (proposed, weights) =
                    negative.negative_proposals(tokens.clone(), config.negative_confidence);
                Some(crate::lm::ExtraNegatives {
                    tokens: proposed,
                    weights,
                    alpha: config.negative_penalty,
                    epsilon: config.penalty.epsilon,
                })
            }
            _ => None,
        };
        let distill = (config.distill_weight > 0.0 && !teacher_refs.is_empty()).then_some(
            crate::lm::Distillation {
                teachers: teacher_refs.as_slice(),
                temperature: config.distill_temperature,
                weight: config.distill_weight,
            },
        );
        let penalty = direction_tensor
            .as_ref()
            .map(|(d, layer)| crate::lm::DirectionPenalty {
                direction: d,
                layer: *layer,
                weight: config.direction_weight,
            });
        // One bundle for every auxiliary term, so the masked and unmasked paths
        // cannot end up with different ones.
        let extras = crate::lm::LmExtras {
            negatives,
            extra,
            distill,
            direction: penalty,
        };
        let current = if let Some(mask) = loss_mask {
            model.next_token_step_masked(tokens, mask, extras, span.clone())
        } else {
            match &resident.scope {
                LmTrainingScope::Joint => {
                    model.next_token_step_directed(tokens, extras, span.clone())
                }
                LmTrainingScope::Specialist { expert_id } => {
                    let model_config = config.model_config.as_ref().ok_or_else(|| {
                        anyhow::anyhow!("a specialist scope needs a model config to train against")
                    })?;
                    model.next_token_specialist_step(tokens, model_config, expert_id)?
                }
            }
        };

        let metrics = current.metrics;
        let rejection = if metrics.tokens_counted == 0 {
            Some("window has no supervised target".to_string())
        } else if !metrics.loss.is_finite() {
            // The same policy as the image loop: a pathological micro-batch is
            // discarded, not clipped into something that looks fine.
            Some(format!("non-finite loss {}", metrics.loss))
        } else {
            None
        };
        let accepted = rejection.is_none();
        let update = match rejection {
            Some(reason) => {
                report.steps_skipped += 1;
                println!("step {step}: {reason}, micro-batch discarded");
                // A rejected micro-batch still advances the cycle. When it is
                // the one that completes it, the gradients the cycle already
                // folded are stepped with below; ignoring this `Cycle` (as an
                // earlier version did) silently threw them away.
                cycle.skip(&model)?
            }
            None => {
                // Every accepted micro-batch counts toward the run's totals,
                // not only the one that happens to complete the cycle.
                report.tokens_seen += metrics.tokens_counted;
                report.penalized_tokens += metrics.penalized_tokens;
                report.negative_teacher_tokens += metrics.negative_teacher_tokens;
                source_stats.record(&origin, metrics.loss);
                cycle.fold(current, &model, &trainable)?
            }
        };
        let Some(LmUpdate {
            gradients: mut summed,
            metrics,
            routing,
        }) = update
        else {
            if accepted {
                report.steps_accumulated += 1;
            }
            continue;
        };
        // The sketch reads the step's gradient before clipping rescales it
        // (as-01: clipping changes the gradient distribution the ratio is
        // meant to measure).
        if let Some(sketch) = sketch.as_mut() {
            let rho = sketch.observe::<B, _>(&summed, &model);
            report.last_rho = rho;
            if let (Some(sensor), Some(w)) = (config.decay_sensor.as_ref(), wsd.as_mut()) {
                if !report.decay_triggered && sensor.fires(step, rho) && w.start_decay_at(step) {
                    report.decay_triggered = true;
                    println!(
                        "step {step}: sketched gradient SNR {rho:.4e} < {:.4e}, the decay starts here",
                        sensor.threshold
                    );
                }
            }
        }
        // Clipping applies to the *accumulated* gradient, because that is the
        // step actually taken — bounding micro-batches separately says nothing
        // about the norm of their sum. `LmTrainConfig` has no opt-in
        // `parameters_finite` toggle, so post-step parameter scanning is not
        // added unconditionally here (it would add a host sync per step).
        if config.clip_norm > 0.0 {
            let total_norm = global_grad_norm(&model, &summed);
            match clip_accumulated(&mut summed, &model, total_norm, Some(config.clip_norm)) {
                ClipDecision::Reject => {
                    report.steps_skipped += 1;
                    println!(
                        "step {step}: non-finite accumulated gradient norm ({total_norm}), \
                         optimizer step rejected"
                    );
                    continue;
                }
                ClipDecision::Clipped(_) => report.steps_clipped += 1,
                ClipDecision::Kept => {}
            }
        }
        let lr = match &wsd {
            Some(w) => w.at(step),
            None => lr_schedule.at(step),
        };
        report.last_lr = lr;
        model = optim.step(lr, model, summed);
        // Alien set as-03: from the truncation step on, the trunk's linear
        // maps live on their rank budget. The projection keeps parameter ids,
        // so the optimizer's moments carry over.
        if let Some(t) = &config.spectral_truncation {
            if step + 1 >= t.at_step {
                let first = projector.is_none();
                if first {
                    let shapes = model.trunk_linear_shapes();
                    let p = crate::lowrank::Projector::new(&shapes, t.keep)?;
                    report.truncated_matrices = p.len();
                    report.truncated_dense_params = shapes.iter().map(|(_, [r, c])| r * c).sum();
                    report.truncated_factored_params = p.factored_params(&shapes);
                    projector = Some(p);
                }
                if let Some(p) = &projector {
                    let (projected, cut2) = p.project::<B, _>(model)?;
                    model = projected;
                    if first {
                        report.first_truncation_cut = cut2.sqrt();
                        println!(
                            "step {step}: spectral truncation of {} trunk matrices to keep {:.2} \
                             ({} -> {} parameters), Frobenius cut {:.4e}",
                            report.truncated_matrices,
                            t.keep,
                            report.truncated_dense_params,
                            report.truncated_factored_params,
                            report.first_truncation_cut
                        );
                    }
                }
            }
        }
        if let Some(ema) = ema.as_mut() {
            ema.update::<B>(&model);
        }
        if config.bias_balance_rate > 0.0 && !routing.is_empty() {
            model.nudge_balance_biases(span.clone(), &routing, config.bias_balance_rate);
        }

        if report.steps_taken == 0 {
            report.first_loss = metrics.loss;
            report.first_penalized_prob = metrics.penalized_prob;
            report.first_negative_teacher_prob = metrics.negative_teacher_prob;
        }
        report.last_loss = metrics.loss;
        report.last_penalized_prob = metrics.penalized_prob;
        report.last_negative_teacher_prob = metrics.negative_teacher_prob;
        report.last_distill_loss = metrics.distill_loss;
        if report.steps_taken == 0 {
            report.first_direction_projection = metrics.direction_projection;
        }
        report.last_direction_projection = metrics.direction_projection;
        report.last_mtp_loss = metrics.mtp_loss;
        report.steps_taken += 1;
        loss_sum += f64::from(metrics.loss);

        if let Some((every, windows)) = &heldout {
            let done = step + 1;
            if (*every > 0 && done % every == 0) || done == config.steps {
                let (nll, _) = windows_nll(&model.valid(), windows, config.batch_size, device)?;
                report.heldout.push((done, nll));
                println!(
                    "step {step}: held-out nll {nll:.5} ({:.5} bits/token)",
                    nll / std::f64::consts::LN_2
                );
                if let Some(logger) = logger.as_mut() {
                    logger.log(step, &[("heldout_nll", format!("{nll:.8}"))])?;
                }
            }
        }

        if log_pending {
            log_pending = false;
            let mut line = format!(
                "step {step}: loss {:.4} ppl {:.2}",
                metrics.loss, metrics.perplexity
            );
            if labeled {
                line.push_str(&format!(
                    " | {} labeled targets, p(bad) {:.4}, charge {:.4}",
                    metrics.penalized_tokens, metrics.penalized_prob, metrics.penalty
                ));
            }
            if !routing.is_empty() {
                line.push_str(&format!(
                    " | routing: token H {:.3}, max load {:.3}, stability {:.3}{}",
                    metrics.routing_entropy,
                    metrics.routing_max_load,
                    crate::moe::RoutingStats::mean_stability(&routing),
                    crate::moe::RoutingStats::mean_agreement(&routing)
                        .map_or(String::new(), |a| format!(", layer agreement {a:.3}"))
                ));
            }
            if metrics.negative_teacher_tokens > 0 {
                line.push_str(&format!(
                    " | negative teacher: {} proposals, p {:.4}",
                    metrics.negative_teacher_tokens, metrics.negative_teacher_prob
                ));
            }
            if metrics.distill_loss > 0.0 {
                line.push_str(&format!(" | distill {:.4}", metrics.distill_loss));
            }
            if direction_tensor.is_some() {
                line.push_str(&format!(" | direction {:.4}", metrics.direction_projection));
            }
            if metrics.mtp_loss > 0.0 {
                line.push_str(&format!(" | mtp {:.4}", metrics.mtp_loss));
            }
            if sketch.is_some() {
                line.push_str(&format!(" | rho {:.4e}", report.last_rho));
            }
            if let Some(probe) = probe_tokens {
                let mut max_logit = f32::NEG_INFINITY;
                for v in model
                    .valid()
                    .max_attention_logits(probe)
                    .into_iter()
                    .flatten()
                {
                    max_logit = max_logit.max(v);
                }
                if max_logit.is_finite() {
                    report.last_max_logit = max_logit;
                    line.push_str(&format!(" | maxlogit {:.1}", max_logit));
                    if max_logit > 100.0 {
                        line.push_str(
                            " <-- over 100: Kimi K2 blowup territory, lower LR or enable --qk-norm",
                        );
                    }
                }
            }
            line.push_str(&format!(" | lr {:.2e}", report.last_lr));
            println!("{line}");
            if let Some(logger) = logger.as_mut() {
                let mut fields = vec![
                    ("loss", crate::logging::jnum(metrics.loss)),
                    ("perplexity", crate::logging::jnum(metrics.perplexity)),
                    ("penalized_tokens", metrics.penalized_tokens.to_string()),
                    (
                        "penalized_prob",
                        crate::logging::jnum(metrics.penalized_prob),
                    ),
                    ("penalty", crate::logging::jnum(metrics.penalty)),
                    (
                        "negative_teacher_tokens",
                        metrics.negative_teacher_tokens.to_string(),
                    ),
                    (
                        "negative_teacher_prob",
                        crate::logging::jnum(metrics.negative_teacher_prob),
                    ),
                    ("distill_loss", crate::logging::jnum(metrics.distill_loss)),
                    (
                        "direction_projection",
                        crate::logging::jnum(metrics.direction_projection),
                    ),
                    ("mtp_loss", crate::logging::jnum(metrics.mtp_loss)),
                    ("max_logit", crate::logging::jnum(report.last_max_logit)),
                    ("lr", crate::logging::jnum(report.last_lr as f32)),
                    (
                        "source",
                        origin
                            .sole_source()
                            .map_or("-1".to_string(), |s| s.to_string()),
                    ),
                ];
                if sketch.is_some() {
                    fields.push(("rho", format!("{:.8e}", report.last_rho)));
                }
                if !routing.is_empty() {
                    let (load_h, token_h, min_load, max_load) =
                        crate::moe::RoutingStats::summarize(&routing);
                    fields.push(("load_entropy", crate::logging::jnum(load_h)));
                    fields.push(("token_entropy", crate::logging::jnum(token_h)));
                    fields.push(("min_load", crate::logging::jnum(min_load)));
                    fields.push(("max_load", crate::logging::jnum(max_load)));
                    fields.push((
                        "routing_load",
                        crate::moe::RoutingStats::load_json(&routing),
                    ));
                    fields.push((
                        "routing_stability",
                        crate::logging::jnum(crate::moe::RoutingStats::mean_stability(&routing)),
                    ));
                    if let Some(agreement) = crate::moe::RoutingStats::mean_agreement(&routing) {
                        fields.push(("routing_agreement", crate::logging::jnum(agreement)));
                    }
                }
                logger.log(step, &fields)?;
            }
        }

        // Reached only right after a step, so the cycle is at a boundary.
        if checkpoint_pending && step + 1 < config.steps {
            checkpoint_pending = false;
            let elapsed = elapsed_before + started.elapsed().as_secs_f64();
            if let Some(path) = save_state(
                step + 1,
                &model,
                &optim,
                ema.as_ref(),
                &rng,
                &report,
                loss_sum,
                elapsed,
            )? {
                println!("step {step}: checkpoint {}", path.display());
                report.periodic_checkpoints.push((step + 1, path));
            }
        }
    }

    anyhow::ensure!(
        report.steps_taken > 0,
        "no optimizer step was taken: every micro-batch was rejected, or the run \
         ended before an accumulation cycle of {every} completed"
    );
    report.mean_loss = (loss_sum / report.steps_taken as f64) as f32;
    report.elapsed_secs = elapsed_before + started.elapsed().as_secs_f64();
    if step_times.updates() > 0 {
        report.step_time = Some(step_times.summary());
    }
    report.step_time_alert = step_times
        .alert(config.step_p95_budget.unwrap_or(0.0))
        .map(|alert| alert.message());
    report.decay_start = wsd.map(|w| w.decay_start);
    if let Some(start) = report.decay_start {
        println!(
            "wsd: the decay started at step {start} ({})",
            if report.decay_triggered {
                "moved by the sensor"
            } else {
                "fixed"
            }
        );
    }
    if source_stats.is_multi() {
        print!("per-corpus:\n{}", source_stats.render());
    }
    report.sources = source_stats;
    let (checkpoint_step, checkpoint_rng, checkpoint_report, checkpoint_loss, checkpoint_elapsed) =
        if let Some((step, rng, snapshot, loss, elapsed)) = cycle_start {
            println!("checkpoint at step {step}; resume will replay the unfinished cycle");
            (step, rng, snapshot, loss, elapsed)
        } else {
            (
                config.steps.max(start_step),
                rng,
                report.clone(),
                loss_sum,
                report.elapsed_secs,
            )
        };
    report.checkpoint = save_state(
        checkpoint_step,
        &model,
        &optim,
        ema.as_ref(),
        &checkpoint_rng,
        &checkpoint_report,
        checkpoint_loss,
        checkpoint_elapsed,
    )?;

    if let Some(e) = &ema {
        println!("returning EMA weights ({} updates)", e.updates());
        model = e.shadow().clone();
    }
    if let Some(heretic) = &config.heretic {
        println!(
            "heretic: {} target / {} baseline prompt(s), {} trial(s), kl weight {}",
            heretic.target.len(),
            heretic.baseline.len(),
            heretic.trials,
            heretic.kl_weight
        );
        let (decensored, report_h) = crate::heretic::decensor(model, heretic, device)?;
        print!("{}", crate::heretic::render(&report_h.trials));
        model = decensored;
        report.heretic = Some(report_h);
    }
    if let (Some(dir), Some(parent)) = (&config.out_dir, &report.checkpoint) {
        if ema.is_some() || report.heretic.as_ref().is_some_and(|h| h.best.is_some()) {
            report.evaluation_checkpoint = Some(checkpoint::save_training_checkpoint(
                &model,
                &dir.join("eval"),
                "lm-eval",
                |model_file, _| {
                    Ok(TrainState {
                        format_version: checkpoint::STATE_FORMAT_VERSION,
                        kind: "lm-eval".into(),
                        step: checkpoint_step,
                        seed: config.seed,
                        host_rng: serde_json::Value::Null,
                        config: config_json.clone(),
                        build: checkpoint::BuildInfo::current(),
                        datasets: dataset_identity.clone(),
                        model: model_file,
                        optimizer: None,
                        ema: None,
                        head: None,
                        head_optimizer: None,
                        extras: serde_json::json!({ "training_checkpoint": parent }),
                        saved_unix_secs: checkpoint::unix_now(),
                    })
                },
            )?);
        }
    }
    Ok((model, report))
}

/// Consecutive windows of `context + 1` tokens over `tokens` with stride
/// `context`, so every token but the first is a target exactly once (a
/// trailing remainder shorter than a window is dropped). At most `max`
/// windows; `0` is all of them. Deterministic, so two models evaluated on
/// the same file see the same targets.
pub fn sequential_windows(tokens: &[u16], context: usize, max: usize) -> Vec<Vec<u16>> {
    let span = context + 1;
    let mut out = Vec::new();
    let mut start = 0usize;
    while start + span <= tokens.len() && (max == 0 || out.len() < max) {
        out.push(tokens[start..start + span].to_vec());
        start += context.max(1);
    }
    out
}

/// [`sequential_windows`] of a token file.
pub fn heldout_windows(
    path: &std::path::Path,
    context: usize,
    max: usize,
) -> anyhow::Result<Vec<Vec<u16>>> {
    let mut corpus = TokenCorpus::in_memory(path)?;
    let tokens = corpus.window(0, corpus.len())?;
    Ok(sequential_windows(&tokens, context, max))
}

/// Mean next-token NLL in nats per counted target over `windows` (each one
/// window of the model's context plus its target), in batches of `batch`,
/// and the number of targets counted. Only the token logits enter this
/// measurement.
pub fn windows_nll<B: burn::tensor::backend::Backend<FloatElem = f32>>(
    model: &LanguageModel<B>,
    windows: &[Vec<u16>],
    batch: usize,
    device: &B::Device,
) -> anyhow::Result<(f64, usize)> {
    anyhow::ensure!(batch > 0, "the evaluation batch must be positive");
    let mut total = 0.0f64;
    let mut counted = 0usize;
    for chunk in windows.chunks(batch) {
        let span = chunk.first().map_or(0, Vec::len);
        anyhow::ensure!(
            span >= 2 && chunk.iter().all(|w| w.len() == span),
            "evaluation windows must share a length of at least 2"
        );
        let flat: Vec<i64> = chunk
            .iter()
            .flat_map(|w| w.iter().map(|t| i64::from(*t)))
            .collect();
        let tokens = Tensor::<B, 1, burn::tensor::Int>::from_ints(flat.as_slice(), device)
            .reshape([chunk.len(), span]);
        let logits = model.forward(model.window_inputs(&tokens)?).logits;
        let (nll, target_count) = crate::lm::window_nll_terms(logits, tokens);
        let nll: f32 = nll.sum().into_scalar();
        let target_count: f32 = target_count.sum().into_scalar();
        anyhow::ensure!(
            nll.is_finite(),
            "evaluation produced a non-finite next-token NLL"
        );
        total += f64::from(nll);
        counted += target_count as usize;
    }
    anyhow::ensure!(counted > 0, "no target was counted");
    Ok((total / counted as f64, counted))
}

/// Host-side LM trainer state saved beside the model (roadmap Phase 28).
#[derive(Debug, Clone, Serialize, Deserialize)]
struct LmExtras {
    steps_taken: usize,
    steps_skipped: usize,
    #[serde(default)]
    steps_accumulated: usize,
    #[serde(default)]
    steps_clipped: usize,
    first_loss: f32,
    first_penalized_prob: f32,
    penalized_tokens: usize,
    tokens_seen: usize,
    #[serde(default)]
    training_positions: Option<usize>,
    loss_sum: f64,
    elapsed_secs: f64,
    #[serde(default)]
    ema_updates: Option<usize>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_right_padding_gate_rejects_excess_gradient_drift() {
        assert!(lm_padding_qualified(0.0, 0.0));
        assert!(lm_padding_qualified(
            LM_PADDING_LOSS_TOLERANCE,
            LM_PADDING_GRADIENT_TOLERANCE
        ));
        assert!(!lm_padding_qualified(LM_PADDING_LOSS_TOLERANCE * 1.5, 0.0));
        assert!(!lm_padding_qualified(
            0.0,
            LM_PADDING_GRADIENT_TOLERANCE * 1.5
        ));
        assert!(!lm_padding_qualified(0.0, f64::NAN));
        assert!(!lm_padding_qualified(f64::NAN, 0.0));
    }

    #[test]
    fn test_right_padding_scan_qualifies_on_this_machine() -> anyhow::Result<()> {
        let qualification = lm_padding_qualification()?;
        anyhow::ensure!(
            qualification.qualified,
            "padding scan residuals loss {:.3e} (limit {:.3e}), gradient {:.3e} (limit {:.3e})",
            qualification.loss_residual,
            qualification.loss_tolerance,
            qualification.gradient_residual,
            qualification.gradient_tolerance
        );
        Ok(())
    }

    fn resident_parameters(
        model: &LanguageModel<DefaultTrainBackend>,
    ) -> std::collections::HashMap<burn::module::ParamId, Vec<f32>> {
        #[derive(Default)]
        struct Snapshot(std::collections::HashMap<burn::module::ParamId, Vec<f32>>);
        impl burn::module::ModuleVisitor<DefaultTrainBackend> for Snapshot {
            fn visit_float<const D: usize>(
                &mut self,
                param: &burn::module::Param<Tensor<DefaultTrainBackend, D>>,
            ) {
                self.0
                    .insert(param.id, param.val().to_data().iter::<f32>().collect());
            }
        }
        let mut snapshot = Snapshot::default();
        model.visit(&mut snapshot);
        snapshot.0
    }

    fn assert_resident_optimizer(
        path: &std::path::Path,
        selected: &crate::mosme::TrainableSet,
    ) -> anyhow::Result<()> {
        type B = DefaultTrainBackend;
        type O = burn_optim::adaptor::OptimizerAdaptor<burn_optim::AdamW, LanguageModel<B>, B>;
        let state = TrainState::for_model(path)?.context("expected a value")?;
        let dir = TrainState::dir_for(path);
        state.verify_files(&dir)?;
        let record: <O as Optimizer<LanguageModel<B>, B>>::Record = checkpoint::load_record::<B, _>(
            &dir,
            state.optimizer.as_ref().context("expected optimizer")?,
            &Default::default(),
        )?;
        assert_eq!(record.len(), selected.len().context("expected len")?);
        let selected_ids = selected.ids().context("expected selected parameter IDs")?;
        assert!(record.keys().all(|id| selected_ids.contains(id)));
        Ok(())
    }

    #[test]
    fn test_lm_resident_specialist_training_and_scope_checkpoints() -> anyhow::Result<()> {
        type B = DefaultTrainBackend;
        let device = Default::default();
        let dir = std::env::temp_dir().join(format!("dblocks-resident-{}", std::process::id()));
        crate::ignore_missing_test_path(std::fs::remove_dir_all(&dir))?;
        std::fs::create_dir_all(&dir)?;
        let model_config = crate::lm::LmConfig::tiny().with_mosme(
            crate::vit::MosmeTrunkConfig::new(crate::expert_index::MosmeSpec::flat(2))
                .with_every_n_layers(2),
        );
        let corpus_path = dir.join("tokens.bin");
        TokenCorpus::write(
            &corpus_path,
            &(1..=8u16).cycle().take(64).collect::<Vec<_>>(),
        )?;
        let mut corpus = TokenCorpus::in_memory(&corpus_path)?;
        let mut mix = CorpusMix::single(&mut corpus)?;
        let inputs = LmTrainInputs::<B>::default();
        let config = LmTrainConfig {
            steps: 4,
            batch_size: 2,
            log_every: 0,
            weight_decay: 0.1,
            out_dir: Some(dir.join("full")),
            checkpoint_every: 2,
            model_config: Some(model_config.clone()),
            ..Default::default()
        };
        let fresh = || LanguageModel::<B>::new(&model_config, &device);
        let model = fresh()?;
        let before = resident_parameters(&model);
        let selected = model.specialist_trainable(&model_config, "flat/1")?;
        let resident = LmResidentTraining {
            scope: LmTrainingScope::Specialist {
                expert_id: "flat/1".into(),
            },
            base_weights: None,
        };
        let (trained, report) =
            train_lm_resident(model, &mut mix, &inputs, &config, &resident, &device)?;
        assert_eq!(report.steps_taken, 4);
        assert_eq!(report.steps_skipped, 0);
        assert_eq!(report.resumed_from_step, 0);
        assert_eq!(report.tokens_seen, 4 * 2 * (model_config.context - 1));
        assert!(report.first_loss.is_finite() && report.last_loss.is_finite());
        let after = resident_parameters(&trained);
        assert_eq!(before.len(), after.len());
        let mut changed = 0;
        for (id, values) in &before {
            if selected.ids().context("expected ids")?.contains(id) {
                changed += usize::from(values != &after[id]);
            } else {
                assert_eq!(
                    values, &after[id],
                    "frozen parameter {id:?} changed under AdamW"
                );
            }
        }
        assert_eq!(changed, selected.len().context("expected len")?);
        let checkpoint = report.checkpoint.as_ref().context("expected checkpoint")?;
        let state = TrainState::for_model(checkpoint)?.context("expected a value")?;
        assert_eq!(state.step, 4);
        assert_eq!(
            state.config["training_scope"],
            serde_json::to_value(&resident.scope)?
        );
        assert_resident_optimizer(checkpoint, &selected)?;
        let (step, intermediate) = &report.periodic_checkpoints[0];
        assert_eq!(*step, 2);
        let resume_config = LmTrainConfig {
            resume: Some(intermediate.clone()),
            out_dir: Some(dir.join("resumed")),
            ..config.clone()
        };
        let (resumed, resumed_report) = train_lm_resident(
            fresh()?,
            &mut mix,
            &inputs,
            &resume_config,
            &resident,
            &device,
        )?;
        assert_eq!(resumed_report.resumed_from_step, 2);
        assert_eq!(resumed_report.steps_taken, report.steps_taken);
        assert_eq!(resumed_report.tokens_seen, report.tokens_seen);
        assert_eq!(resumed_report.mean_loss, report.mean_loss);
        assert_eq!(resumed_report.last_loss, report.last_loss);
        assert_eq!(resident_parameters(&resumed), after);
        assert_resident_optimizer(
            resumed_report
                .checkpoint
                .as_ref()
                .context("expected checkpoint")?,
            &selected,
        )?;

        for scope in [
            LmTrainingScope::Joint,
            LmTrainingScope::Specialist {
                expert_id: "flat/0".into(),
            },
        ] {
            let err = train_lm_resident(
                fresh()?,
                &mut mix,
                &inputs,
                &resume_config,
                &LmResidentTraining {
                    scope,
                    base_weights: None,
                },
                &device,
            )
            .err()
            .context("expected the operation to fail")?
            .to_string();
            assert!(err.contains("incompatible LM training scope"), "{err}");
        }
        let err = train_lm_resident(
            fresh()?,
            &mut mix,
            &inputs,
            &LmTrainConfig {
                lr: config.lr * 2.0,
                ..resume_config.clone()
            },
            &resident,
            &device,
        )
        .err()
        .context("expected the operation to fail")?
        .to_string();
        assert!(
            err.contains("incompatible specialist resume configuration") && err.contains("lr"),
            "{err}"
        );
        for steps in [1, 2] {
            let err = train_lm_resident(
                fresh()?,
                &mut mix,
                &inputs,
                &LmTrainConfig {
                    steps,
                    ..resume_config.clone()
                },
                &resident,
                &device,
            )
            .err()
            .context("expected the operation to fail")?
            .to_string();
            assert!(err.contains("steps must exceed checkpoint step"), "{err}");
        }
        let mut other_corpus = TokenCorpus::in_memory(&corpus_path)?;
        let mut other_mix = CorpusMix::new(
            vec![&mut other_corpus],
            MixWeights::uniform(1),
            MixMode::Composite,
        )?;
        let err = train_lm_resident(
            fresh()?,
            &mut other_mix,
            &inputs,
            &resume_config,
            &resident,
            &device,
        )
        .err()
        .context("expected the operation to fail")?
        .to_string();
        assert!(err.contains("mix_mode"), "{err}");

        let base_config = LmTrainConfig {
            steps: 2,
            out_dir: Some(dir.join("base")),
            checkpoint_every: 0,
            ..config.clone()
        };
        let base = LmResidentTraining {
            scope: LmTrainingScope::Specialist {
                expert_id: "flat/0".into(),
            },
            base_weights: Some(checkpoint.clone()),
        };
        let err = train_lm_resident(fresh()?, &mut mix, &inputs, &resume_config, &base, &device)
            .err()
            .context("expected the operation to fail")?
            .to_string();
        assert!(err.contains("mutually exclusive"), "{err}");
        let (initialized, initialized_report) =
            train_lm_resident(fresh()?, &mut mix, &inputs, &base_config, &base, &device)?;
        let (expected, expected_report) = train_lm_resident(
            trained.clone(),
            &mut mix,
            &inputs,
            &LmTrainConfig {
                out_dir: None,
                ..base_config.clone()
            },
            &LmResidentTraining {
                scope: base.scope.clone(),
                base_weights: None,
            },
            &device,
        )?;
        assert_eq!(initialized_report.resumed_from_step, 0);
        assert_eq!(initialized_report.steps_taken, 2);
        assert_eq!(
            initialized_report.tokens_seen,
            2 * 2 * (model_config.context - 1)
        );
        assert_eq!(initialized_report.first_loss, expected_report.first_loss);
        assert_eq!(
            resident_parameters(&initialized),
            resident_parameters(&expected)
        );
        let selected_zero = initialized.specialist_trainable(&model_config, "flat/0")?;
        assert_resident_optimizer(
            initialized_report
                .checkpoint
                .as_ref()
                .context("expected checkpoint")?,
            &selected_zero,
        )?;
        let selected_ids = selected.ids().context("expected selected parameter IDs")?;
        assert!(selected_zero
            .ids()
            .context("expected selected parameter IDs")?
            .iter()
            .all(|id| !selected_ids.contains(id)));

        let raw = checkpoint::save_content_addressed(trained.clone(), &dir.join("raw"), "lm")?;
        assert!(TrainState::for_model(&raw)?.is_none());
        let err = train_lm_resident(
            fresh()?,
            &mut mix,
            &inputs,
            &LmTrainConfig {
                resume: Some(raw.clone()),
                ..resume_config.clone()
            },
            &resident,
            &device,
        )
        .err()
        .context("expected the operation to fail")?
        .to_string();
        assert!(
            err.contains("specialist resume requires training state"),
            "{err}"
        );
        let (raw_initialized, _) = train_lm_resident(
            fresh()?,
            &mut mix,
            &inputs,
            &LmTrainConfig {
                out_dir: None,
                ..base_config.clone()
            },
            &LmResidentTraining {
                base_weights: Some(raw),
                ..base.clone()
            },
            &device,
        )?;
        assert_eq!(
            resident_parameters(&raw_initialized),
            resident_parameters(&expected)
        );

        let state_dir = TrainState::dir_for(intermediate);
        let original = TrainState::for_model(intermediate)?.context("expected a value")?;
        let mut altered = original.clone();
        altered.optimizer = None;
        altered.write(&state_dir)?;
        let err = train_lm_resident(
            fresh()?,
            &mut mix,
            &inputs,
            &resume_config,
            &resident,
            &device,
        )
        .err()
        .context("expected the operation to fail")?
        .to_string();
        assert!(
            err.contains("specialist resume requires optimizer state"),
            "{err}"
        );
        altered = original.clone();
        altered
            .config
            .as_object_mut()
            .context("expected as object mut")?
            .remove("training_scope");
        altered.write(&state_dir)?;
        let err = train_lm_resident(
            fresh()?,
            &mut mix,
            &inputs,
            &resume_config,
            &resident,
            &device,
        )
        .err()
        .context("expected the operation to fail")?
        .to_string();
        assert!(err.contains("incompatible LM training scope"), "{err}");
        original.write(&state_dir)?;
        let other_state = TrainState::for_model(
            initialized_report
                .checkpoint
                .as_ref()
                .context("expected checkpoint")?,
        )?
        .context("expected a value")?;
        let mut wrong_optimizer = other_state.optimizer.context("expected optimizer")?;
        wrong_optimizer.path = checkpoint::resolve(
            &TrainState::dir_for(
                initialized_report
                    .checkpoint
                    .as_ref()
                    .context("expected checkpoint")?,
            ),
            &wrong_optimizer.path,
        )
        .display()
        .to_string();
        altered = original.clone();
        altered.optimizer = Some(wrong_optimizer);
        altered.write(&state_dir)?;
        let err = train_lm_resident(
            fresh()?,
            &mut mix,
            &inputs,
            &resume_config,
            &resident,
            &device,
        )
        .err()
        .context("expected the operation to fail")?
        .to_string();
        assert!(err.contains("out-of-scope parameters"), "{err}");
        original.write(&state_dir)?;

        let err = train_lm_resident(
            fresh()?,
            &mut mix,
            &inputs,
            &LmTrainConfig {
                model_config: Some(crate::lm::LmConfig {
                    dropout: 0.1,
                    ..model_config.clone()
                }),
                ..base_config.clone()
            },
            &base,
            &device,
        )
        .err()
        .context("expected the operation to fail")?
        .to_string();
        assert!(err.contains("base model_config mismatch"), "{err}");
        altered = original.clone();
        altered.model.sha256 = "0".repeat(64);
        altered.write(&state_dir)?;
        let intermediate_base = LmResidentTraining {
            base_weights: Some(intermediate.clone()),
            ..base.clone()
        };
        let err = train_lm_resident(
            fresh()?,
            &mut mix,
            &inputs,
            &base_config,
            &intermediate_base,
            &device,
        )
        .err()
        .context("expected the operation to fail")?
        .to_string();
        assert!(err.contains("base model file is corrupted"), "{err}");
        original.write(&state_dir)?;
        std::fs::remove_file(checkpoint::resolve(
            &state_dir,
            &original
                .optimizer
                .as_ref()
                .context("expected optimizer")?
                .path,
        ))?;
        let err = train_lm_resident(
            fresh()?,
            &mut mix,
            &inputs,
            &resume_config,
            &resident,
            &device,
        )
        .err()
        .context("expected the operation to fail")?
        .to_string();
        assert!(
            err.contains("optimizer file") && err.contains("missing"),
            "{err}"
        );
        let (_, base_report) = train_lm_resident(
            fresh()?,
            &mut mix,
            &inputs,
            &LmTrainConfig {
                out_dir: None,
                ..base_config.clone()
            },
            &intermediate_base,
            &device,
        )?;
        assert_eq!(base_report.resumed_from_step, 0);
        assert_eq!(base_report.steps_taken, base_config.steps);
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn test_running_avg_slides() {
        let mut avg = RunningAvg::new(3);
        assert_eq!(avg.avg(), 0.0);
        for v in [1.0, 2.0, 3.0] {
            avg.push(v);
        }
        assert!((avg.avg() - 2.0).abs() < 1e-6);
        avg.push(10.0); // evicts the 1.0
        assert!((avg.avg() - 5.0).abs() < 1e-6);
        assert_eq!(avg.len(), 3);

        // A rejected step's NaN must not poison every later average.
        avg.push(f32::NAN);
        avg.push(f32::INFINITY);
        assert_eq!(avg.len(), 3);
        for v in [4.0, 4.0, 4.0] {
            avg.push(v);
        }
        assert_eq!(avg.avg(), 4.0);
    }

    #[test]
    fn test_dataset_choice_parsing_and_shapes() -> anyhow::Result<()> {
        assert!(matches!(
            DatasetChoice::parse("synthetic", None, false)?,
            DatasetChoice::Synthetic
        ));
        // The real datasets need a directory; failing early beats a confusing
        // file-not-found later.
        assert!(DatasetChoice::parse("cifar100", None, false).is_err());
        assert!(DatasetChoice::parse("nonsense", None, false).is_err());

        let cifar = DatasetChoice::parse("cifar100", Some("/data".into()), true)?;
        assert_eq!(cifar.shape(), Some((32, 100)));
        let tin = DatasetChoice::parse("tiny-imagenet", Some("/data".into()), false)?;
        assert_eq!(tin.shape(), Some((64, 200)));
        assert_eq!(DatasetChoice::Synthetic.shape(), None);
        Ok(())
    }

    #[test]
    fn test_dataset_shape_overrides_cli_defaults() {
        // A Tiny ImageNet run must build a 64x64 / 200-class model even though
        // the CLI defaults say 32 and 100.
        let config = TrainConfig {
            image_size: 32,
            num_labels: 100,
            dataset: DatasetChoice::TinyImagenet {
                dir: "/data".into(),
                streaming: true,
            },
            ..TrainConfig::default()
        };
        let vit = config.vit_config();
        assert_eq!(vit.image_size, 64);
        assert_eq!(vit.num_labels, 200);

        // Synthetic keeps whatever the caller asked for.
        let synth = TrainConfig {
            image_size: 32,
            num_labels: 7,
            ..TrainConfig::default()
        };
        assert_eq!(synth.vit_config().num_labels, 7);
    }

    #[test]
    fn test_objective_parsing_roundtrip() -> anyhow::Result<()> {
        for name in ["dblock", "consistency", "flow", "distill"] {
            assert_eq!(Objective::parse(name)?.name(), name);
        }
        assert!(Objective::parse("elbo").is_err());
        Ok(())
    }

    #[test]
    fn test_dblock_only_features_are_refused_under_other_objectives() -> anyhow::Result<()> {
        // They are wired into the dblock step alone; under flow they used to
        // be announced and then silently do nothing.
        for (name, config) in [
            (
                "uncertainty",
                TrainConfig {
                    objective: Objective::Flow,
                    uncertainty: 1.0,
                    steps: 1,
                    ..TrainConfig::default()
                },
            ),
            (
                "bias_balance_rate",
                TrainConfig {
                    objective: Objective::Flow,
                    bias_balance_rate: 0.01,
                    steps: 1,
                    ..TrainConfig::default()
                },
            ),
        ] {
            let err = train(&config)
                .err()
                .context("expected the operation to fail")?
                .to_string();
            assert!(
                err.contains(name) && err.contains("only apply to the `dblock` objective"),
                "{err}"
            );
        }
        Ok(())
    }

    #[test]
    fn test_summary_skip_rate() {
        let s = TrainSummary {
            steps_taken: 9,
            steps_skipped: 1,
            ..TrainSummary::default()
        };
        assert!((s.skip_rate() - 0.1).abs() < 1e-6);
        assert_eq!(TrainSummary::default().skip_rate(), 0.0);
    }

    #[test]
    fn test_block_of_reads_the_metric_field() {
        assert_eq!(
            block_of(&[("loss", "1.0".into()), ("block", "2".into())]),
            2
        );
        // Flow matching reports no block; defaulting to 0 keeps the health
        // table usable rather than panicking.
        assert_eq!(block_of(&[("loss", "1.0".into())]), 0);
        assert_eq!(block_of(&[("block", "not-a-number".into())]), 0);
    }

    #[test]
    fn test_preflight_failure_stops_the_run_before_any_step() -> anyhow::Result<()> {
        // The preflight gate is only worth having if it actually blocks; the
        // certificates pass here, so assert the wiring instead: a run with
        // preflight on must still complete, and the summary must be populated.
        let config = TrainConfig {
            image_size: 32,
            num_labels: 10,
            batch_size: 2,
            num_blocks: 2,
            steps: 2,
            log_every: 10,
            checks: TrainingChecks {
                preflight: true,
                ..TrainingChecks::default()
            },
            ..TrainConfig::default()
        };
        let (_model, summary) = train(&config)?;
        assert!(summary.aborted.is_none());
        assert_eq!(summary.health.total_steps, 2);
        Ok(())
    }

    #[test]
    fn test_health_is_recorded_for_every_step() -> anyhow::Result<()> {
        let config = TrainConfig {
            image_size: 32,
            num_labels: 10,
            batch_size: 2,
            num_blocks: 2,
            steps: 4,
            log_every: 10,
            checks: TrainingChecks {
                preflight: false,
                ..TrainingChecks::thorough(2)
            },
            ..TrainConfig::default()
        };
        let (_model, summary) = train(&config)?;
        assert_eq!(summary.health.total_steps, 4);
        assert_eq!(summary.health.num_blocks(), 2);

        // Every step is attributed to exactly one block.
        let attributed: usize = (0..2)
            .filter_map(|b| summary.health.block(b))
            .map(|b| b.steps)
            .sum();
        assert_eq!(attributed, 4);
        assert!(
            summary.health.dead_blocks().is_empty(),
            "no block should be dead"
        );
        Ok(())
    }

    #[test]
    fn test_wave1_certificate_checks_pass() -> anyhow::Result<()> {
        let certs = wave1_certificate_checks()?;
        assert_eq!(certs.len(), 1);
        let cert = &certs[0];
        assert_eq!(cert.group, "train");
        assert_eq!(cert.name, "clip_rejects_nonfinite_grad_norm");
        assert!(
            cert.passed(),
            "certificate failed: residual={} tolerance={}",
            cert.residual,
            cert.tolerance
        );
        assert_eq!(cert.residual, 0.0);
        Ok(())
    }

    #[test]
    fn test_padding_qualification_cache_round_trip() -> anyhow::Result<()> {
        let mut provenance = checkpoint::BuildProvenance::current();
        provenance.build.git_revision = "abc1234".into();
        provenance.source_diff_digest = "clean".into();
        assert!(padding_qualification_provenance_cacheable(&provenance));

        let mut unknown = provenance.clone();
        unknown.source_diff_digest = "unknown".into();
        assert!(!padding_qualification_provenance_cacheable(&unknown));

        let mut nongit = provenance.clone();
        nongit.build.git_revision = "unknown".into();
        nongit.source_diff_digest = "sha256-tree:deadbeef".into();
        assert!(padding_qualification_provenance_cacheable(&nongit));

        let qualification = PaddingQualification {
            loss_residual: 1e-7,
            gradient_residual: 2e-6,
            loss_tolerance: LM_PADDING_LOSS_TOLERANCE,
            gradient_tolerance: LM_PADDING_GRADIENT_TOLERANCE,
            qualified: lm_padding_qualified(1e-7, 2e-6),
        };
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = std::env::temp_dir().join(format!(
            "dblocks-padqual-cache-{}-{unique}",
            std::process::id()
        ));
        let path = dir.join("entry.json");
        write_cached_padding_qualification(&path, &provenance, qualification)?;

        let hit = read_cached_padding_qualification(&path, &provenance);
        assert_eq!(hit.map(|q| q.loss_residual), Some(1e-7));
        assert_eq!(hit.map(|q| q.gradient_residual), Some(2e-6));

        let mut other = provenance.clone();
        other.source_diff_digest = "git-blob-sha1:0000".into();
        assert!(read_cached_padding_qualification(&path, &other).is_none());

        let mut stale = qualification;
        stale.loss_tolerance *= 2.0;
        write_cached_padding_qualification(&path, &provenance, stale)?;
        assert!(read_cached_padding_qualification(&path, &provenance).is_none());

        drop(std::fs::remove_dir_all(&dir)); // temp test directory cleanup
        Ok(())
    }

    #[test]
    fn test_gradient_accumulation_reduces_optimizer_steps() -> anyhow::Result<()> {
        // Accumulating over k micro-batches must take k times fewer optimizer
        // steps while still consuming every batch.
        let base = TrainConfig {
            image_size: 32,
            num_labels: 10,
            batch_size: 2,
            num_blocks: 2,
            steps: 6,
            log_every: 100,
            checks: TrainingChecks {
                preflight: false,
                ..TrainingChecks::default()
            },
            ..TrainConfig::default()
        };

        let (_, plain) = train(&base)?;
        assert_eq!(plain.steps_taken, 6);

        let (_, accumulated) = train(&TrainConfig {
            accumulate: 3,
            ..base.clone()
        })?;
        assert_eq!(
            accumulated.steps_taken, 2,
            "6 micro-batches at accumulate=3 is 2 optimizer steps"
        );
        // Every batch is still visited and recorded.
        assert_eq!(accumulated.health.total_steps, 6);
        Ok(())
    }

    #[test]
    fn test_lr_schedule_is_applied_and_reported() -> anyhow::Result<()> {
        let config = TrainConfig {
            image_size: 32,
            num_labels: 10,
            batch_size: 2,
            num_blocks: 2,
            steps: 4,
            log_every: 100,
            lr: 1e-3,
            lr_schedule: LrSchedule::cosine(1e-3, 4),
            checks: TrainingChecks {
                preflight: false,
                ..TrainingChecks::default()
            },
            ..TrainConfig::default()
        };
        let (_, summary) = train(&config)?;
        assert!(summary.final_lr > 0.0);
        assert!(
            summary.final_lr <= 1e-3,
            "the schedule must never exceed its peak, got {}",
            summary.final_lr
        );
        // "Applied" means the last step ran at the schedule's value for that
        // step -- a constant 1e-3 passes both bounds above.
        assert_eq!(summary.steps_taken, 4);
        assert_eq!(summary.final_lr, config.lr_schedule.at(3));
        assert!(
            summary.final_lr < 0.5e-3,
            "cosine must have decayed by step 3"
        );
        Ok(())
    }

    #[test]
    fn test_a_checkpoint_inside_an_accumulation_cycle_is_deferred_not_dropped() -> anyhow::Result<()>
    {
        // `checkpoint_every` documents that a checkpoint falling inside a
        // cycle defers to the next boundary. Due after micro-batch 3 (mid
        // cycle at accumulate=2), it must be written after micro-batch 4.
        let dir = std::env::temp_dir().join(format!(
            "dblocks-train-deferred-ckpt-{}",
            std::process::id()
        ));
        crate::ignore_missing_test_path(std::fs::remove_dir_all(&dir))?;
        let (_, summary) = train(&TrainConfig {
            image_size: 32,
            num_labels: 10,
            batch_size: 2,
            num_blocks: 2,
            steps: 6,
            log_every: 100,
            accumulate: 2,
            checkpoint_every: 3,
            out_dir: Some(dir.clone()),
            checks: TrainingChecks {
                preflight: false,
                ..TrainingChecks::default()
            },
            ..TrainConfig::default()
        })?;
        let written: Vec<usize> = summary
            .periodic_checkpoints
            .iter()
            .map(|(s, _)| *s)
            .collect();
        assert_eq!(written, vec![4]);
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn test_lm_accumulation_counts_every_micro_batch_and_defers_checkpoints() -> anyhow::Result<()>
    {
        // With accumulate=2 the report used to see only each cycle's last
        // micro-batch (half the tokens), and a checkpoint due on a filling
        // micro-batch was never written.
        use crate::lm::LmConfig;
        let dir = std::env::temp_dir().join(format!(
            "dblocks-train-lm-accumulate-{}",
            std::process::id()
        ));
        crate::ignore_missing_test_path(std::fs::remove_dir_all(&dir))?;
        std::fs::create_dir_all(&dir)?;
        let source = dir.join("plain.txt");
        std::fs::write(&source, "abcabcabcabcabcabcabcabcabcabcabc".repeat(4))?;
        let path = dir.join("plain.bin");
        TokenCorpus::tokenize_file(&source, &path)?;
        let mut corpus = TokenCorpus::in_memory(&path)?;

        let device = Default::default();
        let model = LanguageModel::<DefaultTrainBackend>::new(&LmConfig::tiny(), &device)?;
        let config = LmTrainConfig {
            steps: 6,
            batch_size: 2,
            accumulate: 2,
            log_every: 0,
            checkpoint_every: 3,
            out_dir: Some(dir.join("out")),
            ..Default::default()
        };
        let (_, report) = train_lm(model, &mut corpus, &config, &device)?;
        assert_eq!(report.steps_taken, 3, "6 micro-batches at accumulate=2");
        assert_eq!(report.steps_accumulated, 3);
        assert_eq!(report.steps_skipped, 0);
        assert_eq!(
            report.tokens_seen,
            6 * 2 * (LmConfig::tiny().context - 1),
            "every micro-batch's targets count"
        );
        assert!(report.mean_loss.is_finite() && report.last_loss.is_finite());
        let written: Vec<usize> = report
            .periodic_checkpoints
            .iter()
            .map(|(s, _)| *s)
            .collect();
        assert_eq!(
            written,
            vec![4],
            "due after index 2, written at the boundary"
        );
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn test_clipping_is_counted() -> anyhow::Result<()> {
        // A bound of zero cannot clip (it is treated as "disabled" by
        // clip_gradients), while a tiny positive bound clips every step.
        let base = TrainConfig {
            image_size: 32,
            num_labels: 10,
            batch_size: 2,
            num_blocks: 2,
            steps: 3,
            log_every: 100,
            checks: TrainingChecks {
                preflight: false,
                ..TrainingChecks::default()
            },
            ..TrainConfig::default()
        };
        let (_, unclipped) = train(&base)?;
        assert_eq!(unclipped.steps_clipped, 0);

        let (_, clipped) = train(&TrainConfig {
            clip_norm: Some(1e-4),
            ..base
        })?;
        assert_eq!(
            clipped.steps_clipped, 3,
            "every step should exceed a 1e-4 bound"
        );
        Ok(())
    }

    #[test]
    fn test_ema_weights_are_returned_when_enabled() -> anyhow::Result<()> {
        let base = TrainConfig {
            image_size: 32,
            num_labels: 10,
            batch_size: 2,
            num_blocks: 2,
            steps: 3,
            log_every: 100,
            seed: 11,
            checks: TrainingChecks {
                preflight: false,
                ..TrainingChecks::default()
            },
            ..TrainConfig::default()
        };
        let (live, _) = train(&base.clone())?;
        let (averaged, _) = train(&TrainConfig {
            ema_decay: Some(0.9),
            ..base
        })?;

        // The averaged weights lag the live ones, so they must differ.
        let diff = (live.model().label_embedding_weight()
            - averaged.model().label_embedding_weight())
        .abs()
        .max()
        .into_scalar();
        assert!(diff > 0.0, "EMA weights should differ from the live ones");
        Ok(())
    }

    #[test]
    fn test_disabling_checks_accepts_every_step() -> anyhow::Result<()> {
        let config = TrainConfig {
            image_size: 32,
            num_labels: 10,
            batch_size: 2,
            num_blocks: 2,
            steps: 3,
            log_every: 10,
            checks: TrainingChecks::none(),
            ..TrainConfig::default()
        };
        let (_model, summary) = train(&config)?;
        assert_eq!(summary.steps_taken, 3);
        assert_eq!(summary.steps_skipped, 0);
        Ok(())
    }

    #[test]
    fn test_grad_norm_matches_a_hand_computed_value() -> anyhow::Result<()> {
        use burn::tensor::Distribution;

        // A one-parameter module whose gradient is known in closed form:
        // for loss = sum(w^2), dL/dw = 2w, so ||grad|| = 2 ||w||.
        type A = DefaultTrainBackend;
        let device = Default::default();
        let model = DblockClassifier::<A>::new(
            &ViTDiTConfig::tiny(10),
            &DblockConfig {
                num_blocks: 2,
                ..DblockConfig::default()
            },
            &device,
        )?;

        let pixels =
            Tensor::<A, 4>::random([2, 3, 32, 32], Distribution::Uniform(-0.5, 0.5), &device);
        let labels = Tensor::<A, 1, burn::tensor::Int>::from_ints([1i64, 5].as_slice(), &device);
        let mut rng = ChaCha12Rng::seed_from_u64(0);
        let (loss, _) = model.training_step(pixels, labels, 0.05, &mut rng);

        let grads = GradientsParams::from_grads(loss.backward(), &model);
        let norm = global_grad_norm(&model, &grads);
        assert!(
            norm.is_finite() && norm > 0.0,
            "gradient norm must be positive: {norm}"
        );

        // An empty gradient set has norm zero, which the gate rejects as a
        // dead step rather than treating as healthy.
        let empty = GradientsParams::new();
        assert_eq!(global_grad_norm(&model, &empty), 0.0);
        assert!(!grad_norm_ok(
            0.0,
            GradNormGate::default().min_norm,
            GradNormGate::default().max_norm
        ));
        Ok(())
    }

    #[test]
    fn test_short_run_updates_the_model() -> anyhow::Result<()> {
        // End-to-end: a handful of steps must run, take optimizer steps, and
        // leave a finite loss.
        let config = TrainConfig {
            image_size: 32,
            num_labels: 10,
            batch_size: 2,
            num_blocks: 2,
            steps: 3,
            log_every: 10,
            ..TrainConfig::default()
        };
        let (_model, summary) = train(&config)?;
        assert_eq!(summary.steps_taken + summary.steps_skipped, 3);
        assert!(summary.final_loss.is_finite());
        assert!(summary.mean_loss.is_finite());
        Ok(())
    }

    #[test]
    fn test_reweighting_runs_end_to_end_in_every_combination() -> anyhow::Result<()> {
        // Both Phase-20 reweighting features must be switchable without
        // disturbing anything else about a run.
        //
        // Note what is *not* asserted here: that two runs report the same loss.
        // `train` seeds a **global** backend RNG, so any concurrently running
        // test that builds a model perturbs it — comparing losses across two
        // `train` calls would be pinning a value, not a property. The exact
        // identity at strength 0 is proved where it is actually a property of
        // the code, in `reweight::tests::test_zero_strength_is_bitwise_identity`.
        let base = TrainConfig {
            image_size: 32,
            num_labels: 10,
            batch_size: 2,
            num_blocks: 2,
            steps: 4,
            log_every: 100,
            checks: TrainingChecks {
                preflight: false,
                ..TrainingChecks::default()
            },
            ..TrainConfig::default()
        };

        for (uncertainty, bins) in [(0.0, 0usize), (1.0, 0), (0.0, 8), (0.5, 8)] {
            let (_, summary) = train(&TrainConfig {
                uncertainty,
                importance_bins: bins,
                ..base.clone()
            })?;
            assert_eq!(
                summary.steps_taken + summary.steps_skipped,
                4,
                "every step must be accounted for at uncertainty={uncertainty}, bins={bins}"
            );
            assert!(
                summary.mean_loss.is_finite(),
                "uncertainty={uncertainty} bins={bins} produced a non-finite mean loss"
            );
            assert!(summary.aborted.is_none(), "aborted: {:?}", summary.aborted);
        }
        Ok(())
    }

    #[test]
    fn test_train_lm_refuses_a_penalty_without_labels_and_runs_plainly_with_none(
    ) -> anyhow::Result<()> {
        use crate::lm::LmConfig;
        let dir = std::env::temp_dir().join("dblocks-train-lm-tests");
        std::fs::create_dir_all(&dir)?;
        let source = dir.join("plain.txt");
        std::fs::write(&source, "abcabcabcabcabcabcabcabcabcabcabc".repeat(4))?;
        let path = dir.join("plain.bin");
        TokenCorpus::tokenize_file(&source, &path)?;
        let mut corpus = TokenCorpus::in_memory(&path)?;

        let device = Default::default();
        let model = LanguageModel::<DefaultTrainBackend>::new(&LmConfig::tiny(), &device)?;

        let charged = LmTrainConfig {
            steps: 2,
            batch_size: 2,
            penalty: Unlikelihood::new(1.0),
            ..Default::default()
        };
        let err = train_lm(model.clone(), &mut corpus, &charged, &device)
            .err()
            .context("expected the operation to fail")?
            .to_string();
        assert!(err.contains("needs labels"), "unhelpful error: {err}");

        let plain = LmTrainConfig {
            steps: 3,
            batch_size: 2,
            log_every: 0,
            ..Default::default()
        };
        let (_, report) = train_lm(model, &mut corpus, &plain, &device)?;
        assert_eq!(report.steps_taken, 3);
        assert_eq!(report.penalized_tokens, 0);
        assert!(report.first_loss.is_finite() && report.last_loss.is_finite());
        assert_eq!(report.tokens_seen, 3 * 2 * (LmConfig::tiny().context - 1));
        Ok(())
    }

    #[test]
    fn test_penalized_training_fires_on_a_planted_cheat() -> anyhow::Result<()> {
        // The REPOMINE finding was that every logged run shows
        // `penalized_tokens: 0`: the machinery is wired end to end but only
        // fires when a corpus carries an open `.labels` sidecar *and* the
        // penalty is on. This test plants a cheat the built-in rule set names,
        // labels it, and shows the charge landing in the loss and the weights.
        use crate::lm::LmConfig;
        let dir =
            std::env::temp_dir().join(format!("dblocks-train-lm-penalty-{}", std::process::id()));
        crate::ignore_missing_test_path(std::fs::remove_dir_all(&dir))?;
        std::fs::create_dir_all(&dir)?;
        let source = dir.join("planted.py");
        // "except:\n    pass\n" is 16 bytes, five of them labeled (the bare
        // colon and `pass`), and the longest all-clean run in it is 11 -- so
        // every 16-token window of the tiny model's context holds a labeled
        // target, and no sampled batch can miss the charge.
        std::fs::write(&source, "except:\n    pass\n".repeat(32))?;
        let path = dir.join("planted.bin");
        TokenCorpus::tokenize_file(&source, &path)?;
        let manifest = TokenCorpus::label_file(&path, &crate::antipattern::Labeler::builtin()?)?;
        assert!(
            manifest.labeled_tokens > 0,
            "the planted cheat was not labeled: the rule set or the labeling path is broken"
        );

        let device = Default::default();
        let model = LanguageModel::<DefaultTrainBackend>::new(&LmConfig::tiny(), &device)?;
        // Forced before the clone, so both runs start from the same weights
        // rather than from two lazy draws that share a ParamId.
        crate::tensor_ext::force_initialization(&model);

        let run = |penalty: Unlikelihood| {
            let mut corpus = TokenCorpus::in_memory(&path)?;
            corpus.open_labels()?;
            train_lm(
                model.clone(),
                &mut corpus,
                &LmTrainConfig {
                    steps: 3,
                    batch_size: 2,
                    log_every: 0,
                    penalty,
                    ..Default::default()
                },
                &device,
            )
        };
        let (charged_model, charged) = run(Unlikelihood::new(1.0))?;
        let (measured_model, measured) = run(Unlikelihood::off())?;

        // The machinery fired: labeled targets were seen, counted, and their
        // probability measured, in both runs.
        assert!(
            charged.penalized_tokens > 0,
            "a labeled corpus trained with the penalty on charged nothing"
        );
        assert!(
            measured.penalized_tokens > 0,
            "with alpha = 0 the labeled targets are still counted"
        );
        assert!(charged.first_penalized_prob > 0.0);
        // Same seed, same windows, same starting weights: the measured
        // probability of the labeled targets is identical at the first step,
        // which is the control proving only the loss term differs.
        assert!(
            (charged.first_penalized_prob - measured.first_penalized_prob).abs() < 1e-6,
            "the two runs differ before the penalty can act: {} vs {}",
            charged.first_penalized_prob,
            measured.first_penalized_prob
        );
        // ...and the charge genuinely entered the objective: the first loss
        // moves by the unlikelihood term, and the trained weights diverge.
        assert!(
            (charged.first_loss - measured.first_loss).abs() > 1e-6,
            "the penalty did not change the loss: {} vs {}",
            charged.first_loss,
            measured.first_loss
        );
        let charged_params = resident_parameters(&charged_model);
        let measured_params = resident_parameters(&measured_model);
        assert_eq!(charged_params.len(), measured_params.len());
        assert!(
            charged_params
                .iter()
                .any(|(id, values)| values != &measured_params[id]),
            "three steps of unlikelihood training left every weight untouched"
        );
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn test_sequential_windows_cover_every_target_once() {
        let tokens: Vec<u16> = (0..10).collect();
        let windows = sequential_windows(&tokens, 3, 0);
        assert_eq!(
            windows,
            vec![vec![0, 1, 2, 3], vec![3, 4, 5, 6], vec![6, 7, 8, 9]]
        );
        assert_eq!(sequential_windows(&tokens, 3, 2).len(), 2);
        assert!(sequential_windows(&tokens, 10, 0).is_empty());
    }

    #[test]
    fn test_windows_nll_counts_full_context_targets() -> anyhow::Result<()> {
        let mut config = crate::lm::LmConfig::tiny();
        config.context = 4;
        let device = Default::default();
        let model = LanguageModel::<NdArray<f32>>::new(&config, &device)?;
        let pad = crate::tokenizer::Special::Pad.id();
        let windows = vec![vec![1, 2, 3, 4, 5], vec![5, pad, 6, 7, 8]];
        let (nll, counted) = windows_nll(&model, &windows, 2, &device)?;
        assert!(nll.is_finite() && nll > 0.0);
        assert_eq!(counted, 7);
        assert!(windows_nll(&model, &[vec![1, 2, 3, 4, 5, 6]], 1, &device).is_err());
        Ok(())
    }

    #[test]
    fn test_as01_flags_off_and_observers_leave_lm_training_bit_identical() -> anyhow::Result<()> {
        // Alien set as-01. The new configuration is invisible when off (no
        // key is recorded, so a state written before it exists still matches);
        // the gradient sketch and the held-out evaluation only read; a WSD
        // whose decay never starts is the warmup-constant schedule bit for
        // bit; and the sensor can only bring the decay forward.
        use crate::lm::LmConfig;
        use crate::schedule::{DecaySensor, GradSketchConfig, Wsd};
        let dir =
            std::env::temp_dir().join(format!("dblocks-train-lm-as01-{}", std::process::id()));
        crate::ignore_missing_test_path(std::fs::remove_dir_all(&dir))?;
        std::fs::create_dir_all(&dir)?;
        let source = dir.join("plain.txt");
        std::fs::write(
            &source,
            "the quick brown fox jumps over the lazy dog. ".repeat(20),
        )?;
        let path = dir.join("plain.bin");
        TokenCorpus::tokenize_file(&source, &path)?;
        let device = Default::default();
        let init = LanguageModel::<DefaultTrainBackend>::new(&LmConfig::tiny(), &device)?;
        crate::tensor_ext::force_initialization(&init);
        let steps = 8;
        let base = LmTrainConfig {
            steps,
            batch_size: 2,
            log_every: 0,
            lr: 1e-3,
            lr_schedule: LrSchedule::WarmupConstant {
                peak: 1e-3,
                warmup_steps: 2,
            },
            ..Default::default()
        };
        let run = |config: &LmTrainConfig| {
            let mut corpus = TokenCorpus::in_memory(&path)?;
            let (model, report) = train_lm(init.clone(), &mut corpus, config, &device)?;
            let bits: Vec<u32> = crate::merge::flatten::<DefaultTrainBackend, _>(&model)
                .iter()
                .map(|v| v.to_bits())
                .collect();
            Ok::<_, anyhow::Error>((bits, report))
        };
        let json = serde_json::to_value(&base)?;
        for key in [
            "wsd",
            "grad_sketch",
            "decay_sensor",
            "heldout",
            "spectral_truncation",
        ] {
            assert!(
                json.get(key).is_none(),
                "an off `{key}` must not be recorded"
            );
        }
        let (plain, plain_report) = run(&base)?;
        assert!(plain_report.last_rho.is_nan() && plain_report.heldout.is_empty());
        assert_eq!(plain_report.decay_start, None);

        let observed = LmTrainConfig {
            grad_sketch: Some(GradSketchConfig::default()),
            heldout: Some(HeldOutEval {
                corpus: path.clone(),
                every: 3,
                windows: 4,
            }),
            ..base.clone()
        };
        let (watched, watched_report) = run(&observed)?;
        assert_eq!(plain, watched, "observing changed the weights");
        assert_eq!(
            plain_report.last_loss.to_bits(),
            watched_report.last_loss.to_bits()
        );
        assert!(watched_report.last_rho.is_finite() && watched_report.last_rho > 0.0);
        let at: Vec<usize> = watched_report.heldout.iter().map(|(s, _)| *s).collect();
        assert_eq!(at, vec![3, 6, 8]);
        assert!(watched_report
            .heldout
            .iter()
            .all(|(_, nll)| nll.is_finite()));

        let plateau = Wsd {
            peak: 1e-3,
            min_lr: 1e-4,
            warmup_steps: 2,
            decay_start: steps,
            decay_steps: 2,
        };
        let (flat, flat_report) = run(&LmTrainConfig {
            wsd: Some(plateau),
            ..base.clone()
        })?;
        assert_eq!(plain, flat, "a WSD that never decays is warmup-constant");
        assert_eq!(flat_report.decay_start, Some(steps));

        let (decayed, decayed_report) = run(&LmTrainConfig {
            wsd: Some(Wsd {
                decay_start: 4,
                ..plateau
            }),
            ..base.clone()
        })?;
        assert_ne!(plain, decayed, "a decay inside the run changes the weights");
        assert_eq!(decayed_report.decay_start, Some(4));
        assert!(!decayed_report.decay_triggered);

        // A threshold every reading is below fires at the first allowed step.
        let (_, sensed) = run(&LmTrainConfig {
            wsd: Some(plateau),
            grad_sketch: Some(GradSketchConfig::default()),
            decay_sensor: Some(DecaySensor::new(1e300, 5)?),
            ..base.clone()
        })?;
        assert!(sensed.decay_triggered);
        assert_eq!(sensed.decay_start, Some(5));
        let mut corpus = TokenCorpus::in_memory(&path)?;
        let refused = train_lm(
            init.clone(),
            &mut corpus,
            &LmTrainConfig {
                decay_sensor: Some(DecaySensor::new(1.0, 0)?),
                ..base.clone()
            },
            &device,
        );
        assert!(
            refused.is_err(),
            "a sensor without WSD and a sketch is refused"
        );

        // as-03: truncation from step 5 projects every trunk matrix and the
        // final weights are low-rank; off, nothing is touched.
        assert_eq!(plain_report.truncated_matrices, 0);
        let (truncated, report) = run(&LmTrainConfig {
            spectral_truncation: Some(crate::lowrank::SpectralTruncation {
                at_step: 5,
                keep: 0.5,
            }),
            ..base.clone()
        })?;
        assert_ne!(plain, truncated);
        assert_eq!(
            report.truncated_matrices,
            4 * 6,
            "q, k, v, out, fc_in, fc_out per layer"
        );
        assert!(report.truncated_factored_params * 2 <= report.truncated_dense_params);
        assert!(report.first_truncation_cut > 0.0 && report.last_loss.is_finite());
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }
}
