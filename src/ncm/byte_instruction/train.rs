//! Resumable byte curricula using the existing native codec and generator trainers.

use super::pack::BytePack;
use super::runtime::{Evaluation, Session};
use crate::checkpoint::TrainState;
use crate::ncm::generator::{
    CodecShape, NcmComputeSchedule, NcmGenerator, NcmGeneratorConfig, NcmTrainConfig, NcmTrainData,
    TrainSession, VerifiedUpdates,
};
use anyhow::{ensure, Context as _, Result};
use burn::tensor::backend::Backend;
use burn_autodiff::Autodiff;
use clap::Args;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Args)]
pub struct TrainArgs {
    #[arg(long)]
    pub config: PathBuf,
    #[arg(long)]
    pub pack: PathBuf,
    #[arg(long)]
    pub out: PathBuf,
    /// Additional accepted updates in this invocation, across codec and stages.
    /// The complete learning-rate schedules remain pinned for exact resume.
    #[arg(long)]
    pub stop_after: Option<usize>,
    /// Explicitly allow running in an unoptimized (debug) build. The guard
    /// exists so a production-length run is never started accidentally at
    /// debug speed; unit tests exercising pause/resume on tiny fixtures
    /// set this instead of being unable to run under `cargo test`.
    #[arg(long, default_value_t = false)]
    pub allow_debug_build: bool,
}

#[derive(Debug, Clone, Args)]
pub struct ExportArgs {
    #[arg(long)]
    pub model: PathBuf,
    #[arg(long)]
    pub out: PathBuf,
    #[arg(long)]
    pub baseline: bool,
}

#[derive(Debug, Clone, Args)]
pub struct QualifyArgs {
    #[arg(long)]
    pub model: PathBuf,
    #[arg(long)]
    pub pack: PathBuf,
    /// A separately trained baseline run or inference bundle. If absent, use
    /// the independently trained single-step arm in this byte recipe run.
    #[arg(long)]
    pub baseline: Option<PathBuf>,
    #[arg(long)]
    pub out: PathBuf,
    #[arg(long, default_value_t = 16)]
    pub max_windows: usize,
}

/// Requirements are recorded with a run; passing means these declared tests
/// passed, not that a general reasoning capability has been established.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Requirements {
    pub min_cases: usize,
    pub min_exact: f64,
    pub min_flip: f64,
    pub min_hold: f64,
    pub min_gain: f64,
    pub max_compute_difference: f64,
    pub p95_seconds: Option<f64>,
}

impl Default for Requirements {
    fn default() -> Self {
        Self {
            min_cases: 64,
            min_exact: 0.8,
            min_flip: 0.8,
            min_hold: 0.9,
            min_gain: 0.01,
            max_compute_difference: 0.1,
            p95_seconds: None,
        }
    }
}

impl Requirements {
    fn validate(&self) -> Result<()> {
        ensure!(self.min_cases > 0, "min_cases must be positive");
        for (name, value) in [
            ("min_exact", self.min_exact),
            ("min_flip", self.min_flip),
            ("min_hold", self.min_hold),
            ("min_gain", self.min_gain),
            ("max_compute_difference", self.max_compute_difference),
        ] {
            ensure!(
                value.is_finite() && (0.0..=1.0).contains(&value),
                "{name} must be finite and in [0,1]"
            );
        }
        ensure!(
            self.p95_seconds
                .is_none_or(|value| value.is_finite() && value > 0.0),
            "p95_seconds must be positive and finite"
        );
        Ok(())
    }
}

/// Byte recipe settings. Record widths and token IDs always come from the
/// hashed pack. Each stage warm-starts weights from the preceding stage's
/// selected validation checkpoint and starts a new optimizer; interruption
/// inside a stage resumes its exact optimizer/RNG state and full schedule.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Recipe {
    pub version: u32,
    pub seed: u64,
    pub codec_steps: usize,
    pub codec_hidden: usize,
    pub codec_heads: usize,
    pub codec_batch: usize,
    pub model: NcmGeneratorConfig,
    pub stage_steps: Vec<usize>,
    pub stage_thinking_steps: Option<Vec<usize>>,
    pub baseline_stage_steps: Option<Vec<usize>>,
    pub train_baseline: bool,
    pub batch_size: usize,
    pub peak_lr: f64,
    pub min_lr: f64,
    pub warmup_steps: usize,
    pub validation_every: usize,
    pub validation_groups: usize,
    pub max_windows: usize,
    pub pad_budget: f64,
    pub finest_share: f64,
    pub rollout_probability: f64,
    pub decoded_token_weight: f64,
    pub verified_updates: VerifiedUpdates,
    pub max_training_days: f64,
    pub step_p95_budget: Option<f64>,
    pub requirements: Requirements,
}

impl Default for Recipe {
    fn default() -> Self {
        Self {
            version: 1,
            seed: 42,
            codec_steps: 200,
            codec_hidden: 64,
            codec_heads: 4,
            codec_batch: 8,
            model: NcmGeneratorConfig {
                hidden: 128,
                heads: 4,
                rope_geodesic: true,
                ..NcmGeneratorConfig::tiny()
            },
            stage_steps: vec![500, 500, 1000],
            stage_thinking_steps: None,
            baseline_stage_steps: None,
            train_baseline: true,
            batch_size: 8,
            peak_lr: 8e-4,
            min_lr: 3e-5,
            warmup_steps: 20,
            validation_every: 100,
            validation_groups: 3,
            max_windows: 16,
            pad_budget: 0.05,
            finest_share: 0.5,
            rollout_probability: 0.5,
            decoded_token_weight: 0.5,
            verified_updates: VerifiedUpdates::default(),
            max_training_days: 10.0,
            step_p95_budget: None,
            requirements: Requirements::default(),
        }
    }
}

impl Recipe {
    pub(super) fn validate(&self, pack: &BytePack) -> Result<()> {
        ensure!(
            self.version == 1,
            "unsupported byte recipe version {}",
            self.version
        );
        ensure!(
            self.codec_steps > 0
                && self.codec_batch > 0
                && self.codec_hidden > 0
                && self.codec_heads > 0
                && self.batch_size > 0
                && self.validation_every > 0
                && self.validation_groups > 0
                && self.max_windows > 0,
            "byte recipe sizes, steps and validation intervals must be positive"
        );
        ensure!(
            self.stage_steps.len() == pack.manifest.stages.len()
                && self.stage_steps.iter().all(|&steps| steps > 0),
            "stage_steps must name a positive budget for every byte trace stage"
        );
        if let Some(depths) = &self.stage_thinking_steps {
            ensure!(
                depths.len() == self.stage_steps.len() && depths.iter().all(|&d| d > 0),
                "stage_thinking_steps must name a positive thinking depth for every stage"
            );
        }
        if let Some(steps) = &self.baseline_stage_steps {
            ensure!(
                steps.len() == self.stage_steps.len() && steps.iter().all(|&step| step > 0),
                "baseline_stage_steps must name a positive budget for every stage"
            );
        }
        self.model.validate()?;
        self.verified_updates.validate()?;
        self.requirements.validate()?;
        ensure!(
            self.peak_lr.is_finite()
                && self.peak_lr > 0.0
                && self.min_lr.is_finite()
                && self.min_lr >= 0.0
                && self.min_lr <= self.peak_lr,
            "byte recipe peak_lr/min_lr are invalid"
        );
        ensure!(
            self.pad_budget.is_finite() && (0.0..=1.0).contains(&self.pad_budget),
            "pad_budget must be in [0,1]"
        );
        ensure!(
            self.finest_share.is_finite() && self.finest_share > 0.0 && self.finest_share < 1.0,
            "finest_share must be in (0,1)"
        );
        ensure!(
            self.rollout_probability.is_finite() && (0.0..=1.0).contains(&self.rollout_probability),
            "rollout_probability must be in [0,1]"
        );
        ensure!(
            self.decoded_token_weight.is_finite() && self.decoded_token_weight >= 0.0,
            "decoded_token_weight must be nonnegative and finite"
        );
        ensure!(
            self.max_training_days.is_finite()
                && self.max_training_days > 0.0
                && self.max_training_days <= 10.0,
            "max_training_days must be in (0,10] for the laptop recipe"
        );
        ensure!(
            self.step_p95_budget
                .is_none_or(|value| value.is_finite() && value > 0.0),
            "step_p95_budget must be positive and finite"
        );
        self.codec_config(pack)?.validate()?;
        Ok(())
    }

    fn codec_config(&self, pack: &BytePack) -> Result<crate::ncm::tokenizer::NcmTokenizerConfig> {
        let response = pack.manifest.response_bytes;
        let lengths = (0..usize::BITS)
            .map(|bit| 1usize << bit)
            .take_while(|&length| length < response)
            .chain([response])
            .collect();
        Ok(crate::ncm::tokenizer::NcmTokenizerConfig {
            vocab: crate::tokenizer::VOCAB_SIZE,
            codebook_size: crate::tokenizer::VOCAB_SIZE,
            latent_dim: self.codec_hidden,
            heads: self.codec_heads,
            mlp_ratio: 2,
            encoder_blocks: 0,
            schedule: crate::ncm::LevelSchedule::new(lengths)?,
            ..crate::ncm::tokenizer::NcmTokenizerConfig::tiny()?
        })
    }

    fn generator_config(
        &self,
        pack: &BytePack,
        arm: &str,
        stage: usize,
        directory: PathBuf,
    ) -> Result<NcmTrainConfig> {
        let mut model = self.model.clone();
        model.prompt_len = pack.manifest.prompt_bytes;
        model.pad_id = usize::from(crate::tokenizer::Special::Pad.id());
        let stage_depth = self
            .stage_thinking_steps
            .as_ref()
            .and_then(|depths| depths.get(stage).copied())
            .unwrap_or(self.model.thinking_steps);
        if arm == "single_step" {
            model.thinking_steps = 1;
            model.adaptive = None;
        } else {
            model.thinking_steps = stage_depth;
        }
        let steps = if arm == "single_step" {
            match &self.baseline_stage_steps {
                Some(budgets) => budgets[stage],
                None => self.stage_steps[stage]
                    .checked_mul(stage_depth)
                    .context("baseline step budget overflow")?,
            }
        } else {
            self.stage_steps[stage]
        };
        let config = NcmTrainConfig {
            model,
            steps,
            batch_size: self.batch_size,
            step_batches: 1,
            verified_updates: Some(self.verified_updates),
            peak_lr: self.peak_lr,
            min_lr: self.min_lr,
            warmup_steps: self.warmup_steps.min(steps.saturating_sub(1)),
            seed: self.seed,
            aligned_windows: true,
            ordered_records: true,
            target_pad_budget: Some(self.pad_budget),
            finest_loss_share: Some(self.finest_share),
            rollout_probability: Some(self.rollout_probability),
            decoded_token_weight: (self.decoded_token_weight > 0.0)
                .then_some(self.decoded_token_weight),
            val_every: 0,
            val_windows: 8,
            checkpoint_every: self.validation_every,
            out_dir: Some(directory),
            compute_schedule: Some(NcmComputeSchedule {
                aligned_records: true,
                cache_codec_windows: 256,
                trim_prompt_padding: self.model.rope_geodesic,
                bucket_prompt_padding: self.model.rope_geodesic,
                ..NcmComputeSchedule::default()
            }),
            ..NcmTrainConfig::default()
        };
        config.validate()?;
        Ok(config)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct Checkpoint {
    pub path: String,
    pub sha256: String,
}

impl Checkpoint {
    fn of(root: &Path, path: &Path) -> Result<Self> {
        Ok(Self {
            path: path
                .strip_prefix(root)
                .with_context(|| format!("checkpoint {} is outside its run", path.display()))?
                .to_string_lossy()
                .into_owned(),
            sha256: crate::checkpoint::file_sha256_hex(path)?,
        })
    }
    pub(super) fn resolve(&self, root: &Path) -> Result<PathBuf> {
        ensure!(
            !Path::new(&self.path).is_absolute()
                && Path::new(&self.path)
                    .components()
                    .all(|component| matches!(component, std::path::Component::Normal(_))),
            "checkpoint path escapes its byte run: {}",
            self.path
        );
        let path = root.join(&self.path);
        ensure!(
            crate::checkpoint::file_sha256_hex(&path)? == self.sha256,
            "byte checkpoint {} differs from its recorded hash",
            path.display()
        );
        let state =
            TrainState::for_model(&path)?.context("byte checkpoint has no state sidecar")?;
        state.verify_files(&TrainState::dir_for(&path))?;
        Ok(path)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Phase {
    arm: String,
    stage: String,
    step: usize,
    last: Checkpoint,
    #[serde(default)]
    selected: Option<Checkpoint>,
    exact: usize,
    #[serde(default)]
    matching_bytes: usize,
    validation_cases: usize,
    complete: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Measurement {
    arm: String,
    stage: String,
    start_step: usize,
    end_step: usize,
    seconds: f64,
    update_seconds: Vec<f64>,
    training_matmul_flops: Option<f64>,
    target_positions: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct Status {
    format: String,
    pack_sha256: String,
    recipe_sha256: String,
    backend: String,
    codec_step: usize,
    codec: Option<Checkpoint>,
    phases: Vec<Phase>,
    selected: Option<Checkpoint>,
    baseline: Option<Checkpoint>,
    complete: bool,
    measurements: Vec<Measurement>,
    measurement_gaps: bool,
    #[serde(default)]
    step_p95_budget: Option<f64>,
    qualification: Option<Qualification>,
}

impl Status {
    fn save(&self, root: &Path) -> Result<()> {
        let mut value = serde_json::to_value(self)?;
        value["timing"] = timing(self)?;
        crate::interop::write_atomic(
            &root.join("status.json"),
            &serde_json::to_vec_pretty(&value)?,
        )
    }
}

fn latest(directory: &Path, kind: &str, steps: usize) -> Result<Option<(PathBuf, usize)>> {
    crate::checkpoint::latest_in_dir(directory, kind)?
        .map(|path| {
            let state =
                TrainState::for_model(&path)?.context("saved byte checkpoint has no state")?;
            ensure!(
                state.kind == kind && state.step <= steps,
                "unexpected {kind} checkpoint step {} (planned {steps})",
                state.step
            );
            state.verify_files(&TrainState::dir_for(&path))?;
            Ok((path, state.step))
        })
        .transpose()
}

fn freeze_codec<B: Backend<FloatElem = f32>>(
    source: &Path,
    out: &Path,
    device: &B::Device,
) -> Result<PathBuf> {
    let mut state = TrainState::for_model(source)?.context("codec source has no training state")?;
    let source_hash = state.model.sha256.clone();
    let codec = crate::ncm::cli::load_tokenizer::<B>(source, device)?
        .into_lexical(crate::ncm::byte_model::byte_specials())?;
    crate::checkpoint::save_training_checkpoint(&codec, out, "ncm-tokenizer", |model, _| {
        state.step = 0;
        state.host_rng = serde_json::Value::Null;
        state.config["tokenizer"] = serde_json::to_value(codec.config())?;
        state.model = model;
        state.optimizer = None;
        state.ema = None;
        state.head = None;
        state.head_optimizer = None;
        state.extras = serde_json::json!({"lexical_source_sha256":source_hash});
        state.build = crate::checkpoint::BuildInfo::current();
        state.saved_unix_secs = crate::checkpoint::unix_now();
        Ok(state)
    })
}

pub(super) fn verify_codec<B: Backend<FloatElem = f32>>(
    path: &Path,
    pack: &BytePack,
    device: &B::Device,
) -> Result<()> {
    use crate::ncm::ConceptCodec as _;
    let codec = crate::ncm::cli::load_tokenizer::<B>(path, device)?;
    let width = pack.manifest.response_bytes;
    let mut corpus = crate::corpus::TokenCorpus::streaming(&pack.file("validation.codec.bin")?)?;
    ensure!(
        corpus.len().is_multiple_of(width),
        "codec validation has incomplete windows"
    );
    let batch_span = width
        .checked_mul(32)
        .context("codec validation batch width overflow")?;
    for start in (0..corpus.len()).step_by(batch_span) {
        let count = batch_span.min(corpus.len() - start);
        let rows = count / width;
        let row = corpus.window(start, count)?;
        let ids: Vec<i64> = row.iter().copied().map(i64::from).collect();
        let input =
            burn::tensor::Tensor::<B, 1, burn::tensor::Int>::from_ints(ids.as_slice(), device)
                .reshape([rows, width]);
        let codes = codec.encode(input)?;
        let decoded = codec
            .decode_argmax(codec.reconstruct(&codes.codes, rows)?)?
            .into_data();
        ensure!(
            decoded.iter::<i64>().eq(row.into_iter().map(i64::from)),
            "lexical codec failed exact byte reconstruction at validation offset {start}"
        );
    }
    Ok(())
}

/// Full scheduled training, pause/resume, stage selection and independent baseline.
pub(super) fn run<B: Backend<FloatElem = f32>>(
    args: &TrainArgs,
    device: &B::Device,
    progress: &mut dyn FnMut(&str),
) -> Result<String> {
    ensure!(
        !cfg!(debug_assertions) || args.allow_debug_build,
        "byte training requires an optimized release build (or --allow-debug-build for a tiny test fixture)"
    );
    ensure!(args.stop_after != Some(0), "stop_after must be positive");
    let pack = BytePack::load(&args.pack)?;
    let recipe: Recipe = serde_json::from_slice(&std::fs::read(&args.config)?)
        .context("parse byte instruction recipe")?;
    recipe.validate(&pack)?;
    let pin = serde_json::json!({"recipe":recipe,"pack_sha256":pack.digest,"backend":std::any::type_name::<B>()});
    let pin_bytes = serde_json::to_vec_pretty(&pin)?;
    let digest = super::pack::hash(&pin_bytes);
    let _lock = crate::ncm::workflow::lock_run(&args.out)?; // audit-allow: the RAII guard holds the run lock until training returns
    let pin_path = args.out.join("recipe.json");
    let mut status = if pin_path.exists() {
        ensure!(
            std::fs::read(&pin_path)? == pin_bytes,
            "byte recipe, backend or pack changed; use a new run directory"
        );
        let status: Status = serde_json::from_slice(&std::fs::read(args.out.join("status.json"))?)?;
        ensure!(
            status.format == "unifur-byte-run/1"
                && status.pack_sha256 == pack.digest
                && status.recipe_sha256 == digest,
            "byte run status does not match its pinned recipe"
        );
        status
    } else {
        let entries = std::fs::read_dir(&args.out)?.collect::<std::io::Result<Vec<_>>>()?;
        ensure!(
            entries.iter().all(|entry| entry.file_name() == ".run.lock"),
            "new byte run directory must be empty"
        );
        crate::interop::write_atomic(&pin_path, &pin_bytes)?;
        let status = Status {
            format: "unifur-byte-run/1".to_string(),
            pack_sha256: pack.digest.clone(),
            recipe_sha256: digest,
            backend: std::any::type_name::<B>().to_string(),
            codec_step: 0,
            codec: None,
            phases: Vec::new(),
            selected: None,
            baseline: None,
            complete: false,
            measurements: Vec::new(),
            measurement_gaps: false,
            step_p95_budget: recipe.step_p95_budget,
            qualification: None,
        };
        status.save(&args.out)?;
        status
    };
    status.step_p95_budget = recipe.step_p95_budget;
    let mut remaining = args.stop_after.unwrap_or(usize::MAX);
    let codec_directory = args.out.join("codec-training");
    if status.codec.is_none() {
        let saved = latest(&codec_directory, "ncm-tokenizer", recipe.codec_steps)?;
        let start = saved.as_ref().map_or(0, |(_, step)| *step);
        let residual = if start == recipe.codec_steps {
            saved.context("missing finished codec")?.0
        } else {
            let mut config = crate::ncm::tokenizer::train::TokenizerTrainConfig::new(
                recipe.codec_config(&pack)?,
                pack.file("train.codec.bin")?,
            );
            config.val_corpora = vec![pack.file("validation.codec.bin")?];
            config.steps = recipe.codec_steps;
            config.batch_size = recipe.codec_batch;
            config.seed = recipe.seed;
            config.stop_at = Some(start.saturating_add(remaining).min(recipe.codec_steps));
            config.out_dir = Some(codec_directory);
            config.resume = saved.map(|(path, _)| path);
            config.aligned_records = true;
            config.ordered_records = true;
            config.checkpoint_every = recipe.validation_every;
            config.padding_loss = Some(crate::ncm::tokenizer::train::PaddingLoss {
                pad_id: crate::tokenizer::Special::Pad.id(),
                weight: recipe.pad_budget,
                balanced: true,
            });
            config.loss_chunk_rows = Some(128);
            config.val_windows = 8;
            config.unadmitted_corpus = true;
            let report = crate::ncm::tokenizer::train::train_tokenizer_reporting::<Autodiff<B>>(
                &config, None, device, progress, true,
            )?;
            let path = report
                .checkpoint
                .context("byte codec trainer saved no checkpoint")?;
            let step = TrainState::for_model(&path)?
                .context("codec checkpoint has no state")?
                .step;
            remaining = remaining.saturating_sub(step - start);
            status.codec_step = step;
            status.save(&args.out)?;
            if step < recipe.codec_steps {
                return render(&status);
            }
            path
        };
        let frozen = match latest(&args.out.join("lexical-codec"), "ncm-tokenizer", 0)? {
            Some((path, _)) => path,
            None => freeze_codec::<B>(&residual, &args.out.join("lexical-codec"), device)?,
        };
        verify_codec::<B>(&frozen, &pack, device)?;
        status.codec = Some(Checkpoint::of(&args.out, &frozen)?);
        status.codec_step = recipe.codec_steps;
        status.save(&args.out)?;
    }
    let codec_path = status
        .codec
        .as_ref()
        .context("byte run has no frozen codec")?
        .resolve(&args.out)?;
    let codec_digest = crate::checkpoint::file_sha256_hex(&codec_path)?;
    for arm in ["reasoning", "single_step"]
        .into_iter()
        .filter(|arm| *arm == "reasoning" || recipe.train_baseline)
    {
        let mut previous = None;
        for (index, stage) in pack.manifest.stages.iter().enumerate() {
            let directory = args.out.join(arm).join(&stage.name);
            let base_config = recipe.generator_config(&pack, arm, index, directory.clone())?;
            let found = status
                .phases
                .iter()
                .position(|phase| phase.arm == arm && phase.stage == stage.name);
            if let Some(phase) = found
                .map(|index| &status.phases[index])
                .filter(|phase| phase.complete)
            {
                phase.last.resolve(&args.out)?;
                previous = Some(
                    phase
                        .selected
                        .as_ref()
                        .context("completed phase has no validation-selected checkpoint")?
                        .resolve(&args.out)?,
                );
                continue;
            }
            if remaining == 0 {
                status.save(&args.out)?;
                return render(&status);
            }
            loop {
                let saved = latest(&directory, "ncm-generator", base_config.steps)?;
                let start = saved.as_ref().map_or(0, |(_, step)| *step);
                let recorded = status
                    .phases
                    .iter()
                    .find(|phase| phase.arm == arm && phase.stage == stage.name)
                    .map_or(0, |phase| phase.step);
                if start > recorded {
                    status.measurement_gaps = true;
                }
                let end = next_stop(start, recipe.validation_every, base_config.steps, remaining)?;
                let checkpoint = if start == base_config.steps {
                    saved.context("missing finished phase")?.0
                } else {
                    let mut config = base_config.clone();
                    config.stop_at = Some(end);
                    let codec =
                        crate::ncm::cli::load_tokenizer::<Autodiff<B>>(&codec_path, device)?;
                    let shape = CodecShape::of(&codec)?;
                    let (model, resume) = match saved {
                        Some((path, _)) => {
                            let (model, point) = crate::ncm::generator::resume_point::<Autodiff<B>>(
                                &path,
                                &config,
                                &shape,
                                &codec_digest,
                                device,
                            )?;
                            (model, Some(point))
                        }
                        None => {
                            Autodiff::<B>::seed(device, recipe.seed);
                            let model = match &previous {
                                Some(path) => crate::ncm::generator::warm_start_generator::<
                                    Autodiff<B>,
                                >(
                                    path, &config.model, &shape, &codec_digest, device
                                )?,
                                None => {
                                    NcmGenerator::<Autodiff<B>>::new(&config.model, &shape, device)?
                                }
                            };
                            (model, None)
                        }
                    };
                    ensure!(model.num_params() <= 10_000_000, "laptop byte recipe exceeds 10 million parameters; qualify a separate accelerator recipe");
                    let mut train =
                        crate::corpus::TokenCorpus::streaming(&pack.file(&stage.corpus("train"))?)?;
                    let mut validation = crate::corpus::TokenCorpus::streaming(
                        &pack.file(&stage.corpus("validation"))?,
                    )?;
                    let mut times = Vec::new();
                    let mut last = 0.0;
                    let (_, report) = crate::ncm::generator::train_generator(
                        model,
                        &codec,
                        NcmTrainData {
                            train: &mut train,
                            validation: Some(&mut validation),
                        },
                        &config,
                        TrainSession {
                            tokenizer_sha256: codec_digest.clone(),
                            resume,
                        },
                        device,
                        &mut |log| {
                            times.push((log.elapsed_secs - last).max(0.0));
                            last = log.elapsed_secs;
                            progress(&format!(
                                "byte {arm}/{} step {} loss {:.5} rejected {}",
                                stage.name,
                                log.step + 1,
                                log.loss,
                                log.rejected_attempts
                            ));
                        },
                    )?;
                    ensure!(
                        report.steps_skipped == 0,
                        "byte stage skipped {} updates",
                        report.steps_skipped
                    );
                    let path = report
                        .checkpoint
                        .clone()
                        .context("byte generator saved no checkpoint")?;
                    let actual = TrainState::for_model(&path)?
                        .context("byte generator has no state")?
                        .step;
                    remaining = remaining.saturating_sub(actual - start);
                    status.measurements.push(Measurement {
                        arm: arm.to_string(),
                        stage: stage.name.clone(),
                        start_step: start,
                        end_step: actual,
                        seconds: report.elapsed_secs,
                        update_seconds: times,
                        training_matmul_flops: report.compute.frozen_codec_matmul_flops.map(
                            |codec| {
                                codec
                                    + report.compute.field_matmul_flops
                                    + report.compute.trunk_matmul_flops
                            },
                        ),
                        target_positions: report.compute.target_tokens,
                    });
                    crate::interop::write_atomic(
                        &directory.join(format!("report-{actual:08}.json")),
                        &serde_json::to_vec_pretty(&report)?,
                    )?;
                    path
                };
                let reference = Checkpoint::of(&args.out, &checkpoint)?;
                let current_step = TrainState::for_model(&checkpoint)?
                    .context("selected checkpoint has no state")?
                    .step;
                let evaluation = if current_step.is_multiple_of(recipe.validation_every)
                    || current_step == base_config.steps
                {
                    let session = Session::<B>::load(&codec_path, &checkpoint, device)?;
                    let evaluation = super::runtime::evaluate(
                        &session,
                        &pack,
                        "validation",
                        stage,
                        (recipe.max_windows, None, recipe.seed),
                        Some(recipe.validation_groups),
                    )?;
                    crate::interop::write_atomic(
                        &directory.join(format!("validation-{current_step:08}.json")),
                        &serde_json::to_vec_pretty(&evaluation)?,
                    )?;
                    Some(evaluation)
                } else {
                    None
                };
                let position = status
                    .phases
                    .iter()
                    .position(|phase| phase.arm == arm && phase.stage == stage.name);
                if let Some(position) = position {
                    let phase = &mut status.phases[position];
                    phase.step = current_step;
                    phase.last = reference.clone();
                    phase.complete = current_step == base_config.steps;
                    if let Some(evaluation) = &evaluation {
                        if phase.selected.is_none()
                            || (evaluation.scores.exact, evaluation.scores.matching_bytes)
                                >= (phase.exact, phase.matching_bytes)
                        {
                            phase.selected = Some(reference);
                            phase.exact = evaluation.scores.exact;
                            phase.matching_bytes = evaluation.scores.matching_bytes;
                            phase.validation_cases = evaluation.scores.cases;
                        }
                    }
                } else {
                    status.phases.push(Phase {
                        arm: arm.to_string(),
                        stage: stage.name.clone(),
                        step: current_step,
                        last: reference.clone(),
                        selected: evaluation.as_ref().map(|_| reference),
                        exact: evaluation
                            .as_ref()
                            .map_or(0, |evaluation| evaluation.scores.exact),
                        matching_bytes: evaluation
                            .as_ref()
                            .map_or(0, |evaluation| evaluation.scores.matching_bytes),
                        validation_cases: evaluation
                            .as_ref()
                            .map_or(0, |evaluation| evaluation.scores.cases),
                        complete: current_step == base_config.steps,
                    });
                }
                let phase = status
                    .phases
                    .iter()
                    .find(|phase| phase.arm == arm && phase.stage == stage.name)
                    .context("byte phase missing after saving")?;
                if index + 1 == pack.manifest.stages.len() {
                    if arm == "reasoning" {
                        status.selected = phase.selected.clone();
                    } else {
                        status.baseline = phase.selected.clone();
                    }
                }
                status.save(&args.out)?;
                check_time_budget(&status, &recipe)?;
                if current_step == base_config.steps {
                    previous = Some(phase_path(&status, arm, &stage.name, &args.out)?);
                    break;
                }
                if remaining == 0 {
                    return render(&status);
                }
            }
        }
    }
    status.complete = true;
    let final_stage = pack
        .manifest
        .stages
        .last()
        .context("byte pack has no answer stage")?;
    let selected = status
        .selected
        .as_ref()
        .context("completed byte run has no selected generator")?
        .resolve(&args.out)?;
    let session = Session::<B>::load(&codec_path, &selected, device)?;
    let candidate = super::runtime::evaluate(
        &session,
        &pack,
        "validation",
        final_stage,
        (recipe.max_windows, None, recipe.seed),
        None,
    )?;
    let baseline = status
        .baseline
        .as_ref()
        .map(|checkpoint| checkpoint.resolve(&args.out))
        .transpose()?
        .map(|path| Session::<B>::load(&codec_path, &path, device))
        .transpose()?
        .map(|session| {
            super::runtime::evaluate(
                &session,
                &pack,
                "validation",
                final_stage,
                (recipe.max_windows, None, recipe.seed),
                None,
            )
        })
        .transpose()?;
    let qualification = qualify(
        &candidate,
        baseline.as_ref(),
        &recipe.requirements,
        compute_comparison(&status),
        status.measurement_gaps,
    )?;
    crate::interop::write_atomic(
        &args.out.join("validation.json"),
        &serde_json::to_vec_pretty(&candidate)?,
    )?;
    if let Some(baseline) = &baseline {
        crate::interop::write_atomic(
            &args.out.join("baseline-validation.json"),
            &serde_json::to_vec_pretty(baseline)?,
        )?;
    }
    status.qualification = Some(qualification);
    status.save(&args.out)?;
    render(&status)
}

fn phase_path(status: &Status, arm: &str, stage: &str, root: &Path) -> Result<PathBuf> {
    status
        .phases
        .iter()
        .find(|phase| phase.arm == arm && phase.stage == stage)
        .context("completed byte phase missing")?
        .selected
        .as_ref()
        .context("completed byte phase has no validation-selected checkpoint")?
        .resolve(root)
}

/// Stop at the next pinned validation boundary, phase end, or invocation
/// budget. Pausing never introduces an extra checkpoint-selection opportunity.
pub(super) fn next_stop(
    start: usize,
    interval: usize,
    total: usize,
    remaining: usize,
) -> Result<usize> {
    ensure!(
        interval > 0 && remaining > 0 && start <= total,
        "invalid stage stop schedule"
    );
    let advance = (interval - start % interval)
        .min(total - start)
        .min(remaining);
    start
        .checked_add(advance)
        .context("stage stop schedule overflow")
}

fn check_time_budget(status: &Status, recipe: &Recipe) -> Result<()> {
    let times: Vec<_> = status
        .measurements
        .iter()
        .flat_map(|measurement| measurement.update_seconds.iter().copied())
        .collect();
    if times.is_empty() {
        return Ok(());
    }
    let planned = recipe
        .stage_steps
        .iter()
        .try_fold(0usize, |total, &steps| {
            total.checked_add(steps).context("stage budget overflow")
        })?;
    let baseline = if recipe.train_baseline {
        match &recipe.baseline_stage_steps {
            Some(steps) => steps.iter().try_fold(0usize, |total, &steps| {
                total.checked_add(steps).context("baseline budget overflow")
            })?,
            None => planned
                .checked_mul(recipe.model.thinking_steps)
                .context("baseline budget overflow")?,
        }
    } else {
        0
    };
    let total = planned
        .checked_add(baseline)
        .context("total budget overflow")?;
    let seconds = super::runtime::percentile(&times, 50)?
        * f64::from(u32::try_from(total).context("more than u32::MAX scheduled laptop updates")?);
    ensure!(seconds <= recipe.max_training_days*86400.0,"measured byte update time projects {:.2} days above max_training_days {}; saved state is resumable, reduce the recipe in a new run or use an accelerator",seconds/86400.0,recipe.max_training_days);
    Ok(())
}

fn timing(status: &Status) -> Result<serde_json::Value> {
    let times: Vec<_> = status
        .measurements
        .iter()
        .flat_map(|measurement| measurement.update_seconds.iter().copied())
        .collect();
    if times.is_empty() {
        Ok(serde_json::Value::Null)
    } else {
        let p95 = super::runtime::percentile(&times, 95)?;
        Ok(
            serde_json::json!({"timed_updates":times.len(),"median_seconds":super::runtime::percentile(&times,50)?,"p95_seconds":p95,"step_p95_budget":status.step_p95_budget,"step_p95_alert":status.step_p95_budget.is_some_and(|budget| p95 > budget)}),
        )
    }
}

fn render(status: &Status) -> Result<String> {
    serde_json::to_string_pretty(&serde_json::json!({"status":status,"timing":timing(status)?}))
        .map_err(Into::into)
}

pub(super) fn model_paths(root: &Path) -> Result<(PathBuf, PathBuf)> {
    let status: Status = serde_json::from_slice(
        &std::fs::read(root.join("status.json"))
            .with_context(|| format!("read byte run/bundle {}", root.display()))?,
    )?;
    ensure!(
        matches!(
            status.format.as_str(),
            "unifur-byte-run/1" | "unifur-byte-bundle/1"
        ),
        "unsupported byte model status format"
    );
    Ok((
        status
            .codec
            .as_ref()
            .context("byte model has no qualified codec")?
            .resolve(root)?,
        status
            .selected
            .as_ref()
            .context("byte model has no selected generator yet")?
            .resolve(root)?,
    ))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ComputeComparison {
    reasoning_flops: Option<f64>,
    baseline_flops: Option<f64>,
    relative_difference: Option<f64>,
    allocation: String,
}

fn compute_comparison(status: &Status) -> ComputeComparison {
    let total = |arm: &str| {
        status
            .measurements
            .iter()
            .filter(|measurement| measurement.arm == arm)
            .try_fold(0.0, |total, measurement| {
                Some(total + measurement.training_matmul_flops?)
            })
    };
    let reasoning = total("reasoning");
    let baseline = total("single_step");
    ComputeComparison {reasoning_flops:reasoning,baseline_flops:baseline,relative_difference:reasoning.zip(baseline).filter(|(a,b)|*a>0.0 && *b>0.0).map(|(a,b)|(a-b).abs()/a.max(b)),allocation:"separately trained single-step arm; default updates scale by configured recurrent depth; analytically counted matrix work for executed batches decides whether budgets match".to_string()}
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Qualification {
    passed: bool,
    split: String,
    requirements: Requirements,
    candidate_exact: f64,
    baseline_exact: Option<f64>,
    gain: Option<f64>,
    compute: ComputeComparison,
    reasons: Vec<String>,
}

fn qualify(
    candidate: &Evaluation,
    baseline: Option<&Evaluation>,
    requirements: &Requirements,
    compute: ComputeComparison,
    gaps: bool,
) -> Result<Qualification> {
    requirements.validate()?;
    let exact = candidate.scores.exact_rate()?;
    let baseline_exact = baseline
        .map(|report| report.scores.exact_rate())
        .transpose()?;
    let gain = baseline_exact.map(|baseline| exact - baseline);
    let mut reasons = Vec::new();
    if candidate.reference_over_budget > 0 {
        reasons.push("response budget cannot contain some complete reference answers".to_string());
    }
    if candidate.independent_groups < requirements.min_cases {
        reasons.push("too few independent evaluation groups".to_string());
    }
    if exact < requirements.min_exact {
        reasons.push("exact answer accuracy below requirement".to_string());
    }
    if candidate.scores.flip_pairs == 0 || candidate.scores.flip_rate()? < requirements.min_flip {
        reasons.push("strict flip performance below requirement or no flip pairs".to_string());
    }
    if candidate.scores.hold_pairs == 0 || candidate.scores.hold_rate()? < requirements.min_hold {
        reasons.push("hold performance below requirement or no hold pairs".to_string());
    }
    if candidate.scores.invalid_controls > 0
        || candidate.scores.valid_utf8 != candidate.scores.cases
    {
        reasons.push("invalid controls or invalid UTF-8".to_string());
    }
    if gain.is_none_or(|gain| gain < requirements.min_gain) {
        reasons.push(
            "no demonstrated gain over independently trained single-step baseline".to_string(),
        );
    }
    if gaps
        || compute
            .relative_difference
            .is_none_or(|difference| difference > requirements.max_compute_difference)
    {
        reasons.push("training work is unrecorded or compute budgets do not match".to_string());
    }
    if requirements
        .p95_seconds
        .is_some_and(|budget| candidate.p95_seconds > budget)
    {
        reasons.push("laptop p95 response budget exceeded".to_string());
    }
    Ok(Qualification {
        passed: reasons.is_empty(),
        split: candidate.split.clone(),
        requirements: requirements.clone(),
        candidate_exact: exact,
        baseline_exact,
        gain,
        compute,
        reasons,
    })
}

pub(super) fn run_qualify<B: Backend<FloatElem = f32>>(
    args: &QualifyArgs,
    device: &B::Device,
) -> Result<String> {
    let pack = BytePack::load(&args.pack)?;
    let status: Status = serde_json::from_slice(&std::fs::read(args.model.join("status.json"))?)?;
    ensure!(
        status.complete && status.pack_sha256 == pack.digest,
        "qualification needs a completed run on the pinned pack"
    );
    let pin: serde_json::Value =
        serde_json::from_slice(&std::fs::read(args.model.join("recipe.json"))?)?;
    let recipe: Recipe = serde_json::from_value(pin["recipe"].clone())?;
    let (codec, generator) = model_paths(&args.model)?;
    let (baseline_codec, baseline_generator) = match &args.baseline {
        Some(root) => model_paths(root)?,
        None => (
            codec.clone(),
            status
                .baseline
                .as_ref()
                .context("byte run has no independent single-step baseline")?
                .resolve(&args.model)?,
        ),
    };
    let session = Session::<B>::load(&codec, &generator, device)?;
    let baseline = Session::<B>::load(&baseline_codec, &baseline_generator, device)?;
    let baseline_spec = crate::ncm::generator::load_generator::<B>(&baseline_generator, device)?;
    ensure!(
        baseline_spec.spec.config.thinking_steps == 1
            && baseline_spec.spec.config.adaptive.is_none(),
        "qualification baseline must be independently trained with one fixed recurrent update"
    );
    let stage = pack.manifest.stages.last().context("no answer stage")?;
    let candidate = super::runtime::evaluate(
        &session,
        &pack,
        "test",
        stage,
        (args.max_windows, None, recipe.seed),
        None,
    )?;
    let reference = super::runtime::evaluate(
        &baseline,
        &pack,
        "test",
        stage,
        (args.max_windows, None, recipe.seed),
        None,
    )?;
    let report = qualify(
        &candidate,
        Some(&reference),
        &recipe.requirements,
        compute_comparison(&status),
        status.measurement_gaps || args.baseline.is_some(),
    )?;
    let text = serde_json::to_string_pretty(
        &serde_json::json!({"qualification":report,"candidate":candidate,"baseline":reference}),
    )?;
    crate::interop::write_atomic(&args.out, text.as_bytes())?;
    Ok(text)
}

fn save_inference<B: Backend<FloatElem = f32>, M: burn::module::Module<B>>(
    model: &M,
    source: &Path,
    out: &Path,
    kind: &str,
    codec_sha256: Option<&str>,
) -> Result<PathBuf> {
    let mut state = TrainState::for_model(source)?.context("export source has no native state")?;
    let source_hash = crate::checkpoint::file_sha256_hex(source)?;
    crate::checkpoint::save_training_checkpoint(model, out, kind, |entry, _| {
        state.model = entry;
        state.optimizer = None;
        state.ema = None;
        state.head = None;
        state.head_optimizer = None;
        state.host_rng = serde_json::Value::Null;
        state.extras["inference_source_sha256"] = source_hash.clone().into();
        state.extras["inference_only"] = true.into();
        if let Some(hash) = codec_sha256 {
            state.extras["tokenizer_sha256"] = hash.into();
        }
        state.saved_unix_secs = crate::checkpoint::unix_now();
        Ok(state)
    })
}

pub(super) fn run_export<B: Backend<FloatElem = f32>>(
    args: &ExportArgs,
    device: &B::Device,
) -> Result<String> {
    let mut status: Status =
        serde_json::from_slice(&std::fs::read(args.model.join("status.json"))?)?;
    let (codec, generator) = model_paths(&args.model)?;
    let generator = if args.baseline {
        status
            .baseline
            .as_ref()
            .context("no independent baseline to export")?
            .resolve(&args.model)?
    } else {
        generator
    };
    let _lock = crate::ncm::workflow::lock_run(&args.out)?; // audit-allow: the RAII guard holds the bundle lock until export returns
    let entries = std::fs::read_dir(&args.out)?.collect::<std::io::Result<Vec<_>>>()?;
    ensure!(
        entries.iter().all(|entry| entry.file_name() == ".run.lock"),
        "byte export directory must be empty"
    );
    let loaded_codec = crate::ncm::cli::load_tokenizer::<B>(&codec, device)?;
    let exported_codec = save_inference(
        &loaded_codec,
        &codec,
        &args.out.join("codec"),
        "ncm-tokenizer",
        None,
    )?;
    let reloaded_codec = crate::ncm::cli::load_tokenizer::<B>(&exported_codec, device)?;
    ensure!(
        crate::checkpoint::canonical_hash_hex(&reloaded_codec)
            == crate::checkpoint::canonical_hash_hex(&loaded_codec),
        "native codec export changed parameter values"
    );
    let loaded_generator = crate::ncm::generator::load_generator::<B>(&generator, device)?;
    let exported_generator = save_inference(
        &loaded_generator.model,
        &generator,
        &args.out.join("generator"),
        "ncm-generator",
        Some(&crate::checkpoint::file_sha256_hex(&exported_codec)?),
    )?;
    let reloaded_generator =
        crate::ncm::generator::load_generator::<B>(&exported_generator, device)?;
    ensure!(
        crate::checkpoint::canonical_hash_hex(&reloaded_generator.model)
            == crate::checkpoint::canonical_hash_hex(&loaded_generator.model),
        "native generator export changed parameter values"
    );
    status.format = "unifur-byte-bundle/1".to_string();
    status.codec = Some(Checkpoint::of(&args.out, &exported_codec)?);
    status.selected = Some(Checkpoint::of(&args.out, &exported_generator)?);
    status.baseline = None;
    status.phases.clear();
    status.measurements.clear();
    status.measurement_gaps = true;
    if args.baseline {
        status.qualification = None;
    }
    status.save(&args.out)?;
    Session::<B>::load(&exported_codec, &exported_generator, device)?;
    Ok(format!(
        "exported portable byte model to {}",
        args.out.display()
    ))
}
