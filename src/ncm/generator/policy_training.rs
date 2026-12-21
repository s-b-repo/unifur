//! Grouped policy updates over complete concept trajectories.

use super::{
    decode_tokens, generate_levels, load_generator, ncm_cert, new_optimizer, read_state, verified,
    CodeSampling, ConceptFieldLm, GeneratorExtras, GeneratorOptimRecord, InnerCodec,
    NcmTrainConfig, VerifiedUpdates, STATE_KIND,
};
use crate::checkpoint::{self, TrainState};
use crate::corpus::TokenCorpus;
use crate::ncm::cli::load_tokenizer;
use crate::ncm::instruction::ResponseScores;
use crate::ncm::workflow::{ids, lock_run, Pack};
use crate::ncm::{ConceptCodec as _, LevelModel as _};
use crate::verify::Certificate;
use anyhow::{ensure, Context as _, Result};
use burn::module::AutodiffModule as _;
use burn::tensor::{activation::log_softmax, backend::Backend, Int, Tensor};
use burn_ndarray::NdArrayDevice;
use burn_optim::{GradientsParams, Optimizer as _};
use clap::Args;
use rand::{Rng as _, SeedableRng as _};
use rand_chacha::ChaCha12Rng;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

type Cpu = burn_ndarray::NdArray<f32>;
type Train = burn_autodiff::Autodiff<Cpu>;

/// Grouped post-training settings, saved with the optimizer and run identity.
#[derive(Args, Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PolicyOptions {
    #[arg(long, default_value_t = 10)]
    pub steps: usize,
    #[arg(long, default_value_t = 2)]
    pub batch_size: usize,
    #[arg(long, default_value_t = 4)]
    pub group_size: usize,
    #[arg(long, default_value_t = 2)]
    pub updates: usize,
    #[arg(long, default_value_t = 0.2)]
    pub clip_ratio: f64,
    #[arg(long, default_value_t = 1e-4)]
    pub lr: f64,
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    #[arg(long, default_value_t = 5)]
    pub checkpoint_every: usize,
}

impl Default for PolicyOptions {
    fn default() -> Self {
        Self {
            steps: 10,
            batch_size: 2,
            group_size: 4,
            updates: 2,
            clip_ratio: 0.2,
            lr: 1e-4,
            seed: 42,
            checkpoint_every: 5,
        }
    }
}

impl PolicyOptions {
    pub(in crate::ncm) fn validate(&self) -> Result<()> {
        ensure!(self.steps > 0 && self.batch_size > 0 && self.group_size >= 2 && self.updates > 0
            && self.checkpoint_every > 0 && self.batch_size.checked_mul(self.group_size).is_some(),
            "policy steps, batch, updates and checkpoint interval must be positive and group size at least two");
        ensure!(
            self.lr.is_finite() && self.lr > 0.0,
            "policy learning rate must be finite and positive"
        );
        ensure!(
            self.clip_ratio > 0.0 && self.clip_ratio <= 1.0,
            "policy clip ratio must be in (0, 1]"
        );
        Ok(())
    }
}

#[derive(Args, Debug, Clone)]
pub struct PolicyArgs {
    #[arg(long)]
    pub pack: PathBuf,
    #[arg(long)]
    pub tokenizer: PathBuf,
    /// Supervised generator to start from.
    #[arg(long)]
    pub generator: PathBuf,
    #[arg(long)]
    pub out: PathBuf,
    #[command(flatten)]
    pub options: PolicyOptions,
    /// Pause this run after the given absolute rollout round.
    #[arg(long)]
    pub stop_after: Option<usize>,
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub(in crate::ncm) struct PolicyReport {
    pub(in crate::ncm) rounds: usize,
    pub(in crate::ncm) optimizer_updates: usize,
    #[serde(default)]
    rejected_attempts: usize,
    pub(in crate::ncm) active_prompt_groups: usize,
    pub(in crate::ncm) reward_mean: f64,
    pub(in crate::ncm) last_loss: Option<f64>,
    pub(in crate::ncm) checkpoint: Option<PathBuf>,
}

fn advantages(rewards: &[f32], group_size: usize) -> (Vec<f32>, usize) {
    let mut groups = 0;
    let mut normalized = Vec::with_capacity(rewards.len());
    for group in rewards.chunks_exact(group_size) {
        if group.windows(2).all(|pair| pair[0] == pair[1]) {
            normalized.extend(std::iter::repeat_n(0.0, group_size));
            continue;
        }
        groups += 1;
        let mean = group.iter().copied().map(f64::from).sum::<f64>() / group_size as f64;
        let variance = group
            .iter()
            .map(|&r| (f64::from(r) - mean).powi(2))
            .sum::<f64>()
            / group_size as f64;
        let scale = variance.sqrt().max(1e-6);
        normalized.extend(
            group
                .iter()
                .map(|&r| ((f64::from(r) - mean) / scale) as f32),
        );
    }
    (normalized, groups)
}

fn selected_log_probs<B: Backend>(logits: Tensor<B, 3>, codes: Tensor<B, 2, Int>) -> Tensor<B, 2> {
    let shape = codes.dims();
    log_softmax(logits, 2)
        .gather(2, codes.unsqueeze_dim::<3>(2))
        .reshape(shape)
}

fn clipped_loss<B: Backend>(
    new: Tensor<B, 2>,
    old: Tensor<B, 2>,
    advantage: Tensor<B, 2>,
    clip: f64,
) -> Tensor<B, 2> {
    let ratio = (new - old.detach()).clamp(-20.0, 20.0).exp();
    (ratio.clone() * advantage.clone())
        .min_pair(ratio.clamp(1.0 - clip, 1.0 + clip) * advantage)
        .neg()
}

pub(in crate::ncm) fn run(
    args: &PolicyArgs,
    device: &NdArrayDevice,
    progress: &mut dyn FnMut(&str),
) -> Result<PolicyReport> {
    let options = &args.options;
    options.validate()?;
    let end = args.stop_after.unwrap_or(options.steps);
    ensure!(
        (1..=options.steps).contains(&end),
        "policy stop-after is outside the configured rounds"
    );
    let lock = lock_run(&args.out)?;
    let pack = Pack::load(&args.pack)?;
    let corpus_path = pack.corpus("train.aligned.bin", pack.span())?;
    let mut corpus = TokenCorpus::streaming(&corpus_path)?;
    let codec = load_tokenizer::<Train>(&args.tokenizer, device)?;
    pack.check_codec(&codec)?;
    pack.check_checkpoint_vocabulary(&args.tokenizer)?;
    let tokenizer_sha256 = checkpoint::file_sha256_hex(&args.tokenizer)?;
    let baseline_sha256 = checkpoint::file_sha256_hex(&args.generator)?;
    let pinned = serde_json::json!({"policy": options, "pack_sha256": pack.digest,
        "baseline_sha256": baseline_sha256, "tokenizer_sha256": tokenizer_sha256});
    let resume = checkpoint::latest_in_dir(&args.out, "ncm-generator")?;
    let mut report = PolicyReport::default();
    let mut optimizer = new_optimizer(&NcmTrainConfig {
        weight_decay: 0.0,
        ..NcmTrainConfig::default()
    });
    let mut model_state = match resume {
        Some(path) => {
            let (state, _) = read_state(&path)?;
            ensure!(
                state.config == pinned,
                "policy checkpoint belongs to another recipe, pack, or baseline"
            );
            ensure!(
                state.step <= end,
                "policy checkpoint is past requested stop-after"
            );
            let slots = state
                .optimizer
                .as_ref()
                .context("policy checkpoint has no optimizer state")?;
            optimizer = optimizer.load_record(checkpoint::load_record::<
                Train,
                GeneratorOptimRecord<Train>,
            >(
                &TrainState::dir_for(&path), slots, device
            )?);
            report = serde_json::from_value(
                state
                    .extras
                    .get("policy_report")
                    .cloned()
                    .context("policy checkpoint has no report")?,
            )?;
            ensure!(
                report.rounds == state.step,
                "policy report step differs from checkpoint"
            );
            report.checkpoint = Some(path.clone());
            load_generator::<Train>(&path, device)?
        }
        None => load_generator::<Train>(&args.generator, device)?,
    };
    let spec = &model_state.spec;
    ensure!(
        model_state.tokenizer_sha256 == tokenizer_sha256
            && spec.config.prompt_len == pack.prompt
            && spec.config.pad_id == usize::from(pack.special.pad),
        "policy generator, codec, and pack layout differ"
    );
    ensure!(
        spec.config.dropout == 0.0,
        "policy replay requires a deterministic generator with zero dropout"
    );
    let inner_codec = InnerCodec::<Train, _>::new(&codec);
    let schedule = codec.schedule();
    let rows = corpus.len() / pack.span();
    let sample = CodeSampling {
        temperature: 1.0,
        top_k: 0,
    };
    let relax = spec.config.relax();
    for step in report.rounds..end {
        let mut rng = ChaCha12Rng::seed_from_u64(crate::train::step_seed(options.seed, step));
        let data = (0..options.batch_size)
            .map(|_| corpus.window(rng.random_range(0..rows) * pack.span(), pack.span()))
            .collect::<Result<Vec<_>>>()?;
        let pairs = data
            .iter()
            .map(|row| pack.split_record(row))
            .collect::<Result<Vec<_>>>()?;
        let prompts: Vec<_> = pairs
            .iter()
            .flat_map(|&(prompt, _)| std::iter::repeat_n(prompt, options.group_size))
            .collect();
        let references = pairs
            .iter()
            .flat_map(|&(_, reference)| std::iter::repeat_n(reference, options.group_size));
        let batch = prompts.len();
        let prompt = ids::<Cpu>(&prompts, pack.prompt, device);
        let base = model_state.model.valid();
        let field = ConceptFieldLm::new(&base, &inner_codec, relax)?;
        let run = generate_levels(
            &field,
            &inner_codec,
            Some(prompt.clone()),
            batch,
            &sample,
            true,
            &mut rng,
        )?;
        let tokens = decode_tokens(&inner_codec, &run.codes, batch, 0.0, &mut rng)?;
        let mut scores = ResponseScores::default();
        let rewards = tokens
            .iter()
            .zip(references)
            .map(|(output, reference)| scores.observe(output, reference, pack.special))
            .collect::<Result<Vec<_>>>()?;
        let (advantage, active) = advantages(&rewards, options.group_size);
        report.active_prompt_groups += active;
        report.reward_mean = rewards.iter().copied().map(f64::from).sum::<f64>() / batch as f64;
        report.last_loss = None;
        if active > 0 {
            let old: Vec<_> = run
                .logits
                .into_iter()
                .zip(run.codes.iter().cloned())
                .map(|(logits, code)| {
                    Tensor::<Train, 2>::from_inner(selected_log_probs(logits, code))
                })
                .collect();
            let codes: Vec<_> = run
                .codes
                .into_iter()
                .map(Tensor::<Train, 2, Int>::from_inner)
                .collect();
            let prompt = Tensor::<Train, 2, Int>::from_inner(prompt);
            let weights =
                Tensor::<Train, 1>::from_floats(advantage.as_slice(), device).reshape([batch, 1]);
            for update in 0..options.updates {
                let field = ConceptFieldLm::new(&model_state.model, &codec, relax)?;
                let mut loss = Tensor::<Train, 1>::zeros([1], device);
                for (level, code) in codes.iter().enumerate() {
                    let prefix = codec.reconstruct(&codes[..level], batch)?;
                    let logits = field.level_logits(level, prefix, Some(prompt.clone()))?;
                    let new = selected_log_probs(logits, code.clone());
                    loss = loss
                        + clipped_loss(
                            new,
                            old[level].clone(),
                            weights.clone(),
                            options.clip_ratio,
                        )
                        .sum();
                }
                loss = loss.div_scalar((batch * schedule.lengths().iter().sum::<usize>()) as f64);
                let value = loss.clone().into_scalar();
                ensure!(
                    value.is_finite(),
                    "nonfinite policy loss at round {}, update {}",
                    step + 1,
                    update + 1
                );
                let mut grads = GradientsParams::from_grads(loss.backward(), &model_state.model);
                let norm = crate::quality::global_grad_norm(&model_state.model, &grads);
                ensure!(
                    norm.is_finite(),
                    "nonfinite policy gradient at round {}",
                    step + 1
                );
                if norm > 1.0 {
                    crate::schedule::clip_gradients(&mut grads, &model_state.model, norm, 1.0);
                }
                let accepted = verified::apply(
                    &model_state.model,
                    &optimizer,
                    &grads,
                    options.lr,
                    VerifiedUpdates::default(),
                    |_| Ok(0.0),
                )
                .with_context(|| format!("policy round {}, update {}", step + 1, update + 1))?;
                model_state.model = accepted.model;
                optimizer = accepted.optimizer;
                report.rejected_attempts += accepted.rejected;
                report.last_loss = Some(f64::from(value));
                report.optimizer_updates += 1;
            }
        }
        report.rounds = step + 1;
        progress(&format!(
            "policy round {} reward {:.4}, active prompt groups {active}, updates {}",
            report.rounds, report.reward_mean, report.optimizer_updates
        ));
        if report.rounds == end || report.rounds % options.checkpoint_every == 0 {
            let invalid = crate::quality::non_finite_parameters(&model_state.model);
            ensure!(
                invalid == 0,
                "policy round {}: refusing to save {invalid} non-finite parameter tensors",
                report.rounds
            );
            let path = checkpoint::save_training_checkpoint(
                &model_state.model,
                &args.out,
                "ncm-generator",
                |model, state_dir| {
                    let mut extras = serde_json::to_value(GeneratorExtras {
                        tokenizer_sha256: tokenizer_sha256.clone(),
                        spec: spec.clone(),
                        level_importance: None,
                        level_mix: None,
                        aux_optimizer: None,
                    })?;
                    extras["policy_report"] = serde_json::to_value(&report)?;
                    let slots = checkpoint::save_record::<Train, _>(
                        optimizer.to_record(),
                        state_dir,
                        "optimizer",
                    )?;
                    Ok(TrainState {
                        format_version: checkpoint::STATE_FORMAT_VERSION,
                        kind: STATE_KIND.into(),
                        step: report.rounds,
                        seed: options.seed,
                        host_rng: serde_json::Value::Null,
                        config: pinned.clone(),
                        build: checkpoint::BuildInfo::current(),
                        datasets: Vec::new(),
                        model,
                        optimizer: Some(slots),
                        ema: None,
                        head: None,
                        head_optimizer: None,
                        extras,
                        saved_unix_secs: checkpoint::unix_now(),
                    })
                },
            )?;
            report.checkpoint = Some(path);
        }
    }
    drop(lock);
    Ok(report)
}

pub(crate) fn certificates() -> Result<Vec<Certificate>> {
    let (advantages, active) = advantages(&[0., 2., 3., 3.], 2);
    let device = Default::default();
    let new = Tensor::<Train, 2>::from_floats([[0.5], [2.0], [1.1], [1.1]], &device)
        .log()
        .require_grad();
    let control = Tensor::<Train, 2>::from_floats([[-1.], [1.], [-1.], [1.]], &device);
    let old = Tensor::zeros([4, 1], &device);
    let gradient = new
        .grad(
            &clipped_loss(new.clone(), old, control, 0.2)
                .mean()
                .backward(),
        )
        .context("policy objective has no gradient")?
        .into_data();
    let residual = gradient
        .iter::<f64>()
        .zip([0., 0., 0.275, -0.275])
        .map(|(actual, expected)| (actual - expected).abs())
        .fold(0.0, f64::max);
    Ok(vec![ncm_cert("grouped_policy_clips_after_normalizing_each_prompt", "Equal rewards carry zero advantage, and the clipped ratio has the expected signed gradients.",
        residual.max(f64::from(u8::from(active != 1 || advantages != [-1., 1., 0., 0.]))), 1e-6)])
}
