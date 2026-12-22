//! Training and evaluation of the NCM tokenizer.
//!
//! # Data
//!
//! Training windows are `L` tokens read from a crate corpus (headerless
//! little-endian `u16`, BOS = 256 / EOS = 257, [`crate::corpus`]), sampled
//! uniformly with replacement from the training region. Validation never
//! overlaps it:
//!
//! - with one or more `val_corpora` (e.g. the per-field `<field>.val.corpus.bin`
//!   files cut at document level upstream), each is its own validation set,
//!   reported separately, and the whole training corpus trains;
//! - with none, the tail `val_fraction` of the training corpus is held out,
//!   the cut moved forward to the next BOS so no document straddles the
//!   split.
//!
//! Validation windows are non-overlapping tiles from the start of each set,
//! so they are the same windows at every evaluation.
//!
//! # Loop
//!
//! AdamW (β = 0.9 / 0.95), linear warmup over 5% of the run then cosine decay
//! to 10% of the peak ([`LrSchedule::WarmupCosine`]), global-norm clipping,
//! optional gradient accumulation with the crate's convention (each
//! micro-batch's loss scaled by `1/k`, gradients summed:
//! [`GradientAccumulator`]). Codebook statistics are summed over the
//! micro-batches of a step and folded into the EMA once per optimizer step;
//! dead codes are swept every `restart_every` steps. The device RNG is
//! reseeded from `(seed, step)` at every step and the host RNG is saved in the
//! training state ([`crate::train::step_seed`]), so `--resume` restores the
//! exact state: the first resumed step's forward pass is bit-identical to the
//! interrupted run's. Later steps agree only to rounding, because on the
//! `NdArray` backend the backward pass is not bit-reproducible (two identical
//! backward passes differ by ~1e-6 relative; measured, see
//! `super::CROSS_PASS_GRADIENT_TOLERANCE`).
//!
//! # Optional intent alignment (off by default, unvalidated)
//!
//! With [`IntentConfig::weight`] `λ > 0` an auxiliary term asks the coarse
//! concepts to carry what a frozen *reader* model takes from the same
//! window: the straight-through `ẑ^(c)` of the first `c` levels is averaged
//! over positions, projected by a small linear head, and compared (cosine or
//! MSE) with the reader's mean hidden state. The reader is a nina student
//! checkpoint ([`load_student_reader`]) evaluated on the inner backend, so no
//! gradient can reach it. **Whether this makes the codes carry intent is not
//! measured by anything here**; treat it as an experiment until a downstream
//! evaluation says otherwise. At `λ = 0` the term is not computed at all: the
//! reader is never called, the head gets no gradient and the loss is bit for
//! bit that of a run without it (certificate `intent_weight_zero_skips_the_term`);
//! the gradients then agree to the backend's backward reproducibility
//! (`intent_weight_zero_matches_gradients`). The head is built after the
//! tokenizer and draws nothing from the host RNG, so turning the term on never
//! changes the tokenizer's initialization or its batches.
//!
//! # Optional field-DRO sampling (off by default)
//!
//! With [`TokenizerTrainConfig::field_dro`] set, each field has its own
//! training stream and every window is drawn as "field `f ~ π`, then a window
//! uniformly inside `f`'s stream" (Group-DRO with a reference, as in DoReMi,
//! arXiv:2305.10429). The training corpus then only seeds the codebooks, so
//! with the same seed a field-DRO run starts from the initialization of a
//! plain run on the same corpus. After each optimizer step the per-row
//! reconstruction CE (at each row's nested-dropout cutoff `c`) is compared
//! with a reference `ref_f[c]`, and the field weights take one
//! exponentiated-gradient step ([`field_dro_step`]):
//!
//! ```text
//! x_f = mean over f's rows of (CE − ref_f[c])         (fields present in the step)
//! e_f ← (1 − s)·e_f + s·max(x_f, 0)
//! λ_f ← λ_f·exp(η·e_f),  λ ← λ / Σλ                    (in log space)
//! π   = (1 − ρ)·λ + ρ·size_share
//! ```
//!
//! The loss stays the plain mean over rows. Dead codes are then restarted
//! from the rows of the field with the largest excess (when one is
//! positive). Without a reference the fields are drawn by size share and
//! nothing is reweighted. The closed form of the weights under a fixed loss
//! vector is the certificate `field_dro_weights_match_the_closed_form`. With
//! the option off (`None`, the default) the trainer makes exactly the host-RNG
//! draws and the forward passes it made before the option existed, and the
//! option is left out of the recorded configuration.

use super::{code_usage, straight_through, LevelStats, NcmTokenizer, NcmTokenizerConfig};
use crate::checkpoint::{self, DatasetIdentity, TrainState};
use crate::corpus::TokenCorpus;
use crate::ncm::generator::{verified, VerifiedUpdates};
use crate::ncm::ConceptCodec;
use crate::quality::global_grad_norm;
use crate::schedule::{clip_gradients, Cycle, GradientAccumulator, LrSchedule};
use anyhow::{bail, ensure, Context as _, Result};
use burn::module::{AutodiffModule, Module, ModuleVisitor, Param};
use burn::tensor::activation::log_softmax;
use burn::tensor::backend::{AutodiffBackend, Backend};
use burn::tensor::{Int, Tensor};
use burn_nn::{Linear, LinearConfig};
use burn_optim::{AdamWConfig, GradientsParams, Optimizer};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha12Rng;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// The `kind` this trainer writes into [`TrainState`].
pub const STATE_KIND: &str = "ncm-tokenizer";

/// File stem of the content-addressed tokenizer checkpoints.
pub const CHECKPOINT_STEM: &str = "ncm-tokenizer";

/// How the intent term compares the projected concept with the reader.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum IntentLoss {
    /// `1 − cos(p, r)`, scale-free.
    Cosine,
    /// `mean((p − r)²)`.
    Mse,
}

impl IntentLoss {
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "cosine" => Ok(Self::Cosine),
            "mse" => Ok(Self::Mse),
            other => bail!("unknown intent loss '{other}' (expected cosine|mse)"),
        }
    }
}

/// The optional intent-alignment term. Off unless `weight > 0`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IntentConfig {
    /// `λ`. Zero means the term is never computed.
    pub weight: f64,
    /// `c`: the term reads `ẑ^(c)`, the first `c` levels.
    pub levels: usize,
    pub loss: IntentLoss,
    /// Where the reader came from, for the record.
    #[serde(default)]
    pub reader: Option<String>,
}

impl IntentConfig {
    pub fn is_active(&self) -> bool {
        self.weight != 0.0
    }
}

/// A frozen model that summarises a token window as one vector.
pub trait IntentReader<B: Backend> {
    /// Width of the summary.
    fn width(&self) -> usize;
    /// Summaries `[b, width]` of token windows `[b, L]`.
    fn read(&self, tokens: Tensor<B, 2, Int>) -> Result<Tensor<B, 2>>;
    /// One line naming the reader.
    fn describe(&self) -> String;
}

/// A nina student as an intent reader: the mean over positions of its
/// residual stream after the geometric write-back.
pub struct StudentReader<B: Backend<FloatElem = f32>> {
    student: crate::student::GeometricStudent<B>,
    description: String,
}

impl<B: Backend<FloatElem = f32>> StudentReader<B> {
    /// Wrap a loaded student that will read windows of `seq_len` tokens.
    pub fn new(
        student: crate::student::GeometricStudent<B>,
        seq_len: usize,
        description: String,
    ) -> Result<Self> {
        let trunk = student.trunk();
        ensure!(
            !trunk.positions_bounded() || seq_len <= trunk.context(),
            "the reader's context is {} tokens, the tokenizer reads windows of {seq_len}",
            trunk.context()
        );
        Ok(Self {
            student,
            description,
        })
    }
}

impl<B: Backend<FloatElem = f32>> IntentReader<B> for StudentReader<B> {
    fn width(&self) -> usize {
        self.student.config().hidden_size
    }

    fn read(&self, tokens: Tensor<B, 2, Int>) -> Result<Tensor<B, 2>> {
        let hidden = self.student.forward(tokens)?.hidden;
        let [b, _, h] = hidden.dims();
        Ok(hidden.mean_dim(1).reshape([b, h]).detach())
    }

    fn describe(&self) -> String {
        self.description.clone()
    }
}

/// Load a nina student checkpoint as an intent reader. Its architecture
/// comes from `config` (a `StudentConfig` JSON) or, without one, from the
/// `student_config` its training state recorded.
pub fn load_student_reader<B: Backend<FloatElem = f32>>(
    checkpoint_path: &Path,
    config: Option<&Path>,
    seq_len: usize,
    device: &B::Device,
) -> Result<StudentReader<B>> {
    let student_config: crate::student::StudentConfig = match config {
        Some(path) => {
            let text = std::fs::read_to_string(path)
                .with_context(|| format!("read student config {}", path.display()))?;
            serde_json::from_str(&text)
                .with_context(|| format!("parse student config {}", path.display()))?
        }
        None => {
            let state = TrainState::for_model(checkpoint_path)?.with_context(|| {
                format!(
                    "{} has no training state to read its architecture from; pass the \
                     student config JSON explicitly",
                    checkpoint_path.display()
                )
            })?;
            ensure!(
                state.kind == "student",
                "{} is a '{}' checkpoint; the intent reader must be a nina student",
                checkpoint_path.display(),
                state.kind
            );
            let value = state
                .config
                .get("student_config")
                .cloned()
                .context("the student's training state records no student_config")?;
            serde_json::from_value(value).context("parse the recorded student_config")?
        }
    };
    student_config.validate()?;
    let student = crate::student::GeometricStudent::<B>::new(&student_config, device)?;
    crate::tensor_ext::force_initialization(&student);
    let student = checkpoint::load::<B, _>(student, checkpoint_path, device)?;
    StudentReader::new(
        student,
        seq_len,
        format!(
            "student {} (hidden {})",
            checkpoint_path.display(),
            student_config.hidden_size
        ),
    )
}

/// A lexical baseline reader: the normalised byte histogram of the window.
/// It carries no meaning beyond token counts, which is what makes it the
/// right control for the intent term.
#[derive(Debug, Clone, Copy)]
pub struct ByteHistogramReader {
    pub vocab: usize,
}

impl<B: Backend> IntentReader<B> for ByteHistogramReader {
    fn width(&self) -> usize {
        self.vocab
    }

    fn read(&self, tokens: Tensor<B, 2, Int>) -> Result<Tensor<B, 2>> {
        let [b, _] = tokens.dims();
        let one_hot: Tensor<B, 3, Int> = tokens.one_hot(self.vocab);
        Ok(one_hot.float().mean_dim(1).reshape([b, self.vocab]))
    }

    fn describe(&self) -> String {
        format!("byte histogram over {} tokens", self.vocab)
    }
}

/// The intent term's projection from the latent width to the reader's.
#[derive(Module, Debug)]
pub struct IntentHead<B: Backend> {
    proj: Linear<B>,
}

impl<B: Backend> IntentHead<B> {
    pub fn new(latent_dim: usize, reader_width: usize, device: &B::Device) -> Self {
        Self {
            proj: LinearConfig::new(latent_dim, reader_width)
                .with_bias(true)
                .init(device),
        }
    }

    pub fn width(&self) -> usize {
        let [_, out] = self.proj.weight.val().dims();
        out
    }
}

/// What the optimizer steps: the tokenizer, plus the intent head when the
/// intent term is on. With it off this is the tokenizer alone.
#[derive(Module, Debug)]
pub struct NcmTrainee<B: Backend> {
    pub tokenizer: NcmTokenizer<B>,
    pub intent: Option<IntentHead<B>>,
}

/// Host values of one micro-batch's loss terms.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct LossParts {
    pub total: f64,
    pub recon_ce: f64,
    pub commitment: f64,
    pub codebook: f64,
    /// The commitment term as the loss reads it: each level's slice weighted
    /// by its own `commitment_beta_of`. Equal to `commitment` whenever every
    /// level's β is the global one.
    #[serde(default)]
    pub commitment_weighted: f64,
    pub intent: f64,
    /// Token accuracy of the training reconstruction (at each sample's cutoff).
    pub accuracy: f64,
}

impl LossParts {
    fn accumulate(&mut self, other: &Self, weight: f64) {
        self.total += other.total * weight;
        self.recon_ce += other.recon_ce * weight;
        self.commitment += other.commitment * weight;
        self.codebook += other.codebook * weight;
        self.commitment_weighted += other.commitment_weighted * weight;
        self.intent += other.intent * weight;
        self.accuracy += other.accuracy * weight;
    }
}

/// One micro-batch's gradients, loss terms and codebook statistics.
#[derive(Debug)]
pub struct MicroOutcome<B: AutodiffBackend> {
    pub grads: GradientsParams,
    pub losses: LossParts,
    pub stats: Vec<LevelStats<B>>,
    pub pooled: Vec<Tensor<B, 3>>,
    /// Per-row reconstruction CE (each row at its cutoff), read from the
    /// detached logits; empty unless requested.
    pub row_ce: Vec<f64>,
    /// The quantization's per-level commitment shares, for the certificates.
    pub shares: Vec<f64>,
}

fn scalar<B: Backend>(t: Tensor<B, 1>) -> f64 {
    t.into_data().iter::<f64>().next().unwrap_or(f64::NAN)
}

fn intent_term<B: AutodiffBackend>(
    tokenizer: &NcmTokenizer<B>,
    head: &IntentHead<B>,
    z: Tensor<B, 3>,
    codes: &[Tensor<B, 2, Int>],
    tokens: Tensor<B, 2, Int>,
    config: &IntentConfig,
    reader: &dyn IntentReader<B::InnerBackend>,
) -> Result<Tensor<B, 1>> {
    let [b, _, d] = z.dims();
    ensure!(
        (1..=codes.len()).contains(&config.levels),
        "intent levels must be in 1..={}, got {}",
        codes.len(),
        config.levels
    );
    ensure!(
        reader.width() == head.width(),
        "the reader summarises to width {}, the intent head projects to {}",
        reader.width(),
        head.width()
    );
    let prefix = codes.get(..config.levels).unwrap_or(&[]);
    let coarse = straight_through(z, tokenizer.reconstruct(prefix, b)?);
    let concept = head.proj.forward(coarse.mean_dim(1).reshape([b, d]));
    let target = Tensor::<B, 2>::from_inner(reader.read(tokens.inner())?);
    Ok(match config.loss {
        IntentLoss::Cosine => {
            let dot = (concept.clone() * target.clone()).sum_dim(1);
            let norms = (concept.clone() * concept).sum_dim(1).sqrt()
                * (target.clone() * target).sum_dim(1).sqrt();
            (dot / norms.add_scalar(1e-8)).mean().neg().add_scalar(1.0)
        }
        IntentLoss::Mse => (concept - target).powf_scalar(2.0).mean(),
    })
}

/// Forward and backward of one micro-batch.
///
/// `cutoffs` are the per-sample nested-dropout cutoffs; `loss_scale` is the
/// accumulator's `1/k`. The intent term runs only when `intent` is given
/// *and* its weight is non-zero.
pub fn micro_step<B: AutodiffBackend>(
    trainee: &NcmTrainee<B>,
    tokens: Tensor<B, 2, Int>,
    cutoffs: &[usize],
    loss_scale: f64,
    intent: Option<(&IntentConfig, &dyn IntentReader<B::InnerBackend>)>,
) -> Result<MicroOutcome<B>> {
    micro_step_with_rows(trainee, tokens, cutoffs, loss_scale, intent, false)
}

/// [`micro_step`], also returning the per-row reconstruction CE when
/// `per_row` is set. The rows are read from detached logits, so the loss and
/// its gradients are those of [`micro_step`]; with `per_row` unset nothing
/// extra is computed.
pub fn micro_step_with_rows<B: AutodiffBackend>(
    trainee: &NcmTrainee<B>,
    tokens: Tensor<B, 2, Int>,
    cutoffs: &[usize],
    loss_scale: f64,
    intent: Option<(&IntentConfig, &dyn IntentReader<B::InnerBackend>)>,
    per_row: bool,
) -> Result<MicroOutcome<B>> {
    micro_step_with_padding_loss(
        trainee,
        tokens,
        cutoffs,
        loss_scale,
        intent,
        per_row,
        (None, None),
    )
}

/// The relative weight of the padding token in codec-training losses.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PaddingLoss {
    pub pad_id: u16,
    pub weight: f64,
    /// Apply `weight` as a total mass budget per answer.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub balanced: bool,
}

impl PaddingLoss {
    fn weights<B: Backend>(self, tokens: Tensor<B, 2, Int>) -> Tensor<B, 2> {
        if self.balanced {
            let [batch, len] = tokens.dims();
            let device = tokens.device();
            let mut weights: Vec<f32> = tokens
                .into_data()
                .iter::<i64>()
                .map(|id| f32::from(u8::from(id != i64::from(self.pad_id))))
                .collect();
            weights
                .chunks_exact_mut(len)
                .for_each(|row| crate::ncm::instruction::balance_answer(row, self.weight as f32));
            return Tensor::<B, 1>::from_floats(weights.as_slice(), &device).reshape([batch, len]);
        }
        let weights = Tensor::ones(tokens.dims(), &tokens.device());
        weights.mask_fill(tokens.equal_elem(self.pad_id), self.weight)
    }
}

/// Reduce a loss of shape `[b, L, features]`. Weight one applies to every
/// response position, including EOS. An all-PAD batch at weight zero has no
/// reconstruction or latent loss and contributes zero gradient to both.
fn position_loss<B: Backend>(loss: Tensor<B, 3>, weights: Option<&Tensor<B, 2>>) -> Tensor<B, 1> {
    match weights {
        Some(weights) => {
            let [b, l, _] = loss.dims();
            let normalizer = weights.clone().sum().clamp_min(f32::MIN_POSITIVE);
            (loss.mean_dim(2).reshape([b, l]) * weights.clone()).sum() / normalizer
        }
        None => loss.mean(),
    }
}

/// Compare the weighted loss and per-position gradient with the host formula.
pub(super) fn padding_loss_residual() -> Result<f64> {
    type B = burn_autodiff::Autodiff<burn_ndarray::NdArray<f32>>;
    let device = Default::default();
    let ids = Tensor::<B, 2, Int>::from_ints([[10, 1, 2, 2]], &device);
    let loss = Tensor::<B, 3>::from_floats(
        [[[2.0, 4.0], [2.0, 4.0], [10.0, 10.0], [10.0, 10.0]]],
        &device,
    )
    .require_grad();
    let positions = PaddingLoss {
        pad_id: 2,
        weight: 0.125,
        balanced: false,
    }
    .weights(ids);
    let actual = position_loss(loss.clone(), Some(&positions));
    let value_error = (scalar(actual.clone()) - 8.5 / 2.25).abs();
    let grads = actual.backward();
    let grad = loss
        .grad(&grads)
        .context("no gradient reached the weighted loss inputs")?;
    let gradient_error = grad
        .into_data()
        .iter::<f64>()
        .zip([1.0, 1.0, 1.0, 1.0, 0.125, 0.125, 0.125, 0.125])
        .map(|(actual, weight)| (actual - weight / 4.5).abs())
        .fold(0.0, f64::max);
    let only_pad = Tensor::<B, 2, Int>::from_ints([[2, 2, 2, 2]], &device);
    let zeros = PaddingLoss {
        pad_id: 2,
        weight: 0.0,
        balanced: false,
    }
    .weights(only_pad);
    let empty_error = scalar(position_loss(loss, Some(&zeros))).abs();
    Ok(value_error.max(gradient_error).max(empty_error))
}

fn micro_step_with_padding_loss<B: AutodiffBackend>(
    trainee: &NcmTrainee<B>,
    tokens: Tensor<B, 2, Int>,
    cutoffs: &[usize],
    loss_scale: f64,
    intent: Option<(&IntentConfig, &dyn IntentReader<B::InnerBackend>)>,
    per_row: bool,
    objective: (Option<PaddingLoss>, Option<usize>),
) -> Result<MicroOutcome<B>> {
    let tokenizer = &trainee.tokenizer;
    let config = tokenizer.config();
    // The per-level commitment weights: level `k`'s slice of the commitment
    // term carries `commitment_beta_of(k)`, so raising one level's β raises
    // the pressure on that level's assignment alone. With every level's β at
    // the global value the weighted term is the unweighted one exactly, which
    // `per_level_commitment_is_the_global_term_by_default` checks.
    let betas: Vec<f64> = (0..config.schedule.levels())
        .map(|level| config.commitment_beta_of(level))
        .collect();
    let [b, l] = tokens.dims();
    let z = tokenizer.latents(tokens.clone())?;
    let q = tokenizer.quantize(z.clone(), Some(cutoffs), true)?;
    let reconstruction = straight_through(z.clone(), q.selected.clone());
    let weights = objective
        .0
        .filter(|padding| padding.balanced || padding.weight < 1.0)
        .map(|padding| padding.weights(tokens.clone()));
    let (recon, nll, correct) = match objective.1 {
        Some(chunk) => {
            let hidden = tokenizer.decode_hidden(reconstruction)?;
            let projected = crate::ncm::projection::cross_entropy(
                hidden,
                tokenizer.token_projection(),
                tokens.clone(),
                weights.as_ref(),
                chunk,
            )?;
            (projected.loss, projected.nll, projected.correct)
        }
        None => {
            let logits = tokenizer.decode(reconstruction)?;
            let nll = log_softmax(logits.clone(), 2)
                .gather(2, tokens.clone().reshape([b, l, 1]))
                .neg();
            let recon = position_loss(nll.clone(), weights.as_ref());
            let correct = logits
                .argmax(2)
                .reshape([b, l])
                .equal(tokens.clone())
                .int()
                .sum();
            (recon, nll.detach().reshape([b, l]), correct)
        }
    };
    // Field-DRO references and tokenizer evaluation use unweighted CE.
    let row_ce: Vec<f64> = if per_row {
        nll.mean_dim(1).into_data().iter::<f64>().collect()
    } else {
        Vec::new()
    };
    let commitment = position_loss(
        (z.clone() - q.selected.clone().detach()).powf_scalar(2.0),
        weights.as_ref(),
    );
    let codebook = position_loss(
        (z.clone().detach() - q.selected.clone()).powf_scalar(2.0),
        weights.as_ref(),
    );
    // Weight each level's slice of the commitment by its own β. The slices
    // partition the commitment, so Σ_k β_k · share_k · commitment is the
    // commitment itself when every β_k is the global value.
    let weighted_commitment = {
        let shares: &[f64] = &q.commitment_shares;
        anyhow::ensure!(
            shares.len() == betas.len(),
            "{} commitment shares for {} levels",
            shares.len(),
            betas.len()
        );
        let factor: f64 = shares
            .iter()
            .zip(&betas)
            .map(|(share, beta)| share * beta)
            .sum();
        commitment.clone().mul_scalar(factor)
    };
    let mut total = recon.clone() + weighted_commitment.clone() + codebook.clone();
    let mut intent_value = 0.0;
    if let Some((config, reader)) = intent.filter(|(config, _)| config.is_active()) {
        let head = trainee
            .intent
            .as_ref()
            .context("the intent term is on but the trainee has no intent head")?;
        let term = intent_term(tokenizer, head, z, &q.codes, tokens.clone(), config, reader)?;
        intent_value = scalar(term.clone());
        total = total + term.mul_scalar(config.weight);
    }
    let correct = correct.into_data().iter::<i64>().next().unwrap_or(0);
    let losses = LossParts {
        total: scalar(total.clone()),
        recon_ce: scalar(recon),
        commitment: scalar(commitment),
        commitment_weighted: scalar(weighted_commitment.clone()),
        codebook: scalar(codebook),
        intent: intent_value,
        accuracy: correct as f64 / (b * l) as f64,
    };
    let grads = GradientsParams::from_grads(total.mul_scalar(loss_scale).backward(), trainee);
    Ok(MicroOutcome {
        grads,
        losses,
        stats: q.stats,
        pooled: q.pooled,
        shares: q.commitment_shares,
        row_ce,
    })
}

/// Everything a tokenizer training run is configured by.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TokenizerTrainConfig {
    pub tokenizer: NcmTokenizerConfig,
    pub corpus: PathBuf,
    /// Held-out sets, one report each; empty holds out the corpus tail.
    #[serde(default)]
    pub val_corpora: Vec<PathBuf>,
    /// Train on whole pre-shuffled response records in corpus order.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub ordered_records: bool,
    /// Tail fraction held out when `val_corpora` is empty.
    pub val_fraction: f64,
    pub steps: usize,
    /// End this invocation after saving the given step of the full schedule.
    #[serde(skip)]
    pub stop_at: Option<usize>,
    pub batch_size: usize,
    /// Micro-batches per optimizer step.
    pub accumulate: usize,
    /// Peak learning rate.
    pub lr: f64,
    pub weight_decay: f64,
    /// Global gradient-norm clip.
    pub clip_norm: f64,
    pub seed: u64,
    pub log_every: usize,
    /// Optimizer steps between evaluations (0: only at start and end).
    pub eval_every: usize,
    /// Validation windows per set, at most.
    pub val_windows: usize,
    /// Optimizer steps between checkpoints (0: only at the end).
    pub checkpoint_every: usize,
    pub out_dir: Option<PathBuf>,
    pub resume: Option<PathBuf>,
    #[serde(default)]
    pub intent: Option<IntentConfig>,
    /// Field-DRO window sampling; `None` (the default) keeps uniform
    /// sampling from `corpus`. Left out of the serialised config when off,
    /// so a plain run records exactly the configuration it did before the
    /// option existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field_dro: Option<FieldDroConfig>,
    /// Sample complete records of one codec window each.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub aligned_records: bool,
    /// Optional PAD weighting for reconstruction and latent losses.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub padding_loss: Option<PaddingLoss>,
    /// Maximum vocabulary projection rows held during codec loss computation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loss_chunk_rows: Option<usize>,
    /// The quality profile the run's CLI defaults came from
    /// ([`crate::defaults`]); omitted when legacy, so a legacy record equals
    /// a pre-profile one and an old record reads as legacy.
    #[serde(
        default,
        skip_serializing_if = "crate::defaults::QualityProfile::is_legacy"
    )]
    pub quality_profile: crate::defaults::QualityProfile,
    /// Trained on corpora without admission records although the profile
    /// requires them (`--unadmitted-corpus`, AntiCheat AC-04).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub unadmitted_corpus: bool,
}

impl TokenizerTrainConfig {
    /// Defaults for a tokenizer config: peak LR 3e-4 for the paper shapes
    /// (the paper's generator LR; its tokenizer LR is not in the extracted
    /// tables), 1e-3 for anything smaller than 256 wide.
    pub fn new(tokenizer: NcmTokenizerConfig, corpus: PathBuf) -> Self {
        let lr = if tokenizer.latent_dim >= 256 {
            3e-4
        } else {
            1e-3
        };
        Self {
            tokenizer,
            corpus,
            val_corpora: Vec::new(),
            ordered_records: false,
            val_fraction: 0.05,
            steps: 300,
            stop_at: None,
            batch_size: 16,
            accumulate: 1,
            lr,
            weight_decay: 0.0,
            clip_norm: 1.0,
            seed: 42,
            log_every: 10,
            eval_every: 0,
            val_windows: 64,
            checkpoint_every: 0,
            out_dir: None,
            resume: None,
            intent: None,
            field_dro: None,
            aligned_records: false,
            padding_loss: None,
            loss_chunk_rows: None,
            quality_profile: crate::defaults::QualityProfile::Legacy,
            unadmitted_corpus: false,
        }
    }

    pub fn validate(&self) -> Result<()> {
        self.tokenizer.validate()?;
        ensure!(
            self.tokenizer.lexical.is_none(),
            "train the residual codec before lexical conversion"
        );
        ensure!(
            self.loss_chunk_rows != Some(0),
            "loss_chunk_rows must be positive"
        );
        ensure!(self.steps >= 1, "steps must be at least 1");
        super::super::check_stop_step(self.steps, self.stop_at, self.out_dir.is_some())?;
        ensure!(self.batch_size >= 1, "batch_size must be at least 1");
        ensure!(self.accumulate >= 1, "accumulate must be at least 1");
        ensure!(
            self.lr > 0.0 && self.lr.is_finite(),
            "lr must be positive and finite, got {}",
            self.lr
        );
        ensure!(
            self.weight_decay >= 0.0 && self.weight_decay.is_finite(),
            "weight_decay must be non-negative"
        );
        ensure!(
            self.clip_norm > 0.0 && self.clip_norm.is_finite(),
            "clip_norm must be positive"
        );
        ensure!(
            self.val_fraction > 0.0 && self.val_fraction < 1.0,
            "val_fraction must be in (0, 1), got {}",
            self.val_fraction
        );
        ensure!(self.val_windows >= 1, "val_windows must be at least 1");
        if let Some(padding) = self.padding_loss {
            ensure!(
                usize::from(padding.pad_id) < self.tokenizer.vocab,
                "recon_pad_id {} is outside the vocabulary of size {}",
                padding.pad_id,
                self.tokenizer.vocab
            );
            ensure!(
                (0.0..=1.0).contains(&padding.weight),
                "recon_pad_weight must be in [0, 1], got {}",
                padding.weight
            );
        }
        ensure!(
            !self.ordered_records || !self.val_corpora.is_empty(),
            "ordered codec records require a separate validation corpus"
        );
        ensure!(
            !self.ordered_records || self.field_dro.is_none(),
            "ordered codec records visit the corpus in order; field-DRO sampling cannot be combined with it"
        );
        if let Some(intent) = &self.intent {
            ensure!(
                intent.weight >= 0.0 && intent.weight.is_finite(),
                "the intent weight must be non-negative and finite, got {}",
                intent.weight
            );
            ensure!(
                (1..=self.tokenizer.schedule.levels()).contains(&intent.levels),
                "intent levels must be in 1..={}, got {}",
                self.tokenizer.schedule.levels(),
                intent.levels
            );
        }
        if let Some(field_dro) = &self.field_dro {
            field_dro.validate(self.tokenizer.schedule.levels())?;
            ensure!(
                !self.aligned_records,
                "aligned records require uniform tokenizer sampling"
            );
        }
        Ok(())
    }

    /// Peak `lr`, linear warmup over 5% of the run, cosine to 10% of peak
    /// (the paper's 3e-4 → 3e-5 ratio).
    pub fn lr_schedule(&self) -> LrSchedule {
        LrSchedule::WarmupCosine {
            peak: self.lr,
            min_lr: self.lr * 0.1,
            warmup_steps: (self.steps / 20).max(1),
            total_steps: self.steps,
        }
    }

    /// The config as recorded in the training state: the keys that may
    /// change across a resume without changing the run are left out.
    fn state_json(&self) -> Result<serde_json::Value> {
        let mut value = serde_json::to_value(self).context("serialize tokenizer train config")?;
        if let Some(map) = value.as_object_mut() {
            for key in ["log_every", "eval_every", "val_windows"] {
                map.remove(key);
            }
        }
        Ok(value)
    }
}

/// One held-out set: a name and its fixed windows.
#[derive(Debug, Clone)]
pub struct ValSet {
    pub name: String,
    pub windows: Vec<Vec<u16>>,
    /// Why the set has no windows, if it has none.
    pub note: Option<String>,
}

/// `coding.val.corpus.bin` → `coding`.
pub fn set_name(path: &Path) -> String {
    let file = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("corpus")
        .to_string();
    let stem = file
        .strip_suffix(".corpus.bin")
        .or_else(|| file.strip_suffix(".bin"))
        .unwrap_or(&file);
    stem.strip_suffix(".val").unwrap_or(stem).to_string()
}

fn read_tokens(path: &Path, vocab: usize) -> Result<Vec<u16>> {
    let mut corpus = TokenCorpus::in_memory(path)?;
    let len = corpus.len();
    let tokens = corpus.window(0, len)?;
    check_token_ids(&tokens, path, vocab, 0)?;
    Ok(tokens)
}

fn check_token_ids(tokens: &[u16], path: &Path, vocab: usize, start: usize) -> Result<()> {
    if let Some((index, &token)) = tokens
        .iter()
        .enumerate()
        .find(|(_, token)| usize::from(**token) >= vocab)
    {
        bail!(
            "{}: token id {token} at position {} is outside the configured vocabulary 0..{vocab}",
            path.display(),
            start + index
        );
    }
    Ok(())
}

/// Non-overlapping windows of `len` from the start of `tokens`, at most `max`.
pub fn tile_windows(tokens: &[u16], len: usize, max: usize) -> Vec<Vec<u16>> {
    tokens
        .chunks_exact(len.max(1))
        .take(max)
        .map(<[u16]>::to_vec)
        .collect()
}

/// Where the held-out tail starts: `len − ⌈fraction·len⌉`, moved forward to
/// the next BOS so no document straddles the split (unchanged when no BOS
/// follows).
pub fn tail_cut(tokens: &[u16], fraction: f64) -> usize {
    let len = tokens.len();
    let held = ((len as f64) * fraction).ceil() as usize;
    let nominal = len.saturating_sub(held);
    let bos = crate::tokenizer::Special::Bos.id();
    tokens
        .iter()
        .skip(nominal)
        .position(|&t| t == bos)
        .map_or(nominal, |offset| nominal + offset)
}

/// The training stream and the validation sets a config describes.
pub fn load_data(config: &TokenizerTrainConfig) -> Result<(Vec<u16>, Vec<ValSet>)> {
    let l = config.tokenizer.seq_len();
    let tokens = read_tokens(&config.corpus, config.tokenizer.vocab)?;
    if config.aligned_records {
        ensure!(
            tokens.len() % l == 0,
            "{} is not a multiple of the {l}-token record width",
            config.corpus.display()
        );
    }
    ensure!(
        !config.ordered_records || tokens.len().is_multiple_of(l),
        "ordered codec training data must contain whole records of {l} tokens"
    );
    let make_set = |name: String, stream: &[u16]| -> ValSet {
        let windows = tile_windows(stream, l, config.val_windows);
        let note = windows.is_empty().then(|| {
            format!(
                "{} tokens is shorter than one {l}-token window; not evaluated",
                stream.len()
            )
        });
        ValSet {
            name,
            windows,
            note,
        }
    };
    let (train, sets) = if config.val_corpora.is_empty() {
        let cut = if config.aligned_records {
            let held = ((tokens.len() / l) as f64 * config.val_fraction).ceil() as usize;
            tokens.len().saturating_sub(held * l)
        } else {
            tail_cut(&tokens, config.val_fraction)
        };
        let train = tokens.get(..cut).unwrap_or(&[]).to_vec();
        let held = tokens.get(cut..).unwrap_or(&[]);
        let set = make_set(
            format!("{} (held-out tail)", set_name(&config.corpus)),
            held,
        );
        (train, vec![set])
    } else {
        let mut sets = Vec::with_capacity(config.val_corpora.len());
        for path in &config.val_corpora {
            let validation = read_tokens(path, config.tokenizer.vocab)?;
            if config.aligned_records {
                ensure!(
                    validation.len() % l == 0,
                    "{} is not a multiple of the {l}-token record width",
                    path.display()
                );
            }
            ensure!(
                !config.ordered_records || validation.len().is_multiple_of(l),
                "ordered codec validation data must contain whole records of {l} tokens"
            );
            sets.push(make_set(set_name(path), &validation));
        }
        (tokens, sets)
    };
    ensure!(
        train.len() >= l,
        "the training region of {} has {} tokens, fewer than one {l}-token window",
        config.corpus.display(),
        train.len()
    );
    ensure!(
        sets.iter().any(|s| !s.windows.is_empty()),
        "no validation set has a full {l}-token window"
    );
    Ok((train, sets))
}

fn tokens_tensor<B: Backend>(
    windows: &[Vec<u16>],
    len: usize,
    device: &B::Device,
) -> Tensor<B, 2, Int> {
    let flat: Vec<i64> = windows
        .iter()
        .flat_map(|w| w.iter().map(|&t| i64::from(t)))
        .collect();
    Tensor::<B, 1, Int>::from_ints(flat.as_slice(), device).reshape([windows.len(), len])
}

fn draw_windows<R: Rng>(
    stream: &[u16],
    len: usize,
    count: usize,
    stride: usize,
    rng: &mut R,
) -> Vec<Vec<u16>> {
    let last = stream.len().saturating_sub(len) / stride;
    (0..count)
        .map(|_| {
            let start = rng.random_range(0..=last) * stride;
            stream.get(start..start + len).unwrap_or(&[]).to_vec()
        })
        .collect()
}

enum TrainingTokens {
    Resident(Vec<u16>),
    Aligned(Box<TokenCorpus>),
}

impl TrainingTokens {
    fn len(&self) -> usize {
        match self {
            Self::Resident(tokens) => tokens.len(),
            Self::Aligned(corpus) => corpus.len(),
        }
    }

    /// The `len` tokens starting at `start`.
    fn window(&mut self, start: usize, len: usize) -> Result<Vec<u16>> {
        match self {
            Self::Resident(tokens) => {
                let total = tokens.len();
                tokens
                    .get(start..start.saturating_add(len))
                    .map(<[u16]>::to_vec)
                    .with_context(|| {
                        format!("window {start}+{len} is past the {total} training tokens")
                    })
            }
            Self::Aligned(corpus) => corpus.window(start, len),
        }
    }

    /// The first `count` whole `len`-token records, in corpus order.
    fn tile(&mut self, len: usize, count: usize) -> Result<Vec<Vec<u16>>> {
        match self {
            Self::Resident(tokens) => Ok(tile_windows(tokens, len, count)),
            Self::Aligned(corpus) => {
                let count = count.min(corpus.len() / len);
                Ok(tile_windows(&corpus.window(0, count * len)?, len, count))
            }
        }
    }

    fn draw<R: Rng>(
        &mut self,
        len: usize,
        count: usize,
        stride: usize,
        rng: &mut R,
    ) -> Result<Vec<Vec<u16>>> {
        match self {
            Self::Resident(tokens) => Ok(draw_windows(tokens, len, count, stride, rng)),
            Self::Aligned(corpus) => {
                let last = (corpus.len() - len) / stride;
                (0..count)
                    .map(|_| corpus.window(rng.random_range(0..=last) * stride, len))
                    .collect()
            }
        }
    }
}

fn open_aligned_corpus(path: &Path, len: usize, vocab: usize) -> Result<TokenCorpus> {
    let mut corpus = TokenCorpus::streaming(path)?;
    ensure!(
        corpus.len() % len == 0,
        "{} is not a multiple of the {len}-token record width",
        path.display()
    );
    const BLOCK_TOKENS: usize = 64 * 1024;
    for start in (0..corpus.len()).step_by(BLOCK_TOKENS) {
        let tokens = corpus.window(start, BLOCK_TOKENS.min(corpus.len() - start))?;
        check_token_ids(&tokens, path, vocab, start)?;
    }
    Ok(corpus)
}

fn training_data(config: &TokenizerTrainConfig) -> Result<(TrainingTokens, Vec<ValSet>)> {
    if !config.aligned_records || config.val_corpora.is_empty() {
        let (tokens, sets) = load_data(config)?;
        return Ok((TrainingTokens::Resident(tokens), sets));
    }

    let len = config.tokenizer.seq_len();
    let vocab = config.tokenizer.vocab;
    let train = open_aligned_corpus(&config.corpus, len, vocab)?;
    ensure!(
        train.len() >= len,
        "{} has fewer than {len} training tokens",
        config.corpus.display()
    );
    let mut sets = Vec::with_capacity(config.val_corpora.len());
    for path in &config.val_corpora {
        let mut validation = open_aligned_corpus(path, len, vocab)?;
        let count = (validation.len() / len).min(config.val_windows);
        let windows = tile_windows(&validation.window(0, count * len)?, len, count);
        sets.push(ValSet {
            name: set_name(path),
            windows,
            note: (count == 0).then(|| {
                format!(
                    "{} tokens is shorter than one {len}-token window; not evaluated",
                    validation.len()
                )
            }),
        });
    }
    ensure!(
        sets.iter().any(|set| !set.windows.is_empty()),
        "no validation set has a full {len}-token window"
    );
    Ok((TrainingTokens::Aligned(Box::new(train)), sets))
}

fn draw_cutoffs<R: Rng>(batch: usize, levels: usize, p: f64, rng: &mut R) -> Vec<usize> {
    (0..batch)
        .map(|_| {
            if rng.random::<f64>() < p {
                rng.random_range(1..=levels)
            } else {
                levels
            }
        })
        .collect()
}

// --------------------------------------------------------------- field-DRO --

/// One field's own training stream.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FieldCorpus {
    pub name: String,
    pub path: PathBuf,
}

impl FieldCorpus {
    /// `NAME=PATH`.
    pub fn parse(spec: &str) -> Result<Self> {
        let (name, path) = spec
            .split_once('=')
            .with_context(|| format!("a field corpus is NAME=PATH, got '{spec}'"))?;
        ensure!(
            !name.is_empty() && !path.is_empty(),
            "a field corpus is NAME=PATH with both parts non-empty, got '{spec}'"
        );
        Ok(Self {
            name: name.to_string(),
            path: PathBuf::from(path),
        })
    }
}

/// Field-DRO window sampling (see the module docs).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FieldDroConfig {
    pub fields: Vec<FieldCorpus>,
    /// `η` of the exponentiated-gradient step.
    pub eta: f64,
    /// `s`: `e_f ← (1 − s)·e_f + s·max(x_f, 0)`.
    pub smoothing: f64,
    /// `ρ`: `π = (1 − ρ)·λ + ρ·size_share`.
    pub floor: f64,
    /// `ref[f][k − 1]`: the reference reconstruction CE of field `f` at
    /// cutoff `k`. `None` draws fields by size share and reweights nothing.
    pub reference: Option<Vec<Vec<f64>>>,
    /// Where the reference came from, for the record.
    #[serde(default)]
    pub reference_source: Option<String>,
    /// Restart dead codes from the rows of the field with the largest
    /// positive excess instead of from every row of the batch.
    pub targeted_restarts: bool,
}

impl FieldDroConfig {
    /// The pre-registered settings (η = 1, s = 0.1, ρ = 0.1, targeted
    /// restarts) over `fields`, with no reference yet.
    pub fn new(fields: Vec<FieldCorpus>) -> Self {
        Self {
            fields,
            eta: 1.0,
            smoothing: 0.1,
            floor: 0.1,
            reference: None,
            reference_source: None,
            targeted_restarts: true,
        }
    }

    /// Check every field against a tokenizer of `levels` levels.
    pub fn validate(&self, levels: usize) -> Result<()> {
        ensure!(
            !self.fields.is_empty(),
            "field-DRO needs at least one field"
        );
        for (i, field) in self.fields.iter().enumerate() {
            ensure!(!field.name.is_empty(), "field {i} has an empty name");
            ensure!(
                self.fields
                    .iter()
                    .skip(i + 1)
                    .all(|other| other.name != field.name),
                "field '{}' is given twice",
                field.name
            );
        }
        ensure!(
            self.eta >= 0.0 && self.eta.is_finite(),
            "the field-DRO eta must be non-negative and finite, got {}",
            self.eta
        );
        ensure!(
            self.smoothing > 0.0 && self.smoothing <= 1.0,
            "the field-DRO excess smoothing must be in (0, 1], got {}",
            self.smoothing
        );
        ensure!(
            (0.0..=1.0).contains(&self.floor),
            "the field-DRO floor must be in [0, 1], got {}",
            self.floor
        );
        if let Some(reference) = &self.reference {
            ensure!(
                reference.len() == self.fields.len(),
                "the field-DRO reference has {} fields, the config {}",
                reference.len(),
                self.fields.len()
            );
            for (field, row) in self.fields.iter().zip(reference) {
                ensure!(
                    row.len() == levels && row.iter().all(|v| v.is_finite()),
                    "the reference of field '{}' must hold {levels} finite values, got {row:?}",
                    field.name
                );
            }
        }
        Ok(())
    }
}

/// One training row's field, nested-dropout cutoff (1-based) and
/// reconstruction CE.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RowLoss {
    pub field: usize,
    pub cutoff: usize,
    pub ce: f64,
}

/// The Group-DRO state over the fields.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FieldDroState {
    /// `log λ_f`, normalised so that `Σ exp = 1`.
    pub log_weights: Vec<f64>,
    /// `e_f`, the smoothed clipped excess.
    pub excess: Vec<f64>,
    /// Windows drawn per field so far.
    pub draws: Vec<u64>,
}

impl FieldDroState {
    /// Uniform weights, zero excess, nothing drawn.
    pub fn uniform(fields: usize) -> Self {
        let log_uniform = -(fields.max(1) as f64).ln();
        Self {
            log_weights: vec![log_uniform; fields],
            excess: vec![0.0; fields],
            draws: vec![0; fields],
        }
    }

    /// `λ`.
    pub fn weights(&self) -> Vec<f64> {
        self.log_weights.iter().map(|w| w.exp()).collect()
    }
}

/// An update of [`FieldDroState`] from one step's rows, shaped like
/// [`field_dro_step`] so a check can be handed a wrong one.
pub(crate) type FieldDroStep =
    fn(&mut FieldDroState, &[Vec<f64>], f64, f64, &[RowLoss]) -> Result<()>;

/// Per-field mean of `ce − ref_f[cutoff]` over `rows`; `None` for a field
/// with no row.
fn field_excess(
    fields: usize,
    reference: &[Vec<f64>],
    rows: &[RowLoss],
) -> Result<Vec<Option<f64>>> {
    let mut sum = vec![0.0f64; fields];
    let mut count = vec![0usize; fields];
    for row in rows {
        let reference = reference
            .get(row.field)
            .and_then(|r| r.get(row.cutoff.wrapping_sub(1)))
            .with_context(|| {
                format!(
                    "no reference for field {} at cutoff {} ({fields} fields)",
                    row.field, row.cutoff
                )
            })?;
        ensure!(
            row.ce.is_finite(),
            "row of field {} has CE {}",
            row.field,
            row.ce
        );
        if let (Some(s), Some(c)) = (sum.get_mut(row.field), count.get_mut(row.field)) {
            *s += row.ce - reference;
            *c += 1;
        }
    }
    Ok(sum
        .iter()
        .zip(&count)
        .map(|(&s, &c)| (c > 0).then_some(s / c as f64))
        .collect())
}

/// Renormalise log weights so that `Σ exp = 1` (log-sum-exp).
fn normalise_log_weights(log_weights: &mut [f64]) -> Result<()> {
    let max = log_weights
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    ensure!(
        max.is_finite(),
        "the field log weights are not finite: {log_weights:?}"
    );
    let lse = max
        + log_weights
            .iter()
            .map(|w| (w - max).exp())
            .sum::<f64>()
            .ln();
    for w in log_weights.iter_mut() {
        *w -= lse;
    }
    Ok(())
}

/// One exponentiated-gradient step of the field weights. For every field
/// with rows, `x_f` is the mean over its rows of `ce − ref_f[cutoff]` and
/// `e_f ← (1 − s)·e_f + s·max(x_f, 0)`; a field without rows keeps its `e_f`.
/// Then `log λ_f += η·e_f` for every field and `λ` is renormalised in log
/// space, which is `λ_f ← λ_f·exp(η·e_f) / Σ_g λ_g·exp(η·e_g)` without
/// overflow.
pub fn field_dro_step(
    state: &mut FieldDroState,
    reference: &[Vec<f64>],
    eta: f64,
    smoothing: f64,
    rows: &[RowLoss],
) -> Result<()> {
    let fields = state.log_weights.len();
    ensure!(
        state.excess.len() == fields && reference.len() == fields,
        "field-DRO state of {fields} fields with {} excesses and {} references",
        state.excess.len(),
        reference.len()
    );
    for (e, x) in state
        .excess
        .iter_mut()
        .zip(field_excess(fields, reference, rows)?)
    {
        if let Some(x) = x {
            *e = (1.0 - smoothing) * *e + smoothing * x.max(0.0);
        }
    }
    for (w, e) in state.log_weights.iter_mut().zip(&state.excess) {
        *w += eta * e;
    }
    normalise_log_weights(&mut state.log_weights)
}

/// A plain additive step `λ ← (λ + η·e) / Σ` in probability space: the
/// wrong update, kept so the closed-form certificate can show it fails.
fn additive_field_step(
    state: &mut FieldDroState,
    reference: &[Vec<f64>],
    eta: f64,
    smoothing: f64,
    rows: &[RowLoss],
) -> Result<()> {
    let fields = state.log_weights.len();
    for (e, x) in state
        .excess
        .iter_mut()
        .zip(field_excess(fields, reference, rows)?)
    {
        if let Some(x) = x {
            *e = (1.0 - smoothing) * *e + smoothing * x.max(0.0);
        }
    }
    let raw: Vec<f64> = state
        .weights()
        .iter()
        .zip(&state.excess)
        .map(|(w, e)| w + eta * e)
        .collect();
    let total: f64 = raw.iter().sum();
    ensure!(total > 0.0, "the additive weights sum to {total}");
    state.log_weights = raw.iter().map(|w| (w / total).ln()).collect();
    Ok(())
}

/// `π = (1 − ρ)·λ + ρ·share`.
pub fn field_mixture(weights: &[f64], share: &[f64], floor: f64) -> Vec<f64> {
    weights
        .iter()
        .zip(share)
        .map(|(w, s)| (1.0 - floor) * w + floor * s)
        .collect()
}

/// The field whose cumulative mass first exceeds `u ∈ [0, 1)`; the last
/// field with positive mass when rounding leaves `u` past the total.
fn pick_field(mixture: &[f64], u: f64) -> usize {
    let mut cumulative = 0.0;
    let mut last = 0;
    for (f, &p) in mixture.iter().enumerate() {
        if p > 0.0 {
            last = f;
        }
        cumulative += p;
        if u < cumulative {
            return f;
        }
    }
    last
}

/// The field-DRO sampler of one run: the streams, their size shares and the
/// state.
struct FieldMix<'a> {
    config: &'a FieldDroConfig,
    streams: Vec<Vec<u16>>,
    share: Vec<f64>,
    state: FieldDroState,
}

impl<'a> FieldMix<'a> {
    fn new(config: &'a FieldDroConfig, len: usize, vocab: usize) -> Result<Self> {
        let mut streams = Vec::with_capacity(config.fields.len());
        for field in &config.fields {
            let tokens = read_tokens(&field.path, vocab)
                .with_context(|| format!("read the corpus of field '{}'", field.name))?;
            ensure!(
                tokens.len() >= len,
                "field '{}' ({}) has {} tokens, fewer than one {len}-token window",
                field.name,
                field.path.display(),
                tokens.len()
            );
            streams.push(tokens);
        }
        let total: f64 = streams.iter().map(|s| s.len() as f64).sum();
        let share = streams.iter().map(|s| s.len() as f64 / total).collect();
        Ok(Self {
            config,
            streams,
            share,
            state: FieldDroState::uniform(config.fields.len()),
        })
    }

    /// `π`; the size share when there is no reference.
    fn mixture(&self) -> Vec<f64> {
        match &self.config.reference {
            Some(_) => field_mixture(&self.state.weights(), &self.share, self.config.floor),
            None => self.share.clone(),
        }
    }

    /// `count` windows of `len`, each from a field drawn from `π`, and the
    /// field of each.
    fn draw<R: Rng>(
        &mut self,
        len: usize,
        count: usize,
        rng: &mut R,
    ) -> Result<(Vec<Vec<u16>>, Vec<usize>)> {
        let mixture = self.mixture();
        let mut windows = Vec::with_capacity(count);
        let mut fields = Vec::with_capacity(count);
        for _ in 0..count {
            let field = pick_field(&mixture, rng.random::<f64>());
            let stream = self
                .streams
                .get(field)
                .with_context(|| format!("no stream for field {field}"))?;
            let start = rng.random_range(0..=stream.len().saturating_sub(len));
            let window = stream
                .get(start..start + len)
                .with_context(|| format!("window {start}+{len} is past field {field}"))?;
            windows.push(window.to_vec());
            fields.push(field);
            if let Some(n) = self.state.draws.get_mut(field) {
                *n += 1;
            }
        }
        Ok((windows, fields))
    }

    /// One step of the weights from the step's rows; nothing without a
    /// reference.
    fn update(&mut self, rows: &[RowLoss]) -> Result<()> {
        match &self.config.reference {
            Some(reference) => field_dro_step(
                &mut self.state,
                reference,
                self.config.eta,
                self.config.smoothing,
                rows,
            ),
            None => Ok(()),
        }
    }

    /// The batch samples dead codes restart from: those of the field with
    /// the largest positive excess. `None` (every sample) when restarts are
    /// untargeted, no excess is positive, or that field has no sample.
    fn restart_samples(&self, fields: &[usize]) -> Option<Vec<usize>> {
        if !self.config.targeted_restarts || self.config.reference.is_none() {
            return None;
        }
        let (source, &excess) = self.state.excess.iter().enumerate().fold(
            None,
            |best: Option<(usize, &f64)>, (f, e)| match best {
                Some((_, b)) if *b >= *e => best,
                _ => Some((f, e)),
            },
        )?;
        if excess <= 0.0 {
            return None;
        }
        let samples: Vec<usize> = fields
            .iter()
            .enumerate()
            .filter(|&(_, &f)| f == source)
            .map(|(b, _)| b)
            .collect();
        (!samples.is_empty()).then_some(samples)
    }

    fn summary(&self) -> FieldDroSummary {
        FieldDroSummary {
            fields: self.config.fields.iter().map(|f| f.name.clone()).collect(),
            share: self.share.clone(),
            weights: self.state.weights(),
            mixture: self.mixture(),
            excess: self.state.excess.clone(),
            draws: self.state.draws.clone(),
            reference_source: self.config.reference_source.clone(),
        }
    }
}

/// What a field-DRO run ended with.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FieldDroSummary {
    pub fields: Vec<String>,
    pub share: Vec<f64>,
    /// Final `λ`.
    pub weights: Vec<f64>,
    /// Final `π`.
    pub mixture: Vec<f64>,
    /// Final `e`.
    pub excess: Vec<f64>,
    pub draws: Vec<u64>,
    pub reference_source: Option<String>,
}

/// The DRO reference from a tokenizer checkpoint: its final evaluation's
/// reconstruction CE per cutoff, for the validation set named like each
/// field (`cyber.val.corpus.bin` is the set `cyber`).
pub fn field_reference_from_checkpoint(
    checkpoint_path: &Path,
    fields: &[String],
    levels: usize,
) -> Result<Vec<Vec<f64>>> {
    let state = TrainState::for_model(checkpoint_path)?.with_context(|| {
        format!(
            "{} has no training state to read a reference evaluation from",
            checkpoint_path.display()
        )
    })?;
    ensure!(
        state.kind == STATE_KIND,
        "{} was written by the '{}' trainer, not '{STATE_KIND}'",
        checkpoint_path.display(),
        state.kind
    );
    let extras: TokenizerExtras = serde_json::from_value(state.extras.clone())
        .context("parse the reference run's training extras")?;
    let last = extras
        .evals
        .last()
        .context("the reference run recorded no evaluation")?;
    ensure!(
        last.step == state.step,
        "the reference run's last evaluation is at step {}, its checkpoint at step {}",
        last.step,
        state.step
    );
    fields
        .iter()
        .map(|name| {
            let set = last
                .sets
                .iter()
                .find(|s| &s.name == name)
                .with_context(|| {
                    format!(
                        "the reference evaluation has no set named '{name}' (it has {:?})",
                        last.sets.iter().map(|s| &s.name).collect::<Vec<_>>()
                    )
                })?;
            ensure!(
                set.levels.len() == levels,
                "the reference set '{name}' has {} levels, this tokenizer {levels}",
                set.levels.len()
            );
            Ok(set.levels.iter().map(|l| l.recon_ce).collect())
        })
        .collect()
}

/// Reconstruction quality at one cutoff level.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LevelEval {
    /// 1-based cutoff `k`: the decoder read `ẑ^(k)`.
    pub level: usize,
    pub length: usize,
    pub recon_ce: f64,
    pub token_accuracy: f64,
}

/// One validation set at every cutoff.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ValSetEval {
    pub name: String,
    pub windows: usize,
    pub levels: Vec<LevelEval>,
    pub note: Option<String>,
}

/// Codebook use of one level over every validation window.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LevelUsage {
    pub level: usize,
    pub length: usize,
    pub assignments: u64,
    pub used: usize,
    pub codebook_size: usize,
    /// `exp(H)` of the empirical code distribution.
    pub perplexity: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalReport {
    pub step: usize,
    pub sets: Vec<ValSetEval>,
    pub usage: Vec<LevelUsage>,
}

/// Reconstruction cross-entropy and token accuracy at every cutoff, per set,
/// and codebook usage per level over all sets.
pub fn evaluate<B: Backend>(
    model: &NcmTokenizer<B>,
    sets: &[ValSet],
    batch_size: usize,
    step: usize,
    device: &B::Device,
) -> Result<EvalReport> {
    let config = model.config();
    let l = config.seq_len();
    let levels = config.schedule.levels();
    let c = config.codebook_size;
    let mut histograms = vec![vec![0u64; c]; levels];
    let mut out = Vec::with_capacity(sets.len());
    for set in sets {
        let mut ce = vec![0.0f64; levels];
        let mut correct = vec![0u64; levels];
        let mut seen = 0usize;
        for chunk in set.windows.chunks(batch_size.max(1)) {
            let b = chunk.len();
            let tokens = tokens_tensor::<B>(chunk, l, device);
            let q = model.quantize(model.latents(tokens.clone())?, None, false)?;
            let mut zhat = Tensor::<B, 3>::zeros([b, l, config.latent_dim], device);
            for (k, codes) in q.codes.iter().enumerate() {
                for code in codes.clone().into_data().iter::<i64>() {
                    let slot = usize::try_from(code)
                        .ok()
                        .and_then(|j| histograms.get_mut(k).and_then(|h| h.get_mut(j)))
                        .with_context(|| format!("level {k} produced code {code}"))?;
                    *slot += 1;
                }
                zhat = zhat + model.level_contribution(k, codes.clone())?;
                let logits = model.decode(zhat.clone())?;
                let loss = scalar(NcmTokenizer::cross_entropy(logits.clone(), tokens.clone()));
                let hits = logits
                    .argmax(2)
                    .reshape([b, l])
                    .equal(tokens.clone())
                    .int()
                    .sum()
                    .into_data()
                    .iter::<i64>()
                    .next()
                    .unwrap_or(0);
                if let (Some(sum), Some(hit)) = (ce.get_mut(k), correct.get_mut(k)) {
                    *sum += loss * b as f64;
                    *hit += u64::try_from(hits).unwrap_or(0);
                }
            }
            seen += b;
        }
        let level_evals = (0..levels)
            .map(|k| LevelEval {
                level: k + 1,
                length: config.schedule.len_of(k).unwrap_or(0),
                recon_ce: ce.get(k).copied().unwrap_or(f64::NAN) / seen.max(1) as f64,
                token_accuracy: correct.get(k).copied().unwrap_or(0) as f64
                    / (seen.max(1) * l) as f64,
            })
            .collect();
        out.push(ValSetEval {
            name: set.name.clone(),
            windows: seen,
            levels: if seen == 0 { Vec::new() } else { level_evals },
            note: set.note.clone(),
        });
    }
    let usage = histograms
        .iter()
        .enumerate()
        .map(|(k, h)| {
            let (used, perplexity) = code_usage(h);
            LevelUsage {
                level: k + 1,
                length: config.schedule.len_of(k).unwrap_or(0),
                assignments: h.iter().sum(),
                used,
                codebook_size: c,
                perplexity,
            }
        })
        .collect();
    Ok(EvalReport {
        step,
        sets: out,
        usage,
    })
}

fn is_zero(n: &usize) -> bool {
    *n == 0
}

/// One logged optimizer step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepLog {
    pub step: usize,
    pub lr: f64,
    pub grad_norm: f64,
    /// Optimizer attempts the step rejected before one was accepted; left out
    /// of the record when zero, so plain runs log the pre-change keys.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub rejected_attempts: usize,
    /// The scale clipping applied (1.0 when the norm was under the limit).
    pub clip_scale: f64,
    /// Mean over the step's micro-batches.
    pub losses: LossParts,
    /// The field mixture `π` the next step draws from (field-DRO runs only;
    /// left out of the record otherwise).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field_mixture: Option<Vec<f64>>,
}

/// Host state carried in [`TrainState::extras`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct TokenizerExtras {
    history: Vec<StepLog>,
    evals: Vec<EvalReport>,
    restarts: Vec<usize>,
    elapsed_secs: f64,
    windows_seen: usize,
    /// The field-DRO state (field-DRO runs only; left out otherwise).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    field_dro: Option<FieldDroState>,
}

/// What a training run did.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenizerTrainReport {
    pub config: NcmTokenizerConfig,
    /// Gradient-trained parameters (tokenizer plus intent head).
    pub trainable_parameters: usize,
    /// EMA codebook state, floats (`K · C · (d + 1)`).
    pub codebook_floats: usize,
    pub total_steps: usize,
    pub resumed_from: usize,
    pub train_tokens: usize,
    pub windows_seen: usize,
    pub history: Vec<StepLog>,
    pub evals: Vec<EvalReport>,
    /// Dead codes restarted per level over the whole run.
    pub restarts: Vec<usize>,
    pub checkpoint: Option<PathBuf>,
    /// Wall time of the training loop, this process and any resumed-from one.
    pub elapsed_secs: f64,
    /// Estimated matrix work for optimizer batches, including resumed steps.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub training_matmul_flops: Option<f64>,
    pub intent: Option<String>,
    /// Where field-DRO left the field weights (field-DRO runs only).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field_dro: Option<FieldDroSummary>,
}

fn trainable_parameters<B: Backend, M: Module<B>>(module: &M) -> usize {
    struct Counter(usize);
    impl<B: Backend> ModuleVisitor<B> for Counter {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<B, D>>) {
            let value = param.val();
            if value.is_require_grad() {
                self.0 += value.shape().num_elements();
            }
        }
    }
    let mut counter = Counter(0);
    module.visit(&mut counter);
    counter.0
}

fn describe_eval(eval: &EvalReport) -> Vec<String> {
    let mut lines = Vec::new();
    for set in &eval.sets {
        if set.levels.is_empty() {
            lines.push(format!(
                "  {:<24} {}",
                set.name,
                set.note.as_deref().unwrap_or("no windows")
            ));
            continue;
        }
        let ce: Vec<String> = set
            .levels
            .iter()
            .map(|l| format!("{:.3}", l.recon_ce))
            .collect();
        let acc: Vec<String> = set
            .levels
            .iter()
            .map(|l| format!("{:.3}", l.token_accuracy))
            .collect();
        lines.push(format!(
            "  {:<24} ({} windows) CE@k=1..K [{}]  acc [{}]",
            set.name,
            set.windows,
            ce.join(" "),
            acc.join(" ")
        ));
    }
    let usage: Vec<String> = eval
        .usage
        .iter()
        .map(|u| format!("{}/{} ppl {:.1}", u.used, u.codebook_size, u.perplexity))
        .collect();
    lines.push(format!("  codes used per level: {}", usage.join(", ")));
    lines
}

type Optim<B> = burn_optim::adaptor::OptimizerAdaptor<burn_optim::AdamW, NcmTrainee<B>, B>;

struct SaveContext<'a> {
    config: &'a TokenizerTrainConfig,
    config_json: &'a serde_json::Value,
    datasets: &'a [DatasetIdentity],
}

fn save_state<B: AutodiffBackend<FloatElem = f32>>(
    ctx: &SaveContext<'_>,
    step: usize,
    trainee: &NcmTrainee<B>,
    optim: &Optim<B>,
    rng: &ChaCha12Rng,
    extras: &TokenizerExtras,
) -> Result<Option<PathBuf>> {
    let Some(dir) = &ctx.config.out_dir else {
        return Ok(None);
    };
    let invalid = crate::quality::non_finite_parameters(trainee);
    ensure!(
        invalid == 0,
        "codec step {step}: refusing to save {invalid} non-finite parameter tensors"
    );
    checkpoint::save_training_checkpoint(
        &trainee.tokenizer,
        dir,
        CHECKPOINT_STEM,
        |model_file, state_dir| {
            let optimizer = Some(checkpoint::save_record::<B, _>(
                optim.to_record(),
                state_dir,
                "optimizer",
            )?);
            let head = trainee
                .intent
                .as_ref()
                .map(|h| {
                    checkpoint::save_record::<B, _>(
                        h.clone().into_record(),
                        state_dir,
                        "intent_head",
                    )
                })
                .transpose()?;
            Ok(TrainState {
                format_version: checkpoint::STATE_FORMAT_VERSION,
                kind: STATE_KIND.into(),
                step,
                seed: ctx.config.seed,
                host_rng: serde_json::to_value(rng).context("serialize host RNG")?,
                config: ctx.config_json.clone(),
                build: checkpoint::BuildInfo::current(),
                datasets: ctx.datasets.to_vec(),
                model: model_file,
                optimizer,
                ema: None,
                head,
                head_optimizer: None,
                extras: serde_json::to_value(extras)
                    .context("serialize tokenizer training extras")?,
                saved_unix_secs: checkpoint::unix_now(),
            })
        },
    )
    .map(Some)
}

/// Train the tokenizer. `reader` is required when the intent term is on and
/// ignored otherwise. Progress lines go to `progress`; nothing is printed.
pub fn train_tokenizer<B: AutodiffBackend<FloatElem = f32>>(
    config: &TokenizerTrainConfig,
    reader: Option<&dyn IntentReader<B::InnerBackend>>,
    device: &B::Device,
    progress: &mut dyn FnMut(&str),
) -> Result<TokenizerTrainReport> {
    train_tokenizer_reporting::<B>(config, reader, device, progress, false)
}

pub(in crate::ncm) fn train_tokenizer_reporting<B: AutodiffBackend<FloatElem = f32>>(
    config: &TokenizerTrainConfig,
    reader: Option<&dyn IntentReader<B::InnerBackend>>,
    device: &B::Device,
    progress: &mut dyn FnMut(&str),
    report_every_step: bool,
) -> Result<TokenizerTrainReport> {
    config.validate()?;
    let intent = match (&config.intent, reader) {
        (Some(intent), Some(reader)) if intent.is_active() => Some((intent, reader)),
        (Some(intent), None) if intent.is_active() => bail!(
            "the intent term has weight {} but no reader was given; pass a nina student \
             checkpoint as the reader, or set the weight to 0",
            intent.weight
        ),
        _ => None,
    };
    let tok_config = &config.tokenizer;
    let l = tok_config.seq_len();
    let levels = tok_config.schedule.levels();
    let (mut train, sets) = training_data(config)?;
    let stride = if config.aligned_records { l } else { 1 };
    let mut mix = config
        .field_dro
        .as_ref()
        .map(|dro| FieldMix::new(dro, l, tok_config.vocab))
        .transpose()?;
    let mut dataset_paths = vec![config.corpus.clone()];
    dataset_paths.extend(config.val_corpora.iter().cloned());
    if let Some(dro) = &config.field_dro {
        dataset_paths.extend(dro.fields.iter().map(|f| f.path.clone()));
    }
    let datasets = vec![DatasetIdentity::of_paths(
        &dataset_paths,
        "ncm tokenizer train + validation corpora",
    )?];
    let config_json = config.state_json()?;

    let mut rng = ChaCha12Rng::seed_from_u64(config.seed);
    B::seed(device, config.seed);
    let tokenizer = NcmTokenizer::<B>::new(tok_config, device)?;
    crate::tensor_ext::force_initialization(&tokenizer);
    let mut optim: Optim<B> = AdamWConfig::new()
        .with_beta_1(0.9)
        .with_beta_2(0.95)
        .with_weight_decay(config.weight_decay as f32)
        .init();
    let mut extras = TokenizerExtras {
        restarts: vec![0; levels],
        ..TokenizerExtras::default()
    };
    let mut start_step = 0usize;
    let mut trainee = match &config.resume {
        Some(resume) => {
            let state = TrainState::for_model(resume)?.with_context(|| {
                format!("{} has no training state to resume from", resume.display())
            })?;
            ensure!(
                state.kind == STATE_KIND,
                "{} was written by the '{}' trainer, not '{STATE_KIND}'",
                resume.display(),
                state.kind
            );
            let dir = TrainState::dir_for(resume);
            state.verify_files(&dir)?;
            let differences = state.config_differences(&config_json);
            ensure!(
                differences.is_empty(),
                "the resumed run's configuration differs in: {}",
                differences.join(", ")
            );
            ensure!(
                checkpoint::same_datasets(&state.datasets, &datasets),
                "the corpora changed since the checkpoint: recorded {}, now {}",
                checkpoint::describe_datasets(&state.datasets),
                checkpoint::describe_datasets(&datasets)
            );
            let tokenizer = checkpoint::load::<B, _>(tokenizer, resume, device)?;
            let head = match (&state.head, intent) {
                (Some(file), Some((_, reader))) => {
                    let fresh = IntentHead::<B>::new(tok_config.latent_dim, reader.width(), device);
                    crate::tensor_ext::force_initialization(&fresh);
                    Some(fresh.load_record(checkpoint::load_record::<B, _>(&dir, file, device)?))
                }
                (None, None) => None,
                (Some(_), None) => {
                    bail!("the checkpoint has an intent head but the intent term is off")
                }
                (None, Some(_)) => {
                    bail!("the intent term is on but the checkpoint has no intent head")
                }
            };
            if let Some(file) = &state.optimizer {
                optim = optim.load_record(checkpoint::load_record::<B, _>(&dir, file, device)?);
            }
            rng = serde_json::from_value(state.host_rng.clone()).context("restore host RNG")?;
            extras = serde_json::from_value(state.extras.clone())
                .context("parse tokenizer training extras")?;
            start_step = state.step;
            progress(&format!(
                "resumed from {} at step {start_step}",
                resume.display()
            ));
            NcmTrainee {
                tokenizer,
                intent: head,
            }
        }
        None => {
            let init_count = config
                .batch_size
                .max(
                    tok_config
                        .codebook_size
                        .div_ceil(tok_config.schedule.len_of(0).unwrap_or(1)),
                )
                .min(config.batch_size * 8);
            let windows = if config.ordered_records {
                train.tile(l, init_count)?
            } else {
                train.draw(l, init_count, stride, &mut rng)?
            };
            let tokenizer = tokenizer
                .init_codebooks_from_data(tokens_tensor::<B>(&windows, l, device), &mut rng)?;
            // The head is built after the tokenizer and draws nothing from the
            // host RNG, so turning the term on never changes the tokenizer's
            // initialization or the batches it sees.
            let head = intent.map(|(_, reader)| {
                let head = IntentHead::<B>::new(tok_config.latent_dim, reader.width(), device);
                crate::tensor_ext::force_initialization(&head);
                head
            });
            NcmTrainee {
                tokenizer,
                intent: head,
            }
        }
    };
    let invalid = crate::quality::non_finite_parameters(&trainee);
    ensure!(
        invalid == 0,
        "codec initial state contains {invalid} non-finite parameter tensors"
    );
    if let Some(mix) = mix.as_mut() {
        if start_step > 0 {
            let state = extras
                .field_dro
                .clone()
                .context("field-DRO is on but the resumed checkpoint carries no field-DRO state")?;
            ensure!(
                state.log_weights.len() == mix.state.log_weights.len(),
                "the resumed field-DRO state has {} fields, the config {}",
                state.log_weights.len(),
                mix.state.log_weights.len()
            );
            mix.state = state;
        }
    }
    let end_step = config.stop_at.unwrap_or(config.steps);
    ensure!(
        start_step <= end_step,
        "checkpoint step {start_step} exceeds this invocation's final step {end_step}"
    );
    let ctx = SaveContext {
        config,
        config_json: &config_json,
        datasets: &datasets,
    };
    let intent_note = intent.map(|(cfg, reader)| {
        format!(
            "λ={} over the first {} levels, {:?} loss, reader: {}",
            cfg.weight,
            cfg.levels,
            cfg.loss,
            reader.describe()
        )
    });
    progress(&format!(
        "ncm tokenizer: L={l} K={levels} d={} C={} | {} trainable params | train {} tokens | {} val set(s)",
        tok_config.latent_dim,
        tok_config.codebook_size,
        trainable_parameters::<B, _>(&trainee),
        train.len(),
        sets.len()
    ));
    if let Some(note) = &intent_note {
        progress(&format!("intent term (unvalidated): {note}"));
    }
    if let Some(mix) = &mix {
        progress(&format!(
            "field-DRO: {} | eta {} smoothing {} floor {} | reference {} | {} restarts",
            mix.config
                .fields
                .iter()
                .zip(&mix.streams)
                .map(|(f, s)| format!("{} {} tokens", f.name, s.len()))
                .collect::<Vec<_>>()
                .join(", "),
            mix.config.eta,
            mix.config.smoothing,
            mix.config.floor,
            mix.config
                .reference_source
                .as_deref()
                .unwrap_or(if mix.config.reference.is_some() {
                    "given"
                } else {
                    "none (size-share mix, no reweighting)"
                }),
            if mix.config.targeted_restarts {
                "targeted"
            } else {
                "uniform"
            }
        ));
    }
    if start_step == 0 {
        let eval = evaluate(
            &trainee.tokenizer.valid(),
            &sets,
            config.batch_size,
            0,
            device,
        )?;
        progress("eval at step 0 (after data-seeded codebooks, before any update):");
        for line in describe_eval(&eval) {
            progress(&line);
        }
        extras.evals.push(eval);
    }
    let schedule = config.lr_schedule();
    let clock = std::time::Instant::now();
    let elapsed_before = extras.elapsed_secs;
    let mut last_checkpoint = None;
    for step in start_step..end_step {
        B::seed(device, crate::train::step_seed(config.seed, step));
        let lr = schedule.at(step);
        let mut accumulator = GradientAccumulator::new(config.accumulate);
        let mut step_stats: Option<Vec<LevelStats<B>>> = None;
        let mut pooled = Vec::new();
        let mut losses = LossParts::default();
        let mut ready = None;
        let mut rows: Vec<RowLoss> = Vec::new();
        let mut last_fields: Vec<usize> = Vec::new();
        for micro in 0..config.accumulate {
            let (windows, fields) = match mix.as_mut() {
                None if config.ordered_records => {
                    let batch_index = step
                        .checked_mul(config.accumulate)
                        .and_then(|index| index.checked_add(micro))
                        .context("ordered codec batch index overflow")?;
                    let starts = crate::ncm::ordered_record_offsets(
                        train.len(),
                        l,
                        config.batch_size,
                        batch_index,
                    )?;
                    let mut windows = Vec::with_capacity(config.batch_size);
                    for start in starts {
                        windows.push(train.window(start, l)?);
                    }
                    (windows, Vec::new())
                }
                None => (
                    train.draw(l, config.batch_size, stride, &mut rng)?,
                    Vec::new(),
                ),
                Some(mix) => mix.draw(l, config.batch_size, &mut rng)?,
            };
            let cutoffs = draw_cutoffs(
                config.batch_size,
                levels,
                tok_config.nested_dropout,
                &mut rng,
            );
            let out = micro_step_with_padding_loss(
                &trainee,
                tokens_tensor::<B>(&windows, l, device),
                &cutoffs,
                accumulator.loss_scale(),
                intent,
                mix.is_some(),
                (config.padding_loss, config.loss_chunk_rows),
            )?;
            if mix.is_some() {
                ensure!(
                    out.row_ce.len() == fields.len() && cutoffs.len() == fields.len(),
                    "{} row losses and {} cutoffs for {} drawn windows",
                    out.row_ce.len(),
                    cutoffs.len(),
                    fields.len()
                );
                rows.extend(
                    fields
                        .iter()
                        .zip(&cutoffs)
                        .zip(&out.row_ce)
                        .map(|((&field, &cutoff), &ce)| RowLoss { field, cutoff, ce }),
                );
            }
            last_fields = fields;
            losses.accumulate(&out.losses, accumulator.loss_scale());
            step_stats = Some(match step_stats {
                None => out.stats,
                Some(acc) => acc
                    .into_iter()
                    .zip(out.stats)
                    .map(|(a, b)| a.merge(b))
                    .collect(),
            });
            pooled = out.pooled;
            extras.windows_seen += config.batch_size;
            if let Cycle::Ready(grads) = accumulator.fold::<B, _>(out.grads, &trainee) {
                ready = grads;
            }
        }
        let mut grads = ready.context("the accumulation cycle completed without gradients")?;
        ensure!(
            losses.total.is_finite(),
            "codec step {}: non-finite objective {}; optimizer state and weights were not updated",
            step + 1,
            losses.total
        );
        let grad_norm = global_grad_norm(&trainee, &grads);
        ensure!(
            grad_norm.is_finite(),
            "step {step}: the gradient norm is {grad_norm}; refusing to apply it"
        );
        let clip_scale = clip_gradients(&mut grads, &trainee, grad_norm, config.clip_norm as f32);
        // Codec training checks loss and gradient-norm finiteness before the
        // step and has no batch-loss gate, so take the non-cloning fast path
        // while keeping post-step state finiteness checking.
        let accepted = verified::apply_owned(
            trainee,
            optim,
            grads,
            lr,
            VerifiedUpdates {
                retries: 0,
                ..VerifiedUpdates::default()
            },
            |_| Ok(0.0),
        )
        .with_context(|| format!("codec step {} was not committed", step + 1))?;
        let lr = accepted.rate;
        let rejected_attempts = accepted.rejected;
        trainee = accepted.model;
        optim = accepted.optimizer;
        let NcmTrainee {
            tokenizer,
            intent: head,
        } = trainee;
        let stats = step_stats.context("a step ran no micro-batches")?;
        let mut tokenizer = tokenizer.apply_codebook_ema(&stats)?;
        if let Some(mix) = mix.as_mut() {
            mix.update(&rows)?;
        }
        if (step + 1) % tok_config.restart_every == 0 {
            let source = mix.as_ref().and_then(|m| m.restart_samples(&last_fields));
            let (swept, restarted) =
                tokenizer.restart_dead_codes_from(&pooled, source.as_deref(), &mut rng)?;
            tokenizer = swept;
            for (total, now) in extras.restarts.iter_mut().zip(&restarted) {
                *total += now;
            }
        }
        trainee = NcmTrainee {
            tokenizer,
            intent: head,
        };
        let invalid = crate::quality::non_finite_parameters(&trainee);
        ensure!(
            invalid == 0,
            "codec step {}: codebook maintenance produced {invalid} non-finite tensors",
            step + 1
        );
        let done = step + 1 == end_step;
        let save_log = config.log_every > 0 && (step % config.log_every == 0 || done);
        if report_every_step || save_log {
            let log = StepLog {
                step: step + 1,
                lr,
                grad_norm: f64::from(grad_norm),
                rejected_attempts,
                clip_scale: f64::from(clip_scale),
                losses,
                field_mixture: mix.as_ref().map(FieldMix::mixture),
            };
            progress(&format!(
                "step {}/{} loss {:.4} ce {:.4} commit {:.4} cb {:.4}{} acc {:.3} lr {:.2e} |g| {:.3} rejected {}",
                log.step,
                config.steps,
                losses.total,
                losses.recon_ce,
                losses.commitment,
                losses.codebook,
                if intent.is_some() {
                    format!(" intent {:.4}", losses.intent)
                } else {
                    String::new()
                },
                losses.accuracy,
                lr,
                grad_norm,
                rejected_attempts
            ));
            if let Some(mix) = &mix {
                let show = |v: &[f64]| {
                    v.iter()
                        .map(|x| format!("{x:.3}"))
                        .collect::<Vec<_>>()
                        .join(" ")
                };
                progress(&format!(
                    "  field pi [{}] excess [{}]",
                    show(&mix.mixture()),
                    show(&mix.state.excess)
                ));
            }
            if save_log {
                extras.history.push(log);
            }
        }
        if done || (config.eval_every > 0 && (step + 1) % config.eval_every == 0) {
            let eval = evaluate(
                &trainee.tokenizer.valid(),
                &sets,
                config.batch_size,
                step + 1,
                device,
            )?;
            progress(&format!("eval at step {}:", step + 1));
            for line in describe_eval(&eval) {
                progress(&line);
            }
            extras.evals.push(eval);
        }
        if done || (config.checkpoint_every > 0 && (step + 1) % config.checkpoint_every == 0) {
            extras.elapsed_secs = elapsed_before + clock.elapsed().as_secs_f64();
            if let Some(mix) = &mix {
                extras.field_dro = Some(mix.state.clone());
            }
            last_checkpoint = save_state(&ctx, step + 1, &trainee, &optim, &rng, &extras)?;
            if let Some(path) = &last_checkpoint {
                progress(&format!("checkpoint {}", path.display()));
            }
        }
    }
    extras.elapsed_secs = elapsed_before + clock.elapsed().as_secs_f64();
    let codebook_floats = levels * tok_config.codebook_size * (tok_config.latent_dim + 1);
    Ok(TokenizerTrainReport {
        config: tok_config.clone(),
        training_matmul_flops: intent
            .is_none()
            .then(|| extras.windows_seen as f64 * tok_config.training_window_matmul_flops()),
        trainable_parameters: trainable_parameters::<B, _>(&trainee),
        codebook_floats,
        total_steps: end_step,
        resumed_from: start_step,
        train_tokens: train.len(),
        windows_seen: extras.windows_seen,
        history: extras.history,
        evals: extras.evals,
        restarts: extras.restarts,
        checkpoint: last_checkpoint,
        elapsed_secs: extras.elapsed_secs,
        intent: intent_note,
        field_dro: mix.as_ref().map(FieldMix::summary),
    })
}

impl TokenizerTrainReport {
    /// A plain-text summary: first and last evaluation side by side.
    pub fn render(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "NCM tokenizer: L={} K={} d={} C={} enc={} dec={} | {} trainable params, {} codebook floats\n",
            self.config.seq_len(),
            self.config.schedule.levels(),
            self.config.latent_dim,
            self.config.codebook_size,
            self.config.encoder_blocks,
            self.config.decoder_blocks,
            self.trainable_parameters,
            self.codebook_floats
        ));
        out.push_str(&format!(
            "steps {} (resumed from {}), {} windows seen, {:.1}s measured wall time\n",
            self.total_steps, self.resumed_from, self.windows_seen, self.elapsed_secs
        ));
        if let Some(note) = &self.intent {
            out.push_str(&format!("intent term (unvalidated): {note}\n"));
        }
        if let (Some(first), Some(last)) = (self.evals.first(), self.evals.last()) {
            out.push_str(&format!(
                "validation, step {} -> step {} (recon CE nats/token, token accuracy):\n",
                first.step, last.step
            ));
            for (a, b) in first.sets.iter().zip(&last.sets) {
                out.push_str(&format!("  [{}] {} windows\n", b.name, b.windows));
                if b.levels.is_empty() {
                    out.push_str(&format!(
                        "    {}\n",
                        b.note.as_deref().unwrap_or("no windows")
                    ));
                    continue;
                }
                out.push_str("    k   len   CE start -> end      acc start -> end\n");
                for (x, y) in a.levels.iter().zip(&b.levels) {
                    out.push_str(&format!(
                        "    {:<3} {:<5} {:>7.3} -> {:<7.3}   {:>6.3} -> {:<6.3}\n",
                        y.level,
                        y.length,
                        x.recon_ce,
                        y.recon_ce,
                        x.token_accuracy,
                        y.token_accuracy
                    ));
                }
            }
            out.push_str("  codebook usage on validation (start -> end):\n");
            for (x, y) in first.usage.iter().zip(&last.usage) {
                out.push_str(&format!(
                    "    level {:<3} used {:>5} -> {:<5} of {}  perplexity {:>8.1} -> {:<8.1}\n",
                    y.level, x.used, y.used, y.codebook_size, x.perplexity, y.perplexity
                ));
            }
        }
        out.push_str(&format!(
            "dead codes restarted per level: {:?}\n",
            self.restarts
        ));
        if let Some(dro) = &self.field_dro {
            out.push_str(&format!(
                "field-DRO (reference: {}):\n    field          share   lambda  pi      excess  draws\n",
                dro.reference_source.as_deref().unwrap_or("none")
            ));
            for (i, name) in dro.fields.iter().enumerate() {
                let at = |v: &[f64]| v.get(i).copied().unwrap_or(f64::NAN);
                out.push_str(&format!(
                    "    {:<14} {:<7.4} {:<7.4} {:<7.4} {:<7.4} {}\n",
                    name,
                    at(&dro.share),
                    at(&dro.weights),
                    at(&dro.mixture),
                    at(&dro.excess),
                    dro.draws.get(i).copied().unwrap_or(0)
                ));
            }
        }
        if let Some(path) = &self.checkpoint {
            out.push_str(&format!("checkpoint: {}\n", path.display()));
        }
        out
    }
}

/// Evaluate a saved tokenizer on validation corpora. The architecture comes
/// from `config`, or from the training state next to the checkpoint.
pub fn evaluate_checkpoint<B: Backend>(
    checkpoint_path: &Path,
    config: Option<NcmTokenizerConfig>,
    val_corpora: &[PathBuf],
    max_windows: usize,
    batch_size: usize,
    device: &B::Device,
) -> Result<EvalReport> {
    ensure!(
        !val_corpora.is_empty(),
        "evaluation needs at least one corpus"
    );
    ensure!(
        checkpoint_path.is_file(),
        "tokenizer checkpoint {} does not exist",
        checkpoint_path.display()
    );
    let state = TrainState::for_model(checkpoint_path)?;
    if let Some(state) = &state {
        ensure!(
            state.kind == STATE_KIND,
            "{} was written by the '{}' trainer, not '{STATE_KIND}'",
            checkpoint_path.display(),
            state.kind
        );
        state.verify_files(&TrainState::dir_for(checkpoint_path))?;
    }
    let config = match (config, &state) {
        (Some(config), _) => config,
        (None, Some(state)) => serde_json::from_value(
            state
                .config
                .get("tokenizer")
                .cloned()
                .context("the training state records no tokenizer config")?,
        )
        .context("parse the recorded tokenizer config")?,
        (None, None) => bail!(
            "{} has no training state; pass the tokenizer config explicitly",
            checkpoint_path.display()
        ),
    };
    let model = NcmTokenizer::<B>::new(&config, device)?;
    crate::tensor_ext::force_initialization(&model);
    let model = checkpoint::load::<B, _>(model, checkpoint_path, device)?;
    let l = config.seq_len();
    let mut sets = Vec::with_capacity(val_corpora.len());
    for path in val_corpora {
        let tokens = read_tokens(path, config.vocab)?;
        let windows = tile_windows(&tokens, l, max_windows);
        let note = windows.is_empty().then(|| {
            format!(
                "{} tokens is shorter than one {l}-token window",
                tokens.len()
            )
        });
        sets.push(ValSet {
            name: set_name(path),
            windows,
            note,
        });
    }
    let step = state.as_ref().map_or(0, |s| s.step);
    evaluate(&model, &sets, batch_size, step, device)
}

impl EvalReport {
    pub fn render(&self) -> String {
        let mut out = format!("evaluation of the step-{} tokenizer\n", self.step);
        for line in describe_eval(self) {
            out.push_str(&line);
            out.push('\n');
        }
        out
    }
}

/// Host values of every gradient of `module`, in traversal order; `None`
/// for a parameter without one.
fn grad_vectors<B: AutodiffBackend, M: AutodiffModule<B>>(
    module: &M,
    grads: &GradientsParams,
) -> Vec<Option<Vec<f32>>> {
    struct Collect<'a, B: AutodiffBackend> {
        grads: &'a GradientsParams,
        out: Vec<Option<Vec<f32>>>,
        _backend: std::marker::PhantomData<B>,
    }
    impl<B: AutodiffBackend> ModuleVisitor<B> for Collect<'_, B> {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<B, D>>) {
            let grad = self.grads.get::<B::InnerBackend, D>(param.id);
            self.out
                .push(grad.map(|g| g.into_data().iter::<f32>().collect()));
        }
    }
    let mut visitor = Collect::<B> {
        grads,
        out: Vec::new(),
        _backend: std::marker::PhantomData,
    };
    module.visit(&mut visitor);
    visitor.out
}

/// `max|a − b| / max|b|` over two gradient sets; infinite when one set has
/// a gradient the other lacks.
fn grad_gap(a: &[Option<Vec<f32>>], b: &[Option<Vec<f32>>]) -> f64 {
    if a.len() != b.len() {
        return f64::INFINITY;
    }
    let (mut x, mut y) = (Vec::new(), Vec::new());
    for (p, q) in a.iter().zip(b) {
        match (p, q) {
            (None, None) => {}
            (Some(p), Some(q)) if p.len() == q.len() => {
                x.extend(p.iter().map(|&v| f64::from(v)));
                y.extend(q.iter().map(|&v| f64::from(v)));
            }
            _ => return f64::INFINITY,
        }
    }
    super::relative_gap(&x, &y)
}

/// A [`ByteHistogramReader`] that counts its calls, so a check can tell
/// whether a disabled term ever ran it.
pub(crate) struct CountingReader {
    inner: ByteHistogramReader,
    reads: std::cell::Cell<usize>,
}

impl CountingReader {
    pub(crate) fn new(vocab: usize) -> Self {
        Self {
            inner: ByteHistogramReader { vocab },
            reads: std::cell::Cell::new(0),
        }
    }

    pub(crate) fn reads(&self) -> usize {
        self.reads.get()
    }
}

impl<B: Backend> IntentReader<B> for CountingReader {
    fn width(&self) -> usize {
        self.inner.vocab
    }

    fn read(&self, tokens: Tensor<B, 2, Int>) -> Result<Tensor<B, 2>> {
        self.reads.set(self.reads.get() + 1);
        IntentReader::<B>::read(&self.inner, tokens)
    }

    fn describe(&self) -> String {
        format!("counting {}", IntentReader::<B>::describe(&self.inner))
    }
}

/// The two residuals of the "intent off" claim.
#[derive(Debug, Clone, Copy)]
pub(crate) struct IntentOffCheck {
    /// Exact part: `|Δloss|` + reader calls + intent-head gradients at
    /// weight 0 (all must be zero); infinite if a positive weight does not
    /// read, train the head and change the loss.
    pub(crate) skipped: f64,
    /// Relative gradient gap between weight 0 and no term; infinite if a
    /// positive weight does not move the gradients past the tolerance.
    pub(crate) gradient: f64,
}

/// The intent term at weight 0 (head present, reader given) against a step
/// with no intent term at all, and at weight 0.5 to show the comparison can
/// fail.
///
/// Loss values come from the forward pass, which is bit-reproducible here,
/// so they are compared exactly; gradients come from separate backward
/// passes and are compared to [`super::CROSS_PASS_GRADIENT_TOLERANCE`].
pub(crate) fn intent_off_check() -> Result<IntentOffCheck> {
    type Ad = burn_autodiff::Autodiff<burn_ndarray::NdArray<f32>>;
    let device = Default::default();
    let (model, tokens) = super::micro_tokenizer::<Ad>(61, 3, &device)?;
    let vocab = model.config().vocab;
    let head = IntentHead::<Ad>::new(model.config().latent_dim, vocab, &device);
    crate::tensor_ext::force_initialization(&head);
    let cutoffs = [3usize, 1, 2];
    let plain = NcmTrainee {
        tokenizer: model.clone(),
        intent: None,
    };
    let with_head = NcmTrainee {
        tokenizer: model,
        intent: Some(head),
    };
    let off = IntentConfig {
        weight: 0.0,
        levels: 2,
        loss: IntentLoss::Cosine,
        reader: None,
    };
    let on = IntentConfig {
        weight: 0.5,
        ..off.clone()
    };
    let base = micro_step(&plain, tokens.clone(), &cutoffs, 1.0, None)?;
    let zero_reader = CountingReader::new(vocab);
    let zero = micro_step(
        &with_head,
        tokens.clone(),
        &cutoffs,
        1.0,
        Some((&off, &zero_reader)),
    )?;
    let live_reader = CountingReader::new(vocab);
    let live = micro_step(&with_head, tokens, &cutoffs, 1.0, Some((&on, &live_reader)))?;
    let head = with_head
        .intent
        .as_ref()
        .context("the intent trainee has no head")?;
    let head_grads = |out: &MicroOutcome<Ad>| {
        grad_vectors::<Ad, _>(head, &out.grads)
            .iter()
            .filter(|g| g.is_some())
            .count()
    };
    let skipped = (base.losses.total - zero.losses.total).abs()
        + zero_reader.reads() as f64
        + head_grads(&zero) as f64;
    let engaged =
        live_reader.reads() > 0 && head_grads(&live) > 0 && live.losses.total != base.losses.total;
    let base_grads = grad_vectors::<Ad, _>(&plain.tokenizer, &base.grads);
    let zero_grads = grad_vectors::<Ad, _>(&with_head.tokenizer, &zero.grads);
    let live_grads = grad_vectors::<Ad, _>(&with_head.tokenizer, &live.grads);
    let moved = grad_gap(&live_grads, &base_grads) > 10.0 * super::CROSS_PASS_GRADIENT_TOLERANCE;
    Ok(IntentOffCheck {
        skipped: if engaged { skipped } else { f64::INFINITY },
        gradient: if moved {
            grad_gap(&zero_grads, &base_grads)
        } else {
            f64::INFINITY
        },
    })
}

/// The fixed problem of the field-DRO closed-form check: 4 fields, 3
/// cutoffs, and one step's rows in which field 0 is above its reference,
/// field 1 below it (so the clip at 0 is exercised), field 2 above it at
/// every cutoff, and field 3 absent (so it keeps `e = 0`).
fn field_dro_fixture() -> (Vec<Vec<f64>>, Vec<RowLoss>) {
    let reference = vec![
        vec![2.0, 1.5, 1.0],
        vec![2.2, 1.6, 1.1],
        vec![1.8, 1.2, 0.9],
        vec![2.5, 2.0, 1.5],
    ];
    let row = |field, cutoff, ce| RowLoss { field, cutoff, ce };
    let rows = vec![
        row(0, 1, 2.10),
        row(2, 2, 1.40),
        row(0, 3, 1.02),
        row(1, 2, 1.30),
        row(2, 1, 2.00),
        row(2, 3, 1.05),
    ];
    (reference, rows)
}

/// `n` steps of `step` on the fixed rows of [`field_dro_fixture`] against
/// the closed form. With the rows fixed, `x̄_f = max(x_f, 0)` is constant,
/// `e_n = (1 − (1 − s)^n)·x̄` and `log λ_n = log λ_0 + η·x̄·S_n − log Z` with
/// `S_n = Σ_{t=1..n} (1 − (1 − s)^t) = n − (1 − s)(1 − (1 − s)^n)/s`.
/// Returns the largest of: `|Σλ − 1|`, the most negative weight, `|Σπ − 1|`,
/// `max|λ − λ*|`, `max|π − π*|` and `max|e − e*|`.
pub(crate) fn field_dro_closed_form_residual(step: FieldDroStep) -> Result<f64> {
    let (reference, rows) = field_dro_fixture();
    let fields = reference.len();
    let (eta, smoothing, floor, n) = (0.7f64, 0.1f64, 0.1f64, 60u32);
    let share = [0.1, 0.2, 0.3, 0.4];
    let mut state = FieldDroState::uniform(fields);
    for _ in 0..n {
        step(&mut state, &reference, eta, smoothing, &rows)?;
    }
    // `max(x_f, 0)` worked by hand from the fixture: field 0 is
    // mean(0.10, 0.02), field 1 is clipped from -0.30, field 2 is
    // mean(0.20, 0.20, 0.15), field 3 has no rows.
    let clipped = [0.06, 0.0, 0.55 / 3.0, 0.0];
    let keep = (1.0 - smoothing).powi(i32::try_from(n)?);
    let s_n = f64::from(n) - (1.0 - smoothing) * (1.0 - keep) / smoothing;
    let mut log_target: Vec<f64> = clipped
        .iter()
        .map(|x| -(fields as f64).ln() + eta * x * s_n)
        .collect();
    normalise_log_weights(&mut log_target)?;
    let target: Vec<f64> = log_target.iter().map(|w| w.exp()).collect();
    let excess_target: Vec<f64> = clipped.iter().map(|x| (1.0 - keep) * x).collect();
    let weights = state.weights();
    let mixture = field_mixture(&weights, &share, floor);
    let mixture_target = field_mixture(&target, &share, floor);
    let gap = |a: &[f64], b: &[f64]| {
        if a.len() != b.len() {
            return f64::INFINITY;
        }
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, super::worst)
    };
    let simplex = (weights.iter().sum::<f64>() - 1.0)
        .abs()
        .max(-weights.iter().copied().fold(0.0, f64::min))
        .max((mixture.iter().sum::<f64>() - 1.0).abs());
    Ok([
        simplex,
        gap(&weights, &target),
        gap(&mixture, &mixture_target),
        gap(&state.excess, &excess_target),
    ]
    .into_iter()
    .fold(0.0, super::worst))
}

/// The certificate's residual: the closed-form residual of
/// [`field_dro_step`], or infinity when a wrong (additive) step would pass
/// the same check, since a check that cannot fail certifies nothing.
/// What the two per-level commitment certificates measured.
pub(crate) struct PerLevelCommitmentCheck {
    /// The weighted commitment term with every β at the global value, differenced
    /// against the unweighted one.
    pub default_residual: f64,
    /// The observed change in the total loss when one level's β is raised,
    /// differenced against the analytic prediction for that level's slice.
    pub isolation_residual: f64,
}

/// The per-level commitment weights, exercised through the real trainer.
///
/// The commitment `MSE(z, sg[ẑ])` is one scalar, and the quantizer's
/// commitment shares partition it, so `Σ_k β_k · share_k · commitment` is the
/// commitment itself when every β is the global value — and raising one level's
/// β moves the loss by exactly `(β' − β) · share_k · commitment`. Both are
/// measured on a real micro-batch rather than asserted from the arithmetic.
pub(crate) fn per_level_commitment_check() -> Result<PerLevelCommitmentCheck> {
    type Ad = burn_autodiff::Autodiff<burn_ndarray::NdArray<f32>>;
    let device = Default::default();
    let (model, tokens) = super::micro_tokenizer::<Ad>(61, 3, &device)?;
    let config = model.config().clone();
    let levels = config.schedule.levels();
    let cutoffs: Vec<usize> = vec![levels, levels, levels];
    let beta = config.commitment_beta;

    // The same tokenizer, with only the per-level vector changed: a rebuild
    // would draw different weights and measure the draw instead of the knob.
    let trainee = |overrides: Vec<f64>| -> Result<NcmTrainee<Ad>> {
        let tokenizer = if overrides.is_empty() {
            model.clone()
        } else {
            model.with_level_commitment_beta(overrides)
        };
        Ok(NcmTrainee {
            tokenizer,
            intent: None,
        })
    };

    // Off: no per-level vector at all.
    let off = micro_step(&trainee(Vec::new())?, tokens.clone(), &cutoffs, 1.0, None)?;
    // Present but equal to the global value for every level.
    let equal = micro_step(
        &trainee(vec![beta; levels])?,
        tokens.clone(),
        &cutoffs,
        1.0,
        None,
    )?;
    // The weighted term is the global term: β_k = β for every k gives
    // Σ_k β share_k · commitment = β · commitment, which is what the
    // undecoupled trainer adds. And the *loss* is unchanged.
    let weighted_matches_global =
        (equal.losses.commitment_weighted - beta * equal.losses.commitment).abs();
    let loss_is_unchanged = (off.losses.total - equal.losses.total).abs();
    let default_residual = weighted_matches_global + loss_is_unchanged;

    // One level's β raised by a fixed amount.
    let bumped = beta + 0.75;
    let mut betas = vec![beta; levels];
    if let Some(first) = betas.first_mut() {
        *first = bumped;
    }
    let moved = micro_step(&trainee(betas)?, tokens, &cutoffs, 1.0, None)?;
    // The prediction: the loss moves by (bumped − beta) times level 0's slice.
    let share = equal
        .shares
        .first()
        .copied()
        .ok_or_else(|| anyhow::anyhow!("no commitment shares"))?;
    let predicted = (bumped - beta) * share * equal.losses.commitment;
    let observed = moved.losses.total - equal.losses.total;
    let isolation_residual = (observed - predicted).abs();
    Ok(PerLevelCommitmentCheck {
        default_residual,
        isolation_residual,
    })
}

pub(crate) fn field_dro_check() -> Result<f64> {
    let control = field_dro_closed_form_residual(additive_field_step)?;
    let real = field_dro_closed_form_residual(field_dro_step)?;
    Ok(if control > 1e-6 { real } else { f64::INFINITY })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ncm::LevelSchedule;
    use std::sync::atomic::{AtomicUsize, Ordering};

    type Ad = burn_autodiff::Autodiff<burn_ndarray::NdArray<f32>>;

    static COUNTER: AtomicUsize = AtomicUsize::new(0);

    fn scratch(tag: &str) -> anyhow::Result<PathBuf> {
        let dir = std::env::temp_dir().join(format!(
            "ncm-tok-{tag}-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir)?;
        Ok(dir)
    }

    /// A corpus of `docs` short documents, BOS-delimited.
    fn write_corpus(dir: &Path, name: &str, docs: usize) -> anyhow::Result<PathBuf> {
        let mut tokens = Vec::new();
        for i in 0..docs {
            tokens.push(crate::tokenizer::Special::Bos.id());
            for j in 0..(20 + i % 7) {
                tokens.push(u16::try_from((i * 31 + j * 7) % 256)?);
            }
            tokens.push(crate::tokenizer::Special::Eos.id());
        }
        let path = dir.join(name);
        TokenCorpus::write(&path, &tokens)?;
        Ok(path)
    }

    fn small_config(corpus: PathBuf, out: &Path) -> anyhow::Result<TokenizerTrainConfig> {
        let tokenizer = NcmTokenizerConfig {
            latent_dim: 16,
            codebook_size: 32,
            schedule: LevelSchedule::new(vec![2, 5, 16])?,
            heads: 2,
            restart_every: 2,
            ..NcmTokenizerConfig::tiny()?
        };
        Ok(TokenizerTrainConfig {
            steps: 4,
            batch_size: 4,
            log_every: 1,
            val_windows: 4,
            out_dir: Some(out.to_path_buf()),
            ..TokenizerTrainConfig::new(tokenizer, corpus)
        })
    }

    #[test]
    fn test_tail_cut_moves_to_a_document_boundary() {
        let bos = crate::tokenizer::Special::Bos.id();
        let tokens = vec![bos, 1, 2, 3, bos, 4, 5, bos, 6, 7];
        // Nominal cut at 10 - 3 = 7, which is a BOS.
        assert_eq!(tail_cut(&tokens, 0.3), 7);
        // Nominal cut at 10 - 5 = 5 moves forward to the BOS at 7.
        assert_eq!(tail_cut(&tokens, 0.5), 7);
        // No BOS after the nominal cut: keep it.
        assert_eq!(tail_cut(&[1, 2, 3, 4], 0.5), 2);
        assert_eq!(set_name(Path::new("/x/coding.val.corpus.bin")), "coding");
        assert_eq!(set_name(Path::new("all-fields.corpus.bin")), "all-fields");
        assert_eq!(
            tile_windows(&[1, 2, 3, 4, 5], 2, 9),
            vec![vec![1, 2], vec![3, 4]]
        );
    }

    #[test]
    fn test_intent_weight_zero_skips_the_term() -> anyhow::Result<()> {
        // Independent of the process-global RNG: both sides share one
        // tokenizer and nothing in a micro-step draws random numbers, so
        // concurrent tests cannot change what is compared.
        let check = intent_off_check()?;
        assert_eq!(check.skipped, 0.0);
        // The bound is the module's own cross-pass tolerance, not a tenth of it:
        // a zero intent weight leaves a gap at the level of the summation order,
        // which burn-ndarray varies with the host's SIMD width. A genuine leak
        // moves the gradient by the tolerance or more, and is caught.
        assert!(
            check.gradient <= crate::ncm::tokenizer::CROSS_PASS_GRADIENT_TOLERANCE,
            "gradient gap {}",
            check.gradient
        );
        Ok(())
    }

    #[test]
    fn test_intent_without_reader_is_refused() -> anyhow::Result<()> {
        let dir = scratch("noreader")?;
        let corpus = write_corpus(&dir, "c.corpus.bin", 40)?;
        let mut config = small_config(corpus, &dir)?;
        config.intent = Some(IntentConfig {
            weight: 0.1,
            levels: 1,
            loss: IntentLoss::Cosine,
            reader: None,
        });
        let err = train_tokenizer::<Ad>(&config, None, &Default::default(), &mut |_| {})
            .err()
            .context("expected the operation to fail")?;
        assert!(format!("{err:#}").contains("no reader"), "{err:#}");
        std::fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn test_resume_restores_the_exact_state() -> anyhow::Result<()> {
        // What can be bit-exact is checked bit-exactly: the first resumed
        // step's forward pass reads the restored weights, codebook EMA
        // state, host RNG (windows and cutoffs) and LR schedule, so its
        // logged losses equal the interrupted run's at that step bit for
        // bit, and a saved checkpoint evaluates to exactly the numbers the
        // run reported. Steps after a backward pass are compared to
        // rounding: this backend's backward is not bit-reproducible
        // (see `CROSS_PASS_GRADIENT_TOLERANCE`).
        let device = Default::default();
        let dir = scratch("resume")?;
        let corpus = write_corpus(&dir, "c.corpus.bin", 60)?;
        let val = write_corpus(&dir, "v.val.corpus.bin", 12)?;
        let mut first = small_config(corpus.clone(), &dir.join("first"))?;
        first.val_corpora = vec![val.clone()];
        first.checkpoint_every = 2;
        let mut lines = Vec::new();
        let full =
            train_tokenizer::<Ad>(&first, None, &device, &mut |l| lines.push(l.to_string()))?;
        let step2 = lines
            .iter()
            .find_map(|l| l.strip_prefix("checkpoint "))
            .map(PathBuf::from)
            .context("expected map")?;
        let mut resumed = small_config(corpus, &dir.join("resumed"))?;
        resumed.val_corpora = vec![val.clone()];
        resumed.resume = Some(step2);
        let after = train_tokenizer::<Ad>(&resumed, None, &device, &mut |_| {})?;
        assert_eq!(after.resumed_from, 2);
        let at = |r: &TokenizerTrainReport, step: usize| {
            r.history
                .iter()
                .find(|h| h.step == step)
                .cloned()
                .context("expected a matching item")
        };
        // The carried history is the interrupted run's (through JSON).
        assert!((at(&full, 2)?.losses.total - at(&after, 2)?.losses.total).abs() < 1e-12);
        // First resumed step: exact.
        let (a, b) = (at(&full, 3)?, at(&after, 3)?);
        assert_eq!(a.losses, b.losses);
        assert_eq!(a.lr, b.lr);
        // After a backward pass: equal to rounding.
        let (a, b) = (at(&full, 4)?, at(&after, 4)?);
        assert!(
            (a.losses.total - b.losses.total).abs() <= 1e-4 * a.losses.total.abs(),
            "step 4 loss {} vs {}",
            a.losses.total,
            b.losses.total
        );
        // A checkpoint evaluates to exactly what its run reported.
        let eval = evaluate_checkpoint::<burn_ndarray::NdArray<f32>>(
            full.checkpoint.as_ref().context("expected checkpoint")?,
            None,
            &[val],
            4,
            4,
            &device,
        )?;
        assert_eq!(eval.step, 4);
        assert_eq!(&eval, full.evals.last().context("expected a last item")?);
        std::fs::remove_dir_all(dir)?;
        Ok(())
    }

    /// The pre-change key sets of the recorded state, read from a
    /// `state.json` written by the trainer before field-DRO existed
    /// (`measurements/trials/field-dro/golden-prechange`, 2026-11-20).
    const PRE_CHANGE_CONFIG_KEYS: [&str; 15] = [
        "accumulate",
        "batch_size",
        "checkpoint_every",
        "clip_norm",
        "corpus",
        "intent",
        "lr",
        "out_dir",
        "resume",
        "seed",
        "steps",
        "tokenizer",
        "val_corpora",
        "val_fraction",
        "weight_decay",
    ];
    const PRE_CHANGE_EXTRAS_KEYS: [&str; 5] = [
        "elapsed_secs",
        "evals",
        "history",
        "restarts",
        "windows_seen",
    ];
    const PRE_CHANGE_STEP_KEYS: [&str; 5] = ["clip_scale", "grad_norm", "losses", "lr", "step"];

    fn keys(value: &serde_json::Value) -> anyhow::Result<Vec<String>> {
        let mut keys: Vec<String> = value
            .as_object()
            .context("expected a JSON object")?
            .keys()
            .cloned()
            .collect();
        keys.sort();
        Ok(keys)
    }

    /// The host-RNG draws the trainer made before field-DRO existed, for a
    /// run without restarts: the codebook-seeding windows and picks, then
    /// per step the batch windows and the cutoffs.
    fn replay_plain_host_draws(config: &TokenizerTrainConfig) -> anyhow::Result<ChaCha12Rng> {
        let device = Default::default();
        let tok = &config.tokenizer;
        let l = tok.seq_len();
        let (train, _) = load_data(config)?;
        let mut rng = ChaCha12Rng::seed_from_u64(config.seed);
        let init_count = config
            .batch_size
            .max(
                tok.codebook_size
                    .div_ceil(tok.schedule.len_of(0).context("expected len of")?),
            )
            .min(config.batch_size * 8);
        let windows = draw_windows(&train, l, init_count, 1, &mut rng);
        // The picks of `init_codebooks_from_data` depend on shapes only, so
        // any tokenizer of this config makes the same host draws.
        NcmTokenizer::<Ad>::new(tok, &device)?
            .init_codebooks_from_data(tokens_tensor::<Ad>(&windows, l, &device), &mut rng)?;
        for _ in 0..config.steps * config.accumulate {
            draw_windows(&train, l, config.batch_size, 1, &mut rng);
            draw_cutoffs(
                config.batch_size,
                tok.schedule.levels(),
                tok.nested_dropout,
                &mut rng,
            );
        }
        Ok(rng)
    }

    fn final_state(report: &TokenizerTrainReport) -> anyhow::Result<(serde_json::Value, String)> {
        let dir = TrainState::dir_for(report.checkpoint.as_ref().context("expected checkpoint")?);
        let text = std::fs::read_to_string(dir.join("state.json"))?;
        Ok((serde_json::from_str(&text)?, text))
    }

    #[test]
    fn test_field_dro_off_is_the_plain_trainer() -> anyhow::Result<()> {
        // With the option off the trainer must be the pre-change trainer:
        // (1) the recorded config, extras and step logs have exactly the
        // pre-change keys, so nothing about the option reaches a plain
        // run's record; (2) the host RNG ends where the pre-change draw
        // sequence ends, so not one extra draw was made; (3) the restart
        // entry point the loop now calls is the old sweep. A field-DRO run
        // on the same corpus ends elsewhere, so (2) can fail. Losses are
        // not compared here: they depend on the process-global device RNG
        // that parallel tests share (the CLI comparison against the
        // pre-change binary, recorded with the trial, covers them).
        let device = Default::default();
        let dir = scratch("drooff")?;
        let corpus = write_corpus(&dir, "c.corpus.bin", 60)?;
        let val = write_corpus(&dir, "v.val.corpus.bin", 12)?;
        let mut config = small_config(corpus.clone(), &dir.join("plain"))?;
        config.val_corpora = vec![val];
        config.tokenizer.dead_code_threshold = 0.0;
        let report = train_tokenizer::<Ad>(&config, None, &device, &mut |_| {})?;
        assert!(report.field_dro.is_none());
        let (state, text) = final_state(&report)?;
        assert!(!text.contains("field_dro") && !text.contains("field_mixture"));
        assert_eq!(keys(&state["config"])?, PRE_CHANGE_CONFIG_KEYS);
        assert_eq!(keys(&state["extras"])?, PRE_CHANGE_EXTRAS_KEYS);
        for log in state["extras"]["history"]
            .as_array()
            .context("expected a JSON array for history")?
        {
            assert_eq!(keys(log)?, PRE_CHANGE_STEP_KEYS);
        }
        let recorded: ChaCha12Rng = serde_json::from_value(state["host_rng"].clone())?;
        assert!(recorded == replay_plain_host_draws(&config)?);

        let mut dro = config.clone();
        dro.out_dir = Some(dir.join("dro"));
        dro.field_dro = Some(FieldDroConfig::new(vec![FieldCorpus {
            name: "c".into(),
            path: corpus,
        }]));
        let report = train_tokenizer::<Ad>(&dro, None, &device, &mut |_| {})?;
        let (state, _) = final_state(&report)?;
        let recorded: ChaCha12Rng = serde_json::from_value(state["host_rng"].clone())?;
        assert!(recorded != replay_plain_host_draws(&config)?);
        std::fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn test_untargeted_restart_is_the_plain_sweep() -> anyhow::Result<()> {
        let device = Default::default();
        let (model, tokens) = crate::ncm::tokenizer::micro_tokenizer::<Ad>(9, 3, &device)?;
        let q = model.quantize(model.latents(tokens)?, None, true)?;
        // Concentrate every level's counts on code 0 so the rest die.
        let mut model = model;
        for _ in 0..200 {
            let stats: Vec<LevelStats<Ad>> = (0..3)
                .map(|_| {
                    let mut counts = vec![0.0f32; 16];
                    counts[0] = 50.0;
                    LevelStats {
                        counts: Tensor::from_floats(counts.as_slice(), &device),
                        sums: Tensor::<Ad, 2>::zeros([16, 8], &device),
                    }
                })
                .collect();
            model = model.apply_codebook_ema(&stats)?;
        }
        let host = |m: &NcmTokenizer<Ad>, k: usize| -> anyhow::Result<Vec<f64>> {
            Ok(m.codebook(k)?.into_data().iter::<f64>().collect())
        };
        let mut plain_rng = ChaCha12Rng::seed_from_u64(5);
        let mut from_rng = ChaCha12Rng::seed_from_u64(5);
        let (plain, plain_n) = model
            .clone()
            .restart_dead_codes(&q.pooled, &mut plain_rng)?;
        let (from, from_n) =
            model
                .clone()
                .restart_dead_codes_from(&q.pooled, None, &mut from_rng)?;
        assert_eq!(plain_n, vec![15, 15, 15]);
        assert_eq!(plain_n, from_n);
        assert!(plain_rng == from_rng);
        // Same picks: the codes agree up to the 1e-3 relative jitter (drawn
        // from the shared device RNG, so not compared bit for bit).
        for k in 0..3 {
            let (a, b) = (host(&plain, k)?, host(&from, k)?);
            let scale = a.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            let gap = a
                .iter()
                .zip(&b)
                .fold(0.0f64, |m, (x, y)| m.max((x - y).abs()));
            assert!(gap <= 1e-2 * scale, "level {k}: gap {gap} at scale {scale}");
        }
        // Targeted: every restarted code sits next to a row of sample 1.
        let mut rng = ChaCha12Rng::seed_from_u64(5);
        let (targeted, _) =
            model
                .clone()
                .restart_dead_codes_from(&q.pooled, Some(&[1usize][..]), &mut rng)?;
        let pooled = q.pooled[2].clone();
        let [b, len, d] = pooled.dims();
        let rows: Vec<f64> = pooled.into_data().iter::<f64>().collect();
        let code = host(&targeted, 2)?;
        for j in 1..16 {
            let row_of = |r: usize| -> f64 {
                (0..d)
                    .map(|i| (rows[r * d + i] - code[j * d + i]).powi(2))
                    .sum::<f64>()
            };
            let nearest = (0..b * len).min_by(|&x, &y| row_of(x).total_cmp(&row_of(y)));
            assert_eq!(
                nearest.context("expected nearest")? / len,
                1,
                "code {j} came from another sample"
            );
        }
        assert!(model
            .restart_dead_codes_from(&q.pooled, Some(&[][..]), &mut rng)
            .is_err());
        Ok(())
    }

    #[test]
    fn test_field_dro_step_matches_the_closed_form_and_wrong_steps_fail() -> anyhow::Result<()> {
        let real = field_dro_closed_form_residual(field_dro_step)?;
        assert!(real <= 1e-12, "closed-form residual {real}");
        assert!(field_dro_check()? <= 1e-12);
        let additive = field_dro_closed_form_residual(additive_field_step)?;
        assert!(additive > 1e-6, "additive step passed: {additive}");
        // Without the clip at 0, the field below its reference loses weight.
        fn unclipped(
            state: &mut FieldDroState,
            reference: &[Vec<f64>],
            eta: f64,
            smoothing: f64,
            rows: &[RowLoss],
        ) -> Result<()> {
            let fields = state.log_weights.len();
            for (e, x) in state
                .excess
                .iter_mut()
                .zip(field_excess(fields, reference, rows)?)
            {
                if let Some(x) = x {
                    *e = (1.0 - smoothing) * *e + smoothing * x;
                }
            }
            for (w, e) in state.log_weights.iter_mut().zip(&state.excess) {
                *w += eta * e;
            }
            normalise_log_weights(&mut state.log_weights)
        }
        let no_clip = field_dro_closed_form_residual(unclipped)?;
        assert!(no_clip > 1e-6, "unclipped step passed: {no_clip}");
        // Large excesses do not overflow: the update is in log space.
        let mut state = FieldDroState::uniform(2);
        let reference = vec![vec![0.0], vec![0.0]];
        let rows = [
            RowLoss {
                field: 0,
                cutoff: 1,
                ce: 900.0,
            },
            RowLoss {
                field: 1,
                cutoff: 1,
                ce: 0.0,
            },
        ];
        for _ in 0..50 {
            field_dro_step(&mut state, &reference, 1.0, 1.0, &rows)?;
        }
        let w = state.weights();
        assert!(w.iter().all(|v| v.is_finite()) && (w[0] - 1.0).abs() < 1e-12);
        assert_eq!(pick_field(&[0.25, 0.0, 0.75], 0.25), 2);
        assert_eq!(pick_field(&[0.25, 0.0, 0.75], 0.1), 0);
        // Rounding can leave u past the total: the last field with mass.
        assert_eq!(pick_field(&[0.5, 0.5, 0.0], 1.0), 1);
        Ok(())
    }

    #[test]
    fn test_field_dro_run_moves_weight_to_the_field_above_its_reference() -> anyhow::Result<()> {
        // Field "noise" is measured against a zero reference, so its excess
        // is positive at every step; field "flat" against an unreachable
        // high one (100 nats), so its clipped excess is exactly 0. Its
        // weight can then only fall relative to "noise".
        let device = Default::default();
        let dir = scratch("drorun")?;
        let bos = crate::tokenizer::Special::Bos.id();
        let eos = crate::tokenizer::Special::Eos.id();
        let mut flat = Vec::new();
        let mut noise = Vec::new();
        let mut state = 12345u64;
        for _ in 0..40 {
            flat.push(bos);
            noise.push(bos);
            for _ in 0..30 {
                flat.push(97);
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                noise.push(u16::try_from(state >> 56)?);
            }
            flat.push(eos);
            noise.push(eos);
        }
        let flat_path = dir.join("flat.corpus.bin");
        let noise_path = dir.join("noise.corpus.bin");
        TokenCorpus::write(&flat_path, &flat)?;
        TokenCorpus::write(&noise_path, &noise)?;
        let mut both = flat.clone();
        both.extend(&noise);
        let all = dir.join("all.corpus.bin");
        TokenCorpus::write(&all, &both)?;
        let flat_val = dir.join("flat.val.corpus.bin");
        let noise_val = dir.join("noise.val.corpus.bin");
        TokenCorpus::write(&flat_val, &flat)?;
        TokenCorpus::write(&noise_val, &noise)?;

        // A plain run is the reference source: its final evaluation is read
        // back per field by name.
        let mut plain = small_config(all.clone(), &dir.join("plain"))?;
        plain.val_corpora = vec![flat_val.clone(), noise_val.clone()];
        let base = train_tokenizer::<Ad>(&plain, None, &device, &mut |_| {})?;
        let names = vec!["flat".to_string(), "noise".to_string()];
        let levels = plain.tokenizer.schedule.levels();
        let reference = field_reference_from_checkpoint(
            base.checkpoint.as_ref().context("expected checkpoint")?,
            &names,
            levels,
        )?;
        let last = base.evals.last().context("expected a last item")?;
        assert_eq!(reference[1][0], last.sets[1].levels[0].recon_ce);
        assert!(field_reference_from_checkpoint(
            base.checkpoint.as_ref().context("expected checkpoint")?,
            &["missing".to_string()],
            levels
        )
        .is_err());

        let mut dro = small_config(all, &dir.join("dro"))?;
        dro.val_corpora = vec![flat_val, noise_val];
        dro.steps = 6;
        let mut field = FieldDroConfig::new(vec![
            FieldCorpus {
                name: "flat".into(),
                path: flat_path,
            },
            FieldCorpus {
                name: "noise".into(),
                path: noise_path,
            },
        ]);
        field.reference = Some(vec![vec![100.0; levels], vec![0.0; levels]]);
        field.reference_source = Some("fixed".into());
        dro.field_dro = Some(field);
        let report = train_tokenizer::<Ad>(&dro, None, &device, &mut |_| {})?;
        let summary = report.field_dro.clone().context("expected field dro")?;
        assert!((summary.weights.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!((summary.mixture.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert_eq!(
            summary.draws.iter().sum::<u64>(),
            u64::try_from(report.windows_seen)?
        );
        assert_eq!(summary.excess[0], 0.0);
        assert!(summary.excess[1] > 0.0);
        assert!(
            summary.weights[1] > summary.weights[0],
            "weights {:?}, excess {:?}",
            summary.weights,
            summary.excess
        );
        assert!(report.render().contains("field-DRO"));
        // The state resumes: the recorded weights come back.
        let (state, _) = final_state(&report)?;
        let extras: TokenizerExtras = serde_json::from_value(state["extras"].clone())?;
        let carried = extras.field_dro.context("expected field dro")?;
        assert_eq!(carried.weights(), summary.weights);
        // A config with a mis-shaped reference is refused.
        let mut bad = dro.clone();
        if let Some(f) = bad.field_dro.as_mut() {
            f.reference = Some(vec![vec![0.0; levels]]);
        }
        assert!(bad.validate().is_err());
        assert!(FieldCorpus::parse("cyber=/x/y.bin").is_ok());
        assert!(FieldCorpus::parse("/x/y.bin").is_err());
        std::fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn test_training_lowers_reconstruction_error() -> anyhow::Result<()> {
        let device = Default::default();
        let dir = scratch("learn")?;
        let corpus = write_corpus(&dir, "c.corpus.bin", 80)?;
        let mut config = small_config(corpus, &dir)?;
        config.steps = 40;
        config.out_dir = None;
        let report = train_tokenizer::<Ad>(&config, None, &device, &mut |_| {})?;
        let first = report.evals.first().context("expected a first item")?;
        let last = report.evals.last().context("expected a last item")?;
        let ce = |e: &EvalReport| {
            Ok::<_, anyhow::Error>(
                e.sets[0]
                    .levels
                    .last()
                    .context("expected a last item")?
                    .recon_ce,
            )
        };
        assert!(ce(last)? < ce(first)?, "CE {} -> {}", ce(first)?, ce(last)?);
        assert!(report.render().contains("codebook usage"));
        std::fs::remove_dir_all(dir)?;
        Ok(())
    }
    /// A per-level commitment weight moves only its own level's slice of the
    /// loss: the total changes by exactly (β' − β) · share_k · commitment,
    /// which is the identity `a_per_level_beta_moves_only_its_own_level` checks
    /// through the certificate suite — here, straight.
    #[test]
    fn a_per_level_beta_moves_only_its_own_level() -> anyhow::Result<()> {
        type Ad = burn_autodiff::Autodiff<burn_ndarray::NdArray<f32>>;
        let device = Default::default();
        let (model, tokens) = crate::ncm::tokenizer::micro_tokenizer::<Ad>(61, 3, &device)?;
        let config = model.config().clone();
        let levels = config.schedule.levels();
        let beta = config.commitment_beta;
        let cutoffs: Vec<usize> = vec![levels; 3];
        let steps = |overrides: Vec<f64>| -> anyhow::Result<LossParts> {
            let tokenizer = if overrides.is_empty() {
                model.clone()
            } else {
                model.with_level_commitment_beta(overrides)
            };
            let trainee = NcmTrainee {
                tokenizer,
                intent: None,
            };
            Ok(micro_step(&trainee, tokens.clone(), &cutoffs, 1.0, None)?.losses)
        };
        let baseline = steps(Vec::new())?;
        // The undecoupled term is the global one.
        let equal = steps(vec![beta; levels])?;
        assert!(
            (equal.commitment_weighted - beta * equal.commitment).abs() < 1e-9,
            "an all-equal β vector must reproduce the global commitment term"
        );
        assert!(
            (equal.total - baseline.total).abs() < 1e-9,
            "an all-equal β vector must not change the loss"
        );
        // Raising one level's β moves the loss by that level's slice.
        let bumped = beta + 0.75;
        let mut betas = vec![beta; levels];
        if let Some(first) = betas.first_mut() {
            *first = bumped;
        }
        let moved = steps(betas)?;
        // The shares of this batch's own quantization.
        let z = model.latents(tokens.clone())?;
        let q = model.quantize(z, None, false)?;
        let level_zero = q.commitment_shares.first().copied().unwrap_or(0.0);
        let predicted = (bumped - beta) * level_zero * equal.commitment;
        let observed = moved.total - equal.total;
        assert!(
            (observed - predicted).abs() < 1e-6,
            "the loss moved by {observed} but the prediction was {predicted}"
        );
        // Every other level's contribution is untouched, so raising *all* of
        // them by the same amount reproduces the global term again.
        let all_bumped = steps(vec![bumped; levels])?;
        assert!(
            (all_bumped.commitment_weighted - bumped * all_bumped.commitment).abs() < 1e-9,
            "raising every level's β by the same amount must scale, not reshape"
        );
        Ok(())
    }
}
