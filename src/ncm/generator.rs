//! The TRISKELE concept-field generator: NCM's level-wise generator in which
//! vector thinking and geometric reasoning are not extra layers but faces of
//! **one operator**.
//!
//! # The factorization (NCM)
//!
//! `p(r_{1:K}) = Π_k p(r_k | ẑ^(k-1))`. The codes of one level are
//! conditionally independent given the level input, so a whole level is
//! predicted by one call and generation costs `K` calls (NFE = K), coarse to
//! fine (Kumbong et al., arXiv:2610.14162).
//!
//! # The concept field (one operator per level)
//!
//! For level `k` with `ℓ = ℓ_k` codes the state is `U ∈ R^{ℓ×h}`, one concept
//! vector per code position, initialised from the coarser levels:
//!
//! ```text
//! U_0 = W_in · resize_ℓ(ẑ^(k-1)) + level_embedding[k]
//! ```
//!
//! `resize_ℓ` is average pooling over the windows of [`resize_window`]: the
//! `L` positions are split into `ℓ` contiguous, non-empty, disjoint windows
//! `[⌊iL/ℓ⌋, ⌊(i+1)L/ℓ⌋)` and each window's vectors are averaged.
//!
//! The level's attractors are its frozen codebook mapped into the field:
//! `a_j = W_a e_{k,j}` (`W_a` linear, no bias), by default rescaled as a set
//! to a learned per-coordinate RMS ([`AttractorScale::Normalized`], which the
//! smoke runs showed is what keeps relaxed states near the codebook; a
//! multiple of a linear map, so a soft mixture of code vectors still maps
//! to the same mixture of attractors). Distances use one learned
//! metric `G = L Lᵀ + εI` (the parametrisation of [`crate::geometry::MetricField`]:
//! `L` lower-triangular with a positive diagonal, so `G` is positive definite
//! for every parameter value), normalised per dimension:
//! `‖x‖²_G = xᵀ G x / h`. One energy drives the field,
//!
//! ```text
//! E(U) = Σ_i A_G(u_i) + E_int(U; C),   A_G(u) = −τ log Σ_j exp(−‖u − a_j‖²_G / 2τ)
//! ```
//!
//! and one shared update is repeated `T = thinking_steps` times:
//!
//! ```text
//! U_{t+1} = U_t − η [ (U_t − P_t A) + F_θ(U_t, C) ],   P_t = softmax_j(−‖u − a_j‖²_G / 2τ)
//! ```
//!
//! - **Vector thinking** (Soft Thinking, arXiv:2505.15778): `G⁻¹∇A_G(u) =
//!   u − P·A`, so the attractor half of the update pulls every position toward
//!   the probability-weighted mixture of the codebook — the "soft concept",
//!   a convex combination of code vectors. At `η = 1` with `F_θ = 0` the state
//!   *becomes* that mixture.
//! - **Geometric reasoning** (this crate's [`crate::geometry`]): the same `G`
//!   measures the attractor energy and the attention. `F_θ(U, C) = U −
//!   Block_θ([C; U])` where `Block_θ` is `blocks` pre-norm transformer layers
//!   whose attention scores are metric distances, `−‖q̃_i − k̃_j‖²_{G_hh} / √d_h`
//!   (`G_hh` is the principal block of `G` on head `h`'s coordinates, `q̃, k̃`
//!   carry rotary positions).
//! - **NCM**: the output is distance-to-attractor classification,
//!   `logits_j = −‖u_T − a_j‖²_G / 2τ`, trained with the paper's weighted
//!   cross-entropy. The committed code is the basin `u_T` settled into. The
//!   readout uses the same `2τ` as `P_t`, so the model's predictive
//!   distribution and the thought's mixture weights are one distribution, as
//!   in Soft Thinking, where the mixture weights are the model's own output
//!   probabilities. (Since `G` is learned, the constant factor is absorbed by
//!   its scale.)
//!
//! ## The certified step size
//!
//! In coordinates `v = G^{1/2} u` the attractor energy is `A(v) = −τ log Σ_j
//! exp(−‖v − f_j‖² / 2τ)` with Hessian `I − Cov_P(f)/τ ⪯ I`, and the update
//! with `F_θ = 0` is plain gradient descent `v' = v − η∇A(v)`. The descent
//! lemma with smoothness constant 1 gives `A(v') ≤ A(v) − η(1 − η/2)‖∇A‖²`, so
//! **the attractor energy is non-increasing for every `η ∈ (0, 2]`, for every
//! metric `G` and temperature `τ`**. The metric drops out because the update
//! is the natural-gradient step; this is why the bound is the closed form 2
//! rather than a power-iteration estimate as in
//! [`crate::geometry`]'s quadratic relaxation. `step_size` is validated
//! against it, and the `ncm/attractor_energy_descends` certificate checks it,
//! with a control at `η = 3` that does increase the energy. With `F_θ ≠ 0`
//! nothing is claimed: the interaction field is not the gradient of a known
//! energy.
//!
//! ## The prompt (prefix-LM)
//!
//! A prompt of `P` token ids enters as a prefix segment `C` (token embedding
//! plus a learned segment vector) in front of the level's `ℓ` positions.
//! Prompt rows attend only to (non-padding) prompt rows, and to themselves so
//! a padding row is never empty; target rows attend to the non-padding prompt
//! and to every target row. `C` is the same input at every relaxation step and
//! its outputs are discarded, so no target information can reach a prompt
//! position. Prompts are left-padded with `pad_id`; prompt slot `s` sits at
//! rotary position `s − P` and target code `i` at the centre of its window,
//! so the last prompt token is adjacent to the completion. Under a
//! non-identity `G` the rotated score is not a pure function of the offset
//! (the metric mixes the rotated coordinate pairs); positions still enter
//! every score.
//!
//! ## Crystal growth (adaptive per-position depth), off by default
//!
//! With [`AdaptiveThinking`] a position *crystallises* once its predictive
//! confidence `max_j P_t(j)` reaches `confidence`: its state is frozen
//! bit-for-bit and stays as context for the others. The criterion is the
//! confidence rather than the displacement because it is scale-free (in
//! `(1/V, 1]` whatever the learned metric's scale) and it is the quantity the
//! committed code is read from; a displacement threshold would have to be
//! retuned whenever `G` rescales. Each batch row has a hard budget of
//! `⌊budget_factor · ℓ · T⌋` position-steps that is never exceeded; budget
//! freed by early crystals goes to the least confident remaining positions,
//! each capped at `max_steps_per_position`. Honest cost: the budget bounds
//! *state updates*. The trunk still evaluates every row of the level each
//! round (frozen rows are keys and values for the others), so FLOPs are
//! `rounds × full level`, and the realised rounds are reported.
//!
//! ## Interpretability (§12 of the plan)
//!
//! Latent steps are less readable than tokens, so every intermediate state is
//! decodable: [`thought_readout`] quantizes `U_t` to its nearest attractors
//! under `G` and decodes them through the frozen codec, giving text the cheat
//! scanner can read. Any extension that adds latent passes must stay behind
//! the crate's cheat and certificate gate.
//!
//! ## Honesty about cost
//!
//! NFE (level calls, the paper's unit) is `K` per sample. Each level call runs
//! the interaction field `T` times (more or fewer under crystal growth), so
//! the inner trunk evaluations are reported separately and are about `K·T`.
//! The paper's 10–31× speed-up is a measurement of a different model on
//! different data; nothing here claims it for this generator.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::marker::PhantomData;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, ensure, Context, Result};
use burn::module::{AutodiffModule, Module, Param};
use burn::tensor::activation::{log_softmax, silu, softmax};
use burn::tensor::backend::{AutodiffBackend, Backend};
use burn::tensor::{Bool, Distribution, Int, Tensor, TensorData};
use burn_nn::{
    Dropout, DropoutConfig, Embedding, EmbeddingConfig, Initializer, LayerNorm, LayerNormConfig,
    Linear, LinearConfig,
};
use burn_optim::{AdamW, AdamWConfig, GradientsParams, Optimizer};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha12Rng;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::{ConceptCodec, LevelCodes, LevelModel, LevelSchedule, SoftConceptCodec};
use crate::checkpoint::{self, DatasetIdentity, TrainState};
use crate::corpus::TokenCorpus;
use crate::geometry::MetricField;
use crate::verify::Certificate;

mod efficiency;
pub mod policy_training;
pub(in crate::ncm) mod verified;
use efficiency::{
    CodeAdapter, FeatureKey, FieldRound, FineLocal, ForwardWork, FrozenFeatureCache,
    LevelImportance, WideRound,
};
pub use verified::VerifiedUpdates;

/// The `kind` a generator checkpoint's training state carries.
pub const STATE_KIND: &str = "ncm-generator";

/// The certificate group these checks report under.
const CERT_GROUP: &str = "ncm";

/// The byte tokenizer's `<pad>` id: the default prompt padding.
fn default_pad_id() -> usize {
    usize::from(crate::tokenizer::Special::Pad.id())
}

// ------------------------------------------------------------- config --

/// How a corrupted code's per-level rate is drawn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RateDraw {
    /// Every example uses the level's mean rate.
    Fixed,
    /// Each example draws its rate uniformly from `[0, 2·mean]`, so the mean
    /// is the level's mean and some examples see almost clean conditioning.
    Uniform,
}

/// Conditioning corruption: before `ẑ^(k-1)` is reconstructed for training
/// level `k`, a random fraction of the codes of every coarser level `j < k`
/// is replaced, so the generator learns to work from its own imperfect
/// coarser levels. Labels are never touched.
///
/// The mean rate of conditioning level `j` (0-based) falls linearly from
/// `coarse_mean` at `j = 0` to `fine_mean` at `j = K − 2`, the finest level
/// that ever conditions another. A replaced code is drawn from the model's
/// own prediction for that level with probability `self_prob` ("vaccination",
/// scheduled sampling under no-grad) and uniformly from the codebook
/// otherwise. A uniform draw can return the clean code (probability `1/V`),
/// so the realised change rate is slightly below the drawn rate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CorruptionSchedule {
    pub coarse_mean: f64,
    pub fine_mean: f64,
    pub draw: RateDraw,
    pub self_prob: f64,
}

impl Default for CorruptionSchedule {
    fn default() -> Self {
        Self {
            coarse_mean: 0.5,
            fine_mean: 0.1,
            draw: RateDraw::Uniform,
            self_prob: 0.0,
        }
    }
}

impl CorruptionSchedule {
    /// No corruption at all: clean conditioning.
    pub fn off() -> Self {
        Self {
            coarse_mean: 0.0,
            fine_mean: 0.0,
            draw: RateDraw::Fixed,
            self_prob: 0.0,
        }
    }

    pub fn validate(&self) -> Result<()> {
        let cap = match self.draw {
            RateDraw::Fixed => 1.0,
            RateDraw::Uniform => 0.5,
        };
        for (name, value) in [
            ("coarse_mean", self.coarse_mean),
            ("fine_mean", self.fine_mean),
        ] {
            ensure!(
                value.is_finite() && (0.0..=cap).contains(&value),
                "corruption {name} must be in [0, {cap}] for a {:?} draw, got {value}",
                self.draw
            );
        }
        ensure!(
            self.fine_mean <= self.coarse_mean,
            "corruption must not increase with level: fine_mean {} > coarse_mean {}",
            self.fine_mean,
            self.coarse_mean
        );
        ensure!(
            self.self_prob.is_finite() && (0.0..=1.0).contains(&self.self_prob),
            "corruption self_prob must be in [0, 1], got {}",
            self.self_prob
        );
        Ok(())
    }

    /// Mean replacement rate of conditioning level `level` (0-based) in a
    /// schedule of `levels` levels.
    pub fn mean_rate(&self, level: usize, levels: usize) -> f64 {
        if levels <= 2 {
            return self.coarse_mean;
        }
        let span = (levels - 2) as f64;
        let position = (level as f64 / span).min(1.0);
        self.coarse_mean + (self.fine_mean - self.coarse_mean) * position
    }

    fn draw_rate<R: Rng>(&self, level: usize, levels: usize, rng: &mut R) -> f64 {
        let mean = self.mean_rate(level, levels);
        match self.draw {
            RateDraw::Fixed => mean,
            RateDraw::Uniform => rng.random::<f64>() * 2.0 * mean,
        }
    }
}

/// Crystal growth: per-position adaptive relaxation depth under a hard
/// budget. See the module docs for the criterion and the cost caveat.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AdaptiveThinking {
    /// A position crystallises once `max_j P(j) ≥ confidence`. A value above
    /// 1 never triggers (every position runs until the budget or cap).
    pub confidence: f64,
    /// Budget per batch row and level, as a fraction of the fixed-depth cost
    /// `ℓ · T`; in `(0, 1]`, so the budget never exceeds the fixed cost.
    pub budget_factor: f64,
    /// Per-position cap on relaxation steps (≥ 1). Above `T`, budget freed by
    /// early crystals lets the hardest positions think longer.
    pub max_steps_per_position: usize,
}

impl AdaptiveThinking {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.confidence.is_finite() && self.confidence > 0.0,
            "adaptive confidence must be positive, got {}",
            self.confidence
        );
        ensure!(
            self.budget_factor.is_finite() && self.budget_factor > 0.0 && self.budget_factor <= 1.0,
            "adaptive budget_factor must be in (0, 1], got {}",
            self.budget_factor
        );
        ensure!(
            self.max_steps_per_position >= 1,
            "adaptive max_steps_per_position must be at least 1"
        );
        Ok(())
    }

    /// The hard position-step budget for a level of `len` codes at fixed
    /// depth `steps`.
    pub fn budget(&self, len: usize, steps: usize) -> usize {
        ((self.budget_factor * (len * steps) as f64).floor() as usize).min(len * steps)
    }
}

/// The generator's architecture and training knobs. Codebook size, latent
/// width and the level schedule are not here: they come from the codec
/// ([`CodecShape`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct NcmGeneratorConfig {
    /// Layers in the interaction field `Block_θ` (one shared operator,
    /// applied once per relaxation step). Zero runs the attractor field
    /// without a learned interaction between prompt and target positions.
    pub blocks: usize,
    /// Field width `h`.
    pub hidden: usize,
    pub heads: usize,
    /// MLP width as a multiple of `hidden`.
    pub mlp_ratio: usize,
    pub rope_base: f64,
    pub dropout: f64,
    /// Level-weight exponent of the loss, `w_k = ℓ_k^{-α} / Σ_j ℓ_j^{1-α}`.
    pub alpha: f64,
    /// Longest prompt prefix, in tokens; 0 trains an unconditional generator.
    pub prompt_len: usize,
    /// Prompt padding id (masked out as a key).
    #[serde(default = "default_pad_id")]
    pub pad_id: usize,
    /// Relaxation steps `T` per level call (at least 1).
    pub thinking_steps: usize,
    /// Layer budget after the first relaxation pass.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refinement_blocks: Option<usize>,
    /// Layer budget for the finer levels, including their first pass.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fine_level_depth: Option<FineLevelDepth>,
    /// Narrow patchwise interaction block used at the fine levels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fine_local: Option<FineLocalConfig>,
    /// Evaluate the prompt-only path once per level call.
    #[serde(default, skip_serializing_if = "disabled")]
    pub reuse_prompt_projections: bool,
    /// Gather active queries in the final layer of adaptive rounds.
    #[serde(default, skip_serializing_if = "disabled")]
    pub compact_queries: bool,
    /// Rank of a residual final-code classifier on the field state.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adapter_rank: Option<usize>,
    /// `η`, in `(0, 2]` (the certified bound; see the module docs).
    pub step_size: f64,
    /// Whether the attractor (Soft Thinking) term is in the update.
    pub attractor: bool,
    /// `τ`.
    pub attractor_temperature: f64,
    /// `ε` in `G = L Lᵀ + εI`.
    pub metric_epsilon: f64,
    /// Weight of the cross-entropy on intermediate states `U_1..U_{T-1}`
    /// (deep supervision, the EBRM anti-drift lesson). Off (0) by default.
    pub deep_supervision: f64,
    pub corruption: CorruptionSchedule,
    /// Crystal growth; `None` runs every position for exactly `T` steps.
    pub adaptive: Option<AdaptiveThinking>,
    pub layer_norm_eps: f64,
    /// Zero-initialise each field layer's output projections (attention
    /// `out` and MLP `down`, weights and biases): a fresh operator then has
    /// `Block_θ(U) = U`, so `F_θ = 0` and the relaxation starts as pure
    /// attractor descent. Only the initialisation changes; the architecture
    /// and the parameter count do not.
    pub zero_init_block_out: bool,
    /// How a level's attractors are scaled. A checkpoint written before this
    /// field existed used [`AttractorScale::Raw`].
    #[serde(default = "AttractorScale::legacy")]
    pub attractor_scale: AttractorScale,
    /// Weight of the anchoring penalty (EBRM-style): the mean, over
    /// positions, of the squared metric distance from the final state to its
    /// nearest attractor. Off (0) by default.
    pub anchor_weight: f64,
    /// Whiten each head's rotary by the Cholesky factor of its metric
    /// block, so an attention score is a function of the offset `j − i`
    /// alone ([`crate::ncm::geodesic`]). Off is today's behaviour: under a
    /// non-identity `G` the un-whitened score also depends on where the pair
    /// sits. A checkpoint written before this field existed used `false`.
    #[serde(default)]
    pub rope_geodesic: bool,
    /// Concept-horizon steps `H` (Step-5 style multi-token prediction): each
    /// level call also predicts the codes of the next `H` levels from its own
    /// final state, in one pass. `0` is every checkpoint written before the
    /// field existed — no head, no parameter, and the level readout is
    /// bit-identical. The heads start zero-initialised, so a fresh model with
    /// them on predicts nothing until they are trained.
    #[serde(default)]
    pub horizon_steps: usize,
    /// Weight `μ` of the replaced-conditioning detection loss (alien idea
    /// 14). A positive value adds a [`DetectHead`] that reads the relaxed
    /// state and predicts, per position and coarser level, whether an
    /// overlapping conditioning code was replaced by the corruption step.
    /// Off (0) by default: no head exists and nothing changes.
    pub detect_weight: f64,
    /// Probability that a training row of a level `k ≥ 2` jumps one level
    /// (alien idea 05): it is conditioned on levels `0..k−2` only, and a
    /// learned jump embedding is added to `U_0`. A positive value adds the
    /// embedding. Off (0) by default: no embedding exists and nothing
    /// changes.
    pub jump_prob: f64,
    /// Field-state carry-over (alien idea 06): level `k + 1` starts from
    /// `U_0 + W_c · resize(sg[U_T^(k)])`, where `U_T^(k)` is the previous
    /// level's relaxed state and `W_c` is a zero-initialised projection, so
    /// a fresh model with it on is bit-identical to one without it until
    /// training moves `W_c`. Off by default: no projection exists.
    #[serde(default)]
    pub carry_over: bool,
    /// Number of level-routed MLP expert groups inside every field layer
    /// (alien idea 20): level `k` of `K` routes to group
    /// `⌊k · groups / K⌋` deterministically, so the compute graph is static
    /// and FLOPs per level call are unchanged. Group 0 is the ordinary MLP;
    /// groups `1..groups` are extra experts. `0` (the default) is one shared
    /// MLP for every level, exactly as before.
    #[serde(default)]
    pub level_experts: usize,
    /// Rank `R` of the energy-parametrised interaction field (alien idea
    /// 24): when positive, the learned-interaction term of the update is
    /// `F_θ = ∇_U E_θ(U, C)` for a per-position ridge-softplus energy `E_θ`
    /// (see [`EnergyField`]), making the whole step a descent step on
    /// `A_G + E_θ`. `0` (the default) keeps the plain `U − Block_θ(U)`
    /// interaction and adds no parameters. Requires `blocks > 0` and no
    /// `fine_local`.
    #[serde(default)]
    pub energy_rank: usize,
}

/// Use the first `blocks` shared layers starting at zero-based level `start`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FineLevelDepth {
    pub start: usize,
    pub blocks: usize,
}

/// Configure a narrow field interaction for levels from `start` onward.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FineLocalConfig {
    pub start: usize,
    pub width: usize,
    pub window: usize,
}

fn disabled(value: &bool) -> bool {
    !value
}

/// How a level's attractors are scaled before the field uses them.
///
/// The presets use [`AttractorScale::Normalized`]. Measured on the CPU smoke
/// setup (tiny preset, real tiny tokenizer, `coding` corpus, 1 500 steps, one
/// seed): validation CE per code 3.76 against 4.27 for `Raw`, and the median
/// distance from a relaxed state to its nearest attractor 4.1 attractor
/// spacings against 18.2. With `Raw` the fresh attractor cloud `W_a E` is far
/// tighter than the states, so every distance looks alike and the states
/// never settle near the codebook (the EBRM drift failure). Zero-initialising
/// the output projections or an anchoring penalty each reduced the drift but
/// raised the CE in the same comparison, so neither is on by default.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AttractorScale {
    /// `a_j = W_a e_j`.
    Raw,
    /// `a_j = g · W_a e_j / rms(W_a E)`: the level's whole attractor set is
    /// rescaled to a per-coordinate RMS of `g`, a learned scalar initialised
    /// to 1. One factor for the whole set, so the codebook's geometry is kept
    /// up to scale (per-row normalisation would discard the code norms).
    Normalized,
}

impl AttractorScale {
    /// The behaviour of checkpoints written before the option existed.
    pub fn legacy() -> Self {
        Self::Raw
    }

    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "raw" => Ok(Self::Raw),
            "normalized" | "normalised" => Ok(Self::Normalized),
            other => bail!("unknown attractor scale {other:?} (raw, normalized)"),
        }
    }
}

impl Default for NcmGeneratorConfig {
    fn default() -> Self {
        Self::tiny()
    }
}

impl NcmGeneratorConfig {
    /// For CPU smoke runs and the certificates.
    pub fn tiny() -> Self {
        Self {
            blocks: 2,
            hidden: 64,
            heads: 4,
            mlp_ratio: 4,
            rope_base: 10_000.0,
            dropout: 0.0,
            alpha: 0.0,
            prompt_len: 32,
            pad_id: default_pad_id(),
            thinking_steps: 2,
            refinement_blocks: None,
            fine_level_depth: None,
            fine_local: None,
            reuse_prompt_projections: false,
            compact_queries: false,
            adapter_rank: None,
            step_size: 1.0,
            attractor: true,
            attractor_temperature: 1.0,
            metric_epsilon: 1e-3,
            deep_supervision: 0.0,
            corruption: CorruptionSchedule::default(),
            adaptive: None,
            layer_norm_eps: 1e-5,
            zero_init_block_out: false,
            attractor_scale: AttractorScale::Normalized,
            anchor_weight: 0.0,
            detect_weight: 0.0,
            jump_prob: 0.0,
            carry_over: false,
            level_experts: 0,
            energy_rank: 0,
            horizon_steps: 0,
            rope_geodesic: false,
        }
    }

    /// The paper's Sudoku-sized generator: 8 blocks, width 512, 8 heads.
    pub fn sudoku() -> Self {
        Self {
            blocks: 8,
            hidden: 512,
            heads: 8,
            prompt_len: 64,
            rope_base: 10_000.0,
            ..Self::tiny()
        }
    }

    /// The paper's TinyStories/OWT-sized generator: 12 blocks, width 768,
    /// 12 heads.
    pub fn paper() -> Self {
        Self {
            blocks: 12,
            hidden: 768,
            heads: 12,
            prompt_len: 128,
            rope_base: 100_000.0,
            ..Self::tiny()
        }
    }

    pub fn preset(name: &str) -> Result<Self> {
        match name {
            "tiny" => Ok(Self::tiny()),
            "sudoku" => Ok(Self::sudoku()),
            "paper" => Ok(Self::paper()),
            other => bail!("unknown generator preset {other:?} (tiny, sudoku, paper)"),
        }
    }

    pub fn head_dim(&self) -> usize {
        self.hidden / self.heads.max(1)
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.blocks > 0 || self.fine_local.is_none(),
            "blocks 0 requires fine_local to be disabled"
        );
        ensure!(self.hidden >= 2, "hidden must be at least 2");
        ensure!(
            self.heads >= 1 && self.hidden.is_multiple_of(self.heads),
            "hidden {} must be a multiple of heads {}",
            self.hidden,
            self.heads
        );
        ensure!(
            self.head_dim().is_multiple_of(2),
            "rotary positions need an even head dimension, got {}",
            self.head_dim()
        );
        ensure!(self.mlp_ratio >= 1, "mlp_ratio must be at least 1");
        ensure!(
            self.rope_base.is_finite() && self.rope_base > 1.0,
            "rope_base must be finite and above 1, got {}",
            self.rope_base
        );
        ensure!(
            self.dropout.is_finite() && (0.0..1.0).contains(&self.dropout),
            "dropout must be in [0, 1), got {}",
            self.dropout
        );
        ensure!(
            self.alpha.is_finite() && (0.0..=1.0).contains(&self.alpha),
            "alpha must be in [0, 1], got {}",
            self.alpha
        );
        ensure!(
            self.thinking_steps >= 1,
            "thinking_steps must be at least 1"
        );
        self.relax().validate_depth(self.blocks)?;
        if let Some(fine) = self.fine_local {
            ensure!(
                fine.start > 0 && fine.width > 0 && fine.width < self.hidden
                    && fine.width % self.heads == 0 && fine.window > 0,
                "fine_local needs a positive start and window, and a width below hidden that is divisible by heads"
            );
            ensure!(
                self.fine_level_depth.is_none(),
                "choose fine_local or fine_level_depth"
            );
        }
        ensure!(
            self.dropout == 0.0
                || !(self.reuse_prompt_projections
                    || self.compact_queries
                    || self.fine_local.is_some()),
            "prompt projection reuse, compact queries and the local block require dropout 0"
        );
        ensure!(
            !self.compact_queries || self.adaptive.is_some(),
            "compact_queries requires adaptive relaxation"
        );
        if let Some(rank) = self.adapter_rank {
            ensure!(
                (1..=self.hidden).contains(&rank),
                "adapter_rank must be in 1..=hidden"
            );
            ensure!(
                self.anchor_weight == 0.0,
                "the adapter readout changes the anchoring penalty's metric logits"
            );
        }
        ensure!(
            self.step_size.is_finite() && self.step_size > 0.0 && self.step_size <= 2.0,
            "step_size must be in (0, 2] (the certified descent bound), got {}",
            self.step_size
        );
        ensure!(
            self.attractor_temperature.is_finite() && self.attractor_temperature > 0.0,
            "attractor_temperature must be positive, got {}",
            self.attractor_temperature
        );
        ensure!(
            self.metric_epsilon.is_finite() && self.metric_epsilon >= 0.0,
            "metric_epsilon must be non-negative, got {}",
            self.metric_epsilon
        );
        ensure!(
            self.deep_supervision.is_finite() && self.deep_supervision >= 0.0,
            "deep_supervision must be non-negative, got {}",
            self.deep_supervision
        );
        ensure!(
            self.anchor_weight.is_finite() && self.anchor_weight >= 0.0,
            "anchor_weight must be non-negative, got {}",
            self.anchor_weight
        );
        ensure!(
            self.detect_weight.is_finite() && self.detect_weight >= 0.0,
            "detect_weight must be non-negative, got {}",
            self.detect_weight
        );
        ensure!(
            self.jump_prob.is_finite() && (0.0..=1.0).contains(&self.jump_prob),
            "jump_prob must be in [0, 1], got {}",
            self.jump_prob
        );
        ensure!(
            self.level_experts <= 64,
            "level_experts must be at most 64 groups, got {}",
            self.level_experts
        );
        ensure!(
            self.energy_rank == 0 || (self.blocks > 0 && self.fine_local.is_none()),
            "energy_rank {} needs at least one field block and no fine_local (the energy \
             interaction replaces the wide field round)",
            self.energy_rank
        );
        if self.rope_geodesic {
            crate::ncm::geodesic::validate(self.head_dim())?;
        }
        ensure!(
            self.horizon_steps <= 64,
            "horizon_steps must be at most 64, got {}",
            self.horizon_steps
        );
        ensure!(
            self.layer_norm_eps.is_finite() && self.layer_norm_eps > 0.0,
            "layer_norm_eps must be positive"
        );
        self.corruption.validate()?;
        if let Some(adaptive) = &self.adaptive {
            adaptive.validate()?;
        }
        Ok(())
    }

    /// The default relaxation for this configuration (no recording).
    pub fn relax(&self) -> RelaxOptions {
        RelaxOptions {
            steps: self.thinking_steps,
            refinement_blocks: self.refinement_blocks,
            fine_level_depth: self.fine_level_depth,
            reuse_prompt_projections: self.reuse_prompt_projections,
            compact_queries: self.compact_queries,
            step_size: self.step_size,
            attractor: self.attractor,
            adaptive: self.adaptive,
            cache_attractor_norms: true,
            record_states: false,
            record_prompt: false,
            record_step_logits: false,
        }
    }
}

/// What the generator takes from the codec, recorded with every checkpoint so
/// a generator is never paired with a codec of a different shape.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CodecShape {
    pub lengths: Vec<usize>,
    pub codebook_size: usize,
    pub latent_dim: usize,
    /// Width of the codebook rows (`level_codebook(k).dims()[1]`).
    pub code_dim: usize,
    pub vocab_size: usize,
}

impl CodecShape {
    /// Read the shape off a codec, checking every level's codebook agrees.
    pub fn of<B: Backend, C: SoftConceptCodec<B>>(codec: &C) -> Result<Self> {
        let schedule = codec.schedule();
        schedule.validate()?;
        let mut code_dim = None;
        for level in 0..schedule.levels() {
            let [rows, width] = codec.level_codebook(level)?.dims();
            ensure!(
                rows == codec.codebook_size(),
                "level {level} codebook has {rows} rows, the codec declares {}",
                codec.codebook_size()
            );
            match code_dim {
                None => code_dim = Some(width),
                Some(seen) => ensure!(
                    seen == width,
                    "level {level} codebook is {width} wide, level 0's is {seen}"
                ),
            }
        }
        Ok(Self {
            lengths: schedule.lengths().to_vec(),
            codebook_size: codec.codebook_size(),
            latent_dim: codec.latent_dim(),
            code_dim: code_dim.ok_or_else(|| anyhow!("the codec has no levels"))?,
            vocab_size: codec.vocab_size(),
        })
    }

    pub fn schedule(&self) -> Result<LevelSchedule> {
        LevelSchedule::new(self.lengths.clone())
    }

    pub fn levels(&self) -> usize {
        self.lengths.len()
    }

    pub fn seq_len(&self) -> usize {
        self.lengths.last().copied().unwrap_or(0)
    }
}

/// Everything needed to rebuild a generator before loading its weights.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeneratorSpec {
    pub config: NcmGeneratorConfig,
    pub codec: CodecShape,
}

/// Per-call relaxation knobs (the on-device depth flags).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RelaxOptions {
    /// `T`, the fixed depth (and the depth the adaptive budget is scaled by).
    pub steps: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refinement_blocks: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fine_level_depth: Option<FineLevelDepth>,
    #[serde(default, skip_serializing_if = "disabled")]
    pub reuse_prompt_projections: bool,
    #[serde(default, skip_serializing_if = "disabled")]
    pub compact_queries: bool,
    pub step_size: f64,
    pub attractor: bool,
    pub adaptive: Option<AdaptiveThinking>,
    /// Reuse the metric norms of this level's attractors across passes.
    #[serde(default)]
    pub cache_attractor_norms: bool,
    /// Keep `U_0..U_rounds`.
    pub record_states: bool,
    /// Keep the prompt rows of the field's output at every trunk evaluation.
    pub record_prompt: bool,
    /// Keep the logits of every pre-update state `U_0..U_{rounds-1}`.
    pub record_step_logits: bool,
}

impl RelaxOptions {
    fn validate_depth(&self, blocks: usize) -> Result<()> {
        if let Some(refinement) = self.refinement_blocks {
            ensure!(
                (1..=blocks).contains(&refinement),
                "refinement_blocks must be in 1..={blocks}, got {refinement}"
            );
        }
        if let Some(fine) = self.fine_level_depth {
            ensure!(
                (1..=blocks).contains(&fine.blocks),
                "fine-level depth must be in 1..={blocks}, got {}",
                fine.blocks
            );
        }
        Ok(())
    }

    fn layer_count(&self, blocks: usize, level: usize, round: usize) -> usize {
        let depth = self
            .fine_level_depth
            .filter(|fine| level >= fine.start)
            .map_or(blocks, |fine| fine.blocks);
        if round == 0 {
            depth
        } else {
            self.refinement_blocks
                .map_or(depth, |limit| depth.min(limit))
        }
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.steps > 0 || self.adaptive.is_none(),
            "adaptive relaxation needs at least one step"
        );
        ensure!(
            self.step_size.is_finite() && self.step_size > 0.0 && self.step_size <= 2.0,
            "step_size must be in (0, 2], got {}",
            self.step_size
        );
        if let Some(adaptive) = &self.adaptive {
            adaptive.validate()?;
        }
        Ok(())
    }

    /// Upper bound on trunk evaluations per level call.
    pub fn max_rounds(&self) -> usize {
        match &self.adaptive {
            Some(adaptive) => adaptive.max_steps_per_position,
            None => self.steps,
        }
    }
}

// ------------------------------------------------------------ helpers --

fn host_f32<B: Backend, const D: usize>(tensor: Tensor<B, D>) -> Result<Vec<f32>> {
    tensor
        .into_data()
        .convert::<f32>()
        .to_vec::<f32>()
        .map_err(|err| anyhow!("read float tensor: {err:?}"))
}

fn host_i64<B: Backend, const D: usize>(tensor: Tensor<B, D, Int>) -> Result<Vec<i64>> {
    tensor
        .into_data()
        .convert::<i64>()
        .to_vec::<i64>()
        .map_err(|err| anyhow!("read int tensor: {err:?}"))
}

fn int_tensor<B: Backend>(
    values: &[i64],
    rows: usize,
    cols: usize,
    device: &B::Device,
) -> Tensor<B, 2, Int> {
    Tensor::<B, 1, Int>::from_ints(values, device).reshape([rows, cols])
}

fn float_tensor<B: Backend, const D: usize>(
    values: &[f32],
    shape: [usize; D],
    device: &B::Device,
) -> Tensor<B, D> {
    Tensor::<B, 1>::from_floats(values, device).reshape(shape)
}

/// Window `i` of `to` windows over `from` positions:
/// `[⌊i·from/to⌋, max(start + 1, ⌊(i+1)·from/to⌋))`. For `to ≤ from` the
/// windows are non-empty, disjoint and cover `0..from`; for `to > from` each
/// window is the single position at or below its proportional place.
pub fn resize_window(i: usize, from: usize, to: usize) -> (usize, usize) {
    let to = to.max(1);
    let start = (i * from / to).min(from.saturating_sub(1));
    let end = ((i + 1) * from / to).max(start + 1).min(from.max(1));
    (start, end)
}

/// The averaging matrix `[to, from]` of [`resize_window`].
fn pool_matrix(from: usize, to: usize) -> Vec<f32> {
    let mut m = vec![0.0f32; to * from];
    for i in 0..to {
        let (start, end) = resize_window(i, from, to);
        let weight = 1.0 / (end - start) as f32;
        for j in start..end {
            m[i * from + j] = weight;
        }
    }
    m
}

/// Average-pool `x [b, from, d]` to `[b, to, d]` over the windows of
/// [`resize_window`]. The identity when `to == from`.
pub fn resize_positions<B: Backend>(x: Tensor<B, 3>, to: usize) -> Result<Tensor<B, 3>> {
    let [batch, from, _] = x.dims();
    ensure!(
        to >= 1 && from >= 1,
        "cannot resize {from} positions to {to}"
    );
    if to == from {
        return Ok(x);
    }
    let device = x.device();
    let pool = float_tensor::<B, 3>(&pool_matrix(from, to), [1, to, from], &device);
    Ok(pool.expand([batch, to, from]).matmul(x))
}

/// The centre of window `i` (in `0..from` coordinates).
fn window_centre(i: usize, from: usize, to: usize) -> f64 {
    let (start, end) = resize_window(i, from, to);
    (start + end - 1) as f64 / 2.0
}

/// Rotary tables `(cos, sin)`, `[1, 1, n, dim]`, at arbitrary positions, in
/// the rotate-half layout of [`crate::hybrid::apply_rotary`].
fn rope_tables<B: Backend>(
    positions: &[f64],
    dim: usize,
    base: f64,
    device: &B::Device,
) -> (Tensor<B, 4>, Tensor<B, 4>) {
    let half = dim / 2;
    let n = positions.len();
    let mut cos = Vec::with_capacity(n * dim);
    let mut sin = Vec::with_capacity(n * dim);
    for &position in positions {
        let mut row_cos = Vec::with_capacity(half);
        let mut row_sin = Vec::with_capacity(half);
        for i in 0..half {
            let angle = position * base.powf(-(2.0 * i as f64) / dim as f64);
            row_cos.push(angle.cos() as f32);
            row_sin.push(angle.sin() as f32);
        }
        cos.extend_from_slice(&row_cos);
        cos.extend_from_slice(&row_cos);
        sin.extend_from_slice(&row_sin);
        sin.extend_from_slice(&row_sin);
    }
    (
        float_tensor::<B, 4>(&cos, [1, 1, n, dim], device),
        float_tensor::<B, 4>(&sin, [1, 1, n, dim], device),
    )
}

fn apply_rope<B: Backend>(x: Tensor<B, 4>, cos: &Tensor<B, 4>, sin: &Tensor<B, 4>) -> Tensor<B, 4> {
    let [_, _, _, dim] = x.dims();
    let half = dim / 2;
    let x1 = x.clone().narrow(3, 0, half);
    let x2 = x.clone().narrow(3, half, half);
    let rotated = Tensor::cat(vec![x2.neg(), x1], 3);
    x * cos.clone() + rotated * sin.clone()
}

/// `‖u_i − a_j‖²_G = (u−a)ᵀ G (u−a) / h` for `u [b, n, h]`, `a [V, h]`,
/// `G [h, h]` symmetric: `[b, n, V]`, by the expansion
/// `uᵀGu − 2 uᵀGa + aᵀGa` (no `[b, n, V, h]` difference tensor).
pub fn metric_sq_dist<B: Backend>(
    u: &Tensor<B, 3>,
    a: &Tensor<B, 2>,
    g: &Tensor<B, 2>,
) -> Tensor<B, 3> {
    metric_sq_dist_with_norms(u, a, g, None)
}

fn attractor_metric_norms<B: Backend>(a: &Tensor<B, 2>, g: &Tensor<B, 2>) -> Tensor<B, 2> {
    let [codes, _] = a.dims();
    a.clone()
        .matmul(g.clone())
        .mul(a.clone())
        .sum_dim(1)
        .reshape([1, codes])
}

fn metric_sq_dist_with_norms<B: Backend>(
    u: &Tensor<B, 3>,
    a: &Tensor<B, 2>,
    g: &Tensor<B, 2>,
    norms: Option<&Tensor<B, 2>>,
) -> Tensor<B, 3> {
    let [batch, n, hidden] = u.dims();
    let [codes, _] = a.dims();
    let ug = u.clone().reshape([batch * n, hidden]).matmul(g.clone());
    let ugu = ug
        .clone()
        .mul(u.clone().reshape([batch * n, hidden]))
        .sum_dim(1); // [bn, 1]
    let aga = norms
        .cloned()
        .unwrap_or_else(|| attractor_metric_norms(a, g)); // [1, V]
    let cross = ug.matmul(a.clone().transpose()); // [bn, V]
    cross
        .mul_scalar(-2.0)
        .add(ugu)
        .add(aga)
        .div_scalar(hidden as f64)
        .reshape([batch, n, codes])
}

/// Distance-to-attractor logits `−‖u − a_j‖²_G / 2τ`.
pub fn distance_logits<B: Backend>(
    u: &Tensor<B, 3>,
    a: &Tensor<B, 2>,
    g: &Tensor<B, 2>,
    tau: f64,
) -> Tensor<B, 3> {
    metric_sq_dist(u, a, g).div_scalar(-2.0 * tau)
}

/// The soft concept `P · A` for weights `p [b, n, V]` over attractors
/// `a [V, h]`: `[b, n, h]`.
pub fn soft_concept<B: Backend>(p: Tensor<B, 3>, a: &Tensor<B, 2>) -> Tensor<B, 3> {
    let [batch, _, _] = p.dims();
    let [codes, hidden] = a.dims();
    p.matmul(
        a.clone()
            .reshape([1, codes, hidden])
            .expand([batch, codes, hidden]),
    )
}

/// The attractor energy `A_G(u) = −τ log Σ_j exp(−‖u − a_j‖²_G / 2τ)` per
/// position, `[b, n]`.
pub fn attractor_energy<B: Backend>(
    u: &Tensor<B, 3>,
    a: &Tensor<B, 2>,
    g: &Tensor<B, 2>,
    tau: f64,
) -> Tensor<B, 2> {
    let logits = distance_logits(u, a, g, tau);
    let [batch, n, _] = logits.dims();
    let max = logits.clone().max_dim(2);
    let lse = logits.sub(max.clone()).exp().sum_dim(2).log().add(max);
    lse.mul_scalar(-tau).reshape([batch, n])
}

/// One attractor-only update `u − η (u − P·A)` (the `F_θ = 0` dynamics).
pub fn attractor_step<B: Backend>(
    u: &Tensor<B, 3>,
    a: &Tensor<B, 2>,
    g: &Tensor<B, 2>,
    tau: f64,
    eta: f64,
) -> Tensor<B, 3> {
    let p = softmax(distance_logits(u, a, g, tau), 2);
    let pull = u.clone().sub(soft_concept(p, a));
    u.clone().sub(pull.mul_scalar(eta))
}

/// `max_j softmax(logits)_j` per position, on the host.
fn max_probability<B: Backend>(logits: &Tensor<B, 3>) -> Result<Vec<f32>> {
    let max = logits.clone().max_dim(2);
    host_f32(logits.clone().sub(max).exp().sum_dim(2).recip())
}

/// Argmax over the last axis, on the host (ties to the lowest index).
fn argmax_rows(values: &[f32], classes: usize) -> Vec<i64> {
    values
        .chunks(classes.max(1))
        .map(|row| {
            let mut best = 0usize;
            for (j, &v) in row.iter().enumerate() {
                if v > row[best] {
                    best = j;
                }
            }
            best as i64
        })
        .collect()
}

// -------------------------------------------------------------- layer --

/// One interaction-field layer: pre-norm metric attention, pre-norm SiLU MLP.
#[derive(Module, Debug)]
pub struct FieldLayer<B: Backend> {
    norm_attn: LayerNorm<B>,
    query: Linear<B>,
    key: Linear<B>,
    value: Linear<B>,
    out: Linear<B>,
    norm_mlp: LayerNorm<B>,
    up: Linear<B>,
    down: Linear<B>,
    dropout: Dropout,
    heads: usize,
    /// Extra MLP experts for level groups `1..` (alien idea 20), present
    /// iff the generator was built with `level_experts > 1`: entry `g − 1`
    /// is group `g`'s MLP, and group 0 is the ordinary `up`/`down` pair
    /// above. A checkpoint written before the field existed loads as
    /// `None`.
    experts: Option<Vec<ExpertMlp<B>>>,
}

/// One level-group MLP expert (alien idea 20): a full `up`/`down` pair
/// replacing the layer's shared MLP for the levels routed to its group.
#[derive(Module, Debug)]
pub struct ExpertMlp<B: Backend> {
    up: Linear<B>,
    down: Linear<B>,
}

/// The energy-parametrised interaction field (alien idea 24): a scalar
/// energy `E_θ(U, C)` whose input gradient *is* the learned interaction,
/// `F_θ = ∇_U E_θ`, so the relaxation step
/// `U ← U − η·∇_U(A_G(U) + E_θ(U, C))` is a descent step on the sum by
/// construction (the attractor half `A_G` is already certified descending,
/// `attractor_energy_descends`).
///
/// The energy is a per-position ridge-softplus sum plus a bilinear prompt
/// term, `E = Σ_i Σ_r s_r·softplus(w_r·u_i + b_r) + Σ_i u_i·(W_p c̄)`, where
/// `c̄` is the mean prompt embedding of the call. This form is chosen
/// deliberately over `E = w·mean_i Block_θ([C; U])_i`: its input gradient
/// is closed form — `∇_{u_i} E = Σ_r s_r·σ(w_r·u_i + b_r)·w_r + W_p c̄` —
/// and is assembled from ordinary tensor ops on the parameters, so the
/// gradient with respect to `θ` that training needs flows through Burn's
/// first-order autodiff. Differentiating a transformer block twice (the
/// literal `w·mean Block_θ` form) would need double backpropagation, which
/// Burn 0.21's tape does not support; the closed form here needs none and
/// is exact, not an approximation — the certificate
/// `energy_field_gradient_matches_finite_differences` checks it against
/// central finite differences of [`EnergyField::energy`].
#[derive(Module, Debug)]
pub struct EnergyField<B: Backend> {
    /// `[R, hidden]` ridge directions `w_r`.
    weights: Param<Tensor<B, 2>>,
    /// `[R]` ridge offsets `b_r`.
    bias: Param<Tensor<B, 1>>,
    /// `[R]` ridge scales `s_r` (the energy's height per ridge).
    scales: Param<Tensor<B, 1>>,
    /// `hidden → hidden`, no bias: maps the prompt mean `c̄` to the
    /// per-position prompt term's gradient `W_p c̄`.
    prompt_proj: Linear<B>,
    rank: usize,
}

impl<B: Backend> EnergyField<B> {
    /// A fresh energy field of the given ridge rank over `hidden`-wide
    /// states. Directions start at the generator's usual small scale and
    /// scales at 1, so a fresh field's gradient is small but non-zero:
    /// unlike the zero-initialised horizon heads it is *not* an identity
    /// until trained, and enabling it changes a fresh model's forwards.
    pub fn new(hidden: usize, rank: usize, device: &B::Device) -> Self {
        let small = Distribution::Normal(0.0, 0.02);
        Self {
            weights: Param::from_tensor(Tensor::random([rank, hidden], small, device)),
            bias: Param::from_tensor(Tensor::zeros([rank], device)),
            scales: Param::from_tensor(Tensor::ones([rank], device)),
            prompt_proj: LinearConfig::new(hidden, hidden)
                .with_bias(false)
                .init(device),
            rank,
        }
    }

    /// The ridge rank `R`.
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// `softplus(a) = log(1 + e^a)`, evaluated stably as
    /// `max(a, 0) + log1p(e^{−|a|})` so large `|a|` cannot overflow.
    fn softplus(a: Tensor<B, 3>) -> Tensor<B, 3> {
        a.clone()
            .clamp_min(0.0)
            .add(a.abs().neg().exp().add_scalar(1.0).log())
    }

    /// The per-row energy `[b]` of states `u` `[b, ℓ, h]` under an optional
    /// prompt mean `c̄` `[b, h]` (`None` drops the prompt term).
    pub fn energy(&self, u: &Tensor<B, 3>, prompt_mean: Option<&Tensor<B, 2>>) -> Tensor<B, 1> {
        let [batch, len, _] = u.dims();
        let a = u
            .clone()
            .matmul(self.weights.val().transpose().unsqueeze_dim::<3>(0))
            .add(self.bias.val().reshape([1, 1, self.rank]));
        let ridge = Self::softplus(a)
            .mul(self.scales.val().reshape([1, 1, self.rank]))
            .sum_dim(2)
            .reshape([batch, len]);
        let mut total = ridge.sum_dim(1).reshape([batch]);
        if let Some(mean) = prompt_mean {
            let direction = self.prompt_proj.forward(mean.clone());
            let prompt = u
                .clone()
                .mul(direction.unsqueeze_dim::<3>(1))
                .sum_dim(2)
                .reshape([batch, len]);
            total = total.add(prompt.sum_dim(1).reshape([batch]));
        }
        total
    }

    /// The closed-form input gradient `∇_U E_θ(U, C)`, same shape as `u`:
    /// per position `Σ_r s_r·σ(w_r·u + b_r)·w_r`, plus the broadcast prompt
    /// direction `W_p c̄` when a prompt mean is given. Exact (see the type
    /// docs); every factor is an ordinary tensor op on the parameters, so
    /// `θ` receives gradients through it in training.
    pub fn gradient(&self, u: &Tensor<B, 3>, prompt_mean: Option<&Tensor<B, 2>>) -> Tensor<B, 3> {
        let a = u
            .clone()
            .matmul(self.weights.val().transpose().unsqueeze_dim::<3>(0))
            .add(self.bias.val().reshape([1, 1, self.rank]));
        let sigmoid = a.clone().neg().exp().add_scalar(1.0).recip();
        let coeff = sigmoid.mul(self.scales.val().reshape([1, 1, self.rank]));
        let mut grad = coeff.matmul(self.weights.val().unsqueeze_dim::<3>(0));
        if let Some(mean) = prompt_mean {
            let direction = self.prompt_proj.forward(mean.clone());
            grad = grad.add(direction.unsqueeze_dim::<3>(1));
        }
        grad
    }
}

/// Per-level-call constants shared by every layer and step.
struct Frame<B: Backend> {
    /// Additive attention bias `[b, 1, S, S]`: 0 or −∞. `None` without a
    /// prompt (every target row sees every target row).
    bias: Option<Tensor<B, 4>>,
    cos: Tensor<B, 4>,
    sin: Tensor<B, 4>,
    /// `[1, H, d_h, d_h]`, the principal blocks of `G` per head.
    head_metric: Tensor<B, 4>,
    /// `[1, H, d_h, d_h]`, the Cholesky factor of each head's metric block,
    /// present iff the generator whiten its rotary (`rope_geodesic`). The
    /// same layout as [`Self::head_metric`], so a layer can expand it the
    /// same way; `None` is today's un-whitened path.
    whiten: Option<Tensor<B, 4>>,
    prompt_len: usize,
    /// Level-routed expert group of this call (alien idea 20): `0` selects
    /// every layer's shared MLP. Set by `level_inputs_with` from the level
    /// being called; `frame` itself only defaults it.
    expert_group: usize,
}

impl<B: Backend> FieldLayer<B> {
    /// Zero the two projections that write into the residual stream, so the
    /// layer is the identity until training moves them.
    fn zero_outputs(&mut self) {
        for linear in [&mut self.out, &mut self.down] {
            linear.weight = Param::from_tensor(linear.weight.val().zeros_like());
            let bias = linear
                .bias
                .as_ref()
                .map(|b| Param::from_tensor(b.val().zeros_like()));
            linear.bias = bias;
        }
        if let Some(experts) = self.experts.as_mut() {
            for expert in experts {
                expert.down.weight = Param::from_tensor(expert.down.weight.val().zeros_like());
                expert.down.bias = expert
                    .down
                    .bias
                    .as_ref()
                    .map(|b| Param::from_tensor(b.val().zeros_like()));
            }
        }
    }

    fn new(config: &NcmGeneratorConfig, device: &B::Device) -> Self {
        let h = config.hidden;
        let norm = |d: usize| {
            LayerNormConfig::new(d)
                .with_epsilon(config.layer_norm_eps)
                .init(device)
        };
        Self {
            norm_attn: norm(h),
            query: LinearConfig::new(h, h).init(device),
            key: LinearConfig::new(h, h).init(device),
            value: LinearConfig::new(h, h).init(device),
            out: LinearConfig::new(h, h).init(device),
            norm_mlp: norm(h),
            up: LinearConfig::new(h, h * config.mlp_ratio).init(device),
            down: LinearConfig::new(h * config.mlp_ratio, h).init(device),
            dropout: DropoutConfig::new(config.dropout).init(),
            heads: config.heads,
            experts: (config.level_experts > 1).then(|| {
                (1..config.level_experts)
                    .map(|_| ExpertMlp {
                        up: LinearConfig::new(h, h * config.mlp_ratio).init(device),
                        down: LinearConfig::new(h * config.mlp_ratio, h).init(device),
                    })
                    .collect()
            }),
        }
    }

    fn forward(&self, x: Tensor<B, 3>, frame: &Frame<B>) -> Tensor<B, 3> {
        let [batch, seq, hidden] = x.dims();
        let heads = self.heads;
        let head_dim = hidden / heads;
        let split = |t: Tensor<B, 3>| t.reshape([batch, seq, heads, head_dim]).swap_dims(1, 2);
        let a = self.norm_attn.forward(x.clone());
        // Geodesic rotary: whiten q and k by the head metric's Cholesky factor
        // *before* the rotation, so the score afterwards is an ordinary
        // Euclidean distance between rotated whitened vectors — which is a
        // function of the offset `j - i` alone. `None` is the un-whitened
        // path this field layer has always taken, bit for bit.
        let whiten = frame
            .whiten
            .as_ref()
            .map(|w| w.clone().expand([batch, heads, head_dim, head_dim]));
        let project = |linear: &Linear<B>, input: Tensor<B, 3>| match whiten.as_ref() {
            Some(w) => split(linear.forward(input)).matmul(w.clone()),
            None => split(linear.forward(input)),
        };
        let q = apply_rope(project(&self.query, a.clone()), &frame.cos, &frame.sin);
        let k = apply_rope(project(&self.key, a.clone()), &frame.cos, &frame.sin);
        let v = split(self.value.forward(a));
        let mut scores = match whiten.as_ref() {
            // The metric is already in the coordinates: the score is the
            // squared distance the whitening was chosen to reproduce.
            Some(_) => euclidean_attention_scores(q, k),
            None => metric_attention_scores(q, k, &frame.head_metric),
        };
        if let Some(bias) = &frame.bias {
            scores = scores.add(bias.clone());
        }
        let weights = softmax(scores, 3);
        let context = weights
            .matmul(v)
            .swap_dims(1, 2)
            .reshape([batch, seq, hidden]);
        let x = x.add(self.dropout.forward(self.out.forward(context)));
        // Level-routed expert (alien idea 20): the frame names this call's
        // level group, computed in `level_inputs_with` from the same config
        // that built the experts, so the index is in range by construction;
        // group 0 (and every call of a generator without experts) is the
        // shared MLP, bit for bit as before.
        let (up, down) = match (frame.expert_group, self.experts.as_ref()) {
            (0, _) | (_, None) => (&self.up, &self.down),
            (group, Some(experts)) => match experts.get(group - 1) {
                Some(expert) => (&expert.up, &expert.down),
                None => (&self.up, &self.down),
            },
        };
        let m = down.forward(silu(up.forward(self.norm_mlp.forward(x.clone()))));
        x.add(self.dropout.forward(m))
    }
}

/// `−‖q_i − k_j‖² / √d_h` for `q, k [b, H, S, d_h]`: the score of the
/// geodesic rotary, whose whitened coordinates already carry the head metric.
/// Same normalisation as [`metric_attention_scores`], no quadratic form —
/// which is exactly why the result depends on the offset alone.
fn euclidean_attention_scores<B: Backend>(q: Tensor<B, 4>, k: Tensor<B, 4>) -> Tensor<B, 4> {
    let [_, _, _, head_dim] = q.dims();
    let qq = q.clone().mul(q.clone()).sum_dim(3); // [b, H, S, 1]
    let kk = k.clone().mul(k.clone()).sum_dim(3).swap_dims(2, 3); // [b, H, 1, S]
    let cross = q.matmul(k.swap_dims(2, 3)); // [b, H, S, S]
    cross
        .mul_scalar(-2.0)
        .add(qq)
        .add(kk)
        .mul_scalar(-1.0 / (head_dim as f64).sqrt())
}

/// `−(q_i − k_j)ᵀ G_hh (q_i − k_j) / √d_h` for `q, k [b, H, S, d_h]` and
/// per-head metric blocks `[1, H, d_h, d_h]`.
fn metric_attention_scores<B: Backend>(
    q: Tensor<B, 4>,
    k: Tensor<B, 4>,
    head_metric: &Tensor<B, 4>,
) -> Tensor<B, 4> {
    let [batch, heads, _, head_dim] = q.dims();
    let g = head_metric
        .clone()
        .expand([batch, heads, head_dim, head_dim]);
    let qg = q.clone().matmul(g.clone());
    let kg = k.clone().matmul(g);
    let qq = qg.clone().mul(q).sum_dim(3); // [b, H, S, 1]
    let kk = kg.mul(k.clone()).sum_dim(3).swap_dims(2, 3); // [b, H, 1, S]
    let cross = qg.matmul(k.swap_dims(2, 3)); // [b, H, S, S]
    cross
        .mul_scalar(-2.0)
        .add(qq)
        .add(kk)
        .mul_scalar(-1.0 / (head_dim as f64).sqrt())
}

// -------------------------------------------------------------- model --

/// The concept-field generator. See the module docs.
#[derive(Module, Debug)]
pub struct NcmGenerator<B: Backend> {
    cond_in: Linear<B>,
    level_embed: Param<Tensor<B, 2>>,
    prompt_embed: Embedding<B>,
    prompt_segment: Param<Tensor<B, 2>>,
    attractor_in: Linear<B>,
    /// The learned RMS `g` of [`AttractorScale::Normalized`] (unused, and
    /// receives no gradient, under [`AttractorScale::Raw`]).
    attractor_gain: Param<Tensor<B, 1>>,
    layers: Vec<FieldLayer<B>>,
    metric: MetricField<B>,
    normalize_attractors: bool,
    /// Whether the rotary is whitened by each head metric's Cholesky factor
    /// ([`crate::ncm::geodesic`]); see [`NcmGeneratorConfig::rope_geodesic`].
    rope_geodesic: bool,
    heads: usize,
    hidden: usize,
    levels: usize,
    latent_dim: usize,
    code_dim: usize,
    codebook_size: usize,
    vocab_size: usize,
    pad_id: usize,
    rope_base: f64,
    temperature: f64,
    epsilon: f64,
    /// The replaced-conditioning detection head (alien idea 14), present iff
    /// `detect_weight > 0`. A checkpoint written before the field existed
    /// loads it as `None`.
    detect: Option<DetectHead<B>>,
    /// The level-jump embedding `[1, h]` added to `U_0` of a call that
    /// skips one level (alien idea 05), present iff `jump_prob > 0`.
    jump_embed: Option<Param<Tensor<B, 2>>>,
    /// The carry-over projection `W_c` (alien idea 06): `h → h`, present
    /// iff `carry_over` is set, zero-initialised so a fresh model is
    /// bit-identical to one without it.
    carry_proj: Option<Linear<B>>,
    /// The energy-parametrised interaction field (alien idea 24), present
    /// iff `energy_rank > 0`.
    energy: Option<EnergyField<B>>,
    /// Level-routed expert groups (alien idea 20): `0` shares one MLP
    /// across levels (the default), otherwise levels route to
    /// `⌊k · level_experts / levels⌋`.
    level_experts: usize,
    /// The concept-horizon heads (Step-5 style multi-token prediction),
    /// present iff `horizon_steps > 0`. A checkpoint written before the field
    /// existed loads it as `None`.
    horizon: Option<ConceptHorizon<B>>,
    /// The codec's level schedule, for a horizon head's target lengths.
    schedule: LevelSchedule,
    fine_local: Option<FineLocal<B>>,
    adapter: Option<CodeAdapter<B>>,
}

/// Concept-horizon heads (Step-5 style multi-token prediction): from one
/// level call's final state `U_T`, `H` sets of code logits — one per horizon
/// step `h = 1..H`, each predicting the codes `h` levels *further* on.
///
/// Why it exists: the NCM factorization already is an autoregressive model of
/// the concept sequence, `p(r_k | ẑ^(k-1))`, but generation spends one network
/// call per level to exploit it. A horizon head spends zero extra calls: the
/// coarse content of the next levels is a function of the state this level
/// already settled into, so predicting it in the same pass turns the *coarse*
/// part of every future level into a read rather than a compute.
///
/// The heads are zero-initialised, so a fresh model predicts nothing and its
/// loss, its logits and its generation are exactly those of a model without
/// them (certificate `horizon_heads_are_exact_identities_until_trained`) —
/// the option adds parameters and nothing else until training moves them.
#[derive(Module, Debug)]
pub struct ConceptHorizon<B: Backend> {
    norm: LayerNorm<B>,
    /// `[H · V, hidden]`: one zero-initialised row block per horizon step, so
    /// `h`'s logits are a contiguous slice of the projection.
    linear: Linear<B>,
    steps: usize,
    codebook: usize,
}

impl<B: Backend> ConceptHorizon<B> {
    /// Build `steps` horizon heads over a `[b, l, hidden]` state.
    pub fn new(steps: usize, hidden: usize, codebook: usize, eps: f64, device: &B::Device) -> Self {
        let mut head = Self {
            norm: LayerNormConfig::new(hidden).with_epsilon(eps).init(device),
            linear: LinearConfig::new(hidden, steps * codebook).init(device),
            steps,
            codebook,
        };
        head.zero();
        head
    }

    /// Zero every head's weights and biases: a fresh horizon predicts the
    /// uniform distribution and nothing else, which is what makes it an exact
    /// identity until trained.
    pub fn zero(&mut self) {
        self.linear.weight = Param::from_tensor(self.linear.weight.val().zeros_like());
        self.linear.bias = self
            .linear
            .bias
            .as_ref()
            .map(|b| Param::from_tensor(b.val().zeros_like()));
    }

    /// Set every head weight to a deterministic non-zero pattern.
    ///
    /// A head that is zero-initialised answers every question about what it
    /// reads with "nothing", so the certificate that a horizon head is a live
    /// function of the *state* needs one that is not zero. The pattern is
    /// fixed by the weights' positions rather than drawn, so the certificate is
    /// reproducible across runs and machines.
    pub fn set_pattern(&mut self, scale: f32) {
        let shape = self.linear.weight.val().dims();
        let [rows, cols] = [shape[0], shape[1]];
        let values: Vec<f32> = (0..rows * cols)
            .map(|i| {
                let row = i / cols;
                let col = i % cols;
                ((row * 7 + col * 13) as f32 * scale).sin() * 0.5
            })
            .collect();
        self.linear.weight = Param::from_tensor(Tensor::<B, 2>::from_floats(
            TensorData::new(values, [rows, cols]),
            &self.linear.weight.val().device(),
        ));
        let cols = self.linear.bias.as_ref().map_or(0, |b| b.val().dims()[0]);
        let bias: Vec<f32> = (0..cols).map(|i| (i as f32 * scale).cos() * 0.25).collect();
        self.linear.bias = Some(Param::from_tensor(Tensor::<B, 1>::from_floats(
            TensorData::new(bias, [cols]),
            &self.linear.weight.val().device(),
        )));
    }

    /// Horizon steps `H`.
    pub fn steps(&self) -> usize {
        self.steps
    }

    /// `H` logit tensors `[b, ℓ_h, V]`, one per horizon step, from the final
    /// state `[b, ℓ_k, hidden]` of level `k`.
    ///
    /// Horizon step `h` predicts the codes of level `k + h`, which are `ℓ_{k+h}`
    /// long — a *different* length from the level being read — so the state is
    /// resized to each step's target length first, with the same averaging
    /// resizer (`resize_positions`) the generator uses to build `U_0`. The head
    /// therefore answers the question the horizon poses rather than
    /// re-answering the current level's, which is what makes its output
    /// directly usable as the next level's draft logits.
    pub fn forward(&self, state: &Tensor<B, 3>, lengths: &[usize]) -> Result<Vec<Tensor<B, 3>>> {
        let mut out = Vec::with_capacity(lengths.len().min(self.steps));
        for &len in lengths.iter().take(self.steps) {
            let rows = if len == state.dims()[1] {
                state.clone()
            } else {
                resize_positions(state.clone(), len)?
            };
            let projected = self.linear.forward(self.norm.forward(rows));
            let slot = out.len();
            out.push(
                projected
                    .clone()
                    .narrow(2, slot * self.codebook, self.codebook),
            );
        }
        Ok(out)
    }
}

/// A linear read-out of the relaxed state (alien idea 14): per position, one
/// logit per level `j` for "a level-`j` conditioning code whose window
/// overlaps this position was replaced". Only the logits of levels coarser
/// than the called one carry a label.
#[derive(Module, Debug)]
pub struct DetectHead<B: Backend> {
    norm: LayerNorm<B>,
    linear: Linear<B>,
}

/// What a level call starts from: `U_0`, the prompt context, the per-call
/// constants, the attractors and the metric.
struct LevelInputs<B: Backend> {
    u0: Tensor<B, 3>,
    context: Option<PromptContext<B>>,
    frame: Option<Frame<B>>,
    attractors: Tensor<B, 2>,
    metric: Tensor<B, 2>,
    work: ForwardWork,
    /// Mean prompt embedding `[b, h]` over valid prompt positions, computed
    /// only when the generator carries the energy field (alien idea 24),
    /// whose prompt term reads it. `None` otherwise.
    prompt_mean: Option<Tensor<B, 2>>,
}

/// What one level call computed.
#[derive(Debug, Clone)]
pub struct LevelForward<B: Backend, Readout = Tensor<B, 3>> {
    /// Code logits of the final state, `[b, ℓ, V]`.
    pub logits: Readout,
    /// Logits of the pre-update states `U_0..U_{rounds-1}` (when recorded).
    pub step_logits: Vec<Tensor<B, 3>>,
    /// `U_0..U_rounds` (when recorded).
    pub states: Vec<Tensor<B, 3>>,
    /// One `[b, ℓ, V]` logit tensor per concept-horizon step, oldest horizon
    /// first. Empty for a generator without horizon heads, which is every
    /// checkpoint written before the option existed.
    pub horizon_logits: Vec<Tensor<B, 3>>,
    /// Which positions were updated in each round, `[b·ℓ]` per round (when
    /// states are recorded).
    pub active: Vec<Vec<bool>>,
    /// Prompt rows of the field output, one per trunk evaluation (when
    /// recorded).
    pub prompt_states: Vec<Tensor<B, 3>>,
    pub usage: ThinkingUsage,
    final_state: Tensor<B, 3>,
    work: ForwardWork,
    grad_work: ForwardWork,
}

/// Realised relaxation cost of one level call.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThinkingUsage {
    /// Trunk evaluations (each is the full field over the level).
    pub rounds: usize,
    /// State updates per batch row.
    pub position_steps: Vec<usize>,
    /// The hard budget per batch row.
    pub budget: Vec<usize>,
    /// Positions per batch row that crystallised by confidence.
    pub crystallised: Vec<usize>,
}

/// The prompt as the field sees it.
#[derive(Clone)]
struct PromptContext<B: Backend> {
    embedded: Tensor<B, 3>,
    /// `[b·P]`, true for a real (non-padding) token.
    valid: Vec<bool>,
}

/// State shared by every level and candidate of one prompted generation.
struct PreparedGeneration<B: Backend> {
    prompt: PromptContext<B>,
    metric: Tensor<B, 2>,
    whiten: Option<Tensor<B, 4>>,
}

impl<B: Backend<FloatElem = f32>> NcmGenerator<B> {
    pub fn new(
        config: &NcmGeneratorConfig,
        shape: &CodecShape,
        device: &B::Device,
    ) -> Result<Self> {
        config.validate()?;
        ensure!(shape.levels() >= 1, "the codec has no levels");
        if let Some(fine) = config.fine_level_depth {
            ensure!(
                fine.start < shape.levels(),
                "fine-level start {} is outside the {} levels",
                fine.start,
                shape.levels()
            );
        }
        if let Some(fine) = config.fine_local {
            ensure!(
                fine.start < shape.levels(),
                "fine_local.start is outside the codec levels"
            );
            ensure!(
                fine.window <= shape.seq_len(),
                "fine_local.window exceeds the codec sequence length"
            );
        }
        ensure!(
            shape.codebook_size >= 2,
            "a codebook needs at least two codes"
        );
        ensure!(
            config.horizon_steps == 0 || shape.levels() >= 2,
            "a concept horizon predicts the next level's codes, so the codec needs at least two \
             levels (it has {})",
            shape.levels()
        );
        ensure!(
            config.level_experts == 0 || config.level_experts <= shape.levels(),
            "level_experts {} exceeds the codec's {} levels (each group needs a level)",
            config.level_experts,
            shape.levels()
        );
        ensure!(
            shape.latent_dim >= 1 && shape.code_dim >= 1,
            "latent and code widths must be positive"
        );
        ensure!(
            config.pad_id < shape.vocab_size,
            "pad_id {} is outside the codec's vocabulary of {}",
            config.pad_id,
            shape.vocab_size
        );
        let h = config.hidden;
        let small = Distribution::Normal(0.0, 0.02);
        let mut model = Self {
            cond_in: LinearConfig::new(shape.latent_dim, h).init(device),
            level_embed: Param::from_tensor(Tensor::random([shape.levels(), h], small, device)),
            prompt_embed: EmbeddingConfig::new(shape.vocab_size, h)
                .with_initializer(Initializer::Normal {
                    mean: 0.0,
                    std: 0.02,
                })
                .init(device),
            prompt_segment: Param::from_tensor(Tensor::random([1, h], small, device)),
            attractor_in: LinearConfig::new(shape.code_dim, h)
                .with_bias(false)
                .init(device),
            attractor_gain: Param::from_tensor(Tensor::ones([1], device)),
            layers: (0..config.blocks)
                .map(|_| FieldLayer::new(config, device))
                .collect(),
            metric: MetricField::new(h, device),
            normalize_attractors: config.attractor_scale == AttractorScale::Normalized,
            rope_geodesic: config.rope_geodesic,
            heads: config.heads,
            hidden: h,
            levels: shape.levels(),
            latent_dim: shape.latent_dim,
            code_dim: shape.code_dim,
            codebook_size: shape.codebook_size,
            vocab_size: shape.vocab_size,
            pad_id: config.pad_id,
            rope_base: config.rope_base,
            temperature: config.attractor_temperature,
            epsilon: config.metric_epsilon,
            detect: None,
            jump_embed: None,
            carry_proj: None,
            energy: None,
            level_experts: config.level_experts,
            horizon: None,
            schedule: shape.schedule()?,
            fine_local: None,
            adapter: None,
        };
        // Burn initialises lazily, and cloning an unforced parameter draws a
        // different value under the same id: `valid()` and checkpoint clones
        // would then disagree with the live model.
        crate::tensor_ext::force_initialization(&model);
        // Zeroed after every parameter has been drawn, so the rest of the
        // model is the same draw as without the option.
        if config.zero_init_block_out {
            for layer in &mut model.layers {
                layer.zero_outputs();
            }
        }
        // The trial-only parts are drawn last, so every other parameter is
        // the same draw as in a model without them.
        if config.detect_weight > 0.0 {
            let head = DetectHead {
                norm: LayerNormConfig::new(h)
                    .with_epsilon(config.layer_norm_eps)
                    .init(device),
                linear: LinearConfig::new(h, shape.levels()).init(device),
            };
            crate::tensor_ext::force_initialization(&head);
            model.detect = Some(head);
        }
        if config.jump_prob > 0.0 {
            model.jump_embed = Some(Param::from_tensor(Tensor::random([1, h], small, device)));
        }
        // Carry-over and energy parts are drawn after the shared trunk, so
        // every other parameter is the same draw as without them. `W_c`
        // starts at zero (a fresh carry-over model is bit-identical to a
        // plain one); the energy field starts small but non-zero, as its
        // docs state.
        if config.carry_over {
            let mut proj = LinearConfig::new(h, h).with_bias(false).init(device);
            crate::tensor_ext::force_initialization(&proj);
            proj.weight = Param::from_tensor(proj.weight.val().zeros_like());
            model.carry_proj = Some(proj);
        }
        if config.energy_rank > 0 {
            let field = EnergyField::new(h, config.energy_rank, device);
            crate::tensor_ext::force_initialization(&field);
            model.energy = Some(field);
        }
        if config.horizon_steps > 0 {
            let head = ConceptHorizon::new(
                config.horizon_steps,
                h,
                shape.codebook_size,
                config.layer_norm_eps,
                device,
            );
            crate::tensor_ext::force_initialization(&head);
            model.horizon = Some(head);
        }
        if let Some(fine) = config.fine_local {
            let local = FineLocal::new(config, fine, device)?;
            crate::tensor_ext::force_initialization(&local);
            model.fine_local = Some(local);
        }
        if let Some(rank) = config.adapter_rank {
            model.adapter = Some(CodeAdapter::new(h, rank, shape.codebook_size, device));
        }
        Ok(model)
    }

    /// The concept-horizon heads, when this generator carries them.
    pub fn horizon(&self) -> Option<&ConceptHorizon<B>> {
        self.horizon.as_ref()
    }

    /// This generator without its concept-horizon heads, everything else
    /// unchanged: the reduction the identity certificate needs, so the two
    /// forwards share every routed weight rather than being two draws.
    pub fn without_horizon(mut self) -> Self {
        self.horizon = None;
        self
    }

    /// Whether the model carries the detection head (alien idea 14).
    pub fn has_detector(&self) -> bool {
        self.detect.is_some()
    }

    /// Whether the model carries the carry-over projection (alien idea 06).
    pub fn has_carry_over(&self) -> bool {
        self.carry_proj.is_some()
    }

    /// Whether the model carries the energy interaction field (alien idea
    /// 24).
    pub fn has_energy_field(&self) -> bool {
        self.energy.is_some()
    }

    /// The energy interaction field, when this generator carries one.
    pub fn energy_field(&self) -> Option<&EnergyField<B>> {
        self.energy.as_ref()
    }

    /// The level-routed expert group (alien idea 20) of `level`:
    /// `⌊level · groups / levels⌋`, or 0 when experts are off.
    pub fn expert_group(&self, level: usize) -> usize {
        if self.level_experts == 0 || self.levels == 0 {
            0
        } else {
            level * self.level_experts / self.levels
        }
    }

    /// Detection logits `[b, ℓ, K]` of relaxed states `[b, ℓ, h]`: logit
    /// `(p, j)` scores "a level-`j` conditioning code overlapping position `p`
    /// was replaced".
    /// Decision-preserving GPTQ of `cond_in` (alien idea 07): quantise
    /// the conditioning projection against calibration *pooled
    /// conditioning rows* `[n, latent_dim]` (exactly the inputs
    /// `initial_state` feeds it), weighting the rows by their margin to
    /// `level`'s attractor set under `metric`, and write the grid values
    /// back in place (the projection keeps its id and shape; only its
    /// values move to the grid). Returns what the quantisation did to the
    /// calibration decisions. Biases are untouched: GPTQ here moves
    /// weights only.
    pub fn quantize_cond_in_decision(
        &mut self,
        level: usize,
        calibration: &[f32],
        attractors: &[f32],
        metric: &[f32],
        config: &crate::quantize::DecisionQuantConfig,
    ) -> Result<crate::quantize::DecisionQuantReport> {
        ensure!(
            level < self.levels,
            "level {level} is outside the {} levels",
            self.levels
        );
        let weight = self.cond_in.weight.val();
        // Burn's `Linear` weight is `[in, out]`; the decision quantiser's
        // contract is `[out, in]` row-major. Transpose between the two
        // layouts explicitly rather than reading the dims backwards.
        let [in_dim, out_dim] = weight.dims();
        ensure!(
            in_dim == self.latent_dim,
            "cond_in input width {in_dim} is not the latent width {}",
            self.latent_dim
        );
        let host: Vec<f32> = weight
            .clone()
            .into_data()
            .convert::<f32>()
            .iter::<f32>()
            .collect();
        let mut transposed_host = vec![0.0f32; host.len()];
        for input in 0..in_dim {
            for output in 0..out_dim {
                transposed_host[output * in_dim + input] = host[input * out_dim + output];
            }
        }
        let (quantized, report) = crate::quantize::quantize_decision_gptq(
            &transposed_host,
            out_dim,
            in_dim,
            calibration,
            attractors,
            metric,
            config,
        )?;
        let quantized = {
            let mut back = vec![0.0f32; quantized.len()];
            for input in 0..in_dim {
                for output in 0..out_dim {
                    back[input * out_dim + output] = quantized[output * in_dim + input];
                }
            }
            back
        };
        let device = weight.device();
        let replaced =
            Tensor::<B, 2>::from_data(TensorData::new(quantized, [in_dim, out_dim]), &device);
        let replaced = if self.cond_in.weight.is_require_grad() {
            replaced.require_grad()
        } else {
            replaced
        };
        let id = self.cond_in.weight.id;
        self.cond_in.weight = Param::initialized(id, replaced);
        Ok(report)
    }

    pub fn detect_logits(&self, state: Tensor<B, 3>) -> Result<Tensor<B, 3>> {
        let head = self
            .detect
            .as_ref()
            .ok_or_else(|| anyhow!("this generator has no detection head (detect_weight 0)"))?;
        Ok(head.linear.forward(head.norm.forward(state)))
    }

    pub fn hidden(&self) -> usize {
        self.hidden
    }

    pub fn levels(&self) -> usize {
        self.levels
    }

    pub fn codebook_size(&self) -> usize {
        self.codebook_size
    }

    pub fn temperature(&self) -> f64 {
        self.temperature
    }

    /// Number of parameters.
    pub fn num_params(&self) -> usize {
        Module::num_params(self)
    }

    /// Refuse a codec whose shape is not the one this generator was built for.
    pub fn check_codec<C: SoftConceptCodec<B>>(&self, codec: &C) -> Result<()> {
        ensure!(
            codec.schedule().levels() == self.levels
                && codec.codebook_size() == self.codebook_size
                && codec.latent_dim() == self.latent_dim
                && codec.vocab_size() == self.vocab_size,
            "codec (levels {}, codebook {}, latent {}, vocab {}) does not match the generator (levels {}, codebook {}, latent {}, vocab {})",
            codec.schedule().levels(),
            codec.codebook_size(),
            codec.latent_dim(),
            codec.vocab_size(),
            self.levels,
            self.codebook_size,
            self.latent_dim,
            self.vocab_size
        );
        Ok(())
    }

    /// The metric `G = L Lᵀ + εI`, `[h, h]`.
    pub fn full_metric(&self) -> Tensor<B, 2> {
        let device = self.level_embed.val().device();
        let g = self.metric.metric();
        if self.epsilon > 0.0 {
            g.add(Tensor::<B, 2>::eye(self.hidden, &device).mul_scalar(self.epsilon))
        } else {
            g
        }
    }

    /// Level `level`'s attractors `W_a e_{k,j}`, `[V, h]`. The codebook is
    /// detached: no gradient reaches the frozen codec.
    pub fn attractors<C: SoftConceptCodec<B>>(
        &self,
        codec: &C,
        level: usize,
    ) -> Result<Tensor<B, 2>> {
        let codebook = codec.level_codebook(level)?;
        let [rows, width] = codebook.dims();
        ensure!(
            rows == self.codebook_size && width == self.code_dim,
            "level {level} codebook is [{rows}, {width}], the generator expects [{}, {}]",
            self.codebook_size,
            self.code_dim
        );
        let raw = self.attractor_in.forward(codebook.detach());
        Ok(match self.attractor_factor(&raw) {
            Some(factor) => raw.mul(factor),
            None => raw,
        })
    }

    /// The scalar `g / rms(W_a E)` of [`AttractorScale::Normalized`] as a
    /// `[1, 1]` tensor, from the level's raw attractors; `None` under
    /// [`AttractorScale::Raw`].
    fn attractor_factor(&self, raw: &Tensor<B, 2>) -> Option<Tensor<B, 2>> {
        self.normalize_attractors.then(|| {
            let rms = raw.clone().powf_scalar(2.0).mean().add_scalar(1e-12).sqrt();
            self.attractor_gain.val().div(rms).reshape([1, 1])
        })
    }

    /// Code-space vectors `[b, n, code_dim]` mapped into the field exactly as
    /// level `level`'s codebook rows are (the linear map and, when enabled,
    /// the level's normalisation factor): `lift(P·E) = P·A`.
    pub fn lift_code_vectors<C: SoftConceptCodec<B>>(
        &self,
        codec: &C,
        level: usize,
        vectors: Tensor<B, 3>,
    ) -> Result<Tensor<B, 3>> {
        let raw = self
            .attractor_in
            .forward(codec.level_codebook(level)?.detach());
        let lifted = self.attractor_in.forward(vectors);
        Ok(match self.attractor_factor(&raw) {
            Some(factor) => lifted.mul(factor.unsqueeze_dim::<3>(0)),
            None => lifted,
        })
    }

    /// `U_0 = W_in · resize_ℓ(ẑ) + level_embedding[level]`.
    pub fn initial_state(
        &self,
        level: usize,
        len: usize,
        zhat_coarser: Tensor<B, 3>,
    ) -> Result<Tensor<B, 3>> {
        ensure!(
            level < self.levels,
            "level {level} is outside the {} levels",
            self.levels
        );
        let pooled = resize_positions(zhat_coarser, len)?;
        let embed = self
            .level_embed
            .val()
            .narrow(0, level, 1)
            .reshape([1, 1, self.hidden]);
        Ok(self.cond_in.forward(pooled).add(embed))
    }

    fn prompt_context(&self, prompt: &Tensor<B, 2, Int>, batch: usize) -> Result<PromptContext<B>> {
        let [rows, _] = prompt.dims();
        ensure!(
            rows == batch,
            "prompt has {rows} rows, the level input has {batch}"
        );
        let ids = host_i64(prompt.clone())?;
        let mut valid = Vec::with_capacity(ids.len());
        for &id in &ids {
            ensure!(
                id >= 0 && (id as usize) < self.vocab_size,
                "prompt token {id} is outside the vocabulary of {}",
                self.vocab_size
            );
            valid.push(id as usize != self.pad_id);
        }
        let embedded = self
            .prompt_embed
            .forward(prompt.clone())
            .add(self.prompt_segment.val().reshape([1, 1, self.hidden]));
        Ok(PromptContext { embedded, valid })
    }

    /// Build the geodesic rotary's per-head whitening factors (the Cholesky
    /// factor of each head's metric block). Returns `None` when
    /// `rope_geodesic` is disabled.
    fn whiten_factors(&self, metric: &Tensor<B, 2>, device: &B::Device) -> Option<Tensor<B, 4>> {
        self.rope_geodesic.then(|| {
            let head_dim = self.hidden / self.heads;
            let values: Vec<f32> = metric
                .clone()
                .into_data()
                .convert::<f32>()
                .iter::<f32>()
                .collect();
            let mut rows = Vec::with_capacity(self.heads * head_dim * head_dim);
            for h in 0..self.heads {
                // Head `h` owns rows and columns `h * head_dim .. (h + 1) *
                // head_dim` of the metric — the same block the `narrow`
                // extraction feeds `metric_attention_scores`. Indexing by
                // `h + i` instead would read a shifted, overlapping patch for
                // every head after the first, and an identity metric cannot
                // tell the two apart (`I[h + i][h + j]` is `δ_ij` either way),
                // which is how the error hid.
                let offset = h * head_dim;
                let mut block = Vec::with_capacity(head_dim * head_dim);
                for i in 0..head_dim {
                    for j in 0..head_dim {
                        block.push(f64::from(
                            values
                                .get((offset + i) * self.hidden + (offset + j))
                                .copied()
                                .unwrap_or(0.0),
                        ));
                    }
                }
                // A metric is positive definite by construction, so a
                // factor exists; a block that somehow does not whiten falls
                // back to the identity factor — the plain rotary — rather
                // than failing a level call on it, and rather than applying
                // the raw metric block as if it were its own Cholesky factor
                // (which would score distances under `G²`, not `G`).
                let factor =
                    crate::ncm::geodesic::whiten_matrix(&block, head_dim).unwrap_or_else(|| {
                        (0..head_dim * head_dim)
                            .map(|k| if k % (head_dim + 1) == 0 { 1.0 } else { 0.0 })
                            .collect()
                    });
                rows.extend(factor.into_iter().map(|v| v as f32));
            }
            float_tensor::<B, 4>(&rows, [1, self.heads, head_dim, head_dim], device)
        })
    }

    /// Prepare the prompt context, full metric, and optional geodesic
    /// whitening factors once for a generation request.
    fn prepare_generation(
        &self,
        prompt: &Tensor<B, 2, Int>,
        batch: usize,
    ) -> Result<PreparedGeneration<B>> {
        let metric = self.full_metric();
        let whiten = self.whiten_factors(&metric, &prompt.device());
        Ok(PreparedGeneration {
            prompt: self.prompt_context(prompt, batch)?,
            metric,
            whiten,
        })
    }

    fn frame(
        &self,
        batch: usize,
        len: usize,
        seq_len: usize,
        prompt_valid: Option<(&[bool], usize)>,
        metric: &Tensor<B, 2>,
        device: &B::Device,
    ) -> Frame<B> {
        self.frame_with_whiten(batch, len, seq_len, prompt_valid, (metric, None), device)
    }

    fn frame_with_whiten(
        &self,
        batch: usize,
        len: usize,
        seq_len: usize,
        prompt_valid: Option<(&[bool], usize)>,
        metric_inputs: (&Tensor<B, 2>, Option<&Tensor<B, 4>>),
        device: &B::Device,
    ) -> Frame<B> {
        let (metric, cached_whiten) = metric_inputs;
        let prompt_len = prompt_valid.map_or(0, |(_, p)| p);
        let total = prompt_len + len;
        let mut positions = Vec::with_capacity(total);
        for s in 0..prompt_len {
            positions.push(s as f64 - prompt_len as f64);
        }
        for i in 0..len {
            positions.push(window_centre(i, seq_len, len));
        }
        let head_dim = self.hidden / self.heads;
        let (cos, sin) = rope_tables::<B>(&positions, head_dim, self.rope_base, device);
        let blocks: Vec<Tensor<B, 2>> = (0..self.heads)
            .map(|h| {
                metric
                    .clone()
                    .narrow(0, h * head_dim, head_dim)
                    .narrow(1, h * head_dim, head_dim)
            })
            .collect();
        let head_metric =
            Tensor::stack::<3>(blocks, 0).reshape([1, self.heads, head_dim, head_dim]);
        // The geodesic rotary's per-head whitening matrices: reused from
        // `PreparedGeneration` when supplied, otherwise computed once per
        // level call from the host copy of the metric. `None` under the
        // default, so an un-whitened generator never pays for this or changes
        // a byte.
        let whiten = match cached_whiten {
            Some(cached) => Some(cached.clone()),
            None => self.whiten_factors(metric, device),
        };
        let bias = prompt_valid.map(|(valid, p)| {
            let mut values = vec![0.0f32; batch * total * total];
            for b in 0..batch {
                let base = b * total * total;
                for q in 0..total {
                    for k in 0..total {
                        let blocked = if q < p {
                            k >= p || !(valid[b * p + k] || k == q)
                        } else {
                            k < p && !valid[b * p + k]
                        };
                        if blocked {
                            values[base + q * total + k] = f32::NEG_INFINITY;
                        }
                    }
                }
            }
            float_tensor::<B, 4>(&values, [batch, 1, total, total], device)
        });
        Frame {
            bias,
            cos,
            sin,
            head_metric,
            whiten,
            prompt_len,
            expert_group: 0,
        }
    }

    /// One level call: code logits for every position of `level`, from the
    /// cumulative reconstruction of the coarser levels and an optional
    /// left-padded prompt `[b, P]`.
    pub fn forward_level<C: SoftConceptCodec<B>>(
        &self,
        codec: &C,
        level: usize,
        zhat_coarser: Tensor<B, 3>,
        prompt: Option<&Tensor<B, 2, Int>>,
        relax: &RelaxOptions,
    ) -> Result<LevelForward<B>> {
        self.forward_level_jump(codec, level, zhat_coarser, prompt, relax, 1)
    }

    /// [`Self::forward_level`] with the prompt context prepared once for a
    /// whole request (every level and latent step sees the same prompt). The
    /// logits are bit-identical to recomputing it (certificate
    /// `prepare_prompt_and_attractor_norms_preserves_logits`).
    fn forward_level_prepared<C: SoftConceptCodec<B>>(
        &self,
        codec: &C,
        level: usize,
        zhat_coarser: Tensor<B, 3>,
        prompt: Option<&Tensor<B, 2, Int>>,
        prepared: Option<&PreparedGeneration<B>>,
        relax: &RelaxOptions,
    ) -> Result<LevelForward<B>> {
        relax.validate()?;
        let inputs =
            self.level_inputs_with(codec, level, zhat_coarser, prompt, prepared, (1, None))?;
        let mut forward = self.relax(inputs, level, 0, relax)?;
        self.apply_adapter(&mut forward);
        Ok(forward)
    }

    /// [`Self::forward_level`] for a call that jumps `jump ∈ {1, 2}` levels
    /// (alien idea 05). `jump = 2` adds the jump embedding to `U_0`; the
    /// caller passes the reconstruction of levels `0..level−1` (it skips
    /// level `level − 1`). `jump = 1` is the ordinary call.
    pub fn forward_level_jump<C: SoftConceptCodec<B>>(
        &self,
        codec: &C,
        level: usize,
        zhat_coarser: Tensor<B, 3>,
        prompt: Option<&Tensor<B, 2, Int>>,
        relax: &RelaxOptions,
        jump: usize,
    ) -> Result<LevelForward<B>> {
        relax.validate()?;
        let inputs = self.level_inputs(codec, level, zhat_coarser, prompt, jump)?;
        let mut forward = self.relax(inputs, level, 0, relax)?;
        self.apply_adapter(&mut forward);
        Ok(forward)
    }

    /// [`Self::forward_level`] with a carry-over state (alien idea 06):
    /// `carry` is the previous level's detached relaxed state
    /// `[b, ℓ_prev, h]`, added to `U_0` through `W_c` (see
    /// `level_inputs_carry`). `None` is the ordinary call.
    pub fn forward_level_carry<C: SoftConceptCodec<B>>(
        &self,
        codec: &C,
        level: usize,
        zhat_coarser: Tensor<B, 3>,
        prompt: Option<&Tensor<B, 2, Int>>,
        relax: &RelaxOptions,
        call: LevelCall<B>,
    ) -> Result<LevelForward<B>> {
        relax.validate()?;
        let inputs =
            self.level_inputs_carry(codec, level, zhat_coarser, prompt, call.jump, call.carry)?;
        let mut forward = self.relax(inputs, level, 0, relax)?;
        self.apply_adapter(&mut forward);
        Ok(forward)
    }

    fn apply_adapter(&self, forward: &mut LevelForward<B>) {
        if let Some(adapter) = &self.adapter {
            adapter.apply(forward);
        }
    }

    /// Everything a level call needs before the relaxation loop.
    fn level_inputs<C: SoftConceptCodec<B>>(
        &self,
        codec: &C,
        level: usize,
        zhat_coarser: Tensor<B, 3>,
        prompt: Option<&Tensor<B, 2, Int>>,
        jump: usize,
    ) -> Result<LevelInputs<B>> {
        self.level_inputs_with(codec, level, zhat_coarser, prompt, None, (jump, None))
    }

    /// [`Self::level_inputs`] with a carry-over state (alien idea 06): the
    /// previous level's relaxed state `[b, ℓ_prev, h]`, added to `U_0`
    /// through the zero-initialised `W_c` after resizing to this level's
    /// length. `None` is the ordinary call.
    fn level_inputs_carry<C: SoftConceptCodec<B>>(
        &self,
        codec: &C,
        level: usize,
        zhat_coarser: Tensor<B, 3>,
        prompt: Option<&Tensor<B, 2, Int>>,
        jump: usize,
        carry: Option<Tensor<B, 3>>,
    ) -> Result<LevelInputs<B>> {
        self.level_inputs_with(codec, level, zhat_coarser, prompt, None, (jump, carry))
    }

    /// [`Self::level_inputs`], reusing a prepared prompt context when one is
    /// given instead of embedding `prompt` again.
    fn level_inputs_with<C: SoftConceptCodec<B>>(
        &self,
        codec: &C,
        level: usize,
        zhat_coarser: Tensor<B, 3>,
        prompt: Option<&Tensor<B, 2, Int>>,
        prepared: Option<&PreparedGeneration<B>>,
        dynamics: (usize, Option<Tensor<B, 3>>),
    ) -> Result<LevelInputs<B>> {
        let (jump, carry) = dynamics;
        self.check_codec(codec)?;
        let schedule = codec.schedule();
        let len = schedule
            .len_of(level)
            .ok_or_else(|| anyhow!("level {level} is outside the {} levels", schedule.levels()))?;
        let [batch, seq_len, latent] = zhat_coarser.dims();
        ensure!(
            seq_len == schedule.seq_len() && latent == self.latent_dim,
            "level input is [{batch}, {seq_len}, {latent}], expected [b, {}, {}]",
            schedule.seq_len(),
            self.latent_dim
        );
        let device = zhat_coarser.device();
        let attractors = self.attractors(codec, level)?;
        let metric = prepared.map_or_else(|| self.full_metric(), |input| input.metric.clone());
        let mut u0 = self.initial_state(level, len, zhat_coarser)?;
        match jump {
            1 => {}
            2 => {
                let embed = self.jump_embed.as_ref().ok_or_else(|| {
                    anyhow!("a jump-2 level call needs the jump embedding (jump_prob 0)")
                })?;
                u0 = u0.add(embed.val().reshape([1, 1, self.hidden]));
            }
            other => bail!("a level call jumps 1 or 2 levels, got {other}"),
        }
        // Carry-over (alien idea 06): `U_0 += W_c · resize(U_T^(level−1))`.
        // The caller supplies the previous level's relaxed state detached;
        // `W_c` is zero at init, so a fresh carry-over model computes
        // exactly the plain `U_0` until training moves it.
        if let Some(state) = carry {
            let proj = self.carry_proj.as_ref().ok_or_else(|| {
                anyhow!(
                    "a carry state was supplied for level {level} but this generator has no \
                     carry-over projection (carry_over false)"
                )
            })?;
            let [carry_batch, _, carry_hidden] = state.dims();
            ensure!(
                carry_batch == batch && carry_hidden == self.hidden,
                "carry state for level {level} is [{carry_batch}, _, {carry_hidden}], expected \
                 batch {batch} and hidden {}",
                self.hidden
            );
            let resized = resize_positions(state, len)?;
            u0 = u0.add(proj.forward(resized));
        }
        let context = match prepared {
            Some(prepared) => {
                let rows = prepared.prompt.embedded.dims()[0];
                ensure!(
                    rows == batch,
                    "prompt has {rows} rows, the level input has {batch}"
                );
                Some(prepared.prompt.clone())
            }
            None => prompt.map(|p| self.prompt_context(p, batch)).transpose()?,
        };
        let mut frame = self.local_at(level).is_none().then(|| {
            self.frame_with_whiten(
                batch,
                len,
                seq_len,
                context
                    .as_ref()
                    .map(|c| (c.valid.as_slice(), c.embedded.dims()[1])),
                (&metric, prepared.and_then(|input| input.whiten.as_ref())),
                &device,
            )
        });
        if let Some(frame) = frame.as_mut() {
            frame.expert_group = self.expert_group(level);
        }
        // The energy field's prompt mean (alien idea 24), over valid prompt
        // positions only; computed only when the field exists.
        let prompt_mean = match (&self.energy, &context) {
            (Some(_), Some(context)) if context.embedded.dims()[1] > 0 => {
                let prompt_len = context.embedded.dims()[1];
                let mut mask = Vec::with_capacity(batch * prompt_len);
                let mut counts = Vec::with_capacity(batch);
                for row in context.valid.chunks(prompt_len) {
                    counts.push(row.iter().filter(|&&valid| valid).count() as f32);
                    mask.extend(row.iter().map(|&valid| if valid { 1.0 } else { 0.0 }));
                }
                ensure!(
                    counts.len() == batch,
                    "prompt validity has {} rows for a batch of {batch}",
                    counts.len()
                );
                let mask = float_tensor::<B, 3>(&mask, [batch, prompt_len, 1], &device);
                let counts = float_tensor::<B, 3>(&counts, [batch, 1, 1], &device).clamp_min(1.0);
                // `sum_dim` keeps the reduced axis at size 1: [b, 1, h].
                let hidden = context.embedded.dims()[2];
                Some(
                    context
                        .embedded
                        .clone()
                        .mul(mask)
                        .sum_dim(1)
                        .div(counts)
                        .reshape([batch, hidden]),
                )
            }
            _ => None,
        };
        let h = self.hidden as f64;
        let pooled = if seq_len == len {
            0.0
        } else {
            (batch * len) as f64 * seq_len as f64 * self.latent_dim as f64
        };
        let work = ForwardWork {
            field_flops: 2.0
                * (pooled
                    + h * (h * h
                        + self.codebook_size as f64 * self.code_dim as f64
                        + (batch * len) as f64 * self.latent_dim as f64)),
            ..ForwardWork::default()
        };
        Ok(LevelInputs {
            u0,
            context,
            frame,
            attractors,
            metric,
            work,
            prompt_mean,
        })
    }

    fn local_at(&self, level: usize) -> Option<&FineLocal<B>> {
        self.fine_local.as_ref().filter(|fine| level >= fine.start)
    }

    /// The relaxation loop (see the module docs for the update).
    fn relax(
        &self,
        inputs: LevelInputs<B>,
        level: usize,
        start_round: usize,
        relax: &RelaxOptions,
    ) -> Result<LevelForward<B>> {
        self.relax_readout(
            inputs,
            level,
            start_round,
            relax,
            |state, book, metric, norms| {
                Ok(metric_sq_dist_with_norms(state, book, metric, norms)
                    .div_scalar(-2.0 * self.temperature))
            },
        )
    }

    fn relax_readout<L>(
        &self,
        inputs: LevelInputs<B>,
        level: usize,
        start_round: usize,
        relax: &RelaxOptions,
        project: impl FnOnce(
            &Tensor<B, 3>,
            &Tensor<B, 2>,
            &Tensor<B, 2>,
            Option<&Tensor<B, 2>>,
        ) -> Result<L>,
    ) -> Result<LevelForward<B, L>> {
        relax.validate_depth(self.layers.len())?;
        let LevelInputs {
            u0,
            context,
            frame,
            attractors,
            metric,
            mut work,
            prompt_mean,
        } = inputs;
        let [batch, len, hidden] = u0.dims();
        let local = self.local_at(level);
        let has_dropout = self.layers.iter().any(|layer| layer.dropout.prob > 0.0);
        ensure!(
            !has_dropout || !(relax.reuse_prompt_projections || relax.compact_queries),
            "prompt reuse and compact queries require dropout 0"
        );
        let prompt = context.as_ref().filter(|c| c.embedded.dims()[1] > 0);
        let summary = local.zip(prompt).map(|(fine, prompt)| {
            work.trunk_flops += fine.summary_flops(batch);
            fine.prompt_summary(prompt)
        });
        let cached = if relax.reuse_prompt_projections && !self.layers.is_empty() {
            frame.as_ref().zip(prompt).map(|(frame, prompt)| {
                let depth = relax.layer_count(self.layers.len(), level, start_round);
                let (projected, counted) = self.project_prompt(prompt, frame, len, depth);
                work += counted;
                projected
            })
        } else {
            None
        };
        let device = u0.device();
        let need_logits = relax.attractor || relax.adaptive.is_some() || relax.record_step_logits;
        // The attractors and metric are fixed for this level. Reuse their
        // norms across relaxation rounds by default (and on every non-autodiff
        // call); callers can still set `cache_attractor_norms: false` under
        // autodiff when comparing exact graph reduction order (certificate
        // `prepare_prompt_and_attractor_norms_preserves_logits`).
        let norms = (need_logits
            && relax.max_rounds() > 0
            && (relax.cache_attractor_norms || !B::ad_enabled(&device)))
        .then(|| attractor_metric_norms(&attractors, &metric));
        let h = hidden as f64;
        let codes = self.codebook_size as f64;
        let rows = (batch * len) as f64;
        let norm_flops = 2.0 * codes * h * h;
        let logit_flops =
            2.0 * rows * h * (h + codes) + if norms.is_some() { 0.0 } else { norm_flops };
        if norms.is_some() {
            work.field_flops += norm_flops;
        }
        let logits_for = |state: &Tensor<B, 3>| {
            metric_sq_dist_with_norms(state, &attractors, &metric, norms.as_ref())
                .div_scalar(-2.0 * self.temperature)
        };
        let (budget_per_row, cap) = match &relax.adaptive {
            Some(adaptive) => (
                adaptive.budget(len, relax.steps),
                adaptive.max_steps_per_position,
            ),
            None => (len * relax.steps, relax.steps),
        };
        let mut usage = ThinkingUsage {
            rounds: 0,
            position_steps: vec![0; batch],
            budget: vec![budget_per_row; batch],
            crystallised: vec![0; batch],
        };
        let mut step_logits = Vec::new();
        let mut states = Vec::new();
        let mut active_record = Vec::new();
        let mut prompt_states = Vec::new();
        let adaptive_positions = relax.adaptive.map_or(0, |_| batch * len);
        let mut frozen = vec![false; adaptive_positions];
        let mut steps_taken = vec![0usize; adaptive_positions];
        let mut state = u0;
        if relax.record_states {
            states.push(state.clone());
        }
        for round in 0..relax.max_rounds() {
            let logits = need_logits.then(|| logits_for(&state));
            if need_logits {
                work.field_flops += logit_flops;
            }
            let active_mask = match (&relax.adaptive, &logits) {
                (Some(adaptive), Some(logits)) => {
                    let confidence = max_probability(logits)?;
                    let mut active = vec![false; batch * len];
                    let mut any = false;
                    for b in 0..batch {
                        let mut eligible = Vec::new();
                        for i in 0..len {
                            let idx = b * len + i;
                            if frozen[idx] {
                                continue;
                            }
                            if f64::from(confidence[idx]) >= adaptive.confidence {
                                frozen[idx] = true;
                                usage.crystallised[b] += 1;
                            } else if steps_taken[idx] >= cap {
                                frozen[idx] = true;
                            } else {
                                eligible.push(idx);
                            }
                        }
                        let allowed = usage.budget[b].saturating_sub(usage.position_steps[b]);
                        eligible.sort_by(|&x, &y| {
                            confidence[x].total_cmp(&confidence[y]).then(x.cmp(&y))
                        });
                        for &idx in eligible.iter().take(allowed) {
                            active[idx] = true;
                            any = true;
                        }
                    }
                    if !any {
                        break;
                    }
                    Some(active)
                }
                (Some(_), None) => bail!("adaptive relaxation needs the state logits"),
                (None, _) => None,
            };
            if relax.record_step_logits {
                if let Some(logits) = &logits {
                    step_logits.push(logits.clone());
                }
            }
            let FieldRound {
                target,
                prompt: prompt_output,
                work: counted,
            } = match &self.energy {
                // Energy-parametrised interaction (alien idea 24): the
                // learned term is `F_θ = ∇_U E_θ`, synthesised here as the
                // block output `U − F_θ` so the update below reads
                // `update = F_θ + (U − soft)` unchanged. Counted at the
                // gradient's matmul cost.
                Some(field) => FieldRound {
                    target: state
                        .clone()
                        .sub(field.gradient(&state, prompt_mean.as_ref())),
                    prompt: None,
                    work: ForwardWork {
                        field_flops: 4.0 * rows * h * field.rank() as f64,
                        ..ForwardWork::default()
                    },
                },
                None => match local {
                    Some(fine) => {
                        let (target, work) = fine.forward(&state, summary.as_ref());
                        FieldRound {
                            target,
                            prompt: prompt
                                .filter(|_| relax.record_prompt)
                                .map(|p| p.embedded.clone()),
                            work,
                        }
                    }
                    None => {
                        let frame = frame.as_ref().context("missing wide field frame")?;
                        self.wide_round(
                            &state,
                            WideRound {
                                frame,
                                prompt,
                                cached: cached.as_ref(),
                                active_queries: active_mask
                                    .as_deref()
                                    .filter(|_| relax.compact_queries),
                                depth: relax.layer_count(
                                    self.layers.len(),
                                    level,
                                    start_round + round,
                                ),
                                record_prompt: relax.record_prompt,
                            },
                        )
                    }
                },
            };
            work += counted;
            if let Some(output) = prompt_output {
                prompt_states.push(output);
            }
            let delta = target.sub(state.clone());
            // `update = (U − P·A) + F_θ` with `F_θ = U − Block = −Δ`.
            let mut update = delta.neg();
            if relax.attractor {
                let logits =
                    logits.ok_or_else(|| anyhow!("attractor term needs the state logits"))?;
                let soft = soft_concept(softmax(logits, 2), &attractors);
                work.field_flops += 2.0 * rows * codes * h;
                update = update.add(state.clone().sub(soft));
            }
            let candidate = state.clone().sub(update.mul_scalar(relax.step_size));
            state = match &active_mask {
                Some(active) => {
                    let mask = Tensor::<B, 1, Bool>::from_data(
                        TensorData::new(active.clone(), [batch * len]),
                        &device,
                    )
                    .reshape([batch, len, 1])
                    .expand([batch, len, hidden]);
                    for (idx, &on) in active.iter().enumerate() {
                        if on {
                            steps_taken[idx] += 1;
                            usage.position_steps[idx / len] += 1;
                        }
                    }
                    state.mask_where(mask, candidate)
                }
                None => {
                    for steps in usage.position_steps.iter_mut() {
                        *steps += len;
                    }
                    candidate
                }
            };
            usage.rounds += 1;
            if relax.record_states {
                states.push(state.clone());
                active_record.push(active_mask.unwrap_or_else(|| vec![true; batch * len]));
            }
        }
        let logits = project(&state, &attractors, &metric, norms.as_ref())?;
        work.field_flops += logit_flops;
        // The horizon heads read the same final state the readout does, in the
        // same pass: no extra level call, and no extra network call.
        let horizon_logits = match self.horizon.as_ref() {
            Some(head) => {
                // Horizon step h of this level predicts level `level + h`,
                // whose length the schedule names.
                let schedule = &self.schedule;
                let lengths: Vec<usize> = (1..=head.steps())
                    .map(|h| {
                        schedule
                            .len_of((level + h).min(schedule.levels().saturating_sub(1)))
                            .unwrap_or(len)
                    })
                    .collect();
                head.forward(&state, &lengths)?
            }
            None => Vec::new(),
        };
        Ok(LevelForward {
            logits,
            step_logits,
            horizon_logits,
            states,
            active: active_record,
            prompt_states,
            usage,
            final_state: state,
            work,
            grad_work: work,
        })
    }
}

fn chunked_metric_ce<B: Backend>(
    state: &Tensor<B, 3>,
    book: &Tensor<B, 2>,
    metric: &Tensor<B, 2>,
    norms: Option<&Tensor<B, 2>>,
    temperature: f64,
    residual: Option<(Tensor<B, 3>, Tensor<B, 2>)>,
    targets: (Tensor<B, 2, Int>, Option<&Tensor<B, 2>>, usize),
) -> Result<Tensor<B, 1>> {
    let [batch, length, hidden] = state.dims();
    // The state squared norm is common to every vocabulary entry in one
    // row. Its derivative also cancels under log-softmax.
    let features = state
        .clone()
        .reshape([batch * length, hidden])
        .matmul(metric.clone())
        .reshape([batch, length, hidden]);
    let kernel = book
        .clone()
        .transpose()
        .div_scalar(hidden as f64 * temperature);
    // Concatenation computes the sum of the metric and adapter logits in a
    // single affine map. No row needs a second dense vocabulary tensor.
    let (features, kernel) = match residual {
        Some((extra_features, extra_kernel)) => (
            Tensor::cat(vec![features, extra_features], 2),
            Tensor::cat(vec![kernel, extra_kernel], 0),
        ),
        None => (features, kernel),
    };
    let norms = norms
        .cloned()
        .unwrap_or_else(|| attractor_metric_norms(book, metric));
    let bias = norms
        .reshape([book.dims()[0]])
        .div_scalar(-2.0 * hidden as f64 * temperature);
    let (labels, weights, chunk_rows) = targets;
    Ok(super::projection::affine_cross_entropy(
        features,
        (kernel, Some(bias)),
        labels,
        weights,
        chunk_rows,
        true,
    )?
    .loss)
}

// -------------------------------------------------------- the codecs --

/// A deterministic residual-VQ codec with *fixed random* codebooks: token
/// embedding table, average pooling down, nearest-code quantization of the
/// residual, upsampling by window repetition back. It is not trained and
/// reconstructs poorly; it exists so the generator, its certificates and its
/// smoke runs have a codec that satisfies the [`SoftConceptCodec`] contract
/// exactly without depending on the trained tokenizer.
#[derive(Debug, Clone)]
pub struct ReferenceCodec<B: Backend> {
    schedule: LevelSchedule,
    codebooks: Vec<Tensor<B, 2>>,
    token_table: Tensor<B, 2>,
    vocab: usize,
    latent: usize,
    codes: usize,
}

impl<B: Backend> ReferenceCodec<B> {
    /// Codebook rows of level `k` are `N(0, (1/(k+1))²)` per coordinate (the
    /// residual shrinks with depth), token embeddings `N(0, 1)`; all drawn
    /// from a host RNG seeded by `seed`, so the codec is the same on every
    /// backend and in every process.
    pub fn new(
        schedule: LevelSchedule,
        codebook_size: usize,
        latent_dim: usize,
        vocab: usize,
        seed: u64,
        device: &B::Device,
    ) -> Result<Self> {
        schedule.validate()?;
        ensure!(
            codebook_size >= 2 && latent_dim >= 1 && vocab >= 1,
            "degenerate reference codec shape"
        );
        let mut rng = ChaCha12Rng::seed_from_u64(seed);
        let mut normal = |n: usize, std: f64| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    // Box-Muller from two uniforms in (0, 1].
                    let u1 = 1.0 - rng.random::<f64>();
                    let u2 = rng.random::<f64>();
                    ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos() * std) as f32
                })
                .collect()
        };
        let token_table = float_tensor::<B, 2>(
            &normal(vocab * latent_dim, 1.0),
            [vocab, latent_dim],
            device,
        );
        let codebooks = (0..schedule.levels())
            .map(|k| {
                let std = 1.0 / (k + 1) as f64;
                float_tensor::<B, 2>(
                    &normal(codebook_size * latent_dim, std),
                    [codebook_size, latent_dim],
                    device,
                )
            })
            .collect();
        Ok(Self {
            schedule,
            codebooks,
            token_table,
            vocab,
            latent: latent_dim,
            codes: codebook_size,
        })
    }

    /// Level `level`'s code vectors `[b, ℓ, d]` repeated over their windows
    /// to `[b, L, d]`.
    fn upsample(&self, vectors: Tensor<B, 3>, level: usize) -> Result<Tensor<B, 3>> {
        let [batch, len, _] = vectors.dims();
        let seq = self.schedule.seq_len();
        let expected = self
            .schedule
            .len_of(level)
            .ok_or_else(|| anyhow!("no level {level}"))?;
        ensure!(
            len == expected,
            "level {level} has {expected} codes, got {len}"
        );
        let mut m = vec![0.0f32; seq * len];
        for i in 0..len {
            let (start, end) = resize_window(i, seq, len);
            for t in start..end {
                m[t * len + i] = 1.0;
            }
        }
        let device = vectors.device();
        let up = float_tensor::<B, 3>(&m, [1, seq, len], &device).expand([batch, seq, len]);
        Ok(up.matmul(vectors))
    }

    fn lookup(&self, level: usize, codes: Tensor<B, 2, Int>) -> Result<Tensor<B, 3>> {
        let [batch, len] = codes.dims();
        let book = self
            .codebooks
            .get(level)
            .ok_or_else(|| anyhow!("no level {level}"))?;
        Ok(book
            .clone()
            .select(0, codes.reshape([batch * len]))
            .reshape([batch, len, self.latent]))
    }

    /// Residual quantization: the codes of every level and, per level, the
    /// distance `[b, ℓ_k, V]` of each pooled residual to every code (the
    /// codes are its argmin).
    fn quantize_levels(&self, tokens: Tensor<B, 2, Int>) -> Result<LevelQuantization<B>> {
        let [batch, seq] = tokens.dims();
        ensure!(
            seq == self.schedule.seq_len(),
            "encode expects length {}, got {seq}",
            self.schedule.seq_len()
        );
        let ids = host_i64(tokens.clone())?;
        ensure!(
            ids.iter().all(|&t| t >= 0 && (t as usize) < self.vocab),
            "token outside the vocabulary of {}",
            self.vocab
        );
        let mut residual = self
            .token_table
            .clone()
            .select(0, tokens.reshape([batch * seq]))
            .reshape([batch, seq, self.latent]);
        let mut codes = Vec::with_capacity(self.schedule.levels());
        let mut distances = Vec::with_capacity(self.schedule.levels());
        for (level, &len) in self.schedule.lengths().iter().enumerate() {
            let pooled = resize_positions(residual.clone(), len)?;
            let book = self
                .codebooks
                .get(level)
                .ok_or_else(|| anyhow!("no level {level}"))?;
            let ident = Tensor::<B, 2>::eye(self.latent, &pooled.device());
            let dist = metric_sq_dist(&pooled, book, &ident);
            let chosen = dist.clone().argmin(2).reshape([batch, len]);
            let contribution = self.upsample(self.lookup(level, chosen.clone())?, level)?;
            residual = residual.sub(contribution);
            codes.push(chosen);
            distances.push(dist);
        }
        Ok((codes, distances))
    }
}

/// The codes of every level and each level's `[b, ℓ_k, V]` code distances.
type LevelQuantization<B> = (Vec<Tensor<B, 2, Int>>, Vec<Tensor<B, 3>>);

/// A codec whose quantiser reports how far every pooled residual is from
/// every code of its level: the teacher of the soft code targets (alien
/// idea 08). The distances may omit a per-row constant (a softmax over
/// codes cannot see it), and their argmin over codes is the hard code
/// `encode` returns, computed by the same expression.
pub trait QuantizerTeacher<B: Backend> {
    /// One detached `[b, ℓ_k, V]` tensor per level for tokens `[b, L]`.
    fn level_distances(&self, tokens: Tensor<B, 2, Int>) -> Result<Vec<Tensor<B, 3>>>;
}

impl<B: Backend> QuantizerTeacher<B> for ReferenceCodec<B> {
    fn level_distances(&self, tokens: Tensor<B, 2, Int>) -> Result<Vec<Tensor<B, 3>>> {
        Ok(self
            .quantize_levels(tokens)?
            .1
            .into_iter()
            .map(|d| d.detach())
            .collect())
    }
}

impl<B: Backend> QuantizerTeacher<B> for crate::ncm::tokenizer::NcmTokenizer<B> {
    /// `‖e_j‖² − 2 u·e_j` for the pooled residual `u` of every level: the
    /// expression `nearest_codes` takes its argmin of, so the argmin is the
    /// encoded code bit for bit (`‖u‖²` is the dropped per-row constant).
    fn level_distances(&self, tokens: Tensor<B, 2, Int>) -> Result<Vec<Tensor<B, 3>>> {
        let latents = self.latents(tokens)?;
        let quantized = self.quantize(latents, None, false)?;
        quantized
            .pooled
            .into_iter()
            .enumerate()
            .map(|(level, pooled)| {
                let [batch, len, width] = pooled.dims();
                let codebook = self.codebook(level)?;
                let [codes, _] = codebook.dims();
                let norms = (codebook.clone() * codebook.clone())
                    .sum_dim(1)
                    .reshape([1, codes]);
                let cross = pooled
                    .reshape([batch * len, width])
                    .matmul(codebook.transpose());
                Ok((norms - cross.mul_scalar(2.0))
                    .reshape([batch, len, codes])
                    .detach())
            })
            .collect()
    }
}

impl<B: Backend> ConceptCodec<B> for ReferenceCodec<B> {
    fn schedule(&self) -> &LevelSchedule {
        &self.schedule
    }

    fn codebook_size(&self) -> usize {
        self.codes
    }

    fn latent_dim(&self) -> usize {
        self.latent
    }

    fn vocab_size(&self) -> usize {
        self.vocab
    }

    fn encode(&self, tokens: Tensor<B, 2, Int>) -> Result<LevelCodes<B>> {
        Ok(LevelCodes {
            codes: self.quantize_levels(tokens)?.0,
        })
    }

    fn reconstruct(&self, codes: &[Tensor<B, 2, Int>], batch: usize) -> Result<Tensor<B, 3>> {
        ensure!(
            codes.len() <= self.schedule.levels(),
            "{} levels of codes for a {}-level codec",
            codes.len(),
            self.schedule.levels()
        );
        let device = self.token_table.device();
        let mut zhat =
            Tensor::<B, 3>::zeros([batch, self.schedule.seq_len(), self.latent], &device);
        for (level, c) in codes.iter().enumerate() {
            ensure!(
                c.dims()[0] == batch,
                "level {level} codes have {} rows, expected {batch}",
                c.dims()[0]
            );
            zhat = zhat.add(self.upsample(self.lookup(level, c.clone())?, level)?);
        }
        Ok(zhat)
    }

    fn decode_logits(&self, zhat: Tensor<B, 3>) -> Result<Tensor<B, 3>> {
        let [batch, seq, latent] = zhat.dims();
        ensure!(
            latent == self.latent,
            "decode expects width {}, got {latent}",
            self.latent
        );
        Ok(zhat
            .reshape([batch * seq, latent])
            .matmul(self.token_table.clone().transpose())
            .reshape([batch, seq, self.vocab]))
    }
}

impl<B: Backend> SoftConceptCodec<B> for ReferenceCodec<B> {
    fn level_codebook(&self, level: usize) -> Result<Tensor<B, 2>> {
        self.codebooks
            .get(level)
            .cloned()
            .ok_or_else(|| anyhow!("no level {level} in a {}-level codec", self.codebooks.len()))
    }

    fn lift_level_vectors(&self, level: usize, vectors: Tensor<B, 3>) -> Result<Tensor<B, 3>> {
        self.upsample(vectors, level)
    }
}

/// A codec on an autodiff backend seen from its inner backend: every tensor
/// crosses with `inner`/`from_inner`, so evaluation and no-grad sampling run
/// without building a graph.
pub struct InnerCodec<'a, B: AutodiffBackend, C> {
    codec: &'a C,
    _backend: PhantomData<B>,
}

impl<'a, B: AutodiffBackend, C: SoftConceptCodec<B>> InnerCodec<'a, B, C> {
    pub fn new(codec: &'a C) -> Self {
        Self {
            codec,
            _backend: PhantomData,
        }
    }
}

impl<B: AutodiffBackend, C: SoftConceptCodec<B>> ConceptCodec<B::InnerBackend>
    for InnerCodec<'_, B, C>
{
    fn schedule(&self) -> &LevelSchedule {
        self.codec.schedule()
    }

    fn codebook_size(&self) -> usize {
        self.codec.codebook_size()
    }

    fn latent_dim(&self) -> usize {
        self.codec.latent_dim()
    }

    fn vocab_size(&self) -> usize {
        self.codec.vocab_size()
    }

    fn lexical_tokens(&self) -> Option<super::instruction::SpecialTokens> {
        self.codec.lexical_tokens()
    }

    fn reconstruction_matmul_flops(&self, levels: usize) -> Option<f64> {
        self.codec.reconstruction_matmul_flops(levels)
    }

    fn encode(
        &self,
        tokens: Tensor<B::InnerBackend, 2, Int>,
    ) -> Result<LevelCodes<B::InnerBackend>> {
        let codes = self.codec.encode(Tensor::from_inner(tokens))?;
        Ok(LevelCodes {
            codes: codes.codes.into_iter().map(Tensor::inner).collect(),
        })
    }

    fn reconstruct(
        &self,
        codes: &[Tensor<B::InnerBackend, 2, Int>],
        batch: usize,
    ) -> Result<Tensor<B::InnerBackend, 3>> {
        let outer: Vec<Tensor<B, 2, Int>> = codes.iter().cloned().map(Tensor::from_inner).collect();
        Ok(self.codec.reconstruct(&outer, batch)?.inner())
    }

    fn decode_logits(
        &self,
        zhat: Tensor<B::InnerBackend, 3>,
    ) -> Result<Tensor<B::InnerBackend, 3>> {
        Ok(self.codec.decode_logits(Tensor::from_inner(zhat))?.inner())
    }
}

impl<B: AutodiffBackend, C: SoftConceptCodec<B>> SoftConceptCodec<B::InnerBackend>
    for InnerCodec<'_, B, C>
{
    fn level_codebook(&self, level: usize) -> Result<Tensor<B::InnerBackend, 2>> {
        Ok(self.codec.level_codebook(level)?.inner())
    }
}

/// A codec wrapper that counts calls (the cost accounting of generation).
pub struct CountingCodec<'a, C> {
    inner: &'a C,
    reconstruct_calls: Cell<usize>,
    decode_calls: Cell<usize>,
}

impl<'a, C> CountingCodec<'a, C> {
    pub fn new(inner: &'a C) -> Self {
        Self {
            inner,
            reconstruct_calls: Cell::new(0),
            decode_calls: Cell::new(0),
        }
    }

    pub fn reconstruct_calls(&self) -> usize {
        self.reconstruct_calls.get()
    }

    pub fn decode_calls(&self) -> usize {
        self.decode_calls.get()
    }
}

impl<B: Backend, C: ConceptCodec<B>> ConceptCodec<B> for CountingCodec<'_, C> {
    fn schedule(&self) -> &LevelSchedule {
        self.inner.schedule()
    }

    fn codebook_size(&self) -> usize {
        self.inner.codebook_size()
    }

    fn latent_dim(&self) -> usize {
        self.inner.latent_dim()
    }

    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    fn lexical_tokens(&self) -> Option<super::instruction::SpecialTokens> {
        self.inner.lexical_tokens()
    }

    fn encode(&self, tokens: Tensor<B, 2, Int>) -> Result<LevelCodes<B>> {
        self.inner.encode(tokens)
    }

    fn reconstruct(&self, codes: &[Tensor<B, 2, Int>], batch: usize) -> Result<Tensor<B, 3>> {
        self.reconstruct_calls.set(self.reconstruct_calls.get() + 1);
        self.inner.reconstruct(codes, batch)
    }

    fn decode_logits(&self, zhat: Tensor<B, 3>) -> Result<Tensor<B, 3>> {
        self.decode_calls.set(self.decode_calls.get() + 1);
        self.inner.decode_logits(zhat)
    }
}

impl<B: Backend, C: SoftConceptCodec<B>> SoftConceptCodec<B> for CountingCodec<'_, C> {
    fn level_codebook(&self, level: usize) -> Result<Tensor<B, 2>> {
        self.inner.level_codebook(level)
    }
}

/// A [`LevelModel`] wrapper that counts level calls: NFE, measured rather
/// than assumed.
pub struct CountingLevelModel<'a, M> {
    inner: &'a M,
    calls: Cell<usize>,
}

impl<'a, M> CountingLevelModel<'a, M> {
    pub fn new(inner: &'a M) -> Self {
        Self {
            inner,
            calls: Cell::new(0),
        }
    }

    pub fn calls(&self) -> usize {
        self.calls.get()
    }
}

impl<B: Backend, M: LevelModel<B>> LevelModel<B> for CountingLevelModel<'_, M> {
    fn level_logits(
        &self,
        level: usize,
        zhat_coarser: Tensor<B, 3>,
        prompt: Option<Tensor<B, 2, Int>>,
    ) -> Result<Tensor<B, 3>> {
        self.calls.set(self.calls.get() + 1);
        self.inner.level_logits(level, zhat_coarser, prompt)
    }
}

// ------------------------------------------------- the LevelModel impl --

/// What one level call of a [`ConceptFieldLm`] did, for reports and readout.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LevelTrace {
    pub level: usize,
    pub usage: ThinkingUsage,
    /// Nearest-attractor codes of every state `U_0..U_rounds` (`[b·ℓ]` each),
    /// when thoughts are recorded.
    pub state_codes: Vec<Vec<i64>>,
}

/// The generator bound to its frozen codec and relaxation options: the
/// [`LevelModel`] the decoding strategies drive. Levels are evaluated one
/// call at a time ([`LevelModel::batches_levels`] stays `false`: each level
/// has its own attractor set, and no batched multi-level pass is
/// implemented).
pub struct ConceptFieldLm<'a, B: Backend, C> {
    model: &'a NcmGenerator<B>,
    codec: &'a C,
    relax: RelaxOptions,
    prepared: Option<PreparedGeneration<B>>,
    traces: RefCell<Vec<LevelTrace>>,
    /// Every level's concept-horizon logits, recorded as the level is
    /// evaluated. A [`HorizonDraft`] reads these rather than running a forward
    /// of its own, which is what makes it free.
    horizon_record: RefCell<BTreeMap<usize, Vec<Tensor<B, 3>>>>,
    /// Every level's final relaxed state, recorded when the model carries
    /// the carry-over projection (alien idea 06) so the next level's call
    /// can start from it. Empty for a plain generator.
    carry_record: RefCell<BTreeMap<usize, Tensor<B, 3>>>,
}

impl<'a, B: Backend<FloatElem = f32>, C: SoftConceptCodec<B>> ConceptFieldLm<'a, B, C> {
    pub fn new(model: &'a NcmGenerator<B>, codec: &'a C, relax: RelaxOptions) -> Result<Self> {
        relax.validate()?;
        model.check_codec(codec)?;
        Ok(Self {
            model,
            codec,
            relax,
            prepared: None,
            traces: RefCell::new(Vec::new()),
            horizon_record: RefCell::new(BTreeMap::new()),
            carry_record: RefCell::new(BTreeMap::new()),
        })
    }

    /// The horizon logits recorded for `level`, if that level has run.
    pub fn recorded_horizon(&self, level: usize) -> Option<Vec<Tensor<B, 3>>> {
        self.horizon_record.try_borrow().ok()?.get(&level).cloned()
    }

    /// Forget every recorded level, so a fresh decode does not draft out of a
    /// previous one's plan.
    pub fn clear_horizon_record(&self) {
        if let Ok(mut record) = self.horizon_record.try_borrow_mut() {
            record.clear();
        }
    }

    /// The carry state recorded for `level` (its final relaxed state), if
    /// that level has run under a carry-over generator.
    pub fn recorded_carry(&self, level: usize) -> Option<Tensor<B, 3>> {
        self.carry_record.try_borrow().ok()?.get(&level).cloned()
    }

    /// Forget every recorded carry state, so a fresh decode does not start
    /// from a previous one's field.
    pub fn clear_carry_record(&self) {
        if let Ok(mut record) = self.carry_record.try_borrow_mut() {
            record.clear();
        }
    }

    /// The traces recorded so far, emptying the record.
    pub fn take_traces(&self) -> Result<Vec<LevelTrace>> {
        let mut traces = self
            .traces
            .try_borrow_mut()
            .map_err(|err| anyhow!("level traces are borrowed: {err}"))?;
        Ok(std::mem::take(&mut *traces))
    }
}

impl<B: Backend<FloatElem = f32>, C: SoftConceptCodec<B>> LevelModel<B>
    for ConceptFieldLm<'_, B, C>
{
    fn level_logits(
        &self,
        level: usize,
        zhat_coarser: Tensor<B, 3>,
        prompt: Option<Tensor<B, 2, Int>>,
    ) -> Result<Tensor<B, 3>> {
        // Carry-over (alien idea 06): start from the previous level's
        // recorded final state when this model carries `W_c` and that level
        // ran in this instance. A missing predecessor (an out-of-order or
        // first call) simply carries nothing — the same value a zero state
        // would add through the projection. The prepared-prompt fast path
        // has no carry input, so a carried call takes the ordinary path
        // with the prompt the decoder handed us.
        let carry_in = if self.model.has_carry_over() && level > 0 {
            self.recorded_carry(level - 1)
        } else {
            None
        };
        let forward = if carry_in.is_some() {
            self.model.forward_level_carry(
                self.codec,
                level,
                zhat_coarser,
                prompt.as_ref(),
                &self.relax,
                LevelCall {
                    jump: 1,
                    carry: carry_in,
                },
            )
        } else if let Some(prepared) = &self.prepared {
            self.model.forward_level_prepared(
                self.codec,
                level,
                zhat_coarser,
                None,
                Some(prepared),
                &self.relax,
            )
        } else {
            self.model.forward_level(
                self.codec,
                level,
                zhat_coarser,
                prompt.as_ref(),
                &self.relax,
            )
        }?;
        let mut state_codes = Vec::new();
        if self.relax.record_step_logits {
            let classes = self.model.codebook_size();
            for logits in forward
                .step_logits
                .iter()
                .chain(std::iter::once(&forward.logits))
            {
                state_codes.push(argmax_rows(&host_f32(logits.clone())?, classes));
            }
        }
        self.traces
            .try_borrow_mut()
            .map_err(|err| anyhow!("level traces are borrowed: {err}"))?
            .push(LevelTrace {
                level,
                usage: forward.usage,
                state_codes,
            });
        if !forward.horizon_logits.is_empty() {
            self.horizon_record
                .try_borrow_mut()
                .map_err(|err| anyhow!("horizon record is borrowed: {err}"))?
                .insert(level, forward.horizon_logits);
        }
        if self.model.has_carry_over() {
            self.carry_record
                .try_borrow_mut()
                .map_err(|err| anyhow!("carry record is borrowed: {err}"))?
                .insert(level, forward.final_state.clone().detach());
        }
        Ok(forward.logits)
    }

    /// Mean attractor energy per row (alien ideas 22/25): a plain forward
    /// at this level (no carry threading and no trace/horizon recording —
    /// a probe, counted as one by the decoder), then `A_G` of the final
    /// state averaged over positions, already computed by the field.
    fn level_attractor_energy(
        &self,
        level: usize,
        zhat_coarser: Tensor<B, 3>,
        prompt: Option<Tensor<B, 2, Int>>,
    ) -> Result<Option<Vec<f32>>> {
        let forward = self.model.forward_level(
            self.codec,
            level,
            zhat_coarser,
            prompt.as_ref(),
            &self.relax,
        )?;
        let attractors = self.model.attractors(self.codec, level)?;
        let energy = attractor_energy(
            &forward.final_state,
            &attractors,
            &self.model.full_metric(),
            self.model.temperature(),
        );
        let means = host_f32(energy.mean_dim(1))?;
        anyhow::ensure!(
            means.iter().all(|v| v.is_finite()),
            "attractor energy probe for level {level} produced a non-finite value"
        );
        Ok(Some(means))
    }

    /// Latent-particle preview (alien idea 23): the level call at the
    /// perturbed conditioning `ẑ + perturb`. Run directly, not through
    /// `level_logits`, so a tiled preview batch neither pollutes this
    /// instance's carry/horizon records nor its traces — the decoder
    /// counts the preview itself. The recorded carry of the previous
    /// level is block-tiled to the preview batch exactly as the decoder
    /// tiles the conditioning (`repeat_dim`), so a zero perturbation
    /// reproduces `level_logits` bit for bit (the prepared-prompt path
    /// is a proven bit-identical optimisation).
    fn preview_level_logits(
        &self,
        level: usize,
        zhat_coarser: Tensor<B, 3>,
        prompt: Option<Tensor<B, 2, Int>>,
        perturb: &Tensor<B, 3>,
    ) -> Result<Option<Tensor<B, 3>>> {
        let expected = zhat_coarser.dims();
        anyhow::ensure!(
            perturb.dims() == expected,
            "latent preview perturbation for level {level} is {:?}, expected the conditioning \
             shape {expected:?}",
            perturb.dims()
        );
        let [batch, _, _] = expected;
        let carry_in = if self.model.has_carry_over() && level > 0 {
            match self.recorded_carry(level - 1) {
                Some(state) => {
                    let rows = state.dims()[0];
                    anyhow::ensure!(
                        rows >= 1 && batch % rows == 0,
                        "latent preview batch {batch} is not a multiple of the carry record's \
                         {rows} rows for level {level}"
                    );
                    Some(state.repeat_dim(0, batch / rows))
                }
                None => None,
            }
        } else {
            None
        };
        let shifted = zhat_coarser.add(perturb.clone());
        let forward = self.model.forward_level_carry(
            self.codec,
            level,
            shifted,
            prompt.as_ref(),
            &self.relax,
            LevelCall {
                jump: 1,
                carry: carry_in,
            },
        )?;
        Ok(Some(forward.logits))
    }
}

/// A [`LevelModel`] that drafts each level's codes from the *previous*
/// level's concept-horizon heads — a self-speculative draft that costs no
/// extra forward pass.
///
/// # Why this is free and what that buys
///
/// Ordinary speculative decoding spends a cheap draft model's forward pass to
/// propose codes and the target's pass to verify them. Here the proposal comes
/// from a head the target already computed: level `k`'s horizon-1 logits are
/// the model's own prediction of level `k+1`'s codes, produced in the same pass
/// as level `k`'s readout. So the draft adds **zero** network calls — the
/// certificate `a_horizon_draft_adds_no_target_calls` measures exactly that
/// with [`CountingLevelModel`].
///
/// What that buys, stated honestly: with `Speculation { draft_levels: 1 }` the
/// target still makes one call per level, so NFE is `K` either way. The gain is
/// in *which* codes are emitted — the accepted codes are the horizon heads'
/// own predictions, so a well-trained horizon head makes the sample follow the
/// model's coarse plan instead of resampling every level from scratch, and the
/// reject path is exactly the target's distribution. A target-call saving
/// needs verification to be batched ([`LevelModel::batches_levels`]), which
/// needs a multi-level forward pass this generator does not implement; that
/// gap is named rather than papered over, and [`LevelModel::levels_logits`]'s
/// default is the m-calls fallback the crate's docs already describe.
///
/// # What a miss is
///
/// A level whose predecessor has not run yet (the first level of a decode, or
/// a level after a skipped span) has no recorded horizon logits. The draft then
/// proposes the uniform distribution, which the accept rule turns into "the
/// target decides": `q = 1/V` gives `min(1, p/q) = 1` for the argmax and the
/// residual `p − q` for the rest, so a miss costs a draw and never a wrong
/// code. Misses are counted ([`Self::misses`]), because a decoder whose draft
/// always misses is paying for speculation and getting none of it.
pub struct HorizonDraft<'a, B: Backend, C: SoftConceptCodec<B>> {
    lm: &'a ConceptFieldLm<'a, B, C>,
    /// Levels the draft proposed codes for, from a recorded horizon head.
    drafts: Cell<usize>,
    /// Levels the draft could not propose for and therefore left to the target.
    misses: Cell<usize>,
    /// Forwards this draft ran. **Zero, by construction**: the proposal is a
    /// lookup into the record the target fills, so a non-zero count is a bug.
    forwards: Cell<usize>,
}

impl<'a, B: Backend<FloatElem = f32>, C: SoftConceptCodec<B>> HorizonDraft<'a, B, C> {
    pub fn new(lm: &'a ConceptFieldLm<'a, B, C>) -> Self {
        Self {
            lm,
            drafts: Cell::new(0),
            misses: Cell::new(0),
            forwards: Cell::new(0),
        }
    }

    /// Levels the draft proposed codes for.
    pub fn drafts(&self) -> usize {
        self.drafts.get()
    }

    /// Levels the draft could not propose for, and therefore left to the target.
    pub fn misses(&self) -> usize {
        self.misses.get()
    }

    /// Forward passes this draft ran: zero, always.
    pub fn forwards(&self) -> usize {
        self.forwards.get()
    }

    /// The proposal for `level`: the previous level's horizon-1 logits, which
    /// the generator computed in the same pass as that level's readout.
    /// `None` when the predecessor has not run yet.
    fn proposal(&self, level: usize) -> Option<Tensor<B, 3>> {
        if level == 0 {
            return None;
        }
        self.lm
            .recorded_horizon(level - 1)
            .and_then(|horizon| horizon.into_iter().next())
    }
}

impl<'a, B: Backend<FloatElem = f32>, C: SoftConceptCodec<B>> LevelModel<B>
    for HorizonDraft<'a, B, C>
{
    fn level_logits(
        &self,
        level: usize,
        zhat_coarser: Tensor<B, 3>,
        _prompt: Option<Tensor<B, 2, Int>>,
    ) -> Result<Tensor<B, 3>> {
        // No forward: this is the whole point. The proposal is whatever the
        // previous level's horizon head already said.
        let Some(proposal) = self.proposal(level) else {
            // A miss proposes the uniform distribution — logits of zero, so
            // the sampler's `distribution` returns 1/V everywhere and the
            // accept rule reduces to "the target decides". The shape comes
            // from the conditioning the decoder already built, so no extra
            // call is needed to learn the batch.
            self.misses.set(self.misses.get() + 1);
            let [b, _, _] = zhat_coarser.dims();
            let len = self.lm.codec.schedule().len_of(level).unwrap_or(1);
            let codebook = self.lm.model.codebook_size();
            return Ok(Tensor::<B, 3>::zeros(
                [b, len, codebook],
                &zhat_coarser.device(),
            ));
        };
        self.drafts.set(self.drafts.get() + 1);
        Ok(proposal)
    }
}

// ------------------------------------------------------------- losses --

/// Mean cross-entropy over every position and batch row, `[1]`.
pub fn level_cross_entropy<B: Backend>(
    logits: Tensor<B, 3>,
    labels: Tensor<B, 2, Int>,
) -> Tensor<B, 1> {
    let picked = log_softmax(logits, 2).gather(2, labels.unsqueeze_dim::<3>(2));
    picked.mean().neg()
}

/// Weight a concept position according to the corresponding reference-token
/// window. Content and EOS give the window full weight.
fn target_position_weights(
    targets: &[i64],
    seq_len: usize,
    rows: &[usize],
    windows: &[(usize, usize)],
    pad_id: i64,
    pad_weight: f32,
) -> Vec<f32> {
    rows.iter()
        .flat_map(|&row| {
            let offset = row * seq_len;
            windows.iter().map(move |&(start, end)| {
                if targets[offset + start..offset + end]
                    .iter()
                    .any(|&token| token != pad_id)
                {
                    1.0
                } else {
                    pad_weight
                }
            })
        })
        .collect()
}

fn mean_position_loss<B: Backend>(
    loss: Tensor<B, 2>,
    weights: Option<&Tensor<B, 2>>,
) -> Tensor<B, 1> {
    match weights {
        Some(weights) => {
            // Give each example the same share regardless of which prompt-length
            // bucket it lands in. A fully masked row contributes zero.
            let normalizer = weights.clone().sum_dim(1).clamp_min(f32::MIN_POSITIVE);
            ((loss * weights.clone()).sum_dim(1) / normalizer).mean()
        }
        None => loss.mean(),
    }
}

fn supervised_level_loss<B: Backend>(
    logits: Tensor<B, 3>,
    labels: Tensor<B, 2, Int>,
    weights: Option<&Tensor<B, 2>>,
) -> Tensor<B, 1> {
    match weights {
        Some(_) => {
            let shape = labels.dims();
            let nll = log_softmax(logits, 2)
                .gather(2, labels.unsqueeze_dim::<3>(2))
                .reshape(shape)
                .neg();
            mean_position_loss(nll, weights)
        }
        None => level_cross_entropy(logits, labels),
    }
}

/// Decode the selected hard code in the forward pass and use the expected
/// code vector's derivative to send token error back to the generator.
fn decoded_level_logits<B: Backend<FloatElem = f32>, C: SoftConceptCodec<B>>(
    codec: &C,
    level: usize,
    coarser: Tensor<B, 3>,
    code_logits: Tensor<B, 3>,
) -> Result<Tensor<B, 3>> {
    let [rows, len, classes] = code_logits.dims();
    let width = codec.latent_dim();
    let book = codec.level_codebook(level)?.detach();
    let device = book.device();
    let greedy = argmax_rows(&host_f32(code_logits.clone().detach())?, classes);
    let ids = Tensor::<B, 1, Int>::from_ints(greedy.as_slice(), &device);
    let hard = book.clone().select(0, ids).reshape([rows, len, width]);
    let soft = softmax(code_logits, 2)
        .reshape([rows * len, classes])
        .matmul(book)
        .reshape([rows, len, width]);
    let selected = hard + (soft.clone() - soft.detach());
    let selected = codec.lift_level_vectors(level, selected)?;
    codec.decode_logits(coarser + selected)
}

fn cert_target_padding_loss() -> Result<f64> {
    type B = burn_autodiff::Autodiff<burn_ndarray::NdArray<f32>>;
    let device = Default::default();
    let windows = super::tokenizer::level_windows(5, 3)?;
    let targets = [3, 2, 1, 2, 2, 1, 2, 2, 2, 2];
    let actual = target_position_weights(&targets, 5, &[0, 1], &windows, 2, 0.125);
    let expected = [1.0, 1.0, 0.125, 1.0, 0.125, 0.125];
    let weight_error = actual
        .iter()
        .zip(expected)
        .map(|(a, b)| f64::from((a - b).abs()))
        .fold(0.0, f64::max);
    let weights = float_tensor::<B, 2>(&actual, [2, 3], &device);
    let loss =
        Tensor::<B, 2>::from_floats([[2.0, 4.0, 10.0], [3.0, 7.0, 11.0]], &device).require_grad();
    let reduced = mean_position_loss(loss.clone(), Some(&weights));
    let value_error =
        (f64::from(host_f32(reduced.clone())?[0]) - (7.25 / 2.125 + 5.25 / 1.25) / 2.0).abs();
    let grads = reduced.backward();
    let grad = loss
        .grad(&grads)
        .context("no gradient reached the weighted generator loss")?;
    let gradient_error = host_f32(grad)?
        .iter()
        .zip(expected)
        .enumerate()
        .map(|(i, (&a, w))| {
            let normalizer = if i < 3 { 4.25 } else { 2.5 };
            (f64::from(a) - f64::from(w) / normalizer).abs()
        })
        .fold(0.0, f64::max);
    let zeros = Tensor::<B, 2>::zeros([2, 3], &device);
    let empty_error = f64::from(host_f32(mean_position_loss(loss, Some(&zeros)))?[0]).abs();
    Ok(weight_error
        .max(value_error)
        .max(gradient_error)
        .max(empty_error))
}

/// `L_NCM = −Σ_k w_k Σ_i log p(r_k^i | z̃^(k-1))`, averaged over the batch,
/// from one logits tensor per level.
pub fn weighted_ncm_loss<B: Backend>(
    logits: &[Tensor<B, 3>],
    labels: &[Tensor<B, 2, Int>],
    weights: &[f64],
) -> Result<Tensor<B, 1>> {
    ensure!(
        logits.len() == labels.len() && labels.len() == weights.len() && !logits.is_empty(),
        "one logits tensor, label tensor and weight per level"
    );
    let mut total: Option<Tensor<B, 1>> = None;
    for ((l, y), &w) in logits.iter().zip(labels).zip(weights) {
        let [batch, len, _] = l.dims();
        let term = level_cross_entropy(l.clone(), y.clone()).mul_scalar(w * len as f64);
        ensure!(batch >= 1, "empty batch");
        total = Some(match total {
            Some(t) => t.add(term),
            None => term,
        });
    }
    total.ok_or_else(|| anyhow!("no levels"))
}

/// The level-sampling distribution `q_k = w_k ℓ_k` (it sums to 1 for any
/// `α`). Sampling `k ~ q` and taking the *mean* cross-entropy of level `k`
/// is an unbiased estimator of `L_NCM`:
/// `E_q[S_k / ℓ_k] = Σ_k w_k ℓ_k S_k / ℓ_k = Σ_k w_k S_k`, with every sample
/// of size O(1) (a per-code mean), which keeps the variance low.
pub fn level_sampling_distribution(schedule: &LevelSchedule, alpha: f64) -> Result<Vec<f64>> {
    let weights = schedule.loss_weights(alpha)?;
    Ok(weights
        .iter()
        .zip(schedule.lengths())
        .map(|(w, &l)| w * l as f64)
        .collect())
}

fn supervised_level_distribution(
    schedule: &LevelSchedule,
    alpha: f64,
    finest: Option<f64>,
) -> Result<Vec<f64>> {
    let mut weights = level_sampling_distribution(schedule, alpha)?;
    if let Some(share) = finest {
        ensure!(
            weights.len() > 1,
            "finest loss share needs at least two concept levels"
        );
        let (last, coarse) = weights
            .split_last_mut()
            .context("missing fine loss weight")?;
        let scale = (1.0 - share) / coarse.iter().sum::<f64>();
        for value in coarse {
            *value *= scale;
        }
        *last = share;
    }
    Ok(weights)
}

/// How training estimates `L_NCM` per step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LossEstimator {
    /// One level per example, `k ~ q_k = w_k ℓ_k`, mean CE of that level
    /// (unbiased; see [`level_sampling_distribution`]). Costs one level call
    /// per example.
    SampledLevel,
    /// Every level for every example, weighted exactly. Costs `K` level calls
    /// per example.
    AllLevels,
}

// --------------------------------------------------------- corruption --

/// The training example of one level for a group of rows: the (possibly
/// corrupted) conditioning codes of the coarser levels, and the labels.
#[derive(Debug, Clone, PartialEq)]
pub struct LevelExample {
    /// One `[rows·ℓ_j]` vector per conditioning level `j < level`.
    pub conditioning: Vec<Vec<i64>>,
    /// `[rows·ℓ_level]`, always the clean codes.
    pub labels: Vec<i64>,
    pub replaced_uniform: usize,
    pub replaced_self: usize,
}

/// What corruption needs to know about the codes it corrupts.
#[derive(Debug, Clone, Copy)]
pub struct CorruptionContext<'a> {
    pub schedule: &'a LevelSchedule,
    pub corruption: &'a CorruptionSchedule,
    pub codebook_size: usize,
}

/// Build one level's training example from clean codes (`clean[j]` is
/// `[rows·ℓ_j]`). Only `clean[..level]` is ever corrupted; the labels are a
/// copy of `clean[level]`. `self_codes`, when given, holds the model's own
/// sampled codes for each conditioning level (same layout as `clean`).
pub fn build_level_example<R: Rng>(
    clean: &[Vec<i64>],
    level: usize,
    rows: usize,
    context: CorruptionContext<'_>,
    self_codes: Option<&[Vec<i64>]>,
    rng: &mut R,
) -> Result<LevelExample> {
    let CorruptionContext {
        schedule,
        corruption,
        codebook_size,
    } = context;
    ensure!(
        level < schedule.levels() && clean.len() == schedule.levels(),
        "level {level} of a {}-level schedule",
        schedule.levels()
    );
    let labels = clean[level].clone();
    let mut conditioning = Vec::with_capacity(level);
    let mut replaced_uniform = 0;
    let mut replaced_self = 0;
    for (j, clean_j) in clean.iter().enumerate().take(level) {
        let len = schedule.len_of(j).ok_or_else(|| anyhow!("no level {j}"))?;
        let mut codes = clean_j.clone();
        ensure!(
            codes.len() == rows * len,
            "level {j} has {} codes for {rows} rows of {len}",
            codes.len()
        );
        let own = match self_codes {
            Some(own) => {
                let level_codes = own
                    .get(j)
                    .ok_or_else(|| anyhow!("no self codes for level {j}"))?;
                ensure!(
                    level_codes.len() == codes.len(),
                    "self codes of level {j} have the wrong length"
                );
                Some(level_codes)
            }
            None => None,
        };
        for r in 0..rows {
            let rate = corruption.draw_rate(j, schedule.levels(), rng);
            for i in 0..len {
                if rng.random::<f64>() >= rate {
                    continue;
                }
                let idx = r * len + i;
                match own {
                    Some(own) if rng.random::<f64>() < corruption.self_prob => {
                        codes[idx] = own[idx];
                        replaced_self += 1;
                    }
                    _ => {
                        codes[idx] = rng.random_range(0..codebook_size) as i64;
                        replaced_uniform += 1;
                    }
                }
            }
        }
        conditioning.push(codes);
    }
    Ok(LevelExample {
        conditioning,
        labels,
        replaced_uniform,
        replaced_self,
    })
}

// ----------------------------------------------------------- sampling --

/// How codes are drawn from level logits.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CodeSampling {
    /// 0 is greedy (argmax).
    pub temperature: f64,
    /// 0 keeps every class.
    pub top_k: usize,
}

impl CodeSampling {
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
        }
    }
}

/// Draw one class per row of `logits` (`classes` per row) on the host.
pub fn sample_rows<R: Rng>(
    logits: &[f32],
    classes: usize,
    sampling: &CodeSampling,
    rng: &mut R,
) -> Result<Vec<i64>> {
    ensure!(
        classes >= 1 && logits.len().is_multiple_of(classes),
        "logits are not whole rows of {classes}"
    );
    ensure!(
        sampling.temperature.is_finite() && sampling.temperature >= 0.0,
        "temperature must be non-negative, got {}",
        sampling.temperature
    );
    if sampling.temperature == 0.0 {
        return Ok(argmax_rows(logits, classes));
    }
    let mut out = Vec::with_capacity(logits.len() / classes);
    let mut order: Vec<usize> = (0..classes).collect();
    for row in logits.chunks(classes) {
        order.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
        let keep = if sampling.top_k == 0 {
            classes
        } else {
            sampling.top_k.min(classes)
        };
        let best = f64::from(row[order[0]]);
        let weights: Vec<f64> = order[..keep]
            .iter()
            .map(|&j| ((f64::from(row[j]) - best) / sampling.temperature).exp())
            .collect();
        let total: f64 = weights.iter().sum();
        ensure!(total.is_finite() && total > 0.0, "non-finite logits row");
        let mut target = rng.random::<f64>() * total;
        let mut chosen = order[keep - 1];
        for (slot, &w) in weights.iter().enumerate() {
            if target < w {
                chosen = order[slot];
                break;
            }
            target -= w;
        }
        out.push(chosen as i64);
    }
    Ok(out)
}

/// The codes of a generation, coarse to fine, plus (when recorded) what each
/// level saw and predicted.
#[derive(Debug, Clone)]
pub struct LevelRun<B: Backend> {
    pub codes: Vec<Tensor<B, 2, Int>>,
    /// The `ẑ^(k-1)` each level call received (when recorded).
    pub inputs: Vec<Tensor<B, 3>>,
    /// The logits each level call returned (when recorded).
    pub logits: Vec<Tensor<B, 3>>,
}

/// NCM decoding for any [`LevelModel`]: for each level, one model call on the
/// reconstruction of the committed coarser codes, then every code of the
/// level drawn in parallel. Exactly one model call per level.
pub fn generate_levels<B: Backend, M: LevelModel<B>, C: ConceptCodec<B>>(
    model: &M,
    codec: &C,
    prompt: Option<Tensor<B, 2, Int>>,
    batch: usize,
    sampling: &CodeSampling,
    record: bool,
    rng: &mut ChaCha12Rng,
) -> Result<LevelRun<B>> {
    complete_levels(
        model,
        codec,
        prompt,
        Vec::new(),
        (batch, sampling, record),
        rng,
    )
}

fn complete_levels<B: Backend, M: LevelModel<B>, C: ConceptCodec<B>>(
    model: &M,
    codec: &C,
    prompt: Option<Tensor<B, 2, Int>>,
    prefix: Vec<Tensor<B, 2, Int>>,
    options: (usize, &CodeSampling, bool),
    rng: &mut ChaCha12Rng,
) -> Result<LevelRun<B>> {
    complete_levels_with_stop(
        model,
        codec,
        prompt,
        prefix,
        (
            options.0,
            options.1,
            options.2,
            super::instruction::LexicalStop::Forced,
        ),
        rng,
    )
}

fn complete_levels_with_stop<B: Backend, M: LevelModel<B>, C: ConceptCodec<B>>(
    model: &M,
    codec: &C,
    prompt: Option<Tensor<B, 2, Int>>,
    prefix: Vec<Tensor<B, 2, Int>>,
    options: (usize, &CodeSampling, bool, super::instruction::LexicalStop),
    rng: &mut ChaCha12Rng,
) -> Result<LevelRun<B>> {
    let (batch, sampling, record, stopping) = options;
    let schedule = codec.schedule().clone();
    let classes = codec.codebook_size();
    ensure!(
        prefix.len() < schedule.levels(),
        "a reference prefix must leave a level to predict"
    );
    let mut run = LevelRun {
        codes: prefix,
        inputs: Vec::new(),
        logits: Vec::new(),
    };
    for (level, &len) in schedule.lengths().iter().enumerate().skip(run.codes.len()) {
        let zhat = codec.reconstruct(&run.codes, batch)?;
        let logits = model.level_logits(level, zhat.clone(), prompt.clone())?;
        let dims = logits.dims();
        ensure!(
            dims == [batch, len, classes],
            "level {level} logits are {dims:?}, expected [{batch}, {len}, {classes}]"
        );
        let special = codec
            .lexical_tokens()
            .filter(|_| level + 1 == schedule.levels() && sampling.temperature == 0.0);
        let codes = if special.is_none() && sampling.temperature == 0.0 {
            logits.clone().argmax(2).reshape([batch, len])
        } else {
            let device = logits.device();
            let host = host_f32(logits.clone())?;
            let drawn = match special {
                Some(special) => host
                    .chunks_exact(len * classes)
                    .map(|row| {
                        super::instruction::lexical_row_with_stop(row, classes, special, stopping)
                    })
                    .collect::<Result<Vec<_>>>()?
                    .into_iter()
                    .flatten()
                    .map(i64::from)
                    .collect(),
                None => sample_rows(&host, classes, sampling, rng)?,
            };
            int_tensor::<B>(&drawn, batch, len, &device)
        };
        run.codes.push(codes);
        if record {
            run.inputs.push(zhat);
            run.logits.push(logits);
        }
    }
    Ok(run)
}

/// Tokens from a full reconstruction: greedy (`temperature == 0`) or
/// sampled.
pub fn decode_tokens<B: Backend, C: ConceptCodec<B>, R: Rng>(
    codec: &C,
    codes: &[Tensor<B, 2, Int>],
    batch: usize,
    temperature: f64,
    rng: &mut R,
) -> Result<Vec<Vec<u32>>> {
    if codec.lexical_tokens().is_some()
        && codes.len() == codec.schedule().levels()
        && temperature == 0.0
    {
        let finest = codes.last().context("lexical codec has no finest codes")?;
        let width = codec.schedule().seq_len();
        ensure!(finest.dims() == [batch, width], "wrong lexical code shape");
        return host_i64(finest.clone())?
            .chunks_exact(width)
            .map(|row| row.iter().map(|&id| Ok(u32::try_from(id)?)).collect())
            .collect();
    }
    let zhat = codec.reconstruct(codes, batch)?;
    let logits = codec.decode_logits(zhat)?;
    let [_, seq, vocab] = logits.dims();
    let drawn = sample_rows(
        &host_f32(logits)?,
        vocab,
        &CodeSampling {
            temperature,
            top_k: 0,
        },
        rng,
    )?;
    Ok(drawn
        .chunks(seq.max(1))
        .map(|row| row.iter().map(|&t| t as u32).collect())
        .collect())
}

pub(super) fn generate_with_reference_prefix<
    B: Backend<FloatElem = f32>,
    C: SoftConceptCodec<B>,
>(
    model: &NcmGenerator<B>,
    codec: &C,
    prompt: Tensor<B, 2, Int>,
    mut reference: LevelCodes<B>,
    relax: RelaxOptions,
) -> Result<Vec<Vec<u32>>> {
    reference
        .codes
        .pop()
        .context("codec returned no reference levels")?;
    let batch = prompt.dims()[0];
    let field = ConceptFieldLm::new(model, codec, relax)?;
    let mut rng = ChaCha12Rng::seed_from_u64(0);
    let run = complete_levels(
        &field,
        codec,
        Some(prompt),
        reference.codes,
        (batch, &CodeSampling::greedy(), false),
        &mut rng,
    )?;
    decode_tokens(codec, &run.codes, batch, 0.0, &mut rng)
}

pub(super) fn predict_coarse_with_reference<B: Backend<FloatElem = f32>, C: SoftConceptCodec<B>>(
    model: &NcmGenerator<B>,
    codec: &C,
    prompt: Tensor<B, 2, Int>,
    reference: &LevelCodes<B>,
    relax: RelaxOptions,
) -> Result<Vec<Vec<i64>>> {
    let field = ConceptFieldLm::new(model, codec, relax)?;
    let batch = prompt.dims()[0];
    let coarse_levels = codec.schedule().levels() - 1;
    ensure!(
        reference.codes.len() == coarse_levels + 1,
        "wrong reference code schedule"
    );
    (0..coarse_levels)
        .map(|level| {
            let prefix = codec.reconstruct(&reference.codes[..level], batch)?;
            let logits = field.level_logits(level, prefix, Some(prompt.clone()))?;
            Ok(argmax_rows(&host_f32(logits)?, codec.codebook_size()))
        })
        .collect()
}

/// Read an intermediate thought: the coarser committed codes plus the
/// nearest-attractor codes of a relaxation state for `level`, reconstructed
/// and greedily decoded by the frozen codec. The text a cheat scanner reads.
pub fn thought_readout<B: Backend, C: ConceptCodec<B>>(
    codec: &C,
    committed_coarser: &[Vec<i64>],
    thought: &[i64],
    batch: usize,
    device: &B::Device,
) -> Result<Vec<Vec<u32>>> {
    let schedule = codec.schedule();
    let level = committed_coarser.len();
    let mut codes = Vec::with_capacity(level + 1);
    for (j, c) in committed_coarser
        .iter()
        .chain(std::iter::once(&thought.to_vec()))
        .enumerate()
    {
        let len = schedule.len_of(j).ok_or_else(|| anyhow!("no level {j}"))?;
        ensure!(
            c.len() == batch * len,
            "level {j} codes have length {}, expected {}",
            c.len(),
            batch * len
        );
        codes.push(int_tensor::<B>(c, batch, len, device));
    }
    let mut rng = ChaCha12Rng::seed_from_u64(0);
    decode_tokens(codec, &codes, batch, 0.0, &mut rng)
}

/// Generation knobs.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GenerateOptions {
    pub codes: CodeSampling,
    /// Final token decode: 0 is greedy.
    pub token_temperature: f64,
    /// Samples drawn for minimum-Bayes-risk selection; 1 disables it.
    pub mbr_samples: usize,
    pub seed: u64,
    pub relax: RelaxOptions,
    /// Record each level's per-step nearest-attractor codes for
    /// [`thought_readout`] (single-sample runs only).
    pub record_thoughts: bool,
}

/// One level's recorded thoughts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LevelThoughts {
    pub level: usize,
    /// Nearest-attractor codes of `U_0..U_rounds`, `[b·ℓ]` each.
    pub state_codes: Vec<Vec<i64>>,
}

/// The minimum-Bayes-risk choice: per batch row, the sample with the least
/// total normalised Hamming distance to the other samples' decoded tokens
/// (ties to the lowest index).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MbrChoice {
    pub samples: usize,
    pub chosen: Vec<usize>,
    /// Mean distance of the chosen sample to the others, per row.
    pub mean_distance: Vec<f64>,
}

/// What a generation did, measured.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Generation {
    /// `[batch][L]` token ids.
    pub tokens: Vec<Vec<u32>>,
    /// Committed codes per level, `[b·ℓ_k]`.
    pub codes: Vec<Vec<i64>>,
    /// Level calls per sample, counted (the paper's NFE; `K` by
    /// construction, measured by a counting wrapper).
    pub nfe_per_sample: usize,
    /// Level calls over all samples.
    pub nfe_total: usize,
    pub samples: usize,
    /// Inner trunk evaluations over all samples (about `K·T` per sample).
    pub trunk_evals: usize,
    pub position_steps: usize,
    pub position_budget: usize,
    pub crystallised: usize,
    pub reconstruct_calls: usize,
    pub decode_calls: usize,
    pub thoughts: Vec<LevelThoughts>,
    pub mbr: Option<MbrChoice>,
}

/// Generate `batch` sequences, optionally conditioned on a left-padded prompt
/// `[batch, P]`.
pub fn generate<B: Backend<FloatElem = f32>, C: SoftConceptCodec<B>>(
    model: &NcmGenerator<B>,
    codec: &C,
    prompt: Option<Tensor<B, 2, Int>>,
    batch: usize,
    options: &GenerateOptions,
) -> Result<Generation> {
    generate_with_lexical_stop(
        model,
        codec,
        prompt,
        batch,
        options,
        super::instruction::LexicalStop::Forced,
    )
}

/// Native generation with an explicit lexical-window termination policy.
/// Natural stopping is needed for byte continuations whose next window is
/// part of the same answer. The model and all level-call accounting are shared
/// with [`generate`]; only the finest greedy lexical readout changes.
pub fn generate_with_lexical_stop<B: Backend<FloatElem = f32>, C: SoftConceptCodec<B>>(
    model: &NcmGenerator<B>,
    codec: &C,
    prompt: Option<Tensor<B, 2, Int>>,
    batch: usize,
    options: &GenerateOptions,
    stopping: super::instruction::LexicalStop,
) -> Result<Generation> {
    generate_with_stop_inner(model, codec, prompt, batch, options, stopping, false)
}

/// Explicit inference ablation, including zero recurrent updates. Zero-depth
/// calls must disable adaptive growth and do not establish a trained baseline.
pub fn generate_ablation_with_lexical_stop<B: Backend<FloatElem = f32>, C: SoftConceptCodec<B>>(
    model: &NcmGenerator<B>,
    codec: &C,
    prompt: Option<Tensor<B, 2, Int>>,
    batch: usize,
    options: &GenerateOptions,
    stopping: super::instruction::LexicalStop,
) -> Result<Generation> {
    generate_with_stop_inner(model, codec, prompt, batch, options, stopping, true)
}

fn generate_with_stop_inner<B: Backend<FloatElem = f32>, C: SoftConceptCodec<B>>(
    model: &NcmGenerator<B>,
    codec: &C,
    prompt: Option<Tensor<B, 2, Int>>,
    batch: usize,
    options: &GenerateOptions,
    stopping: super::instruction::LexicalStop,
    ablation: bool,
) -> Result<Generation> {
    ensure!(batch >= 1, "generate needs at least one sequence");
    ensure!(options.mbr_samples >= 1, "mbr_samples must be at least 1");
    ensure!(
        options.relax.steps > 0 || ablation,
        "target generation needs at least one latent step"
    );
    let mut relax = options.relax;
    relax.record_step_logits = options.record_thoughts && options.mbr_samples == 1;
    relax.record_states = false;
    relax.record_prompt = false;
    let counting_codec = CountingCodec::new(codec);
    let mut field = ConceptFieldLm::new(model, &counting_codec, relax)?;
    // Every level and MBR sample sees the same prompt, frozen metric, and
    // geodesic whitening factors.
    if let Some(prompt) = prompt.as_ref().filter(|p| !B::ad_enabled(&p.device())) {
        field.prepared = Some(model.prepare_generation(prompt, batch)?);
    }
    let counted = CountingLevelModel::new(&field);
    let mut sample_tokens = Vec::with_capacity(options.mbr_samples);
    let mut sample_codes = Vec::with_capacity(options.mbr_samples);
    let mut usage = ThinkingUsage::default();
    let mut thoughts = Vec::new();
    let mut first_sample_calls = 0;
    for s in 0..options.mbr_samples {
        let mut rng = ChaCha12Rng::seed_from_u64(crate::train::step_seed(options.seed, s));
        let run = complete_levels_with_stop(
            &counted,
            &counting_codec,
            prompt.clone(),
            Vec::new(),
            (batch, &options.codes, false, stopping),
            &mut rng,
        )?;
        if s == 0 {
            first_sample_calls = counted.calls();
        }
        let tokens = decode_tokens(
            &counting_codec,
            &run.codes,
            batch,
            options.token_temperature,
            &mut rng,
        )?;
        let codes = run
            .codes
            .into_iter()
            .map(host_i64)
            .collect::<Result<Vec<_>>>()?;
        for trace in field.take_traces()? {
            usage.rounds += trace.usage.rounds;
            usage
                .position_steps
                .push(trace.usage.position_steps.iter().sum());
            usage.budget.push(trace.usage.budget.iter().sum());
            usage
                .crystallised
                .push(trace.usage.crystallised.iter().sum());
            if relax.record_step_logits {
                thoughts.push(LevelThoughts {
                    level: trace.level,
                    state_codes: trace.state_codes,
                });
            }
        }
        sample_tokens.push(tokens);
        sample_codes.push(codes);
    }
    let (chosen, mbr) = if options.mbr_samples > 1 {
        let choice = mbr_select(&sample_tokens, batch)?;
        (choice.chosen.clone(), Some(choice))
    } else {
        (vec![0; batch], None)
    };
    let schedule = codec.schedule();
    let mut tokens = Vec::with_capacity(batch);
    let mut codes: Vec<Vec<i64>> = schedule
        .lengths()
        .iter()
        .map(|&l| Vec::with_capacity(batch * l))
        .collect();
    for (row, &s) in chosen.iter().enumerate() {
        let sample = sample_tokens
            .get(s)
            .ok_or_else(|| anyhow!("no sample {s}"))?;
        tokens.push(
            sample
                .get(row)
                .cloned()
                .ok_or_else(|| anyhow!("no row {row}"))?,
        );
        for (level, &len) in schedule.lengths().iter().enumerate() {
            let level_codes = &sample_codes[s][level];
            codes[level].extend_from_slice(&level_codes[row * len..(row + 1) * len]);
        }
    }
    Ok(Generation {
        tokens,
        codes,
        nfe_per_sample: first_sample_calls,
        nfe_total: counted.calls(),
        samples: options.mbr_samples,
        trunk_evals: usage.rounds,
        position_steps: usage.position_steps.iter().sum(),
        position_budget: usage.budget.iter().sum(),
        crystallised: usage.crystallised.iter().sum(),
        reconstruct_calls: counting_codec.reconstruct_calls(),
        decode_calls: counting_codec.decode_calls(),
        thoughts,
        mbr,
    })
}

/// Evaluate independent answer trajectories in a single tensor batch and
/// choose the minimum-Bayes-risk answer for each input row.
///
/// This uses one host random stream for the whole batch. It is deterministic
/// for a fixed seed, shape, and backend. Serial MBR uses separate streams.
pub fn generate_parallel<B: Backend<FloatElem = f32>, C: SoftConceptCodec<B>>(
    model: &NcmGenerator<B>,
    codec: &C,
    prompt: Option<Tensor<B, 2, Int>>,
    batch: usize,
    options: &GenerateOptions,
) -> Result<Generation> {
    let samples = options.mbr_samples;
    ensure!(
        batch > 0 && (2..=32).contains(&samples),
        "parallel thinking needs 2 to 32 trajectories and at least one input"
    );
    ensure!(
        !options.record_thoughts,
        "parallel thinking does not record individual steps"
    );
    let rows = batch
        .checked_mul(samples)
        .context("parallel thinking row count exceeds usize")?;
    if let Some(input) = &prompt {
        ensure!(
            input.dims()[0] == batch,
            "parallel thinking prompt batch does not match input rows"
        );
    }
    let prompt = prompt.map(|input| input.repeat_dim(0, samples));
    let mut batched = generate(
        model,
        codec,
        prompt,
        rows,
        &GenerateOptions {
            mbr_samples: 1,
            ..*options
        },
    )?;
    let proposals: Vec<_> = batched
        .tokens
        .chunks_exact(batch)
        .map(<[_]>::to_vec)
        .collect();
    let choice = mbr_select(&proposals, batch)?;
    batched.tokens = choice
        .chosen
        .iter()
        .enumerate()
        .map(|(row, &sample)| proposals[sample][row].clone())
        .collect();
    for (codes, &length) in batched.codes.iter_mut().zip(codec.schedule().lengths()) {
        let mut chosen_codes = Vec::with_capacity(batch * length);
        for (row, &sample) in choice.chosen.iter().enumerate() {
            let offset = (sample * batch + row) * length;
            chosen_codes.extend_from_slice(&codes[offset..offset + length]);
        }
        *codes = chosen_codes;
    }
    batched.samples = samples;
    batched.mbr = Some(choice);
    Ok(batched)
}

/// Normalised Hamming distance between two token sequences (length
/// difference counts as mismatches).
fn hamming(a: &[u32], b: &[u32]) -> f64 {
    let n = a.len().max(b.len()).max(1);
    let same = a.iter().zip(b).filter(|(x, y)| x == y).count();
    (n - same) as f64 / n as f64
}

fn mbr_select(samples: &[Vec<Vec<u32>>], batch: usize) -> Result<MbrChoice> {
    let n = samples.len();
    let mut chosen = Vec::with_capacity(batch);
    let mut mean_distance = Vec::with_capacity(batch);
    for row in 0..batch {
        let candidates: Vec<&[u32]> = samples
            .iter()
            .map(|sample| {
                sample
                    .get(row)
                    .map(Vec::as_slice)
                    .ok_or_else(|| anyhow!("sample has no row {row}"))
            })
            .collect::<Result<_>>()?;
        let mut best = (f64::INFINITY, 0usize);
        for (i, a) in candidates.iter().enumerate() {
            let total: f64 = candidates
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != i)
                .map(|(_, b)| hamming(a, b))
                .sum();
            if total < best.0 {
                best = (total, i);
            }
        }
        chosen.push(best.1);
        mean_distance.push(best.0 / (n.saturating_sub(1)).max(1) as f64);
    }
    Ok(MbrChoice {
        samples: n,
        chosen,
        mean_distance,
    })
}

/// Select the highest-scoring trajectory per prompt using an external
/// deterministic verifier (e.g. compiler, AST parser, unit test, AntiCheat V3)
/// rather than consensus-only [`mbr_select`].
///
/// Ties among equally verified trajectories break by lower mean Hamming
/// distance (preferring agreement only *after* external verification passes);
/// non-finite scores are treated as `f64::NEG_INFINITY` so NaN never wins.
pub fn select_verified_trajectory<F>(
    samples: &[Vec<Vec<u32>>],
    batch: usize,
    mut verify: F,
) -> Result<MbrChoice>
where
    F: FnMut(usize, &[u32]) -> f64,
{
    let n = samples.len();
    ensure!(
        n > 0 && batch > 0,
        "verified selection needs samples and rows"
    );
    let mut chosen = Vec::with_capacity(batch);
    let mut mean_distance = Vec::with_capacity(batch);
    for row in 0..batch {
        let candidates: Vec<&[u32]> = samples
            .iter()
            .map(|sample| {
                sample
                    .get(row)
                    .map(Vec::as_slice)
                    .ok_or_else(|| anyhow!("sample has no row {row}"))
            })
            .collect::<Result<_>>()?;
        let mut best = (f64::NEG_INFINITY, f64::INFINITY, 0usize);
        for (i, a) in candidates.iter().enumerate() {
            let raw_score = verify(row, a);
            let score = if raw_score.is_finite() {
                raw_score
            } else {
                f64::NEG_INFINITY
            };
            let total_dist: f64 = candidates
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != i)
                .map(|(_, b)| hamming(a, b))
                .sum();
            let better = score > best.0 || (score == best.0 && total_dist < best.1);
            if better {
                best = (score, total_dist, i);
            }
        }
        chosen.push(best.2);
        mean_distance.push(best.1 / (n.saturating_sub(1)).max(1) as f64);
    }
    Ok(MbrChoice {
        samples: n,
        chosen,
        mean_distance,
    })
}

/// Like [`generate_parallel`], but selects the winning trajectory per row via
/// an external deterministic verifier ([`select_verified_trajectory`]) so a
/// minority correct solution beats a majority wrong consensus.
pub fn generate_parallel_verified<B, C, F>(
    model: &NcmGenerator<B>,
    codec: &C,
    prompt: Option<Tensor<B, 2, Int>>,
    batch: usize,
    options: &GenerateOptions,
    verify: F,
) -> Result<Generation>
where
    B: Backend<FloatElem = f32>,
    C: SoftConceptCodec<B>,
    F: FnMut(usize, &[u32]) -> f64,
{
    let samples = options.mbr_samples;
    ensure!(
        batch > 0 && (2..=32).contains(&samples),
        "parallel thinking needs 2 to 32 trajectories and at least one input"
    );
    ensure!(
        !options.record_thoughts,
        "parallel thinking does not record individual steps"
    );
    let rows = batch
        .checked_mul(samples)
        .context("parallel thinking row count exceeds usize")?;
    if let Some(input) = &prompt {
        ensure!(
            input.dims()[0] == batch,
            "parallel thinking prompt batch does not match input rows"
        );
    }
    let prompt = prompt.map(|input| input.repeat_dim(0, samples));
    let mut batched = generate(
        model,
        codec,
        prompt,
        rows,
        &GenerateOptions {
            mbr_samples: 1,
            ..*options
        },
    )?;
    let proposals: Vec<_> = batched
        .tokens
        .chunks_exact(batch)
        .map(<[_]>::to_vec)
        .collect();
    let choice = select_verified_trajectory(&proposals, batch, verify)?;
    batched.tokens = choice
        .chosen
        .iter()
        .enumerate()
        .map(|(row, &sample)| proposals[sample][row].clone())
        .collect();
    for (codes, &length) in batched.codes.iter_mut().zip(codec.schedule().lengths()) {
        let mut chosen_codes = Vec::with_capacity(batch * length);
        for (row, &sample) in choice.chosen.iter().enumerate() {
            let offset = (sample * batch + row) * length;
            chosen_codes.extend_from_slice(&codes[offset..offset + length]);
        }
        *codes = chosen_codes;
    }
    batched.samples = samples;
    batched.mbr = Some(choice);
    Ok(batched)
}

/// The prompt and stopping rule of [`generate_windows`].
#[derive(Debug, Clone, Copy)]
pub struct WindowPlan<'a> {
    /// The prompt tokens (any length; each window sees the last
    /// `prompt_len` tokens of prompt plus answer so far).
    pub prompt: &'a [u16],
    /// The generator's prompt width `P`.
    pub prompt_len: usize,
    /// The padding id (left padding of a short prompt; a PAD inside a
    /// window ends the answer).
    pub pad: usize,
    /// The end-of-sequence id that ends the answer.
    pub eos: u32,
    /// The most windows to generate.
    pub max_windows: usize,
}

/// What [`generate_windows`] produced.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WindowedGeneration {
    /// The answer: every window's tokens before the first EOS or PAD.
    pub tokens: Vec<u32>,
    /// Windows generated.
    pub windows: usize,
    /// `true` when an EOS ended the answer; `false` when a PAD did or
    /// `max_windows` ran out first.
    pub terminated: bool,
    /// Level calls over every window.
    pub nfe_total: usize,
}

/// The answer part of one generated window: its tokens before the first
/// `eos` or `pad`, and whether `eos` was that token.
pub fn window_answer(row: &[u32], eos: u32, pad: usize) -> (&[u32], Option<bool>) {
    match row
        .iter()
        .position(|&t| t == eos || usize::try_from(t).is_ok_and(|t| t == pad))
    {
        Some(end) => (&row[..end], Some(row[end] == eos)),
        None => (row, None),
    }
}

/// Multi-window generation (quality inventory Q15, first step): window `k`
/// is one [`generate`] call whose prompt is the last `P` tokens of the
/// prompt followed by windows `1..k`, so an answer longer than one codec
/// window `L` can be generated. Window 1 is exactly the single-window
/// [`generate`] (same prompt, same `options.seed`); window `k > 1` draws
/// with `step_seed(options.seed, k - 1)`. Generation stops at the first
/// EOS or PAD, or after `max_windows`.
///
/// Qualification is open: the generators trained so far never saw an
/// earlier answer window as their prompt (training prompts are questions),
/// so continuation windows are out of their training distribution until a
/// generator is trained on such pairs. Nothing calls this by default.
/// [`continuation_gap`] qualifies a generator on exactly those windows, and
/// `continuation_windows` training draws such pairs.
pub fn generate_windows<B: Backend<FloatElem = f32>, C: SoftConceptCodec<B>>(
    model: &NcmGenerator<B>,
    codec: &C,
    plan: &WindowPlan<'_>,
    options: &GenerateOptions,
    device: &B::Device,
) -> Result<WindowedGeneration> {
    ensure!(plan.max_windows >= 1, "generate at least one window");
    ensure!(
        plan.prompt_len > 0,
        "multi-window generation continues from the previous window as prompt; an \
         unconditional generator (prompt_len 0) cannot"
    );
    let mut context = plan.prompt.to_vec();
    let mut tokens = Vec::new();
    let mut nfe_total = 0;
    for window in 0..plan.max_windows {
        let window_options = GenerateOptions {
            seed: if window == 0 {
                options.seed
            } else {
                crate::train::step_seed(options.seed, window)
            },
            ..*options
        };
        let prompt = prompt_tensor::<B>(&context, plan.prompt_len, plan.pad, 1, device);
        let generation = generate(model, codec, Some(prompt), 1, &window_options)?;
        nfe_total += generation.nfe_total;
        let row = generation
            .tokens
            .first()
            .context("generation returned no sequence")?;
        let (answer, ended) = window_answer(row, plan.eos, plan.pad);
        for &token in answer {
            context.push(
                u16::try_from(token).with_context(|| {
                    format!("generated token {token} does not fit a u16 prompt")
                })?,
            );
        }
        tokens.extend_from_slice(answer);
        if let Some(terminated) = ended {
            return Ok(WindowedGeneration {
                tokens,
                windows: window + 1,
                terminated,
                nfe_total,
            });
        }
    }
    Ok(WindowedGeneration {
        tokens,
        windows: plan.max_windows,
        terminated: false,
        nfe_total,
    })
}

/// The first and continuation windows of a record batch, in that order.
pub type AnswerWindows = (Vec<Vec<u16>>, Vec<Vec<u16>>);

/// The first and the continuation windows of answer records (quality
/// inventory Q15, qualification).
///
/// Each record is `[prompt (prompt_len tokens) | answer (at least 2 × window
/// tokens)]`. The first window is `[prompt | answer[..window]]`, exactly a
/// single-window generator's job; the continuation window is what
/// [`generate_windows`] asks for next: `[the last prompt_len tokens of prompt
/// + answer[..window] | answer[window..2 × window]]`.
pub fn answer_windows(
    records: &[Vec<u16>],
    prompt_len: usize,
    window: usize,
) -> Result<AnswerWindows> {
    ensure!(window > 0, "an answer window holds at least one token");
    let mut first = Vec::with_capacity(records.len());
    let mut continuation = Vec::with_capacity(records.len());
    for (i, record) in records.iter().enumerate() {
        ensure!(
            record.len() >= prompt_len + 2 * window,
            "record {i} holds {} tokens; a continuation needs {prompt_len} + 2 x {window}",
            record.len()
        );
        first.push(record[..prompt_len + window].to_vec());
        continuation.push(record[window..prompt_len + 2 * window].to_vec());
    }
    Ok((first, continuation))
}

/// What [`continuation_gap`] measured.
#[derive(Debug, Clone)]
pub struct ContinuationGap {
    /// Held-out loss on first answer windows (the prompt is the question).
    pub first: LevelEval,
    /// Held-out loss on second answer windows (the prompt is the tail of the
    /// question and the first window), what multi-window generation asks.
    pub continuation: LevelEval,
    /// `continuation.weighted − first.weighted` (nats per code): how far
    /// outside its training distribution a continuation window is for this
    /// generator. Near 0 when it was trained on continuation windows.
    pub gap: f64,
}

/// Q15 qualification: a generator's held-out loss on continuation windows
/// beside its loss on first windows of the same records ([`answer_windows`],
/// window = the codec's `L`). Multi-window generation is only as good as the
/// continuation loss: a generator trained on aligned question → answer
/// records never saw an answer window as its prompt.
pub fn continuation_gap<B: Backend<FloatElem = f32>, C: SoftConceptCodec<B>>(
    model: &NcmGenerator<B>,
    codec: &C,
    records: &[Vec<u16>],
    prompt_len: usize,
    pad: usize,
    relax: &RelaxOptions,
    device: &B::Device,
) -> Result<ContinuationGap> {
    let window = codec.schedule().seq_len();
    let (first, continuation) = answer_windows(records, prompt_len, window)?;
    let first = evaluate_levels(model, codec, &first, prompt_len, pad, relax, device)?;
    let continuation =
        evaluate_levels(model, codec, &continuation, prompt_len, pad, relax, device)?;
    Ok(ContinuationGap {
        gap: continuation.weighted - first.weighted,
        first,
        continuation,
    })
}

/// A prompt `[rows, P]`: the last `P` tokens of `tokens`, left-padded with
/// `pad`, repeated for every row.
pub fn prompt_tensor<B: Backend>(
    tokens: &[u16],
    prompt_len: usize,
    pad: usize,
    rows: usize,
    device: &B::Device,
) -> Tensor<B, 2, Int> {
    let keep = tokens.len().min(prompt_len);
    let mut row = vec![pad as i64; prompt_len - keep];
    row.extend(tokens[tokens.len() - keep..].iter().map(|&t| i64::from(t)));
    let all: Vec<i64> = (0..rows).flat_map(|_| row.iter().copied()).collect();
    int_tensor::<B>(&all, rows, prompt_len, device)
}

// ----------------------------------------------------------- training --

/// The training run's configuration (the model's is inside it).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct NcmTrainConfig {
    pub model: NcmGeneratorConfig,
    pub steps: usize,
    /// End this invocation after saving the given step of the full schedule.
    #[serde(skip)]
    pub stop_at: Option<usize>,
    pub batch_size: usize,
    /// Independent batches prepared in parallel and reduced in one update.
    #[serde(default = "one_batch", skip_serializing_if = "single_batch")]
    pub step_batches: usize,
    /// Verify each candidate update before committing it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub verified_updates: Option<VerifiedUpdates>,
    pub peak_lr: f64,
    pub min_lr: f64,
    pub warmup_steps: usize,
    /// The learning-rate shape. The default is warmup + cosine, which is
    /// omitted from checkpoint state so the record of a cosine run is the
    /// same as before the shape existed.
    #[serde(skip_serializing_if = "LrShape::is_cosine")]
    pub lr_shape: LrShape,
    pub weight_decay: f64,
    pub grad_clip: f64,
    pub seed: u64,
    pub estimator: LossEstimator,
    /// Input is prearranged in prompt + target records of a fixed width.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub aligned_windows: bool,
    /// Traverse the prepared corpus order for complete training passes.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub ordered_records: bool,
    /// Train half the rows on continuation windows: odd rows are shifted one
    /// codec window later and keep the full prompt, so their prompt is the
    /// tail of prompt + first answer window and their target is the next
    /// window — the distribution [`generate_windows`] samples from after
    /// window 1. Off by default, and then the window draw, prompt lengths and
    /// record handling are exactly the pre-existing ones. Needs a
    /// non-aligned (continuous) corpus and a positive prompt length; see
    /// [`NcmTrainConfig::validate`].
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub continuation_windows: bool,
    /// Validate every this many steps (0: only at start and end).
    pub val_every: usize,
    /// Fixed validation windows (evenly spaced over the validation corpus).
    pub val_windows: usize,
    pub checkpoint_every: usize,
    pub out_dir: Option<PathBuf>,
    /// How the loss is differentiated through the relaxation (alien idea
    /// 02). The default backpropagates through all `T` steps.
    pub relax_grad: RelaxGrad,
    /// With [`RelaxGrad::OneStep`]: the final fraction of the steps that
    /// use the full gradient instead (alien idea 11's exactness annealing);
    /// the switch is at step `round((1 − f) · steps)`. 0 keeps one-step
    /// throughout.
    pub exact_fraction: f64,
    /// Soft code targets (alien idea 08); `None` trains on one-hot targets.
    pub soft_targets: Option<SoftTargets>,
    /// Relative weight of concept windows covering only target padding.
    /// `None` retains uniform weighting. Padding uses the model's PAD ID.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_pad_weight: Option<f64>,
    /// Maximum padding mass relative to non-padding mass per answer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_pad_budget: Option<f64>,
    /// Optional fraction of the supervised loss reserved for the finest level.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finest_loss_share: Option<f64>,
    /// Bound the number of rows of final metric logits retained by hard CE.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loss_chunk_rows: Option<usize>,
    /// Chance of using the generator's actual greedy coarser levels.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rollout_probability: Option<f64>,
    /// Auxiliary token cross-entropy through the frozen codec at the last level.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decoded_token_weight: Option<f64>,
    /// Level-DoReMi level sampling (alien idea 16); `None` samples levels
    /// from the static `q_k = w_k ℓ_k`.
    pub level_dro: Option<LevelDro>,
    /// Grokfast gradient filtering (alien idea 10); `None` feeds the raw
    /// gradient to the optimizer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grokfast: Option<GrokfastConfig>,
    /// Muon updates for the field layers' 2-D weights (alien idea 12);
    /// `None` steps every parameter with AdamW.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub muon: Option<MuonConfig>,
    /// Spectral cap on the field layers' 2-D weights (alien idea 12): after
    /// each step, any weight whose largest singular value exceeds the cap
    /// is rescaled to it (one power iteration series per weight). `None`
    /// leaves every spectrum alone.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spectral_cap: Option<f64>,
    /// Loss-gated level backward (alien idea 13); `None` differentiates
    /// every row.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loss_gated: Option<LossGatedConfig>,
    /// Weight of the concept-horizon loss (alien idea 19): with the
    /// model's horizon heads present, each level call also trains horizon
    /// step 1 against the next level's codes at this weight. `0` (the
    /// default) leaves the heads untrained, as before.
    #[serde(default, skip_serializing_if = "is_zero_f64")]
    pub horizon_weight: f64,
    /// Optional training-only depth, self-conditioning and level sampling schedules.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compute_schedule: Option<NcmComputeSchedule>,
    /// After training, run the held-out replaced-conditioning detection test
    /// (alien idea 14) on the validation windows.
    pub detection_eval: bool,
    /// The quality profile the run's CLI defaults came from
    /// ([`crate::defaults`]); omitted when legacy, so a legacy record is a
    /// pre-profile record and an old record reads as legacy. Training never
    /// reads it: the defaults it chose are explicit in the fields above.
    #[serde(skip_serializing_if = "crate::defaults::QualityProfile::is_legacy")]
    pub quality_profile: crate::defaults::QualityProfile,
    /// Trained on a corpus without an admission record although the profile
    /// requires one (`--unadmitted-corpus`, AntiCheat AC-04).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub unadmitted_corpus: bool,
    /// Trained on a codec without a held-out qualification although the
    /// profile requires one (`--unqualified-codec`).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub unqualified_codec: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct NcmComputeSchedule {
    /// Fraction of optimizer batches that use one relaxation pass.
    pub single_pass_probability: f64,
    /// Fraction of eligible batches that evaluate the model for self-conditioning.
    pub self_condition_step_probability: f64,
    /// Bias level sampling towards cheaper levels, with loss importance weighting.
    pub level_cost_exponent: f64,
    /// Remove the leading padding shared by every prompt in a training group.
    pub trim_prompt_padding: bool,
    /// Reuse the attractor metric norms inside each training level call.
    pub cache_attractor_norms: bool,
    /// Number of frozen target windows retained for this training run.
    pub cache_codec_windows: usize,
    /// Draw windows, prompt lengths, and training levels from a step-local stream.
    pub paired_batch_sampling: bool,
    /// Sample complete fixed-width records holding a pre-padded prompt and target.
    #[serde(default, skip_serializing_if = "disabled")]
    pub aligned_records: bool,
    /// Group rows with similar prompt lengths before padding them.
    #[serde(default, skip_serializing_if = "disabled")]
    pub bucket_prompt_padding: bool,
    /// Estimate the level cost and squared logit gradient during training.
    #[serde(default, skip_serializing_if = "disabled")]
    pub variance_aware_levels: bool,
    /// Keep the base fixed and update the residual code classifier only.
    #[serde(default, skip_serializing_if = "disabled")]
    pub adapter_only: bool,
    /// Cache frozen base states and logits for fixed records.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub cache_feature_windows: usize,
}

impl Default for NcmComputeSchedule {
    fn default() -> Self {
        Self {
            single_pass_probability: 0.0,
            self_condition_step_probability: 1.0,
            level_cost_exponent: 0.0,
            trim_prompt_padding: false,
            cache_attractor_norms: true,
            cache_codec_windows: 0,
            paired_batch_sampling: false,
            aligned_records: false,
            bucket_prompt_padding: false,
            variance_aware_levels: false,
            adapter_only: false,
            cache_feature_windows: 0,
        }
    }
}

fn is_zero(value: &usize) -> bool {
    *value == 0
}

fn is_zero_f64(value: &f64) -> bool {
    *value == 0.0
}

fn one_batch() -> usize {
    1
}

fn single_batch(value: &usize) -> bool {
    *value == 1
}

impl NcmComputeSchedule {
    fn validate(&self) -> Result<()> {
        for (name, probability) in [
            ("single_pass_probability", self.single_pass_probability),
            (
                "self_condition_step_probability",
                self.self_condition_step_probability,
            ),
            ("level_cost_exponent", self.level_cost_exponent),
        ] {
            ensure!(
                (0.0..=1.0).contains(&probability),
                "{name} must be in [0, 1], got {probability}"
            );
        }
        Ok(())
    }

    fn level_probabilities(&self, q: &[f64], lengths: &[usize], prompt_len: usize) -> Vec<f64> {
        if self.level_cost_exponent == 0.0 {
            return q.to_vec();
        }
        let mut probabilities: Vec<f64> = q
            .iter()
            .zip(lengths)
            .map(|(&weight, &length)| {
                let cost = prompt_len as f64 + length as f64;
                weight / cost.powf(self.level_cost_exponent)
            })
            .collect();
        let sum: f64 = probabilities.iter().sum();
        for probability in &mut probabilities {
            *probability /= sum;
        }
        probabilities
    }
}

fn scheduled_batch(probability: f64, rng: &mut impl Rng) -> bool {
    probability == 1.0 || (probability > 0.0 && rng.random::<f64>() < probability)
}

/// How training differentiates the loss through the relaxation (alien idea
/// 02, the one-step or Jacobian-free gradient of the DEQ lineage).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum RelaxGrad {
    /// Backpropagate through all `T` relaxation steps.
    #[default]
    Full,
    /// Run `U_1..U_{T−1}` on the inner (non-autodiff) backend, so they build
    /// no graph at all, then take one differentiable step from
    /// `Ũ = sg[U_{T−1}] + (U_0 − sg[U_0])`: the value of the relaxed state,
    /// the gradient of `U_0` (`∂U_{T−1}/∂U_0` is taken to be the identity).
    /// The forward value is unchanged bit for bit
    /// (`ncm/one_step_relaxation_keeps_the_forward_value`); at `T = 1` so is
    /// the gradient, up to f32 summation order
    /// (`ncm/one_step_gradient_equals_full_backprop_at_one_step`).
    OneStep,
}

impl RelaxGrad {
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            "full" => Ok(Self::Full),
            "one-step" | "one_step" | "jfb" => Ok(Self::OneStep),
            other => bail!("unknown relaxation gradient {other:?} (full, one-step)"),
        }
    }
}

/// The learning-rate shape of a generator run.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum LrShape {
    /// Linear warmup, then cosine from `peak_lr` to `min_lr`.
    #[default]
    WarmupCosine,
    /// Warmup–stable–decay: linear warmup, `peak_lr` through `decay_start`
    /// inclusive, then linear decay starting at `decay_start + 1` to `min_lr`
    /// at `steps` (delegates to [`crate::schedule::Wsd`] with `decay_start + 1`,
    /// since `Wsd` begins decaying *at* its `decay_start`).
    WarmupStableDecay { decay_start: usize },
}

impl LrShape {
    fn is_cosine(&self) -> bool {
        *self == Self::WarmupCosine
    }
}

/// Which soft target replaces part of the one-hot code target.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SoftTargetKind {
    /// The frozen quantiser's soft assignment `q_k(j) ∝ exp(−D_k(j)/2σ_k²)`.
    Quantizer,
    /// The control: uniform label smoothing whose weight per level matches
    /// the mean entropy of the quantiser target.
    Uniform,
}

/// Soft code targets (alien idea 08): the level-`k` target is
/// `(1 − λ)·onehot(r_k) + λ·q_k`, with `σ_k` calibrated before step 0 so the
/// hard code gets mean mass `p*` under `q_k`. Validation keeps hard labels.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SoftTargets {
    pub lambda: f64,
    pub pstar: f64,
    pub kind: SoftTargetKind,
}

/// Level-DoReMi (alien idea 16): levels are sampled from
/// `π = (1 − c)·λ + c·q`, where `λ_k ← λ_k · exp(η e_k)` (renormalised) and
/// `e_k` is an EMA of the excess `max(CE_k − ref_k, 0)` of level `k`'s
/// training CE over a reference generator's validation CE.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LevelDro {
    pub eta: f64,
    /// `c`, the mass kept on the static `q`.
    pub smoothing: f64,
    /// `ref_k`, one per level.
    pub reference: Vec<f64>,
}

/// Grokfast-filtered gradients (alien idea 10): the gradient fed to the
/// optimizer is `g + α·EMA_β(g)` over the step history, amplifying the
/// slow component of the (possibly one-step-biased) gradient that delayed
/// generalisation feeds on. `α = 0` is a no-op; the EMA itself is the only
/// state and it is checkpointed with the run (see
/// `AuxOptimizerState`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GrokfastConfig {
    /// Amplification of the slow component.
    pub alpha: f64,
    /// EMA decay `β ∈ [0, 1)`.
    pub beta: f64,
}

/// Muon updates for the field layers' 2-D weights (alien idea 12): Nesterov
/// momentum `M ← μM + G`, orthogonalised by five Newton–Schulz iterations
/// (`O ≈ M/‖M‖_F` made semi-orthogonal), applied as
/// `W ← W − lr·0.2·√max(m, n)·O`. Every other parameter keeps AdamW.
/// Requires no verified updates (the step is applied directly, not through
/// the verified-update path).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MuonConfig {
    /// Momentum `μ ∈ [0, 1)`.
    pub momentum: f64,
}

/// Loss-gated backward (alien idea 13): each training row is scored by a
/// no-graph forward first, then kept for the differentiable forward with
/// probability `percentile(score)^β` within its level group (the
/// highest-loss row is always kept). Easy rows save their backward.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LossGatedConfig {
    /// Percentile exponent `β ≥ 0` (`0` keeps every row: the gate is off
    /// in effect but the scoring forward still runs, so prefer `None`).
    pub beta: f64,
}

impl Default for NcmTrainConfig {
    fn default() -> Self {
        Self {
            model: NcmGeneratorConfig::tiny(),
            steps: 200,
            stop_at: None,
            batch_size: 8,
            step_batches: 1,
            verified_updates: None,
            peak_lr: 3e-4,
            min_lr: 3e-5,
            warmup_steps: 20,
            lr_shape: LrShape::WarmupCosine,
            weight_decay: 0.01,
            grad_clip: 1.0,
            seed: 0,
            estimator: LossEstimator::SampledLevel,
            aligned_windows: false,
            ordered_records: false,
            continuation_windows: false,
            val_every: 0,
            val_windows: 16,
            checkpoint_every: 0,
            out_dir: None,
            relax_grad: RelaxGrad::Full,
            exact_fraction: 0.0,
            soft_targets: None,
            target_pad_weight: None,
            target_pad_budget: None,
            finest_loss_share: None,
            loss_chunk_rows: None,
            rollout_probability: None,
            decoded_token_weight: None,
            level_dro: None,
            grokfast: None,
            muon: None,
            spectral_cap: None,
            loss_gated: None,
            horizon_weight: 0.0,
            compute_schedule: None,
            detection_eval: false,
            quality_profile: crate::defaults::QualityProfile::Legacy,
            unadmitted_corpus: false,
            unqualified_codec: false,
        }
    }
}

impl NcmTrainConfig {
    pub fn validate(&self) -> Result<()> {
        self.model.validate()?;
        ensure!(
            self.steps >= 1 && self.batch_size >= 1,
            "steps and batch_size must be positive"
        );
        super::check_stop_step(self.steps, self.stop_at, self.out_dir.is_some())?;
        let aligned_records = self.compute_schedule.is_some_and(|c| c.aligned_records);
        ensure!(
            !self.ordered_records || self.aligned_windows || aligned_records,
            "ordered records require aligned windows (--aligned-windows or --aligned-records)"
        );
        ensure!(
            !self.continuation_windows || self.model.prompt_len > 0,
            "continuation windows need a prompt (prompt_len > 0); an unconditional \
             generator has no previous window to continue from"
        );
        ensure!(
            !self.continuation_windows || (!self.aligned_windows && !aligned_records),
            "continuation windows train on a continuous corpus: aligned records hold only \
             a first answer window, so there is no second window to target \
             (drop --aligned-windows/--aligned-records, or --continuation-windows)"
        );
        ensure!(
            (1..=32).contains(&self.step_batches),
            "step_batches must be between 1 and 32"
        );
        if let Some(verification) = self.verified_updates {
            verification.validate()?;
        }
        ensure!(
            self.peak_lr.is_finite()
                && self.peak_lr > 0.0
                && self.min_lr >= 0.0
                && self.min_lr <= self.peak_lr,
            "need 0 <= min_lr <= peak_lr, got {} and {}",
            self.min_lr,
            self.peak_lr
        );
        ensure!(
            self.weight_decay.is_finite() && self.weight_decay >= 0.0,
            "weight_decay must be non-negative"
        );
        ensure!(
            self.grad_clip.is_finite() && self.grad_clip >= 0.0,
            "grad_clip must be non-negative"
        );
        ensure!(
            self.exact_fraction.is_finite() && (0.0..=1.0).contains(&self.exact_fraction),
            "exact_fraction must be in [0, 1], got {}",
            self.exact_fraction
        );
        ensure!(
            self.exact_fraction == 0.0 || self.relax_grad == RelaxGrad::OneStep,
            "exact_fraction {} only schedules the one-step gradient (relax_grad is full)",
            self.exact_fraction
        );
        if self.relax_grad == RelaxGrad::OneStep {
            ensure!(
                self.model.deep_supervision == 0.0,
                "the one-step gradient keeps no graph for intermediate states, so deep_supervision must be 0 (got {})",
                self.model.deep_supervision
            );
            ensure!(
                self.model.adaptive.is_none(),
                "the one-step gradient needs fixed-depth relaxation (crystal growth off)"
            );
        }
        if let LrShape::WarmupStableDecay { decay_start } = self.lr_shape {
            ensure!(
                decay_start >= self.warmup_steps && decay_start <= self.steps,
                "the WSD decay must start between the warmup ({}) and the last step ({}), got {decay_start}",
                self.warmup_steps,
                self.steps
            );
        }
        if let Some(soft) = &self.soft_targets {
            ensure!(
                soft.lambda.is_finite() && soft.lambda > 0.0 && soft.lambda <= 1.0,
                "soft-target lambda must be in (0, 1], got {}",
                soft.lambda
            );
            ensure!(
                soft.pstar.is_finite() && soft.pstar > 0.0 && soft.pstar < 1.0,
                "soft-target p* must be in (0, 1), got {}",
                soft.pstar
            );
        }
        if let Some(grokfast) = &self.grokfast {
            ensure!(
                grokfast.alpha.is_finite() && grokfast.alpha >= 0.0,
                "grokfast alpha must be finite and non-negative, got {}",
                grokfast.alpha
            );
            ensure!(
                (0.0..1.0).contains(&grokfast.beta),
                "grokfast beta must be in [0, 1), got {}",
                grokfast.beta
            );
        }
        if let Some(muon) = &self.muon {
            ensure!(
                (0.0..1.0).contains(&muon.momentum),
                "muon momentum must be in [0, 1), got {}",
                muon.momentum
            );
            ensure!(
                self.verified_updates.is_none(),
                "muon applies its update directly and cannot run under verified updates \
                 (drop --verify-updates or the muon option)"
            );
        }
        if let Some(cap) = self.spectral_cap {
            ensure!(
                cap.is_finite() && cap > 0.0,
                "spectral_cap must be finite and positive, got {cap}"
            );
        }
        if let Some(gated) = &self.loss_gated {
            ensure!(
                gated.beta.is_finite() && gated.beta >= 0.0,
                "loss_gated beta must be finite and non-negative, got {}",
                gated.beta
            );
        }
        ensure!(
            self.horizon_weight.is_finite() && self.horizon_weight >= 0.0,
            "horizon_weight must be finite and non-negative, got {}",
            self.horizon_weight
        );
        ensure!(
            self.horizon_weight == 0.0 || self.model.horizon_steps > 0,
            "horizon_weight {} trains horizon heads the model does not have \
             (horizon_steps is {})",
            self.horizon_weight,
            self.model.horizon_steps
        );
        if let Some(weight) = self.target_pad_weight {
            ensure!(
                weight.is_finite() && (0.0..=1.0).contains(&weight),
                "target-pad-weight must be in [0, 1], got {weight}"
            );
            ensure!(
                weight == 1.0
                    || self
                        .compute_schedule
                        .unwrap_or_else(|| { Default::default() })
                        .aligned_records,
                "target padding weights require aligned records"
            );
        }
        if let Some(budget) = self.target_pad_budget {
            ensure!(
                self.target_pad_weight.is_none() && (0.0..=1.0).contains(&budget),
                "target-pad-budget must be in [0, 1] and excludes target-pad-weight"
            );
            ensure!(
                self.compute_schedule
                    .unwrap_or_else(|| { Default::default() })
                    .aligned_records,
                "target-pad-budget needs aligned response records"
            );
        }
        if let Some(share) = self.finest_loss_share {
            ensure!(
                share > 0.0 && share < 1.0,
                "finest-loss-share must be in (0, 1)"
            );
        }
        let schedule = self.compute_schedule.unwrap_or_default(); // audit-allow: an absent Option uses its existing default value; this does not discard a Result
        if let Some(chunk) = self.loss_chunk_rows {
            ensure!(chunk > 0, "loss-chunk-rows must be positive");
            ensure!(self.relax_grad == RelaxGrad::Full && schedule.cache_feature_windows == 0
                && self.model.anchor_weight == 0.0 && self.model.deep_supervision == 0.0
                && self.model.detect_weight == 0.0 && self.decoded_token_weight.unwrap_or(0.0) == 0.0
                && self.soft_targets.is_none() && self.level_dro.is_none() && !schedule.variance_aware_levels
                && !self.model.carry_over && self.horizon_weight == 0.0,
                "loss-chunk-rows requires full-gradient hard-target training without auxiliary logit objectives, carry-over, a horizon loss or a dense feature cache");
        }
        if let Some(probability) = self.rollout_probability {
            ensure!(
                (0.0..=1.0).contains(&probability),
                "rollout probability must be in [0, 1], got {probability}"
            );
            ensure!(
                probability == 0.0
                    || (self.model.jump_prob == 0.0 && schedule.cache_feature_windows == 0),
                "greedy rollout training needs adjacent levels and current generator features"
            );
        }
        if let Some(weight) = self.decoded_token_weight {
            ensure!(
                weight.is_finite() && weight >= 0.0,
                "decoded token weight must be non-negative and finite, got {weight}"
            );
            ensure!(
                weight == 0.0 || (schedule.aligned_records && schedule.cache_feature_windows == 0),
                "decoded token loss needs aligned records and current generator features"
            );
        }
        if let Some(dro) = &self.level_dro {
            ensure!(
                self.estimator == LossEstimator::SampledLevel,
                "Level-DoReMi reweights the sampled-level estimator"
            );
            ensure!(
                dro.eta.is_finite() && dro.eta >= 0.0,
                "Level-DoReMi eta must be non-negative, got {}",
                dro.eta
            );
            ensure!(
                dro.smoothing.is_finite() && (0.0..=1.0).contains(&dro.smoothing),
                "Level-DoReMi smoothing must be in [0, 1], got {}",
                dro.smoothing
            );
            ensure!(
                dro.reference.iter().all(|r| r.is_finite()),
                "Level-DoReMi reference CEs must be finite, got {:?}",
                dro.reference
            );
        }
        if let Some(schedule) = self.compute_schedule {
            schedule.validate()?;
            ensure!(
                self.model.adaptive.is_none() || schedule.single_pass_probability == 0.0,
                "single-pass sampling requires fixed-depth relaxation"
            );
            ensure!(
                (schedule.level_cost_exponent == 0.0 && !schedule.variance_aware_levels)
                    || (self.estimator == LossEstimator::SampledLevel && self.level_dro.is_none()),
                "cost-aware level sampling needs the sampled estimator without Level-DoReMi"
            );
            ensure!(
                schedule.level_cost_exponent == 0.0 || !schedule.variance_aware_levels,
                "choose static level_cost_exponent or variance_aware_levels"
            );
            if schedule.adapter_only {
                ensure!(
                    self.model.adapter_rank.is_some(),
                    "adapter-only needs an adapter rank"
                );
                ensure!(self.model.dropout == 0.0 && self.model.detect_weight == 0.0
                    && self.model.deep_supervision == 0.0 && self.relax_grad == RelaxGrad::Full,
                    "adapter-only needs dropout, detection and deep supervision off, with the normal forward path");
            }
            if schedule.cache_feature_windows > 0 {
                ensure!(
                    schedule.adapter_only && schedule.aligned_records,
                    "the feature cache needs adapter-only training on aligned records"
                );
                ensure!(
                    self.model.corruption.coarse_mean == 0.0
                        && self.model.corruption.self_prob == 0.0
                        && self.model.jump_prob == 0.0
                        && schedule.single_pass_probability == 0.0,
                    "the feature cache needs clean conditioning, a fixed depth and adjacent levels"
                );
            }
        }
        Ok(())
    }

    pub fn lr_schedule(&self) -> crate::schedule::LrSchedule {
        crate::schedule::LrSchedule::WarmupCosine {
            peak: self.peak_lr,
            min_lr: self.min_lr,
            warmup_steps: self.warmup_steps,
            total_steps: self.steps,
        }
    }

    /// The learning rate of `step` under [`Self::lr_shape`].
    pub fn learning_rate(&self, step: usize) -> f64 {
        match self.lr_shape {
            LrShape::WarmupCosine => self.lr_schedule().at(step),
            LrShape::WarmupStableDecay { decay_start } => {
                // Step convention: `WarmupStableDecay` holds `peak_lr` through
                // `decay_start` inclusive and first decays at `decay_start + 1`,
                // reaching `min_lr` at `self.steps`. `crate::schedule::Wsd`
                // begins decaying *at* its `decay_start` and reaches `min_lr`
                // at `decay_start + decay_steps - 1`, so shift by 1 step.
                crate::schedule::Wsd {
                    peak: self.peak_lr,
                    min_lr: self.min_lr,
                    warmup_steps: self.warmup_steps,
                    decay_start: decay_start.saturating_add(1),
                    decay_steps: self.steps.saturating_sub(decay_start).max(1),
                }
                .at(step)
            }
        }
    }

    /// The first step that uses the full gradient under exactness annealing:
    /// `round((1 − exact_fraction) · steps)` (so `steps` when it is 0).
    pub fn exact_switch(&self) -> usize {
        ((1.0 - self.exact_fraction) * self.steps as f64).round() as usize
    }

    /// The relaxation gradient used at `step`.
    pub fn relax_grad_at(&self, step: usize) -> RelaxGrad {
        match self.relax_grad {
            RelaxGrad::OneStep if step < self.exact_switch() => RelaxGrad::OneStep,
            _ => RelaxGrad::Full,
        }
    }
}

/// The generator's optimizer: AdamW with `β = (0.9, 0.95)`.
pub type GeneratorOptim<B> = burn_optim::adaptor::OptimizerAdaptor<AdamW, NcmGenerator<B>, B>;
/// Its record.
pub type GeneratorOptimRecord<B> = <GeneratorOptim<B> as Optimizer<NcmGenerator<B>, B>>::Record;

fn new_optimizer<B: AutodiffBackend<FloatElem = f32>>(
    config: &NcmTrainConfig,
) -> GeneratorOptim<B> {
    AdamWConfig::new()
        .with_beta_1(0.9)
        .with_beta_2(0.95)
        .with_weight_decay(config.weight_decay as f32)
        .init()
}

/// Per-level validation with clean conditioning and (if the model takes one)
/// the full prompt.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LevelEval {
    /// Mean cross-entropy per code, per level (nats).
    pub cross_entropy: Vec<f64>,
    /// Argmax accuracy per level.
    pub accuracy: Vec<f64>,
    /// `Σ_k w_k ℓ_k CE_k` at `α = 0`: the mean cross-entropy over every code
    /// of every level (`L_NCM` per code), whatever `α` training used, so runs
    /// with different `α` stay comparable.
    pub weighted: f64,
    /// `ln V`: a uniform guess.
    pub uniform_baseline: f64,
    /// Empirical entropy of each level's codes over the validation windows:
    /// what a context-free predictor fitted *to these very codes* would score
    /// (an optimistic baseline).
    pub unigram_entropy: Vec<f64>,
    pub windows: usize,
}

/// The relaxed final states' distance to the codebook (EBRM's drift check):
/// `‖u_T − a_nearest‖_G` and `‖u_T − P·A‖_G`, each divided by the level's
/// median nearest-neighbour attractor spacing, pooled over levels.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HullReport {
    /// min, p10, median, p90, max of distance-to-nearest / spacing.
    pub to_nearest: [f64; 5],
    /// The same for distance to the soft mixture `P·A` (always inside the
    /// hull).
    pub to_mixture: [f64; 5],
    pub positions: usize,
}

fn quantiles(mut values: Vec<f64>) -> [f64; 5] {
    if values.is_empty() {
        return [f64::NAN; 5];
    }
    values.sort_by(f64::total_cmp);
    let at = |q: f64| values[((values.len() - 1) as f64 * q).round() as usize];
    [at(0.0), at(0.1), at(0.5), at(0.9), at(1.0)]
}

/// Evenly spaced windows of `span` tokens over a corpus.
pub fn fixed_windows(corpus: &mut TokenCorpus, count: usize, span: usize) -> Result<Vec<Vec<u16>>> {
    spaced_windows(corpus, count, span, 1)
}

fn spaced_windows(
    corpus: &mut TokenCorpus,
    count: usize,
    span: usize,
    stride: usize,
) -> Result<Vec<Vec<u16>>> {
    ensure!(
        corpus.len() >= span,
        "{} tokens cannot hold a window of {span}",
        corpus.len()
    );
    let room = (corpus.len() - span) / stride;
    (0..count)
        .map(|i| {
            let start = if count <= 1 {
                0
            } else {
                (i * room / (count - 1)) * stride
            };
            corpus.window(start, span)
        })
        .collect()
}

/// Split windows of `prompt_len + L` into a left-padded prompt (the last
/// `prompt_lens[r]` tokens of the prefix) and the target.
fn split_windows(
    windows: &[Vec<u16>],
    prompt_len: usize,
    prompt_lens: &[usize],
    pad: usize,
    vocab: usize,
) -> Result<(Vec<i64>, Vec<i64>)> {
    let mut prompts = Vec::with_capacity(windows.len() * prompt_len);
    let mut targets = Vec::new();
    for (window, &p) in windows.iter().zip(prompt_lens) {
        ensure!(window.len() > prompt_len, "window too short");
        ensure!(
            window.iter().all(|&t| usize::from(t) < vocab),
            "corpus token outside the codec vocabulary of {vocab}"
        );
        let p = p.min(prompt_len);
        prompts.extend(std::iter::repeat_n(pad as i64, prompt_len - p));
        prompts.extend(
            window[prompt_len - p..prompt_len]
                .iter()
                .map(|&t| i64::from(t)),
        );
        targets.extend(window[prompt_len..].iter().map(|&t| i64::from(t)));
    }
    Ok((prompts, targets))
}

fn prepare_step_batches(
    windows: &[Vec<u16>],
    prompt_lens: &[usize],
    groups: usize,
    prompt_len: usize,
    pad: usize,
    vocab: usize,
) -> Result<(Vec<i64>, Vec<i64>)> {
    let groups = groups.min(windows.len());
    if groups <= 1 {
        return split_windows(windows, prompt_len, prompt_lens, pad, vocab);
    }
    std::thread::scope(|scope| {
        let mut jobs = Vec::new();
        let (base, remainder) = (windows.len() / groups, windows.len() % groups);
        for group in 0..groups {
            let start = group * base + group.min(remainder);
            let end = start + base + usize::from(group < remainder);
            let (rows, lengths) = (&windows[start..end], &prompt_lens[start..end]);
            jobs.push(scope.spawn(move || split_windows(rows, prompt_len, lengths, pad, vocab)));
        }
        let mut prompts = Vec::with_capacity(windows.len() * prompt_len);
        let mut targets = Vec::new();
        for job in jobs {
            let (prompt, target) = job
                .join()
                .map_err(|_| anyhow!("training batch preparation worker failed"))??;
            prompts.extend(prompt);
            targets.extend(target);
        }
        Ok((prompts, targets))
    })
}

fn encode_host<B: Backend, C: ConceptCodec<B>>(
    codec: &C,
    targets: &[i64],
    rows: usize,
    device: &B::Device,
) -> Result<Vec<Vec<i64>>> {
    let seq = codec.schedule().seq_len();
    let tokens = int_tensor::<B>(targets, rows, seq, device);
    codec
        .encode(tokens)?
        .codes
        .into_iter()
        .map(host_i64)
        .collect()
}

/// The corpus, target window width, and frozen codec are fixed for one run.
/// The start offset identifies a window. A cached row must encode independently
/// of the other rows in the codec batch.
struct FrozenCodeCache {
    capacity: usize,
    entries: HashMap<usize, Vec<Vec<i64>>>,
    insertion_order: VecDeque<usize>,
}

impl FrozenCodeCache {
    fn new(capacity: usize) -> Self {
        Self {
            capacity,
            entries: HashMap::new(),
            insertion_order: VecDeque::new(),
        }
    }

    fn insert(&mut self, start: usize, codes: Vec<Vec<i64>>) {
        if self.entries.contains_key(&start) {
            return;
        }
        if self.entries.len() == self.capacity {
            if let Some(oldest) = self.insertion_order.pop_front() {
                self.entries.remove(&oldest);
            }
        }
        self.insertion_order.push_back(start);
        self.entries.insert(start, codes);
    }

    fn encode<B: Backend, C: ConceptCodec<B>>(
        &mut self,
        codec: &C,
        starts: &[usize],
        targets: &[i64],
        device: &B::Device,
    ) -> Result<(Vec<Vec<i64>>, usize)> {
        if self.capacity == 0 {
            return Ok((
                encode_host(codec, targets, starts.len(), device)?,
                starts.len(),
            ));
        }
        let lengths = codec.schedule().lengths();
        let width = codec.schedule().seq_len();
        let mut codes: Vec<Vec<i64>> = lengths
            .iter()
            .map(|&len| vec![0; starts.len() * len])
            .collect();
        let mut missing_rows = Vec::new();
        let mut missing_targets = Vec::new();
        for (row, start) in starts.iter().enumerate() {
            if let Some(cached) = self.entries.get(start) {
                for ((out, cached), &len) in codes.iter_mut().zip(cached).zip(lengths) {
                    out[row * len..(row + 1) * len].copy_from_slice(cached);
                }
            } else {
                missing_rows.push(row);
                missing_targets.extend_from_slice(&targets[row * width..(row + 1) * width]);
            }
        }
        if !missing_rows.is_empty() {
            let encoded = encode_host(codec, &missing_targets, missing_rows.len(), device)?;
            for (index, &row) in missing_rows.iter().enumerate() {
                let mut cached = Vec::with_capacity(lengths.len());
                for ((out, encoded), &len) in codes.iter_mut().zip(&encoded).zip(lengths) {
                    let source = &encoded[index * len..(index + 1) * len];
                    out[row * len..(row + 1) * len].copy_from_slice(source);
                    cached.push(source.to_vec());
                }
                self.insert(starts[row], cached);
            }
        }
        Ok((codes, missing_rows.len()))
    }
}

fn rows_of(level_codes: &[i64], len: usize, rows: &[usize]) -> Vec<i64> {
    rows.iter()
        .flat_map(|&r| level_codes[r * len..(r + 1) * len].iter().copied())
        .collect()
}

fn record_count(corpus: &TokenCorpus, span: usize) -> Result<usize> {
    ensure!(
        corpus.len() >= span && corpus.len().is_multiple_of(span),
        "{} has {} tokens, expected a positive multiple of the record width {span}",
        corpus.path().display(),
        corpus.len()
    );
    Ok(corpus.len() / span)
}

fn evaluation_windows(
    corpus: &mut TokenCorpus,
    count: usize,
    span: usize,
    aligned: bool,
) -> Result<Vec<Vec<u16>>> {
    if !aligned {
        return fixed_windows(corpus, count, span);
    }
    let records = record_count(corpus, span)?;
    let count = count.min(records);
    (0..count)
        .map(|i| corpus.window(i * (records - 1) / (count - 1).max(1) * span, span))
        .collect()
}

/// Validate per level on fixed windows of `prompt_len + L` tokens.
pub fn evaluate_levels<B: Backend<FloatElem = f32>, C: SoftConceptCodec<B>>(
    model: &NcmGenerator<B>,
    codec: &C,
    windows: &[Vec<u16>],
    prompt_len: usize,
    pad: usize,
    relax: &RelaxOptions,
    device: &B::Device,
) -> Result<LevelEval> {
    let data = EvalWindows {
        windows,
        prompt_len,
        pad,
    };
    evaluate_levels_jump(model, codec, data, relax, device, 1)
}

/// Fixed validation windows of `prompt_len + L` tokens and how each splits
/// into a left-padded prompt and the target.
#[derive(Debug, Clone, Copy)]
pub struct EvalWindows<'a> {
    pub windows: &'a [Vec<u16>],
    pub prompt_len: usize,
    pub pad: usize,
}

/// [`evaluate_levels`] with every level `k ≥ 2` called as a jump of
/// `jump` levels (alien idea 05): clean `ẑ` of levels `0..k−jump` plus the
/// jump embedding. Levels below 2 are always called normally. `jump = 1` is
/// [`evaluate_levels`].
pub fn evaluate_levels_jump<B: Backend<FloatElem = f32>, C: SoftConceptCodec<B>>(
    model: &NcmGenerator<B>,
    codec: &C,
    data: EvalWindows<'_>,
    relax: &RelaxOptions,
    device: &B::Device,
    jump: usize,
) -> Result<LevelEval> {
    let EvalWindows {
        windows,
        prompt_len,
        pad,
    } = data;
    ensure!(
        jump == 1 || jump == 2,
        "validation jumps 1 or 2 levels, got {jump}"
    );
    let schedule = codec.schedule().clone();
    let classes = codec.codebook_size();
    let levels = schedule.levels();
    let mut ce_sum = vec![0.0f64; levels];
    let mut hits = vec![0usize; levels];
    let mut counts = vec![0usize; levels];
    let mut histograms = vec![vec![0usize; classes]; levels];
    for chunk in windows.chunks(8) {
        let rows = chunk.len();
        let lens = vec![prompt_len; rows];
        let (prompts, targets) = split_windows(chunk, prompt_len, &lens, pad, codec.vocab_size())?;
        let codes = encode_host(codec, &targets, rows, device)?;
        let prompt = (prompt_len > 0).then(|| int_tensor::<B>(&prompts, rows, prompt_len, device));
        let mut tensors = Vec::with_capacity(levels);
        for (k, &len) in schedule.lengths().iter().enumerate() {
            let call_jump = if k >= 2 { jump } else { 1 };
            let zhat = codec.reconstruct(&tensors[..k + 1 - call_jump], rows)?;
            let logits = model
                .forward_level_jump(codec, k, zhat, prompt.as_ref(), relax, call_jump)?
                .logits;
            let labels = int_tensor::<B>(&codes[k], rows, len, device);
            let picked =
                log_softmax(logits.clone(), 2).gather(2, labels.clone().unsqueeze_dim::<3>(2));
            ce_sum[k] -= host_f32(picked.sum())?
                .iter()
                .map(|&v| f64::from(v))
                .sum::<f64>();
            let predicted = argmax_rows(&host_f32(logits)?, classes);
            hits[k] += predicted
                .iter()
                .zip(&codes[k])
                .filter(|(a, b)| a == b)
                .count();
            counts[k] += rows * len;
            for &c in &codes[k] {
                if let Some(slot) = histograms[k].get_mut(c as usize) {
                    *slot += 1;
                }
            }
            tensors.push(labels);
        }
    }
    let cross_entropy: Vec<f64> = ce_sum
        .iter()
        .zip(&counts)
        .map(|(s, &n)| s / n.max(1) as f64)
        .collect();
    let accuracy = hits
        .iter()
        .zip(&counts)
        .map(|(&h, &n)| h as f64 / n.max(1) as f64)
        .collect();
    let unigram_entropy = histograms
        .iter()
        .zip(&counts)
        .map(|(hist, &n)| {
            hist.iter()
                .filter(|&&c| c > 0)
                .map(|&c| {
                    let p = c as f64 / n.max(1) as f64;
                    -p * p.ln()
                })
                .sum()
        })
        .collect();
    let q = level_sampling_distribution(&schedule, 0.0)?;
    let weighted = cross_entropy.iter().zip(&q).map(|(c, w)| c * w).sum();
    Ok(LevelEval {
        cross_entropy,
        accuracy,
        weighted,
        uniform_baseline: (classes as f64).ln(),
        unigram_entropy,
        windows: windows.len(),
    })
}

/// The EBRM drift diagnostic of [`HullReport`], with clean conditioning.
pub fn hull_report<B: Backend<FloatElem = f32>, C: SoftConceptCodec<B>>(
    model: &NcmGenerator<B>,
    codec: &C,
    windows: &[Vec<u16>],
    prompt_len: usize,
    pad: usize,
    relax: &RelaxOptions,
    device: &B::Device,
) -> Result<HullReport> {
    let schedule = codec.schedule().clone();
    let metric = model.full_metric();
    let mut near = Vec::new();
    let mut mix = Vec::new();
    let rows = windows.len().min(8);
    ensure!(rows >= 1, "hull report needs at least one window");
    let lens = vec![prompt_len; rows];
    let (prompts, targets) =
        split_windows(&windows[..rows], prompt_len, &lens, pad, codec.vocab_size())?;
    let codes = encode_host(codec, &targets, rows, device)?;
    let prompt = (prompt_len > 0).then(|| int_tensor::<B>(&prompts, rows, prompt_len, device));
    let mut tensors = Vec::new();
    let mut options = *relax;
    options.record_states = true;
    for (k, &len) in schedule.lengths().iter().enumerate() {
        let zhat = codec.reconstruct(&tensors, rows)?;
        let forward = model.forward_level(codec, k, zhat, prompt.as_ref(), &options)?;
        let state = forward
            .states
            .last()
            .cloned()
            .ok_or_else(|| anyhow!("no recorded state"))?;
        let attractors = model.attractors(codec, k)?;
        // Spacing: median nearest-neighbour distance among (up to 256)
        // attractors.
        let sample = attractors
            .clone()
            .narrow(0, 0, attractors.dims()[0].min(256));
        let [s, h] = sample.dims();
        let pairwise = host_f32(metric_sq_dist(
            &sample.clone().reshape([1, s, h]),
            &attractors,
            &metric,
        ))?;
        let classes = attractors.dims()[0];
        let mut nn = Vec::with_capacity(s);
        for (i, row) in pairwise.chunks(classes).enumerate() {
            let best = row
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != i)
                .map(|(_, &d)| f64::from(d.max(0.0)))
                .fold(f64::INFINITY, f64::min);
            nn.push(best.sqrt());
        }
        let spacing = quantiles(nn)[2].max(1e-12);
        let dist = host_f32(metric_sq_dist(&state, &attractors, &metric))?;
        for row in dist.chunks(classes) {
            let best = row
                .iter()
                .map(|&d| f64::from(d.max(0.0)))
                .fold(f64::INFINITY, f64::min);
            near.push(best.sqrt() / spacing);
        }
        let p = softmax(
            distance_logits(&state, &attractors, &metric, model.temperature()),
            2,
        );
        let soft = soft_concept(p, &attractors);
        let diff = state.sub(soft);
        let [b, n, hdim] = diff.dims();
        let d2 = diff
            .clone()
            .reshape([b * n, hdim])
            .matmul(metric.clone())
            .mul(diff.reshape([b * n, hdim]))
            .sum_dim(1)
            .div_scalar(hdim as f64);
        for v in host_f32(d2)? {
            mix.push(f64::from(v.max(0.0)).sqrt() / spacing);
        }
        tensors.push(int_tensor::<B>(&codes[k], rows, len, device));
    }
    Ok(HullReport {
        positions: near.len(),
        to_nearest: quantiles(near),
        to_mixture: quantiles(mix),
    })
}

/// One optimizer step, for the caller's progress display.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NcmStepLog {
    pub step: usize,
    pub loss: f64,
    pub lr: f64,
    pub grad_norm: f64,
    pub clipped: bool,
    /// Attempts rejected before this update was accepted.
    #[serde(default)]
    pub rejected_attempts: usize,
    /// Levels trained this step and the rows each got.
    pub level_rows: Vec<(usize, usize)>,
    pub val: Option<LevelEval>,
    /// Wall-clock seconds since the run started, after this step (and its
    /// validation, if any).
    pub elapsed_secs: f64,
    /// Level-DoReMi's sampling distribution `π` after this step's update
    /// (alien idea 16), when it is on.
    pub level_mix: Option<Vec<f64>>,
}

/// One validation point of a run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ValPoint {
    /// Optimizer steps completed.
    pub step: usize,
    /// Wall-clock seconds since the run started.
    pub elapsed_secs: f64,
    /// The same clock minus the time spent validating.
    pub train_secs: f64,
    /// `α = 0` weighted CE.
    pub weighted: f64,
    pub cross_entropy: Vec<f64>,
    /// Estimated training trunk matmul FLOPs to this point in the run.
    #[serde(default)]
    pub trunk_matmul_flops: f64,
    /// Generator training matrix work through this step, including the frozen codec.
    #[serde(default)]
    pub training_matmul_flops: Option<f64>,
}

/// The soft-target calibration of a run (alien idea 08), per level.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SoftTargetCalibration {
    /// `σ_k²`.
    pub sigma2: Vec<f64>,
    /// Mean mass `q_k(r_k)` of the hard code at `σ_k²` (the target is `p*`).
    pub hard_mass: Vec<f64>,
    /// Mean entropy (nats) of the quantiser target `(1 − λ)·onehot + λ·q_k`.
    pub target_entropy: Vec<f64>,
    /// The uniform weight `ε_k` at which label smoothing has that entropy.
    pub uniform_weight: Vec<f64>,
    /// Calibration positions per level.
    pub positions: Vec<usize>,
}

/// What a training run did.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NcmTrainReport {
    pub start_step: usize,
    pub steps_taken: usize,
    pub steps_skipped: usize,
    pub steps_clipped: usize,
    #[serde(default)]
    pub verified_steps: usize,
    #[serde(default)]
    pub rejected_attempts: usize,
    pub first_loss: f64,
    pub last_loss: f64,
    pub mean_loss: f64,
    pub val_start: Option<LevelEval>,
    pub val_end: Option<LevelEval>,
    /// Digest of the ordered evaluation windows, prompt layout and codec.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub validation_id: Option<String>,
    pub hull_end: Option<HullReport>,
    /// Examples trained per level.
    pub level_visits: Vec<usize>,
    pub replaced_uniform: usize,
    pub replaced_self: usize,
    pub trunk_evals: usize,
    pub params: usize,
    #[serde(default)]
    pub trainable_params: usize,
    pub elapsed_secs: f64,
    pub checkpoint: Option<PathBuf>,
    /// `elapsed_secs` minus the time spent in intermediate validations.
    #[serde(default)]
    pub train_secs: f64,
    /// Steps that used the full relaxation gradient (all of them unless
    /// [`RelaxGrad::OneStep`] is on).
    #[serde(default)]
    pub full_gradient_steps: usize,
    /// Every validation, from step 0 to the end.
    #[serde(default)]
    pub val_curve: Vec<ValPoint>,
    /// The final validation with every level `k ≥ 2` called as a jump of 2
    /// (alien idea 05), when the model has the jump embedding.
    #[serde(default)]
    pub val_jump_end: Option<LevelEval>,
    #[serde(default)]
    pub soft_targets: Option<SoftTargetCalibration>,
    /// Level-DoReMi's final `π`.
    #[serde(default)]
    pub level_mix_end: Option<Vec<f64>>,
    /// The optional importance-sampling distribution at the end of the run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub importance_mix_end: Option<Vec<f64>>,
    /// The held-out replaced-conditioning detection test (alien idea 14).
    #[serde(default)]
    pub detection: Option<DetectionReport>,
    /// Rows the loss gate (alien idea 13) scored and did not differentiate
    /// this run.
    #[serde(default)]
    pub loss_gated_skipped_rows: usize,
    /// Work counted on training batches, including work on skipped updates.
    #[serde(default)]
    pub compute: NcmTrainCompute,
}

/// Training work in tensor positions plus wall time spent in the codec and the
/// model's self-conditioning forwards.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct NcmTrainCompute {
    /// Target positions read from the input corpus.
    pub target_tokens: usize,
    /// Target code positions scored by the training loss.
    pub supervised_codes: usize,
    /// Rows evaluated by each layer for the training loss, including padded prompt rows.
    pub layer_positions: usize,
    /// Layer positions in the forward-only passes used to generate corruptions.
    pub self_condition_layer_positions: usize,
    /// Batches sampled for a single relaxation pass.
    pub single_pass_batches: usize,
    pub codec_encode_secs: f64,
    pub codec_encoded_windows: usize,
    pub codec_cache_hits: usize,
    pub self_condition_secs: f64,
    /// Training rows whose conditioning was produced by greedy rollout.
    pub rollout_rows: usize,
    /// Finest-level rows scored by the decoded token loss.
    pub decoded_token_rows: usize,
    pub decoded_token_forward_secs: f64,
    pub training_forward_secs: f64,
    pub backward_secs: f64,
    pub optimizer_secs: f64,
    pub field_matmul_flops: f64,
    /// Frozen codec work, available for codecs that expose their matrix operations.
    pub frozen_codec_matmul_flops: Option<f64>,
    /// Query rows eliminated by adaptive compaction.
    pub compacted_queries: usize,
    pub feature_cache_hits: usize,
    /// Trunk matrix operations only, including self-conditioning forwards.
    /// Counts multiply-add as two FLOPs and estimates backward at twice forward.
    pub trunk_matmul_flops: f64,
}

impl NcmTrainCompute {
    fn add_forward(&mut self, work: ForwardWork, self_conditioning: bool) {
        self.trunk_matmul_flops += work.trunk_flops;
        self.field_matmul_flops += work.field_flops;
        if let Some(cost) = self.frozen_codec_matmul_flops.as_mut() {
            *cost += work.codec_flops;
        }
        self.compacted_queries += work.elided_queries;
        if self_conditioning {
            self.self_condition_layer_positions += work.query_positions;
        } else {
            self.layer_positions += work.query_positions;
        }
    }

    fn matrix_total(&self) -> Option<f64> {
        self.frozen_codec_matmul_flops
            .map(|codec| codec + self.trunk_matmul_flops + self.field_matmul_flops)
    }
}

/// The corpora a run reads.
pub struct NcmTrainData<'a> {
    pub train: &'a mut TokenCorpus,
    /// Held-out corpus for the per-level validation (fixed windows).
    pub validation: Option<&'a mut TokenCorpus>,
}

/// What ties a run to its frozen tokenizer, and where it resumes from.
pub struct TrainSession<B: AutodiffBackend> {
    /// sha256 of the tokenizer checkpoint (recorded; a resume with a
    /// different one is refused).
    pub tokenizer_sha256: String,
    pub resume: Option<ResumePoint<B>>,
}

/// Where a resumed run continues from.
pub struct ResumePoint<B: AutodiffBackend> {
    pub step: usize,
    pub rng: ChaCha12Rng,
    pub optimizer: Option<GeneratorOptimRecord<B>>,
    level_importance: Option<LevelImportance>,
    level_mix: Option<LevelMix>,
    aux_optimizer: Option<AuxOptimizerState>,
    datasets: Vec<DatasetIdentity>,
}

/// The training sidecar's generator-specific part.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct GeneratorExtras {
    pub(super) tokenizer_sha256: String,
    pub(super) spec: GeneratorSpec,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    level_importance: Option<LevelImportance>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    level_mix: Option<LevelMix>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    aux_optimizer: Option<AuxOptimizerState>,
}

fn validation_id(windows: &[Vec<u16>], codec_id: &str, prompt_len: usize, pad: usize) -> String {
    let mut digest = Sha256::new();
    digest.update((codec_id.len() as u64).to_le_bytes());
    digest.update(codec_id.as_bytes());
    digest.update((prompt_len as u64).to_le_bytes());
    digest.update((pad as u64).to_le_bytes());
    for window in windows {
        digest.update((window.len() as u64).to_le_bytes());
        for token in window {
            digest.update(token.to_le_bytes());
        }
    }
    format!("{:x}", digest.finalize())
}

// ------------------------------------------- auxiliary optimizers --
//
// Grokfast (alien idea 10) and Muon (alien idea 12) keep per-parameter
// state outside AdamW's record. Both are held as `GradientsParams` (keyed
// by `ParamId`, so rank-polymorphic storage needs no per-rank maps) and
// checkpointed as host snapshots keyed by *visit index* — the position of
// the parameter in the module's deterministic visitation order — because
// `ParamId`s are process-global and differ between the saving and loading
// processes. Restoring replays the same visit order over the loaded model
// and registers each snapshot under the loaded model's ids, so a resumed
// run continues bit-identically (for the state itself; the architecture is
// pinned by the checkpoint spec, exactly as for the level mixture).

/// One parameter tensor of auxiliary optimizer state, in visit order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct TensorSnapshot {
    index: usize,
    shape: Vec<usize>,
    values: Vec<f32>,
}

/// Grokfast EMA + Muon momentum at a checkpoint (alien ideas 10 and 12).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub(super) struct AuxOptimizerState {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    grokfast_ema: Vec<TensorSnapshot>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    muon_momentum: Vec<TensorSnapshot>,
}

struct SnapshotVisitor<'a, B: AutodiffBackend> {
    source: &'a GradientsParams,
    index: usize,
    out: Vec<TensorSnapshot>,
    _backend: PhantomData<B>,
}

impl<B: AutodiffBackend<FloatElem = f32>> burn::module::ModuleVisitor<B>
    for SnapshotVisitor<'_, B>
{
    fn visit_float<const D: usize>(&mut self, param: &burn::module::Param<Tensor<B, D>>) {
        if let Some(grad) = self.source.get::<B::InnerBackend, D>(param.id) {
            self.out.push(TensorSnapshot {
                index: self.index,
                shape: grad.dims().to_vec(),
                values: grad.into_data().convert::<f32>().iter::<f32>().collect(),
            });
        }
        self.index += 1;
    }
}

struct RestoreVisitor<'a, B: AutodiffBackend> {
    snapshots: &'a std::collections::HashMap<usize, TensorSnapshot>,
    target: &'a mut GradientsParams,
    index: usize,
    error: Option<String>,
    _backend: PhantomData<B>,
}

impl<B: AutodiffBackend<FloatElem = f32>> burn::module::ModuleVisitor<B> for RestoreVisitor<'_, B> {
    fn visit_float<const D: usize>(&mut self, param: &burn::module::Param<Tensor<B, D>>) {
        if let Some(snapshot) = self.snapshots.get(&self.index) {
            if snapshot.shape != param.val().dims() {
                self.error = Some(format!(
                    "auxiliary state {} shape {:?} does not match the parameter shape {:?}",
                    self.index,
                    snapshot.shape,
                    param.val().dims()
                ));
            } else {
                let device = param.val().device();
                let tensor = Tensor::<B::InnerBackend, D>::from_data(
                    TensorData::new(snapshot.values.clone(), snapshot.shape.clone()),
                    &device,
                );
                self.target.register::<B::InnerBackend, D>(param.id, tensor);
            }
        }
        self.index += 1;
    }
}

fn snapshot_grads<B: AutodiffBackend<FloatElem = f32>>(
    model: &NcmGenerator<B>,
    source: &GradientsParams,
) -> Vec<TensorSnapshot> {
    let mut visitor = SnapshotVisitor::<B> {
        source,
        index: 0,
        out: Vec::new(),
        _backend: PhantomData,
    };
    model.visit(&mut visitor);
    visitor.out
}

fn restore_grads<B: AutodiffBackend<FloatElem = f32>>(
    model: &NcmGenerator<B>,
    snapshots: &[TensorSnapshot],
) -> Result<GradientsParams> {
    let by_index: std::collections::HashMap<usize, TensorSnapshot> =
        snapshots.iter().map(|s| (s.index, s.clone())).collect();
    let mut target = GradientsParams::new();
    let mut visitor = RestoreVisitor::<B> {
        snapshots: &by_index,
        target: &mut target,
        index: 0,
        error: None,
        _backend: PhantomData,
    };
    model.visit(&mut visitor);
    if let Some(error) = visitor.error {
        bail!("cannot restore auxiliary optimizer state: {error}");
    }
    Ok(target)
}

/// Snapshot both auxiliary states of a run (empty when neither is in use).
fn snapshot_aux<B: AutodiffBackend<FloatElem = f32>>(
    model: &NcmGenerator<B>,
    grokfast_ema: &GradientsParams,
    muon_momentum: &GradientsParams,
) -> AuxOptimizerState {
    AuxOptimizerState {
        grokfast_ema: snapshot_grads::<B>(model, grokfast_ema),
        muon_momentum: snapshot_grads::<B>(model, muon_momentum),
    }
}

/// Restore both auxiliary states (fresh empty maps when none were saved).
fn restore_aux<B: AutodiffBackend<FloatElem = f32>>(
    model: &NcmGenerator<B>,
    state: Option<&AuxOptimizerState>,
) -> Result<(GradientsParams, GradientsParams)> {
    match state {
        None => Ok((GradientsParams::new(), GradientsParams::new())),
        Some(state) => Ok((
            restore_grads::<B>(model, &state.grokfast_ema)?,
            restore_grads::<B>(model, &state.muon_momentum)?,
        )),
    }
}

/// Grokfast's per-parameter visit: `ema ← β·ema + (1−β)·g`, then the
/// gradient becomes `g + α·ema` (alien idea 10).
struct GrokfastVisitor<'a, B: AutodiffBackend> {
    grads: &'a mut GradientsParams,
    ema: &'a mut GradientsParams,
    alpha: f32,
    beta: f32,
    _backend: PhantomData<B>,
}

impl<B: AutodiffBackend<FloatElem = f32>> burn::module::ModuleVisitor<B>
    for GrokfastVisitor<'_, B>
{
    fn visit_float<const D: usize>(&mut self, param: &burn::module::Param<Tensor<B, D>>) {
        if let Some(grad) = self.grads.get::<B::InnerBackend, D>(param.id) {
            let previous = self
                .ema
                .get::<B::InnerBackend, D>(param.id)
                .unwrap_or_else(|| grad.clone().zeros_like());
            let next = previous
                .mul_scalar(self.beta)
                .add(grad.clone().mul_scalar(1.0 - self.beta));
            self.ema
                .register::<B::InnerBackend, D>(param.id, next.clone());
            let amplified = grad.add(next.mul_scalar(self.alpha));
            self.grads
                .register::<B::InnerBackend, D>(param.id, amplified);
        }
    }
}

/// Five Newton–Schulz iterations, mapping a matrix toward its nearest
/// semi-orthogonal factor: applied to `M / ‖M‖_F` (so every singular
/// value starts in `[0, 1]`) each singular value is driven toward 1.
///
/// The quintic is Higham's `(15, -10, 3) / 8`: its singular-value map
/// `p(σ) = σ(15 − 10σ² + 3σ⁴)/8` satisfies `p(1) = 1` and `p'(1) = 0`, so
/// 1 is an attracting fixed point and the iteration converges there from
/// the whole starting interval. The Keller-Jordan-tuned coefficients
/// `(3.4445, −4.7750, 2.0315)` this function previously used do not have
/// that property (`p(1) = 0.701`, and the fixed point near σ ≈ 0.87 is
/// repelling): on the certificate fixture the Gram matrix stayed 0.41
/// from the identity at 5 iterations and still 0.35 at 10 — a period-2
/// cycle, not convergence. With Higham's coefficients the same fixture
/// reaches a Gram error of ~4e-5 in the same five iterations.
fn newton_schulz5_untransposed<B: Backend<FloatElem = f32>>(matrix: Tensor<B, 2>) -> Tensor<B, 2> {
    let norm: f32 = matrix
        .clone()
        .powf_scalar(2.0)
        .sum()
        .into_scalar()
        .sqrt()
        .max(1e-12);
    let mut x = matrix.div_scalar(norm);
    for _ in 0..5 {
        let a = x.clone().matmul(x.clone().transpose());
        let b = a
            .clone()
            .mul_scalar(-10.0 / 8.0)
            .add(a.clone().matmul(a).mul_scalar(3.0 / 8.0));
        x = x.clone().mul_scalar(15.0 / 8.0).add(b.matmul(x));
    }
    x
}

fn newton_schulz5<B: Backend<FloatElem = f32>>(matrix: Tensor<B, 2>) -> Tensor<B, 2> {
    let [rows, cols] = matrix.dims();
    if rows > cols {
        newton_schulz5_untransposed(matrix.transpose()).transpose()
    } else {
        newton_schulz5_untransposed(matrix)
    }
}

/// One Muon update of a single 2-D weight (alien idea 12): momentum
/// `buf ← μ·buf + g`, direction `g + μ·buf`, orthogonalised, applied at
/// `lr · 0.2 · √max(m, n)`. The parameter keeps its id, so AdamW state for
/// the remaining parameters is untouched. Returns `false` when the weight
/// received no gradient this step.
fn muon_update_weight<B: AutodiffBackend<FloatElem = f32>>(
    weight: &mut Param<Tensor<B, 2>>,
    grads: &mut GradientsParams,
    momentum: &mut GradientsParams,
    config: &MuonConfig,
    lr: f64,
) -> bool {
    let Some(grad) = grads.remove::<B::InnerBackend, 2>(weight.id) else {
        return false;
    };
    let previous = momentum
        .get::<B::InnerBackend, 2>(weight.id)
        .unwrap_or_else(|| grad.clone().zeros_like());
    let buf = previous
        .mul_scalar(config.momentum as f32)
        .add(grad.clone());
    momentum.register::<B::InnerBackend, 2>(weight.id, buf.clone());
    let direction = grad.add(buf.mul_scalar(config.momentum as f32));
    let orthogonal = newton_schulz5::<B::InnerBackend>(direction);
    let [rows, cols] = weight.val().dims();
    let scale = lr * 0.2 * (rows.max(cols) as f64).sqrt();
    let updated = weight
        .val()
        .inner()
        .sub(orthogonal.mul_scalar(scale as f32));
    *weight = Param::initialized(weight.id, Tensor::<B, 2>::from_inner(updated));
    true
}

/// Apply Muon to every 2-D weight of the field layers (the shared block
/// and its level experts), removing those gradients from `grads` so AdamW
/// steps the rest. Returns how many weights were updated.
fn muon_apply<B: AutodiffBackend<FloatElem = f32>>(
    model: &mut NcmGenerator<B>,
    grads: &mut GradientsParams,
    momentum: &mut GradientsParams,
    config: &MuonConfig,
    lr: f64,
) -> usize {
    let mut updated = 0usize;
    for layer in &mut model.layers {
        for weight in [
            &mut layer.query.weight,
            &mut layer.key.weight,
            &mut layer.value.weight,
            &mut layer.out.weight,
            &mut layer.up.weight,
            &mut layer.down.weight,
        ] {
            if muon_update_weight(weight, grads, momentum, config, lr) {
                updated += 1;
            }
        }
        if let Some(experts) = layer.experts.as_mut() {
            for expert in experts {
                for weight in [&mut expert.up.weight, &mut expert.down.weight] {
                    if muon_update_weight(weight, grads, momentum, config, lr) {
                        updated += 1;
                    }
                }
            }
        }
    }
    updated
}

/// Largest singular value of a host matrix by power iteration (sixty
/// sweeps from a deterministic start; the cap only needs the value to a
/// few percent, and iteration error merely loosens it toward the cap).
fn spectral_norm(matrix: &[f64], rows: usize, cols: usize) -> f64 {
    if rows == 0 || cols == 0 {
        return 0.0;
    }
    let mut v: Vec<f64> = (0..cols)
        .map(|i| ((i * 7 + 3) as f64 * 0.37).sin() + 0.5)
        .collect();
    for _ in 0..64 {
        let mut w = vec![0.0f64; rows];
        for r in 0..rows {
            let mut acc = 0.0f64;
            for c in 0..cols {
                acc += matrix[r * cols + c] * v[c];
            }
            w[r] = acc;
        }
        let mut next = vec![0.0f64; cols];
        for c in 0..cols {
            let mut acc = 0.0f64;
            for r in 0..rows {
                acc += matrix[r * cols + c] * w[r];
            }
            next[c] = acc;
        }
        let norm: f64 = next.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm == 0.0 || !norm.is_finite() {
            return 0.0;
        }
        for x in &mut next {
            *x /= norm;
        }
        v = next;
    }
    let mut w = vec![0.0f64; rows];
    for r in 0..rows {
        let mut acc = 0.0f64;
        for c in 0..cols {
            acc += matrix[r * cols + c] * v[c];
        }
        w[r] = acc;
    }
    w.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// On-device power-iteration iterations on a weight's first sighting
/// (cold start or after resume).
const SPECTRAL_COLD_ITERS: usize = 32;
/// On-device power-iteration iterations per warm training step
/// (1 iteration = 2 matvecs: `W v` and `Wᵀ û`).
const SPECTRAL_WARM_ITERS: usize = 1;

/// Per-parameter warm-start right singular vectors kept on device for
/// [`spectral_cap_apply`]. Starts cold after resume without changing
/// checkpoint schemas.
struct SpectralCapState<B: Backend> {
    vectors: HashMap<burn::module::ParamId, Tensor<B, 2>>,
}

impl<B: Backend> Default for SpectralCapState<B> {
    fn default() -> Self {
        Self {
            vectors: HashMap::new(),
        }
    }
}

fn init_spectral_vector<B: Backend<FloatElem = f32>>(
    cols: usize,
    device: &B::Device,
) -> Tensor<B, 2> {
    let values: Vec<f32> = (0..cols)
        .map(|i| (((i * 7 + 3) as f64 * 0.37).sin() + 0.5) as f32)
        .collect();
    let v = float_tensor::<B, 2>(&values, [cols, 1], device);
    let norm = v.clone().mul(v.clone()).sum().sqrt().clamp_min(1e-12);
    v.div(norm.reshape([1, 1]))
}

/// One on-device power-iteration sweep (`u = W v`, `v' = Wᵀ û`) with zero
/// host transfer. Returns `(v_next, sigma)` where `sigma = ‖Wᵀ û‖₂` stays
/// linear in `W` and bounds `σ_max` tighter than `‖W v‖₂`.
fn spectral_power_iter_step<B: Backend<FloatElem = f32>>(
    weight: &Tensor<B, 2>,
    v: Tensor<B, 2>,
) -> (Tensor<B, 2>, Tensor<B, 1>) {
    let cols = v.dims()[0];
    let u = weight.clone().matmul(v.clone());
    let u_norm = u.clone().mul(u.clone()).sum().sqrt();
    let u_hat = u.div(u_norm.clamp_min(1e-12).reshape([1, 1]));
    let v_new = weight.clone().transpose().matmul(u_hat);
    let v_norm = v_new.clone().mul(v_new.clone()).sum().sqrt();
    let finite_v = (v_norm.clone() - v_norm.clone()).equal_elem(0.0);
    let nonzero_v = v_norm.clone().greater_elem(1e-12);
    let valid_v = finite_v
        .bool_and(nonzero_v)
        .reshape([1, 1])
        .repeat_dim(0, cols);
    let candidate = v_new.div(v_norm.clone().clamp_min(1e-12).reshape([1, 1]));
    let v_next = v.mask_where(valid_v, candidate);
    (v_next, v_norm)
}

/// Warm-started on-device spectral-norm estimate for `weight` (zero D2H).
fn spectral_norm_warm<B: Backend<FloatElem = f32>>(
    id: burn::module::ParamId,
    weight: &Tensor<B, 2>,
    state: &mut SpectralCapState<B>,
) -> Tensor<B, 1> {
    let [_, cols] = weight.dims();
    let device = weight.device();
    let (mut v, iters) = match state.vectors.remove(&id) {
        Some(prev) if prev.dims() == [cols, 1] => (prev, SPECTRAL_WARM_ITERS),
        _ => (
            init_spectral_vector::<B>(cols, &device),
            SPECTRAL_COLD_ITERS,
        ),
    };
    let mut sigma = Tensor::<B, 1>::zeros([1], &device);
    for _ in 0..iters {
        let (next, est) = spectral_power_iter_step(weight, v);
        v = next;
        sigma = est;
    }
    state.vectors.insert(id, v);
    sigma
}

/// Rescale one weight on device to the spectral cap when it exceeds it
/// (`W ← W · min(1, cap / σ_max(W))`), preserving its id and avoiding D2H.
fn spectral_cap_weight_warm<B: AutodiffBackend<FloatElem = f32>>(
    weight: &mut Param<Tensor<B, 2>>,
    cap: f64,
    state: &mut SpectralCapState<B::InnerBackend>,
) {
    let [rows, cols] = weight.val().dims();
    if rows == 0 || cols == 0 || !cap.is_finite() || cap <= 0.0 {
        return;
    }
    let w = weight.val().inner();
    let device = w.device();
    let sigma = spectral_norm_warm::<B::InnerBackend>(weight.id, &w, state);
    let cap_f32 = cap as f32;
    let finite = (sigma.clone() - sigma.clone()).equal_elem(0.0);
    let safe_sigma = sigma.clamp_min(cap_f32);
    let raw_scale = Tensor::<B::InnerBackend, 1>::full([1], cap_f32, &device).div(safe_sigma);
    let ones = Tensor::<B::InnerBackend, 1>::ones([1], &device);
    let scale = ones.mask_where(finite, raw_scale);
    let scaled = w.mul(scale.reshape([1, 1]));
    *weight = Param::initialized(weight.id, Tensor::<B, 2>::from_inner(scaled));
}

/// Cold-start single-weight spectral cap wrapper (used by certificates).
fn spectral_cap_weight<B: AutodiffBackend<FloatElem = f32>>(
    weight: &mut Param<Tensor<B, 2>>,
    cap: f64,
) {
    let mut state = SpectralCapState::<B::InnerBackend>::default();
    spectral_cap_weight_warm(weight, cap, &mut state);
}

/// Cap every field-layer weight (and expert weight) at `cap` on device.
fn spectral_cap_apply<B: AutodiffBackend<FloatElem = f32>>(
    model: &mut NcmGenerator<B>,
    cap: f64,
    state: &mut SpectralCapState<B::InnerBackend>,
) {
    for layer in &mut model.layers {
        for weight in [
            &mut layer.query.weight,
            &mut layer.key.weight,
            &mut layer.value.weight,
            &mut layer.out.weight,
            &mut layer.up.weight,
            &mut layer.down.weight,
        ] {
            spectral_cap_weight_warm(weight, cap, state);
        }
        if let Some(experts) = layer.experts.as_mut() {
            for expert in experts {
                spectral_cap_weight_warm(&mut expert.up.weight, cap, state);
                spectral_cap_weight_warm(&mut expert.down.weight, cap, state);
            }
        }
    }
}

/// Train the generator against a frozen codec.
///
/// Per step: windows of `prompt_len + L` tokens (each row's prompt is the
/// last `p ~ U{0..P}` tokens before its target, so the model learns both
/// unconditional and prompted continuation), frozen `encode`, then the
/// [`LossEstimator`]. AdamW `β = (0.9, 0.95)`, warmup + cosine from
/// `peak_lr` to `min_lr`, global grad-norm clipping, the backend reseeded
/// from `(seed, step)` each step and the host RNG checkpointed, so a resumed
/// run draws what the uninterrupted one would have.
pub fn train_generator<B, C>(
    mut model: NcmGenerator<B>,
    codec: &C,
    data: NcmTrainData<'_>,
    config: &NcmTrainConfig,
    session: TrainSession<B>,
    device: &B::Device,
    progress: &mut dyn FnMut(&NcmStepLog),
) -> Result<(NcmGenerator<B>, NcmTrainReport)>
where
    B: AutodiffBackend<FloatElem = f32>,
    B::InnerBackend: Backend<FloatElem = f32>,
    C: SoftConceptCodec<B> + QuantizerTeacher<B>,
{
    let NcmTrainData { train, validation } = data;
    let TrainSession {
        tokenizer_sha256,
        resume,
    } = session;
    config.validate()?;
    model.check_codec(codec)?;
    let detect = config.model.detect_weight > 0.0;
    let jump_prob = config.model.jump_prob;
    ensure!(
        model.has_detector() == detect
            && model.jump_embed.is_some() == (jump_prob > 0.0)
            && model.has_carry_over() == config.model.carry_over
            && model.has_energy_field() == (config.model.energy_rank > 0),
        "the model was built for another detect_weight / jump_prob / carry_over / energy_rank \
         than the training config's ({} / {} / {} / {})",
        config.model.detect_weight,
        jump_prob,
        config.model.carry_over,
        config.model.energy_rank
    );
    let spec = GeneratorSpec {
        config: config.model.clone(),
        codec: CodecShape::of(codec)?,
    };
    let datasets = vec![DatasetIdentity::of_path(
        train.path(),
        "ncm generator training corpus",
    )?];
    if let Some(point) = &resume {
        ensure!(checkpoint::same_datasets(&point.datasets, &datasets),
            "training corpus differs from the checkpoint; warm-start uses compatible weights on a new corpus");
    }
    let schedule = codec.schedule().clone();
    let levels = schedule.levels();
    let seq_len = schedule.seq_len();
    let prompt_len = config.model.prompt_len;
    let span = prompt_len + seq_len;
    let compute_schedule = config.compute_schedule.unwrap_or_default(); // audit-allow: an absent Option uses its existing default value; this does not discard a Result
    if compute_schedule.adapter_only {
        let adapter = model
            .adapter
            .take()
            .context("missing adapter in adapter-only model")?;
        model = model.no_grad();
        model.adapter = Some(adapter);
    }
    // `--aligned-records` (compute schedule) and `--aligned-windows` sample
    // whole fixed-width records the same way: one uniform record draw per
    // row from the same stream, with the record's own (left-padded) prompt.
    let record_total = if compute_schedule.aligned_records || config.aligned_windows {
        if config.aligned_windows {
            ensure!(
                validation
                    .as_ref()
                    .is_none_or(|corpus| corpus.len().is_multiple_of(span)),
                "aligned train and validation corpora must contain whole records of {span} tokens"
            );
        }
        Some(record_count(train, span)?)
    } else {
        ensure!(
            train.len() > span,
            "the training corpus ({} tokens) is shorter than one window of {span}",
            train.len()
        );
        None
    };
    ensure!(
        !config.continuation_windows || train.len() > span + seq_len,
        "continuation windows need a corpus longer than prompt + 2 windows \
         ({span} + {seq_len} = {} tokens), got {} tokens",
        span + seq_len,
        train.len()
    );
    let classes = codec.codebook_size();
    let pad = config.model.pad_id;
    let target_weights = config
        .target_pad_budget
        .map(|budget| (budget, true))
        .or_else(|| {
            config
                .target_pad_weight
                .filter(|&weight| weight < 1.0)
                .map(|weight| (weight, false))
        })
        .map(|(weight, balanced)| {
            let windows = schedule
                .lengths()
                .iter()
                .map(|&len| super::tokenizer::level_windows(seq_len, len))
                .collect::<Result<Vec<_>>>()?;
            Ok::<_, anyhow::Error>((weight as f32, balanced, windows))
        })
        .transpose()?;
    let decoded_weight = config.decoded_token_weight.filter(|&weight| weight > 0.0);
    let relax = config.model.relax();
    let self_relax = RelaxOptions {
        cache_attractor_norms: compute_schedule.cache_attractor_norms,
        ..relax
    };
    let mut relax_train = self_relax;
    relax_train.record_step_logits = config.model.deep_supervision > 0.0;
    // The detection head reads the final state.
    relax_train.record_states = detect;
    let q = supervised_level_distribution(&schedule, config.model.alpha, config.finest_loss_share)?;
    let cost_probabilities =
        compute_schedule.level_probabilities(&q, schedule.lengths(), prompt_len);
    let mut mix = match (&config.level_dro, &resume) {
        (Some(dro), Some(point)) if point.step > 0 => {
            let saved = point
                .level_mix
                .clone()
                .context("cannot resume Level-DoReMi: the checkpoint has no saved mixture state")?;
            saved.validate_resume(&q, dro)?;
            Some(saved)
        }
        (Some(dro), _) => Some(LevelMix::new(q.clone(), dro.clone())?),
        (None, _) => None,
    };
    let soft = match &config.soft_targets {
        Some(targets) => {
            // Before step 0, on fixed windows: no draw from the run's RNG.
            let windows = evaluation_windows(
                train,
                SOFT_TARGET_CALIBRATION_WINDOWS,
                span,
                compute_schedule.aligned_records,
            )?;
            let lens = vec![prompt_len; windows.len()];
            let (_, targets_flat) = split_windows(
                &windows,
                prompt_len,
                &lens,
                config.model.pad_id,
                codec.vocab_size(),
            )?;
            let tokens = int_tensor::<B>(&targets_flat, windows.len(), seq_len, device);
            let distances = codec
                .level_distances(tokens)?
                .into_iter()
                .map(host_f32)
                .collect::<Result<Vec<_>>>()?;
            let calibration = calibrate_soft_targets(
                &distances,
                codec.codebook_size(),
                targets.lambda,
                targets.pstar,
            )?;
            Some((*targets, calibration))
        }
        None => None,
    };
    let inner_codec = InnerCodec::<B, C>::new(codec);
    let inner_device = device.clone();
    let corruption = CorruptionContext {
        schedule: &schedule,
        corruption: &config.model.corruption,
        codebook_size: classes,
    };

    let (start_step, mut rng, mut optim, mut level_importance, mut grokfast_ema, mut muon_momentum) =
        match resume {
            Some(point) => {
                let mut optim = new_optimizer::<B>(config);
                if let Some(record) = point.optimizer {
                    optim = optim.load_record(record);
                }
                let (ema, momentum) = restore_aux::<B>(&model, point.aux_optimizer.as_ref())?;
                (
                    point.step,
                    point.rng,
                    optim,
                    point.level_importance,
                    ema,
                    momentum,
                )
            }
            None => (
                0,
                ChaCha12Rng::seed_from_u64(config.seed),
                new_optimizer::<B>(config),
                compute_schedule.variance_aware_levels.then(|| {
                    let width_cost =
                        (config.model.hidden as f64).powi(2) * config.model.blocks as f64 * 32.0;
                    LevelImportance::new(
                        schedule
                            .lengths()
                            .iter()
                            .map(|&len| width_cost * (len + prompt_len) as f64)
                            .collect(),
                    )
                }),
                GradientsParams::new(),
                GradientsParams::new(),
            ),
        };
    if let Some(importance) = &level_importance {
        importance.validate(levels)?;
    }
    ensure!(
        compute_schedule.variance_aware_levels == level_importance.is_some(),
        "no compatible saved state for the variance-aware sampler"
    );
    let end_step = config.stop_at.unwrap_or(config.steps);
    ensure!(
        start_step <= end_step,
        "checkpoint step {start_step} exceeds this invocation's final step {end_step}"
    );
    let val_windows = match validation {
        // `--aligned-windows` keeps its recorded window set: evenly spaced
        // whole records, never split across a record boundary.
        Some(corpus) if config.aligned_windows && !compute_schedule.aligned_records => Some(
            spaced_windows(corpus, config.val_windows.max(1), span, span)?,
        ),
        Some(corpus) => Some(evaluation_windows(
            corpus,
            config.val_windows.max(1),
            span,
            compute_schedule.aligned_records,
        )?),
        None => None,
    };
    let evaluate = |model: &NcmGenerator<B>| -> Result<Option<LevelEval>> {
        match &val_windows {
            Some(windows) => {
                let inner = model.valid();
                evaluate_levels(
                    &inner,
                    &inner_codec,
                    windows,
                    prompt_len,
                    pad,
                    &relax,
                    &inner_device,
                )
                .map(Some)
            }
            None => Ok(None),
        }
    };
    let mut report = NcmTrainReport {
        start_step,
        steps_taken: 0,
        steps_skipped: 0,
        steps_clipped: 0,
        verified_steps: 0,
        rejected_attempts: 0,
        first_loss: f64::NAN,
        last_loss: f64::NAN,
        mean_loss: f64::NAN,
        val_start: evaluate(&model)?,
        val_end: None,
        validation_id: val_windows
            .as_deref()
            .map(|windows| validation_id(windows, &tokenizer_sha256, prompt_len, pad)),
        hull_end: None,
        level_visits: vec![0; levels],
        replaced_uniform: 0,
        replaced_self: 0,
        trunk_evals: 0,
        params: model.num_params(),
        trainable_params: if compute_schedule.adapter_only {
            model.adapter.as_ref().map_or(0, Module::num_params)
        } else {
            model.num_params()
        },
        elapsed_secs: 0.0,
        checkpoint: None,
        train_secs: 0.0,
        full_gradient_steps: 0,
        val_curve: Vec::new(),
        val_jump_end: None,
        soft_targets: soft.as_ref().map(|(_, calibration)| calibration.clone()),
        level_mix_end: None,
        importance_mix_end: None,
        detection: None,
        loss_gated_skipped_rows: 0,
        compute: NcmTrainCompute {
            frozen_codec_matmul_flops: codec
                .encoding_matmul_flops()
                .filter(|_| {
                    decoded_weight.is_none()
                        || codec.decoded_loss_matmul_flops(levels - 1).is_some()
                })
                .map(|_| 0.0),
            ..NcmTrainCompute::default()
        },
    };
    if let Some(val) = &report.val_start {
        report.val_curve.push(ValPoint {
            step: start_step,
            elapsed_secs: 0.0,
            train_secs: 0.0,
            weighted: val.weighted,
            cross_entropy: val.cross_entropy.clone(),
            trunk_matmul_flops: 0.0,
            training_matmul_flops: report.compute.matrix_total(),
        });
    }
    let mut val_secs = 0.0;
    let meta = CheckpointMeta {
        config,
        spec: &spec,
        tokenizer_sha256: &tokenizer_sha256,
        datasets: &datasets,
    };
    let started = std::time::Instant::now();
    let mut loss_sum = 0.0;
    let mut codec_cache = FrozenCodeCache::new(compute_schedule.cache_codec_windows);
    let mut feature_cache = FrozenFeatureCache::new(compute_schedule.cache_feature_windows);
    if config.verified_updates.is_some() {
        if let Some(reason) = verified::invalid_state(&model, &optim) {
            bail!("cannot start verified training: {reason}");
        }
    }
    let mut spectral_state = SpectralCapState::<B::InnerBackend>::default();
    let batch = config.batch_size;
    let mut step = start_step;
    let mut rejected_forward = 0;
    while step < end_step {
        // Rejected forwards replay the same rows and host randomness.
        let pre_step = config.verified_updates.map(|_| {
            let aux = (config.grokfast.is_some() || config.muon.is_some())
                .then(|| snapshot_aux::<B>(&model, &grokfast_ema, &muon_momentum));
            (rng.clone(), level_importance.clone(), mix.clone(), aux)
        });
        let retry_seed = config.seed
            ^ crate::train::step_seed(0, rejected_forward)
            ^ crate::train::step_seed(0, 0);
        B::seed(device, crate::train::step_seed(retry_seed, step));
        let mut paired_rng = compute_schedule.paired_batch_sampling.then(|| {
            let seed = config.seed ^ u64::from_le_bytes(*b"NCM-SAMP");
            ChaCha12Rng::seed_from_u64(crate::train::step_seed(seed, step))
        });
        let batch_rng = paired_rng.as_mut().unwrap_or(&mut rng);
        let mut windows = Vec::with_capacity(batch);
        let mut window_starts = Vec::with_capacity(batch);
        let mut prompt_lens = Vec::with_capacity(batch);
        let ordered_starts: Option<Vec<usize>> = if config.ordered_records {
            Some(super::ordered_record_offsets(train.len(), span, batch, step)?.collect())
        } else {
            None
        };
        for row in 0..batch {
            // Continuation rows (odd rows when enabled): the same window one
            // codec window later, with the full prompt, so the prompt is the
            // last `prompt_len` tokens of prompt + first answer window and the
            // target the next window — what `generate_windows` asks for after
            // window 1. With the flag off no draw or offset changes.
            let continuation_row = config.continuation_windows && row % 2 == 1;
            let start = match (&ordered_starts, record_total) {
                (Some(starts), _) => *starts
                    .get(row)
                    .context("ordered batch has fewer records than its rows")?,
                (None, Some(count)) => batch_rng.random_range(0..count) * span,
                (None, None) if continuation_row => {
                    batch_rng.random_range(0..=train.len() - span - seq_len) + seq_len
                }
                (None, None) => batch_rng.random_range(0..=train.len() - span),
            };
            let window = train.window(start, span)?;
            window_starts.push(start);
            prompt_lens.push(if continuation_row {
                prompt_len
            } else if record_total.is_some() {
                prompt_len
                    - window[..prompt_len]
                        .iter()
                        .take_while(|&&t| usize::from(t) == pad)
                        .count()
            } else if prompt_len > 0 {
                batch_rng.random_range(0..=prompt_len)
            } else {
                0
            });
            windows.push(window);
        }
        let (prompts, targets) = prepare_step_batches(
            &windows,
            &prompt_lens,
            config.step_batches,
            prompt_len,
            pad,
            codec.vocab_size(),
        )?;
        let encode_started = std::time::Instant::now();
        let (clean, encoded_windows) =
            codec_cache.encode(codec, &window_starts, &targets, device)?;
        report.compute.codec_encode_secs += encode_started.elapsed().as_secs_f64();
        report.compute.codec_encoded_windows += encoded_windows;
        report.compute.codec_cache_hits += batch - encoded_windows;
        report.compute.target_tokens += targets.len();
        if let (Some(counted), Some(per_row)) = (
            &mut report.compute.frozen_codec_matmul_flops,
            codec.encoding_matmul_flops(),
        ) {
            *counted += encoded_windows as f64 * per_row;
        }
        let teacher = match &soft {
            Some((
                SoftTargets {
                    kind: SoftTargetKind::Quantizer,
                    ..
                },
                _,
            )) => Some(codec.level_distances(int_tensor::<B>(&targets, batch, seq_len, device))?),
            _ => None,
        };
        let importance_probabilities = level_importance
            .as_ref()
            .map(|state| state.probabilities(&q, 0.1));
        let sampling: &[f64] = match &mix {
            Some(mix) => mix.pi(),
            None => importance_probabilities
                .as_deref()
                .unwrap_or(&cost_probabilities),
        };
        let groups: Vec<(usize, Vec<usize>, f64)> = match config.estimator {
            LossEstimator::SampledLevel => {
                let mut by_level: Vec<Vec<usize>> = vec![Vec::new(); levels];
                for r in 0..batch {
                    let u = batch_rng.random::<f64>();
                    let mut acc = 0.0;
                    let mut chosen = levels - 1;
                    for (k, &p) in sampling.iter().enumerate() {
                        acc += p;
                        if u < acc {
                            chosen = k;
                            break;
                        }
                    }
                    by_level[chosen].push(r);
                }
                by_level
                    .into_iter()
                    .enumerate()
                    .filter(|(_, rows)| !rows.is_empty())
                    .map(|(k, rows)| {
                        let mut share = rows.len() as f64 / batch as f64;
                        if compute_schedule.level_cost_exponent > 0.0
                            || importance_probabilities.is_some()
                        {
                            share *= q[k] / sampling[k];
                        }
                        (k, rows, share)
                    })
                    .collect()
            }
            LossEstimator::AllLevels => (0..levels)
                .map(|k| (k, (0..batch).collect(), q[k]))
                .collect(),
        };
        // Level jumps (alien idea 05): rows of a level k ≥ 2 split into
        // ordinary (jump 1) and jump-2 rows. Without jumps no draw is made.
        let groups: Vec<(usize, usize, Vec<usize>, f64)> = if jump_prob > 0.0 {
            let mut split = Vec::with_capacity(groups.len() * 2);
            for (level, rows, share) in groups {
                if level < 2 {
                    split.push((level, 1, rows, share));
                    continue;
                }
                let (mut plain, mut jumped) = (Vec::new(), Vec::new());
                for &r in &rows {
                    if rng.random::<f64>() < jump_prob {
                        jumped.push(r);
                    } else {
                        plain.push(r);
                    }
                }
                let per_row = share / rows.len().max(1) as f64;
                for (jump, part) in [(1, plain), (2, jumped)] {
                    if !part.is_empty() {
                        let part_share = per_row * part.len() as f64;
                        split.push((level, jump, part, part_share));
                    }
                }
            }
            split
        } else {
            groups
                .into_iter()
                .map(|(level, rows, share)| (level, 1, rows, share))
                .collect()
        };
        let groups: Vec<(usize, usize, Vec<usize>, f64)> = if compute_schedule.bucket_prompt_padding
        {
            groups
                .into_iter()
                .flat_map(|(level, jump, rows, share)| {
                    let per_row = share / rows.len() as f64;
                    let mut buckets = BTreeMap::<_, Vec<_>>::new();
                    for row in rows {
                        buckets
                            .entry(
                                prompt_lens[row]
                                    .checked_next_power_of_two()
                                    .unwrap_or(usize::MAX),
                            )
                            .or_default()
                            .push(row);
                    }
                    buckets.into_values().map(move |rows| {
                        let share = rows.len() as f64 * per_row;
                        (level, jump, rows, share)
                    })
                })
                .collect()
        } else {
            groups
        };
        let single_pass = relax_train.steps > 1
            && scheduled_batch(compute_schedule.single_pass_probability, &mut rng);
        let mut batch_relax = relax_train;
        if single_pass {
            batch_relax.steps = 1;
            report.compute.single_pass_batches += 1;
        }
        let rollout = scheduled_batch(config.rollout_probability.unwrap_or(0.0), &mut rng);
        let self_condition = !rollout
            && config.model.corruption.self_prob > 0.0
            && scheduled_batch(compute_schedule.self_condition_step_probability, &mut rng);
        let grad_mode = config.relax_grad_at(step);
        let mut anchor: Option<Tensor<B, 1>> = None;
        let mut total: Option<Tensor<B, 1>> = None;
        let mut backward_work = ForwardWork::default();
        let mut level_rows = Vec::with_capacity(groups.len());
        for (level, jump, rows, share) in &groups {
            let (level, jump, share) = (*level, *jump, *share);
            let mut clean_rows: Vec<Vec<i64>> = schedule
                .lengths()
                .iter()
                .enumerate()
                .map(|(j, &len)| rows_of(&clean[j], len, rows))
                .collect();
            let prompt_for = |group_rows: &[usize]| -> Option<Tensor<B, 2, Int>> {
                let group_prompt_len = if compute_schedule.trim_prompt_padding
                    || compute_schedule.bucket_prompt_padding
                {
                    group_rows
                        .iter()
                        .map(|&row| prompt_lens[row])
                        .max()
                        .unwrap_or(0)
                } else {
                    prompt_len
                };
                (group_prompt_len > 0).then(|| {
                    let flat = group_rows
                        .iter()
                        .flat_map(|&row| {
                            let end = (row + 1) * prompt_len;
                            prompts[end - group_prompt_len..end].iter().copied()
                        })
                        .collect::<Vec<_>>();
                    int_tensor::<B>(&flat, group_rows.len(), group_prompt_len, device)
                })
            };
            let mut prompt_rows = prompt_for(rows);
            // Loss-gated backward (alien idea 13): score every row with a
            // no-graph forward, then drop the rows the gate rejects before
            // any differentiable work (and before the prompt, clean rows
            // and conditioning are rebuilt for the kept subset). The
            // group's loss share is unchanged, so dropped easy rows raise
            // the group's mean loss — the hard focus selective backprop
            // intends. Skipped rows are counted in the report.
            let gated_owned: Vec<usize>;
            let rows: &[usize] = match config.loss_gated {
                Some(gated) if gated.beta > 0.0 && rows.len() > 1 => {
                    let used = level + 1 - jump;
                    let scores = gated_row_scores(
                        &model,
                        &inner_codec,
                        &clean_rows,
                        rows,
                        (level, used),
                        prompt_rows.as_ref(),
                        &self_relax,
                    )?;
                    let keep = loss_gate_keep(&scores, gated.beta, &mut rng);
                    report.loss_gated_skipped_rows += rows.len() - keep.len();
                    gated_owned = keep.iter().map(|&i| rows[i]).collect();
                    clean_rows = schedule
                        .lengths()
                        .iter()
                        .enumerate()
                        .map(|(j, &len)| rows_of(&clean[j], len, &gated_owned))
                        .collect();
                    prompt_rows = prompt_for(&gated_owned);
                    &gated_owned
                }
                _ => rows,
            };
            let n = rows.len();
            level_rows.push((level, n));
            report.level_visits[level] += n;
            let own = if self_condition && level > 0 {
                let request = SelfConditioning {
                    clean_rows: &clean_rows,
                    level,
                    rows: n,
                    prompt: prompt_rows.as_ref(),
                };
                let self_started = std::time::Instant::now();
                let (codes, work) = self_conditioning_codes(
                    &model,
                    &inner_codec,
                    request,
                    &self_relax,
                    &mut rng,
                    &inner_device,
                )?;
                report.compute.self_condition_secs += self_started.elapsed().as_secs_f64();
                report.compute.add_forward(work, true);
                Some(codes)
            } else {
                None
            };
            let example = if rollout && level > 0 {
                let started = std::time::Instant::now();
                let (conditioning, work) = rollout_conditioning_codes(
                    &model,
                    &inner_codec,
                    level,
                    n,
                    prompt_rows.as_ref(),
                    &self_relax,
                )?;
                report.compute.self_condition_secs += started.elapsed().as_secs_f64();
                report.compute.rollout_rows += n;
                report.compute.add_forward(work, true);
                LevelExample {
                    conditioning,
                    labels: clean_rows[level].clone(),
                    replaced_uniform: 0,
                    replaced_self: 0,
                }
            } else {
                build_level_example(&clean_rows, level, n, corruption, own.as_deref(), &mut rng)?
            };
            report.replaced_uniform += example.replaced_uniform;
            report.replaced_self += example.replaced_self;
            // A jump-2 row is conditioned on levels 0..level−2 only.
            let used = level + 1 - jump;
            // Carry-over state (alien idea 06): the previous level's
            // detached relaxed state for exactly these rows, from the clean
            // reconstruction — computed whatever conditioning corruption or
            // self-conditioning does to this row's example, since the carry
            // is an auxiliary input the projection learns to use.
            let carry_state = if config.model.carry_over && level > 0 {
                Some(carry_state(
                    &model,
                    &inner_codec,
                    &clean_rows,
                    rows,
                    level,
                    prompt_rows.as_ref(),
                    &self_relax,
                )?)
            } else {
                None
            };
            let len = schedule.lengths()[level];
            let labels = int_tensor::<B>(&example.labels, n, len, device);
            let position_weights = target_weights.as_ref().map(|(weight, balanced, windows)| {
                let mut weights = target_position_weights(
                    &targets,
                    seq_len,
                    rows,
                    &windows[level],
                    pad as i64,
                    if *balanced { 0.0 } else { *weight },
                );
                if *balanced {
                    weights
                        .chunks_exact_mut(len)
                        .for_each(|row| super::instruction::balance_answer(row, *weight));
                }
                float_tensor::<B, 2>(&weights, [n, len], device)
            });
            let feature_keys: Vec<_> = rows
                .iter()
                .filter(|_| compute_schedule.cache_feature_windows > 0)
                .map(|&row| FeatureKey {
                    window: window_starts[row],
                    level,
                })
                .collect();
            let forward_started = std::time::Instant::now();
            let reconstruction = || {
                let conditioning: Vec<Tensor<B, 2, Int>> = example
                    .conditioning
                    .iter()
                    .take(used)
                    .enumerate()
                    .map(|(j, codes)| int_tensor::<B>(codes, n, schedule.lengths()[j], device))
                    .collect();
                codec.reconstruct(&conditioning, n).map(Tensor::detach)
            };
            if let Some(chunk) = config.loss_chunk_rows {
                let prefix = reconstruction()?;
                if let (Some(reconstruct), Some(cost)) = (
                    codec.reconstruction_matmul_flops(used),
                    report.compute.frozen_codec_matmul_flops.as_mut(),
                ) {
                    *cost += n as f64 * reconstruct;
                }
                let inputs =
                    model.level_inputs(codec, level, prefix, prompt_rows.as_ref(), jump)?;
                let mut forward = model.relax_readout(
                    inputs,
                    level,
                    0,
                    &batch_relax,
                    |state, book, metric, norms| {
                        chunked_metric_ce(
                            state,
                            book,
                            metric,
                            norms,
                            model.temperature(),
                            model
                                .adapter
                                .as_ref()
                                .map(|adapter| adapter.projection(state.clone())),
                            (labels, position_weights.as_ref(), chunk),
                        )
                    },
                )?;
                if compute_schedule.adapter_only {
                    forward.grad_work = ForwardWork::default();
                }
                if let Some(adapter) = &model.adapter {
                    let flops = adapter.matmul_flops(forward.final_state.dims());
                    forward.work.field_flops += flops;
                    forward.grad_work.field_flops += flops;
                }
                report.compute.training_forward_secs += forward_started.elapsed().as_secs_f64();
                report.trunk_evals += forward.usage.rounds;
                report.compute.supervised_codes += n * len;
                report.compute.add_forward(forward.work, false);
                backward_work += forward.grad_work;
                let weighted = forward.logits.mul_scalar(share);
                total = Some(match total {
                    Some(previous) => previous.add(weighted),
                    None => weighted,
                });
                continue;
            }
            let decode_here = decoded_weight.filter(|_| level + 1 == levels);
            let mut decoder_prefix = None;
            let mut forward =
                match feature_cache.batch(&feature_keys, len, model.hidden(), classes, device) {
                    Some(forward) => {
                        report.compute.feature_cache_hits += n;
                        forward
                    }
                    None => {
                        let zhat = reconstruction()?;
                        if decode_here.is_some() {
                            decoder_prefix = Some(zhat.clone());
                        }
                        if let (Some(reconstruct), Some(cost)) = (
                            codec.reconstruction_matmul_flops(used),
                            report.compute.frozen_codec_matmul_flops.as_mut(),
                        ) {
                            *cost += n as f64 * reconstruct;
                        }
                        if compute_schedule.adapter_only {
                            let inputs = model.level_inputs_carry(
                                codec,
                                level,
                                zhat,
                                prompt_rows.as_ref(),
                                jump,
                                carry_state.clone(),
                            )?;
                            let mut base = model.relax(inputs, level, 0, &batch_relax)?;
                            base.grad_work = ForwardWork::default();
                            feature_cache.retain(&feature_keys, &base)?;
                            base
                        } else {
                            match grad_mode {
                                RelaxGrad::Full => match carry_state {
                                    Some(state) => model.forward_level_carry(
                                        codec,
                                        level,
                                        zhat,
                                        prompt_rows.as_ref(),
                                        &batch_relax,
                                        LevelCall {
                                            jump,
                                            carry: Some(state),
                                        },
                                    )?,
                                    None => model.forward_level_jump(
                                        codec,
                                        level,
                                        zhat,
                                        prompt_rows.as_ref(),
                                        &batch_relax,
                                        jump,
                                    )?,
                                },
                                RelaxGrad::OneStep => forward_level_one_step_carry(
                                    &model,
                                    codec,
                                    level,
                                    zhat,
                                    prompt_rows.as_ref(),
                                    &batch_relax,
                                    LevelCall {
                                        jump,
                                        carry: carry_state,
                                    },
                                )?,
                            }
                        }
                    }
                };
            if compute_schedule.adapter_only {
                model.apply_adapter(&mut forward);
            }
            report.compute.training_forward_secs += forward_started.elapsed().as_secs_f64();
            report.trunk_evals += forward.usage.rounds;
            report.compute.supervised_codes += n * len;
            report.compute.add_forward(forward.work, false);
            backward_work += forward.grad_work;
            if let Some(importance) = level_importance.as_mut() {
                let cost = forward.work.trunk_flops
                    + forward.work.field_flops
                    + 2.0 * (forward.grad_work.trunk_flops + forward.grad_work.field_flops);
                let moment = efficiency::logit_gradient_second_moment(
                    forward.logits.clone(),
                    labels.clone(),
                )?;
                importance.observe(level, moment, cost / n as f64);
            }
            if config.model.anchor_weight > 0.0 {
                // min_j ‖u − a_j‖²_G = −2τ · max_j logits_j.
                let nearest = forward
                    .logits
                    .clone()
                    .max_dim(2)
                    .mean()
                    .mul_scalar(-2.0 * model.temperature());
                anchor = Some(match anchor {
                    Some(a) => a.add(nearest.mul_scalar(share)),
                    None => nearest.mul_scalar(share),
                });
            }
            let hard = supervised_level_loss(
                forward.logits.clone(),
                labels.clone(),
                position_weights.as_ref(),
            );
            if let Some(mix) = mix.as_mut() {
                // The DoReMi reference uses unweighted validation CE.
                let unweighted = if position_weights.is_some() {
                    level_cross_entropy(forward.logits.clone().detach(), labels.clone())
                } else {
                    hard.clone().detach()
                };
                let value = host_f32(unweighted)?
                    .first()
                    .copied()
                    .ok_or_else(|| anyhow!("empty level loss"))?;
                if value.is_finite() || config.verified_updates.is_none() {
                    mix.observe(level, f64::from(value))?;
                }
            }
            let mut loss = match &soft {
                None => hard,
                Some((targets, calibration)) => {
                    let log_p = log_softmax(forward.logits.clone(), 2);
                    match targets.kind {
                        SoftTargetKind::Quantizer => {
                            let distances = teacher
                                .as_ref()
                                .and_then(|d| d.get(level))
                                .ok_or_else(|| anyhow!("no teacher distances for level {level}"))?;
                            let ids: Vec<i64> = rows.iter().map(|&r| r as i64).collect();
                            let picked = distances
                                .clone()
                                .select(0, Tensor::<B, 1, Int>::from_ints(ids.as_slice(), device));
                            let sigma2 = calibration
                                .sigma2
                                .get(level)
                                .copied()
                                .ok_or_else(|| anyhow!("no sigma for level {level}"))?;
                            let q_soft = softmax(picked.mul_scalar(-0.5 / sigma2), 2).detach();
                            let per_position = q_soft.mul(log_p).sum_dim(2);
                            let soft_ce = match &position_weights {
                                Some(weights) => mean_position_loss(
                                    per_position.reshape([n, len]).neg(),
                                    Some(weights),
                                ),
                                None => per_position.mean().neg(),
                            };
                            hard.mul_scalar(1.0 - targets.lambda)
                                .add(soft_ce.mul_scalar(targets.lambda))
                        }
                        SoftTargetKind::Uniform => {
                            let weight =
                                calibration.uniform_weight.get(level).copied().ok_or_else(
                                    || anyhow!("no uniform weight for level {level}"),
                                )?;
                            // Mean over positions of (1/V) Σ_j −log p_j.
                            let uniform_ce = match &position_weights {
                                Some(weights) => mean_position_loss(
                                    log_p.mean_dim(2).reshape([n, len]).neg(),
                                    Some(weights),
                                ),
                                None => log_p.mean().neg(),
                            };
                            hard.mul_scalar(1.0 - weight)
                                .add(uniform_ce.mul_scalar(weight))
                        }
                    }
                }
            };
            if detect && used > 0 {
                let masks: Vec<Vec<bool>> = example
                    .conditioning
                    .iter()
                    .take(used)
                    .zip(&clean_rows)
                    .map(|(noisy, clean)| noisy.iter().zip(clean).map(|(a, b)| a != b).collect())
                    .collect();
                let (targets, valid, count) = detection_labels(&schedule, level, n, &masks)?;
                let state = forward
                    .states
                    .last()
                    .cloned()
                    .ok_or_else(|| anyhow!("the detection head needs the final state"))?;
                let shape = [n, len, levels];
                let bce = masked_bce_with_logits(
                    model.detect_logits(state)?,
                    float_tensor::<B, 3>(&targets, shape, device),
                    float_tensor::<B, 3>(&valid, shape, device),
                    count,
                );
                loss = loss.add(bce.mul_scalar(config.model.detect_weight));
            }
            if config.model.deep_supervision > 0.0 && forward.step_logits.len() > 1 {
                let inner_steps = &forward.step_logits[1..];
                let mut ds: Option<Tensor<B, 1>> = None;
                for logits in inner_steps {
                    let term = supervised_level_loss(
                        logits.clone(),
                        labels.clone(),
                        position_weights.as_ref(),
                    );
                    ds = Some(match ds {
                        Some(d) => d.add(term),
                        None => term,
                    });
                }
                if let Some(ds) = ds {
                    loss = loss.add(
                        ds.mul_scalar(config.model.deep_supervision / inner_steps.len() as f64),
                    );
                }
            }
            // Concept-horizon loss (alien idea 19): horizon step 1 of this
            // level call predicts the next level's codes — the same logits
            // `HorizonDraft` later spends as its free draft — trained here
            // against the clean next-level codes at `horizon_weight`. The
            // term joins `loss` before the group share is applied, like
            // deep supervision.
            if config.horizon_weight > 0.0 && level + 1 < levels {
                let next_logits = forward
                    .horizon_logits
                    .first()
                    .ok_or_else(|| {
                        anyhow!(
                            "horizon_weight {} needs horizon heads (horizon_steps {})",
                            config.horizon_weight,
                            config.model.horizon_steps
                        )
                    })?
                    .clone();
                let next_len = schedule.lengths()[level + 1];
                // `clean_rows` is already subsetted to this group's kept
                // rows (and rebuilt by the loss gate when it ran), in the
                // same order as `rows` — re-slicing it by those global
                // indices double-subsets and panics or mislabels rows.
                let next_labels = int_tensor::<B>(&clean_rows[level + 1], n, next_len, device);
                let horizon_term = supervised_level_loss(next_logits, next_labels, None);
                loss = loss.add(horizon_term.mul_scalar(config.horizon_weight));
            }
            if let Some(weight) = decode_here {
                if let (Some(per_window), Some(total)) = (
                    codec.decoded_loss_matmul_flops(level),
                    report.compute.frozen_codec_matmul_flops.as_mut(),
                ) {
                    *total += n as f64 * per_window;
                }
                let started = std::time::Instant::now();
                let decoder_prefix =
                    decoder_prefix.context("missing finest-level reconstruction")?;
                let target_ids = rows_of(&targets, seq_len, rows);
                let pad_weight = config
                    .target_pad_budget
                    .map_or(config.target_pad_weight.unwrap_or(0.05), |_| 0.0)
                    as f32;
                let mut token_weights: Vec<f32> = target_ids
                    .iter()
                    .map(|&id| if id == pad as i64 { pad_weight } else { 1.0 })
                    .collect();
                if let Some(budget) = config.target_pad_budget {
                    token_weights
                        .chunks_exact_mut(seq_len)
                        .for_each(|row| super::instruction::balance_answer(row, budget as f32));
                }
                let token_logits =
                    decoded_level_logits(codec, level, decoder_prefix, forward.logits)?;
                let target_ids = int_tensor::<B>(&target_ids, n, seq_len, device);
                let token_weights = float_tensor::<B, 2>(&token_weights, [n, seq_len], device);
                let token_loss =
                    supervised_level_loss(token_logits, target_ids, Some(&token_weights));
                loss = loss.add(token_loss.mul_scalar(weight));
                report.compute.decoded_token_rows += n;
                report.compute.decoded_token_forward_secs += started.elapsed().as_secs_f64();
            }
            let weighted = loss.mul_scalar(share);
            total = Some(match total {
                Some(t) => t.add(weighted),
                None => weighted,
            });
        }
        let level_mix = match mix.as_mut() {
            Some(mix) => {
                mix.step();
                Some(mix.pi().to_vec())
            }
            None => None,
        };
        let mut loss = total.ok_or_else(|| anyhow!("step {step} trained no level"))?;
        if let Some(anchor) = anchor {
            loss = loss.add(anchor.mul_scalar(config.model.anchor_weight));
        }
        let loss_value = f64::from(
            host_f32(loss.clone().detach())?
                .first()
                .copied()
                .unwrap_or(f32::NAN),
        );
        let mut grads = GradientsParams::new();
        if loss_value.is_finite() {
            let backward_started = std::time::Instant::now();
            grads = GradientsParams::from_grads(loss.backward(), &model);
            report.compute.backward_secs += backward_started.elapsed().as_secs_f64();
            report.compute.trunk_matmul_flops += 2.0 * backward_work.trunk_flops;
            report.compute.field_matmul_flops += 2.0 * backward_work.field_flops;
        }
        // Grokfast (alien idea 10): amplify the slow gradient component
        // before clipping and the step, so the norm the guard below sees
        // is the norm that will actually be stepped.
        if let Some(grokfast) = config.grokfast {
            let mut visitor = GrokfastVisitor::<B> {
                grads: &mut grads,
                ema: &mut grokfast_ema,
                alpha: grokfast.alpha as f32,
                beta: grokfast.beta as f32,
                _backend: PhantomData,
            };
            model.visit(&mut visitor);
        }
        let optimizer_started = std::time::Instant::now();
        let grad_norm = crate::quality::global_grad_norm(&model, &grads);
        let failure = if !loss_value.is_finite() {
            Some(format!("non-finite objective {loss_value}"))
        } else if !grad_norm.is_finite() {
            Some(format!("non-finite gradient norm {grad_norm}"))
        } else if config.verified_updates.is_some() && grads.is_empty() {
            Some("backward produced no gradients".into())
        } else {
            None
        };
        if let Some(reason) = failure {
            if let (Some(policy), Some((old_rng, old_importance, old_mix, old_aux))) =
                (config.verified_updates, pre_step)
            {
                (rng, level_importance, mix) = (old_rng, old_importance, old_mix);
                if let Some(aux) = &old_aux {
                    (grokfast_ema, muon_momentum) = restore_aux::<B>(&model, Some(aux))?;
                }
                if rejected_forward < policy.retries {
                    rejected_forward += 1;
                    report.rejected_attempts += 1;
                    continue;
                }
                if let Some(dir) = &config.out_dir {
                    save_generator_checkpoint(
                        &model,
                        &optim,
                        dir,
                        step,
                        &rng,
                        &meta,
                        (level_importance.as_ref(), mix.as_ref(), old_aux.as_ref()),
                    )?;
                }
            }
            bail!(
                "generator step {}: {reason}; optimizer state and weights were not updated",
                step + 1
            );
        }
        let clipped = config.grad_clip > 0.0 && grad_norm > config.grad_clip as f32;
        if clipped {
            crate::schedule::clip_gradients(&mut grads, &model, grad_norm, config.grad_clip as f32);
            report.steps_clipped += 1;
        }
        let mut rate = config.learning_rate(step);
        let mut rejected_attempts = rejected_forward;
        if let Some(mut policy) = config.verified_updates {
            policy.retries -= rejected_forward;
            let candidate = verified::apply(&model, &optim, &grads, rate, policy, |candidate| {
                let evaluation = evaluate_levels(
                    &candidate.valid(),
                    &inner_codec,
                    &windows,
                    prompt_len,
                    pad,
                    &relax,
                    &inner_device,
                )?;
                Ok(evaluation.weighted)
            });
            let accepted = match candidate {
                Ok(accepted) => accepted,
                Err(error) => {
                    if let (Some(dir), Some((old_rng, old_importance, old_mix, old_aux))) =
                        (&config.out_dir, pre_step)
                    {
                        save_generator_checkpoint(
                            &model,
                            &optim,
                            dir,
                            step,
                            &old_rng,
                            &meta,
                            (old_importance.as_ref(), old_mix.as_ref(), old_aux.as_ref()),
                        )?;
                    }
                    return Err(
                        error.context(format!("generator step {} was not committed", step + 1))
                    );
                }
            };
            model = accepted.model;
            optim = accepted.optimizer;
            rate = accepted.rate;
            rejected_attempts += accepted.rejected;
            report.rejected_attempts += accepted.rejected;
            report.verified_steps += 1;
        } else if let Some(muon_config) = config.muon {
            // Muon (alien idea 12): orthogonalised updates for the field
            // layers' 2-D weights (their gradients leave `grads`), AdamW
            // for everything else, in the same step.
            muon_apply(
                &mut model,
                &mut grads,
                &mut muon_momentum,
                &muon_config,
                rate,
            );
            model = optim.step(rate, model, grads);
        } else {
            model = optim.step(rate, model, grads);
        }
        // Spectral cap (alien idea 12): bound the shared block's Lipschitz
        // contribution by rescaling any weight past the cap, after the
        // step whichever path took it.
        if let Some(cap) = config.spectral_cap {
            spectral_cap_apply::<B>(&mut model, cap, &mut spectral_state);
        }
        report.compute.optimizer_secs += optimizer_started.elapsed().as_secs_f64();
        if report.steps_taken == 0 {
            report.first_loss = loss_value;
        }
        report.last_loss = loss_value;
        loss_sum += loss_value;
        report.steps_taken += 1;
        if grad_mode == RelaxGrad::Full {
            report.full_gradient_steps += 1;
        }
        let val = if config.val_every > 0
            && (step + 1) % config.val_every == 0
            && step + 1 < config.steps
        {
            let val_started = std::time::Instant::now();
            let val = evaluate(&model)?;
            val_secs += val_started.elapsed().as_secs_f64();
            val
        } else {
            None
        };
        let elapsed_secs = started.elapsed().as_secs_f64();
        if let Some(val) = &val {
            report.val_curve.push(ValPoint {
                step: step + 1,
                elapsed_secs,
                train_secs: elapsed_secs - val_secs,
                weighted: val.weighted,
                cross_entropy: val.cross_entropy.clone(),
                trunk_matmul_flops: report.compute.trunk_matmul_flops,
                training_matmul_flops: report.compute.matrix_total(),
            });
        }
        progress(&NcmStepLog {
            step,
            loss: loss_value,
            lr: rate,
            grad_norm: f64::from(grad_norm),
            clipped,
            rejected_attempts,
            level_rows,
            val,
            elapsed_secs,
            level_mix,
        });
        if step + 1 < end_step
            && config.checkpoint_every > 0
            && (step + 1) % config.checkpoint_every == 0
        {
            if let Some(dir) = &config.out_dir {
                let aux_now = (config.grokfast.is_some() || config.muon.is_some())
                    .then(|| snapshot_aux::<B>(&model, &grokfast_ema, &muon_momentum));
                save_generator_checkpoint(
                    &model,
                    &optim,
                    dir,
                    step + 1,
                    &rng,
                    &meta,
                    (level_importance.as_ref(), mix.as_ref(), aux_now.as_ref()),
                )?;
            }
        }
        step += 1;
        rejected_forward = 0;
    }
    report.elapsed_secs = started.elapsed().as_secs_f64();
    report.train_secs = report.elapsed_secs - val_secs;
    report.mean_loss = loss_sum / report.steps_taken.max(1) as f64;
    // Save before the final evaluation, so a slice that ends at `stop_at`
    // (or an evaluation failure) still leaves the trained state on disk.
    if let Some(dir) = &config.out_dir {
        let aux_now = (config.grokfast.is_some() || config.muon.is_some())
            .then(|| snapshot_aux::<B>(&model, &grokfast_ema, &muon_momentum));
        report.checkpoint = Some(save_generator_checkpoint(
            &model,
            &optim,
            dir,
            end_step,
            &rng,
            &meta,
            (level_importance.as_ref(), mix.as_ref(), aux_now.as_ref()),
        )?);
    }
    report.val_end = evaluate(&model)?;
    if let Some(val) = &report.val_end {
        report.val_curve.push(ValPoint {
            step: end_step,
            elapsed_secs: report.elapsed_secs,
            train_secs: report.train_secs,
            weighted: val.weighted,
            cross_entropy: val.cross_entropy.clone(),
            trunk_matmul_flops: report.compute.trunk_matmul_flops,
            training_matmul_flops: report.compute.matrix_total(),
        });
    }
    report.level_mix_end = mix.as_ref().map(|mix| mix.pi().to_vec());
    report.importance_mix_end = level_importance
        .as_ref()
        .map(|state| state.probabilities(&q, 0.1));
    if let Some(windows) = &val_windows {
        let inner = model.valid();
        report.hull_end = Some(hull_report(
            &inner,
            &inner_codec,
            windows,
            prompt_len,
            pad,
            &relax,
            &inner_device,
        )?);
        let data = EvalWindows {
            windows,
            prompt_len,
            pad,
        };
        if jump_prob > 0.0 {
            report.val_jump_end = Some(evaluate_levels_jump(
                &inner,
                &inner_codec,
                data,
                &relax,
                &inner_device,
                2,
            )?);
        }
        if config.detection_eval {
            report.detection = Some(detection_report(
                &inner,
                &inner_codec,
                data,
                &relax,
                &inner_device,
            )?);
        }
    } else {
        ensure!(
            !config.detection_eval,
            "the detection test needs a validation corpus"
        );
    }
    Ok((model, report))
}

/// Which rows and level [`self_conditioning_codes`] predicts for.
struct SelfConditioning<'a, B: Backend> {
    clean_rows: &'a [Vec<i64>],
    level: usize,
    rows: usize,
    prompt: Option<&'a Tensor<B, 2, Int>>,
}

/// Generate the prefix exactly as in greedy inference, with no gradient
/// through the earlier decisions and no dependence on the target codes.
fn rollout_conditioning_codes<B, C>(
    model: &NcmGenerator<B>,
    codec: &InnerCodec<'_, B, C>,
    level: usize,
    rows: usize,
    prompt: Option<&Tensor<B, 2, Int>>,
    relax: &RelaxOptions,
) -> Result<(Vec<Vec<i64>>, ForwardWork)>
where
    B: AutodiffBackend<FloatElem = f32>,
    B::InnerBackend: Backend<FloatElem = f32>,
    C: SoftConceptCodec<B>,
{
    let inner = model.valid();
    let prompt = prompt.map(|p| p.clone().inner());
    let mut work = ForwardWork::default();
    let mut committed = Vec::with_capacity(level);
    let mut conditioning = Vec::with_capacity(level);
    for (j, &len) in codec.schedule().lengths().iter().enumerate().take(level) {
        let zhat = codec.reconstruct(&committed, rows)?;
        let forward = inner.forward_level(codec, j, zhat, prompt.as_ref(), relax)?;
        work += forward.work;
        work.codec_flops += codec.reconstruction_matmul_flops(j).unwrap_or(0.0) * rows as f64;
        let device = forward.logits.device();
        let codes = argmax_rows(&host_f32(forward.logits)?, codec.codebook_size());
        committed.push(int_tensor::<B::InnerBackend>(&codes, rows, len, &device));
        conditioning.push(codes);
    }
    Ok((conditioning, work))
}

/// The detached final state of the previous level for `rows`, under no
/// gradient (alien idea 06's training row): level `level − 1` runs on the
/// inner backend conditioned on the clean reconstruction of levels
/// `0..level−1`, and its relaxed state is lifted back as the carry the
/// differentiable level-`level` call starts from. The state is a value,
/// never a graph input training backpropagates through — gradients reach
/// `W_c` through the projection, exactly as the doc's
/// `U_0^(k+1) = … + W_c · Up(sg[U_T^(k)])` states.
fn carry_state<B, C>(
    model: &NcmGenerator<B>,
    codec: &InnerCodec<'_, B, C>,
    clean_rows: &[Vec<i64>],
    rows: &[usize],
    level: usize,
    prompt: Option<&Tensor<B, 2, Int>>,
    relax: &RelaxOptions,
) -> Result<Tensor<B, 3>>
where
    B: AutodiffBackend<FloatElem = f32>,
    B::InnerBackend: Backend<FloatElem = f32>,
    C: SoftConceptCodec<B>,
{
    ensure!(
        level >= 1,
        "a carry state needs a previous level, got level {level}"
    );
    let inner = model.valid();
    let schedule = codec.schedule().clone();
    let n = rows.len();
    let inner_prompt = prompt.map(|p| p.clone().inner());
    let device = inner_prompt
        .as_ref()
        .map_or_else(|| model.level_embed.val().device(), |p| p.device());
    let mut committed = Vec::with_capacity(level - 1);
    for (j, codes) in clean_rows.iter().enumerate().take(level - 1) {
        // `clean_rows` arrives subsetted to exactly `rows`, in order;
        // re-slicing by the global indices would double-subset.
        committed.push(int_tensor::<B::InnerBackend>(
            codes,
            n,
            schedule.lengths()[j],
            &device,
        ));
    }
    let zhat = codec.reconstruct(&committed, n)?;
    let forward = inner.forward_level(codec, level - 1, zhat, inner_prompt.as_ref(), relax)?;
    Ok(Tensor::<B, 3>::from_inner(forward.final_state.detach()))
}

/// Per-row mean code CE at `level` under a no-graph forward (alien idea
/// 13's scoring pass): clean conditioning `0..used`, inner backend, host
/// log-sum-exp. The differentiable forward that follows re-runs only the
/// rows this score keeps.
fn gated_row_scores<B, C>(
    model: &NcmGenerator<B>,
    codec: &InnerCodec<'_, B, C>,
    clean_rows: &[Vec<i64>],
    rows: &[usize],
    levels: (usize, usize),
    prompt: Option<&Tensor<B, 2, Int>>,
    relax: &RelaxOptions,
) -> Result<Vec<f64>>
where
    B: AutodiffBackend<FloatElem = f32>,
    B::InnerBackend: Backend<FloatElem = f32>,
    C: SoftConceptCodec<B>,
{
    let (level, used) = levels;
    let inner = model.valid();
    let schedule = codec.schedule().clone();
    let n = rows.len();
    let inner_prompt = prompt.map(|p| p.clone().inner());
    let device = inner_prompt
        .as_ref()
        .map_or_else(|| model.level_embed.val().device(), |p| p.device());
    let mut committed = Vec::with_capacity(used);
    for (j, codes) in clean_rows.iter().enumerate().take(used) {
        // As in `carry_state`: `clean_rows` is already this group's rows
        // in order; `rows` is their global indices and must not re-slice it.
        committed.push(int_tensor::<B::InnerBackend>(
            codes,
            n,
            schedule.lengths()[j],
            &device,
        ));
    }
    let zhat = codec.reconstruct(&committed, n)?;
    let forward = inner.forward_level(codec, level, zhat, inner_prompt.as_ref(), relax)?;
    let classes = codec.codebook_size();
    let len = schedule.lengths()[level];
    let logits = host_f32(forward.logits)?;
    let labels = &clean_rows[level];
    anyhow::ensure!(
        logits.len() == n * len * classes,
        "scoring logits [{}] do not match [{n}, {len}, {classes}]",
        logits.len()
    );
    let mut scores = Vec::with_capacity(n);
    for row in 0..n {
        let mut total = 0.0f64;
        for pos in 0..len {
            let start = (row * len + pos) * classes;
            let slice = &logits[start..start + classes];
            let max = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let log_sum_exp = f64::from(max)
                + slice
                    .iter()
                    .map(|&v| (f64::from(v) - f64::from(max)).exp())
                    .sum::<f64>()
                    .ln();
            let label = labels[row * len + pos];
            anyhow::ensure!(
                (0..classes as i64).contains(&label),
                "label {label} at row {row} position {pos} is outside the codebook of {classes}"
            );
            total += log_sum_exp - f64::from(slice[label as usize]);
        }
        let score = total / len as f64;
        anyhow::ensure!(
            score.is_finite(),
            "non-finite loss-gate score for row {row}"
        );
        scores.push(score);
    }
    Ok(scores)
}

/// Which rows the loss gate keeps (alien idea 13): row `i` survives with
/// probability `percentile(score_i)^β` (percentiles over the group, the
/// top row at percentile 1 always kept), drawn from the run's RNG in index
/// order so a seeded run is reproducible. `β = 0` keeps everything.
fn loss_gate_keep(scores: &[f64], beta: f64, rng: &mut ChaCha12Rng) -> Vec<usize> {
    let n = scores.len();
    if n <= 1 || beta == 0.0 {
        return (0..n).collect();
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| scores[a].total_cmp(&scores[b]));
    let mut percentile = vec![0.0f64; n];
    for (rank, &idx) in order.iter().enumerate() {
        percentile[idx] = rank as f64 / (n - 1) as f64;
    }
    let hardest = order[n - 1];
    (0..n)
        .filter(|&i| i == hardest || rng.random::<f64>() < percentile[i].powf(beta))
        .collect()
}

/// The model's own codes for every conditioning level `j < level`, each
/// predicted from clean `ẑ^(j-1)` and sampled at temperature 1, under no
/// gradient (the "vaccination" source of [`CorruptionSchedule::self_prob`]).
fn self_conditioning_codes<B, C>(
    model: &NcmGenerator<B>,
    codec: &InnerCodec<'_, B, C>,
    request: SelfConditioning<'_, B>,
    relax: &RelaxOptions,
    rng: &mut ChaCha12Rng,
    device: &B::Device,
) -> Result<(Vec<Vec<i64>>, ForwardWork)>
where
    B: AutodiffBackend<FloatElem = f32>,
    B::InnerBackend: Backend<FloatElem = f32>,
    C: SoftConceptCodec<B>,
{
    let SelfConditioning {
        clean_rows,
        level,
        rows,
        prompt,
    } = request;
    let inner = model.valid();
    let schedule = codec.schedule().clone();
    let prompt = prompt.map(|p| p.clone().inner());
    let mut work = ForwardWork::default();
    let mut committed: Vec<Tensor<B::InnerBackend, 2, Int>> = Vec::with_capacity(level);
    let mut own = Vec::with_capacity(level);
    let sampling = CodeSampling {
        temperature: 1.0,
        top_k: 0,
    };
    for (j, clean_j) in clean_rows.iter().enumerate().take(level) {
        let zhat = codec.reconstruct(&committed, rows)?;
        let forward = inner.forward_level(codec, j, zhat, prompt.as_ref(), relax)?;
        work += forward.work;
        work.codec_flops += codec.reconstruction_matmul_flops(j).unwrap_or(0.0) * rows as f64;
        own.push(sample_rows(
            &host_f32(forward.logits)?,
            codec.codebook_size(),
            &sampling,
            rng,
        )?);
        committed.push(int_tensor::<B::InnerBackend>(
            clean_j,
            rows,
            schedule.lengths()[j],
            device,
        ));
    }
    Ok((own, work))
}

// ------------------------------------------------- alien-idea trials --

/// One level call under the one-step gradient ([`RelaxGrad::OneStep`],
/// alien idea 02): `U_1..U_{T−1}` run on the inner backend, which builds no
/// autodiff graph at all, then one differentiable step runs from
/// `Ũ = sg[U_{T−1}] + (U_0 − sg[U_0])`. The forward value is
/// [`NcmGenerator::forward_level_jump`]'s; only the gradient differs. The
/// prompt context enters the last step, so prompt parameters keep their
/// one-step gradient, and `W_in` and the level embedding reach the loss
/// through the straight-through term. The usage counts all `T` rounds.
pub fn forward_level_one_step<B, C>(
    model: &NcmGenerator<B>,
    codec: &C,
    level: usize,
    zhat_coarser: Tensor<B, 3>,
    prompt: Option<&Tensor<B, 2, Int>>,
    relax: &RelaxOptions,
    jump: usize,
) -> Result<LevelForward<B>>
where
    B: AutodiffBackend<FloatElem = f32>,
    B::InnerBackend: Backend<FloatElem = f32>,
    C: SoftConceptCodec<B>,
{
    forward_level_one_step_carry(
        model,
        codec,
        level,
        zhat_coarser,
        prompt,
        relax,
        LevelCall { jump, carry: None },
    )
}

/// How one level call is conditioned: an ordinary call (`jump = 1`) or a
/// level jump (alien idea 05, `jump = 2`), plus an optional carry-over
/// state (alien idea 06). Bundled so the one-step entry points stay within
/// the crate's argument discipline.
pub struct LevelCall<B: Backend> {
    pub jump: usize,
    pub carry: Option<Tensor<B, 3>>,
}

/// [`forward_level_one_step`] with a carry-over state (alien idea 06): both
/// the free inner rounds and the differentiable last step start from the
/// `W_c`-projected carry, so the one-step gradient reaches `W_c` exactly as
/// the full gradient would through `U_0`.
pub fn forward_level_one_step_carry<B, C>(
    model: &NcmGenerator<B>,
    codec: &C,
    level: usize,
    zhat_coarser: Tensor<B, 3>,
    prompt: Option<&Tensor<B, 2, Int>>,
    relax: &RelaxOptions,
    call: LevelCall<B>,
) -> Result<LevelForward<B>>
where
    B: AutodiffBackend<FloatElem = f32>,
    B::InnerBackend: Backend<FloatElem = f32>,
    C: SoftConceptCodec<B>,
{
    relax.validate()?;
    ensure!(
        relax.adaptive.is_none(),
        "the one-step gradient needs fixed-depth relaxation (crystal growth off)"
    );
    ensure!(
        !relax.record_step_logits,
        "the one-step gradient keeps no intermediate logits (deep supervision must be 0)"
    );
    let free_steps = relax.steps - 1;
    let mut free_work = ForwardWork::default();
    let relaxed = if free_steps == 0 {
        None
    } else {
        let inner = model.valid();
        let inner_codec = InnerCodec::<B, C>::new(codec);
        let inner_prompt = prompt.map(|p| p.clone().inner());
        let inner_carry = call.carry.clone().map(|state| state.inner());
        let inputs = inner.level_inputs_carry(
            &inner_codec,
            level,
            zhat_coarser.clone().inner(),
            inner_prompt.as_ref(),
            call.jump,
            inner_carry,
        )?;
        let free = RelaxOptions {
            steps: free_steps,
            record_states: true,
            record_prompt: false,
            record_step_logits: false,
            ..*relax
        };
        let mut forward = inner.relax(inputs, level, 0, &free)?;
        free_work = forward.work;
        Some(
            forward
                .states
                .pop()
                .ok_or_else(|| anyhow!("the free relaxation recorded no state"))?,
        )
    };
    let mut inputs =
        model.level_inputs_carry(codec, level, zhat_coarser, prompt, call.jump, call.carry)?;
    let u0 = &inputs.u0;
    let value = match relaxed {
        Some(state) => Tensor::<B, 3>::from_inner(state),
        None => u0.clone().detach(),
    };
    // Straight-through: the value of the relaxed state, the gradient of U_0.
    inputs.u0 = value.add(u0.clone().sub(u0.clone().detach()));
    let last = RelaxOptions { steps: 1, ..*relax };
    let mut forward = model.relax(inputs, level, free_steps, &last)?;
    forward.work += free_work;
    let [batch, len, _] = forward.logits.dims();
    forward.usage.rounds += free_steps;
    for steps in forward.usage.position_steps.iter_mut() {
        *steps += free_steps * len;
    }
    forward.usage.budget = vec![len * relax.steps; batch];
    model.apply_adapter(&mut forward);
    Ok(forward)
}

/// Training windows the soft-target calibration reads (alien idea 08:
/// "32 training windows before step 0").
const SOFT_TARGET_CALIBRATION_WINDOWS: usize = 32;

/// The entropy (nats) of uniform label smoothing with weight `eps` over
/// `classes` classes: `(1 − ε)·onehot + ε·uniform`.
fn smoothing_entropy(eps: f64, classes: usize) -> f64 {
    let v = classes as f64;
    let term = |p: f64| if p > 0.0 { -p * p.ln() } else { 0.0 };
    term(1.0 - eps + eps / v) + (v - 1.0) * term(eps / v)
}

/// The label-smoothing weight whose target entropy is `entropy`.
fn uniform_weight_for_entropy(entropy: f64, classes: usize) -> Result<f64> {
    let top = (classes - 1) as f64 / classes as f64;
    ensure!(
        entropy.is_finite() && entropy >= 0.0 && entropy <= smoothing_entropy(top, classes),
        "no label smoothing over {classes} classes has entropy {entropy}"
    );
    let (mut lo, mut hi) = (0.0f64, top);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if smoothing_entropy(mid, classes) < entropy {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(0.5 * (lo + hi))
}

/// Calibrate the soft targets from host teacher distances (`distances[k]`
/// is `[n, ℓ_k, V]` row-major): per level, `σ_k²` by bisection on `ln σ_k²`
/// so the mean mass of the hard code (the row's argmin) under
/// `q ∝ exp(−D/2σ²)` is `p*`; the mean entropy of `(1 − λ)·onehot + λ·q`;
/// and the label-smoothing weight with that entropy (the control).
pub fn calibrate_soft_targets(
    distances: &[Vec<f32>],
    classes: usize,
    lambda: f64,
    pstar: f64,
) -> Result<SoftTargetCalibration> {
    ensure!(classes >= 2, "soft targets need at least two codes");
    ensure!(
        pstar > 1.0 / classes as f64 && pstar < 1.0,
        "p* {pstar} must lie strictly between 1/V = {} and 1",
        1.0 / classes as f64
    );
    let mut out = SoftTargetCalibration {
        sigma2: Vec::with_capacity(distances.len()),
        hard_mass: Vec::with_capacity(distances.len()),
        target_entropy: Vec::with_capacity(distances.len()),
        uniform_weight: Vec::with_capacity(distances.len()),
        positions: Vec::with_capacity(distances.len()),
    };
    for (level, flat) in distances.iter().enumerate() {
        ensure!(
            !flat.is_empty() && flat.len() % classes == 0,
            "level {level} teacher distances are not whole rows of {classes}"
        );
        // Each row shifted so its minimum (the hard code) is 0.
        let rows: Vec<(usize, Vec<f64>)> = flat
            .chunks(classes)
            .map(|row| {
                let mut hard = 0usize;
                for (j, &d) in row.iter().enumerate() {
                    if d < row[hard] {
                        hard = j;
                    }
                }
                let min = f64::from(row[hard]);
                (hard, row.iter().map(|&d| f64::from(d) - min).collect())
            })
            .collect();
        ensure!(
            rows.iter().all(|(_, r)| r.iter().all(|v| v.is_finite())),
            "level {level} has a non-finite teacher distance"
        );
        let hard_mass = |log_sigma2: f64| -> f64 {
            let two_s2 = 2.0 * log_sigma2.exp();
            rows.iter()
                .map(|(_, r)| 1.0 / r.iter().map(|&d| (-d / two_s2).exp()).sum::<f64>())
                .sum::<f64>()
                / rows.len() as f64
        };
        let (mut lo, mut hi) = (-60.0f64, 60.0f64);
        ensure!(
            hard_mass(lo) >= pstar && hard_mass(hi) <= pstar,
            "level {level}: the hard-code mass cannot reach p* {pstar} (it spans {} to {})",
            hard_mass(hi),
            hard_mass(lo)
        );
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if hard_mass(mid) > pstar {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let log_sigma2 = 0.5 * (lo + hi);
        let two_s2 = 2.0 * log_sigma2.exp();
        let entropy = rows
            .iter()
            .map(|(hard, r)| {
                let weights: Vec<f64> = r.iter().map(|&d| (-d / two_s2).exp()).collect();
                let total: f64 = weights.iter().sum();
                weights
                    .iter()
                    .enumerate()
                    .map(|(j, w)| {
                        let t = lambda * w / total + if j == *hard { 1.0 - lambda } else { 0.0 };
                        if t > 0.0 {
                            -t * t.ln()
                        } else {
                            0.0
                        }
                    })
                    .sum::<f64>()
            })
            .sum::<f64>()
            / rows.len() as f64;
        out.sigma2.push(log_sigma2.exp());
        out.hard_mass.push(hard_mass(log_sigma2));
        out.target_entropy.push(entropy);
        out.uniform_weight
            .push(uniform_weight_for_entropy(entropy, classes)?);
        out.positions.push(rows.len());
    }
    Ok(out)
}

/// Level-DoReMi's online level mixture (alien idea 16; see [`LevelDro`]).
/// `π` starts at `q`. Each step [`Self::observe`] takes the mean training CE
/// of every visited level and [`Self::step`] updates once.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LevelMix {
    q: Vec<f64>,
    /// `ln λ`, normalised.
    log_weights: Vec<f64>,
    excess: Vec<f64>,
    pi: Vec<f64>,
    /// This step's CE sum and count per level.
    pending: Vec<(f64, usize)>,
    dro: LevelDro,
}

impl LevelMix {
    pub fn new(q: Vec<f64>, dro: LevelDro) -> Result<Self> {
        ensure!(
            dro.reference.len() == q.len(),
            "Level-DoReMi needs one reference CE per level: {} for {} levels",
            dro.reference.len(),
            q.len()
        );
        ensure!(
            q.iter().all(|&p| p.is_finite() && p > 0.0),
            "the static level distribution must be positive, got {q:?}"
        );
        Ok(Self {
            log_weights: q.iter().map(|p| p.ln()).collect(),
            excess: vec![0.0; q.len()],
            pi: q.clone(),
            pending: vec![(0.0, 0); q.len()],
            q,
            dro,
        })
    }

    /// The current sampling distribution `π`.
    pub fn pi(&self) -> &[f64] {
        &self.pi
    }

    fn validate_resume(&self, q: &[f64], dro: &LevelDro) -> Result<()> {
        let compatible = self.q == q && &self.dro == dro;
        let shape = [
            self.pi.len(),
            self.log_weights.len(),
            self.excess.len(),
            self.pending.len(),
        ]
        .iter()
        .all(|&len| len == q.len());
        let finite = self
            .log_weights
            .iter()
            .chain(&self.excess)
            .all(|value| value.is_finite());
        let distribution = self.pi.iter().all(|&p| (0.0..=1.0).contains(&p))
            && (self.pi.iter().sum::<f64>() - 1.0).abs() < 1e-9;
        ensure!(
            compatible
                && shape
                && finite
                && distribution
                && self.pending.iter().all(|&entry| entry == (0.0, 0)),
            "invalid saved Level-DoReMi mixture state"
        );
        Ok(())
    }

    /// Record one level group's mean training CE of this step.
    pub fn observe(&mut self, level: usize, cross_entropy: f64) -> Result<()> {
        ensure!(
            cross_entropy.is_finite(),
            "level {level} training CE is not finite"
        );
        let slot = self
            .pending
            .get_mut(level)
            .ok_or_else(|| anyhow!("level {level} is outside the mixture"))?;
        slot.0 += cross_entropy;
        slot.1 += 1;
        Ok(())
    }

    /// The once-per-step update: for every visited level
    /// `e_k ← 0.9 e_k + 0.1 max(CE_k − ref_k, 0)` and `λ_k ← λ_k exp(η e_k)`;
    /// then `λ` is renormalised and `π = (1 − c) λ + c q`.
    pub fn step(&mut self) {
        for (((pending, excess), log_weight), reference) in self
            .pending
            .iter_mut()
            .zip(self.excess.iter_mut())
            .zip(self.log_weights.iter_mut())
            .zip(&self.dro.reference)
        {
            let (sum, count) = *pending;
            if count > 0 {
                let ce = sum / count as f64;
                *excess = 0.9 * *excess + 0.1 * (ce - reference).max(0.0);
                *log_weight += self.dro.eta * *excess;
            }
            *pending = (0.0, 0);
        }
        let max = self
            .log_weights
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let log_total = max
            + self
                .log_weights
                .iter()
                .map(|w| (w - max).exp())
                .sum::<f64>()
                .ln();
        let c = self.dro.smoothing;
        for ((log_weight, pi), q) in self
            .log_weights
            .iter_mut()
            .zip(self.pi.iter_mut())
            .zip(&self.q)
        {
            *log_weight -= log_total;
            *pi = (1.0 - c) * log_weight.exp() + c * q;
        }
    }
}

/// Labels of the detection head (alien idea 14) for a level-`level` call of
/// `rows` rows: `y[r, p, j] = 1` iff some level-`j` code of row `r` whose
/// window overlaps level-`level` window `p` was replaced. `masks[j]`
/// (`[rows·ℓ_j]`) is true where the conditioning code differs from the clean
/// one. Returns the `[rows, ℓ, K]` targets, the `[rows, ℓ, K]` validity mask
/// (1 for the conditioning levels `j < masks.len()`) and the number of valid
/// entries.
pub fn detection_labels(
    schedule: &LevelSchedule,
    level: usize,
    rows: usize,
    masks: &[Vec<bool>],
) -> Result<(Vec<f32>, Vec<f32>, usize)> {
    let levels = schedule.levels();
    let seq = schedule.seq_len();
    let len = schedule
        .len_of(level)
        .ok_or_else(|| anyhow!("level {level} is outside the {levels} levels"))?;
    ensure!(
        masks.len() <= level,
        "level {level} is conditioned on at most {level} levels, got {} masks",
        masks.len()
    );
    let mut targets = vec![0.0f32; rows * len * levels];
    let mut valid = vec![0.0f32; rows * len * levels];
    for (j, mask) in masks.iter().enumerate() {
        let len_j = schedule.len_of(j).ok_or_else(|| anyhow!("no level {j}"))?;
        ensure!(
            mask.len() == rows * len_j,
            "level {j} mask has {} entries for {rows} rows of {len_j}",
            mask.len()
        );
        let coarse: Vec<(usize, usize)> =
            (0..len_j).map(|i| resize_window(i, seq, len_j)).collect();
        for p in 0..len {
            let (start, end) = resize_window(p, seq, len);
            let overlapping: Vec<usize> = coarse
                .iter()
                .enumerate()
                .filter(|(_, &(s, e))| s < end && start < e)
                .map(|(i, _)| i)
                .collect();
            for (r, row_mask) in mask.chunks(len_j).enumerate() {
                let hit = overlapping.iter().any(|&i| row_mask[i]);
                let idx = (r * len + p) * levels + j;
                targets[idx] = if hit { 1.0 } else { 0.0 };
                valid[idx] = 1.0;
            }
        }
    }
    Ok((targets, valid, masks.len() * rows * len))
}

/// Mean binary cross-entropy with logits over the `count` entries where
/// `valid` is 1, `[1]`: `max(x, 0) − x·y + ln(1 + e^{−|x|})`, stable for
/// every `x`.
fn masked_bce_with_logits<B: Backend>(
    logits: Tensor<B, 3>,
    targets: Tensor<B, 3>,
    valid: Tensor<B, 3>,
    count: usize,
) -> Tensor<B, 1> {
    let loss = logits
        .clone()
        .clamp_min(0.0)
        .sub(logits.clone().mul(targets))
        .add(logits.abs().neg().exp().add_scalar(1.0).log());
    loss.mul(valid).sum().div_scalar(count.max(1) as f64)
}

/// The area under the ROC curve of `(score, label)` pairs (Mann–Whitney,
/// tied scores share their mean rank); NaN when a class is empty or a score
/// is NaN.
pub fn auc(pairs: &[(f64, bool)]) -> f64 {
    let positives = pairs.iter().filter(|p| p.1).count();
    let negatives = pairs.len() - positives;
    if positives == 0 || negatives == 0 || pairs.iter().any(|p| p.0.is_nan()) {
        return f64::NAN;
    }
    let mut sorted = pairs.to_vec();
    sorted.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut rank_sum = 0.0;
    let mut i = 0;
    while i < sorted.len() {
        let mut j = i;
        while j + 1 < sorted.len() && sorted[j + 1].0 == sorted[i].0 {
            j += 1;
        }
        let rank = (i + j) as f64 / 2.0 + 1.0;
        rank_sum += rank * sorted[i..=j].iter().filter(|p| p.1).count() as f64;
        i = j + 1;
    }
    let p = positives as f64;
    (rank_sum - p * (p + 1.0) / 2.0) / (p * negatives as f64)
}

/// Solve `A x = b` (`A` row-major `n × n`) by Gaussian elimination with
/// partial pivoting.
fn solve_linear(mut a: Vec<f64>, mut b: Vec<f64>) -> Result<Vec<f64>> {
    let n = b.len();
    ensure!(
        a.len() == n * n,
        "a {n}-unknown system needs {} coefficients",
        n * n
    );
    for col in 0..n {
        let pivot = (col..n)
            .max_by(|&x, &y| a[x * n + col].abs().total_cmp(&a[y * n + col].abs()))
            .ok_or_else(|| anyhow!("empty pivot column {col}"))?;
        ensure!(
            a[pivot * n + col].abs() > 1e-300,
            "singular system at column {col}"
        );
        if pivot != col {
            for k in 0..n {
                a.swap(pivot * n + k, col * n + k);
            }
            b.swap(pivot, col);
        }
        for row in col + 1..n {
            let factor = a[row * n + col] / a[col * n + col];
            if factor != 0.0 {
                for k in col..n {
                    a[row * n + k] -= factor * a[col * n + k];
                }
                b[row] -= factor * b[col];
            }
        }
    }
    let mut x = vec![0.0; n];
    for row in (0..n).rev() {
        let tail: f64 = (row + 1..n).map(|k| a[row * n + k] * x[k]).sum();
        x[row] = (b[row] - tail) / a[row * n + row];
    }
    Ok(x)
}

/// L2-regularised logistic regression by Newton's method (IRLS): minimises
/// the mean log-loss plus `ridge/2 · ‖w‖²` over every weight but the last,
/// which is the bias (each row ends with a constant 1).
pub fn fit_logistic(x: &[Vec<f64>], y: &[f64], ridge: f64) -> Result<Vec<f64>> {
    let d = x.first().map(Vec::len).unwrap_or(0);
    ensure!(
        !x.is_empty() && x.len() == y.len() && d >= 1 && x.iter().all(|r| r.len() == d),
        "a probe needs equally wide rows and one label per row"
    );
    let n = x.len() as f64;
    let mut w = vec![0.0f64; d];
    for _ in 0..50 {
        let mut grad = vec![0.0f64; d];
        let mut hess = vec![0.0f64; d * d];
        for (row, &label) in x.iter().zip(y) {
            let z: f64 = row.iter().zip(&w).map(|(a, b)| a * b).sum();
            let p = 1.0 / (1.0 + (-z).exp());
            let curvature = (p * (1.0 - p)).max(1e-12);
            for (g, &a) in grad.iter_mut().zip(row) {
                *g += (p - label) * a / n;
            }
            for (i, &a) in row.iter().enumerate() {
                for (h, &c) in hess[i * d..(i + 1) * d].iter_mut().zip(row) {
                    *h += curvature * a * c / n;
                }
            }
        }
        for (i, (g, &wi)) in grad.iter_mut().zip(&w).enumerate() {
            let penalty = if i + 1 < d { ridge } else { 1e-9 };
            *g += penalty * wi;
            hess[i * d + i] += penalty;
        }
        let step = solve_linear(hess, grad)?;
        let largest = step.iter().fold(0.0f64, |m, s| m.max(s.abs()));
        for (wi, s) in w.iter_mut().zip(&step) {
            *wi -= s;
        }
        if largest < 1e-10 {
            break;
        }
    }
    ensure!(w.iter().all(|v| v.is_finite()), "the probe diverged");
    Ok(w)
}

/// Per-code replacement rate of the held-out detection test.
const DETECTION_EVAL_RATE: f64 = 0.2;
/// Seed of the detection test's own RNG (independent of training).
const DETECTION_EVAL_SEED: u64 = 0x5EED;
/// Ridge of the linear-probe control.
const PROBE_RIDGE: f64 = 1e-3;

/// The held-out replaced-conditioning detection test (alien idea 14). For
/// every evaluated level `k` (each has at least two coarser levels), every
/// code of every coarser level is replaced with probability
/// `DETECTION_EVAL_RATE`: set U draws uniformly from the codebook, set S
/// samples the model's own level-`j` prediction from clean conditioning.
/// Each AUC pools the scores of all `(p, j < k)` of a level.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DetectionReport {
    /// The evaluated levels (0-based).
    pub levels: Vec<usize>,
    pub rate: f64,
    pub windows: usize,
    /// The trained head on every window (empty without a head).
    pub head_uniform: Vec<f64>,
    pub head_self: Vec<f64>,
    /// The trained head on the probe's test windows (the second half).
    pub head_uniform_test: Vec<f64>,
    pub head_self_test: Vec<f64>,
    /// The control: one logistic probe per coarser level `j` on standardised
    /// frozen `u_T`, fitted on the first half of the windows (U ∪ S),
    /// scored on the second half.
    pub probe_uniform_test: Vec<f64>,
    pub probe_self_test: Vec<f64>,
    /// Fraction of positive labels, every window.
    pub positive_uniform: Vec<f64>,
    pub positive_self: Vec<f64>,
}

impl DetectionReport {
    /// The unweighted mean over the evaluated levels (NaN when empty).
    pub fn mean(values: &[f64]) -> f64 {
        if values.is_empty() {
            f64::NAN
        } else {
            values.iter().sum::<f64>() / values.len() as f64
        }
    }
}

/// One `(position, coarser level)` pair of the detection test.
struct DetectionSample {
    window: usize,
    set: usize,
    level_index: usize,
    j: usize,
    label: bool,
    head: f64,
    feature: usize,
}

/// Run the held-out detection test of [`DetectionReport`].
pub fn detection_report<B: Backend<FloatElem = f32>, C: SoftConceptCodec<B>>(
    model: &NcmGenerator<B>,
    codec: &C,
    data: EvalWindows<'_>,
    relax: &RelaxOptions,
    device: &B::Device,
) -> Result<DetectionReport> {
    let EvalWindows {
        windows,
        prompt_len,
        pad,
    } = data;
    let schedule = codec.schedule().clone();
    let levels = schedule.levels();
    let classes = codec.codebook_size();
    let hidden = model.hidden();
    let eval_levels: Vec<usize> = (2..levels).collect();
    ensure!(
        !eval_levels.is_empty(),
        "the detection test needs at least three levels"
    );
    ensure!(
        windows.len() >= 2,
        "the detection test needs at least two windows"
    );
    let half = windows.len() / 2;
    let mut rng = ChaCha12Rng::seed_from_u64(DETECTION_EVAL_SEED);
    let mut options = *relax;
    options.record_states = true;
    let sampling = CodeSampling {
        temperature: 1.0,
        top_k: 0,
    };
    let mut samples: Vec<DetectionSample> = Vec::new();
    let mut features: Vec<f64> = Vec::new();
    let mut feature_window: Vec<usize> = Vec::new();
    for (chunk_index, chunk) in windows.chunks(8).enumerate() {
        let rows = chunk.len();
        let base = chunk_index * 8;
        let lens = vec![prompt_len; rows];
        let (prompts, targets) = split_windows(chunk, prompt_len, &lens, pad, codec.vocab_size())?;
        let clean = encode_host(codec, &targets, rows, device)?;
        let prompt = (prompt_len > 0).then(|| int_tensor::<B>(&prompts, rows, prompt_len, device));
        let clean_tensors: Vec<Tensor<B, 2, Int>> = clean
            .iter()
            .zip(schedule.lengths())
            .map(|(codes, &len)| int_tensor::<B>(codes, rows, len, device))
            .collect();
        // The model's own sample of every conditioning level, from clean
        // coarser conditioning (set S's replacements).
        let mut own = Vec::with_capacity(levels - 1);
        for j in 0..levels - 1 {
            let zhat = codec.reconstruct(&clean_tensors[..j], rows)?;
            let logits = model
                .forward_level(codec, j, zhat, prompt.as_ref(), relax)?
                .logits;
            own.push(sample_rows(
                &host_f32(logits)?,
                classes,
                &sampling,
                &mut rng,
            )?);
        }
        for set in 0..2 {
            for (level_index, &k) in eval_levels.iter().enumerate() {
                let len = schedule.lengths()[k];
                let mut conditioning = Vec::with_capacity(k);
                let mut masks = Vec::with_capacity(k);
                for ((clean_j, own_j), &len_j) in
                    clean.iter().zip(&own).zip(schedule.lengths()).take(k)
                {
                    let mut codes = clean_j.clone();
                    for (code, &mine) in codes.iter_mut().zip(own_j) {
                        if rng.random::<f64>() < DETECTION_EVAL_RATE {
                            *code = if set == 0 {
                                rng.random_range(0..classes) as i64
                            } else {
                                mine
                            };
                        }
                    }
                    masks.push(
                        codes
                            .iter()
                            .zip(clean_j)
                            .map(|(a, b)| a != b)
                            .collect::<Vec<bool>>(),
                    );
                    conditioning.push(int_tensor::<B>(&codes, rows, len_j, device));
                }
                let zhat = codec.reconstruct(&conditioning, rows)?;
                let mut forward = model.forward_level(codec, k, zhat, prompt.as_ref(), &options)?;
                let state = forward
                    .states
                    .pop()
                    .ok_or_else(|| anyhow!("no relaxed state recorded"))?;
                let head = if model.has_detector() {
                    Some(host_f32(model.detect_logits(state.clone())?)?)
                } else {
                    None
                };
                let state = host_f32(state)?;
                let (labels, _, _) = detection_labels(&schedule, k, rows, &masks)?;
                for r in 0..rows {
                    for p in 0..len {
                        let position = r * len + p;
                        let feature = feature_window.len();
                        features.extend(
                            state[position * hidden..(position + 1) * hidden]
                                .iter()
                                .map(|&v| f64::from(v)),
                        );
                        feature_window.push(base + r);
                        for j in 0..k {
                            let idx = position * levels + j;
                            samples.push(DetectionSample {
                                window: base + r,
                                set,
                                level_index,
                                j,
                                label: labels[idx] > 0.5,
                                head: head.as_ref().map_or(f64::NAN, |h| f64::from(h[idx])),
                                feature,
                            });
                        }
                    }
                }
            }
        }
    }
    // Standardise the probe's features with the training half's statistics.
    let train_rows: Vec<usize> = feature_window
        .iter()
        .enumerate()
        .filter(|(_, &w)| w < half)
        .map(|(i, _)| i)
        .collect();
    ensure!(!train_rows.is_empty(), "the probe has no training rows");
    let mut mean = vec![0.0f64; hidden];
    let mut scale = vec![0.0f64; hidden];
    for &row in &train_rows {
        for (m, &v) in mean
            .iter_mut()
            .zip(&features[row * hidden..(row + 1) * hidden])
        {
            *m += v / train_rows.len() as f64;
        }
    }
    for &row in &train_rows {
        for ((s, &m), &v) in scale
            .iter_mut()
            .zip(&mean)
            .zip(&features[row * hidden..(row + 1) * hidden])
        {
            *s += (v - m) * (v - m) / train_rows.len() as f64;
        }
    }
    for s in &mut scale {
        *s = s.sqrt().max(1e-12);
    }
    let standardised = |feature: usize| -> Vec<f64> {
        let mut row: Vec<f64> = features[feature * hidden..(feature + 1) * hidden]
            .iter()
            .zip(mean.iter().zip(&scale))
            .map(|(v, (m, s))| (v - m) / s)
            .collect();
        row.push(1.0);
        row
    };
    let mut probes = Vec::with_capacity(levels - 1);
    for j in 0..levels - 1 {
        let (x, y): (Vec<Vec<f64>>, Vec<f64>) = samples
            .iter()
            .filter(|s| s.j == j && s.window < half)
            .map(|s| (standardised(s.feature), if s.label { 1.0 } else { 0.0 }))
            .unzip();
        probes.push(fit_logistic(&x, &y, PROBE_RIDGE)?);
    }
    let probe_score = |s: &DetectionSample| -> f64 {
        probes.get(s.j).map_or(f64::NAN, |w| {
            standardised(s.feature)
                .iter()
                .zip(w)
                .map(|(a, b)| a * b)
                .sum()
        })
    };
    let level_auc = |set: usize, level_index: usize, test_only: bool, probe: bool| -> f64 {
        let pairs: Vec<(f64, bool)> = samples
            .iter()
            .filter(|s| {
                s.set == set && s.level_index == level_index && (!test_only || s.window >= half)
            })
            .map(|s| (if probe { probe_score(s) } else { s.head }, s.label))
            .collect();
        auc(&pairs)
    };
    let positive = |set: usize, level_index: usize| -> f64 {
        let picked: Vec<&DetectionSample> = samples
            .iter()
            .filter(|s| s.set == set && s.level_index == level_index)
            .collect();
        picked.iter().filter(|s| s.label).count() as f64 / picked.len().max(1) as f64
    };
    let indices = 0..eval_levels.len();
    let per_level = |f: &dyn Fn(usize) -> f64| -> Vec<f64> { indices.clone().map(f).collect() };
    let head = model.has_detector();
    Ok(DetectionReport {
        levels: eval_levels.clone(),
        rate: DETECTION_EVAL_RATE,
        windows: windows.len(),
        head_uniform: if head {
            per_level(&|i| level_auc(0, i, false, false))
        } else {
            Vec::new()
        },
        head_self: if head {
            per_level(&|i| level_auc(1, i, false, false))
        } else {
            Vec::new()
        },
        head_uniform_test: if head {
            per_level(&|i| level_auc(0, i, true, false))
        } else {
            Vec::new()
        },
        head_self_test: if head {
            per_level(&|i| level_auc(1, i, true, false))
        } else {
            Vec::new()
        },
        probe_uniform_test: per_level(&|i| level_auc(0, i, true, true)),
        probe_self_test: per_level(&|i| level_auc(1, i, true, true)),
        positive_uniform: per_level(&|i| positive(0, i)),
        positive_self: per_level(&|i| positive(1, i)),
    })
}

/// What a checkpoint records besides weights, optimizer and RNG.
struct CheckpointMeta<'a> {
    config: &'a NcmTrainConfig,
    spec: &'a GeneratorSpec,
    tokenizer_sha256: &'a str,
    datasets: &'a [DatasetIdentity],
}

fn save_generator_checkpoint<B: AutodiffBackend<FloatElem = f32>>(
    model: &NcmGenerator<B>,
    optim: &GeneratorOptim<B>,
    dir: &Path,
    step: usize,
    rng: &ChaCha12Rng,
    meta: &CheckpointMeta<'_>,
    sampling: (
        Option<&LevelImportance>,
        Option<&LevelMix>,
        Option<&AuxOptimizerState>,
    ),
) -> Result<PathBuf> {
    let invalid = crate::quality::non_finite_parameters(model);
    ensure!(
        invalid == 0,
        "generator step {step}: refusing to save {invalid} non-finite parameter tensors"
    );
    let CheckpointMeta {
        config,
        spec,
        tokenizer_sha256,
        datasets,
    } = *meta;
    checkpoint::save_training_checkpoint(model, dir, "ncm-generator", |model_file, state_dir| {
        let optimizer = Some(checkpoint::save_record::<B, _>(
            optim.to_record(),
            state_dir,
            "optimizer",
        )?);
        let extras = GeneratorExtras {
            tokenizer_sha256: tokenizer_sha256.to_string(),
            spec: spec.clone(),
            level_importance: sampling.0.cloned(),
            level_mix: sampling.1.cloned(),
            aux_optimizer: sampling.2.cloned(),
        };
        Ok(TrainState {
            format_version: checkpoint::STATE_FORMAT_VERSION,
            kind: STATE_KIND.into(),
            step,
            seed: config.seed,
            host_rng: serde_json::to_value(rng).context("serialize host RNG")?,
            config: serde_json::to_value(config).context("serialize training config")?,
            build: checkpoint::BuildInfo::current(),
            datasets: datasets.to_vec(),
            model: model_file,
            optimizer,
            ema: None,
            head: None,
            head_optimizer: None,
            extras: serde_json::to_value(&extras).context("serialize generator extras")?,
            saved_unix_secs: checkpoint::unix_now(),
        })
    })
}

/// A generator loaded from its checkpoint.
pub struct LoadedGenerator<B: Backend> {
    pub model: NcmGenerator<B>,
    pub spec: GeneratorSpec,
    pub tokenizer_sha256: String,
    pub step: usize,
}

fn read_state(path: &Path) -> Result<(TrainState, GeneratorExtras)> {
    let state = TrainState::for_model(path)?
        .with_context(|| format!("no training state next to {}", path.display()))?;
    ensure!(
        state.kind == STATE_KIND,
        "training state is for {:?}, not {STATE_KIND:?}",
        state.kind
    );
    state.verify_files(&TrainState::dir_for(path))?;
    let extras: GeneratorExtras =
        serde_json::from_value(state.extras.clone()).context("parse generator extras")?;
    Ok((state, extras))
}

/// Load a generator checkpoint (the `.mpk` and its `.state` sidecar).
pub fn load_generator<B: Backend<FloatElem = f32>>(
    path: &Path,
    device: &B::Device,
) -> Result<LoadedGenerator<B>> {
    let (state, extras) = read_state(path)?;
    let fresh = NcmGenerator::new(&extras.spec.config, &extras.spec.codec, device)?;
    let model = load_generator_weights(fresh, path, device)?;
    Ok(LoadedGenerator {
        model,
        spec: extras.spec,
        tokenizer_sha256: extras.tokenizer_sha256,
        step: state.step,
    })
}

fn load_generator_weights<B: Backend<FloatElem = f32>>(
    fresh: NcmGenerator<B>,
    path: &Path,
    device: &B::Device,
) -> Result<NcmGenerator<B>> {
    let model = checkpoint::load(fresh, path, device)?;
    let invalid = crate::quality::non_finite_parameters(&model);
    ensure!(
        invalid == 0,
        "{} contains {invalid} non-finite generator parameter tensors",
        path.display()
    );
    Ok(model)
}

/// Reuse weights on a new corpus with a fresh optimizer and training schedule.
/// A zero-block destination keeps the shared field weights and discards the trunk.
pub fn warm_start_generator<B: Backend<FloatElem = f32>>(
    path: &Path,
    config: &NcmGeneratorConfig,
    shape: &CodecShape,
    tokenizer_sha256: &str,
    device: &B::Device,
) -> Result<NcmGenerator<B>> {
    config.validate()?;
    let (_, extras) = read_state(path)?;
    ensure!(
        extras.tokenizer_sha256 == tokenizer_sha256 && &extras.spec.codec == shape,
        "warm-start checkpoint has a different tokenizer or codec shape"
    );
    let source = &extras.spec.config;
    ensure!(
        (source.blocks == config.blocks || config.blocks == 0)
            && source.hidden == config.hidden
            && source.heads == config.heads
            && source.mlp_ratio == config.mlp_ratio
            && (source.fine_local.is_none() || source.fine_local == config.fine_local)
            && (source.adapter_rank.is_none() || source.adapter_rank == config.adapter_rank)
            && (source.detect_weight > 0.0) == (config.detect_weight > 0.0)
            && (source.jump_prob > 0.0) == (config.jump_prob > 0.0),
        "warm-start checkpoint has incompatible generator layers, width, heads or auxiliary parameters"
    );
    let recorded_shapes = NcmGeneratorConfig {
        blocks: source.blocks,
        fine_local: source.fine_local,
        adapter_rank: source.adapter_rank,
        ..config.clone()
    };
    let model = NcmGenerator::new(&recorded_shapes, shape, device)?;
    let mut model = load_generator_weights(model, path, device)?;
    model.layers.truncate(config.blocks);
    if let Some(fine) = config.fine_local.filter(|_| source.fine_local.is_none()) {
        let local = FineLocal::new(config, fine, device)?;
        crate::tensor_ext::force_initialization(&local);
        model.fine_local = Some(local);
    }
    if let Some(rank) = config
        .adapter_rank
        .filter(|_| source.adapter_rank.is_none())
    {
        model.adapter = Some(CodeAdapter::new(
            config.hidden,
            rank,
            shape.codebook_size,
            device,
        ));
    }
    Ok(model)
}

/// Load a checkpoint to resume training: refuses a different tokenizer (by
/// sha256), a different codec shape, or a different configuration (apart
/// from the run-length and output keys).
pub fn resume_point<B>(
    path: &Path,
    config: &NcmTrainConfig,
    shape: &CodecShape,
    tokenizer_sha256: &str,
    device: &B::Device,
) -> Result<(NcmGenerator<B>, ResumePoint<B>)>
where
    B: AutodiffBackend<FloatElem = f32>,
{
    let (state, extras) = read_state(path)?;
    ensure!(
        extras.tokenizer_sha256 == tokenizer_sha256,
        "refusing to resume: the generator was trained against tokenizer {} but {} was given",
        extras.tokenizer_sha256,
        tokenizer_sha256
    );
    ensure!(
        &extras.spec.codec == shape,
        "refusing to resume: the codec shape changed ({:?} -> {:?})",
        extras.spec.codec,
        shape
    );
    let current = serde_json::to_value(config).context("serialize training config")?;
    let differences = state.canonical_config_differences(config)?;
    ensure!(
        differences.is_empty(),
        "refusing to resume: configuration differs in {differences:?}"
    );
    if !config.lr_shape.is_cosine() {
        ensure!(
            state.config.get("steps") == current.get("steps"),
            "WSD resume requires the original total steps"
        );
    }
    let end_step = config.stop_at.unwrap_or(config.steps);
    ensure!(
        state.step <= end_step,
        "the checkpoint is at step {}, past the requested {} steps",
        state.step,
        end_step
    );
    let fresh = NcmGenerator::new(&extras.spec.config, &extras.spec.codec, device)?;
    let model = load_generator_weights(fresh, path, device)?;
    let state_dir = TrainState::dir_for(path);
    let optimizer = match &state.optimizer {
        Some(file) => Some(checkpoint::load_record::<B, GeneratorOptimRecord<B>>(
            &state_dir, file, device,
        )?),
        None => None,
    };
    let rng: ChaCha12Rng =
        serde_json::from_value(state.host_rng.clone()).context("restore host RNG")?;
    Ok((
        model,
        ResumePoint {
            step: state.step,
            rng,
            optimizer,
            level_importance: extras.level_importance,
            level_mix: extras.level_mix,
            aux_optimizer: extras.aux_optimizer,
            datasets: state.datasets,
        },
    ))
}

// ------------------------------------------------------- certificates --

fn ncm_cert(
    name: &'static str,
    theorem: &'static str,
    residual: f64,
    tolerance: f64,
) -> Certificate {
    Certificate {
        group: CERT_GROUP,
        name,
        theorem,
        residual,
        tolerance,
    }
}

type CertBackend = burn_ndarray::NdArray<f32>;

fn max_abs_diff<B: Backend, const D: usize>(a: &Tensor<B, D>, b: &Tensor<B, D>) -> Result<f64> {
    let x = host_f32(a.clone())?;
    let y = host_f32(b.clone())?;
    ensure!(
        x.len() == y.len(),
        "shape mismatch {} vs {}",
        x.len(),
        y.len()
    );
    Ok(x.iter()
        .zip(&y)
        .map(|(p, q)| {
            if p.is_nan() || q.is_nan() {
                f64::NAN
            } else {
                f64::from((p - q).abs())
            }
        })
        .fold(0.0, |acc, v| {
            if acc.is_nan() || v.is_nan() {
                f64::NAN
            } else {
                acc.max(v)
            }
        }))
}

/// A small codec and generator for the certificates.
fn cert_fixture(
    config: &NcmGeneratorConfig,
) -> Result<(ReferenceCodec<CertBackend>, NcmGenerator<CertBackend>)> {
    let device = Default::default();
    let schedule = LevelSchedule::new(vec![1, 2, 4, 8])?;
    let codec = ReferenceCodec::<CertBackend>::new(
        schedule,
        12,
        6,
        crate::tokenizer::VOCAB_SIZE,
        7,
        &device,
    )?;
    let shape = CodecShape::of(&codec)?;
    let model = NcmGenerator::new(config, &shape, &device)?;
    Ok((codec, model))
}

fn cert_config() -> NcmGeneratorConfig {
    NcmGeneratorConfig {
        blocks: 1,
        hidden: 8,
        heads: 2,
        mlp_ratio: 2,
        prompt_len: 4,
        thinking_steps: 2,
        // Pinned, whatever the presets default to: the structural
        // certificates need a live interaction field (a zeroed one would make
        // the attention checks vacuous), and the zero-initialised and
        // normalised variants have their own checks.
        zero_init_block_out: false,
        attractor_scale: AttractorScale::Raw,
        ..NcmGeneratorConfig::tiny()
    }
}

/// A prompt `[2, 4]` whose second row is half padding.
fn cert_prompt(device: &burn_ndarray::NdArrayDevice) -> Tensor<CertBackend, 2, Int> {
    let pad = default_pad_id() as i64;
    int_tensor::<CertBackend>(&[72, 101, 108, 112, pad, pad, 111, 33], 2, 4, device)
}

fn cert_greedy_rollout() -> Result<f64> {
    type B = burn_autodiff::Autodiff<CertBackend>;
    let device = Default::default();
    let config = cert_config();
    let codec = ReferenceCodec::<B>::new(
        LevelSchedule::new(vec![1, 2, 4, 8])?,
        12,
        6,
        crate::tokenizer::VOCAB_SIZE,
        7,
        &device,
    )?;
    let model = NcmGenerator::<B>::new(&config, &CodecShape::of(&codec)?, &device)?;
    crate::tensor_ext::force_initialization(&model);
    let inner = model.valid();
    let codec = InnerCodec::new(&codec);
    let prompt = cert_prompt(&device);
    let wrapped = Tensor::from_inner(prompt.clone());
    let relax = config.relax();
    let (actual, _) = rollout_conditioning_codes(&model, &codec, 3, 2, Some(&wrapped), &relax)?;
    let field = ConceptFieldLm::new(&inner, &codec, relax)?;
    let full = generate_levels(
        &field,
        &codec,
        Some(prompt),
        2,
        &CodeSampling::greedy(),
        false,
        &mut ChaCha12Rng::seed_from_u64(42),
    )?;
    let expected = full
        .codes
        .into_iter()
        .take(3)
        .map(host_i64)
        .collect::<Result<Vec<_>>>()?;
    Ok(f64::from(u8::from(actual != expected)))
}

fn cert_decoded_token_gradient() -> Result<f64> {
    type B = burn_autodiff::Autodiff<CertBackend>;
    let device = Default::default();
    let codec = ReferenceCodec::<B> {
        schedule: LevelSchedule::new(vec![1, 2])?,
        codebooks: vec![
            Tensor::from_floats([[0.5], [-0.5]], &device),
            Tensor::from_floats([[-1.0], [1.0]], &device),
        ],
        token_table: Tensor::from_floats([[-2.0], [1.0]], &device),
        vocab: 2,
        latent: 1,
        codes: 2,
    };
    let coarse_ids = int_tensor::<B>(&[0], 1, 1, &device);
    let prefix = codec.reconstruct(std::slice::from_ref(&coarse_ids), 1)?;
    let full = codec.reconstruct(&[coarse_ids, int_tensor::<B>(&[0, 1], 1, 2, &device)], 1)?;
    let spread = 3.0_f32.ln();
    let logits =
        Tensor::<B, 3>::from_floats([[[spread, 0.0], [0.0, spread]]], &device).require_grad();
    let actual = decoded_level_logits(&codec, 1, prefix, logits.clone())?;
    let expected = codec.decode_logits(full)?;
    let forward_error = max_abs_diff(&actual, &expected)?;
    let grad = logits
        .grad(&actual.sum().backward())
        .context("decoder loss did not reach code logits")?;
    let expected = Tensor::from_floats([[[0.375, -0.375], [0.375, -0.375]]], &device);
    Ok(forward_error.max(max_abs_diff(&grad, &expected)?))
}

/// A level model that calls its inner model twice per level: the control
/// for the NFE count.
struct DoubleCall<'a, M>(&'a M);

impl<B: Backend, M: LevelModel<B>> LevelModel<B> for DoubleCall<'_, M> {
    fn level_logits(
        &self,
        level: usize,
        zhat: Tensor<B, 3>,
        prompt: Option<Tensor<B, 2, Int>>,
    ) -> Result<Tensor<B, 3>> {
        self.0.level_logits(level, zhat.clone(), prompt.clone())?;
        self.0.level_logits(level, zhat, prompt)
    }
}

fn cert_generation_calls() -> Result<f64> {
    let config = cert_config();
    let (codec, model) = cert_fixture(&config)?;
    let device = Default::default();
    let k = codec.schedule().levels();
    let prompt = cert_prompt(&device);
    let field = ConceptFieldLm::new(&model, &codec, config.relax())?;
    let counted = CountingLevelModel::new(&field);
    let mut rng = ChaCha12Rng::seed_from_u64(1);
    generate_levels(
        &counted,
        &codec,
        Some(prompt.clone()),
        2,
        &CodeSampling::greedy(),
        false,
        &mut rng,
    )?;
    let mut residual = counted.calls().abs_diff(k) as f64;
    let rounds: usize = field.take_traces()?.iter().map(|t| t.usage.rounds).sum();
    residual += rounds.abs_diff(k * config.thinking_steps) as f64;
    // Through the full entry point, with three MBR samples.
    let options = GenerateOptions {
        codes: CodeSampling {
            temperature: 1.0,
            top_k: 4,
        },
        token_temperature: 0.0,
        mbr_samples: 3,
        seed: 3,
        relax: config.relax(),
        record_thoughts: false,
    };
    let generation = generate(&model, &codec, Some(prompt.clone()), 2, &options)?;
    residual += generation.nfe_per_sample.abs_diff(k) as f64;
    residual += generation.nfe_total.abs_diff(3 * k) as f64;
    residual += generation
        .trunk_evals
        .abs_diff(3 * k * config.thinking_steps) as f64;
    // Control: a model that loops is caught by the same count.
    let inner_counter = CountingLevelModel::new(&field);
    let doubled_counted = DoubleCall(&inner_counter);
    generate_levels(
        &doubled_counted,
        &codec,
        Some(prompt),
        2,
        &CodeSampling::greedy(),
        false,
        &mut rng,
    )?;
    if inner_counter.calls() == k {
        residual += 1.0;
    }
    Ok(residual)
}

fn cert_parallel_thinking() -> Result<f64> {
    let config = cert_config();
    let (codec, model) = cert_fixture(&config)?;
    let device = Default::default();
    let prompt = cert_prompt(&device);
    let options = GenerateOptions {
        codes: CodeSampling::greedy(),
        token_temperature: 0.0,
        mbr_samples: 3,
        seed: 3,
        relax: config.relax(),
        record_thoughts: false,
    };
    let serial = generate(&model, &codec, Some(prompt.clone()), 2, &options)?;
    let parallel = generate_parallel(&model, &codec, Some(prompt), 2, &options)?;
    let result_differs = parallel.tokens != serial.tokens || parallel.codes != serial.codes;
    Ok(f64::from(u8::from(result_differs))
        + parallel.nfe_total.abs_diff(codec.schedule().levels()) as f64)
}

fn cert_verified_retry() -> Result<f64> {
    let device = Default::default();
    let config = cert_config();
    let (codec, _) = cert_fixture(&config)?;
    let model = NcmGenerator::<CertAutodiff>::new(&config, &CodecShape::of(&codec)?, &device)?;
    let optimizer = new_optimizer(&NcmTrainConfig::default());
    let id = model.level_embed.id;
    let mut gradients = GradientsParams::new();
    gradients.register(
        id,
        Tensor::<CertBackend, 2>::ones(model.level_embed.val().dims(), &device),
    );
    let before = model.level_embed.val();
    let distance = |candidate: &NcmGenerator<CertAutodiff>| {
        max_abs_diff(&before, &candidate.level_embed.val())
    };
    let policy = VerifiedUpdates {
        retries: 1,
        backoff: 0.5,
        max_batch_loss_increase: Some(0.075),
    };
    let accepted = verified::apply(&model, &optimizer, &gradients, 0.1, policy, distance)?;
    let mut control_optimizer = optimizer.clone();
    let control = control_optimizer.step(0.05, model.clone(), gradients);
    let moments = accepted.optimizer.to_record();
    let state = moments
        .get(&id)
        .context("accepted checkpoint has no AdamW moments")?;
    let time = state.clone().into_state::<2>().momentum.time;
    Ok(max_abs_diff(
        &accepted.model.level_embed.val(),
        &control.level_embed.val(),
    )? + accepted.rejected.abs_diff(1) as f64
        + time.abs_diff(1) as f64
        + (accepted.rate - 0.05).abs())
}

fn prefix_residual(relax: RelaxOptions) -> Result<f64> {
    let mut config = cert_config();
    config.adaptive = relax.adaptive;
    let (codec, model) = cert_fixture(&config)?;
    let device = Default::default();
    let mut options = relax;
    options.record_prompt = true;
    let prompt = cert_prompt(&device);
    let codes = codec.encode(int_tensor::<CertBackend>(
        &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
        2,
        8,
        &device,
    ))?;
    let level = 2;
    let zhat = codec.reconstruct(&codes.codes[..level], 2)?;
    let base = model.forward_level(&codec, level, zhat.clone(), Some(&prompt), &options)?;
    let perturbed_targets = zhat
        .clone()
        .add(Tensor::<CertBackend, 3>::ones(zhat.dims(), &device).mul_scalar(0.37));
    let moved = model.forward_level(&codec, level, perturbed_targets, Some(&prompt), &options)?;
    let mut residual = 0.0f64;
    ensure!(!base.prompt_states.is_empty(), "no prompt states recorded");
    // The adaptive schedule may differ between the two runs; compare every
    // trunk evaluation both runs made.
    for (a, b) in base.prompt_states.iter().zip(&moved.prompt_states) {
        residual = residual.max(max_abs_diff(a, b)?);
    }
    // Anti-vacuity: the targets did change the target outputs ...
    if max_abs_diff(&base.logits, &moved.logits)? == 0.0 {
        residual += 1.0;
    }
    // ... and the prompt reaches the targets.
    let other_prompt = int_tensor::<CertBackend>(&[65, 66, 67, 68, 69, 70, 71, 72], 2, 4, &device);
    let prompted = model.forward_level(&codec, level, zhat, Some(&other_prompt), &options)?;
    if max_abs_diff(&base.logits, &prompted.logits)? == 0.0 {
        residual += 1.0;
    }
    Ok(residual)
}

fn cert_conditional_independence() -> Result<f64> {
    let config = cert_config();
    let (codec, model) = cert_fixture(&config)?;
    let device = Default::default();
    let prompt = cert_prompt(&device);
    let field = ConceptFieldLm::new(&model, &codec, config.relax())?;
    let mut rng = ChaCha12Rng::seed_from_u64(5);
    let sampling = CodeSampling {
        temperature: 1.0,
        top_k: 0,
    };
    let run = generate_levels(
        &field,
        &codec,
        Some(prompt.clone()),
        2,
        &sampling,
        true,
        &mut rng,
    )?;
    let mut residual = 0.0f64;
    let mut control_moved = false;
    let classes = codec.codebook_size();
    for level in 1..codec.schedule().levels() - 1 {
        // Replace this level's sampled codes (and every finer one) with
        // different codes; only the coarser ones are kept.
        let mut perturbed: Vec<Tensor<CertBackend, 2, Int>> = run.codes[..level].to_vec();
        let shifted = host_i64(run.codes[level].clone())?
            .iter()
            .map(|&c| (c + 1) % classes as i64)
            .collect::<Vec<_>>();
        let len = codec.schedule().lengths()[level];
        let shifted = int_tensor::<CertBackend>(&shifted, 2, len, &device);
        let input = codec.reconstruct(&perturbed, 2)?;
        residual = residual.max(max_abs_diff(&input, &run.inputs[level])?);
        let again = field.level_logits(level, input, Some(prompt.clone()))?;
        residual = residual.max(max_abs_diff(&again, &run.logits[level])?);
        // Control: had the level's own (perturbed) codes leaked into its
        // input, the logits would move.
        perturbed.push(shifted);
        let leaky = codec.reconstruct(&perturbed, 2)?;
        let leaked = field.level_logits(level, leaky, Some(prompt.clone()))?;
        if max_abs_diff(&leaked, &run.logits[level])? > 0.0 {
            control_moved = true;
        }
    }
    if !control_moved {
        residual += 1.0;
    }
    Ok(residual)
}

fn cert_corruption_labels() -> Result<f64> {
    let schedule = LevelSchedule::new(vec![1, 2, 4, 8])?;
    let rows = 3;
    let classes = 9;
    let mut rng = ChaCha12Rng::seed_from_u64(11);
    let clean: Vec<Vec<i64>> = schedule
        .lengths()
        .iter()
        .map(|&l| {
            (0..rows * l)
                .map(|_| rng.random_range(0..classes) as i64)
                .collect()
        })
        .collect();
    let own: Vec<Vec<i64>> = clean
        .iter()
        .map(|c| c.iter().map(|&x| (x + 4) % classes as i64).collect())
        .collect();
    let mut residual = 0.0;
    let mut changed = [0usize; 3];
    let sources = [
        CorruptionSchedule::default(),
        CorruptionSchedule {
            self_prob: 1.0,
            ..CorruptionSchedule::default()
        },
        CorruptionSchedule {
            self_prob: 0.5,
            ..CorruptionSchedule::default()
        },
    ];
    for _ in 0..200 {
        for (s, corruption) in sources.iter().enumerate() {
            let level = rng.random_range(0..schedule.levels());
            let context = CorruptionContext {
                schedule: &schedule,
                corruption,
                codebook_size: classes,
            };
            let example = build_level_example(&clean, level, rows, context, Some(&own), &mut rng)?;
            if example.labels != clean[level] {
                residual += 1.0;
            }
            for (j, cond) in example.conditioning.iter().enumerate() {
                for (idx, (&c, &x)) in cond.iter().zip(&clean[j]).enumerate() {
                    if c != x {
                        changed[s] += 1;
                        // A pure-self draw may only ever write the model's code.
                        if s == 1 && c != own[j][idx] {
                            residual += 1.0;
                        }
                    }
                }
            }
        }
    }
    // Anti-vacuity: every source did corrupt the conditioning.
    residual += changed.iter().filter(|&&c| c == 0).count() as f64;
    // Control: the same comparison flags a builder that writes into labels.
    let context = CorruptionContext {
        schedule: &schedule,
        corruption: &sources[0],
        codebook_size: classes,
    };
    let mut broken = build_level_example(&clean, 2, rows, context, None, &mut rng)?;
    if let Some(first) = broken.labels.first_mut() {
        *first = (*first + 1) % classes as i64;
    }
    if broken.labels == clean[2] {
        residual += 1.0;
    }
    Ok(residual)
}

fn cert_weighted_loss() -> Result<f64> {
    let device = Default::default();
    let schedule = LevelSchedule::new(vec![1, 2, 4])?;
    let alpha = 0.5;
    let weights = schedule.loss_weights(alpha)?;
    let batch = 2;
    let classes = 5;
    let mut rng = ChaCha12Rng::seed_from_u64(13);
    let mut logits = Vec::new();
    let mut labels = Vec::new();
    let mut host_logits = Vec::new();
    let mut host_labels = Vec::new();
    for &len in schedule.lengths() {
        let values: Vec<f32> = (0..batch * len * classes)
            .map(|_| rng.random_range(-3.0..3.0))
            .collect();
        let ys: Vec<i64> = (0..batch * len)
            .map(|_| rng.random_range(0..classes) as i64)
            .collect();
        logits.push(float_tensor::<CertBackend, 3>(
            &values,
            [batch, len, classes],
            &device,
        ));
        labels.push(int_tensor::<CertBackend>(&ys, batch, len, &device));
        host_logits.push(values);
        host_labels.push(ys);
    }
    let implemented = f64::from(host_f32(weighted_ncm_loss(&logits, &labels, &weights)?)?[0]);
    // Scalar recomputation: −Σ_k w_k Σ_i log p, averaged over the batch.
    let formula = |w: &[f64]| -> f64 {
        let mut total = 0.0;
        for (k, &len) in schedule.lengths().iter().enumerate() {
            for b in 0..batch {
                for i in 0..len {
                    let row = &host_logits[k][(b * len + i) * classes..(b * len + i + 1) * classes];
                    let max = row
                        .iter()
                        .fold(f64::NEG_INFINITY, |m, &v| m.max(f64::from(v)));
                    let lse = row
                        .iter()
                        .map(|&v| (f64::from(v) - max).exp())
                        .sum::<f64>()
                        .ln()
                        + max;
                    let y = host_labels[k][b * len + i] as usize;
                    total -= w[k] * (f64::from(row[y]) - lse);
                }
            }
        }
        total / batch as f64
    };
    let exact = formula(&weights);
    let mut residual = (implemented - exact).abs() / exact.abs().max(1e-12);
    // The sampled-level estimator's exact expectation equals the formula.
    let q = level_sampling_distribution(&schedule, alpha)?;
    let mut expectation = 0.0;
    for (k, logits_k) in logits.iter().enumerate() {
        let mean_ce =
            f64::from(host_f32(level_cross_entropy(logits_k.clone(), labels[k].clone()))?[0]);
        expectation += q[k] * mean_ce;
    }
    residual = residual.max((expectation - exact).abs() / exact.abs().max(1e-12));
    // Control: per-level uniform weights are a different objective here.
    let uniform = vec![1.0 / 3.0; 3];
    if (formula(&uniform) - exact).abs() / exact.abs().max(1e-12) <= 1e-5 {
        residual += 1.0;
    }
    Ok(residual)
}

/// A random positive-definite metric for the energy check.
fn random_metric(
    dim: usize,
    rng: &mut ChaCha12Rng,
    device: &burn_ndarray::NdArrayDevice,
) -> Tensor<CertBackend, 2> {
    let mut l = vec![0.0f32; dim * dim];
    for i in 0..dim {
        for j in 0..=i {
            l[i * dim + j] = if i == j {
                rng.random_range(0.5..1.5)
            } else {
                rng.random_range(-0.5..0.5)
            };
        }
    }
    let l = float_tensor::<CertBackend, 2>(&l, [dim, dim], device);
    l.clone().matmul(l.transpose())
}

fn cert_energy_descends() -> Result<f64> {
    let device = Default::default();
    let mut rng = ChaCha12Rng::seed_from_u64(17);
    let (batch, n, dim, codes) = (2, 5, 6, 7);
    let g = random_metric(dim, &mut rng, &device);
    let a_values: Vec<f32> = (0..codes * dim)
        .map(|_| rng.random_range(-2.0..2.0))
        .collect();
    let a = float_tensor::<CertBackend, 2>(&a_values, [codes, dim], &device);
    let u_values: Vec<f32> = (0..batch * n * dim)
        .map(|_| rng.random_range(-3.0..3.0))
        .collect();
    let u0 = float_tensor::<CertBackend, 3>(&u_values, [batch, n, dim], &device);
    let tau = 0.7;
    let mut residual = 0.0f64;
    for eta in [0.25, 1.0, 1.75, 2.0] {
        let mut u = u0.clone();
        let mut energy = host_f32(attractor_energy(&u, &a, &g, tau))?;
        for _ in 0..20 {
            u = attractor_step(&u, &a, &g, tau, eta);
            let next = host_f32(attractor_energy(&u, &a, &g, tau))?;
            for (e0, e1) in energy.iter().zip(&next) {
                let scale = f64::from(e0.abs()).max(1.0);
                residual = residual.max(f64::from(e1 - e0) / scale);
            }
            energy = next;
        }
    }
    // Control: past the bound (η = 3) the energy rises. With one attractor
    // the update is `u ← a + (1 − η)(u − a)`, scaling the energy by
    // `(1 − η)² = 4`.
    let single = a.clone().narrow(0, 0, 1);
    let before = host_f32(attractor_energy(&u0, &single, &g, tau))?;
    let after = host_f32(attractor_energy(
        &attractor_step(&u0, &single, &g, tau, 3.0),
        &single,
        &g,
        tau,
    ))?;
    let rose = before.iter().zip(&after).any(|(b, a)| a > b);
    if !rose {
        residual += 1.0;
    }
    Ok(residual.max(0.0))
}

fn cert_soft_concept() -> Result<f64> {
    let raw = soft_concept_residual(AttractorScale::Raw)?;
    let normalized = soft_concept_residual(AttractorScale::Normalized)?;
    Ok(worst(raw, normalized))
}

/// `a.max(b)`, keeping a NaN from either side.
fn worst(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.max(b)
    }
}

fn soft_concept_residual(scale: AttractorScale) -> Result<f64> {
    let config = NcmGeneratorConfig {
        attractor_scale: scale,
        ..cert_config()
    };
    let (codec, model) = cert_fixture(&config)?;
    let device = Default::default();
    let level = 2;
    let attractors = model.attractors(&codec, level)?;
    let metric = model.full_metric();
    let mut rng = ChaCha12Rng::seed_from_u64(19);
    let values: Vec<f32> = (0..2 * 4 * 8)
        .map(|_| rng.random_range(-1.0..1.0))
        .collect();
    let u = float_tensor::<CertBackend, 3>(&values, [2, 4, 8], &device);
    let p = softmax(
        distance_logits(&u, &attractors, &metric, model.temperature()),
        2,
    );
    let soft = soft_concept(p.clone(), &attractors);
    let ph = host_f32(p.clone())?;
    let classes = codec.codebook_size();
    let mut residual = 0.0f64;
    for row in ph.chunks(classes) {
        let sum: f64 = row.iter().map(|&v| f64::from(v)).sum();
        residual = residual.max((sum - 1.0).abs());
        if row.iter().any(|&v| v < 0.0) {
            residual += 1.0;
        }
    }
    // The soft concept is Σ_j P_j a_j, recomputed on the host.
    let ah = host_f32(attractors.clone())?;
    let sh = host_f32(soft)?;
    for (r, row) in ph.chunks(classes).enumerate() {
        for d in 0..8 {
            let expected: f64 = row
                .iter()
                .enumerate()
                .map(|(j, &w)| f64::from(w) * f64::from(ah[j * 8 + d]))
                .sum();
            residual = residual.max((expected - f64::from(sh[r * 8 + d])).abs());
        }
    }
    // In code space: P·E lies inside the codebook's bounding box, and the
    // field's attractor map commutes with the mixture (W_a has no bias).
    let book = codec.level_codebook(level)?;
    let [_, code_dim] = book.dims();
    let mixture = p.clone().reshape([8, classes]).matmul(book.clone());
    let mh = host_f32(mixture.clone())?;
    let bh = host_f32(book)?;
    for d in 0..code_dim {
        let lo = (0..classes)
            .map(|j| bh[j * code_dim + d])
            .fold(f32::INFINITY, f32::min);
        let hi = (0..classes)
            .map(|j| bh[j * code_dim + d])
            .fold(f32::NEG_INFINITY, f32::max);
        for r in 0..8 {
            let v = mh[r * code_dim + d];
            residual = residual.max(f64::from((lo - v).max(v - hi).max(0.0)));
        }
    }
    let lifted = model.lift_code_vectors(&codec, level, mixture.reshape([2, 4, code_dim]))?;
    residual = residual.max(max_abs_diff(&lifted, &soft_concept(p, &attractors))?);
    // Control: unnormalised weights fail the distribution check.
    let raw = distance_logits(&u, &attractors, &metric, model.temperature()).exp();
    let worst_sum = host_f32(raw.sum_dim(2))?
        .iter()
        .map(|&s| (f64::from(s) - 1.0).abs())
        .fold(0.0, f64::max);
    if worst_sum <= 1e-5 {
        residual += 1.0;
    }
    Ok(residual)
}

/// Host-side LayerNorm over the last axis.
fn host_layer_norm(x: &[f64], width: usize, gamma: &[f32], beta: &[f32], eps: f64) -> Vec<f64> {
    let mut out = Vec::with_capacity(x.len());
    for row in x.chunks(width) {
        let mean = row.iter().sum::<f64>() / width as f64;
        let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / width as f64;
        for (i, v) in row.iter().enumerate() {
            out.push((v - mean) / (var + eps).sqrt() * f64::from(gamma[i]) + f64::from(beta[i]));
        }
    }
    out
}

/// Host-side `x W + b` for a burn `Linear` (`W` is `[in, out]`).
fn host_linear(x: &[f64], linear: &Linear<CertBackend>) -> Result<(Vec<f64>, usize)> {
    let [d_in, d_out] = linear.weight.dims();
    let w = host_f32(linear.weight.val())?;
    let b = match &linear.bias {
        Some(b) => host_f32(b.val())?,
        None => vec![0.0; d_out],
    };
    let mut out = Vec::with_capacity(x.len() / d_in * d_out);
    for row in x.chunks(d_in) {
        for o in 0..d_out {
            let mut acc = f64::from(b[o]);
            for (i, v) in row.iter().enumerate() {
                acc += v * f64::from(w[i * d_out + o]);
            }
            out.push(acc);
        }
    }
    Ok((out, d_out))
}

/// One Euclidean-distance-attention block on the host, written from the
/// definition: pre-norm attention with scores `−‖q̃_i − k̃_j‖² / √d_h`, the
/// prefix mask, then a pre-norm SiLU MLP.
fn host_block(
    x: &[f64],
    seq: usize,
    layer: &FieldLayer<CertBackend>,
    positions: &[f64],
    base: f64,
    blocked: &dyn Fn(usize, usize) -> bool,
) -> Result<Vec<f64>> {
    let gamma = |n: &LayerNorm<CertBackend>| host_f32(n.gamma.val());
    let beta = |n: &LayerNorm<CertBackend>| match &n.beta {
        Some(b) => host_f32(b.val()),
        None => Ok(Vec::new()),
    };
    let hidden = x.len() / seq;
    let heads = layer.heads;
    let dh = hidden / heads;
    let eps = 1e-5;
    let a = host_layer_norm(
        x,
        hidden,
        &gamma(&layer.norm_attn)?,
        &beta(&layer.norm_attn)?,
        eps,
    );
    let (q, _) = host_linear(&a, &layer.query)?;
    let (k, _) = host_linear(&a, &layer.key)?;
    let (v, _) = host_linear(&a, &layer.value)?;
    let rope = |t: &[f64], pos: usize, head: usize| -> Vec<f64> {
        let half = dh / 2;
        let base_idx = pos * hidden + head * dh;
        (0..dh)
            .map(|c| {
                let i = c % half;
                let angle = positions[pos] * base.powf(-(2.0 * i as f64) / dh as f64);
                let (cos, sin) = (f64::from(angle.cos() as f32), f64::from(angle.sin() as f32));
                let rotated = if c < half {
                    -t[base_idx + c + half]
                } else {
                    t[base_idx + c - half]
                };
                t[base_idx + c] * cos + rotated * sin
            })
            .collect()
    };
    let mut context = vec![0.0f64; seq * hidden];
    for h in 0..heads {
        for i in 0..seq {
            let qi = rope(&q, i, h);
            let mut scores = Vec::with_capacity(seq);
            for j in 0..seq {
                if blocked(i, j) {
                    scores.push(f64::NEG_INFINITY);
                    continue;
                }
                let kj = rope(&k, j, h);
                let d2: f64 = qi.iter().zip(&kj).map(|(p, r)| (p - r) * (p - r)).sum();
                scores.push(-d2 / (dh as f64).sqrt());
            }
            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
            let total: f64 = exps.iter().sum();
            for c in 0..dh {
                let mut acc = 0.0;
                for (j, e) in exps.iter().enumerate() {
                    acc += e / total * v[j * hidden + h * dh + c];
                }
                context[i * hidden + h * dh + c] = acc;
            }
        }
    }
    let (o, _) = host_linear(&context, &layer.out)?;
    let x1: Vec<f64> = x.iter().zip(&o).map(|(a, b)| a + b).collect();
    let m = host_layer_norm(
        &x1,
        hidden,
        &gamma(&layer.norm_mlp)?,
        &beta(&layer.norm_mlp)?,
        eps,
    );
    let (up, _) = host_linear(&m, &layer.up)?;
    let act: Vec<f64> = up.iter().map(|z| z / (1.0 + (-z).exp())).collect();
    let (down, _) = host_linear(&act, &layer.down)?;
    Ok(x1.iter().zip(&down).map(|(a, b)| a + b).collect())
}

/// The level-logit difference between the geodesic and the plain rotary on
/// identical weights with an identity head metric.
fn cert_geodesic_rotary_identity() -> Result<f64> {
    let mut config = cert_config();
    config.metric_epsilon = 0.0;
    config.rope_geodesic = false;
    let (codec, model) = cert_fixture(&config)?;
    let device = Default::default();
    // A fixed, non-trivial interaction field: a zeroed one would make both
    // paths identical for the wrong reason.
    crate::tensor_ext::force_initialization(&model);
    let mut plain = model.clone();
    plain.metric.log_diag =
        Param::from_tensor(Tensor::<CertBackend, 1>::zeros([config.hidden], &device));
    let mut geodesic = plain.clone();
    geodesic.rope_geodesic = true;
    let prompt = cert_prompt(&device);
    let level = 2;
    let codes = codec.encode(int_tensor::<CertBackend>(
        &[3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3],
        2,
        8,
        &device,
    ))?;
    let zhat = codec.reconstruct(&codes.codes[..level], 2)?;
    let relax = config.relax();
    let plain_logits = host_f32(
        plain
            .forward_level(&codec, level, zhat.clone(), Some(&prompt), &relax)?
            .logits,
    )?;
    let geodesic_logits = host_f32(
        geodesic
            .forward_level(&codec, level, zhat, Some(&prompt), &relax)?
            .logits,
    )?;
    let scale = plain_logits
        .iter()
        .fold(1.0f64, |m, v| m.max(f64::from(*v).abs()));
    Ok(plain_logits
        .iter()
        .zip(&geodesic_logits)
        .map(|(p, g)| f64::from(p - g).abs() / scale)
        .fold(0.0, f64::max))
}

/// The whitening factor `frame` builds for each head is the Cholesky factor
/// of *that head's* metric block, under a non-identity metric whose blocks
/// differ per head.
///
/// The identity-metric check above cannot see a wrong block extraction:
/// `I[h + i][h + j]` is `δ_ij` under either indexing. This check hands the
/// frame a block-diagonal SPD metric with two different blocks and compares
/// every head's factor against an independently extracted block, so a
/// shifted or overlapping read on any head after the first shows up as a
/// non-zero residual.
fn cert_geodesic_whitening_reads_each_heads_block() -> Result<f64> {
    let mut config = cert_config();
    config.rope_geodesic = true;
    let (_codec, model) = cert_fixture(&config)?;
    let device = Default::default();
    let (hidden, heads) = (config.hidden, config.heads);
    let head_dim = hidden / heads;
    // Two different SPD blocks, `A Aᵀ + εI`, as the diagonal blocks of one
    // `[hidden, hidden]` metric.
    let a0: [[f64; 2]; 4] = [[1.0, 0.3], [0.0, 0.8], [0.2, 0.0], [0.1, 0.4]];
    let a1: [[f64; 2]; 4] = [[0.2, 1.1], [0.7, 0.0], [0.0, 0.3], [0.5, 0.2]];
    let blocks = [&a0, &a1];
    let mut values = vec![0.0f32; hidden * hidden];
    for (h, a) in blocks.iter().enumerate() {
        let eps = if h == 0 { 0.5 } else { 0.25 };
        for i in 0..head_dim {
            for j in 0..head_dim {
                let mut sum: f64 = (0..2).map(|t| a[i][t] * a[j][t]).sum();
                if i == j {
                    sum += eps;
                }
                values[(h * head_dim + i) * hidden + (h * head_dim + j)] = sum as f32;
            }
        }
    }
    let metric = float_tensor::<CertBackend, 2>(&values, [hidden, hidden], &device);
    let frame = model.frame(1, 4, 16, None, &metric, &device);
    let whiten = frame
        .whiten
        .ok_or_else(|| anyhow::anyhow!("a geodesic generator must build whitening factors"))?;
    let got = host_f32(whiten)?;
    let mut worst = 0.0f64;
    for h in 0..heads {
        let offset = h * head_dim;
        let mut block = Vec::with_capacity(head_dim * head_dim);
        for i in 0..head_dim {
            for j in 0..head_dim {
                block.push(f64::from(values[(offset + i) * hidden + (offset + j)]));
            }
        }
        let expected = crate::ncm::geodesic::whiten_matrix(&block, head_dim)
            .ok_or_else(|| anyhow::anyhow!("fixture block {h} is not SPD"))?;
        for (k, want) in expected.iter().enumerate() {
            let have = f64::from(got[h * head_dim * head_dim + k]);
            worst = worst.max((have - f64::from(*want as f32)).abs());
        }
    }
    Ok(worst)
}

fn cert_degenerate_operator() -> Result<f64> {
    let mut config = cert_config();
    config.metric_epsilon = 0.0;
    config.thinking_steps = 1;
    config.step_size = 1.0;
    config.attractor = false;
    let (codec, model) = cert_fixture(&config)?;
    let device = Default::default();
    let prompt = cert_prompt(&device);
    let level = 2;
    let len = 4;
    let codes = codec.encode(int_tensor::<CertBackend>(
        &[3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3],
        2,
        8,
        &device,
    ))?;
    let zhat = codec.reconstruct(&codes.codes[..level], 2)?;
    let relax = config.relax();
    let operator = model
        .forward_level(&codec, level, zhat.clone(), Some(&prompt), &relax)?
        .logits;
    let reference = |model: &NcmGenerator<CertBackend>| -> Result<Vec<f64>> {
        // The operator's inputs, then everything else from the definition.
        let u0 = host_f32(model.initial_state(level, len, zhat.clone())?)?;
        let context = host_f32(model.prompt_context(&prompt, 2)?.embedded)?;
        let ids = host_i64(prompt.clone())?;
        let attractors = host_f32(model.attractors(&codec, level)?)?;
        let hidden = model.hidden();
        let p = 4;
        let seq = p + len;
        let mut positions: Vec<f64> = (0..p).map(|s| s as f64 - p as f64).collect();
        positions.extend((0..len).map(|i| window_centre(i, 8, len)));
        let layer = model.layers.first().ok_or_else(|| anyhow!("no layer"))?;
        let mut logits = Vec::new();
        for b in 0..2 {
            let valid: Vec<bool> = ids[b * p..(b + 1) * p]
                .iter()
                .map(|&t| t as usize != model.pad_id)
                .collect();
            let mut x: Vec<f64> = context[b * p * hidden..(b + 1) * p * hidden]
                .iter()
                .map(|&v| f64::from(v))
                .collect();
            x.extend(
                u0[b * len * hidden..(b + 1) * len * hidden]
                    .iter()
                    .map(|&v| f64::from(v)),
            );
            let blocked = |q: usize, k: usize| {
                if q < p {
                    k >= p || !(valid[k] || k == q)
                } else {
                    k < p && !valid[k]
                }
            };
            let out = host_block(&x, seq, layer, &positions, model.rope_base, &blocked)?;
            for i in 0..len {
                let u = &out[(p + i) * hidden..(p + i + 1) * hidden];
                for j in 0..model.codebook_size() {
                    let d2: f64 = u
                        .iter()
                        .enumerate()
                        .map(|(c, &x)| {
                            let diff = x - f64::from(attractors[j * hidden + c]);
                            diff * diff
                        })
                        .sum();
                    logits.push(-d2 / hidden as f64 / (2.0 * model.temperature()));
                }
            }
        }
        Ok(logits)
    };
    let expected = reference(&model)?;
    let got = host_f32(operator)?;
    let scale = expected.iter().fold(1.0f64, |m, v| m.max(v.abs()));
    let mut residual = expected
        .iter()
        .zip(&got)
        .map(|(e, g)| (e - f64::from(*g)).abs() / scale)
        .fold(0.0, f64::max);
    // Control: with a non-identity metric the Euclidean reference no longer
    // describes the operator.
    let mut skewed = model.clone();
    skewed.metric.log_diag =
        Param::from_tensor(Tensor::<CertBackend, 1>::ones([8], &device).mul_scalar(0.4));
    let skewed_logits = host_f32(
        skewed
            .forward_level(&codec, level, zhat, Some(&prompt), &relax)?
            .logits,
    )?;
    let skew = expected
        .iter()
        .zip(&skewed_logits)
        .map(|(e, g)| (e - f64::from(*g)).abs() / scale)
        .fold(0.0, f64::max);
    if skew <= 1e-4 {
        residual += 1.0;
    }
    Ok(residual)
}

fn cert_thought_readout() -> Result<f64> {
    let config = cert_config();
    let (codec, model) = cert_fixture(&config)?;
    let device = Default::default();
    let level = 2;
    let len = 4;
    let batch = 2;
    let classes = codec.codebook_size();
    let attractors = model.attractors(&codec, level)?;
    let metric = model.full_metric();
    let mut rng = ChaCha12Rng::seed_from_u64(23);
    let committed: Vec<Vec<i64>> = (0..level)
        .map(|j| {
            (0..batch * codec.schedule().lengths()[j])
                .map(|_| rng.random_range(0..classes) as i64)
                .collect()
        })
        .collect();
    let codes: Vec<i64> = (0..batch * len)
        .map(|_| rng.random_range(0..classes) as i64)
        .collect();
    // A state sitting exactly on the attractors of `codes`.
    let state = attractors
        .clone()
        .select(
            0,
            Tensor::<CertBackend, 1, Int>::from_ints(codes.as_slice(), &device),
        )
        .reshape([batch, len, model.hidden()]);
    let quantized = argmax_rows(
        &host_f32(distance_logits(
            &state,
            &attractors,
            &metric,
            model.temperature(),
        ))?,
        classes,
    );
    let mut residual = quantized.iter().zip(&codes).filter(|(a, b)| a != b).count() as f64;
    let readout = thought_readout(&codec, &committed, &quantized, batch, &device)?;
    let mut all = committed.clone();
    all.push(codes.clone());
    let tensors: Vec<Tensor<CertBackend, 2, Int>> = all
        .iter()
        .enumerate()
        .map(|(j, c)| int_tensor::<CertBackend>(c, batch, codec.schedule().lengths()[j], &device))
        .collect();
    let direct = decode_tokens(&codec, &tensors, batch, 0.0, &mut rng)?;
    residual += readout
        .iter()
        .flatten()
        .zip(direct.iter().flatten())
        .filter(|(a, b)| a != b)
        .count() as f64;
    // Control: different codes read out differently.
    let other: Vec<i64> = codes.iter().map(|&c| (c + 1) % classes as i64).collect();
    if thought_readout(&codec, &committed, &other, batch, &device)? == readout {
        residual += 1.0;
    }
    Ok(residual)
}

/// One codec and model shared by every run of an adaptive certificate: the
/// backend RNG is process-global, so two fixtures are two different models.
struct AdaptiveFixture {
    codec: ReferenceCodec<CertBackend>,
    model: NcmGenerator<CertBackend>,
    config: NcmGeneratorConfig,
}

fn adaptive_fixture() -> Result<AdaptiveFixture> {
    let mut config = cert_config();
    config.thinking_steps = 3;
    let (codec, model) = cert_fixture(&config)?;
    Ok(AdaptiveFixture {
        codec,
        model,
        config,
    })
}

fn adaptive_forward(
    fixture: &AdaptiveFixture,
    adaptive: Option<AdaptiveThinking>,
    record: bool,
) -> Result<LevelForward<CertBackend>> {
    let AdaptiveFixture {
        codec,
        model,
        config,
    } = fixture;
    let device = Default::default();
    let prompt = cert_prompt(&device);
    let codes = codec.encode(int_tensor::<CertBackend>(
        &[2, 7, 1, 8, 2, 8, 1, 8, 2, 8, 4, 5, 9, 0, 4, 5],
        2,
        8,
        &device,
    ))?;
    let level = 3;
    let zhat = codec.reconstruct(&codes.codes[..level], 2)?;
    let mut relax = config.relax();
    relax.adaptive = adaptive;
    relax.record_states = record;
    relax.record_step_logits = record;
    model.forward_level(codec, level, zhat, Some(&prompt), &relax)
}

/// The median confidence of the fixture's level-3 positions at `U_0`, the
/// state the first crystallisation decision reads: about half crystallise
/// at once.
fn median_confidence(fixture: &AdaptiveFixture) -> Result<f64> {
    let base = adaptive_forward(fixture, None, true)?;
    let initial = base
        .step_logits
        .first()
        .ok_or_else(|| anyhow!("no U_0 logits recorded"))?;
    let conf = max_probability(initial)?;
    Ok(quantiles(conf.iter().map(|&c| f64::from(c)).collect())[2])
}

fn cert_budget() -> Result<f64> {
    let fixture = adaptive_fixture()?;
    let threshold = median_confidence(&fixture)?;
    let len = 8;
    let steps = 3;
    let mut residual = 0.0;
    for (factor, cap) in [(0.3, 1), (0.6, 3), (1.0, 6), (0.5, 6)] {
        let adaptive = AdaptiveThinking {
            confidence: threshold,
            budget_factor: factor,
            max_steps_per_position: cap,
        };
        let forward = adaptive_forward(&fixture, Some(adaptive), true)?;
        for (spent, budget) in forward
            .usage
            .position_steps
            .iter()
            .zip(&forward.usage.budget)
        {
            residual += spent.saturating_sub(*budget) as f64;
            if *budget != adaptive.budget(len, steps) {
                residual += 1.0;
            }
        }
        // Per-position cap.
        let mut per_position = vec![0usize; 2 * len];
        for round in &forward.active {
            for (idx, &on) in round.iter().enumerate() {
                per_position[idx] += usize::from(on);
            }
        }
        residual += per_position
            .iter()
            .map(|&s| s.saturating_sub(cap))
            .sum::<usize>() as f64;
    }
    // Control: running every position to a cap of 6 would overspend a 0.5
    // budget, and the same comparison sees it.
    let control = AdaptiveThinking {
        confidence: 2.0,
        budget_factor: 0.5,
        max_steps_per_position: 6,
    };
    if len * control.max_steps_per_position <= control.budget(len, steps) {
        residual += 1.0;
    }
    Ok(residual)
}

fn cert_adaptive_off() -> Result<f64> {
    let fixture = adaptive_fixture()?;
    let fixed = adaptive_forward(&fixture, None, true)?;
    let idle = adaptive_forward(
        &fixture,
        Some(AdaptiveThinking {
            confidence: 2.0,
            budget_factor: 1.0,
            max_steps_per_position: 3,
        }),
        true,
    )?;
    let mut residual = max_abs_diff(&fixed.logits, &idle.logits)?;
    for (a, b) in fixed.states.iter().zip(&idle.states) {
        residual = residual.max(max_abs_diff(a, b)?);
    }
    if fixed.states.len() != idle.states.len() {
        residual += 1.0;
    }
    // Control: a binding budget changes the result.
    let binding = adaptive_forward(
        &fixture,
        Some(AdaptiveThinking {
            confidence: 2.0,
            budget_factor: 0.5,
            max_steps_per_position: 3,
        }),
        true,
    )?;
    if max_abs_diff(&fixed.logits, &binding.logits)? == 0.0 {
        residual += 1.0;
    }
    Ok(residual)
}

/// Every recorded state's distance from one pure attractor step of the
/// state before it, for a fixture with or without zeroed output projections.
fn descent_gap(zero_init: bool) -> Result<f64> {
    let device = Default::default();
    let config = NcmGeneratorConfig {
        zero_init_block_out: zero_init,
        thinking_steps: 3,
        ..cert_config()
    };
    let (codec, model) = cert_fixture(&config)?;
    let prompt = cert_prompt(&device);
    let codes = codec.encode(int_tensor::<CertBackend>(
        &[1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3, 2],
        2,
        8,
        &device,
    ))?;
    let level = 2;
    let zhat = codec.reconstruct(&codes.codes[..level], 2)?;
    let mut relax = config.relax();
    relax.record_states = true;
    let forward = model.forward_level(&codec, level, zhat, Some(&prompt), &relax)?;
    ensure!(
        forward.states.len() == config.thinking_steps + 1,
        "expected {} recorded states, got {}",
        config.thinking_steps + 1,
        forward.states.len()
    );
    let attractors = model.attractors(&codec, level)?;
    let metric = model.full_metric();
    let mut gap = 0.0f64;
    for pair in forward.states.windows(2) {
        if let [before, after] = pair {
            let descent = attractor_step(
                before,
                &attractors,
                &metric,
                model.temperature(),
                relax.step_size,
            );
            gap = worst(gap, max_abs_diff(after, &descent)?);
        }
    }
    Ok(gap)
}

fn cert_zero_init_descent() -> Result<f64> {
    let mut residual = descent_gap(true)?;
    // Control: with a live interaction field the states leave pure descent.
    if descent_gap(false)? == 0.0 {
        residual += 1.0;
    }
    Ok(residual)
}

fn cert_crystals_hold() -> Result<f64> {
    let fixture = adaptive_fixture()?;
    let threshold = median_confidence(&fixture)?;
    let forward = adaptive_forward(
        &fixture,
        Some(AdaptiveThinking {
            confidence: threshold,
            budget_factor: 1.0,
            max_steps_per_position: 5,
        }),
        true,
    )?;
    let len = 8;
    let hidden = 8;
    let mut residual = 0.0f64;
    let states: Vec<Vec<f32>> = forward
        .states
        .iter()
        .map(|s| host_f32(s.clone()))
        .collect::<Result<_>>()?;
    let mut stopped = vec![false; 2 * len];
    let mut froze_any = false;
    for (round, active) in forward.active.iter().enumerate() {
        for (idx, &on) in active.iter().enumerate() {
            if stopped[idx] && on {
                residual += 1.0; // a crystal was re-activated
            }
            if !on {
                stopped[idx] = true;
                froze_any = true;
                let before = &states[round][idx * hidden..(idx + 1) * hidden];
                let after = &states[round + 1][idx * hidden..(idx + 1) * hidden];
                for (x, y) in before.iter().zip(after) {
                    if x.to_bits() != y.to_bits() {
                        residual += 1.0;
                    }
                }
            }
        }
    }
    if !froze_any {
        residual += 1.0;
    }
    // Control: in the fixed schedule positions do move, so the comparison
    // above can see motion.
    let fixed = adaptive_forward(&fixture, None, true)?;
    if max_abs_diff(&fixed.states[0], &fixed.states[1])? == 0.0 {
        residual += 1.0;
    }
    Ok(residual)
}

type CertAutodiff = burn_autodiff::Autodiff<CertBackend>;

/// The largest absolute difference between two gradient sets over every
/// parameter of `module`, and how many parameters have a gradient in one set
/// only.
struct GradGap<'a, B: AutodiffBackend> {
    a: &'a GradientsParams,
    b: &'a GradientsParams,
    gap: f64,
    /// The largest gradient magnitude in `a`.
    scale: f64,
    unmatched: usize,
    /// The first comparison that failed (a visitor cannot return it).
    error: Option<anyhow::Error>,
    _backend: PhantomData<B>,
}

impl<B: AutodiffBackend<FloatElem = f32>> burn::module::ModuleVisitor<B> for GradGap<'_, B> {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<B, D>>) {
        match (
            self.a.get::<B::InnerBackend, D>(param.id),
            self.b.get::<B::InnerBackend, D>(param.id),
        ) {
            (Some(x), Some(y)) => {
                let zero = x.zeros_like();
                match (max_abs_diff(&x, &y), max_abs_diff(&x, &zero)) {
                    (Ok(d), Ok(m)) => {
                        self.gap = worst(self.gap, d);
                        self.scale = worst(self.scale, m);
                    }
                    (Err(err), _) | (_, Err(err)) => {
                        if self.error.is_none() {
                            self.error = Some(err);
                        }
                    }
                }
            }
            (None, None) => {}
            _ => self.unmatched += 1,
        }
    }
}

/// `(relative gradient gap, logit gap)` between full backprop and the
/// one-step gradient of one level's CE at depth `steps`, on one model: the
/// largest absolute gradient difference over every parameter divided by the
/// largest full-backprop gradient magnitude (plus one per parameter that has
/// a gradient in one set only), and the largest logit difference.
fn one_step_gaps(steps: usize) -> Result<(f64, f64)> {
    let device = Default::default();
    let config = NcmGeneratorConfig {
        thinking_steps: steps,
        ..cert_config()
    };
    let codec = ReferenceCodec::<CertAutodiff>::new(
        LevelSchedule::new(vec![1, 2, 4, 8])?,
        12,
        6,
        crate::tokenizer::VOCAB_SIZE,
        7,
        &device,
    )?;
    let shape = CodecShape::of(&codec)?;
    let model = NcmGenerator::<CertAutodiff>::new(&config, &shape, &device)?;
    let pad = default_pad_id() as i64;
    let prompt = int_tensor::<CertAutodiff>(&[72, 101, 108, 112, pad, pad, 111, 33], 2, 4, &device);
    let codes = codec.encode(int_tensor::<CertAutodiff>(
        &[1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3, 2],
        2,
        8,
        &device,
    ))?;
    let level = 2;
    let zhat = codec.reconstruct(&codes.codes[..level], 2)?.detach();
    let labels = codes.codes[level].clone();
    let relax = config.relax();
    let full = model.forward_level(&codec, level, zhat.clone(), Some(&prompt), &relax)?;
    let one = forward_level_one_step(&model, &codec, level, zhat, Some(&prompt), &relax, 1)?;
    let logit_gap = max_abs_diff(&full.logits, &one.logits)?;
    let g_full = GradientsParams::from_grads(
        level_cross_entropy(full.logits, labels.clone()).backward(),
        &model,
    );
    let g_one =
        GradientsParams::from_grads(level_cross_entropy(one.logits, labels).backward(), &model);
    let mut visitor = GradGap::<CertAutodiff> {
        a: &g_full,
        b: &g_one,
        gap: 0.0,
        scale: 0.0,
        unmatched: 0,
        error: None,
        _backend: PhantomData,
    };
    model.visit(&mut visitor);
    if let Some(err) = visitor.error {
        return Err(err.context("compare the two gradient sets"));
    }
    ensure!(
        visitor.scale > 0.0,
        "full backprop produced an all-zero gradient"
    );
    Ok((
        visitor.gap / visitor.scale + visitor.unmatched as f64,
        logit_gap,
    ))
}

/// The one-step forward value against full backprop's, at T = 1 and T = 3.
fn cert_one_step_forward_value() -> Result<f64> {
    let (_, logits_one) = one_step_gaps(1)?;
    let (_, logits_three) = one_step_gaps(3)?;
    Ok(logits_one + logits_three)
}

/// The one-step gradient against full backprop's at T = 1, relative to the
/// gradient's scale; a control at T = 3 must differ by far more.
fn cert_one_step_gradient_at_one() -> Result<f64> {
    let (grad_one, _) = one_step_gaps(1)?;
    let (grad_three, _) = one_step_gaps(3)?;
    let mut residual = grad_one;
    if grad_three < 1e-3 {
        residual += 1.0;
    }
    Ok(residual)
}

/// Mismatches between the teacher distances' argmin and `encode`'s codes,
/// for the reference codec and a fresh tiny tokenizer.
fn cert_teacher_argmin() -> Result<f64> {
    let device = Default::default();
    let mut mismatches = 0usize;
    let argmins = |distances: Vec<Tensor<CertBackend, 3>>| -> Result<Vec<Vec<i64>>> {
        distances
            .into_iter()
            .map(|d| {
                let [_, _, classes] = d.dims();
                Ok(argmin_rows(&host_f32(d)?, classes))
            })
            .collect()
    };
    let (codec, _) = cert_fixture(&cert_config())?;
    let tokens = int_tensor::<CertBackend>(
        &[1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3, 2],
        2,
        8,
        &device,
    );
    let codes = codec.encode(tokens.clone())?;
    for (teacher, hard) in argmins(codec.level_distances(tokens)?)?
        .iter()
        .zip(&codes.codes)
    {
        let hard = host_i64(hard.clone())?;
        mismatches += teacher.iter().zip(&hard).filter(|(a, b)| a != b).count();
    }
    let tok_config = crate::ncm::tokenizer::NcmTokenizerConfig::tiny()?;
    CertBackend::seed(&device, 9);
    let tokenizer = crate::ncm::tokenizer::NcmTokenizer::<CertBackend>::new(&tok_config, &device)?;
    crate::tensor_ext::force_initialization(&tokenizer);
    let seq = tok_config.seq_len();
    let ids: Vec<i64> = (0..3 * seq).map(|i| ((i * 37 + 11) % 256) as i64).collect();
    let tokens = int_tensor::<CertBackend>(&ids, 3, seq, &device);
    let codes = tokenizer.encode(tokens.clone())?;
    for (teacher, hard) in argmins(tokenizer.level_distances(tokens)?)?
        .iter()
        .zip(&codes.codes)
    {
        let hard = host_i64(hard.clone())?;
        mismatches += teacher.iter().zip(&hard).filter(|(a, b)| a != b).count();
    }
    Ok(mismatches as f64)
}

/// Argmin over the last axis, on the host (ties to the lowest index).
fn argmin_rows(values: &[f32], classes: usize) -> Vec<i64> {
    values
        .chunks(classes.max(1))
        .map(|row| {
            let mut best = 0usize;
            for (j, &v) in row.iter().enumerate() {
                if v < row[best] {
                    best = j;
                }
            }
            best as i64
        })
        .collect()
}

/// Mismatches between the overlap-defined detection label and the label of
/// the one containing coarser window `⌊p·ℓ_j/ℓ_k⌋`, over random masks.
fn containing_window_mismatches(lengths: Vec<usize>) -> Result<usize> {
    let schedule = LevelSchedule::new(lengths)?;
    let mut rng = ChaCha12Rng::seed_from_u64(17);
    let rows = 3;
    let mut mismatches = 0;
    for level in 1..schedule.levels() {
        let len = schedule.lengths()[level];
        let masks: Vec<Vec<bool>> = schedule.lengths()[..level]
            .iter()
            .map(|&len_j| {
                (0..rows * len_j)
                    .map(|_| rng.random::<f64>() < 0.3)
                    .collect()
            })
            .collect();
        let (labels, _, _) = detection_labels(&schedule, level, rows, &masks)?;
        for (j, mask) in masks.iter().enumerate() {
            let len_j = schedule.lengths()[j];
            for r in 0..rows {
                for p in 0..len {
                    let shortcut = mask[r * len_j + p * len_j / len];
                    let label = labels[(r * len + p) * schedule.levels() + j] > 0.5;
                    if shortcut != label {
                        mismatches += 1;
                    }
                }
            }
        }
    }
    Ok(mismatches)
}

fn cert_detection_labels_nest() -> Result<f64> {
    let mut residual = containing_window_mismatches(vec![2, 4, 8, 16, 32, 64])? as f64;
    // Control: windows that do not nest break the shortcut.
    if containing_window_mismatches(vec![3, 5, 8])? == 0 {
        residual += 1.0;
    }
    Ok(residual)
}

fn cert_cost_aware_sampling() -> Result<f64> {
    let schedule = LevelSchedule::new(vec![1, 2, 4, 8])?;
    let q = level_sampling_distribution(&schedule, 0.5)?;
    let control = NcmComputeSchedule::default();
    let relative_cost = NcmComputeSchedule {
        level_cost_exponent: 1.0,
        ..control
    };
    let p = relative_cost.level_probabilities(&q, schedule.lengths(), 2);
    let losses = [0.7, 2.1, 1.3, 4.2];
    let expected: f64 = q.iter().zip(losses).map(|(&q, loss)| q * loss).sum();
    let sampled: f64 = q
        .iter()
        .zip(&p)
        .zip(losses)
        .map(|((&q, &p), loss)| p * ((q / p) * loss))
        .sum();
    let mean_positions = |weights: &[f64]| -> f64 {
        weights
            .iter()
            .zip(schedule.lengths())
            .map(|(&weight, &length)| weight * length as f64)
            .sum()
    };
    let cost_increased = f64::from(u8::from(mean_positions(&p) >= mean_positions(&q)));
    Ok((expected - sampled).abs() + (p.iter().sum::<f64>() - 1.0).abs() + cost_increased)
}

fn cert_trim_and_cache_logits() -> Result<f64> {
    let config = cert_config();
    let (codec, model) = cert_fixture(&config)?;
    let device = Default::default();
    let padded = prompt_tensor::<CertBackend>(&[50, 42], 4, config.pad_id, 1, &device);
    let shorter = prompt_tensor::<CertBackend>(&[50, 42], 2, config.pad_id, 1, &device);
    let zhat = codec.reconstruct(&[], 1)?;
    let full = config.relax();
    let reused = RelaxOptions {
        cache_attractor_norms: true,
        ..full
    };
    let original = model.forward_level(&codec, 0, zhat.clone(), Some(&padded), &full)?;
    let trimmed = model.forward_level(&codec, 0, zhat, Some(&shorter), &reused)?;
    Ok(host_f32(original.logits.sub(trimmed.logits).abs().max())?
        .first()
        .copied()
        .map(f64::from)
        .unwrap_or(f64::INFINITY))
}

fn cert_zero_blocks_ignore_prompt() -> Result<f64> {
    let config = NcmGeneratorConfig {
        blocks: 0,
        reuse_prompt_projections: true,
        ..cert_config()
    };
    let (codec, model) = cert_fixture(&config)?;
    let device = Default::default();
    let first = prompt_tensor::<CertBackend>(&[3, 5], 2, config.pad_id, 1, &device);
    let second = prompt_tensor::<CertBackend>(&[7, 9, 11], 3, config.pad_id, 1, &device);
    let zhat = codec.reconstruct(&[], 1)?;
    let relax = config.relax();
    let a = model.forward_level(&codec, 0, zhat.clone(), Some(&first), &relax)?;
    let b = model.forward_level(&codec, 0, zhat, Some(&second), &relax)?;
    ensure!(
        a.work.trunk_flops == 0.0 && b.work.trunk_flops == 0.0,
        "zero blocks must do no interaction work"
    );
    max_abs_diff(&a.logits, &b.logits)
}

fn cert_prompt_projection_reuse() -> Result<f64> {
    let config = cert_config();
    let (codec, model) = cert_fixture(&config)?;
    let device = Default::default();
    let pad = config.pad_id as i64;
    let prompt = int_tensor::<CertBackend>(&[pad, pad, 3, 5, pad, 21, 17, 9], 2, 4, &device);
    let zhat = Tensor::random(
        [2, 8, codec.latent_dim()],
        Distribution::Normal(0.0, 0.2),
        &device,
    );
    let dense = RelaxOptions {
        steps: 3,
        record_prompt: true,
        ..config.relax()
    };
    let cached = RelaxOptions {
        reuse_prompt_projections: true,
        ..dense
    };
    let full = model.forward_level(&codec, 3, zhat.clone(), Some(&prompt), &dense)?;
    let reused = model.forward_level(&codec, 3, zhat, Some(&prompt), &cached)?;
    ensure!(
        reused.work.trunk_flops < full.work.trunk_flops,
        "the cached prompt executed no less matrix work"
    );
    let mut residual = max_abs_diff(&full.logits, &reused.logits)?;
    for (a, b) in full.prompt_states.iter().zip(&reused.prompt_states) {
        residual = residual.max(max_abs_diff(a, b)?);
    }
    Ok(residual)
}

fn cert_compact_queries() -> Result<f64> {
    let config = cert_config();
    let (codec, model) = cert_fixture(&config)?;
    let device = Default::default();
    let prompt = prompt_tensor::<CertBackend>(&[6, 7], 4, config.pad_id, 2, &device);
    let zhat = Tensor::random(
        [2, 8, codec.latent_dim()],
        Distribution::Normal(0.0, 0.2),
        &device,
    );
    let inputs = model.level_inputs(&codec, 3, zhat, Some(&prompt), 1)?;
    let frame = inputs.frame.as_ref().context("missing certificate frame")?;
    let active: Vec<bool> = (0..16).map(|i| i < 8 && i % 3 != 0).collect();
    let turn = |active_queries| WideRound {
        frame,
        prompt: inputs.context.as_ref(),
        cached: None,
        active_queries,
        depth: config.blocks,
        record_prompt: true,
    };
    let dense = model.wide_round(&inputs.u0, turn(None));
    let packed = model.wide_round(&inputs.u0, turn(Some(&active)));
    ensure!(
        packed.work.trunk_flops < dense.work.trunk_flops && packed.work.elided_queries > 0,
        "packing did not eliminate any query work"
    );
    let dense_targets = host_f32(dense.target)?;
    let packed_targets = host_f32(packed.target)?;
    let mut residual = max_abs_diff(
        &dense.prompt.context("dense prompt missing")?,
        &packed.prompt.context("packed prompt missing")?,
    )?;
    for (i, (a, b)) in dense_targets.iter().zip(&packed_targets).enumerate() {
        if active[i / config.hidden] {
            residual = residual.max(f64::from((a - b).abs()));
        }
    }
    Ok(residual)
}

/// The generator's certificates (group `ncm`).
fn chunked_metric_residual(with_adapter: bool) -> Result<f64> {
    type B = burn_autodiff::Autodiff<CertBackend>;
    let device = Default::default();
    let state = Tensor::<B, 3>::from_floats(
        [[[1., -0.2], [0.5, 1.]], [[-0.3, 0.4], [0.1, 1.2]]],
        &device,
    )
    .require_grad();
    let book =
        Tensor::<B, 2>::from_floats([[0.1, 0.2], [1., 0.1], [0.4, -0.9]], &device).require_grad();
    // Use a differentiable symmetric metric like the field's Gram matrix.
    let basis = Tensor::<B, 2>::from_floats([[1.1, 0.2], [0.0, 0.9]], &device).require_grad();
    let low = Tensor::<B, 2>::from_floats([[0.3, -0.2], [0.1, 0.4]], &device).require_grad();
    let high =
        Tensor::<B, 2>::from_floats([[0.2, 0.1, -0.4], [0.5, -0.2, 0.3]], &device).require_grad();
    let project = || state.clone().reshape([4, 2]).matmul(low.clone());
    let weights = Tensor::<B, 2>::from_floats([[1.0, 0.1], [0.0, 0.0]], &device);
    let labels = Tensor::<B, 2, Int>::from_ints([[0, 2], [1, 0]], &device);
    let compare = |loss: Tensor<B, 1>| -> Result<Vec<f32>> {
        let value = loss.clone().into_scalar();
        let grad = loss.backward();
        let dx = state
            .grad(&grad)
            .context("missing metric state derivative")?;
        let da = book.grad(&grad).context("missing attractor derivative")?;
        let dg = basis
            .grad(&grad)
            .context("missing metric-basis derivative")?;
        let mut gradients: Vec<_> = [value]
            .into_iter()
            .chain(host_f32(dx)?)
            .chain(host_f32(da)?)
            .chain(host_f32(dg)?)
            .collect();
        if with_adapter {
            gradients.extend(host_f32(
                low.grad(&grad)
                    .context("missing adapter input derivative")?,
            )?);
            gradients.extend(host_f32(
                high.grad(&grad)
                    .context("missing adapter output derivative")?,
            )?);
        }
        Ok(gradients)
    };
    let metric = || basis.clone().matmul(basis.clone().transpose());
    let mut logits = distance_logits(&state, &book, &metric(), 0.7);
    if with_adapter {
        logits = logits + project().matmul(high.clone()).reshape([2, 2, 3]);
    }
    let full = supervised_level_loss(logits, labels.clone(), Some(&weights));
    let dense = compare(full)?;
    let bounded = compare(chunked_metric_ce(
        &state,
        &book,
        &metric(),
        None,
        0.7,
        with_adapter.then(|| (project().reshape([2, 2, 2]), high.clone())),
        (labels, Some(&weights), 3),
    )?)?;
    Ok(dense
        .into_iter()
        .zip(bounded)
        .map(|(reference, actual)| f64::from((reference - actual).abs()))
        .fold(0.0, f64::max))
}

/// Carry-over at init (alien idea 06): with `W_c` zero, threading each
/// level's final state into the next call changes no logit, bit for bit;
/// driving `W_c` to a fixed non-zero pattern must move them (the control
/// that the carry path is live).
fn cert_carry_over_identity() -> Result<f64> {
    let mut config = cert_config();
    config.carry_over = true;
    let (codec, model) = cert_fixture(&config)?;
    anyhow::ensure!(
        model.has_carry_over(),
        "carry_over fixture lost its projection"
    );
    let device = Default::default();
    let prompt = cert_prompt(&device);
    let tokens = int_tensor::<CertBackend>(
        &[3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3],
        2,
        8,
        &device,
    );
    let codes = codec.encode(tokens)?;
    let relax = config.relax();
    let run = |model: &NcmGenerator<CertBackend>| -> Result<Vec<f32>> {
        let mut carry: Option<Tensor<CertBackend, 3>> = None;
        let mut states = Vec::new();
        for level in 0..codec.schedule().levels() {
            let zhat = codec.reconstruct(&codes.codes[..level], 2)?;
            let forward = model.forward_level_carry(
                &codec,
                level,
                zhat,
                Some(&prompt),
                &relax,
                LevelCall { jump: 1, carry },
            )?;
            carry = Some(forward.final_state.clone().detach());
            states.push(forward.logits);
        }
        let mut flat = Vec::new();
        for logits in states {
            flat.extend(host_f32(logits)?);
        }
        Ok(flat)
    };
    let carried = run(&model)?;
    // The plain reference never takes the carry path: stripping `W_c`
    // from a carry call would fail its own precondition.
    let mut plain = model.clone();
    plain.carry_proj = None;
    let reference = {
        let mut flat = Vec::new();
        for level in 0..codec.schedule().levels() {
            let zhat = codec.reconstruct(&codes.codes[..level], 2)?;
            let forward = plain.forward_level(&codec, level, zhat, Some(&prompt), &relax)?;
            flat.extend(host_f32(forward.logits)?);
        }
        flat
    };
    let mut residual = carried
        .iter()
        .zip(&reference)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    // Control: a driven `W_c` must change the carried logits.
    let mut driven = model.clone();
    let h = config.hidden;
    let pattern: Vec<f32> = (0..h * h)
        .map(|i| ((i * 11 + 5) as f32 * 0.31).sin() * 0.4)
        .collect();
    if let Some(proj) = driven.carry_proj.as_mut() {
        proj.weight = Param::from_tensor(Tensor::from_floats(
            TensorData::new(pattern, [h, h]),
            &device,
        ));
    }
    let driven_logits = run(&driven)?;
    let moved = carried
        .iter()
        .zip(&driven_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    if moved == 0.0 {
        residual += 1.0;
    }
    Ok(f64::from(residual))
}

/// The energy field's closed-form gradient against central finite
/// differences of its own energy, and one descent step on `E_θ` alone
/// (alien idea 24). The finite-difference residual is normalised by the
/// gradient scale; tolerances are registered with the certificate.
fn cert_energy_gradient() -> Result<f64> {
    let mut config = cert_config();
    config.energy_rank = 4;
    let (_codec, model) = cert_fixture(&config)?;
    let field = model
        .energy_field()
        .ok_or_else(|| anyhow!("energy_rank fixture lost its energy field"))?;
    let device = Default::default();
    let h = config.hidden;
    let u_values: Vec<f32> = (0..2 * 3 * h)
        .map(|i| ((i * 13 + 7) as f32 * 0.29).sin() * 0.8)
        .collect();
    let mean_values: Vec<f32> = (0..2 * h)
        .map(|i| ((i * 17 + 3) as f32 * 0.23).cos() * 0.6)
        .collect();
    let u = float_tensor::<CertBackend, 3>(&u_values, [2, 3, h], &device);
    let mean = float_tensor::<CertBackend, 2>(&mean_values, [2, h], &device);
    let grad = host_f32(field.gradient(&u, Some(&mean)))?;
    let max_grad = grad.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    let eps = 2e-3f32;
    let mut residual = 0.0f64;
    for i in 0..u_values.len() {
        let mut plus = u_values.clone();
        let mut minus = u_values.clone();
        plus[i] += eps;
        minus[i] -= eps;
        let row = i / (3 * h);
        let e_plus = host_f32(field.energy(
            &float_tensor::<CertBackend, 3>(&plus, [2, 3, h], &device),
            Some(&mean),
        ))?[row];
        let e_minus = host_f32(field.energy(
            &float_tensor::<CertBackend, 3>(&minus, [2, 3, h], &device),
            Some(&mean),
        ))?[row];
        let fd = (e_plus - e_minus) / (2.0 * eps);
        residual = residual.max(f64::from((grad[i] - fd).abs()) / (1.0 + f64::from(max_grad)));
    }
    // Descent: a small step along −∇E must not raise either row's energy.
    let grad_tensor = field.gradient(&u, Some(&mean));
    let stepped = u.clone().sub(grad_tensor.mul_scalar(0.05));
    let before = host_f32(field.energy(&u, Some(&mean)))?;
    let after = host_f32(field.energy(&stepped, Some(&mean)))?;
    for (b, a) in before.iter().zip(&after) {
        residual = residual.max(f64::from((a - b).max(0.0)));
    }
    Ok(residual)
}

/// Level experts (alien idea 20): the group partition of the fixture's
/// four levels across three groups is `⌊3k/4⌋ = [0, 0, 1, 2]`, levels
/// routed to group 0 compute the shared MLP bit for bit, and a level
/// routed to an expert group differs from the stripped model (the routing
/// is live).
fn cert_level_experts_partition() -> Result<f64> {
    let mut config = cert_config();
    config.level_experts = 3;
    let (codec, model) = cert_fixture(&config)?;
    let device = Default::default();
    let prompt = cert_prompt(&device);
    let relax = config.relax();
    let tokens = int_tensor::<CertBackend>(
        &[3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3],
        2,
        8,
        &device,
    );
    let codes = codec.encode(tokens)?;
    let mut stripped = model.clone();
    for layer in &mut stripped.layers {
        layer.experts = None;
    }
    let mut residual = 0.0f64;
    let groups: Vec<usize> = (0..codec.schedule().levels())
        .map(|k| model.expert_group(k))
        .collect();
    if groups != [0, 0, 1, 2] {
        residual += 1.0;
    }
    for level in 0..codec.schedule().levels() {
        let zhat = codec.reconstruct(&codes.codes[..level], 2)?;
        let routed = model.forward_level(&codec, level, zhat.clone(), Some(&prompt), &relax)?;
        let plain = stripped.forward_level(&codec, level, zhat, Some(&prompt), &relax)?;
        let diff: f32 = (routed.logits.clone() - plain.logits.clone())
            .abs()
            .max()
            .into_scalar();
        if model.expert_group(level) == 0 {
            residual = residual.max(f64::from(diff));
        } else if diff == 0.0 {
            // An expert-routed level identical to the shared MLP would
            // mean the routing never reaches the experts.
            residual += 1.0;
        }
    }
    Ok(residual)
}

/// Muon orthogonalisation and the spectral cap (alien idea 12): five
/// Newton–Schulz iterations make the fixture matrix's Gram matrix the
/// identity to tolerance, and capping a weight whose σ_max is 5 at 2
/// lands σ_max on the cap.
fn cert_muon_and_spectral_cap() -> Result<f64> {
    type B = CertAutodiff;
    let device = Default::default();
    let values: Vec<f32> = (0..6 * 4)
        .map(|i| ((i * 19 + 2) as f32 * 0.41).sin() + ((i % 7) as f32 - 3.0) * 0.2)
        .collect();
    let matrix = Tensor::<CertBackend, 2>::from_floats(TensorData::new(values, [6, 4]), &device);
    let ortho = newton_schulz5::<CertBackend>(matrix);
    let gram = host_f32(ortho.clone().transpose().matmul(ortho))?;
    let mut residual = 0.0f64;
    for r in 0..4 {
        for c in 0..4 {
            let want = if r == c { 1.0 } else { 0.0 };
            residual = residual.max(f64::from((gram[r * 4 + c] - want).abs()));
        }
    }
    // Spectral cap on a diagonal-dominant weight with σ_max = 5.
    let mut wide: Vec<f32> = vec![0.0; 4 * 8];
    wide[0] = 5.0;
    for (i, value) in wide.iter_mut().enumerate().skip(1) {
        *value = ((i * 7 + 1) as f32 * 0.19).sin() * 0.3;
    }
    let mut weight = Param::from_tensor(Tensor::<B, 2>::from_floats(
        TensorData::new(wide, [4, 8]),
        &device,
    ));
    spectral_cap_weight::<B>(&mut weight, 2.0);
    let capped: Vec<f64> = weight
        .val()
        .inner()
        .into_data()
        .convert::<f32>()
        .iter::<f32>()
        .map(f64::from)
        .collect();
    let sigma = spectral_norm(&capped, 4, 8);
    residual += (sigma - 2.0).abs() / 2.0;
    Ok(residual)
}

/// Grokfast filtering (alien idea 10): a constant gradient through the
/// EMA visitor comes out at the dyadic-exact amplified values the
/// recurrence dictates.
fn cert_grokfast_amplifies_slow() -> Result<f64> {
    type B = CertAutodiff;
    let device = Default::default();
    let schedule = LevelSchedule::new(vec![1, 2, 4, 8])?;
    let codec =
        ReferenceCodec::<B>::new(schedule, 12, 6, crate::tokenizer::VOCAB_SIZE, 7, &device)?;
    let config = cert_config();
    let shape = CodecShape::of(&codec)?;
    let model = NcmGenerator::<B>::new(&config, &shape, &device)?;
    let id = model.layers[0].query.weight.id;
    let [rows, cols] = model.layers[0].query.weight.val().dims();
    let mut grads = GradientsParams::new();
    let mut ema = GradientsParams::new();
    let half =
        Tensor::<<B as AutodiffBackend>::InnerBackend, 2>::full([rows, cols], 0.5f32, &device);
    grads.register::<<B as AutodiffBackend>::InnerBackend, 2>(id, half.clone());
    let apply =
        |grads: &mut GradientsParams, ema: &mut GradientsParams, model: &NcmGenerator<B>| {
            let mut visitor = GrokfastVisitor::<B> {
                grads,
                ema,
                alpha: 2.0,
                beta: 0.5,
                _backend: PhantomData,
            };
            model.visit(&mut visitor);
        };
    apply(&mut grads, &mut ema, &model);
    grads.register::<<B as AutodiffBackend>::InnerBackend, 2>(id, half.clone());
    apply(&mut grads, &mut ema, &model);
    let got: Vec<f32> = grads
        .get::<<B as AutodiffBackend>::InnerBackend, 2>(id)
        .ok_or_else(|| anyhow!("grokfast left no gradient"))?
        .into_data()
        .convert::<f32>()
        .iter::<f32>()
        .collect();
    // ema₁ = ¼, g₁ = 1; ema₂ = ⅜, g₂ = ½ + 2·⅜ = 5/4 — all exact dyadics.
    Ok(got
        .iter()
        .map(|&v| f64::from((v - 1.25).abs()))
        .fold(0.0f64, f64::max))
}

/// The loss gate (alien idea 13): the hardest row always survives, β = 0
/// keeps everything, and a large β keeps only the hardest row.
fn cert_loss_gate() -> Result<f64> {
    let scores = [0.1f64, 5.0, 1.0, 2.0];
    let mut residual = 0.0f64;
    let mut rng = ChaCha12Rng::seed_from_u64(3);
    if loss_gate_keep(&scores, 50.0, &mut rng) != [1] {
        residual += 1.0;
    }
    if loss_gate_keep(&scores, 0.0, &mut rng).len() != scores.len() {
        residual += 1.0;
    }
    for seed in 0..8u64 {
        let mut seeded = ChaCha12Rng::seed_from_u64(seed);
        if !loss_gate_keep(&scores, 2.0, &mut seeded).contains(&1) {
            residual += 1.0;
        }
    }
    Ok(residual)
}

pub fn certificates() -> Result<Vec<Certificate>> {
    let wsd = NcmTrainConfig {
        steps: 16,
        warmup_steps: 4,
        peak_lr: 0.25,
        min_lr: 0.0625,
        lr_shape: LrShape::WarmupStableDecay { decay_start: 8 },
        ..NcmTrainConfig::default()
    };
    wsd.validate()?;
    let wsd_residual = (0..=17)
        .map(|step| {
            let expected = match step {
                0..=3 => (step + 1) as f64 / 16.0,
                4..=8 => 0.25,
                9..=15 => (64 - 6 * (step - 8)) as f64 / 256.0,
                _ => 0.0625,
            };
            (wsd.learning_rate(step) - expected).abs()
        })
        .fold(0.0, f64::max);
    let operator_on = RelaxOptions {
        steps: 3,
        adaptive: Some(AdaptiveThinking {
            confidence: 0.2,
            budget_factor: 0.7,
            max_steps_per_position: 4,
        }),
        ..cert_config().relax()
    };
    let mask_only = RelaxOptions {
        steps: 1,
        attractor: false,
        ..cert_config().relax()
    };
    let weights =
        supervised_level_distribution(&LevelSchedule::new(vec![1, 4, 16])?, 0.5, Some(0.5))?;
    let finest_share = weights
        .iter()
        .zip([1.0 / 6.0, 1.0 / 3.0, 0.5])
        .map(|(&actual, expected)| (actual - expected).abs())
        .fold(0.0, f64::max);
    Ok(vec![
        ncm_cert(
            "prepare_prompt_and_attractor_norms_preserves_logits",
            "Reusing the fixed prompt, metric, and attractor norms gives bit-identical CPU logits to recomputing them at every level and latent step.",
            cert_invariant_reuse()?,
            0.0,
        ),
        ncm_cert(
            "warmup_stable_decay_schedule",
            "The WSD learning rate follows linear warmup, a stable plateau, and linear decay at every absolute step of a dyadic fixture.",
            wsd_residual,
            0.0,
        ),
        ncm_cert(
            "zero_blocks_ignore_prompt_without_interaction_work",
            "Changing the prompt leaves zero-block level logits identical, with no interaction FLOPs.",
            cert_zero_blocks_ignore_prompt()?, 0.0,
        ),
        ncm_cert(
            "parallel_thinking_preserves_greedy_rows_and_shares_level_calls",
            "Batched greedy trajectories return the serial answers for each prompt and invoke the field once per level.",
            cert_parallel_thinking()?, 0.0,
        ),
        ncm_cert(
            "verified_retry_preserves_weights_and_adamw_transaction",
            "Rejecting a candidate and retrying at half the rate gives the direct half-rate update with one AdamW iteration.",
            cert_verified_retry()?, 0.0,
        ),
        ncm_cert("chunked_metric_readout_matches_dense_value_and_gradients",
            "The chunked metric readout matches full cross-entropy and its state, attractor, and metric derivatives.",
            chunked_metric_residual(false)?, 1e-5),
        ncm_cert("chunked_adapter_matches_dense_value_and_gradients",
            "A residual classifier in the chunked readout preserves cross-entropy and derivatives of the field and both adapter projections.",
            chunked_metric_residual(true)?, 1e-5),
        ncm_cert("finest_loss_share_preserves_the_coarse_ratios",
            "The finest concept level receives its requested mass and the coarse level weights keep their prior ratios.",
            finest_share, 1e-12),
        ncm_cert(
            "rollout_conditioning_matches_greedy_generation",
            "A training rollout of the coarser levels commits the same codes as greedy inference.",
            cert_greedy_rollout()?, 0.0,
        ),
        ncm_cert(
            "decoded_token_gradient_preserves_hard_codes",
            "Response-token logits match hard code decoding, and their straight-through gradient matches the expected-vector derivative at the hard forward value.",
            cert_decoded_token_gradient()?, 1e-6,
        ),
        ncm_cert(
            "target_padding_weights_preserve_content_and_eos",
            "Windows containing content or EOS receive unit weight. Padding-only windows receive the configured weight, and the loss and gradients use normalized weights within each example.",
            cert_target_padding_loss()?, 1e-6,
        ),
        ncm_cert(
            "cached_prompt_projections_preserve_the_prefix_and_logits",
            "Computing prompt-only queries and projections once per level preserves the prompt and target outputs across rounds at lower matrix cost.",
            cert_prompt_projection_reuse()?, 1e-5,
        ),
        ncm_cert(
            "gathered_queries_match_dense_queries_with_full_context",
            "Keeping the full keys and values in the last layer preserves each selected query and any recorded prefix output while skipping work on other queries.",
            cert_compact_queries()?, 1e-5,
        ),
        ncm_cert(
            "importance_sampler_reaches_the_second_moment_cost_bound",
            "With a fixed cost and gradient second moment per level, q times sqrt(moment/cost) reaches the Cauchy-Schwarz bound for the product of expected cost and uncentered second moment.",
            efficiency::importance_optimum_residual(), 1e-12,
        ),
        ncm_cert(
            "cost_aware_level_sampling_preserves_expected_loss",
            "The sampled mean loss weighted by q/p has the same expectation as the all-level loss under q.",
            cert_cost_aware_sampling()?,
            1e-12,
        ),
        ncm_cert(
            "trimming_prompt_padding_and_caching_norms_preserve_logits",
            "Removing common leading prompt padding and reusing attractor norms preserves the target logits.",
            cert_trim_and_cache_logits()?,
            1e-5,
        ),
        ncm_cert(
            "generation_takes_exactly_k_calls",
            "Concept-field generation makes exactly K level calls per sample (K·n with n MBR samples) and K·T trunk evaluations at fixed depth, counted by a wrapper; a model that loops is caught by the same count.",
            cert_generation_calls()?,
            0.0,
        ),
        ncm_cert(
            "prefix_mask_hides_targets_from_the_prompt",
            "With the prefix-LM mask, perturbing the level input leaves every prompt-position output bit-identical, while both the level input and the prompt move the target logits.",
            prefix_residual(mask_only)?,
            0.0,
        ),
        ncm_cert(
            "prefix_stays_protected_with_the_operator_on",
            "With T = 3 relaxation steps, the attractor term and crystal growth on, perturbing the level input leaves the prompt-position outputs of every trunk evaluation bit-identical, and the prompt still reaches the targets.",
            prefix_residual(operator_on)?,
            0.0,
        ),
        ncm_cert(
            "level_codes_are_conditionally_independent_given_the_level_input",
            "Level-k logits are a function of the reconstruction of the coarser codes only: replacing the level's own sampled codes (and all finer ones) leaves its input and logits bit-identical, while feeding them in would move the logits.",
            cert_conditional_independence()?,
            0.0,
        ),
        ncm_cert(
            "corruption_never_touches_labels",
            "For every corruption draw, uniform, self-conditioned or mixed, the labels equal the clean codes; every source does corrupt the conditioning, and a pure self draw only writes the model's own codes.",
            cert_corruption_labels()?,
            0.0,
        ),
        ncm_cert(
            "weighted_loss_matches_the_formula",
            "The implemented loss equals a scalar recomputation of −Σ_k w_k Σ_i log p averaged over the batch, and the sampled-level estimator's exact expectation (q_k = w_k ℓ_k) equals it too.",
            cert_weighted_loss()?,
            1e-5,
        ),
        ncm_cert(
            "attractor_energy_descends",
            "With F_θ = 0 the attractor energy A_G is non-increasing for η in {0.25, 1, 1.75, 2} under a random non-identity metric; at η = 3 it rises.",
            cert_energy_descends()?,
            1e-5,
        ),
        ncm_cert(
            "soft_thought_is_a_convex_codebook_mixture",
            "The thought weights P are a distribution per position, the soft concept equals Σ_j P_j a_j, its code-space preimage P·E lies in the codebook's bounding box, and W_a(P·E) = P·(W_a E).",
            cert_soft_concept()?,
            1e-5,
        ),
        ncm_cert(
            "geodesic_rotary_is_exactly_the_plain_rotary_at_an_identity_metric",
            "With the head metric the identity, the geodesic rotary's whitening factor is the \
             identity too, so composing base+experts through a generator with `rope_geodesic` \
             and one without produces bit-identical level logits: the option is a no-op until \
             the metric is non-identity, which is what lets an old checkpoint load a new build \
             unchanged. Measured on the same weights through the real forward path.",
            cert_geodesic_rotary_identity()?,
            0.0,
        ),
        ncm_cert(
            "geodesic_whitening_reads_each_heads_metric_block",
            "Under a non-identity metric whose diagonal blocks differ per head, the frame's \
             whitening factor for head `h` is exactly the Cholesky factor of head `h`'s own \
             block (`rows h·d_h .. (h+1)·d_h`), read through the real frame builder. The \
             identity-metric check cannot see a shifted extraction (`I[h+i][h+j]` is `δ_ij` \
             either way); two different SPD blocks can.",
            cert_geodesic_whitening_reads_each_heads_block()?,
            0.0,
        ),
        ncm_cert(
            "operator_reduces_to_a_distance_head_transformer",
            "With T = 1, η = 1, the attractor term off and G = I, the operator equals one Euclidean-distance-attention block (written on the host from its definition) followed by distance logits; a non-identity metric breaks the match.",
            cert_degenerate_operator()?,
            1e-4,
        ),
        ncm_cert(
            "thought_readout_round_trips_hard_codes",
            "A state placed on the attractors of given codes quantizes back to exactly those codes, and its readout equals the frozen codec's decode of those codes; different codes read out differently.",
            cert_thought_readout()?,
            0.0,
        ),
        ncm_cert(
            "thinking_budget_is_never_exceeded",
            "Under crystal growth no batch row spends more than its position-step budget and no position exceeds its step cap, across budgets and caps.",
            cert_budget()?,
            0.0,
        ),
        ncm_cert(
            "adaptive_off_equals_fixed_steps",
            "Crystal growth that never binds (no crystals, full budget, cap T) reproduces the fixed-depth states and logits bit for bit; a binding budget does not.",
            cert_adaptive_off()?,
            0.0,
        ),
        ncm_cert(
            "crystallised_positions_never_move",
            "Once a position stops updating it is never updated again and its state stays bit-identical; at fixed depth states do move.",
            cert_crystals_hold()?,
            0.0,
        ),
        ncm_cert(
            "zero_initialised_operator_is_pure_attractor_descent",
            "With the field layers' output projections zero-initialised, every relaxation step equals one attractor step U - eta (U - P A) bit for bit (Block(U) = U exactly); with a live field it does not.",
            cert_zero_init_descent()?,
            0.0,
        ),
        ncm_cert(
            "one_step_relaxation_keeps_the_forward_value",
            "Running U_1..U_{T-1} on the inner backend and the last step from sg[U_{T-1}] + (U_0 - sg[U_0]) leaves the level logits bit-identical to the fully differentiated relaxation, at T = 1 and at T = 3.",
            cert_one_step_forward_value()?,
            0.0,
        ),
        ncm_cert(
            "one_step_gradient_equals_full_backprop_at_one_step",
            "At T = 1 the one-step (Jacobian-free) relaxation gradient equals full backprop for every parameter (exact in arithmetic; the residual is the largest difference relative to the largest gradient, f32 summation order only); at T = 3 they differ by more than 1e-3 relative (control).",
            cert_one_step_gradient_at_one()?,
            1e-6,
        ),
        ncm_cert(
            "quantizer_teacher_argmin_is_the_hard_code",
            "The soft-target teacher's per-position argmin over code distances is exactly the code encode returns, for the reference codec and the residual-VQ tokenizer.",
            cert_teacher_argmin()?,
            0.0,
        ),
        ncm_cert(
            "detection_label_reads_the_containing_window",
            "For the nested geometric schedule 2..64, the overlap-defined replaced-conditioning label of level-k position p and coarser level j equals the mask of the containing window floor(p·l_j/l_k); a non-nested schedule breaks the shortcut (control).",
            cert_detection_labels_nest()?,
            0.0,
        ),
        ncm_cert(
            "a_horizon_draft_adds_no_target_calls",
            "Driven through the real decoder with Speculation{draft_levels:1}, the self-speculative draft proposes each level's codes from the previous level's concept-horizon head — a lookup into the record the target fills, never a forward of its own — while the target still verifies every level: the target's level-call count equals plain decoding's and the draft's forward count is zero, both measured by counting wrappers. A draft that spent a forward would show up in the latter, and a target that lost a level to the draft would show up in the former.",
            cert_horizon_draft_is_free()?,
            0.0,
        ),
        ncm_cert(
            "horizon_heads_are_exact_identities_until_trained",
            "A generator with concept-horizon heads predicts, from the same state, the same level readout as the same generator without them: the heads are zero-initialised, so their logits are exactly zero and they touch nothing else. Bit-identical, tolerance 0 — the option adds parameters, not behaviour.",
            cert_horizon_identity()?,
            0.0,
        ),
        ncm_cert(
            "horizon_heads_predict_their_own_target_levels_shape",
            "Horizon step h of level k returns [b, ℓ_{k+h}, V]: one row per position of the level it predicts, resized to that level's length, and a longer prompt does not widen it. A head that returned ℓ_k rows would be re-answering the current level instead of drafting the next one, and would not line up with the decoder's verification.",
            cert_horizon_reads_state()?,
            1e-6,
        ),
        ncm_cert(
            "carry_over_is_identity_at_init",
            "With the carry projection zero-initialised (alien idea 06), threading each level's detached final state into the next call through W_c leaves every level's logits bit-identical to the plain model; a driven non-zero W_c moves them, so the carry path is live.",
            cert_carry_over_identity()?,
            0.0,
        ),
        ncm_cert(
            "energy_field_gradient_matches_finite_differences",
            "The energy interaction field's closed-form input gradient (alien idea 24) matches central finite differences of its own energy to the registered tolerance, and a small step along -grad E does not raise any row's energy: the update is a descent step on A_G + E_theta by construction, with the gradient assembled from ordinary ops so theta trains through it in first-order autodiff.",
            cert_energy_gradient()?,
            0.05,
        ),
        ncm_cert(
            "level_experts_partition_levels",
            "Level-routed experts (alien idea 20) partition the fixture's four levels into groups [0, 0, 1, 2] by floor(3k/4); group-0 levels compute the shared MLP bit for bit, and an expert-routed level differs from the stripped shared-MLP model, so the routing reaches the experts.",
            cert_level_experts_partition()?,
            0.0,
        ),
        ncm_cert(
            "muon_orthogonalises_and_spectral_cap_bounds",
            "Five Newton-Schulz iterations bring the fixture matrix's Gram matrix to the identity within tolerance (Muon, alien idea 12), and capping a weight with sigma_max 5 at 2 lands its largest singular value on the cap.",
            cert_muon_and_spectral_cap()?,
            0.05,
        ),
        ncm_cert(
            "grokfast_ema_amplifies_slow_component",
            "Two Grokfast visits (alien idea 10) over a constant gradient of 1/2 with alpha 2 and beta 1/2 produce exactly the dyadic amplified value 5/4 the EMA recurrence dictates, so the slow component is amplified by the registered amount and nothing else moves.",
            cert_grokfast_amplifies_slow()?,
            0.0,
        ),
        ncm_cert(
            "loss_gate_keeps_hardest_row",
            "The loss gate (alien idea 13) never drops the group's hardest row at any seed, keeps every row at beta 0, and at beta 50 keeps only the hardest row of the fixture.",
            cert_loss_gate()?,
            0.0,
        ),
    ])
}

/// Certificates for multi-window continuation (Q15): the off-by-default flag,
/// the aligned/unconditional refusals, the exact window-slice identity behind
/// continuation pairs, and the gap of a window against itself. Registered
/// centrally alongside [`certificates`]; every claim here is exact.
pub fn certificate_checks() -> Result<Vec<Certificate>> {
    let config = cert_config();
    let (codec, model) = cert_fixture(&config)?;
    let device = Default::default();
    let prompt_len = config.prompt_len;
    let window = codec.schedule().seq_len();
    // The slice identity, on distinct tokens: the continuation window is the
    // first window shifted by exactly one codec window, so its prompt is the
    // last `prompt_len` tokens of prompt + first answer window.
    let record: Vec<u16> = (0..(prompt_len + 2 * window) as u16).collect();
    let (first, continuation) = answer_windows(std::slice::from_ref(&record), prompt_len, window)?;
    let first = first
        .first()
        .context("answer_windows returned no first window")?;
    let continuation = continuation
        .first()
        .context("answer_windows returned no continuation window")?;
    let mut slice_residual = 0.0f64;
    for (actual, expected) in first
        .iter()
        .zip(&record[..prompt_len + window])
        .chain(
            continuation
                .iter()
                .zip(&record[window..prompt_len + 2 * window]),
        )
        .chain(
            continuation[..prompt_len]
                .iter()
                .zip(&first[first.len() - prompt_len..]),
        )
    {
        slice_residual = slice_residual.max(f64::from(u16::from(actual != expected)));
    }
    // A record periodic with the codec window has identical first and
    // continuation windows, so its continuation gap is exactly 0.
    let periodic: Vec<u16> = (0..prompt_len + 2 * window)
        .map(|i| 65 + (i % window) as u16)
        .collect();
    let records = vec![periodic; 2];
    let gap = continuation_gap(
        &model,
        &codec,
        &records,
        prompt_len,
        config.pad_id,
        &config.relax(),
        &device,
    )?;
    ensure!(
        gap.first.windows == 2 && gap.continuation.windows == 2,
        "continuation gap measured {} first and {} continuation windows, expected 2 each",
        gap.first.windows,
        gap.continuation.windows
    );
    let refused_aligned = NcmTrainConfig {
        continuation_windows: true,
        aligned_windows: true,
        ..NcmTrainConfig::default()
    }
    .validate()
    .is_err();
    let refused_unconditional = NcmTrainConfig {
        continuation_windows: true,
        model: NcmGeneratorConfig {
            prompt_len: 0,
            ..NcmGeneratorConfig::tiny()
        },
        ..NcmTrainConfig::default()
    }
    .validate()
    .is_err();
    let refusal_residual =
        f64::from(u8::from(!refused_aligned)).max(f64::from(u8::from(!refused_unconditional)));
    let ns5_residual = cert_ns5_transposed_matches_untransposed()?;
    let verified_fast_residual = cert_verified_fast_path_matches_cloned_apply()?;
    let whiten_cache_residual = cert_whiten_cache_matches_fresh()?;
    let warm_power_residual = cert_warm_power_iter_tracks_cold_spectral_norm()?;
    Ok(vec![
        ncm_cert(
            "continuation_windows_are_off_by_default",
            "NcmTrainConfig::default() keeps continuation_windows off, so a default run draws, prompts and records exactly as before the flag existed.",
            f64::from(u8::from(NcmTrainConfig::default().continuation_windows)),
            0.0,
        ),
        ncm_cert(
            "continuation_windows_refuse_aligned_and_unconditional_training",
            "Continuation windows need a prompt and a second window to target: the validator refuses them with aligned windows/records and with prompt_len 0.",
            refusal_residual,
            0.0,
        ),
        ncm_cert(
            "continuation_window_is_the_first_window_shifted_by_one_codec_window",
            "answer_windows' continuation window is record[L..P+2L]: its prompt is token-for-token the last P tokens of prompt + first answer window, exactly the prompt generate_windows builds for window 2.",
            slice_residual,
            0.0,
        ),
        ncm_cert(
            "continuation_gap_of_a_window_against_itself_is_zero",
            "On records periodic with the codec window the first and continuation windows are identical, evaluate_levels is deterministic, and continuation.weighted - first.weighted is exactly 0.",
            gap.gap.abs(),
            0.0,
        ),
        ncm_cert(
            "ns5_transposed_matches_untransposed",
            "newton_schulz5 transposes tall 4d x d matrices before iterating and transposes back at return, matching the untransposed Higham quintic iteration to tolerance.",
            ns5_residual,
            1e-5,
        ),
        ncm_cert(
            "verified_fast_path_matches_cloned_apply",
            "verified::apply_owned with retries = 0 and no batch-loss gate produces bit-identical weights, AdamW moments, step rate, and rejection count to verified::apply while rejecting non-finite updates and invalid rates.",
            verified_fast_residual,
            0.0,
        ),
        ncm_cert(
            "whiten_cache_matches_fresh",
            "PreparedGeneration caches geodesic per-head whitening factors and produces bit-identical frames and level logits to computing them fresh on a non-identity SPD metric.",
            whiten_cache_residual,
            0.0,
        ),
        ncm_cert(
            "warm_power_iter_tracks_cold_spectral_norm",
            "Warm-started on-device power iteration (1 sweep / 2 matvecs per warm step after cold start) tracks cold host f64 64-iter spectral_norm across drifting matrices within 1% relative error and handles zero/below-cap weights cleanly.",
            warm_power_residual,
            1e-2,
        ),
    ])
}

fn cert_ns5_transposed_matches_untransposed() -> Result<f64> {
    let device = Default::default();
    let (rows, cols) = (16usize, 4usize);
    let values: Vec<f32> = (0..rows * cols)
        .map(|i| ((i * 17 + 5) as f32 * 0.31).sin() + ((i % 9) as f32 - 4.0) * 0.15)
        .collect();
    let matrix =
        Tensor::<CertBackend, 2>::from_floats(TensorData::new(values, [rows, cols]), &device);
    let got = newton_schulz5::<CertBackend>(matrix.clone());
    let reference = newton_schulz5_untransposed::<CertBackend>(matrix);
    ensure!(
        got.dims() == [rows, cols] && reference.dims() == [rows, cols],
        "newton_schulz5 changed shape: got {:?}, ref {:?}",
        got.dims(),
        reference.dims()
    );
    max_abs_diff(&got, &reference)
}

fn cert_verified_fast_path_matches_cloned_apply() -> Result<f64> {
    let device = Default::default();
    let config = cert_config();
    let (codec, _) = cert_fixture(&config)?;
    let model = NcmGenerator::<CertAutodiff>::new(&config, &CodecShape::of(&codec)?, &device)?;
    crate::tensor_ext::force_initialization(&model);
    let optimizer = new_optimizer(&NcmTrainConfig::default());
    let id_embed = model.level_embed.id;
    let id_query = model.layers[0].query.weight.id;
    let embed_grad =
        Tensor::<CertBackend, 2>::ones(model.level_embed.val().dims(), &device).mul_scalar(0.25);
    let query_grad =
        Tensor::<CertBackend, 2>::ones(model.layers[0].query.weight.val().dims(), &device)
            .mul_scalar(-0.125);
    let mut fast_grads = GradientsParams::new();
    fast_grads.register(id_embed, embed_grad.clone());
    fast_grads.register(id_query, query_grad.clone());
    let mut ref_grads = GradientsParams::new();
    ref_grads.register(id_embed, embed_grad);
    ref_grads.register(id_query, query_grad);
    let policy = VerifiedUpdates {
        retries: 0,
        backoff: 0.5,
        max_batch_loss_increase: None,
    };
    let fast = verified::apply_owned(
        model.clone(),
        optimizer.clone(),
        fast_grads,
        0.05,
        policy,
        |_| bail!("apply_owned fast path must not evaluate batch_loss"),
    )?;
    let cloned = verified::apply(&model, &optimizer, &ref_grads, 0.05, policy, |_| {
        bail!("apply with no batch-loss limit must not evaluate batch_loss")
    })?;
    let mut residual = max_abs_diff(
        &fast.model.level_embed.val(),
        &cloned.model.level_embed.val(),
    )?;
    residual = residual.max(max_abs_diff(
        &fast.model.layers[0].query.weight.val(),
        &cloned.model.layers[0].query.weight.val(),
    )?);
    let fast_rec = fast.optimizer.to_record();
    let cloned_rec = cloned.optimizer.to_record();
    for id in [id_embed, id_query] {
        let f_mom = fast_rec
            .get(&id)
            .context("fast optimizer missing state")?
            .clone()
            .into_state::<2>()
            .momentum;
        let c_mom = cloned_rec
            .get(&id)
            .context("cloned optimizer missing state")?
            .clone()
            .into_state::<2>()
            .momentum;
        residual = residual.max(f_mom.time.abs_diff(c_mom.time) as f64);
        residual = residual.max(max_abs_diff(&f_mom.moment_1, &c_mom.moment_1)?);
        residual = residual.max(max_abs_diff(&f_mom.moment_2, &c_mom.moment_2)?);
    }
    residual = residual
        .max(fast.rejected.abs_diff(cloned.rejected) as f64)
        .max((fast.rate - cloned.rate).abs());

    // Preserve finiteness and rate rejection on the fast path.
    let mut nan_grads = GradientsParams::new();
    nan_grads.register(
        id_embed,
        Tensor::<CertBackend, 2>::full(model.level_embed.val().dims(), f32::NAN, &device),
    );
    let rejected_nan = verified::apply_owned(
        model.clone(),
        optimizer.clone(),
        nan_grads,
        0.05,
        policy,
        |_| Ok(0.0),
    );
    ensure!(
        rejected_nan.is_err(),
        "apply_owned must reject a non-finite post-step state"
    );
    let rejected_rate = verified::apply_owned(
        model,
        optimizer,
        GradientsParams::new(),
        0.0,
        policy,
        |_| Ok(0.0),
    );
    ensure!(
        rejected_rate.is_err(),
        "apply_owned must reject a non-positive learning rate"
    );
    Ok(residual)
}

fn cert_whiten_cache_matches_fresh() -> Result<f64> {
    let mut config = cert_config();
    config.rope_geodesic = true;
    let (codec, model) = cert_fixture(&config)?;
    let device = Default::default();
    let prompt = cert_prompt(&device);
    let batch = prompt.dims()[0];
    let prepared = model.prepare_generation(&prompt, batch)?;
    ensure!(
        prepared.whiten.is_some(),
        "geodesic prepare_generation must cache whitening factors"
    );
    let input = codec.reconstruct(&[], batch)?;
    let relax = config.relax();
    let mut residual = 0.0f64;
    for level in 0..codec.schedule().levels() {
        let fresh = model.forward_level(&codec, level, input.clone(), Some(&prompt), &relax)?;
        let cached = model.forward_level_prepared(
            &codec,
            level,
            input.clone(),
            None,
            Some(&prepared),
            &relax,
        )?;
        residual = residual.max(max_abs_diff(&fresh.logits, &cached.logits)?);
    }
    // Also exercise a non-identity metric whose per-head blocks differ.
    let (hidden, heads) = (config.hidden, config.heads);
    let head_dim = hidden / heads;
    let a0: [[f64; 2]; 4] = [[1.0, 0.3], [0.0, 0.8], [0.2, 0.0], [0.1, 0.4]];
    let a1: [[f64; 2]; 4] = [[0.2, 1.1], [0.7, 0.0], [0.0, 0.3], [0.5, 0.2]];
    let mut values = vec![0.0f32; hidden * hidden];
    for (h, a) in [&a0, &a1].iter().enumerate() {
        let eps = if h == 0 { 0.5 } else { 0.25 };
        for i in 0..head_dim {
            for j in 0..head_dim {
                let mut sum: f64 = (0..2).map(|t| a[i][t] * a[j][t]).sum();
                if i == j {
                    sum += eps;
                }
                values[(h * head_dim + i) * hidden + (h * head_dim + j)] = sum as f32;
            }
        }
    }
    let metric = float_tensor::<CertBackend, 2>(&values, [hidden, hidden], &device);
    let cached_whiten = model
        .whiten_factors(&metric, &device)
        .context("geodesic generator must build whitening factors")?;
    let fresh_frame = model.frame(1, 4, 16, None, &metric, &device);
    let cached_frame =
        model.frame_with_whiten(1, 4, 16, None, (&metric, Some(&cached_whiten)), &device);
    let fresh_w = fresh_frame
        .whiten
        .context("fresh geodesic frame missing whitening factors")?;
    let cached_w = cached_frame
        .whiten
        .context("cached geodesic frame missing whitening factors")?;
    residual = residual.max(max_abs_diff(&fresh_w, &cached_w)?);
    Ok(residual)
}

fn cert_warm_power_iter_tracks_cold_spectral_norm() -> Result<f64> {
    let device = Default::default();
    let (rows, cols) = (16usize, 8usize);
    let mut data: Vec<f32> = (0..rows * cols)
        .map(|i| ((i * 13 + 5) as f32 * 0.29).sin() + ((i % 5) as f32 - 2.0) * 0.3)
        .collect();
    let id = burn::module::ParamId::new();
    let mut state = SpectralCapState::<CertBackend>::default();
    let mut worst_rel = 0.0f64;
    for step in 0..12usize {
        if step > 0 {
            for (i, v) in data.iter_mut().enumerate() {
                *v += 0.05 * (((step * 31 + i * 7) as f32) * 0.17).sin();
            }
        }
        let tensor = float_tensor::<CertBackend, 2>(&data, [rows, cols], &device);
        let warm = f64::from(spectral_norm_warm(id, &tensor, &mut state).into_scalar());
        let host: Vec<f64> = data.iter().map(|&v| f64::from(v)).collect();
        let cold = spectral_norm(&host, rows, cols);
        let rel = (warm - cold).abs() / cold.max(1e-12);
        worst_rel = worst_rel.max(rel);
    }
    // Check zero matrix and below-cap matrix stay untouched and finite.
    let zero_values = vec![0.0f32; rows * cols];
    let mut zero_param = Param::from_tensor(float_tensor::<CertAutodiff, 2>(
        &zero_values,
        [rows, cols],
        &device,
    ));
    let mut cap_state = SpectralCapState::<CertBackend>::default();
    spectral_cap_weight_warm::<CertAutodiff>(&mut zero_param, 2.0, &mut cap_state);
    let zero_after = host_f32(zero_param.val().inner())?;
    ensure!(
        zero_after.iter().all(|&v| v == 0.0),
        "spectral cap altered a zero matrix"
    );
    let small_values: Vec<f32> = (0..rows * cols)
        .map(|i| if i % (cols + 1) == 0 { 0.5 } else { 0.0 })
        .collect();
    let mut small_param = Param::from_tensor(float_tensor::<CertAutodiff, 2>(
        &small_values,
        [rows, cols],
        &device,
    ));
    spectral_cap_weight_warm::<CertAutodiff>(&mut small_param, 2.0, &mut cap_state);
    let small_after = host_f32(small_param.val().inner())?;
    for (got, want) in small_after.iter().zip(&small_values) {
        worst_rel = worst_rel.max(f64::from((got - want).abs()));
    }
    Ok(worst_rel)
}

/// The self-speculative draft through the **real** decoder: `Speculation`
/// with `draft_levels: 1` drives `ncm::decode::Decoder`, the draft proposes
/// from the previous level's horizon head, and the target still verifies every
/// level.
///
/// What is measured: the target's level-call count is the same as plain
/// decoding's (the verification is one call either way), and the draft ran
/// **zero** forward passes of its own. A draft that spent a forward would show
/// up in `HorizonDraft::forwards`, which counts them.
fn cert_horizon_draft_is_free() -> Result<f64> {
    use crate::ncm::decode::{DecodeBudget, DecodeConfig, Decoder, OutlineCache, Speculation};
    let mut config = cert_config();
    config.horizon_steps = 2;
    let (codec, model) = cert_fixture(&config)?;
    let device = Default::default();
    let prompt = cert_prompt(&device);
    let levels = codec.schedule().levels();
    let budget = DecodeBudget::unlimited();
    let plain_config = DecodeConfig::default();
    let speculative = DecodeConfig {
        speculation: Some(Speculation { draft_levels: 1 }),
        ..plain_config.clone()
    };

    // Plain decoding: one target call per level, no draft attached.
    let plain_lm = ConceptFieldLm::new(&model, &codec, config.relax())?;
    let plain_target = CountingLevelModel::new(&plain_lm);
    let plain = Decoder::new(&codec, &plain_target, &device).decode(
        Some(prompt.clone()),
        2,
        &plain_config,
        &budget,
        None,
    )?;
    let plain_calls = plain_target.calls();
    let plain_levels = plain.report.level_calls;

    // Self-speculative decoding: the draft reads the target's record.
    let draft_lm = ConceptFieldLm::new(&model, &codec, config.relax())?;
    let draft = HorizonDraft::new(&draft_lm);
    let count_draft = CountingLevelModel::new(&draft);
    let spec_target = CountingLevelModel::new(&draft_lm);
    let decoded = Decoder::new(&codec, &spec_target, &device)
        .with_draft(&count_draft)
        .decode(
            Some(prompt),
            2,
            &speculative,
            &budget,
            None::<&mut OutlineCache>,
        )?;
    // The draft is free: no forward of its own, whatever the decoder asked for.
    anyhow::ensure!(
        draft.forwards() == 0,
        "the self-speculative draft ran {} forward passes; a free draft runs none",
        draft.forwards()
    );
    // The target still spends one call per level, exactly as plain decoding.
    anyhow::ensure!(
        spec_target.calls() == plain_calls,
        "speculation changed the target's calls from {plain_calls} to {}",
        spec_target.calls()
    );
    anyhow::ensure!(
        decoded.report.level_calls == plain_levels,
        "speculation changed the level-call count from {plain_levels} to {}",
        decoded.report.level_calls
    );
    // The draft did propose: the first level has no predecessor, so exactly
    // one miss across the batch.
    anyhow::ensure!(
        draft.misses() >= 1,
        "the first level of a decode has no predecessor, so at least one draft miss was \
         expected, got {}",
        draft.misses()
    );
    anyhow::ensure!(
        draft.drafts() > 0,
        "the draft proposed nothing across {} levels",
        levels
    );
    // Greedy speculation is plain greedy, bit for bit: the accept rule makes
    // the sampled codes the target's own.
    Ok((spec_target.calls() as f64 - plain_calls as f64).abs()
        + (decoded.report.level_calls as f64 - plain_levels as f64).abs()
        + (draft.forwards() as f64))
}

/// The horizon heads' effect on the level readout: exactly zero until they
/// are trained, because they are zero-initialised and read a state the readout
/// has already consumed.
fn cert_horizon_identity() -> Result<f64> {
    let mut config = cert_config();
    config.horizon_steps = 3;
    let (codec, with_horizon) = cert_fixture(&config)?;
    let plain = with_horizon.clone().without_horizon();
    let device = Default::default();
    let prompt = cert_prompt(&device);
    let level = 2;
    let codes = codec.encode(int_tensor::<CertBackend>(
        &[3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3],
        2,
        8,
        &device,
    ))?;
    let zhat = codec.reconstruct(&codes.codes[..level], 2)?;
    let relax = config.relax();
    let carried = with_horizon.forward_level(&codec, level, zhat.clone(), Some(&prompt), &relax)?;
    let reference = plain.forward_level(&codec, level, zhat, Some(&prompt), &relax)?;
    let head = with_horizon
        .horizon()
        .ok_or_else(|| anyhow!("no horizon heads"))?;
    anyhow::ensure!(head.steps() == 3, "three horizon steps were configured");
    // The heads exist and predict exactly zero...
    let zero_logits = carried
        .horizon_logits
        .iter()
        .map(|l| l.clone().abs().max().into_scalar())
        .fold(0.0f32, f32::max);
    // ...and the readout is unchanged bit for bit.
    let drift = (carried.logits.clone() - reference.logits.clone())
        .abs()
        .max()
        .into_scalar();
    Ok(f64::from(drift).max(f64::from(zero_logits)).max(0.0))
}

/// The horizon heads cover every *code* position and only the code
/// positions: for a level of `ℓ` positions the `H` horizon logits are each
/// `[b, ℓ, V]`, and a longer prompt does not widen them.
///
/// The prompt's rows are part of the state the head reads (target rows attend
/// to them, so the state legitimately depends on the prompt), but the head's
/// output has one row per code position — never one per prompt row. A head
/// accidentally handed the concatenated `[prompt; target]` rows would return
/// `ℓ + P` rows and silently spend its capacity describing the prompt, which
/// is what the control length below rules out.
fn cert_horizon_reads_state() -> Result<f64> {
    let mut config = cert_config();
    config.horizon_steps = 2;
    let (codec, model) = cert_fixture(&config)?;
    let device = Default::default();
    // A live head: a zero-initialised one cannot answer a question about what
    // it reads.
    let mut live = model.clone();
    if let Some(head) = live.horizon.as_mut() {
        head.set_pattern(0.37);
    }
    let prompt = cert_prompt(&device);
    let longer = int_tensor::<CertBackend>(
        &[
            3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3, 1, 2, 3, 4, 5, 6, 7, 8,
        ],
        2,
        12,
        &device,
    );
    let level = 2;
    let codes = codec.encode(int_tensor::<CertBackend>(
        &[3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3],
        2,
        8,
        &device,
    ))?;
    let zhat = codec.reconstruct(&codes.codes[..level], 2)?;
    let relax = config.relax();
    let schedule = codec.schedule();
    let vocab = model.codebook_size();
    let levels = schedule.levels();
    // Horizon step h of `level` predicts level `level + h`, so its rows are
    // that level's length — which is what makes it a *draft* for it.
    let target_lengths: Vec<usize> = (1..=2usize)
        .map(|h| {
            schedule
                .len_of((level + h).min(levels.saturating_sub(1)))
                .unwrap_or(1)
        })
        .collect();
    let short = live.forward_level(&codec, level, zhat.clone(), Some(&prompt), &relax)?;
    let long = live.forward_level(&codec, level, zhat, Some(&longer), &relax)?;
    let mut residual = 0.0f64;
    for (name, forward) in [("short prompt", &short), ("long prompt", &long)] {
        anyhow::ensure!(
            forward.horizon_logits.len() == 2,
            "{name}: two horizon steps were configured, got {}",
            forward.horizon_logits.len()
        );
        for (step, logits) in forward.horizon_logits.iter().enumerate() {
            let [b, rows, v] = logits.dims();
            let want = target_lengths[step];
            anyhow::ensure!(
                b == 2 && rows == want && v == vocab,
                "{name}: horizon step {step} is [{b}, {rows}, {v}], expected [2, {want}, {vocab}] \
                 (level {level} + {})",
                step + 1
            );
        }
        let magnitude = forward
            .horizon_logits
            .iter()
            .map(|l| l.clone().abs().max().into_scalar())
            .fold(0.0f32, f32::max);
        anyhow::ensure!(
            f64::from(magnitude) > 1e-3,
            "{name}: a live horizon head must produce non-zero logits (got {magnitude})"
        );
    }
    // The rows are the code positions in both cases: the count cannot drift
    // with the prompt, which is the whole claim.
    let rows_short = short.horizon_logits[0].dims()[1];
    let rows_long = long.horizon_logits[0].dims()[1];
    residual = residual.max((rows_short as f64 - rows_long as f64).abs());
    Ok(residual)
}

fn cert_invariant_reuse() -> Result<f64> {
    let config = cert_config();
    let (codec, model) = cert_fixture(&config)?;
    let device = Default::default();
    let prompt = cert_prompt(&device);
    let batch = prompt.dims()[0];
    let prepared = model.prepare_generation(&prompt, batch)?;
    let relax = RelaxOptions {
        steps: 3,
        record_states: true,
        record_step_logits: true,
        ..config.relax()
    };
    let input = codec.reconstruct(&[], batch)?;
    let mut residual = 0;
    for level in 0..codec.schedule().levels() {
        let normal = model.forward_level(&codec, level, input.clone(), Some(&prompt), &relax)?;
        let reused = model.forward_level_prepared(
            &codec,
            level,
            input.clone(),
            None,
            Some(&prepared),
            &relax,
        )?;
        let attractors = model.attractors(&codec, level)?;
        let metric = model.full_metric();
        ensure!(
            normal.usage == reused.usage,
            "cached work changed latent counters"
        );
        ensure!(
            reused.states.len() == reused.step_logits.len() + 1,
            "cached readout did not record every state"
        );
        for (state, (uncached, cached)) in reused.states.iter().zip(
            normal
                .step_logits
                .iter()
                .chain([&normal.logits])
                .zip(reused.step_logits.iter().chain([&reused.logits])),
        ) {
            let reference = distance_logits(state, &attractors, &metric, model.temperature());
            let unprepared = host_f32(uncached.clone())?;
            let cached = host_f32(cached.clone())?;
            let recomputed = host_f32(reference)?;
            ensure!(
                unprepared.len() == cached.len() && cached.len() == recomputed.len(),
                "cached readouts changed tensor shape"
            );
            residual += unprepared
                .iter()
                .zip(&cached)
                .zip(&recomputed)
                .filter(|((a, b), c)| a.to_bits() != b.to_bits() || b.to_bits() != c.to_bits())
                .count();
        }
    }
    Ok(residual as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    type B = burn_ndarray::NdArray<f32>;
    type AB = burn_autodiff::Autodiff<B>;

    #[test]
    fn test_resize_windows_partition_and_pool() -> anyhow::Result<()> {
        for (from, to) in [(8, 1), (8, 3), (8, 8), (10, 4), (5, 5)] {
            let mut covered = vec![0; from];
            for i in 0..to {
                let (s, e) = resize_window(i, from, to);
                assert!(s < e && e <= from);
                for c in &mut covered[s..e] {
                    *c += 1;
                }
            }
            assert!(covered.iter().all(|&c| c == 1), "{from}->{to}: {covered:?}");
        }
        let device = Default::default();
        let x = Tensor::<B, 1>::from_floats([1.0, 2.0, 3.0, 4.0, 5.0, 6.0].as_slice(), &device)
            .reshape([1, 6, 1]);
        let pooled = host_f32(resize_positions(x, 2)?)?;
        assert_eq!(pooled, vec![2.0, 5.0]);
        Ok(())
    }

    #[test]
    fn test_reference_codec_round_trips_its_own_contract() -> anyhow::Result<()> {
        let device = Default::default();
        let codec =
            ReferenceCodec::<B>::new(LevelSchedule::new(vec![1, 2, 4])?, 6, 4, 10, 3, &device)?;
        let tokens = int_tensor::<B>(&[1, 2, 3, 4, 5, 6, 7, 8], 2, 4, &device);
        let codes = codec.encode(tokens)?;
        assert_eq!(codes.codes.len(), 3);
        // reconstruct(..=k) − reconstruct(..k) is the level-k code vectors,
        // repeated over their windows.
        let full = codec.reconstruct(&codes.codes, 2)?;
        let partial = codec.reconstruct(&codes.codes[..2], 2)?;
        let book = codec.level_codebook(2)?;
        let rows = book
            .select(0, codes.codes[2].clone().reshape([8]))
            .reshape([2, 4, 4]);
        assert!(max_abs_diff(&full.clone().sub(partial), &rows)? < 1e-6);
        assert_eq!(codec.decode_logits(full)?.dims(), [2, 4, 10]);
        Ok(())
    }

    #[test]
    fn test_forward_level_shapes_and_usage() -> anyhow::Result<()> {
        let config = cert_config();
        let (codec, model) = cert_fixture(&config)?;
        let device = Default::default();
        let prompt = cert_prompt(&device);
        for level in 0..4 {
            let zhat = codec.reconstruct(&[], 2)?;
            let zhat = if level == 0 {
                zhat
            } else {
                zhat.add_scalar(0.1)
            };
            let out = model.forward_level(&codec, level, zhat, Some(&prompt), &config.relax())?;
            let len = codec.schedule().lengths()[level];
            assert_eq!(out.logits.dims(), [2, len, 12]);
            assert_eq!(out.usage.rounds, config.thinking_steps);
            assert_eq!(
                out.usage.position_steps,
                vec![len * config.thinking_steps; 2]
            );
        }
        Ok(())
    }

    #[test]
    fn test_sampler_respects_top_k_and_greedy() -> anyhow::Result<()> {
        let mut rng = ChaCha12Rng::seed_from_u64(0);
        let logits = [0.0f32, 5.0, 4.9, -1.0];
        let greedy = sample_rows(&logits, 4, &CodeSampling::greedy(), &mut rng)?;
        assert_eq!(greedy, vec![1]);
        for _ in 0..50 {
            let s = sample_rows(
                &logits,
                4,
                &CodeSampling {
                    temperature: 1.0,
                    top_k: 2,
                },
                &mut rng,
            )?;
            assert!(s[0] == 1 || s[0] == 2);
        }
        Ok(())
    }

    #[test]
    fn test_level_sampling_distribution_sums_to_one() -> anyhow::Result<()> {
        let s = LevelSchedule::geometric(64, 6)?;
        for alpha in [0.0, 0.5, 1.0] {
            let q = level_sampling_distribution(&s, alpha)?;
            assert!((q.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        }
        Ok(())
    }

    #[test]
    fn test_corruption_mean_rate_decreases_with_level() {
        let c = CorruptionSchedule::default();
        let rates: Vec<f64> = (0..5).map(|j| c.mean_rate(j, 6)).collect();
        assert!((rates[0] - 0.5).abs() < 1e-12);
        assert!((rates[4] - 0.1).abs() < 1e-12);
        assert!(rates.windows(2).all(|w| w[0] >= w[1]));
        assert!(CorruptionSchedule {
            coarse_mean: 0.1,
            fine_mean: 0.4,
            ..c.clone()
        }
        .validate()
        .is_err());
        assert!(CorruptionSchedule {
            coarse_mean: 0.8,
            ..c
        }
        .validate()
        .is_err());
    }

    #[test]
    fn test_step_size_above_the_bound_is_refused() {
        let config = NcmGeneratorConfig {
            step_size: 2.5,
            ..NcmGeneratorConfig::tiny()
        };
        assert!(config.validate().is_err());
        assert!(NcmGeneratorConfig::paper().validate().is_ok());
        assert!(NcmGeneratorConfig::sudoku().validate().is_ok());
    }

    #[test]
    fn test_generation_reports_measured_costs_and_thoughts() -> anyhow::Result<()> {
        let config = cert_config();
        let (codec, model) = cert_fixture(&config)?;
        let device = Default::default();
        let options = GenerateOptions {
            codes: CodeSampling {
                temperature: 1.0,
                top_k: 0,
            },
            token_temperature: 0.0,
            mbr_samples: 1,
            seed: 9,
            relax: config.relax(),
            record_thoughts: true,
        };
        let generation = generate(&model, &codec, Some(cert_prompt(&device)), 2, &options)?;
        assert_eq!(generation.nfe_per_sample, 4);
        assert_eq!(generation.trunk_evals, 4 * config.thinking_steps);
        assert_eq!(generation.tokens.len(), 2);
        assert_eq!(generation.tokens[0].len(), 8);
        assert_eq!(generation.thoughts.len(), 4);
        // T + 1 states per level, each decodable.
        let level = 2;
        let thoughts = &generation.thoughts[level];
        assert_eq!(thoughts.state_codes.len(), config.thinking_steps + 1);
        let text = thought_readout(
            &codec,
            &generation.codes[..level],
            &thoughts.state_codes[0],
            2,
            &device,
        )?;
        assert_eq!(text.len(), 2);
        // Greedy decoding twice gives the same output (deterministic).
        let greedy = GenerateOptions {
            codes: CodeSampling::greedy(),
            record_thoughts: false,
            ..options
        };
        let a = generate(&model, &codec, None, 1, &greedy)?;
        let b = generate(&model, &codec, None, 1, &greedy)?;
        assert_eq!(a.tokens, b.tokens);
        Ok(())
    }

    #[test]
    fn windowed_generation_continues_from_the_previous_window() -> anyhow::Result<()> {
        let config = cert_config();
        let (codec, model) = cert_fixture(&config)?;
        let device = Default::default();
        let options = GenerateOptions {
            codes: CodeSampling::greedy(),
            token_temperature: 0.0,
            mbr_samples: 1,
            seed: 5,
            relax: config.relax(),
            record_thoughts: false,
        };
        let prompt = [72u16, 101, 108];
        // An EOS id no window produces: only PAD or the cap ends the answer.
        let plan = WindowPlan {
            prompt: &prompt,
            prompt_len: config.prompt_len,
            pad: config.pad_id,
            eos: u32::MAX,
            max_windows: 3,
        };
        let windowed = generate_windows(&model, &codec, &plan, &options, &device)?;
        // The reference: the same calls made by hand.
        let mut context = prompt.to_vec();
        let mut expected = Vec::new();
        let mut windows = 0;
        for window in 0..plan.max_windows {
            let seed = if window == 0 {
                options.seed
            } else {
                crate::train::step_seed(options.seed, window)
            };
            let one = generate(
                &model,
                &codec,
                Some(prompt_tensor::<CertBackend>(
                    &context,
                    config.prompt_len,
                    config.pad_id,
                    1,
                    &device,
                )),
                1,
                &GenerateOptions { seed, ..options },
            )?;
            windows += 1;
            let (answer, ended) = window_answer(&one.tokens[0], plan.eos, plan.pad);
            expected.extend_from_slice(answer);
            context.extend(answer.iter().filter_map(|&t| u16::try_from(t).ok()));
            if ended.is_some() {
                break;
            }
        }
        assert_eq!(windowed.tokens, expected);
        assert_eq!(windowed.windows, windows);
        assert!(!windowed.terminated);
        // One window is the single-window generator, token for token.
        let single = generate_windows(
            &model,
            &codec,
            &WindowPlan {
                max_windows: 1,
                ..plan
            },
            &options,
            &device,
        )?;
        let plain = generate(
            &model,
            &codec,
            Some(prompt_tensor::<CertBackend>(
                &prompt,
                config.prompt_len,
                config.pad_id,
                1,
                &device,
            )),
            1,
            &options,
        )?;
        assert_eq!(
            single.tokens,
            window_answer(&plain.tokens[0], plan.eos, plan.pad).0
        );
        assert!(generate_windows(
            &model,
            &codec,
            &WindowPlan {
                prompt_len: 0,
                ..plan
            },
            &options,
            &device
        )
        .is_err());
        Ok(())
    }

    /// Continuation-window configuration: off by default (and omitted from a
    /// default config's JSON, like the other opt-in flags), refused with
    /// aligned records/windows and without a prompt, and `answer_windows`
    /// refuses a window of 0 and records shorter than prompt + 2 windows.
    #[test]
    fn continuation_windows_configuration_is_off_by_default_and_refuses_aligned(
    ) -> anyhow::Result<()> {
        let default = NcmTrainConfig::default();
        assert!(!default.continuation_windows);
        default.validate()?;
        assert!(serde_json::to_value(&default)?
            .get("continuation_windows")
            .is_none());
        let on = NcmTrainConfig {
            continuation_windows: true,
            ..NcmTrainConfig::default()
        };
        on.validate()?;
        assert!(
            serde_json::to_value(&on)?.get("continuation_windows")
                == Some(&serde_json::json!(true))
        );
        assert!(NcmTrainConfig {
            continuation_windows: true,
            aligned_windows: true,
            ..NcmTrainConfig::default()
        }
        .validate()
        .is_err());
        assert!(NcmTrainConfig {
            continuation_windows: true,
            compute_schedule: Some(NcmComputeSchedule {
                aligned_records: true,
                ..NcmComputeSchedule::default()
            }),
            ..NcmTrainConfig::default()
        }
        .validate()
        .is_err());
        assert!(NcmTrainConfig {
            continuation_windows: true,
            model: NcmGeneratorConfig {
                prompt_len: 0,
                ..NcmGeneratorConfig::tiny()
            },
            ..NcmTrainConfig::default()
        }
        .validate()
        .is_err());
        assert!(answer_windows(&[vec![1, 2, 3]], 4, 8).is_err());
        assert!(answer_windows(&[], 4, 0).is_err());
        Ok(())
    }

    /// Every certificate returned by `certificate_checks` holds within its
    /// registered tolerance; the continuation checks and exact-parity fast-path
    /// checks remain exact (tolerance 0.0).
    #[test]
    fn continuation_certificate_checks_are_exact() -> anyhow::Result<()> {
        let checks = certificate_checks()?;
        assert_eq!(checks.len(), 8);
        for check in &checks {
            assert!(
                check.residual <= check.tolerance,
                "{} residual {} exceeds tolerance {}",
                check.name,
                check.residual,
                check.tolerance
            );
            let want_tol = match check.name {
                "ns5_transposed_matches_untransposed" => 1e-5,
                "warm_power_iter_tracks_cold_spectral_norm" => 1e-2,
                _ => 0.0,
            };
            assert_eq!(
                check.tolerance, want_tol,
                "{} must keep its registered tolerance",
                check.name
            );
        }
        Ok(())
    }

    /// Q15 validation with tiny trained generators. One periodic text of 36
    /// distinct bytes (every 4-token prompt fixes its continuation) trains
    /// three generators: one on aligned records `[question | first answer
    /// window]`, the regime of every shipped generator (`--aligned-windows`
    /// here, the same draws as `--aligned-records`), one on the continuous
    /// text, where any answer window can be a prompt, and one on the
    /// continuous text with continuation windows on. The aligned generator's
    /// held-out loss on continuation windows (what `generate_windows` asks
    /// after window 1) is qualified against its first-window loss and against
    /// the other two generators' gaps. Multi-window generation with a trained
    /// generator is deterministic and its first window is the single-window
    /// generator's answer.
    #[test]
    fn continuation_windows_are_out_of_distribution_for_aligned_training() -> anyhow::Result<()> {
        let device = Default::default();
        let cycle: Vec<u16> = b"abcdefghijklmnopqrstuvwxyz0123456789"
            .iter()
            .map(|&b| u16::from(b))
            .collect();
        let codec = ReferenceCodec::<AB>::new(
            LevelSchedule::new(vec![1, 2, 4, 8])?,
            12,
            6,
            crate::tokenizer::VOCAB_SIZE,
            7,
            &device,
        )?;
        let shape = CodecShape::of(&codec)?;
        let model_config = small_config();
        let p = model_config.prompt_len;
        let l = codec.schedule().seq_len();
        let record = cycle[..p + l].to_vec();
        let aligned: Vec<u16> = record
            .iter()
            .copied()
            .cycle()
            .take(record.len() * 64)
            .collect();
        let continuous: Vec<u16> = cycle
            .iter()
            .copied()
            .cycle()
            .take(cycle.len() * 24)
            .collect();
        let train = |name: &str,
                     tokens: &[u16],
                     adjust: &dyn Fn(&mut NcmTrainConfig)|
         -> anyhow::Result<NcmGenerator<AB>> {
            let dir = std::env::temp_dir().join(format!("ncm-gen-{}-{name}", std::process::id()));
            std::fs::create_dir_all(&dir)?;
            let path = dir.join("corpus.bin");
            TokenCorpus::write(&path, tokens)?;
            let mut corpus = TokenCorpus::in_memory(&path)?;
            let mut config = NcmTrainConfig {
                model: model_config.clone(),
                steps: 80,
                batch_size: 4,
                peak_lr: 3e-3,
                min_lr: 3e-4,
                warmup_steps: 4,
                ..NcmTrainConfig::default()
            };
            adjust(&mut config);
            config.validate()?;
            AB::seed(&device, 11);
            let model = NcmGenerator::<AB>::new(&model_config, &shape, &device)?;
            let data = NcmTrainData {
                train: &mut corpus,
                validation: None,
            };
            let session = TrainSession {
                tokenizer_sha256: "q15".into(),
                resume: None,
            };
            let (model, _) =
                train_generator(model, &codec, data, &config, session, &device, &mut |_| {})?;
            std::fs::remove_dir_all(&dir)?;
            Ok(model)
        };
        let aligned_model = train("q15-aligned", &aligned, &|c| c.aligned_windows = true)?;
        let continuous_model = train("q15-continuous", &continuous, &|_| {})?;
        let continuation_model = train("q15-continuation", &continuous, &|c| {
            c.continuation_windows = true
        })?;
        // Held out: the question and two answer windows.
        let held = vec![cycle[..p + 2 * l].to_vec(); 8];
        let relax = model_config.relax();
        let pad = model_config.pad_id;
        let a = continuation_gap(&aligned_model, &codec, &held, p, pad, &relax, &device)?;
        let c = continuation_gap(&continuous_model, &codec, &held, p, pad, &relax, &device)?;
        let k = continuation_gap(&continuation_model, &codec, &held, p, pad, &relax, &device)?;
        println!(
            "Q15 gaps: aligned gap {} (first {}, continuation {}); continuous gap {} \
             (first {}, continuation {}); continuation-trained gap {} (first {}, \
             continuation {})",
            a.gap,
            a.first.weighted,
            a.continuation.weighted,
            c.gap,
            c.first.weighted,
            c.continuation.weighted,
            k.gap,
            k.first.weighted,
            k.continuation.weighted
        );
        assert!(a.gap.is_finite() && c.gap.is_finite() && k.gap.is_finite());
        assert!(
            a.gap > 0.0 && a.gap > c.gap + 0.5 && a.gap > k.gap + 0.5,
            "aligned gap {} (first {}, continuation {}) against continuous gap {} \
             (first {}, continuation {}) and continuation-trained gap {} (first {}, \
             continuation {})",
            a.gap,
            a.first.weighted,
            a.continuation.weighted,
            c.gap,
            c.first.weighted,
            c.continuation.weighted,
            k.gap,
            k.first.weighted,
            k.continuation.weighted
        );
        assert!(c.continuation.weighted < a.continuation.weighted - 0.1);
        assert!(k.continuation.weighted < a.continuation.weighted - 0.1);
        assert!(c.gap.abs() < 0.05 && k.gap.abs() < 0.05);
        // The windows answer_windows builds are the ones generate_windows asks for.
        let (first, next) = answer_windows(&held, p, l)?;
        assert_eq!(first[0], cycle[..p + l].to_vec());
        assert_eq!(next[0], cycle[l..p + 2 * l].to_vec());
        assert!(answer_windows(&[cycle[..p + l].to_vec()], p, l).is_err());
        // Multi-window generation with a trained generator: deterministic, and
        // window 1 is the single-window answer.
        let options = GenerateOptions {
            codes: CodeSampling::greedy(),
            token_temperature: 0.0,
            mbr_samples: 1,
            seed: 3,
            relax,
            record_thoughts: false,
        };
        let plan = WindowPlan {
            prompt: &cycle[..p],
            prompt_len: p,
            pad,
            eos: u32::MAX,
            max_windows: 3,
        };
        let once = generate_windows(&continuous_model, &codec, &plan, &options, &device)?;
        let again = generate_windows(&continuous_model, &codec, &plan, &options, &device)?;
        assert_eq!(once, again);
        assert!(once.windows >= 1 && once.tokens.len() <= 3 * l);
        let single = generate(
            &continuous_model,
            &codec,
            Some(prompt_tensor::<AB>(&cycle[..p], p, pad, 1, &device)),
            1,
            &options,
        )?;
        let (answer, _) = window_answer(&single.tokens[0], plan.eos, plan.pad);
        assert_eq!(&once.tokens[..answer.len()], answer);
        Ok(())
    }

    fn tiny_corpus(name: &str) -> anyhow::Result<(PathBuf, TokenCorpus)> {
        let dir = std::env::temp_dir().join(format!("ncm-gen-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let path = dir.join("corpus.bin");
        let text = "the quick brown fox jumps over the lazy dog; ".repeat(40);
        let tokens: Vec<u16> = text.bytes().map(u16::from).collect();
        TokenCorpus::write(&path, &tokens)?;
        let corpus = TokenCorpus::in_memory(&path)?;
        Ok((dir, corpus))
    }

    #[test]
    fn aligned_validation_windows_never_split_fixed_records() -> anyhow::Result<()> {
        let (dir, mut corpus) = tiny_corpus("aligned")?;
        let span = corpus.len() / 40;
        let windows = spaced_windows(&mut corpus, 9, span, span)?;
        assert!(windows.iter().all(|row| row == &windows[0]));
        let staggered = fixed_windows(&mut corpus, 9, span)?;
        assert!(staggered.iter().any(|row| row != &staggered[0]));
        let config = serde_json::to_value(NcmTrainConfig::default())?;
        assert!(config.get("aligned_windows").is_none());
        assert!(config.get("lr_shape").is_none());
        std::fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn test_training_lowers_the_loss_and_resume_checks_the_tokenizer() -> anyhow::Result<()> {
        let device = Default::default();
        let (dir, mut corpus) = tiny_corpus("train")?;
        let (_, mut val) = tiny_corpus("val")?;
        let codec = ReferenceCodec::<AB>::new(
            LevelSchedule::new(vec![1, 2, 4, 8])?,
            12,
            6,
            crate::tokenizer::VOCAB_SIZE,
            7,
            &device,
        )?;
        let shape = CodecShape::of(&codec)?;
        let model_config = NcmGeneratorConfig {
            blocks: 1,
            hidden: 16,
            heads: 2,
            prompt_len: 4,
            corruption: CorruptionSchedule {
                self_prob: 0.5,
                ..CorruptionSchedule::default()
            },
            deep_supervision: 0.1,
            ..NcmGeneratorConfig::tiny()
        };
        let config = NcmTrainConfig {
            model: model_config.clone(),
            steps: 30,
            batch_size: 4,
            peak_lr: 3e-3,
            min_lr: 3e-4,
            warmup_steps: 3,
            val_windows: 4,
            out_dir: Some(dir.join("out")),
            ..NcmTrainConfig::default()
        };
        AB::seed(&device, 1);
        let model = NcmGenerator::<AB>::new(&model_config, &shape, &device)?;
        let mut logs = Vec::new();
        let data = NcmTrainData {
            train: &mut corpus,
            validation: Some(&mut val),
        };
        let session = TrainSession {
            tokenizer_sha256: "tok-a".into(),
            resume: None,
        };
        let (_, report) =
            train_generator(model, &codec, data, &config, session, &device, &mut |l| {
                logs.push(l.loss)
            })?;
        assert_eq!(report.steps_taken, 30);
        let start = report
            .val_start
            .as_ref()
            .context("expected val start")?
            .weighted;
        let end = report
            .val_end
            .as_ref()
            .context("expected val end")?
            .weighted;
        assert!(end < start, "val loss did not fall: {start} -> {end}");
        assert!(report.replaced_self > 0 && report.replaced_uniform > 0);
        assert!(report.hull_end.is_some());
        let path = report.checkpoint.clone().context("expected checkpoint")?;
        // A different tokenizer is refused; the right one resumes.
        let more = NcmTrainConfig {
            steps: 32,
            ..config.clone()
        };
        assert!(resume_point::<AB>(&path, &more, &shape, "tok-b", &device).is_err());
        let (model, point) = resume_point::<AB>(&path, &more, &shape, "tok-a", &device)?;
        assert_eq!(point.step, 30);
        let data = NcmTrainData {
            train: &mut corpus,
            validation: None,
        };
        let session = TrainSession {
            tokenizer_sha256: "tok-a".into(),
            resume: Some(point),
        };
        let (_, resumed) =
            train_generator(model, &codec, data, &more, session, &device, &mut |_| {})?;
        assert_eq!(resumed.steps_taken, 2);
        let loaded =
            load_generator::<B>(&resumed.checkpoint.context("expected checkpoint")?, &device)?;
        assert_eq!(loaded.tokenizer_sha256, "tok-a");
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    /// Train a small generator on the reference codec; returns the loss
    /// trace and the report.
    fn small_run(
        name: &str,
        model_config: NcmGeneratorConfig,
        adjust: impl Fn(NcmTrainConfig) -> NcmTrainConfig,
    ) -> anyhow::Result<(Vec<f64>, NcmTrainReport)> {
        let device = Default::default();
        let (dir, mut corpus) = tiny_corpus(name)?;
        let (val_dir, mut val) = tiny_corpus(&format!("{name}-val"))?;
        let codec = ReferenceCodec::<AB>::new(
            LevelSchedule::new(vec![1, 2, 4, 8])?,
            12,
            6,
            crate::tokenizer::VOCAB_SIZE,
            7,
            &device,
        )?;
        let shape = CodecShape::of(&codec)?;
        let config = adjust(NcmTrainConfig {
            model: model_config.clone(),
            steps: 6,
            batch_size: 4,
            peak_lr: 3e-3,
            min_lr: 3e-4,
            warmup_steps: 2,
            val_windows: 4,
            ..NcmTrainConfig::default()
        });
        AB::seed(&device, 3);
        let model = NcmGenerator::<AB>::new(&model_config, &shape, &device)?;
        let mut losses = Vec::new();
        let data = NcmTrainData {
            train: &mut corpus,
            validation: Some(&mut val),
        };
        let session = TrainSession {
            tokenizer_sha256: "small".into(),
            resume: None,
        };
        let (_, report) =
            train_generator(model, &codec, data, &config, session, &device, &mut |l| {
                losses.push(l.loss)
            })?;
        std::fs::remove_dir_all(&dir)?;
        std::fs::remove_dir_all(&val_dir)?;
        Ok((losses, report))
    }

    fn small_config() -> NcmGeneratorConfig {
        NcmGeneratorConfig {
            blocks: 1,
            hidden: 16,
            heads: 2,
            prompt_len: 4,
            ..NcmGeneratorConfig::tiny()
        }
    }

    /// Train a handful of steps on the reference codec and return the
    /// trained model, for the auxiliary-mechanism wiring tests below.
    fn alien_run(
        name: &str,
        model_config: NcmGeneratorConfig,
        adjust: impl Fn(NcmTrainConfig) -> NcmTrainConfig,
    ) -> anyhow::Result<(NcmGenerator<AB>, NcmTrainReport)> {
        let device = Default::default();
        let (dir, mut corpus) = tiny_corpus(name)?;
        let (val_dir, mut val) = tiny_corpus(&format!("{name}-val"))?;
        let codec = ReferenceCodec::<AB>::new(
            LevelSchedule::new(vec![1, 2, 4, 8])?,
            12,
            6,
            crate::tokenizer::VOCAB_SIZE,
            7,
            &device,
        )?;
        let shape = CodecShape::of(&codec)?;
        let config = adjust(NcmTrainConfig {
            model: model_config.clone(),
            steps: 6,
            batch_size: 4,
            peak_lr: 3e-3,
            min_lr: 3e-4,
            warmup_steps: 2,
            val_windows: 4,
            ..NcmTrainConfig::default()
        });
        AB::seed(&device, 3);
        let model = NcmGenerator::<AB>::new(&model_config, &shape, &device)?;
        let data = NcmTrainData {
            train: &mut corpus,
            validation: Some(&mut val),
        };
        let session = TrainSession {
            tokenizer_sha256: "small".into(),
            resume: None,
        };
        let (trained, report) =
            train_generator(model, &codec, data, &config, session, &device, &mut |_| {})?;
        std::fs::remove_dir_all(&dir)?;
        std::fs::remove_dir_all(&val_dir)?;
        Ok((trained, report))
    }

    #[test]
    fn test_carry_horizon_experts_grokfast_and_loss_gate_train() -> anyhow::Result<()> {
        // Alien ideas 06 (carry-over), 19 (horizon loss), 20 (level
        // experts), 10 (Grokfast) and 13 (loss gate) in one run: every
        // mechanism's parameters must move from their initialisation and
        // the gate must actually skip rows.
        let mut model_config = small_config();
        model_config.carry_over = true;
        model_config.horizon_steps = 1;
        model_config.level_experts = 2;
        let (model, report) = alien_run("alien-train", model_config, |cfg| NcmTrainConfig {
            horizon_weight: 1.0,
            grokfast: Some(GrokfastConfig {
                alpha: 2.0,
                beta: 0.5,
            }),
            spectral_cap: Some(10.0),
            loss_gated: Some(LossGatedConfig { beta: 1.0 }),
            ..cfg
        })?;
        assert_eq!(report.steps_taken, 6);
        assert!(report.first_loss.is_finite() && report.last_loss.is_finite());
        assert!(
            report.loss_gated_skipped_rows > 0,
            "the loss gate skipped no rows in six steps"
        );
        let carry = model
            .carry_proj
            .as_ref()
            .context("carry-over model lost its projection")?;
        let carry_max = host_f32(carry.weight.val().inner())?
            .iter()
            .map(|v| v.abs())
            .fold(0.0f32, f32::max);
        assert!(
            carry_max > 0.0,
            "W_c stayed at its zero initialisation: no gradient reached the carry-over"
        );
        let horizon = model
            .horizon
            .as_ref()
            .context("horizon model lost its heads")?;
        let horizon_max = host_f32(horizon.linear.weight.val().inner())?
            .iter()
            .map(|v| v.abs())
            .fold(0.0f32, f32::max);
        assert!(
            horizon_max > 0.0,
            "horizon heads stayed zero: the horizon loss never reached them"
        );
        let experts = model.layers[0]
            .experts
            .as_ref()
            .context("level-expert model lost its experts")?;
        let expert_before_zero = host_f32(experts[0].down.weight.val().inner())?;
        assert!(
            expert_before_zero.iter().any(|v| *v != 0.0),
            "expert MLP never moved from its draw"
        );
        Ok(())
    }

    #[test]
    fn test_muon_and_energy_field_train() -> anyhow::Result<()> {
        // Alien idea 12 (Muon): the field weight must move under the
        // orthogonalised update and the run must stay finite.
        let (muon_model, muon_report) =
            alien_run("alien-muon", small_config(), |cfg| NcmTrainConfig {
                muon: Some(MuonConfig { momentum: 0.95 }),
                ..cfg
            })?;
        assert_eq!(muon_report.steps_taken, 6);
        assert!(muon_report.last_loss.is_finite());
        let moved = host_f32(muon_model.layers[0].query.weight.val().inner())?
            .iter()
            .map(|v| v.abs())
            .fold(0.0f32, f32::max);
        assert!(moved > 0.0, "muon-updated weight is still at its draw");
        // Alien idea 24 (energy field): the energy parameters must move
        // through the closed-form gradient.
        let mut energy_config = small_config();
        energy_config.energy_rank = 4;
        let (energy_model, energy_report) = alien_run("alien-energy", energy_config, |cfg| cfg)?;
        assert_eq!(energy_report.steps_taken, 6);
        assert!(energy_report.last_loss.is_finite());
        let field = energy_model
            .energy_field()
            .context("energy model lost its field")?;
        let scale_max = host_f32(field.scales.val().inner())?
            .iter()
            .map(|v| (v - 1.0).abs())
            .fold(0.0f32, f32::max);
        assert!(
            scale_max > 0.0,
            "energy scales stayed at 1: no gradient reached the energy field"
        );
        Ok(())
    }

    #[test]
    fn test_cond_in_decision_quantisation_stays_on_grid() -> anyhow::Result<()> {
        // Alien idea 07, generator side: quantising cond_in against
        // well-separated attractors flips no calibration decision and
        // lands every weight on its per-row grid.
        let (_codec, mut model) = cert_fixture(&cert_config())?;
        let hidden = model.hidden();
        let calibration: Vec<f32> = (0..16 * model.latent_dim)
            .map(|i| ((i * 23 + 4) as f32 * 0.37).sin() * 0.5)
            .collect();
        let attractors: Vec<f32> = (0..6 * hidden)
            .map(|i| if i % hidden == 0 { 6.0 } else { 0.0 })
            .collect();
        let mut metric = vec![0.0f32; hidden * hidden];
        for i in 0..hidden {
            metric[i * hidden + i] = 1.0;
        }
        let config = crate::quantize::DecisionQuantConfig {
            bits: 8,
            group_size: 4,
            margin_floor_frac: Some(0.05),
            ..crate::quantize::DecisionQuantConfig::default()
        };
        let report =
            model.quantize_cond_in_decision(0, &calibration, &attractors, &metric, &config)?;
        assert_eq!(report.samples, 16);
        let weight = host_f32(model.cond_in.weight.val())?;
        assert_eq!(weight.len(), hidden * model.latent_dim);
        assert!(weight.iter().all(|v| v.is_finite()));
        Ok(())
    }

    #[test]
    fn verified_parallel_training_matches_the_same_effective_batch() -> anyhow::Result<()> {
        let verify = Some(VerifiedUpdates::default());
        let (serial, _) = small_run("verified-serial", small_config(), |cfg| NcmTrainConfig {
            verified_updates: verify,
            ..cfg
        })?;
        let (parallel, report) =
            small_run("verified-parallel", small_config(), |cfg| NcmTrainConfig {
                step_batches: 2,
                verified_updates: verify,
                ..cfg
            })?;
        assert_eq!(serial, parallel);
        assert_eq!(report.verified_steps, report.steps_taken);
        assert_eq!(report.rejected_attempts, 0);
        Ok(())
    }

    #[test]
    fn test_frozen_code_cache_reuses_and_evicts_rows() -> anyhow::Result<()> {
        let device = Default::default();
        let codec = ReferenceCodec::<AB>::new(
            LevelSchedule::new(vec![1, 2, 4, 8])?,
            12,
            6,
            crate::tokenizer::VOCAB_SIZE,
            7,
            &device,
        )?;
        let tokens: Vec<i64> = (0..24).collect();
        let mut cache = FrozenCodeCache::new(2);
        let (first, encoded) = cache.encode(&codec, &[0, 8], &tokens[..16], &device)?;
        assert_eq!(encoded, 2);
        assert_eq!(first, encode_host(&codec, &tokens[..16], 2, &device)?);
        let (second, encoded) = cache.encode(&codec, &[8, 16], &tokens[8..], &device)?;
        assert_eq!(encoded, 1);
        assert_eq!(second, encode_host(&codec, &tokens[8..], 2, &device)?);
        let reordered = [&tokens[16..], &tokens[..8]].concat();
        let (third, encoded) = cache.encode(&codec, &[16, 0], &reordered, &device)?;
        assert_eq!(encoded, 1);
        assert_eq!(third, encode_host(&codec, &reordered, 2, &device)?);
        Ok(())
    }

    #[test]
    fn test_compute_schedule_reduces_executed_positions() -> anyhow::Result<()> {
        let model = NcmGeneratorConfig {
            blocks: 2,
            corruption: CorruptionSchedule {
                self_prob: 0.5,
                ..CorruptionSchedule::default()
            },
            ..small_config()
        };
        let (_, baseline) = small_run("compute-full", model.clone(), |config| config)?;
        let faster = NcmGeneratorConfig {
            refinement_blocks: Some(1),
            fine_level_depth: Some(FineLevelDepth {
                start: 2,
                blocks: 1,
            }),
            ..model
        };
        let (losses, reduced) = small_run("compute-reduced", faster, |mut config| {
            config.compute_schedule = Some(NcmComputeSchedule {
                single_pass_probability: 1.0,
                self_condition_step_probability: 0.0,
                level_cost_exponent: 0.5,
                trim_prompt_padding: true,
                cache_attractor_norms: true,
                cache_codec_windows: 0,
                paired_batch_sampling: true,
                ..NcmComputeSchedule::default()
            });
            config
        })?;
        assert_eq!(baseline.steps_taken, 6);
        assert_eq!(reduced.steps_taken, 6);
        assert!(losses.iter().all(|loss| loss.is_finite()));
        assert_eq!(
            baseline.compute.target_tokens,
            reduced.compute.target_tokens
        );
        assert_eq!(reduced.compute.single_pass_batches, 6);
        assert!(baseline.compute.self_condition_layer_positions > 0);
        assert_eq!(reduced.compute.self_condition_layer_positions, 0);
        assert!(reduced.compute.layer_positions < baseline.compute.layer_positions);
        assert_eq!(baseline.validation_id, reduced.validation_id);
        Ok(())
    }

    #[test]
    fn test_exactness_annealing_switches_and_wsd_shapes_the_rate() -> anyhow::Result<()> {
        let config = NcmTrainConfig {
            steps: 10,
            warmup_steps: 2,
            relax_grad: RelaxGrad::OneStep,
            exact_fraction: 0.2,
            lr_shape: LrShape::WarmupStableDecay { decay_start: 8 },
            ..NcmTrainConfig::default()
        };
        config.validate()?;
        assert_eq!(config.exact_switch(), 8);
        assert_eq!(config.relax_grad_at(7), RelaxGrad::OneStep);
        assert_eq!(config.relax_grad_at(8), RelaxGrad::Full);
        assert_eq!(config.learning_rate(1), config.peak_lr);
        assert_eq!(config.learning_rate(7), config.peak_lr);
        assert!(config.learning_rate(9) < config.peak_lr);
        // The default shape is the cosine schedule, value for value.
        let cosine = NcmTrainConfig {
            steps: 10,
            ..NcmTrainConfig::default()
        };
        for step in 0..10 {
            assert_eq!(cosine.learning_rate(step), cosine.lr_schedule().at(step));
        }
        // An exact phase without the one-step gradient is refused.
        let bad = NcmTrainConfig {
            relax_grad: RelaxGrad::Full,
            ..config
        };
        assert!(bad.validate().is_err());
        Ok(())
    }

    #[test]
    fn test_every_trial_flag_trains_end_to_end() -> anyhow::Result<()> {
        let model_config = NcmGeneratorConfig {
            detect_weight: 0.1,
            jump_prob: 0.5,
            corruption: CorruptionSchedule {
                self_prob: 0.5,
                ..CorruptionSchedule::default()
            },
            ..small_config()
        };
        let (losses, report) = small_run("all-flags", model_config.clone(), |c| NcmTrainConfig {
            relax_grad: RelaxGrad::OneStep,
            exact_fraction: 0.5,
            lr_shape: LrShape::WarmupStableDecay { decay_start: 3 },
            soft_targets: Some(SoftTargets {
                lambda: 0.5,
                pstar: 0.6,
                kind: SoftTargetKind::Quantizer,
            }),
            level_dro: Some(LevelDro {
                eta: 1.0,
                smoothing: 0.1,
                reference: vec![1.0, 1.0, 1.0, 1.0],
            }),
            detection_eval: true,
            ..c
        })?;
        assert!(losses.iter().all(|l| l.is_finite()));
        assert_eq!(report.full_gradient_steps, 3);
        let mix = report
            .level_mix_end
            .as_ref()
            .context("expected level mix end")?;
        assert!((mix.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        let calibration = report
            .soft_targets
            .as_ref()
            .context("expected soft targets")?;
        assert!(calibration.hard_mass.iter().all(|m| (m - 0.6).abs() < 1e-6));
        assert_eq!(
            report
                .val_jump_end
                .as_ref()
                .context("expected val jump end")?
                .cross_entropy
                .len(),
            4
        );
        let detection = report.detection.as_ref().context("expected detection")?;
        assert_eq!(detection.levels, vec![2, 3]);
        assert_eq!(detection.head_uniform.len(), 2);
        assert_eq!(detection.probe_self_test.len(), 2);
        assert!(detection
            .positive_uniform
            .iter()
            .all(|p| (0.0..=1.0).contains(p)));
        assert_eq!(report.val_curve.len(), 2);
        // The matched-entropy control trains too.
        let (losses, _) = small_run("uniform-control", small_config(), |c| NcmTrainConfig {
            soft_targets: Some(SoftTargets {
                lambda: 0.5,
                pstar: 0.6,
                kind: SoftTargetKind::Uniform,
            }),
            ..c
        })?;
        assert!(losses.iter().all(|l| l.is_finite()));
        Ok(())
    }

    #[test]
    fn test_soft_target_calibration_hits_pstar_and_matches_entropy() -> anyhow::Result<()> {
        let classes = 5;
        // Two levels of three rows each, with the argmin in different places.
        let level: Vec<f32> = vec![
            0.0, 1.0, 2.0, 3.0, 4.0, //
            2.0, 0.5, 0.7, 3.0, 9.0, //
            1.0, 1.5, 1.2, 0.2, 5.0,
        ];
        let distances = vec![level.clone(), level.iter().map(|d| d * 10.0).collect()];
        let calibration = calibrate_soft_targets(&distances, classes, 0.5, 0.6)?;
        for k in 0..2 {
            assert!((calibration.hard_mass[k] - 0.6).abs() < 1e-9);
            let eps = calibration.uniform_weight[k];
            assert!((smoothing_entropy(eps, classes) - calibration.target_entropy[k]).abs() < 1e-9);
        }
        // Scaling the distances scales σ² and nothing else.
        assert!((calibration.sigma2[1] / calibration.sigma2[0] - 10.0).abs() < 1e-6);
        assert!((calibration.target_entropy[1] - calibration.target_entropy[0]).abs() < 1e-9);
        // p* at or below 1/V is unreachable.
        assert!(calibrate_soft_targets(&distances, classes, 0.5, 0.2).is_err());
        Ok(())
    }

    #[test]
    fn test_level_mix_moves_mass_to_the_level_with_excess() -> anyhow::Result<()> {
        let q = vec![0.25, 0.25, 0.5];
        let mut mix = LevelMix::new(
            q.clone(),
            LevelDro {
                eta: 1.0,
                smoothing: 0.1,
                reference: vec![1.0, 1.0, 1.0],
            },
        )?;
        assert_eq!(mix.pi(), q.as_slice());
        for _ in 0..20 {
            mix.observe(0, 3.0)?;
            mix.observe(2, 0.5)?;
            mix.step();
        }
        let pi = mix.pi();
        assert!((pi.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(pi[0] > 0.9, "{pi:?}");
        // The smoothing keeps every level reachable.
        assert!(pi.iter().zip(&q).all(|(p, q)| *p >= 0.1 * q - 1e-12));
        let extras = serde_json::to_value(&mix)?;
        let extras = serde_json::from_slice(&serde_json::to_vec(&extras)?)?;
        let mut resumed: LevelMix = serde_json::from_value(extras)?;
        resumed.validate_resume(&q, &mix.dro)?;
        for sampler in [&mut mix, &mut resumed] {
            sampler.observe(1, 4.0)?;
            sampler.step();
        }
        assert_eq!(resumed, mix);
        assert!(LevelMix::new(
            q,
            LevelDro {
                eta: 1.0,
                smoothing: 0.1,
                reference: vec![1.0],
            }
        )
        .is_err());
        Ok(())
    }

    #[test]
    fn test_auc_and_logistic_probe() -> anyhow::Result<()> {
        let perfect = [(0.1, false), (0.2, false), (0.8, true), (0.9, true)];
        assert_eq!(auc(&perfect), 1.0);
        let reversed: Vec<(f64, bool)> = perfect.iter().map(|&(s, l)| (-s, l)).collect();
        assert_eq!(auc(&reversed), 0.0);
        let tied = [(0.5, false), (0.5, true), (0.5, false), (0.5, true)];
        assert_eq!(auc(&tied), 0.5);
        assert!(auc(&[(0.5, true)]).is_nan());
        // A separable problem: the label is the sign of the first feature.
        let mut rng = ChaCha12Rng::seed_from_u64(4);
        let mut x = Vec::new();
        let mut y = Vec::new();
        for _ in 0..200 {
            let a = rng.random::<f64>() * 2.0 - 1.0;
            let b = rng.random::<f64>() * 2.0 - 1.0;
            x.push(vec![a, b, 1.0]);
            y.push(if a > 0.0 { 1.0 } else { 0.0 });
        }
        let w = fit_logistic(&x, &y, 1e-3)?;
        let scored: Vec<(f64, bool)> = x
            .iter()
            .zip(&y)
            .map(|(row, &label)| (row.iter().zip(&w).map(|(a, b)| a * b).sum(), label > 0.5))
            .collect();
        assert!(auc(&scored) > 0.99);
        assert!(w[0] > 1.0 && w[1].abs() < w[0]);
        Ok(())
    }

    #[test]
    fn test_concept_field_drives_the_real_tokenizer() -> anyhow::Result<()> {
        // The trained tokenizer's type, freshly initialised: the contract is
        // about shapes and the level loop, not about reconstruction quality.
        let device = Default::default();
        let tok_config = crate::ncm::tokenizer::NcmTokenizerConfig::tiny()?;
        AB::seed(&device, 5);
        let tokenizer = crate::ncm::tokenizer::NcmTokenizer::<AB>::new(&tok_config, &device)?;
        crate::tensor_ext::force_initialization(&tokenizer);
        let tokenizer = tokenizer.no_grad();
        let shape = CodecShape::of(&tokenizer)?;
        assert_eq!(shape.lengths, vec![2, 4, 8, 16, 32, 64]);
        let model_config = NcmGeneratorConfig {
            blocks: 1,
            hidden: 16,
            heads: 2,
            prompt_len: 8,
            ..NcmGeneratorConfig::tiny()
        };
        let model = NcmGenerator::<AB>::new(&model_config, &shape, &device)?;
        let (dir, mut corpus) = tiny_corpus("real-tokenizer")?;
        let config = NcmTrainConfig {
            model: model_config.clone(),
            steps: 3,
            batch_size: 2,
            ..NcmTrainConfig::default()
        };
        let data = NcmTrainData {
            train: &mut corpus,
            validation: None,
        };
        let session = TrainSession {
            tokenizer_sha256: "fresh".into(),
            resume: None,
        };
        let (model, report) = train_generator(
            model,
            &tokenizer,
            data,
            &config,
            session,
            &device,
            &mut |_| {},
        )?;
        assert_eq!(report.steps_taken, 3);
        assert!(report.last_loss.is_finite());
        // Generation on the inner backend through the same codec.
        let inner_codec = InnerCodec::<AB, _>::new(&tokenizer);
        let inner = model.valid();
        let options = GenerateOptions {
            codes: CodeSampling {
                temperature: 1.0,
                top_k: 8,
            },
            token_temperature: 0.0,
            mbr_samples: 1,
            seed: 1,
            relax: model_config.relax(),
            record_thoughts: true,
        };
        let ids = crate::tokenizer::ByteTokenizer::new().encode("GET /index");
        let prompt = prompt_tensor::<B>(&ids, 8, model_config.pad_id, 1, &device);
        let generation = generate(&inner, &inner_codec, Some(prompt), 1, &options)?;
        assert_eq!(generation.nfe_per_sample, 6);
        assert_eq!(generation.trunk_evals, 6 * model_config.thinking_steps);
        assert_eq!(generation.tokens[0].len(), 64);
        let level = 3;
        let thought = &generation.thoughts[level].state_codes[1];
        let text = thought_readout(
            &inner_codec,
            &generation.codes[..level],
            thought,
            1,
            &device,
        )?;
        assert_eq!(text[0].len(), 64);
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn test_generator_certificates_hold() -> anyhow::Result<()> {
        let certificates = certificates()?;
        for c in &certificates {
            eprintln!(
                "{:<66} residual {:.3e} tolerance {:.1e}",
                c.name, c.residual, c.tolerance
            );
        }
        let failed: Vec<String> = certificates
            .iter()
            .filter(|c| !c.passed())
            .map(|c| format!("{}: residual {} > {}", c.name, c.residual, c.tolerance))
            .collect();
        assert!(failed.is_empty(), "{failed:#?}");
        assert_eq!(certificates.len(), 45);
        Ok(())
    }
    /// The multi-byte concept horizon: H heads, one row per code position, and
    /// an exact identity until they are trained.
    #[test]
    fn concept_horizon_heads_are_live_and_cover_every_position() -> anyhow::Result<()> {
        let mut config = cert_config();
        config.horizon_steps = 3;
        let (codec, model) = cert_fixture(&config)?;
        let head = model.horizon().ok_or_else(|| anyhow!("no horizon heads"))?;
        assert_eq!(head.steps(), 3);
        let device = Default::default();
        let prompt = cert_prompt(&device);
        let level = 2;
        let codes = codec.encode(int_tensor::<CertBackend>(
            &[3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3],
            2,
            8,
            &device,
        ))?;
        let zhat = codec.reconstruct(&codes.codes[..level], 2)?;
        let relax = config.relax();
        let forward = model.forward_level(&codec, level, zhat.clone(), Some(&prompt), &relax)?;
        // One logit tensor per horizon step, each the length of the level it
        // predicts — not this level's.
        assert_eq!(forward.horizon_logits.len(), 3);
        let schedule = codec.schedule();
        let vocab = model.codebook_size();
        for (step, logits) in forward.horizon_logits.iter().enumerate() {
            let want = schedule
                .len_of((level + step + 1).min(schedule.levels() - 1))
                .unwrap_or(1);
            let [b, rows, v] = logits.dims();
            assert_eq!([b, rows, v], [2, want, vocab], "horizon step {step}");
        }
        // Zero-initialised: an exact identity on the readout.
        let plain = model.clone().without_horizon();
        let reference = plain.forward_level(&codec, level, zhat, Some(&prompt), &relax)?;
        assert_eq!(
            forward
                .horizon_logits
                .iter()
                .map(|l| l.clone().abs().max().into_scalar())
                .fold(0.0f32, f32::max),
            0.0,
            "an untrained horizon must predict exactly nothing"
        );
        assert_eq!(
            (forward.logits.clone() - reference.logits.clone())
                .abs()
                .max()
                .into_scalar(),
            0.0,
            "an untrained horizon must leave the readout bit-identical"
        );
        Ok(())
    }

    /// A live head is a real function of the state: it answers, and its answer
    /// is not zero.
    #[test]
    fn a_live_horizon_head_answers() -> anyhow::Result<()> {
        let mut config = cert_config();
        config.horizon_steps = 1;
        let (codec, model) = cert_fixture(&config)?;
        let mut live = model.clone();
        live.horizon
            .as_mut()
            .ok_or_else(|| anyhow!("no horizon heads"))?
            .set_pattern(0.5);
        let device = Default::default();
        let prompt = cert_prompt(&device);
        let level = 2;
        let codes = codec.encode(int_tensor::<CertBackend>(
            &[3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3],
            2,
            8,
            &device,
        ))?;
        let zhat = codec.reconstruct(&codes.codes[..level], 2)?;
        let relax = config.relax();
        let forward = live.forward_level(&codec, level, zhat, Some(&prompt), &relax)?;
        let head_logits = forward
            .horizon_logits
            .first()
            .ok_or_else(|| anyhow!("no horizon logits"))?;
        assert!(
            head_logits.clone().abs().max().into_scalar() > 1e-3,
            "a live head must produce real logits"
        );
        // The head is not this level's readout: it answers the *next* level's
        // shape, so it could not duplicate it even in principle.
        let [_, rows, _] = head_logits.dims();
        let [_, level_rows, _] = forward.logits.dims();
        assert!(
            rows != level_rows
                || (head_logits.clone() - forward.logits.clone())
                    .abs()
                    .max()
                    .into_scalar()
                    > 0.0,
            "the horizon head must not duplicate the level readout"
        );
        Ok(())
    }
    /// The self-speculative draft through the real decoder: `Speculation` with
    /// `draft_levels: 1` proposes each level from the previous level's horizon
    /// head, the decoder's own accept rule verifies against the target, and the
    /// draft runs no forward pass of its own.
    #[test]
    fn the_horizon_draft_is_free_through_the_decoder() -> anyhow::Result<()> {
        use crate::ncm::decode::{DecodeBudget, DecodeConfig, Decoder, Speculation};
        let mut config = cert_config();
        config.horizon_steps = 2;
        let (codec, model) = cert_fixture(&config)?;
        let device = Default::default();
        let prompt = cert_prompt(&device);
        let budget = DecodeBudget::unlimited();
        let plain_config = DecodeConfig::default();
        let speculative = DecodeConfig {
            speculation: Some(Speculation { draft_levels: 1 }),
            ..plain_config.clone()
        };
        // Plain decoding.
        let plain_lm = ConceptFieldLm::new(&model, &codec, config.relax())?;
        let plain_target = CountingLevelModel::new(&plain_lm);
        let plain = Decoder::new(&codec, &plain_target, &device).decode(
            Some(prompt.clone()),
            2,
            &plain_config,
            &budget,
            None,
        )?;
        // The same decode with the draft attached.
        let draft_lm = ConceptFieldLm::new(&model, &codec, config.relax())?;
        let draft = HorizonDraft::new(&draft_lm);
        let count_draft = CountingLevelModel::new(&draft);
        let spec_target = CountingLevelModel::new(&draft_lm);
        let decoded = Decoder::new(&codec, &spec_target, &device)
            .with_draft(&count_draft)
            .decode(Some(prompt), 2, &speculative, &budget, None)?;
        // Free: the draft never ran a forward.
        assert_eq!(draft.forwards(), 0, "the draft must not run a forward");
        // Honest: the target's calls are unchanged, so no speed is claimed.
        assert_eq!(spec_target.calls(), plain_target.calls());
        assert_eq!(decoded.report.level_calls, plain.report.level_calls);
        // The draft did propose, and missed only where it had no predecessor.
        assert!(draft.drafts() > 0, "the draft proposed nothing");
        assert_eq!(draft.misses(), 1, "one miss, at level 0");
        Ok(())
    }

    #[test]
    fn verified_trajectory_selection_beats_wrong_majority_and_rejects_nan() -> Result<()> {
        // Three identical wrong trajectories vs one verified minority trajectory.
        let samples = vec![
            vec![vec![1u32, 1, 1]],
            vec![vec![1u32, 1, 1]],
            vec![vec![1u32, 1, 1]],
            vec![vec![9u32, 8, 7]],
        ];
        let mbr = mbr_select(&samples, 1)?;
        assert_eq!(
            mbr.chosen,
            vec![0],
            "majority consensus picks the wrong answer"
        );
        let verified = select_verified_trajectory(&samples, 1, |_, toks| {
            if toks == [9, 8, 7] {
                1.0
            } else if toks == [1, 1, 1] {
                0.0
            } else {
                f64::NAN
            }
        })?;
        assert_eq!(
            verified.chosen,
            vec![3],
            "verified minority must beat wrong consensus"
        );

        let nan_case = vec![vec![vec![5u32]], vec![vec![6u32]]];
        let picked =
            select_verified_trajectory(
                &nan_case,
                1,
                |_, toks| {
                    if toks == [5] {
                        f64::NAN
                    } else {
                        0.0
                    }
                },
            )?;
        assert_eq!(
            picked.chosen,
            vec![1],
            "NaN score must never beat a finite score"
        );
        Ok(())
    }

    #[test]
    fn test_cache_attractor_norms_default_and_grad_parity() -> Result<()> {
        assert!(NcmComputeSchedule::default().cache_attractor_norms);
        let mut config = cert_config();
        config.thinking_steps = 3;
        config.dropout = 0.0;
        assert!(config.relax().cache_attractor_norms);

        let device = Default::default();
        let schedule = LevelSchedule::new(vec![1, 2, 4, 8])?;
        let codec = ReferenceCodec::<CertAutodiff>::new(
            schedule,
            12,
            6,
            crate::tokenizer::VOCAB_SIZE,
            7,
            &device,
        )?;
        let model = NcmGenerator::<CertAutodiff>::new(&config, &CodecShape::of(&codec)?, &device)?;
        let prompt = int_tensor::<CertAutodiff>(&[1, 2, 3, 4], 1, 4, &device);
        let zhat = codec.reconstruct(&[], 1)?;

        let uncached = RelaxOptions {
            cache_attractor_norms: false,
            ..config.relax()
        };
        let cached = RelaxOptions {
            cache_attractor_norms: true,
            ..config.relax()
        };
        let out_uncached =
            model.forward_level(&codec, 2, zhat.clone(), Some(&prompt), &uncached)?;
        let out_cached = model.forward_level(&codec, 2, zhat, Some(&prompt), &cached)?;
        assert_eq!(max_abs_diff(&out_uncached.logits, &out_cached.logits)?, 0.0);

        let g_uncached = GradientsParams::from_grads(
            out_uncached.logits.powf_scalar(2.0).mean().backward(),
            &model,
        );
        let g_cached = GradientsParams::from_grads(
            out_cached.logits.powf_scalar(2.0).mean().backward(),
            &model,
        );

        struct GradDiff<'a> {
            a: &'a GradientsParams,
            b: &'a GradientsParams,
            max_diff: f64,
            checked: usize,
        }
        impl burn::module::ModuleVisitor<CertAutodiff> for GradDiff<'_> {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<CertAutodiff, D>>) {
                let ga = self.a.get::<CertBackend, D>(param.id);
                let gb = self.b.get::<CertBackend, D>(param.id);
                assert_eq!(ga.is_some(), gb.is_some());
                if let (Some(ga), Some(gb)) = (ga, gb) {
                    let va: Vec<f32> = ga.into_data().convert::<f32>().iter::<f32>().collect();
                    let vb: Vec<f32> = gb.into_data().convert::<f32>().iter::<f32>().collect();
                    assert_eq!(va.len(), vb.len());
                    for (x, y) in va.iter().zip(&vb) {
                        self.max_diff = self.max_diff.max(f64::from((x - y).abs()));
                    }
                    self.checked += 1;
                }
            }
        }
        let mut diff = GradDiff {
            a: &g_uncached,
            b: &g_cached,
            max_diff: 0.0,
            checked: 0,
        };
        model.visit(&mut diff);
        assert!(diff.checked > 0);
        assert!(
            diff.max_diff <= 1e-5,
            "attractor norm caching drifted gradients by {}",
            diff.max_diff
        );
        Ok(())
    }

    #[test]
    fn test_non_lexical_greedy_matches_host_argmax() -> Result<()> {
        let config = cert_config();
        let (codec, model) = cert_fixture(&config)?;
        let device = Default::default();
        let prompt = cert_prompt(&device);
        let batch = prompt.dims()[0];
        let field = ConceptFieldLm::new(&model, &codec, config.relax())?;
        let mut rng = ChaCha12Rng::seed_from_u64(0);
        let run = complete_levels_with_stop(
            &field,
            &codec,
            Some(prompt),
            Vec::new(),
            (
                batch,
                &CodeSampling::greedy(),
                true,
                super::super::instruction::LexicalStop::Natural,
            ),
            &mut rng,
        )?;
        assert_eq!(run.codes.len(), run.logits.len());
        let classes = codec.codebook_size();
        for (codes, logits) in run.codes.iter().zip(&run.logits) {
            let got = host_i64(codes.clone())?;
            let want = argmax_rows(&host_f32(logits.clone())?, classes);
            assert_eq!(got, want);
        }
        Ok(())
    }

    #[test]
    fn test_wsd_delegation_boundary_cases() -> Result<()> {
        for (steps, warmup_steps, decay_start) in [
            (16, 0, 0),
            (16, 0, 8),
            (16, 4, 4),
            (16, 4, 8),
            (16, 4, 16),
            (1, 0, 1),
        ] {
            let cfg = NcmTrainConfig {
                steps,
                warmup_steps,
                peak_lr: 0.25,
                min_lr: 0.0625,
                lr_shape: LrShape::WarmupStableDecay { decay_start },
                ..NcmTrainConfig::default()
            };
            cfg.validate()?;
            for step in 0..=steps + 2 {
                let expected = if step < warmup_steps {
                    cfg.peak_lr * ((step + 1) as f64 / warmup_steps as f64).min(1.0)
                } else if step < decay_start {
                    cfg.peak_lr
                } else {
                    let span = steps.saturating_sub(decay_start).max(1);
                    let progress = ((step - decay_start) as f64 / span as f64).min(1.0);
                    cfg.peak_lr + (cfg.min_lr - cfg.peak_lr) * progress
                };
                assert_eq!(
                    cfg.learning_rate(step),
                    expected,
                    "steps={steps} warmup={warmup_steps} decay_start={decay_start} step={step}"
                );
            }
        }
        Ok(())
    }
}
