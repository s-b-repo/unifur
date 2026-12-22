//! Token-block diffusion substrate — the subject that plan.md Rev-4 said
//! Items 1–2 do not have.
//!
//! A BD3-LM-flavoured semi-autoregressive byte-level LM: the sequence is
//! generated one block at a time, autoregressive over blocks, with discrete
//! (absorbing-mask) diffusion *within* a block and block-causal attention —
//! every position attends to all committed blocks and bidirectionally to its
//! own block, never to a later one. Committed blocks carry per-layer keys and
//! values, so a settled prefix costs nothing to re-read: the property that
//! makes block diffusion attractive, and the property every mechanism below
//! has to preserve.
//!
//! This module exists so the improvement items have something true to modify
//! and measure:
//!
//! - **Adaptive block sizing** (plan item 1): the pending region is sized from
//!   a bidirectional cumulative entropy signal computed over the model's own
//!   predictions — low entropy earns a larger block, high entropy a smaller
//!   one. Bounded below by `min_block` (never 1: a one-token block is
//!   autoregressive decoding with extra steps) and above by `max_block`; both
//!   degenerate cases the instruction warns about are structural
//!   impossibilities, and a certificate pins that.
//! - **Halo** (plan item 1): when a block's entropy signal is high, a small
//!   buffer of already-committed tail tokens is re-opened inside the block's
//!   denoising window and may be revised once before the block commits, and a
//!   peek of masked placeholders beyond the block edge joins the window as
//!   context. Gated on entropy — an ungated halo on every block is
//!   full-sequence diffusion wearing a costume.
//! - **Routine bounded revision** (plan item 2): after every committed block,
//!   the last `revision_blocks` blocks are re-predicted once with full
//!   bidirectional attention inside the window; disagreements above
//!   `edit_threshold` are applied, the affected keys and values are rebuilt,
//!   and every change is counted. The window never grows; a growing window is
//!   how block diffusion stops being block diffusion.
//!
//! Objective: per-token noise levels `t_i ~ U(0,1)`; a token is absorbed to
//! the mask token with probability `t_i` (the linear schedule BD3-LM trains
//! with) and the loss is cross-entropy over absorbed positions only. The
//! importance weighting BD3-LM adds on top is a known refinement, deliberately
//! not carried here: one objective, one place to audit.
//!
//! Honest scope, stated where the claim is: this is a substrate, not a
//! result. It is trainable at sizes a CPU can carry, and nothing here claims
//! the quality of a pretrained block-diffusion checkpoint. What it does claim
//! — and what the certificates pin — is the two structural identities (prefix
//! invariance, cache equivalence) and the boundedness of every adaptive
//! mechanism on top of them.

use std::collections::BTreeMap;
use std::time::Instant;

use anyhow::{Context as _, Result};
use burn::module::{AutodiffModule, Module, ModuleMapper, Param};
use burn::tensor::activation::{log_softmax, softmax};
use burn::tensor::backend::{AutodiffBackend, Backend};
use burn::tensor::{Int, Tensor};
use burn_nn::{Embedding, EmbeddingConfig, LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn_optim::{AdamWConfig, GradientsParams, Optimizer};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};

use crate::tensor_ext::exact_gelu;
use crate::tokenizer::{Special, VOCAB_SIZE};

/// The absorbing state a masked position carries. One id above the shared
/// vocabulary, so the LM's 259 ids keep their meaning and this module owns
/// exactly one extra.
pub const MASK_ID: u16 = VOCAB_SIZE as u16;

/// Vocabulary of this substrate: the byte tokenizer's 259 ids plus the mask.
pub const TB_VOCAB: usize = VOCAB_SIZE + 1;

/// Weight the entropy signal puts on a window's edge tokens. HaloBlock's
/// measured pathologies are edge pathologies, so the signal listens harder at
/// edges; 2.0 is the smallest weight that makes the edge audible without
/// letting it dominate.
pub const EDGE_WEIGHT: f64 = 2.0;

/// Additive attention bias standing in for "impossible": large enough that
/// softmax over a row containing it gives exactly zero weight in f32, finite
/// so a fully-masked row can never produce a NaN.
const NEG_BIAS: f32 = -1.0e9;

/// Learning-rate schedule policy for [`train_model`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TbLrPolicy {
    /// Legacy constant learning rate (`params.lr` at every step).
    #[default]
    Constant,
    /// Linear warmup (5% of steps) then cosine decay to `1%` of peak.
    Cosine,
    /// Warmup-Stable-Decay: 5% warmup, plateau to 80%, linear decay over the
    /// final 20% to `10%` of peak.
    Wsd,
}

/// Shape and policy of the substrate. Validated by [`TokenBlockModel::new`];
/// never assumed.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TbConfig {
    /// Longest sequence, prompt included. Position table size.
    pub context: usize,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    /// Feed-forward width inside each layer.
    pub intermediate_size: usize,
    /// The fixed block size, and the only size [`Sizing::Fixed`] uses.
    pub block_len: usize,
    /// Adaptive sizing floor. Never 1: a one-token block is autoregressive
    /// decoding, not block diffusion.
    pub min_block: usize,
    /// Adaptive sizing ceiling.
    pub max_block: usize,
    /// Denoising iterations per block at decode time.
    pub decode_steps: usize,
    /// Commit threshold: a masked position whose max probability reaches this
    /// is revealed early (the Fast-dLLM rule).
    pub confidence_threshold: f64,
    /// Threshold on the entropy signal above which a block earns a halo.
    pub halo_threshold: f64,
    /// Largest halo, in tokens, each side.
    pub halo_max: usize,
    /// How many trailing blocks the routine revision pass re-opens. `0` is
    /// off.
    pub revision_blocks: usize,
    /// Probability an edit must reach to be applied.
    pub edit_threshold: f64,
    pub initializer_range: f64,
    /// Scale attention dot products by `1 / sqrt(head_dim)` before softmax.
    /// [`TbConfig::default`] sets `true`; older sidecars without this field
    /// deserialize as `false` for checkpoint compatibility.
    #[serde(default)]
    pub scaled_attn: bool,
    /// Optional learning-rate schedule policy for [`train_model`]. Defaults to
    /// [`TbLrPolicy::Constant`] to preserve legacy behavior.
    #[serde(default)]
    pub lr_policy: TbLrPolicy,
    /// Optional global L2 gradient-norm clipping ceiling for [`train_model`].
    /// `None` preserves legacy unclipped steps.
    #[serde(default)]
    pub clip_norm: Option<f64>,
    /// When `true`, apply decoupled AdamW weight decay only to rank-2 matrix
    /// parameters (skipping LayerNorm scales/shifts and biases). `false`
    /// preserves legacy uniform AdamW decay.
    #[serde(default)]
    pub wd_2d_only: bool,
    /// Optional AdamW weight decay coefficient (defaults to Burn's `1e-4`
    /// when unset).
    #[serde(default)]
    pub weight_decay: Option<f64>,
}

impl Default for TbConfig {
    fn default() -> Self {
        Self {
            context: 512,
            hidden_size: 128,
            num_layers: 4,
            num_heads: 4,
            intermediate_size: 256,
            block_len: 32,
            min_block: 8,
            max_block: 48,
            decode_steps: 8,
            confidence_threshold: 0.9,
            halo_threshold: 0.5,
            halo_max: 4,
            revision_blocks: 1,
            edit_threshold: 0.6,
            initializer_range: 0.02,
            scaled_attn: true,
            lr_policy: TbLrPolicy::Constant,
            clip_norm: None,
            wd_2d_only: false,
            weight_decay: None,
        }
    }
}

impl TbConfig {
    /// Configuration for unit tests and certificates: small enough that a
    /// forward is milliseconds on the ndarray backend.
    pub fn tiny() -> Self {
        Self {
            context: 48,
            hidden_size: 32,
            num_layers: 2,
            num_heads: 4,
            intermediate_size: 64,
            block_len: 8,
            min_block: 4,
            max_block: 12,
            decode_steps: 4,
            confidence_threshold: 0.5,
            halo_threshold: 0.5,
            halo_max: 2,
            revision_blocks: 1,
            edit_threshold: 0.5,
            initializer_range: 0.05,
            scaled_attn: true,
            lr_policy: TbLrPolicy::Constant,
            clip_norm: None,
            wd_2d_only: false,
            weight_decay: None,
        }
    }

    /// Every constraint later code relies on, checked once, naming the field
    /// at fault.
    pub fn validate(&self) -> Result<()> {
        // `num_heads` first: the multiple check below divides by it.
        anyhow::ensure!(
            self.num_heads > 0,
            "num_heads ({}) must be positive",
            self.num_heads
        );
        anyhow::ensure!(
            self.hidden_size > 0 && self.hidden_size.is_multiple_of(self.num_heads),
            "hidden_size ({}) must be a positive multiple of num_heads ({})",
            self.hidden_size,
            self.num_heads
        );
        anyhow::ensure!(
            self.num_layers > 0,
            "num_layers ({}) must be positive",
            self.num_layers
        );
        anyhow::ensure!(
            self.intermediate_size > 0,
            "intermediate_size ({}) must be positive",
            self.intermediate_size
        );
        anyhow::ensure!(
            self.context > 0,
            "context ({}) must be positive",
            self.context
        );
        anyhow::ensure!(
            self.block_len >= 1 && self.block_len <= self.context,
            "block_len ({}) must be in 1..={}",
            self.block_len,
            self.context
        );
        anyhow::ensure!(
            self.min_block >= 2,
            "min_block ({}) must be at least 2 — a 1-token block is autoregressive \
             decoding, not block diffusion",
            self.min_block
        );
        anyhow::ensure!(
            self.min_block <= self.max_block,
            "min_block ({}) must not exceed max_block ({})",
            self.min_block,
            self.max_block
        );
        anyhow::ensure!(
            self.max_block <= self.context,
            "max_block ({}) must not exceed context ({})",
            self.max_block,
            self.context
        );
        anyhow::ensure!(
            self.decode_steps >= 1,
            "decode_steps ({}) must be at least 1",
            self.decode_steps
        );
        anyhow::ensure!(
            self.confidence_threshold > 0.0 && self.confidence_threshold <= 1.0,
            "confidence_threshold ({}) must be in (0, 1]",
            self.confidence_threshold
        );
        anyhow::ensure!(
            self.halo_threshold >= 0.0 && self.halo_threshold <= 1.0,
            "halo_threshold ({}) must be in [0, 1]",
            self.halo_threshold
        );
        anyhow::ensure!(
            self.edit_threshold > 0.0 && self.edit_threshold <= 1.0,
            "edit_threshold ({}) must be in (0, 1]",
            self.edit_threshold
        );
        anyhow::ensure!(
            self.revision_blocks * self.max_block <= self.context,
            "revision window ({} blocks x max_block {}) must fit the context ({})",
            self.revision_blocks,
            self.max_block,
            self.context
        );
        if let Some(clip) = self.clip_norm {
            anyhow::ensure!(
                clip.is_finite() && clip > 0.0,
                "clip_norm ({clip}) must be positive and finite"
            );
        }
        if let Some(wd) = self.weight_decay {
            anyhow::ensure!(
                wd.is_finite() && wd >= 0.0,
                "weight_decay ({wd}) must be non-negative and finite"
            );
        }
        Ok(())
    }

    /// The block index of an absolute position under fixed-size blocks. The
    /// mask builder's single source of truth.
    pub fn block_of(pos: usize, block_len: usize) -> usize {
        pos / block_len.max(1)
    }
}

/// One pre-norm transformer layer. The attention mask arrives per call, so
/// block-causal, halo and edit-window masking are all the same mechanism.
#[derive(Module, Debug)]
pub struct TbLayer<B: Backend> {
    norm1: LayerNorm<B>,
    q: Linear<B>,
    k: Linear<B>,
    v: Linear<B>,
    dense: Linear<B>,
    norm2: LayerNorm<B>,
    fc1: Linear<B>,
    fc2: Linear<B>,
}

/// The substrate model: embeddings, layers, and a tied output head against
/// the token embedding table.
#[derive(Module, Debug)]
pub struct TokenBlockModel<B: Backend> {
    embedding: Embedding<B>,
    position: Embedding<B>,
    layers: Vec<TbLayer<B>>,
    final_norm: LayerNorm<B>,
    num_heads: usize,
    head_dim: usize,
    scaled_attn: bool,
}

/// Keys and values for one layer's share of the committed prefix, stored in
/// a capacity-doubling buffer written with `slice_assign` so incremental
/// decode avoids `O(L²)` full-prefix copies.
#[derive(Debug, Clone)]
struct LayerKv<B: Backend> {
    k: Option<Tensor<B, 4>>,
    v: Option<Tensor<B, 4>>,
    cap: usize,
}

impl<B: Backend<FloatElem = f32>> LayerKv<B> {
    fn empty() -> Self {
        Self {
            k: None,
            v: None,
            cap: 0,
        }
    }

    /// Write `k_new` and `v_new` into `[offset, offset + n)` and return views
    /// covering `[0, offset + n)`. Doubles buffer capacity when full.
    fn append(
        &mut self,
        k_new: Tensor<B, 4>,
        v_new: Tensor<B, 4>,
        offset: usize,
    ) -> (Tensor<B, 4>, Tensor<B, 4>) {
        let [b, h, n, d] = k_new.dims();
        let needed = offset + n;
        let prev_k = self.k.take();
        let prev_v = self.v.take();
        let reusable = match (&prev_k, &prev_v) {
            (Some(k), Some(v)) if self.cap >= needed => {
                let kd = k.dims();
                let vd = v.dims();
                kd[0] == b && kd[1] == h && kd[3] == d && vd[0] == b && vd[1] == h && vd[3] == d
            }
            _ => false,
        };
        let (k_buf, v_buf) = if reusable {
            if let (Some(k_existing), Some(v_existing)) = (prev_k, prev_v) {
                let k_out = if n > 0 {
                    k_existing.slice_assign([0..b, 0..h, offset..needed, 0..d], k_new)
                } else {
                    k_existing
                };
                let v_out = if n > 0 {
                    v_existing.slice_assign([0..b, 0..h, offset..needed, 0..d], v_new)
                } else {
                    v_existing
                };
                (k_out, v_out)
            } else {
                let device = k_new.device();
                let new_cap = needed.max(1);
                let mut k_out = Tensor::<B, 4>::zeros([b, h, new_cap, d], &device);
                let mut v_out = Tensor::<B, 4>::zeros([b, h, new_cap, d], &device);
                if n > 0 {
                    k_out = k_out.slice_assign([0..b, 0..h, offset..needed, 0..d], k_new);
                    v_out = v_out.slice_assign([0..b, 0..h, offset..needed, 0..d], v_new);
                }
                self.cap = new_cap;
                (k_out, v_out)
            }
        } else {
            let device = k_new.device();
            let new_cap = needed.max(self.cap.saturating_mul(2)).max(1);
            let mut k_out = Tensor::<B, 4>::zeros([b, h, new_cap, d], &device);
            let mut v_out = Tensor::<B, 4>::zeros([b, h, new_cap, d], &device);
            if offset > 0 {
                if let (Some(k_existing), Some(v_existing)) = (prev_k, prev_v) {
                    let k_prefix = k_existing.narrow(2, 0, offset);
                    let v_prefix = v_existing.narrow(2, 0, offset);
                    k_out = k_out.slice_assign([0..b, 0..h, 0..offset, 0..d], k_prefix);
                    v_out = v_out.slice_assign([0..b, 0..h, 0..offset, 0..d], v_prefix);
                }
            }
            if n > 0 {
                k_out = k_out.slice_assign([0..b, 0..h, offset..needed, 0..d], k_new);
                v_out = v_out.slice_assign([0..b, 0..h, offset..needed, 0..d], v_new);
            }
            self.cap = new_cap;
            (k_out, v_out)
        };
        let k_view = k_buf.clone().narrow(2, 0, needed);
        let v_view = v_buf.clone().narrow(2, 0, needed);
        self.k = Some(k_buf);
        self.v = Some(v_buf);
        (k_view, v_view)
    }
}

/// Per-layer keys and values for the committed prefix. The invariant the
/// whole decode loop leans on: this cache holds exactly `len` logical
/// positions, every one of them a settled token; allocated capacity may be
/// larger and slots beyond `len` are never read.
#[derive(Debug, Clone)]
pub struct TbKvCache<B: Backend> {
    layers: Vec<LayerKv<B>>,
    /// Committed positions represented.
    pub len: usize,
}

impl<B: Backend<FloatElem = f32>> TbKvCache<B> {
    pub fn new(num_layers: usize) -> Self {
        Self {
            layers: (0..num_layers).map(|_| LayerKv::empty()).collect(),
            len: 0,
        }
    }

    /// Keep only the first `upto` committed positions. The backing buffers
    /// stay allocated so subsequent overwrites avoid reallocating.
    pub fn truncate(&mut self, upto: usize) {
        self.len = upto.min(self.len);
    }
}

impl<B: Backend<FloatElem = f32>> TokenBlockModel<B> {
    pub fn new(config: &TbConfig, device: &B::Device) -> Result<Self> {
        config.validate()?;
        let head_dim = config.hidden_size / config.num_heads;
        let layer = || TbLayer {
            norm1: LayerNormConfig::new(config.hidden_size).init(device),
            q: LinearConfig::new(config.hidden_size, config.hidden_size)
                .with_bias(false)
                .init(device),
            k: LinearConfig::new(config.hidden_size, config.hidden_size)
                .with_bias(false)
                .init(device),
            v: LinearConfig::new(config.hidden_size, config.hidden_size)
                .with_bias(false)
                .init(device),
            dense: LinearConfig::new(config.hidden_size, config.hidden_size)
                .with_bias(false)
                .init(device),
            norm2: LayerNormConfig::new(config.hidden_size).init(device),
            fc1: LinearConfig::new(config.hidden_size, config.intermediate_size)
                .with_bias(true)
                .init(device),
            fc2: LinearConfig::new(config.intermediate_size, config.hidden_size)
                .with_bias(true)
                .init(device),
        };
        Ok(Self {
            embedding: EmbeddingConfig::new(TB_VOCAB, config.hidden_size).init(device),
            position: EmbeddingConfig::new(config.context, config.hidden_size).init(device),
            layers: (0..config.num_layers).map(|_| layer()).collect(),
            final_norm: LayerNormConfig::new(config.hidden_size).init(device),
            num_heads: config.num_heads,
            head_dim,
            scaled_attn: config.scaled_attn,
        })
    }

    fn split_heads(&self, x: Tensor<B, 3>) -> Tensor<B, 4> {
        let [b, n, _] = x.dims();
        x.reshape([b, n, self.num_heads, self.head_dim])
            .swap_dims(1, 2)
    }

    /// Pre-mask attention scores `q @ k^T`, scaled by `1 / sqrt(head_dim)`
    /// when `self.scaled_attn` is enabled.
    fn attention_scores(&self, q: Tensor<B, 4>, k: Tensor<B, 4>) -> Tensor<B, 4> {
        let scores = q.matmul(k.swap_dims(2, 3));
        if self.scaled_attn {
            scores.mul_scalar((self.head_dim as f32).sqrt().recip())
        } else {
            scores
        }
    }

    /// Embed `tokens` `[b, n]` at absolute positions `[offset, offset + n)`.
    fn embed(&self, tokens: Tensor<B, 2, Int>, offset: usize, device: &B::Device) -> Tensor<B, 3> {
        let n = tokens.dims()[1];
        let tok = self.embedding.forward(tokens);
        let pos_ids =
            Tensor::<B, 1, Int>::arange(offset as i64..(offset + n) as i64, device).reshape([1, n]);
        tok + self.position.forward(pos_ids)
    }

    /// Full-sequence forward under an explicit additive bias `[b, 1, n, n]`.
    ///
    /// Training uses [`block_causal_bias`]; the certificates compare this
    /// path against [`Self::forward_cached`].
    pub fn forward(&self, tokens: Tensor<B, 2, Int>, bias: &Tensor<B, 4>) -> Tensor<B, 3> {
        let device = tokens.device();
        let [b, n] = tokens.dims();
        let mut hidden = self.embed(tokens, 0, &device);
        for layer in &self.layers {
            let normed = layer.norm1.forward(hidden.clone());
            let q = self.split_heads(layer.q.forward(normed.clone()));
            let k = self.split_heads(layer.k.forward(normed.clone()));
            let v = self.split_heads(layer.v.forward(normed));
            let scores = self.attention_scores(q, k) + bias.clone();
            let ctx = softmax(scores, 3).matmul(v);
            let ctx = ctx
                .swap_dims(1, 2)
                .reshape([b, n, self.num_heads * self.head_dim]);
            hidden = hidden + layer.dense.forward(ctx);
            let normed2 = layer.norm2.forward(hidden.clone());
            hidden = hidden + layer.fc2.forward(exact_gelu(layer.fc1.forward(normed2)));
        }
        self.head(self.final_norm.forward(hidden))
    }

    /// Incremental forward over a new window of `tokens` `[1, n]` starting at
    /// absolute position `cache.len`.
    ///
    /// The window attends to the whole committed prefix (from the cache) and
    /// bidirectionally to itself — which is exactly the block-causal rule for
    /// a chunk that never spans a block boundary, and exactly the edit-window
    /// rule for a revision chunk. On return the window's keys and values are
    /// appended, so the caller must have settled on the window's tokens.
    pub fn forward_cached(
        &self,
        tokens: Tensor<B, 2, Int>,
        cache: &mut TbKvCache<B>,
    ) -> Tensor<B, 3> {
        let device = tokens.device();
        let [b, n] = tokens.dims();
        assert_eq!(b, 1, "incremental decode is single-stream; got batch {b}");
        let offset = cache.len;
        let mut hidden = self.embed(tokens, offset, &device);
        for (i, layer) in self.layers.iter().enumerate() {
            let normed = layer.norm1.forward(hidden.clone());
            let q = self.split_heads(layer.q.forward(normed.clone()));
            let k_new = self.split_heads(layer.k.forward(normed.clone()));
            let v_new = self.split_heads(layer.v.forward(normed));
            let (k_full, v_full) = cache.layers[i].append(k_new, v_new, offset);
            let scores = self.attention_scores(q, k_full);
            let ctx = softmax(scores, 3).matmul(v_full);
            let ctx = ctx
                .swap_dims(1, 2)
                .reshape([b, n, self.num_heads * self.head_dim]);
            hidden = hidden + layer.dense.forward(ctx);
            let normed2 = layer.norm2.forward(hidden.clone());
            hidden = hidden + layer.fc2.forward(exact_gelu(layer.fc1.forward(normed2)));
        }
        cache.len = offset + n;
        self.head(self.final_norm.forward(hidden))
    }

    /// Tied output projection: logits `[b, n, vocab]`.
    fn head(&self, hidden: Tensor<B, 3>) -> Tensor<B, 3> {
        let [b, n, h] = hidden.dims();
        let w = self.embedding.weight.val();
        hidden
            .reshape([b * n, h])
            .matmul(w.swap_dims(0, 1))
            .reshape([b, n, TB_VOCAB])
    }
}

/// Additive block-causal bias `[b, 1, n, n]` for fixed-size blocks: row `i`
/// sees every position of its own block and of every earlier block.
///
/// Built on the host and moved as one tensor — small (`n²` f32), inspectable,
/// and the subject of a certificate that checks it refuses future positions.
pub fn block_causal_bias<B: Backend<FloatElem = f32>>(
    n: usize,
    block_len: usize,
    device: &B::Device,
) -> Tensor<B, 4> {
    let flat = host_block_causal_mask(n, block_len);
    Tensor::<B, 1>::from_floats(flat.as_slice(), device).reshape([1, 1, n, n])
}

fn host_block_causal_mask(n: usize, block_len: usize) -> Vec<f32> {
    let mut flat = vec![NEG_BIAS; n * n];
    for i in 0..n {
        for j in 0..n {
            if TbConfig::block_of(j, block_len) <= TbConfig::block_of(i, block_len) {
                flat[i * n + j] = 0.0;
            }
        }
    }
    flat
}

// -- measurement -----------------------------------------------------------

/// Shannon entropy in nats of one prediction row.
pub fn entropy_of_row(probs: &[f32]) -> f64 {
    probs
        .iter()
        .filter(|p| **p > 0.0)
        .map(|p| {
            let q = f64::from(*p);
            -q * q.ln()
        })
        .sum()
}

/// Bidirectional cumulative entropy of the window `[start, start + len)` over
/// per-token entropies `h`: the forward pass accumulates with the leading edge
/// weighted `EDGE_WEIGHT`, the backward pass accumulates with the trailing
/// edge weighted `EDGE_WEIGHT`, and the two normalized sums are averaged.
/// This is the signal both adaptive sizing and halo gating read.
///
/// Each pass is a weighted *mean*: it divides by its own weight total,
/// `(len - 1) + EDGE_WEIGHT` (one edge up-weighted, not two), so a window of
/// constant entropy `v` scores exactly `v` at every length. The previous
/// normalizer counted both edges in each pass and scored that window
/// `v * (len + 1) / (len + 2)` (`v / 2` for one token), so "normalized to
/// [0, 1]" difficulty could never reach 1.
pub fn bidirectional_cumulative_entropy(h: &[f64], start: usize, len: usize) -> f64 {
    let end = start.saturating_add(len).min(h.len());
    let len = end.saturating_sub(start);
    if len == 0 {
        return 0.0;
    }
    let mut forward = 0.0;
    let mut backward = 0.0;
    let window = &h[start..end];
    for (i, value) in window.iter().enumerate() {
        let w_f = if i == 0 { EDGE_WEIGHT } else { 1.0 };
        let w_b = if i + 1 == window.len() {
            EDGE_WEIGHT
        } else {
            1.0
        };
        forward += w_f * value;
        backward += w_b * value;
    }
    let normalizer = (len as f64 - 1.0) + EDGE_WEIGHT;
    (forward / normalizer + backward / normalizer) / 2.0
}

/// Map a difficulty in `[0, 1]` to a block size in `[min_block, max_block]`:
/// low difficulty earns the largest block, high difficulty the smallest. Both
/// degenerate failure modes the instruction warns about are structural
/// impossibilities: broken estimates (difficulty 0, 1 or NaN everywhere)
/// still produce sizes inside the band.
pub fn size_from_difficulty(difficulty: f64, min_block: usize, max_block: usize) -> usize {
    let d = if difficulty.is_nan() {
        1.0
    } else {
        difficulty.clamp(0.0, 1.0)
    };
    let span = (max_block - min_block) as f64;
    let size = max_block as f64 - d * span;
    (size.round() as usize).clamp(min_block, max_block)
}

// -- decode ----------------------------------------------------------------

/// How each block's size is chosen at decode time.
#[derive(Debug, Clone, Copy)]
pub enum Sizing {
    /// One size, every block — the baseline.
    Fixed(usize),
    /// Difficulty-aware: a scout forward measures the pending region's
    /// entropy, then [`size_from_difficulty`] picks the size.
    Entropy,
}

/// What runs on top of plain block-by-block decoding.
#[derive(Debug, Clone, Copy)]
pub struct DecodePlan {
    pub sizing: Sizing,
    /// Whether an entropy-gated halo may re-open committed tail tokens.
    pub halo: bool,
    /// Routine revision pass window, in trailing blocks. `0` off.
    pub revision_blocks: usize,
}

impl DecodePlan {
    /// The plain baseline: fixed blocks, no halo, no revision.
    pub fn baseline(block_len: usize) -> Self {
        Self {
            sizing: Sizing::Fixed(block_len),
            halo: false,
            revision_blocks: 0,
        }
    }
}

/// Everything measured about one committed block. The confidence trace is the
/// instrument plan item 1 asks for: per-position, position-within-block,
/// confidence at commit.
#[derive(Debug, Clone, Default)]
pub struct BlockStat {
    pub start: usize,
    pub size: usize,
    /// Bidirectional cumulative entropy the sizing read, normalized to [0, 1].
    pub difficulty: f64,
    pub halo_len: usize,
    pub halo_edits: usize,
    pub revision_edits: usize,
    pub steps_used: usize,
    /// `(offset within block, max-probability at commit)`.
    pub committed_confidence: Vec<(usize, f64)>,
}

/// Totals for one generation. `forwards` is the wall-clock-honest cost: the
/// adaptive machinery pays for its scout and rebuild forwards here, where a
/// token-savings story alone would hide it.
#[derive(Debug, Clone, Default)]
pub struct DecodeStats {
    pub blocks: Vec<BlockStat>,
    pub forwards: usize,
    pub sizing_forwards: usize,
    pub revision_forwards: usize,
    /// How many times each position's token changed after its first commit.
    /// Two or more flips on one position is the thrash the instruction warns
    /// about; the map makes it countable instead of anecdotal.
    pub flips: BTreeMap<usize, u32>,
}

impl DecodeStats {
    /// Positions revised more than once across the whole generation.
    pub fn thrashed_positions(&self) -> usize {
        self.flips.values().filter(|c| **c >= 2).count()
    }

    pub fn total_edits(&self) -> usize {
        self.flips.values().sum::<u32>() as usize
    }
}

/// Per-row summaries pulled off the device: `(token id, max probability,
/// entropy in nats)`.
///
/// Argmax, max probability, and entropy all run on-device so only `[n]`
/// scalars cross the host boundary instead of the full `[n, TB_VOCAB]` logp
/// matrix. The argmax ranges over real tokens only, never [`MASK_ID`]:
/// revealing the absorbing state would "commit" a position that is still
/// masked, and the block would not be complete. The entropy stays over the
/// full row.
fn summarize_rows<B: Backend<FloatElem = f32>>(logits: &Tensor<B, 3>) -> Vec<(u16, f64, f64)> {
    let [_, n, _] = logits.dims();
    if n == 0 {
        return Vec::new();
    }
    let rows = logits.clone().narrow(0, 0, 1).reshape([n, TB_VOCAB]);
    let logp = log_softmax(rows, 1);
    let probs = logp.clone().exp();
    let zero_probs = probs.clone().lower_equal_elem(0.0);
    let entropy = (probs * logp.clone())
        .mask_fill(zero_probs, 0.0)
        .sum_dim(1)
        .neg()
        .clamp_min(0.0)
        .reshape([n]);
    let real_logp = logp.narrow(1, 0, usize::from(MASK_ID));
    let (max_logp, argmax) = real_logp.max_dim_with_indices(1);
    let max_p = max_logp.reshape([n]).exp();
    let args: Vec<i64> = argmax
        .reshape([n])
        .into_data()
        .convert::<i64>()
        .iter()
        .collect();
    let scalars: Vec<f32> = Tensor::cat(vec![max_p, entropy], 0)
        .into_data()
        .convert::<f32>()
        .iter()
        .collect();
    (0..n)
        .map(|i| {
            let tok = u16::try_from(args[i]).unwrap_or(0);
            (tok, f64::from(scalars[i]), f64::from(scalars[n + i]))
        })
        .collect()
}

fn ids_i64(ids: &[u16]) -> Vec<i64> {
    ids.iter().map(|t| i64::from(*t)).collect()
}

/// What one denoising window produced.
struct WindowOutcome {
    block_tokens: Vec<u16>,
    /// `(offset within block, max-probability at commit)`.
    confidences: Vec<(usize, f64)>,
    steps_used: usize,
    /// `(absolute position, new token)` staged for the committed tail.
    halo_edits: Vec<(usize, u16)>,
}

/// Where the denoising window sits: the block, plus optional halo on each
/// side.
struct Window {
    start: usize,
    len: usize,
    halo_left: usize,
    halo_right: usize,
}

/// One denoising window: `[optional halo-left] [block] [optional halo-right]`,
/// decoded against the committed prefix in the cache. The block's positions
/// start absorbed and are revealed either at the confidence threshold or, when
/// nothing clears it, one leader at a time; a block always commits complete.
fn denoise_window<B: Backend<FloatElem = f32>>(
    model: &TokenBlockModel<B>,
    cfg: &TbConfig,
    device: &B::Device,
    committed: &[u16],
    cache: &mut TbKvCache<B>,
    window: &Window,
    stats: &mut DecodeStats,
) -> Result<WindowOutcome> {
    let block_start = window.start;
    let block_len = window.len;
    let halo_left = window.halo_left;
    let window_start = block_start - halo_left;
    let window_end = (block_start + block_len + window.halo_right).min(cfg.context);
    let mut window_tokens: Vec<u16> = committed[window_start..block_start].to_vec();
    window_tokens.extend(std::iter::repeat_n(MASK_ID, block_len));
    window_tokens.extend(std::iter::repeat_n(
        MASK_ID,
        window_end - block_start - block_len,
    ));
    let window = &mut window_tokens;
    let mut revealed = vec![false; window.len()];
    revealed[..halo_left].fill(true); // the committed tail participates as itself
    let mut steps_used = 0usize;
    let mut confidences: Vec<(usize, f64)> = Vec::new();
    let mut halo_edits: Vec<(usize, u16)> = Vec::new();
    let block_span = halo_left..(halo_left + block_len).min(window.len());

    for step in 0..cfg.decode_steps {
        if revealed[block_span.clone()].iter().all(|r| *r) {
            break;
        }
        steps_used += 1;
        cache.truncate(window_start);
        let ids = ids_i64(window);
        let tokens =
            Tensor::<B, 1, Int>::from_ints(ids.as_slice(), device).reshape([1, window.len()]);
        let logits = model.forward_cached(tokens, cache);
        stats.forwards += 1;
        let summary = summarize_rows(&logits);
        let mut best: Option<(usize, f64, u16)> = None;
        let mut any_revealed = false;
        for i in block_span.clone() {
            if revealed[i] {
                continue;
            }
            let (tok, conf, _) = summary[i];
            if conf >= cfg.confidence_threshold {
                window[i] = tok;
                revealed[i] = true;
                confidences.push((i - halo_left, conf));
                any_revealed = true;
            } else if best.is_none_or(|(_, c, _)| conf > c) {
                best = Some((i, conf, tok));
            }
        }
        // Fast-dLLM's dead-stop rule: if nothing cleared the threshold, the
        // single most confident masked position reveals anyway so the loop
        // cannot spin on a block the model is uniformly unsure about.
        if !any_revealed {
            if let Some((i, conf, tok)) = best {
                window[i] = tok;
                revealed[i] = true;
                confidences.push((i - halo_left, conf));
            }
        }
        // On the window's final pass, stage halo-left revisions: the
        // committed tail may be rewritten once, and only once, and only
        // where the model is confident in the replacement.
        if step + 1 == cfg.decode_steps {
            for i in 0..halo_left {
                let (tok, conf, _) = summary[i];
                if tok != window[i]
                    && conf >= cfg.edit_threshold
                    && stats.flips.get(&(window_start + i)).copied().unwrap_or(0) < 1
                {
                    halo_edits.push((window_start + i, tok));
                }
            }
        }
    }
    // Steps exhausted: reveal whatever is still masked at the argmax, so the
    // block always commits complete.
    if !revealed.iter().all(|r| *r) {
        cache.truncate(window_start);
        let ids = ids_i64(window);
        let tokens =
            Tensor::<B, 1, Int>::from_ints(ids.as_slice(), device).reshape([1, window.len()]);
        let logits = model.forward_cached(tokens, cache);
        stats.forwards += 1;
        let summary = summarize_rows(&logits);
        for i in 0..window.len() {
            if !revealed[i] {
                let (tok, conf, _) = summary[i];
                window[i] = tok;
                if block_span.contains(&i) {
                    confidences.push((i - halo_left, conf));
                }
            }
        }
    }
    Ok(WindowOutcome {
        block_tokens: window[block_span].to_vec(),
        confidences,
        steps_used,
        halo_edits,
    })
}

/// Generate up to `total_len` tokens, one block at a time. The prompt is
/// committed clean; every later position is absorbed and denoised. Greedy
/// only: the substrate's measurements want determinism.
pub fn generate<B: Backend<FloatElem = f32>>(
    model: &TokenBlockModel<B>,
    cfg: &TbConfig,
    device: &B::Device,
    prompt: &[u16],
    total_len: usize,
    plan: &DecodePlan,
) -> Result<(Vec<u16>, DecodeStats)> {
    anyhow::ensure!(
        total_len >= prompt.len() && total_len <= cfg.context,
        "generation length {total_len} must be within {}..={}",
        prompt.len(),
        cfg.context
    );
    // A zero-size block never advances `pos`: the loop below would spin.
    if let Sizing::Fixed(len) = plan.sizing {
        anyhow::ensure!(len >= 1, "fixed block size must be at least 1, got {len}");
    }
    let mut committed: Vec<u16> = prompt.to_vec();
    let mut cache = TbKvCache::<B>::new(cfg.num_layers);
    let mut stats = DecodeStats::default();

    // The prompt is a real part of the prefix: its keys and values belong in
    // the cache, paid for honestly.
    if !prompt.is_empty() {
        let ids = ids_i64(prompt);
        let tokens =
            Tensor::<B, 1, Int>::from_ints(ids.as_slice(), device).reshape([1, prompt.len()]);
        model.forward_cached(tokens, &mut cache);
        stats.forwards += 1;
    }

    let mut pos = committed.len();
    while pos < total_len {
        // -- size the block ------------------------------------------------
        // Blocks are clamped to `total_len`, not the context: "up to
        // `total_len`" is a promise, and overshooting it handed larger-block
        // plans longer continuations, so plan comparisons scored different
        // lengths.
        let (size, difficulty, halo_len) = match plan.sizing {
            Sizing::Fixed(len) => {
                let len = len.min(total_len - pos);
                (len, 0.0, 0)
            }
            Sizing::Entropy => {
                let scout_len = cfg.max_block.min(cfg.context - pos);
                cache.truncate(pos);
                let scout = vec![MASK_ID; scout_len];
                let ids = ids_i64(&scout);
                let tokens =
                    Tensor::<B, 1, Int>::from_ints(ids.as_slice(), device).reshape([1, scout_len]);
                let logits = model.forward_cached(tokens, &mut cache);
                stats.forwards += 1;
                stats.sizing_forwards += 1;
                cache.truncate(pos); // the scout's keys and values are not settled
                let summary = summarize_rows(&logits);
                let entropies: Vec<f64> = summary.iter().map(|(_, _, h)| *h).collect();
                let difficulty = bidirectional_cumulative_entropy(&entropies, 0, scout_len)
                    / (TB_VOCAB as f64).ln();
                let mut halo_len = 0usize;
                if plan.halo && difficulty >= cfg.halo_threshold {
                    // The halo re-opens *generated* tail tokens only: the
                    // prompt is the caller's input, never a revision target.
                    halo_len = ((difficulty * cfg.halo_max as f64).ceil() as usize)
                        .min(cfg.halo_max)
                        .min(pos - prompt.len());
                }
                (
                    size_from_difficulty(difficulty, cfg.min_block, cfg.max_block)
                        .min(total_len - pos),
                    difficulty,
                    halo_len,
                )
            }
        };

        // -- denoise the block (with its optional halo) ---------------------
        let halo_right = halo_len.min((cfg.context - pos - size).min(cfg.max_block));
        let outcome = denoise_window(
            model,
            cfg,
            device,
            &committed,
            &mut cache,
            &Window {
                start: pos,
                len: size,
                halo_left: halo_len,
                halo_right,
            },
            &mut stats,
        )?;
        stats.blocks.push(BlockStat {
            start: pos,
            size,
            difficulty,
            halo_len,
            halo_edits: 0,
            revision_edits: 0,
            steps_used: outcome.steps_used,
            committed_confidence: outcome.confidences,
        });

        // -- staged halo edits, then the commit forward ---------------------
        // Edits are applied to the committed tail *before* the block's keys
        // and values are fixed, so nothing in the cache is ever computed from
        // a token that no longer exists.
        let last_block = &mut stats.blocks;
        for (abs, tok) in &outcome.halo_edits {
            if committed[*abs] != *tok && stats.flips.get(abs).copied().unwrap_or(0) < 1 {
                committed[*abs] = *tok;
                if let Some(block_stat) = last_block.last_mut() {
                    block_stat.halo_edits += 1;
                }
                stats.flips.entry(*abs).and_modify(|c| *c += 1).or_insert(1);
            }
        }
        if halo_len > 0 {
            // The halo tail's keys and values were last computed by the
            // window forward, attending to the masked block and the peek —
            // positions a committed block never sees under block-causal
            // attention — and an edit also invalidates the earlier positions
            // of its block, which attended to the old token (re-forwarding
            // from the first edit alone left those stale). Rebuild every
            // block the halo touched, one block per chunk, exactly as
            // block-by-block decoding computed them.
            let rebuilt = rebuild_blocks(
                model,
                device,
                &committed,
                &mut cache,
                &stats.blocks,
                pos - halo_len,
            );
            stats.forwards += rebuilt;
        }
        cache.truncate(pos);
        let ids = ids_i64(&outcome.block_tokens);
        let tokens = Tensor::<B, 1, Int>::from_ints(ids.as_slice(), device)
            .reshape([1, outcome.block_tokens.len()]);
        model.forward_cached(tokens, &mut cache);
        stats.forwards += 1;
        committed.extend_from_slice(&outcome.block_tokens);
        pos += size;

        // -- routine bounded revision (plan item 2) ------------------------
        // Gated on the block's entropy signal, not unconditional: revising
        // every block reintroduces full-sequence-diffusion cost. A block whose
        // difficulty did not reach the uncertainty threshold is left alone.
        if plan.revision_blocks > 0 && difficulty >= cfg.halo_threshold {
            let edits = revision_pass(
                model,
                cfg,
                device,
                &mut committed,
                &mut cache,
                &mut stats,
                plan.revision_blocks,
            )?;
            if let Some(last) = stats.blocks.last_mut() {
                last.revision_edits = edits;
            }
        } else if plan.revision_blocks > 0 {
            // Record that the gate declined, so the cost accounting stays
            // honest (a zero-edit pass that never ran is not a revision pass).
            if let Some(last) = stats.blocks.last_mut() {
                last.revision_edits = 0;
            }
        }

        // Stop early at end-of-sequence: further blocks would be padding.
        if committed.last() == Some(&Special::Eos.id()) {
            break;
        }
    }
    Ok((committed, stats))
}

/// Re-predict the last `blocks` blocks once with full bidirectional attention
/// and apply disagreements above the edit threshold. Returns the number of
/// applied edits. The window is bounded by construction — a growing window is
/// how block diffusion stops being block diffusion.
fn revision_pass<B: Backend<FloatElem = f32>>(
    model: &TokenBlockModel<B>,
    cfg: &TbConfig,
    device: &B::Device,
    committed: &mut [u16],
    cache: &mut TbKvCache<B>,
    stats: &mut DecodeStats,
    blocks: usize,
) -> Result<usize> {
    // The window is the last `blocks` *generated* blocks, by their actual
    // sizes. `blocks * max_block` over-reached whenever blocks were smaller
    // than the ceiling -- into earlier blocks and, early on, into the prompt,
    // which the pass then "revised" (the returned sequence no longer began
    // with the caller's prompt). Still bounded by `blocks * max_block`.
    let window_len = stats
        .blocks
        .iter()
        .rev()
        .take(blocks)
        .map(|b| b.size)
        .sum::<usize>()
        .min(committed.len());
    if window_len == 0 {
        return Ok(0);
    }
    let start = committed.len() - window_len;
    cache.truncate(start);
    let ids = ids_i64(&committed[start..]);
    let tokens = Tensor::<B, 1, Int>::from_ints(ids.as_slice(), device).reshape([1, window_len]);
    let logits = model.forward_cached(tokens, cache);
    stats.forwards += 1;
    stats.revision_forwards += 1;
    let summary = summarize_rows(&logits);
    let mut edits = 0usize;
    for (i, (tok, conf, _)) in summary.iter().enumerate() {
        let abs = start + i;
        if *conf >= cfg.edit_threshold && *tok != committed[abs] {
            // Thrash guard: a position that already changed once this
            // generation is not revised again. Flipping the same token back
            // and forth across later blocks is an instability, not a feature.
            if stats.flips.get(&abs).copied().unwrap_or(0) >= 1 {
                continue;
            }
            stats.flips.entry(abs).and_modify(|c| *c += 1).or_insert(1);
            committed[abs] = *tok;
            edits += 1;
        }
    }
    let window_blocks = stats.blocks.iter().rev().take(blocks).count();
    if edits > 0 || window_blocks > 1 {
        // The cache now holds keys and values for tokens that no longer
        // exist, and — for a window of several blocks — keys and values
        // that attended across block boundaries in the bidirectional pass.
        // Rebuild block by block, as decoding computed them. (A one-block
        // window with no edits already holds exactly the commit forward.)
        let rebuilt = rebuild_blocks(model, device, committed, cache, &stats.blocks, start);
        stats.forwards += rebuilt;
        stats.revision_forwards += rebuilt;
    }
    Ok(edits)
}

/// Re-forward every committed block that ends after position `from`, one
/// block per chunk, so the cache holds exactly what block-by-block decoding
/// computes (bidirectional inside a block, causal across blocks). Blocks are
/// the generated ones in `blocks`; only those wholly inside `committed`
/// count. Returns the forwards spent.
fn rebuild_blocks<B: Backend<FloatElem = f32>>(
    model: &TokenBlockModel<B>,
    device: &B::Device,
    committed: &[u16],
    cache: &mut TbKvCache<B>,
    blocks: &[BlockStat],
    from: usize,
) -> usize {
    let spans: Vec<(usize, usize)> = blocks
        .iter()
        .map(|b| (b.start, b.start + b.size))
        .filter(|(_, end)| *end > from && *end <= committed.len())
        .collect();
    let Some(&(first_start, _)) = spans.first() else {
        return 0;
    };
    cache.truncate(first_start);
    for &(start, end) in &spans {
        let ids = ids_i64(&committed[start..end]);
        let tokens =
            Tensor::<B, 1, Int>::from_ints(ids.as_slice(), device).reshape([1, end - start]);
        model.forward_cached(tokens, cache);
    }
    spans.len()
}

// -- training --------------------------------------------------------------

/// One corrupted training window: input tokens (some absorbed), the clean
/// targets, and the loss mask (1.0 where the position was absorbed).
#[derive(Debug, Clone)]
pub struct Corrupted {
    pub input: Vec<u16>,
    pub target: Vec<u16>,
    pub mask: Vec<f32>,
}

/// Absorb each token with probability equal to its noise level, one
/// independent level per token — the linear schedule BD3-LM trains with.
pub fn corrupt(tokens: &[u16], rng: &mut StdRng) -> Corrupted {
    let mut input = tokens.to_vec();
    let mut mask = vec![0.0f32; tokens.len()];
    for (i, t) in input.iter_mut().enumerate() {
        let level: f64 = rng.random::<f64>();
        if rng.random::<f64>() < level {
            *t = MASK_ID;
            mask[i] = 1.0;
        }
    }
    Corrupted {
        input,
        target: tokens.to_vec(),
        mask,
    }
}

/// Weighted cross-entropy over absorbed positions: the substrate's objective.
pub fn denoising_loss<B: Backend<FloatElem = f32>>(
    model: &TokenBlockModel<B>,
    input: Tensor<B, 2, Int>,
    target: Tensor<B, 2, Int>,
    mask: Tensor<B, 2>,
    block_len: usize,
) -> Tensor<B, 1> {
    let [b, n] = input.dims();
    let bias = block_causal_bias::<B>(n, block_len, &input.device());
    let logits = model.forward(input, &bias);
    let flat_logits = logits.reshape([b * n, TB_VOCAB]);
    let flat_target = target.reshape([b * n, 1]);
    let logp = log_softmax(flat_logits, 1);
    let nll = -logp.gather(1, flat_target).squeeze_dim::<1>(1);
    let keep = mask.reshape([b * n]);
    let counted = keep.clone().sum().clamp_min(1.0);
    (nll * keep).sum() / counted
}

/// Per-row masked mean cross-entropy `[b]`, matching the unbatched
/// single-window [`denoising_loss`] definition for every window in a batch.
fn per_row_denoising_loss<B: Backend<FloatElem = f32>>(
    model: &TokenBlockModel<B>,
    input: Tensor<B, 2, Int>,
    target: Tensor<B, 2, Int>,
    mask: Tensor<B, 2>,
    block_len: usize,
) -> Tensor<B, 1> {
    let [b, n] = input.dims();
    let bias = block_causal_bias::<B>(n, block_len, &input.device());
    let logits = model.forward(input, &bias);
    let flat_logits = logits.reshape([b * n, TB_VOCAB]);
    let flat_target = target.reshape([b * n, 1]);
    let logp = log_softmax(flat_logits, 1);
    let nll = -logp.gather(1, flat_target).squeeze_dim::<1>(1);
    let nll_2d = nll.reshape([b, n]);
    let keep = mask.reshape([b, n]);
    let row_sum = (nll_2d * keep.clone()).sum_dim(1).reshape([b]);
    let row_cnt = keep.sum_dim(1).reshape([b]).clamp_min(1.0);
    row_sum / row_cnt
}

/// Maximum number of validation windows batched together in one forward.
const EVAL_BATCH_SIZE: usize = 32;

/// Decoupled weight-decay mapper that touches rank-2 matrix parameters only,
/// preserving parameter ids and `require_grad` flags without building an
/// autodiff node: the scale is applied on the inner backend and the result
/// re-enters autodiff as a fresh leaf (the way `Param::from_inner` does).
struct WeightDecay2dMapper {
    scale: f64,
}

impl<B: AutodiffBackend<FloatElem = f32>> ModuleMapper<B> for WeightDecay2dMapper {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<B, D>>) -> Param<Tensor<B, D>> {
        if D != 2 {
            return param;
        }
        param.map(|tensor| {
            let require_grad = tensor.is_require_grad();
            Tensor::<B, D>::from_inner(tensor.inner().mul_scalar(self.scale))
                .set_require_grad(require_grad)
        })
    }
}

enum ActiveLr {
    Constant,
    Cosine(crate::schedule::LrSchedule),
    Wsd(crate::schedule::Wsd),
}

/// Default AdamW weight decay matching Burn's `AdamWConfig::new()`.
const DEFAULT_ADAMW_WEIGHT_DECAY: f64 = 1e-4;

/// Non-overlapping `context`-length windows; the remainder is dropped rather
/// than padded — a padded position is a trained-on lie.
pub fn build_windows(stream: &[u16], context: usize) -> Vec<Vec<u16>> {
    if context == 0 {
        // `chunks(0)` panics; a zero-length window holds nothing to train on.
        return Vec::new();
    }
    stream
        .chunks(context)
        .filter(|w| w.len() == context)
        .map(<[u16]>::to_vec)
        .collect()
}

/// Summary of a training run. `val_curve` is the convergence evidence: loss
/// against steps, on windows the trainer never optimized.
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct TbTrainReport {
    pub steps_run: usize,
    pub train_curve: Vec<(usize, f64)>,
    pub val_curve: Vec<(usize, f64)>,
    pub final_val_loss: f64,
    pub final_val_bpb: f64,
    pub seconds: f64,
}

/// The training loop's knobs, grouped so the signature stays readable.
#[derive(Debug, Clone, Copy)]
pub struct TbTrainParams {
    pub steps: usize,
    pub batch_size: usize,
    pub lr: f64,
    pub eval_every: usize,
    pub seed: u64,
}

/// Train the substrate with AdamW. Deterministic under a fixed seed.
pub fn train_model<B: AutodiffBackend<FloatElem = f32>>(
    config: &TbConfig,
    device: &B::Device,
    train_windows: &[Vec<u16>],
    val_windows: &[Vec<u16>],
    params: &TbTrainParams,
) -> Result<(TokenBlockModel<B>, TbTrainReport)> {
    let TbTrainParams {
        steps,
        batch_size,
        lr,
        eval_every,
        seed,
    } = *params;
    config.validate()?;
    anyhow::ensure!(!train_windows.is_empty(), "no training windows");
    anyhow::ensure!(!val_windows.is_empty(), "no validation windows");
    anyhow::ensure!(
        eval_every >= 1,
        "eval_every ({eval_every}) must be at least 1"
    );
    anyhow::ensure!(
        batch_size >= 1,
        "batch_size ({batch_size}) must be at least 1"
    );
    // Every window is reshaped to `[_, context]` and embedded: a wrong length
    // or an id past the real vocabulary (the mask id included) would panic
    // deep inside the backend or train on a lie, so both are named here.
    for (split, windows) in [("train", train_windows), ("validation", val_windows)] {
        for (i, window) in windows.iter().enumerate() {
            anyhow::ensure!(
                window.len() == config.context,
                "{split} window {i} has {} tokens, not context {}",
                window.len(),
                config.context
            );
            anyhow::ensure!(
                window.iter().all(|t| usize::from(*t) < VOCAB_SIZE),
                "{split} window {i} holds an id outside the {VOCAB_SIZE}-token vocabulary"
            );
        }
    }
    let lr_schedule = match config.lr_policy {
        TbLrPolicy::Constant => ActiveLr::Constant,
        TbLrPolicy::Cosine => ActiveLr::Cosine(crate::schedule::LrSchedule::cosine(lr, steps)),
        TbLrPolicy::Wsd => ActiveLr::Wsd(crate::schedule::Wsd::from_fractions(
            lr, steps, 0.8, 0.2, 0.1,
        )?),
    };
    let wd_coeff = config.weight_decay.unwrap_or(DEFAULT_ADAMW_WEIGHT_DECAY);
    let optim_wd = if config.wd_2d_only { 0.0 } else { wd_coeff };
    let mut model = TokenBlockModel::<B>::new(config, device)?;
    let mut optim = AdamWConfig::new().with_weight_decay(optim_wd as f32).init();
    let mut rng = StdRng::seed_from_u64(seed);
    // Validation corruption comes from its own stream, re-seeded for every
    // evaluation: each point on the curve scores the *same* corrupted
    // windows (so points are comparable), and evaluating never advances the
    // training stream (so `eval_every` cannot change which batches train).
    let eval_seed = seed ^ 0x005e_ed0f_e7a1_u64;
    let mut report = TbTrainReport::default();
    let started = Instant::now();
    let n = config.context;
    for step in 0..steps {
        let mut input = Vec::with_capacity(batch_size * n);
        let mut target = Vec::with_capacity(batch_size * n);
        let mut mask = Vec::with_capacity(batch_size * n);
        for _ in 0..batch_size {
            let idx = rng.random_range(0..train_windows.len());
            let c = corrupt(&train_windows[idx], &mut rng);
            input.extend_from_slice(&c.input);
            target.extend_from_slice(&c.target);
            mask.extend_from_slice(&c.mask);
        }
        let input =
            Tensor::<B, 1, Int>::from_ints(input.as_slice(), device).reshape([batch_size, n]);
        let target =
            Tensor::<B, 1, Int>::from_ints(target.as_slice(), device).reshape([batch_size, n]);
        let mask = Tensor::<B, 1>::from_floats(mask.as_slice(), device).reshape([batch_size, n]);
        let is_log_step = step % eval_every == 0 || step + 1 == steps;
        let loss = denoising_loss(&model, input, target, mask, config.block_len);
        let train_loss = if is_log_step {
            Some(loss.clone().into_scalar() as f64)
        } else {
            None
        };
        let mut grads = GradientsParams::from_grads(loss.backward(), &model);
        if let Some(max_norm) = config.clip_norm {
            let norm = crate::quality::global_grad_norm(&model, &grads);
            crate::schedule::clip_gradients(&mut grads, &model, norm, max_norm as f32);
        }
        let step_lr = match &lr_schedule {
            ActiveLr::Constant => lr,
            ActiveLr::Cosine(s) => s.at(step),
            ActiveLr::Wsd(w) => w.at(step),
        };
        if config.wd_2d_only {
            let scale = (1.0 - step_lr * wd_coeff).max(0.0);
            let mut mapper = WeightDecay2dMapper { scale };
            model = model.map(&mut mapper);
        }
        model = optim.step(step_lr, model, grads);
        if let Some(train_loss) = train_loss {
            let val_loss = evaluate_loss(
                config,
                &model,
                device,
                val_windows,
                &mut StdRng::seed_from_u64(eval_seed),
            );
            report.train_curve.push((step, train_loss));
            report.val_curve.push((step, val_loss));
        }
    }
    report.steps_run = steps;
    let final_val = evaluate_loss(
        config,
        &model,
        device,
        val_windows,
        &mut StdRng::seed_from_u64(eval_seed),
    );
    report.final_val_loss = final_val;
    report.final_val_bpb = final_val / 2f64.ln();
    report.seconds = started.elapsed().as_secs_f64();
    Ok((model, report))
}

/// Mean denoising loss over the validation windows on the inner (no-grad)
/// backend, batched in chunks of [`EVAL_BATCH_SIZE`], deterministic corruption.
pub fn evaluate_loss<B: AutodiffBackend<FloatElem = f32>>(
    config: &TbConfig,
    model: &TokenBlockModel<B>,
    device: &B::Device,
    val_windows: &[Vec<u16>],
    rng: &mut StdRng,
) -> f64 {
    let inner = model.valid();
    evaluate_loss_inner(config, &inner, device, val_windows, rng)
}

/// Batched inner-backend mean denoising loss over `val_windows`, matching the
/// per-window average of [`denoising_loss`] under deterministic corruption.
pub fn evaluate_loss_inner<B: Backend<FloatElem = f32>>(
    config: &TbConfig,
    model: &TokenBlockModel<B>,
    device: &B::Device,
    val_windows: &[Vec<u16>],
    rng: &mut StdRng,
) -> f64 {
    if val_windows.is_empty() {
        return 0.0;
    }
    let n = config.context;
    let mut total = 0.0f64;
    for chunk in val_windows.chunks(EVAL_BATCH_SIZE) {
        let b = chunk.len();
        let mut input = Vec::with_capacity(b * n);
        let mut target = Vec::with_capacity(b * n);
        let mut mask = Vec::with_capacity(b * n);
        for window in chunk {
            let c = corrupt(window, rng);
            input.extend(c.input.iter().map(|t| i64::from(*t)));
            target.extend(c.target.iter().map(|t| i64::from(*t)));
            mask.extend_from_slice(&c.mask);
        }
        let input = Tensor::<B, 1, Int>::from_ints(input.as_slice(), device).reshape([b, n]);
        let target = Tensor::<B, 1, Int>::from_ints(target.as_slice(), device).reshape([b, n]);
        let mask = Tensor::<B, 1>::from_floats(mask.as_slice(), device).reshape([b, n]);
        let chunk_sum = per_row_denoising_loss(model, input, target, mask, config.block_len).sum();
        total += chunk_sum.into_scalar() as f64;
    }
    total / val_windows.len() as f64
}

// -- certificates ----------------------------------------------------------

/// The `tokenblocks` certificate group. Every structural claim this module
/// makes is pinned here, in the crate's one place for load-bearing identity
/// checks.
pub fn certificates() -> Vec<crate::verify::Certificate> {
    use crate::verify::Certificate;
    type Nd = burn_ndarray::NdArray<f32>;
    let device = Default::default();

    // 1. The block-causal mask refuses future positions, exactly.
    let (n, len) = (16usize, 4usize);
    let flat = host_block_causal_mask(n, len);
    let mut violations = 0.0f64;
    for i in 0..n {
        for j in 0..n {
            let future = TbConfig::block_of(j, len) > TbConfig::block_of(i, len);
            let allowed = flat[i * n + j] == 0.0;
            if future == allowed {
                violations += 1.0;
            }
        }
    }

    // 2. Difficulty sizing stays inside its band for every input class.
    let mut out_of_band = 0.0f64;
    let (min_b, max_b) = (4usize, 12usize);
    for d in [0.0, -3.0, 0.25, 0.5, 0.9, 1.0, 42.0, f64::NAN] {
        let s = size_from_difficulty(d, min_b, max_b);
        if s < min_b || s > max_b {
            out_of_band += 1.0;
        }
    }

    // 3. Bidirectional cumulative entropy matches a hand computation:
    //    forward: 2*0.5 + 1.0 + 0.0 = 2.0; backward: 0.5 + 1.0 + 2*0.0 = 1.5;
    //    each pass's weight total: (3-1) + 2 = 4; mean: (2/4 + 1.5/4)/2 =
    //    0.4375. And the property the hand number alone cannot pin (the old
    //    normalizer passed a hand computation written with the same mistake):
    //    a constant-entropy window scores that constant at every length.
    let got = bidirectional_cumulative_entropy(&[0.5, 1.0, 0.0, 2.0], 0, 3);
    let constant_residual = (1..=8)
        .map(|len| (bidirectional_cumulative_entropy(&vec![0.7; len], 0, len) - 0.7).abs())
        .fold(0.0f64, f64::max);
    let entropy_residual = (got - 0.4375).abs().max(constant_residual);

    // 4. Prefix invariance: logits on blocks 0..k are unchanged when a later
    //    block's tokens change. Block-causal attention cannot see them.
    let config = TbConfig::tiny();
    let prefix_residual = match TokenBlockModel::<Nd>::new(&config, &device) {
        Err(err) => {
            eprintln!("verify: tokenblocks/prefix_invariance: {err:#}");
            f64::INFINITY
        }
        Ok(model) => {
            let seq: Vec<u16> = (0..config.context).map(|i| (i % 200) as u16).collect();
            // Perturb exactly the final block, and compare only strictly
            // earlier blocks. Perturbing from context - max_block would cross
            // a block boundary (positions in the compared region can share a
            // block with perturbed positions), and the model is then RIGHT to
            // differ — that mistake is why the certificate once failed.
            let mut perturbed = seq.clone();
            for token in &mut perturbed[config.context - config.block_len..] {
                *token = (*token + 37) % 200;
            }
            let bias = block_causal_bias::<Nd>(config.context, config.block_len, &device);
            let la = model.forward(
                Tensor::<Nd, 1, Int>::from_ints(seq.as_slice(), &device)
                    .reshape([1, config.context]),
                &bias,
            );
            let lb = model.forward(
                Tensor::<Nd, 1, Int>::from_ints(perturbed.as_slice(), &device)
                    .reshape([1, config.context]),
                &bias,
            );
            let seen = config.context - config.block_len;
            let da: Vec<f32> = la
                .narrow(1, 0, seen)
                .into_data()
                .convert::<f32>()
                .iter()
                .collect();
            let db: Vec<f32> = lb
                .narrow(1, 0, seen)
                .into_data()
                .convert::<f32>()
                .iter()
                .collect();
            da.iter()
                .zip(db.iter())
                .map(|(a, b)| ((*a - *b) as f64).abs())
                .fold(0.0f64, f64::max)
        }
    };

    // 5. Cache equivalence: block-by-block decoding with the key/value cache
    //    reproduces the one-shot forward over the whole sequence.
    let cache_residual = match TokenBlockModel::<Nd>::new(&config, &device) {
        Err(err) => {
            eprintln!("verify: tokenblocks/kv_cache: {err:#}");
            f64::INFINITY
        }
        Ok(model) => {
            let seq: Vec<u16> = (0..config.context).map(|i| (i % 200) as u16).collect();
            let bias = block_causal_bias::<Nd>(config.context, config.block_len, &device);
            let one_shot = model.forward(
                Tensor::<Nd, 1, Int>::from_ints(seq.as_slice(), &device)
                    .reshape([1, config.context]),
                &bias,
            );
            let mut cache = TbKvCache::<Nd>::new(config.num_layers);
            let mut cached: Option<Tensor<Nd, 3>> = None;
            let mut offset = 0usize;
            while offset < config.context {
                let end = (offset + config.block_len).min(config.context);
                let ids = ids_i64(&seq[offset..end]);
                let tokens = Tensor::<Nd, 1, Int>::from_ints(ids.as_slice(), &device)
                    .reshape([1, end - offset]);
                let out = model.forward_cached(tokens, &mut cache);
                cached = Some(match cached {
                    None => out,
                    Some(prev) => Tensor::cat(vec![prev, out], 1),
                });
                offset = end;
            }
            match cached {
                None => f64::INFINITY,
                Some(c) => {
                    let a: Vec<f32> = c.into_data().convert::<f32>().iter().collect();
                    let b: Vec<f32> = one_shot.into_data().convert::<f32>().iter().collect();
                    a.iter()
                        .zip(b.iter())
                        .map(|(x, y)| ((*x - *y) as f64).abs())
                        .fold(0.0f64, f64::max)
                }
            }
        }
    };

    // 6. Attention scaling unit variance: construct Hadamard-backed Q=[H;-H]
    //    and K=H across d in {8, 16, 32, 64}. Every coordinate is in {-1, +1}
    //    and H * H^T = d * I_d, so pre-mask scores have exact mean 0 and exact
    //    unscaled variance d, whereas `TokenBlockModel::attention_scores` with
    //    `scaled_attn: true` gives exact variance 1.0.
    let scaling_residual = {
        let mut worst = 0.0f64;
        for d in [8usize, 16, 32, 64] {
            let h = hadamard_flat(d);
            let mut q_flat = h.clone();
            q_flat.extend(h.iter().map(|v| -*v));
            let q =
                Tensor::<Nd, 1>::from_floats(q_flat.as_slice(), &device).reshape([1, 1, 2 * d, d]);
            let k = Tensor::<Nd, 1>::from_floats(h.as_slice(), &device).reshape([1, 1, d, d]);
            let cfg_scaled = TbConfig {
                hidden_size: d,
                num_heads: 1,
                intermediate_size: d * 2,
                scaled_attn: true,
                ..TbConfig::tiny()
            };
            let cfg_unscaled = TbConfig {
                scaled_attn: false,
                ..cfg_scaled.clone()
            };
            match (
                TokenBlockModel::<Nd>::new(&cfg_scaled, &device),
                TokenBlockModel::<Nd>::new(&cfg_unscaled, &device),
            ) {
                (Ok(m_scaled), Ok(m_unscaled)) => {
                    let s_scaled: Vec<f32> = m_scaled
                        .attention_scores(q.clone(), k.clone())
                        .into_data()
                        .convert::<f32>()
                        .iter()
                        .collect();
                    let s_unscaled: Vec<f32> = m_unscaled
                        .attention_scores(q, k)
                        .into_data()
                        .convert::<f32>()
                        .iter()
                        .collect();
                    let var_of = |xs: &[f32]| -> f64 {
                        let mean = xs.iter().map(|v| f64::from(*v)).sum::<f64>() / xs.len() as f64;
                        xs.iter()
                            .map(|v| {
                                let delta = f64::from(*v) - mean;
                                delta * delta
                            })
                            .sum::<f64>()
                            / xs.len() as f64
                    };
                    let var_scaled = var_of(&s_scaled);
                    let var_unscaled = var_of(&s_unscaled);
                    worst = worst
                        .max((var_scaled - 1.0).abs())
                        .max((var_unscaled - d as f64).abs());
                }
                (Err(err), _) | (_, Err(err)) => {
                    eprintln!(
                        "verify: tokenblocks/attention_scaling_unit_variance (d={d}): {err:#}"
                    );
                    worst = f64::INFINITY;
                }
            }
        }
        worst
    };

    // 7. Preallocated `slice_assign` KV cache reproduces a reference
    //    `Tensor::cat` cached forward bit-for-bit across growth boundaries
    //    and mid-stream truncation/overwrite.
    let prealloc_kv_residual = match TokenBlockModel::<Nd>::new(&config, &device) {
        Err(err) => {
            eprintln!("verify: tokenblocks/prealloc_kv_matches_cat: {err:#}");
            f64::INFINITY
        }
        Ok(model) => {
            let seq: Vec<u16> = (0..config.context).map(|i| (i % 200) as u16).collect();
            let mut prealloc_cache = TbKvCache::<Nd>::new(config.num_layers);
            let mut cat_k: Vec<Option<Tensor<Nd, 4>>> = vec![None; config.num_layers];
            let mut cat_v: Vec<Option<Tensor<Nd, 4>>> = vec![None; config.num_layers];
            let mut cat_len = 0usize;
            let mut worst = 0.0f64;

            let mut run_step = |chunk: &[u16], trunc: Option<usize>| {
                if let Some(upto) = trunc {
                    prealloc_cache.truncate(upto);
                    cat_len = upto.min(cat_len);
                    for i in 0..config.num_layers {
                        cat_k[i] = match &cat_k[i] {
                            Some(k) if cat_len > 0 => Some(k.clone().narrow(2, 0, cat_len)),
                            _ => None,
                        };
                        cat_v[i] = match &cat_v[i] {
                            Some(v) if cat_len > 0 => Some(v.clone().narrow(2, 0, cat_len)),
                            _ => None,
                        };
                    }
                }
                let ids = ids_i64(chunk);
                let tokens = Tensor::<Nd, 1, Int>::from_ints(ids.as_slice(), &device)
                    .reshape([1, chunk.len()]);
                let out_pre = model.forward_cached(tokens.clone(), &mut prealloc_cache);
                let out_cat =
                    forward_cached_cat_ref(&model, tokens, &mut cat_k, &mut cat_v, &mut cat_len);
                let a: Vec<f32> = out_pre.into_data().convert::<f32>().iter().collect();
                let b: Vec<f32> = out_cat.into_data().convert::<f32>().iter().collect();
                for (x, y) in a.iter().zip(b.iter()) {
                    worst = worst.max(f64::from((x - y).abs()));
                }
            };

            let mut pos = 0usize;
            for step_len in [6usize, 3, 5, 7, 4, 8, 9, 6] {
                let end = (pos + step_len).min(seq.len());
                if end > pos {
                    run_step(&seq[pos..end], None);
                    pos = end;
                }
            }
            // Truncate back across a growth boundary and overwrite.
            run_step(&seq[10..14], Some(10));
            run_step(&seq[14..26], None);
            // Truncate to zero and re-fill.
            run_step(&seq[0..12], Some(0));
            worst
        }
    };

    // 8. Batched inner-backend `evaluate_loss` (`model.valid()`) matches the
    //    unbatched autodiff `denoising_loss` average on the same corrupted
    //    windows.
    let eval_inner_residual = {
        type Ad = burn_autodiff::Autodiff<Nd>;
        match TokenBlockModel::<Ad>::new(&config, &device) {
            Err(err) => {
                eprintln!("verify: tokenblocks/eval_inner_matches_autodiff: {err:#}");
                f64::INFINITY
            }
            Ok(model) => {
                let val_windows: Vec<Vec<u16>> = (0..4usize)
                    .map(|w| {
                        (0..config.context)
                            .map(|i| (((i * 3) + (w * 19)) % 200) as u16)
                            .collect()
                    })
                    .collect();
                let eval_seed = 0x51de_cafe_u64;
                let inner_loss = evaluate_loss(
                    &config,
                    &model,
                    &device,
                    &val_windows,
                    &mut StdRng::seed_from_u64(eval_seed),
                );
                let mut ad_rng = StdRng::seed_from_u64(eval_seed);
                let mut ad_total = 0.0f64;
                for window in &val_windows {
                    let c = corrupt(window, &mut ad_rng);
                    let in_ids = ids_i64(&c.input);
                    let tg_ids = ids_i64(&c.target);
                    let input = Tensor::<Ad, 1, Int>::from_ints(in_ids.as_slice(), &device)
                        .reshape([1, config.context]);
                    let target = Tensor::<Ad, 1, Int>::from_ints(tg_ids.as_slice(), &device)
                        .reshape([1, config.context]);
                    let mask = Tensor::<Ad, 1>::from_floats(c.mask.as_slice(), &device)
                        .reshape([1, config.context]);
                    let loss = denoising_loss(&model, input, target, mask, config.block_len);
                    ad_total += loss.into_scalar() as f64;
                }
                let ad_loss = ad_total / val_windows.len() as f64;
                // Relative error: both sides are f32 reductions of the same
                // masked NLL in different orders (per-row `sum_dim` over a
                // batch vs a whole-tensor `sum` per window), so agreement is
                // stated relative to the loss magnitude, not in absolute
                // units below f32 resolution at |loss| ~ ln(260).
                (inner_loss - ad_loss).abs() / ad_loss.abs().max(1.0)
            }
        }
    };

    vec![
        Certificate {
            group: "tokenblocks",
            name: "block_causal_mask_refuses_future_positions",
            theorem: "Under the fixed-size block-causal bias, a row may attend to its \
                      own block and earlier blocks only — every future position is \
                      excluded exactly.",
            residual: violations,
            tolerance: 0.0,
        },
        Certificate {
            group: "tokenblocks",
            name: "difficulty_sizing_stays_bounded",
            theorem: "The entropy-difficulty size map returns a block size within \
                      [min_block, max_block] for every difficulty, including NaN, \
                      negative and out-of-range values.",
            residual: out_of_band,
            tolerance: 0.0,
        },
        Certificate {
            group: "tokenblocks",
            name: "bidirectional_entropy_matches_hand_computation",
            theorem: "The bidirectional cumulative entropy of [0.5, 1.0, 0.0] with \
                      edge weight 2 is 0.4375 exactly, and a window of constant \
                      entropy v scores v at every length (each pass is a weighted mean).",
            residual: entropy_residual,
            tolerance: 1e-9,
        },
        Certificate {
            group: "tokenblocks",
            name: "prefix_invariance_under_later_block_perturbation",
            theorem: "Perturbing the tokens of the final block leaves every strictly \
                      earlier block's logits unchanged: block-causal attention \
                      cannot see them.",
            residual: prefix_residual,
            tolerance: 1e-5,
        },
        Certificate {
            group: "tokenblocks",
            name: "kv_cache_matches_full_forward",
            theorem: "Decoding block by block with the per-layer key/value cache \
                      reproduces the one-shot block-causal forward over the whole \
                      sequence.",
            residual: cache_residual,
            tolerance: 1e-4,
        },
        Certificate {
            group: "tokenblocks",
            name: "attention_scaling_unit_variance",
            theorem: "With Hadamard queries Q=[H;-H] and keys K=H across d in \
                      {8,16,32,64}, scaled pre-mask attention scores have mean 0 and \
                      variance 1.0 while the unscaled control has variance d.",
            residual: scaling_residual,
            tolerance: 1e-5,
        },
        Certificate {
            group: "tokenblocks",
            name: "prealloc_kv_matches_cat",
            theorem: "The capacity-doubling slice_assign KV cache reproduces the \
                      reference Tensor::cat cached forward bit-for-bit across \
                      capacity growths and mid-stream truncation/overwrite.",
            residual: prealloc_kv_residual,
            tolerance: 0.0,
        },
        Certificate {
            group: "tokenblocks",
            name: "eval_inner_matches_autodiff",
            theorem: "Batched inner-backend evaluate_loss (via model.valid()) matches \
                      the unbatched autodiff denoising_loss average on identically \
                      corrupted validation windows, to relative error \
                      |a - b| / max(1, |b|).",
            residual: eval_inner_residual,
            tolerance: 1e-6,
        },
    ]
}

/// Sylvester-Walsh Hadamard matrix of power-of-two order `d`, flattened row-major.
fn hadamard_flat(d: usize) -> Vec<f32> {
    let mut size = 1usize;
    let mut h = vec![1.0f32];
    while size < d {
        let next = size * 2;
        let mut expanded = vec![0.0f32; next * next];
        for r in 0..size {
            for c in 0..size {
                let v = h[r * size + c];
                expanded[r * next + c] = v;
                expanded[r * next + (c + size)] = v;
                expanded[(r + size) * next + c] = v;
                expanded[(r + size) * next + (c + size)] = -v;
            }
        }
        h = expanded;
        size = next;
    }
    h
}

/// Reference `Tensor::cat`-based incremental forward used solely to pin the
/// preallocated `slice_assign` cache at tolerance `0.0`.
fn forward_cached_cat_ref<B: Backend<FloatElem = f32>>(
    model: &TokenBlockModel<B>,
    tokens: Tensor<B, 2, Int>,
    k_cache: &mut [Option<Tensor<B, 4>>],
    v_cache: &mut [Option<Tensor<B, 4>>],
    len: &mut usize,
) -> Tensor<B, 3> {
    let device = tokens.device();
    let [b, n] = tokens.dims();
    let offset = *len;
    let mut hidden = model.embed(tokens, offset, &device);
    for (i, layer) in model.layers.iter().enumerate() {
        let normed = layer.norm1.forward(hidden.clone());
        let q = model.split_heads(layer.q.forward(normed.clone()));
        let k_new = model.split_heads(layer.k.forward(normed.clone()));
        let v_new = model.split_heads(layer.v.forward(normed));
        let k_full = match &k_cache[i] {
            Some(prev) => Tensor::cat(vec![prev.clone(), k_new], 2),
            None => k_new,
        };
        let v_full = match &v_cache[i] {
            Some(prev) => Tensor::cat(vec![prev.clone(), v_new], 2),
            None => v_new,
        };
        k_cache[i] = Some(k_full.clone());
        v_cache[i] = Some(v_full.clone());
        let scores = model.attention_scores(q, k_full);
        let ctx = softmax(scores, 3).matmul(v_full);
        let ctx = ctx
            .swap_dims(1, 2)
            .reshape([b, n, model.num_heads * model.head_dim]);
        hidden = hidden + layer.dense.forward(ctx);
        let normed2 = layer.norm2.forward(hidden.clone());
        hidden = hidden + layer.fc2.forward(exact_gelu(layer.fc1.forward(normed2)));
    }
    *len = offset + n;
    model.head(model.final_norm.forward(hidden))
}

// -- corpus + benchmark harness ---------------------------------------------

/// Read at most `max_bytes` from `path`, split into line-delimited documents,
/// and cut each split into non-overlapping windows. The split unit is the
/// document (a JSONL line), never the window — adjacent windows from one
/// document may overlap in content, so a split that mixed windows from one
/// document across train and test would leak. 70/15/15 by document, then
/// windows per split.
/// One 70/15/15 split of the byte stream, cut into windows per split.
pub struct StreamWindows {
    pub train: Vec<Vec<u16>>,
    pub val: Vec<Vec<u16>>,
    pub test: Vec<Vec<u16>>,
}

pub fn load_stream(
    path: &std::path::Path,
    max_bytes: usize,
    context: usize,
) -> Result<StreamWindows> {
    load_stream_screened(path, max_bytes, context, false).map(|(windows, _)| windows)
}

/// [`load_stream`], and with `admit` every document first goes through the
/// training gate ([`crate::admission::admit_documents`], AntiCheat AC-04):
/// offending documents are dropped before the split, and the gate's counts
/// come back with the windows. Without `admit` the summary is `None` and
/// the windows are exactly [`load_stream`]'s.
pub fn load_stream_screened(
    path: &std::path::Path,
    max_bytes: usize,
    context: usize,
    admit: bool,
) -> Result<(StreamWindows, Option<crate::cheat::ScanSummary>)> {
    use crate::tokenizer::ByteTokenizer;
    use std::io::Read as _;
    anyhow::ensure!(context > 0, "context must be positive");
    let mut file = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let limit = u64::try_from(max_bytes).unwrap_or(u64::MAX);
    let mut raw = Vec::new();
    // One byte past the cap tells a cut file from one that ended on its own.
    (&mut file)
        .take(limit.saturating_add(1))
        .read_to_end(&mut raw)
        .with_context(|| format!("read {}", path.display()))?;
    if raw.len() > max_bytes {
        // The cap almost always lands inside a document (and can split a
        // UTF-8 character, which lossy decoding would turn into U+FFFD bytes
        // nobody wrote). Keep whole lines only: the partial one would
        // otherwise be the test split's last document.
        raw.truncate(max_bytes);
        if let Some(last_newline) = raw.iter().rposition(|b| *b == b'\n') {
            raw.truncate(last_newline + 1);
        }
    }
    let text = String::from_utf8_lossy(&raw);
    let docs: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    let (docs, screen) = if admit {
        let (kept, summary) =
            crate::admission::admit_documents(&docs, crate::cheat::SnippetLanguage::Other);
        (kept, Some(summary))
    } else {
        (docs, None)
    };
    anyhow::ensure!(
        docs.len() >= 20,
        "corpus too small: {} documents",
        docs.len()
    );
    let n_train = docs.len() * 7 / 10;
    let n_val = docs.len() * 15 / 100;
    let tok = ByteTokenizer::new();
    let split_windows = |slice: &[&str]| -> Vec<Vec<u16>> {
        let mut stream = Vec::new();
        for doc in slice {
            stream.extend(tok.encode_document(doc));
        }
        build_windows(&stream, context)
    };
    let train = split_windows(&docs[..n_train]);
    let val = split_windows(&docs[n_train..n_train + n_val]);
    let test = split_windows(&docs[n_train + n_val..]);
    anyhow::ensure!(
        !train.is_empty(),
        "no training windows from {}",
        path.display()
    );
    anyhow::ensure!(
        !val.is_empty(),
        "no validation windows from {}",
        path.display()
    );
    anyhow::ensure!(!test.is_empty(), "no test windows from {}", path.display());
    Ok((StreamWindows { train, val, test }, screen))
}

/// Teacher-forced NLL of a generated continuation, block by block: for each
/// fixed block holding continuation positions, one forward with every
/// earlier position clean and that block's continuation positions absorbed
/// to [`MASK_ID`], log-probabilities read at those positions. The same
/// protocol for every decode plan, so plan scores are comparable.
///
/// The scored positions must be masked. Block-causal attention lets a
/// position see its own block, itself included, so scoring a *visible* token
/// (what this did before) measured how well the tied head copies its input —
/// near-zero NLL for any continuation, garbage included — not prediction.
/// Masked, it is the quantity the model was trained on.
pub fn score_continuation<B: Backend<FloatElem = f32>>(
    model: &TokenBlockModel<B>,
    cfg: &TbConfig,
    device: &B::Device,
    prompt: &[u16],
    continuation: &[u16],
) -> Result<f64> {
    let mut tokens = prompt.to_vec();
    tokens.extend_from_slice(continuation);
    anyhow::ensure!(
        tokens.len() <= cfg.context,
        "prompt + continuation exceeds context"
    );
    anyhow::ensure!(
        tokens.iter().all(|t| usize::from(*t) < TB_VOCAB),
        "prompt + continuation hold an id outside the {TB_VOCAB}-token vocabulary"
    );
    if continuation.is_empty() {
        return Ok(0.0);
    }
    let n = tokens.len();
    let block_len = cfg.block_len.max(1);
    let bias = block_causal_bias::<B>(n, block_len, device);
    let mut total = 0.0f64;
    // First block that holds a continuation position (it may also hold the
    // prompt's tail, which stays clean).
    let mut block_start = TbConfig::block_of(prompt.len(), block_len) * block_len;
    while block_start < n {
        let block_end = (block_start + block_len).min(n);
        let scored_from = block_start.max(prompt.len());
        // Everything from the scored positions on is absorbed; later blocks
        // are invisible to this one under the block-causal bias anyway.
        let mut input = tokens.clone();
        input[scored_from..].fill(MASK_ID);
        let ids = ids_i64(&input);
        let input = Tensor::<B, 1, Int>::from_ints(ids.as_slice(), device).reshape([1, n]);
        let logp = log_softmax(model.forward(input, &bias), 2);
        let flat: Vec<f32> = logp.into_data().convert::<f32>().iter().collect();
        for (pos, t) in tokens.iter().enumerate().take(block_end).skip(scored_from) {
            total -= f64::from(flat[pos * TB_VOCAB + usize::from(*t)]);
        }
        block_start = block_end;
    }
    Ok(total / continuation.len() as f64)
}

/// One decode plan's numbers over a set of prompts.
#[derive(Debug, Clone, serde::Serialize)]
pub struct PlanResult {
    pub name: String,
    pub seconds: f64,
    pub forwards: usize,
    pub sizing_forwards: usize,
    pub revision_forwards: usize,
    pub blocks: usize,
    /// Mean max-probability over every committed token.
    pub mean_confidence: f64,
    /// Mean teacher-forced NLL of the continuations (lower is better).
    pub continuation_nll: f64,
    pub continuation_bpb: f64,
    /// Block-size histogram.
    pub sizes: BTreeMap<usize, usize>,
    /// Mean committed confidence per offset-within-block. The plan-item-1
    /// instrument: the position-vs-confidence curve.
    pub confidence_by_offset: Vec<(usize, f64)>,
    pub edits_total: usize,
    pub thrashed_positions: usize,
}

/// The six plans the benchmark compares: three fixed references (the small
/// and large ends of the adaptive band, and the default) plus the adaptive
/// mechanism, then halo, then the bounded revision pass.
pub fn benchmark_plans(cfg: &TbConfig) -> Vec<(String, DecodePlan)> {
    vec![
        (
            format!("fixed-{}", cfg.block_len),
            DecodePlan::baseline(cfg.block_len),
        ),
        (
            format!("fixed-{}", cfg.min_block),
            DecodePlan::baseline(cfg.min_block),
        ),
        (
            format!("fixed-{}", cfg.max_block),
            DecodePlan::baseline(cfg.max_block),
        ),
        (
            "adaptive".to_string(),
            DecodePlan {
                sizing: Sizing::Entropy,
                halo: false,
                revision_blocks: 0,
            },
        ),
        (
            "adaptive+halo".to_string(),
            DecodePlan {
                sizing: Sizing::Entropy,
                halo: true,
                revision_blocks: 0,
            },
        ),
        (
            "adaptive+halo+revision".to_string(),
            DecodePlan {
                sizing: Sizing::Entropy,
                halo: true,
                revision_blocks: cfg.revision_blocks.max(1),
            },
        ),
    ]
}

/// Run one plan over every prompt: generation, wall-clock, forwards, the
/// confidence-vs-position instrument, and the continuation quality proxy.
pub fn run_plan<B: Backend<FloatElem = f32>>(
    name: &str,
    model: &TokenBlockModel<B>,
    cfg: &TbConfig,
    device: &B::Device,
    plan: &DecodePlan,
    prompts: &[Vec<u16>],
    gen_len: usize,
) -> Result<PlanResult> {
    let started = Instant::now();
    let mut all_stats = DecodeStats::default();
    let mut nlls = Vec::with_capacity(prompts.len());
    for prompt in prompts {
        let target = (prompt.len() + gen_len).min(cfg.context);
        let (out, stats) = generate(model, cfg, device, prompt, target, plan)?;
        all_stats.forwards += stats.forwards;
        all_stats.sizing_forwards += stats.sizing_forwards;
        all_stats.revision_forwards += stats.revision_forwards;
        all_stats.blocks.extend(stats.blocks.iter().cloned());
        for (pos, count) in &stats.flips {
            *all_stats.flips.entry(*pos).or_insert(0) += count;
        }
        let prompt_len = prompt.len();
        let continuation = &out[prompt_len..];
        if !continuation.is_empty() {
            nlls.push(score_continuation(
                model,
                cfg,
                device,
                prompt,
                continuation,
            )?);
        }
    }
    let seconds = started.elapsed().as_secs_f64();

    let mut sizes: BTreeMap<usize, usize> = BTreeMap::new();
    let mut conf_by_offset: BTreeMap<usize, Vec<f64>> = BTreeMap::new();
    let mut conf_total = 0.0f64;
    let mut conf_count = 0usize;
    for block in &all_stats.blocks {
        *sizes.entry(block.size).or_insert(0) += 1;
        for (offset, conf) in &block.committed_confidence {
            conf_by_offset.entry(*offset).or_default().push(*conf);
            conf_total += *conf;
            conf_count += 1;
        }
    }
    let confidence_by_offset = conf_by_offset
        .into_iter()
        .map(|(offset, values)| {
            let mean = values.iter().sum::<f64>() / values.len().max(1) as f64;
            (offset, mean)
        })
        .collect();
    let continuation_nll = if nlls.is_empty() {
        0.0
    } else {
        nlls.iter().sum::<f64>() / nlls.len() as f64
    };
    Ok(PlanResult {
        name: name.to_string(),
        seconds,
        forwards: all_stats.forwards,
        sizing_forwards: all_stats.sizing_forwards,
        revision_forwards: all_stats.revision_forwards,
        blocks: all_stats.blocks.len(),
        mean_confidence: if conf_count == 0 {
            0.0
        } else {
            conf_total / conf_count as f64
        },
        continuation_nll,
        continuation_bpb: continuation_nll / 2f64.ln(),
        sizes,
        confidence_by_offset,
        edits_total: all_stats.total_edits(),
        thrashed_positions: all_stats.thrashed_positions(),
    })
}

/// Save a checkpoint the way the rest of the crate does.
pub fn save_checkpoint<B: Backend>(
    model: TokenBlockModel<B>,
    path: &std::path::Path,
) -> Result<()> {
    type Rec = burn::record::NamedMpkFileRecorder<burn::record::FullPrecisionSettings>;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).with_context(|| format!("create {}", parent.display()))?;
    }
    model
        .save_file(path, &Rec::new())
        .map_err(|err| anyhow::anyhow!("save {}: {err}", path.display()))
}

/// Load a checkpoint saved by [`save_checkpoint`].
pub fn load_checkpoint(
    path: &std::path::Path,
    config: &TbConfig,
    device: &<burn_ndarray::NdArray<f32> as burn::tensor::backend::BackendTypes>::Device,
) -> Result<TokenBlockModel<burn_ndarray::NdArray<f32>>> {
    type Rec = burn::record::NamedMpkFileRecorder<burn::record::FullPrecisionSettings>;
    type Nd = burn_ndarray::NdArray<f32>;
    TokenBlockModel::<Nd>::new(config, device)?
        .load_file(path, &Rec::new(), device)
        .map_err(|err| anyhow::anyhow!("load {}: {err}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    type Nd = burn_ndarray::NdArray<f32>;
    type Ad = burn_autodiff::Autodiff<Nd>;

    fn device() -> <Nd as burn::tensor::backend::BackendTypes>::Device {
        Default::default()
    }

    fn pattern(config: &TbConfig) -> Vec<u16> {
        (0..config.context).map(|i| ((i % 16) + 1) as u16).collect()
    }

    #[test]
    fn mask_builder_matches_host_copy() {
        let device = device();
        let t = block_causal_bias::<Nd>(12, 4, &device);
        assert_eq!(t.dims(), [1, 1, 12, 12]); // broadcast over batch and heads
        let data: Vec<f32> = t.into_data().convert::<f32>().iter().collect();
        assert_eq!(data, host_block_causal_mask(12, 4));
    }

    #[test]
    fn corrupt_absorbs_a_sane_fraction() {
        let mut rng = StdRng::seed_from_u64(7);
        let tokens: Vec<u16> = (0..64).map(|i| (i % 200) as u16).collect();
        let c = corrupt(&tokens, &mut rng);
        let masked = c.mask.iter().filter(|m| **m > 0.0).count();
        assert!(masked > 8 && masked < 56, "masked {masked} of 64");
        assert_eq!(c.target, tokens);
    }

    #[test]
    fn sizing_never_leaves_the_band() {
        for d in [-1.0, 0.0, 0.5, 1.0, 9.0, f64::NAN] {
            let s = size_from_difficulty(d, 4, 12);
            assert!((4..=12).contains(&s), "size {s} outside the band for d={d}");
        }
    }

    #[test]
    fn forward_shapes_hold() -> anyhow::Result<()> {
        let device = device();
        let config = TbConfig::tiny();
        let model = TokenBlockModel::<Nd>::new(&config, &device)?;
        let n = config.context;
        let tokens = pattern(&config);
        let bias = block_causal_bias::<Nd>(n, config.block_len, &device);
        // Two identical rows exercise the batch broadcast in the bias.
        let ids: Vec<i64> = tokens
            .iter()
            .chain(tokens.iter())
            .map(|t| i64::from(*t))
            .collect();
        let out = model.forward(
            Tensor::<Nd, 1, Int>::from_ints(ids.as_slice(), &device).reshape([2, n]),
            &bias,
        );
        assert_eq!(out.dims(), [2, n, TB_VOCAB]);
        Ok(())
    }

    #[test]
    fn tiny_training_reduces_loss() -> anyhow::Result<()> {
        let device = device();
        let config = TbConfig::tiny();
        let window = pattern(&config);
        let windows = vec![window.clone(); 8];
        let val = vec![window.clone(); 2];
        let (model, report) = train_model::<Ad>(
            &config,
            &device,
            &windows,
            &val,
            &TbTrainParams {
                steps: 30,
                batch_size: 4,
                lr: 3e-3,
                eval_every: 10,
                seed: 42,
            },
        )?;
        assert!(
            report.final_val_loss < report.val_curve[0].1,
            "validation loss must fall: first {} final {}",
            report.val_curve[0].1,
            report.final_val_loss
        );
        // Deterministic generation runs and returns a full sequence. The
        // trainer hands back the autodiff-wrapped model; decode runs on the
        // plain inner backend.
        let inference = model.valid();
        let plan = DecodePlan::baseline(config.block_len);
        let (out, stats) = generate::<Nd>(
            &inference,
            &config,
            &device,
            &window[..8],
            config.context,
            &plan,
        )?;
        assert_eq!(out.len(), config.context);
        assert!(!stats.blocks.is_empty());
        Ok(())
    }

    #[test]
    fn adaptive_decode_runs_and_stays_bounded() -> anyhow::Result<()> {
        let device = device();
        let config = TbConfig::tiny();
        let model = TokenBlockModel::<Nd>::new(&config, &device)?;
        let window = pattern(&config);
        let plan = DecodePlan {
            sizing: Sizing::Entropy,
            halo: true,
            revision_blocks: 1,
        };
        let (out, stats) = generate::<Nd>(
            &model,
            &config,
            &device,
            &window[..8],
            config.context,
            &plan,
        )?;
        assert_eq!(out.len(), config.context);
        // Halo and revision re-open generated tokens only: the caller's
        // prompt comes back exactly as given.
        assert_eq!(&out[..8], &window[..8], "the prompt was rewritten");
        assert!(
            out.iter().all(|t| *t != MASK_ID),
            "a committed block still holds the mask token"
        );
        for block in &stats.blocks {
            assert!(
                (config.min_block..=config.max_block).contains(&block.size),
                "block size {} outside the band",
                block.size
            );
            assert!(block.halo_len <= config.halo_max);
        }
        // The thrash guard admits at most one flip per position, so no
        // position may ever count as thrashed. (`thrashed <= total_edits`,
        // the old check, holds for any flip map whatsoever.)
        assert_eq!(stats.thrashed_positions(), 0);
        assert!(
            stats.flips.keys().all(|p| *p >= 8),
            "a prompt position flipped"
        );
        Ok(())
    }

    #[test]
    fn generation_stops_at_total_len_and_rejects_empty_blocks() -> anyhow::Result<()> {
        let device = device();
        let config = TbConfig::tiny();
        let model = TokenBlockModel::<Nd>::new(&config, &device)?;
        let prompt = &pattern(&config)[..8];
        // 5 tokens asked for with blocks of 8: exactly 5 come back.
        let (out, stats) = generate::<Nd>(
            &model,
            &config,
            &device,
            prompt,
            13,
            &DecodePlan::baseline(config.block_len),
        )?;
        assert_eq!(out.len(), 13, "generation overshot total_len");
        assert_eq!(stats.blocks.iter().map(|b| b.size).sum::<usize>(), 5);
        // A zero-size fixed block can never advance: an error, not a hang.
        assert!(generate::<Nd>(
            &model,
            &config,
            &device,
            prompt,
            13,
            &DecodePlan::baseline(0)
        )
        .is_err());
        Ok(())
    }

    #[test]
    fn continuation_scores_are_predictions_not_copies() -> anyhow::Result<()> {
        // Every one-token continuation is scored from the same masked
        // distribution, so the implied probabilities over the whole
        // vocabulary sum to one. Scoring the visible token (the old leak)
        // let each candidate see itself and broke this badly.
        let device = device();
        let config = TbConfig::tiny();
        let model = TokenBlockModel::<Nd>::new(&config, &device)?;
        let prompt = &pattern(&config)[..8];
        let mut total = 0.0;
        for token in 0..TB_VOCAB as u16 {
            let nll = score_continuation(&model, &config, &device, prompt, &[token])?;
            total += (-nll).exp();
        }
        assert!((total - 1.0).abs() < 1e-3, "probabilities sum to {total}");
        Ok(())
    }

    #[test]
    fn entropy_signal_is_a_weighted_mean() {
        for len in 1..=6 {
            let h = vec![0.3; len];
            let got = bidirectional_cumulative_entropy(&h, 0, len);
            assert!((got - 0.3).abs() < 1e-12, "len {len}: {got}");
        }
        // Out-of-range windows are empty, not a panic.
        assert_eq!(bidirectional_cumulative_entropy(&[1.0, 2.0], 5, 3), 0.0);
        assert_eq!(bidirectional_cumulative_entropy(&[1.0], 0, usize::MAX), 1.0);
    }

    #[test]
    fn rebuild_restores_the_block_causal_cache_after_a_halo_window() -> anyhow::Result<()> {
        let device = device();
        let config = TbConfig::tiny();
        let model = TokenBlockModel::<Nd>::new(&config, &device)?;
        let bl = config.block_len;
        let n = 4 * bl;
        let seq: Vec<u16> = pattern(&config)[..n].to_vec();
        let to_tensor = |ids: &[u16]| {
            Tensor::<Nd, 1, Int>::from_ints(ids_i64(ids).as_slice(), &device)
                .reshape([1, ids.len()])
        };
        let flat =
            |t: Tensor<Nd, 3>| -> Vec<f32> { t.into_data().convert::<f32>().iter().collect() };
        let max_diff = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .map(|(x, y)| f64::from((x - y).abs()))
                .fold(0.0f64, f64::max)
        };
        let bias = block_causal_bias::<Nd>(n, bl, &device);
        let expected = flat(model.forward(to_tensor(&seq), &bias).narrow(1, 3 * bl, bl));

        // Block 0 is the prompt; blocks 1 and 2 were generated.
        let blocks: Vec<BlockStat> = [bl, 2 * bl]
            .iter()
            .map(|&start| BlockStat {
                start,
                size: bl,
                ..BlockStat::default()
            })
            .collect();
        let decode_prefix = |cache: &mut TbKvCache<Nd>| {
            for start in [0, bl, 2 * bl] {
                model.forward_cached(to_tensor(&seq[start..start + bl]), cache);
            }
        };
        // What a two-token halo's window forward leaves behind: block 2's
        // tail recomputed while attending to the masked next block.
        let pollute = |cache: &mut TbKvCache<Nd>| {
            cache.truncate(3 * bl - 2);
            let mut window = seq[3 * bl - 2..3 * bl].to_vec();
            window.extend(std::iter::repeat_n(MASK_ID, bl));
            model.forward_cached(to_tensor(&window), cache);
            cache.truncate(3 * bl);
        };

        let mut stale = TbKvCache::<Nd>::new(config.num_layers);
        decode_prefix(&mut stale);
        pollute(&mut stale);
        let stale_logits = flat(model.forward_cached(to_tensor(&seq[3 * bl..]), &mut stale));
        assert!(
            max_diff(&stale_logits, &expected) > 1e-6,
            "the halo window must actually disturb the cache for this test to mean anything"
        );

        let mut rebuilt = TbKvCache::<Nd>::new(config.num_layers);
        decode_prefix(&mut rebuilt);
        pollute(&mut rebuilt);
        let spent = rebuild_blocks(
            &model,
            &device,
            &seq[..3 * bl],
            &mut rebuilt,
            &blocks,
            3 * bl - 2,
        );
        assert_eq!(spent, 1, "only the touched block is re-forwarded");
        assert_eq!(rebuilt.len, 3 * bl);
        let got = flat(model.forward_cached(to_tensor(&seq[3 * bl..]), &mut rebuilt));
        assert!(max_diff(&got, &expected) < 1e-4);
        Ok(())
    }

    #[test]
    fn config_with_zero_heads_is_an_error_not_a_panic() {
        let config = TbConfig {
            num_heads: 0,
            ..TbConfig::tiny()
        };
        assert!(config.validate().is_err());
    }

    #[test]
    fn config_serde_defaults_preserve_legacy_sidecars() -> anyhow::Result<()> {
        assert!(TbConfig::default().scaled_attn);
        assert_eq!(TbConfig::default().lr_policy, TbLrPolicy::Constant);
        assert_eq!(TbConfig::default().clip_norm, None);
        assert!(!TbConfig::default().wd_2d_only);
        assert_eq!(TbConfig::default().weight_decay, None);

        let legacy_json = r#"{
            "context": 48,
            "hidden_size": 32,
            "num_layers": 2,
            "num_heads": 4,
            "intermediate_size": 64,
            "block_len": 8,
            "min_block": 4,
            "max_block": 12,
            "decode_steps": 4,
            "confidence_threshold": 0.5,
            "halo_threshold": 0.5,
            "halo_max": 2,
            "revision_blocks": 1,
            "edit_threshold": 0.5,
            "initializer_range": 0.05
        }"#;
        let parsed: TbConfig = serde_json::from_str(legacy_json)?;
        assert!(!parsed.scaled_attn);
        assert_eq!(parsed.lr_policy, TbLrPolicy::Constant);
        assert_eq!(parsed.clip_norm, None);
        assert!(!parsed.wd_2d_only);
        assert_eq!(parsed.weight_decay, None);
        parsed.validate()?;

        let bad_clip = TbConfig {
            clip_norm: Some(0.0),
            ..TbConfig::tiny()
        };
        assert!(bad_clip.validate().is_err());
        let bad_wd = TbConfig {
            weight_decay: Some(-0.1),
            ..TbConfig::tiny()
        };
        assert!(bad_wd.validate().is_err());
        Ok(())
    }

    #[test]
    fn summarize_rows_matches_host_reference_and_handles_extremes() {
        let device = device();
        let n = 3usize;
        let mut flat = vec![0.0f32; n * TB_VOCAB];
        // Row 0: normal varied logits.
        for (v, slot) in flat.iter_mut().take(TB_VOCAB).enumerate() {
            *slot = ((v as f32) * 0.07).sin() * 3.0;
        }
        // Row 1: MASK_ID dominates strongly so real tokens underflow to 0.0 prob.
        for v in 0..usize::from(MASK_ID) {
            flat[TB_VOCAB + v] = -200.0 + (v as f32) * 0.01;
        }
        flat[TB_VOCAB + usize::from(MASK_ID)] = 200.0;
        // Row 2: uniform logits.
        flat[2 * TB_VOCAB..].fill(1.5);

        let logits =
            Tensor::<Nd, 1>::from_floats(flat.as_slice(), &device).reshape([1, n, TB_VOCAB]);
        let got = summarize_rows(&logits);
        let logp_host: Vec<f32> = log_softmax(logits, 2)
            .into_data()
            .convert::<f32>()
            .iter()
            .collect();
        for (i, &(tok, max_p, ent)) in got.iter().enumerate() {
            let full = &logp_host[i * TB_VOCAB..(i + 1) * TB_VOCAB];
            let row = &full[..usize::from(MASK_ID)];
            let exp_max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exp_tok = row
                .iter()
                .position(|v| *v == exp_max)
                .map(|p| p as u16)
                .unwrap_or(0);
            let probs: Vec<f32> = full.iter().map(|v| v.exp()).collect();
            let exp_ent = entropy_of_row(&probs);
            assert_eq!(tok, exp_tok, "row {i} argmax mismatch");
            assert!(
                (max_p - f64::from(exp_max.exp())).abs() < 1e-6,
                "row {i} max_p"
            );
            assert!(ent.is_finite(), "row {i} entropy not finite: {ent}");
            assert!(
                (ent - exp_ent).abs() < 1e-5,
                "row {i} entropy {ent} vs {exp_ent}"
            );
        }
    }

    #[test]
    fn scaled_attn_flag_changes_forward_and_cached_outputs() -> anyhow::Result<()> {
        let device = device();
        let cfg_scaled = TbConfig::tiny();
        let model_scaled = TokenBlockModel::<Nd>::new(&cfg_scaled, &device)?;
        crate::tensor_ext::force_initialization(&model_scaled);
        let mut model_unscaled = model_scaled.clone();
        model_unscaled.scaled_attn = false;
        let seq = pattern(&cfg_scaled);
        let tokens = Tensor::<Nd, 1, Int>::from_ints(ids_i64(&seq).as_slice(), &device)
            .reshape([1, cfg_scaled.context]);
        let bias = block_causal_bias::<Nd>(cfg_scaled.context, cfg_scaled.block_len, &device);
        let a: Vec<f32> = model_scaled
            .forward(tokens.clone(), &bias)
            .into_data()
            .convert::<f32>()
            .iter()
            .collect();
        let b: Vec<f32> = model_unscaled
            .forward(tokens.clone(), &bias)
            .into_data()
            .convert::<f32>()
            .iter()
            .collect();
        let diff = a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(diff > 1e-3, "scaled_attn flag barely moved logits: {diff}");

        let mut c_scaled = TbKvCache::<Nd>::new(cfg_scaled.num_layers);
        let mut c_unscaled = TbKvCache::<Nd>::new(cfg_scaled.num_layers);
        let ca: Vec<f32> = model_scaled
            .forward_cached(tokens.clone(), &mut c_scaled)
            .into_data()
            .convert::<f32>()
            .iter()
            .collect();
        let cb: Vec<f32> = model_unscaled
            .forward_cached(tokens, &mut c_unscaled)
            .into_data()
            .convert::<f32>()
            .iter()
            .collect();
        let cdiff = ca
            .iter()
            .zip(cb.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            cdiff > 1e-3,
            "scaled_attn flag barely moved cached logits: {cdiff}"
        );
        Ok(())
    }

    #[test]
    fn wd_2d_only_mapper_decays_matrices_and_skips_1d_params() -> anyhow::Result<()> {
        let device = device();
        let config = TbConfig::tiny();
        let model = TokenBlockModel::<Ad>::new(&config, &device)?;
        let before_norm: Vec<f32> = model
            .final_norm
            .gamma
            .val()
            .into_data()
            .convert::<f32>()
            .iter()
            .collect();
        let before_bias: Vec<f32> = model.layers[0]
            .fc1
            .bias
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("fc1 bias missing"))?
            .val()
            .into_data()
            .convert::<f32>()
            .iter()
            .collect();
        let before_w: Vec<f32> = model.layers[0]
            .q
            .weight
            .val()
            .into_data()
            .convert::<f32>()
            .iter()
            .collect();
        let before_id = model.layers[0].q.weight.id;

        let mut mapper = WeightDecay2dMapper { scale: 0.5 };
        let after = model.map(&mut mapper);
        let after_norm: Vec<f32> = after
            .final_norm
            .gamma
            .val()
            .into_data()
            .convert::<f32>()
            .iter()
            .collect();
        let after_bias: Vec<f32> = after.layers[0]
            .fc1
            .bias
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("fc1 bias missing"))?
            .val()
            .into_data()
            .convert::<f32>()
            .iter()
            .collect();
        let after_w: Vec<f32> = after.layers[0]
            .q
            .weight
            .val()
            .into_data()
            .convert::<f32>()
            .iter()
            .collect();
        assert_eq!(after.layers[0].q.weight.id, before_id);
        assert!(
            after.layers[0].q.weight.val().is_require_grad(),
            "the decayed matrix must stay a tracked leaf for the optimizer"
        );
        assert_eq!(after_norm, before_norm);
        assert_eq!(after_bias, before_bias);
        for (a, b) in after_w.iter().zip(before_w.iter()) {
            assert!((a - 0.5 * b).abs() < 1e-6);
        }
        Ok(())
    }

    #[test]
    fn optional_schedule_clip_and_wd_2d_train_cleanly() -> anyhow::Result<()> {
        let device = device();
        let window = pattern(&TbConfig::tiny());
        let windows = vec![window.clone(); 4];
        let val = vec![window; 2];
        for policy in [TbLrPolicy::Cosine, TbLrPolicy::Wsd] {
            let config = TbConfig {
                lr_policy: policy,
                clip_norm: Some(1.0),
                wd_2d_only: true,
                weight_decay: Some(0.01),
                ..TbConfig::tiny()
            };
            let (_, report) = train_model::<Ad>(
                &config,
                &device,
                &windows,
                &val,
                &TbTrainParams {
                    steps: 6,
                    batch_size: 2,
                    lr: 3e-3,
                    eval_every: 3,
                    seed: 7,
                },
            )?;
            assert_eq!(report.steps_run, 6);
            assert!(report.final_val_loss.is_finite());
        }
        Ok(())
    }

    #[test]
    fn all_tokenblocks_certificates_pass() {
        let certs = certificates();
        assert_eq!(certs.len(), 8);
        for c in certs {
            assert!(
                c.passed(),
                "certificate {}/{} failed: residual {} > tolerance {}",
                c.group,
                c.name,
                c.residual,
                c.tolerance
            );
        }
    }
}
