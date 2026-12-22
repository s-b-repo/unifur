//! Compute accounting (roadmap Phases 25-27): active parameters, FLOPs per
//! token and resident state per layer, from a configuration rather than
//! from a stopwatch.
//!
//! Wall-clock on a CPU backend measures the backend, not the architecture:
//! every mode here is executed densely, so a sparse layer costs as much time
//! as a dense one even when it *reads* a fraction of the weights. The
//! roadmap's quality-per-active-FLOP axis therefore needs a cost that is
//! counted, not timed. Every count here is a multiply-add pair per token
//! (`2 * a * b` for a `[a, b]` projection), which is the convention the
//! literature's "active FLOPs" use, and every count is a plain function of
//! the shapes so it can be checked by hand in a certificate.

use crate::hybrid::AttentionMode;
use serde::{Deserialize, Serialize};

/// Cost of one layer for one token, at a given number of visible positions.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct LayerCost {
    /// Parameters touched by this token.
    pub active_params: usize,
    /// Multiply-adds, times two.
    pub flops: f64,
    /// Key/value rows read from the cache or the sequence.
    pub keys_read: usize,
    /// Floats of per-sequence state the layer keeps at decode time.
    pub state_floats: usize,
}

impl LayerCost {
    /// Component-wise sum.
    pub fn plus(self, other: LayerCost) -> LayerCost {
        LayerCost {
            active_params: self.active_params + other.active_params,
            flops: self.flops + other.flops,
            keys_read: self.keys_read + other.keys_read,
            state_floats: self.state_floats + other.state_floats,
        }
    }
}

/// Validate attention head geometry and return the effective `head_dim`.
///
/// When `explicit_head_dim` is `None`, `heads` must be positive and divide
/// `hidden` evenly so integer division never silently truncates a remainder.
/// When `explicit_head_dim` is `Some(head_dim)`, both `heads` and `head_dim`
/// must be positive and `hidden` need not equal `heads * head_dim`.
pub fn checked_head_dim(
    hidden: usize,
    heads: usize,
    explicit_head_dim: Option<usize>,
) -> anyhow::Result<usize> {
    anyhow::ensure!(heads > 0, "attention heads must be > 0, got {heads}");
    match explicit_head_dim {
        Some(head_dim) => {
            anyhow::ensure!(
                head_dim > 0,
                "explicit head_dim must be > 0, got {head_dim}"
            );
            Ok(head_dim)
        }
        None => {
            anyhow::ensure!(
                hidden > 0,
                "hidden size must be > 0 when head_dim is implicit, got {hidden}"
            );
            anyhow::ensure!(
                hidden.is_multiple_of(heads),
                "hidden size ({hidden}) is not divisible by heads ({heads}), remainder {}; supply an explicit head_dim",
                hidden % heads
            );
            Ok(hidden / heads)
        }
    }
}

fn default_one() -> usize {
    1
}

fn default_true() -> bool {
    true
}

/// Flags controlling exact attention cost accounting in
/// [`attention_cost_checked`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttentionCostOptions {
    /// Key/value head count (must satisfy `1 <= kv_heads <= heads` and divide
    /// `heads`).
    #[serde(default = "default_one")]
    pub kv_heads: usize,
    /// Optional explicit per-head dimension when `heads * head_dim != hidden`.
    #[serde(default)]
    pub explicit_head_dim: Option<usize>,
    /// Whether Q/K/V/O (and output gate, when enabled) include bias vectors.
    #[serde(default = "default_true")]
    pub has_bias: bool,
    /// Whether an extra output gate projection is present.
    #[serde(default)]
    pub gated: bool,
    /// When `true`, compute exact mean per-token causal prefill mixing FLOPs
    /// (`2.0 * (positions + 1) * q_dim`, since mean visible keys across
    /// positions `1..=L` is `(L + 1) / 2`). When `false`, compute single-token
    /// decode mixing FLOPs against `positions` cached keys
    /// (`4.0 * positions * q_dim`).
    #[serde(default)]
    pub causal_prefill: bool,
}

impl Default for AttentionCostOptions {
    fn default() -> Self {
        Self {
            kv_heads: 1,
            explicit_head_dim: None,
            has_bias: true,
            gated: false,
            causal_prefill: false,
        }
    }
}

/// The four projections of an attention layer plus its score/value work for
/// `positions` visible keys, per token (single-token decode mode).
pub fn attention_cost(
    mode: AttentionMode,
    hidden: usize,
    heads: usize,
    positions: usize,
) -> LayerCost {
    attention_cost_full(mode, hidden, heads, heads, false, positions)
}

/// [`attention_cost`] with grouped-query attention and the gated-attention
/// output gate counted: keys and values use `kv_heads` heads (the decode
/// state they occupy is `2 * positions * kv_dim`, which is where GQA saves),
/// Q/K/V/O biases count exactly `2 * hidden + 2 * kv_dim`, and a gated layer
/// adds one `[hidden, hidden]` projection plus bias.
///
/// With `kv_heads == heads` and `gated == false` this is [`attention_cost`]
/// bit for bit in every integer field and exactly in FLOPs.
pub fn attention_cost_full(
    mode: AttentionMode,
    hidden: usize,
    heads: usize,
    kv_heads: usize,
    gated: bool,
    positions: usize,
) -> LayerCost {
    let heads = heads.max(1);
    let kv_heads = kv_heads.max(1).min(heads);
    let head_dim = hidden / heads;
    let options = AttentionCostOptions {
        kv_heads,
        explicit_head_dim: None,
        has_bias: true,
        gated,
        causal_prefill: false,
    };
    attention_cost_inner(mode, hidden, heads, positions, head_dim, hidden, options)
}

/// Fallible attention layer cost accounting using [`checked_head_dim`], exact
/// QKV/O bias count (`q_dim + 2 * kv_dim + hidden`, or `0` when biasless), and
/// explicit causal-prefill vs single-token-decode mixing FLOPs.
pub fn attention_cost_checked(
    mode: AttentionMode,
    hidden: usize,
    heads: usize,
    positions: usize,
    options: AttentionCostOptions,
) -> anyhow::Result<LayerCost> {
    let head_dim = checked_head_dim(hidden, heads, options.explicit_head_dim)?;
    anyhow::ensure!(
        options.kv_heads > 0 && options.kv_heads <= heads && heads.is_multiple_of(options.kv_heads),
        "kv_heads ({}) must be in 1..={heads} and divide heads ({heads})",
        options.kv_heads
    );
    let q_dim = heads * head_dim;
    Ok(attention_cost_inner(
        mode, hidden, heads, positions, head_dim, q_dim, options,
    ))
}

fn attention_mix_cost(
    mode: AttentionMode,
    heads: usize,
    head_dim: usize,
    q_dim: usize,
    kv_dim: usize,
    positions: usize,
    causal_prefill: bool,
) -> (f64, usize, usize) {
    match mode {
        AttentionMode::Dense => {
            let mix_flops = if positions == 0 {
                0.0
            } else if causal_prefill {
                // Exact mean visible keys over positions 1..=L is (L + 1) / 2,
                // so 4 * mean * q_dim = 2 * (L + 1) * q_dim.
                2.0 * (positions + 1) as f64 * q_dim as f64
            } else {
                4.0 * positions as f64 * q_dim as f64
            };
            (mix_flops, positions, 2 * positions * kv_dim)
        }
        AttentionMode::Sliding { window } => {
            let w = window.min(positions);
            let mix_flops = if w == 0 || positions == 0 {
                0.0
            } else if causal_prefill {
                // Exact mean of min(i, w) for i in 1..=L is w*(2*L - w + 1)/(2*L).
                2.0 * w as f64 * (2 * positions - w + 1) as f64 / positions as f64 * q_dim as f64
            } else {
                4.0 * w as f64 * q_dim as f64
            };
            (mix_flops, w, 2 * window.saturating_sub(1) * kv_dim)
        }
        AttentionMode::Retrieval { top_k } => {
            let k = top_k.min(positions);
            let mix_flops = if positions == 0 {
                0.0
            } else if causal_prefill {
                // Every causal score is computed (mean (L + 1)/2) and up to k
                // values are read (mean min(i, k)).
                let score_flops = (positions + 1) as f64 * q_dim as f64;
                let value_flops = if k == 0 {
                    0.0
                } else {
                    k as f64 * (2 * positions - k + 1) as f64 / positions as f64 * q_dim as f64
                };
                score_flops + value_flops
            } else {
                // Every score is computed; only the chosen values are read.
                2.0 * positions as f64 * q_dim as f64 + 2.0 * k as f64 * q_dim as f64
            };
            (mix_flops, k, 2 * positions * kv_dim)
        }
        AttentionMode::Linear => {
            // Keys and values are repeated to the query heads before the
            // feature map, so the recurrent state stays per query head.
            let per_head = 2.0 * (head_dim * head_dim) as f64 * 2.0;
            (
                per_head * heads as f64,
                0,
                heads * (head_dim * head_dim + head_dim),
            )
        }
        AttentionMode::Learned => {
            let (dense_mix, dense_keys, dense_state) = attention_mix_cost(
                AttentionMode::Dense,
                heads,
                head_dim,
                q_dim,
                kv_dim,
                positions,
                causal_prefill,
            );
            let (linear_mix, _, linear_state) = attention_mix_cost(
                AttentionMode::Linear,
                heads,
                head_dim,
                q_dim,
                kv_dim,
                positions,
                causal_prefill,
            );
            (
                dense_mix + linear_mix,
                dense_keys,
                dense_state + linear_state,
            )
        }
    }
}

fn attention_cost_inner(
    mode: AttentionMode,
    hidden: usize,
    heads: usize,
    positions: usize,
    head_dim: usize,
    q_dim: usize,
    options: AttentionCostOptions,
) -> LayerCost {
    let kv_dim = options.kv_heads * head_dim;
    // q and out map hidden <-> q_dim; k and v narrow to kv_dim.
    let proj_weights = 2 * hidden * q_dim + 2 * hidden * kv_dim;
    let proj_biases = if options.has_bias {
        // q bias (q_dim) + k bias (kv_dim) + v bias (kv_dim) + o bias (hidden);
        // reduces to 2 * hidden + 2 * kv_dim when q_dim == hidden.
        q_dim + 2 * kv_dim + hidden
    } else {
        0
    };
    let projections = proj_weights + proj_biases;
    let proj_flops = 2.0 * proj_weights as f64;
    // The output gate: one more [hidden, q_dim] map plus its tanh/scale.
    let (gate_params, gate_flops) = if options.gated {
        let gate_bias = if options.has_bias { q_dim } else { 0 };
        (
            hidden * q_dim + gate_bias,
            2.0 * (hidden * q_dim) as f64 + 2.0 * q_dim as f64,
        )
    } else {
        (0, 0.0)
    };
    let (mix_flops, keys_read, state_floats) = attention_mix_cost(
        mode,
        heads,
        head_dim,
        q_dim,
        kv_dim,
        positions,
        options.causal_prefill,
    );
    let learned_params = if matches!(mode, AttentionMode::Learned) {
        2
    } else {
        0
    };
    LayerCost {
        active_params: projections + gate_params + learned_params,
        flops: proj_flops + gate_flops + mix_flops,
        keys_read,
        state_floats,
    }
}

/// QK-Norm (Qwen3/GLM-4.5/LLaMA-4): per-head RMSNorm on queries and keys.
/// One shared scale per head-dim on each side: `2 * head_dim` parameters,
/// ~5 FLOPs per element per side (square, mean, rsqrt, normalize, scale).
pub fn qk_norm_cost(hidden: usize, heads: usize) -> LayerCost {
    let heads = heads.max(1);
    let head_dim = hidden / heads;
    let params = 2 * head_dim;
    let flops = 2.0 * 5.0 * hidden as f64;
    LayerCost {
        active_params: params,
        flops,
        keys_read: 0,
        state_floats: 0,
    }
}

/// Fallible QK-Norm cost using [`checked_head_dim`].
pub fn qk_norm_cost_checked(
    hidden: usize,
    heads: usize,
    explicit_head_dim: Option<usize>,
) -> anyhow::Result<LayerCost> {
    let head_dim = checked_head_dim(hidden, heads, explicit_head_dim)?;
    let q_dim = heads * head_dim;
    Ok(LayerCost {
        active_params: 2 * head_dim,
        flops: 2.0 * 5.0 * q_dim as f64,
        keys_read: 0,
        state_floats: 0,
    })
}

/// RMSNorm over a single vector of width `hidden`, per token: `hidden` scale
/// parameters and ~5 FLOPs per element (square, mean, rsqrt, normalize, scale).
pub fn rms_norm_cost(hidden: usize) -> LayerCost {
    LayerCost {
        active_params: hidden,
        flops: 5.0 * hidden as f64,
        keys_read: 0,
        state_floats: 0,
    }
}

/// Rotary position embedding (RoPE) applied to Q (`heads`) and K (`kv_heads`)
/// across `rotary_dim` channels, per token: 6 FLOPs per rotated pair
/// (`3.0 * rotary_dim` per head when `rotary_dim` is even), zero parameters.
pub fn rope_cost(heads: usize, kv_heads: usize, rotary_dim: usize) -> LayerCost {
    let pairs = rotary_dim / 2;
    LayerCost {
        active_params: 0,
        flops: (heads + kv_heads) as f64 * 6.0 * pairs as f64,
        keys_read: 0,
        state_floats: 0,
    }
}

/// Token embedding lookup cost per token.
///
/// The full table holds `vocab_size * hidden` resident parameters, while one
/// token lookup touches `hidden` active floats and performs zero arithmetic
/// FLOPs.
// audit-allow: _vocab_size preserves signature symmetry with lm_head_cost; one lookup touches hidden floats only
pub fn embed_cost(_vocab_size: usize, hidden: usize) -> LayerCost {
    LayerCost {
        active_params: hidden,
        flops: 0.0,
        keys_read: 0,
        state_floats: 0,
    }
}

/// Unembedding / LM-head projection `[hidden, vocab_size]`, per token.
pub fn lm_head_cost(vocab_size: usize, hidden: usize, has_bias: bool) -> LayerCost {
    let bias = if has_bias { vocab_size } else { 0 };
    LayerCost {
        active_params: hidden * vocab_size + bias,
        flops: 2.0 * (hidden * vocab_size) as f64,
        keys_read: 0,
        state_floats: 0,
    }
}

/// Analytic dense training FLOPs estimate `6 * N * D` (`2*N*D` forward plus
/// `4*N*D` backward) for `active_params` parameters over `tokens` tokens.
pub fn training_flops_6nd(active_params: u64, tokens: u64) -> f64 {
    6.0 * active_params as f64 * tokens as f64
}

/// Arithmetic intensity in FLOPs per byte moved (`0.0` when `bytes_moved == 0`
/// or `flops` is non-positive / non-finite).
pub fn arithmetic_intensity(flops: f64, bytes_moved: u64) -> f64 {
    if bytes_moved == 0 || !flops.is_finite() || flops <= 0.0 {
        return 0.0;
    }
    flops / bytes_moved as f64
}

/// Attainable throughput ceiling in FLOP/s under a simple compute/bandwidth
/// roofline: `min(peak_flops_per_sec, peak_bandwidth_bytes_per_sec * intensity)`.
pub fn roofline_flops_per_sec(
    peak_flops_per_sec: f64,
    peak_bandwidth_bytes_per_sec: f64,
    intensity: f64,
) -> f64 {
    if !(peak_flops_per_sec.is_finite()
        && peak_flops_per_sec > 0.0
        && peak_bandwidth_bytes_per_sec.is_finite()
        && peak_bandwidth_bytes_per_sec > 0.0
        && intensity.is_finite()
        && intensity > 0.0)
    {
        return 0.0;
    }
    peak_flops_per_sec.min(peak_bandwidth_bytes_per_sec * intensity)
}

/// A dense two-layer MLP, per token.
pub fn dense_mlp_cost(hidden: usize, intermediate: usize) -> LayerCost {
    let params = 2 * hidden * intermediate + hidden + intermediate;
    LayerCost {
        active_params: params,
        flops: 2.0 * (2 * hidden * intermediate) as f64,
        keys_read: 0,
        state_floats: 0,
    }
}

pub fn dense_ffn_cost(hidden: usize, intermediate: usize, kind: crate::vit::FfnKind) -> LayerCost {
    match kind {
        crate::vit::FfnKind::Gelu => dense_mlp_cost(hidden, intermediate),
        crate::vit::FfnKind::SwiGlu => LayerCost {
            active_params: 3 * hidden * intermediate + 2 * intermediate + hidden,
            flops: 6.0 * (hidden * intermediate) as f64,
            keys_read: 0,
            state_floats: 0,
        },
    }
}

/// A routed expert layer with GELU MLPs, per token. See [`moe_cost_with_ffn`]
/// for SwiGLU experts (which carry 1.5x the matmul FLOPs of GELU).
pub fn moe_cost(
    hidden: usize,
    intermediate: usize,
    experts: usize,
    top_k: usize,
    router_in: usize,
    latent: Option<usize>,
) -> LayerCost {
    moe_cost_with_ffn(
        hidden,
        intermediate,
        experts,
        top_k,
        router_in,
        latent,
        crate::vit::FfnKind::Gelu,
    )
}

/// A routed expert layer, per token: the router (optionally through a latent
/// projection) plus `top_k` expert FFNs of the given [`crate::vit::FfnKind`]
/// (`Gelu` = `4*h*i` FLOPs, `SwiGlu` = `6*h*i` FLOPs, fixing the 1.5x
/// SwiGLU undercount). The unselected experts are resident but not active,
/// which is the whole point of the count.
pub fn moe_cost_with_ffn(
    hidden: usize,
    intermediate: usize,
    experts: usize,
    top_k: usize,
    router_in: usize,
    latent: Option<usize>,
    ffn_kind: crate::vit::FfnKind,
) -> LayerCost {
    let router_params = match latent {
        Some(l) => router_in * l + l * experts + experts,
        None => router_in * experts + experts,
    };
    let router_flops = 2.0 * (router_params - experts) as f64;
    let expert = dense_ffn_cost(hidden, intermediate, ffn_kind);
    let k = if experts == 0 {
        0
    } else {
        top_k.min(experts).max(1)
    };
    LayerCost {
        active_params: router_params + k * expert.active_params,
        flops: router_flops + k as f64 * expert.flops,
        keys_read: 0,
        state_floats: 0,
    }
}

/// Value experts over a shared base (Phase 26): the router plus `top_k`
/// rank-`rank` deltas, per token. The base value projection is already in
/// [`attention_cost`].
pub fn value_experts_cost(
    hidden: usize,
    rank: usize,
    experts: usize,
    top_k: usize,
    router_in: usize,
    latent: Option<usize>,
) -> LayerCost {
    let router_params = match latent {
        Some(l) => router_in * l + l * experts + experts,
        None => router_in * experts + experts,
    };
    let per_delta = 2 * hidden * rank;
    let k = top_k.min(experts).max(1);
    LayerCost {
        active_params: router_params + k * per_delta,
        flops: 2.0 * (router_params - experts) as f64 + k as f64 * 2.0 * per_delta as f64,
        keys_read: 0,
        state_floats: 0,
    }
}

/// The cost of a whole trunk for one token that sees `positions` keys.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct TrunkCost {
    pub layers: Vec<LayerCost>,
}

impl TrunkCost {
    pub fn total(&self) -> LayerCost {
        self.layers
            .iter()
            .fold(LayerCost::default(), |acc, l| acc.plus(*l))
    }

    /// Cost of executing only `span` of the layers.
    pub fn span(&self, span: std::ops::Range<usize>) -> LayerCost {
        // Clamp both ends, and the start to the end: a reversed range is an
        // empty span, not a slice-index panic.
        let end = span.end.min(self.layers.len());
        let start = span.start.min(end);
        self.layers[start..end]
            .iter()
            .fold(LayerCost::default(), |acc, l| acc.plus(*l))
    }

    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }
}

/// Counts what a run actually executed, so a cost model can be checked
/// against it rather than trusted.
///
/// Component fields (`embed_flops`, `lm_head_flops`, `rms_norm_flops`,
/// `rope_flops`) are included in `flops` when charged via their respective
/// `charge_*` helpers so `flops` remains the single total for MFU and
/// arithmetic intensity.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ComputeLedger {
    /// Layer executions, summed over tokens.
    pub layer_token_evaluations: usize,
    /// Full trunk passes.
    pub forward_passes: usize,
    /// Tokens the passes produced.
    pub tokens_emitted: usize,
    /// Total FLOPs charged by the cost model for those executions.
    pub flops: f64,
    /// FLOPs charged to token embedding lookups (included in `flops`).
    #[serde(default)]
    pub embed_flops: f64,
    /// FLOPs charged to unembedding / LM-head projections (included in `flops`).
    #[serde(default)]
    pub lm_head_flops: f64,
    /// FLOPs charged to RMSNorm layers (included in `flops`).
    #[serde(default)]
    pub rms_norm_flops: f64,
    /// FLOPs charged to rotary position embeddings (included in `flops`).
    #[serde(default)]
    pub rope_flops: f64,
    /// Bytes moved across memory for roofline arithmetic intensity.
    #[serde(default)]
    pub bytes_moved: u64,
}

impl ComputeLedger {
    pub fn charge_layers(&mut self, layers: usize, tokens: usize, cost_per_layer_token: f64) {
        self.layer_token_evaluations += layers * tokens;
        self.flops += layers as f64 * tokens as f64 * cost_per_layer_token;
    }

    pub fn charge_pass(&mut self) {
        self.forward_passes += 1;
    }

    /// Accumulate bytes moved across memory (saturating on overflow).
    pub fn charge_bytes(&mut self, bytes: u64) {
        self.bytes_moved = self.bytes_moved.saturating_add(bytes);
    }

    /// Record token embedding lookups: zero arithmetic FLOPs, plus
    /// `tokens * hidden * bytes_per_elem` bytes read from the embedding table.
    pub fn charge_embed(&mut self, tokens: usize, hidden: usize, bytes_per_elem: usize) {
        self.embed_flops += 0.0;
        let bytes = tokens.saturating_mul(hidden).saturating_mul(bytes_per_elem) as u64;
        self.charge_bytes(bytes);
    }

    /// Record an LM-head projection over `tokens` tokens, updating both
    /// `lm_head_flops`/`flops` and `bytes_moved` (weights + input + logits).
    pub fn charge_lm_head(
        &mut self,
        tokens: usize,
        hidden: usize,
        vocab_size: usize,
        has_bias: bool,
        bytes_per_elem: usize,
    ) {
        if tokens == 0 {
            return;
        }
        let cost = lm_head_cost(vocab_size, hidden, has_bias);
        let f = tokens as f64 * cost.flops;
        self.lm_head_flops += f;
        self.flops += f;
        let elems = cost
            .active_params
            .saturating_add(tokens.saturating_mul(hidden.saturating_add(vocab_size)));
        self.charge_bytes(elems.saturating_mul(bytes_per_elem) as u64);
    }

    /// Record RMSNorm over `tokens` tokens of width `hidden`.
    pub fn charge_rms_norm(&mut self, tokens: usize, hidden: usize) {
        let f = tokens as f64 * rms_norm_cost(hidden).flops;
        self.rms_norm_flops += f;
        self.flops += f;
    }

    /// Record RoPE applied to `heads` query heads and `kv_heads` key heads
    /// across `rotary_dim` channels for `tokens` tokens.
    pub fn charge_rope(&mut self, tokens: usize, heads: usize, kv_heads: usize, rotary_dim: usize) {
        let f = tokens as f64 * rope_cost(heads, kv_heads, rotary_dim).flops;
        self.rope_flops += f;
        self.flops += f;
    }

    /// Charge the dense `6 * N * D` training FLOPs estimate.
    pub fn charge_training_6nd(&mut self, active_params: u64, tokens: u64) {
        self.flops += training_flops_6nd(active_params, tokens);
    }

    /// Layer evaluations per emitted token: a full trunk of `L` layers is `L`.
    pub fn layers_per_token(&self) -> f64 {
        if self.tokens_emitted == 0 {
            return 0.0;
        }
        self.layer_token_evaluations as f64 / self.tokens_emitted as f64
    }

    /// Arithmetic intensity (`flops / bytes_moved`) in FLOPs per byte.
    pub fn arithmetic_intensity(&self) -> f64 {
        arithmetic_intensity(self.flops, self.bytes_moved)
    }

    /// Roofline throughput ceiling in FLOP/s at this ledger's arithmetic
    /// intensity.
    pub fn roofline_flops_per_sec(
        &self,
        peak_flops_per_sec: f64,
        peak_bandwidth_bytes_per_sec: f64,
    ) -> f64 {
        roofline_flops_per_sec(
            peak_flops_per_sec,
            peak_bandwidth_bytes_per_sec,
            self.arithmetic_intensity(),
        )
    }

    /// Whether this ledger's arithmetic intensity sits below the hardware
    /// ridge point (`peak_flops_per_sec / peak_bandwidth_bytes_per_sec`).
    pub fn is_memory_bound(
        &self,
        peak_flops_per_sec: f64,
        peak_bandwidth_bytes_per_sec: f64,
    ) -> bool {
        if self.bytes_moved == 0
            || !(peak_flops_per_sec.is_finite()
                && peak_flops_per_sec > 0.0
                && peak_bandwidth_bytes_per_sec.is_finite()
                && peak_bandwidth_bytes_per_sec > 0.0)
        {
            return false;
        }
        let ridge = peak_flops_per_sec / peak_bandwidth_bytes_per_sec;
        self.arithmetic_intensity() < ridge
    }

    /// Model FLOPs utilization (`flops / peak_flops`), where `peak_flops` is
    /// the total theoretical hardware FLOP budget over the same interval.
    ///
    /// Note on Ampere SM86 BF16 training: with FP32 accumulation, dense BF16
    /// Tensor Core peak is **2x** FP32 CUDA-core peak (e.g. RTX 3090:
    /// `71.2e12` FLOP/s, RTX 3060: `25.4e12` FLOP/s), not 4x.
    pub fn mfu(&self, peak_flops: f64) -> f64 {
        if !(peak_flops.is_finite() && peak_flops > 0.0 && self.flops.is_finite()) {
            return 0.0;
        }
        self.flops / peak_flops
    }

    /// Model FLOPs utilization over `elapsed_secs` at `peak_flops_per_sec`.
    pub fn mfu_for_duration(&self, peak_flops_per_sec: f64, elapsed_secs: f64) -> f64 {
        if !(peak_flops_per_sec.is_finite()
            && peak_flops_per_sec > 0.0
            && elapsed_secs.is_finite()
            && elapsed_secs > 0.0)
        {
            return 0.0;
        }
        self.mfu(peak_flops_per_sec * elapsed_secs)
    }
}

/// Numerical certificates for exact cost-accounting formulas, head validation,
/// and roofline/MFU identities.
pub fn certificate_checks() -> anyhow::Result<Vec<crate::verify::Certificate>> {
    use crate::verify::Certificate;
    use crate::vit::FfnKind;

    // 1. Causal attention prefill vs decode, exact GQA bias, and SwiGLU MoE.
    let gqa_prefill = attention_cost_checked(
        AttentionMode::Dense,
        16,
        4,
        5,
        AttentionCostOptions {
            kv_heads: 2,
            explicit_head_dim: None,
            has_bias: true,
            gated: false,
            causal_prefill: true,
        },
    )?;
    let gqa_biasless = attention_cost_checked(
        AttentionMode::Dense,
        16,
        4,
        5,
        AttentionCostOptions {
            kv_heads: 2,
            explicit_head_dim: None,
            has_bias: false,
            gated: false,
            causal_prefill: true,
        },
    )?;
    let gqa_decode = attention_cost_checked(
        AttentionMode::Dense,
        16,
        4,
        5,
        AttentionCostOptions {
            kv_heads: 2,
            explicit_head_dim: None,
            has_bias: true,
            gated: false,
            causal_prefill: false,
        },
    )?;
    let gqa_legacy = attention_cost_full(AttentionMode::Dense, 16, 4, 2, false, 5);
    let gqa_l1_prefill = attention_cost_checked(
        AttentionMode::Dense,
        16,
        4,
        1,
        AttentionCostOptions {
            kv_heads: 2,
            explicit_head_dim: None,
            has_bias: true,
            gated: false,
            causal_prefill: true,
        },
    )?;
    let gqa_l1_decode = attention_cost_full(AttentionMode::Dense, 16, 4, 2, false, 1);
    let sliding_prefill = attention_cost_checked(
        AttentionMode::Sliding { window: 2 },
        16,
        4,
        4,
        AttentionCostOptions {
            kv_heads: 2,
            explicit_head_dim: None,
            has_bias: false,
            gated: false,
            causal_prefill: true,
        },
    )?;
    let moe_gelu = moe_cost_with_ffn(8, 16, 4, 2, 12, None, FfnKind::Gelu);
    let moe_swiglu = moe_cost_with_ffn(8, 16, 4, 2, 12, None, FfnKind::SwiGlu);
    let moe_legacy = moe_cost(8, 16, 4, 2, 12, None);

    // Manual counts for h=16, heads=4, kv_heads=2 (kv_dim=8), L=5:
    // weights = 2*16*16 + 2*16*8 = 768; bias = 2*16 + 2*8 = 48 (not 64).
    // causal prefill mix = 2*(5+1)*16 = 192; decode mix = 4*5*16 = 320.
    // sliding w=2, L=4: mean visible = (1+2+2+2)/4 = 1.75 -> mix = 4*1.75*16 = 112.
    // MoE h=8, i=16, E=4, k=2, r=12: router = 52 params / 96 FLOPs;
    // GELU expert = 280 / 512; SwiGLU expert = 424 / 768 (exact 1.5x).
    let expert_gelu_flops = moe_gelu.flops - 96.0;
    let expert_swiglu_flops = moe_swiglu.flops - 96.0;
    let causal_and_moe_res = [
        (gqa_prefill.active_params as f64 - 816.0).abs(),
        (gqa_prefill.flops - 1728.0).abs(),
        (gqa_biasless.active_params as f64 - 768.0).abs(),
        (gqa_biasless.flops - 1728.0).abs(),
        (gqa_decode.active_params as f64 - 816.0).abs(),
        (gqa_decode.flops - 1856.0).abs(),
        (gqa_legacy.active_params as f64 - gqa_decode.active_params as f64).abs(),
        (gqa_legacy.flops - gqa_decode.flops).abs(),
        (gqa_l1_prefill.flops - gqa_l1_decode.flops).abs(),
        (sliding_prefill.flops - (1536.0 + 112.0)).abs(),
        (moe_gelu.active_params as f64 - 612.0).abs(),
        (moe_gelu.flops - 1120.0).abs(),
        (moe_legacy.flops - moe_gelu.flops).abs(),
        (moe_swiglu.active_params as f64 - 900.0).abs(),
        (moe_swiglu.flops - 1632.0).abs(),
        (expert_swiglu_flops / expert_gelu_flops - 1.5).abs(),
    ]
    .into_iter()
    .fold(0.0_f64, f64::max);

    // 2. checked_head_dim refuses remainder / invalid inputs and honors explicit dim.
    let mut head_failures = 0usize;
    if checked_head_dim(10, 3, None).is_ok() {
        head_failures += 1;
    }
    if checked_head_dim(10, 0, None).is_ok() {
        head_failures += 1;
    }
    if checked_head_dim(0, 4, None).is_ok() {
        head_failures += 1;
    }
    if checked_head_dim(10, 3, Some(0)).is_ok() {
        head_failures += 1;
    }
    if checked_head_dim(10, 3, Some(4)).ok() != Some(4) {
        head_failures += 1;
    }
    if checked_head_dim(12, 3, None).ok() != Some(4) {
        head_failures += 1;
    }
    if attention_cost_checked(
        AttentionMode::Dense,
        10,
        3,
        4,
        AttentionCostOptions::default(),
    )
    .is_ok()
    {
        head_failures += 1;
    }
    if attention_cost_checked(
        AttentionMode::Dense,
        12,
        4,
        4,
        AttentionCostOptions {
            kv_heads: 3,
            ..AttentionCostOptions::default()
        },
    )
    .is_ok()
    {
        head_failures += 1;
    }

    // 3. ComputeLedger breakdown, 6*N*D, roofline, and MFU identities.
    let mut ledger = ComputeLedger::default();
    ledger.charge_layers(2, 4, 100.0);
    ledger.charge_embed(4, 16, 2);
    ledger.charge_rms_norm(4, 16);
    ledger.charge_rope(4, 4, 2, 8);
    ledger.charge_lm_head(4, 16, 32, false, 2);
    let expected_embed_bytes = 4u64 * 16 * 2;
    let expected_lm_bytes = (16u64 * 32 + 4 * (16 + 32)) * 2;
    let expected_bytes = expected_embed_bytes + expected_lm_bytes;
    let expected_rms = 4.0 * 5.0 * 16.0;
    let expected_rope = 4.0 * (4.0 + 2.0) * 3.0 * 8.0;
    let expected_lm = 4.0 * 2.0 * 16.0 * 32.0;
    let expected_total = 800.0 + expected_rms + expected_rope + expected_lm;

    // SM86 RTX 3090 BF16+FP32-acc peak = 71.2 TF (2x FP32), BW = 936 GB/s.
    let peak_flops_per_sec = 71.2e12;
    let peak_bw = 936.0e9;
    let mfu_ledger = ComputeLedger {
        flops: 35.6e12,
        ..ComputeLedger::default()
    };
    let expected_ai = expected_total / expected_bytes as f64;
    let rel = |a: f64, b: f64| (a - b).abs() / b.abs().max(1.0);
    let roofline_res = [
        rel(ledger.embed_flops, 0.0),
        rel(ledger.rms_norm_flops, expected_rms),
        rel(ledger.rope_flops, expected_rope),
        rel(ledger.lm_head_flops, expected_lm),
        rel(ledger.flops, expected_total),
        rel(ledger.bytes_moved as f64, expected_bytes as f64),
        rel(ledger.arithmetic_intensity(), expected_ai),
        rel(training_flops_6nd(1_000_000, 2_000), 1.2e10),
        rel(
            roofline_flops_per_sec(peak_flops_per_sec, peak_bw, 10.0),
            9.36e12,
        ),
        rel(
            roofline_flops_per_sec(peak_flops_per_sec, peak_bw, 200.0),
            peak_flops_per_sec,
        ),
        rel(mfu_ledger.mfu(peak_flops_per_sec), 0.5),
        rel(mfu_ledger.mfu(0.0), 0.0),
        if ledger.is_memory_bound(peak_flops_per_sec, peak_bw) {
            0.0
        } else {
            1.0
        },
    ]
    .into_iter()
    .fold(0.0_f64, f64::max);

    Ok(vec![
        Certificate {
            group: "cost",
            name: "causal_attention_and_swiglu_moe_match_manual_counts",
            theorem: "Causal prefill mixing FLOPs equal 2*(L+1)*q_dim, GQA biases equal q_dim+2*kv_dim+h (0 biasless), and SwiGLU MoE expert FLOPs equal 1.5x GELU.",
            residual: causal_and_moe_res,
            tolerance: 0.0,
        },
        Certificate {
            group: "cost",
            name: "checked_head_dim_refuses_remainder",
            theorem: "checked_head_dim rejects zero heads, zero hidden, non-divisible hidden/heads without explicit head_dim, zero explicit head_dim, and invalid kv_heads.",
            residual: head_failures as f64,
            tolerance: 0.0,
        },
        Certificate {
            group: "cost",
            name: "mfu_and_roofline_identities",
            theorem: "ComputeLedger component FLOPs sum into total flops, 6*N*D matches analytic training FLOPs, roofline obeys min(peak, bw*AI), and MFU matches flops/peak_flops.",
            residual: roofline_res,
            tolerance: 1e-12,
        },
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dense_ffn_cost_formulas() {
        use crate::vit::FfnKind;
        let gelu = dense_ffn_cost(8, 16, FfnKind::Gelu);
        assert_eq!(gelu, dense_mlp_cost(8, 16));
        assert_eq!(gelu.active_params, 280);
        assert_eq!(gelu.flops, 512.0);
        let swiglu = dense_ffn_cost(8, 16, FfnKind::SwiGlu);
        assert_eq!(swiglu.active_params, 424);
        assert_eq!(swiglu.flops, 768.0);
        assert_eq!(swiglu.keys_read, 0);
        assert_eq!(swiglu.state_floats, 0);
        let expert = moe_cost(8, 16, 4, 1, 12, None);
        assert_eq!(expert.active_params, 12 * 4 + 4 + gelu.active_params);
        assert_eq!(expert.flops, 2.0 * 12.0 * 4.0 + gelu.flops);
    }

    #[test]
    fn test_attention_costs_are_hand_checkable() {
        let h = 8;
        let dense = attention_cost(AttentionMode::Dense, h, 2, 10);
        assert_eq!(dense.active_params, 4 * 64 + 32);
        assert_eq!(dense.flops, 2.0 * 256.0 + 4.0 * 10.0 * 8.0);
        assert_eq!(dense.keys_read, 10);
        let sliding = attention_cost(AttentionMode::Sliding { window: 4 }, h, 2, 10);
        assert_eq!(sliding.keys_read, 4);
        assert!(sliding.flops < dense.flops);
        let retrieval = attention_cost(AttentionMode::Retrieval { top_k: 2 }, h, 2, 10);
        assert_eq!(retrieval.keys_read, 2);
        assert!(retrieval.flops < dense.flops && retrieval.flops > sliding.flops);
        let linear = attention_cost(AttentionMode::Linear, h, 2, 10);
        assert_eq!(linear.keys_read, 0);
        assert_eq!(linear.state_floats, 2 * (16 + 4));
        // Linear attention's cost does not grow with the sequence.
        assert_eq!(
            linear.flops,
            attention_cost(AttentionMode::Linear, h, 2, 10_000).flops
        );
        let learned = attention_cost(AttentionMode::Learned, h, 2, 10);
        assert!(learned.flops > dense.flops);
    }

    #[test]
    fn test_moe_and_value_costs_scale_with_top_k_not_experts() {
        let one = moe_cost(8, 16, 4, 1, 12, None);
        let two = moe_cost(8, 16, 4, 2, 12, None);
        let eight = moe_cost(8, 16, 8, 1, 12, None);
        assert_eq!(
            two.active_params - one.active_params,
            dense_mlp_cost(8, 16).active_params
        );
        assert_eq!(
            eight.active_params - one.active_params,
            4 * 12 + 4,
            "only the router widens"
        );
        let latent = moe_cost(8, 16, 4, 1, 12, Some(2));
        assert!(
            latent.active_params < one.active_params,
            "a latent router is cheaper than a full one"
        );
        let v = value_experts_cost(8, 2, 4, 2, 12, None);
        assert_eq!(v.active_params, 12 * 4 + 4 + 2 * (2 * 8 * 2));
        let trunk = TrunkCost {
            layers: vec![one, two],
        };
        assert_eq!(
            trunk.total().active_params,
            one.active_params + two.active_params
        );
        assert_eq!(trunk.span(1..2).active_params, two.active_params);
        assert_eq!(trunk.span(0..9).flops, trunk.total().flops);
        let top = trunk.num_layers();
        assert_eq!(trunk.span(top..top - 1), LayerCost::default());
    }

    #[test]
    fn test_ledger_counts_layer_evaluations() {
        let mut ledger = ComputeLedger::default();
        ledger.charge_layers(4, 3, 10.0);
        ledger.charge_pass();
        ledger.tokens_emitted = 3;
        assert_eq!(ledger.layer_token_evaluations, 12);
        assert_eq!(ledger.flops, 120.0);
        assert_eq!(ledger.layers_per_token(), 4.0);
        assert_eq!(ComputeLedger::default().layers_per_token(), 0.0);
    }

    #[test]
    fn test_compute_ledger_legacy_json_defaults() -> anyhow::Result<()> {
        let legacy =
            r#"{"layer_token_evaluations":2,"forward_passes":1,"tokens_emitted":2,"flops":50.0}"#;
        let parsed: ComputeLedger = serde_json::from_str(legacy)?;
        assert_eq!(parsed.flops, 50.0);
        assert_eq!(parsed.embed_flops, 0.0);
        assert_eq!(parsed.lm_head_flops, 0.0);
        assert_eq!(parsed.rms_norm_flops, 0.0);
        assert_eq!(parsed.rope_flops, 0.0);
        assert_eq!(parsed.bytes_moved, 0);
        assert_eq!(parsed.arithmetic_intensity(), 0.0);
        Ok(())
    }

    #[test]
    fn test_cost_certificate_checks_pass() -> anyhow::Result<()> {
        let certs = certificate_checks()?;
        assert_eq!(certs.len(), 3);
        for c in &certs {
            assert!(
                c.passed(),
                "certificate {}/{} failed: residual {} > tol {}",
                c.group,
                c.name,
                c.residual,
                c.tolerance
            );
        }
        Ok(())
    }
}
