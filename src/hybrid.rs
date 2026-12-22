//! Hybrid attention stack (roadmap Phase 25): per-layer attention modes,
//! rotary positions, and the per-layer inference state each mode needs.
//!
//! The language trunk of Phase 19 attends densely in every layer. That is the
//! right *control*, but it is not the only way to spend attention compute:
//! GLM-5.3-Flash and Nemotron 3 interleave cheap recurrent / linear layers
//! with a few expensive precise ones, and the roadmap asks for that mixture to
//! be **configurable** so 1:1, 2:1, 3:1, 4:1 and learned schedules can be
//! compared on the same trunk. This module holds the four modes, the schedule
//! that assigns one to every layer, and the mathematics each mode needs; the
//! wiring into the layer lives in [`crate::vit`].
//!
//! | Mode | Cost per token | What it keeps at decode time |
//! |---|---|---|
//! | [`AttentionMode::Dense`] | `O(n)` keys | every key and value |
//! | [`AttentionMode::Sliding`] | `O(w)` keys | the last `w - 1` keys and values |
//! | [`AttentionMode::Retrieval`] | scores `O(n)`, values `O(k)` | every key and value; reads only the `k` best |
//! | [`AttentionMode::Linear`] | `O(d^2)` | a `[d, d]` state and a `[d]` normalizer |
//! | [`AttentionMode::Learned`] | dense + linear | both |
//!
//! # Linear attention, and why its state form is exact
//!
//! With a positive feature map `phi` (here `elu(x) + 1`), causal linear
//! attention is
//!
//! ```text
//! out_i = phi(q_i)^T S_i / (phi(q_i) . z_i),   S_i = sum_{j<=i} phi(k_j) v_j^T,   z_i = sum_{j<=i} phi(k_j)
//! ```
//!
//! which is a recurrence in `(S, z)` -- the "recurrent state" of a
//! Mamba/KDA-style layer -- **and** the masked matrix product
//! `(phi(Q) phi(K)^T ⊙ M) V` row-normalized. The two are the same numbers up to
//! summation order, so the decode-time state is not an approximation of the
//! training-time computation; certificate `hybrid/linear_state_matches_masked_form`
//! demands they agree.
//!
//! # Rotary positions
//!
//! The Phase 19 model adds a learned table to the embedding, which bounds the
//! sequence length by the table and stops a cache at that edge. Rotary
//! positions ([`PositionKind::Rotary`]) rotate each query/key pair by an angle
//! proportional to its absolute position, so a score depends only on the
//! *distance* `i - j` (certificate `hybrid/rotary_scores_depend_on_distance`),
//! any offset is valid, and a sliding-window or linear layer can continue
//! past any fixed context. What rotary positions do **not** promise is that a
//! model trained on short sequences generalizes to long ones; that is a
//! quality question for a GPU.

use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use burn::tensor::{
    backend::{Backend, DeviceId, DeviceOps},
    Bool, IndexingUpdateOp, Int, Tensor, TensorPrimitive,
};
use serde::{Deserialize, Serialize};

/// How one layer attends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum AttentionMode {
    /// Standard softmax attention over every earlier position: the control.
    Dense,
    /// Softmax attention over the last `window` positions (the query included).
    Sliding { window: usize },
    /// Softmax attention over the `top_k` highest-scoring earlier positions:
    /// sparse retrieval. The scores are still computed for every key -- the
    /// saving is in what is *read*, which is what a value-bandwidth-bound
    /// decoder pays for.
    Retrieval { top_k: usize },
    /// Causal linear attention with a recurrent state (see the module docs).
    Linear,
    /// A learned per-layer mixture of dense and linear attention: training
    /// decides the schedule.
    Learned,
}

impl AttentionMode {
    /// Short name, as accepted by [`AttentionSchedule::parse`].
    pub fn name(&self) -> String {
        match self {
            Self::Dense => "dense".into(),
            Self::Sliding { window } => format!("sliding{window}"),
            Self::Retrieval { top_k } => format!("retrieval{top_k}"),
            Self::Linear => "linear".into(),
            Self::Learned => "learned".into(),
        }
    }

    /// One letter, for compact schedule strings: `D`, `S`, `R`, `L`, `M`.
    pub fn letter(&self) -> char {
        match self {
            Self::Dense => 'D',
            Self::Sliding { .. } => 'S',
            Self::Retrieval { .. } => 'R',
            Self::Linear => 'L',
            Self::Learned => 'M',
        }
    }

    /// Whether a key/value cache is what this mode keeps at decode time.
    pub fn keeps_kv(&self) -> bool {
        !matches!(self, Self::Linear)
    }

    /// Whether the linear-attention state is part of what this mode keeps.
    pub fn keeps_linear_state(&self) -> bool {
        matches!(self, Self::Linear | Self::Learned)
    }

    /// Parse one mode: `dense`, `linear`, `learned`, `sliding<w>`,
    /// `retrieval<k>`, or the single letters `D L M S R` (with the default
    /// window / top-k).
    pub fn parse(text: &str, default_window: usize, default_top_k: usize) -> anyhow::Result<Self> {
        let t = text.trim();
        let lower = t.to_ascii_lowercase();
        Ok(match lower.as_str() {
            "dense" | "d" | "full" => Self::Dense,
            "linear" | "l" | "recurrent" => Self::Linear,
            "learned" | "m" | "mixed" => Self::Learned,
            "sliding" | "s" | "window" => Self::Sliding {
                window: default_window,
            },
            "retrieval" | "r" | "sparse" => Self::Retrieval {
                top_k: default_top_k,
            },
            _ => {
                if let Some(rest) = lower.strip_prefix("sliding") {
                    let window: usize = rest
                        .parse()
                        .map_err(|e| anyhow::anyhow!("bad sliding window in '{t}': {e}"))?;
                    anyhow::ensure!(window >= 1, "a sliding window must be at least 1");
                    Self::Sliding { window }
                } else if let Some(rest) = lower.strip_prefix("retrieval") {
                    let top_k: usize = rest
                        .parse()
                        .map_err(|e| anyhow::anyhow!("bad retrieval top-k in '{t}': {e}"))?;
                    anyhow::ensure!(top_k >= 1, "retrieval must read at least 1 key");
                    Self::Retrieval { top_k }
                } else {
                    anyhow::bail!("unknown attention mode '{t}' (expected dense|linear|learned|sliding<w>|retrieval<k>)")
                }
            }
        })
    }
}

/// One attention mode per layer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttentionSchedule {
    pub modes: Vec<AttentionMode>,
}

impl AttentionSchedule {
    /// Every layer dense: the pre-Phase-25 trunk.
    pub fn dense(num_layers: usize) -> Self {
        Self {
            modes: vec![AttentionMode::Dense; num_layers],
        }
    }

    /// `cheap` layers of `filler` for every `expensive` layer of `precise`,
    /// the precise one last in each group (so the trunk ends on a precise
    /// layer whenever the ratio divides the depth).
    pub fn ratio(
        num_layers: usize,
        cheap: usize,
        filler: AttentionMode,
        precise: AttentionMode,
    ) -> Self {
        let group = cheap + 1;
        let modes = (0..num_layers)
            .map(|i| {
                if i % group == group - 1 {
                    precise
                } else {
                    filler
                }
            })
            .collect();
        Self { modes }
    }

    /// Parse a schedule for `num_layers` layers.
    ///
    /// Accepted forms:
    /// - a single mode name (`dense`, `linear`, ...): every layer;
    /// - `<cheap>:1`, e.g. `3:1`: three linear layers per dense one;
    /// - `<cheap>:1@<mode>` to pick the cheap mode, e.g. `3:1@sliding64`;
    /// - a comma-separated list, one entry per layer, e.g.
    ///   `linear,linear,dense,linear`;
    /// - a letter pattern such as `LLLD`, repeated to cover the depth
    ///   (`D` dense, `L` linear, `M` learned, `S` sliding, `R` retrieval).
    pub fn parse(
        text: &str,
        num_layers: usize,
        default_window: usize,
        default_top_k: usize,
    ) -> anyhow::Result<Self> {
        let t = text.trim();
        anyhow::ensure!(num_layers > 0, "a schedule needs at least one layer");
        if t.is_empty() {
            return Ok(Self::dense(num_layers));
        }
        if let Some((cheap, rest)) = t.split_once(':') {
            let cheap: usize = cheap
                .trim()
                .parse()
                .map_err(|e| anyhow::anyhow!("bad ratio '{t}': {e}"))?;
            let (one, filler) = match rest.split_once('@') {
                Some((one, mode)) => (
                    one,
                    AttentionMode::parse(mode, default_window, default_top_k)?,
                ),
                None => (rest, AttentionMode::Linear),
            };
            anyhow::ensure!(one.trim() == "1", "a ratio is written <cheap>:1, got '{t}'");
            return Ok(Self::ratio(num_layers, cheap, filler, AttentionMode::Dense));
        }
        if t.contains(',') {
            let modes: Vec<AttentionMode> = t
                .split(',')
                .map(|m| AttentionMode::parse(m, default_window, default_top_k))
                .collect::<anyhow::Result<_>>()?;
            anyhow::ensure!(
                modes.len() == num_layers,
                "schedule lists {} modes for {num_layers} layers",
                modes.len()
            );
            return Ok(Self { modes });
        }
        // A whole-string mode name (`dense`, `sliding4`, …) applies to every
        // layer. This parse is a probe: on failure the letter-pattern parse
        // below is authoritative and propagates its own error.
        if t.len() > 1 {
            match AttentionMode::parse(t, default_window, default_top_k) {
                Ok(mode) => {
                    return Ok(Self {
                        modes: vec![mode; num_layers],
                    });
                }
                Err(e) => {
                    _ = e;
                }
            }
        }
        // A letter pattern, repeated across the depth.
        let pattern: Vec<AttentionMode> = t
            .chars()
            .map(|c| AttentionMode::parse(&c.to_string(), default_window, default_top_k))
            .collect::<anyhow::Result<_>>()?;
        Ok(Self {
            modes: (0..num_layers)
                .map(|i| pattern[i % pattern.len()])
                .collect(),
        })
    }

    pub fn num_layers(&self) -> usize {
        self.modes.len()
    }

    pub fn mode(&self, layer: usize) -> AttentionMode {
        self.modes
            .get(layer)
            .copied()
            .unwrap_or(AttentionMode::Dense)
    }

    pub fn is_all_dense(&self) -> bool {
        self.modes.iter().all(|m| *m == AttentionMode::Dense)
    }

    /// The letter pattern, e.g. `LLLDLLLD`.
    pub fn pattern(&self) -> String {
        self.modes.iter().map(AttentionMode::letter).collect()
    }

    /// Count of layers per mode letter, e.g. `6L 2D`.
    pub fn summary(&self) -> String {
        let mut counts: Vec<(char, usize)> = Vec::new();
        for m in &self.modes {
            let c = m.letter();
            match counts.iter_mut().find(|(k, _)| *k == c) {
                Some((_, n)) => *n += 1,
                None => counts.push((c, 1)),
            }
        }
        counts
            .iter()
            .map(|(c, n)| format!("{n}{c}"))
            .collect::<Vec<_>>()
            .join(" ")
    }
}

/// How positions enter the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PositionKind {
    /// A learned `[context, hidden]` table added to the embedding (Phase 19).
    /// Bounds the sequence length by the table.
    #[default]
    Learned,
    /// Rotary embedding applied to queries and keys in every layer. No table,
    /// no bound: any absolute offset is valid.
    Rotary,
    /// No position signal at all (NoPE). Causal masking alone breaks the
    /// symmetry; a control for the position ablation.
    None,
}

impl PositionKind {
    pub fn parse(text: &str) -> anyhow::Result<Self> {
        Ok(match text.trim().to_ascii_lowercase().as_str() {
            "learned" | "table" | "absolute" => Self::Learned,
            "rotary" | "rope" => Self::Rotary,
            "none" | "nope" => Self::None,
            other => {
                anyhow::bail!("unknown position kind '{other}' (expected learned|rotary|none)")
            }
        })
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::Learned => "learned",
            Self::Rotary => "rotary",
            Self::None => "none",
        }
    }

    /// Whether the sequence length is bounded by a position table.
    pub fn is_bounded(&self) -> bool {
        matches!(self, Self::Learned)
    }
}

// ------------------------------------------------------------ masks --

/// Additive mask `[1, 1, m, total]` for `m` queries at absolute positions
/// `query_offset + j` over `total` keys whose first key sits at absolute
/// position `key_offset`. A key is visible when it is not in the future and,
/// with `window = Some(w)`, when it is among the last `w` positions up to and
/// including the query.
pub fn attention_mask<B: Backend>(
    m: usize,
    total: usize,
    query_offset: usize,
    key_offset: usize,
    window: Option<usize>,
    device: &B::Device,
) -> Tensor<B, 4> {
    if m == 1
        && window.is_none()
        && matches!(
            (key_offset.checked_add(total), query_offset.checked_add(1)),
            (Some(end), Some(limit)) if end <= limit
        )
    {
        return Tensor::<B, 4>::zeros([1, 1, 1, total], device);
    }
    let mut values = Vec::with_capacity(m * total);
    for query in 0..m {
        let q = query_offset + query;
        for key in 0..total {
            let k = key_offset + key;
            // `q - k` cannot underflow once `k <= q` holds, and unlike
            // `k + w > q` it cannot overflow for a huge parsed window.
            let visible = k <= q && window.is_none_or(|w| q - k < w);
            values.push(if visible { 0.0f32 } else { f32::NEG_INFINITY });
        }
    }
    Tensor::<B, 1>::from_floats(values.as_slice(), device).reshape([1, 1, m, total])
}

/// Multiplicative `0/1` causal mask `[1, 1, m, total]` with the same geometry
/// as [`attention_mask`] and no window: what linear attention multiplies by.
pub fn causal_keep_mask<B: Backend>(
    m: usize,
    total: usize,
    query_offset: usize,
    key_offset: usize,
    device: &B::Device,
) -> Tensor<B, 4> {
    let mut values = Vec::with_capacity(m * total);
    for query in 0..m {
        for key in 0..total {
            values.push(if key_offset + key <= query_offset + query {
                1.0f32
            } else {
                0.0
            });
        }
    }
    Tensor::<B, 1>::from_floats(values.as_slice(), device).reshape([1, 1, m, total])
}

/// Select the indices of the `k` largest elements along `dim` without a
/// CPU-synchronizing sort whenever possible:
/// - `k == 0` returns an empty index tensor along `dim`.
/// - `k == 1` uses `argmax(dim)` directly.
/// - Small `k` (`2..=4` and `k <= width`) uses iterative masked `argmax`,
///   reusing one mask buffer and one unit-value buffer across iterations
///   instead of allocating fresh `zeros`/`ones` on every step.
/// - Larger `k` with `k < width` dispatches native `argtopk` only on
///   non-NdArray backends (`burn-ndarray` leaves `float_argtopk`
///   unimplemented, and `Tensor::argtopk` asserts `shape[dim] > k`).
/// - Otherwise falls back to `topk_with_indices`.
pub fn topk_indices_no_sort<B: Backend, const D: usize>(
    scores: Tensor<B, D>,
    k: usize,
    dim: usize,
) -> Tensor<B, D, Int> {
    let dims = scores.dims();
    let width = dims[dim];
    let device = scores.device();
    if k == 0 {
        let mut out_dims = dims;
        out_dims[dim] = 0;
        return Tensor::<B, D, Int>::empty(out_dims, &device);
    }
    if k == 1 {
        return scores.argmax(dim);
    }
    if k <= 4 && k <= width {
        let mut score = scores.detach();
        let mut one_dims = dims;
        one_dims[dim] = 1;
        let ones = Tensor::<B, D>::ones(one_dims, &device);
        let mut mask_buf = Tensor::<B, D>::zeros(dims, &device);
        let mut picked = Vec::with_capacity(k);
        for step in 0..k {
            let idx = score.clone().argmax(dim);
            picked.push(idx.clone());
            if step + 1 < k {
                mask_buf = mask_buf.scatter(dim, idx, ones.clone(), IndexingUpdateOp::Add);
                score = score.mask_fill(mask_buf.clone().greater_elem(0.5), f32::NEG_INFINITY);
            }
        }
        return Tensor::cat(picked, dim);
    }
    let is_ndarray = B::name(&device).contains("ndarray");
    if k < width && !is_ndarray {
        return scores.argtopk(k, dim);
    }
    let (_, idx) = scores.topk_with_indices(k, dim);
    idx
}

/// Keep only the `top_k` largest entries of every row of `scores`
/// `[b, h, m, total]`, replacing the rest by `-inf`. Rows with fewer than
/// `top_k` finite entries keep all of theirs; a `-inf` entry that is chosen
/// stays `-inf`, so it weighs exactly nothing after the softmax.
pub fn keep_top_k<B: Backend>(scores: Tensor<B, 4>, top_k: usize) -> Tensor<B, 4> {
    let [b, h, m, total] = scores.dims();
    if top_k >= total {
        return scores;
    }
    let idx = topk_indices_no_sort(scores.clone(), top_k, 3); // [b, h, m, k]
    let device = scores.device();
    let ones = Tensor::<B, 4>::ones([b, h, m, top_k], &device);
    let keep = Tensor::<B, 4>::zeros([b, h, m, total], &device).scatter(
        3,
        idx,
        ones,
        IndexingUpdateOp::Add,
    );
    let dropped: Tensor<B, 4, Bool> = keep.equal_elem(0.0);
    scores.mask_fill(dropped, f32::NEG_INFINITY)
}

// ------------------------------------------------------- linear attention --

/// The positive feature map `elu(x) + 1`, written as `max(x, 0) + exp(min(x, 0))`
/// so it is exact in both branches and never produces a zero -- a zero row of
/// `phi(k)` would make the normalizer vanish.
pub fn feature_map<B: Backend, const D: usize>(x: Tensor<B, D>) -> Tensor<B, D> {
    x.clone().clamp_min(0.0) + x.clamp_max(0.0).exp()
}

/// Recurrent state of one linear-attention layer: `S = sum phi(k) v^T`
/// `[b, heads, d, d]` and `z = sum phi(k)` `[b, heads, d]`.
#[derive(Debug, Clone)]
pub struct LinearState<B: Backend> {
    pub s: Tensor<B, 4>,
    pub z: Tensor<B, 3>,
}

/// Causal linear attention over `m` new queries, given `phi(q)`, `phi(k)`
/// and `v` for the new positions `[b, heads, m, d]` and an optional state
/// carrying every earlier position. Returns the outputs `[b, heads, m, d]`
/// and the state after absorbing the new keys.
///
/// The intra-chunk part is the masked matrix form; the inter-chunk part reads
/// the state. With no state and `m = n` this is the full training-time
/// computation, which is what makes the two forms comparable.
pub fn linear_attention<B: Backend>(
    phi_q: Tensor<B, 4>,
    phi_k: Tensor<B, 4>,
    v: Tensor<B, 4>,
    state: Option<LinearState<B>>,
    eps: f32,
) -> (Tensor<B, 4>, LinearState<B>) {
    let [b, heads, m, d] = phi_q.dims();
    let device = phi_q.device();

    // Intra-chunk: (phi(Q) phi(K)^T ⊙ M) V, normalized by the masked row sums.
    let mask = causal_keep_mask::<B>(m, m, 0, 0, &device);
    let scores = phi_q.clone().matmul(phi_k.clone().swap_dims(2, 3)) * mask; // [b, h, m, m]
    let mut numerator = scores.clone().matmul(v.clone()); // [b, h, m, d]
    let mut denominator = scores.sum_dim(3); // [b, h, m, 1]

    // Inter-chunk: every earlier position, folded into the state.
    let (s_prev, z_prev) = match state {
        Some(LinearState { s, z }) => (s, z),
        None => (
            Tensor::<B, 4>::zeros([b, heads, d, d], &device),
            Tensor::<B, 3>::zeros([b, heads, d], &device),
        ),
    };
    numerator = numerator + phi_q.clone().matmul(s_prev.clone());
    denominator = denominator + phi_q.matmul(z_prev.clone().unsqueeze_dim::<4>(3));

    let out = numerator / denominator.clamp_min(eps);

    // Absorb the new keys.
    let s = s_prev + phi_k.clone().swap_dims(2, 3).matmul(v); // [b, h, d, d]
    let z = z_prev + phi_k.sum_dim(2).squeeze_dim::<3>(2); // [b, h, d]
    (out, LinearState { s, z })
}

// ------------------------------------------------------------- rotary --

type RopeCacheKey = (TypeId, DeviceId, usize, u64);

struct CachedRopeTables {
    max_pos: usize,
    cos: Box<dyn Any + Send + Sync>,
    sin: Box<dyn Any + Send + Sync>,
}

const ROPE_CACHE_MAX_POS: usize = 16_384;
const ROPE_CACHE_MAX_ENTRIES: usize = 64;
const ROPE_CACHE_MIN_POS: usize = 64;

fn rope_cache() -> &'static Mutex<HashMap<RopeCacheKey, CachedRopeTables>> {
    static CACHE: OnceLock<Mutex<HashMap<RopeCacheKey, CachedRopeTables>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn build_rotary_tables<B: Backend>(
    offset: usize,
    n: usize,
    dim: usize,
    base: f64,
    device: &B::Device,
) -> (Tensor<B, 4>, Tensor<B, 4>) {
    // audit-allow: shape precondition: rotary dims/offset derive from the attention config validated at construction; mismatch is a programming error
    assert!(
        dim.is_multiple_of(2),
        "rotary positions need an even head dimension, got {dim}"
    );
    let half = dim / 2;
    let mut cos = Vec::with_capacity(n * dim);
    let mut sin = Vec::with_capacity(n * dim);
    for p in 0..n {
        let position = (offset + p) as f64;
        let mut row_cos = Vec::with_capacity(dim);
        let mut row_sin = Vec::with_capacity(dim);
        for i in 0..half {
            let inv_freq = base.powf(-(2.0 * i as f64) / dim as f64);
            let angle = position * inv_freq;
            row_cos.push(angle.cos() as f32);
            row_sin.push(angle.sin() as f32);
        }
        // Duplicate so the table matches the rotate-half layout `[x1, x2]`.
        cos.extend_from_slice(&row_cos);
        cos.extend_from_slice(&row_cos);
        sin.extend_from_slice(&row_sin);
        sin.extend_from_slice(&row_sin);
    }
    (
        Tensor::<B, 1>::from_floats(cos.as_slice(), device).reshape([1, 1, n, dim]),
        Tensor::<B, 1>::from_floats(sin.as_slice(), device).reshape([1, 1, n, dim]),
    )
}

/// Rotary tables `(cos, sin)` for `n` positions starting at `offset`, each
/// `[1, 1, n, dim]` with the half-dimension frequencies duplicated so they
/// broadcast against `[b, heads, n, dim]`. `dim` must be even.
///
/// Tables up to `ROPE_CACHE_MAX_POS` are cached per
/// `(backend, device, rotary_dim, base_bits)` with doubling capacity and
/// sliced via `narrow`, sharing one buffer across Q, K, and all layers.
pub fn rotary_tables<B: Backend>(
    offset: usize,
    n: usize,
    dim: usize,
    base: f64,
    device: &B::Device,
) -> (Tensor<B, 4>, Tensor<B, 4>) {
    // audit-allow: shape precondition: rotary dims/offset derive from the attention config validated at construction; mismatch is a programming error
    assert!(
        dim.is_multiple_of(2),
        "rotary positions need an even head dimension, got {dim}"
    );
    let Some(needed) = offset.checked_add(n) else {
        return build_rotary_tables::<B>(offset, n, dim, base, device);
    };
    if n == 0 || dim == 0 || needed > ROPE_CACHE_MAX_POS {
        return build_rotary_tables::<B>(offset, n, dim, base, device);
    }

    let key: RopeCacheKey = (TypeId::of::<B>(), device.id(), dim, base.to_bits());
    let mut prev_max = 0usize;
    {
        let guard = match rope_cache().lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Some(entry) = guard.get(&key) {
            prev_max = entry.max_pos;
            if entry.max_pos >= needed {
                if let (Some(cos), Some(sin)) = (
                    entry.cos.downcast_ref::<B::FloatTensorPrimitive>(),
                    entry.sin.downcast_ref::<B::FloatTensorPrimitive>(),
                ) {
                    return (
                        Tensor::<B, 4>::from_primitive(TensorPrimitive::Float(cos.clone()))
                            .detach()
                            .narrow(2, offset, n),
                        Tensor::<B, 4>::from_primitive(TensorPrimitive::Float(sin.clone()))
                            .detach()
                            .narrow(2, offset, n),
                    );
                }
            }
        }
    }

    let max_pos = needed
        .max(prev_max.saturating_mul(2))
        .clamp(ROPE_CACHE_MIN_POS, ROPE_CACHE_MAX_POS);
    let (cos, sin) = build_rotary_tables::<B>(0, max_pos, dim, base, device);
    if let (TensorPrimitive::Float(cos_p), TensorPrimitive::Float(sin_p)) =
        (cos.clone().into_primitive(), sin.clone().into_primitive())
    {
        let mut guard = match rope_cache().lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if guard.len() >= ROPE_CACHE_MAX_ENTRIES && !guard.contains_key(&key) {
            guard.clear();
        }
        let keep_existing = guard
            .get(&key)
            .is_some_and(|existing| existing.max_pos > max_pos);
        if !keep_existing {
            guard.insert(
                key,
                CachedRopeTables {
                    max_pos,
                    cos: Box::new(cos_p),
                    sin: Box::new(sin_p),
                },
            );
        }
    }
    (cos.narrow(2, offset, n), sin.narrow(2, offset, n))
}

/// Apply a rotary embedding to `x` `[b, heads, n, dim]` at absolute positions
/// `offset..offset + n`: `x * cos + rotate_half(x) * sin`.
pub fn apply_rotary<B: Backend>(x: Tensor<B, 4>, offset: usize, base: f64) -> Tensor<B, 4> {
    let [_, _, n, dim] = x.dims();
    let device = x.device();
    let (cos, sin) = rotary_tables::<B>(offset, n, dim, base, &device);
    let half = dim / 2;
    let x1 = x.clone().narrow(3, 0, half);
    let x2 = x.clone().narrow(3, half, half);
    let rotated = Tensor::cat(vec![x2.neg(), x1], 3);
    x * cos + rotated * sin
}

/// How many head-dim columns the rotary embedding covers for `fraction` in
/// `(0, 1]`: rounded down to an even number, at least 2. Qwen3-Next style
/// partial rotary (e.g. the first 25% of dims) extrapolates to longer
/// sequences; `1.0` is the full rotation this crate always applied.
pub fn rotary_dim_for(fraction: f64, head_dim: usize) -> usize {
    if fraction >= 1.0 {
        return head_dim - head_dim % 2;
    }
    let want = ((head_dim as f64 * fraction.clamp(0.0, 1.0)) as usize).max(2);
    (want - want % 2).min(head_dim - head_dim % 2)
}

/// Apply the rotary embedding to the first `rotary_dim` columns of `x` and
/// pass the rest through untouched. With `rotary_dim == dim` this is
/// [`apply_rotary`] bit for bit (it delegates); with less, the rotated prefix
/// keeps the distance-dependence the certificates check while the suffix
/// carries unrotated content, which is what lets a model trained at one
/// length decode far past it.
pub fn apply_rotary_partial<B: Backend>(
    x: Tensor<B, 4>,
    offset: usize,
    base: f64,
    rotary_dim: usize,
) -> Tensor<B, 4> {
    let [_, _, n, dim] = x.dims();
    // audit-allow: shape precondition: rotary dims/offset derive from the attention config validated at construction; mismatch is a programming error
    assert!(
        rotary_dim <= dim && rotary_dim.is_multiple_of(2),
        "rotary cover {rotary_dim} must be an even number of columns of {dim}"
    );
    if rotary_dim == dim {
        return apply_rotary(x, offset, base);
    }
    let device = x.device();
    // Frequencies over the rotated width, not the full head: the angles are
    // what a `rotary_dim`-wide head would use, exactly as partial-RoPE models
    // (Qwen3-Next: RoPE on the first 25% of dims) define them.
    let (cos, sin) = rotary_tables::<B>(offset, n, rotary_dim, base, &device);
    let rot = x.clone().narrow(3, 0, rotary_dim);
    let half = rotary_dim / 2;
    let x1 = rot.clone().narrow(3, 0, half);
    let x2 = rot.clone().narrow(3, half, half);
    let rotated = Tensor::cat(vec![x2.neg(), x1], 3);
    let done = rot * cos + rotated * sin;
    let rest = x.narrow(3, rotary_dim, dim - rotary_dim);
    Tensor::cat(vec![done, rest], 3)
}

/// The rotary base every layer uses.
pub const ROTARY_BASE: f64 = 10_000.0;

// ------------------------------------------------------- per-layer state --

/// Everything one attention layer keeps between decode steps, whichever mode
/// it runs in.
///
/// A dense or retrieval layer keeps every key and value; a sliding layer
/// keeps the last `window - 1`; a linear layer keeps its `(S, z)` state; a
/// learned mixture keeps both. `first_key_position` records the absolute
/// position of the oldest key still held, which is what lets a sliding
/// window forget the past without losing track of where it is.
#[derive(Debug, Clone)]
pub struct LayerState<B: Backend> {
    pub keys: Option<Tensor<B, 4>>,
    pub values: Option<Tensor<B, 4>>,
    pub first_key_position: usize,
    pub linear: Option<LinearState<B>>,
    /// Positions this layer has absorbed.
    pub positions: usize,
    /// First logical position inside the backing `keys`/`values` buffers.
    key_head: usize,
    /// Logical number of keys currently held (`<= key_cap`).
    key_len: usize,
    /// Allocated capacity along dim 2 of the backing `keys`/`values` buffers.
    key_cap: usize,
}

impl<B: Backend> Default for LayerState<B> {
    fn default() -> Self {
        Self {
            keys: None,
            values: None,
            first_key_position: 0,
            linear: None,
            positions: 0,
            key_head: 0,
            key_len: 0,
            key_cap: 0,
        }
    }
}

impl<B: Backend> LayerState<B> {
    pub fn new() -> Self {
        Self::default()
    }

    /// Keys currently held.
    pub fn len(&self) -> usize {
        self.key_len
    }

    pub fn is_empty(&self) -> bool {
        self.linear.is_none() && self.key_len == 0
    }

    /// Forget everything.
    pub fn clear(&mut self) {
        *self = Self::default();
    }

    /// Append new keys and values into a preallocated doubling buffer via
    /// `slice_assign`, keep only the last `keep` positions when a window is
    /// given, and hand back the logical view now held.
    ///
    /// The return value is why there is no separate "read the cache" call that
    /// can fail: a caller that has just pushed cannot be reading an empty cache,
    /// so the pair it needs is the pair this stored.
    pub fn push_kv(
        &mut self,
        k_new: Tensor<B, 4>,
        v_new: Tensor<B, 4>,
        keep: Option<usize>,
    ) -> (Tensor<B, 4>, Tensor<B, 4>) {
        let [b, h, n, d] = k_new.dims();
        let device = k_new.device();
        let old_len = self.key_len;
        let old_head = self.key_head;
        let old_cap = self.key_cap;
        let prev_k = self.keys.take();
        let prev_v = self.values.take();
        let dims_match = match (&prev_k, &prev_v) {
            (Some(pk), Some(pv)) => {
                let kd = pk.dims();
                let vd = pv.dims();
                kd[0] == b
                    && kd[1] == h
                    && kd[3] == d
                    && vd[0] == b
                    && vd[1] == h
                    && vd[3] == d
                    && pk.device() == device
                    && pv.device() == device
            }
            _ => false,
        };
        let eff_old_len = if dims_match { old_len } else { 0 };
        let eff_old_head = if dims_match { old_head } else { 0 };
        let total = eff_old_len + n;

        if matches!(keep, Some(0)) || total == 0 {
            self.first_key_position += total;
            self.key_head = 0;
            self.key_len = 0;
            self.key_cap = 0;
            return (
                Tensor::<B, 4>::empty([b, h, 0, d], &device),
                Tensor::<B, 4>::empty([b, h, 0, d], &device),
            );
        }

        let (k_buf, v_buf, new_head, new_len, new_cap) = match keep {
            Some(k_keep) if k_keep < total => {
                let drop = total - k_keep;
                self.first_key_position += drop;
                let (buf_k, buf_v, cap) = if drop >= eff_old_len {
                    let tail_k = if n > k_keep {
                        k_new.narrow(2, n - k_keep, k_keep)
                    } else {
                        k_new
                    };
                    let tail_v = if n > k_keep {
                        v_new.narrow(2, n - k_keep, k_keep)
                    } else {
                        v_new
                    };
                    match (prev_k, prev_v) {
                        (Some(pk), Some(pv)) if dims_match && old_cap >= k_keep => (
                            pk.slice_assign([0..b, 0..h, 0..k_keep, 0..d], tail_k),
                            pv.slice_assign([0..b, 0..h, 0..k_keep, 0..d], tail_v),
                            old_cap,
                        ),
                        _ => (tail_k, tail_v, k_keep),
                    }
                } else {
                    let surv = eff_old_len - drop;
                    let mut out_k = Tensor::<B, 4>::zeros([b, h, k_keep, d], &device);
                    let mut out_v = Tensor::<B, 4>::zeros([b, h, k_keep, d], &device);
                    if let (Some(pk), Some(pv)) = (prev_k, prev_v) {
                        let sk = pk.narrow(2, eff_old_head + drop, surv);
                        let sv = pv.narrow(2, eff_old_head + drop, surv);
                        out_k = out_k.slice_assign([0..b, 0..h, 0..surv, 0..d], sk);
                        out_v = out_v.slice_assign([0..b, 0..h, 0..surv, 0..d], sv);
                    }
                    if n > 0 {
                        out_k = out_k.slice_assign([0..b, 0..h, surv..k_keep, 0..d], k_new);
                        out_v = out_v.slice_assign([0..b, 0..h, surv..k_keep, 0..d], v_new);
                    }
                    (out_k, out_v, k_keep)
                };
                (buf_k, buf_v, 0, k_keep, cap)
            }
            _ => {
                let write_at = eff_old_head + eff_old_len;
                if let (Some(pk), Some(pv)) = (prev_k, prev_v) {
                    if dims_match && write_at + n <= old_cap {
                        let (out_k, out_v) = if n > 0 {
                            (
                                pk.slice_assign([0..b, 0..h, write_at..write_at + n, 0..d], k_new),
                                pv.slice_assign([0..b, 0..h, write_at..write_at + n, 0..d], v_new),
                            )
                        } else {
                            (pk, pv)
                        };
                        (out_k, out_v, eff_old_head, total, old_cap)
                    } else {
                        let new_cap = if dims_match && eff_old_head > 0 && total <= old_cap {
                            old_cap
                        } else {
                            let base_cap = if dims_match { old_cap } else { 0 };
                            let grown = total.max(base_cap.saturating_mul(2)).max(1);
                            match keep {
                                Some(k_keep) => grown.min(k_keep.max(total)),
                                None => grown,
                            }
                        };
                        let mut out_k = Tensor::<B, 4>::zeros([b, h, new_cap, d], &device);
                        let mut out_v = Tensor::<B, 4>::zeros([b, h, new_cap, d], &device);
                        if eff_old_len > 0 {
                            let sk = pk.narrow(2, eff_old_head, eff_old_len);
                            let sv = pv.narrow(2, eff_old_head, eff_old_len);
                            out_k = out_k.slice_assign([0..b, 0..h, 0..eff_old_len, 0..d], sk);
                            out_v = out_v.slice_assign([0..b, 0..h, 0..eff_old_len, 0..d], sv);
                        }
                        if n > 0 {
                            out_k =
                                out_k.slice_assign([0..b, 0..h, eff_old_len..total, 0..d], k_new);
                            out_v =
                                out_v.slice_assign([0..b, 0..h, eff_old_len..total, 0..d], v_new);
                        }
                        (out_k, out_v, 0, total, new_cap)
                    }
                } else {
                    (k_new, v_new, 0, n, n)
                }
            }
        };

        let k_view = if new_head == 0 && new_len == new_cap {
            k_buf.clone()
        } else {
            k_buf.clone().narrow(2, new_head, new_len)
        };
        let v_view = if new_head == 0 && new_len == new_cap {
            v_buf.clone()
        } else {
            v_buf.clone().narrow(2, new_head, new_len)
        };
        self.key_head = new_head;
        self.key_len = new_len;
        self.key_cap = new_cap;
        self.keys = Some(k_buf);
        self.values = Some(v_buf);
        (k_view, v_view)
    }

    /// The held keys and values, if any.
    ///
    /// `None` on a state that has never been pushed to, which is what
    /// [`Self::is_empty`] reports.
    pub fn kv(&self) -> Option<(Tensor<B, 4>, Tensor<B, 4>)> {
        if self.key_len == 0 {
            return None;
        }
        match (self.keys.clone(), self.values.clone()) {
            (Some(k), Some(v)) if self.key_head == 0 && self.key_len == self.key_cap => {
                Some((k, v))
            }
            (Some(k), Some(v)) => Some((
                k.narrow(2, self.key_head, self.key_len),
                v.narrow(2, self.key_head, self.key_len),
            )),
            _ => None,
        }
    }

    /// Keep only the newest `keep` positions, forgetting the rest and
    /// advancing `first_key_position` past them.
    pub fn trim(&mut self, keep: usize) {
        let total = self.len();
        if keep >= total {
            return;
        }
        let drop = total - keep;
        // Keeping nothing (a sliding window of 1) drops the backing tensors:
        // `narrow` refuses a zero-length window, so `narrow(2, total, 0)` used
        // to abort the first decode step of every window-1 layer.
        if keep == 0 {
            self.keys = None;
            self.values = None;
            self.key_head = 0;
            self.key_len = 0;
            self.key_cap = 0;
        } else {
            self.key_head += drop;
            self.key_len = keep;
        }
        self.first_key_position += drop;
    }

    /// Floats of tensor data held, for a memory footprint.
    pub fn resident_floats(&self) -> usize {
        let kv = self.keys.as_ref().map_or(0, |k| k.shape().num_elements())
            + self.values.as_ref().map_or(0, |v| v.shape().num_elements());
        let lin = self.linear.as_ref().map_or(0, |l| {
            l.s.shape().num_elements() + l.z.shape().num_elements()
        });
        kv + lin
    }
}

/// Which index tensors are read: a helper so the value-read cost of retrieval
/// attention can be counted.
pub fn keys_read_per_query(mode: AttentionMode, positions: usize) -> usize {
    match mode {
        AttentionMode::Dense | AttentionMode::Learned => positions,
        AttentionMode::Sliding { window } => window.min(positions),
        AttentionMode::Retrieval { top_k } => top_k.min(positions),
        AttentionMode::Linear => 0,
    }
}

/// Convert a rank-4 Bool mask to the additive form.
pub fn additive_from_keep<B: Backend>(keep: Tensor<B, 4, Bool>) -> Tensor<B, 4> {
    let device = keep.device();
    let dims = keep.dims();
    Tensor::<B, 4>::zeros(dims, &device).mask_fill(keep.bool_not(), f32::NEG_INFINITY)
}

/// Int helper: absolute positions `offset..offset + n` as a rank-1 tensor.
pub fn positions_tensor<B: Backend>(
    offset: usize,
    n: usize,
    device: &B::Device,
) -> Tensor<B, 1, Int> {
    Tensor::<B, 1, Int>::arange(offset as i64..(offset + n) as i64, device)
}

/// Wave 1 certificates for `hybrid` (ready to be wired into
/// `src/verify.rs::run_all`).
pub fn wave1_certificate_checks() -> anyhow::Result<Vec<crate::verify::Certificate>> {
    use crate::verify::Certificate;
    use burn_ndarray::NdArray;

    type CertB = NdArray<f32>;

    let device: <CertB as burn::tensor::backend::BackendTypes>::Device = Default::default();
    let worst = |a: f64, b: f64| -> f64 {
        if a.is_nan() || b.is_nan() {
            f64::NAN
        } else {
            a.max(b)
        }
    };
    let max_diff = |a: &[f32], b: &[f32]| -> f64 {
        if a.len() != b.len() {
            return f64::INFINITY;
        }
        a.iter()
            .zip(b)
            .map(|(&x, &y)| {
                if x.is_infinite()
                    && y.is_infinite()
                    && x.is_sign_negative() == y.is_sign_negative()
                {
                    0.0
                } else {
                    f64::from((x - y).abs())
                }
            })
            .fold(0.0, worst)
    };
    let flat4 = |t: Tensor<CertB, 4>| -> Vec<f32> {
        t.into_data().convert::<f32>().iter::<f32>().collect()
    };

    let mut rng = 0x9E37_79B9u32;
    let mut next_tensor = |dims: [usize; 4]| -> Tensor<CertB, 4> {
        let len: usize = dims.iter().product();
        let data: Vec<f32> = (0..len)
            .map(|_| {
                rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((rng >> 8) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
            })
            .collect();
        Tensor::<CertB, 1>::from_floats(data.as_slice(), &device).reshape(dims)
    };

    // 1. Preallocated slice_assign KV buffer matches reference Tensor::cat KV
    //    across dense doubling, sliding trim compaction, explicit keep windows,
    //    empty trims, and the m == 1 all-visible mask fast path.
    let mut kv_gap = 0.0f64;
    let mut dense_state = LayerState::<CertB>::new();
    let mut ref_k: Option<Tensor<CertB, 4>> = None;
    let mut ref_v: Option<Tensor<CertB, 4>> = None;
    for step_n in [3usize, 1, 1, 1, 1, 1, 1, 2, 1, 1, 1, 1, 4, 1, 1, 1] {
        let kn = next_tensor([2, 3, step_n, 4]);
        let vn = next_tensor([2, 3, step_n, 4]);
        let (gk, gv) = dense_state.push_kv(kn.clone(), vn.clone(), None);
        let rk = match ref_k.take() {
            Some(prev) => Tensor::cat(vec![prev, kn], 2),
            None => kn,
        };
        let rv = match ref_v.take() {
            Some(prev) => Tensor::cat(vec![prev, vn], 2),
            None => vn,
        };
        kv_gap = worst(kv_gap, max_diff(&flat4(gk), &flat4(rk.clone())));
        kv_gap = worst(kv_gap, max_diff(&flat4(gv), &flat4(rv.clone())));
        if let Some((sk, sv)) = dense_state.kv() {
            kv_gap = worst(kv_gap, max_diff(&flat4(sk), &flat4(rk.clone())));
            kv_gap = worst(kv_gap, max_diff(&flat4(sv), &flat4(rv.clone())));
        } else {
            kv_gap = f64::INFINITY;
        }
        if dense_state.len() != rk.dims()[2] || dense_state.first_key_position != 0 {
            kv_gap = f64::INFINITY;
        }
        ref_k = Some(rk);
        ref_v = Some(rv);
    }
    // Sliding push + trim(3) across compaction boundaries.
    let mut slide_state = LayerState::<CertB>::new();
    let mut ref_sk: Option<Tensor<CertB, 4>> = None;
    let mut ref_sv: Option<Tensor<CertB, 4>> = None;
    let mut ref_first = 0usize;
    for step_n in [2usize, 1, 1, 1, 1, 1, 1, 1, 1, 1, 3, 1, 1, 1, 1] {
        let kn = next_tensor([1, 2, step_n, 4]);
        let vn = next_tensor([1, 2, step_n, 4]);
        let (gk, gv) = slide_state.push_kv(kn.clone(), vn.clone(), None);
        let rk = match ref_sk.take() {
            Some(prev) => Tensor::cat(vec![prev, kn], 2),
            None => kn,
        };
        let rv = match ref_sv.take() {
            Some(prev) => Tensor::cat(vec![prev, vn], 2),
            None => vn,
        };
        kv_gap = worst(kv_gap, max_diff(&flat4(gk), &flat4(rk.clone())));
        kv_gap = worst(kv_gap, max_diff(&flat4(gv), &flat4(rv.clone())));
        slide_state.trim(3);
        let total = rk.dims()[2];
        let (rk, rv) = if 3 < total {
            let drop = total - 3;
            ref_first += drop;
            (rk.narrow(2, drop, 3), rv.narrow(2, drop, 3))
        } else {
            (rk, rv)
        };
        if let Some((sk, sv)) = slide_state.kv() {
            kv_gap = worst(kv_gap, max_diff(&flat4(sk), &flat4(rk.clone())));
            kv_gap = worst(kv_gap, max_diff(&flat4(sv), &flat4(rv.clone())));
        } else {
            kv_gap = f64::INFINITY;
        }
        if slide_state.len() != rk.dims()[2] || slide_state.first_key_position != ref_first {
            kv_gap = f64::INFINITY;
        }
        ref_sk = Some(rk);
        ref_sv = Some(rv);
    }
    // Explicit keep = Some(3), including n = 5 > keep and keep = Some(0).
    let mut keep_state = LayerState::<CertB>::new();
    let mut ref_kk: Option<Tensor<CertB, 4>> = None;
    let mut ref_kv: Option<Tensor<CertB, 4>> = None;
    let mut ref_kfirst = 0usize;
    for (step_n, keep) in [
        (1usize, Some(3usize)),
        (1, Some(3)),
        (1, Some(3)),
        (2, Some(3)),
        (5, Some(3)),
        (1, Some(3)),
        (1, Some(0)),
        (2, Some(3)),
    ] {
        let kn = next_tensor([1, 2, step_n, 4]);
        let vn = next_tensor([1, 2, step_n, 4]);
        let (gk, gv) = keep_state.push_kv(kn.clone(), vn.clone(), keep);
        let rk = match ref_kk.take() {
            Some(prev) => Tensor::cat(vec![prev, kn], 2),
            None => kn,
        };
        let rv = match ref_kv.take() {
            Some(prev) => Tensor::cat(vec![prev, vn], 2),
            None => vn,
        };
        let total = rk.dims()[2];
        let (rk, rv) = match keep {
            Some(0) => {
                ref_kfirst += total;
                (
                    Tensor::<CertB, 4>::empty([1, 2, 0, 4], &device),
                    Tensor::<CertB, 4>::empty([1, 2, 0, 4], &device),
                )
            }
            Some(k) if k < total => {
                let drop = total - k;
                ref_kfirst += drop;
                (rk.narrow(2, drop, k), rv.narrow(2, drop, k))
            }
            _ => (rk, rv),
        };
        kv_gap = worst(kv_gap, max_diff(&flat4(gk), &flat4(rk.clone())));
        kv_gap = worst(kv_gap, max_diff(&flat4(gv), &flat4(rv.clone())));
        if keep_state.len() != rk.dims()[2] || keep_state.first_key_position != ref_kfirst {
            kv_gap = f64::INFINITY;
        }
        ref_kk = if rk.dims()[2] == 0 { None } else { Some(rk) };
        ref_kv = if rv.dims()[2] == 0 { None } else { Some(rv) };
    }
    // Check m == 1 mask fast path against explicit host-loop values.
    let mask_all_vis = flat4(attention_mask::<CertB>(1, 6, 5, 0, None, &device));
    let mask_shifted_vis = flat4(attention_mask::<CertB>(1, 3, 5, 3, None, &device));
    let mask_shifted_fut = flat4(attention_mask::<CertB>(1, 5, 2, 0, None, &device));
    let want_fut = [0.0f32, 0.0, 0.0, f32::NEG_INFINITY, f32::NEG_INFINITY];
    kv_gap = worst(kv_gap, max_diff(&mask_all_vis, &[0.0f32; 6]));
    kv_gap = worst(kv_gap, max_diff(&mask_shifted_vis, &[0.0f32; 3]));
    kv_gap = worst(kv_gap, max_diff(&mask_shifted_fut, &want_fut));

    // 2. Cached (cos, sin) RoPE tables match freshly built tables bit-for-bit
    //    across cache growth, multiple dims/bases, partial RoPE, and past-cap fallback.
    let mut rope_gap = 0.0f64;
    for &(offset, n, dim, base) in &[
        (0usize, 1usize, 4usize, ROTARY_BASE),
        (0, 8, 8, ROTARY_BASE),
        (7, 5, 8, ROTARY_BASE),
        (63, 4, 8, ROTARY_BASE),
        (129, 3, 8, ROTARY_BASE),
        (200, 6, 12, 10_000_000.0),
        (ROPE_CACHE_MAX_POS + 3, 2, 4, ROTARY_BASE),
    ] {
        // First call populates/grows the cache; second call exercises the hit path.
        drop(rotary_tables::<CertB>(offset, n, dim, base, &device));
        let (got_cos, got_sin) = rotary_tables::<CertB>(offset, n, dim, base, &device);
        let (fresh_cos, fresh_sin) = build_rotary_tables::<CertB>(offset, n, dim, base, &device);
        rope_gap = worst(
            rope_gap,
            max_diff(&flat4(got_cos), &flat4(fresh_cos.clone())),
        );
        rope_gap = worst(
            rope_gap,
            max_diff(&flat4(got_sin), &flat4(fresh_sin.clone())),
        );

        let x = next_tensor([2, 2, n, dim + 4]);
        let got_rot = apply_rotary_partial(x.clone(), offset, base, dim);
        let rot = x.clone().narrow(3, 0, dim);
        let half = dim / 2;
        let x1 = rot.clone().narrow(3, 0, half);
        let x2 = rot.clone().narrow(3, half, half);
        let rotated = Tensor::cat(vec![x2.neg(), x1], 3);
        let done = rot * fresh_cos + rotated * fresh_sin;
        let want_rot = Tensor::cat(vec![done, x.narrow(3, dim, 4)], 3);
        rope_gap = worst(rope_gap, max_diff(&flat4(got_rot), &flat4(want_rot)));
    }

    // 3. keep_top_k (via topk_indices_no_sort) matches sort-based topk_with_indices
    //    across small-k masked argmax, large-k fallback, ties, -inf, and k >= width.
    let ref_keep_top_k = |scores: Tensor<CertB, 4>, k: usize| -> Tensor<CertB, 4> {
        let [b, h, m, total] = scores.dims();
        if k >= total {
            return scores;
        }
        let (_, idx) = scores.clone().topk_with_indices(k, 3);
        let ones = Tensor::<CertB, 4>::ones([b, h, m, k], &device);
        let keep = Tensor::<CertB, 4>::zeros([b, h, m, total], &device).scatter(
            3,
            idx,
            ones,
            IndexingUpdateOp::Add,
        );
        let dropped: Tensor<CertB, 4, Bool> = keep.equal_elem(0.0);
        scores.mask_fill(dropped, f32::NEG_INFINITY)
    };
    let mut topk_gap = 0.0f64;
    let special_rows = [
        0.1f32,
        5.0,
        -2.0,
        3.0,
        f32::NEG_INFINITY,
        0.5,
        -1.0,
        4.0,
        2.0,
        5.0,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        -3.0,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        2.0,
        2.0,
        1.0,
        2.0,
        f32::NEG_INFINITY,
        0.0,
        2.0,
        -5.0,
        2.0,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
        f32::NEG_INFINITY,
    ];
    let special =
        Tensor::<CertB, 1>::from_floats(special_rows.as_slice(), &device).reshape([1, 1, 4, 9]);
    let random_scores = next_tensor([2, 2, 3, 9]);
    for k in [1usize, 2, 3, 4, 5, 6, 9, 12] {
        topk_gap = worst(
            topk_gap,
            max_diff(
                &flat4(keep_top_k(special.clone(), k)),
                &flat4(ref_keep_top_k(special.clone(), k)),
            ),
        );
        topk_gap = worst(
            topk_gap,
            max_diff(
                &flat4(keep_top_k(random_scores.clone(), k)),
                &flat4(ref_keep_top_k(random_scores.clone(), k)),
            ),
        );
    }

    Ok(vec![
        Certificate {
            group: "hybrid",
            name: "kv_ring_matches_cat_kv",
            theorem: "Preallocated slice_assign LayerState KV buffer (doubling capacity, logical head/len/trim compaction, keep windows, and m == 1 all-visible mask fast path) matches reference Tensor::cat KV bit-for-bit.",
            residual: kv_gap,
            tolerance: 0.0,
        },
        Certificate {
            group: "hybrid",
            name: "cached_rope_matches_fresh",
            theorem: "Cached (cos, sin) RoPE tables keyed by (backend, device, rotary_dim, base_bits) with doubling capacity and fallback past ROPE_CACHE_MAX_POS match freshly computed tables bit-for-bit.",
            residual: rope_gap,
            tolerance: 0.0,
        },
        Certificate {
            group: "hybrid",
            name: "keep_top_k_matches_sort_with_neginf",
            theorem: "keep_top_k using topk_indices_no_sort (reused-mask iterative argmax for small k, guarded fallback for large k and k >= width) matches sort-based topk_with_indices bit-for-bit including ties and -inf rows.",
            residual: topk_gap,
            tolerance: 0.0,
        },
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Context as _;
    use burn::tensor::{activation::softmax, Distribution};
    use burn_ndarray::NdArray;

    type B = NdArray<f32>;

    fn to_vec<const D: usize>(t: Tensor<B, D>) -> Vec<f32> {
        t.into_data().convert::<f32>().iter::<f32>().collect()
    }

    #[test]
    fn test_schedule_parsing_covers_every_form() -> anyhow::Result<()> {
        let d = AttentionSchedule::parse("", 4, 8, 4)?;
        assert!(d.is_all_dense());
        assert_eq!(AttentionSchedule::parse("dense", 3, 8, 4)?.pattern(), "DDD");
        assert_eq!(
            AttentionSchedule::parse("3:1", 8, 8, 4)?.pattern(),
            "LLLDLLLD"
        );
        assert_eq!(AttentionSchedule::parse("1:1", 4, 8, 4)?.pattern(), "LDLD");
        let s = AttentionSchedule::parse("2:1@sliding16", 6, 8, 4)?;
        assert_eq!(s.pattern(), "SSDSSD");
        assert_eq!(s.mode(0), AttentionMode::Sliding { window: 16 });
        let list = AttentionSchedule::parse("linear,retrieval3,dense,learned", 4, 8, 4)?;
        assert_eq!(list.modes[1], AttentionMode::Retrieval { top_k: 3 });
        assert_eq!(list.pattern(), "LRDM");
        assert_eq!(list.summary(), "1L 1R 1D 1M");
        assert_eq!(AttentionSchedule::parse("LLD", 5, 8, 4)?.pattern(), "LLDLL");
        assert!(
            AttentionSchedule::parse("linear,dense", 3, 8, 4).is_err(),
            "wrong length"
        );
        assert!(AttentionSchedule::parse("2:2", 4, 8, 4).is_err());
        assert!(AttentionSchedule::parse("sliding0", 4, 8, 4).is_err());
        assert!(AttentionMode::parse("hyper", 8, 4).is_err());
        let json = serde_json::to_string(&s)?;
        let back: AttentionSchedule = serde_json::from_str(&json)?;
        assert_eq!(back, s);
        Ok(())
    }

    #[test]
    fn test_position_kind_parses_and_reports_bounds() -> anyhow::Result<()> {
        assert_eq!(PositionKind::parse("rope")?, PositionKind::Rotary);
        assert_eq!(PositionKind::parse("learned")?, PositionKind::Learned);
        assert_eq!(PositionKind::parse("nope")?, PositionKind::None);
        assert!(PositionKind::parse("alibi").is_err());
        assert!(PositionKind::Learned.is_bounded() && !PositionKind::Rotary.is_bounded());
        Ok(())
    }

    #[test]
    fn test_attention_mask_geometry() {
        let device = Default::default();
        // 2 new queries at positions 3, 4 over 5 keys starting at 0, window 2.
        let m = to_vec(attention_mask::<B>(2, 5, 3, 0, Some(2), &device));
        let visible: Vec<bool> = m.iter().map(|v| *v == 0.0).collect();
        // query 3 sees keys 2, 3; query 4 sees keys 3, 4.
        assert_eq!(
            visible,
            vec![false, false, true, true, false, false, false, false, true, true]
        );
        // No window: plain causal with an offset.
        let c = to_vec(attention_mask::<B>(2, 5, 3, 0, None, &device));
        let visible: Vec<bool> = c.iter().map(|v| *v == 0.0).collect();
        assert_eq!(
            visible,
            vec![true, true, true, true, false, true, true, true, true, true]
        );
        // Keys that start later than 0 (a truncated sliding cache).
        let t = to_vec(attention_mask::<B>(1, 2, 5, 4, Some(2), &device));
        assert_eq!(
            t.iter().map(|v| *v == 0.0).collect::<Vec<_>>(),
            vec![true, true]
        );
        let keep = to_vec(causal_keep_mask::<B>(2, 2, 0, 0, &device));
        assert_eq!(keep, vec![1.0, 0.0, 1.0, 1.0]);
        // A window wider than any position is plain causal, not an overflow.
        let wide = to_vec(attention_mask::<B>(2, 5, 3, 0, Some(usize::MAX), &device));
        assert_eq!(wide, c.clone());
        // Window 1 sees exactly the query's own position.
        let own = to_vec(attention_mask::<B>(1, 5, 4, 0, Some(1), &device));
        assert_eq!(
            own.iter().map(|v| *v == 0.0).collect::<Vec<_>>(),
            vec![false, false, false, false, true]
        );
    }

    #[test]
    fn test_keep_top_k_keeps_exactly_the_largest() {
        let device = Default::default();
        let row = [0.1f32, 5.0, -2.0, 3.0, f32::NEG_INFINITY];
        let scores = Tensor::<B, 1>::from_floats(row.as_slice(), &device).reshape([1, 1, 1, 5]);
        let kept = to_vec(keep_top_k(scores.clone(), 2));
        assert_eq!(kept[1], 5.0);
        assert_eq!(kept[3], 3.0);
        assert!(kept[0].is_infinite() && kept[2].is_infinite() && kept[4].is_infinite());
        // k >= width is the identity.
        assert_eq!(to_vec(keep_top_k(scores.clone(), 5)), row.to_vec());
        // A softmax over the kept entries is a distribution over exactly them.
        let p = to_vec(softmax(keep_top_k(scores, 2), 3));
        assert!((p[1] + p[3] - 1.0).abs() < 1e-6 && p[0] == 0.0 && p[2] == 0.0);
    }

    #[test]
    fn test_feature_map_is_positive_and_matches_elu_plus_one() {
        let device = Default::default();
        let x = Tensor::<B, 1>::from_floats([-3.0f32, -0.5, 0.0, 0.5, 4.0].as_slice(), &device);
        let phi = to_vec(feature_map(x));
        let expected: Vec<f32> = [-3.0f32, -0.5, 0.0, 0.5, 4.0]
            .iter()
            .map(|v| if *v > 0.0 { v + 1.0 } else { v.exp() })
            .collect();
        for (a, b) in phi.iter().zip(&expected) {
            assert!((a - b).abs() < 1e-6, "{a} vs {b}");
            assert!(*a > 0.0);
        }
    }

    #[test]
    fn test_linear_attention_state_form_matches_the_masked_form() {
        // The property the decode-time state rests on: feeding the sequence in
        // chunks through the recurrence gives the same outputs as one masked
        // matrix product over the whole sequence.
        let device = Default::default();
        let (b, h, n, d) = (2usize, 2usize, 7usize, 4usize);
        let q = feature_map(Tensor::<B, 4>::random(
            [b, h, n, d],
            Distribution::Uniform(-1.0, 1.0),
            &device,
        ));
        let k = feature_map(Tensor::<B, 4>::random(
            [b, h, n, d],
            Distribution::Uniform(-1.0, 1.0),
            &device,
        ));
        let v = Tensor::<B, 4>::random([b, h, n, d], Distribution::Uniform(-1.0, 1.0), &device);
        let (full, _) = linear_attention(q.clone(), k.clone(), v.clone(), None, 1e-6);
        let full = to_vec(full);

        for chunks in [vec![n], vec![1; n], vec![3, 1, 3], vec![2, 5]] {
            let mut state: Option<LinearState<B>> = None;
            let mut outputs = Vec::new();
            let mut at = 0;
            for size in chunks {
                let (out, next) = linear_attention(
                    q.clone().narrow(2, at, size),
                    k.clone().narrow(2, at, size),
                    v.clone().narrow(2, at, size),
                    state.take(),
                    1e-6,
                );
                outputs.push(out);
                state = Some(next);
                at += size;
            }
            // Reassemble along the sequence axis before flattening: the
            // chunks are `[b, h, size, d]`, and flattening them one by one
            // would interleave batch and position.
            let produced = to_vec(Tensor::cat(outputs, 2));
            assert_eq!(produced.len(), full.len());
            for (i, (a, c)) in produced.iter().zip(&full).enumerate() {
                assert!(
                    (a - c).abs() <= 1e-5 * c.abs().max(1.0),
                    "element {i}: {a} vs {c}"
                );
            }
        }
    }

    #[test]
    fn test_linear_attention_cannot_see_the_future() {
        let device = Default::default();
        let (n, d) = (6usize, 4usize);
        let q = feature_map(Tensor::<B, 4>::random(
            [1, 1, n, d],
            Distribution::Uniform(-1.0, 1.0),
            &device,
        ));
        let k = feature_map(Tensor::<B, 4>::random(
            [1, 1, n, d],
            Distribution::Uniform(-1.0, 1.0),
            &device,
        ));
        let v = Tensor::<B, 4>::random([1, 1, n, d], Distribution::Uniform(-1.0, 1.0), &device);
        let (reference, _) = linear_attention(q.clone(), k.clone(), v.clone(), None, 1e-6);
        let tail = v.clone().narrow(2, n - 1, 1) + 10.0;
        let perturbed_v = Tensor::cat(vec![v.narrow(2, 0, n - 1), tail], 2);
        let (changed, _) = linear_attention(q, k, perturbed_v, None, 1e-6);
        let prefix = (reference.clone().narrow(2, 0, n - 1) - changed.clone().narrow(2, 0, n - 1))
            .abs()
            .max()
            .into_scalar();
        assert_eq!(prefix, 0.0, "a later value leaked backwards");
        let last = (reference.narrow(2, n - 1, 1) - changed.narrow(2, n - 1, 1))
            .abs()
            .max()
            .into_scalar();
        assert!(last > 1e-4);
    }

    #[test]
    fn test_rotary_scores_depend_only_on_distance_and_preserve_norms() {
        let device = Default::default();
        let dim = 8;
        let q = Tensor::<B, 4>::random([1, 1, 1, dim], Distribution::Uniform(-1.0, 1.0), &device);
        let k = Tensor::<B, 4>::random([1, 1, 1, dim], Distribution::Uniform(-1.0, 1.0), &device);
        let score = |qo: usize, ko: usize| -> f32 {
            let rq = apply_rotary(q.clone(), qo, ROTARY_BASE);
            let rk = apply_rotary(k.clone(), ko, ROTARY_BASE);
            (rq * rk).sum().into_scalar()
        };
        let base = score(7, 3);
        for shift in [0usize, 1, 10, 100] {
            let shifted = score(7 + shift, 3 + shift);
            assert!(
                (shifted - base).abs() < 1e-4,
                "shift {shift}: {shifted} vs {base}"
            );
        }
        assert!(
            (score(3, 7) - base).abs() > 1e-4 || dim < 2,
            "direction of the distance must matter"
        );
        let norm_before: f32 = q.clone().powf_scalar(2.0).sum().into_scalar();
        let norm_after: f32 = apply_rotary(q, 13, ROTARY_BASE)
            .powf_scalar(2.0)
            .sum()
            .into_scalar();
        assert!((norm_before - norm_after).abs() < 1e-5);
        // Position 0 is the identity rotation.
        let x = Tensor::<B, 4>::random([1, 2, 3, dim], Distribution::Uniform(-1.0, 1.0), &device);
        let at_zero = apply_rotary(x.clone(), 0, ROTARY_BASE).narrow(2, 0, 1);
        let drift = (at_zero - x.narrow(2, 0, 1)).abs().max().into_scalar();
        assert_eq!(drift, 0.0);
    }

    #[test]
    fn test_layer_state_window_keeps_the_newest_keys() -> anyhow::Result<()> {
        let device = Default::default();
        let mut state = LayerState::<B>::new();
        let k = |v: f32| Tensor::<B, 4>::full([1, 1, 1, 2], v, &device);
        for i in 0..5 {
            state.push_kv(k(i as f32), k(-(i as f32)), Some(2));
        }
        assert_eq!(state.len(), 2);
        assert_eq!(state.first_key_position, 3);
        let kept = to_vec(state.kv().context("expected keys")?.0);
        assert_eq!(kept, vec![3.0, 3.0, 4.0, 4.0]);
        assert!(state.resident_floats() == 8);
        // Trimming to nothing forgets every key but keeps counting positions.
        state.trim(0);
        assert_eq!(state.len(), 0);
        assert_eq!(state.first_key_position, 5);
        assert!(state.kv().is_none());
        let (k1, _) = state.push_kv(k(5.0), k(-5.0), None);
        assert_eq!(to_vec(k1), vec![5.0, 5.0]);
        assert_eq!(state.first_key_position, 5);
        state.clear();
        assert!(state.is_empty() && state.first_key_position == 0);
        assert_eq!(
            keys_read_per_query(AttentionMode::Sliding { window: 4 }, 10),
            4
        );
        assert_eq!(
            keys_read_per_query(AttentionMode::Retrieval { top_k: 3 }, 2),
            2
        );
        assert_eq!(keys_read_per_query(AttentionMode::Linear, 100), 0);
        assert_eq!(keys_read_per_query(AttentionMode::Dense, 100), 100);
        Ok(())
    }

    #[test]
    fn test_wave1_certificates_pass() -> anyhow::Result<()> {
        let certs = wave1_certificate_checks()?;
        assert_eq!(certs.len(), 3);
        for c in certs {
            assert!(
                c.passed(),
                "cert {}/{} failed: residual={} tol={}",
                c.group,
                c.name,
                c.residual,
                c.tolerance
            );
        }
        Ok(())
    }
}
