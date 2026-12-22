//! Gated DeltaNet reference core (Phase C of `docs/Frontier-27B-Plan.md`).
//!
//! The gated delta rule (Yang et al., arXiv:2412.06464, Eq. 10), which is
//! what Qwen3.8's linear layers implement per `QwenGatedDeltaNetAttention`
//! in vLLM:
//!
//! ```text
//! S_t = alpha_t * S_{t-1} (I - beta_t k_t k_t^T) + beta_t v_t k_t^T
//! o_t = S_t q_t
//! ```
//!
//! with L2-normalized queries and keys, a short causal depthwise convolution
//! plus SiLU on the q/k/v paths, and data-dependent `alpha, beta in (0, 1)`.
//! Qwen3.8 groups heads as 16 groups x (1 Q head dim-128, 1 K head dim-128,
//! 3 V heads dim-128); `alpha`/`beta` are per V head (48 total), from the
//! `in_proj_ba` split. The core below is one (k, v) pair; callers pair one
//! shared k/q per group with each of its V heads.
//!
//! This module is the *reference* implementation: exact recurrent math plus
//! the convolution, in plain tensor ops, with certificates pinning the two
//! degenerate cases (pure delta at `alpha = 1`, pure decay at `beta = 0`)
//! and the closed-form first output. The hardware-efficient chunkwise form
//! (WY representation, paper §3.3) is training-time work built on top of
//! these identities, not beside them. Decode-time state is just `S`
//! (`[dv, dk]` floats per pair) carried across steps.

use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use burn::tensor::{
    backend::{Backend, DeviceId, DeviceOps},
    Tensor, TensorPrimitive,
};

/// Shape of one Gated DeltaNet layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GatedDeltaConfig {
    /// Key/query groups (16 on Qwen3.8).
    pub num_k_groups: usize,
    /// Value heads per group (3 on Qwen3.8: 48 V heads over 16 groups).
    pub v_per_group: usize,
    /// Key/query head dim (128).
    pub head_k_dim: usize,
    /// Value head dim (128).
    pub head_v_dim: usize,
    /// Short-convolution kernel (4).
    pub conv_kernel: usize,
}

impl GatedDeltaConfig {
    /// Qwen3.8-27B linear layers (`linear_num_key_heads = 16`,
    /// `linear_num_value_heads = 48`, dims 128, conv kernel 4).
    pub fn qwen38() -> Self {
        Self {
            num_k_groups: 16,
            v_per_group: 3,
            head_k_dim: 128,
            head_v_dim: 128,
            conv_kernel: 4,
        }
    }

    /// Small configuration for tests and smoke runs.
    pub fn tiny() -> Self {
        Self {
            num_k_groups: 2,
            v_per_group: 2,
            head_k_dim: 8,
            head_v_dim: 8,
            conv_kernel: 4,
        }
    }

    /// Value heads total (`num_k_groups * v_per_group`; 48 on Qwen3.8).
    pub fn num_v_heads(&self) -> usize {
        self.num_k_groups * self.v_per_group
    }

    /// Decode-time state floats per (group, v-head) pair: `S [dv, dk]`.
    pub fn state_floats_per_pair(&self) -> usize {
        self.head_v_dim * self.head_k_dim
    }
}

/// L2-normalize the last dim of a rank-3 tensor, row by row. Shared with the
/// trunk through [`crate::tensor_ext::l2_normalize_rows`]; the reshape keeps
/// exactly one normalization implementation in the crate.
pub fn l2norm_last_dim<B: Backend>(x: Tensor<B, 3>) -> Tensor<B, 3> {
    let [b, n, d] = x.dims();
    crate::tensor_ext::l2_normalize_rows(x.reshape([b * n, d])).reshape([b, n, d])
}

/// One gated-delta step (paper Eq. 10) on a single (k, v) pair.
/// `state` is `[dv, dk]`; `q`, `k` are `[dk]` (normalize them first with
/// [`l2norm_last_dim`] — this function takes them as given so the
/// normalization itself stays independently testable); `v` is `[dv]`.
/// Returns `(new_state, output)`.
pub fn gated_delta_step<B: Backend>(
    state: Tensor<B, 2>,
    q: Tensor<B, 1>,
    k: Tensor<B, 1>,
    v: Tensor<B, 1>,
    alpha: f32,
    beta: f32,
) -> (Tensor<B, 2>, Tensor<B, 1>) {
    // S' = alpha * (S - beta * (S k) k^T) + beta * v k^T, with
    // k_row [dk, 1] and k_col = k^T [1, dk].
    let k_row = k.clone().unsqueeze_dim::<2>(1);
    let k_col = k.unsqueeze_dim::<2>(1).transpose();
    let sk = state.clone().matmul(k_row);
    let decayed = state
        .sub(sk.matmul(k_col.clone()).mul_scalar(beta))
        .mul_scalar(alpha);
    let vk = v.unsqueeze_dim::<2>(1).matmul(k_col);
    let next = decayed.add(vk.mul_scalar(beta));
    // o = S' q
    let out = next.clone().matmul(q.unsqueeze_dim::<2>(1)).squeeze::<1>();
    (next, out)
}

/// Recurrent rollout over `n` steps from a zero state. `q`, `k` are
/// `[b, n, dk]`, `v` is `[b, n, dv]`, `alpha`/`beta` are `[n]`. Returns
/// `(outputs [b, n, dv], final_states [b, dv, dk])`.
pub fn gated_delta_recurrent<B: Backend>(
    q: Tensor<B, 3>,
    k: Tensor<B, 3>,
    v: Tensor<B, 3>,
    alpha: &[f32],
    beta: &[f32],
    device: &B::Device,
) -> (Tensor<B, 3>, Tensor<B, 3>) {
    let [b, n, _dk] = q.dims();
    let dv = v.dims()[2];
    // audit-allow: shape precondition: q/k/v/alpha/beta are built by the calling Burn module from one config (forward cannot return Result); mismatch is a programming error
    assert_eq!(k.dims(), [b, n, q.dims()[2]], "q/k shape mismatch");
    // audit-allow: shape precondition: q/k/v/alpha/beta are built by the calling Burn module from one config (forward cannot return Result); mismatch is a programming error
    assert_eq!(v.dims()[0], b, "batch mismatch");
    // audit-allow: shape precondition: q/k/v/alpha/beta are built by the calling Burn module from one config (forward cannot return Result); mismatch is a programming error
    assert_eq!(v.dims()[1], n, "length mismatch");
    // audit-allow: shape precondition: q/k/v/alpha/beta are built by the calling Burn module from one config (forward cannot return Result); mismatch is a programming error
    assert_eq!(alpha.len(), n, "alpha length mismatch");
    // audit-allow: shape precondition: q/k/v/alpha/beta are built by the calling Burn module from one config (forward cannot return Result); mismatch is a programming error
    assert_eq!(beta.len(), n, "beta length mismatch");
    let dk = q.dims()[2];
    // Batch loop: heads fold into the batch dim by the caller (one pair per
    // row), so the core never needs a head axis of its own.
    let mut outs: Vec<Tensor<B, 3>> = Vec::with_capacity(b);
    let mut finals: Vec<Tensor<B, 3>> = Vec::with_capacity(b);
    for row in 0..b {
        let mut state: Tensor<B, 2> = Tensor::zeros([dv, dk], device);
        let mut steps: Vec<Tensor<B, 2>> = Vec::with_capacity(n);
        for t in 0..n {
            let qt = q.clone().narrow(0, row, 1).narrow(1, t, 1).reshape([dk]);
            let kt = k.clone().narrow(0, row, 1).narrow(1, t, 1).reshape([dk]);
            let vt = v.clone().narrow(0, row, 1).narrow(1, t, 1).reshape([dv]);
            let (next, out) = gated_delta_step(state, qt, kt, vt, alpha[t], beta[t]);
            state = next;
            steps.push(out.unsqueeze_dim::<2>(0));
        }
        finals.push(state.unsqueeze_dim::<3>(0));
        outs.push(Tensor::cat(steps, 1).reshape([1, n, dv]));
    }
    (Tensor::cat(outs, 0), Tensor::cat(finals, 0))
}

/// Tensor-alpha sibling of [`gated_delta_step`]: identical math in the
/// identical operation order, but `alpha`/`beta` arrive as `[1]` tensors so
/// gradients flow through them (the scalar version cuts the graph at the
/// host `f32`, and later LoRA adapters sit on `in_proj_a`/`in_proj_b`).
/// Burn 0.21's typed `mul` does not broadcast across ranks, so the `[1]`
/// factors are reshaped to `[1, 1]` and broadcast within rank 2 — the same
/// IEEE multiply as `mul_scalar`, so the two variants are bit-identical
/// (certified in `verify.rs`).
pub fn gated_delta_step_tensor<B: Backend>(
    state: Tensor<B, 2>,
    q: Tensor<B, 1>,
    k: Tensor<B, 1>,
    v: Tensor<B, 1>,
    alpha: Tensor<B, 1>,
    beta: Tensor<B, 1>,
) -> (Tensor<B, 2>, Tensor<B, 1>) {
    // S' = alpha * (S - beta * (S k) k^T) + beta * v k^T, exactly the scalar
    // step's order: subtract the Householder term, then decay, then add vk.
    let alpha = alpha.reshape([1, 1]);
    let beta = beta.reshape([1, 1]);
    let k_row = k.clone().unsqueeze_dim::<2>(1);
    let k_col = k.unsqueeze_dim::<2>(1).transpose();
    let sk = state.clone().matmul(k_row);
    let decayed = state
        .sub(sk.matmul(k_col.clone()).mul(beta.clone()))
        .mul(alpha);
    let vk = v.unsqueeze_dim::<2>(1).matmul(k_col);
    let next = decayed.add(vk.mul(beta));
    // o = S' q
    let out = next.clone().matmul(q.unsqueeze_dim::<2>(1)).squeeze::<1>();
    (next, out)
}

/// Tensor-alpha sibling of [`gated_delta_recurrent`]: `q`, `k` are
/// `[rows, n, dk]`, `v` is `[rows, n, dv]`, and `alpha`/`beta` are
/// `[rows, n]` (one (k, v) pair per row; callers fold batch x heads into
/// rows). Returns `(outputs [rows, n, dv], final_states [rows, dv, dk])`.
///
/// Vectorized across all `rows` simultaneously (`[rows, dv, dk]` batched
/// matmuls rather than an outer per-row Rust loop) while preserving the
/// exact per-row operation order of [`gated_delta_step_tensor`].
pub fn gated_delta_recurrent_batched<B: Backend>(
    q: Tensor<B, 3>,
    k: Tensor<B, 3>,
    v: Tensor<B, 3>,
    alpha: Tensor<B, 2>,
    beta: Tensor<B, 2>,
    device: &B::Device,
) -> (Tensor<B, 3>, Tensor<B, 3>) {
    let [rows, n, dk] = q.dims();
    let dv = v.dims()[2];
    // audit-allow: shape precondition: q/k/v/alpha/beta are built by the calling Burn module from one config (forward cannot return Result); mismatch is a programming error
    assert_eq!(k.dims(), [rows, n, dk], "q/k shape mismatch");
    // audit-allow: shape precondition: q/k/v/alpha/beta are built by the calling Burn module from one config (forward cannot return Result); mismatch is a programming error
    assert_eq!(v.dims()[0], rows, "batch mismatch");
    // audit-allow: shape precondition: q/k/v/alpha/beta are built by the calling Burn module from one config (forward cannot return Result); mismatch is a programming error
    assert_eq!(v.dims()[1], n, "length mismatch");
    // audit-allow: shape precondition: q/k/v/alpha/beta are built by the calling Burn module from one config (forward cannot return Result); mismatch is a programming error
    assert_eq!(alpha.dims(), [rows, n], "alpha shape mismatch");
    // audit-allow: shape precondition: q/k/v/alpha/beta are built by the calling Burn module from one config (forward cannot return Result); mismatch is a programming error
    assert_eq!(beta.dims(), [rows, n], "beta shape mismatch");
    let mut state: Tensor<B, 3> = Tensor::zeros([rows, dv, dk], device);
    if n == 0 {
        return (Tensor::empty([rows, 0, dv], device), state);
    }
    let mut steps: Vec<Tensor<B, 3>> = Vec::with_capacity(n);
    for t in 0..n {
        let qt = q.clone().narrow(1, t, 1).reshape([rows, dk, 1]);
        let kt_row = k.clone().narrow(1, t, 1).reshape([rows, dk, 1]);
        let kt_col = kt_row.clone().swap_dims(1, 2); // [rows, 1, dk]
        let vt = v.clone().narrow(1, t, 1).reshape([rows, dv, 1]);
        let at = alpha.clone().narrow(1, t, 1).reshape([rows, 1, 1]);
        let bt = beta.clone().narrow(1, t, 1).reshape([rows, 1, 1]);
        let sk = state.clone().matmul(kt_row); // [rows, dv, 1]
        let decayed = state.sub(sk.matmul(kt_col.clone()).mul(bt.clone())).mul(at);
        let vk = vt.matmul(kt_col); // [rows, dv, dk]
        state = decayed.add(vk.mul(bt));
        let out = state.clone().matmul(qt).reshape([rows, 1, dv]);
        steps.push(out);
    }
    (Tensor::cat(steps, 1), state)
}

type BasisCacheKey = (TypeId, DeviceId, usize);

struct CachedBasis {
    eye: Box<dyn Any + Send + Sync>,
    sub: Box<dyn Any + Send + Sync>,
    lower: Box<dyn Any + Send + Sync>,
}

const BASIS_CACHE_MAX_ENTRIES: usize = 64;

fn basis_cache() -> &'static Mutex<HashMap<BasisCacheKey, CachedBasis>> {
    static CACHE: OnceLock<Mutex<HashMap<BasisCacheKey, CachedBasis>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn build_chunk_basis_matrices<B: Backend>(
    c: usize,
    device: &B::Device,
) -> (Tensor<B, 3>, Tensor<B, 3>, Tensor<B, 3>) {
    let mut eye_v = vec![0.0f32; c * c];
    let mut sub_v = vec![0.0f32; c * c];
    let mut lower_v = vec![0.0f32; c * c];
    for i in 0..c {
        eye_v[i * c + i] = 1.0;
        if i > 0 {
            sub_v[i * c + (i - 1)] = 1.0;
        }
        for j in 0..i {
            lower_v[i * c + j] = 1.0;
        }
    }
    let eye = Tensor::<B, 1>::from_floats(eye_v.as_slice(), device).reshape([1, c, c]);
    let sub = Tensor::<B, 1>::from_floats(sub_v.as_slice(), device).reshape([1, c, c]);
    let lower = Tensor::<B, 1>::from_floats(lower_v.as_slice(), device).reshape([1, c, c]);
    (eye, sub, lower)
}

/// Build (and cache per `(backend, device, c)`) constant `[1, c, c]` identity,
/// subdiagonal (`(t, t - 1) = 1`), and strictly-lower-triangular (`i > j`)
/// indicator matrices for chunk size `c`.
fn chunk_basis_matrices<B: Backend>(
    c: usize,
    device: &B::Device,
) -> (Tensor<B, 3>, Tensor<B, 3>, Tensor<B, 3>) {
    let key: BasisCacheKey = (TypeId::of::<B>(), device.id(), c);
    {
        let guard = match basis_cache().lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Some(entry) = guard.get(&key) {
            if let (Some(eye), Some(sub), Some(lower)) = (
                entry.eye.downcast_ref::<B::FloatTensorPrimitive>(),
                entry.sub.downcast_ref::<B::FloatTensorPrimitive>(),
                entry.lower.downcast_ref::<B::FloatTensorPrimitive>(),
            ) {
                return (
                    Tensor::<B, 3>::from_primitive(TensorPrimitive::Float(eye.clone())).detach(),
                    Tensor::<B, 3>::from_primitive(TensorPrimitive::Float(sub.clone())).detach(),
                    Tensor::<B, 3>::from_primitive(TensorPrimitive::Float(lower.clone())).detach(),
                );
            }
        }
    }

    let (eye, sub, lower) = build_chunk_basis_matrices::<B>(c, device);
    if let (
        TensorPrimitive::Float(eye_p),
        TensorPrimitive::Float(sub_p),
        TensorPrimitive::Float(lower_p),
    ) = (
        eye.clone().into_primitive(),
        sub.clone().into_primitive(),
        lower.clone().into_primitive(),
    ) {
        let mut guard = match basis_cache().lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if guard.len() >= BASIS_CACHE_MAX_ENTRIES && !guard.contains_key(&key) {
            guard.clear();
        }
        guard.insert(
            key,
            CachedBasis {
                eye: Box::new(eye_p),
                sub: Box::new(sub_p),
                lower: Box::new(lower_p),
            },
        );
    }
    (eye, sub, lower)
}

/// Hardware-efficient chunkwise parallel Gated DeltaNet via the exact gated
/// WY representation (Yang et al., arXiv:2412.06464 §3.3; roadmap TODO 37).
///
/// Splits the sequence of length `n` into uniform chunks of width
/// `c = chunk_size.clamp(1, n)` (right-padding the tail with identity decay
/// `alpha = 1, beta = 0`, which leaves the final state invariant), computes
/// all within-chunk decay matrices `Gamma = (I - A_sub)^(-1)` and WY
/// inverses `T = (I + L)^(-1)` across all `rows * chunks` in parallel via
/// exact `ceil(log2(c))` Neumann doubling (no `ln(0)` singularity even when
/// any `alpha_t == 0`), and advances the recurrent state in only `ceil(n / c)`
/// batched GEMMs instead of `n` sequential steps.
///
/// Matches [`gated_delta_recurrent_batched`] in both forward outputs/final
/// states and Burn autodiff gradients up to f32 GEMM summation order
/// (certified in `src/verify.rs`).
pub fn gated_delta_chunkwise<B: Backend>(
    q: Tensor<B, 3>,
    k: Tensor<B, 3>,
    v: Tensor<B, 3>,
    alpha: Tensor<B, 2>,
    beta: Tensor<B, 2>,
    chunk_size: usize,
    device: &B::Device,
) -> (Tensor<B, 3>, Tensor<B, 3>) {
    let [rows, n, dk] = q.dims();
    let dv = v.dims()[2];
    // audit-allow: shape precondition: q/k/v/alpha/beta are built by the calling Burn module from one config (forward cannot return Result); mismatch is a programming error
    assert_eq!(k.dims(), [rows, n, dk], "q/k shape mismatch");
    // audit-allow: shape precondition: q/k/v/alpha/beta are built by the calling Burn module from one config (forward cannot return Result); mismatch is a programming error
    assert_eq!(v.dims()[0], rows, "batch mismatch");
    // audit-allow: shape precondition: q/k/v/alpha/beta are built by the calling Burn module from one config (forward cannot return Result); mismatch is a programming error
    assert_eq!(v.dims()[1], n, "length mismatch");
    // audit-allow: shape precondition: q/k/v/alpha/beta are built by the calling Burn module from one config (forward cannot return Result); mismatch is a programming error
    assert_eq!(alpha.dims(), [rows, n], "alpha shape mismatch");
    // audit-allow: shape precondition: q/k/v/alpha/beta are built by the calling Burn module from one config (forward cannot return Result); mismatch is a programming error
    assert_eq!(beta.dims(), [rows, n], "beta shape mismatch");
    if n == 0 {
        return (
            Tensor::empty([rows, 0, dv], device),
            Tensor::zeros([rows, dv, dk], device),
        );
    }

    let c = chunk_size.clamp(1, n);
    let chunks = n.div_ceil(c);
    let padded_n = chunks * c;
    let pad = padded_n - n;

    // Identity-preserving tail pad: alpha = 1, beta = 0 => S_t = S_{t-1}.
    let (q_pad, k_pad, v_pad, a_pad, b_pad) = if pad == 0 {
        (q, k, v, alpha, beta)
    } else {
        (
            Tensor::cat(vec![q, Tensor::zeros([rows, pad, dk], device)], 1),
            Tensor::cat(vec![k, Tensor::zeros([rows, pad, dk], device)], 1),
            Tensor::cat(vec![v, Tensor::zeros([rows, pad, dv], device)], 1),
            Tensor::cat(vec![alpha, Tensor::ones([rows, pad], device)], 1),
            Tensor::cat(vec![beta, Tensor::zeros([rows, pad], device)], 1),
        )
    };

    let rc = rows * chunks;
    let qc = q_pad.reshape([rc, c, dk]);
    let kc = k_pad.reshape([rc, c, dk]);
    let vc = v_pad.reshape([rc, c, dv]);
    let ac = a_pad.reshape([rc, c]);
    let bc = b_pad.reshape([rc, c]);

    let (eye, subdiag, strict_lower) = chunk_basis_matrices::<B>(c, device);

    // Exact within-chunk decay matrix Gamma_{i, j} = prod_{r=j+1..=i} alpha_r
    // via (I - A_sub)^(-1) = (I + A)(I + A^2)(I + A^4)...
    let a_sub = subdiag * ac.clone().reshape([rc, c, 1]);
    let mut gamma = eye.clone();
    let mut a_pow = a_sub;
    let mut step = 1usize;
    while step < c {
        gamma = gamma.matmul(eye.clone() + a_pow.clone());
        step <<= 1;
        if step < c {
            a_pow = a_pow.clone().matmul(a_pow);
        }
    }

    // gamma_from_start[t] = prod_{r=0..=t} alpha_r = alpha_0 * Gamma_{t, 0}.
    let a0 = ac.narrow(1, 0, 1).reshape([rc, 1, 1]);
    let gamma_from_start = gamma.clone().narrow(2, 0, 1) * a0; // [rc, c, 1]
    let gamma_end = gamma_from_start
        .clone()
        .narrow(1, c - 1, 1)
        .reshape([rows, chunks, 1, 1]);
    let decay_to_end = gamma.clone().narrow(1, c - 1, 1).reshape([rc, c, 1]);

    // Strictly lower-triangular WY coupling L_{t, j} = beta_t * Gamma_{t, j} * (k_t . k_j)
    // and its exact unit-lower-triangular inverse T = (I + L)^(-1).
    let b_col = bc.reshape([rc, c, 1]);
    let kc_t = kc.clone().swap_dims(1, 2); // [rc, dk, c]
    let kk = kc.clone().matmul(kc_t.clone()); // [rc, c, c]
    let l_mat = kk * gamma.clone() * b_col.clone() * strict_lower;
    let mut inv_m = eye.clone() - l_mat.clone();
    let mut l_pow = l_mat.clone().matmul(l_mat);
    let mut inv_step = 2usize;
    while inv_step < c {
        inv_m = inv_m.matmul(eye.clone() + l_pow.clone());
        inv_step <<= 1;
        if inv_step < c {
            l_pow = l_pow.clone().matmul(l_pow);
        }
    }

    // All chunks' WY factors, scaled queries, intra-chunk attention, and
    // state-write keys computed in parallel across [rows * chunks].
    let w_wy = inv_m
        .clone()
        .matmul(kc.clone() * (b_col.clone() * gamma_from_start.clone()))
        .reshape([rows, chunks, c, dk]);
    let u_wy = inv_m.matmul(vc * b_col).reshape([rows, chunks, c, dv]);
    let q_scaled = (qc.clone() * gamma_from_start).reshape([rows, chunks, c, dk]);
    let qk_causal = (qc.matmul(kc_t) * gamma).reshape([rows, chunks, c, c]);
    let k_to_end = (kc * decay_to_end).reshape([rows, chunks, c, dk]);

    let mut state = Tensor::<B, 3>::zeros([rows, dv, dk], device);
    let mut chunk_outs = Vec::with_capacity(chunks);
    for ch in 0..chunks {
        let w_ch = w_wy.clone().narrow(1, ch, 1).reshape([rows, c, dk]);
        let u_ch = u_wy.clone().narrow(1, ch, 1).reshape([rows, c, dv]);
        let qs_ch = q_scaled.clone().narrow(1, ch, 1).reshape([rows, c, dk]);
        let qk_ch = qk_causal.clone().narrow(1, ch, 1).reshape([rows, c, c]);
        let ke_ch = k_to_end.clone().narrow(1, ch, 1).reshape([rows, c, dk]);
        let ge_ch = gamma_end.clone().narrow(1, ch, 1).reshape([rows, 1, 1]);

        let state_t = state.clone().swap_dims(1, 2); // [rows, dk, dv]
        let u_eff = u_ch - w_ch.matmul(state_t.clone()); // [rows, c, dv]
        let out_ch = qs_ch.matmul(state_t) + qk_ch.matmul(u_eff.clone()); // [rows, c, dv]
        chunk_outs.push(out_ch);
        state = state * ge_ch + u_eff.swap_dims(1, 2).matmul(ke_ch);
    }

    let outs = Tensor::cat(chunk_outs, 1).narrow(1, 0, n);
    (outs, state)
}

/// Causal depthwise FIR filter (the short convolution on the q/k/v paths;
/// kernel 4 on Qwen): each channel filtered independently over its own past,
/// `out[t] = sum_{lag} x[t-lag] * w[lag]` with zero padding before position
/// 0. `x` is `[b, n, d]`, `weight` is `[d, k]`. Pure narrow/cat/matmul, so
/// the causality (`trim` of the future) is structural, not a mask that could
/// be misbuilt.
pub fn causal_depthwise_conv<B: Backend>(x: Tensor<B, 3>, weight: Tensor<B, 2>) -> Tensor<B, 3> {
    let [b, n, d] = x.dims();
    let k = weight.dims()[1];
    // audit-allow: shape precondition: q/k/v/alpha/beta are built by the calling Burn module from one config (forward cannot return Result); mismatch is a programming error
    assert_eq!(weight.dims()[0], d, "conv weight channel mismatch");
    let device = x.device();
    // Lag matrix [b, n, d, k]: lag l holds x shifted right by l (zeros first).
    let mut lags: Vec<Tensor<B, 4>> = Vec::with_capacity(k);
    for lag in 0..k {
        // A lag at or past the sequence length reads only the zero padding.
        // Built directly, because `narrow` refuses a zero-length window: a
        // prompt shorter than the kernel (1-3 tokens at kernel 4) used to
        // abort here instead of filtering.
        let shifted = if lag == 0 {
            x.clone()
        } else if lag >= n {
            Tensor::<B, 3>::zeros([b, n, d], &device)
        } else {
            let pad: Tensor<B, 3> = Tensor::zeros([b, lag, d], &device);
            Tensor::cat(vec![pad, x.clone().narrow(1, 0, n - lag)], 1)
        };
        lags.push(shifted.unsqueeze_dim::<4>(3));
    }
    let lagmat = Tensor::cat(lags, 3); // [b, n, d, k]
                                       // weight [d, k] -> [1, 1, d, k], broadcast-multiply, sum over lags.
    let w = weight.reshape([1, 1, d, k]);
    lagmat.mul(w).sum_dim(3).reshape([b, n, d])
}

/// FLOPs per token of one (k, v) pair's recurrent step (multiply-adds x2):
/// `S k` (dv*dk), outer updates (2*dv*dk), `S' q` (dv*dk).
pub fn pair_step_flops(head_k_dim: usize, head_v_dim: usize) -> f64 {
    2.0 * (4 * head_v_dim * head_k_dim) as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Distribution;
    use burn_ndarray::NdArray;

    type B = NdArray<f32>;

    fn close(a: &[f32], b: &[f32], tol: f32) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() <= tol)
    }

    #[test]
    fn test_qwen38_config_matches_published_numbers() {
        let cfg = GatedDeltaConfig::qwen38();
        assert_eq!(cfg.num_v_heads(), 48);
        assert_eq!(
            (cfg.head_k_dim, cfg.head_v_dim, cfg.conv_kernel),
            (128, 128, 4)
        );
        assert_eq!(cfg.state_floats_per_pair(), 128 * 128);
    }

    #[test]
    fn test_delta_step_matches_householder_form() {
        // alpha = 1 must be exactly S(I - b k k^T) + b v k^T, computed by
        // hand here rather than by re-calling the step.
        let device = Default::default();
        let state = Tensor::<B, 2>::from_floats([[1.0, 0.5], [0.25, 2.0]], &device);
        let q = Tensor::<B, 1>::from_floats([1.0, -1.0], &device);
        let k = Tensor::<B, 1>::from_floats([0.5, 0.5], &device);
        let v = Tensor::<B, 1>::from_floats([2.0, 0.0], &device);
        let beta = 0.7f32;
        let (next, out) =
            gated_delta_step(state.clone(), q.clone(), k.clone(), v.clone(), 1.0, beta);
        // Reference by direct expansion.
        let sk: Vec<f32> = state
            .clone()
            .matmul(k.clone().unsqueeze_dim::<2>(1))
            .into_data()
            .convert::<f32>()
            .iter()
            .collect();
        // S k = [1*0.5+0.5*0.5, 0.25*0.5+2*0.5] = [0.75, 1.125]
        assert!(close(&sk, &[0.75, 1.125], 1e-6));
        let next_v: Vec<f32> = next.into_data().convert::<f32>().iter().collect();
        // Row 0: [1,0.5] - 0.7*0.75*[0.5,0.5] + 0.7*[1,0] = [1.4375, 0.9375]
        // Row 1: [0.25,2] - 0.7*1.125*[0.5,0.5] + 0 = [-0.14375, 1.60625]
        assert!(close(&next_v, &[1.4375, 0.9375, -0.14375, 1.60625], 1e-5));
        // o = S' q with q = [1,-1]: [1.4375-0.9375, -0.14375-1.60625] = [0.5, -1.75]
        let out_v: Vec<f32> = out.into_data().convert::<f32>().iter().collect();
        assert!(close(&out_v, &[0.5, -1.75], 1e-5));
    }

    #[test]
    fn test_zero_beta_is_pure_decay() {
        // beta = 0 must be exactly alpha * S regardless of k, v.
        let device = Default::default();
        let state = Tensor::<B, 2>::random([3, 4], Distribution::Uniform(-1.0, 1.0), &device);
        let q = Tensor::<B, 1>::random([4], Distribution::Uniform(-1.0, 1.0), &device);
        let k = Tensor::<B, 1>::random([4], Distribution::Uniform(-1.0, 1.0), &device);
        let v = Tensor::<B, 1>::random([3], Distribution::Uniform(-1.0, 1.0), &device);
        let (next, _) = gated_delta_step(state.clone(), q, k, v, 0.3, 0.0);
        let a: Vec<f32> = next.into_data().convert::<f32>().iter().collect();
        let b: Vec<f32> = (state * 0.3).into_data().convert::<f32>().iter().collect();
        assert!(close(&a, &b, 1e-6));
    }

    #[test]
    fn test_zero_state_first_output_closed_form() {
        // S_0 = 0 gives o_1 = beta * v_1 * (k_1^T q_1): the one identity that
        // exercises the full step (state update AND readout) in closed form.
        let device = Default::default();
        let dk = 4;
        let dv = 3;
        let q = Tensor::<B, 3>::random([1, 2, dk], Distribution::Uniform(-1.0, 1.0), &device);
        let k = Tensor::<B, 3>::random([1, 2, dk], Distribution::Uniform(-1.0, 1.0), &device);
        let v = Tensor::<B, 3>::random([1, 2, dv], Distribution::Uniform(-1.0, 1.0), &device);
        let (out, _) = gated_delta_recurrent(
            q.clone(),
            k.clone(),
            v.clone(),
            &[0.9, 0.5],
            &[0.7, 0.4],
            &device,
        );
        let q1: Vec<f32> = q
            .narrow(1, 0, 1)
            .reshape([dk])
            .into_data()
            .convert::<f32>()
            .iter()
            .collect();
        let k1: Vec<f32> = k
            .narrow(1, 0, 1)
            .reshape([dk])
            .into_data()
            .convert::<f32>()
            .iter()
            .collect();
        let v1: Vec<f32> = v
            .narrow(1, 0, 1)
            .reshape([dv])
            .into_data()
            .convert::<f32>()
            .iter()
            .collect();
        let dot: f32 = q1.iter().zip(&k1).map(|(a, b)| a * b).sum();
        let want: Vec<f32> = v1.iter().map(|x| 0.7 * x * dot).collect();
        let got: Vec<f32> = out
            .narrow(1, 0, 1)
            .reshape([dv])
            .into_data()
            .convert::<f32>()
            .iter()
            .collect();
        assert!(close(&got, &want, 1e-5));
    }

    #[test]
    fn test_conv_is_causal_fir_with_ordered_taps() {
        // Impulse at t=2 with kernel [1,2,3]: outputs at 2,3,4 read
        // 1,2,3 and nothing else; t<2 stays zero (causality, structurally).
        let device = Default::default();
        let mut x = vec![0.0f32; 6];
        x[2] = 1.0;
        let input = Tensor::<B, 1>::from_floats(x.as_slice(), &device).reshape([1, 6, 1]);
        let w = Tensor::<B, 1>::from_floats([1.0, 2.0, 3.0], &device).reshape([1, 3]);
        let out: Vec<f32> = causal_depthwise_conv(input, w)
            .into_data()
            .convert::<f32>()
            .iter()
            .collect();
        assert!(close(&out, &[0.0, 0.0, 1.0, 2.0, 3.0, 0.0], 1e-6));
    }

    #[test]
    fn test_conv_on_sequences_shorter_than_the_kernel() {
        // A prompt shorter than the kernel (1-3 tokens at kernel 4) is the
        // normal start of a decode: lags past the sequence read only the zero
        // padding. Each output must equal the hand-computed causal FIR, and a
        // prefix's outputs must not depend on anything after it.
        let device = Default::default();
        let w = Tensor::<B, 1>::from_floats([0.5f32, -1.0, 2.0, 3.0], &device).reshape([1, 4]);
        for n in 1..=5usize {
            let x: Vec<f32> = (0..n).map(|i| 1.0 + i as f32).collect();
            let input = Tensor::<B, 1>::from_floats(x.as_slice(), &device).reshape([1, n, 1]);
            let out: Vec<f32> = causal_depthwise_conv(input, w.clone())
                .into_data()
                .convert::<f32>()
                .iter()
                .collect();
            let taps = [0.5f32, -1.0, 2.0, 3.0];
            let want: Vec<f32> = (0..n)
                .map(|t| {
                    (0..taps.len())
                        .filter(|lag| *lag <= t)
                        .map(|lag| x[t - lag] * taps[lag])
                        .sum()
                })
                .collect();
            assert!(close(&out, &want, 1e-6), "n={n}: {out:?} vs {want:?}");
        }
    }

    #[test]
    fn test_tensor_step_matches_scalar_step() {
        // The tensor-alpha variant must reproduce the scalar step exactly:
        // same operation order, broadcast [1] multiplies for mul_scalar.
        let device = Default::default();
        let state = Tensor::<B, 2>::random([3, 4], Distribution::Uniform(-1.0, 1.0), &device);
        let q = Tensor::<B, 1>::random([4], Distribution::Uniform(-1.0, 1.0), &device);
        let k = Tensor::<B, 1>::random([4], Distribution::Uniform(-1.0, 1.0), &device);
        let v = Tensor::<B, 1>::random([3], Distribution::Uniform(-1.0, 1.0), &device);
        let alpha = 0.7f32;
        let beta = 0.4f32;
        let (want_s, want_o) =
            gated_delta_step(state.clone(), q.clone(), k.clone(), v.clone(), alpha, beta);
        let (got_s, got_o) = gated_delta_step_tensor(
            state,
            q,
            k,
            v,
            Tensor::<B, 1>::from_floats([alpha], &device),
            Tensor::<B, 1>::from_floats([beta], &device),
        );
        let a: Vec<f32> = got_s.into_data().convert::<f32>().iter().collect();
        let b: Vec<f32> = want_s.into_data().convert::<f32>().iter().collect();
        assert!(close(&a, &b, 0.0));
        let a: Vec<f32> = got_o.into_data().convert::<f32>().iter().collect();
        let b: Vec<f32> = want_o.into_data().convert::<f32>().iter().collect();
        assert!(close(&a, &b, 0.0));
    }

    #[test]
    fn test_batched_recurrent_matches_scalar_recurrent() {
        // Two independent rows through the batched tensor-alpha rollout must
        // equal the scalar rollout run per row with the same alpha/beta.
        let device = Default::default();
        let (dk, dv, n) = (4, 3, 3);
        let q0 = Tensor::<B, 3>::random([1, n, dk], Distribution::Uniform(-1.0, 1.0), &device);
        let k0 = Tensor::<B, 3>::random([1, n, dk], Distribution::Uniform(-1.0, 1.0), &device);
        let v0 = Tensor::<B, 3>::random([1, n, dv], Distribution::Uniform(-1.0, 1.0), &device);
        let q1 = Tensor::<B, 3>::random([1, n, dk], Distribution::Uniform(-1.0, 1.0), &device);
        let k1 = Tensor::<B, 3>::random([1, n, dk], Distribution::Uniform(-1.0, 1.0), &device);
        let v1 = Tensor::<B, 3>::random([1, n, dv], Distribution::Uniform(-1.0, 1.0), &device);
        let alpha = Tensor::<B, 2>::from_floats([[0.8, 0.3, 0.5], [0.9, 0.2, 0.7]], &device);
        let beta = Tensor::<B, 2>::from_floats([[0.6, 0.9, 0.2], [0.4, 0.8, 0.1]], &device);
        let (got_o, got_f) = gated_delta_recurrent_batched(
            Tensor::cat(vec![q0.clone(), q1.clone()], 0),
            Tensor::cat(vec![k0.clone(), k1.clone()], 0),
            Tensor::cat(vec![v0.clone(), v1.clone()], 0),
            alpha,
            beta,
            &device,
        );
        let (o0, f0) =
            gated_delta_recurrent(q0, k0, v0, &[0.8, 0.3, 0.5], &[0.6, 0.9, 0.2], &device);
        let (o1, f1) =
            gated_delta_recurrent(q1, k1, v1, &[0.9, 0.2, 0.7], &[0.4, 0.8, 0.1], &device);
        let want_o = Tensor::cat(vec![o0, o1], 0);
        let want_f = Tensor::cat(vec![f0, f1], 0);
        let a: Vec<f32> = got_o.into_data().convert::<f32>().iter().collect();
        let b: Vec<f32> = want_o.into_data().convert::<f32>().iter().collect();
        assert!(close(&a, &b, 0.0));
        let a: Vec<f32> = got_f.into_data().convert::<f32>().iter().collect();
        let b: Vec<f32> = want_f.into_data().convert::<f32>().iter().collect();
        assert!(close(&a, &b, 0.0));
    }

    #[test]
    fn test_l2norm_rows_are_unit() {
        // Unit *norm* (sum of squares one), like the kernel's l2norm: query
        // rows then satisfy |q . k| <= 1 by Cauchy-Schwarz, which is the
        // bound the stability argument needs.
        let device = Default::default();
        let x = Tensor::<B, 3>::random([2, 5, 8], Distribution::Normal(0.0, 3.0), &device);
        let y: Vec<f32> = l2norm_last_dim(x)
            .into_data()
            .convert::<f32>()
            .iter()
            .collect();
        for row in y.chunks_exact(8) {
            let norm: f64 = row.iter().map(|v| f64::from(*v) * f64::from(*v)).sum();
            assert!((norm.sqrt() - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn test_chunk_basis_cache_matches_fresh_and_handles_autodiff() -> anyhow::Result<()> {
        use burn_autodiff::Autodiff;

        let device = Default::default();
        for c in [1usize, 4, 7] {
            let (e1, s1, l1) = chunk_basis_matrices::<B>(c, &device);
            let (e2, s2, l2) = chunk_basis_matrices::<B>(c, &device);
            let (ef, sf, lf) = build_chunk_basis_matrices::<B>(c, &device);
            for (got, want) in [
                (e1, ef.clone()),
                (s1, sf.clone()),
                (l1, lf.clone()),
                (e2, ef),
                (s2, sf),
                (l2, lf),
            ] {
                let a: Vec<f32> = got.into_data().convert::<f32>().iter().collect();
                let b: Vec<f32> = want.into_data().convert::<f32>().iter().collect();
                assert!(close(&a, &b, 0.0));
            }
        }

        // Verify cached basis matrices work across repeated Autodiff backwards.
        type AB = Autodiff<B>;
        let q = Tensor::<AB, 3>::random([2, 6, 4], Distribution::Uniform(-0.5, 0.5), &device);
        let k = l2norm_last_dim(Tensor::<AB, 3>::random(
            [2, 6, 4],
            Distribution::Uniform(-0.5, 0.5),
            &device,
        ));
        let v_base = Tensor::<AB, 3>::random([2, 6, 3], Distribution::Uniform(-0.5, 0.5), &device);
        let a = Tensor::<AB, 2>::full([2, 6], 0.8, &device);
        let b_t = Tensor::<AB, 2>::full([2, 6], 0.5, &device);

        let v1 = v_base.clone().detach().require_grad();
        let (out1, _) = gated_delta_chunkwise(
            q.clone(),
            k.clone(),
            v1.clone(),
            a.clone(),
            b_t.clone(),
            3,
            &device,
        );
        let grads1 = out1.sum().backward();

        let v2 = v_base.clone().detach().require_grad();
        let (out2, _) = gated_delta_chunkwise(
            q.clone(),
            k.clone(),
            v2.clone(),
            a.clone(),
            b_t.clone(),
            3,
            &device,
        );
        let grads2 = out2.sum().backward();

        let vr = v_base.detach().require_grad();
        let (ref_o, _) = gated_delta_recurrent_batched(q, k, vr.clone(), a, b_t, &device);
        let grads_r = ref_o.sum().backward();

        let g1: Vec<f32> = v1
            .grad(&grads1)
            .ok_or_else(|| anyhow::anyhow!("missing grad on v1"))?
            .into_data()
            .convert::<f32>()
            .iter()
            .collect();
        let g2: Vec<f32> = v2
            .grad(&grads2)
            .ok_or_else(|| anyhow::anyhow!("missing grad on v2"))?
            .into_data()
            .convert::<f32>()
            .iter()
            .collect();
        let gr: Vec<f32> = vr
            .grad(&grads_r)
            .ok_or_else(|| anyhow::anyhow!("missing grad on vr"))?
            .into_data()
            .convert::<f32>()
            .iter()
            .collect();
        assert!(close(&g1, &g2, 0.0));
        assert!(close(&g1, &gr, 1e-5));
        Ok(())
    }
}
