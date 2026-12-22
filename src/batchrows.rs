//! Padded row batches of the student's specialist objective, certified.
//!
//! [`GeometricStudent::specialist_step_rows`] trains a right-padded batch of
//! rows on the mean over the rows of each row's batch-1 objective (the
//! completion CE plus the trunk's MoSME balance and z terms, each over the
//! row's real tokens). That makes a batch of `N` rows mathematically the same
//! update direction as `N` accumulated batch-1 gradients, averaged: what a
//! GPU run at `--batch-rows N` computes in one pass, a CPU run computes row by
//! row. These certificates check the identity on a small student whose trunk
//! routes over six boxes of two experts, so the balance and z terms are live:
//!
//! - each row's CE inside the padded batch is the CE of that row alone;
//! - what the padding holds changes no bit of the loss and no gradient
//!   beyond f32 rounding (control: changing a real token does), so no real
//!   position or routing term reads it;
//! - the batch loss is the mean of the rows' batch-1 losses (control: the
//!   token-weighted objective over the padded batch, padding routed, is not);
//! - the batch gradient is the mean of the rows' batch-1 gradients;
//! - a one-row "batch" is the batch-1 objective;
//! - [`HierarchicalGates::balance_loss_rows`] is the mean over rows of each
//!   row's own balance breakdown over its real tokens.
//!
//! Implementation note: `specialist_step_rows` runs ONE single batched
//! `[b, n]` trunk + geometric + logits forward pass, threading a `[b, n]`
//! valid-token mask through `crate::lm`, `crate::vit`, and `crate::mosme` so
//! `HierarchicalGates::balance_loss_rows` computes per-row masked routing
//! regularizers in tensor form while causal masking isolates real positions
//! from trailing padding.
//!
//! Apart from the padding's absence from the loss (exact, tolerance 0), the
//! residuals are float summation order only (the batch reduces over more
//! terms in a different order), so those tolerances are f32 rounding, not 0.

use anyhow::{ensure, Context, Result};
use burn::{
    module::{ModuleVisitor, Param},
    tensor::{backend::Backend, Int, Tensor},
};
use burn_autodiff::Autodiff;
use burn_ndarray::NdArray;
use burn_optim::GradientsParams;

use crate::{
    expert_index::BalanceWeights,
    mosme::{BalanceBreakdown, HierarchicalGates},
    student::{FastStepOptions, GeomPassOptions, GeometricStudent, StudentConfig},
    tokenizer::Special,
    verify::Certificate,
};

type Inner = NdArray<f32>;
type Ad = Autodiff<Inner>;

/// What one [`GeometricStudent::specialist_step_rows`] computed, on the
/// device.
#[derive(Debug)]
pub struct RowsStep<B: Backend> {
    /// The backward root: the mean over rows of each row's batch-1 objective.
    pub loss: Tensor<B, 1>,
    /// `[b]`: each row's masked completion CE.
    pub row_ce: Tensor<B, 1>,
}

impl<B: Backend<FloatElem = f32>> GeometricStudent<B> {
    /// One update's objective over a right-padded batch of rows with no box
    /// targets: the mean over rows of each row's
    /// [`Self::specialist_step_boxes`] objective on that row alone.
    ///
    /// - `tokens` and `mask` are `[b, n]`; `lengths[r]` is row `r`'s real
    ///   length, and its positions from there on are padding whatever their
    ///   token (they are never read: each row is evaluated on its first
    ///   `lengths[r]` positions, so padding supervises nothing and routes
    ///   nothing).
    /// - Row `r`'s terms are those the batch-1 step computes on its first
    ///   `lengths[r]` tokens: the masked completion CE (the completion and
    ///   its closing `<eos>`, never `<pad>` targets), the trunk's MoSME
    ///   balance term at 0.01 and its z term, each over the row's real
    ///   tokens only. The loss is their mean over the rows, so its gradient
    ///   is the mean of the rows' batch-1 gradients up to float summation
    ///   order (certificate `student/padded_rows_match_the_row_mean`).
    ///
    /// Returns the device-side loss and per-row CE, `[b]`, without a host
    /// sync of the loss itself, so a trainer reads the CE once with whatever
    /// else it reads. (Each row's batch-1 objective internally reads its own
    /// CE scalar, as [`Self::specialist_step_boxes`] always has.)
    pub fn specialist_step_rows(
        &self,
        tokens: Tensor<B, 2, Int>,
        mask: Tensor<B, 2>,
        lengths: &[usize],
    ) -> anyhow::Result<RowsStep<B>> {
        self.specialist_step_rows_with(
            tokens,
            mask,
            lengths,
            None,
            FastStepOptions {
                sparse_dispatch: true,
                skip_refine_trace: true,
                skip_frozen_noop_geom: true,
                cached_geom_eta: None,
            },
        )
    }

    /// Single-pass batched [`Self::specialist_step_rows`] with optional
    /// precomputed `(start_layer, start_hidden)` frozen prefix and exact
    /// [`FastStepOptions`].
    ///
    /// Executes ONE batched `[b, n]` trunk + geometric + logits pass (with
    /// per-row `valid` masking routed through
    /// [`HierarchicalGates::balance_loss_rows`] and causal masking isolating
    /// every real position `0..lengths[r]` from trailing padding).
    pub fn specialist_step_rows_with(
        &self,
        tokens: Tensor<B, 2, Int>,
        mask: Tensor<B, 2>,
        lengths: &[usize],
        prefix: Option<(usize, Tensor<B, 3>)>,
        opts: FastStepOptions,
    ) -> anyhow::Result<RowsStep<B>> {
        let [b, n] = tokens.dims();
        ensure!(n >= 2, "next-token loss needs at least two positions");
        ensure!(
            mask.dims() == [b, n],
            "the loss mask must be shaped like the tokens"
        );
        ensure!(
            lengths.len() == b,
            "lengths holds {} rows for a batch of {b}",
            lengths.len()
        );
        ensure!(
            lengths.iter().all(|&len| (2..=n).contains(&len)),
            "every row needs 2..={n} real positions, got {lengths:?}"
        );
        let device = tokens.device();
        let all_full = lengths.iter().all(|&len| len == n);
        let valid = if all_full {
            Tensor::<B, 2>::ones([b, n], &device)
        } else {
            let lens_i64: Vec<i64> = lengths
                .iter()
                .map(|&len| i64::try_from(len).context("row length overflows i64"))
                .collect::<Result<_>>()?;
            let positions = Tensor::<B, 1, Int>::arange(0..n as i64, &device).reshape([1, n]);
            let lens = Tensor::<B, 1, Int>::from_ints(lens_i64.as_slice(), &device).reshape([b, 1]);
            positions.lower(lens).float()
        };
        let (start_layer, start_hidden) = match prefix {
            Some((layer, h)) => (layer, Some(h)),
            None => (0, None),
        };
        let (trunk_hidden, balance_loss) = self.trunk().forward_hidden_with_options(
            if start_hidden.is_some() {
                None
            } else {
                Some(tokens.clone())
            },
            start_layer,
            start_hidden,
            Some(valid),
            opts.sparse_dispatch,
        )?;
        let (hidden, _, _) = self.geometric_pass_with(
            &trunk_hidden,
            GeomPassOptions {
                refine_override: None,
                compute_trace: !opts.skip_refine_trace,
                skip_if_frozen_noop: opts.skip_frozen_noop_geom,
                cached_eta: opts.cached_geom_eta,
            },
        )?;
        let pad_id = i64::from(Special::Pad.id());
        let row_ce = if all_full {
            // Drop the unused last position before `lm_head` and `log_softmax`.
            let logits_next = self.trunk().logits_from_hidden(hidden.narrow(1, 0, n - 1));
            let next_tokens = tokens.narrow(1, 1, n - 1);
            let log_probs = burn::tensor::activation::log_softmax(logits_next, 2);
            let nll = -log_probs
                .gather(2, next_tokens.clone().unsqueeze_dim::<3>(2))
                .reshape([b, n - 1]);
            let pad_keep = next_tokens.not_equal_elem(pad_id).float();
            let keep = mask.narrow(1, 1, n - 1).clamp_min(0.0) * pad_keep;
            (nll * keep.clone()).sum_dim(1).reshape([b])
                / keep.sum_dim(1).reshape([b]).clamp_min(1.0)
        } else {
            // Pack only real positions `0..lengths[r]-1` across rows before
            // `lm_head` and `log_softmax`: padding never enters the head or
            // softmax, and no host sync is required because `lengths` is
            // already on the host.
            let total_valid: usize = lengths.iter().map(|&len| len - 1).sum();
            let mut valid_positions = Vec::with_capacity(total_valid);
            for (r, &len) in lengths.iter().enumerate() {
                let base = i64::try_from(r * (n - 1)).context("valid index overflows i64")?;
                let count = i64::try_from(len - 1).context("row length overflows i64")?;
                valid_positions.extend(base..base + count);
            }
            let valid_idx = Tensor::<B, 1, Int>::from_ints(valid_positions.as_slice(), &device);
            let d = hidden.dims()[2];
            let packed_hidden = hidden
                .narrow(1, 0, n - 1)
                .reshape([b * (n - 1), d])
                .select(0, valid_idx.clone())
                .unsqueeze_dim::<3>(0);
            let packed_logits = self.trunk().logits_from_hidden(packed_hidden);
            let vocab = packed_logits.dims()[2];
            let logits_flat = packed_logits.reshape([total_valid, vocab]);
            let next_flat = tokens
                .narrow(1, 1, n - 1)
                .reshape([b * (n - 1)])
                .select(0, valid_idx.clone());
            let mask_flat = mask
                .narrow(1, 1, n - 1)
                .reshape([b * (n - 1)])
                .select(0, valid_idx);
            let log_probs = burn::tensor::activation::log_softmax(logits_flat, 1);
            let nll_flat = -log_probs
                .gather(1, next_flat.clone().unsqueeze_dim::<2>(1))
                .reshape([total_valid]);
            let pad_keep = next_flat.not_equal_elem(pad_id).float();
            let keep = mask_flat.clamp_min(0.0) * pad_keep;
            let weighted = nll_flat * keep.clone();
            let mut nums = Vec::with_capacity(b);
            let mut dens = Vec::with_capacity(b);
            let mut offset = 0usize;
            for &len in lengths {
                let count = len - 1;
                nums.push(weighted.clone().narrow(0, offset, count).sum());
                dens.push(keep.clone().narrow(0, offset, count).sum().clamp_min(1.0));
                offset += count;
            }
            Tensor::cat(nums, 0) / Tensor::cat(dens, 0)
        };
        let ce = row_ce.clone().mean();
        let loss = match balance_loss {
            Some(aux) => ce + aux.balance.mul_scalar(0.01) + aux.z,
            None => ce,
        };
        Ok(RowsStep { loss, row_ce })
    }
}

impl<B: Backend> HierarchicalGates<B> {
    /// [`Self::balance_loss`] for a right-padded batch: each row's terms over
    /// that row's real tokens alone, averaged over the rows.
    ///
    /// `valid` is `[b, n]`, 1.0 for a real token and 0.0 for padding, and the
    /// gates' `T = b * n` tokens are laid out row-major. Row `r`'s box and
    /// expert Switch terms, box traffic and z-losses are the ones
    /// [`Self::balance_loss`] computes on the gates of that row's real tokens
    /// alone (a batch of one unpadded row), so every term returned is the mean
    /// over rows of those per-row terms, and the gradient of a loss built from
    /// them is the mean of the rows' gradients. Padding contributes nothing:
    /// every per-row mean is weighted by `valid`.
    pub fn balance_loss_rows(
        &self,
        weights: BalanceWeights,
        valid: &Tensor<B, 2>,
    ) -> BalanceBreakdown<B> {
        let [b, n] = valid.dims();
        let device = self.box_gates.device();
        let [_, num_boxes] = self.box_gates.dims();
        let valid = valid.clone().reshape([b, n, 1]);
        // Per-row token counts, `[b, 1, 1]`, clamped like the Switch mass.
        let tokens = valid.clone().sum_dim(1).clamp_min(1e-12);
        let rows3 = |t: Tensor<B, 2>| -> Tensor<B, 3> {
            let width = t.dims()[1];
            t.reshape([b, n, width])
        };

        let box_loss = switch_loss_rows(
            rows3(self.box_probs.clone()),
            onehot_rows(&self.top_box_idx, num_boxes, b, n),
            valid.clone(),
            num_boxes,
        );
        // `[b, 1, K]`: each row's share of traffic per box.
        let traffic = (rows3(self.box_gates.clone()) * valid.clone()).sum_dim(1) / tokens.clone();
        let share = |i: usize| traffic.clone().narrow(2, i, 1).reshape([b]);

        let mut per_box = Vec::with_capacity(num_boxes);
        let mut expert_loss = Tensor::<B, 1>::zeros([b], &device);
        let mut z_loss = router_z_rows(&self.box_logits, &valid, b, n);
        for i in 0..num_boxes {
            let gate = rows3(self.box_gates.clone().narrow(1, i, 1)) * valid.clone();
            let width = self.expert_probs[i].dims()[1];
            let l = switch_loss_rows(
                rows3(self.expert_probs[i].clone()),
                onehot_rows(&self.top_expert_idx[i], width, b, n),
                gate,
                width,
            );
            expert_loss = expert_loss + l.clone() * share(i);
            z_loss = z_loss + router_z_rows(&self.expert_logits[i], &valid, b, n) * share(i);
            per_box.push(l.mean());
        }

        let box_loss = box_loss.mean();
        let expert_loss = expert_loss.mean();
        let z_loss = z_loss.mean();
        let total = box_loss.clone().mul_scalar(weights.box_level as f32)
            + expert_loss.clone().mul_scalar(weights.expert_level as f32);
        BalanceBreakdown {
            box_loss,
            expert_loss,
            per_box,
            z_loss,
            total,
        }
    }
}

/// `[T, 1]` top-1 indices as a `[b, n, E]` one-hot via `scatter` (avoids
/// allocating an `arange` and tiling it to `[T, E]`).
fn onehot_rows<B: Backend>(
    top1: &Tensor<B, 2, Int>,
    num_experts: usize,
    b: usize,
    n: usize,
) -> Tensor<B, 3> {
    let device = top1.device();
    let total = b * n;
    Tensor::<B, 2>::zeros([total, num_experts], &device)
        .scatter(
            1,
            top1.clone(),
            Tensor::<B, 2>::ones([total, 1], &device),
            burn::tensor::IndexingUpdateOp::Add,
        )
        .reshape([b, n, num_experts])
}

/// Each row's Switch loss `E * sum_e f_re p_re`, `[b]`, from `[b, n, E]`
/// probabilities and top-1 one-hots under `[b, n, 1]` token weights: the
/// per-row form of [`crate::moe::switch_loss_parts`] followed by
/// [`crate::moe::switch_loss_from_parts`].
fn switch_loss_rows<B: Backend>(
    probs: Tensor<B, 3>,
    onehot: Tensor<B, 3>,
    weights: Tensor<B, 3>,
    num_experts: usize,
) -> Tensor<B, 1> {
    let b = probs.dims()[0];
    let mass = weights.clone().sum_dim(1).clamp_min(1e-12); // [b, 1, 1]
    let f = (onehot * weights.clone()).sum_dim(1) / mass.clone(); // [b, 1, E]
    let p = (probs * weights).sum_dim(1) / mass; // [b, 1, E]
    (f * p)
        .sum_dim(2)
        .reshape([b])
        .mul_scalar(num_experts as f32)
}

/// Each row's router z-loss, `[b]`: [`crate::moe::router_z_loss`] over the
/// row's real tokens (`valid` is `[b, n, 1]`), zero for a single-column
/// router exactly as there.
fn router_z_rows<B: Backend>(
    logits: &Tensor<B, 2>,
    valid: &Tensor<B, 3>,
    b: usize,
    n: usize,
) -> Tensor<B, 1> {
    let [_, width] = logits.dims();
    if width <= 1 {
        return Tensor::zeros([b], &logits.device());
    }
    let max = logits.clone().max_dim(1); // [T, 1]
    let lse = (logits.clone() - max.clone()).exp().sum_dim(1).log() + max; // [T, 1]
    let tokens = valid.clone().sum_dim(1).clamp_min(1e-12); // [b, 1, 1]
    ((lse.powf_scalar(2.0).reshape([b, n, 1]) * valid.clone()).sum_dim(1) / tokens).reshape([b])
}

/// A four-layer student with six coding boxes of two experts each.
fn config() -> StudentConfig {
    StudentConfig {
        hidden_size: 32,
        num_layers: 4,
        num_heads: 4,
        num_kv_heads: 2,
        context: 32,
        intermediate_size: 16,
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
    }
}

/// `(tokens, mask)` of one trace row of `len` positions: `<bos>`, a prompt,
/// a completion and its closing `<eos>`, the mask set on the completion and
/// the `<eos>` as the trace loader sets it.
fn row(len: usize, prompt: usize, salt: u64) -> (Vec<i64>, Vec<f32>) {
    let mut tokens = vec![i64::from(Special::Bos.id())];
    let mut state = salt.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    while tokens.len() < len - 1 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        tokens.push(i64::from(u8::try_from(state % 251).unwrap_or(0)) + 3);
    }
    tokens.push(i64::from(Special::Eos.id()));
    let mask = (0..len)
        .map(|i| if i >= prompt { 1.0 } else { 0.0 })
        .collect();
    (tokens, mask)
}

/// Every parameter's gradient, flattened, in the model's visiting order
/// (empty for a parameter that received none).
fn gradients(model: &GeometricStudent<Ad>, loss: Tensor<Ad, 1>) -> Vec<Vec<f32>> {
    struct Collect<'a> {
        grads: &'a GradientsParams,
        out: Vec<Vec<f32>>,
    }
    impl ModuleVisitor<Ad> for Collect<'_> {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<Ad, D>>) {
            let values = self
                .grads
                .get::<Inner, D>(param.id)
                .map(|grad| grad.into_data().convert::<f32>().iter::<f32>().collect())
                .unwrap_or_default(); // audit-allow: an absent Option uses its existing default value; this does not discard a Result
            self.out.push(values);
        }
    }
    let grads = GradientsParams::from_grads(loss.backward(), model);
    let mut collect = Collect {
        grads: &grads,
        out: Vec::new(),
    };
    burn::module::Module::visit(model, &mut collect);
    collect.out
}

/// `a.max(b)`, except that a NaN in either is kept (a NaN residual must fail).
fn worst(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.max(b)
    }
}

fn scalar(tensor: Tensor<Ad, 1>) -> f64 {
    f64::from(tensor.into_scalar())
}

/// Largest absolute difference between two gradient lists, and the
/// largest absolute entry of the first (a parameter missing from one side
/// counts as zeros).
fn gradient_gap(want: &[Vec<f32>], got: &[Vec<f32>]) -> (f64, f64) {
    let mut largest = 0.0f64;
    let mut gap = 0.0f64;
    for (w, g) in want.iter().zip(got) {
        for i in 0..w.len().max(g.len()) {
            let x = f64::from(w.get(i).copied().unwrap_or(0.0));
            let y = f64::from(g.get(i).copied().unwrap_or(0.0));
            largest = worst(largest, x.abs());
            gap = worst(gap, (x - y).abs());
        }
    }
    (gap, largest)
}

/// The residuals of the module docs' claims and their controls.
#[derive(Debug)]
pub(crate) struct Residuals {
    /// Each row's CE in the batch against the row alone (relative).
    pub(crate) row_ce: f64,
    /// The batch loss against the mean of the batch-1 losses (relative).
    pub(crate) loss: f64,
    /// The token-weighted padded objective against that mean (absolute).
    pub(crate) loss_control: f64,
    /// The batch gradient against the mean of the batch-1 gradients, over
    /// the largest entry.
    pub(crate) gradient: f64,
    /// The token-weighted padded objective's gradient against that mean,
    /// over the largest entry.
    pub(crate) gradient_control: f64,
    /// Loss and row CEs of the same batch padded with `<pad>` and padded
    /// with byte tokens (absolute).
    pub(crate) padding_forward: f64,
    /// Their gradients, over the largest entry.
    pub(crate) padding_gradient: f64,
    /// A real token changed instead: `(forward, gradient)`, the controls.
    pub(crate) content_control: (f64, f64),
    /// One unpadded row, batched objective against batch-1 (relative).
    pub(crate) one_row: f64,
    /// `balance_loss_rows` against the mean of the per-row breakdowns.
    pub(crate) balance_rows: f64,
}

/// The residuals of the module docs' claims, on a seeded student.
pub(crate) fn residuals() -> Result<Residuals> {
    let device = Default::default();
    let config = config();
    Ad::seed(&device, 11);
    let model = GeometricStudent::<Ad>::new(&config, &device)?;
    let shapes = [(7usize, 3usize), (12, 5), (16, 9)];
    let width = shapes.iter().map(|(len, _)| *len).max().unwrap_or(0);
    let rows: Vec<(Vec<i64>, Vec<f32>)> = shapes
        .iter()
        .zip(1u64..)
        .map(|(&(len, prompt), salt)| row(len, prompt, salt))
        .collect();

    // Each row alone: the batch-1 step's loss, CE and gradient.
    let mut single_ce = Vec::new();
    let mut single_loss = Vec::new();
    let mut mean_grads: Vec<Vec<f32>> = Vec::new();
    let scale = 1.0 / shapes.len() as f32; // audit-allow: three rows
    for (tokens, mask) in &rows {
        let len = tokens.len();
        let input = Tensor::<Ad, 1, Int>::from_ints(tokens.as_slice(), &device).reshape([1, len]);
        let keep = Tensor::<Ad, 1>::from_floats(mask.as_slice(), &device).reshape([1, len]);
        let step = model.specialist_step_boxes(input, keep, &[None], 0.0)?;
        single_ce.push(f64::from(step.completion_ce));
        single_loss.push(scalar(step.loss.clone()));
        let grads = gradients(&model, step.loss);
        if mean_grads.is_empty() {
            mean_grads = grads.iter().map(|g| vec![0.0; g.len()]).collect();
        }
        for (acc, grad) in mean_grads.iter_mut().zip(&grads) {
            if acc.is_empty() && !grad.is_empty() {
                *acc = vec![0.0; grad.len()];
            }
            for (a, g) in acc.iter_mut().zip(grad) {
                *a += g * scale;
            }
        }
    }

    // The padded batch, its padding filled with `fill` (`<pad>`, or bytes),
    // and `real` added to the first row's first completion token.
    let b = rows.len();
    let lengths: Vec<usize> = rows.iter().map(|(tokens, _)| tokens.len()).collect();
    let batch_of = |fill: i64, real: i64| -> Result<(f64, Vec<f32>, Vec<Vec<f32>>)> {
        let mut ids = Vec::new();
        let mut masks = Vec::new();
        for (r, (tokens, mask)) in rows.iter().enumerate() {
            let start = ids.len();
            ids.extend_from_slice(tokens);
            if r == 0 {
                let first = mask.iter().position(|&m| m > 0.0).unwrap_or(1);
                ids[start + first] = (ids[start + first] + real).rem_euclid(256);
            }
            ids.extend(std::iter::repeat_n(fill, width - tokens.len()));
            masks.extend_from_slice(mask);
            masks.extend(std::iter::repeat_n(0.0f32, width - mask.len()));
        }
        let input = Tensor::<Ad, 1, Int>::from_ints(ids.as_slice(), &device).reshape([b, width]);
        let keep = Tensor::<Ad, 1>::from_floats(masks.as_slice(), &device).reshape([b, width]);
        let step = model.specialist_step_rows(input, keep, &lengths)?;
        let row_ce = step
            .row_ce
            .into_data()
            .convert::<f32>()
            .iter::<f32>()
            .collect();
        Ok((
            scalar(step.loss.clone()),
            row_ce,
            gradients(&model, step.loss),
        ))
    };
    let pad = i64::from(Special::Pad.id());
    let (batch_loss, row_ce, batch_grads) = batch_of(pad, 0)?;
    let ce = row_ce
        .iter()
        .zip(&single_ce)
        .map(|(&got, &want)| (f64::from(got) - want).abs() / want.abs().max(1.0))
        .fold(0.0, worst);
    let mean_loss = single_loss.iter().sum::<f64>() / b as f64; // audit-allow: three rows
    let loss = (batch_loss - mean_loss).abs() / mean_loss.abs().max(1.0);
    let (gap, largest) = gradient_gap(&mean_grads, &batch_grads);
    let gradient = if largest > 0.0 {
        gap / largest
    } else {
        f64::INFINITY
    };

    // Padding content: bytes instead of `<pad>` must change no forward bit
    // and leave the gradients equal to rounding.
    let (_, batch_largest) = gradient_gap(&batch_grads, &batch_grads);
    let inert = |other: &(f64, Vec<f32>, Vec<Vec<f32>>)| -> (f64, f64) {
        let ce = row_ce
            .iter()
            .zip(&other.1)
            .map(|(a, b)| f64::from((a - b).abs()))
            .fold(0.0, worst);
        let (grad, _) = gradient_gap(&batch_grads, &other.2);
        let relative = if batch_largest > 0.0 {
            grad / batch_largest
        } else {
            f64::INFINITY
        };
        (worst((batch_loss - other.0).abs(), ce), relative)
    };
    let (padding_forward, padding_gradient) = inert(&batch_of(i64::from(b'q'), 0)?);
    let content_control = inert(&batch_of(pad, 1)?);

    // Control: the historical objective on the padded batch weights tokens,
    // not rows, and routes the padding.
    let mut ids = Vec::new();
    let mut masks = Vec::new();
    for (tokens, mask) in &rows {
        ids.extend_from_slice(tokens);
        ids.extend(std::iter::repeat_n(pad, width - tokens.len()));
        masks.extend_from_slice(mask);
        masks.extend(std::iter::repeat_n(0.0f32, width - mask.len()));
    }
    let naive = model.specialist_step_boxes(
        Tensor::<Ad, 1, Int>::from_ints(ids.as_slice(), &device).reshape([b, width]),
        Tensor::<Ad, 1>::from_floats(masks.as_slice(), &device).reshape([b, width]),
        &vec![None; b],
        0.0,
    )?;
    let loss_control = (scalar(naive.loss.clone()) - mean_loss).abs();
    let (naive_gap, _) = gradient_gap(&mean_grads, &gradients(&model, naive.loss));
    let gradient_control = if largest > 0.0 {
        naive_gap / largest
    } else {
        f64::INFINITY
    };

    // One unpadded row through the batched objective.
    let (tokens, mask) = rows.last().context("no rows")?;
    let len = tokens.len();
    let one = model.specialist_step_rows(
        Tensor::<Ad, 1, Int>::from_ints(tokens.as_slice(), &device).reshape([1, len]),
        Tensor::<Ad, 1>::from_floats(mask.as_slice(), &device).reshape([1, len]),
        &[len],
    )?;
    let last = single_loss.last().copied().context("no rows")?;
    let one_row = (scalar(one.loss) - last).abs() / last.abs().max(1.0);
    Ok(Residuals {
        row_ce: ce,
        loss,
        loss_control,
        gradient,
        gradient_control,
        padding_forward,
        padding_gradient,
        content_control,
        one_row,
        balance_rows: balance_residual::<Ad>(&device)?,
    })
}

/// Deterministic pseudo-random values in `[0, 1)` from an LCG, as the
/// row generator above uses its own stream.
fn lcg(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*state >> 40) as f32) / (1u64 << 24) as f32 // audit-allow: a 24-bit draw is exact in f32
}

/// The largest gap between `balance_loss_rows` on a padded batch of
/// synthetic gates and the mean of `balance_loss` over each row's real
/// tokens alone (absolute, over box, expert, z and total).
fn balance_residual<B: Backend<FloatElem = f32>>(device: &B::Device) -> Result<f64> {
    let (b, n, boxes, experts) = (3usize, 9usize, 3usize, 2usize);
    let lengths = [5usize, 9, 7];
    let t = b * n;
    let mut state = 0x853c_49e6_8a2b_0001u64;
    // Positive draws, normalized per token row into a distribution.
    let probs = |width: usize, state: &mut u64| -> Vec<f32> {
        let mut out = Vec::with_capacity(t * width);
        for _ in 0..t {
            let mut row = Vec::with_capacity(width);
            let mut sum = 0.0f32;
            for _ in 0..width {
                let v = lcg(state) + 0.05;
                row.push(v);
                sum += v;
            }
            out.extend(row.into_iter().map(|v| v / sum));
        }
        out
    };
    let top1 = |values: &[f32], width: usize| -> Vec<i64> {
        values
            .chunks(width)
            .map(|row| {
                row.iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| a.total_cmp(b))
                    .map(|(i, _)| i as i64)
                    .unwrap_or(0)
            })
            .collect()
    };
    let box_probs = probs(boxes, &mut state);
    let box_logits: Vec<f32> = (0..t * boxes)
        .map(|_| lcg(&mut state) * 4.0 - 2.0)
        .collect();
    let expert_probs: Vec<Vec<f32>> = (0..boxes).map(|_| probs(experts, &mut state)).collect();
    let expert_logits: Vec<Vec<f32>> = (0..boxes)
        .map(|_| {
            (0..t * experts)
                .map(|_| lcg(&mut state) * 4.0 - 2.0)
                .collect()
        })
        .collect();
    let from2 = |values: &[f32], width: usize| {
        Tensor::<B, 1>::from_floats(values, device).reshape([t, width])
    };
    let gates = HierarchicalGates::<B> {
        box_gates: from2(&box_probs, boxes),
        box_probs: from2(&box_probs, boxes),
        box_logits: from2(&box_logits, boxes),
        top_box_idx: Tensor::<B, 1, Int>::from_ints(top1(&box_probs, boxes).as_slice(), device)
            .reshape([t, 1]),
        expert_gates: expert_probs.iter().map(|p| from2(p, experts)).collect(),
        expert_probs: expert_probs.iter().map(|p| from2(p, experts)).collect(),
        expert_logits: expert_logits.iter().map(|p| from2(p, experts)).collect(),
        top_expert_idx: expert_probs
            .iter()
            .map(|p| {
                Tensor::<B, 1, Int>::from_ints(top1(p, experts).as_slice(), device).reshape([t, 1])
            })
            .collect(),
    };
    let mut valid = Vec::with_capacity(b * n);
    for &len in &lengths {
        valid.extend((0..n).map(|i| if i < len { 1.0 } else { 0.0 }));
    }
    let valid = Tensor::<B, 1>::from_floats(valid.as_slice(), device).reshape([b, n]);
    let weights = BalanceWeights::default();
    let got = gates.balance_loss_rows(weights, &valid);
    let terms = |breakdown: &BalanceBreakdown<B>| -> [f64; 4] {
        [
            f64::from(breakdown.box_loss.clone().into_scalar()),
            f64::from(breakdown.expert_loss.clone().into_scalar()),
            f64::from(breakdown.z_loss.clone().into_scalar()),
            f64::from(breakdown.total.clone().into_scalar()),
        ]
    };
    let got = terms(&got);
    let mut want = [0.0f64; 4];
    for (r, &len) in lengths.iter().enumerate() {
        let slice = |tensor: &Tensor<B, 2>| tensor.clone().narrow(0, r * n, len);
        let slice_int = |tensor: &Tensor<B, 2, Int>| tensor.clone().narrow(0, r * n, len);
        let row_gates = HierarchicalGates::<B> {
            box_gates: slice(&gates.box_gates),
            box_probs: slice(&gates.box_probs),
            box_logits: slice(&gates.box_logits),
            top_box_idx: slice_int(&gates.top_box_idx),
            expert_gates: gates.expert_gates.iter().map(slice).collect(),
            expert_probs: gates.expert_probs.iter().map(slice).collect(),
            expert_logits: gates.expert_logits.iter().map(slice).collect(),
            top_expert_idx: gates.top_expert_idx.iter().map(slice_int).collect(),
        };
        let per_row = terms(&row_gates.balance_loss(weights));
        for (acc, value) in want.iter_mut().zip(per_row) {
            *acc += value / b as f64; // audit-allow: three rows
        }
    }
    Ok(got
        .iter()
        .zip(want)
        .map(|(g, w)| (g - w).abs())
        .fold(0.0, worst))
}

/// Verify fast geometric-pass controls (skipped RefineTrace syncs, cached
/// Lipschitz `eta`, and frozen zero-readout bypass) and frozen Layer-0 inner
/// prefix splitting against the full `specialist_step_boxes` path, both
/// forward losses and autodiff gradients.
fn fast_path_residuals() -> Result<(f64, f64)> {
    use burn::module::AutodiffModule;
    use burn_nn::{Initializer, LinearConfig};
    let device = Default::default();
    let cfg = config();
    Ad::seed(&device, 29);
    let mut model = GeometricStudent::<Ad>::new(&cfg, &device)?;
    let plan = crate::modules::ExpertTrainingPlan::new(
        &model,
        &crate::modules::ModuleId::parse("coding/rust")?,
    )?;
    let trainable = plan.trainable();
    model = trainable.freeze(model);

    let (toks, msk) = row(14, 5, 17);
    let input = Tensor::<Ad, 1, Int>::from_ints(toks.as_slice(), &device).reshape([1, 14]);
    let keep = Tensor::<Ad, 1>::from_floats(msk.as_slice(), &device).reshape([1, 14]);

    // 1a. Frozen zero-readout geometric bypass (`stream_is_noop() && readout_is_frozen()`).
    let ref_zero = model.specialist_step_boxes(input.clone(), keep.clone(), &[None], 0.0)?;
    let fast_zero = model.specialist_step_boxes_with(
        input.clone(),
        keep.clone(),
        &[None],
        0.0,
        None,
        FastStepOptions {
            sparse_dispatch: false,
            skip_refine_trace: true,
            skip_frozen_noop_geom: true,
            cached_geom_eta: Some(model.geom_step_size()),
        },
    )?;
    let mut geom_err = (scalar(ref_zero.loss.clone()) - scalar(fast_zero.loss.clone())).abs();
    let (g_gap_z, _) = gradient_gap(
        &gradients(&model, ref_zero.loss),
        &gradients(&model, fast_zero.loss),
    );
    geom_err = worst(geom_err, g_gap_z);

    // 1b. Active non-zero geometric readout (still frozen metric) with
    //     `skip_refine_trace + cached_geom_eta`.
    let active_readout = LinearConfig::new(cfg.geom_dim, cfg.hidden_size)
        .with_initializer(Initializer::Normal {
            mean: 0.0,
            std: 0.1,
        })
        .init(&device);
    model.set_geom_readout(active_readout);
    model = trainable.freeze(model);
    let ref_act = model.specialist_step_boxes(input.clone(), keep.clone(), &[None], 0.0)?;
    let fast_act = model.specialist_step_boxes_with(
        input.clone(),
        keep.clone(),
        &[None],
        0.0,
        None,
        FastStepOptions {
            sparse_dispatch: false,
            skip_refine_trace: true,
            skip_frozen_noop_geom: true,
            cached_geom_eta: Some(model.geom_step_size()),
        },
    )?;
    geom_err = worst(
        geom_err,
        (scalar(ref_act.loss.clone()) - scalar(fast_act.loss.clone())).abs(),
    );
    let (g_gap_a, _) = gradient_gap(
        &gradients(&model, ref_act.loss),
        &gradients(&model, fast_act.loss),
    );
    geom_err = worst(geom_err, g_gap_a);

    // 2. Frozen Layer-0 inner-backend prefix split vs. full forward on expert
    //    training gradients.
    let upto = model
        .first_mosme_layer()
        .context("expected a hierarchical MoSME layer in student config")?;
    ensure!(
        upto > 0,
        "expected frozen base layers before first MoSME layer"
    );
    let inner_tokens =
        Tensor::<Inner, 1, Int>::from_ints(toks.as_slice(), &device).reshape([1, 14]);
    let prefix_inner = model.valid().prefix_hidden(inner_tokens, upto)?;
    let prefix_ad = Tensor::<Ad, 3>::from_inner(prefix_inner);
    let ref_full = model.specialist_step_boxes(input.clone(), keep.clone(), &[None], 0.0)?;
    let split = model.specialist_step_boxes_with(
        input,
        keep,
        &[None],
        0.0,
        Some((upto, prefix_ad)),
        FastStepOptions {
            sparse_dispatch: false,
            skip_refine_trace: true,
            skip_frozen_noop_geom: true,
            cached_geom_eta: Some(model.geom_step_size()),
        },
    )?;
    let mut prefix_err = (scalar(ref_full.loss.clone()) - scalar(split.loss.clone())).abs();
    let (g_gap_p, _) = gradient_gap(
        &gradients(&model, ref_full.loss),
        &gradients(&model, split.loss),
    );
    prefix_err = worst(prefix_err, g_gap_p);
    Ok((geom_err, prefix_err))
}

/// Verify `scatter`-based [`onehot_rows`] matches the historical
/// `arange().repeat_dim` broadcast bit-for-bit, and that packing valid
/// positions before `lm_head` + `log_softmax` matches the full-logits CE loss,
/// row CEs, and gradients on a padded batch.
fn wave1_batchrows_residuals() -> Result<(f64, f64)> {
    let device = Default::default();
    let (b, n, experts) = (3usize, 5usize, 4usize);
    let idx: Vec<i64> = (0..b * n).map(|i| (i % experts) as i64).collect();
    let top1 = Tensor::<Inner, 1, Int>::from_ints(idx.as_slice(), &device).reshape([b * n, 1]);
    let got_oh = onehot_rows(&top1, experts, b, n);
    let ref_ids = Tensor::<Inner, 1, Int>::arange(0..experts as i64, &device)
        .reshape([1, experts])
        .repeat_dim(0, b * n);
    let want_oh = top1.equal(ref_ids).float().reshape([b, n, experts]);
    let onehot_err = f64::from((got_oh - want_oh).abs().max().into_scalar());

    Ad::seed(&device, 19);
    let model = GeometricStudent::<Ad>::new(&config(), &device)?;
    let shapes = [(7usize, 3usize), (12, 5), (16, 9)];
    let width = 16usize;
    let lengths: Vec<usize> = shapes.iter().map(|&(len, _)| len).collect();
    let mut ids = Vec::new();
    let mut masks = Vec::new();
    let mut valid_data = Vec::new();
    let pad = i64::from(Special::Pad.id());
    for (salt, &(len, prompt)) in (1u64..).zip(&shapes) {
        let (tokens, mask) = row(len, prompt, salt);
        ids.extend_from_slice(&tokens);
        ids.extend(std::iter::repeat_n(pad, width - len));
        masks.extend_from_slice(&mask);
        masks.extend(std::iter::repeat_n(0.0f32, width - len));
        valid_data.extend(std::iter::repeat_n(1.0f32, len));
        valid_data.extend(std::iter::repeat_n(0.0f32, width - len));
    }
    let input = Tensor::<Ad, 1, Int>::from_ints(ids.as_slice(), &device).reshape([b, width]);
    let keep = Tensor::<Ad, 1>::from_floats(masks.as_slice(), &device).reshape([b, width]);
    let valid = Tensor::<Ad, 1>::from_floats(valid_data.as_slice(), &device).reshape([b, width]);

    let fast = model.specialist_step_rows(input.clone(), keep.clone(), &lengths)?;
    let fast_loss = scalar(fast.loss.clone());
    let fast_ce: Vec<f32> = fast
        .row_ce
        .into_data()
        .convert::<f32>()
        .iter::<f32>()
        .collect();
    let fast_grads = gradients(&model, fast.loss);

    let (trunk_hidden, balance_loss) = model.trunk().forward_hidden_with_options(
        Some(input.clone()),
        0,
        None,
        Some(valid.clone()),
        true,
    )?;
    let (hidden, _, _) = model.geometric_pass_with(
        &trunk_hidden,
        GeomPassOptions {
            refine_override: None,
            compute_trace: false,
            skip_if_frozen_noop: true,
            cached_eta: None,
        },
    )?;
    let logits = model.trunk().logits_from_hidden(hidden);
    let logits_next = logits.narrow(1, 0, width - 1);
    let next_tokens = input.narrow(1, 1, width - 1);
    let log_probs = burn::tensor::activation::log_softmax(logits_next, 2);
    let nll = -log_probs
        .gather(2, next_tokens.clone().unsqueeze_dim::<3>(2))
        .reshape([b, width - 1]);
    let pad_t = Tensor::<Ad, 2, Int>::full([b, width - 1], pad, &device);
    let pad_keep = next_tokens.equal(pad_t).bool_not().float();
    let ref_keep =
        keep.narrow(1, 1, width - 1).clamp_min(0.0) * pad_keep * valid.narrow(1, 1, width - 1);
    let ref_ce_t = (nll * ref_keep.clone()).sum_dim(1).reshape([b])
        / ref_keep.sum_dim(1).reshape([b]).clamp_min(1.0);
    let ref_ce_loss = ref_ce_t.clone().mean();
    let ref_loss_t = match balance_loss {
        Some(aux) => ref_ce_loss + aux.balance.mul_scalar(0.01) + aux.z,
        None => ref_ce_loss,
    };
    let ref_loss = scalar(ref_loss_t.clone());
    let ref_ce: Vec<f32> = ref_ce_t
        .into_data()
        .convert::<f32>()
        .iter::<f32>()
        .collect();
    let ref_grads = gradients(&model, ref_loss_t);

    let ce_err = fast_ce
        .iter()
        .zip(&ref_ce)
        .map(|(a, b)| f64::from((a - b).abs()))
        .fold(0.0, worst);
    let (grad_err, _) = gradient_gap(&ref_grads, &fast_grads);
    let sliced_err = worst(worst((fast_loss - ref_loss).abs(), ce_err), grad_err);
    Ok((onehot_err, sliced_err))
}

/// The certificates of the module docs.
pub fn certificate_checks() -> Result<Vec<Certificate>> {
    let cert =
        |name: &'static str, theorem: &'static str, residual: f64, tolerance: f64| Certificate {
            group: "student",
            name,
            theorem,
            residual,
            tolerance,
        };
    let r = residuals()?;
    let (fast_geom_err, prefix_split_err) = fast_path_residuals()?;
    let (onehot_err, sliced_err) = wave1_batchrows_residuals()?;
    // Each control must separate, or its claim would pass vacuously.
    let separated = |residual: f64, control: f64, floor: f64| {
        if control > floor {
            residual
        } else {
            f64::INFINITY
        }
    };
    Ok(vec![
        cert(
            "padded_rows_keep_each_rows_ce",
            "Inside a right-padded batch of three rows (lengths 7, 12, 16), each row's completion \
             CE equals that row's batch-1 CE alone (relative, f32 summation order).",
            r.row_ce,
            1e-5,
        ),
        cert(
            "padding_content_does_not_reach_the_loss",
            "Filling the padding with byte tokens instead of <pad> changes no bit of the batch \
             loss or the row CEs: no real position or routing term reads the padding (control: \
             changing one real token changes them).",
            separated(r.padding_forward, r.content_control.0, 0.0),
            0.0,
        ),
        cert(
            "padding_content_does_not_reach_the_gradient",
            "With the padding filled with byte tokens instead of <pad>, every parameter gradient \
             is unchanged up to the CPU backend's approximate SIMD reciprocal in the backward of \
             each division (1.5 * 2^-12 relative per element; which elements take it depends on \
             buffer alignment, which only the trainer's SimdAlignedAllocator fixes); largest \
             deviation over the largest entry, measured 1e-7..3e-6 on the GPU branch and 0 here (each \
             row is evaluated on its unpadded slice, so the padding is never read). Control: \
             changing one real token moves it by more than 1e-2.",
            separated(r.padding_gradient, r.content_control.1, 1e-2),
            1e-3,
        ),
        cert(
            "padded_rows_match_the_row_mean",
            "The padded-batch loss equals the mean of the rows' batch-1 losses (CE + 0.01 MoSME \
             balance + z over six live boxes; relative, f32 order); control: the token-weighted \
             objective over the padded batch, padding routed, differs by more than 1e-4.",
            separated(r.loss, r.loss_control, 1e-4),
            1e-5,
        ),
        cert(
            "padded_rows_gradient_is_the_row_mean",
            "The padded-batch gradient equals the mean of the three rows' batch-1 gradients over \
             every parameter, up to f32 summation order and the CPU backend's approximate SIMD \
             reciprocal in division backwards (1.5 * 2^-12 relative per element; largest \
             deviation over the largest entry, measured 8e-5 on the GPU branch); control: the \
             token-weighted padded objective's gradient deviates by more than 1e-2.",
            separated(r.gradient, r.gradient_control, 1e-2),
            1e-3,
        ),
        cert(
            "one_row_is_the_batch_one_step",
            "specialist_step_rows on one unpadded row equals specialist_step_boxes' loss on it \
             (relative, f32 order).",
            r.one_row,
            1e-6,
        ),
        cert(
            "balance_rows_match_the_row_mean",
            "balance_loss_rows on a right-padded batch of synthetic hierarchical gates (3 boxes of \
             2 experts, row lengths 5/9/7 in width 9) equals the mean over rows of balance_loss \
             on each row's real tokens alone, box, expert, z and total (absolute, f32 summation \
             order).",
            r.balance_rows,
            1e-5,
        ),
        cert(
            "fast_geometric_pass_matches_full_forward_and_grads",
            "Skipping unused RefineTrace syncs, reusing cached Lipschitz eta, and bypassing a \
             frozen zero-readout geometric stream all reproduce the full specialist step's loss \
             and parameter gradients bit-for-bit.",
            fast_geom_err,
            0.0,
        ),
        cert(
            "prefix_split_matches_full_expert_gradients",
            "Evaluating frozen base layers 0..first_mosme_layer on the inner non-autodiff backend \
             and feeding the resulting hidden state into layers first_mosme_layer.. reproduces \
             the full forward pass's loss and every trainable expert gradient bit-for-bit.",
            prefix_split_err,
            0.0,
        ),
        cert(
            "onehot_scatter_matches_broadcast",
            "Constructing [b, n, E] router one-hots with scatter matches the historical \
             arange().repeat_dim broadcast bit-for-bit.",
            onehot_err,
            0.0,
        ),
        cert(
            "sliced_logits_match_full_logits_and_grads",
            "Packing only real positions 0..lengths[r]-1 before lm_head and log_softmax in \
             specialist_step_rows reproduces the full-[b, n] logits loss, per-row CEs, and \
             parameter gradients.",
            sliced_err,
            1e-5,
        ),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_padded_row_certificates_pass() -> Result<()> {
        println!("{:?}", residuals()?);
        for certificate in certificate_checks()? {
            println!(
                "student/{}: residual {:e} (tolerance {:e})",
                certificate.name, certificate.residual, certificate.tolerance
            );
            assert!(
                certificate.passed(),
                "{}: residual {} > {}",
                certificate.name,
                certificate.residual,
                certificate.tolerance
            );
        }
        Ok(())
    }

    #[test]
    fn test_specialist_step_rows_refuses_bad_lengths() -> Result<()> {
        let device = Default::default();
        Ad::seed(&device, 11);
        let model = GeometricStudent::<Ad>::new(&config(), &device)?;
        let tokens = Tensor::<Ad, 1, Int>::from_ints([3i64, 4, 5, 6, 7, 8].as_slice(), &device)
            .reshape([2, 3]);
        let mask =
            Tensor::<Ad, 1>::from_floats([0.0f32, 1.0, 1.0, 0.0, 1.0, 1.0].as_slice(), &device)
                .reshape([2, 3]);
        let err = model
            .specialist_step_rows(tokens, mask, &[3])
            .err()
            .context("one length for two rows must be refused")?;
        assert!(err.to_string().contains("lengths holds"), "{err}");
        Ok(())
    }
}
