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
//! - a one-row "batch" is the batch-1 objective.
//!
//! Apart from the padding's absence from the loss (exact, tolerance 0), the
//! residuals are float summation order only (the batch reduces over more
//! terms in a different order), so those tolerances are f32 rounding, not 0.

use anyhow::{Context, Result};
use burn::{
    module::{ModuleVisitor, Param},
    tensor::{backend::Backend, Int, Tensor},
};
use burn_autodiff::Autodiff;
use burn_ndarray::NdArray;
use burn_optim::GradientsParams;

use crate::{
    student::{GeometricStudent, StudentConfig},
    tokenizer::Special,
    verify::Certificate,
};

type Inner = NdArray<f32>;
type Ad = Autodiff<Inner>;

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
                .unwrap_or_default();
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
    })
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
             deviation over the largest entry, measured 1e-7..3e-6. Control: changing one real \
             token moves it by more than 1e-2.",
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
             deviation over the largest entry, measured 8e-5); control: the token-weighted \
             padded objective's gradient deviates by more than 1e-2.",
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
}
