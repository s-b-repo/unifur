//! Sparse projected cross-entropy with bounded vocabulary-logit storage.

use anyhow::{ensure, Context as _, Result};
use burn::nn::Linear;
use burn::tensor::activation::log_softmax;
use burn::tensor::{backend::Backend, IndexingUpdateOp, Int, Tensor};

pub(super) struct ProjectedLoss<B: Backend> {
    pub(super) loss: Tensor<B, 1>,
    pub(super) nll: Tensor<B, 2>,
    pub(super) correct: Tensor<B, 1, Int>,
}

/// Compute CE and its first derivative in bounded row chunks. The vocabulary
/// tensors are detached. Autodiff only sees the resulting hidden and parameter
/// derivatives carried by zero-valued linear terms.
pub(super) fn cross_entropy<B: Backend>(
    hidden: Tensor<B, 3>,
    projection: &Linear<B>,
    labels: Tensor<B, 2, Int>,
    weights: Option<&Tensor<B, 2>>,
    chunk_rows: usize,
) -> Result<ProjectedLoss<B>> {
    affine_cross_entropy(
        hidden,
        (
            projection.weight.val(),
            projection.bias.as_ref().map(|bias| bias.val()),
        ),
        labels,
        weights,
        chunk_rows,
        false,
    )
}

pub(super) fn affine_cross_entropy<B: Backend>(
    hidden: Tensor<B, 3>,
    projection: (Tensor<B, 2>, Option<Tensor<B, 1>>),
    labels: Tensor<B, 2, Int>,
    weights: Option<&Tensor<B, 2>>,
    chunk_rows: usize,
    per_answer: bool,
) -> Result<ProjectedLoss<B>> {
    let [batch, len, width] = hidden.dims();
    ensure!(
        batch > 0 && len > 0 && chunk_rows > 0 && labels.dims() == [batch, len],
        "invalid projected cross-entropy shape or chunk size"
    );
    let device = hidden.device();
    let count = batch * len;
    let x = hidden.reshape([count, width]);
    let (kernel, bias) = projection;
    let [in_features, vocab] = kernel.dims();
    ensure!(
        width == in_features && vocab >= 1,
        "projection does not match hidden width {width}"
    );
    let features = x.clone().detach();
    let fixed_kernel = kernel.clone().detach();
    let fixed_bias = bias.clone().map(Tensor::detach);
    let indices = labels.reshape([count, 1]);
    let scales = match weights {
        Some(values) => {
            ensure!(
                values.dims() == [batch, len],
                "projection weights must match target positions"
            );
            let weights = values.clone().detach();
            if per_answer {
                (weights.clone() / weights.sum_dim(1).clamp_min(f32::MIN_POSITIVE))
                    .div_scalar(batch as f64)
                    .reshape([count, 1])
            } else {
                let normalizer = weights
                    .clone()
                    .sum()
                    .clamp_min(f32::MIN_POSITIVE)
                    .reshape([1, 1]);
                (weights / normalizer).reshape([count, 1])
            }
        }
        None => Tensor::full([count, 1], 1.0 / count as f64, &device),
    };
    let mut nll = Vec::with_capacity(count.div_ceil(chunk_rows));
    let mut dx = Vec::with_capacity(nll.capacity());
    let mut dw = Tensor::zeros([width, vocab], &device);
    let mut db = bias.as_ref().map(|_| Tensor::zeros([vocab], &device));
    let mut correct = Tensor::zeros([1], &device);
    for start in (0..count).step_by(chunk_rows) {
        let end = start.saturating_add(chunk_rows).min(count);
        let rows = features.clone().slice([start..end, 0..width]);
        let labels = indices.clone().slice([start..end, 0..1]);
        let mut logits = rows.clone().matmul(fixed_kernel.clone());
        if let Some(bias) = &fixed_bias {
            logits = logits + bias.clone().unsqueeze_dim::<2>(0);
        }
        correct = correct + logits.clone().argmax(1).equal(labels.clone()).int().sum();
        let logp = log_softmax(logits, 1);
        nll.push(logp.clone().gather(1, labels.clone()).neg());
        let residual = logp.exp().scatter(
            1,
            labels,
            Tensor::full([end - start, 1], -1.0, &device),
            IndexingUpdateOp::Add,
        ) * scales.clone().slice([start..end, 0..1]);
        dx.push(residual.clone().matmul(fixed_kernel.clone().transpose()));
        dw = dw + rows.transpose().matmul(residual.clone());
        if let Some(current) = &mut db {
            *current = current.clone() + residual.sum_dim(0).reshape([vocab]);
        }
    }
    let losses = Tensor::cat(nll, 0);
    let input_delta = x - features;
    let kernel_delta = kernel - fixed_kernel;
    let mut loss = (losses.clone() * scales).sum()
        + (input_delta * Tensor::cat(dx, 0)).sum()
        + (kernel_delta * dw).sum();
    if let (Some(bias), Some(fixed), Some(derivative)) = (bias, fixed_bias, db) {
        loss = loss + ((bias - fixed) * derivative).sum();
    }
    Ok(ProjectedLoss {
        loss,
        nll: losses.reshape([batch, len]),
        correct,
    })
}

pub(crate) fn certificates() -> Result<Vec<crate::verify::Certificate>> {
    type B = burn::backend::Autodiff<burn::backend::NdArray<f32>>;
    use burn::nn::LinearConfig;
    let device = Default::default();
    let projection = LinearConfig::new(3, 5).init(&device);
    let x = Tensor::<B, 3>::from_floats(
        [
            [[1., 2., -1.], [0., -1., 2.], [3., -2., 1.]],
            [[-1., -3., 1.], [0., 2., 1.], [-1., 0., 2.]],
        ],
        &device,
    )
    .require_grad();
    let y = Tensor::<B, 2, Int>::from_ints([[2, 0, 4], [3, 1, 2]], &device);
    let weights = Tensor::<B, 2>::from_floats([[1., 0.1, 0.], [1., 1., 0.5]], &device);
    let gradient = |loss: Tensor<B, 1>| -> Result<Vec<f32>> {
        let value = loss.clone().into_scalar();
        let grads = loss.backward();
        let gx = x
            .grad(&grads)
            .context("projected loss lacks input gradient")?;
        let dw = projection
            .weight
            .val()
            .grad(&grads)
            .context("projected loss lacks kernel gradient")?;
        let db = projection
            .bias
            .as_ref()
            .context("certificate requires a bias")?
            .val()
            .grad(&grads)
            .context("projected loss lacks bias gradient")?;
        Ok([value]
            .into_iter()
            .chain(gx.into_data().iter::<f32>())
            .chain(dw.into_data().iter::<f32>())
            .chain(db.into_data().iter::<f32>())
            .collect())
    };
    let dense = log_softmax(projection.forward(x.clone()), 2)
        .gather(2, y.clone().unsqueeze_dim::<3>(2))
        .neg()
        .reshape([2, 3]);
    let expected = gradient((dense * weights.clone()).sum() / weights.clone().sum())?;
    let mut residual = 0.0f32;
    for size in [1, 4, 8] {
        let computed =
            gradient(cross_entropy(x.clone(), &projection, y.clone(), Some(&weights), size)?.loss)?;
        for (actual, expected) in computed.into_iter().zip(&expected) {
            residual = residual.max((actual - expected).abs());
        }
    }
    Ok(vec![crate::verify::Certificate {group: "ncm", name: "chunked_projection_matches_dense_value_and_gradients",
        theorem: "Bounded-row sparse cross-entropy matches the dense loss and its hidden, kernel and bias derivatives.",
        residual: f64::from(residual), tolerance: 1e-5}])
}
