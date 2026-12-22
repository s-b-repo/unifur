//! Block-wise denoising classifier, ported from `ViTDBlockModel`.
//!
//! The class label embedding plays the role of the "clean data": during
//! training we noise it with per-sample sigmas sampled inside one block's
//! window and train the corresponding transformer block to recover it
//! (cross-entropy against the label, weighted by the EDM loss weighting).
//! At inference the latent embedding is integrated from pure noise down to
//! the smallest sigma with Euler steps across blocks.

use crate::{
    sigma::{
        discrete_sigmas_dblock, edm_loss_weight, estimate_target_layer, DblockSigmaSampler,
        EdmPreconditioning, P_MEAN, P_STD, SIGMA_MAX, SIGMA_MIN,
    },
    solver::SolverKind,
    vit::ViTDiTConfig,
    vit::ViTDiTForImageClassification,
};
use burn::tensor::{
    activation::log_softmax, activation::softmax, backend::Backend, Distribution, Int, Tensor,
};
use rand::Rng;

/// Configuration of the block-wise denoising wrapper.
#[derive(Debug, Clone)]
pub struct DblockConfig {
    /// Number of blocks the transformer layers are partitioned into.
    pub num_blocks: usize,
    /// Sigma-range extension factor for training windows.
    pub gamma: f64,
    /// EDM `sigma_data`.
    pub sigma_data: f64,
    /// Number of Euler steps at inference (defaults to `num_blocks`).
    pub num_inference_steps: Option<usize>,
    /// Weight of the MoE load-balancing auxiliary loss, when the trunk has
    /// sparse layers. Ignored by a fully dense trunk.
    pub moe_aux_weight: f64,
}

impl Default for DblockConfig {
    fn default() -> Self {
        Self {
            num_blocks: 3,
            gamma: 0.05,
            sigma_data: 0.5,
            num_inference_steps: None,
            // Switch Transformer's default auxiliary weight: large enough to
            // prevent router collapse, small enough not to distort the task
            // loss.
            moe_aux_weight: 0.01,
        }
    }
}

/// Metrics returned by [`DblockClassifier::training_step`].
#[derive(Debug, Clone)]
pub struct StepMetrics {
    pub loss: f32,
    pub ce_loss: f32,
    pub block_idx: usize,
    /// MoE load-balancing auxiliary loss of the executed span; `0.0` for a
    /// dense trunk.
    pub balance_loss: f32,
    /// Per-sparse-layer routing statistics of the executed span, in execution
    /// order; empty for a dense trunk (roadmap 23.6).
    pub routing: Vec<crate::moe::RoutingStats>,
    /// Samples charged as negatives this step (roadmap 31.3); 0 without any.
    pub negative_samples: usize,
    /// Mean probability the model gave the negative samples' labels.
    pub negative_prob: f32,
}

/// Per-sample negative labels for the image trunk (roadmap 31.3): a sample
/// marked `1` is charged `alpha * -log(1 - p_label)` -- the bounded term of
/// Phase 24 on its class probability -- instead of rewarded.
#[derive(Debug, Clone)]
pub struct NegativeLabels<B: Backend> {
    /// `[b]`, `1` where the sample's label is a negative, else `0`.
    pub mask: Tensor<B, 1>,
    pub alpha: f32,
    pub epsilon: f32,
}

/// Per-sample negative labels and optional importance weights for
/// [`DblockClassifier::training_step_negative_with_metrics`].
#[derive(Debug, Clone)]
pub struct NegativeStep<'a, B: Backend> {
    pub importance: Option<&'a [f64]>,
    pub negatives: NegativeLabels<B>,
}

/// The pieces of one training step, kept separate so a caller can reweight
/// them independently.
///
/// [`Self::loss`] already has the balance term folded in — that is the number a
/// plain run backpropagates. [`Self::balance`] is handed back *as well* because
/// a caller that reweights [`Self::per_sample`] must re-add it afterwards
/// rather than reweight it: the balance term is a router regularizer, not a
/// per-noise-level quantity, and scaling it by a sigma-indexed weight would tie
/// load balancing to whichever noise levels a batch happened to draw.
#[derive(Debug)]
pub struct StepParts<B: Backend> {
    /// Scalar loss, balance term included.
    pub loss: Tensor<B, 1>,
    /// Per-sample weighted losses `[b]`, before the mean and before the
    /// balance term.
    pub per_sample: Tensor<B, 1>,
    /// The executed span's load-balancing loss; `None` for a dense trunk.
    pub balance: Option<Tensor<B, 1>>,
    /// The executed span's router z-loss, already carrying its `z_level`.
    ///
    /// Separate from `balance` because it must **not** be scaled by the
    /// balance weight or decayed by a balance schedule: it is a numerical
    /// stabilizer, and it matters most late in a run.
    pub z: Option<Tensor<B, 1>>,
    /// Per-sample importance weights `p/q`, when the noise levels were drawn
    /// from a proposal rather than the prior.
    ///
    /// **Not** applied to [`Self::per_sample`]. A caller that reweights the
    /// per-sample losses must apply these afterwards, to the *transformed*
    /// values — see the note in `training_step_on` for why that ordering is
    /// the one that keeps both the estimator and the uncertainty head honest.
    pub importance: Option<Tensor<B, 1>>,
    /// The executed span's per-layer routing, still on the device. Its
    /// `prob_mass` is what a global-batch balance term differentiates through
    /// (roadmap 23.4).
    pub routing: Vec<crate::moe::LayerRouting<B>>,
    pub metrics: StepMetrics,
}

/// DiffusionBlocks classifier.
#[derive(burn::module::Module, Debug)]
pub struct DblockClassifier<B: Backend> {
    model: ViTDiTForImageClassification<B>,
    num_blocks: usize,
    sigma_data: f64,
    moe_aux_weight: f64,
    layer_split: usize,
    inference_sigmas: Vec<f64>,
}

impl<B: Backend<FloatElem = f32>> DblockClassifier<B> {
    /// Build the model with DiT initialization and precompute schedules.
    ///
    /// Fallsible: the block/layer divisibility constraint is checked here so a
    /// mismatch is reported with both numbers rather than dividing by zero or
    /// silently truncating the layer split.
    pub fn new(
        vit_config: &ViTDiTConfig,
        dblock_config: &DblockConfig,
        device: &B::Device,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            dblock_config.num_blocks >= 1,
            "need at least one block, not {}",
            dblock_config.num_blocks
        );
        anyhow::ensure!(
            vit_config
                .num_hidden_layers
                .is_multiple_of(dblock_config.num_blocks),
            "num_hidden_layers ({}) must be divisible by num_blocks ({})",
            vit_config.num_hidden_layers,
            dblock_config.num_blocks
        );

        let steps = dblock_config
            .num_inference_steps
            .unwrap_or(dblock_config.num_blocks);
        // Zero steps gives an empty schedule, and `diffusion_step` reads its
        // first sigma: refuse it here, naming the field, instead of panicking
        // on an index at inference time.
        anyhow::ensure!(
            steps >= 1,
            "num_inference_steps must be at least 1, not {steps}"
        );
        let inference_sigmas = discrete_sigmas_dblock(steps, SIGMA_MIN, SIGMA_MAX, P_MEAN, P_STD);

        let model = ViTDiTForImageClassification::new(vit_config, device)?
            .with_dit_init(vit_config, device)?;

        Ok(Self {
            model,
            num_blocks: dblock_config.num_blocks,
            sigma_data: dblock_config.sigma_data,
            moe_aux_weight: dblock_config.moe_aux_weight,
            layer_split: vit_config.num_hidden_layers / dblock_config.num_blocks,
            inference_sigmas,
        })
    }

    pub fn sampler(&self, gamma: f64) -> DblockSigmaSampler {
        DblockSigmaSampler::new(self.num_blocks, gamma)
    }

    /// Contiguous transformer-layer window owned by `block_idx`.
    pub fn layer_range(&self, block_idx: usize) -> std::ops::Range<usize> {
        // audit-allow: index precondition: block_idx comes from iteration over this model's own blocks; out-of-range is a programming error
        assert!(block_idx < self.num_blocks);
        let start = block_idx * self.layer_split;
        start..start + self.layer_split
    }

    /// Number of blocks.
    pub fn num_blocks(&self) -> usize {
        self.num_blocks
    }

    /// EDM `sigma_data` used by the preconditioning.
    pub fn sigma_data(&self) -> f64 {
        self.sigma_data
    }

    /// Attach zero selection biases to every sparse layer that lacks one
    /// (roadmap 23.5). Call after loading a checkpoint: Burn zips an `Option`
    /// field with its record, so a bias missing on either side comes back as
    /// `None`.
    pub fn ensure_balance_biases(&mut self) {
        let n = self.model.vit().num_layers();
        self.model
            .vit_mut()
            .for_each_sparse_layer_mut(0..n, |_, mut layer| layer.ensure_balance_bias());
    }

    /// Nudge the selection biases of block `block_idx`'s sparse layers against
    /// the loads they just produced (roadmap 23.5). `loads` is the
    /// [`StepMetrics::routing`] of a step on that block: one entry per sparse
    /// layer, in execution order, which is the order the layers are visited.
    pub fn nudge_balance_biases(
        &mut self,
        block_idx: usize,
        loads: &[crate::moe::RoutingStats],
        rate: f32,
    ) {
        let range = self.layer_range(block_idx);
        self.model
            .vit_mut()
            .for_each_sparse_layer_mut(range, |nth, mut layer| {
                if let Some(stats) = loads.get(nth) {
                    layer.nudge_balance_bias(&stats.load, rate);
                }
            });
    }

    /// Selection biases of every sparse layer that has one, in layer order
    /// (roadmap 23.5).
    pub fn balance_biases(&self) -> Vec<Vec<f32>> {
        self.model.vit().balance_biases()
    }

    /// Weight applied to the MoE load-balancing auxiliary loss.
    pub fn moe_aux_weight(&self) -> f64 {
        self.moe_aux_weight
    }

    /// Discrete (descending) inference schedule.
    pub fn inference_sigmas(&self) -> &[f64] {
        &self.inference_sigmas
    }

    /// EDM-preconditioned denoiser -> class logits.
    ///
    /// `sigmas` holds one sigma per sample; when `block_idx` is `None` it is
    /// inferred from the sigmas by majority vote (`estimate_target_layer`).
    pub fn denoise(
        &self,
        pixel_values: Tensor<B, 4>,
        zt: Tensor<B, 2>,
        sigmas: &[f64],
        block_idx: Option<usize>,
    ) -> Tensor<B, 2> {
        let block_idx =
            block_idx.unwrap_or_else(|| estimate_target_layer(&self.block_bounds(), sigmas));
        self.denoise_span(pixel_values, zt, sigmas, self.layer_range(block_idx))
    }

    /// [`Self::denoise`] over an arbitrary contiguous transformer-layer
    /// window (`start..end`). This is the primitive behind parallel /
    /// multi-block inference strategies; running only the span also acts as
    /// gradient routing during training, since gradients flow exclusively
    /// through executed layers.
    pub fn denoise_span(
        &self,
        pixel_values: Tensor<B, 4>,
        zt: Tensor<B, 2>,
        sigmas: &[f64],
        span: std::ops::Range<usize>,
    ) -> Tensor<B, 2> {
        self.denoise_span_with_aux(pixel_values, zt, sigmas, span).0
    }

    /// [`Self::denoise_span`] that also returns the routing auxiliary losses of
    /// the executed span (`None` for a dense trunk).
    ///
    /// Inference paths discard it; training paths must add it, or a sparse
    /// router is free to collapse onto a single expert.
    pub fn denoise_span_with_aux(
        &self,
        pixel_values: Tensor<B, 4>,
        zt: Tensor<B, 2>,
        sigmas: &[f64],
        span: std::ops::Range<usize>,
    ) -> (Tensor<B, 2>, Option<crate::vit::RouterAux<B>>) {
        let device = zt.device();
        let b = zt.dims()[0];
        // audit-allow: shape precondition: sigmas/labels are built per sample by the same caller from one batch; a length mismatch is a programming error
        assert_eq!(sigmas.len(), b, "one sigma per sample required");

        // Per-sample EDM preconditioning coefficients.
        let s = Tensor::<B, 1>::from_floats(
            sigmas
                .iter()
                .map(|&v| v as f32)
                .collect::<Vec<_>>()
                .as_slice(),
            &device,
        );
        let sd = self.sigma_data;
        let s2 = s.clone().powf_scalar(2.0);
        let denom = (s2.clone() + sd * sd).sqrt();
        let c_skip = (sd * sd) / (s2.clone() + sd * sd);
        let c_out = s.clone() * sd / denom.clone();
        let c_in = denom.recip();
        let c_noise = s.clone().log().mul_scalar(0.25);

        let zt_scaled = zt.clone() * c_in.unsqueeze_dim::<2>(1);
        let out = self
            .model
            .vit()
            .forward_block(span, pixel_values, zt_scaled, c_noise);

        // model_out = hidden * c_out + zt * c_skip, on the CLS/noisy token.
        let pooled = out.last_hidden_state.narrow(1, 0, 1); // [b, 1, h]
        let model_out = pooled * c_out.unsqueeze_dim::<3>(1)
            + zt.unsqueeze_dim::<3>(1) * c_skip.unsqueeze_dim::<3>(1);

        (
            self.model
                .forward_output_embeddings(model_out, out.conditioning),
            out.balance_loss,
        )
    }

    /// Denoised "clean" embedding estimate at scalar `sigma`: class
    /// probabilities projected through the label-embedding table.
    ///
    /// `span` selects the contiguous layer window to run (see
    /// [`Self::denoise_span`]); `None` infers the block from `sigma`.
    pub fn x0_estimate(
        &self,
        pixel_values: &Tensor<B, 4>,
        z: &Tensor<B, 2>,
        sigma: f64,
        span: Option<std::ops::Range<usize>>,
    ) -> Tensor<B, 2> {
        self.x0_estimate_probs(pixel_values, z, sigma, span, false)
            .0
    }

    /// [`Self::x0_estimate`] that can additionally return the class
    /// probabilities feeding the estimate (used by confidence-based
    /// strategies).
    pub fn x0_estimate_probs(
        &self,
        pixel_values: &Tensor<B, 4>,
        z: &Tensor<B, 2>,
        sigma: f64,
        span: Option<std::ops::Range<usize>>,
        with_probs: bool,
    ) -> (Tensor<B, 2>, Option<Tensor<B, 2>>) {
        let b = z.dims()[0];
        let logits = match span {
            Some(span) => {
                self.denoise_span(pixel_values.clone(), z.clone(), &[sigma].repeat(b), span)
            }
            None => self.denoise(pixel_values.clone(), z.clone(), &vec![sigma; b], None),
        };
        let probs = softmax(logits, 1);
        let probs_out = if with_probs {
            Some(probs.clone())
        } else {
            None
        };
        (
            probs.matmul(self.model.normalized_label_embedding_weight()),
            probs_out,
        )
    }

    /// x0 estimate with the image conditioning removed.
    ///
    /// The unconditional half of a guided pair (roadmap 22.5). "Unconditional"
    /// here means a zero image rather than a learned null embedding: this model
    /// has no null token to fall back on, and zeros are the input the patch
    /// embedding maps to its own bias — the closest thing to "no evidence" that
    /// exists without retraining. A learned null embedding would be stronger
    /// and is the natural upgrade if guidance proves worth training for.
    pub fn x0_estimate_unconditional(
        &self,
        pixel_values: &Tensor<B, 4>,
        z: &Tensor<B, 2>,
        sigma: f64,
        span: Option<std::ops::Range<usize>>,
    ) -> Tensor<B, 2> {
        let null = Tensor::<B, 4>::zeros(pixel_values.dims(), &pixel_values.device());
        self.x0_estimate(&null, z, sigma, span)
    }

    /// Solve the full probability-flow ODE from pure noise down to
    /// `sigma_min` with an arbitrary [`SolverKind`] and a fixed block-span
    /// policy (`None` = infer per-sigma majority block).
    pub fn solve(
        &self,
        pixel_values: &Tensor<B, 4>,
        kind: SolverKind,
        num_steps: usize,
        span: Option<std::ops::Range<usize>>,
        rng: &mut impl Rng,
    ) -> anyhow::Result<Tensor<B, 2>> {
        let b = pixel_values.dims()[0];
        let h_dim = self.model.label_embedding_weight().dims()[1];

        // `discrete_sigmas_dblock` yields exactly `num_steps` sigmas, so zero
        // steps would be an empty schedule; one step is the least that has a
        // starting noise level to read.
        let schedule = crate::sigma::discrete_sigmas_dblock(
            num_steps.max(1),
            SIGMA_MIN,
            SIGMA_MAX,
            P_MEAN,
            P_STD,
        );
        let s0 = schedule.first().copied().unwrap_or(SIGMA_MAX);
        let initial = Tensor::<B, 2>::random(
            [b, h_dim],
            Distribution::Normal(0.0, 1.0),
            &pixel_values.device(),
        )
        .mul_scalar((1.0 + s0 * s0).sqrt() as f32);

        let z_end = if schedule.len() == 1 {
            initial
        } else {
            crate::solver::integrate(
                initial,
                &schedule,
                |sigma, z| self.x0_estimate(pixel_values, z, sigma, span.clone()),
                kind,
                rng,
            )?
        };

        // The schedule is non-empty (at least one step, above), so this is
        // its smallest sigma.
        let min_sigma = schedule.last().copied().unwrap_or(s0);
        Ok(self.denoise(pixel_values.clone(), z_end, &vec![min_sigma; b], None))
    }

    pub(crate) fn block_bounds(&self) -> Vec<f64> {
        self.sampler(0.0).block_sigmas
    }

    /// One block-wise training step (`shared_step` in the reference).
    ///
    /// Picks a random block, samples sigmas in its (extended) window, noises
    /// the label embeddings and computes the EDM-weighted cross-entropy loss
    /// of the target block's denoising prediction.
    pub fn training_step<R: Rng>(
        &self,
        pixel_values: Tensor<B, 4>,
        labels: Tensor<B, 1, Int>,
        gamma: f64,
        rng: &mut R,
    ) -> (Tensor<B, 1>, StepMetrics) {
        let b = pixel_values.dims()[0];
        let block_idx = rng.random_range(0..self.num_blocks);
        let sigmas = self.sampler(gamma).sample(rng, block_idx, b);
        let parts = self.training_step_on(pixel_values, labels, &sigmas, block_idx, None);
        (parts.loss, parts.metrics)
    }

    /// [`Self::training_step`] with the block and noise levels chosen by the
    /// caller, and optional per-sample importance weights (roadmap 20.6).
    ///
    /// Splitting this out is what lets [`crate::reweight::SigmaImportanceSampler`]
    /// choose the sigmas without the sampler having to know anything about the
    /// model, and what lets a caller reuse one set of noise levels across
    /// objectives.
    ///
    /// Returns the loss, the metrics, the **per-sample** weighted losses `[b]`
    /// and the balance term separately — see [`StepParts`], and the note there
    /// on why the balance loss is handed back rather than only folded in.
    pub fn training_step_on(
        &self,
        pixel_values: Tensor<B, 4>,
        labels: Tensor<B, 1, Int>,
        sigmas: &[f64],
        block_idx: usize,
        importance: Option<&[f64]>,
    ) -> StepParts<B> {
        self.training_step_on_with_metrics(
            pixel_values,
            labels,
            sigmas,
            block_idx,
            importance,
            true,
        )
    }

    /// [`Self::training_step_on`] with explicit control over whether host-side
    /// metrics and routing stats are synced this step.
    ///
    /// When `collect_metrics` is `false`, every `into_scalar` / `to_host`
    /// sync is skipped (deferring host readback to log or bias-update steps);
    /// the returned on-device `loss`, `per_sample`, `balance`, `z`,
    /// `importance`, and `routing` tensors are identical.
    pub fn training_step_on_with_metrics(
        &self,
        pixel_values: Tensor<B, 4>,
        labels: Tensor<B, 1, Int>,
        sigmas: &[f64],
        block_idx: usize,
        importance: Option<&[f64]>,
        collect_metrics: bool,
    ) -> StepParts<B> {
        self.step_core(
            pixel_values,
            labels,
            sigmas,
            block_idx,
            (importance, None, collect_metrics),
        )
    }

    /// [`Self::training_step_on`] with per-sample negative labels
    /// (roadmap 31.3). A mask of all zeros takes the plain path unchanged.
    pub fn training_step_negative(
        &self,
        pixel_values: Tensor<B, 4>,
        labels: Tensor<B, 1, Int>,
        sigmas: &[f64],
        block_idx: usize,
        importance: Option<&[f64]>,
        negatives: NegativeLabels<B>,
    ) -> StepParts<B> {
        self.training_step_negative_with_metrics(
            pixel_values,
            labels,
            sigmas,
            block_idx,
            NegativeStep {
                importance,
                negatives,
            },
            true,
        )
    }

    /// [`Self::training_step_negative`] with explicit control over whether
    /// host-side metrics, routing stats, and the all-zero negative-mask
    /// shortcut sync to the host.
    ///
    /// When `collect_metrics` is `false`, no `into_scalar` / `to_host` sync
    /// runs; the masked negative expression reduces identically to the plain
    /// loss wherever `negatives.mask` is zero.
    pub fn training_step_negative_with_metrics(
        &self,
        pixel_values: Tensor<B, 4>,
        labels: Tensor<B, 1, Int>,
        sigmas: &[f64],
        block_idx: usize,
        step: NegativeStep<'_, B>,
        collect_metrics: bool,
    ) -> StepParts<B> {
        let NegativeStep {
            importance,
            negatives,
        } = step;
        if collect_metrics {
            let any: f32 = negatives.mask.clone().sum().into_scalar();
            if any <= 0.0 {
                return self.step_core(
                    pixel_values,
                    labels,
                    sigmas,
                    block_idx,
                    (importance, None, true),
                );
            }
        }
        self.step_core(
            pixel_values,
            labels,
            sigmas,
            block_idx,
            (importance, Some(negatives), collect_metrics),
        )
    }

    fn step_core(
        &self,
        pixel_values: Tensor<B, 4>,
        labels: Tensor<B, 1, Int>,
        sigmas: &[f64],
        block_idx: usize,
        options: (Option<&[f64]>, Option<NegativeLabels<B>>, bool),
    ) -> StepParts<B> {
        let (importance, negatives, collect_metrics) = options;
        let device = pixel_values.device();
        let b = pixel_values.dims()[0];
        // audit-allow: shape precondition: sigmas/labels are built per sample by the same caller from one batch; a length mismatch is a programming error
        assert_eq!(sigmas.len(), b, "one sigma per sample required");
        // audit-allow: shape precondition: sigmas/labels are built per sample by the same caller from one batch; a length mismatch is a programming error
        assert!(
            block_idx < self.num_blocks,
            "block {block_idx} out of range"
        );

        // Clean "data": normalized label embeddings.
        let z = self.model.normalized_label_embeds(labels.clone());

        // zt = z + sigma * eps
        let eps = Tensor::<B, 2>::random(z.dims(), Distribution::Normal(0.0, 1.0), &device);
        let s = Tensor::<B, 1>::from_floats(
            sigmas
                .iter()
                .map(|&v| v as f32)
                .collect::<Vec<_>>()
                .as_slice(),
            &device,
        );
        let zt = z + eps * s.unsqueeze_dim::<2>(1);

        let (logits, aux) =
            self.denoise_span_with_aux(pixel_values, zt, sigmas, self.layer_range(block_idx));
        let (balance, z, routing) = match aux {
            Some(a) => (Some(a.balance), Some(a.z), a.layers),
            None => (None, None, Vec::new()),
        };

        // Per-sample cross entropy -- or, for a negative label, the bounded
        // charge on its probability (roadmap 31.3).
        let log_probs = log_softmax(logits, 1);
        let label_log_prob = log_probs
            .gather(1, labels.unsqueeze_dim::<2>(1))
            .squeeze_dim::<1>(1); // [b]
        let (nll, negative_samples, negative_prob) = match &negatives {
            None => (-label_log_prob, 0, 0.0),
            Some(neg) => {
                // audit-allow: shape precondition: sigmas/labels are built per sample by the same caller from one batch; a length mismatch is a programming error
                assert_eq!(
                    neg.mask.dims(),
                    [b],
                    "one negative flag per sample required"
                );
                let positive = neg.mask.clone().neg().add_scalar(1.0);
                let charge = crate::lm::unlikelihood(label_log_prob.clone(), neg.epsilon)
                    .mul_scalar(neg.alpha);
                let (negative_samples, negative_prob) = if collect_metrics {
                    let count = neg.mask.clone().sum();
                    let prob = (label_log_prob.clone().exp() * neg.mask.clone()).sum()
                        / count.clone().clamp_min(1.0);
                    (count.into_scalar() as usize, prob.into_scalar())
                } else {
                    (0, 0.0)
                };
                (
                    -label_log_prob * positive + charge * neg.mask.clone(),
                    negative_samples,
                    negative_prob,
                )
            }
        };

        let ce_loss = nll.clone().mean();

        // EDM loss weighting per sample.
        let weights: Vec<f32> = sigmas
            .iter()
            .map(|&sg| edm_loss_weight(sg, self.sigma_data) as f32)
            .collect();
        let w = Tensor::<B, 1>::from_floats(weights.as_slice(), &device);
        let per_sample = nll * w;

        // Importance weights, when the noise levels were not drawn from the
        // prior. `p/q` is what keeps the estimator unbiased -- without it a
        // proposal that favours the high-loss region would report a
        // systematically larger loss and the optimizer would chase it.
        //
        // They are applied at *aggregation* and carried out separately rather
        // than folded into `per_sample`. Two things depend on that:
        //
        //  - the importance sampler estimates its proposal from the observed
        //    loss, and feeding it `w * L` instead of `L` makes it learn from
        //    its own output: a favoured bin reports a smaller loss, which
        //    lowers its own `q`, which raises `w` again. It oscillates instead
        //    of converging on the loss profile.
        //  - uncertainty weighting transforms `L` into `exp(-l) L + l`, and the
        //    unbiased estimator of *that* is `w (exp(-l) L + l)`, not
        //    `exp(-l) (w L) + l`. Folding the weight in early leaves the `+ l`
        //    term unweighted and moves the head's optimum from `ln L` to
        //    `ln(w L)` -- it would learn to absorb the proposal rather than the
        //    loss scale.
        let importance = importance.map(|weights| {
            // audit-allow: shape precondition: sigmas/labels are built per sample by the same caller from one batch; a length mismatch is a programming error
            assert_eq!(
                weights.len(),
                b,
                "one importance weight per sample required"
            );
            Tensor::<B, 1>::from_floats(
                weights
                    .iter()
                    .map(|&v| v as f32)
                    .collect::<Vec<_>>()
                    .as_slice(),
                &device,
            )
        });

        let mut loss = match &importance {
            Some(iw) => (per_sample.clone() * iw.clone()).mean(),
            None => per_sample.clone().mean(),
        };

        let mut m_balance = 0.0f32;
        if let Some(aux) = balance.clone() {
            if collect_metrics {
                m_balance = aux.clone().into_scalar();
            }
            loss = loss + aux.mul_scalar(self.moe_aux_weight as f32);
        }
        // The z-loss already carries its own `z_level`, so it is added at
        // weight 1 rather than being multiplied by `moe_aux_weight` as well --
        // that double scaling made a configured 1e-3 arrive as 1e-5.
        if let Some(z) = z.clone() {
            loss = loss + z;
        }

        let metrics = if collect_metrics {
            StepMetrics {
                loss: loss.clone().into_scalar(),
                ce_loss: ce_loss.into_scalar(),
                block_idx,
                balance_loss: m_balance,
                routing: routing
                    .iter()
                    .map(crate::moe::LayerRouting::to_host)
                    .collect(),
                negative_samples,
                negative_prob,
            }
        } else {
            StepMetrics {
                loss: 0.0,
                ce_loss: 0.0,
                block_idx,
                balance_loss: 0.0,
                routing: Vec::new(),
                negative_samples: 0,
                negative_prob: 0.0,
            }
        };
        StepParts {
            loss,
            metrics,
            per_sample,
            balance,
            z,
            importance,
            routing,
        }
    }

    /// Euler-integrated classification (`diffusion_step`): integrate the
    /// latent class embedding from `sigma_max` down to `sigma_min` across
    /// blocks, then return the final logits.
    ///
    /// Must be called with a plain (non-autodiff) backend tensor set.
    pub fn diffusion_step(&self, pixel_values: Tensor<B, 4>) -> Tensor<B, 2> {
        let device = pixel_values.device();
        let b = pixel_values.dims()[0];
        let h = self.model.label_embedding_weight().dims()[1];

        // Start from N(0, I) scaled to sqrt(1 + sigma_0^2).
        let sigma0 = self.inference_sigmas[0];
        let mut z = Tensor::<B, 2>::random([b, h], Distribution::Normal(0.0, 1.0), &device)
            .mul_scalar((1.0 + sigma0 * sigma0).sqrt());

        let w = self.model.normalized_label_embedding_weight(); // [V, H]

        for window in self.inference_sigmas.windows(2) {
            let sigma = window[0];
            let next_sigma = window[1];

            let logits = self.denoise(pixel_values.clone(), z.clone(), &vec![sigma; b], None);
            let probs = softmax(logits, 1);
            // Denoised embedding estimate: probabilities over the vocab
            // projected through the label embedding table.
            let denoised = probs.matmul(w.clone()); // [b, H]

            // Euler step: z <- z + (sigma_next - sigma) * (z - x0) / sigma
            let d = (z.clone() - denoised) / sigma;
            z = z + (next_sigma - sigma) * d;
        }

        // Non-empty by construction (`sigma0` above indexed it).
        let min_sigma = self.inference_sigmas.last().copied().unwrap_or(sigma0);
        self.denoise(pixel_values, z, &vec![min_sigma; b], None)
    }

    /// Access to the underlying ViT-DiT model.
    pub fn model(&self) -> &ViTDiTForImageClassification<B> {
        &self.model
    }
}

/// Convenience: build preconditioning for a scalar sigma (host side).
pub fn precondition(sigma: f64, sigma_data: f64) -> EdmPreconditioning {
    EdmPreconditioning::new(sigma, sigma_data)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vit::ViTDiTConfig;
    use anyhow::Context as _;
    use burn::tensor::Distribution;
    use burn_ndarray::NdArray;

    type B = NdArray<f32>;
    type Fixture = (DblockClassifier<B>, Tensor<B, 4>, Tensor<B, 1, Int>);

    fn fixture() -> anyhow::Result<Fixture> {
        let device = Default::default();
        <B as Backend>::seed(&device, 5);
        let model = DblockClassifier::<B>::new(
            &ViTDiTConfig::tiny(10),
            &DblockConfig {
                num_blocks: 2,
                ..DblockConfig::default()
            },
            &device,
        )?;
        let pixels =
            Tensor::<B, 4>::random([3, 3, 32, 32], Distribution::Uniform(-0.5, 0.5), &device);
        let labels = Tensor::<B, 1, Int>::from_ints([1i64, 4, 7].as_slice(), &device);
        Ok((model, pixels, labels))
    }

    fn values(t: Tensor<B, 1>) -> Vec<f32> {
        t.into_data().convert::<f32>().iter::<f32>().collect()
    }

    #[test]
    fn test_importance_weights_stay_out_of_the_per_sample_losses() -> anyhow::Result<()> {
        // Two things read `per_sample`, and both break if the importance
        // weight is folded into it:
        //
        //  - the importance sampler estimates its proposal from the observed
        //    loss, so feeding it `w * L` makes it learn from its own output;
        //  - uncertainty weighting transforms `L`, and the unbiased estimator
        //    of the transformed objective is `w * f(L)`, not `f(w * L)`.
        //
        // So the weights are carried out separately and applied at aggregation.
        let (model, pixels, labels) = fixture()?;
        let sigmas = vec![0.5, 1.5, 4.0];
        let weights = vec![2.0, 0.25, 1.0];

        let plain = model.training_step_on(pixels.clone(), labels.clone(), &sigmas, 0, None);
        let weighted = model.training_step_on(pixels, labels, &sigmas, 0, Some(&weights));

        // The per-sample losses are identical: the weights did not touch them.
        let a = values(plain.per_sample.clone());
        let b = values(weighted.per_sample.clone());
        for (x, y) in a.iter().zip(&b) {
            assert!(
                (x - y).abs() < 1e-5,
                "per_sample was reweighted: {x} vs {y}"
            );
        }

        // ...and they are handed back for the caller to apply.
        let carried = values(
            weighted
                .importance
                .clone()
                .context("weights are carried out")?,
        );
        for (got, want) in carried.iter().zip(&weights) {
            assert!((f64::from(*got) - want).abs() < 1e-6);
        }
        assert!(
            plain.importance.is_none(),
            "no weights means nothing to carry"
        );

        // The aggregated loss *is* weighted, and equals the weighted mean.
        let expected: f32 = a
            .iter()
            .zip(&weights)
            .map(|(l, w)| l * *w as f32)
            .sum::<f32>()
            / a.len() as f32;
        let got: f32 = weighted.loss.into_scalar();
        assert!(
            (got - expected).abs() < 1e-4,
            "aggregated loss {got} != weighted mean {expected}"
        );
        Ok(())
    }

    #[test]
    fn test_zero_inference_steps_is_refused_at_construction() -> anyhow::Result<()> {
        // An empty schedule used to build fine and then panic indexing its
        // first sigma inside `diffusion_step`.
        let device = Default::default();
        let err = DblockClassifier::<B>::new(
            &ViTDiTConfig::tiny(10),
            &DblockConfig {
                num_blocks: 2,
                num_inference_steps: Some(0),
                ..DblockConfig::default()
            },
            &device,
        )
        .err()
        .context("zero inference steps must be refused")?;
        assert!(err.to_string().contains("num_inference_steps"), "{err}");

        // One step is the smallest schedule, and it runs.
        let one = DblockClassifier::<B>::new(
            &ViTDiTConfig::tiny(10),
            &DblockConfig {
                num_blocks: 2,
                num_inference_steps: Some(1),
                ..DblockConfig::default()
            },
            &device,
        )?;
        assert_eq!(one.inference_sigmas().len(), 1);
        let pixels = Tensor::<B, 4>::zeros([2, 3, 32, 32], &device);
        assert_eq!(one.diffusion_step(pixels).dims(), [2, 10]);
        Ok(())
    }

    #[test]
    fn test_a_dense_trunk_reports_no_routing_auxiliaries() -> anyhow::Result<()> {
        let (model, pixels, labels) = fixture()?;
        let parts = model.training_step_on(pixels, labels, &[1.0, 1.0, 1.0], 0, None);
        assert!(parts.balance.is_none(), "a dense trunk has no balance loss");
        assert!(parts.z.is_none(), "and no router z-loss");
        assert_eq!(parts.metrics.balance_loss, 0.0);
        Ok(())
    }
}
