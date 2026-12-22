//! Block distillation (roadmap Phase 7).
//!
//! A frozen teacher supervises a student that has to do the same work in
//! fewer, cheaper steps. Three complementary signals, all differentiable
//! through the student only:
//!
//! - **Trajectory distillation** (7.2): the teacher takes
//!   [`DistillConfig::teacher_substeps`] solver steps across one block window;
//!   the student must reach the same latent in a *single* step. This is the
//!   progressive step-distillation of Salimans & Ho (2022) applied to block
//!   windows rather than to a global schedule, and it is what actually buys
//!   inference speed.
//! - **Logit distillation** (7.3): KL divergence between the teacher's and the
//!   student's class distributions at the same `(z, sigma)`, softened by
//!   [`DistillConfig::temperature`]. The `T^2` factor of Hinton et al. (2015)
//!   keeps the gradient magnitude comparable to the hard-label term as `T`
//!   varies.
//! - **Hard-label cross-entropy** (7.4): the ground truth, so the student is
//!   never worse-anchored than the teacher.
//!
//! The teacher's outputs are [`Tensor::detach`]ed, so no gradient reaches it
//! even when teacher and student share a backend -- which is what lets a
//! quantized copy of a model ([`crate::quantize::quantize_module`]) act as its
//! own student (7.6, "QLoRA students") without any extra plumbing.

use crate::{dblock::DblockClassifier, multi_block::euler_step, solver::SolverKind};
use burn::{
    module::AutodiffModule,
    tensor::{
        activation::{log_softmax, softmax},
        backend::{AutodiffBackend, Backend},
        Distribution, Int, Tensor,
    },
};
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};

/// Distillation hyperparameters.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct DistillConfig {
    /// Softmax temperature for the KL term.
    pub temperature: f64,
    /// Weight of the KL (soft-target) term.
    pub kl_weight: f64,
    /// Weight of the latent (trajectory) MSE term.
    pub latent_weight: f64,
    /// Weight of the ground-truth cross-entropy term.
    pub hard_label_weight: f64,
    /// Teacher steps per student step; `2` halves the student's step count.
    pub teacher_substeps: usize,
    /// Sigma-window extension used when drawing the training noise level.
    pub gamma: f64,
    /// Solver the teacher integrates its substeps with.
    pub solver: SolverKind,
}

impl Default for DistillConfig {
    fn default() -> Self {
        Self {
            temperature: 2.0,
            kl_weight: 1.0,
            latent_weight: 1.0,
            hard_label_weight: 0.5,
            teacher_substeps: 2,
            gamma: 0.05,
            solver: SolverKind::Euler,
        }
    }
}

impl DistillConfig {
    /// Pure step distillation: trajectory matching only.
    pub fn trajectory_only(teacher_substeps: usize) -> Self {
        Self {
            kl_weight: 0.0,
            hard_label_weight: 0.0,
            teacher_substeps,
            ..Self::default()
        }
    }

    /// Pure response distillation: soft targets only.
    pub fn logits_only(temperature: f64) -> Self {
        Self {
            temperature,
            latent_weight: 0.0,
            hard_label_weight: 0.0,
            ..Self::default()
        }
    }
}

/// Per-step distillation diagnostics.
#[derive(Debug, Clone, Copy)]
pub struct DistillMetrics {
    pub loss: f32,
    pub kl: f32,
    pub latent_mse: f32,
    pub ce: f32,
    pub block_idx: usize,
    /// Student steps saved per window (`teacher_substeps - 1`).
    pub steps_saved: usize,
}

/// Deferred per-step distillation diagnostics held on `B::InnerBackend`.
///
/// Dropping this value on non-log steps performs zero host synchronizations.
/// Calling [`Self::into_metrics`] batches every populated scalar into a single
/// device-to-host read without keeping any autodiff graph alive.
#[derive(Debug, Clone)]
pub struct DeferredDistillMetrics<B: AutodiffBackend<FloatElem = f32>> {
    loss: Tensor<B::InnerBackend, 1>,
    kl: Option<Tensor<B::InnerBackend, 1>>,
    latent_mse: Option<Tensor<B::InnerBackend, 1>>,
    ce: Option<Tensor<B::InnerBackend, 1>>,
    pub block_idx: usize,
    /// Student steps saved per window (`teacher_substeps - 1`).
    pub steps_saved: usize,
}

impl<B: AutodiffBackend<FloatElem = f32>> DeferredDistillMetrics<B> {
    /// Materialize all populated scalar diagnostics with a single host sync.
    pub fn into_metrics(self) -> DistillMetrics {
        if self.kl.is_none() && self.latent_mse.is_none() && self.ce.is_none() {
            return DistillMetrics {
                loss: self.loss.into_scalar(),
                kl: 0.0,
                latent_mse: 0.0,
                ce: 0.0,
                block_idx: self.block_idx,
                steps_saved: self.steps_saved,
            };
        }
        let mut parts = vec![self.loss];
        let kl_idx = self.kl.map(|t| {
            let idx = parts.len();
            parts.push(t);
            idx
        });
        let latent_idx = self.latent_mse.map(|t| {
            let idx = parts.len();
            parts.push(t);
            idx
        });
        let ce_idx = self.ce.map(|t| {
            let idx = parts.len();
            parts.push(t);
            idx
        });
        let values: Vec<f32> = Tensor::cat(parts, 0)
            .into_data()
            .convert::<f32>()
            .iter::<f32>()
            .collect();
        let read = |idx: Option<usize>| idx.and_then(|i| values.get(i).copied()).unwrap_or(0.0);
        DistillMetrics {
            loss: values.first().copied().unwrap_or(0.0),
            kl: read(kl_idx),
            latent_mse: read(latent_idx),
            ce: read(ce_idx),
            block_idx: self.block_idx,
            steps_saved: self.steps_saved,
        }
    }
}

/// Temperature-scaled KL divergence `KL(teacher || student)`, averaged over
/// the batch and multiplied by `T^2`.
///
/// The `T^2` factor is not cosmetic: softening by `T` shrinks the soft-target
/// gradients by `1/T^2`, so without it the KL term's influence would silently
/// depend on the temperature.
pub fn soft_target_kl<B: Backend<FloatElem = f32>>(
    teacher_logits: Tensor<B, 2>,
    student_logits: Tensor<B, 2>,
    temperature: f64,
) -> Tensor<B, 1> {
    let t = temperature.max(1e-6) as f32;
    let log_p = log_softmax(teacher_logits.div_scalar(t), 1);
    let p = log_p.clone().exp();
    let log_q = log_softmax(student_logits.div_scalar(t), 1);
    // sum_c p (log p - log q), averaged over the batch.
    (p * (log_p - log_q)).sum_dim(1).mean().mul_scalar(t * t)
}

/// Temperature-scaled top-`k` sparse generalized Jensen-Shannon / skewed KL
/// divergence between a teacher's sparse log-probabilities and full-vocab
/// student logits, averaged over the batch and multiplied by `T^2`.
///
/// Let `p` be the teacher's full-vocab distribution at temperature `T` and
/// `q = softmax(student_logits / T)`. Over the `k` selected indices `S` per
/// row, this computes the exact `(k + 1)`-outcome divergence obtained by
/// keeping each `j in S` individually and collapsing the complement `V \ S`
/// into one residual tail bucket (`p_tail = max(0, 1 - sum p_S)`,
/// `q_tail = max(0, 1 - sum q_S)`) when `k < V`; when `k == V`, no tail bucket
/// is added so the result matches dense full-vocab divergences without
/// floating-point tail-rounding noise.
///
/// Student log-probabilities are normalized over the **full** vocabulary `V`
/// before gathering `indices`, so gradients push mass out of non-selected
/// tokens through the full log-sum-exp partition function without
/// materializing a `[N, V]` teacher tensor.
///
/// With `m = alpha * p + (1 - alpha) * q`, the divergence is
/// `(1 - alpha) * KL(p || m) + alpha * KL(q || m)`:
/// - `alpha_skew = 0.0`: forward KL `KL(p || q)` (mode-covering).
/// - `alpha_skew = 1.0`: reverse KL `KL(q || p)` (mode-seeking).
/// - `alpha_skew = 0.5`: symmetric Jensen-Shannon divergence in `[0, ln 2]`
///   (before the `T^2` factor).
///
/// Preconditions (caller-guaranteed for device tensors): `indices` contains
/// distinct values in `0..V` per row, and `teacher_logp` holds full-vocab
/// `log_softmax(teacher_logits / T)` values at those indices (matching
/// [`soft_target_kl_log`]). Duplicate indices would double-count probability
/// mass and understate the tail bucket.
pub fn try_topk_sparse_kl<B: Backend<FloatElem = f32>>(
    indices: Tensor<B, 2, Int>,
    teacher_logp: Tensor<B, 2>,
    student_logits: Tensor<B, 2>,
    temperature: f64,
    alpha_skew: f64,
) -> anyhow::Result<Tensor<B, 1>> {
    let t = temperature as f32;
    anyhow::ensure!(
        temperature.is_finite() && temperature > 0.0 && t.is_finite() && t > 0.0,
        "temperature must be finite and positive (and representable in f32), got {temperature}"
    );
    anyhow::ensure!(
        alpha_skew.is_finite() && (0.0..=1.0).contains(&alpha_skew),
        "alpha_skew must be finite and in [0.0, 1.0], got {alpha_skew}"
    );
    let [idx_n, k] = indices.dims();
    let [tp_n, tp_k] = teacher_logp.dims();
    let [n, v] = student_logits.dims();
    anyhow::ensure!(
        n > 0 && v > 0,
        "student_logits must be non-empty, got shape [{n}, {v}]"
    );
    anyhow::ensure!(
        idx_n == n && tp_n == n && tp_k == k,
        "indices [{idx_n}, {k}] and teacher_logp [{tp_n}, {tp_k}] must match batch size {n} and width k"
    );
    anyhow::ensure!(
        k >= 1 && k <= v,
        "top-k width k ({k}) must satisfy 1 <= k <= vocab ({v})"
    );

    let log_q_full = log_softmax(student_logits.div_scalar(t), 1);
    let log_q = log_q_full.gather(1, indices);
    let log_p = teacher_logp;
    let p_k = log_p.clone().exp();

    let a = alpha_skew as f32;
    let one_minus_a = (1.0 - alpha_skew) as f32;
    let (mut row_div, q_opt) = if a == 0.0 {
        let d = (p_k.clone() * (log_p - log_q.clone())).sum_dim(1);
        let q = (k < v).then(|| log_q.exp());
        (d, q)
    } else if one_minus_a == 0.0 {
        let q = log_q.clone().exp();
        let d = (q.clone() * (log_q - log_p)).sum_dim(1);
        (d, Some(q))
    } else {
        let q = log_q.clone().exp();
        let log_m = log_add_exp_pair(
            log_p.clone().add_scalar(a.ln()),
            log_q.clone().add_scalar(one_minus_a.ln()),
        );
        let fwd = (p_k.clone() * (log_p - log_m.clone())).mul_scalar(one_minus_a);
        let rev = (q.clone() * (log_q - log_m)).mul_scalar(a);
        ((fwd + rev).sum_dim(1), Some(q))
    };

    if let Some(q) = q_opt {
        if k < v {
            // Collapsed residual tail bucket (V \ S) so mass shifted outside
            // top-k is penalized and the data-processing inequality holds.
            let eps = 1e-30f32;
            let p_tail = p_k.sum_dim(1).neg().add_scalar(1.0).clamp_min(0.0);
            let q_tail = q.sum_dim(1).neg().add_scalar(1.0).clamp_min(0.0);
            let log_p_tail = p_tail.clone().clamp_min(eps).log();
            let log_q_tail = q_tail.clone().clamp_min(eps).log();
            let tail_div = if a == 0.0 {
                p_tail * (log_p_tail - log_q_tail)
            } else if one_minus_a == 0.0 {
                q_tail * (log_q_tail - log_p_tail)
            } else {
                let m_tail = p_tail.clone().mul_scalar(a) + q_tail.clone().mul_scalar(one_minus_a);
                let log_m_tail = m_tail.clamp_min(eps).log();
                (p_tail * (log_p_tail - log_m_tail.clone())).mul_scalar(one_minus_a)
                    + (q_tail * (log_q_tail - log_m_tail)).mul_scalar(a)
            };
            row_div = row_div + tail_div;
        }
    }

    Ok(row_div.mean().mul_scalar(t * t))
}

fn log_add_exp_pair<B: Backend>(a: Tensor<B, 2>, b: Tensor<B, 2>) -> Tensor<B, 2> {
    let [n, k] = a.dims();
    let stacked = Tensor::cat(vec![a.unsqueeze_dim::<3>(0), b.unsqueeze_dim::<3>(0)], 0);
    let max = stacked.clone().max_dim(0);
    ((stacked - max.clone()).exp().sum_dim(0).log() + max).reshape([n, k])
}

impl<B: AutodiffBackend<FloatElem = f32>> DblockClassifier<B> {
    /// One distillation step against a frozen `teacher`.
    ///
    /// `self` is the student. Both models must share the label space and
    /// hidden size -- the latent term compares points in the *same* embedding
    /// space, so a student with a different label table would be matching
    /// coordinates that mean different things.
    ///
    /// Teacher forwards execute on `B::InnerBackend` via `teacher.valid()`,
    /// recording no autodiff graph for the teacher, and diagnostics are pulled
    /// back in a single batched host read. Use [`Self::distill_step_deferred`]
    /// to skip the host read entirely on non-log steps.
    pub fn distill_step<R: Rng>(
        &self,
        teacher: &DblockClassifier<B>,
        pixel_values: &Tensor<B, 4>,
        labels: Tensor<B, 1, Int>,
        config: &DistillConfig,
        rng: &mut R,
    ) -> (Tensor<B, 1>, DistillMetrics) {
        let (loss, deferred) =
            self.distill_step_deferred(teacher, pixel_values, labels, config, rng);
        (loss, deferred.into_metrics())
    }

    /// [`Self::distill_step`] with all metric reads deferred on
    /// `B::InnerBackend` so non-log steps perform zero host synchronizations.
    pub fn distill_step_deferred<R: Rng>(
        &self,
        teacher: &DblockClassifier<B>,
        pixel_values: &Tensor<B, 4>,
        labels: Tensor<B, 1, Int>,
        config: &DistillConfig,
        rng: &mut R,
    ) -> (Tensor<B, 1>, DeferredDistillMetrics<B>) {
        // audit-allow: precondition: teacher/student share label-embedding dims by construction (same vocab config); mismatch is a programming error
        assert_eq!(
            self.model().label_embedding_weight().dims(),
            teacher.model().label_embedding_weight().dims(),
            "teacher and student must share the label embedding space"
        );

        let device = pixel_values.device();
        let b = pixel_values.dims()[0];
        let substeps = config.teacher_substeps.max(1);

        // Clean data and the window the student block is responsible for.
        let z = self.model().normalized_label_embeds(labels.clone());
        let block_idx = rng.random_range(0..self.num_blocks());
        let (sigma_lo, sigma_hi) = self.sampler(config.gamma).extended_window(block_idx);

        let eps = Tensor::<B, 2>::random(z.dims(), Distribution::Normal(0.0, 1.0), &device);
        let zt = z + eps * sigma_hi;

        let student_span = self.layer_range(block_idx);
        let mut loss: Option<Tensor<B, 1>> = None;
        let mut m_kl = None;
        let mut m_latent = None;
        let mut m_ce = None;
        let needs_teacher = config.latent_weight > 0.0 || config.kl_weight > 0.0;
        let teacher_ctx = needs_teacher.then(|| (teacher.valid(), pixel_values.clone().inner()));

        // --- Trajectory: teacher's substeps vs the student's single step ----
        if config.latent_weight > 0.0 {
            if let Some((valid_teacher, inner_pixels)) = teacher_ctx.as_ref() {
                // Geometric subdivision of the window: uniform in log sigma, which
                // is where the ODE's linear part is constant-coefficient.
                let ratio = (sigma_lo / sigma_hi).powf(1.0 / substeps as f64);
                let mut z_teacher = zt.clone().inner();
                let mut sigma = sigma_hi;
                let mut solver = crate::solver::SolverState::new(config.solver);
                for _ in 0..substeps {
                    let next = sigma * ratio;
                    let x0 = valid_teacher.x0_estimate(
                        inner_pixels,
                        &z_teacher,
                        sigma,
                        Some(valid_teacher.span_for(sigma)),
                    );
                    let mut predictor = |sig: f64, zz: &Tensor<B::InnerBackend, 2>| {
                        valid_teacher.x0_estimate(
                            inner_pixels,
                            zz,
                            sig,
                            Some(valid_teacher.span_for(sig)),
                        )
                    };
                    z_teacher = solver.step(sigma, next, z_teacher, &x0, &mut predictor, rng);
                    sigma = next;
                }
                let z_teacher = Tensor::<B, 2>::from_inner(z_teacher);

                let x0_student =
                    self.x0_estimate(pixel_values, &zt, sigma_hi, Some(student_span.clone()));
                let z_student = euler_step(sigma_hi, sigma_lo, &zt, &x0_student);

                let l = (z_student - z_teacher).powf_scalar(2.0).mean();
                m_latent = Some(l.clone().inner());
                loss = Some(accumulate(loss, l.mul_scalar(config.latent_weight as f32)));
            }
        }

        // --- Response: soft targets at the same (z, sigma) ------------------
        let needs_logits = config.kl_weight > 0.0 || config.hard_label_weight > 0.0;
        if needs_logits {
            let sigmas = vec![sigma_hi; b];
            let student_logits =
                self.denoise(pixel_values.clone(), zt.clone(), &sigmas, Some(block_idx));

            if config.kl_weight > 0.0 {
                if let Some((valid_teacher, inner_pixels)) = teacher_ctx.as_ref() {
                    let teacher_logits = Tensor::<B, 2>::from_inner(valid_teacher.denoise(
                        inner_pixels.clone(),
                        zt.clone().inner(),
                        &sigmas,
                        None,
                    ));
                    let kl =
                        soft_target_kl(teacher_logits, student_logits.clone(), config.temperature);
                    m_kl = Some(kl.clone().inner());
                    loss = Some(accumulate(loss, kl.mul_scalar(config.kl_weight as f32)));
                }
            }

            if config.hard_label_weight > 0.0 {
                let log_probs = log_softmax(student_logits, 1);
                let ce = -log_probs
                    .gather(1, labels.unsqueeze_dim::<2>(1))
                    .squeeze_dim::<1>(1)
                    .mean();
                m_ce = Some(ce.clone().inner());
                loss = Some(accumulate(
                    loss,
                    ce.mul_scalar(config.hard_label_weight as f32),
                ));
            }
        }

        let loss = loss.unwrap_or_else(|| Tensor::zeros([1], &device));
        let metrics = DeferredDistillMetrics {
            loss: loss.clone().inner(),
            kl: m_kl,
            latent_mse: m_latent,
            ce: m_ce,
            block_idx,
            steps_saved: substeps - 1,
        };
        (loss, metrics)
    }

    /// [`Self::distill_step`] against several weighted teachers (roadmap
    /// 29.2): the trajectory target is the weighted mean of the teachers'
    /// substep latents and the soft target is the weighted mixture of their
    /// distributions. A single positively weighted teacher takes the
    /// single-teacher path, so this matches [`Self::distill_step`] there.
    pub fn distill_step_multi<R: Rng>(
        &self,
        teachers: &[(&DblockClassifier<B>, f64)],
        pixel_values: &Tensor<B, 4>,
        labels: Tensor<B, 1, Int>,
        config: &DistillConfig,
        rng: &mut R,
    ) -> anyhow::Result<(Tensor<B, 1>, DistillMetrics)> {
        let (loss, deferred) =
            self.distill_step_multi_deferred(teachers, pixel_values, labels, config, rng)?;
        Ok((loss, deferred.into_metrics()))
    }

    /// [`Self::distill_step_multi`] with all metric reads deferred on
    /// `B::InnerBackend` so non-log steps perform zero host synchronizations.
    pub fn distill_step_multi_deferred<R: Rng>(
        &self,
        teachers: &[(&DblockClassifier<B>, f64)],
        pixel_values: &Tensor<B, 4>,
        labels: Tensor<B, 1, Int>,
        config: &DistillConfig,
        rng: &mut R,
    ) -> anyhow::Result<(Tensor<B, 1>, DeferredDistillMetrics<B>)> {
        let total = teacher_weight_total(teachers)?;
        let active = teachers.iter().filter(|(_, weight)| *weight > 0.0);
        let mut first_two = active.clone();
        if let (Some((teacher, _)), None) = (first_two.next(), first_two.next()) {
            return Ok(self.distill_step_deferred(teacher, pixel_values, labels, config, rng));
        }
        for (teacher, _) in active.clone() {
            anyhow::ensure!(
                self.model().label_embedding_weight().dims()
                    == teacher.model().label_embedding_weight().dims(),
                "every teacher must share the student's label embedding space"
            );
        }

        let device = pixel_values.device();
        let b = pixel_values.dims()[0];
        let substeps = config.teacher_substeps.max(1);
        let z = self.model().normalized_label_embeds(labels.clone());
        let block_idx = rng.random_range(0..self.num_blocks());
        let (sigma_lo, sigma_hi) = self.sampler(config.gamma).extended_window(block_idx);
        let eps = Tensor::<B, 2>::random(z.dims(), Distribution::Normal(0.0, 1.0), &device);
        let zt = z + eps * sigma_hi;
        let student_span = self.layer_range(block_idx);
        let mut loss: Option<Tensor<B, 1>> = None;
        let (mut m_kl, mut m_latent, mut m_ce) = (None, None, None);
        let needs_teacher = config.latent_weight > 0.0 || config.kl_weight > 0.0;
        let teacher_ctx = needs_teacher.then(|| {
            let valid: Vec<(DblockClassifier<B::InnerBackend>, f64)> =
                active.map(|(teacher, w)| (teacher.valid(), *w)).collect();
            (valid, pixel_values.clone().inner())
        });

        if config.latent_weight > 0.0 {
            if let Some((valid_teachers, inner_pixels)) = teacher_ctx.as_ref() {
                // Every teacher rolls its own trajectory from the same noise and
                // the same solver draws on `B::InnerBackend`; the targets are
                // then averaged before re-entering the autodiff backend.
                let ratio = (sigma_lo / sigma_hi).powf(1.0 / substeps as f64);
                let mut target: Option<Tensor<B::InnerBackend, 2>> = None;
                // One seed for all teachers, drawn once: a stochastic solver must
                // see the *same* draws in every trajectory, or the averaged target
                // mixes teacher disagreement with independent solver noise.
                let solver_seed = rng.random::<u64>();
                for (teacher, w) in valid_teachers {
                    let mut z_teacher = zt.clone().inner();
                    let mut sigma = sigma_hi;
                    let mut solver = crate::solver::SolverState::new(config.solver);
                    let mut local_rng = rand::rngs::StdRng::seed_from_u64(solver_seed);
                    for _ in 0..substeps {
                        let next = sigma * ratio;
                        let x0 = teacher.x0_estimate(
                            inner_pixels,
                            &z_teacher,
                            sigma,
                            Some(teacher.span_for(sigma)),
                        );
                        let mut predictor = |sig: f64, zz: &Tensor<B::InnerBackend, 2>| {
                            teacher.x0_estimate(inner_pixels, zz, sig, Some(teacher.span_for(sig)))
                        };
                        z_teacher = solver.step(
                            sigma,
                            next,
                            z_teacher,
                            &x0,
                            &mut predictor,
                            &mut local_rng,
                        );
                        sigma = next;
                    }
                    let term = z_teacher.mul_scalar((w / total) as f32);
                    target = Some(match target {
                        None => term,
                        Some(acc) => acc + term,
                    });
                }
                // Non-empty: `teachers` was checked above and the loop ran at
                // least once.
                let z_teacher = Tensor::<B, 2>::from_inner(target.ok_or_else(|| {
                    anyhow::anyhow!(
                        "the latent-weight loop ran over no teachers despite being given {}",
                        teachers.len()
                    )
                })?);
                let x0_student =
                    self.x0_estimate(pixel_values, &zt, sigma_hi, Some(student_span.clone()));
                let z_student = euler_step(sigma_hi, sigma_lo, &zt, &x0_student);
                let l = (z_student - z_teacher).powf_scalar(2.0).mean();
                m_latent = Some(l.clone().inner());
                loss = Some(accumulate(loss, l.mul_scalar(config.latent_weight as f32)));
            }
        }

        if config.kl_weight > 0.0 || config.hard_label_weight > 0.0 {
            let sigmas = vec![sigma_hi; b];
            let student_logits =
                self.denoise(pixel_values.clone(), zt.clone(), &sigmas, Some(block_idx));
            if config.kl_weight > 0.0 {
                if let Some((valid_teachers, inner_pixels)) = teacher_ctx.as_ref() {
                    let zt_inner = zt.clone().inner();
                    let teacher_logits: Vec<(Tensor<B::InnerBackend, 2>, f64)> = valid_teachers
                        .iter()
                        .map(|(teacher, w)| {
                            (
                                teacher.denoise(
                                    inner_pixels.clone(),
                                    zt_inner.clone(),
                                    &sigmas,
                                    None,
                                ),
                                *w,
                            )
                        })
                        .collect();
                    let log_mixture = Tensor::<B, 2>::from_inner(log_teacher_mixture(
                        &teacher_logits,
                        config.temperature,
                    )?);
                    let kl =
                        soft_target_kl_log(log_mixture, student_logits.clone(), config.temperature);
                    m_kl = Some(kl.clone().inner());
                    loss = Some(accumulate(loss, kl.mul_scalar(config.kl_weight as f32)));
                }
            }
            if config.hard_label_weight > 0.0 {
                let log_probs = log_softmax(student_logits, 1);
                let ce = -log_probs
                    .gather(1, labels.unsqueeze_dim::<2>(1))
                    .squeeze_dim::<1>(1)
                    .mean();
                m_ce = Some(ce.clone().inner());
                loss = Some(accumulate(
                    loss,
                    ce.mul_scalar(config.hard_label_weight as f32),
                ));
            }
        }

        let loss = loss.unwrap_or_else(|| Tensor::zeros([1], &device));
        let metrics = DeferredDistillMetrics {
            loss: loss.clone().inner(),
            kl: m_kl,
            latent_mse: m_latent,
            ce: m_ce,
            block_idx,
            steps_saved: substeps - 1,
        };
        Ok((loss, metrics))
    }
}

impl<B: Backend<FloatElem = f32>> DblockClassifier<B> {
    /// Layer span the model itself would pick for `sigma` (the teacher's own
    /// routing, so distillation never second-guesses it).
    pub fn span_for(&self, sigma: f64) -> std::ops::Range<usize> {
        let block = crate::sigma::estimate_target_layer(&self.block_bounds(), &[sigma]);
        self.layer_range(block)
    }
}

/// `KL(p || student)` at temperature `T` from a **probability** target -- a
/// mixture of several teachers' distributions -- with the same `T^2` factor
/// as [`soft_target_kl`]. Averaged over the batch.
pub fn soft_target_kl_probs<B: Backend<FloatElem = f32>>(
    p: Tensor<B, 2>,
    student_logits: Tensor<B, 2>,
    temperature: f64,
) -> Tensor<B, 1> {
    let t = temperature.max(1e-6) as f32;
    let log_p = p.clone().clamp_min(1e-30).log();
    let log_q = log_softmax(student_logits.div_scalar(t), 1);
    (p * (log_p - log_q)).sum_dim(1).mean().mul_scalar(t * t)
}

/// The mixture `sum_i w_i softmax(logits_i / T)` of several teachers'
/// distributions, weights normalized to sum to 1. A distribution by
/// construction: a convex combination of distributions.
///
/// An empty teacher list is an error rather than a zero distribution: a
/// mixture over nothing has no mean, and returning zeros would silently train a
/// student against a target that is uniformly zero everywhere.
pub fn teacher_mixture<B: Backend<FloatElem = f32>>(
    teacher_logits: &[(Tensor<B, 2>, f64)],
    temperature: f64,
) -> anyhow::Result<Tensor<B, 2>> {
    let total = teacher_weight_total(teacher_logits)?;
    let t = temperature.max(1e-6) as f32;
    // Seeded from the first teacher rather than accumulated through an `Option`,
    // so the summation order -- and therefore the bit pattern -- does not depend
    // on a fold that starts from nothing.
    let mut active = teacher_logits.iter().filter(|(_, weight)| *weight > 0.0);
    let (first_logits, first_w) = active
        .next()
        .ok_or_else(|| anyhow::anyhow!("a teacher mixture needs a positive weight"))?;
    let mut acc =
        softmax(first_logits.clone().div_scalar(t), 1).mul_scalar((*first_w / total) as f32);
    for (logits, w) in active {
        acc = acc + softmax(logits.clone().div_scalar(t), 1).mul_scalar((*w / total) as f32);
    }
    Ok(acc)
}

/// `log(sum_i w_i softmax(l_i / T))` computed in the log domain (roadmap
/// 33.1): the log-sum-exp over teachers of `log w_i + log_softmax(l_i / T)`.
/// The probability-space mixture underflows to zero for a token no teacher
/// favours and has to be clamped before its logarithm; this form keeps the
/// true log-mass, and with one teacher it is that teacher's `log_softmax`
/// bit for bit (`x - max(x) = 0`, `exp(0) = 1`, `log(1) = 0`, `0 + x = x`).
pub fn log_teacher_mixture<B: Backend<FloatElem = f32>>(
    teacher_logits: &[(Tensor<B, 2>, f64)],
    temperature: f64,
) -> anyhow::Result<Tensor<B, 2>> {
    let total = teacher_weight_total(teacher_logits)?;
    let t = temperature.max(1e-6) as f32;
    let terms: Vec<Tensor<B, 3>> = teacher_logits
        .iter()
        .filter(|(_, weight)| *weight > 0.0)
        .map(|(logits, w)| {
            let [n, v] = logits.dims();
            let log_w = if *w == total {
                0.0
            } else {
                (w.ln() - total.ln()) as f32
            };
            log_softmax(logits.clone().div_scalar(t), 1)
                .add_scalar(log_w)
                .reshape([1, n, v])
        })
        .collect();
    let stacked = Tensor::cat(terms, 0); // [k, n, v]
    let [_, n, v] = stacked.dims();
    let max = stacked.clone().max_dim(0); // [1, n, v]
    let lse = (stacked - max.clone()).exp().sum_dim(0).log() + max;
    Ok(lse.reshape([n, v]))
}

pub(crate) fn teacher_weight_total<T>(teachers: &[(T, f64)]) -> anyhow::Result<f64> {
    anyhow::ensure!(
        !teachers.is_empty(),
        "a teacher mixture needs at least one teacher"
    );
    anyhow::ensure!(
        teachers
            .iter()
            .all(|(_, weight)| weight.is_finite() && *weight >= 0.0),
        "teacher weights must be finite and non-negative"
    );
    let total: f64 = teachers.iter().map(|(_, weight)| weight).sum();
    anyhow::ensure!(
        total.is_finite() && total > 0.0,
        "teacher weights must have a finite positive sum, got {total}"
    );
    Ok(total)
}

/// `KL(p || student)` at temperature `T` from a **log-probability** target
/// (roadmap 33.1), with the same `T^2` factor as [`soft_target_kl`].
/// Averaged over the batch. `p = exp(log_p)` is formed from the log target,
/// so a token with a very small target mass contributes `p * (log_p - log_q)`
/// with its true logarithm rather than a clamped one.
pub fn soft_target_kl_log<B: Backend<FloatElem = f32>>(
    log_p: Tensor<B, 2>,
    student_logits: Tensor<B, 2>,
    temperature: f64,
) -> Tensor<B, 1> {
    let t = temperature.max(1e-6) as f32;
    let log_q = log_softmax(student_logits.div_scalar(t), 1);
    (log_p.clone().exp() * (log_p - log_q))
        .sum_dim(1)
        .mean()
        .mul_scalar(t * t)
}

fn accumulate<B: Backend>(acc: Option<Tensor<B, 1>>, term: Tensor<B, 1>) -> Tensor<B, 1> {
    match acc {
        None => term,
        Some(a) => a + term,
    }
}

/// Certificates (group `distill`): top-k sparse KL identities, JSD bounds,
/// and heavy-tail negative control.
pub fn certificate_checks() -> anyhow::Result<Vec<crate::verify::Certificate>> {
    use burn_ndarray::NdArray;
    type B = NdArray<f32>;

    let device = Default::default();
    let teacher_logits = Tensor::<B, 1>::from_floats(
        [2.2f32, -0.7, 0.8, -1.5, -0.4, 1.9, -2.0, 0.6].as_slice(),
        &device,
    )
    .reshape([2, 4]);
    let student_logits = Tensor::<B, 1>::from_floats(
        [0.1f32, 1.4, -0.9, 0.3, 1.1, -0.8, 0.5, -0.2].as_slice(),
        &device,
    )
    .reshape([2, 4]);
    // Permuted full-vocab indices to verify gather ordering matters.
    let all_idx = Tensor::<B, 1, Int>::from_ints([2i64, 0, 3, 1, 3, 1, 0, 2].as_slice(), &device)
        .reshape([2, 4]);

    let mut worst = 0.0f64;
    for temp in [1.0f64, 2.0f64] {
        let t = temp as f32;
        let full_log_p = log_softmax(teacher_logits.clone().div_scalar(t), 1);
        let gathered_log_p = full_log_p.gather(1, all_idx.clone());

        let sparse_fwd = f64::from(
            try_topk_sparse_kl(
                all_idx.clone(),
                gathered_log_p.clone(),
                student_logits.clone(),
                temp,
                0.0,
            )?
            .into_scalar(),
        );
        let dense_fwd = f64::from(
            soft_target_kl(teacher_logits.clone(), student_logits.clone(), temp).into_scalar(),
        );
        worst = worst.max((sparse_fwd - dense_fwd).abs());

        let sparse_rev = f64::from(
            try_topk_sparse_kl(
                all_idx.clone(),
                gathered_log_p.clone(),
                student_logits.clone(),
                temp,
                1.0,
            )?
            .into_scalar(),
        );
        let dense_rev = f64::from(
            soft_target_kl(student_logits.clone(), teacher_logits.clone(), temp).into_scalar(),
        );
        worst = worst.max((sparse_rev - dense_rev).abs());

        // Self-divergence vanishes across forward, JSD, and reverse modes.
        for alpha in [0.0f64, 0.5, 1.0] {
            let self_div = f64::from(
                try_topk_sparse_kl(
                    all_idx.clone(),
                    gathered_log_p.clone(),
                    teacher_logits.clone(),
                    temp,
                    alpha,
                )?
                .into_scalar(),
            );
            worst = worst.max(self_div.abs());
        }
    }

    // Extreme near-disjoint distributions check 0 <= JSD <= ln(2) at T = 1.0.
    let p_ext = Tensor::<B, 1>::from_floats([12.0f32, -12.0, -12.0, -12.0].as_slice(), &device)
        .reshape([1, 4]);
    let q_ext = Tensor::<B, 1>::from_floats([-12.0f32, -12.0, -12.0, 12.0].as_slice(), &device)
        .reshape([1, 4]);
    let idx_ext =
        Tensor::<B, 1, Int>::from_ints([0i64, 1, 2, 3].as_slice(), &device).reshape([1, 4]);
    let jsd_full = f64::from(
        try_topk_sparse_kl(idx_ext, log_softmax(p_ext, 1), q_ext, 1.0, 0.5)?.into_scalar(),
    );
    let ln2 = std::f64::consts::LN_2;
    let jsd_excess = (-jsd_full).max(jsd_full - ln2).max(0.0);
    worst = worst.max(jsd_excess);

    // Partial top-k (k < V): self-divergence still vanishes and JSD stays in [0, ln 2].
    let top2_idx =
        Tensor::<B, 1, Int>::from_ints([0i64, 1, 1, 2].as_slice(), &device).reshape([2, 2]);
    let full_lp_t1 = log_softmax(teacher_logits.clone(), 1);
    let top2_lp = full_lp_t1.gather(1, top2_idx.clone());
    for alpha in [0.0f64, 0.5, 1.0] {
        let self_k2 = f64::from(
            try_topk_sparse_kl(
                top2_idx.clone(),
                top2_lp.clone(),
                teacher_logits.clone(),
                1.0,
                alpha,
            )?
            .into_scalar(),
        );
        worst = worst.max(self_k2.abs());
    }
    let jsd_k2 =
        f64::from(try_topk_sparse_kl(top2_idx, top2_lp, student_logits, 1.0, 0.5)?.into_scalar());
    worst = worst.max((-jsd_k2).max(jsd_k2 - ln2).max(0.0));

    // Negative control: p and q match on top-2 [0, 1] but swap a heavy tail [2, 3].
    let p_tail = Tensor::<B, 1>::from_floats(
        [0.4f32.ln(), 0.3f32.ln(), 0.29f32.ln(), 0.01f32.ln()].as_slice(),
        &device,
    )
    .reshape([1, 4]);
    let q_tail = Tensor::<B, 1>::from_floats(
        [0.4f32.ln(), 0.3f32.ln(), 0.01f32.ln(), 0.29f32.ln()].as_slice(),
        &device,
    )
    .reshape([1, 4]);
    let idx_k2 = Tensor::<B, 1, Int>::from_ints([0i64, 1].as_slice(), &device).reshape([1, 2]);
    let dense_tail_kl =
        f64::from(soft_target_kl(p_tail.clone(), q_tail.clone(), 1.0).into_scalar());
    let sparse_tail_kl = f64::from(
        try_topk_sparse_kl(
            idx_k2.clone(),
            log_softmax(p_tail, 1).gather(1, idx_k2),
            q_tail,
            1.0,
            0.0,
        )?
        .into_scalar(),
    );
    if !dense_tail_kl.is_finite()
        || !sparse_tail_kl.is_finite()
        || (dense_tail_kl - sparse_tail_kl).abs() <= 0.5
    {
        worst = f64::INFINITY;
    }

    Ok(vec![crate::verify::Certificate {
        group: "distill",
        name: "topk_kl_bounds_and_skew_identity",
        theorem: "try_topk_sparse_kl with k == V matches dense forward KL at alpha = 0 and \
                  dense reverse KL at alpha = 1, vanishes on identical distributions for \
                  alpha in {0, 0.5, 1} (both k == V and k < V), keeps T = 1 JSD in [0, ln 2], \
                  and drops within-tail disagreement when a heavy tail is collapsed (control).",
        residual: worst,
        tolerance: 1e-6,
    }])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{dblock::DblockConfig, train::DefaultTrainBackend, vit::ViTDiTConfig};
    use burn_ndarray::NdArray;
    use rand::{rngs::StdRng, SeedableRng};

    type B = DefaultTrainBackend;
    type Plain = NdArray<f32>;

    fn tiny_config() -> ViTDiTConfig {
        ViTDiTConfig::tiny(10)
    }

    #[test]
    fn test_kl_is_zero_for_identical_logits_and_positive_otherwise() {
        // Gibbs' inequality: KL(p || q) >= 0 with equality iff p == q. If this
        // ever fails the distillation objective has a sign or reduction bug.
        let device = Default::default();
        let logits = Tensor::<Plain, 1>::from_floats(
            [2.0f32, -1.0, 0.5, 3.0, 0.0, -2.0].as_slice(),
            &device,
        )
        .reshape([2, 3]);

        let same = soft_target_kl(logits.clone(), logits.clone(), 1.0).into_scalar();
        assert!(same.abs() < 1e-6, "KL(p||p) must vanish, got {same}");

        let other =
            Tensor::<Plain, 1>::from_floats([0.0f32, 0.0, 0.0, 1.0, -1.0, 2.0].as_slice(), &device)
                .reshape([2, 3]);
        let kl = soft_target_kl(logits, other, 1.0).into_scalar();
        assert!(
            kl > 0.0,
            "KL between different distributions must be positive: {kl}"
        );
    }

    #[test]
    fn test_kl_temperature_scaling_is_asymptotically_invariant() {
        // The T^2 factor exists so the soft-target gradient magnitude does not
        // collapse as T grows. Concretely: T^2 * KL(p_T || q_T) tends to a
        // finite non-zero limit, whereas the unscaled KL would fall off like
        // 1/T^2.
        let device = Default::default();
        let a = Tensor::<Plain, 1>::from_floats([2.0f32, -1.0, 0.5].as_slice(), &device)
            .reshape([1, 3]);
        let b = Tensor::<Plain, 1>::from_floats([0.0f32, 1.0, -0.5].as_slice(), &device)
            .reshape([1, 3]);

        let k4 = soft_target_kl(a.clone(), b.clone(), 4.0).into_scalar();
        let k8 = soft_target_kl(a.clone(), b.clone(), 8.0).into_scalar();
        let k16 = soft_target_kl(a, b, 16.0).into_scalar();

        assert!(k4 > 0.0 && k8 > 0.0 && k16 > 0.0);
        // Successive doublings must converge, not decay by 4x each time.
        let drift = (k16 - k8).abs() / k8;
        assert!(
            drift < 0.05,
            "scaled KL should stabilize with T, drift = {drift}"
        );
    }

    #[test]
    fn test_distillation_of_a_model_against_itself_has_no_response_loss() -> anyhow::Result<()> {
        // A model is a perfect student of itself: with identical weights the
        // KL and latent terms of a single-substep configuration must vanish.
        // This pins that the two paths really evaluate the same function.
        let device = Default::default();
        let model = DblockClassifier::<B>::new(
            &tiny_config(),
            &DblockConfig {
                num_blocks: 2,
                ..DblockConfig::default()
            },
            &device,
        )?;
        let pixels = Tensor::<B, 4>::zeros([2, 3, 32, 32], &device);
        let labels = Tensor::<B, 1, Int>::from_ints([1i64, 4].as_slice(), &device);

        let config = DistillConfig {
            teacher_substeps: 1,
            hard_label_weight: 0.0,
            gamma: 0.0,
            ..DistillConfig::default()
        };
        let mut rng = StdRng::seed_from_u64(11);
        let (_, metrics) = model.distill_step(&model, &pixels, labels, &config, &mut rng);

        assert!(
            metrics.kl.abs() < 1e-5,
            "self-distillation KL must vanish: {}",
            metrics.kl
        );
        assert!(
            metrics.latent_mse.abs() < 1e-6,
            "one teacher substep must equal the student's single step: {}",
            metrics.latent_mse
        );
        assert_eq!(metrics.steps_saved, 0);
        Ok(())
    }

    #[test]
    fn test_multiple_teacher_substeps_produce_a_real_target() -> anyhow::Result<()> {
        // With more teacher substeps the single-step student can no longer be
        // exact, so the latent term must become non-trivial -- otherwise the
        // objective would be vacuous.
        let device = Default::default();
        let model = DblockClassifier::<B>::new(
            &tiny_config(),
            &DblockConfig {
                num_blocks: 2,
                ..DblockConfig::default()
            },
            &device,
        )?;
        let pixels = Tensor::<B, 4>::ones([2, 3, 32, 32], &device);
        let labels = Tensor::<B, 1, Int>::from_ints([1i64, 4].as_slice(), &device);

        let config = DistillConfig {
            teacher_substeps: 4,
            gamma: 0.0,
            ..DistillConfig::trajectory_only(4)
        };
        let mut rng = StdRng::seed_from_u64(3);
        let (_, metrics) = model.distill_step(&model, &pixels, labels, &config, &mut rng);
        assert!(
            metrics.latent_mse > 0.0,
            "4 teacher substeps should not match 1 student step"
        );
        assert_eq!(metrics.steps_saved, 3);
        Ok(())
    }

    #[test]
    fn test_distillation_gradients_reach_only_the_student() -> anyhow::Result<()> {
        use burn_optim::GradientsParams;

        type A = DefaultTrainBackend;
        let device = Default::default();
        let teacher = DblockClassifier::<A>::new(
            &tiny_config(),
            &DblockConfig {
                num_blocks: 2,
                ..DblockConfig::default()
            },
            &device,
        )?;
        let student = DblockClassifier::<A>::new(
            &tiny_config(),
            &DblockConfig {
                num_blocks: 2,
                ..DblockConfig::default()
            },
            &device,
        )?;
        let pixels =
            Tensor::<A, 4>::random([2, 3, 32, 32], Distribution::Uniform(-0.5, 0.5), &device);
        let labels = Tensor::<A, 1, Int>::from_ints([0i64, 7].as_slice(), &device);

        let mut rng = StdRng::seed_from_u64(5);
        let (loss, metrics) = student.distill_step(
            &teacher,
            &pixels,
            labels,
            &DistillConfig::default(),
            &mut rng,
        );
        assert!(metrics.loss.is_finite());

        let grads = loss.backward();
        // The teacher is detached, so collecting gradients against it must
        // yield nothing to update; the student must receive some.
        let student_grads = GradientsParams::from_grads(grads, &student);
        assert!(
            !student_grads.is_empty(),
            "the student must receive gradients"
        );

        // Re-run to get a fresh graph, then check the teacher side.
        let mut rng = StdRng::seed_from_u64(5);
        let (loss, _) = student.distill_step(
            &teacher,
            &pixels,
            Tensor::<A, 1, Int>::from_ints([0i64, 7].as_slice(), &device),
            &DistillConfig::default(),
            &mut rng,
        );
        let teacher_grads = GradientsParams::from_grads(loss.backward(), &teacher);
        assert!(
            teacher_grads.is_empty(),
            "no gradient may reach the frozen teacher"
        );
        Ok(())
    }

    #[test]
    fn test_distill_certificate_checks_pass() -> anyhow::Result<()> {
        let certs = certificate_checks()?;
        assert!(!certs.is_empty());
        for c in certs {
            assert!(
                c.passed(),
                "certificate {}/{} failed: residual={} > tol={}",
                c.group,
                c.name,
                c.residual,
                c.tolerance
            );
        }
        Ok(())
    }

    #[test]
    fn test_try_topk_sparse_kl_rejects_invalid_inputs_and_propagates_grad() -> anyhow::Result<()> {
        let device = Default::default();
        let idx = Tensor::<Plain, 1, Int>::from_ints([0i64, 1].as_slice(), &device).reshape([1, 2]);
        let lp = log_softmax(
            Tensor::<Plain, 1>::from_floats([1.0f32, 0.0, -1.0].as_slice(), &device)
                .reshape([1, 3]),
            1,
        )
        .gather(1, idx.clone());
        let logits = Tensor::<Plain, 1>::from_floats([0.2f32, -0.3, 0.5].as_slice(), &device)
            .reshape([1, 3]);

        for bad_t in [0.0, -1.0, f64::NAN, f64::INFINITY, 1e-300] {
            assert!(
                try_topk_sparse_kl(idx.clone(), lp.clone(), logits.clone(), bad_t, 0.0).is_err()
            );
        }
        for bad_a in [-0.1, 1.1, f64::NAN, f64::INFINITY] {
            assert!(
                try_topk_sparse_kl(idx.clone(), lp.clone(), logits.clone(), 1.0, bad_a).is_err()
            );
        }
        let bad_idx =
            Tensor::<Plain, 1, Int>::from_ints([0i64, 1, 2, 0].as_slice(), &device).reshape([1, 4]);
        let bad_lp =
            Tensor::<Plain, 1>::from_floats([-1.0f32, -1.0, -1.0, -1.0].as_slice(), &device)
                .reshape([1, 4]);
        assert!(try_topk_sparse_kl(bad_idx, bad_lp, logits.clone(), 1.0, 0.5).is_err());
        let wrong_batch =
            Tensor::<Plain, 1, Int>::from_ints([0i64, 1, 0, 1].as_slice(), &device).reshape([2, 2]);
        let wrong_lp =
            Tensor::<Plain, 1>::from_floats([-0.5f32, -0.7, -0.5, -0.7].as_slice(), &device)
                .reshape([2, 2]);
        assert!(try_topk_sparse_kl(wrong_batch, wrong_lp, logits, 1.0, 0.5).is_err());

        // Tail-mass penalty: student shifting mass outside top-k raises loss and
        // receives finite non-zero gradients on all logits (including out-of-top-k).
        let ad_idx = Tensor::<B, 1, Int>::from_ints([0i64, 1].as_slice(), &device).reshape([1, 2]);
        let ad_lp = log_softmax(
            Tensor::<B, 1>::from_floats([2.0f32, 1.0, -10.0].as_slice(), &device).reshape([1, 3]),
            1,
        )
        .gather(1, ad_idx.clone())
        .inner();
        let ad_lp = Tensor::<B, 2>::from_inner(ad_lp);
        for alpha in [0.0f64, 0.5, 1.0] {
            let student = Tensor::<B, 1>::from_floats([0.1f32, -0.2, 2.5].as_slice(), &device)
                .reshape([1, 3])
                .require_grad();
            let loss =
                try_topk_sparse_kl(ad_idx.clone(), ad_lp.clone(), student.clone(), 1.0, alpha)?;
            let val = loss.clone().into_scalar();
            assert!(val.is_finite() && val > 0.0, "alpha={alpha} got {val}");
            let grads = loss.backward();
            let g = student
                .grad(&grads)
                .ok_or_else(|| anyhow::anyhow!("missing student grad for alpha={alpha}"))?;
            let gv: Vec<f32> = g.into_data().convert::<f32>().iter::<f32>().collect();
            assert!(
                gv.iter().all(|x| x.is_finite()) && gv.iter().any(|x| x.abs() > 1e-4),
                "alpha={alpha} invalid grad {gv:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn test_distill_deferred_metrics_match_eager_and_multi_teacher_uses_inner_backend(
    ) -> anyhow::Result<()> {
        let device = Default::default();
        let t1 = DblockClassifier::<B>::new(
            &tiny_config(),
            &DblockConfig {
                num_blocks: 2,
                ..DblockConfig::default()
            },
            &device,
        )?;
        let t2 = DblockClassifier::<B>::new(
            &tiny_config(),
            &DblockConfig {
                num_blocks: 2,
                ..DblockConfig::default()
            },
            &device,
        )?;
        let student = DblockClassifier::<B>::new(
            &tiny_config(),
            &DblockConfig {
                num_blocks: 2,
                ..DblockConfig::default()
            },
            &device,
        )?;
        let pixels =
            Tensor::<B, 4>::random([2, 3, 32, 32], Distribution::Uniform(-0.5, 0.5), &device);
        let labels = Tensor::<B, 1, Int>::from_ints([1i64, 5].as_slice(), &device);
        let config = DistillConfig::default();

        <B as burn::tensor::backend::Backend>::seed(&device, 41);
        let (loss_def, deferred) = student.distill_step_multi_deferred(
            &[(&t1, 0.3), (&t2, 0.7)],
            &pixels,
            labels.clone(),
            &config,
            &mut StdRng::seed_from_u64(19),
        )?;
        // Resolve *after* backward to confirm no autodiff graph is retained.
        let grads = loss_def.backward();
        let m_def = deferred.into_metrics();
        assert!(m_def.loss.is_finite() && m_def.kl >= 0.0);
        assert!(!burn_optim::GradientsParams::from_grads(grads, &student).is_empty());

        <B as burn::tensor::backend::Backend>::seed(&device, 41);
        let (loss_eag, m_eag) = student.distill_step_multi(
            &[(&t1, 0.3), (&t2, 0.7)],
            &pixels,
            labels,
            &config,
            &mut StdRng::seed_from_u64(19),
        )?;
        let g_t1 = burn_optim::GradientsParams::from_grads(loss_eag.backward(), &t1);
        assert!(g_t1.is_empty(), "no gradient may reach teacher 1");
        assert!((m_def.loss - m_eag.loss).abs() < 1e-6);
        assert!((m_def.kl - m_eag.kl).abs() < 1e-6);
        assert!((m_def.latent_mse - m_eag.latent_mse).abs() < 1e-6);
        assert!((m_def.ce - m_eag.ce).abs() < 1e-6);
        assert_eq!(m_def.block_idx, m_eag.block_idx);
        assert_eq!(m_def.steps_saved, m_eag.steps_saved);
        Ok(())
    }
}
