use anyhow::{bail, ensure, Result};
use burn::module::{AutodiffModule, ModuleVisitor, Param};
use burn::tensor::backend::{AutodiffBackend, Backend};
use burn::tensor::Tensor;
use burn_optim::{adaptor::OptimizerAdaptor, AdamW, GradientsParams, Optimizer};
use serde::{Deserialize, Serialize};

/// Retry and acceptance policy for an individual AdamW update.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct VerifiedUpdates {
    /// Additional attempts following the first one.
    pub retries: usize,
    /// Multiplier applied to the step's original rate after each rejection.
    pub backoff: f64,
    /// Maximum increase in clean teacher-forced CE on the same training rows.
    pub max_batch_loss_increase: Option<f64>,
}

impl Default for VerifiedUpdates {
    fn default() -> Self {
        Self {
            retries: 3,
            backoff: 0.5,
            max_batch_loss_increase: None,
        }
    }
}

impl VerifiedUpdates {
    pub(in crate::ncm) fn validate(self) -> Result<()> {
        ensure!(
            self.retries <= 16,
            "verified update retries must be at most 16"
        );
        ensure!(
            (0.0..1.0).contains(&self.backoff) && self.backoff > 0.0,
            "verified update backoff must be strictly between 0 and 1"
        );
        if let Some(limit) = self.max_batch_loss_increase {
            ensure!(
                limit.is_finite() && limit >= 0.0,
                "maximum batch loss increase must be finite and nonnegative"
            );
        }
        Ok(())
    }
}

type Adam<B, M> = OptimizerAdaptor<AdamW, M, B>;
type AdamRecord<B, M> = <Adam<B, M> as Optimizer<M, B>>::Record;

pub(in crate::ncm) struct Accepted<B: AutodiffBackend, M: AutodiffModule<B>> {
    pub model: M,
    pub optimizer: Adam<B, M>,
    pub rate: f64,
    pub rejected: usize,
}

/// Apply a single AdamW update without cloning `model`, `optimizer`, or
/// `gradients` when no batch-loss gate and no retries are requested.
///
/// The post-step finiteness and learning-rate checks still run. Any policy
/// with retries or a batch-loss limit falls back to [`apply`].
pub(in crate::ncm) fn apply_owned<B, M, F>(
    model: M,
    mut optimizer: Adam<B, M>,
    gradients: GradientsParams,
    rate: f64,
    policy: VerifiedUpdates,
    batch_loss: F,
) -> Result<Accepted<B, M>>
where
    B: AutodiffBackend<FloatElem = f32>,
    M: AutodiffModule<B>,
    F: Fn(&M) -> Result<f64>,
{
    if policy.max_batch_loss_increase.is_none() && policy.retries == 0 {
        let model = optimizer.step(rate, model, gradients);
        if let Some(reason) = invalid_state(&model, &optimizer).or_else(|| {
            (!rate.is_finite() || rate <= 0.0).then(|| format!("invalid retry rate {rate}"))
        }) {
            bail!("update rejected after 1 attempts: {reason}");
        }
        return Ok(Accepted {
            model,
            optimizer,
            rate,
            rejected: 0,
        });
    }
    apply(&model, &optimizer, &gradients, rate, policy, batch_loss)
}

pub(in crate::ncm) fn apply<B, M, F>(
    model: &M,
    optimizer: &Adam<B, M>,
    gradients: &GradientsParams,
    rate: f64,
    policy: VerifiedUpdates,
    batch_loss: F,
) -> Result<Accepted<B, M>>
where
    B: AutodiffBackend<FloatElem = f32>,
    M: AutodiffModule<B>,
    F: Fn(&M) -> Result<f64>,
{
    let baseline = policy
        .max_batch_loss_increase
        .map(|_| batch_loss(model))
        .transpose()?;
    if let Some(loss) = baseline {
        ensure!(loss.is_finite(), "non-finite baseline batch loss {loss}");
    }
    let mut rate = rate;
    for rejected in 0..=policy.retries {
        let mut candidate_optimizer = optimizer.clone();
        let mut copy = CopyGradients::<B> {
            source: gradients,
            output: GradientsParams::new(),
            backend: std::marker::PhantomData,
        };
        model.visit(&mut copy);
        let candidate = candidate_optimizer.step(rate, model.clone(), copy.output);
        let rejection = invalid_state(&candidate, &candidate_optimizer).or_else(|| {
            (!rate.is_finite() || rate <= 0.0).then(|| format!("invalid retry rate {rate}"))
        });
        let rejection = match (rejection, baseline, policy.max_batch_loss_increase) {
            (None, Some(before), Some(limit)) => {
                let after = batch_loss(&candidate)?;
                (!after.is_finite() || after - before > limit).then(|| {
                    format!("batch CE {before:.6} -> {after:.6} exceeds allowed increase {limit}")
                })
            }
            (reason, _, _) => reason,
        };
        if let Some(reason) = rejection {
            if rejected == policy.retries {
                bail!("update rejected after {} attempts: {reason}", rejected + 1);
            }
            rate *= policy.backoff;
        } else {
            return Ok(Accepted {
                model: candidate,
                optimizer: candidate_optimizer,
                rate,
                rejected,
            });
        }
    }
    bail!("verified update exhausted its retry budget")
}

pub(in crate::ncm) fn invalid_state<B, M>(model: &M, optimizer: &Adam<B, M>) -> Option<String>
where
    B: AutodiffBackend<FloatElem = f32>,
    M: AutodiffModule<B>,
{
    let record = optimizer.to_record();
    let mut visitor = StateCheck::<B, M> {
        record: &record,
        weights: 0,
        moments: 0,
    };
    model.visit(&mut visitor);
    (visitor.weights + visitor.moments != 0).then(|| {
        format!(
            "non-finite values in {} parameter tensors and {} AdamW states",
            visitor.weights, visitor.moments
        )
    })
}

fn finite<B: Backend<FloatElem = f32>, const D: usize>(tensor: Tensor<B, D>) -> bool {
    let check: f32 = (tensor.clone() - tensor).abs().sum().into_scalar();
    check.is_finite()
}

struct StateCheck<'a, B: AutodiffBackend, M: AutodiffModule<B>> {
    record: &'a AdamRecord<B, M>,
    weights: usize,
    moments: usize,
}

impl<B, M> ModuleVisitor<B> for StateCheck<'_, B, M>
where
    B: AutodiffBackend<FloatElem = f32>,
    M: AutodiffModule<B>,
{
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<B, D>>) {
        if !finite(param.val().inner()) {
            self.weights += 1;
        }
        if let Some(record) = self.record.get(&param.id) {
            let state = record.clone().into_state::<D>().momentum;
            if !finite(state.moment_1)
                || !finite(state.moment_2)
                || state.max_moment_2.is_some_and(|max| !finite(max))
            {
                self.moments += 1;
            }
        }
    }
}

struct CopyGradients<'a, B: AutodiffBackend> {
    source: &'a GradientsParams,
    output: GradientsParams,
    backend: std::marker::PhantomData<B>,
}

impl<B: AutodiffBackend> ModuleVisitor<B> for CopyGradients<'_, B> {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<B, D>>) {
        if let Some(grad) = self.source.get::<B::InnerBackend, D>(param.id) {
            self.output.register(param.id, grad);
        }
    }
}
