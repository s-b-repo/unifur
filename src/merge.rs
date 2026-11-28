//! Weighted averaging of checkpoints (roadmap Phase 29.4) -- "training from
//! several open weights" in the model-soup sense: the parameters of several
//! same-architecture checkpoints are averaged into one starting point.
//!
//! Pairing is by **traversal order**, as the EMA does, because Burn's
//! `load_record` adopts a record's parameter ids and an id-keyed pairing would
//! fail silently across checkpoints. Shapes are checked at every parameter.
//! Merging is linear, and a merge of identical checkpoints is the identity to
//! the bit whenever the normalized weights are exact in `f32` (two equal
//! weights, say: `0.5 x + 0.5 x == x`) -- both certified for that case. With
//! weights like thirds the result can differ from the input in the last bit.

use anyhow::Context;
use burn::{
    module::{Module, ModuleMapper, ModuleVisitor, Param},
    tensor::{backend::Backend, Tensor, TensorData},
};

/// The parameters of one module, in traversal order.
#[derive(Debug, Clone)]
pub struct ParamSnapshot {
    values: Vec<TensorData>,
}

impl ParamSnapshot {
    pub fn of<B: Backend<FloatElem = f32>, M: Module<B>>(module: &M) -> Self {
        let mut visitor = Collector { values: Vec::new() };
        module.visit(&mut visitor);
        Self {
            values: visitor.values,
        }
    }

    pub fn len(&self) -> usize {
        self.values.len()
    }

    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
}

struct Collector {
    values: Vec<TensorData>,
}

impl<B: Backend<FloatElem = f32>> ModuleVisitor<B> for Collector {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<B, D>>) {
        self.values.push(param.val().into_data());
    }
}

struct Averager<B: Backend> {
    others: Vec<ParamSnapshot>,
    weights: Vec<f32>,
    cursor: usize,
    /// The first mismatch met during traversal. `ModuleMapper` cannot
    /// return an error, so it is recorded here and raised by `merge_into`
    /// once the traversal is over; the parameters after it are left as the
    /// template's.
    error: Option<anyhow::Error>,
    _backend: std::marker::PhantomData<B>,
}

impl<B: Backend<FloatElem = f32>> ModuleMapper<B> for Averager<B> {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<B, D>>) -> Param<Tensor<B, D>> {
        let idx = self.cursor;
        self.cursor += 1;
        if self.error.is_some() {
            return param;
        }
        let base = param.val();
        let device = base.device();
        let mut acc = base.clone().mul_scalar(self.weights[0]);
        for (k, other) in self.others.iter().enumerate() {
            let Some(data) = other.values.get(idx) else {
                self.error = Some(anyhow::anyhow!(
                    "checkpoint {} has fewer parameters than the template",
                    k + 1
                ));
                return param;
            };
            if base.shape() != data.shape.clone() {
                self.error = Some(anyhow::anyhow!(
                    "checkpoint {} differs in shape at parameter {idx}: template {:?}, checkpoint {:?}",
                    k + 1,
                    base.shape(),
                    data.shape
                ));
                return param;
            }
            acc = acc
                + Tensor::<B, D>::from_data(data.clone(), &device).mul_scalar(self.weights[k + 1]);
        }
        // `map` keeps the parameter id; the merged module can then load into
        // and be loaded from records exactly as the template could.
        let require_grad = param.is_require_grad();
        param.map(|_| acc.detach()).set_require_grad(require_grad)
    }
}

/// `weights[0] * base + sum_k weights[k+1] * others[k]`, parameter by
/// parameter. Weights must be positive and are normalized to sum to 1.
pub fn merge_into<B: Backend<FloatElem = f32>, M: Module<B>>(
    base: M,
    others: &[ParamSnapshot],
    weights: &[f64],
) -> anyhow::Result<M> {
    anyhow::ensure!(
        weights.len() == others.len() + 1,
        "{} weight(s) for {} checkpoint(s)",
        weights.len(),
        others.len() + 1
    );
    anyhow::ensure!(
        weights.iter().all(|w| w.is_finite() && *w > 0.0),
        "merge weights must be positive: {weights:?}"
    );
    let total: f64 = weights.iter().sum();
    let expected = ParamSnapshot::of::<B, M>(&base).len();
    for (k, other) in others.iter().enumerate() {
        anyhow::ensure!(
            other.len() == expected,
            "checkpoint {} has {} parameters, the template has {expected}",
            k + 1,
            other.len()
        );
    }
    let mut mapper = Averager::<B> {
        others: others.to_vec(),
        weights: weights.iter().map(|w| (w / total) as f32).collect(),
        cursor: 0,
        error: None,
        _backend: std::marker::PhantomData,
    };
    let merged = base.map(&mut mapper);
    if let Some(err) = mapper.error {
        return Err(err);
    }
    anyhow::ensure!(
        mapper.cursor == expected,
        "visited {} of {expected} parameters",
        mapper.cursor
    );
    Ok(merged)
}

/// Load every checkpoint into a copy of `template`, average them with
/// `weights`, and return the merge with the parents' canonical hashes.
pub fn merge_checkpoints<B: Backend<FloatElem = f32>, M: Module<B> + Clone>(
    template: M,
    paths: &[std::path::PathBuf],
    weights: &[f64],
    device: &B::Device,
) -> anyhow::Result<(M, Vec<String>)> {
    anyhow::ensure!(!paths.is_empty(), "nothing to merge");
    let mut loaded = Vec::with_capacity(paths.len());
    let mut hashes = Vec::with_capacity(paths.len());
    for path in paths {
        let model = crate::checkpoint::load::<B, M>(template.clone(), path, device)
            .with_context(|| format!("load {}", path.display()))?;
        hashes.push(crate::checkpoint::canonical_hash_hex::<B, M>(&model));
        loaded.push(model);
    }
    let base = loaded.remove(0);
    let others: Vec<ParamSnapshot> = loaded.iter().map(ParamSnapshot::of::<B, M>).collect();
    Ok((merge_into::<B, M>(base, &others, weights)?, hashes))
}

/// Hint for the CLI: which parents produced a merge.
pub fn describe(hashes: &[String], weights: &[f64]) -> String {
    let total: f64 = weights.iter().sum();
    hashes
        .iter()
        .zip(weights)
        .map(|(h, w)| format!("{:.3} x {}", w / total, &h[..16.min(h.len())]))
        .collect::<Vec<_>>()
        .join(" + ")
}

/// Every parameter of `module` as a flat `f32` vector, for tests.
pub fn flatten<B: Backend<FloatElem = f32>, M: Module<B>>(module: &M) -> Vec<f32> {
    ParamSnapshot::of::<B, M>(module)
        .values
        .iter()
        .flat_map(|d| {
            d.clone()
                .convert::<f32>()
                .iter::<f32>()
                .collect::<Vec<f32>>()
        })
        .collect()
}

// ------------------------------------------------ specialist merging (as-05) --

/// How to merge field specialists fine-tuned from one base `theta0` (alien
/// set as-05). Every rule acts on the task vectors `D_f = theta_f - theta0`,
/// elementwise, in `f64`:
///
/// ```text
/// Mean                 theta0 + (sum_f D_f) / F
/// TaskArithmetic{s}    theta0 + s sum_f D_f
/// Ties{rho, s}         theta0 + s * disjoint-mean of the top-rho-by-|D_f| entries
///                      whose sign agrees with sign(sum_f trimmed D_f)
/// Weighted{a, e, g}    theta0 + sum_f w_f D_f / sum_f w_f,   w_f = (m_f + e)^a
/// ```
///
/// `m_f` is a diagonal Fisher estimate per specialist: the exact empirical
/// Fisher (Fisher merging), or AdamW's bias-corrected second moment `v_f /
/// (1 - beta2^t)`, which training already paid for ([`adam_second_moments`]).
/// With `g` (the TIES sign guard) entries whose sign disagrees with the
/// weighted majority are left out of both sums.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum MergeRule {
    Mean,
    TaskArithmetic {
        scale: f64,
    },
    Ties {
        density: f64,
        scale: f64,
    },
    Weighted {
        alpha: f64,
        eps: f64,
        sign_guard: bool,
    },
}

impl MergeRule {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Mean => "mean",
            Self::TaskArithmetic { .. } => "task-arithmetic",
            Self::Ties { .. } => "ties",
            Self::Weighted { .. } => "weighted",
        }
    }
}

/// Merge flat parameter vectors (every parameter of a model in traversal
/// order, as [`flatten`] lays them out) under `rule`. `moments` holds one
/// diagonal Fisher estimate per specialist and is required by
/// [`MergeRule::Weighted`] alone.
pub fn merge_vectors(
    rule: &MergeRule,
    base: &[f32],
    specialists: &[&[f32]],
    moments: Option<&[&[f32]]>,
) -> anyhow::Result<Vec<f32>> {
    let p = base.len();
    let f = specialists.len();
    anyhow::ensure!(f > 0, "nothing to merge");
    anyhow::ensure!(
        specialists.iter().all(|s| s.len() == p),
        "every specialist must have the base's {p} parameters"
    );
    let delta = |k: usize, i: usize| -> f64 { f64::from(specialists[k][i]) - f64::from(base[i]) };
    match *rule {
        MergeRule::Mean => {
            let inv = 1.0 / f as f64;
            Ok((0..p)
                .map(|i| {
                    let sum: f64 = (0..f).map(|k| delta(k, i)).sum();
                    (f64::from(base[i]) + sum * inv) as f32
                })
                .collect())
        }
        MergeRule::TaskArithmetic { scale } => {
            anyhow::ensure!(
                scale.is_finite(),
                "the task-arithmetic scale must be finite"
            );
            Ok((0..p)
                .map(|i| {
                    let sum: f64 = (0..f).map(|k| delta(k, i)).sum();
                    (f64::from(base[i]) + scale * sum) as f32
                })
                .collect())
        }
        MergeRule::Ties { density, scale } => {
            anyhow::ensure!(
                density.is_finite() && density > 0.0 && density <= 1.0,
                "the TIES density must lie in (0, 1], got {density}"
            );
            anyhow::ensure!(scale.is_finite(), "the TIES scale must be finite");
            // Trim: keep each task vector's top `density` fraction by magnitude.
            let keep = ((density * p as f64).ceil() as usize).clamp(1, p.max(1));
            let thresholds: Vec<f64> = (0..f)
                .map(|k| {
                    let mut mags: Vec<f64> = (0..p).map(|i| delta(k, i).abs()).collect();
                    mags.sort_by(|a, b| b.total_cmp(a));
                    mags.get(keep - 1).copied().unwrap_or(0.0)
                })
                .collect();
            let trimmed = |k: usize, i: usize| -> f64 {
                let d = delta(k, i);
                if d.abs() >= thresholds[k] && d != 0.0 {
                    d
                } else {
                    0.0
                }
            };
            Ok((0..p)
                .map(|i| {
                    // Elect: the sign of the summed trimmed entries.
                    let elected: f64 = (0..f).map(|k| trimmed(k, i)).sum();
                    let (mut sum, mut count) = (0.0, 0usize);
                    for k in 0..f {
                        let t = trimmed(k, i);
                        if t != 0.0 && (t > 0.0) == (elected > 0.0) {
                            sum += t;
                            count += 1;
                        }
                    }
                    let merged = if count > 0 { sum / count as f64 } else { 0.0 };
                    (f64::from(base[i]) + scale * merged) as f32
                })
                .collect())
        }
        MergeRule::Weighted {
            alpha,
            eps,
            sign_guard,
        } => {
            let moments = moments.ok_or_else(|| {
                anyhow::anyhow!("a weighted merge needs one moment vector per specialist")
            })?;
            anyhow::ensure!(
                moments.len() == f && moments.iter().all(|m| m.len() == p),
                "{} moment vector(s) for {f} specialist(s) of {p} parameters",
                moments.len()
            );
            anyhow::ensure!(
                alpha.is_finite() && eps.is_finite() && eps >= 0.0,
                "alpha must be finite and eps non-negative"
            );
            let mut out = Vec::with_capacity(p);
            for i in 0..p {
                let w: Vec<f64> = (0..f)
                    .map(|k| (f64::from(moments[k][i]).max(0.0) + eps).powf(alpha))
                    .collect();
                let elected: f64 = (0..f).map(|k| w[k] * delta(k, i)).sum();
                let included = |k: usize| -> bool {
                    !sign_guard || delta(k, i) == 0.0 || (delta(k, i) > 0.0) == (elected > 0.0)
                };
                let total: f64 = (0..f).filter(|k| included(*k)).map(|k| w[k]).sum();
                let merged = if total > 0.0 && total.is_finite() {
                    (0..f)
                        .filter(|k| included(*k))
                        .map(|k| (w[k] / total) * delta(k, i))
                        .sum::<f64>()
                } else {
                    // No weight anywhere: the plain mean of what is included.
                    let n = (0..f).filter(|k| included(*k)).count().max(1);
                    (0..f)
                        .filter(|k| included(*k))
                        .map(|k| delta(k, i))
                        .sum::<f64>()
                        / n as f64
                };
                out.push((f64::from(base[i]) + merged) as f32);
            }
            Ok(out)
        }
    }
}

/// Write `flat` (traversal order, as [`flatten`] reads it) back into
/// `template`'s parameters, keeping their ids.
pub fn unflatten_into<B: Backend<FloatElem = f32>, M: Module<B>>(
    template: M,
    flat: &[f32],
) -> anyhow::Result<M> {
    struct Writer<'a, B: Backend> {
        flat: &'a [f32],
        cursor: usize,
        error: Option<anyhow::Error>,
        _backend: std::marker::PhantomData<B>,
    }
    impl<B: Backend<FloatElem = f32>> ModuleMapper<B> for Writer<'_, B> {
        fn map_float<const D: usize>(&mut self, param: Param<Tensor<B, D>>) -> Param<Tensor<B, D>> {
            if self.error.is_some() {
                return param;
            }
            let value = param.val();
            let shape = value.shape();
            let n = shape.num_elements();
            let Some(slice) = self.flat.get(self.cursor..self.cursor + n) else {
                self.error = Some(anyhow::anyhow!(
                    "{} values cannot fill the template",
                    self.flat.len()
                ));
                return param;
            };
            self.cursor += n;
            let next =
                Tensor::<B, D>::from_data(TensorData::new(slice.to_vec(), shape), &value.device());
            let require_grad = param.is_require_grad();
            param.map(|_| next).set_require_grad(require_grad)
        }
    }
    let mut writer = Writer::<B> {
        flat,
        cursor: 0,
        error: None,
        _backend: std::marker::PhantomData,
    };
    let out = template.map(&mut writer);
    if let Some(err) = writer.error {
        return Err(err);
    }
    anyhow::ensure!(
        writer.cursor == flat.len(),
        "the template holds {} values, {} were given",
        writer.cursor,
        flat.len()
    );
    Ok(out)
}

/// AdamW's `beta2` in the LM trainer (Burn's `AdamWConfig` default; the
/// trainer sets only the weight decay).
pub const ADAMW_BETA2: f64 = 0.999;

/// Per-parameter moment lookups for [`adam_second_moments`].
struct MomentVisitor<'a, B: burn::tensor::backend::AutodiffBackend> {
    lookup: &'a dyn Fn(
        &burn::module::ParamId,
    ) -> Option<burn::optim::record::AdaptorRecord<burn::optim::AdamW, B>>,
    beta2: f64,
    out: Vec<f32>,
    missing: usize,
}

impl<B: burn::tensor::backend::AutodiffBackend<FloatElem = f32>> ModuleVisitor<B>
    for MomentVisitor<'_, B>
{
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<B, D>>) {
        let n = param.val().shape().num_elements();
        match (self.lookup)(&param.id) {
            Some(record) => {
                let state = record.into_state::<D>();
                let t = state.momentum.time as f64;
                let correction = 1.0 - self.beta2.powf(t);
                let v = state
                    .momentum
                    .moment_2
                    .into_data()
                    .convert::<f32>()
                    .iter::<f32>()
                    .map(|x| {
                        if correction > 0.0 {
                            (f64::from(x) / correction) as f32
                        } else {
                            0.0
                        }
                    })
                    .collect::<Vec<f32>>();
                self.out.extend(v);
            }
            None => {
                // A parameter the optimizer never stepped carries no evidence.
                self.missing += 1;
                self.out.extend(std::iter::repeat_n(0.0, n));
            }
        }
    }
}

/// The bias-corrected AdamW second moment `v / (1 - beta2^t)` of every
/// parameter of `model` (traversal order), read from the optimizer record
/// saved beside `model_path` by `lm train`. Returns the flat moments and the
/// number of parameters the record had no state for (left at zero).
pub fn adam_second_moments<B: burn::tensor::backend::AutodiffBackend<FloatElem = f32>>(
    model: &crate::lm::LanguageModel<B>,
    model_path: &std::path::Path,
    device: &B::Device,
) -> anyhow::Result<(Vec<f32>, usize)> {
    use burn::optim::Optimizer;
    let state = crate::checkpoint::TrainState::for_model(model_path)?.ok_or_else(|| {
        anyhow::anyhow!("{} has no training state beside it", model_path.display())
    })?;
    let file = state.optimizer.as_ref().ok_or_else(|| {
        anyhow::anyhow!(
            "the training state of {} holds no optimizer record",
            model_path.display()
        )
    })?;
    let dir = crate::checkpoint::TrainState::dir_for(model_path);
    let mut optim = burn::optim::AdamWConfig::new().init::<B, crate::lm::LanguageModel<B>>();
    let record = crate::checkpoint::load_record::<B, _>(&dir, file, device)?;
    optim = optim.load_record(record);
    let records = optim.to_record();
    let lookup = |id: &burn::module::ParamId| records.get(id).cloned();
    let mut visitor = MomentVisitor::<B> {
        lookup: &lookup,
        beta2: ADAMW_BETA2,
        out: Vec::new(),
        missing: 0,
    };
    model.visit(&mut visitor);
    Ok((visitor.out, visitor.missing))
}

/// Every parameter's gradient (traversal order; zero where the loss does not
/// reach), flattened.
struct FlatGrads<'a, B: burn::tensor::backend::AutodiffBackend> {
    grads: &'a burn::optim::GradientsParams,
    out: Vec<f32>,
    _backend: std::marker::PhantomData<B>,
}

impl<B: burn::tensor::backend::AutodiffBackend<FloatElem = f32>> ModuleVisitor<B>
    for FlatGrads<'_, B>
{
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<B, D>>) {
        match self.grads.get::<B::InnerBackend, D>(param.id) {
            Some(g) => self
                .out
                .extend(g.into_data().convert::<f32>().iter::<f32>()),
            None => self
                .out
                .extend(std::iter::repeat_n(0.0, param.val().shape().num_elements())),
        }
    }
}

/// The exact diagonal empirical Fisher of `model` over `windows`: the mean
/// over windows of the squared gradient of each window's mean next-token
/// NLL, one backward per window (Fisher merging's weight).
pub fn empirical_fisher<B: burn::tensor::backend::AutodiffBackend<FloatElem = f32>>(
    model: &crate::lm::LanguageModel<B>,
    windows: &[Vec<u16>],
    device: &B::Device,
) -> anyhow::Result<Vec<f32>> {
    anyhow::ensure!(!windows.is_empty(), "the Fisher needs at least one window");
    let mut acc: Vec<f64> = Vec::new();
    for window in windows {
        anyhow::ensure!(window.len() >= 2, "a window needs a target");
        let ids: Vec<i64> = window.iter().map(|t| i64::from(*t)).collect();
        let tokens = Tensor::<B, 1, burn::tensor::Int>::from_ints(ids.as_slice(), device)
            .reshape([1, window.len()]);
        let logits = model.forward(model.window_inputs(&tokens)?).logits;
        let loss = crate::lm::window_nll(logits, tokens).sum();
        let grads = burn::optim::GradientsParams::from_grads(loss.backward(), model);
        let mut flat = FlatGrads::<B> {
            grads: &grads,
            out: Vec::new(),
            _backend: std::marker::PhantomData,
        };
        model.visit(&mut flat);
        if acc.is_empty() {
            acc = vec![0.0; flat.out.len()];
        }
        anyhow::ensure!(acc.len() == flat.out.len(), "gradient length changed");
        for (a, g) in acc.iter_mut().zip(&flat.out) {
            *a += f64::from(*g) * f64::from(*g);
        }
    }
    let n = windows.len() as f64;
    Ok(acc.into_iter().map(|a| (a / n) as f32).collect())
}

/// Certificates (group `merge`) for [`merge_vectors`], each with a control
/// that must fail it.
pub fn certificate_checks() -> anyhow::Result<Vec<crate::verify::Certificate>> {
    let cert = |name: &'static str, theorem: &'static str, residual: f64, tolerance: f64| {
        crate::verify::Certificate {
            group: "merge",
            name,
            theorem,
            residual,
            tolerance,
        }
    };
    let (equal, one, hull) = weighted_merge_residuals()?;
    Ok(vec![
        cert(
            "equal_moments_give_the_plain_mean",
            "With identical moments the moment-weighted merge equals the plain mean of the task \
             vectors bit for bit: two specialists at alpha 1 and 1/2, four at alpha 1 (control: \
             unequal moments differ).",
            equal,
            0.0,
        ),
        cert(
            "one_specialist_is_returned_exactly",
            "Merging a single specialist under the weighted, mean and task-arithmetic (scale 1) \
             rules returns it bit for bit (control: task arithmetic at scale 1/2 does not).",
            one,
            0.0,
        ),
        cert(
            "weighted_merge_stays_in_the_convex_hull",
            "Elementwise, the moment-weighted merge of three specialists lies between the \
             smallest and the largest specialist value, after the f32 rounding the model \
             stores (control: task arithmetic at scale 1 leaves the hull).",
            hull,
            0.0,
        ),
    ])
}

fn weighted_merge_residuals() -> anyhow::Result<(f64, f64, f64)> {
    use rand::{Rng, SeedableRng};
    let mut rng = rand_chacha::ChaCha12Rng::seed_from_u64(17);
    let p = 257;
    let mut draw = |scale: f32| -> Vec<f32> {
        (0..p)
            .map(|_| (rng.random::<f32>() * 2.0 - 1.0) * scale)
            .collect()
    };
    let base = draw(1.0);
    let specs: Vec<Vec<f32>> = (0..4)
        .map(|_| base.iter().zip(draw(0.1)).map(|(b, d)| b + d).collect())
        .collect();
    let moment: Vec<f32> = draw(1.0).iter().map(|v| v.abs() + 1e-3).collect();
    let other: Vec<f32> = draw(1.0).iter().map(|v| v.abs() + 1e-3).collect();
    let bits_differ = |a: &[f32], b: &[f32]| -> f64 {
        a.iter()
            .zip(b)
            .filter(|(x, y)| x.to_bits() != y.to_bits())
            .count() as f64
    };
    let weighted = |alpha: f64| MergeRule::Weighted {
        alpha,
        eps: 0.0,
        sign_guard: false,
    };

    // Equal moments == the plain mean.
    let mut equal = 0.0;
    for (count, alpha) in [(2usize, 1.0), (2, 0.5), (4, 1.0)] {
        let s: Vec<&[f32]> = specs.iter().take(count).map(Vec::as_slice).collect();
        let m: Vec<&[f32]> = vec![moment.as_slice(); count];
        let merged = merge_vectors(&weighted(alpha), &base, &s, Some(&m))?;
        let mean = merge_vectors(&MergeRule::Mean, &base, &s, None)?;
        equal += bits_differ(&merged, &mean);
    }
    let s2: Vec<&[f32]> = specs.iter().take(2).map(Vec::as_slice).collect();
    let unequal: Vec<&[f32]> = vec![moment.as_slice(), other.as_slice()];
    let control = merge_vectors(&weighted(1.0), &base, &s2, Some(&unequal))?;
    let mean2 = merge_vectors(&MergeRule::Mean, &base, &s2, None)?;
    let equal = if bits_differ(&control, &mean2) > 0.0 {
        equal
    } else {
        f64::INFINITY
    };

    // One specialist comes back exactly.
    let first = specs.first().map(Vec::as_slice).unwrap_or(&[]);
    let mut one = 0.0;
    for rule in [
        weighted(1.0),
        weighted(0.5),
        MergeRule::Mean,
        MergeRule::TaskArithmetic { scale: 1.0 },
    ] {
        let merged = merge_vectors(&rule, &base, &[first], Some(&[moment.as_slice()]))?;
        one += bits_differ(&merged, first);
    }
    let half = merge_vectors(
        &MergeRule::TaskArithmetic { scale: 0.5 },
        &base,
        &[first],
        None,
    )?;
    let one = if bits_differ(&half, first) > 0.0 {
        one
    } else {
        f64::INFINITY
    };

    // Convex hull, with three different moment vectors.
    let s3: Vec<&[f32]> = specs.iter().take(3).map(Vec::as_slice).collect();
    let third: Vec<f32> = draw(1.0).iter().map(|v| v * v).collect();
    let m3: Vec<&[f32]> = vec![moment.as_slice(), other.as_slice(), third.as_slice()];
    let outside = |merged: &[f32]| -> f64 {
        let mut worst = 0.0f64;
        for (i, value) in merged.iter().enumerate() {
            let lo = s3.iter().map(|s| s[i]).fold(f32::INFINITY, f32::min);
            let hi = s3.iter().map(|s| s[i]).fold(f32::NEG_INFINITY, f32::max);
            worst = worst.max(f64::from(lo - value)).max(f64::from(value - hi));
        }
        worst
    };
    let mut hull = 0.0f64;
    for alpha in [1.0, 0.5, 2.0] {
        hull = hull.max(outside(&merge_vectors(
            &weighted(alpha),
            &base,
            &s3,
            Some(&m3),
        )?));
    }
    let arithmetic = merge_vectors(&MergeRule::TaskArithmetic { scale: 1.0 }, &base, &s3, None)?;
    let hull = if outside(&arithmetic) > 0.0 {
        hull
    } else {
        f64::INFINITY
    };
    Ok((equal, one, hull))
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::NdArray;
    use burn::nn::LinearConfig;

    type B = NdArray<f32>;

    #[test]
    fn test_merge_is_linear_and_identity_on_equal_inputs() -> anyhow::Result<()> {
        let device = Default::default();
        let a = LinearConfig::new(3, 2).init::<B>(&device);
        let b = LinearConfig::new(3, 2).init::<B>(&device);
        let fa = flatten::<B, _>(&a);
        let fb = flatten::<B, _>(&b);
        assert_ne!(fa, fb, "two inits differ");

        let same = merge_into::<B, _>(a.clone(), &[ParamSnapshot::of::<B, _>(&a)], &[1.0, 1.0])?;
        assert_eq!(
            flatten::<B, _>(&same),
            fa,
            "merging a checkpoint with itself is the identity, bitwise"
        );

        let half = merge_into::<B, _>(a.clone(), &[ParamSnapshot::of::<B, _>(&b)], &[1.0, 1.0])?;
        for ((m, x), y) in flatten::<B, _>(&half).iter().zip(&fa).zip(&fb) {
            assert!(
                (m - 0.5 * (x + y)).abs() <= 1e-6 * (x.abs() + y.abs() + 1.0),
                "{m} vs {}",
                0.5 * (x + y)
            );
        }
        let skewed = merge_into::<B, _>(a.clone(), &[ParamSnapshot::of::<B, _>(&b)], &[3.0, 1.0])?;
        for ((m, x), y) in flatten::<B, _>(&skewed).iter().zip(&fa).zip(&fb) {
            assert!((m - (0.75 * x + 0.25 * y)).abs() <= 1e-6 * (x.abs() + y.abs() + 1.0));
        }
        assert!(
            merge_into::<B, _>(a.clone(), &[], &[1.0, 1.0]).is_err(),
            "weight count must match"
        );
        assert!(merge_into::<B, _>(a, &[ParamSnapshot::of::<B, _>(&b)], &[1.0, -1.0]).is_err());
        Ok(())
    }

    #[test]
    fn test_merge_certificates_pass() -> anyhow::Result<()> {
        for c in certificate_checks()? {
            assert!(
                c.passed(),
                "{}: residual {} > {}",
                c.name,
                c.residual,
                c.tolerance
            );
        }
        Ok(())
    }

    #[test]
    fn test_merge_rules_and_unflatten_round_trip() -> anyhow::Result<()> {
        let base = [0.0f32, 1.0, -1.0, 2.0];
        let a = [1.0f32, 1.0, 0.0, 2.5];
        let b = [-1.0f32, 3.0, 0.0, 2.0];
        let s: [&[f32]; 2] = [&a, &b];
        assert_eq!(
            merge_vectors(&MergeRule::Mean, &base, &s, None)?,
            vec![0.0, 2.0, 0.0, 2.25]
        );
        assert_eq!(
            merge_vectors(&MergeRule::TaskArithmetic { scale: 1.0 }, &base, &s, None)?,
            vec![0.0, 3.0, 1.0, 2.5]
        );
        // TIES at full density: element 0 has deltas +1 and -1, the elected
        // sign is a tie (sum 0, read as negative), so only -1 survives.
        let ties = merge_vectors(
            &MergeRule::Ties {
                density: 1.0,
                scale: 1.0,
            },
            &base,
            &s,
            None,
        )?;
        assert_eq!(ties, vec![-1.0, 3.0, 0.0, 2.5]);
        // A weight of zero on one specialist defers to the other.
        let ma = [1.0f32, 1.0, 1.0, 1.0];
        let mb = [0.0f32, 1.0, 1.0, 0.0];
        let m: [&[f32]; 2] = [&ma, &mb];
        let rule = MergeRule::Weighted {
            alpha: 1.0,
            eps: 0.0,
            sign_guard: false,
        };
        assert_eq!(
            merge_vectors(&rule, &base, &s, Some(&m))?,
            vec![1.0, 2.0, 0.0, 2.5]
        );
        assert!(merge_vectors(&rule, &base, &s, None).is_err());

        let device = Default::default();
        let layer = LinearConfig::new(3, 2).init::<B>(&device);
        let flat = flatten::<B, _>(&layer);
        let doubled: Vec<f32> = flat.iter().map(|v| v * 2.0).collect();
        let back = unflatten_into::<B, _>(layer.clone(), &doubled)?;
        assert_eq!(flatten::<B, _>(&back), doubled);
        assert!(unflatten_into::<B, _>(layer, &doubled[1..]).is_err());
        Ok(())
    }
}
