//! Optimization schedules and convergence aids (roadmap Phase 20).
//!
//! Motivated by a measurement from this repository's own runs: the block owning
//! the lowest-sigma window shows a mean loss around **1900** against roughly
//! **13** for the highest-sigma block — a ~140x imbalance driven entirely by the
//! EDM weight `w(sigma) = (sigma^2 + sigma_d^2) / (sigma sigma_d)^2` exploding
//! as `sigma -> sigma_min`. That is what the objective asks for, but it means
//! the blocks receive wildly different gradient scales, and the run is
//! effectively tuned for whichever block happens to dominate.
//!
//! Four independent levers live here:
//!
//! - [`LrSchedule`] — the learning rate was previously **constant**, which is
//!   the cheapest thing to fix in the whole crate.
//! - [`GradientAccumulator`] — a larger effective batch without the memory.
//! - [`clip_gradients`] — a complement to the existing skip gate: clipping
//!   rescales a step, skipping discards it, and they answer different questions.
//! - [`Ema`] — a shadow copy of the weights that is almost always a better
//!   evaluation model than the raw ones.
//! - [`LossScales`] — per-block loss normalization, which is the direct answer
//!   to the imbalance above.

use burn::{
    module::{AutodiffModule, Module, ModuleMapper, Param},
    tensor::{backend::AutodiffBackend, backend::Backend, Tensor},
};
use burn_optim::GradientsParams;
use serde::{Deserialize, Serialize};

/// How the learning rate varies over a run.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum LrSchedule {
    /// What the crate did before this module existed.
    Constant { lr: f64 },
    /// Linear warmup then cosine decay to `min_lr`.
    ///
    /// Warmup matters more than usual here: block-wise training visits one
    /// block per step, so early large steps land on an essentially untouched
    /// block and are pure noise.
    WarmupCosine {
        peak: f64,
        min_lr: f64,
        warmup_steps: usize,
        total_steps: usize,
    },
    /// Linear warmup then a constant plateau.
    WarmupConstant { peak: f64, warmup_steps: usize },
}

impl Default for LrSchedule {
    fn default() -> Self {
        Self::Constant { lr: 1e-3 }
    }
}

impl LrSchedule {
    /// The standard recipe: 5% of the run spent warming up, decaying to 1% of
    /// the peak.
    pub fn cosine(peak: f64, total_steps: usize) -> Self {
        Self::WarmupCosine {
            peak,
            min_lr: peak * 0.01,
            warmup_steps: (total_steps / 20).max(1),
            total_steps: total_steps.max(1),
        }
    }

    pub fn parse(name: &str, peak: f64, total_steps: usize) -> anyhow::Result<Self> {
        match name {
            "constant" => Ok(Self::Constant { lr: peak }),
            "cosine" => Ok(Self::cosine(peak, total_steps)),
            "warmup" => Ok(Self::WarmupConstant {
                peak,
                warmup_steps: (total_steps / 20).max(1),
            }),
            other => {
                anyhow::bail!("unknown lr schedule '{other}' (expected constant|cosine|warmup)")
            }
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::Constant { .. } => "constant",
            Self::WarmupCosine { .. } => "cosine",
            Self::WarmupConstant { .. } => "warmup",
        }
    }

    /// Learning rate at `step`.
    pub fn at(&self, step: usize) -> f64 {
        match *self {
            Self::Constant { lr } => lr,
            Self::WarmupConstant { peak, warmup_steps } => peak * warmup_factor(step, warmup_steps),
            Self::WarmupCosine {
                peak,
                min_lr,
                warmup_steps,
                total_steps,
            } => {
                if step < warmup_steps {
                    return peak * warmup_factor(step, warmup_steps);
                }
                let decay_steps = total_steps.saturating_sub(warmup_steps).max(1);
                let progress = ((step - warmup_steps) as f64 / decay_steps as f64).min(1.0);
                let cosine = 0.5 * (1.0 + (std::f64::consts::PI * progress).cos());
                min_lr + (peak - min_lr) * cosine
            }
        }
    }

    /// Largest rate the schedule will ever return.
    pub fn peak(&self) -> f64 {
        match *self {
            Self::Constant { lr } => lr,
            Self::WarmupCosine { peak, .. } | Self::WarmupConstant { peak, .. } => peak,
        }
    }
}

/// Warmup ramps over `[0, warmup_steps)` and reaches 1 at `warmup_steps`.
///
/// Step 0 gets a non-zero rate: a first step of exactly zero wastes a batch
/// and, more subtly, leaves the optimizer's moment estimates untouched so the
/// second step behaves like a first one anyway.
fn warmup_factor(step: usize, warmup_steps: usize) -> f64 {
    if warmup_steps == 0 {
        return 1.0;
    }
    ((step + 1) as f64 / warmup_steps as f64).min(1.0)
}

/// Accumulate gradients over several micro-batches before stepping.
///
/// Averaging rather than summing keeps the gradient magnitude independent of
/// the accumulation count, so the learning rate does not need retuning when it
/// changes.
#[derive(Debug)]
pub struct GradientAccumulator {
    every: usize,
    pending: usize,
    /// Running sum of the micro-batch gradients folded in so far.
    ///
    /// This is the whole point of the type, and its absence was a real bug:
    /// counting micro-batches and stepping on every k-th one *discards* the
    /// other k-1 gradients. That is not accumulation, it is a k-fold reduction
    /// in the data each step sees.
    buffer: Option<GradientsParams>,
    /// Micro-batches actually folded into `buffer`. Differs from `pending`
    /// when a step is rejected mid-cycle.
    folded: usize,
}

impl GradientAccumulator {
    pub fn new(every: usize) -> Self {
        Self {
            every: every.max(1),
            pending: 0,
            buffer: None,
            folded: 0,
        }
    }

    pub fn every(&self) -> usize {
        self.every
    }

    pub fn pending(&self) -> usize {
        self.pending
    }

    /// Micro-batches folded into the current cycle.
    pub fn folded(&self) -> usize {
        self.folded
    }

    /// Fold one micro-batch's gradients in and advance the cycle.
    ///
    /// The caller should have scaled the loss by [`Self::loss_scale`] before
    /// the backward pass, so the sum returned when the cycle completes is the
    /// gradient of the mean over all `k * batch_size` samples — exactly what
    /// one `k`-times-larger batch would produce.
    pub fn fold<B, M>(&mut self, grads: GradientsParams, module: &M) -> Cycle
    where
        B: AutodiffBackend<FloatElem = f32>,
        M: AutodiffModule<B>,
    {
        self.buffer = Some(match self.buffer.take() {
            None => grads,
            Some(mut acc) => {
                let mut visitor = SumVisitor::<B> {
                    into: &mut acc,
                    from: grads,
                    _backend: std::marker::PhantomData,
                };
                module.visit(&mut visitor);
                acc
            }
        });
        self.folded += 1;
        self.advance()
    }

    /// Advance the cycle *without* folding anything in.
    ///
    /// Used when a micro-batch is rejected by a quality gate: its gradients are
    /// not trustworthy, but the cycle should still complete rather than stall
    /// forever waiting for a batch that may never come.
    pub fn skip(&mut self) -> Cycle {
        self.advance()
    }

    fn advance(&mut self) -> Cycle {
        self.pending += 1;
        if self.pending < self.every {
            return Cycle::Filling;
        }
        self.pending = 0;
        self.folded = 0;
        Cycle::Ready(self.buffer.take())
    }

    /// Scale a micro-batch's loss so the accumulated total is the mean.
    pub fn loss_scale(&self) -> f64 {
        1.0 / self.every as f64
    }

    /// Whether anything is buffered (a run ending mid-cycle discards it).
    pub fn has_pending(&self) -> bool {
        self.pending > 0
    }
}

/// What one micro-batch did to the accumulation cycle.
///
/// The two states are kept distinct because "the cycle completed" and "there
/// are gradients to step with" are different facts: a cycle in which every
/// micro-batch was rejected by a quality gate completes with nothing to apply.
/// Collapsing them into a single `Option` made the cadence unobservable, which
/// is how the first version of the accumulation certificate ended up unable to
/// see whether the cycle fired at all.
#[derive(Debug)]
pub enum Cycle {
    /// Still filling; nothing to do.
    Filling,
    /// The cycle completed. `Some` carries the summed gradients; `None` means
    /// every micro-batch in it was rejected.
    Ready(Option<GradientsParams>),
}

impl Cycle {
    /// Whether the cycle completed, regardless of whether anything survived.
    pub fn is_ready(&self) -> bool {
        matches!(self, Self::Ready(_))
    }

    /// The summed gradients, if the cycle completed with any.
    pub fn into_gradients(self) -> Option<GradientsParams> {
        match self {
            Self::Filling => None,
            Self::Ready(grads) => grads,
        }
    }
}

/// Adds one `GradientsParams` into another, parameter by parameter.
///
/// A visitor rather than a loop over ids because the rank `D` differs per
/// parameter and only the module traversal knows it — the same reason
/// `ClipVisitor` and `GradNormVisitor` are written this way.
struct SumVisitor<'a, B: AutodiffBackend> {
    into: &'a mut GradientsParams,
    from: GradientsParams,
    _backend: std::marker::PhantomData<B>,
}

impl<B: AutodiffBackend<FloatElem = f32>> burn::module::ModuleVisitor<B> for SumVisitor<'_, B> {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<B, D>>) {
        let Some(addend) = self.from.remove::<B::InnerBackend, D>(param.id) else {
            return;
        };
        // A parameter absent from the accumulator has no gradient yet -- that
        // happens legitimately, since block-wise training only touches the
        // executed span -- so the addend becomes its first contribution.
        let total = match self.into.remove::<B::InnerBackend, D>(param.id) {
            Some(existing) => existing + addend,
            None => addend,
        };
        self.into.register::<B::InnerBackend, D>(param.id, total);
    }
}

/// Over which batch the Switch loss's load fraction `f` is measured
/// (roadmap 23.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum BalanceScope {
    /// `f` from the micro-batch in hand -- what every run did before this
    /// existed, and the setting Zhu et al. show inhibits specialization.
    #[default]
    Micro,
    /// `f` averaged over a window of recent micro-batches (the accumulation
    /// window), with `p` still local. Only the load estimate changes; the
    /// gradient still flows through this micro-batch's routing probabilities.
    Global,
}

impl BalanceScope {
    pub fn parse(name: &str) -> anyhow::Result<Self> {
        match name {
            "micro" => Ok(Self::Micro),
            "global" => Ok(Self::Global),
            other => anyhow::bail!("unknown balance scope {other:?}; expected micro | global"),
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::Micro => "micro",
            Self::Global => "global",
        }
    }
}

/// A sliding window of per-expert load fractions, one window per sparse
/// layer, whose mean stands in for the global-batch `f` (roadmap 23.4).
///
/// The window holds the last `k` micro-batches *including* the current one,
/// so with `k = 1` it is exactly the micro-batch load and the loss reduces to
/// the plain Switch loss -- certified at tolerance zero. `k` is the gradient
/// accumulation count by default: the optimizer step is taken over those
/// micro-batches, so that is the batch the load should be measured over.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GlobalLoad {
    windows: Vec<std::collections::VecDeque<Vec<f32>>>,
    k: usize,
}

impl GlobalLoad {
    pub fn new(k: usize) -> Self {
        Self {
            windows: Vec::new(),
            k: k.max(1),
        }
    }

    pub fn window(&self) -> usize {
        self.k
    }

    /// Fold `load` for sparse layer `layer` in and return the window mean.
    pub fn observe(&mut self, layer: usize, load: &[f32]) -> Vec<f32> {
        while self.windows.len() <= layer {
            self.windows.push(std::collections::VecDeque::new());
        }
        let window = &mut self.windows[layer];
        // An expert count that changed under us (a grown model) invalidates
        // the history: start the window over rather than average mismatched
        // vectors.
        if window
            .front()
            .is_some_and(|front| front.len() != load.len())
        {
            window.clear();
        }
        window.push_back(load.to_vec());
        while window.len() > self.k {
            window.pop_front();
        }
        let n = window.len() as f32;
        let mut mean = vec![0.0f32; load.len()];
        for entry in window.iter() {
            for (m, v) in mean.iter_mut().zip(entry) {
                *m += v / n;
            }
        }
        mean
    }

    /// Micro-batches currently in layer `layer`'s window.
    pub fn filled(&self, layer: usize) -> usize {
        self.windows.get(layer).map_or(0, |w| w.len())
    }
}

/// How the auxiliary balance-loss weight evolves over a run.
///
/// # Why this is not just a constant
///
/// The Switch balance loss is computed over whatever batch the forward pass
/// saw. Zhu et al. (*Demons in the Detail*, 2025) show that computing it per
/// **micro-batch** pushes the router to distribute tokens evenly *within each
/// batch* — and since a micro-batch holds few distinct inputs, that pressure
/// lands on individual sequences and **actively inhibits expert
/// specialization**. Their fix is to compute the loss over the global batch,
/// which needs the per-expert counts to escape the forward pass; this crate
/// cannot do that yet (see the roadmap note).
///
/// Annealing the *weight* is the tractable half of the same idea. Early in a
/// run the balance loss is doing the job it is good at — preventing routing
/// collapse, where one expert wins everything and the rest never receive
/// gradient. Once every expert is alive, that pressure has nothing left to buy
/// and starts costing specialization instead. So: hold it high while collapse
/// is the risk, decay it once it is not.
///
/// [`Self::Constant`] reproduces the old behaviour exactly.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum BalanceSchedule {
    /// One weight for the whole run.
    Constant { weight: f64 },
    /// `start` until `hold_steps`, then decayed geometrically to `end` by
    /// `total_steps`, then held at `end`.
    ///
    /// Geometric rather than linear because the useful range spans orders of
    /// magnitude — a typical run wants `1e-2` early and `1e-4` late, and a
    /// linear ramp between those spends almost all of its steps near the top.
    Anneal {
        start: f64,
        end: f64,
        hold_steps: usize,
        total_steps: usize,
    },
}

impl Default for BalanceSchedule {
    fn default() -> Self {
        Self::Constant { weight: 0.01 }
    }
}

impl BalanceSchedule {
    pub fn constant(weight: f64) -> Self {
        Self::Constant { weight }
    }

    /// Hold `start` for the first tenth of the run, then decay to `end`.
    pub fn anneal(start: f64, end: f64, total_steps: usize) -> Self {
        Self::Anneal {
            start,
            end,
            hold_steps: total_steps / 10,
            total_steps: total_steps.max(1),
        }
    }

    pub fn parse(name: &str, weight: f64, total_steps: usize) -> anyhow::Result<Self> {
        match name {
            "constant" => Ok(Self::constant(weight)),
            // The end point is two decades below the start, which is the range
            // the literature reports as "enough to prevent collapse" versus
            // "small enough not to fight the task loss".
            "anneal" => Ok(Self::anneal(weight, weight * 0.01, total_steps)),
            other => anyhow::bail!("unknown balance schedule '{other}' (expected constant|anneal)"),
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::Constant { .. } => "constant",
            Self::Anneal { .. } => "anneal",
        }
    }

    /// Weight at `step`.
    pub fn at(&self, step: usize) -> f64 {
        match *self {
            Self::Constant { weight } => weight,
            Self::Anneal {
                start,
                end,
                hold_steps,
                total_steps,
            } => {
                if step <= hold_steps {
                    return start;
                }
                let decay_steps = total_steps.saturating_sub(hold_steps).max(1);
                let progress = ((step - hold_steps) as f64 / decay_steps as f64).min(1.0);
                // Geometric interpolation. Guarded because a zero endpoint has
                // no logarithm, and "decay all the way off" is a reasonable
                // thing to ask for.
                if start <= 0.0 || end <= 0.0 {
                    return start + (end - start) * progress;
                }
                (start.ln() + (end.ln() - start.ln()) * progress).exp()
            }
        }
    }

    /// Largest weight the schedule will ever return.
    pub fn peak(&self) -> f64 {
        match *self {
            Self::Constant { weight } => weight,
            Self::Anneal { start, end, .. } => start.max(end),
        }
    }
}

/// Rescale every gradient so their global L2 norm is at most `max_norm`.
///
/// Returns the scale that was applied (`1.0` when no clipping was needed).
///
/// Clipping and the existing skip gate are complements, not alternatives:
/// clipping keeps a step and shrinks it, skipping discards it entirely. In a
/// block-wise loop a *clipped* bad step still writes to that block's
/// parameters, so the gate remains the right tool for a pathological step and
/// clipping the right one for a merely large one.
pub fn clip_gradients<B, M>(
    grads: &mut GradientsParams,
    module: &M,
    total_norm: f32,
    max_norm: f32,
) -> f32
where
    B: AutodiffBackend<FloatElem = f32>,
    M: AutodiffModule<B>,
{
    if !total_norm.is_finite() || total_norm <= max_norm || max_norm <= 0.0 {
        return 1.0;
    }
    let scale = max_norm / total_norm;
    scale_gradients(grads, module, scale);
    scale
}

/// Apply a scalar to every present parameter gradient.
pub(crate) fn scale_gradients<B, M>(grads: &mut GradientsParams, module: &M, scale: f32)
where
    B: AutodiffBackend<FloatElem = f32>,
    M: AutodiffModule<B>,
{
    if scale == 1.0 {
        return;
    }
    let mut visitor = ScaleVisitor::<B> {
        grads,
        scale,
        _backend: std::marker::PhantomData,
    };
    module.visit(&mut visitor);
}

struct ScaleVisitor<'a, B: AutodiffBackend> {
    grads: &'a mut GradientsParams,
    scale: f32,
    _backend: std::marker::PhantomData<B>,
}

impl<B: AutodiffBackend<FloatElem = f32>> burn::module::ModuleVisitor<B> for ScaleVisitor<'_, B> {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<B, D>>) {
        if let Some(grad) = self.grads.remove::<B::InnerBackend, D>(param.id) {
            self.grads
                .register::<B::InnerBackend, D>(param.id, grad.mul_scalar(self.scale));
        }
    }
}

/// Exponential moving average of a module's parameters.
///
/// `shadow <- decay * shadow + (1 - decay) * live`. The averaged weights are
/// usually a better evaluation model than the live ones, because they sit
/// nearer the centre of the basin the optimizer is bouncing around in — which
/// matters more here than usual, since each step moves only one block.
#[derive(Debug, Clone)]
pub struct Ema<M> {
    shadow: M,
    decay: f64,
    updates: usize,
}

impl<M: Clone> Ema<M> {
    /// Start from a copy of the current weights.
    ///
    /// `decay` is clamped to `[0, 1]`: outside that range the recursion either
    /// diverges or inverts the sign of the history.
    pub fn new(module: &M, decay: f64) -> Self {
        Self {
            shadow: module.clone(),
            decay: decay.clamp(0.0, 1.0),
            updates: 0,
        }
    }

    pub fn decay(&self) -> f64 {
        self.decay
    }

    pub fn updates(&self) -> usize {
        self.updates
    }

    /// Rebuild from a restored shadow and its update count (roadmap Phase
    /// 28): a resumed run must continue the average, not restart it from the
    /// live weights, or the warm-up ramp in [`Self::effective_decay`] replays.
    pub fn from_parts(shadow: M, decay: f64, updates: usize) -> Self {
        Self {
            shadow,
            decay: decay.clamp(0.0, 1.0),
            updates,
        }
    }

    pub fn shadow(&self) -> &M {
        &self.shadow
    }

    pub fn into_shadow(self) -> M {
        self.shadow
    }

    /// Effective decay at the current step, with bias correction.
    ///
    /// Early on the shadow is still mostly its initialization, so the nominal
    /// decay would leave it lagging badly. Ramping it in as
    /// `min(decay, (1 + t) / (10 + t))` is the standard correction and makes
    /// the first few hundred steps usable rather than misleading.
    pub fn effective_decay(&self) -> f64 {
        let warm = (1.0 + self.updates as f64) / (10.0 + self.updates as f64);
        self.decay.min(warm)
    }
}

impl<M: Clone> Ema<M> {
    /// Fold the live weights into the shadow.
    ///
    /// The backend is a method-level parameter rather than a field: an `Ema`
    /// is just a shadow copy plus two scalars, and threading a `PhantomData<B>`
    /// through it would make every use site spell the backend twice.
    ///
    /// Everything stays on the device. Each live parameter is held as a
    /// rank-typed `Tensor<B, D>` handle -- a reference-counted clone of the
    /// parameter, not a copy of its data -- and blended into the shadow with
    /// two scalar multiplies and an add. An earlier version read every
    /// parameter back to the host (`into_data`), cloned the bytes, and uploaded
    /// them again (`from_data`): a blocking device round trip and two full
    /// copies of the model on every step. The arithmetic is unchanged, so the
    /// result is bit-identical to that version (certificate
    /// `schedule::ema_on_device_matches_the_host_reference`).
    ///
    /// Lazy parameters: collecting the live handles calls `Param::val` on
    /// every live parameter, which materializes it, *before* the live module
    /// is cloned below, so the clone shares the materialized values instead
    /// of drawing new ones. The shadow is the caller's responsibility; see
    /// [`Self::new`].
    pub fn update<B>(&mut self, live: &M)
    where
        B: Backend<FloatElem = f32>,
        M: Module<B>,
    {
        let decay = self.effective_decay();
        let mut live_params = LiveParams::<B>::collect(live);
        let expected = live_params.len();
        let fault = live_params.fault.take();
        let mut mapper = EmaMapper::<B> {
            live: live_params,
            cursor: 0,
            decay: decay as f32,
            fault,
        };
        // `map` consumes the module, so a placeholder takes its place for the
        // duration. Cloning a module clones tensor handles (reference counts),
        // not tensor data, and the placeholder is overwritten on the next line.
        let shadow = std::mem::replace(&mut self.shadow, live.clone());
        self.shadow = shadow.map(&mut mapper);
        // audit-allow: invariant: the shadow and the live module are the same type, so their traversals pair one to one; a divergence is a programming error
        assert!(
            mapper.fault.is_none() && mapper.cursor == expected,
            "EMA shadow and live module diverged in traversal order: {} \
             (visited {} shadow parameters, the live module has {expected})",
            mapper
                .fault
                .as_deref()
                .unwrap_or("the parameter counts differ"),
            mapper.cursor
        );
        self.updates += 1;
    }
}

/// Live parameter handles in traversal order, bucketed by rank.
///
/// Pairing by **order**, not by `ParamId`. Burn's `load_record` adopts the
/// record's ids, so an id-keyed pairing would silently stop matching the moment
/// either side came from a checkpoint — the EMA would quietly freeze and
/// nothing would look wrong. Traversal order is derived from field declaration
/// order and is identical for two modules of the same type, so it survives that.
///
/// Each bucket is a `Vec<Tensor<B, D>>` holding every rank-`D` parameter in
/// the order visited. The buckets are type-erased only so that buckets of
/// different ranks share one collection; reading one back is a checked
/// downcast to exactly `Vec<Tensor<B, D>>`, so a rank mismatch is a reported
/// fault, never a reinterpretation. `order` records each parameter's rank in
/// traversal order and `next` each bucket's read cursor, so the k-th shadow
/// parameter visited is paired with the k-th live one even where ranks
/// interleave. Any rank, shape or count mismatch is recorded as a fault, and
/// [`Ema::update`] turns it into a panic rather than a wrong blend.
struct LiveParams<B: Backend> {
    buckets: Vec<Option<Box<dyn std::any::Any>>>,
    next: Vec<usize>,
    order: Vec<usize>,
    fault: Option<String>,
    _backend: std::marker::PhantomData<B>,
}

impl<B: Backend> LiveParams<B> {
    fn collect<M: Module<B>>(module: &M) -> Self {
        let mut params = Self {
            buckets: Vec::new(),
            next: Vec::new(),
            order: Vec::new(),
            fault: None,
            _backend: std::marker::PhantomData,
        };
        module.visit(&mut params);
        params
    }

    /// How many float parameters were collected.
    fn len(&self) -> usize {
        self.order.len()
    }

    fn push<const D: usize>(&mut self, tensor: Tensor<B, D>) {
        if self.buckets.len() <= D {
            self.buckets.resize_with(D + 1, || None);
            self.next.resize(D + 1, 0);
        }
        let Some(slot) = self.buckets.get_mut(D) else {
            self.fault
                .get_or_insert_with(|| format!("no rank-{D} bucket after growing to it"));
            return;
        };
        let bucket = slot.get_or_insert_with(|| Box::new(Vec::<Tensor<B, D>>::new()));
        match bucket.downcast_mut::<Vec<Tensor<B, D>>>() {
            Some(tensors) => {
                tensors.push(tensor);
                self.order.push(D);
            }
            None => {
                self.fault.get_or_insert_with(|| {
                    format!("the rank-{D} bucket holds tensors of another rank")
                });
            }
        }
    }

    /// The live handle paired with the `index`-th shadow parameter, which has
    /// rank `D`.
    fn take<const D: usize>(&mut self, index: usize) -> Result<Tensor<B, D>, String> {
        let rank = *self.order.get(index).ok_or_else(|| {
            format!(
                "the shadow has a parameter {index} but the live module has only {}",
                self.order.len()
            )
        })?;
        if rank != D {
            return Err(format!(
                "parameter {index} has rank {D} in the shadow but rank {rank} in the live module"
            ));
        }
        let tensors = self
            .buckets
            .get(D)
            .and_then(Option::as_ref)
            .and_then(|bucket| bucket.downcast_ref::<Vec<Tensor<B, D>>>())
            .ok_or_else(|| format!("no rank-{D} bucket for parameter {index}"))?;
        let cursor = self
            .next
            .get_mut(D)
            .ok_or_else(|| format!("no rank-{D} cursor for parameter {index}"))?;
        let tensor = tensors
            .get(*cursor)
            .cloned()
            .ok_or_else(|| format!("the rank-{D} bucket ran out at parameter {index}"))?;
        *cursor += 1;
        Ok(tensor)
    }
}

impl<B: Backend> burn::module::ModuleVisitor<B> for LiveParams<B> {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<B, D>>) {
        // `val` clones the handle (materializing a lazy parameter); `detach`
        // drops any autodiff graph, so the blend records no backward pass --
        // which the host round trip this replaces did implicitly.
        self.push(param.val().detach());
    }

    fn visit_int<const D: usize>(&mut self, param: &Param<Tensor<B, D, burn::tensor::Int>>) {
        // Materialize any lazy int parameter before `Ema::update` calls
        // `live.clone()`; the returned handle is not needed for EMA blending.
        drop(param.val());
    }
}

struct EmaMapper<B: Backend> {
    live: LiveParams<B>,
    cursor: usize,
    decay: f32,
    fault: Option<String>,
}

impl<B: Backend<FloatElem = f32>> ModuleMapper<B> for EmaMapper<B> {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<B, D>>) -> Param<Tensor<B, D>> {
        let index = self.cursor;
        self.cursor += 1;
        if self.fault.is_some() {
            return param;
        }
        let live = match self.live.take::<D>(index) {
            Ok(live) => live,
            Err(fault) => {
                self.fault = Some(fault);
                return param;
            }
        };
        if param.shape() != live.shape() {
            self.fault = Some(format!(
                "parameter {index} has shape {:?} in the shadow but {:?} in the live module",
                param.shape(),
                live.shape()
            ));
            return param;
        }

        // Consuming the parameter leaves the shadow as the tensor's only
        // owner, so a backend that can blend in place may. `detach` matters on
        // the first update, when the shadow still shares the live module's
        // tracked tensors.
        let current = param.into_value().detach();
        let live = live.to_device(&current.device());
        // `shadow <- decay * shadow + (1 - decay) * live`, exactly as the type
        // documents: `decay` weights the RETAINED shadow. That is the only
        // reading under which the warm-up in `effective_decay` is a bias
        // correction -- early on the effective decay is ~0.1, so the shadow
        // mostly follows the live weights instead of staying pinned to its
        // initialization, and it ramps toward the nominal decay (e.g. 0.999)
        // as the history becomes trustworthy. Weighting the *live* value by
        // `decay` instead (an earlier version did) makes a 0.999 "average" a
        // 0.1% lag behind the live weights -- no averaging at all.
        let blended = current.mul_scalar(self.decay) + live.mul_scalar(1.0 - self.decay);
        Param::from_tensor(blended.detach()).set_require_grad(false)
    }
}

/// Per-block loss normalization (roadmap 20.7).
///
/// Tracks a running mean of each block's loss and rescales future losses by its
/// inverse, so no block dominates the gradient purely because the EDM weight is
/// large in its sigma window. The scale is bounded in both directions: an
/// unbounded reciprocal would let a block whose loss briefly collapses acquire
/// an enormous weight.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LossScales {
    means: Vec<f64>,
    counts: Vec<usize>,
    momentum: f64,
    min_scale: f64,
    max_scale: f64,
}

impl LossScales {
    pub fn new(num_blocks: usize) -> Self {
        Self {
            means: vec![0.0; num_blocks],
            counts: vec![0; num_blocks],
            momentum: 0.99,
            min_scale: 1e-3,
            max_scale: 1e3,
        }
    }

    pub fn with_bounds(mut self, min_scale: f64, max_scale: f64) -> Self {
        self.min_scale = min_scale;
        self.max_scale = max_scale;
        self
    }

    /// Fold one observation in.
    pub fn observe(&mut self, block: usize, loss: f32) {
        if block >= self.means.len() || !loss.is_finite() {
            return;
        }
        let loss = loss as f64;
        if self.counts[block] == 0 {
            self.means[block] = loss;
        } else {
            self.means[block] = self.momentum * self.means[block] + (1.0 - self.momentum) * loss;
        }
        self.counts[block] += 1;
    }

    pub fn mean(&self, block: usize) -> f64 {
        self.means.get(block).copied().unwrap_or(0.0)
    }

    /// Multiplier that brings `block`'s loss onto the geometric mean scale of
    /// all observed blocks.
    ///
    /// The *geometric* mean, not the arithmetic one: the imbalance spans orders
    /// of magnitude, and an arithmetic mean would be pinned to whichever block
    /// is largest.
    pub fn scale(&self, block: usize) -> f64 {
        let observed: Vec<f64> = self
            .means
            .iter()
            .zip(&self.counts)
            .filter(|(m, c)| **c > 0 && **m > 0.0)
            .map(|(m, _)| *m)
            .collect();
        if observed.len() < 2 || self.counts.get(block).is_none_or(|c| *c == 0) {
            return 1.0;
        }
        let own = self.means[block];
        if own <= 0.0 {
            return 1.0;
        }
        let log_mean: f64 = observed.iter().map(|m| m.ln()).sum::<f64>() / observed.len() as f64;
        (log_mean.exp() / own).clamp(self.min_scale, self.max_scale)
    }

    pub fn num_blocks(&self) -> usize {
        self.means.len()
    }
}

// ---------------------------------------------- warmup-stable-decay (as-01) --

/// Warmup-stable-decay learning rate (alien set as-01): a linear warmup to
/// `peak`, a plateau at `peak`, then a linear decay over `decay_steps` to
/// `min_lr` that starts at `decay_start`, and `min_lr` after that.
///
/// `decay_start` is the schedule's one consequential free choice. A fixed
/// fraction of the budget sets it up front ([`Wsd::from_fractions`]);
/// [`DecaySensor`] can move it *earlier* at run time through
/// [`Wsd::start_decay_at`]. Closed form, with `w(t)` the warmup factor the
/// other schedules use:
///
/// ```text
/// eta(t) = min(peak * w(t), d(t)),
/// d(t)   = peak                                         t < decay_start
///          peak + (min_lr - peak) * min(1, (t + 1 - decay_start) / decay_steps)   otherwise
/// ```
///
/// so the step `decay_start + decay_steps - 1` is the first at `min_lr`
/// (with the defaults, the run's last step).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Wsd {
    pub peak: f64,
    pub min_lr: f64,
    pub warmup_steps: usize,
    pub decay_start: usize,
    pub decay_steps: usize,
}

impl Wsd {
    /// A schedule over `total_steps`: warmup over the first 5 % (as
    /// [`LrSchedule::cosine`]), decay starting at `start_frac * total` and
    /// lasting `decay_frac * total`, ending at `floor_frac * peak`.
    pub fn from_fractions(
        peak: f64,
        total_steps: usize,
        start_frac: f64,
        decay_frac: f64,
        floor_frac: f64,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            peak.is_finite() && peak > 0.0,
            "a WSD peak must be positive and finite, got {peak}"
        );
        for (name, value) in [
            ("decay start fraction", start_frac),
            ("decay length fraction", decay_frac),
            ("floor fraction", floor_frac),
        ] {
            anyhow::ensure!(
                value.is_finite() && (0.0..=1.0).contains(&value),
                "the WSD {name} must lie in [0, 1], got {value}"
            );
        }
        let total = total_steps.max(1);
        // audit-allow: fractions in [0, 1] of a usize budget, rounded to a step index
        let at = |frac: f64| (frac * total as f64).round() as usize;
        Ok(Self {
            peak,
            min_lr: peak * floor_frac,
            warmup_steps: (total / 20).max(1),
            decay_start: at(start_frac),
            decay_steps: at(decay_frac),
        })
    }

    /// The same schedule with `peak` as its peak; a floor above the new peak
    /// is lowered to it, the rule [`LrSchedule::WarmupCosine`] follows.
    pub fn with_peak(self, peak: f64) -> Self {
        Self {
            peak,
            min_lr: self.min_lr.min(peak),
            ..self
        }
    }

    /// Learning rate at `step`.
    pub fn at(&self, step: usize) -> f64 {
        let warm = self.peak * warmup_factor(step, self.warmup_steps);
        warm.min(self.decayed(step))
    }

    /// The rate ignoring warmup: the plateau, then the linear decay.
    ///
    /// Canonical step convention (0-indexed, matching `warmup_factor` and the
    /// [`Wsd`] type-level closed form):
    ///
    /// - `step < decay_start`: returns `peak` (plateau).
    /// - `decay_steps == 0` and `step >= decay_start`: drops immediately to
    ///   `min_lr` (step decay).
    /// - `decay_steps > 0` and `step >= decay_start`: sets
    ///   `progress = min(1, (step + 1 - decay_start) / decay_steps)` and
    ///   interpolates `peak + (min_lr - peak) * progress`. The `+ 1` makes the
    ///   first decay step (`step == decay_start`) take `progress = 1 / decay_steps`
    ///   — symmetric with `warmup_factor(0, warmup_steps) = 1 / warmup_steps` —
    ///   and makes `step == decay_start + decay_steps - 1` the first step at
    ///   `min_lr` (e.g. `total_steps - 1` when `decay_start + decay_steps == total_steps`).
    ///   Later steps clamp to `min_lr`. Passing a 1-indexed step shifts the
    ///   entire curve one step earlier.
    fn decayed(&self, step: usize) -> f64 {
        if step < self.decay_start {
            return self.peak;
        }
        if self.decay_steps == 0 {
            return self.min_lr;
        }
        let progress = ((step + 1 - self.decay_start) as f64 / self.decay_steps as f64).min(1.0);
        self.peak + (self.min_lr - self.peak) * progress
    }

    /// Move the decay start to `step` if that is earlier than the current
    /// one. Returns whether it moved: a sensor can only bring the decay
    /// forward, never postpone a start the budget already fixed.
    pub fn start_decay_at(&mut self, step: usize) -> bool {
        if step < self.decay_start {
            self.decay_start = step;
            true
        } else {
            false
        }
    }
}

/// Start a [`Wsd`] decay when the sketched gradient signal-to-noise ratio
/// (see [`GradSketch`]) falls below `threshold`, at a step `>= min_step`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DecaySensor {
    pub threshold: f64,
    pub min_step: usize,
}

impl DecaySensor {
    pub fn new(threshold: f64, min_step: usize) -> anyhow::Result<Self> {
        anyhow::ensure!(
            threshold.is_finite() && threshold > 0.0,
            "a decay-sensor threshold must be positive and finite, got {threshold}"
        );
        Ok(Self {
            threshold,
            min_step,
        })
    }

    /// Whether the reading `rho` at `step` starts the decay.
    pub fn fires(&self, step: usize, rho: f64) -> bool {
        step >= self.min_step && rho.is_finite() && rho < self.threshold
    }
}

/// Shape of a [`GradSketch`]: `dim` buckets, EMA factor `gamma`, and the
/// seed of the bucket/sign hash.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GradSketchConfig {
    pub dim: usize,
    pub gamma: f64,
    pub seed: u64,
}

impl Default for GradSketchConfig {
    /// The as-01 pre-registration: `m = 64`, `gamma = 0.98`.
    fn default() -> Self {
        Self {
            dim: 64,
            gamma: 0.98,
            seed: 0,
        }
    }
}

/// A count-sketch of the step gradient and the signal-to-noise ratio of its
/// exponential moving averages (alien set as-01).
///
/// Every parameter element `i` (its index in traversal order) hashes to a
/// bucket `h(i)` and a sign `s(i)`; the sketch is `y_b = sum_{h(i) = b} s(i)
/// g_i`, never materialised as a matrix. Over the hash, `E ||y||^2 =
/// ||g||^2`, because the cross terms carry independent random signs. With
/// bias-corrected EMAs `mu` (of `y`) and `nu` (of `||y||^2`):
///
/// ```text
/// rho = ||mu||^2 / max(nu - ||mu||^2, 1e-12 nu)
/// ```
///
/// A constant gradient gives `rho -> infinity`; i.i.d. zero-mean gradients
/// give the EMA noise floor `(1 - gamma) / (2 gamma)` (0.0102 at `gamma =
/// 0.98`), not 0: the averaged noise never vanishes over a finite window.
/// Observing only reads the gradients, so a run with a sketch takes exactly
/// the steps a run without one does.
#[derive(Debug, Clone)]
pub struct GradSketch {
    config: GradSketchConfig,
    mu: Vec<f64>,
    nu: f64,
    updates: usize,
    last_rho: f64,
}

impl GradSketch {
    pub fn new(config: GradSketchConfig) -> anyhow::Result<Self> {
        anyhow::ensure!(
            config.dim > 0,
            "a gradient sketch needs at least one bucket"
        );
        anyhow::ensure!(
            config.gamma.is_finite() && config.gamma > 0.0 && config.gamma < 1.0,
            "the sketch EMA factor must lie in (0, 1), got {}",
            config.gamma
        );
        Ok(Self {
            config,
            mu: vec![0.0; config.dim],
            nu: 0.0,
            updates: 0,
            last_rho: f64::NAN,
        })
    }

    pub fn config(&self) -> GradSketchConfig {
        self.config
    }

    /// Observations folded in so far.
    pub fn updates(&self) -> usize {
        self.updates
    }

    /// The last ratio [`Self::push`] returned (NaN before the first).
    pub fn rho(&self) -> f64 {
        self.last_rho
    }

    /// Bucket and sign of element `index` under hash seed `seed`.
    pub fn bucket(seed: u64, dim: usize, index: u64) -> (usize, f64) {
        let x = splitmix64(seed ^ index.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        // audit-allow: a u64 reduced modulo a usize bucket count fits in usize
        let bucket = ((x >> 32) % dim as u64) as usize;
        let sign = if x & 1 == 1 { -1.0 } else { 1.0 };
        (bucket, sign)
    }

    /// Add the sketch of `values`, whose first element has global index
    /// `offset`, into `into` (length `dim`).
    pub fn sketch_into(&self, offset: u64, values: &[f32], into: &mut [f64]) {
        let dim = self.config.dim;
        for (i, v) in values.iter().enumerate() {
            let (b, s) = Self::bucket(self.config.seed, dim, offset + i as u64);
            if let Some(slot) = into.get_mut(b) {
                *slot += s * f64::from(*v);
            }
        }
    }

    /// Fold one sketched gradient `y` in and return the new `rho`.
    pub fn push(&mut self, y: &[f64]) -> f64 {
        let g = self.config.gamma;
        let mut norm2 = 0.0;
        for (m, v) in self.mu.iter_mut().zip(y) {
            *m = g * *m + (1.0 - g) * v;
            norm2 += v * v;
        }
        self.nu = g * self.nu + (1.0 - g) * norm2;
        self.updates += 1;
        let correction = 1.0 - g.powf(self.updates as f64);
        let signal: f64 = self
            .mu
            .iter()
            .map(|m| {
                let m = m / correction;
                m * m
            })
            .sum();
        let second = self.nu / correction;
        let noise = (second - signal).max(1e-12 * second);
        self.last_rho = if noise > 0.0 {
            signal / noise
        } else {
            f64::NAN
        };
        self.last_rho
    }

    /// Sketch every gradient `grads` holds for `module`'s parameters (in
    /// traversal order; a parameter without a gradient still advances the
    /// index, so element indices are stable from step to step) and fold it in.
    pub fn observe<B, M>(&mut self, grads: &GradientsParams, module: &M) -> f64
    where
        B: AutodiffBackend<FloatElem = f32>,
        M: AutodiffModule<B>,
    {
        let mut visitor = SketchVisitor::<B> {
            sketch: self,
            grads,
            offset: 0,
            y: vec![0.0; self.config.dim],
            _backend: std::marker::PhantomData,
        };
        module.visit(&mut visitor);
        let y = visitor.y;
        self.push(&y)
    }
}

/// SplitMix64: a fixed, well-mixed hash of a 64-bit counter.
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

struct SketchVisitor<'a, B: AutodiffBackend> {
    sketch: &'a GradSketch,
    grads: &'a GradientsParams,
    offset: u64,
    y: Vec<f64>,
    _backend: std::marker::PhantomData<B>,
}

impl<B: AutodiffBackend<FloatElem = f32>> burn::module::ModuleVisitor<B> for SketchVisitor<'_, B> {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<B, D>>) {
        let len = param.val().shape().num_elements() as u64;
        if let Some(grad) = self.grads.get::<B::InnerBackend, D>(param.id) {
            let values: Vec<f32> = grad.into_data().convert::<f32>().iter::<f32>().collect();
            self.sketch.sketch_into(self.offset, &values, &mut self.y);
        }
        self.offset += len;
    }
}

/// Certificates for the WSD schedule and the gradient sketch (group
/// `schedule`): the closed form, the sketch's unbiasedness, and the two
/// limits of `rho`. Each carries a control that must fail it.
pub fn wsd_sketch_certificate_checks() -> anyhow::Result<Vec<crate::verify::Certificate>> {
    let cert = |name: &'static str, theorem: &'static str, residual: f64, tolerance: f64| {
        crate::verify::Certificate {
            group: "schedule",
            name,
            theorem,
            residual,
            tolerance,
        }
    };
    Ok(vec![
        cert(
            "wsd_matches_its_closed_form",
            "Wsd::at equals the piecewise closed form (linear warmup, plateau, linear decay \
             to the floor, floor after) at every step of four schedules, including a decay \
             start inside the warmup and a zero-length decay (control: the same schedule \
             with its decay one step later differs).",
            wsd_closed_form_residual()?,
            0.0,
        ),
        cert(
            "count_sketch_norm_is_unbiased",
            "Over 10^4 hash seeds the mean of ||S g||^2 / ||g||^2 is 1 within 0.01 for a fixed \
             1000-element vector with a non-zero mean, m = 64 (control: the unsigned bucket sum \
             is off by more than 1).",
            sketch_unbiasedness_residual()?,
            0.01,
        ),
        cert(
            "sketch_snr_limits",
            "A constant gradient drives rho above 1e9 within 200 steps; i.i.d. zero-mean \
             gradients hold the time-average of rho over steps 500..5500 within 10% of the \
             EMA floor (1 - gamma) / (2 gamma) (control: a gradient alternating in sign stays \
             below 1).",
            sketch_snr_residual()?,
            0.1,
        ),
        cert(
            "ema_on_device_matches_the_host_reference",
            "On-device rank-bucketed Ema::update is bit-identical (tolerance 0.0) to the host \
             round-trip reference across reassigned ParamIds and interleaved ranks (2, 1, 3, \
             2, 1), satisfies shadow <- d * shadow + (1 - d) * live with bias-corrected decay \
             on both fresh and warmed-up updates, and handles an empty module (control: \
             swapping decay and 1 - decay differs).",
            ema_on_device_residual()?,
            0.0,
        ),
    ])
}

fn ema_on_device_residual() -> anyhow::Result<f64> {
    use burn::module::ParamId;
    use burn_ndarray::NdArray;

    type N = NdArray<f32>;

    #[derive(Module, Clone, Debug)]
    struct EmptyModule;

    #[derive(Module, Debug)]
    struct MultiRank<B: Backend> {
        r2a: Param<Tensor<B, 2>>,
        r1a: Param<Tensor<B, 1>>,
        r3: Param<Tensor<B, 3>>,
        r2b: Param<Tensor<B, 2>>,
        r1b: Param<Tensor<B, 1>>,
    }

    impl<B: Backend<FloatElem = f32>> MultiRank<B> {
        fn from_offset(offset: f32, device: &B::Device) -> Self {
            let t1 = |n: usize, base: f32| -> Tensor<B, 1> {
                let vals: Vec<f32> = (0..n).map(|i| offset + base + i as f32 * 0.25).collect();
                Tensor::<B, 1>::from_floats(vals.as_slice(), device)
            };
            Self {
                r2a: Param::from_tensor(t1(6, -1.5).reshape([2, 3])),
                r1a: Param::from_tensor(t1(4, 0.5)),
                r3: Param::from_tensor(t1(6, 2.0).reshape([2, 1, 3])),
                r2b: Param::from_tensor(t1(2, -3.25).reshape([1, 2])),
                r1b: Param::from_tensor(t1(3, 4.125)),
            }
        }

        fn ids(&self) -> [ParamId; 5] {
            [
                self.r2a.id,
                self.r1a.id,
                self.r3.id,
                self.r2b.id,
                self.r1b.id,
            ]
        }

        fn flatten(&self) -> Vec<f32> {
            let mut out = Vec::with_capacity(21);
            for data in [
                self.r2a.val().into_data(),
                self.r1a.val().into_data(),
                self.r3.val().into_data(),
                self.r2b.val().into_data(),
                self.r1b.val().into_data(),
            ] {
                out.extend(data.convert::<f32>().iter::<f32>());
            }
            out
        }

        fn host_ref_blend(shadow: &Self, live: &Self, decay: f32) -> Vec<f32> {
            fn blend<const D: usize>(
                s: burn::tensor::TensorData,
                l: burn::tensor::TensorData,
                decay: f32,
            ) -> Vec<f32> {
                let dev = Default::default();
                let st = Tensor::<N, D>::from_data(s.clone(), &dev);
                let lt = Tensor::<N, D>::from_data(l.clone(), &dev);
                let out = st.mul_scalar(decay) + lt.mul_scalar(1.0 - decay);
                out.into_data().convert::<f32>().iter::<f32>().collect()
            }
            let mut out = Vec::with_capacity(21);
            out.extend(blend::<2>(
                shadow.r2a.val().into_data(),
                live.r2a.val().into_data(),
                decay,
            ));
            out.extend(blend::<1>(
                shadow.r1a.val().into_data(),
                live.r1a.val().into_data(),
                decay,
            ));
            out.extend(blend::<3>(
                shadow.r3.val().into_data(),
                live.r3.val().into_data(),
                decay,
            ));
            out.extend(blend::<2>(
                shadow.r2b.val().into_data(),
                live.r2b.val().into_data(),
                decay,
            ));
            out.extend(blend::<1>(
                shadow.r1b.val().into_data(),
                live.r1b.val().into_data(),
                decay,
            ));
            out
        }
    }

    let device = Default::default();
    let initial = MultiRank::<N>::from_offset(0.0, &device);
    let live1 = MultiRank::<N>::from_offset(1.75, &device);
    let live2 = MultiRank::<N>::from_offset(-2.5, &device);

    // Every parameter on the live modules must carry a distinct ParamId from
    // `initial`, mirroring a checkpoint reload that reassigns every id.
    let init_ids = initial.ids();
    if init_ids.iter().zip(live1.ids()).any(|(a, b)| *a == b)
        || init_ids.iter().zip(live2.ids()).any(|(a, b)| *a == b)
    {
        return Ok(f64::INFINITY);
    }

    let init_vals = initial.flatten();
    let live1_vals = live1.flatten();
    let live2_vals = live2.flatten();
    let mut residual = 0.0f64;

    let max_bit_diff = |actual: &[f32], expected: &[f32]| -> f64 {
        if actual.len() != expected.len() {
            return f64::INFINITY;
        }
        let mut worst = 0.0f64;
        for (a, e) in actual.iter().zip(expected) {
            if a.to_bits() != e.to_bits() {
                let d = (f64::from(*a) - f64::from(*e)).abs();
                // Distinguish even a single-ULP or signed-zero difference.
                worst = worst.max(if d > 0.0 { d } else { f64::EPSILON });
            }
        }
        worst
    };

    // Fresh EMA: step 0 uses min(0.99, 1/10) = 0.1; step 1 uses min(0.99, 2/11).
    let mut ema = Ema::new(&initial, 0.99);
    let d0 = ema.effective_decay();
    residual = residual.max((d0 - 0.1).abs());
    let ref1 = MultiRank::<N>::host_ref_blend(ema.shadow(), &live1, d0 as f32);
    let scalar1: Vec<f32> = init_vals
        .iter()
        .zip(&live1_vals)
        .map(|(s, l)| (d0 as f32) * *s + (1.0 - d0 as f32) * *l)
        .collect();
    ema.update::<N>(&live1);
    let got1 = ema.shadow().flatten();
    residual = residual.max(max_bit_diff(&got1, &ref1));
    residual = residual.max(max_bit_diff(&got1, &scalar1));

    let d1 = ema.effective_decay();
    residual = residual.max((d1 - 2.0 / 11.0).abs());
    let ref2 = MultiRank::<N>::host_ref_blend(ema.shadow(), &live2, d1 as f32);
    let scalar2: Vec<f32> = got1
        .iter()
        .zip(&live2_vals)
        .map(|(s, l)| (d1 as f32) * *s + (1.0 - d1 as f32) * *l)
        .collect();
    ema.update::<N>(&live2);
    let got2 = ema.shadow().flatten();
    residual = residual.max(max_bit_diff(&got2, &ref2));
    residual = residual.max(max_bit_diff(&got2, &scalar2));
    if ema.updates() != 2 {
        return Ok(f64::INFINITY);
    }

    // Warmed-up EMA: nominal decay 0.99 governs directly.
    let mut warm = Ema::from_parts(initial.clone(), 0.99, 1_000_000);
    let dw = warm.effective_decay();
    residual = residual.max((dw - 0.99).abs());
    let ref_w = MultiRank::<N>::host_ref_blend(warm.shadow(), &live1, dw as f32);
    let inverted_w = MultiRank::<N>::host_ref_blend(warm.shadow(), &live1, 1.0 - dw as f32);
    warm.update::<N>(&live1);
    let got_w = warm.shadow().flatten();
    residual = residual.max(max_bit_diff(&got_w, &ref_w));
    let control = max_bit_diff(&got_w, &inverted_w);
    if control == 0.0 {
        return Ok(f64::INFINITY);
    }

    // Empty module (0 float parameters) must update cleanly without diverging.
    let empty = EmptyModule;
    let mut empty_ema = Ema::new(&empty, 0.9);
    empty_ema.update::<N>(&empty);
    empty_ema.update::<N>(&empty);
    if empty_ema.updates() != 2 {
        return Ok(f64::INFINITY);
    }

    Ok(residual)
}

/// The independent statement of the WSD closed form, piece by piece.
fn wsd_reference(w: &Wsd, t: usize) -> f64 {
    let warm = if w.warmup_steps == 0 {
        w.peak
    } else {
        w.peak * ((t + 1) as f64 / w.warmup_steps as f64).min(1.0)
    };
    let plateau = if t < w.decay_start {
        w.peak
    } else if w.decay_steps == 0 {
        w.min_lr
    } else {
        let p = (t + 1 - w.decay_start) as f64 / w.decay_steps as f64;
        let p = if p > 1.0 { 1.0 } else { p };
        w.peak + (w.min_lr - w.peak) * p
    };
    if warm < plateau {
        warm
    } else {
        plateau
    }
}

fn wsd_closed_form_residual() -> anyhow::Result<f64> {
    let schedules = [
        Wsd::from_fractions(1e-3, 2000, 0.8, 0.2, 0.1)?,
        Wsd::from_fractions(3e-4, 777, 0.6, 0.15, 0.0)?,
        Wsd {
            peak: 1.0,
            min_lr: 0.25,
            warmup_steps: 10,
            decay_start: 4,
            decay_steps: 3,
        },
        Wsd {
            peak: 2.0,
            min_lr: 0.5,
            warmup_steps: 0,
            decay_start: 7,
            decay_steps: 0,
        },
    ];
    let mut residual = 0.0f64;
    for w in &schedules {
        for t in 0..(w.decay_start + w.decay_steps + 20) {
            residual = residual.max((w.at(t) - wsd_reference(w, t)).abs());
        }
    }
    // Control: a decay one step later must be visible to the same check.
    let base = Wsd::from_fractions(1e-3, 2000, 0.8, 0.2, 0.1)?;
    let late = Wsd {
        decay_start: base.decay_start + 1,
        ..base
    };
    let control = (0..2000)
        .map(|t| (late.at(t) - wsd_reference(&base, t)).abs())
        .fold(0.0f64, f64::max);
    Ok(if control > 0.0 {
        residual
    } else {
        f64::INFINITY
    })
}

fn sketch_unbiasedness_residual() -> anyhow::Result<f64> {
    let n = 1000usize;
    let g: Vec<f32> = (0..n).map(|i| 0.5 + (i as f32 * 0.37).sin()).collect();
    let exact: f64 = g.iter().map(|v| f64::from(*v) * f64::from(*v)).sum();
    let draws = 10_000u64;
    let (mut signed, mut unsigned) = (0.0f64, 0.0f64);
    for seed in 0..draws {
        let sketch = GradSketch::new(GradSketchConfig {
            dim: 64,
            gamma: 0.98,
            seed,
        })?;
        let mut y = vec![0.0; 64];
        sketch.sketch_into(0, &g, &mut y);
        signed += y.iter().map(|v| v * v).sum::<f64>() / exact;
        let mut plain = vec![0.0; 64];
        for (i, v) in g.iter().enumerate() {
            let (b, _) = GradSketch::bucket(seed, 64, i as u64);
            plain[b] += f64::from(*v);
        }
        unsigned += plain.iter().map(|v| v * v).sum::<f64>() / exact;
    }
    let signed = signed / draws as f64;
    let unsigned = unsigned / draws as f64;
    Ok(if (unsigned - 1.0).abs() > 1.0 {
        (signed - 1.0).abs()
    } else {
        f64::INFINITY
    })
}

fn sketch_snr_residual() -> anyhow::Result<f64> {
    use rand::{Rng, SeedableRng};
    let config = GradSketchConfig::default();
    let mut rng = rand_chacha::ChaCha12Rng::seed_from_u64(7);
    // Box-Muller; `1 - u` keeps the logarithm finite.
    let mut normal = || {
        let u1: f64 = 1.0 - rng.random::<f64>();
        let u2: f64 = rng.random::<f64>();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    };
    // Constant gradient: rho must diverge.
    let constant: Vec<f64> = (0..config.dim).map(|_| normal()).collect();
    let mut sketch = GradSketch::new(config)?;
    let mut rho = 0.0;
    for _ in 0..200 {
        rho = sketch.push(&constant);
    }
    let diverges = if rho > 1e9 { 0.0 } else { f64::INFINITY };
    // i.i.d. zero-mean gradients: rho sits at the EMA floor.
    let mut sketch = GradSketch::new(config)?;
    let mut sum = 0.0;
    for step in 0..5500 {
        let y: Vec<f64> = (0..config.dim).map(|_| normal()).collect();
        let r = sketch.push(&y);
        if step >= 500 {
            sum += r;
        }
    }
    let floor = (1.0 - config.gamma) / (2.0 * config.gamma);
    let relative = (sum / 5000.0 - floor).abs() / floor;
    // Control: an alternating gradient has no signal.
    let mut sketch = GradSketch::new(config)?;
    let mut alternating = 0.0;
    for step in 0..400 {
        let sign = if step % 2 == 0 { 1.0 } else { -1.0 };
        let y: Vec<f64> = constant.iter().map(|v| sign * v).collect();
        alternating = sketch.push(&y);
    }
    let control = if alternating < 1.0 {
        0.0
    } else {
        f64::INFINITY
    };
    Ok(relative.max(diverges).max(control))
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Context as _;

    #[test]
    fn test_global_load_window_means_the_last_k_and_resets_on_a_width_change() -> anyhow::Result<()>
    {
        let mut window = GlobalLoad::new(2);
        assert_eq!(window.window(), 2);
        assert_eq!(window.observe(0, &[1.0, 0.0]), vec![1.0, 0.0]);
        assert_eq!(window.observe(0, &[0.0, 1.0]), vec![0.5, 0.5]);
        assert_eq!(
            window.observe(0, &[0.0, 1.0]),
            vec![0.0, 1.0],
            "the first entry fell out"
        );
        assert_eq!(window.filled(0), 2);
        // A second layer has its own window.
        assert_eq!(window.observe(1, &[0.25, 0.75]), vec![0.25, 0.75]);
        assert_eq!(window.filled(1), 1);
        // A grown layer starts over rather than averaging mismatched vectors.
        assert_eq!(window.observe(0, &[0.0, 0.0, 1.0]), vec![0.0, 0.0, 1.0]);
        assert_eq!(window.filled(0), 1);
        assert_eq!(BalanceScope::parse("global")?, BalanceScope::Global);
        assert_eq!(BalanceScope::parse("micro")?.name(), "micro");
        assert!(BalanceScope::parse("batch").is_err());
        Ok(())
    }
    use rand::SeedableRng;

    #[test]
    fn test_constant_schedule_is_constant() {
        let s = LrSchedule::Constant { lr: 3e-4 };
        for step in [0usize, 1, 100, 10_000] {
            assert_eq!(s.at(step), 3e-4);
        }
        assert_eq!(s.name(), "constant");
    }

    #[test]
    fn test_warmup_ramps_then_holds() {
        let s = LrSchedule::WarmupConstant {
            peak: 1.0,
            warmup_steps: 4,
        };
        // Step 0 is non-zero: a first step of exactly zero wastes a batch and
        // leaves the optimizer's moments untouched.
        assert!(s.at(0) > 0.0);
        assert!(s.at(0) < s.at(1) && s.at(1) < s.at(2));
        assert_eq!(s.at(3), 1.0);
        assert_eq!(s.at(50), 1.0, "the plateau must hold");

        // Zero warmup is immediate, not a division by zero.
        let none = LrSchedule::WarmupConstant {
            peak: 2.0,
            warmup_steps: 0,
        };
        assert_eq!(none.at(0), 2.0);
    }

    #[test]
    fn test_cosine_decays_monotonically_after_warmup() -> anyhow::Result<()> {
        let s = LrSchedule::cosine(1e-3, 1000);
        let LrSchedule::WarmupCosine {
            warmup_steps,
            min_lr,
            ..
        } = s
        else {
            anyhow::bail!("expected cosine");
        };
        assert_eq!(warmup_steps, 50);

        // Peak at the end of warmup.
        assert!((s.at(warmup_steps) - 1e-3).abs() < 1e-12);

        // Strictly decreasing afterwards, ending at min_lr.
        let mut prev = f64::INFINITY;
        for step in (warmup_steps..=1000).step_by(25) {
            let lr = s.at(step);
            assert!(lr < prev, "cosine must decay: {lr} !< {prev} at {step}");
            assert!(lr >= min_lr - 1e-15, "must not undershoot min_lr");
            prev = lr;
        }
        assert!((s.at(1000) - min_lr).abs() < 1e-12);
        // Clamped past the horizon rather than turning back up.
        assert!((s.at(5000) - min_lr).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn test_schedule_never_exceeds_its_peak() {
        // A schedule that overshoots would silently invalidate any LR tuning
        // done against its nominal peak.
        for s in [
            LrSchedule::cosine(1e-3, 500),
            LrSchedule::WarmupConstant {
                peak: 5e-4,
                warmup_steps: 10,
            },
            LrSchedule::Constant { lr: 2e-3 },
        ] {
            for step in 0..600 {
                let lr = s.at(step);
                assert!(
                    lr <= s.peak() + 1e-15,
                    "{} overshot at {step}: {lr}",
                    s.name()
                );
                assert!(lr >= 0.0);
            }
        }
    }

    #[test]
    fn test_schedule_parsing() -> anyhow::Result<()> {
        assert_eq!(LrSchedule::parse("constant", 1e-3, 100)?.name(), "constant");
        assert_eq!(LrSchedule::parse("cosine", 1e-3, 100)?.name(), "cosine");
        assert_eq!(LrSchedule::parse("warmup", 1e-3, 100)?.name(), "warmup");
        assert!(LrSchedule::parse("triangular", 1e-3, 100).is_err());
        Ok(())
    }

    #[test]
    fn test_accumulator_fires_every_n_steps() {
        let mut acc = GradientAccumulator::new(3);
        assert!(!acc.skip().is_ready());
        assert!(!acc.skip().is_ready());
        assert!(
            acc.skip().is_ready(),
            "third micro-batch must trigger a step"
        );
        assert!(!acc.has_pending(), "the cycle resets");
        assert!((acc.loss_scale() - 1.0 / 3.0).abs() < 1e-12);

        // An accumulation count of zero is meaningless; clamp to stepping every
        // time rather than never.
        let mut every = GradientAccumulator::new(0);
        assert_eq!(every.every(), 1);
        assert!(every.skip().is_ready());
    }

    #[test]
    fn test_a_completed_cycle_with_nothing_folded_yields_no_gradients() {
        // "The cycle completed" and "there are gradients to apply" are
        // different facts. A cycle in which every micro-batch was rejected by a
        // quality gate must still complete -- otherwise one persistently bad
        // block stalls the run forever -- but it has nothing to step with.
        let mut acc = GradientAccumulator::new(2);
        assert!(!acc.skip().is_ready());
        let cycle = acc.skip();
        assert!(
            cycle.is_ready(),
            "the cycle must complete even with nothing folded"
        );
        assert!(
            cycle.into_gradients().is_none(),
            "but there is nothing to apply"
        );
    }

    #[test]
    fn test_folding_actually_sums_the_gradients() -> anyhow::Result<()> {
        // The bug this type was written to have and did not: counting
        // micro-batches and stepping on every k-th one silently discards the
        // other k-1 gradients. Folding two identical gradients must give twice
        // one of them, not one of them.
        use burn::tensor::Distribution;
        use burn_autodiff::Autodiff;
        use burn_ndarray::NdArray;
        use burn_nn::LinearConfig;

        type A = Autodiff<NdArray<f32>>;
        let device = Default::default();
        let layer = LinearConfig::new(4, 3).with_bias(false).init::<A>(&device);
        let x = Tensor::<A, 2>::random([5, 4], Distribution::Uniform(-1.0, 1.0), &device);

        let grads_of = || {
            let loss = layer.forward(x.clone()).powf_scalar(2.0).mean();
            GradientsParams::from_grads(loss.backward(), &layer)
        };

        let one: Vec<f32> = grads_of()
            .get::<NdArray<f32>, 2>(layer.weight.id)
            .context("weight gradient")?
            .into_data()
            .convert::<f32>()
            .iter::<f32>()
            .collect();

        let mut acc = GradientAccumulator::new(2);
        assert!(!acc.fold(grads_of(), &layer).is_ready());
        let summed = acc
            .fold(grads_of(), &layer)
            .into_gradients()
            .context("a completed cycle with two folds has gradients")?;
        let two: Vec<f32> = summed
            .get::<NdArray<f32>, 2>(layer.weight.id)
            .context("weight gradient")?
            .into_data()
            .convert::<f32>()
            .iter::<f32>()
            .collect();

        for (a, b) in two.iter().zip(&one) {
            assert!(
                (a - 2.0 * b).abs() < 1e-6,
                "folding two copies must double the gradient: {a} vs {}",
                2.0 * b
            );
        }
        Ok(())
    }

    #[test]
    fn test_accumulated_loss_scale_preserves_magnitude() {
        // Averaging rather than summing is what keeps the learning rate valid
        // when the accumulation count changes.
        for every in [1usize, 2, 8] {
            let acc = GradientAccumulator::new(every);
            let total: f64 = (0..every).map(|_| 4.0 * acc.loss_scale()).sum();
            assert!(
                (total - 4.0).abs() < 1e-12,
                "accumulating {every} micro-batches"
            );
        }
    }

    #[test]
    fn test_loss_scales_equalize_across_blocks() {
        // The measured problem: the lowest-sigma block's loss is ~140x the
        // highest-sigma block's, purely from the EDM weight.
        let mut scales = LossScales::new(3);
        for _ in 0..200 {
            scales.observe(0, 13.4);
            scales.observe(1, 29.3);
            scales.observe(2, 1909.8);
        }

        let scaled: Vec<f64> = (0..3).map(|b| scales.scale(b) * scales.mean(b)).collect();
        // After scaling, every block sits on the same (geometric-mean) scale.
        let spread = scaled.iter().cloned().fold(0.0f64, f64::max)
            / scaled.iter().cloned().fold(f64::INFINITY, f64::min);
        assert!(spread < 1.01, "blocks should be equalized, spread {spread}");

        // The block that was too loud is turned down, the quiet one up.
        assert!(scales.scale(2) < 1.0, "the loud block must be attenuated");
        assert!(scales.scale(0) > 1.0, "the quiet block must be amplified");
    }

    #[test]
    fn test_loss_scales_are_bounded_and_safe() {
        let mut scales = LossScales::new(2).with_bounds(0.1, 10.0);
        // A single observed block has nothing to be normalized against.
        scales.observe(0, 5.0);
        assert_eq!(scales.scale(0), 1.0);
        assert_eq!(scales.scale(1), 1.0, "an unobserved block is left alone");

        // An extreme ratio is clamped rather than producing a huge multiplier.
        for _ in 0..100 {
            scales.observe(0, 1e-8);
            scales.observe(1, 1e8);
        }
        assert!((0.1..=10.0).contains(&scales.scale(0)));
        assert!((0.1..=10.0).contains(&scales.scale(1)));

        // Non-finite and out-of-range observations are ignored, not recorded.
        let before = scales.mean(0);
        scales.observe(0, f32::NAN);
        scales.observe(99, 1.0);
        assert_eq!(scales.mean(0), before);
    }

    #[test]
    fn test_clipping_rescales_to_the_bound_and_preserves_direction() -> anyhow::Result<()> {
        use crate::dblock::{DblockClassifier, DblockConfig};
        use crate::train::DefaultTrainBackend as A;
        use crate::vit::ViTDiTConfig;
        use burn::tensor::Distribution;

        let device = Default::default();
        let model = DblockClassifier::<A>::new(
            &ViTDiTConfig::tiny(10),
            &DblockConfig {
                num_blocks: 2,
                ..DblockConfig::default()
            },
            &device,
        )?;
        let pixels =
            Tensor::<A, 4>::random([2, 3, 32, 32], Distribution::Uniform(-0.5, 0.5), &device);
        let labels = Tensor::<A, 1, burn::tensor::Int>::from_ints([1i64, 4].as_slice(), &device);
        let mut rng = rand::rngs::StdRng::from_seed([7u8; 32]);

        let (loss, _) = model.training_step(pixels, labels, 0.05, &mut rng);
        let mut grads = GradientsParams::from_grads(loss.backward(), &model);
        let before = crate::quality::global_grad_norm(&model, &grads);
        assert!(before > 0.0);

        // A bound far below the norm must rescale to exactly the bound.
        let max_norm = before / 4.0;
        let scale = clip_gradients(&mut grads, &model, before, max_norm);
        assert!(
            (scale - 0.25).abs() < 1e-5,
            "scale should be max/total, got {scale}"
        );
        let after = crate::quality::global_grad_norm(&model, &grads);
        assert!(
            (after - max_norm).abs() < max_norm * 1e-3,
            "clipped norm {after} should equal the bound {max_norm}"
        );

        // Already inside the bound: untouched, and reported as such.
        let mut grads2 = GradientsParams::from_grads(
            model
                .training_step(
                    Tensor::<A, 4>::zeros([2, 3, 32, 32], &device),
                    Tensor::<A, 1, burn::tensor::Int>::from_ints([0i64, 1].as_slice(), &device),
                    0.05,
                    &mut rng,
                )
                .0
                .backward(),
            &model,
        );
        let n = crate::quality::global_grad_norm(&model, &grads2);
        assert_eq!(clip_gradients(&mut grads2, &model, n, n * 10.0), 1.0);
        // A non-finite norm must not produce a NaN scale.
        assert_eq!(clip_gradients(&mut grads2, &model, f32::NAN, 1.0), 1.0);
        Ok(())
    }

    #[test]
    fn test_ema_tracks_then_lags_the_live_weights() -> anyhow::Result<()> {
        use crate::dblock::{DblockClassifier, DblockConfig};
        use crate::vit::ViTDiTConfig;
        use burn_ndarray::NdArray;

        type N = NdArray<f32>;
        let device = Default::default();
        let model = DblockClassifier::<N>::new(
            &ViTDiTConfig::tiny(10),
            &DblockConfig {
                num_blocks: 2,
                ..DblockConfig::default()
            },
            &device,
        )?;
        crate::tensor_ext::force_initialization(&model);

        let mut ema = Ema::new(&model, 0.99);
        let table =
            |m: &DblockClassifier<N>| -> Tensor<N, 2> { m.model().label_embedding_weight() };

        // A fresh shadow is exactly the model.
        assert_eq!(
            (table(ema.shadow()) - table(&model))
                .abs()
                .max()
                .into_scalar(),
            0.0
        );

        // Move the live weights, then fold them in. The shadow must land
        // strictly between where it was and where the model is -- that is what
        // an average is.
        let mut moved = model.clone().into_record();
        let shifted = moved.model.vit.embeddings.label_embeddings.weight.val() + 1.0;
        moved.model.vit.embeddings.label_embeddings.weight =
            burn::module::Param::from_tensor(shifted.detach());
        let moved = DblockClassifier::<N>::new(
            &ViTDiTConfig::tiny(10),
            &DblockConfig {
                num_blocks: 2,
                ..DblockConfig::default()
            },
            &device,
        )?
        .load_record(moved);

        ema.update::<N>(&moved);
        assert_eq!(ema.updates(), 1);

        let gap_to_old = (table(ema.shadow()) - table(&model))
            .abs()
            .max()
            .into_scalar();
        let gap_to_new = (table(ema.shadow()) - table(&moved))
            .abs()
            .max()
            .into_scalar();
        assert!(
            gap_to_old > 0.0 && gap_to_new > 0.0,
            "must sit between the two"
        );
        assert!(
            gap_to_old + gap_to_new <= 1.0 + 1e-4,
            "the shadow must lie on the segment: {gap_to_old} + {gap_to_new}"
        );

        // Repeated folding converges toward the live weights.
        for _ in 0..40 {
            ema.update::<N>(&moved);
        }
        let converged = (table(ema.shadow()) - table(&moved))
            .abs()
            .max()
            .into_scalar();
        assert!(
            converged < gap_to_new,
            "the shadow must approach the live weights"
        );
        Ok(())
    }

    #[test]
    fn test_ema_decay_weights_the_retained_shadow() -> anyhow::Result<()> {
        // `shadow <- d * shadow + (1 - d) * live`. Pinned numerically because
        // the inverted blend (`(1 - d) * shadow + d * live`) passes every
        // "lies between the two" check while turning a 0.999 average into a
        // copy of the live weights.
        use crate::dblock::{DblockClassifier, DblockConfig};
        use crate::vit::ViTDiTConfig;
        use burn_ndarray::NdArray;

        type N = NdArray<f32>;
        let device = Default::default();
        let cfg = ViTDiTConfig::tiny(10);
        let db = DblockConfig {
            num_blocks: 2,
            ..DblockConfig::default()
        };
        let model = DblockClassifier::<N>::new(&cfg, &db, &device)?;
        crate::tensor_ext::force_initialization(&model);
        let mut rec = model.clone().into_record();
        let shifted = rec.model.vit.embeddings.label_embeddings.weight.val() + 1.0;
        rec.model.vit.embeddings.label_embeddings.weight =
            burn::module::Param::from_tensor(shifted.detach());
        let moved = DblockClassifier::<N>::new(&cfg, &db, &device)?.load_record(rec);
        let table = |m: &DblockClassifier<N>| m.model().label_embedding_weight();
        // How far the shadow moved toward `moved`, as a fraction of the unit gap.
        let pulled = |ema: &Ema<DblockClassifier<N>>| -> f32 {
            (table(ema.shadow()) - table(&model)).mean().into_scalar()
        };

        // First update: effective decay min(0.99, 1/10) = 0.1, so the shadow
        // keeps 10% of its history and takes 90% of the live value.
        let mut fresh = Ema::new(&model, 0.99);
        assert!((fresh.effective_decay() - 0.1).abs() < 1e-12);
        fresh.update::<N>(&moved);
        assert!(
            (pulled(&fresh) - 0.9).abs() < 1e-4,
            "first update must take 1 - 0.1 of the gap, took {}",
            pulled(&fresh)
        );

        // Warmed up: the nominal decay rules, and one update moves the shadow
        // by only (1 - 0.99) of the gap -- that lag is what an average is.
        let mut warm = Ema::from_parts(model.clone(), 0.99, 1_000_000);
        assert!((warm.effective_decay() - 0.99).abs() < 1e-12);
        warm.update::<N>(&moved);
        assert!(
            (pulled(&warm) - 0.01).abs() < 1e-4,
            "a warmed-up 0.99 EMA must take 1% of the gap, took {}",
            pulled(&warm)
        );
        Ok(())
    }

    #[test]
    fn test_ema_survives_a_checkpoint_round_trip() -> anyhow::Result<()> {
        // Regression guard. An earlier version paired shadow and live
        // parameters by `ParamId`, which `load_record` reassigns -- so after a
        // resume the EMA silently stopped updating and nothing looked wrong.
        // Pairing by traversal order fixes it, and this pins the behaviour.
        use crate::dblock::{DblockClassifier, DblockConfig};
        use crate::vit::ViTDiTConfig;
        use burn_ndarray::NdArray;

        type N = NdArray<f32>;
        let device = Default::default();
        let cfg = ViTDiTConfig::tiny(10);
        let db = DblockConfig {
            num_blocks: 2,
            ..DblockConfig::default()
        };

        let model = DblockClassifier::<N>::new(&cfg, &db, &device)?;
        crate::tensor_ext::force_initialization(&model);
        let mut ema = Ema::new(&model, 0.5);

        // Round-trip the live model through a record, which reassigns ids.
        let reloaded = DblockClassifier::<N>::new(&cfg, &db, &device)?
            .load_record(model.clone().into_record());

        // Perturb it so an update has something to move toward.
        let mut rec = reloaded.into_record();
        let shifted = rec.model.vit.embeddings.label_embeddings.weight.val() + 2.0;
        rec.model.vit.embeddings.label_embeddings.weight =
            burn::module::Param::from_tensor(shifted.detach());
        let reloaded = DblockClassifier::<N>::new(&cfg, &db, &device)?.load_record(rec);

        let before = ema.shadow().model().label_embedding_weight();
        ema.update::<N>(&reloaded);
        let after = ema.shadow().model().label_embedding_weight();

        let moved = (after - before).abs().max().into_scalar();
        assert!(
            moved > 0.0,
            "the EMA must still track a model whose ParamIds were reassigned"
        );
        Ok(())
    }

    #[test]
    fn test_ema_decay_is_clamped_and_bias_corrected() {
        // Bare integers stand in for a module here; the arithmetic is what
        // matters and `Ema::new` only needs `Clone`.
        let ema = Ema::new(&1.0f64, 5.0);
        assert_eq!(ema.decay(), 1.0, "decay above 1 would diverge");
        assert_eq!(Ema::new(&1.0f64, -3.0).decay(), 0.0);

        // Early updates use a ramped decay so the shadow is not stuck on its
        // initialization.
        let ema = Ema::new(&1.0f64, 0.999);
        assert!(
            ema.effective_decay() < 0.2,
            "first update must track closely"
        );
        let mut later = Ema::new(&1.0f64, 0.999);
        later.updates = 10_000;
        assert!((later.effective_decay() - 0.999).abs() < 1e-9);
    }

    #[test]
    fn test_a_constant_balance_schedule_never_moves() {
        // Containment: the default must reproduce exactly what every run did
        // before the schedule existed.
        let schedule = BalanceSchedule::constant(0.01);
        for step in [0usize, 1, 500, 100_000] {
            assert_eq!(schedule.at(step), 0.01);
        }
        assert_eq!(schedule.peak(), 0.01);
    }

    #[test]
    fn test_annealing_holds_then_decays_monotonically() {
        // The shape the design argues for: hold while routing collapse is the
        // risk, then decay once every expert is alive and the pressure is only
        // costing specialization.
        let total = 1000usize;
        let schedule = BalanceSchedule::anneal(1e-2, 1e-4, total);

        // Held over the first tenth.
        for step in [0usize, 50, 100] {
            assert!(
                (schedule.at(step) - 1e-2).abs() < 1e-12,
                "step {step} should hold"
            );
        }

        // Then strictly decreasing, and never above the start or below the end.
        let mut previous = schedule.at(100);
        for step in 101..=total {
            let w = schedule.at(step);
            assert!(w <= previous + 1e-15, "step {step}: {w} > {previous}");
            assert!(
                (1e-4 - 1e-12..=1e-2 + 1e-12).contains(&w),
                "step {step}: {w} out of range"
            );
            previous = w;
        }
        assert!(
            (schedule.at(total) - 1e-4).abs() < 1e-9,
            "should land on the endpoint"
        );

        // ...and stays there past the end rather than continuing down.
        assert!((schedule.at(total * 3) - 1e-4).abs() < 1e-9);
    }

    #[test]
    fn test_annealing_is_geometric_not_linear() {
        // The useful range spans two decades. A linear ramp spends almost all
        // of its steps near the top, which defeats the purpose -- the midpoint
        // is the tell.
        let total = 1000usize;
        let schedule = BalanceSchedule::anneal(1e-2, 1e-4, total);
        let hold = total / 10;
        let midpoint = schedule.at(hold + (total - hold) / 2);

        let geometric = (1e-2f64 * 1e-4).sqrt(); // 1e-3
        let linear = (1e-2 + 1e-4) / 2.0; // ~5e-3
        assert!(
            (midpoint - geometric).abs() < geometric * 0.05,
            "midpoint {midpoint} should be the geometric mean {geometric}"
        );
        assert!(
            midpoint < linear / 2.0,
            "and nowhere near the arithmetic mean"
        );
    }

    #[test]
    fn test_a_zero_endpoint_falls_back_to_linear() {
        // "Decay the balance loss all the way off" is a reasonable request and
        // zero has no logarithm, so the geometric path must not produce a NaN.
        let schedule = BalanceSchedule::anneal(1e-2, 0.0, 100);
        for step in 0..=200 {
            let w = schedule.at(step);
            assert!(w.is_finite(), "step {step} gave {w}");
            assert!((0.0..=1e-2 + 1e-12).contains(&w), "step {step} gave {w}");
        }
        assert!(
            schedule.at(200).abs() < 1e-12,
            "it should actually reach zero"
        );
    }

    #[test]
    fn test_balance_schedule_parsing_round_trips() -> anyhow::Result<()> {
        assert_eq!(
            BalanceSchedule::parse("constant", 0.02, 100)?.name(),
            "constant"
        );
        assert_eq!(
            BalanceSchedule::parse("anneal", 0.02, 100)?.name(),
            "anneal"
        );
        assert!(BalanceSchedule::parse("nope", 0.02, 100).is_err());

        // Annealing ends two decades below where it starts.
        let annealed = BalanceSchedule::parse("anneal", 0.02, 100)?;
        assert!((annealed.at(0) - 0.02).abs() < 1e-12);
        assert!((annealed.at(100) - 0.0002).abs() < 1e-9);
        Ok(())
    }

    #[test]
    fn test_wsd_and_sketch_certificates_pass() -> anyhow::Result<()> {
        for c in wsd_sketch_certificate_checks()? {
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
    fn test_wsd_fractions_and_the_sensor_only_moves_the_decay_earlier() -> anyhow::Result<()> {
        let mut w = Wsd::from_fractions(1e-3, 2000, 0.8, 0.2, 0.1)?;
        assert_eq!(
            (w.warmup_steps, w.decay_start, w.decay_steps),
            (100, 1600, 400)
        );
        assert_eq!(w.at(1599), 1e-3);
        assert!((w.at(1999) - 1e-4).abs() < 1e-15, "{}", w.at(1999));
        assert!(w.at(1800) < 1e-3 && w.at(1800) > 1e-4);
        assert!(
            !w.start_decay_at(1700),
            "never later than the budget's start"
        );
        assert!(w.start_decay_at(1200));
        assert_eq!(w.decay_start, 1200);
        assert!(Wsd::from_fractions(1e-3, 10, 1.5, 0.2, 0.1).is_err());
        assert!(Wsd::from_fractions(-1.0, 10, 0.5, 0.2, 0.1).is_err());
        let sensor = DecaySensor::new(0.05, 10)?;
        assert!(!sensor.fires(9, 0.01), "before min_step");
        assert!(sensor.fires(10, 0.01));
        assert!(!sensor.fires(10, 0.06));
        assert!(!sensor.fires(10, f64::NAN));
        assert!(DecaySensor::new(0.0, 0).is_err());
        assert!(GradSketch::new(GradSketchConfig {
            dim: 0,
            ..GradSketchConfig::default()
        })
        .is_err());
        Ok(())
    }

    #[test]
    fn test_ema_on_device_detaches_autodiff_and_forces_lazy_live_params() -> anyhow::Result<()> {
        use burn::module::ModuleVisitor;
        use burn_autodiff::Autodiff;
        use burn_ndarray::NdArray;
        use burn_nn::{Linear, LinearConfig};

        type A = Autodiff<NdArray<f32>>;

        #[derive(Module, Debug)]
        struct Tiny<B: Backend> {
            bias: Param<Tensor<B, 1>>,
            proj: Linear<B>,
        }

        struct RequiresGradCheck {
            any_requires_grad: bool,
        }

        impl<B: Backend> ModuleVisitor<B> for RequiresGradCheck {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<B, D>>) {
                if param.val().is_require_grad() {
                    self.any_requires_grad = true;
                }
            }
        }

        let device = Default::default();
        let initial = Tiny::<A> {
            bias: Param::from_tensor(Tensor::<A, 1>::zeros([4], &device)).set_require_grad(true),
            proj: LinearConfig::new(4, 3).init(&device),
        };
        crate::tensor_ext::force_initialization(&initial);
        let mut ema = Ema::new(&initial, 0.5);

        // Build a live module with unforced lazy parameters; `Ema::update`
        // must materialize them before cloning `live` as its temporary
        // placeholder, and the resulting shadow must not require gradients.
        let live = Tiny::<A> {
            bias: Param::from_tensor(Tensor::<A, 1>::ones([4], &device)).set_require_grad(true),
            proj: LinearConfig::new(4, 3).init(&device),
        };
        let mut before_init = live.proj.weight.is_initialized();
        assert!(!before_init || !live.proj.bias.as_ref().is_none_or(|b| b.is_initialized()));
        ema.update::<A>(&live);
        assert!(live.proj.weight.is_initialized());
        before_init = ema.shadow().proj.weight.is_initialized();
        assert!(before_init);

        let mut check = RequiresGradCheck {
            any_requires_grad: false,
        };
        ema.shadow().visit(&mut check);
        assert!(!check.any_requires_grad, "EMA shadow must stay detached");
        Ok(())
    }
}
