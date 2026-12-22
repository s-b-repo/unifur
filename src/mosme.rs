//! Mixture of Specialized Micro Experts (roadmap Phase 18).
//!
//! Experts are grouped into **boxes** — a `coding` box holding a Rust expert, a
//! Python expert and a secure-code expert; a `cybersecurity` box holding its
//! own specialists — and routing is two-level: a box router picks domains, then
//! a per-box expert router picks specialists within them. The catalogue lives
//! in [`crate::expert_index`], separately from the weights, so an inference
//! engine can decide *what to load* before loading anything.
//!
//! # Why there is no single `Expert` trait
//!
//! A specialist can be three different things, and they are not variants of one
//! idea — they sit at different levels of the architecture and mix in different
//! spaces:
//!
//! | Kind | Signature | Mixed in | Valid because |
//! |---|---|---|---|
//! | MLP sub-layer | `[T, h] -> [T, h]` | feature space | the result feeds a residual add |
//! | LoRA adapter | delta on one `Linear` | weight-delta space | branches are linear in `x`, so `sum_e g_e x A_e B_e = x (sum_e g_e dW_e)` |
//! | Micro-model | `(pixels, zt, sigmas) -> logits` | probability space | a convex combination of distributions is a distribution |
//!
//! A common trait would have to accept the union of three input shapes and
//! return the union of three output shapes — a sum type pretending to be a
//! product, with an `expect()` at every call site. Burn also removes the usual
//! escape hatch: `Module` is not implemented for `Box<T>`, so `Box<dyn Trait>`
//! is unavailable.
//!
//! **What is genuinely shared is the router and the index, not the expert.** So
//! there is one [`HierarchicalRouter`], one balance loss and one manifest,
//! applied at three *sites*. A box is homogeneous in kind, and `kind` is
//! therefore a property of the site rather than of the individual expert. That
//! costs nothing — the user's own example ("coding: Rust, Python, secure-code")
//! is naturally homogeneous — and it avoids the union-type mess entirely.
//!
//! # Disabled experts are masked, not removed
//!
//! An expert can be switched off by adding `-inf` to its router logit.
//! `exp(-inf - max) == 0.0` exactly, so its gate is *exactly* zero and every
//! other gate in the box is bit-identical to what it was before. That is what
//! makes growing a model with a new expert a provable no-op until the expert is
//! deliberately enabled, and it is why the mask is a `Param<Tensor>` rather
//! than a `Vec<bool>`: Burn gives `bool` fields of a module an `EmptyRecord`,
//! so a `Vec<bool>` would silently fail to survive a checkpoint round trip.

use burn::{
    module::{Module, Param},
    tensor::{activation::softmax, backend::Backend, IndexingUpdateOp, Int, Tensor},
};
use burn_nn::{LayerNorm, LayerNormConfig, Linear, LinearConfig};

use crate::{
    dblock::DblockClassifier,
    expert_index::{
        BalanceWeights, BoxEntry, BoxLayout, ExpertEntry, ExpertIndex, ExpertKind, MosmeSpec,
        RoutingSpec, SiteKind, WeightLocator,
    },
    moe::{
        entropy_of_rows, layer_routing, scatter_gates, weighted_switch_loss, ExpertMlp,
        LayerRouting, MoEConfig, MoELayer, TopKRouter,
    },
    quantize::{LoraAdapter, LoraConfig},
};

/// LayerNorm epsilon of a [`SharedMicroExpert`]. The routed [`ExpertMlp`]s
/// carry no norm at all, so the shared expert's is this constant: 1e-5, the
/// value the rest of the crate's transformer norms use.
const SHARED_NORM_EPS: f64 = 1e-5;

/// Configuration of a hierarchical expert site.
#[derive(Debug, Clone)]
pub struct MosmeConfig {
    pub hidden_size: usize,
    pub cond_size: usize,
    pub intermediate_size: usize,
    pub route_on_tokens: bool,
    pub spec: MosmeSpec,
    /// Attach loss-free selection biases to every router (roadmap 23.5).
    pub balance_bias: bool,
    /// Always-on micro experts at this site, added to the routed mixture
    /// unconditionally (Step-5 style: one shared expert plus the routed
    /// sparse ones). `0` is every checkpoint written before the option
    /// existed — no expert, no parameter, and the output is bit-identical to
    /// a site without one. The gate starts at 1, so a fresh site with the
    /// option on is `shared(x) + routed(x)`, not `routed(x)`.
    pub shared_experts: usize,
    /// Width of the per-token routing state appended to every router's
    /// input (roadmap 25.4); `0` appends nothing.
    pub state_size: usize,
}

impl MosmeConfig {
    pub fn new(hidden_size: usize, cond_size: usize, spec: MosmeSpec) -> Self {
        Self {
            hidden_size,
            cond_size,
            intermediate_size: hidden_size.saturating_mul(2),
            route_on_tokens: spec.route_on_tokens,
            spec,
            balance_bias: false,
            shared_experts: 0,
            state_size: 0,
        }
    }

    pub fn with_intermediate_size(mut self, size: usize) -> Self {
        self.intermediate_size = size;
        self
    }

    /// Give every router a loss-free selection bias (roadmap 23.5).
    pub fn with_balance_bias(mut self, enabled: bool) -> Self {
        self.balance_bias = enabled;
        self
    }

    /// Give this site `count` always-on micro experts. `0` removes them.
    pub fn with_shared_experts(mut self, count: usize) -> Self {
        self.shared_experts = count;
        self
    }

    /// Append a routing state of this width to every router's input
    /// (roadmap 25.4).
    pub fn with_state_size(mut self, size: usize) -> Self {
        self.state_size = size;
        self
    }

    /// Width of the router's input vector.
    pub fn router_input_size(&self) -> usize {
        let base = if self.route_on_tokens {
            self.cond_size + self.hidden_size
        } else {
            self.cond_size
        };
        base + self.state_size
    }

    pub fn total_experts(&self) -> usize {
        self.spec.num_experts()
    }

    pub fn balance(&self) -> BalanceWeights {
        self.spec.balance
    }

    /// The flat [`MoEConfig`] this reduces to when there is exactly one box.
    ///
    /// `None` for a multi-box config. Used by the reduction certificate, which
    /// asserts the hierarchical path is a strict generalization rather than a
    /// parallel implementation.
    pub fn as_flat_moe(&self) -> Option<MoEConfig> {
        if self.spec.boxes.len() != 1 {
            return None;
        }
        Some(
            MoEConfig::new(
                self.hidden_size,
                self.cond_size,
                self.spec.boxes[0].experts.len(),
            )
            .with_top_k(self.spec.top_expert)
            .with_intermediate_size(self.intermediate_size)
            .with_token_routing(self.route_on_tokens),
        )
    }
}

/// Everything the gates and the balance loss need, kept per level so a
/// certificate can bound each one independently rather than only the total.
#[derive(Debug, Clone)]
pub struct HierarchicalGates<B: Backend> {
    /// `[T, K]`, sparse and renormalized; each row sums to 1.
    pub box_gates: Tensor<B, 2>,
    /// `[T, K]`, the dense box softmax before top-k.
    pub box_probs: Tensor<B, 2>,
    /// `[T, K]`, the raw box-router logits.
    ///
    /// Kept alongside the probabilities because the z-loss needs the *scale*
    /// the softmax throws away: `softmax(x) == softmax(x + c)`, so a router can
    /// drift arbitrarily large while every probability stays put.
    pub box_logits: Tensor<B, 2>,
    /// `[T, 1]`, top-1 box per token.
    pub top_box_idx: Tensor<B, 2, Int>,
    /// Per box `[T, E_i]`, sparse and renormalized; each row sums to 1.
    pub expert_gates: Vec<Tensor<B, 2>>,
    /// Per box `[T, E_i]`, the dense post-mask softmax before top-k.
    pub expert_probs: Vec<Tensor<B, 2>>,
    /// Per box `[T, E_i]`, the post-mask logits.
    pub expert_logits: Vec<Tensor<B, 2>>,
    /// Per box `[T, 1]`, top-1 expert within that box.
    pub top_expert_idx: Vec<Tensor<B, 2, Int>>,
}

impl<B: Backend> HierarchicalGates<B> {
    /// `g(i, j) = box_gates[:, i] * expert_gates[i][:, j]`, per box `[T, E_i]`.
    pub fn composed(&self) -> Vec<Tensor<B, 2>> {
        self.expert_gates
            .iter()
            .enumerate()
            .map(|(i, g)| self.box_gates.clone().narrow(1, i, 1) * g.clone())
            .collect()
    }

    /// The same, flattened over the global expert index: `[T, sum_i E_i]`.
    pub fn composed_flat(&self) -> Tensor<B, 2> {
        Tensor::cat(self.composed(), 1)
    }

    /// Share of traffic each box received, `[1, K]`. Sums to 1 because each
    /// row of `box_gates` does.
    pub fn box_traffic(&self) -> Tensor<B, 2> {
        self.box_gates.clone().mean_dim(0)
    }

    /// The **dense** composed distribution `box_probs[:, i] * expert_probs[i]`
    /// over the global expert index, `[T, sum_i E_i]`. Each row sums to 1: the
    /// box softmax sums to 1 over boxes and each expert softmax to 1 within
    /// its box, so their product is a distribution over every expert.
    pub fn composed_probs_flat(&self) -> Tensor<B, 2> {
        Tensor::cat(
            self.expert_probs
                .iter()
                .enumerate()
                .map(|(i, p)| self.box_probs.clone().narrow(1, i, 1) * p.clone())
                .collect(),
            1,
        )
    }

    /// Load, probability mass and routing entropy over the global expert
    /// index (roadmap 23.6). The top-1 expert is the arg-max of the composed
    /// *gates*, i.e. the expert that actually won; the mass and the entropy
    /// come from the dense composed distribution.
    pub fn layer_routing(&self) -> LayerRouting<B> {
        let probs = self.composed_probs_flat();
        let top1 = self.composed_flat().argmax(1); // [T, 1]
        let total = probs.dims()[1];
        let mut routing = layer_routing(&probs, &top1, total);
        routing.entropy = entropy_of_rows(&probs).detach();
        routing
    }

    /// Hierarchical load balancing.
    ///
    /// The box level is the plain Switch loss over boxes. The expert level is
    /// computed **per box, weighted by that box's gate**, then combined as a
    /// convex sum with the box traffic shares. Weighting matters: balancing
    /// experts uniformly over all tokens would push balance pressure into
    /// boxes the router never selects, which is the wrong gradient — a box
    /// that receives no traffic should contribute nothing.
    pub fn balance_loss(&self, weights: BalanceWeights) -> BalanceBreakdown<B> {
        let device = self.box_gates.device();
        let [t, num_boxes] = self.box_gates.dims();

        let ones = Tensor::<B, 2>::ones([t, 1], &device);
        let box_loss = weighted_switch_loss(&self.box_probs, &self.top_box_idx, &ones, num_boxes);

        let traffic = self.box_traffic(); // [1, K]
        let mut per_box = Vec::with_capacity(num_boxes);
        let mut expert_loss: Option<Tensor<B, 1>> = None;
        for i in 0..num_boxes {
            let gate = self.box_gates.clone().narrow(1, i, 1); // [T, 1]
            let width = self.expert_probs[i].dims()[1];
            let l =
                weighted_switch_loss(&self.expert_probs[i], &self.top_expert_idx[i], &gate, width);
            let share = traffic.clone().narrow(1, i, 1).reshape([1]);
            let term = l.clone() * share;
            expert_loss = Some(match expert_loss {
                None => term,
                Some(acc) => acc + term,
            });
            per_box.push(l);
        }
        let expert_loss = expert_loss.unwrap_or_else(|| Tensor::zeros([1], &device));

        // Router z-loss, both levels. The expert level is weighted by box
        // traffic for the same reason the balance term is: a box the router
        // never selects should contribute no pressure, and its logits are not
        // the ones that will overflow.
        let mut z_loss = crate::moe::router_z_loss(&self.box_logits);
        for i in 0..num_boxes {
            let share = traffic.clone().narrow(1, i, 1).reshape([1]);
            z_loss = z_loss + crate::moe::router_z_loss(&self.expert_logits[i]) * share;
        }

        // `total` is the *balance* loss only. The z-loss is reported alongside
        // and weighted by the caller: it is a numerical stabilizer, not a
        // routing regularizer, and multiplying it by the balance weight (and
        // decaying it with a balance schedule) is exactly the mistake this
        // separation exists to prevent.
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

/// Balance loss, kept per level so each can be bounded independently.
#[derive(Debug, Clone)]
pub struct BalanceBreakdown<B: Backend> {
    pub box_loss: Tensor<B, 1>,
    pub expert_loss: Tensor<B, 1>,
    pub per_box: Vec<Tensor<B, 1>>,
    /// Router z-loss, summed over both routing levels. **Unweighted** — see
    /// [`crate::vit::RouterAux`] for why it is not folded into `total`.
    pub z_loss: Tensor<B, 1>,
    /// The weighted balance loss: `w_box * box_loss + w_expert * expert_loss`.
    /// Does **not** include the z-loss.
    pub total: Tensor<B, 1>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct MaskCacheKey {
    box_mask_id: Option<burn::module::ParamId>,
    mask_ids: Vec<burn::module::ParamId>,
}

#[derive(Debug, Clone)]
struct MaskCacheValue {
    key: MaskCacheKey,
    enabled_boxes: Vec<bool>,
    layout: BoxLayout,
}

/// Host-side cache of per-box and per-expert enabled flags derived from a
/// [`HierarchicalRouter`]'s non-trainable mask tensors.
///
/// Keyed by the mask parameters' random 64-bit `ParamId`s so any
/// `load_record` (including on a parent module) or `Param::from_tensor`
/// replacement automatically invalidates stale entries without adding a host
/// sync on cache hits. `set_enabled`, `set_box_enabled`, and `grown` refresh
/// it eagerly. Wrapped in `RwLock` so `HierarchicalRouter` stays `Sync`.
#[derive(Debug)]
struct MaskCache(std::sync::RwLock<Option<MaskCacheValue>>);

impl Default for MaskCache {
    fn default() -> Self {
        Self(std::sync::RwLock::new(None))
    }
}

impl Clone for MaskCache {
    fn clone(&self) -> Self {
        let value = self
            .0
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        Self(std::sync::RwLock::new(value))
    }
}

impl MaskCache {
    fn new(key: MaskCacheKey, enabled_boxes: Vec<bool>, layout: BoxLayout) -> Self {
        Self(std::sync::RwLock::new(Some(MaskCacheValue {
            key,
            enabled_boxes,
            layout,
        })))
    }

    fn set(&self, key: MaskCacheKey, enabled_boxes: Vec<bool>, layout: BoxLayout) {
        let mut guard = self
            .0
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = Some(MaskCacheValue {
            key,
            enabled_boxes,
            layout,
        });
    }

    fn clear(&self) {
        let mut guard = self
            .0
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = None;
    }
}

/// Two-level router: boxes, then experts within them.
#[derive(Module, Debug)]
pub struct HierarchicalRouter<B: Backend> {
    box_router: TopKRouter<B>,
    expert_routers: Vec<TopKRouter<B>>,
    /// Per box `[1, E_i]`: `0.0` for an enabled expert, `-inf` for a disabled
    /// one. Non-trainable, but a real tensor so it persists.
    masks: Vec<Param<Tensor<B, 2>>>,
    /// `[1, K]`: `0.0` for an enabled box, `-inf` for a disabled one, added to
    /// the box-router logits exactly as `masks` is added to an expert
    /// router's. Non-trainable. `None` -- every checkpoint written before box
    /// masking existed, and every router whose boxes are all enabled -- adds
    /// nothing, so those routers compute exactly what they always did. It is
    /// how an expert module absent from a composition is switched off
    /// (`crate::modules`): `exp(-inf - max) == 0`, so the box's gate is exactly
    /// zero and every other box's gate is untouched.
    box_mask: Option<Param<Tensor<B, 2>>>,
    #[module(skip)]
    mask_cache: MaskCache,
    top_box: usize,
    top_expert: usize,
    route_on_tokens: bool,
    /// Width of the routing state every router input ends with (roadmap
    /// 25.4); `0` for none.
    state_size: usize,
}

impl<B: Backend> HierarchicalRouter<B> {
    pub fn new(config: &MosmeConfig, device: &B::Device) -> Self {
        let layout = config.spec.layout();
        let input = config.router_input_size();
        let num_boxes = layout.num_boxes();

        let expert_routers = (0..num_boxes)
            .map(|i| TopKRouter::new(input, layout.experts_in(i), device))
            .collect();
        let masks: Vec<Param<Tensor<B, 2>>> = (0..num_boxes)
            .map(|i| mask_param(&layout, i, device))
            .collect();

        let box_enabled = config.spec.box_enabled();
        let box_mask = box_enabled
            .iter()
            .any(|enabled| !enabled)
            .then(|| box_mask_param(&box_enabled, device));
        let key = MaskCacheKey {
            box_mask_id: box_mask.as_ref().map(|m| m.id),
            mask_ids: masks.iter().map(|m| m.id).collect(),
        };
        let mask_cache = MaskCache::new(key, box_enabled, layout);
        let mut router = Self {
            box_router: TopKRouter::new(input, num_boxes, device),
            expert_routers,
            masks,
            box_mask,
            mask_cache,
            top_box: config.spec.top_box.max(1),
            top_expert: config.spec.top_expert.max(1),
            route_on_tokens: config.route_on_tokens,
            state_size: config.state_size,
        };
        if config.balance_bias {
            router.ensure_balance_bias();
        }
        router
    }

    /// Attach zero selection biases to the box router and every expert
    /// router that lacks one (roadmap 23.5).
    pub fn ensure_balance_bias(&mut self) {
        self.box_router.ensure_balance_bias();
        for router in &mut self.expert_routers {
            router.ensure_balance_bias();
        }
    }

    pub fn has_balance_bias(&self) -> bool {
        self.box_router.has_balance_bias()
    }

    /// The expert-level selection biases, one vector per box, on the host.
    /// Empty when no bias is attached.
    pub fn balance_biases(&self) -> Vec<Vec<f32>> {
        self.expert_routers
            .iter()
            .filter_map(|r| r.balance_bias())
            .map(|b| b.into_data().convert::<f32>().iter::<f32>().collect())
            .collect()
    }

    /// Nudge every selection bias against the observed load, given the load
    /// over the **global** expert index (roadmap 23.5). Each box's expert
    /// router sees its own slice, renormalized to the traffic that box
    /// received; the box router sees the per-box totals.
    pub fn nudge_balance_bias(&mut self, load_flat: &[f32], rate: f32) {
        // audit-allow: shape precondition: load/state tensors are built by the same forward pass from this module's config; mismatch is a programming error
        assert_eq!(
            load_flat.len(),
            self.total_experts(),
            "one load fraction per expert required"
        );
        let mut offset = 0;
        let mut box_load = Vec::with_capacity(self.num_boxes());
        for router in &mut self.expert_routers {
            let width = router.width();
            let slice = &load_flat[offset..offset + width];
            let total: f32 = slice.iter().sum();
            box_load.push(total);
            if total > 0.0 {
                let local: Vec<f32> = slice.iter().map(|v| v / total).collect();
                router.nudge_balance_bias(&local, rate);
            }
            offset += width;
        }
        self.box_router.nudge_balance_bias(&box_load, rate);
    }

    pub fn num_boxes(&self) -> usize {
        self.expert_routers.len()
    }

    pub fn experts_in(&self, box_idx: usize) -> usize {
        self.expert_routers
            .get(box_idx)
            .map_or(0, TopKRouter::width)
    }

    pub fn experts_per_box(&self) -> Vec<usize> {
        self.expert_routers.iter().map(TopKRouter::width).collect()
    }

    pub fn total_experts(&self) -> usize {
        self.expert_routers.iter().map(TopKRouter::width).sum()
    }

    pub fn top_box(&self) -> usize {
        self.top_box
    }

    pub fn top_expert(&self) -> usize {
        self.top_expert
    }

    fn trainable_projections(&self) -> TrainableSet {
        TrainableSet::from_ids(
            std::iter::once(&self.box_router)
                .chain(&self.expert_routers)
                .flat_map(TopKRouter::projection_ids)
                .collect(),
        )
    }

    fn mask_cache_key(&self) -> MaskCacheKey {
        MaskCacheKey {
            box_mask_id: self.box_mask.as_ref().map(|m| m.id),
            mask_ids: self.masks.iter().map(|m| m.id).collect(),
        }
    }

    fn read_box_enabled_uncached(&self) -> Vec<bool> {
        match &self.box_mask {
            None => vec![true; self.num_boxes()],
            Some(mask) => mask
                .val()
                .into_data()
                .convert::<f32>()
                .iter::<f32>()
                .map(f32::is_finite)
                .collect(),
        }
    }

    fn read_layout_uncached(&self) -> BoxLayout {
        BoxLayout::new(
            self.masks
                .iter()
                .map(|m| {
                    m.val()
                        .into_data()
                        .convert::<f32>()
                        .iter::<f32>()
                        .map(f32::is_finite)
                        .collect()
                })
                .collect(),
        )
    }

    fn with_mask_cache<R>(&self, f: impl FnOnce(&[bool], &BoxLayout) -> R) -> R {
        let key = self.mask_cache_key();
        {
            let guard = self
                .mask_cache
                .0
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(entry) = guard.as_ref() {
                if entry.key == key {
                    return f(&entry.enabled_boxes, &entry.layout);
                }
            }
        }
        let enabled_boxes = self.read_box_enabled_uncached();
        let layout = self.read_layout_uncached();
        let out = f(&enabled_boxes, &layout);
        self.mask_cache.set(key, enabled_boxes, layout);
        out
    }

    fn mask_state(&self) -> (Vec<bool>, BoxLayout) {
        self.with_mask_cache(|boxes, layout| (boxes.to_vec(), layout.clone()))
    }

    /// Clear the cached per-box and per-expert enabled flags.
    ///
    /// Replacements via `set_enabled`, `set_box_enabled`, `grown`, and
    /// `load_record` invalidate or refresh automatically via `ParamId`; call
    /// this only after an in-place `Param::map` mutation that preserves the
    /// mask's `ParamId`.
    pub fn invalidate_mask_cache(&self) {
        self.mask_cache.clear();
    }

    /// Older trainers could update enabled masks. A finite additive offset
    /// still participates in the dense softmax. Preserve that offset and
    /// dispatch the same experts on both sparse paths.
    pub fn layout(&self) -> BoxLayout {
        self.with_mask_cache(|_, layout| layout.clone())
    }

    /// Assemble the router input from rank-3 token features, exactly as
    /// [`MoELayer::router_logits`] does.
    pub fn router_input(&self, x: &Tensor<B, 3>, cond: &Tensor<B, 2>) -> Tensor<B, 2> {
        let state = Tensor::<B, 3>::empty([1, 1, 0], &x.device());
        self.router_input_with(x, cond, &state)
    }

    /// [`Self::router_input`] with the per-token routing state `[b, n, s]`
    /// appended (roadmap 25.4). A router built without a state takes `None`
    /// and assembles exactly what it always did.
    pub fn router_input_with(
        &self,
        x: &Tensor<B, 3>,
        cond: &Tensor<B, 2>,
        state: &Tensor<B, 3>,
    ) -> Tensor<B, 2> {
        let [b, n, h] = x.dims();
        let base = self.router_input_2d(&x.clone().reshape([b * n, h]), &broadcast_cond(cond, n));
        // Width zero is how "this router keeps no state" is spelled, so there is
        // no `Option` here to be wrong about. The width check is what rejects a
        // state belonging to a differently sized router.
        let s = state.dims()[2];
        // audit-allow: shape precondition: load/state tensors are built by the same forward pass from this module's config; mismatch is a programming error
        assert_eq!(
            s, self.state_size,
            "routing state width {s} does not match the router's {}",
            self.state_size
        );
        if s == 0 {
            return base;
        }
        Tensor::cat(vec![base, state.clone().reshape([b * n, s])], 1)
    }

    /// Width of the routing state this router expects.
    pub fn state_size(&self) -> usize {
        self.state_size
    }

    /// Assemble the router input from already-flat features `[T, h]` and a
    /// matching condition `[T, cond]`.
    pub fn router_input_2d(&self, x: &Tensor<B, 2>, cond: &Tensor<B, 2>) -> Tensor<B, 2> {
        if self.route_on_tokens {
            Tensor::cat(vec![cond.clone(), x.clone()], 1)
        } else {
            cond.clone()
        }
    }

    /// Two-level routing decision for an assembled input `[T, R]`.
    ///
    /// Enabled boxes run their expert router for every token, matching
    /// [`MoELayer`]'s dense-within-box convention. Disabled boxes (whose box
    /// mask entry is `-inf`, so their box probability and gate are exactly
    /// zero) skip their expert router completely and emit finite zero tensors
    /// of the expected shapes, avoiding both wasted work and `0 * NaN`.
    pub fn route(&self, input: Tensor<B, 2>) -> HierarchicalGates<B> {
        let num_boxes = self.num_boxes();
        let enabled_boxes = self.box_enabled();

        let box_logits = self.box_router.logits(input.clone()); // [T, K]
                                                                // A router without a box mask takes exactly its historical path: no
                                                                // add, not even of zeros.
        let box_logits = match &self.box_mask {
            Some(mask) => box_logits + mask.val(),
            None => box_logits,
        };
        let box_probs = softmax(box_logits.clone(), 1);
        let kb = self.top_box.clamp(1, num_boxes);
        let (box_vals, box_idx) = self.box_router.select(&box_logits, &box_probs, kb);
        let box_sum = box_vals.clone().sum_dim(1).clamp_min(1e-12);
        let box_gates = scatter_gates(box_vals / box_sum, box_idx.clone(), num_boxes);
        let top_box_idx = box_idx.narrow(1, 0, 1);

        let t = input.dims()[0];
        let device = input.device();
        let mut expert_gates = Vec::with_capacity(num_boxes);
        let mut expert_probs = Vec::with_capacity(num_boxes);
        let mut expert_logits = Vec::with_capacity(num_boxes);
        let mut top_expert_idx = Vec::with_capacity(num_boxes);

        for i in 0..num_boxes {
            let width = self.expert_routers[i].width();
            if !enabled_boxes.get(i).copied().unwrap_or(false) {
                expert_gates.push(Tensor::<B, 2>::zeros([t, width], &device));
                expert_probs.push(Tensor::<B, 2>::zeros([t, width], &device));
                expert_logits.push(Tensor::<B, 2>::zeros([t, width], &device));
                top_expert_idx.push(Tensor::<B, 2, Int>::zeros([t, 1], &device));
                continue;
            }
            // Adding the mask before the softmax is what makes a disabled
            // expert's gate exactly zero rather than merely small.
            let logits = self.expert_routers[i].logits(input.clone()) + self.masks[i].val();
            let probs = softmax(logits.clone(), 1); // [T, E_i]

            // Clamping to the full width is safe even when some experts are
            // disabled: a masked entry contributes exactly 0.0 to both the
            // top-k values and their sum, so the renormalization is over the
            // enabled entries either way. That avoids a host sync to count
            // them on every forward pass.
            let ke = self.top_expert.clamp(1, width);
            let (vals, idx) = self.expert_routers[i].select(&logits, &probs, ke);
            let sum = vals.clone().sum_dim(1).clamp_min(1e-12);

            expert_gates.push(scatter_gates(vals / sum, idx.clone(), width));
            top_expert_idx.push(idx.narrow(1, 0, 1));
            expert_probs.push(probs);
            expert_logits.push(logits);
        }

        HierarchicalGates {
            box_gates,
            box_probs,
            box_logits,
            top_box_idx,
            expert_gates,
            expert_probs,
            expert_logits,
            top_expert_idx,
        }
    }

    /// Enable or disable one expert by rewriting its mask entry.
    pub fn set_enabled(
        &mut self,
        box_idx: usize,
        expert_idx: usize,
        enabled: bool,
    ) -> anyhow::Result<()> {
        let (box_enabled, mut layout) = self.mask_state();
        if box_idx >= layout.num_boxes() || expert_idx >= layout.experts_in(box_idx) {
            anyhow::bail!("no expert at box {box_idx}, index {expert_idx}");
        }
        let mut flags: Vec<Vec<bool>> = layout.enabled().to_vec();
        flags[box_idx][expert_idx] = enabled;
        if flags[box_idx].iter().all(|e| !e) {
            anyhow::bail!(
                "disabling that expert would leave box {box_idx} empty; the router softmax \
                 would be NaN"
            );
        }
        layout = BoxLayout::new(flags);
        let device = self.masks[box_idx].val().device();
        self.masks[box_idx] = mask_param(&layout, box_idx, &device);
        self.mask_cache
            .set(self.mask_cache_key(), box_enabled, layout);
        Ok(())
    }

    /// Per-box enabled flags read from the cached box mask; all `true` when
    /// the router has none.
    pub fn box_enabled(&self) -> Vec<bool> {
        self.with_mask_cache(|boxes, _| boxes.to_vec())
    }

    /// Whether the router carries a box mask at all.
    pub fn has_box_mask(&self) -> bool {
        self.box_mask.is_some()
    }

    /// Set every box's enabled flag. All `true` on a router without a box
    /// mask leaves it without one (the historical path); anything else
    /// installs or rewrites the mask. Refuses a flag count that is not the box
    /// count and a set with no enabled box, whose softmax would be NaN.
    pub fn set_box_enabled(&mut self, flags: &[bool], device: &B::Device) -> anyhow::Result<()> {
        anyhow::ensure!(
            flags.len() == self.num_boxes(),
            "{} box flags for a router with {} boxes",
            flags.len(),
            self.num_boxes()
        );
        anyhow::ensure!(
            flags.iter().any(|enabled| *enabled),
            "disabling every box would leave the box router softmax NaN"
        );
        if self.box_mask.is_none() && flags.iter().all(|enabled| *enabled) {
            return Ok(());
        }
        let layout = self.layout();
        self.box_mask = Some(box_mask_param(flags, device));
        self.mask_cache
            .set(self.mask_cache_key(), flags.to_vec(), layout);
        Ok(())
    }

    /// Widen to a superset layout: new expert columns are zero-initialized and
    /// masked off, existing columns are preserved bit-exactly.
    ///
    /// The three splices below assume `LinearLayout::Row`, i.e. weights shaped
    /// `[in, out]`, which is what `LinearConfig::new` produces throughout this
    /// crate. The assertion guards against that changing underneath us.
    pub fn grown(mut self, layout: &BoxLayout, device: &B::Device) -> anyhow::Result<Self> {
        if layout.num_boxes() < self.num_boxes() {
            anyhow::bail!("cannot shrink the box count");
        }
        let mut flags = self.box_enabled();

        for i in 0..self.num_boxes() {
            let old = self.expert_routers[i].width();
            let new = layout.experts_in(i);
            if new < old {
                anyhow::bail!("cannot shrink box {i} from {old} to {new} experts");
            }
            if new == old {
                self.masks[i] = mask_param(layout, i, device);
                continue;
            }
            self.expert_routers[i] = grow_router(&self.expert_routers[i], new, device)?;
            self.masks[i] = mask_param(layout, i, device);
        }

        // Whole new boxes widen the box router too.
        if layout.num_boxes() > self.num_boxes() {
            let input = self.box_router.weight_dims()?[0];
            self.box_router = grow_router(&self.box_router, layout.num_boxes(), device)?;
            for i in self.expert_routers.len()..layout.num_boxes() {
                self.expert_routers
                    .push(TopKRouter::new(input, layout.experts_in(i), device));
                self.masks.push(mask_param(layout, i, device));
            }
            // An existing box mask widens with enabled entries, the historical
            // meaning of a grown box; a router without one stays without one.
            flags.resize(layout.num_boxes(), true);
            if self.box_mask.is_some() {
                self.box_mask = Some(box_mask_param(&flags, device));
            }
        }
        self.mask_cache
            .set(self.mask_cache_key(), flags, layout.clone());
        Ok(self)
    }
}

/// `[1, K]` of `0.0` / `-inf` from per-box enabled flags, non-trainable.
fn box_mask_param<B: Backend>(flags: &[bool], device: &B::Device) -> Param<Tensor<B, 2>> {
    let values: Vec<f32> = flags
        .iter()
        .map(|enabled| if *enabled { 0.0 } else { f32::NEG_INFINITY })
        .collect();
    let tensor = Tensor::<B, 1>::from_floats(values.as_slice(), device)
        .reshape([1, flags.len()])
        .detach();
    Param::from_tensor(tensor).set_require_grad(false)
}

/// `[1, E_i]` of `0.0` / `-inf`, non-trainable.
fn mask_param<B: Backend>(
    layout: &BoxLayout,
    box_idx: usize,
    device: &B::Device,
) -> Param<Tensor<B, 2>> {
    let width = layout.experts_in(box_idx);
    let values: Vec<f32> = (0..width)
        .map(|e| {
            if layout.is_enabled(box_idx, e) {
                0.0
            } else {
                f32::NEG_INFINITY
            }
        })
        .collect();
    let tensor = Tensor::<B, 1>::from_floats(values.as_slice(), device)
        .reshape([1, width])
        .detach();
    Param::from_tensor(tensor).set_require_grad(false)
}

/// Widen a router's output, preserving existing columns exactly.
fn grow_router<B: Backend>(
    router: &TopKRouter<B>,
    width: usize,
    device: &B::Device,
) -> anyhow::Result<TopKRouter<B>> {
    let dims = router.weight_dims()?;
    let (input, old) = (dims[0], dims[1]);
    anyhow::ensure!(width >= old, "cannot shrink a router");

    let weight = Tensor::cat(
        vec![
            router.weight(),
            Tensor::<B, 2>::zeros([input, width - old], device),
        ],
        1,
    );
    let bias = router
        .bias()
        .map(|b| Tensor::cat(vec![b, Tensor::<B, 1>::zeros([width - old], device)], 0));
    // The selection bias widens with zeros too: a new expert starts with no
    // history to be nudged by.
    let balance_bias = router
        .balance_bias()
        .map(|b| Tensor::cat(vec![b, Tensor::<B, 2>::zeros([1, width - old], device)], 1));
    Ok(TopKRouter::from_parts(weight, bias).with_balance_bias(balance_bias))
}

/// Whether `token_sparse` may pull routing gates and `valid` masks back to
/// the host for index-based gather/scatter dispatch.
///
/// On `NdArray` (CPU), host readback is in-memory and stall-free. On GPU/device
/// backends (CUDA, WGPU, Fusion, etc.), calling `.into_data()` per box per
/// layer forces a blocking D2H sync on every forward pass, so `token_sparse`
/// falls back to the zero-sync cached-mask skipping loop instead.
fn supports_host_token_gather<B: Backend>(device: &B::Device) -> bool {
    B::name(device).to_ascii_lowercase().contains("ndarray")
}
/// Broadcast a per-example condition `[b, cond]` to per-token `[b * n, cond]`.
fn broadcast_cond<B: Backend>(cond: &Tensor<B, 2>, n: usize) -> Tensor<B, 2> {
    let [b, c] = cond.dims();
    cond.clone()
        .unsqueeze_dim::<3>(1)
        .repeat_dim(1, n)
        .reshape([b * n, c])
}

pub(crate) fn module_shapes<B: Backend, M: Module<B>>(module: &M) -> Vec<Vec<usize>> {
    #[derive(Default)]
    struct Shapes(Vec<Vec<usize>>);
    impl<B: Backend> burn::module::ModuleVisitor<B> for Shapes {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<B, D>>) {
            self.0.push(param.dims().to_vec());
        }
    }
    let mut shapes = Shapes::default();
    module.visit(&mut shapes);
    shapes.0
}

// -------------------------------------------------- site (c): FFN slot --

/// Output of [`MosmeFeedForward::forward`].
#[derive(Debug, Clone)]
pub struct MosmeOutput<B: Backend> {
    pub output: Tensor<B, 3>,
    pub balance: BalanceBreakdown<B>,
    pub gates: HierarchicalGates<B>,
}

/// An **always-on** micro expert: a gated feed-forward that every token goes
/// through, added to the routed mixture unconditionally.
///
/// This is the shape of Step-5's dispatch (one shared expert plus the routed
/// sparse ones), and the reason it exists is architectural rather than
/// cosmetic: a purely routed site can send *no* expert to a token whose
/// input no box was confident about, so the site's contribution collapses to
/// whatever the residual stream carried. A shared expert guarantees a learned
/// transformation is always applied, which is what lets the routed experts be
/// sparse without the site going quiet.
///
/// The gate is a learned scalar initialised to 1, so the expert is live from
/// the first step rather than having to be grown into. A gate of 0 makes the
/// expert an exact no-op, which the reduction certificate checks bit for bit
/// — and which is how a site whose shared expert turned out to be a liability
/// can be switched off without retraining the rest.
#[derive(Module, Debug)]
pub struct SharedMicroExpert<B: Backend> {
    norm: LayerNorm<B>,
    up: Linear<B>,
    down: Linear<B>,
    /// The scalar this expert's contribution is scaled by.
    gate: Param<Tensor<B, 1>>,
}

impl<B: Backend> SharedMicroExpert<B> {
    /// Build `count` shared experts of `hidden` width. The intermediate width
    /// matches the routed experts' so a site's parameter budget is stated once.
    pub fn new(
        count: usize,
        hidden: usize,
        intermediate: usize,
        eps: f64,
        device: &B::Device,
    ) -> Vec<Self> {
        (0..count)
            .map(|_| Self {
                norm: LayerNormConfig::new(hidden).with_epsilon(eps).init(device),
                up: LinearConfig::new(hidden, intermediate).init(device),
                down: LinearConfig::new(intermediate, hidden).init(device),
                gate: Param::from_tensor(Tensor::<B, 1>::ones([1], device)),
            })
            .collect()
    }

    /// The expert's scalar gate, on the host. `None` when it cannot be read.
    pub fn gate(&self) -> Option<f32> {
        let values: Vec<f32> = self
            .gate
            .val()
            .into_data()
            .convert::<f32>()
            .iter::<f32>()
            .collect();
        values.first().copied()
    }

    /// Set the expert's gate, for a reduction that must hold bit for bit.
    pub fn set_gate(&mut self, value: f32) {
        let device = self.gate.val().device();
        self.gate = Param::from_tensor(Tensor::<B, 1>::from_floats([value], &device));
    }

    /// `[T, hidden] -> [T, hidden]`, scaled by the gate.
    ///
    /// The activation is the crate's `exact_gelu`, the same one
    /// [`ExpertMlp::forward`] uses: a shared expert that silently used a
    /// different activation would not be comparable with the routed ones, and
    /// every "the shared expert is worth its parameters" measurement would be
    /// confounded by it.
    pub fn forward(&self, x: Tensor<B, 2>) -> Tensor<B, 2> {
        // The same idiom `ExpertMlp::forward` uses, rank for rank: a rank-2
        // input, the rank-3 detour `exact_gelu` is typed for, and back to
        // rank 2 — so a shared expert is directly comparable with a routed
        // one instead of merely similar.
        let normed = self.norm.forward(x);
        let hidden = crate::tensor_ext::exact_gelu(self.up.forward(normed).unsqueeze_dim::<3>(1))
            .squeeze_dim::<2>(1);
        self.down.forward(hidden) * self.gate.val().reshape([1, 1])
    }
}

/// A transformer block's feed-forward, replaced by boxes of MLP experts —
/// plus, when configured, the always-on [`SharedMicroExpert`]s every token
/// goes through.
#[derive(Module, Debug)]
pub struct MosmeFeedForward<B: Backend> {
    router: HierarchicalRouter<B>,
    /// `boxes[i]` holds `E_i` experts. Ragged box sizes are supported because
    /// `Vec<T>` is itself a Burn `Module`.
    boxes: Vec<Vec<ExpertMlp<B>>>,
    /// The always-on micro experts, present iff `shared_experts > 0`.
    ///
    /// An `Option`, deliberately: Burn zips an `Option` field with its
    /// record, so a checkpoint written before shared experts existed — whose
    /// record has no `shared` entry at all — loads back as `None` (no shared
    /// expert, the site it recorded unchanged) instead of failing the load
    /// the way a bare `Vec` field would. The same reasoning the balance-bias
    /// field records at roadmap 23.5.
    shared: Option<Vec<SharedMicroExpert<B>>>,
    balance: BalanceWeights,
}

impl<B: Backend> MosmeFeedForward<B> {
    pub fn new(config: &MosmeConfig, device: &B::Device) -> Self {
        let layout = config.spec.layout();
        let boxes = (0..layout.num_boxes())
            .map(|i| {
                (0..layout.experts_in(i))
                    .map(|_| ExpertMlp::new(config.hidden_size, config.intermediate_size, device))
                    .collect()
            })
            .collect();
        let shared = (config.shared_experts > 0).then(|| {
            SharedMicroExpert::new(
                config.shared_experts,
                config.hidden_size,
                config.intermediate_size,
                SHARED_NORM_EPS,
                device,
            )
        });
        let layer = Self {
            router: HierarchicalRouter::new(config, device),
            boxes,
            shared,
            balance: config.balance(),
        };
        // Burn initialises lazily, and cloning an unforced parameter draws a
        // *different* value while keeping the same id — so a reduction that
        // clones this layer (the shared-expert identity, and any
        // checkpoint-then-compare) would otherwise measure the draw rather
        // than the identity. Materialise everything once, here.
        crate::tensor_ext::force_initialization(&layer);
        layer
    }

    pub fn router(&self) -> &HierarchicalRouter<B> {
        &self.router
    }

    /// Configured router z-loss weight.
    pub fn z_level(&self) -> f64 {
        self.balance.z_level
    }

    pub fn router_mut(&mut self) -> &mut HierarchicalRouter<B> {
        &mut self.router
    }

    /// See [`HierarchicalRouter::ensure_balance_bias`].
    pub fn ensure_balance_bias(&mut self) {
        self.router.ensure_balance_bias();
    }

    /// See [`HierarchicalRouter::nudge_balance_bias`].
    pub fn nudge_balance_bias(&mut self, load_flat: &[f32], rate: f32) {
        self.router.nudge_balance_bias(load_flat, rate);
    }

    /// Run one named specialist with no routing.
    ///
    /// # Panics
    ///
    /// On a position this module does not have. Every caller reaches this
    /// through `LanguageModel::specialist_trainable` or
    /// `LanguageModel::forward_specialist`, which resolve the position from the
    /// config and check it against every layer's layout first (see
    /// `crate::vit::DbLayer::specialist_ids`); a position that reaches here
    /// unvalidated is a bug in the caller, not bad input.
    pub fn forward_specialist(
        &self,
        x: Tensor<B, 3>,
        box_idx: usize,
        expert_idx: usize,
    ) -> Tensor<B, 3> {
        let [b, n, h] = x.dims();
        // Bound the expert index by *this* box's width: boxes are ragged, so
        // the first box's width would let an index past a narrower box through
        // to a bare out-of-bounds panic.
        let (boxes, experts) = (
            self.boxes.len(),
            self.boxes.get(box_idx).map_or(0, Vec::len),
        );
        assert!(
            box_idx < boxes && expert_idx < experts,
            "specialist ({box_idx}, {expert_idx}) is outside this MoSME module: {boxes} boxes, \
             box {box_idx} holds {experts} experts"
        );
        let flat = x.reshape([b * n, h]);
        // The assert above bounds both indices against the layout this module
        // was built with, so indexing here cannot go out of range; the assert is
        // what makes that true, and its message names the layout it checked.
        let expert = &self.boxes[box_idx][expert_idx];
        expert.forward(flat).reshape([b, n, h])
    }

    /// The always-on micro experts, for inspection and tests.
    pub fn shared_experts(&self) -> &[SharedMicroExpert<B>] {
        self.shared.as_deref().unwrap_or(&[])
    }

    /// The always-on micro experts, mutably, for a gate that must be set.
    pub fn shared_experts_mut(&mut self) -> &mut [SharedMicroExpert<B>] {
        match &mut self.shared {
            Some(shared) => shared.as_mut_slice(),
            None => &mut [],
        }
    }

    /// Drop every always-on micro expert, leaving the routed path untouched.
    /// The reduction a "the shared expert is off" identity needs: same routed
    /// weights, no shared parameters, no re-draw.
    pub fn without_shared_experts(&mut self) {
        self.shared = None;
    }

    pub fn expert(&self, box_idx: usize, expert_idx: usize) -> Option<&ExpertMlp<B>> {
        self.boxes.get(box_idx)?.get(expert_idx)
    }

    pub(crate) fn validate_specialist_config(&self, config: &MosmeConfig) -> anyhow::Result<()> {
        config.spec.validate()?;
        let widths = config.spec.experts_per_box();
        anyhow::ensure!(
            self.boxes.iter().map(Vec::len).collect::<Vec<_>>() == widths
                && self.router.experts_per_box() == widths
                && self.router.masks.len() == widths.len(),
            "MoSME expert layout mismatch"
        );
        anyhow::ensure!(
            self.router
                .masks
                .iter()
                .zip(&widths)
                .all(|(mask, width)| mask.dims() == [1, *width]),
            "MoSME mask shape mismatch"
        );
        anyhow::ensure!(
            self.router.layout() == config.spec.layout(),
            "MoSME enabled layout mismatch"
        );
        anyhow::ensure!(
            self.router.box_enabled() == config.spec.box_enabled()
                && self
                    .router
                    .box_mask
                    .as_ref()
                    .is_none_or(|mask| mask.dims() == [1, widths.len()]),
            "MoSME box mask mismatch"
        );
        anyhow::ensure!(
            self.router.top_box == config.spec.top_box
                && self.router.top_expert == config.spec.top_expert
                && self.router.route_on_tokens == config.route_on_tokens
                && self.router.state_size == config.state_size
                && self.balance == config.balance(),
            "MoSME routing configuration mismatch"
        );
        for (router, width) in std::iter::once((&self.router.box_router, widths.len()))
            .chain(self.router.expert_routers.iter().zip(widths))
        {
            anyhow::ensure!(
                router.weight_dims()? == [config.router_input_size(), width]
                    && router.bias().is_some_and(|b| b.dims() == [width])
                    && router.has_balance_bias() == config.balance_bias
                    && router.balance_bias().is_none_or(|b| b.dims() == [1, width]),
                "MoSME router shape mismatch"
            );
        }
        let h = config.hidden_size;
        let i = config.intermediate_size;
        for expert in self.boxes.iter().flatten() {
            anyhow::ensure!(
                module_shapes(expert) == vec![vec![h, i], vec![i], vec![i, h], vec![h]],
                "MoSME expert shape mismatch"
            );
        }
        Ok(())
    }

    pub(crate) fn compact_specialist(
        &self,
        position: (usize, usize),
        singleton: &MosmeConfig,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            singleton.spec.experts_per_box() == [1],
            "expected a singleton spec"
        );
        let expert = self
            .expert(position.0, position.1)
            .ok_or_else(|| anyhow::anyhow!("specialist is absent from MoSME site"))?;
        crate::tensor_ext::force_initialization(expert);
        let device = expert.fc_in_weight().device();
        Ok(Self {
            router: HierarchicalRouter::new(singleton, &device),
            boxes: vec![vec![expert.clone()]],
            // A single-expert site is the flat-MoE reduction, and a shared
            // expert would break that reduction: this constructor builds the
            // reduction, so it carries none.
            shared: None,
            balance: self.balance,
        })
    }

    pub(crate) fn apply_specialist(
        &self,
        specialist: &Self,
        position: (usize, usize),
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            specialist.boxes.len() == 1 && specialist.boxes[0].len() == 1,
            "expected exactly one compact expert"
        );
        let target = self
            .expert(position.0, position.1)
            .ok_or_else(|| anyhow::anyhow!("specialist is absent from MoSME site"))?;
        let source = &specialist.boxes[0][0];
        anyhow::ensure!(
            module_shapes(target) == module_shapes(source),
            "specialist shape mismatch"
        );
        anyhow::ensure!(
            target.fc_in_weight().device() == source.fc_in_weight().device(),
            "specialist device mismatch"
        );
        // The counts are compared before the ids are consumed, so a layout that
        // somehow disagrees is reported with both numbers instead of aborting
        // halfway through the reassignment with a partially mapped module.
        crate::tensor_ext::force_initialization(self);
        crate::tensor_ext::force_initialization(source);
        let (specialist_params, replaced_params) = (
            crate::tensor_ext::param_count(source),
            crate::tensor_ext::param_count(target),
        );
        anyhow::ensure!(
            specialist_params == replaced_params,
            "the specialist has {specialist_params} parameters but the module it replaces has {replaced_params}"
        );
        let target_ids = burn::module::list_param_ids::<_, B>(target);
        let mut result = self.clone();
        result.boxes[position.0][position.1] =
            crate::tensor_ext::reassign_param_ids(source.clone(), target_ids);
        Ok(result)
    }

    pub fn num_boxes(&self) -> usize {
        self.boxes.len()
    }

    pub fn total_experts(&self) -> usize {
        self.boxes.iter().map(Vec::len).sum()
    }

    /// Mix every expert, weighted by its composed gate.
    ///
    /// The accumulation order deliberately matches [`MoELayer::forward`]'s so
    /// the single-box case reduces to it bit-for-bit.
    pub fn forward(&self, x: Tensor<B, 3>, cond: Tensor<B, 2>) -> MosmeOutput<B> {
        let state = Tensor::<B, 3>::empty([1, 1, 0], &x.device());
        self.forward_with_state(x, cond, &state)
    }

    /// [`Self::forward`] with the per-token routing state of roadmap 25.4.
    pub fn forward_with_state(
        &self,
        x: Tensor<B, 3>,
        cond: Tensor<B, 2>,
        state: &Tensor<B, 3>,
    ) -> MosmeOutput<B> {
        self.forward_with_state_options(x, cond, state, None, false)
    }

    /// True token-gather/scatter sparse forward on CPU (`NdArray`): skips
    /// disabled boxes/experts and evaluates each active expert MLP **only** on
    /// the subset of tokens routed to it (`gate > 0`), scattering results back
    /// by index.
    ///
    /// Reduces expert FFN FLOPs by `enabled_experts / (top_box * top_expert)`
    /// (up to `2x` on a single 2-expert box and `10x-24x` on multi-box trunks)
    /// while matching [`Self::forward`] in both outputs and autodiff gradients
    /// up to f32 GEMM blocking order.
    ///
    /// On non-CPU backends (e.g. CUDA, WGPU), host-sync token gathering is
    /// guarded off to avoid blocking D2H stalls on every box and layer; this
    /// falls back to skipping disabled boxes and disabled experts using the
    /// cached mask state (matching [`Self::forward_sparse`] and dense
    /// [`Self::forward`] with zero host syncs).
    pub fn forward_token_sparse(&self, x: Tensor<B, 3>, cond: Tensor<B, 2>) -> MosmeOutput<B> {
        let state = Tensor::<B, 3>::empty([1, 1, 0], &x.device());
        self.forward_with_state_options(x, cond, &state, None, true)
    }

    /// Run only enabled boxes and enabled experts using the cached mask state,
    /// with zero host sync on routing gates or `valid` masks.
    fn accumulate_mask_skipped(
        &self,
        x_flat: &Tensor<B, 2>,
        composed: &[Tensor<B, 2>],
        box_enabled: &[bool],
        expert_enabled: &[Vec<bool>],
        mut out: Tensor<B, 2>,
    ) -> Tensor<B, 2> {
        for (i, experts) in self.boxes.iter().enumerate() {
            if !box_enabled.get(i).copied().unwrap_or(false) {
                continue;
            }
            for (j, expert) in experts.iter().enumerate() {
                let used = expert_enabled
                    .get(i)
                    .and_then(|row| row.get(j))
                    .copied()
                    .unwrap_or(false);
                if !used {
                    continue;
                }
                let gate = composed[i].clone().narrow(1, j, 1); // [T, 1]
                out = out + expert.forward(x_flat.clone()) * gate;
            }
        }
        out
    }

    /// Unified hierarchical forward supporting an optional per-row valid token
    /// mask (`valid`: `[b, n]`, 1.0 on real tokens and 0.0 on padding, routed
    /// through [`HierarchicalGates::balance_loss_rows`]) and optional
    /// token-gather/scatter sparse expert dispatch (`token_sparse`, enabled on
    /// CPU `NdArray` and falling back to zero-sync cached-mask skipping on
    /// non-CPU backends).
    pub(crate) fn forward_with_state_options(
        &self,
        x: Tensor<B, 3>,
        cond: Tensor<B, 2>,
        state: &Tensor<B, 3>,
        valid: Option<&Tensor<B, 2>>,
        token_sparse: bool,
    ) -> MosmeOutput<B> {
        let device = x.device();
        let [b, n, h] = x.dims();
        let t = b * n;

        let input = self.router.router_input_with(&x, &cond, state);
        let gates = self.router.route(input);
        let composed = gates.composed();

        let x_flat = x.reshape([t, h]);
        let mut out = Tensor::zeros(x_flat.shape(), &device);
        if let Some(shared) = &self.shared {
            for expert in shared {
                out = out + expert.forward(x_flat.clone());
            }
        }

        if token_sparse {
            let (box_enabled, layout) = self.router.mask_state();
            let expert_enabled = layout.enabled();
            if !supports_host_token_gather::<B>(&device) {
                out = self.accumulate_mask_skipped(
                    &x_flat,
                    &composed,
                    &box_enabled,
                    expert_enabled,
                    out,
                );
            } else {
                let valid_vals: Option<Vec<f32>> = valid.map(|mask| {
                    mask.clone()
                        .into_data()
                        .convert::<f32>()
                        .iter::<f32>()
                        .collect()
                });
                let total_enabled: usize = self
                    .boxes
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| box_enabled.get(*i).copied().unwrap_or(false))
                    .map(|(i, experts)| {
                        (0..experts.len())
                            .filter(|&j| {
                                expert_enabled
                                    .get(i)
                                    .and_then(|row| row.get(j))
                                    .copied()
                                    .unwrap_or(false)
                            })
                            .count()
                    })
                    .sum();
                let active_per_token = self
                    .router
                    .top_box()
                    .saturating_mul(self.router.top_expert());
                let use_gather = total_enabled > active_per_token || valid_vals.is_some();

                if !use_gather {
                    out = self.accumulate_mask_skipped(
                        &x_flat,
                        &composed,
                        &box_enabled,
                        expert_enabled,
                        out,
                    );
                } else {
                    for (i, experts) in self.boxes.iter().enumerate() {
                        if !box_enabled.get(i).copied().unwrap_or(false) {
                            continue;
                        }
                        let width = experts.len();
                        let mut per_expert: Vec<Vec<i64>> =
                            (0..width).map(|_| Vec::new()).collect();
                        let box_vals: Vec<f32> = composed[i]
                            .clone()
                            .into_data()
                            .convert::<f32>()
                            .iter::<f32>()
                            .collect();
                        for (row_i64, (row_idx, row)) in
                            (0i64..).zip(box_vals.chunks_exact(width).enumerate())
                        {
                            let row_valid = valid_vals
                                .as_ref()
                                .and_then(|vals| vals.get(row_idx).copied())
                                .is_none_or(|v| v > 0.0);
                            if row_valid {
                                for (bucket, &weight) in per_expert.iter_mut().zip(row.iter()) {
                                    if weight > 0.0 {
                                        bucket.push(row_i64);
                                    }
                                }
                            }
                        }

                        for (j, (expert, active_rows)) in experts.iter().zip(per_expert).enumerate()
                        {
                            let used = expert_enabled
                                .get(i)
                                .and_then(|row| row.get(j))
                                .copied()
                                .unwrap_or(false);
                            if !used || active_rows.is_empty() {
                                continue;
                            }
                            let gate = composed[i].clone().narrow(1, j, 1); // [T, 1]
                            if active_rows.len() == t {
                                out = out + expert.forward(x_flat.clone()) * gate;
                            } else {
                                let idx =
                                    Tensor::<B, 1, Int>::from_ints(active_rows.as_slice(), &device);
                                let x_sel = x_flat.clone().select(0, idx.clone());
                                let g_sel = gate.select(0, idx.clone());
                                let delta = expert.forward(x_sel) * g_sel;
                                out = out.select_assign(0, idx, delta, IndexingUpdateOp::Add);
                            }
                        }
                    }
                }
            }
        } else {
            for (i, experts) in self.boxes.iter().enumerate() {
                for (j, expert) in experts.iter().enumerate() {
                    let gate = composed[i].clone().narrow(1, j, 1); // [T, 1]
                    out = out + expert.forward(x_flat.clone()) * gate;
                }
            }
        }

        let balance = match valid {
            Some(mask) => gates.balance_loss_rows(self.balance, mask),
            None => gates.balance_loss(self.balance),
        };
        MosmeOutput {
            output: out.reshape([b, n, h]),
            balance,
            gates,
        }
    }

    /// The sparse forward: every expert of every routed box is still
    /// evaluated (the gate is a device tensor, so which rows selected which
    /// expert is not a host fact), **except** the switched-off ones, which are
    /// skipped rather than computed and multiplied by an exactly-zero gate.
    ///
    /// A masked expert's gate is `exp(-inf - max) == 0` exactly, so its
    /// contribution is `0 * expert(x)`, which is exactly zero for a finite
    /// output — and would be `NaN` for an infinite one, so skipping is not
    /// merely cheaper, it is the safer arithmetic. This is the sparse
    /// execution the composed-module path actually gets: a composition that
    /// leaves a box out switches its experts off, and this path does not pay
    /// for them.
    pub fn forward_sparse(&self, x: Tensor<B, 3>, cond: Tensor<B, 2>) -> MosmeOutput<B> {
        let state = Tensor::<B, 3>::empty([1, 1, 0], &x.device());
        let device = x.device();
        let [b, n, h] = x.dims();
        let t = b * n;

        let input = self.router.router_input_with(&x, &cond, &state);
        let gates = self.router.route(input);
        let composed = gates.composed();
        let (box_enabled, layout) = self.router.mask_state();
        let enabled = layout.enabled();

        let x_flat = x.reshape([t, h]);
        let mut out = Tensor::zeros(x_flat.shape(), &device);
        if let Some(shared) = &self.shared {
            for expert in shared {
                out = out + expert.forward(x_flat.clone());
            }
        }
        out = self.accumulate_mask_skipped(&x_flat, &composed, &box_enabled, enabled, out);

        let balance = gates.balance_loss(self.balance);
        MosmeOutput {
            output: out.reshape([b, n, h]),
            balance,
            gates,
        }
    }

    /// The exact flat equivalent, when there is exactly one box.
    ///
    /// This is the constructive core of the reduction certificate: it hands
    /// back a real [`MoELayer`] sharing this layer's weights, so the two can be
    /// compared directly rather than by re-deriving what the flat path would
    /// have done.
    pub fn as_flat(&self) -> Option<MoELayer<B>> {
        if self.boxes.len() != 1 {
            return None;
        }
        // Burn parameters are lazily initialized, and cloning one that has not
        // been forced yet gives the clone its own deferred initializer -- it
        // would draw *different* random weights while keeping the same
        // `ParamId`. Materialize before cloning or this "equivalent" layer is a
        // different model.
        crate::tensor_ext::force_initialization(self);
        Some(MoELayer::from_parts(
            self.router.expert_routers[0].clone(),
            self.boxes[0].clone(),
            self.router.top_expert,
            self.router.route_on_tokens,
            self.balance.z_level,
        ))
    }

    /// Widen to a superset spec. Existing weights are preserved bit-exactly and
    /// new experts arrive masked off, so the layer's output is unchanged until
    /// one is deliberately enabled.
    pub fn grown(
        mut self,
        spec: &MosmeSpec,
        config: &MosmeConfig,
        device: &B::Device,
    ) -> anyhow::Result<Self> {
        let layout = spec.layout();
        anyhow::ensure!(
            layout.num_boxes() >= self.boxes.len(),
            "cannot shrink the box count"
        );

        for i in 0..layout.num_boxes() {
            let want = layout.experts_in(i);
            if i < self.boxes.len() {
                anyhow::ensure!(want >= self.boxes[i].len(), "cannot shrink box {i}");
                for _ in self.boxes[i].len()..want {
                    self.boxes[i].push(ExpertMlp::new(
                        config.hidden_size,
                        config.intermediate_size,
                        device,
                    ));
                }
            } else {
                self.boxes.push(
                    (0..want)
                        .map(|_| {
                            ExpertMlp::new(config.hidden_size, config.intermediate_size, device)
                        })
                        .collect(),
                );
            }
        }
        self.router = self.router.grown(&layout, device)?;
        // Box-level flags come from the spec: a box the spec disables lands
        // with a `-inf` box logit, so growing by a disabled box is an exact
        // identity until it is switched on. A spec with every box enabled
        // leaves a router without a box mask exactly as it was.
        let flags = spec.box_enabled();
        if self.router.has_box_mask() || flags.iter().any(|enabled| !enabled) {
            self.router.set_box_enabled(&flags, device)?;
        }
        Ok(self)
    }
}

impl<B: Backend> MosmeFeedForward<B> {
    /// Emit the manifest describing this layer's experts.
    ///
    /// The spec supplies the names and tags — they cannot be recovered from
    /// the weights, and Burn would not persist them inside the module anyway.
    /// Everything else (shapes, parameter counts, per-expert content hashes,
    /// the enabled mask) is measured from the live module, so the index makes
    /// only claims it can substantiate.
    pub fn index(
        &self,
        spec: &MosmeSpec,
        model_id: &str,
        param_path: &str,
        cond_size: usize,
    ) -> anyhow::Result<ExpertIndex> {
        anyhow::ensure!(
            spec.experts_per_box() == self.boxes.iter().map(Vec::len).collect::<Vec<_>>(),
            "spec and module disagree on expert counts: {:?} vs {:?}",
            spec.experts_per_box(),
            self.boxes.iter().map(Vec::len).collect::<Vec<_>>()
        );

        let layout = self.router.layout();
        let hidden_size = self.hidden_size();
        let intermediate_size = self.intermediate_size();
        let mut global = 0usize;
        let mut boxes = Vec::with_capacity(spec.boxes.len());

        for (bi, box_spec) in spec.boxes.iter().enumerate() {
            let mut experts = Vec::with_capacity(box_spec.experts.len());
            for (ei, expert_spec) in box_spec.experts.iter().enumerate() {
                let module = &self.boxes[bi][ei];
                experts.push(ExpertEntry {
                    id: expert_spec.id.clone(),
                    label: expert_spec.label.clone(),
                    index: ei,
                    global_index: global,
                    kind: ExpertKind::Mlp {
                        hidden_size,
                        intermediate_size,
                    },
                    // Read from the mask, not the spec: the module is the
                    // authority on what is actually switched on.
                    enabled: layout.is_enabled(bi, ei),
                    num_parameters: 2 * hidden_size * intermediate_size
                        + hidden_size
                        + intermediate_size,
                    weights: WeightLocator {
                        checkpoint: None,
                        param_path: format!("{param_path}.boxes.{bi}.{ei}"),
                        sha256: crate::checkpoint::canonical_hash_hex::<B, _>(module),
                    },
                    tags: expert_spec.tags.clone(),
                    category: None,
                    subfield: None,
                });
                global += 1;
            }
            boxes.push(BoxEntry {
                id: box_spec.id.clone(),
                label: box_spec.label.clone(),
                index: bi,
                experts,
                category: None,
            });
        }

        let index = ExpertIndex {
            schema_version: crate::expert_index::INDEX_SCHEMA_VERSION,
            model_id: model_id.to_string(),
            site: SiteKind::Mlp,
            routing: RoutingSpec {
                cond_size,
                hidden_size,
                route_on_tokens: self.router.route_on_tokens,
                top_box: self.router.top_box,
                top_expert: self.router.top_expert,
                balance: self.balance,
            },
            boxes,
        };
        index.validate()?;
        Ok(index)
    }

    fn hidden_size(&self) -> usize {
        self.boxes
            .first()
            .and_then(|b| b.first())
            .map_or(0, ExpertMlp::hidden_size)
    }

    fn intermediate_size(&self) -> usize {
        self.boxes
            .first()
            .and_then(|b| b.first())
            .map_or(0, ExpertMlp::intermediate_size)
    }
}

// ------------------------------------------- site (a): adapter bank --

/// Output of [`MosmeAdapterBank::forward`].
#[derive(Debug, Clone)]
pub struct BankOutput<B: Backend> {
    pub output: Tensor<B, 2>,
    pub balance: BalanceBreakdown<B>,
    pub gates: HierarchicalGates<B>,
}

/// Boxes of specialists as **low-rank deltas over one shared frozen `Linear`**.
///
/// This is the granularity that makes "hundreds of specialists" affordable: the
/// base weight is paid for once, and each expert costs `rank * (in + out)`
/// parameters. Because every branch is linear in `x`,
///
/// ```text
/// sum_e g_e * (x A_e B_e s_e) == x * (sum_e g_e * dW_e)
/// ```
///
/// so a routing decision can be *merged* into a single dense weight for
/// deployment. [`Self::merged_for`] does that, and the equality is asserted
/// rather than assumed.
///
/// Every adapter's `B` factor is zero-initialized, so a freshly built bank is
/// **exactly** its base layer for any input and any routing condition — a
/// strictly stronger statement than the flat LoRA identity, which only covers
/// a single adapter.
#[derive(Module, Debug)]
pub struct MosmeAdapterBank<B: Backend> {
    router: HierarchicalRouter<B>,
    /// Shared and frozen. NF4-quantized when built through [`Self::quantized`].
    base: Linear<B>,
    adapters: Vec<Vec<LoraAdapter<B>>>,
    balance: BalanceWeights,
    scaling: f64,
}

impl<B: Backend> MosmeAdapterBank<B> {
    /// Attach a bank of adapters to an existing layer.
    ///
    /// The router is conditioned on `cond` concatenated with the layer's own
    /// input when `spec.route_on_tokens` is set, so the routing input width is
    /// `cond_size + in_features`.
    pub fn from_linear(
        base: Linear<B>,
        spec: &MosmeSpec,
        cond_size: usize,
        rank: usize,
        alpha: f64,
        device: &B::Device,
    ) -> Self {
        let dims = base.weight.dims();
        let (in_features, out_features) = (dims[0], dims[1]);
        let layout = spec.layout();

        let lora = LoraConfig::new(in_features, out_features, rank).with_alpha(alpha);
        let adapters = (0..layout.num_boxes())
            .map(|i| {
                (0..layout.experts_in(i))
                    .map(|_| LoraAdapter::new(&lora, device))
                    .collect()
            })
            .collect();

        let router_cfg = MosmeConfig::new(in_features, cond_size, spec.clone());
        Self {
            router: HierarchicalRouter::new(&router_cfg, device),
            // Frozen: the whole point is that specialists are cheap deltas on
            // a base nobody retrains.
            base: base.no_grad(),
            adapters,
            balance: spec.balance,
            scaling: lora.scaling(),
        }
    }

    pub fn router(&self) -> &HierarchicalRouter<B> {
        &self.router
    }

    pub fn router_mut(&mut self) -> &mut HierarchicalRouter<B> {
        &mut self.router
    }

    pub fn base(&self) -> &Linear<B> {
        &self.base
    }

    pub fn adapter(&self, box_idx: usize, expert_idx: usize) -> Option<&LoraAdapter<B>> {
        self.adapters.get(box_idx)?.get(expert_idx)
    }

    pub fn total_experts(&self) -> usize {
        self.adapters.iter().map(Vec::len).sum()
    }

    pub fn in_features(&self) -> usize {
        self.base.weight.dims()[0]
    }

    pub fn out_features(&self) -> usize {
        self.base.weight.dims()[1]
    }

    /// `base(x) + sum_{i,j} g(i,j) * adapter_ij(x)`.
    pub fn forward(&self, x: Tensor<B, 2>, cond: Tensor<B, 2>) -> BankOutput<B> {
        let input = self.router.router_input_2d(&x, &cond);
        let gates = self.router.route(input);
        let composed = gates.composed();

        let mut out = self.base.forward(x.clone());
        for (i, experts) in self.adapters.iter().enumerate() {
            for (j, adapter) in experts.iter().enumerate() {
                let gate = composed[i].clone().narrow(1, j, 1); // [T, 1]
                out = out + adapter.forward(x.clone()) * gate;
            }
        }

        let balance = gates.balance_loss(self.balance);
        BankOutput {
            output: out,
            balance,
            gates,
        }
    }

    /// The dense weight a fixed routing decision is equivalent to:
    /// `W_base + sum_{i,j} g_ij * dW_ij`.
    ///
    /// `gates` is indexed in the flattened `(box, expert)` order. Only
    /// meaningful when every row of the batch routes identically — otherwise
    /// there is no single weight the layer is equivalent to.
    pub fn merged_for(&self, gates: &[f32]) -> anyhow::Result<Linear<B>> {
        anyhow::ensure!(
            gates.len() == self.total_experts(),
            "expected {} gates, got {}",
            self.total_experts(),
            gates.len()
        );

        let mut weight = self.base.weight.val();
        let mut flat = 0usize;
        for experts in &self.adapters {
            for adapter in experts {
                if gates[flat] != 0.0 {
                    weight = weight + adapter.delta_weight().mul_scalar(gates[flat]);
                }
                flat += 1;
            }
        }

        let mut merged = self.base.clone();
        merged.weight = burn::module::Param::from_tensor(weight.detach());
        Ok(merged)
    }

    /// Emit the manifest for this bank.
    pub fn index(
        &self,
        spec: &MosmeSpec,
        model_id: &str,
        param_path: &str,
        cond_size: usize,
    ) -> anyhow::Result<ExpertIndex> {
        anyhow::ensure!(
            spec.experts_per_box() == self.adapters.iter().map(Vec::len).collect::<Vec<_>>(),
            "spec and module disagree on expert counts"
        );

        let layout = self.router.layout();
        let (in_features, out_features) = (self.in_features(), self.out_features());
        let mut global = 0usize;
        let mut boxes = Vec::with_capacity(spec.boxes.len());

        for (bi, box_spec) in spec.boxes.iter().enumerate() {
            let mut experts = Vec::with_capacity(box_spec.experts.len());
            for (ei, expert_spec) in box_spec.experts.iter().enumerate() {
                let adapter = &self.adapters[bi][ei];
                let rank = adapter.rank();
                experts.push(ExpertEntry {
                    id: expert_spec.id.clone(),
                    label: expert_spec.label.clone(),
                    index: ei,
                    global_index: global,
                    kind: ExpertKind::Adapter {
                        rank,
                        alpha: self.scaling * rank as f64,
                        in_features,
                        out_features,
                    },
                    enabled: layout.is_enabled(bi, ei),
                    num_parameters: rank * (in_features + out_features),
                    weights: WeightLocator {
                        checkpoint: None,
                        param_path: format!("{param_path}.adapters.{bi}.{ei}"),
                        sha256: crate::checkpoint::canonical_hash_hex::<B, _>(adapter),
                    },
                    tags: expert_spec.tags.clone(),
                    category: None,
                    subfield: None,
                });
                global += 1;
            }
            boxes.push(BoxEntry {
                id: box_spec.id.clone(),
                label: box_spec.label.clone(),
                index: bi,
                experts,
                category: None,
            });
        }

        let index = ExpertIndex {
            schema_version: crate::expert_index::INDEX_SCHEMA_VERSION,
            model_id: model_id.to_string(),
            site: SiteKind::Adapter,
            routing: RoutingSpec {
                cond_size,
                hidden_size: in_features,
                route_on_tokens: self.router.route_on_tokens,
                top_box: self.router.top_box,
                top_expert: self.router.top_expert,
                balance: self.balance,
            },
            boxes,
        };
        index.validate()?;
        Ok(index)
    }

    /// Parameters `mode` permits an optimizer to move.
    pub fn trainable(&self, mode: &TrainingMode, spec: &MosmeSpec) -> anyhow::Result<TrainableSet> {
        use burn::module::list_param_ids;

        Ok(match mode {
            TrainingMode::Joint => TrainableSet::all(),
            TrainingMode::Router => self.router.trainable_projections(),
            TrainingMode::Experts => TrainableSet::from_ids(
                self.adapters
                    .iter()
                    .flatten()
                    .flat_map(|a| list_param_ids::<_, B>(a))
                    .collect(),
            ),
            TrainingMode::Specialist { expert_id } => {
                let (bi, ei) = spec
                    .position(expert_id)
                    .ok_or_else(|| anyhow::anyhow!("no expert '{expert_id}' in this spec"))?;
                let adapter = self
                    .adapter(bi, ei)
                    .ok_or_else(|| anyhow::anyhow!("expert '{expert_id}' is not in this module"))?;
                TrainableSet::from_ids(list_param_ids::<_, B>(adapter))
            }
        })
    }
}

impl<B: Backend<FloatElem = f32>> MosmeAdapterBank<B> {
    /// [`Self::from_linear`] with the base weight NF4-quantized first — the
    /// QLoRA composition, where the frozen base costs ~4.5 bits per weight and
    /// only the tiny adapters are trained.
    pub fn quantized(
        base: Linear<B>,
        spec: &MosmeSpec,
        cond_size: usize,
        rank: usize,
        alpha: f64,
        double_quantization: bool,
        device: &B::Device,
    ) -> Self {
        let mut base = base;
        let quantized =
            crate::quantize::quantize_dequantize_tensor(base.weight.val(), double_quantization);
        base.weight = burn::module::Param::from_tensor(quantized.detach());
        Self::from_linear(base, spec, cond_size, rank, alpha, device)
    }
}

// -------------------------------------------- site (b): micro-models --

/// Output of [`MosmeEnsemble`]'s forward passes.
#[derive(Debug, Clone)]
pub struct EnsembleOutput<B: Backend> {
    /// Mixture probabilities `[b, num_labels]`; sums to 1 per row.
    pub probs: Tensor<B, 2>,
    pub balance: BalanceBreakdown<B>,
    pub gates: HierarchicalGates<B>,
    /// The `(box, expert)` pairs actually evaluated. Every pair for the dense
    /// path; only the selected ones for the sparse path.
    pub evaluated: Vec<(usize, usize)>,
}

impl<B: Backend> EnsembleOutput<B> {
    /// Log-probabilities, so existing cross-entropy code paths work unchanged.
    pub fn log_probs(&self) -> Tensor<B, 2> {
        self.probs.clone().clamp_min(1e-30).log()
    }
}

/// Boxes of **whole micro-models**, mixed in probability space.
///
/// This is the granularity that matches "a box filled with small models": each
/// expert is a complete [`DblockClassifier`] with its own weights, and a
/// `coding/rust` specialist is a model in its own right rather than a sub-layer.
///
/// # Why probability space
///
/// The mixture is `sum_{i,j} g(i,j) * softmax(logits_ij)`, not a mixture of
/// logits. A convex combination of distributions is a distribution, so the
/// result still sums to one and `x0 = probs @ W` still lies in the convex hull
/// of the label embeddings — the two `model` certificates survive verbatim.
/// Mixing logits would break both readings for no benefit.
///
/// # Why sparsity is real here
///
/// The intra-layer sites evaluate every expert densely, because the gate is a
/// tensor and skipping would fragment the graph for no gain at that scale. Here
/// each unevaluated expert is an entire forward pass, so
/// [`Self::forward_sparse`] genuinely skips them. The two paths agree
/// **bit-for-bit**: a skipped term contributes `0.0 * y`, and `x + 0.0` is
/// exact.
#[derive(Debug)]
pub struct MosmeEnsemble<B: Backend<FloatElem = f32>> {
    router: HierarchicalRouter<B>,
    specialists: Vec<Vec<DblockClassifier<B>>>,
    balance: BalanceWeights,
}

impl<B: Backend<FloatElem = f32>> MosmeEnsemble<B> {
    /// Build an ensemble from already-constructed specialists.
    pub fn new(
        router: HierarchicalRouter<B>,
        specialists: Vec<Vec<DblockClassifier<B>>>,
        balance: BalanceWeights,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            router.experts_per_box() == specialists.iter().map(Vec::len).collect::<Vec<_>>(),
            "router and specialist counts disagree: {:?} vs {:?}",
            router.experts_per_box(),
            specialists.iter().map(Vec::len).collect::<Vec<_>>()
        );
        Ok(Self {
            router,
            specialists,
            balance,
        })
    }

    /// Build a fresh ensemble: one identically shaped model per expert.
    pub fn fresh(
        spec: &MosmeSpec,
        vit: &crate::vit::ViTDiTConfig,
        dblock: &crate::dblock::DblockConfig,
        cond_size: usize,
        device: &B::Device,
    ) -> anyhow::Result<Self> {
        let layout = spec.layout();
        let specialists = (0..layout.num_boxes())
            .map(|i| {
                (0..layout.experts_in(i))
                    .map(|_| DblockClassifier::<B>::new(vit, dblock, device))
                    .collect::<anyhow::Result<Vec<_>>>()
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        // The router sees only the condition here: there is no single "token
        // feature" at model scope, and the caller supplies the domain signal.
        let mut routing = spec.clone();
        routing.route_on_tokens = false;
        let router_cfg = MosmeConfig::new(vit.hidden_size, cond_size, routing);
        Ok(Self {
            router: HierarchicalRouter::new(&router_cfg, device),
            specialists,
            balance: spec.balance,
        })
    }

    pub fn router(&self) -> &HierarchicalRouter<B> {
        &self.router
    }

    pub fn router_mut(&mut self) -> &mut HierarchicalRouter<B> {
        &mut self.router
    }

    pub fn specialist(&self, box_idx: usize, expert_idx: usize) -> Option<&DblockClassifier<B>> {
        self.specialists.get(box_idx)?.get(expert_idx)
    }

    pub fn total_experts(&self) -> usize {
        self.specialists.iter().map(Vec::len).sum()
    }

    /// Every specialist evaluated and gated. Differentiable through all of
    /// them, which is what training needs.
    pub fn forward_dense(
        &self,
        pixel_values: &Tensor<B, 4>,
        zt: &Tensor<B, 2>,
        sigmas: &[f64],
        cond: Tensor<B, 2>,
    ) -> EnsembleOutput<B> {
        self.run(pixel_values, zt, sigmas, cond, false)
    }

    /// Only the selected specialists evaluated.
    ///
    /// Routing here is per-*example*, so the top-k indices are already on the
    /// host and the skip decision costs nothing. This is the path an
    /// index-reading inference engine wants: it loads and runs only what the
    /// router asked for.
    pub fn forward_sparse(
        &self,
        pixel_values: &Tensor<B, 4>,
        zt: &Tensor<B, 2>,
        sigmas: &[f64],
        cond: Tensor<B, 2>,
    ) -> EnsembleOutput<B> {
        self.run(pixel_values, zt, sigmas, cond, true)
    }

    fn run(
        &self,
        pixel_values: &Tensor<B, 4>,
        zt: &Tensor<B, 2>,
        sigmas: &[f64],
        cond: Tensor<B, 2>,
        sparse: bool,
    ) -> EnsembleOutput<B> {
        let device = pixel_values.device();
        let batch = pixel_values.dims()[0];

        // Model-scope routing is per example, so the router input is the
        // condition alone.
        let gates = self.router.route(cond.clone());
        let composed = gates.composed();

        // Which pairs carry any weight at all, decided on the host.
        let mut live = vec![vec![true; 0]; self.specialists.len()];
        for (i, experts) in self.specialists.iter().enumerate() {
            let column: Vec<f32> = composed[i]
                .clone()
                .max_dim(0)
                .into_data()
                .convert::<f32>()
                .iter::<f32>()
                .collect();
            live[i] = (0..experts.len())
                .map(|j| !sparse || column[j] > 0.0)
                .collect();
        }

        let num_labels = self.specialists[0][0]
            .model()
            .label_embedding_weight()
            .dims()[0];
        let mut probs: Option<Tensor<B, 2>> = None;
        let mut evaluated = Vec::new();

        for (i, experts) in self.specialists.iter().enumerate() {
            for (j, model) in experts.iter().enumerate() {
                if !live[i][j] {
                    continue;
                }
                let logits = model.denoise(pixel_values.clone(), zt.clone(), sigmas, None);
                let gate = composed[i].clone().narrow(1, j, 1); // [b, 1]
                let term = softmax(logits, 1) * gate;
                probs = Some(match probs {
                    None => term,
                    Some(acc) => acc + term,
                });
                evaluated.push((i, j));
            }
        }

        let probs = probs.unwrap_or_else(|| Tensor::zeros([batch, num_labels], &device));
        let balance = gates.balance_loss(self.balance);
        EnsembleOutput {
            probs,
            balance,
            gates,
            evaluated,
        }
    }

    /// Emit the manifest. Each specialist is a whole model, so the recorded
    /// shape is the model's rather than a layer's.
    pub fn index(
        &self,
        spec: &MosmeSpec,
        vit: &crate::vit::ViTDiTConfig,
        model_id: &str,
        cond_size: usize,
    ) -> anyhow::Result<ExpertIndex> {
        anyhow::ensure!(
            spec.experts_per_box() == self.specialists.iter().map(Vec::len).collect::<Vec<_>>(),
            "spec and module disagree on expert counts"
        );

        let layout = self.router.layout();
        let mut global = 0usize;
        let mut boxes = Vec::with_capacity(spec.boxes.len());

        for (bi, box_spec) in spec.boxes.iter().enumerate() {
            let mut experts = Vec::with_capacity(box_spec.experts.len());
            for (ei, expert_spec) in box_spec.experts.iter().enumerate() {
                let model = &self.specialists[bi][ei];
                experts.push(ExpertEntry {
                    id: expert_spec.id.clone(),
                    label: expert_spec.label.clone(),
                    index: ei,
                    global_index: global,
                    kind: ExpertKind::Model {
                        num_blocks: model.num_blocks(),
                        num_hidden_layers: vit.num_hidden_layers,
                        hidden_size: vit.hidden_size,
                        num_labels: vit.num_labels,
                    },
                    enabled: layout.is_enabled(bi, ei),
                    num_parameters: 0,
                    weights: WeightLocator {
                        // A whole model belongs in its own checkpoint: that is
                        // what lets an engine fetch one specialist without
                        // pulling the rest.
                        checkpoint: Some(
                            format!("{}.mpk", expert_spec.id.replace('/', "-")).into(),
                        ),
                        param_path: String::new(),
                        sha256: crate::checkpoint::canonical_hash_hex::<B, _>(model),
                    },
                    tags: expert_spec.tags.clone(),
                    category: None,
                    subfield: None,
                });
                global += 1;
            }
            boxes.push(BoxEntry {
                id: box_spec.id.clone(),
                label: box_spec.label.clone(),
                index: bi,
                experts,
                category: None,
            });
        }

        let index = ExpertIndex {
            schema_version: crate::expert_index::INDEX_SCHEMA_VERSION,
            model_id: model_id.to_string(),
            site: SiteKind::Model,
            routing: RoutingSpec {
                cond_size,
                hidden_size: vit.hidden_size,
                route_on_tokens: false,
                top_box: self.router.top_box,
                top_expert: self.router.top_expert,
                balance: self.balance,
            },
            boxes,
        };
        index.validate()?;
        Ok(index)
    }
}

// ------------------------------------------------------ training modes --

/// Which parameters a training run is allowed to move.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TrainingMode {
    /// Everything trains.
    Joint,
    /// Both routers train; every expert is frozen. Use after adding experts,
    /// to teach the router where the new capacity is.
    Router,
    /// One expert trains; routers and every other expert are frozen. This is
    /// what "add a Rust specialist without retraining the others" means
    /// operationally.
    Specialist { expert_id: String },
    /// Every expert trains; routers frozen.
    Experts,
}

impl TrainingMode {
    pub fn parse(name: &str, expert: Option<&str>) -> anyhow::Result<Self> {
        match name {
            "joint" => Ok(Self::Joint),
            "router" => Ok(Self::Router),
            "experts" => Ok(Self::Experts),
            "specialist" => Ok(Self::Specialist {
                expert_id: expert
                    .ok_or_else(|| anyhow::anyhow!("--mosme-mode specialist needs --mosme-expert"))?
                    .to_string(),
            }),
            other => anyhow::bail!(
                "unknown mosme mode '{other}' (expected joint|router|specialist|experts)"
            ),
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::Joint => "joint",
            Self::Router => "router",
            Self::Specialist { .. } => "specialist",
            Self::Experts => "experts",
        }
    }
}

/// An allowlist of parameters an optimizer may update.
///
/// # This must be rebuilt after any checkpoint load
///
/// Burn's `load_record` adopts the *record's* `ParamId` for every parameter, so
/// a set captured before a `--resume` refers to ids that no longer exist. The
/// failure is at least loud rather than silent — the filtered `GradientsParams`
/// comes back empty, the global gradient norm is `0.0`, and the existing
/// gradient gate rejects every step — but it is still a trap. Build the set
/// from the live model, after all loading, immediately before the first step.
/// It *does* survive `optim.step`, which preserves ids.
#[derive(Debug, Clone, Default)]
pub struct TrainableSet {
    ids: Option<Vec<burn::module::ParamId>>,
}

impl TrainableSet {
    /// Everything trainable.
    pub fn all() -> Self {
        Self { ids: None }
    }

    pub fn from_ids(ids: Vec<burn::module::ParamId>) -> Self {
        let mut seen = std::collections::HashSet::new();
        Self {
            ids: Some(ids.into_iter().filter(|id| seen.insert(*id)).collect()),
        }
    }

    /// Number of allowed parameters, or `None` when unrestricted.
    pub fn len(&self) -> Option<usize> {
        self.ids.as_ref().map(Vec::len)
    }

    pub fn is_empty(&self) -> bool {
        self.ids.as_ref().is_some_and(Vec::is_empty)
    }

    pub fn ids(&self) -> Option<&[burn::module::ParamId]> {
        self.ids.as_deref()
    }

    pub fn freeze<B: Backend, M: Module<B>>(&self, model: M) -> M {
        struct Freezer<'a>(&'a [burn::module::ParamId]);
        impl<B: Backend> burn::module::ModuleMapper<B> for Freezer<'_> {
            fn map_float<const D: usize>(
                &mut self,
                param: Param<Tensor<B, D>>,
            ) -> Param<Tensor<B, D>> {
                let enabled = self.0.contains(&param.id);
                param.set_require_grad(enabled)
            }
        }
        match &self.ids {
            None => model,
            Some(ids) => model.map(&mut Freezer(ids)),
        }
    }

    /// Collect only the permitted gradients.
    pub fn gradients<BB, M>(
        &self,
        grads: &mut BB::Gradients,
        model: &M,
    ) -> burn_optim::GradientsParams
    where
        BB: burn::tensor::backend::AutodiffBackend,
        M: burn::module::AutodiffModule<BB>,
    {
        match &self.ids {
            // Unfiltered, so the common case pays no lookup cost.
            None => burn_optim::GradientsParams::from_module(grads, model),
            Some(ids) => burn_optim::GradientsParams::from_params(grads, model, ids),
        }
    }
}

impl<B: Backend> MosmeFeedForward<B> {
    /// The parameters `mode` permits an optimizer to move.
    ///
    /// Frozen parameters simply produce no gradient entry, so the optimizer
    /// leaves them untouched — there is no need to also flip `require_grad`,
    /// and doing so would change what the backward pass computes.
    pub fn trainable(&self, mode: &TrainingMode, spec: &MosmeSpec) -> anyhow::Result<TrainableSet> {
        use burn::module::list_param_ids;

        Ok(match mode {
            TrainingMode::Joint => TrainableSet::all(),
            TrainingMode::Router => self.router.trainable_projections(),
            TrainingMode::Experts => TrainableSet::from_ids(
                self.boxes
                    .iter()
                    .flatten()
                    .flat_map(|e| list_param_ids::<_, B>(e))
                    .collect(),
            ),
            TrainingMode::Specialist { expert_id } => {
                let (bi, ei) = spec
                    .position(expert_id)
                    .ok_or_else(|| anyhow::anyhow!("no expert '{expert_id}' in this spec"))?;
                let expert = self
                    .expert(bi, ei)
                    .ok_or_else(|| anyhow::anyhow!("expert '{expert_id}' is not in this module"))?;
                TrainableSet::from_ids(list_param_ids::<_, B>(expert))
            }
        })
    }
}

/// Wave 1 certificates for `mosme` (ready to be wired into
/// `src/verify.rs::run_all`).
pub fn wave1_certificate_checks() -> anyhow::Result<Vec<crate::verify::Certificate>> {
    use crate::expert_index::{BoxSpec, ExpertSpec};
    use crate::verify::Certificate;
    use burn::module::ModuleMapper;
    use burn::tensor::Distribution;
    use burn_ndarray::NdArray;
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);
    type CertB = NdArray<f32>;

    let device: <CertB as burn::tensor::backend::BackendTypes>::Device = Default::default();
    <CertB as Backend>::seed(&device, 101);

    let worst = |a: f64, b: f64| -> f64 {
        if a.is_nan() || b.is_nan() {
            f64::NAN
        } else {
            a.max(b)
        }
    };
    let bools_gap = |a: &[bool], b: &[bool]| -> f64 {
        if a == b {
            0.0
        } else {
            1.0
        }
    };
    let layout_gap = |a: &BoxLayout, b: &BoxLayout| -> f64 {
        if a == b {
            0.0
        } else {
            1.0
        }
    };
    let tensor_gap = |a: &[f32], b: &[f32]| -> f64 {
        if a.len() != b.len() {
            return f64::INFINITY;
        }
        a.iter()
            .zip(b)
            .map(|(&x, &y)| {
                let d = (f64::from(x) - f64::from(y)).abs();
                if x.is_nan() || y.is_nan() {
                    f64::NAN
                } else {
                    d
                }
            })
            .fold(0.0, worst)
    };
    let vals2 = |t: Tensor<CertB, 2>| -> Vec<f32> {
        t.into_data().convert::<f32>().iter::<f32>().collect()
    };
    let vals3 = |t: Tensor<CertB, 3>| -> Vec<f32> {
        t.into_data().convert::<f32>().iter::<f32>().collect()
    };
    let vals1 = |t: Tensor<CertB, 1>| -> Vec<f32> {
        t.into_data().convert::<f32>().iter::<f32>().collect()
    };
    let check_cache = |r: &HierarchicalRouter<CertB>| -> f64 {
        worst(
            bools_gap(&r.box_enabled(), &r.read_box_enabled_uncached()),
            layout_gap(&r.layout(), &r.read_layout_uncached()),
        )
    };

    let mut spec = MosmeSpec {
        boxes: vec![
            BoxSpec::new(
                "coding",
                "Code",
                vec![
                    ExpertSpec::new("coding/rust", "Rust"),
                    ExpertSpec::new("coding/python", "Python"),
                    ExpertSpec::new("coding/secure", "Secure"),
                ],
            ),
            BoxSpec::new(
                "cyber",
                "Cyber",
                vec![
                    ExpertSpec::new("cyber/net", "Net"),
                    ExpertSpec::new("cyber/rev", "Rev"),
                ],
            ),
        ],
        top_box: 1,
        top_expert: 2,
        route_on_tokens: true,
        balance: BalanceWeights::default(),
    };
    let cfg = MosmeConfig::new(8, 4, spec.clone()).with_intermediate_size(12);
    let mut residual = 0.0f64;

    // 1. Fresh router, set_enabled, and set_box_enabled transitions match uncached.
    let mut router = HierarchicalRouter::<CertB>::new(&cfg, &device);
    crate::tensor_ext::force_initialization(&router);
    residual = worst(residual, check_cache(&router));

    router.set_enabled(0, 1, false)?;
    residual = worst(residual, check_cache(&router));
    router.set_box_enabled(&[true, false], &device)?;
    residual = worst(residual, check_cache(&router));
    router.set_box_enabled(&[false, true], &device)?;
    residual = worst(residual, check_cache(&router));
    router.set_enabled(1, 0, false)?;
    residual = worst(residual, check_cache(&router));

    // 2. Reload invalidation: load a masked record into a fresh all-enabled router,
    //    then load an all-enabled record back into a masked router.
    let dir = std::env::temp_dir().join(format!(
        "mosme-wave1-cert-{}-{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    let masked_save =
        crate::checkpoint::save_record::<CertB, _>(router.clone().into_record(), &dir, "masked");
    let reloaded_res = masked_save.and_then(|_| {
        let fresh = HierarchicalRouter::<CertB>::new(&cfg, &device);
        // Prime the fresh router's cache as all-enabled before load_record.
        drop(fresh.box_enabled());
        drop(fresh.layout());
        let loaded = crate::checkpoint::load(fresh, &dir.join("masked.mpk"), &device)?;
        let gap1 = check_cache(&loaded);
        let unmasked = HierarchicalRouter::<CertB>::new(&cfg, &device);
        crate::checkpoint::save_record::<CertB, _>(unmasked.into_record(), &dir, "unmasked")?;
        let reloaded_unmasked =
            crate::checkpoint::load(loaded, &dir.join("unmasked.mpk"), &device)?;
        let gap2 = check_cache(&reloaded_unmasked);
        Ok((gap1, gap2))
    });
    if dir.exists() {
        // Cleanup result is discarded so the certificate reports the load error if one occurred.
        drop(std::fs::remove_dir_all(&dir));
    }
    let (gap1, gap2) = reloaded_res?;
    residual = worst(residual, worst(gap1, gap2));

    // 3. Explicit invalidate_mask_cache and grown refresh keep cache exact.
    router.invalidate_mask_cache();
    residual = worst(residual, check_cache(&router));
    let grown_spec = spec.extended_with("coding", ExpertSpec::new("coding/go", "Go"))?;
    let grown_router = router.clone().grown(&grown_spec.layout(), &device)?;
    residual = worst(residual, check_cache(&grown_router));

    // 4. Disabled-box expert router skip preserves exact outputs and avoids
    //    evaluating the disabled box's expert router (poisoning it with NaN
    //    must leave every output, gate, probability, and loss bit-identical).
    spec.boxes[1].enabled = false;
    let layer_cfg = MosmeConfig::new(8, 4, spec).with_intermediate_size(12);
    let layer = MosmeFeedForward::<CertB>::new(&layer_cfg, &device);
    crate::tensor_ext::force_initialization(&layer);
    let x = Tensor::<CertB, 3>::random([2, 3, 8], Distribution::Uniform(-1.0, 1.0), &device);
    let cond = Tensor::<CertB, 2>::random([2, 4], Distribution::Uniform(-1.0, 1.0), &device);

    let clean = layer.forward(x.clone(), cond.clone());
    let clean_sparse = layer.forward_sparse(x.clone(), cond.clone());
    let clean_token_sparse = layer.forward_token_sparse(x.clone(), cond.clone());
    residual = worst(
        residual,
        tensor_gap(
            &vals3(clean.output.clone()),
            &vals3(clean_sparse.output.clone()),
        ),
    );
    residual = worst(
        residual,
        tensor_gap(
            &vals2(clean.gates.box_gates.clone().narrow(1, 1, 1)),
            &[0.0; 6],
        ),
    );

    struct PoisonAll;
    impl ModuleMapper<CertB> for PoisonAll {
        fn map_float<const D: usize>(
            &mut self,
            param: Param<Tensor<CertB, D>>,
        ) -> Param<Tensor<CertB, D>> {
            param.map(|v| v.full_like(f32::NAN))
        }
    }
    let mut poisoned = layer.clone();
    poisoned.router.expert_routers[1] = poisoned.router.expert_routers[1]
        .clone()
        .map(&mut PoisonAll);
    for expert in &mut poisoned.boxes[1] {
        *expert = expert.clone().map(&mut PoisonAll);
    }

    let got = poisoned.forward(x.clone(), cond.clone());
    let got_sparse = poisoned.forward_sparse(x.clone(), cond.clone());
    let got_token_sparse = poisoned.forward_token_sparse(x.clone(), cond.clone());

    residual = worst(
        residual,
        tensor_gap(
            &vals2(clean.gates.composed_flat()),
            &vals2(got.gates.composed_flat()),
        ),
    );
    residual = worst(
        residual,
        tensor_gap(
            &vals2(clean.gates.composed_probs_flat()),
            &vals2(got.gates.composed_probs_flat()),
        ),
    );
    residual = worst(
        residual,
        tensor_gap(&vals1(clean.balance.box_loss), &vals1(got.balance.box_loss)),
    );
    residual = worst(
        residual,
        tensor_gap(
            &vals1(clean.balance.expert_loss),
            &vals1(got.balance.expert_loss),
        ),
    );
    residual = worst(
        residual,
        tensor_gap(&vals1(clean.balance.z_loss), &vals1(got.balance.z_loss)),
    );
    residual = worst(
        residual,
        tensor_gap(&vals1(clean.balance.total), &vals1(got.balance.total)),
    );
    residual = worst(
        residual,
        tensor_gap(&vals3(clean_sparse.output), &vals3(got_sparse.output)),
    );
    residual = worst(
        residual,
        tensor_gap(
            &vals3(clean_token_sparse.output),
            &vals3(got_token_sparse.output),
        ),
    );
    // Clean boxes with only the disabled box's expert router poisoned: dense
    // forward() must also stay bit-identical.
    let mut poisoned_router_only = layer;
    poisoned_router_only.router.expert_routers[1] = poisoned_router_only.router.expert_routers[1]
        .clone()
        .map(&mut PoisonAll);
    let got_router_only = poisoned_router_only.forward(x, cond);
    residual = worst(
        residual,
        tensor_gap(&vals3(clean.output), &vals3(got_router_only.output)),
    );

    Ok(vec![Certificate {
        group: "mosme",
        name: "mask_cache_matches_uncached_after_toggle_and_reload",
        theorem: "HierarchicalRouter's skipped ParamId-keyed mask cache matches uncached device readback bit-for-bit after construction, set_enabled, set_box_enabled, load_record in both directions, explicit invalidation, and grown; disabled boxes skip their expert router completely so poisoning a disabled box's expert router leaves gates, probabilities, losses, and sparse outputs bit-identical.",
        residual,
        tolerance: 0.0,
    }])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expert_index::{BoxSpec, ExpertSpec};
    use anyhow::Context as _;
    use burn::tensor::Distribution;
    use burn_ndarray::NdArray;

    type B = NdArray<f32>;

    fn ragged_spec() -> MosmeSpec {
        MosmeSpec {
            boxes: vec![
                BoxSpec::new(
                    "coding",
                    "Code",
                    vec![
                        ExpertSpec::new("coding/rust", "Rust"),
                        ExpertSpec::new("coding/python", "Python"),
                        ExpertSpec::new("coding/secure", "Secure"),
                    ],
                ),
                BoxSpec::new(
                    "cyber",
                    "Cybersecurity",
                    vec![
                        ExpertSpec::new("cyber/netsec", "Network"),
                        ExpertSpec::new("cyber/malware", "Malware"),
                    ],
                ),
            ],
            top_box: 1,
            top_expert: 1,
            route_on_tokens: true,
            balance: BalanceWeights::default(),
        }
    }

    fn config(spec: MosmeSpec) -> MosmeConfig {
        MosmeConfig::new(8, 4, spec).with_intermediate_size(16)
    }

    fn inputs(
        device: &<B as burn::tensor::backend::BackendTypes>::Device,
    ) -> (Tensor<B, 3>, Tensor<B, 2>) {
        (
            Tensor::<B, 3>::random([2, 3, 8], Distribution::Uniform(-1.0, 1.0), device),
            Tensor::<B, 2>::random([2, 4], Distribution::Uniform(-1.0, 1.0), device),
        )
    }

    fn max_abs(t: Tensor<B, 2>) -> f32 {
        t.abs().max().into_scalar()
    }

    #[test]
    fn test_composed_gates_sum_to_one_over_ragged_boxes() {
        // The defining property of composing two renormalized levels. Without
        // it the layer output is an arbitrarily scaled mixture rather than a
        // convex combination of expert outputs.
        let device = Default::default();
        for top_box in [1usize, 2] {
            for top_expert in [1usize, 2, 3] {
                let mut spec = ragged_spec();
                spec.top_box = top_box;
                spec.top_expert = top_expert;
                let cfg = config(spec);
                let router = HierarchicalRouter::<B>::new(&cfg, &device);
                let (x, cond) = inputs(&device);

                let gates = router.route(router.router_input(&x, &cond));
                let mass: Vec<f32> = gates
                    .composed_flat()
                    .sum_dim(1)
                    .into_data()
                    .convert::<f32>()
                    .iter::<f32>()
                    .collect();
                for m in mass {
                    assert!(
                        (m - 1.0).abs() < 1e-6,
                        "gates sum to {m} at top_box={top_box}, top_expert={top_expert}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_top_expert_beyond_box_width_is_harmless() {
        // A spec asking for 3 experts from a 2-expert box must clamp rather
        // than panic, and must still produce a valid distribution.
        let device = Default::default();
        let mut spec = ragged_spec();
        spec.top_expert = 5;
        let router = HierarchicalRouter::<B>::new(&config(spec), &device);
        let (x, cond) = inputs(&device);
        let gates = router.route(router.router_input(&x, &cond));
        let mass: Vec<f32> = gates
            .composed_flat()
            .sum_dim(1)
            .into_data()
            .convert::<f32>()
            .iter::<f32>()
            .collect();
        assert!(mass.iter().all(|m| (m - 1.0).abs() < 1e-6), "{mass:?}");
    }

    #[test]
    fn test_disabled_expert_gets_exactly_zero_gate() {
        // Exactly zero, not merely small: this is what makes hot-swap an
        // identity rather than an approximation.
        let device = Default::default();
        let mut spec = ragged_spec();
        spec.boxes[0].experts[1].enabled = false;
        spec.top_expert = 3;
        let router = HierarchicalRouter::<B>::new(&config(spec), &device);
        let (x, cond) = inputs(&device);

        let gates = router.route(router.router_input(&x, &cond));
        let disabled = gates.composed()[0].clone().narrow(1, 1, 1);
        assert_eq!(
            max_abs(disabled),
            0.0,
            "a disabled expert must get gate 0.0"
        );

        // ...and the rest still form a distribution.
        let mass: Vec<f32> = gates
            .composed_flat()
            .sum_dim(1)
            .into_data()
            .convert::<f32>()
            .iter::<f32>()
            .collect();
        assert!(mass.iter().all(|m| (m - 1.0).abs() < 1e-6), "{mass:?}");
    }

    #[test]
    fn test_single_box_matches_flat_moe_exactly() -> anyhow::Result<()> {
        // The reduction certificate's unit-level form: with one box the
        // hierarchical path must BE the flat path, not merely approximate it.
        let device = Default::default();
        let cfg = config(MosmeSpec::flat(4));
        let layer = MosmeFeedForward::<B>::new(&cfg, &device);
        let flat = layer.as_flat().context("one box")?;

        let (x, cond) = inputs(&device);
        let hierarchical = layer.forward(x.clone(), cond.clone());
        let reference = flat.forward(x, cond);

        let out_diff = (hierarchical.output - reference.output)
            .abs()
            .max()
            .into_scalar();
        assert_eq!(out_diff, 0.0, "single-box output must be bit-identical");

        let loss_diff = (hierarchical.balance.expert_loss - reference.balance)
            .abs()
            .max()
            .into_scalar();
        assert_eq!(
            loss_diff, 0.0,
            "single-box balance loss must be bit-identical"
        );

        // The box level is degenerate: softmax over one logit is exactly 1.
        let box_loss: f32 = hierarchical.balance.box_loss.into_scalar();
        assert_eq!(box_loss, 1.0, "one box gives a balance loss of exactly 1");

        // ...and contributes no z-loss either, for the same reason: a logit
        // that cannot change any routing decision has nothing to stabilize. So
        // the hierarchical z-loss is exactly the flat one.
        let z_diff = (hierarchical.balance.z_loss - reference.z_loss)
            .abs()
            .max()
            .into_scalar();
        assert_eq!(z_diff, 0.0, "single-box z-loss must be bit-identical too");
        Ok(())
    }

    #[test]
    fn test_multi_box_has_no_flat_equivalent() {
        let device = Default::default();
        let layer = MosmeFeedForward::<B>::new(&config(ragged_spec()), &device);
        assert!(layer.as_flat().is_none());
        assert!(config(ragged_spec()).as_flat_moe().is_none());
        assert!(config(MosmeSpec::flat(3)).as_flat_moe().is_some());
    }

    #[test]
    fn test_box_traffic_is_a_distribution() {
        let device = Default::default();
        let router = HierarchicalRouter::<B>::new(&config(ragged_spec()), &device);
        let (x, cond) = inputs(&device);
        let gates = router.route(router.router_input(&x, &cond));
        let total: f32 = gates.box_traffic().sum().into_scalar();
        assert!((total - 1.0).abs() < 1e-6, "box traffic sums to {total}");
    }

    #[test]
    fn test_expert_balance_ignores_boxes_with_no_traffic() {
        // The reason the expert level is gate-weighted: a box the router never
        // selects must contribute nothing. Weighting uniformly over all tokens
        // would push balance pressure into traffic that does not exist.
        let device = Default::default();
        let router = HierarchicalRouter::<B>::new(&config(ragged_spec()), &device);
        let (x, cond) = inputs(&device);
        let mut gates = router.route(router.router_input(&x, &cond));

        // Force all traffic to box 0.
        let t = gates.box_gates.dims()[0];
        gates.box_gates = Tensor::cat(
            vec![
                Tensor::<B, 2>::ones([t, 1], &device),
                Tensor::<B, 2>::zeros([t, 1], &device),
            ],
            1,
        );

        let breakdown = gates.balance_loss(BalanceWeights::default());
        let expert: f32 = breakdown.expert_loss.into_scalar();
        let box0: f32 = breakdown.per_box[0].clone().into_scalar();
        assert!(
            (expert - box0).abs() < 1e-5,
            "with all traffic in box 0 the expert loss should be box 0's: {expert} vs {box0}"
        );
    }

    #[test]
    fn test_balance_loss_bounds() {
        // Per level the Switch loss lies in [1, N] on the diagonal; the convex
        // combination over boxes inherits that termwise.
        let device = Default::default();
        let router = HierarchicalRouter::<B>::new(&config(ragged_spec()), &device);
        let (x, cond) = inputs(&device);
        let gates = router.route(router.router_input(&x, &cond));
        let breakdown = gates.balance_loss(BalanceWeights::default());

        let box_loss: f32 = breakdown.box_loss.into_scalar();
        assert!(
            (0.0..=2.0 + 1e-5).contains(&box_loss),
            "box loss {box_loss} outside [0, 2]"
        );

        let widths = router.experts_per_box();
        for (i, l) in breakdown.per_box.iter().enumerate() {
            let v: f32 = l.clone().into_scalar();
            assert!(
                (0.0..=widths[i] as f32 + 1e-5).contains(&v),
                "box {i} expert loss {v} outside [0, {}]",
                widths[i]
            );
        }
        let total: f32 = breakdown.total.into_scalar();
        assert!(total.is_finite() && total > 0.0);
    }

    #[test]
    fn test_growing_preserves_outputs_bitwise() -> anyhow::Result<()> {
        // The hot-swap guarantee. Adding an expert must change nothing at all
        // until it is enabled, or "add a specialist without retraining the
        // others" is not a real claim.
        //
        // `top_expert` is set wide enough that every enabled expert receives a
        // gate. Under top-1 routing a newly enabled expert only changes the
        // output if it happens to win the argmax, which would make the second
        // half of this test depend on the random initialization.
        let device = Default::default();
        let mut spec = ragged_spec();
        spec.top_expert = 4;
        let cfg = config(spec.clone());
        let layer = MosmeFeedForward::<B>::new(&cfg, &device);
        let (x, cond) = inputs(&device);
        let before = layer.forward(x.clone(), cond.clone()).output;

        let grown_spec = spec.extended_with("coding", ExpertSpec::new("coding/go", "Go"))?;
        let grown = layer.grown(&grown_spec, &cfg, &device)?;
        assert_eq!(grown.total_experts(), 6);
        assert_eq!(grown.router().experts_per_box(), vec![4, 2]);

        let after = grown.forward(x.clone(), cond.clone()).output;
        let diff = (before.clone() - after).abs().max().into_scalar();
        assert_eq!(diff, 0.0, "growing must be an exact identity");

        // The disabled expert really is masked, not merely unlucky.
        let gates = {
            let g = grown.router();
            g.route(g.router_input(&x, &cond))
        };
        assert_eq!(
            max_abs(gates.composed()[0].clone().narrow(1, 3, 1)),
            0.0,
            "the new expert must be gated to exactly zero while disabled"
        );

        // ...and enabling it must then actually give it a gate, so the identity
        // above is not just a dead code path.
        //
        // Asserted on the gate rather than on the output magnitude: the gate
        // going from exactly 0 to strictly positive holds *by construction*
        // (the mask stops being -inf), whereas how much the output moves
        // depends on random weights drawn from a backend RNG that is global and
        // shared across parallel tests.
        let mut enabled = grown;
        enabled.router_mut().set_enabled(0, 3, true)?;
        // Checked on the *expert-level* gate, not the composed one. With
        // top_box = 1 only one box is selected per token, so the composed gate
        // is legitimately zero for every token that routed to the other box —
        // which says nothing about whether this expert was enabled. Within its
        // own box the softmax is over finite logits, so an enabled expert has a
        // positive gate for every token, unconditionally.
        let gates = {
            let g = enabled.router();
            g.route(g.router_input(&x, &cond))
        };
        let new_gate = gates.expert_gates[0]
            .clone()
            .narrow(1, 3, 1)
            .min()
            .into_scalar();
        assert!(
            new_gate > 0.0,
            "an enabled expert must receive a positive within-box gate, got {new_gate}"
        );

        // The output moves for any token that actually reached box 0.
        let box0_traffic = gates.box_gates.clone().narrow(1, 0, 1).max().into_scalar();
        if box0_traffic > 0.0 {
            let moved = (before - enabled.forward(x, cond).output)
                .abs()
                .max()
                .into_scalar();
            assert!(moved > 0.0, "a positive gate must change the output");
        }
        Ok(())
    }

    #[test]
    fn test_set_enabled_refuses_to_empty_a_box() -> anyhow::Result<()> {
        let device = Default::default();
        let mut spec = ragged_spec();
        spec.boxes[1].experts[0].enabled = false;
        let cfg = config(spec);
        let mut router = HierarchicalRouter::<B>::new(&cfg, &device);

        // Disabling the last enabled expert in box 1 would make its softmax NaN.
        let err = router
            .set_enabled(1, 1, false)
            .err()
            .context("expected the operation to fail")?
            .to_string();
        assert!(err.contains("NaN"), "{err}");
        assert!(
            router.set_enabled(9, 0, false).is_err(),
            "out-of-range must error"
        );

        // Re-enabling is always fine.
        router.set_enabled(1, 0, true)?;
        assert!(router.layout().is_enabled(1, 0));
        Ok(())
    }

    #[test]
    fn test_index_describes_the_live_module() -> anyhow::Result<()> {
        // The index must make only claims it can substantiate: shapes and
        // hashes come from the module, names come from the spec, and the
        // enabled flags come from the *mask* rather than the spec -- the
        // module is the authority on what is actually switched on.
        let device = Default::default();
        let spec = ragged_spec();
        let cfg = config(spec.clone());
        let mut layer = MosmeFeedForward::<B>::new(&cfg, &device);
        layer.router_mut().set_enabled(0, 1, false)?;

        let index = layer.index(&spec, "abc123", "vit.layers.1.mlp", 4)?;
        assert_eq!(index.num_boxes(), 2);
        assert_eq!(index.num_experts(), 5);
        assert_eq!(index.experts_per_box(), vec![3, 2]);
        assert_eq!(index.site, crate::expert_index::SiteKind::Mlp);

        let (bx, expert) = index.expert("coding/python").context("expected expert")?;
        assert_eq!(bx.id, "coding");
        assert!(!expert.enabled, "the mask, not the spec, decides");
        assert_eq!(expert.weights.param_path, "vit.layers.1.mlp.boxes.0.1");
        assert!(
            index
                .expert("coding/rust")
                .context("expected expert")?
                .1
                .enabled
        );

        // Distinct experts must hash differently, or the index cannot tell an
        // engine whether it holds the right weights.
        let a = &index
            .expert("coding/rust")
            .context("expected expert")?
            .1
            .weights
            .sha256;
        let b = &index
            .expert("coding/secure")
            .context("expected expert")?
            .1
            .weights
            .sha256;
        assert_ne!(
            a, b,
            "independently initialized experts must hash differently"
        );

        // And it survives the wire format an engine would read it through.
        assert_eq!(
            crate::expert_index::ExpertIndex::from_json(&index.to_json()?)?,
            index
        );
        Ok(())
    }

    #[test]
    fn test_index_rejects_a_spec_that_does_not_match() -> anyhow::Result<()> {
        let device = Default::default();
        let spec = ragged_spec();
        let layer = MosmeFeedForward::<B>::new(&config(spec.clone()), &device);
        let wrong = spec.extended_with("coding", ExpertSpec::new("coding/go", "Go"))?;
        let err = layer
            .index(&wrong, "abc", "p", 4)
            .err()
            .context("expected the operation to fail")?
            .to_string();
        assert!(err.contains("disagree on expert counts"), "{err}");
        Ok(())
    }

    fn ensemble_fixture() -> anyhow::Result<(MosmeEnsemble<B>, MosmeSpec, crate::vit::ViTDiTConfig)>
    {
        use crate::dblock::DblockConfig;
        use crate::vit::ViTDiTConfig;
        let device = Default::default();
        let spec = ragged_spec();
        let vit = ViTDiTConfig::tiny(10);
        let dblock = DblockConfig {
            num_blocks: 2,
            ..DblockConfig::default()
        };
        let ensemble = MosmeEnsemble::<B>::fresh(&spec, &vit, &dblock, 4, &device)?;
        Ok((ensemble, spec, vit))
    }

    #[test]
    fn test_ensemble_output_is_a_distribution() -> anyhow::Result<()> {
        // Mixing in probability space keeps the two `model` certificates valid:
        // a convex combination of distributions is a distribution.
        let device = Default::default();
        let (ensemble, _, _) = ensemble_fixture()?;
        let pixels =
            Tensor::<B, 4>::random([3, 3, 32, 32], Distribution::Uniform(-1.0, 1.0), &device);
        let zt = Tensor::<B, 2>::random([3, 32], Distribution::Normal(0.0, 1.0), &device);
        let cond = Tensor::<B, 2>::random([3, 4], Distribution::Uniform(-1.0, 1.0), &device);

        let out = ensemble.forward_dense(&pixels, &zt, &[1.0; 3], cond);
        assert_eq!(out.probs.dims(), [3, 10]);
        for m in out
            .probs
            .clone()
            .sum_dim(1)
            .into_data()
            .convert::<f32>()
            .iter::<f32>()
        {
            assert!(
                (m - 1.0).abs() < 1e-5,
                "mixture must be a distribution, got {m}"
            );
        }
        assert!(out
            .log_probs()
            .into_data()
            .convert::<f32>()
            .iter::<f32>()
            .all(f32::is_finite));
        assert_eq!(
            out.evaluated.len(),
            5,
            "the dense path runs every specialist"
        );
        Ok(())
    }

    #[test]
    fn test_ensemble_sparse_matches_dense_exactly() -> anyhow::Result<()> {
        // The whole justification for skipping: an unselected specialist
        // contributes `0.0 * y`, and `x + 0.0` is exact. So sparsity here is
        // free rather than approximate -- unlike the intra-layer sites, where
        // each expert is cheap and dense evaluation is simpler.
        let device = Default::default();
        let (ensemble, _, _) = ensemble_fixture()?;
        let pixels =
            Tensor::<B, 4>::random([2, 3, 32, 32], Distribution::Uniform(-1.0, 1.0), &device);
        let zt = Tensor::<B, 2>::random([2, 32], Distribution::Normal(0.0, 1.0), &device);
        let cond = Tensor::<B, 2>::random([2, 4], Distribution::Uniform(-1.0, 1.0), &device);

        let dense = ensemble.forward_dense(&pixels, &zt, &[1.0; 2], cond.clone());
        let sparse = ensemble.forward_sparse(&pixels, &zt, &[1.0; 2], cond);

        let diff = (dense.probs - sparse.probs).abs().max().into_scalar();
        assert_eq!(diff, 0.0, "sparse dispatch must be bit-identical to dense");

        // ...and it must actually skip something, or the test is vacuous.
        assert!(
            sparse.evaluated.len() < dense.evaluated.len(),
            "top-1 box routing should skip at least one specialist: {} vs {}",
            sparse.evaluated.len(),
            dense.evaluated.len()
        );
        Ok(())
    }

    #[test]
    fn test_ensemble_index_records_per_model_checkpoints() -> anyhow::Result<()> {
        let (ensemble, spec, vit) = ensemble_fixture()?;
        let index = ensemble.index(&spec, &vit, "ens1", 4)?;
        assert_eq!(index.site, SiteKind::Model);
        assert_eq!(index.num_experts(), 5);

        let (_, expert) = index.expert("cyber/netsec").context("expected expert")?;
        assert!(matches!(
            expert.kind,
            ExpertKind::Model {
                hidden_size: 32,
                num_labels: 10,
                ..
            }
        ));
        // A whole model belongs in its own file so an engine can fetch one
        // specialist without pulling the rest.
        assert_eq!(
            expert.weights.checkpoint.as_deref(),
            Some(std::path::Path::new("cyber-netsec.mpk"))
        );
        assert!(!expert.weights.sha256.is_empty());

        // Independently initialized models must hash differently.
        let a = &index
            .expert("coding/rust")
            .context("expected expert")?
            .1
            .weights
            .sha256;
        let b = &index
            .expert("coding/python")
            .context("expected expert")?
            .1
            .weights
            .sha256;
        assert_ne!(a, b);
        Ok(())
    }

    #[test]
    fn test_ensemble_rejects_mismatched_router() -> anyhow::Result<()> {
        use crate::dblock::DblockConfig;
        use crate::vit::ViTDiTConfig;
        let device = Default::default();
        let vit = ViTDiTConfig::tiny(10);
        let dblock = DblockConfig {
            num_blocks: 2,
            ..DblockConfig::default()
        };

        // A router built for a different layout must not be silently accepted.
        let wrong = HierarchicalRouter::<B>::new(&config(MosmeSpec::flat(2)), &device);
        let specialists = vec![vec![DblockClassifier::<B>::new(&vit, &dblock, &device)?]];
        let err = MosmeEnsemble::new(wrong, specialists, Default::default())
            .err()
            .context("expected the operation to fail")?
            .to_string();
        assert!(err.contains("disagree"), "{err}");
        Ok(())
    }

    #[test]
    fn test_adapter_bank_is_exactly_its_base_at_init() {
        // Strictly stronger than the flat LoRA identity: every branch is zero,
        // so the bank equals its base for *any* input and *any* routing
        // condition, not just one adapter at one point.
        use burn_nn::LinearConfig;
        let device = Default::default();
        let base: burn_nn::Linear<B> = LinearConfig::new(8, 6).init(&device);
        crate::tensor_ext::force_initialization(&base);
        let spec = ragged_spec();
        let bank = MosmeAdapterBank::<B>::from_linear(base.clone(), &spec, 4, 4, 4.0, &device);

        for seed in 0..4u64 {
            <B as burn::tensor::backend::Backend>::seed(&device, seed);
            let x = Tensor::<B, 2>::random([3, 8], Distribution::Uniform(-2.0, 2.0), &device);
            let cond = Tensor::<B, 2>::random([3, 4], Distribution::Uniform(-2.0, 2.0), &device);
            let diff = (bank.forward(x.clone(), cond).output - base.forward(x))
                .abs()
                .max()
                .into_scalar();
            assert_eq!(diff, 0.0, "a fresh adapter bank must be exactly its base");
        }
        assert_eq!(bank.total_experts(), 5);
    }

    #[test]
    fn test_adapter_bank_matches_its_merged_weight() -> anyhow::Result<()> {
        // The linearity that makes merging legal:
        //   sum_e g_e (x A_e B_e s_e) == x (sum_e g_e dW_e).
        // Checked with non-trivial adapters, so it is not 0 == 0.
        use burn_nn::LinearConfig;
        let device = Default::default();
        let base: burn_nn::Linear<B> = LinearConfig::new(8, 6).init(&device);
        crate::tensor_ext::force_initialization(&base);
        // Routing must not depend on x here: `merged_for` collapses ONE
        // routing decision into a weight, so the batch has to route uniformly.
        // With `route_on_tokens` the router sees each row's own features and
        // every row routes differently, which is exactly the precondition the
        // method documents.
        let mut spec = MosmeSpec::flat(3);
        spec.route_on_tokens = false;
        let mut bank = MosmeAdapterBank::<B>::from_linear(base, &spec, 4, 2, 2.0, &device);

        // Give every adapter a real B factor.
        for (j, adapter) in bank.adapters[0].iter_mut().enumerate() {
            let b = Tensor::<B, 2>::random(
                [adapter.rank(), adapter.out_features()],
                Distribution::Uniform(-0.4, 0.4),
                &device,
            )
            .add_scalar(0.05 * j as f32);
            *adapter = LoraAdapter::from_parts(adapter.a(), b, adapter.scaling());
        }

        let x = Tensor::<B, 2>::random([4, 8], Distribution::Uniform(-1.0, 1.0), &device);
        let cond = Tensor::<B, 2>::ones([4, 4], &device);
        let out = bank.forward(x.clone(), cond);

        // Confirm the precondition actually holds before relying on it.
        let per_row: Vec<f32> = out
            .gates
            .composed_flat()
            .into_data()
            .convert::<f32>()
            .iter::<f32>()
            .collect();
        assert_eq!(
            &per_row[0..3],
            &per_row[3..6],
            "every row must route identically"
        );

        let gates: Vec<f32> = out
            .gates
            .composed_flat()
            .narrow(0, 0, 1)
            .into_data()
            .convert::<f32>()
            .iter::<f32>()
            .collect();
        let merged = bank.merged_for(&gates)?;

        let diff = (out.output - merged.forward(x)).abs().max().into_scalar();
        assert!(diff < 1e-5, "factored and merged forms disagree: {diff}");

        assert!(
            bank.merged_for(&[1.0]).is_err(),
            "wrong gate count must error"
        );
        Ok(())
    }

    #[test]
    fn test_adapter_bank_index_records_rank_and_site() -> anyhow::Result<()> {
        use burn_nn::LinearConfig;
        let device = Default::default();
        let base: burn_nn::Linear<B> = LinearConfig::new(256, 128).init(&device);
        let spec = ragged_spec();
        let bank = MosmeAdapterBank::<B>::from_linear(base, &spec, 4, 8, 16.0, &device);

        let index = bank.index(&spec, "m1", "head.classifier", 4)?;
        assert_eq!(index.site, SiteKind::Adapter);
        let (_, expert) = index.expert("coding/rust").context("expected expert")?;
        assert!(matches!(
            expert.kind,
            ExpertKind::Adapter {
                rank: 8,
                in_features: 256,
                out_features: 128,
                ..
            }
        ));
        // rank * (in + out), which is the whole point of this granularity:
        // 3072 parameters against 32768 for a dense replacement.
        assert_eq!(expert.num_parameters, 8 * (256 + 128));
        assert!(
            expert.num_parameters * 10 < 256 * 128,
            "a rank-8 adapter on 256x128 should be ~10x smaller, got {} vs {}",
            expert.num_parameters,
            256 * 128
        );
        Ok(())
    }

    #[test]
    fn test_quantized_bank_base_lands_on_the_nf4_grid() {
        use burn_nn::LinearConfig;
        let device = Default::default();
        let base: burn_nn::Linear<B> = LinearConfig::new(64, 8).init(&device);
        crate::tensor_ext::force_initialization(&base);
        let dense = base.weight.val();
        let spec = MosmeSpec::flat(2);
        let bank = MosmeAdapterBank::<B>::quantized(base, &spec, 4, 4, 4.0, true, &device);

        let quantized = bank.base().weight.val();
        assert_eq!(quantized.dims(), dense.dims());
        let moved = (quantized - dense).abs().max().into_scalar();
        assert!(moved > 0.0, "quantization must actually change the weights");

        // The adapters are still an exact no-op on top of the quantized base.
        let x = Tensor::<B, 2>::random([2, 64], Distribution::Uniform(-1.0, 1.0), &device);
        let cond = Tensor::<B, 2>::ones([2, 4], &device);
        let diff = (bank.forward(x.clone(), cond).output - bank.base().forward(x))
            .abs()
            .max()
            .into_scalar();
        assert_eq!(diff, 0.0);
    }

    #[test]
    fn test_adapter_bank_training_modes() -> anyhow::Result<()> {
        use crate::train::DefaultTrainBackend as A;
        use burn::module::list_param_ids;
        use burn_nn::LinearConfig;

        let device = Default::default();
        let base: burn_nn::Linear<A> = LinearConfig::new(8, 6).init(&device);
        let spec = ragged_spec();
        let bank = MosmeAdapterBank::<A>::from_linear(base, &spec, 4, 4, 4.0, &device);

        let one = bank.trainable(
            &TrainingMode::Specialist {
                expert_id: "cyber/malware".into(),
            },
            &spec,
        )?;
        let expected = list_param_ids::<_, A>(bank.adapter(1, 1).context("expected adapter")?);
        assert_eq!(one.ids().context("expected ids")?, expected.as_slice());
        // A rank-4 adapter over 8x6 has two factors, so a handful of params.
        assert_eq!(one.len(), Some(2));
        Ok(())
    }

    #[test]
    fn test_training_modes_select_the_right_parameters() -> anyhow::Result<()> {
        use crate::train::DefaultTrainBackend as A;
        use burn::module::list_param_ids;

        let device = Default::default();
        let spec = ragged_spec();
        let cfg = MosmeConfig::new(8, 4, spec.clone()).with_intermediate_size(16);
        let layer = MosmeFeedForward::<A>::new(&cfg, &device);

        let joint = layer.trainable(&TrainingMode::Joint, &spec)?;
        assert!(joint.len().is_none(), "joint mode is unfiltered");

        // One specialist: exactly that expert's parameters, nothing else.
        let one = layer.trainable(
            &TrainingMode::Specialist {
                expert_id: "coding/python".into(),
            },
            &spec,
        )?;
        let expected = list_param_ids::<_, A>(layer.expert(0, 1).context("expected expert")?);
        assert_eq!(one.len(), Some(expected.len()));
        assert_eq!(one.ids().context("expected ids")?, expected.as_slice());

        // ...and it is a strict subset of the experts mode, which is itself a
        // strict subset of everything.
        let all_experts = layer.trainable(&TrainingMode::Experts, &spec)?;
        assert!(all_experts.len().context("expected len")? > one.len().context("expected len")?);
        for id in one.ids().context("expected ids")? {
            assert!(all_experts.ids().context("expected ids")?.contains(id));
        }

        // Router mode must not overlap the experts at all.
        let router = layer.trainable(&TrainingMode::Router, &spec)?;
        assert!(router.len().context("expected len")? > 0);
        for id in router.ids().context("expected ids")? {
            assert!(
                !all_experts.ids().context("expected ids")?.contains(id),
                "router and expert parameter sets must be disjoint"
            );
        }

        assert!(layer
            .trainable(
                &TrainingMode::Specialist {
                    expert_id: "nope".into()
                },
                &spec
            )
            .is_err());
        Ok(())
    }

    #[test]
    fn test_specialist_training_moves_only_its_own_expert() -> anyhow::Result<()> {
        // The operational claim behind "add a specialist without retraining the
        // others", checked by actually taking an optimizer step.
        use crate::train::DefaultTrainBackend as A;
        use burn_optim::{AdamWConfig, Optimizer};

        let device = Default::default();
        let spec = ragged_spec();
        let cfg = MosmeConfig::new(8, 4, spec.clone()).with_intermediate_size(16);
        let layer = MosmeFeedForward::<A>::new(&cfg, &device);
        crate::tensor_ext::force_initialization(&layer);

        let snapshot =
            |l: &MosmeFeedForward<A>, bi: usize, ei: usize| -> anyhow::Result<Vec<f32>> {
                Ok(l.expert(bi, ei)
                    .context("expected expert")?
                    .clone()
                    .fc_in_weight()
                    .into_data()
                    .convert::<f32>()
                    .iter::<f32>()
                    .collect())
            };
        let target_before = snapshot(&layer, 0, 1)?;
        let other_before = snapshot(&layer, 0, 0)?;
        let cyber_before = snapshot(&layer, 1, 0)?;

        let trainable = layer.trainable(
            &TrainingMode::Specialist {
                expert_id: "coding/python".into(),
            },
            &spec,
        )?;

        let x = Tensor::<A, 3>::random([2, 3, 8], Distribution::Uniform(-1.0, 1.0), &device);
        let cond = Tensor::<A, 2>::random([2, 4], Distribution::Uniform(-1.0, 1.0), &device);
        let out = layer.forward(x, cond);
        let loss = out.output.powf_scalar(2.0).mean();

        let mut grads = loss.backward();
        let params = trainable.gradients(&mut grads, &layer);
        assert!(!params.is_empty(), "the specialist must receive gradients");

        let mut optim = AdamWConfig::new().init();
        let updated = optim.step(1e-2, layer, params);

        assert_ne!(
            snapshot(&updated, 0, 1)?,
            target_before,
            "the trained specialist must move"
        );
        assert_eq!(
            snapshot(&updated, 0, 0)?,
            other_before,
            "a sibling expert must be untouched"
        );
        assert_eq!(
            snapshot(&updated, 1, 0)?,
            cyber_before,
            "an expert in another box must be untouched"
        );
        Ok(())
    }

    #[test]
    fn test_resident_specialist_skips_poisoned_siblings_and_preserves_input_gradients(
    ) -> anyhow::Result<()> {
        use crate::train::DefaultTrainBackend as A;
        use burn::module::{ModuleMapper, ParamId};
        let device = Default::default();
        let spec = ragged_spec();
        let layer = MosmeFeedForward::<A>::new(&MosmeConfig::new(8, 4, spec.clone()), &device);
        crate::tensor_ext::force_initialization(&layer);
        let selected = layer.trainable(
            &TrainingMode::Specialist {
                expert_id: "coding/python".into(),
            },
            &spec,
        )?;
        struct Poison<'a>(&'a [ParamId]);
        impl ModuleMapper<A> for Poison<'_> {
            fn map_float<const D: usize>(&mut self, p: Param<Tensor<A, D>>) -> Param<Tensor<A, D>> {
                if self.0.contains(&p.id) {
                    p
                } else {
                    p.map(|v| v.full_like(f32::NAN))
                }
            }
        }
        let x = Tensor::<A, 3>::random([2, 3, 8], Distribution::Uniform(-1.0, 1.0), &device)
            .require_grad();
        let expected = layer
            .expert(0, 1)
            .context("expected expert")?
            .forward(x.clone().reshape([6, 8]))
            .reshape([2, 3, 8]);
        let layer =
            selected.freeze(layer.map(&mut Poison(selected.ids().context("expected ids")?)));
        let out = layer.forward_specialist(x.clone(), 0, 1);
        assert_eq!((out.clone() - expected).abs().max().into_scalar(), 0.0);
        let mut grads = out.powf_scalar(2.0).mean().backward();
        assert!(
            x.grad(&grads)
                .context("expected grad")?
                .abs()
                .sum()
                .into_scalar()
                > 0.0
        );
        assert!(layer
            .expert(0, 0)
            .context("expected expert")?
            .fc_in_weight()
            .grad(&grads)
            .is_none());
        assert!(!selected.gradients::<A, _>(&mut grads, &layer).is_empty());
        Ok(())
    }

    #[test]
    fn test_training_mode_parsing() -> anyhow::Result<()> {
        assert_eq!(TrainingMode::parse("joint", None)?, TrainingMode::Joint);
        assert_eq!(TrainingMode::parse("router", None)?.name(), "router");
        assert_eq!(
            TrainingMode::parse("specialist", Some("coding/rust"))?,
            TrainingMode::Specialist {
                expert_id: "coding/rust".into()
            }
        );
        // Specialist mode without a target is a configuration error, not a
        // silent fall-back to training everything.
        assert!(TrainingMode::parse("specialist", None).is_err());
        assert!(TrainingMode::parse("nonsense", None).is_err());
        Ok(())
    }

    #[test]
    fn test_forward_specialist_bounds_the_index_by_its_own_box() -> anyhow::Result<()> {
        // Box 0 holds three experts, box 1 only two. Index 2 is valid in box
        // 0 and must be rejected by the layout check for box 1 -- not slip past
        // a check against box 0's width and die on a bare slice index.
        let device = Default::default();
        let layer = MosmeFeedForward::<B>::new(&config(ragged_spec()), &device);
        let (x, _) = inputs(&device);
        let ok = layer.forward_specialist(x.clone(), 0, 2);
        assert_eq!(ok.dims(), [2, 3, 8]);
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            layer.forward_specialist(x.clone(), 1, 2)
        }));
        let message = caught
            .err()
            .and_then(|e| e.downcast::<String>().ok().map(|s| *s))
            .context("an index past box 1 must panic with a message")?;
        assert!(
            message.contains("box 1 holds 2 experts"),
            "the layout check must name the box it checked: {message}"
        );
        Ok(())
    }

    #[test]
    fn test_layout_round_trips_through_the_masks() {
        let device = Default::default();
        let mut spec = ragged_spec();
        spec.boxes[0].experts[2].enabled = false;
        let router = HierarchicalRouter::<B>::new(&config(spec.clone()), &device);

        let layout = router.layout();
        assert_eq!(layout.experts_per_box(), vec![3, 2]);
        assert!(layout.is_enabled(0, 0));
        assert!(!layout.is_enabled(0, 2));
        assert_eq!(layout, spec.layout());
    }

    #[test]
    fn finite_legacy_offsets_keep_sparse_experts_active() -> anyhow::Result<()> {
        let device = Default::default();
        let spec = ragged_spec();
        let mut layer = MosmeFeedForward::<B>::new(&config(spec.clone()), &device);
        let router = &mut layer.router;
        router.box_mask = Some(
            Param::from_tensor(Tensor::from_floats([[-0.001, f32::NEG_INFINITY]], &device))
                .set_require_grad(false),
        );
        router.masks[0] = Param::from_tensor(Tensor::from_floats(
            [[-0.0008, 0.001, f32::NEG_INFINITY]],
            &device,
        ))
        .set_require_grad(false);
        router.box_router.ensure_balance_bias();
        assert_eq!(router.box_enabled(), [true, false]);
        assert_eq!(router.layout().enabled()[0], [true, true, false]);
        // Three router projections, each with a weight and bias.
        assert_eq!(
            layer.trainable(&TrainingMode::Router, &spec)?.len(),
            Some(6)
        );
        let (x, cond) = inputs(&device);
        let dense = layer.forward(x.clone(), cond.clone()).output;
        let sparse = layer.forward_sparse(x.clone(), cond.clone()).output;
        let gathered = layer.forward_token_sparse(x, cond).output;
        assert!(dense.clone().abs().max().into_scalar() > 0.0);
        assert_eq!((dense.clone() - sparse).abs().max().into_scalar(), 0.0);
        assert!((dense - gathered).abs().max().into_scalar() < 1e-5);
        Ok(())
    }

    /// The router as it was before box masking existed: every field of
    /// [`HierarchicalRouter`] but `box_mask`.
    #[derive(Module, Debug)]
    struct LegacyRouter<B: Backend> {
        box_router: TopKRouter<B>,
        expert_routers: Vec<TopKRouter<B>>,
        masks: Vec<Param<Tensor<B, 2>>>,
        top_box: usize,
        top_expert: usize,
        route_on_tokens: bool,
        state_size: usize,
    }

    #[test]
    fn test_a_router_saved_before_box_masks_loads_unchanged() -> anyhow::Result<()> {
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let device = Default::default();
        let cfg = config(ragged_spec());
        let router = HierarchicalRouter::<B>::new(&cfg, &device);
        crate::tensor_ext::force_initialization(&router);
        let legacy = LegacyRouter {
            box_router: router.box_router.clone(),
            expert_routers: router.expert_routers.clone(),
            masks: router.masks.clone(),
            top_box: router.top_box,
            top_expert: router.top_expert,
            route_on_tokens: router.route_on_tokens,
            state_size: router.state_size,
        };
        let dir = std::env::temp_dir().join(format!(
            "mosme-legacy-router-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        crate::checkpoint::save_record::<B, _>(legacy.into_record(), &dir, "router")?;
        let loaded = crate::checkpoint::load(
            HierarchicalRouter::<B>::new(&cfg, &device),
            &dir.join("router.mpk"),
            &device,
        )?;
        assert!(!loaded.has_box_mask(), "an old record has no box mask");
        let (x, cond) = inputs(&device);
        let a = router.route(router.router_input(&x, &cond));
        let b = loaded.route(loaded.router_input(&x, &cond));
        assert_eq!(max_abs(a.composed_flat() - b.composed_flat()), 0.0);
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn test_box_mask_switches_a_box_off_exactly() -> anyhow::Result<()> {
        let device = Default::default();
        let mut spec = ragged_spec();
        let cfg = config(spec.clone());
        let mut router = HierarchicalRouter::<B>::new(&cfg, &device);
        crate::tensor_ext::force_initialization(&router);
        assert!(!router.has_box_mask());
        // All enabled on an unmasked router leaves it unmasked.
        router.set_box_enabled(&[true, true], &device)?;
        assert!(!router.has_box_mask());
        assert!(router.set_box_enabled(&[false, false], &device).is_err());
        assert!(router.set_box_enabled(&[true], &device).is_err());
        router.set_box_enabled(&[true, false], &device)?;
        assert_eq!(router.box_enabled(), [true, false]);
        let (x, cond) = inputs(&device);
        let gates = router.route(router.router_input(&x, &cond));
        assert_eq!(max_abs(gates.box_gates.clone().narrow(1, 1, 1)), 0.0);
        assert_eq!(max_abs(gates.box_probs.clone().narrow(1, 1, 1)), 0.0);
        // A spec-disabled box builds the same mask.
        spec.boxes[1].enabled = false;
        let built = HierarchicalRouter::<B>::new(&config(spec.clone()), &device);
        assert_eq!(built.box_enabled(), [true, false]);
        // The box flag stays out of the serialized box unless it is false.
        let enabled_box = serde_json::to_value(&ragged_spec().boxes[0])?;
        assert!(enabled_box.get("enabled").is_none(), "{enabled_box}");
        let disabled_box = serde_json::to_value(&spec.boxes[1])?;
        assert_eq!(disabled_box["enabled"], serde_json::json!(false));
        Ok(())
    }
    /// The shared expert is a real, live path: with its gate at 1 it changes
    /// the output, and at 0 the site is bit-for-bit the site without it.
    #[test]
    fn the_shared_expert_is_switchable_without_retraining_the_rest() {
        let device = Default::default();
        let spec = ragged_spec();
        let with_shared = MosmeFeedForward::<B>::new(
            &MosmeConfig::new(16, 8, spec.clone()).with_shared_experts(2),
            &device,
        );
        let mut without = with_shared.clone();
        without.without_shared_experts();
        let live = with_shared.forward(
            Tensor::<B, 3>::random([2, 3, 16], Distribution::Normal(0.0, 1.0), &device),
            Tensor::<B, 2>::random([2, 8], Distribution::Normal(0.0, 1.0), &device),
        );
        // The gates start at 1, so the shared path is live from the first step.
        assert_eq!(with_shared.shared_experts().len(), 2);
        assert_eq!(
            with_shared.shared_experts()[0].gate(),
            Some(1.0),
            "a fresh shared expert must be live, not needing to be grown into"
        );
        // Turning the gate off is exact.
        let mut off = with_shared.clone();
        for expert in off.shared_experts_mut() {
            expert.set_gate(0.0);
        }
        let x = Tensor::<B, 3>::random([2, 3, 16], Distribution::Normal(0.0, 1.0), &device);
        let cond = Tensor::<B, 2>::random([2, 8], Distribution::Normal(0.0, 1.0), &device);
        let expected = without.forward(x.clone(), cond.clone()).output;
        let got = off.forward(x.clone(), cond.clone()).output;
        assert_eq!(
            (expected.clone() - got).abs().max().into_scalar(),
            0.0,
            "a zero-gated shared expert must be an exact no-op"
        );
        // The live path is not the routed path: the expert does something.
        assert!(
            (live.output.clone() - expected).abs().max().into_scalar() > 0.0,
            "a gate-1 shared expert must change the site's output"
        );
    }

    /// The sparse forward skips switched-off experts and matches the dense
    /// one exactly, which is what a composition leaving a box out relies on.
    #[test]
    fn the_sparse_forward_matches_the_dense_one_when_a_box_is_disabled() {
        let device = Default::default();
        let mut spec = ragged_spec();
        spec.boxes.push(BoxSpec {
            enabled: false,
            ..BoxSpec::new(
                "field:new",
                "New",
                vec![ExpertSpec::new("field:new/0", "New 0")],
            )
        });
        let layer = MosmeFeedForward::<B>::new(
            &MosmeConfig::new(16, 8, spec).with_shared_experts(1),
            &device,
        );
        let x = Tensor::<B, 3>::random([2, 3, 16], Distribution::Normal(0.0, 1.0), &device);
        let cond = Tensor::<B, 2>::random([2, 8], Distribution::Normal(0.0, 1.0), &device);
        let dense = layer.forward(x.clone(), cond.clone()).output;
        let sparse = layer.forward_sparse(x.clone(), cond.clone()).output;
        assert_eq!((dense - sparse).abs().max().into_scalar(), 0.0);
    }

    #[test]
    fn wave1_certificates_pass() -> anyhow::Result<()> {
        let certs = wave1_certificate_checks()?;
        assert_eq!(certs.len(), 1);
        for cert in certs {
            assert!(
                cert.residual <= cert.tolerance,
                "{}/{}: residual {} exceeds tolerance {}",
                cert.group,
                cert.name,
                cert.residual,
                cert.tolerance
            );
        }
        Ok(())
    }
}
