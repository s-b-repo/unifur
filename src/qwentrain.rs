//! Adapters-only (QLoRA) training engine for the NF4-resident Qwen trunk
//! (Task 3b of the 27B wiring project).
//!
//! The gate this builds toward: the 27B resident (~13 GiB packed), a
//! training step completing end-to-end on CPU, and a bit-identical resume.
//!
//! - **Auto-LoRA**: [`attach_lora`] hangs a zero-init [`LoraAdapter`] on
//!   every NF4-resident projection (full-attn q/k/v/o, MLP gate/up/down,
//!   delta-head qkv/z/b/a/out). Embeddings, `lm_head`, norms, conv and
//!   `dt_bias`/`A_log` stay adapter-free, and
//!   [`freeze_non_adapter_params`] marks every non-adapter parameter
//!   `require_grad(false)`, so the optimizer only ever sees adapter
//!   gradients (burn's `OptimizerAdaptor` creates state per parameter WITH
//!   a gradient -- m/v exist for adapters and nothing else).
//! - **Segment-checkpointed backward**
//!   ([`segmented_next_token_backward`]): one no-grad forward stores the
//!   per-layer boundary activations; each layer then re-runs WITH grad
//!   from its boundary when its backward turn comes, chaining the exact
//!   vector-Jacobian product upstream via `Tensor::grad`. At most one
//!   layer's graph (plus the loss segment's) is alive at a time, which is
//!   what lets a 64-layer trunk train next to 13 GiB of packed weights on
//!   a 46 GB machine. Numerically identical to a one-shot backward
//!   (certified in `verify.rs`).
//! - **Paged AdamW** ([`OptimPager`]): the optimizer record is a
//!   `HashMap<ParamId, _>`, so pages are just partitions of it by decoder
//!   layer; pages serialize/evict between micro-steps and merge back on
//!   their update turn. Resume restores m/v exactly.
//! - **Resume**: content-addressed model record (in NF4 mode the record
//!   holds only the f32 params -- adapters + smalls -- since packed
//!   weights are `#[module(skip)]`; full resume = deterministic
//!   re-quantize from shards, proven in 3a, + this record) plus
//!   [`TrainState`] (optimizer record, EMA shadow, host RNG, counters).

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{ensure, Context, Result};
use burn::module::{list_param_ids, Module, ModuleVisitor, Param, ParamId};
use burn::tensor::activation::log_softmax;
use burn::tensor::{backend::AutodiffBackend, backend::Backend, Int, Tensor};
use burn_optim::{AdamW, AdamWConfig, GradientsParams, Optimizer};
use rand_chacha::ChaCha12Rng;
use serde::{Deserialize, Serialize};

use crate::checkpoint::{self, StateFile, TrainState};
use crate::quality::{global_grad_norm, non_finite_parameters};
use crate::quantize::LoraAdapter;
use crate::qwennet::{QwenDecoderLayer, QwenLinear, QwenLoraConfig, QwenMixer, QwenTrunk};
use crate::schedule::{clip_gradients, Ema, GradientAccumulator, LrSchedule};
use crate::train::step_seed;

fn default_lr() -> f64 {
    1e-4
}

fn default_accumulate() -> usize {
    1
}

/// Training-loop configuration. Every field has a serde default so
/// sidecars written before a field existed still parse.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QwenTrainConfig {
    /// Learning rate (constant schedule; the gate takes single steps).
    #[serde(default = "default_lr")]
    pub lr: f64,
    /// Gradient-clip bound on the ACCUMULATED gradient (train.rs
    /// discipline: clipping each micro-batch separately would bound k
    /// small vectors whose sum can still be large). `None` disables.
    #[serde(default)]
    pub clip_norm: Option<f32>,
    /// Micro-batches averaged per optimizer step (`--accumulate`
    /// semantics: each micro-batch's loss is scaled by `1/k`, the sum is
    /// the gradient of the mean over all `k * batch_size` samples).
    #[serde(default = "default_accumulate")]
    pub accumulate: usize,
    /// Bias-corrected EMA decay over the adapter bank; `None` disables.
    #[serde(default)]
    pub ema_decay: Option<f64>,
    /// Adapter hyperparameters.
    #[serde(default)]
    pub lora: QwenLoraConfig,
    /// Run seed (device RNG is reseeded per micro-step from `(seed,
    /// micro_counter)` via `train::step_seed`, which is what makes a
    /// resumed run bit-identical to an uninterrupted one).
    #[serde(default)]
    pub seed: u64,
    /// AdamW second-moment decay. `None` keeps burn's `AdamWConfig` default
    /// (0.999), which is what every run before this field existed used.
    #[serde(default)]
    pub beta2: Option<f32>,
    /// AdamW decoupled weight decay. `None` keeps burn's `AdamWConfig`
    /// default (1e-4), the legacy value.
    #[serde(default)]
    pub weight_decay: Option<f32>,
    /// Learning-rate schedule over optimizer steps. `None` keeps the legacy
    /// constant [`Self::lr`] at every step; `Some` ignores `lr` and asks the
    /// schedule for the rate at the trainer's optimizer-step counter (which
    /// resume restores, so a resumed schedule continues where it stopped).
    #[serde(default)]
    pub lr_schedule: Option<LrSchedule>,
}

impl Default for QwenTrainConfig {
    fn default() -> Self {
        Self {
            lr: default_lr(),
            clip_norm: Some(1.0),
            accumulate: default_accumulate(),
            ema_decay: Some(0.99),
            lora: QwenLoraConfig::default(),
            seed: 0,
            beta2: None,
            weight_decay: None,
            lr_schedule: None,
        }
    }
}

impl QwenTrainConfig {
    /// Refuse a configuration whose optimizer or schedule fields cannot mean
    /// what they say, naming the field at fault. The legacy fields keep their
    /// historical acceptance (only a non-finite or negative `lr` is new to
    /// refuse, and no run could have trained on one).
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.lr.is_finite() && self.lr >= 0.0,
            "lr ({}) must be finite and non-negative",
            self.lr
        );
        if let Some(beta2) = self.beta2 {
            ensure!(
                beta2.is_finite() && (0.0..1.0).contains(&beta2),
                "beta2 ({beta2}) must lie in [0, 1): at 1 the second moment never forgets"
            );
        }
        if let Some(wd) = self.weight_decay {
            ensure!(
                wd.is_finite() && wd >= 0.0,
                "weight_decay ({wd}) must be finite and non-negative"
            );
        }
        match self.lr_schedule {
            None => {}
            Some(LrSchedule::Constant { lr }) => ensure!(
                lr.is_finite() && lr >= 0.0,
                "lr_schedule constant lr ({lr}) must be finite and non-negative"
            ),
            Some(LrSchedule::WarmupConstant { peak, .. }) => ensure!(
                peak.is_finite() && peak >= 0.0,
                "lr_schedule warmup peak ({peak}) must be finite and non-negative"
            ),
            Some(LrSchedule::WarmupCosine {
                peak,
                min_lr,
                total_steps,
                ..
            }) => {
                ensure!(
                    peak.is_finite() && peak >= 0.0,
                    "lr_schedule cosine peak ({peak}) must be finite and non-negative"
                );
                ensure!(
                    min_lr.is_finite() && (0.0..=peak).contains(&min_lr),
                    "lr_schedule cosine min_lr ({min_lr}) must lie in [0, peak = {peak}]"
                );
                ensure!(
                    total_steps >= 1,
                    "lr_schedule cosine total_steps must be at least 1, got {total_steps}"
                );
            }
        }
        Ok(())
    }

    /// The learning rate of optimizer step `step`: the schedule's when one
    /// is set, else the constant `lr` (bit-identical to the legacy path).
    pub fn lr_at(&self, step: usize) -> f64 {
        match self.lr_schedule {
            Some(schedule) => schedule.at(step),
            None => self.lr,
        }
    }

    /// The AdamW configuration these fields describe. With `beta2` and
    /// `weight_decay` unset this is exactly `AdamWConfig::new()`, the
    /// optimizer every earlier run and checkpoint used.
    pub fn adamw(&self) -> AdamWConfig {
        let mut adamw = AdamWConfig::new();
        if let Some(beta2) = self.beta2 {
            adamw = adamw.with_beta_2(beta2);
        }
        if let Some(wd) = self.weight_decay {
            adamw = adamw.with_weight_decay(wd);
        }
        adamw
    }

    /// A fresh optimizer built from [`Self::adamw`].
    pub fn optimizer<B: AutodiffBackend>(&self) -> QwenOptim<B> {
        self.adamw().init()
    }
}

/// The adapter slots of one decoder layer, in a documented order: mixer
/// slots first (delta head: qkv, z, b, a, out; full attention: q, k, v,
/// o), then MLP (gate, up, down). Every slot carries an adapter after
/// [`attach_lora`].
fn layer_adapter_slots<B: Backend>(layer: &QwenDecoderLayer<B>) -> Vec<&QwenLinear<B>> {
    let mut slots: Vec<&QwenLinear<B>> = match &layer.mixer {
        QwenMixer::Linear(head) => {
            vec![
                &head.in_proj_qkv,
                &head.in_proj_z,
                &head.in_proj_b,
                &head.in_proj_a,
                &head.out_proj,
            ]
        }
        QwenMixer::Full(attn) => vec![&attn.q_proj, &attn.k_proj, &attn.v_proj, &attn.o_proj],
    };
    slots.extend([
        &layer.mlp.gate_proj,
        &layer.mlp.up_proj,
        &layer.mlp.down_proj,
    ]);
    slots
}

fn layer_adapter_slots_mut<B: Backend>(layer: &mut QwenDecoderLayer<B>) -> Vec<&mut QwenLinear<B>> {
    let mut slots: Vec<&mut QwenLinear<B>> = match &mut layer.mixer {
        QwenMixer::Linear(head) => {
            let head = head.as_mut();
            vec![
                &mut head.in_proj_qkv,
                &mut head.in_proj_z,
                &mut head.in_proj_b,
                &mut head.in_proj_a,
                &mut head.out_proj,
            ]
        }
        QwenMixer::Full(attn) => {
            let attn = attn.as_mut();
            vec![
                &mut attn.q_proj,
                &mut attn.k_proj,
                &mut attn.v_proj,
                &mut attn.o_proj,
            ]
        }
    };
    slots.extend([
        &mut layer.mlp.gate_proj,
        &mut layer.mlp.up_proj,
        &mut layer.mlp.down_proj,
    ]);
    slots
}

/// Attach a fresh zero-init adapter to every NF4-resident projection of
/// the trunk (the placement list in the module docs). Returns the number
/// of adapters attached. Attaching is an EXACT no-op on the trunk's
/// function (B = 0), pinned by test.
pub fn attach_lora<B: Backend>(
    trunk: &mut QwenTrunk<B>,
    config: &QwenLoraConfig,
    device: &B::Device,
) -> Result<usize> {
    let mut attached = 0;
    for layer in &mut trunk.layers {
        for slot in layer_adapter_slots_mut(layer) {
            // Force any lazy parameter before cloning (AGENTS.md). Cloning the
            // slot is O(1): the NF4 base is `Arc`-backed and any `Param` it
            // holds is a shared tensor handle. Unlike swapping a throwaway
            // 1x1 `Linear` in, a failed attach leaves the slot holding its
            // original projection rather than a placeholder.
            crate::tensor_ext::force_initialization(slot);
            *slot = slot.clone().with_lora(config, device)?;
            attached += 1;
        }
    }
    Ok(attached)
}

/// Mark one parameter tensor frozen (`require_grad(false)`), preserving
/// its `ParamId` so records and optimizer state keep matching.
fn freeze_param<B: AutodiffBackend, const D: usize>(param: &mut Param<Tensor<B, D>>) {
    *param = Param::initialized(param.id, param.val().set_require_grad(false));
}

/// Freeze a `QwenLinear` slot's own parameters (never the adapter's),
/// returning how many tensors it froze.
fn freeze_slot<B: AutodiffBackend>(slot: &mut QwenLinear<B>) -> usize {
    match slot {
        QwenLinear::F32(linear) => {
            freeze_param(&mut linear.weight);
            match linear.bias.as_mut() {
                Some(bias) => {
                    freeze_param(bias);
                    2
                }
                None => 1,
            }
        }
        QwenLinear::Nf4(linear) => match linear.bias.as_mut() {
            Some(bias) => {
                freeze_param(bias);
                1
            }
            None => 0,
        },
        QwenLinear::Qlora(linear) => match linear.base.bias.as_mut() {
            Some(bias) => {
                freeze_param(bias);
                1
            }
            None => 0,
        },
    }
}

/// Freeze EVERY non-adapter parameter of the trunk: norms, conv,
/// `dt_bias`/`A_log`, and any f32 weights (embeddings, `lm_head`, and the
/// whole trunk in f32 test configurations). Returns the number of frozen
/// tensors. Idempotent; call again after `checkpoint::load` (a record load
/// re-marks parameters trainable).
pub fn freeze_non_adapter_params<B: AutodiffBackend>(trunk: &mut QwenTrunk<B>) -> usize {
    let mut frozen = 0;
    macro_rules! freeze {
        ($param:expr) => {{
            freeze_param(&mut $param);
            frozen += 1;
        }};
    }
    // Only the f32 embedding needs freezing. An NF4-resident embedding holds no
    // `Param` at all -- `packed`, `n_embedding` and `d_model` are all
    // `#[module(skip)]` -- so there is nothing to mark and no shadow copy that
    // could quietly start drawing gradients.
    let mut trunk = trunk;
    {
        let trunk = &mut trunk;
        if let crate::qwennet::QwenEmbed::F32(embedding) = &mut trunk.embed_tokens {
            freeze!(embedding.weight);
        }
        frozen += freeze_slot(&mut trunk.lm_head);
        freeze!(trunk.final_norm.weight);
        for layer in &mut trunk.layers {
            freeze!(layer.input_norm.weight);
            freeze!(layer.post_norm.weight);
            match &mut layer.mixer {
                QwenMixer::Linear(head) => {
                    freeze!(head.conv_weight);
                    freeze!(head.dt_bias);
                    freeze!(head.a_log);
                    freeze!(head.norm.weight);
                    for slot in layer_adapter_slots_mut_head(head) {
                        frozen += freeze_slot(slot);
                    }
                }
                QwenMixer::Full(attn) => {
                    let attn = attn.as_mut();
                    freeze!(attn.q_norm.weight);
                    freeze!(attn.k_norm.weight);
                    for slot in [
                        &mut attn.q_proj,
                        &mut attn.k_proj,
                        &mut attn.v_proj,
                        &mut attn.o_proj,
                    ] {
                        frozen += freeze_slot(slot);
                    }
                }
            }
            for slot in [
                &mut layer.mlp.gate_proj,
                &mut layer.mlp.up_proj,
                &mut layer.mlp.down_proj,
            ] {
                frozen += freeze_slot(slot);
            }
        }
    }
    frozen
}

fn layer_adapter_slots_mut_head<B: Backend>(
    head: &mut crate::qwennet::GatedDeltaHead<B>,
) -> Vec<&mut QwenLinear<B>> {
    vec![
        &mut head.in_proj_qkv,
        &mut head.in_proj_z,
        &mut head.in_proj_b,
        &mut head.in_proj_a,
        &mut head.out_proj,
    ]
}

/// Every adapter parameter id of the trunk, in layer/slot order.
pub fn adapter_param_ids<B: Backend>(trunk: &QwenTrunk<B>) -> Result<Vec<ParamId>> {
    let mut ids = Vec::new();
    for layer in &trunk.layers {
        for slot in layer_adapter_slots(layer) {
            match slot {
                QwenLinear::Qlora(linear) => ids.extend(list_param_ids::<_, B>(&linear.adapter)),
                other => anyhow::bail!(
                    "projection slot {other:?} has no adapter; call attach_lora first"
                ),
            }
        }
    }
    Ok(ids)
}

/// Trainable value count (sum of `rank * (in + out)` over adapters).
pub fn trainable_param_count<B: Backend>(trunk: &QwenTrunk<B>) -> Result<usize> {
    let mut total = 0;
    for layer in &trunk.layers {
        for slot in layer_adapter_slots(layer) {
            match slot {
                QwenLinear::Qlora(linear) => {
                    total += linear.adapter.rank()
                        * (linear.adapter.in_features() + linear.adapter.out_features());
                }
                other => anyhow::bail!(
                    "projection slot {other:?} has no adapter; call attach_lora first"
                ),
            }
        }
    }
    Ok(total)
}

/// The trunk's adapters as a standalone module (the EMA shadow's target:
/// a full-trunk shadow would clone the 13 GiB of packed weights, so the
/// shadow tracks the adapter bank only). Cloning the bank shares `ParamId`s
/// and tensors with the trunk's adapters, so an optimizer step on the
/// trunk followed by [`QwenAdapterBank::from_trunk`] re-syncs it.
#[derive(Module, Debug)]
pub struct QwenAdapterBank<B: Backend> {
    pub layers: Vec<QwenLayerAdapters<B>>,
}

/// One decoder layer's adapters, in the order `layer_adapter_slots` yields them.
#[derive(Module, Debug)]
pub struct QwenLayerAdapters<B: Backend> {
    pub slots: Vec<LoraAdapter<B>>,
}

impl<B: Backend> QwenAdapterBank<B> {
    pub fn from_trunk(trunk: &QwenTrunk<B>) -> Result<Self> {
        let mut layers = Vec::with_capacity(trunk.layers.len());
        for layer in &trunk.layers {
            let mut slots = Vec::new();
            for slot in layer_adapter_slots(layer) {
                match slot {
                    QwenLinear::Qlora(linear) => slots.push(linear.adapter.clone()),
                    other => anyhow::bail!(
                        "projection slot {other:?} has no adapter; call attach_lora first"
                    ),
                }
            }
            layers.push(QwenLayerAdapters { slots });
        }
        Ok(Self { layers })
    }
}

/// Merge `from` into `into`, parameter by parameter (schedule.rs's
/// SumVisitor pattern: a visitor because the rank differs per parameter
/// and only the module traversal knows it).
///
/// Only parameters of `scope` are visited, so `from` must hold gradients
/// for `scope`'s parameters alone (anything else stays in `from` and is
/// dropped). The segmented backward passes the one decoder layer whose
/// segment produced `from`: visiting the whole trunk per layer made the
/// backward `O(L^2)` in parameter visits (4096 trunk-wide visits per step
/// on a 64-layer trunk instead of 64 layer-wide ones), certified equal by
/// `qwentrain/merge_gradients_single_layer_matches_full`.
fn merge_gradients<B: AutodiffBackend<FloatElem = f32>, M: Module<B>>(
    into: GradientsParams,
    from: GradientsParams,
    scope: &M,
) -> GradientsParams {
    struct SumVisitor<'a, B: AutodiffBackend> {
        into: &'a mut GradientsParams,
        from: GradientsParams,
        _backend: std::marker::PhantomData<B>,
    }
    impl<B: AutodiffBackend<FloatElem = f32>> ModuleVisitor<B> for SumVisitor<'_, B> {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<B, D>>) {
            let Some(addend) = self.from.remove::<B::InnerBackend, D>(param.id) else {
                return;
            };
            let total = match self.into.remove::<B::InnerBackend, D>(param.id) {
                Some(existing) => existing + addend,
                None => addend,
            };
            self.into.register::<B::InnerBackend, D>(param.id, total);
        }
    }
    let mut into = into;
    scope.visit(&mut SumVisitor {
        into: &mut into,
        from,
        _backend: std::marker::PhantomData,
    });
    into
}

/// Next-token cross-entropy on the trunk's logits (gathered log-softmax over
/// positions `0..n-1` against tokens `1..n`). Token ids are `i64` Int
/// tensors throughout: the 248320-entry vocab never touches the crate's
/// u16-based helpers.
///
/// The last position predicts nothing, so its hidden row is dropped BEFORE
/// `lm_head`: the head runs on `[b, n - 1, d]` and never materializes the
/// wasted `[b, 1, vocab]` slice (certified against the full-logits form by
/// `qwentrain/lm_head_sliced_loss_and_grad_exact`).
pub fn next_token_loss<B: AutodiffBackend<FloatElem = f32>>(
    trunk: &QwenTrunk<B>,
    tokens: Tensor<B, 2, Int>,
) -> Tensor<B, 1> {
    let n = tokens.dims()[1];
    let hidden = trunk.forward_hidden(tokens.clone());
    sliced_next_token_nll(trunk, hidden, tokens, n)
}

/// Mean next-token NLL from the final-normed `hidden [b, n, d]`: `lm_head`
/// on positions `0..n-1` only, gathered against tokens `1..n`.
fn sliced_next_token_nll<B: AutodiffBackend<FloatElem = f32>>(
    trunk: &QwenTrunk<B>,
    hidden: Tensor<B, 3>,
    tokens: Tensor<B, 2, Int>,
    n: usize,
) -> Tensor<B, 1> {
    let b = tokens.dims()[0];
    let logits = trunk.logits_from_hidden(hidden.narrow(1, 0, n - 1));
    let vocab = logits.dims()[2];
    let flat = logits.reshape([b * (n - 1), vocab]);
    let targets = tokens.narrow(1, 1, n - 1).reshape([b * (n - 1), 1]);
    -log_softmax(flat, 1).gather(1, targets).mean()
}

/// Which module the segmented backward visits to collect and merge each
/// layer segment's gradients. [`MergeScope::Layer`] is the production path;
/// [`MergeScope::Trunk`] is the historical whole-trunk visit, kept as the
/// certificate's reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MergeScope {
    Layer,
    Trunk,
}

/// The segment-checkpointed backward (see module docs). Returns the
/// (unscaled) loss value and the adapter gradients of the loss scaled by
/// `loss_scale` (the gradient accumulator's `1/k`).
///
/// The chain is exact, not approximate: the loss segment's backward gives
/// `dL/d(hidden)`; each layer then minimizes `(layer_output * upstream).
/// sum()`, whose backward is the vector-Jacobian product `J^T upstream`
/// through exactly the same ops a one-shot backward would visit, in the
/// same order -- so the gradients are bit-identical to one-shot
/// (certified).
pub fn segmented_next_token_backward<B: AutodiffBackend<FloatElem = f32>>(
    trunk: &QwenTrunk<B>,
    tokens: Tensor<B, 2, Int>,
    loss_scale: f64,
) -> Result<(f32, GradientsParams)> {
    segmented_backward_scoped(trunk, tokens, loss_scale, MergeScope::Layer)
}

fn segmented_backward_scoped<B: AutodiffBackend<FloatElem = f32>>(
    trunk: &QwenTrunk<B>,
    tokens: Tensor<B, 2, Int>,
    loss_scale: f64,
    scope: MergeScope,
) -> Result<(f32, GradientsParams)> {
    let n = tokens.dims()[1];
    ensure!(n >= 2, "next-token loss needs at least two positions");

    // ---- no-grad forward, storing each layer's input boundary ----
    let mut boundaries: Vec<Tensor<B, 3>> = Vec::with_capacity(trunk.layers.len());
    let mut x = trunk.embed_tokens.forward(tokens.clone()).detach();
    for layer in &trunk.layers {
        boundaries.push(x.clone());
        x = layer.forward(x).detach();
    }

    // ---- loss segment: final norm + lm_head + CE, with grad ----
    let final_input = x.require_grad();
    let hidden = trunk.final_norm.forward(final_input.clone());
    let nll = sliced_next_token_nll(trunk, hidden, tokens, n);
    let loss_value = nll.clone().into_scalar();
    let scaled = if (loss_scale - 1.0).abs() > f64::EPSILON {
        nll.mul_scalar(loss_scale)
    } else {
        nll
    };
    let mut grads = scaled.backward();
    let mut upstream = final_input
        .grad_remove(&mut grads)
        .context("final hidden boundary produced no gradient")?;
    let mut merged = GradientsParams::from_grads(grads, trunk);

    // ---- per-layer segments, last to first ----
    for (idx, layer) in trunk.layers.iter().enumerate().rev() {
        let input = boundaries[idx].clone().require_grad();
        let out = layer.forward(input.clone());
        let pseudo = (out * Tensor::<B, 3>::from_inner(upstream)).sum();
        let mut grads = pseudo.backward();
        upstream = input
            .grad_remove(&mut grads)
            .with_context(|| format!("layer {idx} boundary produced no gradient"))?;
        // Only this layer's parameters can carry a gradient here: the
        // segment's graph starts at a fresh leaf boundary, so collecting and
        // merging over `layer` alone is complete and keeps the loop O(L).
        merged = match scope {
            MergeScope::Layer => {
                let segment = GradientsParams::from_grads(grads, layer);
                merge_gradients(merged, segment, layer)
            }
            MergeScope::Trunk => {
                let segment = GradientsParams::from_grads(grads, trunk);
                merge_gradients(merged, segment, trunk)
            }
        };
    }
    Ok((loss_value, merged))
}

/// AdamW over the trunk (state exists only for grad-bearing -- i.e.
/// adapter -- parameters, burn's `OptimizerAdaptor` creates it lazily).
pub type QwenOptim<B> = burn_optim::adaptor::OptimizerAdaptor<AdamW, QwenTrunk<B>, B>;
/// The optimizer record: one entry per state-holding parameter.
pub type QwenOptimRecord<B> = <QwenOptim<B> as Optimizer<QwenTrunk<B>, B>>::Record;

/// Paged optimizer state: the optimizer record is a `HashMap<ParamId, _>`,
/// so a page is just the subset of entries belonging to one decoder
/// layer's adapters. Pages may be serialized/evicted between micro-steps
/// and merged back on their update turn; m/v restore exactly.
#[derive(Debug, Clone)]
pub struct OptimPager {
    page_of: HashMap<ParamId, usize>,
    trainable_values: usize,
    pub pages: usize,
}

impl OptimPager {
    /// One page per decoder layer, holding that layer's adapter params.
    pub fn for_trunk<B: Backend>(trunk: &QwenTrunk<B>) -> Result<Self> {
        let mut page_of = HashMap::new();
        let mut trainable_values = 0;
        for (idx, layer) in trunk.layers.iter().enumerate() {
            for slot in layer_adapter_slots(layer) {
                match slot {
                    QwenLinear::Qlora(linear) => {
                        for id in list_param_ids::<_, B>(&linear.adapter) {
                            page_of.insert(id, idx);
                        }
                        trainable_values += linear.adapter.rank()
                            * (linear.adapter.in_features() + linear.adapter.out_features());
                    }
                    other => anyhow::bail!(
                        "projection slot {other:?} has no adapter; call attach_lora first"
                    ),
                }
            }
        }
        Ok(Self {
            page_of,
            trainable_values,
            pages: trunk.layers.len(),
        })
    }

    pub fn page_of(&self, id: ParamId) -> Option<usize> {
        self.page_of.get(&id).copied()
    }

    pub fn trainable_values(&self) -> usize {
        self.trainable_values
    }

    /// Resident optimizer bytes: m and v, f32 each, per trainable value.
    pub fn resident_bytes(&self) -> usize {
        8 * self.trainable_values
    }

    /// Partition an optimizer record into per-page records.
    ///
    /// Note the map type: `OptimizerAdaptor`'s record is a `hashbrown::HashMap`,
    /// which is the only `HashMap` that implements burn's `Record`. A pager
    /// over `std::collections::HashMap` looks equivalent and then cannot be
    /// serialized at all, which is the trap this signature avoids by being
    /// generic in the record type itself rather than naming a map.
    pub fn split<R, P>(&self, record: P) -> Vec<P>
    where
        P: IntoIterator<Item = (ParamId, R)> + Default + Extend<(ParamId, R)>,
    {
        let mut pages: Vec<P> = (0..self.pages).map(|_| P::default()).collect();
        for (id, entry) in record {
            if let Some(page) = self.page_of(id) {
                pages[page].extend(std::iter::once((id, entry)));
            }
        }
        pages
    }

    /// Merge per-page records back into one optimizer record.
    pub fn merge<R, P>(&self, pages: Vec<P>) -> P
    where
        P: IntoIterator<Item = (ParamId, R)> + Default + Extend<(ParamId, R)>,
    {
        let mut merged = P::default();
        for page in pages {
            merged.extend(page);
        }
        merged
    }
}

/// What one `train_step` call did.
#[derive(Debug, Clone)]
pub struct QwenStepReport {
    /// Mean next-token loss of the micro-batch (unscaled).
    pub loss: f32,
    /// Global grad norm over the accumulated gradient (`NaN` when the
    /// cycle is still filling and no step was taken).
    pub grad_norm: f32,
    /// The accumulated gradient was rescaled by the clipping bound.
    pub clipped: bool,
    /// Whether an optimizer step happened (the cycle completed).
    pub stepped: bool,
}

/// Training state persisted beyond the weights (TrainState extras).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct QwenTrainExtras {
    #[serde(default)]
    pub micro_counter: usize,
    #[serde(default)]
    pub tokens_seen: usize,
    #[serde(default)]
    pub loss_sum: f64,
    #[serde(default)]
    pub ema_updates: Option<usize>,
    #[serde(default)]
    pub trainable_values: usize,
    #[serde(default)]
    pub lora: QwenLoraConfig,
}

/// The adapters-only trainer: trunk, optimizer, adapter bank (EMA
/// target), pager and counters.
///
/// No `Debug`: `OptimizerAdaptor` holds burn `AdamW` state, which carries no
/// `Debug`, and hand-writing one that skipped the optimizer would print a
/// trainer that looks complete while omitting the field a divergence check
/// most wants to see. The per-step [`QwenStepReport`] is the printable summary.
pub struct QwenTrainer<B: AutodiffBackend> {
    pub trunk: QwenTrunk<B>,
    pub optim: QwenOptim<B>,
    pub bank: QwenAdapterBank<B>,
    pub ema: Option<Ema<QwenAdapterBank<B>>>,
    pub pager: OptimPager,
    pub config: QwenTrainConfig,
    pub device: B::Device,
    pub step: usize,
    pub micro_counter: usize,
    pub tokens_seen: usize,
    pub loss_sum: f64,
    accumulator: GradientAccumulator,
}

impl<B: AutodiffBackend<FloatElem = f32>> QwenTrainer<B> {
    /// Attach adapters, freeze everything else, and build the optimizer,
    /// bank, EMA and pager.
    pub fn new(
        mut trunk: QwenTrunk<B>,
        config: QwenTrainConfig,
        device: &B::Device,
    ) -> Result<Self> {
        config.validate()?;
        attach_lora(&mut trunk, &config.lora, device)?;
        freeze_non_adapter_params(&mut trunk);
        let bank = QwenAdapterBank::from_trunk(&trunk)?;
        let pager = OptimPager::for_trunk(&trunk)?;
        let optim = config.optimizer::<B>();
        let ema = config.ema_decay.map(|decay| Ema::new(&bank, decay));
        Ok(Self {
            trunk,
            optim,
            bank,
            ema,
            pager,
            accumulator: GradientAccumulator::new(config.accumulate),
            config,
            device: device.clone(),
            step: 0,
            micro_counter: 0,
            tokens_seen: 0,
            loss_sum: 0.0,
        })
    }

    /// One micro-batch: segmented backward, fold into the accumulation
    /// cycle; on cycle completion clip the SUM, step AdamW, re-sync the
    /// bank and update the EMA (train.rs semantics throughout).
    pub fn train_step(&mut self, tokens: Tensor<B, 2, Int>) -> Result<QwenStepReport> {
        <B as Backend>::seed(
            &self.device,
            step_seed(self.config.seed, self.micro_counter),
        );
        let scale = self.accumulator.loss_scale();
        let tokens_count = tokens.dims()[0] * tokens.dims()[1];
        let (loss, grads) = segmented_next_token_backward(&self.trunk, tokens, scale)?;
        self.micro_counter += 1;
        self.tokens_seen += tokens_count;
        self.loss_sum += f64::from(loss);
        let cycle = self.accumulator.fold(grads, &self.trunk);
        let Some(mut summed) = cycle.into_gradients() else {
            return Ok(QwenStepReport {
                loss,
                grad_norm: f32::NAN,
                clipped: false,
                stepped: false,
            });
        };

        let total_norm = global_grad_norm(&self.trunk, &summed);
        let mut clipped = false;
        if let Some(max_norm) = self.config.clip_norm {
            let scale = clip_gradients(&mut summed, &self.trunk, total_norm, max_norm);
            clipped = scale < 1.0;
        }
        let lr = self.config.lr_at(self.step);
        // O(1): the packed NF4 bases are `Arc`-shared, so this clone copies
        // handles, not the resident weights.
        self.trunk = self.optim.step(lr, self.trunk.clone(), summed);
        self.bank = QwenAdapterBank::from_trunk(&self.trunk)?;
        if let Some(ema) = self.ema.as_mut() {
            ema.update::<B>(&self.bank);
        }
        // A NaN that reaches the adapters poisons every later step; that is
        // fatal, not skippable (train.rs's parameters_finite discipline).
        let bad = non_finite_parameters(&self.bank);
        ensure!(
            bad == 0,
            "step {}: {bad} adapter parameter tensor(s) went non-finite after the optimizer step \
             (grad norm {total_norm:.3e}); the run cannot continue",
            self.step
        );
        self.step += 1;
        Ok(QwenStepReport {
            loss,
            grad_norm: total_norm,
            clipped,
            stepped: true,
        })
    }

    /// Evict the optimizer state to per-page records (between micro-steps
    /// the m/v pages need not be resident). Returns the page files for
    /// [`Self::restore_optimizer_pages`]; the in-memory optimizer restarts
    /// empty.
    pub fn evict_optimizer_pages(&mut self, dir: &Path) -> Result<Vec<(usize, StateFile)>> {
        let record = self.optim.to_record();
        let held = record.len();
        let pages = self.pager.split(record);
        // `split` keeps only entries whose parameter belongs to a page; any
        // other optimizer state (a non-adapter parameter that somehow drew a
        // gradient) would be discarded by the fresh optimizer below and the
        // next step would restart its m/v from zero without a word. Refuse
        // before anything is dropped -- the in-memory optimizer is untouched.
        let paged: usize = pages.iter().map(|page| page.len()).sum();
        ensure!(
            paged == held,
            "optimizer holds state for {held} parameters but only {paged} belong to an adapter \
             page; evicting would silently discard {} of them",
            held - paged.min(held)
        );
        let mut files = Vec::new();
        for (page, record) in pages.into_iter().enumerate() {
            if record.is_empty() {
                continue;
            }
            let file =
                checkpoint::save_record::<B, _>(record, dir, &format!("qwen-optim-page-{page}"))?;
            files.push((page, file));
        }
        self.optim = self.config.optimizer::<B>();
        Ok(files)
    }

    /// Merge previously evicted pages back into the optimizer. m/v restore
    /// exactly (records are full-precision).
    pub fn restore_optimizer_pages(
        &mut self,
        dir: &Path,
        pages: &[(usize, StateFile)],
    ) -> Result<()> {
        let mut merged = QwenOptimRecord::<B>::default();
        for (_page, file) in pages {
            let record: QwenOptimRecord<B> = checkpoint::load_record(dir, file, &self.device)?;
            merged.extend(record);
        }
        self.optim = self.config.optimizer::<B>().load_record(merged);
        Ok(())
    }

    /// Content-addressed checkpoint + `TrainState` sidecar (mirrors the lm
    /// flow): model record, optimizer record, EMA shadow, host RNG,
    /// counters. Resume at an accumulation-cycle boundary (a run ending
    /// mid-cycle discards the pending micro-batches, same as train.rs).
    pub fn save_checkpoint(&self, dir: &Path, rng: &ChaCha12Rng) -> Result<PathBuf> {
        checkpoint::save_training_checkpoint(&self.trunk, dir, "qwen", |model_file, state_dir| {
            let optimizer = Some(checkpoint::save_record::<B, _>(
                self.optim.to_record(),
                state_dir,
                "optimizer",
            )?);
            let ema_file = self
                .ema
                .as_ref()
                .map(|e| {
                    checkpoint::save_record::<B, _>(
                        e.shadow().clone().into_record(),
                        state_dir,
                        "ema",
                    )
                })
                .transpose()?;
            let extras = QwenTrainExtras {
                micro_counter: self.micro_counter,
                tokens_seen: self.tokens_seen,
                loss_sum: self.loss_sum,
                ema_updates: self.ema.as_ref().map(Ema::updates),
                trainable_values: self.pager.trainable_values(),
                lora: self.config.lora,
            };
            Ok(TrainState {
                format_version: checkpoint::STATE_FORMAT_VERSION,
                kind: "qwen".into(),
                step: self.step,
                seed: self.config.seed,
                host_rng: serde_json::to_value(rng).context("serialize host RNG")?,
                config: serde_json::to_value(&self.config).context("serialize training config")?,
                build: checkpoint::BuildInfo::current(),
                datasets: Vec::new(),
                model: model_file,
                optimizer,
                ema: ema_file,
                head: None,
                head_optimizer: None,
                extras: serde_json::to_value(&extras).context("serialize training extras")?,
                saved_unix_secs: checkpoint::unix_now(),
            })
        })
    }

    /// Resume from a checkpoint: the caller supplies a FRESH trunk (in NF4
    /// mode: re-quantized from the shards, deterministic); this attaches
    /// adapters, loads the model record over them (values AND `ParamId`s
    /// restore, so the optimizer record matches), re-freezes, and restores
    /// the optimizer, EMA, host RNG and counters exactly.
    pub fn resume(
        model_path: &Path,
        mut trunk: QwenTrunk<B>,
        config: QwenTrainConfig,
        device: &B::Device,
    ) -> Result<(Self, ChaCha12Rng)> {
        config.validate()?;
        let state = TrainState::for_model(model_path)?
            .with_context(|| format!("no training state next to {}", model_path.display()))?;
        ensure!(
            state.kind == "qwen",
            "training state is for {:?}, not \"qwen\"",
            state.kind
        );
        let state_dir = TrainState::dir_for(model_path);
        state.verify_files(&state_dir)?;
        let extras: QwenTrainExtras =
            serde_json::from_value(state.extras.clone()).context("parse qwen training extras")?;
        // The adapter scaling `alpha / rank` is not a parameter, so the model
        // record does not carry it: resuming with a different LoRA config
        // would load the saved factors under the caller's scaling (or, for a
        // different rank, factors whose shape disagrees with the `rank` the
        // config claims) and continue a different run under the old name.
        ensure!(
            extras.lora == config.lora,
            "checkpoint was trained with LoRA {:?}, resume asks for {:?}",
            extras.lora,
            config.lora
        );

        attach_lora(&mut trunk, &config.lora, device)?;
        trunk = checkpoint::load(trunk, model_path, device)?;
        freeze_non_adapter_params(&mut trunk);
        let bank = QwenAdapterBank::from_trunk(&trunk)?;
        let pager = OptimPager::for_trunk(&trunk)?;
        let mut optim = config.optimizer::<B>();
        if let Some(file) = &state.optimizer {
            let record = checkpoint::load_record(&state_dir, file, device)?;
            optim = optim.load_record(record);
        }
        let ema = match (config.ema_decay, &state.ema) {
            (Some(decay), Some(file)) => {
                let shadow = bank
                    .clone()
                    .load_record(checkpoint::load_record(&state_dir, file, device)?);
                Some(Ema::from_parts(
                    shadow,
                    decay,
                    extras.ema_updates.unwrap_or(0),
                ))
            }
            (Some(decay), None) => Some(Ema::new(&bank, decay)),
            (None, _) => None,
        };
        let rng: ChaCha12Rng =
            serde_json::from_value(state.host_rng.clone()).context("restore host RNG")?;
        let trainer = Self {
            trunk,
            optim,
            bank,
            ema,
            pager,
            accumulator: GradientAccumulator::new(config.accumulate),
            config,
            device: device.clone(),
            step: state.step,
            micro_counter: extras.micro_counter,
            tokens_seen: extras.tokens_seen,
            loss_sum: extras.loss_sum,
        };
        Ok((trainer, rng))
    }
}

/// Wave 1 numerical certificates for this module:
///
/// - `qwentrain/merge_gradients_single_layer_matches_full` (tolerance `0.0`):
///   per-layer gradient collection and merging inside
///   [`segmented_next_token_backward`] is bit-identical to the historical
///   whole-trunk visit while visiting each layer's parameters once per step
///   instead of `L` times;
/// - `qwentrain/lm_head_sliced_loss_and_grad_exact` (tolerance `1e-5`):
///   dropping the unused final position before `lm_head` in
///   [`next_token_loss`] reproduces the full-logits loss and every adapter
///   gradient.
pub fn wave1_certificate_checks() -> Result<Vec<crate::verify::Certificate>> {
    use crate::qwen::QwenArchDims;
    use crate::qwennet::QwenTrunkConfig;
    use crate::tensor_ext::force_initialization;
    use burn_autodiff::Autodiff;
    use burn_ndarray::NdArray;

    type CertB = Autodiff<NdArray<f32>>;

    let build = |seed: u64| -> Result<(QwenTrunk<CertB>, Tensor<CertB, 2, Int>)> {
        let device = Default::default();
        <CertB as Backend>::seed(&device, seed);
        let dims = QwenArchDims {
            num_layers: 5,
            hidden_size: 64,
            intermediate_size: 96,
            vocab_size: 128,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 16,
            linear_k_groups: 2,
            linear_v_heads: 4,
            linear_head_dim: 16,
            conv_kernel: 4,
            full_attention_interval: 4,
            attn_output_gate: true,
        };
        let mut trunk = QwenTrunk::<CertB>::new(
            QwenTrunkConfig {
                dims,
                num_layers: None,
                rope_base: 10_000_000.0,
                eps: 1e-6,
            },
            &device,
        );
        trunk.to_nf4()?;
        force_initialization(&trunk);
        attach_lora(
            &mut trunk,
            &QwenLoraConfig {
                rank: 4,
                alpha: 4.0,
            },
            &device,
        )?;
        freeze_non_adapter_params(&mut trunk);
        let tokens = Tensor::<CertB, 1, Int>::from_ints(
            [3i64, 17, 42, 7, 105, 61, 11, 29, 88, 5, 73, 19].as_slice(),
            &device,
        )
        .reshape([2, 6]);
        Ok((trunk, tokens))
    };

    let grad_gap = |trunk: &QwenTrunk<CertB>, a: &GradientsParams, b: &GradientsParams| -> f64 {
        struct Diff<'a> {
            a: &'a GradientsParams,
            b: &'a GradientsParams,
            compared: usize,
            mismatched: usize,
            worst: f64,
        }
        impl ModuleVisitor<CertB> for Diff<'_> {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<CertB, D>>) {
                match (
                    self.a.get::<NdArray<f32>, D>(param.id),
                    self.b.get::<NdArray<f32>, D>(param.id),
                ) {
                    (Some(ga), Some(gb)) => {
                        self.compared += 1;
                        let diff = f64::from((ga - gb).abs().max().into_scalar());
                        self.worst = if self.worst.is_nan() || diff.is_nan() {
                            f64::NAN
                        } else {
                            self.worst.max(diff)
                        };
                    }
                    (None, None) => {}
                    _ => self.mismatched += 1,
                }
            }
        }
        let mut diff = Diff {
            a,
            b,
            compared: 0,
            mismatched: 0,
            worst: 0.0,
        };
        trunk.visit(&mut diff);
        if diff.compared == 0 || diff.mismatched != 0 {
            f64::INFINITY
        } else {
            diff.worst
        }
    };

    // 1. Single-layer merge_gradients matches whole-trunk visit bit-for-bit.
    let (trunk, tokens) = build(0x5EED_0001)?;
    let (loss_layer, grads_layer) =
        segmented_backward_scoped(&trunk, tokens.clone(), 1.0, MergeScope::Layer)?;
    let (loss_trunk, grads_trunk) =
        segmented_backward_scoped(&trunk, tokens.clone(), 1.0, MergeScope::Trunk)?;
    let merge_loss_gap = f64::from((loss_layer - loss_trunk).abs());
    let merge_grad_gap = grad_gap(&trunk, &grads_layer, &grads_trunk);
    let merge_residual = if merge_loss_gap.is_nan() || merge_grad_gap.is_nan() {
        f64::NAN
    } else {
        merge_loss_gap.max(merge_grad_gap)
    };

    // 2. Slicing hidden to 0..n-1 before lm_head matches full-logits loss and grads.
    let [b, n] = tokens.dims();
    let full_logits = trunk.forward(tokens.clone());
    let vocab = full_logits.dims()[2];
    let full_flat = full_logits
        .narrow(1, 0, n - 1)
        .reshape([b * (n - 1), vocab]);
    let targets = tokens.clone().narrow(1, 1, n - 1).reshape([b * (n - 1), 1]);
    let full_loss = -log_softmax(full_flat, 1).gather(1, targets).mean();
    let full_loss_val = f64::from(full_loss.clone().into_scalar());
    let full_grads = GradientsParams::from_grads(full_loss.backward(), &trunk);

    let sliced_loss = next_token_loss(&trunk, tokens);
    let sliced_loss_val = f64::from(sliced_loss.clone().into_scalar());
    let sliced_grads = GradientsParams::from_grads(sliced_loss.backward(), &trunk);
    let slice_loss_gap = (full_loss_val - sliced_loss_val).abs();
    let slice_grad_gap = grad_gap(&trunk, &full_grads, &sliced_grads);
    let slice_residual = if slice_loss_gap.is_nan() || slice_grad_gap.is_nan() {
        f64::NAN
    } else {
        slice_loss_gap.max(slice_grad_gap)
    };

    Ok(vec![
        crate::verify::Certificate {
            group: "qwentrain",
            name: "merge_gradients_single_layer_matches_full",
            theorem: "Collecting and merging each backward segment's gradients over its single \
                      decoder layer (O(L) visits) reproduces the whole-trunk visit (O(L^2) visits) \
                      bit-for-bit on loss and every adapter gradient.",
            residual: merge_residual,
            tolerance: 0.0,
        },
        crate::verify::Certificate {
            group: "qwentrain",
            name: "lm_head_sliced_loss_and_grad_exact",
            theorem: "Dropping the unused final token position before lm_head in next_token_loss \
                      matches computing logits on all n positions and slicing afterward, on both \
                      the loss scalar and every adapter gradient.",
            residual: slice_residual,
            tolerance: 1e-5,
        },
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen::QwenArchDims;
    use crate::qwennet::QwenTrunkConfig;
    use crate::tensor_ext::force_initialization;
    use burn_autodiff::Autodiff;
    use burn_ndarray::NdArray;
    use rand::{Rng, SeedableRng};
    use std::sync::atomic::{AtomicU64, Ordering};

    type B = Autodiff<NdArray<f32>>;

    static FIXTURE_SEQ: AtomicU64 = AtomicU64::new(0);

    fn tiny_dims() -> QwenArchDims {
        QwenArchDims {
            num_layers: 5,
            hidden_size: 64,
            intermediate_size: 96,
            vocab_size: 128,
            num_q_heads: 4,
            num_kv_heads: 2,
            head_dim: 16,
            linear_k_groups: 2,
            linear_v_heads: 4,
            linear_head_dim: 16,
            conv_kernel: 4,
            full_attention_interval: 4,
            attn_output_gate: true,
        }
    }

    fn tiny_config() -> QwenTrunkConfig {
        QwenTrunkConfig {
            dims: tiny_dims(),
            num_layers: None,
            rope_base: 10_000_000.0,
            eps: 1e-6,
        }
    }

    /// A tiny trunk in NF4 residency: the only state adapters attach to.
    ///
    /// The adapter path is defined on a packed NF4 base — that is the whole
    /// point of QLoRA — so a test that builds an f32 trunk and then attaches is
    /// testing a configuration the production path cannot produce.
    ///
    /// `seed` re-seeds burn's global RNG first. Without it two calls draw
    /// different weights *and* different `ParamId`s, so any comparison keyed by
    /// id between two builds compares nothing — which is how a real numerical
    /// bug can hide behind an id mismatch instead of a value mismatch. Tests
    /// that compare two trunks pass the same seed to both.
    fn nf4_trunk_seeded(
        device: &<B as burn::tensor::backend::BackendTypes>::Device,
        seed: u64,
    ) -> anyhow::Result<QwenTrunk<B>> {
        <B as burn::tensor::backend::Backend>::seed(device, seed);
        let mut trunk = QwenTrunk::<B>::new(tiny_config(), device);
        trunk
            .to_nf4()
            .map_err(|e| anyhow::anyhow!("to_nf4: {e:#}"))?;
        force_initialization(&trunk);
        Ok(trunk)
    }

    fn nf4_trunk(
        device: &<B as burn::tensor::backend::BackendTypes>::Device,
    ) -> anyhow::Result<QwenTrunk<B>> {
        nf4_trunk_seeded(device, 0x9E37_79B9_7F4A_7C15)
    }

    /// A second trainer starting from exactly `source`'s current weights,
    /// built WITHOUT trusting the process-global RNG.
    ///
    /// Burn's backend RNG is process-global, and under `cargo test --lib`'s
    /// default parallelism a neighbour test can reseed it between this
    /// test's `seed` and the draws that follow — so two seeded builds are
    /// *not* guaranteed to agree (the observed flake: two "identical"
    /// banks 2.7 apart before any step). A record round trip cannot fix
    /// that here: the NF4 packed base is `#[module(skip)]` — not in the
    /// record at all — so a loaded donor keeps its OWN packed weights.
    /// What survives is a forced clone: values, packed bytes, `ParamId`s
    /// and freeze marks alike, so the twin is bit-identical to the source
    /// by construction. What these tests assert is the trajectory FROM a
    /// shared start (accumulation, paging, resume), never the init itself.
    fn twin_trainer(
        source: &QwenTrainer<B>,
        config: QwenTrainConfig,
        device: &<B as burn::tensor::backend::BackendTypes>::Device,
    ) -> anyhow::Result<QwenTrainer<B>> {
        // Force before the clone: an unforced parameter is a deferred
        // initializer, and the clone would draw its own values (AGENTS.md).
        force_initialization(&source.trunk);
        let trunk = source.trunk.clone();
        let bank =
            QwenAdapterBank::from_trunk(&trunk).map_err(|e| anyhow::anyhow!("bank: {e:#}"))?;
        Ok(QwenTrainer {
            pager: OptimPager::for_trunk(&trunk).map_err(|e| anyhow::anyhow!("pager: {e:#}"))?,
            ema: config.ema_decay.map(|decay| Ema::new(&bank, decay)),
            accumulator: GradientAccumulator::new(config.accumulate),
            optim: config.optimizer::<B>(),
            trunk,
            bank,
            config,
            device: *device,
            step: 0,
            micro_counter: 0,
            tokens_seen: 0,
            loss_sum: 0.0,
        })
    }

    fn tiny_train_config(seed: u64) -> QwenTrainConfig {
        QwenTrainConfig {
            lr: 1e-3,
            clip_norm: Some(1.0),
            accumulate: 1,
            ema_decay: Some(0.99),
            lora: QwenLoraConfig {
                rank: 4,
                alpha: 4.0,
            },
            seed,
            ..QwenTrainConfig::default()
        }
    }

    fn sample_tokens(rng: &mut ChaCha12Rng, b: usize, n: usize, vocab: i64) -> Tensor<B, 2, Int> {
        let device = Default::default();
        let ids: Vec<i64> = (0..b * n).map(|_| rng.random_range(0..vocab)).collect();
        Tensor::<B, 1, Int>::from_ints(ids.as_slice(), &device).reshape([b, n])
    }

    fn tmp_dir(tag: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "dblocks-qwentrain-{tag}-{}-{}",
            std::process::id(),
            FIXTURE_SEQ.fetch_add(1, Ordering::Relaxed)
        ))
    }
    /// Every parameter's values, flattened in module traversal order.
    ///
    /// Two properties this needs and `HashMap` cannot give:
    ///
    /// - **Traversal order.** Element *i* is the same parameter in both
    ///   sequences, so the sequences can be compared element-wise. Sorting
    ///   them would destroy that pairing and let two unrelated parameter sets
    ///   pass, which is the failure a numerical check must not have.
    /// - **No `ParamId` keys.** `ParamId` comes from a process-global counter,
    ///   so two independently constructed trunks never share ids even when
    ///   their values are bit-identical. A key-based comparison then fails for
    ///   structural reasons and cannot distinguish a real divergence from a
    ///   renamed key — the worse error, because it reports a divergence that
    ///   is not there.
    fn param_values<M, BK>(module: &M) -> Vec<f32>
    where
        BK: Backend,
        M: Module<BK>,
    {
        struct Flatten(Vec<f32>);
        impl<BK: Backend> ModuleVisitor<BK> for Flatten {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<BK, D>>) {
                self.0.extend(param.val().to_data().iter::<f32>());
            }
        }
        let mut flat = Flatten(Vec::new());
        module.visit(&mut flat);
        flat.0
    }

    /// Gradient values keyed by param id.
    fn grad_values<BK: AutodiffBackend>(
        grads: &GradientsParams,
        trunk: &QwenTrunk<BK>,
    ) -> HashMap<ParamId, Vec<f32>> {
        struct Collect<'a> {
            grads: &'a GradientsParams,
            out: HashMap<ParamId, Vec<f32>>,
        }
        impl<'a, BK: AutodiffBackend> ModuleVisitor<BK> for Collect<'a> {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<BK, D>>) {
                if let Some(g) = self.grads.get::<BK::InnerBackend, D>(param.id) {
                    let values: Vec<f32> = g.to_data().iter::<f32>().collect();
                    self.out.insert(param.id, values);
                }
            }
        }
        let mut collect = Collect {
            grads,
            out: HashMap::new(),
        };
        trunk.visit(&mut collect);
        collect.out
    }

    #[test]
    fn attaching_adapters_is_an_exact_noop() -> anyhow::Result<()> {
        // B = 0 at attach: the adapted trunk computes exactly what the
        // unadapted one computed (QLoRA's whole safety argument).
        let device = Default::default();
        let mut trunk = nf4_trunk(&device)?;
        force_initialization(&trunk);
        let tokens = sample_tokens(&mut ChaCha12Rng::seed_from_u64(7), 1, 6, 128);
        let before = trunk.forward(tokens.clone());
        let attached = attach_lora(
            &mut trunk,
            &QwenLoraConfig {
                rank: 4,
                alpha: 4.0,
            },
            &device,
        )
        .map_err(|e| anyhow::anyhow!("attach: {e:#}"))?;
        // 4 linear layers x (5 + 3) + 1 full layer x (4 + 3) = 39 adapters.
        assert_eq!(attached, 39);
        let after = trunk.forward(tokens);
        let gap = (before - after).abs().max().into_scalar();
        assert_eq!(gap, 0.0, "attaching adapters perturbed the trunk");
        Ok(())
    }

    #[test]
    fn only_adapter_params_are_trainable() -> anyhow::Result<()> {
        let device = Default::default();
        // Attach and freeze here rather than delegating to `QwenTrainer::new`:
        // this case is about the *pair* of operations, and inspecting the
        // intermediate trunk is the whole point.
        let mut trunk = nf4_trunk(&device)?;
        attach_lora(
            &mut trunk,
            &QwenLoraConfig {
                rank: 4,
                alpha: 4.0,
            },
            &device,
        )
        .map_err(|e| anyhow::anyhow!("attach: {e:#}"))?;
        // f32 embedding + final norm, then per linear layer 2 norms + conv,
        // dt_bias, A_log, gate norm, per full layer 2 norms + q/k norms; the
        // NF4 projections (lm_head included) are bias-free and hold no Param.
        assert_eq!(freeze_non_adapter_params(&mut trunk), 2 + 4 * 6 + 4);

        // Count trainable (require_grad) parameters by visit.
        struct TrainableIds(Vec<ParamId>);
        impl ModuleVisitor<B> for TrainableIds {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<B, D>>) {
                if param.val().is_require_grad() {
                    self.0.push(param.id);
                }
            }
        }
        let mut visitor = TrainableIds(Vec::new());
        trunk.visit(&mut visitor);
        // 39 adapters x 2 factors = 78 trainable tensors, exactly the
        // adapter params.
        assert_eq!(visitor.0.len(), 78);
        let mut adapter_ids =
            adapter_param_ids(&trunk).map_err(|e| anyhow::anyhow!("ids: {e:#}"))?;
        adapter_ids.sort();
        visitor.0.sort();
        assert_eq!(
            visitor.0, adapter_ids,
            "trainable set is not exactly the adapters"
        );

        // Value count, computed from dims (rank 4): per adapter 4*(in+out).
        let d = tiny_dims();
        let (h, inter) = (d.hidden_size, d.intermediate_size);
        let (kd, vd, nv) = (d.key_dim(), d.value_dim(), d.num_v_heads());
        let (qw, kvw) = (d.num_q_heads * d.head_dim, d.num_kv_heads * d.head_dim);
        let per_linear =
            4 * ((h + 2 * kd + vd) + (h + vd) + 2 * (h + nv) + (vd + h) + 3 * (h + inter));
        let per_full = 4 * ((h + 2 * qw) + 2 * (h + kvw) + (qw + h) + 3 * (h + inter));
        let want = 4 * per_linear + per_full;
        let got = trainable_param_count(&trunk).map_err(|e| anyhow::anyhow!("count: {e:#}"))?;
        assert_eq!(got, want, "trainable value count drifted");

        // Frozen params (norms, conv, ...) must not require grad: snapshot
        // them, run one optimizer step, and demand bit-identity.
        let frozen_before = param_values::<_, B>(&trunk.final_norm);
        let mixer_before = match &trunk.layers[0].mixer {
            QwenMixer::Linear(head) => param_values::<_, B>(&head.norm),
            QwenMixer::Full(_) => anyhow::bail!("layer 0 is linear"),
        };
        let config = tiny_train_config(3);
        // The trainer gets its own identically-seeded trunk: `trunk` is already
        // adapted and the trainer refuses a double attach by design, but the
        // seeds match so the frozen tensors below are the same tensors.
        let mut trainer = QwenTrainer::new(
            nf4_trunk_seeded(&device, 0x51D1_C0DE_1234_5678)?,
            config,
            &device,
        )
        .map_err(|e| anyhow::anyhow!("trainer: {e:#}"))?;
        let tokens = sample_tokens(&mut ChaCha12Rng::seed_from_u64(11), 1, 6, 128);
        let report = trainer
            .train_step(tokens)
            .map_err(|e| anyhow::anyhow!("step: {e:#}"))?;
        assert!(report.stepped && report.loss.is_finite());
        assert_eq!(
            param_values::<_, B>(&trainer.trunk.final_norm),
            frozen_before,
            "final norm moved"
        );
        let mixer_after = match &trainer.trunk.layers[0].mixer {
            QwenMixer::Linear(head) => param_values::<_, B>(&head.norm),
            QwenMixer::Full(_) => anyhow::bail!("layer 0 is linear"),
        };
        assert_eq!(mixer_after, mixer_before, "frozen gate norm moved");
        Ok(())
    }

    #[test]
    fn checkpointed_backward_matches_one_shot() -> anyhow::Result<()> {
        // THE numerical identity of the engine: segment-checkpointed
        // backward == one-shot backward, gradient for gradient.
        let device = Default::default();
        let mut trunk = nf4_trunk(&device)?;
        // This case drives the backward directly rather than through a
        // trainer, so it owns the attach/freeze pair itself.
        attach_lora(
            &mut trunk,
            &QwenLoraConfig {
                rank: 4,
                alpha: 4.0,
            },
            &device,
        )
        .map_err(|e| anyhow::anyhow!("attach: {e:#}"))?;
        freeze_non_adapter_params(&mut trunk);
        let tokens = sample_tokens(&mut ChaCha12Rng::seed_from_u64(17), 1, 6, 128);

        let loss = next_token_loss(&trunk, tokens.clone());
        let one_shot = GradientsParams::from_grads(loss.backward(), &trunk);
        let (seg_loss, segmented) = segmented_next_token_backward(&trunk, tokens, 1.0)
            .map_err(|e| anyhow::anyhow!("segmented: {e:#}"))?;
        assert!(seg_loss.is_finite());

        let a = grad_values(&one_shot, &trunk);
        let b = grad_values(&segmented, &trunk);
        assert_eq!(a.len(), b.len(), "gradient sets differ");
        assert_eq!(a.len(), 78, "every adapter factor has a gradient");
        let mut worst = 0.0f32;
        for (id, ga) in &a {
            let gb = b
                .get(id)
                .ok_or_else(|| anyhow::anyhow!("missing grad for {id:?}"))?;
            assert_eq!(ga.len(), gb.len());
            for (x, y) in ga.iter().zip(gb) {
                worst = worst.max((x - y).abs());
            }
        }
        assert!(
            worst <= 0.0,
            "checkpointed backward diverged from one-shot: {worst}"
        );
        Ok(())
    }

    #[test]
    fn accumulation_matches_large_batch() -> anyhow::Result<()> {
        // Two micro-batches with loss scaled 1/2 must move the adapters
        // like one batch twice the size -- train.rs's `--accumulate`
        // semantics. The loss values differ from the big-batch mean by at
        // most a rounding sliver (mean-of-means vs one mean), so the
        // tolerance is small but honest, not zero.
        let device = Default::default();
        // `QwenTrainer::new` attaches and freezes, so the builder hands it a
        // bare NF4 trunk. Both sides of the comparison must start from the
        // SAME weights; reseeding the process-global RNG cannot guarantee
        // that under the parallel gate (a neighbour test reseeds between the
        // seed and the draws), so the big-batch trainer is a record-round-trip
        // twin of the accumulating one -- bit-identical by construction.
        let mut rng = ChaCha12Rng::seed_from_u64(23);
        let micro1 = sample_tokens(&mut rng, 1, 6, 128);
        let micro2 = sample_tokens(&mut rng, 1, 6, 128);
        let big = Tensor::cat(vec![micro1.clone(), micro2.clone()], 0);

        let config = QwenTrainConfig {
            accumulate: 2,
            ..tiny_train_config(29)
        };
        let mut acc_trainer = QwenTrainer::new(
            nf4_trunk_seeded(&device, 0x51D1_C0DE_1234_5678)?,
            config,
            &device,
        )
        .map_err(|e| anyhow::anyhow!("trainer: {e:#}"))?;
        let big_config = QwenTrainConfig {
            accumulate: 1,
            ..tiny_train_config(29)
        };
        // Both twins are taken from the STARTING state, before any step.
        let mut big_trainer = twin_trainer(&acc_trainer, big_config.clone(), &device)?;
        let mut big_trainer_again = twin_trainer(&acc_trainer, big_config, &device)?;
        assert!(
            !acc_trainer
                .train_step(micro1)
                .map_err(|e| anyhow::anyhow!("micro1: {e:#}"))?
                .stepped
        );
        let report = acc_trainer
            .train_step(micro2)
            .map_err(|e| anyhow::anyhow!("micro2: {e:#}"))?;
        assert!(report.stepped, "second micro-batch completes the cycle");

        big_trainer
            .train_step(big.clone())
            .map_err(|e| anyhow::anyhow!("big: {e:#}"))?;

        // Compute noise, measured rather than assumed: the second big-batch
        // trainer started from the same shared state and steps the same
        // batch. burn-ndarray's threaded reductions reorder under CPU
        // contention, so the same step run twice can differ; the cross-path
        // comparison below must clear the systematic summation-order sliver
        // AND whatever noise the gate's load is producing right now.
        big_trainer_again
            .train_step(big)
            .map_err(|e| anyhow::anyhow!("big again: {e:#}"))?;
        let b2 = param_values::<_, B>(&big_trainer_again.bank);

        // Value comparison, in module traversal order: element i is the same
        // parameter in both sequences, which a `ParamId`-keyed map cannot
        // assume across separate builds.
        let a = param_values::<_, B>(&acc_trainer.bank);
        let b = param_values::<_, B>(&big_trainer.bank);
        assert_eq!(
            a.len(),
            b.len(),
            "accumulated and large-batch banks differ in size"
        );
        let worst = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        let noise = b
            .iter()
            .zip(&b2)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        // The two paths sum the same gradients in a different order, so they
        // cannot agree bit for bit. Stated *relative to the parameter scale*:
        // an absolute tolerance on weights of mixed magnitude says nothing,
        // because the same number is negligible on one tensor and ruinous on
        // another.
        //
        // This bound is EMPIRICAL, and that is worth being explicit about
        // rather than dressing up: a rigorous pairwise-summation bound would
        // need the exact count of gradient terms reduced per parameter, which
        // this engine does not track. Observed drift here is ~1.5e-5 relative
        // in a quiet process. The systematic bound is set two orders of
        // magnitude above that so a systematic error -- a micro-batch counted
        // twice, a missing `1/k`, a wrong gradient-clipping scale -- still
        // fails loudly; those land many orders above it. AdamW divides by
        // `sqrt(v)`, which amplifies a relative difference in the gradient
        // into a much larger relative difference in the step, so the drift is
        // a property of the optimizer rather than evidence of a wrong
        // accumulation.
        //
        // Under gate-load contention the threaded backward's reduction order
        // adds run-to-run noise on top of the systematic sliver, so the bound
        // also clears ten times the same-path noise measured above. In a
        // quiet process that term is zero and the bound is the systematic one.
        //
        // TODO(derive): tighten this to `C * f32::EPSILON * scale * sqrt(terms)`
        // once `terms` is countable, and drop the empirical factor.
        let scale = a.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-3);
        let bound = (1e-4 * scale).max(noise * 10.0);
        assert!(
            worst <= bound,
            "accumulated step diverged from large-batch step by {worst}, above the \
             bound {bound} (systematic {}, measured same-path noise {noise:e})",
            1e-4 * scale
        );
        Ok(())
    }

    #[test]
    fn ema_is_bias_corrected() -> anyhow::Result<()> {
        // With updates = 0 the effective decay is min(0.99, 1/10) = 0.1, and
        // `shadow <- decay * shadow + (1 - decay) * live`, so after one
        // update the shadow sits 90% of the way from the initial adapters to
        // the stepped ones: early on the average follows the live weights,
        // which is what the warm-up ramp exists for. (This test used to pin
        // the inverted blend, 10% of the way, which made a 0.99 EMA track the
        // live weights with a 1% lag instead of averaging them.)
        let device = Default::default();
        let trunk = nf4_trunk(&device)?;
        let config = tiny_train_config(31);
        let mut trainer = QwenTrainer::new(trunk, config, &device)
            .map_err(|e| anyhow::anyhow!("trainer: {e:#}"))?;
        // The shadow's starting point: the adapters as attached, before any
        // step. With `b` zero at attach this is what the bias correction
        // divides out, so the assertion below is about the decay alone.
        let init_bank = QwenAdapterBank::from_trunk(&trainer.trunk)
            .map_err(|e| anyhow::anyhow!("bank: {e:#}"))?;
        trainer
            .train_step(sample_tokens(
                &mut ChaCha12Rng::seed_from_u64(37),
                1,
                6,
                128,
            ))
            .map_err(|e| anyhow::anyhow!("step: {e:#}"))?;
        let ema = trainer
            .ema
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("ema enabled"))?;
        assert_eq!(ema.updates(), 1);
        let init = param_values::<_, B>(&init_bank);
        let live = param_values::<_, B>(&trainer.bank);
        let shadow = param_values::<_, B>(ema.shadow());
        assert_eq!(
            init.len(),
            live.len(),
            "initial and live banks differ in size"
        );
        assert_eq!(live.len(), shadow.len(), "live and shadow differ in size");
        let mut worst = 0.0f32;
        for ((i, l), s) in init.iter().zip(&live).zip(&shadow) {
            let want = 0.1 * i + 0.9 * l;
            worst = worst.max((want - s).abs());
        }
        assert!(
            worst <= 1e-5,
            "shadow is not the bias-corrected average: {worst}"
        );
        Ok(())
    }

    #[test]
    fn resume_is_bit_identical() -> anyhow::Result<()> {
        // k steps, checkpoint, k more -- versus 2k uninterrupted. Losses,
        // adapter params and the next sampled batch must be bit-identical.
        let device = Default::default();
        // Both runs must start from the SAME weights. Reseeding the
        // process-global RNG cannot guarantee that under the parallel gate
        // (a neighbour test reseeds between the seed and the draws), so run
        // B is a forced-clone twin of run A -- bit-identical by
        // construction, whatever the build's draws were. The tiny trunk's
        // forward and backward draw nothing from the device RNG (the
        // per-step reseed in `train_step` is defence, not load-bearing), so
        // a shared start makes the whole comparison deterministic.
        let seed = 41;
        let mut rng_a = ChaCha12Rng::seed_from_u64(43);
        let batches: Vec<Tensor<B, 2, Int>> = (0..4)
            .map(|_| sample_tokens(&mut rng_a, 1, 6, 128))
            .collect();

        // One bare trunk, built once. `nf4_trunk_seeded` forces before
        // returning, so the clone carries the same values AND the same
        // packed NF4 base bytes -- and the packed base is `#[module(skip)]`,
        // i.e. NOT in the checkpoint record, which is why the resume donor
        // must be this clone rather than a second seeded build: production
        // resume re-quantizes from the same shards; the test's equivalent
        // is the same bytes, held, not redrawn.
        let bare = nf4_trunk_seeded(&device, 0x51D1_C0DE_1234_5678)?;
        let resume_donor = bare.clone();
        // Uninterrupted run A: 4 steps.
        let mut trainer_a = QwenTrainer::new(bare, tiny_train_config(seed), &device)
            .map_err(|e| anyhow::anyhow!("trainer: {e:#}"))?;
        // Run B: twin start, 2 steps, save, resume, 2 more.
        let dir = tmp_dir("resume");
        let mut trainer_b = twin_trainer(&trainer_a, tiny_train_config(seed), &device)?;
        let mut losses_a = Vec::new();
        for tokens in &batches {
            losses_a.push(
                trainer_a
                    .train_step(tokens.clone())
                    .map_err(|e| anyhow::anyhow!("step: {e:#}"))?
                    .loss,
            );
        }

        let mut losses_b = Vec::new();
        for tokens in &batches[..2] {
            losses_b.push(
                trainer_b
                    .train_step(tokens.clone())
                    .map_err(|e| anyhow::anyhow!("step: {e:#}"))?
                    .loss,
            );
        }
        // Save `rng_a` — the stream that actually drew the batches — or the
        // resume restores an unrelated stream and the next batch differs for
        // a reason that has nothing to do with the trainer.
        let model_path = trainer_b
            .save_checkpoint(&dir, &rng_a)
            .map_err(|e| anyhow::anyhow!("save: {e:#}"))?;
        // The resume donor is the bare-trunk clone kept from the start: the
        // checkpoint record carries the adapters and smalls, but the packed
        // NF4 base is `#[module(skip)]` and comes from the donor -- so the
        // donor must BE the same base, not merely the same seed.
        // A resume under a different adapter scaling is a different run:
        // alpha is not in the record, so it must be refused, not adopted.
        let mismatched = QwenTrainConfig {
            lora: QwenLoraConfig {
                rank: 4,
                alpha: 8.0,
            },
            ..tiny_train_config(seed)
        };
        assert!(
            QwenTrainer::resume(&model_path, resume_donor.clone(), mismatched, &device).is_err(),
            "resume accepted a LoRA config the checkpoint was not trained with"
        );
        let (mut trainer_b2, rng_b2) =
            QwenTrainer::resume(&model_path, resume_donor, tiny_train_config(seed), &device)
                .map_err(|e| anyhow::anyhow!("resume: {e:#}"))?;
        assert_eq!(trainer_b2.step, 2, "resume continues at the saved step");
        for tokens in &batches[2..] {
            losses_b.push(
                trainer_b2
                    .train_step(tokens.clone())
                    .map_err(|e| anyhow::anyhow!("step: {e:#}"))?
                    .loss,
            );
        }

        assert_eq!(losses_a, losses_b, "losses diverged across resume");
        let pa = param_values::<_, B>(&trainer_a.bank);
        let pb = param_values::<_, B>(&trainer_b2.bank);
        assert_eq!(pa, pb, "adapter params diverged across resume");
        // Host RNG restored: the next batch draw is identical.
        let next_a = sample_tokens(&mut rng_a, 1, 6, 128);
        let mut rng_b2 = rng_b2;
        let next_b = sample_tokens(&mut rng_b2, 1, 6, 128);
        let va: Vec<i64> = next_a.to_data().iter::<i64>().collect();
        let vb: Vec<i64> = next_b.to_data().iter::<i64>().collect();
        assert_eq!(va, vb, "host RNG not restored");
        std::fs::remove_dir_all(&dir)
            .map_err(|e| anyhow::anyhow!("clean {}: {e}", dir.display()))?;
        Ok(())
    }

    #[test]
    fn max_logit_probe_reports_only_full_attention_layers() -> anyhow::Result<()> {
        let device = Default::default();
        let trunk = QwenTrunk::<B>::new(tiny_config(), &device);
        force_initialization(&trunk);
        let tokens = sample_tokens(&mut ChaCha12Rng::seed_from_u64(47), 1, 6, 128);
        let probes = trunk.max_logits(tokens);
        assert_eq!(probes.len(), 5);
        for (idx, probe) in probes.iter().enumerate() {
            if idx == 3 {
                let value = probe
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("layer 3 is full attention"))?
                    .clone()
                    .into_scalar();
                assert!(value.is_finite(), "max logit not finite: {value}");
            } else {
                assert!(probe.is_none(), "delta layer {idx} reported a max logit");
            }
        }
        Ok(())
    }

    #[test]
    fn optimizer_pages_round_trip() -> anyhow::Result<()> {
        // Evict + restore the optimizer state per page; the next step must
        // be exactly the uninterrupted one (m/v restore bit-exact).
        let device = Default::default();
        // The paged and plain trainers must start from the SAME weights.
        // Reseeding the process-global RNG cannot guarantee that under the
        // parallel gate (a neighbour test reseeds between the seed and the
        // draws), so the plain trainer is a record-round-trip twin of the
        // paged one -- bit-identical by construction, whatever the build's
        // draws were. The step path itself draws nothing from the device
        // RNG, so a shared start makes the comparison deterministic.
        let mut rng = ChaCha12Rng::seed_from_u64(53);
        let batches: Vec<Tensor<B, 2, Int>> =
            (0..3).map(|_| sample_tokens(&mut rng, 1, 6, 128)).collect();
        let dir = tmp_dir("pager");

        let mut paged = QwenTrainer::new(
            nf4_trunk_seeded(&device, 0x51D1_C0DE_1234_5678)?,
            tiny_train_config(59),
            &device,
        )
        .map_err(|e| anyhow::anyhow!("trainer: {e:#}"))?;
        let mut plain = twin_trainer(&paged, tiny_train_config(59), &device)?;
        paged
            .train_step(batches[0].clone())
            .map_err(|e| anyhow::anyhow!("step: {e:#}"))?;
        plain
            .train_step(batches[0].clone())
            .map_err(|e| anyhow::anyhow!("step: {e:#}"))?;

        let files = paged
            .evict_optimizer_pages(&dir)
            .map_err(|e| anyhow::anyhow!("evict: {e:#}"))?;
        assert!(!files.is_empty(), "no optimizer pages written");
        assert!(paged.pager.resident_bytes() > 0);
        paged
            .restore_optimizer_pages(&dir, &files)
            .map_err(|e| anyhow::anyhow!("restore: {e:#}"))?;

        let la = paged
            .train_step(batches[1].clone())
            .map_err(|e| anyhow::anyhow!("step: {e:#}"))?
            .loss;
        let lb = plain
            .train_step(batches[1].clone())
            .map_err(|e| anyhow::anyhow!("step: {e:#}"))?
            .loss;
        assert_eq!(la, lb, "paged optimizer diverged after round trip");
        let pa = param_values::<_, B>(&paged.bank);
        let pb = param_values::<_, B>(&plain.bank);
        assert_eq!(pa, pb, "adapter params diverged after the page round trip");
        std::fs::remove_dir_all(&dir)
            .map_err(|e| anyhow::anyhow!("clean {}: {e}", dir.display()))?;
        Ok(())
    }

    #[test]
    fn wave1_certificates_pass() -> anyhow::Result<()> {
        for cert in wave1_certificate_checks()? {
            assert!(
                cert.passed(),
                "{}/{}: residual {:e} > {:e}",
                cert.group,
                cert.name,
                cert.residual,
                cert.tolerance
            );
        }
        Ok(())
    }

    #[test]
    fn config_validation_and_legacy_defaults() -> anyhow::Result<()> {
        let default = QwenTrainConfig::default();
        assert_eq!(default.beta2, None);
        assert_eq!(default.weight_decay, None);
        assert_eq!(default.lr_schedule, None);
        default.validate()?;
        for step in [0, 1, 100] {
            assert_eq!(default.lr_at(step), default.lr);
        }
        let legacy: QwenTrainConfig = serde_json::from_str(r#"{"lr": 0.0005}"#)?;
        assert_eq!(legacy.beta2, None);
        assert_eq!(legacy.weight_decay, None);
        assert_eq!(legacy.lr_schedule, None);
        assert_eq!(legacy.lr_at(7), 0.0005);

        let bad_cases = [
            (
                QwenTrainConfig {
                    lr: -1e-4,
                    ..default.clone()
                },
                "lr",
            ),
            (
                QwenTrainConfig {
                    lr: f64::NAN,
                    ..default.clone()
                },
                "lr",
            ),
            (
                QwenTrainConfig {
                    beta2: Some(1.0),
                    ..default.clone()
                },
                "beta2",
            ),
            (
                QwenTrainConfig {
                    beta2: Some(-0.1),
                    ..default.clone()
                },
                "beta2",
            ),
            (
                QwenTrainConfig {
                    beta2: Some(f32::NAN),
                    ..default.clone()
                },
                "beta2",
            ),
            (
                QwenTrainConfig {
                    weight_decay: Some(-1e-3),
                    ..default.clone()
                },
                "weight_decay",
            ),
            (
                QwenTrainConfig {
                    weight_decay: Some(f32::INFINITY),
                    ..default.clone()
                },
                "weight_decay",
            ),
            (
                QwenTrainConfig {
                    lr_schedule: Some(LrSchedule::WarmupCosine {
                        peak: 1e-3,
                        min_lr: 2e-3,
                        warmup_steps: 1,
                        total_steps: 10,
                    }),
                    ..default.clone()
                },
                "min_lr",
            ),
            (
                QwenTrainConfig {
                    lr_schedule: Some(LrSchedule::WarmupCosine {
                        peak: 1e-3,
                        min_lr: 1e-4,
                        warmup_steps: 0,
                        total_steps: 0,
                    }),
                    ..default.clone()
                },
                "total_steps",
            ),
        ];
        for (cfg, field) in bad_cases {
            let err = cfg
                .validate()
                .err()
                .ok_or_else(|| anyhow::anyhow!("expected validation failure for {field}"))?;
            assert!(
                err.to_string().contains(field),
                "expected error mentioning {field}, got {err}"
            );
        }

        let scheduled = QwenTrainConfig {
            beta2: Some(0.95),
            weight_decay: Some(0.01),
            lr_schedule: Some(LrSchedule::WarmupCosine {
                peak: 2e-3,
                min_lr: 2e-4,
                warmup_steps: 2,
                total_steps: 6,
            }),
            ..tiny_train_config(71)
        };
        scheduled.validate()?;
        let device = Default::default();
        let mut trainer = QwenTrainer::new(nf4_trunk(&device)?, scheduled.clone(), &device)?;
        let tokens = sample_tokens(&mut ChaCha12Rng::seed_from_u64(73), 1, 6, 128);
        let r0 = trainer.train_step(tokens)?;
        assert!(r0.stepped && r0.loss.is_finite());
        assert_eq!(scheduled.lr_at(0), 1e-3);
        assert_eq!(scheduled.lr_at(1), 2e-3);
        assert_eq!(scheduled.lr_at(6), 2e-4);
        Ok(())
    }
}
