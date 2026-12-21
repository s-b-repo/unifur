//! Compute paths for the concept field and their matrix-operation counts.

use std::collections::{HashMap, VecDeque};
use std::ops::AddAssign;

use anyhow::{ensure, Result};
use burn::module::{Module, Param};
use burn::tensor::activation::{silu, softmax};
use burn::tensor::backend::Backend;
use burn::tensor::{Distribution, IndexingUpdateOp, Int, Tensor};
use burn_nn::{Initializer, Linear, LinearConfig};
use serde::{Deserialize, Serialize};

use super::{
    apply_rope, float_tensor, metric_attention_scores, FieldLayer, FineLocalConfig, Frame,
    LevelForward, NcmGenerator, NcmGeneratorConfig, PromptContext, ThinkingUsage,
};
use crate::ncm::tokenizer::NcmBlock;

/// A zero-initialized residual classifier on the frozen field's final state.
#[derive(Module, Debug)]
pub(super) struct CodeAdapter<B: Backend> {
    low: Linear<B>,
    high: Linear<B>,
}

impl<B: Backend> CodeAdapter<B> {
    pub(super) fn new(width: usize, rank: usize, codes: usize, device: &B::Device) -> Self {
        let adapter = Self {
            low: LinearConfig::new(width, rank).with_bias(false).init(device),
            high: LinearConfig::new(rank, codes)
                .with_bias(false)
                .with_initializer(Initializer::Zeros)
                .init(device),
        };
        crate::tensor_ext::force_initialization(&adapter);
        adapter
    }

    pub(super) fn apply(&self, forward: &mut LevelForward<B>) {
        let delta = self
            .high
            .forward(self.low.forward(forward.final_state.clone()));
        forward.logits = forward.logits.clone().add(delta);
        let flops = self.matmul_flops(forward.final_state.dims());
        forward.work.field_flops += flops;
        forward.grad_work.field_flops += flops;
    }

    pub(super) fn projection(&self, state: Tensor<B, 3>) -> (Tensor<B, 3>, Tensor<B, 2>) {
        (self.low.forward(state), self.high.weight.val())
    }

    pub(super) fn matmul_flops(&self, [batch, len, width]: [usize; 3]) -> f64 {
        let [rank, codes] = self.high.weight.val().dims();
        2.0 * (batch * len * rank) as f64 * (width + codes) as f64
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct FeatureKey {
    pub(super) window: usize,
    pub(super) level: usize,
}

struct FrozenFeatures {
    state: Vec<f32>,
    logits: Vec<f32>,
}

/// The run fixes the prompt, codec, and base weights. FIFO keeps the number
/// of retained rows bounded while allowing different batches to reuse them.
pub(super) struct FrozenFeatureCache {
    capacity: usize,
    entries: HashMap<FeatureKey, FrozenFeatures>,
    order: VecDeque<FeatureKey>,
}

impl FrozenFeatureCache {
    pub(super) fn new(capacity: usize) -> Self {
        Self {
            capacity,
            entries: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    pub(super) fn batch<B: Backend>(
        &self,
        keys: &[FeatureKey],
        len: usize,
        width: usize,
        codes: usize,
        device: &B::Device,
    ) -> Option<LevelForward<B>> {
        let rows = keys
            .iter()
            .map(|key| self.entries.get(key))
            .collect::<Option<Vec<_>>>()?;
        if rows.is_empty() {
            return None;
        }
        let state: Vec<f32> = rows
            .iter()
            .flat_map(|row| row.state.iter().copied())
            .collect();
        let logits: Vec<f32> = rows
            .iter()
            .flat_map(|row| row.logits.iter().copied())
            .collect();
        Some(LevelForward {
            horizon_logits: Vec::new(),
            logits: float_tensor(&logits, [rows.len(), len, codes], device),
            final_state: float_tensor(&state, [rows.len(), len, width], device),
            step_logits: Vec::new(),
            states: Vec::new(),
            active: Vec::new(),
            prompt_states: Vec::new(),
            usage: ThinkingUsage::default(),
            work: ForwardWork::default(),
            grad_work: ForwardWork::default(),
        })
    }

    pub(super) fn retain<B: Backend>(
        &mut self,
        keys: &[FeatureKey],
        forward: &LevelForward<B>,
    ) -> Result<()> {
        if keys.is_empty() {
            return Ok(());
        }
        let states = super::host_f32(forward.final_state.clone())?;
        let logits = super::host_f32(forward.logits.clone())?;
        for ((&key, state), logits) in keys
            .iter()
            .zip(states.chunks_exact(states.len() / keys.len()))
            .zip(logits.chunks_exact(logits.len() / keys.len()))
        {
            if self.entries.contains_key(&key) {
                continue;
            }
            if self.entries.len() == self.capacity {
                if let Some(oldest) = self.order.pop_front() {
                    self.entries.remove(&oldest);
                }
            }
            self.order.push_back(key);
            self.entries.insert(
                key,
                FrozenFeatures {
                    state: state.to_vec(),
                    logits: logits.to_vec(),
                },
            );
        }
        Ok(())
    }
}

/// Running estimates by level for importance sampling. The signal is the
/// squared gradient with respect to the logits, before the network Jacobian.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct LevelImportance {
    moments: Vec<f64>,
    costs: Vec<f64>,
}

impl LevelImportance {
    pub(super) fn new(costs: Vec<f64>) -> Self {
        Self {
            moments: vec![1.0; costs.len()],
            costs,
        }
    }

    pub(super) fn validate(&self, levels: usize) -> Result<()> {
        ensure!(
            self.moments.len() == levels
                && self.costs.len() == levels
                && self
                    .moments
                    .iter()
                    .chain(&self.costs)
                    .all(|v| v.is_finite() && *v > 0.0),
            "invalid saved level importance estimates"
        );
        Ok(())
    }

    pub(super) fn probabilities(&self, target: &[f64], floor: f64) -> Vec<f64> {
        let weights: Vec<f64> = target
            .iter()
            .zip(self.moments.iter().zip(&self.costs))
            .map(|(&q, (&m, &c))| q * (m / c).sqrt())
            .collect();
        let sum: f64 = weights.iter().sum();
        weights
            .iter()
            .zip(target)
            .map(|(&w, &q)| (1.0 - floor) * w / sum + floor * q)
            .collect()
    }

    pub(super) fn observe(&mut self, level: usize, moment: f64, cost: f64) {
        if moment.is_finite() && cost.is_finite() && cost > 0.0 {
            let update = |old: f64, value: f64| 0.9 * old + 0.1 * value;
            self.moments[level] = update(self.moments[level], moment.max(1e-8));
            self.costs[level] = update(self.costs[level], cost);
        }
    }
}

pub(super) fn logit_gradient_second_moment<B: Backend>(
    logits: Tensor<B, 3>,
    labels: Tensor<B, 2, Int>,
) -> Result<f64> {
    let probabilities = softmax(logits.detach(), 2);
    let correct = probabilities
        .clone()
        .gather(2, labels.unsqueeze_dim::<3>(2));
    let squares = probabilities.clone().mul(probabilities).sum_dim(2);
    let moment = squares.sub(correct.mul_scalar(2.0)).add_scalar(1.0).mean();
    Ok(f64::from(
        super::host_f32(moment)?
            .first()
            .copied()
            .unwrap_or(f32::NAN),
    ))
}

pub(super) fn importance_optimum_residual() -> f64 {
    let q: [f64; 3] = [0.2, 0.3, 0.5];
    let importance = LevelImportance {
        moments: vec![2.0, 0.7, 0.5],
        costs: vec![1.0, 4.0, 9.0],
    };
    let p = importance.probabilities(&q, 0.0);
    let cost: f64 = p.iter().zip(&importance.costs).map(|(p, c)| p * c).sum();
    let moment: f64 = p
        .iter()
        .zip(q)
        .zip(&importance.moments)
        .map(|((p, q), m)| q * q * m / p)
        .sum();
    let bound: f64 = q
        .iter()
        .zip(importance.costs.iter().zip(&importance.moments))
        .map(|(q, (c, m))| q * (c * m).sqrt())
        .sum();
    (cost * moment - bound * bound).abs()
}

#[derive(Debug, Clone, Copy, Default)]
pub(super) struct ForwardWork {
    pub(super) trunk_flops: f64,
    pub(super) field_flops: f64,
    pub(super) codec_flops: f64,
    pub(super) query_positions: usize,
    pub(super) elided_queries: usize,
}

impl AddAssign for ForwardWork {
    fn add_assign(&mut self, other: Self) {
        self.trunk_flops += other.trunk_flops;
        self.field_flops += other.field_flops;
        self.codec_flops += other.codec_flops;
        self.query_positions += other.query_positions;
        self.elided_queries += other.elided_queries;
    }
}

impl ForwardWork {
    /// Matrix multiplications in one field layer. K/V projection counts only
    /// fresh keys. The attention products attend to every retained key.
    pub(super) fn field_layer(
        width: usize,
        heads: usize,
        mlp: usize,
        batch: usize,
        queries: usize,
        fresh_keys: usize,
        all_keys: usize,
    ) -> Self {
        let h = width as f64;
        let d = (width / heads) as f64;
        let q = queries as f64;
        let k = fresh_keys as f64;
        let linear = 4.0 * h * h * (q + k + mlp as f64 * q);
        // Metric distance also needs the norms of the retained keys. Charge
        // them even when their ordinary K/V projections are already cached.
        let metric = 2.0 * h * d * (q + all_keys as f64);
        let attention = 4.0 * h * q * all_keys as f64;
        Self {
            trunk_flops: batch as f64 * (linear + metric + attention),
            query_positions: batch * queries,
            elided_queries: batch * (fresh_keys - queries),
            ..Self::default()
        }
    }
}

pub(super) struct KeyValues<B: Backend> {
    keys: Tensor<B, 4>,
    values: Tensor<B, 4>,
}

impl<B: Backend> KeyValues<B> {
    fn prepend(mut self, prefix: &Self) -> Self {
        self.keys = Tensor::cat(vec![prefix.keys.clone(), self.keys], 2);
        self.values = Tensor::cat(vec![prefix.values.clone(), self.values], 2);
        self
    }

    fn row(&self, row: usize) -> Self {
        Self {
            keys: self.keys.clone().narrow(0, row, 1),
            values: self.values.clone().narrow(0, row, 1),
        }
    }
}

pub(super) struct PromptProjection<B: Backend> {
    pub(super) kv: KeyValues<B>,
    pub(super) next: Tensor<B, 3>,
}

pub(super) struct ProjectedPrompt<B: Backend> {
    frame: Frame<B>,
    layers: Vec<PromptProjection<B>>,
}

pub(super) struct WideRound<'a, B: Backend> {
    pub(super) frame: &'a Frame<B>,
    pub(super) prompt: Option<&'a PromptContext<B>>,
    pub(super) cached: Option<&'a ProjectedPrompt<B>>,
    pub(super) active_queries: Option<&'a [bool]>,
    pub(super) depth: usize,
    pub(super) record_prompt: bool,
}

pub(super) struct FieldRound<B: Backend> {
    pub(super) target: Tensor<B, 3>,
    pub(super) prompt: Option<Tensor<B, 3>>,
    pub(super) work: ForwardWork,
}

impl<B: Backend<FloatElem = f32>> NcmGenerator<B> {
    pub(super) fn project_prompt(
        &self,
        prompt: &PromptContext<B>,
        frame: &Frame<B>,
        len: usize,
        depth: usize,
    ) -> (ProjectedPrompt<B>, ForwardWork) {
        let prefix_frame = frame.prompt_frame();
        let [batch, p, hidden] = prompt.embedded.dims();
        let mut x = prompt.embedded.clone();
        let mut layers = Vec::with_capacity(depth);
        let mut work = ForwardWork::default();
        for layer in &self.layers[..depth] {
            let projected = layer.dense_projection(x, &prefix_frame);
            x = projected.next.clone();
            layers.push(projected);
            work += ForwardWork::field_layer(hidden, self.heads, layer.mlp_ratio(), batch, p, p, p);
        }
        (
            ProjectedPrompt {
                frame: frame.target_frame(len),
                layers,
            },
            work,
        )
    }

    pub(super) fn wide_round(
        &self,
        state: &Tensor<B, 3>,
        round: WideRound<'_, B>,
    ) -> FieldRound<B> {
        if round.depth == 0 {
            return FieldRound {
                target: state.clone(),
                prompt: round
                    .prompt
                    .filter(|_| round.record_prompt)
                    .map(|prompt| prompt.embedded.clone()),
                work: ForwardWork::default(),
            };
        }
        let [batch, len, width] = state.dims();
        let p = round.frame.prompt_len;
        let frame = round.cached.map_or(round.frame, |cache| &cache.frame);
        let mut x = match (round.prompt, round.cached) {
            (Some(prompt), None) => Tensor::cat(vec![prompt.embedded.clone(), state.clone()], 1),
            _ => state.clone(),
        };
        let mut work = ForwardWork::default();
        for (index, layer) in self.layers[..round.depth].iter().enumerate() {
            let prefix = round.cached.map(|cache| &cache.layers[index].kv);
            let seq = x.dims()[1];
            if let Some(active) = round.active_queries.filter(|_| index + 1 == round.depth) {
                let (output, counted) =
                    layer.compact_queries(x, frame, prefix, active, round.record_prompt);
                work += counted;
                x = output;
            } else {
                work += ForwardWork::field_layer(
                    width,
                    self.heads,
                    layer.mlp_ratio(),
                    batch,
                    seq,
                    seq,
                    p + len,
                );
                x = match prefix {
                    Some(prefix) => layer.forward_with_prefix(x, frame, prefix),
                    None => layer.forward(x, frame),
                };
            }
        }
        let prompt = (round.record_prompt && p > 0).then(|| match round.cached {
            Some(cache) => cache.layers[round.depth - 1].next.clone(),
            None => x.clone().narrow(1, 0, p),
        });
        let target = if frame.prompt_len > 0 {
            x.narrow(1, p, len)
        } else {
            x
        };
        FieldRound {
            target,
            prompt,
            work,
        }
    }
}

impl<B: Backend> Frame<B> {
    pub(super) fn target_frame(&self, len: usize) -> Self {
        let prefix = self.prompt_len;
        Self {
            bias: self.bias.as_ref().map(|b| b.clone().narrow(2, prefix, len)),
            cos: self.cos.clone().narrow(2, prefix, len),
            sin: self.sin.clone().narrow(2, prefix, len),
            head_metric: self.head_metric.clone(),
            whiten: self.whiten.clone(),
            prompt_len: 0,
            expert_group: self.expert_group,
        }
    }

    pub(super) fn prompt_frame(&self) -> Self {
        let p = self.prompt_len;
        Self {
            bias: self
                .bias
                .as_ref()
                .map(|b| b.clone().narrow(2, 0, p).narrow(3, 0, p)),
            cos: self.cos.clone().narrow(2, 0, p),
            sin: self.sin.clone().narrow(2, 0, p),
            head_metric: self.head_metric.clone(),
            whiten: self.whiten.clone(),
            prompt_len: p,
            expert_group: self.expert_group,
        }
    }

    fn row(&self, row: usize) -> Self {
        Self {
            bias: self.bias.as_ref().map(|b| b.clone().narrow(0, row, 1)),
            cos: self.cos.clone(),
            sin: self.sin.clone(),
            head_metric: self.head_metric.clone(),
            whiten: self.whiten.clone(),
            prompt_len: self.prompt_len,
            expert_group: self.expert_group,
        }
    }
}

impl<B: Backend> FieldLayer<B> {
    fn mlp_ratio(&self) -> usize {
        let [hidden, inner] = self.up.weight.val().dims();
        inner / hidden
    }

    fn split_heads(&self, x: Tensor<B, 3>) -> Tensor<B, 4> {
        let [batch, seq, hidden] = x.dims();
        x.reshape([batch, seq, self.heads, hidden / self.heads])
            .swap_dims(1, 2)
    }

    fn project_keys(&self, normalized: Tensor<B, 3>, frame: &Frame<B>) -> KeyValues<B> {
        KeyValues {
            keys: apply_rope(
                self.split_heads(self.key.forward(normalized.clone())),
                &frame.cos,
                &frame.sin,
            ),
            values: self.split_heads(self.value.forward(normalized)),
        }
    }

    fn finish_queries(
        &self,
        input: Tensor<B, 3>,
        queries: Tensor<B, 4>,
        kv: KeyValues<B>,
        head_metric: &Tensor<B, 4>,
        bias: Option<Tensor<B, 4>>,
    ) -> Tensor<B, 3> {
        let mut scores = metric_attention_scores(queries, kv.keys, head_metric);
        if let Some(bias) = bias {
            scores = scores.add(bias);
        }
        let context = softmax(scores, 3)
            .matmul(kv.values)
            .swap_dims(1, 2)
            .reshape(input.dims());
        let state = input.add(self.dropout.forward(self.out.forward(context)));
        let feed_forward = self
            .down
            .forward(silu(self.up.forward(self.norm_mlp.forward(state.clone()))));
        state.add(self.dropout.forward(feed_forward))
    }

    pub(super) fn dense_projection(
        &self,
        x: Tensor<B, 3>,
        frame: &Frame<B>,
    ) -> PromptProjection<B> {
        let normalized = self.norm_attn.forward(x.clone());
        let q = apply_rope(
            self.split_heads(self.query.forward(normalized.clone())),
            &frame.cos,
            &frame.sin,
        );
        let kv = self.project_keys(normalized, frame);
        let next = self.finish_queries(
            x,
            q,
            KeyValues {
                keys: kv.keys.clone(),
                values: kv.values.clone(),
            },
            &frame.head_metric,
            frame.bias.clone(),
        );
        PromptProjection { kv, next }
    }

    fn selected(
        &self,
        x: Tensor<B, 3>,
        frame: &Frame<B>,
        prefix: Option<&KeyValues<B>>,
        indices: Option<Tensor<B, 1, Int>>,
    ) -> Tensor<B, 3> {
        let normalized = self.norm_attn.forward(x.clone());
        let kv = self.project_keys(normalized.clone(), frame);
        let kv = match prefix {
            Some(prefix) => kv.prepend(prefix),
            None => kv,
        };
        let mut bias = frame.bias.clone();
        let out = match &indices {
            Some(indices) => {
                let pos = indices.clone();
                bias = bias.map(|b| b.select(2, pos.clone()));
                let queries = apply_rope(
                    self.split_heads(self.query.forward(normalized.select(1, pos.clone()))),
                    &frame.cos.clone().select(2, pos.clone()),
                    &frame.sin.clone().select(2, pos.clone()),
                );
                self.finish_queries(
                    x.clone().select(1, pos),
                    queries,
                    kv,
                    &frame.head_metric,
                    bias,
                )
            }
            None => {
                let q = apply_rope(
                    self.split_heads(self.query.forward(normalized)),
                    &frame.cos,
                    &frame.sin,
                );
                return self.finish_queries(x, q, kv, &frame.head_metric, bias);
            }
        };
        // Unselected outputs never reach the level update. The next K/V
        // projection still receives the unchanged state at those positions.
        match indices {
            Some(indices) => x
                .zeros_like()
                .select_assign(1, indices, out, IndexingUpdateOp::Add),
            None => out,
        }
    }

    pub(super) fn forward_with_prefix(
        &self,
        x: Tensor<B, 3>,
        frame: &Frame<B>,
        prefix: &KeyValues<B>,
    ) -> Tensor<B, 3> {
        self.selected(x, frame, Some(prefix), None)
    }

    pub(super) fn compact_queries(
        &self,
        x: Tensor<B, 3>,
        frame: &Frame<B>,
        prefix: Option<&KeyValues<B>>,
        active: &[bool],
        record_prompt: bool,
    ) -> (Tensor<B, 3>, ForwardWork) {
        let [batch, seq, width] = x.dims();
        let p = frame.prompt_len;
        let len = seq - p;
        let keys = seq + prefix.map_or(0, |c| c.keys.dims()[2]);
        let mlp = self.mlp_ratio();
        if active.iter().all(|&on| on) && (p == 0 || record_prompt) {
            return (
                self.selected(x, frame, prefix, None),
                ForwardWork::field_layer(width, self.heads, mlp, batch, seq, seq, keys),
            );
        }
        let device = x.device();
        let mut work = ForwardWork::default();
        let mut outputs = Vec::with_capacity(batch);
        for (row, mask) in active.chunks_exact(len).enumerate() {
            let input = x.clone().narrow(0, row, 1);
            let selected: Vec<i64> = (0..p)
                .filter(|_| record_prompt)
                .chain(
                    mask.iter()
                        .enumerate()
                        .filter_map(|(i, &on)| on.then_some(p + i)),
                )
                .map(|i| i as i64)
                .collect();
            if selected.is_empty() {
                outputs.push(input);
                work.elided_queries += seq;
                continue;
            }
            work += ForwardWork::field_layer(width, self.heads, mlp, 1, selected.len(), seq, keys);
            let indices = Tensor::<B, 1, Int>::from_ints(selected.as_slice(), &device);
            let prefix = prefix.map(|cached| cached.row(row));
            outputs.push(self.selected(input, &frame.row(row), prefix.as_ref(), Some(indices)));
        }
        (Tensor::cat(outputs, 0), work)
    }
}

/// One local block at fine levels with a bottleneck around the wide state.
/// The prefix summary and the upsampled coarser concepts condition every
/// patch. The output lives in the original field and shares its readout.
#[derive(Module, Debug)]
pub(super) struct FineLocal<B: Backend> {
    down: Linear<B>,
    up: Linear<B>,
    local: NcmBlock<B>,
    offsets: Param<Tensor<B, 2>>,
    pub(super) start: usize,
    width: usize,
    wide: usize,
    window: usize,
    mlp_ratio: usize,
}

impl<B: Backend> FineLocal<B> {
    pub(super) fn new(
        config: &NcmGeneratorConfig,
        fine: FineLocalConfig,
        device: &B::Device,
    ) -> Result<Self> {
        Ok(Self {
            down: LinearConfig::new(config.hidden, fine.width)
                .with_bias(false)
                .init(device),
            up: LinearConfig::new(fine.width, config.hidden)
                .with_bias(false)
                .init(device),
            local: NcmBlock::new(
                fine.width,
                config.heads,
                config.mlp_ratio,
                config.layer_norm_eps,
                device,
            )?,
            offsets: Param::from_tensor(Tensor::random(
                [fine.window, fine.width],
                Distribution::Normal(0.0, 0.02),
                device,
            )),
            start: fine.start,
            width: fine.width,
            wide: config.hidden,
            window: fine.window,
            mlp_ratio: config.mlp_ratio,
        })
    }

    pub(super) fn prompt_summary(&self, context: &PromptContext<B>) -> Tensor<B, 3> {
        let [batch, p, wide] = context.embedded.dims();
        let weights: Vec<f32> = context
            .valid
            .iter()
            .enumerate()
            .map(
                |(i, &valid)| {
                    if valid {
                        1.0 / (p - i % p) as f32
                    } else {
                        0.0
                    }
                },
            )
            .collect();
        let weights = float_tensor::<B, 3>(&weights, [batch, p, 1], &context.embedded.device());
        let norm = weights.clone().sum_dim(1).clamp_min(1e-8);
        let summary = context
            .embedded
            .clone()
            .mul(weights.expand([batch, p, wide]))
            .sum_dim(1);
        self.down
            .forward(summary.div(norm.expand([batch, 1, wide])))
    }

    fn patch(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let [_, seq, width] = x.dims();
        let offsets = self
            .offsets
            .val()
            .narrow(0, 0, seq)
            .reshape([1, seq, width]);
        let input = x.add(offsets);
        self.local.forward(input.clone()).sub(input)
    }

    pub(super) fn forward(
        &self,
        state: &Tensor<B, 3>,
        summary: Option<&Tensor<B, 3>>,
    ) -> (Tensor<B, 3>, ForwardWork) {
        let [batch, len, _] = state.dims();
        let projected = self.down.forward(state.clone());
        let input = match summary {
            Some(summary) => projected.add(summary.clone()),
            None => projected,
        };
        let windows = len / self.window;
        let tail = len % self.window;
        let packed = windows * self.window;
        let local = if windows == 0 {
            self.patch(input)
        } else {
            let main = input.clone().narrow(1, 0, packed).reshape([
                batch * windows,
                self.window,
                self.width,
            ]);
            let main = self.patch(main).reshape([batch, packed, self.width]);
            if tail == 0 {
                main
            } else {
                Tensor::cat(vec![main, self.patch(input.narrow(1, packed, tail))], 1)
            }
        };
        let rows = (batch * len) as f64;
        let h = self.width as f64;
        let projection = 4.0 * rows * h * self.wide as f64;
        let linear = rows * (8.0 + 4.0 * self.mlp_ratio as f64) * h * h;
        let attention = 4.0 * h * batch as f64 * (packed * self.window + tail * tail) as f64;
        let work = ForwardWork {
            trunk_flops: projection + linear + attention,
            query_positions: batch * len,
            ..ForwardWork::default()
        };
        (state.clone().add(self.up.forward(local)), work)
    }

    pub(super) fn summary_flops(&self, batch: usize) -> f64 {
        2.0 * batch as f64 * self.width as f64 * self.wide as f64
    }
}
