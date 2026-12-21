//! Multi-source training (roadmap Phase 29): several datasets or corpora in
//! one run, mixed either by drawing each batch from one source (**mixture**)
//! or by composing every batch from all of them (**composite**).
//!
//! The weights are the whole interface. A mixture draws the source of each
//! batch from the host RNG in proportion to them -- so the draw is part of
//! the resumable state -- and a composite splits every batch between the
//! sources in proportion to them, exactly, by largest-remainder
//! apportionment. Both report where each batch came from, so a per-source
//! loss can be kept: a source whose loss never falls is invisible in the
//! aggregate and obvious here.

use anyhow::Context;
use burn::tensor::{backend::Backend, Tensor};
use rand::Rng;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

use crate::data::Batch;

/// How several sources share a run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum MixMode {
    /// Every batch comes from one source, drawn by weight.
    #[default]
    Mixture,
    /// Every batch holds a slice from every source, sized by weight.
    Composite,
}

impl MixMode {
    pub fn parse(name: &str) -> anyhow::Result<Self> {
        match name {
            "mixture" => Ok(Self::Mixture),
            "composite" => Ok(Self::Composite),
            other => anyhow::bail!("unknown mix mode {other:?}; expected mixture | composite"),
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::Mixture => "mixture",
            Self::Composite => "composite",
        }
    }
}

/// Normalized, positive weights over the sources.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MixWeights {
    weights: Vec<f64>,
}

impl MixWeights {
    /// Normalize `raw` to sum to 1. Every weight must be positive: a source
    /// with weight zero should not be listed at all.
    pub fn new(raw: &[f64]) -> anyhow::Result<Self> {
        anyhow::ensure!(!raw.is_empty(), "at least one source is needed");
        anyhow::ensure!(
            raw.iter().all(|w| w.is_finite() && *w > 0.0),
            "every source weight must be positive and finite: {raw:?}"
        );
        let total: f64 = raw.iter().sum();
        // Individually finite weights can still overflow their sum, and
        // `w / inf` is 0 for every source: a mixture that silently always
        // draws its last source.
        anyhow::ensure!(
            total.is_finite(),
            "the source weights {raw:?} sum to {total}; scale them down"
        );
        Ok(Self {
            weights: raw.iter().map(|w| w / total).collect(),
        })
    }

    pub fn uniform(n: usize) -> Self {
        let n = n.max(1);
        Self {
            weights: vec![1.0 / n as f64; n],
        }
    }

    /// `"0.7,0.3"`, or empty for uniform over `n` sources.
    pub fn parse(text: &str, n: usize) -> anyhow::Result<Self> {
        if text.trim().is_empty() {
            return Ok(Self::uniform(n));
        }
        let raw: Vec<f64> = text
            .split(',')
            .map(|s| {
                s.trim()
                    .parse::<f64>()
                    .with_context(|| format!("weight {s:?} is not a number"))
            })
            .collect::<anyhow::Result<_>>()?;
        anyhow::ensure!(
            raw.len() == n,
            "{} weight(s) given for {n} source(s)",
            raw.len()
        );
        Self::new(&raw)
    }

    /// Weights from sketched proxy-data utility (as-07): shard `s`'s weight
    /// is `exp(u_s / tau)`, normalised, where `u_s` is the EMA over proxy
    /// checkpoints of the count-sketched cosine between the shard's mean
    /// gradient and the target's. See [`sketched_utility`].
    ///
    /// A `top_k` cut in `config` zeroes the dropped shards, and
    /// [`MixWeights`] refuses zero weights (a dropped source should not be
    /// listed at all), so a top-k run reports its weights through
    /// [`sketched_utility`] and builds its mix from the survivors.
    pub fn from_sketched_utility(
        shard_grads: &[Vec<Vec<f32>>],
        target_grads: &[Vec<f32>],
        config: &SketchConfig,
    ) -> anyhow::Result<Self> {
        Self::new(&sketched_utility(shard_grads, target_grads, config)?)
    }

    /// Weights from per-field preference excesses (idea 17), in the order
    /// `excesses` are given — the order [`CorpusMix::new`] pairs with its
    /// sources. See [`preference_weights`].
    pub fn from_preference_excesses(
        excesses: &[PreferenceExcess],
        eta: f64,
        floor: f64,
    ) -> anyhow::Result<Self> {
        Self::new(&preference_weights_ordered(excesses, eta, floor)?)
    }

    pub fn len(&self) -> usize {
        self.weights.len()
    }

    pub fn is_empty(&self) -> bool {
        self.weights.is_empty()
    }

    pub fn get(&self, i: usize) -> f64 {
        self.weights[i]
    }

    pub fn as_slice(&self) -> &[f64] {
        &self.weights
    }

    /// Draw a source index by weight (inverse CDF on one uniform). A single
    /// source consumes **no** randomness, so a one-source mix draws exactly
    /// the batches the source alone would from the same stream.
    pub fn draw<R: Rng>(&self, rng: &mut R) -> usize {
        if self.weights.len() == 1 {
            return 0;
        }
        let u: f64 = rng.random::<f64>();
        let mut acc = 0.0;
        for (i, w) in self.weights.iter().enumerate() {
            acc += w;
            if u < acc {
                return i;
            }
        }
        self.weights.len() - 1
    }

    /// Split `batch` items between the sources in proportion to the weights,
    /// exactly: floors first, then the remainder to the largest fractional
    /// parts (Hamilton's apportionment). The slices always sum to `batch`.
    pub fn split(&self, batch: usize) -> Vec<usize> {
        let exact: Vec<f64> = self.weights.iter().map(|w| w * batch as f64).collect();
        let mut slices: Vec<usize> = exact.iter().map(|e| e.floor() as usize).collect();
        let mut remainder = batch - slices.iter().sum::<usize>();
        let mut order: Vec<usize> = (0..self.weights.len()).collect();
        order.sort_by(|a, b| {
            let fa = exact[*a] - exact[*a].floor();
            let fb = exact[*b] - exact[*b].floor();
            fb.partial_cmp(&fa)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(b))
        });
        for i in order {
            if remainder == 0 {
                break;
            }
            slices[i] += 1;
            remainder -= 1;
        }
        slices
    }
}

// ---------------------------------------------------------------------------
// Sketched proxy-data utility (as-07) and preference-weighted mixture
// weights (idea 17). Both produce the `MixWeights` a `CorpusMix` is built
// from; neither touches a corpus file, so a caller that already holds
// per-shard / per-field numbers on the host can score a mixture without
// reopening anything.
// ---------------------------------------------------------------------------

fn default_sketch_m() -> usize {
    256
}

fn default_sketch_ema() -> f64 {
    0.5
}

fn default_sketch_tau() -> f64 {
    0.25
}

/// Settings for the count-sketch in [`sketched_utility`].
///
/// Every field carries a serde default, so a config written before this
/// scorer existed still parses with the documented defaults.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SketchConfig {
    /// Sketch width `m`: each gradient coordinate is hashed to one of `m`
    /// buckets with a Rademacher sign. Default 256 (the as-07 setting).
    #[serde(default = "default_sketch_m")]
    pub m: usize,
    /// EMA decay over checkpoints, in `[0, 1)`: the utility of a shard is
    /// `u <- ema * u + (1 - ema) * cos_c`, seeded with the first
    /// checkpoint's cosine. `0` keeps only the last checkpoint.
    #[serde(default = "default_sketch_ema")]
    pub ema: f64,
    /// Seed of the hash sketch. The same sketch is applied to every shard
    /// and target vector, which is what makes their sketched cosines
    /// comparable; different seeds draw different sketches.
    #[serde(default)]
    pub seed: u64,
    /// Temperature `tau > 0` of the weights `pi_s ∝ exp(u_s / tau)`.
    #[serde(default = "default_sketch_tau")]
    pub tau: f64,
    /// Keep only the `top_k` highest-utility shards (others get weight 0),
    /// or `None` to weight every shard.
    #[serde(default)]
    pub top_k: Option<usize>,
}

impl Default for SketchConfig {
    fn default() -> Self {
        Self {
            m: default_sketch_m(),
            ema: default_sketch_ema(),
            seed: 0,
            tau: default_sketch_tau(),
            top_k: None,
        }
    }
}

impl SketchConfig {
    /// A validated config; every field is named in the error that refuses it.
    pub fn new(m: usize, ema: f64, seed: u64, tau: f64) -> anyhow::Result<Self> {
        let config = Self {
            m,
            ema,
            seed,
            tau,
            top_k: None,
        };
        config.validate()?;
        Ok(config)
    }

    /// Check every field, naming the one at fault.
    pub fn validate(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.m >= 1,
            "sketch width m must be at least 1, got {}",
            self.m
        );
        anyhow::ensure!(
            self.ema >= 0.0 && self.ema < 1.0,
            "sketch EMA decay ema must be in [0, 1), got {}",
            self.ema
        );
        anyhow::ensure!(
            self.tau > 0.0 && self.tau.is_finite(),
            "sketch temperature tau must be positive and finite, got {}",
            self.tau
        );
        if let Some(top_k) = self.top_k {
            anyhow::ensure!(
                top_k >= 1,
                "sketch top_k must be at least 1 when set, got {top_k}"
            );
        }
        Ok(())
    }
}

/// SplitMix64-style mixing of `(seed, index)`: platform-independent, so a
/// sketch made in one process is the sketch made in another.
fn sketch_mix(seed: u64, index: usize) -> u64 {
    let mut x = seed ^ (index as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Count-sketch one gradient vector: coordinate `i` adds `sign(i) * v[i]` to
/// bucket `hash(i) mod m`, both seeded by `config.seed`. Deterministic for a
/// given `(vector, config)`; the sketch is linear, so the sketched inner
/// product is an unbiased estimate of the true one.
pub fn sketch_vector(vector: &[f32], config: &SketchConfig) -> anyhow::Result<Vec<f32>> {
    config.validate()?;
    anyhow::ensure!(
        !vector.is_empty(),
        "gradient vector must be non-empty to sketch"
    );
    let mut sketched = vec![0.0f32; config.m];
    for (i, &value) in vector.iter().enumerate() {
        anyhow::ensure!(
            value.is_finite(),
            "gradient vector coordinate {i} is not finite: {value}"
        );
        let hash = sketch_mix(config.seed, i);
        let bucket = (hash % config.m as u64) as usize;
        let sign = if hash >> 63 == 1 { -1.0f32 } else { 1.0f32 };
        if let Some(slot) = sketched.get_mut(bucket) {
            *slot += sign * value;
        }
    }
    Ok(sketched)
}

/// Cosine of two host vectors, in `[-1, 1]`.
///
/// # Errors
///
/// Dimension mismatch, a non-finite coordinate, or a zero-norm vector (whose
/// cosine is undefined rather than 0) — each naming the offending side.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> anyhow::Result<f64> {
    anyhow::ensure!(
        a.len() == b.len(),
        "cosine needs matching dimensions, got {} and {}",
        a.len(),
        b.len()
    );
    anyhow::ensure!(!a.is_empty(), "cosine needs non-empty vectors");
    let mut dot = 0.0f64;
    let mut norm_a = 0.0f64;
    let mut norm_b = 0.0f64;
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        anyhow::ensure!(
            x.is_finite() && y.is_finite(),
            "cosine coordinate {i} is not finite: {x} / {y}"
        );
        dot += f64::from(x) * f64::from(y);
        norm_a += f64::from(x) * f64::from(x);
        norm_b += f64::from(y) * f64::from(y);
    }
    anyhow::ensure!(
        norm_a > 0.0,
        "cosine is undefined for a zero-norm first vector"
    );
    anyhow::ensure!(
        norm_b > 0.0,
        "cosine is undefined for a zero-norm second vector"
    );
    Ok(dot / (norm_a.sqrt() * norm_b.sqrt()))
}

/// Per-shard sketched utilities `u_s` (as-07): at each proxy checkpoint `c`,
/// sketch the shard's mean gradient and the target's with the one config
/// sketch and take their cosine; `u_s` is the EMA of those cosines over
/// checkpoints (`config.ema`, seeded at the first checkpoint).
///
/// `shard_grads[s][c]` is shard `s`'s mean gradient at checkpoint `c`;
/// `target_grads[c]` is the target's. Every shard must have the same number
/// of checkpoints as the target, and every vector the same dimension.
///
/// # Errors
///
/// Empty inputs, a checkpoint-count or dimension mismatch, a non-finite
/// coordinate, a zero-norm (sketched) gradient, or an invalid
/// [`SketchConfig`] — each naming the shard / checkpoint at fault.
pub fn sketched_utilities(
    shard_grads: &[Vec<Vec<f32>>],
    target_grads: &[Vec<f32>],
    config: &SketchConfig,
) -> anyhow::Result<Vec<f64>> {
    config.validate()?;
    anyhow::ensure!(
        !shard_grads.is_empty(),
        "sketched utility needs at least one shard"
    );
    anyhow::ensure!(
        !target_grads.is_empty(),
        "sketched utility needs at least one target checkpoint"
    );
    let checkpoints = target_grads.len();
    let dim = target_grads
        .first()
        .context("target_grads has a first checkpoint")?
        .len();
    anyhow::ensure!(dim >= 1, "target checkpoint 0 gradient must be non-empty");
    for (c, target) in target_grads.iter().enumerate() {
        anyhow::ensure!(
            target.len() == dim,
            "target checkpoint {c} gradient has dimension {}, expected {dim}",
            target.len()
        );
    }
    for (s, shard) in shard_grads.iter().enumerate() {
        anyhow::ensure!(
            shard.len() == checkpoints,
            "shard {s} has {} checkpoint(s), target has {checkpoints}",
            shard.len()
        );
        for (c, grad) in shard.iter().enumerate() {
            anyhow::ensure!(
                grad.len() == dim,
                "shard {s} checkpoint {c} gradient has dimension {}, expected {dim}",
                grad.len()
            );
        }
    }
    let sketched_targets: Vec<Vec<f32>> = target_grads
        .iter()
        .map(|target| sketch_vector(target, config))
        .collect::<anyhow::Result<_>>()?;
    let mut utilities = Vec::with_capacity(shard_grads.len());
    for (s, shard) in shard_grads.iter().enumerate() {
        let mut utility = 0.0f64;
        for (c, grad) in shard.iter().enumerate() {
            let sketched = sketch_vector(grad, config)?;
            let sketched_target = sketched_targets
                .get(c)
                .context("a sketched target vanished between checkpoints")?;
            let cos = cosine_similarity(&sketched, sketched_target)
                .with_context(|| format!("sketched cosine of shard {s} at checkpoint {c}"))?;
            utility = if c == 0 {
                cos
            } else {
                config.ema * utility + (1.0 - config.ema) * cos
            };
        }
        utilities.push(utility);
    }
    Ok(utilities)
}

/// Mixture weights `pi ∝ exp(u / tau)` from utilities `u`, normalised to
/// sum to 1, computed max-shifted so no utility overflows. With `top_k`,
/// only the `top_k` largest utilities keep weight (ties to the lower index)
/// and the rest are exactly 0.
pub fn utility_weights(
    utilities: &[f64],
    tau: f64,
    top_k: Option<usize>,
) -> anyhow::Result<Vec<f64>> {
    anyhow::ensure!(
        !utilities.is_empty(),
        "utility weights need at least one utility"
    );
    anyhow::ensure!(
        tau > 0.0 && tau.is_finite(),
        "utility temperature tau must be positive and finite, got {tau}"
    );
    for (s, &u) in utilities.iter().enumerate() {
        anyhow::ensure!(
            u.is_finite(),
            "utility of shard {s} must be finite, got {u}"
        );
    }
    if let Some(k) = top_k {
        anyhow::ensure!(
            k >= 1 && k <= utilities.len(),
            "top_k must be in 1..={}, got {k}",
            utilities.len()
        );
    }
    let mut order: Vec<usize> = (0..utilities.len()).collect();
    order.sort_by(|&a, &b| {
        utilities[b]
            .partial_cmp(&utilities[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    let mut keep = vec![true; utilities.len()];
    if let Some(k) = top_k {
        keep.iter_mut().for_each(|slot| *slot = false);
        for &index in order.iter().take(k) {
            if let Some(slot) = keep.get_mut(index) {
                *slot = true;
            }
        }
    }
    let max = utilities
        .iter()
        .copied()
        .zip(&keep)
        .filter(|(_, kept)| **kept)
        .map(|(u, _)| u)
        .fold(f64::NEG_INFINITY, f64::max);
    anyhow::ensure!(max.is_finite(), "kept utilities have no finite maximum");
    let mut weights: Vec<f64> = utilities
        .iter()
        .zip(&keep)
        .map(|(&u, &kept)| if kept { ((u - max) / tau).exp() } else { 0.0 })
        .collect();
    let total: f64 = weights.iter().sum();
    anyhow::ensure!(
        total > 0.0 && total.is_finite(),
        "utility weights sum to {total}; utilities are {utilities:?}"
    );
    for w in &mut weights {
        *w /= total;
    }
    Ok(weights)
}

/// Sketched-utility mixture weights (as-07): [`sketched_utilities`]
/// composed with [`utility_weights`] at `config.tau` / `config.top_k`, so
/// the result sums to 1 and is ready for [`MixWeights::new`] or a
/// `dblocks corpus mix --weights` file.
pub fn sketched_utility(
    shard_grads: &[Vec<Vec<f32>>],
    target_grads: &[Vec<f32>],
    config: &SketchConfig,
) -> anyhow::Result<Vec<f64>> {
    let utilities = sketched_utilities(shard_grads, target_grads, config)?;
    if let Some(k) = config.top_k {
        anyhow::ensure!(
            k >= 1 && k <= utilities.len(),
            "sketch top_k must be in 1..={}, got {k}",
            utilities.len()
        );
    }
    utility_weights(&utilities, config.tau, config.top_k)
}

/// One field's preference signal (idea 17): the per-pair scores whose mean
/// is the field's excess
/// `e_f = E_pairs[log sigma(beta * (Delta_ref - Delta_theta))]`.
/// The `log sigma(...)` is applied by whoever sampled the pairs — or by
/// [`PreferenceExcess::from_raw_margins`] from raw margins — so this type
/// only ever holds values on the log-sigmoid scale, one per pair.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PreferenceExcess {
    /// Field name, the key of the returned weight map. Non-empty, unique
    /// across one [`preference_weights`] call.
    pub field: String,
    /// Per-pair `log sigma(...)` margins. Non-empty and finite; their mean
    /// is the excess.
    pub margins: Vec<f64>,
}

impl PreferenceExcess {
    /// A validated excess from per-pair log-sigmoid margins.
    pub fn new(field: impl Into<String>, margins: Vec<f64>) -> anyhow::Result<Self> {
        let excess = Self {
            field: field.into(),
            margins,
        };
        excess.validate()?;
        Ok(excess)
    }

    /// A validated excess from one precomputed value: the mean of a
    /// one-element margin list is that value.
    pub fn from_excess(field: impl Into<String>, excess: f64) -> anyhow::Result<Self> {
        Self::new(field, vec![excess])
    }

    /// A validated excess from raw per-pair margins `Delta_ref - Delta_theta`
    /// at inverse temperature `beta`: each margin `m` is stored as
    /// `log sigma(beta * m)`, computed stably for large `|beta * m|`.
    pub fn from_raw_margins(
        field: impl Into<String>,
        raw_margins: &[f64],
        beta: f64,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            beta > 0.0 && beta.is_finite(),
            "preference beta must be positive and finite, got {beta}"
        );
        let mut margins = Vec::with_capacity(raw_margins.len());
        for (i, &raw) in raw_margins.iter().enumerate() {
            anyhow::ensure!(
                raw.is_finite(),
                "raw preference margin {i} must be finite, got {raw}"
            );
            margins.push(log_sigmoid(beta * raw));
        }
        Self::new(field, margins)
    }

    /// Check the field name and margins, naming the field at fault.
    pub fn validate(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            !self.field.is_empty(),
            "preference excess field name must be non-empty"
        );
        anyhow::ensure!(
            !self.margins.is_empty(),
            "preference excess of field '{}' needs at least one pair margin",
            self.field
        );
        for (i, &margin) in self.margins.iter().enumerate() {
            anyhow::ensure!(
                margin.is_finite(),
                "preference margin {i} of field '{}' must be finite, got {margin}",
                self.field
            );
        }
        Ok(())
    }

    /// The excess `e_f`: the mean of the per-pair log-sigmoid margins.
    pub fn excess(&self) -> anyhow::Result<f64> {
        self.validate()?;
        Ok(self.margins.iter().sum::<f64>() / self.margins.len() as f64)
    }
}

/// `log sigma(x)` without overflow for large `|x|`.
fn log_sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        -(1.0 + (-x).exp()).ln()
    } else {
        x - (1.0 + x.exp()).ln()
    }
}

/// Ordered preference weights behind [`preference_weights`]: the
/// exponentiated-gradient step `lambda_f ∝ exp(eta * e_f)` from a uniform
/// prior, normalised in log space exactly as the field-DRO step in
/// `ncm::tokenizer::train` normalises (`log-sum-exp`, max-shifted), then
/// floored toward the uniform share: `pi = (1 - floor) * lambda +
/// floor / n`, the same `field_mixture` shape that module applies with a
/// size share in place of the uniform one. Every weight is therefore at
/// least `floor / n` (up to rounding) and the weights sum to 1.
fn preference_weights_ordered(
    excesses: &[PreferenceExcess],
    eta: f64,
    floor: f64,
) -> anyhow::Result<Vec<f64>> {
    anyhow::ensure!(
        eta > 0.0 && eta.is_finite(),
        "preference eta must be positive and finite, got {eta}"
    );
    anyhow::ensure!(
        (0.0..1.0).contains(&floor),
        "preference floor must be in [0, 1), got {floor}"
    );
    anyhow::ensure!(
        !excesses.is_empty(),
        "preference weights need at least one field"
    );
    let mut seen: BTreeSet<&str> = BTreeSet::new();
    let mut log_weights = Vec::with_capacity(excesses.len());
    for excess in excesses {
        excess.validate()?;
        anyhow::ensure!(
            seen.insert(excess.field.as_str()),
            "preference field '{}' is given twice",
            excess.field
        );
        log_weights.push(eta * excess.excess()?);
    }
    let max = log_weights
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    anyhow::ensure!(max.is_finite(), "preference log weights are not finite");
    let lse = max
        + log_weights
            .iter()
            .map(|w| (w - max).exp())
            .sum::<f64>()
            .ln();
    let n = excesses.len() as f64;
    let mut weights: Vec<f64> = log_weights
        .iter()
        .map(|w| (1.0 - floor) * (w - lse).exp() + floor / n)
        .collect();
    let total: f64 = weights.iter().sum();
    anyhow::ensure!(
        total > 0.0 && total.is_finite(),
        "preference weights sum to {total}"
    );
    for w in &mut weights {
        *w /= total;
    }
    Ok(weights)
}

/// Preference-weighted field mixture weights (idea 17), keyed by field in
/// sorted order: DoReMi's exponentiated-gradient update with the excess
/// loss replaced by the preference excess `e_f` (see [`PreferenceExcess`]),
/// floored toward uniform so no field ever leaves the mixture.
///
/// # Errors
///
/// `eta <= 0` or non-finite, `floor` outside `[0, 1)`, no fields, a
/// duplicate or empty field name, or an empty / non-finite margin list —
/// each naming the field at fault.
pub fn preference_weights(
    excesses: &[PreferenceExcess],
    eta: f64,
    floor: f64,
) -> anyhow::Result<BTreeMap<String, f64>> {
    let weights = preference_weights_ordered(excesses, eta, floor)?;
    let mut out = BTreeMap::new();
    for (excess, weight) in excesses.iter().zip(&weights) {
        out.insert(excess.field.clone(), *weight);
    }
    Ok(out)
}

/// How many items of a batch came from each source.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BatchOrigin {
    pub counts: Vec<usize>,
}

impl BatchOrigin {
    /// A whole batch from one source.
    pub fn single(source: usize, sources: usize, batch: usize) -> Self {
        let mut counts = vec![0; sources];
        counts[source] = batch;
        Self { counts }
    }

    /// The source that supplied the batch, when exactly one did.
    pub fn sole_source(&self) -> Option<usize> {
        let mut found = None;
        for (i, c) in self.counts.iter().enumerate() {
            if *c > 0 {
                if found.is_some() {
                    return None;
                }
                found = Some(i);
            }
        }
        found
    }

    pub fn total(&self) -> usize {
        self.counts.iter().sum()
    }
}

/// Concatenate batches from several sources along the batch axis, in order.
pub fn concat_batches<B: Backend>(parts: Vec<Batch<B>>) -> anyhow::Result<Batch<B>> {
    let mut parts = parts.into_iter().filter(|b| b.batch_size() > 0);
    let first = parts
        .next()
        .context("a composite batch needs at least one non-empty part")?;
    let Some(second) = parts.next() else {
        return Ok(first);
    };
    let (mut pixels, mut labels) = (
        vec![first.pixel_values, second.pixel_values],
        vec![first.labels, second.labels],
    );
    for b in parts {
        pixels.push(b.pixel_values);
        labels.push(b.labels);
    }
    Ok(Batch {
        pixel_values: Tensor::cat(pixels, 0),
        labels: Tensor::cat(labels, 0),
    })
}

/// Per-source loss bookkeeping for the end-of-run report.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SourceStats {
    pub names: Vec<String>,
    pub batches: Vec<usize>,
    pub samples: Vec<usize>,
    loss_sum: Vec<f64>,
    /// Per source, the sum of its batch shares (`count / batch total`): the
    /// weight the share-weighted `loss_sum` is normalized by. Absent from
    /// sidecars written before it existed; [`Self::record`] back-fills it from
    /// `batches` (exact for mixture-mode history, where every share is 1).
    #[serde(default)]
    share_sum: Vec<f64>,
}

impl SourceStats {
    pub fn new(names: Vec<String>) -> Self {
        let n = names.len();
        Self {
            names,
            batches: vec![0; n],
            samples: vec![0; n],
            loss_sum: vec![0.0; n],
            share_sum: vec![0.0; n],
        }
    }

    /// Attribute a step's loss to the sources its batch came from, weighted
    /// by their share of the batch. A composite batch's loss is one number;
    /// it is credited to every contributing source in proportion.
    pub fn record(&mut self, origin: &BatchOrigin, loss: f32) {
        if self.names.is_empty() || !loss.is_finite() {
            return;
        }
        // A sidecar from before `share_sum` existed (or a hand-built value)
        // can carry shorter vectors than `names`; grow them rather than index
        // past the end.
        let n = self.names.len();
        if self.share_sum.len() < n {
            let mut back_filled: Vec<f64> = self.batches.iter().map(|b| *b as f64).collect();
            back_filled.resize(n, 0.0);
            self.share_sum = back_filled;
        }
        self.batches.resize(n.max(self.batches.len()), 0);
        self.samples.resize(n.max(self.samples.len()), 0);
        self.loss_sum.resize(n.max(self.loss_sum.len()), 0.0);
        let total = origin.total().max(1) as f64;
        for (i, count) in origin.counts.iter().enumerate() {
            if *count == 0 || i >= n {
                continue;
            }
            let share = *count as f64 / total;
            self.batches[i] += 1;
            self.samples[i] += count;
            self.loss_sum[i] += f64::from(loss) * share;
            self.share_sum[i] += share;
        }
    }

    /// Mean loss attributed to source `i`: the share-weighted mean of the
    /// losses of the batches it contributed to.
    ///
    /// The share-weighted sum is divided by the summed shares, not by the
    /// batch count. Dividing by the count reported a source holding a quarter
    /// of every composite batch at a quarter of the batch loss, so a minority
    /// source looked four times better trained than it was; a composite run
    /// with one loss per batch genuinely cannot tell its sources apart, and
    /// now says so by reporting the same mean for each.
    pub fn mean_loss(&self, i: usize) -> f32 {
        if self.batches.get(i).copied().unwrap_or(0) == 0 {
            return 0.0;
        }
        let loss = self.loss_sum.get(i).copied().unwrap_or(0.0);
        // Old sidecars without `share_sum` fall back to the batch count.
        let weight = self
            .share_sum
            .get(i)
            .copied()
            .filter(|w| *w > 0.0)
            .unwrap_or(self.batches[i] as f64);
        (loss / weight) as f32
    }

    pub fn is_multi(&self) -> bool {
        self.names.len() > 1
    }

    pub fn render(&self) -> String {
        let mut out = format!(
            "{:<32} {:>8} {:>10} {:>12}\n",
            "source", "batches", "samples", "mean loss"
        );
        out.push_str(&"-".repeat(66));
        out.push('\n');
        for (i, name) in self.names.iter().enumerate() {
            out.push_str(&format!(
                "{:<32} {:>8} {:>10} {:>12.4}\n",
                name,
                self.batches[i],
                self.samples[i],
                self.mean_loss(i)
            ));
        }
        out
    }
}

/// Windows plus, when any source is labeled, one penalty-weight row per window.
pub type WeightedWindows = (Vec<Vec<u16>>, Option<Vec<Vec<f32>>>);

/// The penalty weight a grade charges its token with. `Neutral` and the
/// positive grades charge nothing; the negative ones charge their own strength.
#[must_use]
fn grade_charge(value: i8) -> f32 {
    crate::grade::Grade::from_quantized(value).map_or(0.0, crate::grade::Grade::charge_weight)
}

/// The value a grade writes into the loss mask. A masked-off position cannot be
/// charged (the loss derives charges as `(weight > 0) * mask`), so only
/// `PartiallyCorrect` departs from full credit.
#[must_use]
fn grade_scale(value: i8) -> f32 {
    crate::grade::Grade::from_quantized(value).map_or(1.0, crate::grade::Grade::supervision_scale)
}

/// [`WeightedWindows`] plus where the windows came from.
pub type MixedWindows = (Vec<Vec<u16>>, Option<Vec<Vec<f32>>>, BatchOrigin);

pub type MaskedWindows = (
    Vec<Vec<u16>>,
    Option<Vec<Vec<f32>>>,
    Option<Vec<Vec<f32>>>,
    BatchOrigin,
);

/// Token windows with the per-token weights and mask floats that are optional
/// even when requested: a source with no labels, or no mask sidecar, yields
/// `None` rather than fabricated zeros. [`MaskedWindows`] adds the provenance
/// a mixed batch carries and this one does not.
pub type SidedWindows = (Vec<Vec<u16>>, Option<Vec<Vec<f32>>>, Option<Vec<Vec<f32>>>);

/// Several corpora in one LM run (roadmap 29.1): the token-side counterpart
/// of the dataset mix. Borrowed, so the caller keeps ownership of each corpus
/// and its labels.
pub struct CorpusMix<'a> {
    sources: Vec<&'a mut crate::corpus::TokenCorpus>,
    names: Vec<String>,
    weights: MixWeights,
    mode: MixMode,
    /// Per source: its label -> penalty-weight table, when it has labels open.
    tables: Vec<Option<[f32; 256]>>,
    masks: Vec<bool>,
    /// Per source: whether its supervision-grade sidecar is open.
    grades: Vec<bool>,
}

impl<'a> CorpusMix<'a> {
    pub fn new(
        sources: Vec<&'a mut crate::corpus::TokenCorpus>,
        weights: MixWeights,
        mode: MixMode,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(!sources.is_empty(), "at least one corpus is needed");
        anyhow::ensure!(
            weights.len() == sources.len(),
            "{} weight(s) for {} corpora",
            weights.len(),
            sources.len()
        );
        let mut tables = Vec::with_capacity(sources.len());
        let mut masks = Vec::with_capacity(sources.len());
        let mut grades = Vec::with_capacity(sources.len());
        let mut names = Vec::with_capacity(sources.len());
        for c in &sources {
            tables.push(if c.has_labels() {
                Some(c.manifest()?.weight_table())
            } else {
                None
            });
            masks.push(c.has_mask());
            grades.push(c.has_grades());
            names.push(c.path().display().to_string());
        }
        Ok(Self {
            sources,
            names,
            weights,
            mode,
            tables,
            masks,
            grades,
        })
    }

    /// One corpus, no mixing: what every earlier run was.
    pub fn single(corpus: &'a mut crate::corpus::TokenCorpus) -> anyhow::Result<Self> {
        Self::new(vec![corpus], MixWeights::uniform(1), MixMode::Mixture)
    }

    pub fn len(&self) -> usize {
        self.sources.len()
    }

    pub fn is_empty(&self) -> bool {
        self.sources.is_empty()
    }

    pub fn names(&self) -> &[String] {
        &self.names
    }

    pub fn mode(&self) -> MixMode {
        self.mode
    }

    pub fn weights(&self) -> &MixWeights {
        &self.weights
    }

    /// Whether any source has labels open (the batch then carries penalty
    /// weights, zero for windows from unlabeled sources).
    pub fn any_labels(&self) -> bool {
        self.tables.iter().any(Option::is_some)
    }

    pub fn any_masks(&self) -> bool {
        self.masks.iter().any(|enabled| *enabled)
    }

    /// Whether any source has grades open. Grades ride on the two channels the
    /// loss already reads — the penalty weight and the loss mask — so a batch
    /// carries them whenever any source does.
    pub fn any_grades(&self) -> bool {
        self.grades.iter().any(|enabled| *enabled)
    }

    /// Whether a batch must carry penalty weights: from labels, from grades,
    /// or from both.
    pub fn any_weights(&self) -> bool {
        self.any_labels() || self.any_grades()
    }

    pub fn total_tokens(&self) -> usize {
        self.sources.iter().map(|c| c.len()).sum()
    }

    /// The first source's path -- what a single-corpus run reports.
    pub fn primary_path(&self) -> &std::path::Path {
        self.sources[0].path()
    }

    /// Identity of every source's bytes (corpus, and labels when open).
    pub fn identities(&self) -> anyhow::Result<Vec<crate::checkpoint::DatasetIdentity>> {
        self.sources
            .iter()
            .map(|c| {
                let mut paths = vec![c.path().to_path_buf()];
                if c.has_labels() {
                    paths.push(crate::corpus::labels_path(c.path()));
                    paths.push(crate::corpus::manifest_path(c.path()));
                }
                if c.has_mask() {
                    paths.push(crate::corpus::mask_path(c.path()));
                }
                if c.has_grades() {
                    paths.push(crate::grade::grades_path(c.path()));
                }
                crate::checkpoint::DatasetIdentity::of_paths(&paths, c.sampling_identity())
            })
            .collect()
    }

    fn draw_from(
        &mut self,
        source: usize,
        count: usize,
        context: usize,
        rng: &mut impl Rng,
        want_weights: bool,
    ) -> anyhow::Result<WeightedWindows> {
        let table = self.tables[source];
        let corpus = &mut self.sources[source];
        match table {
            Some(table) if want_weights => {
                let (windows, labels) = corpus.sample_batch_labeled(count, context, rng)?;
                let rows = labels
                    .iter()
                    .map(|row| row.iter().map(|l| table[usize::from(*l)]).collect())
                    .collect();
                Ok((windows, Some(rows)))
            }
            _ => {
                let windows = corpus.sample_batch(count, context, rng)?;
                let rows =
                    want_weights.then(|| windows.iter().map(|w| vec![0.0f32; w.len()]).collect());
                Ok((windows, rows))
            }
        }
    }

    fn draw_from_masked(
        &mut self,
        source: usize,
        count: usize,
        context: usize,
        rng: &mut impl Rng,
        want_weights: bool,
        want_masks: bool,
    ) -> anyhow::Result<SidedWindows> {
        let table = self.tables[source];
        let source_masks = self.masks[source];
        let graded = self.grades[source];
        let corpus = &mut self.sources[source];
        let (windows, labels, masks, grades) = corpus.sample_batch_with_sides(
            count,
            context,
            want_weights && table.is_some(),
            want_masks && source_masks,
            graded,
            rng,
        )?;
        // A grade is an opinion about one token, and the loss reads opinions
        // through exactly two channels: how hard to charge the token, and how
        // much of it to learn. Resolve them before anything else.
        let (charges, scales) = match &grades {
            None => (None, None),
            Some(rows) => (
                Some(
                    rows.iter()
                        .map(|row| {
                            row.iter()
                                .map(|value| grade_charge(*value))
                                .collect::<Vec<f32>>()
                        })
                        .collect::<Vec<_>>(),
                ),
                Some(
                    rows.iter()
                        .map(|row| {
                            row.iter()
                                .map(|value| grade_scale(*value))
                                .collect::<Vec<f32>>()
                        })
                        .collect::<Vec<_>>(),
                ),
            ),
        };
        let weights = want_weights.then(|| {
            let base: Vec<Vec<f32>> = match (labels, table) {
                (Some(rows), Some(table)) => rows
                    .into_iter()
                    .map(|row| {
                        row.into_iter()
                            .map(|label| table[usize::from(label)])
                            .collect()
                    })
                    .collect(),
                // Labels without a category table cannot be priced. Returning
                // the zero weights of an unlabeled source is the honest answer:
                // the tokens are still trained on, just not charged, and the
                // sidecar that carries no table never invents a weight.
                (Some(_), None) | (None, _) => {
                    windows.iter().map(|row| vec![0.0; row.len()]).collect()
                }
            };
            // A token is charged by whichever signal is louder — the rule that
            // fired on it, or the grade recorded for it. Neither can silence the
            // other, so adding a half-filled grade sidecar to a labeled corpus
            // can only ever add supervision.
            match charges {
                Some(rows) => base
                    .into_iter()
                    .zip(rows)
                    .map(|(row, charges)| {
                        row.into_iter()
                            .zip(charges)
                            .map(|(w, c)| w.max(c))
                            .collect()
                    })
                    .collect(),
                None => base,
            }
        });
        let masks = want_masks.then(|| {
            let base =
                masks.unwrap_or_else(|| windows.iter().map(|row| vec![1u8; row.len()]).collect());
            match scales {
                None => base
                    .into_iter()
                    .map(|row| {
                        row.into_iter()
                            .map(|value| if value == 0 { 0.0 } else { 1.0 })
                            .collect()
                    })
                    .collect(),
                Some(rows) => base
                    .into_iter()
                    .zip(rows)
                    .map(|(row, scales)| {
                        row.iter()
                            .zip(scales)
                            .map(|(value, scale)| if *value == 0 { 0.0 } else { scale })
                            .collect()
                    })
                    .collect(),
            }
        });
        Ok((windows, weights, masks))
    }

    pub fn sample_with_masks<R: Rng>(
        &mut self,
        batch: usize,
        context: usize,
        rng: &mut R,
    ) -> anyhow::Result<MaskedWindows> {
        let want_weights = self.any_weights();
        let want_masks = self.any_masks() || self.any_grades();
        match self.mode {
            MixMode::Mixture => {
                let source = self.weights.draw(rng);
                let (windows, weights, masks) =
                    self.draw_from_masked(source, batch, context, rng, want_weights, want_masks)?;
                Ok((
                    windows,
                    weights,
                    masks,
                    BatchOrigin::single(source, self.sources.len(), batch),
                ))
            }
            MixMode::Composite => {
                let slices = self.weights.split(batch);
                let mut windows = Vec::with_capacity(batch);
                let mut weights: Option<Vec<Vec<f32>>> = want_weights.then(Vec::new);
                let mut masks: Option<Vec<Vec<f32>>> = want_masks.then(Vec::new);
                for (source, count) in slices.iter().enumerate() {
                    if *count == 0 {
                        continue;
                    }
                    let (w, wt, mt) = self.draw_from_masked(
                        source,
                        *count,
                        context,
                        rng,
                        want_weights,
                        want_masks,
                    )?;
                    windows.extend(w);
                    if let (Some(acc), Some(rows)) = (weights.as_mut(), wt) {
                        acc.extend(rows);
                    }
                    if let (Some(acc), Some(rows)) = (masks.as_mut(), mt) {
                        acc.extend(rows);
                    }
                }
                Ok((windows, weights, masks, BatchOrigin { counts: slices }))
            }
        }
    }

    /// A batch of `batch` windows of `context + 1` tokens: from one source
    /// drawn by weight (mixture) or sliced from every source (composite).
    /// Returns the windows, the penalty-weight rows when any source is
    /// labeled, and where the windows came from.
    pub fn sample<R: Rng>(
        &mut self,
        batch: usize,
        context: usize,
        rng: &mut R,
    ) -> anyhow::Result<MixedWindows> {
        anyhow::ensure!(
            !self.any_grades(),
            "a graded corpus must be sampled with `sample_with_masks`: a +0.5 grade rides on the loss-mask channel, which this path does not carry"
        );
        let want_weights = self.any_labels();
        match self.mode {
            MixMode::Mixture => {
                let source = self.weights.draw(rng);
                let (windows, rows) = self.draw_from(source, batch, context, rng, want_weights)?;
                Ok((
                    windows,
                    rows,
                    BatchOrigin::single(source, self.sources.len(), batch),
                ))
            }
            MixMode::Composite => {
                let slices = self.weights.split(batch);
                let mut windows = Vec::with_capacity(batch);
                let mut rows: Option<Vec<Vec<f32>>> = want_weights.then(Vec::new);
                for (source, count) in slices.iter().enumerate() {
                    if *count == 0 {
                        continue;
                    }
                    let (w, r) = self.draw_from(source, *count, context, rng, want_weights)?;
                    windows.extend(w);
                    if let (Some(acc), Some(r)) = (rows.as_mut(), r) {
                        acc.extend(r);
                    }
                }
                Ok((windows, rows, BatchOrigin { counts: slices }))
            }
        }
    }
}

/// `[batch, n]` penalty weights from already-resolved rows (one per window).
pub fn weight_rows<B: Backend>(rows: &[Vec<f32>], device: &B::Device) -> Tensor<B, 2> {
    let batch = rows.len();
    let n = rows.first().map_or(0, Vec::len);
    let flat: Vec<f32> = rows
        .iter()
        .flat_map(|r| {
            // audit-allow: length precondition: rows are produced by the corpus/mix pipeline with the one configured window length; mismatch is a programming error
            assert_eq!(r.len(), n, "every weight row must be the window length");
            r.iter().copied()
        })
        .collect();
    Tensor::<B, 1>::from_floats(flat.as_slice(), device).reshape([batch, n])
}

pub fn mask_rows<B: Backend>(rows: &[Vec<f32>], device: &B::Device) -> Tensor<B, 2> {
    weight_rows(rows, device)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use std::path::{Path, PathBuf};

    #[test]
    fn test_weights_normalize_split_exactly_and_draw_by_weight() -> anyhow::Result<()> {
        let w = MixWeights::new(&[3.0, 1.0])?;
        assert_eq!(w.as_slice(), &[0.75, 0.25]);
        assert_eq!(w.split(8), vec![6, 2]);
        assert_eq!(
            w.split(7),
            vec![5, 2],
            "the remainder goes to the larger fractional part"
        );
        assert_eq!(w.split(1), vec![1, 0]);
        assert_eq!(MixWeights::uniform(3).split(10).iter().sum::<usize>(), 10);
        assert_eq!(MixWeights::parse("", 2)?, MixWeights::uniform(2));
        assert!(
            MixWeights::parse("1,0", 2).is_err(),
            "zero weights are refused"
        );
        assert!(MixWeights::parse("1,2,3", 2).is_err());

        let mut rng = rand_chacha::ChaCha12Rng::seed_from_u64(1);
        let mut counts = [0usize; 2];
        for _ in 0..4000 {
            counts[w.draw(&mut rng)] += 1;
        }
        let share = counts[0] as f64 / 4000.0;
        assert!((share - 0.75).abs() < 0.03, "{share}");
        Ok(())
    }

    #[test]
    fn test_origin_and_source_stats() {
        let single = BatchOrigin::single(1, 3, 8);
        assert_eq!(single.sole_source(), Some(1));
        assert_eq!(single.total(), 8);
        let composite = BatchOrigin {
            counts: vec![6, 2, 0],
        };
        assert_eq!(composite.sole_source(), None);

        let mut stats = SourceStats::new(vec!["a".into(), "b".into(), "c".into()]);
        stats.record(&single, 2.0);
        stats.record(&composite, 4.0);
        assert_eq!(stats.batches, vec![1, 2, 0]);
        assert_eq!(stats.samples, vec![6, 10, 0]);
        // Source a only ever saw the loss-4.0 batch: its mean is 4.0, not the
        // 3.0 ("6/8 of 4.0") that dividing a share-weighted sum by a batch
        // count reported.
        assert!((stats.mean_loss(0) - 4.0).abs() < 1e-6);
        // Source b: a whole batch at 2.0 plus a quarter of one at 4.0.
        let expected_b = (2.0 * 1.0 + 4.0 * 0.25) / (1.0 + 0.25);
        assert!((stats.mean_loss(1) - expected_b).abs() < 1e-6);
        assert_eq!(stats.mean_loss(2), 0.0);
        assert!(stats.render().contains("mean loss"));
    }

    #[test]
    fn test_a_constant_composite_loss_is_reported_equally_for_every_source() {
        // One loss per composite batch cannot distinguish its sources, so the
        // per-source report must not invent a difference. Under the old
        // per-batch-count denominator, a 0.9/0.1 split reported 1.8 and 0.2.
        let mut stats = SourceStats::new(vec!["big".into(), "small".into()]);
        let origin = BatchOrigin { counts: vec![9, 1] };
        for _ in 0..5 {
            stats.record(&origin, 2.0);
        }
        assert!(
            (stats.mean_loss(0) - 2.0).abs() < 1e-6,
            "{}",
            stats.mean_loss(0)
        );
        assert!(
            (stats.mean_loss(1) - 2.0).abs() < 1e-6,
            "{}",
            stats.mean_loss(1)
        );
    }

    #[test]
    fn test_source_stats_from_an_older_sidecar_still_record() -> anyhow::Result<()> {
        // A sidecar written before `share_sum` existed parses (serde default)
        // and keeps reporting the mixture-mode mean it always did.
        let old = serde_json::json!({
            "names": ["a", "b"],
            "batches": [2, 0],
            "samples": [16, 0],
            "loss_sum": [6.0, 0.0],
        });
        let mut stats: SourceStats = serde_json::from_value(old)?;
        assert!((stats.mean_loss(0) - 3.0).abs() < 1e-6);
        stats.record(&BatchOrigin::single(0, 2, 8), 1.0);
        assert!((stats.mean_loss(0) - 7.0 / 3.0).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn test_masked_mix_returns_aligned_rows() -> anyhow::Result<()> {
        let dir = std::env::temp_dir().join(format!("dblocks-mask-mix-{}", std::process::id()));
        crate::ignore_missing_test_path(std::fs::remove_dir_all(&dir))?;
        std::fs::create_dir_all(&dir)?;
        let path = dir.join("tokens.bin");
        let tokens: Vec<u16> = (0..64u16).collect();
        let masks: Vec<u8> = (0..64).map(|i| u8::from(i % 2 == 0)).collect();
        crate::corpus::TokenCorpus::write(&path, &tokens)?;
        crate::corpus::TokenCorpus::write_masks(&crate::corpus::mask_path(&path), &masks)?;
        let mut corpus = crate::corpus::TokenCorpus::in_memory(&path)?;
        corpus.open_mask()?;
        let mut mix = CorpusMix::single(&mut corpus)?;
        let mut rng = rand_chacha::ChaCha12Rng::seed_from_u64(4);
        let (windows, _, rows, origin) = mix.sample_with_masks(4, 7, &mut rng)?;
        assert_eq!(origin.total(), 4);
        assert_eq!(windows.len(), 4);
        let rows = rows.context("expected rows")?;
        assert_eq!(rows.len(), 4);
        std::fs::remove_dir_all(dir)?;
        Ok(())
    }

    /// A corpus of distinct tokens with a hand-written label sidecar, so a test
    /// can state exactly what the label path ought to produce. Distinct tokens
    /// matter: a sampled window can then be located in the corpus by its first
    /// token, which is how the tests below check alignment.
    fn hand_labeled(
        dir: &Path,
        name: &str,
        labels: &[u8],
        weights: &[f32],
    ) -> anyhow::Result<PathBuf> {
        let path = dir.join(name);
        let tokens: Vec<u16> = (0..u16::try_from(labels.len())?).collect();
        crate::corpus::TokenCorpus::write(&path, &tokens)?;
        crate::corpus::TokenCorpus::write_labels(&crate::corpus::labels_path(&path), labels)?;
        crate::antipattern::LabelManifest {
            format_version: crate::antipattern::MANIFEST_VERSION,
            tokens: labels.len(),
            labeled_tokens: labels.iter().filter(|label| **label != 0).count(),
            categories: weights
                .iter()
                .enumerate()
                .map(|(i, weight)| crate::antipattern::CategoryCount {
                    name: format!("cat{i}"),
                    weight: *weight,
                    description: String::new(),
                    tokens: 0,
                    spans: 0,
                })
                .collect(),
            rules: Vec::new(),
        }
        .write(&crate::corpus::manifest_path(&path))?;
        Ok(path)
    }

    #[test]
    fn test_an_all_neutral_sidecar_leaves_the_objective_alone() -> anyhow::Result<()> {
        // The identity claim the whole grade design rests on: an ungraded
        // corpus must train exactly as it did before grades existed. Anything
        // else means the sidecar silently re-weights tokens nobody graded.
        let dir =
            std::env::temp_dir().join(format!("dblocks-grade-neutral-{}", std::process::id()));
        crate::ignore_missing_test_path(std::fs::remove_dir_all(&dir))?;
        std::fs::create_dir_all(&dir)?;
        let labels: Vec<u8> = (0..96u8).map(|i| u8::from(i % 7 == 0)).collect();
        let path = hand_labeled(&dir, "neutral.bin", &labels, &[1.0])?;

        let baseline = {
            let mut corpus = crate::corpus::TokenCorpus::in_memory(&path)?;
            corpus.open_labels()?;
            let mut mix = CorpusMix::single(&mut corpus)?;
            let mut rng = rand_chacha::ChaCha12Rng::seed_from_u64(11);
            mix.sample_with_masks(4, 15, &mut rng)?
        };
        crate::grade::GradePlane::ungraded(labels.len())
            .write(&crate::grade::grades_path(&path))?;
        let graded = {
            let mut corpus = crate::corpus::TokenCorpus::in_memory(&path)?;
            corpus.open_labels()?;
            corpus.open_grades()?;
            let mut mix = CorpusMix::single(&mut corpus)?;
            let mut rng = rand_chacha::ChaCha12Rng::seed_from_u64(11);
            mix.sample_with_masks(4, 15, &mut rng)?
        };

        assert_eq!(
            baseline.0, graded.0,
            "the same seed must draw the same windows"
        );
        assert_eq!(
            baseline.1, graded.1,
            "an all-neutral sidecar changed a penalty weight"
        );
        assert!(baseline.2.is_none(), "no mask sidecar means no mask rows");
        let rows = graded
            .2
            .context("grades force mask rows, so a +0.5 grade has a channel to ride on")?;
        assert!(
            rows.iter().all(|row| row.iter().all(|value| *value == 1.0)),
            "an ungraded token keeps full credit, got {rows:?}"
        );
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }
    #[test]
    fn test_grades_write_the_charge_and_the_scale_the_loss_reads() -> anyhow::Result<()> {
        let dir = std::env::temp_dir().join(format!("dblocks-grade-fold-{}", std::process::id()));
        crate::ignore_missing_test_path(std::fs::remove_dir_all(&dir))?;
        std::fs::create_dir_all(&dir)?;
        let labels: Vec<u8> = (0..96u8)
            .map(|i| {
                if i % 7 == 0 {
                    1
                } else if i % 11 == 0 {
                    2
                } else {
                    0
                }
            })
            .collect();
        let path = hand_labeled(&dir, "fold.bin", &labels, &[1.0, 0.25])?;
        let table = crate::antipattern::LabelManifest::read(&crate::corpus::manifest_path(&path))?
            .weight_table();

        let mut plane = crate::grade::GradePlane::ungraded(96);
        for index in (0..96).step_by(5) {
            plane.set(index, crate::grade::Grade::PartiallyCorrect)?;
        }
        for index in (0..96).step_by(13) {
            plane.set(index, crate::grade::Grade::Wrong)?;
        }
        plane.write(&crate::grade::grades_path(&path))?;

        let mut corpus = crate::corpus::TokenCorpus::in_memory(&path)?;
        corpus.open_labels()?;
        corpus.open_grades()?;
        let mut mix = CorpusMix::single(&mut corpus)?;
        let mut rng = rand_chacha::ChaCha12Rng::seed_from_u64(3);
        let (windows, weights, masks, _) = mix.sample_with_masks(6, 15, &mut rng)?;
        let weights = weights.context("a graded batch carries weights")?;
        let masks = masks.context("a graded batch carries scales")?;

        let mut charged = 0usize;
        let mut halved = 0usize;
        for (row, (window, weight_row)) in windows.iter().zip(&weights).enumerate() {
            // Tokens are distinct, so the window's offset in the corpus is the
            // value of its first token - which is how the row is checked back.
            let start = usize::from(window[0]);
            assert_eq!(weight_row.len(), window.len());
            for offset in 0..window.len() {
                let index = start + offset;
                let grade = plane.get(index);
                let expected = table[usize::from(labels[index])].max(grade.charge_weight());
                assert!(
                    (weight_row[offset] - expected).abs() < 1e-6,
                    "token {index} (grade {}, label {}) should charge {expected}, got {}",
                    grade.name(),
                    labels[index],
                    weight_row[offset]
                );
                assert!(
                    (masks[row][offset] - grade.supervision_scale()).abs() < 1e-6,
                    "token {index} (grade {}) should scale to {}",
                    grade.name(),
                    grade.supervision_scale()
                );
                charged += usize::from(weight_row[offset] > 0.0);
                halved += usize::from(masks[row][offset] < 1.0);
            }
        }
        assert!(
            charged > 0,
            "no window held a charged token; the test is vacuous"
        );
        assert!(
            halved > 0,
            "no window held a half-credit token; the test is vacuous"
        );
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn test_grades_charge_without_labels_and_the_plain_path_refuses_them() -> anyhow::Result<()> {
        let dir =
            std::env::temp_dir().join(format!("dblocks-grade-unlabeled-{}", std::process::id()));
        crate::ignore_missing_test_path(std::fs::remove_dir_all(&dir))?;
        std::fs::create_dir_all(&dir)?;
        let path = dir.join("unlabeled.bin");
        let tokens: Vec<u16> = (0..64u16).collect();
        crate::corpus::TokenCorpus::write(&path, &tokens)?;
        let mut plane = crate::grade::GradePlane::ungraded(64);
        plane.set(9, crate::grade::Grade::Wrong)?;
        plane.set(10, crate::grade::Grade::PartiallyWrong)?;
        plane.write(&crate::grade::grades_path(&path))?;

        let mut corpus = crate::corpus::TokenCorpus::in_memory(&path)?;
        corpus.open_grades()?;
        let mut mix = CorpusMix::single(&mut corpus)?;
        let mut rng = rand_chacha::ChaCha12Rng::seed_from_u64(5);
        let (windows, weights, _, _) = mix.sample_with_masks(4, 8, &mut rng)?;
        let weights = weights.context("grades alone are enough to carry weights")?;
        for (row, weight_row) in windows.iter().zip(&weights) {
            let start = usize::from(row[0]);
            for (offset, &charged) in weight_row.iter().enumerate() {
                let expected = plane.get(start + offset).charge_weight();
                assert!(
                    (charged - expected).abs() < 1e-6,
                    "token {} charged {charged} instead of {expected}",
                    start + offset
                );
            }
        }

        let error = mix
            .sample(2, 8, &mut rng)
            .err()
            .context("expected the operation to fail")?
            .to_string();
        assert!(error.contains("sample_with_masks"), "refusal said: {error}");
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    fn basis_pattern(dim: usize, flip_second_half: bool) -> Vec<f32> {
        (0..dim)
            .map(|i| {
                let sign = if i % 2 == 0 { 1.0f32 } else { -1.0f32 };
                if flip_second_half && i >= dim / 2 {
                    -sign
                } else {
                    sign
                }
            })
            .collect()
    }

    #[test]
    fn test_sketched_utility_rewards_the_identical_shard_and_sums_to_one() -> anyhow::Result<()> {
        let target = basis_pattern(64, false);
        let orthogonal = basis_pattern(64, true);
        let opposite: Vec<f32> = target.iter().map(|v| -v).collect();
        let shards = vec![vec![target.clone()], vec![orthogonal], vec![opposite]];
        let targets = vec![target];
        let config = SketchConfig::new(256, 0.5, 0, 0.1)?;
        let utilities = sketched_utilities(&shards, &targets, &config)?;
        assert!(
            (utilities.first().copied().context("first utility")? - 1.0).abs() < 1e-9,
            "identical gradients sketch to cosine 1: {utilities:?}"
        );
        assert!(
            utilities.get(1).copied().context("second utility")?.abs() < 0.35,
            "orthogonal shard should sketch near cosine 0: {utilities:?}"
        );
        assert!(
            (utilities.get(2).copied().context("third utility")? + 1.0).abs() < 1e-9,
            "opposite gradients sketch to cosine -1: {utilities:?}"
        );
        let weights = sketched_utility(&shards, &targets, &config)?;
        assert!(
            (weights.iter().sum::<f64>() - 1.0).abs() < 1e-12,
            "weights sum to 1: {weights:?}"
        );
        assert!(
            weights.first().copied().context("first weight")? > 0.95,
            "identical shard takes nearly all weight at tau 0.1: {weights:?}"
        );
        assert!(
            weights.get(1).copied().context("second weight")?
                < weights.first().copied().context("first weight")?,
            "orthogonal shard weighs less than identical: {weights:?}"
        );
        let mix_weights = MixWeights::from_sketched_utility(&shards, &targets, &config)?;
        assert!((mix_weights.as_slice().iter().sum::<f64>() - 1.0).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn test_sketch_preserves_cosine_and_ema_smooths_checkpoints() -> anyhow::Result<()> {
        // Deterministic dense vectors with an exact cosine of 0.5 by
        // construction: b = 0.5 * a_hat + sqrt(3)/2 * z_hat, z orthogonal to a.
        let dim = 512usize;
        let a: Vec<f32> = (0..dim)
            .map(|i| (((i * 37 + 11) % 101) as f32) / 50.0 - 1.0)
            .collect();
        let z_raw: Vec<f32> = (0..dim)
            .map(|i| (((i * 91 + 7) % 103) as f32) / 51.0 - 1.0)
            .collect();
        let dot_az: f64 = a
            .iter()
            .zip(&z_raw)
            .map(|(&x, &y)| f64::from(x) * f64::from(y))
            .sum();
        let norm_a2: f64 = a.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
        let z: Vec<f64> = z_raw
            .iter()
            .zip(&a)
            .map(|(&y, &x)| f64::from(y) - (dot_az / norm_a2) * f64::from(x))
            .collect();
        let norm_a = norm_a2.sqrt();
        let norm_z = z.iter().map(|v| v * v).sum::<f64>().sqrt();
        let b: Vec<f32> = a
            .iter()
            .zip(&z)
            .map(|(&x, &orthogonal)| {
                (0.5 * f64::from(x) / norm_a + (0.75f64).sqrt() * orthogonal / norm_z) as f32
            })
            .collect();
        assert!(
            (cosine_similarity(&a, &b)? - 0.5).abs() < 1e-4,
            "fixture cosine is 0.5 by construction"
        );
        let config = SketchConfig::new(256, 0.5, 7, 0.25)?;
        let sketched_cos =
            cosine_similarity(&sketch_vector(&a, &config)?, &sketch_vector(&b, &config)?)?;
        assert!(
            (sketched_cos - 0.5).abs() < 0.25,
            "sketch moved cosine 0.5 to {sketched_cos}"
        );

        // EMA: cosine 1 at checkpoint 0, ~0 at checkpoint 1, ema 0.5 -> ~0.5.
        let target = basis_pattern(64, false);
        let orthogonal = basis_pattern(64, true);
        let shards = vec![vec![target.clone(), orthogonal]];
        let targets = vec![target.clone(), target];
        let utilities = sketched_utilities(&shards, &targets, &config)?;
        let utility = utilities.first().copied().context("one utility")?;
        assert!(
            (utility - 0.5).abs() < 0.25,
            "EMA of cosines 1 and ~0 at decay 0.5 is ~0.5, got {utility}"
        );
        Ok(())
    }

    #[test]
    fn test_sketched_utility_validates_its_inputs() -> anyhow::Result<()> {
        let config = SketchConfig::default();
        let target = vec![vec![1.0f32, 0.0]];
        assert!(
            sketched_utility(&[], &target, &config).is_err(),
            "no shards is refused"
        );
        assert!(
            sketched_utility(&[vec![vec![1.0f32, 0.0]]], &[], &config).is_err(),
            "no target checkpoints is refused"
        );
        let mismatch = sketched_utility(&[vec![vec![1.0f32]]], &target, &config)
            .err()
            .context("dimension mismatch must fail")?
            .to_string();
        assert!(
            mismatch.contains("shard 0 checkpoint 0"),
            "error names the shard: {mismatch}"
        );
        let count_mismatch = sketched_utility(
            &[vec![vec![1.0f32, 0.0], vec![1.0f32, 0.0]]],
            &target,
            &config,
        )
        .err()
        .context("checkpoint mismatch must fail")?
        .to_string();
        assert!(
            count_mismatch.contains("shard 0 has 2 checkpoint"),
            "error names the count: {count_mismatch}"
        );
        let bad_m = SketchConfig {
            m: 0,
            ..SketchConfig::default()
        };
        assert!(sketched_utility(&[vec![vec![1.0f32]]], &[vec![1.0f32]], &bad_m).is_err());
        let bad_tau = SketchConfig {
            tau: 0.0,
            ..SketchConfig::default()
        };
        assert!(bad_tau.validate().is_err(), "tau 0 is refused");
        let bad_ema = SketchConfig {
            ema: 1.0,
            ..SketchConfig::default()
        };
        assert!(bad_ema.validate().is_err(), "ema 1 is refused");
        assert!(utility_weights(&[0.5], 0.25, Some(2)).is_err());
        let top = utility_weights(&[1.0, 0.0, -1.0], 0.25, Some(1))?;
        assert_eq!(top.first().copied().context("top weight")?, 1.0);
        assert_eq!(top.get(1).copied().context("second weight")?, 0.0);
        Ok(())
    }

    #[test]
    fn test_preference_weights_favour_higher_excess_and_respect_the_floor() -> anyhow::Result<()> {
        let excesses = vec![
            PreferenceExcess::from_excess("weak", -0.2)?,
            PreferenceExcess::new("strong", vec![-0.9, -0.7, -0.8])?,
            PreferenceExcess::from_excess("mid", -0.5)?,
        ];
        assert!(
            (excesses.get(1).context("strong excess")?.excess()? + 0.8).abs() < 1e-12,
            "the excess is the mean of the margins"
        );
        let floor = 0.3;
        let weights = preference_weights(&excesses, 1.0, floor)?;
        assert_eq!(weights.len(), 3);
        assert!(
            (weights.values().sum::<f64>() - 1.0).abs() < 1e-12,
            "weights sum to 1: {weights:?}"
        );
        // A larger (less negative) log-sigmoid mean is a larger excess e_f,
        // and e_f is what the exponentiated step rewards, exactly as
        // field-DRO rewards a larger excess loss. "weak" (e = -0.2) leads;
        // "strong" (e = -0.8) trails.
        let weak = weights.get("weak").copied().context("weak weight")?;
        let strong = weights.get("strong").copied().context("strong weight")?;
        let mid = weights.get("mid").copied().context("mid weight")?;
        assert!(weak > mid && mid > strong, "{weights:?}");
        for &weight in weights.values() {
            assert!(
                weight >= floor / 3.0 - 1e-12,
                "floor/fields is respected: {weights:?}"
            );
        }
        // Equal excesses stay uniform whatever eta is.
        let equal = vec![
            PreferenceExcess::from_excess("a", -0.4)?,
            PreferenceExcess::from_excess("b", -0.4)?,
        ];
        let equal_weights = preference_weights(&equal, 3.0, 0.0)?;
        assert!((equal_weights.get("a").copied().context("a weight")? - 0.5).abs() < 1e-12);
        // Raw margins go through log-sigma: log sigma(0) = -log 2, and a
        // huge positive margin saturates at 0 without overflowing.
        let raw = PreferenceExcess::from_raw_margins("raw", &[0.0, 1_000.0], 1.0)?;
        assert!(
            (raw.excess()? + 0.5 * std::f64::consts::LN_2).abs() < 1e-12,
            "mean of log sigma(0) and log sigma(1000): {}",
            raw.excess()?
        );
        // The ordered form feeds a CorpusMix through MixWeights.
        let ordered = MixWeights::from_preference_excesses(&excesses, 1.0, floor)?;
        assert_eq!(ordered.len(), 3);
        assert!(
            ordered
                .as_slice()
                .first()
                .copied()
                .context("first ordered")?
                > 0.3,
            "the leading field keeps its lead in source order: {:?}",
            ordered.as_slice()
        );
        Ok(())
    }

    #[test]
    fn test_preference_weights_refuse_bad_inputs() -> anyhow::Result<()> {
        let good = vec![
            PreferenceExcess::from_excess("a", -0.1)?,
            PreferenceExcess::from_excess("b", -0.9)?,
        ];
        assert!(
            preference_weights(&good, 0.0, 0.1).is_err(),
            "eta 0 refused"
        );
        assert!(
            preference_weights(&good, -1.0, 0.1).is_err(),
            "negative eta refused"
        );
        assert!(
            preference_weights(&good, 1.0, 1.0).is_err(),
            "floor 1 refused"
        );
        assert!(
            preference_weights(&good, 1.0, -0.1).is_err(),
            "negative floor refused"
        );
        assert!(preference_weights(&[], 1.0, 0.1).is_err(), "empty refused");
        let duplicate = vec![
            PreferenceExcess::from_excess("a", -0.1)?,
            PreferenceExcess::from_excess("a", -0.2)?,
        ];
        let error = preference_weights(&duplicate, 1.0, 0.1)
            .err()
            .context("duplicate field must fail")?
            .to_string();
        assert!(
            error.contains("twice"),
            "error names the duplicate: {error}"
        );
        // Hand-built rows bypass the constructors, so the fn revalidates.
        let hand = vec![PreferenceExcess {
            field: "a".to_string(),
            margins: Vec::new(),
        }];
        assert!(
            preference_weights(&hand, 1.0, 0.1).is_err(),
            "empty margins refused"
        );
        let hand = vec![PreferenceExcess {
            field: "a".to_string(),
            margins: vec![f64::NAN],
        }];
        assert!(
            preference_weights(&hand, 1.0, 0.1).is_err(),
            "non-finite margins refused"
        );
        assert!(PreferenceExcess::from_raw_margins("x", &[0.0], 0.0).is_err());
        Ok(())
    }
}
