//! Risk-controlled level early exit: a threshold for [`super::EarlyExit`]
//! with a stated error rate instead of a hand-set number.
//!
//! The loss of exiting after `k` of `K` levels is the token disagreement with
//! the full-depth decode the exit replaces,
//! `L(θ) = (1/L)·#{i : dec(ẑ^(k_θ))_i ≠ dec(ẑ^(K))_i}` (0 when no exit
//! happens), so `L ∈ [0, 1]`.
//!
//! # The guarantee ([`ltt_threshold`])
//!
//! Learn-then-Test (Angelopoulos et al. 2021) with fixed-sequence testing:
//! for a grid `θ_1 > θ_2 > …` and `n` exchangeable calibration windows, test
//! `H_g: E[L(θ_g)] > ε` in order with the Hoeffding–Bentkus p-value
//! ([`hoeffding_bentkus_p_value`]), reject while `p_g ≤ δ`, and keep the last
//! rejected (smallest) `θ̂`. Then `P(E[L(θ̂)] ≤ ε) ≥ 1 − δ` over the
//! calibration draw, for any `n`, with no assumption on the loss
//! distribution or on monotonicity in `θ`. When the first hypothesis is not
//! rejected there is no certified threshold (`threshold: None`): never exit.
//! The certificate `ltt_threshold_controls_the_risk` (group `ncm-decode`)
//! checks this on a synthetic risk curve, with an empirical-crossing control
//! that must violate it.
//!
//! The guarantee holds for the calibration distribution only. The temperature
//! `τ` of the score must not be fitted on the calibration windows (it is a
//! choice of score, made before calibration); [`fit_temperature`] is meant
//! for a disjoint set.
//!
//! # Tracking ([`ExitTracker`])
//!
//! Adaptive conformal inference (Gibbs & Candès 2021) for deployment: audit
//! a fraction of decodes at full depth, keep an EMA `r` of the audited
//! losses, and move `θ ← clamp(θ + η·(r − ε), 0, 1)`. It has no
//! finite-sample guarantee; it is what keeps the realised risk near `ε` when
//! the data drift away from the calibration distribution.
//!
//! # The trial ([`run_exit_trial`])
//!
//! Every window is decoded once at full depth and probed at every level
//! ([`probe_window`]); thresholds are then swept on the host, which is exact
//! because the probes draw no randomness ([`super::Decoder`] keeps one
//! stream per purpose). [`integrity_check`] re-runs the real decoder with the
//! chosen exit and compares. The measured outcome is recorded in
//! `alien-ideas/as-02-conformal-level-early-exit.md`; nothing here claims
//! that a calibrated exit saves levels on a nina model.

use anyhow::{anyhow, bail, ensure, Context, Result};
use burn::tensor::{backend::Backend, Int, Tensor};
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

use super::{
    argmax, host_floats, log_prob, tempered_log_prob, tempered_top_probability, CodeSampler,
    DecodeBudget, DecodeConfig, Decoder, EarlyExit,
};
use crate::ncm::{ConceptCodec, LevelModel};

// ------------------------------------------------------------ the test --

/// `P[Bin(n, p) ≤ k]`, summed term by term in log space.
pub fn binomial_cdf(n: usize, p: f64, k: usize) -> Result<f64> {
    ensure!(
        p.is_finite() && (0.0..=1.0).contains(&p),
        "a binomial probability must be in [0, 1], got {p}"
    );
    if k >= n || p == 0.0 {
        return Ok(1.0);
    }
    if p == 1.0 {
        return Ok(0.0);
    }
    let nf = n as f64;
    let (ln_p, ln_q) = (p.ln(), (-p).ln_1p());
    let mut term = nf * ln_q;
    let mut terms = Vec::with_capacity(k + 1);
    terms.push(term);
    for j in 0..k {
        let jf = j as f64;
        term += ((nf - jf) / (jf + 1.0)).ln() + ln_p - ln_q;
        terms.push(term);
    }
    let max = terms.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let sum: f64 = terms.iter().map(|t| (t - max).exp()).sum();
    Ok((max + sum.ln()).exp().min(1.0))
}

/// `KL(Bern(a) ‖ Bern(b))` with `0·ln 0 = 0`.
fn bernoulli_kl(a: f64, b: f64) -> f64 {
    let term = |x: f64, y: f64| if x <= 0.0 { 0.0 } else { x * (x / y).ln() };
    term(a, b) + term(1.0 - a, 1.0 - b)
}

/// The Hoeffding–Bentkus p-value of `H: E[L] > ε` from the mean `risk` of
/// `n` losses in `[0, 1]` (Bates et al. 2021):
/// `min(exp(−n·KL(min(R̂, ε) ‖ ε)), e·P[Bin(n, ε) ≤ ⌈n·R̂⌉])`, capped at 1.
pub fn hoeffding_bentkus_p_value(risk: f64, n: usize, epsilon: f64) -> Result<f64> {
    ensure!(n >= 1, "a p-value needs at least one calibration loss");
    ensure!(
        risk.is_finite() && (0.0..=1.0).contains(&risk),
        "the empirical risk must be in [0, 1], got {risk}"
    );
    ensure!(
        epsilon > 0.0 && epsilon < 1.0,
        "the target risk must be in (0, 1), got {epsilon}"
    );
    let nf = n as f64;
    let hoeffding = (-nf * bernoulli_kl(risk.min(epsilon), epsilon)).exp();
    // `⌈n·R̂⌉` rounds up, the conservative side, should `n·R̂` carry an ulp.
    let count = (nf * risk).ceil() as usize; // audit-allow: n·R̂ is in [0, n], finite and non-negative
    let bentkus = std::f64::consts::E * binomial_cdf(n, epsilon, count)?;
    Ok(hoeffding.min(bentkus).min(1.0))
}

/// What a Learn-then-Test calibration found: everything needed to audit the
/// chosen threshold later.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RiskCertificate {
    /// Target risk `ε`.
    pub epsilon: f64,
    /// Error level `δ`: `P(E[L(θ̂)] > ε) ≤ δ` over the calibration draw.
    pub delta: f64,
    pub calibration_windows: usize,
    /// The thresholds, strictly descending, in testing order.
    pub grid: Vec<f64>,
    /// Calibration mean loss at each grid point.
    pub empirical_risk: Vec<f64>,
    /// Hoeffding–Bentkus p-value at each grid point.
    pub p_values: Vec<f64>,
    /// Hypotheses rejected in sequence: grid points `0..rejected`.
    pub rejected: usize,
    /// `θ̂`, the last rejected grid point; `None` when the first was not
    /// rejected, i.e. no exit is certified.
    pub threshold: Option<f64>,
}

/// Learn-then-Test with fixed-sequence testing over `grid` (strictly
/// descending). `losses_per_theta[g][j]` is window `j`'s loss in `[0, 1]`
/// under threshold `grid[g]`. A pure function of its arguments.
pub fn ltt_threshold(
    losses_per_theta: &[Vec<f64>],
    grid: &[f64],
    epsilon: f64,
    delta: f64,
) -> Result<RiskCertificate> {
    ensure!(!grid.is_empty(), "the threshold grid is empty");
    ensure!(
        losses_per_theta.len() == grid.len(),
        "{} loss vectors for a grid of {}",
        losses_per_theta.len(),
        grid.len()
    );
    ensure!(
        grid.iter().all(|t| t.is_finite()) && grid.windows(2).all(|w| w.first() > w.get(1)),
        "the threshold grid must be finite and strictly descending"
    );
    ensure!(
        delta > 0.0 && delta < 1.0,
        "delta must be in (0, 1), got {delta}"
    );
    let n = losses_per_theta.first().map_or(0, Vec::len);
    ensure!(n >= 1, "calibration needs at least one window");
    let mut empirical_risk = Vec::with_capacity(grid.len());
    let mut p_values = Vec::with_capacity(grid.len());
    for (g, losses) in losses_per_theta.iter().enumerate() {
        ensure!(
            losses.len() == n,
            "grid point {g} has {} losses, the first has {n}",
            losses.len()
        );
        ensure!(
            losses
                .iter()
                .all(|l| l.is_finite() && (0.0..=1.0).contains(l)),
            "grid point {g} holds a loss outside [0, 1]"
        );
        let risk = losses.iter().sum::<f64>() / n as f64;
        empirical_risk.push(risk);
        p_values.push(hoeffding_bentkus_p_value(risk.min(1.0), n, epsilon)?);
    }
    let rejected = p_values.iter().take_while(|&&p| p <= delta).count();
    let threshold = rejected
        .checked_sub(1)
        .and_then(|last| grid.get(last).copied());
    Ok(RiskCertificate {
        epsilon,
        delta,
        calibration_windows: n,
        grid: grid.to_vec(),
        empirical_risk,
        p_values,
        rejected,
        threshold,
    })
}

/// The pre-registered threshold grid of the as-02 trial:
/// `θ_g = 1 − 10^(−6·(1 − g/120))`, `g = 0..=120`, from 0.999999 down to 0.
pub fn preregistered_grid() -> Vec<f64> {
    (0..=120)
        .map(|g| 1.0 - 10f64.powf(-6.0 * (1.0 - g as f64 / 120.0)))
        .collect()
}

/// The pre-registered temperature grid: 49 values `2^(−2 + 4i/48)`, 0.25 to
/// 4, with `τ = 1` exactly at `i = 24`.
pub fn preregistered_temperatures() -> Vec<f64> {
    (0..=48)
        .map(|i| 2f64.powf(-2.0 + 4.0 * i as f64 / 48.0))
        .collect()
}

// -------------------------------------------------------- the tracker --

/// Adaptive conformal tracking of the exit threshold in deployment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExitTracker {
    /// The current threshold, in `[0, 1]`.
    pub theta: f64,
    /// Target risk `ε`.
    pub epsilon: f64,
    /// Step size `η`.
    pub rate: f64,
    /// EMA weight of the history, in `[0, 1)`.
    pub decay: f64,
    /// EMA of the audited losses; starts at `ε`.
    pub risk: f64,
    /// Audits observed.
    pub audits: usize,
}

impl ExitTracker {
    pub fn new(theta: f64, epsilon: f64, rate: f64, decay: f64) -> Result<Self> {
        ensure!(
            theta.is_finite(),
            "the starting threshold must be finite, got {theta}"
        );
        ensure!(
            epsilon > 0.0 && epsilon < 1.0,
            "the target risk must be in (0, 1), got {epsilon}"
        );
        ensure!(
            rate.is_finite() && rate > 0.0,
            "the tracker rate must be positive and finite, got {rate}"
        );
        ensure!(
            (0.0..1.0).contains(&decay),
            "the tracker decay must be in [0, 1), got {decay}"
        );
        Ok(Self {
            theta: theta.clamp(0.0, 1.0),
            epsilon,
            rate,
            decay,
            risk: epsilon,
            audits: 0,
        })
    }

    /// Fold one audited loss into the EMA and move the threshold; returns
    /// the new threshold.
    pub fn observe(&mut self, loss: f64) -> Result<f64> {
        ensure!(
            loss.is_finite() && (0.0..=1.0).contains(&loss),
            "an audited loss must be in [0, 1], got {loss}"
        );
        self.risk = self.decay * self.risk + (1.0 - self.decay) * loss;
        self.theta = (self.theta + self.rate * (self.risk - self.epsilon)).clamp(0.0, 1.0);
        self.audits += 1;
        Ok(self.theta)
    }
}

// ------------------------------------------------------- the probes --

/// One held-out window: a prompt and the target the tokenizer encodes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExitWindow {
    /// Which held-out region it came from.
    pub field: String,
    /// Index within its region.
    pub index: usize,
    /// Token offset of the window (prompt first) in its region.
    pub offset: usize,
    pub prompt: Vec<u16>,
    pub target: Vec<u16>,
    /// The decode seed of the generated loss.
    pub seed: u64,
}

/// Which codes the exit is judged on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LossSource {
    /// Codes the generator decodes from the prompt (end to end).
    Generated,
    /// The codec's own encoding of the real target (tokenizer only).
    Encoded,
}

impl LossSource {
    pub fn name(self) -> &'static str {
        match self {
            Self::Generated => "generated",
            Self::Encoded => "encoded",
        }
    }
}

/// How windows are decoded and scored.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProbeSetup {
    pub source: LossSource,
    /// Code sampling of the generated source.
    pub sampler: CodeSampler,
    /// Condition the generator on the window's prompt.
    pub use_prompt: bool,
    /// The candidate score temperatures.
    pub temperatures: Vec<f64>,
}

/// What the exit rule needs to know about one window, at every level and
/// every candidate temperature.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WindowExitStats {
    pub field: String,
    pub index: usize,
    /// Positions per window, `L`.
    pub positions: usize,
    /// `disagreement[k−1]`: positions where `dec(ẑ^(k))` and `dec(ẑ^(K))`
    /// disagree, `k = 1..K−1`.
    pub disagreement: Vec<usize>,
    /// The decoder's raw exit score after `k` levels (`temperature: None`).
    pub raw_confidence: Vec<f64>,
    /// `tempered_confidence[k−1][t]`: the score at temperature `t`.
    pub tempered_confidence: Vec<Vec<f64>>,
    /// `Σ_{k<K} Σ_i −ln softmax(logits_{k,i}/τ_t)[dec(ẑ^(K))_i]` per temperature.
    pub nll: Vec<f64>,
}

impl WindowExitStats {
    /// `K`.
    pub fn levels(&self) -> usize {
        self.disagreement.len() + 1
    }

    /// The loss of stopping after `levels` levels.
    pub fn loss(&self, levels: usize) -> f64 {
        match levels.checked_sub(1).and_then(|k| self.disagreement.get(k)) {
            Some(&d) if self.positions > 0 => d as f64 / self.positions as f64,
            _ => 0.0,
        }
    }

    /// The exit score per level under `score`.
    pub fn confidence(&self, score: ExitScore) -> Result<Vec<f64>> {
        match score {
            ExitScore::Raw => Ok(self.raw_confidence.clone()),
            ExitScore::Tempered(t) => self
                .tempered_confidence
                .iter()
                .enumerate()
                .map(|(k, per_t)| {
                    per_t.get(t).copied().ok_or_else(|| {
                        anyhow!(
                            "window {} level {} has no temperature {t}",
                            self.index,
                            k + 1
                        )
                    })
                })
                .collect(),
        }
    }
}

/// Which exit score a threshold is applied to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExitScore {
    /// The raw top probability, as the decoder computes it by default.
    Raw,
    /// Temperature-scaled, at this index of the temperature grid.
    Tempered(usize),
}

/// Levels decoded under threshold `θ`: the first `k ∈ [min_levels, K)`
/// whose score reaches `θ`, else `K`. `confidence[k−1]` is the score after
/// `k` levels.
pub fn exit_level(confidence: &[f64], theta: f64, min_levels: usize) -> usize {
    let levels = confidence.len() + 1;
    confidence
        .iter()
        .enumerate()
        .skip(min_levels.saturating_sub(1))
        .find(|(_, &c)| c >= theta)
        .map_or(levels, |(k, _)| k + 1)
}

fn level_tensors<B: Backend>(
    codes: &[Vec<Vec<usize>>],
    device: &B::Device,
) -> Result<Vec<Tensor<B, 2, Int>>> {
    codes
        .iter()
        .map(|level| {
            let width = level.first().map_or(0, Vec::len);
            let flat = level
                .iter()
                .flatten()
                .map(|&c| i64::try_from(c).with_context(|| format!("code {c} does not fit an i64")))
                .collect::<Result<Vec<i64>>>()?;
            Ok(Tensor::<B, 1, Int>::from_ints(flat.as_slice(), device)
                .reshape([level.len(), width]))
        })
        .collect()
}

fn token_tensor<B: Backend>(tokens: &[u16], device: &B::Device) -> Tensor<B, 2, Int> {
    let ids: Vec<i64> = tokens.iter().map(|&t| i64::from(t)).collect();
    Tensor::<B, 1, Int>::from_ints(ids.as_slice(), device).reshape([1, tokens.len()])
}

type WindowCodes<B> = (Vec<Tensor<B, 2, Int>>, Option<Vec<usize>>);

/// The codes the exit is judged on for one window, `[level]` tensors of one
/// row each.
fn window_codes<B: Backend>(
    codec: &dyn ConceptCodec<B>,
    model: &dyn LevelModel<B>,
    window: &ExitWindow,
    setup: &ProbeSetup,
    device: &B::Device,
) -> Result<WindowCodes<B>> {
    match setup.source {
        LossSource::Generated => {
            let config = DecodeConfig {
                sampler: setup.sampler,
                seed: window.seed,
                ..DecodeConfig::default()
            };
            let prompt = setup
                .use_prompt
                .then(|| token_tensor::<B>(&window.prompt, device));
            let out = Decoder::new(codec, model, device).decode(
                prompt,
                1,
                &config,
                &DecodeBudget::unlimited(),
                None,
            )?;
            let tokens = out
                .tokens
                .first()
                .cloned()
                .ok_or_else(|| anyhow!("the decoder returned no row"))?;
            Ok((level_tensors::<B>(&out.codes, device)?, Some(tokens)))
        }
        LossSource::Encoded => {
            let encoded = codec
                .encode(token_tensor::<B>(&window.target, device))
                .context("encode the target window")?;
            Ok((encoded.codes, None))
        }
    }
}

/// Token logits `[L·V]` of the reconstruction from the first `levels` levels.
fn level_logits<B: Backend>(
    codec: &dyn ConceptCodec<B>,
    codes: &[Tensor<B, 2, Int>],
    levels: usize,
) -> Result<Vec<f32>> {
    let prefix = codes
        .get(..levels)
        .ok_or_else(|| anyhow!("{levels} levels asked of {} decoded", codes.len()))?;
    let zhat = codec.reconstruct(prefix, 1)?;
    let logits = codec.decode_logits(zhat)?;
    let [rows, len, vocab] = logits.dims();
    host_floats(logits, [rows, len, vocab], "probe token logits")
}

/// Decode (or encode) one window and record, for every level `k < K`, its
/// disagreement with full depth, its raw and tempered exit scores, and the
/// NLL of the full-depth tokens per temperature.
pub fn probe_window<B: Backend>(
    codec: &dyn ConceptCodec<B>,
    model: &dyn LevelModel<B>,
    window: &ExitWindow,
    setup: &ProbeSetup,
    device: &B::Device,
) -> Result<WindowExitStats> {
    let temperatures = setup.temperatures.as_slice();
    ensure!(!temperatures.is_empty(), "no temperatures to probe");
    let vocab = codec.vocab_size();
    let levels = codec.schedule().levels();
    ensure!(levels >= 2, "early exit needs at least two levels");
    let (codes, decoded) = window_codes(codec, model, window, setup, device)?;
    ensure!(
        codes.len() == levels,
        "{} levels of codes for a {levels}-level schedule",
        codes.len()
    );
    let full = level_logits(codec, &codes, levels)?;
    let full_tokens: Vec<usize> = full.chunks_exact(vocab).map(argmax).collect();
    if let Some(decoded) = decoded {
        ensure!(
            decoded == full_tokens,
            "window {}: the decoder's tokens differ from the full-depth probe",
            window.index
        );
    }
    let positions = full_tokens.len();
    let mut stats = WindowExitStats {
        field: window.field.clone(),
        index: window.index,
        positions,
        disagreement: Vec::with_capacity(levels - 1),
        raw_confidence: Vec::with_capacity(levels - 1),
        tempered_confidence: Vec::with_capacity(levels - 1),
        nll: vec![0.0; temperatures.len()],
    };
    for k in 1..levels {
        let logits = level_logits(codec, &codes, k)?;
        let mut disagree = 0usize;
        let mut raw = f64::INFINITY;
        let mut tempered = vec![f64::INFINITY; temperatures.len()];
        for (position, &target) in logits.chunks_exact(vocab).zip(&full_tokens) {
            let best = argmax(position);
            disagree += usize::from(best != target);
            raw = raw.min(log_prob(position, best).exp());
            for ((slot, nll), &tau) in tempered.iter_mut().zip(&mut stats.nll).zip(temperatures) {
                *slot = slot.min(tempered_top_probability(position, tau));
                *nll -= tempered_log_prob(position, target, tau);
            }
        }
        stats.disagreement.push(disagree);
        stats.raw_confidence.push(raw);
        stats.tempered_confidence.push(tempered);
    }
    Ok(stats)
}

/// The temperature index and value minimising the summed NLL of `stats`
/// (ties to the lower index).
pub fn fit_temperature(stats: &[WindowExitStats], temperatures: &[f64]) -> Result<(usize, f64)> {
    ensure!(!stats.is_empty(), "no windows to fit a temperature on");
    let mut totals = vec![0.0f64; temperatures.len()];
    for s in stats {
        ensure!(
            s.nll.len() == temperatures.len(),
            "window {} has {} NLL values for {} temperatures",
            s.index,
            s.nll.len(),
            temperatures.len()
        );
        for (total, v) in totals.iter_mut().zip(&s.nll) {
            *total += v;
        }
    }
    let mut best: Option<(usize, f64)> = None;
    for (i, &total) in totals.iter().enumerate() {
        ensure!(
            total.is_finite(),
            "the NLL at temperature {i} is not finite"
        );
        if best.is_none_or(|(_, b)| total < b) {
            best = Some((i, total));
        }
    }
    let (index, _) = best.ok_or_else(|| anyhow!("no temperatures to fit"))?;
    let tau = temperatures
        .get(index)
        .copied()
        .ok_or_else(|| anyhow!("temperature {index} out of range"))?;
    Ok((index, tau))
}

/// `count` windows of `prompt_len + target_len` tokens, evenly spaced over
/// `tokens` (`start_i = i·⌊(R − span)/(count − 1)⌋`). Windows with
/// `i mod hold_every = hold_every − 1` form the second (held-aside) set.
/// Decode seeds are `seed_base + i`.
pub fn evenly_spaced_windows(
    field: &str,
    tokens: &[u16],
    count: usize,
    prompt_len: usize,
    target_len: usize,
    hold_every: usize,
    seed_base: u64,
) -> Result<(Vec<ExitWindow>, Vec<ExitWindow>)> {
    let span = prompt_len + target_len;
    ensure!(count >= 2, "need at least two windows, got {count}");
    ensure!(hold_every >= 2, "hold_every must be at least 2");
    ensure!(
        tokens.len() > span,
        "region {field} has {} tokens, fewer than one {span}-token window",
        tokens.len()
    );
    let stride = (tokens.len() - span) / (count - 1);
    ensure!(
        stride >= span,
        "region {field} is too short for {count} non-overlapping windows"
    );
    let (mut kept, mut held) = (Vec::new(), Vec::new());
    for i in 0..count {
        let offset = i * stride;
        let window = tokens
            .get(offset..offset + span)
            .ok_or_else(|| anyhow!("window {i} at {offset} is outside region {field}"))?;
        let (prompt, target) = window.split_at(prompt_len);
        let w = ExitWindow {
            field: field.to_string(),
            index: i,
            offset,
            prompt: prompt.to_vec(),
            target: target.to_vec(),
            seed: seed_base + i as u64,
        };
        if i % hold_every == hold_every - 1 {
            held.push(w);
        } else {
            kept.push(w);
        }
    }
    Ok((kept, held))
}

// ------------------------------------------------------- the trial --

/// The pre-registered settings of the as-02 trial.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExitTrialConfig {
    pub epsilons: Vec<f64>,
    pub delta: f64,
    pub splits: usize,
    pub grid: Vec<f64>,
    pub temperatures: Vec<f64>,
    pub min_levels: usize,
    /// Arm (A): the hand-set threshold on the raw score.
    pub fixed_threshold: f64,
    pub audit_fraction: f64,
    pub tracker_rate: f64,
    pub tracker_decay: f64,
    /// Below this oracle saving (levels/window) the savings criterion is not
    /// testable.
    pub min_oracle_saving: f64,
    /// Largest tolerated share of violating splits: `δ + 2·SE`.
    pub violation_allowance: f64,
    /// Success: (C) saves at least this share of the oracle's levels.
    pub success_saving_ratio: f64,
    /// Failure: (C) saves less than this share.
    pub failure_saving_ratio: f64,
}

impl ExitTrialConfig {
    /// The settings `as-02`'s protocol amendment fixes.
    pub fn preregistered(splits: usize) -> Self {
        let delta = 0.1;
        let se = (delta * (1.0 - delta) / splits.max(1) as f64).sqrt();
        Self {
            epsilons: vec![0.01, 0.05],
            delta,
            splits,
            grid: preregistered_grid(),
            temperatures: preregistered_temperatures(),
            min_levels: 1,
            fixed_threshold: 0.9,
            audit_fraction: 0.02,
            tracker_rate: 0.2,
            tracker_decay: 0.9,
            min_oracle_saving: 0.05,
            violation_allowance: delta + 2.0 * se,
            success_saving_ratio: 0.9,
            failure_saving_ratio: 0.5,
        }
    }
}

/// One arm on one set of windows.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArmResult {
    /// The threshold used; `None` never exits.
    pub threshold: Option<f64>,
    /// Realised mean loss (token disagreement with full depth).
    pub risk: f64,
    /// Mean levels decoded.
    pub levels: f64,
    /// Mean levels saved, `K − levels`.
    pub saved: f64,
}

/// One calibration/test split at one `ε`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SplitResult {
    pub split: usize,
    /// (A) θ = 0.9 on the raw score.
    pub fixed: ArmResult,
    /// (B) oracle on the raw score.
    pub oracle_raw: ArmResult,
    /// (B) oracle on the tempered score.
    pub oracle_tempered: ArmResult,
    /// (C) Learn-then-Test on the tempered score.
    pub ltt: ArmResult,
    pub ltt_calibration_risk: Option<f64>,
    pub ltt_rejected: usize,
    pub ltt_violation: bool,
    /// (C)'s realised risk per field of the test half.
    pub ltt_risk_by_field: Vec<(String, f64)>,
    /// (D) the tracker started at θ̂, over the test half in a seeded order.
    pub tracker: ArmResult,
    pub tracker_audits: usize,
}

/// Mean and sample standard deviation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MeanSd {
    pub mean: f64,
    pub sd: f64,
}

impl MeanSd {
    pub fn of(values: &[f64]) -> Self {
        let n = values.len();
        if n == 0 {
            return Self {
                mean: f64::NAN,
                sd: f64::NAN,
            };
        }
        let mean = values.iter().sum::<f64>() / n as f64;
        let sd = if n > 1 {
            (values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1) as f64).sqrt()
        } else {
            0.0
        };
        Self { mean, sd }
    }
}

/// A pre-registered criterion's outcome.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Verdict {
    Pass,
    Fail,
    /// Neither: between the success and failure lines, or not testable.
    Inconclusive,
}

/// Every split at one `ε`, and the criteria.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EpsilonSummary {
    pub epsilon: f64,
    pub splits: Vec<SplitResult>,
    pub violations: usize,
    pub violation_rate: f64,
    pub fixed_risk: MeanSd,
    pub fixed_saved: MeanSd,
    pub oracle_raw_saved: MeanSd,
    pub oracle_tempered_saved: MeanSd,
    /// Per split, the larger of the two oracle savings.
    pub oracle_saved: MeanSd,
    pub ltt_risk: MeanSd,
    pub ltt_saved: MeanSd,
    pub tracker_risk: MeanSd,
    pub tracker_saved: MeanSd,
    /// `mean(C saved) / mean(B saved)`; `None` when the oracle saves less
    /// than `min_oracle_saving`.
    pub savings_ratio: Option<f64>,
    pub risk_criterion: Verdict,
    pub savings_criterion: Verdict,
    pub verdict: Verdict,
}

/// Calibrate on one field, deploy on another.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DriftResult {
    pub epsilon: f64,
    pub calibrated_on: String,
    pub deployed_on: String,
    pub calibration_risk: Option<f64>,
    /// θ̂ applied as is.
    pub fixed: ArmResult,
    /// θ̂ with the tracker.
    pub tracked: ArmResult,
    pub audits: usize,
}

/// The trial on one loss source.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExitTrialReport {
    pub source: LossSource,
    pub pool_windows: usize,
    pub temperature_windows: usize,
    pub levels: usize,
    pub temperature_index: usize,
    pub temperature: f64,
    /// Summed NLL of the temperature set per grid temperature.
    pub temperature_nll: Vec<f64>,
    pub per_epsilon: Vec<EpsilonSummary>,
    pub drift: Vec<DriftResult>,
    pub verdict: Verdict,
}

impl ExitTrialReport {
    /// Plain text: the criteria per `ε`, then the drift arm.
    pub fn render(&self) -> String {
        let ms = |m: &MeanSd| format!("{:.4} ± {:.4}", m.mean, m.sd);
        let mut out = format!(
            "source {}: {} pool windows ({} temperature-set windows), K = {}, tau_hat = {:.4} (grid index {})\n",
            self.source.name(),
            self.pool_windows,
            self.temperature_windows,
            self.levels,
            self.temperature,
            self.temperature_index
        );
        for e in &self.per_epsilon {
            out.push_str(&format!(
                "  eps {}: (C) violations {}/{} (rate {:.3}) -> {:?}; savings ratio {} -> {:?}; verdict {:?}\n\
                 \x20   risk  (A) theta 0.9 raw {} | (C) LTT {} | (D) tracker {}\n\
                 \x20   saved (A) {} | (B) oracle raw {} tempered {} max {} | (C) {} | (D) {}\n",
                e.epsilon,
                e.violations,
                e.splits.len(),
                e.violation_rate,
                e.risk_criterion,
                e.savings_ratio
                    .map_or_else(|| "not testable".to_string(), |r| format!("{r:.4}")),
                e.savings_criterion,
                e.verdict,
                ms(&e.fixed_risk),
                ms(&e.ltt_risk),
                ms(&e.tracker_risk),
                ms(&e.fixed_saved),
                ms(&e.oracle_raw_saved),
                ms(&e.oracle_tempered_saved),
                ms(&e.oracle_saved),
                ms(&e.ltt_saved),
                ms(&e.tracker_saved),
            ));
        }
        for d in &self.drift {
            out.push_str(&format!(
                "  drift eps {}: calibrated on {} (cal risk {:?}), deployed on {}: static theta {:?} risk {:.4} saved {:.4}; \
                 tracked theta_end {:?} risk {:.4} saved {:.4} ({} audits)\n",
                d.epsilon,
                d.calibrated_on,
                d.calibration_risk,
                d.deployed_on,
                d.fixed.threshold,
                d.fixed.risk,
                d.fixed.saved,
                d.tracked.threshold,
                d.tracked.risk,
                d.tracked.saved,
                d.audits
            ));
        }
        out.push_str(&format!(
            "  verdict ({}): {:?}\n",
            self.source.name(),
            self.verdict
        ));
        out
    }
}

/// Exit levels and losses of `windows` under `score`, for every threshold
/// in `thetas` at once: `(levels[t][j], loss[t][j])`.
struct Sweep {
    levels: Vec<Vec<usize>>,
    loss: Vec<Vec<f64>>,
}

fn sweep(
    windows: &[&WindowExitStats],
    score: ExitScore,
    thetas: &[f64],
    min_levels: usize,
) -> Result<Sweep> {
    let confidences = windows
        .iter()
        .map(|w| w.confidence(score))
        .collect::<Result<Vec<_>>>()?;
    let mut levels = Vec::with_capacity(thetas.len());
    let mut loss = Vec::with_capacity(thetas.len());
    for &theta in thetas {
        let mut lv = Vec::with_capacity(windows.len());
        let mut ls = Vec::with_capacity(windows.len());
        for (w, conf) in windows.iter().zip(&confidences) {
            let k = exit_level(conf, theta, min_levels);
            lv.push(k);
            ls.push(w.loss(k));
        }
        levels.push(lv);
        loss.push(ls);
    }
    Ok(Sweep { levels, loss })
}

fn arm(
    windows: &[&WindowExitStats],
    score: ExitScore,
    threshold: Option<f64>,
    min_levels: usize,
    k_levels: usize,
) -> Result<ArmResult> {
    let n = windows.len().max(1) as f64;
    let (risk, levels) = match threshold {
        None => (0.0, k_levels as f64),
        Some(theta) => {
            let s = sweep(windows, score, &[theta], min_levels)?;
            let loss = s.loss.first().map_or(0.0, |l| l.iter().sum::<f64>());
            let lv = s.levels.first().map_or(0, |l| l.iter().sum::<usize>());
            (loss / n, lv as f64 / n)
        }
    };
    Ok(ArmResult {
        threshold,
        risk,
        levels,
        saved: k_levels as f64 - levels,
    })
}

/// The smallest grid threshold whose realised risk on `windows` is at most
/// `ε` (the largest saving, since savings never fall as `θ` falls).
fn oracle(
    windows: &[&WindowExitStats],
    score: ExitScore,
    config: &ExitTrialConfig,
    epsilon: f64,
    k_levels: usize,
) -> Result<ArmResult> {
    let s = sweep(windows, score, &config.grid, config.min_levels)?;
    let n = windows.len().max(1) as f64;
    let mut best: Option<f64> = None;
    for (theta, loss) in config.grid.iter().zip(&s.loss) {
        if loss.iter().sum::<f64>() / n <= epsilon {
            best = Some(*theta);
        }
    }
    arm(windows, score, best, config.min_levels, k_levels)
}

fn ltt_on(
    windows: &[&WindowExitStats],
    score: ExitScore,
    config: &ExitTrialConfig,
    epsilon: f64,
) -> Result<RiskCertificate> {
    let s = sweep(windows, score, &config.grid, config.min_levels)?;
    ltt_threshold(&s.loss, &config.grid, epsilon, config.delta)
}

/// Run the tracker over `windows` in a seeded order; audited windows are
/// decoded at full depth (loss 0 delivered, `K` levels) and feed the tracker
/// the loss the exit would have had.
fn track(
    windows: &[&WindowExitStats],
    score: ExitScore,
    start: Option<f64>,
    config: &ExitTrialConfig,
    epsilon: f64,
    seed: u64,
) -> Result<(ArmResult, usize)> {
    let k_levels = windows.first().map_or(0, |w| w.levels());
    let mut tracker = ExitTracker::new(
        start.unwrap_or(1.0),
        epsilon,
        config.tracker_rate,
        config.tracker_decay,
    )?;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    rng.set_stream(1);
    let mut order: Vec<usize> = (0..windows.len()).collect();
    order.shuffle(&mut rng);
    let (mut loss, mut levels) = (0.0f64, 0usize);
    for &j in &order {
        let w = windows
            .get(j)
            .ok_or_else(|| anyhow!("window {j} out of range"))?;
        let conf = w.confidence(score)?;
        let k = exit_level(&conf, tracker.theta, config.min_levels);
        if rng.random_bool(config.audit_fraction) {
            levels += k_levels;
            tracker.observe(w.loss(k))?;
        } else {
            levels += k;
            loss += w.loss(k);
        }
    }
    let n = windows.len().max(1) as f64;
    let mean_levels = levels as f64 / n;
    Ok((
        ArmResult {
            threshold: Some(tracker.theta),
            risk: loss / n,
            levels: mean_levels,
            saved: k_levels as f64 - mean_levels,
        },
        tracker.audits,
    ))
}

fn risk_by_field(
    windows: &[&WindowExitStats],
    score: ExitScore,
    threshold: Option<f64>,
    min_levels: usize,
) -> Result<Vec<(String, f64)>> {
    let mut fields: Vec<String> = windows.iter().map(|w| w.field.clone()).collect();
    fields.sort();
    fields.dedup();
    fields
        .into_iter()
        .map(|field| {
            let subset: Vec<&WindowExitStats> = windows
                .iter()
                .copied()
                .filter(|w| w.field == field)
                .collect();
            let k = subset.first().map_or(0, |w| w.levels());
            Ok((field, arm(&subset, score, threshold, min_levels, k)?.risk))
        })
        .collect()
}

fn summarise(epsilon: f64, splits: Vec<SplitResult>, config: &ExitTrialConfig) -> EpsilonSummary {
    let pick = |f: &dyn Fn(&SplitResult) -> f64| -> Vec<f64> { splits.iter().map(f).collect() };
    let violations = splits.iter().filter(|s| s.ltt_violation).count();
    let violation_rate = violations as f64 / splits.len().max(1) as f64;
    let oracle_saved = MeanSd::of(&pick(&|s| s.oracle_raw.saved.max(s.oracle_tempered.saved)));
    let ltt_saved = MeanSd::of(&pick(&|s| s.ltt.saved));
    let savings_ratio =
        (oracle_saved.mean >= config.min_oracle_saving).then(|| ltt_saved.mean / oracle_saved.mean);
    let risk_criterion = if violation_rate <= config.violation_allowance {
        Verdict::Pass
    } else {
        Verdict::Fail
    };
    let savings_criterion = match savings_ratio {
        None => Verdict::Inconclusive,
        Some(r) if r >= config.success_saving_ratio => Verdict::Pass,
        Some(r) if r < config.failure_saving_ratio => Verdict::Fail,
        Some(_) => Verdict::Inconclusive,
    };
    let verdict = match (risk_criterion, savings_criterion) {
        (Verdict::Fail, _) | (_, Verdict::Fail) => Verdict::Fail,
        (Verdict::Pass, Verdict::Pass) => Verdict::Pass,
        _ => Verdict::Inconclusive,
    };
    EpsilonSummary {
        epsilon,
        violations,
        violation_rate,
        fixed_risk: MeanSd::of(&pick(&|s| s.fixed.risk)),
        fixed_saved: MeanSd::of(&pick(&|s| s.fixed.saved)),
        oracle_raw_saved: MeanSd::of(&pick(&|s| s.oracle_raw.saved)),
        oracle_tempered_saved: MeanSd::of(&pick(&|s| s.oracle_tempered.saved)),
        oracle_saved,
        ltt_risk: MeanSd::of(&pick(&|s| s.ltt.risk)),
        ltt_saved,
        tracker_risk: MeanSd::of(&pick(&|s| s.tracker.risk)),
        tracker_saved: MeanSd::of(&pick(&|s| s.tracker.saved)),
        savings_ratio,
        risk_criterion,
        savings_criterion,
        verdict,
        splits,
    }
}

/// The 50/50 split of `n` pool indices for `split` (its own seed).
pub fn split_indices(n: usize, split: usize) -> (Vec<usize>, Vec<usize>) {
    let mut order: Vec<usize> = (0..n).collect();
    order.shuffle(&mut ChaCha8Rng::seed_from_u64(split as u64));
    let test = order.split_off(n / 2);
    (order, test)
}

/// Arms (A)–(D) on `splits` random 50/50 splits of `pool` at every `ε`,
/// the drift arm (E) between the pool's fields, and the verdict.
pub fn run_exit_trial(
    source: LossSource,
    pool: &[WindowExitStats],
    temperature_set: &[WindowExitStats],
    config: &ExitTrialConfig,
) -> Result<ExitTrialReport> {
    ensure!(pool.len() >= 4, "the pool needs at least four windows");
    ensure!(
        (0.0..=1.0).contains(&config.audit_fraction),
        "audit_fraction must be in [0, 1], got {}",
        config.audit_fraction
    );
    let k_levels = pool.first().map_or(0, WindowExitStats::levels);
    ensure!(
        pool.iter()
            .chain(temperature_set)
            .all(|w| w.levels() == k_levels),
        "windows disagree on the number of levels"
    );
    let (t_index, tau) = fit_temperature(temperature_set, &config.temperatures)?;
    let temperature_nll = (0..config.temperatures.len())
        .map(|t| {
            temperature_set
                .iter()
                .filter_map(|w| w.nll.get(t))
                .sum::<f64>()
        })
        .collect();
    let tempered = ExitScore::Tempered(t_index);
    let mut per_epsilon = Vec::with_capacity(config.epsilons.len());
    for &epsilon in &config.epsilons {
        let mut splits = Vec::with_capacity(config.splits);
        for split in 0..config.splits {
            let (cal, test) = split_indices(pool.len(), split);
            let pick = |idx: &[usize]| -> Result<Vec<&WindowExitStats>> {
                idx.iter()
                    .map(|&i| pool.get(i).ok_or_else(|| anyhow!("pool index {i}")))
                    .collect()
            };
            let (cal, test) = (pick(&cal)?, pick(&test)?);
            let certificate = ltt_on(&cal, tempered, config, epsilon)?;
            let ltt = arm(
                &test,
                tempered,
                certificate.threshold,
                config.min_levels,
                k_levels,
            )?;
            let (tracker, audits) = track(
                &test,
                tempered,
                certificate.threshold,
                config,
                epsilon,
                split as u64,
            )?;
            splits.push(SplitResult {
                split,
                fixed: arm(
                    &test,
                    ExitScore::Raw,
                    Some(config.fixed_threshold),
                    config.min_levels,
                    k_levels,
                )?,
                oracle_raw: oracle(&test, ExitScore::Raw, config, epsilon, k_levels)?,
                oracle_tempered: oracle(&test, tempered, config, epsilon, k_levels)?,
                ltt_violation: ltt.risk > epsilon,
                ltt_calibration_risk: certificate
                    .rejected
                    .checked_sub(1)
                    .and_then(|g| certificate.empirical_risk.get(g).copied()),
                ltt_rejected: certificate.rejected,
                ltt_risk_by_field: risk_by_field(
                    &test,
                    tempered,
                    certificate.threshold,
                    config.min_levels,
                )?,
                ltt,
                tracker,
                tracker_audits: audits,
            });
        }
        per_epsilon.push(summarise(epsilon, splits, config));
    }
    let drift = drift_arms(pool, tempered, config, k_levels)?;
    let verdict = if per_epsilon.iter().any(|e| e.verdict == Verdict::Fail) {
        Verdict::Fail
    } else if per_epsilon.iter().all(|e| e.verdict == Verdict::Pass) {
        Verdict::Pass
    } else {
        Verdict::Inconclusive
    };
    Ok(ExitTrialReport {
        source,
        pool_windows: pool.len(),
        temperature_windows: temperature_set.len(),
        levels: k_levels,
        temperature_index: t_index,
        temperature: tau,
        temperature_nll,
        per_epsilon,
        drift,
        verdict,
    })
}

/// (E): calibrate on each field's pool windows, deploy on every other field.
fn drift_arms(
    pool: &[WindowExitStats],
    score: ExitScore,
    config: &ExitTrialConfig,
    k_levels: usize,
) -> Result<Vec<DriftResult>> {
    let mut fields: Vec<String> = pool.iter().map(|w| w.field.clone()).collect();
    fields.sort();
    fields.dedup();
    let mut out = Vec::new();
    for &epsilon in &config.epsilons {
        for from in &fields {
            let cal: Vec<&WindowExitStats> = pool.iter().filter(|w| &w.field == from).collect();
            let certificate = ltt_on(&cal, score, config, epsilon)?;
            for to in fields.iter().filter(|f| *f != from) {
                let test: Vec<&WindowExitStats> = pool.iter().filter(|w| &w.field == to).collect();
                let fixed = arm(
                    &test,
                    score,
                    certificate.threshold,
                    config.min_levels,
                    k_levels,
                )?;
                let (tracked, audits) =
                    track(&test, score, certificate.threshold, config, epsilon, 0)?;
                out.push(DriftResult {
                    epsilon,
                    calibrated_on: from.clone(),
                    deployed_on: to.clone(),
                    calibration_risk: certificate
                        .rejected
                        .checked_sub(1)
                        .and_then(|g| certificate.empirical_risk.get(g).copied()),
                    fixed,
                    tracked,
                    audits,
                });
            }
        }
    }
    Ok(out)
}

/// Re-run the real decoder with `exit` on each window and compare with the
/// offline sweep: the exit level must be the one the stats predict, the
/// codes the first levels of the plain decode, and the tokens the argmax of
/// that prefix.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IntegrityReport {
    pub exit: EarlyExit,
    pub windows: usize,
    pub level_matches: usize,
    pub code_matches: usize,
    pub token_matches: usize,
    /// Windows the exit fired on (non-vacuity).
    pub exits: usize,
}

/// See [`IntegrityReport`]. Each pair is a window and its probe under
/// `setup`; `score` must be the score `exit` computes.
pub fn integrity_check<B: Backend>(
    codec: &dyn ConceptCodec<B>,
    model: &dyn LevelModel<B>,
    pairs: &[(&ExitWindow, &WindowExitStats)],
    exit: EarlyExit,
    score: ExitScore,
    setup: &ProbeSetup,
    device: &B::Device,
) -> Result<IntegrityReport> {
    ensure!(
        setup.source == LossSource::Generated,
        "the integrity check re-runs the decoder, so it needs the generated source"
    );
    let vocab = codec.vocab_size();
    let decoder = Decoder::new(codec, model, device);
    let mut report = IntegrityReport {
        exit,
        windows: pairs.len(),
        level_matches: 0,
        code_matches: 0,
        token_matches: 0,
        exits: 0,
    };
    for &(window, stat) in pairs {
        let plain_config = DecodeConfig {
            sampler: setup.sampler,
            seed: window.seed,
            ..DecodeConfig::default()
        };
        let exit_config = DecodeConfig {
            early_exit: Some(exit),
            ..plain_config.clone()
        };
        let prompt = || {
            setup
                .use_prompt
                .then(|| token_tensor::<B>(&window.prompt, device))
        };
        let budget = DecodeBudget::unlimited();
        let plain = decoder.decode(prompt(), 1, &plain_config, &budget, None)?;
        let out = decoder.decode(prompt(), 1, &exit_config, &budget, None)?;
        let k_levels = stat.levels();
        let predicted = exit_level(&stat.confidence(score)?, exit.threshold, exit.min_levels);
        let realised = out.report.early_exit_level.unwrap_or(k_levels);
        report.exits += usize::from(out.report.early_exit_level.is_some());
        report.level_matches += usize::from(predicted == realised);
        let prefix = plain
            .codes
            .get(..realised)
            .ok_or_else(|| anyhow!("plain decode has fewer than {realised} levels"))?;
        report.code_matches += usize::from(prefix == out.codes.as_slice());
        let codes = level_tensors::<B>(prefix, device)?;
        let logits = level_logits(codec, &codes, realised)?;
        let expected: Vec<usize> = logits.chunks_exact(vocab).map(argmax).collect();
        report.token_matches += usize::from(out.tokens.first() == Some(&expected));
    }
    Ok(report)
}

/// Reject a report whose integrity counts are not all equal to its window
/// count.
pub fn require_integrity(report: &IntegrityReport) -> Result<()> {
    let n = report.windows;
    if report.level_matches != n || report.code_matches != n || report.token_matches != n {
        bail!(
            "integrity check failed: of {n} windows, {} exit levels, {} code prefixes and {} token rows match",
            report.level_matches,
            report.code_matches,
            report.token_matches
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn binomial_pmf_direct(n: usize, p: f64, j: usize) -> f64 {
        let mut c = 1.0f64;
        for i in 0..j {
            c = c * (n - i) as f64 / (i + 1) as f64;
        }
        c * p.powi(j as i32) * (1.0 - p).powi((n - j) as i32)
    }

    #[test]
    fn test_binomial_cdf_matches_a_direct_sum() -> anyhow::Result<()> {
        for &(n, p) in &[(1usize, 0.3), (10, 0.05), (25, 0.5), (40, 0.9)] {
            let mut total = 0.0;
            for k in 0..=n {
                total += binomial_pmf_direct(n, p, k);
                let got = binomial_cdf(n, p, k)?;
                assert!(
                    (got - total.min(1.0)).abs() < 1e-12,
                    "n {n} p {p} k {k}: {got} vs {total}"
                );
            }
        }
        assert_eq!(binomial_cdf(5, 0.0, 0)?, 1.0);
        assert_eq!(binomial_cdf(5, 1.0, 4)?, 0.0);
        assert!(binomial_cdf(5, 1.5, 1).is_err());
        Ok(())
    }

    #[test]
    fn test_hb_p_value_is_one_at_or_above_the_target_and_falls_below_it() -> anyhow::Result<()> {
        assert_eq!(hoeffding_bentkus_p_value(0.05, 100, 0.05)?, 1.0);
        assert_eq!(hoeffding_bentkus_p_value(0.2, 100, 0.05)?, 1.0);
        let mut last = 1.0;
        for risk in [0.04, 0.03, 0.02, 0.01, 0.0] {
            let p = hoeffding_bentkus_p_value(risk, 1000, 0.05)?;
            assert!(p <= last + 1e-15, "{risk}: {p} > {last}");
            last = p;
        }
        assert!(last < 1e-10);
        assert!(hoeffding_bentkus_p_value(0.01, 0, 0.05).is_err());
        assert!(hoeffding_bentkus_p_value(0.01, 10, 0.0).is_err());
        Ok(())
    }

    #[test]
    fn test_ltt_picks_the_last_rejected_point_in_sequence() -> anyhow::Result<()> {
        let grid = [0.9, 0.8, 0.7, 0.6];
        let n = 2000;
        // risks 0, 0, 0.5, 0: fixed-sequence testing stops at 0.7 and never
        // reaches the safe 0.6 behind it.
        let losses = vec![
            vec![0.0; n],
            vec![0.0; n],
            (0..n).map(|j| (j % 2) as f64).collect(),
            vec![0.0; n],
        ];
        let cert = ltt_threshold(&losses, &grid, 0.05, 0.1)?;
        assert_eq!(cert.rejected, 2);
        assert_eq!(cert.threshold, Some(0.8));
        let none = ltt_threshold(&[vec![1.0; 10]], &[0.5], 0.05, 0.1)?;
        assert_eq!(none.threshold, None);
        assert!(ltt_threshold(&[vec![0.0; 3], vec![0.0; 3]], &[0.5, 0.6], 0.05, 0.1).is_err());
        assert!(ltt_threshold(&[vec![2.0; 3]], &[0.5], 0.05, 0.1).is_err());
        Ok(())
    }

    #[test]
    fn test_exit_level_takes_the_first_confident_level_after_the_minimum() {
        let conf = [0.95, 0.2, 0.99];
        assert_eq!(exit_level(&conf, 0.9, 1), 1);
        assert_eq!(exit_level(&conf, 0.9, 2), 3);
        assert_eq!(exit_level(&conf, 0.999, 1), 4);
        assert_eq!(exit_level(&conf, 0.0, 3), 3);
    }

    #[test]
    fn test_tracker_raises_the_threshold_when_audits_disagree() -> anyhow::Result<()> {
        let mut t = ExitTracker::new(0.5, 0.05, 0.2, 0.9)?;
        for _ in 0..10 {
            t.observe(1.0)?;
        }
        assert!(t.theta > 0.5);
        let high = t.theta;
        for _ in 0..200 {
            t.observe(0.0)?;
        }
        assert!(t.theta < high);
        assert!((0.0..=1.0).contains(&t.theta));
        assert!(t.observe(1.5).is_err());
        Ok(())
    }

    #[test]
    fn test_grids_are_the_preregistered_ones() -> anyhow::Result<()> {
        let grid = preregistered_grid();
        assert_eq!(grid.len(), 121);
        assert!((grid.first().context("expected a first item")? - 0.999999).abs() < 1e-12);
        assert_eq!(*grid.last().context("expected a last item")?, 0.0);
        assert!(grid.windows(2).all(|w| w[0] > w[1]));
        let taus = preregistered_temperatures();
        assert_eq!(taus.len(), 49);
        assert_eq!(taus[24], 1.0);
        assert!((taus[0] - 0.25).abs() < 1e-15 && (taus[48] - 4.0).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn test_split_indices_partition_the_pool() {
        let (a, b) = split_indices(10, 3);
        let mut all: Vec<usize> = a.iter().chain(&b).copied().collect();
        all.sort_unstable();
        assert_eq!(all, (0..10).collect::<Vec<_>>());
        assert_eq!(a.len(), 5);
        assert_ne!(split_indices(10, 3), split_indices(10, 4));
    }

    #[test]
    fn test_evenly_spaced_windows_hold_aside_every_sixth() -> anyhow::Result<()> {
        let tokens: Vec<u16> = (0..1000u16).collect();
        let (kept, held) = evenly_spaced_windows("f", &tokens, 12, 2, 4, 6, 100)?;
        assert_eq!(held.len(), 2);
        assert_eq!(kept.len(), 10);
        assert_eq!(held[0].index, 5);
        assert_eq!(held[0].seed, 105);
        let stride = (1000 - 6) / 11;
        assert_eq!(held[0].offset, 5 * stride);
        assert_eq!(
            held[0].prompt,
            vec![(5 * stride) as u16, (5 * stride + 1) as u16]
        );
        assert_eq!(held[0].target.len(), 4);
        Ok(())
    }
}
