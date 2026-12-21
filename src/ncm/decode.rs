//! Decoding strategies for NCM level-wise generators.
//!
//! Plain NCM decoding makes one target call per level, coarse to fine: the
//! codes of level `k` are drawn from `target.level_logits(k, ẑ^(k), prompt)`,
//! independently per code, and the emitted tokens are the argmax of the
//! codec's decoder on the final reconstruction `ẑ^(K)`. Every strategy in this
//! module is an optional layer over that loop. Each is a field of
//! [`DecodeConfig`], they compose freely, and with all of them off
//! ([`DecodeConfig::default`]) the result *is* plain decoding.
//!
//! | strategy | field | what it does |
//! |---|---|---|
//! | plain sampling | [`DecodeConfig::sampler`] | greedy, temperature and top-k per code |
//! | level early exit | [`DecodeConfig::early_exit`] | stop after level `k` when the codec's decoder is confident at every position of `ẑ^(k)` |
//! | level speculation | [`DecodeConfig::speculation`] | a draft model proposes several levels, the target verifies them; output distribution is the target's exactly |
//! | immune repair | [`DecodeConfig::repair`] | re-encode the text so far, rewrite coarse codes the tokenizer disagrees with and the target was unsure of, regenerate what depended on them |
//! | particles | [`DecodeConfig::particles`] | `N` sequences per prompt, resampled between levels, final pick by minimum Bayes risk |
//! | outline cache | [`DecodeConfig::outline_cache`] | reuse the coarse levels decoded earlier for the same prompt and model, with a seeded bypass |
//! | copy bypass | [`DecodeConfig::copy_bypass`] | induction-match copy candidate blended into plain-step codes (θ = 0 is plain) |
//! | energy tilt / MBR | [`DecodeConfig::energy_tilt`], [`DecodeConfig::energy_mbr`] | attractor-energy SMC potential at resampling; final pick by energy plus consensus |
//! | latent particles | [`DecodeConfig::latent_particles`] | soft-state previews per row, resampled by soft-mixture weight before codes commit |
//! | Jacobi decoding | [`DecodeConfig::jacobi`] | all remaining levels refined in parallel to the sequential greedy fixed point |
//! | datastore draft | [`DecodeConfig::datastore`] | a JL-keyed kNN datastore ([`datastore::DatastoreDraft`]) as the speculation draft |
//! | draft knobs | [`DecodeConfig::draft_knobs`] | per-level draft temperature/bias, tunable by [`spsa_tune_draft`] |
//!
//! # Order of operations
//!
//! Each step of the level loop is: (cache, once, before the loop) → one plain
//! level *or* one speculative span of levels → a repair round → an early-exit
//! probe → particle resampling. Early exit and resampling are therefore
//! decided at step boundaries; after a speculative span the exit is checked
//! once, at the end of the span.
//!
//! # Cost is reported, not promised
//!
//! "Never lose speed" is a design goal, not a guarantee. Every strategy draws
//! from one [`DecodeBudget`], and every output carries a [`DecodeReport`] that
//! counts what was actually spent: target forward passes, draft passes, codec
//! calls, probes, repairs. A multi-level verification counts as one target
//! pass only when the target says [`LevelModel::batches_levels`]; otherwise
//! the verification is made level by level and costs exactly what plain
//! decoding of those levels costs, so speculation against a non-batching
//! target saves no target calls and adds the draft's. The report never
//! contains a "speed-up" figure — compare `level_calls` with the number of
//! levels yourself, on your hardware.
//!
//! # Randomness
//!
//! All draws come from ChaCha8 streams derived from [`DecodeConfig::seed`],
//! one stream per purpose (codes, draft, acceptance, resampling, repair,
//! cache bypass). A strategy that is off draws nothing, so turning one on
//! never perturbs the draws of the others; this is what makes "disabled ⇒
//! identical output" an exact statement.
//!
//! # Honesty
//!
//! These strategies are certified against small test doubles (`dblocks
//! verify`, group `ncm-decode`): the certificates prove the *mechanics* —
//! exactness of speculative sampling, identities when a strategy is off,
//! budget enforcement, honest counting. None of them has been run on a
//! trained nina model. Whether early exit, speculation, repair, particles or
//! the outline cache improve speed or quality there is unmeasured; such a
//! claim needs a measurement in this crate first.

use std::collections::HashMap;

use anyhow::{anyhow, bail, ensure, Context, Result};
use burn::tensor::{backend::Backend, Int, Tensor};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

use super::{ConceptCodec, LevelModel};

mod certify;
pub mod code_pool;
pub mod conformal;
pub mod datastore;
mod doubles;

pub(crate) use certify::certificate_checks;

// ------------------------------------------------------------------ config --

/// How each code is drawn from a level's logits. Codes within a level are
/// drawn independently, as the generator's factorised output says they are.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CodeSampler {
    /// Softmax temperature. `0` is greedy: the argmax, ties to the lowest
    /// code index.
    pub temperature: f64,
    /// Keep only the `k` most likely codes (ties to the lower index) before
    /// sampling; `None` keeps all.
    pub top_k: Option<usize>,
}

impl Default for CodeSampler {
    fn default() -> Self {
        Self::greedy()
    }
}

impl CodeSampler {
    /// Deterministic argmax decoding.
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: None,
        }
    }

    /// Ancestral sampling at `temperature`, no top-k.
    pub fn with_temperature(temperature: f64) -> Self {
        Self {
            temperature,
            top_k: None,
        }
    }

    /// Whether codes are the argmax rather than a draw.
    pub fn is_greedy(&self) -> bool {
        self.temperature <= 0.0
    }

    fn validate(&self) -> Result<()> {
        ensure!(
            self.temperature.is_finite() && self.temperature >= 0.0,
            "sampler.temperature must be finite and >= 0 (0 is greedy), got {}",
            self.temperature
        );
        if let Some(k) = self.top_k {
            ensure!(k >= 1, "sampler.top_k must be at least 1 when set, got {k}");
        }
        Ok(())
    }

    /// The normalised distribution a code is drawn from at one position,
    /// written into `out`: one-hot at the argmax when greedy, otherwise the
    /// temperature softmax over the top-k codes.
    fn distribution(&self, logits: &[f32], out: &mut Vec<f64>) {
        out.clear();
        out.resize(logits.len(), 0.0);
        if self.is_greedy() {
            if let Some(slot) = out.get_mut(argmax(logits)) {
                *slot = 1.0;
            }
            return;
        }
        let mut keep = vec![true; logits.len()];
        if let Some(k) = self.top_k.filter(|&k| k < logits.len()) {
            let mut order: Vec<usize> = (0..logits.len()).collect();
            order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
            keep.fill(false);
            for &index in order.iter().take(k) {
                keep[index] = true;
            }
        }
        let max = logits
            .iter()
            .zip(&keep)
            .filter(|(_, &kept)| kept)
            .map(|(&l, _)| f64::from(l))
            .fold(f64::NEG_INFINITY, f64::max);
        for ((slot, &l), &kept) in out.iter_mut().zip(logits).zip(&keep) {
            if kept {
                *slot = ((f64::from(l) - max) / self.temperature).exp();
            }
        }
        // The maximum kept term is exp(0) = 1, so the total is at least 1.
        let total: f64 = out.iter().sum();
        for slot in out.iter_mut() {
            *slot /= total;
        }
    }
}

/// Level early exit ("tuning fork": short answers skip the fine levels).
///
/// After a step leaves `k` levels decoded (`min_levels ≤ k < K`), the codec
/// decodes `ẑ^(k)`; if at every position of every sequence the most likely
/// token has probability at least `threshold`, decoding stops and emits those
/// tokens. NCM's tokenizer is trained with nested dropout precisely so that
/// `ẑ^(k)` is a usable partial reconstruction. A threshold above 1 can never
/// fire (a probability is at most 1), which reproduces plain decoding
/// exactly; each probe costs one codec decode, drawn from
/// [`DecodeBudget::max_probes`].
///
/// **Calibrated confidence (off by default).** With `temperature: Some(τ)`
/// a position's confidence is `max_v softmax(logits/τ)_v` instead of the raw
/// top probability: the temperature-scaled score a risk-controlled
/// threshold is calibrated on ([`conformal`]). `None` is the raw rule
/// bit for bit (certificate `early_exit_temperature_off_is_the_raw_rule`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EarlyExit {
    /// `θ`: the per-position confidence every position must reach.
    pub threshold: f64,
    /// Fewest levels decoded before an exit is allowed, at least 1.
    pub min_levels: usize,
    /// Softmax temperature of the confidence score; `None` uses the raw
    /// probabilities. Finite and positive when set.
    #[serde(default)]
    pub temperature: Option<f64>,
}

/// Level speculation ("draft and verify").
///
/// The draft model proposes `draft_levels` levels in sequence (each drafted
/// level conditions the next, exactly as the target would see it); the
/// target then verifies them. Per code this is standard speculative sampling
/// — accept the drafted code `d` with probability `min(1, p(d)/q(d))`, else
/// draw from `normalise(max(0, p − q))` — so every code is distributed as the
/// target's `p`. Level `k+1` is conditioned on level `k`, so only the longest
/// prefix of fully accepted levels is kept: the first level with any
/// rejection is emitted with its resampled codes and every drafted level
/// after it is discarded. Greedy decoding is the special case of one-hot
/// `p` and `q`: a code is accepted iff the two argmaxes agree, and the output
/// is plain greedy target decoding bit for bit.
///
/// Several sequences (a batch, or particles) share one level loop, so the
/// kept prefix is the shortest over the sequences. This preserves the
/// target's distribution: whether a sequence's later levels are kept depends
/// only on the other sequences' independent draws.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Speculation {
    /// Levels the draft proposes per verification, at least 1.
    pub draft_levels: usize,
}

/// Immune repair ("rest day: declare good or redo that level").
///
/// After each step with at least two levels decoded, the text decoded from
/// the current reconstruction is re-encoded by the codec, and each strictly
/// coarser level's codes are compared with the generated ones. A position is
/// *flagged* when the re-encoded code differs **and** the target's
/// probability for the generated code is below `confidence_guard` — the
/// autoimmunity guard: an unusual code the target was confident in is never
/// attacked. The coarsest level with a flag is repaired: one target call on
/// its (unchanged) conditioning gives the target's probability for each
/// re-encoded alternative, a flagged code is replaced by its alternative when
/// that probability is at least `min_alternative_probability`, and every
/// finer level is regenerated for the sequences that changed (one call per
/// level). Codes taken from the outline cache count as fully confident.
///
/// Why re-encode rather than re-quantise against
/// [`super::SoftConceptCodec::level_codebook`]: re-quantising a coarse level
/// against the current residual needs the codec's down-sampling and
/// projection from the latent `ẑ` to a level's code space, which the codec
/// traits do not expose. Re-encoding uses only [`ConceptCodec::encode`], i.e.
/// the frozen tokenizer's own quantiser, so a disagreement means exactly "the
/// tokenizer would have chosen a different coarse code for the text the finer
/// levels now spell". Each check costs one codec decode (shared with an
/// early-exit probe at the same step) and one encode, drawn from
/// [`DecodeBudget::max_probes`]; a repair round runs only if the budget can
/// still pay for every remaining plain level afterwards.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Repair {
    /// Flag only codes whose target probability is below this. `0` flags
    /// nothing; above `1` flags every disagreement, even a certain code.
    pub confidence_guard: f64,
    /// Replace a flagged code only if the target gives the re-encoded
    /// alternative at least this probability, in `[0, 1]`.
    pub min_alternative_probability: f64,
}

/// Particles ("weather: hold a cloud of outlines, resolve late").
///
/// `count` sequences per prompt are decoded in parallel through the batch
/// dimension (one target call per level serves all of them). Each particle
/// carries a log-weight that grows by `tilt · Σ log p_target(code)` over the
/// codes it draws (`p_target` at temperature 1, no top-k). When a prompt's
/// effective sample size `1 / Σ w²` drops below `ess_threshold · count`, its
/// particles are resampled systematically (seeded) and their weights reset.
/// This is sequential Monte Carlo whose target is the *tilted* distribution
/// `∝ Π_k p(level k | coarser)^(1 + tilt)` — sharper than the model, not the
/// model itself; `tilt = 0` never resamples, and is `count` independent
/// samples. The final sequence per prompt is the minimum-Bayes-risk choice:
/// the particle minimising the weight-averaged token Hamming distance to the
/// others (ties to the lowest index). `count = 1` is plain sampling exactly.
/// A repair adjusts a particle's weight by the change in its log-probability.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Particles {
    /// Particles per prompt, at least 1; clamped to
    /// [`DecodeBudget::max_particles`].
    pub count: usize,
    /// Weight exponent on the target's log-probability, finite and `>= 0`.
    pub tilt: f64,
    /// Resample when the effective sample size falls below this fraction of
    /// `count`, in `[0, 1]`.
    pub ess_threshold: f64,
}

/// Outline cache ("erosion: well-worn channels", with a "flash flood"
/// override).
///
/// The first `levels` levels decoded for a prompt are stored in an
/// [`OutlineCache`] under the exact prompt tokens, `model_id`, the level
/// schedule and the codebook size; a later decode of the same prompt with the
/// same model reuses them and skips those target calls (reported as
/// `cached_levels`). With probability `bypass_probability` (seeded) the cache
/// is ignored and the outline regenerated and stored afresh, so decoding is
/// not trapped in one groove. An outline is never shared across model ids.
/// All sequences of a batch must hit for any call to be skipped; with
/// particles, every particle of a prompt starts from that prompt's outline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OutlineCacheUse {
    /// Coarse levels to store and reuse, in `1..=K`.
    pub levels: usize,
    /// Probability of ignoring a hit and regenerating, in `[0, 1]`.
    pub bypass_probability: f64,
    /// Identity of the target model; outlines never cross ids.
    pub model_id: String,
}

/// Induction copy bypass ("skip the expensive path when a prefix match
/// predicts the output").
///
/// In a plain step, codes are drawn left to right within the level. When
/// the last `n` codes already drawn in this row occurred earlier in the
/// same row with a known continuation `c`, `theta` of the probability mass
/// is moved to `c`: the sampled distribution becomes
/// `(1 − θ)·p + θ·e_c`, where `p` is the sampler's distribution (the
/// one-hot argmax when greedy). `theta = 0` moves no mass and takes the
/// plain path exactly — no candidate is blended and no extra draw is made,
/// so the output is bit-identical to plain decoding with the same seed.
/// Hits are counted in [`DecodeReport::copy_hits`]. The bypass applies to
/// plain steps only; speculative verification, repair regeneration and
/// Jacobi iteration draw their codes without it (Jacobi with `theta > 0`
/// is refused at decode start).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CopyBypass {
    /// Prefix length `n` of the induction match, at least 1.
    pub n: usize,
    /// Probability mass moved to the copy candidate, in `[0, 1]`.
    pub theta: f64,
}

/// The continuation code of the most recent earlier occurrence of the last
/// `n` codes of `prefix`: the code following that occurrence, when the
/// occurrence is complete inside `prefix`. `None` when there is no match,
/// when `n` is 0, or when fewer than `n` codes precede.
pub fn copy_candidate(prefix: &[usize], n: usize) -> Option<usize> {
    if n == 0 || prefix.len() <= n {
        return None;
    }
    let suffix_start = prefix.len() - n;
    let suffix = prefix.get(suffix_start..)?;
    // The continuation index `j` is the end of an earlier occurrence; it
    // is itself inside the prefix, so the candidate code is already drawn.
    // The most recent occurrence wins.
    let mut end = prefix.len() - 1;
    loop {
        let start = end.checked_sub(n)?;
        if prefix.get(start..end) == Some(suffix) {
            return prefix.get(end).copied();
        }
        if end == 0 {
            return None;
        }
        end -= 1;
    }
}

/// For every position of `codes`, the copy candidate from the codes before
/// it (see [`copy_candidate`]).
pub fn copy_candidates(codes: &[usize], n: usize) -> Vec<Option<usize>> {
    (0..codes.len())
        .map(|i| codes.get(..i).and_then(|prefix| copy_candidate(prefix, n)))
        .collect()
}

/// Energy tilt for particle resampling (idea 22): a particle's weight is
/// also multiplied by `exp(−β·E)`, where `E` is its accumulated per-level
/// mean attractor energy ([`LevelModel::level_attractor_energy`]). The
/// tilt enters the effective log-weight used at resampling and at the
/// final MBR weighting; `β = 0` probes the energy but moves no weight.
/// Enabled against a target that returns no energy is an error naming
/// `energy_tilt`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EnergyTilt {
    /// Inverse-temperature `β` on the energy, finite and `>= 0`.
    pub beta: f64,
}

/// Latent particles (idea 23): SMC over soft concept states.
///
/// Per plain level, each row's soft state `ẑ` is tiled `previews` times,
/// perturbed by seeded Gaussian noise of scale `sigma`, and previewed
/// through [`LevelModel::preview_level_logits`]. Preview `n` of a row is
/// weighted `w_n ∝ exp(Σ_i log Σ_j q_n(i,j)·p̄(i,j))`, where `q_n` is the
/// preview's own softmax distribution at position `i` and `p̄` is the
/// mean of the previews' distributions at that position (the soft
/// concept mixture); one preview per row is resampled from those weights
/// (seeded) and its logits are sampled as in plain decoding. With
/// `previews = 1` and `sigma = 0` the single preview must reproduce plain
/// logits, nothing is drawn for the pick, and the result is plain
/// decoding bit for bit. Enabled against a target returning no preview is
/// an error naming `latent_particles`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LatentParticles {
    /// Soft-state previews per row, at least 1.
    pub previews: usize,
    /// Gaussian perturbation scale `σ` on the soft state, finite and `>= 0`.
    pub sigma: f64,
}

/// Jacobi level decoding (idea 01): greedy fixed-point iteration over
/// levels.
///
/// All remaining levels are refined together: guesses for every level are
/// iterated, each round making one batched
/// [`LevelModel::levels_logits`] call conditioned on the current guesses
/// of the coarser levels and setting every guess to its argmax, until the
/// guesses stop changing. By induction on the level, round `r` fixes the
/// first `r` remaining levels, so the iteration reaches the sequential
/// greedy output in at most as many rounds as there are remaining levels;
/// codes and their log-probabilities are committed from the final round's
/// logits. Guesses are seeded from the speculation/datastore draft's
/// argmaxes when one is configured, else from zeros.
///
/// Jacobi decoding is greedy and sampler-independent by construction: the
/// configured sampler is ignored on this path, and combining it with a
/// positive copy bypass or with latent particles is refused at decode
/// start. It requires a target that [`LevelModel::batches_levels`];
/// against any other target decoding fails naming `jacobi`. Iterations
/// are counted in [`DecodeReport::jacobi_iterations`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct JacobiDecode {}

/// JL-keyed level datastore used as the speculation draft (as-12):
/// the draft model attached with [`Decoder::with_draft`] is expected to
/// be a [`datastore::DatastoreDraft`]. This is the draft-only form of the
/// datastore — the target's distribution is unchanged. (The interpolating
/// form `p = (1−λ_k)p_gen + λ_k p_kNN` exists on
/// [`datastore::LevelDatastore`] for callers who want it in their own
/// loop; it changes the distribution and is not applied here.) Setting
/// both `datastore` and [`DecodeConfig::speculation`] is refused.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DatastoreUse {
    /// Levels the datastore draft proposes per verification, at least 1.
    pub draft_levels: usize,
}

/// Per-level knobs applied to draft logits in speculative verification
/// (as-10): the drafted distribution at level `k` is
/// `softmax(logits_k / temperature_k + bias_k)`. The identity knobs
/// (`temperature = 1`, `bias = 0` at every level) leave the draft logits
/// untouched — the transform is skipped, so a decode with identity knobs
/// is bit-identical to one without knobs. Knobs are tuned forward-only
/// by [`spsa_tune_draft`], which maximises measured expected acceptance;
/// whatever the knobs, verification still emits target-distributed codes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DraftKnobs {
    /// Per-level temperature, one finite positive value per level.
    pub temperature: Vec<f64>,
    /// Per-level logit bias, `[level][code]`, finite values.
    pub bias: Vec<Vec<f32>>,
}

impl DraftKnobs {
    /// Knobs that change nothing, for a schedule of `levels` levels and a
    /// codebook of `codebook` codes. Shape errors against the real
    /// schedule/codebook are reported by [`DraftKnobs::validate`], which a
    /// decode runs before drawing anything.
    pub fn identity(levels: usize, codebook: usize) -> Self {
        Self {
            temperature: vec![1.0; levels],
            bias: vec![vec![0.0; codebook]; levels],
        }
    }

    /// Whether every level's transform would be skipped.
    pub fn is_identity(&self) -> bool {
        self.temperature.iter().all(|&t| t == 1.0)
            && self.bias.iter().all(|row| row.iter().all(|&b| b == 0.0))
    }

    /// Check shapes against a schedule of `levels` levels and a codebook
    /// of `codebook` codes, naming the field at fault.
    pub fn validate(&self, levels: usize, codebook: usize) -> Result<()> {
        ensure!(
            self.temperature.len() == levels,
            "draft_knobs.temperature must hold one value per level ({levels}), got {}",
            self.temperature.len()
        );
        ensure!(
            self.bias.len() == levels,
            "draft_knobs.bias must hold one row per level ({levels}), got {}",
            self.bias.len()
        );
        for (level, &temperature) in self.temperature.iter().enumerate() {
            ensure!(
                temperature.is_finite() && temperature > 0.0,
                "draft_knobs.temperature[{level}] must be finite and > 0, got {temperature}"
            );
        }
        for (level, row) in self.bias.iter().enumerate() {
            ensure!(
                row.len() == codebook,
                "draft_knobs.bias[{level}] must hold one value per code ({codebook}), got {}",
                row.len()
            );
            ensure!(
                row.iter().all(|b| b.is_finite()),
                "draft_knobs.bias[{level}] holds a non-finite value"
            );
        }
        Ok(())
    }
}

/// Which strategies run, and with what settings. The default is plain greedy
/// decoding with every strategy off.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct DecodeConfig {
    /// Per-code sampling rule.
    pub sampler: CodeSampler,
    /// Seed of every random stream.
    pub seed: u64,
    /// Level early exit; `None` decodes every level.
    pub early_exit: Option<EarlyExit>,
    /// Level speculation; needs a draft model ([`Decoder::with_draft`]).
    pub speculation: Option<Speculation>,
    /// Immune repair.
    pub repair: Option<Repair>,
    /// Particles.
    pub particles: Option<Particles>,
    /// Outline cache; needs an [`OutlineCache`] passed to [`Decoder::decode`].
    pub outline_cache: Option<OutlineCacheUse>,
    /// Induction copy bypass in plain steps; `theta = 0` is plain decoding.
    #[serde(default)]
    pub copy_bypass: Option<CopyBypass>,
    /// Attractor-energy tilt of particle weights at resampling.
    #[serde(default)]
    pub energy_tilt: Option<EnergyTilt>,
    /// Energy-MBR final pick: minimise `E_total + λ · mean Hamming`.
    #[serde(default)]
    pub energy_mbr: Option<f64>,
    /// Soft-state latent previews per plain level.
    #[serde(default)]
    pub latent_particles: Option<LatentParticles>,
    /// Jacobi fixed-point decoding over all remaining levels; needs a
    /// target that batches levels.
    #[serde(default)]
    pub jacobi: Option<JacobiDecode>,
    /// Datastore draft ([`datastore::DatastoreDraft`]) for speculation;
    /// needs a draft model. Mutually exclusive with `speculation`.
    #[serde(default)]
    pub datastore: Option<DatastoreUse>,
    /// Per-level draft temperature/bias applied inside verification.
    #[serde(default)]
    pub draft_knobs: Option<DraftKnobs>,
}

impl DecodeConfig {
    /// Check every field against a schedule of `levels` levels, naming the
    /// field at fault.
    pub fn validate(&self, levels: usize) -> Result<()> {
        ensure!(
            levels >= 1,
            "decoding needs a schedule with at least one level"
        );
        self.sampler.validate()?;
        if let Some(exit) = &self.early_exit {
            ensure!(
                exit.threshold.is_finite() && exit.threshold >= 0.0,
                "early_exit.threshold must be finite and >= 0, got {}",
                exit.threshold
            );
            ensure!(
                (1..=levels).contains(&exit.min_levels),
                "early_exit.min_levels must be in 1..={levels}, got {}",
                exit.min_levels
            );
            if let Some(tau) = exit.temperature {
                ensure!(
                    tau.is_finite() && tau > 0.0,
                    "early_exit.temperature must be finite and > 0 when set, got {tau}"
                );
            }
        }
        if let Some(spec) = &self.speculation {
            ensure!(
                spec.draft_levels >= 1,
                "speculation.draft_levels must be at least 1, got {}",
                spec.draft_levels
            );
        }
        if let Some(repair) = &self.repair {
            ensure!(
                repair.confidence_guard.is_finite() && repair.confidence_guard >= 0.0,
                "repair.confidence_guard must be finite and >= 0, got {}",
                repair.confidence_guard
            );
            ensure!(
                (0.0..=1.0).contains(&repair.min_alternative_probability),
                "repair.min_alternative_probability must be in [0, 1], got {}",
                repair.min_alternative_probability
            );
        }
        if let Some(particles) = &self.particles {
            ensure!(
                particles.count >= 1,
                "particles.count must be at least 1, got {}",
                particles.count
            );
            ensure!(
                particles.tilt.is_finite() && particles.tilt >= 0.0,
                "particles.tilt must be finite and >= 0, got {}",
                particles.tilt
            );
            ensure!(
                (0.0..=1.0).contains(&particles.ess_threshold),
                "particles.ess_threshold must be in [0, 1], got {}",
                particles.ess_threshold
            );
        }
        if let Some(cache) = &self.outline_cache {
            ensure!(
                (1..=levels).contains(&cache.levels),
                "outline_cache.levels must be in 1..={levels}, got {}",
                cache.levels
            );
            ensure!(
                (0.0..=1.0).contains(&cache.bypass_probability),
                "outline_cache.bypass_probability must be in [0, 1], got {}",
                cache.bypass_probability
            );
            ensure!(
                !cache.model_id.is_empty(),
                "outline_cache.model_id must not be empty"
            );
        }
        if let Some(copy) = &self.copy_bypass {
            ensure!(
                copy.n >= 1,
                "copy_bypass.n must be at least 1, got {}",
                copy.n
            );
            ensure!(
                copy.theta.is_finite() && (0.0..=1.0).contains(&copy.theta),
                "copy_bypass.theta must be in [0, 1], got {}",
                copy.theta
            );
        }
        if let Some(tilt) = &self.energy_tilt {
            ensure!(
                tilt.beta.is_finite() && tilt.beta >= 0.0,
                "energy_tilt.beta must be finite and >= 0, got {}",
                tilt.beta
            );
        }
        if let Some(lambda) = self.energy_mbr {
            ensure!(
                lambda.is_finite() && lambda >= 0.0,
                "energy_mbr must be finite and >= 0 (it is the MBR weight λ), got {lambda}"
            );
        }
        if let Some(latent) = &self.latent_particles {
            ensure!(
                latent.previews >= 1,
                "latent_particles.previews must be at least 1, got {}",
                latent.previews
            );
            ensure!(
                latent.sigma.is_finite() && latent.sigma >= 0.0,
                "latent_particles.sigma must be finite and >= 0, got {}",
                latent.sigma
            );
        }
        if let Some(use_) = &self.datastore {
            ensure!(
                use_.draft_levels >= 1,
                "datastore.draft_levels must be at least 1, got {}",
                use_.draft_levels
            );
        }
        ensure!(
            !(self.speculation.is_some() && self.datastore.is_some()),
            "speculation and datastore are both set; configure one draft strategy, not both"
        );
        if let Some(knobs) = &self.draft_knobs {
            ensure!(
                knobs.temperature.len() == levels,
                "draft_knobs.temperature must hold one value per level ({levels}), got {}",
                knobs.temperature.len()
            );
            ensure!(
                knobs.bias.len() == levels,
                "draft_knobs.bias must hold one row per level ({levels}), got {}",
                knobs.bias.len()
            );
            for (level, &temperature) in knobs.temperature.iter().enumerate() {
                ensure!(
                    temperature.is_finite() && temperature > 0.0,
                    "draft_knobs.temperature[{level}] must be finite and > 0, got {temperature}"
                );
            }
            for (level, row) in knobs.bias.iter().enumerate() {
                ensure!(
                    row.iter().all(|b| b.is_finite()),
                    "draft_knobs.bias[{level}] holds a non-finite value"
                );
            }
        }
        Ok(())
    }
}

/// What a decode may spend. Every strategy draws from it; when a counter is
/// exhausted the optional strategies stand down (speculation falls back to
/// plain levels, repair and probes are skipped), and when target calls run
/// out the decode stops and emits the partial reconstruction it has, with
/// [`DecodeReport::stopped_by_budget`] set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct DecodeBudget {
    /// Target forward passes (a batched multi-level verification is one).
    pub max_level_calls: usize,
    /// Draft forward passes.
    pub max_draft_calls: usize,
    /// Repair rounds (each costs one target call plus one per regenerated level).
    pub max_repairs: usize,
    /// Particles per prompt; at least 1.
    pub max_particles: usize,
    /// Optional codec work: early-exit decodes and repair decode/encode pairs.
    pub max_probes: usize,
}

impl Default for DecodeBudget {
    fn default() -> Self {
        Self::unlimited()
    }
}

impl DecodeBudget {
    /// No limit on anything.
    pub fn unlimited() -> Self {
        Self {
            max_level_calls: usize::MAX,
            max_draft_calls: usize::MAX,
            max_repairs: usize::MAX,
            max_particles: usize::MAX,
            max_probes: usize::MAX,
        }
    }

    /// `Ok` iff every spending counter of `report` is within this budget; the
    /// error names the first counter that is not.
    pub fn admits(&self, report: &DecodeReport) -> Result<()> {
        for (name, spent, limit) in [
            ("level_calls", report.level_calls, self.max_level_calls),
            ("draft_calls", report.draft_calls, self.max_draft_calls),
            ("repairs", report.repairs, self.max_repairs),
            ("particles", report.particles, self.max_particles),
            ("probes", report.probes, self.max_probes),
        ] {
            ensure!(
                spent <= limit,
                "decode spent {spent} {name}, over the budget of {limit}"
            );
        }
        Ok(())
    }
}

/// What a decode actually did and spent. Counts, not claims.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecodeReport {
    /// Target forward passes. A multi-level verification counts as one only
    /// when the target [`LevelModel::batches_levels`].
    pub level_calls: usize,
    /// Of those, multi-level verifications made in one pass.
    pub batched_calls: usize,
    /// Levels the target evaluated in total (`>= level_calls`).
    pub level_evaluations: usize,
    /// Draft forward passes.
    pub draft_calls: usize,
    /// Codec reconstructions.
    pub reconstructs: usize,
    /// Codec token decodes (probes and the final decode; a probe reused as
    /// the final decode is counted once).
    pub decodes: usize,
    /// Codec encodes (repair checks).
    pub encodes: usize,
    /// Optional codec calls charged to [`DecodeBudget::max_probes`].
    pub probes: usize,
    /// Sequences in each call: batch × particles.
    pub rows: usize,
    /// Tokens emitted: batch × sequence length.
    pub tokens: usize,
    /// Levels in the emitted reconstruction.
    pub levels_used: usize,
    /// Levels decoded when early exit fired, if it did.
    pub early_exit_level: Option<usize>,
    /// Whether target calls ran out before the last level.
    pub stopped_by_budget: bool,
    /// Drafted levels accepted in full.
    pub accepted_drafts: usize,
    /// Drafted levels with at least one rejected code (emitted resampled).
    pub rejected_drafts: usize,
    /// Drafted levels thrown away after an earlier rejection or unverified.
    pub discarded_drafts: usize,
    /// Drafted codes accepted, over verified levels.
    pub accepted_draft_codes: usize,
    /// Drafted codes rejected and resampled.
    pub rejected_draft_codes: usize,
    /// Repair checks made (decode + re-encode + compare).
    pub repair_checks: usize,
    /// Repair rounds that spent a target call.
    pub repairs: usize,
    /// Coarse codes replaced by a repair.
    pub repaired_positions: usize,
    /// Finer levels regenerated after a repair.
    pub regenerated_levels: usize,
    /// Repairs that were flagged but not affordable.
    pub repairs_declined_for_budget: usize,
    /// Particles per prompt actually used.
    pub particles: usize,
    /// Resampling events (per prompt).
    pub resamples: usize,
    /// Prompts whose outline was found in the cache.
    pub cache_hits: usize,
    /// Prompts whose outline was not found (or bypassed).
    pub cache_misses: usize,
    /// Whether the seeded bypass ignored the cache this time.
    pub cache_bypassed: bool,
    /// Levels taken from the cache instead of the target.
    pub cached_levels: usize,
    /// Positions whose code was blended toward an induction copy
    /// candidate (`copy_bypass.theta > 0` only; theta 0 never blends).
    #[serde(default)]
    pub copy_hits: usize,
    /// Target energy probes made (one per level probed for the energy
    /// tilt / energy MBR). Probes are not level calls; they are counted
    /// here and nowhere else.
    #[serde(default)]
    pub energy_probes: usize,
    /// Latent preview rows evaluated (`previews × rows` per plain level,
    /// counted when latent particles are on).
    #[serde(default)]
    pub latent_previews: usize,
    /// Draft level calls made for the datastore draft.
    #[serde(default)]
    pub datastore_calls: usize,
    /// Jacobi fixed-point rounds made (one batched level call each).
    #[serde(default)]
    pub jacobi_iterations: usize,
}

/// A decoded batch and what it cost.
#[derive(Debug, Clone, PartialEq)]
pub struct DecodeOutput {
    /// Token ids, `tokens[row][position]`, one row per prompt.
    pub tokens: Vec<Vec<usize>>,
    /// Codes of every level used, `codes[level][row][position]`.
    pub codes: Vec<Vec<Vec<usize>>>,
    /// Realised cost and strategy outcomes.
    pub report: DecodeReport,
}

impl DecodeOutput {
    /// The tokens as an `[batch, L]` tensor.
    pub fn token_tensor<B: Backend>(&self, device: &B::Device) -> Result<Tensor<B, 2, Int>> {
        int_matrix(&self.tokens, device)
    }

    /// The codes as one `[batch, ℓ_k]` tensor per level used.
    pub fn code_tensors<B: Backend>(&self, device: &B::Device) -> Result<Vec<Tensor<B, 2, Int>>> {
        self.codes
            .iter()
            .map(|level| int_matrix(level, device))
            .collect()
    }
}

fn int_matrix<B: Backend>(rows: &[Vec<usize>], device: &B::Device) -> Result<Tensor<B, 2, Int>> {
    let width = rows.first().map_or(0, Vec::len);
    ensure!(
        rows.iter().all(|r| r.len() == width),
        "rows of a code/token matrix differ in length"
    );
    let flat = rows
        .iter()
        .flatten()
        .map(|&v| i64::try_from(v).with_context(|| format!("id {v} does not fit an i64")))
        .collect::<Result<Vec<i64>>>()?;
    Ok(Tensor::<B, 1, Int>::from_ints(flat.as_slice(), device).reshape([rows.len(), width]))
}

// ---------------------------------------------------------- outline cache --

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct OutlineKey {
    model_id: String,
    prompt: Vec<i64>,
    lengths: Vec<usize>,
    codebook: usize,
    levels: usize,
}

/// An in-memory least-recently-used store of coarse outlines, keyed by the
/// exact prompt tokens (no hash collisions), model id, schedule, codebook
/// size and outline depth.
#[derive(Debug, Clone)]
pub struct OutlineCache {
    capacity: usize,
    clock: u64,
    entries: HashMap<OutlineKey, (u64, Vec<Vec<usize>>)>,
}

impl OutlineCache {
    /// An empty cache holding at most `capacity` outlines.
    pub fn new(capacity: usize) -> Result<Self> {
        ensure!(
            capacity >= 1,
            "an OutlineCache needs capacity of at least 1, got {capacity}"
        );
        Ok(Self {
            capacity,
            clock: 0,
            entries: HashMap::new(),
        })
    }

    /// Outlines stored.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether nothing is stored.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Most outlines held at once.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Forget everything.
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    fn get(&mut self, key: &OutlineKey) -> Option<Vec<Vec<usize>>> {
        self.clock += 1;
        let clock = self.clock;
        self.entries.get_mut(key).map(|(used, outline)| {
            *used = clock;
            outline.clone()
        })
    }

    fn put(&mut self, key: OutlineKey, outline: Vec<Vec<usize>>) {
        self.clock += 1;
        if !self.entries.contains_key(&key) && self.entries.len() >= self.capacity {
            let oldest = self
                .entries
                .iter()
                .min_by_key(|(_, (used, _))| *used)
                .map(|(k, _)| k.clone());
            if let Some(oldest) = oldest {
                self.entries.remove(&oldest);
            }
        }
        self.entries.insert(key, (self.clock, outline));
    }
}

// ----------------------------------------------------------------- decoder --

/// Decodes with a frozen codec, a target level model and optionally a draft.
pub struct Decoder<'a, B: Backend> {
    codec: &'a dyn ConceptCodec<B>,
    target: &'a dyn LevelModel<B>,
    draft: Option<&'a dyn LevelModel<B>>,
    device: B::Device,
}

impl<'a, B: Backend> Decoder<'a, B> {
    /// A decoder for `target` over `codec`, building code tensors on `device`.
    pub fn new(
        codec: &'a dyn ConceptCodec<B>,
        target: &'a dyn LevelModel<B>,
        device: &B::Device,
    ) -> Self {
        Self {
            codec,
            target,
            draft: None,
            device: device.clone(),
        }
    }

    /// Attach the draft model level speculation proposes with.
    pub fn with_draft(mut self, draft: &'a dyn LevelModel<B>) -> Self {
        self.draft = Some(draft);
        self
    }

    /// Decode `batch` sequences, each conditioned on its row of `prompt`
    /// (`[batch, P]` token ids) if given. `cache` is required iff
    /// `config.outline_cache` is set.
    pub fn decode(
        &self,
        prompt: Option<Tensor<B, 2, Int>>,
        batch: usize,
        config: &DecodeConfig,
        budget: &DecodeBudget,
        mut cache: Option<&mut OutlineCache>,
    ) -> Result<DecodeOutput> {
        let schedule = self.codec.schedule();
        schedule.validate()?;
        let lengths = schedule.lengths().to_vec();
        config.validate(lengths.len())?;
        ensure!(
            batch >= 1,
            "decode needs a batch of at least one sequence, got {batch}"
        );
        ensure!(
            budget.max_particles >= 1,
            "budget.max_particles is 0, so not even one sequence per prompt can be decoded"
        );
        let codebook = self.codec.codebook_size();
        let vocab = self.codec.vocab_size();
        ensure!(codebook >= 1, "the codec reports codebook_size 0");
        ensure!(vocab >= 1, "the codec reports vocab_size 0");
        if let Some(knobs) = &config.draft_knobs {
            knobs.validate(lengths.len(), codebook)?;
        }
        if config.jacobi.is_some() {
            ensure!(
                self.target.batches_levels(),
                "config.jacobi needs a target whose levels_logits batches levels (batches_levels() is false)"
            );
            if let Some(copy) = &config.copy_bypass {
                ensure!(
                    copy.theta == 0.0,
                    "config.jacobi is greedy fixed-point decoding and cannot combine with copy_bypass.theta > 0; set copy_bypass.theta to 0 or drop jacobi"
                );
            }
            ensure!(
                config.latent_particles.is_none(),
                "config.jacobi is greedy fixed-point decoding and cannot combine with config.latent_particles; drop one"
            );
        }
        let wants_draft = config.speculation.is_some() || config.datastore.is_some();
        let draft = match (wants_draft, self.draft) {
            (true, None) => {
                bail!("config.speculation/config.datastore is set but the decoder has no draft model (use Decoder::with_draft)")
            }
            (true, Some(draft)) => Some(draft),
            (false, _) => None,
        };
        ensure!(
            config.outline_cache.is_none() || cache.is_some(),
            "config.outline_cache is set but no OutlineCache was passed to decode"
        );
        let particles = config
            .particles
            .as_ref()
            .map_or(1, |p| p.count)
            .min(budget.max_particles);
        let rows = batch
            .checked_mul(particles)
            .ok_or_else(|| anyhow!("batch {batch} × particles {particles} overflows"))?;

        if let Some(p) = &prompt {
            let [prompt_rows, _] = p.dims();
            ensure!(
                prompt_rows == batch,
                "the prompt has {prompt_rows} rows but batch is {batch}"
            );
        }
        // The cache keys on the exact prompt tokens; only read them back to
        // the host when a cache is in use.
        let prompt_tokens: Vec<Vec<i64>> = match (&prompt, &config.outline_cache) {
            (Some(p), Some(_)) => {
                let [_, width] = p.dims();
                let flat: Vec<i64> = p
                    .clone()
                    .into_data()
                    .convert::<i64>()
                    .iter::<i64>()
                    .collect();
                (0..batch)
                    .map(|row| {
                        flat.get(row * width..(row + 1) * width)
                            .map(<[i64]>::to_vec)
                            .ok_or_else(|| anyhow!("prompt row {row} of width {width} is missing"))
                    })
                    .collect::<Result<_>>()?
            }
            _ => vec![Vec::new(); batch],
        };
        let prompt = prompt.map(|p| {
            if particles > 1 {
                p.repeat_dim(0, particles)
            } else {
                p
            }
        });

        let ctx = Ctx {
            codec: self.codec,
            target: self.target,
            device: &self.device,
            config,
            budget,
            prompt,
            seq_len: schedule.seq_len(),
            lengths,
            codebook,
            vocab,
            latent: self.codec.latent_dim(),
            groups: batch,
            particles,
            rows,
            tilt: config.particles.as_ref().map_or(0.0, |p| p.tilt),
        };
        let mut run = Run {
            ctx,
            draft,
            codes: Vec::new(),
            conf: Vec::new(),
            logp: Vec::new(),
            energies: Vec::new(),
            energy_sum: vec![0.0; rows],
            energy_weight_sum: vec![0.0; rows],
            log_weight: vec![0.0; rows],
            version: 0,
            zhat: None,
            view: None,
            rng: Streams::new(config.seed),
            report: DecodeReport {
                rows,
                particles,
                ..DecodeReport::default()
            },
        };

        let keys = match (&config.outline_cache, cache.as_deref_mut()) {
            (Some(plan), Some(store)) => {
                let keys: Vec<OutlineKey> = prompt_tokens
                    .into_iter()
                    .map(|prompt| OutlineKey {
                        model_id: plan.model_id.clone(),
                        prompt,
                        lengths: run.ctx.lengths.clone(),
                        codebook,
                        levels: plan.levels,
                    })
                    .collect();
                run.consult_cache(store, plan, &keys)?;
                Some((plan.levels, keys))
            }
            _ => None,
        };

        run.decode_levels()?;
        let output = run.finish()?;

        if let (Some((levels, keys)), Some(store)) = (keys, cache) {
            if output.codes.len() >= levels {
                for (group, key) in keys.into_iter().enumerate() {
                    let outline = output
                        .codes
                        .iter()
                        .take(levels)
                        .map(|level| {
                            level.get(group).cloned().ok_or_else(|| {
                                anyhow!("decoded output has no row {group} to cache")
                            })
                        })
                        .collect::<Result<Vec<_>>>()?;
                    store.put(key, outline);
                }
            }
        }
        Ok(output)
    }
}

// ---------------------------------------------------------------- machinery --

/// One purpose, one stream: enabling a strategy never shifts another's draws.
struct Streams {
    code: ChaCha8Rng,
    draft: ChaCha8Rng,
    accept: ChaCha8Rng,
    resample: ChaCha8Rng,
    repair: ChaCha8Rng,
    cache: ChaCha8Rng,
    latent: ChaCha8Rng,
}

impl Streams {
    fn new(seed: u64) -> Self {
        let stream = |id: u64| {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            rng.set_stream(id);
            rng
        };
        Self {
            code: stream(1),
            draft: stream(2),
            accept: stream(3),
            resample: stream(4),
            repair: stream(5),
            cache: stream(6),
            latent: stream(7),
        }
    }
}

/// The positions of a length-`seq_len` sequence that segment `seg` (of
/// `len` segments) covers: those with `⌊pos · len / seq_len⌋` rounding up
/// at the boundaries, i.e. `[ceil(seg·seq_len/len), ceil((seg+1)·seq_len/len))`.
/// Non-empty for every `seg < len` when `len <= seq_len`.
pub(super) fn segment_span(seg: usize, len: usize, seq_len: usize) -> std::ops::Range<usize> {
    (seg * seq_len).div_ceil(len)..((seg + 1) * seq_len).div_ceil(len)
}

/// One standard-normal draw (Box-Muller; `1 - u` keeps the logarithm finite).
pub(super) fn standard_normal(rng: &mut ChaCha8Rng) -> f64 {
    let u1 = 1.0 - rng.random::<f64>();
    let u2 = rng.random::<f64>();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

/// Index of the largest value, ties to the lowest index.
fn argmax(values: &[f32]) -> usize {
    let mut best = 0usize;
    let mut best_value = f32::NEG_INFINITY;
    for (index, &value) in values.iter().enumerate() {
        if value > best_value {
            best = index;
            best_value = value;
        }
    }
    best
}

/// `max_v softmax(logits/τ)_v = 1 / Σ_v exp((l_v − l_max)/τ)` for one
/// position: the temperature-scaled confidence of [`EarlyExit::temperature`].
fn tempered_top_probability(logits: &[f32], temperature: f64) -> f64 {
    let max = logits
        .iter()
        .map(|&l| f64::from(l))
        .fold(f64::NEG_INFINITY, f64::max);
    let sum: f64 = logits
        .iter()
        .map(|&l| ((f64::from(l) - max) / temperature).exp())
        .sum();
    1.0 / sum
}

/// `ln softmax(logits/τ)_code` for one position.
fn tempered_log_prob(logits: &[f32], code: usize, temperature: f64) -> f64 {
    let max = logits
        .iter()
        .map(|&l| f64::from(l))
        .fold(f64::NEG_INFINITY, f64::max);
    let sum: f64 = logits
        .iter()
        .map(|&l| ((f64::from(l) - max) / temperature).exp())
        .sum();
    let picked = logits
        .get(code)
        .map_or(f64::NEG_INFINITY, |&l| f64::from(l));
    (picked - max) / temperature - sum.ln()
}

/// `ln Σ exp(l)` over one position's logits, computed stably.
fn log_normalizer(logits: &[f32]) -> f64 {
    let max = logits
        .iter()
        .map(|&l| f64::from(l))
        .fold(f64::NEG_INFINITY, f64::max);
    let sum: f64 = logits.iter().map(|&l| (f64::from(l) - max).exp()).sum();
    max + sum.ln()
}

/// The target's own log-probability (temperature 1, no top-k) of `code`.
fn log_prob(logits: &[f32], code: usize) -> f64 {
    logits.get(code).map_or(f64::NEG_INFINITY, |&l| {
        f64::from(l) - log_normalizer(logits)
    })
}

/// Inverse-CDF draw from non-negative weights with `u ∈ [0, 1)`.
fn draw_index(weights: &[f64], u: f64) -> usize {
    let total: f64 = weights.iter().sum();
    let target = u * total;
    let mut acc = 0.0;
    let mut last = 0usize;
    for (index, &w) in weights.iter().enumerate() {
        if w > 0.0 {
            last = index;
            acc += w;
            if target < acc {
                return index;
            }
        }
    }
    last
}

/// Speculative sampling of one code. `p` and `q` are the target's and the
/// draft's sampling distributions, `drafted` was drawn from `q`, `u` is a
/// uniform draw in `[0, 1)`. Returns the emitted code and whether the draft
/// was accepted. The emitted code is distributed exactly as `p`:
/// `P(c) = q(c)·min(1, p(c)/q(c)) + (1 − Σ_d min(p(d), q(d)))·r(c)` with
/// `r = max(0, p − q)/Σ max(0, p − q)`, which is `p(c)`.
fn speculative_code<R: Rng>(
    p: &[f64],
    q: &[f64],
    drafted: usize,
    u: f64,
    rng: &mut R,
    residual: &mut Vec<f64>,
) -> (usize, bool) {
    let pd = p.get(drafted).copied().unwrap_or(0.0);
    let qd = q.get(drafted).copied().unwrap_or(0.0);
    if qd > 0.0 && u < (pd / qd).min(1.0) {
        return (drafted, true);
    }
    residual.clear();
    residual.extend(p.iter().zip(q).map(|(a, b)| (a - b).max(0.0)));
    let mass: f64 = residual.iter().sum();
    let resample = rng.random::<f64>();
    // `mass` is 0 only when p == q, where rejection has probability 0 in
    // exact arithmetic; rounding can still get here, and p is then the
    // residual's limit.
    let code = if mass > 0.0 {
        draw_index(residual, resample)
    } else {
        draw_index(p, resample)
    };
    (code, false)
}

/// Systematic resampling: `n` evenly spaced points offset by `u ∈ [0, 1)`
/// against the cumulative normalised `weights`.
fn systematic_resample(weights: &[f64], u: f64) -> Vec<usize> {
    let n = weights.len();
    let mut picks = Vec::with_capacity(n);
    let mut cumulative = 0.0;
    let mut index = 0usize;
    for slot in 0..n {
        let point = (u + slot as f64) / n as f64;
        while index + 1 < n && cumulative + weights.get(index).copied().unwrap_or(0.0) <= point {
            cumulative += weights.get(index).copied().unwrap_or(0.0);
            index += 1;
        }
        picks.push(index);
    }
    picks
}

/// `exp(l − max)` normalised to sum to one.
fn normalized_weights(log_weights: &[f64]) -> Vec<f64> {
    let max = log_weights
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let raw: Vec<f64> = log_weights.iter().map(|&l| (l - max).exp()).collect();
    let total: f64 = raw.iter().sum();
    raw.into_iter().map(|w| w / total).collect()
}

/// Minimum Bayes risk under token Hamming distance: the candidate with the
/// smallest weighted distance to the others, ties to the lowest index.
fn mbr_index(candidates: &[&[usize]], weights: &[f64]) -> usize {
    let mut best = 0usize;
    let mut best_risk = f64::INFINITY;
    for (index, a) in candidates.iter().enumerate() {
        let risk: f64 = candidates
            .iter()
            .zip(weights)
            .map(|(b, w)| w * a.iter().zip(b.iter()).filter(|(x, y)| x != y).count() as f64)
            .sum();
        if risk < best_risk {
            best = index;
            best_risk = risk;
        }
    }
    best
}

/// A calibration level, its coarse concept state, and an optional prompt.
pub type DraftCalibration<B> = (usize, Tensor<B, 3>, Option<Tensor<B, 2, Int>>);

/// Expected speculative acceptance of `knobs` on calibration items
/// `(level, ẑ, prompt)`: the mean over positions of
/// `Σ_c min(p(c), q(c))` at temperature 1, with `p` the target's and `q`
/// the knobs-adjusted draft's distributions. This is the exact
/// per-code acceptance probability of speculative sampling (no sampling
/// noise), for the draft [`apply_draft_knobs`] would propose with.
/// Knob shapes are validated against each item's level and codebook.
fn expected_acceptance<B: Backend>(
    target: &dyn LevelModel<B>,
    draft: &dyn LevelModel<B>,
    calibration: &[DraftCalibration<B>],
    knobs: &DraftKnobs,
) -> Result<f64> {
    ensure!(
        !calibration.is_empty(),
        "draft tuning needs at least one calibration item"
    );
    let sampler = CodeSampler::with_temperature(1.0);
    let mut p_dist = Vec::new();
    let mut q_dist = Vec::new();
    let (mut total, mut positions) = (0.0f64, 0usize);
    for (level, zhat, prompt) in calibration {
        let p_tensor = target
            .level_logits(*level, zhat.clone(), prompt.clone())
            .with_context(|| format!("draft tuning: target level {level}"))?;
        let dims = p_tensor.dims();
        let [rows, len, codebook] = dims;
        ensure!(
            rows >= 1 && len >= 1 && codebook >= 1,
            "draft tuning: target level {level} logits have shape {dims:?}"
        );
        knobs
            .validate(knobs.temperature.len(), codebook)
            .with_context(|| format!("draft_knobs against calibration level {level}"))?;
        let p_logits: Vec<f32> = p_tensor
            .into_data()
            .convert::<f32>()
            .iter::<f32>()
            .collect();
        let q_tensor = draft
            .level_logits(*level, zhat.clone(), prompt.clone())
            .with_context(|| format!("draft tuning: draft level {level}"))?;
        ensure!(
            q_tensor.dims() == dims,
            "draft tuning: draft level {level} logits have shape {:?}, target has {dims:?}",
            q_tensor.dims()
        );
        let q_raw: Vec<f32> = q_tensor
            .into_data()
            .convert::<f32>()
            .iter::<f32>()
            .collect();
        ensure!(
            p_logits.iter().all(|v| v.is_finite()) && q_raw.iter().all(|v| v.is_finite()),
            "draft tuning: level {level} logits hold a non-finite value"
        );
        let q_logits = apply_draft_knobs(&q_raw, Some(knobs), *level, codebook)?;
        for (pl, ql) in p_logits
            .chunks_exact(codebook)
            .zip(q_logits.chunks_exact(codebook))
        {
            sampler.distribution(pl, &mut p_dist);
            sampler.distribution(ql, &mut q_dist);
            total += p_dist
                .iter()
                .zip(&q_dist)
                .map(|(&p, &q)| p.min(q))
                .sum::<f64>();
            positions += 1;
        }
    }
    ensure!(
        positions >= 1,
        "draft tuning: calibration held no positions"
    );
    Ok(total / positions as f64)
}

/// SPSA hyper-parameters for [`spsa_tune_draft`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SpsaTuning {
    /// SPSA steps (two calibration evaluations each), at least 1.
    pub steps: usize,
    /// Seed of the Rademacher perturbation stream.
    pub seed: u64,
    /// Base step size `a₀` of the gain sequence `a_t = a₀/(1+t)^0.602`.
    pub step_size: f64,
    /// Base perturbation `c₀` of `c_t = c₀/(1+t)^0.101`, in parameter units
    /// (log-temperature and bias share it; both are O(1) quantities).
    pub perturbation: f64,
}

/// Tune [`DraftKnobs`] for measured acceptance, forward-only (as-10).
///
/// SPSA (Spall 1992) over the parameter vector
/// `φ = (log temperature_k, bias_kc)`: each step draws one Rademacher
/// perturbation `Δ`, evaluates the expected acceptance
/// (`expected_acceptance`) at `φ ± c_t·Δ`, estimates
/// `ĝ = (A(φ + c_tΔ) − A(φ − c_tΔ)) / (2c_t) · Δ`, and steps
/// `φ ← φ + a_t·ĝ` with the standard gain sequences
/// `a_t = a₀ / (1 + t)^0.602`, `c_t = c₀ / (1 + t)^0.101`.
/// Updates are projected: `log temperature` to `[−4, 4]` and bias to
/// `[−20, 20]`. The best knobs actually evaluated (the starting knobs
/// included) are returned, so tuning never worsens measured acceptance
/// on the calibration items. `calibration` items are
/// `(level, ẑ, prompt)` triples, one target and one draft forward pass
/// each per evaluation. Whatever the knobs, speculative verification
/// still emits target-distributed codes.
pub fn spsa_tune_draft<B: Backend>(
    target: &dyn LevelModel<B>,
    draft: &dyn LevelModel<B>,
    calibration: &[DraftCalibration<B>],
    knobs: DraftKnobs,
    tuning: SpsaTuning,
) -> Result<DraftKnobs> {
    let (steps, seed, step_size, perturbation) = (
        tuning.steps,
        tuning.seed,
        tuning.step_size,
        tuning.perturbation,
    );
    ensure!(
        steps >= 1,
        "spsa_tuning.steps must be at least 1, got {steps}"
    );
    ensure!(
        step_size.is_finite() && step_size > 0.0,
        "spsa_tuning.step_size must be finite and > 0, got {step_size}"
    );
    ensure!(
        perturbation.is_finite() && perturbation > 0.0,
        "spsa_tuning.perturbation must be finite and > 0, got {perturbation}"
    );
    let levels = knobs.temperature.len();
    ensure!(
        levels >= 1,
        "draft_knobs.temperature must hold one value per level, got 0"
    );
    let codebook = knobs.bias.first().map_or(0, Vec::len);
    ensure!(
        codebook >= 1,
        "draft_knobs.bias must hold one row per level with at least one code"
    );
    knobs.validate(levels, codebook)?;
    let baseline = expected_acceptance(target, draft, calibration, &knobs)?;
    let mut best = knobs.clone();
    let mut best_acceptance = baseline;

    let params_of = |k: &DraftKnobs| -> Result<Vec<f64>> {
        let mut params: Vec<f64> = k.temperature.iter().map(|&t| t.ln()).collect();
        for row in &k.bias {
            params.extend(row.iter().map(|&b| f64::from(b)));
        }
        Ok(params)
    };
    let knobs_of = |params: &[f64]| -> Result<DraftKnobs> {
        ensure!(
            params.len() == levels + levels * codebook,
            "spsa parameter vector holds {} values, expected {}",
            params.len(),
            levels + levels * codebook
        );
        let mut temperature = Vec::with_capacity(levels);
        for level in 0..levels {
            let log_t = params.get(level).copied().unwrap_or(0.0).clamp(-4.0, 4.0);
            temperature.push(log_t.exp());
        }
        let mut bias = Vec::with_capacity(levels);
        for level in 0..levels {
            let mut row = Vec::with_capacity(codebook);
            for code in 0..codebook {
                let index = levels + level * codebook + code;
                let value = params.get(index).copied().unwrap_or(0.0).clamp(-20.0, 20.0);
                row.push(value as f32);
            }
            bias.push(row);
        }
        Ok(DraftKnobs { temperature, bias })
    };

    let mut params = params_of(&knobs)?;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    for step in 0..steps {
        let t = step as f64;
        let a_t = step_size / (1.0 + t).powf(0.602);
        let c_t = perturbation / (1.0 + t).powf(0.101);
        let deltas: Vec<f64> = params
            .iter()
            .map(|_| if rng.random_bool(0.5) { 1.0 } else { -1.0 })
            .collect();
        let plus: Vec<f64> = params
            .iter()
            .zip(&deltas)
            .map(|(&p, &d)| p + c_t * d)
            .collect();
        let minus: Vec<f64> = params
            .iter()
            .zip(&deltas)
            .map(|(&p, &d)| p - c_t * d)
            .collect();
        let plus_knobs = knobs_of(&plus)?;
        let minus_knobs = knobs_of(&minus)?;
        let a_plus = expected_acceptance(target, draft, calibration, &plus_knobs)?;
        if a_plus > best_acceptance {
            best_acceptance = a_plus;
            best = plus_knobs.clone();
        }
        let a_minus = expected_acceptance(target, draft, calibration, &minus_knobs)?;
        if a_minus > best_acceptance {
            best_acceptance = a_minus;
            best = minus_knobs.clone();
        }
        let gradient_scale = (a_plus - a_minus) / (2.0 * c_t);
        ensure!(
            gradient_scale.is_finite(),
            "spsa step {step} produced a non-finite acceptance gradient"
        );
        params = params
            .iter()
            .zip(&deltas)
            .map(|(&p, &d)| {
                let next = p + a_t * gradient_scale * d;
                next.clamp(-20.0, 20.0)
            })
            .collect();
        // Re-project temperatures into log space bounds through knobs_of
        // for the next evaluation point.
        params = params_of(&knobs_of(&params)?)?;
    }
    let tuned = knobs_of(&params)?;
    let tuned_acceptance = expected_acceptance(target, draft, calibration, &tuned)?;
    if tuned_acceptance > best_acceptance {
        best = tuned;
    }
    best.validate(levels, codebook)?;
    Ok(best)
}

fn row_slice<T>(values: &[T], row: usize, len: usize) -> Result<&[T]> {
    values.get(row * len..(row + 1) * len).ok_or_else(|| {
        anyhow!(
            "row {row} of width {len} is outside a buffer of {} values",
            values.len()
        )
    })
}

/// One level's codes, the target's probability of each, and each row's
/// summed log-probability.
struct LevelDraw {
    codes: Vec<usize>,
    conf: Vec<f64>,
    logp: Vec<f64>,
}

impl LevelDraw {
    fn new(rows: usize, len: usize) -> Self {
        Self {
            codes: Vec::with_capacity(rows * len),
            conf: Vec::with_capacity(rows * len),
            logp: vec![0.0; rows],
        }
    }

    fn record(&mut self, row: usize, code: usize, log_p: f64) {
        self.codes.push(code);
        self.conf.push(log_p.exp());
        if let Some(total) = self.logp.get_mut(row) {
            *total += log_p;
        }
    }
}

/// Draw every code of a level from its `[rows, len, codebook]` logits.
fn sample_level(
    logits: &[f32],
    len: usize,
    codebook: usize,
    rows: usize,
    sampler: &CodeSampler,
    rng: &mut ChaCha8Rng,
) -> LevelDraw {
    let mut draw = LevelDraw::new(rows, len);
    let mut dist = Vec::with_capacity(codebook);
    for (index, position) in logits.chunks_exact(codebook).enumerate() {
        let code = if sampler.is_greedy() {
            argmax(position)
        } else {
            sampler.distribution(position, &mut dist);
            draw_index(&dist, rng.random::<f64>())
        };
        draw.record(index / len, code, log_prob(position, code));
    }
    draw
}

/// Draw a level left to right, moving `theta` of the probability mass to
/// the induction copy candidate of each position that has one (see
/// [`copy_candidate`]). Only called with `theta > 0`; `theta = 0` takes
/// [`sample_level`] exactly. Hits are added to `hits`. The recorded
/// confidence/log-probability is always the target's own `logits`
/// probability of the emitted code.
fn sample_level_with_copy(
    logits: &[f32],
    shape: (usize, usize, usize),
    sampler: &CodeSampler,
    rng: &mut ChaCha8Rng,
    copy: CopyBypass,
    hits: &mut usize,
) -> LevelDraw {
    let (len, codebook, rows) = shape;
    let CopyBypass { n, theta } = copy;
    let mut draw = LevelDraw::new(rows, len);
    let mut dist = Vec::with_capacity(codebook);
    for (index, position) in logits.chunks_exact(codebook).enumerate() {
        let row = index / len;
        sampler.distribution(position, &mut dist);
        let prefix: &[usize] = draw.codes.get(row * len..index).unwrap_or(&[]);
        let candidate = copy_candidate(prefix, n);
        let code = match candidate {
            Some(c) if c < codebook => {
                *hits += 1;
                for slot in dist.iter_mut() {
                    *slot *= 1.0 - theta;
                }
                if let Some(slot) = dist.get_mut(c) {
                    *slot += theta;
                }
                draw_index(&dist, rng.random::<f64>())
            }
            _ => {
                if sampler.is_greedy() {
                    argmax(position)
                } else {
                    draw_index(&dist, rng.random::<f64>())
                }
            }
        };
        draw.record(row, code, log_prob(position, code));
    }
    draw
}

/// Draft logits at `level` with [`DraftKnobs`] applied:
/// `logit / temperature_level + bias_level[code]` per position. No knobs,
/// or identity knobs at this level, return the logits unchanged — the
/// arithmetic is skipped rather than performed, so the identity path is
/// bit-identical to having no knobs at all.
fn apply_draft_knobs(
    logits: &[f32],
    knobs: Option<&DraftKnobs>,
    level: usize,
    codebook: usize,
) -> Result<Vec<f32>> {
    let Some(knobs) = knobs else {
        return Ok(logits.to_vec());
    };
    let temperature = knobs
        .temperature
        .get(level)
        .copied()
        .ok_or_else(|| anyhow!("draft_knobs.temperature has no level {level}"))?;
    let bias = knobs
        .bias
        .get(level)
        .ok_or_else(|| anyhow!("draft_knobs.bias has no level {level}"))?;
    ensure!(
        bias.len() == codebook,
        "draft_knobs.bias[{level}] must hold one value per code ({codebook}), got {}",
        bias.len()
    );
    if temperature == 1.0 && bias.iter().all(|&b| b == 0.0) {
        return Ok(logits.to_vec());
    }
    let mut out = Vec::with_capacity(logits.len());
    for position in logits.chunks_exact(codebook) {
        for (code, &logit) in position.iter().enumerate() {
            let b = bias
                .get(code)
                .copied()
                .ok_or_else(|| anyhow!("draft_knobs.bias[{level}] has no code {code}"))?;
            let value = f64::from(logit) / temperature + f64::from(b);
            let value = value as f32;
            ensure!(
                value.is_finite(),
                "draft_knobs at level {level} made a non-finite draft logit at code {code}"
            );
            out.push(value);
        }
    }
    ensure!(
        out.len() == logits.len(),
        "draft_knobs at level {level}: {} transformed logits for {} draft logits",
        out.len(),
        logits.len()
    );
    Ok(out)
}

/// The argmax tokens of a reconstruction and the least confident position.
#[derive(Clone)]
struct TokenView {
    tokens: Vec<usize>,
    /// The early-exit score: the least top probability over every position,
    /// or, when [`EarlyExit::temperature`] is set, the least
    /// temperature-scaled top probability.
    exit_confidence: f64,
}

/// Everything a decode reads but does not change.
struct Ctx<'r, B: Backend> {
    codec: &'r dyn ConceptCodec<B>,
    target: &'r dyn LevelModel<B>,
    device: &'r B::Device,
    config: &'r DecodeConfig,
    budget: &'r DecodeBudget,
    /// `[rows, P]`: each prompt row tiled once per particle.
    prompt: Option<Tensor<B, 2, Int>>,
    lengths: Vec<usize>,
    seq_len: usize,
    codebook: usize,
    vocab: usize,
    latent: usize,
    /// Prompts. Row `r` belongs to prompt `r % groups`, particle `r / groups`.
    groups: usize,
    particles: usize,
    rows: usize,
    tilt: f64,
}

impl<B: Backend> Ctx<'_, B> {
    fn len_of(&self, level: usize) -> Result<usize> {
        self.lengths.get(level).copied().ok_or_else(|| {
            anyhow!(
                "level {level} is outside a {}-level schedule",
                self.lengths.len()
            )
        })
    }

    fn reconstruct(&self, levels: &[&[usize]]) -> Result<Tensor<B, 3>> {
        let tensors = levels
            .iter()
            .zip(&self.lengths)
            .map(|(codes, &len)| {
                ensure!(
                    codes.len() == self.rows * len,
                    "a level of length {len} holds {} codes",
                    codes.len()
                );
                let ints = codes
                    .iter()
                    .map(|&c| {
                        i64::try_from(c).with_context(|| format!("code {c} does not fit an i64"))
                    })
                    .collect::<Result<Vec<i64>>>()?;
                Ok(Tensor::<B, 1, Int>::from_ints(ints.as_slice(), self.device)
                    .reshape([self.rows, len]))
            })
            .collect::<Result<Vec<_>>>()?;
        let zhat = self
            .codec
            .reconstruct(&tensors, self.rows)
            .with_context(|| format!("codec reconstruct from {} levels", levels.len()))?;
        let dims = zhat.dims();
        ensure!(
            dims == [self.rows, self.seq_len, self.latent],
            "codec reconstruct returned shape {dims:?}, expected [{}, {}, {}]",
            self.rows,
            self.seq_len,
            self.latent
        );
        Ok(zhat)
    }

    fn host_level(&self, logits: Tensor<B, 3>, level: usize, who: &str) -> Result<Vec<f32>> {
        let len = self.len_of(level)?;
        host_floats(
            logits,
            [self.rows, len, self.codebook],
            &format!("{who} logits for level {level}"),
        )
    }

    fn level_logits(
        &self,
        model: &dyn LevelModel<B>,
        level: usize,
        zhat: Tensor<B, 3>,
        who: &str,
    ) -> Result<Vec<f32>> {
        let logits = model
            .level_logits(level, zhat, self.prompt.clone())
            .with_context(|| format!("{who} level_logits for level {level}"))?;
        self.host_level(logits, level, who)
    }
}

fn host_floats<B: Backend>(
    tensor: Tensor<B, 3>,
    expect: [usize; 3],
    what: &str,
) -> Result<Vec<f32>> {
    let dims = tensor.dims();
    ensure!(
        dims == expect,
        "{what} has shape {dims:?}, expected {expect:?}"
    );
    let values: Vec<f32> = tensor.into_data().convert::<f32>().iter::<f32>().collect();
    if let Some(bad) = values.iter().position(|v| !v.is_finite()) {
        bail!(
            "{what} holds the non-finite value {} at flat index {bad}",
            values.get(bad).copied().unwrap_or(f32::NAN)
        );
    }
    Ok(values)
}

fn host_codes<B: Backend>(
    tensor: Tensor<B, 2, Int>,
    expect: [usize; 2],
    codebook: usize,
    what: &str,
) -> Result<Vec<usize>> {
    let dims = tensor.dims();
    ensure!(
        dims == expect,
        "{what} has shape {dims:?}, expected {expect:?}"
    );
    tensor
        .into_data()
        .convert::<i64>()
        .iter::<i64>()
        .map(|v| {
            usize::try_from(v)
                .ok()
                .filter(|&c| c < codebook)
                .ok_or_else(|| anyhow!("{what} holds code {v}, outside 0..{codebook}"))
        })
        .collect()
}

/// One decode in progress.
struct Run<'r, B: Backend> {
    ctx: Ctx<'r, B>,
    draft: Option<&'r dyn LevelModel<B>>,
    /// `codes[level]` is `[rows × ℓ_level]`, row-major.
    codes: Vec<Vec<usize>>,
    /// The target's probability of each code (1 for cached codes).
    conf: Vec<Vec<f64>>,
    /// `logp[level][row]`: the row's summed target log-probability.
    logp: Vec<Vec<f64>>,
    /// `energies[level][row]`: the row's probed mean attractor energy at
    /// that level (zeros on levels pushed while energy probing is off).
    energies: Vec<Vec<f32>>,
    /// Per-row sum of `energies` over the levels pushed so far.
    energy_sum: Vec<f64>,
    /// Per-row sum of `energies` since the row's last resample: the energy
    /// term of the effective log-weight, reset with the weight itself.
    energy_weight_sum: Vec<f64>,
    log_weight: Vec<f64>,
    /// Bumped on every change to the codes; keys the two caches below.
    version: u64,
    zhat: Option<(u64, Tensor<B, 3>)>,
    view: Option<(u64, TokenView)>,
    rng: Streams,
    report: DecodeReport,
}

impl<B: Backend> Run<'_, B> {
    fn levels_done(&self) -> usize {
        self.codes.len()
    }

    fn calls_left(&self) -> usize {
        self.ctx
            .budget
            .max_level_calls
            .saturating_sub(self.report.level_calls)
    }

    fn draft_calls_left(&self) -> usize {
        self.ctx
            .budget
            .max_draft_calls
            .saturating_sub(self.report.draft_calls)
    }

    fn probes_left(&self) -> usize {
        self.ctx
            .budget
            .max_probes
            .saturating_sub(self.report.probes)
    }

    fn view_is_fresh(&self) -> bool {
        matches!(&self.view, Some((v, _)) if *v == self.version)
    }

    /// `ẑ` from the first `levels` levels of the current codes.
    fn reconstruct_prefix(&mut self, levels: usize) -> Result<Tensor<B, 3>> {
        let full = levels == self.levels_done();
        if full {
            if let Some((v, zhat)) = &self.zhat {
                if *v == self.version {
                    return Ok(zhat.clone());
                }
            }
        }
        let refs: Vec<&[usize]> = self.codes.iter().take(levels).map(Vec::as_slice).collect();
        let zhat = self.ctx.reconstruct(&refs)?;
        self.report.reconstructs += 1;
        if full {
            self.zhat = Some((self.version, zhat.clone()));
        }
        Ok(zhat)
    }

    /// The argmax tokens of the current reconstruction; `probe` charges the
    /// decode to the probe budget (the caller has checked it is affordable).
    fn token_view(&mut self, probe: bool) -> Result<TokenView> {
        if let Some((v, view)) = &self.view {
            if *v == self.version {
                return Ok(view.clone());
            }
        }
        let zhat = self.reconstruct_prefix(self.levels_done())?;
        let logits = self
            .ctx
            .codec
            .decode_logits(zhat)
            .context("codec decode_logits")?;
        self.report.decodes += 1;
        if probe {
            self.report.probes += 1;
        }
        let vocab = self.ctx.vocab;
        let values = host_floats(
            logits,
            [self.ctx.rows, self.ctx.seq_len, vocab],
            "codec token logits",
        )?;
        let mut tokens = Vec::with_capacity(self.ctx.rows * self.ctx.seq_len);
        let mut min_top_probability = f64::INFINITY;
        for position in values.chunks_exact(vocab) {
            let best = argmax(position);
            tokens.push(best);
            min_top_probability = min_top_probability.min(log_prob(position, best).exp());
        }
        let temperature = self
            .ctx
            .config
            .early_exit
            .as_ref()
            .and_then(|exit| exit.temperature);
        let exit_confidence = match temperature {
            None => min_top_probability,
            Some(tau) => values
                .chunks_exact(vocab)
                .map(|position| tempered_top_probability(position, tau))
                .fold(f64::INFINITY, f64::min),
        };
        let view = TokenView {
            tokens,
            exit_confidence,
        };
        self.view = Some((self.version, view.clone()));
        Ok(view)
    }

    fn target_call(&mut self, level: usize, zhat: Tensor<B, 3>) -> Result<Vec<f32>> {
        ensure!(
            self.calls_left() >= 1,
            "no target call left for level {level} (budget.max_level_calls = {})",
            self.ctx.budget.max_level_calls
        );
        let logits = self
            .ctx
            .level_logits(self.ctx.target, level, zhat, "target")?;
        self.report.level_calls += 1;
        self.report.level_evaluations += 1;
        Ok(logits)
    }

    /// Whether either energy strategy is on, so this level must be probed.
    fn energy_enabled(&self) -> bool {
        self.ctx.config.energy_tilt.is_some() || self.ctx.config.energy_mbr.is_some()
    }

    /// Probe one level's per-row mean attractor energy from the target.
    /// One probe is counted in [`DecodeReport::energy_probes`]; a target
    /// that returns no energy (or a wrong-shaped or non-finite one) is an
    /// error naming the field that enabled probing. `field` is
    /// `"energy_tilt"` or `"energy_mbr"`.
    fn probe_energy(&mut self, level: usize, zhat: Tensor<B, 3>, field: &str) -> Result<Vec<f32>> {
        self.report.energy_probes += 1;
        let energies = self
            .ctx
            .target
            .level_attractor_energy(level, zhat, self.ctx.prompt.clone())
            .with_context(|| {
                format!("{field}: target level_attractor_energy for level {level}")
            })?
            .ok_or_else(|| {
                anyhow!(
                    "{field} is enabled but the target returned no level_attractor_energy for level {level}"
                )
            })?;
        ensure!(
            energies.len() == self.ctx.rows,
            "{field}: target returned {} energies for level {level}, one per row ({}) expected",
            energies.len(),
            self.ctx.rows
        );
        ensure!(
            energies.iter().all(|e| e.is_finite()),
            "{field}: target returned a non-finite energy for level {level}"
        );
        Ok(energies)
    }

    /// The field naming the enabled energy strategy, for probe errors.
    fn energy_field(&self) -> &'static str {
        if self.ctx.config.energy_tilt.is_some() {
            "energy_tilt"
        } else {
            "energy_mbr"
        }
    }

    /// The effective log-weight of a row: the likelihood tilt weight, plus
    /// `−β·E` when the energy tilt is on, where `E` is the energy probed
    /// since the row's last resample (both weights reset there). Probing
    /// off means the tilt term is absent and this is the stored weight
    /// exactly.
    fn effective_log_weight(&self, row: usize) -> f64 {
        let base = self.log_weight.get(row).copied().unwrap_or(0.0);
        match self.ctx.config.energy_tilt {
            Some(tilt) => {
                base - tilt.beta * self.energy_weight_sum.get(row).copied().unwrap_or(0.0)
            }
            None => base,
        }
    }

    fn push_level(&mut self, draw: LevelDraw, energy: Option<Vec<f32>>) -> Result<()> {
        let level = self.levels_done();
        let energies = match (self.energy_enabled(), energy) {
            (true, Some(probed)) => {
                ensure!(
                    probed.len() == self.ctx.rows,
                    "level {level}: {} probed energies for {} rows",
                    probed.len(),
                    self.ctx.rows
                );
                for ((sum, weighted), &e) in self
                    .energy_sum
                    .iter_mut()
                    .zip(self.energy_weight_sum.iter_mut())
                    .zip(&probed)
                {
                    *sum += f64::from(e);
                    *weighted += f64::from(e);
                }
                probed
            }
            (true, None) => {
                bail!(
                    "{} is enabled but level {level} was pushed without an energy probe",
                    self.energy_field()
                )
            }
            (false, Some(_)) => {
                bail!(
                    "level {level} carries a probed energy while energy_tilt and energy_mbr are both off"
                )
            }
            (false, None) => vec![0.0; self.ctx.rows],
        };
        let tilt = self.ctx.tilt;
        for (weight, lp) in self.log_weight.iter_mut().zip(&draw.logp) {
            *weight += tilt * lp;
        }
        self.codes.push(draw.codes);
        self.conf.push(draw.conf);
        self.logp.push(draw.logp);
        self.energies.push(energies);
        self.version += 1;
        Ok(())
    }

    /// Drafted levels per span from whichever draft strategy is on.
    fn draft_span(&self) -> Option<usize> {
        let config = self.ctx.config;
        let levels = self.ctx.lengths.len();
        let wanted = match (&config.speculation, &config.datastore) {
            (Some(spec), _) => Some(spec.draft_levels),
            (_, Some(use_)) => Some(use_.draft_levels),
            _ => None,
        };
        wanted.map(|draft_levels| {
            draft_levels
                .min(levels - self.levels_done())
                .min(self.draft_calls_left())
        })
    }

    fn decode_levels(&mut self) -> Result<()> {
        let config = self.ctx.config;
        let levels = self.ctx.lengths.len();
        while self.levels_done() < levels {
            if self.calls_left() == 0 {
                self.report.stopped_by_budget = true;
                break;
            }
            if config.jacobi.is_some() {
                self.jacobi_step()?;
            } else {
                let span = match (self.draft_span(), self.draft) {
                    (Some(m), Some(draft)) if m >= 1 => Some((draft, m)),
                    _ => None,
                };
                match span {
                    Some((draft, m)) => self.speculative_step(draft, m)?,
                    None => self.plain_step()?,
                }
            }
            if let Some(repair) = config.repair.as_ref() {
                self.repair_round(repair)?;
            }
            if self.levels_done() >= levels {
                break;
            }
            let exit = match config.early_exit.as_ref() {
                Some(exit) => self.try_early_exit(exit)?,
                None => false,
            };
            if exit {
                break;
            }
            if let Some(particles) = config.particles.as_ref() {
                self.maybe_resample(particles)?;
            }
        }
        Ok(())
    }

    /// One Jacobi step: refine guesses for every remaining level to the
    /// sequential greedy fixed point and commit them (see
    /// [`JacobiDecode`]). Each round is one batched target call; if the
    /// call budget runs out mid-iteration, exactly the levels the
    /// completed rounds have fixed (round `r` fixes the first `r`
    /// remaining levels) are committed and the decode reports
    /// `stopped_by_budget`.
    fn jacobi_step(&mut self) -> Result<()> {
        let start = self.levels_done();
        let total = self.ctx.lengths.len();
        let remaining: Vec<usize> = (start..total).collect();
        ensure!(
            !remaining.is_empty(),
            "jacobi: no remaining levels at level {start}"
        );
        let rows = self.ctx.rows;
        let codebook = self.ctx.codebook;
        let mut guesses: Vec<Vec<usize>> = remaining
            .iter()
            .map(|&level| Ok(vec![0usize; rows * self.ctx.len_of(level)?]))
            .collect::<Result<_>>()?;

        if let Some(draft) = self.draft {
            for (t, &level) in remaining.iter().enumerate() {
                if self.draft_calls_left() == 0 {
                    break;
                }
                let refs: Vec<&[usize]> = self
                    .codes
                    .iter()
                    .chain(guesses.iter().take(t))
                    .map(Vec::as_slice)
                    .collect();
                let zhat = self.ctx.reconstruct(&refs)?;
                self.report.reconstructs += 1;
                let q_raw = self
                    .ctx
                    .level_logits(draft, level, zhat, "jacobi seed draft")?;
                self.report.draft_calls += 1;
                if self.ctx.config.datastore.is_some() {
                    self.report.datastore_calls += 1;
                }
                let q = apply_draft_knobs(
                    &q_raw,
                    self.ctx.config.draft_knobs.as_ref(),
                    level,
                    codebook,
                )?;
                let len = self.ctx.len_of(level)?;
                let seeded: Vec<usize> = q.chunks_exact(codebook).map(argmax).collect();
                ensure!(
                    seeded.len() == rows * len,
                    "jacobi seed draft for level {level} gave {} codes, expected {}",
                    seeded.len(),
                    rows * len
                );
                if let Some(slot) = guesses.get_mut(t) {
                    *slot = seeded;
                }
            }
        }

        let max_iterations = remaining.len();
        let mut final_logits: Vec<Vec<f32>> = Vec::new();
        let mut completed = 0usize;
        let mut converged = false;
        while completed < max_iterations {
            if self.calls_left() == 0 {
                break;
            }
            let mut requests: Vec<(usize, Tensor<B, 3>)> = Vec::with_capacity(remaining.len());
            for (t, &level) in remaining.iter().enumerate() {
                let refs: Vec<&[usize]> = self
                    .codes
                    .iter()
                    .chain(guesses.iter().take(t))
                    .map(Vec::as_slice)
                    .collect();
                let zhat = self.ctx.reconstruct(&refs)?;
                self.report.reconstructs += 1;
                requests.push((level, zhat));
            }
            let outputs = self
                .ctx
                .target
                .levels_logits(requests, self.ctx.prompt.clone())
                .with_context(|| {
                    format!(
                        "jacobi target levels_logits for levels {start}..{total} (round {})",
                        completed + 1
                    )
                })?;
            self.report.level_calls += 1;
            self.report.batched_calls += 1;
            self.report.level_evaluations += remaining.len();
            self.report.jacobi_iterations += 1;
            ensure!(
                outputs.len() == remaining.len(),
                "jacobi target answered {} of {} level requests",
                outputs.len(),
                remaining.len()
            );
            let mut new_guesses: Vec<Vec<usize>> = Vec::with_capacity(remaining.len());
            let mut logits_all: Vec<Vec<f32>> = Vec::with_capacity(remaining.len());
            for (output, &level) in outputs.into_iter().zip(&remaining) {
                let p = self.ctx.host_level(output, level, "target")?;
                let len = self.ctx.len_of(level)?;
                let guess: Vec<usize> = p.chunks_exact(codebook).map(argmax).collect();
                ensure!(
                    guess.len() == rows * len,
                    "jacobi level {level} gave {} codes, expected {}",
                    guess.len(),
                    rows * len
                );
                new_guesses.push(guess);
                logits_all.push(p);
            }
            completed += 1;
            final_logits = logits_all;
            if new_guesses == guesses {
                converged = true;
                break;
            }
            guesses = new_guesses;
        }

        // Round `r` fixes the first `r` remaining levels, so after
        // `completed` rounds that many levels are exact (their guesses
        // and their final-round logits, which were conditioned on exact
        // coarser guesses). Convergence, or reaching the remaining-level
        // bound, fixes them all.
        let commit = if converged || completed == max_iterations {
            remaining.len()
        } else {
            completed
        };
        if commit == 0 {
            self.report.stopped_by_budget = true;
            return Ok(());
        }
        let greedy = CodeSampler::greedy();
        for t in 0..commit {
            let level = remaining
                .get(t)
                .copied()
                .ok_or_else(|| anyhow!("jacobi level slot {t} is missing"))?;
            let len = self.ctx.len_of(level)?;
            let logits = final_logits
                .get(t)
                .ok_or_else(|| anyhow!("jacobi round gave no logits for level {level}"))?;
            let draw = sample_level(logits, len, codebook, rows, &greedy, &mut self.rng.code);
            let energy = if self.energy_enabled() {
                let zhat = self.reconstruct_prefix(self.levels_done())?;
                let field = self.energy_field();
                Some(self.probe_energy(level, zhat, field)?)
            } else {
                None
            };
            self.push_level(draw, energy)?;
        }
        if commit < remaining.len() {
            self.report.stopped_by_budget = true;
        }
        Ok(())
    }

    /// Latent-particle logits for one plain level: tile `zhat` per
    /// preview (`repeat_dim` tiles, so preview `p` of row `r` is flat row
    /// `p·rows + r`), perturb each tile with seeded Gaussian noise, phone
    /// the target's preview, weight previews by the soft-mixture formula
    /// in [`LatentParticles`], resample one preview per row, and gather
    /// its logits. With one preview nothing is drawn for the pick.
    fn latent_logits(&mut self, level: usize, zhat: Tensor<B, 3>) -> Result<Vec<f32>> {
        let plan = self
            .ctx
            .config
            .latent_particles
            .ok_or_else(|| anyhow!("latent_logits called without latent_particles"))?;
        let len = self.ctx.len_of(level)?;
        let rows = self.ctx.rows;
        let previews = plan.previews;
        ensure!(
            self.calls_left() >= 1,
            "no target call left for level {level} (budget.max_level_calls = {})",
            self.ctx.budget.max_level_calls
        );
        let [_, seq_len, latent] = zhat.dims();
        let tiled_len = rows.checked_mul(previews).ok_or_else(|| {
            anyhow!("rows {rows} × latent_particles.previews {previews} overflows")
        })?;
        let tiled = if previews > 1 {
            zhat.clone().repeat_dim(0, previews)
        } else {
            zhat.clone()
        };
        let prompt = match &self.ctx.prompt {
            Some(p) if previews > 1 => Some(p.clone().repeat_dim(0, previews)),
            other => other.clone(),
        };
        let noise: Vec<f32> = (0..tiled_len * seq_len * latent)
            .map(|_| (standard_normal(&mut self.rng.latent) * plan.sigma) as f32)
            .collect();
        let perturb = Tensor::<B, 1>::from_floats(noise.as_slice(), self.ctx.device)
            .reshape([tiled_len, seq_len, latent]);
        let previewed = self
            .ctx
            .target
            .preview_level_logits(level, tiled, prompt, &perturb)
            .with_context(|| {
                format!("latent_particles: target preview_level_logits for level {level}")
            })?
            .ok_or_else(|| {
                anyhow!(
                    "latent_particles is enabled but the target returned no preview_level_logits for level {level}"
                )
            })?;
        self.report.level_calls += 1;
        self.report.level_evaluations += 1;
        self.report.latent_previews += tiled_len;
        let logits = host_floats(
            previewed,
            [tiled_len, len, self.ctx.codebook],
            &format!("latent preview logits for level {level}"),
        )?;

        // Soft-mixture weights: q_n(i,·) is preview n's softmax at row r,
        // position i; p̄(i,·) is the mean over previews. log w_n sums
        // log Σ_j q_n(i,j)·p̄(i,j) over positions.
        let codebook = self.ctx.codebook;
        let sampler1 = CodeSampler::with_temperature(1.0);
        let mut dist = Vec::with_capacity(codebook);
        let mut probs: Vec<f64> = Vec::with_capacity(logits.len());
        for position in logits.chunks_exact(codebook) {
            sampler1.distribution(position, &mut dist);
            probs.extend_from_slice(&dist);
        }
        let mut gathered = vec![0.0f32; rows * len * codebook];
        for row in 0..rows {
            let mut log_weights = vec![0.0f64; previews];
            if previews > 1 {
                for position in 0..len {
                    // p̄ over previews at this row/position.
                    let mut mean = vec![0.0f64; codebook];
                    for p in 0..previews {
                        let flat = (p * rows + row) * len + position;
                        let start = flat * codebook;
                        let slice = probs
                            .get(start..start + codebook)
                            .ok_or_else(|| anyhow!("preview probability row {flat} is missing"))?;
                        for (m, &v) in mean.iter_mut().zip(slice) {
                            *m += v / previews as f64;
                        }
                    }
                    for (p, slot) in log_weights.iter_mut().enumerate() {
                        let flat = (p * rows + row) * len + position;
                        let start = flat * codebook;
                        let slice = probs
                            .get(start..start + codebook)
                            .ok_or_else(|| anyhow!("preview probability row {flat} is missing"))?;
                        let dot: f64 = slice.iter().zip(&mean).map(|(&q, &m)| q * m).sum::<f64>();
                        *slot += dot.max(f64::MIN_POSITIVE).ln();
                    }
                }
            }
            let chosen = if previews == 1 {
                0usize
            } else {
                let weights = normalized_weights(&log_weights);
                draw_index(&weights, self.rng.latent.random::<f64>())
            };
            let from = chosen * rows + row;
            let from_start = from * len * codebook;
            let to_start = row * len * codebook;
            let source = logits
                .get(from_start..from_start + len * codebook)
                .ok_or_else(|| anyhow!("preview {chosen} of row {row} is missing"))?;
            let dest = gathered
                .get_mut(to_start..to_start + len * codebook)
                .ok_or_else(|| anyhow!("gathered logits for row {row} are missing"))?;
            dest.copy_from_slice(source);
        }
        Ok(gathered)
    }

    fn plain_step(&mut self) -> Result<()> {
        let level = self.levels_done();
        let len = self.ctx.len_of(level)?;
        let zhat = self.reconstruct_prefix(level)?;
        let logits = if self.ctx.config.latent_particles.is_some() {
            self.latent_logits(level, zhat.clone())?
        } else {
            self.target_call(level, zhat.clone())?
        };
        let energy = if self.energy_enabled() {
            let field = self.energy_field();
            Some(self.probe_energy(level, zhat, field)?)
        } else {
            None
        };
        let copy = self.ctx.config.copy_bypass;
        let draw = match copy {
            Some(copy) if copy.theta > 0.0 => sample_level_with_copy(
                &logits,
                (len, self.ctx.codebook, self.ctx.rows),
                &self.ctx.config.sampler,
                &mut self.rng.code,
                copy,
                &mut self.report.copy_hits,
            ),
            _ => sample_level(
                &logits,
                len,
                self.ctx.codebook,
                self.ctx.rows,
                &self.ctx.config.sampler,
                &mut self.rng.code,
            ),
        };
        self.push_level(draw, energy)
    }

    fn speculative_step(&mut self, draft: &dyn LevelModel<B>, m: usize) -> Result<()> {
        let start = self.levels_done();
        let sampler = self.ctx.config.sampler;
        let mut drafted: Vec<Vec<usize>> = Vec::with_capacity(m);
        let mut draft_logits: Vec<Vec<f32>> = Vec::with_capacity(m);
        let mut zhats: Vec<Tensor<B, 3>> = Vec::with_capacity(m);
        for j in 0..m {
            let level = start + j;
            let zhat = if j == 0 {
                self.reconstruct_prefix(start)?
            } else {
                let refs: Vec<&[usize]> = self
                    .codes
                    .iter()
                    .chain(drafted.iter())
                    .map(Vec::as_slice)
                    .collect();
                let zhat = self.ctx.reconstruct(&refs)?;
                self.report.reconstructs += 1;
                zhat
            };
            let q_raw = self.ctx.level_logits(draft, level, zhat.clone(), "draft")?;
            self.report.draft_calls += 1;
            if self.ctx.config.datastore.is_some() {
                self.report.datastore_calls += 1;
            }
            let q = apply_draft_knobs(
                &q_raw,
                self.ctx.config.draft_knobs.as_ref(),
                level,
                self.ctx.codebook,
            )?;
            let len = self.ctx.len_of(level)?;
            let codes = sample_level(
                &q,
                len,
                self.ctx.codebook,
                self.ctx.rows,
                &sampler,
                &mut self.rng.draft,
            )
            .codes;
            drafted.push(codes);
            draft_logits.push(q);
            zhats.push(zhat);
        }

        let proposed = drafted.len();
        let pairs = draft_logits.iter().zip(&drafted);
        if self.ctx.target.batches_levels() && proposed > 1 {
            let probe_zhats = zhats.clone();
            let requests: Vec<(usize, Tensor<B, 3>)> = zhats
                .into_iter()
                .enumerate()
                .map(|(j, zhat)| (start + j, zhat))
                .collect();
            let outputs = self
                .ctx
                .target
                .levels_logits(requests, self.ctx.prompt.clone())
                .with_context(|| {
                    format!(
                        "target levels_logits for levels {start}..{}",
                        start + proposed
                    )
                })?;
            self.report.level_calls += 1;
            self.report.batched_calls += 1;
            self.report.level_evaluations += proposed;
            ensure!(
                outputs.len() == proposed,
                "target levels_logits answered {} of {proposed} requests",
                outputs.len()
            );
            for (j, (output, (q, codes))) in outputs.into_iter().zip(pairs).enumerate() {
                let p = self.ctx.host_level(output, start + j, "target")?;
                let energy = if self.energy_enabled() {
                    let zhat = probe_zhats.get(j).cloned().ok_or_else(|| {
                        anyhow!("level {} has no conditioning to probe", start + j)
                    })?;
                    let field = self.energy_field();
                    Some(self.probe_energy(start + j, zhat, field)?)
                } else {
                    None
                };
                if self.accept_level(start + j, &p, q, codes, energy)? {
                    self.report.discarded_drafts += proposed - j - 1;
                    break;
                }
            }
        } else {
            for (j, (zhat, (q, codes))) in zhats.into_iter().zip(pairs).enumerate() {
                if self.calls_left() == 0 {
                    self.report.discarded_drafts += proposed - j;
                    break;
                }
                let energy = if self.energy_enabled() {
                    let field = self.energy_field();
                    Some(self.probe_energy(start + j, zhat.clone(), field)?)
                } else {
                    None
                };
                let p = self.target_call(start + j, zhat)?;
                if self.accept_level(start + j, &p, q, codes, energy)? {
                    self.report.discarded_drafts += proposed - j - 1;
                    break;
                }
            }
        }
        Ok(())
    }

    /// Verify one drafted level against the target's logits, push the
    /// accepted-or-resampled codes, and say whether any code was rejected.
    fn accept_level(
        &mut self,
        level: usize,
        p_logits: &[f32],
        q_logits: &[f32],
        drafted: &[usize],
        energy: Option<Vec<f32>>,
    ) -> Result<bool> {
        let len = self.ctx.len_of(level)?;
        let codebook = self.ctx.codebook;
        let sampler = self.ctx.config.sampler;
        ensure!(
            p_logits.len() == q_logits.len() && drafted.len() * codebook == p_logits.len(),
            "level {level}: {} target logits, {} draft logits and {} drafted codes do not line up",
            p_logits.len(),
            q_logits.len(),
            drafted.len()
        );
        let mut p = Vec::with_capacity(codebook);
        let mut q = Vec::with_capacity(codebook);
        let mut residual = Vec::with_capacity(codebook);
        let mut draw = LevelDraw::new(self.ctx.rows, len);
        let mut rejected = 0usize;
        for (index, ((pl, ql), &d)) in p_logits
            .chunks_exact(codebook)
            .zip(q_logits.chunks_exact(codebook))
            .zip(drafted)
            .enumerate()
        {
            sampler.distribution(pl, &mut p);
            sampler.distribution(ql, &mut q);
            let u = self.rng.accept.random::<f64>();
            let (code, accepted) =
                speculative_code(&p, &q, d, u, &mut self.rng.accept, &mut residual);
            if !accepted {
                rejected += 1;
            }
            draw.record(index / len, code, log_prob(pl, code));
        }
        self.report.accepted_draft_codes += drafted.len() - rejected;
        self.report.rejected_draft_codes += rejected;
        if rejected == 0 {
            self.report.accepted_drafts += 1;
        } else {
            self.report.rejected_drafts += 1;
        }
        self.push_level(draw, energy)?;
        Ok(rejected > 0)
    }

    fn try_early_exit(&mut self, exit: &EarlyExit) -> Result<bool> {
        let done = self.levels_done();
        if done < exit.min_levels || done >= self.ctx.lengths.len() {
            return Ok(false);
        }
        if !self.view_is_fresh() && self.probes_left() == 0 {
            return Ok(false);
        }
        let view = self.token_view(true)?;
        if view.exit_confidence >= exit.threshold {
            self.report.early_exit_level = Some(done);
            return Ok(true);
        }
        Ok(false)
    }

    fn repair_round(&mut self, repair: &Repair) -> Result<()> {
        let done = self.levels_done();
        let total_levels = self.ctx.lengths.len();
        if done < 2 || self.report.repairs >= self.ctx.budget.max_repairs {
            return Ok(());
        }
        let probes_needed = if self.view_is_fresh() { 1 } else { 2 };
        if self.probes_left() < probes_needed {
            return Ok(());
        }
        let (rows, codebook, seq_len) = (self.ctx.rows, self.ctx.codebook, self.ctx.seq_len);
        let view = self.token_view(true)?;
        let tokens = view
            .tokens
            .iter()
            .map(|&t| i64::try_from(t).with_context(|| format!("token {t} does not fit an i64")))
            .collect::<Result<Vec<i64>>>()?;
        let tokens = Tensor::<B, 1, Int>::from_ints(tokens.as_slice(), self.ctx.device)
            .reshape([rows, seq_len]);
        let encoded = self
            .ctx
            .codec
            .encode(tokens)
            .context("codec encode during a repair check")?;
        self.report.encodes += 1;
        self.report.probes += 1;
        self.report.repair_checks += 1;
        ensure!(
            encoded.codes.len() == total_levels,
            "codec encode returned {} levels, the schedule has {total_levels}",
            encoded.codes.len()
        );

        // The coarsest level (strictly coarser than the newest) with a flag.
        let guard = repair.confidence_guard;
        let mut found: Option<(usize, Vec<(usize, usize)>)> = None;
        for (level, reencoded) in encoded.codes.into_iter().enumerate().take(done - 1) {
            let len = self.ctx.len_of(level)?;
            let reencoded = host_codes(
                reencoded,
                [rows, len],
                codebook,
                &format!("re-encoded level {level}"),
            )?;
            let generated = self
                .codes
                .get(level)
                .ok_or_else(|| anyhow!("level {level} has no codes"))?;
            let conf = self
                .conf
                .get(level)
                .ok_or_else(|| anyhow!("level {level} has no confidences"))?;
            let flags: Vec<(usize, usize)> = generated
                .iter()
                .zip(&reencoded)
                .zip(conf)
                .enumerate()
                .filter(|(_, ((&g, &r), &c))| g != r && c < guard)
                .map(|(index, ((_, &r), _))| (index, r))
                .collect();
            if !flags.is_empty() {
                found = Some((level, flags));
                break;
            }
        }
        let Some((level, flags)) = found else {
            return Ok(());
        };

        // One call to re-read the level plus one per finer level, while still
        // paying for every remaining plain level.
        let cost = done - level;
        let reserve = total_levels - done;
        if self.calls_left() < cost + reserve {
            self.report.repairs_declined_for_budget += 1;
            return Ok(());
        }
        let zhat = self.reconstruct_prefix(level)?;
        let logits = self.target_call(level, zhat)?;
        self.report.repairs += 1;

        let len = self.ctx.len_of(level)?;
        let tilt = self.ctx.tilt;
        let mut changed = vec![false; rows];
        for (index, alternative) in flags {
            let position = row_slice(&logits, index, codebook)?;
            let lp_alt = log_prob(position, alternative);
            if lp_alt.exp() < repair.min_alternative_probability {
                continue;
            }
            let row = index / len;
            let codes = self
                .codes
                .get_mut(level)
                .ok_or_else(|| anyhow!("level {level} vanished"))?;
            let slot = codes
                .get_mut(index)
                .ok_or_else(|| anyhow!("position {index} outside level {level}"))?;
            let lp_old = log_prob(position, *slot);
            *slot = alternative;
            if let Some(c) = self.conf.get_mut(level).and_then(|c| c.get_mut(index)) {
                *c = lp_alt.exp();
            }
            if let Some(total) = self.logp.get_mut(level).and_then(|l| l.get_mut(row)) {
                *total += lp_alt - lp_old;
            }
            if let Some(weight) = self.log_weight.get_mut(row) {
                *weight += tilt * (lp_alt - lp_old);
            }
            if let Some(flag) = changed.get_mut(row) {
                *flag = true;
            }
            self.report.repaired_positions += 1;
        }
        if !changed.iter().any(|&c| c) {
            return Ok(());
        }
        self.version += 1;

        // Everything finer was conditioned on the old codes: redraw it for
        // the sequences that changed.
        let sampler = self.ctx.config.sampler;
        for finer in (level + 1)..done {
            let len = self.ctx.len_of(finer)?;
            let zhat = self.reconstruct_prefix(finer)?;
            let logits = self.target_call(finer, zhat)?;
            let draw = sample_level(&logits, len, codebook, rows, &sampler, &mut self.rng.repair);
            for (row, _) in changed.iter().enumerate().filter(|(_, &c)| c) {
                let range = row * len..(row + 1) * len;
                let new_codes = row_slice(&draw.codes, row, len)?;
                let new_conf = row_slice(&draw.conf, row, len)?;
                let new_logp = draw.logp.get(row).copied().unwrap_or(0.0);
                self.codes
                    .get_mut(finer)
                    .and_then(|c| c.get_mut(range.clone()))
                    .ok_or_else(|| anyhow!("row {row} outside level {finer}"))?
                    .copy_from_slice(new_codes);
                self.conf
                    .get_mut(finer)
                    .and_then(|c| c.get_mut(range))
                    .ok_or_else(|| anyhow!("row {row} outside level {finer}"))?
                    .copy_from_slice(new_conf);
                if let Some(total) = self.logp.get_mut(finer).and_then(|l| l.get_mut(row)) {
                    if let Some(weight) = self.log_weight.get_mut(row) {
                        *weight += tilt * (new_logp - *total);
                    }
                    *total = new_logp;
                }
            }
            if self.energy_enabled() {
                // The regenerated level was conditioned on the repaired
                // codes, so its probed energy changed with them.
                let zhat = self.reconstruct_prefix(finer)?;
                let field = self.energy_field();
                let probed = self.probe_energy(finer, zhat, field)?;
                for (row, _) in changed.iter().enumerate().filter(|(_, &c)| c) {
                    let new_energy = probed
                        .get(row)
                        .copied()
                        .ok_or_else(|| anyhow!("probed energy for row {row} is missing"))?;
                    let old = self
                        .energies
                        .get_mut(finer)
                        .and_then(|level_energies| level_energies.get_mut(row))
                        .ok_or_else(|| {
                            anyhow!("level {finer} has no stored energy for row {row}")
                        })?;
                    let delta = f64::from(new_energy) - f64::from(*old);
                    *old = new_energy;
                    if let Some(sum) = self.energy_sum.get_mut(row) {
                        *sum += delta;
                    }
                    if let Some(sum) = self.energy_weight_sum.get_mut(row) {
                        *sum += delta;
                    }
                }
            }
            self.report.regenerated_levels += 1;
            self.version += 1;
        }
        Ok(())
    }

    fn maybe_resample(&mut self, plan: &Particles) -> Result<()> {
        let (groups, n, rows) = (self.ctx.groups, self.ctx.particles, self.ctx.rows);
        if n <= 1 {
            return Ok(());
        }
        let mut source: Vec<usize> = (0..rows).collect();
        let mut any = false;
        let mut resampled_groups: Vec<usize> = Vec::new();
        for group in 0..groups {
            let members: Vec<usize> = (0..n).map(|p| p * groups + group).collect();
            let log_weights: Vec<f64> = members
                .iter()
                .map(|&r| self.effective_log_weight(r))
                .collect();
            let weights = normalized_weights(&log_weights);
            let ess = 1.0 / weights.iter().map(|w| w * w).sum::<f64>();
            if ess < plan.ess_threshold * n as f64 {
                let picks = systematic_resample(&weights, self.rng.resample.random::<f64>());
                for (&slot, &pick) in members.iter().zip(&picks) {
                    let from = members
                        .get(pick)
                        .copied()
                        .ok_or_else(|| anyhow!("resampled particle {pick} of {n}"))?;
                    if let Some(s) = source.get_mut(slot) {
                        *s = from;
                    }
                }
                for &r in &members {
                    if let Some(w) = self.log_weight.get_mut(r) {
                        *w = 0.0;
                    }
                }
                self.report.resamples += 1;
                any = true;
                resampled_groups.push(group);
            }
        }
        if !any {
            return Ok(());
        }
        for (level, (codes, conf)) in self.codes.iter_mut().zip(self.conf.iter_mut()).enumerate() {
            let len = self.ctx.lengths.get(level).copied().unwrap_or(0);
            let mut new_codes = Vec::with_capacity(codes.len());
            let mut new_conf = Vec::with_capacity(conf.len());
            for &from in &source {
                new_codes.extend_from_slice(row_slice(codes.as_slice(), from, len)?);
                new_conf.extend_from_slice(row_slice(conf.as_slice(), from, len)?);
            }
            *codes = new_codes;
            *conf = new_conf;
        }
        for logp in &mut self.logp {
            let permuted = source
                .iter()
                .map(|&from| logp.get(from).copied().unwrap_or(0.0))
                .collect();
            *logp = permuted;
        }
        for level_energies in &mut self.energies {
            let permuted = source
                .iter()
                .map(|&from| level_energies.get(from).copied().unwrap_or(0.0))
                .collect();
            *level_energies = permuted;
        }
        for sums in [&mut self.energy_sum, &mut self.energy_weight_sum] {
            let permuted = source
                .iter()
                .map(|&from| sums.get(from).copied().unwrap_or(0.0))
                .collect::<Vec<f64>>();
            *sums = permuted;
        }
        // Resampled groups restart their weight accumulators (the
        // likelihood weight was reset above); the total energy sum is
        // kept, for the energy-MBR final pick.
        for &group in &resampled_groups {
            for p in 0..n {
                let r = p * groups + group;
                if let Some(w) = self.energy_weight_sum.get_mut(r) {
                    *w = 0.0;
                }
            }
        }
        self.version += 1;
        Ok(())
    }

    fn consult_cache(
        &mut self,
        store: &mut OutlineCache,
        plan: &OutlineCacheUse,
        keys: &[OutlineKey],
    ) -> Result<()> {
        if self.rng.cache.random::<f64>() < plan.bypass_probability {
            self.report.cache_bypassed = true;
            self.report.cache_misses += keys.len();
            return Ok(());
        }
        let outlines: Vec<Option<Vec<Vec<usize>>>> =
            keys.iter().map(|key| store.get(key)).collect();
        let hits = outlines.iter().filter(|o| o.is_some()).count();
        self.report.cache_hits += hits;
        self.report.cache_misses += keys.len() - hits;
        if hits < keys.len() {
            return Ok(());
        }
        let outlines: Vec<Vec<Vec<usize>>> = outlines.into_iter().flatten().collect();
        for level in 0..plan.levels {
            let len = self.ctx.len_of(level)?;
            let mut draw = LevelDraw::new(self.ctx.rows, len);
            for row in 0..self.ctx.rows {
                let group = row % self.ctx.groups;
                let codes = outlines
                    .get(group)
                    .and_then(|outline| outline.get(level))
                    .filter(|codes| codes.len() == len)
                    .ok_or_else(|| {
                        anyhow!(
                            "cached outline of prompt {group} has no level {level} of length {len}"
                        )
                    })?;
                for &code in codes {
                    ensure!(
                        code < self.ctx.codebook,
                        "cached code {code} is outside 0..{}",
                        self.ctx.codebook
                    );
                    // Cached codes are trusted: log-probability 0, confidence 1.
                    draw.record(row, code, 0.0);
                }
            }
            let energy = if self.energy_enabled() {
                let level = self.levels_done();
                let zhat = self.reconstruct_prefix(level)?;
                let field = self.energy_field();
                Some(self.probe_energy(level, zhat, field)?)
            } else {
                None
            };
            self.push_level(draw, energy)?;
        }
        self.report.cached_levels = plan.levels;
        Ok(())
    }

    fn finish(mut self) -> Result<DecodeOutput> {
        let used = self.levels_done();
        ensure!(
            used >= 1,
            "no level was decoded: budget.max_level_calls = {} allowed no target call and nothing was cached",
            self.ctx.budget.max_level_calls
        );
        let view = self.token_view(false)?;
        let (groups, n, seq_len) = (self.ctx.groups, self.ctx.particles, self.ctx.seq_len);
        let mut tokens = Vec::with_capacity(groups);
        let mut picks = Vec::with_capacity(groups);
        for group in 0..groups {
            let members: Vec<usize> = (0..n).map(|p| p * groups + group).collect();
            let log_weights: Vec<f64> = members
                .iter()
                .map(|&r| self.effective_log_weight(r))
                .collect();
            let weights = normalized_weights(&log_weights);
            let candidates = members
                .iter()
                .map(|&r| row_slice(&view.tokens, r, seq_len))
                .collect::<Result<Vec<&[usize]>>>()?;
            let best = match self.ctx.config.energy_mbr {
                // Energy MBR (idea 25): minimise E_total + λ · mean token
                // Hamming distance to the group's candidates. A missing
                // total is 0 only when probing was off, which this branch
                // (probing on) cannot reach without a push having probed.
                Some(lambda) => {
                    let mut best = 0usize;
                    let mut best_score = f64::INFINITY;
                    for (index, &row) in members.iter().enumerate() {
                        let energy = self.energy_sum.get(row).copied().ok_or_else(|| {
                            anyhow!("energy_mbr: row {row} has no accumulated energy")
                        })?;
                        let candidate = candidates
                            .get(index)
                            .ok_or_else(|| anyhow!("energy_mbr: candidate {index} is missing"))?;
                        let mean_hamming = if candidates.is_empty() {
                            0.0
                        } else {
                            candidates
                                .iter()
                                .map(|other| {
                                    candidate
                                        .iter()
                                        .zip(other.iter())
                                        .filter(|(a, b)| a != b)
                                        .count() as f64
                                })
                                .sum::<f64>()
                                / candidates.len() as f64
                        };
                        let score = energy + lambda * mean_hamming;
                        if score < best_score {
                            best = index;
                            best_score = score;
                        }
                    }
                    best
                }
                None => mbr_index(&candidates, &weights),
            };
            let row = members
                .get(best)
                .copied()
                .ok_or_else(|| anyhow!("MBR picked particle {best} of {n}"))?;
            tokens.push(row_slice(&view.tokens, row, seq_len)?.to_vec());
            picks.push(row);
        }
        let codes = self
            .codes
            .iter()
            .zip(&self.ctx.lengths)
            .map(|(level, &len)| {
                picks
                    .iter()
                    .map(|&row| row_slice(level, row, len).map(<[usize]>::to_vec))
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        self.report.levels_used = used;
        self.report.tokens = groups * seq_len;
        Ok(DecodeOutput {
            tokens,
            codes,
            report: self.report,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::doubles::{CountingCodec, CountingModel, ToyCodec, ToyModel};
    use super::*;
    use burn_ndarray::NdArray;

    type B = NdArray<f32>;

    fn setup(seed: u64) -> anyhow::Result<(ToyCodec<B>, ToyModel<B>)> {
        let device = Default::default();
        let codec = ToyCodec::<B>::new(vec![1, 2, 4, 8], 6, 4, 5, 3.0, seed, &device)?;
        let model = ToyModel::<B>::random(vec![1, 2, 4, 8], 6, 4, 1.0, seed + 100, &device)?;
        Ok((codec, model))
    }

    fn sampling(seed: u64) -> DecodeConfig {
        DecodeConfig {
            sampler: CodeSampler::with_temperature(1.0),
            seed,
            ..DecodeConfig::default()
        }
    }

    #[test]
    fn test_sampler_greedy_is_one_hot_and_top_k_restricts_support() {
        let logits = [0.5f32, 2.0, 2.0, -1.0];
        let mut out = Vec::new();
        CodeSampler::greedy().distribution(&logits, &mut out);
        assert_eq!(out, vec![0.0, 1.0, 0.0, 0.0], "ties go to the lowest index");
        let sampler = CodeSampler {
            temperature: 1.0,
            top_k: Some(2),
        };
        sampler.distribution(&logits, &mut out);
        assert_eq!(out[0], 0.0);
        assert_eq!(out[3], 0.0);
        assert!((out[1] - 0.5).abs() < 1e-12 && (out[2] - 0.5).abs() < 1e-12);
        CodeSampler::with_temperature(2.0).distribution(&logits, &mut out);
        assert!((out.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(CodeSampler {
            temperature: -1.0,
            top_k: None
        }
        .validate()
        .is_err());
        assert!(CodeSampler {
            temperature: 1.0,
            top_k: Some(0)
        }
        .validate()
        .is_err());
    }

    #[test]
    fn test_systematic_resampling_and_mbr() {
        let picks = systematic_resample(&[0.0, 1.0, 0.0], 0.3);
        assert_eq!(picks, vec![1, 1, 1]);
        // Points (u + s)/3 against cumulative weights 0.5, 0.75, 1: the
        // pick is the first index whose cumulative weight exceeds the point.
        assert_eq!(systematic_resample(&[0.5, 0.25, 0.25], 0.2), vec![0, 0, 1]);
        assert_eq!(systematic_resample(&[0.5, 0.25, 0.25], 0.5), vec![0, 1, 2]);
        // Every index is picked floor(n·w) or ceil(n·w) times, for any u.
        let weights = [0.1, 0.45, 0.2, 0.25];
        for step in 0..20 {
            let picks = systematic_resample(&weights, f64::from(step) / 20.0);
            for (index, w) in weights.iter().enumerate() {
                let count = picks.iter().filter(|&&p| p == index).count() as f64;
                let expected = w * weights.len() as f64;
                assert!(
                    count >= expected.floor() - 1e-9 && count <= expected.ceil() + 1e-9,
                    "{picks:?}"
                );
            }
        }
        let a = [1usize, 2, 3];
        let b = [1usize, 2, 4];
        let c = [9usize, 9, 9];
        let candidates: Vec<&[usize]> = vec![&c, &a, &b];
        // `a` and `b` are close, `c` is far: the medoid is the first of a/b.
        assert_eq!(mbr_index(&candidates, &[1.0 / 3.0; 3]), 1);
    }

    #[test]
    fn test_config_validation_names_the_field() -> anyhow::Result<()> {
        let bad = DecodeConfig {
            early_exit: Some(EarlyExit {
                threshold: 0.5,
                min_levels: 0,
                temperature: None,
            }),
            ..DecodeConfig::default()
        };
        let err = bad
            .validate(4)
            .err()
            .context("expected the operation to fail")?
            .to_string();
        assert!(err.contains("early_exit.min_levels"), "{err}");
        let bad = DecodeConfig {
            speculation: Some(Speculation { draft_levels: 0 }),
            ..DecodeConfig::default()
        };
        assert!(bad
            .validate(4)
            .err()
            .context("expected the operation to fail")?
            .to_string()
            .contains("speculation.draft_levels"));
        let bad = DecodeConfig {
            particles: Some(Particles {
                count: 2,
                tilt: f64::NAN,
                ess_threshold: 0.5,
            }),
            ..DecodeConfig::default()
        };
        assert!(bad
            .validate(4)
            .err()
            .context("expected the operation to fail")?
            .to_string()
            .contains("particles.tilt"));
        // Speculation without a draft, cache without a store.
        let (codec, model) = setup(1)?;
        let device = Default::default();
        let decoder = Decoder::new(&codec, &model, &device);
        let spec = DecodeConfig {
            speculation: Some(Speculation { draft_levels: 2 }),
            ..DecodeConfig::default()
        };
        let err = decoder
            .decode(None, 1, &spec, &DecodeBudget::unlimited(), None)
            .err()
            .context("expected the operation to fail")?
            .to_string();
        assert!(err.contains("draft"), "{err}");
        let cached = DecodeConfig {
            outline_cache: Some(OutlineCacheUse {
                levels: 2,
                bypass_probability: 0.0,
                model_id: "m".into(),
            }),
            ..DecodeConfig::default()
        };
        assert!(decoder
            .decode(None, 1, &cached, &DecodeBudget::unlimited(), None)
            .is_err());
        Ok(())
    }

    #[test]
    fn test_plain_decode_makes_k_calls_and_emits_codec_argmax() -> anyhow::Result<()> {
        let (codec, model) = setup(2)?;
        let device = Default::default();
        let out = Decoder::new(&codec, &model, &device).decode(
            None,
            2,
            &DecodeConfig::default(),
            &DecodeBudget::unlimited(),
            None,
        )?;
        assert_eq!(out.report.level_calls, 4);
        assert_eq!(out.report.levels_used, 4);
        assert_eq!(out.report.decodes, 1);
        assert_eq!(out.tokens.len(), 2);
        assert_eq!(out.codes.len(), 4);
        // The tokens are the codec's argmax on the emitted codes.
        let zhat = codec.reconstruct(&out.code_tensors::<B>(&device)?, 2)?;
        let logits = codec.decode_logits(zhat)?.argmax(2).reshape([2, 8]);
        assert_eq!(
            logits.into_data(),
            out.token_tensor::<B>(&device)?.into_data()
        );
        Ok(())
    }

    #[test]
    fn test_budget_truncation_emits_a_partial_reconstruction() -> anyhow::Result<()> {
        let (codec, model) = setup(3)?;
        let device = Default::default();
        let decoder = Decoder::new(&codec, &model, &device);
        let budget = DecodeBudget {
            max_level_calls: 2,
            ..DecodeBudget::unlimited()
        };
        let out = decoder.decode(None, 1, &DecodeConfig::default(), &budget, None)?;
        assert!(out.report.stopped_by_budget);
        assert_eq!(out.report.levels_used, 2);
        let none = DecodeBudget {
            max_level_calls: 0,
            ..DecodeBudget::unlimited()
        };
        let err = decoder
            .decode(None, 1, &DecodeConfig::default(), &none, None)
            .err()
            .context("expected the operation to fail")?
            .to_string();
        assert!(err.contains("max_level_calls"), "{err}");
        Ok(())
    }

    #[test]
    fn test_batched_speculation_with_an_exact_draft_saves_calls() -> anyhow::Result<()> {
        let (codec, model) = setup(4)?;
        let model = model.batching(true);
        let device = Default::default();
        let config = DecodeConfig {
            speculation: Some(Speculation { draft_levels: 4 }),
            ..sampling(9)
        };
        let out = Decoder::new(&codec, &model, &device)
            .with_draft(&model)
            .decode(None, 2, &config, &DecodeBudget::unlimited(), None)?;
        assert_eq!(out.report.level_calls, 1, "{:?}", out.report);
        assert_eq!(out.report.level_evaluations, 4);
        assert_eq!(out.report.accepted_drafts, 4);
        assert_eq!(out.report.draft_calls, 4);
        Ok(())
    }

    #[test]
    fn test_early_exit_emits_the_codec_argmax_of_the_partial_reconstruction() -> anyhow::Result<()>
    {
        let (codec, model) = setup(5)?;
        let device = Default::default();
        let config = DecodeConfig {
            early_exit: Some(EarlyExit {
                threshold: 0.0,
                min_levels: 2,
                temperature: None,
            }),
            ..sampling(3)
        };
        let out = Decoder::new(&codec, &model, &device).decode(
            None,
            1,
            &config,
            &DecodeBudget::unlimited(),
            None,
        )?;
        assert_eq!(out.report.early_exit_level, Some(2));
        assert_eq!(out.report.levels_used, 2);
        assert_eq!(
            out.report.decodes, 1,
            "the probe's decode is reused for the output"
        );
        let zhat = codec.reconstruct(&out.code_tensors::<B>(&device)?, 1)?;
        let tokens = codec.decode_logits(zhat)?.argmax(2).reshape([1, 8]);
        assert_eq!(
            tokens.into_data(),
            out.token_tensor::<B>(&device)?.into_data()
        );
        Ok(())
    }

    #[test]
    fn test_outline_cache_hits_skip_calls_and_never_cross_model_ids() -> anyhow::Result<()> {
        let (codec, model) = setup(6)?;
        let device = Default::default();
        let counting = CountingModel::new(&model);
        let decoder = Decoder::new(&codec, &counting, &device);
        let prompt = || {
            Tensor::<B, 1, Int>::from_ints([3i64, 1, 4, 1, 5, 9].as_slice(), &device)
                .reshape([2, 3])
        };
        let mut cache = OutlineCache::new(4)?;
        let config = |id: &str, bypass: f64| DecodeConfig {
            outline_cache: Some(OutlineCacheUse {
                levels: 2,
                bypass_probability: bypass,
                model_id: id.into(),
            }),
            ..sampling(11)
        };
        let budget = DecodeBudget::unlimited();
        let first = decoder.decode(
            Some(prompt()),
            2,
            &config("a", 0.0),
            &budget,
            Some(&mut cache),
        )?;
        assert_eq!(first.report.cache_misses, 2);
        assert_eq!(first.report.level_calls, 4);
        assert_eq!(cache.len(), 2);
        let second = decoder.decode(
            Some(prompt()),
            2,
            &config("a", 0.0),
            &budget,
            Some(&mut cache),
        )?;
        assert_eq!(second.report.cache_hits, 2);
        assert_eq!(second.report.cached_levels, 2);
        assert_eq!(second.report.level_calls, 2);
        assert_eq!(&second.codes[..2], &first.codes[..2]);
        // A different model id never sees model a's outlines.
        let other = decoder.decode(
            Some(prompt()),
            2,
            &config("b", 0.0),
            &budget,
            Some(&mut cache),
        )?;
        assert_eq!(other.report.cache_hits, 0);
        assert_eq!(other.report.level_calls, 4);
        // Bypass forces fresh generation.
        let flood = decoder.decode(
            Some(prompt()),
            2,
            &config("a", 1.0),
            &budget,
            Some(&mut cache),
        )?;
        assert!(flood.report.cache_bypassed);
        assert_eq!(flood.report.level_calls, 4);
        assert_eq!(counting.passes(), 4 + 2 + 4 + 4);
        Ok(())
    }

    #[test]
    fn test_outline_cache_evicts_the_least_recently_used() -> anyhow::Result<()> {
        let key = |p: i64| OutlineKey {
            model_id: "m".into(),
            prompt: vec![p],
            lengths: vec![1],
            codebook: 2,
            levels: 1,
        };
        let mut cache = OutlineCache::new(2)?;
        cache.put(key(1), vec![vec![0]]);
        cache.put(key(2), vec![vec![1]]);
        assert!(cache.get(&key(1)).is_some());
        cache.put(key(3), vec![vec![1]]);
        assert!(cache.get(&key(2)).is_none(), "2 was least recently used");
        assert!(cache.get(&key(1)).is_some() && cache.get(&key(3)).is_some());
        assert!(OutlineCache::new(0).is_err());
        Ok(())
    }

    #[test]
    fn test_counting_codec_sees_what_the_report_says() -> anyhow::Result<()> {
        let (codec, model) = setup(7)?;
        let device = Default::default();
        let counted = CountingCodec::new(&codec);
        let config = DecodeConfig {
            repair: Some(Repair {
                confidence_guard: 2.0,
                min_alternative_probability: 0.0,
            }),
            early_exit: Some(EarlyExit {
                threshold: 2.0,
                min_levels: 1,
                temperature: None,
            }),
            ..sampling(5)
        };
        let out = Decoder::new(&counted, &model, &device).decode(
            None,
            2,
            &config,
            &DecodeBudget::unlimited(),
            None,
        )?;
        assert_eq!(
            counted.counts(),
            (
                out.report.reconstructs,
                out.report.decodes,
                out.report.encodes
            )
        );
        assert!(out.report.repair_checks > 0);
        Ok(())
    }

    #[test]
    fn test_real_tokenizer_and_generator_decode_through_the_strategies() -> anyhow::Result<()> {
        // The untrained NCM tokenizer and generator (random weights), bound
        // as `ConceptCodec` and `LevelModel`: the strategies' identities hold
        // on the real implementations, not just on the doubles. Nothing here
        // says anything about quality — the models are untrained.
        use crate::ncm::generator::{CodecShape, ConceptFieldLm, NcmGenerator, NcmGeneratorConfig};
        use crate::ncm::tokenizer::{NcmTokenizer, NcmTokenizerConfig};
        use crate::ncm::LevelSchedule;

        let device = Default::default();
        let tokenizer_config = NcmTokenizerConfig {
            latent_dim: 8,
            codebook_size: 16,
            schedule: LevelSchedule::new(vec![1, 2, 4, 8])?,
            heads: 2,
            ..NcmTokenizerConfig::tiny()?
        };
        let tokenizer = NcmTokenizer::<B>::new(&tokenizer_config, &device)?;
        let generator_config = NcmGeneratorConfig {
            blocks: 1,
            hidden: 8,
            heads: 2,
            mlp_ratio: 2,
            prompt_len: 4,
            thinking_steps: 2,
            ..NcmGeneratorConfig::tiny()
        };
        let shape = CodecShape::of(&tokenizer)?;
        let target_model = NcmGenerator::<B>::new(&generator_config, &shape, &device)?;
        let draft_model = NcmGenerator::<B>::new(&generator_config, &shape, &device)?;
        let target = ConceptFieldLm::new(&target_model, &tokenizer, generator_config.relax())?;
        let draft = ConceptFieldLm::new(&draft_model, &tokenizer, generator_config.relax())?;
        let prompt = || {
            Tensor::<B, 1, Int>::from_ints(
                [72i64, 101, 108, 112, 111, 33, 10, 65].as_slice(),
                &device,
            )
            .reshape([2, 4])
        };
        let unlimited = DecodeBudget::unlimited();

        // Plain greedy: K calls, counted independently.
        let counted = CountingModel::new(&target);
        let plain = Decoder::new(&tokenizer, &counted, &device).decode(
            Some(prompt()),
            2,
            &DecodeConfig::default(),
            &unlimited,
            None,
        )?;
        assert_eq!(plain.report.level_calls, 4);
        assert_eq!(counted.passes(), 4);
        assert_eq!(plain.tokens.len(), 2);
        assert!(plain.tokens.iter().all(|row| row.len() == 8));

        // Greedy speculation with an independent draft is plain greedy.
        let spec = DecodeConfig {
            speculation: Some(Speculation { draft_levels: 2 }),
            ..DecodeConfig::default()
        };
        let speculated = Decoder::new(&tokenizer, &target, &device)
            .with_draft(&draft)
            .decode(Some(prompt()), 2, &spec, &unlimited, None)?;
        assert_eq!(speculated.codes, plain.codes);
        assert_eq!(speculated.tokens, plain.tokens);
        // The generator does not batch levels, so speculation saved no calls.
        assert!(
            speculated.report.level_calls >= 4,
            "{:?}",
            speculated.report
        );

        // Early exit that cannot fire, and a guard-0 repair, are plain.
        let inert = DecodeConfig {
            early_exit: Some(EarlyExit {
                threshold: 1.5,
                min_levels: 1,
                temperature: None,
            }),
            repair: Some(Repair {
                confidence_guard: 0.0,
                min_alternative_probability: 0.0,
            }),
            ..DecodeConfig::default()
        };
        let out = Decoder::new(&tokenizer, &target, &device).decode(
            Some(prompt()),
            2,
            &inert,
            &unlimited,
            None,
        )?;
        assert_eq!(out.codes, plain.codes);
        assert_eq!(out.tokens, plain.tokens);
        assert!(out.report.repair_checks > 0 && out.report.probes > 0);

        // Everything at once under a tight budget stays within it.
        let everything = DecodeConfig {
            sampler: CodeSampler {
                temperature: 1.0,
                top_k: Some(4),
            },
            seed: 3,
            early_exit: Some(EarlyExit {
                threshold: 0.9,
                min_levels: 2,
                temperature: None,
            }),
            speculation: Some(Speculation { draft_levels: 2 }),
            repair: Some(Repair {
                confidence_guard: 1.5,
                min_alternative_probability: 0.0,
            }),
            particles: Some(Particles {
                count: 3,
                tilt: 0.5,
                ess_threshold: 0.8,
            }),
            outline_cache: Some(OutlineCacheUse {
                levels: 1,
                bypass_probability: 0.0,
                model_id: "untrained".into(),
            }),
            copy_bypass: None,
            energy_tilt: None,
            energy_mbr: None,
            latent_particles: None,
            jacobi: None,
            datastore: None,
            draft_knobs: None,
        };
        let budget = DecodeBudget {
            max_level_calls: 5,
            max_draft_calls: 3,
            max_repairs: 1,
            max_particles: 2,
            max_probes: 3,
        };
        let mut cache = OutlineCache::new(4)?;
        for _ in 0..2 {
            let out = Decoder::new(&tokenizer, &target, &device)
                .with_draft(&draft)
                .decode(Some(prompt()), 2, &everything, &budget, Some(&mut cache))?;
            budget.admits(&out.report)?;
            assert_eq!(out.report.particles, 2);
        }
        Ok(())
    }

    #[test]
    fn test_early_exit_without_a_temperature_parses_as_off() -> anyhow::Result<()> {
        let exit: EarlyExit = serde_json::from_str(r#"{"threshold":0.9,"min_levels":2}"#)?;
        assert_eq!(exit.temperature, None);
        let config = DecodeConfig {
            early_exit: Some(EarlyExit {
                temperature: Some(0.0),
                ..exit
            }),
            ..DecodeConfig::default()
        };
        let err = config
            .validate(4)
            .err()
            .context("expected the operation to fail")?
            .to_string();
        assert!(err.contains("early_exit.temperature"), "{err}");
        Ok(())
    }

    #[test]
    fn test_early_exit_off_is_bit_identical_to_the_raw_rule() -> anyhow::Result<()> {
        // Today's rule, spelled out: exit after the first level k >= min_levels
        // whose least top probability over every position reaches θ.
        let device = Default::default();
        for seed in 0..3u64 {
            let (codec, model) = setup(seed)?;
            let decoder = Decoder::new(&codec, &model, &device);
            let base = DecodeConfig {
                sampler: CodeSampler::with_temperature(1.0),
                seed,
                ..DecodeConfig::default()
            };
            let budget = DecodeBudget::unlimited();
            let plain = decoder.decode(None, 2, &base, &budget, None)?;
            let tensors = plain.code_tensors::<B>(&device)?;
            for step in 0..=10u32 {
                let threshold = f64::from(step) / 10.0;
                let config = DecodeConfig {
                    early_exit: Some(EarlyExit {
                        threshold,
                        min_levels: 1,
                        temperature: None,
                    }),
                    ..base.clone()
                };
                let out = decoder.decode(None, 2, &config, &budget, None)?;
                let mut expected = tensors.len();
                for k in 1..tensors.len() {
                    let logits = codec.decode_logits(codec.reconstruct(&tensors[..k], 2)?)?;
                    let values: Vec<f32> = logits.into_data().iter::<f32>().collect();
                    let least = values
                        .chunks_exact(codec.vocab_size())
                        .map(|p| log_prob(p, argmax(p)).exp())
                        .fold(f64::INFINITY, f64::min);
                    if least >= threshold {
                        expected = k;
                        break;
                    }
                }
                assert_eq!(
                    out.report.levels_used, expected,
                    "seed {seed} θ {threshold}"
                );
                assert_eq!(out.codes[..], plain.codes[..expected]);
            }
        }
        Ok(())
    }

    /// A model that forwards plain logits but exposes neither energy nor
    /// preview: the trait defaults answer `None` for both.
    struct BareModel<'m, B2: Backend> {
        inner: &'m dyn LevelModel<B2>,
    }

    impl<'m, B2: Backend> LevelModel<B2> for BareModel<'m, B2> {
        fn level_logits(
            &self,
            level: usize,
            zhat: Tensor<B2, 3>,
            prompt: Option<Tensor<B2, 2, Int>>,
        ) -> Result<Tensor<B2, 3>> {
            self.inner.level_logits(level, zhat, prompt)
        }
    }

    #[test]
    fn test_copy_candidate_copies_the_continuation_of_a_repeated_span() -> anyhow::Result<()> {
        let codes = [1usize, 2, 3, 1, 2, 3, 9];
        let candidates = copy_candidates(&codes, 2);
        assert_eq!(candidates.get(5).copied().flatten(), Some(3));
        assert_eq!(candidates.get(6).copied().flatten(), Some(1));
        assert_eq!(candidates.first().copied().flatten(), None);
        assert_eq!(copy_candidate(&[7, 7], 2), None);
        assert_eq!(copy_candidate(&[1, 2, 3], 0), None);
        // Theta 0 is plain decoding bit for bit at the same seed, and
        // blends nothing (no hits counted).
        let (codec, model) = setup(21)?;
        let device = Default::default();
        let base = sampling(17);
        let budget = DecodeBudget::unlimited();
        let plain = Decoder::new(&codec, &model, &device).decode(None, 2, &base, &budget, None)?;
        let zero = DecodeConfig {
            copy_bypass: Some(CopyBypass { n: 2, theta: 0.0 }),
            ..base.clone()
        };
        let out = Decoder::new(&codec, &model, &device).decode(None, 2, &zero, &budget, None)?;
        assert_eq!(out.codes, plain.codes);
        assert_eq!(out.tokens, plain.tokens);
        assert_eq!(out.report.copy_hits, 0);
        // Theta 1 moves all mass to a copy candidate wherever one exists;
        // over a few seeds some position must blend.
        let mut hits = 0usize;
        for seed in 0..6u64 {
            let config = DecodeConfig {
                copy_bypass: Some(CopyBypass { n: 2, theta: 1.0 }),
                ..sampling(seed)
            };
            let out =
                Decoder::new(&codec, &model, &device).decode(None, 2, &config, &budget, None)?;
            hits += out.report.copy_hits;
        }
        assert!(hits > 0, "theta 1 never found a copy candidate");
        // Validate names the field.
        let bad = DecodeConfig {
            copy_bypass: Some(CopyBypass { n: 0, theta: 0.5 }),
            ..base
        };
        let err = bad
            .validate(4)
            .err()
            .context("expected the operation to fail")?
            .to_string();
        assert!(err.contains("copy_bypass.n"), "{err}");
        Ok(())
    }

    #[test]
    fn test_energy_tilt_moves_resampling_and_zero_tilt_is_plain() -> anyhow::Result<()> {
        let (codec, model) = setup(31)?;
        let device = Default::default();
        let budget = DecodeBudget::unlimited();
        let base = DecodeConfig {
            sampler: CodeSampler::with_temperature(1.0),
            seed: 5,
            particles: Some(Particles {
                count: 3,
                tilt: 1.0,
                ess_threshold: 1.0,
            }),
            ..DecodeConfig::default()
        };
        let plain = Decoder::new(&codec, &model, &device).decode(None, 2, &base, &budget, None)?;
        let zero = DecodeConfig {
            energy_tilt: Some(EnergyTilt { beta: 0.0 }),
            ..base.clone()
        };
        let out = Decoder::new(&codec, &model, &device).decode(None, 2, &zero, &budget, None)?;
        assert_eq!(out.codes, plain.codes, "beta 0 must not move any weight");
        assert_eq!(out.report.energy_probes, plain.report.levels_used);
        // A strong tilt and an energy-MBR pick each move the result
        // somewhere over a few seeds.
        let (mut tilt_moved, mut mbr_moved) = (false, false);
        for seed in 0..8u64 {
            let seeded = DecodeConfig {
                seed,
                ..base.clone()
            };
            let reference =
                Decoder::new(&codec, &model, &device).decode(None, 2, &seeded, &budget, None)?;
            let tilted = DecodeConfig {
                energy_tilt: Some(EnergyTilt { beta: 8.0 }),
                ..seeded.clone()
            };
            let out =
                Decoder::new(&codec, &model, &device).decode(None, 2, &tilted, &budget, None)?;
            tilt_moved |= out.codes != reference.codes || out.tokens != reference.tokens;
            assert!(out.report.energy_probes > 0);
            let mbr = DecodeConfig {
                energy_mbr: Some(0.0),
                ..seeded
            };
            let out = Decoder::new(&codec, &model, &device).decode(None, 2, &mbr, &budget, None)?;
            mbr_moved |= out.codes != reference.codes || out.tokens != reference.tokens;
        }
        assert!(tilt_moved, "energy tilt never changed a resample pick");
        assert!(mbr_moved, "energy MBR never changed the final pick");
        // Enabled against a model with no energy: an error naming it.
        let bare = BareModel::<B> { inner: &model };
        let config = DecodeConfig {
            energy_tilt: Some(EnergyTilt { beta: 1.0 }),
            ..base.clone()
        };
        let err = Decoder::new(&codec, &bare, &device)
            .decode(None, 1, &config, &budget, None)
            .err()
            .context("expected the operation to fail")?
            .to_string();
        assert!(err.contains("energy_tilt"), "{err}");
        Ok(())
    }

    #[test]
    fn test_latent_single_preview_zero_sigma_is_plain() -> anyhow::Result<()> {
        let (codec, model) = setup(41)?;
        let device = Default::default();
        let budget = DecodeBudget::unlimited();
        for sampler in [CodeSampler::greedy(), CodeSampler::with_temperature(1.0)] {
            let base = DecodeConfig {
                sampler,
                seed: 13,
                ..DecodeConfig::default()
            };
            let plain =
                Decoder::new(&codec, &model, &device).decode(None, 2, &base, &budget, None)?;
            let one = DecodeConfig {
                latent_particles: Some(LatentParticles {
                    previews: 1,
                    sigma: 0.0,
                }),
                ..base.clone()
            };
            let out = Decoder::new(&codec, &model, &device).decode(None, 2, &one, &budget, None)?;
            assert_eq!(out.codes, plain.codes);
            assert_eq!(out.tokens, plain.tokens);
            assert_eq!(out.report.latent_previews, 2 * 4);
        }
        // Perturbed previews move the outcome somewhere.
        let mut moved = false;
        for seed in 0..8u64 {
            let base = DecodeConfig {
                sampler: CodeSampler::with_temperature(1.0),
                seed,
                ..DecodeConfig::default()
            };
            let plain =
                Decoder::new(&codec, &model, &device).decode(None, 2, &base, &budget, None)?;
            let many = DecodeConfig {
                latent_particles: Some(LatentParticles {
                    previews: 4,
                    sigma: 1.0,
                }),
                ..base
            };
            let out =
                Decoder::new(&codec, &model, &device).decode(None, 2, &many, &budget, None)?;
            moved |= out.codes != plain.codes;
            assert_eq!(out.report.latent_previews, 2 * 4 * 4);
        }
        assert!(moved, "perturbed latent previews never changed a code");
        // No preview on the target: an error naming latent_particles.
        let bare = BareModel::<B> { inner: &model };
        let config = DecodeConfig {
            latent_particles: Some(LatentParticles {
                previews: 2,
                sigma: 0.5,
            }),
            ..DecodeConfig::default()
        };
        let err = Decoder::new(&codec, &bare, &device)
            .decode(None, 1, &config, &budget, None)
            .err()
            .context("expected the operation to fail")?
            .to_string();
        assert!(err.contains("latent_particles"), "{err}");
        Ok(())
    }

    #[test]
    fn test_jacobi_reaches_sequential_greedy_within_the_level_count() -> anyhow::Result<()> {
        let (codec, model) = setup(51)?;
        let device = Default::default();
        let budget = DecodeBudget::unlimited();
        let plain = Decoder::new(&codec, &model, &device).decode(
            None,
            2,
            &DecodeConfig::default(),
            &budget,
            None,
        )?;
        let config = DecodeConfig {
            jacobi: Some(JacobiDecode {}),
            ..DecodeConfig::default()
        };
        // A non-batching target is refused, naming jacobi (checked before
        // `model` is consumed by `batching` below).
        let err = Decoder::new(&codec, &model, &device)
            .decode(None, 1, &config, &budget, None)
            .err()
            .context("expected the operation to fail")?
            .to_string();
        assert!(err.contains("jacobi"), "{err}");
        let batched = model.batching(true);
        let out =
            Decoder::new(&codec, &batched, &device).decode(None, 2, &config, &budget, None)?;
        assert_eq!(out.codes, plain.codes);
        assert_eq!(out.tokens, plain.tokens);
        assert!(
            out.report.jacobi_iterations >= 1 && out.report.jacobi_iterations <= 4,
            "{:?}",
            out.report
        );
        assert_eq!(out.report.level_calls, out.report.jacobi_iterations);
        // Jacobi seeded from a draft still lands on plain greedy.
        let draft = batched.perturbed(0.8, 99);
        let seeded_config = DecodeConfig {
            jacobi: Some(JacobiDecode {}),
            speculation: Some(Speculation { draft_levels: 2 }),
            ..DecodeConfig::default()
        };
        let out = Decoder::new(&codec, &batched, &device)
            .with_draft(&draft)
            .decode(None, 2, &seeded_config, &budget, None)?;
        assert_eq!(out.codes, plain.codes);
        assert!(out.report.draft_calls > 0);
        assert!(out.report.jacobi_iterations <= 4);
        Ok(())
    }

    #[test]
    fn test_draft_knobs_identity_is_inert_and_spsa_preserves_acceptance() -> anyhow::Result<()> {
        let (codec, model) = setup(61)?;
        let device = Default::default();
        let budget = DecodeBudget::unlimited();
        let draft = model.perturbed(0.8, 161);
        let base = DecodeConfig {
            sampler: CodeSampler::with_temperature(1.0),
            seed: 23,
            speculation: Some(Speculation { draft_levels: 2 }),
            ..DecodeConfig::default()
        };
        let plain = Decoder::new(&codec, &model, &device)
            .with_draft(&draft)
            .decode(None, 2, &base, &budget, None)?;
        let identity = DecodeConfig {
            draft_knobs: Some(DraftKnobs::identity(4, 6)),
            ..base.clone()
        };
        let out = Decoder::new(&codec, &model, &device)
            .with_draft(&draft)
            .decode(None, 2, &identity, &budget, None)?;
        assert_eq!(out.codes, plain.codes);
        assert_eq!(out.tokens, plain.tokens);
        // Wrong codebook width is refused at decode start.
        let bad = DecodeConfig {
            draft_knobs: Some(DraftKnobs::identity(4, 3)),
            ..base.clone()
        };
        let err = Decoder::new(&codec, &model, &device)
            .with_draft(&draft)
            .decode(None, 1, &bad, &budget, None)
            .err()
            .context("expected the operation to fail")?
            .to_string();
        assert!(err.contains("draft_knobs.bias"), "{err}");
        // SPSA tuning on zero-state calibration items never worsens the
        // measured expected acceptance of the draft it was handed.
        let zeros = codec.reconstruct(&[], 2)?;
        let calibration: Vec<DraftCalibration<B>> =
            (0..4).map(|level| (level, zeros.clone(), None)).collect();
        let start = DraftKnobs::identity(4, 6);
        let before = expected_acceptance(&model, &draft, &calibration, &start)?;
        let tuned = spsa_tune_draft(
            &model,
            &draft,
            &calibration,
            start.clone(),
            SpsaTuning {
                steps: 12,
                seed: 3,
                step_size: 0.5,
                perturbation: 0.25,
            },
        )?;
        let after = expected_acceptance(&model, &draft, &calibration, &tuned)?;
        assert!(
            before < 0.999,
            "perturbed draft starts near-perfect: {before}"
        );
        assert!(
            after >= before - 1e-12,
            "spsa worsened acceptance: {before} -> {after}"
        );
        tuned.validate(4, 6)?;
        let bad_knobs = DraftKnobs {
            temperature: vec![1.0; 4],
            bias: vec![vec![0.0; 3]; 4],
        };
        let err = spsa_tune_draft(
            &model,
            &draft,
            &calibration,
            bad_knobs,
            SpsaTuning {
                steps: 2,
                seed: 1,
                step_size: 0.5,
                perturbation: 0.25,
            },
        )
        .err()
        .context("expected the operation to fail")?
        .to_string();
        assert!(err.contains("draft_knobs"), "{err}");
        Ok(())
    }

    #[test]
    fn test_certificates_hold() -> anyhow::Result<()> {
        let certificates = certificate_checks()?;
        assert_eq!(certificates.len(), 18);
        for c in &certificates {
            eprintln!(
                "{}::{} residual {:e} tolerance {:e}",
                c.group, c.name, c.residual, c.tolerance
            );
        }
        for c in &certificates {
            assert!(
                c.passed(),
                "{}::{} residual {} > {}",
                c.group,
                c.name,
                c.residual,
                c.tolerance
            );
        }
        Ok(())
    }
}
