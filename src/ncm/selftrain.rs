//! Uncertainty-filtered self-generated training data (alien set as-11).
//!
//! A generator's own samples are only worth training on when three
//! independent uncertainty signals agree the sample is safe to learn
//! from — none of them a learned head (alien idea 14 showed a learned
//! replaced-token detector sits at chance on this generator):
//!
//! 1. **Level confidence**: the mean probability the generator itself
//!    assigns the codes it committed, recomputed level by level from the
//!    committed prefix. Self-generated text the model is unsure of is
//!    exactly the text that teaches it its own errors.
//! 2. **Codec consistency**: re-encoding the decoded tokens with the
//!    frozen tokenizer and comparing the coarse codes — the same exact
//!    disagreement the immune-repair strategy rewrites
//!    (`DecodeConfig::repair`), here used as a filter signal rather than
//!    a repair trigger.
//! 3. **Consensus (MBR) margin**: over several samples of one prompt, how
//!    much closer the sample's tokens sit to the prompt's medoid than a
//!    typical sample — a sample nobody else agrees with is a sample the
//!    distribution itself is unsure of.
//!
//! A sample is kept only when all three clear the filter's thresholds,
//! and (for byte-vocab codecs) its text also passes the crate's cheat
//! scans ([`crate::cheat::scan_secrets`], [`crate::cheat::scan_prose`]).
//! [`run_rounds`] then applies the model-collapse guard: each round's
//! kept set must score no worse held-out level CE under the target than
//! a caller-supplied real reference set, or the round is discarded and
//! generation stops.
//!
//! Nothing here trains: the caller owns fine-tuning on the kept samples
//! (their tokens are ordinary corpus rows), which keeps this module honest
//! about what it measured — generation, scoring and filtering — and lets
//! the training loop stay the single place gradients are taken.

use anyhow::{anyhow, ensure, Result};
use burn::tensor::backend::Backend;
use burn::tensor::{Int, Tensor};

use super::decode::{DecodeBudget, DecodeConfig, Decoder};
use super::{ConceptCodec, LevelModel};

/// Decode controls shared by self-data generation and guarded rounds.
#[derive(Clone, Copy)]
pub struct SelfTrainSettings<'a> {
    pub filter: &'a SelfDataFilter,
    pub decode_config: &'a DecodeConfig,
    pub budget: &'a DecodeBudget,
    pub seed: u64,
}

/// Thresholds of the self-training filter (as-11). A sample is kept only
/// when every signal clears its threshold.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SelfDataFilter {
    /// Minimum mean committed-code probability (level confidence), in
    /// `(0, 1]`.
    pub min_level_confidence: f64,
    /// Minimum fraction of coarse codes (the first three levels, or all
    /// when fewer) that survive a re-encode round trip, in `[0, 1]`.
    pub min_codec_agreement: f64,
    /// Minimum MBR consensus margin (1 − mean token-Hamming fraction to
    /// the prompt group's medoid), in `[0, 1]`.
    pub min_mbr_margin: f64,
    /// Samples generated per prompt; the consensus margin is computed
    /// within each prompt's group. At least 1 (a lone sample's margin is
    /// defined as 1: nothing disagrees with it).
    pub samples_per_prompt: usize,
}

impl Default for SelfDataFilter {
    fn default() -> Self {
        Self {
            min_level_confidence: 0.5,
            min_codec_agreement: 0.9,
            min_mbr_margin: 0.5,
            samples_per_prompt: 4,
        }
    }
}

impl SelfDataFilter {
    /// Check every threshold, naming the field at fault.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.min_level_confidence > 0.0 && self.min_level_confidence <= 1.0,
            "min_level_confidence must be in (0, 1], got {}",
            self.min_level_confidence
        );
        ensure!(
            (0.0..=1.0).contains(&self.min_codec_agreement),
            "min_codec_agreement must be in [0, 1], got {}",
            self.min_codec_agreement
        );
        ensure!(
            (0.0..=1.0).contains(&self.min_mbr_margin),
            "min_mbr_margin must be in [0, 1], got {}",
            self.min_mbr_margin
        );
        ensure!(
            self.samples_per_prompt >= 1,
            "samples_per_prompt must be at least 1, got {}",
            self.samples_per_prompt
        );
        Ok(())
    }
}

/// One generated sample with its three uncertainty signals.
#[derive(Debug, Clone, PartialEq)]
pub struct ScoredSample {
    /// Index of the prompt this sample was generated for.
    pub prompt_index: usize,
    /// Generated token ids (one row).
    pub tokens: Vec<u32>,
    /// Mean probability of the committed codes under the target.
    pub level_confidence: f64,
    /// Mean negative log-probability of the committed codes (the level CE
    /// of the sample under the target).
    pub level_ce: f64,
    /// Fraction of coarse codes unchanged by a re-encode round trip.
    pub codec_agreement: f64,
    /// MBR consensus margin within the prompt group, in `[0, 1]`.
    pub mbr_margin: f64,
    /// Whether the sample survived every filter (including the cheat
    /// scans when they apply).
    pub kept: bool,
}

/// One self-training round's accounting.
#[derive(Debug, Clone, PartialEq)]
pub struct RoundReport {
    pub round: usize,
    pub generated: usize,
    pub kept: usize,
    /// Mean level CE of the kept set under the target this round.
    pub kept_level_ce: f64,
    /// Level CE of the caller-supplied real reference set, same scoring.
    pub reference_level_ce: f64,
    /// Why generation stopped after this round, when it did.
    pub stopped: Option<String>,
}

/// The outcome of [`run_rounds`]: the accepted samples and the per-round
/// accounting.
#[derive(Debug, Clone, PartialEq)]
pub struct SelfTrainOutcome {
    pub samples: Vec<ScoredSample>,
    pub rounds: Vec<RoundReport>,
}

fn host_f32<B: Backend>(tensor: Tensor<B, 3>) -> Result<Vec<f32>> {
    let values: Vec<f32> = tensor.into_data().convert::<f32>().iter::<f32>().collect();
    ensure!(
        values.iter().all(|v| v.is_finite()),
        "non-finite values in a self-training scoring tensor"
    );
    Ok(values)
}

fn host_i64<B: Backend>(tensor: Tensor<B, 2, Int>) -> Vec<i64> {
    tensor.into_data().convert::<i64>().iter::<i64>().collect()
}

/// Score one committed sample: level confidence and CE recomputed from
/// the committed codes level by level, plus codec agreement from a
/// re-encode of its tokens. `prompt` is the exact `[1, P]` tensor the
/// sample was decoded with (`None` for unconditional/reference rows).
pub fn score_sample<B, M, C>(
    target: &M,
    codec: &C,
    tokens: &[u32],
    codes: &[Vec<usize>],
    prompt: Option<Tensor<B, 2, Int>>,
    device: &B::Device,
) -> Result<(f64, f64, f64)>
where
    B: Backend<FloatElem = f32>,
    M: LevelModel<B>,
    C: ConceptCodec<B>,
{
    ensure!(!tokens.is_empty(), "cannot score an empty sample");
    ensure!(
        !codes.is_empty(),
        "cannot score a sample with no committed levels"
    );
    let schedule = codec.schedule().clone();
    let classes = codec.codebook_size();
    let seq_len = schedule.seq_len();
    ensure!(
        tokens.len() == seq_len,
        "sample tokens are {} long, the codec window is {seq_len}",
        tokens.len()
    );
    let mut prob_sum = 0.0f64;
    let mut logprob_sum = 0.0f64;
    let mut count = 0usize;
    for (level, level_codes) in codes.iter().enumerate() {
        let len = schedule
            .len_of(level)
            .ok_or_else(|| anyhow!("level {level} is outside the codec schedule"))?;
        ensure!(
            level_codes.len() == len,
            "level {level} codes are {} long, expected {len}",
            level_codes.len()
        );
        let committed: Vec<Tensor<B, 2, Int>> = codes[..level]
            .iter()
            .enumerate()
            .map(|(j, cs)| {
                let flat: Vec<i64> = cs.iter().map(|&c| c as i64).collect();
                Tensor::<B, 1, Int>::from_ints(flat.as_slice(), device)
                    .reshape([1, schedule.lengths()[j]])
            })
            .collect();
        let zhat = codec.reconstruct(&committed, 1)?;
        let logits = host_f32(target.level_logits(level, zhat, prompt.clone())?)?;
        ensure!(
            logits.len() == len * classes,
            "level {level} logits are {} values, expected {}",
            logits.len(),
            len * classes
        );
        for (pos, &code) in level_codes.iter().enumerate() {
            ensure!(
                code < classes,
                "committed code {code} at level {level} position {pos} is outside the \
                 codebook of {classes}"
            );
            let slice = &logits[pos * classes..(pos + 1) * classes];
            let max = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let log_sum_exp = f64::from(max)
                + slice
                    .iter()
                    .map(|&v| (f64::from(v) - f64::from(max)).exp())
                    .sum::<f64>()
                    .ln();
            let logprob = f64::from(slice[code]) - log_sum_exp;
            prob_sum += logprob.exp();
            logprob_sum += logprob;
            count += 1;
        }
    }
    ensure!(count > 0, "sample committed no codes");
    let confidence = prob_sum / count as f64;
    let level_ce = -logprob_sum / count as f64;
    // Codec agreement: re-encode the tokens, compare the coarse codes.
    let token_ids: Vec<i64> = tokens.iter().map(|&t| i64::from(t)).collect();
    let token_tensor =
        Tensor::<B, 1, Int>::from_ints(token_ids.as_slice(), device).reshape([1, seq_len]);
    let reencoded = codec.encode(token_tensor)?;
    let coarse = codes.len().min(3).min(reencoded.codes.len());
    let mut agree = 0usize;
    let mut total = 0usize;
    for (level, committed) in codes.iter().enumerate().take(coarse) {
        let again = host_i64(reencoded.codes[level].clone());
        ensure!(
            again.len() == committed.len(),
            "re-encoded level {level} is {} codes, the sample committed {}",
            again.len(),
            committed.len()
        );
        for (have, again_code) in committed.iter().zip(&again) {
            total += 1;
            if *have as i64 == *again_code {
                agree += 1;
            }
        }
    }
    ensure!(total > 0, "sample has no coarse codes to agree on");
    Ok((confidence, level_ce, agree as f64 / total as f64))
}

/// MBR consensus margins within groups of equal `prompt_index`: margin is
/// `1 −` the mean token-Hamming fraction to the group's medoid (the
/// sample minimising that mean; ties to the first). A lone sample's
/// margin is 1 by definition.
fn consensus_margins(samples: &mut [ScoredSample]) {
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for (idx, sample) in samples.iter().enumerate() {
        match groups
            .iter_mut()
            .find(|g| samples[g[0]].prompt_index == sample.prompt_index)
        {
            Some(group) => group.push(idx),
            None => groups.push(vec![idx]),
        }
    }
    let hamming = |a: &[u32], b: &[u32]| -> f64 {
        let n = a.len().max(b.len());
        if n == 0 {
            return 0.0;
        }
        let mut diff = (a.len() as i64 - b.len() as i64).unsigned_abs() as usize;
        for (x, y) in a.iter().zip(b) {
            if x != y {
                diff += 1;
            }
        }
        diff as f64 / n as f64
    };
    for group in &groups {
        if group.len() == 1 {
            samples[group[0]].mbr_margin = 1.0;
            continue;
        }
        let mut medoid = group[0];
        let mut best = f64::INFINITY;
        for &candidate in group {
            let mean: f64 = group
                .iter()
                .map(|&other| hamming(&samples[candidate].tokens, &samples[other].tokens))
                .sum::<f64>()
                / group.len() as f64;
            if mean < best {
                best = mean;
                medoid = candidate;
            }
        }
        for &idx in group {
            let distance = hamming(&samples[idx].tokens, &samples[medoid].tokens);
            samples[idx].mbr_margin = (1.0 - distance).clamp(0.0, 1.0);
        }
    }
}

/// Whether byte-vocab `tokens` pass the crate's cheat scans. Non-byte
/// vocabularies (any token ≥ 256, or a non-UTF-8 rendering) cannot be
/// scanned as text and pass vacuously — documented, not silent: the
/// scans are over text, and there is no text to scan.
fn passes_cheat_scans(tokens: &[u32]) -> bool {
    if tokens.iter().any(|&t| t >= 256) {
        return true;
    }
    let bytes: Vec<u8> = tokens.iter().map(|&t| t as u8).collect();
    let Ok(text) = std::str::from_utf8(&bytes) else {
        return true;
    };
    crate::cheat::scan_secrets(text).is_clean() && crate::cheat::scan_prose(text).is_clean()
}

/// Generate `filter.samples_per_prompt` samples for every prompt, score
/// them, and keep those clearing every threshold. Decode seeds are
/// `base_seed + prompt_index * 1000 + sample_index`, so a round is
/// reproducible and rounds differ by their seed offset (see
/// [`run_rounds`]).
pub fn generate_filtered<B, M, C>(
    target: &M,
    codec: &C,
    prompts: &[Vec<i64>],
    settings: &SelfTrainSettings<'_>,
    device: &B::Device,
) -> Result<Vec<ScoredSample>>
where
    B: Backend<FloatElem = f32>,
    M: LevelModel<B>,
    C: ConceptCodec<B>,
{
    let SelfTrainSettings {
        filter,
        decode_config,
        budget,
        seed: seed_offset,
    } = *settings;
    filter.validate()?;
    ensure!(
        !prompts.is_empty(),
        "self-training needs at least one prompt"
    );
    let decoder = Decoder::new(codec, target, device);
    let mut samples = Vec::with_capacity(prompts.len() * filter.samples_per_prompt);
    for (prompt_index, prompt_ids) in prompts.iter().enumerate() {
        let prompt = if prompt_ids.is_empty() {
            None
        } else {
            Some(
                Tensor::<B, 1, Int>::from_ints(prompt_ids.as_slice(), device)
                    .reshape([1, prompt_ids.len()]),
            )
        };
        for sample_index in 0..filter.samples_per_prompt {
            let mut config = decode_config.clone();
            config.seed = seed_offset
                .wrapping_add((prompt_index as u64) * 1000)
                .wrapping_add(sample_index as u64);
            let out = decoder.decode(prompt.clone(), 1, &config, budget, None)?;
            ensure!(
                out.tokens.len() == 1 && out.codes.iter().all(|level| level.len() == 1),
                "self-training decode returned inconsistent batch shapes"
            );
            let tokens: Vec<u32> = out.tokens[0]
                .iter()
                .map(|&t| u32::try_from(t).unwrap_or(u32::MAX))
                .collect();
            let codes: Vec<Vec<usize>> = out.codes.iter().map(|level| level[0].clone()).collect();
            let (confidence, level_ce, agreement) =
                score_sample(target, codec, &tokens, &codes, prompt.clone(), device)?;
            samples.push(ScoredSample {
                prompt_index,
                tokens,
                level_confidence: confidence,
                level_ce,
                codec_agreement: agreement,
                mbr_margin: 0.0,
                kept: false,
            });
        }
    }
    consensus_margins(&mut samples);
    for sample in &mut samples {
        sample.kept = sample.level_confidence >= filter.min_level_confidence
            && sample.codec_agreement >= filter.min_codec_agreement
            && sample.mbr_margin >= filter.min_mbr_margin
            && passes_cheat_scans(&sample.tokens);
    }
    Ok(samples)
}

/// Mean level CE of real reference token rows under the target: encode
/// each row, then score its committed codes exactly as generated samples
/// are scored (unconditional, no prompt).
pub fn reference_level_ce<B, M, C>(
    target: &M,
    codec: &C,
    reference_tokens: &[Vec<u32>],
    device: &B::Device,
) -> Result<f64>
where
    B: Backend<FloatElem = f32>,
    M: LevelModel<B>,
    C: ConceptCodec<B>,
{
    ensure!(
        !reference_tokens.is_empty(),
        "self-training needs a non-empty real reference set"
    );
    let seq_len = codec.schedule().seq_len();
    let mut total = 0.0f64;
    for tokens in reference_tokens {
        ensure!(
            tokens.len() == seq_len,
            "reference row is {} tokens, the codec window is {seq_len}",
            tokens.len()
        );
        let token_ids: Vec<i64> = tokens.iter().map(|&t| i64::from(t)).collect();
        let tensor =
            Tensor::<B, 1, Int>::from_ints(token_ids.as_slice(), device).reshape([1, seq_len]);
        let encoded = codec.encode(tensor)?;
        let codes: Vec<Vec<usize>> = encoded
            .codes
            .iter()
            .map(|level| {
                host_i64(level.clone())
                    .into_iter()
                    .map(|c| usize::try_from(c).unwrap_or(usize::MAX))
                    .collect()
            })
            .collect();
        let (_confidence, level_ce, _agreement) =
            score_sample(target, codec, tokens, &codes, None, device)?;
        total += level_ce;
    }
    Ok(total / reference_tokens.len() as f64)
}

/// Run up to `rounds` generation/filter rounds (round `r` seeds at
/// `base_seed + r · 1_000_000`), applying the collapse guard each round:
/// a round whose kept set scores worse level CE than the real reference
/// set is discarded and stops the run. Returns the accepted rounds'
/// kept samples.
pub fn run_rounds<B, M, C>(
    target: &M,
    codec: &C,
    prompts: &[Vec<i64>],
    reference_tokens: &[Vec<u32>],
    settings: &SelfTrainSettings<'_>,
    rounds: usize,
    device: &B::Device,
) -> Result<SelfTrainOutcome>
where
    B: Backend<FloatElem = f32>,
    M: LevelModel<B>,
    C: ConceptCodec<B>,
{
    let filter = settings.filter;
    let base_seed = settings.seed;
    filter.validate()?;
    ensure!(
        rounds >= 1,
        "self-training needs at least one round, got {rounds}"
    );
    let reference_ce = reference_level_ce(target, codec, reference_tokens, device)?;
    let mut accepted: Vec<ScoredSample> = Vec::new();
    let mut reports = Vec::new();
    for round in 0..rounds {
        let seed_offset = base_seed.wrapping_add((round as u64) * 1_000_000);
        let scored = generate_filtered(
            target,
            codec,
            prompts,
            &SelfTrainSettings {
                seed: seed_offset,
                ..*settings
            },
            device,
        )?;
        let kept: Vec<ScoredSample> = scored.into_iter().filter(|s| s.kept).collect();
        let kept_ce = if kept.is_empty() {
            f64::NAN
        } else {
            kept.iter().map(|s| s.level_ce).sum::<f64>() / kept.len() as f64
        };
        let mut stopped = None;
        if kept.is_empty() {
            stopped = Some(format!(
                "round {round}: the filter kept no sample; stopping before collapse"
            ));
        } else if kept_ce > reference_ce {
            stopped = Some(format!(
                "round {round}: kept level CE {kept_ce:.4} is worse than the real reference \
                 {reference_ce:.4}; discarding the round and stopping"
            ));
        }
        let discarded = stopped.is_some();
        reports.push(RoundReport {
            round,
            generated: prompts.len() * filter.samples_per_prompt,
            kept: kept.len(),
            kept_level_ce: kept_ce,
            reference_level_ce: reference_ce,
            stopped: stopped.clone(),
        });
        if discarded {
            break;
        }
        accepted.extend(kept);
        if round + 1 == rounds {
            break;
        }
    }
    Ok(SelfTrainOutcome {
        samples: accepted,
        rounds: reports,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ncm::decode::CodeSampler;
    use crate::ncm::generator::ReferenceCodec;
    use crate::ncm::LevelSchedule;
    use burn_ndarray::NdArray;

    type B = NdArray<f32>;

    /// A uniform-logits model: every code has probability `1 / V`, so
    /// confidence is exactly `1 / V` and CE exactly `ln V` — the scoring
    /// arithmetic is checkable in closed form.
    struct UniformModel {
        schedule: LevelSchedule,
        classes: usize,
    }

    impl LevelModel<B> for UniformModel {
        fn level_logits(
            &self,
            level: usize,
            zhat_coarser: Tensor<B, 3>,
            _prompt: Option<Tensor<B, 2, Int>>,
        ) -> Result<Tensor<B, 3>> {
            let batch = zhat_coarser.dims()[0];
            let len = self
                .schedule
                .len_of(level)
                .ok_or_else(|| anyhow!("level {level} outside the schedule"))?;
            Ok(Tensor::<B, 3>::zeros(
                [batch, len, self.classes],
                &zhat_coarser.device(),
            ))
        }
    }

    fn fixture() -> Result<(ReferenceCodec<B>, UniformModel)> {
        let device = Default::default();
        let schedule = LevelSchedule::new(vec![1, 2, 4, 8])?;
        let codec = ReferenceCodec::<B>::new(
            schedule.clone(),
            12,
            6,
            crate::tokenizer::VOCAB_SIZE,
            7,
            &device,
        )?;
        let model = UniformModel {
            schedule,
            classes: 12,
        };
        Ok((codec, model))
    }

    #[test]
    fn test_filter_validation_names_bad_fields() -> Result<()> {
        let bad = SelfDataFilter {
            min_level_confidence: 0.0,
            ..SelfDataFilter::default()
        };
        let error = bad
            .validate()
            .err()
            .ok_or_else(|| anyhow!("invalid filter was accepted"))?;
        assert!(
            error.to_string().contains("min_level_confidence"),
            "{error}"
        );
        let bad = SelfDataFilter {
            samples_per_prompt: 0,
            ..SelfDataFilter::default()
        };
        assert!(bad.validate().is_err());
        Ok(())
    }

    #[test]
    fn test_generate_filtered_scores_and_filters_on_uniform_model() -> anyhow::Result<()> {
        let device = Default::default();
        let (codec, model) = fixture()?;
        let prompts = vec![vec![1i64, 2, 3], vec![4, 5]];
        let filter = SelfDataFilter {
            min_level_confidence: f64::MIN_POSITIVE,
            min_codec_agreement: 0.0,
            min_mbr_margin: 0.0,
            samples_per_prompt: 3,
        };
        let config = DecodeConfig {
            sampler: CodeSampler::with_temperature(1.0),
            ..DecodeConfig::default()
        };
        let samples = generate_filtered::<B, _, _>(
            &model,
            &codec,
            &prompts,
            &SelfTrainSettings {
                filter: &filter,
                decode_config: &config,
                budget: &DecodeBudget::default(),
                seed: 7,
            },
            &device,
        )?;
        assert_eq!(samples.len(), 6);
        for sample in &samples {
            // Uniform logits: confidence 1/12 and CE ln 12 in closed form.
            assert!(
                (sample.level_confidence - 1.0 / 12.0).abs() < 1e-12,
                "confidence {} is not 1/12",
                sample.level_confidence
            );
            assert!(
                (sample.level_ce - 12f64.ln()).abs() < 1e-9,
                "level CE {} is not ln 12",
                sample.level_ce
            );
            assert!(sample.codec_agreement >= 0.0 && sample.codec_agreement <= 1.0);
            assert!(sample.mbr_margin >= 0.0 && sample.mbr_margin <= 1.0);
            assert!(
                sample.kept,
                "permissive filter must keep every scored sample"
            );
        }
        // An impossible confidence threshold keeps nothing.
        let strict = SelfDataFilter {
            min_level_confidence: 1.0,
            ..filter
        };
        let none_kept = generate_filtered::<B, _, _>(
            &model,
            &codec,
            &prompts,
            &SelfTrainSettings {
                filter: &strict,
                decode_config: &config,
                budget: &DecodeBudget::default(),
                seed: 7,
            },
            &device,
        )?;
        assert!(none_kept.iter().all(|s| !s.kept));
        Ok(())
    }

    #[test]
    fn test_run_rounds_reference_guard_on_uniform_model() -> anyhow::Result<()> {
        let device = Default::default();
        let (codec, model) = fixture()?;
        let prompts = vec![vec![1i64, 2, 3]];
        // Reference rows scored under the same uniform model: their CE is
        // ln 12, and so is every generated sample's, so the guard accepts
        // round 0 (kept CE not worse) — with the default filter the
        // confidence 1/12 < 0.5 keeps nothing and the guard stops cleanly
        // either way; the accounting must be finite and consistent.
        let decoder = Decoder::new(&codec, &model, &device);
        let prompt = Tensor::<B, 1, Int>::from_ints([1, 2, 3].as_slice(), &device).reshape([1, 3]);
        let reference = decoder.decode(
            Some(prompt),
            1,
            &DecodeConfig::default(),
            &DecodeBudget::default(),
            None,
        )?;
        let reference_tokens: Vec<Vec<u32>> = reference
            .tokens
            .iter()
            .map(|row| row.iter().map(|&t| t as u32).collect())
            .collect();
        let outcome = run_rounds::<B, _, _>(
            &model,
            &codec,
            &prompts,
            &reference_tokens,
            &SelfTrainSettings {
                filter: &SelfDataFilter::default(),
                decode_config: &DecodeConfig {
                    sampler: CodeSampler::with_temperature(1.0),
                    ..DecodeConfig::default()
                },
                budget: &DecodeBudget::default(),
                seed: 11,
            },
            2,
            &device,
        )?;
        assert!(!outcome.rounds.is_empty());
        assert!(
            (outcome.rounds[0].reference_level_ce - 12f64.ln()).abs() < 1e-9,
            "reference CE {} is not ln 12",
            outcome.rounds[0].reference_level_ce
        );
        Ok(())
    }
}
