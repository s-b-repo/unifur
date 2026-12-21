//! The `ncm-decode` certificate group: the decoding strategies' mechanics,
//! stated against the doubles in `doubles.rs`. Every certificate carries a
//! control that must fail (or must be non-vacuous) for the certificate to
//! pass, so a check that cannot see a broken decoder is itself a failure.

use anyhow::{anyhow, Result};
use burn::tensor::{Int, Tensor};
use burn_ndarray::NdArray;
use burn_ndarray::NdArrayDevice;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

use super::code_pool::{CodePool, PoolDraft};
use super::conformal::ltt_threshold;
use super::datastore::{DatastoreDraft, LevelDatastore, DEFAULT_PROJECTION_DIM};
use super::doubles::{CountingCodec, CountingModel, ToyCodec, ToyModel};
use super::{
    argmax, copy_candidate, draw_index, expected_acceptance, host_floats, log_prob, segment_span,
    speculative_code, spsa_tune_draft, CodeSampler, CopyBypass, DatastoreUse, DecodeBudget,
    DecodeConfig, DecodeOutput, Decoder, DraftKnobs, EarlyExit, EnergyTilt, JacobiDecode,
    LatentParticles, OutlineCache, OutlineCacheUse, Particles, Repair, Speculation, SpsaTuning,
};
use crate::ncm::{ConceptCodec, LevelModel, SoftConceptCodec};
use crate::verify::Certificate;

type B = NdArray<f32>;
type Device = NdArrayDevice;
type EncodedCorpus = (Vec<Vec<Vec<usize>>>, Vec<Tensor<B, 2, Int>>);

const GROUP: &str = "ncm-decode";
const LENGTHS: [usize; 4] = [1, 2, 4, 8];

fn certificate(
    name: &'static str,
    theorem: &'static str,
    residual: f64,
    tolerance: f64,
) -> Certificate {
    Certificate {
        group: GROUP,
        name,
        theorem,
        residual,
        tolerance,
    }
}

/// Residual of a check whose control must hold: the measured residual if
/// it does, infinity if it does not.
fn controlled(residual: f64, control_holds: bool) -> f64 {
    if control_holds {
        residual
    } else {
        f64::INFINITY
    }
}

/// Every check in the group.
pub(crate) fn certificate_checks() -> Result<Vec<Certificate>> {
    let device = Device::default();
    Ok(vec![
        speculative_sampling_preserves_the_target_distribution(&device)?,
        greedy_speculation_equals_plain_greedy(&device)?,
        draft_equal_to_target_accepts_everything(&device)?,
        early_exit_disabled_is_plain_decoding(&device)?,
        particles_one_is_plain_sampling(&device)?,
        repair_disabled_is_identity(&device)?,
        budget_is_never_exceeded(&device)?,
        decode_report_counts_calls(&device)?,
        early_exit_temperature_off_is_the_raw_rule(&device)?,
        ltt_threshold_controls_the_risk()?,
        code_pool_draft_argmax_is_the_majority_child()?,
        pool_and_datastore_speculation_equals_plain_greedy(&device)?,
        datastore_nearest_neighbours_are_the_fixture_neighbours()?,
        copy_bypass_theta_zero_is_plain_decoding(&device)?,
        energy_zero_tilt_is_plain_and_tilt_and_mbr_move_picks(&device)?,
        latent_single_zero_preview_is_plain_decoding(&device)?,
        jacobi_reaches_sequential_greedy_within_k_iterations(&device)?,
        draft_knobs_identity_is_inert_and_spsa_preserves_acceptance(&device)?,
    ])
}

fn mismatched_rows(a: &[Vec<usize>], b: &[Vec<usize>]) -> usize {
    a.len().abs_diff(b.len())
        + a.iter()
            .zip(b)
            .map(|(x, y)| {
                x.len().abs_diff(y.len()) + x.iter().zip(y).filter(|(p, q)| p != q).count()
            })
            .sum::<usize>()
}

/// Differing codes and tokens between two outputs (0 iff bit-identical).
fn mismatches(a: &DecodeOutput, b: &DecodeOutput) -> usize {
    mismatched_rows(&a.tokens, &b.tokens)
        + a.codes.len().abs_diff(b.codes.len())
        + a.codes
            .iter()
            .zip(&b.codes)
            .map(|(x, y)| mismatched_rows(x, y))
            .sum::<usize>()
}

fn total_variation(counts: &[usize], p: &[f64]) -> f64 {
    let n: usize = counts.iter().sum();
    let n = n.max(1) as f64;
    0.5 * counts
        .iter()
        .zip(p)
        .map(|(&c, &q)| (c as f64 / n - q).abs())
        .sum::<f64>()
}

fn exact_tv(a: &[f64], b: &[f64]) -> f64 {
    0.5 * a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum::<f64>()
}

fn toy_codec(seed: u64, device: &Device) -> Result<ToyCodec<B>> {
    ToyCodec::new(LENGTHS.to_vec(), 8, 4, 6, 3.0, seed, device)
}

fn toy_target(seed: u64, batched: bool, device: &Device) -> Result<ToyModel<B>> {
    Ok(ToyModel::random(LENGTHS.to_vec(), 8, 4, 1.0, seed + 1000, device)?.batching(batched))
}

fn toy(seed: u64, device: &Device) -> Result<(ToyCodec<B>, ToyModel<B>)> {
    Ok((toy_codec(seed, device)?, toy_target(seed, false, device)?))
}

fn prompt(batch: usize, seed: u64, device: &Device) -> Tensor<B, 2, Int> {
    let tokens: Vec<i64> = (0..batch * 2)
        .map(|i| ((i as u64 * 7 + seed * 3) % 6) as i64)
        .collect();
    Tensor::<B, 1, Int>::from_ints(tokens.as_slice(), device).reshape([batch, 2])
}

/// The exact joint sampling distribution of (level-0 code, level-1 codes) of
/// a 2-level schedule with one level-0 code, indexed `c0 · C^ℓ₁` plus the
/// level-1 codes read as a base-`C` number (first position most significant).
fn exact_two_level_joint(
    codec: &ToyCodec<B>,
    model: &dyn LevelModel<B>,
    sampler: &CodeSampler,
    device: &Device,
) -> Result<Vec<f64>> {
    let codebook = codec.codebook_size();
    let lengths = codec.schedule().lengths().to_vec();
    let (first, second) = match lengths.as_slice() {
        [a, b] => (*a, *b),
        other => {
            return Err(anyhow!(
                "the joint certificate needs a 2-level schedule, got {other:?}"
            ))
        }
    };
    anyhow::ensure!(first == 1, "level 0 must have one code, has {first}");
    let host =
        |t: Tensor<B, 3>| -> Vec<f32> { t.into_data().convert::<f32>().iter::<f32>().collect() };
    let mut p0 = Vec::new();
    let zero = codec.reconstruct(&[], 1)?;
    sampler.distribution(&host(model.level_logits(0, zero, None)?), &mut p0);
    let block = codebook
        .checked_pow(u32::try_from(second)?)
        .ok_or_else(|| anyhow!("{codebook}^{second} level-1 outcomes overflow"))?;
    let mut joint = vec![0.0; codebook * block];
    let mut dist = Vec::new();
    for (c0, &w0) in p0.iter().enumerate() {
        let code =
            Tensor::<B, 1, Int>::from_ints([i64::try_from(c0)?].as_slice(), device).reshape([1, 1]);
        let zhat = codec.reconstruct(&[code], 1)?;
        let logits = host(model.level_logits(1, zhat, None)?);
        let per_position: Vec<Vec<f64>> = logits
            .chunks_exact(codebook)
            .map(|position| {
                sampler.distribution(position, &mut dist);
                dist.clone()
            })
            .collect();
        // Enumerate every level-1 assignment as a base-C number.
        for (rest, slot) in joint.iter_mut().skip(c0 * block).take(block).enumerate() {
            let mut probability = w0;
            let mut digits = rest;
            for position in per_position.iter().rev() {
                probability *= position.get(digits % codebook).copied().unwrap_or(0.0);
                digits /= codebook;
            }
            *slot = probability;
        }
    }
    Ok(joint)
}

fn speculative_sampling_preserves_the_target_distribution(device: &Device) -> Result<Certificate> {
    const TOLERANCE: f64 = 0.04;

    // (a) One code, known p and q: the correct rule against two wrong ones.
    let p = [0.05, 0.10, 0.15, 0.20, 0.25, 0.25];
    let q = [0.30, 0.25, 0.20, 0.10, 0.10, 0.05];
    let draws = 40_000;
    let mut rng = ChaCha8Rng::seed_from_u64(17);
    let mut residual = Vec::new();
    let (mut right, mut wrong, mut lazy) = ([0usize; 6], [0usize; 6], [0usize; 6]);
    for _ in 0..draws {
        let drafted = draw_index(&q, rng.random::<f64>());
        let u = rng.random::<f64>();
        let (code, _) = speculative_code(&p, &q, drafted, u, &mut rng, &mut residual);
        if let Some(slot) = right.get_mut(code) {
            *slot += 1;
        }
        // Wrong rule: the ratio inverted, min(1, q/p).
        let (pd, qd) = (
            p.get(drafted).copied().unwrap_or(0.0),
            q.get(drafted).copied().unwrap_or(0.0),
        );
        let inverted = if u < (qd / pd).min(1.0) {
            drafted
        } else {
            let rest: Vec<f64> = p.iter().zip(&q).map(|(a, b)| (a - b).max(0.0)).collect();
            draw_index(&rest, rng.random::<f64>())
        };
        if let Some(slot) = wrong.get_mut(inverted) {
            *slot += 1;
        }
        // Lazier still: accept every draft.
        if let Some(slot) = lazy.get_mut(drafted) {
            *slot += 1;
        }
    }
    let tv_single = total_variation(&right, &p);
    let single_controls =
        total_variation(&wrong, &p) > TOLERANCE && total_variation(&lazy, &p) > TOLERANCE;

    // (b) Through the decoder: two levels, level 1 conditioned on level 0,
    // batched verification, temperature and top-k, many sequences at once.
    let codec = ToyCodec::<B>::new(vec![1, 2], 4, 3, 4, 2.0, 5, device)?;
    let target = ToyModel::<B>::random(vec![1, 2], 4, 3, 1.5, 6, device)?.batching(true);
    let draft = target.perturbed(1.0, 7);
    let sampler = CodeSampler {
        temperature: 0.9,
        top_k: Some(3),
    };
    let exact = exact_two_level_joint(&codec, &target, &sampler, device)?;
    let draft_exact = exact_two_level_joint(&codec, &draft, &sampler, device)?;
    let codebook = codec.codebook_size();
    let decoder = Decoder::new(&codec, &target, device).with_draft(&draft);
    let mut counts = vec![0usize; exact.len()];
    let (mut accepted, mut rejected, mut discarded, mut full_spans) = (0, 0, 0, 0);
    // Many small batches: a batch shares one level loop, so with few rows a
    // fully accepted level 0 (whose drafted codes condition the verified
    // level 1) happens often enough to be exercised, not just the discard.
    let batch = 16;
    for seed in 0..1280 {
        let config = DecodeConfig {
            sampler,
            seed,
            speculation: Some(Speculation { draft_levels: 2 }),
            ..DecodeConfig::default()
        };
        let out = decoder.decode(None, batch, &config, &DecodeBudget::unlimited(), None)?;
        accepted += out.report.accepted_draft_codes;
        rejected += out.report.rejected_draft_codes;
        discarded += out.report.discarded_drafts;
        // One step drafted both levels and nothing was thrown away: level 1
        // was emitted from the verification conditioned on drafted level 0.
        full_spans += usize::from(out.report.draft_calls == 2 && out.report.discarded_drafts == 0);
        let (level0, level1) = match out.codes.as_slice() {
            [a, b] => (a, b),
            _ => {
                return Err(anyhow!(
                    "a 2-level decode returned {} levels",
                    out.codes.len()
                ))
            }
        };
        for (c0, rest) in level0.iter().zip(level1) {
            let index = rest
                .iter()
                .fold(c0.first().copied().unwrap_or(0), |acc, &c| {
                    acc * codebook + c
                });
            if let Some(slot) = counts.get_mut(index) {
                *slot += 1;
            }
        }
    }
    let tv_joint = total_variation(&counts, &exact);
    // An always-accept decoder would emit the draft's joint.
    let joint_controls = exact_tv(&draft_exact, &exact) > 2.5 * TOLERANCE
        && accepted > 0
        && rejected > 0
        && discarded > 0
        && full_spans > 0;

    Ok(certificate(
        "speculative_sampling_preserves_the_target_distribution",
        "Speculative sampling emits the target's distribution: over 40000 seeded single-code draws (known p, q) and \
         20480 decoded sequences of a 2-level toy whose level 1 depends on level 0 (perturbed draft, T=0.9, top-3, \
         batched verification, both the accepted-span and the discard path taken) the empirical distribution is \
         within total variation 0.04 of the exact target; the \
         inverted rule min(1,q/p), an always-accept rule, and a decoder emitting the draft's joint all exceed it.",
        controlled(tv_single.max(tv_joint), single_controls && joint_controls),
        TOLERANCE,
    ))
}

fn greedy_speculation_equals_plain_greedy(device: &Device) -> Result<Certificate> {
    let mut differences = 0usize;
    let (mut accepted, mut rejected, mut control_differs) = (0usize, 0usize, false);
    for seed in 0..4u64 {
        let (codec, target) = toy(seed, device)?;
        let draft = target.perturbed(0.8, seed + 50);
        let plain_config = DecodeConfig {
            seed,
            ..DecodeConfig::default()
        };
        let budget = DecodeBudget::unlimited();
        let plain = Decoder::new(&codec, &target, device).decode(
            Some(prompt(3, seed, device)),
            3,
            &plain_config,
            &budget,
            None,
        )?;
        let draft_plain = Decoder::new(&codec, &draft, device).decode(
            Some(prompt(3, seed, device)),
            3,
            &plain_config,
            &budget,
            None,
        )?;
        control_differs |= mismatches(&plain, &draft_plain) > 0;
        for batched in [false, true] {
            let target = toy_target(seed, batched, device)?;
            for draft_levels in 1..=4 {
                let config = DecodeConfig {
                    speculation: Some(Speculation { draft_levels }),
                    ..plain_config.clone()
                };
                let spec = Decoder::new(&codec, &target, device)
                    .with_draft(&draft)
                    .decode(Some(prompt(3, seed, device)), 3, &config, &budget, None)?;
                differences += mismatches(&plain, &spec);
                accepted += spec.report.accepted_drafts;
                rejected += spec.report.rejected_drafts;
            }
        }
    }
    Ok(certificate(
        "greedy_speculation_equals_plain_greedy",
        "Greedy level speculation (accept a code iff draft and target argmax agree) emits exactly plain greedy target \
         decoding, codes and tokens bit for bit, for draft spans 1-4, batched or not; drafts were both accepted and \
         rejected, and the draft's own greedy decode differs from the target's.",
        controlled(differences as f64, accepted > 0 && rejected > 0 && control_differs),
        0.0,
    ))
}

fn draft_equal_to_target_accepts_everything(device: &Device) -> Result<Certificate> {
    let mut misses = 0usize;
    let mut control_rejects = 0usize;
    for seed in 0..3u64 {
        let (codec, target) = toy(seed, device)?;
        let other = target.perturbed(0.8, seed + 60);
        for sampler in [
            CodeSampler::greedy(),
            CodeSampler::with_temperature(1.0),
            CodeSampler {
                temperature: 0.7,
                top_k: Some(3),
            },
        ] {
            let config = DecodeConfig {
                sampler,
                seed,
                speculation: Some(Speculation { draft_levels: 3 }),
                ..DecodeConfig::default()
            };
            let budget = DecodeBudget::unlimited();
            let out = Decoder::new(&codec, &target, device)
                .with_draft(&target)
                .decode(None, 4, &config, &budget, None)?;
            misses += out.report.rejected_draft_codes
                + out.report.discarded_drafts
                + LENGTHS.len().abs_diff(out.report.accepted_drafts);
            let control = Decoder::new(&codec, &target, device)
                .with_draft(&other)
                .decode(None, 4, &config, &budget, None)?;
            control_rejects += control.report.rejected_draft_codes;
        }
    }
    Ok(certificate(
        "draft_equal_to_target_accepts_everything",
        "With the target as its own draft every drafted code is accepted (p(d)/q(d) = 1), so all K levels come from \
         accepted drafts with nothing rejected or discarded, greedy or sampled; a perturbed draft is rejected somewhere.",
        controlled(misses as f64, control_rejects > 0),
        0.0,
    ))
}

fn early_exit_disabled_is_plain_decoding(device: &Device) -> Result<Certificate> {
    let mut differences = 0usize;
    let (mut probes, mut control_exits, mut runs) = (0usize, 0usize, 0usize);
    for seed in 0..4u64 {
        let (codec, target) = toy(seed, device)?;
        let decoder = Decoder::new(&codec, &target, device);
        for sampler in [CodeSampler::greedy(), CodeSampler::with_temperature(1.0)] {
            let plain_config = DecodeConfig {
                sampler,
                seed,
                ..DecodeConfig::default()
            };
            let budget = DecodeBudget::unlimited();
            let plain = decoder.decode(None, 2, &plain_config, &budget, None)?;
            let never = DecodeConfig {
                early_exit: Some(EarlyExit {
                    threshold: 1.5,
                    min_levels: 1,
                    temperature: None,
                }),
                ..plain_config.clone()
            };
            let out = decoder.decode(None, 2, &never, &budget, None)?;
            differences +=
                mismatches(&plain, &out) + usize::from(out.report.early_exit_level.is_some());
            probes += out.report.probes;
            let always = DecodeConfig {
                early_exit: Some(EarlyExit {
                    threshold: 0.0,
                    min_levels: 1,
                    temperature: None,
                }),
                ..plain_config
            };
            let control = decoder.decode(None, 2, &always, &budget, None)?;
            control_exits += usize::from(
                control.report.early_exit_level == Some(1) && control.report.levels_used == 1,
            );
            runs += 1;
        }
    }
    Ok(certificate(
        "early_exit_disabled_is_plain_decoding",
        "Early exit at threshold > 1 never fires and reproduces plain decoding exactly (codes and tokens), although \
         its probe runs after every level; at threshold 0 it always exits at the minimum level.",
        controlled(differences as f64, probes > 0 && control_exits == runs),
        0.0,
    ))
}

fn particles_one_is_plain_sampling(device: &Device) -> Result<Certificate> {
    let mut differences = 0usize;
    let (mut control_differs, mut resamples) = (false, 0usize);
    for seed in 0..6u64 {
        let (codec, target) = toy(seed, device)?;
        let decoder = Decoder::new(&codec, &target, device);
        let sampler = if seed % 2 == 0 {
            CodeSampler::with_temperature(1.0)
        } else {
            CodeSampler {
                temperature: 0.7,
                top_k: Some(3),
            }
        };
        let plain_config = DecodeConfig {
            sampler,
            seed,
            ..DecodeConfig::default()
        };
        let budget = DecodeBudget::unlimited();
        let plain = decoder.decode(
            Some(prompt(2, seed, device)),
            2,
            &plain_config,
            &budget,
            None,
        )?;
        let with = |count| DecodeConfig {
            particles: Some(Particles {
                count,
                tilt: 1.0,
                ess_threshold: 1.0,
            }),
            ..plain_config.clone()
        };
        let one = decoder.decode(Some(prompt(2, seed, device)), 2, &with(1), &budget, None)?;
        differences += mismatches(&plain, &one);
        // Three requested, one allowed: the budget's clamp is plain sampling too.
        let clamp = DecodeBudget {
            max_particles: 1,
            ..budget
        };
        let clamped = decoder.decode(Some(prompt(2, seed, device)), 2, &with(3), &clamp, None)?;
        differences += mismatches(&plain, &clamped) + clamped.report.particles.abs_diff(1);
        let three = decoder.decode(Some(prompt(2, seed, device)), 2, &with(3), &budget, None)?;
        control_differs |= mismatches(&plain, &three) > 0;
        resamples += three.report.resamples;
    }
    Ok(certificate(
        "particles_one_is_plain_sampling",
        "A single particle (requested, or clamped by the budget) is plain sampling with the same seed, bit for bit; \
         three particles resample and change the output.",
        controlled(differences as f64, control_differs && resamples > 0),
        0.0,
    ))
}

fn repair_disabled_is_identity(device: &Device) -> Result<Certificate> {
    let mut differences = 0usize;
    let (mut checks, mut repaired, mut control_differs) = (0usize, 0usize, false);
    for seed in 0..6u64 {
        let (codec, target) = toy(seed, device)?;
        let decoder = Decoder::new(&codec, &target, device);
        let plain_config = DecodeConfig {
            sampler: CodeSampler::with_temperature(1.0),
            seed,
            ..DecodeConfig::default()
        };
        let budget = DecodeBudget::unlimited();
        let plain = decoder.decode(None, 2, &plain_config, &budget, None)?;
        let repair = |guard| DecodeConfig {
            repair: Some(Repair {
                confidence_guard: guard,
                min_alternative_probability: 0.0,
            }),
            ..plain_config.clone()
        };
        // Guard 0 flags nothing; no repairs or no probes allowed does nothing.
        let guarded = decoder.decode(None, 2, &repair(0.0), &budget, None)?;
        checks += guarded.report.repair_checks;
        differences += mismatches(&plain, &guarded);
        let no_repairs = DecodeBudget {
            max_repairs: 0,
            ..budget
        };
        differences += mismatches(
            &plain,
            &decoder.decode(None, 2, &repair(2.0), &no_repairs, None)?,
        );
        let no_probes = DecodeBudget {
            max_probes: 0,
            ..budget
        };
        differences += mismatches(
            &plain,
            &decoder.decode(None, 2, &repair(2.0), &no_probes, None)?,
        );
        let control = decoder.decode(None, 2, &repair(2.0), &budget, None)?;
        repaired += control.report.repaired_positions;
        control_differs |= mismatches(&plain, &control) > 0;
    }
    Ok(certificate(
        "repair_disabled_is_identity",
        "Immune repair that flags nothing (guard 0), may not repair (max_repairs 0) or may not probe (max_probes 0) \
         leaves plain decoding bit for bit, although the guard-0 check runs; an unguarded repair rewrites codes.",
        controlled(differences as f64, checks > 0 && repaired > 0 && control_differs),
        0.0,
    ))
}

fn random_config(rng: &mut ChaCha8Rng, seed: u64) -> DecodeConfig {
    let levels = LENGTHS.len();
    let sampler = match rng.random_range(0..3) {
        0 => CodeSampler::greedy(),
        1 => CodeSampler::with_temperature(rng.random_range(0.5..1.5)),
        _ => CodeSampler {
            temperature: rng.random_range(0.5..1.5),
            top_k: Some(rng.random_range(1..6)),
        },
    };
    DecodeConfig {
        sampler,
        seed,
        early_exit: rng.random_bool(0.5).then(|| EarlyExit {
            threshold: rng.random_range(0.2..1.2),
            min_levels: rng.random_range(1..=levels),
            temperature: None,
        }),
        speculation: rng.random_bool(0.5).then(|| Speculation {
            draft_levels: rng.random_range(1..5),
        }),
        repair: rng.random_bool(0.5).then(|| Repair {
            confidence_guard: rng.random_range(0.0..2.0),
            min_alternative_probability: rng.random_range(0.0..0.5),
        }),
        particles: rng.random_bool(0.5).then(|| Particles {
            count: rng.random_range(1..5),
            tilt: rng.random_range(0.0..2.0),
            ess_threshold: rng.random_range(0.0..1.0),
        }),
        outline_cache: rng.random_bool(0.5).then(|| OutlineCacheUse {
            levels: rng.random_range(1..=levels),
            bypass_probability: rng.random_range(0.0..1.0),
            model_id: "toy".into(),
        }),
        // The budget certificate randomises the original strategies; the
        // newer ones are certified separately (their probes and calls are
        // not charged to DecodeBudget, so a random budget cannot apply).
        copy_bypass: None,
        energy_tilt: None,
        energy_mbr: None,
        latent_particles: None,
        jacobi: None,
        datastore: None,
        draft_knobs: None,
    }
}

fn random_budget(rng: &mut ChaCha8Rng) -> DecodeBudget {
    DecodeBudget {
        max_level_calls: rng.random_range(0..10),
        max_draft_calls: rng.random_range(0..6),
        max_repairs: rng.random_range(0..3),
        max_particles: rng.random_range(1..5),
        max_probes: rng.random_range(0..6),
    }
}

fn budget_is_never_exceeded(device: &Device) -> Result<Certificate> {
    let mut rng = ChaCha8Rng::seed_from_u64(2024);
    let (mut violations, mut binding, mut decodes) = (0usize, 0usize, 0usize);
    for seed in 0..48u64 {
        let codec = toy_codec(seed % 4, device)?;
        let target = toy_target(seed % 4, rng.random_bool(0.5), device)?;
        let draft = target.perturbed(0.8, seed);
        let config = random_config(&mut rng, seed);
        let budget = random_budget(&mut rng);
        let mut cache = OutlineCache::new(8)?;
        // Twice, so an outline cache can hit on the second pass.
        for _ in 0..2 {
            let counted_target = CountingModel::new(&target);
            let counted_draft = CountingModel::new(&draft);
            let decoder = Decoder::new(&codec, &counted_target, device).with_draft(&counted_draft);
            match decoder.decode(
                Some(prompt(2, seed, device)),
                2,
                &config,
                &budget,
                Some(&mut cache),
            ) {
                Ok(out) => {
                    decodes += 1;
                    violations += usize::from(budget.admits(&out.report).is_err())
                        + usize::from(counted_target.passes() > budget.max_level_calls)
                        + usize::from(counted_draft.passes() > budget.max_draft_calls);
                }
                // The one refusal a budget may cause: no target call at all
                // and nothing cached.
                Err(err) => {
                    violations += usize::from(
                        budget.max_level_calls > 0 || !err.to_string().contains("max_level_calls"),
                    );
                }
            }
        }
        // Control: the same config unbudgeted would have overspent.
        let mut fresh = OutlineCache::new(8)?;
        let unlimited = Decoder::new(&codec, &target, device)
            .with_draft(&draft)
            .decode(
                Some(prompt(2, seed, device)),
                2,
                &config,
                &DecodeBudget::unlimited(),
                Some(&mut fresh),
            )?;
        binding += usize::from(budget.admits(&unlimited.report).is_err());
    }
    Ok(certificate(
        "budget_is_never_exceeded",
        "Over 48 random configurations with every strategy randomly on (twice each, sharing an outline cache) and \
         random budgets, no decode spends more target calls, draft calls, repairs, particles or probes than its \
         budget — by its report and by independent counters — and the only refusal is a zero call budget; the same \
         configurations unbudgeted overspend at least 10 times.",
        controlled(violations as f64, binding >= 10 && decodes >= 48),
        0.0,
    ))
}

fn decode_report_counts_calls(device: &Device) -> Result<Certificate> {
    let (codec, plain_target) = toy(9, device)?;
    let batched_target = toy_target(9, true, device)?;
    let draft = plain_target.perturbed(0.8, 90);
    let sampled = DecodeConfig {
        sampler: CodeSampler::with_temperature(1.0),
        seed: 9,
        ..DecodeConfig::default()
    };
    let spec = DecodeConfig {
        speculation: Some(Speculation { draft_levels: 3 }),
        ..sampled.clone()
    };
    let everything = DecodeConfig {
        speculation: Some(Speculation { draft_levels: 2 }),
        early_exit: Some(EarlyExit {
            threshold: 0.9,
            min_levels: 2,
            temperature: None,
        }),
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
            model_id: "toy".into(),
        }),
        ..sampled.clone()
    };
    let cases: [(&ToyModel<B>, &DecodeConfig, usize); 4] = [
        (&plain_target, &sampled, 1),
        (&plain_target, &spec, 1),
        (&batched_target, &spec, 1),
        (&batched_target, &everything, 2),
    ];
    let mut discrepancy = 0usize;
    let mut levels_vs_passes = Vec::new();
    let mut cache = OutlineCache::new(4)?;
    for (target, config, repeats) in cases {
        for _ in 0..repeats {
            let counted_target = CountingModel::new(target);
            let counted_draft = CountingModel::new(&draft);
            let counted_codec = CountingCodec::new(&codec);
            let out = Decoder::new(&counted_codec, &counted_target, device)
                .with_draft(&counted_draft)
                .decode(
                    Some(prompt(2, 9, device)),
                    2,
                    config,
                    &DecodeBudget::unlimited(),
                    Some(&mut cache),
                )?;
            let r = &out.report;
            let (reconstructs, decodes, encodes) = counted_codec.counts();
            discrepancy += r.level_calls.abs_diff(counted_target.passes())
                + r.batched_calls
                    .abs_diff(counted_target.multi_level_passes())
                + r.level_evaluations.abs_diff(counted_target.levels())
                + r.draft_calls.abs_diff(counted_draft.passes())
                + r.reconstructs.abs_diff(reconstructs)
                + r.decodes.abs_diff(decodes)
                + r.encodes.abs_diff(encodes);
            levels_vs_passes.push((
                counted_target.levels(),
                counted_target.passes(),
                r.levels_used,
                r.cached_levels,
            ));
        }
    }
    // Controls: the non-batching target paid at least one pass per level
    // (speculation saved it nothing), and the batching one evaluated more
    // levels than it made passes — so counting levels instead of passes, or
    // the reverse, would show up as a discrepancy.
    let honest_unbatched = matches!(levels_vs_passes.get(1), Some(&(levels, passes, used, _)) if levels == passes && passes >= used);
    let batching_seen =
        matches!(levels_vs_passes.get(2), Some(&(levels, passes, _, _)) if levels > passes);
    let cache_seen = matches!(levels_vs_passes.get(4), Some(&(_, _, _, cached)) if cached == 1);
    Ok(certificate(
        "decode_report_counts_calls",
        "The decode report's target passes, batched passes, level evaluations, draft passes, reconstructs, decodes and \
         encodes equal independent counters wrapped around the models and codec — plain, speculative against a \
         non-batching target (one pass per level, no saving claimed), speculative against a batching one (fewer passes \
         than levels), and every strategy at once with a cache hit.",
        controlled(discrepancy as f64, honest_unbatched && batching_seen && cache_seen),
        0.0,
    ))
}

/// The levels at which the raw rule (every position of every row has top
/// probability at least `θ`) first holds after `min_levels`, recomputed on
/// the host from a plain full-depth decode: `(exit level or K, tokens)`.
fn raw_rule_reference(
    codec: &ToyCodec<B>,
    plain: &DecodeOutput,
    rows: usize,
    threshold: f64,
    min_levels: usize,
    device: &Device,
) -> Result<(usize, Vec<Vec<usize>>)> {
    let levels = plain.codes.len();
    let tensors = plain.code_tensors::<B>(device)?;
    let vocab = codec.vocab_size();
    let seq_len = codec.schedule().seq_len();
    for k in min_levels..=levels {
        let prefix = tensors
            .get(..k)
            .ok_or_else(|| anyhow!("{k} of {levels} levels"))?;
        let logits = codec.decode_logits(codec.reconstruct(prefix, rows)?)?;
        let values = host_floats(logits, [rows, seq_len, vocab], "reference logits")?;
        let tokens: Vec<usize> = values.chunks_exact(vocab).map(argmax).collect();
        let confident = values
            .chunks_exact(vocab)
            .map(|position| log_prob(position, argmax(position)).exp())
            .fold(f64::INFINITY, f64::min)
            >= threshold;
        if k == levels || confident {
            let rows_out = tokens.chunks(seq_len).map(<[usize]>::to_vec).collect();
            return Ok((k, rows_out));
        }
    }
    Err(anyhow!("min_levels {min_levels} is beyond {levels} levels"))
}

fn early_exit_temperature_off_is_the_raw_rule(device: &Device) -> Result<Certificate> {
    let mut mismatched = 0usize;
    let (mut early, mut full, mut runs, mut temperature_moved) = (0usize, 0usize, 0usize, 0usize);
    let rows = 2;
    for seed in 0..4u64 {
        let (codec, target) = toy(seed, device)?;
        let decoder = Decoder::new(&codec, &target, device);
        for sampler in [CodeSampler::greedy(), CodeSampler::with_temperature(1.0)] {
            let plain_config = DecodeConfig {
                sampler,
                seed,
                ..DecodeConfig::default()
            };
            let budget = DecodeBudget::unlimited();
            let plain = decoder.decode(None, rows, &plain_config, &budget, None)?;
            let levels = plain.codes.len();
            for min_levels in [1usize, 2] {
                for step in 0..=20u32 {
                    let threshold = f64::from(step) / 20.0;
                    let exit = EarlyExit {
                        threshold,
                        min_levels,
                        temperature: None,
                    };
                    let off = decoder.decode(
                        None,
                        rows,
                        &DecodeConfig {
                            early_exit: Some(exit),
                            ..plain_config.clone()
                        },
                        &budget,
                        None,
                    )?;
                    let (level, tokens) =
                        raw_rule_reference(&codec, &plain, rows, threshold, min_levels, device)?;
                    let realised = off.report.early_exit_level.unwrap_or(levels);
                    mismatched += usize::from(realised != level)
                        + mismatched_rows(&off.tokens, &tokens)
                        + plain
                            .codes
                            .get(..level)
                            .map_or(1, |prefix| usize::from(prefix != off.codes.as_slice()));
                    if level < levels {
                        early += 1;
                    } else {
                        full += 1;
                    }
                    runs += 1;
                    let sharpened = decoder.decode(
                        None,
                        rows,
                        &DecodeConfig {
                            early_exit: Some(EarlyExit {
                                temperature: Some(0.3),
                                ..exit
                            }),
                            ..plain_config.clone()
                        },
                        &budget,
                        None,
                    )?;
                    temperature_moved += usize::from(
                        sharpened.report.early_exit_level != off.report.early_exit_level,
                    );
                }
            }
        }
    }
    Ok(certificate(
        "early_exit_temperature_off_is_the_raw_rule",
        "With temperature None (the default) early exit is the raw rule bit for bit: over 336 decodes (4 toy models, \
         greedy and sampled, min_levels 1 and 2, 21 thresholds in [0, 1]) the exit level, the emitted codes and the \
         tokens equal a host recomputation that stops at the first level whose least top probability reaches the \
         threshold; the threshold sweep both exits early and runs to full depth, and temperature 0.3 moves the exit \
         somewhere (the option is not inert).",
        controlled(
            mismatched as f64,
            runs == 336 && early > 0 && full > 0 && temperature_moved > 0,
        ),
        0.0,
    ))
}

/// Learn-then-Test's finite-sample guarantee, by simulation on a known risk
/// curve: grid point `g` has true risk `RISKS[g]`, and calibration window
/// `j` loses `1{u_j < RISKS[g]}` for a shared `u_j ~ U(0, 1)` (nested
/// losses, so empirical risk is monotone along the grid and the
/// empirical-crossing rule is as favourable as it can be).
fn ltt_threshold_controls_the_risk() -> Result<Certificate> {
    const DRAWS: usize = 2000;
    const WINDOWS: usize = 400;
    const RISKS: [f64; 12] = [
        0.0, 0.002, 0.005, 0.01, 0.02, 0.03, 0.04, 0.047, 0.053, 0.06, 0.08, 0.12,
    ];
    let (epsilon, delta) = (0.05, 0.1);
    let grid: Vec<f64> = (0..RISKS.len())
        .map(|g| 1.0 - g as f64 / RISKS.len() as f64)
        .collect();
    let mut rng = ChaCha8Rng::seed_from_u64(20_261_120);
    let (mut ltt_violations, mut crossing_violations, mut ltt_exits) = (0usize, 0usize, 0usize);
    let violates = |g: Option<usize>| g.and_then(|g| RISKS.get(g)).is_some_and(|&r| r > epsilon);
    for _ in 0..DRAWS {
        let u: Vec<f64> = (0..WINDOWS).map(|_| rng.random::<f64>()).collect();
        let losses: Vec<Vec<f64>> = RISKS
            .iter()
            .map(|&r| u.iter().map(|&x| f64::from(u8::from(x < r))).collect())
            .collect();
        let found = ltt_threshold(&losses, &grid, epsilon, delta)?;
        ltt_exits += usize::from(found.threshold.is_some());
        ltt_violations += usize::from(violates(found.rejected.checked_sub(1)));
        let crossing = found
            .empirical_risk
            .iter()
            .take_while(|&&r| r <= epsilon)
            .count();
        crossing_violations += usize::from(violates(crossing.checked_sub(1)));
    }
    let slack = 3.0 * (delta * (1.0 - delta) / DRAWS as f64).sqrt();
    let bound = delta + slack;
    let ltt_rate = ltt_violations as f64 / DRAWS as f64;
    let crossing_rate = crossing_violations as f64 / DRAWS as f64;
    Ok(certificate(
        "ltt_threshold_controls_the_risk",
        "Learn-then-Test (Hoeffding-Bentkus p-values, fixed-sequence testing) satisfies its finite-sample bound \
         P(R(theta_hat) > eps) <= delta: over 2000 calibration draws of n = 400 windows on a known risk curve \
         (eps = 0.05, delta = 0.1) the chosen threshold's true risk exceeds eps in at most delta + 3 binomial SE \
         (0.12) of draws, while certifying an exit in most of them; the control that takes the empirical-risk \
         crossing without a test exceeds that bound.",
        controlled(
            (ltt_rate - bound).max(0.0),
            crossing_rate > bound && ltt_exits > DRAWS / 2,
        ),
        0.0,
    ))
}

/// Host rows of a toy codec's encoding of seeded random tokens:
/// `(sequences[row][level], code tensors by level)`.
fn encoded_corpus(
    codec: &ToyCodec<B>,
    rows: usize,
    seed: u64,
    device: &Device,
) -> Result<EncodedCorpus> {
    let vocab = codec.vocab_size();
    let seq_len = codec.schedule().seq_len();
    let tokens: Vec<i64> = (0..rows * seq_len)
        .map(|i| ((i as u64 * 5 + seed * 7) % vocab as u64) as i64)
        .collect();
    let tensor = Tensor::<B, 1, Int>::from_ints(tokens.as_slice(), device).reshape([rows, seq_len]);
    let encoded = codec.encode(tensor)?;
    let mut sequences = vec![vec![Vec::new(); encoded.codes.len()]; rows];
    for (level, codes) in encoded.codes.iter().enumerate() {
        let len = codes.dims().get(1).copied().unwrap_or(0);
        let flat: Vec<i64> = codes
            .clone()
            .into_data()
            .convert::<i64>()
            .iter::<i64>()
            .collect();
        for (row, sequence) in sequences.iter_mut().enumerate() {
            let slice = flat
                .get(row * len..(row + 1) * len)
                .ok_or_else(|| anyhow!("encoded row {row} is missing"))?;
            let host: Vec<usize> = slice.iter().map(|&v| v as usize).collect();
            if let Some(slot) = sequence.get_mut(level) {
                *slot = host;
            }
        }
    }
    Ok((sequences, encoded.codes))
}

fn code_pool_draft_argmax_is_the_majority_child() -> Result<Certificate> {
    // Fixture A: coarse code 2 at level 0 has majority child 3 at level 1.
    let mut a = Vec::new();
    for _ in 0..3 {
        a.push(vec![vec![2], vec![3, 3], vec![0, 1, 2, 3]]);
    }
    a.push(vec![vec![1], vec![0, 2], vec![3, 3, 3, 3]]);
    // Fixture B: the same coarse code's majority child is 0 instead.
    let mut b = Vec::new();
    for _ in 0..3 {
        b.push(vec![vec![2], vec![0, 0], vec![1, 1, 1, 1]]);
    }
    b.push(vec![vec![1], vec![3, 3], vec![0, 0, 0, 0]]);
    let pool_a = CodePool::build(&a, &[1, 2, 4], 4, 0.5)?;
    let pool_b = CodePool::build(&b, &[1, 2, 4], 4, 0.5)?;
    let mut wrong = 0usize;
    wrong += usize::from(pool_a.argmax_child(1, 2)? != 3);
    wrong += usize::from(pool_a.argmax_child(1, 1)? != 0);
    wrong += usize::from(pool_b.argmax_child(1, 2)? != 0);
    let dist = pool_a.draft_distribution(1, 2)?;
    let sums = (dist.iter().sum::<f64>() - 1.0).abs() > 1e-12;
    wrong += usize::from(sums || dist.iter().any(|&p| p <= 0.0));
    let control = pool_a.argmax_child(1, 2)? != pool_b.argmax_child(1, 2)?;
    Ok(certificate(
        "code_pool_draft_argmax_is_the_majority_child",
        "The code pool's draft argmax is the majority child code of the fixture histogram at every queried \
         (level, coarse code), its smoothed distribution sums to 1 with all-positive mass, and a second \
         fixture whose majority child differs drafts that child instead (the histogram, not a constant, \
         drives the draft).",
        controlled(wrong as f64, control),
        0.0,
    ))
}

fn pool_and_datastore_speculation_equals_plain_greedy(device: &Device) -> Result<Certificate> {
    let mut differences = 0usize;
    let (mut pool_calls, mut datastore_calls, mut rejected) = (0usize, 0usize, 0usize);
    for seed in 0..3u64 {
        let (codec, target) = toy(seed, device)?;
        let (sequences, code_tensors) = encoded_corpus(&codec, 5, seed + 40, device)?;
        let lengths = LENGTHS.to_vec();
        let codebook = codec.codebook_size();
        let pool = CodePool::build(&sequences, &lengths, codebook, 0.5)?;
        let pool_draft =
            PoolDraft::<B>::from_codec(pool, &codec as &dyn SoftConceptCodec<B>, device)?;
        // Datastore entries from the same corpus: pooled coarse ẑ per
        // window, the true fine code as the value.
        let dim = codec.latent_dim();
        let seq_len = codec.schedule().seq_len();
        let mut stores: Vec<Option<LevelDatastore>> = Vec::new();
        for level in 0..lengths.len() {
            if level == 0 {
                stores.push(None);
                continue;
            }
            let zhat = codec.reconstruct(&code_tensors[..level], 5)?;
            let host: Vec<f32> = zhat.into_data().convert::<f32>().iter::<f32>().collect();
            let len = lengths.get(level).copied().unwrap_or(0);
            let mut entries: Vec<(Vec<f32>, usize)> = Vec::new();
            for (row, sequence) in sequences.iter().enumerate() {
                let true_codes = sequence
                    .get(level)
                    .ok_or_else(|| anyhow!("corpus sequence has no level {level}"))?;
                for position in 0..len {
                    let span = segment_span(position, len, seq_len);
                    let mut pooled = vec![0.0f32; dim];
                    for pos in span.clone() {
                        let base = (row * seq_len + pos) * dim;
                        let slice = host
                            .get(base..base + dim)
                            .ok_or_else(|| anyhow!("corpus window is missing"))?;
                        for (slot, &v) in pooled.iter_mut().zip(slice) {
                            *slot += v;
                        }
                    }
                    let count = span.len().max(1) as f32;
                    for slot in &mut pooled {
                        *slot /= count;
                    }
                    let code = true_codes
                        .get(position)
                        .copied()
                        .ok_or_else(|| anyhow!("true code is missing"))?;
                    entries.push((pooled, code));
                }
            }
            stores.push(Some(LevelDatastore::build(
                &entries,
                dim,
                DEFAULT_PROJECTION_DIM,
                codebook,
                level,
                700 + level as u64,
            )?));
        }
        let datastore_draft =
            DatastoreDraft::<B>::new(stores, lengths.clone(), codebook, 4, 1.0, device)?;
        let budget = DecodeBudget::unlimited();
        let plain_config = DecodeConfig {
            seed,
            ..DecodeConfig::default()
        };
        let plain = Decoder::new(&codec, &target, device).decode(
            Some(prompt(2, seed, device)),
            2,
            &plain_config,
            &budget,
            None,
        )?;
        let pool_config = DecodeConfig {
            speculation: Some(Speculation { draft_levels: 3 }),
            ..plain_config.clone()
        };
        let pooled = Decoder::new(&codec, &target, device)
            .with_draft(&pool_draft)
            .decode(
                Some(prompt(2, seed, device)),
                2,
                &pool_config,
                &budget,
                None,
            )?;
        differences += mismatches(&plain, &pooled);
        pool_calls += pooled.report.draft_calls;
        rejected += pooled.report.rejected_draft_codes;
        let datastore_config = DecodeConfig {
            datastore: Some(DatastoreUse { draft_levels: 3 }),
            ..plain_config
        };
        let stored = Decoder::new(&codec, &target, device)
            .with_draft(&datastore_draft)
            .decode(
                Some(prompt(2, seed, device)),
                2,
                &datastore_config,
                &budget,
                None,
            )?;
        differences += mismatches(&plain, &stored);
        datastore_calls += stored.report.datastore_calls;
        rejected += stored.report.rejected_draft_codes;
    }
    Ok(certificate(
        "pool_and_datastore_speculation_equals_plain_greedy",
        "Speculation with the code-pool draft and with the JL-keyed datastore draft emits plain greedy \
         target codes and tokens bit for bit (the drafts only propose; verification decides), the pool \
         and datastore were actually called, and some drafted code was rejected and resampled — so the \
         identity is not the drafts being inert.",
        controlled(
            differences as f64,
            pool_calls > 0 && datastore_calls > 0 && rejected > 0,
        ),
        0.0,
    ))
}

fn datastore_nearest_neighbours_are_the_fixture_neighbours() -> Result<Certificate> {
    let store = LevelDatastore::build_with_projection(
        &[
            (vec![0.0, 0.0], 1),
            (vec![0.1, 0.0], 2),
            (vec![5.0, 5.0], 3),
            (vec![0.0, 0.2], 2),
        ],
        vec![1.0, 0.0, 0.0, 1.0],
        2,
        2,
        4,
        1,
    )?;
    let mut wrong = 0usize;
    let near = store.knn(&[0.05, 0.0], 2)?;
    wrong += usize::from(near.first().map(|n| n.index) != Some(0));
    wrong += usize::from(near.get(1).map(|n| n.index) != Some(1));
    let far = store.knn(&[4.9, 5.1], 1)?;
    wrong += usize::from(far.first().map(|n| n.code) != Some(3));
    let dist = store.knn_distribution(&[0.05, 0.0], 2, 1.0)?;
    // The two near neighbours carry codes 1 and 2; the far code has none.
    wrong += usize::from(dist.get(3).copied().unwrap_or(1.0) != 0.0);
    let control = matches!(far.first().map(|n| n.code), Some(3));
    Ok(certificate(
        "datastore_nearest_neighbours_are_the_fixture_neighbours",
        "Brute-force retrieval over the projected keys returns the fixture's exact nearest neighbours \
         (indices and codes) for a near query and the far entry for a far one, and p_kNN puts no mass \
         on codes no neighbour carries.",
        controlled(wrong as f64, control),
        0.0,
    ))
}

fn copy_bypass_theta_zero_is_plain_decoding(device: &Device) -> Result<Certificate> {
    let mut differences = 0usize;
    let mut hits = 0usize;
    // The first fixture's last two codes [3, 9] occurred nowhere earlier,
    // so there is no induction candidate; the second fixture's [1, 2] was
    // followed by 3 at its first occurrence, so the candidate is 3.
    let fixture_wrong = usize::from(copy_candidate(&[1, 2, 3, 1, 2, 3, 9], 2).is_some())
        + usize::from(copy_candidate(&[1, 2, 3, 1, 2], 2) != Some(3));
    for seed in 0..4u64 {
        let (codec, target) = toy(seed, device)?;
        let decoder = Decoder::new(&codec, &target, device);
        let base = DecodeConfig {
            sampler: CodeSampler::with_temperature(1.0),
            seed,
            ..DecodeConfig::default()
        };
        let budget = DecodeBudget::unlimited();
        let plain = decoder.decode(None, 2, &base, &budget, None)?;
        let zero = DecodeConfig {
            copy_bypass: Some(CopyBypass { n: 2, theta: 0.0 }),
            ..base.clone()
        };
        let out = decoder.decode(None, 2, &zero, &budget, None)?;
        differences += mismatches(&plain, &out) + out.report.copy_hits;
        let one = DecodeConfig {
            copy_bypass: Some(CopyBypass { n: 2, theta: 1.0 }),
            ..base
        };
        let blended = decoder.decode(None, 2, &one, &budget, None)?;
        hits += blended.report.copy_hits;
    }
    Ok(certificate(
        "copy_bypass_theta_zero_is_plain_decoding",
        "With theta 0 the induction copy bypass is plain decoding bit for bit at the same seed (and counts \
         no hits); the copy candidate of a repeated-span fixture is its continuation, and at theta 1 the \
         bypass blends somewhere, so the mechanism is not inert.",
        controlled(differences as f64 + fixture_wrong as f64, hits > 0),
        0.0,
    ))
}

fn energy_zero_tilt_is_plain_and_tilt_and_mbr_move_picks(device: &Device) -> Result<Certificate> {
    let mut differences = 0usize;
    let (mut probes, mut tilt_moved, mut mbr_moved) = (0usize, 0usize, 0usize);
    for seed in 0..6u64 {
        let (codec, target) = toy(seed, device)?;
        let decoder = Decoder::new(&codec, &target, device);
        let base = DecodeConfig {
            sampler: CodeSampler::with_temperature(1.0),
            seed,
            particles: Some(Particles {
                count: 3,
                tilt: 1.0,
                ess_threshold: 1.0,
            }),
            ..DecodeConfig::default()
        };
        let budget = DecodeBudget::unlimited();
        let plain = decoder.decode(None, 2, &base, &budget, None)?;
        let zero = DecodeConfig {
            energy_tilt: Some(EnergyTilt { beta: 0.0 }),
            ..base.clone()
        };
        let out = decoder.decode(None, 2, &zero, &budget, None)?;
        differences += mismatches(&plain, &out);
        probes += out.report.energy_probes;
        let tilted = DecodeConfig {
            energy_tilt: Some(EnergyTilt { beta: 8.0 }),
            ..base.clone()
        };
        let out = decoder.decode(None, 2, &tilted, &budget, None)?;
        tilt_moved += usize::from(mismatches(&plain, &out) > 0);
        let mbr = DecodeConfig {
            energy_mbr: Some(0.0),
            ..base
        };
        let out = decoder.decode(None, 2, &mbr, &budget, None)?;
        mbr_moved += usize::from(mismatches(&plain, &out) > 0);
    }
    Ok(certificate(
        "energy_zero_tilt_is_plain_and_tilt_and_mbr_move_picks",
        "An energy tilt of beta 0 (probes counted, no weight moved) reproduces plain particle decoding bit \
         for bit; a strong tilt changes resample picks and an energy-MBR final pick (lambda 0: lowest \
         total energy) changes the emitted sequence, each somewhere over six seeds — the probed energy \
         moves decisions exactly when it is switched on.",
        controlled(
            differences as f64,
            probes > 0 && tilt_moved > 0 && mbr_moved > 0,
        ),
        0.0,
    ))
}

fn latent_single_zero_preview_is_plain_decoding(device: &Device) -> Result<Certificate> {
    let mut differences = 0usize;
    let (mut previews, mut moved) = (0usize, 0usize);
    for seed in 0..4u64 {
        let (codec, target) = toy(seed, device)?;
        let decoder = Decoder::new(&codec, &target, device);
        for sampler in [CodeSampler::greedy(), CodeSampler::with_temperature(1.0)] {
            let base = DecodeConfig {
                sampler,
                seed,
                ..DecodeConfig::default()
            };
            let budget = DecodeBudget::unlimited();
            let plain = decoder.decode(None, 2, &base, &budget, None)?;
            let one = DecodeConfig {
                latent_particles: Some(LatentParticles {
                    previews: 1,
                    sigma: 0.0,
                }),
                ..base.clone()
            };
            let out = decoder.decode(None, 2, &one, &budget, None)?;
            differences += mismatches(&plain, &out);
            previews += out.report.latent_previews;
            let many = DecodeConfig {
                latent_particles: Some(LatentParticles {
                    previews: 4,
                    sigma: 1.0,
                }),
                ..base
            };
            let out = decoder.decode(None, 2, &many, &budget, None)?;
            moved += usize::from(mismatches(&plain, &out) > 0);
        }
    }
    Ok(certificate(
        "latent_single_zero_preview_is_plain_decoding",
        "One latent preview at sigma 0 reproduces plain decoding bit for bit (greedy and sampled, same \
         seed): the zero perturbation previews plain logits and a single preview is never resampled away. \
         Four perturbed previews change the outcome somewhere, so the preview path is not inert.",
        controlled(differences as f64, previews > 0 && moved > 0),
        0.0,
    ))
}

fn jacobi_reaches_sequential_greedy_within_k_iterations(device: &Device) -> Result<Certificate> {
    let mut residual = 0usize;
    let mut rounds_seen = 0usize;
    let mut refused = false;
    for seed in 0..4u64 {
        let (codec, plain_target) = toy(seed, device)?;
        let batched = toy_target(seed, true, device)?;
        let budget = DecodeBudget::unlimited();
        let plain = Decoder::new(&codec, &plain_target, device).decode(
            Some(prompt(2, seed, device)),
            2,
            &DecodeConfig {
                seed,
                ..DecodeConfig::default()
            },
            &budget,
            None,
        )?;
        let config = DecodeConfig {
            jacobi: Some(JacobiDecode {}),
            seed,
            ..DecodeConfig::default()
        };
        let out = Decoder::new(&codec, &batched, device).decode(
            Some(prompt(2, seed, device)),
            2,
            &config,
            &budget,
            None,
        )?;
        residual += mismatches(&plain, &out);
        residual += out.report.jacobi_iterations.saturating_sub(LENGTHS.len());
        rounds_seen += out.report.jacobi_iterations;
        refused |= Decoder::new(&codec, &plain_target, device)
            .decode(Some(prompt(1, seed, device)), 1, &config, &budget, None)
            .is_err();
    }
    Ok(certificate(
        "jacobi_reaches_sequential_greedy_within_k_iterations",
        "Jacobi decoding on a batching target emits sequential greedy codes and tokens bit for bit, in at \
         most K rounds (round r fixes the first r levels, by induction), and the same configuration \
         against a non-batching target is refused.",
        controlled(residual as f64, rounds_seen > 0 && refused),
        0.0,
    ))
}

fn draft_knobs_identity_is_inert_and_spsa_preserves_acceptance(
    device: &Device,
) -> Result<Certificate> {
    let mut differences = 0usize;
    let (mut accepted_before, mut control_bad) = (0.0f64, false);
    for seed in 0..3u64 {
        let (codec, target) = toy(seed, device)?;
        let draft = target.perturbed(0.8, seed + 80);
        let base = DecodeConfig {
            sampler: CodeSampler::with_temperature(1.0),
            seed,
            speculation: Some(Speculation { draft_levels: 2 }),
            ..DecodeConfig::default()
        };
        let budget = DecodeBudget::unlimited();
        let plain = Decoder::new(&codec, &target, device)
            .with_draft(&draft)
            .decode(None, 2, &base, &budget, None)?;
        let codebook = codec.codebook_size();
        let identity = DraftKnobs::identity(LENGTHS.len(), codebook);
        let with = DecodeConfig {
            draft_knobs: Some(identity.clone()),
            ..base.clone()
        };
        let out = Decoder::new(&codec, &target, device)
            .with_draft(&draft)
            .decode(None, 2, &with, &budget, None)?;
        differences += mismatches(&plain, &out);
        if seed == 0 {
            let zeros = codec.reconstruct(&[], 2)?;
            let calibration: Vec<super::DraftCalibration<B>> = (0..LENGTHS.len())
                .map(|level| (level, zeros.clone(), None))
                .collect();
            let before = expected_acceptance(&target, &draft, &calibration, &identity)?;
            accepted_before = before;
            let tuned = spsa_tune_draft(
                &target,
                &draft,
                &calibration,
                identity,
                SpsaTuning {
                    steps: 12,
                    seed: 7,
                    step_size: 0.5,
                    perturbation: 0.25,
                },
            )?;
            let after = expected_acceptance(&target, &draft, &calibration, &tuned)?;
            differences += usize::from(after < before - 1e-12);
            let bad = DraftKnobs {
                temperature: vec![1.0; LENGTHS.len()],
                bias: vec![vec![0.0; 1]; LENGTHS.len()],
            };
            control_bad = spsa_tune_draft(
                &target,
                &draft,
                &calibration,
                bad,
                SpsaTuning {
                    steps: 2,
                    seed: 1,
                    step_size: 0.5,
                    perturbation: 0.25,
                },
            )
            .is_err();
        }
    }
    Ok(certificate(
        "draft_knobs_identity_is_inert_and_spsa_preserves_acceptance",
        "Identity draft knobs (temperature 1, bias 0) reproduce knob-free speculative decoding bit for bit; \
         SPSA tuning returns the best knobs it evaluated, so its measured expected acceptance on the \
         calibration items is never below the starting knobs', and mis-shaped knobs are refused.",
        controlled(
            differences as f64,
            accepted_before < 0.999 && control_bad,
        ),
        0.0,
    ))
}
