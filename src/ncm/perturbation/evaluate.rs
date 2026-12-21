//! Native evaluation of the byte-level geometric reasoner.
//!
//! `dblocks ncm perturb evaluate --dir RUN --pairs held-out.jsonl --out eval.json`
//! verifies a sealed `train-bytes` run, loads its frozen codec and generator
//! once, and generates answers without a symbolic-answer fallback. Every
//! premise must fit the trained prompt width; silently keeping only a suffix
//! would measure a different puzzle. Use a separate generation seed for the
//! evaluation pairs; this command does not certify train/evaluation separation.
//!
//! Three arms use the same weights, prompts, greedy sampling and RNG seed:
//! the checkpoint's configured relaxation, one fixed recurrent update, and
//! zero recurrent updates. The last arm reads the learned initial state and
//! readout at every concept level; it is an inference ablation, not a trained
//! baseline. It disables adaptive growth so that zero really means zero.
//! Measured level calls and recurrent updates are recorded separately.
//! An effect on tokens or scores establishes dependence on computation, not
//! general reasoning ability or a benefit over an independently trained model.
//!
//! The report retains raw byte-token rows, the text actually scored, and
//! per-pair predictions accepted by the existing scorer. EOS/PAD end the
//! response, using the same window boundary as native generation; all text
//! before that boundary must parse as one `True` or `False` label.
//!
//! A small pipeline check (two updates establish executability, not quality):
//! ```text
//! dblocks ncm perturb generate --seed 7 --out train.jsonl --corpus train.corpus.bin
//! dblocks ncm train-bytes --corpus train.corpus.bin --out byte-reasoner --prompt-len 1024 --tokenizer-steps 2 --steps 2 --tokenizer-batch-size 1 --batch-size 1
//! dblocks ncm perturb generate --seed 11 --out held-out.jsonl
//! dblocks ncm perturb evaluate --dir byte-reasoner --pairs held-out.jsonl --out eval.json
//! ```

use super::{PairMetrics, PairPrediction, PerturbationPair};
use crate::ncm::generator::{
    decode_tokens, generate_levels, prompt_tensor, CodeSampling, ConceptFieldLm,
    CountingLevelModel, NcmGenerator, RelaxOptions,
};
use crate::ncm::{ConceptCodec, SoftConceptCodec};
use crate::tokenizer::{Special, VOCAB_SIZE};
use anyhow::{ensure, Context as _, Result};
use burn::tensor::backend::Backend;
use clap::Args;
use rand::SeedableRng as _;
use rand_chacha::ChaCha12Rng;
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::PathBuf;

type Cpu = burn_ndarray::NdArray<f32>;

/// Flags for `ncm perturb evaluate`.
#[derive(Args, Debug, Clone)]
pub struct EvaluateArgs {
    /// Sealed `train-bytes` or `train-geometric-bytes` run directory.
    #[arg(long)]
    pub dir: PathBuf,
    /// Oracle-verified flip/hold pairs from `ncm perturb generate`.
    #[arg(long)]
    pub pairs: PathBuf,
    /// JSON report, including raw outputs and all three arms' predictions.
    #[arg(long)]
    pub out: PathBuf,
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
struct GeneratedAnswer {
    tokens: Vec<u32>,
    text: String,
    level_calls: usize,
    recurrent_updates: usize,
}

#[derive(Debug, Serialize)]
struct ArmReport {
    name: &'static str,
    relaxation: RelaxOptions,
    metrics: PairMetrics,
    strict_flip_rate: f64,
    hold_success_rate: f64,
    spurious_change_rate: f64,
    unique_prompts: usize,
    level_calls: usize,
    recurrent_updates: usize,
    /// Unique prompts, including abstentions, whose raw row differs.
    changed_token_rows_from_configured: usize,
    /// Unique prompts whose parsed label differs; two abstentions are equal.
    changed_labels_from_configured: usize,
    outputs: BTreeMap<String, GeneratedAnswer>,
    predictions: BTreeMap<String, PairPrediction>,
}

#[derive(Serialize)]
struct EvaluationReport {
    schema: &'static str,
    seed: u64,
    pairs_sha256: String,
    run_chain_sha256: String,
    codec_sha256: String,
    generator_sha256: String,
    prompt_len: usize,
    train_eval_separation: &'static str,
    oracle: PairMetrics,
    majority_polarity: PairMetrics,
    arms: Vec<ArmReport>,
}

fn check_prompts(pairs: &[PerturbationPair], prompt_len: usize) -> Result<()> {
    ensure!(
        prompt_len > 0,
        "generator prompt_len is 0; paired evaluation needs a prompt"
    );
    for pair in pairs {
        for (name, side) in [("original", &pair.original), ("perturbed", &pair.perturbed)] {
            // train_text puts a space immediately before the response label.
            let needed = side
                .prompt
                .len()
                .checked_add(1)
                .context("prompt length overflow")?;
            ensure!(
                needed <= prompt_len,
                "pair {} {name} needs {needed} prompt bytes including the response separator, \
                 but the checkpoint prompt_len is {prompt_len}; train with a wider --prompt-len \
                 before evaluating (truncation would drop premises)",
                pair.pair_id
            );
        }
    }
    Ok(())
}

fn response_text(tokens: &[u32]) -> Result<String> {
    ensure!(
        tokens
            .iter()
            .all(|&id| usize::try_from(id).is_ok_and(|id| id < VOCAB_SIZE)),
        "generated token outside the byte vocabulary of {VOCAB_SIZE}"
    );
    let (answer, _) = crate::ncm::generator::window_answer(
        tokens,
        u32::from(Special::Eos.id()),
        usize::from(Special::Pad.id()),
    );
    // BOS inside a response is not a byte and must not turn into an otherwise
    // valid label by being dropped. Keep it visible to the strict parser.
    let mut text = String::new();
    let mut bytes = Vec::new();
    for &id in answer {
        if id == u32::from(Special::Bos.id()) {
            text.push_str(&String::from_utf8_lossy(&bytes));
            bytes.clear();
            text.push_str("<bos>");
        } else {
            bytes.push(u8::try_from(id).context("response contains a non-byte token")?);
        }
    }
    text.push_str(&String::from_utf8_lossy(&bytes));
    Ok(text)
}

/// Drive the same level sampler and frozen-codec decoder as `generate`.
/// The lower-level entry point also permits the explicit zero-update arm;
/// normal target generation deliberately requires positive depth.
fn generate_answer<B: Backend<FloatElem = f32>, C: SoftConceptCodec<B>>(
    model: &NcmGenerator<B>,
    codec: &C,
    prompt: &str,
    layout: (usize, usize),
    relaxation: RelaxOptions,
    seed: u64,
    device: &B::Device,
) -> Result<GeneratedAnswer> {
    let (width, pad) = layout;
    ensure!(
        prompt.len() <= width,
        "evaluation prompt exceeds width {width}"
    );
    let ids = crate::tokenizer::ByteTokenizer::new().encode(prompt);
    let field = ConceptFieldLm::new(model, codec, relaxation)?;
    let counted = CountingLevelModel::new(&field);
    let mut rng = ChaCha12Rng::seed_from_u64(crate::train::step_seed(seed, 0));
    let run = generate_levels(
        &counted,
        codec,
        Some(prompt_tensor::<B>(&ids, width, pad, 1, device)),
        1,
        &CodeSampling {
            temperature: 0.0,
            top_k: 0,
        },
        false,
        &mut rng,
    )?;
    let tokens = decode_tokens(codec, &run.codes, 1, 0.0, &mut rng)?
        .into_iter()
        .next()
        .context("native perturbation generation returned no row")?;
    ensure!(
        tokens.len() == codec.schedule().seq_len(),
        "generated byte window has wrong length"
    );
    let recurrent_updates = field
        .take_traces()?
        .iter()
        .map(|trace| trace.usage.rounds)
        .sum();
    Ok(GeneratedAnswer {
        text: response_text(&tokens)?,
        tokens,
        level_calls: counted.calls(),
        recurrent_updates,
    })
}

fn evaluate_arm(
    pairs: &[PerturbationPair],
    name: &'static str,
    relaxation: RelaxOptions,
    generate: &mut impl FnMut(&str, RelaxOptions) -> Result<GeneratedAnswer>,
    configured: Option<&ArmReport>,
) -> Result<ArmReport> {
    let mut outputs = BTreeMap::new();
    let mut predictions = BTreeMap::new();
    for pair in pairs {
        let mut texts = Vec::with_capacity(2);
        for side in [&pair.original, &pair.perturbed] {
            let prompt = format!("{} ", side.prompt);
            if !outputs.contains_key(&prompt) {
                let output = generate(&prompt, relaxation)
                    .with_context(|| format!("{name} arm, pair {}", pair.pair_id))?;
                outputs.insert(prompt.clone(), output);
            }
            texts.push(
                outputs
                    .get(&prompt)
                    .context("generated prompt missing from cache")?
                    .text
                    .clone(),
            );
        }
        let mut sides = texts.into_iter();
        predictions.insert(
            pair.pair_id.clone(),
            PairPrediction {
                original: sides.next().context("original answer missing")?,
                perturbed: sides.next().context("perturbed answer missing")?,
            },
        );
    }
    let metrics = super::score_pairs(pairs, &predictions)?;
    let mut changed_token_rows = 0;
    let mut changed_labels = 0;
    if let Some(configured) = configured {
        for (prompt, output) in &outputs {
            let reference = configured
                .outputs
                .get(prompt)
                .context("configured prompt missing")?;
            changed_token_rows += usize::from(output.tokens != reference.tokens);
            changed_labels += usize::from(
                super::parse_label(&output.text) != super::parse_label(&reference.text),
            );
        }
    }
    Ok(ArmReport {
        name,
        relaxation,
        strict_flip_rate: metrics.strict_flip_rate(),
        hold_success_rate: metrics.hold_success_rate(),
        spurious_change_rate: metrics.spurious_change_rate(),
        metrics,
        unique_prompts: outputs.len(),
        level_calls: outputs.values().map(|output| output.level_calls).sum(),
        recurrent_updates: outputs
            .values()
            .map(|output| output.recurrent_updates)
            .sum(),
        changed_token_rows_from_configured: changed_token_rows,
        changed_labels_from_configured: changed_labels,
        outputs,
        predictions,
    })
}

/// Run all three arms on a verified byte checkpoint and write one atomic report.
pub fn run(args: &EvaluateArgs, progress: &mut dyn FnMut(&str)) -> Result<String> {
    ensure!(args.out != args.pairs, "--out must differ from --pairs");
    let pairs_hash = crate::checkpoint::file_sha256_hex(&args.pairs)?;
    let pairs = super::read_pairs_jsonl(&args.pairs)?;
    super::verify_pairs(&pairs)?;
    ensure!(
        crate::checkpoint::file_sha256_hex(&args.pairs)? == pairs_hash,
        "pairs changed while reading"
    );
    crate::ncm::byte_model::verify_run_files(&args.dir)?;
    let manifest = crate::ncm::byte_model::load_manifest(&args.dir)?;
    manifest.verify_chain()?;
    let codec_path =
        crate::ncm::byte_model::resolve_recorded(&args.dir, &manifest.codec_checkpoint);
    let generator_path =
        crate::ncm::byte_model::resolve_recorded(&args.dir, &manifest.generator_checkpoint);
    let device = burn_ndarray::NdArrayDevice::Cpu;
    let codec = crate::ncm::cli::load_tokenizer::<Cpu>(&codec_path, &device)?;
    let loaded = crate::ncm::generator::load_generator::<Cpu>(&generator_path, &device)?;
    ensure!(
        codec.vocab_size() == VOCAB_SIZE
            && codec.schedule().seq_len() == manifest.seq_len
            && codec.schedule().lengths() == manifest.levels
            && codec
                .lexical_tokens()
                .is_none_or(|tokens| tokens == crate::ncm::byte_model::byte_specials()),
        "checkpoint does not match the sealed byte codec layout"
    );
    ensure!(
        loaded.tokenizer_sha256 == manifest.codec_sha256,
        "generator is bound to another byte codec"
    );
    let config = &loaded.spec.config;
    ensure!(
        config.pad_id == usize::from(Special::Pad.id()),
        "byte generator pad_id must be 258"
    );
    check_prompts(&pairs, config.prompt_len)?;
    let mut generate = |prompt: &str, relaxation| {
        generate_answer(
            &loaded.model,
            &codec,
            prompt,
            (config.prompt_len, config.pad_id),
            relaxation,
            args.seed,
            &device,
        )
    };
    let configured = evaluate_arm(&pairs, "configured", config.relax(), &mut generate, None)?;
    progress(&format!(
        "configured: strict flips {}/{}, holds {}/{}",
        configured.metrics.strict_flips,
        configured.metrics.flip_pairs,
        configured.metrics.hold_successes,
        configured.metrics.hold_pairs
    ));
    let fixed = RelaxOptions {
        steps: 1,
        adaptive: None,
        ..config.relax()
    };
    let single = evaluate_arm(
        &pairs,
        "single_update",
        fixed,
        &mut generate,
        Some(&configured),
    )?;
    progress(&format!(
        "single update: {} recurrent updates",
        single.recurrent_updates
    ));
    let zero = evaluate_arm(
        &pairs,
        "zero_updates",
        RelaxOptions { steps: 0, ..fixed },
        &mut generate,
        Some(&configured),
    )?;
    ensure!(
        zero.recurrent_updates == 0,
        "zero-update ablation ran recurrent updates"
    );
    let report = EvaluationReport {
        schema: "ncm-byte-perturb-eval/1",
        seed: args.seed,
        pairs_sha256: pairs_hash.clone(),
        run_chain_sha256: manifest.chain_sha256,
        codec_sha256: manifest.codec_sha256,
        generator_sha256: manifest.generator_sha256,
        prompt_len: config.prompt_len,
        train_eval_separation: "not verified; use independently generated evaluation pairs",
        oracle: super::score_pairs(&pairs, &super::oracle_predictions(&pairs))?,
        majority_polarity: super::score_pairs(&pairs, &super::baseline_predictions(&pairs))?,
        arms: vec![configured, single, zero],
    };
    // Re-read inputs after generation so the recorded hashes still describe
    // the run and pair file that produced these outputs.
    crate::ncm::byte_model::verify_run_files(&args.dir)?;
    let final_manifest = crate::ncm::byte_model::load_manifest(&args.dir)?;
    ensure!(
        final_manifest.chain_sha256 == report.run_chain_sha256,
        "byte run manifest changed during evaluation"
    );
    ensure!(
        crate::checkpoint::file_sha256_hex(&args.pairs)? == pairs_hash,
        "pairs changed during evaluation"
    );
    crate::interop::write_atomic(&args.out, &serde_json::to_vec_pretty(&report)?)?;
    let mut text = String::new();
    for arm in &report.arms {
        text.push_str(&format!("{}: strict flips {}/{}, holds {}/{}, abstentions {}, level calls {}, recurrent updates {}, changed token rows {}\n", arm.name, arm.metrics.strict_flips, arm.metrics.flip_pairs, arm.metrics.hold_successes, arm.metrics.hold_pairs, arm.metrics.abstentions, arm.level_calls, arm.recurrent_updates, arm.changed_token_rows_from_configured));
    }
    text.push_str(&format!("evaluation report: {}\n", args.out.display()));
    Ok(text)
}

/// Exact certificates for the native path and the meaning of zero updates.
pub fn certificate_checks() -> Result<Vec<crate::verify::Certificate>> {
    use crate::ncm::generator::{
        generate, CodecShape, GenerateOptions, NcmGeneratorConfig, ReferenceCodec,
    };
    let device = burn_ndarray::NdArrayDevice::Cpu;
    Cpu::seed(&device, 20261216);
    let codec = ReferenceCodec::<Cpu>::new(
        crate::ncm::LevelSchedule::new(vec![2, 8])?,
        8,
        4,
        VOCAB_SIZE,
        19,
        &device,
    )?;
    let config = NcmGeneratorConfig {
        blocks: 1,
        hidden: 8,
        heads: 2,
        mlp_ratio: 2,
        prompt_len: 32,
        ..NcmGeneratorConfig::tiny()
    };
    let model = NcmGenerator::<Cpu>::new(&config, &CodecShape::of(&codec)?, &device)?;
    let prompt = "True or false? ";
    let mut parity = 0u8;
    for steps in [1, 2] {
        let relaxation = RelaxOptions {
            steps,
            ..config.relax()
        };
        let observed = generate_answer(
            &model,
            &codec,
            prompt,
            (config.prompt_len, config.pad_id),
            relaxation,
            42,
            &device,
        )?;
        let ids = crate::tokenizer::ByteTokenizer::new().encode(prompt);
        let native = generate(
            &model,
            &codec,
            Some(prompt_tensor::<Cpu>(
                &ids,
                config.prompt_len,
                config.pad_id,
                1,
                &device,
            )),
            1,
            &GenerateOptions {
                codes: CodeSampling {
                    temperature: 0.0,
                    top_k: 0,
                },
                token_temperature: 0.0,
                mbr_samples: 1,
                seed: 42,
                relax: relaxation,
                record_thoughts: false,
            },
        )?;
        parity += u8::from(native.tokens.first() != Some(&observed.tokens));
        parity += u8::from(
            native.nfe_total != observed.level_calls
                || native.trunk_evals != observed.recurrent_updates,
        );
    }
    let zero = generate_answer(
        &model,
        &codec,
        prompt,
        (config.prompt_len, config.pad_id),
        RelaxOptions {
            steps: 0,
            adaptive: None,
            ..config.relax()
        },
        42,
        &device,
    )?;
    Ok(vec![
        crate::verify::Certificate {
            group: "ncm", name: "perturbation_native_evaluation_matches_greedy_generation",
            theorem: "At one and two recurrent updates, the perturbation evaluator emits exactly the native greedy generation token row, with identical measured level calls and recurrent updates.",
            residual: f64::from(parity), tolerance: 0.0,
        },
        crate::verify::Certificate {
            group: "ncm", name: "perturbation_zero_update_ablation_runs_no_recurrent_updates",
            theorem: "The zero-update perturbation arm still calls every concept level and returns one byte window, but performs exactly zero measured recurrent updates.",
            residual: f64::from(u8::from(zero.recurrent_updates != 0 || zero.level_calls != codec.schedule().levels() || zero.tokens.len() != codec.schedule().seq_len())),
            tolerance: 0.0,
        },
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_evaluation_matches_generation_and_zero_depth_is_measured() -> Result<()> {
        for certificate in certificate_checks()? {
            assert_eq!(certificate.residual, 0.0, "{}", certificate.name);
        }
        Ok(())
    }

    #[test]
    fn full_premises_and_response_separator_must_fit() -> Result<()> {
        let pairs =
            super::super::generate_pairs(2, 13, &super::super::PerturbationConfig::default())?;
        let longest = pairs
            .iter()
            .flat_map(|pair| [&pair.original, &pair.perturbed])
            .map(|side| side.prompt.len())
            .max()
            .context("fixture has no prompts")?;
        check_prompts(&pairs, longest + 1)?;
        let error = check_prompts(&pairs, longest)
            .err()
            .context("separator overflow must fail")?;
        assert!(
            error.to_string().contains("checkpoint prompt_len"),
            "{error}"
        );
        assert!(check_prompts(&pairs, 0).is_err());
        Ok(())
    }

    #[test]
    fn strict_answer_parsing_respects_native_window_boundaries() -> Result<()> {
        let yes: Vec<u32> = b"True".iter().map(|&byte| u32::from(byte)).collect();
        let mut row = yes.clone();
        row.push(u32::from(Special::Eos.id()));
        row.extend(b"False".iter().map(|&byte| u32::from(byte)));
        assert_eq!(super::super::parse_label(&response_text(&row)?), Some(true));
        row[yes.len()] = u32::from(Special::Pad.id());
        assert_eq!(super::super::parse_label(&response_text(&row)?), Some(true));
        row.insert(1, u32::from(Special::Bos.id()));
        assert_eq!(super::super::parse_label(&response_text(&row)?), None);
        assert!(response_text(&[999]).is_err());
        assert_eq!(super::super::parse_label(&response_text(&[0xff])?), None);
        Ok(())
    }
}
