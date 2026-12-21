//! Native workflows for checksummed Nina instruction packs.

use super::cli::load_tokenizer;
use super::generator::{
    generate, generate_parallel, generate_with_reference_prefix, load_generator,
    predict_coarse_with_reference, CodeSampling, GenerateOptions,
};
use super::grounding::{self, Domain};
use super::instruction::{ResponseScores, SpecialTokens};
use super::ConceptCodec;
use crate::bpe::BpeTokenizer;
use crate::checkpoint::file_sha256_hex;
use crate::corpus::TokenCorpus;
use anyhow::{ensure, Context as _, Result};
use burn::tensor::{backend::Backend, Int, Tensor};
use burn_ndarray::NdArray;
use burn_ndarray::NdArrayDevice;
use clap::{Args, ValueEnum};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

type Cpu = NdArray<f32>;
type Train = burn_autodiff::Autodiff<Cpu>;

pub(super) fn lock_run(directory: &Path) -> Result<std::fs::File> {
    std::fs::create_dir_all(directory)?;
    let path = directory.join(".run.lock");
    let lock = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)?;
    lock.try_lock()
        .with_context(|| format!("cannot lock Nina run at {}", path.display()))?;
    Ok(lock)
}

#[derive(Debug, Clone, Copy, Serialize, ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum Split {
    Validation,
    Test,
}

impl Split {
    pub(super) fn filename(self) -> &'static str {
        match self {
            Self::Validation => "validation.aligned.bin",
            Self::Test => "test.aligned.bin",
        }
    }
}

#[derive(Args, Debug, Clone)]
pub struct EvaluateArgs {
    #[arg(long)]
    pub pack: PathBuf,
    #[arg(long)]
    pub tokenizer: PathBuf,
    #[arg(
        long,
        required_unless_present = "codec_only",
        conflicts_with = "codec_only"
    )]
    pub generator: Option<PathBuf>,
    #[arg(long, value_enum, default_value = "validation")]
    pub split: Split,
    #[arg(long)]
    pub limit: Option<usize>,
    #[arg(long, default_value_t = 8)]
    pub batch_size: usize,
    #[arg(long, conflicts_with = "diagnostics")]
    pub codec_only: bool,
    /// Evaluate only the neural generator on each prompt.
    #[arg(long, conflicts_with = "codec_only")]
    pub neural_only: bool,
    #[arg(long)]
    pub diagnostics: bool,
    /// Compare greedy coarse codes with the codec's reference codes at each level.
    #[arg(long, requires = "neural_only", conflicts_with_all = ["codec_only", "parallel_thinking"])]
    pub coarse_levels: bool,
    /// Score each coarse level when the codec supplies all preceding levels.
    #[arg(long, requires = "coarse_levels")]
    pub teacher_forced: bool,
    /// Score this many sampled trajectories per prompt in a shared tensor batch.
    #[arg(long, conflicts_with_all = ["codec_only", "diagnostics"])]
    pub parallel_thinking: Option<usize>,
    /// Sampling temperature for parallel trajectories.
    #[arg(long, default_value_t = 0.7, requires = "parallel_thinking")]
    pub thinking_temperature: f64,
    #[arg(long)]
    pub out: Option<PathBuf>,
}

#[derive(Deserialize)]
struct Manifest {
    format: Option<u32>,
    prompt_width_tokens: usize,
    response_width_tokens: usize,
    vocab_size: usize,
    special_ids: SpecialTokens,
    corpus_hashes: BTreeMap<String, String>,
    tokenizer_sha256: String,
}

pub(super) struct Pack {
    directory: PathBuf,
    manifest: Manifest,
    pub(super) digest: String,
    pub(super) prompt: usize,
    pub(super) response: usize,
    pub(super) vocab: usize,
    pub(super) special: SpecialTokens,
}

impl Pack {
    pub(super) fn load(directory: &Path) -> Result<Self> {
        use sha2::{Digest as _, Sha256};
        let path = directory.join("manifest.json");
        let source = std::fs::read(&path).with_context(|| format!("read {}", path.display()))?;
        let manifest: Manifest =
            serde_json::from_slice(&source).context("parse Nina pack manifest")?;
        ensure!(
            manifest.format.unwrap_or(1) == 1,
            "unsupported Nina pack format"
        );
        let prompt = manifest.prompt_width_tokens;
        let response = manifest.response_width_tokens;
        let vocab = manifest.vocab_size;
        let special = manifest.special_ids;
        ensure!(
            prompt > 0 && response > 0 && prompt.checked_add(response).is_some(),
            "invalid Nina record layout"
        );
        ensure!(
            vocab <= usize::from(u16::MAX) + 1,
            "Nina vocabulary exceeds u16 storage"
        );
        special.validate(vocab)?;
        let pack = Self {
            directory: directory.to_path_buf(),
            manifest,
            digest: format!("{:x}", Sha256::digest(source)),
            prompt,
            response,
            vocab,
            special,
        };
        pack.vocabulary()?;
        Ok(pack)
    }

    pub(super) fn vocabulary(&self) -> Result<PathBuf> {
        let path = self.directory.join("tokenizer.json");
        ensure!(
            file_sha256_hex(&path)? == self.manifest.tokenizer_sha256,
            "vocabulary differs from Nina pack manifest"
        );
        Ok(path)
    }

    pub(super) fn vocabulary_digest(&self) -> &str {
        &self.manifest.tokenizer_sha256
    }

    pub(super) fn text_tokenizer(&self) -> Result<BpeTokenizer> {
        let tokenizer = BpeTokenizer::from_json(&std::fs::read_to_string(self.vocabulary()?)?)?;
        ensure!(
            tokenizer.vocab_size() == self.vocab,
            "BPE vocabulary size differs from the Nina pack"
        );
        Ok(tokenizer)
    }

    pub(super) fn check_checkpoint_vocabulary(&self, path: &Path) -> Result<()> {
        let state = crate::checkpoint::TrainState::for_model(path)?
            .context("codec checkpoint has no state")?;
        if let Some(recorded) = state.extras.get("vocabulary_sha256") {
            ensure!(
                recorded.as_str() == Some(self.vocabulary_digest()),
                "BPE vocabulary differs from the codec checkpoint"
            );
        }
        Ok(())
    }

    pub(super) fn corpus(&self, name: &str, width: usize) -> Result<PathBuf> {
        let path = self.directory.join(name);
        let expected = self
            .manifest
            .corpus_hashes
            .get(name)
            .with_context(|| format!("pack has no checksum for {name}"))?;
        ensure!(
            file_sha256_hex(&path)? == *expected,
            "{} differs from the Nina pack manifest",
            path.display()
        );
        let bytes = path.metadata()?.len();
        let stride = u64::try_from(width)?
            .checked_mul(2)
            .context("record width overflows")?;
        ensure!(
            bytes > 0 && stride > 0 && bytes % stride == 0,
            "invalid record framing in {}",
            path.display()
        );
        Ok(path)
    }

    pub(super) fn has(&self, name: &str) -> bool {
        self.manifest.corpus_hashes.contains_key(name)
    }

    pub(super) fn span(&self) -> usize {
        self.prompt + self.response
    }

    pub(super) fn split_record<'a>(&self, row: &'a [u16]) -> Result<(&'a [u16], &'a [u16])> {
        ensure!(
            row.len() == self.span() && row.iter().all(|&id| usize::from(id) < self.vocab),
            "aligned record width or vocabulary differs from the manifest"
        );
        let (prompt, response) = row.split_at(self.prompt);
        let start = prompt
            .iter()
            .position(|&id| id != self.special.pad)
            .context("empty instruction prompt")?;
        ensure!(
            prompt[start..].iter().all(|&id| id != self.special.bos
                && id != self.special.eos
                && id != self.special.pad),
            "instruction prompts may contain only left PAD and content"
        );
        let end = response
            .iter()
            .position(|&id| id == self.special.eos)
            .context("instruction target has no EOS")?;
        ensure!(
            response[..end]
                .iter()
                .all(|&id| id != self.special.bos && id != self.special.pad)
                && response[end + 1..].iter().all(|&id| id == self.special.pad),
            "instruction target has invalid control tokens"
        );
        Ok((prompt, response))
    }

    pub(super) fn check_codec<B: Backend>(&self, codec: &impl ConceptCodec<B>) -> Result<()> {
        ensure!(
            codec.vocab_size() == self.vocab && codec.schedule().seq_len() == self.response,
            "codec layout differs from the Nina pack"
        );
        if let Some(special) = codec.lexical_tokens() {
            ensure!(
                special == self.special,
                "codec special tokens differ from the Nina pack"
            );
        }
        Ok(())
    }
}

pub(super) fn ids<B: Backend>(
    rows: &[&[u16]],
    width: usize,
    device: &B::Device,
) -> Tensor<B, 2, Int> {
    let flat: Vec<i64> = rows
        .iter()
        .flat_map(|row| row.iter().copied().map(i64::from))
        .collect();
    Tensor::<B, 1, Int>::from_ints(flat.as_slice(), device).reshape([rows.len(), width])
}

#[derive(Debug, Serialize)]
struct Evaluation {
    split: Split,
    cases: usize,
    available: usize,
    pack_sha256: String,
    tokenizer_sha256: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    generator_sha256: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    step: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    parallel_thinking: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking_temperature: Option<f64>,
    codec: ResponseScores,
    codec_exact_records: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    generator: Option<ResponseScores>,
    #[serde(skip_serializing_if = "Option::is_none")]
    generator_neural_only: Option<ResponseScores>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    exact_solver: BTreeMap<Domain, ResponseScores>,
    #[serde(skip_serializing_if = "Option::is_none")]
    generator_with_reference_prefix: Option<ResponseScores>,
    #[serde(skip_serializing_if = "Option::is_none")]
    generator_with_rotated_prompt: Option<ResponseScores>,
    #[serde(skip_serializing_if = "Option::is_none")]
    coarse_levels: Option<Vec<CoarseLevel>>,
}

#[derive(Debug, Default, Serialize)]
struct CoarseLevel {
    level: usize,
    length: usize,
    matched_codes: usize,
    code_positions: usize,
    active_matched_codes: usize,
    active_code_positions: usize,
    exact_level_cases: usize,
    prefix_correct: usize,
    first_error_cases: usize,
    code_accuracy: f64,
    active_code_accuracy: Option<f64>,
    prefix_accuracy: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    teacher_forced: Option<TeacherForcedCodes>,
}

#[derive(Debug, Default, Serialize)]
struct TeacherForcedCodes {
    matched_codes: usize,
    active_matched_codes: usize,
    exact_level_cases: usize,
    code_accuracy: f64,
    active_code_accuracy: Option<f64>,
}

fn record_coarse_levels(
    levels: &mut [CoarseLevel],
    reference: &super::LevelCodes<Cpu>,
    generated: &[Vec<i64>],
    conditioned: Option<&[Vec<i64>]>,
    responses: &[&[u16]],
    pack: &Pack,
) -> Result<()> {
    ensure!(
        reference.codes.len() == levels.len() + 1 && generated.len() == reference.codes.len(),
        "generation and reference have different concept schedules"
    );
    let mut prefixes = vec![true; responses.len()];
    for ((level, expected), actual) in levels.iter_mut().zip(&reference.codes).zip(generated) {
        let windows = super::tokenizer::level_windows(pack.response, level.length)?;
        ensure!(
            expected.dims() == [responses.len(), level.length]
                && actual.len() == responses.len() * level.length,
            "concept code shape differs at level {}",
            level.level
        );
        let conditioned = conditioned
            .map(|levels| {
                let codes = levels
                    .get(level.level)
                    .context("missing teacher-forced level")?;
                ensure!(
                    codes.len() == actual.len(),
                    "teacher-forced codes have the wrong shape"
                );
                Ok::<_, anyhow::Error>(codes)
            })
            .transpose()?;
        let expected = expected.to_data();
        let mut comparisons = expected.iter::<i64>().zip(actual);
        let mut conditioned = conditioned.into_iter().flatten();
        for (response, prefix) in responses.iter().zip(&mut prefixes) {
            let mut exact = true;
            let mut conditioned_exact = true;
            for &(start, end) in &windows {
                let (reference_code, predicted) =
                    comparisons.next().context("missing concept code")?;
                let matched = reference_code == *predicted;
                level.code_positions += 1;
                level.matched_codes += usize::from(matched);
                let active = response[start..end]
                    .iter()
                    .any(|&id| id != pack.special.pad);
                if active {
                    level.active_code_positions += 1;
                    level.active_matched_codes += usize::from(matched);
                }
                if let Some(teacher) = &mut level.teacher_forced {
                    let code = conditioned.next().context("missing teacher-forced code")?;
                    let matched = reference_code == *code;
                    teacher.matched_codes += usize::from(matched);
                    teacher.active_matched_codes += usize::from(active && matched);
                    conditioned_exact &= matched;
                }
                exact &= matched;
            }
            if let Some(teacher) = &mut level.teacher_forced {
                teacher.exact_level_cases += usize::from(conditioned_exact);
            }
            level.exact_level_cases += usize::from(exact);
            level.first_error_cases += usize::from(*prefix && !exact);
            *prefix &= exact;
            level.prefix_correct += usize::from(*prefix);
        }
    }
    Ok(())
}

pub(super) fn run_evaluate(args: &EvaluateArgs, device: &NdArrayDevice) -> Result<String> {
    if super::byte_instruction::is_pack(&args.pack)? {
        return super::byte_instruction::evaluate_instruction_pack(args, device);
    }
    let pack = Pack::load(&args.pack)?;
    let report = evaluate(args, &pack, device)?;
    let json = serde_json::to_string_pretty(&report)?;
    if let Some(path) = &args.out {
        crate::interop::write_atomic(path, json.as_bytes())?;
    }
    Ok(json)
}

fn evaluate(args: &EvaluateArgs, pack: &Pack, device: &NdArrayDevice) -> Result<Evaluation> {
    ensure!(
        args.batch_size > 0 && args.limit != Some(0),
        "evaluation batch size and case limit must be positive"
    );
    ensure!(
        args.codec_only != args.generator.is_some(),
        "select codec-only or a generator checkpoint"
    );
    ensure!(
        !args.coarse_levels
            || (args.neural_only && !args.codec_only && args.parallel_thinking.is_none()),
        "coarse-level scoring needs greedy neural-only generation"
    );
    ensure!(
        !args.teacher_forced || args.coarse_levels,
        "teacher forcing needs coarse-level scoring"
    );
    if let Some(samples) = args.parallel_thinking {
        ensure!(
            (2..=32).contains(&samples)
                && args.thinking_temperature.is_finite()
                && args.thinking_temperature > 0.0,
            "parallel thinking needs 2 to 32 samples and a positive finite temperature"
        );
    }
    let codec = load_tokenizer::<Cpu>(&args.tokenizer, device)?;
    pack.check_codec(&codec)?;
    pack.check_checkpoint_vocabulary(&args.tokenizer)?;
    let tokenizer_sha256 = file_sha256_hex(&args.tokenizer)?;
    let generator = args
        .generator
        .as_ref()
        .map(|path| load_generator::<Cpu>(path, device))
        .transpose()?;
    let bpe = (generator.is_some() && !args.neural_only)
        .then(|| pack.text_tokenizer())
        .transpose()?;
    if let Some(model) = &generator {
        ensure!(
            model.tokenizer_sha256 == tokenizer_sha256,
            "generator requires a different frozen codec"
        );
        ensure!(
            model.spec.config.prompt_len == pack.prompt
                && model.spec.config.pad_id == usize::from(pack.special.pad),
            "generator prompt layout differs from the Nina pack"
        );
    }
    let mut corpus = TokenCorpus::streaming(&pack.corpus(args.split.filename(), pack.span())?)?;
    let available = corpus.len() / pack.span();
    let count = args.limit.unwrap_or(available).min(available);
    ensure!(count > 0, "evaluation split contains no aligned records");
    ensure!(
        !args.diagnostics || (count >= 2 && generator.is_some()),
        "diagnostics need a generator and two records"
    );
    let mut report = Evaluation {
        split: args.split,
        cases: count,
        available,
        pack_sha256: pack.digest.clone(),
        tokenizer_sha256,
        generator_sha256: args.generator.as_deref().map(file_sha256_hex).transpose()?,
        step: generator.as_ref().map(|model| model.step),
        parallel_thinking: args.parallel_thinking,
        thinking_temperature: args.parallel_thinking.map(|_| args.thinking_temperature),
        codec: ResponseScores::default(),
        codec_exact_records: 0,
        generator: generator.as_ref().map(|_| ResponseScores::default()),
        generator_neural_only: bpe.as_ref().map(|_| ResponseScores::default()),
        exact_solver: BTreeMap::new(),
        generator_with_reference_prefix: (args.diagnostics || args.coarse_levels)
            .then(ResponseScores::default),
        generator_with_rotated_prompt: args.diagnostics.then(ResponseScores::default),
        coarse_levels: args.coarse_levels.then(|| {
            let lengths = codec.schedule().lengths();
            lengths
                .iter()
                .take(lengths.len().saturating_sub(1))
                .enumerate()
                .map(|(level, &length)| CoarseLevel {
                    level,
                    length,
                    teacher_forced: args.teacher_forced.then(TeacherForcedCodes::default),
                    ..CoarseLevel::default()
                })
                .collect()
        }),
    };
    for start in (0..count).step_by(args.batch_size) {
        let batch = args.batch_size.min(count - start);
        let records = corpus.window(start * pack.span(), batch * pack.span())?;
        let (prompts, responses): (Vec<_>, Vec<_>) = records
            .chunks_exact(pack.span())
            .map(|row| pack.split_record(row))
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .unzip();
        let reference = codec.encode(ids::<Cpu>(&responses, pack.response, device))?;
        let decoded = codec
            .decode_argmax(codec.reconstruct(&reference.codes, batch)?)?
            .into_data();
        let decoded: Vec<u32> = decoded
            .iter::<i64>()
            .map(u32::try_from)
            .collect::<std::result::Result<_, _>>()?;
        report.codec_exact_records += decoded
            .chunks_exact(pack.response)
            .zip(&responses)
            .filter(|(actual, expected)| {
                actual
                    .iter()
                    .copied()
                    .eq(expected.iter().copied().map(u32::from))
            })
            .count();
        record_scores(
            &mut report.codec,
            decoded.chunks_exact(pack.response),
            &responses,
            pack.special,
        )?;
        if let (Some(model), Some(scores)) = (&generator, &mut report.generator) {
            let prompt = ids::<Cpu>(&prompts, pack.prompt, device);
            let options = GenerateOptions {
                codes: args
                    .parallel_thinking
                    .map_or_else(CodeSampling::greedy, |_| CodeSampling {
                        temperature: args.thinking_temperature,
                        top_k: 0,
                    }),
                token_temperature: 0.0,
                mbr_samples: args.parallel_thinking.unwrap_or(1),
                seed: if args.parallel_thinking.is_some() {
                    start as u64
                } else {
                    0
                },
                relax: model.spec.config.relax(),
                record_thoughts: false,
            };
            let mut free = if args.parallel_thinking.is_some() {
                generate_parallel(&model.model, &codec, Some(prompt.clone()), batch, &options)?
            } else {
                generate(&model.model, &codec, Some(prompt.clone()), batch, &options)?
            };
            if let Some(levels) = &mut report.coarse_levels {
                let conditioned = args
                    .teacher_forced
                    .then(|| {
                        predict_coarse_with_reference(
                            &model.model,
                            &codec,
                            prompt.clone(),
                            &reference,
                            options.relax,
                        )
                    })
                    .transpose()?;
                record_coarse_levels(
                    levels,
                    &reference,
                    &free.codes,
                    conditioned.as_deref(),
                    &responses,
                    pack,
                )?;
            }
            if let (Some(bpe), Some(neural)) = (&bpe, &mut report.generator_neural_only) {
                record_scores(
                    neural,
                    free.tokens.iter().map(Vec::as_slice),
                    &responses,
                    pack.special,
                )?;
                ground_predictions(
                    &mut free.tokens,
                    &prompts,
                    &responses,
                    pack,
                    bpe,
                    Some(&mut report.exact_solver),
                )?;
            }
            record_scores(
                scores,
                free.tokens.iter().map(Vec::as_slice),
                &responses,
                pack.special,
            )?;
            if let Some(oracle) = &mut report.generator_with_reference_prefix {
                let given = generate_with_reference_prefix(
                    &model.model,
                    &codec,
                    prompt,
                    reference,
                    options.relax,
                )?;
                record_scores(
                    oracle,
                    given.iter().map(Vec::as_slice),
                    &responses,
                    pack.special,
                )?;
            }
            if let Some(rotated) = &mut report.generator_with_rotated_prompt {
                let rotated_rows = (start..start + batch)
                    .map(|index| corpus.window(((index + 1) % count) * pack.span(), pack.span()))
                    .collect::<Result<Vec<_>>>()?;
                let shifted = rotated_rows
                    .iter()
                    .map(|row| pack.split_record(row).map(|(prompt, _)| prompt))
                    .collect::<Result<Vec<_>>>()?;
                let mut wrong = generate(
                    &model.model,
                    &codec,
                    Some(ids::<Cpu>(&shifted, pack.prompt, device)),
                    batch,
                    &options,
                )?;
                if let Some(bpe) = &bpe {
                    ground_predictions(&mut wrong.tokens, &shifted, &responses, pack, bpe, None)?;
                }
                record_scores(
                    rotated,
                    wrong.tokens.iter().map(Vec::as_slice),
                    &responses,
                    pack.special,
                )?;
            }
        }
    }
    if let Some(levels) = &mut report.coarse_levels {
        for level in levels {
            level.code_accuracy = level.matched_codes as f64 / level.code_positions as f64;
            level.active_code_accuracy = (level.active_code_positions > 0)
                .then(|| level.active_matched_codes as f64 / level.active_code_positions as f64);
            level.prefix_accuracy = level.prefix_correct as f64 / count as f64;
            if let Some(teacher) = &mut level.teacher_forced {
                teacher.code_accuracy = teacher.matched_codes as f64 / level.code_positions as f64;
                teacher.active_code_accuracy = (level.active_code_positions > 0).then(|| {
                    teacher.active_matched_codes as f64 / level.active_code_positions as f64
                });
            }
        }
    }
    Ok(report)
}

fn ground_predictions(
    outputs: &mut [Vec<u32>],
    prompts: &[&[u16]],
    references: &[&[u16]],
    pack: &Pack,
    tokenizer: &BpeTokenizer,
    mut scores: Option<&mut BTreeMap<Domain, ResponseScores>>,
) -> Result<()> {
    for ((output, prompt), reference) in outputs.iter_mut().zip(prompts).zip(references) {
        if let Some((domain, tokens)) =
            grounding::solve_tokens(prompt, tokenizer, pack.special, pack.response)?
        {
            if let Some(scores) = &mut scores {
                scores
                    .entry(domain)
                    .or_default()
                    .observe(&tokens, reference, pack.special)?;
            }
            *output = tokens;
        }
    }
    Ok(())
}

fn record_scores<'a>(
    scores: &mut ResponseScores,
    actual: impl ExactSizeIterator<Item = &'a [u32]>,
    expected: &[&[u16]],
    special: SpecialTokens,
) -> Result<()> {
    ensure!(
        actual.len() == expected.len(),
        "decoded row count differs from the reference batch"
    );
    for (actual, &expected) in actual.zip(expected) {
        scores.observe(actual, expected, special)?;
    }
    Ok(())
}

#[derive(Args, Debug, Clone)]
pub struct RecipeArgs {
    /// JSON file with versioned Nina training settings.
    #[arg(long)]
    pub config: PathBuf,
    #[arg(long)]
    pub pack: PathBuf,
    #[arg(long)]
    pub out: PathBuf,
}

use super::generator::policy_training::{PolicyArgs, PolicyOptions};
use super::generator::VerifiedUpdates;

#[derive(Serialize)]
struct PolicySelection {
    selected_generator: PathBuf,
    supervised_validation: Evaluation,
    policy_validation: Evaluation,
}

fn select_policy_checkpoint(
    args: &RecipeArgs,
    pack: &Pack,
    tokenizer: &Path,
    supervised: &Path,
    candidate: &Path,
    batch_size: usize,
    device: &NdArrayDevice,
) -> Result<PolicySelection> {
    let validation = |path: &Path| {
        evaluate(
            &EvaluateArgs {
                pack: args.pack.clone(),
                tokenizer: tokenizer.to_path_buf(),
                generator: Some(path.to_path_buf()),
                split: Split::Validation,
                limit: None,
                batch_size,
                codec_only: false,
                neural_only: true,
                diagnostics: false,
                coarse_levels: false,
                teacher_forced: false,
                parallel_thinking: None,
                thinking_temperature: 0.7,
                out: None,
            },
            pack,
            device,
        )
    };
    let supervised_validation = validation(supervised)?;
    let policy_validation = validation(candidate)?;
    let exact = |report: &Evaluation| {
        report
            .generator
            .as_ref()
            .map(|scores| scores.exact_through_eos)
            .context("checkpoint selection needs neural generation scores")
    };
    let selected_generator = if exact(&policy_validation)? > exact(&supervised_validation)? {
        candidate
    } else {
        supervised
    };
    Ok(PolicySelection {
        selected_generator: selected_generator.to_path_buf(),
        supervised_validation,
        policy_validation,
    })
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Recipe {
    version: u32,
    seed: u64,
    codec_steps: usize,
    generator_steps: usize,
    codec_batch_size: usize,
    generator_batch_size: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    generator_step_batches: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    verify_updates: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    verified_updates: Option<VerifiedUpdates>,
    hidden: usize,
    heads: usize,
    thinking_steps: usize,
    pad_budget: f64,
    rollout_probability: f64,
    /// Weight of the decoded-token term (token cross-entropy through the
    /// frozen decoder at the finest level, on top of greedy rollouts).
    /// Absent (the default) keeps that term off, exactly as a recipe
    /// written before this field existed trained. A positive weight also
    /// turns loss-row chunking off, because the generator validator
    /// requires hard-target training for chunked logit projections.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    decoded_token_weight: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    finest_loss_share: Option<f64>,
    chunk_rows: usize,
    checkpoint_every: usize,
    validation_windows: usize,
    policy: Option<PolicyOptions>,
}

impl Default for Recipe {
    fn default() -> Self {
        Self {
            version: 1,
            seed: 42,
            codec_steps: 400,
            generator_steps: 1400,
            codec_batch_size: 8,
            generator_batch_size: 8,
            generator_step_batches: None,
            verify_updates: None,
            verified_updates: None,
            hidden: 48,
            heads: 4,
            thinking_steps: 1,
            pad_budget: 0.05,
            rollout_probability: 0.5,
            decoded_token_weight: None,
            finest_loss_share: None,
            chunk_rows: 128,
            checkpoint_every: 200,
            validation_windows: 16,
            policy: None,
        }
    }
}

impl Recipe {
    fn validate(&self) -> Result<()> {
        ensure!(
            self.version == 1,
            "unsupported Nina recipe version {}",
            self.version
        );
        ensure!(
            self.codec_steps > 0
                && self.generator_steps > 0
                && self.codec_batch_size > 0
                && self.generator_batch_size > 0
                && self.hidden > 0
                && self.heads > 0
                && self.thinking_steps > 0
                && self.chunk_rows > 0
                && self.checkpoint_every > 0
                && self.validation_windows > 0,
            "Nina recipe sizes and training stages must be positive"
        );
        ensure!(
            (0.0..=1.0).contains(&self.pad_budget)
                && (0.0..=1.0).contains(&self.rollout_probability),
            "padding budget and rollout probability must be in [0, 1]"
        );
        if let Some(policy) = &self.policy {
            policy.validate()?;
        }
        if let Some(weight) = self.decoded_token_weight {
            ensure!(
                weight.is_finite() && weight >= 0.0,
                "decoded_token_weight must be non-negative and finite, got {weight}"
            );
        }
        if let Some(share) = self.finest_loss_share {
            ensure!(
                share > 0.0 && share < 1.0,
                "finest_loss_share must be in (0, 1)"
            );
        }
        if let Some(groups) = self.generator_step_batches {
            ensure!(
                (1..=32).contains(&groups),
                "generator_step_batches must be between 1 and 32"
            );
        }
        ensure!(
            self.verify_updates != Some(false) || self.verified_updates.is_none(),
            "verified_updates cannot be set when verify_updates is false"
        );
        if let Some(verification) = self.verified_updates {
            verification.validate()?;
        }
        Ok(())
    }

    fn tokenizer(&self, pack: &Pack) -> Result<super::tokenizer::NcmTokenizerConfig> {
        let lengths = (0..usize::BITS)
            .map(|bit| 1usize << bit)
            .take_while(|&level| level < pack.response)
            .chain([pack.response])
            .collect();
        let config = super::tokenizer::NcmTokenizerConfig {
            vocab: pack.vocab,
            codebook_size: pack.vocab,
            latent_dim: self.hidden,
            heads: self.heads,
            mlp_ratio: 2,
            encoder_blocks: 0,
            schedule: super::LevelSchedule::new(lengths)?,
            ..super::tokenizer::NcmTokenizerConfig::tiny()?
        };
        config.validate()?;
        Ok(config)
    }

    fn generator(&self, pack: &Pack, directory: PathBuf) -> super::generator::NcmTrainConfig {
        use super::generator::{NcmComputeSchedule, NcmGeneratorConfig, NcmTrainConfig};
        NcmTrainConfig {
            model: NcmGeneratorConfig {
                hidden: self.hidden,
                heads: self.heads,
                mlp_ratio: 2,
                alpha: 0.5,
                prompt_len: pack.prompt,
                pad_id: usize::from(pack.special.pad),
                thinking_steps: self.thinking_steps,
                ..NcmGeneratorConfig::tiny()
            },
            steps: self.generator_steps,
            batch_size: self.generator_batch_size,
            step_batches: self.generator_step_batches.unwrap_or(1),
            verified_updates: self.verified_updates,
            seed: self.seed,
            peak_lr: 8e-4,
            warmup_steps: self.generator_steps.saturating_sub(1).min(20),
            target_pad_budget: Some(self.pad_budget),
            finest_loss_share: (pack.response > 1).then_some(self.finest_loss_share.unwrap_or(0.5)),
            // Loss chunking is incompatible with the decoded-token term
            // (the generator validator requires hard-target training for
            // chunked projections), so enabling the term turns chunking
            // off rather than failing recipe validation mid-run.
            loss_chunk_rows: (self.decoded_token_weight.unwrap_or(0.0) == 0.0)
                .then_some(self.chunk_rows),
            rollout_probability: Some(self.rollout_probability),
            decoded_token_weight: self.decoded_token_weight,
            val_windows: self.validation_windows,
            checkpoint_every: self.checkpoint_every,
            out_dir: Some(directory),
            compute_schedule: Some(NcmComputeSchedule {
                aligned_records: true,
                trim_prompt_padding: true,
                bucket_prompt_padding: true,
                cache_codec_windows: 256,
                ..NcmComputeSchedule::default()
            }),
            ..NcmTrainConfig::default()
        }
    }
}

fn saved_step(directory: &Path, stem: &str, limit: usize) -> Result<Option<(PathBuf, usize)>> {
    use crate::checkpoint::{latest_in_dir, TrainState};
    latest_in_dir(directory, stem)?
        .map(|path| {
            let state =
                TrainState::for_model(&path)?.context("checkpoint has no training state")?;
            ensure!(
                state.kind == stem && state.step <= limit,
                "unexpected {stem} checkpoint at step {}",
                state.step
            );
            state.verify_files(&TrainState::dir_for(&path))?;
            Ok((path, state.step))
        })
        .transpose()
}

pub(super) fn run_recipe(
    args: &RecipeArgs,
    device: &NdArrayDevice,
    progress: &mut dyn FnMut(&str),
) -> Result<String> {
    if super::byte_instruction::is_pack(&args.pack)? {
        return super::byte_instruction::recipe(args, device, progress);
    }
    use super::generator::{
        resume_point, train_generator, CodecShape, NcmGenerator, NcmTrainData, TrainSession,
    };
    use super::tokenizer::train::{train_tokenizer_reporting, PaddingLoss, TokenizerTrainConfig};
    let raw =
        std::fs::read(&args.config).with_context(|| format!("read {}", args.config.display()))?;
    let mut recipe: Recipe = serde_json::from_slice(&raw).context("parse Nina training recipe")?;
    recipe.validate()?;
    let pack = Pack::load(&args.pack)?;
    let codec_file = if pack.has("codec-train.bin") {
        "codec-train.bin"
    } else {
        "train.codec.bin"
    };
    let codec_train = pack.corpus(codec_file, pack.response)?;
    let codec_validation = pack.corpus("validation.codec.bin", pack.response)?;
    let train_path = pack.corpus("train.aligned.bin", pack.span())?;
    let validation_path = pack.corpus(Split::Validation.filename(), pack.span())?;
    let lock = lock_run(&args.out)?;
    let pin_path = args.out.join("recipe.json");
    if pin_path.exists() {
        let old: serde_json::Value = serde_json::from_slice(&std::fs::read(&pin_path)?)?;
        let pinned: Recipe =
            serde_json::from_value(old["recipe"].clone()).context("parse pinned Nina recipe")?;
        recipe.generator_step_batches = recipe
            .generator_step_batches
            .or(pinned.generator_step_batches);
        recipe.verify_updates = recipe.verify_updates.or(pinned.verify_updates);
        recipe.verified_updates = recipe.verified_updates.or(pinned.verified_updates);
        let pin = serde_json::json!({"recipe": recipe, "pack_sha256": pack.digest});
        ensure!(old == pin, "Nina run recipe or pack changed");
    } else {
        let entries = std::fs::read_dir(&args.out)?.collect::<std::io::Result<Vec<_>>>()?;
        ensure!(
            entries.iter().all(|entry| entry.file_name() == ".run.lock"),
            "choose an empty output directory for a new Nina run"
        );
        recipe.generator_step_batches.get_or_insert(2);
        if recipe.verify_updates != Some(false) {
            recipe
                .verified_updates
                .get_or_insert_with(VerifiedUpdates::default);
        }
        let pin = serde_json::json!({"recipe": recipe, "pack_sha256": pack.digest});
        crate::interop::write_atomic(&pin_path, &serde_json::to_vec_pretty(&pin)?)?;
    }
    let codec_dir = args.out.join("codec-training");
    let codec_state = saved_step(&codec_dir, "ncm-tokenizer", recipe.codec_steps)?;
    let residual = match codec_state {
        Some((path, step)) if step == recipe.codec_steps => path,
        resume => {
            let mut config = TokenizerTrainConfig::new(recipe.tokenizer(&pack)?, codec_train);
            config.val_corpora = vec![codec_validation];
            config.steps = recipe.codec_steps;
            config.batch_size = recipe.codec_batch_size;
            config.seed = recipe.seed;
            config.val_windows = recipe.validation_windows;
            config.checkpoint_every = recipe.checkpoint_every;
            config.out_dir = Some(codec_dir);
            config.resume = resume.map(|(path, _)| path);
            config.aligned_records = true;
            config.padding_loss = Some(PaddingLoss {
                pad_id: pack.special.pad,
                weight: recipe.pad_budget,
                balanced: true,
            });
            config.loss_chunk_rows = Some(recipe.chunk_rows);
            train_tokenizer_reporting::<Train>(&config, None, device, progress, true)?
                .checkpoint
                .context("codec trainer did not save a checkpoint")?
        }
    };
    let frozen_dir = args.out.join("lexical-codec");
    let tokenizer = match saved_step(&frozen_dir, "ncm-tokenizer", 0)? {
        Some((path, _)) => {
            let state = crate::checkpoint::TrainState::for_model(&path)?
                .context("lexical codec has no state")?;
            let source = file_sha256_hex(&residual)?;
            ensure!(
                state
                    .extras
                    .get("lexical_source_sha256")
                    .and_then(serde_json::Value::as_str)
                    == Some(&source),
                "lexical codec does not match the trained residual source"
            );
            path
        }
        None => super::cli::lexicalize_checkpoint(
            &residual,
            &frozen_dir,
            pack.special,
            Some(&pack),
            device,
        )?,
    };
    let review_path = args.out.join("codec-validation.json");
    let codec_report = evaluate(
        &EvaluateArgs {
            pack: args.pack.clone(),
            tokenizer: tokenizer.clone(),
            generator: None,
            split: Split::Validation,
            limit: None,
            batch_size: recipe.codec_batch_size,
            codec_only: true,
            neural_only: false,
            diagnostics: false,
            coarse_levels: false,
            teacher_forced: false,
            parallel_thinking: None,
            thinking_temperature: 0.7,
            out: None,
        },
        &pack,
        device,
    )?;
    ensure!(
        codec_report.cases == codec_report.codec_exact_records,
        "lexical codec reconstructed {}/{} full validation records",
        codec_report.codec_exact_records,
        codec_report.cases
    );
    crate::interop::write_atomic(&review_path, &serde_json::to_vec_pretty(&codec_report)?)?;
    let generator_dir = args.out.join("supervised");
    let config = recipe.generator(&pack, generator_dir.clone());
    let digest = file_sha256_hex(&tokenizer)?;
    let generator = match saved_step(&generator_dir, "ncm-generator", config.steps)? {
        Some((path, step)) if step == config.steps => {
            ensure!(
                load_generator::<Cpu>(&path, device)?.tokenizer_sha256 == digest,
                "completed generator requires a different codec"
            );
            path
        }
        resume => {
            let codec = load_tokenizer::<Train>(&tokenizer, device)?;
            let shape = CodecShape::of(&codec)?;
            let (model, resume) = match resume {
                Some((path, _)) => {
                    let (model, point) =
                        resume_point::<Train>(&path, &config, &shape, &digest, device)?;
                    (model, Some(point))
                }
                None => {
                    Train::seed(device, config.seed);
                    (
                        NcmGenerator::<Train>::new(&config.model, &shape, device)?,
                        None,
                    )
                }
            };
            let mut train = TokenCorpus::streaming(&train_path)?;
            let mut validation = TokenCorpus::streaming(&validation_path)?;
            let (_, report) = train_generator(
                model,
                &codec,
                NcmTrainData {
                    train: &mut train,
                    validation: Some(&mut validation),
                },
                &config,
                TrainSession {
                    tokenizer_sha256: digest,
                    resume,
                },
                device,
                &mut |log| {
                    progress(&format!(
                        "supervised step {} loss {:.4}, rejected attempts {}",
                        log.step + 1,
                        log.loss,
                        log.rejected_attempts
                    ));
                },
            )?;
            report
                .checkpoint
                .context("supervised trainer did not save a checkpoint")?
        }
    };
    let policy = recipe
        .policy
        .map(|options| {
            super::generator::policy_training::run(
                &PolicyArgs {
                    pack: args.pack.clone(),
                    tokenizer: tokenizer.clone(),
                    generator: generator.clone(),
                    out: args.out.join("policy"),
                    options,
                    stop_after: None,
                },
                device,
                progress,
            )
        })
        .transpose()?;
    let selection = policy
        .as_ref()
        .map(|report| {
            let candidate = report
                .checkpoint
                .as_deref()
                .context("policy did not save a checkpoint")?;
            progress("comparing supervised and policy checkpoints on validation");
            select_policy_checkpoint(
                args,
                &pack,
                &tokenizer,
                &generator,
                candidate,
                recipe.generator_batch_size,
                device,
            )
        })
        .transpose()?;
    let selected_generator = selection.as_ref().map_or(generator.as_path(), |selection| {
        selection.selected_generator.as_path()
    });
    let report = serde_json::json!({
        "pack_sha256": pack.digest,
        "residual_codec": residual,
        "tokenizer": tokenizer,
        "supervised_generator": generator,
        "selected_generator": selected_generator,
        "policy": policy,
        "policy_selection": selection,
        "codec_validation": review_path,
    });
    let json = serde_json::to_string_pretty(&report)?;
    crate::interop::write_atomic(&args.out.join("status.json"), json.as_bytes())?;
    drop(lock);
    Ok(json)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recipe_without_decoded_token_weight_keeps_it_off() -> Result<()> {
        // A recipe written before the field existed parses with the term
        // off, and serializes back without the key (skip-if-none), so a
        // pinned recipe.json is unchanged.
        let recipe: Recipe = serde_json::from_str("{}")?;
        assert_eq!(recipe.decoded_token_weight, None);
        let written = serde_json::to_value(&recipe)?;
        assert!(
            written.get("decoded_token_weight").is_none(),
            "absent decoded_token_weight must not be recorded: {written}"
        );
        recipe.validate()?;
        Ok(())
    }

    #[test]
    fn recipe_decoded_token_weight_reaches_the_generator_config() -> Result<()> {
        let recipe = Recipe {
            decoded_token_weight: Some(0.5),
            ..Recipe::default()
        };
        recipe.validate()?;
        let pack = Pack {
            directory: PathBuf::from("pack"),
            manifest: Manifest {
                format: Some(1),
                prompt_width_tokens: 32,
                response_width_tokens: 64,
                vocab_size: 259,
                special_ids: SpecialTokens {
                    bos: 256,
                    eos: 257,
                    pad: 258,
                },
                corpus_hashes: BTreeMap::new(),
                tokenizer_sha256: "x".to_string(),
            },
            digest: "x".to_string(),
            prompt: 32,
            response: 64,
            vocab: 259,
            special: SpecialTokens {
                bos: 256,
                eos: 257,
                pad: 258,
            },
        };
        let config = recipe.generator(&pack, PathBuf::from("out"));
        assert_eq!(config.decoded_token_weight, Some(0.5));
        assert_eq!(
            config.loss_chunk_rows, None,
            "the decoded-token term turns loss chunking off (validator requires it)"
        );
        config.validate()?;
        let bad = Recipe {
            decoded_token_weight: Some(-0.5),
            ..Recipe::default()
        };
        assert!(bad.validate().is_err(), "a negative weight must be refused");
        Ok(())
    }
}
