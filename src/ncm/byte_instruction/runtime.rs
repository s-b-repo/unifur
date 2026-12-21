//! Persistent native byte inference, continuation-aware evaluation, and laptop measurements.

use super::pack::{BytePack, Instruction, Stage, Turn};
use crate::ncm::generator::{CodeSampling, GenerateOptions, LoadedGenerator};
use crate::ncm::{tokenizer::NcmTokenizer, ConceptCodec as _};
use anyhow::{ensure, Context as _, Result};
use burn::tensor::backend::Backend;
use clap::Args;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::io::{BufRead as _, Write as _};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Args)]
pub struct GenerateArgs {
    /// A byte recipe run or exported inference bundle.
    #[arg(long)]
    pub model: PathBuf,
    #[arg(long)]
    pub prompt: String,
    #[arg(long, default_value_t = 16)]
    pub max_windows: usize,
    #[arg(long)]
    pub thinking_steps: Option<usize>,
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
}

#[derive(Debug, Clone, Args)]
pub struct ChatArgs {
    #[arg(long)]
    pub model: PathBuf,
    #[arg(long, default_value_t = 16)]
    pub max_windows: usize,
    /// Emit one structured result per input line, including termination status.
    #[arg(long)]
    pub jsonl: bool,
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
}

#[derive(Debug, Clone, Args)]
pub struct EvaluateArgs {
    #[arg(long)]
    pub model: PathBuf,
    #[arg(long)]
    pub pack: PathBuf,
    #[arg(long, default_value = "validation", value_parser = ["train", "validation", "test"])]
    pub split: String,
    #[arg(long)]
    pub out: PathBuf,
    #[arg(long, default_value_t = 16)]
    pub max_windows: usize,
    /// Inference ablation only; zero skips recurrent updates.
    #[arg(long)]
    pub thinking_steps: Option<usize>,
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
}

#[derive(Debug, Clone, Args)]
pub struct BenchmarkArgs {
    #[arg(long)]
    pub model: PathBuf,
    /// JSONL instruction records; benchmark questions, without consulting their labels.
    #[arg(long)]
    pub prompts: PathBuf,
    #[arg(long)]
    pub out: PathBuf,
    #[arg(long, default_value_t = 1)]
    pub warmup: usize,
    #[arg(long, default_value_t = 3)]
    pub repeats: usize,
    #[arg(long, default_value_t = 16)]
    pub max_windows: usize,
    /// Explicitly allow benchmarking in an unoptimized (debug) build;
    /// timings from such a build measure nothing about production.
    #[arg(long, default_value_t = false)]
    pub allow_debug_build: bool,
}

/// One real model response. Bytes are kept separately from lossy display text.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Response {
    pub bytes: Vec<u8>,
    pub text: String,
    pub terminated: bool,
    pub valid_utf8: bool,
    pub invalid_control: bool,
    pub windows: usize,
    pub level_calls: usize,
    pub recurrent_updates: usize,
    pub dropped_history_turns: usize,
    pub seconds: f64,
}

/// Models load once. Whole old dialogue turns may be evicted; a new question
/// must fit completely. Continuation windows use the same byte tail as packing.
pub struct Session<B: Backend<FloatElem = f32>> {
    codec: NcmTokenizer<B>,
    generator: LoadedGenerator<B>,
    device: B::Device,
    history: Vec<Turn>,
    pub(super) codec_sha256: String,
    pub(super) generator_sha256: String,
}

pub(super) fn fit_history(
    question: &str,
    history: &[Turn],
    width: usize,
) -> Result<(String, usize)> {
    ensure!(!question.trim().is_empty(), "question must be nonempty");
    let bare = super::pack::frame(question, &[]);
    ensure!(
        bare.len() <= width,
        "question needs {} bytes, checkpoint prompt width is {width}; no premise is truncated",
        bare.len()
    );
    let mut dropped = 0;
    let mut framed = super::pack::frame(question, history);
    while framed.len() > width && dropped < history.len() {
        dropped += 1;
        framed = super::pack::frame(question, &history[dropped..]);
    }
    Ok((framed, dropped))
}

impl<B: Backend<FloatElem = f32>> Session<B> {
    pub fn load(codec: &Path, generator: &Path, device: &B::Device) -> Result<Self> {
        let codec_sha256 = crate::checkpoint::file_sha256_hex(codec)?;
        let generator_sha256 = crate::checkpoint::file_sha256_hex(generator)?;
        let codec = crate::ncm::cli::load_tokenizer::<B>(codec, device)?;
        let generator = crate::ncm::generator::load_generator::<B>(generator, device)?;
        ensure!(
            codec.vocab_size() == crate::tokenizer::VOCAB_SIZE
                && codec.lexical_tokens() == Some(crate::ncm::byte_model::byte_specials()),
            "byte session needs a lexical 259-token codec with BOS/EOS/PAD 256/257/258"
        );
        ensure!(
            generator.tokenizer_sha256 == codec_sha256,
            "byte generator is bound to a different codec"
        );
        ensure!(
            generator.spec.config.prompt_len > 0
                && generator.spec.config.pad_id == usize::from(crate::tokenizer::Special::Pad.id()),
            "byte generator has an invalid prompt layout"
        );
        generator.model.check_codec(&codec)?;
        Ok(Self {
            codec,
            generator,
            device: device.clone(),
            history: Vec::new(),
            codec_sha256,
            generator_sha256,
        })
    }

    pub fn clear_history(&mut self) {
        self.history.clear();
    }

    pub fn answer(
        &self,
        question: &str,
        history: &[Turn],
        max_windows: usize,
        steps: Option<usize>,
        seed: u64,
    ) -> Result<Response> {
        ensure!(
            !question.trim().is_empty() && max_windows > 0,
            "question must be nonempty and max_windows positive"
        );
        let config = &self.generator.spec.config;
        let (framed, dropped) = fit_history(question, history, config.prompt_len)?;
        let mut context: Vec<u16> = framed.bytes().map(u16::from).collect();
        let started = std::time::Instant::now();
        let mut response = Response {
            bytes: Vec::new(),
            text: String::new(),
            terminated: false,
            valid_utf8: true,
            invalid_control: false,
            windows: 0,
            level_calls: 0,
            recurrent_updates: 0,
            dropped_history_turns: dropped,
            seconds: 0.0,
        };
        let mut relax = config.relax();
        if let Some(steps) = steps {
            relax.steps = steps;
            if steps == 0 {
                relax.adaptive = None;
            }
        }
        for index in 0..max_windows {
            let options = GenerateOptions {
                codes: CodeSampling::greedy(),
                token_temperature: 0.0,
                mbr_samples: 1,
                seed: crate::train::step_seed(seed, index),
                relax,
                record_thoughts: false,
            };
            let prompt = crate::ncm::generator::prompt_tensor::<B>(
                &context,
                config.prompt_len,
                config.pad_id,
                1,
                &self.device,
            );
            let output = crate::ncm::generator::generate_ablation_with_lexical_stop(
                &self.generator.model,
                &self.codec,
                Some(prompt),
                1,
                &options,
                crate::ncm::instruction::LexicalStop::Natural,
            )?;
            response.windows += 1;
            response.level_calls += output.nfe_total;
            response.recurrent_updates += output.trunk_evals;
            let row = output
                .tokens
                .first()
                .context("byte model generated no row")?;
            ensure!(
                row.len() == self.codec.schedule().seq_len(),
                "byte model generated a wrong-width window"
            );
            let mut stopped = false;
            for &token in row {
                if token == u32::from(crate::tokenizer::Special::Eos.id()) {
                    response.terminated = true;
                    stopped = true;
                    break;
                }
                match u8::try_from(token) {
                    Ok(byte) => {
                        response.bytes.push(byte);
                        context.push(u16::from(byte));
                    }
                    // audit-allow: non-byte predictions are returned as invalid_control in the response
                    Err(_) => {
                        response.invalid_control = true;
                        stopped = true;
                        break;
                    }
                }
            }
            if stopped {
                break;
            }
            if context.len() > config.prompt_len {
                context = context.split_off(context.len() - config.prompt_len);
            }
        }
        response.valid_utf8 = std::str::from_utf8(&response.bytes).is_ok();
        response.text = String::from_utf8_lossy(&response.bytes).into_owned();
        response.seconds = started.elapsed().as_secs_f64();
        Ok(response)
    }

    pub fn chat(&mut self, question: &str, max_windows: usize, seed: u64) -> Result<Response> {
        let response = self.answer(question, &self.history, max_windows, None, seed)?;
        if response.terminated && response.valid_utf8 && !response.invalid_control {
            self.history.drain(..response.dropped_history_turns);
            self.history.push(Turn {
                question: question.to_string(),
                answer: response.text.clone(),
            });
        }
        Ok(response)
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(super) struct Scores {
    pub cases: usize,
    pub exact: usize,
    pub matching_bytes: usize,
    pub reference_bytes: usize,
    pub terminated: usize,
    pub valid_utf8: usize,
    pub invalid_controls: usize,
    pub flip_pairs: usize,
    pub strict_flips: usize,
    pub hold_pairs: usize,
    pub correct_holds: usize,
    pub spurious_changes: usize,
}

impl Scores {
    pub(super) fn exact_rate(&self) -> Result<f64> {
        fraction(self.exact, self.cases)
    }
    pub(super) fn flip_rate(&self) -> Result<f64> {
        fraction(self.strict_flips, self.flip_pairs)
    }
    pub(super) fn hold_rate(&self) -> Result<f64> {
        fraction(self.correct_holds, self.hold_pairs)
    }
}

fn fraction(a: usize, b: usize) -> Result<f64> {
    if b == 0 {
        Ok(0.0)
    } else {
        Ok(
            f64::from(u32::try_from(a).context("too many correct evaluation cases")?)
                / f64::from(u32::try_from(b).context("too many evaluation cases")?),
        )
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct Prediction {
    pub id: String,
    pub family: String,
    pub expected: String,
    pub expected_answer: String,
    pub answer: Option<String>,
    pub response: Response,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct Evaluation {
    pub split: String,
    pub stage: String,
    pub independent_groups: usize,
    pub reference_over_budget: usize,
    pub pack_sha256: String,
    pub codec_sha256: String,
    pub generator_sha256: String,
    pub thinking_steps: Option<usize>,
    pub configured_thinking_steps: usize,
    pub scores: Scores,
    pub families: BTreeMap<String, Scores>,
    pub predictions: Vec<Prediction>,
    pub median_seconds: f64,
    pub p95_seconds: f64,
    pub peak_rss_kib: Option<u64>,
}

pub(super) fn percentile(times: &[f64], percent: u32) -> Result<f64> {
    ensure!(
        !times.is_empty() && times.iter().all(|time| time.is_finite() && *time >= 0.0),
        "latency samples must be finite and nonempty"
    );
    ensure!(
        (1..=100).contains(&percent),
        "percentile must be in 1..=100"
    );
    let mut values = times.to_vec();
    values.sort_by(f64::total_cmp);
    let index = values
        .len()
        .checked_mul(usize::try_from(percent)?)
        .context("percentile index overflow")?
        .div_ceil(100)
        .saturating_sub(1)
        .min(values.len() - 1);
    Ok(values[index])
}

pub(super) fn peak_rss() -> Result<Option<u64>> {
    let text = match std::fs::read_to_string("/proc/self/status") {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error).context("read process memory measurement"),
    };
    text.lines()
        .find_map(|line| line.strip_prefix("VmHWM:"))
        .map(|value| {
            value
                .split_whitespace()
                .next()
                .context("VmHWM has no value")?
                .parse()
                .context("invalid VmHWM")
        })
        .transpose()
}

fn observe(scores: &mut Scores, prediction: &Prediction) {
    scores.cases += 1;
    scores.reference_bytes += prediction.expected.len();
    scores.matching_bytes += prediction
        .response
        .bytes
        .iter()
        .zip(prediction.expected.as_bytes())
        .filter(|(actual, expected)| actual == expected)
        .count();
    scores.exact += usize::from(
        prediction.response.terminated
            && prediction.response.valid_utf8
            && !prediction.response.invalid_control
            && prediction.response.bytes == prediction.expected.as_bytes(),
    );
    scores.terminated += usize::from(prediction.response.terminated);
    scores.valid_utf8 += usize::from(prediction.response.valid_utf8);
    scores.invalid_controls += usize::from(prediction.response.invalid_control);
}

/// Attribute each pair to the unperturbed question's family.
pub(super) fn pair_scores(
    records: &[Instruction],
    predictions: &[Prediction],
    scores: &mut Scores,
    families: &mut BTreeMap<String, Scores>,
) -> Result<()> {
    let mut pairs: BTreeMap<&str, (bool, Option<usize>, Option<usize>)> = BTreeMap::new();
    for (index, record) in records.iter().enumerate() {
        for member in &record.pairs {
            let entry = pairs.entry(&member.id).or_insert((member.flip, None, None));
            let side = if member.perturbed {
                &mut entry.2
            } else {
                &mut entry.1
            };
            ensure!(
                side.replace(index).is_none(),
                "pair {} repeats an evaluation side",
                member.id
            );
        }
    }
    for (id, (flip, a, b)) in pairs {
        let a = a.with_context(|| format!("pair {id} has no original"))?;
        let b = b.with_context(|| format!("pair {id} has no perturbed side"))?;
        let original = predictions.get(a).context("missing original prediction")?;
        let perturbed = predictions.get(b).context("missing perturbed prediction")?;
        let both = original.answer.as_deref() == Some(records[a].answer.as_str())
            && perturbed.answer.as_deref() == Some(records[b].answer.as_str());
        let changed = matches!((&original.answer, &perturbed.answer), (Some(a), Some(b)) if a != b);
        let family = families
            .get_mut(&records[a].family)
            .context("missing original question's evaluation family")?;
        for totals in [&mut *scores, family] {
            if flip {
                totals.flip_pairs += 1;
                totals.strict_flips += usize::from(both);
            } else {
                totals.hold_pairs += 1;
                totals.correct_holds += usize::from(both);
                totals.spurious_changes += usize::from(changed);
            }
        }
    }
    Ok(())
}

pub(super) fn evaluate<B: Backend<FloatElem = f32>>(
    session: &Session<B>,
    pack: &BytePack,
    split: &str,
    stage: &Stage,
    controls: (usize, Option<usize>, u64),
    limit_groups: Option<usize>,
) -> Result<Evaluation> {
    let mut records = pack.records(split)?;
    if let Some(limit) = limit_groups {
        ensure!(limit > 0, "validation group limit must be positive");
        let mut groups: BTreeMap<String, std::collections::BTreeSet<String>> = BTreeMap::new();
        for record in &records {
            groups
                .entry(record.family.clone())
                .or_default()
                .insert(record.group.clone());
        }
        let selected: std::collections::BTreeSet<_> = groups
            .values()
            .flat_map(|groups| groups.iter().take(limit).cloned())
            .collect();
        records.retain(|record| selected.contains(&record.group));
    }
    ensure!(
        session.generator.spec.config.prompt_len == pack.manifest.prompt_bytes
            && session.codec.schedule().seq_len() == pack.manifest.response_bytes,
        "model layout differs from byte evaluation pack"
    );
    let (max_windows, thinking_steps, seed) = controls;
    let response_budget = max_windows
        .checked_mul(pack.manifest.response_bytes)
        .context("evaluation response budget overflow")?;
    let reference_over_budget = records
        .iter()
        .filter(|record| stage.response(record).len().saturating_add(1) > response_budget)
        .count();
    let mut scores = Scores::default();
    let mut families = BTreeMap::new();
    let mut predictions = Vec::new();
    for record in &records {
        let response = session.answer(
            &record.prompt,
            &record.history,
            max_windows,
            thinking_steps,
            seed,
        )?;
        let answer = if response.terminated && response.valid_utf8 && !response.invalid_control {
            Some(if stage.trace_steps == Some(0) || record.trace.is_empty() {
                response.text.clone()
            } else {
                response
                    .text
                    .rsplit_once("\nAnswer:\n")
                    .map_or_else(String::new, |(_, answer)| answer.to_string())
            })
        } else {
            None
        };
        let prediction = Prediction {
            id: record.id.clone(),
            family: record.family.clone(),
            expected: stage.response(record),
            expected_answer: record.answer.clone(),
            answer,
            response,
        };
        observe(&mut scores, &prediction);
        observe(
            families.entry(record.family.clone()).or_default(),
            &prediction,
        );
        predictions.push(prediction);
    }
    pair_scores(&records, &predictions, &mut scores, &mut families)?;
    let times: Vec<_> = predictions
        .iter()
        .map(|prediction| prediction.response.seconds)
        .collect();
    Ok(Evaluation {
        split: split.to_string(),
        stage: stage.name.clone(),
        independent_groups: records
            .iter()
            .map(|record| &record.group)
            .collect::<std::collections::BTreeSet<_>>()
            .len(),
        reference_over_budget,
        pack_sha256: pack.digest.clone(),
        codec_sha256: session.codec_sha256.clone(),
        generator_sha256: session.generator_sha256.clone(),
        thinking_steps,
        configured_thinking_steps: session.generator.spec.config.thinking_steps,
        scores,
        families,
        predictions,
        median_seconds: percentile(&times, 50)?,
        p95_seconds: percentile(&times, 95)?,
        peak_rss_kib: peak_rss()?,
    })
}

pub(super) fn run_evaluate<B: Backend<FloatElem = f32>>(
    args: &EvaluateArgs,
    device: &B::Device,
) -> Result<String> {
    let pack = BytePack::load(&args.pack)?;
    let (codec, generator) = super::train::model_paths(&args.model)?;
    let session = Session::<B>::load(&codec, &generator, device)?;
    let stage = pack
        .manifest
        .stages
        .last()
        .context("pack has no final stage")?;
    let report = evaluate(
        &session,
        &pack,
        &args.split,
        stage,
        (args.max_windows, args.thinking_steps, args.seed),
        None,
    )?;
    let text = serde_json::to_string_pretty(&report)?;
    crate::interop::write_atomic(&args.out, text.as_bytes())?;
    Ok(text)
}

pub(super) fn run_generate<B: Backend<FloatElem = f32>>(
    args: &GenerateArgs,
    device: &B::Device,
) -> Result<String> {
    let (codec, generator) = super::train::model_paths(&args.model)?;
    let session = Session::<B>::load(&codec, &generator, device)?;
    serde_json::to_string_pretty(&session.answer(
        &args.prompt,
        &[],
        args.max_windows,
        args.thinking_steps,
        args.seed,
    )?)
    .map_err(Into::into)
}

pub(super) fn run_chat<B: Backend<FloatElem = f32>>(
    args: &ChatArgs,
    device: &B::Device,
) -> Result<String> {
    let (codec, generator) = super::train::model_paths(&args.model)?;
    let mut session = Session::<B>::load(&codec, &generator, device)?;
    let stdin = std::io::stdin();
    let mut output = std::io::BufWriter::new(std::io::stdout().lock());
    for (index, line) in stdin.lock().lines().enumerate() {
        let question = line?;
        if question == "/reset" {
            session.clear_history();
            continue;
        }
        if question.trim().is_empty() {
            continue;
        }
        let answer = session.chat(
            &question,
            args.max_windows,
            crate::train::step_seed(args.seed, index),
        )?;
        if args.jsonl {
            serde_json::to_writer(&mut output, &answer)?;
            output.write_all(b"\n")?;
        } else {
            writeln!(output, "{}", answer.text)?;
        }
        output.flush()?;
    }
    Ok(String::new())
}

pub(super) fn run_benchmark<B: Backend<FloatElem = f32>>(
    args: &BenchmarkArgs,
    device: &B::Device,
) -> Result<String> {
    ensure!(
        !cfg!(debug_assertions) || args.allow_debug_build,
        "byte benchmarking requires an optimized release build (or --allow-debug-build for a tiny test fixture)"
    );
    ensure!(
        args.repeats > 0 && args.max_windows > 0,
        "repeats and max_windows must be positive"
    );
    let records = super::pack::read_records(&args.prompts)?;
    let (codec, generator) = super::train::model_paths(&args.model)?;
    let started = std::time::Instant::now();
    let session = Session::<B>::load(&codec, &generator, device)?;
    let load_seconds = started.elapsed().as_secs_f64();
    for index in 0..args.warmup {
        let record = &records[index % records.len()];
        session.answer(&record.prompt, &record.history, args.max_windows, None, 42)?;
    }
    let mut samples = Vec::new();
    for _ in 0..args.repeats {
        for record in &records {
            samples.push(session.answer(
                &record.prompt,
                &record.history,
                args.max_windows,
                None,
                42,
            )?);
        }
    }
    let times: Vec<_> = samples.iter().map(|response| response.seconds).collect();
    let total_seconds: f64 = times.iter().sum();
    let bytes: usize = samples.iter().map(|response| response.bytes.len()).sum();
    let output_bytes =
        f64::from(u32::try_from(bytes).context("benchmark output exceeds u32::MAX bytes")?);
    let report = serde_json::json!({"format":"unifur-byte-benchmark/1", "backend":std::any::type_name::<B>(), "codec_sha256":session.codec_sha256, "generator_sha256":session.generator_sha256, "load_seconds":load_seconds, "prompts":records.len(), "repeats":args.repeats, "samples":samples.len(), "median_seconds":percentile(&times,50)?, "p95_seconds":percentile(&times,95)?, "total_seconds":total_seconds, "output_bytes":bytes, "bytes_per_second":if total_seconds > 0.0 { Some(output_bytes / total_seconds) } else { None }, "terminated":samples.iter().filter(|response| response.terminated).count(), "peak_rss_kib":peak_rss()?, "responses":samples});
    let text = serde_json::to_string_pretty(&report)?;
    crate::interop::write_atomic(&args.out, text.as_bytes())?;
    Ok(text)
}
