//! Byte-native instruction training, staged reasoning and laptop inference.
//!
//! `ncm byte curriculum` emits oracle-labelled flip/hold questions in three
//! families, holding out longer chains and numeric ranges. `ncm byte pack`
//! also accepts external instruction JSONL with explicit split groups.
//! Every question is complete, every byte retains its value, and long targets
//! become continuation rows with exactly the prompt tail inference will use.
//! Trace budgets decrease by stage; the codec is trained once and frozen.
//!
//! `ncm byte train --config recipe.json --pack PACK --out RUN` uses the native
//! trainers, saves a pinned recipe and validation selection, and resumes each
//! phase's optimizer and RNG after interruption. `--stop-after` limits updates
//! in an invocation without changing the planned schedules. An independently
//! trained single-step arm provides a comparison; reported matrix work decides
//! whether the budgets match. Test evaluation never selects a checkpoint.
//!
//! `ncm byte export` writes a portable inference bundle without optimizer files.
//! `generate`, `chat`, `evaluate`, `qualify` and `benchmark` load native byte
//! weights and never substitute a symbolic answer. A failed quality requirement
//! stays failed; successful pipeline execution makes no reasoning-quality claim.

mod curriculum;
mod import_data;
mod pack;
mod runtime;
mod train;

pub use curriculum::CurriculumArgs;
pub use import_data::ImportArgs;
pub use pack::{Instruction, PackArgs, PairMembership, Stage, Turn};
pub use runtime::{BenchmarkArgs, ChatArgs, EvaluateArgs, GenerateArgs, Response, Session};
pub use train::{ExportArgs, QualifyArgs, Recipe, Requirements, TrainArgs};

use anyhow::Result;
use burn::tensor::backend::Backend;
use clap::Subcommand;

#[derive(Debug, Clone, Subcommand)]
pub enum ByteAction {
    /// Pack complete byte questions and continuation-aware responses from JSONL.
    Pack(PackArgs),
    /// Import existing instruction JSONL, retaining provenance and whole split groups.
    Import(ImportArgs),
    /// Generate independent logical, arithmetic and short-program curricula.
    Curriculum(CurriculumArgs),
    /// Train or resume every stage and the independent single-step comparison.
    Train(TrainArgs),
    /// Score complete neural responses and generic flip/hold pairs.
    Evaluate(EvaluateArgs),
    /// Score the fixed selected models on independent test data.
    Qualify(QualifyArgs),
    /// Export inference weights and hashes without training optimizer state.
    Export(ExportArgs),
    /// Generate a bounded multi-window answer using byte-native stopping.
    Generate(GenerateArgs),
    /// Keep one model loaded for newline-delimited conversational turns.
    Chat(ChatArgs),
    /// Measure load time, all response latencies and peak process memory.
    Benchmark(BenchmarkArgs),
}

pub(super) fn run<B: Backend<FloatElem = f32>>(
    action: ByteAction,
    device: &B::Device,
    progress: &mut dyn FnMut(&str),
) -> Result<String> {
    match action {
        ByteAction::Pack(args) => pack::build(&args),
        ByteAction::Import(args) => import_data::run(&args),
        ByteAction::Curriculum(args) => curriculum::generate(&args),
        ByteAction::Train(args) => train::run::<B>(&args, device, progress),
        ByteAction::Evaluate(args) => runtime::run_evaluate::<B>(&args, device),
        ByteAction::Qualify(args) => train::run_qualify::<B>(&args, device),
        ByteAction::Export(args) => train::run_export::<B>(&args, device),
        ByteAction::Generate(args) => runtime::run_generate::<B>(&args, device),
        ByteAction::Chat(args) => runtime::run_chat::<B>(&args, device),
        ByteAction::Benchmark(args) => runtime::run_benchmark::<B>(&args, device),
    }
}

pub(super) fn is_pack(directory: &std::path::Path) -> Result<bool> {
    pack::is_pack(directory)
}

pub(super) fn recipe(
    args: &super::workflow::RecipeArgs,
    device: &burn_ndarray::NdArrayDevice,
    progress: &mut dyn FnMut(&str),
) -> Result<String> {
    train::run::<burn_ndarray::NdArray<f32>>(
        &TrainArgs {
            config: args.config.clone(),
            pack: args.pack.clone(),
            out: args.out.clone(),
            stop_after: None,
            allow_debug_build: false,
        },
        device,
        progress,
    )
}

pub(super) fn evaluate_instruction_pack(
    args: &super::workflow::EvaluateArgs,
    device: &burn_ndarray::NdArrayDevice,
) -> Result<String> {
    anyhow::ensure!(args.limit.is_none() && !args.diagnostics && !args.coarse_levels && args.parallel_thinking.is_none(), "byte packs use complete continuation-aware evaluation; use ncm byte evaluate for byte depth controls");
    let pack = pack::BytePack::load(&args.pack)?;
    if args.codec_only {
        train::verify_codec::<burn_ndarray::NdArray<f32>>(&args.tokenizer, &pack, device)?;
        let text = serde_json::to_string_pretty(
            &serde_json::json!({"codec_exact":true,"pack_sha256":pack.digest,"tokenizer_sha256":crate::checkpoint::file_sha256_hex(&args.tokenizer)?}),
        )?;
        if let Some(out) = &args.out {
            crate::interop::write_atomic(out, text.as_bytes())?;
        }
        return Ok(text);
    }
    let generator = args
        .generator
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("byte evaluation needs a generator"))?;
    let session = Session::<burn_ndarray::NdArray<f32>>::load(&args.tokenizer, generator, device)?;
    let stage = pack
        .manifest
        .stages
        .last()
        .ok_or_else(|| anyhow::anyhow!("byte pack has no answer stage"))?;
    let split = match args.split {
        super::workflow::Split::Validation => "validation",
        super::workflow::Split::Test => "test",
    };
    let report = runtime::evaluate(&session, &pack, split, stage, (16, None, 42), None)?;
    let text = serde_json::to_string_pretty(&report)?;
    if let Some(out) = &args.out {
        crate::interop::write_atomic(out, text.as_bytes())?;
    }
    Ok(text)
}

/// Exact certificates for byte framing, trace scheduling and continuation stopping.
pub fn certificate_checks() -> Result<Vec<crate::verify::Certificate>> {
    use super::{ConceptCodec as _, SoftConceptCodec as _};
    let record = Instruction {
        id: "fixture".to_string(),
        group: "fixture".to_string(),
        prompt: "Compute.".to_string(),
        answer: "café 🦀\n".to_string(),
        family: "fixture".to_string(),
        trace: vec!["First step.".to_string(), "Second step.".to_string()],
        history: Vec::new(),
        pairs: Vec::new(),
        provenance: serde_json::Value::Null,
    };
    let stages = pack::parse_stages("all,1,0")?;
    let mut framing = 0u32;
    for stage in &stages {
        let rows = pack::rows(&record, stage, 64, 4)?;
        let expected = stage.response(&record);
        let mut contents = Vec::new();
        let mut previous: Option<&[u16]> = None;
        let mut ends = 0;
        for row in &rows {
            if let Some(previous) = previous {
                let mut tail = previous[..64].to_vec();
                tail.extend_from_slice(&previous[64..]);
                framing += u32::from(row[..64] != tail[tail.len() - 64..]);
            }
            for &id in &row[64..] {
                if id == crate::tokenizer::Special::Eos.id() {
                    ends += 1;
                } else if id < 256 {
                    contents.push(u8::try_from(id)?);
                }
            }
            previous = Some(row);
        }
        framing += u32::from(contents != expected.as_bytes() || ends != 1);
    }
    let mut logits = vec![-10.0f32; 3 * crate::tokenizer::VOCAB_SIZE];
    for row in logits.chunks_exact_mut(crate::tokenizer::VOCAB_SIZE) {
        row[usize::from(b'a')] = 2.0;
    }
    let specials = crate::ncm::byte_model::byte_specials();
    let natural = crate::ncm::instruction::lexical_row_with_stop(
        &logits,
        crate::tokenizer::VOCAB_SIZE,
        specials,
        crate::ncm::instruction::LexicalStop::Natural,
    )?;
    let mut stopping = u32::from(natural != vec![u32::from(b'a'); 3]);
    logits[crate::tokenizer::VOCAB_SIZE + usize::from(specials.eos)] = 3.0;
    let natural = crate::ncm::instruction::lexical_row_with_stop(
        &logits,
        crate::tokenizer::VOCAB_SIZE,
        specials,
        crate::ncm::instruction::LexicalStop::Natural,
    )?;
    stopping += u32::from(
        natural
            != vec![
                u32::from(b'a'),
                u32::from(specials.eos),
                u32::from(specials.pad),
            ],
    );
    let numeric = curriculum::solve_numeric(
        "Start at 9; add 3; multiply by 4; return the value. A spare number is 123.",
    )?;
    let py_orig = curriculum::solve_code(
        "def compute(x):\n    # tag: 11\n    acc = 5\n    for i in range(3):\n        acc += x + i\n    return acc\n# Evaluate compute(4)",
    )?;
    let py_hold = curriculum::solve_code(
        "def compute(x):\n    # tag: 99\n    acc = 5\n    for i in range(3):\n        acc += x + i\n    return acc\n# Evaluate compute(4)",
    )?;
    let rs_flip = curriculum::solve_code(
        "fn compute(x: i64) -> i64 {\n    // tag: 11\n    let mut acc = 5;\n    for i in 0..3 {\n        acc -= x + i;\n    }\n    acc\n}\n// Evaluate compute(4)",
    )?;
    let code_oracle = u32::from(py_orig.0 != 20 || py_hold.0 != 20 || rs_flip.0 != -10);
    let scheduling = u32::from(
        stages.len() != 3
            || !stages[0].response(&record).contains("Second step.")
            || stages[1].response(&record).contains("Second step.")
            || stages[2].response(&record) != record.answer,
    );
    let latency = (runtime::percentile(&[5.0, 1.0, 3.0, 2.0, 4.0], 50)? - 3.0).abs()
        + (runtime::percentile(&[5.0, 1.0, 3.0, 2.0, 4.0], 95)? - 5.0).abs();
    let mut scheduled = Vec::new();
    let mut step = 0usize;
    for allowance in [1, 3, 2, 5].into_iter().cycle().take(40) {
        if step == 20 {
            break;
        }
        step = train::next_stop(step, 7, 20, allowance)?;
        if step.is_multiple_of(7) || step == 20 {
            scheduled.push(step);
        }
    }
    let codec_config = super::tokenizer::NcmTokenizerConfig {
        vocab: 12,
        codebook_size: 12,
        latent_dim: 8,
        heads: 2,
        encoder_blocks: 0,
        schedule: super::LevelSchedule::new(vec![1, 2, 4])?,
        ..super::tokenizer::NcmTokenizerConfig::tiny()?
    };
    let codec = super::tokenizer::NcmTokenizer::<
        burn_autodiff::Autodiff<burn_ndarray::NdArray<f32>>,
    >::new(&codec_config, &Default::default())?
    .into_lexical(super::instruction::SpecialTokens {
        bos: 9,
        eos: 10,
        pad: 11,
    })?;
    let matrix_work = (codec
        .encoding_matmul_flops()
        .ok_or_else(|| anyhow::anyhow!("lexical encoder cost is unaccounted"))?
        - 1472.0)
        .abs()
        + (codec
            .decoded_loss_matmul_flops(2)
            .ok_or_else(|| anyhow::anyhow!("lexical decoded loss cost is unaccounted"))?
            - 4096.0)
            .abs();
    Ok(vec![
        crate::verify::Certificate {group:"ncm-byte",name:"byte_instruction_continuations_reassemble_the_original_response",theorem:"At every trace stage, continuation rows preserve every UTF-8 byte, contain exactly one EOS, and use precisely the tail of the preceding prompt plus content as their next prompt.",residual:f64::from(framing),tolerance:0.0},
        crate::verify::Certificate {group:"ncm-byte",name:"byte_instruction_trace_schedule_removes_only_the_requested_steps",theorem:"The full, one-step and answer-only stages retain the requested trace prefix and leave the final answer unchanged.",residual:f64::from(scheduling),tolerance:0.0},
        crate::verify::Certificate {group:"ncm-byte",name:"byte_natural_stopping_does_not_invent_an_eos",theorem:"A lexical window continues when EOS loses at every position, and ends exactly where EOS wins, padding only the positions after that end.",residual:f64::from(stopping),tolerance:0.0},
        crate::verify::Certificate {group:"ncm-byte",name:"byte_numeric_oracle_executes_the_rendered_program",theorem:"Re-parsing start 9, add 3 and multiply by 4 yields 48 independently of the unused spare number.",residual:f64::from(u8::from(numeric.0!=48)),tolerance:0.0},
        crate::verify::Certificate {group:"ncm-byte",name:"byte_code_oracle_executes_rendered_python_and_rust",theorem:"Re-parsing rendered Python and Rust compute(4) loops yields 20 under += regardless of comment tag and -10 under -=.",residual:f64::from(code_oracle),tolerance:0.0},
        crate::verify::Certificate {group:"ncm-byte",name:"byte_latency_percentiles_use_all_updates_and_nearest_rank",theorem:"For the five measured update durations 1,2,3,4,5, nearest-rank median is 3 and p95 is 5 irrespective of sample order.",residual:latency.abs(),tolerance:0.0},
        crate::verify::Certificate {group:"ncm-byte",name:"byte_pause_preserves_the_validation_selection_schedule",theorem:"A 20-update stage validated every seven updates selects at 7,14,20 even when paused after arbitrary one-, three-, two-, and five-update invocation budgets.",residual:f64::from(u8::from(scheduled != [7,14,20])),tolerance:0.0},
        crate::verify::Certificate {group:"ncm-byte",name:"byte_frozen_lexical_loss_counts_input_backward_matrix_work",theorem:"For lengths 1,2,4, width 8 and 12 codes/tokens, lexical encoding costs 1472 matrix FLOPs (no finest nearest-code search); finest soft mixture, lift and token projection cost 4096 including frozen-weight input backward.",residual:matrix_work,tolerance:0.0},
    ])
}

#[cfg(test)]
mod tests;
