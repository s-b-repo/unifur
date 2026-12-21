//! Cost, validation and greedy decoding for a causal NCM byte student.

/// The allocator `dblocks` installs, so a seeded run of this example
/// computes the same bits in every process: without it the CPU backend's
/// reciprocal depends on where each buffer happens to be allocated (see
/// [`diffusionblocks::experiment::run::SimdAlignedAllocator`]).
#[global_allocator]
static ALLOCATOR: diffusionblocks::experiment::run::SimdAlignedAllocator =
    diffusionblocks::experiment::run::SimdAlignedAllocator;

use std::{io::Read, path::PathBuf};

use anyhow::{ensure, Context, Result};
use burn::tensor::{Int, Tensor};
use burn_ndarray::NdArray;
use clap::Parser;
use diffusionblocks::{
    checkpoint::{self, TrainState},
    student::{GeometricStudent, LanguageBatch, StudentConfig},
    tokenizer::{ByteTokenizer, Special},
};
use serde::Deserialize;

type Cpu = NdArray<f32>;

#[derive(Parser)]
struct Args {
    #[arg(long)]
    config: PathBuf,
    #[arg(long)]
    checkpoint: Option<PathBuf>,
    #[arg(long, requires = "checkpoint")]
    validation: Option<PathBuf>,
}

#[derive(Deserialize)]
struct Request {
    prompt: String,
    max_new: usize,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let config: StudentConfig = serde_json::from_slice(&std::fs::read(args.config)?)?;
    let cost = config.cost()?;
    ensure!(
        config.ncm_concept_codes >= 2,
        "the causal NCM needs nested concept codebooks"
    );
    let Some(path) = args.checkpoint else {
        println!(
            "{}",
            serde_json::json!({
                "parameters": cost.total_params,
                "active_parameters_per_byte": cost.active_params,
                "concept_levels": config.geom_slots.ilog2() + 1,
            })
        );
        return Ok(());
    };
    let state = TrainState::for_model(&path)?.context("missing causal student checkpoint state")?;
    ensure!(
        state.kind == "student"
            && state.config.get("student_config") == Some(&serde_json::to_value(&config)?),
        "the checkpoint uses a different causal NCM architecture"
    );
    let device = Default::default();
    let model = checkpoint::load::<Cpu, _>(
        GeometricStudent::<Cpu>::new(&config, &device)?,
        &path,
        &device,
    )?;
    if let Some(validation) = args.validation {
        let rows = LanguageBatch::load(&validation, None, config.context, 0)?;
        let mut nll = 0.0;
        let mut tokens = 0;
        for row in 0..rows.len() {
            let length = rows
                .mask(row)
                .iter()
                .rposition(|&keep| keep > 0.0)
                .context("no completion mask")?
                + 1;
            let ids: Vec<i64> = rows.tokens(row)[..length]
                .iter()
                .copied()
                .map(i64::from)
                .collect();
            let input =
                Tensor::<Cpu, 1, Int>::from_ints(ids.as_slice(), &device).reshape([1, length]);
            let mask = Tensor::<Cpu, 1>::from_floats(&rows.mask(row)[..length], &device)
                .reshape([1, length]);
            let report = model.specialist_step_boxes(input, mask, &[None], 0.0)?;
            ensure!(
                report.completion_ce.is_finite(),
                "non-finite held-out completion loss"
            );
            tokens += report.tokens_counted;
            nll += f64::from(report.completion_ce) * report.tokens_counted as f64;
        }
        ensure!(tokens > 0, "no held-out response tokens");
        println!(
            "{}",
            serde_json::json!({
                "cases": rows.len(), "response_tokens": tokens, "completion_ce": nll / tokens as f64,
                "anti_cheat_rejected": rows.cheat_scan().dropped, "step": state.step,
            })
        );
        return Ok(());
    }

    let mut json = String::new();
    std::io::stdin().read_to_string(&mut json)?;
    let request: Request = serde_json::from_str(&json)?;
    let mut ids = vec![i64::from(Special::Bos.id())];
    ids.extend(
        ByteTokenizer::new()
            .encode(&request.prompt)
            .into_iter()
            .map(i64::from),
    );
    ensure!(
        request.max_new > 0 && ids.len() < config.context,
        "prompt and decode budget must fit the student's context"
    );
    let limit = request.max_new.min(config.context - ids.len());
    let mut bytes = Vec::with_capacity(limit);
    let mut terminated = false;
    let mut issue = None;
    for _ in 0..limit {
        let n = ids.len();
        let input = Tensor::<Cpu, 1, Int>::from_ints(ids.as_slice(), &device).reshape([1, n]);
        let next: i64 = model
            .forward(input)?
            .logits
            .narrow(1, n - 1, 1)
            .reshape([config.vocab_size])
            .argmax(0)
            .into_scalar();
        if next == i64::from(Special::Eos.id()) {
            terminated = true;
            break;
        }
        let Ok(byte) = u8::try_from(next) else {
            issue = Some("unexpected_special_token");
            break;
        };
        bytes.push(byte);
        ids.push(next);
    }
    let count = bytes.len();
    let answer = match String::from_utf8(bytes) {
        Ok(text) if issue.is_none() => Some(text),
        Ok(_) => None,
        Err(_) => {
            issue = Some("invalid_utf8");
            None
        }
    };
    println!(
        "{}",
        serde_json::json!({"answer": answer, "issue": issue, "response_bytes": count,
            "finish_reason": if terminated || issue.is_some() { "stop" } else { "length" }, "step": state.step,
            "concept_levels": config.geom_slots.ilog2() + 1, "refinement_steps": config.geom_refine_steps,
        })
    );
    Ok(())
}
