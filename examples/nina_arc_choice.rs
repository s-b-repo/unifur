//! Rank only the available answer bytes from the geometric student.
//!
//! Each stdin item returns the raw logits of the letters `A..` (or
//! `logit(Y) - logit(N)` for a claim). An item with `"log_probs": true`
//! returns the same letters' log-probabilities over the full vocabulary.
//! `nina_science_eval prepare` writes this input format.

/// The allocator `dblocks` installs, so a seeded run of this example
/// computes the same bits in every process: without it the CPU backend's
/// reciprocal depends on where each buffer happens to be allocated (see
/// [`diffusionblocks::experiment::run::SimdAlignedAllocator`]).
#[global_allocator]
static ALLOCATOR: diffusionblocks::experiment::run::SimdAlignedAllocator =
    diffusionblocks::experiment::run::SimdAlignedAllocator;

use std::{io::Read, path::PathBuf};

use anyhow::{ensure, Context, Result};
use burn::serde::Deserialize;
use burn::tensor::{Int, Tensor};
use burn_ndarray::NdArray;
use clap::Parser;
use diffusionblocks::{
    checkpoint::{self, TrainState},
    student::{GeometricStudent, StudentConfig},
    tokenizer::{ByteTokenizer, Special},
};

type Cpu = NdArray<f32>;

#[derive(Parser)]
struct Args {
    #[arg(long)]
    config: PathBuf,
    #[arg(long)]
    checkpoint: PathBuf,
}

#[derive(Deserialize)]
#[serde(crate = "burn::serde")]
struct Item {
    prompt: String,
    choices: usize,
    #[serde(default)]
    claim: bool,
    /// Opt-in: return the letters' log-probabilities normalized over the
    /// full byte vocabulary instead of raw logits. Absent or false keeps
    /// the raw-logit output.
    #[serde(default)]
    log_probs: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let config: StudentConfig = serde_json::from_slice(&std::fs::read(args.config)?)?;
    let state = TrainState::for_model(&args.checkpoint)?.context("missing student state")?;
    ensure!(
        state.kind == "student"
            && state.config["student_config"] == serde_json::to_value(&config)?
            && config.ncm_concept_codes >= 2,
        "incompatible byte NCM checkpoint"
    );
    let device = Default::default();
    let model = checkpoint::load(
        GeometricStudent::<Cpu>::new(&config, &device)?,
        &args.checkpoint,
        &device,
    )?;
    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input)?;
    let items: Vec<Item> = serde_json::from_str(&input)?;
    let tokenizer = ByteTokenizer::new();
    let mut scores = Vec::with_capacity(items.len());
    for item in items {
        ensure!((2..=8).contains(&item.choices), "expected 2–8 choices");
        let mut ids = vec![i64::from(Special::Bos.id())];
        ids.extend(tokenizer.encode(&item.prompt).into_iter().map(i64::from));
        let len = ids.len();
        ensure!(len < config.context, "question exceeded byte context");
        let tensor = Tensor::<Cpu, 1, Int>::from_ints(ids.as_slice(), &device).reshape([1, len]);
        let logits = model.forward(tensor)?.logits.narrow(1, len - 1, 1);
        let logits = if item.claim {
            ensure!(
                !item.log_probs,
                "log_probs applies to letter choices, not claims"
            );
            let yes: f32 = logits.clone().narrow(2, usize::from(b'Y'), 1).into_scalar();
            let no: f32 = logits.narrow(2, usize::from(b'N'), 1).into_scalar();
            vec![yes - no]
        } else {
            let logits = if item.log_probs {
                burn::tensor::activation::log_softmax(logits, 2)
            } else {
                logits
            };
            logits
                .narrow(2, usize::from(b'A'), item.choices)
                .reshape([item.choices])
                .into_data()
                .to_vec::<f32>()?
        };
        ensure!(
            logits.iter().all(|score| score.is_finite()),
            "invalid choice logits"
        );
        scores.push(logits);
    }
    println!("{}", serde_json::to_string(&scores)?);
    Ok(())
}
