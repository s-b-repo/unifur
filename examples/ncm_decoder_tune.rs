//! Tune a codec decoder against frozen quantization and residual lifts.

use std::path::PathBuf;

use anyhow::{ensure, Context, Result};
use burn::module::AutodiffModule;
use burn::tensor::{backend::Backend, Int, Tensor};
use burn_autodiff::Autodiff;
use burn_ndarray::NdArray;
use burn_optim::{adaptor::OptimizerAdaptor, AdamW, AdamWConfig, GradientsParams, Optimizer};
use clap::Parser;
use diffusionblocks::ncm::generator::{
    generate_levels, load_generator, CodeSampling, ConceptFieldLm,
};
use diffusionblocks::{
    checkpoint, corpus::TokenCorpus, ncm::tokenizer::NcmTokenizer, ncm::ConceptCodec,
};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha12Rng;

/// The allocator `dblocks` installs, so a seeded run of this example computes
/// the same bits in every process and the same bits as the `dblocks` command
/// it mirrors: without it the CPU backend's reciprocal depends on where each
/// buffer happens to be allocated (see
/// [`diffusionblocks::experiment::run::SimdAlignedAllocator`]).
#[global_allocator]
static ALLOCATOR: diffusionblocks::experiment::run::SimdAlignedAllocator =
    diffusionblocks::experiment::run::SimdAlignedAllocator;

type B = Autodiff<NdArray<f32>>;
type DecoderOptimizer = OptimizerAdaptor<AdamW, NcmTokenizer<B>, B>;
type OptimizerRecord = <DecoderOptimizer as Optimizer<NcmTokenizer<B>, B>>::Record;

#[derive(Parser)]
struct Args {
    #[arg(long)]
    codec: PathBuf,
    #[arg(long)]
    corpus: PathBuf,
    #[arg(long)]
    out: PathBuf,
    #[arg(long)]
    resume: Option<PathBuf>,
    /// Include greedy prefixes produced by the original, frozen generator.
    #[arg(long)]
    generator: Option<PathBuf>,
    #[arg(long)]
    pad_id: usize,
    #[arg(long)]
    eos_id: usize,
    #[arg(long, default_value_t = 600)]
    steps: usize,
    #[arg(long, default_value_t = 6)]
    batch_size: usize,
    #[arg(long, default_value_t = 0.0005)]
    lr: f64,
    #[arg(long, default_value_t = 0.05)]
    pad_weight: f32,
    #[arg(long, default_value_t = 420)]
    seed: u64,
}

type Cpu = NdArray<f32>;

fn generated_codes(
    generator: &diffusionblocks::ncm::generator::LoadedGenerator<Cpu>,
    codec: &NcmTokenizer<Cpu>,
    prompt: Tensor<Cpu, 2, Int>,
    batch: usize,
) -> Result<Vec<Tensor<B, 2, Int>>> {
    let model = ConceptFieldLm::new(&generator.model, codec, generator.spec.config.relax())?;
    let prediction = generate_levels(
        &model,
        codec,
        Some(prompt),
        batch,
        &CodeSampling::greedy(),
        false,
        &mut ChaCha12Rng::seed_from_u64(0),
    )?;
    Ok(prediction
        .codes
        .into_iter()
        .map(Tensor::from_inner)
        .collect())
}

fn save(
    codec: &NcmTokenizer<B>,
    optimizer: &DecoderOptimizer,
    out: &std::path::Path,
    state: &mut checkpoint::TrainState,
    rng: &ChaCha12Rng,
    progress: (usize, f32, f32),
) -> Result<PathBuf> {
    let (step, first, last) = progress;
    let path = checkpoint::save_content_addressed(codec.clone(), out, "ncm-tokenizer")?;
    let sidecar = checkpoint::TrainState::dir_for(&path);
    state.step = step;
    state.host_rng = serde_json::to_value(rng)?;
    state.model = checkpoint::model_entry(&path)?;
    state.optimizer = Some(checkpoint::save_record::<B, _>(
        optimizer.to_record(),
        &sidecar,
        "optimizer",
    )?);
    state.saved_unix_secs = checkpoint::unix_now();
    state.extras["decoder_tune_metrics"] =
        serde_json::json!({"first_loss": first, "last_loss": last});
    state.write(&sidecar)?;
    Ok(path)
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        args.steps > 0 && args.batch_size > 0,
        "positive steps and batch size required"
    );
    ensure!(
        args.lr.is_finite() && args.lr > 0.0,
        "positive finite learning rate required"
    );
    ensure!(
        (0.0..=1.0).contains(&args.pad_weight),
        "PAD weight must be in [0, 1]"
    );
    let mut state =
        checkpoint::TrainState::for_model(&args.codec)?.context("missing codec sidecar")?;
    ensure!(
        state.kind == "ncm-tokenizer",
        "expected an NCM tokenizer checkpoint"
    );
    state.verify_files(&checkpoint::TrainState::dir_for(&args.codec))?;
    let config =
        serde_json::from_value(state.config["tokenizer"].clone()).context("codec config")?;
    let device = Default::default();
    B::seed(&device, args.seed);
    let base = NcmTokenizer::<B>::new(&config, &device)?;
    let mut codec = checkpoint::load(base, &args.codec, &device)?;
    let generator = args
        .generator
        .as_ref()
        .map(|path| load_generator::<Cpu>(path, &device))
        .transpose()?;
    let prompt_width = generator
        .as_ref()
        .map_or(0, |loaded| loaded.spec.config.prompt_len);
    if let Some(loaded) = &generator {
        ensure!(
            loaded.tokenizer_sha256 == state.model.sha256
                && prompt_width > 0
                && loaded.spec.config.pad_id == args.pad_id,
            "generator must match the original codec, padding and prompt width"
        );
    }
    let generation_codec = generator.as_ref().map(|_| codec.valid());
    ensure!(
        args.pad_id < codec.vocab_size()
            && args.eos_id < codec.vocab_size()
            && args.pad_id != args.eos_id,
        "PAD and EOS must be distinct vocabulary IDs"
    );
    let width = codec.schedule().seq_len();
    let record_width = width + prompt_width;
    let mut corpus = TokenCorpus::in_memory(&args.corpus)?;
    ensure!(
        corpus.len() >= record_width && corpus.len() % record_width == 0,
        "corpus must contain complete target records"
    );
    let record_count = corpus.len() / record_width;
    let mut rng = ChaCha12Rng::seed_from_u64(args.seed);
    let mut optimizer = AdamWConfig::new()
        .with_weight_decay(0.0)
        .init::<B, NcmTokenizer<B>>();
    let mut first = 0.0;
    let mut start = 0;
    state.seed = args.seed;
    state.ema = None;
    state.head = None;
    state.head_optimizer = None;
    state.datasets = vec![checkpoint::DatasetIdentity::of_path(
        &args.corpus,
        "decoder-tune responses",
    )?];
    state.build = checkpoint::BuildInfo::current();
    state.config["decoder_tune"] = serde_json::json!({
        "parent_sha256": state.model.sha256, "steps": args.steps, "batch_size": args.batch_size,
        "lr": args.lr, "pad_weight": args.pad_weight, "pad_id": args.pad_id, "eos_id": args.eos_id,
    });
    if let Some(path) = &args.generator {
        state.config["decoder_tune"]["generator_sha256"] =
            serde_json::json!(checkpoint::file_sha256_hex(path)?);
    }
    if let Some(path) = &args.resume {
        let restored =
            checkpoint::TrainState::for_model(path)?.context("missing decoder resume state")?;
        let directory = checkpoint::TrainState::dir_for(path);
        restored.verify_files(&directory)?;
        ensure!(
            restored.kind == state.kind
                && restored.config == state.config
                && restored.seed == state.seed
                && checkpoint::same_datasets(&restored.datasets, &state.datasets)
                && restored.step < args.steps,
            "decoder resume requires the original codec, data, settings and remaining steps"
        );
        rng = serde_json::from_value(restored.host_rng.clone())?;
        first =
            serde_json::from_value(restored.extras["decoder_tune_metrics"]["first_loss"].clone())?;
        let record = restored
            .optimizer
            .as_ref()
            .context("decoder resume has no optimizer state")?;
        optimizer = optimizer.load_record(checkpoint::load_record::<B, OptimizerRecord>(
            &directory, record, &device,
        )?);
        codec = checkpoint::load(codec, path, &device)?;
        start = restored.step;
    }
    for step in start..args.steps {
        let mut target = Vec::with_capacity(args.batch_size * width);
        let mut prompts = Vec::with_capacity(args.batch_size * prompt_width);
        for _ in 0..args.batch_size {
            let offset = rng.random_range(0..record_count) * record_width;
            let row = corpus.window(offset, record_width)?;
            let (prompt, row) = row.split_at(prompt_width);
            prompts.extend(prompt.iter().copied().map(i64::from));
            let eos = row
                .iter()
                .position(|&id| usize::from(id) == args.eos_id)
                .context("response record has no EOS")?;
            ensure!(
                row[eos + 1..]
                    .iter()
                    .all(|&id| usize::from(id) == args.pad_id),
                "response record has non-PAD after EOS"
            );
            target.extend(row.iter().copied().map(i64::from));
        }
        let labels = Tensor::<B, 1, Int>::from_ints(target.as_slice(), &device)
            .reshape([args.batch_size, width]);
        let codes = match (&generator, &generation_codec) {
            (Some(loaded), Some(frozen)) if step % 2 == 1 => {
                let length = prompts
                    .chunks_exact(prompt_width)
                    .map(|row| {
                        row.iter()
                            .skip_while(|&&id| id == args.pad_id as i64)
                            .count()
                    })
                    .max()
                    .unwrap_or(0)
                    .max(1);
                let values: Vec<i64> = prompts
                    .chunks_exact(prompt_width)
                    .flat_map(|row| row[prompt_width - length..].iter().copied())
                    .collect();
                let prompt = Tensor::<Cpu, 1, Int>::from_ints(values.as_slice(), &device)
                    .reshape([args.batch_size, length]);
                generated_codes(loaded, frozen, prompt, args.batch_size)?
            }
            _ => codec.encode(labels.clone())?.codes,
        };
        let reconstruction = codec.reconstruct(&codes, args.batch_size)?.detach();
        let weights = labels
            .clone()
            .equal_elem(args.pad_id as i64)
            .float()
            .mul_scalar(args.pad_weight - 1.0)
            .add_scalar(1.0);
        let losses = burn::tensor::activation::log_softmax(codec.decode_logits(reconstruction)?, 2)
            .gather(2, labels.unsqueeze_dim::<3>(2))
            .reshape([args.batch_size, width])
            .neg();
        let loss = ((losses * weights.clone()).sum_dim(1) / weights.sum_dim(1)).mean();
        let last = loss.clone().into_scalar();
        ensure!(last.is_finite(), "non-finite decoder loss at step {step}");
        if step == 0 {
            first = last;
        }
        if step % 50 == 0 || step + 1 == args.steps {
            println!("step {}/{} decoder CE {last:.6}", step + 1, args.steps);
        }
        let mut gradients = GradientsParams::from_grads(loss.backward(), &codec);
        let norm = diffusionblocks::quality::global_grad_norm(&codec, &gradients);
        ensure!(
            norm.is_finite(),
            "non-finite gradient at decoder step {step}"
        );
        diffusionblocks::schedule::clip_gradients(&mut gradients, &codec, norm, 5.0);
        codec = optimizer.step(args.lr, codec, gradients);
        if (step + 1) % 100 == 0 || step + 1 == args.steps {
            let path = save(
                &codec,
                &optimizer,
                &args.out,
                &mut state,
                &rng,
                (step + 1, first, last),
            )?;
            println!("checkpoint {}", path.display());
        }
    }
    Ok(())
}
