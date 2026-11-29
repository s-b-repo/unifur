//! Train against tokens decoded from a complete greedy NCM prediction.

use std::path::{Path, PathBuf};

use anyhow::{ensure, Context, Result};
use burn::module::{AutodiffModule, Module};
use burn::tensor::activation::{log_softmax, softmax};
use burn::tensor::{backend::Backend, Int, Tensor};
use burn_autodiff::Autodiff;
use burn_ndarray::NdArray;
use burn_optim::{AdamWConfig, GradientsParams, Optimizer};
use clap::Parser;
use diffusionblocks::ncm::generator::{
    decode_tokens, load_generator, sample_rows, CodeSampling, GeneratorOptim, GeneratorOptimRecord,
    LoadedGenerator,
};
use diffusionblocks::ncm::{
    tokenizer::{nearest_codes, NcmTokenizer},
    ConceptCodec, SoftConceptCodec,
};
use diffusionblocks::{checkpoint, corpus::TokenCorpus};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha12Rng;
use serde::Serialize;

/// The allocator `dblocks` installs, so a seeded run of this example computes
/// the same bits in every process and the same bits as the `dblocks` command
/// it mirrors: without it the CPU backend's reciprocal depends on where each
/// buffer happens to be allocated (see
/// [`diffusionblocks::experiment::run::SimdAlignedAllocator`]).
#[global_allocator]
static ALLOCATOR: diffusionblocks::experiment::run::SimdAlignedAllocator =
    diffusionblocks::experiment::run::SimdAlignedAllocator;

type Cpu = NdArray<f32>;
type B = Autodiff<Cpu>;
type Device = burn_ndarray::NdArrayDevice;

#[derive(Parser)]
struct Args {
    #[arg(long)]
    generator: PathBuf,
    #[arg(long)]
    codec: PathBuf,
    #[arg(long)]
    corpus: PathBuf,
    #[arg(long)]
    out: PathBuf,
    #[arg(long)]
    resume: Option<PathBuf>,
    #[arg(long, default_value_t = 0)]
    probe_cases: usize,
    #[arg(long, default_value_t = 300)]
    steps: usize,
    #[arg(long, default_value_t = 2)]
    batch_size: usize,
    #[arg(long, default_value_t = 0.0001)]
    lr: f64,
    #[arg(long, default_value_t = 0.01)]
    pad_weight: f32,
    #[arg(long, default_value_t = 1.5)]
    temperature: f32,
    #[arg(long, default_value_t = 1)]
    eos_id: usize,
    #[arg(long, default_value_t = 638)]
    seed: u64,
    /// Supervise the finest code against the residual left by the actual greedy prefix.
    #[arg(long)]
    finest_residual: bool,
    /// One left-padded alternative prompt for each aligned training record.
    #[arg(long, conflicts_with = "finest_residual")]
    negative_prompts: Option<PathBuf>,
}

fn load_codec(path: &Path, device: &Device) -> Result<NcmTokenizer<B>> {
    let state = checkpoint::TrainState::for_model(path)?.context("missing tokenizer state")?;
    ensure!(
        state.kind == "ncm-tokenizer",
        "expected a tokenizer checkpoint"
    );
    state.verify_files(&checkpoint::TrainState::dir_for(path))?;
    let config = serde_json::from_value(state.config["tokenizer"].clone())?;
    let model = NcmTokenizer::new(&config, device)?;
    diffusionblocks::tensor_ext::force_initialization(&model);
    Ok(checkpoint::load::<B, _>(model, path, device)?.no_grad())
}

fn greedy<T: Backend<FloatElem = f32>>(logits: &Tensor<T, 3>) -> Result<Tensor<T, 2, Int>> {
    let [batch, length, count] = logits.dims();
    let values: Vec<f32> = logits.clone().detach().into_data().iter::<f32>().collect();
    let ids = sample_rows(
        &values,
        count,
        &CodeSampling::greedy(),
        &mut ChaCha12Rng::seed_from_u64(0),
    )?;
    Ok(Tensor::<T, 1, Int>::from_ints(ids.as_slice(), &logits.device()).reshape([batch, length]))
}

#[derive(Clone, Copy)]
struct Layout {
    in_width: usize,
    out_width: usize,
    pad: usize,
    eos: usize,
}

impl Layout {
    fn row_width(self) -> usize {
        self.in_width + self.out_width
    }

    fn tensors<T: Backend>(
        self,
        rows: &[Vec<u16>],
        device: &T::Device,
    ) -> Result<(Tensor<T, 2, Int>, Tensor<T, 2, Int>)> {
        let prompt_length = rows
            .iter()
            .map(|row| {
                row[..self.in_width]
                    .iter()
                    .skip_while(|&&token| usize::from(token) == self.pad)
                    .count()
            })
            .max()
            .unwrap_or(0);
        ensure!(prompt_length > 0, "the batch has no prompt tokens");
        let mut prompts = Vec::with_capacity(rows.len() * prompt_length);
        let mut targets = Vec::with_capacity(rows.len() * self.out_width);
        for row in rows {
            prompts.extend(
                row[self.in_width - prompt_length..self.in_width]
                    .iter()
                    .copied()
                    .map(i64::from),
            );
            let target = &row[self.in_width..];
            let eos = target
                .iter()
                .position(|&token| usize::from(token) == self.eos)
                .context("missing target EOS")?;
            ensure!(
                target[..eos]
                    .iter()
                    .all(|&token| usize::from(token) != self.pad)
                    && target[eos + 1..]
                        .iter()
                        .all(|&token| usize::from(token) == self.pad),
                "target records must contain content followed by EOS and padding"
            );
            targets.extend(target.iter().copied().map(i64::from));
        }
        Ok((
            Tensor::<T, 1, Int>::from_ints(prompts.as_slice(), device)
                .reshape([rows.len(), prompt_length]),
            Tensor::<T, 1, Int>::from_ints(targets.as_slice(), device)
                .reshape([rows.len(), self.out_width]),
        ))
    }
}

#[derive(Debug, Default, Serialize)]
struct PrefixScore {
    forced_levels: usize,
    cases: usize,
    exact: usize,
    content_hits: usize,
    content_expected: usize,
}

fn prefix_probe(
    model: &LoadedGenerator<B>,
    codec: &NcmTokenizer<B>,
    corpus: &mut TokenCorpus,
    layout: Layout,
    cases: usize,
    out: &Path,
) -> Result<()> {
    let codec = codec.valid();
    let generator = model.model.valid();
    let relax = model.spec.config.relax();
    let levels = codec.schedule().levels();
    let total = corpus.len() / layout.row_width();
    let indices: Vec<_> = (0..cases.min(total))
        .map(|i| i * total / cases.min(total))
        .collect();
    let mut report: Vec<_> = (0..=levels)
        .map(|forced_levels| PrefixScore {
            forced_levels,
            ..PrefixScore::default()
        })
        .collect();
    let device = Default::default();
    let mut rng = ChaCha12Rng::seed_from_u64(0);
    for chunk in indices.chunks(4) {
        let records = chunk
            .iter()
            .map(|i| corpus.window(i * layout.row_width(), layout.row_width()))
            .collect::<Result<Vec<_>>>()?;
        let (prompt, labels) = layout.tensors::<Cpu>(&records, &device)?;
        let target = codec.encode(labels)?.codes;
        for result in &mut report {
            let mut trace = target[..result.forced_levels].to_vec();
            for level in result.forced_levels..levels {
                let prefix = codec.reconstruct(&trace, chunk.len())?;
                let logits = generator
                    .forward_level(&codec, level, prefix, Some(&prompt), &relax)?
                    .logits;
                trace.push(greedy(&logits)?);
            }
            let guesses = decode_tokens(&codec, &trace, chunk.len(), 0.0, &mut rng)?;
            for (guess, record) in guesses.iter().zip(&records) {
                let expected = &record[layout.in_width..];
                let length = expected
                    .iter()
                    .position(|&token| usize::from(token) == layout.eos)
                    .context("missing EOS")?;
                let end = guess
                    .iter()
                    .position(|&token| token as usize == layout.eos)
                    .unwrap_or(guess.len());
                result.cases += 1;
                result.exact += usize::from(
                    guess[..=length]
                        .iter()
                        .copied()
                        .eq(expected[..=length].iter().copied().map(u32::from)),
                );
                result.content_hits += guess[..end]
                    .iter()
                    .zip(&expected[..length])
                    .filter(|(a, b)| **a == u32::from(**b))
                    .count();
                result.content_expected += length;
            }
        }
    }
    std::fs::write(out, serde_json::to_vec_pretty(&report)?)?;
    Ok(())
}

type SequenceReadout = (Tensor<B, 3>, Vec<Tensor<B, 2, Int>>);

fn sequence_logits(
    model: &LoadedGenerator<B>,
    codec: &NcmTokenizer<B>,
    prompt: &Tensor<B, 2, Int>,
    temperature: f32,
) -> Result<SequenceReadout> {
    let [batch, _] = prompt.dims();
    let mut prefix = codec.reconstruct(&[], batch)?;
    let relax = model.spec.config.relax();
    let mut trace = Vec::new();
    for level in 0..codec.schedule().levels() {
        let logits = model
            .model
            .forward_level(codec, level, prefix.clone(), Some(prompt), &relax)?
            .logits;
        let ids = greedy(&logits)?;
        let [_, length, classes] = logits.dims();
        let codebook = codec.level_codebook(level)?.detach();
        let expected = softmax(logits.div_scalar(temperature), 2)
            .reshape([batch * length, classes])
            .matmul(codebook)
            .reshape([batch, length, codec.latent_dim()]);
        let hard = codec.code_vectors(level, ids.clone())?;
        let straight_through = hard + (expected.clone() - expected.detach());
        prefix = prefix + codec.lift_level_vectors(level, straight_through)?;
        trace.push(ids);
    }
    Ok((codec.decode_logits(prefix)?, trace))
}

/// At the finest level each position receives one lifted code, so each row
/// of this table is an independent candidate contribution to that position.
fn lifted_finest_book(codec: &NcmTokenizer<B>, level: usize) -> Result<Tensor<B, 2>> {
    let book = codec.level_codebook(level)?;
    let [classes, latent] = book.dims();
    let width = codec.schedule().seq_len();
    let rows = classes.div_ceil(width);
    let device = book.device();
    let ids: Vec<i64> = (0..rows * width).map(|i| (i % classes) as i64).collect();
    let vectors = book.select(0, Tensor::<B, 1, Int>::from_ints(ids.as_slice(), &device));
    Ok(codec
        .lift_level_vectors(level, vectors.reshape([rows, width, latent]))?
        .reshape([rows * width, latent])
        .narrow(0, 0, classes)
        .detach())
}

fn residual_training_loss(
    model: &LoadedGenerator<B>,
    codec: &NcmTokenizer<B>,
    book: &Tensor<B, 2>,
    prompt: &Tensor<B, 2, Int>,
    labels: &Tensor<B, 2, Int>,
    weights: &Tensor<B, 2>,
    temperature: f32,
) -> Result<Tensor<B, 1>> {
    let [batch, width] = labels.dims();
    let inner_model = model.model.valid();
    let inner_codec = codec.valid();
    let relax = model.spec.config.relax();
    let finest = codec.schedule().levels() - 1;
    let inner_prompt = prompt.clone().inner();
    let mut prefix_codes = Vec::with_capacity(finest);
    for level in 0..finest {
        let prefix = inner_codec.reconstruct(&prefix_codes, batch)?;
        let logits = inner_model
            .forward_level(&inner_codec, level, prefix, Some(&inner_prompt), &relax)?
            .logits;
        prefix_codes.push(greedy(&logits)?);
    }
    let prefix = Tensor::from_inner(inner_codec.reconstruct(&prefix_codes, batch)?);
    let expected = codec.latents(labels.clone())? - prefix.clone();
    let correct_codes = nearest_codes(
        expected.reshape([batch * width, codec.latent_dim()]),
        book.clone(),
    )
    .reshape([batch, width]);
    let logits = model
        .model
        .forward_level(codec, finest, prefix.clone(), Some(prompt), &relax)?
        .logits;
    let code_loss = weighted_token_loss(logits.clone(), correct_codes, weights);
    let ids = greedy(&logits)?;
    let [classes, latent] = book.dims();
    let hard = book
        .clone()
        .select(0, ids.reshape([batch * width]))
        .reshape([batch, width, latent]);
    let soft = softmax(logits.div_scalar(temperature), 2)
        .reshape([batch * width, classes])
        .matmul(book.clone())
        .reshape([batch, width, latent]);
    let decoded = codec.decode_logits(prefix + hard + (soft.clone() - soft.detach()))?;
    Ok(code_loss + weighted_token_loss(decoded, labels.clone(), weights).mul_scalar(0.5))
}

fn weighted_token_loss(
    logits: Tensor<B, 3>,
    labels: Tensor<B, 2, Int>,
    weights: &Tensor<B, 2>,
) -> Tensor<B, 1> {
    lexical_row_loss(logits, labels, weights).mean()
}

fn lexical_row_loss(
    logits: Tensor<B, 3>,
    labels: Tensor<B, 2, Int>,
    weights: &Tensor<B, 2>,
) -> Tensor<B, 2> {
    let shape = labels.dims();
    let losses = log_softmax(logits, 2)
        .gather(2, labels.unsqueeze_dim::<3>(2))
        .reshape(shape)
        .neg();
    (losses * weights.clone()).sum_dim(1) / weights.clone().sum_dim(1)
}

fn paired_prompt_loss(
    model: &LoadedGenerator<B>,
    codec: &NcmTokenizer<B>,
    records: &[Vec<u16>],
    alternates: &[Vec<u16>],
    layout: Layout,
    weights: &Tensor<B, 2>,
    device: &Device,
) -> Result<Tensor<B, 1>> {
    let mut combined = records.to_vec();
    for (row, swapped) in records.iter().zip(alternates) {
        let mut alternate = swapped.clone();
        alternate.extend_from_slice(&row[layout.in_width..]);
        combined.push(alternate);
    }
    let (prompts, labels) = layout.tensors::<B>(&combined, device)?;
    let batch = records.len();
    let inner_model = model.model.valid();
    let inner_codec = codec.valid();
    let inner_prompts = prompts.clone().inner();
    let relax = model.spec.config.relax();
    let finest = codec.schedule().levels() - 1;
    let mut trace = Vec::with_capacity(finest);
    for level in 0..finest {
        let prefix = inner_codec.reconstruct(&trace, 2 * batch)?;
        let forward =
            inner_model.forward_level(&inner_codec, level, prefix, Some(&inner_prompts), &relax)?;
        trace.push(greedy(&forward.logits)?);
    }
    let prefix = Tensor::from_inner(inner_codec.reconstruct(&trace, 2 * batch)?);
    let logits = model
        .model
        .forward_level(codec, finest, prefix, Some(&prompts), &relax)?
        .logits;
    let positive = lexical_row_loss(
        logits.clone().narrow(0, 0, batch),
        labels.clone().narrow(0, 0, batch),
        weights,
    );
    let negative = lexical_row_loss(
        logits.narrow(0, batch, batch),
        labels.narrow(0, batch, batch),
        weights,
    );
    let margin = (positive.clone() - negative + 0.5).clamp_min(0.0).mean();
    Ok(positive.mean() + margin.mul_scalar(0.35))
}

fn train(
    args: &Args,
    mut model: LoadedGenerator<B>,
    codec: &NcmTokenizer<B>,
    corpus: &mut TokenCorpus,
    layout: Layout,
    device: &Device,
) -> Result<()> {
    let mut state =
        checkpoint::TrainState::for_model(&args.generator)?.context("missing generator state")?;
    let parent = state.model.sha256.clone();
    state.config = serde_json::json!({"sequence_tune": {"generator_sha256": parent,
        "codec_sha256": model.tokenizer_sha256, "steps": args.steps, "batch_size": args.batch_size,
        "learning_rate": args.lr, "pad_weight": args.pad_weight, "temperature": args.temperature, "eos_id": args.eos_id}});
    if args.finest_residual {
        state.config["sequence_tune"]["finest_residual"] = serde_json::json!(true);
    }
    state.datasets = vec![checkpoint::DatasetIdentity::of_path(
        &args.corpus,
        "sequence tuning records",
    )?];
    let mut alternate = args
        .negative_prompts
        .as_ref()
        .map(|path| -> Result<_> {
            let records = TokenCorpus::in_memory(path)?;
            let count = corpus.len() / layout.row_width();
            ensure!(
                records.len() == count * layout.in_width,
                "the negative prompt corpus has a different record count"
            );
            state.datasets.push(checkpoint::DatasetIdentity::of_path(
                path,
                "matched negative prompts",
            )?);
            state.config["sequence_tune"]["paired_lexical_prompt_loss"] = serde_json::json!(true);
            Ok(records)
        })
        .transpose()?;
    state.seed = args.seed;
    state.ema = None;
    state.head = None;
    state.head_optimizer = None;
    state.build = checkpoint::BuildInfo::current();
    let mut rng = ChaCha12Rng::seed_from_u64(args.seed);
    let mut optimizer: GeneratorOptim<B> = AdamWConfig::new()
        .with_beta_2(0.95)
        .with_weight_decay(0.0)
        .init();
    let start = if let Some(path) = &args.resume {
        let restored =
            checkpoint::TrainState::for_model(path)?.context("missing sequence resume state")?;
        let saved = load_generator::<B>(path, device)?;
        ensure!(
            restored.config == state.config
                && restored.seed == state.seed
                && checkpoint::same_datasets(&restored.datasets, &state.datasets)
                && restored.step < args.steps,
            "sequence resume requires the original settings and remaining steps"
        );
        let record = restored
            .optimizer
            .as_ref()
            .context("missing sequence resume optimizer")?;
        optimizer = optimizer.load_record(checkpoint::load_record::<B, GeneratorOptimRecord<B>>(
            &checkpoint::TrainState::dir_for(path),
            record,
            device,
        )?);
        rng = serde_json::from_value(restored.host_rng)?;
        model = saved;
        restored.step
    } else {
        0
    };
    let count = corpus.len() / layout.row_width();
    let book = args
        .finest_residual
        .then(|| lifted_finest_book(codec, codec.schedule().levels() - 1))
        .transpose()?;
    for step in start..args.steps {
        B::seed(device, diffusionblocks::train::step_seed(args.seed, step));
        let indices: Vec<_> = (0..args.batch_size)
            .map(|_| rng.random_range(0..count))
            .collect();
        let records = indices
            .iter()
            .map(|&index| corpus.window(index * layout.row_width(), layout.row_width()))
            .collect::<Result<Vec<_>>>()?;
        let (prompt, labels) = layout.tensors::<B>(&records, device)?;
        let weights = labels
            .clone()
            .equal_elem(layout.pad as i64)
            .float()
            .mul_scalar(args.pad_weight - 1.0)
            .add_scalar(1.0);
        let loss = if let Some(source) = &mut alternate {
            if step == start {
                let codes = codec.encode(labels.clone())?.codes;
                let last = codes.last().context("missing finest code")?;
                let mismatch = last
                    .clone()
                    .not_equal(labels.clone())
                    .int()
                    .sum()
                    .into_scalar();
                ensure!(
                    mismatch == 0,
                    "paired lexical training requires a token-ID finest codebook"
                );
            }
            let swaps = indices
                .iter()
                .map(|&index| source.window(index * layout.in_width, layout.in_width))
                .collect::<Result<Vec<_>>>()?;
            paired_prompt_loss(&model, codec, &records, &swaps, layout, &weights, device)?
        } else if let Some(book) = &book {
            residual_training_loss(
                &model,
                codec,
                book,
                &prompt,
                &labels,
                &weights,
                args.temperature,
            )?
        } else {
            let (logits, hard) = sequence_logits(&model, codec, &prompt, args.temperature)?;
            if step == start {
                let hard_logits =
                    codec.decode_logits(codec.reconstruct(&hard, args.batch_size)?)?;
                let residual = (logits.clone().detach() - hard_logits)
                    .abs()
                    .max()
                    .into_scalar();
                ensure!(
                    residual <= 1e-6,
                    "sequence loss forward path altered hard decoder logits by {residual}"
                );
            }
            weighted_token_loss(logits, labels, &weights)
        };
        let value = loss.clone().into_scalar();
        let mut gradients = GradientsParams::from_grads(loss.backward(), &model.model);
        let norm = diffusionblocks::quality::global_grad_norm(&model.model, &gradients);
        ensure!(
            value.is_finite() && norm.is_finite() && norm > 0.0,
            "invalid sequence gradient or loss at step {step}"
        );
        diffusionblocks::schedule::clip_gradients(&mut gradients, &model.model, norm, 5.0);
        let rate = args.lr * (((step + 1) as f64 / 20.0).min(1.0));
        model.model = optimizer.step(rate, model.model, gradients);
        if step % 20 == 0 || step + 1 == args.steps {
            println!(
                "step {}/{} loss {value:.5} gradient {norm:.5}",
                step + 1,
                args.steps
            );
        }
        if (step + 1) % 50 == 0 || step + 1 == args.steps {
            let path = checkpoint::save_content_addressed(
                model.model.clone(),
                &args.out,
                "ncm-generator",
            )?;
            let directory = checkpoint::TrainState::dir_for(&path);
            state.step = step + 1;
            state.host_rng = serde_json::to_value(&rng)?;
            state.model = checkpoint::model_entry(&path)?;
            state.optimizer = Some(checkpoint::save_record::<B, _>(
                optimizer.to_record(),
                &directory,
                "optimizer",
            )?);
            state.saved_unix_secs = checkpoint::unix_now();
            state.write(&directory)?;
            println!("checkpoint {}", path.display());
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(
        args.steps > 0 && args.batch_size > 0 && args.lr.is_finite() && args.lr > 0.0,
        "training steps, batch size and finite learning rate must be positive"
    );
    ensure!(
        args.temperature.is_finite()
            && args.temperature > 0.0
            && (0.0..=1.0).contains(&args.pad_weight),
        "temperature must be positive and PAD weight must be in [0, 1]"
    );
    let device = Default::default();
    let codec = load_codec(&args.codec, &device)?;
    let model = load_generator::<B>(&args.generator, &device)?;
    diffusionblocks::tensor_ext::force_initialization(&model.model);
    ensure!(
        model.tokenizer_sha256 == checkpoint::file_sha256_hex(&args.codec)?,
        "the generator and codec are not a verified pair"
    );
    let config = &model.spec.config;
    let layout = Layout {
        in_width: config.prompt_len,
        out_width: codec.schedule().seq_len(),
        pad: config.pad_id,
        eos: args.eos_id,
    };
    ensure!(
        layout.in_width > 0 && layout.pad != layout.eos && layout.eos < codec.vocab_size(),
        "invalid prompt width or EOS/PAD IDs"
    );
    let mut corpus = TokenCorpus::in_memory(&args.corpus)?;
    ensure!(
        corpus.len() >= layout.row_width() && corpus.len() % layout.row_width() == 0,
        "corpus is not a complete aligned instruction pack"
    );
    if args.probe_cases > 0 {
        prefix_probe(
            &model,
            &codec,
            &mut corpus,
            layout,
            args.probe_cases,
            &args.out,
        )
    } else {
        train(&args, model, &codec, &mut corpus, layout, &device)
    }
}
