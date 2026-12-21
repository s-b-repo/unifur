//! The `dblocks ncm` command tree as library types.
//!
//! The binary parses these with clap, calls [`run`], and prints what comes
//! back: progress lines through the callback, then [`NcmReport::render`].
//! Nothing here prints.
//!
//! The native trainers and generator share a backend-generic path.
//! Converted release checkpoints use the CPU runtime.

use crate::ncm::decode::{DecodeBudget, DecodeConfig, DecodeReport};
use crate::ncm::tokenizer::train::{
    evaluate_checkpoint, field_reference_from_checkpoint, load_student_reader, train_tokenizer,
    EvalReport, FieldCorpus, FieldDroConfig, IntentConfig, IntentLoss, IntentReader, PaddingLoss,
    TokenizerTrainConfig, TokenizerTrainReport,
};
use crate::ncm::tokenizer::NcmTokenizerConfig;
use anyhow::Result;
use burn::tensor::backend::Backend;
use burn_autodiff::Autodiff;
use clap::{Args, Subcommand};
use std::path::PathBuf;

type Cpu = burn_ndarray::NdArray<f32>;

/// Next-Concept Modeling: each stage is one variant.
#[derive(Subcommand, Debug, Clone)]
pub enum NcmAction {
    /// Complete byte instruction curricula, resumable training and laptop inference.
    Byte {
        #[command(subcommand)]
        action: super::byte_instruction::ByteAction,
    },
    /// Stage 1: the multiscale residual-VQ tokenizer (train it, evaluate it).
    Tokenizer {
        #[command(subcommand)]
        action: TokenizerAction,
    },
    /// Stage 2: train the concept-field generator against a frozen
    /// tokenizer checkpoint.
    Train(Box<GeneratorTrainArgs>),
    /// Byte-level NCM end to end: raw byte files in (one token per byte),
    /// byte tokenizer + generator trained, every stage hash-verified and
    /// sealed into the run directory's `integrity.json`.
    TrainBytes(Box<TrainBytesArgs>),
    /// Re-verify a `train-bytes` run directory against its manifest:
    /// source, corpus and checkpoint hashes, sidecars, the generator/codec
    /// binding, and the lexical byte probe.
    VerifyBytes(VerifyBytesArgs),
    /// Byte-level geometric reasoner: generate the staged counterfactual
    /// curriculum (explicit trace, then latent), train it through the
    /// sealed `train-bytes` pipeline, and score strict flips.
    TrainGeometricBytes(Box<TrainGeometricBytesArgs>),
    /// Re-evaluate the counterfactual pairs of a finished
    /// `train-geometric-bytes` run and report strict-flip rates.
    GeometricEval(GeometricEvalArgs),
    /// Perturbation-paradigm pairs: generate oracle-verified flip/hold items
    /// (mentions tied, so no mention-counting shortcut earns a flip), or
    /// score a predictions file against them (`ncm::perturbation`).
    Perturb {
        #[command(subcommand)]
        action: PerturbAction,
    },
    /// Generate with a trained generator (NFE = K level calls per sample).
    Generate(Box<GenerateArgs>),
    /// Score exact generation and codec reconstruction on a checksummed Nina split.
    Evaluate(Box<super::workflow::EvaluateArgs>),
    /// Run a pinned codec, supervised, and optional policy training recipe.
    Recipe(Box<super::workflow::RecipeArgs>),
    /// Fine-tune a generator on grouped native concept rollouts.
    PolicyTrain(Box<super::generator::policy_training::PolicyArgs>),
    /// Browse and render a local prompts.chat catalog.
    Prompts(super::prompts::PromptsArgs),
    /// Calibrate a risk-controlled early-exit threshold on held-out windows
    /// and run the pre-registered trial of it (alien idea as-02).
    CalibrateExit(Box<CalibrateExitArgs>),
    /// Compare paired generator runs and export measured latent directions.
    Quality(Box<crate::ncm::quality::QualityArgs>),
    /// Run a converted NCM release with native MoSME and concept geometry.
    Released(Box<crate::ncm::released::ReleasedArgs>),
    /// Fit the released model's final MoSME expert biases.
    ReleasedTune(Box<crate::ncm::released::TuneArgs>),
}

/// What `ncm perturb` does.
#[derive(Subcommand, Debug, Clone)]
pub enum PerturbAction {
    /// Generate oracle-verified flip/hold pairs as JSONL.
    Generate(Box<crate::ncm::perturbation::GenerateArgs>),
    /// Score a predictions JSONL file against a pairs file.
    Score(crate::ncm::perturbation::ScoreArgs),
    /// Run a sealed byte model on flip/hold pairs at configured, single-step,
    /// and zero-update depths, saving raw outputs and replayable predictions.
    Evaluate(crate::ncm::perturbation::evaluate::EvaluateArgs),
}

/// What `ncm tokenizer` does.
#[derive(Subcommand, Debug, Clone)]
pub enum TokenizerAction {
    /// Train the tokenizer on a byte-token corpus and report reconstruction
    /// quality per cutoff level on held-out data.
    Train(Box<TokenizerTrainArgs>),
    /// Evaluate a saved tokenizer on held-out corpora.
    Eval(TokenizerEvalArgs),
    /// Decode fixed target windows through the saved tokenizer alone.
    Reconstruct(TokenizerReconstructArgs),
    /// Construct a frozen lexical finest level from a trained VQ checkpoint.
    Lexicalize(LexicalizeArgs),
    /// Score level schedules with the training-free CKA surrogate (alien
    /// idea as-06).
    Schedules(Box<crate::ncm::schedule_probe::SchedulesArgs>),
}

/// Flags of `ncm tokenizer train`.
#[derive(Args, Debug, Clone)]
pub struct TokenizerTrainArgs {
    /// Training corpus (`.corpus.bin`: little-endian u16 token IDs).
    #[arg(long)]
    pub corpus: PathBuf,
    /// A held-out corpus, reported on its own; repeat once per field. With
    /// none, the corpus tail (`--val-fraction`, cut at a BOS) is held out.
    #[arg(long = "val-corpus")]
    pub val_corpus: Vec<PathBuf>,
    /// Read whole pre-shuffled response records in order rather than slicing
    /// random windows. Unset, the quality profile decides: on under `q1`
    /// for `--aligned-records` runs with a `--val-corpus` and no
    /// `--field-corpus`, off under `legacy`; `--ordered-records false` turns
    /// it off explicitly.
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub ordered_records: Option<bool>,
    /// `tiny` (CPU minutes), `paper-owt`, `nina-4k` (GPU), or a JSON file of
    /// `NcmTokenizerConfig` fields.
    #[arg(long, default_value = "tiny")]
    pub config: String,
    /// Optimizer steps.
    #[arg(long, default_value_t = 300)]
    pub steps: usize,
    /// Save and stop at this optimizer step while keeping the full schedule.
    #[arg(long)]
    pub stop_at: Option<usize>,
    #[arg(long, default_value_t = 16)]
    pub batch_size: usize,
    /// Micro-batches per optimizer step.
    #[arg(long, default_value_t = 1)]
    pub accumulate: usize,
    /// Treat the corpus as adjacent records of one codec window each.
    #[arg(long)]
    pub aligned_records: bool,
    /// Corpus ID used for response padding.
    #[arg(long, requires = "recon_pad_weight")]
    pub recon_pad_id: Option<u16>,
    /// Relative PAD weight in reconstruction and latent losses, from 0 to 1.
    /// Content and EOS retain weight one.
    #[arg(long, requires = "recon_pad_id")]
    pub recon_pad_weight: Option<f64>,
    /// Cap the total padding mass per response rather than weighting each PAD.
    #[arg(long, requires = "recon_pad_weight")]
    pub balance_recon_padding: bool,
    /// Maximum rows in each decoder projection during the training loss.
    #[arg(long)]
    pub loss_chunk_rows: Option<usize>,
    /// Peak learning rate; 1e-3 below width 256, 3e-4 at and above it.
    #[arg(long)]
    pub lr: Option<f64>,
    #[arg(long, default_value_t = 0.0)]
    pub weight_decay: f64,
    /// Checkpoint directory (content-addressed `ncm-tokenizer-<hash>.mpk`
    /// plus its `.state` directory).
    #[arg(long)]
    pub out: PathBuf,
    /// Resume from a checkpoint written by this trainer.
    #[arg(long)]
    pub resume: Option<PathBuf>,
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    #[arg(long, default_value_t = 10)]
    pub log_every: usize,
    /// Steps between evaluations; 0 evaluates at the start and the end only.
    #[arg(long, default_value_t = 0)]
    pub eval_every: usize,
    /// Validation windows per held-out set, at most.
    #[arg(long, default_value_t = 64)]
    pub val_windows: usize,
    /// Steps between checkpoints; 0 checkpoints at the end only.
    #[arg(long, default_value_t = 0)]
    pub checkpoint_every: usize,
    /// Write the tokenizer training measurements and checkpoint as JSON.
    #[arg(long)]
    pub report_json: Option<PathBuf>,
    #[arg(long, default_value_t = 0.05)]
    pub val_fraction: f64,
    /// Weight λ of the optional intent-alignment term (unvalidated); 0 keeps
    /// it off: the reader is never loaded or called.
    #[arg(long, default_value_t = 0.0)]
    pub intent_weight: f64,
    /// Frozen nina student checkpoint the intent term aligns with. Required
    /// when `--intent-weight` is positive.
    #[arg(long)]
    pub intent_reader: Option<PathBuf>,
    /// The reader's StudentConfig JSON, when its training state does not
    /// record one.
    #[arg(long)]
    pub intent_reader_config: Option<PathBuf>,
    /// Coarse levels `c` the intent term reads (`ẑ^(c)`); default `⌈K/4⌉`.
    #[arg(long)]
    pub intent_levels: Option<usize>,
    /// cosine | mse.
    #[arg(long, default_value = "cosine")]
    pub intent_loss: String,
    /// Per-level commitment weights β₀,β₁,… (comma-separated overrides of
    /// the global commitment β, by level from coarse to fine; levels past
    /// the list keep the global value).
    #[arg(long, value_delimiter = ',')]
    pub level_commitment_beta: Vec<f64>,
    /// Per-level codebook EMA decays (comma-separated, each in (0, 1);
    /// levels past the list keep the global EMA decay).
    #[arg(long, value_delimiter = ',')]
    pub level_ema_decay: Vec<f64>,
    /// Per-level frozen flags (comma-separated true/false, coarse to fine;
    /// a frozen level's codebook is fixed at its initialization and never
    /// updated by EMA or restart).
    #[arg(long, value_delimiter = ',')]
    pub level_frozen: Vec<bool>,
    /// A field's own training corpus, `NAME=PATH`; repeat once per field.
    /// Given, every training window is drawn as "field from the field-DRO
    /// mixture, then a window inside that field's corpus", and `--corpus`
    /// only seeds the codebooks. Absent (the default), training is unchanged.
    #[arg(long = "field-corpus")]
    pub field_corpus: Vec<String>,
    /// A tokenizer checkpoint whose final evaluation is the field-DRO
    /// reference: its validation set named like each field (`cyber.val.
    /// corpus.bin` is `cyber`) gives `ref_f` per cutoff. Without one the
    /// fields are drawn by size share and nothing is reweighted.
    #[arg(long)]
    pub field_dro_reference: Option<PathBuf>,
    /// `η` of the field-DRO exponentiated-gradient step.
    #[arg(long, default_value_t = 1.0)]
    pub field_dro_eta: f64,
    /// `s`: weight of the newest clipped excess in its moving average.
    #[arg(long, default_value_t = 0.1)]
    pub field_dro_smoothing: f64,
    /// `ρ`: share of the size-proportional mix kept in `π`.
    #[arg(long, default_value_t = 0.1)]
    pub field_dro_floor: f64,
    /// Restart dead codes from every row of the batch instead of from the
    /// rows of the field with the largest excess.
    #[arg(long)]
    pub field_dro_uniform_restarts: bool,
    /// How restarted codes are seeded (alien idea as-13): `random-batch`
    /// (the default) draws a random pooled batch row as before;
    /// `span-composed` seeds each new code from the mean of its
    /// `--restart-neighbors` most similar rows among the
    /// `--restart-pool` highest-reconstruction-error pooled rows.
    #[arg(long, value_parser = ["random-batch", "span-composed"])]
    pub restart_init: Option<String>,
    /// Highest-error pooled rows kept as span-composed restart candidates
    /// (default 64; needs `--restart-init span-composed`).
    #[arg(long)]
    pub restart_pool: Option<usize>,
    /// Pool rows averaged into each span-composed code (default 4; needs
    /// `--restart-init span-composed`).
    #[arg(long)]
    pub restart_neighbors: Option<usize>,
    /// Quality profile of a new run (`legacy` or `q1`, the default); a
    /// resume uses the one its state records (absent means legacy). Under
    /// `q1`, a corpus whose pack `manifest.json` names a PAD id gets the
    /// recipe's padding loss (weight 0.05, balanced) unless `--recon-pad-id`
    /// is given, and the training corpora need admission records.
    #[arg(long, value_enum)]
    pub profile: Option<crate::defaults::QualityProfile>,
    /// Train on corpora without admission records although the profile
    /// requires them (AntiCheat AC-04). Recorded in the state.
    #[arg(long)]
    pub unadmitted_corpus: bool,
}

/// Flags of `ncm tokenizer eval`.
#[derive(Args, Debug, Clone)]
pub struct TokenizerEvalArgs {
    /// A tokenizer checkpoint (`ncm-tokenizer-<hash>.mpk`).
    #[arg(long)]
    pub checkpoint: PathBuf,
    /// Held-out corpus; repeat once per field.
    #[arg(long = "val-corpus", required = true)]
    pub val_corpus: Vec<PathBuf>,
    /// The architecture, when the checkpoint has no training state beside it.
    #[arg(long)]
    pub config: Option<String>,
    #[arg(long, default_value_t = 64)]
    pub val_windows: usize,
    #[arg(long, default_value_t = 16)]
    pub batch_size: usize,
    /// Write reconstruction metrics as JSON.
    #[arg(long)]
    pub report_json: Option<PathBuf>,
}

#[derive(Args, Debug, Clone)]
pub struct TokenizerReconstructArgs {
    #[arg(long)]
    pub checkpoint: PathBuf,
    /// JSON array of equal-length arrays of input token IDs.
    #[arg(long)]
    pub token_ids: PathBuf,
    /// Write the reconstructed token IDs as a JSON array of arrays.
    #[arg(long)]
    pub out: PathBuf,
    /// Accept rows of any positive length: cut each into codec windows (the
    /// last one padded with this ID), reconstruct every window, and write
    /// each row back at its own length. Absent, every row must be exactly
    /// one window long. Unset under the `q1` quality profile (the default),
    /// rows are stitched with the PAD id the codec's training state records
    /// (its lexical specials or its padding loss); rows of exactly one
    /// window reconstruct ID-for-ID as on the fixed-window path either way.
    #[arg(long)]
    pub stitch_pad: Option<u16>,
    /// Quality profile (`legacy` or `q1`, the default): `legacy` requires
    /// every row to be one window unless `--stitch-pad` is given.
    #[arg(long, value_enum)]
    pub profile: Option<crate::defaults::QualityProfile>,
}

/// The PAD id a codec's training state records: its lexical specials, or
/// the PAD id of its padding loss. `None` when it records neither.
pub fn codec_pad_id(checkpoint: &std::path::Path) -> Result<Option<u16>> {
    use anyhow::Context as _;
    let Some(state) = crate::checkpoint::TrainState::for_model(checkpoint)? else {
        return Ok(None);
    };
    let pad = state.config["tokenizer"]["lexical"]["pad"]
        .as_u64()
        .or_else(|| state.config["padding_loss"]["pad_id"].as_u64());
    pad.map(|pad| {
        u16::try_from(pad)
            .with_context(|| format!("{} records PAD id {pad}, beyond u16", checkpoint.display()))
    })
    .transpose()
}

#[derive(Args, Debug, Clone)]
pub struct LexicalizeArgs {
    #[arg(long)]
    pub checkpoint: PathBuf,
    #[arg(long)]
    pub out: PathBuf,
    /// Bind the frozen codec to this pack's BPE vocabulary.
    #[arg(long)]
    pub pack: Option<PathBuf>,
    #[arg(long, default_value_t = 0)]
    pub bos: u16,
    #[arg(long, default_value_t = 1)]
    pub eos: u16,
    #[arg(long, default_value_t = 2)]
    pub pad: u16,
}

/// What an `ncm` action produced.
#[derive(Debug, Clone)]
pub enum NcmReport {
    TokenizerTrain(Box<TokenizerTrainReport>),
    TokenizerEval(EvalReport),
    GeneratorTrain(Box<GeneratorTrainSummary>),
    Generate(Box<GenerateSummary>),
    Schedules(Box<crate::ncm::schedule_probe::SchedulesReport>),
    /// A summary already rendered (its full record is on disk).
    Text(String),
    Released(String),
}

impl NcmReport {
    /// Plain text for a terminal.
    pub fn render(&self) -> String {
        match self {
            Self::TokenizerTrain(report) => report.render(),
            Self::TokenizerEval(report) => report.render(),
            Self::GeneratorTrain(report) => report.render(),
            Self::Generate(report) => report.render(),
            Self::Schedules(report) => report.render(),
            Self::Text(text) => text.clone(),
            Self::Released(report) => report.clone(),
        }
    }
}

/// The PAD id a pack's `manifest.json` next to `corpus` names
/// (`special_ids.pad`), when there is one.
fn manifest_pad_id(corpus: &std::path::Path) -> Result<Option<u16>> {
    use anyhow::Context as _;
    let Some(manifest) = corpus.parent().map(|dir| dir.join("manifest.json")) else {
        return Ok(None);
    };
    if !manifest.try_exists()? {
        return Ok(None);
    }
    let value: serde_json::Value = serde_json::from_slice(&std::fs::read(&manifest)?)
        .with_context(|| format!("parse {}", manifest.display()))?;
    value["special_ids"]["pad"]
        .as_u64()
        .map(|pad| {
            u16::try_from(pad)
                .with_context(|| format!("{} names PAD id {pad}, beyond u16", manifest.display()))
        })
        .transpose()
}

/// The profile a codec or generator run resolves to: `--profile`, else the
/// one the resumed state records (absent: legacy), else the newest.
fn resolve_profile(
    requested: Option<crate::defaults::QualityProfile>,
    resume: Option<&std::path::Path>,
) -> Result<(
    crate::defaults::QualityProfile,
    Option<crate::checkpoint::TrainState>,
)> {
    use anyhow::Context as _;
    let state = resume
        .map(|path| {
            crate::checkpoint::TrainState::for_model(path)?
                .with_context(|| format!("missing training state for {}", path.display()))
        })
        .transpose()?;
    let saved = state
        .as_ref()
        .map(|state| crate::defaults::QualityProfile::of_record(&state.config))
        .transpose()?;
    Ok((crate::defaults::resolve(requested, saved)?, state))
}

/// Refuse corpora without a matching admission record when `required`.
fn require_admitted<'a>(
    required: bool,
    corpora: impl IntoIterator<Item = &'a std::path::Path>,
    progress: &mut dyn FnMut(&str),
) -> Result<()> {
    if !required {
        return Ok(());
    }
    for corpus in corpora {
        let record = crate::admission::require_admitted(corpus)?;
        progress(&format!(
            "admitted ({}): {} {} screened, {} dropped, by {}",
            corpus.display(),
            record.summary.scanned,
            record.unit,
            record.summary.dropped,
            record.tool
        ));
    }
    Ok(())
}

fn train_config(args: TokenizerTrainArgs) -> Result<TokenizerTrainConfig> {
    let (quality_profile, saved) = resolve_profile(args.profile, args.resume.as_deref())?;
    let unadmitted_corpus = args.unadmitted_corpus
        || saved
            .as_ref()
            .is_some_and(|state| state.config["unadmitted_corpus"] == true);
    let table = crate::defaults::defaults(quality_profile);
    let manifest_padding = match (
        args.recon_pad_id,
        table.ncm_codec.recon_pad_weight_from_manifest,
    ) {
        (None, Some(weight)) => manifest_pad_id(&args.corpus)?.map(|pad_id| PaddingLoss {
            pad_id,
            weight,
            balanced: table.ncm_codec.balance_recon_padding,
        }),
        _ => None,
    };
    let mut tokenizer = NcmTokenizerConfig::resolve(&args.config)?;
    if !args.level_commitment_beta.is_empty() {
        tokenizer.level_commitment_beta = args.level_commitment_beta.clone();
    }
    if !args.level_ema_decay.is_empty() {
        tokenizer.level_ema_decay = args.level_ema_decay.clone();
    }
    if !args.level_frozen.is_empty() {
        tokenizer.level_frozen = args.level_frozen.clone();
    }
    // Span-composed restart seeding (alien idea as-13).
    anyhow::ensure!(
        args.restart_pool.is_none() && args.restart_neighbors.is_none()
            || args.restart_init.as_deref() == Some("span-composed"),
        "--restart-pool/--restart-neighbors need --restart-init span-composed"
    );
    if args.restart_init.as_deref() == Some("span-composed") {
        tokenizer.restart_init = crate::ncm::tokenizer::RestartInit::span_composed(
            args.restart_pool
                .unwrap_or(crate::ncm::tokenizer::RestartInit::DEFAULT_POOL),
            args.restart_neighbors
                .unwrap_or(crate::ncm::tokenizer::RestartInit::DEFAULT_NEIGHBORS),
        )?;
    }
    tokenizer.validate()?;
    let levels = tokenizer.schedule.levels();
    let mut config = TokenizerTrainConfig::new(tokenizer, args.corpus);
    if let Some(lr) = args.lr {
        config.lr = lr;
    }
    let intent = (args.intent_weight != 0.0 || args.intent_reader.is_some()).then(|| {
        IntentLoss::parse(&args.intent_loss).map(|loss| IntentConfig {
            weight: args.intent_weight,
            levels: args.intent_levels.unwrap_or(levels.div_ceil(4)),
            loss,
            reader: args.intent_reader.as_ref().map(|p| p.display().to_string()),
        })
    });
    anyhow::ensure!(
        !args.field_corpus.is_empty() || args.field_dro_reference.is_none(),
        "--field-dro-reference needs the fields it refers to: pass --field-corpus NAME=PATH \
         once per field"
    );
    let field_dro = if args.field_corpus.is_empty() {
        None
    } else {
        let fields = args
            .field_corpus
            .iter()
            .map(|spec| FieldCorpus::parse(spec))
            .collect::<Result<Vec<_>>>()?;
        let names: Vec<String> = fields.iter().map(|f| f.name.clone()).collect();
        let reference = args
            .field_dro_reference
            .as_deref()
            .map(|path| field_reference_from_checkpoint(path, &names, levels))
            .transpose()?;
        Some(FieldDroConfig {
            eta: args.field_dro_eta,
            smoothing: args.field_dro_smoothing,
            floor: args.field_dro_floor,
            reference,
            reference_source: args
                .field_dro_reference
                .as_ref()
                .map(|p| p.display().to_string()),
            targeted_restarts: !args.field_dro_uniform_restarts,
            ..FieldDroConfig::new(fields)
        })
    };
    let ordered_records = args.ordered_records.unwrap_or(
        table.ncm_codec.ordered_records_when_aligned
            && args.aligned_records
            && !args.val_corpus.is_empty()
            && args.field_corpus.is_empty(),
    );
    Ok(TokenizerTrainConfig {
        val_corpora: args.val_corpus,
        ordered_records,
        val_fraction: args.val_fraction,
        steps: args.steps,
        stop_at: args.stop_at,
        batch_size: args.batch_size,
        accumulate: args.accumulate,
        weight_decay: args.weight_decay,
        seed: args.seed,
        log_every: args.log_every,
        eval_every: args.eval_every,
        val_windows: args.val_windows,
        checkpoint_every: args.checkpoint_every,
        out_dir: Some(args.out),
        resume: args.resume,
        intent: intent.transpose()?,
        field_dro,
        aligned_records: args.aligned_records,
        padding_loss: args
            .recon_pad_id
            .zip(args.recon_pad_weight)
            .map(|(pad_id, weight)| PaddingLoss {
                pad_id,
                weight,
                balanced: args.balance_recon_padding,
            })
            .or(manifest_padding),
        loss_chunk_rows: args.loss_chunk_rows,
        quality_profile,
        unadmitted_corpus,
        ..config
    })
}

/// Run one `ncm` action on the CPU backend. Progress lines go to `progress`.
pub fn run(action: NcmAction, progress: &mut dyn FnMut(&str)) -> Result<NcmReport> {
    let device = burn_ndarray::NdArrayDevice::Cpu;
    match action {
        NcmAction::Released(args) => super::released::run(*args).map(NcmReport::Released),
        NcmAction::ReleasedTune(args) => {
            super::released::tune(*args, progress).map(NcmReport::Released)
        }
        NcmAction::Tokenizer {
            action: TokenizerAction::Reconstruct(args),
        } => reconstruct_tokenizer(args, &device).map(NcmReport::Text),
        NcmAction::Tokenizer {
            action: TokenizerAction::Lexicalize(args),
        } => {
            let pack = args
                .pack
                .as_deref()
                .map(super::workflow::Pack::load)
                .transpose()?;
            let fallback = super::instruction::SpecialTokens {
                bos: args.bos,
                eos: args.eos,
                pad: args.pad,
            };
            lexicalize_checkpoint(
                &args.checkpoint,
                &args.out,
                fallback,
                pack.as_ref(),
                &device,
            )
            .map(|path| NcmReport::Text(path.display().to_string()))
        }
        NcmAction::Tokenizer {
            action: TokenizerAction::Schedules(args),
        } => crate::ncm::schedule_probe::run_schedules(&args)
            .map(|r| NcmReport::Schedules(Box::new(r))),
        NcmAction::Evaluate(args) => {
            super::workflow::run_evaluate(&args, &device).map(NcmReport::Text)
        }
        NcmAction::Recipe(args) => {
            super::workflow::run_recipe(&args, &device, progress).map(NcmReport::Text)
        }
        NcmAction::PolicyTrain(args) => {
            let report = super::generator::policy_training::run(&args, &device, progress)?;
            Ok(NcmReport::Text(serde_json::to_string_pretty(&report)?))
        }
        NcmAction::Prompts(args) => super::prompts::run(&args).map(NcmReport::Text),
        NcmAction::CalibrateExit(args) => {
            calibrate_exit_cli(*args, &device, progress).map(NcmReport::Text)
        }
        NcmAction::Quality(args) => crate::ncm::quality::run(&args).map(NcmReport::Text),
        NcmAction::TrainBytes(args) => {
            train_bytes_cli(*args, &device, progress).map(NcmReport::Text)
        }
        NcmAction::VerifyBytes(args) => {
            verify_bytes_cli(&args.dir, &device, progress).map(NcmReport::Text)
        }
        NcmAction::TrainGeometricBytes(args) => {
            train_geometric_bytes_cli(*args, &device, progress).map(NcmReport::Text)
        }
        NcmAction::GeometricEval(args) => {
            geometric_eval_cli(args, &device, progress).map(NcmReport::Text)
        }
        NcmAction::Perturb { action } => match action {
            PerturbAction::Generate(args) => {
                crate::ncm::perturbation::run_generate_cli(*args).map(NcmReport::Text)
            }
            PerturbAction::Score(args) => {
                crate::ncm::perturbation::run_score_cli(args).map(NcmReport::Text)
            }
            PerturbAction::Evaluate(args) => {
                crate::ncm::perturbation::evaluate::run(&args, progress).map(NcmReport::Text)
            }
        },
        action => run_native::<Cpu>(action, &device, progress),
    }
}

/// Run a native NCM tokenizer, trainer, or generator on the selected backend.
/// The other actions (converted releases, recipes, evaluation and the
/// research probes) run on the CPU runtime through [`run`].
pub fn run_native<B: Backend<FloatElem = f32>>(
    action: NcmAction,
    device: &B::Device,
    progress: &mut dyn FnMut(&str),
) -> Result<NcmReport> {
    match action {
        NcmAction::Byte { action } => {
            super::byte_instruction::run::<B>(action, device, progress).map(NcmReport::Text)
        }
        NcmAction::Tokenizer { action } => match action {
            TokenizerAction::Train(args) => {
                let reader_path = args.intent_reader.clone();
                let reader_config = args.intent_reader_config.clone();
                let report_json = args.report_json.clone();
                let config = train_config(*args)?;
                if !config.quality_profile.is_legacy() {
                    progress(&crate::defaults::describe(
                        config.quality_profile,
                        config.resume.is_some(),
                    ));
                }
                let fields: Vec<&std::path::Path> = config
                    .field_dro
                    .iter()
                    .flat_map(|dro| dro.fields.iter().map(|field| field.path.as_path()))
                    .collect();
                require_admitted(
                    crate::defaults::defaults(config.quality_profile)
                        .admission
                        .require_admitted_corpora
                        && !config.unadmitted_corpus,
                    std::iter::once(config.corpus.as_path()).chain(fields),
                    progress,
                )?;
                let reader = match (&config.intent, reader_path) {
                    (Some(intent), Some(path)) if intent.is_active() => {
                        Some(load_student_reader::<B>(
                            &path,
                            reader_config.as_deref(),
                            config.tokenizer.seq_len(),
                            device,
                        )?)
                    }
                    _ => None,
                };
                let reader = reader.as_ref().map(|r| r as &dyn IntentReader<B>);
                let report = train_tokenizer::<Autodiff<B>>(&config, reader, device, progress)?;
                if let Some(path) = report_json {
                    crate::interop::write_atomic(&path, &serde_json::to_vec_pretty(&report)?)?;
                }
                Ok(NcmReport::TokenizerTrain(Box::new(report)))
            }
            TokenizerAction::Eval(args) => {
                let config = args
                    .config
                    .as_deref()
                    .map(NcmTokenizerConfig::resolve)
                    .transpose()?;
                let report = evaluate_checkpoint::<B>(
                    &args.checkpoint,
                    config,
                    &args.val_corpus,
                    args.val_windows,
                    args.batch_size,
                    device,
                )?;
                if let Some(path) = &args.report_json {
                    let json = serde_json::to_vec_pretty(&report)?;
                    crate::interop::write_atomic(path, &json)?;
                }
                Ok(NcmReport::TokenizerEval(report))
            }
            TokenizerAction::Reconstruct(_)
            | TokenizerAction::Lexicalize(_)
            | TokenizerAction::Schedules(_) => {
                anyhow::bail!("this tokenizer action requires the CPU runtime")
            }
        },
        NcmAction::TrainBytes(_)
        | NcmAction::VerifyBytes(_)
        | NcmAction::TrainGeometricBytes(_)
        | NcmAction::GeometricEval(_) => {
            anyhow::bail!("byte-level NCM training and verification require the CPU runtime")
        }
        NcmAction::Perturb { .. } => {
            anyhow::bail!("perturbation-pair generation and scoring require the CPU runtime")
        }
        NcmAction::Train(args) => train_generator_cli::<B>(*args, device, progress)
            .map(|r| NcmReport::GeneratorTrain(Box::new(r))),
        NcmAction::Generate(args) => {
            generate_cli::<B>(*args, device).map(|r| NcmReport::Generate(Box::new(r)))
        }
        NcmAction::Released(_) | NcmAction::ReleasedTune(_) => {
            anyhow::bail!("converted release inference and tuning require the CPU runtime")
        }
        NcmAction::Evaluate(_)
        | NcmAction::Recipe(_)
        | NcmAction::PolicyTrain(_)
        | NcmAction::Prompts(_)
        | NcmAction::CalibrateExit(_)
        | NcmAction::Quality(_) => {
            anyhow::bail!("this ncm action requires the CPU runtime")
        }
    }
}

fn reconstruct_tokenizer(
    args: TokenizerReconstructArgs,
    device: &burn_ndarray::NdArrayDevice,
) -> Result<String> {
    use crate::ncm::tokenizer::stitch;
    use crate::ncm::ConceptCodec as _;
    use anyhow::Context as _;

    let codec = load_tokenizer::<Cpu>(&args.checkpoint, device)?;
    let raw = std::fs::read(&args.token_ids)
        .with_context(|| format!("read {}", args.token_ids.display()))?;
    let rows: Vec<Vec<u16>> =
        serde_json::from_slice(&raw).context("read target token ID windows")?;
    let len = codec.schedule().seq_len();
    let profile = crate::defaults::resolve(args.profile, None)?;
    let stitch_pad = match args.stitch_pad {
        Some(pad) => Some(pad),
        None if crate::defaults::defaults(profile)
            .ncm_reconstruct
            .stitch_long_rows =>
        {
            codec_pad_id(&args.checkpoint)?
        }
        None => None,
    };
    let Some(pad) = stitch_pad else {
        let decoded = stitch::reconstruct_windows(&codec, &rows, device)?;
        crate::interop::write_atomic(&args.out, &serde_json::to_vec(&decoded)?)?;
        return Ok(format!(
            "reconstructed {} windows of {len} tokens",
            rows.len()
        ));
    };
    let decoded = stitch::reconstruct_rows(&codec, &rows, pad, device)?;
    crate::interop::write_atomic(&args.out, &serde_json::to_vec(&decoded)?)?;
    let windows: usize = rows.iter().map(|row| row.len().div_ceil(len)).sum();
    Ok(format!(
        "reconstructed {} rows as {windows} stitched windows of {len} tokens",
        rows.len()
    ))
}

// ------------------------------------------------- stage 2: generator --

/// Flags of `ncm train` (the concept-field generator).
#[derive(Args, Debug, Clone)]
pub struct GeneratorTrainArgs {
    /// The frozen tokenizer checkpoint (`ncm-tokenizer-<hash>.mpk` with its
    /// `.state` directory). Its sha256 is recorded with the generator.
    #[arg(long)]
    pub tokenizer: PathBuf,
    /// Training corpus (`.corpus.bin`).
    #[arg(long)]
    pub corpus: PathBuf,
    /// Held-out corpus for per-level validation.
    #[arg(long = "val-corpus")]
    pub val_corpus: Option<PathBuf>,
    /// `tiny`, `sudoku` (8/512/8), `paper` (12/768/12), or a JSON file of
    /// `NcmGeneratorConfig` fields.
    #[arg(long, default_value = "tiny")]
    pub config: String,
    #[arg(long, default_value_t = 300)]
    pub steps: usize,
    /// Save and stop at this optimizer step while keeping the full schedule.
    #[arg(long)]
    pub stop_at: Option<usize>,
    #[arg(long, default_value_t = 8)]
    pub batch_size: usize,
    /// Peak learning rate (warmup, then cosine to `--min-lr`).
    #[arg(long, default_value_t = 3e-4)]
    pub lr: f64,
    #[arg(long, default_value_t = 3e-5)]
    pub min_lr: f64,
    #[arg(long, default_value_t = 20)]
    pub warmup: usize,
    #[arg(long, default_value_t = 0.01)]
    pub weight_decay: f64,
    #[arg(long, default_value_t = 1.0)]
    pub grad_clip: f64,
    /// Parallel groups within each batch. Defaults to 2 on a new run.
    #[arg(long)]
    pub step_batches: Option<usize>,
    /// Verify candidate weights and AdamW moments. Enabled on new runs.
    #[arg(long, num_args = 0..=1, require_equals = true, default_missing_value = "true")]
    pub verify_updates: Option<bool>,
    /// Number of retries before stopping at the last verified checkpoint.
    #[arg(long)]
    pub update_retries: Option<usize>,
    /// Multiply the learning rate by this factor after rejecting a candidate.
    #[arg(long)]
    pub retry_backoff: Option<f64>,
    /// Allowed increase in clean CE on the update's own training rows.
    #[arg(long)]
    pub max_batch_loss_increase: Option<f64>,
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// `sampled` (one level per example, unbiased) or `all` (every level).
    #[arg(long, default_value = "sampled")]
    pub estimator: String,
    /// Level-weight exponent α of the loss.
    #[arg(long)]
    pub alpha: Option<f64>,
    /// Relative loss weight of concept windows containing only target PAD.
    #[arg(long)]
    pub target_pad_weight: Option<f64>,
    /// Maximum padding mass relative to content and EOS per target row.
    #[arg(long, conflicts_with = "target_pad_weight")]
    pub target_pad_budget: Option<f64>,
    /// Fraction of the supervised loss assigned to the finest concept level.
    #[arg(long)]
    pub finest_loss_share: Option<f64>,
    /// Maximum rows in a final metric-logit projection during supervised training.
    #[arg(long)]
    pub loss_chunk_rows: Option<usize>,
    /// Fraction of batches conditioned on the generator's greedy prefix of levels.
    #[arg(long)]
    pub rollout_probability: Option<f64>,
    /// Auxiliary response-token loss through the frozen decoder at the finest level.
    #[arg(long)]
    pub decoded_token_weight: Option<f64>,
    /// Relaxation steps T per level call.
    #[arg(long)]
    pub thinking_steps: Option<usize>,
    /// Use only this many shared layers after the first relaxation pass.
    #[arg(long)]
    pub refinement_blocks: Option<usize>,
    /// Use the smaller trunk from this zero-based level through the finest level.
    #[arg(long, requires = "fine_level_blocks")]
    pub fine_level_start: Option<usize>,
    /// Shared layers used at and above `--fine-level-start`.
    #[arg(long, requires = "fine_level_start")]
    pub fine_level_blocks: Option<usize>,
    /// First zero-based level to use local narrow refinement.
    #[arg(long, requires_all = ["fine_local_width", "fine_local_window"])]
    pub fine_local_start: Option<usize>,
    /// Internal width of the fine-level patch block.
    #[arg(long, requires = "fine_local_start")]
    pub fine_local_width: Option<usize>,
    /// Code positions per fine-level attention patch.
    #[arg(long, requires = "fine_local_start")]
    pub fine_local_window: Option<usize>,
    /// Whiten each head's rotary by its metric block's Cholesky factor, so
    /// attention scores depend on the position offset alone (see
    /// `crate::ncm::geodesic`). Off is the plain metric rotary; the choice
    /// is recorded in the model config and restored on load.
    #[arg(long)]
    pub rope_geodesic: bool,
    /// Reuse prompt-only keys and values across relaxation rounds.
    #[arg(long)]
    pub reuse_prompt_projections: bool,
    /// Gather the final field layer's active queries under adaptive thinking.
    #[arg(long)]
    pub compact_queries: bool,
    /// Add a residual code classifier of this rank to the final field state.
    #[arg(long)]
    pub adapter_rank: Option<usize>,
    /// Optimize the adapter while keeping the rest of the model frozen.
    #[arg(long)]
    pub adapter_only: bool,
    /// Retain this many frozen per-level feature windows during a run.
    #[arg(long, default_value_t = 0)]
    pub cache_feature_windows: usize,
    /// Fraction of training batches using a single relaxation pass.
    #[arg(long)]
    pub single_pass_probability: Option<f64>,
    /// Fraction of training batches running the model for self-conditioning.
    #[arg(long)]
    pub self_condition_step_probability: Option<f64>,
    /// Bias sampled levels towards lower position cost while preserving the loss.
    #[arg(long)]
    pub level_cost_exponent: Option<f64>,
    /// Adapt level draws using measured matrix cost and a logit-gradient proxy.
    #[arg(long)]
    pub variance_aware_levels: bool,
    /// Trim leading padding shared by all prompts in each training group.
    #[arg(long)]
    pub trim_prompt_padding: bool,
    /// Reuse the level's attractor norms in its training forwards.
    #[arg(long)]
    pub cache_attractor_norms: bool,
    /// Cache this many frozen target windows during one training run.
    #[arg(long, default_value_t = 0)]
    pub cache_codec_windows: usize,
    /// Pair training windows, prompt lengths and level draws across ablations.
    #[arg(long)]
    pub paired_batch_sampling: bool,
    /// Train on complete fixed-width prompt-and-target records.
    #[arg(long)]
    pub aligned_records: bool,
    /// Bucket training rows by prompt length within each level group.
    #[arg(long)]
    pub bucket_prompt_padding: bool,
    /// Longest prompt prefix in tokens (0: unconditional).
    #[arg(long)]
    pub prompt_len: Option<usize>,
    /// Sample complete fixed-width prompt/target records, using the full
    /// prompt (recorded as `aligned_windows`; the same draws as
    /// `--aligned-records`, which is recorded in the compute schedule).
    #[arg(long)]
    pub aligned_windows: bool,
    /// Train half the rows on continuation windows: the prompt is the tail of
    /// prompt + first answer window and the target the next window (what
    /// multi-window generation asks for after window 1). Needs a continuous
    /// (non-aligned) corpus and a prompt; off by default.
    #[arg(long)]
    pub continuation_windows: bool,
    /// Visit each pre-shuffled prompt/target record before starting the next
    /// pass. Needs `--aligned-windows` or `--aligned-records`. Unset, the
    /// quality profile decides: on for aligned runs under `q1`, off under
    /// `legacy`; `--ordered-records false` turns it off explicitly.
    #[arg(long, num_args = 0..=1, default_missing_value = "true")]
    pub ordered_records: Option<bool>,
    /// Weight of the deep-supervision term on intermediate states.
    #[arg(long)]
    pub deep_supervision: Option<f64>,
    /// Zero-initialise the field layers' output projections (a fresh
    /// operator is pure attractor descent).
    #[arg(long)]
    pub zero_init_block_out: bool,
    /// `raw` (`W_a e`) or `normalized` (the level's attractor set rescaled
    /// to a learned RMS, initialised to 1).
    #[arg(long)]
    pub attractor_scale: Option<String>,
    /// Weight of the anchoring penalty (squared distance from the final state
    /// to its nearest attractor).
    #[arg(long)]
    pub anchor_weight: Option<f64>,
    /// Probability a corrupted conditioning code comes from the model's own
    /// prediction instead of a uniform draw.
    #[arg(long)]
    pub self_prob: Option<f64>,
    /// Turn crystal growth on with this confidence threshold.
    #[arg(long)]
    pub adaptive_confidence: Option<f64>,
    /// Crystal-growth budget as a fraction of `ℓ·T`.
    #[arg(long, default_value_t = 1.0)]
    pub adaptive_budget: f64,
    /// Crystal-growth per-position step cap (default `2T`).
    #[arg(long)]
    pub adaptive_cap: Option<usize>,
    /// Steps between validations; 0 validates at the start and the end.
    #[arg(long, default_value_t = 0)]
    pub val_every: usize,
    #[arg(long, default_value_t = 16)]
    pub val_windows: usize,
    /// Steps between checkpoints; 0 checkpoints at the end only.
    #[arg(long, default_value_t = 0)]
    pub checkpoint_every: usize,
    #[arg(long, default_value_t = 10)]
    pub log_every: usize,
    /// Checkpoint directory (`ncm-generator-<hash>.mpk` plus `.state`).
    #[arg(long)]
    pub out: PathBuf,
    /// Resume from a generator checkpoint (refused if the tokenizer differs).
    #[arg(long)]
    pub resume: Option<PathBuf>,
    /// Start a fresh run from compatible generator weights.
    #[arg(long, conflicts_with = "resume")]
    pub warm_start: Option<PathBuf>,
    /// Relaxation gradient (alien idea 02): `full` backpropagates through
    /// all T steps, `one-step` through the last one only.
    #[arg(long, default_value = "full")]
    pub relax_grad: String,
    /// With `--relax-grad one-step`: the final fraction of the steps trained
    /// with the full gradient (alien idea 11); 0 keeps one-step throughout.
    #[arg(long, default_value_t = 0.0)]
    pub exact_fraction: f64,
    /// `cosine` (warmup + cosine) or `wsd` (warmup, peak, then linear decay
    /// from `--wsd-decay-start`). Unset, the quality profile decides: `wsd`
    /// under `q1`, `cosine` under `legacy` (and for every resume of a run
    /// recorded before profiles).
    #[arg(long, value_parser = ["cosine", "wsd"])]
    pub lr_schedule: Option<String>,
    /// First step of the WSD decay (default: the exact-phase switch when
    /// `--exact-fraction` is set, else 80% of the steps).
    #[arg(long)]
    pub wsd_decay_start: Option<usize>,
    /// Weight λ of the soft code targets (alien idea 08); 0 keeps one-hot
    /// targets.
    #[arg(long, default_value_t = 0.0)]
    pub soft_target_lambda: f64,
    /// Mean mass p* of the hard code under the calibrated teacher.
    #[arg(long, default_value_t = 0.6)]
    pub soft_target_pstar: f64,
    /// `quantizer` (the tokenizer's soft assignment) or `uniform` (label
    /// smoothing at the quantizer target's entropy: the control).
    #[arg(long, default_value = "quantizer")]
    pub soft_target_kind: String,
    /// Weight μ of the replaced-conditioning detection loss (alien idea 14);
    /// a positive value adds the detection head.
    #[arg(long)]
    pub detect_weight: Option<f64>,
    /// After training, run the held-out replaced-conditioning detection test
    /// (alien idea 14) on the validation windows.
    #[arg(long)]
    pub detection_eval: bool,
    /// Level-DoReMi step size η (alien idea 16); needs
    /// `--level-dro-reference`.
    #[arg(long)]
    pub level_dro_eta: Option<f64>,
    /// Level-DoReMi mass c kept on the static level distribution.
    #[arg(long, default_value_t = 0.1)]
    pub level_dro_smoothing: f64,
    /// JSON array of the reference generator's final per-level validation CE.
    #[arg(long)]
    pub level_dro_reference: Option<PathBuf>,
    /// Probability that a training row of a level k ≥ 2 jumps one level
    /// (alien idea 05); a positive value adds the jump embedding.
    #[arg(long)]
    pub jump_prob: Option<f64>,
    /// Field-state carry-over (alien idea 06): each level starts from the
    /// previous level's relaxed state through a zero-initialised
    /// projection.
    #[arg(long)]
    pub carry_over: bool,
    /// Level-routed MLP expert groups (alien idea 20); 0 (the default)
    /// shares one MLP across levels.
    #[arg(long, default_value_t = 0)]
    pub level_experts: usize,
    /// Energy-field ridge rank (alien idea 24); 0 (the default) keeps the
    /// plain block interaction.
    #[arg(long, default_value_t = 0)]
    pub energy_rank: usize,
    /// Grokfast amplification α (alien idea 10); setting it turns the
    /// gradient filter on.
    #[arg(long)]
    pub grokfast_alpha: Option<f64>,
    /// Grokfast EMA decay β (default 0.98).
    #[arg(long, default_value_t = 0.98)]
    pub grokfast_beta: f64,
    /// Muon momentum (alien idea 12); setting it turns Muon updates for
    /// the field layers' 2-D weights on (incompatible with verified
    /// updates).
    #[arg(long)]
    pub muon_momentum: Option<f64>,
    /// Spectral cap on the field layers' weights (alien idea 12).
    #[arg(long)]
    pub spectral_cap: Option<f64>,
    /// Loss-gated backward exponent β (alien idea 13); setting it turns
    /// the gate on.
    #[arg(long)]
    pub loss_gated_beta: Option<f64>,
    /// Concept-horizon steps (alien idea 19; the heads `HorizonDraft`
    /// spends as a free speculative draft).
    #[arg(long)]
    pub horizon_steps: Option<usize>,
    /// Weight of the concept-horizon training loss (alien idea 19);
    /// needs `--horizon-steps`.
    #[arg(long, default_value_t = 0.0)]
    pub horizon_weight: f64,
    /// Also write the full train report as JSON to this file.
    #[arg(long)]
    pub report_json: Option<PathBuf>,
    /// Quality profile of a new run (`legacy` or `q1`, the default); a
    /// resume uses the one its state records (absent means legacy) and
    /// refuses a different explicit one.
    #[arg(long, value_enum)]
    pub profile: Option<crate::defaults::QualityProfile>,
    /// Train on a corpus without an admission record although the profile
    /// requires one (AntiCheat AC-04). Recorded in the state.
    #[arg(long)]
    pub unadmitted_corpus: bool,
    /// Train on a codec whose training recorded no held-out qualification
    /// although the profile requires one. Recorded in the state.
    #[arg(long)]
    pub unqualified_codec: bool,
}

/// Flags of `ncm generate`.
#[derive(Args, Debug, Clone)]
pub struct GenerateArgs {
    /// The frozen tokenizer checkpoint the generator was trained against
    /// (refused if its sha256 differs from the one the generator recorded).
    #[arg(long)]
    pub tokenizer: PathBuf,
    /// A generator checkpoint from `ncm train`.
    #[arg(long)]
    pub generator: PathBuf,
    /// Prompt text; omitted generates unconditionally.
    #[arg(long)]
    pub prompt: Option<String>,
    /// JSON array of prompt token IDs when using a different text tokenizer.
    #[arg(long, conflicts_with = "prompt")]
    pub prompt_token_ids: Option<PathBuf>,
    /// Load the BPE vocabulary and framing from a Nina instruction pack.
    #[arg(long)]
    pub pack: Option<PathBuf>,
    /// The prompt already uses the pack's question and answer framing.
    #[arg(long, requires = "pack")]
    pub framed: bool,
    /// Use the neural generator for every prompt in the pack.
    #[arg(long, requires = "pack")]
    pub neural_only: bool,
    /// Local prompts.chat catalog used by --template.
    #[arg(long, requires = "template")]
    pub catalog: Option<PathBuf>,
    /// Render this catalog template ID or title before generating.
    #[arg(long, requires = "catalog", conflicts_with_all = ["prompt", "prompt_token_ids"])]
    pub template: Option<String>,
    #[arg(long = "var", requires = "template", value_name = "NAME=VALUE")]
    pub variables: Vec<String>,
    /// Write the generated token ID rows as JSON.
    #[arg(long)]
    pub token_ids_json: Option<PathBuf>,
    /// Code sampling temperature (default 0 for packs and lexical codecs, 1 otherwise).
    #[arg(long)]
    pub temperature: Option<f64>,
    /// Read the complete UTF-8 prompt from stdin (up to the trained prefix
    /// width for a byte codec, or 1 MiB of text for a `--pack`).
    #[arg(long, conflicts_with_all = ["prompt", "prompt_token_ids", "template"])]
    pub prompt_stdin: bool,
    /// Emit generated text and inference counters as one JSON object.
    #[arg(long, conflicts_with = "show_thoughts")]
    pub json: bool,
    /// Run a budgeted experimental decoder with sampling and strategy settings from JSON.
    #[arg(long, conflicts_with_all = ["temperature", "top_k", "token_temperature", "seed", "mbr", "show_thoughts", "parallel_thinking"])]
    pub decode_policy: Option<PathBuf>,
    /// Keep the k most likely codes; 0 keeps all.
    #[arg(long, default_value_t = 0)]
    pub top_k: usize,
    /// Final token decode temperature; 0 is greedy.
    #[arg(long, default_value_t = 0.0)]
    pub token_temperature: f64,
    /// Minimum-Bayes-risk samples (1 disables MBR).
    #[arg(long, default_value_t = 1)]
    pub mbr: usize,
    /// Generate this many independent trajectories in one device batch and select by MBR.
    #[arg(long, conflicts_with_all = ["mbr", "show_thoughts"])]
    pub parallel_thinking: Option<usize>,
    #[arg(long, default_value_t = 0)]
    pub seed: u64,
    /// Override the relaxation depth T.
    #[arg(long)]
    pub thinking_steps: Option<usize>,
    /// Print every level's intermediate thoughts, decoded.
    #[arg(long)]
    pub show_thoughts: bool,
}

/// What `ncm train` did.
#[derive(Debug, Clone)]
pub struct GeneratorTrainSummary {
    pub report: crate::ncm::generator::NcmTrainReport,
    pub lengths: Vec<usize>,
    pub tokenizer_sha256: String,
}

impl GeneratorTrainSummary {
    pub fn render(&self) -> String {
        let r = &self.report;
        let mut out = format!(
            "concept-field generator: {} params, steps {}..{} ({} taken, {} skipped, {} clipped) in {:.1}s\n\
             loss first {:.4} last {:.4} mean {:.4}; trunk evaluations {}\n\
             tokenizer sha256 {}\n",
            r.params,
            r.start_step,
            r.start_step + r.steps_taken + r.steps_skipped,
            r.steps_taken,
            r.steps_skipped,
            r.steps_clipped,
            r.elapsed_secs,
            r.first_loss,
            r.last_loss,
            r.mean_loss,
            r.trunk_evals,
            self.tokenizer_sha256
        );
        out.push_str(&format!(
            "corruption replacements: {} uniform, {} self-conditioned\nexamples per level: {:?}\n",
            r.replaced_uniform, r.replaced_self, r.level_visits
        ));
        if r.verified_steps > 0 {
            out.push_str(&format!(
                "verified updates: {}, rejected attempts: {}\n",
                r.verified_steps, r.rejected_attempts
            ));
        }
        if r.loss_gated_skipped_rows > 0 {
            out.push_str(&format!(
                "loss-gated rows not differentiated: {}\n",
                r.loss_gated_skipped_rows
            ));
        }
        if let (Some(start), Some(end)) = (&r.val_start, &r.val_end) {
            out.push_str(&format!(
                "validation ({} windows, clean conditioning): weighted CE {:.4} -> {:.4} (uniform ln V = {:.4})\n\
                 level  len   CE start  CE end   acc end  unigram H\n",
                end.windows, start.weighted, end.weighted, end.uniform_baseline
            ));
            for k in 0..end.cross_entropy.len() {
                out.push_str(&format!(
                    "{:>5} {:>5} {:>9.4} {:>8.4} {:>8.3} {:>9.4}\n",
                    k,
                    self.lengths.get(k).copied().unwrap_or(0),
                    start.cross_entropy[k],
                    end.cross_entropy[k],
                    end.accuracy[k],
                    end.unigram_entropy[k]
                ));
            }
        }
        if let Some(hull) = &r.hull_end {
            out.push_str(&format!(
                "relaxed-state drift over {} positions (distance / median attractor spacing; min p10 p50 p90 max):\n\
                 to nearest attractor {:.3?}\nto soft mixture P·A   {:.3?}\n",
                hull.positions, hull.to_nearest, hull.to_mixture
            ));
        }
        out.push_str(&format!(
            "training time without validation {:.1}s; full-gradient steps {}\n",
            r.train_secs, r.full_gradient_steps
        ));
        if let Some(soft) = &r.soft_targets {
            out.push_str(&format!(
                "soft targets: sigma^2 {:.6?}\n  hard-code mass {:.4?}\n  target entropy {:.4?}\n  matched uniform weight {:.4?}\n",
                soft.sigma2, soft.hard_mass, soft.target_entropy, soft.uniform_weight
            ));
        }
        if let Some(mix) = &r.level_mix_end {
            out.push_str(&format!("level mix pi at the end {mix:.4?}\n"));
        }
        if let (Some(jump), Some(end)) = (&r.val_jump_end, &r.val_end) {
            out.push_str("level jump: CE given z^(k-2) (s = 2) against z^(k-1) (s = 1)\nlevel  CE s=1   CE s=2   delta\n");
            for k in 2..end.cross_entropy.len().min(jump.cross_entropy.len()) {
                out.push_str(&format!(
                    "{:>5} {:>8.4} {:>8.4} {:>7.4}\n",
                    k,
                    end.cross_entropy[k],
                    jump.cross_entropy[k],
                    jump.cross_entropy[k] - end.cross_entropy[k]
                ));
            }
        }
        if let Some(d) = &r.detection {
            use crate::ncm::generator::DetectionReport;
            out.push_str(&format!(
                "detection test (levels {:?}, rate {}, {} windows): AUC per level\n  head U {:.4?} mean {:.4}\n  head S {:.4?} mean {:.4}\n  head U (test half) {:.4?} mean {:.4}\n  head S (test half) {:.4?} mean {:.4}\n  probe U (test half) {:.4?} mean {:.4}\n  probe S (test half) {:.4?} mean {:.4}\n  positive rate U {:.3?} S {:.3?}\n",
                d.levels,
                d.rate,
                d.windows,
                d.head_uniform,
                DetectionReport::mean(&d.head_uniform),
                d.head_self,
                DetectionReport::mean(&d.head_self),
                d.head_uniform_test,
                DetectionReport::mean(&d.head_uniform_test),
                d.head_self_test,
                DetectionReport::mean(&d.head_self_test),
                d.probe_uniform_test,
                DetectionReport::mean(&d.probe_uniform_test),
                d.probe_self_test,
                DetectionReport::mean(&d.probe_self_test),
                d.positive_uniform,
                d.positive_self
            ));
        }
        if let Some(path) = &r.checkpoint {
            out.push_str(&format!("checkpoint: {}\n", path.display()));
        }
        out
    }
}

/// What `ncm generate` produced.
#[derive(Debug, Clone)]
pub struct GenerateSummary {
    pub generation: crate::ncm::generator::Generation,
    pub text: Vec<String>,
    /// `(level, step, text)` for every recorded thought.
    pub thoughts: Vec<(usize, usize, String)>,
    pub levels: usize,
    json: bool,
    prompt_bytes: usize,
    experimental: Option<ExperimentalDecodeReport>,
}

#[derive(Debug, serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct DecodePolicy {
    decode: DecodeConfig,
    budget: DecodeBudget,
    /// Same generator weights read out at a shallower depth, including zero.
    draft_thinking_steps: Option<usize>,
    /// Draft each level from the previous level's concept-horizon head
    /// (alien idea 19) instead of a second forward: free by construction.
    /// Mutually exclusive with `draft_thinking_steps`.
    #[serde(default)]
    horizon_draft: bool,
}

#[derive(Debug, Clone, serde::Serialize)]
struct ExperimentalDecodeReport {
    #[serde(flatten)]
    counters: DecodeReport,
    target_trunk_evaluations: usize,
    draft_trunk_evaluations: usize,
}

impl GenerateSummary {
    pub fn render(&self) -> String {
        let g = &self.generation;
        if self.json {
            let mut report = serde_json::json!({
                "text": self.text,
                "prompt_bytes": self.prompt_bytes,
                "levels": self.levels,
                "level_calls": g.nfe_total,
                "trunk_evaluations": g.trunk_evals,
            });
            if let Some(experimental) = &self.experimental {
                report["decode"] = serde_json::json!(experimental);
            }
            return format!("{report}\n");
        }
        let mut out = format!(
            "NFE {} level calls per sample (K = {}), {} total over {} sample(s); trunk evaluations {}; \
             position-steps {} of budget {} ({} crystallised); codec reconstruct {} decode {}\n",
            g.nfe_per_sample,
            self.levels,
            g.nfe_total,
            g.samples,
            g.trunk_evals,
            g.position_steps,
            g.position_budget,
            g.crystallised,
            g.reconstruct_calls,
            g.decode_calls
        );
        if g.nfe_total == 0 {
            out.push_str("Answer computed directly from the prompt.\n");
        }
        if let Some(mbr) = &g.mbr {
            out.push_str(&format!(
                "MBR over {} samples (normalised Hamming medoid): chosen {:?}, mean distance {:.3?}\n",
                mbr.samples, mbr.chosen, mbr.mean_distance
            ));
        }
        if let Some(experimental) = &self.experimental {
            let counters = &experimental.counters;
            out.push_str(&format!(
                "decode used {} levels, {} particles, {} drafted calls, {} accepted levels, {} rejected levels, {} probes, budget stopped {}\n",
                counters.levels_used, counters.particles, counters.draft_calls,
                counters.accepted_drafts, counters.rejected_drafts, counters.probes,
                counters.stopped_by_budget
            ));
        }
        for (level, step, text) in &self.thoughts {
            out.push_str(&format!("thought level {level} step {step}: {text:?}\n"));
        }
        for text in &self.text {
            out.push_str("---\n");
            out.push_str(text);
            out.push_str("\n---\n");
        }
        out
    }
}

/// Load a tokenizer checkpoint with the architecture its training state
/// records, frozen.
pub fn load_tokenizer<B: burn::tensor::backend::Backend<FloatElem = f32>>(
    path: &std::path::Path,
    device: &B::Device,
) -> Result<crate::ncm::tokenizer::NcmTokenizer<B>> {
    use anyhow::Context as _;
    use burn::module::Module as _;
    let state = crate::checkpoint::TrainState::for_model(path)?
        .with_context(|| format!("no training state next to {}", path.display()))?;
    anyhow::ensure!(
        state.kind == crate::ncm::tokenizer::train::STATE_KIND,
        "{} was written by the '{}' trainer, not a tokenizer",
        path.display(),
        state.kind
    );
    state.verify_files(&crate::checkpoint::TrainState::dir_for(path))?;
    let config: NcmTokenizerConfig = serde_json::from_value(
        state
            .config
            .get("tokenizer")
            .cloned()
            .context("the training state records no tokenizer config")?,
    )
    .context("parse the recorded tokenizer config")?;
    let model = crate::ncm::tokenizer::NcmTokenizer::<B>::new(&config, device)?;
    crate::tensor_ext::force_initialization(&model);
    let model = crate::checkpoint::load::<B, _>(model, path, device)?;
    let invalid = crate::quality::non_finite_parameters(&model);
    anyhow::ensure!(
        invalid == 0,
        "{} contains {invalid} non-finite codec parameter tensors",
        path.display()
    );
    Ok(model.no_grad())
}

pub(super) fn lexicalize_checkpoint(
    source: &std::path::Path,
    out: &std::path::Path,
    special: super::instruction::SpecialTokens,
    pack: Option<&super::workflow::Pack>,
    device: &burn_ndarray::NdArrayDevice,
) -> Result<PathBuf> {
    use crate::checkpoint::{self, TrainState};
    use anyhow::Context as _;
    let mut state =
        TrainState::for_model(source)?.context("lexical source has no checkpoint state")?;
    let model = load_tokenizer::<Cpu>(source, device)?;
    if let Some(pack) = pack {
        pack.check_codec(&model)?;
        pack.check_checkpoint_vocabulary(source)?;
    }
    let model = model.into_lexical(pack.map_or(special, |pack| pack.special))?;
    let lineage = state.model.sha256.clone();
    checkpoint::save_training_checkpoint(&model, out, "ncm-tokenizer", |entry, _| {
        state.step = 0;
        state.host_rng = serde_json::Value::Null;
        state.config["tokenizer"] = serde_json::to_value(model.config())?;
        state.build = checkpoint::BuildInfo::current();
        state.model = entry;
        state.optimizer = None;
        state.ema = None;
        state.head = None;
        state.head_optimizer = None;
        state.extras = serde_json::json!({"lexical_source_sha256": lineage});
        if let Some(pack) = pack {
            state.extras["vocabulary_sha256"] = pack.vocabulary_digest().into();
        }
        state.saved_unix_secs = checkpoint::unix_now();
        Ok(state)
    })
}

fn generator_config(args: &GeneratorTrainArgs) -> Result<crate::ncm::generator::NcmTrainConfig> {
    use crate::ncm::generator::{
        AdaptiveThinking, FineLevelDepth, FineLocalConfig, LevelDro, LossEstimator, LrShape,
        NcmComputeSchedule, NcmGeneratorConfig, NcmTrainConfig, RelaxGrad, SoftTargetKind,
        SoftTargets,
    };
    use anyhow::Context as _;
    let mut model = match NcmGeneratorConfig::preset(&args.config) {
        Ok(config) => config,
        Err(preset_err) => {
            let text = std::fs::read_to_string(&args.config).map_err(|err| {
                anyhow::anyhow!(
                    "{preset_err}; and reading {} as JSON failed: {err}",
                    args.config
                )
            })?;
            serde_json::from_str(&text)
                .map_err(|err| anyhow::anyhow!("parse {}: {err}", args.config))?
        }
    };
    if let Some(alpha) = args.alpha {
        model.alpha = alpha;
    }
    if let Some(steps) = args.thinking_steps {
        model.thinking_steps = steps;
    }
    if let Some(blocks) = args.refinement_blocks {
        model.refinement_blocks = Some(blocks);
    }
    match (args.fine_level_start, args.fine_level_blocks) {
        (Some(start), Some(blocks)) => {
            model.fine_level_depth = Some(FineLevelDepth { start, blocks })
        }
        (None, None) => {}
        _ => {
            anyhow::bail!("fine-level depth needs both --fine-level-start and --fine-level-blocks")
        }
    }
    match (
        args.fine_local_start,
        args.fine_local_width,
        args.fine_local_window,
    ) {
        (Some(start), Some(width), Some(window)) => {
            model.fine_local = Some(FineLocalConfig {
                start,
                width,
                window,
            })
        }
        (None, None, None) => {}
        _ => anyhow::bail!("fine-local refinement needs a start level, width, and window"),
    }
    model.rope_geodesic |= args.rope_geodesic;
    model.reuse_prompt_projections |= args.reuse_prompt_projections;
    model.compact_queries |= args.compact_queries;
    if let Some(rank) = args.adapter_rank {
        model.adapter_rank = Some(rank);
    }
    if let Some(len) = args.prompt_len {
        model.prompt_len = len;
    }
    if let Some(weight) = args.deep_supervision {
        model.deep_supervision = weight;
    }
    if args.zero_init_block_out {
        model.zero_init_block_out = true;
    }
    if let Some(scale) = &args.attractor_scale {
        model.attractor_scale = crate::ncm::generator::AttractorScale::parse(scale)?;
    }
    if let Some(weight) = args.anchor_weight {
        model.anchor_weight = weight;
    }
    if let Some(p) = args.self_prob {
        model.corruption.self_prob = p;
    }
    if let Some(confidence) = args.adaptive_confidence {
        model.adaptive = Some(AdaptiveThinking {
            confidence,
            budget_factor: args.adaptive_budget,
            max_steps_per_position: args.adaptive_cap.unwrap_or(2 * model.thinking_steps),
        });
    }
    if let Some(weight) = args.detect_weight {
        model.detect_weight = weight;
    }
    if let Some(p) = args.jump_prob {
        model.jump_prob = p;
    }
    if args.carry_over {
        model.carry_over = true;
    }
    if args.level_experts > 0 {
        model.level_experts = args.level_experts;
    }
    if args.energy_rank > 0 {
        model.energy_rank = args.energy_rank;
    }
    if let Some(steps) = args.horizon_steps {
        model.horizon_steps = steps;
    }
    let estimator = match args.estimator.as_str() {
        "sampled" => LossEstimator::SampledLevel,
        "all" => LossEstimator::AllLevels,
        other => anyhow::bail!("unknown estimator {other:?} (sampled, all)"),
    };
    let relax_grad = RelaxGrad::parse(&args.relax_grad)?;
    let saved = args
        .resume
        .as_deref()
        .map(|path| {
            let state = crate::checkpoint::TrainState::for_model(path)?
                .with_context(|| format!("missing training state for {}", path.display()))?;
            serde_json::from_value::<NcmTrainConfig>(state.config)
                .context("parse saved generator update settings")
        })
        .transpose()?;
    // A resume keeps the profile (and the waivers) its state records; a
    // record without a profile is a legacy run and keeps legacy defaults.
    let quality_profile = crate::defaults::resolve(
        args.profile,
        saved.as_ref().map(|config| config.quality_profile),
    )?;
    let table = crate::defaults::defaults(quality_profile).ncm_generator;
    let switch = ((1.0 - args.exact_fraction) * args.steps as f64).round() as usize;
    let default_decay_start = if args.exact_fraction > 0.0 {
        switch
    } else {
        (0.8 * args.steps as f64).round() as usize
    };
    let lr_schedule = match &args.lr_schedule {
        Some(schedule) => schedule.clone(),
        // The profile's WSD needs room for its decay after the warmup; a run
        // too short for one keeps the cosine shape (an explicit
        // `--lr-schedule wsd` is still refused there, as before).
        None if table.lr_schedule == "wsd"
            && args.wsd_decay_start.unwrap_or(default_decay_start) < args.warmup =>
        {
            "cosine".to_string()
        }
        None => table.lr_schedule.to_string(),
    };
    let ordered_records = args.ordered_records.unwrap_or(
        table.ordered_records_when_aligned && (args.aligned_windows || args.aligned_records),
    );
    let lr_shape = match lr_schedule.as_str() {
        "cosine" => LrShape::WarmupCosine,
        "wsd" => LrShape::WarmupStableDecay {
            decay_start: args.wsd_decay_start.unwrap_or(default_decay_start),
        },
        other => anyhow::bail!("unknown learning-rate schedule {other:?} (cosine, wsd)"),
    };
    anyhow::ensure!(
        args.wsd_decay_start.is_none() || matches!(lr_shape, LrShape::WarmupStableDecay { .. }),
        "--wsd-decay-start requires --lr-schedule wsd"
    );
    let soft_targets = if args.soft_target_lambda > 0.0 {
        let kind = match args.soft_target_kind.as_str() {
            "quantizer" => SoftTargetKind::Quantizer,
            "uniform" => SoftTargetKind::Uniform,
            other => anyhow::bail!("unknown soft-target kind {other:?} (quantizer, uniform)"),
        };
        Some(SoftTargets {
            lambda: args.soft_target_lambda,
            pstar: args.soft_target_pstar,
            kind,
        })
    } else {
        None
    };
    let level_dro = match (args.level_dro_eta, &args.level_dro_reference) {
        (Some(eta), Some(path)) => {
            let text = std::fs::read_to_string(path)
                .map_err(|err| anyhow::anyhow!("read {}: {err}", path.display()))?;
            let reference: Vec<f64> = serde_json::from_str(&text).map_err(|err| {
                anyhow::anyhow!("parse {} as a JSON array of CEs: {err}", path.display())
            })?;
            Some(LevelDro {
                eta,
                smoothing: args.level_dro_smoothing,
                reference,
            })
        }
        (None, None) => None,
        _ => anyhow::bail!("Level-DoReMi needs both --level-dro-eta and --level-dro-reference"),
    };
    let defaults = NcmComputeSchedule::default();
    let compute_schedule = NcmComputeSchedule {
        single_pass_probability: args
            .single_pass_probability
            .unwrap_or(defaults.single_pass_probability),
        self_condition_step_probability: args
            .self_condition_step_probability
            .unwrap_or(defaults.self_condition_step_probability),
        level_cost_exponent: args
            .level_cost_exponent
            .unwrap_or(defaults.level_cost_exponent),
        trim_prompt_padding: args.trim_prompt_padding,
        cache_attractor_norms: args.cache_attractor_norms,
        cache_codec_windows: args.cache_codec_windows,
        paired_batch_sampling: args.paired_batch_sampling,
        aligned_records: args.aligned_records,
        bucket_prompt_padding: args.bucket_prompt_padding,
        variance_aware_levels: args.variance_aware_levels,
        adapter_only: args.adapter_only,
        cache_feature_windows: args.cache_feature_windows,
    };
    let saved_policy = saved.as_ref().and_then(|config| config.verified_updates);
    let verify_updates = args
        .verify_updates
        .unwrap_or(saved.is_none() || saved_policy.is_some());
    anyhow::ensure!(
        verify_updates
            || (args.update_retries.is_none()
                && args.retry_backoff.is_none()
                && args.max_batch_loss_increase.is_none()),
        "retry and loss guard options require verified updates"
    );
    let policy = saved_policy.unwrap_or_default(); // audit-allow: an absent Option uses its existing default value; this does not discard a Result
    let config = NcmTrainConfig {
        model,
        steps: args.steps,
        stop_at: args.stop_at,
        batch_size: args.batch_size,
        step_batches: args
            .step_batches
            .unwrap_or_else(|| saved.as_ref().map_or(2, |config| config.step_batches)),
        verified_updates: verify_updates.then_some(super::generator::VerifiedUpdates {
            retries: args.update_retries.unwrap_or(policy.retries),
            backoff: args.retry_backoff.unwrap_or(policy.backoff),
            max_batch_loss_increase: args
                .max_batch_loss_increase
                .or(policy.max_batch_loss_increase),
        }),
        peak_lr: args.lr,
        min_lr: args.min_lr,
        warmup_steps: args.warmup,
        lr_shape,
        weight_decay: args.weight_decay,
        grad_clip: args.grad_clip,
        seed: args.seed,
        estimator,
        aligned_windows: args.aligned_windows,
        continuation_windows: args.continuation_windows,
        ordered_records,
        val_every: args.val_every,
        val_windows: args.val_windows,
        checkpoint_every: args.checkpoint_every,
        out_dir: Some(args.out.clone()),
        relax_grad,
        exact_fraction: args.exact_fraction,
        soft_targets,
        target_pad_weight: args.target_pad_weight,
        target_pad_budget: args.target_pad_budget,
        finest_loss_share: args.finest_loss_share,
        loss_chunk_rows: args.loss_chunk_rows,
        rollout_probability: args.rollout_probability,
        decoded_token_weight: args.decoded_token_weight,
        level_dro,
        grokfast: args
            .grokfast_alpha
            .map(|alpha| super::generator::GrokfastConfig {
                alpha,
                beta: args.grokfast_beta,
            }),
        muon: args
            .muon_momentum
            .map(|momentum| super::generator::MuonConfig { momentum }),
        spectral_cap: args.spectral_cap,
        loss_gated: args
            .loss_gated_beta
            .map(|beta| super::generator::LossGatedConfig { beta }),
        horizon_weight: args.horizon_weight,
        compute_schedule: (compute_schedule != defaults).then_some(compute_schedule),
        detection_eval: args.detection_eval,
        quality_profile,
        unadmitted_corpus: args.unadmitted_corpus
            || saved
                .as_ref()
                .is_some_and(|config| config.unadmitted_corpus),
        unqualified_codec: args.unqualified_codec
            || saved
                .as_ref()
                .is_some_and(|config| config.unqualified_codec),
    };
    config.validate()?;
    Ok(config)
}

/// Whether the codec at `tokenizer` is qualified for generator training: a
/// lexical codec reconstructs exactly by construction; a trained one must
/// have recorded a separate held-out validation corpus and at least one
/// held-out evaluation in its training state.
pub fn codec_qualification(tokenizer: &std::path::Path) -> Result<String> {
    use anyhow::Context as _;
    let state = crate::checkpoint::TrainState::for_model(tokenizer)?
        .with_context(|| format!("no training state next to {}", tokenizer.display()))?;
    if state.config["tokenizer"]["lexical"].is_object() {
        return Ok("lexical codec: exact reconstruction by construction".into());
    }
    let validation = state.config["val_corpora"].as_array().map_or(0, Vec::len);
    let evaluations = state.extras["evals"].as_array().map_or(0, Vec::len);
    anyhow::ensure!(
        validation > 0 && evaluations > 0,
        "{} is not qualified for generator training: its training recorded {validation} \
         separate held-out validation corpora and {evaluations} held-out evaluations (both must \
         be positive). Retrain or resume the codec with --val-corpus, lexicalize it, or pass \
         --unqualified-codec (recorded) or --profile legacy",
        tokenizer.display()
    );
    Ok(format!(
        "trained codec: {validation} held-out corpora, {evaluations} evaluations recorded"
    ))
}

fn train_generator_cli<B: Backend<FloatElem = f32>>(
    args: GeneratorTrainArgs,
    device: &B::Device,
    progress: &mut dyn FnMut(&str),
) -> Result<GeneratorTrainSummary> {
    use crate::ncm::generator::{
        resume_point, train_generator, warm_start_generator, CodecShape, NcmGenerator,
        NcmTrainData, TrainSession,
    };
    use crate::ncm::ConceptCodec as _;
    use burn::module::Module as _;
    let config = generator_config(&args)?;
    let table = crate::defaults::defaults(config.quality_profile);
    if !config.quality_profile.is_legacy() {
        progress(&crate::defaults::describe(
            config.quality_profile,
            args.resume.is_some(),
        ));
    }
    if table.ncm_generator.require_codec_qualification && !config.unqualified_codec {
        progress(&format!(
            "codec qualified: {}",
            codec_qualification(&args.tokenizer)?
        ));
    }
    require_admitted(
        table.admission.require_admitted_corpora && !config.unadmitted_corpus,
        [args.corpus.as_path()],
        progress,
    )?;
    let tokenizer = load_tokenizer::<Autodiff<B>>(&args.tokenizer, device)?;
    let tokenizer = if config.decoded_token_weight.unwrap_or(0.0) > 0.0 {
        tokenizer.no_grad()
    } else {
        tokenizer
    };
    let tokenizer_sha256 = crate::checkpoint::file_sha256_hex(&args.tokenizer)?;
    let shape = CodecShape::of(&tokenizer)?;
    let (model, resume) = match &args.resume {
        Some(path) => {
            let (model, point) =
                resume_point::<Autodiff<B>>(path, &config, &shape, &tokenizer_sha256, device)?;
            (model, Some(point))
        }
        None => {
            B::seed(device, args.seed);
            let model = match &args.warm_start {
                Some(path) => warm_start_generator::<Autodiff<B>>(
                    path,
                    &config.model,
                    &shape,
                    &tokenizer_sha256,
                    device,
                )?,
                None => NcmGenerator::<Autodiff<B>>::new(&config.model, &shape, device)?,
            };
            (model, None)
        }
    };
    progress(&format!(
        "concept-field generator {} params; tokenizer levels {:?}, codebook {}, latent {}",
        model.num_params(),
        shape.lengths,
        shape.codebook_size,
        shape.latent_dim
    ));
    let mut train = crate::corpus::TokenCorpus::streaming(&args.corpus)?;
    let mut val = args
        .val_corpus
        .as_ref()
        .map(|p| crate::corpus::TokenCorpus::streaming(p))
        .transpose()?;
    let data = NcmTrainData {
        train: &mut train,
        validation: val.as_mut(),
    };
    let session = TrainSession {
        tokenizer_sha256: tokenizer_sha256.clone(),
        resume,
    };
    let log_every = args.log_every.max(1);
    let (_, report) = train_generator(
        model,
        &tokenizer,
        data,
        &config,
        session,
        device,
        &mut |log| {
            if log.step % log_every == 0 || log.val.is_some() || log.rejected_attempts > 0 {
                progress(&format!(
                    "step {}: loss {:.4} lr {:.2e} grad {:.3}{} rejected {} levels {:?} t {:.1}s",
                    log.step,
                    log.loss,
                    log.lr,
                    log.grad_norm,
                    if log.clipped { " (clipped)" } else { "" },
                    log.rejected_attempts,
                    log.level_rows,
                    log.elapsed_secs
                ));
            }
            if let Some(val) = &log.val {
                progress(&format!(
                    "  val weighted CE {:.4}, per level {:.3?}",
                    val.weighted, val.cross_entropy
                ));
            }
            if let Some(mix) = &log.level_mix {
                if log.step % log_every == 0 {
                    progress(&format!("  level mix pi {mix:.4?}"));
                }
            }
        },
    )?;
    if let Some(path) = &args.report_json {
        let text = serde_json::to_string_pretty(&report)
            .map_err(|err| anyhow::anyhow!("serialise the train report: {err}"))?;
        std::fs::write(path, text)
            .map_err(|err| anyhow::anyhow!("write {}: {err}", path.display()))?;
    }
    Ok(GeneratorTrainSummary {
        report,
        lengths: tokenizer.schedule().lengths().to_vec(),
        tokenizer_sha256,
    })
}

fn decode_with_policy<B: Backend<FloatElem = f32>>(
    model: &crate::ncm::generator::NcmGenerator<B>,
    tokenizer: &crate::ncm::tokenizer::NcmTokenizer<B>,
    prompt: Option<burn::tensor::Tensor<B, 2, burn::tensor::Int>>,
    relax: crate::ncm::generator::RelaxOptions,
    policy: DecodePolicy,
    device: &B::Device,
) -> Result<(crate::ncm::generator::Generation, ExperimentalDecodeReport)> {
    use crate::ncm::decode::Decoder;
    use crate::ncm::generator::{ConceptFieldLm, Generation, LevelTrace};
    use anyhow::ensure;

    ensure!(
        relax.steps > 0,
        "target generation needs at least one latent step"
    );
    ensure!(
        policy.decode.outline_cache.is_none(),
        "outline caching needs a persistent decoder and is unavailable for a single request"
    );
    ensure!(
        !(policy.horizon_draft && policy.draft_thinking_steps.is_some()),
        "horizon_draft and draft_thinking_steps are alternative draft sources; set at most one"
    );
    ensure!(
        policy.decode.speculation.is_some()
            == (policy.draft_thinking_steps.is_some() || policy.horizon_draft),
        "speculation and a draft source (draft_thinking_steps or horizon_draft) must be set \
         together"
    );
    if policy.horizon_draft {
        ensure!(
            model.horizon().is_some(),
            "horizon_draft needs concept-horizon heads (train with --horizon-steps)"
        );
    }
    let target = ConceptFieldLm::new(model, tokenizer, relax)?;
    let draft = policy
        .draft_thinking_steps
        .map(|depth| {
            ensure!(
                depth < relax.steps,
                "draft depth must be lower than target depth"
            );
            ConceptFieldLm::new(
                model,
                tokenizer,
                crate::ncm::generator::RelaxOptions {
                    steps: depth,
                    adaptive: None,
                    ..relax
                },
            )
        })
        .transpose()?;
    let horizon_draft = if policy.horizon_draft {
        Some(crate::ncm::generator::HorizonDraft::new(&target))
    } else {
        None
    };
    let mut decoder = Decoder::new(tokenizer, &target, device);
    if let Some(draft) = &draft {
        decoder = decoder.with_draft(draft);
    }
    if let Some(horizon_draft) = &horizon_draft {
        decoder = decoder.with_draft(horizon_draft);
    }
    let result = decoder.decode(prompt, 1, &policy.decode, &policy.budget, None)?;
    let target_traces = target.take_traces()?;
    let draft_traces = match &draft {
        Some(draft) => draft.take_traces()?,
        None => Vec::new(),
    };
    let trunk_calls =
        |traces: &[LevelTrace]| traces.iter().map(|trace| trace.usage.rounds).sum::<usize>();
    let target_trunk_evaluations = trunk_calls(&target_traces);
    let draft_trunk_evaluations = trunk_calls(&draft_traces);
    let usages = target_traces
        .iter()
        .chain(&draft_traces)
        .map(|trace| &trace.usage);
    let tokens = result
        .tokens
        .into_iter()
        .map(|row| {
            row.into_iter()
                .map(u32::try_from)
                .collect::<std::result::Result<_, _>>()
        })
        .collect::<std::result::Result<_, _>>()?;
    let codes = result
        .codes
        .into_iter()
        .map(|level| {
            level
                .into_iter()
                .flatten()
                .map(i64::try_from)
                .collect::<std::result::Result<_, _>>()
        })
        .collect::<std::result::Result<_, _>>()?;
    let report = result.report;
    Ok((
        Generation {
            tokens,
            codes,
            nfe_per_sample: report.level_calls,
            nfe_total: report.level_calls,
            samples: 1,
            trunk_evals: target_trunk_evaluations + draft_trunk_evaluations,
            position_steps: usages.clone().flat_map(|usage| &usage.position_steps).sum(),
            position_budget: usages.clone().flat_map(|usage| &usage.budget).sum(),
            crystallised: usages.flat_map(|usage| &usage.crystallised).sum(),
            reconstruct_calls: report.reconstructs,
            decode_calls: report.decodes,
            thoughts: Vec::new(),
            mbr: None,
        },
        ExperimentalDecodeReport {
            counters: report,
            target_trunk_evaluations,
            draft_trunk_evaluations,
        },
    ))
}

fn generate_cli<B: Backend<FloatElem = f32>>(
    args: GenerateArgs,
    device: &B::Device,
) -> Result<GenerateSummary> {
    use crate::ncm::generator::{
        generate, generate_parallel, load_generator, thought_readout, CodeSampling,
        GenerateOptions, Generation,
    };
    use crate::ncm::ConceptCodec as _;
    use anyhow::Context as _;
    use std::io::Read as _;
    /// Longest `--prompt-stdin` text read for a `--pack`; the token width is
    /// checked after encoding.
    const PACK_STDIN_BYTES: usize = 1 << 20;
    let tokenizer = load_tokenizer::<B>(&args.tokenizer, device)?;
    let tokenizer_sha256 = crate::checkpoint::file_sha256_hex(&args.tokenizer)?;
    let loaded = load_generator::<B>(&args.generator, device)?;
    anyhow::ensure!(
        loaded.tokenizer_sha256 == tokenizer_sha256,
        "the generator was trained against tokenizer {}, not {}",
        loaded.tokenizer_sha256,
        tokenizer_sha256
    );
    let config = &loaded.spec.config;
    let bytes = crate::tokenizer::ByteTokenizer::new();
    let pack = args
        .pack
        .as_deref()
        .map(super::workflow::Pack::load)
        .transpose()?;
    let bpe = pack
        .as_ref()
        .map(|pack| {
            pack.check_codec(&tokenizer)?;
            pack.check_checkpoint_vocabulary(&args.tokenizer)?;
            anyhow::ensure!(
                pack.prompt == config.prompt_len && usize::from(pack.special.pad) == config.pad_id,
                "generator prompt layout differs from the Nina pack"
            );
            pack.text_tokenizer()
        })
        .transpose()?;
    let controls = tokenizer.lexical_tokens();
    let byte_vocab = tokenizer.vocab_size() == bytes.vocab_size()
        && controls.is_none_or(|special| {
            use crate::tokenizer::Special;
            special.bos == Special::Bos.id()
                && special.eos == Special::Eos.id()
                && special.pad == Special::Pad.id()
        });
    let stdin_text = if args.prompt_stdin {
        anyhow::ensure!(config.prompt_len > 0, "this generator has no prompt prefix");
        let limit = if bpe.is_some() {
            PACK_STDIN_BYTES
        } else {
            config.prompt_len
        };
        let mut text = String::new();
        std::io::stdin()
            .take(u64::try_from(limit)?.saturating_add(1))
            .read_to_string(&mut text)?;
        anyhow::ensure!(
            text.len() <= limit && !text.is_empty(),
            "stdin needs 1 to {limit} UTF-8 prompt bytes"
        );
        Some(text)
    } else {
        None
    };
    let text = match (&args.catalog, &args.template) {
        (Some(path), Some(name)) => Some(super::prompts::render_text(path, name, &args.variables)?),
        _ => stdin_text.or_else(|| args.prompt.clone()),
    };
    anyhow::ensure!(
        byte_vocab
            || bpe.is_some()
            || (text.is_none() && args.token_ids_json.is_some() && !args.show_thoughts),
        "a non-byte codec needs --pack for text I/O or --prompt-token-ids and --token-ids-json"
    );
    let prompt_ids = match (&text, &args.prompt_token_ids) {
        (Some(text), None) => Some(match &bpe {
            Some(bpe) => {
                anyhow::ensure!(!text.trim().is_empty(), "prompt text is empty");
                let input = if args.framed {
                    text.clone()
                } else {
                    super::instruction::frame_question(text)
                };
                let ids = bpe
                    .encode(&input)?
                    .into_iter()
                    .map(u16::try_from)
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                anyhow::ensure!(
                    ids.len() <= config.prompt_len,
                    "prompt has {} tokens for width {}",
                    ids.len(),
                    config.prompt_len
                );
                ids
            }
            None => bytes.encode(text),
        }),
        (None, Some(path)) => {
            let data = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
            let ids = serde_json::from_slice::<Vec<u16>>(&data)
                .with_context(|| format!("read prompt token IDs from {}", path.display()))?;
            anyhow::ensure!(
                ids.iter()
                    .all(|&id| usize::from(id) < tokenizer.vocab_size()),
                "prompt token ID outside the codec vocabulary"
            );
            Some(ids)
        }
        (None, None) => None,
        (Some(_), Some(_)) => anyhow::bail!("provide text or token IDs for the prompt"),
    };
    // The prompt width the generator actually sees (a longer prompt keeps its
    // last `prompt_len` tokens).
    let prompt_bytes = prompt_ids
        .as_ref()
        .map_or(0, |ids| ids.len().min(config.prompt_len));
    let solve_exact = !args.neural_only
        && !args.show_thoughts
        && args.decode_policy.is_none()
        && args.thinking_steps.is_none()
        && args
            .temperature
            .is_none_or(|temperature| temperature == 0.0)
        && args.token_temperature == 0.0
        && args.top_k == 0
        && args.mbr == 1
        && args.parallel_thinking.is_none();
    let solved = match (&pack, &bpe, &prompt_ids) {
        (Some(pack), Some(bpe), Some(ids)) if solve_exact => {
            super::grounding::solve_tokens(ids, bpe, pack.special, pack.response)?
        }
        _ => None,
    };
    let prompt = match prompt_ids {
        Some(ids) if config.prompt_len > 0 => Some(crate::ncm::generator::prompt_tensor::<B>(
            &ids,
            config.prompt_len,
            config.pad_id,
            1,
            device,
        )),
        Some(_) => anyhow::bail!("this generator was trained without a prompt (prompt_len 0)"),
        None => None,
    };
    let mut relax = config.relax();
    if let Some(steps) = args.thinking_steps {
        relax.steps = steps;
    }
    let options = GenerateOptions {
        codes: CodeSampling {
            temperature: args
                .temperature
                .unwrap_or(if args.parallel_thinking.is_some() {
                    0.7
                } else if controls.is_some() || pack.is_some() {
                    0.0
                } else {
                    1.0
                }),
            top_k: args.top_k,
        },
        token_temperature: args.token_temperature,
        mbr_samples: args.parallel_thinking.unwrap_or(args.mbr),
        seed: args.seed,
        relax,
        record_thoughts: args.show_thoughts,
    };
    let (generation, experimental) = match solved {
        Some((_, tokens)) => (
            Generation {
                tokens: vec![tokens],
                codes: Vec::new(),
                nfe_per_sample: 0,
                nfe_total: 0,
                samples: 1,
                trunk_evals: 0,
                position_steps: 0,
                position_budget: 0,
                crystallised: 0,
                reconstruct_calls: 0,
                decode_calls: 0,
                thoughts: Vec::new(),
                mbr: None,
            },
            None,
        ),
        None => match &args.decode_policy {
            Some(path) => {
                let policy_bytes =
                    std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
                let policy = serde_json::from_slice(&policy_bytes)
                    .with_context(|| format!("parse decode policy {}", path.display()))?;
                let (generation, report) =
                    decode_with_policy(&loaded.model, &tokenizer, prompt, relax, policy, device)?;
                (generation, Some(report))
            }
            None if args.parallel_thinking.is_some() => (
                generate_parallel(&loaded.model, &tokenizer, prompt, 1, &options)?,
                None,
            ),
            None => (
                generate(&loaded.model, &tokenizer, prompt, 1, &options)?,
                None,
            ),
        },
    };
    if let Some(path) = &args.token_ids_json {
        let json = serde_json::to_vec(&generation.tokens)?;
        crate::interop::write_atomic(path, &json)?;
    }
    let render = |ids: &[u32]| -> Result<String> {
        if let (Some(bpe), Some(pack)) = (&bpe, &pack) {
            let ids: Vec<_> = ids
                .iter()
                .copied()
                .take_while(|&id| id != u32::from(pack.special.eos))
                .filter(|&id| {
                    id != u32::from(pack.special.bos) && id != u32::from(pack.special.pad)
                })
                .collect();
            return bpe.decode(&ids);
        }
        let ids: Vec<u16> = ids
            .iter()
            .map(|&t| u16::try_from(t).unwrap_or(u16::MAX))
            .collect();
        Ok(bytes.decode_lossy(&ids))
    };
    let mut thoughts = Vec::new();
    for level in &generation.thoughts {
        for (step, codes) in level.state_codes.iter().enumerate() {
            let text = thought_readout(
                &tokenizer,
                &generation.codes[..level.level],
                codes,
                1,
                device,
            )?;
            thoughts.push((
                level.level,
                step,
                text.first()
                    .map(|t| render(t))
                    .transpose()?
                    .unwrap_or_default(), // audit-allow: an absent Option uses its existing default value; this does not discard a Result
            ));
        }
    }
    let text = if byte_vocab || bpe.is_some() {
        generation
            .tokens
            .iter()
            .map(|t| render(t))
            .collect::<Result<_>>()?
    } else {
        Vec::new()
    };
    Ok(GenerateSummary {
        generation,
        text,
        thoughts,
        levels: tokenizer.schedule().levels(),
        json: args.json,
        prompt_bytes,
        experimental,
    })
}

// ------------------------------------------------- byte-level NCM runs --

/// Flags of `ncm train-bytes`: raw bytes in, a sealed byte-level run out.
///
/// Every input is a raw byte file (one token per byte, framed BOS/EOS per
/// document) unless its name ends in `.corpus.bin`, in which case it is a
/// pre-tokenized byte corpus whose ids are range-checked. The tokenizer
/// config's vocabulary must be the byte vocabulary (259) — a BPE-sized
/// config is refused by name, because then the model would not be
/// byte-level however the run is labelled.
#[derive(Args, Debug, Clone)]
pub struct TrainBytesArgs {
    /// Raw byte files to train on; repeat for several documents. A file
    /// named `*.corpus.bin` is read as pre-tokenized byte ids instead.
    #[arg(long = "corpus", required = true)]
    pub corpus: Vec<PathBuf>,
    /// Raw (or `.corpus.bin`) held-out files; repeat for several. Unset,
    /// the tokenizer holds out its corpus tail and the generator trains
    /// without a validation corpus.
    #[arg(long = "val-corpus")]
    pub val_corpus: Vec<PathBuf>,
    /// `tiny`, `paper-owt`, `nina-4k`, or a JSON file. Its `vocab` must be
    /// the byte vocabulary (259).
    #[arg(long, default_value = "tiny")]
    pub tokenizer_config: String,
    /// `tiny`, `sudoku`, `paper`, or a JSON file of generator fields.
    #[arg(long, default_value = "tiny")]
    pub generator_config: String,
    /// Finest level kind: `lexical` (codes are byte ids, exact by
    /// construction; the tokenizer codebook is pinned to one code per
    /// token id) or `vq` (the learned residual-VQ finest level).
    #[arg(long, default_value = "lexical", value_parser = ["lexical", "vq"])]
    pub byte_output: String,
    /// Optimizer steps for the multiscale tokenizer (stage 1).
    #[arg(long, default_value_t = 300)]
    pub tokenizer_steps: usize,
    /// Optimizer steps for the concept-field generator (stage 2).
    #[arg(long, default_value_t = 300)]
    pub steps: usize,
    #[arg(long, default_value_t = 16)]
    pub tokenizer_batch_size: usize,
    #[arg(long, default_value_t = 8)]
    pub batch_size: usize,
    /// Prompt prefix width in bytes; unset keeps the generator preset's.
    #[arg(long)]
    pub prompt_len: Option<usize>,
    /// Whiten each head's rotary by its metric block's Cholesky factor
    /// (see `crate::ncm::geodesic`); recorded in the generator config.
    #[arg(long)]
    pub rope_geodesic: bool,
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// After training, generate greedily from this prompt and record the
    /// sample (its level-call count and byte hashes) in the manifest.
    #[arg(long)]
    pub prompt: Option<String>,
    /// Run directory: derived corpus, tokenizer/, codec, generator/ and
    /// the final `integrity.json` all land here.
    #[arg(long)]
    pub out: PathBuf,
}

/// Flags of `ncm verify-bytes`.
#[derive(Args, Debug, Clone)]
pub struct VerifyBytesArgs {
    /// A run directory written by `ncm train-bytes`.
    #[arg(long)]
    pub dir: PathBuf,
}

/// The first 16 characters of a sha256 hex digest, on a char boundary:
/// these hashes are computed here (always 64 hex chars), but the helper
/// never panics on a shorter or non-ASCII recorded value.
fn short_hash(hash: &str) -> String {
    hash.chars().take(16).collect()
}

/// A path inside the run directory, recorded relative to it so the whole
/// directory can be moved (or copied for a tamper test) and still verify.
fn run_relative(dir: &std::path::Path, path: &std::path::Path) -> String {
    path.strip_prefix(dir).unwrap_or(path).display().to_string()
}

/// The prompt width a generator config resolves to, for the corpus-size
/// pre-check: the explicit `--prompt-len`, else the preset's (or the JSON
/// file's) `prompt_len`.
fn byte_prompt_len(args: &TrainBytesArgs) -> Result<usize> {
    if let Some(len) = args.prompt_len {
        return Ok(len);
    }
    use crate::ncm::generator::NcmGeneratorConfig;
    let model = match NcmGeneratorConfig::preset(&args.generator_config) {
        Ok(config) => config,
        Err(_) => {
            let text = std::fs::read_to_string(&args.generator_config)
                .map_err(|err| anyhow::anyhow!("read {}: {err}", args.generator_config))?;
            serde_json::from_str(&text)
                .map_err(|err| anyhow::anyhow!("parse {}: {err}", args.generator_config))?
        }
    };
    Ok(model.prompt_len)
}

/// Probe a lexical codec's exactness: a window cycling through the whole
/// byte vocabulary must come back as finest codes identical to its token
/// ids. This is the runtime form of the `lexical_finest_codes_round_trip`
/// certificate, run on the actual checkpoint about to be trained against.
fn probe_lexical_codec<B: Backend<FloatElem = f32>>(
    codec: &crate::ncm::tokenizer::NcmTokenizer<B>,
    device: &B::Device,
) -> Result<()> {
    use crate::ncm::ConceptCodec as _;
    use anyhow::Context as _;
    use burn::tensor::{Int, Tensor};
    anyhow::ensure!(
        codec.lexical_tokens() == Some(super::byte_model::byte_specials()),
        "codec lexical specials are {:?}, a byte model needs BOS/EOS/PAD 256/257/258",
        codec.lexical_tokens()
    );
    let seq_len = codec.schedule().seq_len();
    let ids: Vec<i64> = (0..seq_len)
        .map(|i| i64::try_from(i % crate::tokenizer::VOCAB_SIZE).unwrap_or(0))
        .collect();
    let window = Tensor::<B, 1, Int>::from_ints(ids.as_slice(), device).reshape([1, seq_len]);
    let codes = codec.encode(window)?;
    let finest = codes
        .codes
        .last()
        .context("lexical codec produced no finest level")?;
    let produced: Vec<i64> = finest.clone().into_data().iter::<i64>().collect();
    anyhow::ensure!(
        produced == ids,
        "lexical codec is not exact: finest codes {produced:.16?} differ from the \
         byte window {ids:.16?}.."
    );
    Ok(())
}

/// Verify a trained tokenizer checkpoint is a byte codec of the expected
/// shape. File/sidecar hashes and non-finite parameters are already
/// checked by [`load_tokenizer`]; this adds the byte-level promises.
fn verify_byte_codec<B: Backend<FloatElem = f32>>(
    codec: &crate::ncm::tokenizer::NcmTokenizer<B>,
    seq_len: usize,
    stage: &str,
) -> Result<()> {
    use crate::ncm::ConceptCodec as _;
    anyhow::ensure!(
        codec.vocab_size() == crate::tokenizer::VOCAB_SIZE,
        "{stage} codec vocabulary is {}, a byte model has {} (256 bytes + BOS/EOS/PAD)",
        codec.vocab_size(),
        crate::tokenizer::VOCAB_SIZE
    );
    anyhow::ensure!(
        codec.schedule().seq_len() == seq_len,
        "{stage} codec window is {} bytes, expected {seq_len}",
        codec.schedule().seq_len()
    );
    Ok(())
}

/// The stage-2 arguments a byte run trains with: the shared generator
/// trainer's defaults, with the derived corpus, the sealed codec, and the
/// two recorded waivers a derived corpus needs (it has byte-run hashes,
/// not an admission record; a VQ codec trained without an explicit
/// validation corpus is recorded as unqualified rather than blocking the
/// byte path — a lexical codec never needs the waiver).
fn byte_generator_args(
    args: &TrainBytesArgs,
    codec: PathBuf,
    corpus: PathBuf,
    val_corpus: Option<PathBuf>,
    out: PathBuf,
    qualified_waiver: bool,
) -> GeneratorTrainArgs {
    GeneratorTrainArgs {
        tokenizer: codec,
        corpus,
        val_corpus,
        config: args.generator_config.clone(),
        steps: args.steps,
        stop_at: None,
        batch_size: args.batch_size,
        lr: 3e-4,
        min_lr: 3e-5,
        warmup: 20,
        weight_decay: 0.01,
        grad_clip: 1.0,
        step_batches: None,
        verify_updates: None,
        update_retries: None,
        retry_backoff: None,
        max_batch_loss_increase: None,
        seed: args.seed,
        estimator: "sampled".to_string(),
        alpha: None,
        target_pad_weight: None,
        target_pad_budget: None,
        finest_loss_share: None,
        loss_chunk_rows: None,
        rollout_probability: None,
        decoded_token_weight: None,
        thinking_steps: None,
        refinement_blocks: None,
        fine_level_start: None,
        fine_level_blocks: None,
        fine_local_start: None,
        fine_local_width: None,
        fine_local_window: None,
        rope_geodesic: args.rope_geodesic,
        reuse_prompt_projections: false,
        compact_queries: false,
        adapter_rank: None,
        adapter_only: false,
        cache_feature_windows: 0,
        single_pass_probability: None,
        self_condition_step_probability: None,
        level_cost_exponent: None,
        variance_aware_levels: false,
        trim_prompt_padding: false,
        cache_attractor_norms: false,
        cache_codec_windows: 0,
        paired_batch_sampling: false,
        aligned_records: false,
        bucket_prompt_padding: false,
        prompt_len: args.prompt_len,
        aligned_windows: false,
        continuation_windows: false,
        ordered_records: None,
        deep_supervision: None,
        zero_init_block_out: false,
        attractor_scale: None,
        anchor_weight: None,
        self_prob: None,
        adaptive_confidence: None,
        adaptive_budget: 1.0,
        adaptive_cap: None,
        val_every: 0,
        val_windows: 16,
        checkpoint_every: 0,
        log_every: 10,
        out,
        resume: None,
        warm_start: None,
        relax_grad: "full".to_string(),
        exact_fraction: 0.0,
        lr_schedule: None,
        wsd_decay_start: None,
        soft_target_lambda: 0.0,
        soft_target_pstar: 0.6,
        soft_target_kind: "quantizer".to_string(),
        detect_weight: None,
        detection_eval: false,
        level_dro_eta: None,
        level_dro_smoothing: 0.1,
        level_dro_reference: None,
        jump_prob: None,
        carry_over: false,
        level_experts: 0,
        energy_rank: 0,
        grokfast_alpha: None,
        grokfast_beta: 0.98,
        muon_momentum: None,
        spectral_cap: None,
        loss_gated_beta: None,
        horizon_steps: None,
        horizon_weight: 0.0,
        report_json: None,
        profile: None,
        unadmitted_corpus: true,
        unqualified_codec: qualified_waiver,
    }
}

/// Train a byte-level NCM end to end, verifying (and hashing) at every
/// stage boundary. See [`super::byte_model`] for the stage list; the
/// manifest is written last and the whole run is re-verified from disk
/// before this returns, so a returned report means the directory on disk
/// verified at the hashes it records.
fn train_bytes_cli(
    args: TrainBytesArgs,
    device: &burn_ndarray::NdArrayDevice,
    progress: &mut dyn FnMut(&str),
) -> Result<String> {
    use anyhow::Context as _;
    let mut tokenizer_cfg = NcmTokenizerConfig::resolve(&args.tokenizer_config)?;
    anyhow::ensure!(
        tokenizer_cfg.vocab == crate::tokenizer::VOCAB_SIZE,
        "--tokenizer-config {} has vocab {}, a byte-level model needs the byte \
         vocabulary of {} (256 bytes + BOS/EOS/PAD): set \"vocab\": {} in the JSON \
         config, or use a byte preset (tiny, paper-owt, nina-4k)",
        args.tokenizer_config,
        tokenizer_cfg.vocab,
        crate::tokenizer::VOCAB_SIZE,
        crate::tokenizer::VOCAB_SIZE
    );
    // A lexical finest level has one code per token id, so its codebook
    // must have vocab-many codes (259 for bytes). The presets carry the
    // paper's 256-code VQ shape; pin it here rather than failing at the
    // lexical conversion three stages in, and say so in the report.
    if args.byte_output == "lexical" {
        anyhow::ensure!(
            tokenizer_cfg.encoder_blocks == 0,
            "--byte-output lexical needs an embedding-only codec encoder \
             (encoder_blocks = 0, the paper's shape), this config has {}",
            tokenizer_cfg.encoder_blocks
        );
        if tokenizer_cfg.codebook_size != crate::tokenizer::VOCAB_SIZE {
            progress(&format!(
                "lexical finest level: codebook_size {} -> {} (one code per byte id)",
                tokenizer_cfg.codebook_size,
                crate::tokenizer::VOCAB_SIZE
            ));
            tokenizer_cfg.codebook_size = crate::tokenizer::VOCAB_SIZE;
            tokenizer_cfg.validate()?;
        }
    }
    let seq_len = tokenizer_cfg.seq_len();
    let prompt_len = byte_prompt_len(&args)?;
    let out = args.out.clone();
    std::fs::create_dir_all(&out)
        .with_context(|| format!("create run directory {}", out.display()))?;
    let _run_lock = super::workflow::lock_run(&out)?;

    // Stage 0: sources -> derived byte corpus, hashed and re-read.
    let corpus_bin = out.join("corpus.bin");
    let record = super::byte_model::materialize_byte_corpus(&args.corpus, &corpus_bin)?;
    anyhow::ensure!(
        record.tokens >= seq_len + prompt_len,
        "byte corpus holds {} tokens; one training window needs prompt ({prompt_len} \
         bytes) + window ({seq_len} bytes) = {}: add more --corpus bytes or shrink \
         --prompt-len / the window",
        record.tokens,
        seq_len + prompt_len
    );
    progress(&format!(
        "byte corpus: {} tokens from {} source(s) -> {} (sha256 {})",
        record.tokens,
        record.sources.len(),
        corpus_bin.display(),
        &short_hash(&record.corpus_sha256)
    ));
    let (val_bin, val_record) = if args.val_corpus.is_empty() {
        (None, None)
    } else {
        let path = out.join("val-corpus.bin");
        let record = super::byte_model::materialize_byte_corpus(&args.val_corpus, &path)?;
        anyhow::ensure!(
            record.tokens >= seq_len,
            "validation byte corpus holds {} tokens, one window needs {seq_len}",
            record.tokens
        );
        progress(&format!(
            "validation byte corpus: {} tokens (sha256 {})",
            record.tokens,
            &short_hash(&record.corpus_sha256)
        ));
        (Some(path), Some(record))
    };

    // Stage 1: multiscale byte tokenizer, then verify what landed on disk.
    let mut tok_config = TokenizerTrainConfig::new(tokenizer_cfg.clone(), corpus_bin.clone());
    tok_config.steps = args.tokenizer_steps;
    tok_config.batch_size = args.tokenizer_batch_size;
    tok_config.seed = args.seed;
    tok_config.out_dir = Some(out.join("tokenizer"));
    tok_config.log_every = 10;
    tok_config.unadmitted_corpus = true;
    if let Some(path) = &val_bin {
        tok_config.val_corpora = vec![path.clone()];
    }
    let tok_report = train_tokenizer::<Autodiff<Cpu>>(&tok_config, None, device, progress)?;
    let tok_checkpoint = tok_report
        .checkpoint
        .clone()
        .context("tokenizer training produced no checkpoint (out_dir unset)")?;
    let tok_loaded = load_tokenizer::<Cpu>(&tok_checkpoint, device)?;
    verify_byte_codec(&tok_loaded, seq_len, "tokenizer")?;
    let tokenizer_sha256 = crate::checkpoint::file_sha256_hex(&tok_checkpoint)?;
    progress(&format!(
        "tokenizer verified: {} (sha256 {})",
        tok_checkpoint.display(),
        &short_hash(&tokenizer_sha256)
    ));

    // Stage 2: freeze the codec the generator will train against. Lexical
    // by default: finest codes become byte ids, probed exact before use.
    let lexical = args.byte_output == "lexical";
    let (codec_checkpoint, codec_kind) = if lexical {
        let path = lexicalize_checkpoint(
            &tok_checkpoint,
            &out.join("lexical-codec"),
            super::byte_model::byte_specials(),
            None,
            device,
        )?;
        let codec = load_tokenizer::<Cpu>(&path, device)?;
        verify_byte_codec(&codec, seq_len, "lexical")?;
        probe_lexical_codec(&codec, device)?;
        progress("lexical codec verified: finest codes are byte ids (probe exact)");
        (path, "lexical")
    } else {
        (tok_checkpoint.clone(), "vq")
    };
    let codec_sha256 = crate::checkpoint::file_sha256_hex(&codec_checkpoint)?;

    // Stage 3: concept-field generator against the frozen byte codec.
    let qualified_waiver = !lexical && val_bin.is_none();
    if qualified_waiver {
        progress(
            "note: VQ byte codec trained without an explicit --val-corpus; the \
             generator run records the unqualified-codec waiver",
        );
    }
    let gen_args = byte_generator_args(
        &args,
        codec_checkpoint.clone(),
        corpus_bin.clone(),
        val_bin.clone(),
        out.join("generator"),
        qualified_waiver,
    );
    let summary = train_generator_cli::<Cpu>(gen_args, device, progress)?;
    anyhow::ensure!(
        summary.tokenizer_sha256 == codec_sha256,
        "generator trained against codec {} but the byte codec is {codec_sha256}",
        summary.tokenizer_sha256
    );
    let gen_checkpoint = summary
        .report
        .checkpoint
        .clone()
        .context("generator training produced no checkpoint")?;
    let loaded = crate::ncm::generator::load_generator::<Cpu>(&gen_checkpoint, device)?;
    anyhow::ensure!(
        loaded.tokenizer_sha256 == codec_sha256,
        "generator checkpoint records tokenizer sha256 {}, this run's codec is \
         {codec_sha256}: refusing to seal a mismatched run",
        loaded.tokenizer_sha256
    );
    let generator_sha256 = crate::checkpoint::file_sha256_hex(&gen_checkpoint)?;
    progress(&format!(
        "generator verified: {} (sha256 {}), bound to codec {}",
        gen_checkpoint.display(),
        &short_hash(&generator_sha256),
        &short_hash(&codec_sha256)
    ));

    // Stage 4 (optional): one greedy sample, recorded by hash. Generation
    // is level-parallel: K calls, the last emitting seq_len byte ids.
    let sample = match &args.prompt {
        Some(prompt) => Some(byte_sample(
            &args,
            &codec_checkpoint,
            &gen_checkpoint,
            prompt,
            device,
        )?),
        None => None,
    };
    if let Some(record) = &sample {
        progress(&format!(
            "sample: {} byte tokens in {} level calls ({} bytes in the finest call)",
            record.output_tokens, record.level_calls, record.bytes_per_finest_call
        ));
    }

    let mut manifest = super::byte_model::ByteRunManifest {
        format: 1,
        vocab: crate::tokenizer::VOCAB_SIZE,
        seq_len,
        levels: tokenizer_cfg.schedule.lengths().to_vec(),
        codec_kind: codec_kind.to_string(),
        sources: record.sources.clone(),
        corpus_path: run_relative(&out, &corpus_bin),
        corpus_sha256: record.corpus_sha256.clone(),
        corpus_tokens: record.tokens,
        val_corpus_path: val_bin.as_ref().map(|path| run_relative(&out, path)),
        val_corpus_sha256: val_record.as_ref().map(|r| r.corpus_sha256.clone()),
        val_corpus_tokens: val_record.as_ref().map(|r| r.tokens),
        tokenizer_checkpoint: run_relative(&out, &tok_checkpoint),
        tokenizer_sha256: tokenizer_sha256.clone(),
        codec_checkpoint: run_relative(&out, &codec_checkpoint),
        codec_sha256: codec_sha256.clone(),
        generator_checkpoint: run_relative(&out, &gen_checkpoint),
        generator_sha256: generator_sha256.clone(),
        generator_tokenizer_sha256: loaded.tokenizer_sha256.clone(),
        sample,
        chain_sha256: String::new(),
    };
    manifest.seal();
    let manifest_path = out.join(super::byte_model::MANIFEST_NAME);
    crate::interop::write_atomic(&manifest_path, &serde_json::to_vec_pretty(&manifest)?)
        .with_context(|| format!("write {}", manifest_path.display()))?;
    // Final stage: re-verify the directory as written, from disk only.
    let lines = super::byte_model::verify_run_files(&out)?;
    for line in &lines {
        progress(&format!("verify: {line}"));
    }
    let mut report = format!(
        "byte-level NCM run sealed in {}\n\
         corpus {} tokens (sha256 {}), window {} bytes, levels {:?} (K = {})\n\
         tokenizer {} {}\n\
         codec {} {} ({})\n\
         generator {} {}\n\
         manifest {} (chain {})\n\
         verified from disk: {} stage checks passed\n",
        out.display(),
        record.tokens,
        &short_hash(&record.corpus_sha256),
        seq_len,
        tokenizer_cfg.schedule.lengths(),
        tokenizer_cfg.schedule.levels(),
        tok_checkpoint.display(),
        &short_hash(&tokenizer_sha256),
        codec_kind,
        codec_checkpoint.display(),
        &short_hash(&codec_sha256),
        gen_checkpoint.display(),
        &short_hash(&generator_sha256),
        manifest_path.display(),
        &short_hash(&manifest.chain_sha256),
        lines.len()
    );
    if let Some(prompt) = &args.prompt {
        report.push_str(&format!("sample prompt: {prompt:?}\n"));
    }
    Ok(report)
}

/// Generate one greedy byte sample for the manifest and check its shape:
/// every id in the byte vocabulary, one level call per concept level, and
/// `seq_len` tokens from the finest call.
fn byte_sample(
    args: &TrainBytesArgs,
    codec: &std::path::Path,
    generator: &std::path::Path,
    prompt: &str,
    device: &burn_ndarray::NdArrayDevice,
) -> Result<super::byte_model::ByteSampleRecord> {
    use anyhow::Context as _;
    let summary = generate_cli::<Cpu>(
        GenerateArgs {
            tokenizer: codec.to_path_buf(),
            generator: generator.to_path_buf(),
            prompt: Some(prompt.to_string()),
            prompt_token_ids: None,
            pack: None,
            framed: false,
            neural_only: false,
            catalog: None,
            template: None,
            variables: Vec::new(),
            token_ids_json: None,
            temperature: Some(0.0),
            prompt_stdin: false,
            json: false,
            decode_policy: None,
            top_k: 0,
            token_temperature: 0.0,
            mbr: 1,
            parallel_thinking: None,
            seed: args.seed,
            thinking_steps: None,
            show_thoughts: false,
        },
        device,
    )?;
    let bytes = crate::tokenizer::ByteTokenizer::new();
    let prompt_ids = bytes.encode(prompt);
    let generation = &summary.generation;
    let row = generation
        .tokens
        .first()
        .context("byte sample generation produced no rows")?;
    let mut output_ids: Vec<u16> = Vec::with_capacity(row.len());
    for &id in row {
        output_ids.push(
            u16::try_from(id).with_context(|| {
                format!("generated token id {id} is outside the byte vocabulary")
            })?,
        );
    }
    anyhow::ensure!(
        output_ids
            .iter()
            .all(|&id| usize::from(id) < crate::tokenizer::VOCAB_SIZE),
        "generated token id outside the byte vocabulary of {}",
        crate::tokenizer::VOCAB_SIZE
    );
    anyhow::ensure!(
        generation.nfe_per_sample == summary.levels,
        "generation took {} level calls for {} levels: a byte sample must be \
         one call per concept level, finest call emitting the whole window",
        generation.nfe_per_sample,
        summary.levels
    );
    let seq_len = NcmTokenizerConfig::resolve(&args.tokenizer_config)?.seq_len();
    anyhow::ensure!(
        output_ids.len() == seq_len,
        "generation produced {} tokens, the byte window is {seq_len}: the finest \
         level call must emit the whole window at once",
        output_ids.len()
    );
    Ok(super::byte_model::ByteSampleRecord {
        prompt_sha256: super::byte_model::token_ids_sha256(&prompt_ids),
        prompt_bytes: prompt_ids.len(),
        output_sha256: super::byte_model::token_ids_sha256(&output_ids),
        output_tokens: output_ids.len(),
        level_calls: generation.nfe_per_sample,
        bytes_per_finest_call: output_ids.len(),
    })
}

/// Verify a byte run directory: manifest chain and every file hash first
/// (backend-free), then load the codec and generator from disk and re-run
/// the byte promises — vocabulary, window, lexical probe, and the
/// generator's recorded codec hash against the codec file's actual hash.
fn verify_bytes_cli(
    dir: &std::path::Path,
    device: &burn_ndarray::NdArrayDevice,
    progress: &mut dyn FnMut(&str),
) -> Result<String> {
    let mut lines = super::byte_model::verify_run_files(dir)?;
    for line in &lines {
        progress(&format!("verify: {line}"));
    }
    use crate::ncm::ConceptCodec as _;
    let manifest = super::byte_model::load_manifest(dir)?;
    let codec_path = super::byte_model::resolve_recorded(dir, &manifest.codec_checkpoint);
    let codec = load_tokenizer::<Cpu>(&codec_path, device)?;
    verify_byte_codec(&codec, manifest.seq_len, "codec")?;
    anyhow::ensure!(
        codec.schedule().lengths() == manifest.levels.as_slice(),
        "codec levels {:?} differ from the manifest's {:?}",
        codec.schedule().lengths(),
        manifest.levels
    );
    if manifest.codec_kind == "lexical" {
        probe_lexical_codec(&codec, device)?;
        lines.push("lexical probe ok: finest codes equal the byte window, id for id".to_string());
    } else {
        anyhow::ensure!(
            manifest.codec_kind == "vq",
            "manifest codec_kind {:?} is neither lexical nor vq",
            manifest.codec_kind
        );
        lines.push("codec kind vq: no lexical probe (finest level is learned)".to_string());
    }
    let gen_path = super::byte_model::resolve_recorded(dir, &manifest.generator_checkpoint);
    let loaded = crate::ncm::generator::load_generator::<Cpu>(&gen_path, device)?;
    let codec_actual = crate::checkpoint::file_sha256_hex(&codec_path)?;
    anyhow::ensure!(
        loaded.tokenizer_sha256 == codec_actual && loaded.tokenizer_sha256 == manifest.codec_sha256,
        "generator records tokenizer sha256 {} but the codec file hashes to \
         {codec_actual} (manifest: {}): the run was tampered with or reassembled",
        loaded.tokenizer_sha256,
        manifest.codec_sha256
    );
    lines
        .push("generator binding ok: recorded codec hash equals the codec file's hash".to_string());
    Ok(format!(
        "byte run {} verified: {} checks passed\n{}\n",
        dir.display(),
        lines.len(),
        lines.join("\n")
    ))
}

// ------------------------------------------ byte geometric reasoner --

/// Flags of `ncm train-geometric-bytes`: the staged counterfactual
/// curriculum of [`super::geom_reasoner`] fed through the sealed
/// `train-bytes` pipeline unchanged (integrity manifest, lexical probe and
/// generator/codec binding included), then scored by strict flips.
#[derive(Args, Debug, Clone)]
pub struct TrainGeometricBytesArgs {
    /// Run directory: the generated corpus lands in `geom-corpus/`, the
    /// sealed byte run (corpus, tokenizer, codec, generator,
    /// `integrity.json`) in this directory itself, and the flip report in
    /// `geom-eval.json`.
    #[arg(long)]
    pub out: PathBuf,
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// Task families to generate, comma-separated.
    #[arg(
        long = "tasks",
        value_delimiter = ',',
        default_value = "C1,C2,C4,D1,D2,D3"
    )]
    pub tasks: Vec<String>,
    /// Computed tasks per family (original answers balanced Yes/No).
    #[arg(long, default_value_t = 16)]
    pub per_task: usize,
    /// Curriculum stages to emit, comma-separated: `A` (explicit trace),
    /// `B` (latent, answer only).
    #[arg(long, value_delimiter = ',', default_value = "A,B")]
    pub stages: Vec<String>,
    /// Optimizer steps for the multiscale tokenizer (stage 1).
    #[arg(long, default_value_t = 300)]
    pub tokenizer_steps: usize,
    /// Optimizer steps for the concept-field generator (stage 2).
    #[arg(long, default_value_t = 300)]
    pub steps: usize,
    #[arg(long, default_value_t = 16)]
    pub tokenizer_batch_size: usize,
    #[arg(long, default_value_t = 8)]
    pub batch_size: usize,
    /// Prompt prefix width in bytes: wide enough to carry a whole rendered
    /// question (the longest stage A evaluation prompt is truncated to its
    /// last `prompt_len` bytes by the generator, family prefix first).
    #[arg(long, default_value_t = 64)]
    pub prompt_len: usize,
    /// `tiny`, `paper-owt`, `nina-4k`, or a JSON file. Its `vocab` must be
    /// the byte vocabulary (259).
    #[arg(long, default_value = "tiny")]
    pub tokenizer_config: String,
    /// `tiny`, `sudoku`, `paper`, or a JSON file of generator fields.
    #[arg(long, default_value = "tiny")]
    pub generator_config: String,
    /// Finest level kind: `lexical` (default) or `vq`, as in `train-bytes`.
    #[arg(long, default_value = "lexical", value_parser = ["lexical", "vq"])]
    pub byte_output: String,
    /// Whiten each head's rotary by its metric block's Cholesky factor
    /// (see `crate::ncm::geodesic`); recorded in the generator config.
    #[arg(long)]
    pub rope_geodesic: bool,
    /// Run the counterfactual evaluation after training (the default).
    /// `--no-eval-pairs` turns it off.
    #[arg(long, num_args = 0..=1, default_missing_value = "true", conflicts_with = "no_eval_pairs")]
    pub eval_pairs: Option<bool>,
    /// Skip the counterfactual evaluation after training.
    #[arg(long)]
    pub no_eval_pairs: bool,
    /// Cap the pairs evaluated (evenly spaced across families/stages).
    #[arg(long)]
    pub max_eval_pairs: Option<usize>,
}

/// Flags of `ncm geometric-eval`.
#[derive(Args, Debug, Clone)]
pub struct GeometricEvalArgs {
    /// A run directory written by `ncm train-geometric-bytes` (its sealed
    /// `integrity.json` is verified before anything is generated).
    #[arg(long)]
    pub dir: PathBuf,
    /// Pairs file to evaluate; default `<dir>/geom-corpus/pairs.jsonl`.
    #[arg(long)]
    pub pairs: Option<PathBuf>,
    /// JSON report path; default `<dir>/geom-eval.json`.
    #[arg(long)]
    pub out: Option<PathBuf>,
    /// Cap the pairs evaluated (evenly spaced across families/stages).
    #[arg(long)]
    pub max_pairs: Option<usize>,
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
}

/// Generate one greedy byte row for an evaluation prompt, through the same
/// `generate_cli` path `byte_sample` uses for a manifest sample.
fn geom_generate_row(
    codec: &std::path::Path,
    generator: &std::path::Path,
    prompt: &str,
    seed: u64,
    device: &burn_ndarray::NdArrayDevice,
) -> Result<Vec<u16>> {
    use anyhow::Context as _;
    let summary = generate_cli::<Cpu>(
        GenerateArgs {
            tokenizer: codec.to_path_buf(),
            generator: generator.to_path_buf(),
            prompt: Some(prompt.to_string()),
            prompt_token_ids: None,
            pack: None,
            framed: false,
            neural_only: false,
            catalog: None,
            template: None,
            variables: Vec::new(),
            token_ids_json: None,
            temperature: Some(0.0),
            prompt_stdin: false,
            json: false,
            decode_policy: None,
            top_k: 0,
            token_temperature: 0.0,
            mbr: 1,
            parallel_thinking: None,
            seed,
            thinking_steps: None,
            show_thoughts: false,
        },
        device,
    )?;
    let row = summary.generation.tokens.first().with_context(|| {
        format!("geometric eval generation for prompt {prompt:?} produced no rows")
    })?;
    let mut ids: Vec<u16> = Vec::with_capacity(row.len());
    for &id in row {
        ids.push(u16::try_from(id).with_context(|| {
            format!("generated token id {id} for prompt {prompt:?} is outside the byte vocabulary")
        })?);
    }
    anyhow::ensure!(
        ids.iter()
            .all(|&id| usize::from(id) < crate::tokenizer::VOCAB_SIZE),
        "generated token id outside the byte vocabulary of {} for prompt {prompt:?}",
        crate::tokenizer::VOCAB_SIZE
    );
    Ok(ids)
}

/// Evenly spaced pair selection for `--max-eval-pairs`: deterministic, and
/// spanning the file (families and stages) rather than a stage-A prefix.
fn select_eval_pairs(
    pairs: &[super::geom_reasoner::PairRecord],
    max_pairs: Option<usize>,
) -> Result<Vec<super::geom_reasoner::PairRecord>> {
    let Some(max) = max_pairs else {
        return Ok(pairs.to_vec());
    };
    anyhow::ensure!(max > 0, "--max-eval-pairs must be at least 1, got {max}");
    if max >= pairs.len() {
        return Ok(pairs.to_vec());
    }
    if max == 1 {
        return pairs
            .first()
            .cloned()
            .map(|pair| vec![pair])
            .ok_or_else(|| anyhow::anyhow!("no pairs to select from"));
    }
    let last = pairs.len() - 1;
    let mut selected = Vec::with_capacity(max);
    for i in 0..max {
        let index = i * last / (max - 1);
        if let Some(pair) = pairs.get(index) {
            selected.push(pair.clone());
        }
    }
    Ok(selected)
}

/// Evaluate the pairs of a sealed geometric run: verify the manifest chain
/// first (the run this report describes must be the run that was sealed),
/// generate greedily for both members of every selected pair (identical
/// prompts are generated once), score strict flips over the token rows,
/// write the JSON report, and return the rendered metrics.
fn geometric_eval_run(
    dir: &std::path::Path,
    pairs_arg: Option<&std::path::Path>,
    max_pairs: Option<usize>,
    seed: u64,
    out_arg: Option<&std::path::Path>,
    device: &burn_ndarray::NdArrayDevice,
    progress: &mut dyn FnMut(&str),
) -> Result<String> {
    use anyhow::Context as _;
    let manifest = super::byte_model::load_manifest(dir)
        .with_context(|| format!("load geometric run manifest in {}", dir.display()))?;
    manifest.verify_chain()?;
    let codec_path = super::byte_model::resolve_recorded(dir, &manifest.codec_checkpoint);
    let generator_path = super::byte_model::resolve_recorded(dir, &manifest.generator_checkpoint);
    let pairs_path = pairs_arg.map(|path| path.to_path_buf()).unwrap_or_else(|| {
        dir.join("geom-corpus")
            .join(super::geom_reasoner::PAIRS_NAME)
    });
    anyhow::ensure!(
        pairs_path.exists(),
        "pairs file {} is missing: a geometric run keeps its counterfactual \
         pairs next to its corpus (written by train-geometric-bytes), or \
         pass --pairs",
        pairs_path.display()
    );
    let all_pairs = super::geom_reasoner::read_pairs(&pairs_path)?;
    let pairs = select_eval_pairs(&all_pairs, max_pairs)?;
    progress(&format!(
        "geometric eval: {} pair(s) of {} from {} (codec {}, generator {})",
        pairs.len(),
        all_pairs.len(),
        pairs_path.display(),
        codec_path.display(),
        generator_path.display()
    ));
    let mut cache: std::collections::BTreeMap<String, Vec<u16>> = std::collections::BTreeMap::new();
    let mut rows: Vec<(Vec<u16>, Vec<u16>)> = Vec::with_capacity(pairs.len());
    for pair in &pairs {
        let original_prompt =
            super::geom_reasoner::evaluation_prompt(&pair.original_prompt, &pair.stage)
                .with_context(|| format!("pair {} original prompt", pair.id))?;
        let perturbed_prompt =
            super::geom_reasoner::evaluation_prompt(&pair.perturbed_prompt, &pair.stage)
                .with_context(|| format!("pair {} perturbed prompt", pair.id))?;
        for prompt in [&original_prompt, &perturbed_prompt] {
            if !cache.contains_key(prompt) {
                let row = geom_generate_row(&codec_path, &generator_path, prompt, seed, device)
                    .with_context(|| format!("pair {} prompt {prompt:?}", pair.id))?;
                progress(&format!("geometric eval: generated for {prompt:?}"));
                cache.insert(prompt.clone(), row);
            }
        }
        let original_row = cache
            .get(&original_prompt)
            .cloned()
            .with_context(|| format!("pair {} generated original row missing", pair.id))?;
        let perturbed_row = cache
            .get(&perturbed_prompt)
            .cloned()
            .with_context(|| format!("pair {} generated perturbed row missing", pair.id))?;
        rows.push((original_row, perturbed_row));
    }
    let report = super::geom_reasoner::score_token_rows(&pairs, &rows)?;
    let out_path = out_arg
        .map(|path| path.to_path_buf())
        .unwrap_or_else(|| dir.join(super::geom_reasoner::EVAL_NAME));
    crate::interop::write_atomic(&out_path, &serde_json::to_vec_pretty(&report)?)
        .with_context(|| format!("write {}", out_path.display()))?;
    Ok(format!(
        "{}\neval report: {} (pairs {})\n",
        report.render(),
        out_path.display(),
        pairs_path.display()
    ))
}

fn geometric_eval_cli(
    args: GeometricEvalArgs,
    device: &burn_ndarray::NdArrayDevice,
    progress: &mut dyn FnMut(&str),
) -> Result<String> {
    geometric_eval_run(
        &args.dir,
        args.pairs.as_deref(),
        args.max_pairs,
        args.seed,
        args.out.as_deref(),
        device,
        progress,
    )
}

/// Train the byte geometric reasoner: emit the staged curriculum corpus and
/// pairs into `<out>/geom-corpus/`, run the existing sealed `train-bytes`
/// stages over exactly those files (so the integrity manifest records them
/// as sources), then evaluate strict flips and append them to the report.
fn train_geometric_bytes_cli(
    args: TrainGeometricBytesArgs,
    device: &burn_ndarray::NdArrayDevice,
    progress: &mut dyn FnMut(&str),
) -> Result<String> {
    use anyhow::Context as _;
    let mut stages = Vec::with_capacity(args.stages.len());
    for text in &args.stages {
        stages.push(
            super::geom_reasoner::CurriculumStage::parse(text)
                .with_context(|| format!("--stages entry {text:?}"))?,
        );
    }
    let curriculum =
        super::geom_reasoner::generate_curriculum(args.seed, args.per_task, &args.tasks, &stages)
            .with_context(|| {
            format!(
                "generate geometric curriculum (seed {}, {} per task, tasks {:?})",
                args.seed, args.per_task, args.tasks
            )
        })?;
    let corpus_dir = args.out.join("geom-corpus");
    let emitted = super::geom_reasoner::emit_corpus(&corpus_dir, &curriculum)?;
    progress(&format!(
        "geometric curriculum: {} documents, {} pairs (seed {}) -> {} + {}",
        emitted.documents,
        curriculum.pairs.len(),
        args.seed,
        emitted
            .corpus_files
            .iter()
            .map(|path| path.display().to_string())
            .collect::<Vec<_>>()
            .join(", "),
        emitted.pairs_path.display()
    ));
    let fetch_eval_pairs = !args.no_eval_pairs && args.eval_pairs.unwrap_or(true);
    let byte_args = TrainBytesArgs {
        corpus: emitted.corpus_files.clone(),
        val_corpus: Vec::new(),
        tokenizer_config: args.tokenizer_config.clone(),
        generator_config: args.generator_config.clone(),
        byte_output: args.byte_output.clone(),
        tokenizer_steps: args.tokenizer_steps,
        steps: args.steps,
        tokenizer_batch_size: args.tokenizer_batch_size,
        batch_size: args.batch_size,
        prompt_len: Some(args.prompt_len),
        rope_geodesic: args.rope_geodesic,
        seed: args.seed,
        prompt: None,
        out: args.out.clone(),
    };
    let mut report = train_bytes_cli(byte_args, device, progress)?;
    if fetch_eval_pairs {
        let eval_text = geometric_eval_run(
            &args.out,
            Some(&emitted.pairs_path),
            args.max_eval_pairs,
            args.seed,
            None,
            device,
            progress,
        )?;
        report.push_str(&eval_text);
    } else {
        report.push_str("geometric counterfactual eval skipped (--no-eval-pairs)\n");
    }
    Ok(report)
}

// ------------------------------------------- risk-controlled early exit --

/// Flags of `ncm calibrate-exit`.
#[derive(Args, Debug, Clone)]
pub struct CalibrateExitArgs {
    /// The frozen tokenizer the generator was trained against.
    #[arg(long)]
    pub tokenizer: PathBuf,
    /// A generator checkpoint from `ncm train`.
    #[arg(long)]
    pub generator: PathBuf,
    /// `name=path` of a held-out region corpus; repeat once per field.
    #[arg(long = "region", required = true)]
    pub regions: Vec<String>,
    /// Evenly spaced windows per region.
    #[arg(long, default_value_t = 1200)]
    pub windows_per_region: usize,
    /// Windows `i` with `i mod n = n − 1` form the temperature set.
    #[arg(long, default_value_t = 6)]
    pub temperature_every: usize,
    /// Code sampling temperature of the generated source; 0 is greedy.
    #[arg(long, default_value_t = 1.0)]
    pub code_temperature: f64,
    #[arg(long, default_value_t = 20)]
    pub splits: usize,
    /// Windows of split 0's test half re-decoded by the real decoder.
    #[arg(long, default_value_t = 100)]
    pub integrity_windows: usize,
    /// Reuse `stats-<source>.json` from `--out` instead of probing again.
    #[arg(long)]
    pub reuse_stats: bool,
    /// Output directory for the per-window stats, the reports and the
    /// integrity check (JSON).
    #[arg(long)]
    pub out: PathBuf,
}

fn write_json<T: serde::Serialize>(path: &std::path::Path, value: &T) -> Result<()> {
    use anyhow::Context as _;
    let text = serde_json::to_string(value).context("serialise")?;
    std::fs::write(path, text).with_context(|| format!("write {}", path.display()))
}

fn calibrate_exit_cli(
    args: CalibrateExitArgs,
    device: &burn_ndarray::NdArrayDevice,
    progress: &mut dyn FnMut(&str),
) -> Result<String> {
    use crate::ncm::decode::conformal::{
        evenly_spaced_windows, integrity_check, probe_window, require_integrity, run_exit_trial,
        split_indices, ExitScore, ExitTrialConfig, ExitWindow, LossSource, ProbeSetup,
        WindowExitStats,
    };
    use crate::ncm::decode::{CodeSampler, EarlyExit};
    use crate::ncm::generator::{load_generator, ConceptFieldLm};
    use crate::ncm::ConceptCodec as _;
    use anyhow::Context as _;

    #[derive(serde::Serialize, serde::Deserialize)]
    struct Stats {
        pool: Vec<WindowExitStats>,
        temperature: Vec<WindowExitStats>,
    }

    let tokenizer = load_tokenizer::<Cpu>(&args.tokenizer, device)?;
    let tokenizer_sha256 = crate::checkpoint::file_sha256_hex(&args.tokenizer)?;
    let loaded = load_generator::<Cpu>(&args.generator, device)?;
    anyhow::ensure!(
        loaded.tokenizer_sha256 == tokenizer_sha256,
        "the generator was trained against tokenizer {}, not {}",
        loaded.tokenizer_sha256,
        tokenizer_sha256
    );
    let config = &loaded.spec.config;
    let field = ConceptFieldLm::new(&loaded.model, &tokenizer, config.relax())?;
    let seq_len = tokenizer.schedule().seq_len();
    std::fs::create_dir_all(&args.out).with_context(|| format!("create {}", args.out.display()))?;

    let (mut pool, mut held) = (Vec::<ExitWindow>::new(), Vec::<ExitWindow>::new());
    for (i, spec) in args.regions.iter().enumerate() {
        let (name, path) = spec
            .split_once('=')
            .ok_or_else(|| anyhow::anyhow!("--region {spec:?} is not name=path"))?;
        let mut corpus = crate::corpus::TokenCorpus::in_memory(std::path::Path::new(path))?;
        let len = corpus.len();
        let tokens = corpus.window(0, len)?;
        let (kept, aside) = evenly_spaced_windows(
            name,
            &tokens,
            args.windows_per_region,
            config.prompt_len,
            seq_len,
            args.temperature_every,
            (i * args.windows_per_region) as u64,
        )?;
        pool.extend(kept);
        held.extend(aside);
    }
    let trial = ExitTrialConfig::preregistered(args.splits);
    let sampler = if args.code_temperature > 0.0 {
        CodeSampler::with_temperature(args.code_temperature)
    } else {
        CodeSampler::greedy()
    };
    progress(&format!(
        "calibrate-exit: {} pool + {} temperature windows, prompt {} + target {}, K = {}, code temperature {}",
        pool.len(),
        held.len(),
        config.prompt_len,
        seq_len,
        tokenizer.schedule().levels(),
        args.code_temperature
    ));
    let mut summary = String::new();
    for source in [LossSource::Generated, LossSource::Encoded] {
        let setup = ProbeSetup {
            source,
            sampler,
            use_prompt: config.prompt_len > 0,
            temperatures: trial.temperatures.clone(),
        };
        let stats_path = args.out.join(format!("stats-{}.json", source.name()));
        let started = std::time::Instant::now();
        let stats = if args.reuse_stats && stats_path.is_file() {
            let text = std::fs::read_to_string(&stats_path)
                .with_context(|| format!("read {}", stats_path.display()))?;
            serde_json::from_str::<Stats>(&text)
                .with_context(|| format!("parse {}", stats_path.display()))?
        } else {
            let mut probe = |set: &[ExitWindow], what: &str| -> Result<Vec<WindowExitStats>> {
                let mut out = Vec::with_capacity(set.len());
                for (j, window) in set.iter().enumerate() {
                    out.push(probe_window(&tokenizer, &field, window, &setup, device)?);
                    if (j + 1) % 200 == 0 {
                        progress(&format!(
                            "  {} {what}: {}/{} windows probed, {:.0}s",
                            source.name(),
                            j + 1,
                            set.len(),
                            started.elapsed().as_secs_f64()
                        ));
                    }
                }
                Ok(out)
            };
            let stats = Stats {
                temperature: probe(&held, "temperature set")?,
                pool: probe(&pool, "pool")?,
            };
            write_json(&stats_path, &stats)?;
            stats
        };
        let probe_secs = started.elapsed().as_secs_f64();
        let report = run_exit_trial(source, &stats.pool, &stats.temperature, &trial)?;
        write_json(
            &args.out.join(format!("report-{}.json", source.name())),
            &report,
        )?;
        summary.push_str(&format!(
            "{}  probing {:.0}s, analysis {:.0}s\n",
            report.render(),
            probe_secs,
            started.elapsed().as_secs_f64() - probe_secs
        ));
        if source == LossSource::Generated {
            let (_, test) = split_indices(stats.pool.len(), 0);
            let pairs = test
                .iter()
                .take(args.integrity_windows)
                .map(|&j| match (pool.get(j), stats.pool.get(j)) {
                    (Some(w), Some(s)) => Ok((w, s)),
                    _ => Err(anyhow::anyhow!("pool window {j} is missing")),
                })
                .collect::<Result<Vec<_>>>()?;
            let mut checks = Vec::new();
            for e in &report.per_epsilon {
                let split = e
                    .splits
                    .first()
                    .ok_or_else(|| anyhow::anyhow!("no split at eps {}", e.epsilon))?;
                let Some(threshold) = split.ltt.threshold.or(split.oracle_tempered.threshold)
                else {
                    continue;
                };
                let exit = EarlyExit {
                    threshold,
                    min_levels: trial.min_levels,
                    temperature: Some(report.temperature),
                };
                let check = integrity_check(
                    &tokenizer,
                    &field,
                    &pairs,
                    exit,
                    ExitScore::Tempered(report.temperature_index),
                    &setup,
                    device,
                )?;
                summary.push_str(&format!(
                    "  integrity eps {} theta {threshold:.6}: {}/{} levels, {}/{} codes, {}/{} tokens match; {} exits\n",
                    e.epsilon,
                    check.level_matches,
                    check.windows,
                    check.code_matches,
                    check.windows,
                    check.token_matches,
                    check.windows,
                    check.exits
                ));
                checks.push(check);
            }
            write_json(&args.out.join("integrity.json"), &checks)?;
            for check in &checks {
                require_integrity(check)?;
            }
        }
    }
    Ok(summary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::defaults::QualityProfile;
    use clap::Parser;

    #[derive(Parser)]
    struct Generator {
        #[command(flatten)]
        args: GeneratorTrainArgs,
    }

    #[derive(Parser)]
    struct Codec {
        #[command(flatten)]
        args: TokenizerTrainArgs,
    }

    fn generator(flags: &[&str]) -> Result<crate::ncm::generator::NcmTrainConfig> {
        let base = [
            "t",
            "--tokenizer",
            "codec.mpk",
            "--corpus",
            "train.aligned.bin",
            "--out",
            "run",
        ];
        let parsed = Generator::try_parse_from(base.iter().copied().chain(flags.iter().copied()))?;
        generator_config(&parsed.args)
    }

    fn scratch(label: &str) -> Result<std::path::PathBuf> {
        static COUNTER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "ncm-cli-{label}-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, std::sync::atomic::Ordering::SeqCst)
        ));
        std::fs::create_dir_all(&dir)?;
        Ok(dir)
    }

    #[test]
    fn continuation_windows_flag_reaches_the_generator_config() -> Result<()> {
        assert!(!generator(&[])?.continuation_windows);
        assert!(generator(&["--continuation-windows"])?.continuation_windows);
        // Aligned records hold no second window to target: refused at
        // config validation, naming the conflict.
        match generator(&[
            "--continuation-windows",
            "--aligned-records",
            "--prompt-len",
            "4",
        ]) {
            Ok(_) => anyhow::bail!("continuation windows with aligned records must be refused"),
            Err(err) => assert!(
                err.to_string().contains("continuation windows"),
                "unexpected error: {err}"
            ),
        }
        assert!(generator(&["--continuation-windows", "--aligned-windows"]).is_err());
        Ok(())
    }

    #[test]
    fn generator_defaults_follow_the_profile() -> Result<()> {
        use crate::ncm::generator::LrShape;
        let q1 = generator(&[])?;
        assert_eq!(q1.quality_profile, QualityProfile::Q1);
        assert_eq!(
            q1.lr_shape,
            LrShape::WarmupStableDecay { decay_start: 240 },
            "q1: WSD from 80% of the 300 default steps"
        );
        assert!(!q1.ordered_records, "random windows: nothing to order");
        let legacy = generator(&["--profile", "legacy"])?;
        assert_eq!(legacy.quality_profile, QualityProfile::Legacy);
        assert_eq!(legacy.lr_shape, LrShape::WarmupCosine);
        // A legacy record is a pre-profile record: no profile key, no waivers.
        let record = serde_json::to_value(&legacy)?;
        for key in [
            "quality_profile",
            "lr_shape",
            "ordered_records",
            "unadmitted_corpus",
            "unqualified_codec",
        ] {
            assert!(record.get(key).is_none(), "{key} in the legacy record");
        }
        assert_eq!(serde_json::to_value(&q1)?["quality_profile"], "q1");
        // Aligned records are ordered under q1 unless turned off.
        assert!(generator(&["--aligned-records", "--prompt-len", "4"])?.ordered_records);
        assert!(
            !generator(&[
                "--aligned-records",
                "--prompt-len",
                "4",
                "--ordered-records",
                "false"
            ])?
            .ordered_records
        );
        assert!(
            !generator(&[
                "--aligned-records",
                "--prompt-len",
                "4",
                "--profile",
                "legacy"
            ])?
            .ordered_records
        );
        // An explicit schedule wins over the profile.
        assert_eq!(
            generator(&["--lr-schedule", "cosine"])?.lr_shape,
            LrShape::WarmupCosine
        );
        // A run with no room for a decay after its 20 warmup steps keeps
        // the cosine shape under q1; asked for explicitly, WSD is refused.
        assert_eq!(
            generator(&["--steps", "10"])?.lr_shape,
            LrShape::WarmupCosine
        );
        assert!(generator(&["--steps", "10", "--lr-schedule", "wsd"]).is_err());
        Ok(())
    }

    #[test]
    fn codec_padding_comes_from_the_pack_manifest_under_q1() -> Result<()> {
        let dir = scratch("codec")?;
        let corpus = dir.join("train.codec.bin");
        std::fs::write(&corpus, [0u8; 4])?;
        std::fs::write(
            dir.join("manifest.json"),
            r#"{"special_ids":{"bos":256,"eos":257,"pad":258}}"#,
        )?;
        let corpus_arg = corpus.display().to_string();
        let config = |flags: &[&str]| -> Result<TokenizerTrainConfig> {
            let base = ["t", "--corpus", corpus_arg.as_str(), "--out", "run"];
            train_config(
                Codec::try_parse_from(base.iter().copied().chain(flags.iter().copied()))?.args,
            )
        };
        let q1 = config(&[])?;
        assert_eq!(q1.quality_profile, QualityProfile::Q1);
        assert_eq!(
            q1.padding_loss,
            Some(PaddingLoss {
                pad_id: 258,
                weight: 0.05,
                balanced: true
            })
        );
        let legacy = config(&["--profile", "legacy"])?;
        assert_eq!(legacy.padding_loss, None);
        assert!(serde_json::to_value(&legacy)?
            .get("quality_profile")
            .is_none());
        let explicit = config(&["--recon-pad-id", "2", "--recon-pad-weight", "0.5"])?;
        assert_eq!(
            explicit.padding_loss,
            Some(PaddingLoss {
                pad_id: 2,
                weight: 0.5,
                balanced: false
            })
        );
        // Ordered codec records need aligned records and a separate
        // validation corpus.
        assert!(!q1.ordered_records);
        let val = dir.join("validation.codec.bin").display().to_string();
        assert!(config(&["--aligned-records", "--val-corpus", val.as_str()])?.ordered_records);
        assert!(
            !config(&[
                "--aligned-records",
                "--val-corpus",
                val.as_str(),
                "--profile",
                "legacy"
            ])?
            .ordered_records
        );
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    fn write_state(
        model: &std::path::Path,
        config: serde_json::Value,
        extras: serde_json::Value,
    ) -> Result<()> {
        std::fs::write(model, b"weights")?;
        let state = crate::checkpoint::TrainState {
            format_version: crate::checkpoint::STATE_FORMAT_VERSION,
            kind: crate::ncm::tokenizer::train::STATE_KIND.into(),
            step: 1,
            seed: 0,
            host_rng: serde_json::Value::Null,
            config,
            build: crate::checkpoint::BuildInfo::current(),
            datasets: Vec::new(),
            model: crate::checkpoint::StateFile {
                path: model.display().to_string(),
                sha256: crate::checkpoint::file_sha256_hex(model)?,
            },
            optimizer: None,
            ema: None,
            head: None,
            head_optimizer: None,
            extras,
            saved_unix_secs: 0,
        };
        state.write(&crate::checkpoint::TrainState::dir_for(model))?;
        Ok(())
    }

    #[test]
    fn generator_training_needs_a_qualified_codec() -> Result<()> {
        let dir = scratch("qualify")?;
        let tail_only = dir.join("ncm-tokenizer-a.mpk");
        write_state(
            &tail_only,
            serde_json::json!({"tokenizer": {}, "val_corpora": []}),
            serde_json::json!({"evals": [{"step": 1}]}),
        )?;
        assert!(codec_qualification(&tail_only).is_err());
        let held_out = dir.join("ncm-tokenizer-b.mpk");
        write_state(
            &held_out,
            serde_json::json!({"tokenizer": {}, "val_corpora": ["v.bin"], "padding_loss": {"pad_id": 258, "weight": 0.05}}),
            serde_json::json!({"evals": [{"step": 1}]}),
        )?;
        assert!(codec_qualification(&held_out).is_ok());
        assert_eq!(codec_pad_id(&held_out)?, Some(258));
        let lexical = dir.join("ncm-tokenizer-c.mpk");
        write_state(
            &lexical,
            serde_json::json!({"tokenizer": {"lexical": {"bos": 256, "eos": 257, "pad": 258}}}),
            serde_json::json!({}),
        )?;
        assert!(codec_qualification(&lexical).is_ok());
        assert_eq!(codec_pad_id(&lexical)?, Some(258));
        assert_eq!(codec_pad_id(&tail_only)?, None);
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[derive(Parser)]
    struct ByteRun {
        #[command(flatten)]
        args: TrainBytesArgs,
    }

    #[test]
    fn train_bytes_parses_and_builds_a_valid_generator_config() -> Result<()> {
        let parsed = ByteRun::try_parse_from([
            "t",
            "--corpus",
            "a.txt",
            "--corpus",
            "b.corpus.bin",
            "--out",
            "run",
            "--tokenizer-steps",
            "5",
            "--steps",
            "7",
        ])?;
        let args = parsed.args;
        assert_eq!(args.corpus.len(), 2, "repeatable --corpus");
        assert_eq!(
            args.byte_output, "lexical",
            "lexical finest level by default"
        );
        assert_eq!(args.tokenizer_steps, 5);
        assert_eq!(
            byte_prompt_len(&args)?,
            32,
            "tiny generator preset prompt width"
        );
        let gen = byte_generator_args(
            &args,
            PathBuf::from("codec.mpk"),
            PathBuf::from("corpus.bin"),
            None,
            PathBuf::from("generator"),
            false,
        );
        let config = generator_config(&gen)?;
        assert_eq!(config.steps, 7);
        assert!(
            config.unadmitted_corpus,
            "the derived byte corpus carries run hashes, not an admission record"
        );
        assert!(!config.unqualified_codec, "a lexical codec needs no waiver");
        let vq = byte_generator_args(
            &args,
            PathBuf::from("codec.mpk"),
            PathBuf::from("corpus.bin"),
            None,
            PathBuf::from("generator"),
            true,
        );
        assert!(generator_config(&vq)?.unqualified_codec);
        Ok(())
    }

    #[derive(Parser)]
    struct GeomRun {
        #[command(flatten)]
        args: TrainGeometricBytesArgs,
    }

    #[derive(Parser)]
    struct GeomEvalRun {
        #[command(flatten)]
        args: GeometricEvalArgs,
    }

    #[test]
    fn train_geometric_bytes_parses_flags_and_defaults() -> Result<()> {
        let parsed = GeomRun::try_parse_from([
            "t",
            "--out",
            "geom-run",
            "--per-task",
            "2",
            "--tokenizer-steps",
            "6",
            "--steps",
            "6",
        ])?;
        let args = parsed.args;
        assert_eq!(args.tasks.len(), 6, "all six families by default");
        assert_eq!(args.stages, vec!["A".to_string(), "B".to_string()]);
        assert_eq!(args.per_task, 2);
        assert_eq!(args.tokenizer_steps, 6);
        assert_eq!(args.steps, 6);
        assert!(args.prompt_len >= 48, "prompts fit the default width");
        assert_eq!(
            args.eval_pairs, None,
            "eval defaults on at run time when the flag is absent"
        );
        assert!(!args.no_eval_pairs);

        let subset = GeomRun::try_parse_from([
            "t",
            "--out",
            "geom-run",
            "--tasks",
            "C1,D3",
            "--stages",
            "B",
            "--prompt-len",
            "40",
            "--tokenizer-config",
            "tiny",
            "--generator-config",
            "tiny",
            "--max-eval-pairs",
            "3",
        ])?;
        assert_eq!(subset.args.tasks, vec!["C1".to_string(), "D3".to_string()]);
        assert_eq!(subset.args.stages, vec!["B".to_string()]);
        assert_eq!(subset.args.prompt_len, 40);
        assert_eq!(subset.args.max_eval_pairs, Some(3));

        let eval = GeomEvalRun::try_parse_from(["t", "--dir", "geom-run"])?;
        assert_eq!(eval.args.dir, PathBuf::from("geom-run"));
        assert_eq!(eval.args.pairs, None);
        Ok(())
    }
}
