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
    /// Stage 1: the multiscale residual-VQ tokenizer (train it, evaluate it).
    Tokenizer {
        #[command(subcommand)]
        action: TokenizerAction,
    },
    /// Stage 2: train the concept-field generator against a frozen
    /// tokenizer checkpoint.
    Train(Box<GeneratorTrainArgs>),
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
    let tokenizer = NcmTokenizerConfig::resolve(&args.config)?;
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
    let policy = saved_policy.unwrap_or_default();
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
        policy.decode.speculation.is_some() == policy.draft_thinking_steps.is_some(),
        "speculation and draft_thinking_steps must be set together"
    );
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
    let mut decoder = Decoder::new(tokenizer, &target, device);
    if let Some(draft) = &draft {
        decoder = decoder.with_draft(draft);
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
                    .unwrap_or_default(),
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
}
