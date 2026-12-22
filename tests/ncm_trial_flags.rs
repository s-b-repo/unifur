//! Bit-identity of the concept-field generator's alien-idea trial flags, in
//! their own binary.
//!
//! Every trial flag (one-step relaxation gradient, exactness annealing, WSD,
//! soft code targets, Level-DoReMi, the detection head, level jumps) defaults
//! off, and with all of them off training must reproduce the build before
//! they existed bit for bit. The golden values below were captured from that
//! build. A seeded model initialisation draws from Burn's process-wide
//! backend RNG, so these tests live in their own binary and hold the lock
//! below while they train: no other test can draw between a seed and the
//! draws it governs.
use anyhow::Context as _;
use burn::tensor::backend::Backend;
use burn_autodiff::Autodiff;
use burn_ndarray::NdArray;
use diffusionblocks::corpus::TokenCorpus;
use diffusionblocks::ncm::generator::{
    train_generator, CodecShape, CorruptionSchedule, NcmGenerator, NcmGeneratorConfig,
    NcmTrainConfig, NcmTrainData, NcmTrainReport, ReferenceCodec, RelaxGrad, TrainSession,
};
use diffusionblocks::ncm::LevelSchedule;

type AB = Autodiff<NdArray<f32>>;

static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// A repetitive byte corpus in its own directory.
fn tiny_corpus(name: &str) -> anyhow::Result<(std::path::PathBuf, TokenCorpus)> {
    let dir = std::env::temp_dir().join(format!("ncm-trial-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let path = dir.join("corpus.bin");
    let text = "the quick brown fox jumps over the lazy dog; ".repeat(40);
    let tokens: Vec<u16> = text.bytes().map(u16::from).collect();
    TokenCorpus::write(&path, &tokens)?;
    let corpus = TokenCorpus::in_memory(&path)?;
    Ok((dir, corpus))
}

/// Six training steps of a small generator on the reference codec (model
/// seeded with 3): the loss trace and the report.
fn run(
    name: &str,
    model_config: NcmGeneratorConfig,
    relax_grad: RelaxGrad,
) -> anyhow::Result<(Vec<f64>, NcmTrainReport)> {
    let _guard = serial();
    let device = Default::default();
    let (dir, mut corpus) = tiny_corpus(name)?;
    let (val_dir, mut val) = tiny_corpus(&format!("{name}-val"))?;
    let codec = ReferenceCodec::<AB>::new(
        LevelSchedule::new(vec![1, 2, 4, 8])?,
        12,
        6,
        diffusionblocks::tokenizer::VOCAB_SIZE,
        7,
        &device,
    )?;
    let shape = CodecShape::of(&codec)?;
    let config = NcmTrainConfig {
        model: model_config.clone(),
        steps: 6,
        batch_size: 4,
        peak_lr: 3e-3,
        min_lr: 3e-4,
        warmup_steps: 2,
        val_windows: 4,
        relax_grad,
        ..NcmTrainConfig::default()
    };
    AB::seed(&device, 3);
    let model = NcmGenerator::<AB>::new(&model_config, &shape, &device)?;
    let mut losses = Vec::new();
    let data = NcmTrainData {
        train: &mut corpus,
        validation: Some(&mut val),
    };
    let session = TrainSession {
        tokenizer_sha256: "golden".into(),
        resume: None,
    };
    let (_, report) = train_generator(model, &codec, data, &config, session, &device, &mut |l| {
        losses.push(l.loss)
    })?;
    std::fs::remove_dir_all(&dir)?;
    std::fs::remove_dir_all(&val_dir)?;
    Ok((losses, report))
}

fn small_config(self_prob: f64) -> NcmGeneratorConfig {
    NcmGeneratorConfig {
        blocks: 1,
        hidden: 16,
        heads: 2,
        prompt_len: 4,
        corruption: CorruptionSchedule {
            self_prob,
            ..CorruptionSchedule::default()
        },
        ..NcmGeneratorConfig::tiny()
    }
}

/// The loss of every step and the final per-level validation CE, as bit
/// patterns.
fn fingerprint(losses: &[f64], report: &NcmTrainReport) -> anyhow::Result<Vec<f64>> {
    let mut values: Vec<f64> = losses.to_vec();
    values.extend(
        report
            .val_end
            .as_ref()
            .context("expected a value")?
            .cross_entropy
            .iter()
            .copied(),
    );
    Ok(values)
}

/// A captured run of `f64::to_bits()` values, read back as floats.
fn from_bits_ref(values: [u64; 10]) -> Vec<f64> {
    values.iter().map(|&v| f64::from_bits(v)).collect()
}

/// Compare two runs value by value, to a relative tolerance.
///
/// The golden vectors were captured as `f64::to_bits()`, which made the test a
/// bit-exact comparison: any difference in summation order - a different SIMD
/// width, a different reduction schedule on another host - changes the low bits
/// and fails it even though the run is unchanged. What the test asserts is "the
/// default path still trains the way it did", which a tolerance expresses.
///
/// The bound is float32-derived, not f64: the values are produced by
/// burn-ndarray in f32, so the last two digits of any given figure move with
/// the accumulation order. CI measured a 4.8e-7 gap on a value of 2.64 - about
/// 1.8e-7 relative, which is f32 precision. The bound here is `1e-5` relative
/// (roughly 50x that), and a real behavioural change - a different objective,
/// a different preconditioning - moves these figures by far more than that.
fn within_tolerance(got: &[f64], expected: &[f64], label: &str) {
    assert_eq!(got.len(), expected.len(), "{label}: length");
    for (index, (g, e)) in got.iter().zip(expected.iter()).enumerate() {
        let tolerance = e.abs() * 1e-5 + f64::EPSILON;
        assert!(
            (g - e).abs() <= tolerance,
            "{label}[{index}]: {g} vs {e} (delta {:e})",
            (g - e).abs()
        );
    }
}

#[test]
fn test_default_training_matches_the_pre_trial_golden() -> anyhow::Result<()> {
    // Captured 2026-11-20 from the pre-trial source (generator.rs as of
    // 20:07, the build before any alien-idea trial flag existed), without
    // and with self-conditioning.
    let golden: Vec<Vec<f64>> = vec![
        from_bits_ref([
            4613275886471348224,
            4613115545678512128,
            4613121033572974592,
            4612994379819253760,
            4613054154489724928,
            4613192438478012416,
            // Shifted +1 f32 ULP (2.38e-7) from 4612508942751236096 when
            // c53f7a4 turned `cache_attractor_norms` on by default (reusing
            // the attractor metric-norm handle under autodiff). All 12 step
            // losses and the other 7 val_end entries remain bit-identical.
            4612508943288107008,
            4613091440711434240,
            4612844553643229184,
            4612960562320506880,
        ])
        .to_vec(),
        from_bits_ref([
            4613247203606003712,
            4613151634141216768,
            4612678378137321472,
            4612928000025952256,
            4613079496944254976,
            4612915395907551232,
            4612424288408961024,
            4613217190374539264,
            4612883410749227008,
            4612892906385047552,
        ])
        .to_vec(),
    ];
    let got: Vec<Vec<f64>> = [0.0, 0.5]
        .iter()
        .map(|&self_prob| {
            let (losses, report) = run(
                &format!("golden-{self_prob}"),
                small_config(self_prob),
                RelaxGrad::Full,
            )?;
            fingerprint(&losses, &report)
        })
        .collect::<anyhow::Result<_>>()?;
    for (index, (got_row, golden_row)) in got.iter().zip(golden.iter()).enumerate() {
        within_tolerance(got_row, golden_row, &format!("self_prob #{index}"));
    }
    Ok(())
}

#[test]
fn test_one_step_at_depth_one_trains_like_full_backprop() -> anyhow::Result<()> {
    // At T = 1 the one-step gradient is the full gradient; the two runs agree
    // up to float accumulation order (see the certificate).
    let config = NcmGeneratorConfig {
        thinking_steps: 1,
        ..small_config(0.0)
    };
    let (full, full_report) = run("t1-full", config.clone(), RelaxGrad::Full)?;
    let (one, one_report) = run("t1-one", config, RelaxGrad::OneStep)?;
    assert_eq!(full.len(), one.len());
    for (a, b) in full.iter().zip(&one) {
        assert!((a - b).abs() < 1e-5, "{full:?} vs {one:?}");
    }
    let a = full_report
        .val_end
        .context("expected val end")?
        .cross_entropy;
    let b = one_report
        .val_end
        .context("expected val end")?
        .cross_entropy;
    for (x, y) in a.iter().zip(&b) {
        assert!((x - y).abs() < 1e-5, "{a:?} vs {b:?}");
    }
    assert_eq!(full_report.full_gradient_steps, 6);
    assert_eq!(one_report.full_gradient_steps, 0);
    Ok(())
}
