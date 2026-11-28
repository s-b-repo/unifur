//! A training-free surrogate for choosing an NCM level schedule: how much
//! of a reader's relational structure survives NCM's own pooling at each
//! level length.
//!
//! For reference states `H` `[n, L, d]` from a frozen reader and a level
//! length `ℓ`, `H_ℓ = Up_ℓ(Pool_ℓ(H))` is the best a level of length `ℓ`
//! can represent with NCM's window means ([`pool_windows`],
//! [`upsample_windows`]), and `κ(ℓ) = CKA_lin(H, H_ℓ)` over the `n·L` rows.
//! A schedule `ℓ_1 < … < ℓ_K` is scored by
//!
//! - `Score = Σ_k W_k κ(ℓ_k)` with per-level weights `W_k = ℓ_k·w_k(α)`
//!   from [`LevelSchedule::loss_weights`] (at `α = 1`, `W_k = 1/K`: the mean
//!   of κ over the cutoffs), and
//! - `Gain = Σ_k [κ(ℓ_k) − κ(ℓ_{k−1})] / ℓ_k` with `κ(ℓ_0) = 0`.
//!
//! **Why κ is monotone on nested windows.** Window averaging is an orthogonal
//! projection `P` along the sequence axis, and constants lie in its range,
//! so it commutes with centring: the centred `H_ℓ` is `P·H_c`. Then
//! `H_ℓᵀH = H_ℓᵀH_ℓ = H_cᵀPH_c` and `κ = ‖H_cᵀPH_c‖_F / ‖H_cᵀH_c‖_F`. For
//! nested windows `P ⪯ P'` in the Loewner order, so `H_cᵀPH_c ⪯ H_cᵀP'H_c`,
//! and the Frobenius norm of a PSD matrix is monotone in that order. At
//! `ℓ = L`, `P = I` and `κ = 1`. Certificates (group `ncm`) check these and
//! the invariances of linear CKA.
//!
//! Whether the surrogate ranks schedules the way trained tokenizers do is a
//! measurement, recorded in `alien-ideas/as-06-cka-level-schedule-surrogate.md`;
//! nothing here claims that it does.

use anyhow::{anyhow, ensure, Context, Result};
use burn::tensor::{backend::Backend, Int, Tensor};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

use super::tokenizer::{
    pool_windows, upsample_windows, LevelGeometry, NcmTokenizer, NcmTokenizerConfig,
};
use super::LevelSchedule;
use crate::verify::Certificate;

/// Linear CKA between `x` `[rows, dim_x]` and `y` `[rows, dim_y]` (row-major),
/// with column centring: `‖YᵀX‖²_F / (‖XᵀX‖_F · ‖YᵀY‖_F)`, in `f64`.
pub fn linear_cka(x: &[f32], y: &[f32], rows: usize, dim_x: usize, dim_y: usize) -> Result<f64> {
    ensure!(rows >= 2, "CKA needs at least two rows, got {rows}");
    ensure!(
        x.len() == rows * dim_x && y.len() == rows * dim_y,
        "CKA inputs of {} and {} values do not hold {rows} rows of {dim_x} and {dim_y}",
        x.len(),
        y.len()
    );
    let centred = |m: &[f32], dim: usize| -> Vec<f64> {
        let mut mean = vec![0.0f64; dim];
        for row in m.chunks_exact(dim) {
            for (acc, &v) in mean.iter_mut().zip(row) {
                *acc += f64::from(v);
            }
        }
        for acc in &mut mean {
            *acc /= rows as f64;
        }
        m.chunks_exact(dim)
            .flat_map(|row| row.iter().zip(&mean).map(|(&v, &mu)| f64::from(v) - mu))
            .collect()
    };
    let (xc, yc) = (centred(x, dim_x), centred(y, dim_y));
    let cross = |a: &[f64], da: usize, b: &[f64], db: usize| -> f64 {
        // ‖AᵀB‖²_F accumulated as a da × db Gram matrix.
        let mut gram = vec![0.0f64; da * db];
        for (ra, rb) in a.chunks_exact(da).zip(b.chunks_exact(db)) {
            for (i, &va) in ra.iter().enumerate() {
                if let Some(slot) = gram.get_mut(i * db..(i + 1) * db) {
                    for (g, &vb) in slot.iter_mut().zip(rb) {
                        *g += va * vb;
                    }
                }
            }
        }
        gram.iter().map(|g| g * g).sum()
    };
    let xy = cross(&yc, dim_y, &xc, dim_x);
    let xx = cross(&xc, dim_x, &xc, dim_x).sqrt();
    let yy = cross(&yc, dim_y, &yc, dim_y).sqrt();
    ensure!(
        xx > 0.0 && yy > 0.0,
        "CKA is undefined for a constant input (‖XᵀX‖ = {xx}, ‖YᵀY‖ = {yy})"
    );
    Ok(xy / (xx * yy))
}

/// `κ(ℓ) = CKA_lin(H, Up_ℓ(Pool_ℓ(H)))` over every row of `states` `[n, L, d]`.
pub fn level_kappa<B: Backend>(states: Tensor<B, 3>, len: usize) -> Result<f64> {
    let [n, l, d] = states.dims();
    let geometry = LevelGeometry::new(l, len)?;
    let pooled = upsample_windows(pool_windows(states.clone(), &geometry), &geometry);
    let host =
        |t: Tensor<B, 3>| -> Vec<f32> { t.into_data().convert::<f32>().iter::<f32>().collect() };
    linear_cka(&host(states), &host(pooled), n * l, d, d)
}

/// One candidate's surrogate scores.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScheduleScore {
    pub name: String,
    pub lengths: Vec<usize>,
    /// `κ(ℓ_k)` per level.
    pub kappa: Vec<f64>,
    /// `Σ_k ℓ_k·w_k(α)·κ(ℓ_k)`.
    pub score: f64,
    /// `Σ_k [κ(ℓ_k) − κ(ℓ_{k−1})] / ℓ_k`.
    pub gain: f64,
    /// The per-code reading `Σ_k w_k(α)·κ(ℓ_k)` at `α = 0`.
    pub per_code_alpha0: f64,
    /// The per-code reading at `α = 1`.
    pub per_code_alpha1: f64,
    /// The trivial baseline `mean_k ℓ_k / L`.
    pub mean_length_fraction: f64,
}

/// Score every candidate on `states` `[n, L, d]`; `alpha` sets the per-level
/// weights of `Score`. κ is computed once per distinct length.
pub fn score_schedules<B: Backend>(
    states: Tensor<B, 3>,
    candidates: &[(String, LevelSchedule)],
    alpha: f64,
) -> Result<Vec<ScheduleScore>> {
    let [_, l, _] = states.dims();
    let mut cache: Vec<(usize, f64)> = Vec::new();
    let mut out = Vec::with_capacity(candidates.len());
    for (name, schedule) in candidates {
        schedule.validate()?;
        ensure!(
            schedule.seq_len() == l,
            "candidate {name} ends at {}, the states have length {l}",
            schedule.seq_len()
        );
        let mut kappa = Vec::with_capacity(schedule.levels());
        for &len in schedule.lengths() {
            let value = match cache.iter().find(|(cached, _)| *cached == len) {
                Some(&(_, v)) => v,
                None => {
                    let v = level_kappa(states.clone(), len)?;
                    cache.push((len, v));
                    v
                }
            };
            kappa.push(value);
        }
        let lengths = schedule.lengths().to_vec();
        let weights = schedule.loss_weights(alpha)?;
        let score = weights
            .iter()
            .zip(&lengths)
            .zip(&kappa)
            .map(|((w, &len), k)| w * len as f64 * k)
            .sum();
        let mut gain = 0.0;
        let mut previous = 0.0;
        for (&len, &k) in lengths.iter().zip(&kappa) {
            gain += (k - previous) / len as f64;
            previous = k;
        }
        let per_code = |a: f64| -> Result<f64> {
            Ok(schedule
                .loss_weights(a)?
                .iter()
                .zip(&kappa)
                .map(|(w, k)| w * k)
                .sum())
        };
        out.push(ScheduleScore {
            name: name.clone(),
            mean_length_fraction: lengths.iter().map(|&x| x as f64).sum::<f64>()
                / (lengths.len() as f64 * l as f64),
            lengths,
            per_code_alpha0: per_code(0.0)?,
            per_code_alpha1: per_code(1.0)?,
            kappa,
            score,
            gain,
        });
    }
    Ok(out)
}

/// Average ranks (1 = smallest), ties sharing the mean of their ranks.
fn ranks(values: &[f64]) -> Vec<f64> {
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|&a, &b| {
        values
            .get(a)
            .copied()
            .unwrap_or(f64::NAN)
            .total_cmp(&values.get(b).copied().unwrap_or(f64::NAN))
    });
    let mut out = vec![0.0; values.len()];
    let mut i = 0;
    while i < order.len() {
        let value = order.get(i).and_then(|&o| values.get(o)).copied();
        let mut j = i;
        while j + 1 < order.len() && order.get(j + 1).and_then(|&o| values.get(o)).copied() == value
        {
            j += 1;
        }
        let rank = (i + j) as f64 / 2.0 + 1.0;
        for &o in order.get(i..=j).unwrap_or(&[]) {
            if let Some(slot) = out.get_mut(o) {
                *slot = rank;
            }
        }
        i = j + 1;
    }
    out
}

/// Spearman's ρ: the Pearson correlation of the average ranks.
pub fn spearman(a: &[f64], b: &[f64]) -> Result<f64> {
    ensure!(
        a.len() == b.len() && a.len() >= 2,
        "Spearman needs two equal series of at least 2, got {} and {}",
        a.len(),
        b.len()
    );
    ensure!(
        a.iter().chain(b).all(|v| v.is_finite()),
        "Spearman inputs must be finite"
    );
    let (ra, rb) = (ranks(a), ranks(b));
    let n = ra.len() as f64;
    let (ma, mb) = (ra.iter().sum::<f64>() / n, rb.iter().sum::<f64>() / n);
    let cov: f64 = ra.iter().zip(&rb).map(|(x, y)| (x - ma) * (y - mb)).sum();
    let va: f64 = ra.iter().map(|x| (x - ma).powi(2)).sum();
    let vb: f64 = rb.iter().map(|y| (y - mb).powi(2)).sum();
    ensure!(
        va > 0.0 && vb > 0.0,
        "Spearman is undefined when a series is constant"
    );
    Ok(cov / (va * vb).sqrt())
}

/// Parse a candidate: `name=l1/l2/…/lK`, `geometric:K` or `linear:K` (at
/// sequence length `seq_len`).
pub fn parse_candidate(spec: &str, seq_len: usize) -> Result<(String, LevelSchedule)> {
    if let Some((name, lengths)) = spec.split_once('=') {
        let lengths = lengths
            .split('/')
            .map(|v| {
                v.trim()
                    .parse::<usize>()
                    .with_context(|| format!("candidate {name}: '{v}' is not a length"))
            })
            .collect::<Result<Vec<_>>>()?;
        return Ok((name.to_string(), LevelSchedule::new(lengths)?));
    }
    let (kind, k) = spec.split_once(':').ok_or_else(|| {
        anyhow!("candidate '{spec}' is not name=l1/l2/…, geometric:K or linear:K")
    })?;
    let k: usize = k
        .parse()
        .with_context(|| format!("candidate '{spec}': '{k}' is not a level count"))?;
    let schedule = match kind {
        "geometric" => LevelSchedule::geometric(seq_len, k)?,
        "linear" => {
            ensure!(
                k >= 1 && k <= seq_len,
                "linear:{k} cannot fit length {seq_len}"
            );
            LevelSchedule::new(
                (1..=k)
                    .map(|i| ((i * seq_len) as f64 / k as f64).round() as usize) // audit-allow: a rounded length in 1..=seq_len
                    .collect(),
            )?
        }
        other => anyhow::bail!("unknown schedule family '{other}' (geometric, linear)"),
    };
    Ok((format!("{kind}{k}"), schedule))
}

/// Flags of `ncm tokenizer schedules`.
#[derive(clap::Args, Debug, Clone)]
pub struct SchedulesArgs {
    /// Held-out corpus; repeat once per set. The first `--windows-per-set`
    /// non-overlapping `L`-token tiles of each are the reference windows.
    #[arg(long = "heldout", required = true)]
    pub heldout: Vec<PathBuf>,
    #[arg(long, default_value_t = 256)]
    pub windows_per_set: usize,
    /// The tokenizer architecture whose encoder input at initialisation is
    /// the reader (`tiny`, a preset, or JSON).
    #[arg(long, default_value = "tiny")]
    pub reader_config: String,
    /// Backend seed of the reader's initialisation.
    #[arg(long, default_value_t = 0)]
    pub seed: u64,
    /// `name=l1/l2/…/lK`, `geometric:K` or `linear:K`; repeat.
    #[arg(long = "candidate", required = true)]
    pub candidates: Vec<String>,
    /// Per-level weights of Score are `ℓ_k·w_k(alpha)`.
    #[arg(long, default_value_t = 1.0)]
    pub alpha: f64,
    /// JSON object `{candidate: held-out CE}`: report Spearman ρ against it.
    #[arg(long)]
    pub truth: Option<PathBuf>,
    /// Write the full report here as JSON.
    #[arg(long)]
    pub out: Option<PathBuf>,
}

/// Rank correlations of each surrogate with `−CE`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SurrogateAgreement {
    pub truth: Vec<(String, f64)>,
    pub rho_score: f64,
    pub rho_gain: f64,
    pub rho_per_code_alpha0: f64,
    pub rho_per_code_alpha1: f64,
    pub rho_mean_length: f64,
    /// The candidate with the lowest CE.
    pub best: String,
    /// The two candidates with the highest Score.
    pub score_top2: Vec<String>,
    pub top2_contains_best: bool,
}

/// What `ncm tokenizer schedules` measured.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SchedulesReport {
    pub windows: usize,
    pub seq_len: usize,
    pub latent_dim: usize,
    pub seed: u64,
    pub alpha: f64,
    pub scores: Vec<ScheduleScore>,
    pub agreement: Option<SurrogateAgreement>,
}

impl SchedulesReport {
    pub fn render(&self) -> String {
        let mut out = format!(
            "schedule surrogate: {} windows of L = {}, reader d = {} (seed {}), Score weights l_k*w_k(alpha={})\n\
             {:<12} {:>8} {:>8} {:>8} {:>8} {:>8}  kappa per level\n",
            self.windows,
            self.seq_len,
            self.latent_dim,
            self.seed,
            self.alpha,
            "candidate",
            "Score",
            "Gain",
            "pc(a=0)",
            "pc(a=1)",
            "mean l/L"
        );
        for s in &self.scores {
            out.push_str(&format!(
                "{:<12} {:>8.5} {:>8.5} {:>8.5} {:>8.5} {:>8.4}  {:.5?}\n",
                s.name,
                s.score,
                s.gain,
                s.per_code_alpha0,
                s.per_code_alpha1,
                s.mean_length_fraction,
                s.kappa
            ));
        }
        if let Some(a) = &self.agreement {
            out.push_str(&format!(
                "Spearman rho with -CE: Score {:.4}, Gain {:.4}, per-code a=0 {:.4}, per-code a=1 {:.4}, mean l/L {:.4}\n\
                 best by CE: {}; Score top-2: {:?}; contains best: {}\n",
                a.rho_score,
                a.rho_gain,
                a.rho_per_code_alpha0,
                a.rho_per_code_alpha1,
                a.rho_mean_length,
                a.best,
                a.score_top2,
                a.top2_contains_best
            ));
        }
        out
    }
}

fn agreement(scores: &[ScheduleScore], truth: &serde_json::Value) -> Result<SurrogateAgreement> {
    let ce = scores
        .iter()
        .map(|s| {
            truth
                .get(&s.name)
                .and_then(serde_json::Value::as_f64)
                .map(|v| (s.name.clone(), v))
                .ok_or_else(|| anyhow!("the truth file has no number for candidate {}", s.name))
        })
        .collect::<Result<Vec<_>>>()?;
    let neg_ce: Vec<f64> = ce.iter().map(|(_, v)| -v).collect();
    let column = |f: &dyn Fn(&ScheduleScore) -> f64| -> Vec<f64> { scores.iter().map(f).collect() };
    let best = ce
        .iter()
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(n, _)| n.clone())
        .ok_or_else(|| anyhow!("no candidates"))?;
    let mut by_score: Vec<&ScheduleScore> = scores.iter().collect();
    by_score.sort_by(|a, b| b.score.total_cmp(&a.score));
    let score_top2: Vec<String> = by_score.iter().take(2).map(|s| s.name.clone()).collect();
    Ok(SurrogateAgreement {
        rho_score: spearman(&column(&|s| s.score), &neg_ce)?,
        rho_gain: spearman(&column(&|s| s.gain), &neg_ce)?,
        rho_per_code_alpha0: spearman(&column(&|s| s.per_code_alpha0), &neg_ce)?,
        rho_per_code_alpha1: spearman(&column(&|s| s.per_code_alpha1), &neg_ce)?,
        rho_mean_length: spearman(&column(&|s| s.mean_length_fraction), &neg_ce)?,
        top2_contains_best: score_top2.contains(&best),
        best,
        score_top2,
        truth: ce,
    })
}

fn read_tokens(path: &std::path::Path) -> Result<Vec<u16>> {
    let mut corpus = crate::corpus::TokenCorpus::in_memory(path)?;
    let len = corpus.len();
    corpus.window(0, len)
}

/// Run `ncm tokenizer schedules` on the CPU backend.
pub fn run_schedules(args: &SchedulesArgs) -> Result<SchedulesReport> {
    type Cpu = burn::backend::NdArray<f32>;
    let device = burn::backend::ndarray::NdArrayDevice::Cpu;
    let config = NcmTokenizerConfig::resolve(&args.reader_config)?;
    let l = config.seq_len();
    let mut tiles: Vec<i64> = Vec::new();
    let mut windows = 0usize;
    for path in &args.heldout {
        let tokens = read_tokens(path)?;
        let take = tokens.chunks_exact(l).take(args.windows_per_set);
        let before = windows;
        for tile in take {
            tiles.extend(tile.iter().map(|&t| i64::from(t)));
            windows += 1;
        }
        ensure!(
            windows - before == args.windows_per_set,
            "{} holds {} tiles of {l}, fewer than --windows-per-set {}",
            path.display(),
            windows - before,
            args.windows_per_set
        );
    }
    <Cpu as Backend>::seed(&device, args.seed);
    let reader = NcmTokenizer::<Cpu>::new(&config, &device)?;
    crate::tensor_ext::force_initialization(&reader);
    let tokens = Tensor::<Cpu, 1, Int>::from_ints(tiles.as_slice(), &device).reshape([windows, l]);
    let states = reader.latents(tokens)?;
    let candidates = args
        .candidates
        .iter()
        .map(|c| parse_candidate(c, l))
        .collect::<Result<Vec<_>>>()?;
    let scores = score_schedules(states, &candidates, args.alpha)?;
    let agreement = match &args.truth {
        Some(path) => {
            let text = std::fs::read_to_string(path)
                .with_context(|| format!("read {}", path.display()))?;
            let value: serde_json::Value =
                serde_json::from_str(&text).with_context(|| format!("parse {}", path.display()))?;
            Some(agreement(&scores, &value)?)
        }
        None => None,
    };
    let report = SchedulesReport {
        windows,
        seq_len: l,
        latent_dim: config.latent_dim,
        seed: args.seed,
        alpha: args.alpha,
        scores,
        agreement,
    };
    if let Some(path) = &args.out {
        let text = serde_json::to_string_pretty(&report).context("serialise the report")?;
        std::fs::write(path, text).with_context(|| format!("write {}", path.display()))?;
    }
    Ok(report)
}

// ----------------------------------------------------------- certificates --

fn random_matrix(rng: &mut ChaCha8Rng, rows: usize, cols: usize) -> Vec<f32> {
    (0..rows * cols)
        .map(|_| rng.random_range(-1.0f32..1.0))
        .collect()
}

/// A random orthogonal `d × d` matrix (row-major), by Gram–Schmidt in `f64`.
fn random_orthogonal(rng: &mut ChaCha8Rng, d: usize) -> Vec<f64> {
    let mut q: Vec<Vec<f64>> = Vec::with_capacity(d);
    while q.len() < d {
        let mut v: Vec<f64> = (0..d).map(|_| rng.random_range(-1.0f64..1.0)).collect();
        for u in &q {
            let dot: f64 = v.iter().zip(u).map(|(a, b)| a * b).sum();
            for (a, b) in v.iter_mut().zip(u) {
                *a -= dot * b;
            }
        }
        let norm = v.iter().map(|a| a * a).sum::<f64>().sqrt();
        if norm > 1e-6 {
            q.push(v.iter().map(|a| a / norm).collect());
        }
    }
    q.into_iter().flatten().collect()
}

/// `m` `[rows, d]` times `q` `[d, d]`, scaled by `scale[j]` per output column.
fn transform(m: &[f32], q: &[f64], d: usize, scale: &[f64]) -> Vec<f32> {
    m.chunks_exact(d)
        .flat_map(|row| {
            (0..d).map(move |j| {
                let v: f64 = row
                    .iter()
                    .enumerate()
                    .map(|(i, &x)| f64::from(x) * q.get(i * d + j).copied().unwrap_or(0.0))
                    .sum();
                (v * scale.get(j).copied().unwrap_or(1.0)) as f32 // audit-allow: a test matrix value, well inside f32 range
            })
        })
        .collect()
}

fn cert(name: &'static str, theorem: &'static str, residual: f64, tolerance: f64) -> Certificate {
    Certificate {
        group: "ncm",
        name,
        theorem,
        residual,
        tolerance,
    }
}

/// The schedule surrogate's certificates (group `ncm`).
pub(crate) fn certificates() -> Result<Vec<Certificate>> {
    type Cpu = burn::backend::NdArray<f32>;
    let device = burn::backend::ndarray::NdArrayDevice::Cpu;
    let mut rng = ChaCha8Rng::seed_from_u64(116);
    let (rows, d) = (96usize, 6usize);
    let x = random_matrix(&mut rng, rows, d);
    let y = random_matrix(&mut rng, rows, d);
    let self_residual = (linear_cka(&x, &x, rows, d, d)? - 1.0).abs();

    let base = linear_cka(&x, &y, rows, d, d)?;
    let q = random_orthogonal(&mut rng, d);
    let rotated = transform(&y, &q, d, &vec![3.7; d]);
    let invariance = (linear_cka(&x, &rotated, rows, d, d)? - base).abs();
    let identity: Vec<f64> = (0..d * d)
        .map(|i| f64::from(u8::from(i % (d + 1) == 0)))
        .collect();
    let stretch: Vec<f64> = (0..d).map(|j| 1.0 + 4.0 * j as f64).collect();
    let anisotropic =
        (linear_cka(&x, &transform(&y, &identity, d, &stretch), rows, d, d)? - base).abs();

    // κ on random states `[n, L, d]`: 1 at ℓ = L, monotone along nested
    // chains, and strictly below 1 when pooling discards anything.
    let (n, l) = (8usize, 32usize);
    let states =
        Tensor::<Cpu, 1>::from_floats(random_matrix(&mut rng, n * l, d).as_slice(), &device)
            .reshape([n, l, d]);
    let full = (level_kappa(states.clone(), l)? - 1.0).abs();
    let mut worst_drop = 0.0f64;
    let mut coarsest = 1.0f64;
    for chain in [
        [1usize, 2, 4, 8, 16, 32],
        [1, 4, 8, 16, 32, 32],
        [1, 2, 8, 16, 32, 32],
    ] {
        let mut previous = f64::NEG_INFINITY;
        for &len in &chain {
            let k = level_kappa(states.clone(), len)?;
            worst_drop = worst_drop.max(previous - k);
            previous = k;
            coarsest = coarsest.min(k);
        }
    }
    Ok(vec![
        cert(
            "linear_cka_of_a_matrix_with_itself_is_one",
            "Linear CKA of a random 96 x 6 matrix with itself is 1.",
            self_residual,
            1e-12,
        ),
        cert(
            "linear_cka_is_invariant_to_rotation_and_isotropic_scaling",
            "Linear CKA(X, cYQ) = CKA(X, Y) for a random orthogonal Q and c = 3.7, to 1e-9; an anisotropic \
             column scaling (control) changes it by more than 1e-6.",
            if anisotropic > 1e-6 {
                invariance
            } else {
                f64::INFINITY
            },
            1e-9,
        ),
        cert(
            "schedule_kappa_is_one_at_full_length",
            "kappa(L) = CKA(H, Up_L(Pool_L(H))) = 1 on random states [8, 32, 6]: pooling at full length is the identity.",
            full,
            1e-12,
        ),
        cert(
            "schedule_kappa_is_monotone_on_nested_windows",
            "kappa never decreases along nested window chains (1|2|4|8|16|32, 1|4|8|16|32, 1|2|8|16|32) on random \
             states, because nested window means are nested orthogonal projections that commute with centring; the \
             coarsest level is strictly below 1 (control: pooling discards something).",
            if coarsest < 1.0 - 1e-3 {
                worst_drop.max(0.0)
            } else {
                f64::INFINITY
            },
            1e-12,
        ),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_certificates_hold() -> anyhow::Result<()> {
        for c in certificates()? {
            assert!(
                c.passed(),
                "{}: residual {} > {}",
                c.name,
                c.residual,
                c.tolerance
            );
        }
        Ok(())
    }

    #[test]
    fn test_spearman_matches_known_values() -> anyhow::Result<()> {
        assert!((spearman(&[1.0, 2.0, 3.0], &[10.0, 20.0, 30.0])? - 1.0).abs() < 1e-15);
        assert!((spearman(&[1.0, 2.0, 3.0], &[3.0, 2.0, 1.0])? + 1.0).abs() < 1e-15);
        // ranks (1, 2, 3, 4) vs (2, 1, 4, 3): 1 − 6·4/(4·15) = 0.6
        assert!((spearman(&[1.0, 2.0, 3.0, 4.0], &[2.0, 1.0, 4.0, 3.0])? - 0.6).abs() < 1e-12);
        // ties share the mean rank
        assert_eq!(ranks(&[5.0, 1.0, 5.0]), vec![2.5, 1.0, 2.5]);
        assert!(spearman(&[1.0, 1.0], &[1.0, 2.0]).is_err());
        Ok(())
    }

    #[test]
    fn test_candidates_parse_to_the_preregistered_lengths() -> anyhow::Result<()> {
        let lengths =
            |s: &str| Ok::<_, anyhow::Error>(parse_candidate(s, 64)?.1.lengths().to_vec());
        assert_eq!(lengths("geometric:4")?, vec![3, 8, 23, 64]);
        assert_eq!(lengths("geometric:5")?, vec![2, 5, 12, 28, 64]);
        assert_eq!(lengths("geometric:6")?, vec![2, 4, 8, 16, 32, 64]);
        assert_eq!(lengths("linear:6")?, vec![11, 21, 32, 43, 53, 64]);
        assert_eq!(lengths("back6=2/3/5/9/24/64")?, vec![2, 3, 5, 9, 24, 64]);
        assert!(parse_candidate("bad=4/2/64", 64).is_err());
        assert!(parse_candidate("cubic:3", 64).is_err());
        Ok(())
    }

    #[test]
    fn test_score_is_the_mean_kappa_at_alpha_one() -> anyhow::Result<()> {
        type Cpu = burn::backend::NdArray<f32>;
        let device = Default::default();
        let mut rng = ChaCha8Rng::seed_from_u64(3);
        let states =
            Tensor::<Cpu, 1>::from_floats(random_matrix(&mut rng, 4 * 16, 3).as_slice(), &device)
                .reshape([4, 16, 3]);
        let candidates = vec![("a".to_string(), LevelSchedule::new(vec![2, 8, 16])?)];
        let s = &score_schedules(states, &candidates, 1.0)?[0];
        let mean = s.kappa.iter().sum::<f64>() / 3.0;
        assert!((s.score - mean).abs() < 1e-12);
        assert!((s.kappa[2] - 1.0).abs() < 1e-12);
        let gain =
            s.kappa[0] / 2.0 + (s.kappa[1] - s.kappa[0]) / 8.0 + (s.kappa[2] - s.kappa[1]) / 16.0;
        assert!((s.gain - gain).abs() < 1e-12);
        Ok(())
    }
}
