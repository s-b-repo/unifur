//! Forward-only data selection (alien set as-04): which training windows of a
//! pool to keep for a target field, scored without backward passes.
//!
//! For a parameter subset `S` (the last `tail_layers` layers and the final
//! norm; the tied embedding is left out because the prefix reads it too),
//! `K` seeded Rademacher directions `u_k` over `S` and a relative step `eps =
//! eps_rel * rms(theta_S)`:
//!
//! ```text
//! d_k(x) = [l(x; theta + eps u_k) - l(x; theta - eps u_k)] / (2 eps)   ~ <grad_S l(x), u_k>
//! z(x)   = (d_1(x), ..., d_K(x))                                       a forward-only JL sketch
//! I(x)   = <z(x), z(D)> / K                                            ~ <grad_S l(x), grad_S L_D>
//! ```
//!
//! because `E[u u^T] = I` (certificate `datasel/influence_proxy_is_unbiased`).
//! The prefix of the network is computed once per window
//! ([`LanguageModel::hidden_before`]) and only the tail is re-run per
//! perturbation ([`LanguageModel::logits_from_layer`]), which reproduces the
//! full forward exactly (certificate `datasel/tail_forward_matches_forward`).
//!
//! Selection maximises a facility-location objective with the greedy
//! `(1 - 1/e)` guarantee:
//!
//! ```text
//! F(T) = sum_{x in T} I~(x) + lambda (k / n) sum_{y in pool} max_{x in T} max(0, cos(z(x), z(y)))
//! ```
//!
//! with `I~ = max(I, 0) / max_x max(I, 0)`, so both terms lie on a `[0, k]`
//! scale and `lambda = 1` weighs them evenly. The exact-gradient oracle uses
//! the same objective on the per-window gradients over `S`.

use std::collections::HashSet;

use burn::{
    module::{AutodiffModule, Module, ModuleMapper, ModuleVisitor, Param, ParamId},
    tensor::{
        backend::{AutodiffBackend, Backend},
        Int, Tensor, TensorData,
    },
};
use burn_optim::GradientsParams;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha12Rng;
use serde::{Deserialize, Serialize};

use crate::lm::{window_nll, LanguageModel};

/// How a pool is scored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SelectMethod {
    /// Keep a uniformly random subset.
    Random,
    /// Keep the windows the current model finds hardest.
    Loss,
    /// Forward-only sketches + facility location (the as-04 method).
    Zo,
    /// Exact per-window gradients over the same subset + facility location.
    Oracle,
}

impl SelectMethod {
    pub fn parse(name: &str) -> anyhow::Result<Self> {
        match name {
            "random" => Ok(Self::Random),
            "loss" => Ok(Self::Loss),
            "zo" => Ok(Self::Zo),
            "oracle" => Ok(Self::Oracle),
            other => anyhow::bail!("unknown selection method '{other}' (random|loss|zo|oracle)"),
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::Random => "random",
            Self::Loss => "loss",
            Self::Zo => "zo",
            Self::Oracle => "oracle",
        }
    }
}

/// The forward-only sketch's settings.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ZoConfig {
    pub directions: usize,
    pub eps_rel: f64,
    pub seed: u64,
    pub tail_layers: usize,
}

/// A window batch `[b, span]` on `device`.
fn batch_tensor<B: Backend>(
    windows: &[Vec<u16>],
    device: &B::Device,
) -> anyhow::Result<Tensor<B, 2, Int>> {
    let span = windows.first().map_or(0, Vec::len);
    anyhow::ensure!(
        span >= 2 && windows.iter().all(|w| w.len() == span),
        "windows must share a length of at least 2"
    );
    let flat: Vec<i64> = windows
        .iter()
        .flat_map(|w| w.iter().map(|t| i64::from(*t)))
        .collect();
    Ok(Tensor::<B, 1, Int>::from_ints(flat.as_slice(), device).reshape([windows.len(), span]))
}

fn host_f32<B: Backend, const D: usize>(t: Tensor<B, D>) -> Vec<f32> {
    t.into_data().convert::<f32>().iter::<f32>().collect()
}

/// Mean next-token NLL of every window under `model`, forward only.
pub fn window_losses<B: Backend<FloatElem = f32>>(
    model: &LanguageModel<B>,
    windows: &[Vec<u16>],
    batch: usize,
    device: &B::Device,
) -> anyhow::Result<Vec<f64>> {
    anyhow::ensure!(batch > 0, "the scoring batch must be positive");
    let mut out = Vec::with_capacity(windows.len());
    for chunk in windows.chunks(batch) {
        let tokens = batch_tensor::<B>(chunk, device)?;
        let logits = model.forward(model.window_inputs(&tokens)?).logits;
        out.extend(
            host_f32(window_nll(logits, tokens))
                .into_iter()
                .map(f64::from),
        );
    }
    Ok(out)
}

/// Direction `k` of the sketch: `len` Rademacher signs from a seeded stream,
/// a pure function of `(seed, k)`.
pub fn rademacher(seed: u64, direction: usize, len: usize) -> Vec<f32> {
    let mut rng =
        ChaCha12Rng::seed_from_u64(seed ^ (direction as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    (0..len)
        .map(|_| if rng.random::<bool>() { 1.0 } else { -1.0 })
        .collect()
}

/// The central difference `(f_plus - f_minus) / (2 eps)`: exact for a
/// quadratic `f` along any direction (certificate
/// `datasel/central_difference_is_exact_on_a_quadratic`).
pub fn central_difference(f_plus: f64, f_minus: f64, eps: f64) -> f64 {
    (f_plus - f_minus) / (2.0 * eps)
}

/// Number of elements and root-mean-square value of the parameters in `ids`.
struct TailStats {
    elements: usize,
    sum_sq: f64,
}

struct TailVisitor<'a> {
    ids: &'a HashSet<ParamId>,
    stats: TailStats,
}

impl<B: Backend<FloatElem = f32>> ModuleVisitor<B> for TailVisitor<'_> {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<B, D>>) {
        if self.ids.contains(&param.id) {
            let values = host_f32(param.val());
            self.stats.elements += values.len();
            self.stats.sum_sq += values.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>();
        }
    }
}

/// `theta_S + scale * u` over the parameters in `ids`, in traversal order.
struct Perturb<'a, B: Backend> {
    ids: &'a HashSet<ParamId>,
    u: &'a [f32],
    scale: f32,
    cursor: usize,
    error: Option<anyhow::Error>,
    _backend: std::marker::PhantomData<B>,
}

impl<B: Backend<FloatElem = f32>> ModuleMapper<B> for Perturb<'_, B> {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<B, D>>) -> Param<Tensor<B, D>> {
        if !self.ids.contains(&param.id) || self.error.is_some() {
            return param;
        }
        let value = param.val();
        let shape = value.shape();
        let n = shape.num_elements();
        let Some(slice) = self.u.get(self.cursor..self.cursor + n) else {
            self.error = Some(anyhow::anyhow!(
                "the direction has {} elements, the subset needs more",
                self.u.len()
            ));
            return param;
        };
        self.cursor += n;
        let delta =
            Tensor::<B, D>::from_data(TensorData::new(slice.to_vec(), shape), &value.device())
                .mul_scalar(self.scale);
        let require_grad = param.is_require_grad();
        param
            .map(|t| (t + delta).detach())
            .set_require_grad(require_grad)
    }
}

fn perturbed<B: Backend<FloatElem = f32>>(
    model: &LanguageModel<B>,
    ids: &HashSet<ParamId>,
    u: &[f32],
    scale: f32,
) -> anyhow::Result<LanguageModel<B>> {
    let mut mapper = Perturb::<B> {
        ids,
        u,
        scale,
        cursor: 0,
        error: None,
        _backend: std::marker::PhantomData,
    };
    let out = model.clone().map(&mut mapper);
    if let Some(err) = mapper.error {
        return Err(err);
    }
    anyhow::ensure!(
        mapper.cursor == u.len(),
        "the perturbation used {} of the direction's {} elements",
        mapper.cursor,
        u.len()
    );
    Ok(out)
}

/// The forward-only sketches of a pool and of the dev set's mean loss.
#[derive(Debug, Clone)]
pub struct ZoSketches {
    /// `z(x)` per pool window, `K` entries each.
    pub pool: Vec<Vec<f32>>,
    /// `z(D)`: the sketch of the gradient of the dev windows' mean loss.
    pub dev: Vec<f32>,
    /// The absolute perturbation step used.
    pub eps: f64,
    /// Elements in the perturbed subset.
    pub subset_elements: usize,
}

type CachedWindowBatch<B> = (Tensor<B, 3>, Tensor<B, 2, Int>);

/// Forward-only sketches (see the module docs). `2K` tail passes over the
/// pool and the dev windows; the prefix is computed once.
pub fn zo_sketches<B: Backend<FloatElem = f32>>(
    model: &LanguageModel<B>,
    pool: &[Vec<u16>],
    dev: &[Vec<u16>],
    config: &ZoConfig,
    batch: usize,
    device: &B::Device,
) -> anyhow::Result<ZoSketches> {
    anyhow::ensure!(
        config.directions > 0,
        "the sketch needs at least one direction"
    );
    anyhow::ensure!(
        config.eps_rel.is_finite() && config.eps_rel > 0.0,
        "the relative step must be positive, got {}",
        config.eps_rel
    );
    anyhow::ensure!(batch > 0, "the scoring batch must be positive");
    anyhow::ensure!(!dev.is_empty(), "the dev set is empty");
    let layers = model.num_layers();
    anyhow::ensure!(
        config.tail_layers >= 1 && config.tail_layers <= layers,
        "tail_layers must be in 1..={layers}, got {}",
        config.tail_layers
    );
    let start = layers - config.tail_layers;
    let ids: HashSet<ParamId> = model.tail_param_ids(start).into_iter().collect();
    let mut visitor = TailVisitor {
        ids: &ids,
        stats: TailStats {
            elements: 0,
            sum_sq: 0.0,
        },
    };
    model.visit(&mut visitor);
    let stats = visitor.stats;
    anyhow::ensure!(stats.elements > 0, "the tail holds no parameter");
    let rms = (stats.sum_sq / stats.elements as f64).sqrt();
    let eps = config.eps_rel * rms;
    anyhow::ensure!(eps > 0.0, "the tail's parameters are all zero");

    let prefix = |windows: &[Vec<u16>]| -> anyhow::Result<Vec<CachedWindowBatch<B>>> {
        windows
            .chunks(batch)
            .map(|chunk| {
                let tokens = batch_tensor::<B>(chunk, device)?;
                Ok((
                    model.hidden_before(model.window_inputs(&tokens)?, start)?,
                    tokens,
                ))
            })
            .collect()
    };
    let pool_prefix = prefix(pool)?;
    let dev_prefix = prefix(dev)?;
    let losses =
        |m: &LanguageModel<B>, cached: &[CachedWindowBatch<B>]| -> anyhow::Result<Vec<f64>> {
            let mut out = Vec::new();
            for (hidden, tokens) in cached {
                let logits = m.logits_from_layer(hidden.clone(), start)?;
                out.extend(
                    host_f32(window_nll(logits, tokens.clone()))
                        .into_iter()
                        .map(f64::from),
                );
            }
            Ok(out)
        };

    let mut pool_sketch = vec![vec![0.0f32; config.directions]; pool.len()];
    let mut dev_sketch = vec![0.0f32; config.directions];
    for k in 0..config.directions {
        let u = rademacher(config.seed, k, stats.elements);
        let plus = perturbed(model, &ids, &u, eps as f32)?;
        let minus = perturbed(model, &ids, &u, -(eps as f32))?;
        let (pool_plus, pool_minus) = (losses(&plus, &pool_prefix)?, losses(&minus, &pool_prefix)?);
        for (row, (p, m)) in pool_sketch
            .iter_mut()
            .zip(pool_plus.iter().zip(&pool_minus))
        {
            if let Some(slot) = row.get_mut(k) {
                *slot = central_difference(*p, *m, eps) as f32;
            }
        }
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
        let (dev_plus, dev_minus) = (losses(&plus, &dev_prefix)?, losses(&minus, &dev_prefix)?);
        if let Some(slot) = dev_sketch.get_mut(k) {
            *slot = central_difference(mean(&dev_plus), mean(&dev_minus), eps) as f32;
        }
    }
    Ok(ZoSketches {
        pool: pool_sketch,
        dev: dev_sketch,
        eps,
        subset_elements: stats.elements,
    })
}

/// Flattened gradients of the parameters in `ids`, in traversal order.
struct GradCollector<'a, B: AutodiffBackend> {
    ids: &'a HashSet<ParamId>,
    grads: &'a GradientsParams,
    out: Vec<f32>,
    missing: usize,
    _backend: std::marker::PhantomData<B>,
}

impl<B: AutodiffBackend<FloatElem = f32>> ModuleVisitor<B> for GradCollector<'_, B> {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<B, D>>) {
        if !self.ids.contains(&param.id) {
            return;
        }
        match self.grads.get::<B::InnerBackend, D>(param.id) {
            Some(g) => self.out.extend(host_f32(g)),
            None => {
                // A parameter the loss does not reach has a zero gradient.
                self.missing += 1;
                self.out
                    .extend(std::iter::repeat_n(0.0, param.val().shape().num_elements()));
            }
        }
    }
}

fn tail_gradient<B: AutodiffBackend<FloatElem = f32>>(
    model: &LanguageModel<B>,
    ids: &HashSet<ParamId>,
    loss: Tensor<B, 1>,
) -> Vec<f32> {
    let grads = GradientsParams::from_grads(loss.backward(), model);
    let mut collector = GradCollector::<B> {
        ids,
        grads: &grads,
        out: Vec::new(),
        missing: 0,
        _backend: std::marker::PhantomData,
    };
    model.visit(&mut collector);
    collector.out
}

/// The oracle's features: the exact gradient over the tail subset of every
/// window's mean NLL (one backward per window), and of the dev windows'
/// mean NLL.
pub fn exact_tail_gradients<B: AutodiffBackend<FloatElem = f32>>(
    model: &LanguageModel<B>,
    pool: &[Vec<u16>],
    dev: &[Vec<u16>],
    tail_layers: usize,
    batch: usize,
    device: &B::Device,
) -> anyhow::Result<(Vec<Vec<f32>>, Vec<f32>)>
where
    LanguageModel<B>: AutodiffModule<B>,
{
    let layers = model.num_layers();
    anyhow::ensure!(
        tail_layers >= 1 && tail_layers <= layers,
        "tail_layers must be in 1..={layers}, got {tail_layers}"
    );
    anyhow::ensure!(!dev.is_empty() && batch > 0, "an empty dev set or batch");
    let ids: HashSet<ParamId> = model
        .tail_param_ids(layers - tail_layers)
        .into_iter()
        .collect();
    let mut per_window = Vec::with_capacity(pool.len());
    for window in pool {
        let tokens = batch_tensor::<B>(std::slice::from_ref(window), device)?;
        let logits = model.forward(model.window_inputs(&tokens)?).logits;
        let loss = window_nll(logits, tokens).sum();
        per_window.push(tail_gradient(model, &ids, loss));
    }
    let mut dev_grad: Vec<f32> = Vec::new();
    let total = dev.len() as f64;
    for chunk in dev.chunks(batch) {
        let tokens = batch_tensor::<B>(chunk, device)?;
        let logits = model.forward(model.window_inputs(&tokens)?).logits;
        let loss = window_nll(logits, tokens).sum().div_scalar(total as f32);
        let g = tail_gradient(model, &ids, loss);
        if dev_grad.is_empty() {
            dev_grad = g;
        } else {
            for (a, b) in dev_grad.iter_mut().zip(&g) {
                *a += b;
            }
        }
    }
    Ok((per_window, dev_grad))
}

/// `<a, b>` in f64.
pub fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| f64::from(*x) * f64::from(*y))
        .sum()
}

/// The pairwise similarity `max(0, cos(x_i, x_j))`, `n x n` row-major, of
/// the rows of `features` (a zero row is dissimilar to everything). Row
/// blocks are multiplied on `device`, so the oracle's wide gradients are not
/// a host triple loop.
pub fn cosine_gram<B: Backend<FloatElem = f32>>(
    features: &[Vec<f32>],
    block: usize,
    device: &B::Device,
) -> anyhow::Result<Vec<f32>> {
    let n = features.len();
    let dim = features.first().map_or(0, Vec::len);
    anyhow::ensure!(
        features.iter().all(|f| f.len() == dim),
        "features must share a dimension"
    );
    anyhow::ensure!(block > 0, "the block size must be positive");
    let unit: Vec<Vec<f32>> = features
        .iter()
        .map(|f| {
            let norm = dot(f, f).sqrt();
            if norm > 0.0 {
                f.iter().map(|v| (f64::from(*v) / norm) as f32).collect()
            } else {
                vec![0.0; dim]
            }
        })
        .collect();
    let to_tensor = |rows: &[Vec<f32>]| {
        let flat: Vec<f32> = rows.iter().flatten().copied().collect();
        Tensor::<B, 2>::from_data(TensorData::new(flat, [rows.len(), dim]), device)
    };
    let mut gram = vec![0.0f32; n * n];
    let blocks: Vec<(usize, Tensor<B, 2>)> = unit
        .chunks(block)
        .enumerate()
        .map(|(i, rows)| (i * block, to_tensor(rows)))
        .collect();
    for (row0, a) in &blocks {
        for (col0, b) in &blocks {
            if col0 < row0 {
                continue;
            }
            let product = host_f32(a.clone().matmul(b.clone().transpose()));
            let [rows, _] = a.dims();
            let [cols, _] = b.dims();
            for r in 0..rows {
                for c in 0..cols {
                    let v = product.get(r * cols + c).copied().unwrap_or(0.0).max(0.0);
                    let (i, j) = (row0 + r, col0 + c);
                    if let Some(slot) = gram.get_mut(i * n + j) {
                        *slot = v;
                    }
                    if let Some(slot) = gram.get_mut(j * n + i) {
                        *slot = v;
                    }
                }
            }
        }
    }
    Ok(gram)
}

/// [`cosine_gram`] on the host, for small feature sets (the sketch's `K`
/// columns): the same quantity without a device round trip.
pub fn cosine_gram_host(features: &[Vec<f32>]) -> Vec<f32> {
    let n = features.len();
    let norms: Vec<f64> = features.iter().map(|f| dot(f, f).sqrt()).collect();
    let mut gram = vec![0.0f32; n * n];
    for i in 0..n {
        for j in i..n {
            let (ni, nj) = (norms[i], norms[j]);
            let v = if ni > 0.0 && nj > 0.0 {
                (dot(&features[i], &features[j]) / (ni * nj)).max(0.0) as f32
            } else {
                0.0
            };
            gram[i * n + j] = v;
            gram[j * n + i] = v;
        }
    }
    gram
}

/// The influence term `I~`: positive part, scaled so the largest is 1.
pub fn normalised_influence(influence: &[f64]) -> Vec<f64> {
    let top = influence.iter().copied().fold(0.0f64, f64::max);
    influence
        .iter()
        .map(|v| if top > 0.0 { v.max(0.0) / top } else { 0.0 })
        .collect()
}

/// `F(T)` for a selection (see the module docs), with `coverage` the weight
/// `lambda * k / n` on the coverage term.
pub fn facility_value(gram: &[f32], n: usize, gain: &[f64], coverage: f64, set: &[usize]) -> f64 {
    let influence: f64 = set.iter().filter_map(|&x| gain.get(x)).sum();
    let mut covered = 0.0;
    for y in 0..n {
        let best = set
            .iter()
            .filter_map(|&x| gram.get(x * n + y))
            .fold(0.0f32, |a, b| a.max(*b));
        covered += f64::from(best);
    }
    influence + coverage * covered
}

/// Marginal gain of adding `x` given the current coverage `cur`.
fn marginal(gram: &[f32], n: usize, gain: &[f64], coverage: f64, cur: &[f32], x: usize) -> f64 {
    let row = gram.get(x * n..(x + 1) * n).unwrap_or(&[]);
    let lift: f64 = row
        .iter()
        .zip(cur)
        .map(|(s, c)| f64::from((s - c).max(0.0)))
        .sum();
    gain.get(x).copied().unwrap_or(0.0) + coverage * lift
}

/// Plain greedy maximisation of [`facility_value`]: `k` rounds, each adding
/// the element with the largest marginal gain (ties to the lower index).
pub fn facility_location_naive(
    gram: &[f32],
    n: usize,
    gain: &[f64],
    coverage: f64,
    k: usize,
) -> Vec<usize> {
    let mut cur = vec![0.0f32; n];
    let mut chosen = vec![false; n];
    let mut out = Vec::with_capacity(k.min(n));
    for _ in 0..k.min(n) {
        let mut best: Option<(f64, usize)> = None;
        for x in (0..n).filter(|x| !chosen[*x]) {
            let g = marginal(gram, n, gain, coverage, &cur, x);
            if best.is_none_or(|(b, _)| g > b) {
                best = Some((g, x));
            }
        }
        let Some((_, x)) = best else { break };
        chosen[x] = true;
        out.push(x);
        if let Some(row) = gram.get(x * n..(x + 1) * n) {
            for (c, s) in cur.iter_mut().zip(row) {
                *c = c.max(*s);
            }
        }
    }
    out
}

/// A max-heap entry: a stale upper bound on an element's marginal gain.
#[derive(Debug, Clone, Copy)]
struct Bound {
    gain: f64,
    index: usize,
}

impl PartialEq for Bound {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == std::cmp::Ordering::Equal
    }
}
impl Eq for Bound {}
impl PartialOrd for Bound {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Bound {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        // Larger gain first; on a tie the lower index, as the plain greedy.
        self.gain
            .total_cmp(&other.gain)
            .then_with(|| other.index.cmp(&self.index))
    }
}

/// Lazy greedy (Minoux): the same selection as [`facility_location_naive`]
/// (certificate `datasel/lazy_greedy_equals_greedy`), re-evaluating only the
/// heap top, which submodularity makes an upper bound for everyone below it.
pub fn facility_location(
    gram: &[f32],
    n: usize,
    gain: &[f64],
    coverage: f64,
    k: usize,
) -> anyhow::Result<Vec<usize>> {
    anyhow::ensure!(
        gram.len() == n * n && gain.len() == n,
        "a {n}-element pool needs an {n}x{n} similarity and {n} gains"
    );
    let mut cur = vec![0.0f32; n];
    let mut heap: std::collections::BinaryHeap<Bound> = (0..n)
        .map(|x| Bound {
            gain: marginal(gram, n, gain, coverage, &cur, x),
            index: x,
        })
        .collect();
    let mut out = Vec::with_capacity(k.min(n));
    while out.len() < k.min(n) {
        let Some(top) = heap.pop() else { break };
        let fresh = Bound {
            gain: marginal(gram, n, gain, coverage, &cur, top.index),
            index: top.index,
        };
        let stays_on_top = match heap.peek() {
            None => true,
            Some(next) => fresh >= *next,
        };
        if stays_on_top {
            out.push(fresh.index);
            if let Some(row) = gram.get(fresh.index * n..(fresh.index + 1) * n) {
                for (c, s) in cur.iter_mut().zip(row) {
                    *c = c.max(*s);
                }
            }
        } else {
            heap.push(fresh);
        }
    }
    Ok(out)
}

/// What one selection did.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SelectReport {
    pub method: SelectMethod,
    pub seed: u64,
    pub pool: usize,
    pub kept: usize,
    pub dev: usize,
    /// Wall-clock of the scoring and the selection, seconds.
    pub scoring_secs: f64,
    /// Indices into the pool, in selection order.
    pub kept_indices: Vec<usize>,
    /// The per-window score the selection used: the loss (`loss`), the
    /// influence (`zo`, `oracle`), nothing for `random`.
    pub scores: Vec<f64>,
    /// `eps` and the subset size of the forward-only sketch.
    pub eps: Option<f64>,
    pub subset_elements: Option<usize>,
    pub lambda: f64,
}

/// How to select: the method, the kept fraction, the sketch, the weight
/// `lambda` on the coverage term and the scoring batch.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SelectArgs {
    pub method: SelectMethod,
    pub keep: f64,
    pub zo: ZoConfig,
    pub lambda: f64,
    pub batch: usize,
}

/// Select `keep * pool.len()` windows by `args.method`. The oracle needs
/// `model_autodiff`, the same weights on an autodiff backend.
pub fn select<B: Backend<FloatElem = f32>>(
    model: &LanguageModel<B>,
    model_autodiff: Option<&LanguageModel<burn_autodiff::Autodiff<B>>>,
    pool: &[Vec<u16>],
    dev: &[Vec<u16>],
    args: &SelectArgs,
    device: &B::Device,
) -> anyhow::Result<SelectReport> {
    let SelectArgs {
        method,
        keep,
        zo,
        lambda,
        batch,
    } = *args;
    let zo = &zo;
    anyhow::ensure!(
        keep.is_finite() && keep > 0.0 && keep <= 1.0,
        "keep must lie in (0, 1], got {keep}"
    );
    anyhow::ensure!(!pool.is_empty(), "the pool is empty");
    let n = pool.len();
    let k = ((keep * n as f64).round() as usize).clamp(1, n);
    let started = std::time::Instant::now();
    let coverage = lambda * k as f64 / n as f64;
    let (kept_indices, scores, eps, subset) = match method {
        SelectMethod::Random => {
            let mut rng = ChaCha12Rng::seed_from_u64(zo.seed ^ 0x5E1E_C7ED);
            let mut order: Vec<usize> = (0..n).collect();
            for i in (1..n).rev() {
                let j = rng.random_range(0..=i);
                order.swap(i, j);
            }
            order.truncate(k);
            (order, Vec::new(), None, None)
        }
        SelectMethod::Loss => {
            let losses = window_losses(model, pool, batch, device)?;
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|a, b| losses[*b].total_cmp(&losses[*a]).then(a.cmp(b)));
            order.truncate(k);
            (order, losses, None, None)
        }
        SelectMethod::Zo => {
            let sketches = zo_sketches(model, pool, dev, zo, batch, device)?;
            let kdim = zo.directions as f64;
            let influence: Vec<f64> = sketches
                .pool
                .iter()
                .map(|z| dot(z, &sketches.dev) / kdim)
                .collect();
            let gram = cosine_gram_host(&sketches.pool);
            let chosen =
                facility_location(&gram, n, &normalised_influence(&influence), coverage, k)?;
            (
                chosen,
                influence,
                Some(sketches.eps),
                Some(sketches.subset_elements),
            )
        }
        SelectMethod::Oracle => {
            let ad = model_autodiff.ok_or_else(|| {
                anyhow::anyhow!("the oracle needs the model on an autodiff backend")
            })?;
            let (grads, dev_grad) =
                exact_tail_gradients(ad, pool, dev, zo.tail_layers, batch, device)?;
            let influence: Vec<f64> = grads.iter().map(|g| dot(g, &dev_grad)).collect();
            let gram = cosine_gram::<B>(&grads, 512, device)?;
            let subset = dev_grad.len();
            drop(grads);
            let chosen =
                facility_location(&gram, n, &normalised_influence(&influence), coverage, k)?;
            (chosen, influence, None, Some(subset))
        }
    };
    Ok(SelectReport {
        method,
        seed: zo.seed,
        pool: n,
        kept: kept_indices.len(),
        dev: dev.len(),
        scoring_secs: started.elapsed().as_secs_f64(),
        kept_indices,
        scores,
        eps,
        subset_elements: subset,
        lambda,
    })
}

// ------------------------------------------------------------ certificates --

/// Certificates (group `datasel`), each with a control that must fail it.
pub fn certificate_checks() -> anyhow::Result<Vec<crate::verify::Certificate>> {
    let cert = |name: &'static str, theorem: &'static str, residual: f64, tolerance: f64| {
        crate::verify::Certificate {
            group: "datasel",
            name,
            theorem,
            residual,
            tolerance,
        }
    };
    Ok(vec![
        cert(
            "tail_forward_matches_forward",
            "logits_from_layer(hidden_before(t, s), s) reproduces forward(t).logits bit for bit \
             for every split s of a tiny trunk (control: resuming one layer late differs).",
            tail_forward_residual()?,
            0.0,
        ),
        cert(
            "central_difference_is_exact_on_a_quadratic",
            "For f(x) = <a, x> + x^T D x / 2 the central difference along a Rademacher direction \
             equals <grad f(x), u> to 1e-9 relative, at eps up to 0.5 (control: the forward \
             difference is off by eps u^T D u / 2).",
            central_difference_residual(),
            1e-9,
        ),
        cert(
            "influence_proxy_is_unbiased",
            "Over 4000 draws of K = 32 Rademacher directions the mean of <z(x), z(D)> / K equals \
             <g_x, g_D> within 5% relative for fixed 40-dimensional gradients (control: a \
             fixed all-ones direction is biased).",
            influence_unbiasedness_residual(),
            0.05,
        ),
        cert(
            "lazy_greedy_equals_greedy",
            "Lazy greedy facility location selects exactly the plain greedy's set, in order, on \
             60 random instances, and both reach (1 - 1/e) of the brute-force optimum on 20 \
             small ones (control: a lazy greedy that never re-evaluates differs).",
            greedy_residual()?,
            0.0,
        ),
    ])
}

fn tail_forward_residual() -> anyhow::Result<f64> {
    type B = burn_ndarray::NdArray<f32>;
    let device = Default::default();
    let config = crate::lm::LmConfig::tiny();
    <B as Backend>::seed(&device, 11);
    let model = LanguageModel::<B>::new(&config, &device)?;
    crate::tensor_ext::force_initialization(&model);
    let windows: Vec<Vec<u16>> = (0..3u16)
        .map(|r| {
            (0..config.context as u16)
                .map(|i| (i * 7 + r * 13) % 250)
                .collect()
        })
        .collect();
    let tokens = batch_tensor::<B>(&windows, &device)?;
    let full = host_f32(model.forward(tokens.clone()).logits);
    let mut residual = 0.0f64;
    for s in 0..=model.num_layers() {
        let tail = host_f32(model.logits_from_layer(model.hidden_before(tokens.clone(), s)?, s)?);
        anyhow::ensure!(tail.len() == full.len(), "shape mismatch at split {s}");
        for (a, b) in tail.iter().zip(&full) {
            residual = residual.max(f64::from((a - b).abs()));
        }
    }
    // Control: the stream entering layer 1 run from layer 2 skips a layer.
    let late = host_f32(model.logits_from_layer(model.hidden_before(tokens, 1)?, 2)?);
    let control = late
        .iter()
        .zip(&full)
        .map(|(a, b)| f64::from((a - b).abs()))
        .fold(0.0, f64::max);
    Ok(if control > 0.0 {
        residual
    } else {
        f64::INFINITY
    })
}

fn central_difference_residual() -> f64 {
    let dim = 24;
    let a: Vec<f64> = (0..dim).map(|i| (i as f64 * 0.7).sin()).collect();
    let d: Vec<f64> = (0..dim)
        .map(|i| 0.5 + (i as f64 * 0.3).cos().abs())
        .collect();
    let x: Vec<f64> = (0..dim).map(|i| (i as f64 * 1.3).cos()).collect();
    let f = |p: &[f64]| -> f64 {
        p.iter()
            .zip(&a)
            .zip(&d)
            .map(|((pi, ai), di)| ai * pi + 0.5 * di * pi * pi)
            .sum()
    };
    let grad: Vec<f64> = x
        .iter()
        .zip(&a)
        .zip(&d)
        .map(|((xi, ai), di)| ai + di * xi)
        .collect();
    let mut residual = 0.0f64;
    let mut control = 0.0f64;
    for k in 0..16 {
        let u: Vec<f64> = rademacher(3, k, dim)
            .iter()
            .map(|v| f64::from(*v))
            .collect();
        let exact: f64 = grad.iter().zip(&u).map(|(g, ui)| g * ui).sum();
        for eps in [1e-3, 0.1, 0.5] {
            let step =
                |s: f64| -> Vec<f64> { x.iter().zip(&u).map(|(xi, ui)| xi + s * ui).collect() };
            let fp = f(&step(eps));
            let fm = f(&step(-eps));
            let cd = central_difference(fp, fm, eps);
            residual = residual.max((cd - exact).abs() / exact.abs().max(1.0));
            let forward = (fp - f(&x)) / eps;
            control = control.max((forward - exact).abs() / exact.abs().max(1.0));
        }
    }
    if control > 1e-3 {
        residual
    } else {
        f64::INFINITY
    }
}

fn influence_unbiasedness_residual() -> f64 {
    let dim = 40;
    let gx: Vec<f64> = (0..dim).map(|i| 1.0 + (i as f64 * 0.9).sin()).collect();
    let gd: Vec<f64> = (0..dim).map(|i| 0.8 + (i as f64 * 0.4).cos()).collect();
    let exact: f64 = gx.iter().zip(&gd).map(|(a, b)| a * b).sum();
    let directions = 32;
    let draws = 4000;
    let mut total = 0.0;
    for draw in 0..draws {
        let mut inner = 0.0;
        for k in 0..directions {
            let u = rademacher(draw as u64 + 1000, k, dim);
            let zx: f64 = gx.iter().zip(&u).map(|(g, v)| g * f64::from(*v)).sum();
            let zd: f64 = gd.iter().zip(&u).map(|(g, v)| g * f64::from(*v)).sum();
            inner += zx * zd;
        }
        total += inner / directions as f64;
    }
    let estimate = total / draws as f64;
    // Control: one fixed all-ones direction gives (sum gx)(sum gd), not <gx, gd>.
    let biased: f64 = gx.iter().sum::<f64>() * gd.iter().sum::<f64>();
    let control = (biased - exact).abs() / exact;
    let residual = (estimate - exact).abs() / exact;
    if control > 0.5 {
        residual
    } else {
        f64::INFINITY
    }
}

fn greedy_residual() -> anyhow::Result<f64> {
    let mut rng = ChaCha12Rng::seed_from_u64(42);
    let mut residual = 0.0f64;
    let mut control_differs = false;
    for instance in 0..80 {
        let small = instance >= 60;
        let n = if small { 9 } else { 30 };
        let k = if small { 3 } else { 8 };
        let dim = 5;
        let features: Vec<Vec<f32>> = (0..n)
            .map(|_| (0..dim).map(|_| rng.random::<f32>() * 2.0 - 1.0).collect())
            .collect();
        let gain: Vec<f64> = (0..n).map(|_| rng.random::<f64>()).collect();
        let gram = cosine_gram_host(&features);
        let coverage = k as f64 / n as f64;
        let naive = facility_location_naive(&gram, n, &gain, coverage, k);
        let lazy = facility_location(&gram, n, &gain, coverage, k)?;
        if naive != lazy {
            residual = f64::INFINITY;
        }
        // Control: freeze every bound at its first value and take the top k.
        let mut stale: Vec<usize> = (0..n).collect();
        let first: Vec<f64> = (0..n)
            .map(|x| marginal(&gram, n, &gain, coverage, &vec![0.0; n], x))
            .collect();
        stale.sort_by(|a, b| first[*b].total_cmp(&first[*a]).then(a.cmp(b)));
        stale.truncate(k);
        control_differs |= stale != naive;
        if small {
            let value = facility_value(&gram, n, &gain, coverage, &lazy);
            let mut best = 0.0f64;
            for a in 0..n {
                for b in (a + 1)..n {
                    for c in (b + 1)..n {
                        best = best.max(facility_value(&gram, n, &gain, coverage, &[a, b, c]));
                    }
                }
            }
            let bound = (1.0 - (-1.0f64).exp()) * best;
            residual = residual.max((bound - value).max(0.0));
        }
    }
    Ok(if control_differs {
        residual
    } else {
        f64::INFINITY
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_datasel_certificates_pass() -> anyhow::Result<()> {
        for c in certificate_checks()? {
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
    fn test_selection_methods_keep_the_requested_fraction() -> anyhow::Result<()> {
        type B = burn_ndarray::NdArray<f32>;
        type AD = burn_autodiff::Autodiff<B>;
        let device = Default::default();
        let config = crate::lm::LmConfig::tiny();
        <B as Backend>::seed(&device, 5);
        let model = LanguageModel::<AD>::new(&config, &device)?;
        crate::tensor_ext::force_initialization(&model);
        let inner = model.valid();
        let span = config.context + 1;
        let pool: Vec<Vec<u16>> = (0..20u16)
            .map(|r| (0..span as u16).map(|i| (i * 3 + r * 11) % 200).collect())
            .collect();
        let dev: Vec<Vec<u16>> = pool.iter().take(4).cloned().collect();
        let zo = ZoConfig {
            directions: 4,
            eps_rel: 1e-3,
            seed: 1,
            tail_layers: 2,
        };
        for method in ["random", "loss", "zo", "oracle"] {
            let method = SelectMethod::parse(method)?;
            let args = SelectArgs {
                method,
                keep: 0.3,
                zo,
                lambda: 1.0,
                batch: 8,
            };
            let report = select(&inner, Some(&model), &pool, &dev, &args, &device)?;
            assert_eq!(report.kept, 6, "{}", method.name());
            let mut unique = report.kept_indices.clone();
            unique.sort_unstable();
            unique.dedup();
            assert_eq!(unique.len(), 6, "{}: duplicates", method.name());
            assert!(unique.iter().all(|i| *i < 20));
        }
        assert!(SelectMethod::parse("best").is_err());
        Ok(())
    }
}
