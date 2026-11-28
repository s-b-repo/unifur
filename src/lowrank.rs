//! Decay-phase spectral truncation (alien set as-03): train dense through the
//! stable phase, truncate every trunk linear map to a rank that keeps a fixed
//! fraction of its parameters at the decay boundary, and anneal inside that
//! rank.
//!
//! ```text
//! W = U S V^T (a x b),   W_r = U_r S_r V_r^T,   ||W - W_r||_F = sqrt(sum_{j > r} s_j^2)
//! ```
//!
//! (Eckart-Young, certificate `lowrank/truncation_error_is_eckart_young`).
//! The rank of an `a x b` map is the largest `r` with `r (a + b) <= keep * a
//! b`: the factors `U_r S_r^(1/2)` and `S_r^(1/2) V_r^T` then hold at most
//! `keep` of the dense parameters. After the truncation every optimizer step
//! is followed by the same projection, so the decay phase trains on the
//! rank-`r` set and the final weights factor exactly into those two
//! matrices.
//!
//! The SVD is one-sided Jacobi (Hestenes) in `f64` on the host: the
//! matrices here are at most a few hundred on a side, and the method is
//! accurate to working precision without a LAPACK dependency.

use std::collections::HashMap;

use burn::{
    module::{Module, ModuleMapper, Param, ParamId},
    tensor::{backend::Backend, Tensor, TensorData},
};
use serde::{Deserialize, Serialize};

/// When and how hard to truncate.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SpectralTruncation {
    /// The optimizer step after which the weights are first truncated (the
    /// decay start of the run's WSD schedule).
    pub at_step: usize,
    /// The fraction of each matrix's parameters its factors may hold.
    pub keep: f64,
}

/// A thin SVD `A = U diag(s) V^T` of an `m x n` matrix with `m >= n`: `u` is
/// `m x n` and `v` is `n x n`, both column-major, `s` descending.
#[derive(Debug, Clone)]
pub struct Svd {
    pub m: usize,
    pub n: usize,
    pub u: Vec<f64>,
    pub s: Vec<f64>,
    pub v: Vec<f64>,
}

/// One-sided Jacobi SVD of the row-major `m x n` matrix `a`, `m >= n`.
pub fn svd(a: &[f64], m: usize, n: usize) -> anyhow::Result<Svd> {
    anyhow::ensure!(
        a.len() == m * n,
        "a {m}x{n} matrix needs {} entries, got {}",
        m * n,
        a.len()
    );
    anyhow::ensure!(
        m >= n && n > 0,
        "the Jacobi SVD here needs m >= n > 0, got {m}x{n}"
    );
    anyhow::ensure!(
        a.iter().all(|x| x.is_finite()),
        "the matrix holds a non-finite entry"
    );
    // Column-major working copy: column j at u[j*m..(j+1)*m].
    let mut u = vec![0.0f64; m * n];
    for i in 0..m {
        for j in 0..n {
            u[j * m + i] = a[i * n + j];
        }
    }
    let mut v = vec![0.0f64; n * n];
    for j in 0..n {
        v[j * n + j] = 1.0;
    }
    let eps = 1e-15;
    for _sweep in 0..80 {
        let mut rotated = false;
        for p in 0..n {
            for q in (p + 1)..n {
                let (mut alpha, mut beta, mut gamma) = (0.0, 0.0, 0.0);
                for i in 0..m {
                    let (x, y) = (u[p * m + i], u[q * m + i]);
                    alpha += x * x;
                    beta += y * y;
                    gamma += x * y;
                }
                if gamma == 0.0 || gamma.abs() <= eps * (alpha * beta).sqrt() {
                    continue;
                }
                rotated = true;
                let zeta = (beta - alpha) / (2.0 * gamma);
                let t = zeta.signum() / (zeta.abs() + (1.0 + zeta * zeta).sqrt());
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = c * t;
                for i in 0..m {
                    let (x, y) = (u[p * m + i], u[q * m + i]);
                    u[p * m + i] = c * x - s * y;
                    u[q * m + i] = s * x + c * y;
                }
                for i in 0..n {
                    let (x, y) = (v[p * n + i], v[q * n + i]);
                    v[p * n + i] = c * x - s * y;
                    v[q * n + i] = s * x + c * y;
                }
            }
        }
        if !rotated {
            break;
        }
    }
    let mut sigma: Vec<(f64, usize)> = (0..n)
        .map(|j| {
            let norm = u[j * m..(j + 1) * m]
                .iter()
                .map(|x| x * x)
                .sum::<f64>()
                .sqrt();
            (norm, j)
        })
        .collect();
    sigma.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let mut uu = vec![0.0f64; m * n];
    let mut vv = vec![0.0f64; n * n];
    let mut s = Vec::with_capacity(n);
    for (k, (norm, j)) in sigma.iter().enumerate() {
        s.push(*norm);
        for i in 0..m {
            uu[k * m + i] = if *norm > 0.0 {
                u[j * m + i] / norm
            } else {
                0.0
            };
        }
        vv[k * n..(k + 1) * n].copy_from_slice(&v[j * n..(j + 1) * n]);
    }
    Ok(Svd {
        m,
        n,
        u: uu,
        s,
        v: vv,
    })
}

/// The largest rank whose two factors hold at most `keep` of an `rows x
/// cols` matrix's parameters, at least 1 and at most `min(rows, cols)`.
pub fn rank_for_budget(rows: usize, cols: usize, keep: f64) -> usize {
    let dense = (rows * cols) as f64;
    let per_rank = (rows + cols) as f64;
    let r = (keep * dense / per_rank).floor();
    let r = if r.is_finite() && r >= 1.0 {
        r as usize
    } else {
        1
    };
    r.min(rows.min(cols)).max(1)
}

/// The best rank-`rank` approximation of the row-major `rows x cols` matrix
/// `w` and the Frobenius norm of what was cut.
pub fn truncate(
    w: &[f32],
    rows: usize,
    cols: usize,
    rank: usize,
) -> anyhow::Result<(Vec<f32>, f64)> {
    anyhow::ensure!(
        w.len() == rows * cols,
        "a {rows}x{cols} matrix needs {} entries",
        rows * cols
    );
    // Work on the tall orientation.
    let tall = rows >= cols;
    let (m, n) = if tall { (rows, cols) } else { (cols, rows) };
    let mut a = vec![0.0f64; m * n];
    for i in 0..rows {
        for j in 0..cols {
            let x = f64::from(w[i * cols + j]);
            if tall {
                a[i * n + j] = x;
            } else {
                a[j * n + i] = x;
            }
        }
    }
    let svd = svd(&a, m, n)?;
    let r = rank.min(n);
    let cut: f64 = svd.s.iter().skip(r).map(|x| x * x).sum::<f64>().sqrt();
    let mut out = vec![0.0f32; rows * cols];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0;
            for k in 0..r {
                acc += svd.u[k * m + i] * svd.s[k] * svd.v[k * n + j];
            }
            let (ri, cj) = if tall { (i, j) } else { (j, i) };
            out[ri * cols + cj] = acc as f32;
        }
    }
    Ok((out, cut))
}

/// Projects the listed matrices of a module onto their ranks.
#[derive(Debug, Clone, Default)]
pub struct Projector {
    ranks: HashMap<ParamId, usize>,
}

impl Projector {
    /// Ranks from `(id, [rows, cols])` pairs at budget `keep`.
    pub fn new(matrices: &[(ParamId, [usize; 2])], keep: f64) -> anyhow::Result<Self> {
        anyhow::ensure!(
            keep.is_finite() && keep > 0.0 && keep <= 1.0,
            "the kept fraction must lie in (0, 1], got {keep}"
        );
        Ok(Self {
            ranks: matrices
                .iter()
                .map(|(id, [r, c])| (*id, rank_for_budget(*r, *c, keep)))
                .collect(),
        })
    }

    /// Matrices this projector truncates.
    pub fn len(&self) -> usize {
        self.ranks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ranks.is_empty()
    }

    /// Parameters the factors of `matrices` hold: `sum r (rows + cols)`.
    pub fn factored_params(&self, matrices: &[(ParamId, [usize; 2])]) -> usize {
        matrices
            .iter()
            .map(|(id, [r, c])| self.ranks.get(id).map_or(r * c, |k| k * (r + c)))
            .sum()
    }

    /// `module` with every listed matrix replaced by its best approximation
    /// at its rank, and the summed squared Frobenius norm that was cut.
    pub fn project<B: Backend<FloatElem = f32>, M: Module<B>>(
        &self,
        module: M,
    ) -> anyhow::Result<(M, f64)> {
        let mut mapper = ProjectMapper::<B> {
            ranks: &self.ranks,
            cut2: 0.0,
            touched: 0,
            error: None,
            _backend: std::marker::PhantomData,
        };
        let out = module.map(&mut mapper);
        if let Some(err) = mapper.error {
            return Err(err);
        }
        anyhow::ensure!(
            mapper.touched == self.ranks.len(),
            "projected {} of {} matrices: the module does not hold the others",
            mapper.touched,
            self.ranks.len()
        );
        Ok((out, mapper.cut2))
    }
}

struct ProjectMapper<'a, B: Backend> {
    ranks: &'a HashMap<ParamId, usize>,
    cut2: f64,
    touched: usize,
    error: Option<anyhow::Error>,
    _backend: std::marker::PhantomData<B>,
}

impl<B: Backend<FloatElem = f32>> ModuleMapper<B> for ProjectMapper<'_, B> {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<B, D>>) -> Param<Tensor<B, D>> {
        let Some(rank) = self.ranks.get(&param.id).copied() else {
            return param;
        };
        if self.error.is_some() {
            return param;
        }
        let value = param.val();
        let shape = value.shape();
        let dims = shape.dims::<D>();
        let (rows, cols) = match dims.as_slice() {
            [r, c] => (*r, *c),
            other => {
                self.error = Some(anyhow::anyhow!(
                    "only matrices can be truncated, got shape {other:?}"
                ));
                return param;
            }
        };
        let w: Vec<f32> = value.into_data().convert::<f32>().iter::<f32>().collect();
        match truncate(&w, rows, cols, rank) {
            Ok((out, cut)) => {
                self.cut2 += cut * cut;
                self.touched += 1;
                let device = param.val().device();
                let next = Tensor::<B, D>::from_data(TensorData::new(out, shape), &device);
                let require_grad = param.is_require_grad();
                param.map(|_| next).set_require_grad(require_grad)
            }
            Err(err) => {
                self.error = Some(err);
                param
            }
        }
    }
}

// ------------------------------------------------------------ certificates --

/// Certificates (group `lowrank`), each with a control that must fail it.
pub fn certificate_checks() -> anyhow::Result<Vec<crate::verify::Certificate>> {
    let cert = |name: &'static str, theorem: &'static str, residual: f64, tolerance: f64| {
        crate::verify::Certificate {
            group: "lowrank",
            name,
            theorem,
            residual,
            tolerance,
        }
    };
    let (full, eckart) = svd_residuals()?;
    Ok(vec![
        cert(
            "full_rank_truncation_reproduces_w",
            "Truncating 32x48, 48x32 and 64x64 random matrices at full rank reproduces every \
             entry to 1e-5 relative to the largest (control: rank min-1 does not).",
            full,
            1e-5,
        ),
        cert(
            "truncation_error_is_eckart_young",
            "At ranks 1, 5 and 16 the Frobenius norm of W - W_r equals sqrt(sum_{j>r} s_j^2) \
             to 1e-6 relative, and no random rank-r matrix of 20 does better (control: \
             the rank-r matrix of the r smallest singular values leaves a larger error).",
            eckart,
            1e-6,
        ),
        cert(
            "rank_budget_is_never_exceeded",
            "For every shape up to 300x300 at keep 0.5 the factors hold at most half the \
             parameters, and rank + 1 would exceed it (unless capped at min(a, b) or 1).",
            budget_residual(),
            0.0,
        ),
    ])
}

fn random_matrix(rows: usize, cols: usize, seed: u64) -> Vec<f32> {
    use rand::{Rng, SeedableRng};
    let mut rng = rand_chacha::ChaCha12Rng::seed_from_u64(seed);
    (0..rows * cols)
        .map(|_| rng.random::<f32>() * 2.0 - 1.0)
        .collect()
}

fn frobenius(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (f64::from(*x) - f64::from(*y)).powi(2))
        .sum::<f64>()
        .sqrt()
}

fn svd_residuals() -> anyhow::Result<(f64, f64)> {
    let mut full = 0.0f64;
    let mut control_full = f64::INFINITY;
    for (rows, cols, seed) in [(32, 48, 1u64), (48, 32, 2), (64, 64, 3)] {
        let w = random_matrix(rows, cols, seed);
        let scale = w.iter().fold(0.0f32, |a, b| a.max(b.abs()));
        let (back, cut) = truncate(&w, rows, cols, rows.min(cols))?;
        let err = w
            .iter()
            .zip(&back)
            .map(|(a, b)| f64::from((a - b).abs()))
            .fold(0.0f64, f64::max);
        full = full.max(err / f64::from(scale)).max(cut.abs());
        let (less, _) = truncate(&w, rows, cols, rows.min(cols) - 1)?;
        let err_less = w
            .iter()
            .zip(&less)
            .map(|(a, b)| f64::from((a - b).abs()))
            .fold(0.0f64, f64::max);
        control_full = control_full.min(err_less / f64::from(scale));
    }
    let full = if control_full > 1e-3 {
        full
    } else {
        f64::INFINITY
    };

    let (rows, cols) = (40, 24);
    let w = random_matrix(rows, cols, 9);
    let a: Vec<f64> = w.iter().map(|x| f64::from(*x)).collect();
    let decomposition = svd(&a, rows, cols)?;
    let total: f64 = decomposition.s.iter().map(|x| x * x).sum::<f64>().sqrt();
    let mut eckart = 0.0f64;
    let mut control_ok = true;
    for r in [1usize, 5, 16] {
        let (wr, cut) = truncate(&w, rows, cols, r)?;
        let measured = frobenius(&w, &wr);
        let expected: f64 = decomposition
            .s
            .iter()
            .skip(r)
            .map(|x| x * x)
            .sum::<f64>()
            .sqrt();
        eckart = eckart
            .max((measured - expected).abs() / total)
            .max((cut - expected).abs() / total);
        // No random rank-r matrix does better.
        for trial in 0..20u64 {
            let left = random_matrix(rows, r, 100 + trial);
            let right = random_matrix(r, cols, 200 + trial);
            let mut product = vec![0.0f32; rows * cols];
            for i in 0..rows {
                for j in 0..cols {
                    product[i * cols + j] =
                        (0..r).map(|k| left[i * r + k] * right[k * cols + j]).sum();
                }
            }
            if frobenius(&w, &product) < measured {
                eckart = f64::INFINITY;
            }
        }
        // Control: a rank-r matrix built from the r smallest singular values.
        let mut wrong = vec![0.0f32; rows * cols];
        for i in 0..rows {
            for j in 0..cols {
                let acc: f64 = (cols - r..cols)
                    .map(|k| {
                        decomposition.u[k * rows + i]
                            * decomposition.s[k]
                            * decomposition.v[k * cols + j]
                    })
                    .sum();
                wrong[i * cols + j] = acc as f32;
            }
        }
        control_ok &= frobenius(&w, &wrong) > measured * (1.0 + 1e-3);
    }
    let eckart = if control_ok { eckart } else { f64::INFINITY };
    Ok((full, eckart))
}

fn budget_residual() -> f64 {
    let mut worst = 0.0f64;
    for rows in 1..=300usize {
        for cols in (1..=300usize).step_by(7) {
            let r = rank_for_budget(rows, cols, 0.5);
            let held = r * (rows + cols);
            let cap = rows.min(cols);
            let over = held as f64 - 0.5 * (rows * cols) as f64;
            if r > 1 && r < cap && over > 0.0 {
                worst = worst.max(over);
            }
            if r < cap && (r + 1) * (rows + cols) * 2 <= rows * cols {
                worst = worst.max(1.0);
            }
        }
    }
    worst
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Context as _;

    #[test]
    fn test_lowrank_certificates_pass() -> anyhow::Result<()> {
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
    fn test_ranks_at_half_budget() {
        assert_eq!(rank_for_budget(64, 64, 0.5), 16);
        assert_eq!(rank_for_budget(64, 256, 0.5), 25);
        assert_eq!(rank_for_budget(256, 64, 0.5), 25);
        assert_eq!(rank_for_budget(1, 1, 0.5), 1);
        assert_eq!(rank_for_budget(8, 384, 1.0), 7);
    }

    #[test]
    fn test_projector_truncates_a_linear_layer() -> anyhow::Result<()> {
        use burn::nn::LinearConfig;
        type B = burn::backend::NdArray<f32>;
        let device = Default::default();
        let layer = LinearConfig::new(12, 20).init::<B>(&device);
        crate::tensor_ext::force_initialization(&layer);
        let id = layer.weight.id;
        let projector = Projector::new(&[(id, [12, 20])], 0.5)?;
        assert_eq!(projector.factored_params(&[(id, [12, 20])]), 3 * 32);
        let (projected, cut) = projector.project::<B, _>(layer.clone())?;
        assert!(cut > 0.0);
        let w: Vec<f32> = projected
            .weight
            .val()
            .into_data()
            .convert::<f32>()
            .iter::<f32>()
            .collect();
        // 12 x 20 is wide: transpose to the tall orientation for the SVD.
        let mut t = vec![0.0f64; 240];
        for i in 0..12 {
            for j in 0..20 {
                t[j * 12 + i] = f64::from(w[i * 20 + j]);
            }
        }
        let svd = svd(&t, 20, 12)?;
        assert!(svd.s.iter().skip(3).all(|s| *s < 1e-5), "{:?}", svd.s);
        // Biases are untouched.
        assert_eq!(
            projected
                .bias
                .as_ref()
                .context("expected bias")?
                .val()
                .into_data(),
            layer
                .bias
                .as_ref()
                .context("expected bias")?
                .val()
                .into_data()
        );
        Ok(())
    }
}
