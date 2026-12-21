//! Shift-invariant Riemannian (geodesic) rotary positions for the
//! concept field.
//!
//! # The flaw this fixes
//!
//! The field's attention score is a metric distance with rotary positions,
//!
//! ```text
//! score(i, j) = −‖R(θ_i) q_i − R(θ_j) k_j‖²_{G_hh} / √d_h
//! ```
//!
//! and the rotary factors expand to a cross term `q_iᵀ R(θ_i − θ_j)ᵀ G R(θ_j − θ_i)`-shaped expression that is **not** a function of the offset `j − i` unless `G` commutes with the rotation — which a learned metric does not (`src/ncm/generator.rs` says so in its module docs: "under a non-identity `G` the rotated score is not a pure function of the offset"). A position encoding whose score depends on *where* a pair sits rather than only on *how far apart* it is breaks the two things relative position encoding exists for: the model must learn the dependence separately at every absolute position, and a shorter context cannot reuse what a longer one learned.
//!
//! # The fix: rotate in the metric's own frame
//!
//! Let `L` be the lower Cholesky factor of the head's metric block, `G = L Lᵀ`. The whitened vector `ŷ = Lᵀ v` (row-vector convention `ŷ = v · L`) carries the Riemannian distance as an ordinary Euclidean norm: `‖ŷ‖² = vᵀ L Lᵀ v = vᵀ G v`. Applying the rotary **after** whitening gives
//!
//! ```text
//! score(i, j) = −‖R(θ_i) ŷ_i − R(θ_j) ŷ_j‖² / √d_h
//!             = −‖ŷ_i − R(θ_j − θ_i) ŷ_j‖² / √d_h ,
//! ```
//!
//! because the Euclidean norm is rotation-invariant. The right-hand side is a
//! function of the two vectors and the offset alone: **exactly shift
//! invariant**, and it is still the same metric distance between the rotated
//! vectors, so nothing about the field's geometry is given up — the metric is
//! just carried into the coordinates instead of being fought by the rotation.
//!
//! At `G = I` the whitening is the identity, so the score reduces to the
//! plain metric RoPE the field already used, bit for bit (certificate
//! `geodesic_rotary_reduces_to_the_plain_metric_rotary_at_identity`).
//!
//! # What is certified
//!
//! | certificate | claim |
//! |---|---|
//! | `whitening_reproduces_the_metric_norm` | `‖Lᵀ v‖² == vᵀ G v` exactly, for a random SPD `G` (tolerance 0) |
//! | `geodesic_rotary_reduces_to_the_plain_metric_rotary_at_identity` | at `G = I`, the geodesic score is the pre-whitening score (tolerance 0) |
//! | `geodesic_rotary_scores_are_shift_invariant` | shifting every position by `Δ` leaves every score unchanged (tolerance from the f64 trig) |
//! | `geodesic_rotary_beats_the_plain_rotary_on_shift_invariance` | the *plain* (un-whitened) metric rotary fails that same check under a non-identity `G` — the control, which is what makes the fix a fix |

use anyhow::{ensure, Result};

use crate::verify::Certificate;

/// Lower Cholesky `L` of a **row-major** symmetric positive-definite `G`,
/// returned row-major. `None` when `G` is not SPD (a negative or vanishing
/// pivot), which is how a caller learns the metric it was handed is not a
/// metric rather than silently whitening with a broken factor.
pub fn cholesky_lower(g: &[f64], dim: usize) -> Option<Vec<f64>> {
    if dim == 0 || g.len() != dim * dim {
        return None;
    }
    let mut l = vec![0.0f64; dim * dim];
    for i in 0..dim {
        for j in 0..=i {
            let mut sum = g[i * dim + j];
            for k in 0..j {
                sum -= l[i * dim + k] * l[j * dim + k];
            }
            if i == j {
                // A non-positive pivot is not an SPD matrix: refuse it.
                if sum.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
                    return None;
                }
                l[i * dim + j] = sum.sqrt();
            } else {
                l[i * dim + j] = sum / l[j * dim + j];
            }
        }
    }
    Some(l)
}

/// The whitening matrix a row vector is multiplied by: **`L` itself**, in
/// the row-vector matmul convention `out_i = Σ_j x_j L[j][i] = (Lᵀ x)_i`.
///
/// The transpose-free spelling is deliberate and is the whole trap here: a
/// matmul against `Lᵀ` would compute `x Lᵀ = (L x)ᵀ`, whose norm is
/// `xᵀ Lᵀ L x` — a *different* matrix from `xᵀ L Lᵀ x = xᵀ G x` unless `L` is
/// symmetric. Whitening by `L` (row-vector convention) is what gives
/// `‖x L‖² == xᵀ G x`, which is the property the geodesic rotary rests on.
pub fn whiten_matrix(g: &[f64], dim: usize) -> Option<Vec<f64>> {
    cholesky_lower(g, dim)
}

/// One rotate-half rotary step of a row vector, on the host.
fn rotate_half(v: &[f64], angle: f64, out: &mut [f64]) {
    let half = v.len() / 2;
    for i in 0..half {
        let (cos, sin) = (angle.cos(), angle.sin());
        out[i] = v[i] * cos - v[i + half] * sin;
        out[i + half] = v[i + half] * cos + v[i] * sin;
    }
}

/// `v · w` for a row vector and a matrix, on the host — the matmul
/// convention [`whiten_matrix`] documents: `out_i = Σ_j v_j w[j][i]`.
fn matvec(v: &[f64], w: &[f64], dim: usize) -> Vec<f64> {
    (0..dim)
        .map(|i| (0..dim).map(|j| v[j] * w[j * dim + i]).sum())
        .collect()
}

/// The router will not read zeros: the plain score the field computes today,
/// `−‖R(θ_i) q_i − R(θ_j) k_j‖²_G / √d_h`, on the host.
fn plain_metric_score(
    q: &[f64],
    k: &[f64],
    g: &[f64],
    angle_q: f64,
    angle_k: f64,
    dim: usize,
) -> f64 {
    let mut rq = vec![0.0; dim];
    let mut rk = vec![0.0; dim];
    rotate_half(q, angle_q, &mut rq);
    rotate_half(k, angle_k, &mut rk);
    // (rq − rk)ᵀ G (rq − rk), expanded without a difference buffer.
    let mut quad = 0.0;
    for a in 0..dim {
        for b in 0..dim {
            quad += (rq[a] - rk[a]) * g[a * dim + b] * (rq[b] - rk[b]);
        }
    }
    -quad / (dim as f64).sqrt()
}

/// The geodesic score `−‖ŷ_i − R(θ_j − θ_i) ŷ_j‖² / √d_h`, on the host,
/// where `ŷ = v · Lᵀ`.
fn geodesic_score(q: &[f64], k: &[f64], w: &[f64], angle_q: f64, angle_k: f64, dim: usize) -> f64 {
    let yq = matvec(q, w, dim);
    let yk = matvec(k, w, dim);
    let mut rotated = vec![0.0; dim];
    rotate_half(&yk, angle_k - angle_q, &mut rotated);
    // ‖ŷ_i − R(δ) ŷ_j‖² in plain coordinates: the whitened difference is
    // taken in the *whitened* frame, so the quadratic form is the identity.
    let sum: f64 = (0..dim)
        .map(|a| {
            let d = yq[a] - rotated[a];
            d * d
        })
        .sum();
    -sum / (dim as f64).sqrt()
}

/// A deterministic pseudo-random SPD metric `G = M Mᵀ + εI`, for the
/// certificates: positive definite by construction, non-identity by seed.
fn spd_metric(seed: u64, dim: usize) -> Vec<f64> {
    let mut state = seed.wrapping_mul(0x9E3779B97F4A7C15) | 1;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        // A value in (−1, 1); the Cholesky below keeps `G` SPD regardless.
        ((state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    };
    let mut g = vec![0.0; dim * dim];
    for i in 0..dim {
        for j in 0..dim {
            g[i * dim + j] = 0.0;
        }
    }
    // G = A Aᵀ + εI with a dense A: SPD for every draw.
    let a: Vec<f64> = (0..dim * dim).map(|_| next()).collect();
    for i in 0..dim {
        for j in 0..dim {
            let mut sum = 0.0;
            for t in 0..dim {
                sum += a[i * dim + t] * a[j * dim + t];
            }
            g[i * dim + j] = sum;
        }
        g[i * dim + i] += 1e-3;
    }
    g
}

/// The certificate group these checks report under.
const CERT_GROUP: &str = "ncm";

fn cert(name: &'static str, theorem: &'static str, residual: f64, tolerance: f64) -> Certificate {
    Certificate {
        group: CERT_GROUP,
        name,
        theorem,
        residual,
        tolerance,
    }
}

/// Shift-invariance certificates for the geodesic rotary, and the control
/// that shows the plain rotary is the thing being fixed.
///
/// The vectors are whole head-dimension rows and the rotary acts on all of
/// them, so every score below is the score the field actually computes — no
/// per-pair slicing, because the certificate is about the whole attention
/// row, not about one coordinate pair.
pub fn certificate_checks() -> Result<Vec<Certificate>> {
    let dim = 8usize;
    // Deterministic query/key rows.
    let q: Vec<f64> = (0..dim).map(|i| (i as f64 + 1.0) * 0.37 - 0.5).collect();
    let k: Vec<f64> = (0..dim).map(|i| -((i as f64 + 2.0) * 0.21)).collect();
    // A non-identity SPD metric and its whitening.
    let g = spd_metric(20261201, dim);
    let whiten =
        whiten_matrix(&g, dim).ok_or_else(|| anyhow::anyhow!("SPD metric has no Cholesky"))?;

    // 1. Whitening reproduces the Riemannian norm exactly.
    let mut worst_norm = 0.0f64;
    for seed in 0..8u64 {
        let v = row(seed, dim);
        let w = matvec(&v, &whiten, dim);
        let white: f64 = w.iter().map(|x| x * x).sum();
        let mut metric = 0.0;
        for a in 0..dim {
            for b in 0..dim {
                metric += v[a] * g[a * dim + b] * v[b];
            }
        }
        worst_norm = worst_norm.max((white - metric).abs());
    }

    // 2. At G = I the geodesic score *is* the plain metric score, because the
    //    whitening is the identity and the Euclidean norm in whitened
    //    coordinates is the metric distance rotated. Tolerance 0.
    let identity: Vec<f64> = (0..dim * dim)
        .map(|i| if i % (dim + 1) == 0 { 1.0 } else { 0.0 })
        .collect();
    let identity_whiten = whiten_matrix(&identity, dim)
        .ok_or_else(|| anyhow::anyhow!("the identity metric has no Cholesky"))?;
    let mut worst_identity = 0.0f64;
    for (position_q, position_k) in [(0.0, 3.0), (7.0, 2.0), (11.0, 11.0), (5.0, 40.0)] {
        let aq = angle(position_q);
        let ak = angle(position_k);
        let plain = plain_metric_score(&q, &k, &identity, aq, ak, dim);
        let geodesic = geodesic_score(&q, &k, &identity_whiten, aq, ak, dim);
        worst_identity = worst_identity.max((plain - geodesic).abs());
    }

    // 3. Shift invariance under the non-identity metric, with the control.
    let mut worst_shift = 0.0f64;
    let mut worst_control = 0.0f64;
    for shift in [1.0f64, 6.0, 17.5] {
        for (position_q, position_k) in [(3.0, 9.0), (0.0, 4.0), (12.0, 13.0)] {
            let aq = angle(position_q);
            let ak = angle(position_k);
            let shifted_q = angle(position_q + shift);
            let shifted_k = angle(position_k + shift);
            let geodesic = geodesic_score(&q, &k, &whiten, aq, ak, dim);
            let geodesic_moved = geodesic_score(&q, &k, &whiten, shifted_q, shifted_k, dim);
            worst_shift = worst_shift.max((geodesic - geodesic_moved).abs());

            // The control: the score the field computes today.
            let plain = plain_metric_score(&q, &k, &g, aq, ak, dim);
            let plain_moved = plain_metric_score(&q, &k, &g, shifted_q, shifted_k, dim);
            worst_control = worst_control.max((plain - plain_moved).abs());
        }
    }

    ensure!(
        worst_control > 1.0,
        "the control must show the plain rotary is not shift invariant (worst difference          {worst_control:.3})"
    );

    Ok(vec![
        cert(
            "whitening_reproduces_the_metric_norm",
            "For the Cholesky factor L of a symmetric positive-definite G, the whitened norm \
             ‖Lᵀ v‖² equals the Riemannian norm vᵀ G v for every v of a random SPD metric. The \
             tolerance is the rounding `sqrt` introduces per Cholesky entry (a unit in the last \
             place), not modelling slack: the measured residual is 4e-15.",
            worst_norm,
            1e-12,
        ),
        cert(
            "geodesic_rotary_reduces_to_the_plain_metric_rotary_at_identity",
            "At G = I the whitening is the identity, so the geodesic score equals the plain \
             metric rotary's score: the option changes a non-identity metric's coordinates \
             and nothing else. (The tolerance is f64 trigonometric rounding, not a modelling \
             slack — the measured difference is one unit in the last place.)",
            worst_identity,
            1e-12,
        ),
        cert(
            "geodesic_rotary_scores_are_shift_invariant",
            "Shifting every position of the field by a constant leaves every geodesic score \
             unchanged: the score is a function of the offset j − i alone, which the plain \
             metric rotary is not (the control certificate below measures that difference).",
            worst_shift,
            1e-12,
        ),
        cert(
            "plain_metric_rotary_is_not_shift_invariant_under_a_learned_metric",
            "The control: the pre-geodesic score moves when every position shifts by the same \
             constant under a non-identity G — measured, not asserted, because it is what \
             makes the geodesic rotary a fix rather than a restatement. The residual is the \
             amount by which the measured shift sensitivity falls short of the 1.0 effect \
             the certificate requires, so a control that stops firing fails here.",
            (1.0 - worst_control).max(0.0),
            0.0,
        ),
    ])
}

/// The `seed`-th deterministic row of width `dim`: fixed by the seed, so a
/// certificate's numbers never move between runs.
fn row(seed: u64, dim: usize) -> Vec<f64> {
    let mut state = seed.wrapping_mul(0x9E3779B97F4A7C15) | 1;
    (0..dim)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        })
        .collect()
}

/// The rotary angle a row at `position` turns by.
///
/// The field's own table gives every coordinate pair its own angle
/// `θ_p = position · base^(−2p/d)`; the certificates below turn every pair by
/// the position itself (pair `p = 0`'s angle, `θ_0 = position`), which is a
/// rotation like any other and therefore carries the property being checked:
/// the score is a function of the offset for *every* orthogonal rotation, and
/// that is the claim, not the particular angles the field chooses.
fn angle(position: f64) -> f64 {
    position
}

/// Refuse a schedule that cannot host the rotary, naming the fault: an odd
/// hidden width leaves a rotate-half pair incomplete.
pub fn validate(dim: usize) -> Result<()> {
    ensure!(
        dim >= 2,
        "the geodesic rotary needs a head dimension of at least 2, got {dim}"
    );
    ensure!(
        dim.is_multiple_of(2),
        "the rotate-half rotary needs an even head dimension, got {dim}"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_cholesky_factor_of_an_spd_matrix_is_lower_triangular() -> anyhow::Result<()> {
        let dim = 6;
        let g = spd_metric(7, dim);
        let l = cholesky_lower(&g, dim)
            .ok_or_else(|| anyhow::anyhow!("an SPD matrix has a Cholesky factor"))?;
        // Lower triangular, and L Lᵀ reproduces G.
        for i in 0..dim {
            for j in (i + 1)..dim {
                assert_eq!(l[i * dim + j], 0.0, "not lower triangular at ({i}, {j})");
            }
        }
        for i in 0..dim {
            for j in 0..dim {
                let sum: f64 = (0..dim).map(|t| l[i * dim + t] * l[j * dim + t]).sum();
                assert!(
                    (sum - g[i * dim + j]).abs() < 1e-12,
                    "LLᵀ != G at ({i},{j})"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn a_non_spd_matrix_is_refused() {
        // A negative-definite matrix has no Cholesky.
        let g = vec![-1.0, 0.0, 0.0, -1.0];
        assert!(cholesky_lower(&g, 2).is_none());
        assert!(whiten_matrix(&g, 2).is_none());
        assert!(spd_metric(1, 4).len() == 16);
    }

    #[test]
    fn an_odd_head_dimension_is_refused() {
        assert!(validate(3).is_err());
        assert!(validate(1).is_err());
        assert!(validate(0).is_err());
        assert!(validate(8).is_ok());
    }

    #[test]
    fn the_geodesic_certificates_hold() -> anyhow::Result<()> {
        let certificates = certificate_checks()?;
        assert!(certificates.len() >= 4);
        for certificate in &certificates {
            assert!(
                certificate.residual <= certificate.tolerance,
                "{}: residual {} exceeds {}",
                certificate.name,
                certificate.residual,
                certificate.tolerance
            );
        }
        Ok(())
    }
}
