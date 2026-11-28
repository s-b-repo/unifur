//! Exact and score-interval statistics for science comparisons.
//!
//! Everything here is a closed-form function of integer counts, so the
//! reports that use it can be recomputed by hand from their own per-case
//! records.

/// Two-sided 95% standard-normal quantile.
pub const Z95: f64 = 1.959_963_984_540_054;

/// Wilson score interval for `k` successes out of `n` at 95%. An empty
/// sample returns the uninformative interval `(0, 1)`.
pub fn wilson(k: usize, n: usize) -> (f64, f64) {
    if n == 0 {
        return (0.0, 1.0);
    }
    let n_f = n as f64; // audit-allow: a case count, far below 2^52
    let p = k as f64 / n_f; // audit-allow: a case count, far below 2^52
    let z2 = Z95 * Z95;
    let denom = 1.0 + z2 / n_f;
    let centre = (p + z2 / (2.0 * n_f)) / denom;
    let half = Z95 * (p * (1.0 - p) / n_f + z2 / (4.0 * n_f * n_f)).sqrt() / denom;
    ((centre - half).max(0.0), (centre + half).min(1.0))
}

/// Natural log of the binomial coefficients `C(n, 0..=k)`.
fn ln_binomials(n: usize, k: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(k + 1);
    let mut ln_c = 0.0_f64;
    for i in 0..=k.min(n) {
        if i > 0 {
            ln_c += ((n - i + 1) as f64).ln() - (i as f64).ln(); // audit-allow: counts below 2^52
        }
        out.push(ln_c);
    }
    out
}

/// Sum of `exp(terms)` without overflow or premature underflow.
fn log_sum_exp(terms: &[f64]) -> f64 {
    let max = terms.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !max.is_finite() {
        return max;
    }
    max + terms.iter().map(|t| (t - max).exp()).sum::<f64>().ln()
}

/// Lower binomial(n, 1/2) tail `P(X <= k)`.
pub fn binomial_half_lower_tail(n: usize, k: usize) -> f64 {
    if k >= n {
        return 1.0;
    }
    let ln_half = -std::f64::consts::LN_2 * n as f64; // audit-allow: a case count
    let terms: Vec<f64> = ln_binomials(n, k)
        .into_iter()
        .map(|ln_c| ln_c + ln_half)
        .collect();
    log_sum_exp(&terms).exp().min(1.0)
}

/// Exact two-sided McNemar p-value from the discordant counts: twice the
/// smaller binomial(gains + losses, 1/2) tail, capped at one.
pub fn mcnemar_exact(gains: usize, losses: usize) -> f64 {
    let n = gains + losses;
    if n == 0 {
        return 1.0;
    }
    (2.0 * binomial_half_lower_tail(n, gains.min(losses))).min(1.0)
}

/// Paired outcome table of a challenger against an incumbent on the same
/// cases.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct PairedCounts {
    /// Both arms correct.
    pub both: usize,
    /// Challenger correct, incumbent not.
    pub gains: usize,
    /// Incumbent correct, challenger not.
    pub losses: usize,
    /// Neither arm correct.
    pub neither: usize,
}

impl PairedCounts {
    /// Tally one paired case.
    pub fn record(&mut self, challenger: bool, incumbent: bool) {
        match (challenger, incumbent) {
            (true, true) => self.both += 1,
            (true, false) => self.gains += 1,
            (false, true) => self.losses += 1,
            (false, false) => self.neither += 1,
        }
    }

    /// Number of paired cases.
    pub fn total(&self) -> usize {
        self.both + self.gains + self.losses + self.neither
    }

    /// Challenger minus incumbent accuracy.
    pub fn difference(&self) -> f64 {
        let n = self.total();
        if n == 0 {
            return 0.0;
        }
        (self.gains as f64 - self.losses as f64) / n as f64 // audit-allow: counts below 2^52
    }
}

/// Wald 95% interval for the paired difference in accuracy, matching the
/// Python science report.
pub fn wald_paired(counts: PairedCounts) -> (f64, f64) {
    let n = counts.total();
    if n == 0 {
        return (-1.0, 1.0);
    }
    let n_f = n as f64; // audit-allow: a case count
    let b = counts.gains as f64; // audit-allow: a case count
    let c = counts.losses as f64; // audit-allow: a case count
    let diff = (b - c) / n_f;
    let se = (b + c - (b - c) * (b - c) / n_f).max(0.0).sqrt() / n_f;
    (diff - Z95 * se, diff + Z95 * se)
}

/// Newcombe's hybrid score interval (method 10, no continuity correction)
/// for the difference of two paired proportions at 95%. Better coverage
/// than Wald at the small, discordance-dominated sample sizes of the
/// science splits.
pub fn newcombe_paired(counts: PairedCounts) -> (f64, f64) {
    let n = counts.total();
    if n == 0 {
        return (-1.0, 1.0);
    }
    let [a, b, c, d] = [counts.both, counts.gains, counts.losses, counts.neither].map(|v| v as f64); // audit-allow: case counts
    let n_f = n as f64; // audit-allow: a case count
    let p1 = (a + b) / n_f;
    let p2 = (a + c) / n_f;
    let (l1, u1) = wilson(counts.both + counts.gains, n);
    let (l2, u2) = wilson(counts.both + counts.losses, n);
    let denominator = ((a + b) * (c + d) * (a + c) * (b + d)).sqrt();
    let phi = if denominator > 0.0 {
        (a * d - b * c) / denominator
    } else {
        0.0
    };
    let theta = p1 - p2;
    let delta =
        ((p1 - l1).powi(2) - 2.0 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2).powi(2)).max(0.0);
    let epsilon =
        ((u1 - p1).powi(2) - 2.0 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2).powi(2)).max(0.0);
    (
        (theta - delta.sqrt()).max(-1.0),
        (theta + epsilon.sqrt()).min(1.0),
    )
}

/// Natural log of the gamma function (Lanczos, g = 7), for `x > 0`.
pub fn ln_gamma(x: f64) -> f64 {
    const COEFFICIENTS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        // Reflection keeps the series in its accurate range.
        let pi = std::f64::consts::PI;
        return (pi / (pi * x).sin()).ln() - ln_gamma(1.0 - x);
    }
    let x = x - 1.0;
    let mut sum = 0.0;
    for (i, c) in COEFFICIENTS.iter().enumerate().rev() {
        sum += if i == 0 { *c } else { c / (x + i as f64) }; // audit-allow: i < 9
    }
    let t = x + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + sum.ln()
}

/// Regularized upper incomplete gamma `Q(s, x)`.
pub fn gamma_q(s: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 1.0;
    }
    let log_prefix = -x + s * x.ln() - ln_gamma(s);
    if x < s + 1.0 {
        let mut term = 1.0 / s;
        let mut sum = term;
        let mut denom = s;
        for _ in 0..10_000 {
            denom += 1.0;
            term *= x / denom;
            sum += term;
            if term.abs() < sum.abs() * 1e-16 {
                break;
            }
        }
        (1.0 - sum * log_prefix.exp()).clamp(0.0, 1.0)
    } else {
        let tiny = 1e-300;
        let mut b = x + 1.0 - s;
        let mut c = 1.0 / tiny;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..10_000 {
            let i = f64::from(i);
            let an = -i * (i - s);
            b += 2.0;
            d = an * d + b;
            if d.abs() < tiny {
                d = tiny;
            }
            c = b + an / c;
            if c.abs() < tiny {
                c = tiny;
            }
            d = 1.0 / d;
            let delta = d * c;
            h *= delta;
            if (delta - 1.0).abs() < 1e-16 {
                break;
            }
        }
        (log_prefix.exp() * h).clamp(0.0, 1.0)
    }
}

/// Pearson chi-square statistic and upper-tail p-value of observed counts
/// against expected counts. Cells with zero expectation must be empty and
/// are dropped; degrees of freedom are the remaining cells minus one.
pub fn chi_square(observed: &[f64], expected: &[f64]) -> (f64, f64) {
    let mut statistic = 0.0;
    let mut cells = 0_u32;
    for (&o, &e) in observed.iter().zip(expected) {
        if e > 0.0 {
            statistic += (o - e) * (o - e) / e;
            cells += 1;
        }
    }
    if cells < 2 {
        return (0.0, 1.0);
    }
    let df = f64::from(cells - 1);
    (statistic, gamma_q(df / 2.0, statistic / 2.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    #[test]
    fn mcnemar_matches_hand_computed_tails() {
        // b = 1, c = 6: (C(7,0) + C(7,1)) / 2^7 = 8/128, doubled.
        assert!(close(mcnemar_exact(1, 6), 0.125, 1e-15));
        assert!(close(mcnemar_exact(6, 1), 0.125, 1e-15));
        // b = 0, c = 5: 2 / 2^5.
        assert!(close(mcnemar_exact(0, 5), 0.0625, 1e-15));
        // Balanced discordance caps at one.
        assert!(close(mcnemar_exact(5, 5), 1.0, 0.0));
        assert!(close(mcnemar_exact(0, 0), 1.0, 0.0));
        // imp.md A16: archived v2 held-out 16 improvements, 10 regressions.
        // Sum_{i<=10} C(26, i) / 2^26 = 10_970_272 / 67_108_864, doubled.
        let hand = 2.0 * 10_970_272.0 / 67_108_864.0;
        assert!(close(mcnemar_exact(16, 10), hand, 1e-12));
        assert!(close(mcnemar_exact(16, 10), 0.327, 5e-4));
    }

    #[test]
    fn mcnemar_survives_large_counts() {
        let p = mcnemar_exact(600, 400);
        assert!(p > 0.0 && p < 1e-9);
        assert!(close(mcnemar_exact(5000, 5000), 1.0, 1e-9));
    }

    #[test]
    fn wilson_matches_the_closed_form() {
        // k = 16, n = 48 (archived v2 dev): computed from the formula by hand.
        let (lo, hi) = wilson(16, 48);
        assert!(close(lo, 0.216_767_806_948_185_7, 1e-12), "{lo}");
        assert!(close(hi, 0.474_598_902_940_520_1, 1e-12), "{hi}");
        assert_eq!(wilson(0, 0), (0.0, 1.0));
        let (lo, hi) = wilson(0, 10);
        assert!(close(lo, 0.0, 0.0) && hi > 0.25 && hi < 0.31);
    }

    #[test]
    fn paired_intervals_bracket_the_difference() {
        let counts = PairedCounts {
            both: 27,
            gains: 16,
            losses: 10,
            neither: 69,
        };
        assert_eq!(counts.total(), 122);
        let diff = counts.difference();
        assert!(close(diff, 6.0 / 122.0, 1e-15));
        let (lo, hi) = newcombe_paired(counts);
        assert!(lo < diff && diff < hi && lo < 0.0, "{lo} {hi}");
        let (wlo, whi) = wald_paired(counts);
        assert!(wlo < diff && diff < whi);
        // Symmetric table gives an interval symmetric around zero.
        let sym = PairedCounts {
            both: 10,
            gains: 4,
            losses: 4,
            neither: 10,
        };
        let (lo, hi) = newcombe_paired(sym);
        assert!(close(lo, -hi, 1e-12) && hi > 0.0);
    }

    #[test]
    fn chi_square_matches_known_quantiles() {
        // Two degrees of freedom: Q(1, x/2) = exp(-x/2).
        let (_, p) = chi_square(&[10.0, 0.0, 2.0], &[4.0, 4.0, 4.0]);
        let statistic = 36.0 / 4.0 + 16.0 / 4.0 + 4.0 / 4.0;
        assert!(close(p, (-statistic / 2.0_f64).exp(), 1e-12));
        // Critical values at 5%.
        assert!(close(gamma_q(0.5, 3.841_458_820_694_124 / 2.0), 0.05, 1e-9));
        assert!(close(gamma_q(1.5, 7.814_727_903_251_178 / 2.0), 0.05, 1e-9));
        assert!(close(ln_gamma(5.0), 24.0_f64.ln(), 1e-12));
    }
}
