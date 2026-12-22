//! Step-time statistics: what a run's per-update cost actually was.
//!
//! A run record used to carry a mean and a max over the first 2,000 timed
//! updates, which describes a run's cost badly in both directions: a run that
//! slows down after checkpoint 10 looks healthy, and the one update that
//! stalled on a swap shows up only as a max the mean barely moves. A median
//! and a p95 over *every* timed update the process saw separate those two
//! records, and the p95 is what a wall-clock budget should be checked against:
//! a step-time regression shows up in the tail long before it shows up in the
//! mean.
//!
//! The samples are exact rather than a sketch. At one sample per update a
//! 201,016-update run is 1.6 MB of `f64`, and the point of reporting the 95th
//! percentile is that it *is* the 95th percentile. The samples stay in the
//! process and are never written: a run record carries [`StepTimeSummary`], and
//! a resume collects percentiles over its own updates, which is stated rather
//! than papered over.

use serde::{Deserialize, Serialize};

fn check_non_negative_finite(value: f64, label: &str) -> anyhow::Result<()> {
    anyhow::ensure!(
        value.is_finite() && value >= 0.0,
        "a {label} must be a finite non-negative number, got {value}"
    );
    Ok(())
}

fn nearest_rank(samples: &[f64], quantile: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let rank = (quantile.clamp(0.0, 1.0) * sorted.len() as f64).ceil() as usize;
    let index = rank.saturating_sub(1).min(sorted.len() - 1);
    sorted[index]
}

/// Every timed update this process saw, in arrival order, with evaluation and
/// checkpoint wall times tracked separately so periodic eval/checkpoint spikes
/// do not distort step-time percentiles or p95 alerts.
#[derive(Clone, Debug, Default)]
pub struct StepTimes {
    samples: Vec<f64>,
    eval_ms: Vec<f64>,
    ckpt_ms: Vec<f64>,
}

impl StepTimes {
    /// Fold in one update's step time. A non-finite or negative duration is a
    /// broken clock, not a slow step, and is refused rather than folded: a NaN
    /// sample would make every percentile NaN and every later alert silent,
    /// which is the failure this module exists to catch.
    pub fn push(&mut self, secs: f64) -> anyhow::Result<()> {
        check_non_negative_finite(secs, "step time")?;
        self.samples.push(secs);
        Ok(())
    }

    /// Record one evaluation phase duration in milliseconds, separately from
    /// per-step update times.
    pub fn push_eval_ms(&mut self, ms: f64) -> anyhow::Result<()> {
        check_non_negative_finite(ms, "eval_ms duration")?;
        self.eval_ms.push(ms);
        Ok(())
    }

    /// Record one checkpoint write duration in milliseconds, separately from
    /// per-step update times.
    pub fn push_ckpt_ms(&mut self, ms: f64) -> anyhow::Result<()> {
        check_non_negative_finite(ms, "ckpt_ms duration")?;
        self.ckpt_ms.push(ms);
        Ok(())
    }

    /// Record a step whose `total_secs` includes `eval_ms` and `ckpt_ms`,
    /// splitting pure step time into `samples` and positive phase durations
    /// into `eval_ms` / `ckpt_ms` atomically.
    pub fn push_step_with_phases(
        &mut self,
        total_secs: f64,
        eval_ms: f64,
        ckpt_ms: f64,
    ) -> anyhow::Result<()> {
        check_non_negative_finite(total_secs, "step time")?;
        check_non_negative_finite(eval_ms, "eval_ms duration")?;
        check_non_negative_finite(ckpt_ms, "ckpt_ms duration")?;
        let phase_secs = (eval_ms + ckpt_ms) * 1e-3;
        anyhow::ensure!(
            phase_secs <= total_secs + 1e-12,
            "phase durations ({phase_secs} s) exceed total step time ({total_secs} s)"
        );
        self.samples.push((total_secs - phase_secs).max(0.0));
        if eval_ms > 0.0 {
            self.eval_ms.push(eval_ms);
        }
        if ckpt_ms > 0.0 {
            self.ckpt_ms.push(ckpt_ms);
        }
        Ok(())
    }

    /// Timed updates folded in so far.
    pub fn updates(&self) -> usize {
        self.samples.len()
    }

    /// Number of recorded evaluation events.
    pub fn eval_count(&self) -> usize {
        self.eval_ms.len()
    }

    /// Number of recorded checkpoint events.
    pub fn ckpt_count(&self) -> usize {
        self.ckpt_ms.len()
    }

    /// Total evaluation wall time in milliseconds.
    pub fn eval_total_ms(&self) -> f64 {
        self.eval_ms.iter().sum()
    }

    /// Total checkpoint wall time in milliseconds.
    pub fn ckpt_total_ms(&self) -> f64 {
        self.ckpt_ms.iter().sum()
    }

    /// The nearest-rank percentile of the folded step times: the smallest
    /// sample at or above `quantile` of the samples, `0.0` with none.
    pub fn percentile(&self, quantile: f64) -> f64 {
        nearest_rank(&self.samples, quantile)
    }

    /// Nearest-rank percentile of recorded evaluation durations in ms.
    pub fn eval_percentile_ms(&self, quantile: f64) -> f64 {
        nearest_rank(&self.eval_ms, quantile)
    }

    /// Nearest-rank percentile of recorded checkpoint durations in ms.
    pub fn ckpt_percentile_ms(&self, quantile: f64) -> f64 {
        nearest_rank(&self.ckpt_ms, quantile)
    }

    /// The percentiles, mean, max and separated eval/checkpoint phase totals
    /// a run record stores.
    pub fn summary(&self) -> StepTimeSummary {
        let updates = self.samples.len();
        let eval_events = self.eval_ms.len();
        let ckpt_events = self.ckpt_ms.len();
        if updates == 0 && eval_events == 0 && ckpt_events == 0 {
            return StepTimeSummary::default();
        }
        let (mean_secs, p50_secs, p95_secs, max_secs) = if updates == 0 {
            (None, None, None, None)
        } else {
            let sum: f64 = self.samples.iter().sum();
            (
                Some(sum / updates as f64), // audit-allow: update counts are far below 2^53
                Some(self.percentile(0.5)),
                Some(self.percentile(0.95)),
                Some(self.percentile(1.0)),
            )
        };
        StepTimeSummary {
            updates,
            mean_secs,
            p50_secs,
            p95_secs,
            max_secs,
            eval_ms: (eval_events > 0).then(|| self.eval_total_ms()),
            ckpt_ms: (ckpt_events > 0).then(|| self.ckpt_total_ms()),
            eval_p95_ms: (eval_events > 0).then(|| self.eval_percentile_ms(0.95)),
            ckpt_p95_ms: (ckpt_events > 0).then(|| self.ckpt_percentile_ms(0.95)),
            eval_events,
            ckpt_events,
        }
    }

    /// `Some` when the p95 step time exceeds `budget_secs` by more than 10%,
    /// `None` when it does not, when there are no samples, or when the budget
    /// is not a positive number. The 10% band is deliberate: a budget is a
    /// planning number, and an alert that fires on a normal 5% swing trains
    /// its reader to ignore it.
    pub fn alert(&self, budget_secs: f64) -> Option<StepTimeAlert> {
        if self.samples.is_empty() || !(budget_secs.is_finite() && budget_secs > 0.0) {
            return None;
        }
        let p50 = self.percentile(0.5);
        let p95 = self.percentile(0.95);
        (p95 > 1.1 * budget_secs).then_some(StepTimeAlert {
            p50_secs: p50,
            p95_secs: p95,
            budget_secs,
            updates: self.samples.len(),
        })
    }
}

/// What a run record stores about its step times ([`StepTimes::summary`]).
/// Absent in records written before the percentiles existed.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct StepTimeSummary {
    #[serde(default)]
    pub updates: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_secs: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p50_secs: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub p95_secs: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_secs: Option<f64>,
    /// Total evaluation wall time in milliseconds, split out from step times.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eval_ms: Option<f64>,
    /// Total checkpoint wall time in milliseconds, split out from step times.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ckpt_ms: Option<f64>,
    /// Nearest-rank p95 duration of individual evaluation events (ms).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eval_p95_ms: Option<f64>,
    /// Nearest-rank p95 duration of individual checkpoint events (ms).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ckpt_p95_ms: Option<f64>,
    /// Number of recorded evaluation events.
    #[serde(default)]
    pub eval_events: usize,
    /// Number of recorded checkpoint events.
    #[serde(default)]
    pub ckpt_events: usize,
}

/// A run whose p95 step time is over its declared budget: the number a job
/// scheduler needs to decide whether to keep going or re-plan.
#[derive(Clone, Debug, PartialEq)]
pub struct StepTimeAlert {
    pub updates: usize,
    pub p50_secs: f64,
    pub p95_secs: f64,
    pub budget_secs: f64,
}

impl StepTimeAlert {
    /// One line naming both the budget and what was measured.
    pub fn message(&self) -> String {
        format!(
            "step time over budget: p95 {:.3} s and median {:.3} s over {} updates, budget {:.3} s",
            self.p95_secs, self.p50_secs, self.updates, self.budget_secs
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::Result;

    /// A series from values, refusing nothing: these are finite and positive.
    fn series(values: &[f64]) -> Result<StepTimes> {
        let mut times = StepTimes::default();
        for value in values {
            times.push(*value)?;
        }
        Ok(times)
    }

    #[test]
    fn percentiles_are_the_nearest_rank_of_the_samples() -> Result<()> {
        let values: Vec<f64> = (1..=100).map(f64::from).collect();
        let times = series(&values)?;
        assert_eq!(times.updates(), 100);
        assert_eq!(times.percentile(0.5), 50.0);
        assert_eq!(times.percentile(0.95), 95.0);
        assert_eq!(times.percentile(1.0), 100.0);
        let summary = times.summary();
        assert_eq!(summary.updates, 100);
        assert!((summary.mean_secs.unwrap_or(0.0) - 50.5).abs() < 1e-12);
        assert_eq!(summary.p50_secs, Some(50.0));
        assert_eq!(summary.p95_secs, Some(95.0));
        assert_eq!(summary.max_secs, Some(100.0));
        Ok(())
    }

    #[test]
    fn a_broken_clock_is_refused_rather_than_folded() -> Result<()> {
        let mut times = StepTimes::default();
        assert!(times.push(1.0).is_ok());
        for broken in [f64::NAN, -1.0, f64::INFINITY] {
            let refused = times.push(broken);
            assert!(refused.is_err(), "{broken} was folded in");
            assert!(
                format!("{:#}", refused.err().unwrap_or_else(|| anyhow::anyhow!("")))
                    .contains("step time"),
                "the refusal names what was wrong"
            );
        }
        assert_eq!(times.updates(), 1);
        assert_eq!(times.summary().p50_secs, Some(1.0));
        Ok(())
    }

    #[test]
    fn an_alert_fires_on_a_tail_regression_and_stays_quiet_on_a_calm_run() -> Result<()> {
        // Ninety calm updates and ten stalls: the stalls are 10% of the
        // samples, so the nearest-rank p95 (rank ceil(0.95 * 100) = 95) lands
        // inside them while the p50 (rank 50) stays in the calm ones — which is
        // the case a mean and a max miss. A *single* stall in a hundred is
        // below the 95th rank and the p95 would not see it, which is what the
        // percentile's nearest-rank convention means; the check below is that
        // this file's arithmetic agrees with it.
        let mut calm = vec![1.0; 90];
        calm.extend(std::iter::repeat_n(40.0, 10));
        let times = series(&calm)?;
        let alert = times
            .alert(10.0)
            .ok_or_else(|| anyhow::anyhow!("the stall is over budget"))?;
        assert!(alert.p50_secs < 2.0, "{alert:?}");
        assert!(alert.p95_secs >= 40.0, "{alert:?}");
        assert!(
            alert.message().contains("budget 10.000 s"),
            "{}",
            alert.message()
        );
        assert!(series(&vec![1.0; 100])?.alert(10.0).is_none());
        // A 5% swing inside the band is not an alert.
        assert!(series(&vec![10.4; 100])?.alert(10.0).is_none());
        // No samples, or a budget that cannot be compared, is no alert.
        assert!(StepTimes::default().alert(10.0).is_none());
        assert!(series(&vec![1.0; 100])?.alert(0.0).is_none());
        assert!(series(&vec![1.0; 100])?.alert(f64::NAN).is_none());
        Ok(())
    }

    #[test]
    fn a_summary_round_trips_and_an_absent_one_reads_as_empty() -> Result<()> {
        let times = series(&[1.0, 2.0, 3.0, 4.0])?;
        let text = serde_json::to_string(&times.summary())?;
        assert_eq!(
            serde_json::from_str::<StepTimeSummary>(&text)?,
            times.summary()
        );
        let parsed: StepTimeSummary = serde_json::from_str("{}")?;
        assert_eq!(parsed.updates, 0);
        assert!(parsed.p95_secs.is_none());
        assert!(parsed.eval_ms.is_none());
        assert!(parsed.ckpt_ms.is_none());
        assert_eq!(parsed.eval_events, 0);
        assert_eq!(parsed.ckpt_events, 0);
        Ok(())
    }

    #[test]
    fn eval_and_ckpt_ms_are_tracked_separately_from_step_times() -> Result<()> {
        let mut times = series(&vec![1.0; 100])?;
        times.push_eval_ms(500.0)?;
        times.push_eval_ms(1_500.0)?;
        times.push_ckpt_ms(2_000.0)?;
        assert_eq!(times.updates(), 100);
        assert_eq!(times.eval_count(), 2);
        assert_eq!(times.ckpt_count(), 1);
        assert_eq!(times.percentile(0.95), 1.0);
        assert!(times.alert(1.5).is_none());
        let summary = times.summary();
        assert_eq!(summary.eval_ms, Some(2_000.0));
        assert_eq!(summary.ckpt_ms, Some(2_000.0));
        assert_eq!(summary.eval_p95_ms, Some(1_500.0));
        assert_eq!(summary.ckpt_p95_ms, Some(2_000.0));
        assert_eq!(summary.eval_events, 2);
        assert_eq!(summary.ckpt_events, 1);
        let text = serde_json::to_string(&summary)?;
        assert_eq!(serde_json::from_str::<StepTimeSummary>(&text)?, summary);
        Ok(())
    }

    #[test]
    fn push_step_with_phases_subtracts_phases_and_refuses_invalid_inputs() -> Result<()> {
        let mut times = StepTimes::default();
        times.push_step_with_phases(3.5, 500.0, 2_000.0)?;
        assert_eq!(times.updates(), 1);
        assert!((times.percentile(1.0) - 1.0).abs() < 1e-12);
        assert_eq!(times.eval_total_ms(), 500.0);
        assert_eq!(times.ckpt_total_ms(), 2_000.0);
        assert!(times.push_step_with_phases(1.0, 600.0, 600.0).is_err());
        assert!(times.push_step_with_phases(1.0, f64::NAN, 0.0).is_err());
        assert!(times.push_step_with_phases(1.0, 0.0, -1.0).is_err());
        assert_eq!(times.updates(), 1);
        assert_eq!(times.eval_count(), 1);
        assert_eq!(times.ckpt_count(), 1);
        Ok(())
    }

    #[test]
    fn eval_only_summary_preserves_phase_totals() -> Result<()> {
        let mut times = StepTimes::default();
        times.push_eval_ms(42.0)?;
        let summary = times.summary();
        assert_eq!(summary.updates, 0);
        assert!(summary.p95_secs.is_none());
        assert_eq!(summary.eval_ms, Some(42.0));
        assert_eq!(summary.eval_events, 1);
        assert_eq!(summary.ckpt_events, 0);
        Ok(())
    }
}
