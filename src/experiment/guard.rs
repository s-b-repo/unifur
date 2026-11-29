//! The low-memory trainer's divergence guard: rolling statistics that call a
//! run diverged, and what a rollback target must look like.
//!
//! The base pretraining run of 2026-11-29 (9.0M parameters, Adafactor at a
//! relative rate of 0.01, one row per update) diverged at step ~1,150: the
//! median gradient norm went from ~3 to 96, 1,341 and then 36k-320k while the
//! train CE rose from 2.94 to ~3.8. Every update stayed finite, so the
//! trainer's only check (a non-finite update) never fired and the run trained
//! on for 1,900 more steps. These rules see that run, and stay quiet on runs
//! that do not diverge:
//!
//! - **gradient norm**: the EMA of `ln(gradient norm)` exceeds its lowest
//!   value since the guard armed by `ln(grad_norm_factor)`. The log makes one
//!   outlier row move the EMA by at most `(1 - decay) * ln(spike)`, so a
//!   single 10,000x spike is not a divergence while a sustained 20x rise is;
//! - **train CE**: the CE EMA stays more than `ce_rise_nats` above its lowest
//!   value for `ce_patience` consecutive updates;
//! - **non-finite**: a non-finite loss, gradient norm or update, from the
//!   first update on (the trainer reports these; [`Divergence::non_finite`]).
//!
//! A checkpoint is a rollback target only when its saved state is
//! [`GuardState::healthy`]: written in calm, not during the rise that ended in
//! the divergence. `dblocks verify --group defaults` replays the recorded
//! divergence and a stable arm through the q1 rules.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::defaults::DivergenceGuardDefaults;

/// The recipe's name for the rules below. A change to what they compute is a
/// new name, so a recorded guard always means the same rules.
pub const GUARD_RULES: &str = "log-gradient-norm-ema-and-ce-ema-over-floor-v1";

/// The rules, as a run's recipe records them (`recipe.divergence_guard`);
/// see [`DivergenceGuardDefaults`] for each field.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GuardRules {
    pub rules: String,
    pub grad_norm_factor: f64,
    pub grad_norm_ema: f64,
    pub ce_rise_nats: f64,
    pub ce_patience: usize,
    pub ce_ema: f64,
    pub warmup: usize,
    pub max_rollbacks: usize,
    pub lr_factor: f64,
    pub early_checkpoints: Vec<usize>,
}

impl GuardRules {
    /// The rules a profile's table names.
    pub fn of(table: &DivergenceGuardDefaults) -> Self {
        Self {
            rules: GUARD_RULES.into(),
            grad_norm_factor: table.grad_norm_factor,
            grad_norm_ema: table.grad_norm_ema,
            ce_rise_nats: table.ce_rise_nats,
            ce_patience: table.ce_patience,
            ce_ema: table.ce_ema,
            warmup: table.warmup,
            max_rollbacks: table.max_rollbacks,
            lr_factor: table.lr_factor,
            early_checkpoints: table.early_checkpoints.to_vec(),
        }
    }

    /// Refuse rules this code does not implement or values that cannot work,
    /// naming the field.
    pub fn validate(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.rules == GUARD_RULES,
            "the divergence guard names rules {:?}; this build implements {GUARD_RULES:?}",
            self.rules
        );
        anyhow::ensure!(
            self.grad_norm_factor.is_finite() && self.grad_norm_factor > 1.0,
            "the guard's grad_norm_factor must be finite and above 1, got {}",
            self.grad_norm_factor
        );
        anyhow::ensure!(
            self.ce_rise_nats.is_finite() && self.ce_rise_nats > 0.0,
            "the guard's ce_rise_nats must be finite and positive, got {}",
            self.ce_rise_nats
        );
        for (name, decay) in [
            ("grad_norm_ema", self.grad_norm_ema),
            ("ce_ema", self.ce_ema),
        ] {
            anyhow::ensure!(
                decay.is_finite() && (0.0..1.0).contains(&decay),
                "the guard's {name} must lie in [0, 1), got {decay}"
            );
        }
        anyhow::ensure!(
            self.ce_patience > 0,
            "the guard's ce_patience must be positive"
        );
        anyhow::ensure!(
            self.lr_factor.is_finite() && self.lr_factor > 0.0 && self.lr_factor < 1.0,
            "the guard's lr_factor must lie in (0, 1), got {}",
            self.lr_factor
        );
        anyhow::ensure!(
            self.early_checkpoints.windows(2).all(|w| w[0] < w[1])
                && self.early_checkpoints.first() != Some(&0),
            "the guard's early_checkpoints must be increasing positive steps, got {:?}",
            self.early_checkpoints
        );
        Ok(())
    }

    /// The rate multiplier after `rollbacks` rollbacks: `lr_factor^rollbacks`.
    pub fn lr_scale(&self, rollbacks: usize) -> f64 {
        self.lr_factor
            .powi(i32::try_from(rollbacks).unwrap_or(i32::MAX))
    }
}

/// The guard's rolling statistics. A run saves them in each checkpoint, so a
/// resume and a rollback continue them exactly.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct GuardState {
    /// Updates folded in so far (over the whole run, not one process).
    pub observed: usize,
    pub grad_log_ema: Option<f64>,
    /// The lowest `grad_log_ema` since the guard armed.
    pub grad_log_floor: Option<f64>,
    pub ce_ema: Option<f64>,
    /// The lowest `ce_ema` since the guard armed.
    pub ce_floor: Option<f64>,
    /// Consecutive updates whose `ce_ema` exceeded `ce_floor + ce_rise_nats`.
    pub ce_over: usize,
}

/// What made the guard call a run diverged, at a completed step.
#[derive(Clone, Debug, PartialEq)]
pub struct Divergence {
    pub step: usize,
    /// `gradient-norm`, `train-ce` or `non-finite`.
    pub rule: &'static str,
    pub detail: Value,
}

impl Divergence {
    /// A non-finite loss, gradient norm or update (`what`) at `step`.
    pub fn non_finite(step: usize, what: &str, value: Option<f64>) -> Self {
        Self {
            step,
            rule: "non-finite",
            detail: json!({ "what": what, "value": value.filter(|v| v.is_finite()) }),
        }
    }

    pub fn json(&self) -> Value {
        json!({ "step": self.step, "rule": self.rule, "detail": self.detail })
    }
}

impl GuardState {
    /// Fold in update `step`'s (1-based) train CE and gradient norm, both
    /// finite and the norm positive. `Some` when a rule fires.
    pub fn observe(
        &mut self,
        rules: &GuardRules,
        step: usize,
        ce: f64,
        gradient_norm: f64,
    ) -> Option<Divergence> {
        let ema = |old: Option<f64>, x: f64, decay: f64| {
            old.map_or(x, |previous| decay * previous + (1.0 - decay) * x)
        };
        self.observed += 1;
        let grad = ema(self.grad_log_ema, gradient_norm.ln(), rules.grad_norm_ema);
        let loss = ema(self.ce_ema, ce, rules.ce_ema);
        self.grad_log_ema = Some(grad);
        self.ce_ema = Some(loss);
        if self.observed < rules.warmup {
            return None;
        }
        let grad_floor = self.grad_log_floor.map_or(grad, |floor| floor.min(grad));
        let ce_floor = self.ce_floor.map_or(loss, |floor| floor.min(loss));
        self.grad_log_floor = Some(grad_floor);
        self.ce_floor = Some(ce_floor);
        self.ce_over = if loss > ce_floor + rules.ce_rise_nats {
            self.ce_over + 1
        } else {
            0
        };
        if grad - grad_floor > rules.grad_norm_factor.ln() {
            return Some(Divergence {
                step,
                rule: "gradient-norm",
                detail: json!({
                    "gradient_norm_ema": grad.exp(),
                    "floor": grad_floor.exp(),
                    "ratio": (grad - grad_floor).exp(),
                    "factor": rules.grad_norm_factor,
                }),
            });
        }
        if self.ce_over >= rules.ce_patience {
            return Some(Divergence {
                step,
                rule: "train-ce",
                detail: json!({
                    "ce_ema": loss,
                    "floor": ce_floor,
                    "rise_nats": loss - ce_floor,
                    "updates_over": self.ce_over,
                }),
            });
        }
        None
    }

    /// Whether a checkpoint with this state may be a rollback target: the
    /// gradient-norm EMA within `sqrt(grad_norm_factor)` of its floor and the
    /// CE EMA within half of `ce_rise_nats` of its floor (before the floors
    /// arm, any state is calm).
    pub fn healthy(&self, rules: &GuardRules) -> bool {
        let grad = match (self.grad_log_ema, self.grad_log_floor) {
            (Some(ema), Some(floor)) => ema - floor <= 0.5 * rules.grad_norm_factor.ln(),
            _ => true,
        };
        let ce = match (self.ce_ema, self.ce_floor) {
            (Some(ema), Some(floor)) => ema - floor <= 0.5 * rules.ce_rise_nats,
            _ => true,
        };
        grad && ce
    }

    /// `ln` of the gradient-norm EMA over its floor (0 before the floor arms):
    /// how close the gradient-norm rule is to firing (it fires above
    /// `ln(grad_norm_factor)`).
    pub fn grad_log_margin(&self) -> f64 {
        match (self.grad_log_ema, self.grad_log_floor) {
            (Some(ema), Some(floor)) => ema - floor,
            _ => 0.0,
        }
    }
}

/// Replay `(train CE, gradient norm)` per update through `rules` from a fresh
/// state: the first divergence (if any) and the largest gradient-norm margin
/// ([`GuardState::grad_log_margin`]) seen before it.
pub fn replay(rules: &GuardRules, series: &[(f64, f64)]) -> (Option<Divergence>, f64) {
    let mut state = GuardState::default();
    let mut margin = 0.0f64;
    for (index, &(ce, norm)) in series.iter().enumerate() {
        if let Some(divergence) = state.observe(rules, index + 1, ce, norm) {
            return (Some(divergence), margin);
        }
        margin = margin.max(state.grad_log_margin());
    }
    (None, margin)
}

/// `(train CE, gradient norm)` per update from a recorded series: CSV lines
/// `step,completion_ce,gradient_norm` with consecutive steps from 1, `#`
/// comments and a header. Values are read as the f32 the trainer printed,
/// then widened, exactly as the trainer hands them to [`GuardState::observe`].
pub fn parse_series(csv: &str) -> anyhow::Result<Vec<(f64, f64)>> {
    let mut series = Vec::new();
    for line in csv.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with("step,") {
            continue;
        }
        let fields: Vec<&str> = line.split(',').collect();
        let [step, ce, norm] = fields.as_slice() else {
            anyhow::bail!("a series line needs step,completion_ce,gradient_norm: {line:?}");
        };
        let step: usize = step.parse()?;
        anyhow::ensure!(
            step == series.len() + 1,
            "series steps must run 1, 2, 3, ...; found {step} after {}",
            series.len()
        );
        let ce: f32 = ce.parse()?;
        let norm: f32 = norm.parse()?;
        series.push((f64::from(ce), f64::from(norm)));
    }
    Ok(series)
}

#[cfg(test)]
mod tests {
    use super::*;

    const RECORDED: &str = include_str!("../../tests/fixtures/guard/base-lr0.01-20261129.csv");

    #[test]
    fn the_q1_rules_fire_on_the_recorded_divergence() -> anyhow::Result<()> {
        let rules = GuardRules::of(&DivergenceGuardDefaults::Q1);
        rules.validate()?;
        let series = parse_series(RECORDED)?;
        assert_eq!(series.len(), 1400);
        let (fired, margin) = replay(&rules, &series);
        let fired = fired.ok_or_else(|| anyhow::anyhow!("the recorded divergence was missed"))?;
        assert_eq!((fired.step, fired.rule), (1212, "gradient-norm"));
        assert!(margin < rules.grad_norm_factor.ln(), "{margin}");
        // The first 1,000 updates (before the rise) are calm all the way.
        let (early, early_margin) = replay(&rules, &series[..1000]);
        assert!(early.is_none());
        assert!(
            early_margin < 0.5 * rules.grad_norm_factor.ln(),
            "{early_margin}"
        );
        Ok(())
    }

    #[test]
    fn state_round_trips_and_validation_names_the_field() -> anyhow::Result<()> {
        let rules = GuardRules::of(&DivergenceGuardDefaults::Q1);
        let mut state = GuardState::default();
        for step in 1..=300 {
            assert!(state.observe(&rules, step, 3.0, 4.0).is_none());
        }
        let text = serde_json::to_string(&state)?;
        assert_eq!(serde_json::from_str::<GuardState>(&text)?, state);
        let recorded: GuardRules = serde_json::from_value(serde_json::to_value(&rules)?)?;
        assert_eq!(recorded, rules);
        let mut bad = rules.clone();
        bad.lr_factor = 1.0;
        assert!(format!(
            "{:#}",
            bad.validate().err().unwrap_or_else(|| anyhow::anyhow!(""))
        )
        .contains("lr_factor"));
        let mut other = rules;
        other.rules = "some-other-rules-v9".into();
        assert!(other.validate().is_err());
        assert!(parse_series("step,completion_ce,gradient_norm\n2,3.0,4.0\n").is_err());
        Ok(())
    }
}
