//! Compute-matched baselines (quality inventory Q40; evaluation finding B11).
//!
//! A score says little about a model until it sits beside a plain causal byte
//! LM (`dblocks lm train`) trained on the same data with the same training
//! compute: without that row, an architecture that only spent more compute,
//! or a dataset that is simply easy, reads as progress. This module holds the
//! pieces every evaluation report shares, so each report carries the same
//! row:
//!
//! - [`TrainingCompute`]: the compute a run consumed by the `6·N·D`
//!   convention (`N` parameters one token touches, `D` supervised training
//!   tokens), with the rule spelled out in the record so two budgets are only
//!   compared under the same rule;
//! - [`lm_training_compute`]: that number for an `lm train` checkpoint, read
//!   from its training state (the supervised tokens the trainer counted) and
//!   the architecture it records ([`lm_active_params`]);
//! - [`plan_lm_baseline`]: the `lm train` step count that spends a target
//!   budget with a given baseline architecture and batch;
//! - [`EvalScore`] and [`baseline_row`]: the row. It is a comparison only
//!   when the metric and its direction, the evaluation data, the training
//!   data (when both scores record it) and the compute rule are the same and
//!   the budgets agree within [`COMPUTE_TOLERANCE`]; otherwise its verdict
//!   says `not comparable` and names every reason, so a mismatched baseline
//!   can never read as a win;
//! - [`attach_baseline_row`]: adds the row to any JSON report under
//!   [`REPORT_KEY`], beside (never replacing) what the report already holds.
//!
//! The baseline itself is an ordinary `lm train` run; nothing here trains.
//! No trainer hook calls this yet: an evaluation that wants the row must
//! build its [`EvalScore`]s (with [`lm_training_compute`] for an `lm train`
//! side), plan with [`plan_lm_baseline`], and attach with
//! [`attach_baseline_row`] itself.

use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::checkpoint::TrainState;
use crate::lm::LmConfig;
use crate::student::StudentConfig;

/// The format of an [`EvalScore`] file.
pub const SCORE_FORMAT: &str = "unifur-eval-score/1";

/// The format tag of a [`BaselineRow`].
pub const ROW_FORMAT: &str = "unifur-matched-baseline-row/1";

/// The key a report holds its [`BaselineRow`] under.
pub const REPORT_KEY: &str = "compute_matched_baseline";

/// The `6·N·D` rule, as recorded.
pub const COMPUTE_RULE_6ND: &str = "6 * active_params * supervised_training_tokens \
     (forward 2ND + backward 4ND; attention score work not counted)";

/// Two budgets match when their ratio is within `1 ± 10%` (as a factor:
/// `1/1.1 ..= 1.1`). A step count rounds a planned budget by at most one
/// step, so a plan of ten or more steps always lands inside it.
pub const COMPUTE_TOLERANCE: f64 = 0.10;

/// The training compute of one run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrainingCompute {
    /// Parameters one token touches (active parameters).
    pub active_params: u64,
    /// Supervised training tokens, summed over every update.
    pub tokens: u64,
    /// Floating-point operations under `rule`.
    pub flops: f64,
    /// How `flops` was counted ([`COMPUTE_RULE_6ND`]).
    pub rule: String,
}

impl TrainingCompute {
    /// `6 · active_params · tokens`.
    pub fn six_nd(active_params: u64, tokens: u64) -> Self {
        Self {
            active_params,
            tokens,
            flops: 6.0 * active_params as f64 * tokens as f64, // audit-allow: parameter and token counts far below 2^52, exact enough for a budget
            rule: COMPUTE_RULE_6ND.to_string(),
        }
    }

    /// A positive, finite budget, and one that is what its rule says.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.flops.is_finite() && self.flops > 0.0,
            "training compute must be a positive number of FLOPs, got {}",
            self.flops
        );
        ensure!(
            !self.rule.trim().is_empty(),
            "training compute names no rule"
        );
        if self.rule == COMPUTE_RULE_6ND {
            let expected = Self::six_nd(self.active_params, self.tokens).flops;
            ensure!(
                (self.flops - expected).abs() <= 1e-9 * expected,
                "training compute says 6ND but records {} FLOPs for N={} D={} ({expected})",
                self.flops,
                self.active_params,
                self.tokens
            );
        }
        Ok(())
    }
}

/// Parameters one token touches in an `lm train` model: the trunk's active
/// parameters at full context ([`LmConfig::cost`], counted by
/// [`crate::cost`]) plus the output projection (`hidden × vocab`). The
/// embedding lookup is not a multiply.
pub fn lm_active_params(config: &LmConfig) -> Result<u64> {
    let trunk = config.cost(config.context)?.total().active_params;
    let head = config
        .hidden_size
        .checked_mul(config.vocab_size)
        .with_context(|| {
            format!(
                "hidden_size {} x vocab_size {} overflows usize",
                config.hidden_size, config.vocab_size
            )
        })?;
    let total = trunk.checked_add(head).with_context(|| {
        format!("trunk active_params {trunk} + output projection {head} overflows usize")
    })?;
    u64::try_from(total).with_context(|| format!("active parameter count {total} overflows u64"))
}

/// The training compute of an `lm train` checkpoint: its training state's
/// supervised token count (`extras.tokens_seen`, what the trainer counted
/// over every update, resumes included) and [`lm_active_params`] of
/// `config`, the architecture the state records.
pub fn lm_training_compute(state: &TrainState, config: &LmConfig) -> Result<TrainingCompute> {
    ensure!(
        state.kind == "lm",
        "a compute-matched baseline is an `lm train` run; this state is a '{}' run",
        state.kind
    );
    let tokens = state
        .extras
        .get("tokens_seen")
        .and_then(Value::as_u64)
        .context("the training state records no tokens_seen")?;
    ensure!(tokens > 0, "the training state counted no supervised token");
    Ok(TrainingCompute::six_nd(lm_active_params(config)?, tokens))
}

/// Active parameters of a student configuration: the cost model's active
/// count at the configured context ([`StudentConfig::cost`]).
pub fn student_active_params(config: &StudentConfig) -> Result<u64> {
    let active = config.cost()?.active_params;
    u64::try_from(active).with_context(|| format!("active parameter count {active} overflows u64"))
}

/// The training compute of a low-memory student checkpoint: the
/// `extras.training_compute` record the trainer counted over every update
/// (resumes and rollbacks included — a rollback restores the count its
/// checkpoint recorded), checked against `config`'s active parameters so a
/// mismatched architecture cannot borrow another run's budget.
pub fn student_training_compute(
    state: &TrainState,
    config: &StudentConfig,
) -> Result<TrainingCompute> {
    ensure!(
        state.kind == "student",
        "a student compute record needs a student training state; this state is a '{}' run",
        state.kind
    );
    let recorded = state
        .extras
        .get("training_compute")
        .context("the training state records no training_compute")?;
    let compute: TrainingCompute = serde_json::from_value(recorded.clone())
        .context("parse the recorded student training compute")?;
    compute.validate()?;
    let active = student_active_params(config)?;
    ensure!(
        compute.active_params == active,
        "recorded active_params {} differ from the config's {active}",
        compute.active_params
    );
    ensure!(
        compute.tokens > 0,
        "the recorded training compute counted no token"
    );
    Ok(compute)
}

/// An `lm train` run that spends a target budget.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct BaselinePlan {
    /// Optimizer steps.
    pub steps: u64,
    /// Supervised tokens per step: `batch_size × accumulate × (context − 1)`.
    pub tokens_per_step: u64,
    /// The plan's own compute.
    pub compute: TrainingCompute,
    /// The budget it was planned for.
    pub target: TrainingCompute,
    /// `compute.flops / target.flops`.
    pub ratio: f64,
    /// Whether `ratio` is within [`COMPUTE_TOLERANCE`].
    pub within_tolerance: bool,
}

/// The step count of an `lm train` run with `config`, `batch_size` windows
/// and `accumulate` microbatches per step whose `6·N·D` budget is nearest to
/// `target` (at least one step). Every window of `context` tokens supervises
/// `context − 1` targets on an unmasked corpus; the trained run's own state
/// records what it actually counted, and [`baseline_row`] compares that.
pub fn plan_lm_baseline(
    target: &TrainingCompute,
    config: &LmConfig,
    batch_size: usize,
    accumulate: usize,
) -> Result<BaselinePlan> {
    target.validate()?;
    ensure!(
        target.rule == COMPUTE_RULE_6ND,
        "the target budget is counted by '{}', not 6ND; a plan in 6ND would compare two rules",
        target.rule
    );
    ensure!(
        batch_size > 0 && accumulate > 0 && config.context >= 2,
        "a plan needs a positive batch, accumulation and a context of at least 2, got \
         batch_size={batch_size} accumulate={accumulate} context={}",
        config.context
    );
    let tokens_per_step_usize = batch_size
        .checked_mul(accumulate)
        .and_then(|windows| windows.checked_mul(config.context - 1))
        .with_context(|| {
            format!(
                "batch_size {batch_size} x accumulate {accumulate} x (context {} - 1) \
                 overflows usize",
                config.context
            )
        })?;
    let tokens_per_step = u64::try_from(tokens_per_step_usize)
        .with_context(|| format!("tokens per step {tokens_per_step_usize} overflows u64"))?;
    let active = lm_active_params(config)?;
    ensure!(
        active > 0,
        "the baseline architecture touches no active parameter (hidden_size {}, \
         vocab_size {}, context {})",
        config.hidden_size,
        config.vocab_size,
        config.context
    );
    let per_step = TrainingCompute::six_nd(active, tokens_per_step).flops;
    let steps = (target.flops / per_step).round().max(1.0) as u64; // audit-allow: a positive finite step count, rounded
    let total_tokens = steps.checked_mul(tokens_per_step).with_context(|| {
        format!("planned steps {steps} x tokens per step {tokens_per_step} overflows u64")
    })?;
    let compute = TrainingCompute::six_nd(active, total_tokens);
    let ratio = compute.flops / target.flops;
    Ok(BaselinePlan {
        steps,
        tokens_per_step,
        within_tolerance: within(ratio, COMPUTE_TOLERANCE),
        compute,
        target: target.clone(),
        ratio,
    })
}

/// `ratio` within `1/(1 + tolerance) ..= 1 + tolerance`.
fn within(ratio: f64, tolerance: f64) -> bool {
    ratio.is_finite() && ratio >= 1.0 / (1.0 + tolerance) && ratio <= 1.0 + tolerance
}

/// One scored model, as every report writes it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalScore {
    pub format: String,
    /// What was scored (a checkpoint path or a run name).
    pub model: String,
    /// The metric (`bits_per_byte`, `bits_per_token`, `accuracy`, ...).
    pub metric: String,
    pub value: f64,
    pub lower_is_better: bool,
    /// Identity of the evaluation data: the sha256 of the file scored, or of
    /// the file it was built from when both scores name the same source.
    pub eval_data_sha256: String,
    /// Units the value averages over (bytes, tokens, cases).
    pub eval_units: u64,
    /// The model's training compute, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub training_compute: Option<TrainingCompute>,
    /// Identity of the training data, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub train_data_sha256: Option<String>,
}

impl EvalScore {
    /// Read a score file, refusing another format.
    pub fn read(path: &std::path::Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("read the score {}", path.display()))?;
        let score: Self = serde_json::from_str(&text)
            .with_context(|| format!("parse the score {}", path.display()))?;
        ensure!(
            score.format == SCORE_FORMAT,
            "{} is a '{}' file, not {SCORE_FORMAT}",
            path.display(),
            score.format
        );
        Ok(score)
    }
}

/// The compute-matched baseline row of a report.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct BaselineRow {
    pub format: String,
    pub model: String,
    pub baseline: String,
    pub metric: String,
    pub lower_is_better: bool,
    pub model_value: f64,
    pub baseline_value: f64,
    /// `model_value − baseline_value`, in the metric's unit.
    pub difference: f64,
    pub model_flops: Option<f64>,
    pub baseline_flops: Option<f64>,
    /// `baseline_flops / model_flops`.
    pub compute_ratio: Option<f64>,
    pub compute_tolerance: f64,
    pub compute_matched: bool,
    pub same_eval_data: bool,
    /// `None` when either score does not record its training data.
    pub same_train_data: Option<bool>,
    /// Every check passed: the difference is a comparison.
    pub comparable: bool,
    /// Why the row is not a comparison (empty when it is).
    pub problems: Vec<String>,
    pub verdict: String,
}

/// The row comparing `model` with its `baseline`.
pub fn baseline_row(
    model: &EvalScore,
    baseline: &EvalScore,
    tolerance: f64,
) -> Result<BaselineRow> {
    ensure!(
        (0.0..1.0).contains(&tolerance),
        "the compute tolerance must be in [0, 1), got {tolerance}"
    );
    ensure!(
        model.value.is_finite() && baseline.value.is_finite(),
        "scores must be finite (model {}, baseline {})",
        model.value,
        baseline.value
    );
    let mut problems = Vec::new();
    if model.metric != baseline.metric {
        problems.push(format!(
            "metrics differ ({} against {})",
            model.metric, baseline.metric
        ));
    }
    if model.lower_is_better != baseline.lower_is_better {
        problems.push("the metrics' directions differ".to_string());
    }
    let same_eval_data = model.eval_data_sha256 == baseline.eval_data_sha256;
    if !same_eval_data {
        problems.push(format!(
            "evaluation data differ ({} against {})",
            model.eval_data_sha256, baseline.eval_data_sha256
        ));
    }
    let same_train_data = match (&model.train_data_sha256, &baseline.train_data_sha256) {
        (Some(a), Some(b)) => Some(a == b),
        _ => None,
    };
    if same_train_data == Some(false) {
        problems.push("training data differ".to_string());
    }
    let (model_flops, baseline_flops, compute_ratio) =
        match (&model.training_compute, &baseline.training_compute) {
            (Some(m), Some(b)) => {
                m.validate()?;
                b.validate()?;
                if m.rule != b.rule {
                    problems.push(format!(
                        "compute counted by different rules ('{}' against '{}')",
                        m.rule, b.rule
                    ));
                }
                (Some(m.flops), Some(b.flops), Some(b.flops / m.flops))
            }
            (m, b) => {
                if m.is_none() {
                    problems.push("the model records no training compute".to_string());
                }
                if b.is_none() {
                    problems.push("the baseline records no training compute".to_string());
                }
                (
                    m.as_ref().map(|c| c.flops),
                    b.as_ref().map(|c| c.flops),
                    None,
                )
            }
        };
    let compute_matched = compute_ratio.is_some_and(|r| within(r, tolerance));
    if let Some(ratio) = compute_ratio.filter(|_| !compute_matched) {
        problems.push(format!(
            "the baseline spent {ratio:.3}x the model's compute, outside 1 +/- {tolerance}"
        ));
    }
    let comparable = problems.is_empty();
    let difference = model.value - baseline.value;
    let verdict = if !comparable {
        format!("not comparable: {}", problems.join("; "))
    } else if difference == 0.0 {
        "ties the compute-matched baseline".to_string()
    } else if (difference < 0.0) == model.lower_is_better {
        "beats the compute-matched baseline".to_string()
    } else {
        "does not beat the compute-matched baseline".to_string()
    };
    Ok(BaselineRow {
        format: ROW_FORMAT.to_string(),
        model: model.model.clone(),
        baseline: baseline.model.clone(),
        metric: model.metric.clone(),
        lower_is_better: model.lower_is_better,
        model_value: model.value,
        baseline_value: baseline.value,
        difference,
        model_flops,
        baseline_flops,
        compute_ratio,
        compute_tolerance: tolerance,
        compute_matched,
        same_eval_data,
        same_train_data,
        comparable,
        problems,
        verdict,
    })
}

/// Add `row` to a JSON report under [`REPORT_KEY`]. The report's other keys
/// are untouched; a report that already holds a row is refused rather than
/// overwritten.
pub fn attach_baseline_row(report: &mut Value, row: &BaselineRow) -> Result<()> {
    let object = report
        .as_object_mut()
        .context("an evaluation report is a JSON object")?;
    ensure!(
        !object.contains_key(REPORT_KEY),
        "the report already holds a {REPORT_KEY} row"
    );
    object.insert(REPORT_KEY.to_string(), serde_json::to_value(row)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn score(name: &str, value: f64, flops_tokens: Option<u64>) -> EvalScore {
        EvalScore {
            format: SCORE_FORMAT.to_string(),
            model: name.to_string(),
            metric: "bits_per_byte".to_string(),
            value,
            lower_is_better: true,
            eval_data_sha256: "aa".repeat(32),
            eval_units: 1000,
            training_compute: flops_tokens.map(|tokens| TrainingCompute::six_nd(1_000, tokens)),
            train_data_sha256: Some("bb".repeat(32)),
        }
    }

    #[test]
    fn a_matched_baseline_row_gives_the_verdict_both_ways() -> Result<()> {
        let model = score("student", 2.10, Some(50_000));
        let baseline = score("lm", 2.30, Some(52_000));
        let row = baseline_row(&model, &baseline, COMPUTE_TOLERANCE)?;
        assert!(row.comparable && row.compute_matched && row.same_eval_data);
        assert_eq!(row.verdict, "beats the compute-matched baseline");
        assert!((row.difference + 0.2).abs() < 1e-12);
        let row = baseline_row(&baseline, &model, COMPUTE_TOLERANCE)?;
        assert_eq!(row.verdict, "does not beat the compute-matched baseline");
        let mut accuracy = score("student", 0.6, Some(50_000));
        let mut lower = score("lm", 0.5, Some(50_000));
        for s in [&mut accuracy, &mut lower] {
            s.metric = "accuracy".into();
            s.lower_is_better = false;
        }
        let row = baseline_row(&accuracy, &lower, COMPUTE_TOLERANCE)?;
        assert_eq!(row.verdict, "beats the compute-matched baseline");
        Ok(())
    }

    #[test]
    fn a_mismatched_baseline_is_never_a_comparison() -> Result<()> {
        let model = score("student", 2.10, Some(50_000));
        // Twice the compute.
        let row = baseline_row(&model, &score("lm", 2.3, Some(100_000)), COMPUTE_TOLERANCE)?;
        assert!(!row.comparable && !row.compute_matched);
        assert!(row.verdict.starts_with("not comparable"));
        // Other evaluation data, other training data, another metric, no compute.
        let mut other = score("lm", 2.3, Some(50_000));
        other.eval_data_sha256 = "cc".repeat(32);
        other.train_data_sha256 = Some("dd".repeat(32));
        other.metric = "bits_per_token".into();
        let row = baseline_row(&model, &other, COMPUTE_TOLERANCE)?;
        assert_eq!(row.problems.len(), 3, "{:?}", row.problems);
        let row = baseline_row(&model, &score("lm", 2.3, None), COMPUTE_TOLERANCE)?;
        assert!(!row.comparable);
        assert!(baseline_row(&model, &score("lm", f64::NAN, Some(1)), 0.1).is_err());
        Ok(())
    }

    #[test]
    fn the_row_is_added_beside_a_report_and_never_twice() -> Result<()> {
        let row = baseline_row(
            &score("a", 1.0, Some(10)),
            &score("b", 1.5, Some(10)),
            COMPUTE_TOLERANCE,
        )?;
        let mut report = serde_json::json!({"accuracy": {"canonical": 0.5}});
        attach_baseline_row(&mut report, &row)?;
        assert_eq!(report["accuracy"]["canonical"], 0.5);
        assert_eq!(report[REPORT_KEY]["verdict"], row.verdict);
        assert!(attach_baseline_row(&mut report, &row).is_err());
        Ok(())
    }

    #[test]
    fn a_plan_spends_the_target_budget() -> Result<()> {
        let config = LmConfig::tiny();
        let active = lm_active_params(&config)?;
        assert!(active > 0);
        let per_step = 4 * (config.context as u64 - 1);
        let target = TrainingCompute::six_nd(active, 250 * per_step);
        let plan = plan_lm_baseline(&target, &config, 2, 2)?;
        assert_eq!(plan.steps, 250);
        assert!(plan.within_tolerance && (plan.ratio - 1.0).abs() < 1e-12);
        // A budget between steps rounds to the nearest; a budget under one step still trains one.
        let small = TrainingCompute::six_nd(active, 1);
        let plan = plan_lm_baseline(&small, &config, 2, 2)?;
        assert_eq!(plan.steps, 1);
        assert!(!plan.within_tolerance);
        let mut counted = target.clone();
        counted.rule = "measured".into();
        assert!(plan_lm_baseline(&counted, &config, 2, 2).is_err());
        Ok(())
    }

    fn student_state(kind: &str, extras: Value) -> TrainState {
        TrainState {
            format_version: crate::checkpoint::STATE_FORMAT_VERSION,
            kind: kind.to_string(),
            step: 3,
            seed: 0,
            host_rng: Value::Null,
            config: Value::Null,
            build: crate::checkpoint::BuildInfo::current(),
            datasets: Vec::new(),
            model: crate::checkpoint::StateFile {
                path: "student.mpk".to_string(),
                sha256: "00".repeat(32),
            },
            optimizer: None,
            ema: None,
            head: None,
            head_optimizer: None,
            extras,
            saved_unix_secs: 0,
        }
    }

    #[test]
    fn student_compute_reads_the_recorded_budget_and_refuses_mismatches() -> Result<()> {
        let config = StudentConfig {
            hidden_size: 64,
            num_layers: 4,
            ..StudentConfig::default()
        };
        let active = student_active_params(&config)?;
        assert!(active > 0);
        let compute = TrainingCompute::six_nd(active, 12_345);
        let state = student_state(
            "student",
            serde_json::json!({"training_compute": serde_json::to_value(&compute)?}),
        );
        assert_eq!(student_training_compute(&state, &config)?, compute);
        // A different architecture cannot borrow the recorded budget.
        let other = StudentConfig {
            hidden_size: 128,
            ..config.clone()
        };
        assert!(student_training_compute(&state, &other).is_err());
        // A non-student state, a missing record and a zero-token record are
        // refused by name, never read as a zero budget.
        let lm_state = student_state("lm", state.extras.clone());
        assert!(student_training_compute(&lm_state, &config).is_err());
        let bare = student_state("student", serde_json::json!({}));
        assert!(student_training_compute(&bare, &config).is_err());
        let zero = TrainingCompute {
            tokens: 0,
            ..compute.clone()
        };
        let zero_state = student_state(
            "student",
            serde_json::json!({"training_compute": serde_json::to_value(&zero)?}),
        );
        assert!(student_training_compute(&zero_state, &config).is_err());
        Ok(())
    }
}
