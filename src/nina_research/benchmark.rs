//! Frozen evaluation contracts and an aggregate development and confirmation gate.
//!
//! Each arm has an append-only prefix bound to the ordered case set, artifact
//! identities, scorer, and readout settings. Terminal failures are outcomes.
//! Confirmation emits counts and decisions without emitting case content.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::path::Path;

use anyhow::{ensure, Context, Result};
use rand::{rngs::StdRng, Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::nina_eval::{
    self, Comparison, EvaluationSet, InferenceStatus, OutcomeStatus, PairReport, PairedReport,
    Prediction, PredictionRun, ScoreTotals,
};

use super::{read_json, write_json};

const VERSION: u32 = 1;
const BOOTSTRAP_DRAWS: usize = 4096;
const BOOTSTRAP_SEED: u64 = 42;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelPin {
    pub weights_sha256: String,
    pub config_sha256: String,
    pub codec_sha256: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReadoutPin {
    pub binary_sha256: String,
    pub prompt_sha256: String,
    pub decode_sha256: String,
    pub route: String,
    pub backend: String,
    pub precision: String,
    pub fallback: Option<String>,
    pub seed: u64,
    pub threads: usize,
    pub batch_rows: usize,
    pub case_timeout_ms: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PrimaryMetric {
    Strict,
    Semantic,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Objective {
    Quality {
        minimum_gain: f64,
    },
    Efficiency {
        minimum_wall_saving: f64,
        maximum_accuracy_drop: f64,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GatePolicy {
    pub primary: PrimaryMetric,
    pub objective: Objective,
    pub minimum_families: usize,
    pub minimum_answer_coverage: f64,
    pub max_wall_ms_per_arm: u64,
    /// Maximum allowed accuracy loss in each named case slice, in [0, 1].
    #[serde(default)]
    pub protected_slices: BTreeMap<String, f64>,
    #[serde(default)]
    pub minimum_invariant_pairs: usize,
    #[serde(default)]
    pub minimum_answer_changing_pairs: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BenchmarkSpec {
    pub incumbent: ModelPin,
    pub challenger: ModelPin,
    pub readout: ReadoutPin,
    pub policy: GatePolicy,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DevelopmentProof {
    pub plan_sha256: String,
    pub decision_sha256: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BenchmarkPlan {
    version: u32,
    case_set_sha256: String,
    scorer_sha256: String,
    spec: BenchmarkSpec,
    /// Present only for a plan derived from a qualifying development result.
    development: Option<DevelopmentProof>,
}

pub(crate) fn record_digest(record: &impl Serialize) -> Result<String> {
    let json = serde_json::to_value(record)?;
    Ok(format!(
        "{:x}",
        Sha256::digest(crate::nina::canonical_bytes(&json))
    ))
}

fn fraction(value: f64) -> bool {
    (0.0..=1.0).contains(&value)
}

fn family(case: &nina_eval::EvaluationCase) -> &str {
    case.family.as_deref().unwrap_or(&case.id)
}

impl GatePolicy {
    fn validate(&self, set: &EvaluationSet) -> Result<()> {
        ensure!(
            self.minimum_families > 0
                && self.max_wall_ms_per_arm > 0
                && fraction(self.minimum_answer_coverage),
            "gate requires a positive family and time budget and a coverage fraction"
        );
        match self.objective {
            Objective::Quality { minimum_gain } => ensure!(
                minimum_gain > 0.0 && fraction(minimum_gain),
                "minimum quality gain must be in (0, 1]"
            ),
            Objective::Efficiency {
                minimum_wall_saving,
                maximum_accuracy_drop,
            } => ensure!(
                minimum_wall_saving > 0.0
                    && fraction(minimum_wall_saving)
                    && fraction(maximum_accuracy_drop),
                "efficiency gate requires positive savings and an accuracy-drop fraction"
            ),
        }
        for (slice, drop) in &self.protected_slices {
            ensure!(
                !slice.trim().is_empty()
                    && fraction(*drop)
                    && set
                        .cases
                        .iter()
                        .any(|case| case.slice.as_ref() == Some(slice)),
                "protected slice {slice:?} is absent or has an invalid floor"
            );
        }
        for (kind, minimum) in [
            (nina_eval::PairKind::Invariant, self.minimum_invariant_pairs),
            (
                nina_eval::PairKind::AnswerChanging,
                self.minimum_answer_changing_pairs,
            ),
        ] {
            ensure!(
                set.pairs.iter().filter(|pair| pair.kind == kind).count() >= minimum,
                "the case set cannot meet the joint-correctness floor for {kind:?}"
            );
        }
        Ok(())
    }
}

impl BenchmarkPlan {
    pub fn development(
        set: &EvaluationSet,
        spec: BenchmarkSpec,
        scorer_sha256: &str,
    ) -> Result<Self> {
        let plan = Self {
            version: VERSION,
            case_set_sha256: set.sha256()?,
            scorer_sha256: scorer_sha256.to_owned(),
            spec,
            development: None,
        };
        plan.validate(set, scorer_sha256)?;
        Ok(plan)
    }

    pub fn confirmation(
        development: &BenchmarkPlan,
        development_set: &EvaluationSet,
        journals: [&BenchmarkJournal; 2],
        confirmation_set: &EvaluationSet,
        scorer_sha256: &str,
    ) -> Result<Self> {
        let decision = development.decide(development_set, journals, scorer_sha256)?;
        ensure!(
            decision.decision == GateDecision::EligibleForConfirmation,
            "the development result does not qualify a finalist"
        );
        let development_families: BTreeSet<_> = development_set.cases.iter().map(family).collect();
        let development_ids: BTreeSet<_> =
            development_set.cases.iter().map(|case| &case.id).collect();
        ensure!(
            confirmation_set
                .cases
                .iter()
                .all(|case| !development_families.contains(family(case))
                    && !development_ids.contains(&case.id)),
            "confirmation reuses development IDs or families"
        );
        let mut plan =
            Self::development(confirmation_set, development.spec.clone(), scorer_sha256)?;
        plan.development = Some(DevelopmentProof {
            plan_sha256: development.sha256()?,
            decision_sha256: record_digest(&decision)?,
        });
        Ok(plan)
    }

    pub fn sha256(&self) -> Result<String> {
        record_digest(self)
    }

    pub(crate) fn spec(&self) -> &BenchmarkSpec {
        &self.spec
    }

    fn validate(&self, set: &EvaluationSet, scorer: &str) -> Result<()> {
        ensure!(self.version == VERSION, "unsupported benchmark version");
        ensure!(
            self.case_set_sha256 == set.sha256()?,
            "ordered case set differs from the frozen plan"
        );
        ensure!(
            self.scorer_sha256 == scorer && nina_eval::valid_sha256(scorer),
            "scorer binary differs from the frozen plan"
        );
        let readout = &self.spec.readout;
        for pin in [
            &self.spec.incumbent.weights_sha256,
            &self.spec.incumbent.config_sha256,
            &self.spec.challenger.weights_sha256,
            &self.spec.challenger.config_sha256,
            &readout.binary_sha256,
            &readout.prompt_sha256,
            &readout.decode_sha256,
        ]
        .into_iter()
        .chain(self.spec.incumbent.codec_sha256.iter())
        .chain(self.spec.challenger.codec_sha256.iter())
        {
            ensure!(
                nina_eval::valid_sha256(pin),
                "invalid artifact digest {pin:?}"
            );
        }
        ensure!(
            readout.threads > 0 && readout.batch_rows > 0 && readout.case_timeout_ms > 0,
            "readout threads, batch size and timeout must be positive"
        );
        for name in [&readout.route, &readout.backend, &readout.precision]
            .into_iter()
            .chain(readout.fallback.iter())
        {
            ensure!(
                !name.trim().is_empty(),
                "readout identity contains an empty setting"
            );
        }
        ensure!(
            set.cases.iter().all(|case| !family(case).trim().is_empty()),
            "case family identity is empty"
        );
        if let Some(proof) = &self.development {
            ensure!(
                nina_eval::valid_sha256(&proof.plan_sha256)
                    && nina_eval::valid_sha256(&proof.decision_sha256),
                "invalid development proof digests"
            );
        }
        self.spec.policy.validate(set)
    }

    pub fn write_frozen(&self, path: &Path) -> Result<()> {
        let guard = lock(path)?;
        if path.try_exists()? {
            let stored: Self = read_json(path)?;
            ensure!(stored == *self, "a different plan is already frozen");
            drop(guard);
            return Ok(());
        }
        drop(guard);
        write_json(path, self)
    }

    fn model(&self, arm: Arm) -> &ModelPin {
        match arm {
            Arm::Incumbent => &self.spec.incumbent,
            Arm::Challenger => &self.spec.challenger,
        }
    }
}

pub(crate) fn lock(path: &Path) -> Result<File> {
    let mut lock_path = path.as_os_str().to_owned();
    lock_path.push(".lock");
    let guard = File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(lock_path)
        .with_context(|| format!("open lock for {}", path.display()))?;
    guard
        .lock()
        .with_context(|| format!("lock {}", path.display()))?;
    Ok(guard)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Arm {
    Incumbent,
    Challenger,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PredictionBatch {
    pub plan_sha256: String,
    pub arm: Arm,
    pub model: ModelPin,
    pub readout: ReadoutPin,
    pub start: usize,
    pub wall_ms: u64,
    pub predictions: Vec<Prediction>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BenchmarkJournal {
    plan_sha256: String,
    arm: Arm,
    batches: Vec<PredictionBatch>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Progress {
    pub plan_sha256: String,
    pub arm: Arm,
    pub completed: usize,
    pub planned: usize,
}

impl BenchmarkJournal {
    fn check_batch(
        &self,
        set: &EvaluationSet,
        plan: &BenchmarkPlan,
        batch: &PredictionBatch,
        start: usize,
    ) -> Result<usize> {
        ensure!(
            batch.plan_sha256 == self.plan_sha256
                && batch.arm == self.arm
                && &batch.model == plan.model(self.arm)
                && batch.readout == plan.spec.readout,
            "batch changes the plan, arm, model or readout"
        );
        ensure!(
            batch.start == start
                && !batch.predictions.is_empty()
                && batch.predictions.len() <= plan.spec.readout.batch_rows
                && batch.wall_ms > 0,
            "batch must extend the ordered prefix within the declared batch size"
        );
        let end = start
            .checked_add(batch.predictions.len())
            .context("batch length overflows")?;
        let expected = set
            .cases
            .get(start..end)
            .context("batch exceeds the case set")?;
        ensure!(
            expected
                .iter()
                .zip(&batch.predictions)
                .all(|(case, prediction)| {
                    case.id == prediction.id && prediction.status != InferenceStatus::Pending
                }),
            "batch contains unexpected IDs, changed order, or pending outcomes"
        );
        Ok(end)
    }

    fn check(&self, set: &EvaluationSet, plan: &BenchmarkPlan) -> Result<(usize, u64)> {
        ensure!(
            self.plan_sha256 == plan.sha256()?,
            "journal belongs to a different plan"
        );
        self.batches
            .iter()
            .try_fold((0, 0u64), |(start, elapsed), batch| {
                Ok((
                    self.check_batch(set, plan, batch, start)?,
                    elapsed
                        .checked_add(batch.wall_ms)
                        .context("journal time overflows")?,
                ))
            })
    }

    pub fn append(
        path: &Path,
        set: &EvaluationSet,
        plan: &BenchmarkPlan,
        batch: PredictionBatch,
        scorer_sha256: &str,
    ) -> Result<Progress> {
        plan.validate(set, scorer_sha256)?;
        let guard = lock(path)?;
        let mut journal: Self = if path.try_exists()? {
            read_json(path)?
        } else {
            Self {
                plan_sha256: plan.sha256()?,
                arm: batch.arm,
                batches: Vec::new(),
            }
        };
        let (mut complete, recorded_ms) = journal.check(set, plan)?;
        if !journal.batches.contains(&batch) {
            complete = journal.check_batch(set, plan, &batch, complete)?;
            recorded_ms
                .checked_add(batch.wall_ms)
                .context("journal time overflows")?;
            journal.batches.push(batch);
            write_json(path, &journal)?;
        }
        drop(guard);
        Ok(Progress {
            plan_sha256: journal.plan_sha256,
            arm: journal.arm,
            completed: complete,
            planned: set.cases.len(),
        })
    }

    fn predictions(&self, set: &EvaluationSet, plan: &BenchmarkPlan) -> PredictionRun {
        PredictionRun {
            checkpoint_sha256: plan.model(self.arm).weights_sha256.clone(),
            runtime: plan.spec.readout.route.clone(),
            budget: set.budget,
            protocol_sha256: Some(plan.case_set_sha256.clone()),
            predictions: self
                .batches
                .iter()
                .flat_map(|batch| batch.predictions.clone())
                .collect(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GateDecision {
    Incomplete,
    Rejected,
    Inconclusive,
    EligibleForConfirmation,
    Confirmed,
}

#[derive(Debug, Clone, Serialize)]
pub struct ArmSummary {
    pub recorded: usize,
    pub wall_ms: u64,
    pub answer_coverage: f64,
    pub journal_sha256: String,
    pub scores: ScoreTotals,
}

#[derive(Debug, Clone, Serialize)]
pub struct BenchmarkDecision {
    pub plan_sha256: String,
    pub decision: GateDecision,
    pub incumbent: ArmSummary,
    pub challenger: ArmSummary,
    pub families: usize,
    pub family_accuracy_gain: f64,
    pub lower_95: Option<f64>,
    pub relative_wall_saving: Option<f64>,
    pub strict: Comparison,
    pub semantic: Comparison,
    pub invariant: PairReport,
    pub answer_changing: PairReport,
    pub protected_family_gains: BTreeMap<String, f64>,
    pub reasons: Vec<String>,
}

fn effects(
    set: &EvaluationSet,
    report: &PairedReport,
    metric: PrimaryMetric,
    slice: Option<&str>,
) -> Vec<f64> {
    let mut families = BTreeMap::<&str, (f64, usize)>::new();
    let correct = |verdict: &nina_eval::Verdict| match metric {
        PrimaryMetric::Strict => verdict.strict_correct,
        PrimaryMetric::Semantic => verdict.semantic_correct,
    };
    for (case, outcome) in set.cases.iter().zip(&report.cases) {
        if slice.is_some_and(|name| case.slice.as_deref() != Some(name)) {
            continue;
        }
        let (sum, count) = families.entry(family(case)).or_default();
        *sum += f64::from(u8::from(correct(&outcome.challenger)))
            - f64::from(u8::from(correct(&outcome.incumbent)));
        *count += 1;
    }
    families
        .into_values()
        .map(|(sum, count)| sum / count as f64)
        .collect()
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

/// Lower endpoint of a one-sided 95% paired bootstrap over question families.
pub(crate) fn bootstrap_lower(effects: &[f64]) -> Option<f64> {
    if effects.len() < 2 {
        return None;
    }
    let mut rng = StdRng::seed_from_u64(BOOTSTRAP_SEED);
    let mut bootstraps: Vec<_> = (0..BOOTSTRAP_DRAWS)
        .map(|_| {
            (0..effects.len())
                .map(|_| effects[rng.random_range(0..effects.len())])
                .sum::<f64>()
                / effects.len() as f64
        })
        .collect();
    bootstraps.sort_unstable_by(f64::total_cmp);
    Some(bootstraps[BOOTSTRAP_DRAWS / 20])
}

fn summarize(
    journal: &BenchmarkJournal,
    recorded: usize,
    wall_ms: u64,
    scores: ScoreTotals,
) -> Result<ArmSummary> {
    let parsed = scores
        .statuses
        .get(&OutcomeStatus::Answered)
        .copied()
        .unwrap_or_default(); // audit-allow: an absent Option uses its existing default value; this does not discard a Result
    Ok(ArmSummary {
        recorded,
        wall_ms,
        answer_coverage: parsed as f64 / scores.planned as f64,
        journal_sha256: record_digest(journal)?,
        scores,
    })
}

impl BenchmarkPlan {
    pub fn decide(
        &self,
        set: &EvaluationSet,
        [incumbent, challenger]: [&BenchmarkJournal; 2],
        scorer_sha256: &str,
    ) -> Result<BenchmarkDecision> {
        self.validate(set, scorer_sha256)?;
        ensure!(
            incumbent.arm == Arm::Incumbent && challenger.arm == Arm::Challenger,
            "expected incumbent and challenger journals"
        );
        let (a_count, a_time) = incumbent.check(set, self)?;
        let (b_count, b_time) = challenger.check(set, self)?;
        let paired = nina_eval::score_paired(
            set,
            &incumbent.predictions(set, self),
            &challenger.predictions(set, self),
        )?;
        let policy = &self.spec.policy;
        let effects_by_family = effects(set, &paired, policy.primary, None);
        let gain = mean(&effects_by_family);
        let complete = a_count == set.cases.len() && b_count == set.cases.len();
        let lower_95 = complete
            .then(|| bootstrap_lower(&effects_by_family))
            .flatten();
        let saving = (complete && a_time > 0).then(|| 1.0 - (b_time as f64 / a_time as f64));
        let protected_family_gains = policy
            .protected_slices
            .keys()
            .map(|name| {
                (
                    name.clone(),
                    mean(&effects(set, &paired, policy.primary, Some(name))),
                )
            })
            .collect::<BTreeMap<_, _>>();
        let a = summarize(incumbent, a_count, a_time, paired.incumbent)?;
        let b = summarize(challenger, b_count, b_time, paired.challenger)?;
        let mut reasons = Vec::new();
        if a.answer_coverage.min(b.answer_coverage) < policy.minimum_answer_coverage {
            reasons.push("answer coverage below floor".to_owned());
        }
        if a_time.max(b_time) > policy.max_wall_ms_per_arm {
            reasons.push("readout exceeded its wall clock budget".to_owned());
        }
        for (name, gain) in &protected_family_gains {
            if *gain < -policy.protected_slices[name] {
                reasons.push(format!("protected slice {name:?} below floor"));
            }
        }
        let pairs_correct = |pair: &PairReport| match policy.primary {
            PrimaryMetric::Strict => pair.challenger.strict_joint_correct,
            PrimaryMetric::Semantic => pair.challenger.semantic_joint_correct,
        };
        if pairs_correct(&paired.invariant) < policy.minimum_invariant_pairs
            || pairs_correct(&paired.answer_changing) < policy.minimum_answer_changing_pairs
        {
            reasons.push("counterfactual joint correctness below floor".to_owned());
        }
        let supported = match policy.objective {
            Objective::Quality { minimum_gain } => {
                if gain < minimum_gain {
                    reasons.push("practical quality gain below floor".to_owned());
                }
                lower_95.is_some_and(|lower| lower > 0.0)
            }
            Objective::Efficiency {
                minimum_wall_saving,
                maximum_accuracy_drop,
            } => {
                if saving.is_none_or(|observed| observed < minimum_wall_saving)
                    || gain < -maximum_accuracy_drop
                {
                    reasons.push("savings or noninferiority point estimate below floor".to_owned());
                }
                lower_95.is_some_and(|lower| lower > -maximum_accuracy_drop)
            }
        };
        let decision = if !complete {
            reasons = vec!["ordered prediction prefix is incomplete".to_owned()];
            GateDecision::Incomplete
        } else if effects_by_family.len() < policy.minimum_families {
            reasons.push("too few independent families".to_owned());
            GateDecision::Inconclusive
        } else if !reasons.is_empty() {
            GateDecision::Rejected
        } else if self.development.is_none() {
            GateDecision::EligibleForConfirmation
        } else if supported {
            GateDecision::Confirmed
        } else {
            reasons.push("paired confidence bound does not support the improvement".to_owned());
            GateDecision::Inconclusive
        };
        Ok(BenchmarkDecision {
            plan_sha256: self.sha256()?,
            decision,
            incumbent: a,
            challenger: b,
            families: effects_by_family.len(),
            family_accuracy_gain: gain,
            lower_95,
            relative_wall_saving: saving,
            strict: paired.strict,
            semantic: paired.semantic,
            invariant: paired.invariant,
            answer_changing: paired.answer_changing,
            protected_family_gains,
            reasons,
        })
    }
}
#[cfg(test)]
mod tests {
    use super::{
        Arm, BenchmarkJournal, BenchmarkPlan, BenchmarkSpec, GateDecision, GatePolicy, ModelPin,
        Objective, PredictionBatch, PrimaryMetric, ReadoutPin,
    };
    use crate::nina_eval::{
        Answer, EvaluationBudget, EvaluationCase, EvaluationSet, InferenceStatus, Prediction,
    };
    use anyhow::Result;
    use std::collections::BTreeMap;

    fn pin(char: char) -> String {
        std::iter::repeat_n(char, 64).collect()
    }

    fn set(prefix: &str) -> EvaluationSet {
        let ids = ["same-original", "same-rotation", "different"];
        EvaluationSet {
            budget: EvaluationBudget {
                max_output_tokens: 8,
            },
            cases: ids
                .into_iter()
                .enumerate()
                .map(|(i, id)| EvaluationCase {
                    id: format!("{prefix}-{id}"),
                    family: Some(format!("{prefix}-{}", usize::from(i == 2))),
                    answer: Answer::Integer(7),
                    slice: Some("protected".to_owned()),
                    prompt: Some("What is 3 + 4?".to_owned()),
                })
                .collect(),
            pairs: Vec::new(),
        }
    }

    fn spec() -> BenchmarkSpec {
        BenchmarkSpec {
            incumbent: ModelPin {
                weights_sha256: pin('a'),
                config_sha256: pin('b'),
                codec_sha256: None,
            },
            challenger: ModelPin {
                weights_sha256: pin('c'),
                config_sha256: pin('b'),
                codec_sha256: None,
            },
            readout: ReadoutPin {
                binary_sha256: pin('d'),
                prompt_sha256: pin('e'),
                decode_sha256: pin('f'),
                route: "canonical".to_owned(),
                backend: "cpu".to_owned(),
                precision: "f32".to_owned(),
                fallback: None,
                seed: 42,
                threads: 2,
                batch_rows: 3,
                case_timeout_ms: 1000,
            },
            policy: GatePolicy {
                primary: PrimaryMetric::Strict,
                objective: Objective::Quality { minimum_gain: 0.1 },
                minimum_families: 2,
                minimum_answer_coverage: 1.0,
                max_wall_ms_per_arm: 1000,
                protected_slices: BTreeMap::from([("protected".to_owned(), 0.0)]),
                minimum_invariant_pairs: 0,
                minimum_answer_changing_pairs: 0,
            },
        }
    }

    fn batch(
        set: &EvaluationSet,
        plan: &BenchmarkPlan,
        arm: Arm,
        answers: &[&str],
    ) -> Result<PredictionBatch> {
        Ok(PredictionBatch {
            plan_sha256: plan.sha256()?,
            arm,
            model: plan.model(arm).clone(),
            readout: plan.spec.readout.clone(),
            start: 0,
            wall_ms: 100,
            predictions: set
                .cases
                .iter()
                .zip(answers)
                .map(|(case, answer)| Prediction {
                    id: case.id.clone(),
                    response: Some((*answer).to_owned()),
                    status: InferenceStatus::Completed,
                })
                .collect(),
        })
    }

    fn journal(batch: PredictionBatch) -> BenchmarkJournal {
        BenchmarkJournal {
            plan_sha256: batch.plan_sha256.clone(),
            arm: batch.arm,
            batches: vec![batch],
        }
    }

    #[test]
    fn family_weights_and_confirmation_use_disjoint_inputs() -> Result<()> {
        let development = set("dev");
        let scorer = pin('9');
        let plan = BenchmarkPlan::development(&development, spec(), &scorer)?;
        let before = journal(batch(
            &development,
            &plan,
            Arm::Incumbent,
            &["0", "0", "7"],
        )?);
        let after = journal(batch(
            &development,
            &plan,
            Arm::Challenger,
            &["7", "7", "7"],
        )?);
        let decision = plan.decide(&development, [&before, &after], &scorer)?;
        assert_eq!(decision.families, 2);
        assert_eq!(decision.family_accuracy_gain, 0.5);
        assert_eq!(decision.strict.gained, 2);
        assert_eq!(decision.decision, GateDecision::EligibleForConfirmation);
        assert!(BenchmarkPlan::confirmation(
            &plan,
            &development,
            [&before, &after],
            &development,
            &scorer
        )
        .is_err());
        let confirmation = set("sealed-fixture");
        let frozen = BenchmarkPlan::confirmation(
            &plan,
            &development,
            [&before, &after],
            &confirmation,
            &scorer,
        )?;
        let before = journal(batch(
            &confirmation,
            &frozen,
            Arm::Incumbent,
            &["0", "0", "0"],
        )?);
        let mut after = journal(batch(&confirmation, &frozen, Arm::Challenger, &["7"])?);
        assert_eq!(
            frozen
                .decide(&confirmation, [&before, &after], &scorer)?
                .decision,
            GateDecision::Incomplete
        );
        after = journal(batch(
            &confirmation,
            &frozen,
            Arm::Challenger,
            &["7", "7", "7"],
        )?);
        assert_eq!(
            frozen
                .decide(&confirmation, [&before, &after], &scorer)?
                .decision,
            GateDecision::Confirmed
        );
        after.batches[0].readout.threads += 1;
        assert!(frozen
            .decide(&confirmation, [&before, &after], &scorer)
            .is_err());
        Ok(())
    }
}
