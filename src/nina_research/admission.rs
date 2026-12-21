//! Fixed first-wave rollout coverage, then bounded verified retry yield.

use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use serde_json::{json, Value};

use super::read_json;
use crate::nina_eval::{self, EvaluationSet, Prediction, PredictionRun};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Policy {
    max_retries_per_case: usize,
    max_examples_per_family: usize,
    minimum_accepted_families: usize,
    minimum_distinct_targets: usize,
    minimum_families_by_slice: BTreeMap<String, usize>,
    max_wall_ms: u64,
    first_wave_wall_ms: u64,
    #[serde(default)]
    approved_training_families: BTreeSet<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Retry {
    draw: usize,
    prediction: Prediction,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RetryLog {
    case_set_sha256: String,
    parent_sha256: String,
    verifier_sha256: String,
    wall_ms: u64,
    attempts: Vec<Retry>,
}

/// Report deterministic observed yield under a recorded sampling order.
/// Eligible output requires covered first draws, known approved families,
/// independent correctness, useful diversity, and the declared budget.
pub fn verified_yield(
    cases: &Path,
    first: &Path,
    retry: Option<&Path>,
    policy: &Path,
    verifier_sha256: &str,
) -> Result<Value> {
    let set: EvaluationSet = read_json(cases)?;
    let first: PredictionRun = read_json(first)?;
    let policy: Policy = read_json(policy)?;
    ensure!(
        policy.max_examples_per_family > 0
            && policy.minimum_accepted_families > 0
            && policy.minimum_distinct_targets > 0
            && policy.first_wave_wall_ms > 0
            && policy.max_wall_ms > 0
            && nina_eval::valid_sha256(verifier_sha256),
        "invalid verified-yield budget or verifier digest"
    );
    let coverage = nina_eval::score_first_draws(&set, &first)?;
    let protocol = &coverage.protocol_sha256;
    let by_id: BTreeMap<_, _> = set
        .cases
        .iter()
        .map(|case| (case.id.as_str(), case))
        .collect();
    let mut valid = Vec::new();
    let mut first_correct = 0;
    for prediction in &first.predictions {
        if nina_eval::grade(&by_id[prediction.id.as_str()].answer, Some(prediction)).strict_correct
        {
            valid.push((prediction.id.as_str(), 0usize));
            first_correct += 1;
        }
    }
    let mut retry_count = 0;
    let mut time = policy.first_wave_wall_ms;
    let retry: Option<RetryLog> = retry.map(read_json).transpose()?;
    if let Some(retry) = &retry {
        ensure!(
            coverage.ready_for_extra_draws && first.protocol_sha256.as_ref() == Some(protocol),
            "a complete pinned first wave is required before retries"
        );
        ensure!(
            &retry.case_set_sha256 == protocol
                && retry.parent_sha256 == first.checkpoint_sha256
                && retry.verifier_sha256 == verifier_sha256
                && (retry.attempts.is_empty() || retry.wall_ms > 0),
            "retry log changes the case plan, parent, verifier or timing contract"
        );
        time = time
            .checked_add(retry.wall_ms)
            .context("rollout time overflows")?;
        let mut next = BTreeMap::new();
        for attempt in &retry.attempts {
            let id = attempt.prediction.id.as_str();
            let case = by_id
                .get(id)
                .with_context(|| format!("unknown retry case {id:?}"))?;
            let expected = next.entry(id).or_insert(1);
            ensure!(
                *expected == attempt.draw
                    && attempt.draw <= policy.max_retries_per_case
                    && attempt.prediction.status != nina_eval::InferenceStatus::Pending,
                "retry {id:?} is out of order, pending or exceeds its budget"
            );
            *expected = expected.checked_add(1).context("retry count overflows")?;
            if nina_eval::grade(&case.answer, Some(&attempt.prediction)).strict_correct {
                valid.push((id, attempt.draw));
            }
        }
        retry_count = retry.attempts.len();
    }
    let mut families = BTreeMap::<&str, usize>::new();
    let mut by_slice = BTreeMap::<&str, BTreeSet<&str>>::new();
    let mut targets = BTreeSet::new();
    let mut seen = BTreeSet::new();
    let mut accepted = Vec::new();
    let mut unapproved = 0;
    for (id, draw) in valid {
        if !seen.insert(id) {
            continue;
        }
        let case = by_id[id];
        let family = case.family.as_deref().unwrap_or(id);
        if !policy.approved_training_families.contains(family) {
            unapproved += 1;
            continue;
        }
        let count = families.entry(family).or_default();
        if *count >= policy.max_examples_per_family {
            continue;
        }
        *count += 1;
        targets.insert(&case.answer);
        if let Some(slice) = &case.slice {
            by_slice.entry(slice).or_default().insert(family);
        }
        accepted.push(json!({"id":id,"family":family,"draw":draw}));
    }
    let slice_counts: BTreeMap<_, _> = by_slice
        .iter()
        .map(|(&slice, families)| (slice, families.len()))
        .collect();
    let enough = families.len() >= policy.minimum_accepted_families
        && targets.len() >= policy.minimum_distinct_targets
        && policy
            .minimum_families_by_slice
            .iter()
            .all(|(slice, floor)| {
                slice_counts
                    .get(slice.as_str())
                    .copied()
                    .unwrap_or_default() // audit-allow: an absent Option uses its existing default value; this does not discard a Result
                    >= *floor
            });
    let decision = if !coverage.ready_for_extra_draws {
        "incomplete_first_wave"
    } else if first.protocol_sha256.as_ref() != Some(protocol) {
        "historical_unbound_replay"
    } else if time > policy.max_wall_ms {
        "budget_exceeded"
    } else if enough {
        "eligible_for_matched_fit"
    } else {
        "insufficient_verified_yield"
    };
    Ok(json!({
        "case_set_sha256":protocol,"parent_sha256":first.checkpoint_sha256,
        "verifier_sha256":verifier_sha256,"decision":decision,
        "first_draws":coverage.totals,"first_draw_strict_correct":first_correct,
        "first_draw_slices":coverage.slices,"retries":retry_count,"wall_ms":time,
        "distinct_correct_cases":seen.len(),"unapproved_correct_cases":unapproved,
        "accepted_unique_families":families.len(),"accepted_distinct_targets":targets.len(),
        "accepted_families_by_slice":slice_counts,"verified_examples":accepted,
    }))
}
