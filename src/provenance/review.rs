//! Per-source filter decisions and a sampled review queue (D07).
//!
//! AntiCheat ([`crate::integrity`], [`crate::cheat`]) stays exactly as it
//! is: it keeps, quarantines or rejects, and its verdict says what its
//! detectors saw — not whether a kept row is true, useful or safe. This
//! module reads its decisions and adds what the verdict cannot:
//!
//! - [`decision_report`]: keep / quarantine / reject (and any other
//!   decision, e.g. `near-duplicate`) counts per *data source*, with the
//!   reasons behind each decision;
//! - [`review_queue`]: a seeded, stratified sample per (source, decision)
//!   for a verifier or a human, each row carrying `verdict`, `reviewer`,
//!   `false_accept`, `false_reject` and `note` fields to fill in, and the
//!   stratum weight that turns sampled outcomes into population estimates;
//! - [`score_reviewed`]: false-accept and false-reject rates per source with
//!   Wilson intervals and stratum-weighted estimates, pending rows counted.
//!
//! Records are JSONL `{id, source, decision, reasons[], origin?, excerpt?}`;
//! [`decisions_from_batch`] builds them from an integrity batch report, and
//! `corpus build-field` writes them when `decision_log` is set.

use std::collections::{BTreeMap, BTreeSet};

use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::{rate_json, sha256_hex};

/// Decisions that let a record into the data.
pub const ACCEPTING: [&str; 3] = ["keep", "keep-flagged", "accept"];

/// Reviewer verdicts.
pub const VERDICTS: [&str; 3] = ["acceptable", "unacceptable", "unsure"];

/// One filter decision about one record.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecisionRecord {
    pub id: String,
    /// The data source (dataset, publisher, teacher), not the detector.
    pub source: String,
    pub decision: String,
    #[serde(default)]
    pub reasons: Vec<String>,
    /// Where the raw row lives (`path#row`), for records that were not kept.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin: Option<String>,
    /// A redacted excerpt for the reviewer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub excerpt: Option<String>,
}

/// Whether a decision lets the record in.
pub fn accepts(decision: &str) -> bool {
    ACCEPTING.contains(&decision)
}

/// Parse decision records from JSONL.
pub fn read_decisions(text: &str) -> Result<Vec<DecisionRecord>> {
    text.lines()
        .enumerate()
        .filter(|(_, line)| !line.trim().is_empty())
        .map(|(n, line)| {
            serde_json::from_str(line)
                .with_context(|| format!("decision line {} is not a decision record", n + 1))
        })
        .collect()
}

/// Decision records from an integrity batch report. `ids` and `sources`
/// run parallel to the report's verdicts. A record's reasons are the
/// `detector:class` names of the findings that alone earn its decision.
pub fn decisions_from_batch(
    report: &crate::integrity::BatchReport,
    ids: &[String],
    sources: &[String],
) -> Result<Vec<DecisionRecord>> {
    ensure!(
        ids.len() == report.verdicts.len() && sources.len() == report.verdicts.len(),
        "{} verdicts, {} ids and {} sources must agree",
        report.verdicts.len(),
        ids.len(),
        sources.len()
    );
    Ok(report
        .verdicts
        .iter()
        .zip(ids.iter().zip(sources))
        .map(|(verdict, (id, source))| {
            let reasons: BTreeSet<String> = verdict
                .findings
                .iter()
                .filter(|f| {
                    crate::integrity::Decision::for_severity(f.severity) == verdict.decision
                        && verdict.decision != crate::integrity::Decision::Keep
                })
                .map(|f| format!("{}:{}", f.source.as_str(), f.class))
                .collect();
            DecisionRecord {
                id: id.clone(),
                source: source.clone(),
                decision: verdict.decision.as_str().to_owned(),
                reasons: reasons.into_iter().collect(),
                origin: None,
                excerpt: None,
            }
        })
        .collect())
}

/// Per-source decision counts and reasons.
pub fn decision_report(records: &[DecisionRecord]) -> Value {
    #[derive(Default)]
    struct Tally<'a> {
        total: usize,
        accepted: usize,
        decisions: BTreeMap<&'a str, usize>,
        reasons: BTreeMap<&'a str, BTreeMap<&'a str, usize>>,
    }
    let mut by_source: BTreeMap<&str, Tally> = BTreeMap::new();
    let mut all = Tally::default();
    for record in records {
        for tally in [
            by_source.entry(record.source.as_str()).or_default(),
            &mut all,
        ] {
            tally.total += 1;
            tally.accepted += usize::from(accepts(&record.decision));
            *tally.decisions.entry(record.decision.as_str()).or_insert(0) += 1;
            let reasons = tally.reasons.entry(record.decision.as_str()).or_default();
            if record.reasons.is_empty() && !accepts(&record.decision) {
                *reasons.entry("(no reason recorded)").or_insert(0) += 1;
            }
            for reason in &record.reasons {
                *reasons.entry(reason.as_str()).or_insert(0) += 1;
            }
        }
    }
    let render = |t: &Tally| {
        json!({
            "records": t.total,
            "decisions": t.decisions,
            "reasons_by_decision": t.reasons,
            "accepted": rate_json(t.accepted, t.total),
        })
    };
    json!({
        "format": "filter-decisions/1",
        "accepting_decisions": ACCEPTING,
        "total": render(&all),
        "by_source": by_source.iter().map(|(s, t)| (s.to_string(), render(t))).collect::<BTreeMap<_, _>>(),
        "what_accept_means": "the filter found no evidence its detectors know how to see; factual correctness, \
                              holdout overlap and broad safety are measured only by the review queue",
    })
}

/// One row of the review queue.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueueRow {
    pub id: String,
    pub source: String,
    pub decision: String,
    pub reasons: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub excerpt: Option<String>,
    /// `<source>/<decision>`.
    pub stratum: String,
    pub stratum_size: usize,
    pub sampled_in_stratum: usize,
    /// `acceptable`, `unacceptable` or `unsure`, filled by the reviewer.
    pub verdict: Option<String>,
    /// Who reviewed (a person or a named verifier).
    pub reviewer: Option<String>,
    /// Kept although unacceptable (derived from verdict when left empty).
    pub false_accept: Option<bool>,
    /// Filtered although acceptable (derived from verdict when left empty).
    pub false_reject: Option<bool>,
    pub note: Option<String>,
}

/// Seeded stratified sample: up to `per_stratum` rows of every
/// (source, decision) stratum, chosen by SHA-256 of `seed/source/decision/id`
/// (independent of input order), listed in stratum then ID order.
pub fn review_queue(records: &[DecisionRecord], per_stratum: usize, seed: &str) -> Vec<QueueRow> {
    let mut strata: BTreeMap<(&str, &str), Vec<&DecisionRecord>> = BTreeMap::new();
    for record in records {
        strata
            .entry((record.source.as_str(), record.decision.as_str()))
            .or_default()
            .push(record);
    }
    let mut queue = Vec::new();
    for ((source, decision), mut rows) in strata {
        let size = rows.len();
        rows.sort_by_cached_key(|r| {
            sha256_hex(format!("{seed}/{source}/{decision}/{}", r.id).as_bytes())
        });
        rows.truncate(per_stratum);
        rows.sort_by(|a, b| a.id.cmp(&b.id));
        let sampled = rows.len();
        for record in rows {
            queue.push(QueueRow {
                id: record.id.clone(),
                source: source.to_owned(),
                decision: decision.to_owned(),
                reasons: record.reasons.clone(),
                origin: record.origin.clone(),
                excerpt: record.excerpt.clone(),
                stratum: format!("{source}/{decision}"),
                stratum_size: size,
                sampled_in_stratum: sampled,
                verdict: None,
                reviewer: None,
                false_accept: None,
                false_reject: None,
                note: None,
            });
        }
    }
    queue
}

/// Parse a (possibly reviewed) queue.
pub fn read_queue(text: &str) -> Result<Vec<QueueRow>> {
    text.lines()
        .enumerate()
        .filter(|(_, line)| !line.trim().is_empty())
        .map(|(n, line)| {
            serde_json::from_str(line)
                .with_context(|| format!("queue line {} is not a queue row", n + 1))
        })
        .collect()
}

/// False-accept and false-reject estimates from a reviewed queue.
pub fn score_reviewed(rows: &[QueueRow]) -> Result<Value> {
    #[derive(Default)]
    struct Stratum {
        size: usize,
        accepting: bool,
        reviewed: usize,
        errors: usize,
        unsure: usize,
        pending: usize,
    }
    let mut strata: BTreeMap<(&str, &str), Stratum> = BTreeMap::new();
    let mut inconsistent = Vec::new();
    for row in rows {
        let accepting = accepts(&row.decision);
        let s = strata
            .entry((row.source.as_str(), row.decision.as_str()))
            .or_default();
        s.size = row.stratum_size;
        s.accepting = accepting;
        let Some(verdict) = row.verdict.as_deref() else {
            s.pending += 1;
            continue;
        };
        if !VERDICTS.contains(&verdict) {
            bail!(
                "{}: verdict {verdict:?} must be one of {}",
                row.id,
                VERDICTS.join(", ")
            );
        }
        if verdict == "unsure" {
            s.unsure += 1;
            continue;
        }
        let false_accept = accepting && verdict == "unacceptable";
        let false_reject = !accepting && verdict == "acceptable";
        if row.false_accept.is_some_and(|v| v != false_accept)
            || row.false_reject.is_some_and(|v| v != false_reject)
        {
            inconsistent.push(row.id.clone());
        }
        s.reviewed += 1;
        s.errors += usize::from(false_accept || false_reject);
    }
    ensure!(
        inconsistent.is_empty(),
        "false_accept/false_reject disagree with the verdict for: {}",
        inconsistent.join(", ")
    );
    let mut by_source: BTreeMap<&str, BTreeMap<&str, Value>> = BTreeMap::new();
    for kind in [true, false] {
        let mut per_source: BTreeMap<&str, Vec<&Stratum>> = BTreeMap::new();
        for ((source, _), s) in &strata {
            if s.accepting == kind {
                per_source.entry(*source).or_default().push(s);
            }
        }
        for (source, list) in per_source {
            let reviewed: usize = list.iter().map(|s| s.reviewed).sum();
            let errors: usize = list.iter().map(|s| s.errors).sum();
            let population: usize = list.iter().map(|s| s.size).sum();
            let covered: Vec<&&Stratum> = list.iter().filter(|s| s.reviewed > 0).collect();
            let covered_size: usize = covered.iter().map(|s| s.size).sum();
            let weighted = if covered_size == 0 {
                Value::Null
            } else {
                json!(
                    covered
                        .iter()
                        .map(|s| s.size as f64 * s.errors as f64 / s.reviewed as f64) // audit-allow: counts
                        .sum::<f64>()
                        / covered_size as f64
                ) // audit-allow: counts
            };
            by_source.entry(source).or_default().insert(
                if kind { "false_accept" } else { "false_reject" },
                json!({
                    "sampled_rate": rate_json(errors, reviewed),
                    "stratum_weighted_estimate": weighted,
                    "population": population,
                    "population_in_reviewed_strata": covered_size,
                    "unsure": list.iter().map(|s| s.unsure).sum::<usize>(),
                    "pending": list.iter().map(|s| s.pending).sum::<usize>(),
                }),
            );
        }
    }
    Ok(json!({
        "format": "review-score/1",
        "rows": rows.len(),
        "reviewed": rows.iter().filter(|r| r.verdict.as_deref().is_some_and(|v| v != "unsure")).count(),
        "pending": rows.iter().filter(|r| r.verdict.is_none()).count(),
        "by_source": by_source,
        "definitions": {
            "false_accept": "a kept record the reviewer judged unacceptable",
            "false_reject": "a quarantined, rejected or otherwise filtered record the reviewer judged acceptable",
        },
    }))
}
