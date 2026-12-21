//! The gate threshold register (quality inventory Q20).
//!
//! The data gate's thresholds (language-mixing scores, content-routing
//! scores, secret entropies, the row cap, the learned layer, the adaptation
//! harness's evidence floors, the provenance family split) were set across a
//! dozen commits, several as example values, and nothing recorded which were
//! measured. `gates-v1.json` at the repository root is the one register: each
//! entry is a threshold's id, the value in force, where the code holds it, a
//! status (`calibrated`, `measured`, `convention`, `example` or `policy`),
//! the evidence (measured false positives and misses, the file or
//! certificate they come from) and the date and commit that set the value.
//!
//! [`code_values`] reads the values from the public constants and defaults
//! the gate applies in this tree, and [`drift`] compares the register with
//! them; the certificate `cheat::gate_thresholds_match_their_record` fails
//! on any difference: a value that changed in code but not in the register,
//! a threshold the code exposes that the register does not list (or the
//! reverse), and an entry without evidence, a known status or a date. A
//! threshold therefore changes in code and in the register together, with
//! its new evidence; the register is compiled in, so the certificate checks
//! the file the binary was built with.
//!
//! Scope in this tree: only thresholds exposed as a public constant or
//! default can be read here. The secret entropies and minimum length, the
//! content marker cap and line cap (private constants in `src/cheat.rs`),
//! the adaptation harness's inline false-drop refusal, and the `cheat
//! adapt` CLI's fire-rate default (no library constant) are therefore not
//! registered until the code exposes them; registering a copied number
//! would claim a match nothing checks.

use std::collections::BTreeMap;

use anyhow::{Context, Result};
use serde::Deserialize;
use serde_json::{json, Value};

/// The register, as compiled into this build.
pub const RECORD: &str = include_str!("../gates-v1.json");

/// Its path in the repository.
pub const RECORD_PATH: &str = "gates-v1.json";

/// The register's format tag.
pub const FORMAT: &str = "unifur-gate-thresholds/1";

/// The statuses an entry may carry (see the register's `rule`).
pub const STATUSES: [&str; 5] = ["calibrated", "measured", "convention", "example", "policy"];

/// The register file.
#[derive(Debug, Clone, Deserialize)]
pub struct Register {
    pub format: String,
    /// The date of the newest entry change (`YYYY-MM-DD`).
    pub updated: String,
    pub rule: String,
    /// Named evidence artifacts the entries cite, when the register
    /// records them.
    #[serde(default)]
    pub evidence_files: BTreeMap<String, String>,
    pub thresholds: Vec<Entry>,
}

/// One threshold.
#[derive(Debug, Clone, Deserialize)]
pub struct Entry {
    pub id: String,
    pub value: Value,
    pub source: String,
    pub status: String,
    pub evidence: String,
    /// The date the value was set (`YYYY-MM-DD`).
    pub decided: String,
    /// The commit that set it.
    pub commit: String,
}

/// Parse a register.
pub fn parse(text: &str) -> Result<Register> {
    serde_json::from_str(text).with_context(|| format!("parse the gate register {RECORD_PATH}"))
}

/// The compiled-in register.
pub fn register() -> Result<Register> {
    parse(RECORD)
}

/// Every gate threshold the code applies, by register id, read from the
/// public constants and defaults the gate uses in this tree.
pub fn code_values() -> Vec<(&'static str, Value)> {
    let policy = crate::cheat::MixingPolicy::default();
    let training_gate = crate::cheat::CheatGate::versioned(crate::cheat::GateVersion::LATEST);
    let learned_off = training_gate.learned.is_none()
        && training_gate.policy.learned_quarantine_ppm.is_empty()
        && policy.learned_quarantine_ppm.is_empty();
    let cv = crate::mlcheat::CvConfig::default();
    let family = crate::provenance::family::FamilyOptions::default();
    vec![
        (
            "cheat.gate_version.latest",
            json!(crate::cheat::GateVersion::LATEST.as_str()),
        ),
        ("cheat.mixing.min_score", json!(policy.min_score)),
        ("cheat.mixing.min_margin", json!(policy.min_margin)),
        (
            "cheat.mixing.admitted_pairs",
            json!(policy.admitted_pairs.len()),
        ),
        (
            "cheat.mixing.calibration_min_documents",
            json!(crate::cheat::MIN_CALIBRATION_DOCUMENTS),
        ),
        (
            "cheat.content.union_min",
            json!(crate::cheat::CONTENT_UNION_MIN),
        ),
        (
            "cheat.content.confident_min",
            json!(crate::cheat::CONTENT_CONFIDENT_MIN),
        ),
        (
            "cheat.v2.max_row_bytes",
            json!(crate::cheat::GATE_MAX_ROW_BYTES),
        ),
        ("cheat.decode_depth", json!(crate::cheat::DECODE_DEPTH)),
        (
            "cheat.near_dup.shingle_words",
            json!(crate::cheat::NEAR_DUP_SHINGLE),
        ),
        (
            "cheat.learned.training_gate",
            json!(if learned_off { "off" } else { "on" }),
        ),
        (
            "cheat.learned.calibration_min_rows",
            json!(crate::cheat::MIN_LEARNED_CALIBRATION_ROWS),
        ),
        ("mlcheat.cv.quarantine_fp", json!(cv.quarantine_fp)),
        ("mlcheat.cv.reject_fp", json!(cv.reject_fp)),
        ("mlcheat.cv.reject_floor", json!(cv.reject_floor)),
        (
            "cheatharness.candidates_per_round",
            json!(crate::cheatharness::DEFAULT_CANDIDATES),
        ),
        (
            "cheatharness.min_evidence_documents",
            json!(crate::cheatharness::MIN_EVIDENCE_DOCUMENTS),
        ),
        (
            "provenance.family.near_dup_jaccard",
            json!(family.near_dup_jaccard),
        ),
        ("provenance.family.review_floor", json!(family.review_floor)),
        ("provenance.family.max_postings", json!(family.max_postings)),
        (
            "provenance.family.min_template_tokens",
            json!(family.min_template_tokens),
        ),
        ("provenance.family.max_tokens", json!(family.max_tokens)),
        (
            "provenance.family.max_template_family",
            json!(family.max_template_family),
        ),
        ("provenance.family.val_permille", json!(family.val_permille)),
    ]
}

/// Two register values are the same: numbers compare as numbers (so `4` and
/// `4.0` agree), everything else exactly.
fn same(a: &Value, b: &Value) -> bool {
    match (a.as_f64(), b.as_f64()) {
        (Some(x), Some(y)) => x == y,
        _ => a == b,
    }
}

/// A `YYYY-MM-DD` date.
fn is_date(text: &str) -> bool {
    let bytes = text.as_bytes();
    bytes.len() == 10
        && bytes.iter().enumerate().all(|(i, b)| match i {
            4 | 7 => *b == b'-',
            _ => b.is_ascii_digit(),
        })
}

/// Every difference between `register` and `code`, one line each; empty when
/// they agree and every entry is complete.
pub fn drift_against(register: &Register, code: &[(&str, Value)]) -> Vec<String> {
    let mut problems = Vec::new();
    if register.format != FORMAT {
        problems.push(format!(
            "{RECORD_PATH}: format {:?}, expected {FORMAT:?}",
            register.format
        ));
    }
    if !is_date(&register.updated) {
        problems.push(format!(
            "{RECORD_PATH}: updated {:?} is not a YYYY-MM-DD date",
            register.updated
        ));
    }
    let mut entries: BTreeMap<&str, &Entry> = BTreeMap::new();
    for entry in &register.thresholds {
        if entries.insert(entry.id.as_str(), entry).is_some() {
            problems.push(format!("{}: listed twice", entry.id));
        }
        if !STATUSES.contains(&entry.status.as_str()) {
            problems.push(format!(
                "{}: status {:?} is not one of {}",
                entry.id,
                entry.status,
                STATUSES.join(", ")
            ));
        }
        if entry.evidence.trim().len() < 20 {
            problems.push(format!("{}: no evidence recorded", entry.id));
        }
        if entry.source.trim().is_empty() {
            problems.push(format!("{}: no source recorded", entry.id));
        }
        if !is_date(&entry.decided) {
            problems.push(format!(
                "{}: decided {:?} is not a YYYY-MM-DD date",
                entry.id, entry.decided
            ));
        } else if entry.decided > register.updated {
            problems.push(format!(
                "{}: decided {} is after the register's updated date {}",
                entry.id, entry.decided, register.updated
            ));
        }
        if entry.commit.len() < 7 || !entry.commit.bytes().all(|b| b.is_ascii_hexdigit()) {
            problems.push(format!(
                "{}: commit {:?} is not a commit id",
                entry.id, entry.commit
            ));
        }
    }
    let mut seen = BTreeMap::new();
    for (id, value) in code {
        if seen.insert(*id, ()).is_some() {
            problems.push(format!("{id}: the code lists it twice"));
        }
        match entries.get(id) {
            None => problems.push(format!(
                "{id}: the code applies {value} but {RECORD_PATH} does not list it"
            )),
            Some(entry) if !same(&entry.value, value) => problems.push(format!(
                "{id}: the code applies {value} but {RECORD_PATH} records {} ({}): update the \
                 entry's value, evidence and date with the change",
                entry.value, entry.decided
            )),
            Some(_) => {}
        }
    }
    for id in entries.keys() {
        if !seen.contains_key(id) {
            problems.push(format!(
                "{id}: {RECORD_PATH} lists it but the code exposes no such threshold"
            ));
        }
    }
    problems
}

/// [`drift_against`] for the compiled-in register and this build's code.
pub fn drift() -> Result<Vec<String>> {
    Ok(drift_against(&register()?, &code_values()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_register_matches_the_code() -> Result<()> {
        let problems = drift()?;
        assert!(problems.is_empty(), "{}", problems.join("\n"));
        Ok(())
    }

    #[test]
    fn a_changed_threshold_without_its_record_is_drift() -> Result<()> {
        let register = register()?;
        let mut code = code_values();
        let first = code.first_mut().context("the code lists thresholds")?;
        first.1 = json!("v9");
        let problems = drift_against(&register, &code);
        assert_eq!(problems.len(), 1, "{problems:?}");
        assert!(problems[0].starts_with("cheat.gate_version.latest: the code applies"));
        // A numeric threshold moved by the smallest step is caught too.
        let mut code = code_values();
        for (id, value) in &mut code {
            if *id == "provenance.family.near_dup_jaccard" {
                *value = json!(0.5 + 1e-9);
            }
        }
        assert_eq!(drift_against(&register, &code).len(), 1);
        Ok(())
    }

    #[test]
    fn an_unlisted_or_stale_threshold_is_drift() -> Result<()> {
        let register = register()?;
        let mut code = code_values();
        code.push(("cheat.new_rule.threshold", json!(3)));
        let problems = drift_against(&register, &code);
        assert_eq!(problems.len(), 1);
        assert!(problems[0].contains("does not list it"));
        let mut code = code_values();
        code.retain(|(id, _)| *id != "cheat.decode_depth");
        let problems = drift_against(&register, &code);
        assert_eq!(problems.len(), 1);
        assert!(problems[0].contains("exposes no such threshold"));
        Ok(())
    }

    #[test]
    fn an_entry_without_evidence_or_date_is_refused() -> Result<()> {
        let mut register = register()?;
        if let Some(entry) = register.thresholds.first_mut() {
            entry.evidence = String::new();
            entry.decided = "29 Nov".into();
            entry.status = "guessed".into();
        }
        let problems = drift_against(&register, &code_values());
        assert_eq!(problems.len(), 3, "{problems:?}");
        Ok(())
    }

    #[test]
    fn the_learned_layer_stays_off_in_the_training_gate() -> Result<()> {
        let register = register()?;
        let entry = register
            .thresholds
            .iter()
            .find(|e| e.id == "cheat.learned.training_gate")
            .context("the register records the learned layer")?;
        assert_eq!(entry.value, json!("off"));
        assert!(code_values()
            .iter()
            .any(|(id, v)| *id == "cheat.learned.training_gate" && *v == json!("off")));
        Ok(())
    }
}
