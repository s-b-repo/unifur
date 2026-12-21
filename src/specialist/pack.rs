//! Per-domain packs in the trainer's trace format, with a provenance lock
//! and a coverage report.
//!
//! `<run>/packs/<box>/<key>/` holds:
//!
//! - `train.jsonl`, `validation.jsonl` — one row per accepted trace:
//!   `{id, prompt, completion, language | field, domain, source, family,
//!   task_kind, verification, split}`, which
//!   [`crate::student::LanguageBatch::load`] reads directly (`prompt` +
//!   `completion`, a `language` key for a language box, a `field` key for a
//!   security field). The language value is the registry's name when this
//!   build's [`crate::student::CodeLanguage`] knows the key (`js_ts` →
//!   `jsts`) and the contract key otherwise, so a build that adds the
//!   variant later supervises its box without a repack;
//! - `manifest.json` — inputs and their digests, counts;
//! - `pack.lock.json` — [`crate::provenance::rebuild::lock_dir`] over the
//!   pack (approved ids per file and source, file digests);
//! - `coverage.json` — rows, families, task kinds and verification status
//!   per split, cross-split family and prompt overlap (must be zero);
//! - `DONE.json` — the job's done marker.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use serde_json::{json, Value};

use super::curriculum::Item;
use super::DomainRef;
use crate::provenance::rebuild::{lock_dir, LockOptions};

/// Format tag of the pack manifest, coverage and done marker.
pub const PACK_FORMAT: &str = "specialist-pack/1";

/// Files the lock leaves out (they describe the pack, or are the lock).
const UNLOCKED: [&str; 3] = ["pack.lock.json", "coverage.json", "DONE.json"];

/// The `language` value a pack row carries for a contract language key.
pub fn trainer_language(key: &str) -> String {
    let squashed = key.replace('_', "");
    crate::student::CodeLanguage::parse(key)
        .map_or_else(|_| crate::student::CodeLanguage::parse(&squashed), Ok)
        .map_or_else(|_| key.to_string(), |l| l.name().to_string())
}

fn normalized(text: &str) -> String {
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

/// One domain's pack inputs.
pub struct Config<'a> {
    /// The run directory.
    pub run_dir: &'a Path,
    /// The domain.
    pub domain: &'a DomainRef,
    /// Whether the box holds languages (`language` key) or fields (`field`).
    pub is_language: bool,
    /// The curriculum (the split authority).
    pub items: &'a [Item],
}

/// Build (or rebuild, deterministically) one domain's pack.
pub fn build_pack(config: &Config<'_>) -> Result<Value> {
    let verified = super::verified_dir(config.run_dir, config.domain);
    ensure!(
        verified.join("DONE.json").is_file(),
        "verification of {} is not done ({} is missing): run its verify job first",
        config.domain.id(),
        verified.join("DONE.json").display()
    );
    let accepted_path = verified.join("accepted.jsonl");
    let accepted = super::read_jsonl_values(&accepted_path)?;
    let by_id: BTreeMap<&str, &Item> = config.items.iter().map(|i| (i.id.as_str(), i)).collect();
    let mut rows: BTreeMap<String, (String, Value)> = BTreeMap::new();
    let mut not_in_curriculum = 0usize;
    for row in &accepted {
        let Some(id) = row.get("id").and_then(Value::as_str) else {
            bail!("{} holds a row without an id", accepted_path.display());
        };
        let Some(item) = by_id.get(id) else {
            not_in_curriculum += 1;
            continue;
        };
        let text = |k: &str| row.get(k).and_then(Value::as_str).unwrap_or("").to_string();
        let mut out = json!({
            "id": id,
            "prompt": item.prompt,
            "completion": text("completion"),
            "domain": config.domain.id(),
            "source": text("source"),
            "family": item.family,
            "task_kind": item.task_kind,
            "verification": text("verification"),
            "split": item.split,
        });
        if let Value::Object(map) = &mut out {
            if config.is_language {
                map.insert(
                    "language".into(),
                    json!(trainer_language(&config.domain.key)),
                );
            } else {
                map.insert("field".into(), json!(config.domain.key));
            }
        }
        // Deduplicated by id: a crash between a body and its decision can
        // leave a body twice; the later one is the decided one.
        rows.insert(id.to_string(), (item.split.clone(), out));
    }
    let train_prompts: BTreeSet<String> = rows
        .values()
        .filter(|(split, _)| split == "train")
        .filter_map(|(_, r)| r.get("prompt").and_then(Value::as_str).map(normalized))
        .collect();
    let mut overlap_dropped = Vec::new();
    rows.retain(|id, (split, r)| {
        let keep = split != "validation"
            || !r
                .get("prompt")
                .and_then(Value::as_str)
                .is_some_and(|p| train_prompts.contains(&normalized(p)));
        if !keep {
            overlap_dropped.push(id.clone());
        }
        keep
    });
    let train: Vec<&Value> = rows
        .values()
        .filter(|(s, _)| s == "train")
        .map(|(_, r)| r)
        .collect();
    let validation: Vec<&Value> = rows
        .values()
        .filter(|(s, _)| s == "validation")
        .map(|(_, r)| r)
        .collect();
    ensure!(
        !train.is_empty(),
        "{} has no accepted training rows ({} accepted, {} validation): nothing to pack",
        config.domain.id(),
        accepted.len(),
        validation.len()
    );
    let dir = super::pack_dir(config.run_dir, config.domain);
    std::fs::create_dir_all(&dir).with_context(|| format!("create {}", dir.display()))?;
    crate::provenance::write_jsonl(&dir.join("train.jsonl"), &train)?;
    crate::provenance::write_jsonl(&dir.join("validation.jsonl"), &validation)?;
    let curriculum = super::curriculum_dir(config.run_dir, config.domain).join("items.jsonl");
    let digest = |p: &Path| -> Result<Value> {
        if p.is_file() {
            let (size, sha256) = crate::provenance::sha256_file(p)?;
            Ok(json!({"path": p.display().to_string(), "size": size, "sha256": sha256}))
        } else {
            Ok(Value::Null)
        }
    };
    super::write_json(
        &dir.join("manifest.json"),
        &json!({
            "format": PACK_FORMAT,
            "domain": config.domain.id(),
            "trace_format": "LanguageBatch traces (prompt, completion, language|field)",
            "inputs": {
                "accepted": digest(&accepted_path)?,
                "decisions": digest(&verified.join("decisions.jsonl"))?,
                "curriculum": digest(&curriculum)?,
            },
            "rows": {"train": train.len(), "validation": validation.len()},
        }),
    )?;
    let lock = lock_dir(
        &dir,
        &format!("pack-{}", config.domain.job_suffix()),
        None,
        &LockOptions {
            include_ids: true,
            ignore: UNLOCKED.iter().map(|s| (*s).to_string()).collect(),
        },
    )?;
    super::write_json(
        &dir.join("pack.lock.json"),
        &serde_json::to_value(&lock).context("serialize pack lock")?,
    )?;
    let coverage = coverage(
        config,
        &train,
        &validation,
        not_in_curriculum,
        &overlap_dropped,
    );
    super::write_json(&dir.join("coverage.json"), &coverage)?;
    super::write_json(
        &dir.join("DONE.json"),
        &json!({"format": PACK_FORMAT, "domain": config.domain.id(),
                "train": train.len(), "validation": validation.len()}),
    )?;
    Ok(coverage)
}

fn split_stats(rows: &[&Value]) -> Value {
    let mut kinds: BTreeMap<String, usize> = BTreeMap::new();
    let mut verification: BTreeMap<String, usize> = BTreeMap::new();
    let mut families = BTreeSet::new();
    let mut prompt_bytes = 0usize;
    let mut completion_bytes = 0usize;
    for r in rows {
        let text = |k: &str| r.get(k).and_then(Value::as_str).unwrap_or("").to_string();
        *kinds.entry(text("task_kind")).or_insert(0) += 1;
        let v = text("verification");
        let class = v.split(':').next().unwrap_or("").to_string();
        *verification.entry(class).or_insert(0) += 1;
        families.insert(text("family"));
        prompt_bytes += text("prompt").len();
        completion_bytes += text("completion").len();
    }
    json!({
        "rows": rows.len(),
        "families": families.len(),
        "by_task_kind": kinds,
        "by_verification": verification,
        "prompt_bytes": prompt_bytes,
        "completion_bytes": completion_bytes,
    })
}

fn coverage(
    config: &Config<'_>,
    train: &[&Value],
    validation: &[&Value],
    not_in_curriculum: usize,
    overlap_dropped: &[String],
) -> Value {
    let fam = |rows: &[&Value]| -> BTreeSet<String> {
        rows.iter()
            .filter_map(|r| r.get("family").and_then(Value::as_str).map(str::to_string))
            .collect()
    };
    let crossing: Vec<String> = fam(train).intersection(&fam(validation)).cloned().collect();
    let planned: BTreeMap<String, BTreeMap<String, usize>> =
        config.items.iter().fold(BTreeMap::new(), |mut acc, i| {
            *acc.entry(i.split.clone())
                .or_default()
                .entry(i.task_kind.clone())
                .or_insert(0) += 1;
            acc
        });
    let kinds: BTreeSet<&str> = config.items.iter().map(|i| i.task_kind.as_str()).collect();
    let present = |rows: &[&Value]| -> BTreeSet<String> {
        rows.iter()
            .filter_map(|r| {
                r.get("task_kind")
                    .and_then(Value::as_str)
                    .map(str::to_string)
            })
            .collect()
    };
    let (train_kinds, val_kinds) = (present(train), present(validation));
    let missing_train: Vec<&str> = kinds
        .iter()
        .copied()
        .filter(|k| !train_kinds.contains(*k))
        .collect();
    let missing_val: Vec<&str> = kinds
        .iter()
        .copied()
        .filter(|k| !val_kinds.contains(*k))
        .collect();
    json!({
        "format": PACK_FORMAT,
        "domain": config.domain.id(),
        "planned_items_by_split_and_kind": planned,
        "train": split_stats(train),
        "validation": split_stats(validation),
        "families_crossing_splits": crossing,
        "validation_rows_dropped_for_prompt_overlap": overlap_dropped,
        "accepted_rows_not_in_curriculum": not_in_curriculum,
        "task_kinds_missing_from_train": missing_train,
        "task_kinds_missing_from_validation": missing_val,
        "note": "verification classes: run-passed/compile-passed/syntax-passed were executed or \
                 checked in the sandbox; policy-only (prose) and unverified (no toolchain on this \
                 host) passed the policy, secret and AntiCheat filters only",
    })
}
