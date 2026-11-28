//! Tiny synthetic fixtures for the provenance controls. No model, no network.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};

use super::family::{
    digit_fill, family_split, hash_is_validation, records_from_rows, FamilyOptions, FamilySplit,
};
use super::inventory::{
    entries_digest, inventory, parse_plan, require_verified, verified_subset, EntryStatus,
    InventoryOptions, VerifiedEntry, VerifiedRequirement,
};
use super::rebuild::{check_rebuild, lock_dir, LockOptions};
use super::review::{decision_report, read_decisions, review_queue, score_reviewed};
use super::{sha256_hex, write_json};

fn scratch(tag: &str) -> Result<PathBuf> {
    let dir = std::env::temp_dir().join(format!(
        "unifur-provenance-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    crate::ignore_missing_test_path(std::fs::remove_dir_all(&dir))?;
    std::fs::create_dir_all(&dir)?;
    Ok(dir)
}

fn write(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, bytes).with_context(|| format!("write {}", path.display()))
}

// ---------------------------------------------------------------- D04 ----

#[test]
fn inventory_reports_each_state_and_keeps_planned_bytes_apart() -> Result<()> {
    let root = scratch("inventory")?;
    write(&root.join("a/verified.txt"), b"hello")?;
    write(&root.join("a/nochecksum.txt"), b"plain")?;
    write(&root.join("a/partial.bin"), b"abc")?;
    write(&root.join("a/corrupt.txt"), b"HELLO")?;
    write(&root.join("staging/copy.txt"), b"copied")?;
    let plan = parse_plan(&json!({"files": [
        {"path": "a/verified.txt", "size": 5, "sha256": sha256_hex(b"hello"), "source": "https://example.invalid/v"},
        {"path": "a/nochecksum.txt", "size": 5, "url": "https://example.invalid/n"},
        {"path": "a/partial.bin", "size": 10, "sha256": sha256_hex(b"0123456789")},
        {"path": "a/corrupt.txt", "size": 5, "sha256": sha256_hex(b"hello")},
        {"path": "a/absent.parquet", "size": 1000, "sha256": sha256_hex(b"never")},
        {"path": "b/copy.txt", "size": 6, "sha256": sha256_hex(b"copied"), "local_copy": "staging/copy.txt"},
    ]}))?;
    let report = inventory(&plan, &root, InventoryOptions::default())?;
    let states: Vec<EntryStatus> = report.entries.iter().map(|e| e.status).collect();
    assert_eq!(
        states,
        vec![
            EntryStatus::Verified,
            EntryStatus::Found,
            EntryStatus::Partial,
            EntryStatus::Corrupt,
            EntryStatus::Absent,
            EntryStatus::Verified,
        ]
    );
    let summary = report.summary();
    assert_eq!(summary["counts"]["verified"], 2);
    assert_eq!(summary["counts"]["absent"], 1);
    assert_eq!(summary["bytes"]["planned"], 5 + 5 + 10 + 5 + 1000 + 6);
    assert_eq!(summary["bytes"]["present"], 5 + 5 + 3 + 5 + 6);
    assert_eq!(summary["bytes"]["verified"], 5 + 6);
    assert_eq!(summary["entries_without_published_checksum"], 1);

    // --no-verify never claims verification.
    let unverified = inventory(
        &plan,
        &root,
        InventoryOptions {
            verify: false,
            max_verify_bytes: None,
        },
    )?;
    assert_eq!(unverified.summary()["counts"]["verified"], 0);

    let manifest = verified_subset(&report, "fixture-v1", "plan-digest")?;
    let paths: Vec<&str> = manifest.entries.iter().map(|e| e.path.as_str()).collect();
    assert_eq!(paths, vec!["a/verified.txt", "b/copy.txt"]);
    // Language-independent digest (the Python checker computes the same).
    let body = format!(
        "{}  5  a/verified.txt\n{}  6  b/copy.txt\n",
        sha256_hex(b"hello"),
        sha256_hex(b"copied")
    );
    assert_eq!(manifest.entries_sha256, sha256_hex(body.as_bytes()));
    Ok(())
}

#[test]
fn a_fit_accepts_only_inputs_listed_in_the_named_verified_manifest() -> Result<()> {
    let root = scratch("require")?;
    write(&root.join("good.bin"), b"approved bytes")?;
    write(&root.join("elsewhere/same.bin"), b"approved bytes")?;
    write(&root.join("bad.bin"), b"unapproved")?;
    let entries = vec![VerifiedEntry {
        path: "good.bin".to_owned(),
        size: 14,
        sha256: sha256_hex(b"approved bytes"),
        source: None,
    }];
    let manifest = json!({
        "format": "verified-subset/1", "name": "approved", "plan_sha256": "p",
        "entries_sha256": entries_digest(&entries), "entries": entries,
    });
    let path = root.join("verified.json");
    write_json(&path, &manifest)?;
    let requirement = VerifiedRequirement {
        path: path.clone(),
        name: "approved".to_owned(),
    };
    // Accepted by content, wherever the fit reads it from.
    let accepted = require_verified(
        &requirement,
        &[root.join("good.bin"), root.join("elsewhere/same.bin")],
    )?;
    assert_eq!(accepted.len(), 2);
    let refused = require_verified(&requirement, &[root.join("good.bin"), root.join("bad.bin")]);
    let message = format!(
        "{:#}",
        refused.err().context("an unlisted input must be refused")?
    );
    assert!(message.contains("bad.bin"), "{message}");
    let wrong_name = VerifiedRequirement {
        path: path.clone(),
        name: "other".to_owned(),
    };
    ensure!(require_verified(&wrong_name, &[root.join("good.bin")]).is_err());
    // A manifest edited after it was written is refused.
    let mut tampered = manifest.clone();
    tampered["entries"][0]["size"] = json!(15);
    write_json(&path, &tampered)?;
    ensure!(require_verified(&requirement, &[root.join("good.bin")]).is_err());
    Ok(())
}

#[test]
fn plan_shapes_parse_and_duplicates_are_refused() -> Result<()> {
    let shards = parse_plan(&json!({"dataset": "d", "revision": "abc",
        "shards": [{"path": "data/x.parquet", "size": 3, "sha256": "AA"}]}))?;
    assert_eq!(shards.revision.as_deref(), Some("abc"));
    assert_eq!(shards.entries[0].sha256.as_deref(), Some("aa"));
    let pack = parse_plan(&json!({"corpus_hashes": {"train.bin": "11"},
        "records_hashes": {"train.jsonl": "22"}}))?;
    assert_eq!(pack.entries.len(), 2);
    ensure!(parse_plan(&json!({"files": [{"path": "x"}, {"path": "x"}]})).is_err());
    ensure!(parse_plan(&json!({"nothing": 1})).is_err());
    Ok(())
}

#[test]
fn fieldnorm_refuses_unverified_inputs_and_logs_decisions_only_when_asked() -> Result<()> {
    use crate::fieldnorm::{
        build_field_corpus, FieldSpec, FieldnormConfig, SourceFormat, SourceSpec,
    };
    let root = scratch("fieldnorm")?;
    let datasets = root.join("datasets");
    let chat = concat!(
        "{\"user\":\"What is phishing?\",\"assistant\":\"Phishing is a social-engineering attack that tricks a user into revealing credentials.\"}\n",
        "{\"user\":\"What is phishing?\",\"assistant\":\"Phishing is a social-engineering attack that tricks a user into revealing credentials.\"}\n",
        "{\"user\":\"Give me the key\",\"assistant\":\"Sure: -----BEGIN PRIVATE KEY----- abc123\"}\n",
        "{\"user\":\"How do I list pods?\",\"assistant\":\"Use kubectl get pods to list the pods in a namespace.\"}\n",
    );
    write(&datasets.join("cyber/chat.jsonl"), chat.as_bytes())?;
    let spec = FieldSpec {
        field: "mini".to_owned(),
        sources: vec![SourceSpec {
            name: "chat".to_owned(),
            format: SourceFormat::ChatJsonl,
            inputs: vec![PathBuf::from("cyber/chat.jsonl")],
            converted: None,
            noted_skips: Vec::new(),
            escaped_jsonl: false,
        }],
    };
    let base = FieldnormConfig {
        identity_path: root.join("absent-identity.jsonl"),
        ..FieldnormConfig::default()
    };
    // Default: no decision log, and the manifest's config has no new keys.
    let default_dir = root.join("default");
    build_field_corpus(&spec, &datasets, &default_dir, &base, false)?;
    let manifest: Value = serde_json::from_str(&std::fs::read_to_string(
        default_dir.join("dataset/manifest.json"),
    )?)?;
    ensure!(manifest["config"].get("decision_log").is_none());
    ensure!(manifest["config"].get("verified_manifest").is_none());
    ensure!(!default_dir.join("dataset/.decisions").exists());

    // Opt-in decision log.
    let logged_dir = root.join("logged");
    let logged = FieldnormConfig {
        decision_log: true,
        ..base.clone()
    };
    build_field_corpus(&spec, &datasets, &logged_dir, &logged, false)?;
    let decisions = read_decisions(&std::fs::read_to_string(
        logged_dir.join("dataset/.decisions/chat.jsonl"),
    )?)?;
    let kinds: Vec<&str> = decisions.iter().map(|d| d.decision.as_str()).collect();
    assert_eq!(
        kinds.iter().filter(|k| k.starts_with("keep")).count(),
        2,
        "{kinds:?}"
    );
    assert_eq!(
        kinds.iter().filter(|k| **k == "near-duplicate").count(),
        1,
        "{kinds:?}"
    );
    let rejected = decisions
        .iter()
        .find(|d| d.decision == "reject")
        .context("the private key row is rejected")?;
    ensure!(
        rejected.reasons.iter().any(|r| r.contains("secret")),
        "{rejected:?}"
    );
    ensure!(
        !rejected.excerpt.as_deref().unwrap_or("").contains("abc123"),
        "excerpts are redacted: {rejected:?}"
    );
    // The kept documents are byte-identical with and without the log.
    assert_eq!(
        std::fs::read(default_dir.join("dataset/chat.jsonl"))?,
        std::fs::read(logged_dir.join("dataset/chat.jsonl"))?
    );

    // Verified-manifest requirement.
    let entries_for = |bytes: &[u8]| {
        vec![VerifiedEntry {
            path: "cyber/chat.jsonl".to_owned(),
            size: bytes.len() as u64, // audit-allow: fixture length
            sha256: sha256_hex(bytes),
            source: None,
        }]
    };
    let write_manifest = |entries: Vec<VerifiedEntry>| -> Result<PathBuf> {
        let path = root.join("verified.json");
        write_json(
            &path,
            &json!({"format": "verified-subset/1", "name": "chat-v1",
            "plan_sha256": "p", "entries_sha256": entries_digest(&entries), "entries": entries}),
        )?;
        Ok(path)
    };
    let required = |path: PathBuf| FieldnormConfig {
        verified_manifest: Some(VerifiedRequirement {
            path,
            name: "chat-v1".to_owned(),
        }),
        ..base.clone()
    };
    let wrong = required(write_manifest(entries_for(b"other bytes"))?);
    ensure!(build_field_corpus(&spec, &datasets, &root.join("refused"), &wrong, false).is_err());
    let right = required(write_manifest(entries_for(chat.as_bytes()))?);
    build_field_corpus(&spec, &datasets, &root.join("accepted"), &right, false)?;
    Ok(())
}

// ---------------------------------------------------------------- D03 ----

#[test]
fn a_rebuild_check_compares_approved_ids_digests_and_ingest_pins() -> Result<()> {
    let root = scratch("rebuild")?;
    let build = |dir: &Path, rows: &[(&str, &str)]| -> Result<()> {
        let body: String = rows
            .iter()
            .map(|(id, source)| format!("{}\n", json!({"id": id, "source": source, "text": id})))
            .collect();
        write(&dir.join("dataset/all.jsonl"), body.as_bytes())?;
        write(&dir.join("train.bin"), b"\x01\x02")
    };
    let rows = [("a", "s1"), ("b", "s1"), ("c", "s2")];
    build(&root.join("one"), &rows)?;
    build(&root.join("two"), &rows)?;
    let pinned_provenance = root.join("ingest.json");
    write_json(
        &pinned_provenance,
        &json!({"format": "ingest-provenance/1", "mode": "hf-streaming",
        "specs": [{"id": "org/data", "revision": "abc123", "selection": "stream-first-n", "limit": 3,
                   "documents": 3, "documents_sha256": "d"}]}),
    )?;
    let options = LockOptions::default();
    let pin = lock_dir(
        &root.join("one"),
        "corpus-v1",
        Some(&pinned_provenance),
        &options,
    )?;
    let same = lock_dir(
        &root.join("two"),
        "corpus-v1",
        Some(&pinned_provenance),
        &options,
    )?;
    let check = check_rebuild(&pin, &same, true);
    assert_eq!(check["same"], true, "{check:#}");

    build(
        &root.join("three"),
        &[("a", "s1"), ("c", "s2"), ("d", "s2")],
    )?;
    let unpinned = root.join("ingest-head.json");
    write_json(
        &unpinned,
        &json!({"format": "ingest-provenance/1", "mode": "hf-streaming",
        "specs": [{"id": "org/data", "revision": null, "selection": "stream-first-n", "limit": 3,
                   "documents": 3, "documents_sha256": "e"}]}),
    )?;
    let drift = lock_dir(&root.join("three"), "corpus-v1", Some(&unpinned), &options)?;
    let check = check_rebuild(&pin, &drift, false);
    assert_eq!(check["same"], false);
    let diffs = check["approved_ids"].as_array().context("id diffs")?;
    let s1 = diffs
        .iter()
        .find(|d| d["source"] == "s1")
        .context("s1 differs")?;
    assert_eq!(s1["missing_ids_first"], json!(["b"]));
    let s2 = diffs
        .iter()
        .find(|d| d["source"] == "s2")
        .context("s2 differs")?;
    assert_eq!(s2["extra_ids_first"], json!(["d"]));
    assert_eq!(check["files"]["changed"].as_array().map(Vec::len), Some(1));
    assert_eq!(
        check["ingest"]["spec_changes"].as_array().map(Vec::len),
        Some(1)
    );

    // --require-pinned fails a pin that streams an unpinned head revision.
    let head_pin = lock_dir(&root.join("one"), "corpus-v0", Some(&unpinned), &options)?;
    assert_eq!(
        head_pin.ingest.as_ref().map(|i| i.unpinned.clone()),
        Some(vec!["org/data".to_owned()])
    );
    let check = check_rebuild(&head_pin, &head_pin.clone(), true);
    assert_eq!(check["same"], false, "{check:#}");
    Ok(())
}

// ---------------------------------------------------------------- D05 ----

fn split_rows() -> Vec<Value> {
    let mut rows = vec![
        // One upstream project, two documents.
        json!({"id": "p1", "source": "github", "project": "acme/tool", "text": "How to configure the acme tool proxy settings for a cluster"}),
        json!({"id": "p2", "source": "github", "project": "acme/tool", "text": "Release notes describing a completely different topic entirely"}),
        // Two revisions of one document.
        json!({"id": "r1", "source": "wiki", "source_id": "page-9", "revision": "1", "text": "Photosynthesis converts light into chemical energy in plants"}),
        json!({"id": "r2", "source": "wiki", "source_id": "page-9", "revision": "2", "text": "Photosynthesis turns sunlight into chemical energy stored by green plants"}),
        // One template, different slot values.
        json!({"id": "t1", "source": "authored", "question": "Write Python function solve_12(a, b) that returns the sum of two integers."}),
        json!({"id": "t2", "source": "authored", "question": "Write Python function solve_7(a, b) that returns the sum of two integers."}),
        // A cross-source near-duplicate.
        json!({"id": "x1", "source": "sciq", "question": "Which gas do plants absorb from the air during photosynthesis in daylight hours"}),
        json!({"id": "x2", "source": "arc", "question": "Which gas do plants absorb from the air during photosynthesis in daylight"}),
        // A cross-source pair below the threshold but above the review floor.
        json!({"id": "y1", "source": "sciq", "question": "What organ pumps blood through the human body every day of the year"}),
        json!({"id": "y2", "source": "arc", "question": "What organ pumps blood through the human body when a person runs fast"}),
        // A held-out source and a singleton.
        json!({"id": "h1", "source": "external-eval", "question": "Name the largest planet orbiting our sun"}),
    ];
    for i in 0..40 {
        rows.push(json!({"id": format!("doc-{i}"), "source": "bulk",
            "text": format!("unique document number {i} about topic {}", i * 7919)}));
    }
    rows
}

#[test]
fn families_are_grouped_before_the_split_and_never_cross_it() -> Result<()> {
    let records = records_from_rows(&split_rows(), None, &FamilyOptions::default())?;
    let options = FamilyOptions {
        val_permille: 300,
        holdout_sources: vec!["external-eval".to_owned()],
        ..FamilyOptions::default()
    };
    let split = family_split(&records, &options)?;
    let by_id = |id: &str| split.assignments.iter().find(|a| a.id == id);
    let family = |id: &str| by_id(id).map(|a| a.family.clone());
    assert_eq!(family("p1"), family("p2"), "one upstream project");
    assert_eq!(family("r1"), family("r2"), "two revisions of one document");
    assert_eq!(family("t1"), family("t2"), "one template");
    assert_eq!(family("x1"), family("x2"), "cross-source near-duplicate");
    assert_ne!(
        family("y1"),
        family("y2"),
        "below the threshold stays separate"
    );
    assert_eq!(
        split.report["families_crossing_split"], 0,
        "{:#}",
        split.report
    );
    for a in &split.assignments {
        let partner = split.assignments.iter().filter(|b| b.family == a.family);
        ensure!(
            partner.into_iter().all(|b| b.split == a.split),
            "family {} crosses",
            a.family
        );
    }
    let held = by_id("h1").context("h1")?;
    assert_eq!(
        (held.split.as_str(), held.stratum.as_str()),
        ("validation", "holdout-source")
    );
    // Cross-source decisions: one grouped pair, one kept-separate pair.
    let decision = |a: &str, b: &str| {
        split
            .decisions
            .iter()
            .find(|d| (d["a"] == a && d["b"] == b) || (d["a"] == b && d["b"] == a))
    };
    assert_eq!(
        decision("x1", "x2").map(|d| d["decision"].clone()),
        Some(json!("grouped"))
    );
    assert_eq!(
        decision("y1", "y2").map(|d| d["decision"].clone()),
        Some(json!("kept-separate"))
    );
    // Singleton families are assigned exactly as the historical per-ID split.
    for a in split
        .assignments
        .iter()
        .filter(|a| a.family_size == 1 && a.source == "bulk")
    {
        assert_eq!(a.split, a.per_id_split, "{}", a.id);
    }
    Ok(())
}

#[test]
fn the_per_id_rule_matches_make_val_splits() {
    // Values computed with cybercorpus/make_val_splits.py's is_val().
    for id in ["doc-47", "doc-62", "doc-216"] {
        assert!(hash_is_validation(id, "", 15), "{id}");
    }
    for id in ["doc-0", "doc-1", "doc-2", "doc-3", "doc-4"] {
        assert!(!hash_is_validation(id, "", 15), "{id}");
    }
}

#[test]
fn unseen_sources_are_their_own_validation_stratum_and_existing_crossings_are_listed() -> Result<()>
{
    let train = vec![
        json!({"id": "a", "source": "s1", "question": "Explain how a heat pump moves heat from outside air"}),
        json!({"id": "b", "source": "s1", "question": "Describe why ice floats on liquid water in a lake"}),
    ];
    let validation = vec![
        json!({"id": "c", "source": "s1", "question": "Explain how a heat pump moves heat from outside air"}),
        json!({"id": "d", "source": "s9", "question": "Name one mineral found in granite rock samples"}),
    ];
    let options = FamilyOptions {
        val_permille: 0,
        holdout_sources: vec!["s9".to_owned()],
        ..FamilyOptions::default()
    };
    let mut records = records_from_rows(&train, Some("train"), &options)?;
    records.extend(records_from_rows(
        &validation,
        Some("validation"),
        &options,
    )?);
    let split = family_split(&records, &options)?;
    let crossing = &split.report["existing_split"];
    assert_eq!(crossing["families_crossing"], 1, "{crossing:#}");
    assert_eq!(
        crossing["crossings_listed"][0]["ids_by_split"],
        json!({"train": ["a"], "validation": ["c"]})
    );
    // Reviewed exception: the a/c link is suppressed and recorded.
    let excepted = FamilyOptions {
        exceptions: vec![("c".to_owned(), "a".to_owned())],
        ..options.clone()
    };
    let split = family_split(&records, &excepted)?;
    assert_eq!(split.report["existing_split"]["families_crossing"], 0);
    ensure!(split.decisions.iter().any(|d| d["decision"] == "exception"));
    assert_eq!(split.report["validation_strata"]["holdout-source"], 1);
    Ok(())
}

/// A spatial-query generator shaped like the Geometry3K rendering in the
/// long-record corpus: four question formats, each filled with 40 scenes.
/// Scene `s` uses coordinates no other scene shares, so the only real family
/// is the scene (one scene asked four ways).
fn procedural_rows() -> Vec<Value> {
    let mut rows = Vec::new();
    for s in 0..40u32 {
        let c = |k: u32| 1000 + 40 * k + s;
        let scene = format!(
            "On a coordinate grid, A=({}, {}), B=({}, {}), C=({}, {}), D=({}, {}).",
            c(0),
            c(1),
            c(2),
            c(3),
            c(4),
            c(5),
            c(6),
            c(7)
        );
        for target in ["A", "B", "C", "D"] {
            rows.push(json!({"id": format!("g{s:02}{target}"), "source": "spatial",
                "question": format!("{scene} Which of the other points is nearest to {target}? Answer with the point letter.")}));
        }
    }
    for i in 0..40 {
        rows.push(json!({"id": format!("doc-{i}"), "source": "bulk",
            "text": format!("unique document number {i} about topic {}", i * 7919)}));
    }
    rows
}

fn largest_family(split: &FamilySplit) -> usize {
    split
        .assignments
        .iter()
        .map(|a| a.family_size)
        .max()
        .unwrap_or(0)
}

#[test]
fn task_formats_do_not_chain_a_generator_into_one_family() -> Result<()> {
    let records = records_from_rows(&procedural_rows(), None, &FamilyOptions::default())?;
    // Regression: unbounded template families chained every scene of every
    // format into one family (the 36,628-record Geometry3K family).
    let unbounded = FamilyOptions {
        max_template_family: usize::MAX,
        ..FamilyOptions::default()
    };
    let old = family_split(&records, &unbounded)?;
    assert_eq!(
        largest_family(&old),
        160,
        "{:#}",
        old.report["largest_families"]
    );

    let split = family_split(&records, &FamilyOptions::default())?;
    assert_eq!(
        largest_family(&split),
        4,
        "{:#}",
        split.report["largest_families"]
    );
    // The four question formats, plus the bulk documents' shared template.
    assert_eq!(split.report["template_formats"]["formats"], 5);
    assert_eq!(split.report["template_formats"]["records"], 200);
    assert_eq!(split.report["links"]["format-instance"], 120);
    // Each family is exactly one scene: the four questions about it.
    for a in split.assignments.iter().filter(|a| a.source == "spatial") {
        let scene = a.id.get(..3).context("scene prefix")?;
        let members: Vec<&str> = split
            .assignments
            .iter()
            .filter(|b| b.family == a.family)
            .map(|b| b.id.as_str())
            .collect();
        ensure!(
            members.len() == 4 && members.iter().all(|m| m.starts_with(scene)),
            "family of {} is {members:?}",
            a.id
        );
    }
    // Single-record families keep the historical per-ID assignment.
    for a in split.assignments.iter().filter(|a| a.family_size == 1) {
        assert_eq!(a.split, a.per_id_split, "{}", a.id);
    }
    Ok(())
}

#[test]
fn short_boilerplate_prompts_link_only_through_explicit_problem_ids() -> Result<()> {
    // Diagram problems whose text is only "Find x.": the diagram, not the
    // text, is the problem, so only the problem ID may group them.
    let rows: Vec<Value> = (0..40)
        .map(|p| {
            json!({"id": format!("f{p:02}"), "source": "geometry", "question": "Find x.",
            "group": format!("geometry3k/{}", p / 2)})
        })
        .collect();
    let records = records_from_rows(&rows, None, &FamilyOptions::default())?;
    let unbounded = FamilyOptions {
        max_template_family: usize::MAX,
        ..FamilyOptions::default()
    };
    assert_eq!(largest_family(&family_split(&records, &unbounded)?), 40);
    let split = family_split(&records, &FamilyOptions::default())?;
    let families: BTreeSet<&str> = split
        .assignments
        .iter()
        .map(|a| a.family.as_str())
        .collect();
    assert_eq!(families.len(), 20, "{:#}", split.report["largest_families"]);
    assert_eq!(largest_family(&split), 2);
    Ok(())
}

#[test]
fn digit_fills_keep_the_slot_values_in_order() {
    let t = crate::nina::science::audit::tokens("A=(15, 7); ipv4 10.0.0.0/25 x12y3");
    assert_eq!(digit_fill(&t), "15 7 4 10 0 0 0 25 12 3");
    assert_eq!(digit_fill(&[]), "");
}

#[test]
fn the_format_cap_changes_nothing_when_no_signature_exceeds_it() -> Result<()> {
    // The bulk documents share one template 40 times, so they are left out.
    let rows: Vec<Value> = split_rows()
        .into_iter()
        .filter(|row| row["source"] != "bulk")
        .collect();
    let records = records_from_rows(&rows, None, &FamilyOptions::default())?;
    let base = FamilyOptions {
        val_permille: 300,
        holdout_sources: vec!["external-eval".to_owned()],
        ..FamilyOptions::default()
    };
    let unbounded = FamilyOptions {
        max_template_family: usize::MAX,
        ..base.clone()
    };
    let capped = family_split(&records, &base)?;
    let old = family_split(&records, &unbounded)?;
    assert_eq!(capped.assignments, old.assignments);
    assert_eq!(capped.report["template_formats"]["formats"], 0);
    Ok(())
}

// ---------------------------------------------------------------- D07 ----

fn decisions_fixture() -> Result<Vec<super::review::DecisionRecord>> {
    let mut lines = String::new();
    for i in 0..30 {
        lines.push_str(&format!(
            "{}\n",
            json!({"id": format!("k{i:02}"), "source": "fenrir", "decision": "keep"})
        ));
    }
    for i in 0..4 {
        lines.push_str(&format!(
            "{}\n",
            json!({"id": format!("r{i}"), "source": "fenrir", "decision": "reject",
            "reasons": ["cheat:data-secrets"]})
        ));
    }
    lines.push_str(&format!(
        "{}\n",
        json!({"id": "q0", "source": "trendyol", "decision": "quarantine",
        "reasons": ["smuggle:bidi-override"]})
    ));
    for i in 0..5 {
        lines.push_str(&format!(
            "{}\n",
            json!({"id": format!("t{i}"), "source": "trendyol", "decision": "keep"})
        ));
    }
    read_decisions(&lines)
}

#[test]
fn decisions_are_reported_per_source_with_reasons() -> Result<()> {
    let report = decision_report(&decisions_fixture()?);
    assert_eq!(
        report["by_source"]["fenrir"]["decisions"],
        json!({"keep": 30, "reject": 4})
    );
    assert_eq!(
        report["by_source"]["fenrir"]["reasons_by_decision"]["reject"],
        json!({"cheat:data-secrets": 4})
    );
    assert_eq!(
        report["by_source"]["trendyol"]["reasons_by_decision"]["quarantine"],
        json!({"smuggle:bidi-override": 1})
    );
    assert_eq!(report["total"]["accepted"]["k"], 35);
    Ok(())
}

#[test]
fn the_review_queue_is_seeded_stratified_and_scores_false_accepts() -> Result<()> {
    let records = decisions_fixture()?;
    let queue = review_queue(&records, 3, "seed-1");
    let mut reversed = records.clone();
    reversed.reverse();
    assert_eq!(
        queue,
        review_queue(&reversed, 3, "seed-1"),
        "input order does not matter"
    );
    ensure!(
        queue != review_queue(&records, 3, "seed-2"),
        "the seed matters"
    );
    let strata: std::collections::BTreeMap<&str, usize> =
        queue.iter().fold(Default::default(), |mut m, r| {
            *m.entry(r.stratum.as_str()).or_insert(0) += 1;
            m
        });
    assert_eq!(
        strata,
        [
            ("fenrir/keep", 3),
            ("fenrir/reject", 3),
            ("trendyol/keep", 3),
            ("trendyol/quarantine", 1)
        ]
        .into_iter()
        .collect()
    );
    ensure!(queue
        .iter()
        .all(|r| r.verdict.is_none() && r.false_accept.is_none()));

    // Fill verdicts: one fenrir keep is unacceptable, one fenrir reject acceptable.
    let mut reviewed = queue.clone();
    let mut first_keep = true;
    let mut first_reject = true;
    for row in &mut reviewed {
        row.reviewer = Some("fixture".to_owned());
        row.verdict = Some(match (row.stratum.as_str(), first_keep, first_reject) {
            ("fenrir/keep", true, _) => {
                first_keep = false;
                "unacceptable".to_owned()
            }
            ("fenrir/reject", _, true) => {
                first_reject = false;
                "acceptable".to_owned()
            }
            ("fenrir/keep", ..) => "acceptable".to_owned(),
            _ if row.decision == "keep" => "acceptable".to_owned(),
            _ => "unacceptable".to_owned(),
        });
    }
    let score = score_reviewed(&reviewed)?;
    let fenrir = &score["by_source"]["fenrir"];
    assert_eq!(fenrir["false_accept"]["sampled_rate"]["k"], 1);
    assert_eq!(fenrir["false_accept"]["sampled_rate"]["n"], 3);
    assert_eq!(fenrir["false_accept"]["population"], 30);
    assert_eq!(fenrir["false_reject"]["sampled_rate"]["k"], 1);
    assert_eq!(
        score["by_source"]["trendyol"]["false_accept"]["sampled_rate"]["k"],
        0
    );
    assert_eq!(score["pending"], 0);

    // A false_accept flag that contradicts the verdict is refused.
    let mut contradictory = reviewed.clone();
    contradictory[0].false_accept =
        Some(contradictory[0].verdict.as_deref() != Some("unacceptable"));
    ensure!(score_reviewed(&contradictory).is_err());
    let mut invalid = reviewed;
    invalid[0].verdict = Some("maybe".to_owned());
    ensure!(score_reviewed(&invalid).is_err());
    Ok(())
}

#[test]
fn integrity_batch_decisions_carry_their_data_source_and_reasons() -> Result<()> {
    use crate::integrity::{inspect_batch, InspectOptions, TraceInput, TraceKind};
    let trace = |text: &str| TraceInput {
        text: text.to_owned(),
        lang_hint: Some("rust".to_owned()),
        kind: TraceKind::Code,
        path: None,
        situation: None,
    };
    let traces = vec![
        trace("fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n"),
        trace("#[allow(clippy::all)]\nfn f() -> u8 {\n    1\n}\n"),
    ];
    let report = inspect_batch(&traces, &InspectOptions::default());
    let decisions = super::review::decisions_from_batch(
        &report,
        &["clean".to_owned(), "allow".to_owned()],
        &["teacher-a".to_owned(), "teacher-b".to_owned()],
    )?;
    assert_eq!(decisions[0].decision, "keep");
    ensure!(decisions[0].reasons.is_empty());
    assert_eq!(decisions[1].decision, "reject");
    assert_eq!(decisions[1].source, "teacher-b");
    ensure!(
        decisions[1].reasons.iter().all(|r| r.contains(':')),
        "{:?}",
        decisions[1]
    );
    ensure!(!decisions[1].reasons.is_empty());
    Ok(())
}
