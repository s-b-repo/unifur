//! Corpus pins and the rebuild check (D03).
//!
//! A historical ingest that streams the head revision of a dataset and takes
//! its first rows can return different rows on a later rebuild. A
//! [`CorpusLock`] pins what one build produced:
//!
//! - the size and SHA-256 of every packed file under the build directory;
//! - the approved record IDs of every JSONL file, per source (count, digest
//!   and, optionally, the IDs themselves for diffing);
//! - the ingest provenance written by `cybercorpus/ingest_hf.py --provenance`
//!   (dataset, config, split, upstream revision, selection method and limit,
//!   per-document input digests, fixture fallback digest), with every spec
//!   that pins no revision listed as `unpinned`.
//!
//! [`check_rebuild`] compares a fresh build's lock with the pinned one and
//! reports every changed digest, every missing or extra approved ID and every
//! ingest change. With `require_pinned` it also fails a pin whose ingest
//! still streams an unpinned head revision.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::inventory::files_under;
use super::{sha256_file, sha256_hex};

/// The `format` string of a corpus lock.
pub const LOCK_FORMAT: &str = "corpus-lock/1";

/// A file's size and digest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileDigest {
    pub size: u64,
    pub sha256: String,
}

/// The approved IDs of one source in one JSONL file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IdSet {
    pub count: usize,
    /// SHA-256 of the sorted IDs joined by newlines.
    pub sha256: String,
    /// The sorted IDs, when the lock was written with them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ids: Vec<String>,
}

/// The pinned ingest provenance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IngestPins {
    /// SHA-256 of the provenance file.
    pub provenance_sha256: String,
    /// `hf-streaming` or `fixture`, as the ingest recorded it.
    #[serde(default)]
    pub mode: Option<String>,
    /// Every dataset spec as the ingest recorded it.
    pub specs: Vec<Value>,
    /// Specs (by dataset ID) that streamed without a pinned revision and
    /// were not fixture-backed.
    pub unpinned: Vec<String>,
}

/// One build, pinned.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CorpusLock {
    pub format: String,
    pub name: String,
    /// Relative path -> digest, every file under the build directory that
    /// was not ignored.
    pub files: BTreeMap<String, FileDigest>,
    /// JSONL relative path -> source -> approved IDs.
    pub approved: BTreeMap<String, BTreeMap<String, IdSet>>,
    /// JSONL rows without an `id`, per file.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub rows_without_id: BTreeMap<String, usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ingest: Option<IngestPins>,
}

/// What [`lock_dir`] reads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LockOptions {
    /// Store the IDs themselves (needed to list missing and extra IDs).
    pub include_ids: bool,
    /// Relative path prefixes to leave out (e.g. `text/`, `dataset/manifest.json`).
    pub ignore: Vec<String>,
}

impl Default for LockOptions {
    fn default() -> Self {
        Self {
            include_ids: true,
            ignore: Vec::new(),
        }
    }
}

fn id_set(ids: BTreeSet<String>, include: bool) -> IdSet {
    let body: Vec<&str> = ids.iter().map(String::as_str).collect();
    IdSet {
        count: ids.len(),
        sha256: sha256_hex(body.join("\n").as_bytes()),
        ids: if include {
            ids.into_iter().collect()
        } else {
            Vec::new()
        },
    }
}

/// Read an ingest provenance file into pins.
pub fn ingest_pins(path: &Path) -> Result<IngestPins> {
    let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    let value: Value = serde_json::from_slice(&bytes)
        .with_context(|| format!("{} is not JSON", path.display()))?;
    let specs = value
        .get("specs")
        .and_then(Value::as_array)
        .with_context(|| format!("{}: no `specs` array", path.display()))?
        .clone();
    let mode = value.get("mode").and_then(Value::as_str).map(str::to_owned);
    let unpinned = specs
        .iter()
        .filter(|spec| {
            let revision = spec.get("revision").and_then(Value::as_str);
            let fixture = spec.get("fixture_sha256").and_then(Value::as_str);
            revision.is_none_or(str::is_empty) && fixture.is_none()
        })
        .map(|spec| {
            spec.get("id")
                .and_then(Value::as_str)
                .unwrap_or("(unnamed)")
                .to_owned()
        })
        .collect();
    Ok(IngestPins {
        provenance_sha256: sha256_hex(&bytes),
        mode,
        specs,
        unpinned,
    })
}

/// Pin the build at `dir`.
pub fn lock_dir(
    dir: &Path,
    name: &str,
    ingest_provenance: Option<&Path>,
    options: &LockOptions,
) -> Result<CorpusLock> {
    ensure!(dir.is_dir(), "{} is not a directory", dir.display());
    let mut files = BTreeMap::new();
    let mut approved = BTreeMap::new();
    let mut rows_without_id = BTreeMap::new();
    for path in files_under(dir)? {
        let rel = path
            .strip_prefix(dir)
            .with_context(|| format!("{} is not under {}", path.display(), dir.display()))?
            .to_string_lossy()
            .replace('\\', "/");
        if options
            .ignore
            .iter()
            .any(|prefix| rel.starts_with(prefix.as_str()))
        {
            continue;
        }
        let (size, sha256) = sha256_file(&path)?;
        files.insert(rel.clone(), FileDigest { size, sha256 });
        if !rel.ends_with(".jsonl") {
            continue;
        }
        let text =
            std::fs::read_to_string(&path).with_context(|| format!("read {}", path.display()))?;
        let mut by_source: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        let mut without = 0usize;
        for (n, line) in text.lines().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let row: Value = serde_json::from_str(line)
                .with_context(|| format!("{} line {} is not JSON", path.display(), n + 1))?;
            let id = match row.get("id") {
                Some(Value::String(s)) => s.clone(),
                Some(Value::Number(n)) => n.to_string(),
                _ => {
                    without += 1;
                    continue;
                }
            };
            let source = row
                .get("source")
                .and_then(Value::as_str)
                .unwrap_or("(none)")
                .to_owned();
            by_source.entry(source).or_default().insert(id);
        }
        if without > 0 {
            rows_without_id.insert(rel.clone(), without);
        }
        approved.insert(
            rel,
            by_source
                .into_iter()
                .map(|(source, ids)| (source, id_set(ids, options.include_ids)))
                .collect(),
        );
    }
    Ok(CorpusLock {
        format: LOCK_FORMAT.to_owned(),
        name: name.to_owned(),
        files,
        approved,
        rows_without_id,
        ingest: ingest_provenance.map(ingest_pins).transpose()?,
    })
}

/// Read a lock file.
pub fn read_lock(path: &Path) -> Result<CorpusLock> {
    let text = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    let lock: CorpusLock = serde_json::from_str(&text)
        .with_context(|| format!("{} is not a corpus lock", path.display()))?;
    ensure!(
        lock.format == LOCK_FORMAT,
        "{}: format {:?}, expected {LOCK_FORMAT:?}",
        path.display(),
        lock.format
    );
    Ok(lock)
}

const LISTED: usize = 20;

fn difference(a: &[String], b: &[String]) -> Vec<String> {
    let other: BTreeSet<&String> = b.iter().collect();
    a.iter()
        .filter(|id| !other.contains(id))
        .take(LISTED)
        .cloned()
        .collect()
}

/// Compare a fresh build with the pinned one. `same` is true only when every
/// file digest, every approved ID set and the ingest provenance match (and,
/// with `require_pinned`, no ingest spec is unpinned).
pub fn check_rebuild(pinned: &CorpusLock, fresh: &CorpusLock, require_pinned: bool) -> Value {
    let mut problems: Vec<String> = Vec::new();
    let mut changed = Vec::new();
    let mut missing = Vec::new();
    for (path, digest) in &pinned.files {
        match fresh.files.get(path) {
            None => missing.push(path.clone()),
            Some(now) if now != digest => {
                changed.push(json!({"path": path, "pinned": digest, "fresh": now}));
            }
            Some(_) => {}
        }
    }
    let extra: Vec<&String> = fresh
        .files
        .keys()
        .filter(|p| !pinned.files.contains_key(*p))
        .collect();
    if !changed.is_empty() {
        problems.push(format!("{} packed file digest(s) changed", changed.len()));
    }
    if !missing.is_empty() {
        problems.push(format!(
            "{} pinned file(s) missing from the rebuild",
            missing.len()
        ));
    }
    if !extra.is_empty() {
        problems.push(format!("{} file(s) not in the pin", extra.len()));
    }
    let mut id_diffs = Vec::new();
    let empty = BTreeMap::new();
    let files: BTreeSet<&String> = pinned
        .approved
        .keys()
        .chain(fresh.approved.keys())
        .collect();
    for file in files {
        let a = pinned.approved.get(file).unwrap_or(&empty);
        let b = fresh.approved.get(file).unwrap_or(&empty);
        let sources: BTreeSet<&String> = a.keys().chain(b.keys()).collect();
        for source in sources {
            let (pa, pb) = (a.get(source), b.get(source));
            if pa.map(|s| &s.sha256) == pb.map(|s| &s.sha256) {
                continue;
            }
            let ids = |s: Option<&IdSet>| {
                s.map(|s| s.ids.clone()).unwrap_or_default() // audit-allow: an absent Option uses its existing default value; this does not discard a Result
            };
            id_diffs.push(json!({
                "file": file,
                "source": source,
                "pinned_count": pa.map_or(0, |s| s.count),
                "fresh_count": pb.map_or(0, |s| s.count),
                "missing_ids_first": difference(&ids(pa), &ids(pb)),
                "extra_ids_first": difference(&ids(pb), &ids(pa)),
            }));
        }
    }
    if !id_diffs.is_empty() {
        problems.push(format!(
            "approved IDs differ for {} file/source pair(s)",
            id_diffs.len()
        ));
    }
    let ingest = match (&pinned.ingest, &fresh.ingest) {
        (None, None) => json!({"pinned": false}),
        (Some(p), Some(f)) => {
            let mut spec_changes = Vec::new();
            for index in 0..p.specs.len().max(f.specs.len()) {
                let (a, b) = (p.specs.get(index), f.specs.get(index));
                if a != b {
                    spec_changes.push(json!({"index": index, "pinned": a, "fresh": b}));
                }
            }
            if !spec_changes.is_empty() {
                problems.push(format!(
                    "{} ingest spec(s) changed (revision, selection, limit or input digests)",
                    spec_changes.len()
                ));
            }
            json!({"pinned": true, "spec_changes": spec_changes, "unpinned": p.unpinned})
        }
        (Some(p), None) => {
            problems.push("the rebuild has no ingest provenance".to_owned());
            json!({"pinned": true, "unpinned": p.unpinned})
        }
        (None, Some(_)) => {
            problems.push("the pin has no ingest provenance".to_owned());
            json!({"pinned": false})
        }
    };
    if require_pinned {
        match &pinned.ingest {
            None => {
                problems.push("--require-pinned: the pin records no ingest provenance".to_owned())
            }
            Some(p) if !p.unpinned.is_empty() => problems.push(format!(
                "--require-pinned: {} spec(s) stream an unpinned head revision: {}",
                p.unpinned.len(),
                p.unpinned.join(", ")
            )),
            Some(_) => {}
        }
    }
    json!({
        "format": "rebuild-check/1",
        "name": pinned.name,
        "same": problems.is_empty(),
        "problems": problems,
        "files": {"changed": changed, "missing": missing, "extra": extra},
        "approved_ids": id_diffs,
        "ingest": ingest,
    })
}
