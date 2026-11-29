//! Staged download-plan inventory and named verified subset manifests (D04).
//!
//! A download plan lists what *should* exist. Its sizes are planned bytes,
//! not evidence that anything was downloaded, and a size match is not a
//! content check. [`inventory`] therefore reports every entry in one of five
//! states and keeps planned, present and verified bytes apart:
//!
//! | state      | meaning                                                        |
//! |------------|----------------------------------------------------------------|
//! | `verified` | present, planned size (when published) matches, SHA-256 matches |
//! | `found`    | present and size matches, checksum not published or not computed |
//! | `partial`  | present with a different size than planned                      |
//! | `corrupt`  | present, size matches, SHA-256 differs                          |
//! | `absent`   | no file at the planned path (or its `local_copy`)               |
//!
//! Only `verified` entries enter a [`VerifiedManifest`], which carries a
//! name and a digest over its entries. A fit or an ingest that is given a
//! [`VerifiedRequirement`] accepts an input only when its size and SHA-256
//! are listed in that named manifest ([`require_verified`]).
//!
//! Accepted plan shapes: the staging manifest (`{"files": [{path, size,
//! sha256, source|url, local_copy}]}`), a sharded dataset manifest
//! (`{"dataset", "revision", "shards": [...]}`), a verified manifest
//! (`{"entries": [...]}`), a bare array of entries, and a pack manifest whose
//! `corpus_hashes` / `records_hashes` map file names to SHA-256.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::{sha256_file, sha256_hex};

/// The `format` string of a verified subset manifest.
pub const VERIFIED_FORMAT: &str = "verified-subset/1";

/// One planned file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanEntry {
    /// Path relative to the inventory root (absolute paths are used as-is).
    pub path: String,
    /// Planned size in bytes, when the plan publishes one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<u64>,
    /// Planned SHA-256, when the plan publishes one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    /// Upstream location (`source` or `url`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    /// An alternative staging path relative to the root.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local_copy: Option<String>,
}

/// A parsed download plan.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Plan {
    /// Dataset identity, when the plan names one.
    pub dataset: Option<String>,
    /// Upstream revision, when the plan pins one.
    pub revision: Option<String>,
    pub entries: Vec<PlanEntry>,
}

fn entry_from(value: &Value) -> Result<PlanEntry> {
    let path = value
        .get("path")
        .and_then(Value::as_str)
        .context("plan entry without a string `path`")?
        .to_owned();
    let size = match value.get("size") {
        None | Some(Value::Null) => None,
        Some(v) => Some(
            v.as_u64()
                .with_context(|| format!("plan entry {path}: `size` is not an unsigned integer"))?,
        ),
    };
    let text = |key: &str| value.get(key).and_then(Value::as_str).map(str::to_owned);
    Ok(PlanEntry {
        size,
        sha256: text("sha256").map(|s| s.to_ascii_lowercase()),
        source: text("source").or_else(|| text("url")),
        local_copy: text("local_copy"),
        path,
    })
}

/// Parse any of the accepted plan shapes (see the module docs).
pub fn parse_plan(value: &Value) -> Result<Plan> {
    let text = |key: &str| value.get(key).and_then(Value::as_str).map(str::to_owned);
    let list = ["files", "shards", "entries"]
        .iter()
        .find_map(|key| value.get(*key).and_then(Value::as_array))
        .or_else(|| value.as_array());
    let entries = if let Some(list) = list {
        list.iter().map(entry_from).collect::<Result<Vec<_>>>()?
    } else {
        let mut entries = Vec::new();
        for key in ["corpus_hashes", "records_hashes"] {
            if let Some(map) = value.get(key).and_then(Value::as_object) {
                for (name, digest) in map {
                    entries.push(PlanEntry {
                        path: name.clone(),
                        size: None,
                        sha256: digest.as_str().map(str::to_ascii_lowercase),
                        source: None,
                        local_copy: None,
                    });
                }
            }
        }
        ensure!(
            !entries.is_empty(),
            "unrecognized plan: expected `files`, `shards`, `entries`, an array, or pack hash maps"
        );
        entries
    };
    let mut seen = BTreeSet::new();
    for entry in &entries {
        ensure!(
            seen.insert(entry.path.as_str()),
            "plan lists {} twice",
            entry.path
        );
    }
    Ok(Plan {
        dataset: text("dataset"),
        revision: text("revision"),
        entries,
    })
}

/// Read and parse a plan file, returning it with the file's SHA-256.
pub fn read_plan(path: &Path) -> Result<(Plan, String)> {
    let bytes = std::fs::read(path).with_context(|| format!("read plan {}", path.display()))?;
    let value: Value = serde_json::from_slice(&bytes)
        .with_context(|| format!("plan {} is not JSON", path.display()))?;
    Ok((parse_plan(&value)?, sha256_hex(&bytes)))
}

/// The state of one planned entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum EntryStatus {
    Verified,
    Found,
    Partial,
    Corrupt,
    Absent,
}

impl EntryStatus {
    pub const ALL: [EntryStatus; 5] = [
        EntryStatus::Verified,
        EntryStatus::Found,
        EntryStatus::Partial,
        EntryStatus::Corrupt,
        EntryStatus::Absent,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            EntryStatus::Verified => "verified",
            EntryStatus::Found => "found",
            EntryStatus::Partial => "partial",
            EntryStatus::Corrupt => "corrupt",
            EntryStatus::Absent => "absent",
        }
    }
}

/// How hard [`inventory`] looks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InventoryOptions {
    /// Compute SHA-256 of present files whose size matches.
    pub verify: bool,
    /// Skip hashing files larger than this (they stay `found`).
    pub max_verify_bytes: Option<u64>,
}

impl Default for InventoryOptions {
    fn default() -> Self {
        Self {
            verify: true,
            max_verify_bytes: None,
        }
    }
}

/// One entry's outcome.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EntryReport {
    pub path: String,
    pub status: EntryStatus,
    /// The file that was examined, when one existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolved: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub planned_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub actual_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256_expected: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256_actual: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    /// Why a present entry is not `verified`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// The whole inventory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InventoryReport {
    pub root: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dataset: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
    pub entries: Vec<EntryReport>,
}

impl InventoryReport {
    /// Counts per state (every state present) and the byte totals, kept
    /// apart: planned bytes are what the plan promises, present bytes what is
    /// on disk, verified bytes what passed a checksum.
    pub fn summary(&self) -> Value {
        let mut counts: BTreeMap<&str, usize> =
            EntryStatus::ALL.iter().map(|s| (s.as_str(), 0)).collect();
        let (mut planned, mut unknown, mut present, mut verified) = (0u64, 0usize, 0u64, 0u64);
        let mut without_checksum = 0usize;
        for entry in &self.entries {
            *counts.entry(entry.status.as_str()).or_insert(0) += 1;
            match entry.planned_bytes {
                Some(size) => planned += size,
                None => unknown += 1,
            }
            if entry.sha256_expected.is_none() {
                without_checksum += 1;
            }
            present += entry.actual_bytes.unwrap_or(0);
            if entry.status == EntryStatus::Verified {
                verified += entry.actual_bytes.unwrap_or(0);
            }
        }
        json!({
            "entries": self.entries.len(),
            "counts": counts,
            "bytes": {
                "planned": planned,
                "planned_size_unknown_entries": unknown,
                "present": present,
                "verified": verified,
            },
            "entries_without_published_checksum": without_checksum,
            "what_verified_means": "present, planned size matched when published, and the file's SHA-256 equals the plan's",
        })
    }

    /// The report as JSON: summary first, then every entry.
    pub fn to_json(&self, plan_path: &str, plan_sha256: &str) -> Value {
        json!({
            "format": "download-inventory/1",
            "plan": plan_path,
            "plan_sha256": plan_sha256,
            "root": self.root,
            "dataset": self.dataset,
            "revision": self.revision,
            "summary": self.summary(),
            "entries": self.entries,
        })
    }
}

fn candidates(root: &Path, entry: &PlanEntry) -> Vec<PathBuf> {
    let mut out = vec![root.join(&entry.path)];
    if let Some(copy) = &entry.local_copy {
        out.push(root.join(copy));
    }
    out
}

/// Inventory every plan entry under `root`.
pub fn inventory(plan: &Plan, root: &Path, options: InventoryOptions) -> Result<InventoryReport> {
    let mut entries = Vec::with_capacity(plan.entries.len());
    for entry in &plan.entries {
        let mut report = EntryReport {
            path: entry.path.clone(),
            status: EntryStatus::Absent,
            resolved: None,
            planned_bytes: entry.size,
            actual_bytes: None,
            sha256_expected: entry.sha256.clone(),
            sha256_actual: None,
            source: entry.source.clone(),
            note: None,
        };
        let Some(found) = candidates(root, entry).into_iter().find(|p| p.is_file()) else {
            entries.push(report);
            continue;
        };
        let size = std::fs::metadata(&found)
            .with_context(|| format!("stat {}", found.display()))?
            .len();
        report.resolved = Some(found.display().to_string());
        report.actual_bytes = Some(size);
        if let Some(planned) = entry.size.filter(|&planned| planned != size) {
            report.status = EntryStatus::Partial;
            report.note = Some(if size < planned {
                format!("{} bytes smaller than planned", planned - size)
            } else {
                format!("{} bytes larger than planned", size - planned)
            });
        } else if let Some(expected) = &entry.sha256 {
            let within = options.max_verify_bytes.is_none_or(|limit| size <= limit);
            if options.verify && within {
                let (_, actual) = sha256_file(&found)?;
                report.status = if &actual == expected {
                    EntryStatus::Verified
                } else {
                    EntryStatus::Corrupt
                };
                report.sha256_actual = Some(actual);
            } else {
                report.status = EntryStatus::Found;
                report.note = Some(if options.verify {
                    "larger than --max-verify-bytes; checksum not computed".to_owned()
                } else {
                    "checksum not computed (--no-verify)".to_owned()
                });
            }
        } else {
            report.status = EntryStatus::Found;
            report.note = Some("the plan publishes no checksum".to_owned());
        }
        entries.push(report);
    }
    Ok(InventoryReport {
        root: root.display().to_string(),
        dataset: plan.dataset.clone(),
        revision: plan.revision.clone(),
        entries,
    })
}

/// One verified file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifiedEntry {
    pub path: String,
    pub size: u64,
    pub sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
}

/// A named manifest of verified files: the only input set a fit given a
/// [`VerifiedRequirement`] accepts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifiedManifest {
    pub format: String,
    pub name: String,
    /// SHA-256 of the plan the inventory read.
    pub plan_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dataset: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revision: Option<String>,
    pub entries: Vec<VerifiedEntry>,
    /// [`entries_digest`] of `entries`.
    pub entries_sha256: String,
}

/// SHA-256 over `"<sha256>  <size>  <path>\n"` lines sorted by path: a
/// language-independent digest (the Python checker computes the same).
pub fn entries_digest(entries: &[VerifiedEntry]) -> String {
    let mut sorted: Vec<&VerifiedEntry> = entries.iter().collect();
    sorted.sort_by(|a, b| a.path.as_bytes().cmp(b.path.as_bytes()));
    let body: String = sorted
        .iter()
        .map(|e| format!("{}  {}  {}\n", e.sha256, e.size, e.path))
        .collect();
    sha256_hex(body.as_bytes())
}

/// The verified subset of an inventory, under `name`.
pub fn verified_subset(
    report: &InventoryReport,
    name: &str,
    plan_sha256: &str,
) -> Result<VerifiedManifest> {
    ensure!(!name.trim().is_empty(), "a verified manifest needs a name");
    let mut entries: Vec<VerifiedEntry> = report
        .entries
        .iter()
        .filter(|e| e.status == EntryStatus::Verified)
        .filter_map(|e| {
            Some(VerifiedEntry {
                path: e.path.clone(),
                size: e.actual_bytes?,
                sha256: e.sha256_actual.clone()?,
                source: e.source.clone(),
            })
        })
        .collect();
    entries.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(VerifiedManifest {
        format: VERIFIED_FORMAT.to_owned(),
        name: name.to_owned(),
        plan_sha256: plan_sha256.to_owned(),
        dataset: report.dataset.clone(),
        revision: report.revision.clone(),
        entries_sha256: entries_digest(&entries),
        entries,
    })
}

/// Read a verified manifest and check its format, name and entry digest.
pub fn load_verified(path: &Path, expected_name: &str) -> Result<VerifiedManifest> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("read verified manifest {}", path.display()))?;
    let manifest: VerifiedManifest = serde_json::from_str(&text)
        .with_context(|| format!("{} is not a verified subset manifest", path.display()))?;
    ensure!(
        manifest.format == VERIFIED_FORMAT,
        "{}: format {:?}, expected {VERIFIED_FORMAT:?}",
        path.display(),
        manifest.format
    );
    ensure!(
        manifest.name == expected_name,
        "{}: manifest is named {:?}, the fit requires {:?}",
        path.display(),
        manifest.name,
        expected_name
    );
    ensure!(
        entries_digest(&manifest.entries) == manifest.entries_sha256,
        "{}: entries do not match entries_sha256 (edited after it was written?)",
        path.display()
    );
    Ok(manifest)
}

/// Which verified manifest an ingest or fit requires.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifiedRequirement {
    /// The verified subset manifest.
    pub path: PathBuf,
    /// The name it must carry.
    pub name: String,
}

/// One input accepted by [`require_verified`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AcceptedInput {
    pub input: String,
    pub size: u64,
    pub sha256: String,
    /// The manifest entry it matched.
    pub listed_as: String,
}

/// Accept `inputs` only when each one's size and SHA-256 are listed in the
/// named verified manifest; otherwise fail, naming every unlisted input.
pub fn require_verified(
    requirement: &VerifiedRequirement,
    inputs: &[PathBuf],
) -> Result<Vec<AcceptedInput>> {
    let manifest = load_verified(&requirement.path, &requirement.name)?;
    let listed: BTreeMap<(u64, &str), &str> = manifest
        .entries
        .iter()
        .map(|e| ((e.size, e.sha256.as_str()), e.path.as_str()))
        .collect();
    let mut accepted = Vec::new();
    let mut refused = Vec::new();
    for input in inputs {
        if !input.is_file() {
            refused.push(format!("{} (missing)", input.display()));
            continue;
        }
        let (size, sha256) = sha256_file(input)?;
        match listed
            .get(&(size, sha256.as_str()))
            .map(|path| (*path).to_owned())
        {
            Some(listed_as) => accepted.push(AcceptedInput {
                input: input.display().to_string(),
                size,
                sha256,
                listed_as,
            }),
            None => refused.push(format!(
                "{} (sha256 {sha256}, {size} bytes)",
                input.display()
            )),
        }
    }
    ensure!(
        refused.is_empty(),
        "{} input(s) are not in verified manifest {:?} ({}): {}",
        refused.len(),
        requirement.name,
        requirement.path.display(),
        refused.join("; ")
    );
    Ok(accepted)
}

/// Every file under `path` (itself when it is a file), sorted.
pub fn files_under(path: &Path) -> Result<Vec<PathBuf>> {
    if path.is_file() {
        return Ok(vec![path.to_path_buf()]);
    }
    let mut out = Vec::new();
    let mut stack = vec![path.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).with_context(|| format!("read {}", dir.display()))? {
            let entry = entry.with_context(|| format!("read an entry of {}", dir.display()))?;
            let p = entry.path();
            if p.is_dir() {
                stack.push(p);
            } else {
                out.push(p);
            }
        }
    }
    out.sort();
    Ok(out)
}
