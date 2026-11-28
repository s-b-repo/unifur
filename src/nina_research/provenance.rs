//! Provenance, family-disjoint splits, and intact record width checks.

use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::{benchmark::record_digest, read_json, read_jsonl, validation::stem};
use crate::{checkpoint::file_sha256_hex, nina_eval::valid_sha256};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Split {
    Train,
    Development,
    Confirmation,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Source {
    revision: String,
    license: String,
    allowed_use: String,
    approval: Option<String>,
    removal_contact: String,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Record {
    id: String,
    family: String,
    source: String,
    revision: String,
    split: Split,
    prompt: String,
    completion: String,
    #[serde(default)]
    transforms: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SourceManifest {
    records_sha256: String,
    sources: BTreeMap<String, Source>,
}

#[derive(Default, Serialize)]
struct Exposure {
    rows: usize,
    supervised_targets: usize,
    intact_positions: usize,
    families: BTreeSet<String>,
}

impl Exposure {
    fn record(&mut self, row: &Record) {
        self.rows += 1;
        self.supervised_targets += row.completion.len() + 1;
        self.intact_positions += row.prompt.len() + row.completion.len() + 2;
        self.families.insert(row.family.clone());
    }
}

fn registered(row: &Record, sources: &BTreeMap<String, Source>) -> bool {
    sources.get(&row.source).is_some_and(|source| {
        source.revision == row.revision
            && !source.license.trim().is_empty()
            && !source.removal_contact.trim().is_empty()
            && source
                .approval
                .as_ref()
                .is_some_and(|approval| !approval.trim().is_empty())
            && source.allowed_use == "training"
    })
}

/// Read a digest-pinned record ledger. Training admission requires a matching
/// source revision, an explicit approval and separation from the held-out
/// IDs, normalized prompts, and declared families. Length buckets keep whole
/// records and report overflow for review.
pub fn corpus_audit(
    records: &Path,
    manifest: &Path,
    short_context: usize,
    long_context: usize,
) -> Result<Value> {
    ensure!(
        short_context >= 2 && long_context > short_context,
        "context buckets need increasing widths and room for boundaries"
    );
    let source_manifest: SourceManifest = read_json(manifest)?;
    let digest = file_sha256_hex(records)?;
    ensure!(
        valid_sha256(&source_manifest.records_sha256) && digest == source_manifest.records_sha256,
        "source manifest does not name the supplied record file"
    );
    let rows: Vec<Record> = read_jsonl(records)?;
    ensure!(!rows.is_empty(), "record ledger is empty");
    let mut ids = BTreeSet::new();
    let mut family_splits = BTreeMap::<&str, BTreeSet<Split>>::new();
    let mut prompt_splits = BTreeMap::<[u8; 32], BTreeSet<Split>>::new();
    for row in &rows {
        ensure!(
            !row.id.trim().is_empty()
                && !row.family.trim().is_empty()
                && !row.source.trim().is_empty()
                && !row.revision.trim().is_empty()
                && !row.prompt.trim().is_empty()
                && !row.completion.trim().is_empty(),
            "record identity, source revision or task is empty"
        );
        ensure!(ids.insert(&row.id), "duplicate record ID {}", row.id);
        family_splits
            .entry(&row.family)
            .or_default()
            .insert(row.split);
        prompt_splits
            .entry(stem(&row.prompt))
            .or_default()
            .insert(row.split);
    }
    let mut exposure = BTreeMap::<&str, BTreeMap<&str, Exposure>>::new();
    let mut accepted = Vec::new();
    let mut quarantine = Vec::new();
    let mut split_counts = BTreeMap::<Split, usize>::new();
    for row in &rows {
        *split_counts.entry(row.split).or_default() += 1;
        let prompt = stem(&row.prompt);
        let family_conflict = family_splits[row.family.as_str()].len() > 1;
        let prompt_conflict = prompt_splits[&prompt].len() > 1;
        let width = row.prompt.len() + row.completion.len() + 2;
        let bucket = if width <= short_context {
            "short"
        } else if width <= long_context {
            "long"
        } else {
            "overflow"
        };
        let mut reasons = Vec::new();
        if family_conflict {
            reasons.push("cross_split_family");
        }
        if prompt_conflict {
            reasons.push("cross_split_normalized_prompt");
        }
        if row.split == Split::Train && !registered(row, &source_manifest.sources) {
            reasons.push("unapproved_source_revision");
        }
        if width > long_context {
            reasons.push("over_context");
        }
        if reasons.is_empty() && row.split == Split::Train {
            exposure
                .entry(&row.source)
                .or_default()
                .entry(bucket)
                .or_default()
                .record(row);
            accepted.push(json!({
                "id":row.id,"family":row.family,"source":row.source,"revision":row.revision,
                "bucket":bucket,"record_sha256":record_digest(row)?,
                "supervised_targets":row.completion.len()+1,"record_positions":width,
            }));
        }
        if !reasons.is_empty() {
            quarantine.push(json!({"id":row.id,"split":row.split,"reasons":reasons}));
        }
    }
    Ok(json!({
        "records_sha256":digest,"source_manifest_sha256":file_sha256_hex(manifest)?,
        "rows_by_split":split_counts,"contexts":{"short":short_context,"long":long_context},
        "admitted_training":accepted,"quarantine":quarantine,"training_by_source_and_bucket":exposure,
        "overlap_method":"declared families and exact normalized prompts",
    }))
}
