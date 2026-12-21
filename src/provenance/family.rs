//! Family-grouped validation splits with near-duplicate decisions (D05, R03).
//!
//! The historical split (`cybercorpus/make_val_splits.py`) sends each
//! document to validation when `int(sha256(id)[:8], 16) % 1000 < 15`. Two
//! documents from one upstream project, one document's two revisions, or
//! two fills of one template land independently, so validation can share a
//! family with training. [`family_split`] instead:
//!
//! 1. links records that share an explicit key (`family`, `template`,
//!    `group`, `project`/`repo`, `source_id`/`document_id` per source,
//!    `support_id`, the normalized `support` passage, and any extra
//!    `group_by` field);
//! 2. links records with the same *template signature* (the normalized
//!    stem of [`crate::nina::science::audit::tokens`] with digits masked),
//!    or the same exact normalized stem when it is too short to be a
//!    template — unless more than `max_template_family` records share the
//!    signature. Such a signature is a *task format* (one generator prompt
//!    filled many times), and linking on it, or on text similarity between
//!    its fills, chains every instance of the task into one family: on the
//!    long-record corpus the 28 Geometry3K spatial-query formats (695 to
//!    2,687 fills each) became one 36,628-record family. A format record
//!    links only through explicit keys and to the other format records of
//!    its source with the same digit fill (one instance asked another way,
//!    [`digit_fill`]); a short-stem format (`Find x.`) links only through
//!    explicit keys;
//! 3. links near-duplicates among the other records: digit-masked
//!    word-trigram Jaccard at or above the threshold
//!    ([`crate::nina::science::audit::shingles`] and
//!    [`crate::nina::science::audit::jaccard`], the `audit-splits`
//!    normalizers). Every *cross-source* pair at or above the review floor is
//!    a decision record: `grouped` or `kept-separate`, with its similarity;
//! 4. hashes the *family* (its smallest member ID, so a singleton family is
//!    assigned exactly as the historical per-ID split assigns it) and sends
//!    the whole family to one side; families containing a
//!    `holdout_sources` record go to validation;
//! 5. labels each validation record `seen-source`, `unseen-source` (its
//!    source has no training rows) or `holdout-source`, so sources absent
//!    from training are measured as their own stratum.
//!
//! When the records already carry a `split`, the report also lists every
//! family that crosses that existing split (by ID, stem, template and source
//! family) — the machine-readable audit R03 asks for. Reviewed exceptions
//! (pairs of IDs judged legitimately distinct, e.g. same stem with different
//! context) suppress the *direct* textual link between that pair and are
//! listed as `exception` decisions; explicit keys still apply.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::sha256_hex;
use crate::nina::science::audit::{jaccard, normalized_stem, shingles, tokens};

/// Tunables for [`family_split`].
#[derive(Debug, Clone, PartialEq)]
pub struct FamilyOptions {
    /// Validation share in permille (the historical split uses 15).
    pub val_permille: u32,
    /// Prepended to the family ID before hashing; empty reproduces the
    /// historical per-ID assignment for singleton families.
    pub salt: String,
    /// Trigram Jaccard at or above which two records are one family.
    pub near_dup_jaccard: f64,
    /// Cross-source pairs at or above this are listed as decisions.
    pub review_floor: f64,
    /// Trigrams shared by more earlier records than this do not propose
    /// candidates (they still count in the exact Jaccard).
    pub max_postings: usize,
    /// Template signatures shorter than this many tokens are not templates;
    /// such records link only on an identical normalized stem.
    pub min_template_tokens: usize,
    /// Words of each text used for stems and trigrams.
    pub max_tokens: usize,
    /// Extra record fields whose values are family keys.
    pub group_by: Vec<String>,
    /// Sources held out of training entirely.
    pub holdout_sources: Vec<String>,
    /// Reviewed pairs whose direct textual link is suppressed.
    pub exceptions: Vec<(String, String)>,
    /// Decision records kept in the report (counts are always complete).
    pub max_decisions_listed: usize,
    /// A signature shared by more than this many records is a *task format*
    /// (one generator prompt filled many times), not one problem's variants.
    /// Format records do not link on the signature or by near-duplicate
    /// similarity (between fills of one format it measures the format). A
    /// template-format record links instead to the other format records of
    /// its source with the same digits (the same instance asked another
    /// way); a short-stem format (`Find x.`) has nothing to compare and
    /// links only through explicit keys. `usize::MAX` restores unbounded
    /// template families.
    pub max_template_family: usize,
}

impl Default for FamilyOptions {
    fn default() -> Self {
        Self {
            val_permille: 15,
            salt: String::new(),
            near_dup_jaccard: 0.5,
            review_floor: 0.3,
            max_postings: 1000,
            min_template_tokens: 4,
            max_tokens: 512,
            group_by: Vec::new(),
            holdout_sources: Vec::new(),
            exceptions: Vec::new(),
            max_decisions_listed: 1000,
            max_template_family: 32,
        }
    }
}

/// One record as the family split sees it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FamilyRecord {
    pub id: String,
    pub source: String,
    /// The text whose stem, template and trigrams are compared.
    pub text: String,
    /// Explicit family keys (`kind:value`).
    pub keys: Vec<String>,
    /// The split the record already has, when it carries one.
    pub existing_split: Option<String>,
}

fn field_text(row: &Value, key: &str) -> Option<String> {
    match row.get(key)? {
        Value::String(s) if !s.trim().is_empty() => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        _ => None,
    }
}

/// Read records from parsed JSONL rows. `split` labels rows that do not
/// carry their own `split` field.
pub fn records_from_rows(
    rows: &[Value],
    split: Option<&str>,
    options: &FamilyOptions,
) -> Result<Vec<FamilyRecord>> {
    let mut out = Vec::with_capacity(rows.len());
    for (n, row) in rows.iter().enumerate() {
        let id = field_text(row, "id").unwrap_or_else(|| format!("row:{}", n + 1));
        let source = field_text(row, "source").unwrap_or_else(|| "(none)".to_owned());
        let text = ["question", "prompt", "text", "completion", "answer"]
            .iter()
            .find_map(|key| field_text(row, key))
            .unwrap_or_default(); // audit-allow: an absent Option uses its existing default value; this does not discard a Result
        let mut keys = Vec::new();
        for (kind, fields) in [
            ("family", &["family"][..]),
            ("template", &["template"][..]),
            ("group", &["group"][..]),
            ("project", &["project", "repo", "upstream_project"][..]),
            ("support_id", &["support_id"][..]),
        ] {
            for field in fields {
                if let Some(value) = field_text(row, field) {
                    keys.push(format!("{kind}:{value}"));
                }
            }
        }
        for field in ["source_id", "document_id"] {
            if let Some(value) = field_text(row, field) {
                keys.push(format!("document:{source}/{value}"));
            }
        }
        if let Some(support) = field_text(row, "support") {
            let stem = normalized_stem(&support);
            if !stem.is_empty() {
                keys.push(format!("support:{}", sha256_hex(stem.as_bytes())));
            }
        }
        for field in &options.group_by {
            if let Some(value) = field_text(row, field) {
                keys.push(format!("{field}:{value}"));
            }
        }
        out.push(FamilyRecord {
            id,
            source,
            text,
            keys,
            existing_split: field_text(row, "split").or_else(|| split.map(str::to_owned)),
        });
    }
    Ok(out)
}

/// Each run of digits replaced by `#`, so `solve_12` and `solve_7` share a
/// template signature.
pub fn mask_digits(token: &str) -> String {
    let mut out = String::with_capacity(token.len());
    let mut in_digits = false;
    for c in token.chars() {
        if c.is_ascii_digit() {
            if !in_digits {
                out.push('#');
            }
            in_digits = true;
        } else {
            out.push(c);
            in_digits = false;
        }
    }
    out
}

fn masked(tokens: &[String]) -> Vec<String> {
    tokens.iter().map(|t| mask_digits(t)).collect()
}

/// The digit runs of `tokens` in order, space-separated (`A=(15, 7)` gives
/// `15 7`): the slot values that tell one fill of a task format from another.
pub fn digit_fill(tokens: &[String]) -> String {
    let mut out = String::new();
    for token in tokens {
        let mut in_digits = false;
        for c in token.chars() {
            if c.is_ascii_digit() {
                if !in_digits && !out.is_empty() {
                    out.push(' ');
                }
                out.push(c);
                in_digits = true;
            } else {
                in_digits = false;
            }
        }
    }
    out
}

struct UnionFind {
    parent: Vec<usize>,
}

impl UnionFind {
    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) -> bool {
        let (ra, rb) = (self.find(a), self.find(b));
        if ra == rb {
            return false;
        }
        let (keep, child) = if ra < rb { (ra, rb) } else { (rb, ra) };
        self.parent[child] = keep;
        true
    }
}

/// The historical per-ID rule, applied to any key.
pub fn hash_is_validation(key: &str, salt: &str, permille: u32) -> bool {
    let digest = sha256_hex(format!("{salt}{key}").as_bytes());
    u64::from_str_radix(&digest[..8], 16).is_ok_and(|h| h % 1000 < u64::from(permille))
}

/// One record's assignment.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Assignment {
    pub id: String,
    pub source: String,
    /// The family's smallest member ID.
    pub family: String,
    pub family_size: usize,
    /// `train` or `validation`.
    pub split: String,
    /// `train`, or for validation `seen-source`, `unseen-source` or
    /// `holdout-source`.
    pub stratum: String,
    /// What the historical per-ID hash split would have done.
    pub per_id_split: String,
}

/// The split and its report.
#[derive(Debug, Clone)]
pub struct FamilySplit {
    pub assignments: Vec<Assignment>,
    /// Cross-source near-duplicate and exception decision records.
    pub decisions: Vec<Value>,
    pub report: Value,
}

/// Group, split and report (see the module docs).
pub fn family_split(records: &[FamilyRecord], options: &FamilyOptions) -> Result<FamilySplit> {
    ensure!(
        options.val_permille <= 1000,
        "val_permille must be at most 1000"
    );
    ensure!(
        options.review_floor <= options.near_dup_jaccard,
        "the review floor must not exceed the near-duplicate threshold"
    );
    let mut seen_ids = BTreeSet::new();
    for record in records {
        ensure!(
            seen_ids.insert(record.id.as_str()),
            "duplicate record id {}",
            record.id
        );
    }
    let n = records.len();
    let exceptions: BTreeSet<(&str, &str)> = options
        .exceptions
        .iter()
        .map(|(a, b)| {
            if a <= b {
                (a.as_str(), b.as_str())
            } else {
                (b.as_str(), a.as_str())
            }
        })
        .collect();
    let excepted = |i: usize, j: usize| {
        let (a, b) = (records[i].id.as_str(), records[j].id.as_str());
        exceptions.contains(&if a <= b { (a, b) } else { (b, a) })
    };
    let mut uf = UnionFind {
        parent: (0..n).collect(),
    };
    let mut merges: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut decisions: Vec<Value> = Vec::new();
    let mut exception_hits = 0usize;

    // 1. Explicit keys.
    let mut first: HashMap<String, usize> = HashMap::new();
    for (i, record) in records.iter().enumerate() {
        for key in &record.keys {
            let j = *first.entry(key.clone()).or_insert(i);
            if j != i && uf.union(i, j) {
                *merges.entry("explicit-key").or_insert(0) += 1;
            }
        }
    }

    // 2. Template signatures and exact stems; 3. near-duplicates.
    let mut signatures = Vec::with_capacity(n);
    let mut features = Vec::with_capacity(n);
    let mut fills = Vec::with_capacity(n);
    for record in records {
        let mut t = tokens(&record.text);
        t.truncate(options.max_tokens);
        let m = masked(&t);
        signatures.push(if m.len() >= options.min_template_tokens {
            format!("template:{}", m.join(" "))
        } else {
            format!("stem:{}", t.join(" "))
        });
        features.push(shingles(&m));
        fills.push(digit_fill(&t));
    }
    let mut signature_size: HashMap<&str, usize> = HashMap::new();
    for signature in &signatures {
        *signature_size.entry(signature.as_str()).or_insert(0) += 1;
    }
    let format: Vec<bool> = signatures
        .iter()
        .map(|s| {
            s != "stem:"
                && signature_size
                    .get(s.as_str())
                    .is_some_and(|&size| size > options.max_template_family)
        })
        .collect();
    let mut first_signature: HashMap<&str, usize> = HashMap::new();
    let mut first_instance: HashMap<(&str, &str), usize> = HashMap::new();
    for (i, signature) in signatures.iter().enumerate() {
        if signature == "stem:" {
            continue;
        }
        let template = signature.starts_with("template:");
        let (j, kind) = if !format[i] {
            let j = *first_signature.entry(signature.as_str()).or_insert(i);
            (j, if template { "template" } else { "exact-stem" })
        } else if template && !fills[i].is_empty() {
            // One fill of a task format: the same numbers in the same
            // source are the same instance, whatever the question asks.
            let key = (records[i].source.as_str(), fills[i].as_str());
            (*first_instance.entry(key).or_insert(i), "format-instance")
        } else {
            continue;
        };
        if j == i {
            continue;
        }
        if excepted(i, j) {
            exception_hits += 1;
            let link = if kind == "format-instance" {
                kind
            } else {
                "signature"
            };
            decisions.push(json!({"a": records[j].id, "b": records[i].id, "link": link, "decision": "exception"}));
            continue;
        }
        if uf.union(i, j) {
            *merges.entry(kind).or_insert(0) += 1;
        }
    }
    // Text similarity between fills of one format measures the format, not
    // the family, so format records propose no near-duplicates.
    for (shingle_set, &is_format) in features.iter_mut().zip(&format) {
        if is_format {
            shingle_set.clear();
        }
    }
    let mut postings: HashMap<u64, Vec<usize>> = HashMap::new();
    let (mut near_pairs, mut cross_grouped, mut cross_separate) = (0usize, 0usize, 0usize);
    for i in 0..n {
        let mine = &features[i];
        let mut shared: HashMap<usize, usize> = HashMap::new();
        for s in mine {
            if let Some(list) = postings.get(s) {
                if list.len() <= options.max_postings {
                    for &j in list {
                        *shared.entry(j).or_insert(0) += 1;
                    }
                }
            }
        }
        let mut candidates: Vec<(usize, usize)> = shared.into_iter().collect();
        candidates.sort_unstable();
        for (j, count) in candidates {
            let theirs = &features[j];
            if count < 2 && mine.len().min(theirs.len()) > 2 {
                continue;
            }
            let similarity = jaccard(mine, theirs);
            let cross = records[i].source != records[j].source;
            if similarity >= options.near_dup_jaccard {
                if excepted(i, j) {
                    exception_hits += 1;
                    decisions.push(json!({"a": records[j].id, "b": records[i].id, "source_a": records[j].source,
                        "source_b": records[i].source, "jaccard": similarity, "link": "near-duplicate",
                        "decision": "exception"}));
                    continue;
                }
                near_pairs += 1;
                if uf.union(i, j) {
                    *merges.entry("near-duplicate").or_insert(0) += 1;
                }
                if cross {
                    cross_grouped += 1;
                    decisions.push(json!({"a": records[j].id, "b": records[i].id, "source_a": records[j].source,
                        "source_b": records[i].source, "jaccard": similarity, "link": "near-duplicate",
                        "decision": "grouped"}));
                }
            } else if cross && similarity >= options.review_floor {
                cross_separate += 1;
                decisions.push(
                    json!({"a": records[j].id, "b": records[i].id, "source_a": records[j].source,
                    "source_b": records[i].source, "jaccard": similarity, "link": "near-duplicate",
                    "decision": "kept-separate"}),
                );
            }
        }
        for s in mine {
            postings.entry(*s).or_default().push(i);
        }
    }

    // 4. Families and their split.
    let mut members: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for i in 0..n {
        let root = uf.find(i);
        members.entry(root).or_default().push(i);
    }
    let holdout: BTreeSet<&str> = options.holdout_sources.iter().map(String::as_str).collect();
    let mut family_of = vec![(String::new(), 0usize, false); n];
    for list in members.values() {
        let family = list
            .iter()
            .map(|&i| records[i].id.as_str())
            .min()
            .unwrap_or_default() // audit-allow: an absent Option uses its existing default value; this does not discard a Result
            .to_owned();
        let held = list
            .iter()
            .any(|&i| holdout.contains(records[i].source.as_str()));
        let validation = held || hash_is_validation(&family, &options.salt, options.val_permille);
        for &i in list {
            family_of[i] = (family.clone(), list.len(), validation);
        }
    }
    let mut train_sources: BTreeSet<&str> = BTreeSet::new();
    for (i, (_, _, validation)) in family_of.iter().enumerate() {
        if !validation {
            train_sources.insert(records[i].source.as_str());
        }
    }
    let mut assignments = Vec::with_capacity(n);
    for (i, record) in records.iter().enumerate() {
        let (family, size, validation) = &family_of[i];
        let stratum = if !validation {
            "train"
        } else if holdout.contains(record.source.as_str()) {
            "holdout-source"
        } else if train_sources.contains(record.source.as_str()) {
            "seen-source"
        } else {
            "unseen-source"
        };
        let per_id = hash_is_validation(&record.id, &options.salt, options.val_permille);
        assignments.push(Assignment {
            id: record.id.clone(),
            source: record.source.clone(),
            family: family.clone(),
            family_size: *size,
            split: if *validation { "validation" } else { "train" }.to_owned(),
            stratum: stratum.to_owned(),
            per_id_split: if per_id { "validation" } else { "train" }.to_owned(),
        });
    }
    let mut format_sources: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for (i, signature) in signatures.iter().enumerate() {
        if format[i] {
            format_sources
                .entry(signature.as_str())
                .or_default()
                .insert(records[i].source.as_str());
        }
    }
    let mut largest_formats: Vec<(usize, &str)> = format_sources
        .keys()
        .map(|&s| (signature_size.get(s).copied().unwrap_or(0), s))
        .collect();
    largest_formats.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(b.1)));
    let formats = json!({
        "max_template_family": options.max_template_family,
        "formats": format_sources.len(),
        "records": format.iter().filter(|&&f| f).count(),
        "largest": largest_formats.iter().take(10).map(|&(size, signature)| json!({
            "signature": signature.chars().take(160).collect::<String>(),
            "records": size,
            "sources": format_sources.get(signature),
        })).collect::<Vec<_>>(),
    });
    let report = report(
        records,
        &assignments,
        &members,
        options,
        json!({
            "pairs_grouped": near_pairs,
            "cross_source_grouped": cross_grouped,
            "cross_source_kept_separate": cross_separate,
            "exceptions_applied": exception_hits,
            "threshold_jaccard": options.near_dup_jaccard,
            "review_floor": options.review_floor,
            "max_postings": options.max_postings,
        }),
        formats,
        &merges,
    );
    decisions.sort_by(|a, b| {
        let key = |v: &Value| v.get("jaccard").and_then(Value::as_f64).unwrap_or(1.0);
        key(b).total_cmp(&key(a))
    });
    decisions.truncate(options.max_decisions_listed);
    Ok(FamilySplit {
        assignments,
        decisions,
        report,
    })
}

fn report(
    records: &[FamilyRecord],
    assignments: &[Assignment],
    members: &BTreeMap<usize, Vec<usize>>,
    options: &FamilyOptions,
    near: Value,
    formats: Value,
    merges: &BTreeMap<&'static str, usize>,
) -> Value {
    let mut by_source: BTreeMap<&str, BTreeMap<&str, usize>> = BTreeMap::new();
    let mut strata: BTreeMap<&str, usize> = BTreeMap::new();
    let mut split_records: BTreeMap<&str, usize> = BTreeMap::new();
    let mut split_families: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for a in assignments {
        *by_source
            .entry(a.source.as_str())
            .or_default()
            .entry(a.split.as_str())
            .or_insert(0) += 1;
        *split_records.entry(a.split.as_str()).or_insert(0) += 1;
        split_families
            .entry(a.split.as_str())
            .or_default()
            .insert(a.family.as_str());
        if a.split == "validation" {
            *strata.entry(a.stratum.as_str()).or_insert(0) += 1;
        }
    }
    let crossing = split_families
        .get("train")
        .zip(split_families.get("validation"))
        .map_or(0, |(t, v)| t.intersection(v).count());
    // Families the historical per-ID hash would have cut across the split.
    let mut cut = 0usize;
    let mut cut_records = 0usize;
    let mut largest: Vec<(usize, &Vec<usize>)> = members.values().map(|m| (m.len(), m)).collect();
    largest.sort_by_key(|entry| std::cmp::Reverse(entry.0));
    for list in members.values() {
        let sides: BTreeSet<&str> = list
            .iter()
            .map(|&i| assignments[i].per_id_split.as_str())
            .collect();
        if sides.len() > 1 {
            cut += 1;
            cut_records += list.len();
        }
    }
    // Families crossing the split the records already carried (R03 audit).
    let mut existing_crossings = Vec::new();
    let mut existing_crossing_count = 0usize;
    let has_existing = records.iter().any(|r| r.existing_split.is_some());
    if has_existing {
        for list in members.values() {
            let mut by_split: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
            for &i in list {
                if let Some(split) = &records[i].existing_split {
                    by_split
                        .entry(split.as_str())
                        .or_default()
                        .push(records[i].id.as_str());
                }
            }
            if by_split.len() > 1 {
                existing_crossing_count += 1;
                if existing_crossings.len() < options.max_decisions_listed {
                    let sources: BTreeSet<&str> =
                        list.iter().map(|&i| records[i].source.as_str()).collect();
                    let keys: BTreeSet<&str> = list
                        .iter()
                        .flat_map(|&i| records[i].keys.iter().map(String::as_str))
                        .collect();
                    let stem = normalized_stem(&records[list[0]].text);
                    existing_crossings.push(json!({
                        "family": assignments[list[0]].family,
                        "ids_by_split": by_split,
                        "sources": sources,
                        "shared_keys": keys,
                        "stem_first_member": stem.chars().take(160).collect::<String>(),
                    }));
                }
            }
        }
    }
    let singletons = members.values().filter(|m| m.len() == 1).count();
    json!({
        "format": "family-split/1",
        "records": records.len(),
        "families": members.len(),
        "singleton_families": singletons,
        "multi_member_families": members.len() - singletons,
        "largest_families": largest.iter().take(10).map(|(size, list)| json!({
            "family": assignments[list[0]].family,
            "size": size,
            "sources": list.iter().map(|&i| records[i].source.as_str()).collect::<BTreeSet<_>>(),
        })).collect::<Vec<_>>(),
        "links": merges,
        "near_duplicates": near,
        "template_formats": formats,
        "val_permille": options.val_permille,
        "salt": options.salt,
        "holdout_sources": options.holdout_sources,
        "splits": split_records.iter().map(|(split, count)| (split.to_string(), json!({
            "records": count,
            "families": split_families.get(split).map_or(0, BTreeSet::len),
        }))).collect::<BTreeMap<_, _>>(),
        "families_crossing_split": crossing,
        "validation_strata": strata,
        "by_source": by_source,
        "historical_per_id_split": {
            "families_cut_across_split": cut,
            "records_in_cut_families": cut_records,
        },
        "existing_split": if has_existing { json!({
            "families_crossing": existing_crossing_count,
            "crossings_listed": existing_crossings,
        }) } else { Value::Null },
    })
}
