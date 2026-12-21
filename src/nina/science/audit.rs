//! Split-overlap and training-data audits for science records.
//!
//! [`split_overlap`] (A05, D09, R03) compares every evaluation record with
//! every training record by exact text and ID, NFKC-normalized word stem,
//! near-lexical similarity (word-trigram Jaccard or character edit
//! similarity), declared source identity (family, support passage, source
//! record) and shared answer sets, then groups connected records and
//! reports every group that crosses the split. Semantic equivalence beyond
//! lexical overlap is not measured here.
//!
//! [`data_audit`] (A01, A02, A04, D01, D02) reports per-source gold-position
//! counts with a skew gate and a label-prior baseline, unique family and
//! exposure counts, and domain and length-bucket coverage with every
//! excluded record's reason.
//!
//! Both read JSONL with either the science shape (`question`, `options`,
//! `correct`) or the lesson shape (`prompt`, `completion`), plus optional
//! `id`, `source`, `domain`, `family`, `support`, `support_id` and
//! `source_id`.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::hash::{DefaultHasher, Hash, Hasher};

use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use serde_json::{json, Value};
use unicode_normalization::UnicodeNormalization;

use super::stats::chi_square;
use super::{fit_prompt, sha256_hex, LETTERS};

#[derive(Debug, Clone, Default, Deserialize)]
struct RawRecord {
    #[serde(default)]
    id: Option<Value>,
    #[serde(default)]
    question: Option<String>,
    #[serde(default)]
    options: Option<Vec<String>>,
    #[serde(default)]
    correct: Option<usize>,
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default)]
    completion: Option<String>,
    #[serde(default)]
    source: Option<String>,
    #[serde(default)]
    domain: Option<String>,
    #[serde(default)]
    family: Option<String>,
    #[serde(default)]
    support: Option<String>,
    #[serde(default)]
    support_id: Option<String>,
    #[serde(default)]
    source_id: Option<String>,
}

/// The audit's view of one record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuditRecord {
    /// Record ID (`line:N` when absent).
    pub id: String,
    /// Question text (the prompt's question block for lessons).
    pub question: String,
    /// Options in presented order (parsed from the prompt for lessons).
    pub options: Vec<String>,
    /// Zero-based gold position, when known.
    pub gold: Option<usize>,
    /// Source collection.
    pub source: String,
    /// Domain (falls back to the source).
    pub domain: String,
    /// Declared family, when present.
    pub family: Option<String>,
    /// Source-identity keys.
    pub identity: Vec<String>,
    /// Lesson prompt and completion, when the record is a lesson.
    pub lesson: Option<(String, String)>,
}

fn option_line(line: &str, index: usize) -> Option<String> {
    let letter = LETTERS.get(index)?;
    line.strip_prefix(&format!("{letter}. ")).map(str::to_owned)
}

/// Split a rendered `Question:` prompt into its question and options.
pub fn split_lesson_prompt(prompt: &str) -> (String, Vec<String>) {
    let body = prompt.strip_prefix("Question:\n").unwrap_or(prompt);
    let mut question = Vec::new();
    let mut options = Vec::new();
    for line in body.lines() {
        if line == "Answer:" {
            break;
        }
        if let Some(option) = option_line(line, options.len()) {
            options.push(option);
        } else if options.is_empty() {
            question.push(line);
        }
    }
    (question.join("\n"), options)
}

/// Parse audit records from JSONL.
pub fn parse_records(text: &str) -> Result<Vec<AuditRecord>> {
    let mut out = Vec::new();
    for (line, raw) in text.lines().enumerate() {
        if raw.trim().is_empty() {
            continue;
        }
        let r: RawRecord = serde_json::from_str(raw)
            .with_context(|| format!("audit record on line {}", line + 1))?;
        let id = match r.id {
            Some(Value::String(s)) => s,
            Some(other) => other.to_string(),
            None => format!("line:{}", line + 1),
        };
        let (question, options, gold, lesson) = match (r.question, r.prompt, r.completion) {
            (Some(question), _, _) => {
                let options = r.options.unwrap_or_default(); // audit-allow: an absent Option uses its existing default value; this does not discard a Result
                (question, options, r.correct, None)
            }
            (None, Some(prompt), completion) => {
                let (question, options) = split_lesson_prompt(&prompt);
                let completion = completion.unwrap_or_default(); // audit-allow: an absent Option uses its existing default value; this does not discard a Result
                let mut chars = completion.trim().chars();
                let gold = match (chars.next(), chars.next()) {
                    (Some(c), None) => LETTERS.iter().position(|&l| l == c),
                    _ => r.correct,
                };
                (question, options, gold, Some((prompt, completion)))
            }
            (None, None, _) => {
                anyhow::bail!("record {id} has neither a question nor a prompt")
            }
        };
        let source = r.source.unwrap_or_else(|| "unknown".to_owned());
        let mut identity = Vec::new();
        if let Some(family) = &r.family {
            identity.push(format!("family:{family}"));
        }
        if let Some(support_id) = &r.support_id {
            identity.push(format!("support_id:{support_id}"));
        }
        if let Some(support) = &r.support {
            let stem = normalized_stem(support);
            if !stem.is_empty() {
                identity.push(format!("support:{}", sha256_hex(stem.as_bytes())));
            }
        }
        if let Some(source_id) = &r.source_id {
            identity.push(format!("source_id:{source}/{source_id}"));
        }
        out.push(AuditRecord {
            id,
            question,
            options,
            gold,
            domain: r.domain.unwrap_or_else(|| source.clone()),
            source,
            family: r.family,
            identity,
            lesson,
        });
    }
    Ok(out)
}

/// NFKC-normalized, lowercased word tokens (letters, digits, underscore).
pub fn tokens(text: &str) -> Vec<String> {
    let folded: String = text.nfkc().flat_map(char::to_lowercase).collect();
    folded
        .split(|c: char| !(c.is_alphanumeric() || c == '_'))
        .filter(|w| !w.is_empty())
        .map(str::to_owned)
        .collect()
}

/// The normalized stem: [`tokens`] joined by single spaces.
pub fn normalized_stem(text: &str) -> String {
    tokens(text).join(" ")
}

fn hash_str(text: &str) -> u64 {
    let mut h = DefaultHasher::new();
    text.hash(&mut h);
    h.finish()
}

/// Sorted, deduplicated hashed word trigrams (the whole token sequence when
/// it has fewer than three tokens).
pub fn shingles(tokens: &[String]) -> Vec<u64> {
    let mut out: Vec<u64> = if tokens.len() < 3 {
        if tokens.is_empty() {
            Vec::new()
        } else {
            vec![hash_str(&tokens.join(" "))]
        }
    } else {
        tokens.windows(3).map(|w| hash_str(&w.join(" "))).collect()
    };
    out.sort_unstable();
    out.dedup();
    out
}

/// Jaccard similarity of two sorted, deduplicated sets.
pub fn jaccard(a: &[u64], b: &[u64]) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 0.0;
    }
    let (mut i, mut j, mut both) = (0, 0, 0usize);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                both += 1;
                i += 1;
                j += 1;
            }
        }
    }
    both as f64 / (a.len() + b.len() - both) as f64 // audit-allow: set sizes below 2^52
}

/// `1 - levenshtein(a, b) / max(len)` over characters.
pub fn edit_similarity(a: &str, b: &str) -> f64 {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let longest = a.len().max(b.len());
    if longest == 0 {
        return 1.0;
    }
    let mut previous: Vec<usize> = (0..=b.len()).collect();
    let mut current = vec![0usize; b.len() + 1];
    for (i, ca) in a.iter().enumerate() {
        current[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            let substitution = previous[j] + usize::from(ca != cb);
            current[j + 1] = substitution.min(previous[j + 1] + 1).min(current[j] + 1);
        }
        std::mem::swap(&mut previous, &mut current);
    }
    1.0 - previous[b.len()] as f64 / longest as f64 // audit-allow: string lengths
}

/// Near-duplicate thresholds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OverlapThresholds {
    /// Word-trigram Jaccard at or above which two questions are near
    /// duplicates.
    pub jaccard: f64,
    /// Character edit similarity at or above which two questions are near
    /// duplicates.
    pub edit: f64,
    /// Candidates below this Jaccard skip the edit check.
    pub candidate_floor: f64,
    /// Trigrams shared by more training records than this do not generate
    /// candidates (they still count in the Jaccard of other candidates).
    pub max_postings: usize,
}

impl Default for OverlapThresholds {
    fn default() -> Self {
        Self {
            jaccard: 0.5,
            edit: 0.85,
            candidate_floor: 0.2,
            max_postings: 5_000,
        }
    }
}

fn answer_set_key(record: &AuditRecord) -> Option<String> {
    if record.options.len() < 3 {
        return None;
    }
    let gold = normalized_stem(record.options.get(record.gold?)?);
    let mut options: Vec<String> = record.options.iter().map(|o| normalized_stem(o)).collect();
    options.sort();
    Some(format!("{}|{gold}", options.join("\u{1f}")))
}

struct Features {
    stem: String,
    shingles: Vec<u64>,
}

fn features(records: &[AuditRecord]) -> Vec<Features> {
    records
        .iter()
        .map(|r| {
            let t = tokens(&r.question);
            Features {
                stem: t.join(" "),
                shingles: shingles(&t),
            }
        })
        .collect()
}

/// Kinds of overlap with one training record, its trigram Jaccard and, when
/// computed, its edit similarity.
type Match<'a> = (BTreeSet<&'a str>, f64, Option<f64>);

/// Gold position and normalized gold text of each row, by family.
type FamilyRows = BTreeMap<String, Vec<(Option<usize>, String)>>;

/// Accepted count, exclusion reasons, accepted widths and excluded widths.
type Coverage<'a> = (usize, BTreeMap<&'a str, usize>, Vec<usize>, Vec<usize>);

fn find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

/// Audit overlap between a training split and an evaluation split. Every
/// evaluation record with any match is listed with the matching training
/// IDs, match kinds and similarities. `clean` is true only when no group
/// of connected records crosses the split.
pub fn split_overlap(
    train: &[AuditRecord],
    eval: &[AuditRecord],
    thresholds: &OverlapThresholds,
) -> Value {
    let train_features = features(train);
    let eval_features = features(eval);
    let mut by_text: HashMap<&str, Vec<usize>> = HashMap::new();
    let mut by_id: HashMap<&str, Vec<usize>> = HashMap::new();
    let mut by_stem: HashMap<&str, Vec<usize>> = HashMap::new();
    let mut by_identity: HashMap<&str, Vec<usize>> = HashMap::new();
    let mut by_answers: HashMap<String, Vec<usize>> = HashMap::new();
    let mut postings: HashMap<u64, Vec<usize>> = HashMap::new();
    for (i, (record, f)) in train.iter().zip(&train_features).enumerate() {
        if !record.question.trim().is_empty() {
            by_text.entry(record.question.as_str()).or_default().push(i);
        }
        by_id.entry(record.id.as_str()).or_default().push(i);
        if !f.stem.is_empty() {
            by_stem.entry(f.stem.as_str()).or_default().push(i);
        }
        for key in &record.identity {
            by_identity.entry(key.as_str()).or_default().push(i);
        }
        if let Some(key) = answer_set_key(record) {
            by_answers.entry(key).or_default().push(i);
        }
        for s in &f.shingles {
            postings.entry(*s).or_default().push(i);
        }
    }
    let mut parent: Vec<usize> = (0..train.len() + eval.len()).collect();
    let mut kinds_count: BTreeMap<&str, usize> = BTreeMap::new();
    let mut flagged = Vec::new();
    for (e, (record, f)) in eval.iter().zip(&eval_features).enumerate() {
        let mut matches: BTreeMap<usize, Match<'_>> = BTreeMap::new();
        let mut add = |i: usize, kind: &'static str| {
            matches
                .entry(i)
                .or_insert_with(|| (BTreeSet::new(), 0.0, None))
                .0
                .insert(kind);
        };
        for &i in by_text.get(record.question.as_str()).into_iter().flatten() {
            add(i, "exact_text");
        }
        for &i in by_id.get(record.id.as_str()).into_iter().flatten() {
            add(i, "same_id");
        }
        if !f.stem.is_empty() {
            for &i in by_stem.get(f.stem.as_str()).into_iter().flatten() {
                add(i, "normalized_stem");
            }
        }
        for key in &record.identity {
            for &i in by_identity.get(key.as_str()).into_iter().flatten() {
                add(i, "source_identity");
            }
        }
        if let Some(key) = answer_set_key(record) {
            for &i in by_answers.get(&key).into_iter().flatten() {
                add(i, "answer_set");
            }
        }
        let mut candidates: BTreeSet<usize> = BTreeSet::new();
        for s in &f.shingles {
            if let Some(list) = postings
                .get(s)
                .filter(|l| l.len() <= thresholds.max_postings)
            {
                candidates.extend(list.iter().copied());
            }
        }
        for i in candidates {
            let Some(other) = train_features.get(i) else {
                continue;
            };
            if other.stem == f.stem {
                continue;
            }
            let j = jaccard(&f.shingles, &other.shingles);
            let edit = (j >= thresholds.candidate_floor && j < thresholds.jaccard)
                .then(|| edit_similarity(&f.stem, &other.stem));
            if j >= thresholds.jaccard || edit.is_some_and(|x| x >= thresholds.edit) {
                let entry = matches
                    .entry(i)
                    .or_insert_with(|| (BTreeSet::new(), 0.0, None));
                entry.0.insert("near_lexical");
                entry.1 = j;
                entry.2 = edit;
            }
        }
        if matches.is_empty() {
            continue;
        }
        let mut kinds: BTreeSet<&str> = BTreeSet::new();
        for (&i, (k, _, _)) in &matches {
            kinds.extend(k.iter().copied());
            let a = find(&mut parent, i);
            let b = find(&mut parent, train.len() + e);
            parent[a] = b;
        }
        for kind in &kinds {
            *kinds_count.entry(*kind).or_default() += 1;
        }
        let mut listed: Vec<(&usize, &Match<'_>)> = matches.iter().collect();
        listed.sort_by(|a, b| b.1 .1.total_cmp(&a.1 .1));
        flagged.push(json!({
            "eval_id": record.id,
            "kinds": kinds,
            "train_matches": matches.len(),
            "examples": listed.iter().take(5).map(|(i, (k, j, edit))| json!({
                "train_id": train.get(**i).map(|r| r.id.as_str()),
                "kinds": k, "trigram_jaccard": j, "edit_similarity": edit,
            })).collect::<Vec<_>>(),
        }));
    }
    let mut groups: BTreeMap<usize, (usize, usize)> = BTreeMap::new();
    for node in 0..parent.len() {
        let root = find(&mut parent, node);
        let entry = groups.entry(root).or_default();
        if node < train.len() {
            entry.0 += 1;
        } else {
            entry.1 += 1;
        }
    }
    let crossing = groups.values().filter(|(t, e)| *t > 0 && *e > 0).count();
    json!({
        "train_records": train.len(),
        "eval_records": eval.len(),
        "thresholds": {
            "trigram_jaccard": thresholds.jaccard, "edit_similarity": thresholds.edit,
            "candidate_floor": thresholds.candidate_floor, "max_postings": thresholds.max_postings,
        },
        "eval_records_flagged": flagged.len(),
        "eval_records_by_kind": kinds_count,
        "crossing_groups": crossing,
        "clean": crossing == 0,
        "flagged": flagged,
        "method": "exact text and ID; NFKC lowercase word stem; word-trigram Jaccard or character \
                   edit similarity; declared family, support passage and source record identity; \
                   identical normalized answer sets (3+ options). Semantic equivalence is not measured.",
    })
}

/// Options for [`data_audit`].
#[derive(Debug, Clone, PartialEq)]
pub struct DataAuditOptions {
    /// Byte context records must fit.
    pub context: usize,
    /// A source fails the skew gate when its largest gold-position share
    /// exceeds this multiple of the uniform share and the chi-square test
    /// rejects uniformity at `alpha`.
    pub max_share_ratio: f64,
    /// Significance level of the skew gate.
    pub alpha: f64,
    /// Upper bounds of the length buckets, in positions.
    pub buckets: Vec<usize>,
    /// Admit science records whose prompt had to be clipped.
    pub keep_clipped: bool,
}

impl Default for DataAuditOptions {
    fn default() -> Self {
        Self {
            context: 256,
            max_share_ratio: 1.25,
            alpha: 0.01,
            buckets: vec![128, 256, 512, 1024],
            keep_clipped: false,
        }
    }
}

fn quantiles(mut values: Vec<usize>) -> Value {
    if values.is_empty() {
        return Value::Null;
    }
    values.sort_unstable();
    let at = |q: f64| {
        let rank = ((q * values.len() as f64).ceil() as usize).clamp(1, values.len()); // audit-allow: nearest rank in [1, len]
        values.get(rank - 1).copied().unwrap_or(0)
    };
    json!({"p50": at(0.5), "p90": at(0.9), "p99": at(0.99), "max": values.last()})
}

#[derive(Default)]
struct PositionTally {
    counts: [usize; 8],
    expected: [f64; 8],
    n: usize,
}

impl PositionTally {
    fn add(&mut self, gold: usize, choices: usize) {
        if let Some(slot) = self.counts.get_mut(gold) {
            *slot += 1;
        }
        let k = choices.clamp(2, 8);
        for slot in self.expected.iter_mut().take(k) {
            *slot += 1.0 / k as f64; // audit-allow: k <= 8
        }
        self.n += 1;
    }

    fn report(&self, options: &DataAuditOptions) -> (Value, bool) {
        let observed: Vec<f64> = self.counts.iter().map(|&c| c as f64).collect(); // audit-allow: counts
        let (statistic, p) = chi_square(&observed, &self.expected);
        let n = self.n.max(1) as f64; // audit-allow: a count
        let max_count = self.counts.iter().copied().max().unwrap_or(0);
        let max_share = max_count as f64 / n; // audit-allow: a count
        let uniform_share = self.expected.iter().copied().fold(0.0, f64::max) / n;
        let skewed =
            self.n > 0 && max_share > options.max_share_ratio * uniform_share && p < options.alpha;
        let letters: BTreeMap<String, usize> = LETTERS
            .iter()
            .zip(self.counts)
            .filter(|(_, c)| *c > 0)
            .map(|(l, c)| (l.to_string(), c))
            .collect();
        (
            json!({
                "records": self.n, "gold_positions": letters,
                "max_share": max_share, "uniform_share": uniform_share,
                "chi_square": statistic, "p_uniform": p,
                "label_prior_accuracy": max_share,
                "skew_gate": if skewed { "fail" } else { "pass" },
            }),
            !skewed,
        )
    }
}

/// Audit a training ledger: gold-position skew per source (with a gate and
/// the label-prior baseline), unique families and exposures, and domain and
/// length coverage with every exclusion reason.
pub fn data_audit(records: &[AuditRecord], options: &DataAuditOptions) -> Result<Value> {
    ensure!(
        !records.is_empty(),
        "the data audit needs at least one record"
    );
    ensure!(
        options.max_share_ratio >= 1.0 && options.alpha > 0.0 && options.alpha < 1.0,
        "skew gate needs a share ratio of at least one and alpha in (0, 1)"
    );
    let mut seen = BTreeSet::new();
    let mut by_source: BTreeMap<&str, PositionTally> = BTreeMap::new();
    let mut by_source_accepted: BTreeMap<&str, PositionTally> = BTreeMap::new();
    let mut all = PositionTally::default();
    let mut all_accepted = PositionTally::default();
    let mut all_families: BTreeSet<String> = BTreeSet::new();
    let mut families: BTreeMap<&str, FamilyRows> = BTreeMap::new();
    let mut coverage: BTreeMap<&str, Coverage<'_>> = BTreeMap::new();
    let mut buckets: BTreeMap<&str, BTreeMap<String, usize>> = BTreeMap::new();
    let mut excluded_ids = Vec::new();
    let mut accepted_total = 0;
    for record in records {
        let mut reasons: Vec<&str> = Vec::new();
        if !seen.insert(record.id.as_str()) {
            reasons.push("duplicate_id");
        }
        if record
            .gold
            .is_none_or(|g| !record.options.is_empty() && g >= record.options.len())
        {
            reasons.push("missing_or_invalid_gold");
        }
        let width = match &record.lesson {
            Some((prompt, completion)) => {
                let width = prompt.len() + completion.len() + 2;
                if width > options.context {
                    reasons.push("over_context");
                }
                width
            }
            None => {
                let opts: Vec<&str> = record.options.iter().map(String::as_str).collect();
                let lines: Vec<String> = opts
                    .iter()
                    .zip(LETTERS)
                    .map(|(o, l)| format!("{l}. {o}"))
                    .collect();
                let width = format!(
                    "Question:\n{}\n{}\nAnswer:\n",
                    record.question,
                    lines.join("\n")
                )
                .len()
                    + 3;
                match fit_prompt(&record.question, &opts, options.context) {
                    Ok(fitted) if !fitted.intact && !options.keep_clipped => {
                        reasons.push("clipped")
                    }
                    Ok(_) => {}
                    Err(_) => reasons.push("unrenderable"),
                }
                width
            }
        };
        let accepted = reasons.is_empty();
        let gold = record
            .gold
            .filter(|&g| record.options.is_empty() || g < record.options.len());
        let choices = |gold: usize| {
            if record.options.len() >= 2 {
                record.options.len()
            } else {
                (gold + 1).max(4)
            }
        };
        if let Some(gold) = gold {
            by_source
                .entry(record.source.as_str())
                .or_default()
                .add(gold, choices(gold));
            all.add(gold, choices(gold));
        }
        let family = record
            .family
            .clone()
            .unwrap_or_else(|| normalized_stem(&record.question));
        all_families.insert(family.clone());
        let entry = coverage.entry(record.domain.as_str()).or_default();
        if accepted {
            accepted_total += 1;
            entry.0 += 1;
            entry.2.push(width);
            let bucket = options
                .buckets
                .iter()
                .find(|&&b| width <= b)
                .map_or_else(|| "over_largest".to_owned(), |b| format!("<={b}"));
            *buckets
                .entry(record.domain.as_str())
                .or_default()
                .entry(bucket)
                .or_default() += 1;
            if let Some(gold) = gold {
                by_source_accepted
                    .entry(record.source.as_str())
                    .or_default()
                    .add(gold, choices(gold));
                all_accepted.add(gold, choices(gold));
            }
            let gold_text = record
                .gold
                .and_then(|g| record.options.get(g))
                .map(|o| normalized_stem(o))
                .unwrap_or_default(); // audit-allow: an absent Option uses its existing default value; this does not discard a Result
            families
                .entry(record.source.as_str())
                .or_default()
                .entry(family)
                .or_default()
                .push((record.gold, gold_text));
        } else {
            entry.3.push(width);
            for reason in &reasons {
                *entry.1.entry(*reason).or_default() += 1;
            }
            excluded_ids.push(json!({"id": record.id, "domain": record.domain, "reasons": reasons, "width": width}));
        }
    }
    let mut gate_passed = true;
    let mut sources = BTreeMap::new();
    for (name, tally) in &by_source {
        let (report, passed) = tally.report(options);
        gate_passed &= passed;
        sources.insert(name.to_string(), report);
    }
    let accepted_sources: BTreeMap<String, Value> = by_source_accepted
        .iter()
        .map(|(name, tally)| (name.to_string(), tally.report(options).0))
        .collect();
    let (all_report, _) = all.report(options);
    let (all_accepted_report, _) = all_accepted.report(options);
    let mut family_report = BTreeMap::new();
    let mut total_families = 0;
    for (source, fams) in &families {
        let rows: usize = fams.values().map(Vec::len).sum();
        let balanced = fams
            .values()
            .filter(|rows| {
                let mut positions: Vec<usize> = rows.iter().filter_map(|(g, _)| *g).collect();
                positions.sort_unstable();
                rows.len() > 1 && positions == (0..rows.len()).collect::<Vec<_>>()
            })
            .count();
        let inconsistent_gold = fams
            .values()
            .filter(|rows| rows.iter().map(|(_, t)| t).collect::<BTreeSet<_>>().len() > 1)
            .count();
        total_families += fams.len();
        family_report.insert(
            source.to_string(),
            json!({
                "rows": rows, "unique_families": fams.len(),
                "exposures_per_family": rows as f64 / fams.len().max(1) as f64, // audit-allow: counts
                "rotation_balanced_families": balanced,
                "families_with_inconsistent_gold_text": inconsistent_gold,
            }),
        );
    }
    let coverage_report: BTreeMap<String, Value> = coverage
        .into_iter()
        .map(
            |(domain, (accepted, reasons, accepted_widths, excluded_widths))| {
                let excluded = excluded_widths.len();
                (
                    domain.to_string(),
                    json!({
                        "accepted": accepted, "excluded": excluded,
                        "coverage": accepted as f64 / (accepted + excluded).max(1) as f64, // audit-allow: counts
                        "excluded_by_reason": reasons,
                        "accepted_width": quantiles(accepted_widths),
                        "excluded_width": quantiles(excluded_widths),
                        "accepted_by_bucket": buckets.get(domain),
                    }),
                )
            },
        )
        .collect();
    Ok(json!({
        "records": records.len(),
        "accepted": accepted_total,
        "excluded": records.len() - accepted_total,
        "context": options.context,
        "target_positions": {
            "by_source": sources, "all_records": all_report,
            "by_source_accepted": accepted_sources, "all_accepted": all_accepted_report,
            "gate_scope": "every record with a valid gold position, before admission",
            "gate": {"max_share_ratio": options.max_share_ratio, "alpha": options.alpha},
            "gate_passed": gate_passed,
        },
        "families": {
            "unique_families_accepted": total_families,
            "unique_families_all_records": all_families.len(),
            "by_source": family_report,
        },
        "coverage": {"by_domain": coverage_report, "buckets": options.buckets},
        "excluded_records": excluded_ids,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn science(id: &str, question: &str, source: &str, gold: usize) -> String {
        json!({"id": id, "question": question, "options": ["alpha", "beta", "gamma", "delta"],
               "correct": gold, "source": source})
        .to_string()
    }

    #[test]
    fn split_overlap_flags_stem_support_and_paraphrase_groups() -> Result<()> {
        let train = parse_records(
            &[
                science("t1", "What is the boiling point of water at sea level?", "a", 0),
                json!({"id": "t2", "question": "Why do leaves change colour?", "options": ["w","x","y","z"],
                       "correct": 1, "source": "sciq", "support_id": "passage-7"}).to_string(),
                science("t3", "Which gas do plants absorb from the air during photosynthesis?", "a", 2),
                science("t4", "How many legs does a spider have?", "a", 3),
            ]
            .join("\n"),
        )?;
        let eval = parse_records(
            &[
                // Same stem: case and punctuation differ.
                science("e1", "what is the BOILING point of water, at sea-level", "b", 1),
                // Shared support passage, different wording.
                json!({"id": "e2", "question": "What pigment fades in autumn?", "options": ["p","q","r","s"],
                       "correct": 0, "source": "sciq", "support_id": "passage-7"}).to_string(),
                // Cross-source paraphrase; its gold text matches no training
                // record, so no answer-set link joins the groups.
                science("e3", "During photosynthesis, which gas do plants absorb from the air?", "c", 1),
                // Unrelated.
                json!({"id": "e4", "question": "What is the capital of Peru?", "options": ["m","n","o","k"],
                       "correct": 0, "source": "geo"}).to_string(),
            ]
            .join("\n"),
        )?;
        let report = split_overlap(&train, &eval, &OverlapThresholds::default());
        assert_eq!(report["eval_records_flagged"], 3, "{report:#}");
        assert_eq!(report["eval_records_by_kind"]["normalized_stem"], 1);
        assert_eq!(report["eval_records_by_kind"]["source_identity"], 1);
        assert_eq!(report["eval_records_by_kind"]["near_lexical"], 1);
        assert_eq!(report["crossing_groups"], 3);
        assert_eq!(report["clean"], false);
        let flagged: Vec<&str> = report["flagged"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|f| f["eval_id"].as_str())
            .collect();
        assert_eq!(flagged, ["e1", "e2", "e3"]);
        // The same option set and gold text as t4 under a new question.
        let shared = parse_records(&science("e5", "Name the fourth Greek letter.", "d", 3))?;
        let report = split_overlap(&train, &shared, &OverlapThresholds::default());
        assert_eq!(
            report["eval_records_by_kind"]["answer_set"], 1,
            "{report:#}"
        );
        let clean = split_overlap(&train, &eval[3..], &OverlapThresholds::default());
        assert_eq!(clean["clean"], true);
        assert_eq!(clean["crossing_groups"], 0);
        Ok(())
    }

    #[test]
    fn similarity_measures_match_hand_counts() {
        let a = tokens("Which gas do plants absorb from the air during photosynthesis?");
        let b = tokens("During photosynthesis, which gas do plants absorb from the air?");
        // 8 trigrams each, 6 shared: 6 / 10.
        assert!((jaccard(&shingles(&a), &shingles(&b)) - 0.6).abs() < 1e-12);
        assert!((edit_similarity("kitten", "sitting") - (1.0 - 3.0 / 7.0)).abs() < 1e-12);
        assert_eq!(normalized_stem("Ｈｅｌｌｏ,  World!"), "hello world");
    }

    #[test]
    fn data_audit_gates_letter_skew_and_counts_families() -> Result<()> {
        let mut lines = Vec::new();
        // Source "sciq": every gold on A (the packer's answer-first bug).
        for i in 0..40 {
            lines.push(science(
                &format!("s{i}"),
                &format!("SciQ question number {i}?"),
                "sciq",
                0,
            ));
        }
        // Source "arc": two families rotated through every position.
        for family in 0..10 {
            for gold in 0..4 {
                lines.push(
                    json!({"id": format!("a{family}-{gold}"), "question": format!("ARC family {family}?"),
                           "options": ["alpha", "beta", "gamma", "delta"], "correct": gold,
                           "source": "arc", "domain": "physics"})
                    .to_string(),
                );
            }
        }
        // A lesson that overflows the context, and one with no gold letter.
        lines.push(json!({"id": "long", "prompt": format!("Question:\n{}\nA. x\nB. y\nAnswer:\n", "w".repeat(400)),
                          "completion": "A", "source": "arc", "domain": "math"}).to_string());
        lines.push(
            json!({"id": "nogold", "prompt": "Question:\nq?\nA. x\nB. y\nAnswer:\n",
                          "completion": "maybe", "source": "arc", "domain": "math"})
            .to_string(),
        );
        let records = parse_records(&lines.join("\n"))?;
        let report = data_audit(&records, &DataAuditOptions::default())?;
        let positions = &report["target_positions"];
        assert_eq!(
            positions["by_source"]["sciq"]["skew_gate"], "fail",
            "{positions:#}"
        );
        assert_eq!(positions["by_source"]["sciq"]["label_prior_accuracy"], 1.0);
        assert_eq!(positions["by_source"]["arc"]["skew_gate"], "pass");
        assert_eq!(positions["gate_passed"], false);
        assert_eq!(
            report["families"]["by_source"]["arc"]["unique_families"],
            10
        );
        assert_eq!(
            report["families"]["by_source"]["arc"]["rotation_balanced_families"],
            10
        );
        assert_eq!(
            report["families"]["by_source"]["arc"]["exposures_per_family"],
            4.0
        );
        assert_eq!(
            report["families"]["by_source"]["sciq"]["unique_families"],
            40
        );
        assert_eq!(report["accepted"], 80);
        assert_eq!(report["coverage"]["by_domain"]["math"]["excluded"], 2);
        assert_eq!(
            report["coverage"]["by_domain"]["math"]["excluded_by_reason"]["over_context"],
            1
        );
        assert_eq!(
            report["coverage"]["by_domain"]["math"]["excluded_by_reason"]
                ["missing_or_invalid_gold"],
            1
        );
        Ok(())
    }
}
