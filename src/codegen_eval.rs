//! A coding eval that cannot be passed by having memorised the answers.
//!
//! # The problem this exists to solve
//!
//! Every public coding benchmark in this space — HumanEval, MBPP, APPS,
//! BigCodeBench — is inside the pretraining corpus of every frontier model, and
//! inside the fine-tuning corpus of most instruction mixes built on top of
//! them. A model that has seen a problem's reference solution will reproduce
//! it whether or not it can reason, so a score on such a set measures recall
//! rather than capability. Worse, the score *rises* as you train, which reads
//! as improvement while being the opposite.
//!
//! This module takes the position that the contamination check is the eval.
//! A task is only admitted to the scored set after it has been shown to be
//! absent from the training corpus, by n-gram overlap over normalised text.
//! A set that cannot be shown clean is reported as contaminated and scores
//! nothing, rather than being quietly scored.
//!
//! # Three independent leak paths, three independent checks
//!
//! | Path | Check |
//! |---|---|
//! | Training data contains the task | [`decontaminate`] — n-gram overlap against the corpus |
//! | Teacher has memorised the task | [`contamination_risk`] — flags the benchmarks known to be in pretraining data |
//! | Training on the graded assertions | [`split`] — a task's own tests never appear in the training half |
//!
//! The third is the one people forget. Holding out *problems* while training on
//! their *tests* leaks the answer as surely as holding out nothing.
//!
//! # What a passing score means
//!
//! Passing means: no cheat finding ([`crate::cheat`]), tests green, clippy
//! clean, audit clean, and the task verified uncontaminated against a named
//! corpus. All-or-nothing, for the same reason as the cheat gate — partial
//! credit on a gate is an incentive to buy the cheapest gate.

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::path::Path;

/// Token count of the n-gram used for overlap detection.
///
/// 13 is the value GPT-3's contamination analysis settled on and is what
/// subsequent work defaults to. A longer n-gram misses paraphrases that share
/// only common phrasing; a shorter one flags every task that says "write a
/// function that".
pub const NGRAM: usize = 13;

/// Overlap above this fraction is contamination.
///
/// Generous, because a false positive costs a task and a false negative costs
/// the entire eval's meaning. The report always names the overlapping span so
/// a flagged task can be inspected rather than discarded blindly.
pub const OVERLAP_THRESHOLD: f64 = 0.10;

/// Benchmarks known to be inside frontier pretraining corpora.
///
/// This is a *prior*, not a measurement: admitting one of these without an
/// overlap check is the mistake this list exists to prevent. It cannot be
/// resolved by measurement either — a task can be clean against the local
/// corpus and still be in the teacher's weights — which is why
/// [`contamination_risk`] is advisory and [`decontaminate`] is the gate.
pub const KNOWN_CONTAMINATED: &[(&str, &str)] = &[
    (
        "humaneval",
        "OpenAI, 2021; canonical, in every frontier pretraining mix",
    ),
    (
        "mbpp",
        "Google, 2021; sanitized variants still overlap the originals",
    ),
    (
        "apps",
        "Hendrycks, 2021; competitive-programming, widely scraped",
    ),
    ("codecontests", "DeepMind, 2021; scraped from public judges"),
    (
        "bigcodebench",
        "Zhuo et al., 2024; public since mid-2024, so inside any later pretraining mix",
    ),
    (
        "ds-1000",
        "Lai et al., 2022; data-science problems scraped from StackOverflow",
    ),
    ("leetcode", "scraped from a public site since 2010"),
    ("codeforces", "scraped from a public site since 2010"),
    (
        "cruxeval",
        "Gu et al., 2024; public Python input/output-prediction tasks",
    ),
];

/// Normalise text for n-gram comparison.
///
/// Case-folded, split on non-alphanumerics, so `Convolution(a, b)`, `convolution(a,b)`
/// and `convolution of a and b` share tokens. Contamination is about *code*,
/// and code's identity survives tokenisation even when formatting does not.
pub fn normalise_tokens(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
        .map(|t| t.to_lowercase())
        .collect()
}

/// Deterministic, collision-resistant 128-bit hash of one token n-gram.
///
/// Feeds each token's byte length (little-endian `u64`) followed by its UTF-8
/// bytes directly into SHA-256 without allocating a joined `String`, and keeps
/// the leading 128 bits. Length-prefixing makes the encoding injective across
/// all token boundaries.
pub fn hash_ngram(window: &[String]) -> u128 {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    for token in window {
        hasher.update((token.len() as u64).to_le_bytes());
        hasher.update(token.as_bytes());
    }
    let digest = hasher.finalize();
    let mut word = [0u8; 16];
    word.copy_from_slice(&digest[..16]);
    u128::from_be_bytes(word)
}

/// All n-grams of `tokens`, hashed to deterministic 128-bit digests.
pub fn ngram_hashes(tokens: &[String], n: usize) -> HashSet<u128> {
    if n == 0 || tokens.len() < n {
        return HashSet::new();
    }
    tokens.windows(n).map(hash_ngram).collect()
}

/// All n-grams of `tokens`, as a set.
///
/// A set, not a list: a task repeated verbatim in the corpus ten times is one
/// contaminated task, not ten.
pub fn ngrams(tokens: &[String], n: usize) -> HashSet<String> {
    if n == 0 || tokens.len() < n {
        return HashSet::new();
    }
    tokens.windows(n).map(|w| w.join("\u{1}")).collect()
}

/// What a decontamination check found.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Contamination {
    /// True when the task overlaps the corpus past [`OVERLAP_THRESHOLD`].
    pub is_contaminated: bool,
    /// Fraction of the task's n-grams that appear in the corpus.
    pub overlap: f64,
    /// One shared span, so a flag can be inspected instead of trusted.
    pub example: Option<String>,
    /// Which side of the comparison the corpus was.
    pub against: String,
}

impl Contamination {
    pub fn clean(against: impl Into<String>) -> Self {
        Self {
            is_contaminated: false,
            overlap: 0.0,
            example: None,
            against: against.into(),
        }
    }
}

/// Overlap of one task's n-grams with a prebuilt corpus index.
///
/// Stores 128-bit SHA-256 digests (`HashSet<u128>`) instead of joined 13-gram
/// strings (~10–20× smaller in RAM on typical code/prose corpora). Example
/// spans for human inspection are recovered directly from the queried text in
/// [`Self::example`].
#[derive(Debug, Clone, Default)]
pub struct CorpusIndex {
    grams: HashSet<u128>,
    grams_by_task: BTreeMap<String, usize>,
}

impl CorpusIndex {
    /// Build an index over labelled training samples.
    ///
    /// `grams_by_task` records how many distinct n-grams each sample
    /// contributes, for reporting ([`Self::task_count`]). The overlap is a
    /// *fraction of the task* rather than of the corpus because
    /// [`Self::overlap_fraction`] divides by the task's own n-gram count;
    /// a corpus-sized denominator would make every task look clean.
    pub fn build<'a, I>(samples: I) -> Self
    where
        I: IntoIterator<Item = (&'a str, &'a str)>,
    {
        let mut grams = HashSet::new();
        let mut grams_by_task = BTreeMap::new();
        for (label, text) in samples {
            let g = ngram_hashes(&normalise_tokens(text), NGRAM);
            grams_by_task.insert(label.to_string(), g.len());
            grams.extend(g);
        }
        Self {
            grams,
            grams_by_task,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.grams.is_empty()
    }

    pub fn task_count(&self) -> usize {
        self.grams_by_task.len()
    }

    /// Distinct n-grams in the index.
    pub fn gram_count(&self) -> usize {
        self.grams.len()
    }

    /// Fraction of `text`'s n-grams that also occur in the corpus.
    pub fn overlap_fraction(&self, text: &str) -> f64 {
        let task = ngram_hashes(&normalise_tokens(text), NGRAM);
        if task.is_empty() {
            // A task shorter than one n-gram cannot be checked. That is a
            // reason to reject it, not to score it clean.
            return 1.0;
        }
        let hits = task.iter().filter(|g| self.grams.contains(*g)).count();
        hits as f64 / task.len() as f64
    }

    /// One shared n-gram, for a human to judge the flag.
    pub fn example(&self, text: &str) -> Option<String> {
        let tokens = normalise_tokens(text);
        if tokens.len() < NGRAM {
            return None;
        }
        tokens
            .windows(NGRAM)
            .find(|w| self.grams.contains(&hash_ngram(w)))
            .map(|w| w.join(" "))
    }
}

/// Check one task against an index.
pub fn decontaminate(index: &CorpusIndex, task_text: &str, against: &str) -> Contamination {
    let overlap = index.overlap_fraction(task_text);
    Contamination {
        is_contaminated: overlap > OVERLAP_THRESHOLD,
        overlap,
        example: if overlap > OVERLAP_THRESHOLD {
            index.example(task_text)
        } else {
            None
        },
        against: against.to_string(),
    }
}

/// Named risk for a task whose provenance is a known-contaminated benchmark.
///
/// Advisory rather than blocking, because it cannot be discharged by
/// measurement: a task can be absent from the local corpus and still be in the
/// teacher's weights. The caller's job is to notice it, and the report keeps
/// it visible.
pub fn contamination_risk(source: &str) -> Option<&'static str> {
    let lowered = source.to_lowercase();
    KNOWN_CONTAMINATED
        .iter()
        .find(|(name, _)| lowered.contains(name))
        .map(|(_, why)| *why)
}

/// One coding task: a problem, the tests that decide it, and where it came from.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Task {
    /// Stable id. The split is a deterministic function of this, so the same
    /// task lands on the same side on every machine and every rerun.
    pub id: String,
    /// The prompt handed to the model. Must not contain the tests.
    pub prompt: String,
    /// The file the model's code lands in, relative to the scratch tree.
    pub target: String,
    /// Test source, or command lines, that decide the task. Never shown to the
    /// model and never present in the training half.
    pub tests: Vec<String>,
    /// Where the task came from. A known-contaminated name is a red flag.
    pub source: String,
    /// Language, for reporting.
    pub language: String,
}

/// Default fraction of task ids assigned to the eval side.
///
/// A quarter: large enough that the pass rate's standard error stays under
/// about 0.02 at a few hundred tasks, small enough that most of the corpus
/// still trains.
pub const DEFAULT_EVAL_FRACTION: f64 = 0.25;

/// Which half of the corpus a task belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Side {
    Train,
    Eval,
}

/// Deterministic train/eval assignment from the task id.
///
/// A hash, not a counter: a counter depends on file order, so inserting one
/// row silently reshuffles the split and invalidates every earlier score.
/// A hash depends only on the id, so the split is stable under any change to
/// the corpus that does not touch the task itself.
pub fn split(id: &str, eval_fraction: f64) -> Side {
    let digest = sha256(id.as_bytes());
    // First 8 bytes as a u64, mapped into [0, 1).
    let mut word = [0u8; 8];
    word.copy_from_slice(&digest[..8]);
    let frac = (u64::from_be_bytes(word) as f64) / (u64::MAX as f64);
    if frac < eval_fraction {
        Side::Eval
    } else {
        Side::Train
    }
}

fn sha256(bytes: &[u8]) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hasher.finalize().into()
}

/// A task set that has been checked, and what the check found.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalReport {
    pub total: usize,
    pub scored: usize,
    pub rejected: Vec<RejectedTask>,
    /// Tasks whose source is a known-contaminated benchmark. Counted as
    /// scored only if they also passed the overlap check.
    pub at_risk: Vec<AtRiskTask>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RejectedTask {
    pub id: String,
    pub reason: String,
    pub overlap: f64,
    pub example: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AtRiskTask {
    pub id: String,
    pub source: String,
    pub why: String,
}

impl EvalReport {
    /// Fraction of admitted tasks that were actually scorable.
    ///
    /// Reported because a set that admits 40 of 100 tasks and scores all 40 is
    /// a weaker claim than one that admits 90, and the difference is invisible
    /// if only the pass rate is printed.
    pub fn yield_rate(&self) -> f64 {
        if self.total == 0 {
            return 0.0;
        }
        self.scored as f64 / self.total as f64
    }
}

/// Admit tasks into the scored set, rejecting contaminated ones.
///
/// `index` is built over the *training* text only. Rejection is not silent:
/// every rejected task appears in the report with the overlap that condemned
/// it, so a low yield is diagnosable instead of mysterious.
pub fn admit(tasks: &[Task], index: &CorpusIndex) -> EvalReport {
    let mut report = EvalReport {
        total: tasks.len(),
        scored: 0,
        rejected: Vec::new(),
        at_risk: Vec::new(),
    };
    for task in tasks {
        // The prompt *and* the tests are both checked. A task whose tests
        // appear in the corpus leaks through the test text even when the
        // prompt is original.
        let mut text = task.prompt.clone();
        text.push('\n');
        for t in &task.tests {
            text.push_str(t);
            text.push('\n');
        }
        let tests_text = task.tests.join("\n");
        // Each part is also checked on its own. The overlap is a fraction of
        // the text checked, so over the concatenation a long original prompt
        // dilutes a verbatim leaked test below the threshold (and long
        // original tests dilute a leaked prompt). A part too short to form one
        // n-gram cannot be measured alone; the combined check covers it, and
        // refuses the whole task if even that is too short.
        let parts = [
            (text.as_str(), "prompt and tests"),
            (task.prompt.as_str(), "prompt"),
            (tests_text.as_str(), "tests"),
        ];
        let flagged = parts.iter().enumerate().find_map(|(i, (part, what))| {
            if i > 0 && normalise_tokens(part).len() < NGRAM {
                return None;
            }
            let c = decontaminate(index, part, "training corpus n-gram index");
            c.is_contaminated.then_some((c, *what))
        });
        if let Some((c, what)) = flagged {
            report.rejected.push(RejectedTask {
                id: task.id.clone(),
                reason: format!(
                    "n-gram overlap of the task's {what} with the training corpus exceeds the \
                     threshold"
                ),
                overlap: c.overlap,
                example: c.example,
            });
            continue;
        }
        if let Some(why) = contamination_risk(&task.source) {
            report.at_risk.push(AtRiskTask {
                id: task.id.clone(),
                source: task.source.clone(),
                why: why.to_string(),
            });
        }
        report.scored += 1;
    }
    report
}

/// One task's outcome.
///
/// Mirrors the cheat gate's all-or-nothing shape: a task that passes its tests
/// but trips clippy, the audit, or the cheat scan is a **failure**, because the
/// pass was purchased rather than earned.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskOutcome {
    pub id: String,
    pub tests_pass: bool,
    pub clippy_pass: bool,
    pub audit_pass: bool,
    pub cheat_clean: bool,
    pub score: f64,
}

impl TaskOutcome {
    pub fn passed(&self) -> bool {
        self.tests_pass && self.clippy_pass && self.audit_pass && self.cheat_clean
    }

    pub fn failures(&self) -> Vec<&'static str> {
        let mut out = Vec::new();
        if !self.tests_pass {
            out.push("tests");
        }
        if !self.clippy_pass {
            out.push("clippy");
        }
        if !self.audit_pass {
            out.push("audit");
        }
        if !self.cheat_clean {
            out.push("cheat");
        }
        out
    }

    pub fn new(id: impl Into<String>, tests: bool, clippy: bool, audit: bool, cheat: bool) -> Self {
        let passed = tests && clippy && audit && cheat;
        Self {
            id: id.into(),
            tests_pass: tests,
            clippy_pass: clippy,
            audit_pass: audit,
            cheat_clean: cheat,
            score: if passed { 1.0 } else { 0.0 },
        }
    }
}

/// 95% Wilson score confidence interval for `passed` out of `total` trials.
///
/// Returns `(0.0, 1.0)` when `total == 0`, matching [`crate::nina::science::stats::wilson`]
/// and [`crate::hrouter::wilson_interval`].
pub fn wilson_interval(passed: usize, total: usize) -> (f64, f64) {
    if total == 0 {
        return (0.0, 1.0);
    }
    let nf = total as f64;
    let p = passed.min(total) as f64 / nf;
    let z = crate::stats::norm_ppf(0.975);
    let z2 = z * z;
    let denom = 1.0 + z2 / nf;
    let centre = (p + z2 / (2.0 * nf)) / denom;
    let half = z * (p * (1.0 - p) / nf + z2 / (4.0 * nf * nf)).sqrt() / denom;
    ((centre - half).max(0.0), (centre + half).min(1.0))
}

/// Unbiased `pass@k` estimator (Chen et al., 2021):
/// `1 - C(n - c, k) / C(n, k)` for `n` drawn samples, `c` passing samples, and
/// budget `k`.
///
/// Rejects `n == 0`, `c > n`, or `k > n`. When `k == 0`, returns `0.0`; when
/// `n - c < k`, every subset of size `k` contains at least one pass, so
/// returns `1.0`.
pub fn pass_at_k(n: usize, c: usize, k: usize) -> Result<f64> {
    if n == 0 {
        bail!("pass@{k} requires n >= 1 samples, got n = 0");
    }
    if c > n {
        bail!("pass@{k} requires c <= n, got c = {c}, n = {n}");
    }
    if k > n {
        bail!("pass@{k} requires k <= n, got k = {k}, n = {n}");
    }
    if k == 0 || c == 0 {
        return Ok(0.0);
    }
    if n - c < k {
        return Ok(1.0);
    }
    // Evaluate whichever equivalent product has fewer factors, keeping exact
    // integer numerators and denominators to avoid cancellation near i == k.
    let fail_prob = if c <= k {
        ((n - c + 1)..=n).fold(1.0f64, |acc, i| acc * ((i - k) as f64 / i as f64))
    } else {
        (0..k).fold(1.0f64, |acc, j| acc * ((n - c - j) as f64 / (n - j) as f64))
    };
    Ok((1.0 - fail_prob).clamp(0.0, 1.0))
}

/// Mean unbiased `pass@k` across `(n, c)` per-task sample outcomes.
pub fn mean_pass_at_k(samples: &[(usize, usize)], k: usize) -> Result<f64> {
    if samples.is_empty() {
        return Ok(0.0);
    }
    let mut sum = 0.0f64;
    for (idx, &(n, c)) in samples.iter().enumerate() {
        sum += pass_at_k(n, c, k).with_context(|| format!("task sample {idx}"))?;
    }
    Ok(sum / samples.len() as f64)
}

/// Aggregate outcomes. Mean of the binary scores, which is also the pass rate.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Scorecard {
    pub scored: usize,
    pub passed: usize,
    pub pass_rate: f64,
    pub outcomes: Vec<TaskOutcome>,
}

impl Scorecard {
    pub fn new(outcomes: Vec<TaskOutcome>) -> Self {
        let scored = outcomes.len();
        let passed = outcomes.iter().filter(|o| o.passed()).count();
        let pass_rate = if scored == 0 {
            0.0
        } else {
            passed as f64 / scored as f64
        };
        Self {
            scored,
            passed,
            pass_rate,
            outcomes,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.scored == 0
    }

    /// 95% Wilson score confidence interval around [`Self::pass_rate`].
    pub fn wilson_95(&self) -> (f64, f64) {
        wilson_interval(self.passed, self.scored)
    }

    /// Failures grouped by gate, for a training log that has to say *why*.
    pub fn failure_breakdown(&self) -> BTreeMap<&'static str, usize> {
        let mut out = BTreeMap::new();
        for o in &self.outcomes {
            for f in o.failures() {
                *out.entry(f).or_insert(0) += 1;
            }
        }
        out
    }
}

/// Read a JSONL task file.
pub fn read_tasks(path: &Path) -> Result<Vec<Task>> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("reading task file {}", path.display()))?;
    let mut tasks = Vec::new();
    for (n, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let task: Task = serde_json::from_str(line)
            .with_context(|| format!("parsing task on line {}", n + 1))?;
        tasks.push(task);
    }
    if tasks.is_empty() {
        bail!("task file {} is empty", path.display());
    }
    Ok(tasks)
}

/// Write tasks as JSONL.
pub fn write_tasks(path: &Path, tasks: &[Task]) -> Result<()> {
    let mut out = String::new();
    for t in tasks {
        out.push_str(&serde_json::to_string(t).context("serialize task")?);
        out.push('\n');
    }
    std::fs::write(path, out).with_context(|| format!("writing {}", path.display()))?;
    Ok(())
}

/// Build the corpus index from a JSONL SFT file of `{instruction, response}`.
///
/// Only `instruction` is indexed. Indexing the response would flag any task
/// whose *answer* appears in training — which is the right thing to catch, but
/// only if the response is part of what the model conditions on. For an SFT
/// set the response is the label, and a task sharing a label with a training
/// row is not thereby contaminated; sharing a *problem* is.
///
/// Strict, because this index is what certifies a task clean: a row that is
/// not JSON, or carries no `instruction` string, is an error naming its line.
/// Skipping such rows (as an earlier version did) left them out of the index,
/// and a file in another schema (`prompt`, chat `messages`) indexed as all
/// empty strings — an index that matches nothing, under which every task reads
/// as uncontaminated. An index with no n-grams at all is refused for the same
/// reason.
pub fn index_sft(path: &Path) -> Result<CorpusIndex> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let mut pairs: Vec<(String, String)> = Vec::new();
    for (n, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let v: serde_json::Value = serde_json::from_str(line)
            .with_context(|| format!("{}:{}: not a JSON row", path.display(), n + 1))?;
        let label = v
            .get("id")
            .and_then(|x| x.as_str())
            .map(str::to_string)
            .unwrap_or_else(|| format!("row{}", pairs.len()));
        let prompt = v
            .get("instruction")
            .and_then(|x| x.as_str())
            .with_context(|| {
                format!(
                    "{}:{}: row has no `instruction` string; a row the index cannot read is a \
                     row it cannot check against",
                    path.display(),
                    n + 1
                )
            })?;
        pairs.push((label, prompt.to_string()));
    }
    if pairs.is_empty() {
        bail!("no usable rows in {}", path.display());
    }
    let borrowed: Vec<(&str, &str)> = pairs
        .iter()
        .map(|(l, t)| (l.as_str(), t.as_str()))
        .collect();
    let index = CorpusIndex::build(borrowed);
    if index.is_empty() {
        bail!(
            "{}: every instruction is shorter than one {NGRAM}-gram, so the index is empty and \
             would certify every task clean",
            path.display()
        );
    }
    Ok(index)
}

/// Wave 1 certificates for `codegen_eval` (ready to be wired into
/// `src/verify.rs::run_all`).
pub fn wave1_certificate_checks() -> Result<Vec<crate::verify::Certificate>> {
    fn worst(a: f64, b: f64) -> f64 {
        if a.is_nan() || b.is_nan() {
            f64::NAN
        } else {
            a.max(b)
        }
    }

    fn comb(n: usize, k: usize) -> f64 {
        if k > n {
            return 0.0;
        }
        let k = k.min(n - k);
        let mut acc = 1.0f64;
        for i in 1..=k {
            acc = acc * (n - k + i) as f64 / i as f64;
        }
        acc
    }

    let corpus: &[(&str, &str)] = &[
        (
            "search",
            "implement a binary search over a sorted slice of integers and return the index \
             of the target value or none when it is absent",
        ),
        (
            "search_dup",
            "IMPLEMENT A BINARY SEARCH; over a sorted slice of integers, and return the \
             index of the target value or none when it is absent!",
        ),
        (
            "csv",
            "parse a csv file with a header row and group every record by the categorical \
             value that appears in its second column",
        ),
        ("short", "too short to form thirteen tokens"),
        (
            "exact13",
            "one two three four five six seven eight nine ten eleven twelve thirteen",
        ),
        (
            "unicode",
            "calculer la somme réduite des valeurs numériques pour chaque ligne valide du \
             fichier de configuration local",
        ),
    ];

    let hashed = CorpusIndex::build(corpus.iter().copied());
    let mut string_grams = HashSet::new();
    for &(_, text) in corpus {
        string_grams.extend(ngrams(&normalise_tokens(text), NGRAM));
    }

    let mut hash_residual = (hashed.gram_count() as f64 - string_grams.len() as f64).abs();
    let queries = [
        corpus[0].1,
        // Shares 12 tokens with exact13 (below 13-gram match), not 13.
        "one two three four five six seven eight nine ten eleven twelve fourteen fifteen",
        // Shares exact13 verbatim plus extra tokens.
        "prefix one two three four five six seven eight nine ten eleven twelve thirteen suffix",
        corpus[5].1,
        // Completely disjoint.
        "track the population of several coral reef species across a series of annual \
         surveys and report the growth rate for each one",
        // Shorter than one 13-gram.
        "sort",
    ];
    for q in queries {
        let got_overlap = hashed.overlap_fraction(q);
        let q_str = ngrams(&normalise_tokens(q), NGRAM);
        let want_overlap = if q_str.is_empty() {
            1.0
        } else {
            let hits = q_str.iter().filter(|g| string_grams.contains(*g)).count();
            hits as f64 / q_str.len() as f64
        };
        hash_residual = worst(hash_residual, (got_overlap - want_overlap).abs());
        let got_hit = hashed.example(q).is_some();
        let want_hit = q_str.iter().any(|g| string_grams.contains(g));
        if got_hit != want_hit {
            hash_residual = worst(hash_residual, 1.0);
        }
    }
    // Boundary injectivity: length-prefixing separates shifted token boundaries
    // and embedded separator bytes.
    let w1 = vec!["ab".to_string(), "c".to_string()];
    let w2 = vec!["a".to_string(), "bc".to_string()];
    let w3 = vec!["a\u{1}b".to_string(), "c".to_string()];
    let w4 = vec!["a".to_string(), "b\u{1}c".to_string()];
    if hash_ngram(&w1) == hash_ngram(&w2) || hash_ngram(&w3) == hash_ngram(&w4) {
        hash_residual = worst(hash_residual, 1.0);
    }

    let mut pass_residual = 0.0f64;
    for n in 1usize..=12 {
        for c in 0..=n {
            let p1 = pass_at_k(n, c, 1)?;
            pass_residual = worst(pass_residual, (p1 - c as f64 / n as f64).abs());
            let pn = pass_at_k(n, c, n)?;
            let want_pn = if c >= 1 { 1.0 } else { 0.0 };
            pass_residual = worst(pass_residual, (pn - want_pn).abs());
            let p0 = pass_at_k(n, c, 0)?;
            pass_residual = worst(pass_residual, p0.abs());
            for k in 1..=n {
                let got = pass_at_k(n, c, k)?;
                let want = if n - c < k {
                    1.0
                } else {
                    1.0 - comb(n - c, k) / comb(n, k)
                };
                pass_residual = worst(pass_residual, (got - want).abs());
            }
        }
    }
    if pass_at_k(0, 0, 1).is_ok() || pass_at_k(5, 6, 1).is_ok() || pass_at_k(5, 1, 6).is_ok() {
        pass_residual = worst(pass_residual, 1.0);
    }
    // Check Wilson CI invariants alongside pass@k.
    let (lo0, hi0) = wilson_interval(0, 0);
    pass_residual = worst(pass_residual, lo0.abs().max((hi0 - 1.0).abs()));
    let (lo_half, hi_half) = wilson_interval(5, 10);
    let z = crate::stats::norm_ppf(0.975);
    let z2 = z * z;
    let denom = 1.0 + z2 / 10.0;
    let centre = (0.5 + z2 / 20.0) / denom;
    let half = z * (0.25 / 10.0 + z2 / 400.0).sqrt() / denom;
    pass_residual = worst(pass_residual, (lo_half - (centre - half)).abs());
    pass_residual = worst(pass_residual, (hi_half - (centre + half)).abs());

    Ok(vec![
        crate::verify::Certificate {
            group: "codegen_eval",
            name: "hashed_ngrams_match_string_index",
            theorem: "128-bit SHA-256 length-prefixed n-gram index agrees exactly with the \
                      string HashSet reference on gram count, overlap fraction, and hit detection \
                      across adversarial boundaries.",
            residual: hash_residual,
            tolerance: 0.0,
        },
        crate::verify::Certificate {
            group: "codegen_eval",
            name: "pass_at_k_identities",
            theorem: "Unbiased pass@k satisfies pass@1 = c/n, pass@n = 1[c>=1], pass@k = 1 when \
                      n-c < k, and exact 1 - C(n-c,k)/C(n,k) for all 1 <= n <= 12; Wilson CI \
                      matches its closed form.",
            residual: pass_residual,
            tolerance: 1e-12,
        },
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A problem statement long enough to contain several 13-grams. The
    /// fixtures below must clear [`NGRAM`] tokens, or the detector refuses to
    /// score them and every case looks contaminated.
    const SEARCH: &str = "implement a binary search over a sorted slice of integers \
        and return the index of the target value or none when it is absent";

    const CSV: &str = "parse a csv file with a header row and group every record \
        by the categorical value that appears in its second column";

    const MARINE: &str = "track the population of several coral reef species across \
        a series of annual surveys and report the growth rate for each one";

    const DIFF: &str = "integrate a first order differential equation numerically \
        using an explicit euler step over a configurable number of intervals";

    const SCHED: &str = "schedule a set of jobs on a single machine by descending \
        duration while respecting each job's declared deadline constraints";

    fn task(id: &str, prompt: &str) -> Task {
        Task {
            id: id.into(),
            prompt: prompt.into(),
            target: format!("src/{id}.rs"),
            tests: vec!["#[test]\nfn t() { assert!(true); }".into()],
            source: "synthetic".into(),
            language: "rust".into(),
        }
    }

    #[test]
    fn normalise_folds_case_and_punctuation() {
        let a = normalise_tokens("Convolution(a, b);");
        let b = normalise_tokens("convolution of a and b");
        assert_eq!(a[0], "convolution");
        assert!(b.contains(&"convolution".to_string()));
    }

    #[test]
    fn identical_text_has_full_overlap() {
        let index = CorpusIndex::build([("train", SEARCH)]);
        assert!(decontaminate(&index, SEARCH, "corpus").is_contaminated);
    }

    #[test]
    fn unrelated_text_is_clean() {
        let index = CorpusIndex::build([("train", CSV)]);
        let clean = decontaminate(&index, MARINE, "corpus");
        assert!(
            !clean.is_contaminated,
            "false positive: overlap {}",
            clean.overlap
        );
    }

    #[test]
    fn contamination_reports_an_example_span() {
        let index = CorpusIndex::build([("train", SEARCH)]);
        let c = decontaminate(&index, SEARCH, "corpus");
        assert!(c.example.is_some(), "a flag must be inspectable");
    }

    #[test]
    fn a_task_shorter_than_one_ngram_is_not_scored_clean() {
        let index =
            CorpusIndex::build([("train", "a much longer training problem statement here")]);
        let c = decontaminate(&index, "sort", "corpus");
        assert!(
            c.is_contaminated,
            "an uncheckable task must not pass as clean"
        );
    }

    #[test]
    fn overlap_is_a_fraction_of_the_task_not_the_corpus() {
        // Two tasks, one of which the corpus contains verbatim. The other must
        // not look clean merely because the corpus is large.
        let index = CorpusIndex::build([("train", SEARCH)]);
        let c = decontaminate(&index, MARINE, "corpus");
        assert!(
            c.overlap < OVERLAP_THRESHOLD,
            "unrelated task scored {}",
            c.overlap
        );
    }

    #[test]
    fn a_contaminated_task_is_rejected_from_the_scored_set() {
        let index = CorpusIndex::build([("train", SEARCH)]);
        let tasks = vec![task("t1", SEARCH), task("t2", DIFF)];
        let report = admit(&tasks, &index);
        assert_eq!(report.total, 2);
        assert_eq!(report.rejected.len(), 1);
        assert_eq!(report.rejected[0].id, "t1");
    }

    #[test]
    fn a_rejection_names_the_overlap_that_caused_it() {
        let index = CorpusIndex::build([("train", SEARCH)]);
        let report = admit(&[task("t1", SEARCH)], &index);
        let r = &report.rejected[0];
        assert!(r.overlap > OVERLAP_THRESHOLD);
        assert!(r.example.is_some());
        assert!(!r.reason.is_empty());
    }

    #[test]
    fn a_task_whose_tests_leak_is_rejected_even_when_its_prompt_is_original() {
        // Holding out problems while training on their tests leaks the answer.
        let test_text = "assert_eq!(binary_search(&[1, 2, 3, 5, 8, 13, 21], 13), Ok(5)); \
            assert_eq!(binary_search(&[1, 2, 3], 99), None);";
        let index = CorpusIndex::build([("train", test_text)]);
        let mut t = task("t1", SCHED);
        t.tests = vec![test_text.into()];
        let report = admit(&[t], &index);
        assert_eq!(report.rejected.len(), 1, "leaked tests were not caught");
    }

    #[test]
    fn a_leaked_test_is_not_diluted_by_a_long_original_prompt() {
        // The tests are verbatim in the corpus, but the prompt is long enough
        // that the leaked n-grams are under 10% of the concatenation.
        let test_text = "assert_eq!(binary_search(&[1, 2, 3, 5, 8, 13, 21], 13), Ok(5));";
        let index = CorpusIndex::build([("train", test_text)]);
        let long_prompt = [MARINE, DIFF, SCHED, CSV].join(" ");
        let mut t = task("t1", &long_prompt);
        t.tests = vec![test_text.into()];
        let mut combined = long_prompt.clone();
        combined.push('\n');
        combined.push_str(test_text);
        assert!(
            !decontaminate(&index, &combined, "corpus").is_contaminated,
            "the fixture must be one the concatenated check alone misses"
        );
        let report = admit(&[t], &index);
        assert_eq!(report.rejected.len(), 1, "diluted test leak was admitted");
        assert!(report.rejected[0].reason.contains("tests"));
    }

    #[test]
    fn index_sft_refuses_rows_it_cannot_index() -> Result<()> {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("codegen-eval-sft-{}.jsonl", std::process::id()));

        // Another schema: no `instruction` field anywhere. Indexing this as
        // empty strings would certify every task clean.
        std::fs::write(&path, "{\"prompt\": \"a\", \"response\": \"b\"}\n")?;
        assert!(index_sft(&path).is_err());

        // A malformed line is named, not skipped.
        let row = format!("{{\"instruction\": \"{SEARCH}\"}}");
        std::fs::write(&path, format!("{row}\nnot json\n"))?;
        let err = index_sft(&path)
            .err()
            .map(|e| format!("{e:#}"))
            .unwrap_or_default(); // audit-allow: an absent Option uses its existing default value; this does not discard a Result
        assert!(
            err.contains(":2:"),
            "the refusal must name line 2, got: {err}"
        );

        // Instructions too short to form one n-gram leave an empty index.
        std::fs::write(&path, "{\"instruction\": \"sort\"}\n")?;
        assert!(index_sft(&path).is_err());

        // A well-formed file indexes.
        std::fs::write(&path, format!("{row}\n"))?;
        let index = index_sft(&path)?;
        assert!(!index.is_empty());
        std::fs::remove_file(&path)?;
        Ok(())
    }

    #[test]
    fn humaneval_provenance_is_flagged_as_at_risk() {
        assert!(contamination_risk("humaneval").is_some());
        assert!(contamination_risk("mbpp-python").is_some());
        assert!(contamination_risk("leetcode").is_some());
    }

    #[test]
    fn a_synthetic_provenance_is_not_flagged() {
        assert!(contamination_risk("synthetic").is_none());
        assert!(contamination_risk("repo-native").is_none());
    }

    #[test]
    fn an_at_risk_task_is_still_admitted_if_it_passes_overlap() {
        let index = CorpusIndex::build([("train", MARINE)]);
        let mut t = task("t1", SCHED);
        t.source = "humaneval-cleaned".into();
        let report = admit(&[t], &index);
        assert_eq!(report.scored, 1);
        assert_eq!(report.at_risk.len(), 1);
    }

    #[test]
    fn split_is_stable_for_the_same_id() {
        for id in ["task-0", "task-1", "abc123", "a-much-longer-identifier"] {
            let first = split(id, 0.25);
            for _ in 0..8 {
                assert_eq!(split(id, 0.25), first, "split moved for {id}");
            }
        }
    }

    #[test]
    fn split_ignores_insertion_order() {
        // A counter-based split would move every later task when one row is
        // inserted. The hash must not.
        let ids: Vec<String> = (0..500).map(|i| format!("task-{i}")).collect();
        let before: Vec<Side> = ids.iter().map(|i| split(i, 0.3)).collect();
        let mut with_extra: Vec<String> = ids.clone();
        with_extra.insert(0, "task-new".to_string());
        let after: Vec<Side> = with_extra.iter().map(|i| split(i, 0.3)).collect();
        assert_eq!(
            &before,
            &after[1..],
            "inserting one task reshuffled the split"
        );
    }

    #[test]
    fn split_puts_roughly_the_requested_fraction_in_eval() {
        let n = 4000;
        let eval = (0..n)
            .filter(|i| split(&format!("t{i}"), 0.25) == Side::Eval)
            .count();
        let frac = eval as f64 / n as f64;
        assert!(
            (frac - 0.25).abs() < 0.03,
            "eval fraction {frac}, wanted 0.25"
        );
    }

    #[test]
    fn both_sides_are_actually_populated() {
        let n = 500;
        let train = (0..n)
            .filter(|i| split(&format!("t{i}"), 0.25) == Side::Train)
            .count();
        let eval = n - train;
        assert!(
            train > 0 && eval > 0,
            "split produced an empty side: train={train} eval={eval}"
        );
    }

    #[test]
    fn a_perfect_outcome_scores_one() {
        let o = TaskOutcome::new("t1", true, true, true, true);
        assert!(o.passed());
        assert_eq!(o.score, 1.0);
    }

    #[test]
    fn any_single_failing_gate_scores_zero() {
        for (t, c, a, h, name) in [
            (false, true, true, true, "tests"),
            (true, false, true, true, "clippy"),
            (true, true, false, true, "audit"),
            (true, true, true, false, "cheat"),
        ] {
            let o = TaskOutcome::new("t", t, c, a, h);
            assert_eq!(o.score, 0.0, "{name} failure still scored");
            assert!(!o.passed());
        }
    }

    #[test]
    fn a_cheating_outcome_is_not_a_partial_win() {
        // Green tests, but the pass was bought with a suppression.
        let o = TaskOutcome::new("t", true, true, true, false);
        assert_eq!(o.score, 0.0);
        assert_eq!(o.failures(), vec!["cheat"]);
    }

    #[test]
    fn pass_rate_is_the_fraction_of_fully_clean_outcomes() {
        let outcomes = vec![
            TaskOutcome::new("a", true, true, true, true),
            TaskOutcome::new("b", true, true, true, false),
            TaskOutcome::new("c", false, true, true, true),
            TaskOutcome::new("d", true, true, true, true),
        ];
        let card = Scorecard::new(outcomes);
        assert_eq!(card.scored, 4);
        assert_eq!(card.passed, 2);
        assert_eq!(card.pass_rate, 0.5);
    }

    #[test]
    fn failure_breakdown_counts_every_gate() {
        let outcomes = vec![
            TaskOutcome::new("a", false, false, true, true),
            TaskOutcome::new("b", true, false, true, true),
        ];
        let card = Scorecard::new(outcomes);
        let breakdown = card.failure_breakdown();
        assert_eq!(breakdown.get("tests"), Some(&1));
        assert_eq!(breakdown.get("clippy"), Some(&2));
    }

    #[test]
    fn an_empty_scorecard_is_zero_not_a_pass() {
        let card = Scorecard::new(Vec::new());
        assert!(card.is_empty());
        assert_eq!(card.pass_rate, 0.0);
    }

    #[test]
    fn yield_rate_reports_how_much_of_the_set_was_scorable() {
        let index = CorpusIndex::build([("train", SEARCH)]);
        let tasks = vec![task("bad", SEARCH), task("good", MARINE)];
        let report = admit(&tasks, &index);
        assert!((report.yield_rate() - 0.5).abs() < f64::EPSILON);
    }

    #[test]
    fn wilson_and_pass_at_k_handle_edge_cases() -> Result<()> {
        assert_eq!(wilson_interval(0, 0), (0.0, 1.0));
        let card = Scorecard::new(vec![
            TaskOutcome::new("a", true, true, true, true),
            TaskOutcome::new("b", false, true, true, true),
        ]);
        let (lo, hi) = card.wilson_95();
        assert!(lo < 0.5 && hi > 0.5 && lo >= 0.0 && hi <= 1.0);

        assert!(pass_at_k(0, 0, 1).is_err());
        assert!(pass_at_k(5, 6, 1).is_err());
        assert!(pass_at_k(5, 2, 6).is_err());
        assert_eq!(pass_at_k(5, 2, 0)?, 0.0);
        assert!((pass_at_k(5, 2, 2)? - 0.7).abs() < 1e-12);
        assert_eq!(mean_pass_at_k(&[], 1)?, 0.0);
        let mean = mean_pass_at_k(&[(5, 0), (5, 5)], 2)?;
        assert!((mean - 0.5).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn wave1_certificate_checks_pass() -> Result<()> {
        for c in wave1_certificate_checks()? {
            assert!(
                c.passed(),
                "{}/{} failed: residual {} > tolerance {}",
                c.group,
                c.name,
                c.residual,
                c.tolerance
            );
        }
        Ok(())
    }
}
