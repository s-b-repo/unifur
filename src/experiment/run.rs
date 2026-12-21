//! Run management for long, expensive training windows.
//!
//! The low-memory distillation trainer (`examples/nim_distill_low_memory.rs`)
//! spends minutes per update and gigabytes per checkpoint, so what a run
//! *exposed*, *cost* and *became* has to be recorded rather than inferred
//! from a log afterwards. This module holds the pieces, each opt-in at the
//! call site and each testable without a model:
//!
//! - [`GroupSchedule`]: which trainable group an update touches, with an
//!   explicit cursor so a short warm-start window can continue a rotation
//!   instead of restarting it, and a full-cycle check.
//! - [`TraceRow`], [`target_letter`], [`family_stem`] and
//!   [`letter_preflight`]: what a lesson row is, which answer letter it
//!   teaches, which question family it belongs to, and whether one letter
//!   dominates a source.
//! - [`Exposure`] and [`ExposureTally`]: the per-update ledger and its
//!   summary (unique rows and families, per-group updates, target letters,
//!   supervised bytes).
//! - [`Heartbeat`] and [`classify`]: a lifecycle file a dead process cannot
//!   leave looking current.
//! - [`process_memory`], [`mem_available_kib`] and [`check_memory_budget`]:
//!   the resource envelope.
//! - [`RunRecord`], [`run_id`] and [`release_id`]: one JSON record per run
//!   that joins parent, data, intervention, exposure, cost and stop reason.
//! - [`EarlyStop`] and [`metric_at_step`]: stop after a fixed number of
//!   windows that fail to beat the best (or the incumbent) metric.
//! - [`SimdAlignedAllocator`] and [`parameter_digest`]: bit-identical
//!   repeated runs on the CPU backend, and a weight identity two such runs
//!   share (a weight file's bytes are not one).

use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::str::FromStr;

use anyhow::{bail, ensure, Context, Result};
use burn::module::{Module, ModuleVisitor, Param};
use burn::tensor::{backend::Backend, Bool, Int, Tensor, TensorData};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::checkpoint::{BuildProvenance, DatasetIdentity};
use crate::experiment::timing::StepTimeSummary;

/// Disambiguates temporary files written by one process.
static TMP_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// sha256 over length-prefixed parts, hex-encoded. The prefixes keep
/// `("ab", "c")` and `("a", "bc")` apart.
fn sha256_parts(parts: &[&[u8]]) -> String {
    let mut sha = Sha256::new();
    for part in parts {
        sha.update(u64::try_from(part.len()).unwrap_or(u64::MAX).to_le_bytes());
        sha.update(part);
    }
    sha.finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// The first 16 hex characters of [`sha256_parts`]: 64 bits, enough to name
/// rows, families and runs without colliding in practice.
fn short_digest(parts: &[&[u8]]) -> String {
    sha256_parts(parts).chars().take(16).collect()
}

/// Write `value` as pretty JSON to a unique temporary file, flush it, and
/// rename it over `path`, so a reader never sees half a record.
pub fn write_json_atomic<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    let dir = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.to_path_buf(),
        _ => PathBuf::from("."),
    };
    fs::create_dir_all(&dir).with_context(|| format!("create {}", dir.display()))?;
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .with_context(|| format!("{} has no UTF-8 file name", path.display()))?;
    let unique = TMP_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp = dir.join(format!(".{name}.{}.{unique}.tmp", std::process::id()));
    let text = serde_json::to_string_pretty(value).context("serialize record")?;
    let mut file = fs::File::create(&tmp).with_context(|| format!("create {}", tmp.display()))?;
    file.write_all(text.as_bytes())
        .and_then(|()| file.write_all(b"\n"))
        .and_then(|()| file.sync_all())
        .with_context(|| format!("write {}", tmp.display()))?;
    fs::rename(&tmp, path).with_context(|| format!("move {} to {}", tmp.display(), path.display()))
}

/// `value` with every object's keys in sorted order, so its serialization is
/// the same whatever order the keys were inserted in.
pub fn canonical_json(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let sorted: BTreeMap<&String, Value> = map
                .iter()
                .map(|(key, v)| (key, canonical_json(v)))
                .collect();
            Value::Object(
                sorted
                    .into_iter()
                    .map(|(key, v)| (key.clone(), v))
                    .collect(),
            )
        }
        Value::Array(items) => Value::Array(items.iter().map(canonical_json).collect()),
        other => other.clone(),
    }
}

// --------------------------------------------------------- group schedule --

/// The rotation the low-memory trainer applies: trunk layers from the last
/// to the first, then one group holding every shared parameter.
pub const GROUP_SCHEDULE: &str = "reverse-layers-then-shared-v1";

/// Which trainable group update `step` (0-based) touches.
///
/// `group_at(step) = (step / steps_per_group + offset) % groups`. With
/// `offset = 0` this is the historical schedule exactly, so a run that does
/// not ask for an offset trains the same groups in the same order as before.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GroupSchedule {
    pub groups: usize,
    pub steps_per_group: usize,
    /// The group the window's first group slot trains.
    pub offset: usize,
}

/// Where a rotation stands after some number of completed updates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct GroupCursor {
    /// The group the next update trains.
    pub next_group: usize,
    /// Updates the next group has already received in its current slot; a
    /// warm start continuing the cursor gives that group a fresh slot.
    pub updates_into_group: usize,
}

impl GroupSchedule {
    pub fn new(groups: usize, steps_per_group: usize, offset: usize) -> Result<Self> {
        ensure!(groups > 0, "a group schedule needs at least one group");
        ensure!(
            steps_per_group > 0,
            "steps_per_group must be positive, got 0"
        );
        ensure!(
            offset < groups,
            "group offset {offset} is outside the {groups} groups (valid: 0..={})",
            groups - 1
        );
        Ok(Self {
            groups,
            steps_per_group,
            offset,
        })
    }

    pub fn group_at(&self, step: usize) -> usize {
        (step / self.steps_per_group + self.offset) % self.groups
    }

    /// The cursor after `completed` updates.
    pub fn cursor_after(&self, completed: usize) -> GroupCursor {
        GroupCursor {
            next_group: self.group_at(completed),
            updates_into_group: completed % self.steps_per_group,
        }
    }

    /// Updates each group receives over steps `start..end`, indexed by group.
    pub fn updates_per_group(&self, start: usize, end: usize) -> Vec<usize> {
        let mut counts = vec![0; self.groups];
        for step in start..end {
            if let Some(count) = counts.get_mut(self.group_at(step)) {
                *count += 1;
            }
        }
        counts
    }

    /// Refuse a window in which the groups do not all receive the same,
    /// positive number of updates; return that number otherwise.
    pub fn require_full_cycles(&self, start: usize, end: usize) -> Result<usize> {
        let counts = self.updates_per_group(start, end);
        let min = counts.iter().copied().min().unwrap_or(0);
        let max = counts.iter().copied().max().unwrap_or(0);
        if min > 0 && min == max {
            return Ok(min);
        }
        let cycle = self.groups * self.steps_per_group;
        let untouched = counts.iter().filter(|count| **count == 0).count();
        bail!(
            "steps {start}..{end} give the {} groups between {min} and {max} updates each \
             ({untouched} untouched); a full cycle is {cycle} updates, so end at step {} (or \
             {start} + any multiple of {cycle}) to train every group equally",
            self.groups,
            start + cycle * ((end.saturating_sub(start)).div_ceil(cycle)).max(1)
        )
    }
}

/// The group a warm start should train first to continue its parent's
/// rotation.
///
/// Reads the cursor a newer trainer recorded in the parent's state extras
/// (`group_cursor.next_group`); for a parent written before cursors were
/// recorded, derives it from the parent recipe's `steps_per_group` and
/// `group_offset` (absent means 0) and the parent's completed step.
pub fn parent_next_group(
    config: &Value,
    extras: &Value,
    step: usize,
    groups: usize,
) -> Result<usize> {
    let cursor = &extras["group_cursor"];
    if let Some(next) = cursor["next_group"].as_u64() {
        let recorded_groups = cursor["groups"].as_u64();
        ensure!(
            recorded_groups.is_none_or(|count| usize::try_from(count).ok() == Some(groups)),
            "the parent's group cursor counts {recorded_groups:?} groups, this model has {groups}"
        );
        let next = usize::try_from(next).context("parent group cursor does not fit usize")?;
        ensure!(
            next < groups,
            "the parent's next group {next} is outside the {groups} groups"
        );
        return Ok(next);
    }
    let steps_per_group = config["steps_per_group"]
        .as_u64()
        .context("the parent recipe records no steps_per_group, so its group cursor is unknown")?;
    let offset = config["group_offset"].as_u64().unwrap_or(0);
    let schedule = GroupSchedule::new(
        groups,
        usize::try_from(steps_per_group).context("steps_per_group does not fit usize")?,
        usize::try_from(offset).context("group_offset does not fit usize")?,
    )?;
    Ok(schedule.group_at(step))
}

// ------------------------------------------------------------ trace rows --

/// One JSONL lesson row as the trainer's loader reads it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TraceRow {
    /// 1-based line number, blank lines counted (as `LanguageBatch::line_of`).
    pub line: usize,
    pub id: Option<String>,
    pub source: Option<String>,
    pub prompt: String,
    pub completion: String,
}

impl TraceRow {
    /// Content digest of the row: prompt and completion bytes.
    pub fn row_hash(&self) -> String {
        short_digest(&[self.prompt.as_bytes(), self.completion.as_bytes()])
    }

    /// Digest of the normalized prompt stem; rotations and re-letterings of
    /// one question share it.
    pub fn family_hash(&self) -> String {
        short_digest(&[family_stem(&self.prompt).as_bytes()])
    }

    pub fn target_letter(&self) -> Option<char> {
        target_letter(&self.prompt, &self.completion)
    }

    /// The `source` key, or `(none)`.
    pub fn source_name(&self) -> String {
        self.source.clone().unwrap_or_else(|| "(none)".into())
    }
}

/// Every row of a traces file keyed by line, parsed with the loader's rules
/// (`prompt`/`completion`, or `instruction`/`response`; blank lines skipped
/// but counted). A row the loader would refuse is an error here too.
pub fn read_trace_rows(path: &Path) -> Result<BTreeMap<usize, TraceRow>> {
    let text =
        fs::read_to_string(path).with_context(|| format!("read traces {}", path.display()))?;
    let mut rows = BTreeMap::new();
    for (idx, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        let line_no = idx + 1;
        let value: Value = serde_json::from_str(line)
            .with_context(|| format!("{} line {line_no} is not valid JSON", path.display()))?;
        let get = |key: &str| value.get(key).and_then(Value::as_str).map(str::to_string);
        let (Some(prompt), Some(completion)) = (
            get("prompt").or_else(|| get("instruction")),
            get("completion").or_else(|| get("response")),
        ) else {
            bail!(
                "{} line {line_no} has no prompt/completion (or instruction/response) pair",
                path.display()
            );
        };
        rows.insert(
            line_no,
            TraceRow {
                line: line_no,
                id: get("id"),
                source: get("source").filter(|source| !source.trim().is_empty()),
                prompt,
                completion,
            },
        );
    }
    Ok(rows)
}

/// The label of an option line (`A. text`, `B) text`), if it is one.
fn option_label(line: &str) -> Option<char> {
    let mut chars = line.trim_start().chars();
    let label = chars.next().filter(char::is_ascii_uppercase)?;
    let mark = chars.next()?;
    if mark != '.' && mark != ')' {
        return None;
    }
    match chars.next() {
        None => Some(label),
        Some(next) if next.is_whitespace() => Some(label),
        Some(_) => None,
    }
}

/// The option labels a multiple-choice prompt lists, in order.
pub fn option_labels(prompt: &str) -> Vec<char> {
    prompt.lines().filter_map(option_label).collect()
}

/// The answer letter a completion teaches: the first letter of the
/// completion (after an optional `Answer:` and `(`), when the prompt lists it
/// as an option and the letter stands alone (`B`, `B.`, `B) dry palms`).
/// `None` for a prompt with no options or a completion that is prose.
pub fn target_letter(prompt: &str, completion: &str) -> Option<char> {
    let labels = option_labels(prompt);
    if labels.is_empty() {
        return None;
    }
    const PREFIX: &str = "answer:";
    let text = completion.trim_start();
    let text = match text.get(..PREFIX.len()) {
        Some(head) if head.eq_ignore_ascii_case(PREFIX) => {
            text.get(PREFIX.len()..).unwrap_or("").trim_start()
        }
        _ => text,
    };
    let text = text.strip_prefix('(').unwrap_or(text);
    let mut chars = text.chars();
    let first = chars.next().filter(|letter| labels.contains(letter))?;
    match chars.next() {
        None => Some(first),
        Some(next) if !next.is_ascii_alphanumeric() => Some(first),
        Some(_) => None,
    }
}

/// The question a prompt asks, without its options: the lines before the
/// first option line, lower-cased with whitespace collapsed. Prompts without
/// options normalize whole.
pub fn family_stem(prompt: &str) -> String {
    prompt
        .lines()
        .take_while(|line| option_label(line).is_none())
        .flat_map(str::split_whitespace)
        .map(str::to_lowercase)
        .collect::<Vec<_>>()
        .join(" ")
}

// ------------------------------------------------------ letter preflight --

/// Sources with fewer lettered rows than this are reported, not judged:
/// a handful of rows is skewed by chance.
pub const PREFLIGHT_MIN_SOURCE_ROWS: usize = 20;

/// Answer-letter counts over a set of rows.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LetterCounts {
    pub rows: usize,
    /// Rows whose completion is an option letter.
    pub lettered: usize,
    pub letters: BTreeMap<String, usize>,
    pub majority_letter: Option<String>,
    /// The majority letter's share of the lettered rows: the accuracy of
    /// always answering it, i.e. the label-prior baseline.
    pub majority_share: f64,
    /// The most options any row offered.
    pub max_options: usize,
}

impl LetterCounts {
    fn add(&mut self, row: &TraceRow) {
        self.rows += 1;
        self.max_options = self.max_options.max(option_labels(&row.prompt).len());
        if let Some(letter) = row.target_letter() {
            self.lettered += 1;
            *self.letters.entry(letter.to_string()).or_default() += 1;
        }
    }

    fn finish(&mut self) {
        let majority = self
            .letters
            .iter()
            .max_by(|a, b| a.1.cmp(b.1).then_with(|| b.0.cmp(a.0)));
        if let Some((letter, count)) = majority {
            self.majority_letter = Some(letter.clone());
            self.majority_share = ratio(*count, self.lettered);
        }
    }
}

fn ratio(part: usize, whole: usize) -> f64 {
    if whole == 0 {
        return 0.0;
    }
    // Row counts are far below 2^53, where f64 holds every integer exactly.
    part as f64 / whole as f64 // audit-allow: counts below 2^53 convert exactly
}

/// What [`letter_preflight`] found.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LetterPreflight {
    pub max_share: f64,
    pub min_source_rows: usize,
    pub overall: LetterCounts,
    pub sources: BTreeMap<String, LetterCounts>,
    /// One line per source (or `overall`) whose majority letter exceeds
    /// `max_share` with at least `min_source_rows` lettered rows.
    pub violations: Vec<String>,
}

/// Count answer letters overall and per `source`, and name every group
/// with enough lettered rows whose majority letter exceeds `max_share`.
pub fn letter_preflight<'a>(
    rows: impl IntoIterator<Item = &'a TraceRow>,
    max_share: f64,
    min_source_rows: usize,
) -> Result<LetterPreflight> {
    ensure!(
        max_share.is_finite() && max_share > 0.0 && max_share <= 1.0,
        "the maximum letter share must be in (0, 1], got {max_share}"
    );
    let mut overall = LetterCounts::default();
    let mut sources: BTreeMap<String, LetterCounts> = BTreeMap::new();
    for row in rows {
        overall.add(row);
        sources.entry(row.source_name()).or_default().add(row);
    }
    overall.finish();
    sources.values_mut().for_each(LetterCounts::finish);
    let mut violations = Vec::new();
    let mut judge = |name: &str, counts: &LetterCounts| {
        if counts.lettered >= min_source_rows && counts.majority_share > max_share {
            violations.push(format!(
                "{name}: '{}' is the target of {:.1}% of {} lettered rows (limit {:.1}%)",
                counts.majority_letter.as_deref().unwrap_or("?"),
                100.0 * counts.majority_share,
                counts.lettered,
                100.0 * max_share
            ));
        }
    };
    judge("overall", &overall);
    for (name, counts) in &sources {
        judge(&format!("source {name}"), counts);
    }
    Ok(LetterPreflight {
        max_share,
        min_source_rows,
        overall,
        sources,
        violations,
    })
}

// ------------------------------------------------------- exposure ledger --

/// The sampler contract the low-memory trainer follows: the rows are shuffled
/// once with ChaCha12 seeded by the run seed, and update `step` reads row
/// `splitmix64(seed, step) % rows`, with replacement. Appending rows changes
/// both the shuffle and the modulus, which is why extensions are recorded.
pub const SAMPLER_VERSION: &str = "chacha12-shuffle(seed)+splitmix64(seed,step)%rows-v1";

/// One update's exposure: which row, which family, which target, which
/// group. Written one JSON object per line.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Exposure {
    /// The completed step (1-based, as in the trainer's log).
    pub step: usize,
    /// Index into the shuffled table.
    pub row: usize,
    /// Line of the traces file.
    pub line: usize,
    pub row_hash: String,
    pub family_hash: String,
    pub id: Option<String>,
    pub source: Option<String>,
    /// The completion text of the row.
    pub target: String,
    pub target_letter: Option<String>,
    /// Supervised positions: completion bytes that fit the context plus EOS.
    pub target_bytes: usize,
    pub group: usize,
    pub sampler_version: String,
    /// Update telemetry, when the trainer measured it.
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub telemetry: Value,
}

impl Exposure {
    pub fn new(
        step: usize,
        row: usize,
        trace: &TraceRow,
        target_bytes: usize,
        group: usize,
    ) -> Self {
        Self {
            step,
            row,
            line: trace.line,
            row_hash: trace.row_hash(),
            family_hash: trace.family_hash(),
            id: trace.id.clone(),
            source: trace.source.clone(),
            target: trace.completion.clone(),
            target_letter: trace.target_letter().map(String::from),
            target_bytes,
            group,
            sampler_version: SAMPLER_VERSION.into(),
            telemetry: Value::Null,
        }
    }
}

/// The exposure of a window of updates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExposureSummary {
    pub sampler_version: String,
    /// Rows in the table the sampler drew from.
    pub table_rows: usize,
    pub first_step: Option<usize>,
    pub last_step: Option<usize>,
    pub updates: usize,
    pub unique_rows: usize,
    /// Draws of a row this window had already drawn.
    pub repeated_draws: usize,
    pub unique_families: usize,
    /// Updates per group, every group listed (zero when untouched).
    pub group_updates: BTreeMap<usize, usize>,
    pub untouched_groups: usize,
    /// Updates per target letter; `(none)` for rows without one.
    pub target_letters: BTreeMap<String, usize>,
    pub sources: BTreeMap<String, usize>,
    /// Supervised (non-padding) target positions over the window.
    pub nonpad_target_bytes: u64,
}

/// Accumulates [`Exposure`]s into an [`ExposureSummary`].
#[derive(Debug, Clone)]
pub struct ExposureTally {
    groups: usize,
    table_rows: usize,
    updates: usize,
    rows: BTreeSet<usize>,
    families: BTreeSet<String>,
    group_updates: BTreeMap<usize, usize>,
    letters: BTreeMap<String, usize>,
    sources: BTreeMap<String, usize>,
    target_bytes: u64,
    first_step: Option<usize>,
    last_step: Option<usize>,
}

impl ExposureTally {
    pub fn new(groups: usize, table_rows: usize) -> Self {
        Self {
            groups,
            table_rows,
            updates: 0,
            rows: BTreeSet::new(),
            families: BTreeSet::new(),
            group_updates: (0..groups).map(|group| (group, 0)).collect(),
            letters: BTreeMap::new(),
            sources: BTreeMap::new(),
            target_bytes: 0,
            first_step: None,
            last_step: None,
        }
    }

    pub fn record(&mut self, exposure: &Exposure) {
        self.updates += 1;
        self.rows.insert(exposure.row);
        self.families.insert(exposure.family_hash.clone());
        *self.group_updates.entry(exposure.group).or_default() += 1;
        let letter = exposure
            .target_letter
            .clone()
            .unwrap_or_else(|| "(none)".into());
        *self.letters.entry(letter).or_default() += 1;
        let source = exposure.source.clone().unwrap_or_else(|| "(none)".into());
        *self.sources.entry(source).or_default() += 1;
        self.target_bytes += u64::try_from(exposure.target_bytes).unwrap_or(u64::MAX);
        self.first_step = Some(
            self.first_step
                .map_or(exposure.step, |s| s.min(exposure.step)),
        );
        self.last_step = Some(
            self.last_step
                .map_or(exposure.step, |s| s.max(exposure.step)),
        );
    }

    pub fn summary(&self) -> ExposureSummary {
        ExposureSummary {
            sampler_version: SAMPLER_VERSION.into(),
            table_rows: self.table_rows,
            first_step: self.first_step,
            last_step: self.last_step,
            updates: self.updates,
            unique_rows: self.rows.len(),
            repeated_draws: self.updates - self.rows.len(),
            unique_families: self.families.len(),
            group_updates: self.group_updates.clone(),
            untouched_groups: self
                .group_updates
                .range(..self.groups)
                .filter(|(_, count)| **count == 0)
                .count(),
            target_letters: self.letters.clone(),
            sources: self.sources.clone(),
            nonpad_target_bytes: self.target_bytes,
        }
    }
}

// ------------------------------------------------------------- lifecycle --

/// A run's lifecycle state. `Stale` is never written by a trainer: it is
/// what [`classify`] calls a `running` heartbeat nobody has refreshed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RunState {
    Running,
    Complete,
    Failed,
    Interrupted,
    Stale,
}

impl RunState {
    pub fn name(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Complete => "complete",
            Self::Failed => "failed",
            Self::Interrupted => "interrupted",
            Self::Stale => "stale",
        }
    }
}

pub const HEARTBEAT_FORMAT_VERSION: u32 = 1;

/// The lifecycle file a trainer rewrites after every update and checkpoint.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Heartbeat {
    pub format_version: u32,
    pub run_id: String,
    pub pid: u32,
    /// `/proc/<pid>/stat` start time, so a reused pid is not mistaken for
    /// the run.
    #[serde(default)]
    pub pid_start_ticks: Option<u64>,
    pub host: String,
    pub state: RunState,
    pub started_unix_secs: u64,
    pub updated_unix_secs: u64,
    pub start_step: usize,
    pub target_step: usize,
    pub last_completed_step: usize,
    /// The last step whose checkpoint directory was published.
    pub last_durable_step: Option<usize>,
    pub last_checkpoint: Option<String>,
    #[serde(default)]
    pub message: Option<String>,
}

impl Heartbeat {
    pub fn path(run_dir: &Path) -> PathBuf {
        run_dir.join("heartbeat.json")
    }

    /// A `running` heartbeat for this process.
    pub fn start(run_id: &str, start_step: usize, target_step: usize) -> Self {
        let now = crate::checkpoint::unix_now();
        Self {
            format_version: HEARTBEAT_FORMAT_VERSION,
            run_id: run_id.into(),
            pid: std::process::id(),
            pid_start_ticks: process_start_ticks("self"),
            host: hostname(),
            state: RunState::Running,
            started_unix_secs: now,
            updated_unix_secs: now,
            start_step,
            target_step,
            last_completed_step: start_step,
            last_durable_step: None,
            last_checkpoint: None,
            message: None,
        }
    }

    pub fn write(&mut self, path: &Path) -> Result<()> {
        self.updated_unix_secs = crate::checkpoint::unix_now();
        write_json_atomic(path, self)
    }

    pub fn read(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
        serde_json::from_str(&text).with_context(|| format!("parse heartbeat {}", path.display()))
    }
}

/// Whether a recorded process still exists.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProcessProbe {
    Alive {
        start_ticks: Option<u64>,
    },
    Gone,
    /// No `/proc` to ask.
    Unknown,
}

/// Field 22 (`starttime`) of a `/proc/<pid>/stat` line. The command name
/// can hold spaces and parentheses, so fields are counted after the last `)`.
fn start_ticks_from_stat(stat: &str) -> Option<u64> {
    let (_, rest) = stat.rsplit_once(')')?;
    rest.split_whitespace().nth(19)?.parse().ok()
}

fn process_start_ticks(pid: &str) -> Option<u64> {
    let stat = fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    start_ticks_from_stat(&stat)
}

/// Ask `/proc` whether `pid` is running on this host.
pub fn probe_process(pid: u32) -> ProcessProbe {
    if !Path::new("/proc/self/stat").exists() {
        return ProcessProbe::Unknown;
    }
    if Path::new(&format!("/proc/{pid}")).exists() {
        ProcessProbe::Alive {
            start_ticks: process_start_ticks(&pid.to_string()),
        }
    } else {
        ProcessProbe::Gone
    }
}

/// This host's name, `unknown` when no source has one.
pub fn hostname() -> String {
    ["/proc/sys/kernel/hostname", "/etc/hostname"]
        .iter()
        .find_map(|path| {
            fs::read_to_string(path)
                .ok()
                .map(|name| name.trim().to_string())
                .filter(|name| !name.is_empty())
        })
        .or_else(|| std::env::var("HOSTNAME").ok())
        .unwrap_or_else(|| "unknown".into())
}

/// The state a heartbeat *means* now, with the reason.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LifecycleStatus {
    pub run_id: String,
    pub state: RunState,
    pub recorded_state: RunState,
    pub reason: String,
    pub age_secs: u64,
    pub last_completed_step: usize,
    pub last_durable_step: Option<usize>,
    pub last_checkpoint: Option<String>,
}

/// Classify a heartbeat: a terminal state stands as recorded; a `running`
/// one becomes `interrupted` when its process is gone (or the pid now names
/// another process), `stale` when it has not been refreshed for
/// `stale_after_secs`, and `running` otherwise. A heartbeat from another
/// host can only go stale: its pid means nothing here.
pub fn classify(
    heartbeat: &Heartbeat,
    now_unix_secs: u64,
    local_host: &str,
    probe: impl Fn(u32) -> ProcessProbe,
    stale_after_secs: u64,
) -> LifecycleStatus {
    let age_secs = now_unix_secs.saturating_sub(heartbeat.updated_unix_secs);
    let old = age_secs > stale_after_secs;
    let (state, reason) = match heartbeat.state {
        RunState::Running if heartbeat.host == local_host => match probe(heartbeat.pid) {
            ProcessProbe::Gone => (
                RunState::Interrupted,
                format!("process {} is no longer running", heartbeat.pid),
            ),
            ProcessProbe::Alive {
                start_ticks: Some(ticks),
            } if heartbeat
                .pid_start_ticks
                .is_some_and(|recorded| recorded != ticks) =>
            {
                (
                    RunState::Interrupted,
                    format!(
                        "pid {} now belongs to a process started at tick {ticks}, not the run's",
                        heartbeat.pid
                    ),
                )
            }
            _ if old => (
                RunState::Stale,
                format!("no heartbeat for {age_secs} s (limit {stale_after_secs} s)"),
            ),
            ProcessProbe::Unknown => (
                RunState::Running,
                "heartbeat is fresh; this host cannot check the process".into(),
            ),
            ProcessProbe::Alive { .. } => (
                RunState::Running,
                format!(
                    "process {} is alive and the heartbeat is fresh",
                    heartbeat.pid
                ),
            ),
        },
        RunState::Running if old => (
            RunState::Stale,
            format!(
                "no heartbeat for {age_secs} s from host {} (limit {stale_after_secs} s)",
                heartbeat.host
            ),
        ),
        RunState::Running => (
            RunState::Running,
            format!(
                "heartbeat is fresh; recorded on host {}, which this reader cannot probe",
                heartbeat.host
            ),
        ),
        recorded => (recorded, "recorded by the run".into()),
    };
    LifecycleStatus {
        run_id: heartbeat.run_id.clone(),
        state,
        recorded_state: heartbeat.state,
        reason,
        age_secs,
        last_completed_step: heartbeat.last_completed_step,
        last_durable_step: heartbeat.last_durable_step,
        last_checkpoint: heartbeat.last_checkpoint.clone(),
    }
}

// ------------------------------------------------------------- resources --

/// The process's resident memory from `/proc/self/status`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProcessMemory {
    /// Peak resident set size (`VmHWM`).
    pub peak_rss_kib: Option<u64>,
    /// Current resident set size (`VmRSS`).
    pub rss_kib: Option<u64>,
}

/// The `kB` value of `key` in a `/proc` status-style text.
pub fn parse_kib(text: &str, key: &str) -> Option<u64> {
    text.lines().find_map(|line| {
        let rest = line.strip_prefix(key)?.strip_prefix(':')?;
        rest.split_whitespace().next()?.parse().ok()
    })
}

/// Peak and current RSS; both `None` where `/proc` is unavailable.
pub fn process_memory() -> ProcessMemory {
    match fs::read_to_string("/proc/self/status") {
        Ok(text) => ProcessMemory {
            peak_rss_kib: parse_kib(&text, "VmHWM"),
            rss_kib: parse_kib(&text, "VmRSS"),
        },
        Err(_) => ProcessMemory::default(),
    }
}

/// `MemAvailable` from `/proc/meminfo`.
pub fn mem_available_kib() -> Result<u64> {
    let text = fs::read_to_string("/proc/meminfo").context("read /proc/meminfo")?;
    parse_kib(&text, "MemAvailable").context("/proc/meminfo has no MemAvailable line")
}

/// Refuse to start when less than `min_available_mib` MiB is available.
pub fn check_memory_budget(min_available_mib: u64, available_kib: u64) -> Result<()> {
    let available_mib = available_kib / 1024;
    ensure!(
        available_mib >= min_available_mib,
        "memory preflight: {available_mib} MiB available, the stated budget needs \
         {min_available_mib} MiB; stop other trainers or evaluators first"
    );
    Ok(())
}

/// Total bytes of the regular files under `path`.
pub fn dir_bytes(path: &Path) -> Result<u64> {
    let meta = fs::metadata(path).with_context(|| format!("stat {}", path.display()))?;
    if meta.is_file() {
        return Ok(meta.len());
    }
    let mut total = 0;
    if meta.is_dir() {
        for entry in fs::read_dir(path).with_context(|| format!("read {}", path.display()))? {
            total += dir_bytes(&entry?.path())?;
        }
    }
    Ok(total)
}

// ----------------------------------------------------------- determinism --

/// A global allocator that starts every buffer of at least
/// [`Self::MIN_SIZE`] bytes on an [`Self::ALIGN`]-byte boundary, so a
/// seeded CPU training run computes the same bits in every process.
///
/// Burn's NdArray backend (0.21) computes an in-place `recip` of a uniquely
/// owned buffer of 32 or more elements by splitting it with
/// `slice::align_to_mut` (`burn-ndarray-0.21.0/src/ops/simd/unary.rs:205`):
/// the unaligned head and the tail take the exact scalar `1 / x`, and the
/// aligned body takes the SIMD reciprocal, which on x86-64 is the
/// approximate `rcp` instruction (`macerator-0.3.4/src/backend/x86/v3.rs:99`,
/// at most 1.5 * 2^-12 relative error). Autodiff uses that `recip` in the
/// backward of every tensor-by-tensor division
/// (`burn-autodiff-0.21.0/src/ops/tensor.rs:396`: softmax, norms, router
/// gate renormalization), where the buffer is usually unique. Which elements
/// are approximated therefore depended on where the system allocator placed
/// the buffer, which depends on the process's allocation history
/// (randomized parameter and node ids, hash-map orders, address-space
/// layout). That is why two identical runs agreed on the first loss and
/// differed in the first gradient norm at about 1e-6, with one thread too.
///
/// With every large buffer aligned, the split depends only on the buffer's
/// length and offset, which the computation fixes. The arithmetic is the
/// backend's own; only the address dependence is removed. Small
/// allocations keep the system's alignment: no SIMD path splits a buffer
/// shorter than one 64-byte vector.
pub struct SimdAlignedAllocator;

impl SimdAlignedAllocator {
    /// The widest x86-64 vector (AVX-512) in bytes.
    pub const ALIGN: usize = 64;
    /// Buffers smaller than this keep the alignment they asked for.
    pub const MIN_SIZE: usize = 64;

    /// The layout actually requested from the system for `layout`. A pure
    /// function of its argument, so `dealloc` and `realloc` reproduce the
    /// layout `alloc` used.
    pub fn system_layout(layout: Layout) -> Layout {
        if layout.size() < Self::MIN_SIZE || layout.align() >= Self::ALIGN {
            return layout;
        }
        // Only fails when rounding the size up to 64 would overflow `isize`,
        // which no allocation could satisfy anyway; keep the request as is.
        Layout::from_size_align(layout.size(), Self::ALIGN).unwrap_or(layout)
    }
}

// SAFETY: every method forwards to `System` with `system_layout(layout)`,
// which has the caller's size and an alignment at least the caller's, so
// each returned block satisfies the caller's layout; `dealloc` and the
// in-place branch of `realloc` hand `System` the same layout the block was
// allocated with, because `system_layout` is deterministic.
unsafe impl GlobalAlloc for SimdAlignedAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller guarantees a nonzero size, which
        // `system_layout` keeps.
        unsafe { System.alloc(Self::system_layout(layout)) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: as in `alloc`.
        unsafe { System.alloc_zeroed(Self::system_layout(layout)) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` came from `alloc` with this same `layout`, so
        // `System` allocated it with `system_layout(layout)`.
        unsafe { System.dealloc(ptr, Self::system_layout(layout)) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let old = Self::system_layout(layout);
        let Ok(requested) = Layout::from_size_align(new_size, layout.align()) else {
            return std::ptr::null_mut();
        };
        let new = Self::system_layout(requested);
        if new.align() == old.align() {
            // SAFETY: `ptr` was allocated by `System` with `old`; `System`
            // keeps `old`'s alignment, which is `new`'s, and the caller
            // guarantees a nonzero `new_size`.
            return unsafe { System.realloc(ptr, old, new_size) };
        }
        // Crossing `MIN_SIZE` changes the alignment, so move the block.
        // SAFETY: `new` has the caller's nonzero `new_size`.
        let moved = unsafe { System.alloc(new) };
        if !moved.is_null() {
            // SAFETY: both blocks are valid for the smaller size and are
            // distinct allocations; `ptr` is freed with the layout `System`
            // allocated it with.
            unsafe {
                std::ptr::copy_nonoverlapping(ptr, moved, layout.size().min(new_size));
                System.dealloc(ptr, old);
            }
        }
        moved
    }
}

/// Digest of a module's parameter *values*: sha256 over every parameter's
/// module path, kind, shape and raw element bytes, in the module's own
/// visiting order.
///
/// A weight file cannot answer "are these the same weights": Burn embeds
/// each parameter's randomly generated id (and the optimizer record keys
/// its entries by those ids), so two bit-identical runs write different
/// `student.mpk` bytes. This digest leaves the ids out.
pub fn parameter_digest<B: Backend, M: Module<B>>(module: &M) -> String {
    struct Digest<'a> {
        path: Vec<String>,
        sha: &'a mut Sha256,
    }
    impl Digest<'_> {
        fn tensor(&mut self, kind: &[u8], data: TensorData) {
            let name = self.path.join(".");
            let dims: Vec<u8> = data
                .shape
                .iter()
                .flat_map(|dim| u64::try_from(*dim).unwrap_or(u64::MAX).to_le_bytes())
                .collect();
            let dtype = format!("{:?}", data.dtype);
            for part in [
                name.as_bytes(),
                kind,
                &dims,
                dtype.as_bytes(),
                data.as_bytes(),
            ] {
                self.sha
                    .update(u64::try_from(part.len()).unwrap_or(u64::MAX).to_le_bytes());
                self.sha.update(part);
            }
        }
    }
    impl<B: Backend> ModuleVisitor<B> for Digest<'_> {
        fn enter_module(&mut self, name: &str, container_type: &str) {
            _ = container_type; // the digest path is by module name only
            self.path.push(name.to_owned());
        }
        fn exit_module(&mut self, name: &str, container_type: &str) {
            _ = container_type;
            if self.path.last().is_some_and(|last| last.as_str() == name) {
                self.path.pop();
            }
        }
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<B, D>>) {
            self.tensor(b"float", param.val().into_data());
        }
        fn visit_int<const D: usize>(&mut self, param: &Param<Tensor<B, D, Int>>) {
            self.tensor(b"int", param.val().into_data());
        }
        fn visit_bool<const D: usize>(&mut self, param: &Param<Tensor<B, D, Bool>>) {
            self.tensor(b"bool", param.val().into_data());
        }
    }
    let mut sha = Sha256::new();
    module.visit(&mut Digest {
        path: Vec::new(),
        sha: &mut sha,
    });
    sha.finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

// ------------------------------------------------------------ run record --

/// The checkpoint a run started from.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParentRef {
    pub path: String,
    /// sha256 of the parent weight file, as its verified sidecar records it.
    pub model_sha256: String,
    pub step: usize,
    /// `resume` or `init-weights`.
    pub mode: String,
    pub recipe: Value,
    pub datasets: Vec<DatasetIdentity>,
}

/// One checkpoint a run published.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CheckpointRecord {
    pub step: usize,
    pub path: String,
    pub model_sha256: String,
    pub optimizer_sha256: Option<String>,
    pub release_id: String,
    pub bytes: u64,
    pub write_secs: f64,
    pub mem_available_kib: Option<u64>,
    /// [`parameter_digest`] of the published weights: equal for two runs
    /// that trained the same weights, which `model_sha256` is not, because
    /// the file embeds random parameter ids.
    #[serde(default)]
    pub parameter_sha256: Option<String>,
}

/// What a run cost.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ResourceRecord {
    pub peak_rss_kib: Option<u64>,
    pub updates_timed: usize,
    pub step_secs_mean: Option<f64>,
    pub step_secs_max: Option<f64>,
    pub checkpoint_write_secs: f64,
    pub storage_written_bytes: u64,
    pub mem_available_kib_at_start: Option<u64>,
    pub min_available_mib: Option<u64>,
    /// The CPU class and thread count the run computed on ([`HostRecord`]):
    /// bit-identity holds only within one class and thread count (quality
    /// inventory Q19/Q58). Absent in records written before it existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host: Option<HostRecord>,
    /// Step-time percentiles over every update this process timed (quality
    /// inventory Q09). `step_secs_mean` and `step_secs_max` above stay the
    /// running mean and max, so a record written by an older build still
    /// parses; the p95 is what a wall-clock budget is checked against, and it
    /// lives here rather than in a field nobody fills in.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_time: Option<StepTimeSummary>,
    /// The p95 step time over the run's declared budget, when there was one
    /// (the trainer's `--step-p95-budget`). A named alert, not a silent number:
    /// a run that is over its budget has to say so.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub step_time_alert: Option<String>,
    /// The largest and most recent count of tensors the update statistics
    /// RMS-capped in one step. The trainer's `--tensor-telemetry` moments are
    /// what makes a cap visible at all; without a count in the record a run
    /// whose caps grow from 1 to 200 reads as equally healthy throughout.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rms_capped_tensors_max: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rms_capped_tensors_last: Option<usize>,
}

/// What decides a CPU run's bits beyond its inputs: the CPU model, its
/// vector extensions (an AVX2 host and an AVX-512 host compute the
/// backend's approximate reciprocals differently) and the compute threads
/// (`RAYON_NUM_THREADS`, reduction order). Two runs agree bit for bit only
/// when [`HostRecord::determinism_differences`] is empty.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostRecord {
    pub cpu_model: String,
    pub logical_cpus: usize,
    /// `RAYON_NUM_THREADS` (or `MATMUL_NUM_THREADS`) when set, else the
    /// logical CPU count rayon would use.
    pub compute_threads: usize,
    pub avx2: bool,
    pub avx512f: bool,
}

impl HostRecord {
    /// This process's host.
    pub fn current() -> Self {
        let environment = crate::experiment::Environment::capture();
        let threads = |name: &str| {
            std::env::var(name)
                .ok()
                .and_then(|value| value.trim().parse::<usize>().ok())
                .filter(|threads| *threads > 0)
        };
        Self {
            cpu_model: environment.cpu_model,
            logical_cpus: environment.logical_cpus,
            compute_threads: threads("RAYON_NUM_THREADS")
                .or_else(|| threads("MATMUL_NUM_THREADS"))
                .unwrap_or(environment.logical_cpus),
            avx2: cpu_has("avx2"),
            avx512f: cpu_has("avx512f"),
        }
    }

    /// The fields that differ between the host a run was recorded on and
    /// this one, among those that change the bits (the CPU model, vector
    /// extensions and compute threads; not the machine's CPU count).
    pub fn determinism_differences(&self, other: &Self) -> Vec<&'static str> {
        let mut differences = Vec::new();
        if self.cpu_model != other.cpu_model {
            differences.push("cpu_model");
        }
        if (self.avx2, self.avx512f) != (other.avx2, other.avx512f) {
            differences.push("vector_extensions");
        }
        if self.compute_threads != other.compute_threads {
            differences.push("compute_threads");
        }
        differences
    }
}

/// Whether this CPU reports `feature` (`avx2` or `avx512f`).
#[cfg(target_arch = "x86_64")]
fn cpu_has(feature: &str) -> bool {
    match feature {
        "avx2" => std::arch::is_x86_feature_detected!("avx2"),
        "avx512f" => std::arch::is_x86_feature_detected!("avx512f"),
        _ => false,
    }
}

/// No x86 vector extensions off x86-64.
#[cfg(not(target_arch = "x86_64"))]
fn cpu_has(feature: &str) -> bool {
    _ = feature; // no x86 extensions exist off x86-64, whatever was asked
    false
}

impl ResourceRecord {
    /// Record one update's step time and, with it, the number of tensors the
    /// update statistics RMS-capped: the mean, the max and the cap counts are
    /// what a later reader compares against.
    pub fn time_step(&mut self, secs: f64, rms_capped_tensors: usize) {
        let n = self.updates_timed as f64; // audit-allow: update counts are far below 2^53
        let mean = self.step_secs_mean.unwrap_or(0.0);
        self.step_secs_mean = Some((mean * n + secs) / (n + 1.0));
        self.step_secs_max = Some(self.step_secs_max.map_or(secs, |max| max.max(secs)));
        self.updates_timed += 1;
        self.rms_capped_tensors_max = Some(
            self.rms_capped_tensors_max
                .map_or(rms_capped_tensors, |max| max.max(rms_capped_tensors)),
        );
        self.rms_capped_tensors_last = Some(rms_capped_tensors);
    }
}

pub const RUN_RECORD_FORMAT_VERSION: u32 = 1;

/// One run, start to finish: written when it starts (`running`) and
/// rewritten when it ends (`complete` or `failed`), so the same file answers
/// "what was tried, from what, on what, at what cost, and why it stopped".
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunRecord {
    pub format_version: u32,
    /// Derived from the manifest digest, the parent digest and the label.
    pub run_id: String,
    pub manifest_digest: String,
    pub label: String,
    pub hypothesis: Option<String>,
    pub state: RunState,
    pub stop_reason: String,
    pub trainer: String,
    pub command_line: Vec<String>,
    pub build: BuildProvenance,
    /// sha256 of the trainer's own source, embedded in the binary.
    pub trainer_source_sha256: Option<String>,
    /// Everything that defines the run: recipe, seed, steps, data and the
    /// intervention flags. The manifest digest covers exactly this.
    pub manifest: Value,
    pub parent: Option<ParentRef>,
    pub seed: u64,
    pub start_step: usize,
    pub target_step: usize,
    pub completed_step: usize,
    pub exposure: Option<ExposureSummary>,
    pub early_stop: Option<Value>,
    pub checkpoints: Vec<CheckpointRecord>,
    pub resources: ResourceRecord,
    pub last_metrics: Value,
    pub started_unix_secs: u64,
    pub finished_unix_secs: Option<u64>,
    pub wall_secs: Option<f64>,
    /// The trainer's divergence guard: its rules, every rollback (detected
    /// step, rule, target checkpoint, rate scale) and the current rate scale.
    /// Absent for a run without a guard, so such a record is unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub divergence_guard: Option<Value>,
}

impl RunRecord {
    pub fn path(run_dir: &Path) -> PathBuf {
        run_dir.join("run.json")
    }

    pub fn write(&self, path: &Path) -> Result<()> {
        write_json_atomic(path, self)
    }

    pub fn read(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
        serde_json::from_str(&text).with_context(|| format!("parse run record {}", path.display()))
    }
}

/// sha256 of the canonical (key-sorted) serialization of a manifest.
pub fn manifest_digest(manifest: &Value) -> Result<String> {
    let bytes = serde_json::to_vec(&canonical_json(manifest)).context("serialize manifest")?;
    Ok(sha256_parts(&[&bytes]))
}

/// `run-<16 hex>` from the manifest digest, the parent's weight digest
/// (empty for a fresh run) and the label. The same experiment from the same
/// parent under the same label always gets the same id.
pub fn run_id(manifest_digest: &str, parent_digest: Option<&str>, label: &str) -> String {
    format!(
        "run-{}",
        short_digest(&[
            manifest_digest.as_bytes(),
            parent_digest.unwrap_or("").as_bytes(),
            label.as_bytes()
        ])
    )
}

/// `rel-<16 hex>` for a published checkpoint: its weight digest, its
/// parent's digest and the record label.
pub fn release_id(model_sha256: &str, parent_digest: Option<&str>, label: &str) -> String {
    format!(
        "rel-{}",
        short_digest(&[
            model_sha256.as_bytes(),
            parent_digest.unwrap_or("").as_bytes(),
            label.as_bytes()
        ])
    )
}

// ------------------------------------------------------------ early stop --

/// Whether a larger or a smaller metric is better.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MetricGoal {
    Max,
    Min,
}

impl FromStr for MetricGoal {
    type Err = anyhow::Error;

    fn from_str(text: &str) -> Result<Self> {
        match text {
            "max" => Ok(Self::Max),
            "min" => Ok(Self::Min),
            other => bail!("metric goal must be `max` or `min`, got `{other}`"),
        }
    }
}

/// One observed window.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetricPoint {
    pub step: usize,
    /// `None` when the value was not finite (it never improves).
    pub value: Option<f64>,
    pub improved: bool,
    /// The incumbent's value, observed before any update.
    pub baseline: bool,
}

/// Stop after `patience` consecutive windows that fail to beat the best
/// value so far by more than `min_delta`. A baseline (the incumbent's value
/// before any update) is the first value to beat.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EarlyStop {
    pub goal: MetricGoal,
    pub patience: usize,
    pub min_delta: f64,
    pub best: Option<(usize, f64)>,
    pub stale_windows: usize,
    pub history: Vec<MetricPoint>,
}

impl EarlyStop {
    pub fn new(goal: MetricGoal, patience: usize, min_delta: f64) -> Result<Self> {
        ensure!(patience > 0, "early-stop patience must be positive");
        ensure!(
            min_delta.is_finite() && min_delta >= 0.0,
            "early-stop min delta must be finite and non-negative, got {min_delta}"
        );
        Ok(Self {
            goal,
            patience,
            min_delta,
            best: None,
            stale_windows: 0,
            history: Vec::new(),
        })
    }

    fn beats(&self, value: f64) -> bool {
        match self.best {
            None => true,
            Some((_, best)) => match self.goal {
                MetricGoal::Max => value > best + self.min_delta,
                MetricGoal::Min => value < best - self.min_delta,
            },
        }
    }

    /// Record the incumbent's value at `step`, before any update.
    pub fn baseline(&mut self, step: usize, value: f64) -> Result<()> {
        ensure!(
            value.is_finite(),
            "the incumbent's metric at step {step} is not finite: {value}"
        );
        self.best = Some((step, value));
        self.history.push(MetricPoint {
            step,
            value: Some(value),
            improved: false,
            baseline: true,
        });
        Ok(())
    }

    /// Record a window's value; `Some(reason)` when training should stop.
    pub fn observe(&mut self, step: usize, value: f64) -> Option<String> {
        let improved = value.is_finite() && self.beats(value);
        if improved {
            self.best = Some((step, value));
            self.stale_windows = 0;
        } else {
            self.stale_windows += 1;
        }
        self.history.push(MetricPoint {
            step,
            value: value.is_finite().then_some(value),
            improved,
            baseline: false,
        });
        if self.stale_windows < self.patience {
            return None;
        }
        let best = self
            .best
            .map_or("no finite value".to_string(), |(at, best)| {
                format!("{best} at step {at}")
            });
        Some(format!(
            "early-stop: {} consecutive window(s) failed to {} the best value ({best}) by more \
             than {}",
            self.stale_windows,
            match self.goal {
                MetricGoal::Max => "exceed",
                MetricGoal::Min => "go below",
            },
            self.min_delta
        ))
    }

    pub fn report(&self) -> Value {
        json!({
            "goal": self.goal,
            "patience": self.patience,
            "min_delta": self.min_delta,
            "best_step": self.best.map(|(step, _)| step),
            "best_value": self.best.map(|(_, value)| value),
            "stale_windows": self.stale_windows,
            "history": self.history,
        })
    }
}

/// The value recorded for `step` in a metric JSONL file of
/// `{"step": N, "value": x}` lines (the last such line wins). A missing file
/// or a missing step is `None`; an unterminated last line is still being
/// written and is ignored; any other malformed line is an error.
pub fn metric_at_step(path: &Path, step: usize) -> Result<Option<f64>> {
    let text = match fs::read_to_string(path) {
        Ok(text) => text,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(err).with_context(|| format!("read {}", path.display())),
    };
    let complete = match text.rfind('\n') {
        Some(end) => text.get(..end).unwrap_or(""),
        None => "",
    };
    let mut found = None;
    for (idx, line) in complete.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let where_ = || format!("{} line {}", path.display(), idx + 1);
        let value: Value =
            serde_json::from_str(line).with_context(|| format!("{} is not JSON", where_()))?;
        let at = value["step"]
            .as_u64()
            .with_context(|| format!("{} has no integer `step`", where_()))?;
        if usize::try_from(at).ok() == Some(step) {
            found = Some(
                value["value"]
                    .as_f64()
                    .with_context(|| format!("{} has no numeric `value`", where_()))?,
            );
        }
    }
    Ok(found)
}

#[cfg(test)]
mod tests {
    #[test]
    fn host_records_name_what_changes_the_bits() -> Result<()> {
        let legacy = serde_json::to_value(ResourceRecord::default())?;
        assert!(
            legacy.get("host").is_none(),
            "a record without a host is unchanged"
        );
        let here = HostRecord::current();
        assert!(here.compute_threads > 0);
        assert!(here.determinism_differences(&here).is_empty());
        let other = HostRecord {
            avx512f: !here.avx512f,
            compute_threads: here.compute_threads + 1,
            logical_cpus: here.logical_cpus + 4,
            ..here.clone()
        };
        assert_eq!(
            here.determinism_differences(&other),
            vec!["vector_extensions", "compute_threads"]
        );
        let recorded = ResourceRecord {
            host: Some(here.clone()),
            ..ResourceRecord::default()
        };
        let back: ResourceRecord = serde_json::from_value(serde_json::to_value(&recorded)?)?;
        assert_eq!(back.host, Some(here));
        Ok(())
    }

    use super::*;

    fn row(line: usize, source: &str, prompt: &str, completion: &str) -> TraceRow {
        TraceRow {
            line,
            id: None,
            source: Some(source.into()),
            prompt: prompt.into(),
            completion: completion.into(),
        }
    }

    fn question(stem: &str, options: &[&str]) -> String {
        let mut prompt = format!("Question:\n{stem}\n");
        for (label, option) in ('A'..='Z').zip(options) {
            prompt.push_str(&format!("{label}. {option}\n"));
        }
        prompt + "Answer:\n"
    }

    fn scratch(name: &str) -> Result<PathBuf> {
        let unique = TMP_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "dblocks-run-{name}-{}-{unique}",
            std::process::id()
        ));
        fs::create_dir_all(&dir)?;
        Ok(dir)
    }

    #[test]
    fn test_schedule_offset_zero_is_the_historical_rotation() -> Result<()> {
        for (groups, per) in [(29, 1), (29, 4), (5, 2)] {
            let schedule = GroupSchedule::new(groups, per, 0)?;
            for step in 0..200 {
                assert_eq!(schedule.group_at(step), step / per % groups);
            }
        }
        // A fresh 24-update window at one update per group touches 24 of
        // 29 groups; 8 updates touch only the top eight (finding A09).
        let schedule = GroupSchedule::new(29, 1, 0)?;
        let counts = schedule.updates_per_group(0, 24);
        assert_eq!(counts.iter().filter(|c| **c > 0).count(), 24);
        assert_eq!(counts.get(24..), Some(&[0usize; 5][..]));
        assert_eq!(
            schedule
                .updates_per_group(0, 8)
                .iter()
                .filter(|c| **c > 0)
                .count(),
            8
        );
        assert!(GroupSchedule::new(29, 1, 29).is_err());
        assert!(GroupSchedule::new(29, 0, 0).is_err());
        assert!(GroupSchedule::new(0, 1, 0).is_err());
        Ok(())
    }

    #[test]
    fn test_offset_continues_the_cycle_and_full_cycles_are_checked() -> Result<()> {
        // After 336 + 24 updates the rotation stands at group 24 (layer 3).
        let parent = GroupSchedule::new(29, 1, 0)?;
        let cursor = parent.cursor_after(24);
        assert_eq!(cursor.next_group, 24);
        let child = GroupSchedule::new(29, 1, cursor.next_group)?;
        let groups: Vec<usize> = (0..8).map(|step| child.group_at(step)).collect();
        assert_eq!(groups, [24, 25, 26, 27, 28, 0, 1, 2]);

        let schedule = GroupSchedule::new(29, 1, 0)?;
        assert_eq!(schedule.require_full_cycles(0, 29)?, 1);
        assert_eq!(schedule.require_full_cycles(0, 58)?, 2);
        let err = schedule
            .require_full_cycles(0, 24)
            .err()
            .context("24 updates must not pass")?
            .to_string();
        assert!(
            err.contains("5 untouched") && err.contains("end at step 29"),
            "{err}"
        );
        // Mid-slot windows are judged by their actual counts.
        let four = GroupSchedule::new(2, 2, 0)?;
        assert_eq!(four.require_full_cycles(1, 3)?, 1);
        assert!(four.require_full_cycles(0, 3).is_err());
        assert_eq!(
            four.cursor_after(3),
            GroupCursor {
                next_group: 1,
                updates_into_group: 1
            }
        );
        Ok(())
    }

    #[test]
    fn test_parent_cursor_reads_extras_or_derives_from_the_recipe() -> Result<()> {
        let config = json!({"steps_per_group": 1, "lr": 0.001});
        // An older parent with no cursor: derived from its own step.
        assert_eq!(parent_next_group(&config, &json!({}), 24, 29)?, 24);
        assert_eq!(parent_next_group(&config, &Value::Null, 336, 29)?, 336 % 29);
        let offset = json!({"steps_per_group": 1, "group_offset": 24});
        assert_eq!(parent_next_group(&offset, &json!({}), 8, 29)?, 3);
        // A recorded cursor wins, and must fit the model.
        let extras = json!({"group_cursor": {"next_group": 7, "groups": 29}});
        assert_eq!(parent_next_group(&config, &extras, 24, 29)?, 7);
        assert!(parent_next_group(&config, &extras, 24, 5).is_err());
        assert!(parent_next_group(&json!({}), &json!({}), 3, 29).is_err());
        Ok(())
    }

    #[test]
    fn test_letters_families_and_hashes() {
        let prompt = question(
            "Which surface makes heat?",
            &["oil", "dry palms", "lotion", "water"],
        );
        assert_eq!(option_labels(&prompt), ['A', 'B', 'C', 'D']);
        assert_eq!(target_letter(&prompt, "B"), Some('B'));
        assert_eq!(target_letter(&prompt, " B. dry palms"), Some('B'));
        assert_eq!(target_letter(&prompt, "Answer: (C)"), Some('C'));
        assert_eq!(target_letter(&prompt, "Because"), None);
        assert_eq!(target_letter(&prompt, "E"), None, "not an offered option");
        assert_eq!(target_letter("Tell me a story", "A"), None);
        // "U.S." in a question is not an option line.
        assert_eq!(
            option_labels("Question:\nU.S. law?\nA. yes\nB) no\n"),
            ['A', 'B']
        );

        let rotated = question(
            "Which  surface makes HEAT?",
            &["water", "oil", "dry palms", "lotion"],
        );
        let a = row(1, "s", &prompt, "B");
        let b = row(2, "s", &rotated, "C");
        assert_eq!(family_stem(&prompt), "question: which surface makes heat?");
        assert_eq!(a.family_hash(), b.family_hash());
        assert_ne!(a.row_hash(), b.row_hash());
        assert_eq!(a.row_hash().len(), 16);
        let other = row(3, "s", &question("Another?", &["x", "y"]), "A");
        assert_ne!(a.family_hash(), other.family_hash());
    }

    #[test]
    fn test_letter_preflight_flags_the_skewed_source_only() -> Result<()> {
        let prompt = question("q", &["w", "x", "y", "z"]);
        let mut rows = Vec::new();
        // 30 sciq rows, all 'A' (the A01 packer bug); 40 balanced rows.
        for line in 0..30 {
            rows.push(row(line, "sciq", &prompt, "A"));
        }
        for (line, letter) in (30..70).zip(["A", "B", "C", "D"].iter().cycle()) {
            rows.push(row(line, "arc", &prompt, letter));
        }
        // A tiny skewed source is reported, not judged.
        for line in 70..73 {
            rows.push(row(line, "tiny", &prompt, "D"));
        }
        let report = letter_preflight(&rows, 0.40, PREFLIGHT_MIN_SOURCE_ROWS)?;
        assert_eq!(report.overall.lettered, 73);
        assert_eq!(report.overall.majority_letter.as_deref(), Some("A"));
        assert!((report.overall.majority_share - 40.0 / 73.0).abs() < 1e-12);
        assert_eq!(report.sources["sciq"].majority_share, 1.0);
        assert_eq!(report.sources["arc"].majority_share, 0.25);
        assert_eq!(report.sources["tiny"].majority_share, 1.0);
        assert_eq!(report.violations.len(), 2, "{:?}", report.violations);
        assert!(report.violations.iter().any(|v| v.starts_with("overall")));
        assert!(report
            .violations
            .iter()
            .any(|v| v.starts_with("source sciq")));
        let balanced: Vec<TraceRow> = rows
            .iter()
            .filter(|r| r.source_name() == "arc")
            .cloned()
            .collect();
        assert!(letter_preflight(&balanced, 0.40, 20)?.violations.is_empty());
        assert!(letter_preflight(&rows, 0.0, 20).is_err());
        Ok(())
    }

    #[test]
    fn test_exposure_tally_counts_rows_families_groups_and_bytes() {
        let prompt = question("q one", &["w", "x", "y", "z"]);
        let rotated = question("Q  one", &["x", "w", "y", "z"]);
        let first = row(1, "arc", &prompt, "A");
        let second = row(2, "arc", &rotated, "B");
        let mut tally = ExposureTally::new(4, 10);
        tally.record(&Exposure::new(1, 3, &first, 2, 0));
        tally.record(&Exposure::new(2, 3, &first, 2, 1));
        tally.record(&Exposure::new(3, 5, &second, 2, 2));
        let summary = tally.summary();
        assert_eq!(summary.updates, 3);
        assert_eq!(summary.unique_rows, 2);
        assert_eq!(summary.repeated_draws, 1);
        assert_eq!(summary.unique_families, 1);
        assert_eq!(summary.untouched_groups, 1);
        assert_eq!(summary.group_updates.get(&3), Some(&0));
        assert_eq!(summary.target_letters.get("A"), Some(&2));
        assert_eq!(summary.nonpad_target_bytes, 6);
        assert_eq!((summary.first_step, summary.last_step), (Some(1), Some(3)));
        assert_eq!(summary.sampler_version, SAMPLER_VERSION);
    }

    #[test]
    fn test_read_trace_rows_keys_by_loader_line_numbers() -> Result<()> {
        let dir = scratch("rows")?;
        let path = dir.join("t.jsonl");
        fs::write(
            &path,
            "{\"prompt\":\"p\",\"completion\":\"c\",\"source\":\"s\",\"id\":\"x/0\"}\n\n\
             {\"instruction\":\"i\",\"response\":\"r\"}\n",
        )?;
        let rows = read_trace_rows(&path)?;
        assert_eq!(rows.keys().copied().collect::<Vec<_>>(), [1, 3]);
        assert_eq!(rows[&1].source.as_deref(), Some("s"));
        assert_eq!(rows[&1].id.as_deref(), Some("x/0"));
        assert_eq!(rows[&3].prompt, "i");
        fs::write(&path, "{\"prompt\":\"p\"}\n")?;
        assert!(read_trace_rows(&path).is_err());
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    fn beat(state: RunState, host: &str, updated: u64) -> Heartbeat {
        Heartbeat {
            format_version: HEARTBEAT_FORMAT_VERSION,
            run_id: "run-x".into(),
            pid: 4242,
            pid_start_ticks: Some(100),
            host: host.into(),
            state,
            started_unix_secs: 0,
            updated_unix_secs: updated,
            start_step: 0,
            target_step: 8,
            last_completed_step: 3,
            last_durable_step: Some(2),
            last_checkpoint: None,
            message: None,
        }
    }

    #[test]
    fn test_classify_dead_reused_old_and_terminal_heartbeats() {
        let alive = |_| ProcessProbe::Alive {
            start_ticks: Some(100),
        };
        let reused = |_| ProcessProbe::Alive {
            start_ticks: Some(999),
        };
        let gone = |_| ProcessProbe::Gone;
        let running = beat(RunState::Running, "here", 1000);
        assert_eq!(
            classify(&running, 1010, "here", alive, 600).state,
            RunState::Running
        );
        let dead = classify(&running, 1010, "here", gone, 600);
        assert_eq!(dead.state, RunState::Interrupted);
        assert_eq!(dead.last_durable_step, Some(2));
        assert_eq!(
            classify(&running, 1010, "here", reused, 600).state,
            RunState::Interrupted
        );
        assert_eq!(
            classify(&running, 5000, "here", alive, 600).state,
            RunState::Stale
        );
        // Another host's pid means nothing here: only age can tell.
        assert_eq!(
            classify(&running, 1010, "there", gone, 600).state,
            RunState::Running
        );
        assert_eq!(
            classify(&running, 5000, "there", gone, 600).state,
            RunState::Stale
        );
        for terminal in [RunState::Complete, RunState::Failed, RunState::Interrupted] {
            let status = classify(&beat(terminal, "here", 0), 99_999, "here", gone, 1);
            assert_eq!(status.state, terminal);
        }
        assert_eq!(
            start_ticks_from_stat(
                "17 (a (weird) name) S 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 777 19"
            ),
            Some(777)
        );
    }

    #[test]
    fn test_heartbeat_round_trips_and_this_process_is_alive() -> Result<()> {
        let dir = scratch("heartbeat")?;
        let path = Heartbeat::path(&dir);
        let mut heartbeat = Heartbeat::start("run-test", 0, 4);
        heartbeat.write(&path)?;
        let back = Heartbeat::read(&path)?;
        assert_eq!(back, heartbeat);
        let status = classify(
            &back,
            crate::checkpoint::unix_now(),
            &hostname(),
            probe_process,
            3600,
        );
        if Path::new("/proc/self/stat").exists() {
            assert_eq!(status.state, RunState::Running, "{}", status.reason);
        }
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn test_memory_parsing_and_budget() -> Result<()> {
        let status = "Name:\tx\nVmHWM:\t  123456 kB\nVmRSS:\t 1000 kB\n";
        assert_eq!(parse_kib(status, "VmHWM"), Some(123_456));
        assert_eq!(parse_kib(status, "VmRSS"), Some(1000));
        assert_eq!(parse_kib(status, "VmSwap"), None);
        assert!(check_memory_budget(100, 200 * 1024).is_ok());
        let err = check_memory_budget(300, 200 * 1024)
            .err()
            .context("expected refusal")?
            .to_string();
        assert!(
            err.contains("200 MiB available") && err.contains("300 MiB"),
            "{err}"
        );
        if Path::new("/proc/self/status").exists() {
            assert!(process_memory().peak_rss_kib.is_some_and(|kib| kib > 0));
            assert!(mem_available_kib()? > 0);
        }
        let mut resources = ResourceRecord::default();
        resources.time_step(1.0, 0);
        resources.time_step(3.0, 7);
        assert_eq!(resources.step_secs_mean, Some(2.0));
        assert_eq!(resources.step_secs_max, Some(3.0));
        assert_eq!(resources.rms_capped_tensors_max, Some(7));
        assert_eq!(resources.rms_capped_tensors_last, Some(7));
        resources.time_step(0.5, 2);
        assert_eq!(resources.rms_capped_tensors_last, Some(2));
        assert_eq!(resources.rms_capped_tensors_max, Some(7));
        // A record written before the percentiles existed still parses, and
        // reads its absent summary as absent rather than as zero.
        let parsed: ResourceRecord = serde_json::from_str(
            "{\"updates_timed\": 2000, \"checkpoint_write_secs\": 0.0, \"storage_written_bytes\": 0}",
        )?;
        assert_eq!(parsed.updates_timed, 2000);
        assert!(parsed.step_time.is_none());
        assert!(parsed.rms_capped_tensors_max.is_none());
        Ok(())
    }

    #[test]
    fn test_ids_are_deterministic_and_sensitive() -> Result<()> {
        let a = manifest_digest(&json!({"b": 1, "a": {"y": 2, "x": [1, 2]}}))?;
        let b = manifest_digest(&json!({"a": {"x": [1, 2], "y": 2}, "b": 1}))?;
        assert_eq!(a, b, "key order must not matter");
        assert_ne!(
            a,
            manifest_digest(&json!({"b": 2, "a": {"y": 2, "x": [1, 2]}}))?
        );
        let id = run_id(&a, Some("parent"), "label");
        assert!(id.starts_with("run-") && id.len() == 20, "{id}");
        assert_eq!(id, run_id(&a, Some("parent"), "label"));
        assert_ne!(id, run_id(&a, None, "label"));
        assert_ne!(id, run_id(&a, Some("parent"), "other"));
        assert_ne!(release_id("m", None, "l"), release_id("m2", None, "l"));
        Ok(())
    }

    #[test]
    fn test_early_stop_counts_windows_against_the_incumbent() -> Result<()> {
        let mut stop = EarlyStop::new(MetricGoal::Max, 2, 0.0)?;
        stop.baseline(0, 16.0)?;
        assert_eq!(stop.observe(8, 17.0), None);
        assert_eq!(stop.observe(16, 17.0), None, "a tie does not improve");
        let reason = stop
            .observe(24, 12.0)
            .context("second stale window stops")?;
        assert!(reason.starts_with("early-stop: 2 consecutive"), "{reason}");
        assert_eq!(stop.best, Some((8, 17.0)));

        let mut ce = EarlyStop::new(MetricGoal::Min, 1, 0.05)?;
        assert_eq!(ce.observe(1, 2.0), None, "the first value sets the best");
        assert!(
            ce.observe(2, 1.97).is_some(),
            "below min_delta is no improvement"
        );
        let mut nan = EarlyStop::new(MetricGoal::Min, 1, 0.0)?;
        nan.baseline(0, 1.0)?;
        assert!(nan.observe(1, f64::NAN).is_some());
        assert_eq!(nan.report()["history"][1]["value"], Value::Null);
        assert!(EarlyStop::new(MetricGoal::Max, 0, 0.0).is_err());
        assert!("median".parse::<MetricGoal>().is_err());
        Ok(())
    }

    #[test]
    fn test_metric_file_lookup() -> Result<()> {
        let dir = scratch("metric")?;
        let path = dir.join("dev.jsonl");
        assert_eq!(metric_at_step(&path, 8)?, None);
        fs::write(
            &path,
            "{\"step\":8,\"value\":16}\n{\"step\":16,\"value\":12}\n{\"step\":8,\"value\":17}\n{\"step\":24,",
        )?;
        assert_eq!(metric_at_step(&path, 8)?, Some(17.0), "last line wins");
        assert_eq!(metric_at_step(&path, 16)?, Some(12.0));
        assert_eq!(
            metric_at_step(&path, 24)?,
            None,
            "unterminated line is in progress"
        );
        fs::write(&path, "{\"value\":1}\n")?;
        assert!(metric_at_step(&path, 1).is_err());
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn test_run_record_round_trips() -> Result<()> {
        let dir = scratch("record")?;
        let record = RunRecord {
            format_version: RUN_RECORD_FORMAT_VERSION,
            run_id: "run-1".into(),
            manifest_digest: "m".into(),
            label: "l".into(),
            hypothesis: Some("h".into()),
            state: RunState::Complete,
            stop_reason: "target-step-reached".into(),
            trainer: "t".into(),
            command_line: vec!["x".into()],
            build: BuildProvenance::current(),
            trainer_source_sha256: None,
            manifest: json!({"seed": 42}),
            parent: None,
            seed: 42,
            start_step: 0,
            target_step: 2,
            completed_step: 2,
            exposure: Some(ExposureTally::new(2, 3).summary()),
            early_stop: None,
            checkpoints: Vec::new(),
            resources: ResourceRecord::default(),
            last_metrics: json!({}),
            started_unix_secs: 1,
            finished_unix_secs: Some(2),
            wall_secs: Some(1.0),
            divergence_guard: None,
        };
        let path = RunRecord::path(&dir);
        record.write(&path)?;
        assert_eq!(RunRecord::read(&path)?, record);
        assert_eq!(dir_bytes(&dir)?, fs::metadata(&path)?.len());
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn test_simd_aligned_allocator_aligns_large_buffers_only() -> Result<()> {
        let system = |size, align| -> Result<Layout> {
            Ok(SimdAlignedAllocator::system_layout(
                Layout::from_size_align(size, align)?,
            ))
        };
        assert_eq!(system(63, 4)?, Layout::from_size_align(63, 4)?);
        assert_eq!(system(64, 4)?, Layout::from_size_align(64, 64)?);
        assert_eq!(system(4096, 128)?, Layout::from_size_align(4096, 128)?);

        let allocator = SimdAlignedAllocator;
        for size in [64usize, 100, 4096, 1 << 20] {
            let layout = Layout::from_size_align(size, 4)?;
            // SAFETY: a nonzero size, freed below with the same layout.
            let ptr = unsafe { allocator.alloc(layout) };
            assert!(!ptr.is_null() && ptr.align_offset(64) == 0, "{size}");
            // SAFETY: allocated just above with `layout`.
            unsafe { allocator.dealloc(ptr, layout) };
        }

        // Growing across MIN_SIZE gains the alignment, shrinking gives it
        // up, and both keep the bytes.
        let small = Layout::from_size_align(16, 4)?;
        // SAFETY: a nonzero size; every pointer below is used within the
        // size it was last (re)allocated with and freed with that layout.
        unsafe {
            let ptr = allocator.alloc(small);
            assert!(!ptr.is_null());
            for i in 0..16u8 {
                ptr.add(usize::from(i)).write(i);
            }
            let grown = allocator.realloc(ptr, small, 256);
            assert!(!grown.is_null() && grown.align_offset(64) == 0);
            let shrunk = allocator.realloc(grown, Layout::from_size_align(256, 4)?, 8);
            assert!(!shrunk.is_null());
            let kept: Vec<u8> = (0..8).map(|i| shrunk.add(i).read()).collect();
            assert_eq!(kept, [0, 1, 2, 3, 4, 5, 6, 7]);
            allocator.dealloc(shrunk, Layout::from_size_align(8, 4)?);
        }
        Ok(())
    }

    #[test]
    fn test_parameter_digest_covers_values_and_ignores_ids() -> Result<()> {
        use burn_ndarray::NdArray;
        use burn_nn::Linear;
        type B = NdArray<f32>;
        let device = Default::default();
        let linear = |weight: [[f32; 2]; 3]| Linear::<B> {
            weight: Param::from_tensor(Tensor::from_floats(weight, &device)),
            bias: Some(Param::from_tensor(Tensor::from_floats(
                [0.5, -0.5],
                &device,
            ))),
        };
        let a = linear([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]);
        let b = linear([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]);
        assert_ne!(a.weight.id, b.weight.id, "fresh parameters get fresh ids");
        assert_eq!(parameter_digest(&a), parameter_digest(&b));
        // One ulp in one weight is a different model.
        let c = linear([
            [1.0, 2.0],
            [3.0, 4.0],
            [5.0, f32::from_bits(6.0f32.to_bits() + 1)],
        ]);
        assert_ne!(parameter_digest(&a), parameter_digest(&c));
        assert_eq!(parameter_digest(&a).len(), 64);
        Ok(())
    }
}
