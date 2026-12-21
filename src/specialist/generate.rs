//! Resumable teacher generation for one domain, on top of
//! [`crate::teacher::generate_resumable_with`].
//!
//! - Traces go to `<run>/teacher/<box>/<key>/traces.jsonl` (append-only,
//!   fsynced, keyed by the stable trace id of each curriculum item) with the
//!   teacher journal beside it; a rerun skips completed items.
//! - [`super::budget`] caps requests and tokens per UTC day, globally and per
//!   domain; a spent budget, or every model paused past the idle bound, ends
//!   the run as [`Outcome::Paused`] with the time a rerun can progress.
//! - Each item gets at most `max_attempts` failed or rejected answers
//!   (`attempts.json`); after that it is abandoned and recorded, so a prompt a
//!   teacher cannot answer cleanly cannot hold the domain open forever.
//! - When every item is completed or abandoned, `DONE.json` is written: the
//!   job's done marker.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::budget::Budget;
use super::curriculum::Item;
use super::DomainRef;
use crate::cheat::{CheatGate, SnippetLanguage};
use crate::nim::{ChatMessage, ChatRequest, TraceBudget, TracePrompt, TraceRecord, Usage};
use crate::teacher::{
    generate_resumable_with, Admission, ChatBackend, GenerationHooks, GenerationSettings,
    PoolConfig, RunEnv,
};

/// Default failed-or-rejected answers per item before it is abandoned.
pub const DEFAULT_MAX_ATTEMPTS: u32 = 3;

/// Format tag of `attempts.json` and `DONE.json`.
pub const GENERATE_FORMAT: &str = "specialist-generate/1";

/// Sampling temperature for specialist traces (the trace default).
const TEMPERATURE: f32 = 0.2;

/// Per-item failure and rejection counts.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Attempt {
    /// The curriculum item id.
    #[serde(default)]
    pub item: String,
    /// Requests that ended without a usable answer.
    #[serde(default)]
    pub failures: u32,
    /// Answers the gate or the provider-status filter refused.
    #[serde(default)]
    pub rejections: u32,
    /// The last reason.
    #[serde(default)]
    pub last: String,
}

/// `attempts.json`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AttemptLedger {
    /// [`GENERATE_FORMAT`].
    #[serde(default)]
    pub format: String,
    /// Keyed by trace id.
    #[serde(default)]
    pub items: BTreeMap<String, Attempt>,
}

impl AttemptLedger {
    fn load(path: &Path) -> Result<Self> {
        match std::fs::read_to_string(path) {
            Ok(text) => serde_json::from_str(&text)
                .with_context(|| format!("attempt ledger {} is corrupt", path.display())),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(Self {
                format: GENERATE_FORMAT.to_string(),
                ..Self::default()
            }),
            Err(err) => Err(err).with_context(|| format!("read {}", path.display())),
        }
    }

    fn save(&self, path: &Path) -> Result<()> {
        let text = serde_json::to_string_pretty(self).context("serialize attempt ledger")?;
        crate::interop::write_atomic(path, text.as_bytes())
    }

    fn spent(&self, trace_id: &str) -> u32 {
        self.items
            .get(trace_id)
            .map_or(0, |a| a.failures.saturating_add(a.rejections))
    }
}

/// Everything one domain's generation needs besides the transport.
pub struct Config<'a> {
    /// The run directory.
    pub run_dir: &'a Path,
    /// The domain.
    pub domain: &'a DomainRef,
    /// Its curriculum items.
    pub items: &'a [Item],
    /// The daily budgets.
    pub budget: &'a Budget,
    /// Models and pause policy.
    pub pool: &'a PoolConfig,
    /// The data-side gate.
    pub gate: &'a CheatGate,
    /// Transport retries per request.
    pub max_retries: u32,
    /// Their backoff base, ms.
    pub backoff_base_ms: u64,
    /// Failed or rejected answers per item before it is abandoned.
    pub max_attempts: u32,
}

/// How a generation run ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    /// Every item is completed or abandoned; `DONE.json` is written.
    Done,
    /// A budget or quota is spent: rerun at `until_unix_ms`.
    Paused {
        /// When a rerun can make progress.
        until_unix_ms: u64,
        /// Why.
        reason: String,
    },
}

/// What a run did, for the CLI's JSON line.
#[derive(Debug, Clone)]
pub struct Summary {
    /// How it ended.
    pub outcome: Outcome,
    /// Items in the curriculum.
    pub items: usize,
    /// Items with a trace on disk.
    pub completed: usize,
    /// Items given up on.
    pub abandoned: usize,
    /// Traces written this run.
    pub served: usize,
    /// Requests this run.
    pub requests: usize,
    /// Rate-limit events this run.
    pub rate_limit_events: usize,
}

impl Summary {
    /// The summary as JSON.
    pub fn to_json(&self) -> Value {
        let (state, until, reason) = match &self.outcome {
            Outcome::Done => ("done", None, None),
            Outcome::Paused {
                until_unix_ms,
                reason,
            } => ("paused", Some(*until_unix_ms), Some(reason.clone())),
        };
        json!({
            "state": state,
            "paused_until_unix_ms": until,
            "reason": reason,
            "items": self.items,
            "completed": self.completed,
            "abandoned": self.abandoned,
            "served_this_run": self.served,
            "requests_this_run": self.requests,
            "rate_limit_events_this_run": self.rate_limit_events,
        })
    }
}

/// The trace file of a domain.
pub fn traces_path(run_dir: &Path, domain: &DomainRef) -> PathBuf {
    super::teacher_dir(run_dir, domain).join("traces.jsonl")
}

/// The scanner family for a contract language key.
pub fn snippet_language_for_key(key: &str) -> SnippetLanguage {
    let name = match key {
        "js_ts" => "javascript",
        "assembly_x86_64" | "web" => return SnippetLanguage::Other,
        other => other,
    };
    crate::polyglot::Lang::from_name(name).map_or(SnippetLanguage::Other, |l| l.snippet_family())
}

struct DomainHooks<'a> {
    budget: &'a Budget,
    domain: String,
    by_trace: HashMap<String, &'a Item>,
    attempts: AttemptLedger,
    attempts_path: PathBuf,
    rejects_path: PathBuf,
    allowance: usize,
}

impl GenerationHooks for DomainHooks<'_> {
    fn build_request(&self, model: &str, prompt: &TracePrompt) -> ChatRequest {
        let system = self
            .by_trace
            .get(&prompt.id())
            .map_or_else(String::new, |item| item.system.clone());
        ChatRequest {
            model: model.to_string(),
            messages: vec![
                ChatMessage::system(system),
                ChatMessage::user(prompt.prompt.clone()),
            ],
            temperature: Some(TEMPERATURE),
            max_tokens: prompt.max_tokens,
        }
    }

    fn snippet_language(&self, prompt: &TracePrompt) -> SnippetLanguage {
        match self.by_trace.get(&prompt.id()) {
            Some(item) if item.answer_format == "code" => snippet_language_for_key(&item.key),
            _ => SnippetLanguage::Other,
        }
    }

    fn request_allowance(&self) -> Option<usize> {
        Some(self.allowance)
    }

    fn admit(&mut self, prompt: &TracePrompt, now_unix_ms: u64) -> Result<Admission> {
        let prompt_tokens = u64::try_from(prompt.prompt.len() / 3).unwrap_or(u64::MAX / 4);
        let need = prompt_tokens.saturating_add(u64::from(prompt.max_tokens));
        Ok(match self.budget.check(&self.domain, need, now_unix_ms)? {
            Some(spent) => Admission::Stop {
                reason: spent.reason,
                resume_at_unix_ms: Some(spent.resets_at_unix_ms),
            },
            None => Admission::Proceed,
        })
    }

    fn on_request(&mut self, prompt: &TracePrompt, model: &str, now_unix_ms: u64) -> Result<()> {
        // Admission is by domain and time: this adapter is constructed for one
        // domain, and prompt/model are recorded by the reply/failure paths.
        _ = prompt;
        _ = model;
        self.budget.charge_request(&self.domain, now_unix_ms)
    }

    fn on_reply(&mut self, prompt: &TracePrompt, usage: &Usage, now_unix_ms: u64) -> Result<()> {
        let billed = if usage.total_tokens > 0 {
            u64::from(usage.total_tokens)
        } else if usage.prompt_tokens > 0 || usage.completion_tokens > 0 {
            u64::from(usage.prompt_tokens) + u64::from(usage.completion_tokens)
        } else {
            // Unreported usage is charged at the cap: over-counting pauses
            // early, under-counting would overspend the account.
            u64::from(prompt.max_tokens)
        };
        self.budget.charge_tokens(&self.domain, billed, now_unix_ms)
    }

    fn on_failed(&mut self, prompt: &TracePrompt, reason: &str, now: u64) -> Result<()> {
        _ = now; // the failure entry records the reason, not a timestamp
        let id = prompt.id();
        let item = self
            .by_trace
            .get(&id)
            .map_or_else(String::new, |i| i.id.clone());
        let entry = self.attempts.items.entry(id).or_default();
        entry.item = item;
        entry.failures = entry.failures.saturating_add(1);
        entry.last = reason.chars().take(300).collect();
        self.attempts.save(&self.attempts_path)
    }

    fn on_rejected(&mut self, prompt: &TracePrompt, reasons: &[String], now: u64) -> Result<()> {
        let id = prompt.id();
        let item = self
            .by_trace
            .get(&id)
            .map_or_else(String::new, |i| i.id.clone());
        let entry = self.attempts.items.entry(id.clone()).or_default();
        entry.item = item.clone();
        entry.rejections = entry.rejections.saturating_add(1);
        entry.last = format!("rejected: {}", reasons.join(", "));
        self.attempts.save(&self.attempts_path)?;
        super::append_jsonl(
            &self.rejects_path,
            &json!({"trace_id": id, "item": item, "stage": "generate", "reasons": reasons,
                    "at": crate::ratelimit::format_unix_ms(now)}),
        )
    }

    fn on_written(&mut self, record: &TraceRecord, now: u64) -> Result<()> {
        _ = record;
        _ = now;
        Ok(())
    }
}

/// The trace ids already on disk.
fn completed_ids(path: &Path) -> Result<BTreeSet<String>> {
    Ok(super::read_jsonl_values(path)?
        .iter()
        .filter_map(|v| v.get("id").and_then(Value::as_str).map(str::to_string))
        .collect())
}

/// Generate (or resume) one domain's traces. Loops until every item is
/// completed or abandoned, or a budget, quota or the idle bound pauses it.
pub fn generate_domain(
    backend: &dyn ChatBackend,
    env: &dyn RunEnv,
    config: &Config<'_>,
) -> Result<Summary> {
    let dir = super::teacher_dir(config.run_dir, config.domain);
    std::fs::create_dir_all(&dir).with_context(|| format!("create {}", dir.display()))?;
    let out = dir.join("traces.jsonl");
    let attempts_path = dir.join("attempts.json");
    let mut order: Vec<&Item> = config.items.iter().collect();
    // Interleave task kinds so a partial day still covers every kind.
    order.sort_by(|a, b| (a.index, &a.task_kind, &a.id).cmp(&(b.index, &b.task_kind, &b.id)));
    let by_trace: HashMap<String, &Item> = order.iter().map(|i| (i.trace_id.clone(), *i)).collect();
    let max_requests = config
        .items
        .len()
        .saturating_mul(usize::try_from(config.max_attempts.max(1)).unwrap_or(1))
        .saturating_mul(
            usize::try_from(config.max_retries)
                .unwrap_or(0)
                .saturating_add(1),
        )
        .saturating_mul(2)
        .saturating_add(16);
    let settings = GenerationSettings {
        budget: TraceBudget { max_requests },
        gate: config.gate,
        pool: config.pool,
        max_retries: config.max_retries,
        backoff_base_ms: config.backoff_base_ms,
    };
    let domain_id = config.domain.id();
    let mut served = 0usize;
    let mut requests = 0usize;
    let mut rate_limit_events = 0usize;
    let max_passes = config.max_attempts.max(1).saturating_add(1);
    let mut pass = 0u32;
    loop {
        pass += 1;
        let attempts = AttemptLedger::load(&attempts_path)?;
        let done = completed_ids(&out)?;
        let pending: Vec<TracePrompt> = order
            .iter()
            .filter(|i| {
                !done.contains(&i.trace_id) && attempts.spent(&i.trace_id) < config.max_attempts
            })
            .map(|i| i.trace_prompt())
            .collect();
        let abandoned = order
            .iter()
            .filter(|i| {
                !done.contains(&i.trace_id) && attempts.spent(&i.trace_id) >= config.max_attempts
            })
            .count();
        let summary = |outcome: Outcome, completed: usize, counts: (usize, usize, usize)| Summary {
            outcome,
            items: order.len(),
            completed,
            abandoned,
            served: counts.0,
            requests: counts.1,
            rate_limit_events: counts.2,
        };
        let completed = order.iter().filter(|i| done.contains(&i.trace_id)).count();
        if pending.is_empty() {
            write_done(
                &dir,
                &domain_id,
                order.len(),
                completed,
                &attempts,
                config.max_attempts,
                env.now_unix_ms(),
            )?;
            return Ok(summary(
                Outcome::Done,
                completed,
                (served, requests, rate_limit_events),
            ));
        }
        if pass > max_passes {
            // Unreachable in practice (each pass charges an attempt to every
            // item it does not complete); a guard against a backend that
            // neither answers nor fails.
            let until = env.now_unix_ms().saturating_add(15 * 60 * 1_000);
            return Ok(summary(
                Outcome::Paused {
                    until_unix_ms: until,
                    reason: format!(
                        "{} items made no progress in {max_passes} passes",
                        pending.len()
                    ),
                },
                completed,
                (served, requests, rate_limit_events),
            ));
        }
        let allowance = usize::try_from(
            config
                .budget
                .remaining_requests(&domain_id, env.now_unix_ms())?,
        )
        .unwrap_or(usize::MAX);
        let mut hooks = DomainHooks {
            budget: config.budget,
            domain: domain_id.clone(),
            by_trace: by_trace.clone(),
            attempts,
            attempts_path: attempts_path.clone(),
            rejects_path: dir.join("rejects.jsonl"),
            allowance,
        };
        let report = generate_resumable_with(backend, env, &pending, &out, &settings, &mut hooks)?;
        served += report.served;
        requests += report.requests_this_run;
        rate_limit_events += report.rate_limit_events;
        if let Some(reason) = report.stopped.clone() {
            let until = report
                .resume_at_unix_ms
                .unwrap_or_else(|| env.now_unix_ms().saturating_add(60 * 60 * 1_000));
            let completed = completed_ids(&out)?
                .iter()
                .filter(|id| by_trace.contains_key(*id))
                .count();
            return Ok(summary(
                Outcome::Paused {
                    until_unix_ms: until,
                    reason,
                },
                completed,
                (served, requests, rate_limit_events),
            ));
        }
        if report.skipped_budget > 0 {
            let now = env.now_unix_ms();
            let completed = completed_ids(&out)?
                .iter()
                .filter(|id| by_trace.contains_key(*id))
                .count();
            if let Some(spent) = config.budget.check(&domain_id, 0, now)? {
                return Ok(summary(
                    Outcome::Paused {
                        until_unix_ms: spent.resets_at_unix_ms,
                        reason: spent.reason,
                    },
                    completed,
                    (served, requests, rate_limit_events),
                ));
            }
            if config.budget.remaining_requests(&domain_id, now)? == 0 {
                let until = now + crate::ratelimit::ms_until_next_utc_midnight(now);
                return Ok(summary(
                    Outcome::Paused {
                        until_unix_ms: until,
                        reason: "the daily request budget is spent".to_string(),
                    },
                    completed,
                    (served, requests, rate_limit_events),
                ));
            }
        }
    }
}

fn write_done(
    dir: &Path,
    domain: &str,
    items: usize,
    completed: usize,
    attempts: &AttemptLedger,
    max_attempts: u32,
    now: u64,
) -> Result<()> {
    let abandoned: Vec<Value> = attempts
        .items
        .iter()
        .filter(|(_, a)| a.failures.saturating_add(a.rejections) >= max_attempts)
        .map(|(id, a)| json!({"trace_id": id, "item": a.item, "last": a.last}))
        .collect();
    super::write_json(
        &dir.join("DONE.json"),
        &json!({
            "format": GENERATE_FORMAT,
            "domain": domain,
            "items": items,
            "completed": completed,
            "abandoned": abandoned,
            "finished_at": crate::ratelimit::format_unix_ms(now),
        }),
    )
}
