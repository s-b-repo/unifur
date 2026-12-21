//! Per-day, per-domain request and token budgets for teacher generation.
//!
//! One JSON ledger per UTC day (`<dir>/<YYYY-MM-DD>.json`) counts requests
//! (reserved *before* each send, like the trace journal, so a crash can only
//! over-count) and billed tokens, in total and per domain. Every update is a
//! read-modify-write under an exclusive lock on `<dir>/.lock`, so two
//! generation processes sharing a run directory cannot lose each other's
//! counts. The ledger resets at UTC midnight; a spent budget is a *pause*
//! until then, never a failure.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};

/// Ledger format tag.
pub const LEDGER_FORMAT: &str = "specialist-budget/1";

/// Default requests per UTC day across every domain. Sized for the NVIDIA
/// NIM free tier: about 40 requests a minute is the documented cap, but with
/// sequential requests to large open-weight teachers latency is the real
/// limit, and this leaves headroom for other users of the same key.
pub const DEFAULT_DAILY_REQUESTS: u64 = 4_000;
/// Default billed tokens per UTC day across every domain.
pub const DEFAULT_DAILY_TOKENS: u64 = 8_000_000;
/// Default requests per UTC day for one domain.
pub const DEFAULT_DOMAIN_DAILY_REQUESTS: u64 = 400;
/// Default billed tokens per UTC day for one domain.
pub const DEFAULT_DOMAIN_DAILY_TOKENS: u64 = 800_000;

/// The caps. Zero disables a cap.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Limits {
    /// Requests per day, all domains.
    #[serde(default)]
    pub daily_requests: u64,
    /// Tokens per day, all domains.
    #[serde(default)]
    pub daily_tokens: u64,
    /// Requests per day, one domain.
    #[serde(default)]
    pub domain_daily_requests: u64,
    /// Tokens per day, one domain.
    #[serde(default)]
    pub domain_daily_tokens: u64,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            daily_requests: DEFAULT_DAILY_REQUESTS,
            daily_tokens: DEFAULT_DAILY_TOKENS,
            domain_daily_requests: DEFAULT_DOMAIN_DAILY_REQUESTS,
            domain_daily_tokens: DEFAULT_DOMAIN_DAILY_TOKENS,
        }
    }
}

/// Counts for one scope.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Spent {
    /// Requests reserved.
    #[serde(default)]
    pub requests: u64,
    /// Tokens billed.
    #[serde(default)]
    pub tokens: u64,
}

/// One day's ledger.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DayLedger {
    /// [`LEDGER_FORMAT`].
    #[serde(default)]
    pub format: String,
    /// `YYYY-MM-DD` (UTC).
    #[serde(default)]
    pub day: String,
    /// Every domain together.
    #[serde(default)]
    pub total: Spent,
    /// Per `box/key`.
    #[serde(default)]
    pub by_domain: BTreeMap<String, Spent>,
}

/// The ledger directory and the caps.
#[derive(Debug, Clone)]
pub struct Budget {
    dir: PathBuf,
    limits: Limits,
}

/// Why the budget says stop.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Exhausted {
    /// Which cap.
    pub reason: String,
    /// The next UTC midnight (Unix ms).
    pub resets_at_unix_ms: u64,
}

impl Budget {
    /// A budget over the ledger directory `dir` (created when absent).
    pub fn new(dir: &Path, limits: Limits) -> Result<Self> {
        std::fs::create_dir_all(dir)
            .with_context(|| format!("create budget ledger directory {}", dir.display()))?;
        Ok(Self {
            dir: dir.to_path_buf(),
            limits,
        })
    }

    /// The caps.
    pub fn limits(&self) -> Limits {
        self.limits
    }

    fn day_path(&self, now_unix_ms: u64) -> PathBuf {
        self.dir
            .join(format!("{}.json", super::utc_day(now_unix_ms)))
    }

    /// Run `f` on today's ledger under the directory lock, saving it when
    /// `f` changed it.
    fn with_ledger<T>(&self, now_unix_ms: u64, f: impl FnOnce(&mut DayLedger) -> T) -> Result<T> {
        let lock_path = self.dir.join(".lock");
        let lock = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(&lock_path)
            .with_context(|| format!("open budget lock {}", lock_path.display()))?;
        lock.lock()
            .with_context(|| format!("lock budget ledger {}", lock_path.display()))?;
        let path = self.day_path(now_unix_ms);
        let mut ledger = match std::fs::read_to_string(&path) {
            Ok(text) => serde_json::from_str::<DayLedger>(&text).with_context(|| {
                format!(
                    "budget ledger {} is corrupt; repair or delete it (deleting forgets today's spend)",
                    path.display()
                )
            })?,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => DayLedger {
                format: LEDGER_FORMAT.to_string(),
                day: super::utc_day(now_unix_ms),
                ..DayLedger::default()
            },
            Err(err) => {
                return Err(err).with_context(|| format!("read budget ledger {}", path.display()))
            }
        };
        let before = ledger.clone();
        let out = f(&mut ledger);
        if ledger != before {
            let text = serde_json::to_string_pretty(&ledger).context("serialize budget ledger")?;
            crate::interop::write_atomic(&path, text.as_bytes())?;
        }
        lock.unlock()
            .with_context(|| format!("unlock budget ledger {}", lock_path.display()))?;
        Ok(out)
    }

    /// Today's ledger as it stands.
    pub fn today(&self, now_unix_ms: u64) -> Result<DayLedger> {
        self.with_ledger(now_unix_ms, |l| l.clone())
    }

    /// Requests `domain` may still send today (the smaller of its own and the
    /// global remainder; `u64::MAX` when uncapped).
    pub fn remaining_requests(&self, domain: &str, now_unix_ms: u64) -> Result<u64> {
        let limits = self.limits;
        self.with_ledger(now_unix_ms, |l| {
            let spent = l.by_domain.get(domain).copied().unwrap_or_default(); // audit-allow: an absent Option uses its existing default value; this does not discard a Result
            remaining(limits.daily_requests, l.total.requests)
                .min(remaining(limits.domain_daily_requests, spent.requests))
        })
    }

    /// Stop when either request cap is spent, or when a prompt costing up to
    /// `need_tokens` would exceed either token cap.
    pub fn check(
        &self,
        domain: &str,
        need_tokens: u64,
        now_unix_ms: u64,
    ) -> Result<Option<Exhausted>> {
        let limits = self.limits;
        let resets = now_unix_ms + crate::ratelimit::ms_until_next_utc_midnight(now_unix_ms);
        self.with_ledger(now_unix_ms, |l| {
            let spent = l.by_domain.get(domain).copied().unwrap_or_else(|| { Default::default() });
            let reason = if remaining(limits.daily_requests, l.total.requests) == 0 {
                Some(format!(
                    "the daily request budget ({}) is spent",
                    limits.daily_requests
                ))
            } else if remaining(limits.domain_daily_requests, spent.requests) == 0 {
                Some(format!(
                    "the daily request budget of {domain} ({}) is spent",
                    limits.domain_daily_requests
                ))
            } else if remaining(limits.daily_tokens, l.total.tokens) < need_tokens {
                Some(format!(
                    "the daily token budget ({}) cannot cover another prompt of up to {need_tokens} tokens",
                    limits.daily_tokens
                ))
            } else if remaining(limits.domain_daily_tokens, spent.tokens) < need_tokens {
                Some(format!(
                    "the daily token budget of {domain} ({}) cannot cover another prompt of up to \
                     {need_tokens} tokens",
                    limits.domain_daily_tokens
                ))
            } else {
                None
            };
            reason.map(|reason| Exhausted {
                reason,
                resets_at_unix_ms: resets,
            })
        })
    }

    /// Reserve one request for `domain`.
    pub fn charge_request(&self, domain: &str, now_unix_ms: u64) -> Result<()> {
        self.with_ledger(now_unix_ms, |l| {
            l.total.requests += 1;
            l.by_domain.entry(domain.to_string()).or_default().requests += 1;
        })
    }

    /// Record `tokens` billed to `domain`.
    pub fn charge_tokens(&self, domain: &str, tokens: u64, now_unix_ms: u64) -> Result<()> {
        ensure!(tokens < u64::MAX / 2, "implausible token count {tokens}");
        if tokens == 0 {
            return Ok(());
        }
        self.with_ledger(now_unix_ms, |l| {
            l.total.tokens += tokens;
            l.by_domain.entry(domain.to_string()).or_default().tokens += tokens;
        })
    }
}

fn remaining(cap: u64, spent: u64) -> u64 {
    if cap == 0 {
        u64::MAX
    } else {
        cap.saturating_sub(spent)
    }
}
