//! Per-domain specialist teacher data: curriculum, resumable generation,
//! sandboxed verification and packs, keyed by the specialists-wave domain
//! contract (`domains-v1.json`).
//!
//! The stages, each idempotent and resumable, are what the durable queue
//! (`triskele tools/specialist_queue.py`) runs as `generate-…`, `verify-…`
//! and `pack-<box>-<key>` jobs:
//!
//! 1. [`curriculum`] — a seeded prompt set per domain over the contract's
//!    task kinds. Item ids are pure functions of (domain, kind, index, seed),
//!    so growing the curriculum only appends. Security fields follow the
//!    contract's `data_policy`: `offensive_research` items are framed as
//!    CTF / lab / authorized-engagement analysis and methodology, and every
//!    prompt passes [`policy`]'s exclusion filter. Prompts are decontaminated
//!    against the eval sets with [`crate::codegen_eval`]'s n-gram index, and
//!    the train/validation split is by topic family, audited with
//!    [`crate::provenance::family`].
//! 2. [`generate`] — teacher traces through
//!    [`crate::teacher::generate_resumable_with`] (NIM, OpenRouter or a custom
//!    OpenAI-compatible endpoint; never an Anthropic model, see the contract's
//!    `data_policy.teachers`), under per-day and per-domain request and token
//!    budgets ([`budget`]). An exhausted budget or quota ends the run as
//!    *paused until* a time, which the CLI turns into exit code 75 and a last
//!    stdout line `{"paused_until_unix": N}` (the job contract).
//! 3. [`verification`] — each trace is compiled or run in a no-network bubblewrap
//!    sandbox with time, memory and process limits ([`sandbox`]) at the
//!    contract's verification level, scanned for secrets (redacted with
//!    [`crate::cheat::redact_secrets`]), scanned by AntiCheat, filtered by the
//!    offensive-content policy and decontaminated. Every decision is a
//!    [`crate::provenance::review::DecisionRecord`]; rejects are quarantined
//!    with their reasons.
//! 4. [`pack`] — per-domain `train.jsonl` / `validation.jsonl` in the
//!    trainer's trace format ([`crate::student::LanguageBatch`]), a
//!    provenance lock ([`crate::provenance::rebuild::lock_dir`]) and a
//!    coverage report.
//!
//! Domains are addressed by the contract's string keys (`coding/ruby`,
//! `cybersecurity/ctf_web`), never by [`crate::student::CodeLanguage`], so this
//! module does not depend on which registry variants a build has.

pub mod budget;
pub mod contract;
pub mod curriculum;
pub mod generate;
pub mod pack;
pub mod policy;
pub mod sandbox;
pub mod verification;

#[cfg(test)]
mod tests;

pub use contract::{Contract, Domain, DomainRef, VerifyLevel};

use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::Context;

/// Where a domain's curriculum lives under the run directory.
pub fn curriculum_dir(run_dir: &Path, domain: &DomainRef) -> PathBuf {
    run_dir
        .join("curriculum")
        .join(&domain.box_name)
        .join(&domain.key)
}

/// Where a domain's teacher traces, journal and attempt ledger live.
pub fn teacher_dir(run_dir: &Path, domain: &DomainRef) -> PathBuf {
    run_dir
        .join("teacher")
        .join(&domain.box_name)
        .join(&domain.key)
}

/// Where a domain's verification decisions live.
pub fn verified_dir(run_dir: &Path, domain: &DomainRef) -> PathBuf {
    run_dir
        .join("verified")
        .join(&domain.box_name)
        .join(&domain.key)
}

/// Where a domain's pack lives (`<run dir>/packs/<box>/<key>/`).
pub fn pack_dir(run_dir: &Path, domain: &DomainRef) -> PathBuf {
    run_dir
        .join("packs")
        .join(&domain.box_name)
        .join(&domain.key)
}

/// The shared daily budget ledger.
pub fn budget_dir(run_dir: &Path) -> PathBuf {
    run_dir.join("teacher").join("budget")
}

/// Read a JSONL file into values; a missing file is empty. A torn final line
/// (no newline, does not parse) is ignored: it is what an interrupted append
/// leaves, and the next append starts on a fresh line.
pub fn read_jsonl_values(path: &Path) -> anyhow::Result<Vec<serde_json::Value>> {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(err) => return Err(err).with_context(|| format!("read {}", path.display())),
    };
    let complete = text.ends_with('\n');
    let lines: Vec<&str> = text.lines().collect();
    let mut out = Vec::with_capacity(lines.len());
    for (n, line) in lines.iter().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        match serde_json::from_str(line) {
            Ok(value) => out.push(value),
            Err(err) if !complete && n + 1 == lines.len() => {
                _ = err; // an incomplete final line is a torn write, tolerated by contract
            }
            Err(err) => {
                return Err(err).with_context(|| {
                    format!("{} line {} is not valid JSON", path.display(), n + 1)
                })
            }
        }
    }
    Ok(out)
}

/// Append one JSON line and flush it to disk before returning. An
/// unterminated last line is completed with a newline when it parses, and
/// cut off when it does not (a torn line left by an interrupted append, the
/// same rule the teacher's trace file applies).
pub fn append_jsonl(path: &Path, value: &serde_json::Value) -> anyhow::Result<()> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).with_context(|| format!("create {}", parent.display()))?;
    }
    let needs_newline = match std::fs::read(path) {
        Ok(bytes) if bytes.last().is_some_and(|b| *b != b'\n') => {
            let cut = bytes
                .iter()
                .rposition(|b| *b == b'\n')
                .map_or(0, |at| at + 1);
            let tail_parses = bytes
                .get(cut..)
                .is_some_and(|tail| serde_json::from_slice::<serde_json::Value>(tail).is_ok());
            if !tail_parses {
                let keep = u64::try_from(cut).context("file offset overflows u64")?;
                std::fs::OpenOptions::new()
                    .write(true)
                    .open(path)
                    .and_then(|file| {
                        file.set_len(keep)?;
                        file.sync_all()
                    })
                    .with_context(|| format!("truncate the torn line of {}", path.display()))?;
            }
            tail_parses
        }
        Ok(_) => false,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => false,
        Err(err) => return Err(err).with_context(|| format!("read {}", path.display())),
    };
    let mut line = String::new();
    if needs_newline {
        line.push('\n');
    }
    line.push_str(&serde_json::to_string(value).context("serialize JSONL row")?);
    line.push('\n');
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .and_then(|mut file| {
            file.write_all(line.as_bytes())?;
            file.sync_data()
        })
        .with_context(|| format!("append to {}", path.display()))
}

/// Write a JSON value atomically, pretty-printed with a trailing newline.
pub fn write_json(path: &Path, value: &serde_json::Value) -> anyhow::Result<()> {
    crate::provenance::write_json(path, value)
}

/// The UTC calendar day (`YYYY-MM-DD`) of a Unix-ms time.
pub fn utc_day(now_unix_ms: u64) -> String {
    crate::ratelimit::format_unix_ms(now_unix_ms)
        .get(..10)
        .map_or_else(|| "1970-01-01".to_string(), str::to_string)
}

/// Lowercase hex SHA-256 of a string, truncated to `chars` characters.
pub fn short_hash(text: &str, chars: usize) -> String {
    let full = crate::provenance::sha256_hex(text.as_bytes());
    full.get(..chars.min(full.len()))
        .map_or_else(|| full.clone(), str::to_string)
}
