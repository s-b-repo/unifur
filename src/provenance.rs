//! Data provenance controls for corpora and packs (research-2026 findings
//! D03, D04, D05, D07 and R03).
//!
//! Every function here reads files that already exist and writes new report
//! files; none changes an existing builder's output, and none loads a model.
//!
//! - [`inventory`] (D04): checks each entry of a staged download plan as
//!   `verified` (checksum matched), `found` (present, size matches, checksum
//!   not computed or not published), `partial` (size differs), `corrupt`
//!   (checksum differs) or `absent`, keeps planned bytes apart from present
//!   and verified bytes, writes a *named verified subset manifest*, and lets a
//!   fit or an ingest require that manifest
//!   ([`inventory::require_verified`]).
//! - [`rebuild`] (D03): pins a built corpus or pack (approved IDs per file and
//!   source, the digest of every packed file, and the ingest provenance:
//!   upstream revision, selection method and input digests) and compares a
//!   fresh rebuild with the pin.
//! - [`family`] (D05, R03): groups records into families by upstream
//!   project, document, revision-independent source identity, template and
//!   cross-source near-duplicates *before* the hash split, records each
//!   cross-source near-duplicate decision, and reports validation rows whose
//!   source is absent from training as their own stratum. It reuses the
//!   normalizers of [`crate::nina::science::audit`].
//! - [`review`] (D07): per-source keep, quarantine and reject counts with the
//!   reasons behind them, and a seeded, stratified verifier or human review
//!   queue with false-accept and false-reject fields and their estimates.
//!   AntiCheat itself is unchanged: this module reads its decisions.

use std::io::Read;
use std::path::Path;

use anyhow::{Context, Result};
use sha2::{Digest, Sha256};

pub mod family;
pub mod inventory;
pub mod rebuild;
pub mod review;

#[cfg(test)]
mod tests;

/// Lowercase hex SHA-256 of a byte string.
pub fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

/// Streaming SHA-256 and byte length of a file (large shards are never read
/// whole into memory).
pub fn sha256_file(path: &Path) -> Result<(u64, String)> {
    let mut file = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 1 << 20];
    let mut total = 0u64;
    loop {
        let read = file
            .read(&mut buffer)
            .with_context(|| format!("read {}", path.display()))?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
        total += read as u64; // audit-allow: a read length always fits in u64
    }
    Ok((total, format!("{:x}", hasher.finalize())))
}

/// Write a JSON value, pretty-printed with a trailing newline, atomically.
pub fn write_json(path: &Path, value: &serde_json::Value) -> Result<()> {
    let mut text = serde_json::to_string_pretty(value).context("serialize report")?;
    text.push('\n');
    crate::interop::write_atomic(path, text.as_bytes())
        .with_context(|| format!("write {}", path.display()))
}

/// Write JSON lines atomically.
pub fn write_jsonl<T: serde::Serialize>(path: &Path, rows: &[T]) -> Result<()> {
    let mut text = String::new();
    for row in rows {
        text.push_str(&serde_json::to_string(row).context("serialize JSONL row")?);
        text.push('\n');
    }
    crate::interop::write_atomic(path, text.as_bytes())
        .with_context(|| format!("write {}", path.display()))
}

/// Parse JSON lines into values, naming the line of any parse error.
pub fn read_jsonl_values(text: &str) -> Result<Vec<serde_json::Value>> {
    text.lines()
        .enumerate()
        .filter(|(_, line)| !line.trim().is_empty())
        .map(|(n, line)| {
            serde_json::from_str(line).with_context(|| format!("JSONL line {} is not JSON", n + 1))
        })
        .collect()
}

/// A rate with its Wilson 95% interval, as JSON (`null` rate when `n == 0`).
pub fn rate_json(k: usize, n: usize) -> serde_json::Value {
    let (low, high) = crate::nina::science::stats::wilson(k, n);
    let rate = if n == 0 {
        serde_json::Value::Null
    } else {
        serde_json::json!(k as f64 / n as f64) // audit-allow: counts far below 2^52
    };
    serde_json::json!({"k": k, "n": n, "rate": rate, "wilson95": [low, high]})
}
