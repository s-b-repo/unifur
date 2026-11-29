//! Classify run directories written with `nim_distill_low_memory --run-dir`.
//!
//! A heartbeat that says `running` is only believed while its process is
//! alive and the heartbeat is fresh. This prints one JSON line per run with
//! the derived state: `running`, `complete`, `failed`, `interrupted` (the
//! recorded process is gone, or its pid now names another process) or
//! `stale` (no heartbeat for longer than `--stale-after-secs`), the last
//! completed and last durable step, the run record's stop reason, and any
//! unpublished `.step-*` staging directory an interrupted checkpoint write
//! left beside the published ones.
//!
//! ```sh
//! cargo run --release --example run_status -- runs/window-a runs/window-b
//! ```

use std::{
    fs,
    path::{Path, PathBuf},
};

use anyhow::Result;
use clap::Parser;
use diffusionblocks::{
    checkpoint,
    experiment::run::{self as runs, Heartbeat, RunRecord},
};
use serde_json::{json, Value};

#[derive(Parser)]
struct Args {
    /// Run directories, or their `heartbeat.json` files.
    #[arg(required = true)]
    runs: Vec<PathBuf>,
    /// A running heartbeat older than this is stale.
    #[arg(long, default_value_t = 3600)]
    stale_after_secs: u64,
}

/// Hidden `.step-*` directories beside the last published checkpoint.
fn orphan_staging(last_checkpoint: Option<&str>) -> Result<Vec<String>> {
    let Some(out) = last_checkpoint
        .map(Path::new)
        .and_then(Path::parent)
        .and_then(Path::parent)
    else {
        return Ok(Vec::new());
    };
    if !out.is_dir() {
        return Ok(Vec::new());
    }
    let mut found = Vec::new();
    for entry in fs::read_dir(out)? {
        let entry = entry?;
        if entry.file_name().to_string_lossy().starts_with(".step-") {
            found.push(entry.path().display().to_string());
        }
    }
    found.sort();
    Ok(found)
}

fn status(path: &Path, stale_after_secs: u64) -> Result<Value> {
    let dir = if path.is_dir() {
        path.to_path_buf()
    } else {
        path.parent().map_or_else(PathBuf::new, Path::to_path_buf)
    };
    let heartbeat = Heartbeat::read(&Heartbeat::path(&dir))?;
    let status = runs::classify(
        &heartbeat,
        checkpoint::unix_now(),
        &runs::hostname(),
        runs::probe_process,
        stale_after_secs,
    );
    let record_path = RunRecord::path(&dir);
    let record = if record_path.exists() {
        Some(RunRecord::read(&record_path)?)
    } else {
        None
    };
    Ok(json!({
        "run_dir": dir,
        "status": status,
        "stop_reason": record.as_ref().map(|r| r.stop_reason.clone()),
        "label": record.as_ref().map(|r| r.label.clone()),
        "orphan_staging": orphan_staging(heartbeat.last_checkpoint.as_deref())?,
    }))
}

fn main() -> Result<()> {
    let args = Args::parse();
    for path in &args.runs {
        let line = match status(path, args.stale_after_secs) {
            Ok(line) => line,
            Err(err) => json!({"run_dir": path, "error": format!("{err:#}")}),
        };
        println!("{line}");
    }
    Ok(())
}
