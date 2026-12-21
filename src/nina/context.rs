//! Read a one-turn working set from the operator-pinned Subnext executable.
//! The workspace's store belongs to Subnext. This caller streams the query
//! and discards the resulting evidence when the turn ends.

use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use anyhow::{ensure, Context, Result};
use serde::Deserialize;

use super::{control, NinaPaths};
use crate::interop::{ContextHit, CONTEXT_HIT_VERSION};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    binary: PathBuf,
    sha256: String,
}

fn valid_subnext_ref(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 128
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

fn valid_hit(hit: &ContextHit) -> bool {
    hit.version == CONTEXT_HIT_VERSION
        && valid_subnext_ref(&hit.id)
        && hit.text.len() <= 4096
        && hit.score.is_finite()
        && hit.provenance.source == "subnext"
        && (hit.provenance.path == hit.id
            || (hit.provenance.path.starts_with("s_") && valid_subnext_ref(&hit.provenance.path)))
}

/// Retrieve only from the field's scoped Subnext store. An unconfigured
/// workspace uses the original prompt.
pub fn retrieve(paths: &NinaPaths, field: &str, prompt: &str) -> Result<Vec<ContextHit>> {
    ensure!(
        prompt.len() <= 16_384,
        "Subnext query exceeds the byte budget"
    );
    super::validate_name(&format!("{field}/context"))?;
    control::check_running(paths)?;
    let config_path = paths.control_dir().join("subnext.json");
    if !config_path.try_exists()? || prompt.is_empty() {
        return Ok(Vec::new());
    }
    let config: Config = serde_json::from_str(&control::read_private_file(&config_path, 16_384)?)
        .context("read the operator's Subnext configuration")?;
    ensure!(
        config.binary.is_absolute(),
        "Subnext executable must be an absolute path"
    );
    ensure!(
        super::valid_checkpoint_hash(&config.sha256)
            && crate::checkpoint::file_sha256_hex(&config.binary)? == config.sha256,
        "Subnext executable does not match the operator's pin"
    );
    let root = paths.root().canonicalize()?;
    let store = root.join("subnext").join(field);
    ensure!(
        store.canonicalize()? == store,
        "Subnext store escapes its workspace field"
    );

    let mut child = Command::new(&config.binary)
        .args(["context-read", "--budget", "768", "--store"])
        .arg(store)
        .env_clear()
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .context("start the pinned Subnext responder")?;
    // Both ends of the exchange are bounded. Poll the child so Stop and a
    // blocked responder can never leave an inference request stuck here.
    let input = child.stdin.take().context("open Subnext request pipe")?;
    let output = child.stdout.take().context("open Subnext response pipe")?;
    let bytes = std::thread::scope(|scope| -> Result<Vec<u8>> {
        let send = scope.spawn(move || {
            let mut input = input;
            input.write_all(prompt.as_bytes())
        });
        let read = scope.spawn(move || {
            let mut data = Vec::new();
            output.take(65_537).read_to_end(&mut data)?;
            std::io::Result::Ok(data)
        });
        let start = Instant::now();
        let status = loop {
            let poll = control::check_running(paths).and_then(|()| {
                ensure!(
                    start.elapsed() < Duration::from_secs(2),
                    "Subnext retrieval timed out"
                );
                Ok(child.try_wait()?)
            });
            match poll {
                Ok(Some(status)) => break Ok(status),
                Ok(None) => std::thread::sleep(Duration::from_millis(10)),
                Err(err) => {
                    let killed = child.kill();
                    let reaped = child.wait();
                    if let Err(kill_err) = killed {
                        if reaped.is_err() {
                            break Err(err.context(format!("could not cancel Subnext: {kill_err}")));
                        }
                    }
                    break Err(err);
                }
            }
        };
        ensure!(status?.success(), "Subnext refused the context request");
        send.join()
            .map_err(|e| anyhow::anyhow!("Subnext request writer ended unexpectedly: {e:?}"))??;
        Ok(read
            .join()
            .map_err(|e| anyhow::anyhow!("Subnext response reader ended unexpectedly: {e:?}"))??)
    })?;
    ensure!(
        bytes.len() <= 65_536,
        "Subnext response exceeds the byte budget"
    );
    let hits: Vec<ContextHit> =
        serde_json::from_slice(&bytes).context("parse the Subnext working set")?;
    ensure!(
        hits.len() <= 8 && hits.iter().all(valid_hit),
        "invalid Subnext working set"
    );
    control::check_running(paths)?;
    Ok(hits)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interop::Provenance;

    #[test]
    fn valid_hit_accepts_node_self_and_evidence_span_provenance() {
        let state_hit = ContextHit {
            version: CONTEXT_HIT_VERSION,
            id: "clai_04ffbc98e025".to_string(),
            text: "state node".to_string(),
            score: 1.25,
            provenance: Provenance {
                source: "subnext".to_string(),
                path: "clai_04ffbc98e025".to_string(),
            },
        };
        assert!(valid_hit(&state_hit));

        let evidence_hit = ContextHit {
            version: CONTEXT_HIT_VERSION,
            id: "evid_db63606b90d8".to_string(),
            text: "evidence span".to_string(),
            score: 1.64,
            provenance: Provenance {
                source: "subnext".to_string(),
                path: "s_629f0455023d".to_string(),
            },
        };
        assert!(valid_hit(&evidence_hit));

        let bad_path = ContextHit {
            provenance: Provenance {
                source: "subnext".to_string(),
                path: "../etc/passwd".to_string(),
            },
            ..evidence_hit
        };
        assert!(!valid_hit(&bad_path));
    }
}
