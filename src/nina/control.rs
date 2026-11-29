//! Operator-owned control for mutation, one-time approval and cancellation.
//!
//! Keep this directory and the signing key outside the inference worker's
//! write access. An agent may receive one signed approval for a reviewed call.

use std::fs::{self, File, OpenOptions};
use std::path::Path;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use super::{canonical_bytes, ChainedLog, NinaPaths};
use crate::policy::{hex, hmac_sha256, unhex, Key};

pub(super) const MAX_TRAIN_STEPS: usize = 10_000;
pub(super) const MAX_TRAIN_BYTES: u64 = 128 * 1024 * 1024;
pub(super) const MAX_QUEUED_JOBS: usize = 16;
const MAX_APPROVAL_SECS: u64 = 300;
const APPROVAL_DOMAIN: &[u8] = b"nina:operator-approval:v1\0";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Claims {
    audience: String,
    tool: String,
    arguments_sha256: String,
    nonce: String,
    expires: u64,
}

/// A signature binds one operator approval to a server root and concrete call.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ActionApproval {
    claims: Claims,
    signature: String,
}

fn signing_bytes(claims: &Claims) -> Result<Vec<u8>> {
    let mut bytes = APPROVAL_DOMAIN.to_vec();
    bytes.extend(serde_json::to_vec(claims)?);
    Ok(bytes)
}

fn now() -> Result<u64> {
    Ok(SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs())
}

fn audience(paths: &NinaPaths) -> Result<String> {
    let path = paths
        .root()
        .canonicalize()
        .context("resolve the NINA root")?;
    Ok(hex(&Sha256::digest(path.as_os_str().as_encoded_bytes())))
}

fn arguments_digest(args: &Value) -> String {
    hex(&Sha256::digest(canonical_bytes(args)))
}

/// Load a private key from an operator-owned regular file.
pub fn load_key(path: &Path) -> Result<Key> {
    let text = read_private_file(path, 256)?;
    let bytes = unhex(text.trim())?;
    ensure!(
        bytes.len() == 32,
        "operator key must contain 32 bytes in hex"
    );
    Key::from_bytes(bytes)
}

pub(super) fn read_private_file(path: &Path, limit: u64) -> Result<String> {
    use std::io::Read;
    let metadata = path.symlink_metadata().context("stat the operator key")?;
    ensure!(metadata.is_file(), "operator key must be a regular file");
    let file = File::open(path).context("open the operator key")?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let opened = file.metadata()?;
        ensure!(
            opened.dev() == metadata.dev()
                && opened.ino() == metadata.ino()
                && opened.mode() & 0o077 == 0,
            "operator key must be private (0600 or stricter)"
        );
    }
    let mut text = String::new();
    file.take(limit + 1).read_to_string(&mut text)?;
    ensure!(
        text.len() as u64 <= limit,
        "private file exceeds its byte budget"
    );
    Ok(text)
}

/// Issue a short-lived approval from the local operator command.
pub fn issue(
    paths: &NinaPaths,
    key: &Key,
    tool: &str,
    args: &Value,
    ttl: u64,
) -> Result<ActionApproval> {
    ensure!(
        super::requires_operator(tool),
        "unknown or read-only operator tool {tool}"
    );
    ensure!(args.is_object(), "operator arguments must be a JSON object");
    ensure!(
        (1..=MAX_APPROVAL_SECS).contains(&ttl),
        "approval lifetime must be 1 to 300 seconds"
    );
    check_running(paths)?;
    let claims = Claims {
        audience: audience(paths)?,
        tool: tool.to_string(),
        arguments_sha256: arguments_digest(args),
        nonce: hex(&rand::random::<[u8; 16]>()),
        expires: now()?
            .checked_add(ttl)
            .context("approval expiry overflow")?,
    };
    let signature = hex(&hmac_sha256(key.bytes(), &signing_bytes(&claims)?));
    Ok(ActionApproval { claims, signature })
}

fn ensure_directory(paths: &NinaPaths) -> Result<()> {
    let dir = paths.control_dir();
    let mut builder = fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.recursive(true).create(&dir)?;
    let metadata = dir.symlink_metadata()?;
    ensure!(metadata.is_dir(), "NINA control must be a real directory");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        ensure!(
            metadata.permissions().mode() & 0o077 == 0,
            "NINA control directory must be private (0700)"
        );
    }
    Ok(())
}

/// Block every new action when the operator stop marker is present.
pub fn check_running(paths: &NinaPaths) -> Result<()> {
    match paths.stop_file().symlink_metadata() {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Ok(_) => anyhow::bail!("NINA was stopped by the operator"),
        Err(error) => Err(error).context("check the NINA stop marker"),
    }
}

/// Revoke dispatch and cancel work in this run. Use a fresh run root to start
/// another queue. This leaves old approvals and queued jobs revoked.
pub fn stop(paths: &NinaPaths) -> Result<()> {
    ensure_directory(paths)?;
    match OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(paths.stop_file())
    {
        Ok(file) => file.sync_all().context("sync the operator stop marker")?,
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => (),
        Err(error) => return Err(error).context("create the operator stop marker"),
    }
    File::open(paths.control_dir())?.sync_all()?;
    Ok(())
}

/// Serialize mutating MCP calls across processes. A separate marker allows
/// Stop to revoke a running job while a caller holds this lock.
pub(super) fn mutation_lock(paths: &NinaPaths) -> Result<File> {
    ensure_directory(paths)?;
    let file = OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(paths.control_dir().join("mutation.lock"))?;
    file.lock().context("serialize NINA operator actions")?;
    check_running(paths)?;
    Ok(file)
}

pub(super) fn authorize(
    paths: &NinaPaths,
    key: &Key,
    tool: &str,
    args: &Value,
    approval: ActionApproval,
) -> Result<()> {
    check_running(paths)?;
    let current = now()?;
    let claims = approval.claims;
    ensure!(
        claims.audience == audience(paths)?
            && claims.tool == tool
            && claims.arguments_sha256 == arguments_digest(args)
            && claims.expires > current
            && claims.expires - current <= MAX_APPROVAL_SECS,
        "approval does not match this call, root or time window"
    );
    let actual = unhex(&approval.signature)?;
    let expected = hmac_sha256(key.bytes(), &signing_bytes(&claims)?);
    ensure!(
        actual.len() == expected.len()
            && actual
                .iter()
                .zip(expected)
                .fold(0u8, |diff, (a, b)| diff | (a ^ b))
                == 0,
        "invalid operator signature"
    );
    ensure!(
        claims.nonce.len() == 32 && claims.nonce.bytes().all(|b| b.is_ascii_hexdigit()),
        "invalid approval ID"
    );

    let file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(paths.control_dir().join(format!("used-{}", claims.nonce)))
        .context("claim the approval once")?;
    file.sync_all()?;
    File::open(paths.control_dir())?.sync_all()?;

    let audit = paths.control_dir().join("intent.jsonl");
    if audit.try_exists()? {
        ChainedLog::verify(&audit).context("verify the operator intent log before dispatch")?;
    }
    ChainedLog::open(audit)?.append(&json!({
        "event": "dispatch.intent", "tool": tool, "operator": key.id(),
        "approval_id": claims.nonce, "arguments_sha256": claims.arguments_sha256,
    }))?;
    File::open(paths.control_dir())?.sync_all()?;
    check_running(paths)
}

pub(super) fn dataset(paths: &NinaPaths, input: &str) -> Result<std::path::PathBuf> {
    let allowed = paths
        .root()
        .join("datasets")
        .canonicalize()
        .context("resolve the approved datasets directory")?;
    ensure!(
        allowed.starts_with(paths.root().canonicalize()?),
        "datasets directory must be within the NINA root"
    );
    let path = Path::new(input)
        .canonicalize()
        .with_context(|| format!("resolve the requested dataset {input:?}"))?;
    let metadata = path.metadata()?;
    ensure!(
        path.starts_with(&allowed) && metadata.is_file(),
        "dataset must be a regular file in the NINA datasets directory"
    );
    ensure!(
        metadata.len() <= MAX_TRAIN_BYTES,
        "dataset exceeds the NINA byte budget"
    );
    Ok(path)
}

pub(super) struct JobBudget<'a> {
    paths: &'a NinaPaths,
    started: Instant,
}

impl<'a> JobBudget<'a> {
    pub(super) fn new(paths: &'a NinaPaths) -> Self {
        Self {
            paths,
            started: Instant::now(),
        }
    }

    pub(super) fn check(&self) -> Result<()> {
        check_running(self.paths)?;
        ensure!(
            self.started.elapsed() < Duration::from_secs(3600),
            "NINA job exceeded its one-hour wall-time budget"
        );
        Ok(())
    }
}
