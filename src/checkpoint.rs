//! Weight files and resumable training checkpoints.
//!
//! The filename embeds a *canonical content hash*: an ordered traversal of
//! every parameter tensor (shapes, dtypes, raw bytes) in struct-field
//! declaration order. Weights-only saves use that hash to deduplicate files.
//! Training checkpoints also identify a particular save so each model file
//! keeps its matching optimizer and training state.
//!
//! Why not hash the serialized file bytes? Burn records are keyed by randomly
//! generated `ParamId`s and stored in hash maps, so byte-identical weights
//! serialize to different bytes every run. The canonical hash ignores IDs and
//! container ordering while remaining sensitive to everything that affects
//! model behavior.
//!
//! Files themselves stay ordinary Burn msgpack checkpoints (loadable with
//! [`NamedMpkFileRecorder`]).

use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};

use anyhow::Context;
use burn::{
    module::{Module, ModuleVisitor, Param, Parameter},
    record::{FileRecorder, FullPrecisionSettings, NamedMpkFileRecorder, Record, Recorder},
    tensor::{backend::Backend, BasicOps, Bool, Int, Tensor, TensorKind},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// Number of hex characters kept from the sha256 digest in filenames
/// (64 bits of collision resistance, plenty for dedupe purposes).
const HASH_LEN: usize = 16;

type MpkRecorder = NamedMpkFileRecorder<FullPrecisionSettings>;

/// Disambiguates concurrent temp files within one process.
static TMP_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Serialize `module` into `dir` under a content-hashed filename.
///
/// Returns the final path. If a checkpoint with identical parameters already
/// exists, nothing is written and the existing file is reused.
pub fn save_content_addressed<B: Backend, M: Module<B>>(
    module: M,
    dir: &Path,
    stem: &str,
) -> anyhow::Result<PathBuf> {
    fs::create_dir_all(dir).with_context(|| format!("create dir {}", dir.display()))?;

    let ext = <MpkRecorder as FileRecorder<B>>::file_extension();
    let hash = canonical_hash_hex::<B, M>(&module);
    let final_path = dir.join(format!("{stem}-{}.{}", &hash[..HASH_LEN], ext));

    if !final_path.exists() {
        // The temp name is unique per process *and* per call: two concurrent
        // saves (an async save racing a synchronous one, say) must not write
        // the same path and rename each other's half-written file into place.
        let unique = TMP_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let tmp = dir.join(format!(".{stem}.{}.{unique}.tmp", std::process::id()));
        module
            .save_file(&tmp, &MpkRecorder::new())
            .map_err(|err| anyhow::anyhow!("serialize checkpoint: {err}"))?;
        // save_file appends the recorder extension via set_extension, which
        // *replaces* any existing suffix, so resolve the actual written path.
        let tmp = tmp.with_extension(ext);
        publish(&tmp, &final_path, dir)?;
    }
    Ok(final_path)
}

/// Publish a new training checkpoint without reusing another run's parameter
/// IDs or disturbing an existing optimizer record. The model filename is the
/// publication point and only appears after its sidecar is durable.
pub(crate) fn save_training_checkpoint<B: Backend, M: Module<B>>(
    model: &M,
    dir: &Path,
    stem: &str,
    prepare: impl FnOnce(StateFile, &Path) -> anyhow::Result<TrainState>,
) -> anyhow::Result<PathBuf> {
    fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
    let sequence = TMP_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let time = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .context("checkpoint clock is before the Unix epoch")?
        .as_nanos();
    let nonce = format!("{time:x}-{:x}-{sequence:x}", std::process::id());
    let staging = dir.join(format!(".checkpoint-{nonce}"));
    fs::create_dir(&staging).with_context(|| format!("stage {}", staging.display()))?;
    let staging = StagedCheckpoint(staging);

    let ext = <MpkRecorder as FileRecorder<B>>::file_extension();
    // Hashing also materializes the original parameters before cloning.
    let hash = canonical_hash_hex::<B, M>(model);
    let filename = format!("{stem}-{}-{nonce}.{ext}", &hash[..HASH_LEN]);
    let model_path = dir.join(&filename);
    let staged_model = staging.0.join(filename);
    model
        .clone()
        .save_file(&staged_model, &MpkRecorder::new())
        .map_err(|err| anyhow::anyhow!("serialize training checkpoint: {err}"))?;
    let mut model_file = model_entry(&staged_model)?;
    model_file.path = model_path.display().to_string();

    let staged_state = TrainState::dir_for(&staged_model);
    prepare(model_file, &staged_state)?.write(&staged_state)?;
    let state_dir = TrainState::dir_for(&model_path);
    fs::rename(&staged_state, &state_dir)
        .with_context(|| format!("publish {}", state_dir.display()))?;
    fs::File::open(dir)
        .and_then(|file| file.sync_all())
        .with_context(|| format!("flush checkpoint sidecar in {}", dir.display()))?;
    publish(&staged_model, &model_path, dir)?;
    Ok(model_path)
}

struct StagedCheckpoint(PathBuf);

impl Drop for StagedCheckpoint {
    fn drop(&mut self) {
        // Cleanup affects only this unpublished staging directory.
        if let Err(err) = fs::remove_dir_all(&self.0) {
            eprintln!(
                "remove checkpoint staging directory {}: {err}",
                self.0.display()
            );
        }
    }
}

/// Make a fully written temporary file durable, rename it over `dest`, and
/// make the rename durable.
///
/// Without the `fsync` before the rename, a crash shortly after it can leave
/// `dest` naming a zero-length or partial file -- and for a content-addressed
/// checkpoint that is worse than a lost write, because the dedupe in
/// [`save_content_addressed`] then sees the name, trusts it, and never writes
/// the real bytes again. The directory `fsync` after the rename is what makes
/// the new name itself survive the crash.
fn publish(tmp: &Path, dest: &Path, dir: &Path) -> anyhow::Result<()> {
    fs::File::open(tmp)
        .and_then(|file| file.sync_all())
        .with_context(|| format!("flush {} to disk", tmp.display()))?;
    fs::rename(tmp, dest)
        .with_context(|| format!("move {} to {}", tmp.display(), dest.display()))?;
    fs::File::open(dir)
        .and_then(|handle| handle.sync_all())
        .with_context(|| format!("flush directory {} to disk", dir.display()))
}

/// Save on a background thread (roadmap item 13.2): the training loop keeps
/// running while serialization and I/O complete.
///
/// The module is moved into the worker thread; join the handle before
/// relying on the file existing.
pub fn save_content_addressed_async<B, M>(
    module: M,
    dir: std::path::PathBuf,
    stem: &'static str,
) -> std::thread::JoinHandle<anyhow::Result<PathBuf>>
where
    B: Backend + 'static,
    B::Device: Send + Sync + 'static,
    M: Module<B> + Send + 'static,
{
    std::thread::spawn(move || save_content_addressed(module, &dir, stem))
}

/// Load a checkpoint into `module`.
pub fn load<B, M>(module: M, path: &Path, device: &B::Device) -> anyhow::Result<M>
where
    B: Backend,
    M: Module<B>,
{
    module
        .load_file(path, &MpkRecorder::new(), device)
        .map_err(|err| anyhow::anyhow!("load {}: {err}", path.display()))
}

/// Load several checkpoints into several modules, in a chosen execution mode.
///
/// Loading is the one part of a run that is embarrassingly parallel and
/// embarrassingly slow: each file is read and deserialized on its own, with no
/// shared state, and a sweep or an ensemble touches dozens of them. The
/// [`crate::blockexec::BlockExecMode`] selector decides whether that happens
/// one at a time, one thread per file, or on the persistent pool.
///
/// The mode is a performance decision only. Results come back in the order the
/// modules were given, and a failed load is an error naming its index, so a
/// caller cannot accidentally pair a model with the wrong weights because a
/// faster one finished first.
pub fn load_all<B, M>(
    modules: Vec<M>,
    paths: &[PathBuf],
    device: &B::Device,
    mode: crate::blockexec::BlockExecMode,
) -> anyhow::Result<Vec<M>>
where
    B: Backend,
    M: Module<B> + Send + Sync + 'static,
    B::Device: Send + Sync,
{
    anyhow::ensure!(
        !modules.is_empty(),
        "load_all needs at least one module to load into"
    );
    anyhow::ensure!(
        modules.len() == paths.len(),
        "load_all got {} modules for {} paths: pairing them by index is the whole \
         contract, and a length mismatch would pair a model with the wrong weights",
        modules.len(),
        paths.len()
    );

    let count = modules.len();
    let device = device.clone();
    let paths = paths.to_vec();
    // `modules` is consumed by the closure, which must be `'static` because a
    // pooled job outlives the call that queued it.
    //
    // Each job takes the module *at its own index*. Taking "the next one" from
    // a shared iterator paired module k with whichever path index happened to
    // lock first -- harmless only while every module has the same shape -- and
    // holding that lock across the load serialized every "parallel" mode.
    let modules = std::sync::Arc::new(std::sync::Mutex::new(
        modules.into_iter().map(Some).collect::<Vec<Option<M>>>(),
    ));
    mode.map(count, move |index| {
        let module = modules
            .lock()
            .map_err(|_| anyhow::anyhow!("the module table was poisoned by a failed load"))?
            .get_mut(index)
            .and_then(Option::take)
            .ok_or_else(|| anyhow::anyhow!("no module left at index {index}"))?;
        let path = paths
            .get(index)
            .ok_or_else(|| anyhow::anyhow!("no checkpoint path at index {index}"))?;
        load(module, path, &device)
            .with_context(|| format!("load checkpoint {index} from {}", path.display()))
    })
}

/// Most recently modified checkpoint in `dir` whose name starts with `stem`.
///
/// Content-addressed names carry no ordering of their own -- that is the point
/// of them -- so "latest" has to come from the filesystem's mtime.
pub fn latest_in_dir(dir: &Path, stem: &str) -> anyhow::Result<Option<PathBuf>> {
    if !dir.exists() {
        return Ok(None);
    }
    let ext = <MpkRecorder as FileRecorder<B32>>::file_extension();
    let mut best: Option<(std::time::SystemTime, PathBuf)> = None;
    for entry in fs::read_dir(dir).with_context(|| format!("read dir {}", dir.display()))? {
        let entry = entry?;
        let path = entry.path();
        let matches_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.starts_with(stem) && n.ends_with(&format!(".{ext}")));
        if !matches_name {
            continue;
        }
        let modified = entry.metadata()?.modified()?;
        if best.as_ref().is_none_or(|(t, _)| modified > *t) {
            best = Some((modified, path));
        }
    }
    Ok(best.map(|(_, p)| p))
}

/// The recorder's file extension does not depend on the backend, but the
/// trait method does; this alias pins one so callers need not.
type B32 = burn_ndarray::NdArray<f32>;

/// sha256 over a module's parameters, hex-encoded.
///
/// Public because the expert index records a per-expert hash so an inference
/// engine can tell whether the weights it holds are the ones the manifest
/// describes.
pub fn canonical_hash_hex<B: Backend, M: Module<B>>(module: &M) -> String {
    let mut hasher = ContentHasher::default();
    module.visit(&mut hasher);
    let digest = hasher.sha.finalize();
    let mut hex = String::with_capacity(digest.len() * 2);
    for byte in digest {
        hex.push_str(&format!("{byte:02x}"));
    }
    hex
}

/// Feeds every visited parameter (shape | dtype | bytes, in traversal order)
/// into a sha256 state.
#[derive(Default)]
struct ContentHasher {
    sha: Sha256,
}

impl ContentHasher {
    fn hash_param<B: Backend, K: TensorKind<B> + BasicOps<B>, const D: usize>(
        &mut self,
        param: &Param<Tensor<B, D, K>>,
    ) where
        Tensor<B, D, K>: Parameter,
    {
        let tensor = param.val();
        let shape = format!("{:?}", tensor.shape());
        let data = tensor.to_data();
        let dtype = format!("{:?}", data.dtype);

        self.sha.update(shape.as_bytes());
        self.sha.update([0u8]);
        self.sha.update(dtype.as_bytes());
        self.sha.update([0u8]);
        let len = data.as_bytes().len() as u64;
        self.sha.update(len.to_le_bytes());
        self.sha.update(data.as_bytes());
    }
}

impl<B: Backend> ModuleVisitor<B> for ContentHasher {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<B, D>>) {
        self.hash_param(param);
    }

    fn visit_int<const D: usize>(&mut self, param: &Param<Tensor<B, D, Int>>) {
        self.hash_param(param);
    }

    fn visit_bool<const D: usize>(&mut self, param: &Param<Tensor<B, D, Bool>>) {
        self.hash_param(param);
    }
}

// ------------------------------------------------- training state (Phase 28) --
//
// A model file alone cannot resume a run: the optimizer's moments, the
// schedules' positions, the host RNG, the EMA shadow and every host-side
// estimator the trainer keeps would all restart from scratch, and the resumed
// run would silently diverge from the one it claims to continue. The state
// lives in a directory next to the model file, named after it, so the
// content-addressed model stays exactly what it was and `latest_in_dir` still
// sees only model files.

/// Bumped when the sidecar's shape changes incompatibly.
pub const STATE_FORMAT_VERSION: u32 = 2;

/// sha256 of a file's bytes, hex-encoded, streamed in 1 MiB chunks.
pub fn file_sha256_hex(path: &Path) -> anyhow::Result<String> {
    let mut file = fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut sha = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = file
            .read(&mut buf)
            .with_context(|| format!("read {}", path.display()))?;
        if n == 0 {
            break;
        }
        sha.update(&buf[..n]);
    }
    Ok(hex(&sha.finalize()))
}

fn hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push_str(&format!("{b:02x}"));
    }
    out
}

/// What the binary was built from, for the record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BuildInfo {
    /// `git rev-parse HEAD` at build time, `-dirty` if the tree had changes,
    /// `unknown` outside a repository.
    pub git_revision: String,
    pub crate_version: String,
    pub burn_version: String,
    pub rustc_version: String,
    /// `debug` or `release`.
    pub profile: String,
}

impl BuildInfo {
    pub fn current() -> Self {
        Self {
            git_revision: option_env!("DBLOCKS_GIT_REVISION")
                .unwrap_or("unknown")
                .to_string(),
            crate_version: env!("CARGO_PKG_VERSION").to_string(),
            burn_version: option_env!("DBLOCKS_BURN_VERSION")
                .unwrap_or("unknown")
                .to_string(),
            rustc_version: option_env!("DBLOCKS_RUSTC_VERSION")
                .unwrap_or("unknown")
                .to_string(),
            profile: if cfg!(debug_assertions) {
                "debug"
            } else {
                "release"
            }
            .to_string(),
        }
    }
}

/// [`BuildInfo`] plus what a `-dirty` revision leaves out: which uncommitted
/// library source the binary was compiled from, and the exact Cargo profile.
///
/// Kept separate from [`BuildInfo`] so the `build` field of every existing
/// training-state sidecar keeps its shape; run records and the low-memory
/// trainer's state extras carry this one. `build.rs` computes the digest and
/// never fails the build when git is absent: the fields read `unknown`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BuildProvenance {
    pub build: BuildInfo,
    /// Whether `git status --porcelain` listed anything; `None` without git.
    #[serde(default)]
    pub git_dirty: Option<bool>,
    /// `clean`, `unknown`, or `git-blob-sha1:<id>` of the binary
    /// `git diff HEAD` of [`Self::source_diff_paths`] followed by one
    /// `untracked <path> <blob id>` line per untracked file under them.
    /// Outside a git repository it is `sha256-tree:<hex>` of every file under
    /// those paths (see `build.rs`), so a non-git build still names its source.
    #[serde(default)]
    pub source_diff_digest: String,
    /// The pathspecs the digest covers, space-separated.
    #[serde(default)]
    pub source_diff_paths: String,
    /// Untracked files under those paths that entered the digest.
    #[serde(default)]
    pub untracked_source_files: Option<usize>,
    /// Cargo's `PROFILE`, `OPT_LEVEL` and `TARGET` for the build script run.
    #[serde(default)]
    pub cargo_profile: String,
    #[serde(default)]
    pub opt_level: String,
    #[serde(default)]
    pub target: String,
}

impl BuildProvenance {
    pub fn current() -> Self {
        let text = |value: Option<&str>| value.unwrap_or("unknown").to_string();
        Self {
            build: BuildInfo::current(),
            git_dirty: match option_env!("DBLOCKS_GIT_DIRTY") {
                Some("true") => Some(true),
                Some("false") => Some(false),
                _ => None,
            },
            source_diff_digest: text(option_env!("DBLOCKS_SOURCE_DIFF_DIGEST")),
            source_diff_paths: text(option_env!("DBLOCKS_SOURCE_DIFF_PATHS")),
            untracked_source_files: option_env!("DBLOCKS_SOURCE_UNTRACKED_FILES")
                .and_then(|count| count.parse().ok()),
            cargo_profile: text(option_env!("DBLOCKS_CARGO_PROFILE")),
            opt_level: text(option_env!("DBLOCKS_OPT_LEVEL")),
            target: text(option_env!("DBLOCKS_BUILD_TARGET")),
        }
    }
}

/// Which data a run trained on, hashed **once** at startup.
///
/// A result that cannot say what it was trained on cannot be reproduced. The
/// hash covers every regular file under the path, in sorted order, each
/// prefixed by its name and length, so a renamed or truncated file changes it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DatasetIdentity {
    pub description: String,
    pub path: Option<String>,
    pub files: usize,
    pub bytes: u64,
    /// `None` for data with no bytes to hash (synthetic).
    pub sha256: Option<String>,
}

impl DatasetIdentity {
    /// Data generated in-process from a seed: nothing on disk to hash.
    pub fn synthetic(description: impl Into<String>) -> Self {
        Self {
            description: description.into(),
            path: None,
            files: 0,
            bytes: 0,
            sha256: None,
        }
    }

    /// A file or a directory of files.
    pub fn of_path(path: &Path, description: impl Into<String>) -> anyhow::Result<Self> {
        Self::of_paths(&[path.to_path_buf()], description)
    }

    /// Several files or directories, hashed as one sorted sequence.
    pub fn of_paths(paths: &[PathBuf], description: impl Into<String>) -> anyhow::Result<Self> {
        let mut files = Vec::new();
        for root in paths {
            collect_files(root, &mut files)?;
        }
        files.sort();
        let mut sha = Sha256::new();
        let mut bytes = 0u64;
        for file in &files {
            let len = fs::metadata(file)
                .with_context(|| format!("stat {}", file.display()))?
                .len();
            let name = file
                .file_name()
                .and_then(|n| n.to_str())
                .with_context(|| format!("{} has no UTF-8 file name", file.display()))?;
            sha.update(name.as_bytes());
            sha.update([0u8]);
            sha.update(len.to_le_bytes());
            let mut handle =
                fs::File::open(file).with_context(|| format!("open {}", file.display()))?;
            let mut buf = vec![0u8; 1 << 20];
            loop {
                let n = handle.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                sha.update(&buf[..n]);
            }
            bytes += len;
        }
        Ok(Self {
            description: description.into(),
            path: paths.first().map(|p| p.display().to_string()),
            files: files.len(),
            bytes,
            sha256: Some(hex(&sha.finalize())),
        })
    }

    /// Same data: same description, byte count and hash.
    pub fn matches(&self, other: &Self) -> bool {
        self.description == other.description
            && self.bytes == other.bytes
            && self.sha256 == other.sha256
    }
}

/// Same sources in the same order, each matching.
pub fn same_datasets(a: &[DatasetIdentity], b: &[DatasetIdentity]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.matches(y))
}

/// `description (bytes, sha256[..12])` per source, comma-separated.
pub fn describe_datasets(list: &[DatasetIdentity]) -> String {
    list.iter()
        .map(|d| {
            format!(
                "{} ({} bytes, {})",
                d.description,
                d.bytes,
                d.sha256
                    .as_deref()
                    .map_or("no hash".to_string(), |h| h.chars().take(12).collect())
            )
        })
        .collect::<Vec<_>>()
        .join(", ")
}

fn collect_files(root: &Path, out: &mut Vec<PathBuf>) -> anyhow::Result<()> {
    let meta = fs::metadata(root).with_context(|| format!("stat {}", root.display()))?;
    if meta.is_file() {
        out.push(root.to_path_buf());
    } else if meta.is_dir() {
        for entry in fs::read_dir(root).with_context(|| format!("read dir {}", root.display()))? {
            collect_files(&entry?.path(), out)?;
        }
    }
    Ok(())
}

/// A file the state refers to, with the hash it had when the state was written.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StateFile {
    /// Relative to the state directory, or absolute for the model file.
    pub path: String,
    pub sha256: String,
}

impl StateFile {
    pub(crate) fn verify(&self, dir: &Path, what: &str) -> anyhow::Result<()> {
        self.verify_at(&resolve(dir, &self.path), what)
    }

    fn verify_at(&self, path: &Path, what: &str) -> anyhow::Result<()> {
        anyhow::ensure!(path.exists(), "{what} file {} is missing", path.display());
        let actual = file_sha256_hex(path)?;
        let short = |hash: &str| hash.get(..16).unwrap_or(hash).to_string();
        anyhow::ensure!(
            actual == self.sha256,
            "{what} file {} is corrupted: sha256 {} does not match the recorded {}",
            path.display(),
            short(&actual),
            short(&self.sha256)
        );
        Ok(())
    }
}

/// Everything a resumed run needs beyond the weights (roadmap Phase 28).
///
/// Written as `<model>.state/state.json` next to the model
/// file, with the tensor-valued parts as separate records in the same
/// directory. Every file carries its sha256 so a truncated or corrupted
/// checkpoint is refused rather than resumed from.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainState {
    pub format_version: u32,
    /// `dblock` or `lm`: which trainer wrote it.
    pub kind: String,
    /// Steps completed; the resumed loop starts here.
    pub step: usize,
    pub seed: u64,
    /// The host RNG, serialized whole, so the resumed run draws exactly what
    /// the uninterrupted one would have.
    pub host_rng: serde_json::Value,
    /// The training configuration, so a mismatch can be reported.
    pub config: serde_json::Value,
    pub build: BuildInfo,
    /// One entry per source, primary first (roadmap 29.1).
    pub datasets: Vec<DatasetIdentity>,
    pub model: StateFile,
    pub optimizer: Option<StateFile>,
    pub ema: Option<StateFile>,
    pub head: Option<StateFile>,
    pub head_optimizer: Option<StateFile>,
    /// Trainer-specific host state (loss scales, samplers, health, counters).
    pub extras: serde_json::Value,
    pub saved_unix_secs: u64,
}

impl TrainState {
    /// Replace the model file extension with `.state` to get the directory.
    pub fn dir_for(model_path: &Path) -> PathBuf {
        model_path.with_extension("state")
    }

    pub fn json_path(dir: &Path) -> PathBuf {
        dir.join("state.json")
    }

    /// The state next to `model_path`, if a run wrote one.
    pub fn for_model(model_path: &Path) -> anyhow::Result<Option<Self>> {
        let path = Self::json_path(&Self::dir_for(model_path));
        if !path.exists() {
            return Ok(None);
        }
        Self::read(&path).map(Some)
    }

    pub fn read(path: &Path) -> anyhow::Result<Self> {
        let text = fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
        let state: Self = serde_json::from_str(&text)
            .with_context(|| format!("parse training state {}", path.display()))?;
        anyhow::ensure!(
            state.format_version == STATE_FORMAT_VERSION,
            "{} is training-state format {}, this build reads {}",
            path.display(),
            state.format_version,
            STATE_FORMAT_VERSION
        );
        Ok(state)
    }

    /// Write atomically and durably: to a unique temporary name, flushed to
    /// disk, then renamed into place.
    pub fn write(&self, dir: &Path) -> anyhow::Result<PathBuf> {
        fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
        let path = Self::json_path(dir);
        // Unique per call, not just per process: two writes into one state
        // directory from the same process must not share a temporary file.
        let unique = TMP_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let tmp = dir.join(format!(".state.{}.{unique}.tmp", std::process::id()));
        let text = serde_json::to_string_pretty(self).context("serialize training state")?;
        fs::write(&tmp, format!("{text}\n")).with_context(|| format!("write {}", tmp.display()))?;
        publish(&tmp, &path, dir)?;
        Ok(path)
    }

    /// Recompute every referenced file's hash and refuse a mismatch.
    ///
    /// This is the corruption check: a checkpoint that was truncated, partly
    /// overwritten, or paired with the wrong sidecar fails here by name
    /// instead of loading into a model that is subtly wrong.
    pub fn verify_files(&self, dir: &Path) -> anyhow::Result<()> {
        // The model is verified where it is actually loaded from. Every caller
        // passes `dir_for(model)`, i.e. `model.with_extension("state")`, so the
        // loaded file is that directory's sibling. The *recorded* path is where
        // the model was written: relative to the writer's working directory
        // (resolving it against `dir` then pointed at a file that never exists,
        // so resuming a run saved under a relative `--out` always failed), or
        // absolute (a copied run directory then verified the original file and
        // loaded an unverified copy).
        let model_path = if dir.extension().is_some_and(|e| e == "state") {
            dir.with_extension(
                Path::new(&self.model.path).extension().unwrap_or_default(), // audit-allow: an absent Option uses its existing default value; this does not discard a Result
            )
        } else {
            resolve(dir, &self.model.path)
        };
        self.model.verify_at(&model_path, "model")?;
        for (file, what) in [
            (&self.optimizer, "optimizer"),
            (&self.ema, "EMA shadow"),
            (&self.head, "uncertainty head"),
            (&self.head_optimizer, "uncertainty-head optimizer"),
        ] {
            if let Some(file) = file {
                file.verify(dir, what)?;
            }
        }
        Ok(())
    }

    /// Keys of `config` whose values differ from `other`, ignoring the keys
    /// that legitimately change between a run and its continuation.
    pub fn config_differences(&self, other: &serde_json::Value) -> Vec<String> {
        config_value_differences(&self.config, other)
    }

    /// [`Self::config_differences`] in this build's canonical form: the saved
    /// config is parsed as `T` and written back before the comparison. A
    /// field an older build did not record reads as its `serde` default
    /// (the behaviour that build had), and a default this build leaves out
    /// of the record compares equal to one an older build wrote explicitly.
    pub fn canonical_config_differences<T>(&self, current: &T) -> anyhow::Result<Vec<String>>
    where
        T: serde::Serialize + serde::de::DeserializeOwned,
    {
        let saved: T = serde_json::from_value(self.config.clone())
            .context("parse the saved training config")?;
        let saved = serde_json::to_value(saved).context("serialize the saved training config")?;
        let current = serde_json::to_value(current).context("serialize the training config")?;
        Ok(config_value_differences(&saved, &current))
    }
}

/// The non-volatile keys whose values differ between two config objects.
fn config_value_differences(a: &serde_json::Value, b: &serde_json::Value) -> Vec<String> {
    const VOLATILE: [&str; 6] = [
        "resume",
        "steps",
        "out_dir",
        "checkpoint_every",
        "log_file",
        "log_path",
    ];
    let (Some(a), Some(b)) = (a.as_object(), b.as_object()) else {
        return vec!["config is not an object".into()];
    };
    let mut keys: Vec<&String> = a.keys().chain(b.keys()).collect();
    keys.sort();
    keys.dedup();
    keys.into_iter()
        .filter(|k| !VOLATILE.contains(&k.as_str()))
        .filter(|k| a.get(*k) != b.get(*k))
        .cloned()
        .collect()
}

/// A path recorded in a state file, relative to the state directory unless
/// absolute.
pub fn resolve(dir: &Path, recorded: &str) -> PathBuf {
    let p = Path::new(recorded);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        dir.join(p)
    }
}

/// Save any Burn record (a module's, an optimizer's) under `dir/<name>.mpk`
/// and return its entry for the state file.
pub fn save_record<B: Backend, R: Record<B>>(
    record: R,
    dir: &Path,
    name: &str,
) -> anyhow::Result<StateFile> {
    fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
    let recorder = MpkRecorder::new();
    let ext = <MpkRecorder as FileRecorder<B>>::file_extension();
    // The recorder sets its own extension with `set_extension`, which
    // *replaces* the last `.suffix`. A sacrificial `.tmp` suffix is what gets
    // replaced; without it the `.{unique}` counter itself was the "extension"
    // and was overwritten, so every save of one `name` in a process shared a
    // single temporary path.
    let unique = TMP_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp = dir.join(format!(".{name}.{}.{unique}.tmp", std::process::id()));
    <MpkRecorder as Recorder<B>>::record(&recorder, record, tmp.clone())
        .map_err(|err| anyhow::anyhow!("serialize {name}: {err}"))?;
    let tmp = tmp.with_extension(ext);
    let final_path = dir.join(format!("{name}.{ext}"));
    publish(&tmp, &final_path, dir)?;
    Ok(StateFile {
        path: format!("{name}.{ext}"),
        sha256: file_sha256_hex(&final_path)?,
    })
}

/// Load a record saved by [`save_record`].
pub fn load_record<B: Backend, R: Record<B>>(
    dir: &Path,
    file: &StateFile,
    device: &B::Device,
) -> anyhow::Result<R> {
    let path = resolve(dir, &file.path);
    <MpkRecorder as Recorder<B>>::load(&MpkRecorder::new(), path.clone(), device)
        .map_err(|err| anyhow::anyhow!("load {}: {err}", path.display()))
}

/// The entry for an already-written model file.
pub fn model_entry(model_path: &Path) -> anyhow::Result<StateFile> {
    Ok(StateFile {
        path: model_path.display().to_string(),
        sha256: file_sha256_hex(model_path)?,
    })
}

/// Seconds since the Unix epoch, for the record.
pub fn unix_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dblock::{DblockClassifier, DblockConfig};
    use crate::vit::ViTDiTConfig;
    use burn::tensor::backend::BackendTypes;
    use burn::tensor::Tensor;
    use burn_ndarray::NdArray;

    type B = NdArray<f32>;
    type Device = <B as BackendTypes>::Device;

    fn tiny_vit_config() -> ViTDiTConfig {
        ViTDiTConfig::tiny(10)
    }

    fn tiny_model(device: &Device) -> anyhow::Result<DblockClassifier<B>> {
        DblockClassifier::<B>::new(
            &tiny_vit_config(),
            &DblockConfig {
                num_blocks: 2,
                ..DblockConfig::default()
            },
            device,
        )
    }

    fn probe_logits(model: &DblockClassifier<B>, device: &Device) -> Tensor<B, 2> {
        let pixels = Tensor::<B, 4>::ones([2, 3, 32, 32], device);
        model.diffusion_step(pixels)
    }

    /// Unique scratch directory per test invocation.
    fn scratch_dir(tag: &str) -> anyhow::Result<PathBuf> {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos();
        Ok(std::env::temp_dir().join(format!("dblocks-test-{}-{tag}-{nanos}", std::process::id())))
    }

    /// Every execution mode loads the same checkpoints into the same modules,
    /// in the same order. This is the property that makes the mode a
    /// performance decision: a load that came back permuted would pair a model
    /// with the wrong weights, and nothing downstream would notice.
    fn tiny_model_with_blocks(
        device: &Device,
        num_blocks: usize,
    ) -> anyhow::Result<DblockClassifier<B>> {
        DblockClassifier::<B>::new(
            &tiny_vit_config(),
            &DblockConfig {
                num_blocks,
                ..DblockConfig::default()
            },
            device,
        )
    }

    #[test]
    fn load_all_is_order_preserving_in_every_mode() -> anyhow::Result<()> {
        use crate::blockexec::BlockExecMode;
        let device = Default::default();
        let dir = scratch_dir("load-all")?;
        // The modules differ in a non-parameter setting, so a module handed
        // the wrong index is visible even though loading overwrites every
        // weight: module i must come back still carrying `blocks[i]`.
        let blocks = [1usize, 2, 4];

        // Three distinct checkpoints, so a permutation would be visible.
        let mut paths = Vec::new();
        for (i, &block) in blocks.iter().enumerate() {
            let sub = dir.join(format!("m{i}"));
            let model = tiny_model_with_blocks(&device, block)?;
            paths.push(save_content_addressed(model, &sub, "ckpt").context("save")?);
        }

        // Reference: load them one at a time and record each model's output.
        let mut reference = Vec::new();
        for (i, path) in paths.iter().enumerate() {
            let loaded = load(tiny_model_with_blocks(&device, blocks[i])?, path, &device)
                .context("serial load")?;
            reference.push(probe_logits(&loaded, &device).to_data().to_vec::<f32>()?);
        }

        for mode in [
            BlockExecMode::Sync,
            BlockExecMode::MultiThread,
            BlockExecMode::Parallel,
        ] {
            let modules: Vec<DblockClassifier<B>> = blocks
                .iter()
                .map(|&b| tiny_model_with_blocks(&device, b))
                .collect::<anyhow::Result<_>>()?;
            let loaded = load_all(modules, &paths, &device, mode)
                .map_err(|e| anyhow::anyhow!("{} load_all failed: {e:#}", mode.as_str()))?;
            assert_eq!(
                loaded.len(),
                3,
                "{} returned the wrong count",
                mode.as_str()
            );
            for (i, model) in loaded.iter().enumerate() {
                assert_eq!(
                    model.num_blocks(),
                    blocks[i],
                    "{} handed module {i} another index's slot",
                    mode.as_str()
                );
                let got = probe_logits(model, &device).to_data().to_vec::<f32>()?;
                assert_eq!(
                    got,
                    reference[i],
                    "{} paired checkpoint {i} with the wrong module",
                    mode.as_str()
                );
            }
        }
        crate::ignore_missing_test_path(fs::remove_dir_all(&dir))?;
        Ok(())
    }

    /// A module/path count mismatch is refused rather than paired by index.
    /// Silently truncating to the shorter list would load some models and leave
    /// the rest at their random initialization.
    #[test]
    fn load_all_refuses_a_module_path_mismatch() -> anyhow::Result<()> {
        use crate::blockexec::BlockExecMode;
        let device = Default::default();
        let modules: Vec<DblockClassifier<B>> = (0..3)
            .map(|_| tiny_model(&device))
            .collect::<anyhow::Result<_>>()?;
        let paths = vec![PathBuf::from("a"), PathBuf::from("b")];
        let err = load_all(modules, &paths, &device, BlockExecMode::Sync)
            .err()
            .context("a mismatch must be refused")?;
        let text = format!("{err}");
        assert!(text.contains("3 modules for 2 paths"), "unhelpful: {text}");
        Ok(())
    }

    /// An empty batch is refused, and so is a missing file -- naming the index,
    /// because "load failed" without an index is unactionable in a sweep over
    /// dozens of checkpoints.
    #[test]
    fn load_all_reports_a_missing_file_by_index() -> anyhow::Result<()> {
        use crate::blockexec::BlockExecMode;
        let device = Default::default();
        let err = load_all(
            Vec::<DblockClassifier<B>>::new(),
            &[],
            &device,
            BlockExecMode::Sync,
        )
        .err()
        .context("an empty batch must be refused")?;
        assert!(
            format!("{err}").contains("at least one module"),
            "unhelpful: {err}"
        );

        let dir = scratch_dir("load-all-missing")?;
        let modules: Vec<DblockClassifier<B>> = (0..2)
            .map(|_| tiny_model(&device))
            .collect::<anyhow::Result<_>>()?;
        let paths = vec![dir.join("nope-0"), dir.join("nope-1")];
        let err = load_all(modules, &paths, &device, BlockExecMode::Parallel)
            .err()
            .context("a missing file must be refused")?;
        let text = format!("{err:#}");
        assert!(
            text.contains("load checkpoint 0") || text.contains("load checkpoint 1"),
            "the error does not name an index: {text}"
        );
        crate::ignore_missing_test_path(fs::remove_dir_all(&dir))?;
        Ok(())
    }

    /// A sidecar whose recorded hash is shorter than the 16 characters the
    /// error message prints (a truncated or hand-edited `state.json`) is a
    /// reported mismatch, not a slice panic.
    #[test]
    fn verify_files_reports_a_short_recorded_hash_without_panicking() -> anyhow::Result<()> {
        let base = scratch_dir("short-hash")?;
        fs::create_dir_all(&base)?;
        let model = base.join("model.mpk");
        fs::write(&model, b"weights")?;
        let dir = TrainState::dir_for(&model);
        fs::create_dir_all(&dir)?;
        let mut state = TrainState {
            format_version: STATE_FORMAT_VERSION,
            kind: "dblock".into(),
            step: 0,
            seed: 0,
            host_rng: serde_json::Value::Null,
            config: serde_json::Value::Null,
            build: BuildInfo::current(),
            datasets: Vec::new(),
            model: StateFile {
                path: model.display().to_string(),
                sha256: "abc".into(),
            },
            optimizer: None,
            ema: None,
            head: None,
            head_optimizer: None,
            extras: serde_json::Value::Null,
            saved_unix_secs: 0,
        };
        let err = state
            .verify_files(&dir)
            .err()
            .context("a wrong hash must fail")?;
        assert!(format!("{err}").contains("corrupted"), "{err}");

        // ...and the real hash passes, so the check is a comparison and not a
        // refusal of everything.
        state.model.sha256 = file_sha256_hex(&model)?;
        state
            .verify_files(&dir)
            .context("the recorded hash matches")?;
        let written = state.write(&dir)?;
        let back = TrainState::read(&written)?;
        assert_eq!(back.model, state.model);
        fs::remove_dir_all(&base)?;
        Ok(())
    }

    /// The model is verified where it is loaded from, not where it was
    /// written: a run saved under a relative path resumes, and a copied run
    /// directory with a tampered model is refused even though the original
    /// recorded file is intact.
    #[test]
    fn verify_files_checks_the_loaded_model_not_the_recorded_path() -> anyhow::Result<()> {
        let base = scratch_dir("loaded-model")?;
        let original = base.join("orig");
        let copy = base.join("copy");
        fs::create_dir_all(&original)?;
        fs::create_dir_all(&copy)?;
        let model = original.join("model.mpk");
        fs::write(&model, b"weights")?;
        let state = TrainState {
            format_version: STATE_FORMAT_VERSION,
            kind: "dblock".into(),
            step: 0,
            seed: 0,
            host_rng: serde_json::Value::Null,
            config: serde_json::Value::Null,
            build: BuildInfo::current(),
            datasets: Vec::new(),
            // A relative recorded path, as `model_entry` writes for `--out runs`.
            model: StateFile {
                path: "runs/model.mpk".into(),
                sha256: file_sha256_hex(&model)?,
            },
            optimizer: None,
            ema: None,
            head: None,
            head_optimizer: None,
            extras: serde_json::Value::Null,
            saved_unix_secs: 0,
        };
        state
            .verify_files(&TrainState::dir_for(&model))
            .context("a relative recorded path must not make resume impossible")?;

        let copied = copy.join("model.mpk");
        fs::write(&copied, b"tampered")?;
        let mut absolute = state.clone();
        absolute.model.path = model.display().to_string();
        let err = absolute
            .verify_files(&TrainState::dir_for(&copied))
            .err()
            .context("the copy that is loaded is not the file that was hashed")?;
        assert!(format!("{err}").contains("corrupted"), "{err}");
        fs::remove_dir_all(&base)?;
        Ok(())
    }

    /// Two records saved under one name land in the final file, and no
    /// temporary file is left behind; the temp name keeps its per-call
    /// counter (it used to be erased by the recorder's `set_extension`).
    #[test]
    fn save_record_publishes_and_leaves_no_temporaries() -> anyhow::Result<()> {
        let device = Default::default();
        let dir = scratch_dir("save-record")?;
        let first = save_record::<B, _>(tiny_model(&device)?.into_record(), &dir, "rec")?;
        let second = save_record::<B, _>(tiny_model(&device)?.into_record(), &dir, "rec")?;
        assert_eq!(first.path, second.path);
        assert_eq!(
            file_sha256_hex(&resolve(&dir, &second.path))?,
            second.sha256
        );
        let names: Vec<String> = fs::read_dir(&dir)?
            .map(|e| Ok(e?.file_name().to_string_lossy().into_owned()))
            .collect::<anyhow::Result<_>>()?;
        assert_eq!(names, vec![second.path.clone()], "leftovers: {names:?}");
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn an_incomplete_training_checkpoint_is_never_published() -> anyhow::Result<()> {
        let dir = scratch_dir("unfinished-checkpoint")?;
        let device = Default::default();
        let model = tiny_model(&device)?;
        let save = save_training_checkpoint(&model, &dir, "dblocks", |_, state_dir| {
            save_record::<B, _>(model.clone().into_record(), state_dir, "optimizer")?;
            anyhow::bail!("interrupted before writing training state")
        });
        assert!(save.is_err());
        assert_eq!(fs::read_dir(&dir)?.count(), 0);
        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn test_save_produces_hashed_filename_and_dedupes() -> anyhow::Result<()> {
        let device = Default::default();
        let dir = scratch_dir("dedupe")?;

        // Save the SAME weights twice; fresh models would differ due to
        // random initialization.
        let model = tiny_model(&device)?;

        let path1 = save_content_addressed(model.clone(), &dir, "dblocks").context("first save")?;
        let name1 = path1
            .file_name()
            .context("expected a file name")?
            .to_str()
            .context("expected a UTF-8 path")?
            .to_owned();

        let path2 = save_content_addressed(model, &dir, "dblocks").context("second save")?;
        assert_eq!(path1, path2);

        let entries: Vec<_> = fs::read_dir(&dir)?.collect();
        assert_eq!(entries.len(), 1, "dedupe must leave exactly one file");

        // Filename shape: dblocks-<16 hex>.mpk
        assert!(name1.starts_with("dblocks-"), "{name1}");
        let hash_part = name1
            .trim_start_matches("dblocks-")
            .trim_end_matches(".mpk");
        assert_eq!(hash_part.len(), HASH_LEN, "{name1}");
        assert!(hash_part.chars().all(|c| c.is_ascii_hexdigit()), "{name1}");

        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn test_different_weights_get_different_names() -> anyhow::Result<()> {
        let device = Default::default();
        let dir = scratch_dir("distinct")?;

        let a = tiny_model(&device)?;

        // Perturb one parameter so contents differ.
        let mut rec = tiny_model(&device)?.into_record();
        let w = rec
            .model
            .vit
            .embeddings
            .label_embeddings
            .weight
            .val()
            .set_require_grad(false)
            + 1.0;
        rec.model.vit.embeddings.label_embeddings.weight = burn::module::Param::from_tensor(w);
        let b = tiny_model(&device)?.load_record(rec);

        let pa = save_content_addressed(a, &dir, "dblocks")?;
        let pb = save_content_addressed(b, &dir, "dblocks")?;
        assert_ne!(pa, pb, "different content must map to different files");

        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn test_latest_in_dir_picks_the_newest_matching_file() -> anyhow::Result<()> {
        let dir = scratch_dir("latest")?;
        std::fs::create_dir_all(&dir)?;
        assert!(latest_in_dir(&dir, "dblocks")?.is_none(), "empty dir");

        std::fs::write(dir.join("dblocks-aaaa.mpk"), b"a")?;
        std::thread::sleep(std::time::Duration::from_millis(20));
        std::fs::write(dir.join("dblocks-bbbb.mpk"), b"b")?;
        // Decoys: wrong stem, wrong extension.
        std::fs::write(dir.join("other-cccc.mpk"), b"c")?;
        std::fs::write(dir.join("dblocks-dddd.txt"), b"d")?;

        let latest = latest_in_dir(&dir, "dblocks")?.context("expected a value")?;
        assert_eq!(
            latest.file_name().context("expected a file name")?,
            "dblocks-bbbb.mpk"
        );

        // A directory that does not exist is "no checkpoint", not an error:
        // a first run has nothing to resume from.
        assert!(latest_in_dir(&dir.join("missing"), "dblocks")?.is_none());

        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn test_load_restores_a_saved_model() -> anyhow::Result<()> {
        let device = Default::default();
        let dir = scratch_dir("load")?;
        let model = tiny_model(&device)?;
        let before = probe_logits(&model, &device);
        let path = save_content_addressed(model, &dir, "dblocks")?;

        let restored = load::<B, _>(tiny_model(&device)?, &path, &device)?;
        let after = probe_logits(&restored, &device);
        assert_eq!((before - after).abs().max().into_scalar(), 0.0);

        // A missing file is a reported error, not a panic.
        assert!(load::<B, _>(tiny_model(&device)?, &dir.join("nope.mpk"), &device).is_err());

        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn test_roundtrip_preserves_outputs() -> anyhow::Result<()> {
        let device = Default::default();
        let dir = scratch_dir("roundtrip")?;

        let model = tiny_model(&device)?;
        let before = probe_logits(&model, &device);

        let path = save_content_addressed(model, &dir, "dblocks").context("save")?;

        let restored = tiny_model(&device)?
            .load_file(&path, &MpkRecorder::new(), &device)
            .context("load")?;
        let after = probe_logits(&restored, &device);

        let diff = (before - after).abs().max().into_scalar();
        assert!(diff == 0.0, "roundtrip must be exact, max |diff| = {diff}");

        fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn test_build_provenance_is_complete_and_reads_old_records() -> anyhow::Result<()> {
        let provenance = BuildProvenance::current();
        assert_eq!(provenance.build, BuildInfo::current());
        // build.rs always sets every field, to `unknown` at worst.
        for field in [
            &provenance.source_diff_digest,
            &provenance.source_diff_paths,
            &provenance.cargo_profile,
            &provenance.opt_level,
            &provenance.target,
        ] {
            assert!(!field.is_empty(), "{provenance:?}");
        }
        assert!(
            provenance.source_diff_digest == "clean"
                || provenance.source_diff_digest == "unknown"
                || provenance.source_diff_digest.starts_with("git-blob-sha1:"),
            "{}",
            provenance.source_diff_digest
        );
        if provenance.source_diff_digest == "clean" {
            assert_eq!(provenance.untracked_source_files, Some(0));
        }
        let text = serde_json::to_string(&provenance)?;
        let back: BuildProvenance = serde_json::from_str(&text)?;
        assert_eq!(back, provenance);
        // A record holding only the older build fields still parses.
        let old = serde_json::json!({ "build": BuildInfo::current() });
        let parsed: BuildProvenance = serde_json::from_value(old)?;
        assert_eq!(parsed.git_dirty, None);
        Ok(())
    }
}
