//! Records the build's provenance for training-state checkpoints and
//! experiment records (roadmap Phase 28): the git revision the binary was
//! built from, whether the tree was dirty, the compiler, and the Burn version
//! from `Cargo.lock`. Everything falls back to `"unknown"` rather than
//! failing the build -- provenance is a record, not a requirement.
//!
//! A `-dirty` revision alone cannot say *which* patch produced a binary, so
//! the script also digests the library's own uncommitted source: the binary
//! `git diff HEAD` of [`SOURCE_PATHS`] plus the blob id of every untracked
//! file under them, hashed with `git hash-object`. The same command line
//! reproduces it from an archived tree (see `docs/Training-Guide.md`). The
//! script reruns whenever one of those paths changes, so the digest always
//! describes the source the library was compiled from.
//!
//! Outside a git repository (a copied or archived tree) the digest falls
//! back to [`source_tree_digest`]: `sha256-tree:<hex>` over the bytes of every
//! file under [`SOURCE_PATHS`], so a binary built from a non-git copy still
//! names its exact source instead of `unknown`.

use std::io::Write;
use std::process::{Command, Stdio};

/// The inputs of the library build that the source digest covers.
const SOURCE_PATHS: [&str; 4] = ["src", "build.rs", "Cargo.toml", "Cargo.lock"];

/// Run a command and return its trimmed stdout; every failure mode is
/// spelled out so the build log says why a provenance field is `unknown`.
fn run(cmd: &str, args: &[&str]) -> Result<String, String> {
    let out = Command::new(cmd)
        .args(args)
        .output()
        .map_err(|err| format!("{cmd} {}: {err}", args.join(" ")))?;
    if !out.status.success() {
        return Err(format!(
            "{cmd} {} exited with {}: {}",
            args.join(" "),
            out.status,
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if text.is_empty() {
        return Err(format!("{cmd} {} printed nothing", args.join(" ")));
    }
    Ok(text)
}

/// The value, or `unknown` with the reason on the build log.
fn or_unknown(what: &str, value: Result<String, String>) -> String {
    match value {
        Ok(v) => v,
        Err(err) => {
            println!("cargo:warning=build provenance: {what} is unknown: {err}");
            "unknown".into()
        }
    }
}

/// Run a command and return its raw stdout, which may be empty.
fn run_bytes(cmd: &str, args: &[&str], stdin: Option<&[u8]>) -> Result<Vec<u8>, String> {
    let describe = || format!("{cmd} {}", args.join(" "));
    let mut child = Command::new(cmd)
        .args(args)
        .stdin(if stdin.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|err| format!("{}: {err}", describe()))?;
    if let Some(input) = stdin {
        // `git hash-object --stdin` writes nothing until its input ends, so
        // writing all of it before reading cannot fill both pipes at once.
        let mut pipe = child
            .stdin
            .take()
            .ok_or_else(|| format!("{}: no stdin pipe", describe()))?;
        pipe.write_all(input)
            .map_err(|err| format!("{}: write stdin: {err}", describe()))?;
    }
    let out = child
        .wait_with_output()
        .map_err(|err| format!("{}: {err}", describe()))?;
    if !out.status.success() {
        return Err(format!(
            "{} exited with {}: {}",
            describe(),
            out.status,
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Ok(out.stdout)
}

/// `clean`, or `git-blob-sha1:<id>` of the uncommitted library source, plus
/// how many untracked files under [`SOURCE_PATHS`] it includes.
///
/// The hashed bytes are the output of
/// `git diff HEAD --binary --no-color --no-ext-diff -- <paths>` followed by
/// one `untracked <path> <blob id>\n` line per untracked file, in the order
/// `git ls-files --others --exclude-standard -z -- <paths>` lists them.
fn source_diff_digest() -> Result<(String, usize), String> {
    let mut diff_args = vec![
        "diff",
        "HEAD",
        "--binary",
        "--no-color",
        "--no-ext-diff",
        "--",
    ];
    diff_args.extend(SOURCE_PATHS);
    let mut manifest = run_bytes("git", &diff_args, None)?;
    let mut list_args = vec!["ls-files", "--others", "--exclude-standard", "-z", "--"];
    list_args.extend(SOURCE_PATHS);
    let listed = run_bytes("git", &list_args, None)?;
    let untracked: Vec<String> = listed
        .split(|byte| *byte == 0)
        .filter(|path| !path.is_empty())
        .map(|path| String::from_utf8_lossy(path).into_owned())
        .collect();
    if !untracked.is_empty() {
        let paths = untracked.join("\n") + "\n";
        let blobs = run_bytes(
            "git",
            &["hash-object", "--stdin-paths"],
            Some(paths.as_bytes()),
        )?;
        let blobs = String::from_utf8_lossy(&blobs).into_owned();
        let blobs: Vec<&str> = blobs.lines().collect();
        if blobs.len() != untracked.len() {
            return Err(format!(
                "git hash-object returned {} ids for {} untracked files",
                blobs.len(),
                untracked.len()
            ));
        }
        for (path, blob) in untracked.iter().zip(blobs) {
            manifest.extend_from_slice(format!("untracked {path} {blob}\n").as_bytes());
        }
    }
    if manifest.is_empty() {
        return Ok(("clean".into(), 0));
    }
    let digest = run_bytes("git", &["hash-object", "--stdin"], Some(&manifest))?;
    let digest = String::from_utf8_lossy(&digest).trim().to_string();
    if digest.is_empty() {
        return Err("git hash-object --stdin printed nothing".into());
    }
    Ok((format!("git-blob-sha1:{digest}"), untracked.len()))
}

/// Every regular file under `path` (a file or a directory), recursively.
fn collect_files(path: &std::path::Path, out: &mut Vec<std::path::PathBuf>) -> Result<(), String> {
    let meta = std::fs::metadata(path).map_err(|err| format!("stat {}: {err}", path.display()))?;
    if meta.is_file() {
        out.push(path.to_path_buf());
        return Ok(());
    }
    if meta.is_dir() {
        let entries =
            std::fs::read_dir(path).map_err(|err| format!("list {}: {err}", path.display()))?;
        for entry in entries {
            let entry = entry.map_err(|err| format!("list {}: {err}", path.display()))?;
            collect_files(&entry.path(), out)?;
        }
    }
    Ok(())
}

/// `sha256-tree:<hex>`: sha256 over every file under [`SOURCE_PATHS`] in
/// sorted path order, each as `<path> NUL <byte length, decimal> NUL <bytes>`.
/// The source identity of a build that has no git to ask.
fn source_tree_digest() -> Result<String, String> {
    use sha2::{Digest, Sha256};
    let mut files = Vec::new();
    for root in SOURCE_PATHS {
        collect_files(std::path::Path::new(root), &mut files)?;
    }
    files.sort();
    let mut sha = Sha256::new();
    for file in &files {
        let bytes = std::fs::read(file).map_err(|err| format!("read {}: {err}", file.display()))?;
        sha.update(file.to_string_lossy().as_bytes());
        sha.update([0u8]);
        sha.update(bytes.len().to_string().as_bytes());
        sha.update([0u8]);
        sha.update(&bytes);
    }
    let hex: String = sha
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    Ok(format!("sha256-tree:{hex}"))
}

fn burn_version() -> Result<String, String> {
    let lock =
        std::fs::read_to_string("Cargo.lock").map_err(|err| format!("read Cargo.lock: {err}"))?;
    let mut lines = lock.lines();
    while let Some(line) = lines.next() {
        if line.trim() == "name = \"burn-core\"" {
            return lines
                .next()
                .and_then(|v| {
                    v.trim()
                        .strip_prefix("version = \"")
                        .map(|v| v.trim_end_matches('"').to_string())
                })
                .ok_or_else(|| {
                    "the burn-core entry in Cargo.lock has no version line".to_string()
                });
        }
    }
    Err("Cargo.lock has no entry for burn-core".into())
}

fn main() {
    let revision = or_unknown("git revision", run("git", &["rev-parse", "HEAD"]));
    // A non-empty porcelain status means the tree is dirty; an empty one is
    // reported as an error by `run` and means clean.
    let dirty_state = match run("git", &["status", "--porcelain"]) {
        Ok(_) => Some(true),
        Err(err) if err.contains("printed nothing") => Some(false),
        Err(err) => {
            println!("cargo:warning=build provenance: dirty state is unknown: {err}");
            None
        }
    };
    let dirty = dirty_state.unwrap_or(false);
    let revision = if revision != "unknown" && dirty {
        format!("{revision}-dirty")
    } else {
        revision
    };
    println!("cargo:rustc-env=DBLOCKS_GIT_REVISION={revision}");
    let dirty_text = match dirty_state {
        Some(true) => "true",
        Some(false) => "false",
        None => "unknown",
    };
    println!("cargo:rustc-env=DBLOCKS_GIT_DIRTY={dirty_text}");
    let (digest, untracked) = match source_diff_digest() {
        Ok((digest, untracked)) => (digest, untracked.to_string()),
        Err(err) => match source_tree_digest() {
            Ok(digest) => {
                println!(
                    "cargo:warning=build provenance: no git source diff ({err}); recording the \
                     source tree digest {digest}"
                );
                (digest, "unknown".to_string())
            }
            Err(tree) => {
                println!(
                    "cargo:warning=build provenance: source diff digest is unknown: {err}; {tree}"
                );
                ("unknown".to_string(), "unknown".to_string())
            }
        },
    };
    println!("cargo:rustc-env=DBLOCKS_SOURCE_DIFF_DIGEST={digest}");
    println!(
        "cargo:rustc-env=DBLOCKS_SOURCE_DIFF_PATHS={}",
        SOURCE_PATHS.join(" ")
    );
    println!("cargo:rustc-env=DBLOCKS_SOURCE_UNTRACKED_FILES={untracked}");
    for (name, key) in [
        ("DBLOCKS_CARGO_PROFILE", "PROFILE"),
        ("DBLOCKS_OPT_LEVEL", "OPT_LEVEL"),
        ("DBLOCKS_BUILD_TARGET", "TARGET"),
    ] {
        let value = std::env::var(key).unwrap_or_else(|_| "unknown".into());
        println!("cargo:rustc-env={name}={value}");
    }

    let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".into());
    let rustc_version = or_unknown("rustc version", run(&rustc, &["--version"]));
    println!("cargo:rustc-env=DBLOCKS_RUSTC_VERSION={rustc_version}");

    let burn = or_unknown("burn version", burn_version());
    println!("cargo:rustc-env=DBLOCKS_BURN_VERSION={burn}");

    // Every path the source digest covers: the digest must never describe a
    // tree older than the one the library was compiled from. The library is
    // rebuilt when these change anyway, so rerunning costs only the git calls.
    for path in SOURCE_PATHS {
        println!("cargo:rerun-if-changed={path}");
    }
    // In a linked worktree `.git` is a file pointing at the real git dir.
    let git_dir = match std::fs::read_to_string(".git") {
        Ok(pointer) => pointer
            .trim()
            .strip_prefix("gitdir: ")
            .map(str::to_string)
            .unwrap_or_else(|| ".git".into()),
        Err(_) => ".git".into(),
    };
    println!("cargo:rerun-if-changed={git_dir}/HEAD");
    match std::fs::read_to_string(format!("{git_dir}/HEAD")) {
        Ok(head) => {
            if let Some(reference) = head.trim().strip_prefix("ref: ") {
                println!("cargo:rerun-if-changed={git_dir}/{reference}");
            }
        }
        Err(err) => println!("cargo:warning=build provenance: .git/HEAD unreadable, rebuilds will not track commits: {err}"),
    }
}
