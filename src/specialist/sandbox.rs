//! A no-network bubblewrap sandbox with time, memory and process limits,
//! modelled on Omni's isolated check (`omni/crates/omni/src/sandbox.rs`).
//!
//! The command chain is
//!
//! ```text
//! [systemd-run --user --scope -p MemoryMax=… -p MemorySwapMax=0 -p TasksMax=… --]
//! prlimit --cpu=… --nofile=256 --fsize=… [--as=… without systemd] --
//! timeout --signal=TERM --kill-after=2s <wall>s
//! bwrap --unshare-all --die-with-parent --new-session --cap-drop ALL --clearenv …
//! ```
//!
//! - `--unshare-all` removes the network (and every other namespace).
//! - The host root is not mounted: `/usr`, `/bin`, `/lib*`, `/opt`, the
//!   alternatives links and the toolchains' own install roots are bound
//!   read-only; `/tmp` is a private tmpfs; the work directory is the only
//!   writable host path, plus an optional cache directory (Go's build cache,
//!   NuGet) at `/cache`. `/etc/passwd` and `/etc/group` are synthesized with
//!   one entry (some runtimes refuse to start without one).
//! - Memory and process counts are cgroup limits through a transient
//!   `systemd-run --user --scope` when the user manager is reachable. Without
//!   it the fallback is `prlimit --as`, which caps address space rather than
//!   memory and makes runtimes that reserve large heaps (JVM, Node, Go, .NET)
//!   fail to start: the report says which mode ran.
//! - The wall clock is enforced twice: `timeout` inside, and a watchdog here
//!   that kills the chain if it outlives `wall + 10 s`.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use serde::Serialize;

/// Bytes of stdout / stderr kept (the tail).
pub const OUTPUT_TAIL: usize = 16 * 1024;

/// Resource limits for one sandboxed step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Limits {
    /// Wall-clock seconds.
    pub wall_secs: u64,
    /// CPU seconds.
    pub cpu_secs: u64,
    /// Memory, MiB.
    pub memory_mib: u64,
    /// Processes and threads.
    pub tasks: u64,
    /// Largest file the step may write, MiB.
    pub file_mib: u64,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            wall_secs: 30,
            cpu_secs: 30,
            memory_mib: 1024,
            tasks: 64,
            file_mib: 64,
        }
    }
}

/// How the sandbox is built on this host.
#[derive(Debug, Clone, Serialize)]
pub struct SandboxConfig {
    /// The bubblewrap binary.
    pub bwrap: PathBuf,
    /// Whether cgroup limits go through `systemd-run --user --scope`.
    pub systemd_scope: bool,
    /// Extra read-only binds (toolchain install roots outside `/usr`, `/opt`).
    pub extra_ro: Vec<PathBuf>,
    /// A writable cache bound at `/cache`.
    pub cache_dir: Option<PathBuf>,
}

/// What one sandboxed step did.
#[derive(Debug, Clone, Serialize)]
pub struct RunOutcome {
    /// The exit code; `None` when killed by a signal.
    pub exit_code: Option<i32>,
    /// The wall clock ran out.
    pub timed_out: bool,
    /// Tail of stdout.
    pub stdout: String,
    /// Tail of stderr.
    pub stderr: String,
    /// Wall time, ms.
    pub duration_ms: u64,
}

impl RunOutcome {
    /// Exit code 0 within the time limit.
    pub fn passed(&self) -> bool {
        self.exit_code == Some(0) && !self.timed_out
    }
}

/// Find `name` on `PATH`.
pub fn which(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path)
        .map(|dir| dir.join(name))
        .find(|candidate| candidate.is_file())
}

/// Whether `systemd-run --user --scope` works here (a cheap probe).
fn scope_available() -> bool {
    let Some(systemd_run) = which("systemd-run") else {
        return false;
    };
    Command::new(systemd_run)
        .args(["--user", "--scope", "--quiet", "--collect", "--", "true"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

impl SandboxConfig {
    /// Probe the host: bubblewrap, prlimit and timeout are mandatory (no
    /// unsandboxed fallback); the systemd scope is used when it works.
    pub fn probe(cache_dir: Option<PathBuf>) -> Result<Self> {
        let bwrap = which("bwrap").context(
            "bubblewrap (bwrap) is not on PATH: verification never runs teacher code unsandboxed",
        )?;
        for tool in ["prlimit", "timeout"] {
            if which(tool).is_none() {
                bail!("{tool} is not on PATH: the sandbox's limits need it");
            }
        }
        Ok(Self {
            bwrap,
            systemd_scope: scope_available(),
            extra_ro: Vec::new(),
            cache_dir,
        })
    }

    /// Which limit mechanism is in force, for reports.
    pub fn mode(&self) -> &'static str {
        if self.systemd_scope {
            "bubblewrap + cgroup scope (MemoryMax, TasksMax) + prlimit + timeout"
        } else {
            "bubblewrap + prlimit --as (no cgroup scope) + timeout"
        }
    }
}

fn read_tail(mut reader: impl Read) -> String {
    let mut kept: Vec<u8> = Vec::new();
    let mut buffer = [0u8; 8192];
    // Best-effort tail read: a read error ends collection exactly like EOF
    // and the partial output is kept, so the loop condition is the read.
    while let Ok(n) = reader.read(&mut buffer) {
        if n == 0 {
            break;
        }
        kept.extend_from_slice(buffer.get(..n).unwrap_or(&[]));
        if kept.len() > 2 * OUTPUT_TAIL {
            let cut = kept.len() - OUTPUT_TAIL;
            kept.drain(..cut);
        }
    }
    if kept.len() > OUTPUT_TAIL {
        let cut = kept.len() - OUTPUT_TAIL;
        kept.drain(..cut);
    }
    String::from_utf8_lossy(&kept).into_owned()
}

fn write_identity_files(dir: &Path) -> Result<(PathBuf, PathBuf)> {
    let (uid, gid) = current_ids();
    let passwd = dir.join("passwd");
    let group = dir.join("group");
    std::fs::write(
        &passwd,
        format!("sandbox:x:{uid}:{gid}:sandbox:/tmp/home:/bin/false\n"),
    )
    .with_context(|| format!("write {}", passwd.display()))?;
    std::fs::write(&group, format!("sandbox:x:{gid}:\n"))
        .with_context(|| format!("write {}", group.display()))?;
    Ok((passwd, group))
}

/// The real uid and gid, read from `/proc/self/status` (std has no getuid).
fn current_ids() -> (u32, u32) {
    let status =
        std::fs::read_to_string("/proc/self/status").unwrap_or_else(|_| Default::default());
    let field = |name: &str| {
        status
            .lines()
            .find_map(|l| l.strip_prefix(name))
            .and_then(|rest| rest.split_whitespace().next())
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(65_534)
    };
    (field("Uid:"), field("Gid:"))
}

/// Run `argv` inside the sandbox with `workdir` bound at `/work` (the
/// current directory). `env` adds variables to the cleared environment.
pub fn run(
    config: &SandboxConfig,
    workdir: &Path,
    argv: &[String],
    env: &[(String, String)],
    limits: &Limits,
) -> Result<RunOutcome> {
    let Some((program, args)) = argv.split_first() else {
        bail!("an empty sandbox command");
    };
    let mut identity_name = workdir.as_os_str().to_owned();
    identity_name.push(".identity");
    let identity_dir = PathBuf::from(identity_name);
    std::fs::create_dir_all(&identity_dir)
        .with_context(|| format!("create {}", identity_dir.display()))?;
    let (passwd, group) = write_identity_files(&identity_dir)?;
    let mut chain: Vec<String> = Vec::new();
    if config.systemd_scope {
        chain.extend(
            [
                "systemd-run",
                "--user",
                "--scope",
                "--quiet",
                "--collect",
                "-p",
            ]
            .map(str::to_string),
        );
        chain.push(format!("MemoryMax={}M", limits.memory_mib));
        chain.push("-p".to_string());
        chain.push("MemorySwapMax=0".to_string());
        chain.push("-p".to_string());
        chain.push(format!("TasksMax={}", limits.tasks));
        chain.push("--".to_string());
    }
    chain.push("prlimit".to_string());
    chain.push(format!("--cpu={}", limits.cpu_secs.max(1)));
    chain.push("--nofile=256".to_string());
    chain.push(format!(
        "--fsize={}",
        limits.file_mib.saturating_mul(1024 * 1024)
    ));
    if !config.systemd_scope {
        chain.push(format!(
            "--as={}",
            limits.memory_mib.saturating_mul(1024 * 1024)
        ));
    }
    chain.push("--".to_string());
    chain.extend(["timeout", "--signal=TERM", "--kill-after=2s"].map(str::to_string));
    chain.push(format!("{}s", limits.wall_secs.max(1)));
    chain.push(config.bwrap.to_string_lossy().into_owned());
    chain.extend(
        [
            "--unshare-all",
            "--die-with-parent",
            "--new-session",
            "--cap-drop",
            "ALL",
            "--clearenv",
            "--ro-bind",
            "/usr",
            "/usr",
            "--ro-bind-try",
            "/bin",
            "/bin",
            "--ro-bind-try",
            "/lib",
            "/lib",
            "--ro-bind-try",
            "/lib64",
            "/lib64",
            "--ro-bind-try",
            "/opt",
            "/opt",
            "--ro-bind-try",
            "/etc/alternatives",
            "/etc/alternatives",
            "--ro-bind-try",
            "/etc/ld.so.cache",
            "/etc/ld.so.cache",
        ]
        .map(str::to_string),
    );
    for (host, inside) in [(&passwd, "/etc/passwd"), (&group, "/etc/group")] {
        chain.push("--ro-bind".to_string());
        chain.push(host.to_string_lossy().into_owned());
        chain.push(inside.to_string());
    }
    for extra in &config.extra_ro {
        chain.push("--ro-bind".to_string());
        chain.push(extra.to_string_lossy().into_owned());
        chain.push(extra.to_string_lossy().into_owned());
    }
    chain.extend(
        [
            "--dev",
            "/dev",
            "--proc",
            "/proc",
            "--tmpfs",
            "/tmp",
            "--dir",
            "/tmp/home",
        ]
        .map(str::to_string),
    );
    if let Some(cache) = &config.cache_dir {
        std::fs::create_dir_all(cache).with_context(|| format!("create {}", cache.display()))?;
        chain.push("--bind".to_string());
        chain.push(cache.to_string_lossy().into_owned());
        chain.push("/cache".to_string());
    }
    chain.push("--bind".to_string());
    chain.push(workdir.to_string_lossy().into_owned());
    chain.push("/work".to_string());
    chain.extend(["--chdir", "/work"].map(str::to_string));
    let mut base_env: Vec<(String, String)> = vec![
        ("PATH".into(), "/usr/local/bin:/usr/bin:/bin".into()),
        ("HOME".into(), "/tmp/home".into()),
        ("TMPDIR".into(), "/tmp".into()),
        ("LANG".into(), "C.UTF-8".into()),
    ];
    for (key, value) in env {
        base_env.retain(|(k, _)| k != key);
        base_env.push((key.clone(), value.clone()));
    }
    for (key, value) in &base_env {
        chain.push("--setenv".to_string());
        chain.push(key.clone());
        chain.push(value.clone());
    }
    chain.push("--".to_string());
    chain.push(program.clone());
    chain.extend(args.iter().cloned());

    let (launcher, rest) = chain.split_first().context("the sandbox chain is empty")?;
    let started = Instant::now();
    let mut child = Command::new(launcher)
        .args(rest)
        .env_clear()
        .envs(
            [
                "PATH",
                "XDG_RUNTIME_DIR",
                "DBUS_SESSION_BUS_ADDRESS",
                "HOME",
            ]
            .iter()
            .filter_map(|k| std::env::var(k).ok().map(|v| (*k, v))),
        )
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| {
            format!("start the sandbox ({launcher}); bwrap, prlimit and timeout are mandatory")
        })?;
    let stdout = child.stdout.take().context("sandbox has no stdout pipe")?;
    let stderr = child.stderr.take().context("sandbox has no stderr pipe")?;
    let out_reader = std::thread::spawn(move || read_tail(stdout));
    let err_reader = std::thread::spawn(move || read_tail(stderr));
    let deadline = Duration::from_secs(limits.wall_secs.max(1).saturating_add(10));
    let mut watchdog_fired = false;
    let status = loop {
        if let Some(status) = child.try_wait().context("wait for the sandbox")? {
            break status;
        }
        if started.elapsed() > deadline {
            watchdog_fired = true;
            child.kill().context("kill an overdue sandbox")?;
            break child.wait().context("reap an overdue sandbox")?;
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    let duration_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);
    let stdout = out_reader
        .join()
        .map_err(|e| anyhow::anyhow!("the sandbox stdout reader stopped: {e:?}"))?;
    let stderr = err_reader
        .join()
        .map_err(|e| anyhow::anyhow!("the sandbox stderr reader stopped: {e:?}"))?;
    let exit_code = status.code();
    let timed_out = watchdog_fired || matches!(exit_code, Some(124 | 137));
    Ok(RunOutcome {
        exit_code,
        timed_out,
        stdout,
        stderr,
        duration_ms,
    })
}
