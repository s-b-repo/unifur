//! Verification of one domain's teacher traces.
//!
//! Every trace gets, in order:
//!
//! 1. the offensive-content policy ([`super::policy::check_answer`]) —
//!    `reject`;
//! 2. AntiCheat's secret scan ([`crate::cheat::scan_secrets`]) — `quarantine`,
//!    with every stored excerpt and the completion itself passed through
//!    [`crate::cheat::redact_secrets`];
//! 3. AntiCheat's data gate exactly as the trainer's loader applies it
//!    ([`crate::cheat::CheatGate::inspect`] with the prompt), plus the
//!    polyglot catalogue for the language — `quarantine`;
//! 4. decontamination against the eval n-gram index — `reject`;
//! 5. execution at the contract's level in [`super::sandbox`]: `run`
//!    compiles and executes the answer's own checks, `compile` builds it,
//!    `syntax` checks well-formedness, `none` labels it unverified
//!    (`keep-flagged`), and a prose answer is `keep-flagged` as
//!    `policy-only`. A failing step is a `reject` naming the step.
//!
//! Decisions are [`DecisionRecord`]s (`decisions.jsonl`), appended and
//! fsynced per trace, so a rerun verifies only what is left. Accepted rows go
//! to `accepted.jsonl`, refused ones (redacted) to `quarantine.jsonl`.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{bail, Context, Result};
use serde_json::{json, Value};

use super::contract::VerifyLevel;
use super::curriculum::{contaminated, Item};
use super::sandbox::{self, Limits, SandboxConfig};
use super::{policy, DomainRef};
use crate::cheat::{self, CheatGate, Severity};
use crate::codegen_eval::CorpusIndex;
use crate::provenance::review::{decision_report, DecisionRecord};

/// Format tag of the verification report and done marker.
pub const VERIFY_FORMAT: &str = "specialist-verify/1";

/// Characters of a redacted completion kept in a decision excerpt.
const EXCERPT_CHARS: usize = 400;

/// Toolchains found on this host.
#[derive(Debug, Clone, Default)]
pub struct Toolchains {
    /// Tool name -> the program to run inside the sandbox.
    pub found: BTreeMap<String, PathBuf>,
    /// Install roots outside `/usr` and `/opt` to bind read-only.
    pub binds: BTreeSet<PathBuf>,
    /// Tools looked for and not found (or unusable), with why.
    pub missing: BTreeMap<String, String>,
    /// The .NET targeting pack version (`6.0.9`), when one is installed.
    pub dotnet_pack: Option<String>,
}

fn under_system(path: &Path) -> bool {
    ["/usr/", "/bin/", "/lib/", "/lib64/", "/opt/"]
        .iter()
        .any(|p| path.starts_with(p))
}

fn home_dir() -> Option<PathBuf> {
    std::env::var_os("HOME").map(PathBuf::from)
}

/// The compiler a `solc-select` shim at `shim` would run, read from `home`.
///
/// `solc-select` installs `solc` as a Python script that picks a compiler
/// from `~/.solc-select` at run time (`SOLC_VERSION`, else `global-version`)
/// and downloads it when absent. The sandbox gives teacher code a private
/// `HOME` and no network, so the shim would find nothing and fail every
/// Solidity compile. Resolving it here hands the sandbox the real binary
/// (`artifacts/solc-<v>/solc-<v>`). `None` when `shim` is not a
/// `solc-select` shim or the selected compiler is not installed.
pub(super) fn solc_select_artifact(
    home: &Path,
    shim: &Path,
    solc_version: Option<&str>,
) -> Option<PathBuf> {
    let script = std::fs::read(shim).ok()?;
    if !script.starts_with(b"#!") || !String::from_utf8_lossy(&script).contains("solc_select") {
        return None;
    }
    let root = home.join(".solc-select");
    let version = match solc_version.map(str::trim).filter(|v| !v.is_empty()) {
        Some(v) => v.to_string(),
        None => std::fs::read_to_string(root.join("global-version"))
            .ok()?
            .trim()
            .to_string(),
    };
    if version.is_empty() || version.contains(['/', '\\']) || version.contains("..") {
        return None;
    }
    let name = format!("solc-{version}");
    let artifact = root.join("artifacts").join(&name).join(&name);
    artifact.is_file().then_some(artifact)
}

fn highest_version(dir: &Path) -> Option<String> {
    let mut versions: Vec<(Vec<u64>, String)> = std::fs::read_dir(dir)
        .ok()?
        .filter_map(|e| e.ok())
        .filter_map(|e| e.file_name().into_string().ok())
        .filter_map(|name| {
            let parts: Option<Vec<u64>> = name.split('.').map(|p| p.parse().ok()).collect();
            parts.map(|p| (p, name))
        })
        .collect();
    versions.sort();
    versions.pop().map(|(_, name)| name)
}

/// Run `<tool> --version` (or the tool's spelling of it) on the host, with
/// a 30 s bound; `Err` names why the tool is unusable.
fn probe_tool(program: &Path, tool: &str) -> Result<()> {
    let flag = match tool {
        "java" => "-version",
        "go" => "version",
        "nasm" => "-v",
        _ => "--version",
    };
    let mut child = Command::new(program)
        .arg(flag)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::piped())
        .env("DOTNET_CLI_TELEMETRY_OPTOUT", "1")
        .env("POWERSHELL_TELEMETRY_OPTOUT", "1")
        .spawn()
        .map_err(|err| anyhow::anyhow!("unusable: {err}"))?;
    let started = std::time::Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) if status.success() => return Ok(()),
            Ok(Some(status)) => {
                let mut err = String::new();
                if let Some(mut pipe) = child.stderr.take() {
                    drop(std::io::Read::read_to_string(&mut pipe, &mut err)); // best-effort detail
                }
                let tail: String = err
                    .lines()
                    .last()
                    .unwrap_or_default() // audit-allow: an absent Option uses its existing default value; this does not discard a Result
                    .chars()
                    .take(200)
                    .collect();
                return Err(anyhow::anyhow!(
                    "unusable: `{tool} {flag}` exited {status}: {tail}"
                ));
            }
            Ok(None) if started.elapsed() > std::time::Duration::from_secs(30) => {
                drop(child.kill()); // the probe is abandoned either way
                drop(child.wait()); // reap it; its status no longer matters
                return Err(anyhow::anyhow!(
                    "unusable: `{tool} {flag}` did not finish in 30 s"
                ));
            }
            Ok(None) => std::thread::sleep(std::time::Duration::from_millis(20)),
            Err(err) => return Err(anyhow::anyhow!("unusable: {err}")),
        }
    }
}

impl Toolchains {
    /// Look for every tool the verification recipes use.
    pub fn discover() -> Self {
        let mut out = Self::default();
        for tool in [
            "python3", "gcc", "g++", "node", "go", "java", "dotnet", "php", "ruby", "sqlite3",
            "bash", "pwsh", "nasm", "ld", "solc",
        ] {
            out.add(tool);
        }
        out.add_rustc();
        out.add_dotnet_pack();
        out
    }

    fn add(&mut self, tool: &str) {
        let Some(found) = sandbox::which(tool) else {
            self.missing
                .insert(tool.to_string(), "not on PATH".to_string());
            return;
        };
        let mut real = std::fs::canonicalize(&found).unwrap_or(found);
        if tool == "solc" {
            if let Some(home) = home_dir() {
                let version = std::env::var("SOLC_VERSION").ok();
                match solc_select_artifact(&home, &real, version.as_deref()) {
                    Some(artifact) => real = artifact,
                    None if std::fs::read(&real)
                        .is_ok_and(|s| String::from_utf8_lossy(&s).contains("solc_select")) =>
                    {
                        // A solc-select shim with no installed compiler would try
                        // to download one inside the network-less sandbox.
                        self.missing.insert(
                            tool.to_string(),
                            "solc-select shim with no installed compiler for the selected version"
                                .to_string(),
                        );
                        return;
                    }
                    None => {}
                }
            }
        }
        if let Err(why) = probe_tool(&real, tool) {
            // A wrapper that is on PATH but cannot run (a broken version
            // manager shim) would reject every trace as a failed compile; it
            // is a missing toolchain, and its traces are labelled unverified.
            self.missing.insert(tool.to_string(), why.to_string());
            return;
        }
        if !under_system(&real) {
            let home_local = home_dir().map(|h| h.join(".local"));
            let parent = real.parent().map(Path::to_path_buf);
            let bind = match parent {
                Some(dir) if dir.file_name().is_some_and(|n| n == "bin") => match dir.parent() {
                    Some(root)
                        if Some(root.to_path_buf()) != home_local
                            && Some(root.to_path_buf()) != home_dir() =>
                    {
                        root.to_path_buf()
                    }
                    _ => real.clone(),
                },
                _ => real.clone(),
            };
            self.binds.insert(bind);
        }
        self.found.insert(tool.to_string(), real);
    }

    fn add_rustc(&mut self) {
        // `/usr/bin/rustc` is often a rustup proxy that needs `~/.rustup`;
        // the real compiler lives in the active toolchain's sysroot.
        let sysroot = Command::new("rustc")
            .args(["--print", "sysroot"])
            .env("RUSTUP_AUTO_INSTALL", "0")
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| PathBuf::from(String::from_utf8_lossy(&o.stdout).trim()));
        match sysroot {
            Some(root) if root.join("bin/rustc").is_file() => {
                let root = std::fs::canonicalize(&root).unwrap_or(root);
                if !under_system(&root) {
                    self.binds.insert(root.clone());
                }
                self.found
                    .insert("rustc".to_string(), root.join("bin/rustc"));
            }
            _ => {
                self.missing
                    .insert("rustc".to_string(), "no rustc sysroot".to_string());
            }
        }
    }

    fn add_dotnet_pack(&mut self) {
        let Some(dotnet) = self.found.get("dotnet") else {
            return;
        };
        let Some(root) = dotnet.parent() else { return };
        self.dotnet_pack = highest_version(&root.join("packs/Microsoft.NETCore.App.Ref"));
        if self.dotnet_pack.is_none() {
            self.missing.insert(
                "dotnet".to_string(),
                "no Microsoft.NETCore.App.Ref targeting pack".to_string(),
            );
        }
    }

    fn program(&self, tool: &str) -> Result<String> {
        self.found
            .get(tool)
            .map(|p| p.to_string_lossy().into_owned())
            .ok_or_else(|| anyhow::anyhow!("{tool}"))
    }
}

/// One sandboxed step.
#[derive(Debug, Clone)]
pub struct Step {
    /// `compile` or `run`.
    pub phase: &'static str,
    /// The command.
    pub argv: Vec<String>,
    /// Extra environment.
    pub env: Vec<(String, String)>,
    /// Its limits.
    pub limits: Limits,
}

/// Files to write and steps to run.
#[derive(Debug, Clone, Default)]
pub struct Recipe {
    /// `(relative path, content)`.
    pub files: Vec<(String, String)>,
    /// In order; the first failure decides.
    pub steps: Vec<Step>,
}

fn limits(wall: u64, cpu: u64, memory_mib: u64, tasks: u64) -> Limits {
    Limits {
        wall_secs: wall,
        cpu_secs: cpu,
        memory_mib,
        tasks,
        file_mib: 64,
    }
}

fn step(phase: &'static str, argv: Vec<String>, env: Vec<(&str, &str)>, l: Limits) -> Step {
    Step {
        phase,
        argv,
        env: env
            .into_iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect(),
        limits: l,
    }
}

fn s(text: &str) -> String {
    text.to_string()
}

/// The language aliases a fenced block may carry for `key`.
fn fence_aliases(key: &str) -> &'static [&'static str] {
    match key {
        "rust" => &["rust", "rs"],
        "python" => &["python", "py", "python3"],
        "c" => &["c", "h"],
        "cpp" => &["cpp", "c++", "cc", "cxx", "hpp"],
        "js_ts" => &["javascript", "js", "mjs", "typescript", "ts"],
        "go" => &["go", "golang"],
        "java" => &["java"],
        "csharp" => &["csharp", "cs", "c#"],
        "php" => &["php"],
        "ruby" => &["ruby", "rb"],
        "sql" => &["sql", "sqlite"],
        "shell" => &["bash", "sh", "shell"],
        "powershell" => &["powershell", "ps1", "pwsh"],
        "assembly_x86_64" => &["nasm", "asm", "assembly", "x86asm", "s"],
        "solidity" => &["solidity", "sol"],
        "web" => &["html"],
        _ => &[],
    }
}

/// The answer's source file: the longest fenced block tagged with the
/// language (else the longest block), or the whole answer when it has no
/// fence (the code-only system prompt allows a bare file).
pub fn extract_code(answer: &str, key: &str) -> Option<String> {
    let aliases = fence_aliases(key);
    let mut blocks: Vec<(String, String)> = Vec::new();
    let mut current: Option<(String, String)> = None;
    for line in answer.lines() {
        let trimmed = line.trim_start();
        if let Some(info) = trimmed.strip_prefix("```") {
            match current.take() {
                Some(block) => blocks.push(block),
                None => {
                    let tag = info
                        .split_whitespace()
                        .next()
                        .unwrap_or_default() // audit-allow: an absent Option uses its existing default value; this does not discard a Result
                        .to_lowercase();
                    current = Some((tag, String::new()));
                }
            }
            continue;
        }
        if let Some((_, body)) = current.as_mut() {
            body.push_str(line);
            body.push('\n');
        }
    }
    if let Some(block) = current {
        blocks.push(block);
    }
    if blocks.is_empty() {
        let bare = answer.trim();
        return (!bare.is_empty()).then(|| format!("{bare}\n"));
    }
    let tagged = blocks
        .iter()
        .filter(|(tag, _)| aliases.contains(&tag.as_str()))
        .max_by_key(|(_, body)| body.len());
    tagged
        .or_else(|| blocks.iter().max_by_key(|(_, body)| body.len()))
        .map(|(_, body)| body.clone())
        .filter(|body| !body.trim().is_empty())
}

/// The recipe for a code answer, or the name of the missing tool.
pub fn recipe(key: &str, file_ext: &str, code: &str, tools: &Toolchains) -> Result<Recipe> {
    let run_limits = limits(30, 30, 1024, 64);
    let p = |tool: &str| tools.program(tool);
    let file = |name: &str| vec![(name.to_string(), code.to_string())];
    Ok(match key {
        "rust" => {
            let rustc = p("rustc")?;
            let tests = code.contains("#[test]");
            let mut compile = vec![rustc, s("--edition"), s("2021")];
            if tests {
                compile.push(s("--test"));
            }
            compile.extend([s("-o"), s("prog"), s("main.rs")]);
            Recipe {
                files: file("main.rs"),
                steps: vec![
                    step("compile", compile, vec![], limits(120, 120, 2048, 64)),
                    step("run", vec![s("./prog")], vec![], run_limits),
                ],
            }
        }
        "python" => Recipe {
            files: file("main.py"),
            steps: vec![step(
                "run",
                vec![p("python3")?, s("-I"), s("main.py")],
                vec![("PYTHONDONTWRITEBYTECODE", "1")],
                run_limits,
            )],
        },
        "c" | "cpp" => {
            let (compiler, name, std) = if key == "c" {
                (p("gcc")?, "main.c", "-std=c17")
            } else {
                (p("g++")?, "main.cpp", "-std=c++20")
            };
            let mut argv = vec![
                compiler,
                s(std),
                s("-O1"),
                s("-Wall"),
                s("-o"),
                s("prog"),
                s(name),
            ];
            if key == "c" {
                argv.push(s("-lm"));
            }
            Recipe {
                files: file(name),
                steps: vec![
                    step("compile", argv, vec![], limits(90, 90, 2048, 64)),
                    step("run", vec![s("./prog")], vec![], run_limits),
                ],
            }
        }
        "js_ts" => {
            let name = if file_ext == ".ts" {
                "main.ts"
            } else {
                "main.mjs"
            };
            Recipe {
                files: file(name),
                steps: vec![step(
                    "run",
                    vec![p("node")?, s(name)],
                    vec![],
                    limits(30, 30, 2048, 64),
                )],
            }
        }
        "go" => Recipe {
            files: file("main.go"),
            steps: vec![step(
                "run",
                vec![p("go")?, s("run"), s("main.go")],
                vec![
                    ("GOCACHE", "/cache/go-build"),
                    ("GOPATH", "/tmp/gopath"),
                    ("GOPROXY", "off"),
                    ("GOTOOLCHAIN", "local"),
                    ("GOFLAGS", "-mod=mod"),
                    ("GOMAXPROCS", "2"),
                ],
                limits(240, 300, 3072, 256),
            )],
        },
        "java" => Recipe {
            files: file("Main.java"),
            steps: vec![step(
                "run",
                vec![
                    p("java")?,
                    s("-Xmx512m"),
                    s("-XX:+UseSerialGC"),
                    s("Main.java"),
                ],
                vec![],
                limits(90, 120, 2048, 128),
            )],
        },
        "csharp" => {
            let dotnet = p("dotnet")?;
            let pack = tools
                .dotnet_pack
                .clone()
                .ok_or_else(|| anyhow::anyhow!("dotnet"))?;
            let major = pack.split('.').next().unwrap_or("6").to_string();
            let project = format!(
                "<Project Sdk=\"Microsoft.NET.Sdk\"><PropertyGroup><OutputType>Exe</OutputType>\
                 <TargetFramework>net{major}.0</TargetFramework><ImplicitUsings>enable</ImplicitUsings>\
                 <Nullable>enable</Nullable><UseAppHost>false</UseAppHost></PropertyGroup><ItemGroup>\
                 <FrameworkReference Update=\"Microsoft.NETCore.App\" TargetingPackVersion=\"{pack}\" />\
                 <KnownFrameworkReference Update=\"Microsoft.NETCore.App\" TargetingPackVersion=\"{pack}\" />\
                 <KnownFrameworkReference Update=\"Microsoft.AspNetCore.App\" TargetingPackVersion=\"{pack}\" />\
                 </ItemGroup></Project>\n"
            );
            let nuget = "<?xml version=\"1.0\" encoding=\"utf-8\"?><configuration><packageSources>\
                         <clear /></packageSources></configuration>\n";
            Recipe {
                files: vec![
                    (s("Program.cs"), code.to_string()),
                    (s("app.csproj"), project),
                    (s("NuGet.Config"), s(nuget)),
                ],
                steps: vec![step(
                    "run",
                    vec![
                        dotnet,
                        s("run"),
                        s("--nologo"),
                        s("-p:UseSharedCompilation=false"),
                    ],
                    vec![
                        ("DOTNET_CLI_TELEMETRY_OPTOUT", "1"),
                        ("DOTNET_NOLOGO", "1"),
                        ("DOTNET_SKIP_FIRST_TIME_EXPERIENCE", "1"),
                        ("DOTNET_CLI_HOME", "/tmp/home"),
                        ("NUGET_PACKAGES", "/cache/nuget"),
                        ("MSBUILDDISABLENODEREUSE", "1"),
                        ("DOTNET_CLI_WORKLOAD_UPDATE_NOTIFY_DISABLE", "1"),
                    ],
                    limits(300, 400, 3072, 512),
                )],
            }
        }
        "php" => {
            let body = if code.trim_start().starts_with("<?php") {
                code.to_string()
            } else {
                format!("<?php\n{code}")
            };
            Recipe {
                files: vec![(s("main.php"), body)],
                steps: vec![step(
                    "run",
                    vec![p("php")?, s("main.php")],
                    vec![],
                    run_limits,
                )],
            }
        }
        "ruby" => Recipe {
            files: file("main.rb"),
            steps: vec![step(
                "run",
                vec![p("ruby")?, s("main.rb")],
                vec![],
                run_limits,
            )],
        },
        "sql" => Recipe {
            files: file("main.sql"),
            steps: vec![step(
                "run",
                vec![
                    p("sqlite3")?,
                    s("-bail"),
                    s("-batch"),
                    s(":memory:"),
                    s(".read main.sql"),
                ],
                vec![],
                run_limits,
            )],
        },
        "shell" => Recipe {
            files: file("main.sh"),
            steps: vec![step(
                "run",
                vec![p("bash")?, s("main.sh")],
                vec![],
                run_limits,
            )],
        },
        "powershell" => Recipe {
            files: file("main.ps1"),
            steps: vec![step(
                "run",
                vec![
                    p("pwsh")?,
                    s("-NoProfile"),
                    s("-NonInteractive"),
                    s("-File"),
                    s("main.ps1"),
                ],
                vec![
                    ("POWERSHELL_TELEMETRY_OPTOUT", "1"),
                    ("DOTNET_CLI_TELEMETRY_OPTOUT", "1"),
                ],
                limits(90, 90, 2048, 128),
            )],
        },
        "assembly_x86_64" => Recipe {
            files: file("main.asm"),
            steps: vec![
                step(
                    "compile",
                    vec![
                        p("nasm")?,
                        s("-f"),
                        s("elf64"),
                        s("-o"),
                        s("main.o"),
                        s("main.asm"),
                    ],
                    vec![],
                    run_limits,
                ),
                step(
                    "compile",
                    vec![p("ld")?, s("-o"), s("prog"), s("main.o")],
                    vec![],
                    run_limits,
                ),
            ],
        },
        "solidity" => Recipe {
            files: file("main.sol"),
            steps: vec![step(
                "compile",
                vec![p("solc")?, s("--bin"), s("main.sol")],
                vec![],
                limits(60, 60, 1024, 32),
            )],
        },
        other => return Err(anyhow::anyhow!("no recipe for {other}")),
    })
}

const VOID_ELEMENTS: &[&str] = &[
    "area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source",
    "track", "wbr",
];

/// A structural HTML5 check: a doctype, every non-void element closed in
/// order, comments terminated, and `<style>` CSS with balanced braces.
pub fn html_well_formed(doc: &str) -> Result<(), String> {
    let lower = doc.to_lowercase();
    if !lower.trim_start().starts_with("<!doctype html") {
        return Err("no <!DOCTYPE html>".to_string());
    }
    let mut stack: Vec<String> = Vec::new();
    let mut at = 0usize;
    while let Some(offset) = lower.get(at..).and_then(|rest| rest.find('<')) {
        let start = at + offset;
        let rest = lower.get(start..).unwrap_or_default(); // audit-allow: an absent Option uses its existing default value; this does not discard a Result
        if rest.starts_with("<!--") {
            let end = rest.find("-->").ok_or("unterminated comment")?;
            at = start + end + 3;
            continue;
        }
        if rest.starts_with("<!") {
            let end = rest.find('>').ok_or("unterminated declaration")?;
            at = start + end + 1;
            continue;
        }
        let end = rest.find('>').ok_or("unterminated tag")?;
        let inner = rest.get(1..end).unwrap_or_default(); // audit-allow: an absent Option uses its existing default value; this does not discard a Result
        at = start + end + 1;
        if let Some(name) = inner.strip_prefix('/') {
            let name = name.trim().to_string();
            match stack.pop() {
                Some(open) if open == name => {}
                Some(open) => return Err(format!("</{name}> closes <{open}>")),
                None => return Err(format!("</{name}> closes nothing")),
            }
            continue;
        }
        let name: String = inner
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '-')
            .collect();
        if name.is_empty() {
            continue;
        }
        if VOID_ELEMENTS.contains(&name.as_str()) || inner.trim_end().ends_with('/') {
            continue;
        }
        if name == "script" || name == "style" {
            let close = format!("</{name}");
            let body_end = lower
                .get(at..)
                .and_then(|r| r.find(&close))
                .ok_or_else(|| format!("unterminated <{name}>"))?;
            let body = lower.get(at..at + body_end).unwrap_or_default(); // audit-allow: an absent Option uses its existing default value; this does not discard a Result
            if name == "style" {
                css_balanced(body)?;
            }
            at += body_end;
            stack.push(name);
            continue;
        }
        stack.push(name);
    }
    match stack.last() {
        Some(open) => Err(format!("<{open}> is never closed")),
        None => Ok(()),
    }
}

fn css_balanced(css: &str) -> Result<(), String> {
    let mut depth = 0i64;
    let mut rest = css;
    while !rest.is_empty() {
        if let Some(after) = rest.strip_prefix("/*") {
            let end = after.find("*/").ok_or("unterminated CSS comment")?;
            rest = after.get(end + 2..).unwrap_or_default(); // audit-allow: an absent Option uses its existing default value; this does not discard a Result
            continue;
        }
        let mut chars = rest.chars();
        match chars.next() {
            Some('{') => depth += 1,
            Some('}') => {
                depth -= 1;
                if depth < 0 {
                    return Err("unbalanced '}' in CSS".to_string());
                }
            }
            _ => {}
        }
        rest = chars.as_str();
    }
    if depth == 0 {
        Ok(())
    } else {
        Err("unbalanced '{' in CSS".to_string())
    }
}

/// Where and how verification runs.
pub struct VerifyContext {
    /// The sandbox (mandatory for `run` and `compile`).
    pub sandbox: SandboxConfig,
    /// Toolchains on this host.
    pub tools: Toolchains,
    /// Scratch root for per-trace work directories (throwaway).
    pub scratch: PathBuf,
    /// The eval n-gram index.
    pub eval: CorpusIndex,
}

/// The verdict on one trace.
#[derive(Debug, Clone)]
pub struct Verdict {
    /// `keep`, `keep-flagged`, `quarantine` or `reject`.
    pub decision: String,
    /// Why (empty for a plain keep).
    pub reasons: Vec<String>,
    /// `run-passed`, `compile-passed`, `syntax-passed`, `policy-only`,
    /// `unverified:<why>`, or the failing step.
    pub verification: String,
    /// The completion with secrets redacted.
    pub completion: String,
    /// Each sandbox step's outcome (exit, timing, output tails).
    pub steps: Vec<Value>,
}

fn verdict(decision: &str, reasons: Vec<String>, verification: &str, completion: &str) -> Verdict {
    Verdict {
        decision: decision.to_string(),
        reasons,
        verification: verification.to_string(),
        completion: completion.to_string(),
        steps: Vec::new(),
    }
}

fn polyglot_for(key: &str) -> Option<crate::polyglot::Lang> {
    let name = match key {
        "js_ts" => "javascript",
        "assembly_x86_64" | "web" => return None,
        other => other,
    };
    crate::polyglot::Lang::from_name(name)
}

/// Verify one trace of `item`.
pub fn verify_trace(
    item: &Item,
    completion: &str,
    offensive: bool,
    ctx: &VerifyContext,
) -> Result<Verdict> {
    let redacted = cheat::redact_secrets(completion);
    if completion.trim().is_empty() {
        return Ok(verdict(
            "reject",
            vec![s("empty-answer")],
            "none",
            &redacted,
        ));
    }
    let refused = policy::check_answer(completion, offensive);
    if !refused.is_empty() {
        return Ok(verdict("reject", refused, "policy-refused", &redacted));
    }
    let secrets = cheat::scan_secrets(completion);
    if !secrets.is_clean() {
        let reasons = secrets
            .findings
            .iter()
            .map(|f| {
                format!(
                    "secret:{}@{}",
                    f.class.as_str(),
                    f.line.map_or_else(|| s("?"), |l| l.to_string())
                )
            })
            .collect();
        return Ok(verdict("quarantine", reasons, "secret-found", &redacted));
    }
    let code_item = item.answer_format == "code";
    let snippet = if code_item {
        super::generate::snippet_language_for_key(&item.key)
    } else {
        cheat::SnippetLanguage::Other
    };
    let mut summary = cheat::ScanSummary::default();
    let mut offending =
        CheatGate::patterns_only().inspect(Some(&item.prompt), completion, snippet, &mut summary);
    if code_item {
        if let Some(lang) = polyglot_for(&item.key) {
            let report =
                cheat::scan_snippet_lang(completion, lang, &cheat::MixingPolicy::default());
            offending.extend(
                report
                    .findings
                    .iter()
                    .filter(|f| f.severity >= Severity::Evasion)
                    .map(|f| f.class.as_str().to_string()),
            );
        }
    }
    offending.sort();
    offending.dedup();
    if !offending.is_empty() {
        let reasons = offending
            .into_iter()
            .map(|c| format!("cheat:{c}"))
            .collect();
        return Ok(verdict(
            "quarantine",
            reasons,
            "anticheat-flagged",
            &redacted,
        ));
    }
    if let Some(overlap) = contaminated(&ctx.eval, completion) {
        return Ok(verdict(
            "reject",
            vec![format!("contaminated:{overlap:.3}")],
            "contaminated",
            &redacted,
        ));
    }
    let level = super::contract::VerifyLevel::parse(&item.verify)?;
    if !code_item || level == VerifyLevel::Policy {
        return Ok(verdict(
            "keep-flagged",
            vec![s("policy-only")],
            "policy-only",
            &redacted,
        ));
    }
    if level == VerifyLevel::None {
        return Ok(verdict(
            "keep-flagged",
            vec![s("unverified:no-toolchain-on-host")],
            "unverified:no-toolchain-on-host",
            &redacted,
        ));
    }
    let Some(code) = extract_code(completion, &item.key) else {
        return Ok(verdict("reject", vec![s("no-code")], "no-code", &redacted));
    };
    if level == VerifyLevel::Syntax {
        return Ok(match html_well_formed(&code) {
            Ok(()) => verdict("keep", Vec::new(), "syntax-passed", &redacted),
            Err(why) => verdict(
                "reject",
                vec![format!("verify:syntax:{why}")],
                "syntax-failed",
                &redacted,
            ),
        });
    }
    let plan = match recipe(&item.key, &item.file_ext, &code, &ctx.tools) {
        Ok(plan) => plan,
        Err(tool) => {
            let why = format!("unverified:toolchain-missing:{tool}");
            return Ok(verdict("keep-flagged", vec![why.clone()], &why, &redacted));
        }
    };
    let work = ctx.scratch.join(format!("{}-{}", item.key, item.id));
    if work.exists() {
        std::fs::remove_dir_all(&work).with_context(|| format!("clear {}", work.display()))?;
    }
    std::fs::create_dir_all(&work).with_context(|| format!("create {}", work.display()))?;
    for (name, content) in &plan.files {
        std::fs::write(work.join(name), content)
            .with_context(|| format!("write {}", work.join(name).display()))?;
    }
    let mut out = verdict("keep", Vec::new(), "", &redacted);
    let mut failed = None;
    for st in &plan.steps {
        let result = sandbox::run(&ctx.sandbox, &work, &st.argv, &st.env, &st.limits)?;
        out.steps.push(json!({
            "phase": st.phase,
            "argv": st.argv,
            "exit_code": result.exit_code,
            "timed_out": result.timed_out,
            "duration_ms": result.duration_ms,
            "stdout_tail": cheat::redact_secrets(&tail(&result.stdout, 2000)),
            "stderr_tail": cheat::redact_secrets(&tail(&result.stderr, 2000)),
        }));
        if !result.passed() {
            failed = Some(if result.timed_out {
                format!("verify:{}-timeout", st.phase)
            } else {
                format!(
                    "verify:{}-failed(exit {})",
                    st.phase,
                    result
                        .exit_code
                        .map_or_else(|| s("signal"), |c| c.to_string())
                )
            });
            break;
        }
    }
    let cleanup = std::fs::remove_dir_all(&work);
    let mut identity = work.as_os_str().to_owned();
    identity.push(".identity");
    drop(std::fs::remove_dir_all(PathBuf::from(identity))); // scratch: a leftover is harmless
    cleanup.with_context(|| format!("remove {}", work.display()))?;
    match failed {
        Some(reason) => {
            out.decision = s("reject");
            out.verification = reason.clone();
            out.reasons = vec![reason];
        }
        None => {
            out.verification = if level == VerifyLevel::Run {
                s("run-passed")
            } else {
                s("compile-passed")
            };
        }
    }
    Ok(out)
}

fn tail(text: &str, chars: usize) -> String {
    let count = text.chars().count();
    text.chars().skip(count.saturating_sub(chars)).collect()
}

/// One domain's verification inputs.
pub struct DomainConfig<'a> {
    /// The run directory.
    pub run_dir: &'a Path,
    /// The domain.
    pub domain: &'a DomainRef,
    /// Whether it is an offensive-research field.
    pub offensive: bool,
    /// Its curriculum.
    pub items: &'a [Item],
    /// Worker threads.
    pub jobs: usize,
    /// Require the generation done marker before writing this stage's.
    pub require_generation_done: bool,
}

/// Verify (or resume verifying) every trace of a domain; writes the report,
/// and `DONE.json` once every trace is decided.
pub fn verify_domain(config: &DomainConfig<'_>, ctx: &VerifyContext) -> Result<Value> {
    let teacher = super::teacher_dir(config.run_dir, config.domain);
    let out_dir = super::verified_dir(config.run_dir, config.domain);
    std::fs::create_dir_all(&out_dir).with_context(|| format!("create {}", out_dir.display()))?;
    std::fs::create_dir_all(&ctx.scratch)
        .with_context(|| format!("create {}", ctx.scratch.display()))?;
    let generation_done = teacher.join("DONE.json").is_file();
    if config.require_generation_done && !generation_done {
        bail!(
            "generation of {} is not done ({} is missing): run its generate job first",
            config.domain.id(),
            teacher.join("DONE.json").display()
        );
    }
    let decisions_path = out_dir.join("decisions.jsonl");
    let accepted_path = out_dir.join("accepted.jsonl");
    let quarantine_path = out_dir.join("quarantine.jsonl");
    let decided: BTreeSet<String> = super::read_jsonl_values(&decisions_path)?
        .iter()
        .filter_map(|v| {
            v.get("trace_id")
                .and_then(Value::as_str)
                .map(str::to_string)
        })
        .collect();
    let by_trace: HashMap<&str, &Item> = config
        .items
        .iter()
        .map(|i| (i.trace_id.as_str(), i))
        .collect();
    let traces = super::read_jsonl_values(&teacher.join("traces.jsonl"))?;
    let mut orphans = 0usize;
    let mut pending: Vec<(usize, Value, &Item)> = Vec::new();
    for (line, trace) in traces.into_iter().enumerate() {
        let Some(id) = trace.get("id").and_then(Value::as_str) else {
            orphans += 1;
            continue;
        };
        match by_trace.get(id) {
            Some(item) if !decided.contains(id) => pending.push((line + 1, trace.clone(), item)),
            Some(_) => {}
            None => orphans += 1,
        }
    }
    let jobs = config.jobs.max(1);
    let (tx, rx) = std::sync::mpsc::channel::<(usize, Result<Verdict>)>();
    let chunks: Vec<Vec<usize>> = (0..jobs)
        .map(|w| (w..pending.len()).step_by(jobs).collect())
        .collect();
    let pending_ref = &pending;
    let mut written = 0usize;
    std::thread::scope(|scope| -> Result<()> {
        for chunk in chunks {
            let tx = tx.clone();
            scope.spawn(move || {
                for index in chunk {
                    let Some((_, trace, item)) = pending_ref.get(index) else {
                        continue;
                    };
                    let completion = trace
                        .get("completion")
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    let result = verify_trace(item, completion, config.offensive, ctx);
                    if tx.send((index, result)).is_err() {
                        return;
                    }
                }
            });
        }
        drop(tx);
        for (index, result) in rx {
            let Some((line, trace, item)) = pending_ref.get(index) else {
                continue;
            };
            let v = result.with_context(|| format!("verify trace of item {}", item.id))?;
            record(
                config.domain,
                item,
                trace,
                *line,
                &v,
                (&decisions_path, &accepted_path, &quarantine_path),
            )?;
            written += 1;
        }
        Ok(())
    })?;
    let records: Vec<DecisionRecord> = super::read_jsonl_values(&decisions_path)?
        .into_iter()
        .enumerate()
        .map(|(n, v)| {
            serde_json::from_value(v).with_context(|| {
                format!(
                    "{} row {} is not a decision record",
                    decisions_path.display(),
                    n + 1
                )
            })
        })
        .collect::<Result<_>>()?;
    let mut by_verification: BTreeMap<String, usize> = BTreeMap::new();
    for v in super::read_jsonl_values(&decisions_path)? {
        let key = v
            .get("verification")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_string();
        *by_verification.entry(key).or_insert(0) += 1;
    }
    let all_decided = pending.len() == written;
    let report = json!({
        "format": VERIFY_FORMAT,
        "domain": config.domain.id(),
        "sandbox": ctx.sandbox.mode(),
        "toolchains_missing": ctx.tools.missing,
        "traces_decided": records.len(),
        "decided_this_run": written,
        "orphan_traces": orphans,
        "by_verification": by_verification,
        "decisions": decision_report(&records),
        "generation_done": generation_done,
    });
    super::write_json(&out_dir.join("report.json"), &report)?;
    if generation_done && all_decided {
        super::write_json(
            &out_dir.join("DONE.json"),
            &json!({"format": VERIFY_FORMAT, "domain": config.domain.id(),
                    "decided": records.len(), "orphan_traces": orphans}),
        )?;
    }
    Ok(report)
}

fn record(
    domain: &DomainRef,
    item: &Item,
    trace: &Value,
    line: usize,
    v: &Verdict,
    paths: (&Path, &Path, &Path),
) -> Result<()> {
    let (decisions, accepted, quarantine) = paths;
    let str_of = |k: &str| {
        trace
            .get(k)
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string()
    };
    let source = format!(
        "{}:{}",
        if str_of("provider").is_empty() {
            s("teacher")
        } else {
            str_of("provider")
        },
        if str_of("requested_model").is_empty() {
            str_of("model")
        } else {
            str_of("requested_model")
        }
    );
    let excerpt: String = v.completion.chars().take(EXCERPT_CHARS).collect();
    let decision = DecisionRecord {
        id: item.id.clone(),
        source: source.clone(),
        decision: v.decision.clone(),
        reasons: v.reasons.clone(),
        origin: Some(format!(
            "teacher/{}/{}/traces.jsonl#{line}",
            domain.box_name, domain.key
        )),
        excerpt: Some(excerpt),
    };
    let mut row = serde_json::to_value(&decision).context("serialize decision")?;
    if let Value::Object(map) = &mut row {
        map.insert("trace_id".into(), json!(item.trace_id));
        map.insert("verification".into(), json!(v.verification));
        map.insert("split".into(), json!(item.split));
        map.insert("task_kind".into(), json!(item.task_kind));
    }
    let body = json!({
        "id": item.id,
        "trace_id": item.trace_id,
        "domain": item.domain,
        "box": item.box_name,
        "key": item.key,
        "task_kind": item.task_kind,
        "topic": item.topic,
        "family": item.family,
        "split": item.split,
        "answer_format": item.answer_format,
        "prompt": item.prompt,
        "completion": v.completion,
        "verification": v.verification,
        "decision": v.decision,
        "reasons": v.reasons,
        "source": source,
        "teacher": {"provider": str_of("provider"), "model": str_of("model"),
                     "requested_model": str_of("requested_model")},
        "usage": trace.get("usage").cloned().unwrap_or(Value::Null),
        "steps": v.steps,
    });
    // The body first, the decision last: a crash between the two leaves an
    // undecided trace that the rerun verifies again (and a duplicate body
    // that the pack deduplicates by id), never a decision without its row.
    if crate::provenance::review::accepts(&v.decision) {
        super::append_jsonl(accepted, &body)?;
    } else {
        super::append_jsonl(quarantine, &body)?;
    }
    super::append_jsonl(decisions, &row)
}
