//! Per-domain specialist teacher data for the specialists-wave contract:
//! curriculum, resumable NIM generation, sandboxed verification, packs, and
//! the durable queue's job files.
//!
//! ```text
//! specialist_data curriculum --run-dir R --domain coding/ruby
//! specialist_data generate   --run-dir R --domain coding/ruby [--models a,b] [budgets]
//! specialist_data verify     --run-dir R --domain coding/ruby [--jobs 2]
//! specialist_data pack       --run-dir R --domain coding/ruby
//! specialist_data jobs       --run-dir R [--domain D]
//! specialist_data budget     --run-dir R
//! ```
//!
//! Exit codes follow the job contract (`<run dir>/COMMON-RULES.md`): `0`
//! done, `75` paused (a budget, quota or rate limit is spent; the last stdout
//! line is `{"paused_until_unix": N}`), anything else a failure.
//!
//! Teachers are open-weight models through NVIDIA NIM (default), OpenRouter
//! or a custom OpenAI-compatible endpoint. Anthropic/Claude endpoints and
//! models are refused: the contract's `data_policy.teachers`.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use anyhow::{bail, ensure, Context, Result};
use clap::{Args, Parser, Subcommand};
use diffusionblocks::cheat::CheatGate;
use diffusionblocks::codegen_eval::CorpusIndex;
use diffusionblocks::nim::{NimClient, NimConfig, Provider};
use diffusionblocks::ratelimit::PausePolicy;
use diffusionblocks::specialist::budget::{self, Budget, Limits as BudgetLimits};
use diffusionblocks::specialist::curriculum::{self, Item, Options};
use diffusionblocks::specialist::generate::{self, Outcome};
use diffusionblocks::specialist::sandbox::SandboxConfig;
use diffusionblocks::specialist::verification::{self as verify, Toolchains, VerifyContext};
use diffusionblocks::specialist::{self, pack, Contract, DomainRef};
use diffusionblocks::teacher::{ChatBackend, PoolConfig, RunEnv, SystemEnv};
use serde_json::{json, Value};

/// One task of the repo-native coding eval (`examples/evalgen.rs`), whose
/// catalogue is compiled in so prompts and answers are decontaminated
/// against it without a generated file.
struct Spec {
    id: &'static str,
    prompt: &'static str,
    tests: &'static [&'static str],
    language: &'static str,
}

include!("evalgen/catalogue.rs");

/// EX_TEMPFAIL: paused, retry after the time on the last stdout line.
const EXIT_PAUSED: u8 = 75;

#[derive(Parser)]
#[command(about = "Specialist teacher data: curriculum, generation, verification, packs, jobs")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Build (or rebuild) a domain's curriculum.
    Curriculum(CurriculumArgs),
    /// Generate (or resume) a domain's teacher traces.
    Generate(GenerateArgs),
    /// Verify (or resume verifying) a domain's traces.
    Verify(VerifyArgs),
    /// Pack a domain's accepted traces.
    Pack(DomainArgs),
    /// Write the queue's generate/verify/pack job files.
    Jobs(JobsArgs),
    /// Print today's budget ledger.
    Budget(RunArgs),
}

#[derive(Args, Clone)]
struct RunArgs {
    /// The run directory (`<run dir>` of the job contract).
    #[arg(long)]
    run_dir: PathBuf,
    /// The domain contract (default `<run dir>/domains-v1.json`).
    #[arg(long)]
    contract: Option<PathBuf>,
}

impl RunArgs {
    fn contract(&self) -> Result<Contract> {
        let path = self
            .contract
            .clone()
            .unwrap_or_else(|| self.run_dir.join("domains-v1.json"));
        Contract::load(&path)
    }
}

#[derive(Args, Clone)]
struct DomainArgs {
    #[command(flatten)]
    run: RunArgs,
    /// `box/key` (e.g. `coding/ruby`, `cybersecurity/ctf_web`).
    #[arg(long)]
    domain: String,
}

#[derive(Args, Clone)]
struct CurriculumOpts {
    /// Items per task kind.
    #[arg(long, default_value_t = curriculum::DEFAULT_ITEMS_PER_KIND)]
    items_per_kind: usize,
    /// Base seed.
    #[arg(long, default_value_t = curriculum::DEFAULT_SEED)]
    seed: u64,
    /// Validation share of topic families, permille.
    #[arg(long, default_value_t = curriculum::DEFAULT_VAL_PERMILLE)]
    val_permille: u32,
    /// Extra eval sets (JSON or JSONL) to decontaminate against, besides the
    /// compiled-in repo-native eval catalogue. Repeatable.
    #[arg(long)]
    eval: Vec<PathBuf>,
}

#[derive(Args, Clone)]
struct CurriculumArgs {
    #[command(flatten)]
    domain: DomainArgs,
    #[command(flatten)]
    opts: CurriculumOpts,
}

#[derive(Args, Clone)]
struct GenerateArgs {
    #[command(flatten)]
    domain: DomainArgs,
    #[command(flatten)]
    opts: CurriculumOpts,
    /// nim (default), openrouter or custom.
    #[arg(long, default_value = "nim")]
    provider: String,
    /// Model ids in priority order (comma-separated). Default: `$NIM_MODEL`,
    /// else the client's default.
    #[arg(long, value_delimiter = ',')]
    models: Vec<String>,
    /// Endpoint override (default: the provider's, or `$NIM_BASE_URL`).
    #[arg(long)]
    base_url: Option<String>,
    /// The variable holding the key (default: the provider's, `NVIDIA_API_KEY` for nim).
    #[arg(long)]
    api_key_env: Option<String>,
    /// Ask reasoning models for direct answers (`enable_thinking: false`).
    #[arg(long)]
    direct_answers: bool,
    /// Requests per UTC day, all domains (0 = uncapped).
    #[arg(long, default_value_t = budget::DEFAULT_DAILY_REQUESTS)]
    daily_requests: u64,
    /// Billed tokens per UTC day, all domains (0 = uncapped).
    #[arg(long, default_value_t = budget::DEFAULT_DAILY_TOKENS)]
    daily_tokens: u64,
    /// Requests per UTC day for this domain (0 = uncapped).
    #[arg(long, default_value_t = budget::DEFAULT_DOMAIN_DAILY_REQUESTS)]
    domain_daily_requests: u64,
    /// Billed tokens per UTC day for this domain (0 = uncapped).
    #[arg(long, default_value_t = budget::DEFAULT_DOMAIN_DAILY_TOKENS)]
    domain_daily_tokens: u64,
    /// Minimum gap between requests, ms (NIM's free tier allows ~40/min).
    #[arg(long, default_value_t = 1_600)]
    interval_ms: u64,
    /// Waits longer than this end the run as paused (exit 75) instead of sleeping.
    #[arg(long, default_value_t = 900)]
    max_idle_secs: u64,
    /// Failed or rejected answers per item before it is abandoned.
    #[arg(long, default_value_t = generate::DEFAULT_MAX_ATTEMPTS)]
    max_attempts: u32,
    /// Per-request timeout, seconds.
    #[arg(long, default_value_t = 180)]
    timeout_secs: u64,
}

#[derive(Args, Clone)]
struct VerifyArgs {
    #[command(flatten)]
    domain: DomainArgs,
    /// Extra eval sets to decontaminate answers against. Repeatable.
    #[arg(long)]
    eval: Vec<PathBuf>,
    /// Parallel sandboxes.
    #[arg(long, default_value_t = 2)]
    jobs: usize,
    /// Scratch directory for per-trace work dirs (throwaway).
    #[arg(long)]
    scratch: Option<PathBuf>,
    /// Writable toolchain cache bound at /cache (Go build cache, NuGet).
    #[arg(long)]
    cache_dir: Option<PathBuf>,
}

#[derive(Args, Clone)]
struct JobsArgs {
    #[command(flatten)]
    run: RunArgs,
    /// Only this domain (default: every domain in the contract).
    #[arg(long)]
    domain: Option<String>,
    /// The unifur checkout the jobs run in (default: this crate's directory).
    #[arg(long)]
    unifur: Option<PathBuf>,
    /// Eval sets passed to every generate and verify job. Repeatable.
    #[arg(long)]
    eval: Vec<PathBuf>,
}

fn main() -> ExitCode {
    match run(Cli::parse()) {
        Ok(code) => code,
        Err(err) => {
            eprintln!("specialist_data: {err:#}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: Cli) -> Result<ExitCode> {
    match cli.cmd {
        Cmd::Curriculum(args) => {
            let (items, report) = ensure_curriculum(&args.domain, &args.opts, true)?;
            println!("{}", json!({"items": items.len(), "report": report}));
            Ok(ExitCode::SUCCESS)
        }
        Cmd::Generate(args) => generate_cmd(&args),
        Cmd::Verify(args) => verify_cmd(&args),
        Cmd::Pack(args) => {
            let contract = args.run.contract()?;
            let (dref, dbox, _) = contract.find(&args.domain)?;
            let items = read_curriculum(&args.run.run_dir, &dref)?;
            let coverage = pack::build_pack(&pack::Config {
                run_dir: &args.run.run_dir,
                domain: &dref,
                is_language: Contract::is_language_box(dbox),
                items: &items,
            })?;
            println!("{coverage}");
            Ok(ExitCode::SUCCESS)
        }
        Cmd::Jobs(args) => {
            let written = write_jobs(&args)?;
            println!("{}", json!({"jobs_written": written}));
            Ok(ExitCode::SUCCESS)
        }
        Cmd::Budget(args) => {
            let budget = Budget::new(
                &specialist::budget_dir(&args.run_dir),
                BudgetLimits::default(),
            )?;
            let today = budget.today(SystemEnv.now_unix_ms())?;
            println!("{}", serde_json::to_string_pretty(&today)?);
            Ok(ExitCode::SUCCESS)
        }
    }
}

// ---------------------------------------------------------------------------
// Curriculum
// ---------------------------------------------------------------------------

fn eval_index(extra: &[PathBuf]) -> Result<CorpusIndex> {
    let mut texts: Vec<(String, String)> = Vec::new();
    for spec in CATALOGUE {
        texts.push((
            format!("evalgen:{}:{}", spec.language, spec.id),
            spec.prompt.to_string(),
        ));
        for (n, test) in spec.tests.iter().enumerate() {
            texts.push((
                format!("evalgen:{}:{}:test{n}", spec.language, spec.id),
                (*test).to_string(),
            ));
        }
    }
    for path in extra {
        for (n, text) in curriculum::eval_texts_from_file(path)?
            .into_iter()
            .enumerate()
        {
            texts.push((format!("{}#{n}", path.display()), text));
        }
    }
    Ok(curriculum::eval_index(&texts))
}

fn read_curriculum(run_dir: &Path, domain: &DomainRef) -> Result<Vec<Item>> {
    let path = specialist::curriculum_dir(run_dir, domain).join("items.jsonl");
    ensure!(
        path.is_file(),
        "{} has no curriculum yet ({} is missing): run its generate job (or `curriculum`) first",
        domain.id(),
        path.display()
    );
    curriculum::read_items(&path)
}

/// Read the domain's curriculum, or build it when it is missing, was built
/// with other options, or `rebuild` is set. Building is deterministic, so a
/// rebuild with the same options rewrites the same items.
fn ensure_curriculum(
    args: &DomainArgs,
    opts: &CurriculumOpts,
    rebuild: bool,
) -> Result<(Vec<Item>, Value)> {
    let contract = args.run.contract()?;
    let (dref, _, _) = contract.find(&args.domain)?;
    let dir = specialist::curriculum_dir(&args.run.run_dir, &dref);
    let items_path = dir.join("items.jsonl");
    let report_path = dir.join("report.json");
    if !rebuild && items_path.is_file() && report_path.is_file() {
        let report: Value = serde_json::from_str(
            &std::fs::read_to_string(&report_path)
                .with_context(|| format!("read {}", report_path.display()))?,
        )
        .with_context(|| format!("{} is not JSON", report_path.display()))?;
        let same = report.get("items_per_kind").and_then(Value::as_u64)
            == u64::try_from(opts.items_per_kind).ok()
            && report.get("seed").and_then(Value::as_u64) == Some(opts.seed)
            && report
                .get("split")
                .and_then(|s| s.get("val_permille"))
                .and_then(Value::as_u64)
                == Some(u64::from(opts.val_permille));
        if same {
            return Ok((curriculum::read_items(&items_path)?, report));
        }
    }
    let options = Options {
        items_per_kind: opts.items_per_kind,
        seed: opts.seed,
        val_permille: opts.val_permille,
        ..Options::default()
    };
    let built = curriculum::build_domain(&contract, &dref, &options, &eval_index(&opts.eval)?)?;
    curriculum::write_items(&items_path, &built.items)?;
    specialist::write_json(&report_path, &built.report)?;
    Ok((built.items, built.report))
}

// ---------------------------------------------------------------------------
// Generation
// ---------------------------------------------------------------------------

/// The contract's `data_policy.teachers`: no Anthropic/Claude teacher.
fn refuse_restricted_teacher(base_url: &str, models: &[String]) -> Result<()> {
    let restricted = |text: &str| {
        let lower = text.to_lowercase();
        lower.contains("anthropic") || lower.contains("claude")
    };
    ensure!(
        !restricted(base_url),
        "teacher endpoint {base_url} is an Anthropic endpoint: the domain contract's \
         data_policy.teachers forbids Claude teachers (their terms restrict training competing \
         models on Claude outputs); use NIM, OpenRouter or a custom open-weight endpoint"
    );
    if let Some(model) = models.iter().find(|m| restricted(m)) {
        bail!(
            "teacher model {model} is an Anthropic model: the domain contract's data_policy.teachers \
             forbids Claude teachers; use an open-weight model"
        );
    }
    Ok(())
}

/// The last stdout line of a paused run, rounded up to whole seconds.
fn paused_line(until_unix_ms: u64) -> String {
    json!({"paused_until_unix": until_unix_ms.div_ceil(1_000)}).to_string()
}

fn generate_cmd(args: &GenerateArgs) -> Result<ExitCode> {
    let provider = Provider::parse(&args.provider)?;
    let mut config = NimConfig::for_provider(provider);
    if let Some(base) = args.base_url.clone().or_else(|| {
        std::env::var(diffusionblocks::nim::BASE_URL_ENV)
            .ok()
            .filter(|b| !b.trim().is_empty())
    }) {
        config.base_url = base;
    }
    if let Some(var) = &args.api_key_env {
        config.api_key_env = var.clone();
    }
    let mut models = args.models.clone();
    models.retain(|m| !m.trim().is_empty());
    if models.is_empty() {
        models.push(
            std::env::var(diffusionblocks::nim::MODEL_ENV)
                .ok()
                .filter(|m| !m.trim().is_empty())
                .unwrap_or_else(|| config.model.clone()),
        );
    }
    refuse_restricted_teacher(&config.base_url, &models)?;
    config.model = models.first().cloned().unwrap_or_default();
    config.timeout_secs = args.timeout_secs;
    config.pause = PausePolicy {
        min_interval_ms: args.interval_ms,
        max_idle_secs: args.max_idle_secs,
        ..PausePolicy::default()
    };
    let client = NimClient::from_env_config(config)?;
    let client = if args.direct_answers {
        client.with_direct_answers()
    } else {
        client
    };
    let (code, lines) = generate_with(&client, &SystemEnv, args, &models)?;
    for line in lines {
        println!("{line}");
    }
    Ok(code)
}

/// Generation against any backend; returns the exit code and the stdout lines.
fn generate_with(
    backend: &dyn ChatBackend,
    env: &dyn RunEnv,
    args: &GenerateArgs,
    models: &[String],
) -> Result<(ExitCode, Vec<String>)> {
    let (items, _) = ensure_curriculum(&args.domain, &args.opts, false)?;
    let contract = args.domain.run.contract()?;
    let (dref, _, _) = contract.find(&args.domain.domain)?;
    let budget = Budget::new(
        &specialist::budget_dir(&args.domain.run.run_dir),
        BudgetLimits {
            daily_requests: args.daily_requests,
            daily_tokens: args.daily_tokens,
            domain_daily_requests: args.domain_daily_requests,
            domain_daily_tokens: args.domain_daily_tokens,
        },
    )?;
    let pool = PoolConfig {
        models: models.to_vec(),
        pause: PausePolicy {
            min_interval_ms: args.interval_ms,
            max_idle_secs: args.max_idle_secs,
            ..PausePolicy::default()
        },
        forbid_mixing: false,
    };
    let gate = CheatGate::patterns_only();
    let summary = generate::generate_domain(
        backend,
        env,
        &generate::Config {
            run_dir: &args.domain.run.run_dir,
            domain: &dref,
            items: &items,
            budget: &budget,
            pool: &pool,
            gate: &gate,
            max_retries: 3,
            backoff_base_ms: 2_000,
            max_attempts: args.max_attempts,
        },
    )?;
    let mut lines = vec![summary.to_json().to_string()];
    Ok(match summary.outcome {
        Outcome::Done => (ExitCode::SUCCESS, lines),
        Outcome::Paused { until_unix_ms, .. } => {
            lines.push(paused_line(until_unix_ms));
            (ExitCode::from(EXIT_PAUSED), lines)
        }
    })
}

// ---------------------------------------------------------------------------
// Verification
// ---------------------------------------------------------------------------

fn verify_cmd(args: &VerifyArgs) -> Result<ExitCode> {
    let contract = args.domain.run.contract()?;
    let (dref, _, domain) = contract.find(&args.domain.domain)?;
    let items = read_curriculum(&args.domain.run.run_dir, &dref)?;
    let cache = args.cache_dir.clone().or_else(|| {
        std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache/unifur-specialist-verify"))
    });
    let mut sandbox = SandboxConfig::probe(cache)?;
    let tools = Toolchains::discover();
    sandbox.extra_ro = tools.binds.iter().cloned().collect();
    let scratch = args.scratch.clone().unwrap_or_else(|| {
        std::env::temp_dir().join(format!("unifur-specialist-verify-{}", std::process::id()))
    });
    let ctx = VerifyContext {
        sandbox,
        tools,
        scratch: scratch.clone(),
        eval: eval_index(&args.eval)?,
    };
    let report = verify::verify_domain(
        &verify::DomainConfig {
            run_dir: &args.domain.run.run_dir,
            domain: &dref,
            offensive: Contract::is_offensive(domain),
            items: &items,
            jobs: args.jobs,
            require_generation_done: true,
        },
        &ctx,
    )?;
    if args.scratch.is_none() && scratch.exists() {
        std::fs::remove_dir_all(&scratch)
            .with_context(|| format!("remove {}", scratch.display()))?;
    }
    println!("{report}");
    Ok(ExitCode::SUCCESS)
}

// ---------------------------------------------------------------------------
// Job files
// ---------------------------------------------------------------------------

/// The job files for one domain: generate, verify and pack.
fn domain_jobs(
    dref: &DomainRef,
    verify_level: &str,
    unifur: &Path,
    eval: &[PathBuf],
) -> Vec<Value> {
    let suffix = dref.job_suffix();
    let base = |sub: &str| -> Vec<String> {
        let mut argv: Vec<String> = [
            "cargo",
            "run",
            "--offline",
            "--quiet",
            "--example",
            "specialist_data",
            "--",
            sub,
            "--run-dir",
            "{run_dir}",
            "--domain",
            "{domain}",
        ]
        .iter()
        .map(|s| (*s).to_string())
        .collect();
        if sub != "pack" {
            for path in eval {
                argv.push("--eval".to_string());
                argv.push(path.display().to_string());
            }
        }
        argv
    };
    let env = json!({"CARGO_BUILD_JOBS": "3", "CARGO_INCREMENTAL": "0", "RAYON_NUM_THREADS": "2"});
    let verify_hours = match (dref.key.as_str(), verify_level) {
        ("go" | "csharp" | "java" | "rust", _) => 1.0,
        (_, "run" | "compile") => 0.5,
        _ => 0.05,
    };
    let job = |kind: &str, deps: Vec<String>, marker: String, hours: f64, mib: u64| {
        let command = base(kind);
        json!({
            "schema": "specialist-job/1",
            "name": format!("{kind}-{suffix}"),
            "kind": kind,
            "domain": dref.id(),
            "depends_on": deps,
            "cwd": unifur.display().to_string(),
            "command": command,
            "resume_command": command,
            "done_marker": marker,
            "env": env,
            "min_available_mib": mib,
            "est_cpu_hours": hours,
        })
    };
    let rel = format!("{}/{}", dref.box_name, dref.key);
    vec![
        job(
            "generate",
            vec![],
            format!("{{run_dir}}/teacher/{rel}/DONE.json"),
            0.3,
            4_000,
        ),
        job(
            "verify",
            vec![format!("generate-{suffix}")],
            format!("{{run_dir}}/verified/{rel}/DONE.json"),
            verify_hours,
            6_000,
        ),
        job(
            "pack",
            vec![format!("verify-{suffix}")],
            "{pack}/DONE.json".to_string(),
            0.05,
            4_000,
        ),
    ]
}

fn write_jobs(args: &JobsArgs) -> Result<usize> {
    let contract = args.run.contract()?;
    let unifur = match &args.unifur {
        Some(dir) => dir.clone(),
        None => PathBuf::from(env!("CARGO_MANIFEST_DIR")),
    };
    for path in &args.eval {
        ensure!(path.is_file(), "eval set {} does not exist", path.display());
    }
    let dir = args.run.run_dir.join("jobs");
    std::fs::create_dir_all(&dir).with_context(|| format!("create {}", dir.display()))?;
    let mut written = 0usize;
    for (dref, _, domain) in contract.domains() {
        if args
            .domain
            .as_deref()
            .is_some_and(|d| d != dref.id() && d != dref.key)
        {
            continue;
        }
        let level = Contract::verify_level(domain)?;
        for job in domain_jobs(&dref, level.as_str(), &unifur, &args.eval) {
            let name = job
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            specialist::write_json(&dir.join(format!("{name}.json")), &job)?;
            written += 1;
        }
    }
    Ok(written)
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicUsize, Ordering};

    const CONTRACT: &str = r#"{"version": 1,
      "boxes": [{"box": "coding", "kind": "language", "domains": [
          {"key": "ruby", "label": "Ruby", "status": "new", "ext": [".rb"], "toolchain": ["ruby"], "verify": "run"}]},
        {"box": "cybersecurity", "kind": "field", "domains": [
          {"key": "hardening", "label": "Hardening", "group": "defensive", "status": "new"}]}],
      "task_kinds": ["implementation", "tests", "bug_fix", "explain", "security_review", "hardening"],
      "data_policy": {}}"#;

    fn run_dir(tag: &str) -> Result<PathBuf> {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "dblocks-specialist-cli-{tag}-{}-{n}",
            std::process::id()
        ));
        if dir.exists() {
            std::fs::remove_dir_all(&dir)?;
        }
        std::fs::create_dir_all(&dir)?;
        std::fs::write(dir.join("domains-v1.json"), CONTRACT)?;
        Ok(dir)
    }

    #[test]
    fn the_paused_line_rounds_up_to_whole_seconds() {
        assert_eq!(paused_line(1_000), "{\"paused_until_unix\":1}");
        assert_eq!(paused_line(1_001), "{\"paused_until_unix\":2}");
    }

    #[test]
    fn anthropic_teachers_are_refused() {
        assert!(refuse_restricted_teacher("https://api.anthropic.com/v1", &[]).is_err());
        assert!(refuse_restricted_teacher(
            "https://openrouter.ai/api/v1",
            &["anthropic/claude-x".to_string()]
        )
        .is_err());
        assert!(refuse_restricted_teacher(
            "https://integrate.api.nvidia.com/v1",
            &["moonshotai/kimi-k3".to_string()]
        )
        .is_ok());
    }

    #[test]
    fn job_files_follow_the_contract_and_chain_the_stages() -> Result<()> {
        let dir = run_dir("jobs")?;
        let written = write_jobs(&JobsArgs {
            run: RunArgs {
                run_dir: dir.clone(),
                contract: None,
            },
            domain: None,
            unifur: Some(PathBuf::from("/opt/unifur")),
            eval: vec![],
        })?;
        assert_eq!(written, 6);
        let read = |name: &str| -> Result<Value> {
            Ok(serde_json::from_str(&std::fs::read_to_string(
                dir.join("jobs").join(name),
            )?)?)
        };
        let pack = read("pack-coding-ruby.json")?;
        assert_eq!(
            pack.get("schema").and_then(Value::as_str),
            Some("specialist-job/1")
        );
        assert_eq!(pack.get("kind").and_then(Value::as_str), Some("pack"));
        assert_eq!(pack.get("depends_on"), Some(&json!(["verify-coding-ruby"])));
        assert_eq!(
            pack.get("done_marker").and_then(Value::as_str),
            Some("{pack}/DONE.json")
        );
        let verify = read("verify-cybersecurity-hardening.json")?;
        assert_eq!(
            verify.get("depends_on"),
            Some(&json!(["generate-cybersecurity-hardening"]))
        );
        let generate = read("generate-coding-ruby.json")?;
        assert_eq!(
            generate.get("cwd").and_then(Value::as_str),
            Some("/opt/unifur")
        );
        assert_eq!(
            generate.get("domain").and_then(Value::as_str),
            Some("coding/ruby")
        );
        let command: Vec<String> =
            serde_json::from_value(generate.get("command").cloned().unwrap_or_default())?;
        assert!(command.windows(2).any(|w| w == ["--domain", "{domain}"]));
        Ok(())
    }

    /// One canned HTTP response: status, headers and body.
    type CannedResponse = (u16, Vec<(String, String)>, String);

    /// A one-response-per-connection HTTP server on 127.0.0.1.
    fn serve(responses: Vec<CannedResponse>) -> Result<String> {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let addr = listener.local_addr()?;
        std::thread::spawn(move || {
            for (status, headers, body) in responses {
                let Ok((mut stream, _)) = listener.accept() else {
                    return;
                };
                let mut head = Vec::new();
                let mut byte = [0u8; 1];
                while !head.ends_with(b"\r\n\r\n") {
                    match stream.read(&mut byte) {
                        Ok(1) => head.extend_from_slice(&byte),
                        _ => break,
                    }
                }
                let text = String::from_utf8_lossy(&head).to_lowercase();
                let length = text
                    .lines()
                    .find_map(|l| l.strip_prefix("content-length:"))
                    .and_then(|v| v.trim().parse::<usize>().ok())
                    .unwrap_or(0);
                let mut body_in = vec![0u8; length];
                if stream.read_exact(&mut body_in).is_err() {
                    return;
                }
                let mut out = format!("HTTP/1.1 {status} X\r\ncontent-type: application/json\r\ncontent-length: {}\r\n", body.len());
                for (k, v) in &headers {
                    out.push_str(&format!("{k}: {v}\r\n"));
                }
                out.push_str("connection: close\r\n\r\n");
                out.push_str(&body);
                if stream.write_all(out.as_bytes()).is_err() {
                    return;
                }
            }
        });
        Ok(format!("http://{addr}/v1"))
    }

    fn ok_body(text: &str) -> String {
        json!({"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
               "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20}})
        .to_string()
    }

    #[test]
    fn generate_against_a_mock_endpoint_pauses_with_exit_75_and_resumes() -> Result<()> {
        let dir = run_dir("e2e")?;
        let now_secs = SystemEnv.now_unix_ms() / 1_000;
        let reset = now_secs + 6 * 3_600;
        let prose = "Restrict SSH to key authentication, disable root login, and audit the configuration weekly.";
        let mut responses = vec![(200, vec![], ok_body(prose)), (200, vec![], ok_body(prose))];
        responses.push((
            429,
            vec![
                ("x-ratelimit-limit".to_string(), "100".to_string()),
                ("x-ratelimit-remaining".to_string(), "0".to_string()),
                ("x-ratelimit-reset".to_string(), reset.to_string()),
            ],
            "{\"error\":{\"code\":429,\"message\":\"Rate limit exceeded: requests per day\"}}"
                .to_string(),
        ));
        let url = serve(responses)?;
        let config = NimConfig {
            base_url: url,
            model: "open/model-a".to_string(),
            timeout_secs: 10,
            ..NimConfig::default()
        };
        let client = NimClient::new(config, "dummy-test-key")?;
        let args = GenerateArgs {
            domain: DomainArgs {
                run: RunArgs {
                    run_dir: dir.clone(),
                    contract: None,
                },
                domain: "cybersecurity/hardening".to_string(),
            },
            opts: CurriculumOpts {
                items_per_kind: 1,
                seed: curriculum::DEFAULT_SEED,
                val_permille: curriculum::DEFAULT_VAL_PERMILLE,
                eval: vec![],
            },
            provider: "nim".to_string(),
            models: vec!["open/model-a".to_string()],
            base_url: None,
            api_key_env: None,
            direct_answers: false,
            daily_requests: 100,
            daily_tokens: 0,
            domain_daily_requests: 100,
            domain_daily_tokens: 0,
            interval_ms: 0,
            max_idle_secs: 60,
            max_attempts: 3,
            timeout_secs: 10,
        };
        let (code, lines) = generate_with(&client, &SystemEnv, &args, &args.models)?;
        assert_eq!(code, ExitCode::from(EXIT_PAUSED));
        let last: Value = serde_json::from_str(lines.last().map(String::as_str).unwrap_or("{}"))?;
        let until = last
            .get("paused_until_unix")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        assert!(
            until >= reset && until <= reset + 5,
            "paused until the advertised reset: {until} vs {reset}"
        );
        let traces = specialist::read_jsonl_values(
            &specialist::teacher_dir(
                &dir,
                &DomainRef {
                    box_name: "cybersecurity".into(),
                    key: "hardening".into(),
                },
            )
            .join("traces.jsonl"),
        )?;
        assert_eq!(traces.len(), 2, "what was served before the pause is kept");
        Ok(())
    }
}
