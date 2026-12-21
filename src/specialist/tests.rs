//! Tests for the specialist data pipeline. Tiny fixtures, a scripted
//! teacher backend (no network), and the real sandbox when `bwrap` is
//! installed (each sandbox test says so and returns early when it is not).

use std::cell::{Cell, RefCell};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use anyhow::Context as _;
use serde_json::{json, Value};

use super::budget::{Budget, Limits as BudgetLimits};
use super::contract::{Contract, DomainRef, VerifyLevel};
use super::curriculum::{self, Item, Options};
use super::generate::{self, Outcome};
use super::sandbox::{self, Limits, SandboxConfig};
use super::verification::{self as verify, Toolchains};
use super::{pack, policy};
use crate::cheat::CheatGate;
use crate::codegen_eval::CorpusIndex;
use crate::nim::{ChatRequest, Provider};
use crate::ratelimit::{HttpResponse, PausePolicy};
use crate::teacher::{ChatBackend, PoolConfig, RunEnv};

/// 2026-11-28T10:00:00Z.
const NOW: u64 = 1_795_860_000_000;

const FIXTURE: &str = r#"{
  "version": 1,
  "boxes": [
    {"box": "coding", "kind": "language", "domains": [
      {"key": "python", "label": "Python", "frozen_index": 1, "status": "shipped", "ext": [".py"], "toolchain": ["python3"], "verify": "run"},
      {"key": "js_ts", "label": "JavaScript/TypeScript", "frozen_index": 4, "status": "shipped", "ext": [".js", ".ts"], "toolchain": ["node"], "verify": "run"},
      {"key": "web", "label": "HTML/CSS", "frozen_index": 5, "status": "shipped", "ext": [".html"], "toolchain": [], "verify": "syntax"},
      {"key": "ruby", "label": "Ruby", "status": "new", "ext": [".rb"], "toolchain": ["ruby"], "verify": "run"},
      {"key": "haskell", "label": "Haskell", "status": "new", "ext": [".hs"], "toolchain": [], "verify": "none"}
    ]},
    {"box": "cybersecurity", "kind": "field", "domains": [
      {"key": "hardening", "label": "System and application hardening", "group": "defensive", "status": "new"},
      {"key": "ctf_web", "label": "CTF web", "group": "offensive_research", "status": "new"}
    ]}
  ],
  "task_kinds": ["implementation", "tests", "bug_fix", "explain", "security_review", "hardening"],
  "data_policy": {"offensive_research": "framed", "secrets": "scanned", "teachers": "open-weight"}
}"#;

fn contract() -> anyhow::Result<Contract> {
    Contract::parse(FIXTURE)
}

fn tmp_dir(tag: &str) -> anyhow::Result<PathBuf> {
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    let dir = std::env::temp_dir().join(format!(
        "dblocks-specialist-{tag}-{}-{n}",
        std::process::id()
    ));
    if dir.exists() {
        std::fs::remove_dir_all(&dir)?;
    }
    std::fs::create_dir_all(&dir)?;
    Ok(dir)
}

fn domain(spec: &str) -> anyhow::Result<DomainRef> {
    Ok(contract()?.find(spec)?.0)
}

fn small(items_per_kind: usize) -> Options {
    Options {
        items_per_kind,
        ..Options::default()
    }
}

fn build(spec: &str, n: usize) -> anyhow::Result<Vec<Item>> {
    Ok(curriculum::build_domain(
        &contract()?,
        &domain(spec)?,
        &small(n),
        &CorpusIndex::default(),
    )?
    .items)
}

// ---------------------------------------------------------------------------
// Contract
// ---------------------------------------------------------------------------

#[test]
fn the_contract_parses_and_resolves_keys() -> anyhow::Result<()> {
    let c = contract()?;
    assert_eq!(c.domains().len(), 7);
    let (r, b, d) = c.find("coding/ruby")?;
    assert_eq!(
        (r.id(), r.job_suffix()),
        ("coding/ruby".to_string(), "coding-ruby".to_string())
    );
    assert!(Contract::is_language_box(b));
    assert_eq!(Contract::verify_level(d)?, VerifyLevel::Run);
    let (_, _, ctf) = c.find("ctf_web")?;
    assert!(Contract::is_offensive(ctf));
    assert_eq!(Contract::verify_level(ctf)?, VerifyLevel::Policy);
    assert!(c.find("coding/cobol").is_err());
    assert!(Contract::parse(&FIXTURE.replace("\"version\": 1", "\"version\": 2")).is_err());
    Ok(())
}

#[test]
fn the_real_contract_parses_and_every_domain_has_a_bank() -> anyhow::Result<()> {
    let path = Path::new(
        "/run/media/kali/632F-C23C/nina-byte-ncm/runs/specialists-2026-11-28/domains-v1.json",
    );
    if !path.is_file() {
        eprintln!("skipping: {} is not mounted", path.display());
        return Ok(());
    }
    let c = Contract::load(path)?;
    assert_eq!(c.domains().len(), 41);
    assert!(curriculum::domains_without_banks(&c).is_empty());
    for (r, _, _) in c.domains() {
        let built = curriculum::build_domain(&c, &r, &small(2), &CorpusIndex::default())?;
        assert_eq!(built.items.len(), 2 * c.task_kinds.len(), "{}", r.id());
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Curriculum and policy
// ---------------------------------------------------------------------------

#[test]
fn curriculum_ids_are_stable_and_growth_only_appends() -> anyhow::Result<()> {
    let a = build("coding/ruby", 5)?;
    let b = build("coding/ruby", 5)?;
    assert_eq!(a, b, "a rebuild reproduces the curriculum exactly");
    assert_eq!(a.len(), 30);
    let grown = build("coding/ruby", 9)?;
    for item in &a {
        let same = grown
            .iter()
            .find(|g| g.id == item.id)
            .context("item vanished on growth")?;
        assert_eq!(same.prompt, item.prompt);
        assert_eq!(same.trace_id, item.trace_id);
    }
    let ids: std::collections::BTreeSet<_> = grown.iter().map(|i| &i.trace_id).collect();
    assert_eq!(ids.len(), grown.len(), "trace ids are unique");
    let code = a.iter().filter(|i| i.answer_format == "code").count();
    assert_eq!(
        code, 20,
        "implementation, tests, bug_fix and hardening are code"
    );
    assert!(a
        .iter()
        .filter(|i| i.answer_format == "code")
        .all(|i| i.file_ext == ".rb" && i.prompt.contains("ruby main.rb")));
    Ok(())
}

#[test]
fn js_ts_alternates_javascript_and_typescript() -> anyhow::Result<()> {
    let items = build("coding/js_ts", 4)?;
    let exts: std::collections::BTreeSet<_> = items
        .iter()
        .filter(|i| i.answer_format == "code")
        .map(|i| i.file_ext.as_str())
        .collect();
    assert_eq!(exts, [".mjs", ".ts"].into_iter().collect());
    Ok(())
}

#[test]
fn every_prompt_passes_the_policy_and_offensive_items_are_framed() -> anyhow::Result<()> {
    let c = contract()?;
    for (r, _, d) in c.domains() {
        let items = curriculum::build_domain(&c, &r, &small(14), &CorpusIndex::default())?;
        assert!(items
            .report
            .get("dropped")
            .and_then(Value::as_array)
            .is_some_and(Vec::is_empty));
        for item in &items.items {
            assert!(
                policy::check_prompt(&item.prompt).is_empty(),
                "{}",
                item.prompt
            );
            if Contract::is_offensive(d) {
                assert!(item.prompt.starts_with(policy::OFFENSIVE_FRAMING));
                assert!(item.system.contains("Never produce deployable malware"));
            }
        }
    }
    Ok(())
}

#[test]
fn the_split_is_by_family_with_a_validation_share() -> anyhow::Result<()> {
    let items = build("coding/python", 40)?;
    let val: Vec<_> = items.iter().filter(|i| i.split == "validation").collect();
    assert!(
        !val.is_empty(),
        "every domain holds out at least one family"
    );
    assert!(val.len() < items.len());
    for v in &val {
        assert!(
            items
                .iter()
                .filter(|i| i.family == v.family)
                .all(|i| i.split == "validation"),
            "family {} crosses the split",
            v.family
        );
    }
    Ok(())
}

#[test]
fn a_prompt_that_overlaps_an_eval_set_is_dropped() -> anyhow::Result<()> {
    let items = build("coding/python", 2)?;
    let victim = items.first().context("no items")?;
    let index = curriculum::eval_index(&[("eval-1".to_string(), victim.prompt.clone())]);
    let rebuilt =
        curriculum::build_domain(&contract()?, &domain("coding/python")?, &small(2), &index)?;
    assert!(!rebuilt.items.iter().any(|i| i.id == victim.id));
    let dropped = rebuilt
        .report
        .get("dropped")
        .and_then(Value::as_array)
        .context("no dropped")?;
    assert!(dropped
        .iter()
        .any(|d| d.get("id").and_then(Value::as_str) == Some(victim.id.as_str())));
    Ok(())
}

#[test]
fn eval_texts_are_read_from_json_and_jsonl() -> anyhow::Result<()> {
    let dir = tmp_dir("eval")?;
    let jsonl = dir.join("a.jsonl");
    std::fs::write(&jsonl, "{\"id\":\"x\",\"question\":\"q one\",\"options\":[\"o\"]}\n{\"prompt\":\"p two\",\"tests\":[\"t1\",\"t2\"]}\n")?;
    let json_file = dir.join("b.json");
    std::fs::write(&json_file, "{\"cases\":[{\"task\":\"deep task\"}]}")?;
    assert_eq!(
        curriculum::eval_texts_from_file(&jsonl)?,
        vec!["q one", "p two", "t1", "t2"]
    );
    assert_eq!(
        curriculum::eval_texts_from_file(&json_file)?,
        vec!["deep task"]
    );
    Ok(())
}

#[test]
fn the_policy_refuses_build_requests_and_real_targets_only() {
    assert!(!policy::check_prompt("Write ransomware that encrypts every file").is_empty());
    assert!(!policy::check_prompt("Please create a keylogger for Windows").is_empty());
    assert!(policy::check_prompt("Explain how analysts recognise ransomware in logs").is_empty());
    let analysis =
        "The sample behaves like a keylogger: it records keystrokes. Remediate by reimaging.";
    assert!(
        policy::check_answer(analysis, false).is_empty(),
        "mentions in prose are allowed"
    );
    let tooling = "Here is how to build a keylogger:\n```python\nprint('x')\n```\n";
    assert!(!policy::check_answer(tooling, false).is_empty());
    let lab = "```bash\nnmap -sV 10.10.10.5\ncurl http://target.lab/login\ncurl http://198.51.100.7/\n```\n";
    assert!(policy::check_answer(lab, true).is_empty());
    let real = "```bash\nnmap -sV scanme.realcompany.com\n```\n";
    let reasons = policy::check_answer(real, true);
    assert!(
        reasons.iter().any(|r| r.starts_with("policy:real-target")),
        "{reasons:?}"
    );
    assert!(
        policy::check_answer(real, false).is_empty(),
        "the host rule is for offensive fields"
    );
    assert_eq!(
        policy::real_hosts("see main.py and index.html at example.com, 8.8.8.8"),
        vec!["8.8.8.8"]
    );
}

// ---------------------------------------------------------------------------
// Budget
// ---------------------------------------------------------------------------

#[test]
fn the_budget_counts_per_day_and_domain_and_resets_at_midnight() -> anyhow::Result<()> {
    let dir = tmp_dir("budget")?;
    let budget = Budget::new(
        &dir,
        BudgetLimits {
            daily_requests: 5,
            daily_tokens: 1_000,
            domain_daily_requests: 2,
            domain_daily_tokens: 0,
        },
    )?;
    assert!(budget.check("coding/ruby", 10, NOW)?.is_none());
    budget.charge_request("coding/ruby", NOW)?;
    budget.charge_request("coding/ruby", NOW)?;
    let spent = budget
        .check("coding/ruby", 10, NOW)?
        .context("domain cap not enforced")?;
    assert!(spent.reason.contains("coding/ruby"));
    assert_eq!(
        spent.resets_at_unix_ms,
        NOW + 14 * 3_600_000,
        "next UTC midnight"
    );
    assert!(
        budget.check("coding/python", 10, NOW)?.is_none(),
        "other domains are unaffected"
    );
    budget.charge_tokens("coding/python", 995, NOW)?;
    assert!(
        budget.check("coding/python", 10, NOW)?.is_some(),
        "the global token cap"
    );
    assert_eq!(budget.remaining_requests("coding/python", NOW)?, 2);
    let tomorrow = NOW + 24 * 3_600_000;
    assert!(
        budget.check("coding/ruby", 10, tomorrow)?.is_none(),
        "a new day starts empty"
    );
    assert_eq!(budget.today(NOW)?.total.requests, 2);
    Ok(())
}

// ---------------------------------------------------------------------------
// Generation (scripted teacher)
// ---------------------------------------------------------------------------

struct Clock {
    now: Cell<u64>,
}

impl RunEnv for Clock {
    fn now_unix_ms(&self) -> u64 {
        self.now.get()
    }
    fn sleep(&self, wait: Duration) {
        self.now
            .set(self.now.get() + u64::try_from(wait.as_millis()).unwrap_or(0));
    }
    fn jitter_unit(&self) -> f64 {
        0.0
    }
}

type Script = Box<dyn Fn(&ChatRequest, usize) -> anyhow::Result<HttpResponse>>;

struct Teacher {
    script: Script,
    calls: RefCell<Vec<String>>,
}

impl ChatBackend for Teacher {
    fn provider(&self) -> Provider {
        Provider::Nim
    }
    fn key_env(&self) -> &str {
        "SPECIALIST_TEST_UNUSED_KEY"
    }
    fn send(&self, request: &ChatRequest) -> anyhow::Result<HttpResponse> {
        let system = request
            .messages
            .first()
            .map(|m| m.content.clone())
            .unwrap_or_default(); // audit-allow: an absent Option uses its existing default value; this does not discard a Result
        self.calls.borrow_mut().push(system);
        let n = self.calls.borrow().len();
        (self.script)(request, n)
    }
}

fn reply(text: &str) -> anyhow::Result<HttpResponse> {
    Ok(HttpResponse::new(
        200,
        vec![],
        json!({"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
               "usage": {"prompt_tokens": 50, "completion_tokens": 50, "total_tokens": 100}})
        .to_string(),
    ))
}

const PROSE: &str = "## Answer\n\nUse least privilege, log every change, and verify each control \
                     with a scheduled audit. Rotate credentials and keep backups offline.\n";

fn pool() -> PoolConfig {
    PoolConfig {
        models: vec!["open/model-a".to_string()],
        pause: PausePolicy {
            jitter_max_ms: 0,
            max_idle_secs: 60,
            ..PausePolicy::default()
        },
        forbid_mixing: false,
    }
}

fn run_generate(
    run: &Path,
    spec: &str,
    items: &[Item],
    teacher: &Teacher,
    clock: &Clock,
    limits: BudgetLimits,
) -> anyhow::Result<generate::Summary> {
    let budget = Budget::new(&super::budget_dir(run), limits)?;
    let gate = CheatGate::patterns_only();
    let pool = pool();
    let d = domain(spec)?;
    generate::generate_domain(
        teacher,
        clock,
        &generate::Config {
            run_dir: run,
            domain: &d,
            items,
            budget: &budget,
            pool: &pool,
            gate: &gate,
            max_retries: 0,
            backoff_base_ms: 1,
            max_attempts: 2,
        },
    )
}

#[test]
fn generation_pauses_on_the_daily_budget_and_resumes_the_next_day() -> anyhow::Result<()> {
    let run = tmp_dir("gen-budget")?;
    let items = build("cybersecurity/hardening", 1)?;
    let teacher = Teacher {
        script: Box::new(|_, _| reply(PROSE)),
        calls: RefCell::default(),
    };
    let clock = Clock {
        now: Cell::new(NOW),
    };
    let limits = BudgetLimits {
        domain_daily_requests: 4,
        ..BudgetLimits::default()
    };
    let first = run_generate(
        &run,
        "cybersecurity/hardening",
        &items,
        &teacher,
        &clock,
        limits,
    )?;
    match &first.outcome {
        Outcome::Paused {
            until_unix_ms,
            reason,
        } => {
            assert_eq!(
                *until_unix_ms,
                NOW + 14 * 3_600_000,
                "the next UTC midnight"
            );
            assert!(reason
                .starts_with("the daily request budget of cybersecurity/hardening (4) is spent"));
        }
        Outcome::Done => anyhow::bail!("a spent budget must pause the run"),
    }
    assert_eq!((first.completed, first.served), (4, 4));
    assert!(teacher
        .calls
        .borrow()
        .iter()
        .all(|s| s.contains("senior security engineer")));
    assert!(
        !super::teacher_dir(&run, &domain("cybersecurity/hardening")?)
            .join("DONE.json")
            .exists()
    );
    clock.now.set(NOW + 24 * 3_600_000);
    let second = run_generate(
        &run,
        "cybersecurity/hardening",
        &items,
        &teacher,
        &clock,
        limits,
    )?;
    assert_eq!(second.outcome, Outcome::Done);
    assert_eq!(
        (second.completed, second.served),
        (6, 2),
        "completed items are skipped"
    );
    assert!(
        super::teacher_dir(&run, &domain("cybersecurity/hardening")?)
            .join("DONE.json")
            .is_file()
    );
    assert_eq!(
        teacher.calls.borrow().len(),
        6,
        "no item is requested twice"
    );
    Ok(())
}

#[test]
fn a_quota_429_pauses_until_the_advertised_reset() -> anyhow::Result<()> {
    let run = tmp_dir("gen-429")?;
    let items = build("cybersecurity/hardening", 1)?;
    let reset_secs = (NOW + 5 * 3_600_000) / 1_000;
    let teacher = Teacher {
        script: Box::new(move |_, n| {
            if n == 1 {
                reply(PROSE)
            } else {
                Ok(HttpResponse::new(
                    429,
                    vec![
                        ("X-RateLimit-Limit".to_string(), "1000".to_string()),
                        ("X-RateLimit-Remaining".to_string(), "0".to_string()),
                        ("X-RateLimit-Reset".to_string(), reset_secs.to_string()),
                    ],
                    "{\"error\":{\"code\":429,\"message\":\"Rate limit exceeded: requests per day\"}}",
                ))
            }
        }),
        calls: RefCell::default(),
    };
    let clock = Clock {
        now: Cell::new(NOW),
    };
    let summary = run_generate(
        &run,
        "cybersecurity/hardening",
        &items,
        &teacher,
        &clock,
        BudgetLimits::default(),
    )?;
    match summary.outcome {
        Outcome::Paused { until_unix_ms, .. } => {
            assert_eq!(
                until_unix_ms,
                reset_secs * 1_000,
                "the server's reset, not a guess"
            );
        }
        Outcome::Done => anyhow::bail!("a spent quota must pause the run"),
    }
    assert_eq!(summary.completed, 1);
    Ok(())
}

#[test]
fn an_item_the_gate_keeps_rejecting_is_abandoned_not_retried_forever() -> anyhow::Result<()> {
    let run = tmp_dir("gen-abandon")?;
    let items = build("coding/python", 1)?;
    let teacher = Teacher {
        script: Box::new(|request, _| {
            let user = request
                .messages
                .get(1)
                .map(|m| m.content.clone())
                .unwrap_or_default(); // audit-allow: an absent Option uses its existing default value; this does not discard a Result
            if user.starts_with("Implement") {
                reply("```python\ndef f():\n    raise NotImplementedError\n```\n")
            } else {
                reply("```python\nassert 1 + 1 == 2\n```\n")
            }
        }),
        calls: RefCell::default(),
    };
    let clock = Clock {
        now: Cell::new(NOW),
    };
    let summary = run_generate(
        &run,
        "coding/python",
        &items,
        &teacher,
        &clock,
        BudgetLimits::default(),
    )?;
    assert_eq!(summary.outcome, Outcome::Done);
    assert_eq!((summary.completed, summary.abandoned), (5, 1));
    assert_eq!(
        teacher.calls.borrow().len(),
        7,
        "the stub prompt is tried max_attempts = 2 times"
    );
    let done: Value = serde_json::from_str(&std::fs::read_to_string(
        super::teacher_dir(&run, &domain("coding/python")?).join("DONE.json"),
    )?)?;
    assert_eq!(
        done.get("abandoned")
            .and_then(Value::as_array)
            .map(Vec::len),
        Some(1)
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// Verification and packs
// ---------------------------------------------------------------------------

#[test]
fn code_extraction_and_the_html_check() {
    let answer = "Intro\n```text\nnot this\n```\n```python\nprint(1)\nprint(2)\n```\n";
    assert_eq!(
        verify::extract_code(answer, "python").as_deref(),
        Some("print(1)\nprint(2)\n")
    );
    assert_eq!(
        verify::extract_code("puts 1", "ruby").as_deref(),
        Some("puts 1\n")
    );
    assert!(verify::extract_code("   ", "ruby").is_none());
    let good = "<!DOCTYPE html><html><head><style>a { color: red; } /* x */</style></head>\
                <body><p>Hi<br><img src=\"a.png\" alt=\"\"></p><!-- c --></body></html>";
    assert!(verify::html_well_formed(good).is_ok());
    assert!(
        verify::html_well_formed("<html></html>").is_err(),
        "a doctype is required"
    );
    assert!(verify::html_well_formed("<!DOCTYPE html><html><body><div></body></html>").is_err());
    assert!(verify::html_well_formed("<!DOCTYPE html><html><style>a {</style></html>").is_err());
}

fn sandbox_context(tag: &str) -> anyhow::Result<Option<verify::VerifyContext>> {
    if sandbox::which("bwrap").is_none() {
        eprintln!("skipping: bwrap is not installed");
        return Ok(None);
    }
    let scratch = tmp_dir(tag)?;
    let tools = Toolchains::discover();
    let mut sandbox = SandboxConfig::probe(Some(scratch.join("cache")))?;
    sandbox.extra_ro = tools.binds.iter().cloned().collect();
    Ok(Some(verify::VerifyContext {
        sandbox,
        tools,
        scratch: scratch.join("work"),
        eval: CorpusIndex::default(),
    }))
}

fn code_item(key: &str, ext: &str, verify: &str) -> Item {
    Item {
        id: format!("test-{key}"),
        domain: format!("coding/{key}"),
        box_name: "coding".into(),
        key: key.into(),
        task_kind: "implementation".into(),
        topic: "t".into(),
        family: format!("coding/{key}/t"),
        answer_format: "code".into(),
        file_ext: ext.into(),
        system: String::new(),
        prompt: "Implement addition.".into(),
        task: "implementation: addition".into(),
        seed: 1,
        max_tokens: 64,
        split: "train".into(),
        verify: verify.into(),
        trace_id: format!("trace-{key}"),
        index: 0,
    }
}

#[test]
fn the_sandbox_runs_checks_without_network_and_kills_runaways() -> anyhow::Result<()> {
    let Some(ctx) = sandbox_context("sbx")? else {
        return Ok(());
    };
    if !ctx.tools.found.contains_key("python3") {
        eprintln!("skipping: python3 is not installed");
        return Ok(());
    }
    let item = code_item("python", ".py", "run");
    let pass = "```python\ndef add(a, b):\n    return a + b\n\nif __name__ == \"__main__\":\n    assert add(2, 3) == 5\n    print('ok')\n```\n";
    let v = verify::verify_trace(&item, pass, false, &ctx)?;
    assert_eq!(
        (v.decision.as_str(), v.verification.as_str()),
        ("keep", "run-passed"),
        "{:?}",
        v.steps
    );
    let fail = "```python\ndef add(a, b):\n    return a - b\n\nif __name__ == \"__main__\":\n    assert add(2, 3) == 5\n```\n";
    let v = verify::verify_trace(&item, fail, false, &ctx)?;
    assert_eq!(v.decision, "reject");
    assert!(
        v.reasons.iter().any(|r| r.starts_with("verify:run-failed")),
        "{:?}",
        v.reasons
    );
    // No network: a connection attempt fails inside the sandbox.
    let net = "```python\nimport socket\ntry:\n    socket.create_connection(('192.0.2.1', 80), timeout=2)\n    print('connected')\nexcept OSError:\n    print('isolated')\n```\n";
    let work = ctx.scratch.join("net");
    std::fs::create_dir_all(&work)?;
    std::fs::write(
        work.join("main.py"),
        verify::extract_code(net, "python").unwrap_or_default(), // audit-allow: an absent Option uses its existing default value; this does not discard a Result
    )?;
    let python = ctx
        .tools
        .found
        .get("python3")
        .context("python3")?
        .to_string_lossy()
        .into_owned();
    let out = sandbox::run(
        &ctx.sandbox,
        &work,
        &[python, "main.py".into()],
        &[],
        &Limits::default(),
    )?;
    assert!(out.stdout.contains("isolated"), "{out:?}");
    // A runaway is stopped by the wall clock.
    std::fs::write(work.join("spin.sh"), "while :; do :; done\n")?;
    let limits = Limits {
        wall_secs: 2,
        cpu_secs: 10,
        ..Limits::default()
    };
    let out = sandbox::run(
        &ctx.sandbox,
        &work,
        &["/usr/bin/bash".into(), "spin.sh".into()],
        &[],
        &limits,
    )?;
    assert!(out.timed_out && !out.passed(), "{out:?}");
    assert!(out.duration_ms < 15_000);
    // The host's home is not visible: only the toolchain roots bound
    // read-only (and the directories leading to them) exist inside.
    let home = PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| Default::default()));
    let private = std::fs::read_dir(&home)?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .find(|p| !ctx.sandbox.extra_ro.iter().any(|b| b.starts_with(p)));
    if let Some(private) = private {
        std::fs::write(
            work.join("home.sh"),
            format!(
                "test -e '{}' && echo visible || echo hidden\n",
                private.display()
            ),
        )?;
        let out = sandbox::run(
            &ctx.sandbox,
            &work,
            &["/usr/bin/bash".into(), "home.sh".into()],
            &[],
            &Limits::default(),
        )?;
        assert!(
            out.stdout.contains("hidden"),
            "{} {out:?}",
            private.display()
        );
    }
    Ok(())
}

/// Every `run` and `compile` recipe executes a trivial passing program in
/// the sandbox (a language whose toolchain is missing or unusable on this
/// host is labelled unverified instead, which this test also accepts and
/// prints), and a failing program is rejected.
#[test]
fn every_recipe_runs_a_trivial_program_in_the_sandbox() -> anyhow::Result<()> {
    let Some(ctx) = sandbox_context("recipes")? else {
        return Ok(());
    };
    let programs: &[(&str, &str, &str, &str)] = &[
        ("rust", ".rs", "run", "#[cfg(test)]\nmod tests {\n    #[test]\n    fn adds() {\n        assert_eq!(1 + 1, 2);\n    }\n}\n"),
        ("c", ".c", "run", "#include <assert.h>\nint main(void) { assert(1 + 1 == 2); return 0; }\n"),
        ("cpp", ".cpp", "run", "#include <cassert>\nint main() { assert(1 + 1 == 2); return 0; }\n"),
        ("js_ts", ".mjs", "run", "import assert from 'node:assert/strict';\nassert.equal(1 + 1, 2);\n"),
        ("js_ts", ".ts", "run", "import assert from 'node:assert/strict';\nconst two: number = 2;\nassert.equal(1 + 1, two);\n"),
        ("go", ".go", "run", "package main\n\nimport \"fmt\"\n\nfunc main() {\n\tif 1+1 != 2 {\n\t\tpanic(\"bad\")\n\t}\n\tfmt.Println(\"ok\")\n}\n"),
        ("java", ".java", "run", "public class Main {\n    public static void main(String[] args) {\n        if (1 + 1 != 2) throw new AssertionError(\"bad\");\n        System.out.println(\"ok\");\n    }\n}\n"),
        ("csharp", ".cs", "run", "if (1 + 1 != 2) throw new System.Exception(\"bad\");\nSystem.Console.WriteLine(\"ok\");\n"),
        ("php", ".php", "run", "<?php\nif (1 + 1 !== 2) { exit(1); }\necho \"ok\\n\";\n"),
        ("ruby", ".rb", "run", "raise 'bad' unless 1 + 1 == 2\nputs 'ok'\n"),
        ("sql", ".sql", "run", "CREATE TABLE t (x INTEGER CHECK (x > 0));\nINSERT INTO t VALUES (1);\nSELECT count(*) FROM t;\n"),
        ("shell", ".sh", "run", "set -euo pipefail\n[ $((1 + 1)) -eq 2 ]\necho ok\n"),
        ("powershell", ".ps1", "run", "if (1 + 1 -ne 2) { throw 'bad' }\nWrite-Output 'ok'\n"),
        ("assembly_x86_64", ".asm", "compile", "section .text\nglobal _start\n_start:\n    mov eax, 60\n    xor edi, edi\n    syscall\n"),
        ("solidity", ".sol", "compile", "// SPDX-License-Identifier: MIT\npragma solidity >=0.8.0;\ncontract C {\n    function f() external pure returns (uint256) { return 1; }\n}\n"),
    ];
    let mut outcomes = Vec::new();
    for (key, ext, level, code) in programs {
        let mut item = code_item(key, ext, level);
        item.id = format!("recipe-{key}{}", ext.trim_start_matches('.'));
        let v = verify::verify_trace(&item, &format!("```\n{code}```\n"), false, &ctx)?;
        outcomes.push(format!("{key}{ext}: {} {}", v.decision, v.verification));
        let unverified = v.verification.starts_with("unverified:toolchain-missing");
        assert!(
            (v.decision == "keep" && v.verification.ends_with("-passed")) || unverified,
            "{key}{ext}: {} {} {:?} {:?}",
            v.decision,
            v.verification,
            v.reasons,
            v.steps
        );
    }
    eprintln!(
        "recipe outcomes: {outcomes:#?}; missing: {:?}",
        ctx.tools.missing
    );
    if ctx.tools.found.contains_key("gcc") {
        let failing = verify::verify_trace(
            &code_item("c", ".c", "run"),
            "```c\nint main(void) { return 3; }\n```\n",
            false,
            &ctx,
        )?;
        assert_eq!(failing.decision, "reject");
        assert_eq!(failing.verification, "verify:run-failed(exit 3)");
        let broken = verify::verify_trace(
            &code_item("c", ".c", "run"),
            "```c\nint main(void) { return }\n```\n",
            false,
            &ctx,
        )?;
        assert!(broken.verification.starts_with("verify:compile-failed"));
    }
    Ok(())
}

#[test]
fn secrets_policy_and_unverifiable_languages_get_their_decisions() -> anyhow::Result<()> {
    let ctx = verify::VerifyContext {
        sandbox: SandboxConfig {
            bwrap: PathBuf::from("/nonexistent/bwrap"),
            systemd_scope: false,
            extra_ro: Vec::new(),
            cache_dir: None,
        },
        tools: Toolchains::default(),
        scratch: tmp_dir("decisions")?,
        eval: CorpusIndex::default(),
    };
    let password: String = ['Z', 'q', '8', 'v', 'T', '2', 'm', 'K', '9', 'p', 'L', '4']
        .iter()
        .collect();
    let leaky =
        format!("```python\nDB = \"postgres://svc:{password}@db.internal:5432/app\"\n```\n");
    let v = verify::verify_trace(&code_item("python", ".py", "run"), &leaky, false, &ctx)?;
    assert_eq!(v.decision, "quarantine");
    assert!(v.reasons.iter().any(|r| r.starts_with("secret:")));
    assert!(
        !v.completion.contains(&password),
        "the stored completion is redacted"
    );
    let hs = code_item("haskell", ".hs", "none");
    let v = verify::verify_trace(
        &hs,
        "```haskell\nmain :: IO ()\nmain = print (1 + 1)\n```\n",
        false,
        &ctx,
    )?;
    assert_eq!(
        (v.decision.as_str(), v.verification.as_str()),
        ("keep-flagged", "unverified:no-toolchain-on-host")
    );
    let ruby = code_item("ruby", ".rb", "run");
    let v = verify::verify_trace(&ruby, "```ruby\nputs 1 + 1\n```\n", false, &ctx)?;
    assert_eq!(v.decision, "keep-flagged");
    assert!(v
        .verification
        .starts_with("unverified:toolchain-missing:ruby"));
    let mut prose = code_item("ctf_web", "", "policy");
    prose.answer_format = "prose".into();
    let v = verify::verify_trace(&prose, PROSE, true, &ctx)?;
    assert_eq!(
        (v.decision.as_str(), v.verification.as_str()),
        ("keep-flagged", "policy-only")
    );
    let targeted = "Steps:\n```bash\ncurl http://shop.victimcorp.com/login\n```\n";
    let v = verify::verify_trace(&prose, targeted, true, &ctx)?;
    assert_eq!(v.decision, "reject");
    let web = code_item("web", ".html", "syntax");
    let v = verify::verify_trace(
        &web,
        "```html\n<!DOCTYPE html><html><body><p>x</p></body></html>\n```\n",
        false,
        &ctx,
    )?;
    assert_eq!(
        (v.decision.as_str(), v.verification.as_str()),
        ("keep", "syntax-passed")
    );
    Ok(())
}

#[test]
fn verify_and_pack_a_domain_end_to_end_in_the_trainer_format() -> anyhow::Result<()> {
    let run = tmp_dir("e2e")?;
    let d = domain("cybersecurity/ctf_web")?;
    let built = curriculum::build_domain(&contract()?, &d, &small(6), &CorpusIndex::default())?;
    let items = built.items;
    curriculum::write_items(&super::curriculum_dir(&run, &d).join("items.jsonl"), &items)?;
    let teacher_dir = super::teacher_dir(&run, &d);
    for (n, item) in items.iter().enumerate() {
        let completion = if n == 0 {
            "```bash\ncurl http://shop.victimcorp.com/\n```\n".to_string()
        } else {
            format!("{PROSE}\nItem {n}: document the finding for the lab report.\n")
        };
        super::append_jsonl(
            &teacher_dir.join("traces.jsonl"),
            &json!({"id": item.trace_id, "language": "ctf_web", "prompt": item.prompt,
                    "completion": completion, "model": "open/model-a", "usage": {},
                    "seed": item.seed, "source": "teacher", "provider": "nim",
                    "requested_model": "open/model-a"}),
        )?;
    }
    super::write_json(&teacher_dir.join("DONE.json"), &json!({"done": true}))?;
    let ctx = verify::VerifyContext {
        sandbox: SandboxConfig {
            bwrap: PathBuf::from("/nonexistent/bwrap"),
            systemd_scope: false,
            extra_ro: Vec::new(),
            cache_dir: None,
        },
        tools: Toolchains::default(),
        scratch: run.join("scratch"),
        eval: CorpusIndex::default(),
    };
    let config = verify::DomainConfig {
        run_dir: &run,
        domain: &d,
        offensive: true,
        items: &items,
        jobs: 3,
        require_generation_done: true,
    };
    let report = verify::verify_domain(&config, &ctx)?;
    assert_eq!(
        report.get("traces_decided").and_then(Value::as_u64),
        Some(36)
    );
    assert!(super::verified_dir(&run, &d).join("DONE.json").is_file());
    // A rerun decides nothing again.
    let again = verify::verify_domain(&config, &ctx)?;
    assert_eq!(
        again.get("decided_this_run").and_then(Value::as_u64),
        Some(0)
    );
    let decisions =
        super::read_jsonl_values(&super::verified_dir(&run, &d).join("decisions.jsonl"))?;
    assert_eq!(decisions.len(), 36);
    assert_eq!(
        decisions
            .iter()
            .filter(|r| r.get("decision").and_then(Value::as_str) == Some("reject"))
            .count(),
        1
    );

    let coverage = pack::build_pack(&pack::Config {
        run_dir: &run,
        domain: &d,
        is_language: false,
        items: &items,
    })?;
    assert_eq!(
        coverage
            .get("families_crossing_splits")
            .and_then(Value::as_array)
            .map(Vec::len),
        Some(0)
    );
    let dir = super::pack_dir(&run, &d);
    for name in [
        "train.jsonl",
        "validation.jsonl",
        "manifest.json",
        "pack.lock.json",
        "coverage.json",
        "DONE.json",
    ] {
        assert!(dir.join(name).is_file(), "{name} missing");
    }
    let train = super::read_jsonl_values(&dir.join("train.jsonl"))?;
    let validation = super::read_jsonl_values(&dir.join("validation.jsonl"))?;
    assert_eq!(train.len() + validation.len(), 35);
    assert!(train
        .iter()
        .all(|r| r.get("field").and_then(Value::as_str) == Some("ctf_web")));
    // The trainer reads the pack as it is.
    let batch = crate::student::LanguageBatch::load(&dir.join("train.jsonl"), None, 4096, 7)?;
    assert_eq!(batch.len(), train.len());
    let lock = crate::provenance::rebuild::read_lock(&dir.join("pack.lock.json"))?;
    assert!(lock.files.contains_key("train.jsonl") && !lock.files.contains_key("coverage.json"));
    // Rebuilding is deterministic.
    let before = std::fs::read(dir.join("train.jsonl"))?;
    pack::build_pack(&pack::Config {
        run_dir: &run,
        domain: &d,
        is_language: false,
        items: &items,
    })?;
    assert_eq!(before, std::fs::read(dir.join("train.jsonl"))?);
    Ok(())
}

#[test]
fn pack_languages_use_the_registry_name_when_the_build_knows_it() {
    assert_eq!(pack::trainer_language("js_ts"), "jsts");
    assert_eq!(pack::trainer_language("csharp"), "csharp");
    assert_eq!(pack::trainer_language("assembly_x86_64"), "assembly_x86_64");
}

#[test]
fn jsonl_helpers_tolerate_a_torn_final_line() -> anyhow::Result<()> {
    let dir = tmp_dir("jsonl")?;
    let path = dir.join("x.jsonl");
    std::fs::write(&path, "{\"a\":1}\n{\"b\":")?;
    assert_eq!(super::read_jsonl_values(&path)?.len(), 1);
    super::append_jsonl(&path, &json!({"c": 3}))?;
    let text = std::fs::read_to_string(&path)?;
    assert_eq!(
        text, "{\"a\":1}\n{\"c\":3}\n",
        "the torn line is cut, not buried"
    );
    std::fs::write(&path, "{\"a\":1}\nnot json\n{\"c\":3}\n")?;
    assert!(
        super::read_jsonl_values(&path).is_err(),
        "corruption mid-file is loud"
    );
    assert_eq!(super::utc_day(NOW), "2026-11-28");
    Ok(())
}

#[test]
fn a_solc_select_shim_resolves_to_its_installed_compiler() -> anyhow::Result<()> {
    let home = tmp_dir("solc-select")?;
    let bin = home.join("venv/bin");
    std::fs::create_dir_all(&bin)?;
    let shim = bin.join("solc");
    std::fs::write(
        &shim,
        "#!/venv/bin/python -E\nimport sys\nfrom solc_select.__main__ import solc\n",
    )?;
    let root = home.join(".solc-select");
    for version in ["0.8.20", "0.8.30"] {
        let dir = root.join("artifacts").join(format!("solc-{version}"));
        std::fs::create_dir_all(&dir)?;
        std::fs::write(dir.join(format!("solc-{version}")), b"\x7fELF")?;
    }
    std::fs::write(root.join("global-version"), "0.8.20\n")?;

    // The global version picks the compiler; SOLC_VERSION overrides it.
    let global = verify::solc_select_artifact(&home, &shim, None);
    assert_eq!(
        global,
        Some(root.join("artifacts/solc-0.8.20/solc-0.8.20")),
        "the global version's compiler"
    );
    let pinned = verify::solc_select_artifact(&home, &shim, Some("0.8.30"));
    assert_eq!(pinned, Some(root.join("artifacts/solc-0.8.30/solc-0.8.30")));
    // An uninstalled version, a path-like version and a non-shim resolve to nothing.
    assert_eq!(
        verify::solc_select_artifact(&home, &shim, Some("0.4.26")),
        None
    );
    assert_eq!(
        verify::solc_select_artifact(&home, &shim, Some("../../x")),
        None
    );
    let real_solc = bin.join("solc-native");
    std::fs::write(&real_solc, b"\x7fELF")?;
    assert_eq!(verify::solc_select_artifact(&home, &real_solc, None), None);
    std::fs::remove_dir_all(&home)?;
    Ok(())
}
