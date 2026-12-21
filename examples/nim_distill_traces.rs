//! Collect NIM completions for a fixed distillation prompt set.

/// The allocator `dblocks` installs, so a seeded run of this example
/// computes the same bits in every process: without it the CPU backend's
/// reciprocal depends on where each buffer happens to be allocated (see
/// [`diffusionblocks::experiment::run::SimdAlignedAllocator`]).
#[global_allocator]
static ALLOCATOR: diffusionblocks::experiment::run::SimdAlignedAllocator =
    diffusionblocks::experiment::run::SimdAlignedAllocator;

use std::path::PathBuf;

use anyhow::{ensure, Context, Result};
use clap::Parser;
use diffusionblocks::cheat::CheatGate;
use diffusionblocks::nim::{
    NimClient, NimConfig, TraceBudget, TracePrompt, BASE_URL_ENV, MODEL_ENV,
};
use diffusionblocks::ratelimit::PausePolicy;
use diffusionblocks::teacher::{generate_resumable, GenerationSettings, PoolConfig, SystemEnv};

#[derive(Parser)]
struct Args {
    /// JSON array of fixed prompts. Completed prompt IDs are reused on resume.
    #[arg(long)]
    prompts: PathBuf,
    /// Durable JSONL traces. The teacher writes its request journal beside it.
    #[arg(long)]
    out: PathBuf,
    /// The NIM model ID. Can also be set through NIM_MODEL.
    #[arg(long)]
    model: Option<String>,
    /// Disable teacher reasoning for endpoints that support enable_thinking.
    #[arg(long)]
    direct_answers: bool,
    /// Cumulative request cap, including retries and requests from earlier runs.
    #[arg(long)]
    max_requests: usize,
    /// Minimum request interval. Server hints may extend it.
    #[arg(long, default_value_t = 2_500)]
    interval_ms: u64,
    /// Leave the journal ready to resume when a pause would exceed this bound.
    #[arg(long, default_value_t = 300)]
    max_idle_secs: u64,
}

fn main() -> Result<()> {
    let args = Args::parse();
    ensure!(args.max_requests > 0, "max_requests must be positive");
    let prompts: Vec<TracePrompt> = serde_json::from_slice(
        &std::fs::read(&args.prompts)
            .with_context(|| format!("read prompts from {}", args.prompts.display()))?,
    )?;
    ensure!(!prompts.is_empty(), "the distillation prompt set is empty");
    let pause = PausePolicy {
        min_interval_ms: args.interval_ms,
        max_idle_secs: args.max_idle_secs,
        ..PausePolicy::default()
    };
    let model = args
        .model
        .or_else(|| std::env::var(MODEL_ENV).ok())
        .filter(|name| !name.trim().is_empty())
        .context("supply a NIM model ID through --model or NIM_MODEL")?;
    let config = NimConfig {
        base_url: std::env::var(BASE_URL_ENV)
            .unwrap_or_else(|_| diffusionblocks::nim::DEFAULT_BASE_URL.to_owned()),
        model,
        pause: pause.clone(),
        ..NimConfig::default()
    };
    let client = NimClient::from_env_config(config)?;
    let client = if args.direct_answers {
        client.with_direct_answers()
    } else {
        client
    };
    let config = client.config();
    let pool = PoolConfig {
        models: vec![config.model.clone()],
        pause,
        forbid_mixing: true,
    };
    let settings = GenerationSettings {
        budget: TraceBudget {
            max_requests: args.max_requests,
        },
        gate: &CheatGate::patterns_only(),
        pool: &pool,
        max_retries: config.max_retries,
        backoff_base_ms: config.backoff_base_ms,
    };
    let report = generate_resumable(&client, &SystemEnv, &prompts, &args.out, &settings)?;
    println!(
        "{}",
        serde_json::json!({
            "served": report.served,
            "skipped_existing": report.skipped_existing,
            "skipped_budget": report.skipped_budget,
            "skipped_paused": report.skipped_paused,
            "failed": report.failed,
            "requests_this_run": report.requests_this_run,
            "requests_spent_total": report.requests_spent_total,
            "rate_limit_events": report.rate_limit_events,
            "anti_cheat_scanned": report.cheat_scan.scanned,
            "anti_cheat_rejected": report.cheat_scan.dropped,
            "anti_cheat_reasons": report.cheat_scan.dropped_by_class,
            "stopped": report.stopped,
        })
    );
    Ok(())
}
