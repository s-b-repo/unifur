//! Layered expert modules on the command line: export a student into a module
//! directory (one shared base plus one plug-in module per expert, stored
//! layer by layer as sorted safetensors files), import it back bit for bit,
//! compose the base with any subset of experts, list, verify and reindex a
//! directory, size a config, and write the specialists-wave training jobs.
//!
//! ```text
//! expert_modules export  --config student.json --checkpoint student.mpk --out store/
//! expert_modules import  --dir store/ --out imported/
//! expert_modules compose --dir store/ --experts coding/rust,cybersecurity/hardening \
//!                        [--layout full|minimal] --out composed/
//! expert_modules list    --dir store/
//! expert_modules verify  --dir store/ [--roundtrip]
//! expert_modules index   --dir store/
//! expert_modules size    --config student.json
//! expert_modules jobs    --run-dir <run dir> --config student.json
//! ```
//!
//! Every command prints JSON lines. The format is `diffusionblocks::modules`;
//! the expert-only trainer is `nim_distill_low_memory --train-expert`.

use std::{
    fs,
    path::{Path, PathBuf},
};

use anyhow::{ensure, Context, Result};
use burn::module::Module;
use burn_ndarray::NdArray;
use clap::{Parser, Subcommand};
use diffusionblocks::{
    checkpoint,
    experiment::run::parameter_digest,
    modules::{self, ComposeRequest, LayoutPolicy, ModuleId, ModuleSizing, ModuleStore},
    student::{GeometricStudent, StudentConfig},
};
use serde_json::{json, Value};

type Cpu = NdArray<f32>;
type Student = GeometricStudent<Cpu>;

#[derive(Parser)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Split a student checkpoint into a module directory.
    Export {
        #[arg(long)]
        config: PathBuf,
        #[arg(long)]
        checkpoint: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Compose every stored expert into a student checkpoint.
    Import {
        #[arg(long)]
        dir: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Compose the base with a subset of the stored experts; absent experts
    /// are disabled (full layout) or left out (minimal layout).
    Compose {
        #[arg(long)]
        dir: PathBuf,
        /// Comma-separated `group/key` list.
        #[arg(long, value_delimiter = ',', required = true)]
        experts: Vec<String>,
        #[arg(long, default_value = "full")]
        layout: LayoutPolicy,
        #[arg(long)]
        out: PathBuf,
    },
    /// Print the directory's base, experts and files.
    List {
        #[arg(long)]
        dir: PathBuf,
    },
    /// Check hashes, shapes, digests and base pins; with --roundtrip also
    /// import everything and check every module digest of the result.
    Verify {
        #[arg(long)]
        dir: PathBuf,
        #[arg(long)]
        roundtrip: bool,
    },
    /// Rewrite manifest.json from base.json and every expert.json.
    Index {
        #[arg(long)]
        dir: PathBuf,
    },
    /// Base and per-expert parameter counts, and laptop CPU time per expert.
    Size {
        #[arg(long)]
        config: PathBuf,
        /// Training tokens per trainable expert parameter (D = this x N).
        #[arg(long, default_value_t = 20.0)]
        tokens_per_param: f64,
        /// Sustained FLOP/s (AGENTS.md: 7.5e9 near width 256, 1.5e10 from
        /// width 512).
        #[arg(long)]
        throughput: Option<f64>,
    },
    /// Write one `train-<box>-<key>.json` job per contract domain.
    Jobs {
        #[arg(long)]
        run_dir: PathBuf,
        /// The base config the jobs are sized for.
        #[arg(long)]
        config: PathBuf,
        /// The unifur checkout the jobs run in.
        #[arg(long)]
        unifur: PathBuf,
        #[arg(long, default_value_t = 20.0)]
        tokens_per_param: f64,
        /// Mean bytes (tokens) per training row; one row per update.
        #[arg(long, default_value_t = 512.0)]
        bytes_per_row: f64,
        #[arg(long, default_value_t = 2000)]
        checkpoint_every: usize,
        #[arg(long)]
        throughput: Option<f64>,
    },
}

fn emit(value: Value) {
    println!("{value}");
}

fn read_config(path: &Path) -> Result<StudentConfig> {
    let config: StudentConfig = serde_json::from_slice(
        &fs::read(path).with_context(|| format!("read {}", path.display()))?,
    )
    .with_context(|| format!("parse {}", path.display()))?;
    config.validate()?;
    Ok(config)
}

/// Save a composed student and its config, and describe it.
fn save(model: Student, config: &StudentConfig, out: &Path) -> Result<Value> {
    let digest = parameter_digest(&model);
    let digests = modules::module_digests(&model)?;
    fs::create_dir_all(out).with_context(|| format!("create {}", out.display()))?;
    modules::write_json(&out.join("config.json"), config)?;
    let file = checkpoint::save_record::<Cpu, _>(model.into_record(), out, "student")?;
    Ok(json!({
        "checkpoint": out.join("student.mpk"),
        "checkpoint_sha256": file.sha256,
        "config": out.join("config.json"),
        "parameter_sha256": digest,
        "base_digest": digests.base,
        "experts": digests.experts.iter().map(|(m, d)| json!({"module": m.to_string(), "module_digest": d})).collect::<Vec<_>>(),
        "disabled_boxes": config.disabled_boxes,
    }))
}

/// FLOPs and laptop hours for training one expert on a frozen base.
fn cost(
    sizing: &ModuleSizing,
    config: &StudentConfig,
    tokens_per_param: f64,
    throughput: f64,
) -> Value {
    let n_expert = sizing.expert_parameters as f64; // audit-allow: parameter counts are far below 2^53
                                                    // The forward runs the whole base plus every micro expert of the one box
                                                    // (MoSME evaluates every expert densely and gates them); the backward
                                                    // carries activation gradients down through every layer above the
                                                    // expert's first MoSME site (all but layer 0), and weight gradients for
                                                    // the expert alone.
    let n_forward = (sizing.base_parameters + sizing.expert_parameters) as f64; // audit-allow: parameter counts are far below 2^53
    let frozen_flops_per_token = 4.0 * n_forward + 2.0 * n_expert;
    let full_flops_per_token = 6.0 * n_forward;
    let tokens = tokens_per_param * n_expert;
    let hours = |flops_per_token: f64| flops_per_token * tokens / throughput / 3600.0;
    json!({
        "tokens": tokens.round(),
        "throughput_flops": throughput,
        "flops_per_token_frozen_base": frozen_flops_per_token,
        "flops_per_token_6n": full_flops_per_token,
        "laptop_hours_frozen_base": hours(frozen_flops_per_token),
        "laptop_hours_6n": hours(full_flops_per_token),
        "hidden_size": config.hidden_size,
        "note": "6*N*D (AGENTS.md) is the full-training bound; with a frozen base the weight gradients of the base are skipped but activation gradients still flow back through every layer above the expert's first MoSME site, so ~4*N_forward + 2*N_expert per token. Not counted: the causal geometric stream (quadratic in context) and batch-1 small-tensor overhead, both of which make the real number larger.",
    })
}

fn default_throughput(config: &StudentConfig) -> f64 {
    if config.hidden_size >= 512 {
        1.5e10
    } else {
        7.5e9
    }
}

fn main() -> Result<()> {
    match Cli::parse().command {
        Command::Export {
            config,
            checkpoint: path,
            out,
        } => {
            let config = read_config(&config)?;
            let device = Default::default();
            let model = checkpoint::load(Student::new(&config, &device)?, &path, &device)?;
            let manifest = modules::export_student(
                &model,
                &out,
                json!({"source": "export", "checkpoint": path}),
            )?;
            emit(json!({
                "exported": out,
                "base_digest": manifest.base_digest,
                "parameter_sha256": parameter_digest(&model),
                "experts": manifest.domains.iter().map(|d| d.module.to_string()).collect::<Vec<_>>(),
                "files": manifest.files.len(),
            }));
        }
        Command::Import { dir, out } => {
            let store = ModuleStore::open(&dir)?;
            let device = Default::default();
            let (model, config) = store.import::<Cpu>(&device)?;
            emit(json!({ "imported": save(model, &config, &out)? }));
        }
        Command::Compose {
            dir,
            experts,
            layout,
            out,
        } => {
            let store = ModuleStore::open(&dir)?;
            let request = ComposeRequest {
                modules: experts
                    .iter()
                    .map(|m| ModuleId::parse(m))
                    .collect::<Result<_>>()?,
                grow: None,
                layout,
            };
            let device = Default::default();
            let (model, config) = store.compose::<Cpu>(&request, &device)?;
            emit(json!({ "composed": save(model, &config, &out)? }));
        }
        Command::List { dir } => {
            let store = ModuleStore::open(&dir)?;
            let manifest = store.manifest();
            emit(json!({
                "base_digest": manifest.base_digest,
                "base_parameters": manifest.base_parameters,
                "layout": manifest.layout,
                "files": manifest.files.len(),
            }));
            for domain in &manifest.domains {
                emit(json!({
                    "module": domain.module.to_string(),
                    "contract_domain": domain.contract_domain,
                    "box_id": domain.box_id,
                    "domain_index": domain.domain_index,
                    "label": domain.label,
                    "parameters": domain.parameters,
                    "module_digest": domain.module_digest,
                    "base_matches": domain.trained_against_base == manifest.base_digest,
                }));
            }
        }
        Command::Verify { dir, roundtrip } => {
            let store = ModuleStore::open(&dir)?;
            let mut problems = store.verify()?;
            let mut certificate = Value::Null;
            if roundtrip {
                let device = Default::default();
                let (model, _) = store.import::<Cpu>(&device)?;
                let digests = modules::module_digests(&model)?;
                let mut residual = 0.0f64;
                if digests.base != store.base.base_digest {
                    residual = f64::INFINITY;
                    problems.push("the imported base does not digest to base.json's".into());
                }
                for (module, part) in &store.experts {
                    if digests.experts.get(module) != Some(&part.module_digest) {
                        residual = f64::INFINITY;
                        problems.push(format!(
                            "the imported {module} does not digest to its expert.json"
                        ));
                    }
                }
                certificate = json!({
                    "name": "module_export_import_round_trip",
                    "residual": residual,
                    "tolerance": 0.0,
                    "parameter_sha256": parameter_digest(&model),
                });
            }
            emit(json!({
                "dir": dir,
                "experts": store.experts.len(),
                "problems": problems,
                "roundtrip": certificate,
            }));
            ensure!(
                problems.is_empty(),
                "{} problem(s) in {}",
                problems.len(),
                dir.display()
            );
        }
        Command::Index { dir } => {
            let manifest = ModuleStore::open(&dir)?.write_manifest()?;
            emit(json!({
                "manifest": dir.join(modules::MANIFEST_FILE),
                "experts": manifest.domains.len(),
                "files": manifest.files.len(),
            }));
        }
        Command::Size {
            config,
            tokens_per_param,
            throughput,
        } => {
            let config = read_config(&config)?;
            let sizing = modules::sizing(&config)?;
            let throughput = throughput.unwrap_or_else(|| default_throughput(&config));
            emit(json!({
                "sizing": sizing,
                "contract_experts": modules::contract_modules().len(),
                "all_contract_experts_parameters": sizing.expert_parameters * modules::contract_modules().len(),
                "per_expert": cost(&sizing, &config, tokens_per_param, throughput),
            }));
        }
        Command::Jobs {
            run_dir,
            config,
            unifur,
            tokens_per_param,
            bytes_per_row,
            checkpoint_every,
            throughput,
        } => {
            let config = read_config(&config)?;
            let sizing = modules::sizing(&config)?;
            let throughput = throughput.unwrap_or_else(|| default_throughput(&config));
            let per_expert = cost(&sizing, &config, tokens_per_param, throughput);
            let tokens = per_expert["tokens"].as_f64().context("token budget")?;
            let hours = per_expert["laptop_hours_frozen_base"]
                .as_f64()
                .context("hours")?;
            let steps = (tokens / bytes_per_row).ceil().max(1.0) as u64; // audit-allow: a step count far below 2^53
            let jobs_dir = run_dir.join("jobs");
            fs::create_dir_all(&jobs_dir)?;
            let store = run_dir.join("modules/store");
            for (index, module) in modules::contract_modules().iter().enumerate() {
                // Job names, pack names and directories use the contract's
                // spelling of the key (`js_ts`); the trainer accepts it and
                // maps it to the registry box (`coding:jsts`).
                let key = module.contract_key();
                let domain = format!("{}/{key}", module.group);
                let name = format!("train-{}-{key}", module.group);
                let work = run_dir.join("modules/train").join(&module.group).join(&key);
                let out = work.join("out");
                let done = work.join("DONE.json");
                let seed = 1000 + index as u64; // audit-allow: 41 jobs
                let command = vec![
                    "target/release/examples/nim_distill_low_memory".to_string(),
                    "--config".into(),
                    store.join(modules::CONFIG_FILE).display().to_string(),
                    "--traces".into(),
                    "{pack}/train.jsonl".into(),
                    "--steps".into(),
                    steps.to_string(),
                    "--seed".into(),
                    seed.to_string(),
                    "--out".into(),
                    out.display().to_string(),
                    "--checkpoint-every".into(),
                    checkpoint_every.to_string(),
                    "--train-expert".into(),
                    domain.clone(),
                    "--base-modules".into(),
                    store.display().to_string(),
                    "--export-expert".into(),
                    store.display().to_string(),
                    "--done-marker".into(),
                    done.display().to_string(),
                    "--wait-for-base".into(),
                    "--min-available-mib".into(),
                    "4000".into(),
                ];
                // The queue runs `command` only while no checkpoint matches the
                // glob, and `resume_command` after that; both are idempotent
                // (a finished run re-run on its last checkpoint only exports).
                let mut resume = command.clone();
                resume.extend(["--resume".to_string(), "{latest_checkpoint}".to_string()]);
                let job = json!({
                    "schema": "specialist-job/1",
                    "name": name,
                    "kind": "train",
                    "depends_on": [format!("pack-{}-{key}", module.group)],
                    "cwd": unifur,
                    "command": command,
                    "resume_command": resume,
                    "checkpoint_glob": out.join("step-*/student.mpk"),
                    "done_marker": done,
                    "env": {"RAYON_NUM_THREADS": "4", "MATMUL_NUM_THREADS": "4"},
                    "min_available_mib": 4000,
                    "est_cpu_hours": (hours * 10.0).round() / 10.0,
                    "notes": {
                        "domain": domain,
                        "module": module.to_string(),
                        "domain_index": module.domain_index(),
                        "label": module.label(),
                        "steps_from": format!("{tokens_per_param} tokens per expert parameter x {} expert parameters / {bytes_per_row} bytes per row", sizing.expert_parameters),
                        "base_prerequisite": "the base must be exported to modules/store (expert_modules export); until it is, the job exits 75 (--wait-for-base) and the queue retries",
                        "build_prerequisite": "cargo build --release --offline --example nim_distill_low_memory",
                        "pack": "{pack}/train.jsonl, the pipeline's packed rows (LanguageBatch schema)",
                    },
                });
                modules::write_json(&jobs_dir.join(format!("{name}.json")), &job)?;
            }
            emit(json!({
                "jobs": modules::contract_modules().len(),
                "dir": jobs_dir,
                "steps": steps,
                "per_expert": per_expert,
            }));
        }
    }
    Ok(())
}
