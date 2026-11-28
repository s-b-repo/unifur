//! Exercise the Rust Nina workflow through the same CLI used by local runs.

use anyhow::{ensure, Context as _, Result};
use burn::module::{Module, ModuleVisitor, Param};
use burn::tensor::Tensor;
use diffusionblocks::checkpoint::{file_sha256_hex, TrainState};
use diffusionblocks::corpus::TokenCorpus;
use diffusionblocks::ncm::generator::load_generator;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        if let Err(error) = std::fs::remove_dir_all(&self.0) {
            eprintln!(
                "could not remove test scratch {}: {error}",
                self.0.display()
            );
        }
    }
}

fn call(args: &[&str]) -> Result<Output> {
    Ok(Command::new(env!("CARGO_BIN_EXE_dblocks"))
        .env("RAYON_NUM_THREADS", "1")
        .env("MATMUL_NUM_THREADS", "1")
        .arg("ncm")
        .args(args)
        .output()?)
}

fn json_call(args: &[&str]) -> Result<Value> {
    let out = call(args)?;
    ensure!(
        out.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).context("read dblocks NCM response")
}

fn make_pack(path: &Path) -> Result<()> {
    std::fs::create_dir_all(path)?;
    let vocab = path.join("tokenizer.json");
    std::fs::write(
        &vocab,
        br#"{"model":{"type":"BPE","vocab":{"[B]":0,"[E]":1,"[P]":2,"A":3,"Z":4},"merges":[]}}"#,
    )?;
    let corpus: &[(&str, &[u16])] = &[
        (
            "train.codec.bin",
            &[3, 1, 2, 2, 4, 1, 2, 2, 3, 1, 2, 2, 4, 1, 2, 2],
        ),
        ("validation.codec.bin", &[3, 1, 2, 2, 4, 1, 2, 2]),
        (
            "train.aligned.bin",
            &[
                2, 2, 3, 3, 1, 2, 2, 2, 2, 4, 4, 1, 2, 2, 2, 3, 3, 3, 1, 2, 2, 2, 4, 4, 4, 1, 2, 2,
            ],
        ),
        (
            "validation.aligned.bin",
            &[2, 3, 4, 3, 1, 2, 2, 2, 4, 3, 4, 1, 2, 2],
        ),
        (
            "test.aligned.bin",
            &[3, 3, 4, 3, 1, 2, 2, 4, 4, 3, 4, 1, 2, 2],
        ),
    ];
    let mut hashes = serde_json::Map::new();
    for &(name, tokens) in corpus {
        let file = path.join(name);
        TokenCorpus::write(&file, tokens)?;
        hashes.insert(name.to_string(), file_sha256_hex(&file)?.into());
    }
    let manifest = json!({"format":1,"vocab_size":5,"prompt_width_tokens":3,"response_width_tokens":4,
        "special_ids":{"bos":0,"eos":1,"pad":2},"tokenizer_sha256":file_sha256_hex(&vocab)?,"corpus_hashes":hashes});
    std::fs::write(path.join("manifest.json"), serde_json::to_vec(&manifest)?)?;
    Ok(())
}

#[test]
fn native_recipe_evaluates_both_controls_and_resumes_policy() -> Result<()> {
    let scratch =
        Scratch(std::env::temp_dir().join(format!("unifur-nina-native-{}", std::process::id())));
    std::fs::create_dir(&scratch.0)?;
    let pack_path = scratch.0.join("pack");
    make_pack(&pack_path)?;
    let pack = pack_path.to_str().context("pack path is not UTF-8")?;
    let config_path = scratch.0.join("recipe.json");
    let config = config_path.to_str().context("config path is not UTF-8")?;
    let run_path = scratch.0.join("run");
    let run = run_path.to_str().context("run path is not UTF-8")?;
    let recipe = |seed| {
        json!({"version":1, "seed":seed, "hidden":8, "heads":2, "codec_steps":2,
        "generator_steps":4, "codec_batch_size":2, "generator_batch_size":2, "chunk_rows":3,
        "validation_windows":2, "checkpoint_every":2})
    };
    std::fs::write(config, serde_json::to_vec(&recipe(42))?)?;
    let train = ["recipe", "--config", config, "--pack", pack, "--out", run];
    let trained = json_call(&train)?;
    assert_eq!(json_call(&train)?, trained);
    assert_eq!(
        trained["selected_generator"],
        trained["supervised_generator"]
    );
    let codec = trained["tokenizer"]
        .as_str()
        .context("missing lexical codec")?;
    let actor = trained["supervised_generator"]
        .as_str()
        .context("missing supervised generator")?;
    let codec_validation = json_call(&[
        "evaluate",
        "--pack",
        pack,
        "--tokenizer",
        codec,
        "--codec-only",
    ])?;
    assert_eq!(codec_validation["codec"]["exact_through_eos"], 2);
    assert_eq!(codec_validation["codec_exact_records"], 2);
    assert_eq!(
        codec_validation["codec_exact_records"],
        codec_validation["available"]
    );
    assert!(codec_validation.get("generator").is_none());
    let review = json_call(&[
        "evaluate",
        "--pack",
        pack,
        "--tokenizer",
        codec,
        "--generator",
        actor,
        "--diagnostics",
        "--split",
        "test",
    ])?;
    assert_eq!(review["step"], 4);
    assert_eq!(review["generator"]["terminated"], 2);
    assert_eq!(review["generator"]["invalid_special"], 0);
    assert_eq!(review["generator"], review["generator_neural_only"]);
    assert!(review.get("exact_solver").is_none());
    assert_eq!(review["generator_with_reference_prefix"]["cases"], 2);
    assert_eq!(review["generator_with_rotated_prompt"]["cases"], 2);
    let coarse = json_call(&[
        "evaluate",
        "--pack",
        pack,
        "--tokenizer",
        codec,
        "--generator",
        actor,
        "--neural-only",
        "--coarse-levels",
        "--teacher-forced",
        "--split",
        "test",
        "--batch-size",
        "1",
    ])?;
    assert_eq!(coarse["generator"], review["generator"]);
    let levels = coarse["coarse_levels"]
        .as_array()
        .context("missing coarse levels")?;
    assert_eq!(levels.len(), 2);
    assert_eq!(levels[0]["code_positions"], 2);
    assert_eq!(levels[1]["code_positions"], 4);
    assert_eq!(
        levels[0]["teacher_forced"]["matched_codes"],
        levels[0]["matched_codes"]
    );
    assert!(levels[1]["prefix_correct"].as_u64() <= levels[0]["prefix_correct"].as_u64());
    assert_eq!(coarse["generator_with_reference_prefix"]["cases"], 2);
    assert_eq!(
        levels[1]["prefix_correct"]
            .as_u64()
            .context("expected a prefix count")?
            + levels[1]["first_error_cases"]
                .as_u64()
                .context("expected an error count")?,
        levels[0]["prefix_correct"]
            .as_u64()
            .context("expected a prefix count")?,
    );

    let combined_path = scratch.0.join("combined");
    let combined = combined_path
        .to_str()
        .context("combined run is not UTF-8")?;
    let mut combined_recipe = recipe(42);
    combined_recipe["finest_loss_share"] = json!(0.35);
    combined_recipe["policy"] = json!({"steps": 2, "group_size": 4, "checkpoint_every": 2});
    std::fs::write(config, serde_json::to_vec(&combined_recipe)?)?;
    let train_combined = [
        "recipe", "--config", config, "--pack", pack, "--out", combined,
    ];
    let result = json_call(&train_combined)?;
    assert_eq!(json_call(&train_combined)?, result);
    let selection = &result["policy_selection"];
    let supervised = &selection["supervised_validation"];
    let policy = &selection["policy_validation"];
    assert_eq!(supervised["cases"], 2);
    assert_eq!(policy["cases"], 2);
    assert_eq!(supervised["split"], "validation");
    assert_eq!(policy["split"], "validation");
    let exact = |report: &Value| {
        report["generator"]["exact_through_eos"]
            .as_u64()
            .context("expected exact scores")
    };
    let selected = if exact(policy)? > exact(supervised)? {
        &result["policy"]["checkpoint"]
    } else {
        &result["supervised_generator"]
    };
    assert_eq!(&result["selected_generator"], selected);

    let catalog_path = scratch.0.join("prompts.csv");
    std::fs::write(
        &catalog_path,
        "act,prompt,type\nRepeat,${letter:A}${letter:A},TEXT\n",
    )?;
    let catalog = catalog_path.to_str().context("catalog path is not UTF-8")?;
    let rendered = json_call(&[
        "prompts",
        "--catalog",
        catalog,
        "render",
        "--template",
        "Repeat",
    ])?;
    assert_eq!(rendered["prompt"], "AA");
    let ids_path = scratch.0.join("generated.json");
    let generated = call(&[
        "generate",
        "--pack",
        pack,
        "--tokenizer",
        codec,
        "--generator",
        actor,
        "--catalog",
        catalog,
        "--template",
        "Repeat",
        "--framed",
        "--token-ids-json",
        ids_path
            .to_str()
            .context("generated IDs path is not UTF-8")?,
    ])?;
    ensure!(
        generated.status.success(),
        "generate: {}",
        String::from_utf8_lossy(&generated.stderr)
    );
    let ids: Vec<Vec<u32>> = serde_json::from_slice(&std::fs::read(ids_path)?)?;
    let row = ids.first().context("generate returned no response")?;
    let eos = row
        .iter()
        .position(|&id| id == 1)
        .context("no generated EOS")?;
    assert!(row[..eos].iter().all(|&id| id >= 3));
    assert!(row[eos + 1..].iter().all(|&id| id == 2));

    std::fs::write(config, serde_json::to_vec(&recipe(43))?)?;
    let mismatch = call(&train)?;
    assert!(!mismatch.status.success());
    assert!(String::from_utf8_lossy(&mismatch.stderr).contains("recipe or pack changed"));

    let interrupted_path = scratch.0.join("interrupted");
    let continuous_path = scratch.0.join("continuous");
    let run_policy = |out: &Path, stop_after: Option<&str>| -> Result<Value> {
        let out = out.to_str().context("policy path is not UTF-8")?;
        let mut args = vec![
            "policy-train",
            "--pack",
            pack,
            "--tokenizer",
            codec,
            "--generator",
            actor,
            "--out",
            out,
            "--steps",
            "3",
            "--group-size",
            "8",
            "--checkpoint-every",
            "2",
        ];
        if let Some(round) = stop_after {
            args.extend(["--stop-after", round]);
        }
        json_call(&args)
    };
    let first = run_policy(&interrupted_path, Some("1"))?;
    assert_eq!(first["optimizer_updates"], 0);
    let paused = run_policy(&interrupted_path, Some("2"))?;
    assert_eq!(paused["rounds"], 2);
    let paused_updates = paused["optimizer_updates"]
        .as_u64()
        .context("missing paused update count")?;
    assert!(paused_updates > 0);
    let reset_path = scratch.0.join("reset-optimizer");
    copy_with_earlier_optimizer(
        policy_checkpoint(&paused)?,
        policy_checkpoint(&first)?,
        &reset_path,
    )?;
    let continued = run_policy(&interrupted_path, None)?;
    let continuous = run_policy(&continuous_path, None)?;
    let reset = run_policy(&reset_path, None)?;
    assert_eq!(continued["rounds"], 3);
    assert!(
        continued["optimizer_updates"]
            .as_u64()
            .context("missing policy update count")?
            > paused_updates
    );
    assert_eq!(
        continued["optimizer_updates"],
        continuous["optimizer_updates"]
    );
    assert_eq!(
        continued["active_prompt_groups"],
        continuous["active_prompt_groups"]
    );
    assert_eq!(continued["reward_mean"], continuous["reward_mean"]);
    let weights = model_weights(&continued)?;
    let expected = model_weights(&continuous)?;
    const REPLAY_TOLERANCE: f32 = 2e-6;
    // Separate Burn backwards can accumulate contributions in different orders.
    let difference = max_weight_delta(&weights, &expected);
    assert!(
        difference < REPLAY_TOLERANCE,
        "policy resume changed weights by {difference:.3e}"
    );
    // The same checkpoint with reset moments must fail the same replay comparison.
    let reset_difference = max_weight_delta(&model_weights(&reset)?, &expected);
    assert!(
        reset_difference > REPLAY_TOLERANCE,
        "policy replay did not detect a reset optimizer: weight delta {reset_difference:.3e}"
    );
    Ok(())
}

fn policy_checkpoint(report: &Value) -> Result<&Path> {
    report["checkpoint"]
        .as_str()
        .map(Path::new)
        .context("missing policy checkpoint")
}

fn copy_with_earlier_optimizer(model: &Path, earlier: &Path, output: &Path) -> Result<()> {
    let mut state = TrainState::for_model(model)?.context("missing paused training state")?;
    state.verify_files(&TrainState::dir_for(model))?;
    let initial = TrainState::for_model(earlier)?.context("missing initial policy state")?;
    let initial_optimizer = initial
        .optimizer
        .context("missing initial optimizer record")?;
    let saved_optimizer = state
        .optimizer
        .as_ref()
        .context("missing paused optimizer record")?;
    assert_ne!(saved_optimizer.sha256, initial_optimizer.sha256);

    let copy = output.join(model.file_name().context("missing policy model filename")?);
    let state_dir = TrainState::dir_for(&copy);
    std::fs::create_dir_all(&state_dir)?;
    std::fs::copy(model, &copy)?;
    std::fs::copy(
        TrainState::dir_for(earlier).join(&initial_optimizer.path),
        state_dir.join(&initial_optimizer.path),
    )?;
    state.optimizer = Some(initial_optimizer);
    state.write(&state_dir)?;
    state.verify_files(&state_dir)
}

fn max_weight_delta(left: &[f32], right: &[f32]) -> f32 {
    assert_eq!(left.len(), right.len());
    left.iter()
        .zip(right)
        .map(|(&left, &right)| (left - right).abs())
        .fold(0.0, f32::max)
}

fn model_weights(report: &Value) -> Result<Vec<f32>> {
    type B = burn::backend::NdArray<f32>;
    struct Weights(Vec<f32>);
    impl ModuleVisitor<B> for Weights {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<B, D>>) {
            self.0.extend(param.val().into_data().iter::<f32>());
        }
    }
    let loaded = load_generator::<B>(policy_checkpoint(report)?, &Default::default())?;
    let mut weights = Weights(Vec::new());
    loaded.model.visit(&mut weights);
    ensure!(
        !weights.0.is_empty() && weights.0.iter().all(|weight| weight.is_finite()),
        "policy checkpoint needs finite model weights"
    );
    Ok(weights.0)
}
