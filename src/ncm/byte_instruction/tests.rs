use super::*;
use anyhow::{Context as _, Result};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

fn scratch(label: &str) -> Result<PathBuf> {
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!(
        "unifur-byte-{label}-{}-{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir(&path)?;
    Ok(path)
}

fn record(split: &str, index: usize) -> Instruction {
    Instruction {
        id: format!("{split}-{index}"),
        group: format!("{split}-{index}"),
        prompt: format!("{split} question {index}?"),
        answer: if index.is_multiple_of(2) { "Y" } else { "N" }.to_string(),
        family: "fixture".to_string(),
        trace: vec!["A.".to_string(), "B.".to_string()],
        history: Vec::new(),
        pairs: Vec::new(),
        provenance: serde_json::Value::Null,
    }
}

fn fixture(root: &Path) -> Result<pack::BytePack> {
    for split in ["train", "validation", "test"] {
        let records: Vec<_> = (0..4).map(|index| record(split, index)).collect();
        let mut bytes = Vec::new();
        for record in records {
            serde_json::to_writer(&mut bytes, &record)?;
            bytes.push(b'\n');
        }
        std::fs::write(root.join(format!("{split}.jsonl")), bytes)?;
    }
    pack::build(&PackArgs {
        train: root.join("train.jsonl"),
        validation: root.join("validation.jsonl"),
        test: root.join("test.jsonl"),
        out: root.join("pack"),
        prompt_bytes: 64,
        response_bytes: 8,
        trace_steps: "all,1,0".to_string(),
        seed: 42,
    })?;
    pack::BytePack::load(&root.join("pack"))
}

fn reseal(pack: &pack::BytePack, file: &str) -> Result<()> {
    let mut manifest = pack.manifest.clone();
    manifest.files.insert(
        file.to_string(),
        crate::checkpoint::file_sha256_hex(&pack.dir.join(file))?,
    );
    std::fs::write(
        pack.dir.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )?;
    Ok(())
}

#[test]
fn split_integrity_rejects_leakage_and_contradictory_labels() -> Result<()> {
    let mut splits: BTreeMap<String, Vec<Instruction>> = ["train", "validation", "test"]
        .into_iter()
        .map(|split| (split.to_string(), vec![record(split, 0)]))
        .collect();
    pack::validate_splits(&splits)?;
    splits.get_mut("test").context("test split")?[0].group = "train-0".to_string();
    assert!(pack::validate_splits(&splits).is_err());
    splits.get_mut("test").context("test split")?[0] = record("test", 0);
    splits.get_mut("test").context("test split")?[0].prompt = record("train", 0).prompt;
    assert!(pack::validate_splits(&splits).is_err());
    splits.get_mut("test").context("test split")?[0] = record("test", 0);
    let mut conflict = record("train", 0);
    conflict.id = "different-id".to_string();
    conflict.answer = "conflicting answer".to_string();
    splits
        .get_mut("train")
        .context("train split")?
        .push(conflict);
    assert!(pack::validate_splits(&splits).is_err());
    Ok(())
}

#[test]
fn pairs_require_both_sides_and_correct_flip_or_hold_labels() -> Result<()> {
    let mut a = record("train", 0);
    a.pairs.push(PairMembership {
        id: "pair".to_string(),
        perturbed: false,
        flip: true,
    });
    let mut b = record("train", 1);
    b.group = a.group.clone();
    b.pairs.push(PairMembership {
        id: "pair".to_string(),
        perturbed: true,
        flip: true,
    });
    let mut splits = BTreeMap::from([("train".to_string(), vec![a.clone(), b.clone()])]);
    pack::validate_splits(&splits)?;
    b.answer = a.answer.clone();
    splits.insert("train".to_string(), vec![a.clone(), b]);
    assert!(pack::validate_splits(&splits).is_err());
    splits.insert("train".to_string(), vec![a]);
    assert!(pack::validate_splits(&splits).is_err());
    Ok(())
}

#[test]
fn family_pair_metrics_include_strict_flips_and_spurious_holds() -> Result<()> {
    let mut records: Vec<_> = (0..3).map(|index| record("test", index)).collect();
    for (index, perturbed, flip) in [
        (0, false, true),
        (1, true, true),
        (0, false, false),
        (2, true, false),
    ] {
        records[index].pairs.push(PairMembership {
            id: if flip { "flip" } else { "hold" }.to_string(),
            perturbed,
            flip,
        });
    }
    let predictions: Vec<_> = records
        .iter()
        .zip(["Y", "N", "N"])
        .map(|(record, answer)| runtime::Prediction {
            id: record.id.clone(),
            family: record.family.clone(),
            expected: record.answer.clone(),
            expected_answer: record.answer.clone(),
            answer: Some(answer.to_string()),
            response: Response {
                bytes: answer.as_bytes().to_vec(),
                text: answer.to_string(),
                terminated: true,
                valid_utf8: true,
                invalid_control: false,
                windows: 1,
                level_calls: 1,
                recurrent_updates: 1,
                dropped_history_turns: 0,
                seconds: 0.0,
            },
        })
        .collect();
    let mut scores = runtime::Scores::default();
    let mut families = BTreeMap::from([("fixture".to_string(), runtime::Scores::default())]);
    runtime::pair_scores(&records, &predictions, &mut scores, &mut families)?;
    for observed in [&scores, families.get("fixture").context("fixture family")?] {
        assert_eq!(observed.flip_pairs, 1);
        assert_eq!(observed.strict_flips, 1);
        assert_eq!(observed.hold_pairs, 1);
        assert_eq!(observed.correct_holds, 0);
        assert_eq!(observed.spurious_changes, 1);
    }
    Ok(())
}

#[test]
fn pack_checks_payloads_even_after_manifest_checksums_are_resealed() -> Result<()> {
    for file in [
        "stage-00.train.aligned.bin",
        "stage-01.validation.codec.bin",
        "train.codec.bin",
    ] {
        let root = scratch("tamper")?;
        let pack = fixture(&root)?;
        let mut bytes = std::fs::read(pack.dir.join(file))?;
        bytes[0] ^= 1;
        std::fs::write(pack.dir.join(file), bytes)?;
        assert!(
            pack::BytePack::load(&pack.dir).is_err(),
            "unchecked hash for {file}"
        );
        reseal(&pack, file)?;
        assert!(
            pack::BytePack::load(&pack.dir).is_err(),
            "unchecked semantics for {file}"
        );
        std::fs::remove_dir_all(root)?;
    }
    Ok(())
}

#[test]
fn history_evicts_complete_turns_and_preserves_the_new_question() -> Result<()> {
    let history = vec![
        Turn {
            question: "old 🦀".to_string(),
            answer: "answer 1".to_string(),
        },
        Turn {
            question: "recent".to_string(),
            answer: "answer 2".to_string(),
        },
    ];
    let question = "retain every premise: café?";
    let expected = pack::frame(question, &history[1..]);
    let (actual, dropped) = runtime::fit_history(question, &history, expected.len())?;
    assert_eq!(dropped, 1);
    assert_eq!(actual, expected);
    assert!(
        runtime::fit_history(question, &history, pack::frame(question, &[]).len() - 1).is_err()
    );
    for invalid in ["all,1", "all,0,1", "2,2,0", "1,all,0", ""] {
        assert!(pack::parse_stages(invalid).is_err(), "accepted {invalid}");
    }
    assert!(pack::rows(&record("train", 0), &pack::parse_stages("0")?[0], 1, 8).is_err());
    Ok(())
}

#[test]
fn generated_curriculum_contains_three_oracle_families_and_disjoint_groups() -> Result<()> {
    let root = scratch("curriculum")?;
    curriculum::generate(&CurriculumArgs {
        out: root.join("data"),
        train_puzzles: 4,
        validation_puzzles: 4,
        test_puzzles: 4,
        seed: 7,
        prompt_bytes: 1024,
        response_bytes: 32,
        train_hops: 2,
        test_hops: 4,
        distractors: 1,
        include_code: false,
    })?;
    let pack = pack::BytePack::load(&root.join("data/pack"))?;
    for split in ["train", "validation", "test"] {
        let records = pack.records(split)?;
        let families: std::collections::BTreeSet<_> = records
            .iter()
            .map(|record| record.family.as_str())
            .collect();
        assert_eq!(families.len(), 3);
        assert!(records
            .iter()
            .all(|record| !record.trace.is_empty() && !record.pairs.is_empty()));
    }
    std::fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn generated_curriculum_with_code_adds_verified_python_and_rust_pairs() -> Result<()> {
    let root = scratch("curriculum-code")?;
    curriculum::generate(&CurriculumArgs {
        out: root.join("data"),
        train_puzzles: 4,
        validation_puzzles: 4,
        test_puzzles: 4,
        seed: 7,
        prompt_bytes: 1024,
        response_bytes: 64,
        train_hops: 2,
        test_hops: 4,
        distractors: 1,
        include_code: true,
    })?;
    let pack = pack::BytePack::load(&root.join("data/pack"))?;
    for split in ["train", "validation", "test"] {
        let records = pack.records(split)?;
        let families: std::collections::BTreeSet<_> = records
            .iter()
            .map(|record| record.family.as_str())
            .collect();
        assert_eq!(families.len(), 4);
        assert!(families.contains("code"));
        let code_recs: Vec<_> = records
            .iter()
            .filter(|record| record.family == "code")
            .collect();
        assert!(code_recs
            .iter()
            .any(|record| record.prompt.starts_with("def compute(x):")));
        assert!(code_recs
            .iter()
            .any(|record| record.prompt.starts_with("fn compute(x: i64) -> i64 {")));
        assert!(code_recs
            .iter()
            .all(|record| !record.trace.is_empty() && !record.pairs.is_empty()));
    }
    std::fs::remove_dir_all(root)?;
    Ok(())
}

fn model_hash(root: &Path, relative: &serde_json::Value) -> Result<String> {
    let path = root.join(relative["path"].as_str().context("checkpoint path")?);
    let loaded = crate::ncm::generator::load_generator::<burn_ndarray::NdArray<f32>>(
        &path,
        &Default::default(),
    )?;
    Ok(crate::checkpoint::canonical_hash_hex(&loaded.model))
}

#[test]
fn importer_preserves_source_metadata_and_whole_holdout_groups() -> Result<()> {
    let row = serde_json::json!({"id":"publisher-row","group":"whole-problem","prompt":"Question café?","answer":"answer 🦀","field":"science","source":"publisher/train","source_id":"42","reviewed":true,"license":"CC-BY-4.0","trace":["given step"]});
    let converted = import_data::convert(row, "input-hash", "train")?;
    assert_eq!(converted.group, "whole-problem");
    assert_eq!(converted.family, "science");
    assert_eq!(converted.trace, ["given step"]);
    assert_eq!(converted.provenance["input_sha256"], "input-hash");
    assert_eq!(
        converted.provenance["metadata"]["source"],
        "publisher/train"
    );
    assert_eq!(converted.provenance["metadata"]["license"], "CC-BY-4.0");
    let plain = import_data::convert(
        serde_json::json!({"prompt":"ordinary question","answer":"answer"}),
        "source",
        "train",
    )?;
    assert!(plain.trace.is_empty());
    assert!(!plain.id.is_empty());
    assert!(import_data::convert(
        serde_json::json!({"prompt":"q","answer":123}),
        "source",
        "train"
    )
    .is_err());
    let root = scratch("import")?;
    let mut train = Vec::new();
    for group in 0..64 {
        for side in 0..2 {
            let mut item = record("import", group * 2 + side);
            item.group = format!("import-group-{group}");
            serde_json::to_writer(&mut train, &item)?;
            train.push(b'\n');
        }
    }
    std::fs::write(root.join("train.jsonl"), train)?;
    std::fs::write(
        root.join("validation.jsonl"),
        serde_json::to_vec(&record("validation", 0))?,
    )?;
    import_data::run(&ImportArgs {
        train: vec![root.join("train.jsonl")],
        validation: vec![root.join("validation.jsonl")],
        test: Vec::new(),
        out: root.join("imported"),
        prompt_bytes: 64,
        response_bytes: 8,
        trace_steps: "all,1,0".to_string(),
        test_fraction: 0.2,
        seed: 42,
    })?;
    let pack = pack::BytePack::load(&root.join("imported/pack"))?;
    let train = pack.records("train")?;
    let test = pack.records("test")?;
    assert_eq!(train.len() + test.len(), 128);
    for (records, held) in [(&train, false), (&test, true)] {
        let mut groups = BTreeMap::new();
        for item in records {
            assert_eq!(import_data::held_out(&item.group, 42, 0.2)?, held);
            *groups.entry(&item.group).or_insert(0usize) += 1;
        }
        assert!(groups.values().all(|count| *count == 2));
    }
    std::fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn native_curriculum_resumes_exactly_and_exports_without_source_files() -> Result<()> {
    type B = burn_ndarray::NdArray<f32>;
    let root = scratch("resume")?;
    let pack = fixture(&root)?;
    let recipe = Recipe {
        codec_steps: 2,
        codec_hidden: 8,
        codec_heads: 2,
        codec_batch: 2,
        model: crate::ncm::generator::NcmGeneratorConfig {
            hidden: 8,
            heads: 2,
            blocks: 1,
            mlp_ratio: 2,
            thinking_steps: 2,
            rope_geodesic: true,
            ..crate::ncm::generator::NcmGeneratorConfig::tiny()
        },
        stage_steps: vec![4, 4, 4],
        baseline_stage_steps: Some(vec![4, 4, 4]),
        train_baseline: true,
        batch_size: 2,
        warmup_steps: 0,
        validation_every: 2,
        validation_groups: 1,
        max_windows: 8,
        decoded_token_weight: 0.25,
        step_p95_budget: Some(1e-12),
        ..Recipe::default()
    };
    let config = root.join("recipe.json");
    std::fs::write(&config, serde_json::to_vec_pretty(&recipe)?)?;
    let device = Default::default();
    let full = root.join("full");
    let resumed = root.join("resumed");
    let mut args = TrainArgs {
        config: config.clone(),
        pack: pack.dir.clone(),
        out: full.clone(),
        stop_after: None,
        allow_debug_build: true,
    };
    train::run::<B>(&args, &device, &mut |_| {})?;
    args.out = resumed.clone();
    args.stop_after = Some(1);
    train::run::<B>(&args, &device, &mut |_| {})?;
    args.stop_after = Some(2);
    train::run::<B>(&args, &device, &mut |_| {})?;
    let paused: serde_json::Value =
        serde_json::from_slice(&std::fs::read(resumed.join("status.json"))?)?;
    assert_eq!(paused["phases"][0]["step"], 1);
    assert!(paused["phases"][0]["selected"].is_null());
    assert!(!resumed
        .join("reasoning/stage-00/validation-00000001.json")
        .exists());
    args.stop_after = None;
    train::run::<B>(&args, &device, &mut |_| {})?;
    let a: serde_json::Value = serde_json::from_slice(&std::fs::read(full.join("status.json"))?)?;
    let b: serde_json::Value =
        serde_json::from_slice(&std::fs::read(resumed.join("status.json"))?)?;
    assert_eq!(a["complete"], true);
    assert_eq!(b["complete"], true);
    assert_eq!(b["measurement_gaps"], false);
    assert_eq!(b["timing"]["timed_updates"], 24);
    assert_eq!(b["timing"]["step_p95_alert"], true);
    assert!(b["measurements"]
        .as_array()
        .context("measurements")?
        .iter()
        .all(|measurement| measurement["training_matmul_flops"]
            .as_f64()
            .is_some_and(|work| work > 0.0)));
    for key in ["selected", "baseline"] {
        assert_eq!(
            model_hash(&full, &a[key])?,
            model_hash(&resumed, &b[key])?,
            "{key}"
        );
    }
    let phases_a = a["phases"].as_array().context("phases a")?;
    let phases_b = b["phases"].as_array().context("phases b")?;
    assert_eq!(phases_a.len(), 6);
    for (a, b) in phases_a.iter().zip(phases_b) {
        assert_eq!(
            model_hash(&full, &a["last"])?,
            model_hash(&resumed, &b["last"])?
        );
    }
    let baseline = crate::ncm::generator::load_generator::<B>(
        &full.join(a["baseline"]["path"].as_str().context("baseline path")?),
        &device,
    )?;
    assert_eq!(baseline.spec.config.thinking_steps, 1);
    assert!(baseline.spec.config.adaptive.is_none());
    assert_eq!(
        a["qualification"]["passed"], false,
        "a few updates cannot qualify as learned reasoning"
    );
    let mut changed = recipe.clone();
    changed.peak_lr *= 0.5;
    std::fs::write(&config, serde_json::to_vec(&changed)?)?;
    assert!(train::run::<B>(&args, &device, &mut |_| {}).is_err());
    let bundle = root.join("bundle");
    train::run_export::<B>(
        &ExportArgs {
            model: full.clone(),
            out: bundle.clone(),
            baseline: false,
        },
        &device,
    )?;
    let (codec, generator) = train::model_paths(&bundle)?;
    for path in [&codec, &generator] {
        let state = crate::checkpoint::TrainState::for_model(path)?.context("export state")?;
        assert!(state.optimizer.is_none() && state.ema.is_none() && state.head.is_none());
        // The export's state directory carries only its metadata file:
        // weights live beside it, and no optimizer/EMA/head records are
        // written for an inference-only export.
        let entries: Vec<String> = std::fs::read_dir(crate::checkpoint::TrainState::dir_for(path))?
            .map(|entry| entry.map(|entry| entry.file_name().to_string_lossy().into_owned()))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        assert_eq!(
            entries,
            vec!["state.json".to_string()],
            "export carries only weights and native metadata"
        );
    }
    let before = Session::<B>::load(&codec, &generator, &device)?.answer(
        "held-out question",
        &[],
        2,
        None,
        42,
    )?;
    let limited = runtime::evaluate(
        &Session::<B>::load(&codec, &generator, &device)?,
        &pack,
        "validation",
        &pack.manifest.stages[0],
        (1, None, 42),
        None,
    )?;
    assert_eq!(limited.reference_over_budget, 4);
    assert_eq!(limited.scores.exact, 0);
    std::fs::rename(&full, root.join("hidden-full"))?;
    std::fs::rename(&pack.dir, root.join("hidden-pack"))?;
    std::fs::remove_dir_all(&resumed)?;
    let (codec, generator) = train::model_paths(&bundle)?;
    let after = Session::<B>::load(&codec, &generator, &device)?.answer(
        "held-out question",
        &[],
        2,
        None,
        42,
    )?;
    assert_eq!(before.bytes, after.bytes);
    assert_eq!(before.terminated, after.terminated);
    std::fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn byte_contract_certificates_are_exact() -> anyhow::Result<()> {
    for certificate in certificate_checks()? {
        assert_eq!(certificate.residual, 0.0, "{}", certificate.name);
    }
    Ok(())
}

#[test]
fn stage_thinking_steps_validates_and_schedules_progressive_depth() -> anyhow::Result<()> {
    let root = scratch("stage-thinking-steps")?;
    let pack = fixture(&root)?;
    let mut recipe = train::Recipe {
        stage_steps: vec![10, 10, 20],
        stage_thinking_steps: Some(vec![1, 1, 2]),
        ..train::Recipe::default()
    };
    recipe.validate(&pack)?;
    // Bad length or zero depth must be refused.
    recipe.stage_thinking_steps = Some(vec![1, 2]);
    assert!(recipe.validate(&pack).is_err());
    recipe.stage_thinking_steps = Some(vec![0, 1, 2]);
    assert!(recipe.validate(&pack).is_err());
    std::fs::remove_dir_all(root)?;
    Ok(())
}
