//! Tests of the layered expert-module format.

use super::*;

use burn_autodiff::Autodiff;
use burn_ndarray::NdArray;
use burn_optim::{AdamWConfig, Optimizer};

type Cpu = NdArray<f32>;
type Train = Autodiff<Cpu>;

fn scratch(name: &str) -> Result<PathBuf> {
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let unique = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "unifur-modules-{name}-{}-{unique}",
        std::process::id()
    ));
    if dir.exists() {
        fs::remove_dir_all(&dir)?;
    }
    Ok(dir)
}

/// Two coding boxes and one cybersecurity box, small enough for a debug test.
fn tiny_config() -> StudentConfig {
    StudentConfig {
        hidden_size: 32,
        num_layers: 4,
        num_heads: 4,
        num_kv_heads: 2,
        context: 32,
        intermediate_size: 16,
        cond_hidden_size: 8,
        frequency_embedding_size: 8,
        experts_per_box: 2,
        geom_slots: 4,
        geom_dim: 8,
        geom_refine_steps: 2,
        geom_cond_hidden: 8,
        geom_frequency: 8,
        ncm_concept_codes: 4,
        coding_boxes: vec!["rust".into(), "python".into()],
        cybersecurity_boxes: vec!["hardening".into()],
        ..StudentConfig::default()
    }
}

fn student<B: Backend<FloatElem = f32>>(config: &StudentConfig) -> Result<GeometricStudent<B>> {
    let device = Default::default();
    let model = GeometricStudent::<B>::new(config, &device)?;
    crate::tensor_ext::force_initialization(&model);
    Ok(model)
}

fn module(text: &str) -> Result<ModuleId> {
    ModuleId::parse(text)
}

#[test]
fn test_module_ids_follow_the_contract() -> Result<()> {
    assert_eq!(module("coding/js_ts")?.key, "jsts");
    assert_eq!(module("coding:rust")?.box_id(), "coding:rust");
    assert_eq!(module("coding/assembly_x86_64")?.domain_index(), Some(18));
    let hardening = module("cybersecurity/hardening")?;
    assert_eq!(hardening.rel_dir(), "experts/cybersecurity/hardening");
    assert_eq!(hardening.domain_index(), Some(1));
    assert!(module("cybersecurity/not_a_field").is_err());
    assert!(module("coding/cobol").is_err());
    assert!(module("rust").is_err());
    assert!(module("biology/cells").is_err());
    let all = contract_modules();
    assert_eq!(all.len(), 41);
    assert_eq!(
        all.iter().filter(|m| m.group == "coding").count(),
        23,
        "23 languages"
    );
    let unique: BTreeSet<&ModuleId> = all.iter().collect();
    assert_eq!(unique.len(), 41);
    Ok(())
}

#[test]
fn test_export_import_round_trip_is_bit_exact() -> Result<()> {
    let dir = scratch("roundtrip")?;
    let config = tiny_config();
    let model = student::<Cpu>(&config)?;
    let manifest = export_student(&model, &dir, serde_json::json!({"test": true}))?;

    // The index: format, base digest, sorted files, three domains.
    assert_eq!(manifest.format_version, FORMAT_VERSION);
    assert_eq!(manifest.layout, config.box_ids());
    let paths: Vec<&str> = manifest.files.iter().map(|f| f.path.as_str()).collect();
    let mut sorted = paths.clone();
    sorted.sort_unstable();
    assert_eq!(paths, sorted, "files are sorted");
    for expected in [
        "base/embed.safetensors",
        "base/head.safetensors",
        "base/layer-000.safetensors",
        "base/layer-003.safetensors",
        "base/norm.safetensors",
        "experts/coding/python/layer-001.safetensors",
        "experts/coding/python/layer-003.safetensors",
        "experts/coding/python/probe.safetensors",
        "experts/cybersecurity/hardening/layer-001.safetensors",
    ] {
        assert!(
            paths.contains(&expected),
            "{expected} missing from {paths:?}"
        );
    }
    let domains: Vec<String> = manifest
        .domains
        .iter()
        .map(|d| d.module.to_string())
        .collect();
    assert_eq!(
        domains,
        ["coding/rust", "coding/python", "cybersecurity/hardening"]
    );
    assert!(manifest
        .domains
        .iter()
        .all(|d| d.trained_against_base == manifest.base_digest));
    let layer3 = manifest
        .files
        .iter()
        .find(|f| f.path == "experts/coding/rust/layer-003.safetensors")
        .context("rust layer 3")?;
    assert_eq!(layer3.layer, Some(3));
    assert!(layer3
        .tensors
        .iter()
        .any(|t| t.name == "model.layers.3.mlp.box_router.weight" && t.slice == SliceKind::Column));
    assert!(layer3
        .tensors
        .iter()
        .any(|t| t.param_path == "trunk.layers.3.mlp.Hierarchical.boxes.{box}.1.fc_out.weight"));

    // Import restores every parameter bit for bit.
    let store = ModuleStore::open(&dir)?;
    let problems = store.verify()?;
    assert!(problems.is_empty(), "{problems:?}");
    let device = Default::default();
    let (imported, imported_config) = store.import::<Cpu>(&device)?;
    assert_eq!(imported_config, config);
    assert_eq!(
        crate::experiment::run::parameter_digest(&imported),
        crate::experiment::run::parameter_digest(&model)
    );
    let tokens = cert_tokens::<Cpu>(&device);
    assert_eq!(
        logits(&imported, tokens.clone())?,
        logits(&model, tokens)?,
        "logits are bit-identical"
    );
    // Exporting the import again writes the same bytes.
    let again = scratch("roundtrip-again")?;
    let second = export_student(&imported, &again, serde_json::json!({"test": true}))?;
    assert_eq!(second.files, manifest.files);
    fs::remove_dir_all(&dir)?;
    fs::remove_dir_all(&again)?;
    Ok(())
}

#[test]
fn test_files_are_plain_peregrine_readable_safetensors() -> Result<()> {
    let dir = scratch("format")?;
    let model = student::<Cpu>(&tiny_config())?;
    let manifest = export_student(&model, &dir, serde_json::Value::Null)?;
    for file in &manifest.files {
        let bytes = fs::read(dir.join(&file.path))?;
        let len_bytes: [u8; 8] = bytes.get(..8).context("8-byte header length")?.try_into()?;
        let header_len = usize::try_from(u64::from_le_bytes(len_bytes))?;
        assert_eq!(header_len % 8, 0, "{} header is 8-aligned", file.path);
        let header: serde_json::Map<String, serde_json::Value> =
            serde_json::from_slice(bytes.get(8..8 + header_len).context("header")?)?;
        let data_len = bytes.len() - 8 - header_len;
        let mut covered = 0usize;
        for (name, entry) in &header {
            if name == "__metadata__" {
                assert_eq!(entry["format"], SAFETENSORS_FORMAT_TAG);
                continue;
            }
            // Exactly the keys Peregrine requires, with a dtype it accepts.
            assert_eq!(entry["dtype"], "F32");
            let shape: Vec<usize> = serde_json::from_value(entry["shape"].clone())?;
            let offsets: Vec<usize> = serde_json::from_value(entry["data_offsets"].clone())?;
            assert_eq!(offsets.len(), 2);
            let numel: usize = shape.iter().product();
            assert_eq!(offsets[1] - offsets[0], numel * 4, "{name}");
            assert!(offsets[1] <= data_len);
            covered += offsets[1] - offsets[0];
        }
        assert_eq!(covered, data_len, "{} tensors tile the data", file.path);
        // The strict reader agrees.
        let index = crate::import::open_index(&dir.join(&file.path))?;
        assert_eq!(index.len(), file.tensors.len());
    }
    fs::remove_dir_all(&dir)?;
    Ok(())
}

#[test]
fn test_compose_subsets_disable_absent_experts_exactly() -> Result<()> {
    let dir = scratch("compose")?;
    let config = tiny_config();
    let model = student::<Cpu>(&config)?;
    export_student(&model, &dir, serde_json::Value::Null)?;
    let store = ModuleStore::open(&dir)?;
    let device = Default::default();
    let tokens = cert_tokens::<Cpu>(&device);

    let python = module("coding/python")?;
    let mut off = config.clone();
    off.disabled_boxes = vec![python.box_id()];
    let reference = logits(
        &copy_weights(&model, GeometricStudent::<Cpu>::new(&off, &device)?)?,
        tokens.clone(),
    )?;
    let kept = vec![module("coding/rust")?, module("cybersecurity/hardening")?];
    let full = ComposeRequest {
        modules: kept.clone(),
        grow: None,
        layout: LayoutPolicy::Full,
    };
    let (composed, composed_config) = store.compose::<Cpu>(&full, &device)?;
    assert_eq!(composed_config.disabled_boxes, vec!["coding:python"]);
    assert_eq!(composed_config.box_ids(), config.box_ids());
    assert!(composed.probe_router().has_box_mask());
    assert_eq!(composed.probe_router().box_enabled(), [true, false, true]);
    assert_eq!(logits(&composed, tokens.clone())?, reference);

    let minimal = ComposeRequest {
        modules: kept,
        grow: None,
        layout: LayoutPolicy::Minimal,
    };
    let (small, small_config) = store.compose::<Cpu>(&minimal, &device)?;
    assert!(small_config.disabled_boxes.is_empty());
    assert_eq!(
        small_config.box_ids(),
        ["coding:rust", "cybersecurity:hardening"]
    );
    assert!(!small.probe_router().has_box_mask());
    assert_eq!(logits(&small, tokens.clone())?, reference);

    // One cybersecurity expert alone: a layout with no coding box.
    let (alone, alone_config) = store.compose::<Cpu>(
        &ComposeRequest {
            modules: vec![module("cybersecurity/hardening")?],
            grow: None,
            layout: LayoutPolicy::Minimal,
        },
        &device,
    )?;
    assert!(alone_config.coding_boxes.is_empty());
    let routing = alone.forward(tokens.clone())?.routing;
    assert!(routing.top_language.is_empty());
    assert!(routing.top_box.iter().all(|&b| b == 0));

    // Exporting a composition writes only its present experts, with the
    // same tensors.
    let split = split_student(&composed)?;
    let original = split_student(&model)?;
    assert_eq!(split.experts.len(), 2);
    assert_eq!(split.base_digest(), original.base_digest());
    for (id, digest) in split.digests().experts {
        assert_eq!(original.module_digest(&id), Some(digest), "{id}");
    }
    assert!(store
        .compose::<Cpu>(
            &ComposeRequest {
                modules: Vec::new(),
                grow: None,
                layout: LayoutPolicy::Full,
            },
            &device,
        )
        .is_err());
    fs::remove_dir_all(&dir)?;
    Ok(())
}

#[test]
fn test_an_expert_of_another_base_is_refused() -> Result<()> {
    let first = scratch("base-a")?;
    let second = scratch("base-b")?;
    let config = tiny_config();
    export_student(&student::<Cpu>(&config)?, &first, serde_json::Value::Null)?;
    export_student(&student::<Cpu>(&config)?, &second, serde_json::Value::Null)?;
    // Move base B's python expert into store A.
    let python = module("coding/python")?;
    fs::remove_dir_all(first.join(python.rel_dir()))?;
    fs::rename(second.join(python.rel_dir()), first.join(python.rel_dir()))?;
    let store = ModuleStore::open(&first)?;
    let device = Default::default();
    let err = store
        .compose::<Cpu>(
            &ComposeRequest {
                modules: vec![python.clone()],
                grow: None,
                layout: LayoutPolicy::Full,
            },
            &device,
        )
        .err()
        .context("a foreign expert must be refused")?;
    assert!(
        format!("{err:#}").contains("refusing coding/python"),
        "{err:#}"
    );
    let problems = store.verify()?;
    assert!(
        problems.iter().any(|p| p.contains("trained against base")),
        "{problems:?}"
    );
    // The rest still composes.
    store.compose::<Cpu>(
        &ComposeRequest {
            modules: vec![module("coding/rust")?],
            grow: None,
            layout: LayoutPolicy::Full,
        },
        &device,
    )?;
    // Exporting a different base over a store is refused too.
    let err = export_student(&student::<Cpu>(&config)?, &first, serde_json::Value::Null)
        .err()
        .context("a second base must be refused")?;
    assert!(format!("{err:#}").contains("refusing to export base"));
    fs::remove_dir_all(&first)?;
    fs::remove_dir_all(&second)?;
    Ok(())
}

#[test]
fn test_a_tampered_file_is_reported_and_refused() -> Result<()> {
    let dir = scratch("tamper")?;
    export_student(
        &student::<Cpu>(&tiny_config())?,
        &dir,
        serde_json::Value::Null,
    )?;
    let target = dir.join("experts/coding/rust/layer-001.safetensors");
    let mut bytes = fs::read(&target)?;
    let last = bytes.len() - 1;
    bytes[last] ^= 0x01;
    fs::write(&target, bytes)?;
    let store = ModuleStore::open(&dir)?;
    let problems = store.verify()?;
    assert!(
        problems.iter().any(|p| p.contains("sha256")),
        "{problems:?}"
    );
    let device = Default::default();
    assert!(store.import::<Cpu>(&device).is_err());
    fs::remove_dir_all(&dir)?;
    Ok(())
}

/// One AdamW step under the expert plan. AdamW's decoupled weight decay
/// touches every entry of every tensor it gets a gradient for, so the other
/// experts' box-router columns survive only through the gradient mask and
/// the restore.
#[test]
fn test_expert_training_moves_only_its_own_module() -> Result<()> {
    let config = tiny_config();
    let device = Default::default();
    <Train as Backend>::seed(&device, 7);
    let model = student::<Train>(&config)?;
    let before = module_digests(&model)?;
    let target = module("coding/python")?;
    let plan = ExpertTrainingPlan::new(&model, &target)?;
    assert_eq!(plan.box_index, 1);
    let trainable = plan.trainable();
    let model = trainable.freeze(model);
    let mut optimizer = AdamWConfig::new()
        .with_weight_decay(0.1)
        .init::<Train, GeometricStudent<Train>>();
    let tokens = cert_tokens::<Train>(&device);
    let [b, n] = tokens.dims();
    let mask = Tensor::<Train, 2>::ones([b, n], &device);
    let target_box = config
        .box_target(Some(CodeLanguage::Python), None)
        .context("python box")?;
    let step = model.specialist_step_boxes(tokens, mask, &[Some(target_box)], 0.1)?;
    let mut grads = trainable.gradients::<Train, _>(&mut step.loss.backward(), &model);
    plan.mask_gradients::<Train>(&mut grads);
    let frozen = plan.snapshot(&model)?;
    let model = optimizer.step(1e-2, model, grads);
    let model = plan.restore_frozen(model, &frozen)?;
    let after = module_digests(&model)?;
    assert_eq!(after.base, before.base, "the base is bit-identical");
    for (id, digest) in &before.experts {
        if *id == target {
            assert_ne!(after.experts.get(id), Some(digest), "{id} trained");
        } else {
            assert_eq!(after.experts.get(id), Some(digest), "{id} is bit-identical");
        }
    }
    Ok(())
}

#[test]
fn test_grow_train_and_export_one_expert() -> Result<()> {
    let dir = scratch("grow")?;
    let config = tiny_config();
    export_student(&student::<Cpu>(&config)?, &dir, serde_json::Value::Null)?;
    let store = ModuleStore::open(&dir)?;
    let before = store.manifest();
    let ruby = module("coding/ruby")?;
    let request = ComposeRequest {
        modules: Vec::new(),
        grow: Some(ruby.clone()),
        layout: LayoutPolicy::Minimal,
    };
    let device = Default::default();
    let (grown, grown_config) = store.compose::<Cpu>(&request, &device)?;
    assert_eq!(grown_config.box_ids(), ["coding:ruby"]);
    let split = split_student(&grown)?;
    assert_eq!(split.base_digest(), store.base.base_digest);
    let columns_zero = split
        .experts
        .get(&ruby)
        .context("ruby module")?
        .iter()
        .flat_map(|f| f.tensors.iter())
        .filter(|t| t.slice == SliceKind::Column)
        .all(|t| t.data.iter().all(|v| *v == 0.0));
    assert!(columns_zero, "a grown box starts with zero router columns");
    let part = export_expert(
        &grown,
        &ruby,
        &dir,
        &store.base.base_digest,
        serde_json::json!({"grown": true}),
    )?;
    assert_eq!(part.trained_against_base, store.base.base_digest);
    assert!(dir.join("experts/coding/ruby/expert.json").is_file());
    let after = ModuleStore::open(&dir)?;
    // Every earlier file is untouched; only ruby's appeared.
    let now = after.manifest();
    for file in &before.files {
        let kept = now
            .files
            .iter()
            .find(|f| f.path == file.path)
            .context("file kept")?;
        assert_eq!(kept, file);
    }
    assert_eq!(after.experts.len(), 4);
    // The manifest is stale until reindexed.
    assert!(after.verify()?.iter().any(|p| p.contains("stale")));
    after.write_manifest()?;
    let problems = after.verify()?;
    assert!(problems.is_empty(), "{problems:?}");
    // The new expert composes with the others, after the base's boxes.
    let (_, composed_config) = after.import::<Cpu>(&device)?;
    assert_eq!(composed_config.coding_boxes, ["rust", "python", "ruby"]);
    // A model whose base moved cannot export against the store.
    let other = student::<Cpu>(&config)?;
    assert!(export_expert(
        &other,
        &module("coding/rust")?,
        &dir,
        &store.base.base_digest,
        serde_json::Value::Null
    )
    .is_err());
    fs::remove_dir_all(&dir)?;
    Ok(())
}

#[test]
fn test_sizing_matches_the_split() -> Result<()> {
    let config = tiny_config();
    let sizing = sizing(&config)?;
    let model = student::<Cpu>(&config)?;
    let split = split_student(&model)?;
    let base: usize = split
        .base
        .iter()
        .flat_map(|f| f.tensors.iter())
        .map(|t| t.data.len())
        .sum();
    assert_eq!(sizing.base_parameters, base);
    for files in split.experts.values() {
        let n: usize = files
            .iter()
            .flat_map(|f| f.tensors.iter())
            .map(|t| t.data.len())
            .sum();
        assert_eq!(n, sizing.expert_parameters);
    }
    assert_eq!(sizing.mosme_layers, 2);
    // h*i + i + i*h + h per micro expert.
    assert_eq!(sizing.micro_expert_parameters, 32 * 16 + 16 + 16 * 32 + 32);
    let total = model.num_params();
    assert_eq!(total, base + 3 * sizing.expert_parameters);
    Ok(())
}

#[test]
fn test_module_certificates_hold() -> Result<()> {
    for (name, _, residual) in certificates()? {
        assert!(residual == 0.0, "{name}: residual {residual}");
    }
    Ok(())
}

/// The one canonical contract-key mapping, end to end: every contract domain
/// maps to a box this build can configure, back to its contract key, and the
/// rows the pipeline packs for it (`specialist::pack`) supervise that box.
#[test]
fn test_contract_keys_map_to_boxes_and_pack_rows_supervise_them() -> Result<()> {
    let all = contract_modules();
    let coding: Vec<String> = all
        .iter()
        .filter(|m| m.group == "coding")
        .map(|m| m.key.clone())
        .collect();
    let cyber: Vec<String> = all
        .iter()
        .filter(|m| m.group == CYBERSECURITY_BOX)
        .map(|m| m.key.clone())
        .collect();
    // Every domain at once is a valid config with 41 boxes.
    let config = StudentConfig {
        coding_boxes: coding,
        cybersecurity_boxes: cyber,
        ..tiny_config()
    };
    config.validate()?;
    assert_eq!(config.mosme_spec()?.boxes.len(), 41);
    let mut contract_keys = BTreeSet::new();
    for module in &all {
        let key = module.contract_key();
        assert!(contract_keys.insert(module.contract_domain()));
        assert_eq!(&ModuleId::from_contract(&module.group, &key)?, module);
        // `--train-expert` takes the contract spelling and the box name.
        assert_eq!(&ModuleId::parse(&module.contract_domain())?, module);
        assert_eq!(&ModuleId::parse(&module.box_id())?, module);
        let box_index = config.box_index(&module.box_id()).context("box")?;
        let target = if module.group == "coding" {
            // The pack's `language` value for this contract key.
            let language = crate::specialist::pack::trainer_language(&key);
            config.box_target(Some(CodeLanguage::parse(&language)?), None)
        } else {
            // The pack's `field` value is the contract key itself.
            config.box_target(None, Some(&key))
        };
        assert_eq!(
            target.map(crate::student::BoxTarget::box_index),
            Some(box_index),
            "{module}"
        );
    }
    assert_eq!(module("coding/js_ts")?.contract_key(), "js_ts");
    assert_eq!(module("coding/jsts")?.contract_domain(), "coding/js_ts");
    assert_eq!(
        ModuleId::from_contract("coding", "assembly_x86_64")?.box_id(),
        "coding:assembly_x86_64"
    );
    assert_eq!(
        ModuleId::from_contract("cybersecurity", "secure_code_review")?.rel_dir(),
        "experts/cybersecurity/secure_code_review"
    );
    assert!(ModuleId::from_contract("coding", "jsts").is_err(), "strict");
    assert!(ModuleId::from_contract("coding", "bash").is_err(), "strict");
    Ok(())
}
