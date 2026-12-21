//! Verified serving bundles and an atomic shadow release reference.
//!
//! Activation is explicit and compares the expected current generation.
//! Confirmation journals and case content stay with the evaluator.

use std::{
    fs,
    path::{Path, PathBuf},
};

use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::{
    benchmark::{lock, record_digest, BenchmarkPlan, GateDecision, ModelPin, ReadoutPin},
    read_json, write_json,
};
use crate::{
    checkpoint::file_sha256_hex,
    nina_eval::{self, EvaluationSet, InferenceStatus, RuntimeMatrix},
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConfirmationInputs {
    pub cases: PathBuf,
    pub plan: PathBuf,
    pub incumbent: PathBuf,
    pub challenger: PathBuf,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BundleInputs {
    pub weights: PathBuf,
    pub config: PathBuf,
    pub codec: Option<PathBuf>,
    pub readout: PathBuf,
    pub build_provenance: PathBuf,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StageRequest {
    pub confirmation: ConfirmationInputs,
    pub shadow_cases: PathBuf,
    pub shadow_matrix: PathBuf,
    pub staged_readout: ReadoutPin,
    pub assets: BundleInputs,
}

#[derive(Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    version: u32,
    incumbent_weights_sha256: String,
    model: ModelPin,
    serving: ReadoutPin,
    build_provenance_sha256: String,
    confirmation: Value,
    shadow: Value,
}

impl Manifest {
    fn artifacts(&self) -> Vec<(&'static str, &str)> {
        let mut assets = vec![
            ("weights.mpk", self.model.weights_sha256.as_str()),
            ("model-config.json", self.model.config_sha256.as_str()),
            ("readout", self.serving.binary_sha256.as_str()),
            (
                "build-provenance.json",
                self.build_provenance_sha256.as_str(),
            ),
        ];
        if let Some(codec) = &self.model.codec_sha256 {
            assets.push(("codec.mpk", codec));
        }
        assets
    }
}

fn check_hash(path: &Path, pin: &str) -> Result<()> {
    ensure!(
        file_sha256_hex(path)? == pin,
        "artifact {} differs from the frozen digest",
        path.display()
    );
    Ok(())
}

fn generation_dir(root: &Path, generation: &str) -> Result<PathBuf> {
    ensure!(
        nina_eval::valid_sha256(generation),
        "invalid generation SHA-256"
    );
    Ok(root.join("generations").join(generation))
}

fn verify(root: &Path, generation: &str) -> Result<Manifest> {
    let dir = generation_dir(root, generation)?;
    let manifest: Manifest = read_json(&dir.join("manifest.json"))?;
    ensure!(
        manifest.version == 1 && record_digest(&manifest)? == generation,
        "serving manifest does not match generation {generation}"
    );
    for (name, pin) in manifest.artifacts() {
        check_hash(&dir.join(name), pin)?;
    }
    Ok(manifest)
}

fn verify_shadow(
    plan: &BenchmarkPlan,
    staged: &ReadoutPin,
    set: &EvaluationSet,
    matrix: &RuntimeMatrix,
) -> Result<Value> {
    let spec = plan.spec();
    ensure!(
        staged.route != spec.readout.route
            && !staged.route.trim().is_empty()
            && !staged.backend.trim().is_empty()
            && !staged.precision.trim().is_empty()
            && nina_eval::valid_sha256(&staged.binary_sha256)
            && staged.prompt_sha256 == spec.readout.prompt_sha256
            && staged.decode_sha256 == spec.readout.decode_sha256
            && staged.fallback == spec.readout.fallback
            && staged.seed == spec.readout.seed
            && staged.threads == spec.readout.threads
            && staged.batch_rows == spec.readout.batch_rows
            && staged.case_timeout_ms == spec.readout.case_timeout_ms,
        "shadow runtime changes the fixed readout protocol"
    );
    let hash = set.sha256()?;
    for (run, checkpoint, route) in [
        (
            &matrix.incumbent_canonical,
            &spec.incumbent.weights_sha256,
            &spec.readout.route,
        ),
        (
            &matrix.challenger_canonical,
            &spec.challenger.weights_sha256,
            &spec.readout.route,
        ),
        (
            &matrix.incumbent_staged,
            &spec.incumbent.weights_sha256,
            &staged.route,
        ),
        (
            &matrix.challenger_staged,
            &spec.challenger.weights_sha256,
            &staged.route,
        ),
    ] {
        ensure!(
            &run.checkpoint_sha256 == checkpoint
                && &run.runtime == route
                && run.protocol_sha256.as_ref() == Some(&hash)
                && run.predictions.iter().all(|row| matches!(
                    row.status,
                    InferenceStatus::Completed | InferenceStatus::Abstained
                )),
            "shadow run changes the model, route, plan or completion contract"
        );
    }
    let report = nina_eval::score_runtime(set, matrix)?;
    for change in [
        &report.incumbent_runtime_change,
        &report.challenger_runtime_change,
    ] {
        ensure!(
            change.raw_equal == set.cases.len(),
            "shadow runtime changed outputs or omitted cases"
        );
    }
    Ok(
        json!({"case_set_sha256":hash,"matrix_sha256":record_digest(matrix)?,
        "cases_per_arm":set.cases.len(),"outputs_preserved":true}),
    )
}

/// Verify the independent decision and a crossed replay, then copy and verify
/// the serving assets. The generation is usable once its manifest is durable.
pub fn stage(root: &Path, input: &StageRequest, scorer: &str) -> Result<Value> {
    let confirmation = &input.confirmation;
    let plan: BenchmarkPlan = read_json(&confirmation.plan)?;
    let decision = plan.decide(
        &read_json(&confirmation.cases)?,
        [
            &read_json(&confirmation.incumbent)?,
            &read_json(&confirmation.challenger)?,
        ],
        scorer,
    )?;
    ensure!(
        decision.decision == GateDecision::Confirmed,
        "a confirmed challenger is required to stage a release"
    );
    let shadow = verify_shadow(
        &plan,
        &input.staged_readout,
        &read_json(&input.shadow_cases)?,
        &read_json(&input.shadow_matrix)?,
    )?;
    let spec = plan.spec();
    let assets = &input.assets;
    let manifest = Manifest {
        version: 1,
        incumbent_weights_sha256: spec.incumbent.weights_sha256.clone(),
        model: spec.challenger.clone(),
        serving: input.staged_readout.clone(),
        build_provenance_sha256: file_sha256_hex(&assets.build_provenance)?,
        confirmation: serde_json::to_value(decision)?,
        shadow,
    };
    let mut sources = vec![
        &assets.weights,
        &assets.config,
        &assets.readout,
        &assets.build_provenance,
    ];
    ensure!(
        manifest.model.codec_sha256.is_some() == assets.codec.is_some(),
        "codec asset and model pin differ"
    );
    sources.extend(assets.codec.iter());
    for ((_, digest), path) in manifest.artifacts().into_iter().zip(&sources) {
        check_hash(path, digest)?;
    }

    fs::create_dir_all(root)?;
    let guard = lock(&root.join("current.json"))?;
    let generation = record_digest(&manifest)?;
    let dir = generation_dir(root, &generation)?;
    let manifest_path = dir.join("manifest.json");
    if manifest_path.try_exists()? {
        verify(root, &generation)?;
        drop(guard);
        return Ok(json!({"generation_sha256":generation,"directory":dir}));
    }
    fs::create_dir_all(&dir)?;
    for ((name, digest), source) in manifest.artifacts().into_iter().zip(sources) {
        let pending = dir.join(format!(".{name}.pending"));
        fs::copy(source, &pending).with_context(|| format!("stage {name}"))?;
        fs::File::open(&pending)?.sync_all()?;
        check_hash(&pending, digest)?;
        fs::rename(&pending, dir.join(name))?;
    }
    fs::File::open(&dir)?.sync_all()?;
    fs::File::open(root.join("generations"))?.sync_all()?;
    write_json(&manifest_path, &manifest)?;
    verify(root, &generation)?;
    drop(guard);
    Ok(json!({"generation_sha256":generation,"directory":dir}))
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ActiveGeneration {
    pub generation_sha256: String,
    pub previous_generation_sha256: Option<String>,
}

fn current(path: &Path) -> Result<Option<ActiveGeneration>> {
    if path.try_exists()? {
        Ok(Some(read_json(path)?))
    } else {
        Ok(None)
    }
}

/// Verify the current reference and its retained rollback bundle.
pub fn status(root: &Path) -> Result<Option<ActiveGeneration>> {
    let current = current(&root.join("current.json"))?;
    if let Some(active) = &current {
        verify(root, &active.generation_sha256)?;
        if let Some(previous) = &active.previous_generation_sha256 {
            verify(root, previous)?;
        }
    }
    Ok(current)
}

/// Compare-and-swap a verified local serving reference.
pub fn activate(root: &Path, generation: &str, expected: Option<&str>) -> Result<ActiveGeneration> {
    let pointer = root.join("current.json");
    let guard = lock(&pointer)?;
    let existing = current(&pointer)?;
    let live = existing
        .as_ref()
        .map(|active| active.generation_sha256.as_str());
    let candidate = verify(root, generation)?;
    if let Some(active) = existing.as_ref().filter(|active| {
        active.generation_sha256 == generation
            && active.previous_generation_sha256.as_deref() == expected
    }) {
        drop(guard);
        return Ok(ActiveGeneration {
            generation_sha256: active.generation_sha256.clone(),
            previous_generation_sha256: active.previous_generation_sha256.clone(),
        });
    }
    ensure!(
        live == expected && live != Some(generation),
        "serving reference differs from the expected incumbent"
    );
    if let Some(live) = live {
        let incumbent = verify(root, live)?;
        ensure!(
            incumbent.model.weights_sha256 == candidate.incumbent_weights_sha256,
            "the bundle was evaluated against a different incumbent"
        );
    }
    let next = ActiveGeneration {
        generation_sha256: generation.to_owned(),
        previous_generation_sha256: live.map(str::to_owned),
    };
    write_json(&pointer, &next)?;
    drop(guard);
    Ok(next)
}

/// Restore the last verified generation with one atomic reference write.
pub fn rollback(root: &Path, expected: &str) -> Result<ActiveGeneration> {
    let pointer = root.join("current.json");
    let guard = lock(&pointer)?;
    let active = current(&pointer)?.context("no staged serving reference exists")?;
    ensure!(
        active.generation_sha256 == expected,
        "serving reference changed before rollback"
    );
    let previous = active
        .previous_generation_sha256
        .context("no rollback generation is recorded")?;
    verify(root, &previous)?;
    let next = ActiveGeneration {
        generation_sha256: previous,
        previous_generation_sha256: None,
    };
    write_json(&pointer, &next)?;
    drop(guard);
    Ok(next)
}
