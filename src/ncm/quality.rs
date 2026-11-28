//! Compare paired concept-field experiments and export measured directions for
//! the alien finder. Code accuracy and CE are evaluated with one common
//! length weighting, regardless of the loss weighting used during training.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};

use crate::alien::{self, SpecialistVector};
use crate::ncm::generator::{GeneratorExtras, LevelEval, NcmTrainReport};

/// A replayable comparison of generator reports from one benchmark.
#[derive(Debug, Clone, clap::Args)]
pub struct QualityArgs {
    /// JSON manifest with ordered level lengths, baseline, arms and evidence.
    #[arg(long)]
    pub manifest: PathBuf,
    /// Save the complete paired comparison as JSON.
    #[arg(long)]
    pub out: Option<PathBuf>,
    /// Save the measured per-level and latent-state directions for alien rank.
    #[arg(long)]
    pub vectors: Option<PathBuf>,
    /// Export only the directions that improve both CE and accuracy.
    /// The coarse-level guard from the manifest also applies.
    #[arg(long)]
    pub quality_vectors: Option<PathBuf>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    baseline: String,
    level_lengths: Vec<usize>,
    arms: Vec<Arm>,
    #[serde(default)]
    gate: Option<QualityGate>,
    #[serde(default)]
    evidence: Vec<Evidence>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Arm {
    name: String,
    #[serde(default)]
    compare_to: Option<String>,
    reports: BTreeMap<u64, PathBuf>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Evidence {
    idea: String,
    testbed: String,
    result: String,
    report: PathBuf,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct QualityGate {
    min_ce_gain: f64,
    min_accuracy_gain: f64,
    max_coarse_ce_increase: f64,
    max_seed_ce_increase: f64,
}

impl QualityGate {
    fn validate(&self) -> Result<()> {
        ensure!(
            [
                self.min_ce_gain,
                self.min_accuracy_gain,
                self.max_coarse_ce_increase,
                self.max_seed_ce_increase,
            ]
            .iter()
            .all(|bound| bound.is_finite() && *bound >= 0.0)
                && self.min_accuracy_gain <= 1.0,
            "quality gate bounds must be finite and nonnegative, and accuracy is a fraction"
        );
        Ok(())
    }

    fn passes(&self, arm: &ArmQuality) -> bool {
        arm.mean_ce_gain >= self.min_ce_gain
            && arm.mean_accuracy_gain >= self.min_accuracy_gain
            && arm.mean_coarse_ce_increase <= self.max_coarse_ce_increase
            && arm
                .seeds
                .iter()
                .all(|seed| -seed.ce_gain <= self.max_seed_ce_increase)
    }
}

#[derive(Debug, Clone, Copy, Serialize)]
struct Quality {
    ce: f64,
    accuracy: f64,
    coarse_ce: f64,
}

impl Quality {
    fn measure(levels: &LevelEval, lengths: &[usize]) -> Self {
        let weighted = |values: &[f64]| {
            let total = lengths.iter().map(|&length| length as f64).sum::<f64>();
            lengths
                .iter()
                .zip(values)
                .map(|(&length, &value)| length as f64 * value)
                .sum::<f64>()
                / total
        };
        Self {
            ce: weighted(&levels.cross_entropy),
            accuracy: weighted(&levels.accuracy),
            coarse_ce: mean(levels.cross_entropy.iter().take(3).copied()),
        }
    }

    fn average(values: &[Self]) -> Self {
        Self {
            ce: mean(values.iter().map(|p| p.ce)),
            accuracy: mean(values.iter().map(|p| p.accuracy)),
            coarse_ce: mean(values.iter().map(|p| p.coarse_ce)),
        }
    }

    fn dominates(self, other: Self) -> bool {
        self.ce <= other.ce
            && self.accuracy >= other.accuracy
            && (self.ce < other.ce || self.accuracy > other.accuracy)
    }
}

fn mean(values: impl Iterator<Item = f64>) -> f64 {
    let (sum, count) = values.fold((0.0, 0), |(sum, count), value| (sum + value, count + 1));
    sum / count as f64
}

struct Run {
    end: LevelEval,
    drift: [f64; 3],
    steps: usize,
    quality: Quality,
    validation_id: Option<String>,
    codec_and_prompt: Option<CodecAndPrompt>,
}

#[derive(PartialEq, Eq)]
struct CodecAndPrompt {
    codec_id: String,
    prompt_len: usize,
    pad: usize,
}

fn read_run(path: &Path, seed: u64, lengths: &[usize]) -> Result<Run> {
    let raw = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    let report: NcmTrainReport =
        serde_json::from_str(&raw).with_context(|| format!("parse {}", path.display()))?;
    let end = report.val_end.context("no final validation")?;
    let hull = report.hull_end.context("no latent-state distances")?;
    ensure!(
        end.windows > 0
            && report.start_step == 0
            && report.steps_taken > 0
            && end.cross_entropy.len() == lengths.len()
            && end.accuracy.len() == lengths.len()
            && end.unigram_entropy.len() == lengths.len(),
        "invalid level count, window count or training span"
    );
    let [_, _, nearest, nearest_p90, _] = hull.to_nearest;
    let [_, _, mixture, _, _] = hull.to_mixture;
    let drift = [nearest, nearest_p90, mixture];
    ensure!(
        end.cross_entropy
            .iter()
            .chain(&end.unigram_entropy)
            .chain(&drift)
            .all(|x| x.is_finite() && *x >= 0.0)
            && end.accuracy.iter().all(|x| (0.0..=1.0).contains(x))
            && end.uniform_baseline.is_finite(),
        "non-finite or out-of-range validation measurement"
    );
    let steps = report
        .steps_taken
        .checked_add(report.steps_skipped)
        .context("invalid completed step count")?;
    let quality = Quality::measure(&end, lengths);
    ensure!(
        (quality.ce - end.weighted).abs() <= 1e-9,
        "reported cross-entropy disagrees with the manifest's level weights"
    );
    let mut codec_and_prompt = None;
    if let Some(checkpoint) = report.checkpoint.as_deref() {
        if let Some(state) = crate::checkpoint::TrainState::for_model(checkpoint)? {
            ensure!(
                state.kind == "ncm-generator" && state.seed == seed && state.step == steps,
                "checkpoint trainer, seed or step does not match the manifest and report"
            );
            let extras: GeneratorExtras = serde_json::from_value(state.extras)
                .context("parse the generator checkpoint's codec and configuration")?;
            ensure!(
                extras.spec.codec.lengths == lengths,
                "checkpoint levels do not match the manifest"
            );
            codec_and_prompt = Some(CodecAndPrompt {
                codec_id: extras.tokenizer_sha256,
                prompt_len: extras.spec.config.prompt_len,
                pad: extras.spec.config.pad_id,
            });
        }
    }
    Ok(Run {
        quality,
        end,
        drift,
        steps,
        validation_id: report.validation_id,
        codec_and_prompt,
    })
}

impl Run {
    fn same_benchmark(&self, other: &Self) -> bool {
        self.steps == other.steps
            && self.end.windows == other.end.windows
            && self.end.uniform_baseline == other.end.uniform_baseline
            && self.end.unigram_entropy == other.end.unigram_entropy
            && self
                .validation_id
                .as_ref()
                .zip(other.validation_id.as_ref())
                .is_none_or(|(id, other_id)| id == other_id)
            && self
                .codec_and_prompt
                .as_ref()
                .zip(other.codec_and_prompt.as_ref())
                .is_none_or(|(design, other_design)| design == other_design)
    }

    fn direction(&self, control: &Self) -> Vec<f64> {
        control
            .end
            .cross_entropy
            .iter()
            .zip(&self.end.cross_entropy)
            .map(|(before, after)| before - after)
            .chain(
                self.end
                    .accuracy
                    .iter()
                    .zip(&control.end.accuracy)
                    .map(|(after, before)| after - before),
            )
            .chain(
                control
                    .drift
                    .iter()
                    .zip(&self.drift)
                    .map(|(before, after)| before.ln_1p() - after.ln_1p()),
            )
            .collect()
    }
}

#[derive(Serialize)]
struct SeedQuality {
    seed: u64,
    quality: Quality,
    ce_gain: f64,
    accuracy_gain: f64,
    coarse_ce_increase: f64,
}

#[derive(Serialize)]
struct ArmQuality {
    name: String,
    compared_to: String,
    quality: Quality,
    mean_ce_gain: f64,
    mean_accuracy_gain: f64,
    mean_coarse_ce_increase: f64,
    gate_passed: Option<bool>,
    seeds: Vec<SeedQuality>,
}

#[derive(Serialize)]
struct Comparison {
    baseline: String,
    level_lengths: Vec<usize>,
    arms: Vec<ArmQuality>,
    frontier: Vec<String>,
    quality_anchors: Vec<String>,
    gate: Option<QualityGate>,
    evidence: Vec<Evidence>,
}

type RawArms = BTreeMap<String, BTreeMap<u64, Run>>;

fn load_arms(manifest: &Manifest, parent: &Path) -> Result<RawArms> {
    let mut runs = BTreeMap::new();
    let mut seen = BTreeSet::new();
    for arm in &manifest.arms {
        ensure!(
            !arm.name.trim().is_empty() && !arm.reports.is_empty(),
            "an arm needs a name and reports"
        );
        let mut seeds = BTreeMap::new();
        for (&seed, path) in &arm.reports {
            let path = parent.join(path);
            let identity = path
                .canonicalize()
                .with_context(|| format!("find {}", path.display()))?;
            ensure!(seen.insert(identity), "report {} is reused", path.display());
            let run = read_run(&path, seed, &manifest.level_lengths)
                .with_context(|| format!("arm {} seed {seed} in {}", arm.name, path.display()))?;
            seeds.insert(seed, run);
        }
        ensure!(
            runs.insert(arm.name.clone(), seeds).is_none(),
            "duplicate arm {}",
            arm.name
        );
    }
    Ok(runs)
}

fn summarize(
    arm: &Arm,
    baseline: &BTreeMap<u64, Run>,
    control_name: &str,
    control: &BTreeMap<u64, Run>,
    runs: &BTreeMap<u64, Run>,
    levels: usize,
) -> Result<(ArmQuality, SpecialistVector)> {
    ensure!(
        runs.keys().eq(baseline.keys()) && runs.keys().eq(control.keys()),
        "arm {} must have the same seeds as the benchmark and its paired control",
        arm.name
    );
    let mut seeds = Vec::with_capacity(runs.len());
    let mut direction = vec![0.0; 2 * levels + 3];
    let count = runs.len() as f64;
    for ((&seed, run), (benchmark, control)) in
        runs.iter().zip(baseline.values().zip(control.values()))
    {
        ensure!(
            run.same_benchmark(benchmark) && run.same_benchmark(control),
            "arm {} seed {seed} differs in training span or validation target signature",
            arm.name
        );
        seeds.push(SeedQuality {
            seed,
            quality: run.quality,
            ce_gain: control.quality.ce - run.quality.ce,
            accuracy_gain: run.quality.accuracy - control.quality.accuracy,
            coarse_ce_increase: run.quality.coarse_ce - control.quality.coarse_ce,
        });
        for (coord, value) in direction.iter_mut().zip(run.direction(control)) {
            *coord += value / count;
        }
    }
    let values: Vec<Quality> = seeds.iter().map(|seed| seed.quality).collect();
    let summary = ArmQuality {
        name: arm.name.clone(),
        compared_to: control_name.to_string(),
        quality: Quality::average(&values),
        mean_ce_gain: mean(seeds.iter().map(|s| s.ce_gain)),
        mean_accuracy_gain: mean(seeds.iter().map(|s| s.accuracy_gain)),
        mean_coarse_ce_increase: mean(seeds.iter().map(|s| s.coarse_ce_increase)),
        gate_passed: None,
        seeds,
    };
    let vector = SpecialistVector {
        name: arm.name.clone(),
        category: None,
        vector: direction,
        window_var: None,
        source: Some(format!(
            "paired with {control_name}; per-level CE and argmax accuracy gains; \
             latent drift reduction at nearest median, nearest p90 and mixture median"
        )),
    };
    Ok((summary, vector))
}

/// Give CE, accuracy and latent drift equal group scale for geometry. The
/// original units and paired results remain in the comparison.
fn scale_groups(vectors: &mut [SpecialistVector], levels: usize) {
    for group in [0..levels, levels..2 * levels, 2 * levels..2 * levels + 3] {
        let rms = mean(
            vectors
                .iter()
                .flat_map(|entry| entry.vector[group.clone()].iter().map(|x| x * x)),
        )
        .sqrt();
        if rms > 0.0 {
            for entry in vectors.iter_mut() {
                for value in &mut entry.vector[group.clone()] {
                    *value /= rms;
                }
            }
        }
    }
}

fn render(comparison: &Comparison) -> String {
    let mut text = String::new();
    for arm in &comparison.arms {
        let gate = match arm.gate_passed {
            Some(true) => "  pass",
            Some(false) => "  below quality targets",
            None => "",
        };
        text.push_str(&format!(
            "{:>22}  CE {:.5}  acc {:>6.2}%  coarse CE {:.5}  ({} paired seeds vs {}){gate}\n",
            arm.name,
            arm.quality.ce,
            100.0 * arm.quality.accuracy,
            arm.quality.coarse_ce,
            arm.seeds.len(),
            arm.compared_to,
        ));
    }
    text.push_str(&format!(
        "Pareto frontier (CE, accuracy)  {}\n",
        comparison.frontier.join(", ")
    ));
    text.push_str(&format!(
        "Quality anchors for latent search  {}\n",
        comparison.quality_anchors.join(", ")
    ));
    for record in &comparison.evidence {
        text.push_str(&format!(
            "{}  {}  {}  {}\n",
            record.idea,
            record.testbed,
            record.result,
            record.report.display()
        ));
    }
    text
}

/// Validate saved runs, compare them against paired controls and export
/// empirical directions for the same vector finder used by `alien rank`.
pub fn run(args: &QualityArgs) -> Result<String> {
    let text = std::fs::read_to_string(&args.manifest)
        .with_context(|| format!("read {}", args.manifest.display()))?;
    let manifest: Manifest = serde_json::from_str(&text)
        .with_context(|| format!("parse {}", args.manifest.display()))?;
    let levels = manifest.level_lengths.len();
    ensure!(
        levels > 0
            && manifest.level_lengths.iter().all(|&len| len > 0)
            && manifest
                .level_lengths
                .windows(2)
                .all(|w| matches!(w, [a, b] if a < b)),
        "level lengths must be positive and strictly increasing"
    );
    let parent = args.manifest.parent().unwrap_or_else(|| Path::new("."));
    if let Some(gate) = &manifest.gate {
        gate.validate()?;
    }
    let runs = load_arms(&manifest, parent)?;
    let baseline = runs
        .get(&manifest.baseline)
        .context("baseline is not an arm")?;
    let mut arms = Vec::with_capacity(runs.len());
    let mut vectors = Vec::with_capacity(runs.len());
    for arm in &manifest.arms {
        let control_name = arm.compare_to.as_deref().unwrap_or(&manifest.baseline);
        let control = runs
            .get(control_name)
            .with_context(|| format!("unknown control {control_name}"))?;
        let arm_runs = runs
            .get(&arm.name)
            .with_context(|| format!("missing arm {}", arm.name))?;
        let (mut summary, vector) =
            summarize(arm, baseline, control_name, control, arm_runs, levels)?;
        if arm.compare_to.is_some() {
            summary.gate_passed = manifest.gate.as_ref().map(|gate| gate.passes(&summary));
        }
        arms.push(summary);
        vectors.push(vector);
    }
    let frontier = arms
        .iter()
        .filter(|arm| {
            !arms
                .iter()
                .any(|other| other.quality.dominates(arm.quality))
        })
        .map(|arm| arm.name.clone())
        .collect();
    let coarse_allowance = manifest
        .gate
        .as_ref()
        .map_or(0.0, |gate| gate.max_coarse_ce_increase);
    let seed_allowance = manifest
        .gate
        .as_ref()
        .map_or(f64::INFINITY, |gate| gate.max_seed_ce_increase);
    let quality_anchors: Vec<String> = arms
        .iter()
        .filter(|arm| {
            arm.mean_ce_gain > 0.0
                && arm.mean_accuracy_gain > 0.0
                && arm.mean_coarse_ce_increase <= coarse_allowance
                && arm.seeds.iter().all(|seed| seed.ce_gain >= -seed_allowance)
        })
        .map(|arm| arm.name.clone())
        .collect();
    if let Some(path) = &args.quality_vectors {
        let mut selected: Vec<SpecialistVector> = vectors
            .iter()
            .filter(|vector| quality_anchors.contains(&vector.name))
            .cloned()
            .collect();
        ensure!(
            selected.len() >= 2,
            "fewer than two quality directions are available"
        );
        scale_groups(&mut selected, levels);
        alien::write_vectors(path, &selected)?;
    }
    let comparison = Comparison {
        baseline: manifest.baseline,
        level_lengths: manifest.level_lengths,
        arms,
        frontier,
        quality_anchors,
        gate: manifest.gate,
        evidence: manifest.evidence,
    };
    if let Some(path) = &args.out {
        crate::interop::write_atomic(path, &serde_json::to_vec_pretty(&comparison)?)?;
    }
    if let Some(path) = &args.vectors {
        scale_groups(&mut vectors, levels);
        alien::write_vectors(path, &vectors)?;
    }
    Ok(render(&comparison))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn score_uses_shared_length_weights_and_both_quality_axes() {
        let levels = LevelEval {
            cross_entropy: vec![3.0, 1.0],
            accuracy: vec![0.5, 0.25],
            weighted: 3.0,
            uniform_baseline: 5.0,
            unigram_entropy: vec![2.0, 1.0],
            windows: 64,
        };
        let measured = Quality::measure(&levels, &[2, 8]);
        assert!((measured.ce - 1.4).abs() < 1e-12);
        assert!((measured.accuracy - 0.3).abs() < 1e-12);
        let tradeoff = Quality {
            ce: 1.5,
            accuracy: 0.4,
            ..measured
        };
        assert!(!measured.dominates(tradeoff) && !tradeoff.dominates(measured));
        assert!(measured.dominates(Quality {
            accuracy: 0.2,
            ..measured
        }));
    }

    #[test]
    fn benchmark_checks_ordered_windows_and_accepts_legacy_reports() {
        let end = LevelEval {
            cross_entropy: vec![1.0],
            accuracy: vec![0.25],
            weighted: 1.0,
            uniform_baseline: 2.0,
            unigram_entropy: vec![1.0],
            windows: 64,
        };
        let run = Run {
            quality: Quality::measure(&end, &[2]),
            end: end.clone(),
            drift: [0.0; 3],
            steps: 100,
            validation_id: Some("same tokens in original order".to_string()),
            codec_and_prompt: None,
        };
        let mut other = Run {
            end,
            validation_id: Some("same tokens in reverse order".to_string()),
            codec_and_prompt: None,
            ..run
        };
        assert!(!run.same_benchmark(&other));
        other.validation_id = None;
        assert!(run.same_benchmark(&other));
    }
}
