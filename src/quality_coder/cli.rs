//! The `dblocks qcoder` command surface: dataset loading, prompt
//! rendering, synthetic fixtures, and patch evaluation over the
//! [`super::dataset`] adapters and the [`super::eval`] harness.
//!
//! This is the wiring that makes the module reachable: every public shape
//! it defines (`Task`, `Prompt`, `Patch`, `Example`, the three source
//! loaders, the harness) is exercised here against real files, with the
//! same error discipline as the rest of the CLI — a missing file, an
//! unknown prediction id, or an empty dataset is an error naming the path
//! or id, never a silent empty report. No model is loaded: predictions
//! come from a file (or from the gold targets, with `--gold`, which is the
//! harness self-check the unit tests exercise in-process).

use anyhow::{ensure, Context, Result};
use clap::Subcommand;
use serde::Deserialize;
use std::path::{Path, PathBuf};

use super::dataset::{self, Example, LoadReport, Source};
use super::eval::EvalHarness;
use super::{Patch, Task};

/// `dblocks qcoder`: the agentic code refiner's data and eval surface.
#[derive(Debug, Clone, Subcommand)]
pub enum QcAction {
    /// Load one source dataset (JSONL), apply its license/format filters,
    /// print the load report, and optionally write the normalized examples
    /// as a JSON array for `eval` / `render` to consume.
    Dataset {
        /// `code-reviewer`, `swe-bench`, or `code-feedback`.
        #[arg(long)]
        source: String,
        /// Source JSONL to load.
        #[arg(long)]
        input: PathBuf,
        /// Write the normalized examples here as JSON (default: report only).
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Render a prompt: from a `Task` JSON file, or from example `--index`
    /// of a normalized dataset written by `dataset --out` (with `--gold`,
    /// the example's gold patch diff instead of its prompt).
    Render {
        /// A `Task` JSON file to render.
        #[arg(long, conflicts_with = "dataset")]
        task: Option<PathBuf>,
        /// A normalized dataset (JSON array of examples).
        #[arg(long)]
        dataset: Option<PathBuf>,
        /// Which example to render (0-based).
        #[arg(long, default_value_t = 0)]
        index: usize,
        /// Print the gold patch diff of the indexed example.
        #[arg(long, requires = "dataset")]
        gold: bool,
    },
    /// Generate one synthetic example per built-in anti-pattern rule — the
    /// clean counterexample with the rule's example patched in as the
    /// defect — as a JSON array (stdout, or `--out`).
    Synthetic {
        /// Write the examples here as JSON (default: stdout).
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Score patches against a normalized dataset with the eval harness,
    /// one report per source. Predictions come from `--patches` (JSONL of
    /// `{"id": ..., "patch": {"diff": ..., "refusal_reason": ...}}`, matched
    /// by example id) or, with `--gold`, from the examples' own targets —
    /// the self-check that a perfect model scores perfectly.
    Eval {
        /// Normalized dataset (JSON array of examples).
        #[arg(long)]
        dataset: PathBuf,
        /// Prediction JSONL, one row per example id.
        #[arg(long, conflicts_with = "gold")]
        patches: Option<PathBuf>,
        /// Score the gold targets as the predictions.
        #[arg(long, default_value_t = false)]
        gold: bool,
        /// Print the full report and per-example rows as JSON.
        #[arg(long, default_value_t = false)]
        json: bool,
    },
}

/// Run one `qcoder` action, emitting human-readable lines through `emit`
/// (the CLI passes `println!`; tests collect).
pub fn run_cli(action: QcAction, emit: &mut dyn FnMut(String)) -> Result<()> {
    match action {
        QcAction::Dataset { source, input, out } => {
            let source = parse_source(&source)?;
            let (examples, report) = load_source(source, &input)?;
            emit(report.render(source));
            emit(format!(
                "{} example(s) loaded from {}",
                examples.len(),
                input.display()
            ));
            if let Some(out) = &out {
                write_examples(out, &examples)?;
                emit(format!(
                    "wrote {} example(s) to {}",
                    examples.len(),
                    out.display()
                ));
            }
            Ok(())
        }
        QcAction::Render {
            task,
            dataset,
            index,
            gold,
        } => {
            let text = match (&task, &dataset) {
                (Some(path), None) => {
                    let raw = std::fs::read_to_string(path)
                        .with_context(|| format!("read task {}", path.display()))?;
                    let task: Task = serde_json::from_str(&raw)
                        .with_context(|| format!("parse task {}", path.display()))?;
                    task.prompt().text
                }
                (None, Some(path)) => {
                    let examples = read_examples(path)?;
                    let example = examples.get(index).ok_or_else(|| {
                        anyhow::anyhow!(
                            "example index {index} is out of range for {} ({} example(s))",
                            path.display(),
                            examples.len()
                        )
                    })?;
                    if gold {
                        example.target.diff.clone()
                    } else {
                        example.prompt.text.clone()
                    }
                }
                (Some(_), Some(_)) => {
                    anyhow::bail!("--task and --dataset are mutually exclusive (clap should have caught this)");
                }
                (None, None) => {
                    anyhow::bail!("render needs one of --task <task.json> or --dataset <examples.json> --index <n>");
                }
            };
            emit(text);
            Ok(())
        }
        QcAction::Synthetic { out } => {
            let examples = synthetic_examples()?;
            ensure!(
                !examples.is_empty(),
                "the built-in rule catalog produced no synthetic examples"
            );
            match &out {
                Some(path) => {
                    write_examples(path, &examples)?;
                    emit(format!(
                        "wrote {} synthetic example(s) to {}",
                        examples.len(),
                        path.display()
                    ));
                }
                None => {
                    let text = serde_json::to_string_pretty(&examples)?;
                    emit(text);
                }
            }
            Ok(())
        }
        QcAction::Eval {
            dataset,
            patches,
            gold,
            json,
        } => eval(&dataset, patches.as_deref(), gold, json, emit),
    }
}

fn parse_source(source: &str) -> Result<Source> {
    match source {
        "code-reviewer" => Ok(Source::CodeReviewer),
        "swe-bench" => Ok(Source::SweBench),
        "code-feedback" => Ok(Source::CodeFeedback),
        other => anyhow::bail!(
            "unknown dataset source {other:?} (code-reviewer, swe-bench, code-feedback)"
        ),
    }
}

fn load_source(source: Source, input: &Path) -> Result<(Vec<Example>, LoadReport)> {
    match source {
        Source::CodeReviewer => dataset::load_code_reviewer(input),
        Source::SweBench => dataset::load_swe_bench(input),
        Source::CodeFeedback => dataset::load_code_feedback(input),
        Source::Synthetic => {
            anyhow::bail!("synthetic is generated, not loaded; use `dblocks qcoder synthetic`")
        }
    }
}

fn read_examples(path: &Path) -> Result<Vec<Example>> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("read dataset {}", path.display()))?;
    let examples: Vec<Example> =
        serde_json::from_str(&raw).with_context(|| format!("parse dataset {}", path.display()))?;
    ensure!(
        !examples.is_empty(),
        "dataset {} holds no examples; a report over nothing would read as a perfect score",
        path.display()
    );
    Ok(examples)
}

fn write_examples(path: &Path, examples: &[Example]) -> Result<()> {
    let text = serde_json::to_string_pretty(&examples)
        .with_context(|| format!("serialize examples for {}", path.display()))?;
    std::fs::write(path, format!("{text}\n")).with_context(|| format!("write {}", path.display()))
}

/// One row of a predictions JSONL file.
#[derive(Debug, Deserialize)]
struct PredictionRow {
    id: String,
    patch: Patch,
}

fn read_patches(path: &Path, examples: &[Example]) -> Result<Vec<Patch>> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("read patches {}", path.display()))?;
    let mut by_id: std::collections::HashMap<String, Patch> = std::collections::HashMap::new();
    for (line_no, line) in raw.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let row: PredictionRow = serde_json::from_str(line).with_context(|| {
            format!(
                "parse {} line {} (want {{\"id\": ..., \"patch\": ...}})",
                path.display(),
                line_no + 1
            )
        })?;
        ensure!(
            by_id.insert(row.id.clone(), row.patch).is_none(),
            "duplicate prediction for id {:?} in {} (line {})",
            row.id,
            path.display(),
            line_no + 1
        );
    }
    let mut aligned = Vec::with_capacity(examples.len());
    for example in examples {
        let patch = by_id.remove(&example.id).ok_or_else(|| {
            anyhow::anyhow!(
                "no prediction for example {:?} in {}; every example needs one (an empty patch is a scored prediction, a missing row is a wiring error)",
                example.id,
                path.display()
            )
        })?;
        aligned.push(patch);
    }
    ensure!(
        by_id.is_empty(),
        "{} prediction(s) in {} match no example id (first: {:?})",
        by_id.len(),
        path.display(),
        by_id.keys().next()
    );
    Ok(aligned)
}

/// One synthetic example per built-in rule that carries both an example and
/// a counterexample to build it from.
fn synthetic_examples() -> Result<Vec<Example>> {
    let set = crate::antipattern::RuleSet::builtin();
    let mut examples = Vec::new();
    for rule in &set.rules {
        let (Some(broken), Some(fixed)) = (rule.examples.first(), rule.counterexamples.first())
        else {
            continue;
        };
        examples.push(dataset::synthetic_example_from_rule(
            &rule.name,
            &rule.category,
            crate::codequality::Language::parse(&rule.language),
            broken,
            fixed,
        ));
    }
    Ok(examples)
}

fn eval(
    dataset_path: &Path,
    patches: Option<&Path>,
    gold: bool,
    json: bool,
    emit: &mut dyn FnMut(String),
) -> Result<()> {
    let examples = read_examples(dataset_path)?;
    let predictions: Vec<Patch> = if gold {
        examples.iter().map(|e| e.target.clone()).collect()
    } else {
        let path = patches.ok_or_else(|| {
            anyhow::anyhow!(
                "eval needs --patches <predictions.jsonl> or --gold (clap should have caught this)"
            )
        })?;
        read_patches(path, &examples)?
    };
    // Group by source in first-seen order; the harness scores one split
    // (one source) at a time.
    let mut groups: Vec<(Source, Vec<usize>)> = Vec::new();
    for (i, example) in examples.iter().enumerate() {
        match groups
            .iter_mut()
            .find(|(source, _)| *source == example.source)
        {
            Some((_, indices)) => indices.push(i),
            None => groups.push((example.source, vec![i])),
        }
    }
    let harness = EvalHarness::new()?;
    let mut reports = Vec::new();
    let mut rows = Vec::new();
    for (source, indices) in &groups {
        let split: Vec<Example> = indices.iter().map(|&i| examples[i].clone()).collect();
        let split_predictions: Vec<Patch> =
            indices.iter().map(|&i| predictions[i].clone()).collect();
        let (report, split_rows) = harness.score(*source, &split, &split_predictions);
        reports.push(report);
        rows.extend(split_rows);
    }
    if json {
        let value = serde_json::json!({"reports": reports, "rows": rows});
        emit(serde_json::to_string_pretty(&value)?);
    } else {
        for report in &reports {
            emit(report.render());
        }
        let below = reports.iter().filter(|r| !r.meets_v1_targets()).count();
        emit(format!(
            "{} example(s) over {} source(s); {} source report(s) below the v1 targets",
            examples.len(),
            reports.len(),
            below
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> Result<PathBuf> {
        let dir =
            std::env::temp_dir().join(format!("dblocks-qcoder-cli-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        Ok(dir)
    }

    fn collect(action: QcAction) -> Result<Vec<String>> {
        let mut lines = Vec::new();
        run_cli(action, &mut |line| lines.push(line))?;
        Ok(lines)
    }

    #[test]
    fn synthetic_then_gold_eval_round_trips() -> Result<()> {
        let dir = scratch("roundtrip")?;
        let dataset = dir.join("synthetic.json");
        let lines = collect(QcAction::Synthetic {
            out: Some(dataset.clone()),
        })?;
        assert!(
            lines.iter().any(|l| l.contains("synthetic example")),
            "{lines:?}"
        );
        let examples = read_examples(&dataset)?;
        assert!(!examples.is_empty());

        // The gold targets are the perfect model: every patch must apply.
        let mut out = Vec::new();
        run_cli(
            QcAction::Eval {
                dataset: dataset.clone(),
                patches: None,
                gold: true,
                json: false,
            },
            &mut |line| out.push(line),
        )?;
        let rendered = out.join("\n");
        assert!(
            rendered.contains("apply=1.000"),
            "gold must apply everywhere: {rendered}"
        );

        // Render by index, and refuse an out-of-range index by name.
        let shown = collect(QcAction::Render {
            task: None,
            dataset: Some(dataset.clone()),
            index: 0,
            gold: false,
        })?;
        assert!(
            shown.iter().any(|l| l.contains("You are a code refiner")),
            "{shown:?}"
        );
        assert!(
            collect(QcAction::Render {
                task: None,
                dataset: Some(dataset.clone()),
                index: examples.len(),
                gold: false,
            })
            .is_err(),
            "an out-of-range index must be refused"
        );
        Ok(())
    }

    #[test]
    fn eval_refuses_missing_and_unknown_prediction_ids() -> Result<()> {
        let dir = scratch("patches")?;
        let dataset = dir.join("synthetic.json");
        collect(QcAction::Synthetic {
            out: Some(dataset.clone()),
        })?;
        let examples = read_examples(&dataset)?;
        let first = &examples[0];

        let missing = dir.join("missing.jsonl");
        std::fs::write(
            &missing,
            "{\"id\": \"nope\", \"patch\": {\"diff\": \"\"}}\n",
        )?;
        let err = collect(QcAction::Eval {
            dataset: dataset.clone(),
            patches: Some(missing),
            gold: false,
            json: false,
        })
        .err()
        .ok_or_else(|| anyhow::anyhow!("a missing prediction must error"))?;
        assert!(
            format!("{err:#}").contains(&first.id),
            "the refusal names the example it cannot score: {err:#}"
        );

        // A complete predictions file (refusals everywhere) scores apply=0,
        // which is a result, not an error.
        let full = dir.join("full.jsonl");
        let rows: Vec<String> = examples
            .iter()
            .map(|e| {
                serde_json::json!({"id": e.id, "patch": {"diff": "", "refusal_reason": "probe"}})
                    .to_string()
            })
            .collect();
        std::fs::write(&full, rows.join("\n"))?;
        let out = collect(QcAction::Eval {
            dataset,
            patches: Some(full),
            gold: false,
            json: false,
        })?;
        assert!(
            out.iter().any(|l| l.contains("apply=0.000")),
            "refusals apply nowhere: {out:?}"
        );
        Ok(())
    }
}
