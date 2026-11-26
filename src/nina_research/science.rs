//! Matched CPU trial of direct publisher answer text and answer letters.

use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
    time::Instant,
};

use anyhow::{ensure, Context, Result};
use burn::tensor::backend::Backend;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::{
    arithmetic_model, create_run_directory, read_jsonl, run_predictions,
    validation::{stem, ScienceRow},
    write_json, Cpu, SEEDS,
};
use crate::{
    checkpoint::{self, file_sha256_hex, TrainState},
    corpus::{mask_path, TokenCorpus},
    lm::LanguageModel,
    nina_eval::{self, Answer, EvaluationBudget, EvaluationSet, SingleRunReport},
    tokenizer::{ByteTokenizer, Special},
    train::{self, DefaultTrainBackend, LmTrainConfig},
};

#[derive(Clone, Copy, Debug, Serialize)]
pub struct PublisherBudget {
    pub context: usize,
    pub steps: usize,
    pub batch_size: usize,
    pub max_output_tokens: usize,
}

#[derive(Deserialize)]
struct ArchiveLesson {
    id: String,
    source: String,
    prompt: String,
    completion: String,
}

const LABELS: [char; 8] = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H'];

impl ArchiveLesson {
    fn into_question(self) -> Result<ScienceRow> {
        let mut lines = self.prompt.lines();
        ensure!(
            lines.next() == Some("Question:"),
            "row {} has a different prompt header",
            self.id
        );
        let question = lines
            .next()
            .context("publisher question is missing")?
            .to_owned();
        let mut options = Vec::new();
        for label in LABELS {
            let line = lines.next().context("publisher options are incomplete")?;
            if line == "Answer:" {
                break;
            }
            let option = line
                .strip_prefix(&format!("{label}. "))
                .with_context(|| format!("row {} has out-of-order option {label}", self.id))?;
            options.push(option.to_owned());
        }
        // At the option capacity the terminal line follows the last label.
        let ended = options.len() < LABELS.len() || lines.next() == Some("Answer:");
        ensure!(
            ended && lines.next().is_none(),
            "row {} has trailing prompt content",
            self.id
        );
        let correct = LABELS
            .iter()
            .position(|label| self.completion == label.to_string())
            .with_context(|| format!("row {} has an invalid publisher letter", self.id))?;
        Ok(ScienceRow {
            id: self.id,
            question,
            options,
            correct,
            source: self.source,
        })
    }
}

#[derive(Clone, Copy)]
enum Objective {
    Letter,
    Text,
}

impl Objective {
    fn name(self) -> &'static str {
        match self {
            Self::Letter => "letter",
            Self::Text => "text",
        }
    }

    fn target(self, row: &ScienceRow) -> String {
        match self {
            Self::Letter => LABELS[row.correct].to_string(),
            Self::Text => row.options[row.correct].trim().to_owned(),
        }
    }
}

struct Plans {
    normal: EvaluationSet,
    swapped: EvaluationSet,
}

fn science_plans(
    rows: &[ScienceRow],
    swap_sources: &BTreeMap<usize, usize>,
    objective: Objective,
    budget: PublisherBudget,
) -> Result<Plans> {
    let evaluation = |swap: bool| -> Result<EvaluationSet> {
        let cases = rows
            .iter()
            .enumerate()
            .filter_map(|(index, row)| {
                if swap && !swap_sources.contains_key(&index) {
                    return None;
                }
                Some((index, row))
            })
            .map(|(index, row)| {
                let mut case = row.evaluation_case()?;
                let prompt = case
                    .prompt
                    .as_mut()
                    .context("missing rendered science question")?;
                let short = prompt.len() + 3 <= 256;
                case.slice = Some(if short { "exact_256" } else { "over_256" }.to_owned());
                if swap {
                    let source = swap_sources[&index];
                    let original = format!("Question:\n{}\n", row.question);
                    let alternate = format!("Question:\n{}\n", rows[source].question);
                    let suffix = prompt
                        .strip_prefix(&original)
                        .context("rendered question changed")?;
                    *prompt = alternate + suffix;
                }
                if matches!(objective, Objective::Text) {
                    case.answer = Answer::Text {
                        text: objective.target(row),
                    };
                }
                Ok(case)
            })
            .collect::<Result<_>>()?;
        Ok(EvaluationSet {
            budget: EvaluationBudget {
                max_output_tokens: budget.max_output_tokens,
            },
            cases,
            pairs: Vec::new(),
        })
    };
    Ok(Plans {
        normal: evaluation(false)?,
        swapped: evaluation(true)?,
    })
}

fn swapped_questions(
    rows: &[ScienceRow],
    budget: PublisherBudget,
) -> Result<BTreeMap<usize, usize>> {
    let mut strata = BTreeMap::<(usize, usize), Vec<usize>>::new();
    let max_prompt = budget.context - budget.max_output_tokens - 1;
    for (index, row) in rows.iter().enumerate() {
        let readable = row
            .evaluation_case()?
            .prompt
            .is_some_and(|prompt| prompt.len() + 31 <= max_prompt);
        if readable {
            strata
                .entry((row.options.len(), row.question.len() / 32))
                .or_default()
                .push(index);
        }
    }
    let mut sources = BTreeMap::new();
    for indices in strata.values_mut().filter(|indices| indices.len() > 1) {
        indices.sort_by_key(|&index| &rows[index].id);
        for (&current, &other) in indices.iter().zip(indices.iter().cycle().skip(1)) {
            if stem(&rows[current].question) != stem(&rows[other].question) {
                sources.insert(current, other);
            }
        }
    }
    ensure!(
        !sources.is_empty(),
        "science development has no intact swapped-question comparisons"
    );
    Ok(sources)
}

struct TrainingRows {
    questions: Vec<ScienceRow>,
    prompts: Vec<String>,
    excluded_width: usize,
}

fn training_rows(
    train: &Path,
    dev: &[ScienceRow],
    budget: PublisherBudget,
) -> Result<TrainingRows> {
    let reserved_ids: BTreeSet<_> = dev.iter().map(|row| row.id.as_str()).collect();
    let reserved_stems: BTreeSet<_> = dev.iter().map(|row| stem(&row.question)).collect();
    let mut questions = Vec::new();
    let mut prompts = Vec::new();
    let mut excluded_width = 0;
    let mut seen_ids = BTreeSet::new();
    let mut seen_stems = BTreeSet::new();
    for lesson in read_jsonl::<ArchiveLesson>(train)? {
        let row = lesson.into_question()?;
        let question_stem = stem(&row.question);
        ensure!(
            !reserved_ids.contains(row.id.as_str()) && !reserved_stems.contains(&question_stem),
            "publisher training overlaps development at {}",
            row.id
        );
        ensure!(
            seen_ids.insert(row.id.clone()) && seen_stems.insert(question_stem),
            "publisher training repeats a question family at {}",
            row.id
        );
        let prompt = row
            .evaluation_case()?
            .prompt
            .context("missing publisher prompt")?;
        let target = Objective::Text.target(&row);
        if prompt.len() + target.len() + 2 > budget.context
            || target.len() >= budget.max_output_tokens
        {
            excluded_width += 1;
            continue;
        }
        questions.push(row);
        prompts.push(prompt);
    }
    ensure!(
        !questions.is_empty(),
        "no publisher training questions fit both objectives"
    );
    Ok(TrainingRows {
        questions,
        prompts,
        excluded_width,
    })
}

fn prepare_tokens(
    out: &Path,
    rows: &TrainingRows,
    objective: Objective,
    context: usize,
) -> Result<Value> {
    let path = out.join(format!("{}.bin", objective.name()));
    let slots = rows
        .questions
        .len()
        .checked_mul(context)
        .context("publisher pack size overflows")?;
    let mut tokens = Vec::with_capacity(slots);
    let mut masks = Vec::with_capacity(slots);
    let mut targets = Vec::with_capacity(rows.questions.len());
    let tokenizer = ByteTokenizer::new();
    for (row, prompt) in rows.questions.iter().zip(&rows.prompts) {
        let target = objective.target(row);
        let used = prompt.len() + target.len() + 2;
        ensure!(used <= context, "publisher row {} would be clipped", row.id);
        tokens.extend(tokenizer.encode_document(&format!("{prompt}{target}")));
        tokens.extend(std::iter::repeat_n(Special::Pad.id(), context - used));
        masks.extend(std::iter::repeat_n(0, prompt.len() + 1));
        masks.extend(std::iter::repeat_n(1, target.len() + 1));
        masks.extend(std::iter::repeat_n(0, context - used));
        targets.push(target.len() + 1);
    }
    TokenCorpus::write(&path, &tokens)?;
    TokenCorpus::write_masks(&mask_path(&path), &masks)?;
    Ok(json!({
        "tokens_sha256":file_sha256_hex(&path)?,
        "mask_sha256":file_sha256_hex(&mask_path(&path))?,
        "supervised_tokens_in_one_pass":targets.iter().sum::<usize>(),
    }))
}

struct Fit {
    normal: SingleRunReport,
    swapped: SingleRunReport,
    exposed_indices: Vec<usize>,
    targets_seen: usize,
    fit_seconds: f64,
    score_seconds: f64,
}

fn fit(
    out: &Path,
    rows: &TrainingRows,
    objective: Objective,
    plans: &Plans,
    budget: PublisherBudget,
    seed: u64,
) -> Result<Fit> {
    let directory = out.join(format!("{}-{seed}", objective.name()));
    std::fs::create_dir(&directory)?;
    let start = Instant::now();
    let path = out.join(format!("{}.bin", objective.name()));
    let mut corpus = TokenCorpus::in_memory(&path)?;
    corpus.open_mask()?;
    corpus.align_records(budget.context)?;
    let shape = arithmetic_model(budget.context);
    let device = Default::default();
    DefaultTrainBackend::seed(&device, seed);
    let config = LmTrainConfig {
        steps: budget.steps,
        batch_size: budget.batch_size,
        seed,
        lr: 0.002,
        clip_norm: 1.0,
        out_dir: Some(directory.clone()),
        log_every: 12,
        log_path: Some(directory.join("train.jsonl")),
        model_config: Some(shape.clone()),
        ..LmTrainConfig::default()
    };
    let model = LanguageModel::<DefaultTrainBackend>::new(&shape, &device)?;
    let (_, training) = train::train_lm(model, &mut corpus, &config, &device)?;
    let checkpoint_path = training
        .checkpoint
        .context("publisher fit did not save a checkpoint")?;
    let state =
        TrainState::for_model(&checkpoint_path)?.context("publisher checkpoint state is absent")?;
    state.verify_files(&TrainState::dir_for(&checkpoint_path))?;
    let indices = corpus.record_draws().to_vec();
    let draws = budget
        .steps
        .checked_mul(budget.batch_size)
        .context("publisher draw budget overflows")?;
    ensure!(
        state.step == budget.steps
            && training.steps_taken == budget.steps
            && indices.len() == draws,
        "publisher fit did not complete its planned exposure"
    );
    let seen: usize = indices
        .iter()
        .map(|&index| objective.target(&rows.questions[index]).len() + 1)
        .sum();
    ensure!(
        seen == training.tokens_seen,
        "aligned records expose {seen} supervised positions but the trainer counted {}",
        training.tokens_seen
    );
    let fit_seconds = start.elapsed().as_secs_f64();
    let model = checkpoint::load::<Cpu, _>(
        LanguageModel::new(&shape, &device)?,
        &checkpoint_path,
        &device,
    )?;
    let evaluated = [("normal", &plans.normal), ("swapped", &plans.swapped)].map(
        |(label, set)| -> Result<SingleRunReport> {
            let run = run_predictions(&model, set, &state.model.sha256, true, &device)?;
            write_json(&directory.join(format!("{label}-predictions.json")), &run)?;
            let report = nina_eval::score_run(set, &run)?;
            write_json(&directory.join(format!("{label}-scores.json")), &report)?;
            Ok(report)
        },
    );
    let [normal, swapped] = evaluated;
    let (normal, swapped) = (normal?, swapped?);
    let score_seconds = start.elapsed().as_secs_f64() - fit_seconds;
    write_json(
        &directory.join("fit.json"),
        &json!({
            "checkpoint_sha256":state.model.sha256,
            "ordered_draws":indices.iter().map(|&i| &rows.questions[i].id).collect::<Vec<_>>(),
            "unique_exposed_ids":indices.iter().collect::<BTreeSet<_>>().len(),
            "supervised_targets":seen,
            "fit_and_verify_seconds":fit_seconds,
            "load_and_score_seconds":score_seconds,
        }),
    )?;
    Ok(Fit {
        normal,
        swapped,
        exposed_indices: indices,
        targets_seen: seen,
        fit_seconds,
        score_seconds,
    })
}

fn comparison(reference: &Fit, challenger: &Fit, seed: u64, longest: usize) -> Result<Value> {
    ensure!(
        reference.exposed_indices == challenger.exposed_indices,
        "publisher arms did not see the same ordered training examples"
    );
    let mut gained = 0;
    let mut lost = 0;
    let mut intact_correct = 0;
    let mut swapped_correct = 0;
    for (id, before) in &reference.normal.cases {
        let after = challenger
            .normal
            .cases
            .get(id)
            .with_context(|| format!("missing result for {id}"))?;
        gained += usize::from(after.semantic_correct && !before.semantic_correct);
        lost += usize::from(before.semantic_correct && !after.semantic_correct);
        if let Some(swapped) = challenger.swapped.cases.get(id) {
            intact_correct += usize::from(after.semantic_correct);
            swapped_correct += usize::from(swapped.semantic_correct);
        }
    }
    let slice_retained = reference.normal.slices.iter().all(|(slice, scores)| {
        challenger
            .normal
            .slices
            .get(slice)
            .is_some_and(|next| next.semantic_correct >= scores.semantic_correct)
    });
    let a = reference.normal.totals.semantic_correct;
    let b = challenger.normal.totals.semantic_correct;
    let qualifies = b > a.max(longest) && intact_correct > swapped_correct && slice_retained;
    Ok(json!({
        "seed": seed,
        "development_cases":reference.normal.totals.planned,
        "letter":{"scores":reference.normal.totals,"slices":reference.normal.slices,"targets_seen":reference.targets_seen,
            "fit_and_verify_seconds":reference.fit_seconds,"load_and_score_seconds":reference.score_seconds},
        "text":{"scores":challenger.normal.totals,"slices":challenger.normal.slices,"targets_seen":challenger.targets_seen,
            "fit_and_verify_seconds":challenger.fit_seconds,"load_and_score_seconds":challenger.score_seconds},
        "matched_ordered_draws":reference.exposed_indices.len(),
        "paired_gains":gained,"paired_losses":lost,
        "conditioning":{"cases":challenger.swapped.totals.planned,"normal_correct":intact_correct,"swapped_correct":swapped_correct},
        "retained_context_slices":slice_retained,
        "qualifies_for_further_development":qualifies,
    }))
}

/// Run the publisher-text comparison on the exact same sampled rows in each
/// arm. Every fit uses intact prompts and a fixed model, seed and context.
pub fn publisher_answer_trial(
    train: &Path,
    development: &Path,
    out: &Path,
    budget: PublisherBudget,
    prepare_only: bool,
) -> Result<Value> {
    let starting = Instant::now();
    ensure!(
        budget.context > budget.max_output_tokens.saturating_add(32)
            && budget.max_output_tokens >= 2
            && budget.steps > 0
            && budget.batch_size > 0,
        "publisher trial needs a feasible context, answer cap and positive fit budget"
    );
    let dev: Vec<ScienceRow> = read_jsonl(development)?;
    let rows = training_rows(train, &dev, budget)?;
    let sources = swapped_questions(&dev, budget)?;
    let letter_plans = science_plans(&dev, &sources, Objective::Letter, budget)?;
    let text_plans = science_plans(&dev, &sources, Objective::Text, budget)?;
    let longest = dev.iter().filter(|row| row.longest_is_correct()).count();
    create_run_directory(out)?;
    let mut arms = BTreeMap::new();
    for (objective, plans) in [
        (Objective::Letter, &letter_plans),
        (Objective::Text, &text_plans),
    ] {
        let name = objective.name();
        arms.insert(
            name,
            json!({
                "pack":prepare_tokens(out, &rows, objective, budget.context)?,
                "development_sha256":plans.normal.sha256()?,
                "swapped_sha256":plans.swapped.sha256()?,
            }),
        );
        write_json(&out.join(format!("{name}-development.json")), &plans.normal)?;
        write_json(&out.join(format!("{name}-swapped.json")), &plans.swapped)?;
    }
    let protocol = json!({
        "version":1,"scope":"development","budget":budget,"arms":arms,
        "train_sha256":file_sha256_hex(train)?,"development_sha256":file_sha256_hex(development)?,
        "binary_sha256":file_sha256_hex(&std::env::current_exe()?)?,
        "threads":{"rayon":std::env::var("RAYON_NUM_THREADS").ok(),"matmul":std::env::var("MATMUL_NUM_THREADS").ok()},
        "seeds":SEEDS,"arm_order":[["letter","text"],["text","letter"]],
        "model":arithmetic_model(budget.context),
        "development_cases":dev.len(),"swapped_cases":sources.len(),"longest_option_correct":longest,
        "training_families":rows.questions.len(),"excluded_from_both_arms_for_width":rows.excluded_width,
        "training_by_source":rows.questions.iter().fold(BTreeMap::<&str,usize>::new(), |mut counts, row| {
            *counts.entry(&row.source).or_default() += 1;
            counts
        }),
        "exposure":"matched whole-row order and updates, with target bytes and time measured by arm",
        "preparation_seconds":starting.elapsed().as_secs_f64(),
    });
    let protocol_path = out.join("protocol.json");
    write_json(&protocol_path, &protocol)?;
    if prepare_only {
        return Ok(protocol);
    }
    let mut reports = Vec::new();
    for seed in SEEDS {
        let (letter, text) = if seed == SEEDS[0] {
            let letter = fit(out, &rows, Objective::Letter, &letter_plans, budget, seed)?;
            let text = fit(out, &rows, Objective::Text, &text_plans, budget, seed)?;
            (letter, text)
        } else {
            let text = fit(out, &rows, Objective::Text, &text_plans, budget, seed)?;
            let letter = fit(out, &rows, Objective::Letter, &letter_plans, budget, seed)?;
            (letter, text)
        };
        reports.push(comparison(&letter, &text, seed, longest)?);
        write_json(&out.join("development-progress.json"), &reports)?;
    }
    let qualified = reports
        .iter()
        .all(|report| report["qualifies_for_further_development"] == true);
    let report = json!({
        "protocol_sha256":file_sha256_hex(&protocol_path)?,"seeds":reports,
        "development_qualified":qualified,"confirmation_scored":false,
        "wall_seconds":starting.elapsed().as_secs_f64(),
    });
    write_json(&out.join("results.json"), &report)?;
    Ok(report)
}
