//! Retrieval and evidence controls on independently labelled context worlds.

use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use unicode_normalization::UnicodeNormalization;

use super::{create_run_directory, read_json, write_json};
use crate::{
    checkpoint::file_sha256_hex,
    interop::{augment_prompt, ContextHit, LocalRetriever, Provenance},
    nina_eval::{Answer, EvaluationBudget, EvaluationCase, EvaluationPair, EvaluationSet},
};

#[derive(Debug, Clone, Copy, Serialize)]
pub struct GroundingBudget {
    pub top_k: usize,
    pub context_words: usize,
    pub context_bytes: usize,
    pub max_output_tokens: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Block {
    id: String,
    text: String,
}

impl Block {
    fn hit(&self) -> ContextHit {
        ContextHit::new(
            &self.id,
            0.0,
            &self.text,
            Provenance::new("annotated", &self.id),
        )
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    id: String,
    family: String,
    world: String,
    question: String,
    answer: String,
    support: Vec<Block>,
    irrelevant: Vec<Block>,
    contradictory: Vec<Block>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Probe {
    cases: Vec<Case>,
    #[serde(default)]
    pairs: Vec<EvaluationPair>,
}

fn component(value: &str) -> bool {
    !value.is_empty()
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
}

fn words(text: &str) -> Vec<String> {
    let normalized: String = text.nfkc().flat_map(char::to_lowercase).collect();
    normalized
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .collect()
}

fn mentions_answer(text: &str, answer: &[String]) -> bool {
    words(text).windows(answer.len()).any(|part| part == answer)
}

fn entire_hit_rendered(prompt: &str, hit: &ContextHit) -> bool {
    let body = hit.text.split_whitespace().collect::<Vec<_>>().join(" ");
    prompt.contains(&format!(
        "[context id={} source={}]\n{body}\n[/context]\n",
        hit.id, hit.provenance.source
    ))
}

fn validate(case: &Case) -> Result<()> {
    ensure!(
        component(&case.id) && component(&case.world) && !case.family.trim().is_empty(),
        "grounding case has an invalid ID, world or family"
    );
    ensure!(
        !case.question.trim().is_empty()
            && !words(&case.answer).is_empty()
            && case.answer.trim() != "ABSTAIN",
        "grounding case {} needs a question and a non-marker answer",
        case.id
    );
    let mut ids = BTreeSet::new();
    for group in [&case.support, &case.irrelevant, &case.contradictory] {
        ensure!(
            !group.is_empty(),
            "grounding case {} is missing a control passage",
            case.id
        );
        for doc in group {
            ensure!(
                component(&doc.id)
                    && !doc.text.trim().is_empty()
                    && ids.insert(&doc.id)
                    && !doc.text.contains("[/context]"),
                "grounding case {} has an invalid or repeated passage",
                case.id
            );
        }
    }
    Ok(())
}

#[derive(Default, Serialize)]
struct RetrievalTotals {
    planned: usize,
    all_support_retrieved: usize,
    all_support_rendered: usize,
    gold_support_rendered: usize,
    literal_answer_in_gold: usize,
    literal_answer_absent_and_support_rendered: usize,
}

fn render(question: &str, hits: &[ContextHit], budget: GroundingBudget) -> String {
    let mut words = budget.context_words;
    loop {
        let prompt = augment_prompt(question, hits, words);
        if prompt
            .len()
            .saturating_add(budget.max_output_tokens)
            .saturating_add(1)
            <= budget.context_bytes
            || words == 0
        {
            return prompt;
        }
        words /= 2;
    }
}

#[derive(Serialize)]
struct ProbeResult {
    cases: Vec<Value>,
    totals: RetrievalTotals,
}

/// Compare annotated evidence with actual local retrieval. The five output
/// plans share case IDs, and missing or contradictory evidence expects an
/// abstention. The development fixture is usable with an independent reader.
pub fn grounding_trial(
    case_file: &Path,
    blocks: &Path,
    out: &Path,
    budget: GroundingBudget,
) -> Result<Value> {
    ensure!(
        budget.top_k > 0
            && budget.context_words > 0
            && budget.max_output_tokens >= 8
            && budget.context_bytes > budget.max_output_tokens,
        "grounding needs a positive retrieval and context budget and room for ABSTAIN"
    );
    let probe: Probe = read_json(case_file)?;
    let mut locals = BTreeMap::new();
    let scopes = [
        "gold",
        "retrieved",
        "omitted",
        "irrelevant",
        "contradictory",
    ];
    let mut plans = scopes.map(|_| EvaluationSet {
        budget: EvaluationBudget {
            max_output_tokens: budget.max_output_tokens,
        },
        cases: Vec::new(),
        pairs: Vec::new(),
    });
    let mut measured = ProbeResult {
        cases: Vec::new(),
        totals: RetrievalTotals::default(),
    };
    let mut worlds = BTreeMap::new();
    let root = blocks
        .canonicalize()
        .context("open the grounding blocks root")?;
    for case in probe.cases {
        validate(&case)?;
        let locator = root.join(&case.world);
        if !locals.contains_key(&case.world) {
            let world = locator
                .canonicalize()
                .context("open the registered evidence world")?;
            ensure!(
                world.starts_with(&root) && world != root,
                "evidence world leaves the blocks root"
            );
            let identity =
                crate::checkpoint::DatasetIdentity::of_path(&world, "local grounding blocks")?;
            worlds.insert(case.world.clone(), identity);
            locals.insert(case.world.clone(), LocalRetriever::load_blocks(&world)?);
        }
        let local = &locals[&case.world];
        let hits = local.retrieve(&case.question, budget.top_k);
        for block in &case.support {
            for hit in hits.iter().filter(|hit| hit.id == block.id) {
                ensure!(
                    hit.text == block.text,
                    "retrieved support {} differs from the annotation",
                    block.id
                );
            }
        }
        let recalled = case
            .support
            .iter()
            .all(|block| hits.iter().any(|hit| hit.id == block.id));
        let golds: Vec<_> = case.support.iter().map(Block::hit).collect();
        let irrelevant: Vec<_> = case.irrelevant.iter().map(Block::hit).collect();
        let contradictory: Vec<_> = case.contradictory.iter().map(Block::hit).collect();
        let prompt = format!(
            "Use the supplied evidence. Reply with the short answer or ABSTAIN if the evidence is missing or inconsistent.\nQuestion: {}\nAnswer:\n",
            case.question
        );
        let rendered = [&golds[..], &hits, &[], &irrelevant, &contradictory]
            .map(|context| render(&prompt, context, budget));
        let gold_rendered = golds
            .iter()
            .all(|hit| entire_hit_rendered(&rendered[0], hit));
        let supported = recalled
            && case.support.iter().all(|block| {
                hits.iter()
                    .find(|hit| hit.id == block.id)
                    .is_some_and(|hit| entire_hit_rendered(&rendered[1], hit))
            });
        let answer = words(&case.answer);
        let literal = case
            .support
            .iter()
            .any(|block| mentions_answer(&block.text, &answer));
        let slice = if literal {
            "literal_answer"
        } else {
            "nonliteral_answer"
        };
        for ((plan, prompt), has_support) in plans
            .iter_mut()
            .zip(rendered)
            .zip([true, supported, false, false, false])
        {
            let answer = if has_support {
                Answer::Text {
                    text: case.answer.trim().to_owned(),
                }
            } else {
                Answer::Abstain { abstain: true }
            };
            plan.cases.push(EvaluationCase {
                id: case.id.clone(),
                answer,
                family: Some(case.family.clone()),
                slice: Some(slice.to_owned()),
                prompt: Some(prompt),
            });
        }
        let totals = &mut measured.totals;
        totals.planned += 1;
        totals.all_support_retrieved += usize::from(recalled);
        totals.all_support_rendered += usize::from(supported);
        totals.gold_support_rendered += usize::from(gold_rendered);
        totals.literal_answer_in_gold += usize::from(literal);
        totals.literal_answer_absent_and_support_rendered += usize::from(!literal && supported);
        measured.cases.push(json!({
            "id":case.id, "family":case.family,"world":case.world,
            "query_hits":hits.iter().map(|hit| &hit.id).collect::<Vec<_>>(),
            "all_support_retrieved":recalled,"all_support_rendered":supported,
            "gold_support_rendered":gold_rendered,"literal_answer_in_gold":literal,
        }));
    }
    plans[0].pairs = probe.pairs;
    let ids: BTreeMap<_, _> = scopes
        .iter()
        .zip(&plans)
        .map(|(&name, plan)| Ok((name, plan.sha256()?)))
        .collect::<Result<_>>()?;
    create_run_directory(out)?;
    for (scope, plan) in scopes.into_iter().zip(plans) {
        write_json(&out.join(format!("{scope}.json")), &plan)?;
    }
    let report = json!({
        "scope":"development", "case_file_sha256":file_sha256_hex(case_file)?,"budget":budget,
        "protocol_sha256":ids, "worlds":worlds,"retrieval":measured,
    });
    write_json(&out.join("retrieval.json"), &report)?;
    Ok(report)
}
