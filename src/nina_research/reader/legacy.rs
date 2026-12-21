//! Archived lexical reader used as the incumbent in paired fallback trials.

use super::{phrase, words, Prediction, Request};
use anyhow::{ensure, Result};
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};

const FEATURES: [&str; 13] = [
    "question_coverage",
    "question_density",
    "sentence_question_coverage",
    "option_coverage",
    "option_density",
    "option_phrase",
    "sentence_option_coverage",
    "joint_sentence_coverage",
    "joint_passage_coverage",
    "question_option_overlap",
    "option_token_count",
    "passage_token_count",
    "passage_ends_sentence",
];

#[derive(Deserialize)]
pub(super) struct Reader {
    version: u32,
    features: Vec<String>,
    idf: BTreeMap<String, f64>,
    scale: Vec<f64>,
    center: Vec<f64>,
    weights: Vec<f64>,
    intercept: f64,
    minimum_score: f64,
    minimum_margin: f64,
}

fn keywords(tokens: &[String]) -> BTreeSet<&str> {
    let filtered: BTreeSet<_> = tokens
        .iter()
        .map(String::as_str)
        .filter(|word| {
            !matches!(
                *word,
                "a" | "an"
                    | "and"
                    | "are"
                    | "as"
                    | "at"
                    | "be"
                    | "been"
                    | "by"
                    | "can"
                    | "could"
                    | "did"
                    | "do"
                    | "does"
                    | "for"
                    | "from"
                    | "has"
                    | "have"
                    | "how"
                    | "if"
                    | "in"
                    | "is"
                    | "it"
                    | "may"
                    | "of"
                    | "on"
                    | "or"
                    | "that"
                    | "the"
                    | "their"
                    | "these"
                    | "they"
                    | "this"
                    | "those"
                    | "to"
                    | "was"
                    | "were"
                    | "what"
                    | "when"
                    | "where"
                    | "which"
                    | "who"
                    | "why"
                    | "will"
                    | "with"
                    | "would"
                    | "you"
                    | "your"
            )
        })
        .collect();
    if filtered.is_empty() {
        tokens.iter().map(String::as_str).collect()
    } else {
        filtered
    }
}

fn sentences(text: &str) -> Vec<Vec<String>> {
    let mut start = 0;
    let mut previous = ' ';
    let mut parts = Vec::new();
    for (index, character) in text.char_indices() {
        if character == '\n'
            || (character.is_whitespace() && matches!(previous, '.' | '!' | '?' | ';'))
        {
            let segment = &text[start..index];
            if !segment.trim().is_empty() {
                parts.push(words(segment));
            }
            start = index + character.len_utf8();
        }
        previous = character;
    }
    let tail = &text[start..];
    if !tail.trim().is_empty() {
        parts.push(words(tail));
    }
    parts
}

impl Reader {
    pub(super) fn validate(&self) -> Result<()> {
        ensure!(
            self.version == 1 && self.features == FEATURES,
            "unknown incumbent reader feature contract"
        );
        ensure!(
            [&self.scale, &self.center, &self.weights]
                .iter()
                .all(|values| {
                    values.len() == FEATURES.len() && values.iter().all(|value| value.is_finite())
                })
                && self.scale.iter().all(|value| *value > 0.0)
                && self
                    .idf
                    .values()
                    .all(|value| value.is_finite() && *value > 0.0)
                && [self.intercept, self.minimum_score, self.minimum_margin]
                    .iter()
                    .all(|value| value.is_finite())
                && self.minimum_margin >= 0.0,
            "invalid incumbent reader parameters"
        );
        Ok(())
    }

    fn coverage(&self, target: &BTreeSet<&str>, value: &BTreeSet<&str>) -> f64 {
        if target.is_empty() {
            return 0.0;
        }
        let weight = |word: &&str| self.idf.get(*word).copied().unwrap_or(1.0);
        target.intersection(value).map(weight).sum::<f64>() / target.iter().map(weight).sum::<f64>()
    }

    fn logit(&self, values: [f64; FEATURES.len()]) -> f64 {
        self.intercept
            + values
                .iter()
                .zip(&self.center)
                .zip(&self.scale)
                .zip(&self.weights)
                .map(|(((&value, &center), &scale), &weight)| weight * ((value - center) / scale))
                .sum::<f64>()
    }

    pub(super) fn answer(&self, request: &Request) -> Result<Option<Prediction>> {
        let q = words(&request.question);
        let query = keywords(&q);
        let options: Vec<_> = request.options.iter().map(|text| words(text)).collect();
        let mut offers = vec![None; options.len()];
        for (source, passage) in request.evidence.iter().enumerate() {
            if passage.text.trim().is_empty() {
                continue;
            }
            let tokens = words(&passage.text);
            let terms = keywords(&tokens);
            let parts = sentences(&passage.text);
            let parts: Vec<_> = parts.iter().map(|tokens| keywords(tokens)).collect();
            let q_whole = self.coverage(&query, &terms);
            let q_sentence: Vec<_> = parts
                .iter()
                .map(|part| self.coverage(&query, part))
                .collect();
            let denom = (terms.len().max(1) as f64).sqrt();
            for (choice, option) in options.iter().enumerate() {
                let answer = keywords(option);
                let a_whole = self.coverage(&answer, &terms);
                let a_sentence = parts.iter().map(|part| self.coverage(&answer, part));
                let a_local = a_sentence.clone().fold(0.0, f64::max);
                let joint = q_sentence
                    .iter()
                    .zip(a_sentence)
                    .map(|(a, b)| a * b)
                    .fold(0.0, f64::max);
                let score = self.logit([
                    q_whole,
                    query.intersection(&terms).count() as f64 / denom,
                    q_sentence.iter().copied().fold(0.0, f64::max),
                    a_whole,
                    answer.intersection(&terms).count() as f64 / denom,
                    f64::from(phrase(&tokens, option)),
                    a_local,
                    joint,
                    q_whole * a_whole,
                    self.coverage(&answer, &query),
                    (1.0 + option.len() as f64).ln(),
                    (1.0 + tokens.len() as f64).ln(),
                    f64::from(passage.text.trim_end().ends_with(['.', '!', '?'])),
                ]);
                ensure!(
                    score.is_finite(),
                    "incumbent reader produced a nonfinite logit"
                );
                if offers[choice].is_none_or(|(earlier, _)| score > earlier) {
                    offers[choice] = Some((score, source));
                }
            }
        }
        let mut ranked: Vec<_> = offers
            .into_iter()
            .enumerate()
            .filter_map(|(choice, offer)| offer.map(|(score, source)| (score, choice, source)))
            .collect();
        ranked.sort_by(|left, right| {
            right
                .0
                .total_cmp(&left.0)
                .then_with(|| options[right.1].cmp(&options[left.1]))
        });
        let [best, runner_up, ..] = ranked.as_slice() else {
            return Ok(None);
        };
        let margin = best.0 - runner_up.0;
        ensure!(margin.is_finite(), "incumbent reader margin overflowed");
        Ok(
            (best.0 >= self.minimum_score && margin >= self.minimum_margin).then(|| Prediction {
                id: request.id.clone(),
                choice: Some(best.1),
                answer: Some(request.options[best.1].clone()),
                source_id: Some(request.evidence[best.2].id.clone()),
                reason: "incumbent_supported",
                score: Some(best.0),
                margin: Some(margin),
            }),
        )
    }
}
