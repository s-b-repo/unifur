//! Experimental passage scoring. Feature export and inference use the same
//! tokenization, measurement checks, and option/document coordinates.

use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use unicode_normalization::UnicodeNormalization;

mod legacy;

const VERSION: u32 = 1;
const FEATURES: [&str; 23] = [
    "question_coverage",
    "question_density",
    "question_sentence_coverage",
    "literal_option_coverage",
    "canonical_option_coverage",
    "literal_option_phrase",
    "canonical_option_phrase",
    "option_density",
    "option_sentence_coverage",
    "joint_sentence_coverage",
    "joint_passage_coverage",
    "question_option_overlap",
    "distinct_option_coverage",
    "negated_option_coverage",
    "affirmed_option_coverage",
    "option_length",
    "passage_length",
    "passage_completion",
    "comparison_resolved",
    "comparison_matches",
    "comparison_disagrees",
    "question_option_phrase",
    "spelling_option_coverage",
];

type FeatureVector = [f64; FEATURES.len()];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Passage {
    id: String,
    text: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    id: String,
    question: String,
    options: Vec<String>,
    #[serde(default)]
    evidence: Vec<Passage>,
}

#[derive(Serialize)]
struct FeatureRow {
    id: String,
    values: Vec<Vec<Option<FeatureVector>>>,
}

#[derive(Serialize)]
pub struct FeatureBatch {
    version: u32,
    features: [&'static str; FEATURES.len()],
    requests_sha256: String,
    rows: Vec<FeatureRow>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Layer {
    weights: Vec<Vec<f64>>,
    bias: Vec<f64>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Weights {
    version: u32,
    features: Vec<String>,
    center: Vec<f64>,
    scale: Vec<f64>,
    layers: Vec<Layer>,
    minimum_score: f64,
    minimum_margin: f64,
    #[serde(default)]
    nonliteral_only: bool,
}

impl Weights {
    fn validate(&self) -> Result<()> {
        ensure!(
            self.version == VERSION && self.features == FEATURES,
            "unknown reader feature contract"
        );
        ensure!(
            self.center.len() == FEATURES.len()
                && self.scale.len() == FEATURES.len()
                && self.center.iter().all(|value| value.is_finite())
                && self
                    .scale
                    .iter()
                    .all(|value| value.is_finite() && *value > 0.0),
            "invalid reader standardization"
        );
        ensure!(
            (1..=2).contains(&self.layers.len())
                && self.minimum_score.is_finite()
                && self.minimum_margin.is_finite()
                && self.minimum_margin >= 0.0,
            "invalid reader layers or decision thresholds"
        );
        let mut width = FEATURES.len();
        for layer in &self.layers {
            ensure!(
                (1..=64).contains(&layer.bias.len())
                    && layer.weights.len() == layer.bias.len()
                    && layer.bias.iter().all(|value| value.is_finite())
                    && layer
                        .weights
                        .iter()
                        .all(|row| row.len() == width && row.iter().all(|value| value.is_finite())),
                "invalid reader layer shape or value"
            );
            width = layer.bias.len();
        }
        ensure!(
            width == 1,
            "reader needs one output logit per option and passage"
        );
        Ok(())
    }

    fn score(&self, vector: &FeatureVector) -> Result<f64> {
        let mut values: Vec<_> = vector
            .iter()
            .zip(&self.center)
            .zip(&self.scale)
            .map(|((&value, &center), &scale)| (value - center) / scale)
            .collect();
        ensure!(
            values.iter().all(|value| value.is_finite()),
            "reader standardization overflowed"
        );
        for (index, layer) in self.layers.iter().enumerate() {
            let hidden = index + 1 < self.layers.len();
            values = layer
                .weights
                .iter()
                .zip(&layer.bias)
                .map(|(weights, &bias)| {
                    let logit = bias
                        + weights
                            .iter()
                            .zip(&values)
                            .map(|(&w, &x)| w * x)
                            .sum::<f64>();
                    if hidden {
                        logit.tanh()
                    } else {
                        logit
                    }
                })
                .collect();
        }
        let score = values.first().copied().context("missing reader logit")?;
        ensure!(score.is_finite(), "reader produced a nonfinite logit");
        Ok(score)
    }
}

#[derive(Serialize)]
struct Prediction {
    id: String,
    choice: Option<usize>,
    answer: Option<String>,
    source_id: Option<String>,
    reason: &'static str,
    score: Option<f64>,
    margin: Option<f64>,
}

#[derive(Serialize)]
pub struct PredictionBatch {
    version: u32,
    requests_sha256: String,
    weights_sha256: String,
    incumbent_weights_sha256: Option<String>,
    measurement_check: bool,
    predictions: Vec<Prediction>,
}

fn words(text: &str) -> Vec<String> {
    text.nfkc()
        .collect::<String>()
        .split(|character: char| !character.is_alphanumeric())
        .filter(|text| !text.is_empty())
        .map(str::to_lowercase)
        .collect()
}

fn is_stop(word: &str) -> bool {
    matches!(
        word,
        "a" | "an"
            | "and"
            | "are"
            | "as"
            | "at"
            | "be"
            | "been"
            | "by"
            | "can"
            | "did"
            | "do"
            | "does"
            | "for"
            | "from"
            | "had"
            | "has"
            | "have"
            | "how"
            | "in"
            | "is"
            | "it"
            | "of"
            | "on"
            | "or"
            | "that"
            | "the"
            | "their"
            | "these"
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
    )
}

fn canonical(word: &str) -> String {
    let known = match word {
        "zero" => "0",
        "one" => "1",
        "two" => "2",
        "three" => "3",
        "four" => "4",
        "five" => "5",
        "six" => "6",
        "seven" => "7",
        "eight" => "8",
        "nine" => "9",
        "ten" => "10",
        "rise" | "rises" | "rose" | "rising" | "increase" | "increases" | "increased"
        | "increasing" | "higher" | "greater" | "grew" | "grow" | "up" => "increase",
        "fall" | "falls" | "fell" | "falling" | "decrease" | "decreases" | "decreased"
        | "decreasing" | "drop" | "drops" | "dropped" | "lower" | "less" | "smaller" | "down"
        | "decline" | "declined" => "decrease",
        "same" | "equal" | "equals" | "equally" | "equalled" | "unchanged" | "constant"
        | "identical" => "equal",
        "electricity" | "electrical" | "electric" => "electric",
        "frequency" | "frequencies" => "frequency",
        "burning" | "burns" | "burned" | "burnt" => "burn",
        "solidified" | "frozen" | "freezes" | "freezing" => "freeze",
        "warms" | "warming" | "warmed" => "warm",
        "cooling" | "cooled" | "cools" => "cool",
        "rotating" | "rotates" | "rotated" | "rotation" => "rotate",
        "reflection" | "reflected" | "reflects" | "reflecting" => "reflect",
        "refraction" | "refracted" | "refracts" => "refract",
        "outermost" | "outer" => "outer",
        "kinetic" | "movement" | "moving" => "motion",
        "thermal" | "heat" => "heat",
        "lighter" => "light",
        _ => {
            return match word.strip_suffix('s') {
                Some(stem) if stem.len() >= 4 && !word.ends_with("ss") && !word.ends_with("us") => {
                    stem.into()
                }
                _ => word.into(),
            }
        }
    };
    known.into()
}

fn terms(tokens: &[String]) -> BTreeSet<&str> {
    let filtered: BTreeSet<_> = tokens
        .iter()
        .map(String::as_str)
        .filter(|word| !is_stop(word))
        .collect();
    if filtered.is_empty() {
        tokens.iter().map(String::as_str).collect()
    } else {
        filtered
    }
}

fn fraction(left: &BTreeSet<&str>, right: &BTreeSet<&str>) -> f64 {
    left.intersection(right).count() as f64 / left.len().max(1) as f64
}

fn phrase(haystack: &[String], needle: &[String]) -> bool {
    !needle.is_empty()
        && haystack
            .windows(needle.len())
            .any(|window| window == needle)
}

fn spelling_variant(left: &str, right: &str) -> bool {
    let (a, b) = (left.as_bytes(), right.as_bytes());
    if a.len().min(b.len()) < 5
        || a.len().abs_diff(b.len()) > 1
        || !left.is_ascii()
        || !right.is_ascii()
    {
        return false;
    }
    let Some(index) = a.iter().zip(b).position(|(x, y)| x != y) else {
        return true;
    };
    match a.len().cmp(&b.len()) {
        Ordering::Less => a[index..] == b[index + 1..],
        Ordering::Greater => a[index + 1..] == b[index..],
        Ordering::Equal => {
            a[index + 1..] == b[index + 1..]
                || (index + 1 < a.len()
                    && a[index] == b[index + 1]
                    && b[index] == a[index + 1]
                    && a[index + 2..] == b[index + 2..])
        }
    }
}

fn negation(word: &str) -> bool {
    matches!(
        word,
        "not" | "no" | "never" | "without" | "cannot" | "invalid" | "rejected"
    )
}

#[derive(Clone, Copy, Eq, Ord, PartialEq, PartialOrd)]
enum Phase {
    Before,
    After,
}

fn phase(word: &str) -> Option<Phase> {
    match word {
        "before" | "initial" | "initially" | "first" | "earlier" | "starting" => {
            Some(Phase::Before)
        }
        "after" | "final" | "finally" | "later" | "second" | "ending" => Some(Phase::After),
        _ => None,
    }
}

fn unit(raw: &str) -> Option<&'static str> {
    match raw
        .trim_matches(|character: char| !character.is_alphanumeric())
        .to_lowercase()
        .as_str()
    {
        "c" | "celsius" => Some("celsius"),
        "f" | "fahrenheit" => Some("fahrenheit"),
        "k" | "kelvin" => Some("kelvin"),
        "cm" | "centimeter" | "centimeters" => Some("centimeter"),
        "m" | "meter" | "meters" => Some("meter"),
        "mm" | "millimeter" | "millimeters" => Some("millimeter"),
        "g" | "gram" | "grams" => Some("gram"),
        "kg" | "kilogram" | "kilograms" => Some("kilogram"),
        "s" | "second" | "seconds" => Some("second"),
        "hz" | "hertz" => Some("hertz"),
        "pa" | "pascal" | "pascals" => Some("pascal"),
        "ml" | "milliliter" | "milliliters" => Some("milliliter"),
        "v" | "volt" | "volts" => Some("volt"),
        _ => None,
    }
}

fn direction(tokens: &[String]) -> Option<Ordering> {
    let mut found = tokens.iter().filter_map(|word| match word.as_str() {
        "increase" => Some(Ordering::Greater),
        "decrease" => Some(Ordering::Less),
        "equal" => Some(Ordering::Equal),
        _ => None,
    });
    let first = found.next()?;
    (found.all(|other| other == first) && !tokens.iter().any(|word| negation(word)))
        .then_some(first)
}

fn measurement_question(question: &[String]) -> bool {
    question.iter().any(|word| phase(word).is_some())
        && question.iter().any(|word| {
            matches!(
                word.as_str(),
                "change"
                    | "changed"
                    | "compare"
                    | "compared"
                    | "trend"
                    | "difference"
                    | "increase"
                    | "decrease"
            )
        })
        && !question.iter().any(|word| negation(word))
}

fn named_record(word: &str) -> bool {
    word.bytes().any(|byte| byte.is_ascii_digit())
        && word.bytes().any(|byte| byte.is_ascii_alphabetic())
}

fn measurement_readings(question: &[String], passage: &str) -> Option<(Ordering, &'static str)> {
    let passage_words = words(passage);
    if !measurement_question(question) || passage_words.iter().any(|word| negation(word)) {
        return None;
    }
    if question
        .iter()
        .any(|word| named_record(word) && !passage_words.contains(word))
    {
        return None;
    }
    let normalized = passage.nfkc().collect::<String>().replace('−', "-");
    let tokens: Vec<_> = normalized.split_whitespace().collect();
    let mut values = BTreeMap::new();
    let mut current = None;
    for (index, token) in tokens.iter().enumerate() {
        let word = token
            .trim_matches(|character: char| !character.is_alphanumeric())
            .to_lowercase();
        if let Some(mark) = phase(&word) {
            if index == 0
                || tokens
                    .get(index - 1)
                    .is_none_or(|previous| previous.parse::<f64>().is_err())
            {
                current = Some(mark);
            }
        }
        let Some(mark) = current else {
            continue;
        };
        let raw = token.trim_matches(|character: char| {
            matches!(character, '(' | ')' | '[' | ']' | ',' | ';' | ':')
        });
        match raw.parse::<f64>() {
            Ok(value) => {
                if let Some(measure) = tokens.get(index + 1).and_then(|label| unit(label)) {
                    if !value.is_finite() || values.insert(mark, (value, measure)).is_some() {
                        return None;
                    }
                }
            }
            Err(e) => {
                _ = e; // not a number: the token carries no measurement
            }
        }
    }
    let (before, first_unit) = values.get(&Phase::Before)?;
    let (after, second_unit) = values.get(&Phase::After)?;
    if first_unit == second_unit {
        after
            .partial_cmp(before)
            .map(|relation| (relation, *first_unit))
    } else {
        None
    }
}

fn measurement(question: &[String], passage: &str) -> Option<Ordering> {
    measurement_readings(question, passage).map(|(relation, _)| relation)
}

fn validated_options(request: &Request, question: &[String]) -> Result<Vec<Vec<String>>> {
    ensure!(
        !request.id.trim().is_empty() && !question.is_empty(),
        "reader request needs an ID and question"
    );
    ensure!(
        (2..=8).contains(&request.options.len()),
        "{} needs two to eight options",
        request.id
    );
    let options: Vec<_> = request.options.iter().map(|value| words(value)).collect();
    let distinct: BTreeSet<_> = options.iter().collect();
    ensure!(
        distinct.len() == options.len() && options.iter().all(|tokens| !tokens.is_empty()),
        "{} has empty or duplicate tokenized options",
        request.id
    );
    let source_ids: BTreeSet<_> = request.evidence.iter().map(|entry| &entry.id).collect();
    ensure!(
        source_ids.len() == request.evidence.len()
            && source_ids.iter().all(|id| !id.trim().is_empty()),
        "{} has empty or duplicate source IDs",
        request.id
    );
    Ok(options)
}

fn feature_rows(request: &Request) -> Result<FeatureRow> {
    let question = words(&request.question);
    let options = validated_options(request, &question)?;
    let qcanonical: Vec<_> = question.iter().map(|word| canonical(word)).collect();
    let qterms = terms(&qcanonical);
    let canonical_options: Vec<Vec<_>> = options
        .iter()
        .map(|option| option.iter().map(|word| canonical(word)).collect())
        .collect();
    let option_terms: Vec<_> = canonical_options
        .iter()
        .map(|option| terms(option))
        .collect();
    let mut rows = vec![Vec::with_capacity(request.evidence.len()); options.len()];
    for passage in &request.evidence {
        let literal = words(&passage.text);
        if literal.is_empty() {
            for row in &mut rows {
                row.push(None);
            }
            continue;
        }
        let raw_terms = terms(&literal);
        let transformed: Vec<_> = literal.iter().map(|word| canonical(word)).collect();
        let vocabulary = terms(&transformed);
        let document_q = fraction(&qterms, &vocabulary);
        let observed = measurement(&qcanonical, &passage.text);
        let sentences: Vec<_> = passage
            .text
            .split(['.', '!', '?', ';', '\n'])
            .map(words)
            .filter(|sentence| !sentence.is_empty())
            .map(|words| {
                let negated = words.iter().any(|word| negation(word));
                let tokens: Vec<_> = words.iter().map(|word| canonical(word)).collect();
                (tokens, negated)
            })
            .collect();
        let parts: Vec<_> = sentences
            .iter()
            .map(|(tokens, negated)| {
                let present = terms(tokens);
                (fraction(&qterms, &present), present, *negated)
            })
            .collect();
        let qlocal = parts.iter().map(|(score, _, _)| *score).fold(0., f64::max);
        for (index, row) in rows.iter_mut().enumerate() {
            let option = &options[index];
            let normalized = &canonical_options[index];
            let needed = &option_terms[index];
            let exclusive: BTreeSet<_> = needed
                .iter()
                .copied()
                .filter(|term| {
                    !option_terms
                        .iter()
                        .enumerate()
                        .any(|(other, vocabulary)| other != index && vocabulary.contains(term))
                })
                .collect();
            let mut local: f64 = 0.;
            let mut joint: f64 = 0.;
            let mut negated: f64 = 0.;
            let mut affirmed: f64 = 0.;
            for (q, present, negative) in &parts {
                let match_option = fraction(needed, present);
                local = local.max(match_option);
                joint = joint.max(q * match_option);
                if *negative {
                    negated = negated.max(match_option);
                } else {
                    affirmed = affirmed.max(match_option);
                }
            }
            let agreement = observed.zip(direction(normalized));
            let option_coverage = fraction(needed, &vocabulary);
            let spelling_coverage = needed
                .iter()
                .filter(|term| {
                    vocabulary.contains(**term)
                        || vocabulary.iter().any(|word| spelling_variant(term, word))
                })
                .count() as f64
                / needed.len().max(1) as f64;
            row.push(Some([
                document_q,
                qterms.intersection(&vocabulary).count() as f64
                    / (vocabulary.len() as f64).sqrt().max(1.),
                qlocal,
                fraction(&terms(option), &raw_terms),
                option_coverage,
                f64::from(phrase(&literal, option)),
                f64::from(phrase(&transformed, normalized)),
                needed.intersection(&vocabulary).count() as f64
                    / (vocabulary.len() as f64).sqrt().max(1.),
                local,
                joint,
                document_q * option_coverage,
                fraction(needed, &qterms),
                fraction(&exclusive, &vocabulary),
                negated,
                affirmed,
                (option.len() as f64).ln_1p(),
                (literal.len() as f64).ln_1p(),
                f64::from(passage.text.trim_end().ends_with(['.', '?', '!'])),
                f64::from(observed.is_some()),
                f64::from(agreement.is_some_and(|(source, target)| source == target)),
                f64::from(agreement.is_some_and(|(source, target)| source != target)),
                f64::from(phrase(&qcanonical, normalized)),
                spelling_coverage,
            ]));
        }
    }
    Ok(FeatureRow {
        id: request.id.clone(),
        values: rows,
    })
}

fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn requests(path: &Path) -> Result<(Vec<Request>, String)> {
    let bytes =
        fs::read(path).with_context(|| format!("read reader requests {}", path.display()))?;
    let requests: Vec<Request> = serde_json::from_slice(&bytes).context("parse reader requests")?;
    let ids: BTreeSet<_> = requests.iter().map(|request| &request.id).collect();
    ensure!(
        !ids.is_empty() && ids.len() == requests.len(),
        "reader batch needs unique request IDs"
    );
    Ok((requests, digest(&bytes)))
}

/// Export the feature inputs of the native grounded reader for a local fit.
pub fn reader_features(path: &Path) -> Result<FeatureBatch> {
    let (requests, requests_sha256) = requests(path)?;
    let rows = requests.iter().map(feature_rows).collect::<Result<_>>()?;
    Ok(FeatureBatch {
        version: VERSION,
        features: FEATURES,
        requests_sha256,
        rows,
    })
}

fn predict(request: &Request, weights: &Weights) -> Result<Prediction> {
    let rows = feature_rows(request)?;
    let mut offers = Vec::new();
    for (choice, passages) in rows.values.iter().enumerate() {
        let mut best = None;
        for (source, vector) in passages.iter().enumerate() {
            if let Some(vector) = vector {
                let score = weights.score(vector)?;
                if best.is_none_or(|(other, last): (f64, usize)| {
                    score > other
                        || (score == other
                            && request.evidence[source].id < request.evidence[last].id)
                }) {
                    best = Some((score, source));
                }
            }
        }
        if let Some((score, source)) = best {
            offers.push((score, choice, source, words(&request.options[choice])));
        }
    }
    offers.sort_by(|left, right| {
        right
            .0
            .total_cmp(&left.0)
            .then_with(|| right.3.cmp(&left.3))
    });
    let mut result = Prediction {
        id: request.id.clone(),
        choice: None,
        answer: None,
        source_id: None,
        reason: "no_evidence",
        score: None,
        margin: None,
    };
    if let [best, runner_up, ..] = offers.as_slice() {
        let margin = best.0 - runner_up.0;
        ensure!(margin.is_finite(), "reader score margin overflowed");
        result.score = Some(best.0);
        result.margin = Some(margin);
        result.reason = "insufficient_or_competing_support";
        let allowed =
            !weights.nonliteral_only || !phrase(&words(&request.evidence[best.2].text), &best.3);
        if allowed && best.0 >= weights.minimum_score && margin >= weights.minimum_margin {
            result.choice = Some(best.1);
            result.answer = Some(request.options[best.1].clone());
            result.source_id = Some(request.evidence[best.2].id.clone());
            result.reason = "supported";
        }
    }
    Ok(result)
}

fn appropriate_unit(question: &[String], unit: &str) -> bool {
    let matches = |vocabulary: &[&str]| {
        question
            .iter()
            .any(|word| vocabulary.contains(&word.as_str()))
    };
    let ordinary = match unit {
        "celsius" | "fahrenheit" | "kelvin" => &["temperature"][..],
        "meter" | "centimeter" | "millimeter" => {
            &["length", "height", "level", "distance", "width", "depth"]
        }
        "gram" | "kilogram" => &["mass", "weight"],
        "second" => &["duration", "time"],
        "hertz" => &["frequency"],
        "pascal" => &["pressure"],
        "milliliter" => &["volume", "level"],
        "volt" => &["voltage", "potential"],
        _ => &[],
    };
    matches(ordinary)
}

fn compare_record(
    request: &Request,
    question: &[String],
    options: &[Vec<String>],
) -> Option<Prediction> {
    let records: BTreeSet<_> = question.iter().filter(|word| named_record(word)).collect();
    if records.is_empty() || !measurement_question(question) {
        return None;
    }
    let documents = request.evidence.iter().filter_map(|source| {
        let tokens = words(&source.text);
        let source_records: BTreeSet<_> = tokens.iter().filter(|word| named_record(word)).collect();
        if source_records != records
            || tokens.iter().any(|word| {
                matches!(
                    word.as_str(),
                    "guess"
                        | "guessed"
                        | "expected"
                        | "would"
                        | "target"
                        | "hypothetical"
                        | "planned"
                        | "wasn"
                        | "weren"
                )
            })
        {
            return None;
        }
        let (reading, unit) = measurement_readings(question, &source.text)?;
        appropriate_unit(question, unit).then_some((reading, &source.id))
    });
    let mut votes = BTreeMap::new();
    for (reading, id) in documents {
        let current = votes.entry(reading).or_insert(id);
        *current = (*current).min(id);
    }
    let mut observed = Prediction {
        id: request.id.clone(),
        choice: None,
        answer: None,
        source_id: None,
        reason: "insufficient_measurements",
        score: None,
        margin: None,
    };
    if votes.len() > 1 {
        observed.reason = "conflicting_measurements";
    } else if let Some((reading, &source)) = votes.first_key_value() {
        let matching: Vec<_> = options
            .iter()
            .enumerate()
            .filter(|(_, tokens)| {
                direction(
                    &tokens
                        .iter()
                        .map(|word| canonical(word))
                        .collect::<Vec<_>>(),
                ) == Some(*reading)
            })
            .map(|(index, _)| index)
            .collect();
        if let [choice] = matching.as_slice() {
            observed.choice = Some(*choice);
            observed.answer = Some(request.options[*choice].clone());
            observed.source_id = Some(source.clone());
            observed.reason = "measurement_comparison";
        }
    }
    Some(observed)
}

fn pinned(model: &Path, expected: &str) -> Result<Vec<u8>> {
    let bytes =
        fs::read(model).with_context(|| format!("read reader weights {}", model.display()))?;
    ensure!(
        digest(&bytes) == expected,
        "grounded reader weights SHA-256 mismatch for {}",
        model.display()
    );
    Ok(bytes)
}

/// Read a digest-pinned experimental reader and score a batch of supplied passages.
/// An optional incumbent supplies accepted answers before the challenger runs.
pub fn grounded_reader(
    path: &Path,
    model: &Path,
    expected: &str,
    incumbent: Option<(&Path, &str)>,
    measurement_check: bool,
) -> Result<PredictionBatch> {
    let bytes = pinned(model, expected)?;
    let weights: Weights = serde_json::from_slice(&bytes).context("parse reader weights")?;
    weights.validate()?;
    let baseline = incumbent
        .map(|(file, checksum)| -> Result<legacy::Reader> {
            let reader: legacy::Reader = serde_json::from_slice(&pinned(file, checksum)?)
                .context("parse incumbent reader weights")?;
            reader.validate()?;
            Ok(reader)
        })
        .transpose()?;
    let (requests, requests_sha256) = requests(path)?;
    let predictions = requests
        .iter()
        .map(|request| {
            if measurement_check || baseline.is_some() {
                let question = words(&request.question);
                let options = validated_options(request, &question)?;
                if measurement_check {
                    if let Some(comparison) = compare_record(request, &question, &options) {
                        return Ok(comparison);
                    }
                }
                if let Some(reader) = &baseline {
                    if let Some(result) = reader.answer(request)? {
                        return Ok(result);
                    }
                }
            }
            predict(request, &weights)
        })
        .collect::<Result<_>>()?;
    Ok(PredictionBatch {
        version: VERSION,
        requests_sha256,
        weights_sha256: expected.to_owned(),
        incumbent_weights_sha256: incumbent.map(|(_, checksum)| checksum.into()),
        measurement_check,
        predictions,
    })
}

pub(crate) fn calibration_residual() -> Result<f64> {
    let mut center = vec![0.0; FEATURES.len()];
    center[0] = 0.5;
    let mut scale = vec![1.0; FEATURES.len()];
    scale[0] = 0.5;
    let mut hidden = vec![0.0; FEATURES.len()];
    hidden[0] = 4.0;
    let weights = Weights {
        version: VERSION,
        features: FEATURES.iter().map(|value| (*value).into()).collect(),
        center,
        scale,
        layers: vec![
            Layer {
                weights: vec![hidden],
                bias: vec![-0.7],
            },
            Layer {
                weights: vec![vec![2.0]],
                bias: vec![-0.25],
            },
        ],
        minimum_score: 0.0,
        minimum_margin: 0.25,
        nonliteral_only: false,
    };
    let mut input = [0.0; FEATURES.len()];
    input[0] = 0.75;
    weights.validate()?;
    Ok((weights.score(&input)? - (2.0 * 0.861_723_159_313_306_3 - 0.25)).abs())
}

#[cfg(test)]
mod tests {
    use super::{
        compare_record, feature_rows, measurement, predict, spelling_variant, validated_options,
        words, Layer, Prediction, Request, Weights, FEATURES, VERSION,
    };
    use anyhow::{Context as _, Result};
    use std::cmp::Ordering;

    fn fixture() -> Result<Request> {
        serde_json::from_value(serde_json::json!({
            "id": "quantity",
            "question": "How did the level of tank q42 change between the first and final readings?",
            "options": ["The value dropped", "The value grew", "The values were equal"],
            "evidence": [{"id": "s1", "text": "First reading for tank q42: −2 meters. Final reading: 3.5 meters."}]
        }))
        .context("build reader fixture request")
    }

    fn measurement_weights() -> Result<Weights> {
        let mut coefficients = vec![0.0; FEATURES.len()];
        let index = FEATURES
            .iter()
            .position(|name| *name == "comparison_matches")
            .ok_or_else(|| anyhow::anyhow!("comparison_matches feature missing"))?;
        coefficients[index] = 8.0;
        Ok(Weights {
            version: VERSION,
            features: FEATURES.iter().map(|value| (*value).into()).collect(),
            center: vec![0.0; FEATURES.len()],
            scale: vec![1.0; FEATURES.len()],
            layers: vec![Layer {
                weights: vec![coefficients],
                bias: vec![-3.0],
            }],
            minimum_score: 1.0,
            minimum_margin: 1.0,
            nonliteral_only: false,
        })
    }

    #[test]
    fn measurement_requires_two_consistent_readings_for_the_named_item() -> Result<()> {
        let request = fixture()?;
        let q = words(&request.question);
        assert_eq!(
            measurement(&q, &request.evidence[0].text),
            Some(Ordering::Greater)
        );
        for other in [
            "First reading of q42: 1 meter. Final reading: 8 grams.",
            "First reading of q43: 1 meter. Final reading: 8 meters.",
            "First reading of q42: 1 meter. Final reading: 8 meters and 9 meters.",
            "First reading of q42: 1 meter. The final reading was not 8 meters.",
            "Only the first reading of q42 was recorded: 1 meter.",
        ] {
            assert_eq!(measurement(&q, other), None, "{other}");
        }
        Ok(())
    }

    #[test]
    fn evidence_and_attribution_survive_option_rotation_but_conflict_abstains() -> Result<()> {
        let model = measurement_weights()?;
        model.validate()?;
        let result = predict(&fixture()?, &model)?;
        assert_eq!(result.answer.as_deref(), Some("The value grew"));
        assert_eq!(result.source_id.as_deref(), Some("s1"));
        let mut rotated = fixture()?;
        rotated.options.rotate_left(1);
        let changed = predict(&rotated, &model)?;
        assert_eq!(changed.answer, result.answer);
        assert_eq!(changed.source_id, result.source_id);
        assert_ne!(changed.choice, result.choice);

        let mut conflicting = fixture()?;
        conflicting.evidence.push(super::Passage {
            id: "s2".into(),
            text: "First reading for q42: 10 meters. Final reading: 3 meters.".into(),
        });
        assert_eq!(predict(&conflicting, &model)?.choice, None);
        let mut blank = fixture()?;
        blank.evidence[0].text.clear();
        assert_eq!(predict(&blank, &model)?.reason, "no_evidence");
        Ok(())
    }

    #[test]
    fn strict_record_comparison_checks_the_named_record_and_quantity_before_using_prose(
    ) -> Result<()> {
        let specialized = |request: &Request| -> Result<Prediction> {
            let question = words(&request.question);
            let options = validated_options(request, &question)?;
            compare_record(request, &question, &options)
                .ok_or_else(|| anyhow::anyhow!("expected a specialized prediction"))
        };
        let mut request = fixture()?;
        assert_eq!(specialized(&request)?.reason, "measurement_comparison");
        assert_eq!(specialized(&request)?.source_id.as_deref(), Some("s1"));
        for document in [
            "First reading for q42: 1 gram. Final reading: 8 grams.",
            "First reading for q42: 1 meter. Final reading for q49: 8 meters.",
            "First reading for q42: 1 meter. Final reading was expected at 8 meters.",
        ] {
            request.evidence[0].text = document.into();
            assert_eq!(specialized(&request)?.reason, "insufficient_measurements");
        }
        let mut conflict = fixture()?;
        conflict.evidence.push(super::Passage {
            id: "s2".into(),
            text: "First reading for tank q42: 8 meters. Final reading: 2 meters.".into(),
        });
        assert_eq!(specialized(&conflict)?.reason, "conflicting_measurements");
        conflict.evidence.reverse();
        assert_eq!(specialized(&conflict)?.reason, "conflicting_measurements");
        conflict.evidence.remove(1);
        assert_eq!(
            specialized(&conflict)?.answer.as_deref(),
            Some("The value dropped")
        );
        Ok(())
    }

    #[test]
    fn using_the_fallback_policy_leaves_literal_answers_to_the_incumbent() -> Result<()> {
        let mut model = measurement_weights()?;
        model.nonliteral_only = true;
        let mut request = fixture()?;
        assert_eq!(predict(&request, &model)?.choice, Some(1));
        request.evidence[0].text.push_str(" The value grew.");
        assert_eq!(predict(&request, &model)?.choice, None);
        Ok(())
    }

    #[test]
    fn malformed_evidence_or_artifact_is_rejected() -> Result<()> {
        let mut request = fixture()?;
        request.evidence.push(super::Passage {
            id: "s1".into(),
            text: "Duplicate evidence ID.".into(),
        });
        assert!(feature_rows(&request).is_err());
        let mut weights = measurement_weights()?;
        weights.scale[0] = 0.0;
        assert!(weights.validate().is_err());
        assert!(spelling_variant("engergy", "energy"));
        assert!(spelling_variant("wheather", "weather"));
        assert!(spelling_variant("powre", "power"));
        assert!(!spelling_variant("camera", "meter"));
        Ok(())
    }
}
