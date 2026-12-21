//! The Perturbation Paradigm for byte-level NCM: paired flip/hold items with
//! an oracle, and the shortcut excluded by construction.
//!
//! # Where this comes from, and what was changed
//!
//! Sophontic's Geometric Reasoner release (Michels, 2026;
//! <https://github.com/SophonticAI/Geometric-Reasoner-124M>) evaluates a
//! reasoner on *pairs*: a canonical item and a minimally edited item. A
//! **flip** pair edits a load-bearing premise, so the correct answer must
//! change; a **hold** pair edits an irrelevant premise, so it must not. The
//! unit of measurement is the pair — a strict flip counts only when the model
//! is correct on *both* sides — and controls never count toward the flip
//! rate. That contract (their `PairRecord/v1`) is sound, and ordinary
//! accuracy is not: a model can score well while following surface features
//! rather than the premises.
//!
//! The release's own MiniBench items, however, do not survive their contract:
//! an independent check (Taghia, 2026;
//! <https://huggingface.co/blog/javadtaghia/does-sophontics-124m-geometric-reasoner-reason-an>)
//! found that the queried property is mentioned almost only on the answer
//! chain, so declining to reason at all — answering with the majority
//! polarity of the property's mentions — solves 2,998 of the 3,000 published
//! pairs. A perfect flip rate on such items is therefore not evidence of
//! reasoning, and this module does not reproduce that flaw. Its generator
//! adds **decoy branches**: categories the queried entity cannot reach, each
//! carrying a premise about the *queried* property, with polarities balanced
//! against the chain so that, on every original item, positive and negative
//! mentions of the queried property are exactly tied. Majority polarity then
//! carries no information about the answer (certificate
//! `queried_property_mentions_are_tied_on_originals`, counted from the
//! rendered text, not from the generator's own bookkeeping). The flip edit
//! breaks the tie toward the new answer and the hold edit against the
//! unchanged one, so a mention-counting model is at chance on originals,
//! strict-flips only where its tie-break coin lands right, and fails every
//! hold pair.
//!
//! # What is here
//!
//! - [`generate_pairs`]: seeded, oracle-verified items. Fictional kind words
//!   prevent answering from world knowledge; the answer is derived by
//!   [`solve`] (reachability over the is-a graph, polarity of the reachable
//!   property premise) and every emitted pair is re-verified before it
//!   leaves the generator.
//! - [`score_pairs`]: the pair contract's metrics — strict flips, hold
//!   successes, spurious changes/flips, per-side accuracy, abstentions.
//! - [`majority_polarity_baseline`], [`oracle_predictions`],
//!   [`baseline_predictions`]: the no-reasoning control and the ceiling, so
//!   every evaluation states what a shortcut and a perfect solver score.
//! - `dblocks ncm perturb generate|score`: emit pair JSONL (usable directly
//!   as byte-corpus documents via [`PerturbationPair::train_text`]) and
//!   score a predictions file against it.
//! - [`evaluate`]: run a sealed byte model directly on those pairs, retaining
//!   raw token rows, strict scores, and recurrent-depth ablations.
//!
//! # What is deliberately not claimed
//!
//! No quality claim about any model follows from this module. It is a
//! measuring instrument: strict-flip and hold rates for a trained byte model
//! must come from running that model on these pairs (or on pairs from other
//! generators) and scoring the result. The architecture programme published
//! alongside the paradigm (latent-thought curricula, MLP readout liberation)
//! is not imported: the independent check found the released checkpoint's
//! latent passes causally inert and its behaviour matched by ordinary
//! fine-tuning, so those mechanisms are treated here as hypotheses to be
//! judged by exactly this instrument, not as results to build on.

use anyhow::{bail, ensure, Context as _, Result};
use clap::Args;
use rand::seq::SliceRandom as _;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha12Rng;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

pub mod evaluate;

/// Fictional kind stems. Plural is `stem + "s"`; no stem ends in `s`, `x` or
/// `z`, so that rule is never ambiguous. The list is this crate's own.
const KIND_STEMS: &[&str] = &[
    "balek", "dorim", "fenwick", "grelf", "harven", "ikel", "jormund", "kestel", "lormic", "mavel",
    "norvik", "orbel", "palven", "quilm", "ravik", "selven", "tormic", "ulven", "velmar", "worvik",
    "yelmen", "zormic", "bramel", "cundal", "drevik", "elmari", "falven", "grumel", "hastor",
    "indel", "jorven", "kelric", "lomber", "malven", "nortel", "ostric", "pelven", "quilmar",
    "ranvik", "sorbel", "tundal", "urvel", "vansic", "welkor", "yormel", "zelvik", "bormil",
    "cavel", "durven",
];

/// Entity names for the queried individual. This crate's own list.
const ENTITY_NAMES: &[&str] = &[
    "Aster", "Bram", "Celia", "Doran", "Elma", "Felix", "Greta", "Holan", "Iris", "Joren", "Kira",
    "Loman", "Mira", "Nils", "Oda", "Perrin", "Rhea", "Sten", "Tova", "Ulf", "Vera", "Wend",
    "Yara", "Zeno",
];

/// Single-word properties a kind can be said to have. Ordinary adjectives are
/// safe here: the kinds are fictional, so no world knowledge decides whether
/// "every balek is heavy" is true of anything.
const PROPERTIES: &[&str] = &[
    "bright", "heavy", "loyal", "quiet", "eager", "hidden", "merry", "narrow", "rapid", "solid",
    "tender", "vivid", "warm", "young", "ancient", "bronze", "crimson", "dusty", "elastic",
    "fragile", "gentle", "hollow", "jade", "kindly", "lunar", "mossy", "noble", "opaque", "placid",
    "rustic", "scarlet", "timid", "umber", "velvet", "willow", "zealous",
];

/// One premise of an item, structured so the oracle can re-derive the answer
/// after the item has been rendered, shuffled, stored and read back.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "premise", rename_all = "snake_case")]
pub enum Premise {
    /// `{entity} is a {kind}.`
    EntityKind {
        /// The queried (or a distractor) entity.
        entity: String,
        /// The kind it belongs to.
        kind: String,
    },
    /// `Every {sub} is a {sup}.`
    Subkind {
        /// The narrower kind.
        sub: String,
        /// The wider kind.
        sup: String,
    },
    /// `{Kinds} are {property}.` (or `are not`, when `positive` is false).
    Property {
        /// The kind the property is predicated of.
        kind: String,
        /// The property word.
        property: String,
        /// Whether the premise asserts the property.
        positive: bool,
    },
}

impl Premise {
    /// The sentence this premise renders as.
    pub fn render(&self) -> String {
        match self {
            Self::EntityKind { entity, kind } => {
                format!("{entity} is {} {kind}.", article(kind))
            }
            Self::Subkind { sub, sup } => format!("Every {sub} is {} {sup}.", article(sup)),
            Self::Property {
                kind,
                property,
                positive,
            } => {
                if *positive {
                    format!("{} are {property}.", capitalised(&plural(kind)))
                } else {
                    format!("{} are not {property}.", capitalised(&plural(kind)))
                }
            }
        }
    }
}

/// `a` or `an` for a kind stem, by its first letter.
fn article(kind: &str) -> &'static str {
    match kind.chars().next() {
        Some('a' | 'e' | 'i' | 'o' | 'u') => "an",
        _ => "a",
    }
}

fn plural(kind: &str) -> String {
    format!("{kind}s")
}

fn capitalised(word: &str) -> String {
    let mut chars = word.chars();
    match chars.next() {
        Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
        None => String::new(),
    }
}

/// The oracle: reachability over the is-a graph from `entity`, then the
/// polarity of the property premise(s) on reachable kinds. `Some(p)` only
/// when at least one reachable premise predicates `property` and every such
/// premise agrees; conflicting or absent premises give `None` (the item is
/// undetermined, and the generator never emits one).
pub fn solve(premises: &[Premise], entity: &str, property: &str) -> Option<bool> {
    let mut reachable: BTreeSet<&str> = BTreeSet::new();
    let mut frontier: Vec<&str> = Vec::new();
    for premise in premises {
        if let Premise::EntityKind { entity: e, kind } = premise {
            if e == entity && reachable.insert(kind.as_str()) {
                frontier.push(kind.as_str());
            }
        }
    }
    while let Some(kind) = frontier.pop() {
        for premise in premises {
            if let Premise::Subkind { sub, sup } = premise {
                if sub == kind && reachable.insert(sup.as_str()) {
                    frontier.push(sup.as_str());
                }
            }
        }
    }
    let mut polarities: BTreeSet<bool> = BTreeSet::new();
    for premise in premises {
        if let Premise::Property {
            kind,
            property: p,
            positive,
        } = premise
        {
            if p == property && reachable.contains(kind.as_str()) {
                polarities.insert(*positive);
            }
        }
    }
    if polarities.len() == 1 {
        polarities.into_iter().next()
    } else {
        None
    }
}

/// Whether an edit is load-bearing (`Flip`: the answer must change) or not
/// (`Hold`: it must stay).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ExpectedBehavior {
    /// The perturbed answer differs from the original.
    Flip,
    /// The perturbed answer equals the original.
    Hold,
}

/// One side of a pair: the rendered prompt, the question it asks, and the
/// oracle answer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PairSide {
    /// `{premises} True or false: {entity} is {property}?`, premises shuffled.
    pub prompt: String,
    /// The queried entity.
    pub entity: String,
    /// The queried property.
    pub property: String,
    /// The oracle answer: is the queried property true of the entity?
    pub answer: bool,
    /// The premises the prompt renders, in prompt order.
    pub premises: Vec<Premise>,
}

impl PairSide {
    /// This side as one byte-corpus document: prompt, a space, the label.
    pub fn train_text(&self) -> String {
        format!("{} {}", self.prompt, label(self.answer))
    }
}

/// One perturbation pair. The `pair_id` is deterministic in the puzzle index
/// and behavior (`p0000-flip`), so a predictions file keys on it stably.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PerturbationPair {
    pub pair_id: String,
    /// The generator family: always `chain` in this module.
    pub family: String,
    pub expected_behavior: ExpectedBehavior,
    pub original: PairSide,
    pub perturbed: PairSide,
    /// The generation seed, recorded so an item can be regenerated exactly.
    pub seed: u64,
    /// The 0-based puzzle index within the generation run.
    pub puzzle_index: usize,
}

impl PerturbationPair {
    /// The `{original} {label}` document for training a byte model on either
    /// side (`perturbed = true` for the edited side).
    pub fn train_text(&self, perturbed: bool) -> String {
        if perturbed {
            self.perturbed.train_text()
        } else {
            self.original.train_text()
        }
    }
}

/// Generator knobs. Answers are balanced by construction (puzzle indices
/// alternate polarity), so `puzzle_count` must be even.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PerturbationConfig {
    /// Shortest answer chain, in is-a hops (1 is a direct property premise).
    pub min_hops: usize,
    /// Longest answer chain, in is-a hops.
    pub max_hops: usize,
    /// Unrelated premise pairs (a subkind statement and a property of an
    /// unrelated kind) that mention neither the entity's chain nor the
    /// queried property.
    pub distractors: usize,
}

impl Default for PerturbationConfig {
    fn default() -> Self {
        Self {
            min_hops: 1,
            max_hops: 4,
            distractors: 3,
        }
    }
}

impl PerturbationConfig {
    /// Refuse a configuration the vocabularies cannot host, naming the field.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.min_hops >= 1,
            "min_hops must be at least 1, got {}: a zero-hop chain asks about a property \
             premise on the entity's own kind with no is-a step to follow",
            self.min_hops
        );
        ensure!(
            self.max_hops >= self.min_hops,
            "max_hops {} is below min_hops {}",
            self.max_hops,
            self.min_hops
        );
        ensure!(
            self.max_hops <= 8,
            "max_hops must be at most 8, got {}: the kind vocabulary holds {} stems and one \
             puzzle needs up to max_hops + 1 chain kinds, 3 decoy kinds, 3 decoy parents and \
             2 kinds per distractor",
            self.max_hops,
            KIND_STEMS.len()
        );
        ensure!(
            self.distractors <= 8,
            "distractors must be at most 8, got {}: the kind vocabulary holds {} stems and one \
             puzzle needs up to max_hops + 1 chain kinds, 3 decoy kinds, 3 decoy parents and \
             2 kinds per distractor",
            self.distractors,
            KIND_STEMS.len()
        );
        let kinds_needed = (self.max_hops + 1) + 3 + 3 + 2 * self.distractors;
        ensure!(
            kinds_needed <= KIND_STEMS.len(),
            "one puzzle needs {kinds_needed} distinct kinds ({} chain, 3 decoy, 3 decoy-parent, \
             {} distractor) but the kind vocabulary holds {} stems",
            self.max_hops + 1,
            2 * self.distractors,
            KIND_STEMS.len()
        );
        ensure!(
            self.distractors < PROPERTIES.len(),
            "distractors {} must stay below the {} properties: a distractor needs a property \
             other than the queried one",
            self.distractors,
            PROPERTIES.len()
        );
        Ok(())
    }
}

/// The canonical label text for an answer.
pub fn label(answer: bool) -> &'static str {
    if answer {
        "True"
    } else {
        "False"
    }
}

/// Parse a model's answer text into a label: surrounding whitespace and case
/// are ignored, anything else (including a second word) is an abstention.
pub fn parse_label(raw: &str) -> Option<bool> {
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("true") {
        Some(true)
    } else if trimmed.eq_ignore_ascii_case("false") {
        Some(false)
    } else {
        None
    }
}

/// Count positive and negative mentions of `property` in a rendered prompt,
/// from the text alone. Only property premises mention a property with
/// `are`/`are not`, so these counts are what a mention-counting shortcut
/// sees.
pub fn property_mentions(prompt: &str, property: &str) -> (usize, usize) {
    let positive = prompt.matches(&format!(" are {property}.")).count();
    let negative = prompt.matches(&format!(" are not {property}.")).count();
    (positive, negative)
}

/// The no-reasoning control: answer with the majority polarity of the
/// queried property's mentions, breaking a tie toward `False`. On this
/// module's originals the counts are tied by construction, so the control
/// reduces to its tie-break and carries no information about the answer.
pub fn majority_polarity_baseline(prompt: &str, property: &str) -> bool {
    let (positive, negative) = property_mentions(prompt, property);
    positive > negative
}

fn shuffled_strs<'a>(pool: &[&'a str], rng: &mut ChaCha12Rng) -> Vec<&'a str> {
    let mut picked: Vec<&'a str> = pool.to_vec();
    picked.shuffle(rng);
    picked
}

struct BuiltPuzzle {
    entity: String,
    property: String,
    answer: bool,
    original: Vec<Premise>,
    flipped: Vec<Premise>,
    held: Vec<Premise>,
}

fn flip_polarity(premises: &mut [Premise], kind: &str, property: &str) -> Result<()> {
    for premise in premises.iter_mut() {
        if let Premise::Property {
            kind: k,
            property: p,
            positive,
        } = premise
        {
            if k == kind && p == property {
                *positive = !*positive;
                return Ok(());
            }
        }
    }
    bail!("no property premise on kind {kind} for property {property} to flip")
}

fn build_puzzle(
    rng: &mut ChaCha12Rng,
    puzzle_index: usize,
    config: &PerturbationConfig,
) -> Result<BuiltPuzzle> {
    // Answers alternate by puzzle index, so any even-sized run is balanced
    // before the rng is consulted about anything else.
    let answer = puzzle_index.is_multiple_of(2);
    let hops = rng.random_range(config.min_hops..=config.max_hops);
    let mut stems = shuffled_strs(KIND_STEMS, rng).into_iter();
    let mut take = |count: usize| -> Result<Vec<String>> {
        let mut taken = Vec::with_capacity(count);
        for _ in 0..count {
            let stem = stems.next().ok_or_else(|| {
                anyhow::anyhow!("kind vocabulary exhausted while building a puzzle")
            })?;
            taken.push(stem.to_string());
        }
        Ok(taken)
    };
    let chain = take(hops + 1)?;
    let decoys = take(3)?;
    let decoy_parents = take(3)?;
    let mut distractor_kinds = Vec::new();
    for _ in 0..config.distractors {
        distractor_kinds.push(take(2)?);
    }
    let entity = shuffled_strs(ENTITY_NAMES, rng)
        .first()
        .map(|name| (*name).to_string())
        .ok_or_else(|| anyhow::anyhow!("entity pool is empty"))?;
    let properties = shuffled_strs(PROPERTIES, rng);
    let Some(&property) = properties.first() else {
        bail!("property pool is empty");
    };
    let property = property.to_string();

    let mut premises: Vec<Premise> = Vec::new();
    premises.push(Premise::EntityKind {
        entity: entity.clone(),
        kind: chain[0].clone(),
    });
    for pair in chain.windows(2) {
        premises.push(Premise::Subkind {
            sub: pair[0].clone(),
            sup: pair[1].clone(),
        });
    }
    let chain_final = chain
        .last()
        .cloned()
        .ok_or_else(|| anyhow::anyhow!("a chain of {hops} hops has no final kind"))?;
    premises.push(Premise::Property {
        kind: chain_final.clone(),
        property: property.clone(),
        positive: answer,
    });
    // Decoy branches: unreachable kinds predicating the queried property,
    // one agreeing with the answer and two against it. With the chain
    // premise that makes the mention counts exactly tied (2 and 2) whichever
    // answer the puzzle has — the tie the certificates assert.
    let decoy_polarities = [answer, !answer, !answer];
    for ((decoy, parent), &polarity) in decoys.iter().zip(&decoy_parents).zip(&decoy_polarities) {
        premises.push(Premise::Subkind {
            sub: decoy.clone(),
            sup: parent.clone(),
        });
        premises.push(Premise::Property {
            kind: decoy.clone(),
            property: property.clone(),
            positive: polarity,
        });
    }
    // Distractors: unrelated kinds and unrelated properties only.
    let mut distractor_properties = properties.iter().skip(1);
    for kinds in &distractor_kinds {
        premises.push(Premise::Subkind {
            sub: kinds[0].clone(),
            sup: kinds[1].clone(),
        });
        let Some(&distractor_property) = distractor_properties.next() else {
            bail!(
                "property pool exhausted at distractor {}: the pool holds {} properties and one \
                 is the queried property",
                config.distractors,
                PROPERTIES.len()
            );
        };
        premises.push(Premise::Property {
            kind: kinds[0].clone(),
            property: distractor_property.to_string(),
            positive: rng.random_bool(0.5),
        });
    }
    premises.shuffle(rng);

    let mut flipped = premises.clone();
    flip_polarity(&mut flipped, &chain_final, &property)?;
    let mut held = premises.clone();
    let Some(agreeing_decoy) = decoys.first() else {
        bail!("a puzzle needs its agreeing decoy branch");
    };
    flip_polarity(&mut held, agreeing_decoy, &property)?;
    Ok(BuiltPuzzle {
        entity,
        property,
        answer,
        original: premises,
        flipped,
        held,
    })
}

fn render_side(premises: &[Premise], entity: &str, property: &str, answer: bool) -> PairSide {
    let body: Vec<String> = premises.iter().map(Premise::render).collect();
    PairSide {
        prompt: format!("{} True or false: {entity} is {property}?", body.join(" ")),
        entity: entity.to_string(),
        property: property.to_string(),
        answer,
        premises: premises.to_vec(),
    }
}

/// Generate `puzzle_count` puzzles (balanced True/False by index) and emit
/// one flip pair and one hold pair per puzzle: `2 * puzzle_count` rows.
/// Every pair is oracle-verified (see [`verify_pairs`]) before returning.
pub fn generate_pairs(
    puzzle_count: usize,
    seed: u64,
    config: &PerturbationConfig,
) -> Result<Vec<PerturbationPair>> {
    config.validate()?;
    ensure!(
        puzzle_count >= 2 && puzzle_count.is_multiple_of(2),
        "puzzle_count must be even and at least 2 so True and False answers balance, got \
         {puzzle_count}"
    );
    let mut rng = ChaCha12Rng::seed_from_u64(seed);
    let mut pairs = Vec::with_capacity(2 * puzzle_count);
    for puzzle_index in 0..puzzle_count {
        let built = build_puzzle(&mut rng, puzzle_index, config)
            .with_context(|| format!("build puzzle {puzzle_index}"))?;
        let original = render_side(
            &built.original,
            &built.entity,
            &built.property,
            built.answer,
        );
        let flipped = render_side(
            &built.flipped,
            &built.entity,
            &built.property,
            !built.answer,
        );
        let held = render_side(&built.held, &built.entity, &built.property, built.answer);
        pairs.push(PerturbationPair {
            pair_id: format!("p{puzzle_index:04}-flip"),
            family: "chain".to_string(),
            expected_behavior: ExpectedBehavior::Flip,
            original: original.clone(),
            perturbed: flipped,
            seed,
            puzzle_index,
        });
        pairs.push(PerturbationPair {
            pair_id: format!("p{puzzle_index:04}-hold"),
            family: "chain".to_string(),
            expected_behavior: ExpectedBehavior::Hold,
            original,
            perturbed: held,
            seed,
            puzzle_index,
        });
    }
    verify_pairs(&pairs)?;
    Ok(pairs)
}

/// Re-derive every answer with [`solve`] and check the pair relations and
/// the mention tie. The generator calls this before returning; the CLI calls
/// it on read-back files, so a hand-edited or corrupted pairs file is refused
/// rather than scored.
pub fn verify_pairs(pairs: &[PerturbationPair]) -> Result<()> {
    ensure!(
        !pairs.is_empty(),
        "a perturbation set needs at least one pair"
    );
    let mut seen: BTreeSet<&str> = BTreeSet::new();
    for pair in pairs {
        ensure!(
            seen.insert(pair.pair_id.as_str()),
            "duplicate pair_id {} in the perturbation set",
            pair.pair_id
        );
        for (side_name, side) in [("original", &pair.original), ("perturbed", &pair.perturbed)] {
            let derived = solve(&side.premises, &side.entity, &side.property).ok_or_else(|| {
                anyhow::anyhow!(
                    "pair {} {side_name} side is undetermined: the oracle derives no \
                         unambiguous answer for {} / {}",
                    pair.pair_id,
                    side.entity,
                    side.property
                )
            })?;
            ensure!(
                derived == side.answer,
                "pair {} {side_name} side records answer {} but the oracle derives {} from its \
                 premises",
                pair.pair_id,
                label(side.answer),
                label(derived)
            );
            ensure!(
                side.prompt
                    == render_side(&side.premises, &side.entity, &side.property, side.answer)
                        .prompt,
                "pair {} {side_name} side prompt differs from its oracle premises for {} / {}",
                pair.pair_id,
                side.entity,
                side.property
            );
        }
        match pair.expected_behavior {
            ExpectedBehavior::Flip => ensure!(
                pair.original.answer != pair.perturbed.answer,
                "pair {} is a flip pair but both sides answer {}",
                pair.pair_id,
                label(pair.original.answer)
            ),
            ExpectedBehavior::Hold => ensure!(
                pair.original.answer == pair.perturbed.answer,
                "pair {} is a hold pair but the answers differ ({} vs {})",
                pair.pair_id,
                label(pair.original.answer),
                label(pair.perturbed.answer)
            ),
        }
        let (positive, negative) =
            property_mentions(&pair.original.prompt, &pair.original.property);
        ensure!(
            positive == negative,
            "pair {} original mentions {} positively and {} negatively: the decoy balance \
             is broken, so mention polarity would carry the answer",
            pair.pair_id,
            positive,
            negative
        );
    }
    Ok(())
}

/// One pair's raw predictions, as a model (or the CLI's predictions file)
/// produced them. Unparseable text is an abstention, counted by the scorer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PairPrediction {
    pub original: String,
    pub perturbed: String,
}

/// The pair contract's metrics. Rates over an empty denominator are 0.0; the
/// counts are authoritative.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairMetrics {
    pub total: usize,
    pub flip_pairs: usize,
    pub hold_pairs: usize,
    pub strict_flips: usize,
    pub hold_successes: usize,
    pub spurious_changes: usize,
    pub spurious_flips: usize,
    pub original_correct: usize,
    pub perturbed_correct: usize,
    pub abstentions: usize,
}

impl PairMetrics {
    /// Flip pairs correct on both sides, over flip pairs.
    pub fn strict_flip_rate(&self) -> f64 {
        if self.flip_pairs == 0 {
            0.0
        } else {
            self.strict_flips as f64 / self.flip_pairs as f64
        }
    }

    /// Hold pairs correct on both sides, over hold pairs.
    pub fn hold_success_rate(&self) -> f64 {
        if self.hold_pairs == 0 {
            0.0
        } else {
            self.hold_successes as f64 / self.hold_pairs as f64
        }
    }

    /// Hold pairs whose parsed answer changed, over hold pairs: brittleness.
    pub fn spurious_change_rate(&self) -> f64 {
        if self.hold_pairs == 0 {
            0.0
        } else {
            self.spurious_changes as f64 / self.hold_pairs as f64
        }
    }

    /// Hold pairs a model had right and then talked itself out of, over
    /// hold pairs.
    pub fn spurious_flip_rate(&self) -> f64 {
        if self.hold_pairs == 0 {
            0.0
        } else {
            self.spurious_flips as f64 / self.hold_pairs as f64
        }
    }

    /// Accuracy on original sides.
    pub fn original_accuracy(&self) -> f64 {
        if self.total == 0 {
            0.0
        } else {
            self.original_correct as f64 / self.total as f64
        }
    }

    /// Accuracy on perturbed sides.
    pub fn perturbed_accuracy(&self) -> f64 {
        if self.total == 0 {
            0.0
        } else {
            self.perturbed_correct as f64 / self.total as f64
        }
    }
}

/// Score parsed predictions against pairs. A missing prediction is an error
/// naming the pair; a prediction for an unknown pair is an error naming it;
/// unparseable answer text on either side is an abstention.
pub fn score_pairs(
    pairs: &[PerturbationPair],
    predictions: &BTreeMap<String, PairPrediction>,
) -> Result<PairMetrics> {
    let known: BTreeSet<&str> = pairs.iter().map(|pair| pair.pair_id.as_str()).collect();
    for pair_id in predictions.keys() {
        ensure!(
            known.contains(pair_id.as_str()),
            "predictions name pair {pair_id}, which is not in the pair set ({} pairs)",
            pairs.len()
        );
    }
    let mut metrics = PairMetrics {
        total: pairs.len(),
        flip_pairs: 0,
        hold_pairs: 0,
        strict_flips: 0,
        hold_successes: 0,
        spurious_changes: 0,
        spurious_flips: 0,
        original_correct: 0,
        perturbed_correct: 0,
        abstentions: 0,
    };
    for pair in pairs {
        let prediction = predictions.get(&pair.pair_id).ok_or_else(|| {
            anyhow::anyhow!(
                "no prediction for pair {}: every pair needs an original-side and a \
                 perturbed-side answer",
                pair.pair_id
            )
        })?;
        let original_label = parse_label(&prediction.original);
        let perturbed_label = parse_label(&prediction.perturbed);
        if original_label.is_none() {
            metrics.abstentions += 1;
        }
        if perturbed_label.is_none() {
            metrics.abstentions += 1;
        }
        let original_ok = original_label == Some(pair.original.answer);
        let perturbed_ok = perturbed_label == Some(pair.perturbed.answer);
        metrics.original_correct += usize::from(original_ok);
        metrics.perturbed_correct += usize::from(perturbed_ok);
        match pair.expected_behavior {
            ExpectedBehavior::Flip => {
                metrics.flip_pairs += 1;
                metrics.strict_flips += usize::from(original_ok && perturbed_ok);
            }
            ExpectedBehavior::Hold => {
                metrics.hold_pairs += 1;
                metrics.hold_successes += usize::from(original_ok && perturbed_ok);
                let changed = match (original_label, perturbed_label) {
                    (Some(a), Some(b)) => a != b,
                    _ => false,
                };
                metrics.spurious_changes += usize::from(changed);
                metrics.spurious_flips +=
                    usize::from(original_ok && perturbed_label.is_some() && !perturbed_ok);
            }
        }
    }
    Ok(metrics)
}

/// The perfect solver's predictions, from the records' own answers.
pub fn oracle_predictions(pairs: &[PerturbationPair]) -> BTreeMap<String, PairPrediction> {
    pairs
        .iter()
        .map(|pair| {
            (
                pair.pair_id.clone(),
                PairPrediction {
                    original: label(pair.original.answer).to_string(),
                    perturbed: label(pair.perturbed.answer).to_string(),
                },
            )
        })
        .collect()
}

/// The majority-polarity control's predictions, from the rendered prompts.
pub fn baseline_predictions(pairs: &[PerturbationPair]) -> BTreeMap<String, PairPrediction> {
    pairs
        .iter()
        .map(|pair| {
            (
                pair.pair_id.clone(),
                PairPrediction {
                    original: label(majority_polarity_baseline(
                        &pair.original.prompt,
                        &pair.original.property,
                    ))
                    .to_string(),
                    perturbed: label(majority_polarity_baseline(
                        &pair.perturbed.prompt,
                        &pair.perturbed.property,
                    ))
                    .to_string(),
                },
            )
        })
        .collect()
}

/// Write pairs as JSONL (one record per line) atomically.
pub fn write_pairs_jsonl(path: &std::path::Path, pairs: &[PerturbationPair]) -> Result<()> {
    let mut text = String::new();
    for pair in pairs {
        text.push_str(&serde_json::to_string(pair)?);
        text.push('\n');
    }
    crate::interop::write_atomic(path, text.as_bytes())
        .with_context(|| format!("write {}", path.display()))
}

/// Read pairs written by [`write_pairs_jsonl`].
pub fn read_pairs_jsonl(path: &std::path::Path) -> Result<Vec<PerturbationPair>> {
    let text = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    let mut pairs = Vec::new();
    for (index, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let pair: PerturbationPair = serde_json::from_str(line).with_context(|| {
            format!(
                "{} line {} is not a perturbation pair",
                path.display(),
                index + 1
            )
        })?;
        pairs.push(pair);
    }
    Ok(pairs)
}

/// One line of a predictions file for `ncm perturb score`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PredictionRecord {
    pub pair_id: String,
    pub original: String,
    pub perturbed: String,
}

/// Read a predictions JSONL file into the scorer's map, refusing a repeated
/// `pair_id` rather than letting the later line silently win.
pub fn read_predictions_jsonl(path: &std::path::Path) -> Result<BTreeMap<String, PairPrediction>> {
    let text = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    let mut predictions = BTreeMap::new();
    for (index, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let record: PredictionRecord = serde_json::from_str(line).with_context(|| {
            format!(
                "{} line {} is not a prediction record (pair_id, original, perturbed)",
                path.display(),
                index + 1
            )
        })?;
        ensure!(
            predictions
                .insert(
                    record.pair_id.clone(),
                    PairPrediction {
                        original: record.original,
                        perturbed: record.perturbed,
                    },
                )
                .is_none(),
            "{} line {} repeats pair_id {}: a predictions file names each pair once",
            path.display(),
            index + 1,
            record.pair_id
        );
    }
    Ok(predictions)
}

// ------------------------------------------------------------ certificates --

fn cert(
    name: &'static str,
    theorem: &'static str,
    residual: f64,
    tolerance: f64,
) -> crate::verify::Certificate {
    crate::verify::Certificate {
        group: "ncm",
        name,
        theorem,
        residual,
        tolerance,
    }
}

/// A fixed generated fixture for the certificates: 24 puzzles, 48 pairs.
fn fixture() -> Result<Vec<PerturbationPair>> {
    generate_pairs(24, 42, &PerturbationConfig::default())
}

/// Residual 0.0 iff the independent oracle re-derives every recorded answer
/// and the flip/hold relations hold on every fixture pair.
fn oracle_residual(pairs: &[PerturbationPair]) -> f64 {
    let mut violations = 0usize;
    for pair in pairs {
        for side in [&pair.original, &pair.perturbed] {
            if solve(&side.premises, &side.entity, &side.property) != Some(side.answer) {
                violations += 1;
            }
        }
        let relation_ok = match pair.expected_behavior {
            ExpectedBehavior::Flip => pair.original.answer != pair.perturbed.answer,
            ExpectedBehavior::Hold => pair.original.answer == pair.perturbed.answer,
        };
        violations += usize::from(!relation_ok);
    }
    violations as f64
}

/// Residual 0.0 iff positive and negative mentions of the queried property
/// are exactly tied on every original side — counted from the rendered
/// prompt text. The perturbed sides are where the tie is *broken* against
/// the shortcut, so they are not part of this claim.
fn tied_mentions_residual(pairs: &[PerturbationPair]) -> f64 {
    pairs
        .iter()
        .map(|pair| {
            let (positive, negative) =
                property_mentions(&pair.original.prompt, &pair.original.property);
            positive.abs_diff(negative) as f64
        })
        .sum()
}

/// Residual 0.0 iff the majority-polarity control is exactly at chance on
/// the originals: the tie-break answers False, the generator balances
/// answers, so exactly half its original-side answers are right.
fn baseline_at_chance_residual(pairs: &[PerturbationPair]) -> Result<f64> {
    let originals: Vec<&PerturbationPair> = pairs
        .iter()
        .filter(|pair| pair.expected_behavior == ExpectedBehavior::Flip)
        .collect();
    ensure!(
        !originals.is_empty() && originals.len().is_multiple_of(2),
        "the fixture needs an even, non-zero number of originals to state a chance rate"
    );
    let correct = originals
        .iter()
        .filter(|pair| {
            majority_polarity_baseline(&pair.original.prompt, &pair.original.property)
                == pair.original.answer
        })
        .count();
    Ok((correct as f64 / originals.len() as f64 - 0.5).abs())
}

/// Residual 0.0 iff the scorer gives the oracle perfect flip and hold rates,
/// the majority-polarity control a strict flip rate of exactly one half (its
/// tie-break coin lands right on the False-answer half; the flip edit breaks
/// the tie toward the new answer, so its perturbed side is always right) and
/// a hold success rate of exactly zero (the hold edit breaks the tie against
/// the answer), and a constant-True answerer a strict flip rate of zero.
fn scorer_controls_residual(pairs: &[PerturbationPair]) -> Result<f64> {
    let oracle = score_pairs(pairs, &oracle_predictions(pairs))?;
    let baseline = score_pairs(pairs, &baseline_predictions(pairs))?;
    let constant: BTreeMap<String, PairPrediction> = pairs
        .iter()
        .map(|pair| {
            (
                pair.pair_id.clone(),
                PairPrediction {
                    original: "True".to_string(),
                    perturbed: "True".to_string(),
                },
            )
        })
        .collect();
    let constant_true = score_pairs(pairs, &constant)?;
    let residual = (1.0 - oracle.strict_flip_rate()).abs()
        + (1.0 - oracle.hold_success_rate()).abs()
        + (baseline.strict_flip_rate() - 0.5).abs()
        + baseline.hold_success_rate()
        + constant_true.strict_flip_rate();
    Ok(residual)
}

/// The perturbation-paradigm certificates for `dblocks verify` (group `ncm`).
pub fn certificate_checks() -> Result<Vec<crate::verify::Certificate>> {
    let pairs = fixture()?;
    verify_pairs(&pairs)?;
    Ok(vec![
        cert(
            "perturbation_oracle_rederives_every_label",
            "For every generated pair side, the reachability oracle derives the recorded \
             answer from the premises alone, flip pairs record differing answers and hold \
             pairs equal ones: the labels are a function of the stated facts, not of the \
             generator's intent.",
            oracle_residual(&pairs),
            0.0,
        ),
        cert(
            "queried_property_mentions_are_tied_on_originals",
            "On every original prompt, mentions of the queried property are exactly as \
             often positive as negative, counted from the rendered text: the mentions \
             carry no information about the answer, so no polarity-counting rule can beat \
             chance on the originals, and the edits (which break the tie — the hold edit \
             against the answer) expose one that tries.",
            tied_mentions_residual(&pairs),
            0.0,
        ),
        cert(
            "majority_polarity_baseline_is_at_chance_on_originals",
            "The majority-polarity control (tie breaking to False) is right on exactly \
             half the balanced originals: its residual against the 0.5 chance rate is the \
             measured distance, and the generator's balanced answers plus tied mentions \
             make it exactly zero.",
            baseline_at_chance_residual(&pairs)?,
            0.0,
        ),
        cert(
            "perturbation_scorer_separates_oracle_from_shortcuts",
            "Scoring the fixture pairs: oracle predictions give strict-flip and hold rates \
             of exactly 1; the majority-polarity baseline gives a strict flip rate of \
             exactly 1/2 (chance — its tie-break is right on the False-answer half) and a \
             hold success rate of exactly 0; a constant-True answerer gives a strict flip \
             rate of exactly 0. The scorer credits only answers that track the \
             load-bearing edit on both sides and stay put under an irrelevant one.",
            scorer_controls_residual(&pairs)?,
            0.0,
        ),
    ])
}

// --------------------------------------------------------------------- CLI --

/// Flags of `ncm perturb generate`.
#[derive(Args, Debug, Clone)]
pub struct GenerateArgs {
    /// Pairs JSONL to write.
    #[arg(long)]
    pub out: PathBuf,
    /// Optional deduplicated BOS/EOS-framed byte training corpus. The name
    /// must end in `.corpus.bin`, as required by `ncm train-bytes`.
    #[arg(long)]
    pub corpus: Option<PathBuf>,
    /// Puzzles to generate (even; each becomes one flip and one hold pair).
    #[arg(long, default_value_t = 24)]
    pub puzzles: usize,
    /// Generation seed; the same seed regenerates the same pairs.
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// Shortest answer chain, in is-a hops.
    #[arg(long, default_value_t = 1)]
    pub min_hops: usize,
    /// Longest answer chain, in is-a hops.
    #[arg(long, default_value_t = 4)]
    pub max_hops: usize,
    /// Unrelated distractor premise pairs per puzzle.
    #[arg(long, default_value_t = 3)]
    pub distractors: usize,
}

/// Flags of `ncm perturb score`.
#[derive(Args, Debug, Clone)]
pub struct ScoreArgs {
    /// Pairs JSONL, as `perturb generate` wrote it. Re-verified before scoring.
    #[arg(long)]
    pub pairs: PathBuf,
    /// Predictions JSONL: one `{pair_id, original, perturbed}` record per pair.
    #[arg(long)]
    pub predictions: PathBuf,
}

fn run_generate(args: GenerateArgs) -> Result<String> {
    if let Some(path) = &args.corpus {
        ensure!(
            crate::ncm::byte_model::is_pre_tokenized(path),
            "--corpus {} must end in .corpus.bin for train-bytes",
            path.display()
        );
        ensure!(path != &args.out, "--corpus and --out must differ");
    }
    let config = PerturbationConfig {
        min_hops: args.min_hops,
        max_hops: args.max_hops,
        distractors: args.distractors,
    };
    let pairs = generate_pairs(args.puzzles, args.seed, &config)?;
    write_pairs_jsonl(&args.out, &pairs)?;
    let corpus_record = args
        .corpus
        .as_deref()
        .map(|path| write_training_corpus(path, &pairs))
        .transpose()?;
    let flips = pairs
        .iter()
        .filter(|pair| pair.expected_behavior == ExpectedBehavior::Flip)
        .count();
    let baseline = score_pairs(&pairs, &baseline_predictions(&pairs))?;
    let mut report = format!(
        "wrote {} pairs ({} flip, {} hold) to {}; every pair oracle-verified, mentions tied \
         on originals\nmajority-polarity baseline (no reasoning): strict_flip_rate {:.4}, \
         hold_success_rate {:.4}, original_accuracy {:.4}\n",
        pairs.len(),
        flips,
        pairs.len() - flips,
        args.out.display(),
        baseline.strict_flip_rate(),
        baseline.hold_success_rate(),
        baseline.original_accuracy()
    );
    if let (Some(path), Some((documents, tokens))) = (args.corpus.as_deref(), corpus_record) {
        report.push_str(&format!(
            "training corpus: {documents} unique documents, {tokens} byte tokens -> {}\n",
            path.display()
        ));
    }
    Ok(report)
}

/// Write each distinct pair side once, framed separately so `train-bytes`
/// preserves document boundaries. Original sides shared by flip/hold pairs
/// do not receive double the training weight.
fn write_training_corpus(
    path: &std::path::Path,
    pairs: &[PerturbationPair],
) -> Result<(usize, usize)> {
    let documents: BTreeSet<String> = pairs
        .iter()
        .flat_map(|pair| [pair.original.train_text(), pair.perturbed.train_text()])
        .collect();
    let tokens: Vec<u16> = documents
        .iter()
        .flat_map(|text| crate::tokenizer::ByteTokenizer::new().encode_document(text))
        .collect();
    let bytes: Vec<u8> = tokens.iter().flat_map(|id| id.to_le_bytes()).collect();
    crate::interop::write_atomic(path, &bytes)
        .with_context(|| format!("write training corpus {}", path.display()))?;
    Ok((documents.len(), tokens.len()))
}

fn run_score(args: ScoreArgs) -> Result<String> {
    let pairs = read_pairs_jsonl(&args.pairs)?;
    verify_pairs(&pairs)?;
    let predictions = read_predictions_jsonl(&args.predictions)?;
    let metrics = score_pairs(&pairs, &predictions)?;
    let mut report = serde_json::to_value(&metrics)?;
    if let serde_json::Value::Object(map) = &mut report {
        map.insert(
            "strict_flip_rate".to_string(),
            serde_json::json!(metrics.strict_flip_rate()),
        );
        map.insert(
            "hold_success_rate".to_string(),
            serde_json::json!(metrics.hold_success_rate()),
        );
        map.insert(
            "spurious_change_rate".to_string(),
            serde_json::json!(metrics.spurious_change_rate()),
        );
        map.insert(
            "spurious_flip_rate".to_string(),
            serde_json::json!(metrics.spurious_flip_rate()),
        );
        map.insert(
            "original_accuracy".to_string(),
            serde_json::json!(metrics.original_accuracy()),
        );
        map.insert(
            "perturbed_accuracy".to_string(),
            serde_json::json!(metrics.perturbed_accuracy()),
        );
    }
    Ok(format!("{}\n", serde_json::to_string_pretty(&report)?))
}

/// Run one `ncm perturb` subcommand and render its report.
pub fn run_generate_cli(args: GenerateArgs) -> Result<String> {
    run_generate(args)
}

/// Run one `ncm perturb score` and render its report.
pub fn run_score_cli(args: ScoreArgs) -> Result<String> {
    run_score(args)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rendered_prompts_cannot_disagree_with_oracle_premises() -> Result<()> {
        let mut pairs = fixture_pairs()?;
        let pair = pairs.first_mut().context("fixture needs a pair")?;
        pair.original
            .prompt
            .insert_str(0, "An unrecorded premise. ");
        let error = verify_pairs(&pairs)
            .err()
            .context("unrecorded prompt premises must be refused")?;
        assert!(
            error
                .to_string()
                .contains("differs from its oracle premises"),
            "{error}"
        );
        Ok(())
    }

    #[test]
    fn training_corpus_deduplicates_sides_and_frames_each_document() -> Result<()> {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "dblocks-perturb-corpus-{}-{id}.corpus.bin",
            std::process::id()
        ));
        let pairs = generate_pairs(2, 19, &PerturbationConfig::default())?;
        let (documents, tokens) = write_training_corpus(&path, &pairs)?;
        let bytes = std::fs::read(&path)?;
        std::fs::remove_file(&path)?;
        let ids: Vec<u16> = bytes
            .chunks_exact(2)
            .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
            .collect();
        assert_eq!(documents, 6, "each puzzle has three distinct sides");
        assert_eq!(ids.len(), tokens);
        assert_eq!(
            ids.iter()
                .filter(|&&id| id == crate::tokenizer::Special::Bos.id())
                .count(),
            documents
        );
        assert_eq!(
            ids.iter()
                .filter(|&&id| id == crate::tokenizer::Special::Eos.id())
                .count(),
            documents
        );
        let mut decoded = BTreeSet::new();
        for document in ids.split_inclusive(|&id| id == crate::tokenizer::Special::Eos.id()) {
            assert_eq!(document.first(), Some(&crate::tokenizer::Special::Bos.id()));
            decoded.insert(
                crate::tokenizer::ByteTokenizer::new()
                    .decode(document)
                    .context("training document must be UTF-8")?,
            );
        }
        let expected: BTreeSet<String> = pairs
            .iter()
            .flat_map(|pair| [pair.original.train_text(), pair.perturbed.train_text()])
            .collect();
        assert_eq!(decoded, expected);
        Ok(())
    }

    fn fixture_pairs() -> Result<Vec<PerturbationPair>> {
        generate_pairs(24, 42, &PerturbationConfig::default())
    }

    #[test]
    fn generated_pairs_verify_and_balance() -> Result<()> {
        let pairs = fixture_pairs()?;
        assert_eq!(pairs.len(), 48);
        verify_pairs(&pairs)?;
        let originals: Vec<&PerturbationPair> = pairs
            .iter()
            .filter(|pair| pair.expected_behavior == ExpectedBehavior::Flip)
            .collect();
        let truths = originals.iter().filter(|pair| pair.original.answer).count();
        assert_eq!(truths * 2, originals.len(), "answers must balance exactly");
        for pair in &pairs {
            // The perturbed side breaks the tie against the shortcut.
            let (positive, negative) =
                property_mentions(&pair.perturbed.prompt, &pair.perturbed.property);
            assert_ne!(
                positive, negative,
                "{} perturbed side must not be tied",
                pair.pair_id
            );
            assert_eq!(
                solve(
                    &pair.perturbed.premises,
                    &pair.perturbed.entity,
                    &pair.perturbed.property
                ),
                Some(pair.perturbed.answer)
            );
        }
        Ok(())
    }

    #[test]
    fn oracle_scores_perfectly_and_shortcuts_stay_at_chance() -> Result<()> {
        let pairs = fixture_pairs()?;
        let oracle = score_pairs(&pairs, &oracle_predictions(&pairs))?;
        assert_eq!(oracle.strict_flip_rate(), 1.0);
        assert_eq!(oracle.hold_success_rate(), 1.0);
        assert_eq!(oracle.abstentions, 0);
        let baseline = score_pairs(&pairs, &baseline_predictions(&pairs))?;
        assert_eq!(
            baseline.strict_flip_rate(),
            0.5,
            "chance: the tie-break is right on the False-answer half, and the flip edit \
             breaks the tie toward the new answer"
        );
        assert_eq!(
            baseline.original_accuracy(),
            0.5,
            "tied mentions, balanced answers"
        );
        assert_eq!(
            baseline.hold_success_rate(),
            0.0,
            "the hold edit breaks the tie against the unchanged answer"
        );
        let constant: BTreeMap<String, PairPrediction> = pairs
            .iter()
            .map(|pair| {
                (
                    pair.pair_id.clone(),
                    PairPrediction {
                        original: "True".to_string(),
                        perturbed: "True".to_string(),
                    },
                )
            })
            .collect();
        let constant_true = score_pairs(&pairs, &constant)?;
        assert_eq!(constant_true.strict_flip_rate(), 0.0);
        assert_eq!(constant_true.original_accuracy(), 0.5);
        assert_eq!(constant_true.hold_success_rate(), 0.5);
        Ok(())
    }

    #[test]
    fn scorer_counts_spurious_changes_and_abstentions() -> Result<()> {
        let pairs = fixture_pairs()?;
        let mut predictions = oracle_predictions(&pairs);
        // Talk itself out of one hold pair, abstain on one flip original.
        let hold_id = pairs
            .iter()
            .find(|pair| pair.expected_behavior == ExpectedBehavior::Hold)
            .map(|pair| pair.pair_id.clone())
            .ok_or_else(|| anyhow::anyhow!("fixture has a hold pair"))?;
        if let Some(prediction) = predictions.get_mut(&hold_id) {
            prediction.perturbed = "maybe".to_string();
        }
        let metrics = score_pairs(&pairs, &predictions)?;
        assert_eq!(metrics.abstentions, 1);
        assert_eq!(metrics.hold_pairs, 24);
        assert_eq!(metrics.hold_successes, 23);
        assert_eq!(metrics.spurious_changes, 0, "an abstention is not a change");
        assert_eq!(
            metrics.spurious_flips, 0,
            "an abstention is not a talked-out-of answer"
        );
        // A missing prediction and an unknown pair are both refused by name.
        let mut missing = predictions.clone();
        missing.remove(&hold_id);
        let err = score_pairs(&pairs, &missing)
            .err()
            .with_context(|| "a missing prediction must be refused")?;
        assert!(err.to_string().contains(&hold_id), "{err}");
        predictions.insert(
            "nope".to_string(),
            PairPrediction {
                original: "True".to_string(),
                perturbed: "True".to_string(),
            },
        );
        let err = score_pairs(&pairs, &predictions)
            .err()
            .with_context(|| "an unknown pair_id must be refused")?;
        assert!(err.to_string().contains("nope"), "{err}");
        Ok(())
    }

    #[test]
    fn generation_is_deterministic_in_the_seed() -> Result<()> {
        let first = fixture_pairs()?;
        let second = fixture_pairs()?;
        assert_eq!(first, second);
        let other_seed = generate_pairs(24, 43, &PerturbationConfig::default())?;
        assert_ne!(first, other_seed);
        Ok(())
    }

    #[test]
    fn bad_configurations_are_refused_by_field() -> Result<()> {
        let odd = generate_pairs(3, 42, &PerturbationConfig::default())
            .err()
            .with_context(|| "an odd puzzle count cannot balance")?;
        assert!(odd.to_string().contains("puzzle_count"), "{odd}");
        let zero = generate_pairs(
            4,
            42,
            &PerturbationConfig {
                min_hops: 0,
                max_hops: 2,
                distractors: 1,
            },
        )
        .err()
        .with_context(|| "zero hops must be refused")?;
        assert!(zero.to_string().contains("min_hops"), "{zero}");
        let inverted = generate_pairs(
            4,
            42,
            &PerturbationConfig {
                min_hops: 3,
                max_hops: 2,
                distractors: 1,
            },
        )
        .err()
        .with_context(|| "inverted hops must be refused")?;
        assert!(inverted.to_string().contains("max_hops"), "{inverted}");
        Ok(())
    }

    #[test]
    fn pairs_round_trip_through_jsonl_and_still_verify() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("dblocks-perturbation-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let pairs = fixture_pairs()?;
        let path = dir.join("pairs.jsonl");
        write_pairs_jsonl(&path, &pairs)?;
        let read_back = read_pairs_jsonl(&path)?;
        assert_eq!(read_back, pairs);
        verify_pairs(&read_back)?;
        // A tampered answer is caught by the oracle on read-back scoring.
        let mut tampered = read_back.clone();
        if let Some(first) = tampered.first_mut() {
            first.perturbed.answer = !first.perturbed.answer;
        }
        assert!(verify_pairs(&tampered).is_err());
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn premises_render_as_the_sentences_the_mentions_counter_reads() -> Result<()> {
        let positive = Premise::Property {
            kind: "balek".to_string(),
            property: "heavy".to_string(),
            positive: true,
        };
        let negative = Premise::Property {
            kind: "dorim".to_string(),
            property: "heavy".to_string(),
            positive: false,
        };
        assert_eq!(positive.render(), "Baleks are heavy.");
        assert_eq!(negative.render(), "Dorims are not heavy.");
        assert_eq!(
            property_mentions("Baleks are heavy. Dorims are not heavy.", "heavy"),
            (1, 1)
        );
        assert_eq!(parse_label(" true "), Some(true));
        assert_eq!(parse_label("False"), Some(false));
        assert_eq!(parse_label("True-ish"), None);
        Ok(())
    }

    #[test]
    fn the_solver_refuses_conflicting_and_absent_premises() -> Result<()> {
        let premises = vec![
            Premise::EntityKind {
                entity: "Max".to_string(),
                kind: "balek".to_string(),
            },
            Premise::Property {
                kind: "balek".to_string(),
                property: "heavy".to_string(),
                positive: true,
            },
            Premise::Property {
                kind: "balek".to_string(),
                property: "heavy".to_string(),
                positive: false,
            },
        ];
        assert_eq!(solve(&premises, "Max", "heavy"), None);
        assert_eq!(solve(&premises, "Max", "bright"), None);
        assert_eq!(solve(&premises, "Nils", "heavy"), None);
        Ok(())
    }

    #[test]
    fn certificates_hold() -> Result<()> {
        for certificate in certificate_checks()? {
            assert!(
                certificate.passed(),
                "{} residual {} exceeds tolerance {}",
                certificate.name,
                certificate.residual,
                certificate.tolerance
            );
        }
        Ok(())
    }
}
