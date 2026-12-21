//! Byte-level geometric reasoning: a clean-room NCM integration of the
//! Sophontic latent-reasoner idea.
//!
//! # Attribution and licence
//!
//! This module is a **clean-room reimplementation of ideas** from
//! *Sophontic's Geometric Reasoner (124M)* by Julian D. Michels / Sophontic
//! Inc. (2026), <https://github.com/SophonticAI/Geometric-Reasoner-124M>:
//! the staged COCONUT curriculum (explicit chain-of-thought, progressively
//! replaced by latent computation, then an answer), the MiniBench
//! ConvergeMini/DivergeMini task families (`C1`, `C2`, `C4`, `D1`, `D2`,
//! `D3`), and the Perturbation Paradigm's counterfactual pairs scored by
//! *strict flips* (both members of a pair correct, with different answers).
//! No upstream Python code, data, or checkpoints are copied or used here;
//! every answer in this module is computed by the generator functions below.
//!
//! Upstream licensing (see its `LICENSE`): manuscripts and documentation are
//! CC-BY-4.0 (which licenses no patent or trademark rights, CC-BY-4.0
//! §2(b)(2)); the upstream Python packages, evaluation scripts and released
//! checkpoints are BSD 3-Clause **with an Explicit Patent Reservation**
//! (upstream Clause 4): the copyright grant conveys no patent licence by
//! implication, estoppel, exhaustion or otherwise, and all commercial and
//! industrial patent rights are expressly reserved by Sophontic Inc.
//! Redistribution of upstream code must retain its copyright notice, licence
//! conditions, patent reservation and disclaimer, and may not use the
//! Sophontic name to endorse derived products without prior written
//! permission. This Rust module is not upstream code and carries no patent
//! grant from Sophontic either; it is an independent implementation of the
//! published ideas, written for this crate.
//!
//! # Mapping: COCONUT latent thoughts are NCM concept levels here
//!
//! Upstream, a GPT-2 runs `K` latent-update passes (feeding each hidden state
//! back into the next latent slot) between question and answer, then reads
//! out the answer. In this crate the same *shape* is the NCM generation
//! path, with no special latent token type:
//!
//! - the **coarse concept levels** are the latent thoughts: continuous
//!   concept vectors `ẑ^(k)` built level by level, coarse to fine, before
//!   any byte is committed;
//! - the generator's **thinking steps** `T` per level call are the repeated
//!   latent-relaxation passes (the concept-field operator settling toward
//!   its attractors, in the vocabulary of [`crate::geometry`]'s geometric
//!   reasoner: a continuous state relaxing into an answer basin);
//! - the **finest lexical level** is crystallisation: one call emitting the
//!   whole window of byte ids, answer included.
//!
//! So "reason latently, then answer" is not an added architecture here; it
//! is what `train-bytes` generation already does. What this module adds is
//! the upstream *training and evaluation discipline* on top of it: a
//! staged curriculum and counterfactual scoring.
//!
//! # Explicit and answer-only curriculum documents
//!
//! [`generate_curriculum`] emits the same computed tasks twice:
//!
//! - **Stage A** documents carry an explicit worked trace before the answer
//!   (`…?\nTrace: …\nAnswer: Yes\n`) — the visible chain-of-thought stage.
//! - **Stage B** documents omit the trace (`…?\nAnswer: Yes\n`) — the
//!   internalised stage, where whatever reasoning happens must happen in
//!   the concept levels between prompt and answer bytes.
//!
//! Training on both files in one byte run mixes the two document forms.
//! The random-window trainer does not schedule stage A before stage B or
//! progressively remove trace tokens. This is not a reproduction of the
//! upstream COCONUT training schedule, and neither mixed documents nor
//! tokenizer dropout establish that reasoning has been internalised.
//! At evaluation time ([`evaluation_prompt`]) stage A asks for the trace
//! (`…?\nTrace:`) and stage B does not, so the two conditions are scored
//! separately rather than conflated.
//!
//! # Honesty about scope
//!
//! This is a MiniBench-*spirit* synthetic generator written for bytes: six
//! small task families, short rendered prompts, answers computed during
//! construction. It is not the upstream MiniBench dataset, makes no claim
//! to reproduce upstream scores (its published 124M numbers are upstream's,
//! on a GPT-2/COCONUT substrate this crate does not have), and a handful of
//! tiny training steps will score near zero flip rate. The point of the
//! smoke path is that the pipeline — corpus, sealed byte run, strict-flip
//! evaluation — runs end to end and reports honestly.

use anyhow::{ensure, Context as _, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// The explicit-trace marker stage A documents carry and stage B must not.
pub const TRACE_MARKER: &str = "Trace:";
/// The answer marker evaluation extracts answers after.
pub const ANSWER_MARKER: &str = "Answer:";
/// File name of the counterfactual pairs inside an emitted corpus directory.
pub const PAIRS_NAME: &str = "pairs.jsonl";
/// File name of the counterfactual evaluation report next to a run.
pub const EVAL_NAME: &str = "geom-eval.json";

/// All six MiniBench-spirit task families this generator emits.
pub const ALL_FAMILIES: [&str; 6] = ["C1", "C2", "C4", "D1", "D2", "D3"];

/// One curriculum stage: `A` explicit trace, `B` latent (answer only).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CurriculumStage {
    /// Explicit worked trace before the answer.
    Explicit,
    /// No trace marker; reasoning is internalised.
    Latent,
}

impl CurriculumStage {
    /// The one-letter stage name recorded in pairs and reports.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Explicit => "A",
            Self::Latent => "B",
        }
    }

    /// Parse `"A"`/`"B"` (also `explicit`/`latent`, case-insensitive).
    pub fn parse(text: &str) -> Result<Self> {
        match text.trim().to_ascii_uppercase().as_str() {
            "A" | "EXPLICIT" => Ok(Self::Explicit),
            "B" | "LATENT" => Ok(Self::Latent),
            other => anyhow::bail!("curriculum stage {other:?} is not A (explicit) or B (latent)"),
        }
    }

    /// The corpus file name this stage is emitted to.
    pub fn file_name(self) -> &'static str {
        match self {
            Self::Explicit => "stage-a.txt",
            Self::Latent => "stage-b.txt",
        }
    }
}

/// One counterfactual pair, PairRecord-lite: the original prompt, a
/// perturbed prompt whose correct answer differs, and both answers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PairRecord {
    /// Stable id: `geom-<family>-<index>-<stage>`, e.g. `geom-c1-0-b`.
    pub id: String,
    /// Task family: one of [`ALL_FAMILIES`].
    pub family: String,
    /// Curriculum stage the pair belongs to: `"A"` or `"B"`.
    #[serde(default)]
    pub stage: String,
    /// The unmodified prompt text (question ending in `?`).
    pub original_prompt: String,
    /// The perturbed prompt text: one load-bearing surface change.
    pub perturbed_prompt: String,
    /// The computed correct answer to the original prompt (`Yes`/`No`).
    pub answer: String,
    /// The computed correct answer to the perturbed prompt; always differs
    /// from [`Self::answer`] by construction.
    pub perturbed_answer: String,
}

/// One rendered byte document of the curriculum corpus.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeomDocument {
    pub family: String,
    /// `"A"` or `"B"`.
    pub stage: String,
    /// The prompt this document answers.
    pub prompt: String,
    /// The full document text (prompt, optional trace, answer line).
    pub text: String,
    /// The computed answer this document carries.
    pub answer: String,
}

/// A generated curriculum: documents to train on, pairs to evaluate with.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeomCurriculum {
    pub pairs: Vec<PairRecord>,
    pub documents: Vec<GeomDocument>,
}

/// What [`emit_corpus`] wrote into a directory.
#[derive(Debug, Clone)]
pub struct EmittedGeomCorpus {
    /// Directory the corpus files and pairs file were written to.
    pub dir: PathBuf,
    /// One raw-text corpus file per emitted stage, in stage order.
    pub corpus_files: Vec<PathBuf>,
    /// The `pairs.jsonl` path.
    pub pairs_path: PathBuf,
    /// Documents written, across all stage files.
    pub documents: usize,
}

// ------------------------------------------------------------- generation --

/// A tiny deterministic RNG (splitmix64). The curriculum must be identical
/// for a given seed on every platform and run, so it does not depend on a
/// crate RNG's stream guarantees; seed variety comes from the seed alone.
struct SimpleRng {
    state: u64,
}

impl SimpleRng {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A value in `0..bound`; `bound` must be positive (checked by callers'
    /// fixed pools, and refused here by name rather than dividing by zero).
    fn below(&mut self, bound: usize) -> usize {
        if bound == 0 {
            return 0;
        }
        (self.next_u64() % bound as u64) as usize
    }
}

const ENTITIES: [&str; 16] = [
    "ax", "bo", "cy", "di", "ep", "fo", "gu", "ha", "iv", "je", "ko", "lu", "mi", "no", "op", "pa",
];

fn pick_entities(rng: &mut SimpleRng, count: usize) -> Result<Vec<&'static str>> {
    ensure!(
        count <= ENTITIES.len(),
        "cannot pick {count} distinct entities from a pool of {}",
        ENTITIES.len()
    );
    let mut pool: Vec<&str> = ENTITIES.to_vec();
    for i in (1..pool.len()).rev() {
        let j = rng.below(i + 1);
        pool.swap(i, j);
    }
    Ok(pool[..count].to_vec())
}

fn yes_no(value: bool) -> &'static str {
    if value {
        "Yes"
    } else {
        "No"
    }
}

/// One computed task plus its load-bearing perturbation, before any stage
/// rendering: the answers are derived from the structured premises, never
/// written unpaired.
struct Task {
    family: String,
    index: usize,
    prompt: String,
    perturbed_prompt: String,
    answer: String,
    perturbed_answer: String,
    trace: String,
    perturbed_trace: String,
}

/// Two `>` edges, the fixed shape of a C4 task.
type GreaterEdges = [(i64, i64); 2];

fn finish_task(
    family: &str,
    index: usize,
    prompt: String,
    perturbed_prompt: String,
    answers: (bool, bool),
    traces: (String, String),
) -> Result<Task> {
    let (answer, perturbed_answer) = answers;
    let (trace, perturbed_trace) = traces;
    ensure!(
        answer != perturbed_answer,
        "{family} task {index} was constructed without a flip (both answers {}): \
         the perturbation must change a load-bearing premise",
        yes_no(answer)
    );
    ensure!(
        prompt != perturbed_prompt,
        "{family} task {index} perturbed prompt equals the original prompt {prompt:?}"
    );
    Ok(Task {
        family: family.to_string(),
        index,
        prompt,
        perturbed_prompt,
        answer: yes_no(answer).to_string(),
        perturbed_answer: yes_no(perturbed_answer).to_string(),
        trace,
        perturbed_trace,
    })
}

/// Reachability over `is` edges: does a chain from `start` reach `target`?
fn chain_reaches(edges: &[(&str, &str)], start: &str, target: &str) -> bool {
    let mut seen: Vec<&str> = vec![start];
    let mut frontier: Vec<&str> = vec![start];
    while let Some(node) = frontier.pop() {
        if node == target {
            return true;
        }
        for &(from, to) in edges {
            if from == node && !seen.contains(&to) {
                seen.push(to);
                frontier.push(to);
            }
        }
    }
    false
}

/// Reachability over `>` edges: is there a path `hi -> … -> lo`?
fn greater_reaches(edges: &[(i64, i64)], hi: i64, lo: i64) -> bool {
    let mut seen: Vec<i64> = vec![hi];
    let mut frontier: Vec<i64> = vec![hi];
    while let Some(node) = frontier.pop() {
        if node == lo {
            return true;
        }
        for &(from, to) in edges {
            if from == node && !seen.contains(&to) {
                seen.push(to);
                frontier.push(to);
            }
        }
    }
    false
}

fn make_c1(rng: &mut SimpleRng, index: usize, want_yes: bool) -> Result<Task> {
    let e = pick_entities(rng, 4)?;
    let (e0, e1, e2, e3) = (e[0], e[1], e[2], e[3]);
    // Chain e0->e1->e2 answers Yes; rerouting the second hop to e3 answers
    // No. The No-original case is the same pair read the other way round.
    let (orig_end, pert_end) = if want_yes { (e2, e3) } else { (e3, e2) };
    let orig_edges = [(e0, e1), (e1, orig_end)];
    let pert_edges = [(e0, e1), (e1, pert_end)];
    let prompt = format!("C1: {e0} is {e1}. {e1} is {orig_end}. Is {e0} {e2}?");
    let perturbed_prompt = format!("C1: {e0} is {e1}. {e1} is {pert_end}. Is {e0} {e2}?");
    finish_task(
        "C1",
        index,
        prompt,
        perturbed_prompt,
        (
            chain_reaches(&orig_edges, e0, e2),
            chain_reaches(&pert_edges, e0, e2),
        ),
        (
            format!("{e0}-{e1}-{orig_end}"),
            format!("{e0}-{e1}-{pert_end}"),
        ),
    )
}

fn make_c2(rng: &mut SimpleRng, index: usize, want_yes: bool) -> Result<Task> {
    let e = pick_entities(rng, 2)?;
    let (e0, e1) = (e[0], e[1]);
    let (orig_prop, pert_prop) = if want_yes {
        ("bright", "dark")
    } else {
        ("dark", "bright")
    };
    let prompt = format!("C2: {e0} is {e1}. {e1} is {orig_prop}. Is {e0} bright?");
    let perturbed_prompt = format!("C2: {e0} is {e1}. {e1} is {pert_prop}. Is {e0} bright?");
    finish_task(
        "C2",
        index,
        prompt,
        perturbed_prompt,
        (orig_prop == "bright", pert_prop == "bright"),
        (
            format!("{e0}-{e1}-{orig_prop}"),
            format!("{e0}-{e1}-{pert_prop}"),
        ),
    )
}

fn make_c4(rng: &mut SimpleRng, index: usize, want_yes: bool) -> Result<Task> {
    let mut values: Vec<i64> = Vec::new();
    while values.len() < 3 {
        let candidate = (rng.below(9) + 1) as i64;
        if !values.contains(&candidate) {
            values.push(candidate);
        }
    }
    values.sort_unstable_by(|a, b| b.cmp(a));
    let (hi, mid, lo) = (values[0], values[1], values[2]);
    let (orig_edges, pert_edges): (GreaterEdges, GreaterEdges) = if want_yes {
        ([(hi, mid), (mid, lo)], [(hi, mid), (lo, mid)])
    } else {
        ([(hi, mid), (lo, mid)], [(hi, mid), (mid, lo)])
    };
    let render = |edges: &GreaterEdges| {
        format!(
            "C4: {}>{}. {}>{}. Is {hi}>{lo}?",
            edges[0].0, edges[0].1, edges[1].0, edges[1].1
        )
    };
    let trace = |edges: &GreaterEdges| {
        format!(
            "{}>{},{}>{}",
            edges[0].0, edges[0].1, edges[1].0, edges[1].1
        )
    };
    finish_task(
        "C4",
        index,
        render(&orig_edges),
        render(&pert_edges),
        (
            greater_reaches(&orig_edges, hi, lo),
            greater_reaches(&pert_edges, hi, lo),
        ),
        (trace(&orig_edges), trace(&pert_edges)),
    )
}

fn make_d1(rng: &mut SimpleRng, index: usize, want_yes: bool) -> Result<Task> {
    let e = pick_entities(rng, 1)?;
    let entity = e[0];
    let (orig_query, pert_query) = if want_yes {
        ("red", "blue")
    } else {
        ("blue", "red")
    };
    let prompt = format!(
        "D1: red {entity} bright. blue {entity} dark. Query {orig_query}. Is {entity} bright?"
    );
    let perturbed_prompt = format!(
        "D1: red {entity} bright. blue {entity} dark. Query {pert_query}. Is {entity} bright?"
    );
    let trace = |query: &str| format!("{query}-{}", if query == "red" { "bright" } else { "dark" });
    finish_task(
        "D1",
        index,
        prompt,
        perturbed_prompt,
        (orig_query == "red", pert_query == "red"),
        (trace(orig_query), trace(pert_query)),
    )
}

fn make_d2(rng: &mut SimpleRng, index: usize, want_yes: bool) -> Result<Task> {
    let e = pick_entities(rng, 3)?;
    let (a, b, z) = (e[0], e[1], e[2]);
    // An indirect chain a-b-z plus a direct statement about a-z. The direct
    // statement is the load-bearing premise (it overrides the chain), so
    // flipping its polarity flips the answer.
    let direct = |positive: bool| {
        if positive {
            format!("{a} is {z}.")
        } else {
            format!("{a} is not {z}.")
        }
    };
    let prompt = format!(
        "D2: {a} is {b}. {b} is {z}. {} Is {a} {z}?",
        direct(want_yes)
    );
    let perturbed_prompt = format!(
        "D2: {a} is {b}. {b} is {z}. {} Is {a} {z}?",
        direct(!want_yes)
    );
    let trace = |positive: bool| {
        if positive {
            format!("direct {a}-{z}")
        } else {
            format!("direct not {a}-{z}")
        }
    };
    finish_task(
        "D2",
        index,
        prompt,
        perturbed_prompt,
        (want_yes, !want_yes),
        (trace(want_yes), trace(!want_yes)),
    )
}

fn make_d3(rng: &mut SimpleRng, index: usize, want_yes: bool) -> Result<Task> {
    let e = pick_entities(rng, 3)?;
    let hot = rng.below(3);
    let props = |present: bool| -> Vec<&'static str> {
        let mut props = vec!["dark"; 3];
        if present {
            props[hot] = "bright";
        }
        props
    };
    let render = |present: bool| {
        let p = props(present);
        format!(
            "D3: {} {}. {} {}. {} {}. Any bright?",
            e[0], p[0], e[1], p[1], e[2], p[2]
        )
    };
    let trace = |present: bool| {
        if present {
            format!("found {}", e[hot])
        } else {
            "found none".to_string()
        }
    };
    finish_task(
        "D3",
        index,
        render(want_yes),
        render(!want_yes),
        (want_yes, !want_yes),
        (trace(want_yes), trace(!want_yes)),
    )
}

/// The canonical (uppercase) name of a family, refusing unknown names by
/// value so a typo in `--tasks` fails at generation, not silently later.
pub fn canonical_family(name: &str) -> Result<String> {
    let upper = name.trim().to_ascii_uppercase();
    ensure!(
        ALL_FAMILIES.contains(&upper.as_str()),
        "task family {name:?} is not one of {}",
        ALL_FAMILIES.join(", ")
    );
    Ok(upper)
}

/// Render one document: stage A carries `Trace: <trace>` before the answer,
/// stage B carries the answer line only.
pub fn render_document(prompt: &str, trace: &str, answer: &str, stage: CurriculumStage) -> String {
    match stage {
        CurriculumStage::Explicit => {
            format!("{prompt}\n{TRACE_MARKER} {trace}\n{ANSWER_MARKER} {answer}\n")
        }
        CurriculumStage::Latent => format!("{prompt}\n{ANSWER_MARKER} {answer}\n"),
    }
}

/// Generate a full curriculum: `per_task` computed tasks per family
/// (original answers balanced Yes/No by index parity), each rendered at
/// every requested stage. Deterministic in `seed`: the same seed produces
/// byte-identical pairs and documents.
pub fn generate_curriculum(
    seed: u64,
    per_task: usize,
    families: &[String],
    stages: &[CurriculumStage],
) -> Result<GeomCurriculum> {
    ensure!(
        per_task > 0,
        "per-task count must be at least 1, got {per_task}"
    );
    ensure!(
        !families.is_empty(),
        "a geometric curriculum needs at least one task family"
    );
    ensure!(
        !stages.is_empty(),
        "a geometric curriculum needs at least one stage (A explicit, B latent)"
    );
    let mut rng = SimpleRng::new(seed);
    let mut tasks: Vec<Task> = Vec::new();
    for family in families {
        let family = canonical_family(family)?;
        for index in 0..per_task {
            let want_yes = index % 2 == 0;
            let task = match family.as_str() {
                "C1" => make_c1(&mut rng, index, want_yes)?,
                "C2" => make_c2(&mut rng, index, want_yes)?,
                "C4" => make_c4(&mut rng, index, want_yes)?,
                "D1" => make_d1(&mut rng, index, want_yes)?,
                "D2" => make_d2(&mut rng, index, want_yes)?,
                "D3" => make_d3(&mut rng, index, want_yes)?,
                other => anyhow::bail!("task family {other:?} has no generator"),
            };
            tasks.push(task);
        }
    }
    ensure!(
        !tasks.is_empty(),
        "geometric curriculum generation produced no tasks (per_task {per_task}, {} families)",
        families.len()
    );
    let mut pairs = Vec::new();
    let mut documents = Vec::new();
    for stage in stages {
        for task in &tasks {
            pairs.push(PairRecord {
                id: format!(
                    "geom-{}-{}-{}",
                    task.family.to_ascii_lowercase(),
                    task.index,
                    stage.as_str().to_ascii_lowercase()
                ),
                family: task.family.clone(),
                stage: stage.as_str().to_string(),
                original_prompt: task.prompt.clone(),
                perturbed_prompt: task.perturbed_prompt.clone(),
                answer: task.answer.clone(),
                perturbed_answer: task.perturbed_answer.clone(),
            });
            documents.push(GeomDocument {
                family: task.family.clone(),
                stage: stage.as_str().to_string(),
                prompt: task.prompt.clone(),
                text: render_document(&task.prompt, &task.trace, &task.answer, *stage),
                answer: task.answer.clone(),
            });
            documents.push(GeomDocument {
                family: task.family.clone(),
                stage: stage.as_str().to_string(),
                prompt: task.perturbed_prompt.clone(),
                text: render_document(
                    &task.perturbed_prompt,
                    &task.perturbed_trace,
                    &task.perturbed_answer,
                    *stage,
                ),
                answer: task.perturbed_answer.clone(),
            });
        }
    }
    Ok(GeomCurriculum { pairs, documents })
}

/// Write a curriculum into `dir`: one raw-text corpus file per stage
/// (`stage-a.txt`, `stage-b.txt`) holding that stage's documents, plus
/// `pairs.jsonl`. Both original and perturbed documents are training
/// documents; the pairs file is the evaluation fixture over the same tasks.
pub fn emit_corpus(dir: &Path, curriculum: &GeomCurriculum) -> Result<EmittedGeomCorpus> {
    std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
    let mut stage_order: Vec<CurriculumStage> = Vec::new();
    for document in &curriculum.documents {
        let stage = CurriculumStage::parse(&document.stage).with_context(|| {
            format!(
                "document for family {} has stage {:?}",
                document.family, document.stage
            )
        })?;
        if !stage_order.contains(&stage) {
            stage_order.push(stage);
        }
    }
    ensure!(
        !stage_order.is_empty(),
        "cannot emit an empty geometric curriculum into {}",
        dir.display()
    );
    let mut corpus_files = Vec::new();
    for stage in &stage_order {
        let mut text = String::new();
        for document in &curriculum.documents {
            if document.stage == stage.as_str() {
                text.push_str(&document.text);
            }
        }
        let path = dir.join(stage.file_name());
        crate::interop::write_atomic(&path, text.as_bytes())
            .with_context(|| format!("write {}", path.display()))?;
        corpus_files.push(path);
    }
    let mut jsonl = String::new();
    for pair in &curriculum.pairs {
        jsonl.push_str(&serde_json::to_string(pair).context("serialise pair record")?);
        jsonl.push('\n');
    }
    let pairs_path = dir.join(PAIRS_NAME);
    crate::interop::write_atomic(&pairs_path, jsonl.as_bytes())
        .with_context(|| format!("write {}", pairs_path.display()))?;
    Ok(EmittedGeomCorpus {
        dir: dir.to_path_buf(),
        corpus_files,
        pairs_path,
        documents: curriculum.documents.len(),
    })
}

/// Read a `pairs.jsonl` written by [`emit_corpus`] (one pair per line).
pub fn read_pairs(path: &Path) -> Result<Vec<PairRecord>> {
    let text = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    let mut pairs = Vec::new();
    for (line_no, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let pair: PairRecord = serde_json::from_str(line)
            .with_context(|| format!("parse {} line {}", path.display(), line_no + 1))?;
        pairs.push(pair);
    }
    ensure!(
        !pairs.is_empty(),
        "pairs file {} holds no pair records",
        path.display()
    );
    Ok(pairs)
}

/// The prompt evaluation feeds the generator for one side of a pair: stage
/// A asks for the trace first, stage B asks the bare question (the latent
/// condition). The stored pair prompts themselves never carry the marker.
pub fn evaluation_prompt(prompt: &str, stage: &str) -> Result<String> {
    match CurriculumStage::parse(stage)? {
        CurriculumStage::Explicit => Ok(format!("{prompt}\n{TRACE_MARKER}")),
        CurriculumStage::Latent => Ok(prompt.to_string()),
    }
}

// -------------------------------------------------------------- evaluation --

/// Extract the answer a generated text commits to: the word after the last
/// `Answer:` marker, normalised to `Yes`/`No` when it is one of those
/// (case-insensitively). No marker, no answer — a generated window that
/// never reaches an answer line scores as wrong, which is the strict
/// protocol's intent.
pub fn extract_answer(text: &str) -> Option<String> {
    let start = text.rfind(ANSWER_MARKER)? + ANSWER_MARKER.len();
    let rest = &text[start..];
    let word: String = rest
        .trim_start()
        .chars()
        .take_while(|c| c.is_alphabetic())
        .collect();
    if word.is_empty() {
        return None;
    }
    if word.eq_ignore_ascii_case("yes") {
        return Some("Yes".to_string());
    }
    if word.eq_ignore_ascii_case("no") {
        return Some("No".to_string());
    }
    Some(word)
}

/// Extract an answer from one generated byte-token row: byte ids decode to
/// bytes, specials (BOS/EOS/PAD at 256/257/258) and any out-of-vocabulary
/// id are dropped, then [`extract_answer`] applies.
pub fn extract_answer_from_token_row(row: &[u16]) -> Option<String> {
    let bytes: Vec<u8> = row.iter().filter_map(|&id| u8::try_from(id).ok()).collect();
    extract_answer(&String::from_utf8_lossy(&bytes))
}

/// The scored outcome of one pair.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PairOutcome {
    pub id: String,
    pub family: String,
    pub stage: String,
    /// Answer extracted from the original generation, if any.
    pub original_generated: Option<String>,
    /// Answer extracted from the perturbed generation, if any.
    pub perturbed_generated: Option<String>,
    pub original_correct: bool,
    pub perturbed_correct: bool,
    /// Both correct and the two generated answers differ: the strict flip.
    pub strict_flip: bool,
}

/// Strict-flip counts for one `(family, stage)` cell.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlipCell {
    pub family: String,
    pub stage: String,
    pub pairs: usize,
    pub strict_flips: usize,
    pub original_correct: usize,
    pub perturbed_correct: usize,
    pub strict_flip_rate: f64,
    pub original_accuracy: f64,
    pub perturbed_accuracy: f64,
}

/// A counterfactual evaluation over a set of pairs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlipReport {
    pub pairs: usize,
    pub strict_flips: usize,
    pub original_correct: usize,
    pub perturbed_correct: usize,
    pub strict_flip_rate: f64,
    pub original_accuracy: f64,
    pub perturbed_accuracy: f64,
    /// Per-`(family, stage)` cells, sorted by family then stage.
    pub cells: Vec<FlipCell>,
    pub outcomes: Vec<PairOutcome>,
}

impl FlipReport {
    /// Plain-text rendering for a run report.
    pub fn render(&self) -> String {
        let mut out = format!(
            "geometric counterfactual eval: {}/{} strict flips (rate {:.3}), \
             original accuracy {:.3} ({}/{}), perturbed accuracy {:.3} ({}/{})\n",
            self.strict_flips,
            self.pairs,
            self.strict_flip_rate,
            self.original_accuracy,
            self.original_correct,
            self.pairs,
            self.perturbed_accuracy,
            self.perturbed_correct,
            self.pairs
        );
        out.push_str("family stage pairs strict-flips flip-rate orig-acc pert-acc\n");
        for cell in &self.cells {
            out.push_str(&format!(
                "{} {} {} {} {:.3} {:.3} {:.3}\n",
                cell.family,
                cell.stage,
                cell.pairs,
                cell.strict_flips,
                cell.strict_flip_rate,
                cell.original_accuracy,
                cell.perturbed_accuracy
            ));
        }
        out
    }
}

fn rate(numerator: usize, denominator: usize) -> f64 {
    if denominator == 0 {
        0.0
    } else {
        numerator as f64 / denominator as f64
    }
}

/// Score generated texts against pairs: `generated[i]` holds the raw
/// generated text for pair `i`'s original prompt, then its perturbed
/// prompt. A strict flip needs both extracted answers correct and
/// different. Pure: no model, no I/O, so the scoring rule is unit-testable
/// on synthetic rows.
pub fn score_generated_texts(
    pairs: &[PairRecord],
    generated: &[(String, String)],
) -> Result<FlipReport> {
    ensure!(
        pairs.len() == generated.len(),
        "scoring needs one generated pair per pair record: {} pairs, {} generations",
        pairs.len(),
        generated.len()
    );
    let mut outcomes = Vec::with_capacity(pairs.len());
    let mut cells: BTreeMap<(String, String), FlipCell> = BTreeMap::new();
    for (pair, (original_text, perturbed_text)) in pairs.iter().zip(generated.iter()) {
        let original_generated = extract_answer(original_text);
        let perturbed_generated = extract_answer(perturbed_text);
        let original_correct = original_generated
            .as_deref()
            .is_some_and(|got| got.eq_ignore_ascii_case(&pair.answer));
        let perturbed_correct = perturbed_generated
            .as_deref()
            .is_some_and(|got| got.eq_ignore_ascii_case(&pair.perturbed_answer));
        let strict_flip =
            original_correct && perturbed_correct && original_generated != perturbed_generated;
        outcomes.push(PairOutcome {
            id: pair.id.clone(),
            family: pair.family.clone(),
            stage: pair.stage.clone(),
            original_generated,
            perturbed_generated,
            original_correct,
            perturbed_correct,
            strict_flip,
        });
        let cell = cells
            .entry((pair.family.clone(), pair.stage.clone()))
            .or_insert_with(|| FlipCell {
                family: pair.family.clone(),
                stage: pair.stage.clone(),
                pairs: 0,
                strict_flips: 0,
                original_correct: 0,
                perturbed_correct: 0,
                strict_flip_rate: 0.0,
                original_accuracy: 0.0,
                perturbed_accuracy: 0.0,
            });
        cell.pairs += 1;
        cell.strict_flips += usize::from(strict_flip);
        cell.original_correct += usize::from(original_correct);
        cell.perturbed_correct += usize::from(perturbed_correct);
    }
    let mut total = FlipCell {
        family: String::new(),
        stage: String::new(),
        pairs: 0,
        strict_flips: 0,
        original_correct: 0,
        perturbed_correct: 0,
        strict_flip_rate: 0.0,
        original_accuracy: 0.0,
        perturbed_accuracy: 0.0,
    };
    let mut cell_list: Vec<FlipCell> = Vec::new();
    for (_, mut cell) in cells {
        cell.strict_flip_rate = rate(cell.strict_flips, cell.pairs);
        cell.original_accuracy = rate(cell.original_correct, cell.pairs);
        cell.perturbed_accuracy = rate(cell.perturbed_correct, cell.pairs);
        total.pairs += cell.pairs;
        total.strict_flips += cell.strict_flips;
        total.original_correct += cell.original_correct;
        total.perturbed_correct += cell.perturbed_correct;
        cell_list.push(cell);
    }
    Ok(FlipReport {
        pairs: total.pairs,
        strict_flips: total.strict_flips,
        original_correct: total.original_correct,
        perturbed_correct: total.perturbed_correct,
        strict_flip_rate: rate(total.strict_flips, total.pairs),
        original_accuracy: rate(total.original_correct, total.pairs),
        perturbed_accuracy: rate(total.perturbed_correct, total.pairs),
        cells: cell_list,
        outcomes,
    })
}

/// Score generated **token rows** against pairs: `rows[i]` is
/// `(original row, perturbed row)` of byte-token ids. This is the form the
/// CLI's generation path produces and the form the tests exercise.
pub fn score_token_rows(pairs: &[PairRecord], rows: &[(Vec<u16>, Vec<u16>)]) -> Result<FlipReport> {
    ensure!(
        pairs.len() == rows.len(),
        "scoring needs one generated row pair per pair record: {} pairs, {} row pairs",
        pairs.len(),
        rows.len()
    );
    let decode = |row: &[u16]| -> String {
        let bytes: Vec<u8> = row.iter().filter_map(|&id| u8::try_from(id).ok()).collect();
        String::from_utf8_lossy(&bytes).into_owned()
    };
    let texts: Vec<(String, String)> = rows
        .iter()
        .map(|(original, perturbed)| (decode(original), decode(perturbed)))
        .collect();
    score_generated_texts(pairs, &texts)
}

// ------------------------------------------------------------ certificates --

fn geom_cert(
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

fn fixture_curriculum() -> Result<GeomCurriculum> {
    generate_curriculum(
        7,
        4,
        &ALL_FAMILIES
            .iter()
            .map(|f| f.to_string())
            .collect::<Vec<_>>(),
        &[CurriculumStage::Explicit, CurriculumStage::Latent],
    )
}

/// Violations of the flip construction over a fixed-seed curriculum.
fn pair_flip_residual() -> f64 {
    let Ok(curriculum) = fixture_curriculum() else {
        return 1.0;
    };
    let mut violations = 0usize;
    for pair in &curriculum.pairs {
        if pair.answer == pair.perturbed_answer
            || pair.original_prompt == pair.perturbed_prompt
            || pair.answer != "Yes" && pair.answer != "No"
            || pair.perturbed_answer != "Yes" && pair.perturbed_answer != "No"
        {
            violations += 1;
        }
    }
    let mut ids: Vec<&str> = curriculum.pairs.iter().map(|p| p.id.as_str()).collect();
    let pair_count = ids.len();
    ids.sort_unstable();
    ids.dedup();
    violations += pair_count - ids.len();
    violations as f64
}

/// Stage A documents each carry exactly one trace marker; stage B none.
fn stage_trace_residual() -> f64 {
    let Ok(curriculum) = fixture_curriculum() else {
        return 1.0;
    };
    let mut violations = 0usize;
    for document in &curriculum.documents {
        let markers = document.text.matches(TRACE_MARKER).count();
        let bad = match document.stage.as_str() {
            "A" => markers != 1,
            "B" => markers != 0,
            _ => true,
        };
        violations += usize::from(bad);
    }
    violations as f64
}

/// Perfect synthetic generations must score as perfect flips, exactly.
fn scoring_exact_residual() -> f64 {
    let Ok(curriculum) = fixture_curriculum() else {
        return 1.0;
    };
    let generated: Vec<(String, String)> = curriculum
        .pairs
        .iter()
        .map(|pair| {
            (
                format!("prompt\n{ANSWER_MARKER} {}\n", pair.answer),
                format!("prompt\n{ANSWER_MARKER} {}\n", pair.perturbed_answer),
            )
        })
        .collect();
    let Ok(report) = score_generated_texts(&curriculum.pairs, &generated) else {
        return 1.0;
    };
    (report.strict_flip_rate - 1.0).abs()
        + (report.original_accuracy - 1.0).abs()
        + (report.perturbed_accuracy - 1.0).abs()
        + (report.strict_flips as f64 - report.pairs as f64).abs()
}

/// Same seed, byte-identical curriculum.
fn determinism_residual() -> f64 {
    let Ok(first) = fixture_curriculum() else {
        return 1.0;
    };
    let Ok(second) = generate_curriculum(
        7,
        4,
        &ALL_FAMILIES
            .iter()
            .map(|f| f.to_string())
            .collect::<Vec<_>>(),
        &[CurriculumStage::Explicit, CurriculumStage::Latent],
    ) else {
        return 1.0;
    };
    f64::from(first != second)
}

/// The geometric-reasoner certificates for `dblocks verify` (group `ncm`).
/// Central registration lives in `src/verify.rs`; this list is the module's
/// contribution, following the `byte_model` pattern.
pub fn certificate_checks() -> Result<Vec<crate::verify::Certificate>> {
    Ok(vec![
        geom_cert(
            "geometric_counterfactual_pairs_flip_the_answer",
            "Every generated counterfactual pair has a perturbed prompt \
             different from the original and a computed perturbed answer \
             different from the original answer (Yes/No): the perturbation \
             is load-bearing by construction, for all six task families at \
             both curriculum stages.",
            pair_flip_residual(),
            0.0,
        ),
        geom_cert(
            "geometric_stage_b_documents_have_no_trace_marker",
            "Every stage A document carries exactly one Trace: marker before \
             its answer and every stage B document carries none: the \
             explicit-to-latent annealing is a property of the emitted \
             bytes, not a training-time convention.",
            stage_trace_residual(),
            0.0,
        ),
        geom_cert(
            "geometric_strict_flip_scoring_is_exact_on_perfect_rows",
            "Scoring generated rows that answer every pair correctly yields \
             strict-flip rate, original accuracy and perturbed accuracy \
             exactly 1.0 and strict flips equal to the pair count.",
            scoring_exact_residual(),
            0.0,
        ),
        geom_cert(
            "geometric_curriculum_generation_is_deterministic",
            "Generating the fixture curriculum twice from the same seed \
             produces identical pairs and documents, byte for byte.",
            determinism_residual(),
            0.0,
        ),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static COUNTER: AtomicUsize = AtomicUsize::new(0);

    fn scratch(label: &str) -> Result<PathBuf> {
        let dir = std::env::temp_dir().join(format!(
            "dblocks-geom-reasoner-{label}-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::SeqCst)
        ));
        std::fs::create_dir_all(&dir)?;
        Ok(dir)
    }

    fn all_families() -> Vec<String> {
        ALL_FAMILIES.iter().map(|f| f.to_string()).collect()
    }

    #[test]
    fn generation_is_deterministic_for_a_seed() -> Result<()> {
        let args = (
            99u64,
            5usize,
            all_families(),
            vec![CurriculumStage::Explicit, CurriculumStage::Latent],
        );
        let first = generate_curriculum(args.0, args.1, &args.2, &args.3)?;
        let second = generate_curriculum(args.0, args.1, &args.2, &args.3)?;
        assert_eq!(first, second, "same seed must give the same curriculum");
        let other = generate_curriculum(100, args.1, &args.2, &args.3)?;
        assert_ne!(
            first.pairs, other.pairs,
            "a different seed draws differently"
        );
        Ok(())
    }

    #[test]
    fn every_pair_flips_and_answers_are_balanced() -> Result<()> {
        let curriculum = generate_curriculum(3, 6, &all_families(), &[CurriculumStage::Latent])?;
        assert_eq!(curriculum.pairs.len(), 6 * 6);
        let mut yes = 0usize;
        for pair in &curriculum.pairs {
            assert_ne!(pair.answer, pair.perturbed_answer, "{}", pair.id);
            assert_ne!(pair.original_prompt, pair.perturbed_prompt, "{}", pair.id);
            assert!(pair.answer == "Yes" || pair.answer == "No", "{}", pair.id);
            assert!(
                pair.perturbed_answer == "Yes" || pair.perturbed_answer == "No",
                "{}",
                pair.id
            );
            yes += usize::from(pair.answer == "Yes");
        }
        assert_eq!(yes, curriculum.pairs.len() / 2, "originals balance Yes/No");
        Ok(())
    }

    #[test]
    fn stage_a_has_one_trace_and_stage_b_none() -> Result<()> {
        let curriculum = fixture_curriculum()?;
        for document in &curriculum.documents {
            let markers = document.text.matches(TRACE_MARKER).count();
            match document.stage.as_str() {
                "A" => assert_eq!(markers, 1, "stage A document: {}", document.text),
                "B" => assert_eq!(markers, 0, "stage B document: {}", document.text),
                other => anyhow::bail!("unexpected stage {other:?}"),
            }
            assert!(
                document
                    .text
                    .contains(&format!("{ANSWER_MARKER} {}", document.answer)),
                "document carries its computed answer: {}",
                document.text
            );
        }
        Ok(())
    }

    #[test]
    fn evaluation_prompts_differ_by_stage() -> Result<()> {
        let prompt = "C1: ax is bo. Is ax bo?";
        assert_eq!(evaluation_prompt(prompt, "B")?, prompt);
        assert_eq!(
            evaluation_prompt(prompt, "A")?,
            format!("{prompt}\n{TRACE_MARKER}")
        );
        assert!(evaluation_prompt(prompt, "C").is_err());
        Ok(())
    }

    #[test]
    fn invalid_generation_requests_are_refused_by_name() -> Result<()> {
        let err = generate_curriculum(1, 0, &all_families(), &[CurriculumStage::Latent])
            .err()
            .with_context(|| "per_task 0 must be refused")?;
        assert!(
            err.to_string().contains('0'),
            "error names the count: {err}"
        );
        let err = canonical_family("C3")
            .err()
            .with_context(|| "unknown family C3 must be refused")?;
        assert!(
            err.to_string().contains("C3"),
            "error names the family: {err}"
        );
        assert_eq!(canonical_family("c1")?, "C1");
        Ok(())
    }

    fn fixture_pairs() -> Result<Vec<PairRecord>> {
        Ok(vec![
            PairRecord {
                id: "geom-c1-0-b".to_string(),
                family: "C1".to_string(),
                stage: "B".to_string(),
                original_prompt: "C1: ax is bo. bo is cy. Is ax cy?".to_string(),
                perturbed_prompt: "C1: ax is bo. bo is di. Is ax cy?".to_string(),
                answer: "Yes".to_string(),
                perturbed_answer: "No".to_string(),
            },
            PairRecord {
                id: "geom-d3-1-b".to_string(),
                family: "D3".to_string(),
                stage: "B".to_string(),
                original_prompt: "D3: ax dark. bo dark. cy dark. Any bright?".to_string(),
                perturbed_prompt: "D3: ax bright. bo dark. cy dark. Any bright?".to_string(),
                answer: "No".to_string(),
                perturbed_answer: "Yes".to_string(),
            },
        ])
    }

    #[test]
    fn scoring_counts_perfect_no_and_wrong_generations() -> Result<()> {
        let pairs = fixture_pairs()?;
        let perfect = vec![
            (
                "x\nAnswer: Yes\n".to_string(),
                "y\nAnswer: No\n".to_string(),
            ),
            (
                "x\nAnswer: No\n".to_string(),
                "y\nAnswer: Yes\n".to_string(),
            ),
        ];
        let report = score_generated_texts(&pairs, &perfect)?;
        assert_eq!(report.strict_flips, 2);
        assert_eq!(report.strict_flip_rate, 1.0);
        assert_eq!(report.original_accuracy, 1.0);
        assert_eq!(report.cells.len(), 2, "one cell per family");

        // Both generations answer the original correctly: correct on the
        // first pair's original only — no flips anywhere.
        let no_flip = vec![
            (
                "x\nAnswer: Yes\n".to_string(),
                "y\nAnswer: Yes\n".to_string(),
            ),
            ("x\nAnswer: No\n".to_string(), "y\nAnswer: No\n".to_string()),
        ];
        let report = score_generated_texts(&pairs, &no_flip)?;
        assert_eq!(report.strict_flips, 0);
        assert_eq!(report.original_correct, 2);
        assert_eq!(report.perturbed_correct, 0);

        // Wrong answers and a missing answer line both score as wrong.
        let wrong = vec![
            ("x\nAnswer: No\n".to_string(), "no marker here".to_string()),
            ("x\nAnswer: No\n".to_string(), "y\nAnswer: No\n".to_string()),
        ];
        let report = score_generated_texts(&pairs, &wrong)?;
        assert_eq!(report.strict_flips, 0);
        assert_eq!(report.original_correct, 1);
        assert_eq!(report.perturbed_correct, 0);
        assert!(report.render().contains("0/2 strict flips"));
        Ok(())
    }

    #[test]
    fn scoring_works_over_generated_token_rows() -> Result<()> {
        let pairs = fixture_pairs()?;
        let row = |text: &str| -> Vec<u16> {
            let mut ids = vec![256u16];
            ids.extend(text.bytes().map(u16::from));
            ids.push(257);
            ids
        };
        let rows = vec![
            (row("Answer: yes"), row("junk Answer: NO trailing")),
            (row("Answer: No"), row("Answer: Yes")),
        ];
        let report = score_token_rows(&pairs, &rows)?;
        assert_eq!(report.strict_flips, 2);
        assert_eq!(
            extract_answer_from_token_row(&row("x Answer: Maybe y")),
            Some("Maybe".to_string())
        );
        assert_eq!(extract_answer("no marker"), None);
        let err = score_token_rows(&pairs, &rows[..1])
            .err()
            .with_context(|| "a missing row pair must be refused")?;
        assert!(
            err.to_string().contains("2 pairs"),
            "error names counts: {err}"
        );
        Ok(())
    }

    #[test]
    fn emit_corpus_writes_stage_files_and_pairs() -> Result<()> {
        let dir = scratch("emit")?;
        let curriculum = fixture_curriculum()?;
        let emitted = emit_corpus(&dir, &curriculum)?;
        assert_eq!(emitted.corpus_files.len(), 2, "one file per stage");
        assert_eq!(emitted.documents, curriculum.documents.len());
        let stage_a = std::fs::read_to_string(&emitted.corpus_files[0])?;
        assert!(stage_a.contains(TRACE_MARKER));
        let stage_b = std::fs::read_to_string(&emitted.corpus_files[1])?;
        assert!(!stage_b.contains(TRACE_MARKER), "stage B file has no trace");
        let pairs = read_pairs(&emitted.pairs_path)?;
        assert_eq!(pairs, curriculum.pairs);
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn certificates_hold() -> Result<()> {
        for certificate in certificate_checks()? {
            assert!(
                certificate.passed(),
                "{} residual {} exceeds {}",
                certificate.name,
                certificate.residual,
                certificate.tolerance
            );
        }
        Ok(())
    }
}
