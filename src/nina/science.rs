//! Native science evaluation for the byte letter-choice readout.
//!
//! The readout (`examples/nina_arc_choice.rs`) scores one rendered prompt per
//! row and returns the raw pre-softmax logits of the letters `A..`. This
//! module owns everything around that call:
//!
//! - **Canonical protocol, unchanged.** [`render_prompt`], [`shorten`] and
//!   [`canonical_order`] are byte-for-byte ports of
//!   `v2/tools/arc_readout.py`: the casefold-sorted option order rotated by
//!   the first SHA-256 byte of the question, scored in that order and its
//!   reverse, with the raw logits averaged per option. [`LayoutSet::Canonical`]
//!   emits exactly that readout payload, so historical scores reproduce.
//! - **All-position sensitivity (A14).** [`LayoutSet::AllPositions`] adds
//!   every cyclic rotation of the canonical order. Each option then sits on
//!   each letter exactly once, so the mean over rotations cancels any
//!   constant per-letter bias ("position-debiased" scores). The report keeps
//!   per-layout logits, the per-letter prior, the outer-pair pick rate next
//!   to the gold-in-pair rate, and the number of layouts whose winner flips.
//! - **Conditioning controls (B04).** [`Variant::Blank`] and [`Variant::Swap`]
//!   replace the question with a single space or another case's question
//!   while keeping the real case's option layouts. A model only earns a
//!   conditioning claim when real questions beat both controls.
//! - **Calibration and abstention (A17)**, **paired statistics (A16)**,
//!   **truncation strata (A03)**, **simple comparators (B11)** and
//!   **per-ID outcome accounting (E05/E07)** are computed in [`analyze`]
//!   from saved per-layout values only; no model is loaded.
//! - **Run contract (A15).** [`ScienceContract`] pins the scorer digest,
//!   flags, objective, thread count, prompt protocol, layouts, variants and
//!   model pins. [`prepare_into`] and [`journal_append`] refuse to resume
//!   under a different contract and leave the earlier evidence untouched.
//!
//! The analysis also reads the `layout_probe.py` output format directly,
//! so Python-run probes and native runs are scored by the same code.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

pub mod audit;
pub mod stats;

use stats::{mcnemar_exact, newcombe_paired, wald_paired, wilson, PairedCounts};

/// Letters the readout scores, in position order.
pub const LETTERS: [char; 8] = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H'];

/// Identifier of the prompt protocol shared with `arc_readout.py`.
pub const PROMPT_PROTOCOL: &str =
    "arc-letter-v1: Question:\\n{question}\\n{A. option}...\\nAnswer:\\n; \
     3 positions reserved; question middle-cut to the remaining room; options cut to \
     (context-80-4n)/n bytes only when that room is below 8";

/// Version tag carried by every analysis report.
pub const REPORT_VERSION: &str = "nina-science-eval-v1";

/// Contract schema version.
pub const CONTRACT_VERSION: u32 = 1;

/// The question used by the blank control, as in `layout_probe.py`.
pub const BLANK_QUESTION: &str = " ";

/// Objective scored by this module.
pub const OBJECTIVE: &str = "choice_letter";

/// Lowercase hex SHA-256 of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

/// Lowercase hex SHA-256 of a file's contents.
pub fn file_sha256(path: &Path) -> Result<String> {
    let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    Ok(sha256_hex(&bytes))
}

// ---------------------------------------------------------------------------
// Cases and the canonical prompt protocol
// ---------------------------------------------------------------------------

/// One multiple-choice science question. `correct` is a zero-based index
/// into `options` in dataset order.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScienceCase {
    /// Stable case ID.
    pub id: String,
    /// Question text.
    pub question: String,
    /// Options in dataset order.
    pub options: Vec<String>,
    /// Zero-based gold option.
    pub correct: usize,
    /// Source collection, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    /// Topic or domain, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub domain: Option<String>,
}

impl ScienceCase {
    /// Check the shape the readout can score.
    pub fn validate(&self) -> Result<()> {
        ensure!(!self.id.trim().is_empty(), "science case has an empty ID");
        ensure!(
            (2..=LETTERS.len()).contains(&self.options.len()),
            "science case {} has {} options; the readout scores 2 to 8",
            self.id,
            self.options.len()
        );
        ensure!(
            self.correct < self.options.len(),
            "science case {} marks option {} correct but has {} options",
            self.id,
            self.correct,
            self.options.len()
        );
        Ok(())
    }

    fn source_name(&self) -> &str {
        self.source.as_deref().unwrap_or("unknown")
    }
}

/// Parse a JSONL case file (`id`, `question`, `options`, `correct`, optional
/// `source` and `domain`). Blank lines are skipped; IDs must be unique.
pub fn parse_cases(text: &str) -> Result<Vec<ScienceCase>> {
    let mut seen = BTreeSet::new();
    let mut cases = Vec::new();
    for (line, raw) in text.lines().enumerate() {
        if raw.trim().is_empty() {
            continue;
        }
        let case: ScienceCase = serde_json::from_str(raw)
            .with_context(|| format!("science case on line {}", line + 1))?;
        case.validate()?;
        ensure!(
            seen.insert(case.id.clone()),
            "science case ID {} repeats",
            case.id
        );
        cases.push(case);
    }
    ensure!(!cases.is_empty(), "science case file has no cases");
    Ok(cases)
}

/// Python's `str.casefold` for the characters whose fold differs from the
/// lowercase mapping in practice; everything else uses `char::to_lowercase`.
/// Options outside this table that fold to more than their lowercase form
/// can order differently from `arc_readout.py`, so [`prepare`] counts
/// non-ASCII options in its contract.
pub fn casefold(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '\u{00df}' | '\u{1e9e}' => out.push_str("ss"),
            '\u{03c2}' => out.push('\u{03c3}'),
            '\u{00b5}' => out.push('\u{03bc}'),
            '\u{017f}' => out.push('s'),
            '\u{03d0}' => out.push('\u{03b2}'),
            '\u{03d1}' => out.push('\u{03b8}'),
            '\u{03d5}' => out.push('\u{03c6}'),
            '\u{03d6}' => out.push('\u{03c0}'),
            '\u{03f0}' => out.push('\u{03ba}'),
            '\u{03f1}' => out.push('\u{03c1}'),
            '\u{03f5}' => out.push('\u{03b5}'),
            '\u{0345}' | '\u{1fbe}' => out.push('\u{03b9}'),
            '\u{fb00}' => out.push_str("ff"),
            '\u{fb01}' => out.push_str("fi"),
            '\u{fb02}' => out.push_str("fl"),
            '\u{fb03}' => out.push_str("ffi"),
            '\u{fb04}' => out.push_str("ffl"),
            '\u{fb05}' | '\u{fb06}' => out.push_str("st"),
            _ => out.extend(c.to_lowercase()),
        }
    }
    out
}

/// The canonical option order: casefold-sorted (stable), rotated left by the
/// first SHA-256 byte of the question modulo the option count.
pub fn canonical_order(question: &str, options: &[String]) -> Result<Vec<usize>> {
    ensure!(!options.is_empty(), "cannot order an empty option list");
    let keys: Vec<String> = options.iter().map(|o| casefold(o)).collect();
    let mut order: Vec<usize> = (0..options.len()).collect();
    order.sort_by(|&a, &b| keys[a].cmp(&keys[b]));
    let digest = Sha256::digest(question.as_bytes());
    let first = digest
        .as_slice()
        .first()
        .copied()
        .context("empty question digest")?;
    order.rotate_left(usize::from(first) % options.len());
    Ok(order)
}

/// Which option layouts a plan scores.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum LayoutSet {
    /// The canonical order and its reverse (the historical protocol).
    Canonical,
    /// Every cyclic rotation of the canonical order, plus its reverse, so
    /// the canonical score is rebuilt from the same rows.
    AllPositions,
}

/// The question a readout row is conditioned on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Variant {
    /// The case's own question.
    Real,
    /// A single space instead of the question.
    Blank,
    /// The question of the case half the split away.
    Swap,
}

impl Variant {
    /// Stable name used in reports.
    pub fn name(self) -> &'static str {
        match self {
            Self::Real => "real",
            Self::Blank => "blank",
            Self::Swap => "swap",
        }
    }
}

/// What the readout values in a row are.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ReadoutValues {
    /// Raw pre-softmax letter logits (the readout default).
    #[default]
    RawLogits,
    /// Letter log-probabilities normalized over the full vocabulary
    /// (`"log_probs": true` on the readout input).
    LogSoftmax,
}

/// Every option layout for a case: `(order, reverse)` pairs. Canonical is
/// `[base, reverse(base)]`; all-positions is every left rotation of `base`
/// followed by `reverse(base)`, as in `layout_probe.py`.
pub fn layout_orders(
    question: &str,
    options: &[String],
    layouts: LayoutSet,
) -> Result<Vec<(Vec<usize>, bool)>> {
    let base = canonical_order(question, options)?;
    let mut reversed = base.clone();
    reversed.reverse();
    Ok(match layouts {
        LayoutSet::Canonical => vec![(base, false), (reversed, true)],
        LayoutSet::AllPositions => {
            let mut out: Vec<(Vec<usize>, bool)> = (0..base.len())
                .map(|shift| {
                    let mut order = base.clone();
                    order.rotate_left(shift);
                    (order, false)
                })
                .collect();
            out.push((reversed, true));
            out
        }
    })
}

fn frame(body: &str) -> String {
    format!("Question:\n{body}\nAnswer:\n")
}

fn format_options<S: AsRef<str>>(options: &[S]) -> String {
    options
        .iter()
        .zip(LETTERS)
        .map(|(text, letter)| format!("{letter}. {}", text.as_ref()))
        .collect::<Vec<_>>()
        .join("\n")
}

fn floor_char_boundary(text: &str, index: usize) -> usize {
    let mut i = index.min(text.len());
    while !text.is_char_boundary(i) {
        i -= 1;
    }
    i
}

fn ceil_char_boundary(text: &str, index: usize) -> usize {
    let mut i = index.min(text.len());
    while !text.is_char_boundary(i) {
        i += 1;
    }
    i
}

/// `arc_readout.shorten`: keep the first `size / 2` bytes and the tail, with
/// one space between, dropping split UTF-8 sequences at the cuts as Python's
/// `decode(errors="ignore")` does. Sizes below three cannot hold both ends
/// and are refused (the Python path then fails its width check).
pub fn shorten(text: &str, size: usize) -> Result<String> {
    if text.len() <= size {
        return Ok(text.to_owned());
    }
    ensure!(size >= 3, "cannot shorten {} bytes into {size}", text.len());
    let left = &text[..floor_char_boundary(text, size / 2)];
    let keep = size - left.len() - 1;
    let right = &text[ceil_char_boundary(text, text.len() - keep)..];
    Ok(format!("{left} {right}"))
}

/// The texts that actually reach the prompt after fitting it to the context.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fitted {
    /// Question as rendered.
    pub question: String,
    /// Options as rendered, in the order given.
    pub options: Vec<String>,
    /// Whether nothing was shortened.
    pub intact: bool,
}

fn i64_of(value: usize) -> Result<i64> {
    i64::try_from(value).context("width overflows i64")
}

/// `arc_readout.make_prompt` without the framing: fit the question and
/// options (in the order given) into `context` byte positions.
pub fn fit_prompt(question: &str, options: &[&str], context: usize) -> Result<Fitted> {
    ensure!(
        !options.is_empty(),
        "cannot render a prompt with no options"
    );
    let lines = format_options(options);
    if frame(&format!("{question}\n{lines}")).len() + 3 <= context {
        return Ok(Fitted {
            question: question.to_owned(),
            options: options.iter().map(|s| (*s).to_owned()).collect(),
            intact: true,
        });
    }
    let ctx = i64_of(context)?;
    let width = |lines: &str| i64_of(frame(&format!("\n{lines}")).len());
    let mut room = ctx - 3 - width(&lines)?;
    let mut kept: Vec<String> = options.iter().map(|s| (*s).to_owned()).collect();
    if room < 8 {
        let n = i64_of(options.len())?;
        let per_option = (ctx - 80 - 4 * n).div_euclid(n);
        ensure!(
            per_option >= 8,
            "science options exceed the byte model context"
        );
        let size = usize::try_from(per_option).context("negative option budget")?;
        kept = options
            .iter()
            .map(|text| shorten(text, size))
            .collect::<Result<_>>()?;
        room = ctx - 3 - width(&format_options(&kept))?;
    }
    let question = if i64_of(question.len())? <= room {
        question.to_owned()
    } else {
        ensure!(
            room >= 3,
            "science question cannot fit the byte model context"
        );
        shorten(question, usize::try_from(room).context("negative room")?)?
    };
    Ok(Fitted {
        question,
        options: kept,
        intact: false,
    })
}

/// Render the readout prompt for options in the given order. Returns the
/// prompt and whether it is intact. Fails exactly where
/// `arc_readout.format_item` raises.
pub fn render_prompt(question: &str, options: &[&str], context: usize) -> Result<(String, bool)> {
    let fitted = fit_prompt(question, options, context)?;
    let prompt = frame(&format!(
        "{}\n{}",
        fitted.question,
        format_options(&fitted.options)
    ));
    ensure!(
        prompt.len() + 3 <= context,
        "rendered prompt exceeds configured context"
    );
    Ok((prompt, fitted.intact))
}

/// How a case's prompt was cut to fit the context.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Truncation {
    /// Nothing shortened.
    Intact,
    /// Only the question lost its middle.
    QuestionCut,
    /// At least one wrong option was clipped; the gold option is intact.
    OptionsClipped,
    /// The gold option was clipped.
    GoldOptionClipped,
}

impl Truncation {
    /// Stable name used in reports.
    pub fn name(self) -> &'static str {
        match self {
            Self::Intact => "intact",
            Self::QuestionCut => "question_cut",
            Self::OptionsClipped => "options_clipped",
            Self::GoldOptionClipped => "gold_option_clipped",
        }
    }
}

/// Original and consumed byte widths of one rendered case (A03). Widths do
/// not depend on the layout: every layout renders the same option multiset
/// behind three-byte letter labels.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Rendering {
    /// Truncation type.
    pub truncation: Truncation,
    /// `"intact"` or `"clipped"`, as `arc_readout.py` reports it.
    pub status: String,
    /// Question bytes before fitting.
    pub question_bytes: usize,
    /// Original question bytes present in the prompt.
    pub question_kept_bytes: usize,
    /// Option bytes before fitting, in dataset order.
    pub option_bytes: Vec<usize>,
    /// Original option bytes present in the prompt, in dataset order.
    pub option_kept_bytes: Vec<usize>,
    /// Positions the unclipped prompt would need (prompt + 3 reserved).
    pub unclipped_width: usize,
    /// Positions the rendered prompt consumes (prompt + 3 reserved).
    pub consumed_width: usize,
}

fn kept_bytes(original: &str, rendered: &str) -> usize {
    if original == rendered {
        original.len()
    } else {
        // A shortened text is `left + " " + right`, both original bytes.
        rendered.len().saturating_sub(1)
    }
}

/// Measure how `question` and the case's options fit into `context`.
pub fn clip_profile(case: &ScienceCase, question: &str, context: usize) -> Result<Rendering> {
    let options: Vec<&str> = case.options.iter().map(String::as_str).collect();
    let fitted = fit_prompt(question, &options, context)?;
    let (prompt, intact) = render_prompt(question, &options, context)?;
    let option_clipped: Vec<bool> = case
        .options
        .iter()
        .zip(&fitted.options)
        .map(|(a, b)| a != b)
        .collect();
    let truncation = if intact {
        Truncation::Intact
    } else if option_clipped.get(case.correct).copied().unwrap_or(false) {
        Truncation::GoldOptionClipped
    } else if option_clipped.iter().any(|&c| c) {
        Truncation::OptionsClipped
    } else {
        Truncation::QuestionCut
    };
    Ok(Rendering {
        truncation,
        status: if intact { "intact" } else { "clipped" }.to_owned(),
        question_bytes: question.len(),
        question_kept_bytes: kept_bytes(question, &fitted.question),
        option_bytes: case.options.iter().map(String::len).collect(),
        option_kept_bytes: case
            .options
            .iter()
            .zip(&fitted.options)
            .map(|(a, b)| kept_bytes(a, b))
            .collect(),
        unclipped_width: frame(&format!("{question}\n{}", format_options(&options))).len() + 3,
        consumed_width: prompt.len() + 3,
    })
}

/// The question a variant row uses for the case at `position`.
pub fn variant_question(cases: &[ScienceCase], position: usize, variant: Variant) -> Result<&str> {
    let pick = |index: usize| -> Result<&str> {
        cases
            .get(index)
            .map(|c| c.question.as_str())
            .with_context(|| format!("no case at position {index}"))
    };
    match variant {
        Variant::Real => pick(position),
        Variant::Blank => Ok(BLANK_QUESTION),
        Variant::Swap => {
            ensure!(
                cases.len() >= 2,
                "the swapped-question control needs at least two cases"
            );
            pick((position + cases.len() / 2) % cases.len())
        }
    }
}

// ---------------------------------------------------------------------------
// Plans, contracts and the readout payload
// ---------------------------------------------------------------------------

/// Everything that must stay fixed for scores to be comparable or for a
/// partial run to be resumed (A15).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScienceContract {
    /// Contract schema version.
    pub version: u32,
    /// Scored objective.
    pub objective: String,
    /// Prompt protocol identifier.
    pub prompt_protocol: String,
    /// Option layouts scored per case.
    pub layouts: LayoutSet,
    /// Question variants scored per case.
    pub variants: Vec<Variant>,
    /// Byte context of the model.
    pub context: usize,
    /// What the readout returns per row.
    pub readout_values: ReadoutValues,
    /// Readout thread count (`RAYON_NUM_THREADS` and `MATMUL_NUM_THREADS`).
    pub threads: usize,
    /// Canonical flags of the preparing command.
    pub flags: String,
    /// SHA-256 of the case file.
    pub cases_sha256: String,
    /// SHA-256 of the readout input payload bytes.
    pub payload_sha256: String,
    /// SHA-256 of the scorer executable that prepared the plan.
    pub scorer_sha256: String,
    /// SHA-256 of the readout binary, when pinned.
    pub readout_sha256: Option<String>,
    /// SHA-256 of the checkpoint weights, when pinned.
    pub checkpoint_sha256: Option<String>,
    /// SHA-256 of the model config, when pinned.
    pub config_sha256: Option<String>,
    /// Options containing non-ASCII text (casefold-order review).
    pub non_ascii_options: usize,
}

/// Field names whose values differ between two contracts.
pub fn contract_differences(a: &ScienceContract, b: &ScienceContract) -> Result<Vec<String>> {
    let (Value::Object(left), Value::Object(right)) =
        (serde_json::to_value(a)?, serde_json::to_value(b)?)
    else {
        bail!("contracts did not serialize as objects");
    };
    let keys: BTreeSet<&String> = left.keys().chain(right.keys()).collect();
    Ok(keys
        .into_iter()
        .filter(|key| left.get(*key) != right.get(*key))
        .map(|key| key.to_string())
        .collect())
}

/// One readout row of a plan; the layout-probe row format without values.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlanRow {
    /// Case ID.
    pub case: String,
    /// Question variant.
    pub variant: Variant,
    /// Layout index (rotation, or the reverse last).
    pub layout: usize,
    /// Dataset option index shown at each letter.
    pub order: Vec<usize>,
    /// Whether this is the reversed canonical order.
    pub reverse: bool,
    /// `"intact"` or `"clipped"`.
    pub status: String,
}

/// Per case and variant rendering record, or the reason it cannot be scored.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CaseRendering {
    /// Case ID.
    pub case: String,
    /// Question variant.
    pub variant: Variant,
    /// Case ID whose question the swap control used.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub question_from: Option<String>,
    /// Widths and truncation, when the prompt rendered.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rendering: Option<Rendering>,
    /// Why the case could not be rendered.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

/// A prepared evaluation: contract, cases, renderings and ordered rows.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SciencePlan {
    /// Run contract.
    pub contract: ScienceContract,
    /// Cases in file order.
    pub cases: Vec<ScienceCase>,
    /// Rendering per case and variant.
    pub renderings: Vec<CaseRendering>,
    /// Readout rows, aligned with the payload.
    pub rows: Vec<PlanRow>,
}

/// One readout input item (the `nina_arc_choice` stdin format).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReadoutItem {
    /// Rendered prompt.
    pub prompt: String,
    /// Number of letters to score.
    pub choices: usize,
    /// Opt-in full-vocabulary log-softmax output.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub log_probs: bool,
}

/// Inputs to [`prepare`] beyond the cases.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrepareOptions {
    /// Byte context of the model.
    pub context: usize,
    /// Option layouts.
    pub layouts: LayoutSet,
    /// Question variants; `Real` is always scored first.
    pub variants: Vec<Variant>,
    /// Request full-vocabulary log-softmax values.
    pub log_probs: bool,
    /// Readout thread count.
    pub threads: usize,
    /// SHA-256 of the case file.
    pub cases_sha256: String,
    /// SHA-256 of the scorer executable.
    pub scorer_sha256: String,
    /// Optional readout binary pin.
    pub readout_sha256: Option<String>,
    /// Optional checkpoint pin.
    pub checkpoint_sha256: Option<String>,
    /// Optional config pin.
    pub config_sha256: Option<String>,
}

fn valid_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}

/// Build the plan and the readout payload. A case that cannot be rendered is
/// kept in the plan with its error and contributes no rows, so accounting
/// still reports it.
pub fn prepare(
    cases: Vec<ScienceCase>,
    options: &PrepareOptions,
) -> Result<(SciencePlan, Vec<ReadoutItem>)> {
    ensure!(options.threads > 0, "threads must be positive");
    ensure!(options.context >= 4, "context must hold at least one byte");
    for pin in [
        Some(&options.cases_sha256),
        Some(&options.scorer_sha256),
        options.readout_sha256.as_ref(),
        options.checkpoint_sha256.as_ref(),
        options.config_sha256.as_ref(),
    ]
    .into_iter()
    .flatten()
    {
        ensure!(valid_sha256(pin), "invalid SHA-256 pin {pin:?}");
    }
    let mut variants = vec![Variant::Real];
    for v in &options.variants {
        if !variants.contains(v) {
            variants.push(*v);
        }
    }
    for case in &cases {
        case.validate()?;
    }
    let mut renderings = Vec::new();
    let mut rows = Vec::new();
    let mut payload = Vec::new();
    for (position, case) in cases.iter().enumerate() {
        let orders = layout_orders(&case.question, &case.options, options.layouts)?;
        for &variant in &variants {
            let question = variant_question(&cases, position, variant)?;
            let question_from = (variant == Variant::Swap)
                .then(|| cases.get((position + cases.len() / 2) % cases.len()))
                .flatten()
                .map(|c| c.id.clone());
            let rendered = clip_profile(case, question, options.context).and_then(|profile| {
                let mut items = Vec::with_capacity(orders.len());
                for (order, _) in &orders {
                    let ordered: Vec<&str> = order
                        .iter()
                        .map(|&i| case.options.get(i).map(String::as_str))
                        .collect::<Option<_>>()
                        .context("layout index outside the options")?;
                    items.push(render_prompt(question, &ordered, options.context)?.0);
                }
                Ok((profile, items))
            });
            match rendered {
                Ok((profile, prompts)) => {
                    for (layout, ((order, reverse), prompt)) in
                        orders.iter().zip(prompts).enumerate()
                    {
                        rows.push(PlanRow {
                            case: case.id.clone(),
                            variant,
                            layout,
                            order: order.clone(),
                            reverse: *reverse,
                            status: profile.status.clone(),
                        });
                        payload.push(ReadoutItem {
                            prompt,
                            choices: order.len(),
                            log_probs: options.log_probs,
                        });
                    }
                    renderings.push(CaseRendering {
                        case: case.id.clone(),
                        variant,
                        question_from,
                        rendering: Some(profile),
                        error: None,
                    });
                }
                Err(error) => renderings.push(CaseRendering {
                    case: case.id.clone(),
                    variant,
                    question_from,
                    rendering: None,
                    error: Some(format!("{error:#}")),
                }),
            }
        }
    }
    let payload_bytes = serde_json::to_vec(&payload)?;
    let flags = format!(
        "--context {} --layouts {} --variants {} --threads {}{}",
        options.context,
        match options.layouts {
            LayoutSet::Canonical => "canonical",
            LayoutSet::AllPositions => "all-positions",
        },
        variants
            .iter()
            .map(|v| v.name())
            .collect::<Vec<_>>()
            .join(","),
        options.threads,
        if options.log_probs {
            " --log-probs"
        } else {
            ""
        },
    );
    let non_ascii_options = cases
        .iter()
        .flat_map(|c| &c.options)
        .filter(|o| !o.is_ascii())
        .count();
    let contract = ScienceContract {
        version: CONTRACT_VERSION,
        objective: OBJECTIVE.to_owned(),
        prompt_protocol: PROMPT_PROTOCOL.to_owned(),
        layouts: options.layouts,
        variants,
        context: options.context,
        readout_values: if options.log_probs {
            ReadoutValues::LogSoftmax
        } else {
            ReadoutValues::RawLogits
        },
        threads: options.threads,
        flags,
        cases_sha256: options.cases_sha256.clone(),
        payload_sha256: sha256_hex(&payload_bytes),
        scorer_sha256: options.scorer_sha256.clone(),
        readout_sha256: options.readout_sha256.clone(),
        checkpoint_sha256: options.checkpoint_sha256.clone(),
        config_sha256: options.config_sha256.clone(),
        non_ascii_options,
    };
    Ok((
        SciencePlan {
            contract,
            cases,
            renderings,
            rows,
        },
        payload,
    ))
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let name = path
        .file_name()
        .context("output path has no file name")?
        .to_string_lossy();
    let tmp = path.with_file_name(format!(".{name}.{}.tmp", std::process::id()));
    std::fs::write(&tmp, bytes).with_context(|| format!("write {}", tmp.display()))?;
    std::fs::rename(&tmp, path).with_context(|| format!("publish {}", path.display()))?;
    Ok(())
}

/// Write `plan.json` and `readout-input.json` into `dir`. A directory that
/// already holds a plan is reused only when the contract and rows are
/// identical; otherwise the call fails naming the changed contract fields
/// and leaves the existing files untouched.
pub fn prepare_into(dir: &Path, plan: &SciencePlan, payload: &[ReadoutItem]) -> Result<bool> {
    std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
    let plan_path = dir.join("plan.json");
    if plan_path.try_exists()? {
        let existing: SciencePlan = serde_json::from_slice(&std::fs::read(&plan_path)?)
            .with_context(|| format!("parse {}", plan_path.display()))?;
        let changed = contract_differences(&existing.contract, &plan.contract)?;
        ensure!(
            changed.is_empty() && existing == *plan,
            "refusing to resume {}: the contract changed in [{}]; keep the existing evidence \
             and prepare into a new directory",
            dir.display(),
            changed.join(", ")
        );
        return Ok(false);
    }
    write_atomic(
        &dir.join("readout-input.json"),
        &serde_json::to_vec(payload)?,
    )?;
    write_atomic(&plan_path, &serde_json::to_vec_pretty(plan)?)?;
    Ok(true)
}

// ---------------------------------------------------------------------------
// Resumable journal of readout values
// ---------------------------------------------------------------------------

/// Run-time identity of the process appending readout values.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuntimePins {
    /// Readout thread count used for this chunk.
    pub threads: usize,
    /// SHA-256 of the scorer executable.
    pub scorer_sha256: String,
    /// SHA-256 of the readout binary, if known.
    pub readout_sha256: Option<String>,
    /// SHA-256 of the checkpoint, if known.
    pub checkpoint_sha256: Option<String>,
}

/// One contiguous block of readout rows.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JournalChunk {
    /// Index of the first plan row.
    pub start: usize,
    /// Readout values, one array per row (lexemes kept exactly).
    pub values: Vec<Vec<serde_json::Number>>,
}

/// Append-only record of readout values under one contract.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScienceJournal {
    /// The contract every chunk was produced under.
    pub contract: ScienceContract,
    /// SHA-256 of the plan file.
    pub plan_sha256: String,
    /// Chunks in row order.
    pub chunks: Vec<JournalChunk>,
}

/// Progress after an append.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct JournalProgress {
    /// Rows recorded.
    pub completed: usize,
    /// Rows planned.
    pub planned: usize,
    /// Whether this call changed the journal.
    pub appended: bool,
}

impl ScienceJournal {
    /// Rows recorded so far.
    pub fn completed(&self) -> usize {
        self.chunks.iter().map(|c| c.values.len()).sum()
    }

    /// All values in row order, once the journal covers the plan.
    pub fn values(&self, plan: &SciencePlan) -> Result<Vec<Vec<serde_json::Number>>> {
        ensure!(
            self.completed() == plan.rows.len(),
            "journal holds {} of {} planned rows",
            self.completed(),
            plan.rows.len()
        );
        Ok(self.chunks.iter().flat_map(|c| c.values.clone()).collect())
    }
}

/// Append a chunk of readout values. Refuses — leaving the journal file
/// byte-for-byte unchanged — when the runtime differs from the plan's
/// contract (threads, scorer, readout or checkpoint pin), when the journal
/// was written under another contract or plan, or when the chunk does not
/// extend the recorded prefix. An identical retry is accepted without change.
pub fn journal_append(
    path: &Path,
    plan: &SciencePlan,
    plan_sha256: &str,
    runtime: &RuntimePins,
    chunk: JournalChunk,
) -> Result<JournalProgress> {
    let mut current = plan.contract.clone();
    current.threads = runtime.threads;
    current.scorer_sha256 = runtime.scorer_sha256.clone();
    current.readout_sha256 = runtime.readout_sha256.clone();
    current.checkpoint_sha256 = runtime.checkpoint_sha256.clone();
    let changed = contract_differences(&plan.contract, &current)?;
    ensure!(
        changed.is_empty(),
        "refusing to resume: this run differs from the plan contract in [{}]",
        changed.join(", ")
    );
    let mut journal = if path.try_exists()? {
        let journal: ScienceJournal = serde_json::from_slice(&std::fs::read(path)?)
            .with_context(|| format!("parse {}", path.display()))?;
        let changed = contract_differences(&journal.contract, &current)?;
        ensure!(
            changed.is_empty(),
            "refusing to resume {}: the journal was recorded under a different contract [{}]",
            path.display(),
            changed.join(", ")
        );
        ensure!(
            journal.plan_sha256 == plan_sha256,
            "refusing to resume {}: the journal belongs to another plan",
            path.display()
        );
        journal
    } else {
        ScienceJournal {
            contract: current,
            plan_sha256: plan_sha256.to_owned(),
            chunks: Vec::new(),
        }
    };
    if journal.chunks.contains(&chunk) {
        return Ok(JournalProgress {
            completed: journal.completed(),
            planned: plan.rows.len(),
            appended: false,
        });
    }
    let completed = journal.completed();
    ensure!(
        chunk.start == completed,
        "chunk starts at row {} but the journal has {completed} rows",
        chunk.start
    );
    ensure!(!chunk.values.is_empty(), "chunk has no rows");
    let end = completed + chunk.values.len();
    let planned = plan
        .rows
        .get(completed..end)
        .with_context(|| format!("chunk ends at row {end} beyond {} planned", plan.rows.len()))?;
    for (offset, (row, values)) in planned.iter().zip(&chunk.values).enumerate() {
        ensure!(
            values.len() == row.order.len(),
            "row {} has {} values for {} choices",
            completed + offset,
            values.len(),
            row.order.len()
        );
        for v in values {
            exact_f64(v)?;
        }
    }
    journal.chunks.push(chunk);
    write_atomic(path, &serde_json::to_vec(&journal)?)?;
    Ok(JournalProgress {
        completed: journal.completed(),
        planned: plan.rows.len(),
        appended: true,
    })
}

// ---------------------------------------------------------------------------
// Scored splits
// ---------------------------------------------------------------------------

/// Parse a JSON number exactly from its lexeme (correctly rounded, as
/// Python's `float`), refusing non-finite values.
pub fn exact_f64(number: &serde_json::Number) -> Result<f64> {
    let value: f64 = number
        .to_string()
        .parse()
        .with_context(|| format!("readout value {number} is not a number"))?;
    ensure!(value.is_finite(), "readout value {number} is not finite");
    Ok(value)
}

/// A plan row with its readout values, or why the values are unusable.
#[derive(Debug, Clone, PartialEq)]
pub struct ScoredRow {
    /// The plan row.
    pub row: PlanRow,
    /// Values by letter position.
    pub values: std::result::Result<Vec<f64>, String>,
}

/// Run identity carried into the report (E05/E07).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Provenance {
    /// Who produced the answers.
    pub provider: String,
    /// SHA-256 of the case data.
    pub dataset_sha256: Option<String>,
    /// SHA-256 of the checkpoint.
    pub checkpoint_sha256: Option<String>,
    /// SHA-256 of the readout binary.
    pub readout_sha256: Option<String>,
    /// SHA-256 of the plan or probe file.
    pub input_sha256: Option<String>,
    /// SHA-256 of the logits file.
    pub logits_sha256: Option<String>,
    /// Declared readout thread count.
    pub threads: Option<usize>,
    /// What the values are.
    pub readout_values: ReadoutValues,
    /// The run contract, for native plans.
    pub contract: Option<ScienceContract>,
}

/// Cases with every readout row and its values.
#[derive(Debug, Clone, PartialEq)]
pub struct ScoredSplit {
    /// Cases in file order.
    pub cases: Vec<ScienceCase>,
    /// Rows with values.
    pub rows: Vec<ScoredRow>,
    /// Rendering records (recomputed for probes).
    pub renderings: Vec<CaseRendering>,
    /// Byte context.
    pub context: usize,
    /// Run identity.
    pub provenance: Provenance,
}

fn score_values(
    values: &[serde_json::Number],
    row: &PlanRow,
) -> std::result::Result<Vec<f64>, String> {
    if values.len() != row.order.len() {
        return Err(format!(
            "readout returned {} values for {} choices",
            values.len(),
            row.order.len()
        ));
    }
    values
        .iter()
        .map(|v| exact_f64(v).map_err(|e| format!("{e:#}")))
        .collect()
}

/// Join a plan with the readout output (one value array per plan row).
pub fn join_plan(
    plan: &SciencePlan,
    logits: &[Vec<serde_json::Number>],
    mut provenance: Provenance,
) -> Result<ScoredSplit> {
    ensure!(
        logits.len() == plan.rows.len(),
        "readout returned {} rows for {} planned rows",
        logits.len(),
        plan.rows.len()
    );
    let rows = plan
        .rows
        .iter()
        .zip(logits)
        .map(|(row, values)| ScoredRow {
            row: row.clone(),
            values: score_values(values, row),
        })
        .collect();
    provenance.threads = Some(plan.contract.threads);
    provenance.readout_values = plan.contract.readout_values;
    provenance.dataset_sha256 = Some(plan.contract.cases_sha256.clone());
    if provenance.checkpoint_sha256.is_none() {
        provenance.checkpoint_sha256 = plan.contract.checkpoint_sha256.clone();
    }
    if provenance.readout_sha256.is_none() {
        provenance.readout_sha256 = plan.contract.readout_sha256.clone();
    }
    provenance.contract = Some(plan.contract.clone());
    Ok(ScoredSplit {
        cases: plan.cases.clone(),
        rows,
        renderings: plan.renderings.clone(),
        context: plan.contract.context,
        provenance,
    })
}

#[derive(Deserialize)]
struct ProbeRow {
    case: String,
    variant: Variant,
    layout: usize,
    order: Vec<usize>,
    reverse: bool,
    #[serde(default)]
    status: String,
    logits: Vec<serde_json::Number>,
}

#[derive(Deserialize)]
struct ProbeFile {
    cases: Vec<ScienceCase>,
    rows: Vec<ProbeRow>,
    #[serde(default)]
    threads: Option<usize>,
    #[serde(default)]
    checkpoint: Option<String>,
    #[serde(default)]
    split_sha256: Option<String>,
    #[serde(default)]
    contract: Option<ScienceContract>,
}

/// Read a probe: the `layout_probe.py` output (`cases` plus `rows` carrying
/// `logits`) or a native joined split written by [`probe_json`].
pub fn parse_probe(
    bytes: &[u8],
    context: usize,
    mut provenance: Provenance,
) -> Result<ScoredSplit> {
    let probe: ProbeFile = serde_json::from_slice(bytes).context("parse probe JSON")?;
    let mut ids = BTreeSet::new();
    for case in &probe.cases {
        case.validate()?;
        ensure!(
            ids.insert(case.id.clone()),
            "probe case {} repeats",
            case.id
        );
    }
    let rows: Vec<ScoredRow> = probe
        .rows
        .into_iter()
        .map(|r| {
            let row = PlanRow {
                case: r.case,
                variant: r.variant,
                layout: r.layout,
                order: r.order,
                reverse: r.reverse,
                status: r.status,
            };
            let values = score_values(&r.logits, &row);
            ScoredRow { row, values }
        })
        .collect();
    for row in &rows {
        ensure!(
            ids.contains(&row.row.case),
            "probe row names unknown case {}",
            row.row.case
        );
    }
    let context = probe
        .contract
        .as_ref()
        .map_or(context, |contract| contract.context);
    let mut renderings = Vec::new();
    let variants: BTreeSet<Variant> = rows.iter().map(|r| r.row.variant).collect();
    for (position, case) in probe.cases.iter().enumerate() {
        for &variant in &variants {
            let question = variant_question(&probe.cases, position, variant)?;
            let profile = clip_profile(case, question, context);
            renderings.push(CaseRendering {
                case: case.id.clone(),
                variant,
                question_from: (variant == Variant::Swap)
                    .then(|| {
                        probe
                            .cases
                            .get((position + probe.cases.len() / 2) % probe.cases.len())
                    })
                    .flatten()
                    .map(|c| c.id.clone()),
                error: profile.as_ref().err().map(|e| format!("{e:#}")),
                rendering: profile.ok(),
            });
        }
    }
    if provenance.threads.is_none() {
        provenance.threads = probe.threads;
    }
    if provenance.dataset_sha256.is_none() {
        provenance.dataset_sha256 = probe.split_sha256;
    }
    if provenance.checkpoint_sha256.is_none() {
        provenance.checkpoint_sha256 = probe
            .contract
            .as_ref()
            .and_then(|c| c.checkpoint_sha256.clone());
    }
    if provenance.provider.is_empty() {
        provenance.provider = probe
            .checkpoint
            .map_or_else(|| "unknown".to_owned(), |c| format!("readout:{c}"));
    }
    if let Some(contract) = probe.contract {
        provenance.readout_values = contract.readout_values;
        provenance.contract = Some(contract);
    }
    Ok(ScoredSplit {
        cases: probe.cases,
        rows,
        renderings,
        context,
        provenance,
    })
}

/// Serialize a scored split in the probe format (`cases` and `rows` with
/// `logits`), readable by [`parse_probe`] and `science_report.py --probe`.
pub fn probe_json(split: &ScoredSplit) -> Value {
    let rows: Vec<Value> = split
        .rows
        .iter()
        .map(|r| {
            json!({
                "case": r.row.case, "variant": r.row.variant, "layout": r.row.layout,
                "order": r.row.order, "reverse": r.row.reverse, "status": r.row.status,
                "logits": r.values.as_ref().ok(), "error": r.values.as_ref().err(),
            })
        })
        .collect();
    json!({
        "cases": split.cases, "rows": rows, "threads": split.provenance.threads,
        "split_sha256": split.provenance.dataset_sha256, "contract": split.provenance.contract,
    })
}

// ---------------------------------------------------------------------------
// Per-case scoring
// ---------------------------------------------------------------------------

/// `arc_readout.choice`: the highest score, ties to the larger casefolded
/// option text, then to the first index.
pub fn choose(scores: &[f64], options: &[String]) -> Option<usize> {
    let mut best: Option<(usize, f64, String)> = None;
    for (i, (&score, option)) in scores.iter().zip(options).enumerate() {
        let fold = casefold(option);
        let better = match &best {
            None => true,
            Some((_, top, top_fold)) => match score.total_cmp(top) {
                std::cmp::Ordering::Greater => true,
                std::cmp::Ordering::Less => false,
                std::cmp::Ordering::Equal => fold > *top_fold,
            },
        };
        if better {
            best = Some((i, score, fold));
        }
    }
    best.map(|(i, _, _)| i)
}

/// One layout's readout for a case.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LayoutReadout {
    /// Layout index from the plan.
    pub layout: usize,
    /// Whether this is the reversed canonical order.
    pub reverse: bool,
    /// Rotation of the canonical order (`None` for the reverse).
    pub rotation: Option<usize>,
    /// Dataset option shown at each letter.
    pub order: Vec<usize>,
    /// Values by letter.
    pub values: Vec<f64>,
    /// Dataset option with the highest value in this layout.
    pub winner: usize,
    /// Letter of the winner.
    pub winner_letter: char,
}

/// All readouts of one case under one question variant.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct VariantScore {
    /// Question variant.
    pub variant: Variant,
    /// Per-layout values.
    pub layouts: Vec<LayoutReadout>,
    /// Canonical two-layout scores by dataset option.
    pub canonical: Option<Vec<f64>>,
    /// Canonical choice.
    pub canonical_choice: Option<usize>,
    /// Mean over all cyclic rotations, by dataset option.
    pub debiased: Option<Vec<f64>>,
    /// Debiased choice.
    pub debiased_choice: Option<usize>,
    /// Number of distinct per-layout winners.
    pub distinct_winners: usize,
    /// Layouts whose winner differs from the canonical choice.
    pub layouts_off_canonical: Option<usize>,
    /// Mean over options of the variance of the row-centred value across
    /// cyclic rotations (0 for a model with no position sensitivity).
    pub rotation_variance: Option<f64>,
    /// Why this case cannot be scored.
    pub error: Option<String>,
}

fn is_permutation(order: &[usize], n: usize) -> bool {
    let mut seen = vec![false; n];
    order.len() == n
        && order
            .iter()
            .all(|&i| i < n && !std::mem::replace(&mut seen[i], true))
}

fn score_variant(case: &ScienceCase, variant: Variant, rows: &[&ScoredRow]) -> VariantScore {
    let mut out = VariantScore {
        variant,
        layouts: Vec::new(),
        canonical: None,
        canonical_choice: None,
        debiased: None,
        debiased_choice: None,
        distinct_winners: 0,
        layouts_off_canonical: None,
        rotation_variance: None,
        error: None,
    };
    let n = case.options.len();
    if rows.is_empty() {
        out.error = Some("no readout rows".to_owned());
        return out;
    }
    let mut valid = Vec::new();
    for row in rows {
        match &row.values {
            Err(e) => {
                out.error = Some(format!("layout {}: {e}", row.row.layout));
                return out;
            }
            Ok(values) => {
                if !is_permutation(&row.row.order, n) {
                    out.error = Some(format!(
                        "layout {} order is not a permutation",
                        row.row.layout
                    ));
                    return out;
                }
                valid.push((&row.row, values.clone()));
            }
        }
    }
    let reverse_rows: Vec<_> = valid.iter().filter(|(r, _)| r.reverse).collect();
    let base: Vec<usize> = match reverse_rows.as_slice() {
        [(row, _)] => row.order.iter().rev().copied().collect(),
        [] => match canonical_order(&case.question, &case.options) {
            Ok(order) => order,
            Err(e) => {
                out.error = Some(format!("{e:#}"));
                return out;
            }
        },
        _ => {
            out.error = Some("more than one reversed layout".to_owned());
            return out;
        }
    };
    let rotation_of = |order: &[usize]| -> Option<usize> {
        (0..n).find(|&k| {
            let mut rotated = base.clone();
            rotated.rotate_left(k);
            rotated == order
        })
    };
    for (row, values) in &valid {
        // First maximum, as `max(range(n), key=logits)` picks it.
        let mut winner_letter_index = 0;
        for (i, value) in values.iter().enumerate() {
            if values
                .get(winner_letter_index)
                .is_some_and(|top| value > top)
            {
                winner_letter_index = i;
            }
        }
        let winner = row.order.get(winner_letter_index).copied().unwrap_or(0);
        out.layouts.push(LayoutReadout {
            layout: row.layout,
            reverse: row.reverse,
            rotation: if row.reverse {
                None
            } else {
                rotation_of(&row.order)
            },
            order: row.order.clone(),
            values: values.clone(),
            winner,
            winner_letter: LETTERS.get(winner_letter_index).copied().unwrap_or('?'),
        });
    }
    let distinct: BTreeSet<usize> = out.layouts.iter().map(|l| l.winner).collect();
    out.distinct_winners = distinct.len();
    // Canonical: rotation 0 then the reverse, each divided by two, exactly
    // as `decode_batch` accumulates.
    let first = out
        .layouts
        .iter()
        .find(|l| l.rotation == Some(0) && !l.reverse);
    let reverse = out.layouts.iter().find(|l| l.reverse);
    if let (Some(first), Some(reverse)) = (first, reverse) {
        let mut scores = vec![0.0_f64; n];
        for layout in [first, reverse] {
            for (&index, &value) in layout.order.iter().zip(&layout.values) {
                scores[index] += value / 2.0;
            }
        }
        out.canonical_choice = choose(&scores, &case.options);
        out.canonical = Some(scores);
    }
    // Debiased: every rotation exactly once, accumulated in rotation order.
    let mut by_rotation: Vec<Option<&LayoutReadout>> = vec![None; n];
    let mut duplicate = false;
    for layout in &out.layouts {
        if let Some(k) = layout.rotation {
            duplicate |= by_rotation[k].replace(layout).is_some();
        }
    }
    if !duplicate && by_rotation.iter().all(Option::is_some) {
        let mut scores = vec![0.0_f64; n];
        let mut centred: Vec<Vec<f64>> = vec![Vec::with_capacity(n); n];
        for layout in by_rotation.iter().flatten() {
            let mean = layout.values.iter().sum::<f64>() / n as f64; // audit-allow: n <= 8
            for (&index, &value) in layout.order.iter().zip(&layout.values) {
                scores[index] += value / n as f64; // audit-allow: n <= 8
                centred[index].push(value - mean);
            }
        }
        let variance: f64 = centred
            .iter()
            .map(|v| {
                let m = v.iter().sum::<f64>() / v.len() as f64; // audit-allow: n <= 8
                let len = v.len() as f64; // audit-allow: n <= 8
                v.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / len
            })
            .sum::<f64>()
            / n as f64; // audit-allow: n <= 8
        out.rotation_variance = Some(variance);
        out.debiased_choice = choose(&scores, &case.options);
        out.debiased = Some(scores);
    }
    if let Some(choice) = out.canonical_choice {
        out.layouts_off_canonical = Some(out.layouts.iter().filter(|l| l.winner != choice).count());
    }
    if out.canonical.is_none() && out.debiased.is_none() {
        out.error = Some("rows cover neither the canonical pair nor every rotation".to_owned());
    }
    out
}

/// Score every case and variant of a split.
pub fn score_split(split: &ScoredSplit) -> BTreeMap<(String, Variant), VariantScore> {
    let mut grouped: BTreeMap<(String, Variant), Vec<&ScoredRow>> = BTreeMap::new();
    for row in &split.rows {
        grouped
            .entry((row.row.case.clone(), row.row.variant))
            .or_default()
            .push(row);
    }
    let variants: BTreeSet<Variant> = split
        .rows
        .iter()
        .map(|r| r.row.variant)
        .chain(std::iter::once(Variant::Real))
        .collect();
    let mut out = BTreeMap::new();
    for case in &split.cases {
        for &variant in &variants {
            let key = (case.id.clone(), variant);
            let rows = grouped.get(&key).map(Vec::as_slice).unwrap_or(&[]);
            let mut score = score_variant(case, variant, rows);
            if let Some(error) = split
                .renderings
                .iter()
                .find(|r| r.case == case.id && r.variant == variant)
                .and_then(|r| r.error.clone())
            {
                score.error = Some(format!("prompt: {error}"));
            }
            out.insert(key, score);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Calibration and abstention (A17)
// ---------------------------------------------------------------------------

/// Which option scores a protocol uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Basis {
    /// Canonical two-layout average.
    Canonical,
    /// Mean over all cyclic rotations.
    Debiased,
}

fn basis_scores(score: &VariantScore, basis: Basis) -> Option<(&Vec<f64>, usize)> {
    match basis {
        Basis::Canonical => score.canonical.as_ref().zip(score.canonical_choice),
        Basis::Debiased => score.debiased.as_ref().zip(score.debiased_choice),
    }
}

/// Softmax of `scores / temperature`.
pub fn softmax(scores: &[f64], temperature: f64) -> Vec<f64> {
    let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = scores
        .iter()
        .map(|s| ((s - max) / temperature).exp())
        .collect();
    let total: f64 = exps.iter().sum();
    exps.into_iter().map(|e| e / total).collect()
}

fn mean_nll(samples: &[(Vec<f64>, usize)], temperature: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    samples
        .iter()
        .map(|(scores, gold)| {
            let p = softmax(scores, temperature);
            -p.get(*gold).copied().unwrap_or(0.0).max(1e-300).ln()
        })
        .sum::<f64>()
        / samples.len() as f64 // audit-allow: a case count
}

/// Fit the softmax temperature by minimising mean negative log-likelihood
/// (golden-section search on `ln T` over `[ln 0.01, ln 100]`; the NLL is
/// unimodal in `ln T`).
pub fn fit_temperature(samples: &[(Vec<f64>, usize)]) -> f64 {
    if samples.is_empty() {
        return 1.0;
    }
    let (mut lo, mut hi) = (0.01_f64.ln(), 100.0_f64.ln());
    let ratio = (5.0_f64.sqrt() - 1.0) / 2.0;
    let mut a = hi - ratio * (hi - lo);
    let mut b = lo + ratio * (hi - lo);
    let mut fa = mean_nll(samples, a.exp());
    let mut fb = mean_nll(samples, b.exp());
    for _ in 0..200 {
        if fa <= fb {
            hi = b;
            b = a;
            fb = fa;
            a = hi - ratio * (hi - lo);
            fa = mean_nll(samples, a.exp());
        } else {
            lo = a;
            a = b;
            fa = fb;
            b = lo + ratio * (hi - lo);
            fb = mean_nll(samples, b.exp());
        }
    }
    ((lo + hi) / 2.0).exp()
}

/// Fit the confidence threshold that maximises `correct - penalty * wrong`
/// over answered cases (abstentions score zero); ties keep more coverage.
/// `None` means abstain on everything.
pub fn fit_threshold(samples: &[(f64, bool)], wrong_penalty: f64) -> Option<f64> {
    let mut sorted: Vec<(f64, bool)> = samples.to_vec();
    sorted.sort_by(|a, b| b.0.total_cmp(&a.0));
    // Abstaining everywhere scores zero; each prefix of the confidence
    // ranking (whole tie groups at a time) is one candidate threshold, and
    // later prefixes cover more, so `>=` keeps coverage on ties.
    let mut best_utility = 0.0_f64;
    let mut best: Option<f64> = None;
    let mut utility = 0.0;
    let mut rest = sorted.as_slice();
    while let Some(&(confidence, _)) = rest.first() {
        let group = rest
            .iter()
            .take_while(|(c, _)| c.total_cmp(&confidence).is_eq())
            .count();
        let (head, tail) = rest.split_at(group);
        utility += head
            .iter()
            .map(|(_, right)| if *right { 1.0 } else { -wrong_penalty })
            .sum::<f64>();
        rest = tail;
        if utility >= best_utility {
            best_utility = utility;
            best = Some(confidence);
        }
    }
    best
}

/// A fitted calibration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Calibration {
    /// Score basis.
    pub basis: Basis,
    /// Softmax temperature.
    pub temperature: f64,
    /// Answer when confidence is at least this; `None` abstains everywhere.
    pub threshold: Option<f64>,
    /// Utility penalty per wrong answer used to fit the threshold.
    pub wrong_penalty: f64,
    /// Cases the fit used.
    pub fit_cases: usize,
    /// Mean NLL on the fit cases at the fitted temperature.
    pub fit_nll: f64,
    /// Whether the fit used the evaluated split itself (not a dev split).
    pub in_sample: bool,
    /// SHA-256 of the fit split's cases, when known.
    pub fit_dataset_sha256: Option<String>,
}

fn calibration_samples(
    split: &ScoredSplit,
    scores: &BTreeMap<(String, Variant), VariantScore>,
    basis: Basis,
) -> Vec<(Vec<f64>, usize)> {
    split
        .cases
        .iter()
        .filter_map(|case| {
            let score = scores.get(&(case.id.clone(), Variant::Real))?;
            if score.error.is_some() {
                return None;
            }
            basis_scores(score, basis).map(|(s, _)| (s.clone(), case.correct))
        })
        .collect()
}

/// Fit temperature and threshold on `fit` (dev) only.
pub fn fit_calibration(
    fit: &ScoredSplit,
    basis: Basis,
    wrong_penalty: f64,
    in_sample: bool,
) -> Result<Calibration> {
    ensure!(
        wrong_penalty.is_finite() && wrong_penalty >= 0.0,
        "wrong-answer penalty must be finite and non-negative"
    );
    let scores = score_split(fit);
    let samples = calibration_samples(fit, &scores, basis);
    ensure!(
        !samples.is_empty(),
        "the calibration split has no scorable cases on the {basis:?} basis"
    );
    let temperature = fit_temperature(&samples);
    let confidences: Vec<(f64, bool)> = samples
        .iter()
        .map(|(s, gold)| {
            let p = softmax(s, temperature);
            let top = p.iter().copied().fold(0.0, f64::max);
            let choice = choose_from_probs(&p);
            (top, choice == Some(*gold))
        })
        .collect();
    Ok(Calibration {
        basis,
        temperature,
        threshold: fit_threshold(&confidences, wrong_penalty),
        wrong_penalty,
        fit_cases: samples.len(),
        fit_nll: mean_nll(&samples, temperature),
        in_sample,
        fit_dataset_sha256: fit.provenance.dataset_sha256.clone(),
    })
}

fn choose_from_probs(p: &[f64]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for (i, v) in p.iter().enumerate() {
        if best.is_none_or(|b| *v > p[b]) {
            best = Some(i);
        }
    }
    best
}

// ---------------------------------------------------------------------------
// Report
// ---------------------------------------------------------------------------

/// Optional inputs to [`analyze`].
#[derive(Debug, Clone, Default)]
pub struct AnalyzeOptions<'a> {
    /// Development split used to fit calibration (never the evaluated split
    /// unless `None`, in which case the fit is in-sample and flagged).
    pub fit: Option<&'a ScoredSplit>,
    /// Incumbent choices by case ID, for paired statistics.
    pub incumbent: Option<&'a BTreeMap<String, usize>>,
    /// Name of the incumbent report.
    pub incumbent_name: Option<String>,
    /// Training cases, for train-derived comparators.
    pub train: Option<&'a [ScienceCase]>,
    /// A probe whose real-question rows give a non-hindsight letter prior.
    pub prior: Option<&'a ScoredSplit>,
    /// Utility penalty per wrong answer for the abstention threshold.
    pub wrong_penalty: f64,
}

/// Outcome of one case under one protocol.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    /// Correct answer.
    Correct,
    /// Wrong answer.
    Wrong,
    /// Abstained under the calibrated threshold.
    Abstained,
    /// No usable readout.
    Error,
}

fn accuracy_block(correct: usize, n: usize) -> Value {
    let (lo, hi) = wilson(correct, n);
    json!({
        "correct": correct, "cases": n,
        "accuracy": if n == 0 { Value::Null } else { json!(correct as f64 / n as f64) }, // audit-allow: counts
        "wilson95": [lo, hi],
    })
}

fn paired_block(challenger: &[bool], incumbent: &[bool]) -> Value {
    let mut counts = PairedCounts::default();
    for (&a, &b) in challenger.iter().zip(incumbent) {
        counts.record(a, b);
    }
    let n = counts.total();
    json!({
        "cases": n, "both_correct": counts.both, "gains": counts.gains,
        "losses": counts.losses, "neither": counts.neither,
        "challenger": accuracy_block(counts.both + counts.gains, n),
        "incumbent": accuracy_block(counts.both + counts.losses, n),
        "difference": counts.difference(),
        "difference_newcombe95": newcombe_paired(counts),
        "difference_wald95": wald_paired(counts),
        "mcnemar_exact_p": mcnemar_exact(counts.gains, counts.losses),
    })
}

/// Per-letter prior: mean row-centred value by letter position, for each
/// option count. Uses cyclic rotations when present (content-balanced),
/// otherwise every layout.
pub fn letter_prior(
    scores: &BTreeMap<(String, Variant), VariantScore>,
) -> BTreeMap<usize, (Vec<f64>, &'static str)> {
    let mut sums: BTreeMap<usize, (Vec<f64>, usize, bool)> = BTreeMap::new();
    let real: Vec<&VariantScore> = scores
        .iter()
        .filter(|((_, v), s)| *v == Variant::Real && s.error.is_none())
        .map(|(_, s)| s)
        .collect();
    for score in real {
        let cyclic = score.debiased.is_some();
        for layout in &score.layouts {
            if cyclic && layout.rotation.is_none() {
                continue;
            }
            let n = layout.values.len();
            let entry = sums.entry(n).or_insert_with(|| (vec![0.0; n], 0, true));
            entry.2 &= cyclic;
            let mean = layout.values.iter().sum::<f64>() / n as f64; // audit-allow: n <= 8
            for (slot, value) in entry.0.iter_mut().zip(&layout.values) {
                *slot += value - mean;
            }
            entry.1 += 1;
        }
    }
    sums.into_iter()
        .map(|(n, (sum, rows, cyclic))| {
            let rows = rows.max(1) as f64; // audit-allow: a row count
            (
                n,
                (
                    sum.into_iter().map(|s| s / rows).collect(),
                    if cyclic {
                        "cyclic_rotations"
                    } else {
                        "available_layouts"
                    },
                ),
            )
        })
        .collect()
}

/// The canonical choice a model would make if its letter values were exactly
/// `prior` in every layout (a position-only model).
pub fn prior_only_choice(case: &ScienceCase, prior: &[f64]) -> Option<usize> {
    let base = canonical_order(&case.question, &case.options).ok()?;
    let n = base.len();
    if prior.len() != n {
        return None;
    }
    let mut scores = vec![0.0_f64; n];
    for (position, &index) in base.iter().enumerate() {
        scores[index] += prior[position] / 2.0;
    }
    for (position, &index) in base.iter().rev().enumerate() {
        scores[index] += prior[position] / 2.0;
    }
    choose(&scores, &case.options)
}

fn longest_option(case: &ScienceCase) -> usize {
    choose(
        &case
            .options
            .iter()
            .map(|o| o.len() as f64) // audit-allow: byte length below 2^52
            .collect::<Vec<_>>(), // audit-allow: byte length
        &case.options,
    )
    .unwrap_or(0)
}

fn shortest_option(case: &ScienceCase) -> usize {
    let mut best = 0;
    for (i, o) in case.options.iter().enumerate() {
        let current = case.options.get(best).map_or(0, String::len);
        if o.len() < current || (o.len() == current && casefold(o) < casefold(&case.options[best]))
        {
            best = i;
        }
    }
    best
}

struct Protocol {
    name: &'static str,
    outcomes: Vec<Outcome>,
    choices: Vec<Option<usize>>,
}

impl Protocol {
    fn correct(&self) -> Vec<bool> {
        self.outcomes
            .iter()
            .map(|o| *o == Outcome::Correct)
            .collect()
    }

    fn accounting(&self, cases: &[ScienceCase], provenance: &Provenance) -> Value {
        let mut ids: BTreeMap<Outcome, Vec<&str>> = BTreeMap::new();
        for (case, outcome) in cases.iter().zip(&self.outcomes) {
            ids.entry(*outcome).or_default().push(&case.id);
        }
        let count = |o: Outcome| ids.get(&o).map_or(0, Vec::len);
        let total = count(Outcome::Correct)
            + count(Outcome::Wrong)
            + count(Outcome::Abstained)
            + count(Outcome::Error);
        json!({
            "protocol": self.name, "sampled": cases.len(),
            "correct": count(Outcome::Correct), "wrong": count(Outcome::Wrong),
            "abstained": count(Outcome::Abstained), "error": count(Outcome::Error),
            "reconciled": total == cases.len(),
            "provider": provenance.provider, "checkpoint_sha256": provenance.checkpoint_sha256,
            "dataset_sha256": provenance.dataset_sha256,
            "ids": ids,
        })
    }
}

fn outcome_of(choice: Option<usize>, error: bool, gold: usize) -> Outcome {
    match (error, choice) {
        (true, _) | (false, None) => Outcome::Error,
        (false, Some(c)) if c == gold => Outcome::Correct,
        (false, Some(_)) => Outcome::Wrong,
    }
}

/// Analyze a scored split. Pure: reads only the saved values.
pub fn analyze(split: &ScoredSplit, options: &AnalyzeOptions<'_>) -> Result<Value> {
    let scores = score_split(split);
    let cases = &split.cases;
    let real = |id: &str| scores.get(&(id.to_owned(), Variant::Real));
    let variants: BTreeSet<Variant> = scores.keys().map(|(_, v)| *v).collect();

    // --- protocols ---------------------------------------------------------
    let protocol = |name: &'static str, basis: Basis| -> Protocol {
        let mut outcomes = Vec::new();
        let mut choices = Vec::new();
        for case in cases {
            let score = real(&case.id);
            let choice = score.and_then(|s| basis_scores(s, basis)).map(|(_, c)| c);
            let error = score.is_none_or(|s| s.error.is_some());
            outcomes.push(outcome_of(choice, error, case.correct));
            choices.push(if error { None } else { choice });
        }
        Protocol {
            name,
            outcomes,
            choices,
        }
    };
    let canonical = protocol("canonical_two_layout", Basis::Canonical);
    let debiased = protocol("position_debiased", Basis::Debiased);
    let debiased_available = cases
        .iter()
        .all(|c| real(&c.id).is_some_and(|s| s.error.is_some() || s.debiased.is_some()))
        && debiased.choices.iter().any(Option::is_some);

    // --- calibration ---------------------------------------------------------
    let basis = if debiased_available
        && options.fit.is_none_or(|fit| {
            let fit_scores = score_split(fit);
            fit.cases.iter().all(|c| {
                fit_scores
                    .get(&(c.id.clone(), Variant::Real))
                    .is_some_and(|s| s.error.is_some() || s.debiased.is_some())
            })
        }) {
        Basis::Debiased
    } else {
        Basis::Canonical
    };
    let calibration = match options.fit {
        Some(fit) => fit_calibration(fit, basis, options.wrong_penalty, false),
        None => fit_calibration(split, basis, options.wrong_penalty, true),
    };
    let mut selective = Protocol {
        name: "selective",
        outcomes: Vec::new(),
        choices: Vec::new(),
    };
    let mut ranked: Vec<(f64, bool, &str)> = Vec::new();
    let mut nll = 0.0;
    let mut brier = 0.0;
    let mut bins = [(0usize, 0.0_f64, 0usize); 10];
    let mut per_case_confidence: BTreeMap<&str, Value> = BTreeMap::new();
    let mut scored = 0usize;
    if let Ok(cal) = &calibration {
        for case in cases {
            let score = real(&case.id).filter(|s| s.error.is_none());
            let Some((values, choice)) = score.and_then(|s| basis_scores(s, cal.basis)) else {
                selective.outcomes.push(Outcome::Error);
                selective.choices.push(None);
                continue;
            };
            let p = softmax(values, cal.temperature);
            let confidence = p.get(choice).copied().unwrap_or(0.0);
            let mut sorted = p.clone();
            sorted.sort_by(|a, b| b.total_cmp(a));
            let margin =
                sorted.first().copied().unwrap_or(0.0) - sorted.get(1).copied().unwrap_or(0.0);
            let correct = choice == case.correct;
            let answered = cal.threshold.is_some_and(|t| confidence >= t);
            selective.outcomes.push(match (answered, correct) {
                (false, _) => Outcome::Abstained,
                (true, true) => Outcome::Correct,
                (true, false) => Outcome::Wrong,
            });
            selective.choices.push(answered.then_some(choice));
            ranked.push((confidence, correct, case.id.as_str()));
            nll -= p.get(case.correct).copied().unwrap_or(0.0).max(1e-300).ln();
            brier += p
                .iter()
                .enumerate()
                .map(|(i, q)| {
                    let y = if i == case.correct { 1.0 } else { 0.0 };
                    (q - y) * (q - y)
                })
                .sum::<f64>();
            let bin = ((confidence * 10.0) as usize).min(9); // audit-allow: confidence in [0, 1]
            bins[bin].0 += 1;
            bins[bin].1 += confidence;
            bins[bin].2 += usize::from(correct);
            scored += 1;
            per_case_confidence.insert(
                case.id.as_str(),
                json!({"confidence": confidence, "margin": margin, "probabilities": p, "answered": answered}),
            );
        }
    }
    ranked.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.2.cmp(b.2)));
    let mut curve = Vec::new();
    let mut wrong = 0usize;
    let mut aurc = 0.0;
    for (k, (confidence, correct, _)) in ranked.iter().enumerate() {
        wrong += usize::from(!correct);
        let risk = wrong as f64 / (k + 1) as f64; // audit-allow: counts
        aurc += risk;
        curve.push(json!({
            "coverage": (k + 1) as f64 / ranked.len() as f64, // audit-allow: counts
            "selective_risk": risk, "confidence": confidence,
        }));
    }
    let scored_f = scored.max(1) as f64; // audit-allow: a case count
    let ece: f64 = bins
        .iter()
        .filter(|b| b.0 > 0)
        .map(|(n, conf, right)| {
            let n_f = *n as f64; // audit-allow: a case count
            (conf / n_f - *right as f64 / n_f).abs() * n_f / scored_f // audit-allow: a case count
        })
        .sum();
    let calibration_block = match &calibration {
        Ok(cal) => {
            let answered = selective
                .outcomes
                .iter()
                .filter(|o| matches!(o, Outcome::Correct | Outcome::Wrong))
                .count();
            let right = selective
                .outcomes
                .iter()
                .filter(|o| **o == Outcome::Correct)
                .count();
            json!({
                "fit": cal,
                "warning": if cal.in_sample { json!("threshold fitted on the evaluated split; pass a development fit split") } else { Value::Null },
                "evaluated_cases": scored,
                "nll": nll / scored_f, "brier": brier / scored_f, "ece_10_bins": ece,
                "answered": answered, "abstained": selective.outcomes.iter().filter(|o| **o == Outcome::Abstained).count(),
                "coverage": answered as f64 / cases.len().max(1) as f64, // audit-allow: counts
                "selective_accuracy": accuracy_block(right, answered),
                "net_score": right as f64 - cal.wrong_penalty * (answered - right) as f64, // audit-allow: counts
                "aurc": if ranked.is_empty() { Value::Null } else { json!(aurc / ranked.len() as f64) }, // audit-allow: counts
                "risk_coverage": curve,
            })
        }
        Err(e) => json!({"error": format!("{e:#}")}),
    };

    // --- position (A14) ------------------------------------------------------
    let prior = letter_prior(&scores);
    let mut outer = json!(null);
    let four: Vec<&ScienceCase> = cases
        .iter()
        .filter(|c| c.options.len() == 4 && real(&c.id).is_some_and(|s| s.error.is_none()))
        .collect();
    if !four.is_empty() {
        let mut picks = 0;
        let mut debiased_picks = 0;
        let mut debiased_n = 0;
        let mut gold_in = 0;
        let mut right_in = 0;
        for case in &four {
            let Some(score) = real(&case.id) else {
                continue;
            };
            let Ok(base) = canonical_order(&case.question, &case.options) else {
                continue;
            };
            let pair = [base.first().copied(), base.last().copied()];
            let in_pair = |x: Option<usize>| x.is_some() && pair.contains(&x);
            picks += usize::from(in_pair(score.canonical_choice));
            if score.debiased_choice.is_some() {
                debiased_n += 1;
                debiased_picks += usize::from(in_pair(score.debiased_choice));
            }
            if in_pair(Some(case.correct)) {
                gold_in += 1;
                right_in += usize::from(score.canonical_choice == Some(case.correct));
            }
        }
        let n = four.len() as f64; // audit-allow: a case count
        outer = json!({
            "four_option_cases": four.len(),
            "canonical_picks_outer_pair": picks, "canonical_outer_pick_rate": picks as f64 / n, // audit-allow: counts
            "gold_in_outer_pair": gold_in, "gold_in_outer_rate": gold_in as f64 / n, // audit-allow: counts
            "correct_within_pair": right_in,
            "debiased_picks_outer_pair": debiased_picks, "debiased_cases": debiased_n,
            "note": "canonical layouts put the hash-order outer options on A/D in both layouts; a model that always picks that pair scores at most gold_in_outer_pair",
        });
    }
    let mut flips = 0usize;
    let mut off_total = 0usize;
    let mut variance_sum = 0.0;
    let mut variance_n = 0usize;
    let mut letter_picks: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for case in cases {
        if let Some(score) = real(&case.id).filter(|s| s.error.is_none()) {
            flips += usize::from(score.distinct_winners > 1);
            off_total += score.layouts_off_canonical.unwrap_or(0);
            if let Some(v) = score.rotation_variance {
                variance_sum += v;
                variance_n += 1;
            }
            let n = case.options.len();
            let picks = letter_picks.entry(n).or_insert_with(|| vec![0; n]);
            for layout in score.layouts.iter().filter(|l| !l.reverse) {
                if let Some(i) = LETTERS.iter().position(|&c| c == layout.winner_letter) {
                    if let Some(slot) = picks.get_mut(i) {
                        *slot += 1;
                    }
                }
            }
        }
    }
    let position = json!({
        "letter_prior": prior.iter().map(|(n, (values, basis))| (n.to_string(), json!({
            "mean_centred_value_by_letter": LETTERS.iter().zip(values).map(|(l, v)| (l.to_string(), *v)).collect::<BTreeMap<_, _>>(),
            "basis": basis,
        }))).collect::<BTreeMap<_, _>>(),
        "winner_letter_counts": letter_picks.iter().map(|(n, picks)| (n.to_string(),
            LETTERS.iter().zip(picks).map(|(l, c)| (l.to_string(), *c)).collect::<BTreeMap<_, _>>())).collect::<BTreeMap<_, _>>(),
        "outer_pair": outer,
        "cases_whose_winner_changes_across_layouts": flips,
        "layouts_off_canonical_choice": off_total,
        "mean_rotation_variance": if variance_n == 0 { Value::Null } else { json!(variance_sum / variance_n as f64) }, // audit-allow: a count
    });

    // --- truncation strata (A03) -------------------------------------------
    let mut strata: BTreeMap<&str, (usize, usize, usize, usize)> = BTreeMap::new();
    let rendering_of = |id: &str, variant: Variant| {
        split
            .renderings
            .iter()
            .find(|r| r.case == id && r.variant == variant)
    };
    for (i, case) in cases.iter().enumerate() {
        let name = rendering_of(&case.id, Variant::Real)
            .and_then(|r| r.rendering.as_ref())
            .map_or("unrenderable", |r| r.truncation.name());
        let correct_c = canonical.outcomes.get(i) == Some(&Outcome::Correct);
        let correct_d = debiased.outcomes.get(i) == Some(&Outcome::Correct);
        for key in [
            name,
            if name == "intact" {
                "fit_intact"
            } else {
                "fit_clipped"
            },
            "all",
        ] {
            let entry = strata.entry(key).or_default();
            entry.0 += 1;
            entry.1 += usize::from(correct_c);
            entry.2 += usize::from(correct_d);
            entry.3 += usize::from(debiased.choices.get(i).is_some_and(Option::is_some));
        }
    }
    let truncation = strata
        .iter()
        .map(|(name, (n, c, d, dn))| {
            (
                name.to_string(),
                json!({"canonical": accuracy_block(*c, *n), "debiased": if *dn == 0 { Value::Null } else { accuracy_block(*d, *dn) }}),
            )
        })
        .collect::<BTreeMap<_, _>>();

    // --- conditioning controls (B04) ----------------------------------------
    let primary_basis = if debiased_available {
        Basis::Debiased
    } else {
        Basis::Canonical
    };
    let correct_under = |variant: Variant| -> Vec<bool> {
        cases
            .iter()
            .map(|c| {
                scores
                    .get(&(c.id.clone(), variant))
                    .filter(|s| s.error.is_none())
                    .and_then(|s| basis_scores(s, primary_basis))
                    .is_some_and(|(_, choice)| choice == c.correct)
            })
            .collect()
    };
    let mut controls = serde_json::Map::new();
    let real_correct = correct_under(Variant::Real);
    let real_count = real_correct.iter().filter(|&&c| c).count();
    let mut beats = Vec::new();
    for variant in variants.iter().filter(|v| **v != Variant::Real) {
        let control = correct_under(*variant);
        let control_count = control.iter().filter(|&&c| c).count();
        let same = cases
            .iter()
            .filter(|c| {
                let pick = |v: Variant| {
                    scores
                        .get(&(c.id.clone(), v))
                        .and_then(|s| basis_scores(s, primary_basis))
                        .map(|(_, ch)| ch)
                };
                pick(Variant::Real).is_some() && pick(Variant::Real) == pick(*variant)
            })
            .count();
        let mut block = json!({
            "basis": primary_basis,
            "control": accuracy_block(control_count, cases.len()),
            "real": accuracy_block(real_count, cases.len()),
            "same_choice_as_real": same,
            "paired_real_vs_control": paired_block(&real_correct, &control),
            "real_beats_control": real_count > control_count,
        });
        if *variant == Variant::Blank {
            let pmi = cases
                .iter()
                .filter(|c| {
                    let get = |v: Variant| {
                        scores
                            .get(&(c.id.clone(), v))
                            .filter(|s| s.error.is_none())
                            .and_then(|s| basis_scores(s, primary_basis))
                            .map(|(values, _)| values.clone())
                    };
                    match (get(Variant::Real), get(Variant::Blank)) {
                        (Some(a), Some(b)) => {
                            let diff: Vec<f64> = a.iter().zip(&b).map(|(x, y)| x - y).collect();
                            choose(&diff, &c.options) == Some(c.correct)
                        }
                        _ => false,
                    }
                })
                .count();
            block["real_minus_blank"] = accuracy_block(pmi, cases.len());
        }
        if *variant == Variant::Swap {
            let same_question = split
                .renderings
                .iter()
                .filter(|r| r.variant == Variant::Swap)
                .filter(|r| {
                    let swapped = r
                        .question_from
                        .as_ref()
                        .and_then(|id| cases.iter().find(|c| &c.id == id));
                    let own = cases.iter().find(|c| c.id == r.case);
                    matches!((swapped, own), (Some(a), Some(b)) if a.question == b.question)
                })
                .count();
            block["swap_uses_identical_question"] = json!(same_question);
        }
        beats.push(real_count > control_count);
        controls.insert(variant.name().to_owned(), block);
    }
    let conditioning = if beats.is_empty() {
        json!({"claim": Value::Null, "note": "no controls scored; prepare with --controls"})
    } else {
        let all = variants.contains(&Variant::Blank) && variants.contains(&Variant::Swap);
        json!({
            "controls": controls,
            "claim": all && beats.iter().all(|&b| b),
            "rule": "real must beat both the blank and the swapped question on task correctness",
        })
    };

    // --- comparators (B11) ----------------------------------------------------
    let model_c = canonical.correct();
    let model_d = debiased.correct();
    let comparator = |name: &str, picks: Vec<Option<usize>>, note: &str| -> Value {
        let right: Vec<bool> = cases
            .iter()
            .zip(&picks)
            .map(|(c, p)| *p == Some(c.correct))
            .collect();
        let k = right.iter().filter(|&&r| r).count();
        let mut block = json!({
            "name": name, "note": note,
            "score": accuracy_block(k, cases.len()),
            "paired_vs_model_canonical": paired_block(&model_c, &right),
        });
        if debiased_available {
            block["paired_vs_model_debiased"] = paired_block(&model_d, &right);
        }
        block
    };
    let mut baselines = vec![
        comparator(
            "first_option",
            cases.iter().map(|_| Some(0)).collect(),
            "dataset option 0",
        ),
        comparator(
            "longest_option",
            cases.iter().map(|c| Some(longest_option(c))).collect(),
            "most bytes; ties to the larger casefolded text",
        ),
        comparator(
            "shortest_option",
            cases.iter().map(|c| Some(shortest_option(c))).collect(),
            "fewest bytes",
        ),
        comparator(
            "hash_order_first",
            cases
                .iter()
                .map(|c| {
                    canonical_order(&c.question, &c.options)
                        .ok()
                        .and_then(|o| o.first().copied())
                })
                .collect(),
            "letter A of the canonical layout",
        ),
    ];
    if let Some(train) = options.train {
        let mut counts: BTreeMap<usize, usize> = BTreeMap::new();
        for c in train {
            *counts.entry(c.correct).or_default() += 1;
        }
        let mode = counts
            .iter()
            .max_by(|a, b| a.1.cmp(b.1).then_with(|| b.0.cmp(a.0)))
            .map(|(p, _)| *p);
        baselines.push(comparator(
            "train_most_frequent_position",
            cases
                .iter()
                .map(|c| mode.filter(|&m| m < c.options.len()))
                .collect(),
            "most frequent gold dataset position in the training file (prespecified)",
        ));
    }
    let prior_source = options.prior.map(|p| letter_prior(&score_split(p)));
    let (prior_table, prior_note) = match &prior_source {
        Some(table) => (
            table,
            "letter prior measured on the --prior-probe split (not hindsight)",
        ),
        None => (
            &prior,
            "letter prior measured on this split's own readout (hindsight)",
        ),
    };
    baselines.push(comparator(
        "letter_prior_only_canonical",
        cases
            .iter()
            .map(|c| {
                prior_table
                    .get(&c.options.len())
                    .and_then(|(values, _)| prior_only_choice(c, values))
            })
            .collect(),
        prior_note,
    ));
    let chance: f64 = cases
        .iter()
        .map(|c| 1.0 / c.options.len() as f64) // audit-allow: <= 8
        .sum();

    // --- by source --------------------------------------------------------------
    let mut by_source: BTreeMap<&str, (usize, usize, usize, usize, usize)> = BTreeMap::new();
    for (i, case) in cases.iter().enumerate() {
        let entry = by_source.entry(case.source_name()).or_default();
        entry.0 += 1;
        entry.1 += usize::from(model_c.get(i).copied().unwrap_or(false));
        entry.2 += usize::from(model_d.get(i).copied().unwrap_or(false));
        entry.3 += usize::from(debiased.choices.get(i).is_some_and(Option::is_some));
        entry.4 += usize::from(
            real(&case.id).is_some_and(|s| s.error.is_none() && s.distinct_winners > 1),
        );
    }
    let sources = by_source
        .iter()
        .map(|(name, (n, c, d, dn, f))| {
            (
                name.to_string(),
                json!({"canonical": accuracy_block(*c, *n), "debiased": if *dn == 0 { Value::Null } else { accuracy_block(*d, *dn) }, "winner_changes_across_layouts": f}),
            )
        })
        .collect::<BTreeMap<_, _>>();

    // --- paired vs incumbent (A16) -----------------------------------------
    let paired = options.incumbent.map(|incumbent| {
        let inc: Vec<bool> = cases
            .iter()
            .map(|c| incumbent.get(&c.id) == Some(&c.correct))
            .collect();
        let missing: Vec<&str> = cases
            .iter()
            .filter(|c| !incumbent.contains_key(&c.id))
            .map(|c| c.id.as_str())
            .collect();
        let mut block = json!({
            "incumbent": options.incumbent_name,
            "denominator": "every sampled ID; missing, error or abstained counts as not correct",
            "incumbent_missing_ids": missing,
            "canonical": paired_block(&model_c, &inc),
        });
        if debiased_available {
            block["debiased"] = paired_block(&model_d, &inc);
        }
        block
    });

    // --- per-case records ------------------------------------------------------
    let mut per_case = Vec::new();
    let mut predictions = Vec::new();
    for (i, case) in cases.iter().enumerate() {
        let rendering = rendering_of(&case.id, Variant::Real);
        let variant_records: BTreeMap<&str, &VariantScore> = variants
            .iter()
            .filter_map(|v| scores.get(&(case.id.clone(), *v)).map(|s| (v.name(), s)))
            .collect();
        let outcome = |p: &Protocol| p.outcomes.get(i).copied().unwrap_or(Outcome::Error);
        per_case.push(json!({
            "id": case.id, "source": case.source_name(), "correct": case.correct,
            "options": case.options.len(),
            "rendering": rendering.and_then(|r| r.rendering.as_ref()),
            "outcomes": {
                "canonical": outcome(&canonical),
                "debiased": if debiased_available { json!(outcome(&debiased)) } else { Value::Null },
                "selective": selective.outcomes.get(i),
            },
            "confidence": per_case_confidence.get(case.id.as_str()),
            "variants": variant_records,
        }));
        if let Some(score) = real(&case.id) {
            predictions.push(json!({
                "id": case.id,
                "choice": score.canonical_choice,
                "scores": score.canonical,
                "correct": score.canonical_choice == Some(case.correct),
                "prompt_status": rendering.and_then(|r| r.rendering.as_ref()).map(|r| r.status.clone()),
                "debiased_choice": score.debiased_choice,
                "error": score.error,
            }));
        }
    }

    let mut accounting = serde_json::Map::new();
    accounting.insert(
        "canonical".to_owned(),
        canonical.accounting(cases, &split.provenance),
    );
    if debiased_available {
        accounting.insert(
            "debiased".to_owned(),
            debiased.accounting(cases, &split.provenance),
        );
    }
    if calibration.is_ok() {
        accounting.insert(
            "selective".to_owned(),
            selective.accounting(cases, &split.provenance),
        );
    }
    let canonical_right = model_c.iter().filter(|&&c| c).count();
    let debiased_right = model_d.iter().filter(|&&c| c).count();
    Ok(json!({
        "report": REPORT_VERSION,
        "attribution": {
            "provider": split.provenance.provider,
            "mode": "letter readout; canonical two-layout primary, position-debiased and selective secondary",
            "dataset_sha256": split.provenance.dataset_sha256,
            "checkpoint_sha256": split.provenance.checkpoint_sha256,
            "readout_sha256": split.provenance.readout_sha256,
            "input_sha256": split.provenance.input_sha256,
            "logits_sha256": split.provenance.logits_sha256,
            "threads": split.provenance.threads,
            "readout_values": split.provenance.readout_values,
            "success_rule": "chosen option index equals the gold dataset index",
            "contract": split.provenance.contract,
        },
        "cases": cases.len(),
        "accounting": accounting,
        "accuracy": {
            "canonical": accuracy_block(canonical_right, cases.len()),
            "debiased": if debiased_available { accuracy_block(debiased_right, cases.len()) } else { Value::Null },
            "uniform_chance_expected": chance,
            "paired_debiased_vs_canonical": if debiased_available { paired_block(&model_d, &model_c) } else { Value::Null },
        },
        "position": position,
        "truncation": truncation,
        "conditioning": conditioning,
        "calibration": calibration_block,
        "baselines": baselines,
        "by_source": sources,
        "paired_vs_incumbent": paired,
        "per_case": per_case,
        "predictions": predictions,
    }))
}

/// Paired comparison of two saved prediction reports on the same cases
/// (A16). Every case ID stays in the denominator; a missing answer counts as
/// wrong and is listed. Results are also split by the case's truncation
/// stratum at `context`.
pub fn compare_predictions(
    cases: &[ScienceCase],
    challenger: &BTreeMap<String, usize>,
    incumbent: &BTreeMap<String, usize>,
    context: usize,
) -> Value {
    let correct = |answers: &BTreeMap<String, usize>, subset: &[&ScienceCase]| -> Vec<bool> {
        subset
            .iter()
            .map(|c| answers.get(&c.id) == Some(&c.correct))
            .collect()
    };
    let missing = |answers: &BTreeMap<String, usize>| -> Vec<&str> {
        cases
            .iter()
            .filter(|c| !answers.contains_key(&c.id))
            .map(|c| c.id.as_str())
            .collect()
    };
    let all: Vec<&ScienceCase> = cases.iter().collect();
    let mut strata: BTreeMap<&str, Vec<&ScienceCase>> = BTreeMap::new();
    for case in cases {
        let name = clip_profile(case, &case.question, context)
            .map_or("unrenderable", |r| r.truncation.name());
        strata.entry(name).or_default().push(case);
    }
    json!({
        "cases": cases.len(),
        "denominator": "every case ID; a missing answer counts as wrong",
        "challenger_missing_ids": missing(challenger),
        "incumbent_missing_ids": missing(incumbent),
        "paired": paired_block(&correct(challenger, &all), &correct(incumbent, &all)),
        "by_truncation": strata
            .iter()
            .map(|(name, subset)| {
                (
                    name.to_string(),
                    paired_block(&correct(challenger, subset), &correct(incumbent, subset)),
                )
            })
            .collect::<BTreeMap<_, _>>(),
    })
}

/// Read incumbent choices: `{"predictions": [{"id", "choice"}...]}` (an
/// `eval_official.py` evaluation or a native report).
pub fn parse_incumbent(bytes: &[u8]) -> Result<BTreeMap<String, usize>> {
    let value: Value = serde_json::from_slice(bytes).context("parse incumbent report")?;
    let rows = value
        .get("predictions")
        .and_then(Value::as_array)
        .context("incumbent report has no predictions list")?;
    let mut out = BTreeMap::new();
    for row in rows {
        let id = row
            .get("id")
            .and_then(Value::as_str)
            .context("incumbent prediction without an id")?;
        if let Some(choice) = row.get("choice").and_then(Value::as_u64) {
            let choice = usize::try_from(choice).context("incumbent choice overflows")?;
            ensure!(
                out.insert(id.to_owned(), choice).is_none(),
                "incumbent repeats {id}"
            );
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests;
