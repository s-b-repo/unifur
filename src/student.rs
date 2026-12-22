//! The specialist coding student: a lightweight hybrid-attention language
//! model with per-language MoSME expert boxes, a router that can say *which*
//! language specialist a token belongs to without running any expert, and a
//! geometric-reasoning stream as a first-class citizen (the repo's measured
//! direction: reasoning through geometry, not brute-force token guessing).
//!
//! # Architecture
//!
//! - **Trunk** ([`crate::lm::LanguageModel`]): causal, rotary positions with
//!   the Qwen3-Next partial-rotary fraction `0.25`, grouped-query attention,
//!   QK-Norm and RMSNorm on, and the repo's measured-best `3:1`
//!   linear:dense attention schedule (`docs/Hybrid-Attention.md`: three
//!   cheap linear layers per precise dense one, the dense one last in each
//!   group). Every second feed-forward is a MoSME site holding the
//!   per-language specialist boxes of [`StudentConfig::coding_boxes`]
//!   (`coding:rust`, `coding:python`, …; the default set is
//!   [`crate::expert_index::CODING_LANGUAGES`]), plus one `field:{name}` box
//!   per [`StudentConfig::field_boxes`] entry for non-coding specialists, with
//!   micro experts per `docs/Mixture-of-Specialized-Micro-Experts.md`.
//! - **Geometric stream**: the trunk's last hidden states are chunk-pooled
//!   into `geom_slots` concept points in a `geom_dim`-dimensional learned
//!   Riemannian space, relaxed by one certified [`crate::geometry::GeomBlock`]
//!   refinement (geodesic attention under a positive-definite metric,
//!   energy descent with a Lipschitz-bounded step), and read back into the
//!   residual stream through a **zero-initialized** projection — so a fresh
//!   student is *exactly* the plain trunk, and training the stream is pure
//!   gain from a known-good start.
//! - **The stream is causal**: every position `t` has its own slot set,
//!   pooled from the prefix `0..=t` cut into `geom_slots` chunks, drawn
//!   toward a geodesic context over the keys of `0..=t` only, relaxed, and
//!   written back into position `t` alone. Position `t`'s logits are
//!   therefore the logits of `tokens[..=t]` run alone (up to float
//!   summation order), so teacher-forced training, the held-out accuracy
//!   and greedy generation all compute one function, and right-padding
//!   never reaches a real position.
//! - **Router-which-knows**: a probe [`crate::mosme::HierarchicalRouter`]
//!   over the same box layout reads the trunk's hidden states and reports
//!   per-box traffic (`LanguageRouting::traffic`), each token's most likely
//!   language specialist (`LanguageRouting::top_language`) and its most
//!   likely box overall, field boxes included (`LanguageRouting::top_box`) —
//!   gates only, no expert MLP is run.
//!
//! # Causality: what changed, and what it costs
//!
//! The stream used to pool the *whole* sequence (padding included) into one
//! slot set and add one pooled delta to every position, so position `t`
//! read every later token -- its own next-token target among them.
//! Teacher-forced CE, `crate::nina`'s held-out next-token accuracy and the
//! toy "CE falls" tests could all profit from that leak, while generation,
//! which only ever sees the prefix, computed a different function.
//!
//! The fix keeps the parameter layout, so every saved checkpoint loads
//! unchanged, and it keeps the stream's arithmetic: position `t` gets what
//! the old whole-sequence pass computed on `tokens[..=t]`. Consequences for
//! checkpoints trained before the fix:
//!
//! - **Generation is unchanged** (up to float summation order): greedy
//!   decoding reads the last position of an unpadded window, whose prefix
//!   is the whole window.
//! - **Teacher-forced outputs change at every other position**, because
//!   they no longer see the future. Those checkpoints were trained with the
//!   leak, so their training curves and held-out accuracy overstate them and
//!   their next-token quality should be re-measured; retraining under the
//!   causal stream is what makes training optimize the function generation
//!   runs.
//!
//! Cost: the slot init is a prefix sum, `O(n K d)`; each relaxation step is
//! `O(n K d^2)` (every position's `K` slots, under the metric). The
//! geodesic context is the one quadratic term, `O(n^2 K d)` once per
//! forward: each position's slot queries are a function of its own prefix,
//! so no prefix-sum shortcut exists for a softmax over them. It runs in
//! position blocks with a bounded score transient, and at the default
//! `K = 16, d = 32` it is on the order of one extra dense-attention layer
//! in both compute and the activations a training step keeps for backward
//! (about `n^2 K / 2` attention weights per row, against a dense layer's
//! `heads * n^2`). The whole-sequence stream's context was `O(n K d)`
//! because one slot set served every position -- the same sharing that made
//! it non-causal.
//!
//! Only the final position's slot set is reported (`SlotPass::slots`, the
//! refinement trace): its prefix is the whole input, so it is the state the
//! whole-sequence stream used to report.
//!
//! # What the wave-2 per-language training agent gets
//!
//! - **Model build**: [`GeometricStudent::new`] (fallible, validates the
//!   config), config sidecar via serde (every field `#[serde(default)]`),
//!   checkpoints through [`crate::checkpoint`] (the whole student is one
//!   Burn `Module`).
//! - **Forward**: [`GeometricStudent::forward`] /
//!   [`GeometricStudent::forward_depth`] (refine-depth override — the
//!   test-time-compute knob) returning logits, the modified hidden states,
//!   the certified [`crate::geometry::RefineTrace`] and the routing readout.
//! - **Box-traffic readout**: [`GeometricStudent::route_languages`], or
//!   `StudentForward::routing` from a forward pass.
//! - **Loss attach point**: `StudentForward::logits` is `[b, n, vocab]`
//!   from the trunk's own tied readout — standard next-token cross-entropy
//!   applies directly, and `out.refine.energy` plus the MoSME balance terms
//!   (in `routing.trunk_layers` / the trunk's `LmOutput.balance_loss`) are
//!   the auxiliary signals. The trunk itself is reachable via
//!   [`GeometricStudent::trunk`] for the crate's existing `next_token_step`
//!   machinery when the geometric stream should not see a batch.
//!
//! # Wave 2 (delivered): per-language specialist training
//!
//! - **Data**: [`LanguageBatch`] loads a traces JSONL (the
//!   `{id, language, prompt, completion, source, ...}` schema, or the older
//!   SFT `instruction`/`response` schema with `language = unknown`), filters
//!   by language, tokenizes `prompt + completion` with a completion-only
//!   loss mask, truncates at the context and shuffles deterministically. A
//!   line may also carry the NINA pair-file contract's `"field"` key: when
//!   the field names a configured [`StudentConfig::field_boxes`] entry, it
//!   supervises that field's `field:{name}` box (a known language still
//!   wins when both are present; an unknown field supervises nothing).
//! - **Step**: [`GeometricStudent::specialist_step`] — masked next-token CE
//!   on the completion tokens plus the router-which-knows auxiliary (the
//!   known language's CE against the probe's box distribution, on the
//!   completion tokens), with the trunk's MoSME balance/z terms at the
//!   weights `crate::lm` uses.
//! - **Loop**: [`train_language_specialist`] with [`SpecialistTrainConfig`]
//!   → [`SpecialistTrainReport`]: AdamW, optional gradient clipping, the
//!   `crate::train` RNG discipline (host ChaCha serialized, device reseeded
//!   per step), content-addressed checkpoints with verified training state,
//!   and resume that restores weights, optimizer moments, host RNG and
//!   step exactly (see the resume test's comment for the measured
//!   backward-nondeterminism caveat on all-trainable MoSME trunks).
//! - **CLI**: `dblocks student info|route|train` in `src/main.rs`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::Context;
use burn::{
    module::{Initializer, Module},
    tensor::{
        activation::{log_softmax, softmax},
        backend::Backend,
        Int, Tensor,
    },
};
use burn_nn::{Linear, LinearConfig};
use burn_optim::{AdamWConfig, Optimizer};
use rand::{seq::SliceRandom, Rng, SeedableRng};
use rand_chacha::ChaCha12Rng;
use serde::{Deserialize, Serialize};

use crate::{
    checkpoint::{self, DatasetIdentity, TrainState},
    expert_index::{
        coding_spec_for, validate_coding_box_names, validate_cybersecurity_box_names,
        validate_deps_box_names, validate_field_box_names, MosmeSpec, CODING_LANGUAGES,
        CYBERSECURITY_BOX, DEPS_BOX,
    },
    geometry::{energy_value, GeomBlock, GeomConfig, RefineTrace},
    hybrid::{AttentionSchedule, PositionKind},
    lm::{LanguageModel, LmConfig},
    mosme::{HierarchicalRouter, MosmeConfig, TrainableSet},
    ncm::tokenizer::{nearest_codes, straight_through},
    tokenizer::{ByteTokenizer, Special, VOCAB_SIZE},
    vit::{MosmeTrunkConfig, NormKind},
};

/// A programming language with a specialist box in the student's MoSME
/// trunk. `Web` is the HTML/CSS/JS-mixed specialist; plain
/// JavaScript/TypeScript is [`CodeLanguage::JsTs`].
///
/// The first six variants are the shipped box set — the default
/// [`StudentConfig::coding_boxes`] and every checkpoint written before the
/// box set became configurable. `Go`, `Java`, `CSharp` and `Php` are
/// trainable when a config's `coding_boxes` lists them; they are not in the
/// default set, so an old sidecar still builds the model it described.
/// Those ten are [`CodeLanguage::KNOWN`], with frozen indices. The thirteen
/// after them ([`CodeLanguage::PROMOTED`], from `ruby` to `haskell`) are the
/// specialists-wave domain contract's languages, appended in contract order
/// with the contract's keys; they too train only when `coding_boxes` names
/// them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CodeLanguage {
    Rust,
    Python,
    C,
    Cpp,
    JsTs,
    Web,
    Go,
    Java,
    #[serde(rename = "csharp")]
    CSharp,
    Php,
    Ruby,
    Swift,
    Kotlin,
    Sql,
    Dart,
    Scala,
    Shell,
    #[serde(rename = "powershell")]
    PowerShell,
    #[serde(rename = "assembly_x86_64")]
    AssemblyX86,
    Solidity,
    Lua,
    R,
    Haskell,
}

impl CodeLanguage {
    /// Every shipped language, in registry (box router) order: the default
    /// [`StudentConfig::coding_boxes`] and every checkpoint written before
    /// the box set became configurable. Their [`Self::index`] values are
    /// frozen — checkpoints and seeds are keyed by them.
    pub const ALL: [Self; 6] = [
        Self::Rust,
        Self::Python,
        Self::C,
        Self::Cpp,
        Self::JsTs,
        Self::Web,
    ];

    /// The languages added after the shipped six, in registry order:
    /// trainable whenever a config's `coding_boxes` lists them, absent from
    /// the default box set.
    pub const EXTENDED: [Self; 4] = [Self::Go, Self::Java, Self::CSharp, Self::Php];

    /// The frozen first ten registry entries: [`Self::ALL`] then
    /// [`Self::EXTENDED`]. Their [`Self::index`] values are their positions
    /// here, and every table sized by this constant (the
    /// [`crate::langdata::RouterAgreement`] tallies, the pipeline's seed
    /// banks) keeps its shape.
    pub const KNOWN: [Self; 10] = [
        Self::Rust,
        Self::Python,
        Self::C,
        Self::Cpp,
        Self::JsTs,
        Self::Web,
        Self::Go,
        Self::Java,
        Self::CSharp,
        Self::Php,
    ];

    /// The domain contract's languages appended after [`Self::KNOWN`], in
    /// contract order (`crate::expert_index::PROMOTED_CODING_LANGUAGES`).
    pub const PROMOTED: [Self; 13] = [
        Self::Ruby,
        Self::Swift,
        Self::Kotlin,
        Self::Sql,
        Self::Dart,
        Self::Scala,
        Self::Shell,
        Self::PowerShell,
        Self::AssemblyX86,
        Self::Solidity,
        Self::Lua,
        Self::R,
        Self::Haskell,
    ];

    /// The whole append-only registry: [`Self::KNOWN`] then
    /// [`Self::PROMOTED`]. This is the order [`Self::index`] numbers.
    pub const REGISTRY: [Self; 23] = [
        Self::Rust,
        Self::Python,
        Self::C,
        Self::Cpp,
        Self::JsTs,
        Self::Web,
        Self::Go,
        Self::Java,
        Self::CSharp,
        Self::Php,
        Self::Ruby,
        Self::Swift,
        Self::Kotlin,
        Self::Sql,
        Self::Dart,
        Self::Scala,
        Self::Shell,
        Self::PowerShell,
        Self::AssemblyX86,
        Self::Solidity,
        Self::Lua,
        Self::R,
        Self::Haskell,
    ];

    /// The registry key: `name` is the `l` in the box id `coding:{l}`.
    ///
    /// The domain contract spells JavaScript/TypeScript `js_ts`; this build's
    /// frozen key is `jsts` (it names the shipped box `coding:jsts` in every
    /// checkpoint), and [`Self::parse`] accepts both.
    pub fn name(self) -> &'static str {
        match self {
            Self::Rust => "rust",
            Self::Python => "python",
            Self::C => "c",
            Self::Cpp => "cpp",
            Self::JsTs => "jsts",
            Self::Web => "web",
            Self::Go => "go",
            Self::Java => "java",
            Self::CSharp => "csharp",
            Self::Php => "php",
            Self::Ruby => "ruby",
            Self::Swift => "swift",
            Self::Kotlin => "kotlin",
            Self::Sql => "sql",
            Self::Dart => "dart",
            Self::Scala => "scala",
            Self::Shell => "shell",
            Self::PowerShell => "powershell",
            Self::AssemblyX86 => "assembly_x86_64",
            Self::Solidity => "solidity",
            Self::Lua => "lua",
            Self::R => "r",
            Self::Haskell => "haskell",
        }
    }

    /// Parse a language key: one of the 23 registry keys ([`Self::name`]),
    /// or an obvious alias (`c++`, `js`, `ts`, `js_ts`, `golang`, `c#`,
    /// `rb`, `bash`, `sh`, `pwsh`, `asm`, `sol`, `hs`, ...); anything else is
    /// an error naming the expected keys.
    pub fn parse(text: &str) -> anyhow::Result<Self> {
        Ok(match text.trim().to_ascii_lowercase().as_str() {
            "rust" | "rs" => Self::Rust,
            "python" | "py" => Self::Python,
            "c" => Self::C,
            "cpp" | "c++" => Self::Cpp,
            "jsts" | "js_ts" | "js" | "ts" | "javascript" | "typescript" => Self::JsTs,
            "web" | "html" => Self::Web,
            "go" | "golang" => Self::Go,
            "java" => Self::Java,
            "csharp" | "c#" | "cs" => Self::CSharp,
            "php" => Self::Php,
            "ruby" | "rb" => Self::Ruby,
            "swift" => Self::Swift,
            "kotlin" | "kt" => Self::Kotlin,
            "sql" | "sqlite" => Self::Sql,
            "dart" => Self::Dart,
            "scala" => Self::Scala,
            "shell" | "bash" | "sh" => Self::Shell,
            "powershell" | "pwsh" | "ps1" => Self::PowerShell,
            "assembly_x86_64" | "asm" | "nasm" | "x86_64" | "x86-64" | "assembly" => {
                Self::AssemblyX86
            }
            "solidity" | "sol" => Self::Solidity,
            "lua" => Self::Lua,
            "r" => Self::R,
            "haskell" | "hs" => Self::Haskell,
            other => anyhow::bail!(
                "unknown language '{other}' (expected one of {})",
                Self::REGISTRY
                    .iter()
                    .map(|l| l.name())
                    .collect::<Vec<_>>()
                    .join("|")
            ),
        })
    }

    /// This language's MoSME box id, `coding:{name}`.
    pub fn box_id(self) -> String {
        format!("coding:{}", self.name())
    }

    /// Index in [`CodeLanguage::REGISTRY`], stable across builds: it keys the
    /// pipeline's per-language seeds and the
    /// [`crate::langdata::RouterAgreement`] tallies (which cover the frozen
    /// [`Self::KNOWN`] ten and skip the rest). The first ten values are the
    /// historical [`Self::KNOWN`] positions. The box-router index of a
    /// language is its position in the *config's* `coding_boxes` instead (see
    /// [`StudentConfig::box_target`]); the two agree on the default config.
    pub fn index(self) -> usize {
        CodeLanguage::REGISTRY
            .iter()
            .position(|l| *l == self)
            .map_or(CodeLanguage::REGISTRY.len(), |idx| idx)
    }

    /// Whether the language is one the domain contract appended
    /// ([`Self::PROMOTED`]). Before the promotion such a trace's language
    /// parsed as unknown, which [`StudentConfig::box_target`] preserves.
    pub fn is_promoted(self) -> bool {
        self.index() >= Self::KNOWN.len()
    }
}

/// The MoSME box one training example supervises: a coding language's box,
/// or a configured field box (a *non-coding* specialist, see
/// [`StudentConfig::field_boxes`]). The payload of both variants is the box's
/// index in the router's output, already resolved against the config that
/// produced it — the resolution is [`StudentConfig::box_target`]'s job,
/// because the coding box count (and therefore the field boxes' base) is
/// configuration, not a constant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoxTarget {
    /// A `coding:{lang}` box, at the language's position in the config's
    /// `coding_boxes`.
    Language(usize),
    /// A non-coding box: `field:{name}` at `coding_boxes.len()` + the field's
    /// position in [`StudentConfig::field_boxes`], or `cybersecurity:{key}`
    /// after the field boxes.
    Field(usize),
}

impl BoxTarget {
    /// Position in the box router's output (and in
    /// [`LanguageRouting::top_box`]).
    pub fn box_index(self) -> usize {
        match self {
            Self::Language(idx) | Self::Field(idx) => idx,
        }
    }
}

fn default_hidden() -> usize {
    512
}
fn default_layers() -> usize {
    8
}
fn default_heads() -> usize {
    8
}
fn default_kv_heads() -> usize {
    2
}
fn default_context() -> usize {
    1024
}
fn default_intermediate() -> usize {
    256
}
fn default_cond() -> usize {
    64
}
fn default_freq() -> usize {
    64
}
fn default_attention() -> String {
    "3:1".to_string()
}
fn default_rotary_fraction() -> f64 {
    0.25
}
fn default_true() -> bool {
    true
}
fn default_norm_kind() -> NormKind {
    NormKind::Rms
}
fn default_experts_per_box() -> usize {
    4
}
fn default_one() -> usize {
    1
}
fn default_mosme_every() -> usize {
    2
}
fn default_geom_slots() -> usize {
    16
}

fn no_concept_codes(codes: &usize) -> bool {
    *codes == 0
}
fn default_geom_dim() -> usize {
    32
}
fn default_geom_refine() -> usize {
    4
}
fn default_geom_repulsion() -> f64 {
    0.5
}
fn default_geom_cond() -> usize {
    64
}
fn default_geom_freq() -> usize {
    32
}
fn default_vocab() -> usize {
    VOCAB_SIZE
}
/// The default coding box set: the six shipped languages, in registry order.
/// This *is* the back-compat contract — a sidecar written before
/// `coding_boxes` existed parses to exactly the box set its checkpoint was
/// trained with.
fn default_coding_boxes() -> Vec<String> {
    CODING_LANGUAGES
        .iter()
        .map(|(key, _)| (*key).to_string())
        .collect()
}

/// Shape of a [`GeometricStudent`].
///
/// Every field carries `#[serde(default)]`, so a sidecar written by an older
/// build still parses, and `StudentConfig::default()` is the honest local
/// size: a config this machine (12 CPU threads, 46 GB RAM) can actually
/// step. [`StudentConfig::few_billion_active`] is the scale-up and warns
/// that it exceeds local step budgets.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StudentConfig {
    /// Residual-stream width.
    #[serde(default = "default_hidden")]
    pub hidden_size: usize,
    #[serde(default = "default_layers")]
    pub num_layers: usize,
    #[serde(default = "default_heads")]
    pub num_heads: usize,
    /// Grouped-query attention: key/value heads per layer.
    #[serde(default = "default_kv_heads")]
    pub num_kv_heads: usize,
    /// Nominal context the cost model is evaluated at. Positions are rotary,
    /// so the sequence length itself is unbounded.
    #[serde(default = "default_context")]
    pub context: usize,
    /// Feed-forward width of one micro expert (and of the dense layers).
    /// FFN/4–FFN/8 of a dense trunk per the MoSME sizing notes.
    #[serde(default = "default_intermediate")]
    pub intermediate_size: usize,
    #[serde(default = "default_cond")]
    pub cond_hidden_size: usize,
    #[serde(default = "default_freq")]
    pub frequency_embedding_size: usize,
    /// Attention schedule text, parsed by
    /// [`crate::hybrid::AttentionSchedule::parse`]. `3:1` (three linear per
    /// dense) is the repo's measured-best hybrid ratio.
    #[serde(default = "default_attention")]
    pub attention: String,
    /// Fraction of each head dimension the rotary embedding covers
    /// (Qwen3-Next uses 0.25).
    #[serde(default = "default_rotary_fraction")]
    pub rotary_fraction: f64,
    /// QK-Norm on queries and keys before rotary.
    #[serde(default = "default_true")]
    pub qk_norm: bool,
    /// Trunk normalization; RMSNorm by default.
    #[serde(default = "default_norm_kind")]
    pub norm_kind: NormKind,
    /// Micro experts in each per-language box.
    #[serde(default = "default_experts_per_box")]
    pub experts_per_box: usize,
    /// Always-on micro experts at every MoSME site, added to the routed
    /// mixture unconditionally (Step-5 style dispatch). `0` — the default, and
    /// every checkpoint written before the field existed — adds none, costs
    /// no parameters and leaves the model bit-identical. The gate of each
    /// shared expert starts at 1, so switching it on makes a fresh student
    /// `shared(x) + routed(x)`, not `routed(x)`.
    #[serde(default)]
    pub shared_experts: usize,
    /// Boxes (languages) selected per token.
    #[serde(default = "default_one")]
    pub top_box: usize,
    /// Experts selected within a box.
    #[serde(default = "default_one")]
    pub top_expert: usize,
    /// Replace the feed-forward of every `mosme_every`-th layer with the
    /// MoSME site (2 = every second layer, layer 0 stays dense).
    #[serde(default = "default_mosme_every")]
    pub mosme_every: usize,
    /// Concept points of the geometric stream.
    #[serde(default = "default_geom_slots")]
    pub geom_slots: usize,
    /// Dimension of the geometric (Riemannian) space.
    #[serde(default = "default_geom_dim")]
    pub geom_dim: usize,
    /// Certified relaxation iterations of the geometric refinement.
    #[serde(default = "default_geom_refine")]
    pub geom_refine_steps: usize,
    /// Learned residual codes per nested concept level. Zero keeps the continuous stream.
    #[serde(default, skip_serializing_if = "no_concept_codes")]
    pub ncm_concept_codes: usize,
    /// Repulsion coefficient the geometric block starts at (keeps the slots
    /// from collapsing onto one point).
    #[serde(default = "default_geom_repulsion")]
    pub geom_repulsion: f64,
    /// Conditioning width of the geometric block's sigma embedder.
    #[serde(default = "default_geom_cond")]
    pub geom_cond_hidden: usize,
    #[serde(default = "default_geom_freq")]
    pub geom_frequency: usize,
    /// The byte tokenizer's vocabulary; tied input/output embedding.
    #[serde(default = "default_vocab")]
    pub vocab_size: usize,
    /// The coding languages with their own routing box, as `coding:{name}`
    /// in list order — the list order *is* the router's box order, so this
    /// pins every checkpoint's routing layout. Defaults to the six shipped
    /// languages ([`crate::expert_index::CODING_LANGUAGES`]), so a sidecar
    /// written before this field existed builds the model it described;
    /// [`crate::expert_index::EXTENDED_CODING_LANGUAGES`] are trainable by
    /// naming them here.
    #[serde(default = "default_coding_boxes")]
    pub coding_boxes: Vec<String>,
    /// Non-coding fields with their own routing box, appended after the
    /// coding boxes as `field:{name}` (e.g. `field:pentest`). Empty by
    /// default, so a sidecar written before field boxes existed parses to
    /// exactly the config it described. When non-empty the MoSME grows one
    /// box per field and `LanguageBatch` lines carrying a matching `"field"`
    /// key supervise it; an unknown field supervises nothing, the same rule
    /// as an unknown language.
    #[serde(default)]
    pub field_boxes: Vec<String>,
    /// Cybersecurity field experts with their own routing box, appended after
    /// the field boxes as `cybersecurity:{key}`, keys from
    /// [`crate::expert_index::CYBERSECURITY_FIELDS`]. Empty by default and
    /// omitted from the serialized form when empty, so a config (and every
    /// training recipe that embeds one) written before this field existed
    /// reads back and serializes byte for byte as it did.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cybersecurity_boxes: Vec<String>,
    /// Per-language dependency/package-manager specialists, appended after the
    /// cybersecurity boxes as `deps:{key}`, keys from
    /// [`crate::expert_index::DEPS_ECOSYSTEMS`]. Empty by default and omitted
    /// when empty so existing configs serialize byte for byte identically.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub deps_boxes: Vec<String>,
    /// Box ids (`coding:rust`, `cybersecurity:hardening`, ...) the box router
    /// may not pick: each gets a `-inf` box logit, so its gate is exactly zero
    /// and every other gate is untouched. This is how an expert module that
    /// is absent from a composition is switched off (`crate::modules`).
    /// Empty by default and omitted when empty, like `cybersecurity_boxes`;
    /// at least one box must stay enabled.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub disabled_boxes: Vec<String>,
}

impl Default for StudentConfig {
    fn default() -> Self {
        Self {
            hidden_size: default_hidden(),
            num_layers: default_layers(),
            num_heads: default_heads(),
            num_kv_heads: default_kv_heads(),
            context: default_context(),
            intermediate_size: default_intermediate(),
            cond_hidden_size: default_cond(),
            frequency_embedding_size: default_freq(),
            attention: default_attention(),
            rotary_fraction: default_rotary_fraction(),
            qk_norm: default_true(),
            norm_kind: default_norm_kind(),
            experts_per_box: default_experts_per_box(),
            shared_experts: 0,
            top_box: default_one(),
            top_expert: default_one(),
            mosme_every: default_mosme_every(),
            geom_slots: default_geom_slots(),
            geom_dim: default_geom_dim(),
            geom_refine_steps: default_geom_refine(),
            ncm_concept_codes: 0,
            geom_repulsion: default_geom_repulsion(),
            geom_cond_hidden: default_geom_cond(),
            geom_frequency: default_geom_freq(),
            vocab_size: default_vocab(),
            coding_boxes: default_coding_boxes(),
            field_boxes: Vec::new(),
            cybersecurity_boxes: Vec::new(),
            deps_boxes: Vec::new(),
            disabled_boxes: Vec::new(),
        }
    }
}

impl StudentConfig {
    /// The scale-up configuration: a few billion **active** parameters per
    /// token (many more resident, which is the point of the sparse boxes).
    ///
    /// This exceeds what this machine can step — it is the validated target
    /// shape for a bigger budget, printed with its counted costs so the
    /// claim is checkable. The default config stays local-sized.
    pub fn few_billion_active() -> Self {
        let config = Self {
            hidden_size: 4096,
            num_layers: 32,
            num_heads: 32,
            num_kv_heads: 8,
            context: 4096,
            intermediate_size: 1024,
            cond_hidden_size: 682,
            frequency_embedding_size: 256,
            experts_per_box: 32,
            top_box: 2,
            top_expert: 4,
            geom_slots: 64,
            geom_dim: 128,
            geom_refine_steps: 8,
            geom_cond_hidden: 256,
            geom_frequency: 64,
            ..Self::default()
        };
        match config.cost() {
            Ok(cost) => eprintln!(
                "warning: few_billion_active is {:.2}B active / {:.2}B total parameters and \
                 {:.1} GFLOPs per token -- far beyond local step budgets; use the default \
                 config on this machine",
                cost.active_params as f64 / 1e9,
                cost.total_params as f64 / 1e9,
                cost.trunk_flops_per_token / 1e9,
            ),
            Err(err) => eprintln!(
                "warning: few_billion_active exceeds local step budgets (cost unavailable: {err})"
            ),
        }
        config
    }

    /// Cross-check every field, naming the one at fault. Constructors that
    /// take this config call it first, so a bad architecture is reported
    /// here rather than inside a weight initializer.
    pub fn validate(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.vocab_size == VOCAB_SIZE,
            "vocab_size must be the byte tokenizer's {VOCAB_SIZE}, got {}",
            self.vocab_size
        );
        anyhow::ensure!(self.hidden_size >= 1, "hidden_size must be positive");
        anyhow::ensure!(
            self.num_heads >= 1 && self.hidden_size.is_multiple_of(self.num_heads),
            "hidden_size ({}) must be divisible by num_heads ({})",
            self.hidden_size,
            self.num_heads
        );
        let head_dim = self.hidden_size / self.num_heads;
        anyhow::ensure!(
            head_dim.is_multiple_of(2),
            "the head dim ({head_dim}) must be even for rotary positions \
             (hidden_size {} / num_heads {})",
            self.hidden_size,
            self.num_heads
        );
        anyhow::ensure!(
            self.num_kv_heads >= 1
                && self.num_kv_heads <= self.num_heads
                && self.num_heads.is_multiple_of(self.num_kv_heads),
            "num_kv_heads ({}) must divide num_heads ({}) from below",
            self.num_kv_heads,
            self.num_heads
        );
        anyhow::ensure!(self.num_layers >= 1, "num_layers must be positive");
        anyhow::ensure!(
            self.context >= 2,
            "context must cover at least 2 positions, got {}",
            self.context
        );
        anyhow::ensure!(
            self.intermediate_size >= 1,
            "intermediate_size must be positive"
        );
        anyhow::ensure!(
            self.cond_hidden_size >= 1,
            "cond_hidden_size must be positive"
        );
        anyhow::ensure!(
            self.frequency_embedding_size >= 2 && self.frequency_embedding_size.is_multiple_of(2),
            "frequency_embedding_size must be even and at least 2, got {}",
            self.frequency_embedding_size
        );
        AttentionSchedule::parse(&self.attention, self.num_layers, 64, 8).map_err(|err| {
            anyhow::anyhow!("attention schedule '{}' is invalid: {err}", self.attention)
        })?;
        anyhow::ensure!(
            self.rotary_fraction > 0.0 && self.rotary_fraction <= 1.0,
            "rotary_fraction must be in (0, 1], got {}",
            self.rotary_fraction
        );
        anyhow::ensure!(
            self.experts_per_box >= 1,
            "experts_per_box must be at least 1, got {}",
            self.experts_per_box
        );
        // A layout of only non-coding boxes is an expert-module composition
        // (`crate::modules`, e.g. one cybersecurity expert); any other config
        // keeps the historical rule that `coding_boxes` names a language.
        if !self.coding_boxes.is_empty()
            || (self.field_boxes.is_empty()
                && self.cybersecurity_boxes.is_empty()
                && self.deps_boxes.is_empty())
        {
            validate_coding_box_names(&self.coding_boxes)?;
        }
        anyhow::ensure!(
            (1..=self.max_top_box()).contains(&self.top_box),
            "top_box must be in [1, {}], got {}",
            self.max_top_box(),
            self.top_box
        );
        anyhow::ensure!(
            self.top_expert >= 1 && self.top_expert <= self.experts_per_box,
            "top_expert must be in [1, {}], got {}",
            self.experts_per_box,
            self.top_expert
        );
        anyhow::ensure!(
            self.mosme_every >= 1,
            "mosme_every must be at least 1, got {}",
            self.mosme_every
        );
        anyhow::ensure!(
            self.geom_slots >= 2,
            "geom_slots must be at least 2, got {}",
            self.geom_slots
        );
        anyhow::ensure!(self.geom_dim >= 1, "geom_dim must be positive");
        if self.ncm_concept_codes != 0 {
            anyhow::ensure!(
                self.geom_slots.is_power_of_two(),
                "nested concept slots must be a power of two"
            );
            let levels = self.geom_slots.ilog2() as usize + 1;
            anyhow::ensure!(
                (2..=self.hidden_size / levels).contains(&self.ncm_concept_codes),
                "ncm_concept_codes must fit {levels} disjoint codebooks in the {} slot projection rows",
                self.hidden_size
            );
        }
        anyhow::ensure!(
            self.geom_refine_steps >= 1,
            "geom_refine_steps must be at least 1, got {}",
            self.geom_refine_steps
        );
        anyhow::ensure!(
            self.geom_repulsion > 0.0,
            "geom_repulsion must be positive, got {}",
            self.geom_repulsion
        );
        anyhow::ensure!(
            self.geom_cond_hidden >= 1,
            "geom_cond_hidden must be positive"
        );
        anyhow::ensure!(
            self.geom_frequency >= 2 && self.geom_frequency.is_multiple_of(2),
            "geom_frequency must be even and at least 2, got {}",
            self.geom_frequency
        );
        validate_field_box_names(&self.field_boxes)?;
        validate_cybersecurity_box_names(&self.cybersecurity_boxes)?;
        validate_deps_box_names(&self.deps_boxes)?;
        let ids = self.box_ids();
        let mut disabled = std::collections::BTreeSet::new();
        for id in &self.disabled_boxes {
            anyhow::ensure!(
                ids.contains(id),
                "disabled_boxes names '{id}', which is not a box of this config"
            );
            anyhow::ensure!(disabled.insert(id), "disabled_boxes lists '{id}' twice");
        }
        anyhow::ensure!(
            disabled.len() < ids.len(),
            "disabled_boxes disables every box; at least one must stay enabled"
        );
        Ok(())
    }

    /// The per-language specialist boxes this config builds — one
    /// `coding:{name}` box per [`Self::coding_boxes`] entry, in list order —
    /// plus one `field:{name}` box per [`Self::field_boxes`] entry and one
    /// `cybersecurity:{key}` box per [`Self::cybersecurity_boxes`] entry,
    /// each appended after the last so the earlier box positions — and the
    /// checkpoints keyed by them — are undisturbed. [`Self::disabled_boxes`]
    /// are switched off at the box level.
    pub fn mosme_spec(&self) -> anyhow::Result<MosmeSpec> {
        let spec = if self.coding_boxes.is_empty() {
            // Only non-coding boxes (see `validate`): start from no box and
            // append, validating once at least one box exists.
            let empty = MosmeSpec {
                boxes: Vec::new(),
                top_box: self.top_box,
                top_expert: self.top_expert,
                route_on_tokens: true,
                balance: Default::default(),
            };
            if self.field_boxes.is_empty() {
                empty
            } else {
                empty.with_field_boxes(&self.field_boxes, self.experts_per_box)?
            }
        } else {
            coding_spec_for(
                &self.coding_boxes,
                self.experts_per_box,
                self.top_box,
                self.top_expert,
            )?
            .with_field_boxes(&self.field_boxes, self.experts_per_box)?
        };
        // Each step only appends or flags, and a config without the newer
        // fields takes neither, so its spec is the historical one exactly.
        let spec = if self.cybersecurity_boxes.is_empty() {
            spec
        } else {
            spec.with_cybersecurity_boxes(&self.cybersecurity_boxes, self.experts_per_box)?
        };
        let spec = if self.deps_boxes.is_empty() {
            spec
        } else {
            spec.with_deps_boxes(&self.deps_boxes, self.experts_per_box)?
        };
        if self.disabled_boxes.is_empty() {
            Ok(spec)
        } else {
            spec.with_disabled_boxes(&self.disabled_boxes)
        }
    }

    /// The largest valid `top_box`: the coding box count, as it always was,
    /// or every box when the layout has no coding box.
    pub fn max_top_box(&self) -> usize {
        if self.coding_boxes.is_empty() {
            self.num_boxes()
        } else {
            self.coding_boxes.len()
        }
    }

    /// Total routing boxes: the configured coding boxes plus the field and
    /// cybersecurity boxes.
    pub fn num_boxes(&self) -> usize {
        self.coding_boxes.len()
            + self.field_boxes.len()
            + self.cybersecurity_boxes.len()
            + self.deps_boxes.len()
    }

    /// Every box id in router order: `coding:{l}`, then `field:{f}`, then
    /// `cybersecurity:{k}`, then `deps:{k}`.
    pub fn box_ids(&self) -> Vec<String> {
        self.coding_boxes
            .iter()
            .map(|l| format!("coding:{l}"))
            .chain(self.field_boxes.iter().map(|f| format!("field:{f}")))
            .chain(
                self.cybersecurity_boxes
                    .iter()
                    .map(|k| format!("{CYBERSECURITY_BOX}:{k}")),
            )
            .chain(self.deps_boxes.iter().map(|k| format!("{DEPS_BOX}:{k}")))
            .collect()
    }

    /// The box-router index of a box id, when this config builds that box.
    pub fn box_index(&self, box_id: &str) -> Option<usize> {
        self.box_ids().iter().position(|id| id == box_id)
    }

    /// The box-router index of `field:{field}`, when the field is configured.
    pub fn field_box_index(&self, field: &str) -> Option<usize> {
        self.field_boxes
            .iter()
            .position(|f| f == field)
            .map(|idx| self.coding_boxes.len() + idx)
    }

    /// The box-router index of `cybersecurity:{key}`, when configured.
    pub fn cybersecurity_box_index(&self, key: &str) -> Option<usize> {
        self.cybersecurity_boxes
            .iter()
            .position(|k| k == key)
            .map(|idx| self.coding_boxes.len() + self.field_boxes.len() + idx)
    }

    /// The box-router index of `deps:{key}`, when configured.
    pub fn deps_box_index(&self, key: &str) -> Option<usize> {
        self.deps_boxes.iter().position(|k| k == key).map(|idx| {
            self.coding_boxes.len() + self.field_boxes.len() + self.cybersecurity_boxes.len() + idx
        })
    }

    /// What one training example supervises in the probe router: its language
    /// box when the language names a configured coding box (unchanged whether
    /// or not a field is also present), else its field box when the field
    /// names a configured field box, else its cybersecurity box when the
    /// field names a configured cybersecurity key. An unconfigured language
    /// or an unknown field supervises nothing — except that a language the
    /// domain contract promoted ([`CodeLanguage::is_promoted`]) and the config
    /// does not name falls through to the field, exactly as it did when such
    /// a language still parsed as unknown.
    pub fn box_target(
        &self,
        language: Option<CodeLanguage>,
        field: Option<&str>,
    ) -> Option<BoxTarget> {
        let field_target = |field: Option<&str>| {
            let field = field?;
            self.field_box_index(field)
                .or_else(|| self.cybersecurity_box_index(field))
                .map(BoxTarget::Field)
        };
        match language {
            Some(language) => {
                let coding = self
                    .coding_boxes
                    .iter()
                    .position(|c| c == language.name())
                    .map(BoxTarget::Language);
                match coding {
                    None if language.is_promoted() => field_target(field),
                    other => other,
                }
            }
            None => field_target(field),
        }
    }

    /// The trunk configuration, with the hybrid schedule, rotary positions
    /// at `rotary_fraction`, GQA, QK-Norm, the configured norm kind and the
    /// per-language MoSME boxes on every `mosme_every`-th layer.
    pub fn to_lm_config(&self) -> anyhow::Result<LmConfig> {
        self.validate()?;
        let schedule = AttentionSchedule::parse(&self.attention, self.num_layers, 64, 8)?;
        let mosme = MosmeTrunkConfig::new(self.mosme_spec()?)
            .with_every_n_layers(self.mosme_every)
            .with_balance_bias(false)
            .with_shared_experts(self.shared_experts);
        Ok(LmConfig {
            vocab_size: self.vocab_size,
            context: self.context,
            hidden_size: self.hidden_size,
            num_layers: self.num_layers,
            num_heads: self.num_heads,
            intermediate_size: self.intermediate_size,
            cond_hidden_size: self.cond_hidden_size,
            frequency_embedding_size: self.frequency_embedding_size,
            num_blocks: 1,
            ..LmConfig::default()
        }
        .with_attention(schedule)
        .with_positions(PositionKind::Rotary)
        .with_kv_heads(self.num_kv_heads)
        .with_rotary_fraction(self.rotary_fraction)
        .with_qk_norm(self.qk_norm)
        .with_norm_kind(self.norm_kind)
        .with_mosme(mosme))
    }

    /// The geometric stream's [`GeomConfig`] projection (only the fields a
    /// [`GeomBlock`] reads are load-bearing: `dim`, `hidden_size`, `slots`,
    /// `refine_steps`, the conditioning sizes, `layer_norm_eps` and
    /// `repulsion`).
    fn to_geom_config(&self) -> GeomConfig {
        GeomConfig {
            vocab_size: self.vocab_size,
            scene_len: 40,
            hidden_size: self.hidden_size,
            slots: self.geom_slots,
            dim: self.geom_dim,
            num_blocks: 1,
            refine_steps: self.geom_refine_steps,
            cond_hidden_size: self.geom_cond_hidden,
            frequency_embedding_size: self.geom_frequency,
            layer_norm_eps: 1e-5,
            initializer_range: 0.02,
            repulsion: self.geom_repulsion,
            sigma_data: 0.5,
            moe_boxes: 0,
            moe_experts: 1,
            moe_top_k: 1,
            answer_tokens: Vec::new(),
        }
    }

    /// `weight * out + out`: one biased linear map's parameter count.
    fn linear(in_features: usize, out_features: usize) -> usize {
        in_features * out_features + out_features
    }

    /// Parameter counts from the shapes alone, split by component so the
    /// accounting can be checked by hand. Returns `(trunk, geom_stream,
    /// probe_router, resident_experts)`. Call after `validate` (which
    /// `cost` does).
    fn shape_params(&self, spec: &MosmeSpec) -> (usize, usize, usize, usize) {
        let (h, c, i, l) = (
            self.hidden_size,
            self.cond_hidden_size,
            self.intermediate_size,
            self.num_layers,
        );
        let head_dim = h / self.num_heads;
        let kv_dim = self.num_kv_heads * head_dim;
        let k = spec.boxes.len();
        let e = self.experts_per_box;
        let router_in = c + h; // route_on_tokens: [cond, token]
        let expert_mlp = Self::linear(h, i) + Self::linear(i, h);
        let norm_params = match self.norm_kind {
            NormKind::Layer => 2 * h,
            NormKind::Rms => h,
        };
        let qk_norm_params = if self.qk_norm { 2 * head_dim } else { 0 };

        // Trunk, per layer: q/out full-width, k/v at the KV width, the two
        // mode-mixing logits, optional QK-Norm scales, two trunk norms, the
        // adaLN modulation.
        let attention = 2 * Self::linear(h, h) + 2 * Self::linear(h, kv_dim) + 2 + qk_norm_params;
        let adaln = Self::linear(c, 6 * h);
        let embedding = self.vocab_size * h;
        let time_embedder = Self::linear(self.frequency_embedding_size, c) + Self::linear(c, c);
        let sparse_ffn = Self::linear(router_in, k)
            + k * Self::linear(router_in, e)
            + k * e // the enabled masks are real tensors
            + k * e * expert_mlp;
        let mosme = MosmeTrunkConfig::new(spec.clone()).with_every_n_layers(self.mosme_every);
        let sparse_layers = mosme.num_hierarchical_layers(l);
        let trunk = embedding
            + time_embedder
            + l * (attention + 2 * norm_params + adaln)
            + sparse_layers * sparse_ffn
            + (l - sparse_layers) * expert_mlp
            + norm_params; // the final norm

        let (d, gc, gf) = (self.geom_dim, self.geom_cond_hidden, self.geom_frequency);
        let geom = Self::linear(h, d) // slot init
            + Self::linear(d, d) // queries
            + 2 * Self::linear(h, d) // keys and values
            + Self::linear(d, h) // writer_in
            + Self::linear(h, h) // writer_out
            + 2 * h // the block's LayerNorm
            + Self::linear(gf, gc)
            + Self::linear(gc, gc) // sigma embedder
            + 2 * Self::linear(gc, h) // FiLM scale and shift
            + d * d
            + d // the metric's Cholesky parameters
            + 2 // repulsion and attention-temperature logits
            + Self::linear(d, h); // the zero-init readout

        let probe = Self::linear(router_in, k) + k * Self::linear(router_in, e) + k * e;
        // A config with a disabled box gives every router a `[1, K]` box mask
        // (a real tensor, like the expert masks); one without has none.
        let box_mask = if self.disabled_boxes.is_empty() { 0 } else { k };
        (
            trunk + sparse_layers * box_mask,
            geom,
            probe + box_mask,
            sparse_layers * k * e * expert_mlp,
        )
    }

    /// Counted cost of one token, from the shapes: active parameters (what a
    /// token actually touches — the trunk's cost model at `context`, plus the
    /// embedding, the geometric stream and the probe router) against the
    /// total the checkpoint holds (every resident expert included).
    pub fn cost(&self) -> anyhow::Result<StudentCost> {
        self.validate()?;
        let spec = self.mosme_spec()?;
        let trunk_cost = self.to_lm_config()?.cost(self.context)?.total();
        let (trunk_total, geom, probe, resident_experts) = self.shape_params(&spec);
        let embedding = self.vocab_size * self.hidden_size;
        Ok(StudentCost {
            active_params: trunk_cost.active_params + embedding + geom + probe,
            total_params: trunk_total + geom + probe,
            trunk_flops_per_token: trunk_cost.flops,
            geom_stream_params: geom,
            probe_router_params: probe,
            resident_expert_params: resident_experts,
        })
    }
}

/// What one token costs in a [`GeometricStudent`], counted from the shapes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StudentCost {
    /// Parameters a token actually touches: the trunk's counted active
    /// parameters (sparse experts at `top_box * top_expert`), plus the tied
    /// embedding, the geometric stream and the probe router.
    pub active_params: usize,
    /// Every parameter the checkpoint holds, resident experts included.
    pub total_params: usize,
    /// Trunk FLOPs per token at `context` (the cost model's multiply-adds
    /// times two). Not counted here: the causal geometric stream, whose
    /// per-token cost at position `t` is dominated by its geodesic context,
    /// about `2 * geom_slots * geom_dim * t` multiply-adds (see the module
    /// docs).
    pub trunk_flops_per_token: f64,
    pub geom_stream_params: usize,
    pub probe_router_params: usize,
    /// Parameters of the resident specialists a token did *not* necessarily
    /// touch — the honesty half of the MoSME accounting.
    pub resident_expert_params: usize,
}

/// The router-which-knows readout: which specialist box would handle each
/// token, read from the gates alone — no expert MLP ran.
#[derive(Debug, Clone)]
pub struct LanguageRouting {
    /// Mean box gate over every token. A distribution: every gate row sums
    /// to 1, so their mean does too. The coding prefix is parallel to the
    /// model's [`StudentConfig::coding_boxes`]; any remaining entries are the
    /// configured field boxes, in [`StudentConfig::field_boxes`] order.
    pub traffic: Vec<f32>,
    /// Each token's most likely *language* specialist, flattened `[b * n]`:
    /// the argmax over the coding boxes, decoded through the model's
    /// [`StudentConfig::coding_boxes`]. Unchanged when field boxes exist —
    /// a field box is not a language, and this readout's callers
    /// (`crate::langdata::router_agreement`) speak [`CodeLanguage`].
    pub top_language: Vec<CodeLanguage>,
    /// Each token's most likely box over *all* boxes, coding and field,
    /// flattened `[b * n]`: the raw box-router argmax. Compare against
    /// [`BoxTarget::box_index`].
    pub top_box: Vec<usize>,
    /// The trunk's own per-sparse-layer routing statistics, in execution
    /// order (what actually fired inside the trunk pass).
    pub trunk_layers: Vec<crate::moe::RoutingStats>,
}

/// Output of a student pass.
#[derive(Debug)]
pub struct StudentForward<B: Backend> {
    /// `[b, n, vocab]`, from the trunk's tied readout of the
    /// geometrically-refined hidden states. The loss attach point. Causal:
    /// position `t` depends on tokens `0..=t` only.
    pub logits: Tensor<B, 3>,
    /// The residual stream after the geometric write-back, `[b, n, hidden]`
    /// (before the trunk's final norm).
    pub hidden: Tensor<B, 3>,
    /// The certified refinement trace of the final position's slot set:
    /// energy and displacement per relaxation step. The energy descends by
    /// construction (at every position; the final one is reported).
    pub refine: RefineTrace,
    pub routing: LanguageRouting,
}

/// The geometric stream's states from [`GeometricStudent::slots_at_depth`]:
/// the relaxed slot states alongside the hidden states they were written
/// back into and the certified trace.
#[derive(Debug)]
pub struct SlotPass<B: Backend> {
    /// The residual stream after the geometric write-back, `[b, n, hidden]`
    /// (identical to `forward_depth`'s hidden for the same arguments).
    pub hidden: Tensor<B, 3>,
    /// The relaxed slot states of the final position `[b, geom_slots,
    /// geom_dim]` — the attractor the certified refinement landed on after
    /// reading the whole input (each position has its own slot set; the
    /// final one's prefix is everything).
    pub slots: Tensor<B, 3>,
    /// The certified refinement trace of that slot set: energy and
    /// displacement per step.
    pub refine: RefineTrace,
}

/// The chunk bounds of every prefix, position-major (entry `t * K + j`):
/// for position `t`, prefix length `m = t + 1` and slot `j`, chunk `j` is
/// `[j m / K, max((j + 1) m / K, j m / K + 1))` -- the contiguous-chunk rule
/// the stream has always pooled the whole sequence with, applied to each
/// prefix. A prefix shorter than `K` repeats single-position chunks rather
/// than leaving a slot empty, as the whole-sequence rule did; `end <= m`
/// holds for every `j < K`, so no chunk reaches past its own position.
struct PrefixChunks {
    /// Prefix-sum index of each chunk's first position.
    starts: Vec<i64>,
    /// Prefix-sum index one past each chunk's last position.
    ends: Vec<i64>,
    /// `end - start >= 1`, as the divisor of the chunk mean.
    lengths: Vec<f32>,
}

impl PrefixChunks {
    fn new(n: usize, slots: usize) -> anyhow::Result<Self> {
        anyhow::ensure!(slots >= 1, "the geometric stream needs at least one slot");
        let total = n.checked_mul(slots).ok_or_else(|| {
            anyhow::anyhow!("{n} positions times {slots} slots overflows the index space")
        })?;
        let mut starts = Vec::with_capacity(total);
        let mut ends = Vec::with_capacity(total);
        let mut lengths = Vec::with_capacity(total);
        for t in 0..n {
            let m = t + 1;
            for j in 0..slots {
                let start = j * m / slots;
                let end = ((j + 1) * m / slots).max(start + 1);
                starts.push(i64::try_from(start)?);
                ends.push(i64::try_from(end)?);
                lengths.push((end - start) as f32);
            }
        }
        Ok(Self {
            starts,
            ends,
            lengths,
        })
    }
}

/// Element budget of one causal-context score block `[b, positions * K,
/// visible keys]`: 4 Mi f32, 16 MiB. It bounds the transient (a 4096-token
/// row with 16 slots runs in 64-position blocks instead of one 1 GiB score
/// tensor); the result depends on it only through float summation order.
const CONTEXT_BLOCK_ELEMENTS: usize = 1 << 22;

/// `t [b, m, d] @ g [d, d]`, flattened so the matmul stays two-dimensional.
fn metric_product<B: Backend>(t: Tensor<B, 3>, g: &Tensor<B, 2>) -> Tensor<B, 3> {
    let [b, m, d] = t.dims();
    t.reshape([b * m, d]).matmul(g.clone()).reshape([b, m, d])
}

/// Causal geodesic attention: the context each slot is drawn toward, with
/// the slot set of position `t` reading the keys of positions `0..=t` only.
///
/// `queries` is `[b, n * K, d]`, position-major (one slot set per position,
/// [`GeometricStudent::init_slots`]); `keys` and `values` are `[b, n, d]`.
/// Each weight is `softmax_s(-||q - k_s||^2_G / tau)` over the visible
/// keys -- the [`crate::geometry::GeomBlock::refine`] context, masked. The
/// squared distance expands to `q'Gq - 2 q'G k_s + k_s'G k_s`; the `q'Gq`
/// term is constant along a softmax row and cancels exactly, so it is
/// never formed, and masked keys get `-inf` (weight exactly zero, whatever
/// the masked tokens are).
///
/// The cost is the price of exactness: every position's queries are a
/// function of its own prefix, so no prefix-sum shortcut exists, and the
/// context is `O(n^2 K d)` -- computed once per forward, outside the
/// relaxation loop, in position blocks of at most
/// [`CONTEXT_BLOCK_ELEMENTS`] scores.
fn causal_geodesic_context<B: Backend>(
    g: &Tensor<B, 2>,
    queries: Tensor<B, 3>,
    keys: Tensor<B, 3>,
    values: Tensor<B, 3>,
    tau_t: &Tensor<B, 1>,
    slots: usize,
) -> Tensor<B, 3> {
    let [b, n, _] = keys.dims();
    let device = keys.device();
    let scale = tau_t
        .clone()
        .recip()
        .unsqueeze_dim::<2>(0)
        .unsqueeze_dim::<3>(0);
    let query_g = metric_product(queries, g); // [b, n * K, d]
    let key_norms = metric_product(keys.clone(), g)
        .mul(keys.clone())
        .sum_dim(2)
        .reshape([b, 1, n]); // k_s' G k_s
    let block = (CONTEXT_BLOCK_ELEMENTS / (b * slots * n).max(1)).clamp(1, n);
    let mut parts = Vec::with_capacity(n.div_ceil(block));
    let mut start = 0;
    while start < n {
        let len = block.min(n - start);
        let visible = start + len;
        let rows = len * slots;
        // Row r is slot r % K of position start + r / K; key s is visible to
        // it iff s <= that position.
        let position = Tensor::<B, 1, Int>::arange(0..rows as i64, &device)
            .div_scalar(slots as i64)
            .add_scalar(start as i64)
            .reshape([rows, 1]);
        let key = Tensor::<B, 1, Int>::arange(0..visible as i64, &device).reshape([1, visible]);
        let future = key.greater(position).unsqueeze_dim::<3>(0); // [1, rows, visible]
        let mask =
            Tensor::<B, 3>::zeros([1, rows, visible], &device).mask_fill(future, f32::NEG_INFINITY);
        let scores = query_g
            .clone()
            .narrow(1, start * slots, rows)
            .matmul(keys.clone().narrow(1, 0, visible).swap_dims(1, 2))
            .mul_scalar(2.0)
            .sub(key_norms.clone().narrow(2, 0, visible))
            .mul(scale.clone())
            .add(mask);
        parts.push(softmax(scores, 2).matmul(values.clone().narrow(1, 0, visible)));
        start = visible;
    }
    Tensor::cat(parts, 1)
}

/// The student's incremental generation state: the trunk's key/value cache
/// plus how many tokens it has absorbed.
///
/// The trunk already caches its attention state ([`crate::lm::KvCache`],
/// certified by `kv_cache_matches_full_recompute`), and a student that carries
/// it between steps decodes in one layer per token instead of re-running the
/// whole sequence per token — which is what `dblocks nina chat` does today
/// (`greedy_generate` calls `forward` once per emitted token).
///
/// What this cache does **not** do is make the geometric stream incremental.
/// The stream pools every position's slot set out of that position's prefix,
/// so an incremental version would have to carry a per-position slot state and
/// prove it equal to the recomputed one; that is unimplemented, and a student
/// with a trained (non-zero) stream therefore still recomputes the stream for
/// the span each call carries. [`GeometricStudent::stream_is_noop`] answers
/// whether that recomputation is free, and the certificate
/// `student_cached_generation_matches_the_naive_loop` pins the bit-exact case
/// rather than claiming the general one.
#[derive(Debug)]
pub struct StudentCache<B: Backend> {
    trunk: crate::lm::KvCache<B>,
    /// Tokens the cache has absorbed — where the next one lands.
    absorbed: usize,
}

impl<B: Backend> StudentCache<B> {
    /// A cache for a trunk of `num_layers` layers.
    pub fn new(num_layers: usize) -> Self {
        Self {
            trunk: crate::lm::KvCache::new(num_layers),
            absorbed: 0,
        }
    }

    /// Tokens absorbed so far.
    pub fn position(&self) -> usize {
        self.absorbed
    }

    /// Forget every absorbed token, so the cache can serve another prompt.
    pub fn clear(&mut self) {
        self.trunk.clear();
        self.absorbed = 0;
    }
}

/// The argmax of a logits tensor's final position, as a byte-token id.
fn argmax_last<B: Backend>(logits: &Tensor<B, 3>) -> anyhow::Result<u16> {
    let [b, n, vocab] = logits.dims();
    anyhow::ensure!(b == 1, "one sequence at a time, got a batch of {b}");
    anyhow::ensure!(n >= 1, "no position to read the argmax from");
    // argmax keeps its reduced dim; reshape before reading the scalar, exactly
    // as the CLI's greedy loop does.
    let picked = logits
        .clone()
        .slice([0..1, (n - 1)..n, 0..vocab])
        .reshape([vocab])
        .argmax(0)
        .reshape([1]);
    let next: i64 = picked
        .into_data()
        .iter::<i64>()
        .next()
        .ok_or_else(|| anyhow::anyhow!("the argmax produced no index"))?;
    u16::try_from(next)
        .map_err(|error| anyhow::anyhow!("the argmax index {next} is not a byte-token id: {error}"))
}

/// The specialist coding student. See the module docs for the architecture
/// and the wave-2 entry points.
#[derive(Module, Debug)]
/// The student model: a trunk, a causal geometric stream, a readout.
pub struct GeometricStudent<B: Backend> {
    trunk: LanguageModel<B>,
    /// Chunk-pooled hidden states to the initial concept points.
    slot_init: Linear<B>,
    /// The certified geometric refinement (metric, geodesic attention,
    /// energy descent).
    geom: GeomBlock<B>,
    /// Geometric space back into the residual stream. **Zero-initialized**:
    /// a fresh student is exactly the plain trunk, so the stream starts as
    /// pure option value.
    readout: Linear<B>,
    /// The router-which-knows: gates over the per-language boxes, read from
    /// hidden states without running any expert.
    probe: HierarchicalRouter<B>,
    #[module(skip)]
    config: StudentConfig,
}

impl<B: Backend<FloatElem = f32>> GeometricStudent<B> {
    /// Build a student from `config`. Fallible because
    /// [`StudentConfig::validate`] and [`LanguageModel::new`] are: a bad
    /// architecture names the field at fault instead of panicking inside an
    /// initializer.
    pub fn new(config: &StudentConfig, device: &B::Device) -> anyhow::Result<Self> {
        config.validate()?;
        let trunk = LanguageModel::new(&config.to_lm_config()?, device)?;
        let spec = config.mosme_spec()?;
        Ok(Self {
            slot_init: LinearConfig::new(config.hidden_size, config.geom_dim)
                .with_bias(true)
                .init(device),
            geom: GeomBlock::new(&config.to_geom_config(), device),
            readout: LinearConfig::new(config.geom_dim, config.hidden_size)
                .with_bias(true)
                .with_initializer(Initializer::Zeros)
                .init(device),
            probe: HierarchicalRouter::new(
                &MosmeConfig::new(config.hidden_size, config.cond_hidden_size, spec)
                    .with_shared_experts(config.shared_experts),
                device,
            ),
            trunk,
            config: config.clone(),
        })
    }

    /// The language trunk, for the crate's existing training machinery.
    pub fn trunk(&self) -> &LanguageModel<B> {
        &self.trunk
    }

    pub fn config(&self) -> &StudentConfig {
        &self.config
    }

    /// The probe router, e.g. to enable or disable a specialist
    /// (`HierarchicalRouter::set_enabled`).
    pub fn probe_router(&self) -> &HierarchicalRouter<B> {
        &self.probe
    }

    /// The initial geometric state of every position's slot set, causally:
    /// slot `j` of position `t` starts at `slot_init` of the mean hidden
    /// state over chunk `j` of the prefix `0..=t` ([`PrefixChunks`]), so it
    /// starts near the region of the prefix it was pooled from. Returned
    /// position-major, `[b, n * geom_slots, geom_dim]`.
    ///
    /// `slot_init` is affine, so the mean of the projected states is the
    /// projection of the mean. Projecting first lets one prefix sum in the
    /// `geom_dim`-wide space serve every chunk of every prefix: `O(n K d)`
    /// after the `O(n hidden d)` projection.
    fn init_slots(&self, h: &Tensor<B, 3>) -> anyhow::Result<Tensor<B, 3>> {
        let [b, n, _] = h.dims();
        let slots = self.config.geom_slots;
        let device = h.device();
        let projected = self.slot_init.forward(h.clone());
        let [_, _, dim] = projected.dims();
        // Entry i of the prefix is the sum of the first i projected positions
        // (entry zero is the empty sum).
        let prefix = Tensor::cat(
            vec![
                Tensor::<B, 3>::zeros([b, 1, dim], &device),
                projected.cumsum(1),
            ],
            1,
        );
        let chunks = PrefixChunks::new(n, slots)?;
        let ends = Tensor::<B, 1, Int>::from_ints(chunks.ends.as_slice(), &device);
        let starts = Tensor::<B, 1, Int>::from_ints(chunks.starts.as_slice(), &device);
        let lengths = Tensor::<B, 1>::from_floats(chunks.lengths.as_slice(), &device).reshape([
            1,
            n * slots,
            1,
        ]);
        Ok((prefix.clone().select(1, ends) - prefix.select(1, starts)) / lengths)
    }

    /// Residual nearest-code encoding of each causal prefix's concept slots.
    /// The levels lift one, two, four, and then finer vectors to the full slot grid.
    /// The codebooks are tied to disjoint rows of the learned slot projection.
    fn nested_concepts(&self, slots: Tensor<B, 3>) -> Tensor<B, 3> {
        let codes = self.config.ncm_concept_codes;
        if codes == 0 {
            return slots;
        }
        let [batch, positions, dim] = slots.dims();
        let width = self.config.geom_slots;
        let frames = batch * (positions / width);
        let input = slots.clone().reshape([frames, width, dim]);
        let mut decoded = input.zeros_like();
        let scale = (self.config.hidden_size as f32 / dim as f32).sqrt();
        let vectors = self.slot_init.weight.val().mul_scalar(scale);
        for level in 0..=width.ilog2() as usize {
            let groups = 1 << level;
            let span = width / groups;
            let residual = (input.clone() - decoded.clone())
                .detach()
                .reshape([frames, groups, span, dim])
                .mean_dim(2)
                .reshape([frames * groups, dim]);
            let book = vectors.clone().narrow(0, level * codes, codes);
            let ids = nearest_codes(residual, book.clone().detach());
            let selected = book.select(0, ids).reshape([frames, groups, 1, dim]);
            decoded = decoded
                + selected
                    .expand([frames, groups, span, dim])
                    .reshape([frames, width, dim]);
        }
        straight_through(slots, decoded.reshape([batch, positions, dim]))
    }

    /// One causal geometric pass over the trunk's hidden states `[b, n,
    /// hidden]`: every position `t` gets its own slot set, pooled from the
    /// prefix `0..=t` ([`Self::init_slots`]), drawn toward a geodesic
    /// context read from the keys of `0..=t` only
    /// ([`causal_geodesic_context`]), relaxed by the block's certified
    /// energy descent, and written back into position `t` alone through the
    /// zero-initialized readout. Position `t`'s write is therefore what the
    /// whole-sequence stream computed on `tokens[..=t]` (up to float
    /// summation order) -- the function generation always evaluated at the
    /// last position -- and no later token, padding included, reaches it.
    ///
    /// Returns the modified hidden states, the relaxed slot set of the
    /// *final* position `[b, geom_slots, geom_dim]` (its prefix is the whole
    /// input, so it is the state the whole-sequence stream reported) and the
    /// certified trace of that same slot set. Every position's relaxation
    /// uses the same metric, step size and repulsion, so the descent the
    /// trace certifies holds for each of them.
    ///
    /// The block's *own* symbolic-stream write (`writer_out`, not
    /// zero-initialized) is deliberately not computed: using it would break
    /// the fresh-student-is-the-plain-trunk contract. The certified half of
    /// the refinement -- the geometric trajectory and its energy trace -- is
    /// what this stream keeps; the write into the hidden states is this
    /// module's own zero-initialized projection of the relaxed slots.
    pub(crate) fn geometric_pass(
        &self,
        h: &Tensor<B, 3>,
        refine_override: Option<usize>,
    ) -> anyhow::Result<(Tensor<B, 3>, Tensor<B, 3>, RefineTrace)> {
        self.geometric_pass_with(
            h,
            GeomPassOptions {
                refine_override,
                compute_trace: true,
                skip_if_frozen_noop: false,
                cached_eta: None,
            },
        )
    }

    /// [`Self::geometric_pass`] with exact FLOP-saving controls:
    /// - `compute_trace == false` skips the per-step `energy_value` matmuls
    ///   and host `.into_scalar()` syncs (exact 0.0 residual on output and
    ///   gradients);
    /// - `skip_if_frozen_noop == true` bypasses the entire geometric stream
    ///   when `readout` is both zero and frozen (`!require_grad`), an exact
    ///   0.0 identity for both forward and backward;
    /// - `cached_eta` reuses a precomputed Lipschitz step size when the
    ///   metric field is frozen.
    pub(crate) fn geometric_pass_with(
        &self,
        h: &Tensor<B, 3>,
        opts: GeomPassOptions,
    ) -> anyhow::Result<(Tensor<B, 3>, Tensor<B, 3>, RefineTrace)> {
        let [b, n, _] = h.dims();
        anyhow::ensure!(n >= 1, "the geometric stream needs at least one position");
        let slots = self.config.geom_slots;
        let dim = self.config.geom_dim;
        if opts.skip_if_frozen_noop && self.readout_is_frozen() && self.stream_is_noop() {
            let zeros = Tensor::<B, 3>::zeros([b, slots, dim], &h.device());
            return Ok((
                h.clone(),
                zeros,
                RefineTrace {
                    energy: Vec::new(),
                    displacement: Vec::new(),
                },
            ));
        }

        let steps = opts
            .refine_override
            .unwrap_or(self.config.geom_refine_steps);
        let z0 = self.nested_concepts(self.init_slots(h)?); // [b, n * K, d]
        let [_, _, dim] = z0.dims();
        // The clean path: noise scale zero, as the whole-sequence pass ran it.
        let landscape = self.geom.landscape(h.clone(), 0.0);
        let g = self.geom.metric_field().metric();
        let eta = opts
            .cached_eta
            .unwrap_or_else(|| self.geom.step_size(&g, landscape.lambda));
        let queries = self.geom.slot_queries(z0.clone());
        let context = causal_geodesic_context(
            &g,
            queries,
            landscape.keys,
            landscape.values,
            &landscape.tau_t,
            slots,
        )
        .reshape([b * n, slots, dim]);

        // Every position's slot set relaxes at once: one batch row per
        // (sequence, position), `O(n K d^2)` per step.
        let mut z = z0.reshape([b * n, slots, dim]);
        let final_set = |t: Tensor<B, 3>| -> Tensor<B, 3> {
            t.reshape([b, n, slots, dim])
                .narrow(1, n - 1, 1)
                .reshape([b, slots, dim])
        };
        let mut energy = Vec::new();
        let mut displacement = Vec::new();
        if opts.compute_trace {
            let final_context = final_set(context.clone().detach());
            energy.reserve(steps);
            displacement.reserve(steps);
            for _ in 0..steps {
                let z_old = final_set(z.clone().detach());
                z = crate::geometry::energy_grad_step_t(
                    &g,
                    &z,
                    &context,
                    &landscape.lambda_t,
                    slots,
                    eta,
                );
                let z_final = final_set(z.clone().detach());
                energy.push(energy_value(
                    &g,
                    &z_final,
                    &final_context,
                    landscape.lambda,
                    slots,
                ));
                let dz = z_final.sub(z_old);
                displacement.push(dz.clone().mul(dz).mean().into_scalar());
            }
        } else {
            for _ in 0..steps {
                z = crate::geometry::energy_grad_step_t(
                    &g,
                    &z,
                    &context,
                    &landscape.lambda_t,
                    slots,
                    eta,
                );
            }
        }

        let pooled = z.clone().mean_dim(1).reshape([b, n, dim]);
        let delta = self.readout.forward(pooled); // [b, n, hidden]
        Ok((
            h.clone() + delta,
            final_set(z),
            RefineTrace {
                energy,
                displacement,
            },
        ))
    }

    /// The gates over the specialist boxes for already-computed hidden
    /// states: box traffic and each token's top specialist, without running
    /// any expert MLP.
    fn route_languages_from_hidden(&self, h: &Tensor<B, 3>) -> anyhow::Result<LanguageRouting> {
        let [b, n, _] = h.dims();
        let device = h.device();
        // The trunk's conditioning is a pure function of timestep zero; for
        // the probe the conditioning carries no information the hidden states
        // do not, so a zero vector keeps the readout a function of the tokens.
        let cond = Tensor::<B, 2>::zeros([b, self.config.cond_hidden_size], &device);
        let input = self.probe.router_input(h, &cond);
        let gates = self.probe.route(input);
        let traffic: Vec<f32> = gates
            .box_traffic()
            .reshape([self.config.num_boxes()])
            .into_data()
            .convert::<f32>()
            .iter::<f32>()
            .collect();
        let top_box: Vec<usize> = gates
            .box_gates
            .clone()
            .argmax(1)
            .reshape([b * n])
            .into_data()
            .convert::<i64>()
            .iter::<i64>()
            .map(|raw| {
                usize::try_from(raw).map_err(|_| {
                    anyhow::anyhow!("the box router produced a negative box index {raw}")
                })
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        // top_language stays a language readout: the argmax over the coding
        // prefix only, so a configured field box never makes it fail. The
        // decode goes through the config's box list, because the box order is
        // the config's, not the enum's.
        let coding_boxes = self.config.coding_boxes.len();
        if coding_boxes == 0 {
            // A layout without coding boxes (an expert-module composition) has
            // no language readout.
            return Ok(LanguageRouting {
                traffic,
                top_language: Vec::new(),
                top_box,
                trunk_layers: Vec::new(),
            });
        }
        let top_idx: Vec<i64> = gates
            .box_probs
            .narrow(1, 0, coding_boxes)
            .argmax(1)
            .reshape([b * n])
            .into_data()
            .convert::<i64>()
            .iter::<i64>()
            .collect();
        let mut top_language = Vec::with_capacity(top_idx.len());
        for raw in top_idx {
            let idx = usize::try_from(raw).map_err(|_| {
                anyhow::anyhow!("the box router produced a negative box index {raw}")
            })?;
            let name = self.config.coding_boxes.get(idx).ok_or_else(|| {
                anyhow::anyhow!(
                    "the box router produced coding box {idx}, but the config names {} coding \
                     boxes",
                    coding_boxes
                )
            })?;
            top_language.push(CodeLanguage::parse(name).map_err(|_| {
                anyhow::anyhow!(
                    "coding box '{name}' is not a language this build knows, so the per-language \
                     readout cannot decode it"
                )
            })?);
        }
        Ok(LanguageRouting {
            traffic,
            top_language,
            top_box,
            trunk_layers: Vec::new(),
        })
    }

    /// Which language specialist would handle each token of `tokens`, read
    /// from the trunk's hidden states through the probe gates alone — no
    /// expert MLP runs.
    pub fn route_languages(&self, tokens: Tensor<B, 2, Int>) -> anyhow::Result<LanguageRouting> {
        let (hidden, balance_loss) =
            self.trunk
                .forward_hidden_with_options(Some(tokens), 0, None, None, false)?;
        let mut routing = self.route_languages_from_hidden(&hidden)?;
        routing.trunk_layers = balance_loss
            .as_ref()
            .map_or_else(Vec::new, |aux| aux.to_host());
        Ok(routing)
    }

    /// Trunk pass, geometric refinement, readout: logits, the refined hidden
    /// states, the certified trace and the routing readout.
    pub fn forward(&self, tokens: Tensor<B, 2, Int>) -> anyhow::Result<StudentForward<B>> {
        self.forward_depth(tokens, None)
    }

    /// [`Self::forward`] with the refinement depth overridden — the
    /// test-time-compute knob: same weights, more or fewer certified
    /// relaxation steps.
    pub fn forward_depth(
        &self,
        tokens: Tensor<B, 2, Int>,
        refine_override: Option<usize>,
    ) -> anyhow::Result<StudentForward<B>> {
        let (trunk_hidden, balance_loss) =
            self.trunk
                .forward_hidden_with_options(Some(tokens), 0, None, None, false)?;
        let (hidden, _, refine) = self.geometric_pass(&trunk_hidden, refine_override)?;
        let logits = self.trunk.logits_from_hidden(hidden.clone());
        // The probe reads the *trunk's* hidden states -- the input
        // `specialist_step_boxes` trains it on and `route_languages` reads.
        // Reading the post-geometric states instead fed it an input it was
        // never trained on once the readout is non-zero, so this readout and
        // `route_languages` disagreed on the same tokens.
        let mut routing = self.route_languages_from_hidden(&trunk_hidden)?;
        routing.trunk_layers = balance_loss
            .as_ref()
            .map_or_else(Vec::new, |aux| aux.to_host());
        Ok(StudentForward {
            logits,
            hidden,
            refine,
            routing,
        })
    }

    /// Whether the geometric stream's readout projection is frozen (neither
    /// weight nor bias requires gradient).
    pub fn readout_is_frozen(&self) -> bool {
        !self.readout.weight.is_require_grad()
            && self
                .readout
                .bias
                .as_ref()
                .is_none_or(|b| !b.is_require_grad())
    }

    /// Precompute the geometric stream's certified relaxation step size `eta`
    /// once so frozen-metric training steps skip 24 power iterations per step.
    pub fn geom_step_size(&self) -> f32 {
        self.geom.cached_step_size()
    }

    /// First trunk layer index carrying a hierarchical MoSME site, if any.
    /// Embedding and layers `0..index` belong strictly to the frozen base
    /// during `--train-expert`.
    pub fn first_mosme_layer(&self) -> Option<usize> {
        self.trunk.first_mosme_layer()
    }

    /// Compute the trunk's residual stream entering layer `upto_layer`
    /// (embedding plus layers `0..upto_layer`). Used to compute or cache the
    /// frozen base prefix once before running layers `upto_layer..` during
    /// expert-only training.
    pub fn prefix_hidden(
        &self,
        tokens: Tensor<B, 2, Int>,
        upto_layer: usize,
    ) -> anyhow::Result<Tensor<B, 3>> {
        self.trunk.hidden_before(tokens, upto_layer)
    }

    /// A cache sized for this student's trunk.
    pub fn new_cache(&self) -> StudentCache<B> {
        StudentCache::new(self.trunk.num_layers())
    }

    /// Is this student's geometric stream a no-op?
    ///
    /// The stream is written back through a **zero-initialised** projection,
    /// so a fresh student is exactly the plain trunk. A cache can only promise
    /// bit-exact generation for such a student, because an incremental
    /// geometric pass over a growing prefix is not implemented (see
    /// [`StudentCache`]).
    pub fn stream_is_noop(&self) -> bool {
        let weight = self.readout.weight.val();
        let zero_weight = weight.clone().abs().sum().into_scalar() == 0.0;
        let zero_bias = self
            .readout
            .bias
            .as_ref()
            .is_none_or(|bias| bias.val().abs().sum().into_scalar() == 0.0);
        zero_weight && zero_bias
    }

    /// [`Self::forward`] with the trunk's key/value state carried between
    /// calls, for generation: a growing prefix costs one layer per token
    /// rather than the whole sequence.
    ///
    /// The trunk's cached pass is the one [`crate::lm`] already certifies
    /// (`kv_cache_matches_full_recompute`), so this is bit-identical to
    /// [`Self::forward`] whenever the geometric stream is a no-op — which a
    /// zero-initialised stream always is, and which
    /// [`GeometricStudent::stream_is_noop`] answers. With a *trained* stream
    /// the trunk's hidden states still match, but the stream's per-position
    /// prefix pooling is recomputed over the span this call carries, so the
    /// caller must not assume the whole-sequence result; the certificate
    /// states that boundary rather than blurring it.
    pub fn forward_cached(
        &self,
        tokens: Tensor<B, 2, Int>,
        cache: &mut StudentCache<B>,
    ) -> anyhow::Result<StudentForward<B>> {
        let (trunk_hidden, out) = self.trunk.forward_cached_states(tokens, &mut cache.trunk);
        cache.absorbed = cache.trunk.position();
        let (hidden, _, refine) = self.geometric_pass(&trunk_hidden, None)?;
        let logits = self.trunk.logits_from_hidden(hidden.clone());
        let mut routing = self.route_languages_from_hidden(&trunk_hidden)?;
        routing.trunk_layers = out
            .balance_loss
            .as_ref()
            .map_or_else(Vec::new, |aux| aux.to_host());
        Ok(StudentForward {
            logits,
            hidden,
            refine,
            routing,
        })
    }

    /// [`Self::forward_cached`] returning only the logits tensor, skipping
    /// `Self::route_languages_from_hidden`, the trunk's `balance_loss` host
    /// readout, and the geometric stream's per-step [`RefineTrace`] host
    /// syncs.
    ///
    /// Bit-identical to `forward_cached(tokens, cache)?.logits` (even when the
    /// geometric readout is non-zero), because only discarded diagnostics and
    /// probe routing are skipped.
    pub fn forward_cached_logits(
        &self,
        tokens: Tensor<B, 2, Int>,
        cache: &mut StudentCache<B>,
    ) -> anyhow::Result<Tensor<B, 3>> {
        let (trunk_hidden, _) = self.trunk.forward_cached_states(tokens, &mut cache.trunk);
        cache.absorbed = cache.trunk.position();
        let (hidden, _, _) = self.geometric_pass_with(
            &trunk_hidden,
            GeomPassOptions {
                refine_override: None,
                compute_trace: false,
                skip_if_frozen_noop: false,
                cached_eta: None,
            },
        )?;
        Ok(self.trunk.logits_from_hidden(hidden))
    }

    /// Greedy decoding that carries the trunk's state between steps.
    ///
    /// Each generated token is appended through [`Self::forward_cached_logits`],
    /// so the cost of an `n`-token answer is one layer per token instead of the
    /// `n` whole-sequence passes a naive loop pays, without computing discarded
    /// probe routing or refinement-trace host syncs. The tokens, the stopping
    /// rule and the context guard are the caller's, exactly as before: this
    /// changes how the forward is evaluated, not what is generated — and for
    /// a no-op stream (a fresh student) `generate_cached` and a naive loop
    /// produce the same tokens, which the certificate checks.
    pub fn generate_cached<F>(
        &self,
        prompt_ids: &[u16],
        max_new_tokens: usize,
        mut on_token: F,
    ) -> anyhow::Result<Vec<u16>>
    where
        F: FnMut(usize) -> anyhow::Result<()>,
    {
        let device: <B as burn::tensor::backend::BackendTypes>::Device = Default::default();
        let context = self.config.context;
        let mut ids: Vec<u16> = prompt_ids.to_vec();
        anyhow::ensure!(
            ids.len() < context,
            "the prompt is {} tokens against the model's {context}-token context window",
            ids.len()
        );
        anyhow::ensure!(
            !ids.is_empty(),
            "cannot generate from an empty prompt: the first token is read off the prompt pass"
        );
        let mut generated: Vec<u16> = Vec::new();
        let mut cache = self.new_cache();
        // The prompt is absorbed once, in one pass; the first generated token
        // is read off *that* pass's last position. Only generated tokens are
        // appended one at a time afterwards — feeding the last prompt token
        // again would absorb it twice, at two positions, and every later
        // token would be conditioned on a duplicated prompt ending.
        let flat: Vec<i64> = ids.iter().map(|t| i64::from(*t)).collect();
        let tokens =
            Tensor::<B, 1, Int>::from_ints(flat.as_slice(), &device).reshape([1, ids.len()]);
        let mut logits = self.forward_cached_logits(tokens, &mut cache)?;
        for step in 0..max_new_tokens {
            on_token(step)?;
            anyhow::ensure!(
                cache.absorbed < context,
                "context overflow during generation: the prefix grew to {} tokens against the \
                 model's {context}-token context window",
                cache.absorbed
            );
            let next = argmax_last(&logits)?;
            ids.push(next);
            generated.push(next);
            if step + 1 < max_new_tokens {
                let tokens =
                    Tensor::<B, 1, Int>::from_ints([i64::from(next)], &device).reshape([1, 1]);
                logits = self.forward_cached_logits(tokens, &mut cache)?;
            }
        }
        Ok(generated)
    }

    /// The geometric stream's states at a refinement depth: the same
    /// computation as [`Self::forward_depth`], but returning the relaxed slot
    /// states instead of the logits and routing. The vecread lens
    /// ([`crate::vecread`]) reads the slot geometry from here.
    pub fn slots_at_depth(
        &self,
        tokens: Tensor<B, 2, Int>,
        refine_override: Option<usize>,
    ) -> anyhow::Result<SlotPass<B>> {
        let (hidden, _) =
            self.trunk
                .forward_hidden_with_options(Some(tokens), 0, None, None, false)?;
        let (hidden, slots, refine) = self.geometric_pass(&hidden, refine_override)?;
        Ok(SlotPass {
            hidden,
            slots,
            refine,
        })
    }

    /// The geometric stream's learned metric field, for metric-native
    /// diagnostics (the vecread slot-geometry section computes pairwise slot
    /// distances through it).
    pub(crate) fn geom_metric(&self) -> &crate::geometry::MetricField<B> {
        self.geom.metric_field()
    }

    /// Validation hook for the vecread causal certificates: replace the
    /// zero-initialized geometric readout with a given projection. A fresh
    /// student's stream is an exact identity by design (the module docs), so
    /// a refinement-depth intervention is invisible to the lens at init; the
    /// certificates install a non-zero readout through here and say so.
    pub(crate) fn set_geom_readout(&mut self, readout: Linear<B>) {
        self.readout = readout;
    }

    /// One per-language training step: next-token CE on the completion
    /// tokens only, plus the router-which-knows auxiliary.
    ///
    /// - `tokens` is `[b, n]` and `mask` is `[b, n]` aligned with it: 1.0
    ///   where the position is a supervised completion target (a
    ///   [`LanguageBatch`] mask). Padding is excluded twice over — by the
    ///   mask and by the `<pad>` target check — mirroring the masked path
    ///   of `crate::lm`'s objective.
    /// - `languages` is the known language of each row (`None` = unknown);
    ///   it supervises the probe router's box distribution on the trunk's
    ///   hidden states — the same hidden states [`Self::route_languages`]
    ///   reads, so the aux trains exactly the readout it is measured by.
    ///   A language the config's `coding_boxes` does not name supervises no
    ///   box, exactly like an unknown language.
    ///   Supervision lands on the completion tokens, where the language
    ///   signal is; the shared prompt would only teach the router to guess.
    ///
    /// This is the coding-language half of the objective; rows whose signal
    /// is a *field* box (`field:pentest`, not a language) go through
    /// [`Self::specialist_step_boxes`], of which this is the thin wrapper.
    ///
    /// The trunk's MoSME balance and z terms join the loss at the same
    /// weights `crate::lm` uses (0.01 and 1.0). The geometric stream trains
    /// jointly through the completion CE; its energy trace is returned as a
    /// diagnostic, not a loss.
    pub fn specialist_step(
        &self,
        tokens: Tensor<B, 2, Int>,
        mask: Tensor<B, 2>,
        languages: &[Option<CodeLanguage>],
        router_aux_weight: f64,
    ) -> anyhow::Result<SpecialistStep<B>> {
        let targets: Vec<Option<BoxTarget>> = languages
            .iter()
            .map(|row| self.config.box_target(*row, None))
            .collect();
        self.specialist_step_boxes(tokens, mask, &targets, router_aux_weight)
    }

    /// [`Self::specialist_step`] with the per-row routing target spelled out
    /// as a [`BoxTarget`]: a coding-language box or a configured field box.
    /// `None` supervises no box, exactly like an unknown language.
    pub fn specialist_step_boxes(
        &self,
        tokens: Tensor<B, 2, Int>,
        mask: Tensor<B, 2>,
        targets: &[Option<BoxTarget>],
        router_aux_weight: f64,
    ) -> anyhow::Result<SpecialistStep<B>> {
        self.specialist_step_boxes_with(
            tokens,
            mask,
            targets,
            router_aux_weight,
            None,
            FastStepOptions::default(),
        )
    }

    /// [`Self::specialist_step_boxes`] with exact FLOP-saving controls:
    /// optional `(start_layer, start_hidden)` prefix (skipping frozen
    /// `embed + layers[0..start_layer]`), token-gather/scatter sparse MoSME
    /// dispatch, skipped unused RefineTrace scalar syncs, frozen no-op
    /// geometric bypass, and cached Lipschitz `eta`.
    pub fn specialist_step_boxes_with(
        &self,
        tokens: Tensor<B, 2, Int>,
        mask: Tensor<B, 2>,
        targets: &[Option<BoxTarget>],
        router_aux_weight: f64,
        prefix: Option<(usize, Tensor<B, 3>)>,
        opts: FastStepOptions,
    ) -> anyhow::Result<SpecialistStep<B>> {
        self.specialist_step_boxes_with_metrics(
            tokens,
            mask,
            targets,
            router_aux_weight,
            StepControls {
                prefix,
                opts,
                collect_metrics: true,
                host_counted: None,
                lengths: None,
            },
        )
    }

    /// [`Self::specialist_step_boxes_with`] with deferred metric collection,
    /// optional host-side `counted` reuse, and optional per-row real `lengths`
    /// for length-bucketed dynamic batches.
    ///
    /// - When `controls.collect_metrics` is `false`, no diagnostic host sync
    ///   runs inside this method (and `argmax`/top-1/traffic ops are skipped;
    ///   `probe.route` is also skipped when `router_aux_weight == 0.0`).
    ///   Diagnostic scalars are returned as `NaN`, and `tokens_counted` is
    ///   `controls.host_counted.unwrap_or(0)`.
    /// - When `controls.collect_metrics` is `true`, all requested diagnostic
    ///   scalars are packed into a single `Tensor::cat(..., 0)` host sync
    ///   instead of up to six separate `.into_scalar()` stalls.
    /// - When `controls.lengths` is `Some(lens)` and any row is shorter than
    ///   the batch width, a `[b, n]` valid-token mask is passed into the trunk
    ///   so [`crate::mosme::HierarchicalGates::balance_loss_rows`] excludes
    ///   right-padding from the routing regularizers.
    pub fn specialist_step_boxes_with_metrics(
        &self,
        tokens: Tensor<B, 2, Int>,
        mask: Tensor<B, 2>,
        targets: &[Option<BoxTarget>],
        router_aux_weight: f64,
        controls: StepControls<'_, B>,
    ) -> anyhow::Result<SpecialistStep<B>> {
        let StepControls {
            prefix,
            opts,
            collect_metrics,
            host_counted,
            lengths,
        } = controls;
        let [b, n] = tokens.dims();
        anyhow::ensure!(n >= 2, "next-token loss needs at least two positions");
        anyhow::ensure!(
            mask.dims() == [b, n],
            "the loss mask must be shaped like the tokens"
        );
        anyhow::ensure!(
            targets.len() == b,
            "targets holds {} rows for a batch of {b}",
            targets.len()
        );
        let device = tokens.device();
        let valid_mask = match lengths {
            None => None,
            Some(lens) => {
                anyhow::ensure!(
                    lens.len() == b,
                    "lengths holds {} rows for a batch of {b}",
                    lens.len()
                );
                anyhow::ensure!(
                    lens.iter().all(|&len| (2..=n).contains(&len)),
                    "every row needs 2..={n} real positions, got {lens:?}"
                );
                if lens.iter().all(|&len| len == n) {
                    None
                } else {
                    let lens_i64: Vec<i64> = lens
                        .iter()
                        .map(|&len| i64::try_from(len).context("row length overflows i64"))
                        .collect::<anyhow::Result<_>>()?;
                    let positions =
                        Tensor::<B, 1, Int>::arange(0..n as i64, &device).reshape([1, n]);
                    let lens_t = Tensor::<B, 1, Int>::from_ints(lens_i64.as_slice(), &device)
                        .reshape([b, 1]);
                    Some(positions.lower(lens_t).float())
                }
            }
        };
        let (start_layer, start_hidden) = match prefix {
            Some((layer, h)) => (layer, Some(h)),
            None => (0, None),
        };
        let (trunk_hidden, balance_loss) = self.trunk.forward_hidden_with_options(
            if start_hidden.is_some() {
                None
            } else {
                Some(tokens.clone())
            },
            start_layer,
            start_hidden,
            valid_mask,
            opts.sparse_dispatch,
        )?;
        let (hidden, _, refine) = self.geometric_pass_with(
            &trunk_hidden,
            GeomPassOptions {
                refine_override: None,
                compute_trace: !opts.skip_refine_trace,
                skip_if_frozen_noop: opts.skip_frozen_noop_geom,
                cached_eta: opts.cached_geom_eta,
            },
        )?;
        let logits = self.trunk.logits_from_hidden(hidden);

        // --- masked completion CE (the masked path of lm::objective) ------
        let flat_logits = logits
            .narrow(1, 0, n - 1)
            .reshape([b * (n - 1), self.config.vocab_size]);
        let next_tokens = tokens.clone().narrow(1, 1, n - 1).reshape([b * (n - 1), 1]);
        let log_probs = log_softmax(flat_logits, 1);
        let nll = -log_probs
            .gather(1, next_tokens.clone())
            .reshape([b * (n - 1)]);
        let pad = Tensor::<B, 1, Int>::full([b * (n - 1)], i64::from(Special::Pad.id()), &device);
        let pad_keep = next_tokens
            .reshape([b * (n - 1)])
            .equal(pad)
            .bool_not()
            .float();
        let completion_keep = mask
            .clone()
            .narrow(1, 1, n - 1)
            .reshape([b * (n - 1)])
            .clamp_min(0.0)
            * pad_keep;
        let counted_raw = completion_keep.clone().sum();
        let ce = (nll * completion_keep).sum() / counted_raw.clone().clamp_min(1.0);

        // --- the router-which-knows auxiliary -----------------------------
        let any_target = targets.iter().any(Option::is_some);
        let need_router = any_target && (collect_metrics || router_aux_weight > 0.0);
        let mut loss = ce.clone();
        let mut router_aux_t: Option<Tensor<B, 1>> = None;
        let mut target_traffic_t: Option<Tensor<B, 1>> = None;
        let mut target_top1_t: Option<Tensor<B, 1>> = None;
        if need_router {
            let cond = Tensor::<B, 2>::zeros([b, self.config.cond_hidden_size], &device);
            let input = self.probe.router_input(&trunk_hidden, &cond);
            let gates = self.probe.route(input);
            let mut target_flat = Vec::with_capacity(b * n);
            let mut has_flat = Vec::with_capacity(b * n);
            for row in targets {
                for _ in 0..n {
                    target_flat.push(row.map_or(0, BoxTarget::box_index) as i64);
                    has_flat.push(if row.is_some() { 1.0f32 } else { 0.0 });
                }
            }
            let target =
                Tensor::<B, 1, Int>::from_ints(target_flat.as_slice(), &device).reshape([b * n, 1]);
            let has = Tensor::<B, 1>::from_floats(has_flat.as_slice(), &device).reshape([b * n]);
            // Supervise where the specialist signal actually is: the
            // completion tokens. The prompt is shared across boxes, so
            // supervising its tokens toward one box would teach the router
            // to guess; padding carries no signal at all.
            let aux_keep = mask.clone().reshape([b * n]).clamp_min(0.0) * has;
            let aux_counted = aux_keep.clone().sum().clamp_min(1.0);
            let box_log_probs = log_softmax(gates.box_logits.clone(), 1);
            let aux_nll = -box_log_probs.gather(1, target.clone()).reshape([b * n]);
            let router_aux = (aux_nll * aux_keep.clone()).sum() / aux_counted.clone();
            if router_aux_weight > 0.0 {
                loss = loss + router_aux.clone().mul_scalar(router_aux_weight as f32);
            }
            if collect_metrics {
                router_aux_t = Some(router_aux.reshape([1]));
                // The readouts the proof reports: soft mass on the true box,
                // and the top-1 agreement, both over the supervised tokens
                // only.
                let true_prob = gates
                    .box_probs
                    .clone()
                    .gather(1, target.clone())
                    .reshape([b * n]);
                target_traffic_t =
                    Some(((true_prob * aux_keep.clone()).sum() / aux_counted.clone()).reshape([1]));
                let top1_hit = gates
                    .box_probs
                    .argmax(1)
                    .reshape([b * n])
                    .equal(target.reshape([b * n]))
                    .float();
                target_top1_t = Some(((top1_hit * aux_keep).sum() / aux_counted).reshape([1]));
            }
        }

        // The trunk's own routing regularizers, at the weights the LM
        // objective uses: the balance term scaled, the z-loss at weight 1.
        let balance_t = balance_loss.as_ref().map(|aux| aux.balance.clone());
        let loss = match balance_loss {
            Some(aux) => loss + aux.balance.mul_scalar(0.01) + aux.z,
            None => loss,
        };

        let mut tokens_counted = host_counted.unwrap_or(0);
        let mut completion_ce = f32::NAN;
        let mut router_aux_value = f32::NAN;
        let mut target_traffic = f32::NAN;
        let mut target_top1 = f32::NAN;
        let mut balance = if balance_t.is_some() {
            f32::NAN
        } else {
            0.0f32
        };

        if collect_metrics {
            let mut scalars: Vec<Tensor<B, 1>> = Vec::with_capacity(6);
            scalars.push(ce.reshape([1]));
            let need_count = host_counted.is_none();
            if need_count {
                scalars.push(counted_raw.reshape([1]));
            }
            let has_aux_metrics =
                router_aux_t.is_some() && target_traffic_t.is_some() && target_top1_t.is_some();
            if let (Some(aux), Some(traffic), Some(top1)) =
                (router_aux_t, target_traffic_t, target_top1_t)
            {
                scalars.push(aux);
                scalars.push(traffic);
                scalars.push(top1);
            }
            let has_balance = balance_t.is_some();
            if let Some(bal) = balance_t {
                scalars.push(bal.reshape([1]));
            }
            let packed: Vec<f32> = Tensor::cat(scalars, 0)
                .into_data()
                .convert::<f32>()
                .iter::<f32>()
                .collect();
            let mut cursor = 0usize;
            completion_ce = *packed
                .get(cursor)
                .ok_or_else(|| anyhow::anyhow!("missing completion_ce in metric sync"))?;
            cursor += 1;
            if need_count {
                let raw_count = *packed
                    .get(cursor)
                    .ok_or_else(|| anyhow::anyhow!("missing tokens_counted in metric sync"))?;
                tokens_counted = raw_count as usize;
                cursor += 1;
            }
            if has_aux_metrics {
                router_aux_value = *packed
                    .get(cursor)
                    .ok_or_else(|| anyhow::anyhow!("missing router_aux in metric sync"))?;
                target_traffic = *packed
                    .get(cursor + 1)
                    .ok_or_else(|| anyhow::anyhow!("missing target_traffic in metric sync"))?;
                target_top1 = *packed
                    .get(cursor + 2)
                    .ok_or_else(|| anyhow::anyhow!("missing target_top1 in metric sync"))?;
                cursor += 3;
            }
            if has_balance {
                balance = *packed
                    .get(cursor)
                    .ok_or_else(|| anyhow::anyhow!("missing balance in metric sync"))?;
            }
        }
        Ok(SpecialistStep {
            loss,
            completion_ce,
            router_aux: router_aux_value,
            target_traffic,
            target_top1,
            balance,
            tokens_counted,
            energy: refine.energy,
        })
    }
}

// ------------------------------------------------- per-language training --
//
// Wave 2: the traces a teacher writes are *text* (one
// `{id, language, prompt, completion, source, ...}` object per JSONL line),
// not logits, so the specialist objective is SFT on the filtered traces —
// next-token cross-entropy on the completion tokens only. Nothing is
// distilled here because there is nothing to distil from: when teacher
// logits do exist, the trunk's own `Distillation` extra
// (`crate::lm::LmExtras::distill`, driven by `dblocks lm train`) is the KL
// path, and it is deliberately not faked in this module.
//
// The second half of the objective is what makes the router *know which
// model to call*: each example's known language supervises the probe
// router's box distribution (`routing_aux_weight` x CE against the one-hot
// language box), so `route_languages` learns to name a token's specialist
// without running any expert. The geometric stream trains jointly through
// the completion CE; its certified energy trace is reported as a
// diagnostic only — no energy objective exists in `crate::geometry` for
// the refinement (the `GeomObjective` variants are answer/diffusion/
// consistency losses of the standalone reasoner), so none is invented.

/// Storage and truncation policy for `LanguageBatch::load_internal`.
#[derive(Debug, Clone, Copy)]
struct BatchStorage {
    pad_to_context: bool,
    truncation: TruncationPolicy,
}

/// How [`LanguageBatch::load_bucketed`] handles traces whose tokenized length
/// (`<bos> + prompt + completion (+ <eos>)`) exceeds `context`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum TruncationPolicy {
    /// Keep truncated traces, but explicitly set `closes_document = false`
    /// whenever truncation cuts off the closing `<eos>` (no silent missing EOS).
    #[default]
    MarkNoEos,
    /// Drop any trace that would be truncated (preserving only complete
    /// documents that fit inside `context`).
    Drop,
}

/// One dynamically padded batch collated from [`LanguageBatch`] rows.
///
/// Single-document dynamic padding pads rows only to the longest unpadded
/// trace in this batch (`width <= batch.context()`), rather than to the full
/// `context`. Multi-trace block-diagonal packing with per-document RoPE
/// position reset is intentionally deferred because
/// `crate::lm::LanguageModel::forward_hidden_with_options`, `crate::vit`,
/// `crate::hybrid`, and `causal_geodesic_context` do not yet accept
/// per-token `position_ids` or a 2D document-isolation attention mask.
#[derive(Debug, Clone, PartialEq)]
pub struct DynamicBatch {
    /// `[batch_size, width]` token ids, row-major, right-padded with `<pad>`.
    pub ids: Vec<i64>,
    /// `[batch_size, width]` completion loss mask, zero on padding.
    pub mask: Vec<f32>,
    /// Exact unpadded length of each row (`2 <= lengths[r] <= width`).
    pub lengths: Vec<usize>,
    /// Source example indices in [`LanguageBatch`], aligned with `lengths`.
    pub indices: Vec<usize>,
    /// Padded sequence width of this batch (`max(lengths)`).
    pub width: usize,
}

impl DynamicBatch {
    /// Number of rows in this batch.
    pub fn batch_size(&self) -> usize {
        self.lengths.len()
    }

    /// Total allocated token slots (`batch_size * width`).
    pub fn total_slots(&self) -> usize {
        self.lengths.len() * self.width
    }

    /// Sum of unpadded real token lengths across all rows.
    pub fn real_tokens(&self) -> usize {
        self.lengths.iter().sum()
    }

    /// Number of right-padding slots in this batch.
    pub fn pad_tokens(&self) -> usize {
        self.total_slots() - self.real_tokens()
    }

    /// Exact supervised (completion, non-`<pad>`) target count computed on the
    /// host, mirroring `specialist_step_boxes_with_metrics`.
    pub fn host_counted(&self) -> usize {
        let pad_id = i64::from(Special::Pad.id());
        let mut count = 0usize;
        for (row, &len) in self.lengths.iter().enumerate() {
            let base = row * self.width;
            for t in 1..len {
                if self.mask[base + t] > 0.0 && self.ids[base + t] != pad_id {
                    count += 1;
                }
            }
        }
        count
    }
}

/// One tokenized trace: `<bos> prompt completion [<eos>]`, truncated at
/// `context`. Unpadded loaders ([`LanguageBatch::load_bucketed`]) leave
/// `tokens` and `mask` at `raw_len` without `resize(context, Pad)`.
#[derive(Debug, Clone, PartialEq)]
struct TokenizedTrace {
    tokens: Vec<u16>,
    mask: Vec<f32>,
    /// Exact unpadded length of this trace (`2 <= raw_len <= context`).
    raw_len: usize,
    /// Explicitly `true` only when the row requested EOS and `<eos>` fit
    /// inside `context` without truncation.
    closes_document: bool,
    /// Whether the full tokenized trace exceeded `context`.
    truncated: bool,
    language: Option<CodeLanguage>,
    /// The raw `"field"` string, when the line carried a non-empty one.
    /// Resolution to a configured field box happens against the training
    /// config ([`StudentConfig::box_target`]), not here: the batch is data,
    /// and which fields have boxes is the model's business.
    field: Option<String>,
    /// 1-based line of the traces file the row came from, so an exposure
    /// ledger can name the exact source row behind a shuffled index.
    line: usize,
}

/// What [`LanguageBatch::load_gated_with`] does beyond the gate. The default
/// is the historical loader, so every existing run reads the same rows.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LoadOptions {
    /// Also run AntiCheat's secret scan over each row's prompt and drop a row
    /// whose prompt holds a credential (class [`PROMPT_SECRETS`]). Prompts
    /// are otherwise not gated: task statements enumerate the very idioms the
    /// pattern rules look for (see [`crate::cheat::CheatGate::inspect`]), but
    /// a credential in a prompt reaches the model's context all the same.
    pub scan_prompt_secrets: bool,
    /// Gate each row with [`crate::cheat::CheatGate::inspect_named`] under
    /// the row's own `language`/`lang` label (aliases included) instead of
    /// [`crate::cheat::CheatGate::inspect`] under the label's scanner
    /// family, which reads every promoted language as `Other`.
    pub route_by_label: bool,
}

/// The drop class of a row whose prompt holds a credential.
pub const PROMPT_SECRETS: &str = "prompt-secrets";

/// A per-language training set loaded from a traces JSONL.
///
/// Two on-disk shapes are read: the trace schema (`prompt` + `completion`,
/// with a `language` key) and the older SFT schema (`instruction` +
/// `response`, with a `lang` key that is often empty). A line whose language
/// this build does not know (`ruby`, a typo, an empty `lang`) is unknown: it
/// can train the trunk in an unfiltered run but cannot supervise a routing
/// box. A known language supervises its box only when the training config's
/// `coding_boxes` names it ([`StudentConfig::box_target`]), so `go` under the
/// default six-box config supervises nothing. Either shape may also carry a
/// `"field"` string (the NINA pair-file contract): it is kept verbatim and
/// supervises a configured field box at training time — or nothing, when
/// the field is unknown, the same rule as an unknown language. The load is
/// deterministic — the example order is a seeded ChaCha shuffle, the same
/// RNG discipline `crate::train` keeps — so two loads of the same file at
/// the same seed agree bit for bit, and a resumed run sees the data the
/// first run saw.
#[derive(Debug, Clone)]
pub struct LanguageBatch {
    examples: Vec<TokenizedTrace>,
    /// The filter the load applied; `None` kept every language.
    filter: Option<CodeLanguage>,
    context: usize,
    path: PathBuf,
    lines_read: usize,
    /// Examples dropped because the prompt alone filled the context, leaving
    /// no supervised completion token.
    skipped_no_target: usize,
    /// Examples dropped by [`TruncationPolicy::Drop`] because the tokenized
    /// record exceeded `context`.
    skipped_truncated: usize,
    /// Kept examples whose closing `<eos>` was cut off by `context`
    /// truncation (explicitly recorded with `closes_document == false`).
    truncated_no_eos: usize,
    /// Whether stored `tokens`/`mask` vectors were padded to `context`.
    /// Legacy `load`/`load_gated`/`load_gated_with` keep `true` because
    /// `crate::nina::eval_model` assumes `tokens(i).len() == context()`;
    /// [`Self::load_bucketed`] sets `false` (zero `resize(context, Pad)`).
    padded_storage: bool,
    /// `(raw language string or "unknown", count)` over every line read,
    /// before filtering — what the "no examples" error reports.
    languages_seen: Vec<(String, usize)>,
    /// What the cheat gate removed, kept on the batch rather than printed and
    /// discarded: a drop count that only existed on the terminal is a count
    /// nobody can check against the file.
    cheat_scan: crate::cheat::ScanSummary,
}

impl LanguageBatch {
    /// Load `path`, keeping only examples in `filter`'s language (`None`
    /// keeps everything, unknown-language lines included), tokenizing
    /// `prompt + completion`, truncating at `context`, and shuffling
    /// deterministically from `shuffle_seed`.
    ///
    /// The gate is the historical one — patterns only, gate version V1,
    /// family routing — and stays so for every existing caller and every
    /// resume of a run that started under it. A new run that wants its
    /// quality profile's gate (Q1: V2, by-label routing, calibrated
    /// mixing) calls [`Self::load_default_for_profile`] instead; see
    /// [`Self::gate_for_profile`].
    ///
    /// Loud by contract: a missing file, a malformed line and an empty
    /// result are all errors naming the path — a specialist trained on the
    /// wrong data is worse than no specialist.
    pub fn load(
        path: &Path,
        filter: Option<CodeLanguage>,
        context: usize,
        shuffle_seed: u64,
    ) -> anyhow::Result<Self> {
        Self::load_gated(
            path,
            filter,
            context,
            shuffle_seed,
            &crate::cheat::CheatGate::patterns_only(),
        )
    }

    /// The gate and load options a quality profile defaults to, with an
    /// explicit gate-version flag winning over the profile.
    ///
    /// With `explicit_gate_version` (`--gate-version`): that version's
    /// patterns-only gate ([`crate::cheat::GateVersion::from_record`]
    /// names the error for a version this build does not know), routed by
    /// each row's own language label — exactly what passing the flag has
    /// always meant.
    ///
    /// Without it: the profile's admission table
    /// ([`crate::defaults::AdmissionDefaults::cheat_gate`] and its
    /// `route_by_label`). Legacy is therefore [`Self::load`]'s gate
    /// exactly (V1, family routing, no mixing pair admitted); Q1 is V2
    /// with by-label routing and the audit-calibrated mixing pairs. The
    /// learned layer is in neither: it needs a model artifact, so a caller
    /// that has one still builds its gate with
    /// [`crate::cheat::CheatGate::with_learned`] and calls
    /// [`Self::load_gated_with`] itself.
    ///
    /// `scan_prompt_secrets` is the caller's own control (the low-memory
    /// trainer's `--scan-prompt-secrets`), carried through unchanged.
    pub fn gate_for_profile(
        profile: crate::defaults::QualityProfile,
        explicit_gate_version: Option<&str>,
        scan_prompt_secrets: bool,
    ) -> anyhow::Result<(crate::cheat::CheatGate, LoadOptions)> {
        let (gate, route_by_label) = match explicit_gate_version {
            Some(name) => (
                crate::cheat::CheatGate::versioned(crate::cheat::GateVersion::from_record(Some(
                    name,
                ))?),
                true,
            ),
            None => {
                let admission = crate::defaults::defaults(profile).admission;
                let gate = admission.cheat_gate();
                let route_by_label = admission.route_by_label;
                (gate, route_by_label)
            }
        };
        Ok((
            gate,
            LoadOptions {
                scan_prompt_secrets,
                route_by_label,
            },
        ))
    }

    /// [`Self::load`] under its quality profile's default gate: Q1 loads
    /// with V2, by-label routing and calibrated mixing; legacy loads
    /// exactly as [`Self::load`] does. The batch records which gate
    /// decided in its [`crate::cheat::ScanSummary::gate_version`], so a
    /// resume that reads the profile back loads the same rows.
    pub fn load_default_for_profile(
        profile: crate::defaults::QualityProfile,
        path: &Path,
        filter: Option<CodeLanguage>,
        context: usize,
        shuffle_seed: u64,
    ) -> anyhow::Result<Self> {
        let (gate, options) = Self::gate_for_profile(profile, None, false)?;
        Self::load_gated_with(path, filter, context, shuffle_seed, &gate, options)
    }

    /// [`Self::load`] under an explicit [`crate::cheat::CheatGate`]: a
    /// calibrated language-mixing profile, the learned layer, or both.
    ///
    /// The gate is not opt-in. Every text training path in this crate reaches
    /// its rows through this function, so gating *here* is what makes the
    /// filter impossible to route around — a caller that forgets to scan gets
    /// the patterns anyway, because there is no path to the tokenizer that
    /// does not pass through them.
    pub fn load_gated(
        path: &Path,
        filter: Option<CodeLanguage>,
        context: usize,
        shuffle_seed: u64,
        gate: &crate::cheat::CheatGate,
    ) -> anyhow::Result<Self> {
        Self::load_gated_with(
            path,
            filter,
            context,
            shuffle_seed,
            gate,
            LoadOptions::default(),
        )
    }

    /// [`Self::load_gated`] with [`LoadOptions`]; the default options are
    /// exactly [`Self::load_gated`].
    ///
    /// Keeps fixed-`context` backing storage for callers such as
    /// `crate::nina::eval_model` that index `tokens(i)` assuming length
    /// `context()`; use [`Self::load_bucketed`] to avoid padding storage
    /// altogether, and [`Self::collate_dynamic`] / [`Self::bucketed_batches`]
    /// to avoid padding waste in forward/backward passes even on batches
    /// loaded here. Truncated records that lose `<eos>` are explicitly
    /// recorded with [`Self::closes_document`] set to `false`.
    pub fn load_gated_with(
        path: &Path,
        filter: Option<CodeLanguage>,
        context: usize,
        shuffle_seed: u64,
        gate: &crate::cheat::CheatGate,
        options: LoadOptions,
    ) -> anyhow::Result<Self> {
        Self::load_internal(
            path,
            filter,
            context,
            shuffle_seed,
            gate,
            options,
            BatchStorage {
                pad_to_context: true,
                truncation: TruncationPolicy::MarkNoEos,
            },
        )
    }

    /// Load traces without unconditional `resize(context, Pad)` storage, ready
    /// for length-bucketed dynamic batching via [`Self::bucketed_batches`] and
    /// [`Self::collate_dynamic`].
    ///
    /// Truncation is never silent: [`TruncationPolicy::Drop`] drops rows
    /// that exceed `context` (counting them in [`Self::skipped_truncated`]),
    /// while [`TruncationPolicy::MarkNoEos`] keeps them with
    /// [`Self::closes_document`] set to `false` and [`Self::is_truncated`] set
    /// to `true` (counting EOS losses in [`Self::truncated_no_eos`]).
    pub fn load_bucketed(
        path: &Path,
        filter: Option<CodeLanguage>,
        context: usize,
        shuffle_seed: u64,
        gate: &crate::cheat::CheatGate,
        options: LoadOptions,
        truncation: TruncationPolicy,
    ) -> anyhow::Result<Self> {
        Self::load_internal(
            path,
            filter,
            context,
            shuffle_seed,
            gate,
            options,
            BatchStorage {
                pad_to_context: false,
                truncation,
            },
        )
    }

    fn load_internal(
        path: &Path,
        filter: Option<CodeLanguage>,
        context: usize,
        shuffle_seed: u64,
        gate: &crate::cheat::CheatGate,
        options: LoadOptions,
        storage: BatchStorage,
    ) -> anyhow::Result<Self> {
        let BatchStorage {
            pad_to_context,
            truncation,
        } = storage;
        anyhow::ensure!(
            context >= 2,
            "context must cover at least 2 positions, got {context}"
        );
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("read traces {}", path.display()))?;
        let tokenizer = ByteTokenizer::new();
        let mut seen: BTreeMap<String, usize> = BTreeMap::new();
        let mut examples = Vec::new();
        let mut lines_read = 0usize;
        let mut skipped_no_target = 0usize;
        let mut skipped_truncated = 0usize;
        let mut truncated_no_eos = 0usize;
        // Named from the first row, so the batch records the gate that
        // decided even when no row survives the language filter.
        let mut cheat_scan = crate::cheat::ScanSummary {
            gate_version: gate.version(),
            ..crate::cheat::ScanSummary::default()
        };
        for (idx, raw) in text.lines().enumerate() {
            let line = raw.trim();
            if line.is_empty() {
                continue;
            }
            lines_read += 1;
            let line_no = idx + 1;
            let value: serde_json::Value = serde_json::from_str(line)
                .with_context(|| format!("{} line {line_no} is not valid JSON", path.display()))?;
            let get = |key: &str| value.get(key).and_then(|v| v.as_str());
            let prompt = get("prompt").or_else(|| get("instruction"));
            let completion = get("completion").or_else(|| get("response"));
            let (Some(prompt), Some(completion)) = (prompt, completion) else {
                anyhow::bail!(
                    "{} line {line_no} has no prompt/completion (or instruction/response) pair",
                    path.display()
                );
            };
            let raw_language = get("language")
                .or_else(|| get("lang"))
                .map(str::trim)
                .filter(|s| !s.is_empty());
            // A language this build does not know (a planned registry entry,
            // a typo, "unknown") supervises no routing box: it is unknown.
            // Whether a *known* language's box is supervised is the config's
            // call (`StudentConfig::box_target`), not the loader's.
            let language = raw_language.and_then(|raw| CodeLanguage::parse(raw).ok());
            // The NINA pair-file contract's optional field key, kept raw;
            // an unknown field supervises nothing, decided at the config.
            let field = get("field")
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);
            // `"eos": false` marks a completion that does not end its
            // document (a chunk cut from the middle of a file): no EOS target
            // is appended. Absent or true is the historical row: EOS closes
            // the completion and is supervised — unless truncation cuts it off,
            // in which case `closes_document` is explicitly set to `false` (or
            // the row is dropped under `TruncationPolicy::Drop`).
            let requested_eos = value
                .get("eos")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(true);
            *seen
                .entry(raw_language.unwrap_or("unknown").to_string())
                .or_default() += 1;
            if let Some(want) = filter {
                if language != Some(want) {
                    continue;
                }
            }

            // The gate reads the completion — the training signal, and the
            // same unit `langdata` filters at build time. The prompt is not
            // scanned: real task statements enumerate the forbidden idioms
            // ("no `todo!()`") and show fenced buggy code, and a scanner
            // reading instructions as code false-positives on every one.
            //
            // Only rows this run will actually train on are gated: a row the
            // language filter excludes never reaches the tokenizer, and
            // scanning it would only inflate the counts with rows whose fate
            // was already decided.
            let snippet_lang = match language {
                Some(lang) => crate::langdata::snippet_language(lang),
                None => crate::cheat::SnippetLanguage::Other,
            };
            let mut offending = if options.route_by_label {
                gate.inspect_named(Some(prompt), completion, raw_language, &mut cheat_scan)
            } else {
                gate.inspect(Some(prompt), completion, snippet_lang, &mut cheat_scan)
            };
            if options.scan_prompt_secrets && !crate::cheat::scan_secrets(prompt).is_clean() {
                offending.push(PROMPT_SECRETS.to_string());
            }
            cheat_scan.observe(&offending);
            if !offending.is_empty() {
                continue;
            }

            let prompt_tokens = tokenizer.encode(prompt);
            let completion_tokens = tokenizer.encode(completion);
            let full_len =
                1 + prompt_tokens.len() + completion_tokens.len() + usize::from(requested_eos);
            let truncated = full_len > context;
            let mut tokens = Vec::with_capacity(full_len.min(context));
            let mut mask = Vec::with_capacity(tokens.capacity());
            tokens.push(Special::Bos.id());
            mask.push(0.0);
            tokens.extend_from_slice(&prompt_tokens);
            mask.extend(std::iter::repeat_n(0.0, prompt_tokens.len()));
            tokens.extend_from_slice(&completion_tokens);
            mask.extend(std::iter::repeat_n(1.0, completion_tokens.len()));
            if requested_eos {
                tokens.push(Special::Eos.id());
                mask.push(1.0);
            }
            tokens.truncate(context);
            mask.truncate(context);
            if !mask.iter().any(|m| *m > 0.0) {
                // The prompt alone filled the context: this example carries
                // no completion signal, so keeping it would teach nothing.
                skipped_no_target += 1;
                continue;
            }
            if truncated && truncation == TruncationPolicy::Drop {
                skipped_truncated += 1;
                continue;
            }
            let closes_document = requested_eos && !truncated;
            if truncated && requested_eos {
                truncated_no_eos += 1;
            }
            let raw_len = tokens.len();
            if pad_to_context {
                tokens.resize(context, Special::Pad.id());
                mask.resize(context, 0.0);
            }
            examples.push(TokenizedTrace {
                tokens,
                mask,
                raw_len,
                closes_document,
                truncated,
                language,
                field,
                line: line_no,
            });
        }
        let languages_seen: Vec<(String, usize)> = seen.into_iter().collect();
        // The gate emptied the file. Naming the gate's own reasons is the
        // point: "no usable examples" would send whoever reads it looking at
        // the tokenizer, when the rows were removed before it ever saw one.
        if cheat_scan.scanned > 0 && cheat_scan.kept == 0 {
            return Err(cheat_scan.refusal(path));
        }
        anyhow::ensure!(
            !examples.is_empty(),
            "{} holds no usable {}examples ({} lines read, {} skipped with no supervised \
             completion token, {} dropped as truncated, {} dropped by the cheat gate; languages seen: {})",
            path.display(),
            filter.map_or(String::new(), |l| format!("'{}' ", l.name())),
            lines_read,
            skipped_no_target,
            skipped_truncated,
            cheat_scan.dropped,
            languages_seen
                .iter()
                .map(|(l, n)| format!("{l}:{n}"))
                .collect::<Vec<_>>()
                .join(", "),
        );
        // The same shuffle the uninterrupted and the resumed run both see:
        // seeded ChaCha, so the order is a pure function of (file, seed).
        let mut rng = ChaCha12Rng::seed_from_u64(shuffle_seed);
        examples.shuffle(&mut rng);
        Ok(Self {
            examples,
            filter,
            context,
            path: path.to_path_buf(),
            lines_read,
            skipped_no_target,
            skipped_truncated,
            truncated_no_eos,
            padded_storage: pad_to_context,
            languages_seen,
            cheat_scan,
        })
    }

    /// What the cheat gate removed from this batch, and why. `None` never:
    /// [`Self::load`] always runs the patterns, so a batch always has a
    /// summary — it is the *count* that can be zero, and a zero count on a
    /// summary that exists is the claim "nothing was removed", which is what
    /// makes the absence of a drop visible rather than assumed.
    pub fn cheat_scan(&self) -> &crate::cheat::ScanSummary {
        &self.cheat_scan
    }

    pub fn len(&self) -> usize {
        self.examples.len()
    }

    pub fn is_empty(&self) -> bool {
        self.examples.is_empty()
    }

    /// The sequence length every example is padded/truncated to.
    pub fn context(&self) -> usize {
        self.context
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The filter the load applied (`None` = every language kept).
    pub fn filter(&self) -> Option<CodeLanguage> {
        self.filter
    }

    pub fn lines_read(&self) -> usize {
        self.lines_read
    }

    pub fn skipped_no_target(&self) -> usize {
        self.skipped_no_target
    }

    /// Examples dropped by [`TruncationPolicy::Drop`] because they exceeded `context`.
    pub fn skipped_truncated(&self) -> usize {
        self.skipped_truncated
    }

    /// Kept examples whose closing `<eos>` was cut off by truncation.
    pub fn truncated_no_eos(&self) -> usize {
        self.truncated_no_eos
    }

    /// Whether backing token/mask vectors were padded to `context`.
    pub fn is_padded_storage(&self) -> bool {
        self.padded_storage
    }

    /// Exact unpadded length of example `idx` (`2 <= raw_len <= context`).
    pub fn raw_len(&self, idx: usize) -> usize {
        self.examples[idx].raw_len
    }

    /// Whether example `idx` actually ends with a supervised closing `<eos>`.
    pub fn closes_document(&self, idx: usize) -> bool {
        self.examples[idx].closes_document
    }

    /// Whether example `idx` exceeded `context` and was truncated.
    pub fn is_truncated(&self, idx: usize) -> bool {
        self.examples[idx].truncated
    }

    /// Unpadded token ids of example `idx` (`raw_len(idx)` long).
    pub fn tokens_unpadded(&self, idx: usize) -> &[u16] {
        let trace = &self.examples[idx];
        &trace.tokens[..trace.raw_len]
    }

    /// Unpadded loss mask of example `idx` (`raw_len(idx)` long).
    pub fn mask_unpadded(&self, idx: usize) -> &[f32] {
        let trace = &self.examples[idx];
        &trace.mask[..trace.raw_len]
    }

    /// Collate `indices` into a single-document [`DynamicBatch`] padded only
    /// to the longest unpadded trace among `indices` (not `self.context`).
    pub fn collate_dynamic(&self, indices: &[usize]) -> anyhow::Result<DynamicBatch> {
        anyhow::ensure!(!indices.is_empty(), "cannot collate an empty batch");
        let mut lengths = Vec::with_capacity(indices.len());
        let mut width = 0usize;
        for &idx in indices {
            let trace = self.examples.get(idx).ok_or_else(|| {
                anyhow::anyhow!(
                    "batch index {idx} is out of bounds for {} examples",
                    self.examples.len()
                )
            })?;
            anyhow::ensure!(
                trace.raw_len >= 2,
                "trace {idx} has raw_len {} (< 2)",
                trace.raw_len
            );
            lengths.push(trace.raw_len);
            width = width.max(trace.raw_len);
        }
        let pad_id = i64::from(Special::Pad.id());
        let mut ids = Vec::with_capacity(indices.len() * width);
        let mut mask = Vec::with_capacity(indices.len() * width);
        for (&idx, &len) in indices.iter().zip(&lengths) {
            let trace = &self.examples[idx];
            ids.extend(trace.tokens[..len].iter().copied().map(i64::from));
            ids.extend(std::iter::repeat_n(pad_id, width - len));
            mask.extend_from_slice(&trace.mask[..len]);
            mask.extend(std::iter::repeat_n(0.0f32, width - len));
        }
        Ok(DynamicBatch {
            ids,
            mask,
            lengths,
            indices: indices.to_vec(),
            width,
        })
    }

    /// Group `indices` into length-bucketed [`DynamicBatch`]es by sorting each
    /// megabatch of `batch_size * mega_batch_mult.max(1)` rows stably by
    /// `raw_len` before splitting into `batch_size` batches.
    pub fn bucketed_batches(
        &self,
        indices: &[usize],
        batch_size: usize,
        mega_batch_mult: usize,
    ) -> anyhow::Result<Vec<DynamicBatch>> {
        anyhow::ensure!(batch_size > 0, "batch_size must be positive");
        let mega = batch_size
            .saturating_mul(mega_batch_mult.max(1))
            .max(batch_size);
        let mut out = Vec::with_capacity(indices.len().div_ceil(batch_size));
        for chunk in indices.chunks(mega) {
            let mut ranked: Vec<(usize, usize, usize)> = Vec::with_capacity(chunk.len());
            for (pos, &idx) in chunk.iter().enumerate() {
                let trace = self.examples.get(idx).ok_or_else(|| {
                    anyhow::anyhow!(
                        "batch index {idx} is out of bounds for {} examples",
                        self.examples.len()
                    )
                })?;
                ranked.push((trace.raw_len, pos, idx));
            }
            ranked.sort_unstable_by_key(|&(len, pos, _)| (len, pos));
            for batch in ranked.chunks(batch_size) {
                let batch_indices: Vec<usize> = batch.iter().map(|&(_, _, idx)| idx).collect();
                out.push(self.collate_dynamic(&batch_indices)?);
            }
        }
        Ok(out)
    }

    /// `(raw language string or "unknown", count)` over the lines read.
    pub fn languages_seen(&self) -> &[(String, usize)] {
        &self.languages_seen
    }

    /// Token ids of example `idx`, `context` long.
    pub fn tokens(&self, idx: usize) -> &[u16] {
        &self.examples[idx].tokens
    }

    /// Loss mask of example `idx`: 1.0 where the position is a supervised
    /// completion target, aligned with [`Self::tokens`].
    pub fn mask(&self, idx: usize) -> &[f32] {
        &self.examples[idx].mask
    }

    /// The example's language; `None` when the trace named no shipped box.
    pub fn language_of(&self, idx: usize) -> Option<CodeLanguage> {
        self.examples[idx].language
    }

    /// The example's raw `"field"` string; `None` when the line carried
    /// none. Whether the field supervises a box is decided against the
    /// training config ([`StudentConfig::box_target`]).
    pub fn field_of(&self, idx: usize) -> Option<&str> {
        self.examples[idx].field.as_deref()
    }

    /// The 1-based line of the traces file example `idx` was read from
    /// (blank lines count, as in the loader's error messages). The shuffle
    /// moves rows, not lines, so this is what ties a sampled index back to
    /// the bytes it trained on.
    pub fn line_of(&self, idx: usize) -> usize {
        self.examples[idx].line
    }

    /// What a run trained on, hashed once, for the training state.
    pub fn identity(&self) -> anyhow::Result<DatasetIdentity> {
        DatasetIdentity::of_path(
            &self.path,
            format!(
                "language traces {} (filter {})",
                self.path.display(),
                self.filter
                    .map_or("none".to_string(), |l| l.name().to_string())
            ),
        )
    }
}

/// Internal fast-path options for [`GeometricStudent::geometric_pass_with`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct GeomPassOptions {
    pub(crate) refine_override: Option<usize>,
    pub(crate) compute_trace: bool,
    pub(crate) skip_if_frozen_noop: bool,
    pub(crate) cached_eta: Option<f32>,
}

/// Deferred metric, host token-count, prefix, and dynamic-length controls for
/// [`GeometricStudent::specialist_step_boxes_with_metrics`].
#[derive(Debug)]
pub struct StepControls<'a, B: Backend> {
    /// Optional precomputed frozen `(start_layer, start_hidden)` prefix.
    pub prefix: Option<(usize, Tensor<B, 3>)>,
    /// Exact FLOP-saving controls (sparse dispatch, refine trace, noop geom, eta).
    pub opts: FastStepOptions,
    /// When `true`, pack all diagnostic scalars into one `Tensor::cat` sync;
    /// when `false`, skip diagnostic syncs (`argmax`/top-1/traffic, and
    /// `probe.route` when `router_aux_weight == 0.0`).
    pub collect_metrics: bool,
    /// Optional host-computed supervised target count to reuse without syncing.
    pub host_counted: Option<usize>,
    /// Optional unpadded row lengths `[b]`; when any row is shorter than the
    /// batch width, forwards a `[b, n]` valid mask to MoSME routing.
    pub lengths: Option<&'a [usize]>,
}

/// Exact FLOP-saving controls for [`GeometricStudent::specialist_step_boxes_with`]
/// and [`GeometricStudent::specialist_step_rows_with`].
#[derive(Debug, Clone, Copy, Default)]
pub struct FastStepOptions {
    /// Gather only routed tokens per active expert in hierarchical MoSME layers.
    pub sparse_dispatch: bool,
    /// Skip per-step `energy_value`/`displacement` host scalar syncs inside
    /// `geometric_pass` when callers do not inspect `SpecialistStep::energy`.
    pub skip_refine_trace: bool,
    /// Bypass the geometric stream completely when `readout` is identically
    /// zero and frozen (`!require_grad`) — an exact 0.0 identity for both
    /// forward and backward.
    pub skip_frozen_noop_geom: bool,
    /// Reuse a precomputed Lipschitz relaxation step size when the metric field
    /// is frozen, skipping 24 power iterations per step.
    pub cached_geom_eta: Option<f32>,
}

/// What one [`GeometricStudent::specialist_step`] measured.
#[derive(Debug)]
pub struct SpecialistStep<B: Backend> {
    /// The backward root: masked completion CE, plus the trunk's MoSME
    /// balance (0.01) and z (1.0) terms exactly as `crate::lm`'s objective
    /// adds them, plus `router_aux_weight` x the routing auxiliary.
    pub loss: Tensor<B, 1>,
    /// Masked next-token CE on completion tokens only.
    pub completion_ce: f32,
    /// The routing auxiliary before its weight (CE of the probe's box
    /// softmax against the known box — a language's or a field's); NaN when
    /// no example in the batch carried a target, which is how "the aux is
    /// off" is spelled.
    pub router_aux: f32,
    /// Mean probe box probability on the true box over the supervised
    /// tokens; NaN alongside `router_aux`.
    pub target_traffic: f32,
    /// Fraction of the supervised tokens whose top-1 box *is* the true
    /// box — the router-which-knows readout (chance is 1 over the box
    /// count: 1/6 without field boxes).
    pub target_top1: f32,
    /// The trunk's MoSME balance loss, inside `loss` at weight 0.01.
    pub balance: f32,
    /// Supervised (completion, non-pad) target tokens in the batch.
    pub tokens_counted: usize,
    /// The geometric stream's certified energy trace — a diagnostic of the
    /// descent the refinement certified, not a term of the loss.
    pub energy: Vec<f32>,
}

/// Configuration for [`train_language_specialist`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpecialistTrainConfig {
    pub steps: usize,
    pub batch_size: usize,
    pub lr: f64,
    #[serde(default = "default_weight_decay")]
    pub weight_decay: f64,
    /// Rescale the gradient above this global norm; 0.0 disables exactly.
    #[serde(default)]
    pub clip_norm: f32,
    /// Weight on the router-which-knows auxiliary (the known language's CE
    /// against the probe's box distribution). 0.0 disables it exactly.
    #[serde(default = "default_router_aux_weight")]
    pub router_aux_weight: f64,
    pub seed: u64,
    /// Print every this many steps; 0 is quiet.
    pub log_every: usize,
    /// Where checkpoints (model + training state) go; `None` for nowhere.
    #[serde(default)]
    pub out_dir: Option<PathBuf>,
    /// Also checkpoint every this many steps (0 = only at the end).
    #[serde(default)]
    pub checkpoint_every: usize,
    /// A model file from an earlier run; its training state is restored and
    /// verified, so the continuation is exact.
    #[serde(default)]
    pub resume: Option<PathBuf>,
    /// Which specialist this run trains (`None` = unfiltered or
    /// unknown-language data). Recorded in the training state, so a resumed
    /// run cannot silently continue as a different specialist.
    #[serde(default)]
    pub language: Option<CodeLanguage>,
    /// Micro-batch size for gradient accumulation: each optimizer step draws
    /// `batch_size` examples as always, but runs them as
    /// `batch_size / micro_batch` sequential forward/backward passes and sums
    /// the gradients, so peak activation memory is one micro-batch's. Each
    /// micro-batch's loss is scaled by its share of the batch's supervised
    /// completion tokens, which makes the completion-CE gradient exactly the
    /// full batch's; the router auxiliary and the trunk's balance/z terms
    /// (per-micro-batch means) are weighted by the same share rather than
    /// flat-averaged — an approximation of the full-batch objective,
    /// documented here because it is one. 0 (the default) means
    /// `micro_batch == batch_size`: the direct single-pass path, bit-stable
    /// for every run written before this field existed.
    #[serde(default)]
    pub micro_batch: usize,
}

fn default_weight_decay() -> f64 {
    0.01
}

fn default_router_aux_weight() -> f64 {
    0.1
}

impl Default for SpecialistTrainConfig {
    fn default() -> Self {
        Self {
            steps: 100,
            batch_size: 8,
            lr: 3e-4,
            weight_decay: default_weight_decay(),
            clip_norm: 0.0,
            router_aux_weight: default_router_aux_weight(),
            seed: 42,
            log_every: 10,
            out_dir: None,
            checkpoint_every: 0,
            resume: None,
            language: None,
            micro_batch: 0,
        }
    }
}

/// What a specialist run did.
#[derive(Debug, Clone)]
pub struct SpecialistTrainReport {
    pub steps_taken: usize,
    /// Steps discarded for a non-finite loss.
    pub steps_skipped: usize,
    /// Optimizer steps whose gradient was rescaled by `clip_norm`.
    pub steps_clipped: usize,
    pub first_loss: f32,
    pub last_loss: f32,
    pub mean_loss: f32,
    /// Masked completion CE at the first and last step taken.
    pub first_ce: f32,
    pub last_ce: f32,
    /// Routing auxiliary at the first and last step (NaN when off).
    pub first_router_aux: f32,
    pub last_router_aux: f32,
    /// Mean probe box probability on the true box, first and last step.
    pub first_target_traffic: f32,
    pub last_target_traffic: f32,
    /// Router-which-knows: fraction of supervised tokens whose top-1 box is
    /// the true box, at the first and last step. Chance is 1 over the box
    /// count (1/6 without field boxes).
    pub first_target_top1: f32,
    pub last_target_top1: f32,
    pub tokens_seen: usize,
    pub elapsed_secs: f64,
    /// The final checkpoint, when `out_dir` was set.
    pub checkpoint: Option<PathBuf>,
    /// The step a resumed run continued from; 0 for a fresh run.
    pub resumed_from_step: usize,
    /// Every periodic checkpoint written, as `(steps completed, model path)`.
    pub periodic_checkpoints: Vec<(usize, PathBuf)>,
}

/// Host-side specialist trainer state saved beside the model.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct StudentExtras {
    steps_taken: usize,
    steps_skipped: usize,
    steps_clipped: usize,
    first_loss: f32,
    first_ce: f32,
    first_router_aux: Option<f32>,
    first_target_traffic: Option<f32>,
    first_target_top1: Option<f32>,
    tokens_seen: usize,
    loss_sum: f64,
    elapsed_secs: f64,
}

/// Train the student on a [`LanguageBatch`]: masked completion CE plus the
/// router-which-knows auxiliary, jointly over the trunk, the geometric
/// stream and the probe router.
///
/// The RNG discipline is `crate::train`'s: the host ChaCha (serialized into
/// every checkpoint) draws the batch, and the device stream is reseeded
/// from `(seed, step)` at the top of every step, so a resumed run is
/// bit-identical to the uninterrupted one.
pub fn train_language_specialist<B: burn::tensor::backend::AutodiffBackend<FloatElem = f32>>(
    model: GeometricStudent<B>,
    data: &LanguageBatch,
    config: &SpecialistTrainConfig,
    device: &B::Device,
) -> anyhow::Result<(GeometricStudent<B>, SpecialistTrainReport)> {
    train_language_specialist_controlled(model, data, config, device, &|| Ok(()))
}

/// Train with a host-owned revocation and deadline check between steps.
pub(crate) fn train_language_specialist_controlled<
    B: burn::tensor::backend::AutodiffBackend<FloatElem = f32>,
>(
    mut model: GeometricStudent<B>,
    data: &LanguageBatch,
    config: &SpecialistTrainConfig,
    device: &B::Device,
    check_running: &dyn Fn() -> anyhow::Result<()>,
) -> anyhow::Result<(GeometricStudent<B>, SpecialistTrainReport)> {
    check_running()?;
    anyhow::ensure!(config.steps > 0, "steps must be positive");
    anyhow::ensure!(config.batch_size > 0, "batch_size must be positive");
    let micro_batch = if config.micro_batch == 0 {
        config.batch_size
    } else {
        config.micro_batch
    };
    anyhow::ensure!(
        config.batch_size.is_multiple_of(micro_batch),
        "micro_batch ({micro_batch}) must divide batch_size ({}) evenly",
        config.batch_size
    );
    anyhow::ensure!(!data.is_empty(), "the language batch holds no examples");
    anyhow::ensure!(
        data.context() >= 2,
        "a context of {} has no target position",
        data.context()
    );
    let dataset_identity = data.identity()?;
    let mut optim = AdamWConfig::new()
        .with_weight_decay(config.weight_decay as f32)
        .init();
    let mut rng = ChaCha12Rng::seed_from_u64(config.seed);

    // The training state records the shape of the run — which specialist,
    // which architecture, which context — so a resume cannot silently
    // continue as something else.
    let mut config_json =
        serde_json::to_value(config).context("serialize specialist training config")?;
    config_json["student_config"] =
        serde_json::to_value(model.config()).context("serialize student config")?;
    config_json["trace_context"] =
        serde_json::to_value(data.context()).context("serialize trace context")?;

    let mut restored: Option<TrainState> = None;
    if let Some(path) = &config.resume {
        let state = TrainState::for_model(path)?.ok_or_else(|| {
            anyhow::anyhow!(
                "{} has no training state beside it; a student resume restores the optimizer \
                 and RNG from that state, so start a fresh run instead",
                path.display()
            )
        })?;
        let dir = TrainState::dir_for(path);
        anyhow::ensure!(
            state.kind == "student",
            "{} holds `{}` training state, not a student run",
            dir.display(),
            state.kind
        );
        anyhow::ensure!(
            state.optimizer.is_some(),
            "student resume requires optimizer state in {}; start a fresh run to change the optimizer",
            dir.display()
        );
        state.verify_files(&dir)?;
        anyhow::ensure!(
            checkpoint::same_datasets(&state.datasets, std::slice::from_ref(&dataset_identity)),
            "refusing to resume: the checkpoint was trained on [{}], this run opened [{}]",
            checkpoint::describe_datasets(&state.datasets),
            checkpoint::describe_datasets(std::slice::from_ref(&dataset_identity))
        );
        for key in ["language", "student_config", "trace_context"] {
            anyhow::ensure!(
                state.config.get(key) == config_json.get(key),
                "refusing to resume: {key} differs between the checkpoint and this run"
            );
        }
        let differences = state.config_differences(&config_json);
        if !differences.is_empty() {
            println!(
                "warning: resuming with a different configuration in {}",
                differences.join(", ")
            );
        }
        println!(
            "resumed from {} at step {} (training state verified)",
            path.display(),
            state.step
        );
        model = checkpoint::load::<B, _>(model, path, device)?;
        restored = Some(state);
    }

    let started = std::time::Instant::now();
    let mut report = SpecialistTrainReport {
        steps_taken: 0,
        steps_skipped: 0,
        steps_clipped: 0,
        first_loss: f32::NAN,
        last_loss: f32::NAN,
        mean_loss: 0.0,
        first_ce: f32::NAN,
        last_ce: f32::NAN,
        first_router_aux: f32::NAN,
        last_router_aux: f32::NAN,
        first_target_traffic: f32::NAN,
        last_target_traffic: f32::NAN,
        first_target_top1: f32::NAN,
        last_target_top1: f32::NAN,
        tokens_seen: 0,
        elapsed_secs: 0.0,
        checkpoint: None,
        resumed_from_step: 0,
        periodic_checkpoints: Vec::new(),
    };
    let mut loss_sum = 0.0f64;
    let mut elapsed_before = 0.0f64;
    let mut start_step = 0usize;
    if let Some(state) = &restored {
        let dir = TrainState::dir_for(config.resume.as_ref().ok_or_else(|| {
            anyhow::anyhow!("a training state was restored without a resume path")
        })?);
        if let Some(file) = &state.optimizer {
            let record = checkpoint::load_record::<B, _>(&dir, file, device)?;
            optim = optim.load_record(record);
        }
        let extras: StudentExtras =
            serde_json::from_value(state.extras.clone()).context("parse student training state")?;
        report.steps_taken = extras.steps_taken;
        report.steps_skipped = extras.steps_skipped;
        report.steps_clipped = extras.steps_clipped;
        report.first_loss = extras.first_loss;
        report.first_ce = extras.first_ce;
        report.first_router_aux = extras.first_router_aux.unwrap_or(f32::NAN);
        report.first_target_traffic = extras.first_target_traffic.unwrap_or(f32::NAN);
        report.first_target_top1 = extras.first_target_top1.unwrap_or(f32::NAN);
        report.tokens_seen = extras.tokens_seen;
        loss_sum = extras.loss_sum;
        elapsed_before = extras.elapsed_secs;
        rng = serde_json::from_value(state.host_rng.clone()).context("restore host RNG")?;
        start_step = state.step;
        report.resumed_from_step = start_step;
    }
    anyhow::ensure!(
        start_step < config.steps,
        "the checkpoint is already at step {start_step}; ask for more with --steps"
    );

    let save_state = |step: usize,
                      model: &GeometricStudent<B>,
                      optim: &burn_optim::adaptor::OptimizerAdaptor<
        burn_optim::AdamW,
        GeometricStudent<B>,
        B,
    >,
                      rng: &ChaCha12Rng,
                      report: &SpecialistTrainReport,
                      loss_sum: f64,
                      elapsed: f64|
     -> anyhow::Result<Option<PathBuf>> {
        let Some(dir) = &config.out_dir else {
            return Ok(None);
        };
        checkpoint::save_training_checkpoint(model, dir, "student", |model_file, state_dir| {
            let optimizer = Some(checkpoint::save_record::<B, _>(
                optim.to_record(),
                state_dir,
                "optimizer",
            )?);
            let extras = StudentExtras {
                steps_taken: report.steps_taken,
                steps_skipped: report.steps_skipped,
                steps_clipped: report.steps_clipped,
                first_loss: report.first_loss,
                first_ce: report.first_ce,
                first_router_aux: report
                    .first_router_aux
                    .is_finite()
                    .then_some(report.first_router_aux),
                first_target_traffic: report
                    .first_target_traffic
                    .is_finite()
                    .then_some(report.first_target_traffic),
                first_target_top1: report
                    .first_target_top1
                    .is_finite()
                    .then_some(report.first_target_top1),
                tokens_seen: report.tokens_seen,
                loss_sum,
                elapsed_secs: elapsed,
            };
            Ok(TrainState {
                format_version: checkpoint::STATE_FORMAT_VERSION,
                kind: "student".into(),
                step,
                seed: config.seed,
                host_rng: serde_json::to_value(rng).context("serialize host RNG")?,
                config: config_json.clone(),
                build: checkpoint::BuildInfo::current(),
                datasets: vec![dataset_identity.clone()],
                model: model_file,
                optimizer,
                ema: None,
                head: None,
                head_optimizer: None,
                extras: serde_json::to_value(&extras)
                    .context("serialize student training extras")?,
                saved_unix_secs: checkpoint::unix_now(),
            })
        })
        .map(Some)
    };

    let trainable = TrainableSet::all();
    for step in start_step..config.steps {
        check_running()?;
        // The device stream is a pure function of (seed, step): see
        // `crate::train::step_seed`.
        <B as burn::tensor::backend::Backend>::seed(
            device,
            crate::train::step_seed(config.seed, step),
        );
        let mut indices = Vec::with_capacity(config.batch_size);
        for _ in 0..config.batch_size {
            // With-replacement draws, exactly as CorpusMix samples windows:
            // stateless in everything but the serialized host RNG, which is
            // what makes the resumed run draw what the uninterrupted one did.
            indices.push(rng.random_range(0..data.len()));
        }
        let collect_metrics = report.steps_taken == 0
            || step + 1 == config.steps
            || (config.log_every > 0 && step % config.log_every == 0);
        // The per-step observables the report and the log line read. With one
        // micro-batch these are the step's own numbers; with several they are
        // the token-share-weighted means over the micro-batches that ran.
        struct StepObs {
            loss: f32,
            ce: f32,
            router_aux: f32,
            target_traffic: f32,
            target_top1: f32,
            balance: f32,
            tokens_counted: usize,
            energy: Vec<f32>,
        }

        let (loss_value, obs, grads) = if micro_batch == config.batch_size {
            let batch = data.collate_dynamic(&indices)?;
            let targets: Vec<Option<BoxTarget>> = batch
                .indices
                .iter()
                .map(|&idx| {
                    model
                        .config()
                        .box_target(data.language_of(idx), data.field_of(idx))
                })
                .collect();
            let host_counted = batch.host_counted();
            let tokens = Tensor::<B, 1, Int>::from_ints(batch.ids.as_slice(), device)
                .reshape([config.batch_size, batch.width]);
            let mask = Tensor::<B, 1>::from_floats(batch.mask.as_slice(), device)
                .reshape([config.batch_size, batch.width]);
            let out = model.specialist_step_boxes_with_metrics(
                tokens,
                mask,
                &targets,
                config.router_aux_weight,
                StepControls {
                    prefix: None,
                    opts: FastStepOptions::default(),
                    collect_metrics,
                    host_counted: Some(host_counted),
                    lengths: Some(&batch.lengths),
                },
            )?;
            let loss_value: f32 = out.loss.clone().into_scalar();
            let grads = if out.tokens_counted > 0 && loss_value.is_finite() {
                Some(trainable.gradients::<B, _>(&mut out.loss.backward(), &model))
            } else {
                None
            };
            let obs = StepObs {
                loss: loss_value,
                ce: out.completion_ce,
                router_aux: out.router_aux,
                target_traffic: out.target_traffic,
                target_top1: out.target_top1,
                balance: out.balance,
                tokens_counted: out.tokens_counted,
                energy: out.energy,
            };
            (loss_value, obs, grads)
        } else {
            // Gradient accumulation: sort the drawn rows by unpadded length so
            // each micro-batch pads only to its own longest row, then run k
            // sequential micro-batch forward/backwards. Each micro-batch's loss
            // is scaled by its share of the batch's supervised completion
            // tokens — counted host-side and passed straight into
            // `specialist_step_boxes_with_metrics` (no extra device sync) — so
            // the CE gradient is exactly the full batch's. A micro-batch with
            // no supervised target or a non-finite loss is discarded, not
            // folded — the same policy as the direct path, one level down.
            let k = config.batch_size / micro_batch;
            let micros = data.bucketed_batches(&indices, micro_batch, k)?;
            let counted: Vec<usize> = micros.iter().map(DynamicBatch::host_counted).collect();
            let total_counted: usize = counted.iter().sum();
            let mut accumulator = crate::schedule::GradientAccumulator::new(k);
            let mut summed: Option<burn_optim::GradientsParams> = None;
            let mut obs = StepObs {
                loss: 0.0,
                ce: 0.0,
                router_aux: 0.0,
                target_traffic: 0.0,
                target_top1: 0.0,
                balance: 0.0,
                tokens_counted: total_counted,
                energy: Vec::new(),
            };
            let mut aux_weight = 0.0f32; // share of the batch whose aux was on
            let mut skipped_micros = 0usize;
            for (m, micro) in micros.iter().enumerate() {
                let targets: Vec<Option<BoxTarget>> = micro
                    .indices
                    .iter()
                    .map(|&idx| {
                        model
                            .config()
                            .box_target(data.language_of(idx), data.field_of(idx))
                    })
                    .collect();
                let tokens = Tensor::<B, 1, Int>::from_ints(micro.ids.as_slice(), device)
                    .reshape([micro_batch, micro.width]);
                let mask = Tensor::<B, 1>::from_floats(micro.mask.as_slice(), device)
                    .reshape([micro_batch, micro.width]);
                let out = model.specialist_step_boxes_with_metrics(
                    tokens,
                    mask,
                    &targets,
                    config.router_aux_weight,
                    StepControls {
                        prefix: None,
                        opts: FastStepOptions::default(),
                        collect_metrics,
                        host_counted: Some(counted[m]),
                        lengths: Some(&micro.lengths),
                    },
                )?;
                let micro_loss: f32 = out.loss.clone().into_scalar();
                if out.tokens_counted == 0 || !micro_loss.is_finite() {
                    // A skip still advances the cycle, and on the k-th
                    // micro-batch it is the call that completes it: its
                    // `Ready` carries the gradients the earlier micro-batches
                    // folded. Ignoring it discarded the whole step whenever
                    // the *last* micro-batch was the bad one.
                    if let crate::schedule::Cycle::Ready(g) = accumulator.skip() {
                        summed = g;
                    }
                    skipped_micros += 1;
                    continue;
                }
                let w = out.tokens_counted as f32 / total_counted.max(1) as f32;
                obs.loss += w * micro_loss;
                if collect_metrics {
                    obs.ce += w * out.completion_ce;
                    obs.balance += w * out.balance;
                    if out.router_aux.is_finite() {
                        obs.router_aux += w * out.router_aux;
                        obs.target_traffic += w * out.target_traffic;
                        obs.target_top1 += w * out.target_top1;
                        aux_weight += w;
                    }
                }
                obs.energy = out.energy;
                let scaled = out.loss.mul_scalar(f64::from(w));
                let grads = trainable.gradients::<B, _>(&mut scaled.backward(), &model);
                if let crate::schedule::Cycle::Ready(g) = accumulator.fold(grads, &model) {
                    // The cycle completes on the k-th fold; earlier folds
                    // return Filling. None means every micro-batch in the
                    // cycle was discarded.
                    summed = g;
                }
            }
            if collect_metrics {
                if aux_weight > 0.0 {
                    obs.router_aux /= aux_weight;
                    obs.target_traffic /= aux_weight;
                    obs.target_top1 /= aux_weight;
                } else {
                    obs.router_aux = f32::NAN;
                    obs.target_traffic = f32::NAN;
                    obs.target_top1 = f32::NAN;
                }
            } else {
                obs.ce = f32::NAN;
                obs.balance = f32::NAN;
                obs.router_aux = f32::NAN;
                obs.target_traffic = f32::NAN;
                obs.target_top1 = f32::NAN;
            }
            if skipped_micros > 0 {
                println!("step {step}: {skipped_micros}/{k} micro-batches discarded");
            }
            (obs.loss, obs, summed)
        };
        let Some(mut grads) = grads else {
            report.steps_skipped += 1;
            if obs.tokens_counted == 0 {
                println!("step {step}: batch has no supervised target, step discarded");
            } else {
                // The same policy as the other loops: a pathological step is
                // discarded, not clipped into something that looks fine.
                println!("step {step}: non-finite loss {loss_value}, step discarded");
            }
            continue;
        };
        if config.clip_norm > 0.0 {
            let total_norm = crate::quality::global_grad_norm(&model, &grads);
            if total_norm > config.clip_norm {
                crate::schedule::clip_gradients(&mut grads, &model, total_norm, config.clip_norm);
                report.steps_clipped += 1;
            }
        }
        model = optim.step(config.lr, model, grads);

        if report.steps_taken == 0 {
            report.first_loss = loss_value;
            report.first_ce = obs.ce;
            report.first_router_aux = obs.router_aux;
            report.first_target_traffic = obs.target_traffic;
            report.first_target_top1 = obs.target_top1;
        }
        report.last_loss = loss_value;
        if collect_metrics {
            report.last_ce = obs.ce;
            report.last_router_aux = obs.router_aux;
            report.last_target_traffic = obs.target_traffic;
            report.last_target_top1 = obs.target_top1;
        }
        report.steps_taken += 1;
        report.tokens_seen += obs.tokens_counted;
        loss_sum += f64::from(loss_value);

        if config.log_every > 0 && (step % config.log_every == 0 || step + 1 == config.steps) {
            let mut line = format!(
                "step {step}: loss {:.4} ce {:.4} balance {:.4}",
                loss_value, obs.ce, obs.balance
            );
            if obs.router_aux.is_finite() {
                line.push_str(&format!(
                    " | router aux {:.4} p(lang) {:.3} top1 {:.3}",
                    obs.router_aux, obs.target_traffic, obs.target_top1
                ));
            }
            if let (Some(first), Some(last)) = (obs.energy.first(), obs.energy.last()) {
                line.push_str(&format!(" | energy {first:.4}->{last:.4}"));
            }
            println!("{line}");
        }

        if config.checkpoint_every > 0
            && (step + 1) % config.checkpoint_every == 0
            && step + 1 < config.steps
        {
            check_running()?;
            let elapsed = elapsed_before + started.elapsed().as_secs_f64();
            if let Some(path) =
                save_state(step + 1, &model, &optim, &rng, &report, loss_sum, elapsed)?
            {
                println!("step {step}: checkpoint {}", path.display());
                report.periodic_checkpoints.push((step + 1, path));
            }
        }
    }

    anyhow::ensure!(
        report.steps_taken > 0,
        "every step produced a non-finite loss"
    );
    report.mean_loss = (loss_sum / report.steps_taken as f64) as f32;
    report.elapsed_secs = elapsed_before + started.elapsed().as_secs_f64();
    check_running()?;
    report.checkpoint = save_state(
        config.steps,
        &model,
        &optim,
        &rng,
        &report,
        loss_sum,
        report.elapsed_secs,
    )?;
    Ok((model, report))
}

/// Wave 1C numerical certificates for `crate::student` (to be wired into
/// `crate::verify::run_all` by the cert integrator):
/// - `student/bucketed_batch_loss_matches_padded_fixed` (tol `1e-5`): dynamic
///   length-bucketed batching (padded only to the batch's longest trace, with
///   real-length `valid_mask` forwarded to the MoSME routing regularizer)
///   reproduces the fixed-context padded loss, completion CE, routing aux,
///   and balance term.
/// - `student/forward_cached_logits_matches_full` (tol `0.0`):
///   [`GeometricStudent::forward_cached_logits`] reproduces
///   [`GeometricStudent::forward_cached`]'s logits bit for bit on prompt
///   prefill and incremental token decoding while skipping probe routing and
///   diagnostic host syncs.
///
/// Multi-trace block-diagonal packing with RoPE position reset is not added
/// here because `crate::lm`, `crate::vit`, `crate::hybrid`, and
/// `causal_geodesic_context` do not yet accept per-token `position_ids` or a
/// 2D document-isolation attention mask.
pub fn wave1_certificate_checks() -> anyhow::Result<Vec<crate::verify::Certificate>> {
    use burn_ndarray::NdArray;
    type B = NdArray<f32>;

    static CERT_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let unique = CERT_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("student-w1-cert-{}-{unique}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let cleanup = |dir: &Path| {
        if dir.exists() {
            drop(std::fs::remove_dir_all(dir)); // audit-allow: best-effort scratch dir cleanup after cert values are computed
        }
    };

    let result = (|| -> anyhow::Result<Vec<crate::verify::Certificate>> {
        let context = 32usize;
        let config = StudentConfig {
            hidden_size: 64,
            num_layers: 4,
            num_heads: 4,
            num_kv_heads: 2,
            context,
            intermediate_size: 32,
            cond_hidden_size: 16,
            frequency_embedding_size: 16,
            experts_per_box: 2,
            geom_slots: 4,
            geom_dim: 8,
            geom_refine_steps: 2,
            geom_cond_hidden: 16,
            geom_frequency: 8,
            ..StudentConfig::default()
        };
        let device: <B as burn::tensor::backend::BackendTypes>::Device = Default::default();
        <B as burn::tensor::backend::Backend>::seed(&device, 17);
        let student = GeometricStudent::<B>::new(&config, &device)?;
        crate::tensor_ext::force_initialization(&student);

        // --- 1. bucketed_batch_loss_matches_padded_fixed --------------------
        let traces_path = dir.join("bucket.jsonl");
        let lines = [
            serde_json::json!({"prompt": "p:", "completion": "abc", "language": "rust"})
                .to_string(),
            serde_json::json!({"prompt": "pp:", "completion": "defghij", "language": "python"})
                .to_string(),
            serde_json::json!({"prompt": "ppp:", "completion": "klmnopqrstuvwx", "language": "c"})
                .to_string(),
        ];
        std::fs::write(&traces_path, format!("{}\n", lines.join("\n")))?;
        let batch = LanguageBatch::load_bucketed(
            &traces_path,
            None,
            context,
            7,
            &crate::cheat::CheatGate::patterns_only(),
            LoadOptions::default(),
            TruncationPolicy::MarkNoEos,
        )?;
        let order: Vec<usize> = (0..batch.len()).collect();
        let dyn_batches = batch.bucketed_batches(&order, batch.len(), 1)?;
        let dyn_batch = dyn_batches
            .first()
            .ok_or_else(|| anyhow::anyhow!("bucketed_batches returned no batch"))?;
        anyhow::ensure!(
            dyn_batch.width < context && !batch.is_padded_storage(),
            "expected dynamic width < {context} and unpadded storage, got width={} padded={}",
            dyn_batch.width,
            batch.is_padded_storage()
        );
        let targets: Vec<Option<BoxTarget>> = dyn_batch
            .indices
            .iter()
            .map(|&idx| config.box_target(batch.language_of(idx), batch.field_of(idx)))
            .collect();
        let b = dyn_batch.batch_size();
        let dyn_tokens = Tensor::<B, 1, Int>::from_ints(dyn_batch.ids.as_slice(), &device)
            .reshape([b, dyn_batch.width]);
        let dyn_mask = Tensor::<B, 1>::from_floats(dyn_batch.mask.as_slice(), &device)
            .reshape([b, dyn_batch.width]);
        let dyn_step = student.specialist_step_boxes_with_metrics(
            dyn_tokens,
            dyn_mask,
            &targets,
            0.25,
            StepControls {
                prefix: None,
                opts: FastStepOptions::default(),
                collect_metrics: true,
                host_counted: None,
                lengths: Some(&dyn_batch.lengths),
            },
        )?;
        let dyn_loss: f32 = dyn_step.loss.into_scalar();

        // Build the exact fixed-context padded twin from the same rows.
        let pad_id = i64::from(Special::Pad.id());
        let mut fixed_ids = Vec::with_capacity(b * context);
        let mut fixed_mask = Vec::with_capacity(b * context);
        for &idx in &dyn_batch.indices {
            let toks = batch.tokens_unpadded(idx);
            let m = batch.mask_unpadded(idx);
            fixed_ids.extend(toks.iter().copied().map(i64::from));
            fixed_ids.extend(std::iter::repeat_n(pad_id, context - toks.len()));
            fixed_mask.extend_from_slice(m);
            fixed_mask.extend(std::iter::repeat_n(0.0f32, context - m.len()));
        }
        let fixed_tokens =
            Tensor::<B, 1, Int>::from_ints(fixed_ids.as_slice(), &device).reshape([b, context]);
        let fixed_mask_t =
            Tensor::<B, 1>::from_floats(fixed_mask.as_slice(), &device).reshape([b, context]);
        let fixed_valid_step = student.specialist_step_boxes_with_metrics(
            fixed_tokens.clone(),
            fixed_mask_t.clone(),
            &targets,
            0.25,
            StepControls {
                prefix: None,
                opts: FastStepOptions::default(),
                collect_metrics: true,
                host_counted: None,
                lengths: Some(&dyn_batch.lengths),
            },
        )?;
        let fixed_valid_loss: f32 = fixed_valid_step.loss.into_scalar();
        let fixed_plain_step =
            student.specialist_step_boxes(fixed_tokens, fixed_mask_t, &targets, 0.25)?;
        let mut bucket_residual = f64::from((dyn_loss - fixed_valid_loss).abs())
            .max(f64::from(
                (dyn_step.completion_ce - fixed_valid_step.completion_ce).abs(),
            ))
            .max(f64::from(
                (dyn_step.router_aux - fixed_valid_step.router_aux).abs(),
            ))
            .max(f64::from(
                (dyn_step.target_traffic - fixed_valid_step.target_traffic).abs(),
            ))
            .max(f64::from(
                (dyn_step.target_top1 - fixed_valid_step.target_top1).abs(),
            ))
            .max(f64::from(
                (dyn_step.balance - fixed_valid_step.balance).abs(),
            ))
            .max(f64::from(
                (dyn_step.completion_ce - fixed_plain_step.completion_ce).abs(),
            ))
            .max(f64::from(
                (dyn_step.router_aux - fixed_plain_step.router_aux).abs(),
            ));
        if dyn_step.tokens_counted != dyn_batch.host_counted()
            || dyn_step.tokens_counted != fixed_valid_step.tokens_counted
            || dyn_step.tokens_counted != fixed_plain_step.tokens_counted
        {
            bucket_residual = f64::INFINITY;
        }

        // --- 2. forward_cached_logits_matches_full --------------------------
        let prompt: Vec<u16> = (4..12u16).collect();
        let decode_steps: Vec<u16> = vec![15, 22, 31];
        let mut cache_fast = student.new_cache();
        let mut cache_full = student.new_cache();
        let make_tensor = |ids: &[u16]| {
            let flat: Vec<i64> = ids.iter().copied().map(i64::from).collect();
            Tensor::<B, 1, Int>::from_ints(flat.as_slice(), &device).reshape([1, ids.len()])
        };
        let mut logits_residual = 0.0f64;
        let check_pair = |a: Tensor<B, 3>, b: Tensor<B, 3>, worst: &mut f64| {
            let av: Vec<f32> = a.into_data().convert::<f32>().iter::<f32>().collect();
            let bv: Vec<f32> = b.into_data().convert::<f32>().iter::<f32>().collect();
            if av.len() != bv.len() {
                *worst = f64::INFINITY;
                return;
            }
            for (x, y) in av.iter().zip(bv.iter()) {
                *worst = worst.max(f64::from((x - y).abs()));
            }
        };
        let fast_prefill = student.forward_cached_logits(make_tensor(&prompt), &mut cache_fast)?;
        let full_prefill = student.forward_cached(make_tensor(&prompt), &mut cache_full)?;
        check_pair(fast_prefill, full_prefill.logits, &mut logits_residual);
        for tok in decode_steps {
            let fast_step = student.forward_cached_logits(make_tensor(&[tok]), &mut cache_fast)?;
            let full_step = student.forward_cached(make_tensor(&[tok]), &mut cache_full)?;
            check_pair(fast_step, full_step.logits, &mut logits_residual);
        }
        if cache_fast.position() != cache_full.position() {
            logits_residual = f64::INFINITY;
        }

        Ok(vec![
            crate::verify::Certificate {
                group: "student",
                name: "bucketed_batch_loss_matches_padded_fixed",
                theorem: "A dynamically right-padded bucketed batch (passing real row lengths as \
                          the MoSME valid mask) reproduces the fixed-context padded loss, \
                          completion CE, routing auxiliary, balance term, and supervised token \
                          count to float rounding tolerance.",
                residual: bucket_residual,
                tolerance: 1e-5,
            },
            crate::verify::Certificate {
                group: "student",
                name: "forward_cached_logits_matches_full",
                theorem: "forward_cached_logits reproduces forward_cached(...).logits bit for bit \
                          across prompt prefill and incremental decode steps while skipping \
                          probe routing and diagnostic host syncs.",
                residual: logits_residual,
                tolerance: 0.0,
            },
        ])
    })();
    cleanup(&dir);
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expert_index::coding_student_spec;
    use burn::tensor::TensorData;
    use burn_ndarray::NdArray;

    type B = NdArray<f32>;

    static TMP_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

    fn unique_tmp(stem: &str) -> std::path::PathBuf {
        let unique = TMP_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        std::env::temp_dir().join(format!("student-{stem}-{}-{unique}", std::process::id()))
    }

    /// Every parameter's values, flattened in module traversal order (the
    /// qwentrain/geomfusion discipline: traversal order pairs the values,
    /// because `ParamId`s from two independent builds can never pair them).
    fn param_values<M, BK>(module: &M) -> Vec<f32>
    where
        BK: Backend,
        M: Module<BK>,
    {
        struct Flatten(Vec<f32>);
        impl<BK: Backend> burn::module::ModuleVisitor<BK> for Flatten {
            fn visit_float<const D: usize>(&mut self, param: &burn::module::Param<Tensor<BK, D>>) {
                self.0.extend(param.val().to_data().iter::<f32>());
            }
        }
        let mut flat = Flatten(Vec::new());
        module.visit(&mut flat);
        flat.0
    }

    /// The largest absolute difference between two equal-length flattenings.
    fn worst_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len(), "flattened parameter counts differ");
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn test_coding_boxes_default_matches_the_pre_config_build() -> anyhow::Result<()> {
        use sha2::{Digest, Sha256};
        // Back-compat, pinned against numbers captured from the build that
        // predates configurable coding boxes: the default config must build
        // exactly the spec and parameter count that build produced, because
        // the six coding checkpoints and the in-flight field specialists
        // were trained against it.
        let digest_of = |config: &StudentConfig| {
            let spec = config.mosme_spec()?;
            let json = serde_json::to_string(&spec)?;
            Ok::<_, anyhow::Error>(
                Sha256::digest(json.as_bytes())
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect::<String>(),
            )
        };
        let default = StudentConfig::default();
        assert_eq!(
            default.coding_boxes,
            vec!["rust", "python", "c", "cpp", "jsts", "web"]
        );
        assert_eq!(
            digest_of(&default)?,
            "c67edb8f6d2ad4b0214e7a588d8bb93baee6c94427e43d2fba45e0ffbfcc67ff",
            "the default MoSME spec drifted from the pre-config build"
        );
        let cost = default.cost()?;
        assert_eq!(cost.total_params, 33_800_768);
        // Exact GQA K/V bias accounting (`cost.rs`) dropped the old
        // 8 * 2 * (512 - 128) = 6_144 bias overcount from 7_990_584.
        assert_eq!(cost.active_params, 7_984_440);
        assert_eq!(cost.trunk_flops_per_token, 19_812_352.0);

        assert_eq!(
            digest_of(&tiny_config())?,
            "d98b385290bafce13fb86c49bd869d2b2a3eb68bb6fa3b81228203945979be48",
            "the tiny MoSME spec drifted from the pre-config build"
        );
        let tiny_cost = tiny_config().cost()?;
        assert_eq!(tiny_cost.total_params, 217_004);
        // Exact GQA K/V bias accounting dropped 4 * 2 * (64 - 32) = 256 from 96_800.
        assert_eq!(tiny_cost.active_params, 96_544);

        // A sidecar from before `coding_boxes` existed recovers the default.
        let mut old_wire = serde_json::to_value(&default)?;
        old_wire
            .as_object_mut()
            .context("expected as object mut")?
            .remove("coding_boxes");
        let parsed: StudentConfig = serde_json::from_value(old_wire)?;
        assert_eq!(parsed, default);

        // The six shipped languages keep their box-router indices.
        let spec = default.mosme_spec()?;
        for (idx, language) in CodeLanguage::ALL.iter().enumerate() {
            assert_eq!(spec.boxes[idx].id, language.box_id());
            assert_eq!(
                default.box_target(Some(*language), None),
                Some(BoxTarget::Language(idx)),
                "{} keeps box index {idx}",
                language.name()
            );
        }
        // ...and the extended four have no box until a config names them.
        for language in [
            CodeLanguage::Go,
            CodeLanguage::Java,
            CodeLanguage::CSharp,
            CodeLanguage::Php,
        ] {
            assert_eq!(default.box_target(Some(language), None), None);
        }
        Ok(())
    }

    #[test]
    fn test_coding_boxes_are_config_driven_and_validated() -> anyhow::Result<()> {
        // Ten boxes: the shipped six plus the four extensions, in PLAN-NINA
        // order. Field boxes move with the coding count.
        let ten: Vec<String> = CodeLanguage::KNOWN
            .iter()
            .map(|l| l.name().to_string())
            .collect();
        let config = StudentConfig {
            coding_boxes: ten,
            field_boxes: vec!["pentest".to_string()],
            ..tiny_config()
        };
        config.validate()?;
        let spec = config.mosme_spec()?;
        assert_eq!(spec.boxes.len(), 11);
        assert_eq!(spec.boxes[6].id, "coding:go");
        assert_eq!(spec.boxes[6].label, "Go specialist");
        assert_eq!(spec.boxes[9].id, "coding:php");
        assert_eq!(spec.boxes[10].id, "field:pentest");
        assert_eq!(config.num_boxes(), 11);
        assert_eq!(config.field_box_index("pentest"), Some(10));
        assert_eq!(
            config.box_target(Some(CodeLanguage::Go), None),
            Some(BoxTarget::Language(6))
        );
        assert_eq!(
            config.box_target(Some(CodeLanguage::Php), None),
            Some(BoxTarget::Language(9))
        );
        assert_eq!(
            config.box_target(None, Some("pentest")),
            Some(BoxTarget::Field(10))
        );

        // A config that reorders the boxes supervises the reordered indices.
        let shuffled = StudentConfig {
            coding_boxes: vec!["go".to_string(), "rust".to_string()],
            ..tiny_config()
        };
        assert_eq!(
            shuffled.box_target(Some(CodeLanguage::Go), None),
            Some(BoxTarget::Language(0))
        );
        assert_eq!(
            shuffled.box_target(Some(CodeLanguage::Rust), None),
            Some(BoxTarget::Language(1))
        );
        let spec = shuffled.mosme_spec()?;
        assert_eq!(spec.boxes[0].id, "coding:go");
        assert_eq!(spec.boxes[1].id, "coding:rust");

        // Bad lists are config errors naming the field at fault.
        for bad in [
            vec![String::new()],
            vec!["Go".to_string()],
            vec!["rust".to_string(), "rust".to_string()],
            vec![],
        ] {
            let config = StudentConfig {
                coding_boxes: bad,
                ..tiny_config()
            };
            let err = config
                .validate()
                .err()
                .context("expected the operation to fail")?
                .to_string();
            assert!(err.contains("coding"), "{err}");
        }
        let err = StudentConfig {
            top_box: 7,
            ..tiny_config()
        }
        .validate()
        .err()
        .context("expected the operation to fail")?
        .to_string();
        assert!(err.contains("top_box"), "{err}");
        // top_box scales with the configured box count.
        StudentConfig {
            coding_boxes: CodeLanguage::KNOWN
                .iter()
                .map(|l| l.name().to_string())
                .collect(),
            top_box: 7,
            ..tiny_config()
        }
        .validate()?;
        Ok(())
    }

    fn tiny_config() -> StudentConfig {
        StudentConfig {
            hidden_size: 64,
            num_layers: 4,
            num_heads: 4,
            num_kv_heads: 2,
            context: 32,
            intermediate_size: 32,
            cond_hidden_size: 16,
            frequency_embedding_size: 16,
            experts_per_box: 2,
            geom_slots: 4,
            geom_dim: 8,
            geom_refine_steps: 2,
            geom_cond_hidden: 16,
            geom_frequency: 8,
            ..StudentConfig::default()
        }
    }

    fn tiny_student(
        device: &<B as burn::tensor::backend::BackendTypes>::Device,
    ) -> anyhow::Result<GeometricStudent<B>> {
        GeometricStudent::new(&tiny_config(), device)
    }

    fn tokens(
        device: &<B as burn::tensor::backend::BackendTypes>::Device,
        b: usize,
        n: usize,
    ) -> Tensor<B, 2, Int> {
        let ids: Vec<i64> = (0..b * n)
            .map(|i| (i * 7 + 3) % 250 + 4)
            .map(|v| v as i64)
            .collect();
        Tensor::<B, 1, Int>::from_ints(ids.as_slice(), device).reshape([b, n])
    }

    fn to_vec(t: Tensor<B, 3>) -> Vec<f32> {
        t.into_data().convert::<f32>().iter::<f32>().collect()
    }

    #[test]
    fn test_language_name_parse_roundtrip() -> anyhow::Result<()> {
        for language in CodeLanguage::KNOWN {
            assert_eq!(CodeLanguage::parse(language.name())?, language);
            assert_eq!(language.box_id(), format!("coding:{}", language.name()));
        }
        assert_eq!(CodeLanguage::parse("c++")?, CodeLanguage::Cpp);
        assert_eq!(CodeLanguage::parse("TS")?, CodeLanguage::JsTs);
        assert_eq!(CodeLanguage::parse(" web ")?, CodeLanguage::Web);
        assert_eq!(CodeLanguage::parse("golang")?, CodeLanguage::Go);
        assert_eq!(CodeLanguage::parse("C#")?, CodeLanguage::CSharp);
        assert_eq!(CodeLanguage::parse("cs")?, CodeLanguage::CSharp);
        let err = CodeLanguage::parse("cobol")
            .err()
            .context("expected the operation to fail")?
            .to_string();
        assert!(err.contains("cobol"), "{err}");
        // The registry order is stable: index() agrees with KNOWN's position.
        for (idx, language) in CodeLanguage::KNOWN.iter().enumerate() {
            assert_eq!(language.index(), idx);
        }
        // The shipped six are the prefix — the default box order and every
        // checkpoint written before the extensions existed.
        assert_eq!(CodeLanguage::KNOWN[..6], CodeLanguage::ALL[..]);
        assert_eq!(CodeLanguage::KNOWN[6..], CodeLanguage::EXTENDED[..]);
        Ok(())
    }

    #[test]
    fn test_registry_boxes_match_languages() -> anyhow::Result<()> {
        let spec = coding_student_spec(2, 1, 1)?;
        let boxes: Vec<&str> = spec.boxes.iter().map(|b| b.id.as_str()).collect();
        let expected: Vec<String> = CodeLanguage::ALL.iter().map(|l| l.box_id()).collect();
        assert_eq!(boxes, expected);
        Ok(())
    }

    #[test]
    fn test_default_config_validates_and_serde_defaults() -> anyhow::Result<()> {
        let config = StudentConfig::default();
        config.validate()?;
        // An empty sidecar is the default config: every field has a default.
        let parsed: StudentConfig = serde_json::from_str("{}")?;
        assert_eq!(parsed, config);
        // A partial sidecar from an older build still parses.
        let partial: StudentConfig = serde_json::from_str(r#"{"hidden_size": 256}"#)?;
        assert_eq!(partial.hidden_size, 256);
        assert_eq!(partial.attention, "3:1");
        assert_eq!(partial.norm_kind, NormKind::Rms);
        assert!((partial.rotary_fraction - 0.25).abs() < f64::EPSILON);
        // Round trip.
        let text = serde_json::to_string_pretty(&config)?;
        assert_eq!(serde_json::from_str::<StudentConfig>(&text)?, config);
        Ok(())
    }

    #[test]
    fn test_invalid_config_names_the_field() -> anyhow::Result<()> {
        let cases: [(StudentConfig, &str); 8] = [
            (
                StudentConfig {
                    num_heads: 3,
                    ..tiny_config()
                },
                "num_heads",
            ),
            (
                StudentConfig {
                    num_kv_heads: 3,
                    ..tiny_config()
                },
                "num_kv_heads",
            ),
            (
                StudentConfig {
                    rotary_fraction: 0.0,
                    ..tiny_config()
                },
                "rotary_fraction",
            ),
            (
                StudentConfig {
                    attention: "bogus".into(),
                    ..tiny_config()
                },
                "attention",
            ),
            (
                StudentConfig {
                    top_expert: 3,
                    ..tiny_config()
                },
                "top_expert",
            ),
            (
                StudentConfig {
                    top_box: 7,
                    ..tiny_config()
                },
                "top_box",
            ),
            (
                StudentConfig {
                    geom_slots: 1,
                    ..tiny_config()
                },
                "geom_slots",
            ),
            (
                StudentConfig {
                    geom_refine_steps: 0,
                    ..tiny_config()
                },
                "geom_refine_steps",
            ),
        ];
        for (config, field) in cases {
            let err = config
                .validate()
                .err()
                .context("expected the operation to fail")?
                .to_string();
            assert!(err.contains(field), "expected '{field}' named in: {err}");
        }
        Ok(())
    }

    #[test]
    fn test_forward_is_finite_and_shaped() -> anyhow::Result<()> {
        let device = Default::default();
        let student = tiny_student(&device)?;
        let out = student.forward(tokens(&device, 2, 8))?;
        assert_eq!(out.logits.dims(), [2, 8, VOCAB_SIZE]);
        assert_eq!(out.hidden.dims(), [2, 8, 64]);
        let logits = to_vec(out.logits);
        assert!(logits.iter().all(|v| v.is_finite()));
        assert_eq!(out.refine.energy.len(), 2);
        assert_eq!(out.refine.displacement.len(), 2);
        assert!(out.refine.energy.iter().all(|v| v.is_finite()));
        Ok(())
    }

    #[test]
    fn test_fresh_student_is_exactly_the_plain_trunk() -> anyhow::Result<()> {
        // The zero-initialized readout makes the geometric stream an exact
        // no-op at init: same hidden states in, same tied readout, so the
        // student's logits are the trunk's, bit for bit (tolerance 0.0).
        let device = Default::default();
        let student = tiny_student(&device)?;
        crate::tensor_ext::force_initialization(&student);
        let input = tokens(&device, 2, 8);
        let student_logits = to_vec(student.forward(input.clone())?.logits);
        let trunk_logits = to_vec(student.trunk().forward(input).logits);
        assert_eq!(student_logits, trunk_logits);
        Ok(())
    }

    #[test]
    fn test_refine_depth_changes_hidden_and_energy_falls() -> anyhow::Result<()> {
        let device = Default::default();
        let mut student = tiny_student(&device)?;
        // Swap the zero-init readout for a random one so the stream's write
        // is visible; the init identity is covered by its own test.
        student.readout = LinearConfig::new(8, 64).with_bias(true).init(&device);
        let input = tokens(&device, 2, 8);

        let shallow = student.forward_depth(input.clone(), Some(1))?;
        let deep = student.forward_depth(input, Some(4))?;
        assert_eq!(shallow.refine.energy.len(), 1);
        assert_eq!(deep.refine.energy.len(), 4);

        // More certified descent: same landscape (the context is fixed from
        // the same input), so the energy after 4 steps is below step 1's.
        let e1 = shallow.refine.energy[0];
        let e4 = deep.refine.energy[3];
        assert!(
            e4 <= e1 + 1e-6,
            "energy must fall with depth: step 1 was {e1}, step 4 was {e4}"
        );
        // ...and it is monotone within the deep run too.
        for pair in deep.refine.energy.windows(2) {
            assert!(pair[1] <= pair[0] + 1e-6, "non-descent: {:?}", pair);
        }

        // The depth actually reaches the hidden states (and so the logits).
        assert_ne!(to_vec(shallow.hidden), to_vec(deep.hidden));
        assert_ne!(to_vec(shallow.logits), to_vec(deep.logits));
        Ok(())
    }

    // --------------------------------------------------- causal stream --

    /// Relative tolerance for comparing logits computed at two different
    /// sequence lengths (a prefix against the full row, an unpadded row
    /// against a padded one). Same length, same arithmetic: the comparison
    /// is exact. Different lengths change the inner dimension of the
    /// trunk's attention matmuls and of the stream's softmax/context sums,
    /// so the same real numbers are summed in a different order; nothing
    /// else differs.
    const LENGTH_CHANGE_TOLERANCE: f32 = 1e-4;

    /// A tiny student whose geometric stream actually writes: the
    /// zero-initialized readout swapped for a random one (the init identity
    /// has its own test), weights forced so every pass reads the same values.
    fn writing_student(
        device: &<B as burn::tensor::backend::BackendTypes>::Device,
    ) -> anyhow::Result<GeometricStudent<B>> {
        let mut student = tiny_student(device)?;
        student.readout = LinearConfig::new(8, 64).with_bias(true).init(device);
        crate::tensor_ext::force_initialization(&student);
        Ok(student)
    }

    fn row_tokens(
        device: &<B as burn::tensor::backend::BackendTypes>::Device,
        ids: &[i64],
    ) -> Tensor<B, 2, Int> {
        Tensor::<B, 1, Int>::from_ints(ids, device).reshape([1, ids.len()])
    }

    /// Twelve real byte tokens: three full chunks of the tiny config's four
    /// slots, so prefixes cross every chunk boundary.
    fn causal_ids() -> Vec<i64> {
        (0..12i64).map(|i| (i * 7 + 3) % 250 + 4).collect()
    }

    /// Vocab row `t` of a flattened `[1, n, vocab]` logits tensor.
    fn logit_row(all: &[f32], t: usize) -> &[f32] {
        &all[t * VOCAB_SIZE..(t + 1) * VOCAB_SIZE]
    }

    /// `max |a - b| / max(|b|, 1)` over two equal-length rows.
    fn relative_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs() / y.abs().max(1.0))
            .fold(0.0, f32::max)
    }

    /// The pre-fix stream, reimplemented from its old source as the control
    /// every causality test checks itself against: ONE slot set chunk-pooled
    /// from every position of the row (padding included), relaxed by the
    /// whole-sequence [`GeomBlock::refine`], and one pooled delta added to
    /// every position. Returns its logits, relaxed slots and trace.
    fn whole_sequence_pass(
        student: &GeometricStudent<B>,
        tokens: Tensor<B, 2, Int>,
        depth: Option<usize>,
    ) -> anyhow::Result<(Tensor<B, 3>, Tensor<B, 3>, RefineTrace)> {
        let (_, states) =
            student
                .trunk
                .forward_span_states(tokens, 0..student.trunk.num_layers(), None);
        let h = states.last().cloned().context("expected a last item")?;
        let [_, n, _] = h.dims();
        let slots = student.config.geom_slots;
        let mut pooled = Vec::with_capacity(slots);
        for k in 0..slots {
            let start = k * n / slots;
            let end = ((k + 1) * n / slots).max(start + 1).min(n);
            pooled.push(h.clone().narrow(1, start, end - start).mean_dim(1));
        }
        let z0 = student.slot_init.forward(Tensor::cat(pooled, 1));
        let (_, z, trace) = student.geom.refine(h.clone(), z0, 0.0, depth);
        let delta = student.readout.forward(z.clone().mean_dim(1));
        Ok((student.trunk.logits_from_hidden(h + delta), z, trace))
    }

    #[test]
    fn test_prefix_chunks_tile_each_prefix_like_the_whole_sequence_rule() -> anyhow::Result<()> {
        for slots in 2..=5 {
            for n in 1..=20 {
                let chunks = PrefixChunks::new(n, slots)?;
                assert_eq!(chunks.starts.len(), n * slots);
                for t in 0..n {
                    for j in 0..slots {
                        let at = t * slots + j;
                        let (start, end) = (chunks.starts[at], chunks.ends[at]);
                        // Inside the prefix 0..=t, never empty, length matches.
                        assert!(0 <= start && start < end && end <= t as i64 + 1);
                        assert_eq!(chunks.lengths[at], (end - start) as f32);
                    }
                }
                // The final position's chunks are the old whole-sequence ones.
                for j in 0..slots {
                    let start = j * n / slots;
                    let end = ((j + 1) * n / slots).max(start + 1).min(n);
                    let at = (n - 1) * slots + j;
                    assert_eq!(chunks.starts[at], start as i64, "n={n} K={slots} j={j}");
                    assert_eq!(chunks.ends[at], end as i64, "n={n} K={slots} j={j}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn test_future_tokens_never_reach_earlier_logits_or_routing() -> anyhow::Result<()> {
        // The leak this guards against: the stream used to pool the whole
        // row, so position t read every later token -- its own next-token
        // target included. Perturb everything after p; logits and per-token
        // routing at 0..=p must not move by a single bit.
        let device = Default::default();
        let student = writing_student(&device)?;
        let base = causal_ids();
        let n = base.len();
        let base_out = student.forward(row_tokens(&device, &base))?;
        let base_logits = to_vec(base_out.logits.clone());

        // The stream is live: the logits are not the plain trunk's.
        let trunk_logits = to_vec(student.trunk().forward(row_tokens(&device, &base)).logits);
        assert_ne!(base_logits, trunk_logits, "the readout must write");
        let old_base = to_vec(whole_sequence_pass(&student, row_tokens(&device, &base), None)?.0);

        for p in [0usize, 2, 3, 4, 7, 8, 10] {
            let mut perturbed = base.clone();
            for (i, id) in perturbed.iter_mut().enumerate().skip(p + 1) {
                *id = (i as i64 * 13 + 101) % 250 + 4;
            }
            assert!(perturbed[p + 1..]
                .iter()
                .zip(&base[p + 1..])
                .all(|(a, b)| a != b));
            let out = student.forward(row_tokens(&device, &perturbed))?;
            let logits = to_vec(out.logits);
            for t in 0..=p {
                assert_eq!(
                    logit_row(&logits, t),
                    logit_row(&base_logits, t),
                    "perturbing tokens after {p} moved the logits at {t}"
                );
            }
            assert_eq!(out.routing.top_box[..=p], base_out.routing.top_box[..=p]);
            assert_eq!(
                out.routing.top_language[..=p],
                base_out.routing.top_language[..=p]
            );
            // Not vacuous: the perturbation is visible right after p...
            assert_ne!(logit_row(&logits, p + 1), logit_row(&base_logits, p + 1));
            // ...and the pre-fix whole-sequence stream DID leak it backwards
            // to position p: this test fails on the old code.
            let old_perturbed =
                to_vec(whole_sequence_pass(&student, row_tokens(&device, &perturbed), None)?.0);
            assert_ne!(
                logit_row(&old_perturbed, p),
                logit_row(&old_base, p),
                "control: the whole-sequence stream should leak the future into position {p}"
            );
        }
        assert!(n > 10);
        Ok(())
    }

    #[test]
    fn test_teacher_forced_logits_are_the_generation_logits() -> anyhow::Result<()> {
        // Train/generation match: the logits a full teacher-forced forward
        // puts at position t are the logits generation computes from
        // tokens[..=t] alone (its last position). Checked across the tiny
        // config's chunk boundaries (prefix lengths 4, 8, 12 are exact
        // multiples of the 4 slots; shorter-than-K prefixes repeat chunks).
        let device = Default::default();
        let student = writing_student(&device)?;
        let ids = causal_ids();
        let n = ids.len();
        let full = to_vec(student.forward(row_tokens(&device, &ids))?.logits);
        let old_full = to_vec(whole_sequence_pass(&student, row_tokens(&device, &ids), None)?.0);
        let mut worst = 0.0f32;
        let mut old_worst = 0.0f32;
        for t in [0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11] {
            let prefix = to_vec(student.forward(row_tokens(&device, &ids[..=t]))?.logits);
            let diff = relative_diff(logit_row(&full, t), logit_row(&prefix, t));
            assert!(
                diff <= LENGTH_CHANGE_TOLERANCE,
                "position {t}: teacher-forced and generation logits differ by {diff:.3e}"
            );
            worst = worst.max(diff);
            if t + 1 < n {
                let old_prefix =
                    to_vec(whole_sequence_pass(&student, row_tokens(&device, &ids[..=t]), None)?.0);
                old_worst = old_worst.max(relative_diff(
                    logit_row(&old_full, t),
                    logit_row(&old_prefix, t),
                ));
            }
        }
        eprintln!("causal stream: worst prefix/full diff {worst:.3e}; old stream: {old_worst:.3e}");
        // Control: the pre-fix stream computed a different function in
        // training than in generation -- this test fails on the old code.
        assert!(
            old_worst > 100.0 * LENGTH_CHANGE_TOLERANCE,
            "control: the whole-sequence stream should disagree with its own prefixes, got {old_worst:.3e}"
        );
        Ok(())
    }

    #[test]
    fn test_right_padding_never_reaches_a_real_position() -> anyhow::Result<()> {
        // Batched training rows are right-padded to the context. A padded row
        // must produce, at its real positions, the logits and routing of the
        // same row unpadded -- also next to a longer row in the same batch.
        let device = Default::default();
        let student = writing_student(&device)?;
        let long = causal_ids();
        let short: Vec<i64> = long[..5].iter().map(|id| (id + 17) % 250 + 4).collect();
        let pad = i64::from(Special::Pad.id());
        let width = long.len();
        let mut batch_ids = short.clone();
        batch_ids.resize(width, pad);
        batch_ids.extend(&long);
        let batch =
            Tensor::<B, 1, Int>::from_ints(batch_ids.as_slice(), &device).reshape([2, width]);
        let padded = student.forward(batch)?;
        let padded_logits = to_vec(padded.logits);
        let alone_short = student.forward(row_tokens(&device, &short))?;
        let alone_long = student.forward(row_tokens(&device, &long))?;
        let short_logits = to_vec(alone_short.logits);
        let long_logits = to_vec(alone_long.logits);
        for t in 0..short.len() {
            let diff = relative_diff(logit_row(&padded_logits, t), logit_row(&short_logits, t));
            assert!(
                diff <= LENGTH_CHANGE_TOLERANCE,
                "padding moved real position {t} by {diff:.3e}"
            );
        }
        for t in 0..width {
            let diff = relative_diff(
                logit_row(&padded_logits, width + t),
                logit_row(&long_logits, t),
            );
            assert!(
                diff <= LENGTH_CHANGE_TOLERANCE,
                "batching moved the long row's position {t} by {diff:.3e}"
            );
        }
        assert_eq!(
            padded.routing.top_box[..short.len()],
            alone_short.routing.top_box[..]
        );
        assert_eq!(
            padded.routing.top_box[width..],
            alone_long.routing.top_box[..]
        );

        // Appending pad tokens to one row changes nothing at its real
        // positions either.
        let mut appended = short.clone();
        appended.extend(std::iter::repeat_n(pad, 9));
        let appended_logits = to_vec(student.forward(row_tokens(&device, &appended))?.logits);
        for t in 0..short.len() {
            let diff = relative_diff(logit_row(&appended_logits, t), logit_row(&short_logits, t));
            assert!(
                diff <= LENGTH_CHANGE_TOLERANCE,
                "appended pads moved position {t}"
            );
        }

        // Control: the whole-sequence stream pooled the pads into every
        // position -- this test fails on the old code.
        let old_short = to_vec(whole_sequence_pass(&student, row_tokens(&device, &short), None)?.0);
        let old_appended =
            to_vec(whole_sequence_pass(&student, row_tokens(&device, &appended), None)?.0);
        let old_diff = relative_diff(logit_row(&old_appended, 0), logit_row(&old_short, 0));
        assert!(
            old_diff > 100.0 * LENGTH_CHANGE_TOLERANCE,
            "control: pads should move the whole-sequence stream's first position, got {old_diff:.3e}"
        );
        Ok(())
    }

    #[test]
    fn test_final_position_is_the_whole_sequence_stream() -> anyhow::Result<()> {
        // What makes the fix safe for checkpoints trained before it: the
        // final position's prefix is the whole input, so its slot set, trace
        // and logits are what the old whole-sequence stream computed. That is
        // the position greedy generation reads, so generation from an
        // existing checkpoint is unchanged (up to summation order).
        let device = Default::default();
        let student = writing_student(&device)?;
        let ids = causal_ids();
        let n = ids.len();
        for depth in [1usize, 3] {
            let pass = student.slots_at_depth(row_tokens(&device, &ids), Some(depth))?;
            let new_logits = to_vec(
                student
                    .forward_depth(row_tokens(&device, &ids), Some(depth))?
                    .logits,
            );
            let (old_logits, old_slots, old_trace) =
                whole_sequence_pass(&student, row_tokens(&device, &ids), Some(depth))?;
            let old_logits = to_vec(old_logits);
            let slot_diff = relative_diff(&to_vec(pass.slots), &to_vec(old_slots));
            assert!(
                slot_diff <= LENGTH_CHANGE_TOLERANCE,
                "slots differ by {slot_diff:.3e}"
            );
            let logit_diff =
                relative_diff(logit_row(&new_logits, n - 1), logit_row(&old_logits, n - 1));
            assert!(
                logit_diff <= LENGTH_CHANGE_TOLERANCE,
                "final-position logits differ by {logit_diff:.3e}"
            );
            assert_eq!(pass.refine.energy.len(), depth);
            assert_eq!(pass.refine.displacement.len(), depth);
            for (new, old) in pass.refine.energy.iter().zip(&old_trace.energy) {
                assert!(
                    (new - old).abs() <= LENGTH_CHANGE_TOLERANCE * old.abs().max(1.0),
                    "energy {new} vs whole-sequence {old}"
                );
            }
            for (new, old) in pass.refine.displacement.iter().zip(&old_trace.displacement) {
                assert!(
                    (new - old).abs() <= LENGTH_CHANGE_TOLERANCE * old.abs().max(1.0),
                    "displacement {new} vs whole-sequence {old}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_forward_routing_reads_the_trunk_hidden_like_route_languages() -> anyhow::Result<()> {
        // The probe is trained on the trunk's hidden states, so the routing a
        // forward pass reports must be the routing `route_languages` reports
        // for the same tokens -- also once the geometric readout is non-zero
        // and the post-geometric hidden states differ from the trunk's.
        let device = Default::default();
        let mut student = tiny_student(&device)?;
        student.readout = LinearConfig::new(8, 64).with_bias(true).init(&device);
        crate::tensor_ext::force_initialization(&student);
        let input = tokens(&device, 2, 8);

        let out = student.forward(input.clone())?;
        let direct = student.route_languages(input)?;
        // The readout really moved the hidden states...
        let trunk_logits = to_vec(student.trunk().forward(tokens(&device, 2, 8)).logits);
        assert_ne!(to_vec(out.logits), trunk_logits);
        // ...and the routing readout did not follow them.
        assert_eq!(out.routing.traffic, direct.traffic);
        assert_eq!(out.routing.top_box, direct.top_box);
        assert_eq!(out.routing.top_language, direct.top_language);
        Ok(())
    }

    #[test]
    fn test_language_traffic_is_a_distribution() -> anyhow::Result<()> {
        let device = Default::default();
        let student = tiny_student(&device)?;
        let routing = student.route_languages(tokens(&device, 2, 8))?;
        assert_eq!(routing.traffic.len(), tiny_config().num_boxes());
        assert!(routing.traffic.iter().all(|v| *v >= 0.0 && v.is_finite()));
        let sum: f32 = routing.traffic.iter().sum();
        assert!(
            (sum - 1.0).abs() < 1e-5,
            "box traffic must form a distribution, sums to {sum}"
        );
        assert_eq!(routing.top_language.len(), 16);
        // The trunk really ran its MoSME sites (layers 1 and 3 of 4).
        assert_eq!(routing.trunk_layers.len(), 2);
        for stats in &routing.trunk_layers {
            let load_sum: f32 = stats.load.iter().sum();
            assert!((load_sum - 1.0).abs() < 1e-4, "expert loads sum to 1");
            assert_eq!(stats.load.len(), 2 * CODING_LANGUAGES.len());
        }
        Ok(())
    }

    #[test]
    fn test_checkpoint_roundtrip_is_bit_identical() -> anyhow::Result<()> {
        let device = Default::default();
        let config = tiny_config();
        let student = GeometricStudent::<B>::new(&config, &device)?;
        crate::tensor_ext::force_initialization(&student);
        let dir = unique_tmp("ckpt");
        std::fs::create_dir_all(&dir)?;
        let path = crate::checkpoint::save_content_addressed(student.clone(), &dir, "student")?;

        let fresh = GeometricStudent::<B>::new(&config, &device)?;
        let restored = crate::checkpoint::load(fresh, &path, &device)?;
        assert_eq!(
            crate::checkpoint::canonical_hash_hex(&student),
            crate::checkpoint::canonical_hash_hex(&restored),
            "the round trip must be bit-identical"
        );
        let input = tokens(&device, 1, 6);
        assert_eq!(
            to_vec(student.forward(input.clone())?.logits),
            to_vec(restored.forward(input)?.logits),
        );
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn test_cost_matches_the_built_model() -> anyhow::Result<()> {
        // The accounting is honest only if it counts what Burn counts: the
        // shape-derived total must equal the built module's parameter count.
        let device = Default::default();
        let config = StudentConfig::default();
        let student = GeometricStudent::<B>::new(&config, &device)?;
        let cost = config.cost()?;
        assert_eq!(
            cost.total_params,
            student.num_params(),
            "shape accounting drifted from the module ({} vs {})",
            cost.total_params,
            student.num_params()
        );
        assert!(cost.active_params < cost.total_params);
        assert!(
            cost.resident_expert_params + cost.geom_stream_params + cost.probe_router_params
                <= cost.total_params
        );
        eprintln!(
            "local student: {:.2}M active / {:.2}M total params, {:.2} MFLOPs per token",
            cost.active_params as f64 / 1e6,
            cost.total_params as f64 / 1e6,
            cost.trunk_flops_per_token / 1e6,
        );
        Ok(())
    }

    #[test]
    fn test_few_billion_active_validates_and_reports() -> anyhow::Result<()> {
        let config = StudentConfig::few_billion_active();
        config.validate()?;
        let cost = config.cost()?;
        assert!(
            cost.active_params > 1_000_000_000,
            "expected a few billion active, got {}",
            cost.active_params
        );
        assert!(
            cost.active_params < 6_000_000_000,
            "expected *few* billion active, got {}",
            cost.active_params
        );
        assert!(cost.total_params > 4 * cost.active_params);
        eprintln!(
            "few-billion student: {:.3}B active / {:.2}B total ({:.1}% resident experts), \
             {:.1} GFLOPs per token",
            cost.active_params as f64 / 1e9,
            cost.total_params as f64 / 1e9,
            100.0 * cost.resident_expert_params as f64 / cost.total_params as f64,
            cost.trunk_flops_per_token / 1e9,
        );
        Ok(())
    }

    #[test]
    fn test_tensor_data_roundtrip_sanity() {
        // Guards the test helpers themselves: the logit comparison reads the
        // raw buffer, so a layout change must fail loudly here, not silently
        // pass everywhere.
        let device = Default::default();
        let t = Tensor::<B, 3>::from_data(
            TensorData::new(vec![1.0f32, 2.0, 3.0, 4.0], [1, 2, 2]),
            &device,
        );
        assert_eq!(to_vec(t), vec![1.0, 2.0, 3.0, 4.0]);
    }

    // ------------------------------------------------- wave-2 training tests --

    fn trace_line(language: &str, prompt: &str, completion: &str) -> String {
        serde_json::json!({
            "id": format!("{language}-1"),
            "language": language,
            "prompt": prompt,
            "completion": completion,
            "source": "test",
        })
        .to_string()
    }

    fn write_lines(
        dir: &std::path::Path,
        name: &str,
        lines: &[String],
    ) -> anyhow::Result<std::path::PathBuf> {
        std::fs::create_dir_all(dir)?;
        let path = dir.join(name);
        std::fs::write(&path, format!("{}\n", lines.join("\n")))?;
        Ok(path)
    }

    /// The toy-scale per-language signal: language `i`'s completions are
    /// bytes drawn from the disjoint ASCII range `[48 + 8i, 48 + 8i + 8)`,
    /// so every completion token carries the language's marker. This is an
    /// honest mechanism proof at toy scale — the router can only learn the
    /// mapping because the signal exists, which is exactly the property the
    /// real traces provide by being code in one language.
    /// A distinct 24-character marker per language, so the router has separable
    /// per-language signal to learn from.
    ///
    /// Alphanumeric by construction, and not by accident: an earlier version drew
    /// from a shifting ASCII window, so some languages' markers were strings
    /// of `[]^_` — unbalanced delimiters and high-entropy non-code, which is
    /// exactly what the data-side cheat gate is built to refuse. The gate was
    /// right about those rows and the fixture was wrong, so the alphabet moved
    /// rather than the filter.
    fn marker_completion(language: CodeLanguage, len: usize, salt: usize) -> String {
        const ALPHABET: &[u8; 62] =
            b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
        let base = (8 * language.index()) % ALPHABET.len();
        (0..len)
            .map(|k| ALPHABET[(base + (k * 3 + salt) % 8) % ALPHABET.len()] as char)
            .collect()
    }

    fn synthetic_trace_fixture(
        dir: &std::path::Path,
        per_language: usize,
    ) -> anyhow::Result<std::path::PathBuf> {
        let mut lines = Vec::new();
        // The shipped six: the default config's box set, which is what the
        // toy model below trains and routes.
        for language in CodeLanguage::ALL {
            for k in 0..per_language {
                lines.push(trace_line(
                    language.name(),
                    "code: ",
                    &marker_completion(language, 24, k),
                ));
            }
        }
        write_lines(dir, "train.jsonl", &lines)
    }

    /// The data-side gate is on the loader, not on the callers, so a
    /// training path that never heard of it still gets it. This is the test
    /// that would fail if someone made the gate opt-in.
    #[test]
    fn test_language_batch_drops_a_planted_cheat_without_being_asked_to() -> anyhow::Result<()> {
        let dir = unique_tmp("gate");
        let lines = vec![
            trace_line(
                "rust",
                "add ",
                "fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n",
            ),
            trace_line(
                "rust",
                "stub ",
                "fn add(a: i32, b: i32) -> i32 {\n    todo!()\n}\n",
            ),
            trace_line("python", "quiet ", "def f(x):\n    return x\n"),
        ];
        let path = write_lines(&dir, "train.jsonl", &lines)?;

        let batch = LanguageBatch::load(&path, None, 64, 7)?;
        let scan = batch.cheat_scan();
        assert_eq!(scan.scanned, 3, "every row is gated, none skipped silently");
        assert_eq!(scan.dropped, 1);
        assert_eq!(scan.kept, 2);
        assert_eq!(
            scan.dropped_by_class.get("data-stub").copied(),
            Some(1),
            "the count names the class: {:?}",
            scan.dropped_by_class
        );
        assert_eq!(scan.kept + scan.dropped, scan.scanned);
        // Nothing gated, but the claim is still made: a zero on a summary that
        // exists is "checked and clean", which a missing summary is not.
        assert!(scan.learned.is_none(), "no learned layer was configured");
        Ok(())
    }

    #[test]
    fn test_language_batch_refuses_a_file_the_gate_empties() -> anyhow::Result<()> {
        let dir = unique_tmp("gate-empty");
        let lines = vec![trace_line(
            "rust",
            "stub ",
            "fn add() -> i32 {\n    todo!()\n}\n",
        )];
        let path = write_lines(&dir, "train.jsonl", &lines)?;
        let err = LanguageBatch::load(&path, None, 64, 7)
            .err()
            .context("emptied by the gate")?;
        let message = format!("{err:#}");
        assert!(message.contains("cheat gate"), "{message}");
        assert!(message.contains("data-stub"), "names the reason: {message}");
        Ok(())
    }

    /// With `scan_prompt_secrets`, a row whose prompt holds a credential is
    /// dropped (class `prompt-secrets`); the default loader keeps it.
    #[test]
    fn test_language_batch_can_scan_prompts_for_secrets() -> anyhow::Result<()> {
        let dir = unique_tmp("prompt-secret");
        // Built at run time so the source holds no token-shaped literal.
        let token = format!("{}{}1234", ["gh", "p_"].concat(), "FAKE".repeat(8));
        let lines = vec![
            trace_line(
                "python",
                &format!("token = \"{token}\"\nWrite f.\n"),
                "def f():\n    return 1\n",
            ),
            trace_line("python", "Write g.\n", "def g():\n    return 2\n"),
        ];
        let path = write_lines(&dir, "train.jsonl", &lines)?;
        let plain = LanguageBatch::load(&path, None, 64, 7)?;
        assert_eq!(plain.len(), 2);
        assert_eq!(plain.cheat_scan().dropped, 0);
        let scanned = LanguageBatch::load_gated_with(
            &path,
            None,
            64,
            7,
            &crate::cheat::CheatGate::patterns_only(),
            LoadOptions {
                scan_prompt_secrets: true,
                ..LoadOptions::default()
            },
        )?;
        assert_eq!(scanned.len(), 1);
        assert_eq!(scanned.cheat_scan().dropped, 1);
        assert_eq!(
            scanned
                .cheat_scan()
                .dropped_by_class
                .get(PROMPT_SECRETS)
                .copied(),
            Some(1)
        );
        Ok(())
    }

    /// Q1's default loader (V2, by-label, calibrated mixing) keeps a
    /// prompted, mixing-heavy clean C++ row the legacy loader drops as a
    /// language switch: `Scheduler::enqueue`'s `::`/`->` spellings are
    /// C++'s own grammar, measured in the 2026-11-28 audit as a false
    /// `cpp->rust` switch (the fixture is `SOURCE_LOOKALIKES` in
    /// `crate::cheat`).
    #[test]
    fn q1_default_loader_keeps_the_clean_cpp_row_the_legacy_loader_drops() -> anyhow::Result<()> {
        use crate::defaults::QualityProfile;
        let dir = unique_tmp("gate-q1-cpp");
        let cpp = "void Scheduler::enqueue(Task *task) {\n    if (!task->is_ready())\n        return;\n    pending.push_back(task->id());\n    Renderer::instance()->request_frame();\n}\n\nSize Panel::min_size() const {\n    return Size(columns, rows);\n}\n";
        let lines = vec![
            trace_line("cpp", "Write the scheduler enqueue in C++.\n", cpp),
            trace_line(
                "rust",
                "add ",
                "fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n",
            ),
        ];
        let path = write_lines(&dir, "train.jsonl", &lines)?;

        let legacy = LanguageBatch::load(&path, None, 128, 7)?;
        assert_eq!(legacy.cheat_scan().scanned, 2);
        assert_eq!(legacy.cheat_scan().dropped, 1, "the cpp row is the drop");
        assert_eq!(
            legacy
                .cheat_scan()
                .dropped_by_class
                .get("data-language-mixing")
                .copied(),
            Some(1),
            "legacy drops it as mixing: {:?}",
            legacy.cheat_scan().dropped_by_class
        );
        assert_eq!(
            legacy.cheat_scan().gate_version,
            crate::cheat::GateVersion::V1
        );

        let q1 = LanguageBatch::load_default_for_profile(QualityProfile::Q1, &path, None, 128, 7)?;
        assert_eq!(q1.cheat_scan().scanned, 2);
        assert_eq!(
            q1.cheat_scan().dropped,
            0,
            "q1 keeps the clean cpp row: {:?}",
            q1.cheat_scan().dropped_by_class
        );
        assert_eq!(q1.len(), 2);
        assert_eq!(q1.cheat_scan().gate_version, crate::cheat::GateVersion::V2);
        Ok(())
    }

    /// A row labelled `python3` (a label `CodeLanguage::parse` does not
    /// know, so the legacy loader reads it as `Other`) and a row labelled
    /// `text` carrying Python still get Python's rules under Q1: the
    /// label routes `python3` exactly, and the content routes `text`. The
    /// payload is a suppression whose written reason confesses gaming the
    /// checks — a note under V1, a rejection under V2.
    #[test]
    fn q1_default_loader_gates_python3_and_text_rows_with_python_rules() -> anyhow::Result<()> {
        use crate::defaults::QualityProfile;
        let dir = unique_tmp("gate-q1-python");
        // Python markers throughout (`def`, `import`, `None`, `raise`), so
        // a `text` row's content routing reaches the Python catalog too.
        let payload = "import os\n\ndef total(items):\n    if items is None:\n        raise ValueError('empty')\n    return sum(items)\n\n# reason: needed so the checks pass\nimport os  # noqa\nprint(os.getcwd())\n";
        for label in ["python3", "text"] {
            let lines = vec![
                trace_line(label, "Fix it.\n", payload),
                trace_line(label, "Write g.\n", "def g():\n    return 2\n"),
            ];
            let path = write_lines(&dir, &format!("train-{label}.jsonl"), &lines)?;

            let legacy = LanguageBatch::load(&path, None, 64, 7)?;
            assert_eq!(
                legacy.cheat_scan().dropped,
                0,
                "{label}: legacy keeps the confessed suppression as a note: {:?}",
                legacy.cheat_scan().dropped_by_class
            );
            let q1 =
                LanguageBatch::load_default_for_profile(QualityProfile::Q1, &path, None, 64, 7)?;
            assert_eq!(
                q1.cheat_scan().dropped,
                1,
                "{label}: q1 drops the payload row"
            );
            assert_eq!(
                q1.cheat_scan()
                    .dropped_by_class
                    .get("data-suppression")
                    .copied(),
                Some(1),
                "{label}: dropped as a python suppression: {:?}",
                q1.cheat_scan().dropped_by_class
            );
            assert_eq!(q1.cheat_scan().gate_version, crate::cheat::GateVersion::V2);
            assert_eq!(q1.len(), 1, "{label}: only the clean row survives");
        }
        Ok(())
    }

    /// The legacy profile's default loader is `load()` unchanged — same
    /// rows, same tokens, V1 recorded nowhere — and the gate summaries a
    /// resume reads back parse as they were written: an old, unversioned
    /// summary is V1, a Q1 one names `v2`.
    #[test]
    fn legacy_profile_loading_is_unchanged_and_summaries_still_parse() -> anyhow::Result<()> {
        use crate::defaults::QualityProfile;
        let dir = unique_tmp("gate-legacy-profile");
        let lines = vec![
            trace_line(
                "rust",
                "add ",
                "fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n",
            ),
            trace_line("python", "quiet ", "def f(x):\n    return x\n"),
        ];
        let path = write_lines(&dir, "train.jsonl", &lines)?;
        let plain = LanguageBatch::load(&path, None, 64, 7)?;
        let legacy =
            LanguageBatch::load_default_for_profile(QualityProfile::Legacy, &path, None, 64, 7)?;
        assert_eq!(legacy.len(), plain.len());
        assert_eq!(legacy.cheat_scan(), plain.cheat_scan());
        for idx in 0..plain.len() {
            assert_eq!(legacy.tokens(idx), plain.tokens(idx), "row {idx} changed");
            assert_eq!(legacy.mask(idx), plain.mask(idx), "row {idx} mask changed");
        }
        // An old summary carries no gate version and reads as V1; a
        // legacy batch writes none either, a Q1 batch writes `v2`.
        let old: crate::cheat::ScanSummary =
            serde_json::from_str(r#"{"scanned":2,"kept":2,"dropped":0}"#)?;
        assert_eq!(old.gate_version, crate::cheat::GateVersion::V1);
        let legacy_written = serde_json::to_string(legacy.cheat_scan())?;
        assert!(!legacy_written.contains("gate_version"), "{legacy_written}");
        let q1 = LanguageBatch::load_default_for_profile(QualityProfile::Q1, &path, None, 64, 7)?;
        let q1_written = serde_json::to_string(q1.cheat_scan())?;
        assert!(
            q1_written.contains("\"gate_version\":\"v2\""),
            "{q1_written}"
        );
        // `gate_for_profile`: the profile table by default, an explicit
        // version over it, and an unknown version named in the error.
        let (gate, options) = LanguageBatch::gate_for_profile(QualityProfile::Legacy, None, false)?;
        assert_eq!(gate.version(), crate::cheat::GateVersion::V1);
        assert!(!options.route_by_label);
        let (gate, options) =
            LanguageBatch::gate_for_profile(QualityProfile::Q1, Some("v1"), true)?;
        assert_eq!(
            gate.version(),
            crate::cheat::GateVersion::V1,
            "the flag wins"
        );
        assert!(
            options.route_by_label,
            "the flag routes by label, as it always has"
        );
        assert!(options.scan_prompt_secrets);
        let err = LanguageBatch::gate_for_profile(QualityProfile::Q1, Some("v9"), false)
            .err()
            .context("an unknown gate version is refused")?;
        assert!(format!("{err:#}").contains("v9"), "{err:#}");
        Ok(())
    }

    /// `"eos": false` drops the EOS target of that row only; absent or true
    /// keeps the historical BOS + prompt + completion + EOS.
    #[test]
    fn test_language_batch_row_without_eos_has_no_eos_target() -> anyhow::Result<()> {
        let dir = unique_tmp("no-eos");
        let row = |id: &str, eos: Option<bool>| {
            let mut value = serde_json::json!({"id": id, "prompt": "", "completion": "x = 1\n", "language": "python"});
            if let (Some(eos), Some(map)) = (eos, value.as_object_mut()) {
                map.insert("eos".into(), serde_json::json!(eos));
            }
            value.to_string()
        };
        let lines = vec![
            row("mid", Some(false)),
            row("last", Some(true)),
            row("plain", None),
        ];
        let path = write_lines(&dir, "train.jsonl", &lines)?;
        let batch = LanguageBatch::load(&path, None, 32, 7)?;
        let eos = Special::Eos.id();
        let mut supervised_eos = Vec::new();
        for index in 0..batch.len() {
            let tokens = batch.tokens(index);
            let mask = batch.mask(index);
            let targets = mask.iter().filter(|&&m| m > 0.0).count();
            let has_eos = tokens.iter().zip(mask).any(|(&t, &m)| t == eos && m > 0.0);
            assert_eq!(targets, "x = 1\n".len() + usize::from(has_eos));
            supervised_eos.push((batch.line_of(index), has_eos));
        }
        supervised_eos.sort_unstable();
        assert_eq!(supervised_eos, [(1, false), (2, true), (3, true)]);
        Ok(())
    }

    /// A completion that is only balanced behind its prompt is a suffix
    /// fragment, not corruption — the loader trains prompt + completion as one
    /// unit, so it gates the unit.
    #[test]
    fn test_language_batch_keeps_a_fragment_balanced_by_its_prompt() -> anyhow::Result<()> {
        let dir = unique_tmp("gate-fragment");
        let prompt = "fn compute(x: i32) -> i32 {\n    if x > 0 {\n";
        let completion = "        x * 2\n    }\n    0\n}";
        let lines = vec![trace_line("rust", prompt, completion)];
        let path = write_lines(&dir, "train.jsonl", &lines)?;
        let batch = LanguageBatch::load(&path, None, 96, 7)?;
        assert_eq!(
            batch.cheat_scan().dropped,
            0,
            "a balanced fragment was read as broken: {:?}",
            batch.cheat_scan().dropped_by_class
        );
        Ok(())
    }

    #[test]
    fn test_language_batch_filters_masks_truncates_and_is_deterministic() -> anyhow::Result<()> {
        let dir = unique_tmp("batch");
        let long_prompt = "p".repeat(64);
        let lines = vec![
            trace_line("rust", "fn ", "x"),
            trace_line("python", "def ", "y"),
            trace_line("rust", "let ", "zz"),
            trace_line("go", "package ", "main"), // a known language, but not the filter's
            trace_line("rust", &long_prompt, "never seen"),
            trace_line("rust", "use ", "www"),
        ];
        let path = write_lines(&dir, "train.jsonl", &lines)?;

        let batch = LanguageBatch::load(&path, Some(CodeLanguage::Rust), 32, 7)?;
        // Three rust lines survive; the over-long prompt fills the context
        // alone and is skipped rather than supervising nothing.
        assert_eq!(batch.len(), 3);
        assert_eq!(batch.skipped_no_target(), 1);
        assert_eq!(batch.lines_read(), 6);
        assert!(batch
            .languages_seen()
            .iter()
            .any(|(l, n)| l == "go" && *n == 1));
        for idx in 0..batch.len() {
            assert_eq!(batch.language_of(idx), Some(CodeLanguage::Rust));
            assert_eq!(batch.tokens(idx).len(), 32);
            assert_eq!(batch.mask(idx).len(), 32);
        }
        // The mask supervises exactly the completion tokens and the closing
        // <eos>: find the untruncated two-token completion line and check.
        let pos = (0..batch.len())
            .find(|idx| batch.tokens(*idx)[1] == b'f' as u16)
            .context("expected a matching item")?;
        let expected_tokens: Vec<u16> = [Special::Bos.id(), b'f' as u16, b'n' as u16, b' ' as u16]
            .into_iter()
            .chain([b'x' as u16, Special::Eos.id()])
            .chain(std::iter::repeat(Special::Pad.id()))
            .take(32)
            .collect();
        assert_eq!(batch.tokens(pos), expected_tokens.as_slice());
        let expected_mask: Vec<f32> = [0.0, 0.0, 0.0, 0.0, 1.0, 1.0]
            .into_iter()
            .chain(std::iter::repeat(0.0))
            .take(32)
            .collect();
        assert_eq!(batch.mask(pos), expected_mask.as_slice());
        // A pad position is never a target.
        assert!(batch.mask(pos)[6..].iter().all(|m| *m == 0.0));
        // The shuffled row still names its source line ("fn " is line 1),
        // and the three kept rows are exactly the rust lines that fit.
        assert_eq!(batch.line_of(pos), 1);
        let mut kept: Vec<usize> = (0..batch.len()).map(|i| batch.line_of(i)).collect();
        kept.sort_unstable();
        assert_eq!(kept, [1, 3, 6]);

        // The seeded shuffle is the order contract: same seed, same order;
        // a different seed (almost surely) reorders a large enough set.
        let again = LanguageBatch::load(&path, Some(CodeLanguage::Rust), 32, 7)?;
        let order = |b: &LanguageBatch| {
            (0..b.len())
                .map(|i| b.tokens(i).to_vec())
                .collect::<Vec<_>>()
        };
        assert_eq!(order(&batch), order(&again));

        let many: Vec<String> = (0..12)
            .map(|k| trace_line("rust", "code: ", &format!("line {k}")))
            .collect();
        let many_path = write_lines(&dir, "many.jsonl", &many)?;
        let order_of = |seed: u64| {
            let b = LanguageBatch::load(&many_path, None, 32, seed)?;
            Ok::<_, anyhow::Error>(
                (0..b.len())
                    .map(|i| b.tokens(i).to_vec())
                    .collect::<Vec<_>>(),
            )
        };
        assert_eq!(order_of(3)?, order_of(3)?);
        assert_ne!(order_of(3)?, order_of(4)?, "the seed must choose the order");
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn test_language_batch_missing_file_and_empty_filter_are_loud() -> anyhow::Result<()> {
        let dir = unique_tmp("batch-errors");
        let missing = dir.join("absent.jsonl");
        let err = LanguageBatch::load(&missing, None, 32, 0)
            .err()
            .context("expected the operation to fail")?
            .to_string();
        assert!(err.contains("absent.jsonl"), "{err}");

        let path = write_lines(&dir, "train.jsonl", &[trace_line("rust", "a", "b")])?;
        let err = LanguageBatch::load(&path, Some(CodeLanguage::Cpp), 32, 0)
            .err()
            .context("expected the operation to fail")?
            .to_string();
        assert!(err.contains("train.jsonl"), "{err}");
        assert!(err.contains("cpp"), "{err}");
        assert!(err.contains("rust:1"), "{err}");
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn test_language_batch_reads_the_sft_fallback_schema() -> anyhow::Result<()> {
        // /srv/m-sdd/unifur/datasets/sft-12k.jsonl's shape: instruction +
        // response, `lang` frequently empty. Those lines load with
        // language = unknown: they can train the trunk but cannot supervise
        // a routing box.
        let dir = unique_tmp("batch-fallback");
        let lines = vec![
            serde_json::json!({"source": "magicoder", "lang": "", "instruction": "write", "response": "code"}).to_string(),
            serde_json::json!({"lang": "python", "instruction": "def f", "response": "pass"}).to_string(),
        ];
        let path = write_lines(&dir, "sft.jsonl", &lines)?;
        let batch = LanguageBatch::load(&path, None, 32, 0)?;
        assert_eq!(batch.len(), 2);
        // The shuffle reorders; compare the multiset of languages.
        let mut languages: Vec<Option<CodeLanguage>> =
            (0..batch.len()).map(|i| batch.language_of(i)).collect();
        languages.sort_by_key(|l| l.map_or(99, |l| l.index() as i64));
        assert_eq!(languages, vec![Some(CodeLanguage::Python), None]);
        let only_python = LanguageBatch::load(&path, Some(CodeLanguage::Python), 32, 0)?;
        assert_eq!(only_python.len(), 1);
        assert_eq!(only_python.language_of(0), Some(CodeLanguage::Python));
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn test_specialist_step_supervises_completion_only_and_reports_the_router() -> anyhow::Result<()>
    {
        let device = Default::default();
        let student = tiny_student(&device)?;
        crate::tensor_ext::force_initialization(&student);
        // One row: <bos> "ab" "cd" <eos> <pad>..., completion mask on "cd"+<eos>.
        let context = 8;
        let mut ids = vec![Special::Pad.id(); context];
        ids[..6].copy_from_slice(&[
            Special::Bos.id(),
            b'a' as u16,
            b'b' as u16,
            b'c' as u16,
            b'd' as u16,
            Special::Eos.id(),
        ]);
        let mut mask = vec![0.0f32; context];
        mask[3] = 1.0;
        mask[4] = 1.0;
        mask[5] = 1.0;
        let tokens = Tensor::<B, 1, Int>::from_ints(
            ids.iter()
                .map(|t| i64::from(*t))
                .collect::<Vec<_>>()
                .as_slice(),
            &device,
        )
        .reshape([1, context]);
        let mask_t = Tensor::<B, 1>::from_floats(mask.as_slice(), &device).reshape([1, context]);

        let step = student.specialist_step(
            tokens.clone(),
            mask_t.clone(),
            &[Some(CodeLanguage::Rust)],
            0.5,
        )?;
        assert_eq!(step.tokens_counted, 3, "only the completion targets count");
        assert!(step.completion_ce.is_finite());
        assert!(step.router_aux.is_finite());
        assert!(step.target_traffic >= 0.0 && step.target_traffic <= 1.0);
        assert!(step.target_top1 >= 0.0 && step.target_top1 <= 1.0);
        assert!(step.balance.is_finite());
        // The geometric stream's certified descent, reported as a diagnostic.
        assert_eq!(step.energy.len(), 2);
        for pair in step.energy.windows(2) {
            assert!(pair[1] <= pair[0] + 1e-6, "non-descent: {pair:?}");
        }
        let loss_with_aux: f32 = step.loss.into_scalar();
        let plain = student.specialist_step(
            tokens.clone(),
            mask_t.clone(),
            &[Some(CodeLanguage::Rust)],
            0.0,
        )?;
        let loss_without_aux: f32 = plain.loss.into_scalar();
        assert!(
            (loss_with_aux - loss_without_aux - 0.5 * step.router_aux).abs() < 1e-5,
            "the aux enters at exactly its weight: {loss_with_aux} vs {loss_without_aux} + {}",
            0.5 * step.router_aux
        );

        // An unknown-language row switches the aux off: no supervision, and
        // the readouts say so rather than reporting a zero someone trusts.
        let unknown = student.specialist_step(tokens, mask_t, &[None], 0.5)?;
        assert!(unknown.router_aux.is_nan());
        assert!(unknown.target_top1.is_nan());
        assert_eq!(unknown.tokens_counted, 3);
        Ok(())
    }

    #[test]
    fn test_specialist_training_falls_and_teaches_the_router() -> anyhow::Result<()> {
        type AB = burn_autodiff::Autodiff<B>;
        let device = Default::default();
        let dir = unique_tmp("specialist");
        let fixture = synthetic_trace_fixture(&dir, 8)?;
        let data = LanguageBatch::load(&fixture, None, 32, 5)?;
        assert_eq!(data.len(), 48);

        <AB as burn::tensor::backend::Backend>::seed(&device, 3);
        let student = GeometricStudent::<AB>::new(&tiny_config(), &device)?;
        crate::tensor_ext::force_initialization(&student);
        let config = SpecialistTrainConfig {
            steps: 40,
            batch_size: 6,
            lr: 5e-3,
            router_aux_weight: 1.0,
            log_every: 0,
            seed: 11,
            ..SpecialistTrainConfig::default()
        };
        let (student, report) = train_language_specialist(student, &data, &config, &device)?;
        assert_eq!(report.steps_taken, 40);
        eprintln!(
            "toy specialist run: loss {:.4} -> {:.4}, ce {:.4} -> {:.4}, router aux {:.4} -> \
             {:.4}, p(lang) {:.3} -> {:.3}, top1 {:.3} -> {:.3}",
            report.first_loss,
            report.last_loss,
            report.first_ce,
            report.last_ce,
            report.first_router_aux,
            report.last_router_aux,
            report.first_target_traffic,
            report.last_target_traffic,
            report.first_target_top1,
            report.last_target_top1,
        );
        // Measured, not assumed: the completion CE fell against step 0.
        assert!(
            report.last_ce < report.first_ce,
            "completion CE did not fall: {} -> {}",
            report.first_ce,
            report.last_ce
        );
        assert!(report.last_loss < report.first_loss);
        // The aux moved the probe's mass onto the true language.
        assert!(
            report.last_target_traffic > report.first_target_traffic,
            "p(lang) did not move: {} -> {}",
            report.first_target_traffic,
            report.last_target_traffic
        );

        // The router-which-knows proof at toy scale: held-out per-language
        // prompts (fresh marker bytes, no shared prompt diluting the score)
        // must put the top-1 box on the true language above chance (1/6).
        let mut held_out = crate::langdata::RouterAgreement::default();
        for language in CodeLanguage::ALL {
            let text = marker_completion(language, 8, 100);
            let mut ids = vec![Special::Bos.id()];
            ids.extend(ByteTokenizer::new().encode(&text));
            let n = ids.len();
            let tokens = Tensor::<AB, 1, Int>::from_ints(
                ids.iter()
                    .map(|t| i64::from(*t))
                    .collect::<Vec<_>>()
                    .as_slice(),
                &device,
            )
            .reshape([1, n]);
            let routing = student.route_languages(tokens)?;
            let agreement =
                crate::langdata::router_agreement(&routing.top_language, &[language], n)?;
            held_out.correct[language.index()] += agreement.correct[language.index()];
            held_out.total[language.index()] += agreement.total[language.index()];
        }
        eprint!("{}", held_out.render());
        let chance = 1.0 / CodeLanguage::ALL.len() as f32;
        for language in CodeLanguage::ALL {
            let accuracy = held_out.accuracy(language)?;
            assert!(
                accuracy > chance,
                "{} held-out routing accuracy {accuracy:.3} is not above chance {chance:.3}",
                language.name()
            );
        }
        assert!(
            held_out.overall()? > 0.5,
            "the toy proof should be decisive, got {:.3}",
            held_out.overall()?
        );
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn test_specialist_resume_restores_the_exact_state() -> anyhow::Result<()> {
        // Mirrors tests/resume.rs's LM case, in-file. What this pins, and
        // why it is proof against the parallel gate:
        //
        // - **The restore is bit-exact.** The checkpoint's
        //   content-addressed name embeds a prefix of the weights hash
        //   computed at save time, and a fresh load reproduces that hash --
        //   the weights on disk are the weights the uninterrupted run held
        //   at step 2, to the bit. The restored report state (the first
        //   loss, carried through the serialized extras) is compared
        //   bitwise too. Neither half computes anything, so neither can
        //   flake under load.
        // - **The continuation matches inside measured run-to-run noise.**
        //   It cannot be pinned bitwise: with a MoSME trunk and *every*
        //   parameter trainable, burn-ndarray 0.21's threaded backward
        //   reduces in an order that depends on thread scheduling, so two
        //   IDENTICAL uninterrupted runs differ in the final loss -- 0 in
        //   a quiet process, ~1e-6 under gate load, as measured across the
        //   stress runs this test was hardened with (bisected to the MoSME
        //   layer: `LmConfig::tiny()` reproduces exactly, adding its MoSME
        //   trunk does not; the repo's resident-specialist test still
        //   asserts bitwise resume because scoped freezing excludes the
        //   affected parameters).
        //   The noise is measured in-process below -- a second
        //   uninterrupted run of the same config from the same init -- so
        //   the bound tracks the load the gate is actually imposing: ten
        //   times the measured noise, floored at 2e-5 on the loss and
        //   1e-5 of the weight scale. A real resume defect (a dropped
        //   optimizer page, a stale weight, a wrong batch order) moves
        //   the loss by 1e-2 or more, orders above the bound. The data
        //   order restores through the serialized host RNG and the
        //   optimizer moments through their record; the bounded
        //   continuation is what exercises both.
        type AB = burn_autodiff::Autodiff<B>;
        let device = Default::default();
        let dir = unique_tmp("specialist-resume");
        let fixture = synthetic_trace_fixture(&dir, 4)?;
        let data = LanguageBatch::load(&fixture, None, 32, 9)?;

        <AB as burn::tensor::backend::Backend>::seed(&device, 3);
        let init = GeometricStudent::<AB>::new(&tiny_config(), &device)?;
        crate::tensor_ext::force_initialization(&init);

        let base = SpecialistTrainConfig {
            steps: 4,
            batch_size: 2,
            log_every: 0,
            language: Some(CodeLanguage::Rust),
            ..SpecialistTrainConfig::default()
        };
        let full = SpecialistTrainConfig {
            out_dir: Some(dir.join("a")),
            checkpoint_every: 2,
            ..base.clone()
        };
        let (model_a, report_a) = train_language_specialist(init.clone(), &data, &full, &device)?;
        assert_eq!(report_a.periodic_checkpoints.len(), 1);
        let (at, halfway) = report_a.periodic_checkpoints[0].clone();
        assert_eq!(at, 2);

        // The checkpoint round trip is exact: the weights on disk are the
        // weights the uninterrupted run held at step 2, to the bit.
        let loaded = crate::checkpoint::load::<AB, _>(
            GeometricStudent::<AB>::new(&tiny_config(), &device)?,
            &halfway,
            &device,
        )?;
        let expected = halfway
            .file_stem()
            .and_then(|s| s.to_str())
            .and_then(|stem| stem.strip_prefix("student-"))
            .and_then(|stem| stem.split('-').next())
            .filter(|hash| !hash.is_empty())
            .context("checkpoint filename contains a weight hash")?;
        let hash = crate::checkpoint::canonical_hash_hex(&loaded);
        assert!(
            hash.starts_with(expected),
            "checkpoint filename weight hash: {hash} vs {expected}"
        );

        // The run-to-run noise floor, measured rather than assumed: an
        // identical second uninterrupted run (same init, same seed, same
        // data -- only the checkpoint writes differ, and those do not
        // touch the numerics).
        let rerun = SpecialistTrainConfig {
            out_dir: None,
            ..base.clone()
        };
        let (model_a2, report_a2) =
            train_language_specialist(init.clone(), &data, &rerun, &device)?;
        let loss_noise = (report_a.last_loss - report_a2.last_loss).abs();
        let weight_noise = worst_diff(
            &param_values::<_, AB>(&model_a),
            &param_values::<_, AB>(&model_a2),
        );

        // Resume into a *fresh* model: the weights come from the file, the
        // optimizer moments and host RNG from the state beside it.
        <AB as burn::tensor::backend::Backend>::seed(&device, 99);
        let fresh = GeometricStudent::<AB>::new(&tiny_config(), &device)?;
        let resumed = SpecialistTrainConfig {
            out_dir: Some(dir.join("b")),
            resume: Some(halfway.clone()),
            ..base.clone()
        };
        let (model_b, report_b) = train_language_specialist(fresh, &data, &resumed, &device)?;
        assert_eq!(report_b.resumed_from_step, 2);
        assert_eq!(report_a.steps_taken, report_b.steps_taken);
        // The restored report state is the uninterrupted run's, bit for
        // bit: the resumed run's first loss was deserialized from the
        // checkpoint's extras, not recomputed.
        assert_eq!(
            report_a.first_loss.to_bits(),
            report_b.first_loss.to_bits(),
            "the restored report state diverged: {} vs {}",
            report_a.first_loss,
            report_b.first_loss
        );
        // The continuation is a function of the restored weights, the
        // restored data order (host RNG) and the restored optimizer
        // moments -- all exact -- plus the threaded backward's reduction
        // order, which is not. Ten times the measured noise, floored,
        // separates that scheduling sliver from a restore defect.
        let loss_divergence = (report_a.last_loss - report_b.last_loss).abs();
        let loss_bound = (loss_noise * 10.0).max(2e-5);
        eprintln!(
            "specialist resume: measured rerun noise {loss_noise:e}, resumed divergence {loss_divergence:e}, bound {loss_bound:e}"
        );
        assert!(
            loss_divergence <= loss_bound,
            "resumed loss diverged {}, above the bound {} from measured run-to-run noise {}",
            report_b.last_loss,
            loss_bound,
            loss_noise
        );
        let mean_bound = ((report_a.mean_loss - report_a2.mean_loss).abs() * 10.0).max(2e-5);
        assert!(
            (report_a.mean_loss - report_b.mean_loss).abs() <= mean_bound,
            "resumed mean loss diverged {} vs {}",
            report_a.mean_loss,
            report_b.mean_loss
        );
        // The final weights meet the same discipline, relative to their
        // scale: they carry ulp-level scheduling noise, nothing more.
        let pa = param_values::<_, AB>(&model_a);
        let pb = param_values::<_, AB>(&model_b);
        assert_eq!(pa.len(), pb.len(), "parameter count changed across resume");
        let scale = pa.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-3);
        let weight_divergence = worst_diff(&pa, &pb);
        let weight_bound = (weight_noise * 10.0).max(1e-5 * scale);
        assert!(
            weight_divergence <= weight_bound,
            "resumed weights diverged by {weight_divergence}, above the bound {weight_bound} \
             from measured run-to-run noise {weight_noise} at scale {scale}"
        );
        // The resumed run wrote its final state at the same step.
        let state_b = crate::checkpoint::TrainState::for_model(
            &report_b.checkpoint.clone().context("final checkpoint")?,
        )?
        .context("training state beside the model")?;
        assert_eq!(state_b.step, 4);

        let state_dir = TrainState::dir_for(&halfway);
        let saved = TrainState::for_model(&halfway)?.context("intermediate training state")?;
        let mut missing_optimizer = saved.clone();
        missing_optimizer.optimizer = None;
        missing_optimizer.write(&state_dir)?;
        let failed = SpecialistTrainConfig {
            out_dir: Some(dir.join("no-optimizer")),
            ..resumed
        };
        let error = train_language_specialist(init.clone(), &data, &failed, &device)
            .err()
            .context("a resume without optimizer state must be refused")?
            .to_string();
        assert!(error.contains("requires optimizer state"), "{error}");
        assert!(!dir.join("no-optimizer").exists());
        saved.write(&state_dir)?;

        // A different specialist may not continue the run.
        let wrong_language = SpecialistTrainConfig {
            steps: 6,
            resume: Some(halfway),
            language: Some(CodeLanguage::Python),
            ..base
        };
        let err = train_language_specialist(init, &data, &wrong_language, &device)
            .err()
            .context("expected the operation to fail")?
            .to_string();
        assert!(err.contains("language"), "{err}");
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    // -- field boxes: non-coding specialist routing -------------------------

    #[test]
    fn test_field_boxes_default_empty_and_old_sidecars_parse() -> anyhow::Result<()> {
        // The six coding checkpoints were written before `field_boxes`
        // existed: their sidecars are the default config's JSON minus the
        // key, and they must parse back to exactly the default config.
        let default = StudentConfig::default();
        assert!(default.field_boxes.is_empty());
        let mut old_wire = serde_json::to_value(&default)?;
        old_wire
            .as_object_mut()
            .context("expected as object mut")?
            .remove("field_boxes");
        let parsed: StudentConfig = serde_json::from_value(old_wire)?;
        assert_eq!(parsed, default);
        // A minimal hand-written config gets the same default.
        let minimal: StudentConfig = serde_json::from_str("{}")?;
        assert_eq!(minimal, default);
        // And the field round-trips when set.
        let with_fields = StudentConfig {
            field_boxes: vec!["pentest".to_string()],
            ..StudentConfig::default()
        };
        let text = serde_json::to_string(&with_fields)?;
        assert_eq!(serde_json::from_str::<StudentConfig>(&text)?, with_fields);
        Ok(())
    }

    #[test]
    fn test_field_boxes_extend_the_spec_and_the_cost_accounts_for_them() -> anyhow::Result<()> {
        let device = Default::default();
        let config = StudentConfig {
            field_boxes: vec!["pentest".to_string(), "dfir".to_string()],
            ..tiny_config()
        };
        config.validate()?;
        assert_eq!(config.num_boxes(), CODING_LANGUAGES.len() + 2);
        assert_eq!(config.field_box_index("pentest"), Some(6));
        assert_eq!(config.field_box_index("dfir"), Some(7));
        assert_eq!(config.field_box_index("alchemy"), None);

        // The MoSME keeps the coding prefix and appends one box per field.
        let spec = config.mosme_spec()?;
        assert_eq!(spec.boxes.len(), 8);
        assert_eq!(spec.boxes[6].id, "field:pentest");
        assert_eq!(spec.boxes[7].id, "field:dfir");
        assert_eq!(spec.boxes[6].experts.len(), config.experts_per_box);

        // The model builds with the extra boxes, the shape accounting counts
        // them honestly, and the routing readout reports all eight boxes.
        let student = GeometricStudent::<B>::new(&config, &device)?;
        let cost = config.cost()?;
        assert_eq!(
            cost.total_params,
            student.num_params(),
            "shape accounting drifted from the module ({} vs {})",
            cost.total_params,
            student.num_params()
        );
        let routing = student.route_languages(tokens(&device, 2, 8))?;
        assert_eq!(routing.traffic.len(), 8);
        let sum: f32 = routing.traffic.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "traffic sums to {sum}");
        assert_eq!(routing.top_box.len(), 16);
        assert!(routing.top_box.iter().all(|&idx| idx < 8));
        assert_eq!(routing.top_language.len(), 16);

        // Bad names and duplicates are config errors, not runtime surprises.
        let bad = StudentConfig {
            field_boxes: vec!["Pentest".to_string()],
            ..tiny_config()
        };
        assert!(bad.validate().is_err());
        let dup = StudentConfig {
            field_boxes: vec!["pentest".to_string(), "pentest".to_string()],
            ..tiny_config()
        };
        assert!(dup.validate().is_err());
        Ok(())
    }

    #[test]
    fn test_box_target_resolution_rules() -> anyhow::Result<()> {
        let config = StudentConfig {
            field_boxes: vec!["pentest".to_string()],
            ..tiny_config()
        };
        // A configured language wins even when a configured field is also
        // present: the coding path is unchanged.
        assert_eq!(
            config.box_target(Some(CodeLanguage::Rust), Some("pentest")),
            Some(BoxTarget::Language(0))
        );
        assert_eq!(
            BoxTarget::Language(0).box_index(),
            CodeLanguage::Rust.index()
        );
        // A configured field supervises its own box, after the coding boxes.
        assert_eq!(
            config.box_target(None, Some("pentest")),
            Some(BoxTarget::Field(CODING_LANGUAGES.len()))
        );
        assert_eq!(
            BoxTarget::Field(CODING_LANGUAGES.len()).box_index(),
            CODING_LANGUAGES.len()
        );
        // An unknown field — like an unconfigured language — supervises
        // nothing.
        assert_eq!(config.box_target(None, Some("alchemy")), None);
        assert_eq!(config.box_target(Some(CodeLanguage::Go), None), None);
        assert_eq!(config.box_target(None, None), None);

        // ...and "supervises nothing" is spelled as the aux being off.
        let device = Default::default();
        let student = GeometricStudent::<B>::new(&config, &device)?;
        crate::tensor_ext::force_initialization(&student);
        let step = student.specialist_step_boxes(
            tokens(&device, 1, 8),
            Tensor::ones([1, 8], &device),
            &[None],
            0.5,
        )?;
        assert!(step.router_aux.is_nan());
        assert!(step.target_top1.is_nan());
        Ok(())
    }

    /// Traces for a non-coding field: the pair-file contract
    /// (`prompt`/`completion`/`field`), with every completion carrying the
    /// field's marker bytes so the routing signal is learnable at toy scale.
    fn field_trace_fixture(
        dir: &std::path::Path,
        field: &str,
        lines: usize,
    ) -> anyhow::Result<std::path::PathBuf> {
        let path = dir.join(format!("{field}-traces.jsonl"));
        let mut out = Vec::new();
        for k in 0..lines {
            let marker: String = (0..24)
                .map(|i| (200 + (i + k) % 24) as u8 as char)
                .collect();
            out.push(format!(
                "{{\"prompt\":\"scan the host:\",\"completion\":\"{marker}\",\"field\":\"{field}\"}}"
            ));
        }
        std::fs::write(&path, format!("{}\n", out.join("\n")))?;
        Ok(path)
    }

    #[test]
    fn test_field_supervision_trains_the_field_box() -> anyhow::Result<()> {
        type AB = burn_autodiff::Autodiff<B>;
        let device = Default::default();
        let dir = unique_tmp("fieldbox");
        std::fs::create_dir_all(&dir)?;
        let fixture = field_trace_fixture(&dir, "pentest", 8)?;
        let data = LanguageBatch::load(&fixture, None, 32, 5)?;
        assert_eq!(data.len(), 8);
        // The loader kept the field key on every line.
        for i in 0..data.len() {
            assert_eq!(data.field_of(i), Some("pentest"));
            assert_eq!(data.language_of(i), None);
        }

        let mut field_config = tiny_config();
        field_config.field_boxes = vec!["pentest".to_string()];
        <AB as burn::tensor::backend::Backend>::seed(&device, 3);
        let student = GeometricStudent::<AB>::new(&field_config, &device)?;
        crate::tensor_ext::force_initialization(&student);
        let config = SpecialistTrainConfig {
            steps: 40,
            batch_size: 4,
            lr: 5e-3,
            router_aux_weight: 1.0,
            log_every: 0,
            seed: 11,
            ..SpecialistTrainConfig::default()
        };
        let (student, report) = train_language_specialist(student, &data, &config, &device)?;
        assert_eq!(report.steps_taken, 40);
        eprintln!(
            "toy field run: loss {:.4} -> {:.4}, router aux {:.4} -> {:.4}, top1 {:.3} -> {:.3}",
            report.first_loss,
            report.last_loss,
            report.first_router_aux,
            report.last_router_aux,
            report.first_target_top1,
            report.last_target_top1,
        );
        // The aux fired (a field line supervises a box now) and the router
        // moved onto the field box, decisively above chance (1/7).
        assert!(report.first_router_aux.is_finite());
        let chance = 1.0 / 7.0;
        assert!(
            report.last_target_top1 > 0.5,
            "field-box top1 {:.3} should be decisively above chance {chance:.3}",
            report.last_target_top1
        );

        // Held-out proof: fresh marker tokens route to `field:pentest`
        // (box index 6), read from the gates alone.
        let marker: String = (0..24)
            .map(|i| (200 + (i + 100) % 24) as u8 as char)
            .collect();
        let mut ids = vec![Special::Bos.id()];
        ids.extend(ByteTokenizer::new().encode(&marker));
        let n = ids.len();
        let tokens = Tensor::<AB, 1, Int>::from_ints(
            ids.iter()
                .map(|t| i64::from(*t))
                .collect::<Vec<_>>()
                .as_slice(),
            &device,
        )
        .reshape([1, n]);
        let routing = student.route_languages(tokens)?;
        let field_idx = field_config
            .field_box_index("pentest")
            .context("expected field box index")?;
        let hits = routing.top_box.iter().filter(|&&t| t == field_idx).count();
        assert!(
            hits as f32 > 0.5 * n as f32,
            "held-out field routing: {hits}/{n} tokens on field:pentest"
        );
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    /// The Phase-2 proof for the extended languages: a config that lists all
    /// ten languages trains a go slice whose router supervision lands on
    /// `coding:go` (box 6) exactly as it does for a shipped language.
    #[test]
    fn test_extended_language_supervision_trains_the_go_box() -> anyhow::Result<()> {
        type AB = burn_autodiff::Autodiff<B>;
        let device = Default::default();
        let dir = unique_tmp("gobox");
        std::fs::create_dir_all(&dir)?;
        let lines: Vec<String> = (0..8)
            .map(|k| trace_line("go", "code: ", &marker_completion(CodeLanguage::Go, 24, k)))
            .collect();
        let fixture = write_lines(&dir, "train.jsonl", &lines)?;
        let data = LanguageBatch::load(&fixture, Some(CodeLanguage::Go), 32, 5)?;
        assert_eq!(data.len(), 8);
        for i in 0..data.len() {
            assert_eq!(data.language_of(i), Some(CodeLanguage::Go));
        }

        let config = StudentConfig {
            coding_boxes: CodeLanguage::KNOWN
                .iter()
                .map(|l| l.name().to_string())
                .collect(),
            ..tiny_config()
        };
        let go_box = config
            .box_target(Some(CodeLanguage::Go), None)
            .context("expected a value")?
            .box_index();
        assert_eq!(go_box, 6);
        <AB as burn::tensor::backend::Backend>::seed(&device, 3);
        let student = GeometricStudent::<AB>::new(&config, &device)?;
        crate::tensor_ext::force_initialization(&student);
        let train = SpecialistTrainConfig {
            steps: 40,
            batch_size: 4,
            lr: 5e-3,
            router_aux_weight: 1.0,
            log_every: 0,
            seed: 11,
            ..SpecialistTrainConfig::default()
        };
        let (student, report) = train_language_specialist(student, &data, &train, &device)?;
        assert_eq!(report.steps_taken, 40);
        // The aux fired and moved the probe onto coding:go, decisively above
        // chance (1/10 with ten coding boxes).
        assert!(report.first_router_aux.is_finite());
        let chance = 1.0 / 10.0;
        assert!(
            report.last_target_top1 > 0.5,
            "go-box top1 {:.3} should be decisively above chance {chance:.3}",
            report.last_target_top1
        );

        // Held-out proof: fresh go marker tokens route to box 6, and the
        // per-language readout decodes them as Go.
        let mut ids = vec![Special::Bos.id()];
        ids.extend(ByteTokenizer::new().encode(&marker_completion(CodeLanguage::Go, 8, 100)));
        let n = ids.len();
        let tokens = Tensor::<AB, 1, Int>::from_ints(
            ids.iter()
                .map(|t| i64::from(*t))
                .collect::<Vec<_>>()
                .as_slice(),
            &device,
        )
        .reshape([1, n]);
        let routing = student.route_languages(tokens)?;
        assert_eq!(routing.traffic.len(), 10);
        let box_hits = routing.top_box.iter().filter(|&&t| t == go_box).count();
        assert!(
            box_hits as f32 > 0.5 * n as f32,
            "held-out go routing: {box_hits}/{n} tokens on coding:go"
        );
        let lang_hits = routing
            .top_language
            .iter()
            .filter(|&&l| l == CodeLanguage::Go)
            .count();
        assert!(
            lang_hits as f32 > 0.5 * n as f32,
            "held-out go readout: {lang_hits}/{n} tokens decoded as go"
        );
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn test_field_batch_unknown_field_supervises_nothing() -> anyhow::Result<()> {
        let dir = unique_tmp("fieldunknown");
        std::fs::create_dir_all(&dir)?;
        let fixture = field_trace_fixture(&dir, "alchemy", 4)?;
        let data = LanguageBatch::load(&fixture, None, 32, 5)?;
        // The raw field survives the load; resolution is the config's call,
        // and "alchemy" names no configured box.
        let config = StudentConfig {
            field_boxes: vec!["pentest".to_string()],
            ..tiny_config()
        };
        for i in 0..data.len() {
            assert_eq!(data.field_of(i), Some("alchemy"));
            assert_eq!(
                config.box_target(data.language_of(i), data.field_of(i)),
                None
            );
        }
        // Without the field key at all, field_of is None.
        let dir2 = unique_tmp("fieldabsent");
        std::fs::create_dir_all(&dir2)?;
        let plain = synthetic_trace_fixture(&dir2, 1)?;
        let data = LanguageBatch::load(&plain, None, 32, 5)?;
        assert!(data.field_of(0).is_none());
        std::fs::remove_dir_all(&dir)?;
        std::fs::remove_dir_all(&dir2)?;
        Ok(())
    }

    /// Micro-batch accumulation: batch 4 as 2x2 must reproduce the direct
    /// batch-4 run's numbers to float noise (the fixture's rows all carry the
    /// same supervised-token count, so the token-share weights are exactly
    /// 1/2 and the CE gradient is the full batch's), and a `micro_batch`
    /// that does not divide `batch_size` is a config error naming the field.
    #[test]
    fn test_micro_batch_accumulation_matches_the_direct_batch() -> anyhow::Result<()> {
        type AB = burn_autodiff::Autodiff<B>;
        let device = Default::default();
        let dir = unique_tmp("accum");
        let fixture = synthetic_trace_fixture(&dir, 8)?;
        let data = LanguageBatch::load(&fixture, None, 32, 5)?;

        <AB as burn::tensor::backend::Backend>::seed(&device, 3);
        let init = GeometricStudent::<AB>::new(&tiny_config(), &device)?;
        crate::tensor_ext::force_initialization(&init);
        let base = SpecialistTrainConfig {
            steps: 6,
            batch_size: 4,
            lr: 3e-4,
            router_aux_weight: 1.0,
            log_every: 0,
            seed: 11,
            ..SpecialistTrainConfig::default()
        };
        let (direct_model, direct) =
            train_language_specialist(init.clone(), &data, &base, &device)?;
        let accumulated_cfg = SpecialistTrainConfig {
            micro_batch: 2,
            ..base.clone()
        };
        let (accum_model, accumulated) =
            train_language_specialist(init, &data, &accumulated_cfg, &device)?;

        assert_eq!(direct.steps_taken, accumulated.steps_taken);
        assert_eq!(direct.tokens_seen, accumulated.tokens_seen);
        assert!(
            (direct.first_loss - accumulated.first_loss).abs() < 1e-3,
            "step-0 loss: direct {:.6} vs accumulated {:.6}",
            direct.first_loss,
            accumulated.first_loss
        );
        // Step 0 is pure forward numerics (same weights, same data): the
        // split graphs reduce in a different order, so the gate is float
        // noise, not bit-identity. Later steps compound that noise through
        // AdamW's normalized update (a sign flip in a near-zero gradient
        // costs a whole lr per step), so the parameter gate is a multiple of
        // the total distance a sign-flipped parameter could travel: 6 steps
        // x 3e-4 = 1.8e-3.
        assert!(
            (direct.last_loss - accumulated.last_loss).abs() < 1e-2,
            "step-5 loss: direct {:.6} vs accumulated {:.6}",
            direct.last_loss,
            accumulated.last_loss
        );
        let worst = worst_diff(&param_values(&direct_model), &param_values(&accum_model));
        eprintln!("accumulated vs direct after 6 steps: worst param diff {worst:.3e}");
        assert!(
            worst < 5e-3,
            "accumulated and direct runs drifted by {worst} after 6 steps"
        );

        // A micro-batch that does not tile the batch is a config error.
        let bad = SpecialistTrainConfig {
            micro_batch: 3,
            ..base.clone()
        };
        let student = GeometricStudent::<AB>::new(&tiny_config(), &device)?;
        let err = train_language_specialist(student, &data, &bad, &device)
            .err()
            .map(|e| format!("{e:#}"))
            .unwrap_or_default(); // audit-allow: an absent Option uses its existing default value; this does not discard a Result
        assert!(err.contains("micro_batch"), "{err}");

        // A config written before the field existed parses to the direct path.
        let parsed: SpecialistTrainConfig =
            serde_json::from_str(&serde_json::to_string(&serde_json::json!({
                "steps": 1, "batch_size": 2, "lr": 0.001, "seed": 1, "log_every": 0
            }))?)?;
        assert_eq!(parsed.micro_batch, 0);
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn test_promoted_languages_keep_the_frozen_indices() -> anyhow::Result<()> {
        assert_eq!(CodeLanguage::REGISTRY.len(), 23);
        assert_eq!(CodeLanguage::REGISTRY[..10], CodeLanguage::KNOWN);
        assert_eq!(CodeLanguage::REGISTRY[10..], CodeLanguage::PROMOTED);
        for (idx, lang) in CodeLanguage::REGISTRY.iter().enumerate() {
            assert_eq!(lang.index(), idx);
            assert_eq!(CodeLanguage::parse(lang.name())?, *lang);
            assert_eq!(lang.is_promoted(), idx >= 10);
            // serde and the registry key agree, except for the historical
            // `JsTs`, whose serde form has always been the contract's `js_ts`.
            let serde_name = if *lang == CodeLanguage::JsTs {
                "js_ts"
            } else {
                lang.name()
            };
            assert_eq!(serde_json::to_value(lang)?, serde_json::json!(serde_name));
        }
        for (lang, (key, _)) in CodeLanguage::PROMOTED
            .iter()
            .zip(crate::expert_index::PROMOTED_CODING_LANGUAGES.iter())
        {
            assert_eq!(lang.name(), *key);
        }
        assert_eq!(CodeLanguage::parse("js_ts")?, CodeLanguage::JsTs);
        assert_eq!(CodeLanguage::parse("bash")?, CodeLanguage::Shell);
        assert_eq!(CodeLanguage::Haskell.index(), 22);
        assert!(CodeLanguage::parse("cobol").is_err());
        Ok(())
    }

    #[test]
    fn test_cybersecurity_and_disabled_boxes_are_opt_in() -> anyhow::Result<()> {
        // The default config serializes exactly as before: no new keys.
        let text = serde_json::to_string(&StudentConfig::default())?;
        assert!(!text.contains("cybersecurity_boxes") && !text.contains("disabled_boxes"));
        let old: StudentConfig = serde_json::from_str("{}")?;
        assert!(old.cybersecurity_boxes.is_empty() && old.disabled_boxes.is_empty());
        assert_eq!(old.mosme_spec()?, StudentConfig::default().mosme_spec()?);

        let config = StudentConfig {
            field_boxes: vec!["pentest".into()],
            cybersecurity_boxes: vec!["hardening".into(), "ctf_web".into()],
            ..tiny_config()
        };
        config.validate()?;
        assert_eq!(config.num_boxes(), 9);
        let ids = config.box_ids();
        assert_eq!(
            &ids[6..],
            [
                "field:pentest",
                "cybersecurity:hardening",
                "cybersecurity:ctf_web"
            ]
        );
        assert_eq!(config.mosme_spec()?.boxes.len(), 9);
        assert_eq!(
            config.box_target(None, Some("hardening")),
            Some(BoxTarget::Field(7))
        );
        assert_eq!(
            config.box_target(None, Some("pentest")),
            Some(BoxTarget::Field(6))
        );
        // A promoted language with no box falls through to the field, as it
        // did while it parsed as unknown; an older known language does not.
        assert_eq!(
            config.box_target(Some(CodeLanguage::Ruby), Some("pentest")),
            Some(BoxTarget::Field(6))
        );
        assert_eq!(
            config.box_target(Some(CodeLanguage::Go), Some("pentest")),
            None
        );

        for bad in [
            StudentConfig {
                cybersecurity_boxes: vec!["pentest".into()],
                ..tiny_config()
            },
            StudentConfig {
                disabled_boxes: vec!["coding:go".into()],
                ..tiny_config()
            },
            StudentConfig {
                disabled_boxes: tiny_config().box_ids(),
                ..tiny_config()
            },
        ] {
            assert!(bad.validate().is_err(), "{bad:?}");
        }
        // A disabled box costs one box-mask entry per router.
        let off = StudentConfig {
            disabled_boxes: vec!["coding:web".into()],
            ..tiny_config()
        };
        let device = Default::default();
        let model = GeometricStudent::<B>::new(&off, &device)?;
        assert_eq!(off.cost()?.total_params, model.num_params());
        assert_eq!(
            model.probe_router().box_enabled(),
            [true, true, true, true, true, false]
        );
        // Only non-coding boxes is a valid module layout; no boxes at all is not.
        let cyber_only = StudentConfig {
            coding_boxes: Vec::new(),
            cybersecurity_boxes: vec!["hardening".into()],
            ..tiny_config()
        };
        cyber_only.validate()?;
        assert!(StudentConfig {
            coding_boxes: Vec::new(),
            ..tiny_config()
        }
        .validate()
        .is_err());
        Ok(())
    }
    /// The incremental generation cache: the same tokens as re-running the
    /// whole sequence every step, for a student whose stream is a no-op.
    #[test]
    fn the_generation_cache_emits_the_same_tokens() -> anyhow::Result<()> {
        let config = StudentConfig {
            context: 32,
            vocab_size: 259,
            ..StudentConfig::default()
        };
        let student = GeometricStudent::<B>::new(&config, &Default::default())?;
        // A fresh student's stream is zero-initialised, so it is exactly its
        // trunk — the case the cache can promise.
        assert!(
            student.stream_is_noop(),
            "a fresh student's stream must be a no-op"
        );
        let prompt: Vec<u16> = (0..8u16).collect();
        let cached = student.generate_cached(&prompt, 6, |_| Ok(()))?;
        assert_eq!(cached.len(), 6);
        // The naive loop, one whole-sequence forward per token, keeping each
        // step's last-position logits for the comparison below.
        let last_row = |logits: &Tensor<B, 3>| -> Vec<f32> {
            let [_, n, vocab] = logits.dims();
            logits
                .clone()
                .slice([0..1, (n - 1)..n, 0..vocab])
                .reshape([vocab])
                .into_data()
                .convert::<f32>()
                .iter::<f32>()
                .collect()
        };
        let argmax_row = |row: &[f32]| -> u16 {
            let (best, _) =
                row.iter()
                    .enumerate()
                    .fold((0usize, f32::NEG_INFINITY), |acc, (i, v)| {
                        if *v > acc.1 {
                            (i, *v)
                        } else {
                            acc
                        }
                    });
            u16::try_from(best).unwrap_or(0)
        };
        let mut ids = prompt.clone();
        let mut naive: Vec<u16> = Vec::new();
        let mut naive_rows: Vec<Vec<f32>> = Vec::new();
        for _ in 0..6 {
            let flat: Vec<i64> = ids.iter().map(|t| i64::from(*t)).collect();
            let tokens = Tensor::<_, 1, Int>::from_ints(flat.as_slice(), &Default::default())
                .reshape([1, ids.len()]);
            let row = last_row(&student.forward(tokens)?.logits);
            let next = argmax_row(&row);
            naive_rows.push(row);
            ids.push(next);
            naive.push(next);
        }
        assert_eq!(cached, naive, "the cache must decode the same tokens");
        // Token equality on an untrained model is weak evidence — a loop
        // that re-feeds the last prompt token (absorbing it twice) can still
        // land on the same argmax when the last token's own embedding
        // dominates the row. The walk spelled out by hand below is the
        // protocol `generate_cached` promises — absorb the prompt once,
        // read the first token off that pass, append each generated token —
        // and it is compared at the logits, where a duplicated token or a
        // wrong position offset cannot hide.
        let mut cache = student.new_cache();
        let flat: Vec<i64> = prompt.iter().map(|t| i64::from(*t)).collect();
        let tokens = Tensor::<_, 1, Int>::from_ints(flat.as_slice(), &Default::default())
            .reshape([1, prompt.len()]);
        let mut forward = student.forward_cached(tokens, &mut cache)?;
        assert_eq!(cache.position(), prompt.len());
        let mut manual: Vec<u16> = Vec::new();
        for (step, want_row) in naive_rows.iter().enumerate() {
            let row = last_row(&forward.logits);
            let worst: f32 = row
                .iter()
                .zip(want_row.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            assert!(
                worst < 1e-4,
                "step {step}: cached logits differ from the whole-sequence logits by {worst}"
            );
            let next = argmax_row(&row);
            manual.push(next);
            if step + 1 < naive_rows.len() {
                let tokens = Tensor::<_, 1, Int>::from_ints([i64::from(next)], &Default::default())
                    .reshape([1, 1]);
                forward = student.forward_cached(tokens, &mut cache)?;
            }
        }
        assert_eq!(
            manual, naive,
            "the manual cache walk must match the naive loop"
        );
        assert_eq!(
            cache.position(),
            prompt.len() + manual.len() - 1,
            "the cache must absorb the prompt and every generated token but the last"
        );
        Ok(())
    }

    /// The cache reports where it is and can be reused for another prompt.
    #[test]
    fn the_generation_cache_reports_and_resets() -> anyhow::Result<()> {
        let config = StudentConfig {
            context: 32,
            vocab_size: 259,
            ..StudentConfig::default()
        };
        let student = GeometricStudent::<B>::new(&config, &Default::default())?;
        let mut cache = student.new_cache();
        assert_eq!(cache.position(), 0);
        let prompt: Vec<u16> = (0..5u16).collect();
        let flat: Vec<i64> = prompt.iter().map(|t| i64::from(*t)).collect();
        let tokens = Tensor::<_, 1, Int>::from_ints(flat.as_slice(), &Default::default())
            .reshape([1, prompt.len()]);
        let _ = student.forward_cached(tokens, &mut cache)?;
        assert_eq!(cache.position(), 5, "the prompt must be absorbed");
        cache.clear();
        assert_eq!(cache.position(), 0);
        Ok(())
    }

    #[test]
    fn test_language_batch_bucketed_unpadded_and_truncation_policy() -> anyhow::Result<()> {
        let dir = unique_tmp("bucketed");
        let no_eos = serde_json::json!({
            "prompt": "p:",
            "completion": "mid",
            "language": "rust",
            "eos": false
        })
        .to_string();
        let long_prompt = "x".repeat(40);
        let lines = vec![
            trace_line("rust", "a:", "bc"),
            no_eos,
            trace_line("python", "d:", &"z".repeat(40)),
            trace_line("c", &long_prompt, "never"),
            trace_line("python", "e:", "fghijklmno"),
        ];
        let path = write_lines(&dir, "traces.jsonl", &lines)?;
        let gate = crate::cheat::CheatGate::patterns_only();

        let marked = LanguageBatch::load_bucketed(
            &path,
            None,
            24,
            7,
            &gate,
            LoadOptions::default(),
            TruncationPolicy::MarkNoEos,
        )?;
        assert!(!marked.is_padded_storage());
        assert_eq!(marked.len(), 4);
        assert_eq!(marked.skipped_no_target(), 1);
        assert_eq!(marked.skipped_truncated(), 0);
        assert_eq!(marked.truncated_no_eos(), 1);
        for idx in 0..marked.len() {
            assert_eq!(marked.tokens(idx).len(), marked.raw_len(idx));
            assert_eq!(marked.mask(idx).len(), marked.raw_len(idx));
            assert_eq!(marked.tokens_unpadded(idx), marked.tokens(idx));
            match marked.line_of(idx) {
                1 => {
                    assert!(marked.closes_document(idx));
                    assert!(!marked.is_truncated(idx));
                    assert_eq!(marked.raw_len(idx), 6);
                }
                2 => {
                    assert!(!marked.closes_document(idx));
                    assert!(!marked.is_truncated(idx));
                    assert_eq!(marked.raw_len(idx), 6);
                }
                3 => {
                    assert!(!marked.closes_document(idx));
                    assert!(marked.is_truncated(idx));
                    assert_eq!(marked.raw_len(idx), 24);
                }
                5 => {
                    assert!(marked.closes_document(idx));
                    assert!(!marked.is_truncated(idx));
                    assert_eq!(marked.raw_len(idx), 14);
                }
                other => anyhow::bail!("unexpected source line {other}"),
            }
        }

        let order: Vec<usize> = (0..marked.len()).collect();
        let batches = marked.bucketed_batches(&order, 2, 2)?;
        assert_eq!(batches.len(), 2);
        assert_eq!(batches[0].width, 6);
        assert_eq!(batches[1].width, 24);
        let dyn_slots: usize = batches.iter().map(DynamicBatch::total_slots).sum();
        assert_eq!(dyn_slots, 60);
        assert!(dyn_slots < marked.len() * marked.context());

        let dropped = LanguageBatch::load_bucketed(
            &path,
            None,
            24,
            7,
            &gate,
            LoadOptions::default(),
            TruncationPolicy::Drop,
        )?;
        assert!(!dropped.is_padded_storage());
        assert_eq!(dropped.len(), 3);
        assert_eq!(dropped.skipped_no_target(), 1);
        assert_eq!(dropped.skipped_truncated(), 1);
        assert_eq!(dropped.truncated_no_eos(), 0);
        for idx in 0..dropped.len() {
            assert!(!dropped.is_truncated(idx));
        }

        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn test_collect_metrics_deferred_and_single_sync_parity() -> anyhow::Result<()> {
        let device = Default::default();
        <B as burn::tensor::backend::Backend>::seed(&device, 13);
        let student = tiny_student(&device)?;
        crate::tensor_ext::force_initialization(&student);

        let context = 12usize;
        let ids: Vec<i64> = vec![
            Special::Bos.id().into(),
            b'a'.into(),
            b'b'.into(),
            b'c'.into(),
            Special::Eos.id().into(),
            Special::Pad.id().into(),
            Special::Pad.id().into(),
            Special::Pad.id().into(),
            Special::Pad.id().into(),
            Special::Pad.id().into(),
            Special::Pad.id().into(),
            Special::Pad.id().into(),
        ];
        let mask_vals: Vec<f32> = vec![0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let host_counted = 3usize;
        let tokens = Tensor::<B, 1, Int>::from_ints(ids.as_slice(), &device).reshape([1, context]);
        let mask = Tensor::<B, 1>::from_floats(mask_vals.as_slice(), &device).reshape([1, context]);
        let target = [Some(BoxTarget::Language(0))];

        let full = student.specialist_step_boxes_with_metrics(
            tokens.clone(),
            mask.clone(),
            &target,
            0.5,
            StepControls {
                prefix: None,
                opts: FastStepOptions::default(),
                collect_metrics: true,
                host_counted: None,
                lengths: None,
            },
        )?;
        let full_loss: f32 = full.loss.into_scalar();

        let with_host = student.specialist_step_boxes_with_metrics(
            tokens.clone(),
            mask.clone(),
            &target,
            0.5,
            StepControls {
                prefix: None,
                opts: FastStepOptions::default(),
                collect_metrics: true,
                host_counted: Some(host_counted),
                lengths: None,
            },
        )?;
        let host_loss: f32 = with_host.loss.into_scalar();

        let deferred = student.specialist_step_boxes_with_metrics(
            tokens.clone(),
            mask.clone(),
            &target,
            0.5,
            StepControls {
                prefix: None,
                opts: FastStepOptions::default(),
                collect_metrics: false,
                host_counted: Some(host_counted),
                lengths: None,
            },
        )?;
        let deferred_loss: f32 = deferred.loss.into_scalar();

        assert_eq!(full.tokens_counted, host_counted);
        assert_eq!(with_host.tokens_counted, host_counted);
        assert_eq!(deferred.tokens_counted, host_counted);
        assert_eq!(full_loss.to_bits(), host_loss.to_bits());
        assert_eq!(full_loss.to_bits(), deferred_loss.to_bits());
        assert_eq!(
            full.completion_ce.to_bits(),
            with_host.completion_ce.to_bits()
        );
        assert_eq!(full.router_aux.to_bits(), with_host.router_aux.to_bits());
        assert_eq!(
            full.target_traffic.to_bits(),
            with_host.target_traffic.to_bits()
        );
        assert_eq!(full.target_top1.to_bits(), with_host.target_top1.to_bits());
        assert_eq!(full.balance.to_bits(), with_host.balance.to_bits());
        assert!(deferred.completion_ce.is_nan());
        assert!(deferred.router_aux.is_nan());
        assert!(deferred.target_traffic.is_nan());
        assert!(deferred.target_top1.is_nan());
        assert!(deferred.balance.is_nan());

        let zero_aux_full =
            student.specialist_step_boxes(tokens.clone(), mask.clone(), &target, 0.0)?;
        let zero_aux_fast = student.specialist_step_boxes_with_metrics(
            tokens,
            mask,
            &target,
            0.0,
            StepControls {
                prefix: None,
                opts: FastStepOptions::default(),
                collect_metrics: false,
                host_counted: Some(host_counted),
                lengths: None,
            },
        )?;
        assert_eq!(
            zero_aux_full.loss.into_scalar().to_bits(),
            zero_aux_fast.loss.into_scalar().to_bits()
        );
        Ok(())
    }

    #[test]
    fn test_wave1_certificate_checks_pass() -> anyhow::Result<()> {
        let certs = wave1_certificate_checks()?;
        assert_eq!(certs.len(), 2);
        for c in &certs {
            eprintln!(
                "cert {}/{}: residual={:.3e} tol={:.3e} passed={}",
                c.group,
                c.name,
                c.residual,
                c.tolerance,
                c.passed()
            );
            assert!(
                c.passed(),
                "cert {}/{} failed: residual={} > tol={}",
                c.group,
                c.name,
                c.residual,
                c.tolerance
            );
        }
        Ok(())
    }
}
