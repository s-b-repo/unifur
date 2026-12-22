//! The expert index: the manifest an inference engine reads to route
//! **without loading weights** (roadmap Phase 18).
//!
//! A mixture of specialized micro experts is organized as *boxes* of experts —
//! a `coding` box holding a Rust expert, a Python expert and a secure-code
//! expert; a `cybersecurity` box holding its own specialists. Routing is
//! two-level: pick box(es), then pick expert(s) within them.
//!
//! Names, domains and tags cannot live inside the model. Burn gives `String`,
//! `bool` and `usize` fields of a `#[derive(Module)]` struct an *empty* record,
//! so **metadata stored in a module does not survive a checkpoint round trip**.
//! That is not a limitation to work around but a reason the manifest should be
//! a separate artifact anyway: an engine deciding *which* expert to load must
//! be able to read the catalogue before it has loaded anything.
//!
//! This module therefore has **no Burn dependency at all** — it is plain data
//! plus `serde`. An external routing service can depend on it alone.
//!
//! # Two documents
//!
//! - [`MosmeSpec`] is the *authoring* form: the boxes and experts a human
//!   writes down, with labels and tags. It is input.
//! - [`ExpertIndex`] is the *emitted* form: the spec plus measured shapes,
//!   parameter counts, content hashes and the id of the checkpoint the weights
//!   live in. It is output, written next to the checkpoint.
//!
//! Keeping them apart matters because the spec is hand-editable and the index
//! is not: the index makes claims about weights that only the trainer can
//! substantiate, so its per-expert hashes are measured from the live module
//! rather than copied from the spec.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context};
use serde::{Deserialize, Serialize};

/// Version of the on-disk index format. Bump on any breaking change.
pub const INDEX_SCHEMA_VERSION: u32 = 1;

/// Write `bytes` to `path` via a unique sibling tmp file and a rename, so an
/// engine reading the index (or spec) next to a checkpoint sees either the
/// previous document or the complete new one — never a truncated prefix from
/// an interrupted write. Parent directories are created on demand.
fn write_file_atomic(path: &Path, bytes: &[u8]) -> anyhow::Result<()> {
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("create {}", parent.display()))?;
        }
    }
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp = PathBuf::from(format!("{}.tmp-{}-{n}", path.display(), std::process::id()));
    let mut file =
        std::fs::File::create(&tmp).with_context(|| format!("create {}", tmp.display()))?;
    file.write_all(bytes)
        .and_then(|()| file.sync_all())
        .with_context(|| format!("write {}", tmp.display()))?;
    drop(file);
    std::fs::rename(&tmp, path)
        .with_context(|| format!("rename {} over {}", tmp.display(), path.display()))
}

/// A weight locator's checkpoint path is joined onto the index's directory by
/// whoever fetches it, so it must stay inside that directory: relative, and
/// made of plain components only (no `..`, no root, no drive prefix).
fn checkpoint_path_is_contained(path: &Path) -> bool {
    !path.as_os_str().is_empty()
        && path
            .components()
            .all(|c| matches!(c, std::path::Component::Normal(_)))
}

/// The taxonomy fields' own consistency, without a taxonomy to look ids up
/// in: well-formed ids, and an expert's category, its sub-field's category
/// part and its box's category all agreeing where present. Existence is
/// [`ExpertIndex::validate_with_taxonomy`]'s job.
fn check_taxonomy_syntax(entry: &BoxEntry, expert: &ExpertEntry) -> anyhow::Result<()> {
    if let Some(category) = &entry.category {
        anyhow::ensure!(
            crate::taxonomy::is_valid_category_id(category),
            "box '{}' carries category '{category}', which is not a taxonomy id",
            entry.id
        );
    }
    if let Some(category) = &expert.category {
        anyhow::ensure!(
            crate::taxonomy::is_valid_category_id(category),
            "expert '{}' carries category '{category}', which is not a taxonomy id",
            expert.id
        );
        if let Some(box_category) = &entry.category {
            anyhow::ensure!(
                box_category == category,
                "expert '{}' claims category '{category}' inside box '{}' of category '{box_category}'",
                expert.id,
                entry.id
            );
        }
    }
    if let Some(subfield) = &expert.subfield {
        let (owner, _) = crate::taxonomy::parse_leaf_id(subfield)
            .with_context(|| format!("expert '{}'", expert.id))?;
        if let Some(category) = expert.category.as_ref().or(entry.category.as_ref()) {
            anyhow::ensure!(
                owner == category,
                "expert '{}' has sub-field '{subfield}' outside its category '{category}'",
                expert.id
            );
        }
    }
    Ok(())
}

/// Which architectural level a set of experts lives at.
///
/// The three levels are genuinely different mechanisms with different call
/// signatures, and an index describes exactly one of them. See
/// [`crate::mosme`] for why they are not unified.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SiteKind {
    /// Low-rank adapters over one shared frozen `Linear`.
    Adapter,
    /// Complete micro-models, mixed in probability space.
    Model,
    /// Feed-forward sub-layers inside a transformer block.
    Mlp,
}

impl SiteKind {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Adapter => "adapter",
            Self::Model => "model",
            Self::Mlp => "mlp",
        }
    }
}

/// Relative weights of the two levels of the load-balancing loss.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BalanceWeights {
    pub box_level: f64,
    pub expert_level: f64,
    /// Router z-loss weight (ST-MoE). Penalizes large routing logits, which
    /// the balance loss cannot see: the softmax is invariant to a per-row
    /// constant shift, so nothing else in the objective stops them drifting.
    ///
    /// `#[serde(default)]` so an index written before this field existed still
    /// loads — and defaults to the ST-MoE value rather than to zero, because a
    /// stored index describes a *router*, and a router without this term is the
    /// one that goes numerically unstable.
    #[serde(default = "default_z_level")]
    pub z_level: f64,
}

fn default_z_level() -> f64 {
    1e-3
}

impl Default for BalanceWeights {
    fn default() -> Self {
        Self {
            box_level: 1.0,
            expert_level: 1.0,
            z_level: default_z_level(),
        }
    }
}

/// How the router behaves. Recorded so an engine can reproduce the decision.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoutingSpec {
    pub cond_size: usize,
    pub hidden_size: usize,
    pub route_on_tokens: bool,
    pub top_box: usize,
    pub top_expert: usize,
    #[serde(default)]
    pub balance: BalanceWeights,
}

/// Shape of one expert, discriminated by the level it lives at.
///
/// Serialized with an explicit `kind` tag rather than serde's default
/// externally-tagged encoding, so an engine written in another language does
/// not have to know how Rust encodes enums.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ExpertKind {
    Adapter {
        rank: usize,
        alpha: f64,
        in_features: usize,
        out_features: usize,
    },
    Model {
        num_blocks: usize,
        num_hidden_layers: usize,
        hidden_size: usize,
        num_labels: usize,
    },
    Mlp {
        hidden_size: usize,
        intermediate_size: usize,
    },
}

impl ExpertKind {
    pub fn site(&self) -> SiteKind {
        match self {
            Self::Adapter { .. } => SiteKind::Adapter,
            Self::Model { .. } => SiteKind::Model,
            Self::Mlp { .. } => SiteKind::Mlp,
        }
    }
}

/// Where an expert's weights are, precisely enough to fetch them alone.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WeightLocator {
    /// Checkpoint file relative to the index; `None` means the host checkpoint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint: Option<PathBuf>,
    /// Burn module path, e.g. `vit.layers.1.mlp.boxes.0.experts.2`.
    pub param_path: String,
    /// Content hash of this expert's parameters alone.
    pub sha256: String,
}

/// One expert.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExpertEntry {
    /// Globally stable id, conventionally `<box_id>/<name>` — `coding/rust`.
    pub id: String,
    pub label: String,
    /// Position within this box's expert router output.
    pub index: usize,
    /// Position in the flattened order `sum_{i<box} E_i + index`.
    pub global_index: usize,
    /// Flattened into the entry, so the wire form is
    /// `"kind": "mlp", "hidden_size": 128, ...` rather than a nested object.
    /// An external engine should be able to read the discriminant without
    /// descending a level it has no reason to know about.
    #[serde(flatten)]
    pub kind: ExpertKind,
    /// `false` masks the router logit to `-inf`, giving an exactly zero gate.
    pub enabled: bool,
    pub num_parameters: usize,
    pub weights: WeightLocator,
    /// Free-form, for an engine's own matching: `["rust", "memory-safety"]`.
    #[serde(default)]
    pub tags: Vec<String>,
    /// Taxonomy category this expert serves ([`crate::taxonomy`]), e.g.
    /// `cyber-offensive`. Optional and omitted from the wire form when absent,
    /// so an index written before Stage 4 loads and re-serializes unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub category: Option<String>,
    /// Global taxonomy leaf id this expert specializes in, e.g.
    /// `cyber-offensive/recon`. Its category part must agree with
    /// [`Self::category`] (or the box's) when those are present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subfield: Option<String>,
}

/// One box: a domain grouping of experts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BoxEntry {
    /// Stable identifier, e.g. `coding`.
    pub id: String,
    pub label: String,
    /// Position in the box router's output; must equal the vec position.
    pub index: usize,
    pub experts: Vec<ExpertEntry>,
    /// Taxonomy category this box stands for, when the box is a category
    /// (the hierarchical router's L2 boxes are). Optional, omitted when absent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub category: Option<String>,
}

impl BoxEntry {
    pub fn enabled_count(&self) -> usize {
        self.experts.iter().filter(|e| e.enabled).count()
    }
}

/// The manifest.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExpertIndex {
    pub schema_version: u32,
    /// Content hash of the checkpoint these experts live in, binding the two
    /// artifacts together.
    pub model_id: String,
    pub site: SiteKind,
    pub routing: RoutingSpec,
    pub boxes: Vec<BoxEntry>,
}

impl ExpertIndex {
    pub fn to_json(&self) -> anyhow::Result<String> {
        serde_json::to_string_pretty(self).context("serialize expert index")
    }

    /// Parse and validate. An index that does not validate is never returned,
    /// so callers downstream can rely on its invariants.
    pub fn from_json(text: &str) -> anyhow::Result<Self> {
        let index: Self = serde_json::from_str(text).context("parse expert index")?;
        index.validate()?;
        Ok(index)
    }

    pub fn write(&self, path: &Path) -> anyhow::Result<()> {
        self.validate()?;
        write_file_atomic(path, self.to_json()?.as_bytes())
    }

    pub fn read(path: &Path) -> anyhow::Result<Self> {
        let text =
            std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
        Self::from_json(&text)
    }

    pub fn num_boxes(&self) -> usize {
        self.boxes.len()
    }

    pub fn num_experts(&self) -> usize {
        self.boxes.iter().map(|b| b.experts.len()).sum()
    }

    pub fn experts_per_box(&self) -> Vec<usize> {
        self.boxes.iter().map(|b| b.experts.len()).collect()
    }

    /// `enabled[box][expert]`, the mask the router applies.
    pub fn enabled_mask(&self) -> Vec<Vec<bool>> {
        self.boxes
            .iter()
            .map(|b| b.experts.iter().map(|e| e.enabled).collect())
            .collect()
    }

    /// Look an expert up by its global id.
    pub fn expert(&self, id: &str) -> Option<(&BoxEntry, &ExpertEntry)> {
        self.boxes
            .iter()
            .find_map(|b| b.experts.iter().find(|e| e.id == id).map(|e| (b, e)))
    }

    pub fn resolve(&self, box_idx: usize, expert_idx: usize) -> Option<&ExpertEntry> {
        self.boxes.get(box_idx)?.experts.get(expert_idx)
    }

    /// Structural invariants every consumer is entitled to assume.
    ///
    /// The `all disabled` check is not cosmetic: masking every logit in a box
    /// to `-inf` makes the softmax denominator zero and yields NaN, so an
    /// index that permitted it would poison a run rather than misroute it.
    pub fn validate(&self) -> anyhow::Result<()> {
        if self.schema_version != INDEX_SCHEMA_VERSION {
            bail!(
                "unsupported index schema version {} (this build understands {})",
                self.schema_version,
                INDEX_SCHEMA_VERSION
            );
        }
        if self.boxes.is_empty() {
            bail!("an index needs at least one box");
        }

        let mut ids = BTreeSet::new();
        let mut box_ids = BTreeSet::new();
        let mut running = 0usize;

        for (bi, entry) in self.boxes.iter().enumerate() {
            if entry.index != bi {
                bail!(
                    "box '{}' claims index {} but sits at {bi}",
                    entry.id,
                    entry.index
                );
            }
            if !box_ids.insert(entry.id.as_str()) {
                bail!("duplicate box id '{}'", entry.id);
            }
            if entry.experts.is_empty() {
                bail!("box '{}' has no experts", entry.id);
            }
            if entry.enabled_count() == 0 {
                bail!(
                    "every expert in box '{}' is disabled; the router softmax would be NaN",
                    entry.id
                );
            }
            for (ei, expert) in entry.experts.iter().enumerate() {
                if expert.index != ei {
                    bail!(
                        "expert '{}' claims index {} but sits at {ei}",
                        expert.id,
                        expert.index
                    );
                }
                if expert.global_index != running {
                    bail!(
                        "expert '{}' claims global index {} but the flattened order gives {running}",
                        expert.id,
                        expert.global_index
                    );
                }
                if !ids.insert(expert.id.as_str()) {
                    bail!("duplicate expert id '{}'", expert.id);
                }
                if expert.kind.site() != self.site {
                    bail!(
                        "expert '{}' is a {} expert in a {} index",
                        expert.id,
                        expert.kind.site().name(),
                        self.site.name()
                    );
                }
                // The per-expert hash is what an engine checks fetched weights
                // against; an empty or truncated value would make that check
                // meaningless while the index still "validated".
                let sha = &expert.weights.sha256;
                if sha.len() != 64 || !sha.chars().all(|c| c.is_ascii_hexdigit()) {
                    bail!(
                        "expert '{}' carries sha256 '{sha}', which is not a 64-digit hex digest",
                        expert.id
                    );
                }
                if let Some(checkpoint) = &expert.weights.checkpoint {
                    if !checkpoint_path_is_contained(checkpoint) {
                        bail!(
                            "expert '{}' names checkpoint '{}', which is not a plain relative \
                             path inside the index's directory",
                            expert.id,
                            checkpoint.display()
                        );
                    }
                }
                check_taxonomy_syntax(entry, expert)?;
                running += 1;
            }
        }

        if self.routing.top_box == 0 || self.routing.top_expert == 0 {
            bail!("top_box and top_expert must be at least 1");
        }
        Ok(())
    }

    /// [`Self::validate`], plus: every taxonomy id the index carries exists in
    /// `taxonomy`. Kept separate from `validate` because the taxonomy is
    /// extensible — an index built against a merged taxonomy is valid against
    /// that taxonomy and not necessarily against the built-in one, so the
    /// caller names the taxonomy it routes with.
    pub fn validate_with_taxonomy(
        &self,
        taxonomy: &crate::taxonomy::Taxonomy,
    ) -> anyhow::Result<()> {
        self.validate()?;
        for entry in &self.boxes {
            if let Some(category) = &entry.category {
                taxonomy
                    .check_ids(category, None)
                    .with_context(|| format!("box '{}'", entry.id))?;
            }
            for expert in &entry.experts {
                if let Some(category) = expert.category.as_ref().or(entry.category.as_ref()) {
                    taxonomy
                        .check_ids(category, expert.subfield.as_deref())
                        .with_context(|| format!("expert '{}'", expert.id))?;
                }
            }
        }
        Ok(())
    }

    /// The taxonomy category an expert serves: its own, else its box's.
    pub fn expert_category<'a>(
        &self,
        entry: &'a BoxEntry,
        expert: &'a ExpertEntry,
    ) -> Option<&'a str> {
        expert
            .category
            .as_deref()
            .or(expert
                .subfield
                .as_deref()
                .and_then(|s| s.split_once('/').map(|(c, _)| c)))
            .or(entry.category.as_deref())
    }

    /// Human-readable table for `dblocks experts`.
    pub fn render(&self) -> String {
        let mut out = String::new();
        // Characters, not bytes: `model_id` is read from an external file, and
        // a byte slice through a multi-byte character would panic here.
        let model_short: String = self.model_id.chars().take(16).collect();
        out.push_str(&format!(
            "site={}  model={}  boxes={}  experts={}  top_box={}  top_expert={}\n",
            self.site.name(),
            model_short,
            self.num_boxes(),
            self.num_experts(),
            self.routing.top_box,
            self.routing.top_expert
        ));
        for entry in &self.boxes {
            out.push_str(&format!(
                "\n[{}] {} — {} ({} enabled)\n",
                entry.index,
                entry.id,
                entry.label,
                entry.enabled_count()
            ));
            out.push_str(&format!(
                "  {:<24} {:>6} {:>9} {:>12}  {}\n",
                "expert", "index", "enabled", "params", "tags"
            ));
            for expert in &entry.experts {
                out.push_str(&format!(
                    "  {:<24} {:>6} {:>9} {:>12}  {}\n",
                    expert.id,
                    expert.index,
                    if expert.enabled { "yes" } else { "no" },
                    expert.num_parameters,
                    expert.tags.join(",")
                ));
            }
        }
        out
    }
}

// ------------------------------------------------------------ authoring --

fn default_true() -> bool {
    true
}

fn default_one() -> usize {
    1
}

/// One expert as a human writes it down.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExpertSpec {
    pub id: String,
    pub label: String,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

impl ExpertSpec {
    pub fn new(id: impl Into<String>, label: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            label: label.into(),
            tags: Vec::new(),
            enabled: true,
        }
    }

    pub fn with_tags(mut self, tags: &[&str]) -> Self {
        self.tags = tags.iter().map(|t| (*t).to_string()).collect();
        self
    }

    pub fn disabled(mut self) -> Self {
        self.enabled = false;
        self
    }
}

fn is_true(value: &bool) -> bool {
    *value
}

/// One box as a human writes it down.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BoxSpec {
    pub id: String,
    pub label: String,
    pub experts: Vec<ExpertSpec>,
    /// Whether the box router may pick this box. A disabled box gets a `-inf`
    /// box-router logit ([`crate::mosme::HierarchicalRouter`]'s box mask), so
    /// its gate is exactly zero and every other box's gate is untouched: this
    /// is how an expert module that is absent from a composition is switched
    /// off (`crate::modules`). Defaults to `true` and is omitted from the
    /// serialized form when `true`, so every spec and sidecar written before
    /// the flag existed reads back, and writes out, unchanged.
    #[serde(default = "default_true", skip_serializing_if = "is_true")]
    pub enabled: bool,
}

impl BoxSpec {
    pub fn new(id: impl Into<String>, label: impl Into<String>, experts: Vec<ExpertSpec>) -> Self {
        Self {
            id: id.into(),
            label: label.into(),
            experts,
            enabled: true,
        }
    }
}

/// The authoring document.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MosmeSpec {
    pub boxes: Vec<BoxSpec>,
    #[serde(default = "default_one")]
    pub top_box: usize,
    #[serde(default = "default_one")]
    pub top_expert: usize,
    #[serde(default = "default_true")]
    pub route_on_tokens: bool,
    #[serde(default)]
    pub balance: BalanceWeights,
}

impl MosmeSpec {
    /// A single unnamed box of `n` experts.
    ///
    /// This is the configuration under which every hierarchical path reduces
    /// *exactly* to the flat [`crate::moe`] path, which is what the reduction
    /// certificate exercises.
    pub fn flat(n: usize) -> Self {
        let experts = (0..n.max(1))
            .map(|i| ExpertSpec::new(format!("flat/{i}"), format!("expert {i}")))
            .collect();
        Self {
            boxes: vec![BoxSpec::new("flat", "Flat", experts)],
            top_box: 1,
            top_expert: 1,
            route_on_tokens: true,
            balance: BalanceWeights::default(),
        }
    }

    pub fn read(path: &Path) -> anyhow::Result<Self> {
        let text =
            std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
        let spec: Self = serde_json::from_str(&text).context("parse mosme spec")?;
        spec.validate()?;
        Ok(spec)
    }

    pub fn write(&self, path: &Path) -> anyhow::Result<()> {
        self.validate()?;
        let text = serde_json::to_string_pretty(self).context("serialize mosme spec")?;
        write_file_atomic(path, text.as_bytes())
    }

    pub fn validate(&self) -> anyhow::Result<()> {
        if self.boxes.is_empty() {
            bail!("a spec needs at least one box");
        }
        if self.top_box == 0 || self.top_expert == 0 {
            bail!("top_box and top_expert must be at least 1");
        }
        if self.boxes.iter().all(|b| !b.enabled) {
            bail!(
                "every box of the spec is disabled; the box router softmax would be NaN \
                 (a composition needs at least one expert module)"
            );
        }
        let mut ids = BTreeSet::new();
        let mut box_ids = BTreeSet::new();
        for entry in &self.boxes {
            if !box_ids.insert(entry.id.as_str()) {
                bail!("duplicate box id '{}'", entry.id);
            }
            if entry.experts.is_empty() {
                bail!("box '{}' has no experts", entry.id);
            }
            if entry.experts.iter().all(|e| !e.enabled) {
                bail!(
                    "every expert in box '{}' is disabled; the router softmax would be NaN",
                    entry.id
                );
            }
            for expert in &entry.experts {
                if !ids.insert(expert.id.as_str()) {
                    bail!("duplicate expert id '{}'", expert.id);
                }
            }
        }
        Ok(())
    }

    pub fn experts_per_box(&self) -> Vec<usize> {
        self.boxes.iter().map(|b| b.experts.len()).collect()
    }

    pub fn num_experts(&self) -> usize {
        self.boxes.iter().map(|b| b.experts.len()).sum()
    }

    /// The shape-only projection: what the module actually needs to be built.
    pub fn layout(&self) -> BoxLayout {
        BoxLayout {
            enabled: self
                .boxes
                .iter()
                .map(|b| b.experts.iter().map(|e| e.enabled).collect())
                .collect(),
        }
    }

    /// Locate an expert by id.
    pub fn position(&self, id: &str) -> Option<(usize, usize)> {
        self.boxes
            .iter()
            .enumerate()
            .find_map(|(bi, b)| b.experts.iter().position(|e| e.id == id).map(|ei| (bi, ei)))
    }

    /// Append an expert to an existing box, for hot-swap.
    ///
    /// The new expert lands **disabled**, which is what makes growing a model
    /// an exact no-op until it is deliberately switched on.
    pub fn extended_with(&self, box_id: &str, expert: ExpertSpec) -> anyhow::Result<Self> {
        let mut next = self.clone();
        let entry = next
            .boxes
            .iter_mut()
            .find(|b| b.id == box_id)
            .with_context(|| format!("no box '{box_id}'"))?;
        entry.experts.push(expert.disabled());
        next.validate()?;
        Ok(next)
    }

    /// Append one routing box per field, after the existing boxes.
    ///
    /// This is how a spec gains boxes for *non-coding* specialists
    /// (`field:pentest` next to `coding:rust`): the appended order is the
    /// field list's order, so the existing boxes — and every checkpoint
    /// keyed by their positions — are undisturbed. Each field box holds
    /// `experts_per_box` micro experts named `field:{field}/micro_{i}`,
    /// enabled from the start (unlike [`Self::extended_with`], which lands
    /// experts disabled: a field box exists to be routed to, not staged).
    pub fn with_field_boxes(
        &self,
        fields: &[String],
        experts_per_box: usize,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            experts_per_box >= 1,
            "experts_per_box must be at least 1, got {experts_per_box}"
        );
        validate_field_box_names(fields)?;
        let mut next = self.clone();
        for field in fields {
            next.boxes.push(BoxSpec::new(
                format!("field:{field}"),
                format!("{field} specialist"),
                (0..experts_per_box)
                    .map(|i| {
                        ExpertSpec::new(
                            format!("field:{field}/micro_{i}"),
                            format!("{field} micro expert {i}"),
                        )
                        .with_tags(&["field", field])
                    })
                    .collect(),
            ));
        }
        next.validate()?;
        Ok(next)
    }

    /// Append one routing box per cybersecurity field, after the existing
    /// boxes: `cybersecurity:{key}` holding `experts_per_box` micro experts
    /// `cybersecurity:{key}/micro_{i}`, enabled. `keys` must be registered
    /// [`CYBERSECURITY_FIELDS`] keys, each at most once; the appended order is
    /// the list's, so the boxes before them are undisturbed.
    pub fn with_cybersecurity_boxes(
        &self,
        keys: &[String],
        experts_per_box: usize,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            experts_per_box >= 1,
            "experts_per_box must be at least 1, got {experts_per_box}"
        );
        validate_cybersecurity_box_names(keys)?;
        let mut next = self.clone();
        for key in keys {
            let label = cybersecurity_label(key).unwrap_or(key.as_str());
            next.boxes.push(BoxSpec::new(
                format!("{CYBERSECURITY_BOX}:{key}"),
                format!("{label} specialist"),
                (0..experts_per_box)
                    .map(|i| {
                        ExpertSpec::new(
                            format!("{CYBERSECURITY_BOX}:{key}/micro_{i}"),
                            format!("{label} micro expert {i}"),
                        )
                        .with_tags(&[CYBERSECURITY_BOX, key])
                    })
                    .collect(),
            ));
        }
        next.validate()?;
        Ok(next)
    }

    /// Append one routing box per dependency ecosystem, after the existing
    /// boxes: `deps:{key}` holding `experts_per_box` micro experts
    /// `deps:{key}/micro_{i}`, enabled. `keys` must be registered
    /// [`DEPS_ECOSYSTEMS`] keys, each at most once.
    pub fn with_deps_boxes(&self, keys: &[String], experts_per_box: usize) -> anyhow::Result<Self> {
        anyhow::ensure!(
            experts_per_box >= 1,
            "experts_per_box must be at least 1, got {experts_per_box}"
        );
        validate_deps_box_names(keys)?;
        let mut next = self.clone();
        for key in keys {
            let label = deps_label(key).unwrap_or(key.as_str());
            next.boxes.push(BoxSpec::new(
                format!("{DEPS_BOX}:{key}"),
                format!("{label} specialist"),
                (0..experts_per_box)
                    .map(|i| {
                        ExpertSpec::new(
                            format!("{DEPS_BOX}:{key}/micro_{i}"),
                            format!("{label} micro expert {i}"),
                        )
                        .with_tags(&[DEPS_BOX, key])
                    })
                    .collect(),
            ));
        }
        next.validate()?;
        Ok(next)
    }

    /// The same spec with the named boxes disabled at the box level (see
    /// [`BoxSpec::enabled`]). Every id must name a box of the spec, and at
    /// least one box must stay enabled.
    pub fn with_disabled_boxes(&self, box_ids: &[String]) -> anyhow::Result<Self> {
        let mut next = self.clone();
        for id in box_ids {
            let entry = next
                .boxes
                .iter_mut()
                .find(|b| &b.id == id)
                .with_context(|| format!("cannot disable box '{id}': the spec has no such box"))?;
            entry.enabled = false;
        }
        next.validate()?;
        Ok(next)
    }

    /// Per-box enabled flags, in box order.
    pub fn box_enabled(&self) -> Vec<bool> {
        self.boxes.iter().map(|b| b.enabled).collect()
    }

    /// Whether `self` extends `other`: same boxes in the same order, each with
    /// at least as many experts, and the shared prefix identical.
    pub fn is_superset_of(&self, other: &MosmeSpec) -> bool {
        if self.boxes.len() < other.boxes.len() {
            return false;
        }
        other.boxes.iter().zip(&self.boxes).all(|(old, new)| {
            old.id == new.id
                && new.experts.len() >= old.experts.len()
                && old
                    .experts
                    .iter()
                    .zip(&new.experts)
                    .all(|(a, b)| a.id == b.id)
        })
    }
}

// ---------------------------------------------------- coding student registry --

/// The languages with a shipped specialist box in the coding student
/// ([`crate::student`]), as `(language key, label)` pairs. The box id of
/// language `l` is `coding:{l}`; each box holds that language's micro experts.
///
/// One box per language, rather than one `coding` box with per-language
/// experts, because the readout a caller wants is *per-language box traffic*:
/// the box router's gates over `coding:*` answer "which language specialist
/// would handle this token" directly, with no second level to decode.
pub const CODING_LANGUAGES: [(&str, &str); 6] = [
    ("rust", "Rust"),
    ("python", "Python"),
    ("c", "C"),
    ("cpp", "C++"),
    ("jsts", "JavaScript/TypeScript"),
    ("web", "Web (HTML/CSS/JS mixed)"),
];

/// The languages graduated from planning into [`crate::student::CodeLanguage`]
/// after the shipped six: trainable whenever a config's
/// [`crate::student::StudentConfig::coding_boxes`] lists them, but absent from
/// the default box set, so a config that predates them still builds the model
/// it described.
pub const EXTENDED_CODING_LANGUAGES: [(&str, &str); 4] = [
    ("go", "Go"),
    ("java", "Java"),
    ("csharp", "C#"),
    ("php", "PHP"),
];

/// The rest of the top-10 language list as it was planned before the
/// specialists wave. All six are now [`crate::student::CodeLanguage`]
/// variants (see [`PROMOTED_CODING_LANGUAGES`]); the constant is kept, with
/// its historical contents, for callers that name it.
pub const PLANNED_CODING_LANGUAGES: [&str; 6] = ["ruby", "swift", "kotlin", "sql", "dart", "scala"];

/// The languages the specialists-wave domain contract (`domains-v1.json`)
/// appended to the registry after the frozen ten, in contract order, as
/// `(language key, label)`. The keys are the contract's, and each is a
/// [`crate::student::CodeLanguage`] variant whose registry index is ten plus
/// its position here. Like [`EXTENDED_CODING_LANGUAGES`] they train whenever a
/// config's `coding_boxes` names them and are absent from the default box set.
pub const PROMOTED_CODING_LANGUAGES: [(&str, &str); 13] = [
    ("ruby", "Ruby"),
    ("swift", "Swift"),
    ("kotlin", "Kotlin"),
    ("sql", "SQL"),
    ("dart", "Dart"),
    ("scala", "Scala"),
    ("shell", "Bash/shell"),
    ("powershell", "PowerShell"),
    ("assembly_x86_64", "x86-64 assembly"),
    ("solidity", "Solidity"),
    ("lua", "Lua"),
    ("r", "R"),
    ("haskell", "Haskell"),
];

/// The box-id prefix of the cybersecurity field experts: field `k` is the
/// MoSME box `cybersecurity:{k}`.
pub const CYBERSECURITY_BOX: &str = "cybersecurity";

/// The 18 cybersecurity field experts of the domain contract, in contract
/// (registry) order, as `(key, label, group)`. The order is append-only: a
/// field's position is its frozen index. `group` is `defensive` or
/// `offensive_research`; the data policy for the latter (CTF, lab and
/// authorized-engagement framing only) lives with the contract and the data
/// pipeline, not here.
pub const CYBERSECURITY_FIELDS: [(&str, &str, &str); 18] = [
    ("secure_code_review", "Secure code review", "defensive"),
    ("hardening", "System and application hardening", "defensive"),
    (
        "vulnerability_triage",
        "Vulnerability triage and CVE analysis",
        "defensive",
    ),
    (
        "malware_analysis",
        "Malware analysis (static/dynamic, defensive)",
        "defensive",
    ),
    (
        "reverse_engineering",
        "Reverse engineering of binaries",
        "defensive",
    ),
    ("web_security", "Web application security", "defensive"),
    ("network_security", "Network security", "defensive"),
    (
        "cloud_iac_security",
        "Cloud and infrastructure-as-code security",
        "defensive",
    ),
    (
        "incident_response_forensics",
        "Incident response and forensics",
        "defensive",
    ),
    ("cryptography_misuse", "Cryptography misuse", "defensive"),
    (
        "detection_engineering",
        "Detection engineering (Sigma/YARA/Snort rules)",
        "defensive",
    ),
    (
        "exploit_analysis",
        "Exploit analysis (authorized research)",
        "offensive_research",
    ),
    ("ctf_reversing", "CTF reversing", "offensive_research"),
    ("ctf_pwn", "CTF binary exploitation", "offensive_research"),
    ("ctf_web", "CTF web", "offensive_research"),
    ("ctf_crypto", "CTF cryptography", "offensive_research"),
    ("ctf_forensics", "CTF forensics", "offensive_research"),
    (
        "pentest_methodology",
        "Penetration-test methodology (authorized engagements)",
        "offensive_research",
    ),
];

/// The frozen registry index of a cybersecurity field key, or `None` for a
/// key the contract does not list.
pub fn cybersecurity_index(key: &str) -> Option<usize> {
    CYBERSECURITY_FIELDS.iter().position(|(k, _, _)| *k == key)
}

/// The contract label of a cybersecurity field key.
pub fn cybersecurity_label(key: &str) -> Option<&'static str> {
    CYBERSECURITY_FIELDS
        .iter()
        .find(|(k, _, _)| *k == key)
        .map(|(_, label, _)| *label)
}

/// The naming rule every box list shares: the same charset a registry field
/// uses (lowercase letters, digits and dashes — see `crate::nina::validate_name`),
/// non-empty and unique within the list. `kind` names the list in the error
/// (`coding`, `field` or `cybersecurity`) so a bad config names the field at
/// fault. `underscore` additionally admits `_`, which the domain contract's
/// keys use (`assembly_x86_64`, `secure_code_review`); field boxes keep the
/// NINA registry's dash-only rule.
fn validate_box_names(kind: &str, names: &[String], underscore: bool) -> anyhow::Result<()> {
    let mut seen = BTreeSet::new();
    for name in names {
        anyhow::ensure!(
            !name.is_empty()
                && name.chars().all(|c| {
                    c.is_ascii_lowercase()
                        || c.is_ascii_digit()
                        || c == '-'
                        || (underscore && c == '_')
                }),
            "{kind} box name '{name}' is invalid: lowercase letters, digits and dashes only{}",
            if underscore { " (and underscores)" } else { "" }
        );
        anyhow::ensure!(
            seen.insert(name.as_str()),
            "duplicate {kind} box name '{name}'"
        );
    }
    Ok(())
}

/// The naming rule for field boxes, kept as its own function because it is
/// the contract [`MosmeSpec::with_field_boxes`] and the configs document.
/// The box id is `field:{field}`, so a field name can never collide with a
/// `coding:{lang}` box; what remains to refuse is a name that would make an
/// unreadable id or a duplicate box.
pub fn validate_field_box_names(fields: &[String]) -> anyhow::Result<()> {
    validate_box_names("field", fields, false)
}

/// The naming rule for coding boxes ([`crate::student::StudentConfig`]'s
/// `coding_boxes`): the shared box charset (underscores admitted for the
/// contract's `assembly_x86_64`), plus non-empty — the router needs at least
/// one box for `top_box` to mean anything.
pub fn validate_coding_box_names(languages: &[String]) -> anyhow::Result<()> {
    anyhow::ensure!(
        !languages.is_empty(),
        "coding_boxes must name at least one language"
    );
    validate_box_names("coding", languages, true)
}

/// The naming rule for cybersecurity boxes
/// ([`crate::student::StudentConfig`]'s `cybersecurity_boxes`): unique keys
/// from [`CYBERSECURITY_FIELDS`]. Unlike coding boxes (where a config may
/// name a language this build does not know), a field key outside the
/// contract is refused: the contract is the single list of fields.
pub fn validate_cybersecurity_box_names(keys: &[String]) -> anyhow::Result<()> {
    validate_box_names(CYBERSECURITY_BOX, keys, true)?;
    for key in keys {
        anyhow::ensure!(
            cybersecurity_index(key).is_some(),
            "cybersecurity box '{key}' is not a field of the domain contract (expected one of {})",
            CYBERSECURITY_FIELDS
                .iter()
                .map(|(k, _, _)| *k)
                .collect::<Vec<_>>()
                .join("|")
        );
    }
    Ok(())
}

/// The box-id prefix of per-language dependency/package-manager specialists:
/// language `k` is the MoSME box `deps:{k}`.
pub const DEPS_BOX: &str = "deps";

/// The 23 per-language dependency & package-management specialists, matching
/// `CodeLanguage::REGISTRY` keys (with `js_ts` for the contract spelling):
/// `(key, label, ecosystem)`. Append-only.
pub const DEPS_ECOSYSTEMS: [(&str, &str, &str); 23] = [
    ("rust", "Rust dependencies (Cargo / crates.io)", "cargo"),
    (
        "python",
        "Python dependencies (pyproject / pip / uv / poetry)",
        "pypi",
    ),
    (
        "c",
        "C dependencies (pkg-config / Make / CMake / vcpkg)",
        "c-pkg",
    ),
    ("cpp", "C++ dependencies (CMake / vcpkg / Conan)", "cpp-pkg"),
    (
        "js_ts",
        "JS/TS dependencies (npm / pnpm / yarn / bun)",
        "npm",
    ),
    (
        "web",
        "Web asset/CDN dependencies (SRI / import maps)",
        "web-pkg",
    ),
    (
        "go",
        "Go dependencies (go.mod / go.sum / Go proxy)",
        "gomod",
    ),
    ("java", "Java dependencies (Maven / Gradle)", "maven"),
    ("csharp", "C#/.NET dependencies (NuGet / csproj)", "nuget"),
    ("php", "PHP dependencies (Composer / Packagist)", "composer"),
    (
        "ruby",
        "Ruby dependencies (Bundler / Gemfile / RubyGems)",
        "rubygems",
    ),
    (
        "swift",
        "Swift dependencies (SwiftPM / Package.swift)",
        "swiftpm",
    ),
    (
        "kotlin",
        "Kotlin dependencies (Gradle KTS / Maven)",
        "gradle-kts",
    ),
    ("sql", "SQL migrations/driver dependencies", "sql-pkg"),
    (
        "dart",
        "Dart/Flutter dependencies (pubspec.yaml / pub.dev)",
        "pub",
    ),
    (
        "scala",
        "Scala dependencies (sbt / Coursier / Maven)",
        "sbt",
    ),
    (
        "shell",
        "Shell/OS package dependencies (apt / apk / brew)",
        "os-pkg",
    ),
    (
        "powershell",
        "PowerShell dependencies (PSGallery / modules)",
        "psgallery",
    ),
    (
        "assembly_x86_64",
        "x86-64 ABI/linker/libc dependencies",
        "abi-link",
    ),
    (
        "solidity",
        "Solidity dependencies (Foundry / Hardhat / npm)",
        "sol-pkg",
    ),
    ("lua", "Lua dependencies (LuaRocks / rockspec)", "luarocks"),
    ("r", "R dependencies (renv / CRAN / DESCRIPTION)", "cran"),
    (
        "haskell",
        "Haskell dependencies (Stack / Cabal / Hackage)",
        "hackage",
    ),
];

/// The frozen registry index of a dependency specialist key.
pub fn deps_index(key: &str) -> Option<usize> {
    DEPS_ECOSYSTEMS.iter().position(|(k, _, _)| *k == key)
}

/// The label of a dependency specialist key.
pub fn deps_label(key: &str) -> Option<&'static str> {
    DEPS_ECOSYSTEMS
        .iter()
        .find(|(k, _, _)| *k == key)
        .map(|(_, label, _)| *label)
}

/// The naming rule for dependency specialist boxes: unique keys from
/// [`DEPS_ECOSYSTEMS`].
pub fn validate_deps_box_names(keys: &[String]) -> anyhow::Result<()> {
    validate_box_names(DEPS_BOX, keys, true)?;
    for key in keys {
        anyhow::ensure!(
            deps_index(key).is_some(),
            "deps box '{key}' is not a registered dependency ecosystem (expected one of {})",
            DEPS_ECOSYSTEMS
                .iter()
                .map(|(k, _, _)| *k)
                .collect::<Vec<_>>()
                .join("|")
        );
    }
    Ok(())
}

/// The label a coding box carries for `key`: the registry's label when the
/// key is a known language, the key itself otherwise (a config may name a
/// language this build does not know; the box is still well-formed).
fn coding_label(key: &str) -> &str {
    CODING_LANGUAGES
        .iter()
        .chain(EXTENDED_CODING_LANGUAGES.iter())
        .chain(PROMOTED_CODING_LANGUAGES.iter())
        .find(|(k, _)| *k == key)
        .map_or(key, |(_, label)| *label)
}

/// The coding student's MoSME spec for an explicit box list: one box per
/// entry of `languages`, each holding `experts_per_box` micro experts named
/// `coding:<lang>/micro_<i>`. [`coding_student_spec`] is this function at the
/// default box set.
///
/// The list order *is* the box order: box `i` of the router's output is
/// `coding:{languages[i]}`, so a config's `coding_boxes` pins every
/// checkpoint's routing layout. Micro-expert sizing follows
/// `docs/Mixture-of-Specialized-Micro-Experts.md`: many tiny experts beat a
/// few large ones, so the *box* count per language stays small here and the
/// expert *width* (the trunk's `intermediate_size`, FFN/4–FFN/8 of a dense
/// feed-forward) is what makes each expert micro. Fallible for the same
/// reason `validate` is: a spec with zero experts, an unreadable name or an
/// impossible top-k is a caller mistake that should name the argument at
/// fault.
pub fn coding_spec_for(
    languages: &[String],
    experts_per_box: usize,
    top_box: usize,
    top_expert: usize,
) -> anyhow::Result<MosmeSpec> {
    anyhow::ensure!(
        experts_per_box >= 1,
        "experts_per_box must be at least 1, got {experts_per_box}"
    );
    validate_coding_box_names(languages)?;
    anyhow::ensure!(
        (1..=languages.len()).contains(&top_box),
        "top_box must be in [1, {}], got {top_box}",
        languages.len()
    );
    anyhow::ensure!(
        top_expert >= 1 && top_expert <= experts_per_box,
        "top_expert must be in [1, {experts_per_box}], got {top_expert}"
    );
    let spec = MosmeSpec {
        boxes: languages
            .iter()
            .map(|key| {
                let label = coding_label(key);
                BoxSpec::new(
                    format!("coding:{key}"),
                    format!("{label} specialist"),
                    (0..experts_per_box)
                        .map(|i| {
                            ExpertSpec::new(
                                format!("coding:{key}/micro_{i}"),
                                format!("{label} micro expert {i}"),
                            )
                            .with_tags(&["coding", key])
                        })
                        .collect(),
                )
            })
            .collect(),
        top_box,
        top_expert,
        route_on_tokens: true,
        balance: BalanceWeights::default(),
    };
    spec.validate()?;
    Ok(spec)
}

/// The coding student's MoSME spec at the default box set: one box per
/// [`CODING_LANGUAGES`] entry. This is [`coding_spec_for`] with the six
/// shipped keys; a [`crate::student::StudentConfig`] builds its spec from its
/// own `coding_boxes` list instead, which defaults to exactly these.
pub fn coding_student_spec(
    experts_per_box: usize,
    top_box: usize,
    top_expert: usize,
) -> anyhow::Result<MosmeSpec> {
    let names: Vec<String> = CODING_LANGUAGES
        .iter()
        .map(|(key, _)| (*key).to_string())
        .collect();
    coding_spec_for(&names, experts_per_box, top_box, top_expert)
}

/// Per-box expert counts and enabled flags — the spec stripped of everything
/// the tensors do not need.
#[derive(Debug, Clone, PartialEq)]
pub struct BoxLayout {
    enabled: Vec<Vec<bool>>,
}

impl BoxLayout {
    pub fn new(enabled: Vec<Vec<bool>>) -> Self {
        Self { enabled }
    }

    pub fn num_boxes(&self) -> usize {
        self.enabled.len()
    }

    pub fn experts_in(&self, box_idx: usize) -> usize {
        self.enabled.get(box_idx).map_or(0, Vec::len)
    }

    pub fn experts_per_box(&self) -> Vec<usize> {
        self.enabled.iter().map(Vec::len).collect()
    }

    pub fn total_experts(&self) -> usize {
        self.enabled.iter().map(Vec::len).sum()
    }

    pub fn is_enabled(&self, box_idx: usize, expert_idx: usize) -> bool {
        self.enabled
            .get(box_idx)
            .and_then(|b| b.get(expert_idx))
            .copied()
            .unwrap_or(false)
    }

    pub fn enabled_in(&self, box_idx: usize) -> usize {
        self.enabled
            .get(box_idx)
            .map_or(0, |b| b.iter().filter(|e| **e).count())
    }

    pub fn enabled(&self) -> &[Vec<bool>] {
        &self.enabled
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_spec() -> MosmeSpec {
        MosmeSpec {
            boxes: vec![
                BoxSpec::new(
                    "coding",
                    "Code",
                    vec![
                        ExpertSpec::new("coding/rust", "Rust")
                            .with_tags(&["rust", "memory-safety"]),
                        ExpertSpec::new("coding/python", "Python").with_tags(&["python"]),
                        ExpertSpec::new("coding/secure", "Secure code review")
                            .with_tags(&["security", "bugs"]),
                    ],
                ),
                // Deliberately ragged: 3 experts then 2.
                BoxSpec::new(
                    "cyber",
                    "Cybersecurity",
                    vec![
                        ExpertSpec::new("cyber/netsec", "Network security"),
                        ExpertSpec::new("cyber/malware", "Malware analysis"),
                    ],
                ),
            ],
            top_box: 1,
            top_expert: 1,
            route_on_tokens: true,
            balance: BalanceWeights::default(),
        }
    }

    fn sample_index() -> ExpertIndex {
        let spec = sample_spec();
        let mut boxes = Vec::new();
        let mut global = 0usize;
        for (bi, b) in spec.boxes.iter().enumerate() {
            let experts = b
                .experts
                .iter()
                .enumerate()
                .map(|(ei, e)| {
                    let entry = ExpertEntry {
                        id: e.id.clone(),
                        label: e.label.clone(),
                        index: ei,
                        global_index: global,
                        kind: ExpertKind::Mlp {
                            hidden_size: 32,
                            intermediate_size: 64,
                        },
                        enabled: e.enabled,
                        num_parameters: 4096,
                        weights: WeightLocator {
                            checkpoint: None,
                            param_path: format!("vit.layers.1.mlp.boxes.{bi}.experts.{ei}"),
                            sha256: format!("{:064x}", global),
                        },
                        tags: e.tags.clone(),
                        category: None,
                        subfield: None,
                    };
                    global += 1;
                    entry
                })
                .collect();
            boxes.push(BoxEntry {
                id: b.id.clone(),
                label: b.label.clone(),
                index: bi,
                experts,
                category: None,
            });
        }
        ExpertIndex {
            schema_version: INDEX_SCHEMA_VERSION,
            model_id: "deadbeefcafef00d".into(),
            site: SiteKind::Mlp,
            routing: RoutingSpec {
                cond_size: 8,
                hidden_size: 32,
                route_on_tokens: true,
                top_box: 1,
                top_expert: 1,
                balance: BalanceWeights::default(),
            },
            boxes,
        }
    }

    #[test]
    fn test_index_json_roundtrip() -> anyhow::Result<()> {
        let index = sample_index();
        let restored = ExpertIndex::from_json(&index.to_json()?)?;
        assert_eq!(index, restored);
        assert_eq!(restored.num_boxes(), 2);
        assert_eq!(restored.num_experts(), 5);
        assert_eq!(restored.experts_per_box(), vec![3, 2]);
        Ok(())
    }

    #[test]
    fn test_wire_format_is_externally_readable() -> anyhow::Result<()> {
        // An engine in another language depends on this encoding, so pin it.
        // serde's default externally-tagged form would emit {"Mlp":{...}},
        // which nobody outside Rust should have to know about.
        let json = sample_index().to_json()?;
        assert!(json.contains(r#""kind": "mlp""#), "{json}");
        assert!(json.contains(r#""site": "mlp""#));
        assert!(json.contains(r#""id": "coding/rust""#));
        assert!(
            !json.contains(r#""Mlp""#),
            "must not leak Rust enum encoding"
        );

        // The discriminant must sit *in* the entry, not one level down. An
        // earlier version emitted `"kind": {"kind": "mlp", ...}`, which this
        // test did not catch because the inner substring still matched.
        assert!(
            !json.contains(r#""kind": {"#),
            "kind must be flattened into the entry, not nested:\n{json}"
        );
        assert!(
            json.contains(r#""hidden_size": 32"#),
            "flattened kind fields must appear at the entry level:\n{json}"
        );

        // ...and the shape fields still round-trip into the right variant.
        let back = ExpertIndex::from_json(&json)?;
        assert!(matches!(
            back.boxes[0].experts[0].kind,
            ExpertKind::Mlp {
                hidden_size: 32,
                intermediate_size: 64
            }
        ));
        Ok(())
    }

    #[test]
    fn test_expert_lookup_by_id_and_position() -> anyhow::Result<()> {
        let index = sample_index();
        let (b, e) = index.expert("cyber/malware").context("expected expert")?;
        assert_eq!(b.id, "cyber");
        assert_eq!(e.index, 1);
        assert_eq!(e.global_index, 4, "flattened order continues across boxes");
        assert!(index.expert("nope").is_none());
        assert_eq!(
            index.resolve(0, 2).context("expected resolve")?.id,
            "coding/secure"
        );
        assert!(index.resolve(9, 0).is_none());
        Ok(())
    }

    #[test]
    fn test_validate_rejects_duplicate_ids() -> anyhow::Result<()> {
        let mut index = sample_index();
        index.boxes[1].experts[0].id = "coding/rust".into();
        let err = index
            .validate()
            .err()
            .context("expected the operation to fail")?
            .to_string();
        assert!(err.contains("duplicate expert id"), "{err}");

        let mut index = sample_index();
        index.boxes[1].id = "coding".into();
        assert!(index
            .validate()
            .err()
            .context("expected the operation to fail")?
            .to_string()
            .contains("duplicate box id"));
        Ok(())
    }

    #[test]
    fn test_validate_rejects_inconsistent_indices() -> anyhow::Result<()> {
        let mut index = sample_index();
        index.boxes[1].index = 7;
        assert!(index
            .validate()
            .err()
            .context("expected the operation to fail")?
            .to_string()
            .contains("claims index 7"));

        let mut index = sample_index();
        index.boxes[1].experts[0].global_index = 99;
        let err = index
            .validate()
            .err()
            .context("expected the operation to fail")?
            .to_string();
        assert!(err.contains("global index 99"), "{err}");
        Ok(())
    }

    #[test]
    fn test_validate_rejects_an_all_disabled_box() -> anyhow::Result<()> {
        // Masking every logit in a box to -inf makes the softmax denominator
        // zero and the gates NaN. Refusing the index is the only safe move.
        let mut index = sample_index();
        for expert in &mut index.boxes[1].experts {
            expert.enabled = false;
        }
        let err = index
            .validate()
            .err()
            .context("expected the operation to fail")?
            .to_string();
        assert!(err.contains("disabled") && err.contains("NaN"), "{err}");

        let mut spec = sample_spec();
        spec.boxes[0]
            .experts
            .iter_mut()
            .for_each(|e| e.enabled = false);
        assert!(spec.validate().is_err());
        Ok(())
    }

    #[test]
    fn test_validate_rejects_a_mismatched_site() -> anyhow::Result<()> {
        let mut index = sample_index();
        index.boxes[0].experts[0].kind = ExpertKind::Adapter {
            rank: 4,
            alpha: 4.0,
            in_features: 32,
            out_features: 10,
        };
        let err = index
            .validate()
            .err()
            .context("expected the operation to fail")?
            .to_string();
        assert!(err.contains("adapter expert in a mlp index"), "{err}");
        Ok(())
    }

    #[test]
    fn test_validate_rejects_a_hash_that_is_not_a_digest() -> anyhow::Result<()> {
        // An index whose per-expert hash is empty or truncated cannot back
        // the "content hash of this expert's parameters" it claims.
        let not_hex = "z".repeat(64);
        for bad in ["", "deadbeef", not_hex.as_str()] {
            let mut index = sample_index();
            index.boxes[0].experts[1].weights.sha256 = bad.to_string();
            let err = index
                .validate()
                .err()
                .context("expected the operation to fail")?
                .to_string();
            assert!(err.contains("64-digit hex digest"), "{bad:?}: {err}");
        }
        Ok(())
    }

    #[test]
    fn test_validate_rejects_a_checkpoint_outside_the_index_dir() -> anyhow::Result<()> {
        for bad in ["../escape.mpk", "/etc/passwd", "a/../../b.mpk", ""] {
            let mut index = sample_index();
            index.boxes[1].experts[0].weights.checkpoint = Some(PathBuf::from(bad));
            let err = index
                .validate()
                .err()
                .context("expected the operation to fail")?
                .to_string();
            assert!(err.contains("plain relative"), "{bad:?}: {err}");
        }
        let mut index = sample_index();
        index.boxes[1].experts[0].weights.checkpoint = Some(PathBuf::from("cyber-netsec.mpk"));
        index.validate()?;
        Ok(())
    }

    #[test]
    fn test_render_survives_a_multibyte_model_id() {
        // The id comes from a file; a byte slice at 16 used to split a
        // multi-byte character and panic.
        let mut index = sample_index();
        index.model_id = "ééééééééééééééééé".into(); // 17 two-byte chars
        let rendered = index.render();
        assert!(rendered.contains(&"é".repeat(16)), "{rendered}");
        assert!(!rendered.contains(&"é".repeat(17)), "{rendered}");
    }

    #[test]
    fn test_index_file_write_leaves_no_tmp_behind() -> anyhow::Result<()> {
        let dir = std::env::temp_dir().join(format!("expert-index-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let path = dir.join("model.index.json");
        let index = sample_index();
        index.write(&path)?;
        index.write(&path)?;
        assert_eq!(ExpertIndex::read(&path)?, index);
        let names: Vec<String> = std::fs::read_dir(&dir)?
            .map(|e| Ok(e?.file_name().to_string_lossy().into_owned()))
            .collect::<anyhow::Result<_>>()?;
        assert_eq!(names, ["model.index.json"], "{names:?}");
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn test_validate_rejects_unknown_schema_version() -> anyhow::Result<()> {
        let mut index = sample_index();
        index.schema_version = 99;
        assert!(index
            .validate()
            .err()
            .context("expected the operation to fail")?
            .to_string()
            .contains("schema version 99"));
        Ok(())
    }

    #[test]
    fn test_spec_extension_lands_disabled() -> anyhow::Result<()> {
        // The hot-swap contract: a newly added expert must arrive switched
        // off, so growing a model is provably an identity until someone
        // enables it deliberately.
        let spec = sample_spec();
        let grown = spec.extended_with("coding", ExpertSpec::new("coding/go", "Go"))?;

        assert_eq!(grown.experts_per_box(), vec![4, 2]);
        let (bi, ei) = grown.position("coding/go").context("expected position")?;
        assert_eq!((bi, ei), (0, 3));
        assert!(
            !grown.boxes[0].experts[3].enabled,
            "new experts must land disabled"
        );
        assert!(grown.is_superset_of(&spec));
        assert!(!spec.is_superset_of(&grown));

        assert!(spec
            .extended_with("nonexistent", ExpertSpec::new("a/b", "B"))
            .is_err());
        // A duplicate id is caught by the validate() inside extended_with.
        assert!(spec
            .extended_with("coding", ExpertSpec::new("coding/rust", "Rust again"))
            .is_err());
        Ok(())
    }

    #[test]
    fn test_layout_projection() {
        let mut spec = sample_spec();
        spec.boxes[0].experts[1].enabled = false;
        let layout = spec.layout();
        assert_eq!(layout.num_boxes(), 2);
        assert_eq!(layout.experts_per_box(), vec![3, 2]);
        assert_eq!(layout.total_experts(), 5);
        assert!(layout.is_enabled(0, 0));
        assert!(!layout.is_enabled(0, 1));
        assert_eq!(layout.enabled_in(0), 2);
        assert_eq!(layout.enabled_in(1), 2);
        // Out-of-range queries answer rather than panic.
        assert!(!layout.is_enabled(9, 9));
        assert_eq!(layout.experts_in(9), 0);
    }

    #[test]
    fn test_flat_spec_is_a_single_box() {
        let spec = MosmeSpec::flat(4);
        assert_eq!(spec.boxes.len(), 1);
        assert_eq!(spec.num_experts(), 4);
        assert!(spec.validate().is_ok());
        // Degenerate input is clamped rather than producing an invalid spec.
        assert_eq!(MosmeSpec::flat(0).num_experts(), 1);
    }

    #[test]
    fn test_spec_file_roundtrip() -> anyhow::Result<()> {
        let dir = std::env::temp_dir().join(format!("mosme-spec-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let path = dir.join("boxes.json");

        let spec = sample_spec();
        spec.write(&path)?;
        assert_eq!(MosmeSpec::read(&path)?, spec);

        // Defaults let a minimal hand-written spec parse.
        std::fs::write(
            &path,
            r#"{"boxes":[{"id":"a","label":"A","experts":[{"id":"a/x","label":"X"}]}]}"#,
        )?;
        let minimal = MosmeSpec::read(&path)?;
        assert_eq!(minimal.top_box, 1);
        assert!(minimal.route_on_tokens);
        assert!(minimal.boxes[0].experts[0].enabled);

        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn test_render_lists_every_expert() {
        let rendered = sample_index().render();
        for id in [
            "coding/rust",
            "coding/python",
            "coding/secure",
            "cyber/netsec",
        ] {
            assert!(rendered.contains(id), "{id} missing from:\n{rendered}");
        }
        assert!(rendered.contains("boxes=2"));
    }

    #[test]
    fn test_coding_student_spec_validates_and_round_trips() -> anyhow::Result<()> {
        let spec = coding_student_spec(4, 1, 2)?;
        assert_eq!(spec.boxes.len(), CODING_LANGUAGES.len());
        assert_eq!(spec.experts_per_box(), vec![4; CODING_LANGUAGES.len()]);
        assert_eq!(spec.num_experts(), 4 * CODING_LANGUAGES.len());
        assert_eq!(spec.top_box, 1);
        assert_eq!(spec.top_expert, 2);
        assert!(spec.route_on_tokens);
        // Every shipped language has exactly one box, at its vec position.
        for (idx, (key, _)) in CODING_LANGUAGES.iter().enumerate() {
            assert_eq!(spec.boxes[idx].id, format!("coding:{key}"));
            assert!(spec.position(&format!("coding:{key}/micro_0")).is_some());
        }
        // Deterministic: two calls build the same document.
        assert_eq!(spec, coding_student_spec(4, 1, 2)?);
        // serde round-trip: the authoring document parses back identically.
        let text = serde_json::to_string_pretty(&spec)?;
        let back: MosmeSpec = serde_json::from_str(&text)?;
        back.validate()?;
        assert_eq!(spec, back);
        Ok(())
    }

    #[test]
    fn test_coding_student_spec_has_no_duplicate_ids() -> anyhow::Result<()> {
        // The registry is fixed, so duplicates would be a bug in this file;
        // validate() is the check every consumer relies on, so prove it
        // catches a tampered duplicate here.
        let mut spec = coding_student_spec(2, 1, 1)?;
        spec.validate()?;
        spec.boxes[1].experts[0].id = spec.boxes[0].experts[0].id.clone();
        assert!(spec
            .validate()
            .err()
            .context("expected the operation to fail")?
            .to_string()
            .contains("duplicate expert id"));
        spec = coding_student_spec(2, 1, 1)?;
        spec.boxes[1].id = spec.boxes[0].id.clone();
        assert!(spec
            .validate()
            .err()
            .context("expected the operation to fail")?
            .to_string()
            .contains("duplicate box id"));
        Ok(())
    }

    #[test]
    fn test_coding_student_spec_rejects_bad_sizes() -> anyhow::Result<()> {
        assert!(coding_student_spec(0, 1, 1)
            .err()
            .context("expected the operation to fail")?
            .to_string()
            .contains("experts_per_box"));
        assert!(coding_student_spec(4, 0, 1)
            .err()
            .context("expected the operation to fail")?
            .to_string()
            .contains("top_box"));
        assert!(coding_student_spec(4, CODING_LANGUAGES.len() + 1, 1)
            .err()
            .context("expected the operation to fail")?
            .to_string()
            .contains("top_box"));
        assert!(coding_student_spec(2, 1, 3)
            .err()
            .context("expected the operation to fail")?
            .to_string()
            .contains("top_expert"));
        Ok(())
    }

    #[test]
    fn test_coding_spec_for_builds_a_configured_box_set() -> anyhow::Result<()> {
        // The default builder is the explicit-list builder at the shipped
        // six — same document, byte for byte.
        let six: Vec<String> = CODING_LANGUAGES
            .iter()
            .map(|(key, _)| (*key).to_string())
            .collect();
        assert_eq!(
            coding_student_spec(2, 1, 1)?,
            coding_spec_for(&six, 2, 1, 1)?
        );

        // The ten-language set: the extended four land after the shipped
        // six, with the registry's labels and the usual expert naming.
        let ten: Vec<String> = six
            .iter()
            .cloned()
            .chain(
                EXTENDED_CODING_LANGUAGES
                    .iter()
                    .map(|(key, _)| (*key).to_string()),
            )
            .collect();
        let spec = coding_spec_for(&ten, 2, 1, 1)?;
        assert_eq!(spec.boxes.len(), 10);
        assert_eq!(spec.boxes[6].id, "coding:go");
        assert_eq!(spec.boxes[6].label, "Go specialist");
        assert_eq!(spec.boxes[9].id, "coding:php");
        assert!(spec.position("coding:csharp/micro_1").is_some());
        assert_eq!(spec.experts_per_box(), vec![2; 10]);
        spec.validate()?;

        // A reordered list is a reordered router: the list order is the box
        // order, so a config pins its checkpoints' layout.
        let shuffled = coding_spec_for(&["go".to_string(), "rust".to_string()], 1, 1, 1)?;
        assert_eq!(shuffled.boxes[0].id, "coding:go");
        assert_eq!(shuffled.boxes[1].id, "coding:rust");

        // Bad lists are errors naming the argument at fault.
        assert!(coding_spec_for(&[], 1, 1, 1)
            .err()
            .context("expected the operation to fail")?
            .to_string()
            .contains("at least one"));
        assert!(coding_spec_for(&["Go".to_string()], 1, 1, 1)
            .err()
            .context("expected the operation to fail")?
            .to_string()
            .contains("invalid"));
        assert!(
            coding_spec_for(&["rust".to_string(), "rust".to_string()], 1, 1, 1)
                .err()
                .context("expected the operation to fail")?
                .to_string()
                .contains("duplicate")
        );
        assert!(coding_spec_for(&six, 1, 7, 1)
            .err()
            .context("expected the operation to fail")?
            .to_string()
            .contains("top_box"));

        // The graduated four left the planned list; what remains is
        // genuinely future work.
        for graduated in ["go", "java", "csharp", "php"] {
            assert!(!PLANNED_CODING_LANGUAGES.contains(&graduated));
        }
        assert_eq!(PLANNED_CODING_LANGUAGES.len(), 6);
        Ok(())
    }

    #[test]
    fn test_with_field_boxes_appends_after_the_coding_boxes() -> anyhow::Result<()> {
        let base = coding_student_spec(2, 1, 1)?;
        let spec = base.with_field_boxes(&["pentest".to_string(), "dfir".to_string()], 2)?;
        // The coding prefix is untouched: same boxes, same order, same experts.
        assert_eq!(spec.boxes[..CODING_LANGUAGES.len()], base.boxes[..]);
        assert_eq!(spec.boxes.len(), CODING_LANGUAGES.len() + 2);
        assert_eq!(spec.boxes[6].id, "field:pentest");
        assert_eq!(spec.boxes[7].id, "field:dfir");
        assert_eq!(spec.experts_per_box(), vec![2; CODING_LANGUAGES.len() + 2]);
        // Field experts are named under their box and enabled from the start.
        let (bi, ei) = spec
            .position("field:pentest/micro_1")
            .context("expected position")?;
        assert_eq!((bi, ei), (6, 1));
        assert!(spec.boxes[6].experts.iter().all(|e| e.enabled));
        // Deterministic, and the extended spec still validates.
        assert_eq!(
            spec,
            base.with_field_boxes(&["pentest".to_string(), "dfir".to_string()], 2)?
        );
        spec.validate()?;
        Ok(())
    }

    #[test]
    fn test_with_field_boxes_rejects_bad_names_and_duplicates() -> anyhow::Result<()> {
        let base = coding_student_spec(1, 1, 1)?;
        for bad in ["", "Pentest", "pen test", "pentest/recon", "pentest_recon"] {
            let err = base
                .with_field_boxes(&[bad.to_string()], 1)
                .err()
                .context("expected the operation to fail")?
                .to_string();
            assert!(err.contains("invalid"), "{bad}: {err}");
        }
        let err = base
            .with_field_boxes(&["pentest".to_string(), "pentest".to_string()], 1)
            .err()
            .context("expected the operation to fail")?
            .to_string();
        assert!(err.contains("duplicate"), "{err}");
        assert!(base
            .with_field_boxes(&["pentest".to_string()], 0)
            .err()
            .context("expected the operation to fail")?
            .to_string()
            .contains("experts_per_box"));
        // An empty field list is the identity, not an error.
        assert_eq!(base.with_field_boxes(&[], 1)?, base);
        Ok(())
    }

    #[test]
    fn test_legacy_index_without_taxonomy_fields_loads_unchanged() -> anyhow::Result<()> {
        // An index written before Stage 4 has no category/subfield keys. It
        // must still parse, validate, and re-serialize byte for byte.
        let json = sample_index().to_json()?;
        assert!(!json.contains("\"category\""), "absent fields are omitted");
        assert!(!json.contains("\"subfield\""));
        let back = ExpertIndex::from_json(&json)?;
        assert_eq!(back.to_json()?, json);
        back.validate_with_taxonomy(&crate::taxonomy::Taxonomy::builtin())?;
        Ok(())
    }

    #[test]
    fn test_taxonomy_fields_round_trip_and_validate() -> anyhow::Result<()> {
        let taxonomy = crate::taxonomy::Taxonomy::builtin();
        let mut index = sample_index();
        index.boxes[0].category = Some("coding".into());
        index.boxes[0].experts[0].subfield = Some("coding/rust".into());
        index.boxes[1].experts[1].category = Some("cyber-defensive".into());
        index.boxes[1].experts[1].subfield = Some("cyber-defensive/malware-analysis".into());
        let json = index.to_json()?;
        let back = ExpertIndex::from_json(&json)?;
        assert_eq!(back, index);
        back.validate_with_taxonomy(&taxonomy)?;
        let (b, e) = back.expert("coding/rust").context("expected expert")?;
        assert_eq!(back.expert_category(b, e), Some("coding"));
        let (b, e) = back.expert("cyber/malware").context("expected expert")?;
        assert_eq!(back.expert_category(b, e), Some("cyber-defensive"));
        let (b, e) = back.expert("cyber/netsec").context("expected expert")?;
        assert_eq!(back.expert_category(b, e), None);
        Ok(())
    }

    #[test]
    fn test_validate_rejects_inconsistent_taxonomy_fields() -> anyhow::Result<()> {
        let taxonomy = crate::taxonomy::Taxonomy::builtin();

        // Syntax and consistency are checked by plain `validate`.
        let mut index = sample_index();
        index.boxes[0].category = Some("Coding!".into());
        assert!(index.validate().is_err());

        let mut index = sample_index();
        index.boxes[0].category = Some("coding".into());
        index.boxes[0].experts[0].category = Some("math".into());
        assert!(index
            .validate()
            .err()
            .context("expected the operation to fail")?
            .to_string()
            .contains("inside box"));

        let mut index = sample_index();
        index.boxes[0].category = Some("coding".into());
        index.boxes[0].experts[0].subfield = Some("math/algebra".into());
        assert!(index
            .validate()
            .err()
            .context("expected the operation to fail")?
            .to_string()
            .contains("outside its category"));

        let mut index = sample_index();
        index.boxes[0].experts[0].subfield = Some("no-slash".into());
        assert!(index.validate().is_err());

        // Existence is checked against the taxonomy the caller names.
        let mut index = sample_index();
        index.boxes[0].category = Some("quantum-basket-weaving".into());
        index.validate()?;
        assert!(index.validate_with_taxonomy(&taxonomy).is_err());

        let mut index = sample_index();
        index.boxes[0].category = Some("coding".into());
        index.boxes[0].experts[0].subfield = Some("coding/cobol".into());
        index.validate()?;
        assert!(index.validate_with_taxonomy(&taxonomy).is_err());
        Ok(())
    }

    #[test]
    fn test_contract_registry_is_complete_and_append_only() {
        assert_eq!(CYBERSECURITY_FIELDS.len(), 18);
        assert_eq!(PROMOTED_CODING_LANGUAGES.len(), 13);
        assert_eq!(cybersecurity_index("secure_code_review"), Some(0));
        assert_eq!(cybersecurity_index("pentest_methodology"), Some(17));
        assert_eq!(cybersecurity_index("pentest"), None);
        assert_eq!(
            cybersecurity_label("ctf_pwn"),
            Some("CTF binary exploitation")
        );
        let groups: BTreeSet<&str> = CYBERSECURITY_FIELDS.iter().map(|(_, _, g)| *g).collect();
        assert_eq!(
            groups,
            ["defensive", "offensive_research"].into_iter().collect()
        );
        // The planned list is wholly promoted, in order, as the first six.
        for (planned, (promoted, _)) in PLANNED_CODING_LANGUAGES
            .iter()
            .zip(PROMOTED_CODING_LANGUAGES.iter())
        {
            assert_eq!(planned, promoted);
        }
    }

    #[test]
    fn test_cybersecurity_boxes_append_and_validate() -> anyhow::Result<()> {
        let names = |keys: &[&str]| keys.iter().map(|k| (*k).to_string()).collect::<Vec<_>>();
        let spec = coding_student_spec(2, 1, 1)?
            .with_cybersecurity_boxes(&names(&["hardening", "ctf_web"]), 2)?;
        let ids: Vec<&str> = spec.boxes.iter().map(|b| b.id.as_str()).collect();
        assert_eq!(
            &ids[6..],
            ["cybersecurity:hardening", "cybersecurity:ctf_web"]
        );
        assert_eq!(
            spec.boxes[6].experts[1].id,
            "cybersecurity:hardening/micro_1"
        );
        assert!(spec
            .with_cybersecurity_boxes(&names(&["pentest"]), 2)
            .is_err());
        assert!(coding_student_spec(2, 1, 1)?
            .with_cybersecurity_boxes(&names(&["hardening", "hardening"]), 2)
            .is_err());
        // Underscores are admitted for coding and cybersecurity keys only.
        validate_coding_box_names(&names(&["assembly_x86_64"]))?;
        assert!(validate_field_box_names(&names(&["dfir_lab"])).is_err());
        // Box-level disabling: names must exist, one box must stay enabled.
        let off = spec.with_disabled_boxes(&names(&["coding:rust"]))?;
        assert_eq!(off.box_enabled().iter().filter(|e| !**e).count(), 1);
        assert!(spec.with_disabled_boxes(&names(&["coding:cobol"])).is_err());
        let every: Vec<String> = spec.boxes.iter().map(|b| b.id.clone()).collect();
        assert!(spec.with_disabled_boxes(&every).is_err());
        // An old spec without the flag reads back enabled.
        let text = r#"{"boxes":[{"id":"a","label":"A","experts":[{"id":"a/0","label":"0"}]}]}"#;
        let old: MosmeSpec = serde_json::from_str(text)?;
        assert_eq!(old.box_enabled(), [true]);
        Ok(())
    }
}
