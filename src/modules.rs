//! Layered expert modules: one shared base plus one plug-in expert module per
//! MoSME box, stored layer by layer as sorted, separately addressable
//! safetensors files, the way Peregrine stores a model directory.
//!
//! # What a module is
//!
//! A [`GeometricStudent`] routes every MoSME feed-forward through boxes
//! (`coding:rust`, `cybersecurity:hardening`, ...). Everything a box owns is
//! one **expert module**, named by its [`ModuleId`] (`coding/rust`):
//!
//! - at every MoSME site (trunk layer `i`) and in the probe router: the box's
//!   own expert router and micro-expert mask, the box's column of the box
//!   router weight and its bias entry (and selection-bias entry when present);
//! - at every MoSME site: the box's micro experts.
//!
//! Everything else -- embedding, attention, norms, dense feed-forwards, the
//! geometric stream and the readout -- is the **base**. A module's tensors are
//! stored relative to its box (`model.layers.3.mlp.experts.1.fc_in.weight`,
//! `probe.box_router.weight`), so the same files compose into any layout.
//!
//! # Directory layout
//!
//! ```text
//! manifest.json                    the sorted index of every file below
//! config.json                      the base student config (layout included)
//! base/base.json                   the base part of the index
//! base/embed.safetensors           token embedding, time embedder
//! base/head.safetensors            the head: geometric stream and readout
//! base/layer-000.safetensors ...   one file per trunk layer
//! base/norm.safetensors            final norm
//! experts/<group>/<key>/expert.json
//! experts/<group>/<key>/layer-001.safetensors ...  one file per MoSME layer
//! experts/<group>/<key>/probe.safetensors          the probe-router slice
//! ```
//!
//! Each `*.safetensors` file is plain safetensors (`F32`, little endian, the
//! header padded to 8 bytes with spaces), readable by Peregrine's reader and
//! by [`crate::import::open_index`]. Tensor data are laid out in the header's
//! sorted name order and tile the data section exactly.
//!
//! `expert.json` and `base/base.json` are self-contained: `manifest.json` is
//! the merged, sorted index ([`ModuleStore::manifest`]) and is rewritten by
//! [`ModuleStore::write_manifest`]. A trainer adding one expert writes only
//! that expert's directory, so concurrent expert jobs never share a file.
//!
//! # Composition and the exact identity
//!
//! [`ModuleStore::compose`] builds a student from the base and any subset of
//! the stored experts. Under [`LayoutPolicy::Full`] the composed router keeps
//! a box for every module of the base layout, and a box whose module is
//! absent is zero-filled and switched off with a `-inf` box-router logit
//! ([`StudentConfig::disabled_boxes`], [`crate::mosme::HierarchicalRouter`]'s
//! box mask). `exp(-inf - max) == 0` exactly, so the absent box's gate is
//! exactly zero, every other gate is untouched, and its contribution
//! `0 * expert(x)` is exactly zero: an absent expert is an exact identity.
//! [`LayoutPolicy::Minimal`] builds only the selected boxes. Both are
//! certified at tolerance 0 ([`certificates`]).
//!
//! An expert records the base digest it was trained against; composing it
//! onto any other base is refused.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context, Result};
use burn::module::{Module, ModuleMapper, ModuleVisitor, Param, ParamId};
use burn::tensor::{backend::Backend, Bool, Int, Tensor, TensorData};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::expert_index::{
    cybersecurity_index, cybersecurity_label, deps_index, deps_label, validate_field_box_names,
    CODING_LANGUAGES, CYBERSECURITY_BOX, CYBERSECURITY_FIELDS, DEPS_BOX, DEPS_ECOSYSTEMS,
    EXTENDED_CODING_LANGUAGES, PROMOTED_CODING_LANGUAGES,
};
use crate::mosme::TrainableSet;
use crate::student::{CodeLanguage, GeometricStudent, StudentConfig};

/// Version of the module directory format. Bump on any breaking change.
pub const FORMAT_VERSION: u32 = 1;
/// The merged index at the directory root.
pub const MANIFEST_FILE: &str = "manifest.json";
/// The base student config at the directory root.
pub const CONFIG_FILE: &str = "config.json";
/// The base part of the index.
pub const BASE_PART_FILE: &str = "base/base.json";
/// Each expert's part of the index, inside its directory.
pub const EXPERT_PART_FILE: &str = "expert.json";
/// The only dtype this format writes.
pub const DTYPE: &str = "F32";
/// The `format` value in every safetensors header's `__metadata__`.
pub const SAFETENSORS_FORMAT_TAG: &str = "unifur-modules/1";

// ------------------------------------------------------------ module ids --

/// One expert module: the contract's `(box, key)` pair, which is the MoSME box
/// `{group}:{key}` and the directory `experts/{group}/{key}`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ModuleId {
    /// `coding`, `cybersecurity` or `field`.
    pub group: String,
    /// The domain key within the group (`rust`, `hardening`, ...).
    pub key: String,
}

impl ModuleId {
    /// Parse `group/key` or the box id `group:key`. Coding keys go through
    /// [`CodeLanguage::parse`] and come back as the registry key (so the
    /// contract's `js_ts` names the shipped `jsts` box); cybersecurity keys
    /// must be contract fields; field keys follow the field-box naming rule.
    pub fn parse(text: &str) -> Result<Self> {
        let text = text.trim();
        let (group, key) = text
            .split_once('/')
            .or_else(|| text.split_once(':'))
            .with_context(|| format!("module '{text}' must be 'group/key' (e.g. coding/rust)"))?;
        let key = match group {
            "coding" => CodeLanguage::parse(key)?.name().to_string(),
            CYBERSECURITY_BOX => {
                ensure!(
                    cybersecurity_index(key).is_some(),
                    "'{key}' is not a cybersecurity field of the domain contract (expected one \
                     of {})",
                    CYBERSECURITY_FIELDS
                        .iter()
                        .map(|(k, _, _)| *k)
                        .collect::<Vec<_>>()
                        .join("|")
                );
                key.to_string()
            }
            DEPS_BOX => {
                let normalized = if key == "jsts" { "js_ts" } else { key };
                ensure!(
                    deps_index(normalized).is_some(),
                    "'{key}' is not a dependency ecosystem (expected one of {})",
                    DEPS_ECOSYSTEMS
                        .iter()
                        .map(|(k, _, _)| *k)
                        .collect::<Vec<_>>()
                        .join("|")
                );
                normalized.to_string()
            }
            "field" => {
                validate_field_box_names(&[key.to_string()])?;
                key.to_string()
            }
            other => bail!(
                "unknown module group '{other}' in '{text}' (expected coding, cybersecurity, \
                 deps or field)"
            ),
        };
        Ok(Self {
            group: group.to_string(),
            key,
        })
    }

    /// The module of a domain-contract `(box, key)` pair, strictly: the one
    /// canonical mapping from the contract's spelling to the box name.
    ///
    /// The box name **is** the contract key -- underscores included, which
    /// coding and cybersecurity box names admit -- with one exception: the
    /// contract's `coding/js_ts` is the frozen registry box `coding:jsts`.
    /// A key the contract does not list is refused (no aliases here; aliases
    /// are [`Self::parse`]'s business).
    pub fn from_contract(group: &str, contract_key: &str) -> Result<Self> {
        let key = match group {
            "coding" => {
                let lang = CodeLanguage::REGISTRY
                    .iter()
                    .find(|l| contract_key_of_language(**l) == contract_key)
                    .with_context(|| {
                        format!("'{contract_key}' is not a language of the domain contract")
                    })?;
                lang.name().to_string()
            }
            CYBERSECURITY_BOX => {
                ensure!(
                    cybersecurity_index(contract_key).is_some(),
                    "'{contract_key}' is not a cybersecurity field of the domain contract"
                );
                contract_key.to_string()
            }
            DEPS_BOX => {
                ensure!(
                    deps_index(contract_key).is_some(),
                    "'{contract_key}' is not a registered dependency ecosystem"
                );
                contract_key.to_string()
            }
            other => bail!("'{other}' is not a box of the domain contract"),
        };
        Ok(Self {
            group: group.to_string(),
            key,
        })
    }

    /// The domain contract's spelling of this module's key: the box key,
    /// except `coding:jsts`, which the contract spells `js_ts`. The inverse
    /// of [`Self::from_contract`]; pack and job names use it.
    pub fn contract_key(&self) -> String {
        match (self.group.as_str(), CodeLanguage::parse(&self.key)) {
            ("coding", Ok(lang)) => contract_key_of_language(lang).to_string(),
            _ => self.key.clone(),
        }
    }

    /// `group/contract_key`: the contract's domain id.
    pub fn contract_domain(&self) -> String {
        format!("{}/{}", self.group, self.contract_key())
    }

    /// The MoSME box id, `group:key`.
    pub fn box_id(&self) -> String {
        format!("{}:{}", self.group, self.key)
    }

    /// The module directory relative to the store root.
    pub fn rel_dir(&self) -> String {
        format!("experts/{}/{}", self.group, self.key)
    }

    /// The frozen registry index: the [`CodeLanguage`] index for a coding
    /// module, the [`CYBERSECURITY_FIELDS`] position for a cybersecurity one,
    /// `None` for a free-form field box.
    pub fn domain_index(&self) -> Option<usize> {
        match self.group.as_str() {
            "coding" => CodeLanguage::parse(&self.key).ok().map(CodeLanguage::index),
            CYBERSECURITY_BOX => cybersecurity_index(&self.key),
            DEPS_BOX => deps_index(&self.key),
            _ => None,
        }
    }

    /// The registry label, when the registry has one.
    pub fn label(&self) -> Option<String> {
        match self.group.as_str() {
            "coding" => CODING_LANGUAGES
                .iter()
                .chain(EXTENDED_CODING_LANGUAGES.iter())
                .chain(PROMOTED_CODING_LANGUAGES.iter())
                .find(|(k, _)| *k == self.key)
                .map(|(_, label)| (*label).to_string()),
            CYBERSECURITY_BOX => cybersecurity_label(&self.key).map(str::to_string),
            DEPS_BOX => deps_label(&self.key).map(str::to_string),
            _ => None,
        }
    }

    /// Canonical order across groups: coding, field, cybersecurity, deps -- the
    /// order a [`StudentConfig`] appends its box lists in.
    fn group_rank(&self) -> usize {
        match self.group.as_str() {
            "coding" => 0,
            "field" => 1,
            CYBERSECURITY_BOX => 2,
            _ => 3,
        }
    }

    /// Canonical order: group, then registry index, then key.
    fn sort_key(&self) -> (usize, usize, String) {
        (
            self.group_rank(),
            self.domain_index().unwrap_or(usize::MAX),
            self.key.clone(),
        )
    }
}

impl std::fmt::Display for ModuleId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}/{}", self.group, self.key)
    }
}

/// The domain contract's key for a language: the registry key, except
/// `JsTs`, which the contract (and `CodeLanguage`'s serde form) spells
/// `js_ts`.
fn contract_key_of_language(lang: CodeLanguage) -> &'static str {
    match lang {
        CodeLanguage::JsTs => "js_ts",
        other => other.name(),
    }
}

/// Every module the domain contract names, in registry order: the 23 coding
/// languages, then the 18 cybersecurity fields.
pub fn contract_modules() -> Vec<ModuleId> {
    CodeLanguage::REGISTRY
        .iter()
        .map(|l| ModuleId {
            group: "coding".into(),
            key: l.name().into(),
        })
        .chain(CYBERSECURITY_FIELDS.iter().map(|(k, _, _)| ModuleId {
            group: CYBERSECURITY_BOX.into(),
            key: (*k).into(),
        }))
        .collect()
}

/// Every per-language dependency specialist module (23 ecosystems matching
/// `CodeLanguage::REGISTRY`). Kept separate from [`contract_modules`] so v1
/// manifests stay at 41 domains.
pub fn deps_modules() -> Vec<ModuleId> {
    DEPS_ECOSYSTEMS
        .iter()
        .map(|(k, _, _)| ModuleId {
            group: DEPS_BOX.into(),
            key: (*k).into(),
        })
        .collect()
}

/// All 64 specialist modules: the 41 v1 coding/cybersecurity modules plus the
/// 23 per-language dependency specialists.
pub fn all_specialist_modules() -> Vec<ModuleId> {
    contract_modules()
        .into_iter()
        .chain(deps_modules())
        .collect()
}

// ------------------------------------------------------------- manifest --

/// How a stored tensor maps back onto a model parameter.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SliceKind {
    /// The whole parameter (`param_path` may hold a `{box}` placeholder).
    #[default]
    Whole,
    /// The parameter's slice at the box index along its last axis (a box
    /// router's weight column, bias entry or selection-bias entry).
    Column,
}

/// One tensor in a module file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorEntry {
    /// The safetensors tensor name.
    pub name: String,
    /// The Burn parameter path it restores; expert tensors carry `{box}` where
    /// the composed box index goes.
    pub param_path: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    #[serde(default)]
    pub slice: SliceKind,
}

/// One safetensors file of the store.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileEntry {
    /// Relative to the store root, `/`-separated.
    pub path: String,
    pub sha256: String,
    pub bytes: u64,
    /// The trunk layer the file holds, `None` for embed, head, norm and probe.
    pub layer: Option<usize>,
    /// Sorted by name.
    pub tensors: Vec<TensorEntry>,
}

/// The base part of the index (`base/base.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BasePart {
    pub format_version: u32,
    /// sha256 over every base tensor (name, dtype, shape, bytes), sorted by
    /// name: the identity an expert records it was trained against.
    pub base_digest: String,
    /// The exported student's config; its box lists are the base layout.
    pub student_config: StudentConfig,
    /// Box ids of the base layout, in router order.
    pub layout: Vec<String>,
    pub parameters: usize,
    /// Sorted by path.
    pub files: Vec<FileEntry>,
}

/// One expert's part of the index (`experts/<group>/<key>/expert.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExpertPart {
    pub format_version: u32,
    pub module: ModuleId,
    pub box_id: String,
    /// The domain contract's id, `box/contract_key` (`coding/js_ts`).
    #[serde(default)]
    pub contract_domain: String,
    /// The frozen registry index ([`ModuleId::domain_index`]).
    pub domain_index: Option<usize>,
    pub label: Option<String>,
    /// The base digest the expert's weights were trained against.
    pub trained_against_base: String,
    /// sha256 over the module's tensors, sorted by name.
    pub module_digest: String,
    pub experts_per_box: usize,
    pub parameters: usize,
    /// Sorted by path.
    pub files: Vec<FileEntry>,
    /// Where the weights came from (export, training run, step), free form.
    #[serde(default)]
    pub provenance: serde_json::Value,
}

/// One expert's row in the merged index.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DomainEntry {
    pub module: ModuleId,
    pub box_id: String,
    /// The domain contract's id, `box/contract_key` (`coding/js_ts`).
    #[serde(default)]
    pub contract_domain: String,
    pub domain_index: Option<usize>,
    pub label: Option<String>,
    pub trained_against_base: String,
    pub module_digest: String,
    pub parameters: usize,
}

/// The merged, sorted index at the store root (`manifest.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Manifest {
    pub format_version: u32,
    pub base_digest: String,
    pub student_config: StudentConfig,
    pub layout: Vec<String>,
    pub base_parameters: usize,
    /// Every stored expert, in canonical module order.
    pub domains: Vec<DomainEntry>,
    /// Every file of the store, base and experts, sorted by path.
    pub files: Vec<FileEntry>,
}

// --------------------------------------------------------- tensor plumbing --

/// One parameter read out of a module: its path segments, shape and values.
#[derive(Debug, Clone)]
struct RawParam {
    path: Vec<String>,
    id: ParamId,
    shape: Vec<usize>,
    data: Vec<f32>,
}

/// Every float parameter of `module`, in visiting order. Fails on a non-`f32`
/// element type (this format stores `F32` only and promises bit-exactness).
fn read_params<B: Backend, M: Module<B>>(module: &M) -> Result<Vec<RawParam>> {
    struct Reader {
        path: Vec<String>,
        out: Vec<Result<RawParam>>,
    }
    impl<B: Backend> ModuleVisitor<B> for Reader {
        fn enter_module(&mut self, name: &str, container_type: &str) {
            _ = container_type; // path matching is by module name only
            self.path.push(name.to_owned());
        }
        fn exit_module(&mut self, name: &str, container_type: &str) {
            _ = container_type;
            if self.path.last().is_some_and(|last| last.as_str() == name) {
                self.path.pop();
            }
        }
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<B, D>>) {
            let data = param.val().into_data();
            let path = self.path.clone();
            let shape = data.shape.to_vec();
            self.out.push(
                data.to_vec::<f32>()
                    .map_err(|err| {
                        anyhow::anyhow!(
                            "parameter {} is not f32 ({err:?}); modules store F32 only",
                            path.join(".")
                        )
                    })
                    .map(|values| RawParam {
                        path,
                        id: param.id,
                        shape,
                        data: values,
                    }),
            );
        }
    }
    let mut reader = Reader {
        path: Vec::new(),
        out: Vec::new(),
    };
    module.visit(&mut reader);
    reader.out.into_iter().collect()
}

/// Paths, ids and shapes only, without copying values.
fn param_shapes<B: Backend, M: Module<B>>(module: &M) -> Vec<(String, ParamId, Vec<usize>)> {
    struct Shapes {
        path: Vec<String>,
        out: Vec<(String, ParamId, Vec<usize>)>,
    }
    impl<B: Backend> ModuleVisitor<B> for Shapes {
        fn enter_module(&mut self, name: &str, container_type: &str) {
            _ = container_type; // path matching is by module name only
            self.path.push(name.to_owned());
        }
        fn exit_module(&mut self, name: &str, container_type: &str) {
            _ = container_type;
            if self.path.last().is_some_and(|last| last.as_str() == name) {
                self.path.pop();
            }
        }
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<B, D>>) {
            self.out
                .push((self.path.join("."), param.id, param.dims().to_vec()));
        }
    }
    let mut shapes = Shapes {
        path: Vec::new(),
        out: Vec::new(),
    };
    module.visit(&mut shapes);
    shapes.out
}

/// Where a router lives.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Site {
    /// The MoSME feed-forward of trunk layer `i`.
    Layer(usize),
    /// The student's probe router.
    Probe,
}

impl Site {
    fn prefix(self) -> String {
        match self {
            Self::Layer(i) => format!("model.layers.{i}.mlp"),
            Self::Probe => "probe".to_string(),
        }
    }

    fn expert_file(self) -> String {
        match self {
            Self::Layer(i) => format!("layer-{i:03}.safetensors"),
            Self::Probe => "probe.safetensors".to_string(),
        }
    }

    fn layer(self) -> Option<usize> {
        match self {
            Self::Layer(i) => Some(i),
            Self::Probe => None,
        }
    }
}

/// The base file a parameter belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum BaseFile {
    Embed,
    Head,
    Layer(usize),
    Norm,
}

impl BaseFile {
    fn path(self) -> String {
        match self {
            Self::Embed => "base/embed.safetensors".to_string(),
            Self::Head => "base/head.safetensors".to_string(),
            Self::Layer(i) => format!("base/layer-{i:03}.safetensors"),
            Self::Norm => "base/norm.safetensors".to_string(),
        }
    }

    fn layer(self) -> Option<usize> {
        match self {
            Self::Layer(i) => Some(i),
            _ => None,
        }
    }
}

/// What a parameter is, for the split.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Role {
    Base {
        file: BaseFile,
        name: String,
    },
    /// Owned whole by box `box_idx`.
    Whole {
        box_idx: usize,
        site: Site,
        name: String,
        template: String,
    },
    /// One column per box, along the last axis.
    Column {
        site: Site,
        name: String,
    },
    /// Derived from the composition (the box mask): never stored.
    Derived,
}

fn parse_index(segment: &str, what: &str, path: &[String]) -> Result<usize> {
    segment.parse::<usize>().with_context(|| {
        format!(
            "parameter {} has a non-numeric {what} '{segment}'",
            path.join(".")
        )
    })
}

/// `path` joined with `{box}` in place of the segment at `at`.
fn box_template(path: &[String], at: usize) -> String {
    path.iter()
        .enumerate()
        .map(|(i, s)| if i == at { "{box}" } else { s.as_str() })
        .collect::<Vec<_>>()
        .join(".")
}

/// Classify a router parameter; `start` is the index of the first segment
/// after the router itself.
fn classify_router(site: Site, path: &[String], start: usize) -> Result<Role> {
    let prefix = site.prefix();
    let rest: Vec<&str> = path.iter().skip(start).map(String::as_str).collect();
    Ok(match rest.as_slice() {
        ["box_router", "linear", leaf] => Role::Column {
            site,
            name: format!("{prefix}.box_router.{leaf}"),
        },
        ["box_router", "balance_bias"] => Role::Column {
            site,
            name: format!("{prefix}.box_router.balance_bias"),
        },
        ["box_mask"] => Role::Derived,
        ["expert_routers", k, tail @ ..] if !tail.is_empty() => Role::Whole {
            box_idx: parse_index(k, "box index", path)?,
            site,
            name: format!("{prefix}.expert_router.{}", tail.join(".")),
            template: box_template(path, start + 1),
        },
        ["masks", k] => Role::Whole {
            box_idx: parse_index(k, "box index", path)?,
            site,
            name: format!("{prefix}.mask"),
            template: box_template(path, start + 1),
        },
        _ => bail!(
            "router parameter {} has a shape this format does not know; refusing to guess its \
             owner",
            path.join(".")
        ),
    })
}

/// Which module (or the base) owns the parameter at `path`.
fn classify(path: &[String]) -> Result<Role> {
    let strs: Vec<&str> = path.iter().map(String::as_str).collect();
    Ok(match strs.as_slice() {
        ["trunk", "layers", i, "mlp", "Hierarchical", "router", ..] => {
            let layer = parse_index(i, "layer index", path)?;
            classify_router(Site::Layer(layer), path, 6)?
        }
        ["trunk", "layers", i, "mlp", "Hierarchical", "boxes", k, j, tail @ ..]
            if !tail.is_empty() =>
        {
            let layer = parse_index(i, "layer index", path)?;
            let box_idx = parse_index(k, "box index", path)?;
            let expert = parse_index(j, "expert index", path)?;
            Role::Whole {
                box_idx,
                site: Site::Layer(layer),
                name: format!(
                    "model.layers.{layer}.mlp.experts.{expert}.{}",
                    tail.join(".")
                ),
                template: box_template(path, 6),
            }
        }
        ["probe", ..] => classify_router(Site::Probe, path, 1)?,
        ["trunk", "layers", i, tail @ ..] => {
            let layer = parse_index(i, "layer index", path)?;
            Role::Base {
                file: BaseFile::Layer(layer),
                name: format!("model.layers.{layer}.{}", tail.join(".")),
            }
        }
        ["trunk", "final_norm", tail @ ..] => Role::Base {
            file: BaseFile::Norm,
            name: format!("model.final_norm.{}", tail.join(".")),
        },
        ["trunk", first, tail @ ..]
            if matches!(
                *first,
                "token_embedding" | "position_embedding" | "time_embedder"
            ) =>
        {
            let mut name = format!("model.{first}");
            if !tail.is_empty() {
                name = format!("{name}.{}", tail.join("."));
            }
            Role::Base {
                file: BaseFile::Embed,
                name,
            }
        }
        ["trunk", tail @ ..] => Role::Base {
            file: BaseFile::Head,
            name: format!("model.{}", tail.join(".")),
        },
        _ => Role::Base {
            file: BaseFile::Head,
            name: path.join("."),
        },
    })
}

/// A tensor ready to be written: name, restore path, shape and values.
#[derive(Debug, Clone, PartialEq)]
pub struct OwnedTensor {
    pub name: String,
    pub param_path: String,
    pub slice: SliceKind,
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

impl OwnedTensor {
    fn entry(&self) -> TensorEntry {
        TensorEntry {
            name: self.name.clone(),
            param_path: self.param_path.clone(),
            dtype: DTYPE.to_string(),
            shape: self.shape.clone(),
            slice: self.slice,
        }
    }
}

/// The tensors of one file, before writing.
#[derive(Debug, Clone, PartialEq)]
pub struct FileTensors {
    pub path: String,
    pub layer: Option<usize>,
    /// Sorted by name.
    pub tensors: Vec<OwnedTensor>,
}

/// A student split into its base and its enabled boxes' modules.
#[derive(Debug, Clone)]
pub struct Split {
    pub config: StudentConfig,
    pub layout: Vec<String>,
    /// Sorted by path.
    pub base: Vec<FileTensors>,
    /// Paths relative to the store root, sorted.
    pub experts: BTreeMap<ModuleId, Vec<FileTensors>>,
    /// Box index of every module in `experts`.
    pub box_index: BTreeMap<ModuleId, usize>,
}

impl Split {
    /// sha256 of the base tensors.
    pub fn base_digest(&self) -> String {
        tensors_digest(self.base.iter().flat_map(|f| f.tensors.iter()))
    }

    /// sha256 of one module's tensors.
    pub fn module_digest(&self, module: &ModuleId) -> Option<String> {
        self.experts
            .get(module)
            .map(|files| tensors_digest(files.iter().flat_map(|f| f.tensors.iter())))
    }

    /// The base digest and every module's digest.
    pub fn digests(&self) -> ModuleDigests {
        ModuleDigests {
            base: self.base_digest(),
            experts: self
                .experts
                .keys()
                .filter_map(|m| self.module_digest(m).map(|d| (m.clone(), d)))
                .collect(),
        }
    }
}

/// Per-module digests of a student: what "bit-identical" is checked against.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModuleDigests {
    pub base: String,
    pub experts: BTreeMap<ModuleId, String>,
}

/// sha256 over tensors sorted by name: for each, the length-prefixed name,
/// dtype, shape (u64 little endian) and little-endian element bytes.
fn tensors_digest<'a>(tensors: impl Iterator<Item = &'a OwnedTensor>) -> String {
    let mut sorted: Vec<&OwnedTensor> = tensors.collect();
    sorted.sort_by(|a, b| a.name.cmp(&b.name));
    let mut sha = Sha256::new();
    let mut part = |bytes: &[u8]| {
        sha.update(u64::try_from(bytes.len()).unwrap_or(u64::MAX).to_le_bytes());
        sha.update(bytes);
    };
    for tensor in sorted {
        part(tensor.name.as_bytes());
        part(DTYPE.as_bytes());
        let dims: Vec<u8> = tensor
            .shape
            .iter()
            .flat_map(|d| u64::try_from(*d).unwrap_or(u64::MAX).to_le_bytes())
            .collect();
        part(&dims);
        part(&f32_le_bytes(&tensor.data));
    }
    hex(&sha.finalize())
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn f32_le_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// The module of every box of `config`'s layout, in router order.
fn layout_modules(config: &StudentConfig) -> Result<Vec<ModuleId>> {
    config
        .box_ids()
        .iter()
        .map(|id| ModuleId::parse(id))
        .collect()
}

/// Split a student into its base files and one module per enabled box.
///
/// A disabled box ([`StudentConfig::disabled_boxes`]) is absent by
/// definition and is not exported; its router columns and weights are
/// dropped. Everything else is written exactly, bit for bit.
pub fn split_student<B: Backend<FloatElem = f32>>(model: &GeometricStudent<B>) -> Result<Split> {
    let config = model.config().clone();
    let layout = config.box_ids();
    let modules = layout_modules(&config)?;
    let disabled: BTreeSet<&String> = config.disabled_boxes.iter().collect();
    let enabled: Vec<bool> = layout.iter().map(|id| !disabled.contains(id)).collect();
    let is_enabled = |box_idx: usize| enabled.get(box_idx).copied().unwrap_or(false);
    let mut base: BTreeMap<BaseFile, Vec<OwnedTensor>> = BTreeMap::new();
    let mut experts: BTreeMap<ModuleId, BTreeMap<Site, Vec<OwnedTensor>>> = BTreeMap::new();
    for param in read_params(model)? {
        let param_path = param.path.join(".");
        match classify(&param.path)? {
            Role::Base { file, name } => base.entry(file).or_default().push(OwnedTensor {
                name,
                param_path,
                slice: SliceKind::Whole,
                shape: param.shape,
                data: param.data,
            }),
            Role::Whole {
                box_idx,
                site,
                name,
                template,
            } => {
                let module = modules.get(box_idx).with_context(|| {
                    format!("{param_path} names box {box_idx}, outside the config's layout")
                })?;
                if is_enabled(box_idx) {
                    experts
                        .entry(module.clone())
                        .or_default()
                        .entry(site)
                        .or_default()
                        .push(OwnedTensor {
                            name,
                            param_path: template,
                            slice: SliceKind::Whole,
                            shape: param.shape,
                            data: param.data,
                        });
                }
            }
            Role::Column { site, name } => {
                let width = param.shape.last().copied().unwrap_or(0);
                ensure!(
                    width == layout.len(),
                    "{param_path} has {width} box columns, the layout {}",
                    layout.len()
                );
                let slice_shape = column_shape(&param.shape);
                for (box_idx, module) in modules.iter().enumerate() {
                    if !is_enabled(box_idx) {
                        continue;
                    }
                    experts
                        .entry(module.clone())
                        .or_default()
                        .entry(site)
                        .or_default()
                        .push(OwnedTensor {
                            name: name.clone(),
                            param_path: param_path.clone(),
                            slice: SliceKind::Column,
                            shape: slice_shape.clone(),
                            data: column_of(&param.data, width, box_idx),
                        });
                }
            }
            Role::Derived => {}
        }
    }
    let base = base
        .into_iter()
        .map(|(file, mut tensors)| {
            tensors.sort_by(|a, b| a.name.cmp(&b.name));
            FileTensors {
                path: file.path(),
                layer: file.layer(),
                tensors,
            }
        })
        .collect();
    let box_index = modules
        .iter()
        .enumerate()
        .filter(|(i, _)| is_enabled(*i))
        .map(|(i, m)| (m.clone(), i))
        .collect();
    let experts = experts
        .into_iter()
        .map(|(module, sites)| {
            let files = sites
                .into_iter()
                .map(|(site, mut tensors)| {
                    tensors.sort_by(|a, b| a.name.cmp(&b.name));
                    FileTensors {
                        path: format!("{}/{}", module.rel_dir(), site.expert_file()),
                        layer: site.layer(),
                        tensors,
                    }
                })
                .collect();
            (module, files)
        })
        .collect();
    Ok(Split {
        config,
        layout,
        base,
        experts,
        box_index,
    })
}

/// The stored shape of one column of a `[.., K]` parameter: the leading dims,
/// or `[1]` for a rank-1 parameter.
fn column_shape(shape: &[usize]) -> Vec<usize> {
    match shape.split_last() {
        Some((_, lead)) if !lead.is_empty() => lead.to_vec(),
        _ => vec![1],
    }
}

/// Column `k` of row-major data whose last axis has `width` entries.
fn column_of(data: &[f32], width: usize, k: usize) -> Vec<f32> {
    data.iter().skip(k).step_by(width.max(1)).copied().collect()
}

/// Per-module digests of a live student.
pub fn module_digests<B: Backend<FloatElem = f32>>(
    model: &GeometricStudent<B>,
) -> Result<ModuleDigests> {
    Ok(split_student(model)?.digests())
}

// ----------------------------------------------------------- safetensors --

/// Encode a safetensors file: `[u64 LE header length][header JSON padded with
/// spaces to a multiple of 8][data]`, tensors in sorted name order, `F32`
/// little endian, with `metadata` under `__metadata__`.
pub fn encode_safetensors(
    tensors: &[OwnedTensor],
    metadata: &BTreeMap<String, String>,
) -> Result<Vec<u8>> {
    let mut sorted: Vec<&OwnedTensor> = tensors.iter().collect();
    sorted.sort_by(|a, b| a.name.cmp(&b.name));
    let mut header = serde_json::Map::new();
    if !metadata.is_empty() {
        header.insert(
            "__metadata__".to_string(),
            serde_json::to_value(metadata).context("serialize safetensors metadata")?,
        );
    }
    let mut offset = 0u64;
    let mut seen = BTreeSet::new();
    for tensor in &sorted {
        ensure!(
            seen.insert(tensor.name.as_str()),
            "tensor name {} appears twice in one file",
            tensor.name
        );
        let numel: usize = tensor.shape.iter().product();
        ensure!(
            numel == tensor.data.len(),
            "tensor {} has shape {:?} but {} values",
            tensor.name,
            tensor.shape,
            tensor.data.len()
        );
        let bytes = u64::try_from(tensor.data.len())? * 4;
        header.insert(
            tensor.name.clone(),
            serde_json::json!({
                "dtype": DTYPE,
                "shape": tensor.shape,
                "data_offsets": [offset, offset + bytes],
            }),
        );
        offset += bytes;
    }
    let mut header = serde_json::to_vec(&serde_json::Value::Object(header))
        .context("serialize safetensors header")?;
    while header.len() % 8 != 0 {
        header.push(b' ');
    }
    let mut out = Vec::with_capacity(8 + header.len() + usize::try_from(offset)?);
    out.extend_from_slice(&u64::try_from(header.len())?.to_le_bytes());
    out.extend_from_slice(&header);
    for tensor in &sorted {
        out.extend_from_slice(&f32_le_bytes(&tensor.data));
    }
    Ok(out)
}

/// Write `bytes` through a unique sibling temp file and a rename.
fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let parent = path
        .parent()
        .with_context(|| format!("{} has no parent directory", path.display()))?;
    fs::create_dir_all(parent).with_context(|| format!("create {}", parent.display()))?;
    let name = path
        .file_name()
        .with_context(|| format!("{} has no file name", path.display()))?
        .to_string_lossy();
    let unique = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp = parent.join(format!(".{name}.{}-{unique}.tmp", std::process::id()));
    {
        let mut file =
            fs::File::create(&tmp).with_context(|| format!("create {}", tmp.display()))?;
        file.write_all(bytes)
            .and_then(|()| file.sync_all())
            .with_context(|| format!("write {}", tmp.display()))?;
    }
    fs::rename(&tmp, path)
        .with_context(|| format!("rename {} to {}", tmp.display(), path.display()))
}

/// Write `value` as pretty JSON with a trailing newline, atomically.
pub fn write_json<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    let mut text = serde_json::to_vec_pretty(value).context("serialize JSON")?;
    text.push(b'\n');
    write_atomic(path, &text)
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    serde_json::from_slice(&bytes).with_context(|| format!("parse {}", path.display()))
}

/// Write one file of tensors under `root` and describe it.
fn write_file(root: &Path, file: &FileTensors, role: &str) -> Result<FileEntry> {
    let metadata: BTreeMap<String, String> = [
        ("format".to_string(), SAFETENSORS_FORMAT_TAG.to_string()),
        ("role".to_string(), role.to_string()),
    ]
    .into_iter()
    .collect();
    let bytes = encode_safetensors(&file.tensors, &metadata)?;
    write_atomic(&root.join(&file.path), &bytes)?;
    Ok(FileEntry {
        path: file.path.clone(),
        sha256: hex(&Sha256::digest(&bytes)),
        bytes: u64::try_from(bytes.len())?,
        layer: file.layer,
        tensors: file.tensors.iter().map(OwnedTensor::entry).collect(),
    })
}

/// Read one file back, checking its sha256 and that its header matches the
/// index entry tensor for tensor.
fn read_file(root: &Path, entry: &FileEntry) -> Result<Vec<(TensorEntry, Vec<f32>)>> {
    let path = root.join(&entry.path);
    let bytes = fs::read(&path).with_context(|| format!("read {}", path.display()))?;
    let sha = hex(&Sha256::digest(&bytes));
    ensure!(
        sha == entry.sha256,
        "{} has sha256 {sha}, the index records {}",
        entry.path,
        entry.sha256
    );
    let index = crate::import::open_index(&path)?;
    ensure!(
        index.len() == entry.tensors.len(),
        "{} holds {} tensors, the index records {}",
        entry.path,
        index.len(),
        entry.tensors.len()
    );
    let mut out = Vec::with_capacity(entry.tensors.len());
    for tensor in &entry.tensors {
        ensure!(
            tensor.dtype == DTYPE,
            "{}: tensor {} has dtype {}, this format reads {DTYPE} only",
            entry.path,
            tensor.name,
            tensor.dtype
        );
        let decoded = crate::import::read_tensor_f32(&path, &index, &tensor.name)?;
        ensure!(
            decoded.shape == tensor.shape,
            "{}: tensor {} has shape {:?}, the index records {:?}",
            entry.path,
            tensor.name,
            decoded.shape,
            tensor.shape
        );
        out.push((tensor.clone(), decoded.data));
    }
    Ok(out)
}

// ----------------------------------------------------------------- store --

/// How [`ModuleStore::compose`] lays out the boxes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayoutPolicy {
    /// Every box of the base layout, plus the selected modules the base
    /// layout lacks; boxes without a selected module are zero-filled and
    /// disabled. Box indices match the base wherever the base has the box.
    Full,
    /// Only the selected modules' boxes.
    Minimal,
}

impl std::str::FromStr for LayoutPolicy {
    type Err = anyhow::Error;
    fn from_str(text: &str) -> Result<Self> {
        match text {
            "full" => Ok(Self::Full),
            "minimal" => Ok(Self::Minimal),
            other => bail!("unknown layout '{other}' (expected full or minimal)"),
        }
    }
}

/// What to compose: the stored modules to load, and at most one module to
/// grow (fresh weights from the seeded constructor, router column zero) when
/// the store does not hold it.
#[derive(Debug, Clone)]
pub struct ComposeRequest {
    pub modules: Vec<ModuleId>,
    pub grow: Option<ModuleId>,
    pub layout: LayoutPolicy,
}

/// A module directory: the base part and every expert part found on disk.
#[derive(Debug, Clone)]
pub struct ModuleStore {
    root: PathBuf,
    pub base: BasePart,
    pub experts: BTreeMap<ModuleId, ExpertPart>,
}

/// Whether `dir` holds a base (`base/base.json`).
pub fn has_base(dir: &Path) -> bool {
    dir.join(BASE_PART_FILE).is_file()
}

fn sorted_dirs(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut out: Vec<PathBuf> = fs::read_dir(dir)
        .with_context(|| format!("list {}", dir.display()))?
        .map(|e| e.map(|e| e.path()))
        .collect::<std::io::Result<_>>()
        .with_context(|| format!("list {}", dir.display()))?;
    out.retain(|p| p.is_dir());
    out.sort();
    Ok(out)
}

impl ModuleStore {
    /// Read `base/base.json` and every `experts/*/*/expert.json`. Each part
    /// is checked for format version and placement; the files themselves are
    /// checked when read ([`Self::verify`], [`Self::compose`]).
    pub fn open(root: &Path) -> Result<Self> {
        let base: BasePart = read_json(&root.join(BASE_PART_FILE))?;
        ensure!(
            base.format_version == FORMAT_VERSION,
            "{} is module format {}, this build reads {FORMAT_VERSION}",
            root.join(BASE_PART_FILE).display(),
            base.format_version
        );
        base.student_config.validate()?;
        let mut experts = BTreeMap::new();
        let experts_dir = root.join("experts");
        if experts_dir.is_dir() {
            for group in sorted_dirs(&experts_dir)? {
                for key in sorted_dirs(&group)? {
                    let part_path = key.join(EXPERT_PART_FILE);
                    if !part_path.is_file() {
                        // A staging or half-written directory: not a module yet.
                        continue;
                    }
                    let part: ExpertPart = read_json(&part_path)?;
                    ensure!(
                        part.format_version == FORMAT_VERSION,
                        "{} is module format {}, this build reads {FORMAT_VERSION}",
                        part_path.display(),
                        part.format_version
                    );
                    let expected = root.join(part.module.rel_dir());
                    ensure!(
                        key == expected && part.box_id == part.module.box_id(),
                        "{} describes module {} but sits in {}",
                        part_path.display(),
                        part.module,
                        key.display()
                    );
                    experts.insert(part.module.clone(), part);
                }
            }
        }
        Ok(Self {
            root: root.to_path_buf(),
            base,
            experts,
        })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// The merged index: base and expert files sorted by path, experts in
    /// canonical module order.
    pub fn manifest(&self) -> Manifest {
        let mut files: Vec<FileEntry> = self.base.files.clone();
        for part in self.experts.values() {
            files.extend(part.files.iter().cloned());
        }
        files.sort_by(|a, b| a.path.cmp(&b.path));
        let mut domains: Vec<DomainEntry> = self
            .experts
            .values()
            .map(|p| DomainEntry {
                module: p.module.clone(),
                box_id: p.box_id.clone(),
                contract_domain: p.contract_domain.clone(),
                domain_index: p.domain_index,
                label: p.label.clone(),
                trained_against_base: p.trained_against_base.clone(),
                module_digest: p.module_digest.clone(),
                parameters: p.parameters,
            })
            .collect();
        domains.sort_by_key(|d| d.module.sort_key());
        Manifest {
            format_version: FORMAT_VERSION,
            base_digest: self.base.base_digest.clone(),
            student_config: self.base.student_config.clone(),
            layout: self.base.layout.clone(),
            base_parameters: self.base.parameters,
            domains,
            files,
        }
    }

    /// Rewrite `manifest.json` from the parts on disk.
    pub fn write_manifest(&self) -> Result<Manifest> {
        let manifest = self.manifest();
        write_json(&self.root.join(MANIFEST_FILE), &manifest)?;
        Ok(manifest)
    }

    /// Check every file's sha256 and header against the index, every expert's
    /// base digest against the base, every digest against the stored
    /// tensors, and that `manifest.json` is the merge of the parts. Returns
    /// one problem per entry; empty means clean.
    pub fn verify(&self) -> Result<Vec<String>> {
        let mut problems = Vec::new();
        match self.read_base() {
            Ok(tensors) => {
                let digest = tensors_digest(tensors.values());
                if digest != self.base.base_digest {
                    problems.push(format!(
                        "base tensors digest to {digest}, base.json records {}",
                        self.base.base_digest
                    ));
                }
            }
            Err(err) => problems.push(format!("base: {err:#}")),
        }
        for (module, part) in &self.experts {
            if part.trained_against_base != self.base.base_digest {
                problems.push(format!(
                    "{module} was trained against base {}, this store's base is {}",
                    part.trained_against_base, self.base.base_digest
                ));
            }
            match self.read_expert(module) {
                Ok(tensors) => {
                    let digest = tensors_digest(tensors.iter());
                    if digest != part.module_digest {
                        problems.push(format!(
                            "{module} tensors digest to {digest}, expert.json records {}",
                            part.module_digest
                        ));
                    }
                }
                Err(err) => problems.push(format!("{module}: {err:#}")),
            }
        }
        let manifest_path = self.root.join(MANIFEST_FILE);
        if manifest_path.is_file() {
            let on_disk: Manifest = read_json(&manifest_path)?;
            if on_disk != self.manifest() {
                problems.push(format!(
                    "{} is stale: it is not the merge of base.json and the expert.json files \
                     (run `expert_modules index`)",
                    manifest_path.display()
                ));
            }
        } else {
            problems.push(format!("{} is missing", manifest_path.display()));
        }
        Ok(problems)
    }

    /// Every base tensor, by parameter path.
    fn read_base(&self) -> Result<BTreeMap<String, OwnedTensor>> {
        let mut out = BTreeMap::new();
        for file in &self.base.files {
            for (entry, data) in read_file(&self.root, file)? {
                let path = entry.param_path.clone();
                let tensor = OwnedTensor {
                    name: entry.name,
                    param_path: entry.param_path,
                    slice: entry.slice,
                    shape: entry.shape,
                    data,
                };
                ensure!(
                    out.insert(path.clone(), tensor).is_none(),
                    "base parameter {path} is stored twice"
                );
            }
        }
        Ok(out)
    }

    /// Every tensor of one expert.
    fn read_expert(&self, module: &ModuleId) -> Result<Vec<OwnedTensor>> {
        let part = self
            .experts
            .get(module)
            .with_context(|| format!("the store holds no module {module}"))?;
        let mut out = Vec::new();
        for file in &part.files {
            for (entry, data) in read_file(&self.root, file)? {
                out.push(OwnedTensor {
                    name: entry.name,
                    param_path: entry.param_path,
                    slice: entry.slice,
                    shape: entry.shape,
                    data,
                });
            }
        }
        Ok(out)
    }

    /// The config a composition builds: the base config with its box lists
    /// laid out per `request.layout`, and every box without a loaded or grown
    /// module disabled.
    pub fn composed_config(&self, request: &ComposeRequest) -> Result<StudentConfig> {
        let mut wanted: Vec<ModuleId> = request.modules.clone();
        if let Some(grow) = &request.grow {
            ensure!(
                !self.experts.contains_key(grow),
                "{grow} is in the store; load it instead of growing it"
            );
            wanted.push(grow.clone());
        }
        let mut seen = BTreeSet::new();
        for module in &wanted {
            ensure!(seen.insert(module.clone()), "{module} is requested twice");
        }
        ensure!(
            !wanted.is_empty(),
            "a composition needs at least one expert module (the box router needs a box)"
        );
        for module in &request.modules {
            let part = self
                .experts
                .get(module)
                .with_context(|| format!("the store holds no module {module}"))?;
            ensure!(
                part.trained_against_base == self.base.base_digest,
                "refusing {module}: it was trained against base {}, this store's base is {}",
                part.trained_against_base,
                self.base.base_digest
            );
            ensure!(
                part.experts_per_box == self.base.student_config.experts_per_box,
                "refusing {module}: it holds {} micro experts per box, the base config {}",
                part.experts_per_box,
                self.base.student_config.experts_per_box
            );
        }
        let base_config = &self.base.student_config;
        let mut config = base_config.clone();
        let ordered = |group: &str, base_list: &[String]| -> Vec<String> {
            // Base order first (the boxes the base already has keep their
            // relative order), then the extra modules in registry order.
            let mut extras: Vec<&ModuleId> = wanted
                .iter()
                .filter(|m| m.group == group && !base_list.contains(&m.key))
                .collect();
            extras.sort_by_key(|m| m.sort_key());
            base_list
                .iter()
                .filter(|key| match request.layout {
                    LayoutPolicy::Full => true,
                    LayoutPolicy::Minimal => {
                        wanted.iter().any(|m| m.group == group && &m.key == *key)
                    }
                })
                .cloned()
                .chain(extras.into_iter().map(|m| m.key.clone()))
                .collect()
        };
        config.coding_boxes = ordered("coding", &base_config.coding_boxes);
        config.field_boxes = ordered("field", &base_config.field_boxes);
        config.cybersecurity_boxes = ordered(CYBERSECURITY_BOX, &base_config.cybersecurity_boxes);
        config.deps_boxes = ordered(DEPS_BOX, &base_config.deps_boxes);
        let present: BTreeSet<String> = wanted.iter().map(ModuleId::box_id).collect();
        config.disabled_boxes = config
            .box_ids()
            .into_iter()
            .filter(|id| !present.contains(id))
            .collect();
        config.top_box = config.top_box.clamp(1, config.max_top_box().max(1));
        config.validate()?;
        Ok(config)
    }

    /// Build a student from the base and the requested modules. Every
    /// parameter is restored from the files bit for bit; a box without a
    /// module is zero-filled and disabled; a grown module keeps the seeded
    /// constructor's weights for its experts and expert routers, with its box
    /// router columns set to zero.
    pub fn compose<B: Backend<FloatElem = f32>>(
        &self,
        request: &ComposeRequest,
        device: &B::Device,
    ) -> Result<(GeometricStudent<B>, StudentConfig)> {
        let config = self.composed_config(request)?;
        let model = GeometricStudent::<B>::new(&config, device)?;
        let model = self.load_into(model, request)?;
        Ok((model, config))
    }

    /// Overwrite every parameter of `model` (built from
    /// [`Self::composed_config`] for the same `request`) from the store.
    pub fn load_into<B: Backend<FloatElem = f32>>(
        &self,
        model: GeometricStudent<B>,
        request: &ComposeRequest,
    ) -> Result<GeometricStudent<B>> {
        let config = model.config().clone();
        let modules = layout_modules(&config)?;
        let name_of = |box_idx: usize| {
            modules
                .get(box_idx)
                .map(ToString::to_string)
                .unwrap_or_default() // audit-allow: an absent Option uses its existing default value; this does not discard a Result
        };
        let base = self.read_base()?;
        let mut loaded: BTreeMap<usize, BTreeMap<(String, SliceKind), OwnedTensor>> =
            BTreeMap::new();
        for module in &request.modules {
            let box_idx = modules
                .iter()
                .position(|m| m == module)
                .with_context(|| format!("{module} is not in the composed layout"))?;
            let mut by_path = BTreeMap::new();
            for tensor in self.read_expert(module)? {
                let key = (tensor.param_path.clone(), tensor.slice);
                ensure!(
                    by_path.insert(key, tensor).is_none(),
                    "{module} stores one parameter slice twice"
                );
            }
            loaded.insert(box_idx, by_path);
        }
        let grow_idx = match &request.grow {
            Some(module) => Some(
                modules
                    .iter()
                    .position(|m| m == module)
                    .with_context(|| format!("{module} is not in the composed layout"))?,
            ),
            None => None,
        };
        let mut plan: BTreeMap<String, Source> = BTreeMap::new();
        let mut used: BTreeSet<(usize, String, SliceKind)> = BTreeSet::new();
        let mut used_base: BTreeSet<String> = BTreeSet::new();
        for (path, _, shape) in param_shapes(&model) {
            let segments: Vec<String> = path.split('.').map(str::to_string).collect();
            let numel: usize = shape.iter().product();
            let source = match classify(&segments)? {
                Role::Base { .. } => {
                    let tensor = base
                        .get(&path)
                        .with_context(|| format!("the base files lack parameter {path}"))?;
                    ensure!(
                        tensor.shape == shape,
                        "base parameter {path} is stored as {:?}, the model has {shape:?}",
                        tensor.shape
                    );
                    used_base.insert(path.clone());
                    Source::Values(tensor.data.clone())
                }
                Role::Whole {
                    box_idx, template, ..
                } => match loaded.get(&box_idx) {
                    Some(tensors) => {
                        let tensor = tensors
                            .get(&(template.clone(), SliceKind::Whole))
                            .with_context(|| format!("{} lacks {template}", name_of(box_idx)))?;
                        ensure!(
                            tensor.shape == shape,
                            "{template} of {} is stored as {:?}, the model has {shape:?}",
                            name_of(box_idx),
                            tensor.shape
                        );
                        used.insert((box_idx, template.clone(), SliceKind::Whole));
                        Source::Values(tensor.data.clone())
                    }
                    None if grow_idx == Some(box_idx) => Source::Keep,
                    None => Source::Values(vec![0.0; numel]),
                },
                Role::Column { .. } => {
                    let width = shape.last().copied().unwrap_or(0);
                    let mut full = vec![0.0f32; numel];
                    for (box_idx, tensors) in &loaded {
                        let tensor = tensors
                            .get(&(path.clone(), SliceKind::Column))
                            .with_context(|| {
                                format!("{} lacks its column of {path}", name_of(*box_idx))
                            })?;
                        ensure!(
                            tensor.shape == column_shape(&shape),
                            "the {} column of {path} is stored as {:?}, the model needs {:?}",
                            name_of(*box_idx),
                            tensor.shape,
                            column_shape(&shape)
                        );
                        for (row, value) in tensor.data.iter().enumerate() {
                            if let Some(slot) = full.get_mut(row * width + box_idx) {
                                *slot = *value;
                            }
                        }
                        used.insert((*box_idx, path.clone(), SliceKind::Column));
                    }
                    Source::Values(full)
                }
                Role::Derived => Source::Keep,
            };
            plan.insert(path, source);
        }
        for (box_idx, tensors) in &loaded {
            for (path, slice) in tensors.keys() {
                ensure!(
                    used.contains(&(*box_idx, path.clone(), *slice)),
                    "{} stores {path}, which the composed model does not have (a different \
                     architecture?)",
                    name_of(*box_idx)
                );
            }
        }
        for path in base.keys() {
            ensure!(
                used_base.contains(path),
                "the base stores {path}, which the composed model does not have"
            );
        }
        let mut loader = Loader {
            path: Vec::new(),
            plan,
            error: None,
        };
        let model = model.map(&mut loader);
        if let Some(err) = loader.error {
            return Err(err);
        }
        ensure!(
            loader.plan.is_empty(),
            "{} planned parameters were never visited",
            loader.plan.len()
        );
        Ok(model)
    }

    /// Compose every stored module under the full layout: the import half of
    /// the export/import round trip.
    pub fn import<B: Backend<FloatElem = f32>>(
        &self,
        device: &B::Device,
    ) -> Result<(GeometricStudent<B>, StudentConfig)> {
        let request = ComposeRequest {
            modules: self.experts.keys().cloned().collect(),
            grow: None,
            layout: LayoutPolicy::Full,
        };
        self.compose(&request, device)
    }
}

/// Where a parameter's composed value comes from.
#[derive(Debug, Clone)]
enum Source {
    Values(Vec<f32>),
    /// Leave the constructed value (the box mask; a grown module's weights).
    Keep,
}

/// Replaces every planned parameter with its stored value, keeping the
/// parameter id and `require_grad`.
struct Loader {
    path: Vec<String>,
    plan: BTreeMap<String, Source>,
    error: Option<anyhow::Error>,
}

impl<B: Backend> ModuleMapper<B> for Loader {
    fn enter_module(&mut self, name: &str, container_type: &str) {
        _ = container_type; // path matching is by module name only
        self.path.push(name.to_owned());
    }
    fn exit_module(&mut self, name: &str, container_type: &str) {
        _ = container_type;
        if self.path.last().is_some_and(|last| last.as_str() == name) {
            self.path.pop();
        }
    }
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<B, D>>) -> Param<Tensor<B, D>> {
        let path = self.path.join(".");
        let values = match self.plan.remove(&path) {
            Some(Source::Values(values)) => values,
            Some(Source::Keep) => return param,
            None => {
                if self.error.is_none() {
                    self.error = Some(anyhow::anyhow!("no composed value for parameter {path}"));
                }
                return param;
            }
        };
        let (id, tensor, mapper) = param.consume();
        let shape = tensor.dims();
        let require_grad = tensor.is_require_grad();
        let device = tensor.device();
        let replaced = Tensor::<B, D>::from_data(TensorData::new(values, shape), &device);
        let replaced = if require_grad {
            replaced.require_grad()
        } else {
            replaced
        };
        Param::from_mapped_value(id, replaced, mapper)
    }
}

// ---------------------------------------------------------------- export --

/// Export a whole student: base files, one module per enabled box, the
/// parts and the merged manifest. `dir` must be empty, absent, or a store of
/// the same base (whose files are then rewritten identically).
pub fn export_student<B: Backend<FloatElem = f32>>(
    model: &GeometricStudent<B>,
    dir: &Path,
    provenance: serde_json::Value,
) -> Result<Manifest> {
    let split = split_student(model)?;
    let base_digest = split.base_digest();
    if has_base(dir) {
        let existing: BasePart = read_json(&dir.join(BASE_PART_FILE))?;
        ensure!(
            existing.base_digest == base_digest,
            "{} already holds base {}; refusing to export base {base_digest} over it",
            dir.display(),
            existing.base_digest
        );
    }
    fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
    let mut files = Vec::new();
    for file in &split.base {
        files.push(write_file(dir, file, "base")?);
    }
    files.sort_by(|a, b| a.path.cmp(&b.path));
    let parameters = split
        .base
        .iter()
        .flat_map(|f| f.tensors.iter())
        .map(|t| t.data.len())
        .sum();
    let base = BasePart {
        format_version: FORMAT_VERSION,
        base_digest: base_digest.clone(),
        student_config: split.config.clone(),
        layout: split.layout.clone(),
        parameters,
        files,
    };
    write_json(&dir.join(CONFIG_FILE), &split.config)?;
    write_json(&dir.join(BASE_PART_FILE), &base)?;
    for module in split.experts.keys() {
        write_expert_part(dir, &split, module, &base_digest, provenance.clone())?;
    }
    ModuleStore::open(dir)?.write_manifest()
}

/// Write one module's files and `expert.json` into `dir/experts/<group>/<key>`
/// through a staging directory renamed into place.
fn write_expert_part(
    dir: &Path,
    split: &Split,
    module: &ModuleId,
    base_digest: &str,
    provenance: serde_json::Value,
) -> Result<ExpertPart> {
    let files = split
        .experts
        .get(module)
        .with_context(|| format!("the student has no enabled box {}", module.box_id()))?;
    let target = dir.join(module.rel_dir());
    let parent = target
        .parent()
        .with_context(|| format!("{} has no parent", target.display()))?
        .to_path_buf();
    fs::create_dir_all(&parent).with_context(|| format!("create {}", parent.display()))?;
    let staging = parent.join(format!(".{}.staging-{}", module.key, std::process::id()));
    if staging.exists() {
        fs::remove_dir_all(&staging).with_context(|| format!("clear {}", staging.display()))?;
    }
    let mut entries = Vec::new();
    for file in files {
        let name = Path::new(&file.path)
            .file_name()
            .with_context(|| format!("{} has no file name", file.path))?
            .to_string_lossy()
            .to_string();
        let staged = FileTensors {
            path: name,
            layer: file.layer,
            tensors: file.tensors.clone(),
        };
        let mut entry = write_file(&staging, &staged, "expert")?;
        entry.path = file.path.clone();
        entries.push(entry);
    }
    entries.sort_by(|a, b| a.path.cmp(&b.path));
    let part = ExpertPart {
        format_version: FORMAT_VERSION,
        module: module.clone(),
        box_id: module.box_id(),
        contract_domain: module.contract_domain(),
        domain_index: module.domain_index(),
        label: module.label(),
        trained_against_base: base_digest.to_string(),
        module_digest: split
            .module_digest(module)
            .with_context(|| format!("no tensors for {module}"))?,
        experts_per_box: split.config.experts_per_box,
        parameters: files
            .iter()
            .flat_map(|f| f.tensors.iter())
            .map(|t| t.data.len())
            .sum(),
        files: entries,
        provenance,
    };
    write_json(&staging.join(EXPERT_PART_FILE), &part)?;
    if target.exists() {
        let old = parent.join(format!(".{}.old-{}", module.key, std::process::id()));
        if old.exists() {
            fs::remove_dir_all(&old).with_context(|| format!("clear {}", old.display()))?;
        }
        fs::rename(&target, &old).with_context(|| format!("move {} aside", target.display()))?;
        fs::rename(&staging, &target)
            .with_context(|| format!("move {} into place", staging.display()))?;
        fs::remove_dir_all(&old).with_context(|| format!("remove {}", old.display()))?;
    } else {
        fs::rename(&staging, &target)
            .with_context(|| format!("move {} into place", staging.display()))?;
    }
    Ok(part)
}

/// Export one module of a student into a store whose base the student was
/// composed from: only that module's files and `expert.json` are written.
/// Refuses when the student's base no longer digests to `base_digest` (the
/// base was not frozen).
pub fn export_expert<B: Backend<FloatElem = f32>>(
    model: &GeometricStudent<B>,
    module: &ModuleId,
    dir: &Path,
    base_digest: &str,
    provenance: serde_json::Value,
) -> Result<ExpertPart> {
    let split = split_student(model)?;
    let digest = split.base_digest();
    ensure!(
        digest == base_digest,
        "the student's base digests to {digest}, not the store's {base_digest}: the base moved, \
         so {module} cannot be exported against it"
    );
    write_expert_part(dir, &split, module, base_digest, provenance)
}

// ------------------------------------------------------ expert training --

/// The parameters one expert-only run may move, and how the box-router
/// tensors the experts share are kept bit-identical outside the trained
/// column.
///
/// Trainable: the module's expert routers and micro experts at every MoSME
/// site and in the probe (exclusively its own), plus every box router's
/// weight and bias (shared tensors: their gradient is masked to the module's
/// column by [`Self::mask_gradients`], and every other column is restored bit
/// for bit by [`Self::restore_frozen`] after each step). Masks and selection
/// biases are never trainable.
#[derive(Debug, Clone)]
pub struct ExpertTrainingPlan {
    pub module: ModuleId,
    pub box_index: usize,
    exclusive: Vec<ParamId>,
    /// Shared box-router tensors and their rank.
    shared: Vec<(ParamId, usize)>,
}

impl ExpertTrainingPlan {
    /// Plan for `module`, which must be an enabled box of `model`.
    pub fn new<B: Backend<FloatElem = f32>>(
        model: &GeometricStudent<B>,
        module: &ModuleId,
    ) -> Result<Self> {
        let config = model.config();
        let box_index = config
            .box_index(&module.box_id())
            .with_context(|| format!("the student has no box {}", module.box_id()))?;
        ensure!(
            !config.disabled_boxes.contains(&module.box_id()),
            "{} is disabled in this student; enable it before training it",
            module.box_id()
        );
        let mut exclusive = Vec::new();
        let mut shared = Vec::new();
        for (path, id, dims) in param_shapes(model) {
            let segments: Vec<String> = path.split('.').map(str::to_string).collect();
            let frozen_by_design = segments.last().is_some_and(|s| s == "balance_bias")
                || segments.iter().rev().nth(1).is_some_and(|s| s == "masks");
            if frozen_by_design {
                continue;
            }
            match classify(&segments)? {
                Role::Whole { box_idx, .. } if box_idx == box_index => exclusive.push(id),
                Role::Column { .. } => {
                    ensure!(
                        matches!(dims.len(), 1 | 2),
                        "box-router tensor {path} has rank {}, expected 1 or 2",
                        dims.len()
                    );
                    shared.push((id, dims.len()));
                }
                _ => {}
            }
        }
        ensure!(
            !exclusive.is_empty(),
            "{module} owns no trainable parameter in this student"
        );
        Ok(Self {
            module: module.clone(),
            box_index,
            exclusive,
            shared,
        })
    }

    /// The allowlist for [`TrainableSet::freeze`] and
    /// [`TrainableSet::gradients`].
    pub fn trainable(&self) -> TrainableSet {
        TrainableSet::from_ids(
            self.exclusive
                .iter()
                .copied()
                .chain(self.shared.iter().map(|(id, _)| *id))
                .collect(),
        )
    }

    /// Parameters exclusively the module's.
    pub fn exclusive_ids(&self) -> &[ParamId] {
        &self.exclusive
    }

    /// Shared box-router tensors whose gradient is column-masked.
    pub fn shared_ids(&self) -> Vec<ParamId> {
        self.shared.iter().map(|(id, _)| *id).collect()
    }

    /// Zero every entry of the shared tensors' gradients outside the
    /// module's column, so the optimizer's statistics see the trained column
    /// only.
    pub fn mask_gradients<B: burn::tensor::backend::AutodiffBackend>(
        &self,
        grads: &mut burn_optim::GradientsParams,
    ) {
        for (id, rank) in &self.shared {
            match rank {
                2 => {
                    if let Some(grad) = grads.remove::<B::InnerBackend, 2>(*id) {
                        let keep = column_mask::<B::InnerBackend, 2>(
                            &grad.dims(),
                            self.box_index,
                            &grad.device(),
                        );
                        grads.register(*id, grad.mask_fill(keep.bool_not(), 0.0));
                    }
                }
                1 => {
                    if let Some(grad) = grads.remove::<B::InnerBackend, 1>(*id) {
                        let keep = column_mask::<B::InnerBackend, 1>(
                            &grad.dims(),
                            self.box_index,
                            &grad.device(),
                        );
                        grads.register(*id, grad.mask_fill(keep.bool_not(), 0.0));
                    }
                }
                // Box-router weights are rank 2 and biases rank 1; `new`
                // admits nothing else into `shared`.
                _ => {}
            }
        }
    }

    /// The shared tensors' values before an optimizer step.
    pub fn snapshot<B: Backend, M: Module<B>>(&self, model: &M) -> Result<FrozenColumns> {
        let wanted: BTreeSet<ParamId> = self.shared.iter().map(|(id, _)| *id).collect();
        let values = read_params(model)?
            .into_iter()
            .filter(|p| wanted.contains(&p.id))
            .map(|p| (p.id, (p.shape, p.data)))
            .collect();
        Ok(FrozenColumns {
            box_index: self.box_index,
            values,
        })
    }

    /// Put back, bit for bit, every entry of the shared tensors outside the
    /// module's column, whatever the optimizer did to them (a decoupled
    /// weight decay, or a `-0.0` turned `+0.0`).
    pub fn restore_frozen<B: Backend, M: Module<B>>(
        &self,
        model: M,
        frozen: &FrozenColumns,
    ) -> Result<M> {
        let mut restorer = Restorer {
            frozen,
            error: None,
            restored: 0,
        };
        let model = model.map(&mut restorer);
        if let Some(err) = restorer.error {
            return Err(err);
        }
        ensure!(
            restorer.restored == frozen.values.len(),
            "restored {} of {} shared box-router tensors",
            restorer.restored,
            frozen.values.len()
        );
        Ok(model)
    }
}

/// The shared box-router values captured before a step.
#[derive(Debug, Clone)]
pub struct FrozenColumns {
    box_index: usize,
    values: BTreeMap<ParamId, (Vec<usize>, Vec<f32>)>,
}

/// `true` at column `k` of the last axis, `false` elsewhere.
fn column_mask<B: Backend, const D: usize>(
    dims: &[usize; D],
    k: usize,
    device: &B::Device,
) -> Tensor<B, D, Bool> {
    let width = dims.last().copied().unwrap_or(1).max(1);
    let total: usize = dims.iter().product();
    let flags: Vec<bool> = (0..total).map(|i| i % width == k).collect();
    Tensor::<B, D, Bool>::from_data(TensorData::new(flags, dims.to_vec()), device)
}

struct Restorer<'a> {
    frozen: &'a FrozenColumns,
    error: Option<anyhow::Error>,
    restored: usize,
}

impl<B: Backend> ModuleMapper<B> for Restorer<'_> {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<B, D>>) -> Param<Tensor<B, D>> {
        let Some((shape, old)) = self.frozen.values.get(&param.id) else {
            return param;
        };
        let (id, tensor, mapper) = param.consume();
        let dims = tensor.dims();
        if shape.as_slice() != dims.as_slice() {
            if self.error.is_none() {
                self.error = Some(anyhow::anyhow!(
                    "a shared box-router tensor changed shape from {shape:?} to {dims:?}"
                ));
            }
            return Param::from_mapped_value(id, tensor, mapper);
        }
        let require_grad = tensor.is_require_grad();
        let device = tensor.device();
        let new = match tensor.clone().into_data().to_vec::<f32>() {
            Ok(values) => values,
            Err(err) => {
                if self.error.is_none() {
                    self.error = Some(anyhow::anyhow!(
                        "a shared box-router tensor is not f32: {err:?}"
                    ));
                }
                return Param::from_mapped_value(id, tensor, mapper);
            }
        };
        // Selected on the host, value by value: the trained column takes the
        // optimizer's bits, every other entry its bits from before the step.
        let width = dims.last().copied().unwrap_or(1).max(1);
        let k = self.frozen.box_index;
        let merged: Vec<f32> = old
            .iter()
            .zip(&new)
            .enumerate()
            .map(|(i, (before, after))| if i % width == k { *after } else { *before })
            .collect();
        // A fresh leaf, as an optimizer step hands back.
        let merged = Tensor::<B, D>::from_data(TensorData::new(merged, dims), &device);
        let merged = if require_grad {
            merged.require_grad()
        } else {
            merged
        };
        self.restored += 1;
        Param::from_mapped_value(id, merged, mapper)
    }
}

// ----------------------------------------------------------------- sizing --

/// Parameter counts of a config, split the way the store splits a student.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModuleSizing {
    /// Every base parameter.
    pub base_parameters: usize,
    /// One expert module (every box has the same shape).
    pub expert_parameters: usize,
    /// One expert's micro-expert MLP parameters over all MoSME sites.
    pub expert_mlp_parameters: usize,
    /// One micro expert's MLP parameters at one site.
    pub micro_expert_parameters: usize,
    /// MoSME sites in the trunk.
    pub mosme_layers: usize,
    pub experts_per_box: usize,
}

/// Count the base and per-expert parameters of `config` from a one-box
/// student built on the CPU backend and split exactly as an export would.
pub fn sizing(config: &StudentConfig) -> Result<ModuleSizing> {
    type Cpu = burn_ndarray::NdArray<f32>;
    let mut one_box = config.clone();
    one_box.coding_boxes = vec!["rust".to_string()];
    one_box.field_boxes = Vec::new();
    one_box.cybersecurity_boxes = Vec::new();
    one_box.disabled_boxes = Vec::new();
    one_box.top_box = 1;
    let device = Default::default();
    let model = GeometricStudent::<Cpu>::new(&one_box, &device)?;
    let split = split_student(&model)?;
    let base_parameters = split
        .base
        .iter()
        .flat_map(|f| f.tensors.iter())
        .map(|t| t.data.len())
        .sum();
    let module = ModuleId {
        group: "coding".into(),
        key: "rust".into(),
    };
    let expert_files = split
        .experts
        .get(&module)
        .context("the one-box student exported no module")?;
    let count = |filter: &dyn Fn(&OwnedTensor) -> bool| -> usize {
        expert_files
            .iter()
            .flat_map(|f| f.tensors.iter())
            .filter(|t| filter(t))
            .map(|t| t.data.len())
            .sum()
    };
    let expert_parameters = count(&|_| true);
    let expert_mlp_parameters = count(&|t| t.name.contains(".experts."));
    let mosme_layers = expert_files.iter().filter(|f| f.layer.is_some()).count();
    let micro = config.experts_per_box.max(1) * mosme_layers.max(1);
    Ok(ModuleSizing {
        base_parameters,
        expert_parameters,
        expert_mlp_parameters,
        micro_expert_parameters: expert_mlp_parameters / micro,
        mosme_layers,
        experts_per_box: config.experts_per_box,
    })
}

// ----------------------------------------------------------- certificates --

/// A row of the module certificates: `(name, theorem, residual)`.
pub type CertificateRow = (&'static str, &'static str, f64);

/// The module-format identities, every one at tolerance 0, as rows for the
/// `mosme` certificate group in `crate::verify`:
///
/// - `module_export_import_round_trip`: export then import restores every
///   parameter bit for bit (`parameter_digest` equal) and the logits exactly.
/// - `absent_module_is_an_exact_identity`: composing the base with one module
///   absent (zero-filled with its box disabled, or with no box at all) gives
///   exactly the logits of the original student with that box disabled and
///   its weights in place.
/// - `module_files_tile_and_reread_exactly`: every file reads back through
///   the strict safetensors reader with the exact stored bits.
pub fn certificates() -> Result<Vec<CertificateRow>> {
    type Cpu = burn_ndarray::NdArray<f32>;
    let device = Default::default();
    let config = StudentConfig {
        hidden_size: 16,
        num_layers: 2,
        num_heads: 2,
        num_kv_heads: 1,
        context: 16,
        intermediate_size: 8,
        cond_hidden_size: 4,
        frequency_embedding_size: 4,
        attention: "dense".into(),
        experts_per_box: 2,
        mosme_every: 1,
        geom_slots: 2,
        geom_dim: 4,
        geom_refine_steps: 1,
        geom_cond_hidden: 4,
        geom_frequency: 4,
        coding_boxes: vec!["rust".into(), "python".into()],
        cybersecurity_boxes: vec!["hardening".into()],
        ..StudentConfig::default()
    };
    let model = GeometricStudent::<Cpu>::new(&config, &device)?;
    crate::tensor_ext::force_initialization(&model);
    let dir = std::env::temp_dir().join(format!(
        "unifur-modules-cert-{}-{}",
        std::process::id(),
        CERT_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    if dir.exists() {
        fs::remove_dir_all(&dir)?;
    }
    let outcome = certificate_rows(&model, &config, &dir, &device);
    let cleanup = fs::remove_dir_all(&dir);
    let rows = outcome?;
    cleanup.with_context(|| format!("remove {}", dir.display()))?;
    Ok(rows)
}

static CERT_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn certificate_rows<B: Backend<FloatElem = f32>>(
    model: &GeometricStudent<B>,
    config: &StudentConfig,
    dir: &Path,
    device: &B::Device,
) -> Result<Vec<CertificateRow>> {
    export_student(model, dir, serde_json::json!({"source": "certificate"}))?;
    let store = ModuleStore::open(dir)?;
    let tokens = cert_tokens::<B>(device);
    let before = logits(model, tokens.clone())?;

    let (imported, _) = store.import::<B>(device)?;
    let same_digest = crate::experiment::run::parameter_digest(&imported)
        == crate::experiment::run::parameter_digest(model);
    let round_trip = max_abs(&before, &logits(&imported, tokens.clone())?).max(if same_digest {
        0.0
    } else {
        f64::INFINITY
    });

    // The original with `coding:python` switched off, its weights in place.
    let python = ModuleId::parse("coding/python")?;
    let mut disabled_config = config.clone();
    disabled_config.disabled_boxes = vec![python.box_id()];
    let original_with_box_off =
        copy_weights(model, GeometricStudent::<B>::new(&disabled_config, device)?)?;
    let reference = logits(&original_with_box_off, tokens.clone())?;
    let kept: Vec<ModuleId> = store
        .experts
        .keys()
        .filter(|m| **m != python)
        .cloned()
        .collect();
    let mut absent: f64 = 0.0;
    for layout in [LayoutPolicy::Full, LayoutPolicy::Minimal] {
        let (composed, _) = store.compose::<B>(
            &ComposeRequest {
                modules: kept.clone(),
                grow: None,
                layout,
            },
            device,
        )?;
        absent = absent.max(max_abs(&reference, &logits(&composed, tokens.clone())?));
    }

    let split = split_student(model)?;
    let written: BTreeMap<String, &OwnedTensor> = split
        .base
        .iter()
        .chain(split.experts.values().flatten())
        .flat_map(|f| {
            f.tensors
                .iter()
                .map(move |t| (format!("{}#{}", f.path, t.name), t))
        })
        .collect();
    let mut reread: f64 = 0.0;
    let mut checked = 0usize;
    for file in &store.manifest().files {
        for (entry, data) in read_file(dir, file)? {
            let key = format!("{}#{}", file.path, entry.name);
            let same = written.get(&key).is_some_and(|t| {
                t.data.len() == data.len()
                    && t.data
                        .iter()
                        .zip(&data)
                        .all(|(a, b)| a.to_bits() == b.to_bits())
            });
            if !same {
                reread = f64::INFINITY;
            }
            checked += 1;
        }
    }
    if checked != written.len() {
        reread = f64::INFINITY;
    }
    Ok(vec![
        (
            "module_export_import_round_trip",
            "Exporting a student to layered module files and importing them back restores every parameter bit for bit and the logits exactly.",
            round_trip,
        ),
        (
            "absent_module_is_an_exact_identity",
            "Composing the base without one expert (zero-filled behind a -inf box logit, or with no box at all) gives exactly the logits of the original student with that box disabled.",
            absent,
        ),
        (
            "module_files_tile_and_reread_exactly",
            "Every module file reads back through the strict safetensors reader with the exact stored bits.",
            reread,
        ),
    ])
}

fn cert_tokens<B: Backend>(device: &B::Device) -> Tensor<B, 2, Int> {
    let ids: Vec<i64> = "fn main() { 1 }"
        .bytes()
        .map(|b| i64::from(b) + 3)
        .collect();
    let n = ids.len();
    Tensor::<B, 1, Int>::from_ints(ids.as_slice(), device).reshape([1, n])
}

fn logits<B: Backend<FloatElem = f32>>(
    model: &GeometricStudent<B>,
    tokens: Tensor<B, 2, Int>,
) -> Result<Vec<f32>> {
    model
        .forward(tokens)?
        .logits
        .into_data()
        .to_vec::<f32>()
        .map_err(|err| anyhow::anyhow!("logits are not f32: {err:?}"))
}

/// Largest absolute difference; infinite on a length mismatch or a NaN.
fn max_abs(a: &[f32], b: &[f32]) -> f64 {
    if a.len() != b.len() {
        return f64::INFINITY;
    }
    a.iter().zip(b).fold(0.0f64, |acc, (x, y)| {
        let d = f64::from((x - y).abs());
        if d.is_nan() {
            f64::INFINITY
        } else {
            acc.max(d)
        }
    })
}

/// Copy every parameter of `from` into `into` by path (same architecture;
/// `into` keeps its own box masks).
fn copy_weights<B: Backend<FloatElem = f32>>(
    from: &GeometricStudent<B>,
    into: GeometricStudent<B>,
) -> Result<GeometricStudent<B>> {
    let mut plan = BTreeMap::new();
    for param in read_params(from)? {
        plan.insert(param.path.join("."), Source::Values(param.data));
    }
    for (path, _, _) in param_shapes(&into) {
        if path.ends_with("box_mask") {
            plan.insert(path, Source::Keep);
        }
    }
    let mut loader = Loader {
        path: Vec::new(),
        plan,
        error: None,
    };
    let model = into.map(&mut loader);
    match loader.error {
        Some(err) => Err(err),
        None => Ok(model),
    }
}

#[cfg(test)]
mod tests;
