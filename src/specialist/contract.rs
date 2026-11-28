//! The specialists-wave domain contract (`domains-v1.json`): boxes, domains
//! with their string keys, toolchains and verification levels, task kinds
//! and the data policy. Parsed, validated, never extended here: a key that
//! is not in the contract is an error.

use std::collections::BTreeSet;
use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};

/// The contract version this build reads.
pub const CONTRACT_VERSION: u32 = 1;

/// The security group whose data is framed as CTF / lab / authorized work.
pub const OFFENSIVE_GROUP: &str = "offensive_research";

/// One domain of a box.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Domain {
    /// The contract's string key (`ruby`, `ctf_web`).
    #[serde(default)]
    pub key: String,
    /// Human-readable name.
    #[serde(default)]
    pub label: String,
    /// The frozen registry index, for shipped and extended languages.
    #[serde(default)]
    pub frozen_index: Option<usize>,
    /// `shipped`, `extended` or `new`.
    #[serde(default)]
    pub status: String,
    /// Source file extensions, preferred first.
    #[serde(default)]
    pub ext: Vec<String>,
    /// Toolchain binaries verification uses.
    #[serde(default)]
    pub toolchain: Vec<String>,
    /// `run`, `compile`, `syntax` or `none` (languages only).
    #[serde(default)]
    pub verify: Option<String>,
    /// `defensive` or `offensive_research` (security fields only).
    #[serde(default)]
    pub group: Option<String>,
}

/// One box of domains.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DomainBox {
    /// `coding` or `cybersecurity`.
    #[serde(default, rename = "box")]
    pub name: String,
    /// `language` or `field`.
    #[serde(default)]
    pub kind: String,
    /// Its domains in registry order.
    #[serde(default)]
    pub domains: Vec<Domain>,
}

/// The contract's data policy, verbatim.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DataPolicy {
    /// How offensive-research data is framed and what is excluded.
    #[serde(default)]
    pub offensive_research: String,
    /// The secret-scan rule.
    #[serde(default)]
    pub secrets: String,
    /// Which teachers are allowed.
    #[serde(default)]
    pub teachers: String,
}

/// The whole contract.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Contract {
    /// [`CONTRACT_VERSION`].
    #[serde(default)]
    pub version: u32,
    /// Boxes in order.
    #[serde(default)]
    pub boxes: Vec<DomainBox>,
    /// The task kinds every domain's curriculum covers.
    #[serde(default)]
    pub task_kinds: Vec<String>,
    /// The data policy.
    #[serde(default)]
    pub data_policy: DataPolicy,
}

/// A domain addressed by its box and key: `coding/ruby`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct DomainRef {
    /// The box name.
    pub box_name: String,
    /// The domain key.
    pub key: String,
}

impl DomainRef {
    /// `box/key`, the form the CLI, the curriculum and the packs use.
    pub fn id(&self) -> String {
        format!("{}/{}", self.box_name, self.key)
    }

    /// `box-key`, the suffix of the queue's job names
    /// (`generate-coding-ruby`, `pack-cybersecurity-ctf_web`).
    pub fn job_suffix(&self) -> String {
        format!("{}-{}", self.box_name, self.key)
    }
}

/// How far a trace can be checked on this host.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum VerifyLevel {
    /// Compile and execute the trace's own tests.
    Run,
    /// Compile (assemble, link) only.
    Compile,
    /// A syntax check.
    Syntax,
    /// No toolchain: the trace is labelled unverified.
    None,
    /// A prose answer (security fields, explanations): format, policy,
    /// secrets and AntiCheat only.
    Policy,
}

impl VerifyLevel {
    /// Parse the contract's `verify` string.
    pub fn parse(text: &str) -> Result<Self> {
        Ok(match text.trim() {
            "run" => Self::Run,
            "compile" => Self::Compile,
            "syntax" => Self::Syntax,
            "none" => Self::None,
            "policy" => Self::Policy,
            other => bail!("unknown verification level {other:?} (run|compile|syntax|none)"),
        })
    }

    /// The stable name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Run => "run",
            Self::Compile => "compile",
            Self::Syntax => "syntax",
            Self::None => "none",
            Self::Policy => "policy",
        }
    }
}

impl Contract {
    /// Parse and validate contract JSON.
    pub fn parse(text: &str) -> Result<Self> {
        let contract: Self = serde_json::from_str(text).context("parse the domain contract")?;
        contract.validate()?;
        Ok(contract)
    }

    /// Read and validate a contract file.
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("read the domain contract {}", path.display()))?;
        Self::parse(&text).with_context(|| format!("domain contract {}", path.display()))
    }

    fn validate(&self) -> Result<()> {
        ensure!(
            self.version == CONTRACT_VERSION,
            "domain contract version {} is not the version this build reads ({CONTRACT_VERSION})",
            self.version
        );
        ensure!(!self.boxes.is_empty(), "the domain contract has no boxes");
        ensure!(
            !self.task_kinds.is_empty(),
            "the domain contract has no task_kinds"
        );
        let mut boxes = BTreeSet::new();
        for b in &self.boxes {
            ensure!(!b.name.trim().is_empty(), "a contract box has no name");
            ensure!(boxes.insert(b.name.as_str()), "duplicate box {}", b.name);
            let mut keys = BTreeSet::new();
            for d in &b.domains {
                ensure!(
                    !d.key.trim().is_empty() && !d.key.contains('/'),
                    "box {} has a domain with an empty or slashed key {:?}",
                    b.name,
                    d.key
                );
                ensure!(
                    keys.insert(d.key.as_str()),
                    "duplicate domain {}/{}",
                    b.name,
                    d.key
                );
                if let Some(level) = &d.verify {
                    VerifyLevel::parse(level)
                        .with_context(|| format!("domain {}/{}", b.name, d.key))?;
                }
            }
        }
        Ok(())
    }

    /// Every domain, in contract order.
    pub fn domains(&self) -> Vec<(DomainRef, &DomainBox, &Domain)> {
        self.boxes
            .iter()
            .flat_map(|b| {
                b.domains.iter().map(move |d| {
                    (
                        DomainRef {
                            box_name: b.name.clone(),
                            key: d.key.clone(),
                        },
                        b,
                        d,
                    )
                })
            })
            .collect()
    }

    /// Resolve `box/key` (or a bare key that is unique across boxes).
    pub fn find(&self, spec: &str) -> Result<(DomainRef, &DomainBox, &Domain)> {
        let spec = spec.trim();
        let matches: Vec<_> = self
            .domains()
            .into_iter()
            .filter(|(r, _, _)| r.id() == spec || (!spec.contains('/') && r.key == spec))
            .collect();
        match matches.len() {
            1 => matches
                .into_iter()
                .next()
                .ok_or_else(|| anyhow::anyhow!("domain {spec} vanished")),
            0 => bail!(
                "domain {spec:?} is not in the contract; known: {}",
                self.domains()
                    .iter()
                    .map(|(r, _, _)| r.id())
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            _ => bail!("domain key {spec:?} is ambiguous; name it as box/key"),
        }
    }

    /// The verification level of a domain: the contract's `verify` for a
    /// language, [`VerifyLevel::Policy`] for a field.
    pub fn verify_level(domain: &Domain) -> Result<VerifyLevel> {
        domain
            .verify
            .as_deref()
            .map_or(Ok(VerifyLevel::Policy), VerifyLevel::parse)
    }

    /// Whether a domain belongs to the offensive-research group.
    pub fn is_offensive(domain: &Domain) -> bool {
        domain.group.as_deref() == Some(OFFENSIVE_GROUP)
    }

    /// Whether a box holds programming languages.
    pub fn is_language_box(b: &DomainBox) -> bool {
        b.kind == "language"
    }
}
