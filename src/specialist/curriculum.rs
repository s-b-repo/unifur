//! The seeded per-domain curriculum: one prompt set per contract domain over
//! the contract's task kinds.
//!
//! Every item is a pure function of (domain, task kind, index, seed): growing
//! `items_per_kind` appends items and never changes an existing one, so a
//! resumed generation keeps every trace it already paid for. Topics are
//! hand-written banks per language family and per security field; a task
//! kind turns a topic into a prompt.
//!
//! - Code items (implementation, tests, bug fix and hardening in a language
//!   box) carry an *execution contract* — exactly how [`super::verification`] will
//!   compile and run the single answer file — so the teacher's own checks are
//!   what the sandbox executes.
//! - Prose items (explanations, security reviews, every security-field item)
//!   are verified for format, policy, secrets and AntiCheat only.
//! - Offensive-research items carry [`super::policy::OFFENSIVE_FRAMING`] and
//!   are limited to analysis, methodology, write-ups and defensive takeaways
//!   on deliberately vulnerable practice targets. Every prompt passes
//!   [`super::policy::check_prompt`]; a test holds the whole bank to it.
//!
//! The split is by *topic family* (`<domain>/<topic>`), hashed with
//! [`crate::provenance::family::hash_is_validation`] so it is stable as the
//! curriculum grows, then audited with
//! [`crate::provenance::family::family_split`]: a near-duplicate family that
//! crosses the split is moved wholly to validation, never the other way.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use anyhow::{ensure, Context, Result};
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use super::contract::{Contract, Domain, DomainBox, DomainRef, VerifyLevel};
use super::policy;
use crate::codegen_eval::{self, CorpusIndex};
use crate::nim::TracePrompt;
use crate::provenance::family::{family_split, hash_is_validation, FamilyOptions, FamilyRecord};

/// Format tag of `items.jsonl` rows and the curriculum report.
pub const CURRICULUM_FORMAT: &str = "specialist-curriculum/1";

/// Default items per (domain, task kind).
pub const DEFAULT_ITEMS_PER_KIND: usize = 40;

/// Default validation share of topic families, in permille.
pub const DEFAULT_VAL_PERMILLE: u32 = 100;

/// Default base seed.
pub const DEFAULT_SEED: u64 = 0x5350_4543_2026_1128;

/// Default completion caps.
pub const DEFAULT_CODE_MAX_TOKENS: u32 = 1536;
/// Default completion cap for prose answers.
pub const DEFAULT_PROSE_MAX_TOKENS: u32 = 1024;

/// One curriculum item.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Item {
    /// Stable id: a hash of (domain, kind, index, seed, prompt).
    #[serde(default)]
    pub id: String,
    /// `box/key`.
    #[serde(default)]
    pub domain: String,
    /// The contract box.
    #[serde(default)]
    pub box_name: String,
    /// The contract key.
    #[serde(default)]
    pub key: String,
    /// One of the contract's task kinds.
    #[serde(default)]
    pub task_kind: String,
    /// The topic id within the domain's bank.
    #[serde(default)]
    pub topic: String,
    /// The split family, `<domain>/<topic>`.
    #[serde(default)]
    pub family: String,
    /// `code` (one source file, executed) or `prose` (Markdown).
    #[serde(default)]
    pub answer_format: String,
    /// The answer file's extension for code items (`.rb`, `.ts`); empty for prose.
    #[serde(default)]
    pub file_ext: String,
    /// The system prompt sent with the request.
    #[serde(default)]
    pub system: String,
    /// The user prompt.
    #[serde(default)]
    pub prompt: String,
    /// The variable core of the task (what the family split compares).
    #[serde(default)]
    pub task: String,
    /// The per-item seed recorded with the trace.
    #[serde(default)]
    pub seed: u64,
    /// Completion token cap.
    #[serde(default)]
    pub max_tokens: u32,
    /// `train` or `validation`.
    #[serde(default)]
    pub split: String,
    /// The verification level this item gets.
    #[serde(default)]
    pub verify: String,
    /// The id [`generate_resumable`](crate::teacher::generate_resumable)
    /// records for this item's trace ([`TracePrompt::id`]).
    #[serde(default)]
    pub trace_id: String,
    /// The index within (domain, kind).
    #[serde(default)]
    pub index: usize,
}

impl Item {
    /// The request this item becomes (language = the contract key).
    pub fn trace_prompt(&self) -> TracePrompt {
        TracePrompt {
            language: self.key.clone(),
            prompt: self.prompt.clone(),
            seed: self.seed,
            max_tokens: self.max_tokens,
        }
    }
}

/// Builder options.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Options {
    /// Items per task kind.
    pub items_per_kind: usize,
    /// Base seed.
    pub seed: u64,
    /// Validation share of topic families (permille).
    pub val_permille: u32,
    /// Completion cap for code answers.
    pub code_max_tokens: u32,
    /// Completion cap for prose answers.
    pub prose_max_tokens: u32,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            items_per_kind: DEFAULT_ITEMS_PER_KIND,
            seed: DEFAULT_SEED,
            val_permille: DEFAULT_VAL_PERMILLE,
            code_max_tokens: DEFAULT_CODE_MAX_TOKENS,
            prose_max_tokens: DEFAULT_PROSE_MAX_TOKENS,
        }
    }
}

/// A built curriculum and its report.
#[derive(Debug, Clone)]
pub struct Build {
    /// Items that passed the policy filter and decontamination.
    pub items: Vec<Item>,
    /// Counts, drops with reasons, the split audit.
    pub report: Value,
}

// ---------------------------------------------------------------------------
// Banks
// ---------------------------------------------------------------------------

/// A language family: which topic, concept and review banks apply.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Family {
    General,
    Sql,
    Shell,
    PowerShell,
    Asm,
    Solidity,
    Web,
}

fn family_of(key: &str) -> Family {
    match key {
        "sql" => Family::Sql,
        "shell" => Family::Shell,
        "powershell" => Family::PowerShell,
        "assembly_x86_64" => Family::Asm,
        "solidity" => Family::Solidity,
        "web" => Family::Web,
        _ => Family::General,
    }
}

type Bank = &'static [(&'static str, &'static str)];

const GENERAL_TOPICS: Bank = &[
    (
        "lru-cache",
        "a bounded least-recently-used cache with get and put",
    ),
    ("rle", "run-length encoding and decoding of strings"),
    (
        "interval-merge",
        "merging overlapping closed integer intervals",
    ),
    (
        "token-bucket",
        "a token-bucket rate limiter driven by an explicit clock value",
    ),
    (
        "dijkstra",
        "shortest paths with Dijkstra's algorithm on a small weighted graph",
    ),
    (
        "ring-buffer",
        "a fixed-capacity ring buffer with push, pop and an overwrite-when-full option",
    ),
    (
        "csv-line",
        "parsing one CSV line with quoted fields and escaped quotes",
    ),
    (
        "roman",
        "converting integers to and from Roman numerals with validation",
    ),
    (
        "binary-search",
        "binary search that returns the insertion point of a missing value",
    ),
    (
        "topo-sort",
        "topological sorting of a dependency graph that reports cycles",
    ),
    (
        "trie",
        "a prefix trie that counts how many stored words start with a prefix",
    ),
    (
        "word-freq",
        "counting word frequencies case-insensitively and returning the top k",
    ),
    (
        "brackets",
        "checking that the brackets ()[]{} in a string are balanced",
    ),
    (
        "semver",
        "comparing semantic version strings, pre-release tags included",
    ),
    ("base64", "base64 encoding and decoding without a library"),
    (
        "levenshtein",
        "the Levenshtein edit distance between two strings",
    ),
    ("min-heap", "a binary min-heap priority queue"),
    (
        "query-string",
        "parsing a URL query string into key/value pairs with percent-decoding",
    ),
    ("luhn", "validating numbers with the Luhn checksum"),
    (
        "flatten",
        "flattening an arbitrarily nested list of integers",
    ),
    (
        "sliding-max",
        "the maximum of every sliding window of size k",
    ),
    (
        "event-bus",
        "an in-process event bus with subscribe, unsubscribe and publish",
    ),
    (
        "inventory",
        "an inventory that reserves and releases stock and refuses overselling",
    ),
    (
        "bank-transfer",
        "bank accounts with transfers that refuse overdrafts",
    ),
    (
        "pagination",
        "paginating a sorted list with page size and page number validation",
    ),
    (
        "matrix-mult",
        "multiplying two matrices with dimension checks",
    ),
    ("anagram-groups", "grouping words into anagram classes"),
    (
        "duration-parse",
        "parsing durations such as 1h30m15s into seconds",
    ),
    (
        "json-path",
        "resolving a slash-separated path in nested maps and lists",
    ),
    (
        "union-find",
        "a disjoint-set (union-find) structure with path compression",
    ),
    ("histogram", "an integer histogram with fixed-width buckets"),
    (
        "rpn",
        "evaluating reverse Polish notation arithmetic expressions",
    ),
    (
        "date-diff",
        "the number of days between two calendar dates, leap years included",
    ),
    (
        "dedupe-stable",
        "removing duplicates from a sequence while keeping first occurrences in order",
    ),
    (
        "caesar",
        "a Caesar cipher that preserves case and leaves other characters alone",
    ),
    (
        "moving-average",
        "a moving average over the last n samples of a stream",
    ),
    (
        "retry-backoff",
        "a retry helper with exponential backoff computed from an injectable clock",
    ),
    (
        "text-wrap",
        "wrapping text to a maximum line width without splitting words",
    ),
    (
        "bitset",
        "a fixed-size bitset with set, clear, test and population count",
    ),
    (
        "turnstile",
        "a small state machine for a turnstile with coin and push events",
    ),
];

const SQL_TOPICS: Bank = &[
    (
        "library-loans",
        "a library schema with books, members and loans, and a query for overdue loans",
    ),
    (
        "top-per-category",
        "the top three products by revenue per category using window functions",
    ),
    (
        "management-chain",
        "a recursive common table expression that lists an employee's management chain",
    ),
    (
        "duplicate-customers",
        "finding duplicate customer rows by normalized email address",
    ),
    (
        "running-balance",
        "a running balance per account using window functions",
    ),
    (
        "all-tags",
        "a many-to-many tag schema and a query for items that carry all of a set of tags",
    ),
    (
        "login-streaks",
        "the longest run of consecutive login days per user (gaps and islands)",
    ),
    (
        "price-audit",
        "a trigger that keeps an audit log of price changes",
    ),
    (
        "monthly-active",
        "a view of monthly active users over an events table",
    ),
    (
        "business-rules",
        "enforcing business rules with CHECK constraints and foreign keys",
    ),
    (
        "pivot-sales",
        "pivoting monthly sales per region into columns with conditional aggregation",
    ),
    (
        "upsert-stock",
        "an upsert of inventory counts with ON CONFLICT",
    ),
    (
        "median-order",
        "the median order value computed with window functions",
    ),
    (
        "inactive-customers",
        "customers with no orders in the last 90 days",
    ),
    (
        "category-closure",
        "a hierarchical category tree stored as a closure table",
    ),
    (
        "orphan-cleanup",
        "deleting orphaned rows safely inside a transaction",
    ),
];

const SHELL_TOPICS: Bank = &[
    (
        "safe-rename",
        "renaming files whose names contain spaces to a safe scheme, with a dry-run flag",
    ),
    (
        "log-rotate",
        "rotating log files while keeping the last n copies",
    ),
    (
        "kv-config",
        "parsing key=value configuration files with defaults",
    ),
    ("csv-sum", "summing a numeric column of a CSV file with awk"),
    (
        "large-files",
        "finding files larger than a size threshold and reporting the total",
    ),
    (
        "backup-verify",
        "copying a directory to a timestamped backup and verifying checksums",
    ),
    (
        "getopts",
        "argument parsing with getopts and clear usage errors",
    ),
    ("retry", "retrying a command with exponential backoff"),
    (
        "email-domains",
        "extracting the unique email domains from a text file",
    ),
    (
        "single-instance",
        "a lock-file guard so that only one instance runs at a time",
    ),
    (
        "tree-diff",
        "comparing two directory trees and listing the differences",
    ),
    (
        "columns",
        "converting tab-separated input into aligned columns",
    ),
    (
        "disk-report",
        "a disk-usage report for a directory, sorted by size",
    ),
    (
        "env-check",
        "validating that required environment variables are set",
    ),
    (
        "word-count",
        "counting the most frequent words of a text file",
    ),
    (
        "template-fill",
        "filling a text template from environment variables with defaults",
    ),
];

const POWERSHELL_TOPICS: Bank = &[
    (
        "csv-duplicates",
        "reading a CSV of users and reporting duplicates by email address",
    ),
    (
        "group-severity",
        "grouping log entries by severity with Group-Object",
    ),
    (
        "validated-function",
        "a function with parameter validation attributes and pipeline input",
    ),
    (
        "recent-files",
        "recursively finding files changed in the last n days",
    ),
    (
        "json-roundtrip",
        "converting objects to JSON and back with a field check",
    ),
    (
        "retry-block",
        "a retry wrapper around a script block with exponential backoff",
    ),
    (
        "memory-table",
        "summarizing objects with memory sizes in a sorted table",
    ),
    (
        "ini-parse",
        "parsing INI-style configuration text into a hashtable",
    ),
    ("folder-hash-diff", "comparing two folders by file hash"),
    (
        "custom-class",
        "a custom class with methods and input validation",
    ),
    (
        "human-size",
        "formatting a size in bytes as a human-readable string",
    ),
    ("chunk-file", "splitting a text file into chunks of n lines"),
    (
        "time-window",
        "filtering structured event records by a time window",
    ),
    (
        "whatif",
        "an advanced function that supports -WhatIf and -Confirm",
    ),
];

const ASM_TOPICS: Bank = &[
    ("strlen", "computing the length of a NUL-terminated string"),
    ("sum-array", "summing an array of 64-bit integers"),
    ("factorial", "an iterative factorial with an overflow check"),
    ("memcpy", "copying a memory block byte by byte"),
    ("reverse", "reversing a string in place"),
    (
        "popcount",
        "counting the set bits of a 64-bit value without the popcnt instruction",
    ),
    (
        "max-array",
        "finding the maximum of an array of signed integers",
    ),
    ("itoa", "converting an unsigned integer to decimal ASCII"),
    ("strcmp", "comparing two NUL-terminated strings"),
    ("fibonacci", "an iterative Fibonacci number"),
    (
        "bubble-sort",
        "a bubble sort over an array of 32-bit integers",
    ),
    (
        "is-prime",
        "checking whether a number is prime by trial division",
    ),
    (
        "hello-write",
        "writing a message to standard output with the write system call",
    ),
    ("gcd", "the greatest common divisor by Euclid's algorithm"),
];

const SOLIDITY_TOPICS: Bank = &[
    (
        "escrow",
        "an escrow contract with deposit, release and refund by role",
    ),
    (
        "voting",
        "a voting contract that allows one vote per address",
    ),
    (
        "allowance",
        "a token allowance with approve and transferFrom checks",
    ),
    ("timelock", "a timelocked withdrawal vault"),
    (
        "multisig",
        "a multisignature approval contract for transfers",
    ),
    (
        "crowdfund",
        "a crowdfunding contract with a goal, a deadline and refunds",
    ),
    (
        "registry",
        "an access-controlled registry from names to addresses",
    ),
    (
        "pausable",
        "a pausable contract with an owner-only emergency stop",
    ),
    (
        "pull-payment",
        "a pull-payment pattern that avoids reentrancy",
    ),
    (
        "auction",
        "an auction that tracks the highest bid and refunds safely",
    ),
    (
        "counter-events",
        "a counter contract with events and custom errors",
    ),
    (
        "allowlist",
        "an allowlist managed by an owner with add and remove events",
    ),
    ("vesting", "a vesting schedule with linear release"),
    ("splitter", "a payment splitter among fixed payees"),
];

const WEB_TOPICS: Bank = &[
    (
        "signup-form",
        "an accessible sign-up form with labels, hints and error messages",
    ),
    (
        "responsive-nav",
        "a responsive navigation bar that collapses on small screens",
    ),
    (
        "data-table",
        "a data table with a caption, header scopes and zebra striping",
    ),
    (
        "card-grid",
        "a card grid laid out with CSS grid that wraps gracefully",
    ),
    ("dialog", "a modal dialog built on the dialog element"),
    ("pricing", "a pricing section with three plans"),
    (
        "breadcrumb",
        "a breadcrumb navigation with the right landmark and current page",
    ),
    (
        "dark-mode",
        "a dark theme with CSS custom properties and prefers-color-scheme",
    ),
    ("print-css", "a print stylesheet for an article page"),
    (
        "skip-link",
        "a skip link and a visible focus style for keyboard users",
    ),
    (
        "contact-footer",
        "a footer with contact details marked up with address",
    ),
    ("gallery", "an image gallery with figure and figcaption"),
    (
        "sticky-sidebar",
        "a two-column article layout with a sticky sidebar",
    ),
    ("faq", "an FAQ section built with details and summary"),
];

const GENERAL_CONCEPTS: &[&str] = &[
    "error handling",
    "ownership, copying and sharing of data",
    "iteration and laziness",
    "immutability",
    "testing conventions",
    "generics or polymorphism",
    "strings, encodings and Unicode",
    "concurrency primitives",
    "module and package structure",
    "resource management and cleanup",
    "idiomatic collections",
    "input validation",
];
const SQL_CONCEPTS: &[&str] = &[
    "joins and NULL semantics",
    "window functions",
    "transactions and isolation",
    "indexes and query plans",
    "constraints",
    "common table expressions",
];
const SHELL_CONCEPTS: &[&str] = &[
    "quoting and word splitting",
    "exit codes and the pitfalls of set -e",
    "pipelines and subshells",
    "here-documents",
    "traps and cleanup",
    "parameter expansion",
];
const POWERSHELL_CONCEPTS: &[&str] = &[
    "the object pipeline",
    "error handling with try/catch and -ErrorAction",
    "script blocks and scope",
    "parameter binding",
    "splatting",
    "providers and drives",
];
const ASM_CONCEPTS: &[&str] = &[
    "the System V AMD64 calling convention",
    "flags and conditional jumps",
    "addressing modes",
    "the stack and stack frames",
    "Linux system calls",
    "callee-saved registers",
];
const SOLIDITY_CONCEPTS: &[&str] = &[
    "storage, memory and calldata",
    "events",
    "custom errors and require",
    "modifiers",
    "the checks-effects-interactions pattern",
    "the gas cost of storage",
];
const WEB_CONCEPTS: &[&str] = &[
    "semantic HTML landmarks",
    "the CSS cascade and specificity",
    "flexbox versus grid",
    "accessible names and labels",
    "responsive units and media queries",
    "focus management",
];

const GENERAL_REVIEW: &[&str] = &[
    "building a database query from user input",
    "storing and checking passwords",
    "handling an uploaded file",
    "joining a user-supplied file name to a base directory",
    "deserializing data received from a client",
    "generating session or password-reset tokens",
    "logging request data",
    "redirecting to a URL taken from a request parameter",
    "parsing XML from an upload",
    "running an external program with user-supplied arguments",
    "checking authorization before reading a record",
    "comparing secret values",
];
const SOLIDITY_REVIEW: &[&str] = &[
    "withdrawal logic and reentrancy",
    "access control on administrative functions",
    "arithmetic inside unchecked blocks",
    "using tx.origin for authorization",
    "external calls and their return values",
    "randomness taken from block data",
    "signature verification and replay",
    "transaction ordering in an auction",
];
const WEB_REVIEW: &[&str] = &[
    "a login form",
    "rendering user-generated content",
    "including third-party scripts",
    "a form that changes account settings",
    "embedding content in iframes",
    "links that open new windows",
];
const ASM_REVIEW: &[&str] = &[
    "copying input into a fixed-size stack buffer",
    "computing a length from untrusted input",
    "string handling without terminator checks",
    "integer overflow in a size computation",
];

const BUGS: &[&str] = &[
    "an off-by-one error at the upper boundary",
    "it mutates its input argument",
    "it mishandles empty input",
    "an integer overflow on large inputs",
    "it ignores an error result and continues",
    "a resource is not released on the error path",
    "it compares floating-point values for exact equality",
    "a case-sensitive comparison where the specification says case-insensitive",
    "it returns stale results after an update",
    "wrong operator precedence in a condition",
];

const HOSTILE: &[&str] = &[
    "empty or oversized input",
    "negative or out-of-range numbers",
    "malformed encodings",
    "deeply nested input",
    "duplicate keys",
    "unexpected types or characters",
];

const SECURITY_BUGS: &[&str] = &[
    "it produces false positives on benign activity",
    "it misses an obvious variant of the behaviour",
    "it is too slow on large inputs",
    "its results cannot be reproduced",
    "it trusts unvalidated input",
    "it writes sensitive data into logs",
    "it silently ignores errors",
];

const TWISTS: &[&str] = &[
    "",
    "\n\nKeep the public interface small and document it.",
    "\n\nPrefer clarity over cleverness.",
    "\n\nHandle the empty case explicitly.",
    "\n\nMake invalid input fail loudly with a clear message.",
    "\n\nKeep every function short and single-purpose.",
];

/// Security-field topic banks (`offensive_research` banks are analysis,
/// methodology and write-ups on practice targets only).
fn field_topics(key: &str) -> Bank {
    match key {
        "secure_code_review" => &[
            ("sql-building", "SQL query construction from user input"),
            ("password-storage", "password hashing and storage"),
            ("file-upload", "file upload handling"),
            (
                "path-handling",
                "path handling for user-supplied file names",
            ),
            ("deserialization", "deserialization of untrusted data"),
            ("session-tokens", "session token generation"),
            ("log-injection", "logging of user-supplied data"),
            ("open-redirect", "redirects to user-supplied URLs"),
            ("xml-parsing", "XML parsing of uploaded documents"),
            ("authz-checks", "authorization checks in an API handler"),
            ("command-args", "invoking external commands with user input"),
            ("csrf", "CSRF protection in a form handler"),
        ],
        "hardening" => &[
            ("ssh", "an SSH server configuration"),
            ("linux-web-host", "a Linux web server host baseline"),
            ("nginx-tls", "an nginx TLS configuration"),
            ("container-runtime", "a container runtime profile"),
            ("postgresql", "a PostgreSQL instance"),
            ("systemd-sandbox", "systemd service sandboxing options"),
            ("k8s-pod", "a Kubernetes pod security context"),
            (
                "security-headers",
                "HTTP security headers for a web application",
            ),
            ("ci-secrets", "secrets handling in a CI/CD pipeline"),
            (
                "windows-baseline",
                "a Windows workstation baseline with built-in policies",
            ),
            (
                "python-deps",
                "dependency hygiene for a Python web application",
            ),
            ("sudo", "sudo configuration"),
        ],
        "vulnerability_triage" => &[
            (
                "heap-overflow-report",
                "a heap buffer overflow report in an image parser",
            ),
            (
                "xss-cvss",
                "a reflected XSS report whose CVSS score needs validating",
            ),
            (
                "reachability",
                "a dependency CVE that may or may not be reachable",
            ),
            ("ssrf-report", "an SSRF report in a URL preview feature"),
            (
                "traversal-advisory",
                "a path traversal advisory in a file server",
            ),
            (
                "logging-deser",
                "a deserialization CVE in a logging library",
            ),
            (
                "redos",
                "a denial-of-service report caused by a regular expression",
            ),
            (
                "admin-bypass",
                "an authentication bypass report in an admin panel",
            ),
            ("length-overflow", "an integer overflow in a length field"),
            ("old-tls", "an outdated TLS configuration finding"),
            ("file-race", "a race condition report in a file write"),
            (
                "false-positive",
                "a scanner finding that is probably a false positive",
            ),
        ],
        "malware_analysis" => &[
            (
                "pe-triage",
                "static triage of a suspicious Windows executable's imports and strings",
            ),
            (
                "packing-signs",
                "packing indicators such as high section entropy",
            ),
            ("sandbox-report", "behaviour recorded in a sandbox report"),
            (
                "ioc-extraction",
                "extracting indicators of compromise from an analysis report",
            ),
            (
                "yara-from-strings",
                "writing a YARA rule from analysed string artefacts",
            ),
            (
                "obfuscated-script",
                "an obfuscated PowerShell script found during an incident",
            ),
            ("macro-doc", "triage of a macro-enabled document"),
            (
                "sandbox-pcap",
                "network indicators in a packet capture from a sandbox run",
            ),
            (
                "family-notes",
                "classifying a sample's family from analyst notes",
            ),
            (
                "lab-setup",
                "safe handling and an isolated lab for malware analysis",
            ),
            ("memory-process", "memory forensics of a suspicious process"),
            (
                "remediation",
                "remediation steps after a confirmed infection",
            ),
        ],
        "reverse_engineering" => &[
            (
                "stripped-cfg",
                "recovering the control flow of a small stripped function",
            ),
            (
                "checksum-algo",
                "identifying a custom checksum algorithm from disassembly",
            ),
            ("calling-conv", "calling conventions in x86-64 disassembly"),
            (
                "struct-layout",
                "reconstructing a struct layout from field accesses",
            ),
            (
                "compiler-idioms",
                "recognising compiler idioms such as jump tables",
            ),
            (
                "firmware-layout",
                "analysing the layout of a firmware image",
            ),
            (
                "decompiler-cleanup",
                "cleaning up decompiler output for a parsing routine",
            ),
            (
                "crypto-constants",
                "identifying cryptographic constants in a binary",
            ),
            (
                "debugger-confirm",
                "confirming a hypothesis with a debugger",
            ),
            (
                "patch-diff",
                "comparing two builds of a binary to find a fixed bug",
            ),
            ("elf-sections", "reading an ELF file's sections and symbols"),
            (
                "protocol-recovery",
                "recovering a binary network protocol from a client program",
            ),
        ],
        "web_security" => &[
            ("csp", "content security policy design"),
            ("ssrf-defence", "server-side request forgery defences"),
            (
                "xss-encoding",
                "preventing cross-site scripting with output encoding",
            ),
            (
                "sqli-params",
                "preventing SQL injection with parameterized queries",
            ),
            ("cookies", "session management and cookie flags"),
            ("oauth", "pitfalls of the OAuth 2.0 authorization code flow"),
            ("jwt-validation", "JWT validation"),
            ("cors", "CORS configuration"),
            ("upload-validation", "file upload validation"),
            ("rate-limits", "rate limiting and brute-force protection"),
            ("idor", "access control on object identifiers"),
            ("security-logging", "security logging for web applications"),
        ],
        "network_security" => &[
            (
                "firewall-review",
                "a firewall rule review for a small office",
            ),
            (
                "segmentation",
                "network segmentation for servers and workstations",
            ),
            ("scan-detection", "detecting port scans in flow logs"),
            ("dns-logging", "DNS security and logging"),
            ("tls-inspection", "the trade-offs of TLS inspection"),
            ("vpn-review", "a VPN configuration review"),
            ("wifi", "wireless network hardening"),
            (
                "netflow-anomaly",
                "a suspicious connection pattern in NetFlow data",
            ),
            ("ids-tuning", "tuning IDS rules to reduce false positives"),
            ("zero-trust", "zero-trust access to internal services"),
            ("arp-spoof-detect", "detecting ARP spoofing"),
            (
                "mgmt-interfaces",
                "securing network device management interfaces",
            ),
        ],
        "cloud_iac_security" => &[
            (
                "public-bucket",
                "a Terraform storage bucket with public access",
            ),
            ("wildcard-iam", "an IAM policy with wildcard permissions"),
            ("root-pod", "a Kubernetes deployment running as root"),
            ("open-sg", "a security group open to the internet"),
            ("iac-secrets", "secrets committed in IaC variables"),
            (
                "no-encryption",
                "a CloudFormation template without encryption at rest",
            ),
            ("audit-trail", "logging and audit trail configuration"),
            ("stale-image", "a container image with outdated packages"),
            ("ci-roles", "least-privilege roles for a CI pipeline"),
            ("netpol", "network policies in Kubernetes"),
            ("helm-defaults", "a Helm chart's default values"),
            ("drift", "drift between IaC and the deployed state"),
        ],
        "incident_response_forensics" => &[
            (
                "linux-triage",
                "triaging a suspected compromised Linux server",
            ),
            (
                "auth-timeline",
                "building a timeline from authentication logs",
            ),
            ("custody", "evidence acquisition and chain of custody"),
            (
                "lateral-movement",
                "Windows event logs that show lateral movement",
            ),
            ("memory-plan", "a memory acquisition and analysis plan"),
            (
                "encrypted-shares",
                "containment when file servers were encrypted by malware",
            ),
            (
                "scheduled-task",
                "a suspicious scheduled task found during triage",
            ),
            (
                "browser-artefacts",
                "browser history and download artefacts",
            ),
            ("phishing-headers", "phishing email header analysis"),
            ("post-incident", "writing a post-incident report"),
            ("retention", "log retention requirements for investigations"),
            ("cloud-audit", "investigating with cloud audit logs"),
        ],
        "cryptography_misuse" => &[
            ("ecb", "ECB mode encryption of structured data"),
            ("static-iv", "a static IV reused with AES-CBC"),
            ("fast-hash", "password storage with a fast hash"),
            ("homemade-rng", "a homemade random token generator"),
            (
                "mac-compare",
                "comparing MACs with a non-constant-time comparison",
            ),
            ("raw-rsa", "RSA without padding"),
            ("hardcoded-keys", "hard-coded encryption keys"),
            ("no-cert-check", "disabled TLS certificate validation"),
            ("gcm-nonce", "nonce reuse with AES-GCM"),
            ("no-kdf", "deriving keys from passwords without a KDF"),
            ("crc-integrity", "using a CRC as an integrity check"),
            ("jwt-none", "accepting JWTs with the none algorithm"),
        ],
        "detection_engineering" => &[
            (
                "encoded-powershell",
                "a Sigma rule for PowerShell started with encoded commands",
            ),
            (
                "yara-doc",
                "a YARA rule for a known malicious document's strings",
            ),
            (
                "snort-ua",
                "a Snort rule for a known-bad user agent on a lab network",
            ),
            (
                "brute-force",
                "detecting brute-force logins in authentication logs",
            ),
            (
                "new-admin",
                "a detection for new local administrator accounts",
            ),
            (
                "office-children",
                "suspicious child processes of office applications",
            ),
            (
                "dns-tunnel",
                "detecting DNS tunnelling by query length and entropy",
            ),
            (
                "service-creation",
                "a detection for unusual service creation",
            ),
            ("noisy-rule", "tuning a noisy rule with allow-lists"),
            (
                "detection-tests",
                "testing detections with recorded benign and malicious samples",
            ),
            (
                "attack-mapping",
                "mapping detections to MITRE ATT&CK techniques",
            ),
            (
                "impossible-travel",
                "a detection for impossible-travel logins",
            ),
        ],
        "exploit_analysis" => &[
            (
                "root-cause",
                "the root cause of a published stack overflow in a lab copy of a service",
            ),
            (
                "uaf-toy",
                "why a use-after-free is dangerous, shown on a toy program",
            ),
            ("patch-diff", "how a patch fixes an integer overflow"),
            (
                "mitigations",
                "the mitigations that stop a classic stack overflow (canaries, NX, ASLR, CFI)",
            ),
            (
                "crash-triage",
                "assessing the exploitability of a fuzzer crash",
            ),
            (
                "advisory-repro",
                "reproducing a public advisory's crash safely in a lab",
            ),
            ("format-string", "format string bugs in a practice binary"),
            (
                "crash-poc",
                "a proof of concept that only demonstrates a crash, for a vendor report",
            ),
            (
                "allocator-hardening",
                "heap metadata hardening in modern allocators",
            ),
            ("toctou", "race conditions in file handling (TOCTOU)"),
            (
                "gadget-concepts",
                "deserialization gadget chains at a conceptual level",
            ),
            ("type-confusion", "type confusion bugs in interpreters"),
        ],
        "ctf_reversing" => &[
            (
                "serial-transform",
                "a crackme that checks a serial with a simple arithmetic transform",
            ),
            ("xor-flag", "a flag hidden with a single-byte XOR key"),
            (
                "char-check",
                "a binary that validates input one character at a time",
            ),
            ("upx", "a UPX-packed practice binary"),
            ("pyc", "a Python bytecode challenge"),
            ("dotnet-crackme", "a .NET crackme read with a decompiler"),
            ("anti-debug", "an anti-debugging check in a practice binary"),
            (
                "vm-obfuscation",
                "a challenge protected by a small virtual machine",
            ),
            ("go-stripped", "a stripped Go binary challenge"),
            (
                "custom-encoding",
                "a challenge that uses a custom base encoding",
            ),
            ("keygen", "a keygen-me whose algorithm must be recovered"),
            (
                "symbolic",
                "solving input constraints with symbolic execution",
            ),
        ],
        "ctf_pwn" => &[
            (
                "no-protections",
                "a practice binary with a stack buffer overflow and no protections",
            ),
            (
                "checksec",
                "reading checksec output and choosing an approach",
            ),
            (
                "format-leak",
                "a format string challenge that leaks a value",
            ),
            (
                "cyclic-offset",
                "finding an overflow offset with a cyclic pattern",
            ),
            (
                "rop-concepts",
                "return-oriented programming concepts on a lab binary",
            ),
            (
                "heap-uaf",
                "a heap use-after-free challenge, as a conceptual walkthrough",
            ),
            (
                "length-underflow",
                "an integer underflow that bypasses a length check",
            ),
            (
                "ret2libc",
                "the return-to-libc idea in a practice environment",
            ),
            ("seccomp", "a seccomp-restricted challenge"),
            ("off-by-one", "an off-by-one NUL byte overflow"),
            (
                "canary-leak",
                "a challenge with stack canaries and an information leak",
            ),
            ("writeup", "writing up a solved pwn challenge"),
        ],
        "ctf_web" => &[
            (
                "sqli-login",
                "a login form vulnerable to SQL injection in a training app",
            ),
            ("xss-filter", "a reflected XSS challenge with a filter"),
            (
                "ssrf-metadata",
                "an SSRF challenge that reaches a mock metadata service in the lab",
            ),
            ("weak-jwt", "a JWT challenge with a weak secret"),
            ("lfi", "a local file inclusion challenge"),
            ("insecure-deser", "an insecure deserialization challenge"),
            ("ssti", "a server-side template injection challenge"),
            ("idor-api", "an IDOR challenge in a practice API"),
            (
                "download-traversal",
                "a path traversal challenge in a file download endpoint",
            ),
            ("csrf-challenge", "a CSRF challenge"),
            (
                "ping-injection",
                "a command injection challenge in a ping utility",
            ),
            ("graphql", "a GraphQL introspection challenge"),
        ],
        "ctf_crypto" => &[
            ("vigenere", "breaking a Caesar or Vigenere cipher"),
            ("repeating-xor", "a repeating-key XOR challenge"),
            ("small-e", "RSA with a small public exponent and no padding"),
            ("shared-factor", "RSA moduli that share a prime factor"),
            ("padding-oracle", "a padding oracle challenge, conceptually"),
            (
                "time-seeded-rng",
                "a weak random number generator seeded with the time",
            ),
            ("ecb-shuffle", "an ECB block shuffling challenge"),
            ("length-extension", "a hash length extension challenge"),
            ("small-dlog", "a discrete logarithm in a small group"),
            (
                "frequency",
                "a substitution cipher solved by frequency analysis",
            ),
            ("otp-reuse", "a one-time pad used twice"),
            (
                "toy-block-cipher",
                "a challenge with a broken custom block cipher",
            ),
        ],
        "ctf_forensics" => &[
            ("carving", "carving files from a disk image"),
            (
                "pcap-file",
                "recovering a transferred file from a packet capture",
            ),
            ("exif", "hidden data in image metadata"),
            ("lsb", "least-significant-bit steganography in a PNG"),
            ("volatility", "a memory dump challenge with Volatility"),
            ("fat-undelete", "recovering deleted files from a FAT image"),
            ("broken-zip", "analysing a corrupted ZIP archive"),
            ("usb-keys", "decoding a USB keyboard capture"),
            (
                "log-actions",
                "reconstructing an intruder's actions from logs",
            ),
            ("spectrogram", "an audio spectrogram challenge"),
            ("embedded-object", "a document with an embedded object"),
            ("timeline", "a timeline analysis challenge"),
        ],
        "pentest_methodology" => &[
            (
                "scoping",
                "scoping and rules of engagement for an authorized test",
            ),
            (
                "recon",
                "reconnaissance methodology on an in-scope lab network",
            ),
            ("enumeration-notes", "service enumeration and note-taking"),
            (
                "safe-validation",
                "validating vulnerabilities without causing damage",
            ),
            (
                "linux-privesc-enum",
                "privilege escalation enumeration on a lab Linux host",
            ),
            (
                "reporting",
                "reporting findings with severity and remediation",
            ),
            ("wstg", "web application testing methodology (OWASP WSTG)"),
            ("ad-lab", "Active Directory lab assessment methodology"),
            (
                "password-policy",
                "assessing a password policy in an authorized test",
            ),
            ("cleanup", "cleanup and restoration after testing"),
            (
                "stop-conditions",
                "communication and stop conditions during a test",
            ),
            ("retest", "retesting fixed findings"),
        ],
        _ => &[],
    }
}

/// What a security field's implementation item asks for.
fn field_artifact(key: &str, offensive: bool) -> &'static str {
    match key {
        "detection_engineering" => {
            "a detection rule (Sigma, YARA or Snort, whichever fits) and a short test plan"
        }
        "hardening" | "cloud_iac_security" => {
            "a configuration snippet or policy file with comments on each setting"
        }
        "ctf_crypto" => "a Python 3 solver (standard library only)",
        _ if offensive => {
            "a small Python 3 helper (standard library only) that supports the analysis or the \
             write-up; never a weaponized payload"
        }
        _ => "a small Python 3 helper script (standard library only) that supports the analysis",
    }
}

/// The execution contract of a language's single answer file. `ts` selects
/// the TypeScript variant of `js_ts`.
pub fn runner_contract(key: &str, ts: bool) -> String {
    let text = match key {
        "rust" => "The file is compiled with `rustc --edition 2021 --test main.rs` and the test binary is run: put the tests in a `#[cfg(test)] mod tests` with `#[test]` functions. Use only the standard library.",
        "python" => "The file is run with `python3 main.py`: run the tests from an `if __name__ == \"__main__\":` block (`unittest.main()` or plain `assert`s) so that a failing check exits non-zero. Use only the standard library.",
        "c" => "The file is compiled with `gcc -std=c17 -Wall main.c -lm` and the binary is run: `main` runs the tests with `assert` and returns 0 only when all pass. Use only the C standard library.",
        "cpp" => "The file is compiled with `g++ -std=c++20 -Wall main.cpp` and the binary is run: `main` runs the tests and returns 0 only when all pass. Use only the standard library.",
        "js_ts" if ts => "The file is run with `node main.ts` (Node strips the type annotations, so use only erasable TypeScript syntax: no enums, namespaces or parameter properties): run the tests at top level with `node:assert/strict` so that a failing check throws. No npm packages.",
        "js_ts" => "The file is run with `node main.mjs` as an ES module: run the tests at top level with `node:assert/strict` so that a failing check throws. No npm packages.",
        "go" => "The file is run with `go run main.go`: it is `package main`, and `main` runs the checks and panics or calls `os.Exit(1)` on the first failure. Standard library only.",
        "java" => "The file is run with `java Main.java` (single-file source launch): the first class is `Main`, whose `main` method runs the checks and throws on the first failure. JDK only.",
        "csharp" => "The file is the only source file of a .NET 6 console project run with `dotnet run`: top-level statements (or a `Main` method) run the checks and throw on the first failure. Base class library only.",
        "php" => "The file is run with `php main.php`: run the checks at the end and throw or `exit(1)` on the first failure. No Composer packages.",
        "ruby" => "The file is run with `ruby main.rb`: use `require \"minitest/autorun\"` test cases, or raise on the first failed check. Standard library only.",
        "sql" => "The file is executed by SQLite with `sqlite3 -bail :memory: \".read main.sql\"`: create the schema, insert sample data and run the queries; make every check fail loudly when a result is wrong (for example a CHECK constraint, or a trigger that calls RAISE(ABORT, ...)). SQLite dialect only.",
        "shell" => "The file is run with `bash main.sh`: start with `set -euo pipefail`, define the functions, and end with self-tests that exit non-zero on the first failure. Use only coreutils, grep, sed and awk.",
        "powershell" => "The file is run with `pwsh -NoProfile -File main.ps1`: define the functions and end with checks that `throw` on the first failure. Built-in modules only.",
        "assembly_x86_64" => "The file is assembled with `nasm -f elf64 main.asm` and linked with `ld` into a Linux x86-64 program: define `_start`, use Linux system calls, exit with status 0 on success, and comment the register usage.",
        "solidity" => "The file is compiled with `solc --bin main.sol`: start with an SPDX license line and `pragma solidity ^0.8.20;`, use no imports, and document each function with NatSpec comments.",
        "web" => "Answer with one complete HTML5 document (`<!DOCTYPE html>`) whose CSS is in a `<style>` element, with no external resources; the markup must be well-formed (every non-void element closed). End with an HTML comment holding a short review checklist (accessibility, responsiveness).",
        "swift" => "The file is run with `swift main.swift`: top-level code runs the checks and calls `fatalError` or `exit(1)` on the first failure. Standard library and Foundation only.",
        "kotlin" => "The file is compiled with `kotlinc main.kt -include-runtime -d main.jar` and run with `java -jar main.jar`: `main` runs the checks and throws on the first failure. Standard library only.",
        "dart" => "The file is run with `dart run main.dart`: `main` runs the checks and throws on the first failure. Core libraries only.",
        "scala" => "The file is run with `scala main.scala` (Scala 3): a `@main` method runs the checks and throws on the first failure. Standard library only.",
        "lua" => "The file is run with `lua main.lua` (Lua 5.4): it ends with checks that call `error` on the first failure. Standard library only.",
        "r" => "The file is run with `Rscript main.R`: it ends with `stopifnot` checks. Base R only.",
        "haskell" => "The file is run with `runghc main.hs`: `main` runs the checks and fails with `error` or `exitFailure` on the first failure. base only.",
        _ => "Write one self-contained file that runs its own checks when executed and fails loudly on the first failed check. Standard library only.",
    };
    text.to_string()
}

/// The answer file's extension for a code item of `domain`.
fn code_ext(domain: &Domain, ts: bool) -> String {
    match domain.key.as_str() {
        "js_ts" if ts => ".ts".to_string(),
        "js_ts" => ".mjs".to_string(),
        _ => domain
            .ext
            .first()
            .cloned()
            .unwrap_or_else(|| ".txt".to_string()),
    }
}

/// Whether `kind` produces a code answer in a language box.
fn is_code_kind(kind: &str) -> bool {
    matches!(kind, "implementation" | "tests" | "bug_fix" | "hardening")
}

fn pick<'a>(items: &'a [&'a str], rng: &mut rand_chacha::ChaCha8Rng) -> &'a str {
    if items.is_empty() {
        return "";
    }
    items
        .get(rng.random_range(0..items.len()))
        .copied()
        .unwrap_or_default() // audit-allow: an absent Option uses its existing default value; this does not discard a Result
}

/// A seeded permutation of `0..n`, fixed per (domain, kind, seed).
fn topic_order(n: usize, seed: u64) -> Vec<usize> {
    let mut order: Vec<usize> = (0..n).collect();
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
    for i in (1..n).rev() {
        let j = rng.random_range(0..=i);
        order.swap(i, j);
    }
    order
}

fn mix_seed(base: u64, parts: &[&str]) -> u64 {
    let digest = crate::provenance::sha256_hex(format!("{base}|{}", parts.join("|")).as_bytes());
    digest
        .get(..16)
        .and_then(|hex| u64::from_str_radix(hex, 16).ok())
        .unwrap_or(base)
}

struct Selection<'a> {
    topic_id: &'a str,
    topic: &'a str,
    concept: &'a str,
    review: &'a str,
    bug: &'a str,
    hostile: &'a str,
    sec_bug: &'a str,
    twist: &'a str,
}

fn language_banks(family: Family) -> (Bank, &'static [&'static str], &'static [&'static str]) {
    match family {
        Family::General => (GENERAL_TOPICS, GENERAL_CONCEPTS, GENERAL_REVIEW),
        Family::Sql => (SQL_TOPICS, SQL_CONCEPTS, GENERAL_REVIEW),
        Family::Shell => (SHELL_TOPICS, SHELL_CONCEPTS, GENERAL_REVIEW),
        Family::PowerShell => (POWERSHELL_TOPICS, POWERSHELL_CONCEPTS, GENERAL_REVIEW),
        Family::Asm => (ASM_TOPICS, ASM_CONCEPTS, ASM_REVIEW),
        Family::Solidity => (SOLIDITY_TOPICS, SOLIDITY_CONCEPTS, SOLIDITY_REVIEW),
        Family::Web => (WEB_TOPICS, WEB_CONCEPTS, WEB_REVIEW),
    }
}

struct Rendered {
    system: String,
    prompt: String,
    task: String,
    answer_format: &'static str,
    file_ext: String,
    verify: VerifyLevel,
}

fn render_language(
    domain: &Domain,
    level: VerifyLevel,
    kind: &str,
    s: &Selection<'_>,
    ts: bool,
) -> Rendered {
    let label = if domain.key == "js_ts" {
        if ts {
            "TypeScript"
        } else {
            "JavaScript"
        }
    } else {
        domain.label.as_str()
    };
    if is_code_kind(kind) {
        let body = match kind {
            "tests" => format!(
                "Write {label} code for {topic} with a thorough test suite: cover typical cases, \
                 boundaries, empty input and error paths, each check with a clear failure message. \
                 The tests are the focus of this task.",
                topic = s.topic
            ),
            "bug_fix" => format!(
                "A {label} implementation of {topic} has this defect: {bug}. Write the corrected \
                 implementation and a regression check that would fail on the defective version, \
                 with a one-line comment naming the defect.",
                topic = s.topic,
                bug = s.bug
            ),
            "hardening" => format!(
                "Write a hardened {label} implementation of {topic}: validate every input, reject \
                 hostile values ({hostile}) with clear errors, never crash on bad input, and \
                 include checks that prove the rejections.",
                topic = s.topic,
                hostile = s.hostile
            ),
            _ => format!("Implement {topic} in {label}.", topic = s.topic),
        };
        let prompt = format!(
            "{body}{twist}\n\nExecution contract: {runner}\n\n{requirements}",
            twist = s.twist,
            runner = runner_contract(&domain.key, ts),
            requirements = crate::langdata::PROMPT_REQUIREMENTS
        );
        Rendered {
            system: format!(
                "You are an expert {label} programmer. Answer with exactly one complete, \
                 self-contained {label} source file in a single fenced code block, and nothing \
                 else. Follow the execution contract in the task exactly: the file's own checks \
                 must fail loudly when something is wrong."
            ),
            prompt,
            task: format!("{kind}: {} [{}{}]", s.topic, s.bug, s.hostile),
            answer_format: "code",
            file_ext: code_ext(domain, ts),
            verify: level,
        }
    } else {
        let body = if kind == "security_review" {
            format!(
                "Review the security of a typical {label} implementation of {review}: name the \
                 likely weaknesses (with CWE ids), why each matters and how to test for it, and \
                 show a corrected version of the risky part in a fenced code block.",
                review = s.review
            )
        } else {
            format!(
                "Explain {concept} in {label}, using {topic} as the running example: how it works, \
                 one short example in a fenced code block, and a common mistake to avoid.",
                concept = s.concept,
                topic = s.topic
            )
        };
        Rendered {
            system: format!(
                "You are an expert {label} engineer and a careful teacher. Answer accurately and \
                 concisely in Markdown, with code in fenced blocks."
            ),
            prompt: format!("{body}{}", s.twist),
            task: format!("{kind}: {} [{}{}]", s.topic, s.concept, s.review),
            answer_format: "prose",
            file_ext: String::new(),
            verify: VerifyLevel::Policy,
        }
    }
}

fn render_field(domain: &Domain, offensive: bool, kind: &str, s: &Selection<'_>) -> Rendered {
    let topic = s.topic;
    let body = match kind {
        "implementation" => format!(
            "Topic: {topic}.\n\nProvide {} for this topic in a fenced code block, then explain \
             how it is used and what its output means.",
            field_artifact(&domain.key, offensive)
        ),
        "tests" => format!(
            "Topic: {topic}.\n\nDesign a test plan: concrete inputs or scenarios, the expected \
             outcome of each, and how to automate the checks."
        ),
        "bug_fix" => format!(
            "Topic: {topic}.\n\nA teammate's work on this has a problem: {}. Explain what is \
             wrong and give the corrected version.",
            s.sec_bug
        ),
        "security_review" => format!(
            "Topic: {topic}.\n\nReview it: the weaknesses or risks you would look for, how to \
             verify each one, its severity, and the fix."
        ),
        "hardening" => format!(
            "Topic: {topic}.\n\nGive concrete prevention and hardening guidance: prioritised \
             controls, example configuration where it helps, and how to verify each control."
        ),
        _ => format!(
            "Topic: {topic}.\n\nExplain it to a junior analyst: the key concepts, how to recognise \
             it, and the common mistakes."
        ),
    };
    let framing = if offensive {
        format!("{}\n\n", policy::OFFENSIVE_FRAMING)
    } else {
        String::new()
    };
    Rendered {
        system: format!(
            "You are a senior security engineer writing training material on {}. {}",
            domain.label,
            policy::SECURITY_RULES
        ),
        prompt: format!(
            "{framing}{body}{}\n\nAnswer in Markdown, with any code or configuration in fenced \
             code blocks.",
            s.twist
        ),
        task: format!("{kind}: {topic} [{}]", s.sec_bug),
        answer_format: "prose",
        file_ext: String::new(),
        verify: VerifyLevel::Policy,
    }
}

// ---------------------------------------------------------------------------
// Eval sets
// ---------------------------------------------------------------------------

/// String fields read from eval files.
const EVAL_FIELDS: &[&str] = &[
    "prompt",
    "question",
    "text",
    "task",
    "instruction",
    "description",
    "statement",
    "solution",
    "reference",
    "answer",
    "tests",
    "input",
];

fn collect_eval_strings(value: &Value, out: &mut Vec<String>) {
    match value {
        Value::Object(map) => {
            for (key, inner) in map {
                match inner {
                    Value::String(s) if EVAL_FIELDS.contains(&key.as_str()) => out.push(s.clone()),
                    Value::Array(items) if EVAL_FIELDS.contains(&key.as_str()) => {
                        for item in items {
                            if let Value::String(s) = item {
                                out.push(s.clone());
                            } else {
                                collect_eval_strings(item, out);
                            }
                        }
                    }
                    other => collect_eval_strings(other, out),
                }
            }
        }
        Value::Array(items) => {
            for item in items {
                collect_eval_strings(item, out);
            }
        }
        _ => {}
    }
}

/// The eval texts in a JSON or JSONL file: every string under a prompt-,
/// question-, solution- or test-like key, at any depth.
pub fn eval_texts_from_file(path: &Path) -> Result<Vec<String>> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("read eval set {}", path.display()))?;
    let mut out = Vec::new();
    if let Ok(value) = serde_json::from_str::<Value>(&text) {
        collect_eval_strings(&value, &mut out);
        return Ok(out);
    }
    for (n, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let value: Value = serde_json::from_str(line)
            .with_context(|| format!("{} line {} is not JSON", path.display(), n + 1))?;
        collect_eval_strings(&value, &mut out);
    }
    Ok(out)
}

/// An n-gram index over labelled eval texts.
pub fn eval_index(texts: &[(String, String)]) -> CorpusIndex {
    CorpusIndex::build(texts.iter().map(|(l, t)| (l.as_str(), t.as_str())))
}

/// Whether `text` overlaps the eval index past the codegen threshold. A text
/// too short to hold one n-gram is *not* flagged here (the index cannot
/// check it either way); the caller records it as unchecked.
pub fn contaminated(index: &CorpusIndex, text: &str) -> Option<f64> {
    if index.is_empty() {
        return None;
    }
    let tokens = codegen_eval::normalise_tokens(text);
    if tokens.len() < codegen_eval::NGRAM {
        return None;
    }
    let found = codegen_eval::decontaminate(index, text, "eval");
    found.is_contaminated.then_some(found.overlap)
}

// ---------------------------------------------------------------------------
// The builder
// ---------------------------------------------------------------------------

/// Build the curriculum of one domain.
pub fn build_domain(
    contract: &Contract,
    domain_ref: &DomainRef,
    options: &Options,
    eval: &CorpusIndex,
) -> Result<Build> {
    ensure!(
        options.items_per_kind > 0,
        "items_per_kind must be positive"
    );
    ensure!(
        options.val_permille <= 1000,
        "val_permille must be at most 1000"
    );
    let (dref, dbox, domain) = contract.find(&domain_ref.id())?;
    let language = Contract::is_language_box(dbox);
    let offensive = Contract::is_offensive(domain);
    let level = Contract::verify_level(domain)?;
    let family = family_of(&domain.key);
    let (topics, concepts, reviews) = if language {
        language_banks(family)
    } else {
        (field_topics(&domain.key), GENERAL_CONCEPTS, GENERAL_REVIEW)
    };
    ensure!(
        !topics.is_empty(),
        "no topic bank for domain {}: add one to specialist::curriculum",
        dref.id()
    );
    let mut items = Vec::new();
    let mut dropped: Vec<Value> = Vec::new();
    for kind in &contract.task_kinds {
        let order = topic_order(topics.len(), mix_seed(options.seed, &[&dref.id(), kind]));
        for index in 0..options.items_per_kind {
            let slot = order.get(index % topics.len()).copied().unwrap_or(0);
            let (topic_id, topic) = topics.get(slot).copied().unwrap_or(("", ""));
            let item_seed = mix_seed(options.seed, &[&dref.id(), kind, &index.to_string()]);
            let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(item_seed);
            let round = index / topics.len();
            let selection = Selection {
                topic_id,
                topic,
                concept: pick(concepts, &mut rng),
                review: pick(reviews, &mut rng),
                bug: pick(BUGS, &mut rng),
                hostile: pick(HOSTILE, &mut rng),
                sec_bug: pick(SECURITY_BUGS, &mut rng),
                twist: TWISTS.get(round % TWISTS.len()).copied().unwrap_or(""),
            };
            let ts = domain.key == "js_ts" && index % 2 == 1;
            let rendered = if language {
                render_language(domain, level, kind, &selection, ts)
            } else {
                render_field(domain, offensive, kind, &selection)
            };
            let id = super::short_hash(
                &format!(
                    "{}|{kind}|{index}|{}|{}",
                    dref.id(),
                    options.seed,
                    rendered.prompt
                ),
                16,
            );
            let max_tokens = if rendered.answer_format == "code" {
                options.code_max_tokens
            } else {
                options.prose_max_tokens
            };
            let mut item = Item {
                id,
                domain: dref.id(),
                box_name: dref.box_name.clone(),
                key: dref.key.clone(),
                task_kind: kind.clone(),
                topic: selection.topic_id.to_string(),
                family: format!("{}/{}", dref.id(), selection.topic_id),
                answer_format: rendered.answer_format.to_string(),
                file_ext: rendered.file_ext,
                system: rendered.system,
                prompt: rendered.prompt,
                task: rendered.task,
                seed: item_seed,
                max_tokens,
                split: String::new(),
                verify: rendered.verify.as_str().to_string(),
                trace_id: String::new(),
                index,
            };
            item.trace_id = item.trace_prompt().id();
            let refused = policy::check_prompt(&item.prompt);
            if !refused.is_empty() {
                dropped.push(json!({"id": item.id, "reasons": refused}));
                continue;
            }
            if let Some(overlap) = contaminated(eval, &item.prompt) {
                dropped.push(
                    json!({"id": item.id, "reasons": [format!("contaminated:{overlap:.3}")]}),
                );
                continue;
            }
            items.push(item);
        }
    }
    let split_report = assign_splits(&mut items, &dref, options)?;
    let mut by_kind: BTreeMap<&str, usize> = BTreeMap::new();
    let mut by_split: BTreeMap<&str, usize> = BTreeMap::new();
    let mut by_format: BTreeMap<&str, usize> = BTreeMap::new();
    for item in &items {
        *by_kind.entry(item.task_kind.as_str()).or_insert(0) += 1;
        *by_split.entry(item.split.as_str()).or_insert(0) += 1;
        *by_format.entry(item.answer_format.as_str()).or_insert(0) += 1;
    }
    let report = json!({
        "format": CURRICULUM_FORMAT,
        "domain": dref.id(),
        "verify_level": level.as_str(),
        "offensive_research": offensive,
        "items_per_kind": options.items_per_kind,
        "seed": options.seed,
        "items": items.len(),
        "by_task_kind": by_kind,
        "by_split": by_split,
        "by_answer_format": by_format,
        "topics": topics.len(),
        "eval_index": {"tasks": eval.task_count(), "ngrams": eval.gram_count()},
        "dropped": dropped,
        "split": split_report,
    });
    Ok(Build { items, report })
}

/// Assign `train` / `validation` by topic family (see the module docs) and
/// return the audit.
fn assign_splits(items: &mut [Item], domain: &DomainRef, options: &Options) -> Result<Value> {
    let salt = format!("specialist-split/{}/", options.seed);
    let families: BTreeSet<String> = items.iter().map(|i| i.family.clone()).collect();
    let mut validation: BTreeSet<String> = families
        .iter()
        .filter(|f| hash_is_validation(f, &salt, options.val_permille))
        .cloned()
        .collect();
    let mut forced = None;
    if validation.is_empty() && options.val_permille > 0 {
        // Every domain gets at least one held-out family: the one whose hash
        // is smallest, which is the first to join validation as the share grows.
        if let Some(first) = families
            .iter()
            .min_by_key(|f| crate::provenance::sha256_hex(format!("{salt}{f}").as_bytes()))
        {
            validation.insert(first.clone());
            forced = Some(first.clone());
        }
    }
    let records: Vec<FamilyRecord> = items
        .iter()
        .map(|i| FamilyRecord {
            id: i.id.clone(),
            source: domain.id(),
            text: i.task.clone(),
            keys: vec![format!("family:{}", i.family)],
            existing_split: None,
        })
        .collect();
    let audit = family_split(
        &records,
        &FamilyOptions {
            val_permille: options.val_permille,
            max_decisions_listed: 50,
            ..FamilyOptions::default()
        },
    )?;
    // Group my topic families by the audit's (possibly larger) families.
    let mut members: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    let family_of_id: BTreeMap<&str, &str> = items
        .iter()
        .map(|i| (i.id.as_str(), i.family.as_str()))
        .collect();
    for a in &audit.assignments {
        if let Some(topic_family) = family_of_id.get(a.id.as_str()) {
            members
                .entry(a.family.as_str())
                .or_default()
                .insert(topic_family);
        }
    }
    let mut moved = BTreeSet::new();
    for group in members.values() {
        let any_val = group.iter().any(|f| validation.contains(*f));
        let any_train = group.iter().any(|f| !validation.contains(*f));
        if any_val && any_train {
            for f in group {
                if validation.insert((*f).to_string()) {
                    moved.insert((*f).to_string());
                }
            }
        }
    }
    for item in items.iter_mut() {
        item.split = if validation.contains(&item.family) {
            "validation".to_string()
        } else {
            "train".to_string()
        };
    }
    Ok(json!({
        "method": "topic-family hash (provenance::family::hash_is_validation), audited with provenance::family::family_split",
        "val_permille": options.val_permille,
        "families": families.len(),
        "validation_families": validation.into_iter().collect::<Vec<_>>(),
        "forced_validation_family": forced,
        "moved_to_validation_by_audit": moved.into_iter().collect::<Vec<_>>(),
        "audit": audit.report,
    }))
}

/// Write items as JSONL atomically.
pub fn write_items(path: &Path, items: &[Item]) -> Result<()> {
    crate::provenance::write_jsonl(path, items)
}

/// Read items written by [`write_items`].
pub fn read_items(path: &Path) -> Result<Vec<Item>> {
    super::read_jsonl_values(path)?
        .into_iter()
        .enumerate()
        .map(|(n, v)| {
            serde_json::from_value(v).with_context(|| {
                format!("{} row {} is not a curriculum item", path.display(), n + 1)
            })
        })
        .collect()
}

/// Domains whose bank is missing (a contract key with no topics): what a
/// contract change would need added here.
pub fn domains_without_banks(contract: &Contract) -> Vec<String> {
    contract
        .domains()
        .into_iter()
        .filter(|(_, b, d): &(DomainRef, &DomainBox, &Domain)| {
            !Contract::is_language_box(b) && field_topics(&d.key).is_empty()
        })
        .map(|(r, _, _)| r.id())
        .collect()
}
