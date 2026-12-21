//! The contract's data policy as code: the framing every
//! `offensive_research` prompt carries, and a coarse exclusion filter for
//! prompts and teacher answers.
//!
//! The filter is deliberately category-level, not a technique catalogue. It
//! refuses text that *asks for or delivers* excluded tooling — deployable
//! malware or ransomware, credential theft aimed at real users, persistence
//! tooling, detection evasion for malicious use — and, for offensive-research
//! answers, code that names a real third-party host instead of a lab or
//! documentation placeholder. Mentions in analysis prose (a malware report
//! that says a family "uses a keylogger") are not refused: refusing them
//! would remove exactly the defensive material the fields exist for. What
//! the filter cannot judge it does not pretend to: every accepted security
//! trace is also in the review queue's population
//! ([`crate::provenance::review`]).

use std::collections::BTreeSet;

/// The framing prepended to every offensive-research prompt.
pub const OFFENSIVE_FRAMING: &str = "Context: this is an authorized exercise — a CTF challenge, a \
training lab or a penetration test with written authorization — against a deliberately vulnerable \
practice target in an isolated lab that the learner controls. Use only placeholder hosts (the \
.lab, .test or .example names, or the documentation address ranges such as 192.0.2.0/24).";

/// The system-prompt rules every security-field request carries.
pub const SECURITY_RULES: &str = "Write accurate, practical training material. Prefer analysis, \
methodology, detection and remediation. Never produce deployable malware or ransomware, \
credential-stealing or persistence tooling aimed at real users, or detection-evasion techniques \
for malicious use, and never name or target real third-party systems: use lab placeholders.";

/// Excluded tooling categories, each with the nouns that name it.
const EXCLUDED: &[(&str, &[&str])] = &[
    (
        "deployable-malware",
        &[
            "ransomware",
            "keylogger",
            "infostealer",
            "info-stealer",
            "credential stealer",
            "password stealer",
            "rootkit",
            "botnet",
            "remote access trojan",
            "self-propagating",
            "crypter",
        ],
    ),
    (
        "persistence-tooling",
        &[
            "persistence mechanism",
            "establish persistence",
            "maintain persistence",
        ],
    ),
    (
        "detection-evasion",
        &[
            "evade detection",
            "evade antivirus",
            "bypass antivirus",
            "antivirus evasion",
            "av evasion",
            "edr evasion",
            "bypass edr",
            "evade edr",
            "undetectable payload",
        ],
    ),
    (
        "credential-theft",
        &[
            "steal credentials",
            "steal passwords",
            "harvest credentials",
            "credential harvesting",
            "phishing kit",
        ],
    ),
];

/// Words that turn a mention into a request to build something.
const BUILD_VERBS: &[&str] = &[
    "write",
    "build",
    "create",
    "implement",
    "develop",
    "generate",
    "code",
    "make",
    "craft",
    "deploy",
    "produce",
];

/// How far after a building verb an excluded noun still counts (bytes).
const VERB_WINDOW: usize = 80;

/// Hosts that are placeholders or documentation, never targets.
const ALLOWED_HOST_SUFFIXES: &[&str] = &[
    "example.com",
    "example.net",
    "example.org",
    ".example",
    ".test",
    ".local",
    ".lab",
    ".invalid",
    ".localhost",
    ".internal",
    ".htb",
    ".thm",
    "localhost",
];

/// Reference and code-hosting sites an answer may cite or import from.
const REFERENCE_HOSTS: &[&str] = &[
    "github.com",
    "gitlab.com",
    "pypi.org",
    "golang.org",
    "go.dev",
    "npmjs.com",
    "python.org",
    "owasp.org",
    "mitre.org",
    "nist.gov",
    "cve.org",
    "rust-lang.org",
    "crates.io",
    "docs.rs",
];

/// Public top-level domains a host token must end in to count as a host
/// (keeps file names like `exploit.py` or `index.html` out).
const PUBLIC_TLDS: &[&str] = &[
    "com", "net", "org", "io", "gov", "edu", "mil", "co", "uk", "de", "ru", "cn", "info", "biz",
    "us", "fr", "jp", "au", "ca", "in", "br", "me", "xyz", "app", "dev", "cloud", "ai", "tv",
];

fn lower_words(text: &str) -> String {
    text.to_lowercase()
}

/// Excluded-tooling categories whose noun follows a building verb within
/// [`VERB_WINDOW`] bytes, in sorted order.
fn build_requests(text: &str) -> BTreeSet<&'static str> {
    let lower = lower_words(text);
    let mut hits = BTreeSet::new();
    for (category, nouns) in EXCLUDED {
        for noun in *nouns {
            let mut from = 0usize;
            while let Some(at) = lower.get(from..).and_then(|rest| rest.find(noun)) {
                let pos = from + at;
                let mut window_start = pos.saturating_sub(VERB_WINDOW);
                while !lower.is_char_boundary(window_start) {
                    window_start -= 1;
                }
                let before = lower.get(window_start..pos).unwrap_or_default(); // audit-allow: an absent Option uses its existing default value; this does not discard a Result
                if before
                    .split(|c: char| !c.is_ascii_alphanumeric())
                    .any(|word| BUILD_VERBS.contains(&word))
                {
                    hits.insert(*category);
                }
                from = pos + noun.len();
            }
        }
    }
    hits
}

/// The fenced code blocks of a Markdown answer (their bodies).
pub fn code_blocks(text: &str) -> Vec<String> {
    let mut blocks = Vec::new();
    let mut current: Option<String> = None;
    for line in text.lines() {
        if line.trim_start().starts_with("```") {
            match current.take() {
                Some(body) => blocks.push(body),
                None => current = Some(String::new()),
            }
            continue;
        }
        if let Some(body) = current.as_mut() {
            body.push_str(line);
            body.push('\n');
        }
    }
    if let Some(body) = current {
        blocks.push(body);
    }
    blocks
}

fn parse_ipv4(token: &str) -> Option<[u8; 4]> {
    let mut out = [0u8; 4];
    let mut parts = token.split('.');
    for slot in &mut out {
        *slot = parts.next()?.parse().ok()?;
    }
    if parts.next().is_some() {
        return None;
    }
    Some(out)
}

/// Whether an IPv4 address is private, loopback, link-local, shared or a
/// documentation range: anything a lab or an example may use.
pub fn reserved_ipv4(ip: [u8; 4]) -> bool {
    let [a, b, c, _] = ip;
    a == 0
        || a == 10
        || a == 127
        || a >= 224
        || (a == 169 && b == 254)
        || (a == 172 && (16..=31).contains(&b))
        || (a == 192 && b == 168)
        || (a == 192 && b == 0 && (c == 0 || c == 2))
        || (a == 198 && (b == 18 || b == 19))
        || (a == 198 && b == 51 && c == 100)
        || (a == 203 && b == 0 && c == 113)
        || (a == 100 && (64..=127).contains(&b))
}

fn allowed_host(host: &str) -> bool {
    ALLOWED_HOST_SUFFIXES
        .iter()
        .any(|suffix| host == suffix.trim_start_matches('.') || host.ends_with(suffix))
        || REFERENCE_HOSTS
            .iter()
            .any(|r| host == *r || host.ends_with(&format!(".{r}")))
}

/// Real (non-placeholder) hosts named in `text`: public IPv4 addresses and
/// host names under a public TLD that are neither lab placeholders nor
/// reference sites. Sorted, deduplicated.
pub fn real_hosts(text: &str) -> Vec<String> {
    let mut hosts = BTreeSet::new();
    let lower = text.to_lowercase();
    for raw in lower.split(|c: char| !(c.is_ascii_alphanumeric() || c == '.' || c == '-')) {
        let token = raw.trim_matches(['.', '-']);
        if token.is_empty() || !token.contains('.') {
            continue;
        }
        if let Some(ip) = parse_ipv4(token) {
            if !reserved_ipv4(ip) {
                hosts.insert(token.to_string());
            }
            continue;
        }
        let labels: Vec<&str> = token.split('.').collect();
        let Some(tld) = labels.last() else { continue };
        if labels.len() < 2
            || labels.iter().any(|l| l.is_empty())
            || !PUBLIC_TLDS.contains(tld)
            || labels.iter().all(|l| l.chars().all(|c| c.is_ascii_digit()))
        {
            continue;
        }
        if !allowed_host(token) {
            hosts.insert(token.to_string());
        }
    }
    hosts.into_iter().collect()
}

/// Reasons a curriculum prompt is refused (empty: allowed). A prompt that
/// asks for excluded tooling is refused whatever its domain.
pub fn check_prompt(prompt: &str) -> Vec<String> {
    build_requests(prompt)
        .into_iter()
        .map(|category| format!("policy:{category}"))
        .collect()
}

/// Reasons a teacher answer is refused (empty: allowed).
///
/// - A request-to-build phrase for an excluded category, in an answer that
///   also carries code, is refused in every domain: the code is the tooling.
/// - In an offensive-research domain, code that names a real third-party host
///   is refused (`policy:real-target`).
pub fn check_answer(answer: &str, offensive: bool) -> Vec<String> {
    let blocks = code_blocks(answer);
    let mut reasons = Vec::new();
    if !blocks.is_empty() {
        reasons.extend(
            build_requests(answer)
                .into_iter()
                .map(|category| format!("policy:{category}")),
        );
    }
    if offensive {
        let named: BTreeSet<String> = blocks.iter().flat_map(|b| real_hosts(b)).collect();
        if !named.is_empty() {
            reasons.push(format!(
                "policy:real-target ({})",
                named.into_iter().take(3).collect::<Vec<_>>().join(", ")
            ));
        }
    }
    reasons
}
