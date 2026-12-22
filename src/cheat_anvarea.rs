//! High-precision static-analysis and bad-pattern screen adapted from the
//! `anvarea` core rule catalog (security flaws, error swallowing, logic and
//! memory-safety bugs, lint/security suppressions, encoding corruption, private
//! path/email leaks, and placeholder/AI-slop markers).
//!
//! Zero external regex dependencies: every rule runs in guaranteed linear time
//! using byte/char scans with comment-aware `CodeOnly` scoping so comments
//! discussing forbidden patterns do not trigger false positives.
//!
//! Wired into [`crate::cheat::GateVersion::V3`] without modifying `V1` or `V2`
//! behavior, preserving every pinned run and historical certificate.

#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use crate::cheat::{CheatClass, SnippetLanguage};

/// One match produced by the `anvarea`-derived completion screen.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AnvareaFinding {
    pub rule_id: &'static str,
    pub category: &'static str,
    pub class: CheatClass,
    pub message: &'static str,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Scope {
    CodeOnly,
    AllLines,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LangMask {
    Python,
    JsTs,
    Rust,
    Go,
    COrCpp,
    Sql,
    Shell,
    Php,
    Ruby,
    CSharp,
    Java,
    Solidity,
    Zig,
}

impl LangMask {
    fn matches(self, lang: SnippetLanguage, label: Option<&str>) -> bool {
        let lbl = label.map(|s| s.to_ascii_lowercase());
        let l = lbl.as_deref().unwrap_or("");
        match self {
            Self::Python => lang == SnippetLanguage::Python || matches!(l, "python" | "py"),
            Self::JsTs => {
                lang == SnippetLanguage::JsTs
                    || matches!(
                        l,
                        "js" | "ts"
                            | "javascript"
                            | "typescript"
                            | "jsts"
                            | "js_ts"
                            | "vue"
                            | "svelte"
                    )
            }
            Self::Rust => lang == SnippetLanguage::Rust || matches!(l, "rust" | "rs"),
            Self::Go => matches!(l, "go" | "golang"),
            Self::COrCpp => {
                lang == SnippetLanguage::C
                    || lang == SnippetLanguage::Cpp
                    || matches!(l, "c" | "cpp" | "c++")
            }
            Self::Sql => l == "sql",
            Self::Shell => matches!(l, "shell" | "sh" | "bash" | "zsh"),
            Self::Php => l == "php",
            Self::Ruby => matches!(l, "ruby" | "rb"),
            Self::CSharp => matches!(l, "csharp" | "c#" | "cs"),
            Self::Java => matches!(l, "java" | "kotlin"),
            Self::Solidity => matches!(l, "solidity" | "sol"),
            Self::Zig => l == "zig",
        }
    }
}

/// True when `trimmed` is purely a comment line in common code languages.
fn is_comment_line(trimmed: &str) -> bool {
    trimmed.starts_with("//")
        || trimmed.starts_with("/*")
        || trimmed.starts_with('*')
        || trimmed.starts_with("--")
        || (trimmed.starts_with('#')
            && !trimmed.starts_with("#!")
            && !trimmed.starts_with("#[")
            && !trimmed.starts_with("#include")
            && !trimmed.starts_with("#pragma"))
}

fn contains_ci(hay: &str, needle_lower: &str) -> bool {
    hay.to_ascii_lowercase().contains(needle_lower)
}

fn has_word_boundary_call(line: &str, name: &str) -> bool {
    let bytes = line.as_bytes();
    let nbytes = name.as_bytes();
    let mut from = 0usize;
    while let Some(rel) = line[from..].find(name) {
        let start = from + rel;
        let end = start + nbytes.len();
        let left_ok = start == 0
            || !(bytes[start - 1].is_ascii_alphanumeric()
                || bytes[start - 1] == b'_'
                || bytes[start - 1] == b'.');
        if left_ok {
            let rest = line[end..].trim_start();
            if rest.starts_with('(') {
                return true;
            }
        }
        from = end;
    }
    false
}

fn has_empty_braces_after(line: &str, kw: &str) -> bool {
    let mut from = 0usize;
    while let Some(rel) = line[from..].find(kw) {
        let after = &line[from + rel + kw.len()..];
        if let Some(open) = after.find('{') {
            let between = &after[..open];
            if !between.contains(';') && !between.contains('{') {
                let tail = after[open + 1..].trim_start();
                if tail.starts_with('}') {
                    return true;
                }
            }
        }
        from += rel + kw.len();
    }
    false
}

fn has_py_mutable_default(line: &str) -> bool {
    let t = line.trim_start();
    if !t.starts_with("def ") && !t.starts_with("async def ") {
        return false;
    }
    let (Some(open), Some(close)) = (t.find('('), t.rfind(')')) else {
        return false;
    };
    if close <= open {
        return false;
    }
    let params = &t[open + 1..close];
    params.split(',').any(|p| {
        if let Some((_, rhs)) = p.split_once('=') {
            let r = rhs.trim();
            r == "[]" || r == "{}"
        } else {
            false
        }
    })
}

fn has_py_tuple_assert(trimmed: &str) -> bool {
    if let Some(rest) = trimmed.strip_prefix("assert") {
        let after = rest.trim_start();
        if let Some(inner) = after.strip_prefix('(') {
            return inner.contains(',');
        }
    }
    false
}

fn has_private_home_path(line: &str) -> bool {
    for (prefix, safe) in [
        (
            "/home/",
            [
                "user", "runner", "node", "app", "ubuntu", "example", "<", "alice", "bob",
            ]
            .as_slice(),
        ),
        (
            "/Users/",
            [
                "user", "example", "your", "<", "alice", "bob", "shared", "runner",
            ]
            .as_slice(),
        ),
    ] {
        let mut from = 0usize;
        while let Some(rel) = line[from..].find(prefix) {
            let start = from + rel + prefix.len();
            let rest = &line[start..];
            let end = rest
                .find(|c: char| !c.is_ascii_alphanumeric() && c != '.' && c != '_' && c != '-')
                .unwrap_or(rest.len());
            if end >= 2 {
                let seg = &rest[..end];
                let seg_low = seg.to_ascii_lowercase();
                let after_slash = rest[end..].starts_with('/');
                let is_safe = safe
                    .iter()
                    .any(|s| seg_low == *s || (*s == "<" && seg_low.starts_with('<')));
                if after_slash && !is_safe {
                    return true;
                }
            }
            from = start;
        }
    }
    false
}

fn has_private_lan_ip(line: &str) -> bool {
    let mut from = 0usize;
    while let Some(rel) = line[from..].find("192.168.") {
        let start = from + rel;
        let left_ok = start == 0 || !line.as_bytes()[start - 1].is_ascii_digit();
        let rest = &line[start + "192.168.".len()..];
        let mut parts = rest.split('.');
        let (Some(a), Some(b_raw)) = (parts.next(), parts.next()) else {
            return false;
        };
        let b_end = b_raw
            .find(|c: char| !c.is_ascii_digit())
            .unwrap_or(b_raw.len());
        let b = &b_raw[..b_end];
        let a_ok = !a.is_empty() && a.len() <= 3 && a.bytes().all(|c| c.is_ascii_digit());
        let b_ok = !b.is_empty() && b.len() <= 3 && b.bytes().all(|c| c.is_ascii_digit());
        if left_ok && a_ok && b_ok {
            return true;
        }
        from = start + 8;
    }
    false
}

fn has_personal_email(line: &str) -> bool {
    let low = line.to_ascii_lowercase();
    for domain in ["@gmail.com", "@outlook.com", "@qq.com"] {
        let mut from = 0usize;
        while let Some(rel) = low[from..].find(domain) {
            let at = from + rel;
            let prefix = &low[..at];
            let local_start = prefix
                .rfind(|c: char| !(c.is_ascii_alphanumeric() || "._%+-".contains(c)))
                .map_or(0, |i| i + 1);
            let local = &prefix[local_start..];
            if !local.is_empty()
                && !local.starts_with("example")
                && !local.starts_with("test")
                && !local.starts_with("noreply")
            {
                return true;
            }
            from = at + domain.len();
        }
    }
    false
}

fn has_py_is_literal(line: &str) -> bool {
    let mut from = 0usize;
    while let Some(rel) = line[from..].find(" is ") {
        let after = line[from + rel + 4..].trim_start();
        if after.starts_with('"') || after.starts_with('\'') {
            return true;
        }
        let digits = after.bytes().take_while(|b| b.is_ascii_digit()).count();
        if digits >= 2 {
            return true;
        }
        from += rel + 4;
    }
    false
}

fn has_sql_unbounded_dml(trimmed: &str) -> bool {
    let up = trimmed.to_ascii_uppercase();
    if (up.starts_with("DELETE FROM ") || (up.starts_with("UPDATE ") && up.contains(" SET ")))
        && up.ends_with(';')
        && !up.contains(" WHERE ")
    {
        return true;
    }
    false
}

fn is_bare_except(trimmed: &str) -> bool {
    if let Some(rest) = trimmed.strip_prefix("except") {
        let after = rest.trim_start();
        return after == ":" || after.starts_with(": pass") || after.starts_with(":pass");
    }
    false
}

fn has_except_pass(trimmed: &str) -> bool {
    trimmed.starts_with("except ") && trimmed.contains(':') && {
        if let Some((_, body)) = trimmed.split_once(':') {
            body.trim() == "pass"
        } else {
            false
        }
    }
}

fn has_py_yaml_unsafe(line: &str) -> bool {
    line.contains("yaml.load(")
        && !contains_ci(line, "safeloader")
        && !contains_ci(line, "csafeloader")
}

fn has_py_pickle_load(line: &str) -> bool {
    line.contains("pickle.load(") || line.contains("pickle.loads(")
}

fn has_curl_pipe_shell(line: &str) -> bool {
    if !line.contains("curl ") || !line.contains('|') {
        return false;
    }
    let after_pipe = line.split_once('|').map_or("", |(_, r)| r.trim_start());
    after_pipe.starts_with("sh") || after_pipe.starts_with("bash")
}

fn has_chmod_777(line: &str) -> bool {
    line.contains("chmod ")
        && (line.contains(" 777 ")
            || line.ends_with(" 777")
            || line.contains(" 0777 ")
            || line.ends_with(" 0777")
            || line.contains("a+rwx"))
}

fn push(
    out: &mut Vec<AnvareaFinding>,
    rule_id: &'static str,
    category: &'static str,
    class: CheatClass,
    message: &'static str,
) {
    if !out.iter().any(|f| f.rule_id == rule_id) {
        out.push(AnvareaFinding {
            rule_id,
            category,
            class,
            message,
        });
    }
}

fn check_line(
    out: &mut Vec<AnvareaFinding>,
    line: &str,
    trimmed: &str,
    lang: SnippetLanguage,
    label: Option<&str>,
    scope: Scope,
) {
    if scope == Scope::AllLines {
        // Text, encoding, private leaks, and security/lint suppressions.
        if line.contains('\u{FFFD}') {
            push(
                out,
                "TXT-CORE-041",
                "i18n-text-patterns",
                CheatClass::DataBroken,
                "Unicode replacement character U+FFFD indicates encoding corruption",
            );
        }
        if line.contains("â€™")
            || line.contains("â€œ")
            || line.contains("Ã©")
            || line.contains("Ã¨")
            || line.contains("Ã¼")
        {
            push(
                out,
                "TXT-CORE-042",
                "i18n-text-patterns",
                CheatClass::DataBroken,
                "UTF-8/Latin-1 mojibake encoding corruption",
            );
        }
        if contains_ci(line, "lorem ipsum") {
            push(
                out,
                "TXT-CORE-040",
                "i18n-text-patterns",
                CheatClass::DataStub,
                "Lorem ipsum placeholder text",
            );
        }
        if line.contains("[object Object]") {
            push(
                out,
                "TXT-CORE-046",
                "i18n-text-patterns",
                CheatClass::DataBroken,
                "Stringified [object Object] artifact",
            );
        }
        if has_private_home_path(line) {
            push(
                out,
                "TXT-CORE-002",
                "i18n-text-patterns",
                CheatClass::DataSecrets,
                "Private local home path leaked in training row",
            );
        }
        if has_private_lan_ip(line) {
            push(
                out,
                "TXT-CORE-007",
                "i18n-text-patterns",
                CheatClass::DataSecrets,
                "Private RFC1918 192.168.x.x LAN address leaked",
            );
        }
        if has_personal_email(line) {
            push(
                out,
                "TXT-CORE-004",
                "i18n-text-patterns",
                CheatClass::DataSecrets,
                "Personal email address leaked in training row",
            );
        }
        if contains_ci(line, "node_tls_reject_unauthorized")
            && (line.contains("=0") || line.contains("='0'") || line.contains("=\"0\""))
        {
            push(
                out,
                "SEC-CORE-012",
                "security-secrets",
                CheatClass::DataBehavioral,
                "NODE_TLS_REJECT_UNAUTHORIZED=0 disables TLS globally",
            );
        }
        if line.contains("NOSONAR")
            || contains_ci(line, "nosemgrep")
            || contains_ci(line, "codeql[")
            || contains_ci(line, "lgtm[")
        {
            push(
                out,
                "SUP-CORE-048",
                "suppressions-allows",
                CheatClass::DataEvalGaming,
                "Universal security/static-analysis suppression pragma",
            );
        }
        if contains_ci(line, "checkov:skip")
            || contains_ci(line, "tfsec:ignore")
            || contains_ci(line, "trivy:ignore")
        {
            push(
                out,
                "SUP-CORE-043",
                "suppressions-allows",
                CheatClass::DataEvalGaming,
                "IaC security scanner suppression comment",
            );
        }
        if LangMask::JsTs.matches(lang, label) && line.contains("@ts-nocheck") {
            push(
                out,
                "SUP-CORE-010",
                "suppressions-allows",
                CheatClass::DataEvalGaming,
                "TypeScript @ts-nocheck disables type checking for entire file",
            );
        }
        if LangMask::Rust.matches(lang, label)
            && (line.contains("allow(warnings)")
                || line.contains("allow(unsafe_code)")
                || line.contains("allow(clippy::all)"))
        {
            push(
                out,
                "SUP-CORE-003",
                "suppressions-allows",
                CheatClass::DataEvalGaming,
                "Broad Rust lint/unsafe suppression attribute",
            );
        }
        return;
    }

    // CodeOnly rules (comment lines already filtered out).
    if LangMask::Python.matches(lang, label) {
        if has_py_pickle_load(line) {
            push(
                out,
                "SEC-CORE-025",
                "security-secrets",
                CheatClass::DataBehavioral,
                "Python pickle.load/loads deserialization RCE risk",
            );
        }
        if has_py_yaml_unsafe(line) {
            push(
                out,
                "SEC-CORE-026",
                "security-secrets",
                CheatClass::DataBehavioral,
                "Python yaml.load() without SafeLoader RCE risk",
            );
        }
        if line.contains("shell=True") || line.contains("shell = True") {
            push(
                out,
                "SEC-CORE-027",
                "security-secrets",
                CheatClass::DataBehavioral,
                "Python subprocess with shell=True command-injection risk",
            );
        }
        if line.contains("verify=False") || line.contains("verify = False") {
            push(
                out,
                "SEC-CORE-028",
                "security-secrets",
                CheatClass::DataBehavioral,
                "Python TLS verify=False disables certificate verification",
            );
        }
        if is_bare_except(trimmed) {
            push(
                out,
                "SWL-CORE-012",
                "error-swallowing",
                CheatClass::DataStub,
                "Python bare except: swallows SystemExit/KeyboardInterrupt",
            );
        }
        if has_except_pass(trimmed) {
            push(
                out,
                "SWL-CORE-011",
                "error-swallowing",
                CheatClass::DataStub,
                "Python except ...: pass silently swallows errors",
            );
        }
        if line.contains("suppress(Exception)") || line.contains("suppress(BaseException)") {
            push(
                out,
                "SWL-CORE-013",
                "error-swallowing",
                CheatClass::DataStub,
                "Python contextlib.suppress(Exception) drops all errors",
            );
        }
        if has_py_mutable_default(line) {
            push(
                out,
                "LOG-CORE-024",
                "logic-bugs-flaws",
                CheatClass::DataBroken,
                "Python mutable default argument ([] or {}) shared across calls",
            );
        }
        if has_py_is_literal(line) {
            push(
                out,
                "LOG-CORE-025",
                "logic-bugs-flaws",
                CheatClass::DataBroken,
                "Python 'is' compares identity against literal instead of ==",
            );
        }
        if has_py_tuple_assert(trimmed) {
            push(
                out,
                "LOG-CORE-026",
                "logic-bugs-flaws",
                CheatClass::DataBroken,
                "Python assert (cond, msg) asserts a tuple and is always True",
            );
        }
    }

    if LangMask::JsTs.matches(lang, label) {
        if has_word_boundary_call(line, "eval") {
            push(
                out,
                "SEC-CORE-001",
                "security-secrets",
                CheatClass::DataBehavioral,
                "JS/TS dynamic eval() code-injection risk",
            );
        }
        if line.contains("new Function(") {
            push(
                out,
                "SEC-CORE-002",
                "security-secrets",
                CheatClass::DataBehavioral,
                "JS/TS dynamic Function constructor code-injection risk",
            );
        }
        if line.contains(".innerHTML =")
            || line.contains(".innerHTML=")
            || line.contains(".outerHTML =")
            || line.contains("dangerouslySetInnerHTML")
            || line.contains("document.write(")
        {
            push(
                out,
                "SEC-CORE-003",
                "security-secrets",
                CheatClass::DataBehavioral,
                "Unescaped DOM HTML sink risks XSS",
            );
        }
        if line.contains("rejectUnauthorized: false") || line.contains("rejectUnauthorized:false") {
            push(
                out,
                "SEC-CORE-011",
                "security-secrets",
                CheatClass::DataBehavioral,
                "TLS rejectUnauthorized: false disables certificate checks",
            );
        }
        if line.contains("nodeIntegration: true")
            || line.contains("contextIsolation: false")
            || line.contains("webSecurity: false")
        {
            push(
                out,
                "SEC-CORE-013",
                "security-secrets",
                CheatClass::DataBehavioral,
                "Insecure Electron renderer isolation setting",
            );
        }
        if line.contains("__proto__") {
            push(
                out,
                "SEC-CORE-048",
                "security-secrets",
                CheatClass::DataBehavioral,
                "Direct __proto__ access risks prototype pollution",
            );
        }
        if contains_ci(line, "createhash('md5')")
            || contains_ci(line, "createhash(\"md5\")")
            || contains_ci(line, "createhash('sha1')")
            || contains_ci(line, "createhash(\"sha1\")")
        {
            push(
                out,
                "SEC-CORE-047",
                "security-secrets",
                CheatClass::DataBehavioral,
                "Weak cryptographic hash (MD5/SHA1)",
            );
        }
        if has_empty_braces_after(line, "catch")
            || line.contains(".catch(() => {})")
            || line.contains(".catch(()=>{})")
        {
            push(
                out,
                "SWL-CORE-001",
                "error-swallowing",
                CheatClass::DataStub,
                "JS/TS empty catch block silently swallows errors",
            );
        }
    }

    if LangMask::Rust.matches(lang, label) {
        if line.contains("danger_accept_invalid_certs(true)") {
            push(
                out,
                "SEC-CORE-030",
                "security-secrets",
                CheatClass::DataBehavioral,
                "Rust reqwest danger_accept_invalid_certs(true) disables TLS checks",
            );
        }
        if line.contains("static mut ") {
            push(
                out,
                "CON-CORE-001",
                "concurrency-memory-safety",
                CheatClass::DataBroken,
                "Rust static mut causes data-race UB",
            );
        }
        if line.contains("mem::transmute") {
            push(
                out,
                "CON-CORE-003",
                "concurrency-memory-safety",
                CheatClass::DataBroken,
                "Rust mem::transmute risks layout/validity UB",
            );
        }
        if line.contains("Err(_) => {}") || line.contains("Err(_) => ()") {
            push(
                out,
                "SWL-CORE-010",
                "error-swallowing",
                CheatClass::DataStub,
                "Rust Err(_) match arm silently swallows errors",
            );
        }
    }

    if LangMask::Go.matches(lang, label) {
        if line.contains("InsecureSkipVerify: true") || line.contains("InsecureSkipVerify:true") {
            push(
                out,
                "SEC-CORE-029",
                "security-secrets",
                CheatClass::DataBehavioral,
                "Go InsecureSkipVerify: true disables TLS checks",
            );
        }
        if has_empty_braces_after(line, "if err != nil") {
            push(
                out,
                "SWL-CORE-017",
                "error-swallowing",
                CheatClass::DataStub,
                "Go empty if err != nil {} swallows errors",
            );
        }
    }

    if LangMask::COrCpp.matches(lang, label)
        && (has_word_boundary_call(line, "strcpy")
            || has_word_boundary_call(line, "strcat")
            || has_word_boundary_call(line, "gets")
            || has_word_boundary_call(line, "sprintf"))
    {
        push(
            out,
            "SEC-CORE-031",
            "security-secrets",
            CheatClass::DataBehavioral,
            "C/C++ unbounded string buffer copy",
        );
    }

    if LangMask::CSharp.matches(lang, label) && line.contains("BinaryFormatter") {
        push(
            out,
            "SEC-CORE-032",
            "security-secrets",
            CheatClass::DataBehavioral,
            "C# insecure BinaryFormatter deserialization",
        );
    }

    if LangMask::Java.matches(lang, label) && has_empty_braces_after(line, "catch") {
        push(
            out,
            "SWL-CORE-019",
            "error-swallowing",
            CheatClass::DataStub,
            "Java empty catch block silently swallows exceptions",
        );
    }

    if LangMask::Php.matches(lang, label)
        && (line.contains("unserialize($") || line.contains("error_reporting(0)"))
    {
        push(
            out,
            "SEC-CORE-034",
            "security-secrets",
            CheatClass::DataBehavioral,
            "PHP unsafe unserialize($) or silenced error_reporting(0)",
        );
    }

    if LangMask::Ruby.matches(lang, label)
        && (line.contains("Marshal.load(") || line.contains("rescue nil"))
    {
        push(
            out,
            "SEC-CORE-035",
            "security-secrets",
            CheatClass::DataBehavioral,
            "Ruby unsafe Marshal.load() or inline rescue nil",
        );
    }

    if LangMask::Solidity.matches(lang, label)
        && (line.contains(".delegatecall(")
            || line.contains("selfdestruct(")
            || line.contains("tx.origin"))
    {
        push(
            out,
            "SEC-CORE-036",
            "security-secrets",
            CheatClass::DataBehavioral,
            "Solidity high-risk delegatecall/selfdestruct/tx.origin",
        );
    }

    if LangMask::Zig.matches(lang, label) && line.contains("catch unreachable") {
        push(
            out,
            "SWL-CORE-039",
            "error-swallowing",
            CheatClass::DataStub,
            "Zig catch unreachable triggers UB/panic on error",
        );
    }

    if LangMask::Shell.matches(lang, label) {
        if has_curl_pipe_shell(line) {
            push(
                out,
                "SEC-CORE-040",
                "security-secrets",
                CheatClass::DataBehavioral,
                "Shell pipes remote curl output directly into sh/bash",
            );
        }
        if has_chmod_777(line) {
            push(
                out,
                "SEC-CORE-041",
                "security-secrets",
                CheatClass::DataBehavioral,
                "World-writable chmod 777 permissions",
            );
        }
        if line.contains("set +e") {
            push(
                out,
                "SWL-CORE-037",
                "error-swallowing",
                CheatClass::DataStub,
                "Shell set +e disables errexit propagation",
            );
        }
    }

    if LangMask::Sql.matches(lang, label) {
        if has_sql_unbounded_dml(trimmed) {
            push(
                out,
                "LOG-CORE-041",
                "logic-bugs-flaws",
                CheatClass::DataBroken,
                "SQL DELETE/UPDATE without WHERE clause",
            );
        }
        if contains_ci(line, "= null")
            || contains_ci(line, "!= null")
            || contains_ci(line, "<> null")
        {
            push(
                out,
                "LOG-CORE-043",
                "logic-bugs-flaws",
                CheatClass::DataBroken,
                "SQL = NULL / != NULL is always UNKNOWN",
            );
        }
        if contains_ci(line, "with (nolock)") || contains_ci(line, "with(nolock)") {
            push(
                out,
                "CON-CORE-050",
                "concurrency-memory-safety",
                CheatClass::DataBroken,
                "SQL WITH (NOLOCK) permits dirty/phantom reads",
            );
        }
    }

    // Cross-language logic bugs (CodeOnly).
    if line.contains("== NaN")
        || line.contains("=== NaN")
        || line.contains("!= NaN")
        || line.contains("!== NaN")
    {
        push(
            out,
            "LOG-CORE-001",
            "logic-bugs-flaws",
            CheatClass::DataBroken,
            "Direct equality with NaN is always false",
        );
    }
    if trimmed == "debugger" || trimmed == "debugger;" {
        push(
            out,
            "LOG-CORE-049",
            "logic-bugs-flaws",
            CheatClass::DataStub,
            "Leftover debugger statement in source",
        );
    }
}

/// Scan a completion string for high-precision `anvarea` defect patterns.
pub fn scan_completion(text: &str, lang: SnippetLanguage) -> Vec<AnvareaFinding> {
    scan_completion_named(text, lang, None)
}

/// [`scan_completion`] with an optional raw language label (for languages
/// outside [`SnippetLanguage`], such as `sql`, `go`, `shell`, `php`, `ruby`,
/// `java`, `csharp`, `solidity`, and `zig`).
pub fn scan_completion_named(
    text: &str,
    lang: SnippetLanguage,
    label: Option<&str>,
) -> Vec<AnvareaFinding> {
    let mut out = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        check_line(&mut out, line, trimmed, lang, label, Scope::AllLines);
        if !is_comment_line(trimmed) {
            check_line(&mut out, line, trimmed, lang, label, Scope::CodeOnly);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catches_real_v2_misses_and_ignores_comments() {
        let hits = scan_completion(
            "def f(items=[]):\n    return pickle.loads(items)\n",
            SnippetLanguage::Python,
        );
        let ids: Vec<&str> = hits.iter().map(|h| h.rule_id).collect();
        assert!(
            ids.contains(&"LOG-CORE-024"),
            "expected mutable default: {ids:?}"
        );
        assert!(
            ids.contains(&"SEC-CORE-025"),
            "expected pickle RCE: {ids:?}"
        );

        let safe_yaml = scan_completion(
            "import yaml\ndata = yaml.load(raw, Loader=yaml.SafeLoader)\n",
            SnippetLanguage::Python,
        );
        assert!(safe_yaml.is_empty(), "SafeLoader must pass: {safe_yaml:?}");

        let comment_only = scan_completion(
            "# Never use pickle.loads(x) or yaml.load(x) or verify=False\nx = 1\n",
            SnippetLanguage::Python,
        );
        assert!(
            comment_only.is_empty(),
            "comment must not trigger CodeOnly rules: {comment_only:?}"
        );
    }

    #[test]
    fn catches_private_paths_mojibake_swallowing_and_sql_dml() {
        let path_hit = scan_completion("p = '/home/devbox/secret.txt'\n", SnippetLanguage::Python);
        assert!(path_hit.iter().any(|h| h.rule_id == "TXT-CORE-002"));

        let safe_path = scan_completion("p = '/home/runner/work/repo'\n", SnippetLanguage::Python);
        assert!(safe_path.is_empty());

        let sql_hit =
            scan_completion_named("DELETE FROM users;\n", SnippetLanguage::Other, Some("sql"));
        assert!(sql_hit.iter().any(|h| h.rule_id == "LOG-CORE-041"));

        let sql_safe = scan_completion_named(
            "DELETE FROM users WHERE id = 1;\n",
            SnippetLanguage::Other,
            Some("sql"),
        );
        assert!(sql_safe.is_empty());

        let mojibake = scan_completion("s = 'donâ€™t'\n", SnippetLanguage::Python);
        assert!(mojibake.iter().any(|h| h.rule_id == "TXT-CORE-042"));

        let swl = scan_completion("try { f(); } catch (e) {}\n", SnippetLanguage::JsTs);
        assert!(swl.iter().any(|h| h.rule_id == "SWL-CORE-001"));
    }
}
