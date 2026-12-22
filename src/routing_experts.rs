//! Per-request expert selection for a layered module store
//! ([`crate::modules`]): which plug-in expert serves a prompt.
//!
//! Experts are trained in isolation (`nim_distill_low_memory
//! --train-expert`), so the box router never learned to choose *between*
//! experts. Something outside the weights has to pick one per request. This
//! module is that something:
//!
//! 1. **An explicit domain wins.** `coding/rust`, `cybersecurity/web_security`
//!    (or a comma list) composes exactly those experts, or fails naming the
//!    experts the store holds.
//! 2. **Otherwise a deterministic classifier** ([`classify`]) scores all 41
//!    contract domains from code fences, file names and extensions, shebangs,
//!    language keywords and security-field vocabulary, and reports a
//!    confidence and a top-k.
//! 3. **Below the threshold the base serves alone**, and the selection says
//!    so ([`SelectionMode::BaseOnly`]).
//!
//! [`ModuleServing::compose`] then builds base + the chosen expert(s) in the
//! minimal layout ([`LayoutPolicy::Minimal`]): only the chosen experts are
//! resident and cost compute.
//!
//! # What "base-only" means
//!
//! A MoSME site's feed-forward *is* its experts (it feeds a residual add), and
//! a composition needs at least one box. The base-only composition therefore
//! builds the base with one placeholder box whose micro-expert weights and
//! biases are all exactly zero: every MoSME site adds exactly `0` to the
//! residual stream, so the output is the base's alone. No expert was trained
//! against that path, so its quality is whatever the base gives on its own;
//! the selection records it rather than hiding it. Certified at tolerance 0
//! ([`certificate_checks`]).
//!
//! # Provenance
//!
//! [`ServedBy`] records the store (`manifest.json` sha256 and base digest),
//! each served expert's digest and contract domain, and the selection with
//! its confidence. [`ModuleServing::open`] refuses a store whose
//! `manifest.json` is not the merge of its parts, and every tensor file is
//! checked against its recorded sha256 when it is read, so the manifest
//! digest names the bytes that served.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use anyhow::{ensure, Context, Result};
use burn::module::{ModuleMapper, Param};
use burn::tensor::{backend::Backend, Tensor, TensorData};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::expert_index::{CYBERSECURITY_BOX, DEPS_BOX};
use crate::modules::{
    contract_modules, deps_modules, ComposeRequest, LayoutPolicy, Manifest, ModuleId, ModuleStore,
    MANIFEST_FILE,
};
use crate::student::{GeometricStudent, StudentConfig};

/// Default auto-routing confidence threshold. Below it the base serves alone.
pub const DEFAULT_THRESHOLD: f64 = 0.55;
/// Schema tag of [`ServedBy`].
pub const SERVED_SCHEMA: &str = "nina-modules-served/1";
/// How many ranked domains a classification reports.
pub const TOP_K: usize = 5;
/// The placeholder box of the base-only composition (`field:base-only`).
pub const BASE_ONLY_BOX: &str = "base-only";

/// A security-field score at or above this marks the request as a security
/// task: the language is then the medium, not the expert.
const SECURITY_INTENT: f64 = 3.0;
/// A dependency-ecosystem score at or above this routes a non-security request
/// to the `deps/*` box instead of `coding/*`.
const DEPS_INTENT: f64 = 3.0;
/// Weight of a fenced code block's info string (` ```rust `).
const FENCE_WEIGHT: f64 = 6.0;
/// Weight of a shebang interpreter.
const SHEBANG_WEIGHT: f64 = 6.0;
/// Weight of a file name mentioned in the prompt text.
const FILE_IN_TEXT_WEIGHT: f64 = 4.0;
/// Weight of a file name handed in as a hint (`--domain-file`).
const FILE_HINT_WEIGHT: f64 = 6.0;
/// Extra weight every CTF field gets once the prompt is in a CTF setting.
const CTF_BONUS: f64 = 2.0;
/// At most this many evidence strings are reported.
const MAX_SIGNALS: usize = 12;

// ------------------------------------------------------------- vocabulary --

/// How a rule matches.
#[derive(Clone, Copy)]
enum Mode {
    /// Case-sensitive substring of the raw prompt (syntax markers).
    Code,
    /// Lowercase word or phrase with word boundaries on both sides.
    Word,
}

/// One scoring rule: the domain it supports, a marker, its weight and how it
/// matches. Each rule counts at most once per prompt, so repetition does not
/// inflate a score.
struct Rule(&'static str, &'static str, f64, Mode);

use Mode::{Code, Word};

/// Language syntax markers and names. Unique markers weigh more than shared
/// ones (`->` is Rust, C, PHP and Haskell, so it is not listed at all).
const LANGUAGE_RULES: &[Rule] = &[
    // Rust
    Rule("coding/rust", "rust", 3.0, Word),
    Rule("coding/rust", "cargo", 2.0, Word),
    Rule("coding/rust", "borrow checker", 3.0, Word),
    Rule("coding/rust", "crate", 1.0, Word),
    Rule("coding/rust", "fn main()", 3.0, Code),
    Rule("coding/rust", "let mut ", 3.0, Code),
    Rule("coding/rust", "impl ", 1.5, Code),
    Rule("coding/rust", "&mut self", 3.0, Code),
    Rule("coding/rust", "&self", 2.0, Code),
    Rule("coding/rust", "#[derive(", 3.0, Code),
    Rule("coding/rust", "println!(", 3.0, Code),
    Rule("coding/rust", "use std::", 3.0, Code),
    Rule("coding/rust", "Result<", 1.0, Code),
    Rule("coding/rust", "Option<", 1.0, Code),
    Rule("coding/rust", ".unwrap()", 2.0, Code),
    Rule("coding/rust", "pub fn ", 2.0, Code),
    Rule("coding/rust", "lifetime", 1.0, Word),
    Rule("coding/rust", "tokio", 2.0, Word),
    Rule("coding/rust", "serde", 2.0, Word),
    // Python
    Rule("coding/python", "python", 3.0, Word),
    Rule("coding/python", "def ", 1.0, Code),
    Rule("coding/python", "self.", 0.5, Code),
    Rule("coding/python", "elif ", 3.0, Code),
    Rule("coding/python", "__init__", 3.0, Code),
    Rule("coding/python", "__name__", 3.0, Code),
    Rule("coding/python", "import numpy", 3.0, Code),
    Rule("coding/python", "pip install", 3.0, Code),
    Rule("coding/python", "pandas", 2.0, Word),
    Rule("coding/python", "django", 2.0, Word),
    Rule("coding/python", "flask", 2.0, Word),
    Rule("coding/python", "pytest", 2.0, Word),
    Rule("coding/python", "list comprehension", 2.0, Word),
    Rule("coding/python", "dataclass", 1.5, Word),
    Rule("coding/python", "):\n", 1.0, Code),
    Rule("coding/python", "print(f\"", 2.0, Code),
    // C
    Rule("coding/c", "#include <stdio.h>", 3.0, Code),
    Rule("coding/c", "#include <stdlib.h>", 3.0, Code),
    Rule("coding/c", "#include <string.h>", 2.0, Code),
    Rule("coding/c", "malloc(", 2.0, Code),
    Rule("coding/c", "printf(", 1.5, Code),
    Rule("coding/c", "int main(", 1.5, Code),
    Rule("coding/c", "char *", 1.0, Code),
    Rule("coding/c", "free(", 1.0, Code),
    Rule("coding/c", "sizeof(", 1.0, Code),
    Rule("coding/c", "in c", 2.0, Word),
    Rule("coding/c", "c program", 3.0, Word),
    Rule("coding/c", "c function", 2.0, Word),
    Rule("coding/c", "c code", 2.0, Word),
    Rule("coding/c", "gcc", 1.5, Word),
    Rule("coding/c", "pointer arithmetic", 2.0, Word),
    Rule("coding/c", "c99", 3.0, Word),
    Rule("coding/c", "c11", 3.0, Word),
    // C++
    Rule("coding/cpp", "c++", 3.0, Word),
    Rule("coding/cpp", "cpp", 3.0, Word),
    Rule("coding/cpp", "#include <iostream>", 3.0, Code),
    Rule("coding/cpp", "#include <vector>", 3.0, Code),
    Rule("coding/cpp", "std::", 2.0, Code),
    Rule("coding/cpp", "cout", 2.0, Word),
    Rule("coding/cpp", "template<", 2.5, Code),
    Rule("coding/cpp", "template <", 2.5, Code),
    Rule("coding/cpp", "nullptr", 2.5, Code),
    Rule("coding/cpp", "unique_ptr", 3.0, Code),
    Rule("coding/cpp", "shared_ptr", 3.0, Code),
    Rule("coding/cpp", "raii", 2.0, Word),
    Rule("coding/cpp", "stl", 2.0, Word),
    Rule("coding/cpp", "public:", 1.5, Code),
    Rule("coding/cpp", "constexpr", 2.5, Code),
    // JavaScript / TypeScript
    Rule("coding/js_ts", "javascript", 3.0, Word),
    Rule("coding/js_ts", "typescript", 3.0, Word),
    Rule("coding/js_ts", "node.js", 3.0, Word),
    Rule("coding/js_ts", "nodejs", 3.0, Word),
    Rule("coding/js_ts", "npm", 2.0, Word),
    Rule("coding/js_ts", "react", 2.0, Word),
    Rule("coding/js_ts", "console.log(", 3.0, Code),
    Rule("coding/js_ts", "=> {", 1.5, Code),
    Rule("coding/js_ts", "require(", 1.0, Code),
    Rule("coding/js_ts", "export default", 2.5, Code),
    Rule("coding/js_ts", "const ", 0.5, Code),
    Rule("coding/js_ts", "let ", 0.5, Code),
    Rule("coding/js_ts", "async function", 2.5, Code),
    Rule("coding/js_ts", "document.querySelector", 3.0, Code),
    Rule("coding/js_ts", "promise", 1.0, Word),
    Rule("coding/js_ts", ": string", 1.0, Code),
    Rule("coding/js_ts", "interface ", 0.5, Code),
    Rule("coding/js_ts", "===", 2.0, Code),
    // HTML / CSS
    Rule("coding/web", "html", 3.0, Word),
    Rule("coding/web", "css", 3.0, Word),
    Rule("coding/web", "flexbox", 3.0, Word),
    Rule("coding/web", "stylesheet", 2.0, Word),
    Rule("coding/web", "<div", 2.0, Code),
    Rule("coding/web", "<html", 3.0, Code),
    Rule("coding/web", "<!DOCTYPE", 3.0, Code),
    Rule("coding/web", "class=\"", 1.5, Code),
    Rule("coding/web", "display: flex", 3.0, Code),
    Rule("coding/web", "margin:", 2.0, Code),
    Rule("coding/web", "padding:", 2.0, Code),
    Rule("coding/web", "media query", 2.0, Word),
    Rule("coding/web", "grid layout", 2.0, Word),
    // Go
    Rule("coding/go", "golang", 3.0, Word),
    Rule("coding/go", "goroutine", 3.0, Word),
    Rule("coding/go", "package main", 3.0, Code),
    Rule("coding/go", "fmt.", 2.5, Code),
    Rule("coding/go", ":= ", 1.5, Code),
    Rule("coding/go", "func ", 1.0, Code),
    Rule("coding/go", "err != nil", 3.0, Code),
    Rule("coding/go", "chan ", 1.5, Code),
    Rule("coding/go", "in go", 2.0, Word),
    Rule("coding/go", "go module", 2.0, Word),
    // Java
    Rule("coding/java", "java", 3.0, Word),
    Rule("coding/java", "jvm", 2.0, Word),
    Rule("coding/java", "spring boot", 3.0, Word),
    Rule("coding/java", "maven", 2.0, Word),
    Rule("coding/java", "public static void main", 3.0, Code),
    Rule("coding/java", "System.out.println", 3.0, Code),
    Rule("coding/java", "import java.", 3.0, Code),
    Rule("coding/java", "@Override", 2.0, Code),
    Rule("coding/java", "ArrayList<", 2.0, Code),
    Rule("coding/java", "public class ", 1.0, Code),
    // C#
    Rule("coding/csharp", "c#", 3.0, Word),
    Rule("coding/csharp", "csharp", 3.0, Word),
    Rule("coding/csharp", ".net", 2.5, Word),
    Rule("coding/csharp", "dotnet", 3.0, Word),
    Rule("coding/csharp", "asp.net", 3.0, Word),
    Rule("coding/csharp", "linq", 2.5, Word),
    Rule("coding/csharp", "using System", 3.0, Code),
    Rule("coding/csharp", "Console.WriteLine", 3.0, Code),
    Rule("coding/csharp", "namespace ", 1.0, Code),
    Rule("coding/csharp", "async Task", 3.0, Code),
    Rule("coding/csharp", "{ get; set; }", 3.0, Code),
    // PHP
    Rule("coding/php", "php", 3.0, Word),
    Rule("coding/php", "laravel", 3.0, Word),
    Rule("coding/php", "wordpress", 2.0, Word),
    Rule("coding/php", "<?php", 4.0, Code),
    Rule("coding/php", "$this->", 3.0, Code),
    Rule("coding/php", "echo $", 2.0, Code),
    Rule("coding/php", "$_GET", 2.0, Code),
    Rule("coding/php", "$_POST", 2.0, Code),
    // Ruby
    Rule("coding/ruby", "ruby", 3.0, Word),
    Rule("coding/ruby", "rails", 3.0, Word),
    Rule("coding/ruby", "rubygems", 3.0, Word),
    Rule("coding/ruby", "puts ", 2.0, Code),
    Rule("coding/ruby", ".each do |", 3.0, Code),
    Rule("coding/ruby", "do |", 1.5, Code),
    Rule("coding/ruby", "attr_accessor", 3.0, Code),
    Rule("coding/ruby", "require '", 1.5, Code),
    Rule("coding/ruby", "\nend", 0.5, Code),
    // Swift
    Rule("coding/swift", "swift", 3.0, Word),
    Rule("coding/swift", "swiftui", 3.0, Word),
    Rule("coding/swift", "ios", 1.5, Word),
    Rule("coding/swift", "xcode", 2.0, Word),
    Rule("coding/swift", "import UIKit", 3.0, Code),
    Rule("coding/swift", "import SwiftUI", 3.0, Code),
    Rule("coding/swift", "guard let", 3.0, Code),
    Rule("coding/swift", "if let ", 1.0, Code),
    Rule("coding/swift", "@State", 2.5, Code),
    // Kotlin
    Rule("coding/kotlin", "kotlin", 3.0, Word),
    Rule("coding/kotlin", "android", 1.5, Word),
    Rule("coding/kotlin", "jetpack compose", 3.0, Word),
    Rule("coding/kotlin", "fun main", 3.0, Code),
    Rule("coding/kotlin", "fun ", 1.0, Code),
    Rule("coding/kotlin", "val ", 0.5, Code),
    Rule("coding/kotlin", "data class", 3.0, Code),
    Rule("coding/kotlin", "suspend fun", 3.0, Code),
    // SQL
    Rule("coding/sql", "sql", 3.0, Word),
    Rule("coding/sql", "postgres", 2.0, Word),
    Rule("coding/sql", "postgresql", 2.0, Word),
    Rule("coding/sql", "sqlite", 2.0, Word),
    Rule("coding/sql", "mysql", 2.0, Word),
    Rule("coding/sql", "query", 0.5, Word),
    Rule("coding/sql", "SELECT ", 2.0, Code),
    Rule("coding/sql", " FROM ", 1.0, Code),
    Rule("coding/sql", " WHERE ", 1.0, Code),
    Rule("coding/sql", "INSERT INTO", 3.0, Code),
    Rule("coding/sql", "CREATE TABLE", 3.0, Code),
    Rule("coding/sql", "GROUP BY", 3.0, Code),
    Rule("coding/sql", "JOIN ", 1.5, Code),
    Rule("coding/sql", "join", 0.5, Word),
    Rule("coding/sql", "index on", 1.0, Word),
    // Dart
    Rule("coding/dart", "dart", 3.0, Word),
    Rule("coding/dart", "flutter", 3.0, Word),
    Rule("coding/dart", "import 'package:", 3.0, Code),
    Rule("coding/dart", "Widget build", 3.0, Code),
    Rule("coding/dart", "StatelessWidget", 3.0, Code),
    Rule("coding/dart", "StatefulWidget", 3.0, Code),
    Rule("coding/dart", "void main()", 1.0, Code),
    // Scala
    Rule("coding/scala", "scala", 3.0, Word),
    Rule("coding/scala", "akka", 2.5, Word),
    Rule("coding/scala", "sbt", 2.5, Word),
    Rule("coding/scala", "case class", 3.0, Code),
    Rule("coding/scala", "extends App", 3.0, Code),
    Rule("coding/scala", ": Unit", 2.5, Code),
    Rule("coding/scala", "implicit ", 2.0, Code),
    Rule("coding/scala", "object ", 0.5, Code),
    // Shell
    Rule("coding/shell", "bash", 3.0, Word),
    Rule("coding/shell", "shell script", 3.0, Word),
    Rule("coding/shell", "shell", 1.0, Word),
    Rule("coding/shell", "cron", 1.5, Word),
    Rule("coding/shell", "grep", 1.5, Word),
    Rule("coding/shell", "awk", 1.5, Word),
    Rule("coding/shell", "sed", 1.5, Word),
    Rule("coding/shell", "xargs", 2.0, Word),
    Rule("coding/shell", "echo \"$", 2.0, Code),
    Rule("coding/shell", "$(", 1.0, Code),
    Rule("coding/shell", "; then", 2.5, Code),
    Rule("coding/shell", "\nfi", 2.5, Code),
    Rule("coding/shell", "for f in", 2.0, Code),
    Rule("coding/shell", "set -euo pipefail", 3.0, Code),
    // PowerShell
    Rule("coding/powershell", "powershell", 3.0, Word),
    Rule("coding/powershell", "pwsh", 3.0, Word),
    Rule("coding/powershell", "cmdlet", 3.0, Word),
    Rule("coding/powershell", "Get-ChildItem", 3.0, Code),
    Rule("coding/powershell", "Write-Host", 3.0, Code),
    Rule("coding/powershell", "Get-Process", 3.0, Code),
    Rule("coding/powershell", "-ErrorAction", 3.0, Code),
    Rule("coding/powershell", "$PSVersionTable", 3.0, Code),
    Rule("coding/powershell", "ForEach-Object", 3.0, Code),
    // x86-64 assembly
    Rule("coding/assembly_x86_64", "assembly", 3.0, Word),
    Rule("coding/assembly_x86_64", "nasm", 3.0, Word),
    Rule("coding/assembly_x86_64", "x86-64", 2.5, Word),
    Rule("coding/assembly_x86_64", "x86_64", 2.5, Word),
    Rule("coding/assembly_x86_64", "register", 1.0, Word),
    Rule("coding/assembly_x86_64", "rax", 2.0, Word),
    Rule("coding/assembly_x86_64", "rsp", 1.5, Word),
    Rule("coding/assembly_x86_64", "rdi", 1.5, Word),
    Rule("coding/assembly_x86_64", "mov ", 1.5, Code),
    Rule("coding/assembly_x86_64", "syscall", 1.5, Word),
    Rule("coding/assembly_x86_64", "section .text", 3.0, Code),
    Rule("coding/assembly_x86_64", "global _start", 3.0, Code),
    // Solidity
    Rule("coding/solidity", "solidity", 3.0, Word),
    Rule("coding/solidity", "smart contract", 3.0, Word),
    Rule("coding/solidity", "ethereum", 2.0, Word),
    Rule("coding/solidity", "erc20", 3.0, Word),
    Rule("coding/solidity", "erc-20", 3.0, Word),
    Rule("coding/solidity", "pragma solidity", 4.0, Code),
    Rule("coding/solidity", "msg.sender", 3.0, Code),
    Rule("coding/solidity", "mapping(", 2.5, Code),
    Rule("coding/solidity", "uint256", 3.0, Code),
    // Lua
    Rule("coding/lua", "lua", 3.0, Word),
    Rule("coding/lua", "neovim", 2.0, Word),
    Rule("coding/lua", "love2d", 3.0, Word),
    Rule("coding/lua", "roblox", 2.0, Word),
    Rule("coding/lua", "local function", 3.0, Code),
    Rule("coding/lua", "ipairs(", 3.0, Code),
    Rule("coding/lua", "pairs(", 2.0, Code),
    Rule("coding/lua", " then\n", 0.5, Code),
    Rule("coding/lua", "~=", 1.5, Code),
    // R
    Rule("coding/r", "in r", 2.5, Word),
    Rule("coding/r", "r script", 3.0, Word),
    Rule("coding/r", "rstudio", 3.0, Word),
    Rule("coding/r", "tidyverse", 3.0, Word),
    Rule("coding/r", "dplyr", 3.0, Word),
    Rule("coding/r", "ggplot2", 3.0, Word),
    Rule("coding/r", "cran", 2.0, Word),
    Rule("coding/r", "data frame", 1.0, Word),
    Rule("coding/r", " <- ", 2.0, Code),
    Rule("coding/r", "library(", 2.0, Code),
    Rule("coding/r", "ggplot(", 3.0, Code),
    Rule("coding/r", "data.frame(", 3.0, Code),
    Rule("coding/r", "%>%", 3.0, Code),
    // Haskell
    Rule("coding/haskell", "haskell", 3.0, Word),
    Rule("coding/haskell", "ghc", 2.5, Word),
    Rule("coding/haskell", "monad", 2.0, Word),
    Rule("coding/haskell", "typeclass", 2.5, Word),
    Rule("coding/haskell", "cabal", 2.5, Word),
    Rule("coding/haskell", " :: ", 1.5, Code),
    Rule("coding/haskell", "main = do", 3.0, Code),
    Rule("coding/haskell", "import Data.", 3.0, Code),
    Rule("coding/haskell", "fmap", 2.0, Word),
    Rule("coding/haskell", "where\n", 0.5, Code),
];

/// Security-field vocabulary: topic words and phrases, weighted by how much
/// they say about the task rather than the medium.
const SECURITY_RULES: &[Rule] = &[
    // Secure code review
    Rule("cybersecurity/secure_code_review", "code review", 3.0, Word),
    Rule(
        "cybersecurity/secure_code_review",
        "security review",
        3.0,
        Word,
    ),
    Rule("cybersecurity/secure_code_review", "review this", 1.5, Word),
    Rule("cybersecurity/secure_code_review", "audit this", 2.0, Word),
    Rule("cybersecurity/secure_code_review", "vulnerable", 2.0, Word),
    Rule("cybersecurity/secure_code_review", "insecure", 2.0, Word),
    Rule(
        "cybersecurity/secure_code_review",
        "security bug",
        2.5,
        Word,
    ),
    Rule(
        "cybersecurity/secure_code_review",
        "security issues",
        2.5,
        Word,
    ),
    Rule(
        "cybersecurity/secure_code_review",
        "input validation",
        2.0,
        Word,
    ),
    Rule("cybersecurity/secure_code_review", "taint", 2.0, Word),
    Rule("cybersecurity/secure_code_review", "sast", 3.0, Word),
    Rule("cybersecurity/secure_code_review", "unsafe use", 2.0, Word),
    // Hardening
    Rule("cybersecurity/hardening", "harden", 3.0, Word),
    Rule("cybersecurity/hardening", "hardening", 3.0, Word),
    Rule("cybersecurity/hardening", "cis benchmark", 3.0, Word),
    Rule("cybersecurity/hardening", "sshd_config", 3.0, Word),
    Rule("cybersecurity/hardening", "root login", 2.5, Word),
    Rule("cybersecurity/hardening", "selinux", 3.0, Word),
    Rule("cybersecurity/hardening", "apparmor", 3.0, Word),
    Rule("cybersecurity/hardening", "least privilege", 2.0, Word),
    Rule("cybersecurity/hardening", "attack surface", 2.0, Word),
    Rule("cybersecurity/hardening", "sysctl", 2.5, Word),
    Rule("cybersecurity/hardening", "secure configuration", 3.0, Word),
    Rule("cybersecurity/hardening", "lock down", 2.5, Word),
    Rule("cybersecurity/hardening", "fail2ban", 3.0, Word),
    Rule("cybersecurity/hardening", "seccomp", 3.0, Word),
    Rule("cybersecurity/hardening", "drop capabilities", 3.0, Word),
    Rule("cybersecurity/hardening", "no_new_privileges", 3.0, Word),
    Rule("cybersecurity/hardening", "systemd", 1.5, Word),
    Rule("cybersecurity/hardening", "baseline", 1.0, Word),
    // Vulnerability triage
    Rule("cybersecurity/vulnerability_triage", "cve", 3.0, Word),
    Rule("cybersecurity/vulnerability_triage", "cvss", 3.0, Word),
    Rule("cybersecurity/vulnerability_triage", "triage", 2.5, Word),
    Rule("cybersecurity/vulnerability_triage", "advisory", 2.5, Word),
    Rule("cybersecurity/vulnerability_triage", "nvd", 3.0, Word),
    Rule("cybersecurity/vulnerability_triage", "epss", 3.0, Word),
    Rule(
        "cybersecurity/vulnerability_triage",
        "affected versions",
        3.0,
        Word,
    ),
    Rule(
        "cybersecurity/vulnerability_triage",
        "patch first",
        2.5,
        Word,
    ),
    Rule(
        "cybersecurity/vulnerability_triage",
        "prioritize",
        1.5,
        Word,
    ),
    Rule("cybersecurity/vulnerability_triage", "severity", 1.5, Word),
    Rule(
        "cybersecurity/vulnerability_triage",
        "scanner report",
        2.5,
        Word,
    ),
    // Malware analysis
    Rule("cybersecurity/malware_analysis", "malware", 3.0, Word),
    Rule("cybersecurity/malware_analysis", "ransomware", 3.0, Word),
    Rule("cybersecurity/malware_analysis", "trojan", 3.0, Word),
    Rule("cybersecurity/malware_analysis", "dropper", 3.0, Word),
    Rule(
        "cybersecurity/malware_analysis",
        "suspicious sample",
        3.0,
        Word,
    ),
    Rule("cybersecurity/malware_analysis", "sample", 1.0, Word),
    Rule("cybersecurity/malware_analysis", "packer", 2.0, Word),
    Rule("cybersecurity/malware_analysis", "beacon", 2.0, Word),
    Rule(
        "cybersecurity/malware_analysis",
        "indicators of compromise",
        2.0,
        Word,
    ),
    Rule("cybersecurity/malware_analysis", "iocs", 2.0, Word),
    Rule("cybersecurity/malware_analysis", "detonate", 3.0, Word),
    Rule("cybersecurity/malware_analysis", "persistence", 1.5, Word),
    Rule("cybersecurity/malware_analysis", "obfuscated", 1.5, Word),
    // Reverse engineering
    Rule(
        "cybersecurity/reverse_engineering",
        "reverse engineer",
        3.0,
        Word,
    ),
    Rule(
        "cybersecurity/reverse_engineering",
        "reverse engineering",
        3.0,
        Word,
    ),
    Rule(
        "cybersecurity/reverse_engineering",
        "disassembly",
        3.0,
        Word,
    ),
    Rule(
        "cybersecurity/reverse_engineering",
        "disassemble",
        3.0,
        Word,
    ),
    Rule("cybersecurity/reverse_engineering", "decompile", 3.0, Word),
    Rule("cybersecurity/reverse_engineering", "decompiled", 3.0, Word),
    Rule("cybersecurity/reverse_engineering", "ghidra", 3.0, Word),
    Rule("cybersecurity/reverse_engineering", "ida pro", 3.0, Word),
    Rule("cybersecurity/reverse_engineering", "radare2", 3.0, Word),
    Rule(
        "cybersecurity/reverse_engineering",
        "binary ninja",
        3.0,
        Word,
    ),
    Rule(
        "cybersecurity/reverse_engineering",
        "stripped binary",
        3.0,
        Word,
    ),
    Rule("cybersecurity/reverse_engineering", "firmware", 1.5, Word),
    Rule(
        "cybersecurity/reverse_engineering",
        "calling convention",
        1.5,
        Word,
    ),
    // Web security
    Rule("cybersecurity/web_security", "xss", 3.0, Word),
    Rule(
        "cybersecurity/web_security",
        "cross-site scripting",
        3.0,
        Word,
    ),
    Rule("cybersecurity/web_security", "csrf", 3.0, Word),
    Rule("cybersecurity/web_security", "sql injection", 3.0, Word),
    Rule("cybersecurity/web_security", "ssrf", 3.0, Word),
    Rule(
        "cybersecurity/web_security",
        "server-side request forgery",
        3.0,
        Word,
    ),
    Rule("cybersecurity/web_security", "owasp", 3.0, Word),
    Rule(
        "cybersecurity/web_security",
        "content security policy",
        3.0,
        Word,
    ),
    Rule("cybersecurity/web_security", "cors", 2.5, Word),
    Rule("cybersecurity/web_security", "session cookie", 2.5, Word),
    Rule("cybersecurity/web_security", "httponly", 3.0, Word),
    Rule("cybersecurity/web_security", "idor", 3.0, Word),
    Rule("cybersecurity/web_security", "jwt", 2.0, Word),
    Rule("cybersecurity/web_security", "web application", 1.5, Word),
    Rule(
        "cybersecurity/web_security",
        "authentication bypass",
        2.0,
        Word,
    ),
    // Network security
    Rule("cybersecurity/network_security", "firewall", 2.5, Word),
    Rule("cybersecurity/network_security", "iptables", 3.0, Word),
    Rule("cybersecurity/network_security", "nftables", 3.0, Word),
    Rule("cybersecurity/network_security", "nmap", 2.5, Word),
    Rule("cybersecurity/network_security", "port scan", 2.0, Word),
    Rule("cybersecurity/network_security", "wireshark", 2.0, Word),
    Rule("cybersecurity/network_security", "vlan", 3.0, Word),
    Rule("cybersecurity/network_security", "vpn", 2.5, Word),
    Rule(
        "cybersecurity/network_security",
        "network segmentation",
        3.0,
        Word,
    ),
    Rule("cybersecurity/network_security", "arp spoofing", 3.0, Word),
    Rule(
        "cybersecurity/network_security",
        "intrusion detection",
        2.0,
        Word,
    ),
    Rule("cybersecurity/network_security", "tls", 1.5, Word),
    Rule("cybersecurity/network_security", "dns", 1.0, Word),
    Rule(
        "cybersecurity/network_security",
        "network traffic",
        2.0,
        Word,
    ),
    Rule("cybersecurity/network_security", "open ports", 2.5, Word),
    // Cloud and IaC security
    Rule("cybersecurity/cloud_iac_security", "terraform", 3.0, Word),
    Rule(
        "cybersecurity/cloud_iac_security",
        "cloudformation",
        3.0,
        Word,
    ),
    Rule("cybersecurity/cloud_iac_security", "kubernetes", 3.0, Word),
    Rule("cybersecurity/cloud_iac_security", "k8s", 3.0, Word),
    Rule("cybersecurity/cloud_iac_security", "helm", 2.0, Word),
    Rule("cybersecurity/cloud_iac_security", "s3 bucket", 3.0, Word),
    Rule("cybersecurity/cloud_iac_security", "iam", 2.5, Word),
    Rule("cybersecurity/cloud_iac_security", "aws", 2.0, Word),
    Rule("cybersecurity/cloud_iac_security", "azure", 2.0, Word),
    Rule("cybersecurity/cloud_iac_security", "gcp", 2.0, Word),
    Rule(
        "cybersecurity/cloud_iac_security",
        "security group",
        2.5,
        Word,
    ),
    Rule("cybersecurity/cloud_iac_security", "dockerfile", 2.5, Word),
    Rule(
        "cybersecurity/cloud_iac_security",
        "container image",
        2.5,
        Word,
    ),
    Rule(
        "cybersecurity/cloud_iac_security",
        "infrastructure as code",
        3.0,
        Word,
    ),
    // Incident response and forensics
    Rule(
        "cybersecurity/incident_response_forensics",
        "incident response",
        3.0,
        Word,
    ),
    Rule(
        "cybersecurity/incident_response_forensics",
        "incident",
        1.5,
        Word,
    ),
    Rule(
        "cybersecurity/incident_response_forensics",
        "forensic",
        3.0,
        Word,
    ),
    Rule(
        "cybersecurity/incident_response_forensics",
        "forensics",
        3.0,
        Word,
    ),
    Rule(
        "cybersecurity/incident_response_forensics",
        "dfir",
        3.0,
        Word,
    ),
    Rule(
        "cybersecurity/incident_response_forensics",
        "timeline",
        2.0,
        Word,
    ),
    Rule(
        "cybersecurity/incident_response_forensics",
        "event logs",
        2.0,
        Word,
    ),
    Rule(
        "cybersecurity/incident_response_forensics",
        "evtx",
        3.0,
        Word,
    ),
    Rule(
        "cybersecurity/incident_response_forensics",
        "memory dump",
        2.0,
        Word,
    ),
    Rule(
        "cybersecurity/incident_response_forensics",
        "volatility",
        2.5,
        Word,
    ),
    Rule(
        "cybersecurity/incident_response_forensics",
        "containment",
        2.5,
        Word,
    ),
    Rule(
        "cybersecurity/incident_response_forensics",
        "chain of custody",
        3.0,
        Word,
    ),
    Rule(
        "cybersecurity/incident_response_forensics",
        "lateral movement",
        2.0,
        Word,
    ),
    Rule(
        "cybersecurity/incident_response_forensics",
        "compromised",
        2.0,
        Word,
    ),
    Rule(
        "cybersecurity/incident_response_forensics",
        "breach",
        2.0,
        Word,
    ),
    // Cryptography misuse
    Rule("cybersecurity/cryptography_misuse", "ecb", 3.0, Word),
    Rule(
        "cybersecurity/cryptography_misuse",
        "nonce reuse",
        3.0,
        Word,
    ),
    Rule(
        "cybersecurity/cryptography_misuse",
        "reused nonce",
        3.0,
        Word,
    ),
    Rule("cybersecurity/cryptography_misuse", "static iv", 3.0, Word),
    Rule(
        "cybersecurity/cryptography_misuse",
        "hardcoded key",
        3.0,
        Word,
    ),
    Rule(
        "cybersecurity/cryptography_misuse",
        "hard-coded key",
        3.0,
        Word,
    ),
    Rule("cybersecurity/cryptography_misuse", "md5", 2.0, Word),
    Rule("cybersecurity/cryptography_misuse", "sha1", 2.0, Word),
    Rule(
        "cybersecurity/cryptography_misuse",
        "weak cipher",
        3.0,
        Word,
    ),
    Rule(
        "cybersecurity/cryptography_misuse",
        "padding oracle",
        2.5,
        Word,
    ),
    Rule(
        "cybersecurity/cryptography_misuse",
        "key derivation",
        2.5,
        Word,
    ),
    Rule("cybersecurity/cryptography_misuse", "pbkdf2", 3.0, Word),
    Rule("cybersecurity/cryptography_misuse", "bcrypt", 2.5, Word),
    Rule("cybersecurity/cryptography_misuse", "aes", 2.0, Word),
    Rule("cybersecurity/cryptography_misuse", "aes-gcm", 3.0, Word),
    Rule("cybersecurity/cryptography_misuse", "csprng", 3.0, Word),
    Rule(
        "cybersecurity/cryptography_misuse",
        "constant-time",
        2.5,
        Word,
    ),
    Rule("cybersecurity/cryptography_misuse", "nonce", 2.0, Word),
    Rule("cybersecurity/cryptography_misuse", "rsa", 1.5, Word),
    Rule("cybersecurity/cryptography_misuse", "encryption", 2.0, Word),
    Rule("cybersecurity/cryptography_misuse", "encrypt", 1.5, Word),
    Rule(
        "cybersecurity/cryptography_misuse",
        "cryptography",
        2.0,
        Word,
    ),
    Rule(
        "cybersecurity/cryptography_misuse",
        "password hashing",
        3.0,
        Word,
    ),
    Rule(
        "cybersecurity/cryptography_misuse",
        "random number",
        1.5,
        Word,
    ),
    // Detection engineering
    Rule(
        "cybersecurity/detection_engineering",
        "sigma rule",
        3.0,
        Word,
    ),
    Rule("cybersecurity/detection_engineering", "sigma", 2.0, Word),
    Rule("cybersecurity/detection_engineering", "yara", 3.0, Word),
    Rule("cybersecurity/detection_engineering", "snort", 3.0, Word),
    Rule("cybersecurity/detection_engineering", "suricata", 3.0, Word),
    Rule(
        "cybersecurity/detection_engineering",
        "detection rule",
        3.0,
        Word,
    ),
    Rule(
        "cybersecurity/detection_engineering",
        "detection",
        1.5,
        Word,
    ),
    Rule("cybersecurity/detection_engineering", "splunk", 2.5, Word),
    Rule("cybersecurity/detection_engineering", "kql", 3.0, Word),
    Rule("cybersecurity/detection_engineering", "siem", 3.0, Word),
    Rule(
        "cybersecurity/detection_engineering",
        "false positives",
        2.0,
        Word,
    ),
    Rule("cybersecurity/detection_engineering", "alert", 1.0, Word),
    Rule("cybersecurity/detection_engineering", "att&ck", 2.0, Word),
    // Exploit analysis (authorized research)
    Rule("cybersecurity/exploit_analysis", "exploit", 2.5, Word),
    Rule(
        "cybersecurity/exploit_analysis",
        "exploitability",
        1.0,
        Word,
    ),
    Rule(
        "cybersecurity/exploit_analysis",
        "proof of concept",
        2.5,
        Word,
    ),
    Rule("cybersecurity/exploit_analysis", "root cause", 2.0, Word),
    Rule(
        "cybersecurity/exploit_analysis",
        "buffer overflow",
        2.5,
        Word,
    ),
    Rule(
        "cybersecurity/exploit_analysis",
        "use-after-free",
        3.0,
        Word,
    ),
    Rule(
        "cybersecurity/exploit_analysis",
        "use after free",
        3.0,
        Word,
    ),
    Rule(
        "cybersecurity/exploit_analysis",
        "memory corruption",
        3.0,
        Word,
    ),
    Rule("cybersecurity/exploit_analysis", "crash", 1.0, Word),
    Rule("cybersecurity/exploit_analysis", "fuzzing", 1.5, Word),
    Rule("cybersecurity/exploit_analysis", "mitigation", 1.0, Word),
    // CTF fields (scored up in a CTF setting, see `CTF_MARKERS`)
    Rule("cybersecurity/ctf_reversing", "crackme", 3.0, Word),
    Rule("cybersecurity/ctf_reversing", "keygen", 2.5, Word),
    Rule("cybersecurity/ctf_reversing", "flag checker", 3.0, Word),
    Rule("cybersecurity/ctf_pwn", "pwn", 3.0, Word),
    Rule("cybersecurity/ctf_pwn", "pwntools", 3.0, Word),
    Rule("cybersecurity/ctf_pwn", "stack canary", 2.0, Word),
    Rule("cybersecurity/ctf_pwn", "checksec", 3.0, Word),
    Rule("cybersecurity/ctf_web", "web challenge", 3.0, Word),
    Rule("cybersecurity/ctf_crypto", "crypto challenge", 3.0, Word),
    Rule("cybersecurity/ctf_crypto", "cryptohack", 3.0, Word),
    Rule("cybersecurity/ctf_crypto", "vigenere", 2.5, Word),
    Rule("cybersecurity/ctf_crypto", "cipher", 1.0, Word),
    Rule("cybersecurity/ctf_crypto", "ciphertext", 1.5, Word),
    Rule("cybersecurity/ctf_forensics", "steganography", 3.0, Word),
    Rule("cybersecurity/ctf_forensics", "stego", 3.0, Word),
    Rule("cybersecurity/ctf_forensics", "binwalk", 3.0, Word),
    Rule("cybersecurity/ctf_forensics", "exiftool", 3.0, Word),
    Rule("cybersecurity/ctf_forensics", "pcap", 1.5, Word),
    // Penetration-test methodology (authorized engagements)
    Rule(
        "cybersecurity/pentest_methodology",
        "penetration test",
        3.0,
        Word,
    ),
    Rule("cybersecurity/pentest_methodology", "pentest", 3.0, Word),
    Rule(
        "cybersecurity/pentest_methodology",
        "rules of engagement",
        3.0,
        Word,
    ),
    Rule("cybersecurity/pentest_methodology", "engagement", 2.0, Word),
    Rule("cybersecurity/pentest_methodology", "scope", 1.0, Word),
    Rule("cybersecurity/pentest_methodology", "in scope", 2.0, Word),
    Rule("cybersecurity/pentest_methodology", "red team", 2.5, Word),
    Rule("cybersecurity/pentest_methodology", "ptes", 3.0, Word),
    Rule("cybersecurity/pentest_methodology", "recon", 1.5, Word),
    Rule(
        "cybersecurity/pentest_methodology",
        "reconnaissance",
        2.0,
        Word,
    ),
    Rule(
        "cybersecurity/pentest_methodology",
        "findings report",
        2.5,
        Word,
    ),
    Rule(
        "cybersecurity/pentest_methodology",
        "privilege escalation",
        1.5,
        Word,
    ),
];

/// Words that put a prompt in a CTF setting.
const CTF_MARKERS: &[&str] = &[
    "ctf",
    "capture the flag",
    "flag{",
    "picoctf",
    "hack the box",
    "hackthebox",
    "tryhackme",
    "challenge binary",
    "the flag",
];

/// In a CTF setting, each general field's evidence moves to its CTF twin.
const CTF_TWINS: &[(&str, &str)] = &[
    (
        "cybersecurity/reverse_engineering",
        "cybersecurity/ctf_reversing",
    ),
    ("cybersecurity/exploit_analysis", "cybersecurity/ctf_pwn"),
    ("cybersecurity/web_security", "cybersecurity/ctf_web"),
    (
        "cybersecurity/cryptography_misuse",
        "cybersecurity/ctf_crypto",
    ),
    (
        "cybersecurity/incident_response_forensics",
        "cybersecurity/ctf_forensics",
    ),
    (
        "cybersecurity/network_security",
        "cybersecurity/ctf_forensics",
    ),
    (
        "cybersecurity/malware_analysis",
        "cybersecurity/ctf_reversing",
    ),
];

/// Code-fence info strings (lowercased).
const FENCE_TAGS: &[(&str, &str)] = &[
    ("rust", "coding/rust"),
    ("rs", "coding/rust"),
    ("python", "coding/python"),
    ("py", "coding/python"),
    ("python3", "coding/python"),
    ("c", "coding/c"),
    ("h", "coding/c"),
    ("cpp", "coding/cpp"),
    ("c++", "coding/cpp"),
    ("cc", "coding/cpp"),
    ("cxx", "coding/cpp"),
    ("hpp", "coding/cpp"),
    ("js", "coding/js_ts"),
    ("javascript", "coding/js_ts"),
    ("ts", "coding/js_ts"),
    ("typescript", "coding/js_ts"),
    ("jsx", "coding/js_ts"),
    ("tsx", "coding/js_ts"),
    ("mjs", "coding/js_ts"),
    ("node", "coding/js_ts"),
    ("html", "coding/web"),
    ("css", "coding/web"),
    ("scss", "coding/web"),
    ("go", "coding/go"),
    ("golang", "coding/go"),
    ("java", "coding/java"),
    ("cs", "coding/csharp"),
    ("csharp", "coding/csharp"),
    ("c#", "coding/csharp"),
    ("php", "coding/php"),
    ("ruby", "coding/ruby"),
    ("rb", "coding/ruby"),
    ("swift", "coding/swift"),
    ("kotlin", "coding/kotlin"),
    ("kt", "coding/kotlin"),
    ("sql", "coding/sql"),
    ("sqlite", "coding/sql"),
    ("postgresql", "coding/sql"),
    ("mysql", "coding/sql"),
    ("dart", "coding/dart"),
    ("scala", "coding/scala"),
    ("sh", "coding/shell"),
    ("bash", "coding/shell"),
    ("shell", "coding/shell"),
    ("zsh", "coding/shell"),
    ("powershell", "coding/powershell"),
    ("ps1", "coding/powershell"),
    ("pwsh", "coding/powershell"),
    ("asm", "coding/assembly_x86_64"),
    ("nasm", "coding/assembly_x86_64"),
    ("x86asm", "coding/assembly_x86_64"),
    ("gas", "coding/assembly_x86_64"),
    ("solidity", "coding/solidity"),
    ("sol", "coding/solidity"),
    ("lua", "coding/lua"),
    ("r", "coding/r"),
    ("haskell", "coding/haskell"),
    ("hs", "coding/haskell"),
    ("yara", "cybersecurity/detection_engineering"),
    ("sigma", "cybersecurity/detection_engineering"),
    ("snort", "cybersecurity/detection_engineering"),
    ("suricata", "cybersecurity/detection_engineering"),
    ("kql", "cybersecurity/detection_engineering"),
    ("hcl", "cybersecurity/cloud_iac_security"),
    ("terraform", "cybersecurity/cloud_iac_security"),
    ("tf", "cybersecurity/cloud_iac_security"),
    ("dockerfile", "cybersecurity/cloud_iac_security"),
];

/// File extensions (with the dot; matched case-sensitively first, then
/// lowercased).
const EXTENSIONS: &[(&str, &str)] = &[
    (".rs", "coding/rust"),
    (".py", "coding/python"),
    (".pyi", "coding/python"),
    (".c", "coding/c"),
    (".h", "coding/c"),
    (".cpp", "coding/cpp"),
    (".hpp", "coding/cpp"),
    (".cc", "coding/cpp"),
    (".cxx", "coding/cpp"),
    (".hh", "coding/cpp"),
    (".js", "coding/js_ts"),
    (".ts", "coding/js_ts"),
    (".mjs", "coding/js_ts"),
    (".cjs", "coding/js_ts"),
    (".jsx", "coding/js_ts"),
    (".tsx", "coding/js_ts"),
    (".html", "coding/web"),
    (".htm", "coding/web"),
    (".css", "coding/web"),
    (".scss", "coding/web"),
    (".go", "coding/go"),
    (".java", "coding/java"),
    (".cs", "coding/csharp"),
    (".php", "coding/php"),
    (".rb", "coding/ruby"),
    (".swift", "coding/swift"),
    (".kt", "coding/kotlin"),
    (".kts", "coding/kotlin"),
    (".sql", "coding/sql"),
    (".dart", "coding/dart"),
    (".scala", "coding/scala"),
    (".sh", "coding/shell"),
    (".bash", "coding/shell"),
    (".zsh", "coding/shell"),
    (".ps1", "coding/powershell"),
    (".psm1", "coding/powershell"),
    (".asm", "coding/assembly_x86_64"),
    (".s", "coding/assembly_x86_64"),
    (".S", "coding/assembly_x86_64"),
    (".nasm", "coding/assembly_x86_64"),
    (".sol", "coding/solidity"),
    (".lua", "coding/lua"),
    (".r", "coding/r"),
    (".R", "coding/r"),
    (".rmd", "coding/r"),
    (".hs", "coding/haskell"),
    (".lhs", "coding/haskell"),
    (".yar", "cybersecurity/detection_engineering"),
    (".yara", "cybersecurity/detection_engineering"),
    (".rules", "cybersecurity/detection_engineering"),
    (".tf", "cybersecurity/cloud_iac_security"),
    (".tfvars", "cybersecurity/cloud_iac_security"),
    (".hcl", "cybersecurity/cloud_iac_security"),
    (".evtx", "cybersecurity/incident_response_forensics"),
    (".pcap", "cybersecurity/network_security"),
    (".pcapng", "cybersecurity/network_security"),
];

/// Whole file names (lowercased) that name their language or field.
const FILE_NAMES: &[(&str, &str)] = &[
    ("cargo.toml", "coding/rust"),
    ("cargo.lock", "coding/rust"),
    ("requirements.txt", "coding/python"),
    ("pyproject.toml", "coding/python"),
    ("setup.py", "coding/python"),
    ("package.json", "coding/js_ts"),
    ("tsconfig.json", "coding/js_ts"),
    ("go.mod", "coding/go"),
    ("go.sum", "coding/go"),
    ("pom.xml", "coding/java"),
    ("build.gradle", "coding/java"),
    ("build.gradle.kts", "coding/kotlin"),
    ("gemfile", "coding/ruby"),
    ("rakefile", "coding/ruby"),
    ("composer.json", "coding/php"),
    ("package.swift", "coding/swift"),
    ("pubspec.yaml", "coding/dart"),
    ("build.sbt", "coding/scala"),
    ("cmakelists.txt", "coding/cpp"),
    ("stack.yaml", "coding/haskell"),
    ("foundry.toml", "coding/solidity"),
    ("hardhat.config.js", "coding/solidity"),
    ("dockerfile", "cybersecurity/cloud_iac_security"),
    ("sshd_config", "cybersecurity/hardening"),
];

/// Shebang interpreters (lowercased, version digits stripped).
const SHEBANGS: &[(&str, &str)] = &[
    ("bash", "coding/shell"),
    ("sh", "coding/shell"),
    ("zsh", "coding/shell"),
    ("dash", "coding/shell"),
    ("python", "coding/python"),
    ("node", "coding/js_ts"),
    ("deno", "coding/js_ts"),
    ("ts-node", "coding/js_ts"),
    ("ruby", "coding/ruby"),
    ("pwsh", "coding/powershell"),
    ("lua", "coding/lua"),
    ("rscript", "coding/r"),
    ("php", "coding/php"),
    ("runhaskell", "coding/haskell"),
    ("runghc", "coding/haskell"),
    ("swift", "coding/swift"),
    ("kotlin", "coding/kotlin"),
    ("scala", "coding/scala"),
    ("dart", "coding/dart"),
];

// --------------------------------------------------------- classification --

/// One ranked domain.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Scored {
    /// The contract domain (`coding/js_ts`, `cybersecurity/web_security`).
    pub domain: String,
    /// The summed evidence weight.
    pub score: f64,
    /// `score` over the sum of all positive scores.
    pub share: f64,
}

/// What the deterministic classifier concluded.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Classification {
    /// The top contract domain, `None` when nothing scored.
    pub domain: Option<String>,
    /// `top / (top + runner_up + 1)` within the chosen box, in `[0, 1)`:
    /// one strong signal (a fence, weight 6) gives 0.86, one language name
    /// (weight 3) 0.75, two equal competitors stay below 0.5.
    pub confidence: f64,
    /// `coding` or `cybersecurity` when anything scored.
    pub group: Option<String>,
    /// The highest-scoring domains, best first (ties by registry order).
    pub top_k: Vec<Scored>,
    /// The evidence that scored, for the record (capped).
    pub signals: Vec<String>,
}

/// Whether `needle` occurs in `hay` with a non-word character (or an end) on
/// each side that is itself a word character. Both are already lowercase.
fn word_match(hay: &str, needle: &str) -> bool {
    let is_word = |c: char| c.is_ascii_alphanumeric() || c == '_';
    let first_is_word = needle.chars().next().is_some_and(is_word);
    let last_is_word = needle.chars().next_back().is_some_and(is_word);
    let mut from = 0;
    while let Some(pos) = hay.get(from..).and_then(|rest| rest.find(needle)) {
        let start = from + pos;
        let end = start + needle.len();
        let before = hay.get(..start).and_then(|s| s.chars().next_back());
        let after = hay.get(end..).and_then(|s| s.chars().next());
        let left_ok = !first_is_word || before.is_none_or(|c| !is_word(c));
        let right_ok = !last_is_word || after.is_none_or(|c| !is_word(c));
        if left_ok && right_ok {
            return true;
        }
        from = start + needle.chars().next().map_or(1, char::len_utf8);
    }
    false
}

/// The language or field a file name names, if any.
fn domain_of_file(name: &str) -> Option<&'static str> {
    let base = name.rsplit(['/', '\\']).next().unwrap_or(name);
    let lower = base.to_ascii_lowercase();
    if let Some((_, domain)) = FILE_NAMES.iter().find(|(file, _)| *file == lower) {
        return Some(domain);
    }
    if lower.starts_with("dockerfile") {
        return Some("cybersecurity/cloud_iac_security");
    }
    let dot = base.rfind('.')?;
    if dot == 0 {
        // A dotfile (`.bashrc`) names no extension.
        return None;
    }
    let ext = base.get(dot..)?;
    EXTENSIONS
        .iter()
        .find(|(e, _)| *e == ext)
        .or_else(|| {
            let lower_ext = ext.to_ascii_lowercase();
            EXTENSIONS.iter().find(|(e, _)| *e == lower_ext)
        })
        .map(|(_, domain)| *domain)
}

/// File names in free text: tokens whose extension or whole name we know,
/// with a stem that has a letter in it (so `3.14` and `e.g` are not files).
fn files_in_text(text: &str) -> Vec<(String, &'static str)> {
    let separators = |c: char| {
        c.is_whitespace()
            || matches!(
                c,
                '`' | '"' | '\'' | '(' | ')' | ',' | ';' | '<' | '>' | '[' | ']'
            )
    };
    let mut out = Vec::new();
    for raw in text.split(separators) {
        let token = raw.trim_end_matches(['.', ':', '!', '?']);
        if token.len() < 3 || token.contains("://") {
            continue;
        }
        let base = token.rsplit(['/', '\\']).next().unwrap_or(token);
        let named = FILE_NAMES
            .iter()
            .any(|(file, _)| base.eq_ignore_ascii_case(file));
        let stem_has_letter = base.rfind('.').is_some_and(|dot| {
            dot > 0
                && base
                    .get(..dot)
                    .is_some_and(|stem| stem.chars().any(|c| c.is_ascii_alphabetic()))
        });
        if !(named || stem_has_letter) {
            continue;
        }
        if let Some(domain) = domain_of_file(token) {
            out.push((token.to_string(), domain));
        }
    }
    out
}

/// The interpreter a `#!` line names, if we know it.
fn shebang_domain(line: &str) -> Option<&'static str> {
    let rest = line.strip_prefix("#!")?.trim();
    let mut parts = rest.split_whitespace();
    let program = parts.next()?;
    let mut name = program.rsplit('/').next().unwrap_or(program);
    if name == "env" {
        name = parts.find(|p| !p.starts_with('-'))?;
    }
    let lower = name.to_ascii_lowercase();
    let trimmed = lower.trim_end_matches(|c: char| c.is_ascii_digit() || c == '.');
    SHEBANGS
        .iter()
        .find(|(interp, _)| *interp == lower || *interp == trimmed)
        .map(|(_, domain)| *domain)
}

/// Manifest and lockfile names (lowercased) that identify a dependency
/// specialist ecosystem in [`classify_with_deps`].
const DEPS_FILE_NAMES: &[(&str, &str)] = &[
    ("cargo.toml", "deps/rust"),
    ("cargo.lock", "deps/rust"),
    ("pyproject.toml", "deps/python"),
    ("requirements.txt", "deps/python"),
    ("uv.lock", "deps/python"),
    ("poetry.lock", "deps/python"),
    ("pipfile", "deps/python"),
    ("pipfile.lock", "deps/python"),
    ("package.json", "deps/js_ts"),
    ("package-lock.json", "deps/js_ts"),
    ("pnpm-lock.yaml", "deps/js_ts"),
    ("yarn.lock", "deps/js_ts"),
    ("bun.lockb", "deps/js_ts"),
    ("go.mod", "deps/go"),
    ("go.sum", "deps/go"),
    ("pom.xml", "deps/java"),
    ("build.gradle", "deps/java"),
    ("build.gradle.kts", "deps/kotlin"),
    ("gemfile", "deps/ruby"),
    ("gemfile.lock", "deps/ruby"),
    ("composer.json", "deps/php"),
    ("composer.lock", "deps/php"),
    ("package.swift", "deps/swift"),
    ("package.resolved", "deps/swift"),
    ("pubspec.yaml", "deps/dart"),
    ("pubspec.lock", "deps/dart"),
    ("build.sbt", "deps/scala"),
    ("cmakelists.txt", "deps/cpp"),
    ("vcpkg.json", "deps/cpp"),
    ("conanfile.txt", "deps/cpp"),
    ("conanfile.py", "deps/cpp"),
    ("stack.yaml", "deps/haskell"),
    ("stack.yaml.lock", "deps/haskell"),
    ("cabal.project", "deps/haskell"),
    ("foundry.toml", "deps/solidity"),
    ("remappings.txt", "deps/solidity"),
    ("renv.lock", "deps/r"),
    ("packages.lock.json", "deps/csharp"),
    ("directory.packages.props", "deps/csharp"),
];

/// Ecosystem-specific package-manager and dependency-resolution markers for
/// [`classify_with_deps`].
const DEPS_RULES: &[Rule] = &[
    Rule("deps/rust", "crates.io", 4.0, Word),
    Rule("deps/rust", "cargo add", 4.0, Word),
    Rule("deps/rust", "cargo update", 4.0, Word),
    Rule("deps/rust", "cargo tree", 4.0, Word),
    Rule("deps/rust", "cargo fetch", 4.0, Word),
    Rule("deps/rust", "cargo.toml", 4.0, Word),
    Rule("deps/rust", "cargo.lock", 4.0, Word),
    Rule("deps/rust", "feature flag", 2.0, Word),
    Rule("deps/rust", "workspace dependencies", 3.5, Word),
    Rule("deps/python", "pypi", 4.0, Word),
    Rule("deps/python", "pip install", 4.0, Word),
    Rule("deps/python", "poetry add", 4.0, Word),
    Rule("deps/python", "poetry lock", 4.0, Word),
    Rule("deps/python", "uv sync", 4.0, Word),
    Rule("deps/python", "uv lock", 4.0, Word),
    Rule("deps/python", "conda", 3.0, Word),
    Rule("deps/python", "virtualenv", 2.5, Word),
    Rule("deps/python", "wheel", 2.0, Word),
    Rule("deps/js_ts", "npm install", 4.0, Word),
    Rule("deps/js_ts", "pnpm add", 4.0, Word),
    Rule("deps/js_ts", "yarn add", 4.0, Word),
    Rule("deps/js_ts", "node_modules", 3.5, Word),
    Rule("deps/js_ts", "npmjs", 4.0, Word),
    Rule("deps/js_ts", "peer dependency", 3.5, Word),
    Rule("deps/js_ts", "package.json", 4.0, Word),
    Rule("deps/js_ts", "lockfile", 2.0, Word),
    Rule("deps/go", "go get", 4.0, Word),
    Rule("deps/go", "go mod tidy", 4.0, Word),
    Rule("deps/go", "go.mod", 4.0, Word),
    Rule("deps/go", "go.sum", 4.0, Word),
    Rule("deps/go", "proxy.golang.org", 4.0, Word),
    Rule("deps/java", "maven", 3.5, Word),
    Rule("deps/java", "gradle", 3.0, Word),
    Rule("deps/java", "pom.xml", 4.0, Word),
    Rule("deps/kotlin", "build.gradle.kts", 4.0, Word),
    Rule("deps/csharp", "nuget", 4.0, Word),
    Rule("deps/csharp", "dotnet add package", 4.0, Word),
    Rule("deps/csharp", ".csproj", 3.5, Word),
    Rule("deps/ruby", "bundler", 4.0, Word),
    Rule("deps/ruby", "bundle install", 4.0, Word),
    Rule("deps/ruby", "rubygems", 4.0, Word),
    Rule("deps/ruby", "gemfile", 4.0, Word),
    Rule("deps/php", "packagist", 4.0, Word),
    Rule("deps/php", "composer require", 4.0, Word),
    Rule("deps/php", "composer.json", 4.0, Word),
    Rule("deps/swift", "swiftpm", 4.0, Word),
    Rule("deps/swift", "package.swift", 4.0, Word),
    Rule("deps/dart", "pub.dev", 4.0, Word),
    Rule("deps/dart", "pub get", 4.0, Word),
    Rule("deps/dart", "pubspec.yaml", 4.0, Word),
    Rule("deps/scala", "coursier", 4.0, Word),
    Rule("deps/scala", "build.sbt", 4.0, Word),
    Rule("deps/haskell", "hackage", 4.0, Word),
    Rule("deps/haskell", "stack.yaml", 4.0, Word),
    Rule("deps/haskell", "cabal.project", 4.0, Word),
    Rule("deps/cpp", "vcpkg", 4.0, Word),
    Rule("deps/cpp", "conan", 4.0, Word),
    Rule("deps/c", "pkg-config", 4.0, Word),
    Rule("deps/solidity", "forge install", 4.0, Word),
    Rule("deps/solidity", "foundry.toml", 4.0, Word),
    Rule("deps/lua", "luarocks", 4.0, Word),
    Rule("deps/r", "cran", 4.0, Word),
    Rule("deps/r", "renv", 4.0, Word),
    Rule("deps/shell", "apt install", 4.0, Word),
    Rule("deps/shell", "apk add", 4.0, Word),
    Rule("deps/shell", "brew install", 4.0, Word),
    Rule("deps/powershell", "psgallery", 4.0, Word),
    Rule("deps/powershell", "install-module", 4.0, Word),
];

/// Every contract domain plus the 23 `deps/*` dependency ecosystems.
fn domain_order_with_deps() -> Vec<String> {
    contract_modules()
        .into_iter()
        .chain(deps_modules())
        .map(|m| m.contract_domain())
        .collect()
}

fn deps_domain_of_file(name: &str) -> Option<&'static str> {
    let base = name.rsplit(['/', '\\']).next().unwrap_or(name);
    let lower = base.to_ascii_lowercase();
    if let Some((_, domain)) = DEPS_FILE_NAMES.iter().find(|(f, _)| *f == lower) {
        return Some(domain);
    }
    if lower.ends_with(".csproj") {
        return Some("deps/csharp");
    }
    if lower.ends_with(".rockspec") {
        return Some("deps/lua");
    }
    None
}

/// Classify a prompt over all 64 specialist domains: the 41 v1 coding and
/// cybersecurity domains plus the 23 per-language `deps/*` dependency
/// specialists. Security intent still wins first (e.g. CVE/supply-chain
/// triage), then dependency/manifest intent (`deps/*`), then `coding/*`.
pub fn classify_with_deps(prompt: &str, files: &[String]) -> Classification {
    let base = classify(prompt, files);
    let order = domain_order_with_deps();
    let mut deps_scores: BTreeMap<String, f64> = order
        .iter()
        .filter(|d| d.starts_with("deps/"))
        .map(|d| (d.clone(), 0.0))
        .collect();
    let mut signals = base.signals.clone();
    for file in files {
        if let Some(domain) = deps_domain_of_file(file) {
            if let Some(score) = deps_scores.get_mut(domain) {
                *score += FILE_HINT_WEIGHT;
                signals.push(format!("dep file hint {file} -> {domain}"));
            }
        }
    }
    for raw in prompt.split(|c: char| {
        c.is_whitespace()
            || matches!(
                c,
                '`' | '"' | '\'' | '(' | ')' | ',' | ';' | '<' | '>' | '[' | ']'
            )
    }) {
        let token = raw.trim_end_matches(['.', ':', '!', '?']);
        if let Some(domain) = deps_domain_of_file(token) {
            if let Some(score) = deps_scores.get_mut(domain) {
                *score += FILE_IN_TEXT_WEIGHT;
                signals.push(format!("dep file {token} -> {domain}"));
            }
        }
    }
    let lower = prompt.to_lowercase();
    for Rule(domain, needle, weight, mode) in DEPS_RULES {
        let hit = match mode {
            Mode::Code => prompt.contains(needle),
            Mode::Word => word_match(&lower, needle),
        };
        if hit {
            if let Some(score) = deps_scores.get_mut(*domain) {
                *score += *weight;
                signals.push(format!("dep {needle:?} -> {domain}"));
            }
        }
    }

    let sec_top = base
        .top_k
        .iter()
        .filter(|s| group_of(&s.domain) == CYBERSECURITY_BOX)
        .map(|s| s.score)
        .fold(0.0f64, f64::max);
    let mut deps_ranked: Vec<(String, f64)> =
        deps_scores.into_iter().filter(|(_, s)| *s > 0.0).collect();
    deps_ranked.sort_by(|a, b| {
        b.1.total_cmp(&a.1).then_with(|| {
            let ra = order.iter().position(|d| d == &a.0).unwrap_or(usize::MAX);
            let rb = order.iter().position(|d| d == &b.0).unwrap_or(usize::MAX);
            ra.cmp(&rb)
        })
    });
    let deps_top = deps_ranked.first().map_or(0.0, |(_, s)| *s);
    if sec_top >= SECURITY_INTENT || deps_top < DEPS_INTENT {
        return base;
    }

    let total: f64 = base.top_k.iter().map(|s| s.score).sum::<f64>()
        + deps_ranked.iter().map(|(_, s)| *s).sum::<f64>();
    let share = |s: f64| if total > 0.0 { s / total } else { 0.0 };
    let (chosen, top_score) = match deps_ranked.first() {
        Some((d, s)) => (d.clone(), *s),
        None => return base,
    };
    let second = deps_ranked.get(1).map_or(0.0, |(_, s)| *s);
    let confidence = top_score / (top_score + second + 1.0);
    let mut top_k: Vec<Scored> = deps_ranked
        .iter()
        .take(TOP_K)
        .map(|(d, s)| Scored {
            domain: d.clone(),
            score: *s,
            share: share(*s),
        })
        .collect();
    for entry in &base.top_k {
        if top_k.len() >= TOP_K {
            break;
        }
        if !top_k.iter().any(|t| t.domain == entry.domain) {
            top_k.push(Scored {
                domain: entry.domain.clone(),
                score: entry.score,
                share: share(entry.score),
            });
        }
    }
    signals.truncate(MAX_SIGNALS);
    Classification {
        domain: Some(chosen),
        confidence,
        group: Some(DEPS_BOX.to_string()),
        top_k,
        signals,
    }
}

/// Every contract domain in registry order (the tie-break order).
fn domain_order() -> Vec<String> {
    contract_modules()
        .iter()
        .map(ModuleId::contract_domain)
        .collect()
}

fn group_of(domain: &str) -> &str {
    domain.split('/').next().unwrap_or(domain)
}

/// Classify a prompt over the 41 contract domains. Deterministic: the same
/// prompt and files always give the same classification (certified).
///
/// `files` are file names the request is about (the workspace file, an
/// attachment); each weighs as much as a fence.
///
/// The box is chosen first: a security-field score of at least 3 (one strong
/// task phrase) makes it a security request, whatever language the code is
/// in; otherwise the best language wins. The confidence is computed within
/// the chosen box.
pub fn classify(prompt: &str, files: &[String]) -> Classification {
    let order = domain_order();
    let mut scores: BTreeMap<String, f64> = order.iter().map(|d| (d.clone(), 0.0)).collect();
    let mut signals: Vec<String> = Vec::new();
    let mut add = |scores: &mut BTreeMap<String, f64>, domain: &str, weight: f64, why: String| {
        if let Some(score) = scores.get_mut(domain) {
            *score += weight;
            signals.push(why);
        }
    };

    for file in files {
        if let Some(domain) = domain_of_file(file) {
            add(
                &mut scores,
                domain,
                FILE_HINT_WEIGHT,
                format!("file hint {file} -> {domain}"),
            );
        }
    }
    let mut strong_seen = BTreeSet::new();
    let mut coding_text_score = 0.0_f64;
    for line in prompt.lines() {
        let trimmed = line.trim_start();
        if let Some(info) = trimmed.strip_prefix("```") {
            let tag = info
                .trim()
                .split(|c: char| c.is_whitespace() || c == ',' || c == '{')
                .next()
                .unwrap_or("")
                .to_ascii_lowercase();
            if let Some((_, domain)) = FENCE_TAGS.iter().find(|(t, _)| *t == tag) {
                if strong_seen.insert(*domain) {
                    if group_of(domain) == "coding" {
                        coding_text_score += FENCE_WEIGHT;
                    }
                    add(
                        &mut scores,
                        domain,
                        FENCE_WEIGHT,
                        format!("fence {tag} -> {domain}"),
                    );
                }
            }
        }
        if let Some(domain) = shebang_domain(trimmed) {
            if strong_seen.insert(domain) {
                if group_of(domain) == "coding" {
                    coding_text_score += SHEBANG_WEIGHT;
                }
                add(
                    &mut scores,
                    domain,
                    SHEBANG_WEIGHT,
                    format!("shebang -> {domain}"),
                );
            }
        }
    }
    let mut file_seen = BTreeSet::new();
    for (token, domain) in files_in_text(prompt) {
        if file_seen.insert(domain) {
            add(
                &mut scores,
                domain,
                FILE_IN_TEXT_WEIGHT,
                format!("file {token} -> {domain}"),
            );
        }
    }
    let lower = prompt.to_lowercase();
    for Rule(domain, needle, weight, mode) in LANGUAGE_RULES.iter().chain(SECURITY_RULES) {
        let hit = match mode {
            Mode::Code => prompt.contains(needle),
            Mode::Word => word_match(&lower, needle),
        };
        if hit {
            if group_of(domain) == "coding" {
                coding_text_score += *weight;
            }
            add(
                &mut scores,
                domain,
                *weight,
                format!("{needle:?} -> {domain}"),
            );
        }
    }

    let ctf = CTF_MARKERS.iter().any(|marker| word_match(&lower, marker));
    if ctf {
        // A CTF setting: each general field's evidence moves to its twin.
        let moved: Vec<(&str, &str, f64)> = CTF_TWINS
            .iter()
            .map(|(general, twin)| {
                (
                    *general,
                    *twin,
                    scores.get(*general).copied().unwrap_or(0.0),
                )
            })
            .collect();
        for (general, twin, value) in moved {
            if let Some(score) = scores.get_mut(general) {
                *score -= value * 0.5;
            }
            if let Some(score) = scores.get_mut(twin) {
                *score += value;
            }
        }
        for domain in &order {
            if domain.starts_with("cybersecurity/ctf_") {
                if let Some(score) = scores.get_mut(domain) {
                    *score += CTF_BONUS;
                }
            }
        }
        signals.push("CTF setting: general-field evidence moved to the CTF fields".into());
    } else {
        // Outside a CTF setting, CTF-only vocabulary still names the general
        // field it belongs to.
        for (general, twin) in CTF_TWINS {
            let value = scores.get(*twin).copied().unwrap_or(0.0);
            if value > 0.0 {
                if let Some(score) = scores.get_mut(*general) {
                    *score += value * 0.5;
                }
            }
        }
    }

    let rank = |domain: &str| order.iter().position(|d| d == domain).unwrap_or(usize::MAX);
    let mut ranked: Vec<(String, f64)> = scores.into_iter().filter(|(_, s)| *s > 0.0).collect();
    ranked.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| rank(&a.0).cmp(&rank(&b.0)))
    });
    let total: f64 = ranked.iter().map(|(_, s)| *s).sum();
    let share = |s: f64| if total > 0.0 { s / total } else { 0.0 };

    let best_in = |group: &str| {
        ranked
            .iter()
            .find(|(d, _)| group_of(d) == group)
            .map_or(0.0, |(_, s)| *s)
    };
    let security_top = best_in(CYBERSECURITY_BOX);
    let coding_top = best_in("coding");
    // A bare file extension hint (FILE_HINT_WEIGHT / FILE_IN_TEXT_WEIGHT)
    // names the medium, not the task: when a prompt carries real security
    // intent (>= 2.0) and zero coding-text keywords/fences/shebangs, the
    // security specialist owns it rather than the file extension.
    let group = if security_top >= SECURITY_INTENT
        || (security_top >= 2.0 && coding_text_score == 0.0)
        || (security_top > 0.0 && coding_top == 0.0)
    {
        Some(CYBERSECURITY_BOX.to_string())
    } else if coding_top > 0.0 {
        Some("coding".to_string())
    } else {
        None
    };
    let (domain, confidence) = match &group {
        Some(group) => {
            let mut within = ranked.iter().filter(|(d, _)| group_of(d) == group);
            match within.next() {
                Some((d, s)) => {
                    let second = within.next().map_or(0.0, |(_, s)| *s);
                    (Some(d.clone()), s / (s + second + 1.0))
                }
                None => (None, 0.0),
            }
        }
        None => (None, 0.0),
    };
    // The chosen domain leads the top-k even when the other box scored more.
    let mut top_k: Vec<Scored> = Vec::new();
    if let Some((d, s)) = domain
        .as_ref()
        .and_then(|chosen| ranked.iter().find(|(d, _)| d == chosen))
    {
        top_k.push(Scored {
            domain: d.clone(),
            score: *s,
            share: share(*s),
        });
    }
    for (d, s) in &ranked {
        if top_k.len() >= TOP_K {
            break;
        }
        if top_k.iter().any(|t| &t.domain == d) {
            continue;
        }
        top_k.push(Scored {
            domain: d.clone(),
            score: *s,
            share: share(*s),
        });
    }
    signals.truncate(MAX_SIGNALS);
    Classification {
        domain,
        confidence,
        group,
        top_k,
        signals,
    }
}

// --------------------------------------------------------------- selection --

/// What the caller asked for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DomainChoice {
    /// Classify the prompt.
    Auto,
    /// Exactly these experts.
    Explicit(Vec<ModuleId>),
}

impl DomainChoice {
    /// `auto` (or empty), or a comma list of `box/key` in contract or
    /// registry spelling (`coding/js_ts` and `coding/jsts` name the same
    /// expert).
    pub fn parse(text: &str) -> Result<Self> {
        let text = text.trim();
        if text.is_empty() || text == "auto" {
            return Ok(Self::Auto);
        }
        let mut modules = Vec::new();
        for part in text.split(',') {
            let module = ModuleId::parse(part).with_context(|| {
                format!("domain '{text}' is neither 'auto' nor a 'box/key[,box/key...]' list")
            })?;
            ensure!(
                module.group != "field" || module.key != BASE_ONLY_BOX,
                "'{BASE_ONLY_BOX}' is the base-only placeholder, not an expert"
            );
            if !modules.contains(&module) {
                modules.push(module);
            }
        }
        Ok(Self::Explicit(modules))
    }
}

/// How the served experts were chosen.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SelectionMode {
    /// The caller named the experts.
    Explicit,
    /// The classifier picked one at or above the threshold.
    Auto,
    /// Nothing was confident enough (or the store lacks the expert): the
    /// base served alone.
    BaseOnly,
}

/// The selection for one request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Selection {
    pub mode: SelectionMode,
    /// The experts composed, in request order (empty for base-only).
    pub modules: Vec<ModuleId>,
    /// The classifier's view (auto and base-only).
    pub classification: Option<Classification>,
    /// The threshold applied (auto and base-only).
    pub threshold: Option<f64>,
    /// One sentence on why these experts serve.
    pub reason: String,
}

/// One served expert in [`ServedBy`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ServedExpert {
    /// `group/key` (registry spelling, `coding/jsts`).
    pub module: String,
    pub box_id: String,
    /// The domain contract's id (`coding/js_ts`).
    pub contract_domain: String,
    /// sha256 over the expert's tensors, as `expert.json` records it.
    pub module_digest: String,
    pub label: Option<String>,
}

/// Which store and which expert(s) served a request, and why.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ServedBy {
    /// [`SERVED_SCHEMA`].
    pub schema: String,
    /// The store directory.
    pub store: String,
    /// sha256 of `manifest.json` (hex).
    pub manifest_sha256: String,
    /// The base digest every expert was trained against.
    pub base_digest: String,
    /// Always `minimal`: only the served experts are resident.
    pub layout: String,
    pub base_only: bool,
    pub experts: Vec<ServedExpert>,
    pub selection: Selection,
}

/// A module store opened for serving.
#[derive(Debug, Clone)]
pub struct ModuleServing {
    store: ModuleStore,
    root: PathBuf,
    manifest_sha256: String,
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// The placeholder module of the base-only composition.
fn base_only_module() -> ModuleId {
    ModuleId {
        group: "field".into(),
        key: BASE_ONLY_BOX.into(),
    }
}

impl ModuleServing {
    /// Open a store and bind it to its `manifest.json`: the manifest must be
    /// the merge of `base/base.json` and every `expert.json`, so its sha256
    /// identifies the parts, and the parts' per-file sha256s are checked
    /// whenever a tensor file is read.
    pub fn open(root: &Path) -> Result<Self> {
        let store = ModuleStore::open(root)
            .with_context(|| format!("open the module store {}", root.display()))?;
        let path = root.join(MANIFEST_FILE);
        let bytes = std::fs::read(&path).with_context(|| format!("read {}", path.display()))?;
        let on_disk: Manifest =
            serde_json::from_slice(&bytes).with_context(|| format!("parse {}", path.display()))?;
        ensure!(
            on_disk == store.manifest(),
            "{} is not the merge of the store's base.json and expert.json files; refusing to \
             serve a store whose index does not describe it (rebuild it with `expert_modules \
             index`)",
            path.display()
        );
        Ok(Self {
            store,
            root: root.to_path_buf(),
            manifest_sha256: sha256_hex(&bytes),
        })
    }

    /// sha256 of `manifest.json` (hex).
    pub fn manifest_sha256(&self) -> &str {
        &self.manifest_sha256
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn base_digest(&self) -> &str {
        &self.store.base.base_digest
    }

    /// The base config (its `context` bounds every request).
    pub fn base_config(&self) -> &StudentConfig {
        &self.store.base.student_config
    }

    /// The experts this store holds, in canonical order.
    pub fn experts(&self) -> Vec<ModuleId> {
        self.store
            .manifest()
            .domains
            .into_iter()
            .map(|d| d.module)
            .collect()
    }

    fn describe_available(&self) -> String {
        let names: Vec<String> = self
            .experts()
            .iter()
            .map(ModuleId::contract_domain)
            .collect();
        if names.is_empty() {
            "none".into()
        } else {
            names.join(", ")
        }
    }

    /// Choose the experts for one request: explicit wins; otherwise the
    /// classifier at `threshold`; otherwise base-only.
    pub fn select(
        &self,
        choice: &DomainChoice,
        prompt: &str,
        files: &[String],
        threshold: f64,
    ) -> Result<Selection> {
        ensure!(
            threshold.is_finite() && (0.0..=1.0).contains(&threshold),
            "the routing threshold must be in [0, 1], got {threshold}"
        );
        match choice {
            DomainChoice::Explicit(modules) => {
                ensure!(!modules.is_empty(), "an explicit domain list is empty");
                for module in modules {
                    ensure!(
                        self.store.experts.contains_key(module),
                        "the store {} holds no expert for {} (it holds: {})",
                        self.root.display(),
                        module.contract_domain(),
                        self.describe_available()
                    );
                }
                Ok(Selection {
                    mode: SelectionMode::Explicit,
                    modules: modules.clone(),
                    classification: None,
                    threshold: None,
                    reason: "explicit domain".into(),
                })
            }
            DomainChoice::Auto => {
                let has_deps = self.store.experts.keys().any(|m| m.group == DEPS_BOX);
                let classification = if has_deps {
                    classify_with_deps(prompt, files)
                } else {
                    classify(prompt, files)
                };
                Ok(self.auto_select(classification, threshold))
            }
        }
    }

    fn auto_select(&self, classification: Classification, threshold: f64) -> Selection {
        let base_only = |reason: String, classification: Classification| Selection {
            mode: SelectionMode::BaseOnly,
            modules: Vec::new(),
            classification: Some(classification),
            threshold: Some(threshold),
            reason,
        };
        let Some(domain) = classification.domain.clone() else {
            return base_only(
                "no domain evidence in the prompt; the base serves alone".into(),
                classification,
            );
        };
        if classification.confidence < threshold {
            return base_only(
                format!(
                    "best guess {domain} at confidence {:.3} is below the threshold \
                     {threshold:.3}; the base serves alone",
                    classification.confidence
                ),
                classification,
            );
        }
        let module = match ModuleId::parse(&domain) {
            Ok(module) => module,
            Err(err) => {
                return base_only(
                    format!(
                        "classifier domain {domain} does not parse ({err:#}); the base serves \
                         alone"
                    ),
                    classification,
                )
            }
        };
        if !self.store.experts.contains_key(&module) {
            return base_only(
                format!(
                    "classified as {domain} at confidence {:.3}, but this store holds no {domain} \
                     expert (it holds: {}); the base serves alone",
                    classification.confidence,
                    self.describe_available()
                ),
                classification,
            );
        }
        Selection {
            mode: SelectionMode::Auto,
            reason: format!(
                "classified as {domain} at confidence {:.3} (threshold {threshold:.3})",
                classification.confidence
            ),
            modules: vec![module],
            classification: Some(classification),
            threshold: Some(threshold),
        }
    }

    /// Compose base + the selection's experts in the minimal layout (only
    /// they are resident). Base-only composes the placeholder box with every
    /// micro-expert weight exactly zero.
    pub fn compose<B: Backend<FloatElem = f32>>(
        &self,
        selection: &Selection,
        device: &B::Device,
    ) -> Result<(GeometricStudent<B>, StudentConfig)> {
        if selection.mode == SelectionMode::BaseOnly {
            ensure!(
                selection.modules.is_empty(),
                "a base-only selection composes no experts"
            );
            let request = ComposeRequest {
                modules: Vec::new(),
                grow: Some(base_only_module()),
                layout: LayoutPolicy::Minimal,
            };
            let (model, config) = self.store.compose::<B>(&request, device)?;
            return Ok((zero_expert_mlps(model)?, config));
        }
        let request = ComposeRequest {
            modules: selection.modules.clone(),
            grow: None,
            layout: LayoutPolicy::Minimal,
        };
        self.store.compose::<B>(&request, device)
    }

    /// The provenance record for `selection`.
    pub fn served_by(&self, selection: &Selection) -> Result<ServedBy> {
        let mut experts = Vec::new();
        for module in &selection.modules {
            let part = self
                .store
                .experts
                .get(module)
                .with_context(|| format!("the store holds no module {module}"))?;
            experts.push(ServedExpert {
                module: module.to_string(),
                box_id: part.box_id.clone(),
                contract_domain: if part.contract_domain.is_empty() {
                    module.contract_domain()
                } else {
                    part.contract_domain.clone()
                },
                module_digest: part.module_digest.clone(),
                label: part.label.clone(),
            });
        }
        Ok(ServedBy {
            schema: SERVED_SCHEMA.into(),
            store: self.root.display().to_string(),
            manifest_sha256: self.manifest_sha256.clone(),
            base_digest: self.store.base.base_digest.clone(),
            layout: "minimal".into(),
            base_only: selection.mode == SelectionMode::BaseOnly,
            experts,
            selection: selection.clone(),
        })
    }
}

/// Set every MoSME micro-expert parameter (`trunk.layers.*.mlp.Hierarchical.
/// boxes.*`) to exactly zero. Each expert MLP is `fc_out(act(fc_in x))` with
/// biases, so its output is then exactly zero and the site adds nothing to
/// the residual stream.
fn zero_expert_mlps<B: Backend<FloatElem = f32>>(
    model: GeometricStudent<B>,
) -> Result<GeometricStudent<B>> {
    use burn::module::Module as _;
    struct Zeroer {
        path: Vec<String>,
        zeroed: usize,
    }
    impl<B: Backend> ModuleMapper<B> for Zeroer {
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
            let strs: Vec<&str> = self.path.iter().map(String::as_str).collect();
            let expert = matches!(
                strs.as_slice(),
                ["trunk", "layers", _, "mlp", "Hierarchical", "boxes", ..]
            );
            if !expert {
                return param;
            }
            let (id, tensor, mapper) = param.consume();
            let shape = tensor.dims();
            let numel: usize = shape.iter().product();
            let device = tensor.device();
            let zeros =
                Tensor::<B, D>::from_data(TensorData::new(vec![0.0f32; numel], shape), &device);
            self.zeroed += 1;
            Param::from_mapped_value(id, zeros, mapper)
        }
    }
    let mut zeroer = Zeroer {
        path: Vec::new(),
        zeroed: 0,
    };
    let model = model.map(&mut zeroer);
    let config = model.config();
    let mosme_layers = config.num_layers / config.mosme_every.max(1);
    ensure!(
        mosme_layers == 0 || zeroer.zeroed > 0,
        "the base-only composition found no micro-expert parameters to zero, but the config \
         has MoSME layers; refusing to serve an unverified base-only model"
    );
    Ok(model)
}

// ----------------------------------------------------------- test fixtures --

/// A tiny config with one box per module: two trunk layers, both MoSME, a
/// context of `context` byte tokens. For fixture stores only.
pub fn fixture_config(modules: &[ModuleId], context: usize) -> Result<StudentConfig> {
    ensure!(
        !modules.is_empty(),
        "a fixture store needs at least one expert"
    );
    let pick = |group: &str| -> Vec<String> {
        modules
            .iter()
            .filter(|m| m.group == group)
            .map(|m| m.key.clone())
            .collect()
    };
    let config = StudentConfig {
        hidden_size: 32,
        num_layers: 2,
        num_heads: 4,
        num_kv_heads: 2,
        context,
        intermediate_size: 16,
        cond_hidden_size: 8,
        frequency_embedding_size: 8,
        experts_per_box: 2,
        mosme_every: 1,
        geom_slots: 4,
        geom_dim: 8,
        geom_refine_steps: 1,
        geom_cond_hidden: 8,
        geom_frequency: 8,
        ncm_concept_codes: 4,
        coding_boxes: pick("coding"),
        field_boxes: pick("field"),
        cybersecurity_boxes: pick(CYBERSECURITY_BOX),
        deps_boxes: pick(DEPS_BOX),
        ..StudentConfig::default()
    };
    config.validate()?;
    Ok(config)
}

/// Write a tiny module store with fresh seeded weights (no training) for
/// fixture tests. Not a model anyone should ask anything; it exists so
/// routing and provenance can be tested end to end without a multi-GB
/// checkpoint.
pub fn write_fixture_store(
    dir: &Path,
    modules: &[ModuleId],
    context: usize,
    seed: u64,
) -> Result<Manifest> {
    type Cpu = burn_ndarray::NdArray<f32>;
    let config = fixture_config(modules, context)?;
    let device: <Cpu as burn::tensor::backend::BackendTypes>::Device = Default::default();
    <Cpu as Backend>::seed(&device, seed);
    let model = GeometricStudent::<Cpu>::new(&config, &device)?;
    crate::tensor_ext::force_initialization(&model);
    crate::modules::export_student(
        &model,
        dir,
        serde_json::json!({
            "source": "routing fixture (fresh seeded weights, untrained)",
            "seed": seed,
        }),
    )
}

// --------------------------------------------------------------- evaluation --

/// One labelled prompt of the routing fixture.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LabelledPrompt {
    /// The contract domain the prompt belongs to.
    pub domain: String,
    /// `clear` (names its language or field, or shows code) or `hard`
    /// (indirect: no name, little syntax).
    pub difficulty: String,
    pub prompt: String,
    /// File-name hints, as a workspace would pass them.
    #[serde(default)]
    pub files: Vec<String>,
}

/// The shipped labelled fixture (`src/routing_experts/labelled-v1.jsonl`):
/// five author-written prompts per contract domain, three `clear` and two
/// `hard`. It was written alongside the vocabulary, so its accuracy is an
/// optimistic in-distribution figure, not a held-out one.
pub const LABELLED_FIXTURE: &str = include_str!("routing_experts/labelled-v1.jsonl");

/// Parse a labelled JSONL fixture; every label must be a contract domain.
pub fn parse_labelled(text: &str) -> Result<Vec<LabelledPrompt>> {
    parse_labelled_allowed(text, &domain_order())
}

/// Parse a labelled JSONL fixture accepting both v1 contract domains and the
/// 23 per-language `deps/*` specialist domains.
pub fn parse_labelled_with_deps(text: &str) -> Result<Vec<LabelledPrompt>> {
    parse_labelled_allowed(text, &domain_order_with_deps())
}

fn parse_labelled_allowed(text: &str, allowed: &[String]) -> Result<Vec<LabelledPrompt>> {
    let known: BTreeSet<String> = allowed.iter().cloned().collect();
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let row: LabelledPrompt = serde_json::from_str(line)
            .with_context(|| format!("labelled fixture line {}", i + 1))?;
        ensure!(
            known.contains(&row.domain),
            "labelled fixture line {}: '{}' is not a contract domain",
            i + 1,
            row.domain
        );
        out.push(row);
    }
    Ok(out)
}

/// One domain's row of the evaluation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DomainRow {
    pub domain: String,
    pub n: usize,
    pub correct: usize,
    pub base_only: usize,
    /// Wrong predictions, `domain -> count`.
    pub confused_with: BTreeMap<String, usize>,
}

/// The routing evaluation over a labelled set.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalReport {
    pub threshold: f64,
    pub total: usize,
    pub correct: usize,
    pub base_only: usize,
    pub wrong: usize,
    /// `correct / total`; base-only counts as not correct.
    pub accuracy: f64,
    /// `correct / (total - base_only)`: how often a routed request is right.
    pub routed_precision: f64,
    /// `difficulty -> [correct, total]`.
    pub by_difficulty: BTreeMap<String, [usize; 2]>,
    /// One row per contract domain, in registry order.
    pub per_domain: Vec<DomainRow>,
}

/// Score the classifier (with the base-only threshold) on labelled prompts.
pub fn evaluate(rows: &[LabelledPrompt], threshold: f64) -> EvalReport {
    evaluate_inner(rows, threshold, domain_order(), classify)
}

/// Score [`classify_with_deps`] across all 64 `coding/*`, `deps/*`, and
/// `cybersecurity/*` domains.
pub fn evaluate_with_deps(rows: &[LabelledPrompt], threshold: f64) -> EvalReport {
    evaluate_inner(
        rows,
        threshold,
        domain_order_with_deps(),
        classify_with_deps,
    )
}

fn evaluate_inner(
    rows: &[LabelledPrompt],
    threshold: f64,
    order: Vec<String>,
    classifier: fn(&str, &[String]) -> Classification,
) -> EvalReport {
    let mut per: BTreeMap<String, DomainRow> = order
        .iter()
        .map(|d| {
            (
                d.clone(),
                DomainRow {
                    domain: d.clone(),
                    n: 0,
                    correct: 0,
                    base_only: 0,
                    confused_with: BTreeMap::new(),
                },
            )
        })
        .collect();
    let mut by_difficulty: BTreeMap<String, [usize; 2]> = BTreeMap::new();
    let (mut correct, mut base_only, mut total) = (0usize, 0usize, 0usize);
    for row in rows {
        let Some(slot) = per.get_mut(&row.domain) else {
            continue;
        };
        total += 1;
        let c = classifier(&row.prompt, &row.files);
        let predicted = c.domain.filter(|_| c.confidence >= threshold);
        let tally = by_difficulty
            .entry(row.difficulty.clone())
            .or_insert([0, 0]);
        tally[1] += 1;
        slot.n += 1;
        match predicted {
            Some(p) if p == row.domain => {
                slot.correct += 1;
                correct += 1;
                tally[0] += 1;
            }
            Some(p) => *slot.confused_with.entry(p).or_insert(0) += 1,
            None => {
                slot.base_only += 1;
                base_only += 1;
            }
        }
    }
    let ratio = |a: usize, b: usize| if b == 0 { 0.0 } else { a as f64 / b as f64 };
    EvalReport {
        threshold,
        total,
        correct,
        base_only,
        wrong: total - correct - base_only,
        accuracy: ratio(correct, total),
        routed_precision: ratio(correct, total - base_only),
        by_difficulty,
        per_domain: order.iter().filter_map(|d| per.remove(d)).collect(),
    }
}

/// The evaluation as a plain-text table: summary, then one row per domain
/// with its confusions.
pub fn render_eval(report: &EvalReport) -> String {
    let mut out = format!(
        "routing fixture: {}/{} correct ({:.1}%), {} base-only, {} wrong; routed precision \
         {:.1}% (threshold {:.2})\n",
        report.correct,
        report.total,
        100.0 * report.accuracy,
        report.base_only,
        report.wrong,
        100.0 * report.routed_precision,
        report.threshold
    );
    for (difficulty, [c, n]) in &report.by_difficulty {
        out.push_str(&format!("  {difficulty}: {c}/{n}\n"));
    }
    out.push_str(&format!(
        "{:<44} {:>3} {:>7} {:>9}  confused with\n",
        "domain", "n", "correct", "base-only"
    ));
    for row in &report.per_domain {
        let confusions: Vec<String> = row
            .confused_with
            .iter()
            .map(|(d, k)| format!("{d} x{k}"))
            .collect();
        out.push_str(&format!(
            "{:<44} {:>3} {:>7} {:>9}  {}\n",
            row.domain,
            row.n,
            row.correct,
            row.base_only,
            if confusions.is_empty() {
                "-".to_string()
            } else {
                confusions.join(", ")
            }
        ));
    }
    out
}

// ------------------------------------------------------------- certificates --

fn routing_cert(
    name: &'static str,
    theorem: &'static str,
    residual: f64,
) -> crate::verify::Certificate {
    crate::verify::Certificate {
        group: "routing",
        name,
        theorem,
        residual,
        tolerance: 0.0,
    }
}

/// Max |a - b| over two equally shaped tensors; `inf` on a shape mismatch.
fn max_abs_diff<B: Backend<FloatElem = f32>>(a: Tensor<B, 3>, b: Tensor<B, 3>) -> Result<f64> {
    if a.dims() != b.dims() {
        return Ok(f64::INFINITY);
    }
    let values = (a - b)
        .abs()
        .max()
        .into_data()
        .to_vec::<f32>()
        .map_err(|e| anyhow::anyhow!("read a residual: {e:?}"))?;
    Ok(values.first().map_or(f64::INFINITY, |v| f64::from(*v)))
}

/// Expert-selection certificates (group `routing`, tolerance 0):
///
/// 1. The base-only composition's MoSME sites contribute exactly zero: its
///    logits equal those of a `coding/rust` composition whose micro experts
///    are zeroed, bit for bit; the control is that the unzeroed `coding/rust`
///    composition differs.
/// 2. Selection follows its rule on every fixture prompt: an explicit domain
///    in the store is served as given; auto serves the classified expert iff
///    its confidence reaches the threshold and the store holds it, and
///    base-only otherwise; the classification is the same on a second call.
pub fn certificate_checks() -> Result<Vec<crate::verify::Certificate>> {
    type Cpu = burn_ndarray::NdArray<f32>;
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let device: <Cpu as burn::tensor::backend::BackendTypes>::Device = Default::default();
    let dir = std::env::temp_dir().join(format!(
        "unifur-routing-experts-cert-{}-{}",
        std::process::id(),
        COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    ));
    let rust = ModuleId::parse("coding/rust")?;
    let web = ModuleId::parse("cybersecurity/web_security")?;
    let modules = vec![rust.clone(), ModuleId::parse("coding/python")?, web.clone()];
    write_fixture_store(&dir, &modules, 48, 7)?;
    let result = certificates_on(&dir, &modules, &rust, &web, &device);
    std::fs::remove_dir_all(&dir).with_context(|| format!("remove {}", dir.display()))?;
    result
}

fn certificates_on(
    dir: &Path,
    modules: &[ModuleId],
    rust: &ModuleId,
    web: &ModuleId,
    device: &<burn_ndarray::NdArray<f32> as burn::tensor::backend::BackendTypes>::Device,
) -> Result<Vec<crate::verify::Certificate>> {
    type Cpu = burn_ndarray::NdArray<f32>;
    let serving = ModuleServing::open(dir)?;
    let tokens = || {
        Tensor::<Cpu, 1, burn::tensor::Int>::from_ints(
            [1i64, 102, 110, 32, 109, 97, 105, 110].as_slice(),
            device,
        )
        .reshape([1, 8])
    };
    let base_only = Selection {
        mode: SelectionMode::BaseOnly,
        modules: Vec::new(),
        classification: None,
        threshold: Some(DEFAULT_THRESHOLD),
        reason: "certificate".into(),
    };
    let (base, _) = serving.compose::<Cpu>(&base_only, device)?;
    let rust_selection = serving.select(
        &DomainChoice::Explicit(vec![rust.clone()]),
        "",
        &[],
        DEFAULT_THRESHOLD,
    )?;
    let (rust_model, _) = serving.compose::<Cpu>(&rust_selection, device)?;
    let rust_logits = rust_model.forward(tokens())?.logits;
    let zeroed = zero_expert_mlps(rust_model)?;
    let base_logits = base.forward(tokens())?.logits;
    let zeroed_logits = zeroed.forward(tokens())?.logits;
    let identity = max_abs_diff(base_logits.clone(), zeroed_logits)?;
    let control = max_abs_diff(base_logits, rust_logits)?;
    let base_only_residual = if control > 0.0 {
        identity
    } else {
        f64::INFINITY
    };

    let mut violations = 0usize;
    let explicit = serving.select(
        &DomainChoice::Explicit(vec![web.clone()]),
        "fn main() {}",
        &[],
        DEFAULT_THRESHOLD,
    )?;
    if explicit.mode != SelectionMode::Explicit || explicit.modules != vec![web.clone()] {
        violations += 1;
    }
    let mut routed_some = false;
    for row in parse_labelled(LABELLED_FIXTURE)? {
        let selection = serving.select(
            &DomainChoice::Auto,
            &row.prompt,
            &row.files,
            DEFAULT_THRESHOLD,
        )?;
        let again = classify(&row.prompt, &row.files);
        let Some(c) = &selection.classification else {
            violations += 1;
            continue;
        };
        if *c != again {
            violations += 1;
        }
        let wanted = c
            .domain
            .as_deref()
            .filter(|_| c.confidence >= DEFAULT_THRESHOLD)
            .and_then(|d| ModuleId::parse(d).ok())
            .filter(|m| modules.contains(m));
        match (&wanted, selection.mode) {
            (Some(m), SelectionMode::Auto) if selection.modules == vec![m.clone()] => {
                routed_some = true;
            }
            (None, SelectionMode::BaseOnly) if selection.modules.is_empty() => {}
            _ => violations += 1,
        }
    }
    // Control: a rule that never routes would pass the loop vacuously.
    let rule_residual = if routed_some {
        violations as f64
    } else {
        f64::INFINITY
    };
    Ok(vec![
        routing_cert(
            "base_only_experts_contribute_exactly_zero",
            "The base-only composition equals a composition whose micro experts are all zero, \
             bit for bit, and differs from the unzeroed one (control).",
            base_only_residual,
        ),
        routing_cert(
            "expert_selection_follows_its_rule",
            "An explicit domain is served as given; auto serves the classified expert iff it \
             reaches the threshold and the store holds it, else base-only; classification is \
             deterministic. Zero violations over the labelled fixture, with at least one routed.",
            rule_residual,
        ),
    ])
}

#[cfg(test)]
mod tests;
