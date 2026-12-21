"""Minimal Python mirror of Unifur's AntiCheat gate view -- VENDORED, keep in sync by hand.

Derived from the gate-aware chunker in the external code-pack packer
(``nina-train/specialists-2026-11-28/runner/pack_code_corpus.py``, identical lexer in
``nina-rest/triskele-nina-demo/tools/pack_code_corpus.py``), which itself mirrors the Rust
``cheat::view_lines`` in ``src/cheat.rs``.  The runner folder contains no separate Python
gate module, so this file extracts that inline lexer verbatim (``split_lines``,
``_char_literal_at``, ``lex_lines``) and adds the smallest screening verdicts the packer
needs when no external ``expert_modules screen-traces`` binary is supplied:

* ``cheat:data-broken`` -- the row, lexed from a clean start, ends inside a block comment
  or triple-quoted string, has an odd code-fence count, or (for the families the Rust gate
  balance-checks) unbalanced delimiters / a stray closer.  This is a property of the cut,
  so the packer treats it as chunk-only.
* ``cheat:data-secrets`` -- a small subset of ``cheat::scan_secrets`` (``src/cheat.rs``):
  known key prefixes (``AKIA``, ``ghp_``/``github_pat_``, ``sk-``, ``nvapi-``, ``xox[bpars]-``),
  private-key block headers, and long values assigned to secret-named keys
  (``password``/``secret``/``api_key``/...).  This is deliberately NOT the full Rust scan
  (no entropy scoring, no base64-credential decoding); when the real screen binary is
  available the packer prefers it.  Secrets are file-level: the packer drops the whole file.

This module is screening logic for packing only.  It is not the trainer's gate: a pack
screened with the built-in path must still be loaded by a trainer whose gate accepts every
row (the Rust loader re-checks), which is why ``data-broken`` rows are dropped, not kept.
"""

import re

__all__ = [
    "BROKEN",
    "SECRETS",
    "TRAINER_LANGUAGE_FAMILY",
    "family_for_trainer_language",
    "gate_reasons",
    "lex_lines",
    "scan_secret_reasons",
    "screen_row",
    "split_lines",
]

BROKEN = "cheat:data-broken"
SECRETS = "cheat:data-secrets"

# Trainer ``language`` value -> gate scanner family (the packer's contract-key FAMILY map
# composed with TRAINER_LANGUAGE; ``other`` is not balance-checked by the gate).
TRAINER_LANGUAGE_FAMILY = {
    "rust": "rust",
    "python": "python",
    "c": "c",
    "cpp": "cpp",
    "jsts": "jsts",
    "go": "c",
    "java": "cpp",
    "csharp": "cpp",
    "php": "jsts",
    "web": "htmlcss",
    "markdown": "other",
}

OPENERS = {")": "(", "]": "[", "}": "{"}


def family_for_trainer_language(language):
    return TRAINER_LANGUAGE_FAMILY.get(language, "other")


def split_lines(text):
    """``text`` as ``\\n``-terminated lines (the last one may lack it); joined they are ``text``."""
    parts = text.split("\n")
    lines = [part + "\n" for part in parts[:-1]]
    if parts[-1]:
        lines.append(parts[-1])
    return lines


def _char_literal_at(raw, i):
    """cheat::is_char_literal_at: does the ``'`` at ``i`` open a char literal (not a lifetime)?"""
    if raw[i + 1:i + 2] == "\\":
        return raw[i + 3:i + 4] == "'"
    return raw[i + 2:i + 3] == "'"


def lex_lines(lines, family):
    """Mirror of unifur ``cheat::view_lines`` for one chunk lexed from a clean start.

    Per line: ``(clean_before, delimiters, fence)``: whether the line starts outside a block comment
    and a triple-quoted string, the delimiter characters on its code side (strings blanked, comments
    removed), and whether the gate counts it as a code-fence line. Quote state resets at every line
    end, as in the gate. Returns ``(per_line, clean_after_last_line)``.
    """
    python = family == "python"
    marker = "#" if python else (None if family == "htmlcss" else "//")
    block = None if family in ("python", "other") else (("<!--", "-->") if family == "htmlcss" else ("/*", "*/"))
    char_literals = family in ("rust", "c", "cpp")
    in_block = False
    in_triple = None
    out = []
    for line in lines:
        raw = line
        if raw.endswith("\n"):
            raw = raw[:-1]
            if raw.endswith("\r"):
                raw = raw[:-1]
        clean = not in_block and in_triple is None
        delims = []
        i, n = 0, len(raw)
        while i < n:
            if in_block:
                if raw.startswith(block[1], i):
                    in_block = False
                    i += len(block[1])
                else:
                    i += 1
                continue
            if in_triple is not None:
                if raw.startswith(in_triple * 3, i):
                    in_triple = None
                    i += 3
                else:
                    i += 1
                continue
            c = raw[i]
            if marker is not None and raw.startswith(marker, i):
                break
            if block is not None and raw.startswith(block[0], i):
                in_block = True
                i += len(block[0])
                continue
            if python and c in "\"'" and raw.startswith(c * 3, i):
                in_triple = c
                i += 3
                continue
            if c == '"' or (c == "`" and family == "jsts") or (
                    c == "'" and (not char_literals or _char_literal_at(raw, i))):
                i += 1
                while i < n:
                    if raw[i] == "\\":
                        i += 2
                        continue
                    if raw[i] == c:
                        i += 1
                        break
                    i += 1
                continue
            if c in "()[]{}":
                delims.append(c)
            i += 1
        out.append((clean, delims, raw.lstrip().startswith("```")))
    return out, (not in_block and in_triple is None)


def gate_reasons(text, family):
    """``[BROKEN]`` if a row containing ``text`` would be gate-broken, else ``[]``.

    Lexed from a clean start, as the trainer loads it: ends inside a block comment or
    triple-quoted string, odd code fences, or (balance-checked families only) a delimiter
    stack that ends non-empty or meets a stray/mismatched closer.
    """
    info, clean_after = lex_lines(split_lines(text), family)
    fences = sum(1 for _, _, fence in info if fence)
    if not clean_after or fences % 2:
        return [BROKEN]
    if family == "other":
        return []
    stack = []
    for _, delims, _ in info:
        for d in delims:
            if d in "([{":
                stack.append(d)
            elif stack and stack[-1] == OPENERS[d]:
                stack.pop()
            else:
                return [BROKEN]
    return [BROKEN] if stack else []


# Subset of cheat::scan_secrets / data-secrets (src/cheat.rs): well-known key prefixes,
# private-key headers, and secret-named assignments carrying a long quoted value.
_SECRET_PATTERNS = (
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bnvapi-[A-Za-z0-9]{16,}\b"),
    re.compile(r"\bxox[bpars]-[A-Za-z0-9-]{10,}\b"),
    re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY-----"),
    re.compile(
        r"\b(?:password|passwd|secret|secret_key|client_secret|api[_-]?key|access[_-]?token|"
        r"auth[_-]?token|private[_-]?key)\b\s*[:=]\s*[\"'][^\"'\s]{8,}[\"']",
        re.IGNORECASE,
    ),
)


def scan_secret_reasons(text):
    """``[SECRETS]`` (once) if ``text`` trips any vendored secret pattern, else ``[]``."""
    return [SECRETS] if any(pattern.search(text) for pattern in _SECRET_PATTERNS) else []


def screen_row(row):
    """Built-in screening verdict ``(keep, reasons)`` for one ``{id, prompt, completion, language}`` row.

    Secrets are checked on the raw text (they live inside string literals); brokenness is
    checked through the gate lexer for the row's scanner family.
    """
    text = row.get("completion", "")
    reasons = scan_secret_reasons(text)
    reasons += gate_reasons(text, family_for_trainer_language(row.get("language", "")))
    return (not reasons), reasons
