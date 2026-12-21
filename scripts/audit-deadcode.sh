#!/usr/bin/env bash
# =============================================================================
# audit-deadcode.sh — find code that is not wired up, and code that nothing uses
#
# Usage:
#   scripts/audit-deadcode.sh                     # full report
#   scripts/audit-deadcode.sh --baseline <f>      # fail only on NEW findings
#   scripts/audit-deadcode.sh --update-baseline <f>
#   scripts/audit-deadcode.sh --no-cargo          # skip the cargo-based checks
#
# Checks:
#
#   1. UNCOMPILED FILE   a .rs file that exists but is declared by no parent
#                        (mod.rs, lib.rs, main.rs or foo.rs — in any visibility
#                        form, #[path] included) — it is never compiled.
#   2. MISSING FILE      a `mod X;` declaration with no X.rs / X/mod.rs
#                        (or no file at its #[path]).
#   3. UNREGISTERED      a module file under src/modules/ that implements
#                        run()/info() but never calls register_native_module!
#   4. DEAD CODE         items the compiler reports as never used.
#   5. UNUSED DEP        crates in Cargo.toml that nothing imports.
#
# Findings are reported as `<check>\t<subject>\t<count>` so they can be
# baselined. The baseline gate fails only when a NEW subject appears, which
# keeps the pipeline green while making the backlog visible and shrinkable.
#
set -uo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1

BASELINE_FILE=""
UPDATE_BASELINE=""
RUN_CARGO=1
REPORT_FILE=""

need_value() { # need_value <option> <value-or-empty>
    if [ -z "${2:-}" ]; then
        echo "error: option $1 requires a value" >&2
        exit 2
    fi
}

while [ $# -gt 0 ]; do
    case "$1" in
        --baseline) need_value "$1" "${2:-}"; BASELINE_FILE="$2"; shift 2 ;;
        --update-baseline) need_value "$1" "${2:-}"; UPDATE_BASELINE="$2"; shift 2 ;;
        --report) need_value "$1" "${2:-}"; REPORT_FILE="$2"; shift 2 ;;
        --no-cargo) RUN_CARGO=0; shift ;;
        -h|--help) sed -n '/^# /p' "$0" | sed 's/^# \?//'; exit 0 ;;
        *) echo "unknown arg: $1" >&2; exit 2 ;;
    esac
done

FINDINGS=""

add_finding() { # add_finding <check> <subject>
    FINDINGS="${FINDINGS}$1	$2	1
"
}

# ----------------------------------------------------------------------------
# 1-3. Wiring checks (static, fast, no cargo needed)
# ----------------------------------------------------------------------------
WIRING_OUT=$(python3 - <<'PY'
import os, pathlib, re

root = pathlib.Path("src")
# `mod X;` in any visibility form — pub, pub(crate), pub(super),
# pub(in crate::path) — optionally preceded by attributes (#[path = "..."]).
MOD_DECL = re.compile(
    r'(?P<attrs>(?:#\[[^\]]*\]\s*)*)'
    r'(?:pub(?:\s*\([^)]*\))?\s+)?mod\s+(?P<name>\w+)\s*;'
)
PATH_ATTR = re.compile(r'#\[\s*path\s*=\s*"([^"]+)"\s*\]')

def code_only(text):
    """Blank strings, chars, raw strings and comments (newlines kept), so
    `mod` declarations inside fixtures or prose are not read as code."""
    res = []
    i, n = 0, len(text)
    block = 0
    raw_end = None
    while i < n:
        if block:
            if text.startswith("/*", i):
                block += 1; res.append("  "); i += 2; continue
            if text.startswith("*/", i):
                block -= 1; res.append("  "); i += 2; continue
            res.append("\n" if text[i] == "\n" else " "); i += 1; continue
        if raw_end is not None:
            if text.startswith(raw_end, i):
                res.append(" " * len(raw_end)); i += len(raw_end); raw_end = None; continue
            res.append("\n" if text[i] == "\n" else " "); i += 1; continue
        if text.startswith("//", i):
            j = text.find("\n", i); j = n if j == -1 else j
            res.append(" " * (j - i)); i = j; continue
        if text.startswith("/*", i):
            block = 1; res.append("  "); i += 2; continue
        if text[i] == "r" and (i == 0 or not (text[i-1].isalnum() or text[i-1] == "_")):
            m = re.match(r'(?:br|cr|r)(#+)"|(?:br|cr|r)"', text[i:])
            if m:
                raw_end = '"' + "#" * len(m.group(1) or "")
                res.append(" " * m.end()); i += m.end(); continue
        if text[i] == '"':
            res.append(" "); i += 1
            while i < n and text[i] not in '"\n':
                if text[i] == "\\" and i + 1 < n:
                    res.append("  "); i += 2
                else:
                    res.append(" "); i += 1
            if i < n and text[i] == '"':
                res.append(" "); i += 1
            continue
        if text[i] == "'":
            m = re.match(r"'(?:\\.|[^'\\\n])'", text[i:])
            if m:
                res.append(" " * m.end()); i += m.end(); continue
            res.append(text[i]); i += 1; continue
        res.append(text[i]); i += 1
    return "".join(res)

def module_dir(p):
    """Directory that p's `mod X;` declarations resolve against."""
    if p.name in ("mod.rs", "lib.rs", "main.rs"):
        return p.parent
    return p.parent / p.stem

def norm(p):
    return pathlib.Path(os.path.normpath(str(p)))

all_rs = sorted(root.rglob("*.rs"))
claimed = set()
missing = []      # mod declared, file absent

# Every .rs file can be a parent (lib.rs/main.rs/mod.rs/foo.rs), not only
# mod.rs — a file declared from any of them is compiled.
for parent in all_rs:
    d = module_dir(parent)
    raw = parent.read_text(errors="replace")
    code = code_only(raw)
    # Match on the raw text (a #[path = "..."] value lives in a string that
    # code_only blanks), but accept a match only if its `mod X;` is still
    # present in the code-only text at the same offset (code_only preserves
    # length) — that rejects declarations appearing only in strings/comments.
    for m in MOD_DECL.finditer(raw):
        name = m.group("name")
        if not re.search(r'\bmod\s+' + name + r'\s*;', code[m.start():m.end()]):
            continue
        pm = PATH_ATTR.search(m.group("attrs") or "")
        if pm:
            rel = pm.group(1)
            cand = norm(d / rel)
            cands = [cand] if cand.suffix == ".rs" else [cand, cand / "mod.rs"]
            label = rel
        else:
            cands = [norm(d / f"{name}.rs"), norm(d / name / "mod.rs")]
            label = f"{name}.rs"
        found = [c for c in cands if c.exists()]
        if found:
            claimed.update(found)
        else:
            missing.append(f"{parent}: mod {name} (no {label})")

uncompiled = []   # file exists under src/, claimed by no declaration
for rs in all_rs:
    if rs.parent == root and rs.name in ("lib.rs", "main.rs"):
        continue  # crate roots are entry points, declared nowhere
    if rs.parent == root / "bin":
        continue  # cargo auto-discovers src/bin/*.rs as bin targets
    if norm(rs) not in claimed:
        uncompiled.append(str(rs))

# A module file that looks like a module (has run() and info()) but never
# registers itself is dead weight: it is compiled, but invisible.
unregistered = []
module_files = sorted(set(root.glob("modules/**/*.rs")) | set(root.glob("modules/*.rs")))
for rs in module_files:
    if rs.name == "mod.rs":
        continue
    text = code_only(rs.read_text(errors="replace"))
    if "register_native_module!" in text:
        continue
    has_run = re.search(r'^\s*pub\s+async\s+fn\s+run\s*\(', text, re.M) is not None
    has_info = re.search(r'^\s*pub\s+fn\s+info\s*\(', text, re.M) is not None
    if has_run and has_info:
        unregistered.append(str(rs))

for f in sorted(set(uncompiled)):
    print(f"uncompiled-file\t{f}")
for f in sorted(set(missing)):
    print(f"missing-file\t{f}")
for f in sorted(set(unregistered)):
    print(f"unregistered-module\t{f}")
PY
)

while IFS=$'\t' read -r check subject; do
    [ -z "$check" ] && continue
    add_finding "$check" "$subject"
done <<< "$WIRING_OUT"

# ----------------------------------------------------------------------------
# 4. Dead code — items the compiler reports as never used
# ----------------------------------------------------------------------------
DEAD_OUT=""
if [ "$RUN_CARGO" = "1" ] && command -v cargo >/dev/null 2>&1; then
    echo "Running the compiler to collect dead-code warnings..." >&2
    # --all-targets covers tests and examples; --message-format=json gives
    # machine-readable diagnostics.
    CLIPPY_JSON=$(mktemp)
    CLIPPY_STATUS=0
    cargo clippy --all-targets --no-deps --message-format=json > "$CLIPPY_JSON" 2>"$CLIPPY_JSON.err" || CLIPPY_STATUS=$?
    if [ "$CLIPPY_STATUS" -ne 0 ]; then
        # A failed compile must not masquerade as "no dead code": surface it
        # in stderr and as a finding (so a baseline gate goes red on it).
        echo "warning: cargo clippy exited $CLIPPY_STATUS; dead-code results may be incomplete" >&2
        sed 's/^/  clippy: /' "$CLIPPY_JSON.err" >&2 || true
        add_finding "clippy-failed" "cargo clippy exited $CLIPPY_STATUS (dead-code check incomplete)"
    fi
    rm -f "$CLIPPY_JSON.err"
    DEAD_OUT=$(python3 - "$CLIPPY_JSON" <<'PY'
import json, sys
path = sys.argv[1]
seen = set()
try:
    with open(path, "r", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                msg = json.loads(line)
            except Exception:
                continue
            if msg.get("reason") != "compiler-message":
                continue
            diag = msg.get("message", {})
            if diag.get("code", {}) and diag.get("code", {}).get("code") != "dead_code":
                continue
            if "never used" not in diag.get("message", ""):
                continue
            for span in diag.get("spans", []):
                if not span.get("is_primary"):
                    continue
                # The subject deliberately omits the LINE NUMBER: any edit
                # above a dead item shifts its line, which would look like a
                # brand-new finding on every unrelated change. The file and
                # the message are stable, and the count captures duplicates.
                key = (span.get("file_name"), diag.get("message"))
                if key in seen:
                    continue
                seen.add(key)
                print(f"dead-code\t{span.get('file_name')}: {diag.get('message')}")
                break
except FileNotFoundError:
    pass
PY
)
    rm -f "$CLIPPY_JSON"
fi

if [ "$RUN_CARGO" = "0" ]; then
    echo "note: --no-cargo: skipping compiler dead-code and unused-dep checks" >&2
elif ! command -v cargo >/dev/null 2>&1; then
    echo "note: cargo not found: skipping compiler dead-code check" >&2
    add_finding "clippy-failed" "cargo not found (dead-code check unavailable)"
fi

while IFS=$'\t' read -r check subject; do
    [ -z "$check" ] && continue
    add_finding "$check" "$subject"
done <<< "$DEAD_OUT"

# ----------------------------------------------------------------------------
# 5. Unused dependencies
# ----------------------------------------------------------------------------
DEP_OUT=""
if [ "$RUN_CARGO" = "1" ] && command -v cargo-machete >/dev/null 2>&1; then
    DEP_OUT=$(cargo machete --with-metadata 2>/dev/null \
        | grep -vE '^(cargo-machete|Checking|Scanning|Finished|Updating|Downloading|Analyzing|Done!)' \
        | sed '/^$/d' \
        | awk '{print "unused-dep\t" $0}')
elif [ "$RUN_CARGO" = "1" ]; then
    # cargo-machete is an optional extra; say so instead of skipping silently.
    echo "note: cargo-machete not installed: skipping unused-dep check" >&2
fi

while IFS=$'\t' read -r check subject; do
    [ -z "$check" ] && continue
    add_finding "$check" "$subject"
done <<< "$DEP_OUT"

# ----------------------------------------------------------------------------
# Report — per-finding rows for the annotation step
# ----------------------------------------------------------------------------
# Format matches scripts/annotate-findings.sh:
#   <check>\t<file>\t<line>\t<pattern>\t<subject>
if [ -n "$REPORT_FILE" ]; then
    : > "$REPORT_FILE"
    while IFS=$'\t' read -r check subject; do
        [ -z "$check" ] && continue
        case "$check" in
            uncompiled-file|unregistered-module|dead-code)
                # The subject is "<file>" or "<file>: <message>".
                f="${subject%%:*}"
                msg="${subject#*:}"
                [ "$msg" = "$subject" ] && msg="$check"
                printf '%s\t%s\t1\t%s\t%s\n' "$check" "$f" "$check" "$msg" >> "$REPORT_FILE"
                ;;
            *)
                printf '%s\t%s\t1\t%s\t%s\n' "$check" "src" "$check" "$subject" >> "$REPORT_FILE"
                ;;
        esac
    done <<< "$FINDINGS"
    echo "  Report written: $REPORT_FILE"
fi

# ----------------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------------
echo "============================================================"
echo "  DEAD-CODE / WIRING AUDIT"
echo "============================================================"
echo

if [ -z "$FINDINGS" ]; then
    echo "  No findings."
else
    printf '%s' "$FINDINGS" | sort | while IFS=$'\t' read -r check subject count; do
        printf "  %-22s %s\n" "$check" "$subject"
    done
    echo
    TOTAL=$(printf '%s' "$FINDINGS" | grep -c . || true)
    echo "  Total findings: $TOTAL"
fi
echo

# --- baseline -------------------------------------------------------------
if [ -n "$UPDATE_BASELINE" ]; then
    {
        echo "# dead-code / wiring baseline"
        echo "# Generated by scripts/audit-deadcode.sh --update-baseline"
        echo "# Format: <check>\t<subject>\t<count>"
        echo "#"
        echo "# The gate fails when a NEW subject appears. Remove entries as"
        echo "# you wire the code up or delete it — the baseline should only"
        echo "# ever shrink."
        printf '%s' "$FINDINGS" | sort
    } > "$UPDATE_BASELINE"
    echo "  Baseline written: $UPDATE_BASELINE"
    exit 0
fi

if [ -n "$BASELINE_FILE" ]; then
    if [ ! -f "$BASELINE_FILE" ]; then
        echo "  RESULT                  : FAIL — baseline '$BASELINE_FILE' not found"
        exit 1
    fi
    # Compare PER SUBJECT counts, not just presence. A subject whose count
    # grew means more instances of the same problem now exist.
    declare -A dbase=()
    declare -A dcur=()
    while IFS=$'\t' read -r check subject count; do
        case "$check" in ''|\#*) continue ;; esac
        # Sum duplicate keys, matching how current findings are accumulated
        # below (last-wins here would understate a duplicated baseline row).
        dkey="${check}|${subject}"
        dbase["$dkey"]=$(( ${dbase[$dkey]:-0} + ${count:-1} ))
    done < "$BASELINE_FILE"
    while IFS=$'\t' read -r check subject count; do
        case "$check" in ''|\#*) continue ;; esac
        key="${check}|${subject}"
        dcur["$key"]=$((${dcur[$key]:-0} + ${count:-1}))
    done <<< "$FINDINGS"

    new_findings=0
    for key in "${!dcur[@]}"; do
        cur="${dcur[$key]}"
        base="${dbase[$key]:-0}"
        if [ "$cur" -gt "$base" ]; then
            echo "  NEW FINDING [$key] : ${base} -> ${cur}"
            new_findings=$((new_findings + 1))
        fi
    done
    if [ "$new_findings" -gt 0 ]; then
        echo "  RESULT                  : FAIL — $new_findings new finding(s)"
        exit 1
    fi
    echo "  RESULT                  : PASS — no new findings vs baseline"
    exit 0
fi

echo "  RESULT                  : informational only (use --baseline to gate)"
