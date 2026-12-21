#!/usr/bin/env bash
# native_migrate.sh — migrate one RustSploit module file to the
# crate::module::{ModuleCtx, ModuleOutcome} API.
#
# Usage: native_migrate.sh [--dry-run] <file> <modname>
#
# Safety: arguments are validated, all edits happen on a temp work copy, and
# the original is only replaced after every transform succeeds — with a
# `<file>.bak` backup left next to it. `--dry-run` prints the unified diff
# and modifies nothing.
export PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin${PATH:+:$PATH}"
set -euo pipefail

usage() { echo "usage: $0 [--dry-run] <file> <modname>" >&2; }

DRY_RUN=0
POS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        --) shift; while [ $# -gt 0 ]; do POS+=("$1"); shift; done ;;
        -*) echo "error: unknown option: $1" >&2; usage; exit 2 ;;
        *) POS+=("$1"); shift ;;
    esac
done

if [ "${#POS[@]}" -ne 2 ]; then
    usage
    exit 2
fi
f="${POS[0]}"
modname="${POS[1]}"

if [ ! -f "$f" ]; then
    echo "error: no such file: $f" >&2
    exit 2
fi
# modname is interpolated into a sed replacement and into generated source;
# restrict it to a plain identifier-ish token so it cannot break either.
if ! [[ "$modname" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]]; then
    echo "error: invalid modname: $modname (want [A-Za-z0-9_-]+)" >&2
    exit 2
fi

if grep -q "use crate::module::{Finding" "$f"; then
    echo "  $f already migrated, skipping"
    exit 0
fi

WORK="$(mktemp)" || { echo "error: mktemp failed" >&2; exit 1; }
trap 'rm -f "$WORK"' EXIT
cp -p "$f" "$WORK"

sed -i "/^use crate::module_info::/a use crate::module::{Finding, FindingKind, ModuleCtx, ModuleOutcome};" "$WORK"
sed -i 's|^use anyhow::Result;|use anyhow::{Context, Result};|' "$WORK"
sed -i 's|^use anyhow::{Result};|use anyhow::{Context, Result};|' "$WORK"
sed -i "s|pub async fn check(_target: \&str) -> CheckResult {|pub async fn check(_ctx: \&ModuleCtx) -> CheckResult {|" "$WORK"
sed -i "s|pub async fn check(target: \&str) -> CheckResult {|pub async fn check(ctx: \&ModuleCtx) -> CheckResult {\n    let target = match ctx.target.as_single() { Some(t) => t, None => return CheckResult::Error(\"check expects a single-host target\".into()) };|" "$WORK"
sed -i "s|pub async fn run(_target: \&str) -> Result<()> {|pub async fn run(_ctx: \&ModuleCtx) -> Result<ModuleOutcome> {\n    let mut outcome = ModuleOutcome::ok();|" "$WORK"
sed -i "s|pub async fn run(target: \&str) -> Result<()> {|pub async fn run(ctx: \&ModuleCtx) -> Result<ModuleOutcome> {\n    let target = ctx.target.as_single().context(\"${modname} requires a single-host target\")?;\n    let mut outcome = ModuleOutcome::ok();|" "$WORK"

python3 - "$WORK" <<'PYEOF'
import re, sys

fn = sys.argv[1]
txt = open(fn).read()

def find_matching_brace(s, open_idx):
    """Index of the '}' matching s[open_idx]=='{', skipping strings,
    chars, raw strings and comments. -1 if unbalanced."""
    depth = 0
    i = open_idx
    n = len(s)
    raw_end = None
    block = 0
    while i < n:
        if block:
            if s.startswith("/*", i):
                block += 1; i += 2; continue
            if s.startswith("*/", i):
                block -= 1; i += 2; continue
            i += 1; continue
        if raw_end is not None:
            if s.startswith(raw_end, i):
                i += len(raw_end); raw_end = None; continue
            i += 1; continue
        c = s[i]
        if s.startswith("//", i):
            j = s.find("\n", i)
            i = n if j == -1 else j
            continue
        if s.startswith("/*", i):
            block = 1; i += 2; continue
        if c == "r" and (i == 0 or not (s[i-1].isalnum() or s[i-1] == "_")):
            m = re.match(r'(?:br|cr|r)(#+)"|(?:br|cr|r)"', s[i:])
            if m:
                raw_end = '"' + "#" * len(m.group(1) or "")
                i += m.end(); continue
        if c == '"':
            i += 1
            while i < n and s[i] not in '"\n':
                i += 2 if s[i] == "\\" else 1
            if i < n and s[i] == '"':
                i += 1
            continue
        if c == "'":
            m = re.match(r"'(?:\\.|[^'\\\n])'", s[i:])
            if m:
                i += m.end(); continue
            i += 1; continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1

track_re = re.compile(
    r'(\s*)crate::workspace::track_host\(&([a-z_]+),\s*None,\s*Some\("([^"]+)"\)\)\.await;\s*$',
    re.MULTILINE,
)

def repl_track(m):
    indent = m.group(1)
    var = m.group(2)
    label = m.group(3)
    return (
        indent + 'crate::workspace::track_host(&' + var + ', None, Some("' + label + '")).await;\n'
        + indent + 'outcome.findings.push(Finding {\n'
        + indent + '    target: ' + var + '.clone(),\n'
        + indent + '    kind: FindingKind::Note,\n'
        + indent + '    message: format!("' + label + ' detected at {}", ' + var + '),\n'
        + indent + '    data: Some(serde_json::json!({\n'
        + indent + '        "host": ' + var + ',\n'
        + indent + '        "label": "' + label + '",\n'
        + indent + '    })),\n'
        + indent + '});'
    )

def nested_fn_spans(body):
    spans = []
    for nm in re.finditer(r'\bfn\s+\w+[^{;]*\{', body):
        o = body.index("{", nm.start())
        cl = find_matching_brace(body, o)
        if cl != -1:
            spans.append((o, cl + 1))
    return spans

def rewrite_outside(body, matches, build):
    spans = nested_fn_spans(body)
    out = []
    last = 0
    for pos, end, text in matches:
        if any(a <= pos < b for a, b in spans):
            continue
        out.append(body[last:pos])
        out.append(build(text))
        last = end
    out.append(body[last:])
    return "".join(out)

# Only `run` bodies that the sed pass above migrated to
# `-> Result<ModuleOutcome>` gain an `outcome` variable. Rewrite
# Ok(()) -> Ok(outcome) and track_host findings ONLY inside those bodies
# (and not inside nested fns there): a blanket rewrite corrupts every
# other `-> Result<()>` function in the file.
sig_re = re.compile(r'pub\s+async\s+fn\s+run\s*\([^)]*\)\s*->\s*Result<ModuleOutcome>\s*\{')
bodies = []
for m in sig_re.finditer(txt):
    open_idx = m.end() - 1
    close_idx = find_matching_brace(txt, open_idx)
    if close_idx != -1:
        bodies.append((open_idx, close_idx))

for start, end in reversed(bodies):
    body = txt[start:end + 1]
    body = rewrite_outside(
        body,
        [(m.start(), m.end(), m) for m in track_re.finditer(body)],
        repl_track,
    )
    body = rewrite_outside(
        body,
        [(m.start(), m.end(), m) for m in re.finditer(r'\bOk\(\(\)\)', body)],
        lambda m: "Ok(outcome)",
    )
    txt = txt[:start] + body + txt[end + 1:]

open(fn, "w").write(txt)
PYEOF

# Generic register macro update — handles any Category
python3 - "$WORK" <<'PYEOF'
import sys, re
fn = sys.argv[1]
txt = open(fn).read()
# Match: register_native_module!(... Category::X, "name"[, has_check]);
pat_check = re.compile(r'(crate::register_native_module!\(crate::module::Category::[A-Za-z]+,\s*"[^"]+"),\s*has_check\);')
txt = pat_check.sub(r'\1, native, has_check);', txt)
pat_nocheck = re.compile(r'(crate::register_native_module!\(crate::module::Category::[A-Za-z]+,\s*"[^"]+")\);')
def repl(m):
    if ', native' in m.group(0):
        return m.group(0)
    return m.group(1) + ', native);'
txt = pat_nocheck.sub(repl, txt)
open(fn, "w").write(txt)
PYEOF

if [ "$DRY_RUN" = "1" ]; then
    echo "  dry-run: diff for $f (original left untouched):"
    diff -u "$f" "$WORK" || { _rc=$?; [ "$_rc" -eq 1 ] || exit "$_rc"; }
    exit 0
fi

BACKUP="${f}.bak"
if [ -e "$BACKUP" ]; then
    BACKUP="${f}.bak.$(date +%Y%m%d%H%M%S)"
fi
cp -p "$f" "$BACKUP"
cat "$WORK" > "$f"
echo "  $f migrated (backup: $BACKUP)"
