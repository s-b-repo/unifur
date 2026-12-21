#!/usr/bin/env bash
# audit-bad-patterns.sh — run the docs/BAD_PATTERNS.md regex matrix against
# every .rs file under src/.
#
# Usage:
#   scripts/audit-bad-patterns.sh                # full report to stdout
#   scripts/audit-bad-patterns.sh --strict       # exit non-zero on any A/B/C/L/M/N/O hit
#   scripts/audit-bad-patterns.sh --section A    # run only one section
#   scripts/audit-bad-patterns.sh --files <list> # restrict to files listed
#   scripts/audit-bad-patterns.sh --counts-file <f>   # write per-pattern counts (TSV)
#   scripts/audit-bad-patterns.sh --baseline <f>      # fail only on NEW violations
#   scripts/audit-bad-patterns.sh --update-baseline <f>  # (re)write the baseline
#   scripts/audit-bad-patterns.sh --changed-from <ref>  # audit only files changed since <ref>
#   scripts/audit-bad-patterns.sh --strict-sections A,B,C  # override which sections gate
#   scripts/audit-bad-patterns.sh --file-baseline <f>   # per-file per-section gate
#   scripts/audit-bad-patterns.sh --update-file-baseline <f>
#   scripts/audit-bad-patterns.sh --drift-report <f>    # report UP/DOWN vs a baseline
#   scripts/audit-bad-patterns.sh --report <f>          # per-hit file:line report
#
# The `--report` file is TSV: <section>\t<file>\t<line>\t<pattern>\t<source text>.
# The CI workers turn each row into a GitHub annotation and a "BROKEN" list,
# so a banned pattern shows up inline on the diff instead of only as a count.
#
# Sections (from docs/BAD_PATTERNS.md):
#   A: Panicking error handling
#   B: Silent error swallowing
#   C: Lint suppression
#   D: Panic vectors (index/slice)
#   E: Numeric / unsafe
#   F: Async / blocking
#   G: Logging
#   H: HTTP layer
#   I: Iterator glitches
#   J: Style / secrets
#   L: Crypto
#   M: SQL & command injection
#   N: UB / concurrency
#   O: Performance
#   P: API hygiene
#
# Baseline mode is what CI uses: the repository already carries a large amount
# of legacy debt (e.g. `md5::compute` in fingerprinters, `"admin","admin"` in
# default credential lists, `as u32` casts). A plain --strict gate is red on
# day one and therefore useless. The baseline records the CURRENT count for
# every pattern; the gate then fails only when a count INCREASES, so the
# pipeline is green now and blocks new violations from then on.
#
# Wave 5 (external-audit patterns adapted to this tree): debug_assert /
# process::abort|exit / #[should_panic] and chained-unwrap combos (A);
# crate-level #![allow/deny], cfg_attr-evasion and allow(clippy::) (C);
# variable indexing, unguarded slicing without `&`, chained index and
# `while true` (D); u128/i128 casts, unsafe impl/extern and the FFI surface
# (libc::, #[repr(C)], #[link, c_void/CString/CStr) (E); blocking_lock and
# bare thread::sleep (F); raw pointers / ptr:: / from_raw_parts / NonNull /
# as_ptr-family / unchecked_ / mmap / pointer arithmetic / world-writable
# modes (N). Probes evaluated against this tree and deliberately NOT gated
# (counts and reasons in docs/BAD_PATTERNS.md): .ok(), .unwrap_or(_else),
# `_ => {}` / `_ => Err(` arms, loop{}, wildcard imports, /tmp/ paths,
# copy_from_slice, wrapping_add, OnceLock/LazyLock, HashMap, clone/into.
#
set -uo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT" || exit 1

STRICT=0
ONLY_SECTION=""
FILE_LIST=""
COUNTS_FILE=""
BASELINE_FILE=""
UPDATE_BASELINE=""
CHANGED_FROM=""
STRICT_SECTIONS_OVERRIDE=""
FILE_BASELINE=""
UPDATE_FILE_BASELINE=""
DRIFT_REPORT=""
REPORT_FILE=""

need_value() { # need_value <option> <value-or-empty>
    if [ -z "${2:-}" ]; then
        echo "error: option $1 requires a value" >&2
        exit 2
    fi
}

while [ $# -gt 0 ]; do
    case "$1" in
        --strict) STRICT=1; shift ;;
        --section) need_value "$1" "${2:-}"; ONLY_SECTION="$2"; shift 2 ;;
        --files) need_value "$1" "${2:-}"; FILE_LIST="$2"; shift 2 ;;
        --counts-file) need_value "$1" "${2:-}"; COUNTS_FILE="$2"; shift 2 ;;
        --baseline) need_value "$1" "${2:-}"; BASELINE_FILE="$2"; shift 2 ;;
        --update-baseline) need_value "$1" "${2:-}"; UPDATE_BASELINE="$2"; shift 2 ;;
        --changed-from) need_value "$1" "${2:-}"; CHANGED_FROM="$2"; shift 2 ;;
        --strict-sections) need_value "$1" "${2:-}"; STRICT_SECTIONS_OVERRIDE="$2"; shift 2 ;;
        --file-baseline) need_value "$1" "${2:-}"; FILE_BASELINE="$2"; shift 2 ;;
        --update-file-baseline) need_value "$1" "${2:-}"; UPDATE_FILE_BASELINE="$2"; shift 2 ;;
        --drift-report) need_value "$1" "${2:-}"; DRIFT_REPORT="$2"; shift 2 ;;
        --report) need_value "$1" "${2:-}"; REPORT_FILE="$2"; shift 2 ;;
        -h|--help) sed -n '/^# /p' "$0" | sed 's/^# \?//'; exit 0 ;;
        *) echo "unknown arg: $1" >&2; exit 2 ;;
    esac
done

if [ -n "$CHANGED_FROM" ]; then
    # Audit only the Rust files that changed since the given ref. Used by the
    # CI workers to hold NEW code to a stricter standard than the legacy
    # baseline: a PR may not introduce panics, swallowed errors or lint
    # suppressions, even though the repository as a whole still contains some.
    if ! git rev-parse --verify "$CHANGED_FROM" >/dev/null 2>&1; then
        echo "changed-from ref '$CHANGED_FROM' does not exist" >&2
        exit 2
    fi
    CHANGED_RS=$(git diff --name-only --diff-filter=ACMR "$CHANGED_FROM" HEAD -- '*.rs' 2>/dev/null || true)
    if [ -z "$CHANGED_RS" ]; then
        # Fall back to the working tree (covers a local run with uncommitted
        # changes, and a PR where the base is the merge target).
        CHANGED_RS=$(git diff --name-only --diff-filter=ACMR "$CHANGED_FROM" -- '*.rs' 2>/dev/null || true)
    fi
    ALL_RS=$(printf '%s\n' "$CHANGED_RS" | grep -v '^$' | grep -E '\.rs$' || true)
    if [ -z "$ALL_RS" ]; then
        echo "No Rust files changed since '$CHANGED_FROM' — nothing to audit."
        exit 0
    fi
    echo "Auditing $(printf '%s\n' "$ALL_RS" | wc -l | tr -d ' ') changed Rust file(s) since $CHANGED_FROM:"
    printf '%s\n' "$ALL_RS" | sed 's/^/  /'
    echo
elif [ -n "$FILE_LIST" ]; then
    if [ ! -f "$FILE_LIST" ]; then
        echo "file list $FILE_LIST does not exist" >&2
        exit 2
    fi
    ALL_RS=$(cat "$FILE_LIST")
else
    ALL_RS=$(find src -name "*.rs" -type f)
fi
N_FILES=$(echo "$ALL_RS" | grep -c . || true)
# Array form of the newline-separated list, for quoted expansion everywhere
# a file list is consumed (unquoted $ALL_RS word-splits and glob-expands).
ALL_RS_ARR=()
while IFS= read -r _f; do
    [ -n "$_f" ] && ALL_RS_ARR+=("$_f")
done <<< "$ALL_RS"
unset _f

# ----------------------------------------------------------------------------
# The corpus the patterns are matched against.
#
# EVERYTHING is reported — test modules included, and the totals, counts
# file and baselines still count every hit. The STRICT verdict (only)
# counts production-code hits: not test targets/modules, and not pattern
# text appearing only inside a string or comment. The sanctioned exemption
# is the `// audit-allow: <reason>` marker — a reason is required — on the
# hit line itself or on the standalone comment line directly above it (the
# placement rustfmt leaves alone on long lines), visible in the source.
# ----------------------------------------------------------------------------
CORPUS=$(mktemp)
trap 'rm -f "$CORPUS"' EXIT

if [ "${#ALL_RS_ARR[@]}" -gt 0 ]; then
    if command -v python3 >/dev/null 2>&1; then
        # Waived lines are dropped here so totals/baselines agree with the
        # strict classifier: a same-line `// audit-allow: <reason>` waives
        # its line, and a standalone such comment waives the line below it.
        # Unreadable files (e.g. named in a --files list) warn on stderr.
        python3 - "${ALL_RS_ARR[@]}" > "$CORPUS" <<'PY'
import pathlib, re, sys

waiver = re.compile(r'// audit-allow:\s*\S')
out = sys.stdout.buffer
for path in sys.argv[1:]:
    try:
        lines = pathlib.Path(path).read_text(errors="surrogateescape").splitlines()
    except OSError as e:
        print(f"warning: cannot read {path}: {e}", file=sys.stderr)
        continue
    prev_waiver = False
    for line in lines:
        waived = bool(waiver.search(line)) or prev_waiver
        if not waived:
            out.write((line + "\n").encode("utf-8", "surrogateescape"))
        prev_waiver = re.match(r'\s*//\s*audit-allow:\s*\S', line) is not None
PY
        _builder_status=$?
        if [ "$_builder_status" -ne 0 ]; then
            echo "error: corpus builder failed (exit $_builder_status); refusing to audit an empty corpus" >&2
            exit 1
        fi
    else
        cat "${ALL_RS_ARR[@]}" > "$CORPUS" || true
    fi
else
    : > "$CORPUS"
fi

# ---- pattern arrays ------------------------------------------------------

A=(  # Panicking error handling
    '\.unwrap\(\)'  '\.expect\('  '\.unwrap_or_default\(\)'
    '\.parse\(\)\.unwrap\(\)'  '\.parse::<[^>]+>\(\)\.unwrap\(\)'
    '\.try_into\(\)\.unwrap\(\)'
    '\.first\(\)\.unwrap\(\)'  '\.last\(\)\.unwrap\(\)'
    '\.next\(\)\.unwrap\(\)'
    '\.iter\(\)\.[a-z_]+\([^)]*\)\.unwrap\(\)'
    '\.chars\(\)\.next\(\)\.unwrap\(\)'
    '\.split\([^)]*\)\.next\(\)\.unwrap\(\)'
    '\.position\([^)]*\)\.unwrap\(\)'
    '\.iter\(\)\.find\([^)]*\)\.unwrap\(\)'
    '\.read_to_string\([^)]*\)\.unwrap\(\)'
    '\.lock\(\)\.unwrap\(\)'
    '\.expect_err\('  '\.unwrap_err\('
    'panic!\('  'unreachable!\('  'todo!\('  'unimplemented!\('
    '\bassert!\('  '\bassert_eq!\('  '\bassert_ne!\('
    '\bdebug_assert!\('  '\bdebug_assert_eq!\('  '\bdebug_assert_ne!\('
    '\bprocess::(abort|exit)\('  '#\[should_panic'
    '\.join\([^)]*\)\.unwrap\(\)'  '\.pop\(\)\.unwrap\(\)'
    '\.to_str\(\)\.unwrap\(\)'
    'from_utf8\([^)]*\)\.unwrap\(\)'
    '\.remove\([^)]*\)\.unwrap\(\)'
)
B=(  # Silent error swallowing
    'Err\(_\)'  'Err\(_[a-zA-Z]\w*\)'  'if let Err\(_'
    'if let Ok\('  'let\s+_\s*='  'let\s+_[a-zA-Z]\w*\s*=.*\.await'
    '\.map_err\(\|_\|'  '\.or_else\(\|_\|'
    '\.to_str\(\)\.ok\(\)'  '\.json\([^)]*\)\.await\.ok\(\)'
    '\.send\(\)\.await\.ok\(\)'  '\.text\(\)\.await\.ok\(\)'
    # B10: underscore-prefixed function parameter (bypass unused-parameter warning)
    'fn\s+\w+\([^)]*\b_\w+\s*:\s*[^)]*\)'
    # B11: underscore-prefixed variable binding (bypass unused-variable warning)
    'let\s+_\w+\s*='
)
C=(  # Lint suppression
    '#\[allow\('  '#\[deny\('  '#\[ignore\b'
    '#!\[allow\('  '#!\[deny\('
    '#!?\[cfg_attr\([^)]*allow\('
    'allow\(clippy::'
)
D=(  # Panic vectors (index/slice)
    '\b[a-zA-Z_]\w*\[[0-9]+\][^=]'
    '\&[a-zA-Z_]\w*\[\.\.\w+\]'
    '\&[a-zA-Z_]\w*\[\w+\.\.\]'
    '\&[a-zA-Z_]\w*\[\w+\.\.\w+\]'
    '\.split_at\('  '\.chars\(\)\.nth\('
    '\b[a-zA-Z_]\w*\[[a-zA-Z_]\w*\]'
    '\b[a-zA-Z_]\w*\[\.\.\w+\]'
    '\b[a-zA-Z_]\w*\[\w+\.\.\]'
    '\b[a-zA-Z_]\w*\[\w+\.\.\w+\]'
    '\]\[[a-zA-Z_]\w*\]'  '\)\[[a-zA-Z_]\w*\]'
    '\bwhile\s+true\b'
)
E=(  # Numeric / unsafe
    '\bas\s+u8\b'  '\bas\s+i8\b'
    '\bas\s+u16\b'  '\bas\s+i16\b'
    '\bas\s+u32\b'  '\bas\s+i32\b'
    '\bas\s+u64\b'  '\bas\s+i64\b'
    '\bas\s+usize\b'  '\bas\s+isize\b'
    '\bas\s+f32\b'  '\bas\s+f64\b'
    '\bas\s+\*const\b'  '\bas\s+\*mut\b'
    '\btransmute\('  '\bextern\s+"C"'
    '\bunsafe\s*\{'  '\bunsafe\s+fn\b'
    '\bas\s+u128\b'  '\bas\s+i128\b'
    '\bunsafe\s+impl\b'  '\bunsafe\s+extern\b'
    'libc::'  '#\[repr\(C\)\]'  '#\[link'
    '\bc_void\b'  '\bCString\b'  '\bCStr\b'
)
F=(  # Async / blocking
    'std::thread::sleep'  'std::process::Command'
    'std::fs::File'  'std::fs::read\b'  'std::fs::write\b'
    'std::net::TcpStream'  'std::net::UdpSocket'  'std::io::stdin'
    '\.blocking_lock\('  'thread::sleep\('
)
G=(  # Logging
    '\bdbg!\('
    'format!\(.*"\{:\?\}".*\b[eE]rr\b'
    '\.context\(""\)'  '\.context\("\?"\)'
)
H=(  # HTTP layer
    'reqwest::Client::new\(\)'  'reqwest::Client::builder\(\)'
    '\.send\(\)\.await\?[^.]'  '\.text\(\)\.await\?[^.]'
    'format!\("\{:\?\}", \w+\)\.contains\('
)
I=(  # Iterator glitches
    '\.collect::<Result<Vec<_>,\s*_>>\(\)\.unwrap'
    '\.zip\([^)]*\)\.unwrap'
)
J=(  # Style / secrets
    '== ""'  '\.len\(\) == 0'  '\.len\(\) > 0'
    'String::from\(format!'
    '\.clone\(\)\s*\.clone'  '\.to_string\(\)\s*\.to_string'
    'XXXXXX|TODO|FIXME|HACK\b'  '\bXXX\b'
    '\.to_owned\(\)\s*\.to_owned'
    'Bearer\s+[A-Za-z0-9_.-]{40,}'
    'sk-[A-Za-z0-9]{20,}'  'AKIA[A-Z0-9]{16}'
    '"admin"\s*,\s*"admin"'  '"root"\s*,\s*"root"'
    'Box<dyn'
    # J7: underscore import to bypass unused_crate_dependencies
    'use\s+\w+\s+as\s+_;'
    # J8: extern crate in edition 2024 to bypass unused-dep warning
    '^extern\s+crate\s+'
    # J9: &*format!(...) temporary drop — creates dangling reference
    '&\*format!\('
)
L=(  # Crypto
    '\bmd5::compute\b|\bmd5::Md5\b'
    '\bsha1::Sha1\b|use sha1::'
    '\bdes::Des\b|\b3des\b|TripleDES'
    'rand::thread_rng\(\)'  'rand::random\(\)'
    '\bRC4\b|rc4::'  'aes_128_ecb|aes-128-ecb|Ecb'
)
M=(  # Injection
    'format!\("SELECT[^"]*\{'  'format!\("INSERT[^"]*\{'
    'format!\("UPDATE[^"]*\{'  'format!\("DELETE[^"]*\{'
    'std::process::Command::new\("/bin/sh"\)'
    'std::process::Command::new\("sh"\)'
    '\.arg\("-c"\).*format!'
)
N=(  # UB / concurrency
    '\bstatic\s+mut\b'  'std::mem::transmute'  'std::mem::forget'
    'std::mem::uninitialized'  'std::mem::zeroed'
    'std::ptr::read'  'std::ptr::write'
    'Result<\(\), String>'  'Result<.*,\s*String>'
    '\bManuallyDrop\b'  '\bMaybeUninit\b'  '\bzeroed\(\)'
    '\bptr::'  '\*\s*(mut|const)\s'  'from_raw_parts'
    '\bNonNull\b'  '\.as_ptr\(\)'  '\.as_mut_ptr\(\)'  '\.as_raw_fd\(\)'
    'Box::from_raw'  'into_raw\('  'copy_nonoverlapping'
    'from_utf8_unchecked'  '\bunchecked_'
    'Mmap(Mut)?::map'  'munmap|mprotect|msync|madvise'
    '\.offset\('  '\.mode\(0o777\)'
)
O=(  # Performance
    '\.iter\(\)\.count\(\)'  '\.collect::<\(\)>\(\)'
    '\.iter\(\)\.map\(\|\w+\|\s*\w+\.clone\(\)\)\s*\.collect'
    '\.to_string\(\)\.as_str\(\)'
    'Vec::with_capacity\(0\)'  'String::with_capacity\(0\)'
    'Regex::new\(.*\)\.unwrap'
    'Box::new\(.*Box::new'
)
P=(  # API hygiene
    '\bpub\s+const\s+\w+\s*:\s*&str\s*=\s*"http'
    '#\[derive\(Debug\)\][^a-z]*pub\s+struct\s+\w+\s*\{[^}]*[Pp]assword'
    '#\[derive\(Debug\)\][^a-z]*pub\s+struct\s+\w+\s*\{[^}]*[Ss]ecret'
    '#\[derive\(Debug\)\][^a-z]*pub\s+struct\s+\w+\s*\{[^}]*[Tt]oken'
)

declare -A SECTION_DESC
SECTION_DESC[A]="Panicking error handling"
SECTION_DESC[B]="Silent error swallowing"
SECTION_DESC[C]="Lint suppression"
SECTION_DESC[D]="Panic vectors (index/slice)"
SECTION_DESC[E]="Numeric / unsafe"
SECTION_DESC[F]="Async / blocking"
SECTION_DESC[G]="Logging"
SECTION_DESC[H]="HTTP layer"
SECTION_DESC[I]="Iterator glitches"
SECTION_DESC[J]="Style / secrets"
SECTION_DESC[L]="Crypto"
SECTION_DESC[M]="SQL & command injection"
SECTION_DESC[N]="UB / concurrency"
SECTION_DESC[O]="Performance"
SECTION_DESC[P]="API hygiene"

STRICT_SECTIONS=(A B C L M N O)

# `--strict-sections A,B,C` overrides the gating set. The CI workers use this
# to hold NEW code to a stricter bar than the legacy baseline: panics (A),
# swallowed errors (B) and lint suppressions (C) are never acceptable in
# fresh code, whereas L/M/N/O are domain-legitimate inside exploit modules
# (md5 for JA3 fingerprints, RC4 for legacy protocols, and so on).
if [ -n "$STRICT_SECTIONS_OVERRIDE" ]; then
    IFS=',' read -r -a STRICT_SECTIONS <<< "$STRICT_SECTIONS_OVERRIDE"
fi

GRAND_TOTAL=0
GRAND_PATTERNS=0
GRAND_PATTERNS_HIT=0
STRICT_HITS=0
COUNTS_TSV=""

run_section() {
    local label="$1"; shift
    local arr=("$@")
    local total=0
    local prod_total=0
    local hit_pats=0
    local pats=${#arr[@]}
    GRAND_PATTERNS=$((GRAND_PATTERNS + pats))
    declare -a lines
    for p in "${arr[@]}"; do
        local c
        c=$(grep -hE "$p" "$CORPUS" 2>/dev/null \
            | grep -vE '^\s*//' \
            | grep -vE '// audit-allow:[[:space:]]*[^[:space:]]' \
            | wc -l)
        # Machine-readable per-pattern count (section<TAB>pattern<TAB>count).
        COUNTS_TSV="${COUNTS_TSV}${label}	${p}	${c}
"
        # Detailed per-hit collection (for --report and the production-code
        # classification below) happens once in the pre-pass before the
        # section loop; this loop only aggregates the corpus counts.
        if [ "$c" -gt 0 ]; then
            total=$((total + c))
            if [ "${PROD_FALLBACK:-0}" = "1" ]; then
                prod_total=$((prod_total + c))
            else
                prod_total=$((prod_total + ${PROD_COUNTS["$label|$p"]:-0}))
            fi
            hit_pats=$((hit_pats + 1))
            GRAND_PATTERNS_HIT=$((GRAND_PATTERNS_HIT + 1))
            lines+=("    [$c] /$p/")
        fi
    done
    GRAND_TOTAL=$((GRAND_TOTAL + total))
    SECTION_PROD=$prod_total
    printf "  %-2s %-32s : %5d hits (%5d prod) across %2d/%-2d patterns\n" \
        "$label" "${SECTION_DESC[$label]}" "$total" "$prod_total" "$hit_pats" "$pats"
    [ "$total" -gt 0 ] && printf "%s\n" "${lines[@]}"

    local s
    for s in "${STRICT_SECTIONS[@]}"; do
        if [ "$s" = "$label" ]; then
            STRICT_HITS=$((STRICT_HITS + prod_total))
            break
        fi
    done
}

per_file_gate() {
    # --- per-file baseline gate -------------------------------------------------
    # The aggregate baseline compares PER-PATTERN totals, so a fix in one file can
    # mask a new violation in another (net zero). This mode compares PER-FILE
    # PER-SECTION counts instead, which closes that hole: every file is held to
    # its own recorded number.
    #
    # Format: <file>\t<section>\t<count>
    if [ -n "$FILE_BASELINE" ] || [ -n "$UPDATE_FILE_BASELINE" ]; then
        # Join a section's patterns into ONE ERE alternation.
        #
        # The separator must be '|', not the default IFS character (space):
        # a space-joined string would be word-split by the shell and grep
        # would receive the extra words as FILE arguments instead of part of
        # the pattern.
        join_patterns() {
            local IFS='|'
            echo "$*"
        }
        declare -A SECTION_PATTERNS
        SECTION_PATTERNS[A]="$(join_patterns "${A[@]}")"
        SECTION_PATTERNS[B]="$(join_patterns "${B[@]}")"
        SECTION_PATTERNS[C]="$(join_patterns "${C[@]}")"
        SECTION_PATTERNS[D]="$(join_patterns "${D[@]}")"
        SECTION_PATTERNS[E]="$(join_patterns "${E[@]}")"
        SECTION_PATTERNS[F]="$(join_patterns "${F[@]}")"
        SECTION_PATTERNS[G]="$(join_patterns "${G[@]}")"
        SECTION_PATTERNS[H]="$(join_patterns "${H[@]}")"
        SECTION_PATTERNS[I]="$(join_patterns "${I[@]}")"
        SECTION_PATTERNS[J]="$(join_patterns "${J[@]}")"
        SECTION_PATTERNS[L]="$(join_patterns "${L[@]}")"
        SECTION_PATTERNS[M]="$(join_patterns "${M[@]}")"
        SECTION_PATTERNS[N]="$(join_patterns "${N[@]}")"
        SECTION_PATTERNS[O]="$(join_patterns "${O[@]}")"
        SECTION_PATTERNS[P]="$(join_patterns "${P[@]}")"

        # Which sections are compared. Defaults to the strict set; override with
        # --strict-sections.
        COMPARE_SECTIONS=("${STRICT_SECTIONS[@]}")

        FILE_TSV=""
        while IFS= read -r f; do
            [ -z "$f" ] && continue
            [ -f "$f" ] || continue
            for s in "${COMPARE_SECTIONS[@]}"; do
                pats="${SECTION_PATTERNS[$s]}"
                [ -z "$pats" ] && continue
                # Per-file counts honor same-line waivers only (the corpus
                # and classifier also honor preceding-line waivers); the
                # file baseline is regenerated under this same rule.
                c=$(grep -hE "$pats" "$f" 2>/dev/null \
                    | grep -vE '^\s*//' \
                    | grep -vE '// audit-allow:[[:space:]]*[^[:space:]]' \
                    | wc -l)
                FILE_TSV="${FILE_TSV}${f}	${s}	${c}
"
            done
        done <<< "$ALL_RS"

        if [ -n "$UPDATE_FILE_BASELINE" ]; then
            {
                echo "# per-file bad-pattern baseline"
                echo "# Generated by scripts/audit-bad-patterns.sh --update-file-baseline"
                echo "# Format: <file>\t<section>\t<count>"
                echo "#"
                echo "# Each file is held to its OWN count, so fixing a violation in"
                echo "# one file cannot mask a new violation in another."
                printf '%s' "$FILE_TSV"
            } > "$UPDATE_FILE_BASELINE"
            echo "  Per-file baseline written: $UPDATE_FILE_BASELINE"
            exit 0
        fi

        if [ ! -f "$FILE_BASELINE" ]; then
            echo "  RESULT                  : FAIL — per-file baseline '$FILE_BASELINE' not found"
            exit 1
        fi

        declare -A FBASE=()
        while IFS=$'\t' read -r f s c; do
            case "$f" in ''|\#*) continue ;; esac
            FBASE["${f}|${s}"]="$c"
        done < "$FILE_BASELINE"

        file_regressions=0
        while IFS=$'\t' read -r f s c; do
            case "$f" in ''|\#*) continue ;; esac
            key="${f}|${s}"
            if [ -z "${FBASE[$key]+present}" ]; then
                # A file that is not in the baseline at all (new file, or a
                # section newly compared) must be clean.
                if [ "$c" -gt 0 ]; then
                    echo "  NEW VIOLATION [$s] $f : $c hit(s) (file not in per-file baseline)"
                    file_regressions=$((file_regressions + 1))
                fi
                continue
            fi
            base_c="${FBASE[$key]}"
            if [ "$c" -gt "$base_c" ]; then
                echo "  REGRESSION [$s] $f : $base_c -> $c"
                file_regressions=$((file_regressions + 1))
            fi
        done <<< "$FILE_TSV"

        # Files that disappeared from the tree are ignored — their baseline
        # entries simply never match.
        if [ "$file_regressions" -gt 0 ]; then
            echo "  RESULT                  : FAIL — $file_regressions per-file regression(s)"
            exit 1
        fi
        echo "  RESULT                  : PASS — no per-file regressions"
        exit 0
    fi
}

# The per-file gate answers a different question than the aggregate one,
# and it does not need the full pattern sweep — dispatch to it early so
# it stays fast.
if [ -n "$FILE_BASELINE" ] || [ -n "$UPDATE_FILE_BASELINE" ]; then
    per_file_gate
    exit $?
fi

echo "============================================================"
echo "  BAD-PATTERN AUDIT"
echo "  $N_FILES file(s) under audit"
echo "============================================================"
echo

if [ -z "$ONLY_SECTION" ]; then
    SECTIONS=(A B C D E F G H I J L M N O P)
else
    SECTIONS=("$ONLY_SECTION")
fi

# --- production-code classification (for --strict) ---------------------------
# Every hit is still reported and counted in the totals/counts/baselines.
# For the STRICT verdict only, a hit must additionally be production code:
# not in a test target (tests/, examples/, a tests.rs module file), not
# inside a #[cfg(test)] module, and not merely pattern text inside a string
# or comment. Hits are collected once here (the same TSV --report writes,
# truncated first so reruns cannot duplicate rows) and classified by a
# python pass that blanks strings/comments and tracks #[cfg(test)] regions.
INTERNAL_HITS=$(mktemp) || exit 1
PROD_TSV=$(mktemp) || exit 1
trap 'rm -f "$CORPUS" "$INTERNAL_HITS" "$PROD_TSV"' EXIT
declare -A PROD_COUNTS=()
PROD_FALLBACK=0
CUR_PATTERNS=()

patterns_for() { # patterns_for <section> -> CUR_PATTERNS
    case "$1" in
        A) CUR_PATTERNS=("${A[@]}") ;;
        B) CUR_PATTERNS=("${B[@]}") ;;
        C) CUR_PATTERNS=("${C[@]}") ;;
        D) CUR_PATTERNS=("${D[@]}") ;;
        E) CUR_PATTERNS=("${E[@]}") ;;
        F) CUR_PATTERNS=("${F[@]}") ;;
        G) CUR_PATTERNS=("${G[@]}") ;;
        H) CUR_PATTERNS=("${H[@]}") ;;
        I) CUR_PATTERNS=("${I[@]}") ;;
        J) CUR_PATTERNS=("${J[@]}") ;;
        L) CUR_PATTERNS=("${L[@]}") ;;
        M) CUR_PATTERNS=("${M[@]}") ;;
        N) CUR_PATTERNS=("${N[@]}") ;;
        O) CUR_PATTERNS=("${O[@]}") ;;
        P) CUR_PATTERNS=("${P[@]}") ;;
        *) echo "unknown section: $1" >&2; exit 2 ;;
    esac
}

if [ "${#ALL_RS_ARR[@]}" -gt 0 ]; then
    for s in "${SECTIONS[@]}"; do
        patterns_for "$s"
        for p in "${CUR_PATTERNS[@]}"; do
            grep -HnE "$p" "${ALL_RS_ARR[@]}" 2>/dev/null \
                | grep -vE '^[^:]*:[0-9]+:\s*//' \
                | grep -vE '// audit-allow:[[:space:]]*[^[:space:]]' \
                | while IFS= read -r hit; do
                    f="${hit%%:*}"
                    rest="${hit#*:}"
                    ln="${rest%%:*}"
                    text="${rest#*:}"
                    printf '%s\t%s\t%s\t%s\t%s\n' \
                        "$s" "$f" "$ln" "$p" "$text" >> "$INTERNAL_HITS"
                done
        done
    done
fi

# With python3 the classifier rewrites REPORT_FILE filtered to unwaived
# hits; without it (or with no files) fall back to the raw collected hits.
if [ -n "$REPORT_FILE" ] && { ! command -v python3 >/dev/null 2>&1 || [ "${#ALL_RS_ARR[@]}" -eq 0 ]; }; then
    : > "$REPORT_FILE"
    cat "$INTERNAL_HITS" >> "$REPORT_FILE"
fi

if [ "${#ALL_RS_ARR[@]}" -gt 0 ] && command -v python3 >/dev/null 2>&1; then
    python3 - "$INTERNAL_HITS" "${REPORT_FILE:-/dev/null}" > "$PROD_TSV" <<'PY'
import pathlib, re, sys

hits_path = sys.argv[1]
kept_path = sys.argv[2] if len(sys.argv) > 2 else None

def code_only(text):
    """Blank strings/chars/raw-strings/comments, preserving newlines, so a
    line's remaining text is its code. State carries across lines (block
    comments and raw strings can span lines)."""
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

def test_intervals(code_lines):
    """Line ranges inside #[cfg(test)] mod blocks (brace-depth tracked on
    code-only lines, so braces in strings/comments do not count)."""
    regions = []
    depth = 0
    pending = False
    in_test = False
    region_start = None
    base = 0
    for idx, code in enumerate(code_lines, 1):
        if not in_test and re.search(r'#\[cfg\(test\b', code):
            pending = True
        if pending and re.search(r'\bmod\s+\w+', code) and "{" in code:
            in_test = True; pending = False; region_start = idx; base = depth
        depth += code.count("{") - code.count("}")
        if in_test and idx > region_start and depth <= base:
            regions.append((region_start, idx - 1)); in_test = False
    if in_test:
        regions.append((region_start, len(code_lines)))
    return regions

cache = {}

def analyse(path):
    if path in cache:
        return cache[path]
    p = pathlib.Path(path)
    parts = p.parts
    whole_test = (
        "tests" in parts or "examples" in parts or p.name == "tests.rs"
    )
    try:
        text = p.read_text(errors="replace")
        code_lines = code_only(text).splitlines()
        raw_lines = text.splitlines()
    except OSError:
        code_lines = []
        raw_lines = []
    result = (code_lines, test_intervals(code_lines), whole_test, raw_lines)
    cache[path] = result
    return result

pat_cache = {}

def matches_code(pattern, line):
    rx = pat_cache.get(pattern, None)
    if rx is None and pattern not in pat_cache:
        try:
            rx = re.compile(pattern)
        except re.error:
            rx = False
        pat_cache[pattern] = rx
    if rx is False:
        return True  # untranslatable ERE: count as code (conservative)
    return rx.search(line) is not None

counts = {}
kept = []
with open(hits_path, errors="replace") as fh:
    for raw in fh:
        parts = raw.rstrip("\n").split("\t", 4)
        if len(parts) < 5:
            continue
        section, fname, lineno, pattern, _text = parts
        key = (section, pattern)
        counts.setdefault(key, 0)
        try:
            ln = int(lineno)
        except ValueError:
            continue
        code_lines, intervals, whole_test, raw_lines = analyse(fname)
        # A standalone waiver comment on the line above waives this hit
        # (same-line waivers were already filtered during collection).
        if (
            1 < ln <= len(raw_lines)
            and re.match(r'\s*//\s*audit-allow:\s*\S', raw_lines[ln - 2]) is not None
        ):
            continue
        kept.append(raw.rstrip("\n"))
        if whole_test:
            continue
        if any(a <= ln <= b for a, b in intervals):
            continue
        code_line = code_lines[ln - 1] if 0 < ln <= len(code_lines) else ""
        if matches_code(pattern, code_line):
            counts[key] += 1

for (section, pattern), c in sorted(counts.items()):
    print(section + "\t" + pattern + "\t" + str(c))

if kept_path:
    with open(kept_path, "w", errors="replace") as out:
        for row in kept:
            out.write(row + "\n")
PY
    _classifier_status=$?
    if [ "$_classifier_status" -ne 0 ]; then
        echo "error: production-code classifier failed (exit $_classifier_status); refusing a vacuous strict verdict" >&2
        exit 1
    fi
    while IFS=$'\t' read -r _s _p _c; do
        [ -n "$_s" ] && PROD_COUNTS["$_s|$_p"]="$_c"
    done < "$PROD_TSV"
elif [ "${#ALL_RS_ARR[@]}" -gt 0 ]; then
    echo "note: python3 not found: --strict counts every hit (previous behaviour)" >&2
    PROD_FALLBACK=1
fi

for s in "${SECTIONS[@]}"; do
    case "$s" in
        A) run_section A "${A[@]}" ;;
        B) run_section B "${B[@]}" ;;
        C) run_section C "${C[@]}" ;;
        D) run_section D "${D[@]}" ;;
        E) run_section E "${E[@]}" ;;
        F) run_section F "${F[@]}" ;;
        G) run_section G "${G[@]}" ;;
        H) run_section H "${H[@]}" ;;
        I) run_section I "${I[@]}" ;;
        J) run_section J "${J[@]}" ;;
        L) run_section L "${L[@]}" ;;
        M) run_section M "${M[@]}" ;;
        N) run_section N "${N[@]}" ;;
        O) run_section O "${O[@]}" ;;
        P) run_section P "${P[@]}" ;;
        *) echo "unknown section: $s" >&2; exit 2 ;;
    esac
    echo
done

echo "============================================================"
echo "  TOTALS"
echo "============================================================"
echo "  Patterns scanned       : $GRAND_PATTERNS"
echo "  Patterns with hits     : $GRAND_PATTERNS_HIT"
echo "  Total hit lines        : $GRAND_TOTAL"
echo "  Strict prod-code (A/B/C/L/M/N/O) : $STRICT_HITS"

# --- machine-readable output ------------------------------------------------
if [ -n "$COUNTS_FILE" ]; then
    printf '%s' "$COUNTS_TSV" > "$COUNTS_FILE"
    echo "  Counts file            : $COUNTS_FILE"
fi

if [ -n "$UPDATE_BASELINE" ]; then
    {
        echo "# bad-pattern baseline"
        echo "# Generated by scripts/audit-bad-patterns.sh --update-baseline"
        echo "# Format: <section>\t<pattern>\t<count>"
        echo "#"
        echo "# The CI gate fails only when a count INCREASES above the value"
        echo "# recorded here. Lower it whenever you fix a violation — that is"
        echo "# how legacy debt is paid down without the gate going green-blind."
        printf '%s' "$COUNTS_TSV"
    } > "$UPDATE_BASELINE"
    echo "  Baseline written       : $UPDATE_BASELINE"
    exit 0
fi

# --- baseline gate ----------------------------------------------------------
if [ -n "$BASELINE_FILE" ]; then
    if [ ! -f "$BASELINE_FILE" ]; then
        echo "  RESULT                  : FAIL — baseline file '$BASELINE_FILE' not found"
        exit 1
    fi
    regressions=0
    # Load baseline and current counts into associative arrays keyed by
    # "<section>|<pattern>". Deliberately avoids awk: the patterns contain
    # backslash escapes and unescaped '|' alternations, which awk mangles
    # (and warns about) when used as string literals.
    declare -A base_counts=()
    declare -A cur_counts=()
    while IFS=$'\t' read -r b_section b_pattern b_count; do
        case "$b_section" in ''|\#*) continue ;; esac
        base_counts["${b_section}|${b_pattern}"]="$b_count"
    done < "$BASELINE_FILE"
    while IFS=$'\t' read -r c_section c_pattern c_count; do
        case "$c_section" in ''|\#*) continue ;; esac
        cur_counts["${c_section}|${c_pattern}"]="$c_count"
    done <<< "$COUNTS_TSV"

    # A pattern whose count INCREASED is a regression.
    for key in "${!base_counts[@]}"; do
        b_count="${base_counts[$key]}"
        current="${cur_counts[$key]:-0}"
        if [ "$current" -gt "$b_count" ]; then
            echo "  REGRESSION [$key] : $b_count -> $current"
            regressions=$((regressions + 1))
        fi
    done

    # A pattern that is not in the baseline at all is a brand-new violation.
    for key in "${!cur_counts[@]}"; do
        c_count="${cur_counts[$key]}"
        [ "$c_count" -eq 0 ] && continue
        if [ -z "${base_counts[$key]+present}" ]; then
            echo "  NEW VIOLATION [$key] : $c_count hit(s) not in baseline"
            regressions=$((regressions + 1))
        fi
    done

    if [ "$regressions" -gt 0 ]; then
        echo "  RESULT                  : FAIL — $regressions new violation(s) vs baseline"
        exit 1
    fi
    echo "  RESULT                  : PASS — no regressions vs baseline"
    exit 0
fi

# --- baseline drift report ----------------------------------------------------
# Compare the current counts against a baseline and report the direction of
# every change:
#   UP   — a pattern gained hits. New violations; the CI gate should have
#          blocked them. If this shows up on the nightly run, the gate is not
#          covering that path.
#   DOWN — a pattern lost hits. Legacy debt was paid down, so the baseline
#          can be tightened with --update-baseline.
#
# Exits 1 if anything went UP, 0 otherwise.
if [ -n "$DRIFT_REPORT" ]; then
    if [ ! -f "$DRIFT_REPORT" ]; then
        echo "  RESULT                  : FAIL — baseline file '$DRIFT_REPORT' not found"
        exit 1
    fi
    declare -A d_base=()
    declare -A d_cur=()
    while IFS=$'\t' read -r b_section b_pattern b_count; do
        case "$b_section" in ''|\#*) continue ;; esac
        d_base["${b_section}|${b_pattern}"]="$b_count"
    done < "$DRIFT_REPORT"
    while IFS=$'\t' read -r c_section c_pattern c_count; do
        case "$c_section" in ''|\#*) continue ;; esac
        d_cur["${c_section}|${c_pattern}"]="$c_count"
    done <<< "$COUNTS_TSV"

    up=0
    down=0
    for key in "${!d_base[@]}"; do
        b_count="${d_base[$key]}"
        current="${d_cur[$key]:-0}"
        if [ "$current" -gt "$b_count" ]; then
            echo "  UP    [$key] : $b_count -> $current"
            up=$((up + 1))
        elif [ "$current" -lt "$b_count" ]; then
            echo "  DOWN  [$key] : $b_count -> $current   (baseline can be tightened)"
            down=$((down + 1))
        fi
    done
    # Patterns that are not in the baseline at all are new violations.
    for key in "${!d_cur[@]}"; do
        c_count="${d_cur[$key]}"
        [ "$c_count" -eq 0 ] && continue
        if [ -z "${d_base[$key]+present}" ]; then
            echo "  UP    [$key] : 0 -> $c_count   (not in baseline)"
            up=$((up + 1))
        fi
    done
    echo "  DRIFT SUMMARY           : $up up, $down down"
    if [ "$up" -gt 0 ]; then
        echo "  RESULT                  : DRIFT — $up pattern(s) gained hits"
        exit 1
    fi
    echo "  RESULT                  : DRIFT — no increases ($down pattern(s) can be tightened)"
    exit 0
fi

if [ "$STRICT" = "1" ] && [ "$STRICT_HITS" -gt 0 ]; then
    echo "  RESULT                  : STRICT FAILURE — fix before merge"
    exit 1
fi
echo "  RESULT                  : informational only (use --strict to gate)"
