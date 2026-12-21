#!/usr/bin/env bash
# =============================================================================
# annotate-findings.sh — turn audit findings into GitHub annotations
#
# Usage:
#   scripts/annotate-findings.sh <findings.tsv> [title]
#
# Input: TSV with five columns
#   <section>\t<file>\t<line>\t<pattern>\t<source text>
#
# Output:
#   - one GitHub workflow-command annotation per finding, so the finding
#     appears INLINE on the pull-request diff next to the offending line
#   - a "BROKEN" section appended to $GITHUB_STEP_SUMMARY (when set)
#
# A finding in a strict section (A: panics, B: swallowed errors, C: lint
# suppression) is an ERROR annotation: it means the code can crash, hide a
# failure, or silence a lint. Everything else is a WARNING annotation.
#
# Exit status: 0 once annotations are emitted — the annotation step is a
# report, not a gate (the gates are `--baseline` / `--file-baseline`). A
# missing or unreadable findings file is a usage error (exit 2), never a
# silently-passing step.
# =============================================================================
set -uo pipefail

FINDINGS="${1:-}"
TITLE="${2:-BROKEN}"
SUMMARY_FILE="${GITHUB_STEP_SUMMARY:-}"

if [ -z "$FINDINGS" ] || [ ! -f "$FINDINGS" ]; then
    echo "usage: $0 <findings.tsv> [title]" >&2
    exit 2
fi

# Per-run scratch file: mktemp, never a predictable /tmp name (parallel CI
# jobs would otherwise share/truncate each other's summary lines).
ANNOTATE_TMP="$(mktemp)" || { echo "mktemp failed" >&2; exit 1; }
trap 'rm -f "$ANNOTATE_TMP"' EXIT

# GitHub workflow-command escaping. '%' must be escaped first, then CR/LF.
# Property values additionally escape ',' and ':', the field separators.
# These set $ESC in the current shell (no command substitution): this loop
# runs per finding, and a subshell per escape would dominate the runtime.
esc_message() {
    ESC="$1"
    ESC=${ESC//%/\%25}
    ESC=${ESC//$'\r'/%0D}
    ESC=${ESC//$'\n'/%0A}
}
esc_prop() {
    esc_message "$1"
    ESC=${ESC//,/\%2C}
    ESC=${ESC//:/\%3A}
}

# Sections that are hard failures rather than advisory.
STRICT_SECTIONS=" A B C "

total=0
errors=0
warnings=0
: > "$ANNOTATE_TMP"

while IFS=$'\t' read -r section file line pattern text || [ -n "$section" ]; do
    case "$section" in ''|\#*) continue ;; esac
    [ -z "$file" ] && continue
    total=$((total + 1))

    # Truncate the source text so a long line cannot blow up the annotation.
    snippet=$(printf '%s' "$text" | tr '\t' ' ' | cut -c1-160)

    if [[ "$STRICT_SECTIONS" == *" $section "* ]]; then
        level="error"
        errors=$((errors + 1))
        label="BROKEN"
    else
        level="warning"
        warnings=$((warnings + 1))
        label="BANNED"
    fi

    esc_prop "$file"; file_e="$ESC"
    esc_prop "$line"; line_e="$ESC"
    esc_prop "$pattern"; pattern_e="$ESC"
    esc_message "$snippet"; snippet_e="$ESC"
    echo "::${level} file=${file_e},line=${line_e},title=${label} [${section}] ${pattern_e}::${snippet_e}"
    printf -- "- \`%s:%s\` **[%s]** \`%s\` — %s\n" \
        "$file" "$line" "$section" "$pattern" "$snippet" \
        >> "$ANNOTATE_TMP"
done < "$FINDINGS"

esc_prop "$TITLE"; title_e="$ESC"
echo "::notice title=${title_e}::${total} finding(s): ${errors} broken (A/B/C), ${warnings} banned (other sections)"

if [ -n "$SUMMARY_FILE" ]; then
    {
        echo ""
        echo "## ${TITLE}"
        echo ""
        if [ "$total" -eq 0 ]; then
            echo "No findings."
        else
            echo "\`${errors}\` **broken** (panic / swallowed error / lint suppression) and \`${warnings}\` **banned** (other matrix sections)."
            echo ""
            echo "<details><summary>Show all ${total}</summary>"
            echo ""
            cat "$ANNOTATE_TMP"
            echo ""
            echo "</details>"
        fi
    } >> "$SUMMARY_FILE"
fi

exit 0
