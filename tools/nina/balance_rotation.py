"""Label-balanced rotation for multiple-choice rows (deterministic, no randomness).

Adapted from ``label_balanced_append`` in
``nina-integrate/triskele-nina-demo/tools/arc_full_train.py``: a row with ``n`` options is
rotated left by every shift ``1..n-1`` (``options[shift:] + options[:shift]``, correct index
``(correct - shift) % n``), which cycles the correct letter through every position exactly
once.  Here the input is structured multiple-choice rows -- ``question``, ``options`` (list
of strings), ``correct`` (zero-based index; ``correct_index`` is also accepted) -- instead
of the reference's framed lesson ``prompt``/``completion``, whose parser
(``arc_byte.make_prompt``/``parse_choices``) is not vendored in this repo; see the packer
report.  Callers holding framed lessons should convert once with their own parser and pass
structured rows.

Each source row emits the original (shift 0, id unchanged) plus one variant per non-zero
shift.  Every variant shares the source row's group id (``group``/``family``/``family_id``
if present, else the source row id) so a group-aware splitter keeps all rotations of one
question on one side of a split, and gets a unique id ``"<id>/rotation-<shift>"``.
Synthesised ids for rows without one are ``mc-<index>`` in input order, so output is a pure
function of the input list.

    python3 tools/nina/balance_rotation.py --in mc.jsonl --out mc.rotated.jsonl
"""

import argparse
from collections import Counter
import json
from pathlib import Path

LETTERS = "ABCDEFGH"


def _correct_key(row):
    if "correct" in row:
        return "correct"
    if "correct_index" in row:
        return "correct_index"
    raise ValueError(f"multiple-choice row has no 'correct'/'correct_index' index: {sorted(row)}")


def _group_of(row, base_id):
    for key in ("group", "family", "family_id"):
        if row.get(key) is not None:
            return row[key]
    return base_id


def rotate_options(options, correct, shift):
    """Left-rotate ``options`` by ``shift``; return ``(new_options, new_correct)``."""
    n = len(options)
    if n < 2:
        raise ValueError("a multiple-choice row needs at least two options")
    if not isinstance(correct, int) or isinstance(correct, bool) or not 0 <= correct < n:
        raise ValueError(f"correct index {correct!r} is not in [0, {n})")
    shift %= n
    return list(options[shift:]) + list(options[:shift]), (correct - shift) % n


def rotations_for_row(row, base_id=None, *, include_original=True):
    """Original (optional) + one rotated variant per non-zero shift of one MC row."""
    if not isinstance(row.get("options"), list):
        raise ValueError(f"multiple-choice row has no options list: {sorted(row)}")
    key = _correct_key(row)
    options, correct = row["options"], row[key]
    n = len(options)
    rotate_options(options, correct, 0)  # validate options/correct once
    if base_id is None:
        base_id = str(row.get("id") or _group_of(row, "row"))
    group = _group_of(row, base_id)
    variants = []
    for shift in range(0 if include_original else 1, n):
        new_options, new_correct = rotate_options(options, correct, shift)
        variant = dict(row)
        variant["id"] = base_id if shift == 0 else f"{base_id}/rotation-{shift}"
        variant["options"] = new_options
        variant[key] = new_correct
        variant["group"] = group
        variant["rotation_shift"] = shift
        variant["answer_letter"] = LETTERS[new_correct] if new_correct < len(LETTERS) else str(new_correct)
        variants.append(variant)
    return variants


def label_balanced_rows(rows, *, include_original=True):
    """Rotate every row; letters are uniform within each source row and across the output.

    Source order is preserved (original, then shifts 1..n-1 per row).  Rows without an
    ``id`` get synthesised ``mc-<index>`` base ids in input order.
    """
    out = []
    for index, row in enumerate(rows):
        base_id = str(row["id"]) if row.get("id") is not None else f"mc-{index:06d}"
        out.extend(rotations_for_row(row, base_id, include_original=include_original))
    return out


# Aliases mirroring the reference name and a descriptive name.
balanced_rotations = label_balanced_rows
rotation_variants = label_balanced_rows


def letter_counts(rows):
    return Counter(row.get("answer_letter") or LETTERS[row[_correct_key(row)]] for row in rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--in", dest="inp", type=Path, required=True, help="input MC jsonl")
    parser.add_argument("--out", type=Path, required=True, help="output rotated jsonl")
    parser.add_argument("--no-original", action="store_true", help="emit only the non-zero shifts")
    args = parser.parse_args(argv)
    with args.inp.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    out_rows = label_balanced_rows(rows, include_original=not args.no_original)
    ids = [row["id"] for row in out_rows]
    if len(ids) != len(set(ids)):
        raise ValueError("rotation produced duplicate row ids (source ids must be unique)")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(f".{args.out.name}.tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        for row in out_rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
    tmp.replace(args.out)
    print(json.dumps({"source_rows": len(rows), "rows": len(out_rows),
                      "letters": dict(sorted(letter_counts(out_rows).items()))}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
