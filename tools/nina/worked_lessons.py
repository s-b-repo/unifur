"""Generate worked-arithmetic lesson rows whose expected answer is checked before writing.

Format matches ``repair-v3/worked-continuation/worked-lessons.jsonl``: each row is
``{split, field, topic, question, answer, grading}`` where the question ends with
``Show the arithmetic on a Calculation line and end with Final answer: <n>.``, the answer is
``Calculation: <expr>`` newline ``Final answer: <n>``, and grading is
``{"kind": "worked", "expected": "<n>"}`` (expected as a string, as in the reference file).

Families are exact integer arithmetic (addition, subtraction, multiplication, exact
division, plus two exact two-step forms).  Generation is deterministic from ``--seed`` and
value-diverse: operands are drawn widely and an answer value is reused at most twice, so a
pack cannot collapse onto a single answer.  Every row is re-validated arithmetically
(the Calculation expression is evaluated with exact fractions and compared to both the
Final answer and ``grading.expected``) before it is returned or written; a wrong expected
value raises instead of being emitted.

    python3 tools/nina/worked_lessons.py --seed 42 --count 200 --out worked.jsonl
"""

import argparse
import ast
from collections import Counter
from fractions import Fraction
import json
from pathlib import Path
import random

INSTRUCTION = "Show the arithmetic on a Calculation line and end with Final answer: <n>."
ANSWER_PREFIX = "Calculation: "
FINAL_PREFIX = "Final answer: "
MAX_ANSWER_USES = 2


def _eval_expr(expr):
    """Evaluate an integer arithmetic expression exactly (Fraction); reject anything else."""
    tree = ast.parse(expr, mode="eval")

    def value(node):
        if isinstance(node, ast.Expression):
            return value(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return Fraction(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -value(node.operand)
        if isinstance(node, ast.BinOp):
            left, right = value(node.left), value(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                if right == 0:
                    raise ValueError("division by zero in Calculation expression")
                return left / right
        raise ValueError(f"unsupported Calculation expression: {expr!r}")

    return value(tree)


def validate_row(row):
    """Raise ``ValueError`` unless ``row`` is a worked row whose arithmetic checks out exactly."""
    question, answer, grading = row.get("question", ""), row.get("answer", ""), row.get("grading") or {}
    if grading.get("kind") != "worked":
        raise ValueError(f"grading kind is not 'worked': {row!r}")
    if INSTRUCTION not in question:
        raise ValueError(f"question does not carry the worked instruction: {question!r}")
    lines = answer.split("\n")
    if len(lines) != 2 or not lines[0].startswith(ANSWER_PREFIX) or not lines[1].startswith(FINAL_PREFIX):
        raise ValueError(f"answer is not 'Calculation: <expr>' + 'Final answer: <n>': {answer!r}")
    expr = lines[0][len(ANSWER_PREFIX):].strip()
    final = lines[1][len(FINAL_PREFIX):].strip()
    expected = str(grading.get("expected", "")).strip()
    try:
        value = _eval_expr(expr)
        final_value = Fraction(final)
        expected_value = Fraction(expected)
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError(f"unparsable worked row {row!r}: {exc}") from exc
    if value.denominator != 1:
        raise ValueError(f"Calculation {expr!r} is not an exact integer (got {value})")
    if not (value == final_value == expected_value):
        raise ValueError(
            f"worked row disagrees: Calculation {expr} = {value}, Final answer {final}, expected {expected}")
    return row


def _addition(rng):
    a, b = rng.randint(2, 999), rng.randint(2, 999)
    return "addition", f"Add {a} and {b}.", f"{a}+{b}", a + b


def _subtraction(rng):
    b = rng.randint(2, 999)
    a = b + rng.randint(1, 999)
    return "subtraction", f"Subtract {b} from {a}.", f"{a}-{b}", a - b


def _multiplication(rng):
    a, b = rng.randint(2, 99), rng.randint(2, 99)
    if rng.random() < 0.5:
        return "multiplication", f"Multiply {a} by {b}.", f"{a}*{b}", a * b
    return ("multiplication", f"There are {a} boxes with {b} pens per box. How many pens are there in total?",
            f"{a}*{b}", a * b)


def _exact_division(rng):
    divisor, quotient = rng.randint(2, 99), rng.randint(2, 99)
    dividend = divisor * quotient
    return "exact division", f"Divide {dividend} by {divisor} exactly.", f"{dividend}/{divisor}", quotient


def _two_step(rng):
    # a + b - c, kept positive so the value stays an ordinary count.
    c = rng.randint(2, 499)
    a = c + rng.randint(1, 999)
    b = rng.randint(2, 999)
    return "addition and subtraction", f"Start with {a}. Add {b} and subtract {c}. What remains?", f"{a}+{b}-{c}", a + b - c


def _product_difference(rng):
    a = rng.randint(2, 99)
    hi = rng.randint(2, 99)
    lo = rng.randint(0, hi)
    return ("order of operations", f"Evaluate {a} * ({hi} - {lo}).", f"{a}*({hi}-{lo})", a * (hi - lo))


FAMILIES = {
    "addition": _addition,
    "subtraction": _subtraction,
    "multiplication": _multiplication,
    "exact division": _exact_division,
    "addition and subtraction": _two_step,
    "order of operations": _product_difference,
}


def _split_for(rng):
    roll = rng.random()
    if roll < 0.8:
        return "train"
    return "validation" if roll < 0.9 else "test"


def generate(count, seed=42, families=None):
    """``count`` validated worked rows, deterministic in ``seed``; answers reused at most twice."""
    if count < 1:
        raise ValueError("count must be positive")
    names = [name for name in FAMILIES if not families or name in families]
    if not names:
        raise ValueError(f"no known families requested (known: {sorted(FAMILIES)})")
    rng = random.Random(seed)
    answer_uses = Counter()
    exprs_seen = set()
    rows = []
    attempts = 0
    while len(rows) < count:
        attempts += 1
        if attempts > 100 * count + 1000:
            raise ValueError("could not generate enough value-diverse worked rows")
        topic, stem, expr, answer = FAMILIES[names[len(rows) % len(names)]](rng)
        if expr in exprs_seen or answer_uses[answer] >= MAX_ANSWER_USES:
            continue
        exprs_seen.add(expr)
        answer_uses[answer] += 1
        row = {
            "split": _split_for(rng),
            "field": "mathematics",
            "topic": topic,
            "question": f"{stem} {INSTRUCTION}",
            "answer": f"{ANSWER_PREFIX}{expr}\n{FINAL_PREFIX}{answer}",
            "grading": {"kind": "worked", "expected": str(answer)},
        }
        rows.append(validate_row(row))
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--families", help="comma-separated subset of: " + ", ".join(sorted(FAMILIES)))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    families = {part.strip() for part in args.families.split(",") if part.strip()} if args.families else None
    rows = generate(args.count, seed=args.seed, families=families)
    for row in rows:
        validate_row(row)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(f".{args.out.name}.tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    tmp.replace(args.out)
    print(json.dumps({"rows": len(rows), "distinct_answers": len({r["grading"]["expected"] for r in rows}),
                      "splits": dict(Counter(r["split"] for r in rows))}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
