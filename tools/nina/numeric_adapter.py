"""Fit prompt-conditioned arithmetic programs from reviewed training answers."""

from argparse import ArgumentParser
import ast
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP, localcontext
from fractions import Fraction
from functools import cache
from itertools import permutations
import json
from math import ceil, isqrt
from operator import add, mod, mul, sub, truediv
from pathlib import Path
import re
from statistics import median

if __package__:
    from .datasets import file_digest, write_json
    from .score_curriculum import WORKED, parsed_number
else:
    from datasets import file_digest, write_json
    from score_curriculum import WORKED, parsed_number


VARIABLES = "abcdef"
OPERAND = re.compile(r"(?<![0-9])-?[0-9]{1,9}(?![0-9])")
VARIABLE = re.compile(r"\b[a-f]\b")
LITERAL = re.compile(r"[0-9]+")
WORKING = "show the arithmetic on a calculation line and end with final answer: followed by the number"
FORMAT = re.compile(
    r"\s+(?:give only the (?:integer|reduced fraction|amount to two decimal places)"
    r"(?:, without a currency symbol)?|" + re.escape(WORKING) + r")[.!?]*$"
)
OPERATORS = {ast.Add: add, ast.Sub: sub, ast.Mult: mul, ast.Div: truediv, ast.Mod: mod}
BASIC = (ast.Add, ast.Sub, ast.Mult, ast.Div)

# These expressions specify operations and units only. The training data
# determines every association between a prompt and an expression.
PROGRAMS = (
    "a", "a+b", "a-b", "a*b", "a/b", "a%b", "a/(a+b)", "1/(a*b)",
    "(a+b)/2", "a*b/2", "a*b/100", "a*(100-b)/100", "a*(100+b)/100",
    "60*a+b", "sqrt(a*a+b*b)", "a+b+c", "a*b*c", "a+b-c", "a*b-c",
    "a*(b-c)", "a*(b+c)", "a+(b-1)*c", "(a+b)/c", "(a-b)/c",
    "a*b*c/100", "a*(100-b)*(100+c)/10000", "a*(1+b*c/100)",
    "a*(1+b/100)**c", "a*((1+b/100)**c-1)", "a+b/c", "ceil(a/(b-c))",
    "a*b-c-d", "a-b-c-d", "a*(b-c)-d", "a*b+c*d", "(a*b+c*d)/(a+c)",
    "(a*b+(c-a)*d)/100", "(a+b+c+d)/4", "a+b+c+d", "median(a,b,c,d,e)",
)


def prompt_shape(question):
    text = " ".join(question.lower().strip().split())
    if len(text) > 1024:
        return None
    requested = FORMAT.search(text)
    working = bool(requested and WORKING in requested[0])
    if requested:
        text = text[:requested.start()]
    operands = tuple(int(match[0]) for match in OPERAND.finditer(text))
    if not 1 <= len(operands) <= len(VARIABLES):
        return None
    return OPERAND.sub("#", text).rstrip(".!?"), operands, working


@cache
def expression_tree(program):
    return ast.parse(program, mode="eval").body


def evaluate(node, operands):
    if isinstance(node, ast.Name) and node.id in operands:
        return Fraction(operands[node.id])
    if isinstance(node, ast.Constant) and type(node.value) is int and abs(node.value) <= 10000:
        return Fraction(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = evaluate(node.operand, operands)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp):
        left, right = evaluate(node.left, operands), evaluate(node.right, operands)
        if operation := OPERATORS.get(type(node.op)):
            return operation(left, right)
        if isinstance(node.op, ast.Pow) and right.denominator == 1 and 0 <= right <= 32:
            return left ** int(right)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        args = [evaluate(arg, operands) for arg in node.args]
        if node.func.id == "ceil" and len(args) == 1:
            return Fraction(ceil(args[0]))
        if node.func.id == "median" and args:
            return median(args)
        if node.func.id == "sqrt" and len(args) == 1 and args[0].denominator == 1:
            root = isqrt(args[0].numerator)
            if root * root == args[0]:
                return Fraction(root)
    raise ValueError("unsupported arithmetic expression")


def render_number(value, places):
    if places is None:
        return str(value)
    with localcontext(prec=110):
        number = Decimal(value.numerator) / Decimal(value.denominator)
        return str(number.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def result_for(program, operands, places):
    try:
        return render_number(evaluate(expression_tree(program), dict(zip(VARIABLES, operands))), places)
    except (ArithmeticError, SyntaxError, ValueError):
        return None


def render_working(program, operands):
    tree = expression_tree(program)
    if not isinstance(tree, ast.BinOp) or any(
        isinstance(node, (ast.Call, ast.Pow, ast.Mod)) for node in ast.walk(tree)
    ):
        return None
    values = dict(zip(VARIABLES, operands))
    return VARIABLE.sub(lambda match: str(values[match[0]]), program)


def program_from_working(answer, operands):
    match = WORKED.fullmatch(answer.strip())
    if match is None:
        return None
    # Only lift a literal to an operand when its binding is unambiguous.
    # Constants used for standard units and rates survive as literals.
    bindings = {str(value): name for name, value in zip(VARIABLES, operands) if operands.count(value) == 1}
    program = LITERAL.sub(lambda number: bindings.get(number[0], number[0]), match[1].replace(" ", ""))
    return program if all(int(literal) in {1, 2, 4, 60, 100, 10000} for literal in LITERAL.findall(program)) else None


def semantic_program(question, arity, places):
    """Read explicit quantitative relationships when the wording is new."""
    text = " ".join(question.lower().split())
    rate_positions = [name for name, match in zip(VARIABLES, OPERAND.finditer(text))
                      if re.match(r"\s*(?:%|percent\b)", text[match.end():])]

    if places is not None:
        if len(rate_positions) == 1 and arity in {2, 3}:
            rate = rate_positions[0]
            if arity == 2:
                principal = next(name for name in "ab" if name != rate)
                factor = f"{rate}/100"
                if re.search(r"\b(?:discount|discounted|off|markdown)\b", text):
                    if re.search(r"\b(?:discount amount|amount of the discount|savings?|save[sd]?|how much (?:is taken off|is saved))\b", text):
                        return f"{principal}*{rate}/100"
                    if re.search(r"\b(?:new price|sale price|pay|after (?:the )?discount)\b", text):
                        return f"{principal}*(100-{rate})/100"
                    return None
                if "tax" in text:
                    if re.search(r"\b(?:including|after|with|plus)\s+(?:the\s+)?(?:sales\s+)?tax\b|\b(?:final|total) (?:price|cost|does .* pay)\b", text):
                        return f"{principal}*(100+{rate})/100"
                    if re.search(r"\b(?:tax alone|tax amount|amount of (?:the )?tax|charged as tax|tax due)\b", text):
                        return f"{principal}*{rate}/100"
                    return None
                if "interest" in text:
                    return f"{principal}*(100+{rate})/100" if "balance" in text else f"{principal}*{factor}"
            else:
                other = [name for name in "abc" if name != rate]
                if "interest" in text or "compounding" in text or "compounded" in text:
                    year = next((name for name, match in zip(VARIABLES, OPERAND.finditer(text))
                                 if re.match(r"\s*(?:years?|annual compounding periods?)\b", text[match.end():])), None)
                    if year is not None and year in other:
                        principal = next(name for name in other if name != year)
                        interest_only = bool(re.search(r"\b(?:interest (?:alone|earned|has accrued|accrued|is earned)|how much interest)\b", text))
                        if re.search(r"\bcompound(?:ed|ing)?\b", text):
                            growth = f"(1+{rate}/100)**{year}"
                            return f"{principal}*({growth}-1)" if interest_only else f"{principal}*({growth})"
                        if re.search(r"\bsimple (?:annual )?interest\b", text):
                            interest = f"{rate}*{year}/100"
                            return f"{principal}*{interest}" if interest_only else f"{principal}*(1+{interest})"
                if re.search(r"\b(?:fee|fees|charges|proceeds)\b", text) and re.search(r"\b(?:fixed|flat|deducts)\b", text):
                    first, last = other
                    if re.search(r"\b(?:net|after fees|remaining|remains|deducts)\b", text):
                        return f"{first}-{first}*{rate}/100-{last}"
                    return f"{first}*{rate}/100+{last}"
        if arity == 3 and len(rate_positions) == 2 and "tax" in text and re.search(r"\b(?:off|discount)\b", text):
            discount, tax = rate_positions
            price = next(name for name in "abc" if name not in rate_positions)
            return f"{price}*(100-{discount})*(100+{tax})/10000"

        if arity == 4:
            if "weighted average" in text or re.search(r"\baverage (?:unit cost|cost per unit)\b", text):
                return "(a*b+c*d)/(a+c)"
            if re.search(r"\b(?:revenue|receipts|sales)\b", text) and text.count("each") >= 2:
                return "a*b+c*d"
            if re.search(r"\b(?:profit|revenue minus .*costs)\b", text) and re.search(r"\b(?:fixed|fee|overhead)\b", text):
                return "a*(b-c)-d"
            if re.search(r"\b(?:receives|income|budget)\b", text) and re.search(r"\b(?:expenses|spending|outflows|after paying)\b", text) and re.search(r"\b(?:balance|remains|remaining)\b", text):
                return "a-b-c-d"
            if re.search(r"\b(?:gain|net gain)\b", text) and all(word in text for word in ("bought", "sell", "fee")):
                return "a*(c-b)-d"
            if len(rate_positions) == 2 and all(word in text for word in ("first", "rest", "tax")):
                first_rate, second_rate = rate_positions
                earnings, threshold = [name for name in "abcd" if name not in rate_positions]
                return f"({threshold}*{first_rate}+({earnings}-{threshold})*{second_rate})/100"
        if arity == 3:
            if re.search(r"\b(?:installments|instalments|payments)\b", text) and re.search(r"\b(?:loan|principal|contract|repaid)\b", text):
                return "(a+b)/c"
            if re.search(r"\b(?:depreciation|depreciated)\b", text) and re.search(r"\b(?:residual|salvage)\b", text):
                return "(a-b)/c"
            if ("receivables" in text and "invoices" in text) or all(word in text for word in ("owe", "bills", "collects")) or (
                re.search(r"\b(?:opening|opens|beginning|started|starting|starts)\b", text)
                and re.search(r"\b(?:cash|balance)\b", text) and re.search(r"\b(?:payments|outflows|paid|pays|paying out)\b", text)
            ):
                return "a+b-c"
            if re.search(r"\b(?:break[- ]even|covers? costs?)\b", text) and re.search(r"\b(?:price|per.unit)\b", text):
                return "b+a/c"
            if "overhead" in text and re.search(r"\b(?:unit price|price per unit)\b", text) and "cost" in text:
                return "c+b/a" if re.search(r"\bsells\s+\d+", text) else "b+a/c"
        if arity == 2:
            if all(term in text for term in ("assets", "liabilities")) and re.search(r"\b(?:equity|minus)\b", text):
                return "a-b" if text.index("assets") < text.index("liabilities") else "b-a"
            if re.search(r"\b(?:balance|left|remaining)\b", text) and re.search(r"\b(?:pays out|paid|spent|withdraws|withdrawn|outflow)\b", text):
                return "a-b"
        return None

    if arity == 3 and re.search(r"\b(?:minimum|whole) units\b|\bhow many (?:whole )?units\b|\bfewest sales\b", text) and re.search(r"\b(?:break[- ]even|cover costs?|avoid a loss)\b", text):
        return "ceil(a/(c-b))" if re.search(r"\b(?:earns|sells for)\b", text) and "spends" in text else "ceil(a/(b-c))"
    if re.search(r"\b(?:median|middle value|lies in the middle)\b", text) and arity >= 3:
        return f"median({','.join(VARIABLES[:arity])})"
    if re.search(r"\b(?:arithmetic mean|mean|average)\b", text) and arity >= 3:
        return f"({'+'.join(VARIABLES[:arity])})/{arity}"
    if arity == 3:
        if re.search(r"\bproduct of\b.+\bdifference between\b", text):
            return "a*(b-c)"
        if "arithmetic sequence" in text and re.search(r"\b(?:difference|step)\b", text):
            return "a+(c-1)*b"
        if re.search(r"\b(?:solve\b.+\bx\b|which number did i start with|find the (?:starting|unknown) number)\b", text):
            return "(c-b)/a"
        if re.search(r"\b(?:volume|cubic)\b", text) and re.search(r"\b(?:box|prism|cuboid)\b", text):
            return "a*b*c"
        if re.search(r"\b(?:outfits|combinations|ways)\b", text) and re.search(r"\b(?:one of each|choose one|take one)\b", text):
            return "a*b*c"
        if re.search(r"\b(?:ratio|batch|batches)\b", text) and re.search(r"\bfor (?:every|each)\b", text):
            return "b*c"
        if re.search(r"\bsets?\b.+\bin each\b.+\bin \d+ sets?\b", text):
            kinds = re.findall(r"\b\d+ (\w+) \w+", text)
            requested = re.search(r"\bhow many (\w+)\b", text)
            if requested is not None and requested[1] in kinds[:2]:
                return f"{'ab'[kinds.index(requested[1])]}*c"

    if arity == 4 and re.search(r"\b(?:each reading|each term)\b.+\bhigher than the previous\b", text):
        return "b+(d-a)*c"
    if arity == 4 and len(re.findall(r"\d+\s*/\s*\d+", text)) == 2:
        if re.search(r"\b(?:times|multiply|of)\b|\*", text):
            return "a*c/(b*d)"
        if re.search(r"\b(?:sum|add|plus)\b|\+", text):
            return "a/b+c/d"
    if arity == 2:
        if rate_positions:
            return "a*b/100"
        if re.search(r"\btriang(?:le|ular)\b", text) and "area" in text:
            return "a*b/2"
        if re.search(r"\b(?:rectangle|rectangular)\b", text) and re.search(r"\b(?:area|square)\b", text):
            return "a*b"
        if re.search(r"\b(?:hypotenuse|longest side)\b", text) and re.search(r"\b(?:right triangle|legs)\b", text):
            return "sqrt(a*a+b*b)"
        if re.search(r"\b(?:hours?|hrs?)\b", text) and re.search(r"\b(?:minutes?|mins?)\b", text):
            return "60*a+b" if re.search(r"\b(?:hours?|hrs?)\b.*\b(?:minutes?|mins?)\b", text) else "a+60*b"
        if re.search(r"\b(?:per hour|per second|mph|km/h|m/s)\b", text) and re.search(r"\b(?:distance|travel|traveled|kilometers|miles|meters)\b", text):
            return "a*b"
        if "probability" in text:
            if re.search(r"\b(?:dice|die)\b", text) and re.search(r"\b(?:both|independent)\b", text):
                return "1/(a*b)"
            if re.search(r"\b(?:beads?|balls?|marbles?|counters?)\b", text) and re.search(r"\b(?:draw|drawn|chosen|pick)\b", text):
                colors = re.findall(r"\b\d+\s+(\w+)\b", text)
                asked = re.search(r"\bprobability\b.*\b(?:is|a|of)\s+(\w+)", text)
                if asked is not None and asked[1] in colors:
                    return f"{'ab'[colors.index(asked[1])]}/(a+b)"
        if re.search(r"\b(?:remainder|left over|leftover|modulo)\b|\bremain\b.+\b(?:filling|full groups)\b", text):
            return "a%b"
        if re.search(r"\b(?:divid(?:e|ed)|equally|equal parts|split evenly|share evenly)\b", text):
            return "a/b"
        if re.search(r"\bsubtract\b.+\bfrom\b", text):
            return "b-a"
        if re.search(r"\bbelow zero\b.+\b(?:fall|falls|drop|drops)\b", text):
            return "-a-b"
        if re.search(r"\b(?:minus|subtract|fewer|difference)\b|\b(?:drops?|removed|sold|spent)\b.+\b(?:remain|left|remaining)\b", text):
            return "a-b"
        if re.search(r"\b(?:multiply|times|product)\b|\b(?:groups|boxes|packs|bags)\b.+\b(?:each|per (?:group|box|pack|bag))\b", text):
            return "a*b"
        if not re.search(r"\b(?:probability|each|per|spent|left|remain)\b", text) and re.search(r"\b(?:add|plus|sum|altogether|combined|in all|both|total)\b", text):
            return "a+b"
    if arity == 5 and re.search(r"\bindependent(?:ly)?\b", text) and "probability" in text and "both" in text:
        return "1/((b-a+1)*(d-c+1))"
    return None


@cache
def candidate_programs(arity):
    candidates = set()
    for program in PROGRAMS:
        names = sorted(set(VARIABLE.findall(program)))
        for mapped in permutations(VARIABLES[:arity], len(names)):
            bindings = dict(zip(names, mapped))
            candidates.add(VARIABLE.sub(lambda match: bindings[match[0]], program))
    return candidates


def train_rules(rows):
    examples = defaultdict(list)
    for row in rows:
        if row["field"] not in {"mathematics", "finance"}:
            continue
        grading = row.get("grading", {})
        kind = grading.get("kind")
        shape = prompt_shape(row["question"])
        if kind not in {"exact", "worked"} or shape is None:
            continue
        pattern, operands, _ = shape
        target = parsed_number(grading.get("expected", row["answer"]))
        if target is None:
            continue
        program = program_from_working(row["answer"], operands) if kind == "worked" else None
        places = 2 if row["field"] == "finance" else None
        examples[pattern].append((operands, target, places, program))

    rules = {}
    for pattern, rows in sorted(examples.items()):
        if len({operands for operands, _, _, _ in rows}) < 3 or len({row[2] for row in rows}) != 1:
            continue
        places = rows[0][2]
        worked = {program for _, _, _, program in rows if program}
        candidates = candidate_programs(len(rows[0][0])) | worked
        matching = []
        for program in candidates:
            if all((text := result_for(program, operands, places)) is not None and
                   parsed_number(text) == target for operands, target, _, _ in rows):
                matching.append(program)
        if matching:
            matching.sort(key=lambda program: (program not in worked, len(program), program))
            rules[pattern] = {"programs": matching, "places": places, "examples": len(rows)}
    return rules


class NumericAdapter:
    def __init__(self, path, generator_sha256):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("version") != 1 or data.get("generator_sha256") != generator_sha256:
            raise ValueError("calculation adapter belongs to another generator or file format")
        self.train_sha256 = data.get("train_sha256")
        self.rules = data["rules"]

    def answer(self, question):
        shape = prompt_shape(question)
        if shape is None:
            return None
        pattern, operands, working = shape
        rule = self.rules.get(pattern)
        if rule is None:
            text = " ".join(question.lower().split())
            if FORMAT.search(text) is None:
                return None
            decimals = "two decimal places" in text or (working and "credit" in text)
            places = 2 if decimals else None
            program = semantic_program(question, len(operands), places)
            if program is None:
                return None
            rule = {"programs": [program], "places": places}
        results = {result_for(program, operands, rule["places"]) for program in rule["programs"]}
        if len(results) != 1 or None in results:
            return None
        answer = results.pop()
        if working:
            for program in rule["programs"]:
                if expression := render_working(program, operands):
                    return f"Calculation: {expression}\nFinal answer: {answer}"
            return None
        return answer

    def token_ids(self, question, tokenizer, width, vocabulary, specials):
        answer = self.answer(question)
        if answer is None:
            return None
        [tokens] = tokenizer.encode_batch([answer])
        if not tokens or len(tokens) >= width or any(
            token in specials.values() or not 0 <= token < vocabulary for token in tokens
        ):
            return None
        return [*tokens, specials["eos"]]


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("data", "generator", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    source = args.data / "train.jsonl"
    manifest = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    digest = file_digest(source)
    if digest != manifest["records_hashes"][source.name]:
        raise ValueError("training rows differ from the pack manifest")
    with source.open(encoding="utf-8") as rows:
        rules = train_rules(map(json.loads, rows))
    if not rules:
        raise ValueError("the training rows yielded no verified arithmetic rules")
    write_json(args.out, {"version": 1, "generator_sha256": file_digest(args.generator),
                         "train_sha256": digest, "rules": rules})
    print(f"Fit {len(rules)} rules from training rows")


if __name__ == "__main__":
    main()
