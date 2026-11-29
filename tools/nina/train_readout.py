"""Fit a native program readout from the calculator's training-only rules."""

from argparse import ArgumentParser
import ast
from collections import Counter
import json
from pathlib import Path
import re

import numpy as np

from datasets import file_digest, write_json
from numeric_adapter import NumericAdapter, expression_tree, prompt_shape, result_for
from score_curriculum import parsed_number


WORDS = re.compile(r"[a-z]+|[#%*/=+-]")
BINARY = {ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul", ast.Div: "div", ast.Pow: "pow", ast.Mod: "mod"}


def features(pattern):
    words = WORDS.findall(pattern)
    return ({f"w:{word}" for word in words}
            | {f"b:{left}:{right}" for left, right in zip(words, words[1:])}
            | {f"c:{word[i:i + 3]}" for word in words for i in range(len(word) - 2)})


def instructions(tree):
    if isinstance(tree, ast.Name) and re.fullmatch(r"[a-f]", tree.id):
        return [{"op": "slot", "arg": ord(tree.id) - ord("a")}]
    if isinstance(tree, ast.Constant) and type(tree.value) is int:
        return [{"op": "constant", "arg": tree.value}]
    if isinstance(tree, ast.UnaryOp) and isinstance(tree.op, (ast.USub, ast.UAdd)):
        code = instructions(tree.operand)
        return [*code, {"op": "neg"}] if isinstance(tree.op, ast.USub) else code
    if isinstance(tree, ast.BinOp) and type(tree.op) in BINARY:
        return [*instructions(tree.left), *instructions(tree.right), {"op": BINARY[type(tree.op)]}]
    if isinstance(tree, ast.Call) and isinstance(tree.func, ast.Name) and not tree.keywords:
        operation = tree.func.id
        if operation in {"sqrt", "ceil"} and len(tree.args) == 1:
            return [*instructions(tree.args[0]), {"op": operation}]
        if operation == "median" and tree.args:
            return [*(item for arg in tree.args for item in instructions(arg)),
                    {"op": operation, "arg": len(tree.args)}]
    raise ValueError("unsupported arithmetic program")


def fit(rows, teacher):
    patterns = {}
    for row in rows:
        grading = row.get("grading", {})
        if row["field"] not in {"mathematics", "finance"} or not grading:
            continue
        shape = prompt_shape(row["question"])
        if shape is None or shape[0] not in teacher.rules:
            continue
        pattern, operands, _ = shape
        rule = teacher.rules[pattern]
        state = (rule["programs"][0], rule["places"], len(operands))
        target = parsed_number(grading.get("expected", row["answer"]))
        candidate = result_for(state[0], operands, state[1])
        if candidate is None or parsed_number(candidate) != target:
            raise ValueError(f"teacher rule disagrees with training record {row['id']}")
        patterns[pattern] = state
    if not patterns:
        raise ValueError("training split yielded no certified program labels")

    labels = sorted(set(patterns.values()), key=lambda x: (x[2], x[1] or 0, x[0]))
    examples = [features(pattern) for pattern in patterns]
    visits = Counter(feature for row in examples for feature in row)
    vocabulary = sorted(visits)
    columns = {feature: index for index, feature in enumerate(vocabulary)}
    idf = np.asarray([1 + np.log((len(examples) + 1) / (visits[name] + 1)) for name in vocabulary])
    vectors = np.zeros((len(examples), len(vocabulary)))
    for index, row in enumerate(examples):
        for feature in row:
            vectors[index, columns[feature]] = idf[columns[feature]]
    vectors /= np.maximum(1, np.linalg.norm(vectors, axis=1))[:, None]
    targets = np.eye(len(labels))[[labels.index(label) for label in patterns.values()]]
    weights = vectors.T @ np.linalg.solve(vectors @ vectors.T + 0.2 * np.eye(len(examples)), targets)
    programs = []
    for program, places, arity in labels:
        tree = expression_tree(program)
        working = isinstance(tree, ast.BinOp) and not any(
            isinstance(node, (ast.Call, ast.Pow, ast.Mod)) for node in ast.walk(tree)
        )
        programs.append({"expression": program, "places": places, "arity": arity,
                         "working": working, "instructions": instructions(tree)})
    return {"features": vocabulary, "idf": idf.tolist(), "weights": weights.tolist(),
            "programs": programs, "training_patterns": len(patterns)}


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("data", "generator", "teacher", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    source = args.data / "train.jsonl"
    train = file_digest(source)
    generator = file_digest(args.generator)
    teacher = NumericAdapter(args.teacher, generator)
    if train != manifest["records_hashes"][source.name] or train != teacher.train_sha256:
        raise ValueError("teacher and pack must refer to the same verified training split")
    with source.open(encoding="utf-8") as rows:
        record = fit(map(json.loads, rows), teacher)
    record.update(format=1, generator_sha256=generator, vocabulary_sha256=manifest["tokenizer_sha256"],
                  training_sha256=train, teacher_sha256=file_digest(args.teacher))
    write_json(args.out, record)
    print(f"Fit {len(record['programs'])} programs over {record['training_patterns']} training patterns")


if __name__ == "__main__":
    main()
