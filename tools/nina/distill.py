"""Build a training-only NCM corpus supervised by the verified calculator."""

from argparse import ArgumentParser
from collections import defaultdict
from itertools import islice
import json
from pathlib import Path
from random import Random
from shutil import copyfileobj
from struct import Struct
from tempfile import TemporaryDirectory

from datasets import file_digest, frame, write_json
from gigatoken import Gigatoken
from numeric_adapter import NumericAdapter, OPERAND, prompt_shape
from score_curriculum import grade


def read_split(data, manifest, split):
    file = data / f"{split}.jsonl"
    if file_digest(file) != manifest["records_hashes"][file.name]:
        raise ValueError(f"{file.name} differs from its recorded checksum")
    with file.open(encoding="utf-8") as rows:
        return [json.loads(row) for row in rows]


def operand_key(row, question):
    shape = prompt_shape(question)
    return (row["field"], row.get("topic"), shape[1]) if shape is not None else None


def teacher_examples(train, heldout, teacher, copies, seed):
    denied = {operand_key(row, row["question"]) for row in heldout}
    seen = {row["question"] for row in (*train, *heldout)}
    groups = defaultdict(list)
    for row in train:
        if row["field"] not in {"mathematics", "finance"} or not row.get("grading"):
            continue
        question = row["question"]
        shape = prompt_shape(question)
        answer = teacher.answer(question)
        if shape is None or answer is None or not grade(row, answer)["correct"]:
            continue
        pattern, operands, worked = shape
        groups[(row["field"], pattern, worked)].append((row, operands))

    rng = Random(seed)
    for examples in groups.values():
        bases = [operands for _, operands in examples]
        if len(set(bases)) < 3:
            continue
        choices = [sorted(set(column)) for column in zip(*bases, strict=True)]
        for row, _ in examples:
            question = row["question"]
            shape = prompt_shape(question)
            if len(OPERAND.findall(question)) != len(shape[1]):
                continue
            for _ in range(copies):
                sampled = iter(rng.choice(values) for values in choices)
                variant = OPERAND.sub(lambda _: str(next(sampled)), question)
                if variant in seen or operand_key(row, variant) in denied:
                    continue
                answer = teacher.answer(variant)
                if answer is None or ("only the integer" in variant.lower() and "/" in answer):
                    continue
                seen.add(variant)
                yield frame({"prompt": variant}), answer


def write_examples(stream, encoder, examples, manifest):
    prompt_width, answer_width = (manifest[f"{side}_width_tokens"] for side in ("prompt", "response"))
    specials = manifest["special_ids"]
    controls = set(specials.values())
    pad, eos = specials["pad"], specials["eos"]
    record = Struct(f"<{prompt_width + answer_width}H")
    count = 0
    while batch := list(islice(examples, 128)):
        prompts, answers = zip(*batch, strict=True)
        prompt_ids = encoder.encode_batch(prompts)
        answer_ids = encoder.encode_batch(answers)
        if encoder.decode_batch(prompt_ids) != list(prompts) or encoder.decode_batch(answer_ids) != list(answers):
            raise ValueError("teacher examples failed byte-level tokenization round trips")
        for prompt, answer in zip(prompt_ids, answer_ids, strict=True):
            if not prompt or not answer or not controls.isdisjoint((*prompt, *answer)):
                raise ValueError("teacher example has invalid prompt or response tokens")
            if len(prompt) > prompt_width or len(answer) >= answer_width:
                raise ValueError("teacher example exceeds the frozen codec or prompt width")
            stream.write(record.pack(*([pad] * (prompt_width - len(prompt))), *prompt, *answer,
                                     eos, *([pad] * (answer_width - len(answer) - 1))))
            count += 1
    return count


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("data", "encoder", "generator", "adapter", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--copies", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.copies < 1 or args.out.exists():
        parser.error("--copies must be positive and --out must be a fresh directory")

    manifest = json.loads((args.data / "manifest.json").read_text(encoding="utf-8"))
    vocabulary = args.data / "tokenizer.json"
    source = args.data / "train.aligned.bin"
    training_digest = file_digest(source)
    if training_digest != manifest["corpus_hashes"][source.name]:
        raise ValueError("packed training corpus differs from its recorded checksum")
    if file_digest(vocabulary) != manifest["tokenizer_sha256"]:
        raise ValueError("BPE vocabulary differs from its recorded checksum")
    if file_digest(args.encoder) != manifest["gigatoken_sha256"]:
        raise ValueError("Gigatoken executable differs from the pack manifest")
    teacher = NumericAdapter(args.adapter, file_digest(args.generator))
    if teacher.train_sha256 != manifest["records_hashes"]["train.jsonl"]:
        raise ValueError("the teacher was not fitted to this pack's training split")
    train = read_split(args.data, manifest, "train")
    heldout = [row for split in ("validation", "test") for row in read_split(args.data, manifest, split)]
    examples = teacher_examples(train, heldout, teacher, args.copies, args.seed)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".ncm-distill-", dir=args.out.parent) as directory:
        stage = Path(directory) / "corpus"
        stage.mkdir()
        corpus = stage / "train.aligned.bin"
        with (Gigatoken(args.encoder, vocabulary) as encoder, source.open("rb") as original,
              corpus.open("wb") as target):
            copyfileobj(original, target)
            added = write_examples(target, encoder, examples, manifest)
        if added == 0:
            raise ValueError("no independent teacher examples fit the training corpus")
        write_json(stage / "provenance.json", {
            "format": 1, "base_train_sha256": training_digest, "teacher_sha256": file_digest(args.adapter),
            "corpus_sha256": file_digest(corpus), "original_records": len(train), "teacher_records": added,
            "seed": args.seed,
        })
        stage.rename(args.out)
    print(f"Distilled {added} additional training records")


if __name__ == "__main__":
    main()
