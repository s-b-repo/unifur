"""Prepare disjoint Nina NCM records with a compact byte-level BPE vocabulary."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
import hashlib
from itertools import islice, zip_longest
import json
from pathlib import Path
import re
import struct
from tempfile import TemporaryDirectory
import unicodedata

if __package__:
    from .anti_cheat import DEFAULT_BINARY, TrainingScan
    from .datasets import file_digest, frame, load_pairs, write_json
    from .gigatoken import Gigatoken, fit_tokenizer
else:
    from anti_cheat import DEFAULT_BINARY, TrainingScan
    from datasets import file_digest, frame, load_pairs, write_json
    from gigatoken import Gigatoken, fit_tokenizer


SPECIAL_IDS = {"bos": 0, "eos": 1, "pad": 2}
SPLITS = ("train", "validation", "test")
SEED = 20261122
SCIENCE_SOURCE = "allenai/sciq"
BATCH = 128
EXCLUDED_TOPICS = re.compile(
    r"\b(?:malware|phishing|ransomware|shellcode|bioweapons?|chemical weapons?|weaponizes?|"
    r"exploit payload|reverse shell|credential theft)\b", re.IGNORECASE,
)


def hash_text(text):
    return hashlib.sha256(text.encode()).hexdigest()


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split()).strip("?.!")


def order(*parts):
    return hash_text("/".join(map(str, (SEED, *parts))))


def sci_support(path):
    support = {}
    with path.open(encoding="utf-8") as rows:
        for line in rows:
            row = json.loads(line)
            if Path(row["path"]).parent.name == "allenai__sciq":
                sections = row["text"].strip().split("\n\n")
                text = "\n\n".join(sections[1:-1])
                if text and not EXCLUDED_TOPICS.search(text):
                    support[row["id"]] = (hash_text(normalized(text)), text)
    return support


def rows_by_split(data, support, exclusions, *, preserve_answers=False):
    """Keep designated holdout groups out of training, then partition the holdout."""
    records = {"train": [], "validation": []}
    parents = {}
    first_by_key = {}

    def group(identifier):
        while parents[identifier] != identifier:
            ancestor = parents[identifier]
            parents[identifier] = parents[ancestor]
            identifier = ancestor
        return identifier

    for split, fields in data.items():
        for field, rows in fields.items():
            if field == "security":
                exclusions["security"] += len(rows)
                continue
            for row in rows:
                prompt = frame(row)
                answer = row["answer"] if preserve_answers else row["answer"].strip()
                if EXCLUDED_TOPICS.search(prompt) or EXCLUDED_TOPICS.search(answer):
                    exclusions["excluded_topics"] += 1
                    continue
                identifier = row["id"]
                parents[identifier] = identifier
                prompt_key = ("prompt", hash_text(normalized(prompt)))
                keys = [prompt_key]
                if row.get("group"):
                    keys.append(("source_group", row["group"]))
                source_id = row.get("source_id", identifier)
                if row["source"] == SCIENCE_SOURCE and source_id in support:
                    keys.append(("support", support[source_id][0]))
                for key in keys:
                    first = first_by_key.setdefault(key, identifier)
                    parents[group(identifier)] = group(first)
                records[split].append({
                    "id": identifier, "field": field, "source": row["source"], "source_id": source_id,
                    "topic": row.get("topic", field), "question": row["question"], "prompt": prompt, "answer": answer,
                    "prompt_key": prompt_key[1],
                })

    holdout = defaultdict(list)
    for row in records["validation"]:
        holdout[group(row["id"])].append(row)
    groups_by_field = defaultdict(list)
    for identifier, rows in holdout.items():
        groups_by_field[min(row["field"] for row in rows)].append(identifier)
    test_groups = {identifier for ids in groups_by_field.values()
                   for identifier in sorted(ids, key=lambda item: order("holdout", item))[::2]}

    result = {split: [] for split in SPLITS}
    seen_prompts = set()
    for split in ("validation", "train"):
        for row in records[split]:
            identifier = group(row["id"])
            if split == "train" and identifier in holdout:
                exclusions["train_group_in_holdout"] += 1
                continue
            prompt_key = row.pop("prompt_key")
            if prompt_key in seen_prompts:
                exclusions["duplicate_prompt"] += 1
                continue
            seen_prompts.add(prompt_key)
            row["group"] = identifier
            target = "test" if identifier in test_groups else split
            result[target].append(row)
    return result


def field_order(rows):
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        grouped[row["field"]][row["topic"]].append(row)
    fields = {}
    for field, by_topic in grouped.items():
        topics = [sorted(by_topic[topic], key=lambda row: order("topic", row["id"])) for topic in sorted(by_topic)]
        fields[field] = (row for batch in zip_longest(*topics) for row in batch if row is not None)
    return fields


def fit_texts(rows, support, limit):
    fields = field_order(rows)
    interleaved = (row for batch in zip_longest(*[fields[field] for field in sorted(fields)])
                   for row in batch if row is not None)
    for row in islice(interleaved, limit):
        yield row["prompt"]
        yield row["answer"]
        if row["source"] == SCIENCE_SOURCE and row["source_id"] in support:
            yield support[row["source_id"]][1]


def tokenize_records(rows, encoder, prompt_width, response_width, limit):
    packed = []
    over_width = Counter()
    not_scanned = Counter(row["field"] for row in rows)
    for field, examples in sorted(field_order(rows).items()):
        count = 0
        while (limit is None or count < limit) and (chunk := list(islice(examples, BATCH))):
            prompts = encoder.encode_batch([row["prompt"] for row in chunk])
            answers = encoder.encode_batch([row["answer"] for row in chunk])
            for row, prompt, answer in zip(chunk, prompts, answers, strict=True):
                not_scanned[field] -= 1
                if len(prompt) > prompt_width or len(answer) >= response_width:
                    over_width[field] += 1
                    continue
                packed.append((row, prompt, [*answer, SPECIAL_IDS["eos"]]))
                count += 1
                if count == limit:
                    break
    packed.sort(key=lambda item: order("record", item[0]["id"]))
    return packed, dict(over_width), {field: count for field, count in not_scanned.items() if count}


def fit_record_widths(splits, encoder, prompt_width, response_width):
    """Measure every eligible record and check byte-level BPE reversibility."""
    controls = set(SPECIAL_IDS.values())
    for rows in splits.values():
        for start in range(0, len(rows), BATCH):
            chunk = rows[start:start + BATCH]
            prompts = [row["prompt"] for row in chunk]
            answers = [row["answer"] for row in chunk]
            prompt_ids = encoder.encode_batch(prompts)
            answer_ids = encoder.encode_batch(answers)
            if any(not controls.isdisjoint(ids) for ids in (*prompt_ids, *answer_ids)):
                raise ValueError(f"tokenizer inserted a control ID in the batch beginning with record {chunk[0]['id']}")
            if encoder.decode_batch(prompt_ids) != prompts or encoder.decode_batch(answer_ids) != answers:
                raise ValueError(f"tokenizer changed text in the batch beginning with record {chunk[0]['id']}")
            prompt_width = max(prompt_width, max(map(len, prompt_ids)))
            response_width = max(response_width, 1 + max(map(len, answer_ids)))
    return prompt_width, response_width


def write_split(directory, split, records, prompt_width, response_width):
    aligned_frame = struct.Struct(f"<{prompt_width + response_width}H")
    codec_frame = struct.Struct(f"<{response_width}H")
    pad = SPECIAL_IDS["pad"]
    fields, sources = Counter(), Counter()
    prompt_tokens, target_tokens = 0, 0
    with ExitStack() as streams:
        aligned = streams.enter_context((directory / f"{split}.aligned.bin").open("wb"))
        codec = streams.enter_context((directory / f"{split}.codec.bin").open("wb"))
        metadata = streams.enter_context((directory / f"{split}.jsonl").open("w", encoding="utf-8"))
        for row, prompt, answer in records:
            fields[row["field"]] += 1
            sources[row["source"]] += 1
            prompt_tokens += len(prompt)
            target_tokens += len(answer)
            row.update(prompt_tokens=len(prompt), target_tokens=len(answer))
            target = [*answer, *([pad] * (response_width - len(answer)))]
            aligned.write(aligned_frame.pack(*([pad] * (prompt_width - len(prompt))), *prompt, *target))
            codec.write(codec_frame.pack(*target))
            metadata.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"fields": dict(fields), "sources": dict(sources), "prompt_tokens": prompt_tokens,
            "target_tokens_including_eos": target_tokens}


def write_codec_training(path, records, support, encoder, width, limit):
    """Add full passages from train-only SciQ groups to the codec's response windows."""
    candidates = {}
    for row, _, _ in records:
        if row["source"] == SCIENCE_SOURCE and row["source_id"] in support:
            identifier, text = support[row["source_id"]]
            candidates[identifier] = text
    supplements = []
    ids = iter(sorted(candidates, key=lambda item: order("support", item)))
    while len(supplements) < limit and (chunk := list(islice(ids, BATCH))):
        answers = encoder.encode_batch([candidates[identifier] for identifier in chunk])
        for identifier, tokens in zip(chunk, answers, strict=True):
            if width // 3 <= len(tokens) < width:
                supplements.append((identifier, [*tokens, SPECIAL_IDS["eos"]]))
                if len(supplements) == limit:
                    break
    targets = [(row["id"], target) for row, _, target in records] + supplements
    targets.sort(key=lambda item: order("codec", item[0]))
    shape = struct.Struct(f"<{width}H")
    with path.open("wb") as stream:
        for _, tokens in targets:
            stream.write(shape.pack(*tokens, *([SPECIAL_IDS["pad"]] * (width - len(tokens)))))
    return {"instruction_windows": len(records), "additional_sciq_passages": len(supplements),
            "tokens_including_eos": sum(len(tokens) for _, tokens in targets)}


def pack(args):
    if args.out.exists():
        raise ValueError(f"choose a new packed output directory: {args.out}")
    raw = args.data / "raw-scale" if (args.data / "raw-scale").is_dir() else args.data
    science = raw / "science.clean.jsonl"
    digest = file_digest(science)
    source_manifest = json.loads((args.instruction / "manifest.json").read_text(encoding="utf-8"))
    if source_manifest["source_file_sha256"][science.name] != digest:
        raise ValueError("SciQ source file differs from the instruction corpus manifest")
    support = sci_support(science)
    data, input_coverage = load_pairs(args.instruction)
    exclusions = Counter()
    rows = rows_by_split(data, support, exclusions, preserve_answers=args.fit_all)
    del data
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".pack-nina-", dir=args.out.parent) as temporary:
        stage = Path(temporary) / "pack"
        stage.mkdir()
        scanner = TrainingScan(args.dblocks, Path(temporary))
        kept, integrity = scanner.kept_rows(rows["train"])
        rows["train"] = [rows["train"][index] for index in kept]
        if not rows["train"]:
            raise ValueError("integrity scan found no eligible training records")
        support_keys = sorted({
            row["source_id"] for row in rows["train"]
            if row["source"] == SCIENCE_SOURCE and row["source_id"] in support
        })
        support_decisions = scanner.decisions(
            {"kind": "corpus-doc", "text": support[key][1]} for key in support_keys
        )
        support_counts = Counter()
        accepted_support = {}
        for key, decision in zip(support_keys, support_decisions, strict=True):
            support_counts[decision] += 1
            if decision == "keep":
                accepted_support[key] = support[key]
        support = accepted_support
        integrity["codec_support_counts"] = dict(support_counts)
        tokenizer = stage / "tokenizer.json"
        fit_tokenizer(fit_texts(rows["train"], support, args.tokenizer_fit_rows), tokenizer, args.vocab_size)
        vocabulary = json.loads(tokenizer.read_text(encoding="utf-8"))["model"]["vocab"]
        if sorted(vocabulary.values()) != list(range(len(vocabulary))):
            raise ValueError("the tokenizer needs contiguous IDs")
        packed_groups, stats, over_width, not_scanned = {}, {}, {}, {}
        prompt_width, response_width = args.prompt_width, args.response_width
        with Gigatoken(args.gigatoken, tokenizer) as encoder:
            if args.fit_all:
                prompt_width, response_width = fit_record_widths(rows, encoder, prompt_width, response_width)
            for split in SPLITS:
                limit = None if args.fit_all else (
                    args.max_train_per_field if split == "train" else args.max_held_out_per_field
                )
                selected, over_width[split], not_scanned[split] = tokenize_records(
                    rows.pop(split), encoder, prompt_width, response_width, limit,
                )
                if not selected:
                    raise ValueError(f"no usable records in the {split} split")
                if args.fit_all and (over_width[split] or not_scanned[split]):
                    raise ValueError(f"complete packing omitted records from the {split} split")
                packed_groups[split] = {row["group"] for row, _, _ in selected}
                stats[split] = write_split(stage, split, selected, prompt_width, response_width)
                if split == "train":
                    codec = write_codec_training(stage / "codec-train.bin", selected, support, encoder,
                                                 response_width, args.codec_support_rows)
        if sum(map(len, packed_groups.values())) != len(set.union(*packed_groups.values())):
            raise ValueError("packed groups cross split boundaries")
        write_json(stage / "manifest.json", {
            "format": 1, "seed": SEED, "prompt_width_tokens": prompt_width,
            "response_width_tokens": response_width, "special_ids": SPECIAL_IDS,
            "vocab_size": len(vocabulary), "tokenizer_sha256": file_digest(tokenizer),
            "gigatoken_sha256": file_digest(args.gigatoken),
            "packed_by_split_and_field": {split: metrics["fields"] for split, metrics in stats.items()},
            "stats": stats, "codec_training": codec, "excluded": dict(exclusions),
            "over_width": over_width, "not_scanned_after_field_limit": not_scanned,
            "input_coverage": input_coverage, "science_source_sha256": digest,
            "anti_cheat": integrity,
            "corpus_hashes": {path.name: file_digest(path) for path in sorted(stage.glob("*.bin"))},
            "records_hashes": {path.name: file_digest(path) for path in sorted(stage.glob("*.jsonl"))},
        })
        stage.rename(args.out)
    print(f"Packed {sum(stats['train']['fields'].values())} train, "
          f"{sum(stats['validation']['fields'].values())} validation and {sum(stats['test']['fields'].values())} test records")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("data", "instruction", "gigatoken", "out"):
        parser.add_argument(f"--{path}", type=Path, required=True)
    parser.add_argument("--dblocks", type=Path, default=DEFAULT_BINARY,
                        help="Unifur runtime for mandatory training integrity checks")
    parser.add_argument("--prompt-width", type=int, default=256)
    parser.add_argument("--response-width", type=int, default=128)
    parser.add_argument("--vocab-size", type=int, default=2048)
    parser.add_argument("--fit-all", action="store_true",
                        help="fit widths to include all eligible records and verify their text round trips")
    parser.add_argument("--max-train-per-field", type=int, default=12_000)
    parser.add_argument("--max-held-out-per-field", type=int, default=512)
    parser.add_argument("--tokenizer-fit-rows", type=int, default=12_000)
    parser.add_argument("--codec-support-rows", type=int, default=5000)
    args = parser.parse_args()
    if min(args.prompt_width, args.response_width, args.max_train_per_field,
           args.max_held_out_per_field, args.tokenizer_fit_rows) < 1 or args.codec_support_rows < 0:
        parser.error("widths and row limits must be positive, with zero allowed for additional codec passages")
    if not 259 <= args.vocab_size <= 65_536:
        parser.error("vocabulary must hold 256 byte values and three controls and fit in u16")
    pack(args)


if __name__ == "__main__":
    main()
