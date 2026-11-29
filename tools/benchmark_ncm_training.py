#!/usr/bin/env python3
"""Run reproducible CPU NCM training ablations on synthetic text."""

import argparse
from collections import Counter
from difflib import SequenceMatcher
import hashlib
import json
from math import log2
import os
from pathlib import Path
import random
import re
import struct
import subprocess
import time


BASE_WIDTH = 64
PREFIX_WIDTH = 16
VAL_WINDOWS = 16
TEMPLATES = {
    "addition": "Add {a:03}+{b:03}={n:03}. Record it in row {i:04}.\n",
    "subtraction": "Sub {a:03}-{b:03}={n:03}. Check the result in row {i:04}.\n",
    "sequence": "Seq {a:03}, {b:03}, {n:03}. Continue sequence {i:04}.\n",
}
ENCODINGS = ("byte", "patch2", "patch4", "bpe", "cross-word-bpe", "entropy-patch")


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def document(kind, index):
    a = 101 + index % 613
    b = 11 + index % 83
    if kind == "addition":
        n = a + b
    else:
        n = a - b if kind == "subtraction" else 2 * b - a
    return (TEMPLATES[kind].format(a=a, b=b, n=n, i=index) * 2).encode()


def merge_pair(values, pair, value):
    merged = []
    i = 0
    while i < len(values):
        if i + 1 < len(values) and (values[i], values[i + 1]) == pair:
            merged.append(value)
            i += 2
        else:
            merged.append(values[i])
            i += 1
    return merged


class Encoding:
    def __init__(self, name, documents):
        self.name = name
        self.symbols = [bytes([i]) for i in range(256)] + [b""] * 3
        self.patches = {}
        self.merges = []
        if name.startswith("patch"):
            self.width = int(name[-1])
        if name == "entropy-patch":
            self.boundaries = self.entropy_boundaries(documents)
        if name.startswith("patch") or name == "entropy-patch":
            min_width = 2 if name == "entropy-patch" else self.width
            counts = Counter(chunk for doc in documents for chunk in self.chunks(doc))
            for patch, _ in counts.most_common(128):
                if len(patch) >= min_width:
                    self.patches[patch] = len(self.symbols)
                    self.symbols.append(patch)
        elif name.endswith("bpe"):
            sequences = [list(chunk) for doc in documents for chunk in self.chunks(doc)]
            for _ in range(64):
                counts = Counter(pair for seq in sequences for pair in zip(seq, seq[1:]))
                if not counts:
                    break
                pair, count = min(counts.items(), key=lambda item: (-item[1], item[0]))
                if count < 2:
                    break
                token = len(self.symbols)
                self.symbols.append(self.symbols[pair[0]] + self.symbols[pair[1]])
                self.merges.append((pair, token))
                sequences = [merge_pair(seq, pair, token) for seq in sequences]

    @staticmethod
    def entropy_boundaries(documents):
        """Fit a causal byte bigram model and find high-entropy contexts."""
        counts = [Counter() for _ in range(256)]
        for doc in documents:
            for previous, following in zip(doc, doc[1:]):
                counts[previous][following] += 1
        boundaries = set()
        for previous, following in enumerate(counts):
            # A unit of prior mass spread uniformly over the byte alphabet.
            total = following.total() + 1
            probabilities = [(following[b] + 1 / 256) / total for b in range(256)]
            if -sum(p * log2(p) for p in probabilities) > 2.0:
                boundaries.add(previous)
        return boundaries

    def chunks(self, data):
        if self.name.startswith("patch"):
            return [data[i:i + self.width] for i in range(0, len(data), self.width)]
        if self.name == "entropy-patch":
            chunks = []
            start = 0
            for end in range(1, len(data)):
                length = end - start
                if length == 8 or (length >= 2 and data[end - 1] in self.boundaries):
                    chunks.append(data[start:end])
                    start = end
            chunks.append(data[start:])
            return chunks
        if self.name == "bpe":
            return re.findall(rb"[A-Za-z]+|[0-9]+|[ \t\r\n]+|[^A-Za-z0-9 \t\r\n]+", data)
        return [data]

    def encode(self, data):
        result = []
        for chunk in self.chunks(data):
            if chunk in self.patches:
                result.append(self.patches[chunk])
            else:
                values = list(chunk)
                for pair, token in self.merges:
                    values = merge_pair(values, pair, token)
                result.extend(values)
        return result

    def decode(self, tokens):
        return b"".join(self.symbols[token] for token in tokens)

    def corpus(self, path, documents):
        tokens = []
        for doc in documents:
            ids = self.encode(doc)
            if self.decode(ids) != doc:
                raise ValueError(f"{self.name} failed to round-trip the input")
            tokens.extend((256, *ids, 257))
        path.write_bytes(struct.pack(f"<{len(tokens)}H", *tokens))
        return sum(map(len, documents)) / len(tokens)


def corpora(seed):
    rng = random.Random(seed)
    kinds = list(TEMPLATES)
    by_kind = {kind: [document(kind, index) for index in range(1, 65)] for kind in kinds}
    shared = [document(kind, index) for kind in kinds for index in range(301, 365)]
    val = [document(kind, index) for kind in kinds for index in range(201, 217)]
    balanced = [doc for kind in kinds for doc in by_kind[kind]]
    train = balanced + by_kind["addition"] * 4
    random_subset = rng.sample(train, len(balanced))
    for split in (shared, val, balanced, train, random_subset):
        rng.shuffle(split)
    if set(val) & (set(train) | set(shared)):
        raise ValueError("validation documents overlap with training")
    return {"train": train, "val": val, "balanced": balanced, "random-subset": random_subset, "shared": shared}


def run(binary, log, *args):
    start = time.monotonic()
    env = dict(os.environ, RAYON_NUM_THREADS="2")
    with log.open("w", encoding="utf-8") as output:
        subprocess.run([str(binary), *map(str, args)], env=env, stdout=output, stderr=subprocess.STDOUT, check=True)
    return time.monotonic() - start


def checkpoint(folder, name):
    matches = sorted(folder.glob(f"ncm-{name}-*.mpk"))
    if len(matches) != 1:
        raise ValueError(f"expected one {name} checkpoint in {folder}, found {len(matches)}")
    return matches[0].resolve()


def fit_codec(binary, out, name, encoding, splits, steps, seed):
    start = time.monotonic()
    folder = out / name
    folder.mkdir()
    density = {
        split: encoding.corpus(folder / f"{split}.bin", docs)
        for split, docs in splits.items()
        if name == "byte" or split in ("train", "val")
    }
    width = max(8, round(BASE_WIDTH / density["train"]))
    if name == "byte":
        width = BASE_WIDTH
    config = {
        "vocab": len(encoding.symbols), "latent_dim": 16, "codebook_size": 32,
        "schedule": {"lengths": [max(1, width // 8), width // 4, width // 2, width]},
        "encoder_blocks": 0, "decoder_blocks": 1, "heads": 2, "mlp_ratio": 2,
        "ema_decay": 0.95, "commitment_beta": 0.25, "nested_dropout": 0.5,
        "dead_code_threshold": 0.03, "restart_every": 20,
    }
    write_json(folder / "codec-config.json", config)
    preparation_seconds = time.monotonic() - start
    elapsed = run(binary, folder / "codec.log", "ncm", "tokenizer", "train",
                  "--corpus", folder / "train.bin", "--val-corpus", folder / "val.bin",
                  "--config", folder / "codec-config.json", "--out", folder / "codec",
                  "--steps", steps, "--batch-size", 8, "--val-windows", VAL_WINDOWS, "--seed", seed)
    codec = checkpoint(folder / "codec", "tokenizer")
    run(binary, folder / "codec-eval.log", "ncm", "tokenizer", "eval", "--checkpoint", codec,
        "--val-corpus", folder / "val.bin", "--val-windows", VAL_WINDOWS, "--report-json", folder / "codec-eval.json")
    quality = read_json(folder / "codec-eval.json")["sets"][0]["levels"][-1]
    write_json(folder / "vocab.json", [word.hex() for word in encoding.symbols])
    return {"folder": folder, "checkpoint": codec, "width": width, "density": density,
            "elapsed": elapsed, "preparation_seconds": preparation_seconds,
            "quality": quality, "vocab": config["vocab"]}


def generate_probes(binary, folder, codec, generator, encoding, validation):
    prompts = []
    for kind in (b"Add ", b"Sub "):
        for doc in [doc for doc in validation if doc.startswith(kind)][:3]:
            before, marker, after = doc.partition(b"=")
            prompts.append((before + marker, after[:4]))
    scores = []
    for index, (prompt, expected) in enumerate(prompts):
        input_ids, output_ids = folder / f"prompt-{index}.json", folder / f"tokens-{index}.json"
        ids = encoding.encode(prompt)
        if len(ids) > PREFIX_WIDTH:
            raise ValueError(f"{encoding.name} cannot fit probe {prompt!r} in {PREFIX_WIDTH} tokens")
        write_json(input_ids, ids)
        run(binary, folder / f"generate-{index}.log", "ncm", "generate", "--tokenizer", codec,
            "--generator", generator, "--prompt-token-ids", input_ids, "--token-ids-json", output_ids,
            "--thinking-steps", 2, "--temperature", 0, "--token-temperature", 0)
        actual = encoding.decode(read_json(output_ids)[0])[:len(expected)]
        scores.append({"prompt": prompt.decode(), "expected": expected.decode(), "actual_hex": actual.hex(),
                       "exact": actual == expected, "similarity": SequenceMatcher(None, actual, expected).ratio()})
    return scores


def train(binary, out, name, codec, flags, steps, seed, encoding, validation, split="train", parent=None):
    folder = out / name
    folder.mkdir()
    density = codec["density"]["train"]
    write_json(folder / "model.json", {"hidden": 32, "heads": 2, "blocks": 2, "mlp_ratio": 2,
                                      "prompt_len": PREFIX_WIDTH, "thinking_steps": 2, "alpha": 0.5,
                                      "corruption": {"self_prob": 0.25}})
    elapsed = run(binary, folder / "train.log", "ncm", "train", "--config", folder / "model.json",
                  "--tokenizer", codec["checkpoint"], "--corpus", codec["folder"] / f"{split}.bin",
                  "--val-corpus", codec["folder"] / "val.bin", "--out", folder / "checkpoint",
                  "--steps", steps, "--batch-size", 4, "--warmup", max(1, steps // 10),
                  "--val-windows", VAL_WINDOWS, "--val-every", max(1, steps // 8), "--seed", seed,
                  "--paired-batch-sampling",
                  "--report-json", folder / "train.json", *flags,
                  *(["--warm-start", parent] if parent else []))
    report = read_json(folder / "train.json")
    if report["steps_taken"] != steps:
        raise ValueError(f"{name} took {report['steps_taken']} of {steps} requested steps")
    model = checkpoint(folder / "checkpoint", "generator")
    probes = generate_probes(binary, folder, codec["checkpoint"], model, encoding, validation)
    raw_bytes = report["compute"]["target_tokens"] * codec["density"].get(split, density)
    return model, {
        "case": name, "codec": codec["folder"].name, "split": split, "steps": steps,
        "flags": flags, "warm_start": parent is not None,
        "validation_id": report["validation_id"], "validation_ce": report["val_end"]["weighted"],
        "val_curve": report["val_curve"], "estimated_raw_target_bytes": raw_bytes,
        "train_seconds": report["train_secs"], "process_seconds": elapsed,
        "compute": report["compute"], "codec_seconds": codec["elapsed"], "probes": probes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--codec-steps", type=int, default=96)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--byte-only", action="store_true", help="Repeat just the byte-codec cases")
    parser.add_argument("--budget-follow-up", action="store_true",
                        help="Compare longer byte-codec runs with the same learning-rate horizons")
    args = parser.parse_args()
    if args.steps < 4 or args.codec_steps < 1 or args.seed < 0:
        parser.error("use at least four generator steps, one codec step, and a nonnegative seed")
    binary = args.binary.resolve(strict=True)
    out = args.out.resolve()
    out.mkdir(parents=True)
    start = time.monotonic()
    splits = corpora(args.seed)
    corpus_seconds = time.monotonic() - start
    with binary.open("rb") as executable:
        binary_hash = hashlib.file_digest(executable, "sha256").hexdigest()
    results = {"seed": args.seed, "binary_sha256": binary_hash, "codec_steps": args.codec_steps,
               "corpus_seconds": corpus_seconds,
               "splits": {split: {"documents": len(docs), "unique": len(set(docs))} for split, docs in splits.items()},
               "codecs": {}, "runs": []}
    for name in ("byte",) if args.byte_only else ENCODINGS:
        start = time.monotonic()
        encoding = Encoding(name, splits["train"] + splits["shared"])
        vocabulary_seconds = time.monotonic() - start
        codec = fit_codec(binary, out, name, encoding, splits, args.codec_steps, args.seed)
        codec["preparation_seconds"] += vocabulary_seconds
        results["codecs"][name] = {key: value for key, value in codec.items() if key not in ("folder", "checkpoint")}
        combined = ["--refinement-blocks", 1, "--fine-level-start", 2, "--fine-level-blocks", 1,
                    "--single-pass-probability", 0.75, "--self-condition-step-probability", 0.25,
                    "--level-cost-exponent", 0.5, "--trim-prompt-padding", "--cache-attractor-norms",
                    "--cache-codec-windows", 1024]
        if name == "byte":
            cases = [
                ("baseline", [], "train"),
                ("reuse", ["--trim-prompt-padding", "--cache-attractor-norms", "--cache-codec-windows", 1024], "train"),
                ("one-pass", ["--single-pass-probability", 1], "train"),
                ("self-off", ["--self-prob", 0], "train"),
                ("self-scheduled", ["--self-condition-step-probability", 0.25], "train"),
                ("short-refinement", ["--refinement-blocks", 1], "train"),
                ("mixed-depth", ["--single-pass-probability", 0.75, "--refinement-blocks", 1], "train"),
                ("fine-depth", ["--fine-level-start", 2, "--fine-level-blocks", 1], "train"),
                ("cost-sampled", ["--level-cost-exponent", 0.5], "train"),
                ("one-step-grad", ["--relax-grad", "one-step"], "train"),
                ("balanced", [], "balanced"),
                ("random-subset", [], "random-subset"),
                ("combined-unfiltered", combined, "train"),
                ("combined", combined, "balanced"),
                ("shared-base", [], "shared"),
            ]
        else:
            cases = [(f"{name}-combined", combined, "train")]
        for case, flags, split in cases:
            model, report = train(binary, out, case, codec, flags, args.steps, args.seed, encoding, splits["val"], split)
            results["runs"].append(report)
            if case == "shared-base":
                for candidate, parent in (("cold-specialist", None), ("warm-specialist", model)):
                    _, extra = train(binary, out, candidate, codec, combined, args.steps // 2,
                                     args.seed, encoding, splits["val"], "balanced", parent)
                    results["runs"].append(extra)
            write_json(out / "results.json", results)
            print(f"{case:<22} {report['train_seconds']:8.2f} s   CE {report['validation_ce']:.4f}", flush=True)
        if name == "byte" and args.budget_follow_up:
            refine = ["--refinement-blocks", 1, "--self-condition-step-probability", 0.25,
                      "--trim-prompt-padding", "--cache-attractor-norms"]
            for case, multiplier, flags, split in (("baseline-2x", 2, [], "train"),
                                                   ("self-refine-extended", 2, refine, "train"),
                                                   ("balanced-refine-extended", 2, refine, "balanced"),
                                                   ("baseline-3x", 3, [], "train"),
                                                   ("combined-extended", 3, combined, "train")):
                _, report = train(binary, out, case, codec, flags, multiplier * args.steps, args.seed,
                                  encoding, splits["val"], split)
                results["runs"].append(report)
                write_json(out / "results.json", results)
                print(f"{case:<22} {report['train_seconds']:8.2f} s   CE {report['validation_ce']:.4f}", flush=True)
    baseline = results["runs"][0]
    for report in results["runs"]:
        if report["validation_id"] == baseline["validation_id"]:
            threshold = baseline["validation_ce"]
            report["baseline_ce_target"] = threshold
            report["first_at_baseline_ce"] = next((point for point in report["val_curve"]
                                                  if point["weighted"] <= threshold), None)
    write_json(out / "results.json", results)


if __name__ == "__main__":
    main()
