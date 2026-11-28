"""Review held-out Nina records through the native codec and generator."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from time import perf_counter

from datasets import file_digest, write_json


SPLITS = ("train", "validation", "test")


def load_split(data, split, hashes):
    path = data / f"{split}.jsonl"
    if file_digest(path) != hashes[path.name]:
        raise ValueError(f"{path} differs from its manifest")
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    ids = {row["id"] for row in rows}
    if not rows or len(rows) != len(ids):
        raise ValueError(f"{split} must contain unique, nonempty records")
    return rows


def audit(data, manifest, requested):
    hashes = manifest.get("records_hashes", manifest["corpus_hashes"])
    seen_ids, seen_groups, prior_questions = set(), set(), set()
    heldout = None
    for split in SPLITS:
        rows = load_split(data, split, hashes)
        ids = {row["id"] for row in rows}
        groups = {row["group"] for row in rows if row.get("group")}
        if ids & seen_ids or groups & seen_groups:
            raise ValueError(f"{split} shares record IDs or groups with an earlier split")
        seen_ids.update(ids)
        seen_groups.update(groups)
        if split == requested:
            heldout = rows
            break
        prior_questions.update(question_key(row) for row in rows)
    # Some independent publishers phrase equivalent questions identically.
    # These exact normalized matches do not qualify for the held-out scores.
    clean = [(index, row) for index, row in enumerate(heldout) if question_key(row) not in prior_questions]
    return heldout, clean


def question_key(row):
    text = " ".join(row.get("question", row["prompt"]).casefold().split())
    return hashlib.sha256(text.encode()).digest()


def length_band(byte_count):
    if byte_count <= 64:
        return "1-64"
    if byte_count <= 256:
        return "65-256"
    if byte_count <= 1024:
        return "257-1024"
    return "1025+"


def sample_records(rows, per_stratum):
    groups = defaultdict(list)
    for index, row in rows:
        domain = row.get("language") or (row.get("topic", "") if row.get("grading") else "")
        groups[row["field"], domain, length_band(len(row["answer"].encode()))].append((index, row))
    selected = []
    for key in sorted(groups):
        records = sorted(groups[key], key=lambda item: hashlib.sha256(item[1]["id"].encode()).digest())
        selected.extend(records[:per_stratum] if per_stratum else records)
    return selected


def native(command, env, timeout):
    return subprocess.run(command, env=env, check=True, capture_output=True, text=True, timeout=timeout)


def read_encoded(data, split, sampled, manifest):
    prompt_width = manifest["prompt_width_tokens"]
    target_width = manifest["response_width_tokens"]
    pad, eos = (manifest["special_ids"][name] for name in ("pad", "eos"))
    aligned = data / f"{split}.aligned.bin"
    codec = data / f"{split}.codec.bin"
    for path in (aligned, codec):
        if file_digest(path) != manifest["corpus_hashes"][path.name]:
            raise ValueError(f"{path} differs from its manifest")
    aligned_frame = struct.Struct(f"<{prompt_width + target_width}H")
    codec_frame = struct.Struct(f"<{target_width}H")
    with aligned.open("rb") as pairs, codec.open("rb") as targets:
        for index, row in sampled:
            pairs.seek(index * aligned_frame.size)
            packed = list(aligned_frame.unpack(pairs.read(aligned_frame.size)))
            targets.seek(index * codec_frame.size)
            expected_target = list(codec_frame.unpack(targets.read(codec_frame.size)))
            prompt_count, target_count = row["prompt_tokens"], row["target_tokens"]
            if not 0 < prompt_count <= prompt_width or not 0 < target_count <= target_width:
                raise ValueError(f"Invalid packed widths for {row['id']}")
            prompt_pad = prompt_width - prompt_count
            target = packed[prompt_width:]
            if (packed[:prompt_pad] != [pad] * prompt_pad or target != expected_target
                    or target[target_count - 1] != eos
                    or target[target_count:] != [pad] * (target_width - target_count)):
                raise ValueError(f"Invalid record framing for {row['id']}")
            yield packed[prompt_pad:prompt_width], target


def native_reconstruct(args, encoded, work, env):
    reconstructed = []
    inputs = work / "codec-input.json"
    outputs = work / "codec-output.json"
    for start in range(0, len(encoded), 16):
        batch = [target for _, target in encoded[start:start + 16]]
        inputs.write_text(json.dumps(batch), encoding="utf-8")
        native([args.binary, "ncm", "tokenizer", "reconstruct", "--checkpoint", args.codec,
                "--token-ids", inputs, "--out", outputs], env, args.timeout)
        rows = json.loads(outputs.read_text(encoding="utf-8"))
        if len(rows) != len(batch) or any(len(row) != len(batch[0]) for row in rows):
            raise ValueError("Native reconstruction changed the batch shape")
        reconstructed.extend(rows)
    return reconstructed


def generate(args, prompts, width, work, env):
    def complete(item):
        index, prompt = item
        path = work / f"prompt-{index}.json"
        response = work / f"reply-{index}.json"
        path.write_text(json.dumps(prompt), encoding="utf-8")
        start = perf_counter()
        try:
            native([args.binary, "ncm", "generate", "--tokenizer", args.codec, "--generator", args.generator,
                    "--prompt-token-ids", path, "--token-ids-json", response, "--temperature", "0",
                    "--token-temperature", "0"], env, args.timeout)
            rows = json.loads(response.read_text(encoding="utf-8"))
            if len(rows) != 1 or len(rows[0]) != width:
                raise ValueError("Native generation changed the target width")
            return {"ids": rows[0], "seconds": perf_counter() - start}
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            return {"error": type(error).__name__, "seconds": perf_counter() - start}
        finally:
            path.unlink(missing_ok=True)
            response.unlink(missing_ok=True)

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        return list(pool.map(complete, enumerate(prompts)))


def score(candidate, expected, target_count, specials):
    eos, bos, pad = (specials[key] for key in ("eos", "bos", "pad"))
    stop = candidate.index(eos) if eos in candidate else len(candidate)
    visible = candidate[:stop]
    invalid = any(token in (bos, pad) for token in visible)
    matching_tokens = sum(actual == target for actual, target in zip(candidate[:target_count], expected[:target_count]))
    content_count = target_count - 1
    matching_content = sum(actual == target for actual, target in zip(visible[:content_count], expected[:content_count]))
    return {"exact_through_eos": candidate[:target_count] == expected[:target_count],
            "response_tokens_correct": matching_tokens, "response_tokens_expected": target_count,
            "content_tokens_correct": matching_content, "content_tokens_expected": content_count,
            "eos_at_reference_position": stop < len(candidate) and stop == content_count,
            "terminated": stop < len(candidate), "nonempty": any(token not in (bos, pad) for token in visible),
            "invalid_special": invalid}, visible


def summarized(rows):
    metrics = ("exact_through_eos", "terminated", "nonempty", "invalid_special", "error")
    report = {"cases": len(rows), **{key: sum(bool(row.get(key)) for row in rows) for key in metrics}}
    for key in ("response_tokens_correct", "response_tokens_expected", "content_tokens_correct",
                "content_tokens_expected", "eos_at_reference_position"):
        if any(key in row for row in rows):
            report[key] = sum(row.get(key, 0) for row in rows)
    return report


def xsum(args, cases, work, env):
    root = args.xsum_root.resolve()
    source = work / "xsum-input.json"
    dest = work / "xsum-output.json"
    source.write_text(json.dumps(cases, ensure_ascii=False), encoding="utf-8")
    python = root / ".venv/bin/python"
    native([python, "-B", Path(__file__).resolve(), "--xsum-worker", root, source, dest,
            str(args.threads)], env, max(args.timeout * len(cases), args.timeout))
    return json.loads(dest.read_text(encoding="utf-8"))


def xsum_worker(root, source, dest, threads):
    sys.path.insert(0, str(root / "instruction"))
    from probe_xsum_codec import CONTEXT, EOS, PAD, OmegaConf, Tokenizer, VQVAE, decode_surface, read_weights, torch

    torch.set_num_threads(threads)
    tokenizer = Tokenizer.from_file(str(root / "checkpoints/gpt2/tokenizer.json"))
    config = OmegaConf.load(root / "vendor/ncm/config/eval/xsum.yaml")
    codec = VQVAE(**config.tokenizer.vqvae).eval()
    codec.load_state_dict(read_weights("tokenizer.pt")["model"], strict=True, assign=True)
    unigram = read_weights("generator.pt")["inference"]["token_unigram"]
    cases = json.loads(source.read_text(encoding="utf-8"))
    results = []
    with torch.inference_mode():
        for case in cases:
            ids = tokenizer.encode(case["answer"]).ids + [EOS]
            row = {"id": case["id"], "field": case["field"], "target_tokens": len(ids),
                   "length_band": length_band(len(case["answer"].encode())), "fits": len(ids) <= CONTEXT}
            if row["fits"]:
                tokens = torch.tensor([ids + [PAD] * (CONTEXT - len(ids))])
                logits = codec.decode(codec.encode(tokens))
                for name, prediction in (("greedy", logits.argmax(dim=-1)[0].tolist()),
                                         ("released_decoder", decode_surface(logits, unigram))):
                    stop = prediction.index(EOS) if EOS in prediction else len(prediction)
                    row[name] = {
                        "exact_through_eos": prediction[:len(ids)] == ids, "terminated": stop < len(prediction),
                        "nonempty": any(token != PAD for token in prediction[:stop]),
                        "invalid_special": PAD in prediction[:stop],
                        "response_tokens_expected": len(ids),
                        "response_tokens_correct": sum(actual == expected for actual, expected in zip(prediction, ids)),
                    }
            results.append(row)
    write_json(dest, {"target_positions": CONTEXT, "predictions": results,
                      "tokenizer_sha256": file_digest(root / "checkpoints/gpt2/tokenizer.json")})


def prepare_review(args):
    manifest_path = args.data / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records_hashes = manifest.get("records_hashes", manifest["corpus_hashes"])
    heldout, clean = audit(args.data, manifest, args.split)
    sampled = sample_records(clean, args.samples_per_stratum)
    if not sampled:
        raise ValueError("No independent held-out cases remain after the split audit")
    metadata = {"split": args.split, "samples_per_field_and_length": args.samples_per_stratum,
                "heldout_rows": len(heldout), "excluded_seen_prompts": len(heldout) - len(clean),
                "heldout_by_field": dict(Counter(row["field"] for _, row in clean)),
                "packing_over_width": manifest.get("over_width", {}).get(args.split, {}),
                "target_positions": manifest["response_width_tokens"],
                "sha256": {"manifest": file_digest(manifest_path),
                           "heldout": records_hashes[f"{args.split}.jsonl"]}}
    return manifest, sampled, metadata


def compare_xsum(baseline, native_results=()):
    by_id = {row["id"]: row for row in native_results}
    eligible = [row for row in baseline["predictions"] if row["fits"]]
    baseline["fit_cases"] = len(eligible)
    baseline["sampled_cases"] = len(baseline["predictions"])
    baseline["common_cases"] = {
        name: summarized([row[name] for row in eligible]) for name in ("released_decoder", "greedy")
    }
    if by_id:
        baseline["common_cases"]["native_codec"] = summarized([by_id[row["id"]]["codec"] for row in eligible])
    for key in ("field", "length_band"):
        groups = defaultdict(list)
        for row in baseline["predictions"]:
            groups[row[key]].append(row)
        baseline[f"by_{key}"] = {
            name: {"cases": len(rows), "fit_cases": sum(row["fits"] for row in rows),
                   "released_decoder_exact": sum(row.get("released_decoder", {}).get("exact_through_eos", False)
                                                 for row in rows)}
            for name, rows in sorted(groups.items())
        }
    return baseline


def read_xsum_baseline(path, report, sampled):
    saved = json.loads(path.read_text(encoding="utf-8"))
    if saved["split"] != report["split"] or saved["sha256"] != report["sha256"]:
        raise ValueError("The XSum baseline uses a different pack or held-out split")
    baseline_limit = saved["samples_per_field_and_length"]
    if type(baseline_limit) is not int or baseline_limit < 0:
        raise ValueError("Invalid XSum baseline sample limit")
    expected = [{"id": row["id"], "field": row["field"], "length_band": length_band(len(row["answer"].encode()))}
                for _, row in sample_records(sampled, baseline_limit)]
    baseline = saved["xsum"]
    for row in baseline["predictions"]:
        count = row["target_tokens"]
        if type(count) is not int or count < 1 or row["fits"] != (count <= 48):
            raise ValueError("The saved XSum baseline has an invalid target token count")
    actual = [{key: row[key] for key in ("id", "field", "length_band")} for row in baseline["predictions"]]
    if baseline["target_positions"] != 48 or actual != expected:
        raise ValueError("The XSum baseline differs from the deterministic sample or the review omits sampled cases")
    baseline["report_sha256"] = file_digest(path)
    return baseline


def review(args):
    from gigatoken import Gigatoken
    from numeric_adapter import NumericAdapter

    manifest, sampled, result = prepare_review(args)
    vocabulary = args.data / "tokenizer.json"
    if file_digest(vocabulary) != manifest["tokenizer_sha256"]:
        raise ValueError("Vocabulary differs from the pack manifest")
    cases = [row for _, row in sampled]
    encoded = list(read_encoded(args.data, args.split, sampled, manifest))
    env = {**os.environ, "RAYON_NUM_THREADS": str(args.threads), "MATMUL_NUM_THREADS": str(args.threads)}
    specials = manifest["special_ids"]
    adapter_path = getattr(args, "numeric_adapter", None)
    adapter = NumericAdapter(adapter_path, file_digest(args.generator)) if adapter_path is not None else None
    baseline = read_xsum_baseline(args.xsum_baseline, result, sampled) if args.xsum_baseline is not None else None
    with (tempfile.TemporaryDirectory(prefix="nina-review-", dir=args.out.parent) as directory,
          Gigatoken(args.encoder, vocabulary) as tokenizer):
        work = Path(directory)
        rebuild = tokenizer.encode_batch([row["answer"] for row in cases])
        rebuilt_prompts = tokenizer.encode_batch([row["prompt"] for row in cases])
        if any(target[:row["target_tokens"]] != ids + [specials["eos"]] or prompt != prompt_ids
               for row, (prompt, target), ids, prompt_ids in zip(cases, encoded, rebuild, rebuilt_prompts, strict=True)):
            raise ValueError("Held-out records differ from Gigatoken re-encoding")
        reconstructed = native_reconstruct(args, encoded, work, env)
        width = manifest["response_width_tokens"]
        generated = [{} for _ in cases]
        if args.generator:
            pending = []
            for index, (case, (prompt, _)) in enumerate(zip(cases, encoded, strict=True)):
                ids = (adapter.token_ids(case["question"], tokenizer, width, manifest["vocab_size"], specials)
                       if adapter is not None and not case.get("evidence") else None)
                if ids is None:
                    pending.append((index, prompt))
                else:
                    generated[index] = {"ids": ids + [specials["pad"]] * (width - len(ids)),
                                        "response_source": "calculation_adapter"}
            native_rows = generate(args, [prompt for _, prompt in pending], width, work, env)
            for (index, _), native_row in zip(pending, native_rows, strict=True):
                generated[index] = native_row
        results, visible = [], []
        for case, (_, expected), reconstruction, generation in zip(cases, encoded, reconstructed, generated):
            row = {key: case[key] for key in ("id", "field", "source", "answer", "prompt", "target_tokens")}
            row["answer_bytes"] = len(case["answer"].encode())
            row["length_band"] = length_band(row["answer_bytes"])
            row["codec"], _ = score(reconstruction, expected, case["target_tokens"], specials)
            if generation:
                row["generation"] = generation
                if "ids" in generation:
                    measures, answer_ids = score(generation.pop("ids"), expected, case["target_tokens"], specials)
                    generation.update(measures)
                    if not measures["invalid_special"]:
                        visible.append((generation, answer_ids))
            results.append(row)
        outputs = tokenizer.decode_batch([ids for _, ids in visible]) if visible else []
        for (generation, _), output in zip(visible, outputs):
            generation["output"] = output
        if args.xsum_root:
            baseline = xsum(args, cases, work, env)

    by_field = defaultdict(list)
    by_length = defaultdict(list)
    for row in results:
        by_field[row["field"]].append(row)
        by_length[row["length_band"]].append(row)

    def summary(rows):
        result = {"codec": summarized([row["codec"] for row in rows])}
        if args.generator:
            result["generator"] = summarized([row["generation"] for row in rows])
        return result

    result["sha256"].update(runtime=file_digest(args.binary), encoder=file_digest(args.encoder),
                           vocabulary=file_digest(vocabulary), codec=file_digest(args.codec),
                           generator=file_digest(args.generator) if args.generator else None)
    if adapter_path is not None:
        result["sha256"]["numeric_adapter"] = file_digest(adapter_path)
    result.update(total=summary(results),
                  by_field={key: summary(rows) for key, rows in sorted(by_field.items())},
                  by_length={key: summary(rows) for key, rows in sorted(by_length.items())},
                  predictions=results)
    if baseline:
        result["xsum"] = compare_xsum(baseline, results)
    return result


def main():
    if sys.argv[1:2] == ["--xsum-worker"]:
        root, source, dest = map(Path, sys.argv[2:5])
        xsum_worker(root, source, dest, int(sys.argv[5]))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("binary", "encoder", "codec"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--generator", type=Path)
    parser.add_argument("--numeric-adapter", type=Path, help="score a calculation adapter with the selected generator")
    baseline = parser.add_mutually_exclusive_group()
    baseline.add_argument("--xsum-root", type=Path, help="Local nina-local checkout with the original XSum weights")
    baseline.add_argument("--xsum-baseline", type=Path, help="Reuse a matching report from --xsum-only")
    parser.add_argument("--xsum-only", action="store_true", help="Run the XSum baseline before native training")
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--samples-per-stratum", type=int, default=4, help="0 reviews the entire independent split")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=120, help="Per native invocation in seconds")
    args = parser.parse_args()
    if min(args.jobs, args.threads, args.timeout) < 1 or args.samples_per_stratum < 0:
        parser.error("jobs, threads and timeout must be positive, and sample count must be nonnegative")
    if args.numeric_adapter is not None and (args.generator is None or args.xsum_only):
        parser.error("--numeric-adapter requires native generator evaluation")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.xsum_only:
        if args.xsum_root is None:
            parser.error("--xsum-only requires --xsum-root")
        _, sampled, result = prepare_review(args)
        with tempfile.TemporaryDirectory(prefix="nina-review-", dir=args.out.parent) as directory:
            baseline = xsum(args, [row for _, row in sampled], Path(directory), os.environ)
        result["xsum"] = compare_xsum(baseline)
        summary = result["xsum"]["common_cases"]
    else:
        if not all((args.binary, args.encoder, args.codec)):
            parser.error("native evaluation requires --binary, --encoder and --codec")
        result = review(args)
        summary = result["total"]
    write_json(args.out, result)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
