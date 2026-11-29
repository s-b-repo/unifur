"""Run Unifur's local integrity checks before packing or reusing Nina training rows."""

import argparse
from collections import Counter
from itertools import islice
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

if __package__:
    from .datasets import file_digest, write_json
else:
    from datasets import file_digest, write_json


DEFAULT_BINARY = Path(__file__).resolve().parents[2] / "target" / "release" / "dblocks"


class TrainingScan:
    def __init__(self, binary, scratch):
        self.binary = binary.resolve(strict=True)
        self.digest = file_digest(self.binary)
        self.scratch = scratch

    def decisions(self, traces):
        traces = iter(traces)
        with TemporaryDirectory(prefix="nina-integrity-", dir=self.scratch) as directory:
            path = Path(directory) / "traces.jsonl"
            while chunk := list(islice(traces, 256)):
                with path.open("w", encoding="utf-8") as stream:
                    for trace in chunk:
                        stream.write(json.dumps(trace, ensure_ascii=False) + "\n")
                result = subprocess.run(
                    [self.binary, "cheat", "inspect", "--traces", path],
                    check=True, capture_output=True, text=True,
                )
                verdicts = json.loads(result.stdout)["verdicts"]
                if len(verdicts) != len(chunk):
                    raise ValueError("integrity scanner returned a different number of verdicts")
                for verdict in verdicts:
                    decision = verdict["decision"]
                    if decision not in {"keep", "quarantine", "reject"}:
                        raise ValueError(f"unexpected integrity verdict {decision!r}")
                    yield decision

    def kept_rows(self, rows):
        counts = Counter()
        kept = []
        traces = (
            trace for row in rows for trace in (
                {"kind": "corpus-doc", "text": row["prompt"]},
                completion_trace(row),
            )
        )
        verdicts = self.decisions(traces)
        severity = {"keep": 0, "quarantine": 1, "reject": 2}
        for index, pair in enumerate(zip(verdicts, verdicts, strict=True)):
            decision = max(pair, key=severity.__getitem__)
            counts[decision] += 1
            if decision == "keep":
                kept.append(index)
        return kept, {"runtime_sha256": self.digest, "counts": dict(counts)}


def completion_trace(row):
    source = row["source"]
    hint = (row.get("grading") or {}).get("language")
    if not hint and source == "google-research-datasets/mbpp":
        hint = "python"
    if not hint and source == "gretelai/synthetic_text_to_sql":
        hint = "sql"
    return {
        "kind": "code" if row["field"] == "coding" or hint else "corpus-doc",
        "lang_hint": hint,
        "text": row["answer"],
    }


def filter_packed(pack, out, binary):
    manifest_path = pack / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = [pack / "train.jsonl", pack / "train.aligned.bin"]
    for path, key in zip(files, ("records_hashes", "corpus_hashes"), strict=True):
        if file_digest(path) != manifest[key][path.name]:
            raise ValueError(f"training artifact differs from its manifest: {path}")
    with files[0].open(encoding="utf-8") as stream:
        rows = list(map(json.loads, stream))
    stride = 2 * (manifest["prompt_width_tokens"] + manifest["response_width_tokens"])
    if stride < 2 or files[1].stat().st_size != len(rows) * stride:
        raise ValueError("training metadata and binary records disagree")
    kept, report = TrainingScan(binary, out.parent).kept_rows(rows)
    if not kept:
        raise ValueError("integrity scan found no eligible training records")
    out.mkdir()
    filtered = out / files[1].name
    with files[1].open("rb") as source, filtered.open("wb") as target:
        for index in kept:
            source.seek(index * stride)
            data = source.read(stride)
            if len(data) != stride:
                raise ValueError(f"training input lost record {index} during filtering")
            target.write(data)
    report.update(pack_manifest_sha256=file_digest(manifest_path),
                  filtered_corpus_sha256=file_digest(filtered))
    write_json(out / "anti-cheat.json", report)
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=DEFAULT_BINARY)
    args = parser.parse_args()
    filter_packed(args.pack, args.out, args.binary)
