"""Read the reviewed Nina pack and account for every source and split."""

import hashlib
import json
from collections import Counter


FIELDS = ("coding", "general", "mathematics", "science", "security", "technology")
PUBLIC_SOURCES = {
    "allenai/ai2_arc:ARC-Challenge:train", "allenai/sciq", "google-research-datasets/mbpp",
    "gretelai/synthetic_text_to_sql", "microsoft/orca-math-word-problems-200k",
    "openai/grade-school-math:train", "https://www.rfc-editor.org/rfc/rfc5737.html",
    "https://man7.org/linux/man-pages/man1/stat.1.html",
    "https://kubernetes.io/docs/concepts/configuration/manage-resources-containers/",
    "https://www.cisa.gov/cross-sector-cybersecurity-performance-goals",
}
REVIEWED_SOURCES = {
    "nina-local/instruction/reviewed-defensive-concepts", "Local assessment evidence policy",
    "m-a-p/CodeFeedback-Filtered-Instruction", "theblackcat102/evol-codealpaca-v1",
}
SECURITY_SOURCES = {"nina-local/instruction/reviewed-defensive-concepts", "Local assessment evidence policy",
                    "https://www.cisa.gov/cross-sector-cybersecurity-performance-goals"}


def frame(row):
    evidence = [item.strip() for item in row.get("evidence", ()) if item.strip()]
    prefix = ("Evidence:\n" + "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in evidence)
              if evidence else "")
    return f"{prefix}Question:\n{row['prompt']}\nAnswer:\n"


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
    temp.replace(path)


def load_pairs(directory):
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    groups = {}
    encountered_ids = set()
    coverage = {"pack_manifest_sha256": file_digest(manifest_path), "splits": {}}
    data = {}
    for split in ("train", "validation"):
        path = directory / f"{split}.jsonl"
        actual = Counter()
        included = Counter()
        excluded = Counter()
        fields = {field: [] for field in FIELDS}
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                identifier, source, field = row["id"], row["source"], row["field"]
                if identifier in encountered_ids:
                    raise ValueError(f"duplicate record ID in {split}")
                encountered_ids.add(identifier)
                group = row.get("group")
                if group and groups.setdefault(group, split) != split:
                    raise ValueError(f"group overlaps training and validation: {group}")
                actual[field] += 1
                approved = source in PUBLIC_SOURCES or source.startswith("Geometry3K:")
                approved |= source in REVIEWED_SOURCES or source.startswith("TRISKELE-PLAN.md#")
                if field == "security":
                    approved &= source in SECURITY_SOURCES
                if not approved:
                    excluded["private_session" if source.startswith("claude-training-export/") else "source_not_reviewed"] += 1
                    continue
                if not row["question"].strip() or not row["answer"].strip():
                    raise ValueError(f"empty training text in {source}")
                fields[field].append(row)
                included[source] += 1
        if actual != manifest["accepted_by_split_and_field"][split]:
            raise ValueError(f"record counts differ from manifest for {split}")
        data[split] = fields
        coverage["splits"][split] = {
            "input_sha256": file_digest(path),
            "available_by_field": dict(actual),
            "included_by_field": {field: len(rows) for field, rows in fields.items()},
            "included_by_source": dict(included), "excluded": dict(excluded),
        }
    return data, coverage
