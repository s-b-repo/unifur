# Vendored/adapted into tools/nina from external pack_code_corpus.py (see gate_view.py).
# --screen-bin is optional (built-in gate_view screen otherwise); jobs/upcycle-jobs ported
# with in-repo defaults (sizing/domains files optional, trainer binaries stay {run_dir}/bin
# placeholders the queue substitutes).
"""Pack a permissively licensed code sample into trainer rows for the shared byte base and the code experts.

Standard library only. Commands in this vendored copy:

    python3 -B tools/pack_code_corpus.py pack --content ROOT/content [--selection ROOT/selection] --out DIR \
        [--screen-bin RUN/bin/expert_modules] [--eval FILE]... [--manifest-dir RUN/pretrain/packs] \
        [--context 1024] [--base-mb 160] [--markdown-share 0.25] [--wait-for-input | --allow-partial]
    python3 -B tools/pack_code_corpus.py families --content ROOT/content [--selection ROOT/selection] --out REPORT

Input (the input root is a parameter): ``content/<Folder>/shard-NNNNN.jsonl``, one file per line with
``blob_id`` (SHA-1 of the bytes), ``contract_key`` (a coding key of ``domains-v1.json``, or
``base_markdown`` for the base-only Markdown), ``repo_name``, ``path``, ``detected_licenses``,
``license_type``, ``split`` (train/val/test by repo hash), ``order_key``, ``src_encoding``, ``text``;
``content/DONE.json`` once complete; optionally ``selection/SUMMARY.json`` (recorded by digest) and
``selection/<Folder>.jsonl`` (then every record must be listed there). Folders are discovered, and each
folder's stratum is its records' ``contract_key`` (JavaScript and TypeScript folders both feed
``js_ts``, HTML and CSS both feed ``web``). A record whose ``license_type`` is present and not
``permissive`` is skipped and counted.

Rows: ``LanguageBatch::load`` rows (unifur ``src/student.rs``): ``{"prompt": "", "completion": <chunk>,
"language": <registry name>, "eos": <bool>, ...}`` plus provenance (``id``, ``domain``, ``source``,
``split``, ``repo``, ``path``, ``blob_id``, ``license``, ``chunk``, ``chunks``). ``eos`` is true only for
a file's last chunk: the loader appends and supervises EOS for those rows alone, so the model never
learns a document end in the middle of a file. The loader tokenizes ``BOS + prompt + completion (+ EOS)``
and truncates at the model's context, so a chunk holds at most ``context - 2`` UTF-8 bytes and nothing
is cut. The prompt is empty: a pretraining row is plain next-byte prediction over the
whole chunk (no repository convention for a code prompt exists; the teacher packs keep the instruction
format for fine-tuning).

Chunking. A file is cut at line boundaries; only a line longer than the budget is hard-cut, at a
character boundary. Cuts are placed where the trainer's own gate will accept the chunk: the loader
drops a row whose completion has unbalanced delimiters, an open code fence, ... (unifur
``cheat::CheatGate``, ``data-broken``), and the trainer refuses to start when its loader dropped any
row. So the chunker mirrors the gate's line lexer (``cheat::view_lines``: comments, strings, block
comments and Python triple quotes per scanner family) and takes the longest prefix that fits the
budget, ends outside a block comment or triple-quoted string, keeps code fences paired and, for a
family the gate balance-checks, is delimiter-balanced on its own. When no such prefix exists (a block
longer than the budget), the cut goes right after the line that opened it, so the block's body chunks
balance and only the opener/closer scaffolding is lost.

Screening. Every candidate row, and every file as one whole-text row, is screened. With
``--screen-bin`` that is ``expert_modules screen-traces``, which applies, per row and exactly
as the pipeline does: the trainer loader's AntiCheat gate
(``CheatGate::patterns_only().inspect`` with the loader's language mapping), AntiCheat's secret scan
(``cheat::scan_secrets``, as ``specialist::verification``) and 13-gram decontamination against the
same eval sets as the teacher pipeline (``specialist::curriculum::eval_index`` over the compiled-in
evalgen catalogue plus the ``--eval`` files). Without it, the built-in vendored screen in
``gate_view.py`` runs instead (gate-view ``data-broken`` plus a secret-pattern subset; no
eval decontamination, no compiled-in catalogue). Rejected rows are listed with their reasons. A file whose
whole text or any chunk is rejected for a reason other than ``data-broken`` is dropped entirely
(AC-11), so a cheat split across two chunks cannot leave one half in a pack.

Splits and packs. The records' repo-level split decides: ``train`` files feed training,
``val`` files feed ``validation.jsonl``, ``test`` files are not chunked or written (kept untouched for
the final evaluation; only counted). From each language's train files (in ``order_key`` order) the
base mix takes whole files until its quota of kept bytes is met; the rest form that language's expert
pack (base and expert rows are disjoint by file). The base mix is ``--base-mb`` MB:
``--markdown-share`` of it Markdown, the rest an equal share per contract language present, except
that a language never gives the base more than leaves its expert ``--expert-target-mb`` (the bytes
20 tokens per expert parameter need; at least a quarter share is always taken); what a language cannot
give goes to Markdown, which is packed last. Base validation: the first ``--base-val-rows`` validation
rows of each stratum.

Rebuilding the experts while a base trains (``--base-from BASE_PACK_DIR``): the base partition is
frozen to the files (``blob_id``) of that pack's ``train.jsonl`` (checked against the sha256 its
``manifest.json`` records) instead of the quota, so a new screen (another gate, another binary) changes
the experts without moving a file between the running base and an expert: every kept train file the
frozen base does not hold goes to its expert. Frozen base files the new screen drops are counted per
stratum (``partition.<key>.frozen_base``). The ``base/`` this run writes is then only a by-product.

Exact duplicates (``--exact-dup-holdout``): a validation row the shingle rule kept whose completion is
byte-identical to a train row of its language (base and expert alike) or, with ``--base-from``, to any
row of the frozen base's ``train.jsonl`` (boilerplate such as ``return null;`` or ``<?php``) is
quarantined too and listed in ``screen/leakage-<key>.jsonl`` with ``"exact": true``, so no validation
row is a train row by content hash.

Near-duplicate families (``--family-split``, quality inventory Q05; on under ``--profile q1``, the default):
before the repo split is applied, files are grouped into near-duplicate families over every stratum at
once (identical whitespace-normalized content, or at least ``--family-threshold`` of a validation or test
file's 4-line shingles in one other file, counting only shingles held by at most ``--family-max-df``
train files). A validation file whose family holds a train file is packed as train, so no validation
file has a near-twin in train or in the base; test files never move (``screen/families.jsonl`` lists
them with the moved files). The rule, the threshold, its evidence and the counts are recorded as
``family_split`` in every manifest, and ``quality_profile`` names the profile; a manifest without them is
a legacy pack. ``--profile legacy`` packs byte for byte as before profiles existed. ``families`` is the
dry run: the same family computation over the content, reporting the files that would move per stratum
and the time it takes, without packing. The row-level leak quarantine below still runs afterwards.

Outputs under ``--out`` (written to a staging directory and renamed into place; ``DONE.json`` last):
``base/{train,validation}.jsonl``, ``coding/<key>/{train,validation}.jsonl``, each with
``<file>.admission.json`` (the AntiCheat admission record of ``tools/admission.py`` and unifur's
``admission`` module: the file's sha256, the gate and version that screened its rows, the screen's
counts) and ``manifest.json`` (row, byte and token counts, sha256 of every output, input digests), plus
``MANIFEST.json`` (all packs, the input ``DONE.json`` digest), ``screen/rejects-<key>.jsonl`` and
``DONE.json``. ``--manifest-dir`` receives copies of the manifests (never the rows).

(The external ``jobs`` subcommand that wrote queue files for the base and the 23 code
experts is dropped in this vendored copy; see the note at the top of this docstring.)
Exit codes follow the specialist-job contract: 0 done, 75 paused (``--wait-for-input`` and the
download is not finished), anything else an error.
"""

import argparse
from array import array
from collections import Counter
import datetime as _dt
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

if __package__:
    from .gate_view import lex_lines, screen_row, split_lines
else:
    from gate_view import lex_lines, screen_row, split_lines

FORMAT = "code-pack/1"
EX_TEMPFAIL = 75
INPUT_WAIT_SECS = 1800

# The 23 contract languages, in domains-v1.json order (the coding box).
LANGUAGES = ["rust", "python", "c", "cpp", "js_ts", "web", "go", "java", "csharp", "php", "ruby", "swift",
             "kotlin", "sql", "dart", "scala", "shell", "powershell", "assembly_x86_64", "solidity", "lua",
             "r", "haskell"]
MARKDOWN = "markdown"
# contract_key values of the base-only Markdown stratum.
MARKDOWN_KEYS = ("base_markdown", "markdown")
# The `language` value the trainer reads (specialist::pack::trainer_language: the registry name).
TRAINER_LANGUAGE = {key: key for key in LANGUAGES}
TRAINER_LANGUAGE["js_ts"] = "jsts"
TRAINER_LANGUAGE[MARKDOWN] = "markdown"  # not a CodeLanguage: loads as unknown, no box supervised
# The gate's scanner family per language (unifur langdata::snippet_language): the lexer below and
# the delimiter-balance check depend on it. `other` is not balance-checked by the gate.
FAMILY = {"rust": "rust", "python": "python", "c": "c", "go": "c", "cpp": "cpp", "java": "cpp",
          "csharp": "cpp", "js_ts": "jsts", "php": "jsts", "web": "htmlcss"}
OPENERS = {")": "(", "]": "[", "}": "{"}


def now():
    return time.time()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def atomic_write_json(path, value):
    atomic_write_text(path, json.dumps(value, indent=2, sort_keys=True) + "\n")


def row_line(row):
    return json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"


# ---------------------------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------------------------

def family_of(key):
    return FAMILY.get(key, "other")


# split_lines/_char_literal_at/lex_lines: vendored in gate_view.py (see imports above).


def hard_cut(line, max_bytes):
    """Pieces of an overlong line, each at most ``max_bytes`` UTF-8 bytes, cut at character boundaries."""
    pieces, current, size = [], [], 0
    for char in line:
        width = len(char.encode("utf-8"))
        if size + width > max_bytes and current:
            pieces.append("".join(current))
            current, size = [], 0
        current.append(char)
        size += width
    if current:
        pieces.append("".join(current))
    return pieces


def chunk_text(text, family, max_bytes):
    """Cut ``text`` into chunks of at most ``max_bytes`` UTF-8 bytes (see the module docstring).

    Returns ``[(chunk, planned_ok)]``; ``planned_ok`` is False for a piece the gate will most likely
    reject (scaffolding around a block longer than the budget, a hard-cut line). The chunks join to
    ``text`` exactly.
    """
    if max_bytes < 1:
        raise ValueError("max_bytes must be positive")
    lines = split_lines(text)
    if not lines:
        return []
    info, _ = lex_lines(lines, family)
    sizes = [len(line.encode("utf-8")) for line in lines]
    balanced = family != "other"
    n = len(lines)

    def clean_at(index):
        return info[index][0] if index < n else True

    chunks = []
    a = 0
    while a < n:
        if sizes[a] > max_bytes:
            for piece in hard_cut(lines[a], max_bytes):
                chunks.append((piece, False))
            a += 1
            continue
        total, stack, fences = 0, [], 0
        best, broken_at, b = None, None, a
        while b < n and total + sizes[b] <= max_bytes:
            _, delims, fence = info[b]
            if balanced:
                for d in delims:
                    if d in "([{":
                        stack.append((d, b))
                    elif stack and stack[-1][0] == OPENERS[d]:
                        stack.pop()
                    else:
                        broken_at = b
                        break
            if fence:
                fences += 1
            total += sizes[b]
            b += 1
            if broken_at is not None:
                break
            if not stack and fences % 2 == 0 and clean_at(b):
                best = b
        if best is not None:
            chunks.append(("".join(lines[a:best]), True))
            a = best
            continue
        # No acceptable cut inside the budget: give up as little as possible.
        if broken_at is not None:
            end = broken_at + 1  # up to the stray closer
        elif stack:
            opener_line = stack[0][1]  # the block that does not close inside the budget
            end = next((c for c in range(opener_line + 1, b + 1) if clean_at(c)), b)
        else:
            end = b  # a block comment, triple-quoted string or fence longer than the budget
        end = min(max(end, a + 1), b)
        chunks.append(("".join(lines[a:end]), False))
        a = end
    return chunks


# ---------------------------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------------------------

def read_selection(selection_dir):
    """``({folder: {blob_id: row}}, summary)`` from an optional selection directory."""
    if not selection_dir:
        return {}, {}
    selection_dir = Path(selection_dir)
    summary_path = selection_dir / "SUMMARY.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    rows = {}
    for path in sorted(selection_dir.glob("*.jsonl")):
        table = {}
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    row = json.loads(line)
                    table[row["blob_id"]] = row
        rows[path.stem] = table
    return rows, summary


def content_status(content_dir):
    """The download's done marker and its sha256, or ``(None, None)`` while it is unfinished."""
    done = Path(content_dir) / "DONE.json"
    if not done.is_file():
        return None, None
    return json.loads(done.read_text(encoding="utf-8")), sha256_file(done)


def shard_paths(content_dir, folder):
    folder_dir = Path(content_dir) / folder
    if not folder_dir.is_dir():
        return []
    return sorted(p for p in folder_dir.iterdir() if p.name.startswith("shard-") and p.name.endswith(".jsonl"))


def stratum_of(contract_key):
    if contract_key in MARKDOWN_KEYS:
        return MARKDOWN
    if contract_key in LANGUAGES:
        return contract_key
    raise ValueError(f"contract_key {contract_key!r} is neither a contract language nor Markdown")


def discover_folders(content_dir):
    """``{stratum: [folder, ...]}``: each folder's stratum is its first record's ``contract_key``."""
    strata = {}
    root = Path(content_dir)
    for folder in sorted(p.name for p in root.iterdir() if p.is_dir()) if root.is_dir() else []:
        for path in shard_paths(content_dir, folder):
            with path.open("rb") as stream:
                first = stream.readline()
            try:
                key = json.loads(first)["contract_key"]
            except (ValueError, KeyError):
                continue
            strata.setdefault(stratum_of(key), []).append(folder)
            break
    return strata


def read_files(content_dir, folder, stratum, selection, done):
    """Every complete record of ``folder``'s shards, and the shard digests.

    When the done marker lists this folder's shard digests, each shard must match. A half-written last
    line (a download in progress) is skipped until the done marker exists. Every record must belong to
    ``stratum`` and, when a selection lists the folder, be listed there with the same split.
    """
    records, digests, skipped = [], {}, {"not_permissive": 0}
    recorded = ((done or {}).get("languages", {}).get(folder, {}) or {}).get("shards")
    for path in shard_paths(content_dir, folder):
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        digests[path.name] = digest
        if recorded is not None and recorded.get(path.name) != digest:
            raise ValueError(f"{path} does not match the sha256 in content/DONE.json")
        for raw in data.split(b"\n"):
            if not raw.strip():
                continue
            try:
                record = json.loads(raw)
            except ValueError:
                if done is not None:
                    raise ValueError(f"{path} holds a line that is not JSON") from None
                continue  # the line the downloader is writing right now
            if stratum_of(record.get("contract_key")) != stratum:
                raise ValueError(f"{path}: blob {record.get('blob_id')} has contract_key "
                                 f"{record.get('contract_key')!r}, its folder holds {stratum}")
            if record.get("license_type") not in (None, "permissive"):
                skipped["not_permissive"] += 1
                continue
            if selection is not None:
                meta = selection.get(record.get("blob_id"))
                if meta is None or meta.get("split") != record.get("split"):
                    raise ValueError(f"{path}: blob {record.get('blob_id')} is not in the selection as listed")
            if record.get("split") not in ("train", "val", "test"):
                raise ValueError(f"{path}: blob {record.get('blob_id')} has split {record.get('split')!r}")
            records.append({
                "blob_id": record["blob_id"], "text": record["text"], "split": record["split"],
                "order_key": record["order_key"], "repo": record["repo_name"], "path": record["path"],
                "license": record.get("detected_licenses") or [], "folder": folder,
                "source": record.get("source"),
            })
    return records, digests, skipped


# ---------------------------------------------------------------------------------------------
# Screening
# ---------------------------------------------------------------------------------------------

def screen(screen_bin, rows, workdir, key, eval_files, threads, gate_version=None):
    """Verdicts ``{id: (keep, reasons)}`` for ``rows``.

    With ``screen_bin``: from ``screen_bin screen-traces`` (the external binary, as before;
    eval-file decontamination included).  Without it: the built-in gate_view screen
    (``cheat:data-broken`` + vendored ``cheat:data-secrets`` subset; eval decontamination
    is then NOT applied -- pass --screen-bin for full equivalence with the old pipeline).
    """
    if not screen_bin:
        verdicts = {row["id"]: screen_row(row) for row in rows}
        return verdicts, {"builtin_gate": "gate_view", "rows": len(rows)}
    workdir.mkdir(parents=True, exist_ok=True)
    candidates = workdir / f"candidates-{key}.jsonl"
    verdicts = workdir / f"verdicts-{key}.jsonl"
    with candidates.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(row_line({k: row[k] for k in ("id", "prompt", "completion", "language")}))
    command = [str(screen_bin), "screen-traces", "--input", str(candidates), "--out", str(verdicts),
               "--threads", str(threads)]
    for path in eval_files:
        command += ["--eval", str(path)]
    if gate_version:
        command += ["--gate-version", gate_version]
    result = subprocess.run(command, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"screen failed for {key} (exit {result.returncode}): {result.stderr[-2000:]}")
    out = {}
    with verdicts.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                verdict = json.loads(line)
                out[verdict["id"]] = (bool(verdict["keep"]), list(verdict.get("reasons", [])))
    missing = [row["id"] for row in rows if row["id"] not in out]
    if missing:
        raise RuntimeError(f"screen returned no verdict for {len(missing)} {key} rows (first {missing[0]})")
    summary = result.stdout.strip().splitlines()[-1] if result.stdout.strip() else "{}"
    candidates.unlink()
    verdicts.unlink()
    return out, json.loads(summary)


# ---------------------------------------------------------------------------------------------
# Packing
# ---------------------------------------------------------------------------------------------

def stratum_rows(key, files, max_bytes, seen_blobs, source):
    """Chunk every file of one stratum: ``(rows by file, stats)``; files in ``order_key`` order."""
    family = family_of(key)
    domain = "base/markdown" if key == MARKDOWN else f"coding/{key}"
    stats = {"files": 0, "test_files_untouched": 0, "duplicate_blobs": 0, "whitespace_chunks": 0,
             "planned_scaffolding_chunks": 0, "chunks": 0}
    by_file = []
    for record in sorted(files, key=lambda r: (r["order_key"], r["blob_id"])):
        if record["split"] == "test":
            stats["test_files_untouched"] += 1
            continue
        if record["blob_id"] in seen_blobs:
            stats["duplicate_blobs"] += 1
            continue
        seen_blobs.add(record["blob_id"])
        stats["files"] += 1
        pieces = chunk_text(record["text"], family, max_bytes)
        rows = []
        kept_pieces = [(text, ok) for text, ok in pieces if text.strip()]
        stats["whitespace_chunks"] += len(pieces) - len(kept_pieces)
        for index, (text, ok) in enumerate(kept_pieces):
            if not ok:
                stats["planned_scaffolding_chunks"] += 1
            rows.append({
                "id": f"code:{key}:{record['blob_id']}:{index}",
                "prompt": "",
                "completion": text,
                "language": TRAINER_LANGUAGE[key],
                "domain": domain,
                "source": record.get("source") or source,
                "split": "validation" if record["split"] == "val" else "train",
                "repo": record["repo"],
                "path": record["path"],
                "blob_id": record["blob_id"],
                "license": record["license"],
                "chunk": index,
                "chunks": len(kept_pieces),
                # Only a file's last chunk ends its document: the loader appends
                # (and supervises) EOS for it alone (LanguageBatch `eos`).
                "eos": index == len(kept_pieces) - 1,
            })
        stats["chunks"] += len(rows)
        by_file.append((record, rows))
    return by_file, stats


SHINGLE_LINES = 4
SHINGLE_MIN_CHARS = 20


def shingles(text):
    """The inventory's (Q05) near-duplicate measure: 4-line shingles over the lines longer than 20
    characters (stripped), as 64-bit BLAKE2b digests."""
    lines = [line.strip() for line in text.split("\n")]
    long_lines = [line for line in lines if len(line) > SHINGLE_MIN_CHARS]
    return {
        int.from_bytes(hashlib.blake2b("\n".join(long_lines[i:i + SHINGLE_LINES]).encode("utf-8"),
                                       digest_size=8).digest(), "little")
        for i in range(len(long_lines) - SHINGLE_LINES + 1)
    }


# ---------------------------------------------------------------------------------------------
# Near-duplicate families (quality inventory Q05)
# ---------------------------------------------------------------------------------------------

PROFILES = ("legacy", "q1")
NEWEST_PROFILE = "q1"
FAMILY_FORMAT = "near-dup-family-split/1"
# Chosen on the code sample (2026-11-29, docs in near_duplicate_families): 0.25 of a file's shingles
# in one train file, counting only shingles held by at most 256 train files.
FAMILY_THRESHOLD = 0.25
FAMILY_MAX_DF = 256


def _h64(text):
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "little")


def family_signature(text):
    """``(exact, shingles)`` of a whole file for the family split: lines are normalized (whitespace runs
    collapsed, blank lines dropped); ``exact`` hashes the normalized file, ``shingles`` are the 4-line
    shingles of its normalized lines over 20 characters (the inventory's Q05 measure, whitespace-blind)."""
    lines = [" ".join(line.split()) for line in text.split("\n") if line.strip()]
    long_lines = [line for line in lines if len(line) > SHINGLE_MIN_CHARS]
    marks = {_h64("\n".join(long_lines[i:i + SHINGLE_LINES]))
             for i in range(len(long_lines) - SHINGLE_LINES + 1)}
    return _h64("\n".join(lines)), marks


class _Families:
    """Union-find over held-out file indices (ints) and train files (``("train", blob)``)."""

    def __init__(self):
        self.parent = {}

    def find(self, node):
        root = node
        while self.parent.get(root, root) != root:
            root = self.parent[root]
        while self.parent.get(node, node) != root:
            self.parent[node], node = root, self.parent[node]
        return root

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            # Deterministic: the smaller representation wins.
            if repr(rb) < repr(ra):
                ra, rb = rb, ra
            self.parent[rb] = ra


def family_rule(threshold, max_df):
    return (f"files are linked when their whitespace-normalized contents are identical, or when at least "
            f"{threshold} of a validation/test file's {SHINGLE_LINES}-line shingles (normalized lines over "
            f"{SHINGLE_MIN_CHARS} characters) occur in one other file, counting only shingles held by at most "
            f"{max_df} train files (licence headers and other boilerplate are not evidence of a copy); "
            "validation and test files of the same repository are not linked to each other (repo-level "
            "boilerplate). A family (connected component, every stratum together) that holds a train file "
            "moves its validation files to train before the repo split is applied; test files never move "
            "(they are counted when their family holds a train file); a family without a train file keeps "
            "its split")


def near_duplicate_families(content, folders, strata, selection, done, threshold=FAMILY_THRESHOLD,
                            max_df=FAMILY_MAX_DF):
    """Q05: assign near-duplicate families to one split before the repo split.

    Reads every stratum in ``strata`` (all of them together, so a C validation file whose twin is a C++
    train file is found) twice: once for the validation and test files (their signatures and an inverted
    shingle index), once for the train files (each shingle's train document frequency, exact-content
    links and the indexed shingles each train file holds). Links and families are described by
    ``family_rule``. Returns ``(moves, report, listing)``: ``moves`` maps every validation blob that
    moves to train to its stratum; ``listing`` has one row per moved validation file and per test file
    whose family holds a train file (its best partner and share).

    Threshold evidence (code sample, 2026-11-29, 3,985 validation files; tools ``q05`` probes): an
    independent label (at least half of a file's non-comment code lines, and at least 4, verbatim in
    one train file) marks 189 of the 448 validation files any measure put at >= 0.2 as copies. Against
    it, shingle containment without a document-frequency cap reaches precision 0.50 at 0.3 and 0.60
    at 0.5 (licence headers: the Swift validation files, one repository, best match train files through
    their MIT header, 11 of 16-21 shingles), and with the cap at 256 train files: threshold 0.2 P 0.64
    R 0.93, 0.25 P 0.69 R 0.87 (F1 0.773, the best; the cap at 64 ties), 0.3 P 0.73 R 0.80, 0.5 P 0.85
    R 0.49. The dry run (``families``) over the whole sample moves 264 of 3,985 validation files in
    68 s.
    """
    t0 = now()
    held, held_sh, index, exact_held = [], [], {}, {}
    for key in strata:
        for folder in folders[key]:
            records, _, _ = read_files(content, folder, key, selection.get(folder), done)
            for record in records:
                if record["split"] == "train":
                    continue
                exact, marks = family_signature(record["text"])
                i = len(held)
                held.append({"stratum": key, "split": record["split"], "blob_id": record["blob_id"],
                             "repo": record["repo"], "path": record["path"]})
                held_sh.append(marks)
                exact_held.setdefault(exact, []).append(i)
                for mark in marks:
                    index.setdefault(mark, []).append(i)
    t1 = now()
    families = _Families()
    best = {}  # held index -> (share, partner blob, partner stratum, partner split)

    def note(i, share, blob, stratum, split):
        if share > best.get(i, (-1.0,))[0]:
            best[i] = (round(share, 4), blob, stratum, split)

    df, hits, train_files, train_nodes = Counter(), [], 0, set()
    for key in strata:
        for folder in folders[key]:
            records, _, _ = read_files(content, folder, key, selection.get(folder), done)
            for record in records:
                if record["split"] != "train":
                    continue
                train_files += 1
                exact, marks = family_signature(record["text"])
                node = ("train", record["blob_id"])
                for i in exact_held.get(exact, ()):
                    families.union(i, node)
                    train_nodes.add(node)
                    note(i, 1.0, record["blob_id"], key, "train")
                mine = [mark for mark in marks if mark in index]
                for mark in mine:
                    df[mark] += 1
                if mine:
                    hits.append((key, record["blob_id"], array("Q", mine)))
            del records
    t2 = now()
    for key, blob, mine in hits:
        shared = Counter()
        for mark in mine:
            if df[mark] <= max_df:
                for i in index[mark]:
                    shared[i] += 1
        for i, count in shared.items():
            share = count / len(held_sh[i])
            if share >= threshold:
                families.union(i, ("train", blob))
                train_nodes.add(("train", blob))
                note(i, share, blob, key, "train")
    del hits
    for group in exact_held.values():
        for a in group:
            for b in group:
                if a < b and held[a]["repo"] != held[b]["repo"]:
                    families.union(a, b)
    for i, marks in enumerate(held_sh):
        shared = Counter()
        for mark in marks:
            if df.get(mark, 0) <= max_df:
                for j in index[mark]:
                    if j != i and held[j]["repo"] != held[i]["repo"]:
                        shared[j] += 1
        for j, count in shared.items():
            share = count / len(marks)
            if share >= threshold:
                families.union(i, j)
                note(i, share, held[j]["blob_id"], held[j]["stratum"], held[j]["split"])
    with_train = {families.find(node) for node in train_nodes}
    members = {}
    for i in range(len(held)):
        members.setdefault(families.find(i), []).append(i)
    moves, listing = {}, []
    per = {key: {"validation_files": 0, "test_files": 0, "moved_validation_files": 0,
                 "test_files_with_train_twin": 0} for key in strata}
    for i, h in enumerate(held):
        per[h["stratum"]]["validation_files" if h["split"] == "val" else "test_files"] += 1
        if families.find(i) not in with_train:
            continue
        share, blob, stratum, split = best.get(i, (None, None, None, None))
        if h["split"] == "val":
            moves[h["blob_id"]] = h["stratum"]
            per[h["stratum"]]["moved_validation_files"] += 1
        else:
            per[h["stratum"]]["test_files_with_train_twin"] += 1
        listing.append({"blob_id": h["blob_id"], "stratum": h["stratum"], "split": h["split"],
                        "to": "train" if h["split"] == "val" else "test (never moved)",
                        "repo": h["repo"], "path": h["path"], "family_size": len(members[families.find(i)]),
                        "partner": blob, "partner_stratum": stratum, "partner_split": split, "share": share})
    sizes = sorted((len(m) for m in members.values()), reverse=True)
    report = {
        "format": FAMILY_FORMAT,
        "rule": family_rule(threshold, max_df),
        "threshold": threshold,
        "max_df": max_df,
        "train_files": train_files,
        "held_out_files": len(held),
        "families_with_train": sum(1 for root in members if root in with_train),
        "largest_held_out_family": sizes[0] if sizes else 0,
        "moved_validation_files": len(moves),
        "test_files_with_train_twin": sum(v["test_files_with_train_twin"] for v in per.values()),
        "by_stratum": per,
        "seconds": {"held_out_pass": round(t1 - t0, 1), "train_pass": round(t2 - t1, 1),
                    "links": round(now() - t2, 1), "total": round(now() - t0, 1)},
    }
    return moves, report, listing


def completion_bytes(row):
    return len(row["completion"].encode("utf-8"))


def completion_digest(row):
    """The row's content hash: sha256 of its completion's UTF-8 bytes (raw digest)."""
    return hashlib.sha256(row["completion"].encode("utf-8")).digest()


def stratum_of_domain(domain):
    """The stratum a packed row's ``domain`` names (``coding/<key>`` or ``base/markdown``)."""
    return MARKDOWN if domain == "base/markdown" else domain.split("/", 1)[1]


def read_frozen_base(pack_dir, with_digests):
    """The file partition of an existing base pack, for ``--base-from``.

    Returns ``{"blobs": {blob_id: stratum}, "digests": {completion sha256} or None, "files": ..., ...}``.
    The pack's ``train.jsonl`` must be the file its ``manifest.json`` records (when it records one), so
    the frozen partition is exactly the one the running base was started on.
    """
    pack_dir = Path(pack_dir)
    train = pack_dir / "train.jsonl"
    sha256 = sha256_file(train)
    manifest_path = pack_dir / "manifest.json"
    recorded = None
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        recorded = ((manifest.get("files") or {}).get("train.jsonl") or {}).get("sha256")
        if recorded is not None and recorded != sha256:
            raise ValueError(f"{train} (sha256 {sha256}) is not the file {manifest_path} records ({recorded})")
    blobs, digests, rows = {}, set() if with_digests else None, 0
    with train.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            rows += 1
            stratum = stratum_of_domain(row["domain"])
            if blobs.setdefault(row["blob_id"], stratum) != stratum:
                raise ValueError(f"{train}: blob {row['blob_id']} appears under two strata")
            if digests is not None:
                digests.add(completion_digest(row))
    return {"blobs": blobs, "digests": digests, "path": str(train), "sha256": sha256,
            "manifest_sha256_matches": recorded is not None, "rows": rows, "files": len(blobs)}


class Tally:
    """Running counts of rows: rows, completion bytes, supervised tokens (bytes + the EOS of rows that
    end their file), files, repos."""

    def __init__(self):
        self.rows = 0
        self.bytes = 0
        self.eos = 0
        self.files = set()
        self.repos = set()

    def add(self, row):
        self.rows += 1
        self.bytes += completion_bytes(row)
        self.eos += 1 if row.get("eos", True) else 0
        self.files.add(row["blob_id"])
        self.repos.add(row["repo"])

    def json(self):
        tokens = self.bytes + self.eos
        return {"rows": self.rows, "completion_bytes": self.bytes, "supervised_tokens": tokens,
                "rows_ending_their_file": self.eos,
                "mean_supervised_tokens_per_row": round(tokens / self.rows, 3) if self.rows else 0.0,
                "source_files": len(self.files), "repos": len(self.repos)}


OPEN_ROW_FILES = []


class RowFile:
    """A JSONL output written row by row, with its tally."""

    def __init__(self, path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = path.open("w", encoding="utf-8")
        self.tally = Tally()
        OPEN_ROW_FILES.append(self)

    def write(self, row):
        self.stream.write(row_line(row))
        self.tally.add(row)

    def close(self):
        self.stream.close()
        if self in OPEN_ROW_FILES:
            OPEN_ROW_FILES.remove(self)
        return {"rows": self.tally.rows, "bytes": self.path.stat().st_size, "sha256": sha256_file(self.path)}


BROKEN = "cheat:data-broken"

# AntiCheat admission records (AC-04), the format tools/admission.py writes and unifur's `admission`
# module reads. Kept here so this standalone packer (copied alone into run directories) needs no import.
ADMISSION_FORMAT = "unifur-admission-v1"
ADMISSION_GATE = "cheat-gate-patterns-only"
ADMISSION_TOOL = "triskele pack_code_corpus.py"


def gate_summary(update, gate_version):
    """One stratum's screen in unifur ``ScanSummary`` terms (every chunk was screened; ``kept`` counts the
    chunks that survived the chunk and whole-file verdicts)."""
    summary = {"scanned": update["candidate_rows"], "kept": update["kept_rows"],
               "dropped": update["candidate_rows"] - update["kept_rows"],
               "dropped_by_class": dict(update["rejects_by_reason"]),
               "files_dropped_whole": update["files_dropped_whole"]["files"]}
    if gate_version and gate_version != "v1":
        summary["gate_version"] = gate_version
    return summary


def merge_gate_summaries(summaries, gate_version):
    """The sum of stratum summaries (the base pack draws on every stratum)."""
    total = {"scanned": 0, "kept": 0, "dropped": 0, "dropped_by_class": {}, "files_dropped_whole": 0}
    for summary in summaries:
        for key in ("scanned", "kept", "dropped", "files_dropped_whole"):
            total[key] += summary[key]
        for name, count in summary["dropped_by_class"].items():
            total["dropped_by_class"][name] = total["dropped_by_class"].get(name, 0) + count
    total["dropped_by_class"] = dict(sorted(total["dropped_by_class"].items()))
    if gate_version and gate_version != "v1":
        total["gate_version"] = gate_version
    return total


def write_admission_record(path, summary, screen_bin_sha256, gate_version):
    """``<path>.admission.json``: binds the packed file's bytes to the screen that kept its rows. A record
    without ``gate_version`` was screened by the V1 gate (unifur reads an absent version as V1)."""
    record = {"format": ADMISSION_FORMAT, "gate": ADMISSION_GATE, "file_sha256": sha256_file(path),
              "unit": "rows", "summary": summary, "tool": ADMISSION_TOOL,
              "screen_bin_sha256": screen_bin_sha256}
    if gate_version and gate_version != "v1":
        record["gate_version"] = gate_version
    target = path.with_name(path.name + ".admission.json")
    atomic_write_json(target, record)
    return target


def screen_stratum(args, key, by_file, staging, work, eval_files):
    """Screen one stratum; returns kept rows by file and the stats update.

    AC-11: every file is also screened whole (one row with the full text). A file whose whole text, or
    any of whose chunks, is rejected for a reason other than ``data-broken`` (a cheat, a secret, eval
    contamination, language mixing) is dropped with all its chunks, so the surviving half of a cheat
    split across chunks never reaches a pack; ``screen/file-rejects-<key>.jsonl`` lists the file-level
    verdicts. ``data-broken`` alone is a property of the cut, not of the file: such a chunk is dropped
    by itself and the rest of the file stays.
    """
    candidates = [row for _, rows in by_file for row in rows]
    whole = [{"id": f"file:{key}:{record['blob_id']}", "prompt": "", "completion": record["text"],
              "language": TRAINER_LANGUAGE[key]} for record, _ in by_file]
    verdicts, screen_summary = screen(args.screen_bin, candidates + whole, work, key, eval_files, args.threads,
                                      args.gate_version) \
        if candidates else ({}, {})
    rejects = {}
    reject_path = staging / "screen" / f"rejects-{key}.jsonl"
    reject_path.parent.mkdir(parents=True, exist_ok=True)
    file_reasons = {}
    # Reasons that drop only their chunk (the cut's `data-broken`, plus any --chunk-only-classes).
    chunk_only = {BROKEN, *(c for c in args.chunk_only_classes.split(",") if c)}

    def file_level(reason):
        return reason.split("@")[0] not in chunk_only

    for row in whole:
        reasons = [r for r in verdicts.get(row["id"], (True, []))[1] if file_level(r)]
        if reasons:
            file_reasons.setdefault(row["id"][len(f"file:{key}:"):], set()).update(f"whole-file:{r}" for r in reasons)
    with reject_path.open("w", encoding="utf-8") as stream:
        for row in candidates:
            keep, reasons = verdicts[row["id"]]
            if keep:
                continue
            for reason in reasons:
                head = "contaminated" if reason.startswith("contaminated:") else reason.split("@")[0]
                rejects[head] = rejects.get(head, 0) + 1
            if any(file_level(reason) for reason in reasons):
                file_reasons.setdefault(row["blob_id"], set()).update(r for r in reasons if file_level(r))
            stream.write(row_line({"id": row["id"], "reasons": reasons, "bytes": completion_bytes(row)}))
    dropped_files = {"files": 0, "chunks_kept_otherwise": 0, "bytes_kept_otherwise": 0, "by_reason": {},
                     "bytes_by_reason": {}}
    kept_by_file = []
    with (staging / "screen" / f"file-rejects-{key}.jsonl").open("w", encoding="utf-8") as stream:
        for record, rows in by_file:
            survivors = [r for r in rows if verdicts[r["id"]][0]]
            reasons = file_reasons.get(record["blob_id"])
            if reasons:
                dropped_files["files"] += 1
                dropped_files["chunks_kept_otherwise"] += len(survivors)
                dropped_files["bytes_kept_otherwise"] += sum(completion_bytes(r) for r in survivors)
                lost = sum(completion_bytes(r) for r in survivors)
                heads = set()
                for reason in reasons:
                    head = reason.split("@")[0].replace("whole-file:", "")
                    heads.add("contaminated" if head.startswith("contaminated:") else head)
                for head in heads:  # a file counts once per class it tripped
                    dropped_files["by_reason"][head] = dropped_files["by_reason"].get(head, 0) + 1
                    dropped_files["bytes_by_reason"][head] = dropped_files["bytes_by_reason"].get(head, 0) + lost
                stream.write(row_line({"blob_id": record["blob_id"], "path": record["path"], "split": record["split"],
                                       "reasons": sorted(reasons), "chunks": len(rows),
                                       "chunks_kept_otherwise": len(survivors)}))
                survivors = []
            kept_by_file.append((record, survivors))
    dropped_files["by_reason"] = dict(sorted(dropped_files["by_reason"].items()))
    dropped_files["bytes_by_reason"] = dict(sorted(dropped_files["bytes_by_reason"].items()))
    candidate_bytes = sum(completion_bytes(r) for r in candidates)
    kept_bytes = sum(completion_bytes(r) for _, rows in kept_by_file for r in rows)
    update = {
        "candidate_rows": len(candidates),
        "candidate_bytes": candidate_bytes,
        "kept_rows": sum(len(rows) for _, rows in kept_by_file),
        "kept_bytes": kept_bytes,
        "kept_byte_share": round(kept_bytes / candidate_bytes, 4) if candidate_bytes else 0.0,
        "rejects_by_reason": dict(sorted(rejects.items())),
        "files_dropped_whole": dropped_files,
        "reject_policy": {
            "chunk_only_classes": sorted(chunk_only),
            "file_level": "every other reject class (secrets, contamination, behavioral/injection, dynamic and "
                          "encoding evasion, eval-gaming, ...) drops the whole file, on the whole-file row or any "
                          "chunk",
        },
        "screen": screen_summary,
    }
    return kept_by_file, update


def resolve_pack_profile(args):
    """Fill the profile-dependent pack options the command line left unset: ``--profile`` defaults to the
    newest (q1); q1 turns on the near-duplicate family split and the exact-duplicate holdout, legacy
    packs exactly as before profiles existed."""
    args.profile = getattr(args, "profile", None) or NEWEST_PROFILE
    q1 = args.profile == "q1"
    if getattr(args, "family_split", None) is None:
        args.family_split = q1
    if getattr(args, "exact_dup_holdout", None) is None:
        args.exact_dup_holdout = q1
    return args


def build(args):
    """Build every pack into a staging directory, one stratum at a time; returns ``(staging, manifest)``."""
    resolve_pack_profile(args)
    done, done_sha = content_status(args.content)
    selection, summary = read_selection(args.selection)
    max_bytes = args.context - 2
    if max_bytes < 16:
        raise ValueError(f"--context {args.context} leaves no room for a chunk")
    out = Path(args.out)
    staging = out.with_name(f"{out.name}.staging-{os.getpid()}")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    work = staging / ".work"
    eval_files = [Path(p) for p in args.eval]
    folders = discover_folders(args.content)
    wanted = lambda key: key in folders and (not args.only or key in args.only)  # noqa: E731
    keys = [k for k in LANGUAGES if wanted(k)]
    # Markdown last: it takes what the languages could not give the base.
    strata = keys + ([MARKDOWN] if wanted(MARKDOWN) else [])
    base_bytes = int(args.base_mb * 1_000_000)
    md_target = int(base_bytes * args.markdown_share) if MARKDOWN in strata else 0
    lang_share = (base_bytes - md_target) // max(1, len(keys))
    expert_target = int(args.expert_target_mb * 1_000_000)
    shortfall = 0
    seen_blobs = set()
    stats_by, shard_digests, rejects_total, partition, expert_files = {}, {}, {}, {}, {}
    # --base-from: the base partition is that pack's file set, not the quota.
    frozen = read_frozen_base(args.base_from, args.exact_dup_holdout) if args.base_from else None
    # Q05: near-duplicate families go to one split before the repo split (validation files whose
    # family holds a train file are packed as train).
    family_moves, family_report = {}, None
    if args.family_split:
        family_moves, family_report, family_listing = near_duplicate_families(
            args.content, folders, strata, selection, done, args.family_threshold, args.family_max_df)
        (staging / "screen").mkdir(parents=True, exist_ok=True)
        with (staging / "screen" / "families.jsonl").open("w", encoding="utf-8") as stream:
            for row in family_listing:
                stream.write(row_line(row))
        print(json.dumps({"family_split": {k: family_report[k] for k in (
            "moved_validation_files", "test_files_with_train_twin", "seconds")}}), flush=True)
    base_train = RowFile(staging / "base" / "train.jsonl")
    base_val = RowFile(staging / "base" / "validation.jsonl")
    base_strata = {}
    for key in strata:
        files, skipped = [], {"not_permissive": 0}
        moved = {"moved_validation_files": 0, "moved_validation_bytes": 0}
        for folder in folders[key]:
            records, digests, skip = read_files(args.content, folder, key, selection.get(folder), done)
            for record in records:
                if record["split"] == "val" and record["blob_id"] in family_moves:
                    record["split"] = "train"
                    moved["moved_validation_files"] += 1
                    moved["moved_validation_bytes"] += len(record["text"].encode("utf-8"))
            files.extend(records)
            shard_digests[folder] = digests
            skipped["not_permissive"] += skip["not_permissive"]
        by_file, stats = stratum_rows(key, files, max_bytes, seen_blobs, args.source_name)
        stats["folders"] = folders[key]
        stats["skipped_not_permissive"] = skipped["not_permissive"]
        if args.family_split:
            stats["family_split"] = moved
        del files
        kept_by_file, update = screen_stratum(args, key, by_file, staging, work, eval_files)
        del by_file
        stats.update(update)
        stats_by[key] = stats
        rejects_total[key] = stats["rejects_by_reason"]
        # Partition: the base quota first (whole files in order_key order), the rest to the expert;
        # with --base-from, exactly the frozen base's files.
        if frozen is not None:
            quota = None
        elif key == MARKDOWN:
            quota = md_target + shortfall
        else:
            train_kept = sum(completion_bytes(r) for record, rows in kept_by_file
                             if record["split"] == "train" for r in rows)
            quota = min(lang_share, max(lang_share // 4, train_kept - expert_target))
            shortfall += lang_share - quota
        taken, val_taken = 0, 0
        base_t, expert_t, val_t = Tally(), Tally(), Tally()
        expert = None if key == MARKDOWN else RowFile(staging / "coding" / key / "train.jsonl")
        validation = None if key == MARKDOWN else RowFile(staging / "coding" / key / "validation.jsonl")
        # Q05: a validation row with >= --leak-threshold of its shingles in this language's train
        # split (base and expert alike) is a fork's near-duplicate: quarantined, not validated on.
        train_shingles = set()
        # --exact-dup-holdout: the content hashes of the same train rows (and of the frozen base).
        train_digests = set(frozen["digests"]) if args.exact_dup_holdout and frozen is not None else set()
        for record, rows in kept_by_file:
            if record["split"] == "train":
                for row in rows:
                    train_shingles.update(shingles(row["completion"]))
                    if args.exact_dup_holdout:
                        train_digests.add(completion_digest(row))
        leak = {"validation_rows": 0, "rows_with_shingles": 0, "dropped_rows": 0, "dropped_bytes": 0}
        if args.exact_dup_holdout:
            leak.update(exact_duplicate_rows=0, exact_duplicate_bytes=0)
        leak_path = staging / "screen" / f"leakage-{key}.jsonl"
        leak_stream = leak_path.open("w", encoding="utf-8")
        frozen_packed = set()
        for record, rows in kept_by_file:
            if frozen is not None:
                to_base = record["split"] == "train" and record["blob_id"] in frozen["blobs"]
            else:
                to_base = taken < quota
            for row in rows:
                if record["split"] == "val":
                    leak["validation_rows"] += 1
                    marks = shingles(row["completion"])
                    if marks:
                        leak["rows_with_shingles"] += 1
                        overlap = len(marks & train_shingles) / len(marks)
                        if overlap >= args.leak_threshold:
                            leak["dropped_rows"] += 1
                            leak["dropped_bytes"] += completion_bytes(row)
                            leak_stream.write(row_line({"id": row["id"], "overlap": round(overlap, 4),
                                                        "bytes": completion_bytes(row)}))
                            continue
                    if args.exact_dup_holdout and completion_digest(row) in train_digests:
                        leak["exact_duplicate_rows"] += 1
                        leak["exact_duplicate_bytes"] += completion_bytes(row)
                        leak_stream.write(row_line({"id": row["id"], "overlap": 1.0, "exact": True,
                                                    "bytes": completion_bytes(row)}))
                        continue
                    val_t.add(row)
                    if validation is not None:
                        validation.write(row)
                    if val_taken < args.base_val_rows:
                        base_val.write(row)
                        val_taken += 1
                elif to_base:
                    base_t.add(row)
                    base_train.write(row)
                elif expert is not None:
                    expert_t.add(row)
                    expert.write(row)
            if record["split"] != "val" and to_base:
                taken += sum(completion_bytes(r) for r in rows)
                if frozen is not None and rows:
                    frozen_packed.add(record["blob_id"])
        leak_stream.close()
        del train_shingles, train_digests
        rule = (f"{SHINGLE_LINES}-line shingles of lines over {SHINGLE_MIN_CHARS} characters; a validation row "
                "with at least the threshold share of its shingles in this language's train split is dropped")
        if args.exact_dup_holdout:
            rule += ("; so is a validation row whose completion is byte-identical to a train row of this "
                     "language (base and expert alike)" + (" or of the frozen base" if frozen is not None else ""))
        stats["validation_leakage"] = dict(leak, threshold=args.leak_threshold, rule=rule)
        if frozen is None:
            partition[key] = {"base_quota_bytes": quota, "base": base_t.json(), "expert": expert_t.json(),
                              "validation": val_t.json(), "quota_met": taken >= quota}
        else:
            wanted_files = {blob for blob, stratum in frozen["blobs"].items() if stratum == key}
            missing = sorted(wanted_files - frozen_packed)
            partition[key] = {"base_quota_bytes": taken, "base": base_t.json(), "expert": expert_t.json(),
                              "validation": val_t.json(), "quota_met": True, "frozen_base": {
                                  "files": len(wanted_files), "files_packed": len(frozen_packed),
                                  "files_not_packed": len(missing), "not_packed_blob_ids": missing,
                                  "rule": "the base takes exactly the frozen pack's train files; a frozen file "
                                          "this screen drops whole (or that is no longer in the content) is "
                                          "not packed"}}
        base_strata[key] = base_t.json()
        if expert is not None:
            expert_files[key] = ({"train.jsonl": expert.close(), "validation.jsonl": validation.close()},
                                 expert.tally.json(), validation.tally.json())
        del kept_by_file
        print(json.dumps({"stratum": key, **{k: stats[k] for k in (
            "files", "candidate_rows", "kept_rows", "kept_bytes", "kept_byte_share")},
            "base_bytes": base_t.bytes, "expert_bytes": expert_t.bytes}), flush=True)
    shutil.rmtree(work, ignore_errors=True)
    base_files = {"train.jsonl": base_train.close(), "validation.jsonl": base_val.close()}

    inputs = {
        "content_done_json_sha256": done_sha,
        "content_complete": done is not None,
        "content_shards_sha256": shard_digests,
        "selection_summary_sha256": (sha256_file(Path(args.selection) / "SUMMARY.json")
                                     if args.selection and (Path(args.selection) / "SUMMARY.json").is_file()
                                     else None),
        "selection_summary": {k: v for k, v in summary.items() if k != "languages"},
        "selection_files_listed": sorted(selection),
        "eval_sets": {str(p): sha256_file(p) for p in eval_files},
        "screen_bin": str(args.screen_bin) if args.screen_bin else "builtin:gate_view",
        "screen_bin_sha256": (sha256_file(args.screen_bin) if args.screen_bin
                                 else sha256_file(Path(__file__).with_name("gate_view.py"))),
    }
    if frozen is not None:
        inputs["base_from"] = {k: frozen[k] for k in ("path", "sha256", "manifest_sha256_matches", "rows", "files")}
    if args.exact_dup_holdout:
        inputs["exact_dup_holdout"] = True
    chunking = {
        "context": args.context, "max_chunk_bytes": max_bytes, "prompt": "",
        "split_rule": f"repo-hash split from the sample; validation rows with >= {args.leak_threshold} of their "
                      f"{SHINGLE_LINES}-line shingles (lines over {SHINGLE_MIN_CHARS} chars) in the same "
                      "language's train split are dropped (screen/leakage-<key>.jsonl)",
        "rule": "line boundaries; longest prefix within the budget that the trainer's AntiCheat gate "
                "accepts (outside block comments and triple-quoted strings, code fences paired, "
                "delimiters balanced for the gate's balance-checked families); overlong lines hard-cut "
                "at character boundaries",
    }
    if family_report is not None:
        chunking["split_rule"] = ("near-duplicate families first (family_split: a validation file whose family "
                                  "holds a train file is packed as train); then " + chunking["split_rule"])
    summaries = {key: gate_summary(stats, args.gate_version) for key, stats in stats_by.items()}
    common = {"format": FORMAT, "source": args.source_name, "content_root": str(args.content),
              "inputs": inputs, "chunking": chunking,
              # The trainer must load with the same gate (--gate-version) or it may drop rows and refuse.
              "gate": {"version": args.gate_version or "v1 (patterns-only, unversioned)",
                       "routing": "label" if args.gate_version else "scanner family"}}
    # Recorded only when not legacy, so a legacy pack's manifests are exactly those of a pre-profile
    # packer; a manifest without these keys is a legacy pack.
    if args.profile != "legacy":
        common["quality_profile"] = args.profile
    if family_report is not None:
        common["family_split"] = family_report
    manifests = {}

    def emit(name, domain, files, train, validation, extra, strata):
        summary = merge_gate_summaries([summaries[key] for key in strata], args.gate_version)
        records = {}
        for file_name in files:
            record = write_admission_record(staging / name / file_name, summary, inputs["screen_bin_sha256"],
                                            args.gate_version)
            records[record.name] = sha256_file(record)
        admission = {"format": ADMISSION_FORMAT, "gate": ADMISSION_GATE,
                     "gate_version": args.gate_version or "v1", "summary": summary, "records": records}
        manifest = dict(common, pack=name, domain=domain, files=files, train=train, validation=validation,
                        admission=admission, **extra)
        atomic_write_json(staging / name / "manifest.json", manifest)
        manifests[name] = {"manifest_sha256": sha256_file(staging / name / "manifest.json"),
                           "train": train, "validation": validation, "files": files}

    emit("base", "base", base_files, base_train.tally.json(), base_val.tally.json(), {
        "weighting": {
            "base_bytes_target": base_bytes, "markdown_share": args.markdown_share,
            "markdown_target_bytes": md_target, "per_language_share_bytes": lang_share,
            "expert_target_bytes": expert_target, "shortfall_moved_to_markdown_bytes": shortfall,
            "languages": keys,
            "rule": "Markdown gets --markdown-share of the mix; every contract language present gets an "
                    "equal share of the rest, capped so its expert keeps --expert-target-mb of kept train "
                    "bytes (never below a quarter share); the shortfall goes to Markdown, packed last; "
                    "whole files in order_key order until each quota of kept bytes is met",
            "base_val_rows_per_stratum": args.base_val_rows,
            **({"frozen_from": frozen["path"],
                "frozen_rule": "--base-from: the base takes exactly that pack's train files; the quotas "
                               "above are not applied"} if frozen is not None else {}),
        },
        "strata": base_strata,
        "overlap_with_experts": "none: base and expert rows come from disjoint files",
    }, strata=list(stats_by))
    for key, (files, train, validation) in expert_files.items():
        emit(f"coding/{key}", f"coding/{key}", files, train, validation, {
            "trainer_language": TRAINER_LANGUAGE[key],
            "overlap_with_base": "none: the expert gets the train files the base quota did not take",
            "stratum": stats_by[key],
            "partition": partition[key],
        }, strata=[key])
    manifest = dict(common, created_utc=_dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    packs=manifests, strata=stats_by, partition=partition, rejects=rejects_total)
    atomic_write_json(staging / "MANIFEST.json", manifest)
    return staging, manifest


def publish(staging, out, manifest_dir, manifest):
    """Move the staging tree into place (``DONE.json`` last) and copy the manifests out."""
    out = Path(out)
    done = {"format": FORMAT, "manifest_sha256": sha256_file(staging / "MANIFEST.json"),
            "content_done_json_sha256": manifest["inputs"]["content_done_json_sha256"],
            "content_complete": manifest["inputs"]["content_complete"],
            "packs": sorted(manifest["packs"])}
    old = None
    if out.exists():
        old = out.with_name(f"{out.name}.old-{os.getpid()}")
        os.replace(out, old)
    os.replace(staging, out)
    if old is not None:
        shutil.rmtree(old)
    if manifest_dir:
        target = Path(manifest_dir)
        for name in manifest["packs"]:
            atomic_write_text(target / name / "manifest.json", (out / name / "manifest.json").read_text(encoding="utf-8"))
        atomic_write_text(target / "MANIFEST.json", (out / "MANIFEST.json").read_text(encoding="utf-8"))
    if manifest["inputs"]["content_complete"]:
        atomic_write_json(out / "DONE.json", done)
        if manifest_dir:
            atomic_write_json(Path(manifest_dir) / "DONE.json", done)
    return done


def cmd_pack(args):
    done, _ = content_status(args.content)
    if done is None and not args.allow_partial:
        if args.wait_for_input:
            print(json.dumps({"waiting_for": str(Path(args.content) / "DONE.json")}))
            print(json.dumps({"paused_until_unix": int(now()) + INPUT_WAIT_SECS}))
            return EX_TEMPFAIL
        print(f"{Path(args.content) / 'DONE.json'} is missing: the download is not finished "
              f"(pass --allow-partial to pack the shards present, without a done marker)", file=sys.stderr)
        return 2
    out = Path(args.out)
    try:
        staging, manifest = build(args)
    except BaseException:
        while OPEN_ROW_FILES:
            OPEN_ROW_FILES.pop().stream.close()
        shutil.rmtree(out.with_name(f"{out.name}.staging-{os.getpid()}"), ignore_errors=True)
        raise
    marker = publish(staging, args.out, args.manifest_dir, manifest)
    print(json.dumps({"packs": sorted(manifest["packs"]), "done": manifest["inputs"]["content_complete"],
                      "marker": marker}))
    return 0


# `jobs`/`upcycle-jobs` subcommands dropped in the vendoring (external run-dir/binary layout).


def add_family_arguments(sub):
    sub.add_argument("--family-split", action=argparse.BooleanOptionalAction, default=None,
                     help="Q05: put near-duplicate families in one split before the repo split (a validation "
                          "file whose family holds a train file is packed as train); default: on under q1")
    sub.add_argument("--family-threshold", type=float, default=FAMILY_THRESHOLD,
                     help="share of a file's shingles that must occur in one other file to link them")
    sub.add_argument("--family-max-df", type=int, default=FAMILY_MAX_DF,
                     help="shingles held by more train files than this are boilerplate and do not count")


def cmd_families(args):
    """``families``: the family split's dry run over the content (unscreened; nothing is packed)."""
    done, _ = content_status(args.content)
    selection, _ = read_selection(args.selection)
    folders = discover_folders(args.content)
    strata = [k for k in LANGUAGES + [MARKDOWN] if k in folders and (not args.only or k in args.only)]
    moves, report, listing = near_duplicate_families(args.content, folders, strata, selection, done,
                                                     args.family_threshold, args.family_max_df)
    report = dict(report, dry_run=True, content=str(args.content), content_complete=done is not None,
                  note="unscreened: the pack screens first, so files the gate drops are counted here too")
    atomic_write_json(args.out, report)
    if args.listing:
        atomic_write_text(args.listing, "".join(row_line(row) for row in listing))
    print(json.dumps({k: report[k] for k in ("moved_validation_files", "test_files_with_train_twin", "seconds")}))
    return 0


# ---------------------------------------------------------------------------------------------
# Jobs (ported from the external runner; sizing/domains files optional in-repo)
# ---------------------------------------------------------------------------------------------

# Supervised tokens per packed row, measured on a pack of the C, C++ and C# shards before the download
# finished (541; Markdown rows run longer). Used only until a pack manifest exists.
ESTIMATED_TOKENS_PER_ROW = 560.0


def repo_root():
    """This repository's root (tools/nina/..), the cwd the pack command runs from."""
    return str(Path(__file__).resolve().parents[2])


def coding_index(run_dir, domains_path=None):
    """Coding domain keys in seed order: the contract's coding box when a
    ``domains-v1.json`` is present, else this packer's own language order."""
    path = Path(domains_path) if domains_path else Path(run_dir) / "domains-v1.json"
    if path.is_file():
        contract = json.loads(path.read_text(encoding="utf-8"))
        for box in contract["boxes"]:
            if box["box"] == "coding":
                return {d["key"]: i for i, d in enumerate(box["domains"])}
        raise ValueError(f"{path} has no coding box")
    return {key: i for i, key in enumerate(LANGUAGES)}


def sizing(args):
    """``(base_parameters, expert_parameters)`` from the sizing file when present,
    else the explicit --base-params/--expert-params operator inputs."""
    path = Path(args.sizing) if args.sizing else Path(args.run_dir) / "modules/sizing/recommended.size.json"
    if path.is_file():
        size = json.loads(path.read_text(encoding="utf-8"))
        return int(size["sizing"]["base_parameters"]), int(size["sizing"]["expert_parameters"])
    if args.base_params and args.expert_params:
        return args.base_params, args.expert_params
    raise ValueError(
        f"no sizing file at {path} and no --base-params/--expert-params: pass one of them "
        "(the counts the step budgets divide by)")


def pack_tokens_per_row(packs, name):
    """``(mean supervised tokens per row, total supervised train tokens or None, where from)``."""
    path = Path(packs) / name / "manifest.json"
    if path.is_file():
        manifest = json.loads(path.read_text(encoding="utf-8"))
        mean = manifest["train"]["mean_supervised_tokens_per_row"]
        if mean > 0:
            return float(mean), int(manifest["train"]["supervised_tokens"]), f"{path} (measured)"
    return ESTIMATED_TOKENS_PER_ROW, None, "estimate (no pack manifest yet)"


def token_budget(wanted, available, max_epochs):
    """Tokens to train on: ``wanted``, but at most ``max_epochs`` passes over a pack that holds less
    (sampling is with replacement, so this bounds how often a thin pack is re-read). Returns
    ``(tokens, thin)``."""
    if available is None or wanted <= max_epochs * available:
        return wanted, available is not None and available < wanted
    return max_epochs * available, True


def job(name, kind, deps, cwd, command, done_marker, est_hours, min_mib, env=None, resume=None,
        checkpoint_glob=None, notes=None):
    out = {"schema": "specialist-job/1", "name": name, "kind": kind, "depends_on": deps, "cwd": cwd,
           "command": command, "done_marker": done_marker, "env": env or {},
           "min_available_mib": min_mib, "est_cpu_hours": est_hours}
    if resume is not None:
        out["resume_command"] = resume
    if checkpoint_glob is not None:
        out["checkpoint_glob"] = checkpoint_glob
    if notes:
        out["notes"] = notes
    return out


# Q02/Q03/Q10/AC-12: WSD (the constant lr, then a linear decay to 0.1x over the final 20%), the
# epoch-permutation sampler, per-update telemetry with its finite-update check, and the loader's secret
# scan of prompts.
QUALITY_FLAGS = ("--sampler", "epoch-permutation", "--lr-schedule", "wsd", "--wsd-decay-fraction", "0.2",
                 "--wsd-floor", "0.1", "--telemetry", "--scan-prompt-secrets")


def build_jobs(args):
    """Job documents for the code pretraining: pack, base train + export, per-language
    (expert, eval, finetune). Identical schema and sizing rule to the external runner:
    steps = ceil(min(tokens-per-param * params, max-epochs * pack tokens) / mean tokens per row)."""
    run = str(args.run_dir)
    packs = str(args.packs)
    base_params, expert_params = sizing(args)
    index = coding_index(args.run_dir, args.domains)
    unifur, triskele = str(args.unifur or repo_root()), str(args.triskele or repo_root())
    store = f"{run}/modules/store"
    trainer = "{run_dir}/bin/nim_distill_low_memory"
    modules_bin = "{run_dir}/bin/expert_modules"
    env4 = {"RAYON_NUM_THREADS": "4", "MATMUL_NUM_THREADS": "4"}
    env8 = {"RAYON_NUM_THREADS": "8", "MATMUL_NUM_THREADS": "8"}
    jobs = []
    pack_cmd = ["python3", "-B", "tools/nina/pack_code_corpus.py", "pack", "--content", str(args.content)]
    if args.selection:
        pack_cmd += ["--selection", str(args.selection)]
    pack_cmd += ["--source-name", args.source_name, "--out", packs, "--screen-bin", modules_bin,
                "--manifest-dir", "{run_dir}/pretrain/packs", "--context", str(args.context),
                "--base-mb", str(args.base_mb), "--markdown-share", str(args.markdown_share),
                "--threads", "4", "--wait-for-input"]
    for path in args.eval:
        pack_cmd += ["--eval", str(path)]
    if args.chunk_only_classes:
        pack_cmd += ["--chunk-only-classes", args.chunk_only_classes]
    gate = ["--gate-version", args.gate_version] if args.gate_version else []
    pack_cmd += gate
    jobs.append(job("pack-code", "pack", ["build-binaries"], triskele, pack_cmd, f"{packs}/DONE.json",
                    1.0, 6000, resume=pack_cmd, notes={
                        "waits_for": f"{args.content}/DONE.json (the code sample is complete); exit 75 until then",
                        "outputs": f"{packs}/{{base,coding/<key>}}/{{train,validation}}.jsonl on local disk; "
                                   "manifests copied to {run_dir}/pretrain/packs"}))

    base_tokens, base_available, base_from = pack_tokens_per_row(packs, "base")
    base_budget, base_thin = token_budget(args.tokens_per_param * base_params, base_available, args.max_epochs)
    base_steps = math.ceil(base_budget / base_tokens)
    base_out = f"{run}/pretrain/base/out"
    base_cmd = [trainer, "--config", f"{run}/pretrain/base-config.json", "--traces", f"{packs}/base/train.jsonl",
                "--steps", str(base_steps), "--seed", str(args.base_seed), "--all-groups", "--out", base_out,
                "--checkpoint-every", str(args.base_checkpoint_every),
                "--heldout-traces", f"{packs}/base/validation.jsonl", "--heldout-rows", "512",
                "--heldout-bits-per-byte", "--early-stop-window", str(2 * args.base_checkpoint_every),
                "--early-stop-patience", "4", *QUALITY_FLAGS, "--run-dir", f"{run}/pretrain/base/run",
                "--done-marker", f"{run}/pretrain/base/DONE.json", "--min-available-mib", "4500"]
    keep = ["--keep-checkpoints", str(args.keep_checkpoints)] if args.keep_checkpoints else []
    base_cmd += gate
    base_keep = args.base_keep_checkpoints or args.keep_checkpoints
    base_cmd += ["--keep-checkpoints", str(base_keep)] if base_keep else []
    base_hours = round(base_steps * base_tokens * args.base_ms_per_token / 3.6e6, 1)
    jobs.append(job("train-base", "train", ["build-binaries", "pack-code"], unifur, base_cmd,
                    f"{run}/pretrain/base/DONE.json", base_hours, 4500, env=env8,
                    resume=base_cmd + ["--resume", "{latest_checkpoint}"],
                    checkpoint_glob=f"{base_out}/step-*/student.mpk", notes={
                        "steps_from": f"min({args.tokens_per_param} tokens per base parameter x {base_params}, "
                                      f"{args.max_epochs} x the pack's {base_available} train tokens) / "
                                      f"{base_tokens} supervised tokens per row ({base_from})",
                        "thin": base_thin,
                        "est_from": f"{args.base_ms_per_token} ms per supervised token (all groups, 8 threads, "
                                    "release build, measured on the busy dev host)"}))

    export_cmd = [modules_bin, "export", "--config", f"{run}/pretrain/base-config.json",
                  "--checkpoint-from", f"{run}/pretrain/base/DONE.json", "--out", store]
    jobs.append(job("export-base", "pack", ["build-binaries", "train-base"], unifur, export_cmd,
                    f"{store}/manifest.json", 0.05, 2000, resume=export_cmd, notes={
                        "what": "split the base checkpoint train-base's done marker names (export_checkpoint: "
                                "the best held-out one after an early stop, else the last) into "
                                "modules/store: config.json, base/, experts/field/general (the base-only "
                                "reference), manifest.json (written last: the done marker)"}))

    for key in LANGUAGES:
        domain = f"coding/{key}"
        tokens, available, tokens_from = pack_tokens_per_row(packs, domain)
        budget, thin = token_budget(args.tokens_per_param * expert_params, available, args.max_epochs)
        steps = math.ceil(budget / tokens)
        work = f"{run}/modules/train/coding/{key}"
        seed = 1000 + index[key]
        train_cmd = [trainer, "--config", f"{store}/config.json", "--traces", f"{packs}/{domain}/train.jsonl",
                     "--steps", str(steps), "--seed", str(seed), "--out", f"{work}/out",
                     "--checkpoint-every", "2000", "--train-expert", domain, "--base-modules", store,
                     "--init-expert-from", "field/general", "--export-expert", store,
                     "--heldout-traces", f"{packs}/{domain}/validation.jsonl", "--heldout-rows", "512",
                     "--heldout-bits-per-byte", "--early-stop-window", "4000", "--early-stop-patience", "3",
                     *QUALITY_FLAGS, "--run-dir", f"{work}/run",
                     "--done-marker", f"{work}/DONE.json", "--wait-for-base", "--min-available-mib", "4000"] + gate + keep
        jobs.append(job(f"train-{domain.replace('/', '-')}", "train",
                        ["build-binaries", "pack-code", "export-base"], unifur, train_cmd,
                        f"{work}/DONE.json", round(steps * tokens * args.expert_ms_per_token / 3.6e6, 1), 4000,
                        env=env4, resume=train_cmd + ["--resume", "{latest_checkpoint}"],
                        checkpoint_glob=f"{work}/out/step-*/student.mpk", notes={
                            "domain": domain, "domain_index": index[key],
                            "steps_from": f"min({args.tokens_per_param} tokens per expert parameter x "
                                          f"{expert_params}, {args.max_epochs} x the pack's {available} train "
                                          f"tokens) / {tokens} supervised tokens per row ({tokens_from})",
                            "thin": thin,
                            "est_from": f"{args.expert_ms_per_token} ms per supervised token (frozen base, "
                                        "4 threads, release build, measured on the busy dev host)"}))
        result = f"{run}/pretrain/eval/coding/{key}.json"
        eval_cmd = [modules_bin, "bpb", "--dir", store, "--traces", f"{packs}/{domain}/validation.jsonl",
                    "--module", "field/general", "--module", domain, "--max-rows", str(args.eval_rows),
                    "--out", result, "--done-marker", f"{run}/pretrain/eval/coding/{key}.DONE.json"] + gate
        jobs.append(job(f"eval-{domain.replace('/', '-')}", "eval",
                        ["build-binaries", f"train-{domain.replace('/', '-')}"], unifur, eval_cmd,
                        f"{run}/pretrain/eval/coding/{key}.DONE.json", 0.6, 3000, env=env4, resume=eval_cmd,
                        notes={"metric": "held-out bits per byte on the first --max-rows validation rows "
                                         "(seeded order): base alone (field/general) vs base + the expert; "
                                         "delta < 0 means the expert helped"}))
        ft_work = f"{work}/finetune"
        ft_cmd = [trainer, "--config", f"{store}/config.json", "--traces", "{pack}/train.jsonl",
                  "--steps", str(args.finetune_steps), "--lr", str(args.finetune_lr), "--seed", str(seed),
                  "--out", f"{ft_work}/out", "--checkpoint-every", "250", "--train-expert", domain,
                  "--base-modules", store, "--export-expert", store, "--done-marker", f"{ft_work}/DONE.json",
                  "--wait-for-base", "--scan-prompt-secrets", "--min-available-mib", "4000"] + keep
        jobs.append(job(f"finetune-{domain.replace('/', '-')}", "train",
                        ["build-binaries", f"train-{domain.replace('/', '-')}", f"eval-{domain.replace('/', '-')}",
                         f"pack-{domain.replace('/', '-')}"], unifur, ft_cmd, f"{ft_work}/DONE.json",
                        round(args.finetune_steps * 1024 * args.expert_ms_per_token / 3.6e6, 1), 4000, env=env4,
                        resume=ft_cmd + ["--resume", "{latest_checkpoint}"],
                        checkpoint_glob=f"{ft_work}/out/step-*/student.mpk", notes={
                            "domain": domain,
                            "what": "continue the stored code expert on the verified teacher pack (instruction "
                                    "format); --train-expert loads the stored module because the store has it"}))
    for item in jobs:
        if item["name"].startswith("finetune-coding-"):
            item["domain"] = "coding/" + item["name"][len("finetune-coding-"):]  # {pack}: the teacher pack
    return jobs


UPCYCLE_FLAG = ["--init-expert-from", "field/general"]


def upcycle_job(job):
    """Add ``--init-expert-from field/general`` after ``--base-modules <dir>`` in a ``--train-expert``
    job's command and resume_command; returns whether anything changed."""
    changed = False
    for key in ("command", "resume_command"):
        argv = job.get(key)
        if not argv or "--train-expert" not in argv or "--init-expert-from" in argv:
            continue
        at = argv.index("--base-modules") + 2 if "--base-modules" in argv else len(argv)
        job[key] = argv[:at] + UPCYCLE_FLAG + argv[at:]
        changed = True
    return changed


def cmd_upcycle_jobs(args):
    """Upcycle the expert jobs whose names start with ``--prefix`` (default the 18 security fields)."""
    jobs_dir = Path(args.run_dir) / "jobs"
    changed = []
    for path in sorted(jobs_dir.glob(f"{args.prefix}*.json")):
        job = json.loads(path.read_text(encoding="utf-8"))
        if upcycle_job(job):
            atomic_write_json(path, job)
            changed.append(job["name"])
    print(json.dumps({"upcycled": changed}))
    return 0


def cmd_jobs(args):
    jobs_dir = Path(args.run_dir) / "jobs"
    backup = None
    if not args.dry_run and jobs_dir.is_dir():
        stamp = time.strftime("%Y%m%d-%H%M%S")
        backup = Path(args.run_dir) / "pretrain" / f"jobs-backup-{stamp}-{os.getpid()}"
        shutil.copytree(jobs_dir, backup)
    jobs = build_jobs(args)
    written = []
    for item in jobs:
        if args.dry_run:
            continue
        atomic_write_json(jobs_dir / f"{item['name']}.json", item)
        written.append(item["name"])
    print(json.dumps({"backup": str(backup) if backup else None, "written": written if not args.dry_run else
                      [j["name"] for j in jobs], "dry_run": args.dry_run}))
    return 0


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pack = sub.add_parser("pack", help="chunk, screen and partition the corpus")
    pack.add_argument("--content", required=True)
    pack.add_argument("--selection", help="optional: SUMMARY.json is recorded, <Folder>.jsonl cross-checked")
    pack.add_argument("--source-name", default="code-sample", help="the rows' `source` value")
    pack.add_argument("--out", required=True)
    pack.add_argument("--screen-bin", help="optional: expert_modules (runs `screen-traces`); without it the built-in gate_view screen is used")
    pack.add_argument("--eval", action="append", default=[], help="eval set to decontaminate against")
    pack.add_argument("--manifest-dir", help="copy every manifest here (the run directory)")
    pack.add_argument("--context", type=int, default=1024, help="the model's context (BOS + chunk + EOS)")
    pack.add_argument("--base-mb", type=float, default=160.0)
    pack.add_argument("--markdown-share", type=float, default=0.25)
    pack.add_argument("--base-val-rows", type=int, default=64, help="base validation rows per stratum")
    pack.add_argument("--gate-version", help="AntiCheat gate version for screen-traces (e.g. v2); recorded "
                      "in the manifests; the trainer must load with the same --gate-version")
    pack.add_argument("--chunk-only-classes", default="",
                      help="comma-separated reject classes that drop only their chunk, not the whole file "
                           "(data-broken always does), e.g. cheat:data-suppression,cheat:data-stub")
    pack.add_argument("--leak-threshold", type=float, default=0.5,
                      help="drop validation rows with at least this share of shingles in the train split")
    pack.add_argument("--expert-target-mb", type=float, default=21.25,
                      help="kept train bytes each expert keeps before its language gives the base its share "
                           "(20 tokens x 1,062,361 expert parameters)")
    pack.add_argument("--threads", type=int, default=4)
    pack.add_argument("--only", nargs="*", help="strata to pack (tests and development)")
    pack.add_argument("--base-from", metavar="BASE_PACK_DIR",
                      help="freeze the base partition to the train files of this existing base pack (its "
                           "train.jsonl must match its manifest.json); rebuilds the experts under a new screen "
                           "without moving a file between a running base and an expert")
    pack.add_argument("--exact-dup-holdout", action=argparse.BooleanOptionalAction, default=None,
                      help="also quarantine validation rows byte-identical to a train row of their language "
                           "(and, with --base-from, to any row of the frozen base); default: on under q1")
    pack.add_argument("--profile", choices=PROFILES,
                      help="quality profile (default q1, the newest): q1 turns on --family-split and "
                           "--exact-dup-holdout and records quality_profile in the manifests; legacy packs "
                           "exactly as before profiles existed")
    add_family_arguments(pack)
    mode = pack.add_mutually_exclusive_group()
    mode.add_argument("--wait-for-input", action="store_true",
                      help="exit 75 with paused_until_unix until content/DONE.json exists")
    mode.add_argument("--allow-partial", action="store_true",
                      help="pack the shards present (no DONE.json is written)")
    families = sub.add_parser("families", help="dry run of the Q05 near-duplicate family split: which "
                              "validation files would move to train, per stratum, and the time it takes")
    families.add_argument("--content", required=True)
    families.add_argument("--selection")
    families.add_argument("--only", nargs="*", help="strata to include (default: every stratum)")
    families.add_argument("--family-threshold", type=float, default=FAMILY_THRESHOLD)
    families.add_argument("--family-max-df", type=int, default=FAMILY_MAX_DF)
    families.add_argument("--out", required=True, help="the report (JSON)")
    families.add_argument("--listing", help="also write one JSONL row per moved or flagged file here")
    jobs = sub.add_parser("jobs", help="write the queue job files")
    jobs.add_argument("--run-dir", required=True)
    jobs.add_argument("--packs", required=True)
    jobs.add_argument("--content", required=True)
    jobs.add_argument("--selection")
    jobs.add_argument("--source-name", default="code-sample")
    jobs.add_argument("--unifur", help="cwd of the unifur jobs (default: this repo's root)")
    jobs.add_argument("--triskele", help="cwd of the pack job (default: this repo's root)")
    jobs.add_argument("--eval", action="append", default=[])
    jobs.add_argument("--context", type=int, default=1024)
    jobs.add_argument("--base-mb", type=float, default=160.0)
    jobs.add_argument("--markdown-share", type=float, default=0.25)
    jobs.add_argument("--tokens-per-param", type=float, default=20.0)
    jobs.add_argument("--max-epochs", type=float, default=2.0,
                      help="cap a job's tokens at this many passes over its pack (thin packs)")
    jobs.add_argument("--base-seed", type=int, default=7)
    jobs.add_argument("--base-checkpoint-every", type=int, default=4000)
    jobs.add_argument("--base-ms-per-token", type=float, required=True,
                      help="measured: --all-groups, 8 threads, release build")
    jobs.add_argument("--expert-ms-per-token", type=float, required=True,
                      help="measured: --train-expert on the frozen base, 4 threads, release build")
    jobs.add_argument("--eval-rows", type=int, default=512)
    jobs.add_argument("--finetune-steps", type=int, default=1000)
    jobs.add_argument("--finetune-lr", type=float, default=0.003)
    jobs.add_argument("--chunk-only-classes", default="", help="passed to the pack job")
    jobs.add_argument("--gate-version", help="AntiCheat gate version for the pack, train, eval and fine-tune jobs")
    jobs.add_argument("--keep-checkpoints", type=int,
                      help="train jobs keep only the newest N checkpoints (trainer --keep-checkpoints)")
    jobs.add_argument("--base-keep-checkpoints", type=int,
                      help="train-base keeps this many instead (default --keep-checkpoints)")
    jobs.add_argument("--sizing", help="recommended.size.json (default: <run-dir>/modules/sizing/recommended.size.json "
                      "when present, else --base-params/--expert-params)")
    jobs.add_argument("--base-params", type=int, help="base parameter count when no sizing file exists")
    jobs.add_argument("--expert-params", type=int, help="expert parameter count when no sizing file exists")
    jobs.add_argument("--domains", help="domains-v1.json (default: <run-dir>/domains-v1.json when present, "
                      "else this packer's language order)")
    jobs.add_argument("--dry-run", action="store_true")
    upcycle = sub.add_parser("upcycle-jobs", help="add --init-expert-from field/general to existing expert jobs")
    upcycle.add_argument("--run-dir", required=True)
    upcycle.add_argument("--prefix", default="train-cybersecurity-")
    return ap


def main(argv=None):
    args = parser().parse_args(argv)
    if args.cmd == "pack":
        return cmd_pack(args)
    if args.cmd == "families":
        return cmd_families(args)
    if args.cmd == "jobs":
        return cmd_jobs(args)
    if args.cmd == "upcycle-jobs":
        return cmd_upcycle_jobs(args)
    raise ValueError(f"unknown command {args.cmd!r}")


if __name__ == "__main__":
    sys.exit(main())
