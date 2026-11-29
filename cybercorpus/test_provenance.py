"""Opt-in provenance in the historical ingest and split scripts (research findings D03, D05).

    python3 -B -m unittest discover -s cybercorpus -p 'test_provenance.py'

Tiny fixtures only; no network and no HuggingFace download (a fake ``datasets`` module stands
in for the streaming loader).
"""

import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent


def load(name):
    spec = importlib.util.spec_from_file_location(f"provenance_test_{name}", HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(HERE))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(HERE))
    return module


def fake_datasets(calls, rows):
    module = types.ModuleType("datasets")

    def load_dataset(name, **kwargs):
        calls.append((name, kwargs))
        return iter(rows)

    module.load_dataset = load_dataset
    return module


def tree(root):
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


class IngestProvenance(unittest.TestCase):
    def test_fixture_ingest_is_unchanged_and_the_provenance_records_every_document(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            fixtures = root / "fixtures"
            fixtures.mkdir()
            (fixtures / "math.jsonl").write_text(
                "".join(json.dumps({"query": f"What is {i}+{i}?", "response": str(2 * i)}) + "\n" for i in range(4)),
                encoding="utf-8")
            base = [sys.executable, "-B", str(HERE / "ingest_hf.py"), "--field", "math", "--fixture", str(fixtures)]
            subprocess.run([*base, "--out", str(root / "plain")], check=True, capture_output=True)
            provenance = root / "ingest-provenance.json"
            subprocess.run([*base, "--out", str(root / "recorded"), "--provenance", str(provenance)],
                           check=True, capture_output=True)
            self.assertEqual(tree(root / "plain"), tree(root / "recorded"), "the raw tree is byte-identical")
            record = json.loads(provenance.read_text(encoding="utf-8"))
            self.assertEqual(record["format"], "ingest-provenance/1")
            self.assertEqual(record["mode"], "fixture")
            self.assertEqual(record["unpinned"], [])
            spec = record["specs"][0]
            self.assertEqual((spec["id"], spec["selection"], spec["documents"]), ("fixture:math", "fixture-first-n", 4))
            self.assertEqual(spec["fixture_sha256"], hashlib.sha256((fixtures / "math.jsonl").read_bytes()).hexdigest())
            written = [hashlib.sha256(data).hexdigest() for _, data in sorted(tree(root / "plain").items())]
            self.assertEqual(spec["document_sha256"], written)

    def test_a_pinned_revision_reaches_the_loader_and_unpinned_specs_can_be_refused(self):
        ingest = load("ingest_hf")
        calls = []
        rows = [{"text": "row one"}, {"text": "row two"}, {"text": "row three"}]
        with mock.patch.dict(sys.modules, {"datasets": fake_datasets(calls, rows)}):
            self.assertEqual(len(list(ingest.iter_hf_rows({"id": "org/a", "revision": "abc123"}, 2))), 2)
            list(ingest.iter_hf_rows({"id": "org/b"}, 1))
            self.assertEqual(calls[0][1]["revision"], "abc123")
            self.assertNotIn("revision", calls[1][1], "an unpinned map passes no revision (unchanged)")
            with tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                (root / "map.json").write_text(json.dumps({"science": [{"id": "org/a", "text_fields": ["text"]}]}),
                                               encoding="utf-8")
                argv = ["ingest_hf.py", "--map", str(root / "map.json"), "--out", str(root / "raw"), "--limit", "2"]
                with mock.patch.object(sys, "argv", [*argv, "--require-revision"]), \
                        contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(ingest.main(), 2)
                self.assertFalse((root / "raw").exists())
                (root / "map.json").write_text(json.dumps({"science": [
                    {"id": "org/a", "revision": "abc123", "text_fields": ["text"]}]}), encoding="utf-8")
                provenance = root / "prov.json"
                with mock.patch.object(sys, "argv", [*argv, "--require-revision", "--provenance", str(provenance)]), \
                        contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(ingest.main(), 0)
                record = json.loads(provenance.read_text(encoding="utf-8"))
                self.assertEqual(record["mode"], "hf-streaming")
                self.assertEqual(record["unpinned"], [])
                spec = record["specs"][0]
                self.assertEqual((spec["revision"], spec["selection"], spec["limit"], spec["documents"]),
                                 ("abc123", "stream-first-n", 2, 2))


class FamilyAssignments(unittest.TestCase):
    def run_split(self, splits, argv):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            raw, out = root / "raw", root / "out"
            raw.mkdir()
            out.mkdir()
            ids = ["doc-47", "doc-0", "doc-1", "doc-2"]
            (raw / "math.clean.jsonl").write_text(
                "".join(json.dumps({"id": i, "text": f"text of {i}"}) + "\n" for i in ids), encoding="utf-8")
            splits.RAW, splits.OUT, splits.FIELDS = raw, out, ["math"]
            assignments = root / "assignments.jsonl"
            assignments.write_text("".join(json.dumps({"id": i, "split": "validation" if i == "doc-0" else "train"})
                                           + "\n" for i in ids[: 4 if "--complete" in argv else 3]),
                                   encoding="utf-8")
            args = ["--assignments", str(assignments)] if "--assignments" in argv else []
            with contextlib.redirect_stdout(io.StringIO()):
                splits.main(args)
            return (out / "math-scale.val.corpus.bin").read_bytes(), splits.frame_document

    def test_default_split_is_per_id_and_assignments_move_whole_families(self):
        splits = load("make_val_splits")
        val, frame = self.run_split(splits, [])
        self.assertEqual(val, frame("text of doc-47"), "the historical per-ID hash split is unchanged")
        val, frame = self.run_split(splits, ["--assignments", "--complete"])
        self.assertEqual(val, frame("text of doc-0"))
        with self.assertRaises(SystemExit):
            self.run_split(splits, ["--assignments"])


if __name__ == "__main__":
    unittest.main()
