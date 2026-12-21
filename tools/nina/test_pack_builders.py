"""Plain-assert tests for the vendored code packer and the three data builders.

Runnable as:  python3 tools/nina/test_pack_builders.py
(Not run by `make gate`, which is Rust-only; run manually and read the output.)
"""

import ast
from collections import Counter
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))

import balance_rotation  # noqa: E402
import evidence_features  # noqa: E402
import gate_view  # noqa: E402
import pack_code_corpus  # noqa: E402
import worked_lessons  # noqa: E402


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def write_content(root, records, folder="PyFolder"):
    shard_dir = Path(root) / folder
    shard_dir.mkdir(parents=True, exist_ok=True)
    with (shard_dir / "shard-00000.jsonl").open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    return Path(root)


def record(blob, text, split="train", order=1, key="python", repo="synthetic/repo"):
    return {
        "blob_id": blob, "contract_key": key, "repo_name": repo,
        "path": f"src/{blob}.py", "detected_licenses": ["MIT"],
        "license_type": "permissive", "split": split, "order_key": order,
        "src_encoding": "utf-8", "text": text,
    }


def run_pack(content, out, *extra):
    cmd = [sys.executable, str(Path(__file__).with_name("pack_code_corpus.py")), "pack",
           "--content", str(content), "--out", str(out), "--allow-partial", "--context", "48",
           "--base-mb", "1", *extra]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert result.returncode == 0, f"pack failed ({result.returncode}):\n{result.stdout}\n{result.stderr}"
    return result


def test_gate_aware_cut_never_splits_line_or_block_comment():
    text = (
        "fn a() {\n"
        "    /* start of comment\n"
        "       middle { still comment\n"
        "       end of comment */\n"
        "    let x = 1;\n"
        "}\n"
        "fn b() {\n"
        "    let y = 2;\n"
        "}\n"
    )
    chunks = pack_code_corpus.chunk_text(text, "rust", 42)
    assert "".join(chunk for chunk, _ in chunks) == text, "chunks must join back to the file exactly"
    planned = [chunk for chunk, ok in chunks if ok]
    assert planned, "expected at least one gate-planned chunk"
    for chunk in planned:
        assert len(chunk.encode("utf-8")) <= 42
        assert chunk.endswith("\n"), f"planned cut split a line: {chunk!r}"
        assert gate_view.gate_reasons(chunk, "rust") == [], f"planned chunk is gate-broken: {chunk!r}"
    # Python triple-quoted string: the planned cut must wait for the closing quotes
    # (a block longer than the whole budget is the chunker's documented scaffolding case).
    pytext = 'a = 1\nx = """start\nmid\nend"""\ny = 2\nz = 3\nw = 4\n'
    pychunks = pack_code_corpus.chunk_text(pytext, "python", 28)
    assert "".join(chunk for chunk, _ in pychunks) == pytext
    for chunk, ok in pychunks:
        if ok:
            assert gate_view.gate_reasons(chunk, "python") == [], f"python chunk gate-broken: {chunk!r}"
    print("ok - gate-aware cut keeps lines and block comments intact")


def test_whole_file_drop_on_split_secret(tmp):
    clean = "alpha = 1\nbeta = alpha + 2\nprint(beta)\n"
    # One long line whose AKIA secret straddles the 46-byte hard-cut boundary, so no
    # single chunk carries the whole secret but the whole file does.
    secret = "AKIAIOSFODNN7EXAMPLE"
    long_line = 'value = "' + "p" * 30 + " " + secret + '"\n'  # secret starts at byte 40, cut at 46
    assert len(value := long_line.encode()) > 46
    leaky = long_line + "print(value)\n"
    pieces = pack_code_corpus.chunk_text(leaky, "python", 46)
    assert all(gate_view.scan_secret_reasons(chunk) == [] for chunk, _ in pieces), \
        "test premise broken: a chunk already carries the whole secret"
    assert gate_view.scan_secret_reasons(leaky) != [], "test premise broken: whole file has no secret"
    content = write_content(tmp / "content", [
        record("clean1", clean, order=1),
        record("leaky1", leaky, order=2),
    ])
    out = tmp / "out-secret"
    run_pack(content, out, "--profile", "legacy")
    kept_blobs = set()
    for path in out.rglob("train.jsonl"):
        kept_blobs.update(row["blob_id"] for row in read_jsonl(path))
    assert "clean1" in kept_blobs, f"clean file missing from packs: {sorted(kept_blobs)}"
    assert "leaky1" not in kept_blobs, "file with split secret survived screening"
    rejects = read_jsonl(out / "screen" / "file-rejects-python.jsonl")
    assert any(r["blob_id"] == "leaky1" for r in rejects), f"leaky file not in file-rejects: {rejects}"
    print("ok - whole-file screen drops the file whose secret is split across chunks")


def test_frozen_base_exactness(tmp):
    texts = {name: f"{name} = {i}\nprint({name})\n" for i, name in enumerate(("aaa", "bbb", "ccc"), 1)}
    content = write_content(tmp / "content-frozen", [
        record("file-a", texts["aaa"], order=1),
        record("file-b", texts["bbb"], order=2),
        record("file-c", texts["ccc"], order=3),
    ])
    frozen_dir = tmp / "frozen-base"
    frozen_dir.mkdir(parents=True)
    frozen_row = {"id": "code:python:file-a:0", "prompt": "", "completion": texts["aaa"],
                  "language": "python", "domain": "coding/python", "blob_id": "file-a",
                  "repo": "synthetic/repo", "path": "src/file-a.py", "eos": True}
    train_path = frozen_dir / "train.jsonl"
    train_path.write_text(json.dumps(frozen_row) + "\n", encoding="utf-8")
    (frozen_dir / "manifest.json").write_text(json.dumps(
        {"files": {"train.jsonl": {"sha256": hashlib.sha256(train_path.read_bytes()).hexdigest()}}}),
        encoding="utf-8")
    out = tmp / "out-frozen"
    run_pack(content, out, "--profile", "legacy", "--base-from", str(frozen_dir))
    base_blobs = {row["blob_id"] for row in read_jsonl(out / "base" / "train.jsonl")}
    expert_blobs = {row["blob_id"] for row in read_jsonl(out / "coding" / "python" / "train.jsonl")}
    assert base_blobs == {"file-a"}, f"frozen base must be exactly file-a, got {sorted(base_blobs)}"
    assert expert_blobs == {"file-b", "file-c"}, f"expert must hold the rest, got {sorted(expert_blobs)}"
    assert base_blobs.isdisjoint(expert_blobs), "base and expert overlap on a file"
    print("ok - frozen base is exact and disjoint from the expert split")


def test_family_split_moves_near_duplicate_validation_to_train(tmp):
    shared = [f"shared_line_{i} = compute_something_{i}()" for i in range(6)]
    train_text = "\n".join(shared + ["train_only = 1", "print(train_only)"]) + "\n"
    val_text = "\n".join(shared + ["double_long_line_alpha = 11111", "double_long_line_beta_value = 22222"]) + "\n"
    assert len(shared[0]) > 20
    content = write_content(tmp / "content-family", [
        record("train-file", train_text, order=1),
        record("val-twin", val_text, split="val", order=2),
    ])
    out = tmp / "out-family"
    run_pack(content, out, "--profile", "q1")  # q1 turns the family split on by default
    train_blobs = set()
    for path in (out / "base" / "train.jsonl", out / "coding" / "python" / "train.jsonl"):
        if path.exists():
            train_blobs.update(row["blob_id"] for row in read_jsonl(path))
    val_blobs = {row["blob_id"] for row in read_jsonl(out / "coding" / "python" / "validation.jsonl")} \
        if (out / "coding" / "python" / "validation.jsonl").exists() else set()
    assert "val-twin" in train_blobs, f"near-duplicate validation file did not move to train: {train_blobs}"
    assert "val-twin" not in val_blobs
    print("ok - family split moves a near-duplicate validation file to train")


def test_worked_rows_verify_and_are_value_diverse():
    rows = worked_lessons.generate(240, seed=7)
    assert len(rows) == 240
    answers = []
    for row in rows:
        worked_lessons.validate_row(row)
        assert row["split"] in ("train", "validation", "test")
        assert row["question"].endswith(worked_lessons.INSTRUCTION)
        calc, final = row["answer"].split("\n")
        expr = calc.removeprefix("Calculation: ")
        value = Fraction(eval(expr, {"__builtins__": {}}, {}))  # generated exprs: digits + ()*/-
        assert isinstance(ast.parse(expr, mode="eval").body, ast.BinOp)
        assert value.denominator == 1 and str(value.numerator) == final.removeprefix("Final answer: ")
        assert row["grading"] == {"kind": "worked", "expected": final.removeprefix("Final answer: ")}
        answers.append(row["grading"]["expected"])
    counts = Counter(answers)
    assert len(counts) >= 120, f"answers collapsed: only {len(counts)} distinct"
    assert max(counts.values()) <= 2, f"single-answer collapse: {counts.most_common(3)}"
    assert {r["split"] for r in rows} == {"train", "validation", "test"}
    assert {r["topic"] for r in rows} >= {"addition", "subtraction", "multiplication", "exact division"}
    tampered = json.loads(json.dumps(rows[0]))
    tampered["grading"]["expected"] = str(int(tampered["grading"]["expected"]) + 1)
    try:
        worked_lessons.validate_row(tampered)
        raise AssertionError("tampered worked row passed validation")
    except ValueError:
        pass
    assert worked_lessons.generate(10, seed=3) == worked_lessons.generate(10, seed=3), "generation not deterministic"
    print(f"ok - worked rows verify arithmetically ({len(counts)} distinct answers in 240 rows)")


def test_rotation_uniform_letters_shared_group_unique_ids():
    rows = [
        {"id": "q1", "question": "Capital of France?", "options": ["Paris", "Rome", "Oslo", "Lima"], "correct": 0},
        {"id": "q2", "question": "Two plus two?", "options": ["3", "4", "5", "6"], "correct": 1},
        {"id": "q3", "question": "Water formula?", "options": ["CO2", "O2", "H2S", "H2O"], "correct": 3},
    ]
    rotated = balance_rotation.label_balanced_rows(rows)
    assert len(rotated) == 12
    letters = Counter(row["answer_letter"] for row in rotated)
    assert letters == {"A": 3, "B": 3, "C": 3, "D": 3}, f"letters not uniform: {letters}"
    ids = [row["id"] for row in rotated]
    assert len(ids) == len(set(ids)) == 12
    for source in rows:
        variants = [r for r in rotated if r["id"] == source["id"] or r["id"].startswith(source["id"] + "/rotation-")]
        assert len(variants) == 4
        assert len({r["group"] for r in variants}) == 1, "rotation variants must share one group id"
        assert {r["options"][r["correct"]] for r in variants} == {source["options"][source["correct"]]}
        assert {tuple(sorted(r["options"])) for r in variants} == {tuple(sorted(source["options"]))}
    assert balance_rotation.label_balanced_rows(rows) == rotated, "rotation not deterministic"
    print("ok - rotation yields uniform letters, shared groups, unique ids, deterministically")


def test_evidence_features_distinguish_supporting_from_irrelevant():
    question = "Which gas do plants absorb from the air for photosynthesis?"
    option = "carbon dioxide"
    supporting = ("Photosynthesis is how plants make food. "
                  "Plants absorb carbon dioxide from the air for photosynthesis.")
    irrelevant = "The river flows past the mountains. Water moves downhill in cold winter weather."
    sup = evidence_features.compute_features(question, option, supporting)
    irr = evidence_features.compute_features(question, option, irrelevant)
    assert sup["mention_type"] == "L" and sup["coverage"] >= 2 and sup["term_overlap"] >= 2, sup
    assert sup["candidate_near_term"] >= 2, sup
    assert irr["mention_type"] == "U" and irr["coverage"] == 0 and irr["term_overlap"] == 0, irr
    assert sup["features"] != irr["features"]
    negated = evidence_features.compute_features(
        question, option, "Plants do not absorb carbon dioxide from the air for photosynthesis.")
    assert negated["negation"] == 1 and negated["mention_type"] == "L", negated
    framed = evidence_features.render(question, option, supporting)
    masked = evidence_features.render(question, option, supporting, mask=True)
    zeroed = evidence_features.render(question, option, supporting, zero_features=True)
    assert framed.endswith("F:" + sup["features"]) and len(framed.encode()) + 3 <= evidence_features.WIDTH
    assert masked.endswith("F:?????") and zeroed.endswith("F:0000U")
    assert len(masked.encode()) == len(framed.encode()) == len(zeroed.encode())
    prompts = evidence_features.features_for_options(question, [option, "oxygen"], supporting)
    assert prompts[0].endswith("F:" + sup["features"])
    print(f"ok - evidence features distinguish support ({sup['features']}) from irrelevance ({irr['features']}); "
          f"stemmer={evidence_features.STEMMER_NAME}")


def test_jobs_sizing_and_upcycle(tmp):
    import pack_code_corpus as packer

    run_dir = tmp / "run"
    packs = tmp / "packs"
    content = tmp / "content"
    for name, mean, total in (("base", 800.0, 8_000_000), ("coding/rust", 600.0, 800_000)):
        manifest = packs / name
        manifest.mkdir(parents=True)
        (manifest / "manifest.json").write_text(json.dumps(
            {"train": {"mean_supervised_tokens_per_row": mean, "supervised_tokens": total}}))
    argv = ["jobs", "--run-dir", str(run_dir), "--packs", str(packs), "--content", str(content),
            "--base-params", "1000000", "--expert-params", "100000",
            "--base-ms-per-token", "5.5", "--expert-ms-per-token", "4.5", "--dry-run"]
    args = packer.parser().parse_args(argv)
    jobs = packer.build_jobs(args)
    by_name = {j["name"]: j for j in jobs}
    assert by_name["pack-code"]["schema"] == "specialist-job/1"
    assert "tools/nina/pack_code_corpus.py" in by_name["pack-code"]["command"]
    # base: min(20 * 1_000_000, 2 * 8_000_000) / 800 = 20_000 steps (capped at 2 epochs, thin).
    base_cmd = by_name["train-base"]["command"]
    assert base_cmd[base_cmd.index("--steps") + 1] == "20000", base_cmd
    assert by_name["train-base"]["notes"]["steps_from"].startswith("min(20.0 tokens per base parameter")
    assert by_name["train-base"]["notes"]["thin"] is True
    # rust expert: min(20 * 100_000, 2 * 800_000) / 600 -> capped at 2 epochs = 2667 steps, thin.
    rust_cmd = by_name["train-coding-rust"]["command"]
    assert rust_cmd[rust_cmd.index("--steps") + 1] == "2667", rust_cmd
    assert by_name["train-coding-rust"]["notes"]["thin"] is True
    assert by_name["train-coding-rust"]["depends_on"] == ["build-binaries", "pack-code", "export-base"]
    assert f"train-{by_name['finetune-coding-rust']['domain'].replace('/', '-')}" in \
        by_name["finetune-coding-rust"]["depends_on"]
    # Sizing is refused by name when neither a file nor the counts are given.
    bare = packer.parser().parse_args(
        ["jobs", "--run-dir", str(run_dir), "--packs", str(packs), "--content", str(content),
         "--base-ms-per-token", "5.5", "--expert-ms-per-token", "4.5"])
    try:
        packer.sizing(bare)
        raise AssertionError("sizing without a file or counts must be refused")
    except ValueError as exc:
        assert "--base-params" in str(exc), exc
    # upcycle_job inserts the flag once, after --base-modules, in both argv forms.
    job = json.loads(json.dumps(by_name["train-coding-rust"]))
    for key in ("command", "resume_command"):
        argv = job[key]
        at = argv.index("--init-expert-from")
        del argv[at:at + 2]
    assert packer.upcycle_job(job) is True
    assert packer.upcycle_job(job) is False
    cmd = job["command"]
    at = cmd.index("--init-expert-from")
    assert cmd[at - 2:at] == ["--base-modules", cmd[at - 1]] and cmd[at + 1] == "field/general"
    print("ok - jobs sizing/thin-pack budgets and upcycle flag placement")


def main():
    test_gate_aware_cut_never_splits_line_or_block_comment()
    with tempfile.TemporaryDirectory(prefix="pack-builders-", dir="/tmp/opencode") as tmp:
        tmp = Path(tmp)
        test_whole_file_drop_on_split_secret(tmp)
        test_frozen_base_exactness(tmp)
        test_family_split_moves_near_duplicate_validation_to_train(tmp)
        test_jobs_sizing_and_upcycle(tmp)
    test_worked_rows_verify_and_are_value_diverse()
    test_rotation_uniform_letters_shared_group_unique_ids()
    test_evidence_features_distinguish_supporting_from_irrelevant()
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
