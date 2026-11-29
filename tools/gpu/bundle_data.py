#!/usr/bin/env python3
"""Bundle the training data and run skeleton for the GPU box, and verify it there (stdlib only).

The bundle is an uncompressed tar of the packs and the run directory's skeleton (jobs, runner,
contract, base config) plus a manifest that records every member's size and sha256, and the tar's
own sha256. Nothing is trusted on arrival: ``verify`` re-hashes every extracted file.

    # on the laptop (reads only; writes OUT)
    python3 -B tools/gpu/bundle_data.py create --out ~/nina-gpu-bundle \\
        --root /home/kali \\
        --include code-packs/base \\
        --include code-packs-v3/coding \\
        --run-dir /home/kali/nina-train/specialists-2026-11-28

    # on the GPU box, after copying the two files
    python3 -B bundle_data.py verify --bundle nina-data.tar --manifest nina-data.manifest.json
    python3 -B bundle_data.py extract --bundle nina-data.tar --manifest nina-data.manifest.json \\
        --dest /data/nina
    python3 -B bundle_data.py check --manifest nina-data.manifest.json --dest /data/nina

``create`` is resumable: it writes ``<out>/nina-data.tar.partial`` and renames it only when complete,
and skips the work when a finished bundle's manifest already matches the inputs' sizes and mtimes.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tarfile
import time

SCHEMA = "nina-gpu-bundle/1"
# The run directory's skeleton: what the GPU box needs to rebuild the queue there. Checkpoints, logs,
# queue state, run records and the pinned CPU binaries stay behind.
RUN_DIR_MEMBERS = ("domains-v1.json", "jobs", "runner", "pretrain/base-config.json", "modules/sizing")
SKIP_NAMES = ("__pycache__",)


def sha256_file(path, chunk=1 << 20):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def walk(base):
    """Every regular file under ``base`` (or ``base`` itself), sorted, skipping caches."""
    base = Path(base)
    if base.is_file():
        return [base]
    out = []
    for root, dirs, files in os.walk(base):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_NAMES)
        for name in sorted(files):
            path = Path(root) / name
            if path.is_file() and not path.is_symlink():
                out.append(path)
    return out


def members(args):
    """``[(source path, archive name)]`` of everything the bundle holds."""
    root = Path(args.root).resolve()
    found = []
    for include in args.include:
        source = (root / include).resolve()
        if not source.exists():
            sys.exit(f"--include {include}: {source} does not exist")
        for path in walk(source):
            found.append((path, "data/" + str(path.relative_to(root))))
    if args.run_dir:
        run_dir = Path(args.run_dir).resolve()
        for member in RUN_DIR_MEMBERS:
            source = run_dir / member
            if not source.exists():
                print(f"note: run dir member {member} is absent; skipped", file=sys.stderr)
                continue
            for path in walk(source):
                found.append((path, "run/" + str(path.relative_to(run_dir))))
    return found


def cmd_create(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tar_path = out / "nina-data.tar"
    manifest_path = out / "nina-data.manifest.json"
    found = members(args)
    stamp = [[str(src), name, src.stat().st_size, int(src.stat().st_mtime)] for src, name in found]
    if tar_path.exists() and manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous.get("inputs_stamp") == stamp:
            print(f"up to date: {tar_path} ({previous['tar_bytes']} bytes)")
            return 0
    partial = out / "nina-data.tar.partial"
    files = []
    started = time.time()
    with tarfile.open(partial, "w", format=tarfile.PAX_FORMAT) as tar:
        for index, (src, name) in enumerate(found, 1):
            digest = sha256_file(src)
            files.append({"name": name, "bytes": src.stat().st_size, "sha256": digest,
                          "source": str(src)})
            tar.add(src, arcname=name, recursive=False)
            if index % 50 == 0 or index == len(found):
                print(f"  {index}/{len(found)} files", file=sys.stderr)
    tar_sha = sha256_file(partial)
    os.replace(partial, tar_path)
    manifest = {
        "schema": SCHEMA,
        "created_unix": int(time.time()),
        "created_secs": round(time.time() - started, 1),
        "root": str(Path(args.root).resolve()),
        "run_dir": str(Path(args.run_dir).resolve()) if args.run_dir else None,
        "layout": {"data/": "paths relative to --root (the packs)",
                   "run/": "the run directory's skeleton: " + ", ".join(RUN_DIR_MEMBERS)},
        "tar": tar_path.name,
        "tar_bytes": tar_path.stat().st_size,
        "tar_sha256": tar_sha,
        "files": files,
        "total_bytes": sum(f["bytes"] for f in files),
        "inputs_stamp": stamp,
    }
    tmp = manifest_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, manifest_path)
    print(json.dumps({"bundle": str(tar_path), "manifest": str(manifest_path), "files": len(files),
                      "tar_bytes": manifest["tar_bytes"], "tar_sha256": tar_sha}))
    return 0


def load_manifest(path):
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    if manifest.get("schema") != SCHEMA:
        sys.exit(f"{path}: schema {manifest.get('schema')!r}, expected {SCHEMA!r}")
    return manifest


def cmd_verify(args):
    """The tar's sha256 and every member's sha256 inside it, before anything is extracted."""
    manifest = load_manifest(args.manifest)
    got = sha256_file(args.bundle)
    if got != manifest["tar_sha256"]:
        print(f"FAIL tar sha256 {got} != {manifest['tar_sha256']}")
        return 1
    expected = {f["name"]: f for f in manifest["files"]}
    seen = set()
    problems = []
    with tarfile.open(args.bundle, "r") as tar:
        for info in tar:
            if not info.isfile():
                continue
            entry = expected.get(info.name)
            if entry is None:
                problems.append(f"unexpected member {info.name}")
                continue
            digest = hashlib.sha256()
            handle = tar.extractfile(info)
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
            if digest.hexdigest() != entry["sha256"] or info.size != entry["bytes"]:
                problems.append(f"{info.name}: content differs from the manifest")
            seen.add(info.name)
    missing = sorted(set(expected) - seen)
    problems.extend(f"missing member {name}" for name in missing)
    for problem in problems:
        print(f"FAIL {problem}")
    print(json.dumps({"verified": not problems, "files": len(seen), "tar_sha256": got}))
    return 1 if problems else 0


def cmd_extract(args):
    manifest = load_manifest(args.manifest)
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    names = {f["name"] for f in manifest["files"]}
    with tarfile.open(args.bundle, "r") as tar:
        chosen = [info for info in tar.getmembers() if info.name in names and info.isfile()]
        try:
            tar.extractall(dest, members=chosen, filter="data")
        except TypeError:  # Python without extraction filters; members were verified by name
            tar.extractall(dest, members=chosen)
    print(f"extracted {len(chosen)} files under {dest}")
    return cmd_check(args)


def cmd_check(args):
    """Every extracted file against the manifest (re-runnable at any time)."""
    manifest = load_manifest(args.manifest)
    dest = Path(args.dest)
    problems = []
    for entry in manifest["files"]:
        path = dest / entry["name"]
        if not path.is_file():
            problems.append(f"missing {path}")
        elif path.stat().st_size != entry["bytes"] or sha256_file(path) != entry["sha256"]:
            problems.append(f"differs {path}")
    for problem in problems:
        print(f"FAIL {problem}")
    print(json.dumps({"checked": len(manifest["files"]), "ok": not problems, "dest": str(dest)}))
    return 1 if problems else 0


def main(argv=None):
    top = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = top.add_subparsers(dest="cmd", required=True)
    create = sub.add_parser("create", help="write the bundle and its manifest")
    create.add_argument("--out", required=True)
    create.add_argument("--root", required=True, help="--include paths are relative to this")
    create.add_argument("--include", action="append", default=[], help="a file or directory; repeatable")
    create.add_argument("--run-dir", help="also bundle this run directory's skeleton")
    verify = sub.add_parser("verify", help="check the tar and every member against the manifest")
    verify.add_argument("--bundle", required=True)
    verify.add_argument("--manifest", required=True)
    extract = sub.add_parser("extract", help="extract the manifest's members, then check them")
    extract.add_argument("--bundle", required=True)
    extract.add_argument("--manifest", required=True)
    extract.add_argument("--dest", required=True)
    check = sub.add_parser("check", help="re-hash extracted files against the manifest")
    check.add_argument("--manifest", required=True)
    check.add_argument("--dest", required=True)
    args = top.parse_args(argv)
    return {"create": cmd_create, "verify": cmd_verify, "extract": cmd_extract, "check": cmd_check}[
        args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
