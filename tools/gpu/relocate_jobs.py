#!/usr/bin/env python3
"""Rewrite a specialists run's job files for the GPU box (stdlib only).

Reads ``specialist-job/1`` files (``<old run dir>/jobs`` or a bundle's ``run/jobs``) and writes new ones
for another machine:

- every path: the old run directory becomes the new one, ``--map OLD=NEW`` prefixes are rewritten
  (longest first), and the pinned CPU binaries (``{run_dir}/bin/``, ``{run_dir}/bin-v3/``) become
  ``--bin-dir``; a ``cwd`` that maps nowhere becomes the new run directory;
- ``nim_distill_low_memory`` commands get ``--backend``/``--device``/``--batch-rows N`` and their
  update counts recomputed for N rows per update: ``--steps`` ceil(S/N) (the same rows budget),
  ``--checkpoint-every`` ceil(C/N), and ``--early-stop-window`` the same multiple of the new
  checkpoint interval it was of the old one (so every scored window still has a checkpoint to pin);
  ``--lr-base`` / ``--lr-expert`` set ``--lr`` for the base and expert runs (unset: the job's own);
- ``expert_modules bpb`` commands get ``--backend``/``--device`` with ``--gpu-eval``;
- ``env`` thread counts become ``--threads`` (the CPU side of a GPU run is small);
- ``notes.relocated`` records what changed and from what.

    python3 -B tools/gpu/relocate_jobs.py \\
        --jobs-from /data/nina/run/jobs-cpu --old-run-dir /home/kali/nina-train/specialists-2026-11-28 \\
        --new-run-dir /data/nina/run --map /home/kali/code-packs=/data/nina/data/code-packs \\
        --map /home/kali/code-packs-v3=/data/nina/data/code-packs-v3 \\
        --bin-dir '{run_dir}/bin-gpu' --backend cuda --device 0 --batch-rows 32 \\
        --lr-base 0.01 --lr-expert 0.01 --threads 4 --gpu-eval --out /data/nina/run/jobs --validate

Idempotent: rerunning with the same arguments rewrites the same files; an existing different file is
refused unless ``--force``.
"""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys

TRAINER = "nim_distill_low_memory"
MODULES = "expert_modules"
CPU_BIN_DIRS = ("{run_dir}/bin/", "{run_dir}/bin-v3/")
SET_BY_RELOCATOR = ("--backend", "--device", "--batch-rows")


def flag_value(argv, flag):
    if flag in argv:
        index = argv.index(flag)
        if index + 1 < len(argv):
            return argv[index + 1]
    return None


def set_flag(argv, flag, value):
    """``argv`` with ``flag value`` replaced or appended (before a trailing ``--resume X`` pair)."""
    argv = list(argv)
    if flag in argv:
        index = argv.index(flag)
        argv[index + 1] = value
        return argv
    if "--resume" in argv:
        index = argv.index("--resume")
        return argv[:index] + [flag, value] + argv[index:]
    return argv + [flag, value]


def drop_flags(argv, flags):
    out, skip = [], False
    for part in argv:
        if skip:
            skip = False
            continue
        if part in flags:
            skip = True
            continue
        out.append(part)
    return out


class Relocator:
    def __init__(self, args):
        self.args = args
        maps = []
        for item in args.map:
            if "=" not in item:
                sys.exit(f"--map {item}: expected OLD=NEW")
            old, new = item.split("=", 1)
            maps.append((old.rstrip("/"), new.rstrip("/")))
        maps.append((args.old_run_dir.rstrip("/"), args.new_run_dir.rstrip("/")))
        self.maps = sorted(maps, key=lambda pair: len(pair[0]), reverse=True)

    def path(self, text):
        for prefix in CPU_BIN_DIRS:
            if text.startswith(prefix):
                return self.args.bin_dir.rstrip("/") + "/" + text[len(prefix):]
        for old, new in self.maps:
            if text == old or text.startswith(old + "/"):
                return new + text[len(old):]
        return text

    def strings(self, value):
        if isinstance(value, str):
            return self.path(value)
        if isinstance(value, list):
            return [self.strings(item) for item in value]
        if isinstance(value, dict):
            return {key: self.strings(item) for key, item in value.items()}
        return value

    def mapped(self, path):
        return any(path == new or path.startswith(new + "/") for _, new in self.maps)

    def trainer(self, argv, job):
        """A trainer command for N rows per update; returns (argv, what changed)."""
        n = self.args.batch_rows
        argv = drop_flags(argv, SET_BY_RELOCATOR)
        change = {"batch_rows": n}
        steps = flag_value(argv, "--steps")
        if steps is None:
            sys.exit(f"{job['name']}: a trainer command without --steps")
        new_steps = math.ceil(int(steps) / n)
        argv = set_flag(argv, "--steps", str(new_steps))
        change["steps"] = [int(steps), new_steps]
        every = flag_value(argv, "--checkpoint-every")
        new_every = None
        if every is not None:
            new_every = max(1, math.ceil(int(every) / n))
            argv = set_flag(argv, "--checkpoint-every", str(new_every))
            change["checkpoint_every"] = [int(every), new_every]
        window = flag_value(argv, "--early-stop-window")
        if window is not None:
            old_window = int(window)
            if every is not None and old_window % int(every) == 0:
                new_window = new_every * (old_window // int(every))
            else:
                new_window = max(1, math.ceil(old_window / n))
            argv = set_flag(argv, "--early-stop-window", str(new_window))
            change["early_stop_window"] = [old_window, new_window]
        expert = "--train-expert" in argv
        lr = self.args.lr_expert if expert else self.args.lr_base
        if lr is not None:
            change["lr"] = [flag_value(argv, "--lr"), str(lr)]
            argv = set_flag(argv, "--lr", str(lr))
        if self.args.min_available_mib is not None:
            argv = set_flag(argv, "--min-available-mib", str(self.args.min_available_mib))
        tail = ["--backend", self.args.backend, "--batch-rows", str(n)]
        if self.args.device is not None:
            tail += ["--device", self.args.device]
        if "--resume" in argv:
            index = argv.index("--resume")
            argv = argv[:index] + tail + argv[index:]
        else:
            argv = argv + tail
        return argv, change

    def evaluator(self, argv):
        argv = drop_flags(argv, ("--backend", "--device"))
        if not self.args.gpu_eval or len(argv) < 2 or argv[1] != "bpb":
            return argv
        argv = argv + ["--backend", self.args.backend]
        if self.args.device is not None:
            argv += ["--device", self.args.device]
        return argv

    def job(self, job):
        new = self.strings(job)
        if not self.mapped(new.get("cwd", "")):
            new["cwd"] = self.args.new_run_dir
        relocated = {"from_run_dir": self.args.old_run_dir, "backend": self.args.backend}
        program = Path(new["command"][0]).name
        for key in ("command", "resume_command"):
            argv = new.get(key)
            if not argv:
                continue
            if program == TRAINER:
                argv, change = self.trainer(argv, new)
                relocated.update(change)
            elif program == MODULES:
                argv = self.evaluator(argv)
            new[key] = argv
        if self.args.threads is not None and new.get("env"):
            for name in ("MATMUL_NUM_THREADS", "RAYON_NUM_THREADS"):
                if name in new["env"]:
                    new["env"][name] = str(self.args.threads)
            relocated["threads"] = self.args.threads
        if self.args.min_available_mib is not None and "min_available_mib" in new:
            new["min_available_mib"] = self.args.min_available_mib
        notes = new.setdefault("notes", {})
        notes["relocated"] = relocated
        return new


def main(argv=None):
    top = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    top.add_argument("--jobs-from", required=True, help="directory of the original job files")
    top.add_argument("--old-run-dir", required=True)
    top.add_argument("--new-run-dir", required=True)
    top.add_argument("--map", action="append", default=[], help="OLD=NEW path prefix; repeatable")
    top.add_argument("--bin-dir", default="{run_dir}/bin-gpu",
                     help="replaces {run_dir}/bin and {run_dir}/bin-v3 (default {run_dir}/bin-gpu)")
    top.add_argument("--backend", default="cuda", choices=("cuda", "wgpu", "ndarray"))
    top.add_argument("--device", help="the trainer's --device (cuda: the ordinal)")
    top.add_argument("--batch-rows", type=int, required=True)
    top.add_argument("--lr-base", type=float, help="--lr of the base (non-expert) runs")
    top.add_argument("--lr-expert", type=float, help="--lr of the expert runs")
    top.add_argument("--threads", type=int, help="MATMUL/RAYON_NUM_THREADS of every job")
    top.add_argument("--min-available-mib", type=int, help="host RAM floor of every job")
    top.add_argument("--gpu-eval", action="store_true", help="bpb eval jobs run on --backend too")
    top.add_argument("--only", action="append", default=[], help="relocate only these job names")
    top.add_argument("--out", required=True)
    top.add_argument("--force", action="store_true", help="overwrite different existing job files")
    top.add_argument("--validate", action="store_true",
                     help="run <new run dir>/runner/specialist_queue.py validate on the result")
    args = top.parse_args(argv)
    if args.batch_rows < 1:
        sys.exit("--batch-rows must be positive")
    relocator = Relocator(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in sorted(Path(args.jobs_from).glob("*.json")):
        job = json.loads(path.read_text(encoding="utf-8"))
        if args.only and job.get("name") not in args.only:
            continue
        new = relocator.job(job)
        text = json.dumps(new, indent=2, sort_keys=True) + "\n"
        target = out / path.name
        if target.exists() and target.read_text(encoding="utf-8") != text and not args.force:
            sys.exit(f"{target} exists and differs; pass --force to overwrite")
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, target)
        moved = new["notes"]["relocated"]
        rows.append((new["name"], moved.get("steps"), moved.get("checkpoint_every"),
                     moved.get("early_stop_window"), moved.get("lr")))
    for name, steps, every, window, lr in rows:
        print(f"{name:34} steps {steps} ckpt {every} window {window} lr {lr}")
    print(f"{len(rows)} job(s) written to {out}")
    if args.validate:
        runner = Path(args.new_run_dir) / "runner" / "specialist_queue.py"
        result = subprocess.run([sys.executable, "-B", str(runner), "validate", "--run-dir",
                                 args.new_run_dir, "--jobs-dir", str(out)], check=False)
        return result.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
