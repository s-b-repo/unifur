#!/usr/bin/env bash
# Prove a new trainer build computes, on the ndarray backend, exactly what a reference build does.
#
#   tools/gpu/ndarray_identity_check.sh --ref REF_TRAINER --new NEW_TRAINER --config CONFIG \
#       --traces TRACES --out OUT_DIR [--steps 6] [--threads 4] [-- EXTRA TRAINER FLAGS]
#
# 1. The reference trains --steps updates from the seed, checkpointing every update, with a run
#    record (run.json holds each checkpoint's parameter_sha256: the weights' digest, independent of
#    the parameter ids a file embeds).
# 2. Both builds resume the reference's checkpoint at step --steps/2 and train to --steps.
# 3. The new build also trains from the seed to --steps.
# Every checkpoint's parameter_sha256 and every step line's loss and gradient norm must agree
# across the three; prints a JSON verdict and exits 1 on any difference. Same machine, same thread
# count (RAYON_NUM_THREADS=--threads), as bit-identity requires.
set -euo pipefail
REF="" NEW="" CONFIG="" TRACES="" OUT="" STEPS=6 THREADS=4 EXTRA=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --ref) REF="$2"; shift 2 ;;
    --new) NEW="$2"; shift 2 ;;
    --config) CONFIG="$2"; shift 2 ;;
    --traces) TRACES="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --steps) STEPS="$2"; shift 2 ;;
    --threads) THREADS="$2"; shift 2 ;;
    --) shift; EXTRA=("$@"); break ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
done
for v in REF NEW CONFIG TRACES OUT; do
  [[ -n "${!v}" ]] || { echo "--${v,,} is required" >&2; exit 2; }
done
export RAYON_NUM_THREADS=$THREADS MATMUL_NUM_THREADS=$THREADS
rm -rf "$OUT"
mkdir -p "$OUT"
half=$(( STEPS / 2 ))
arm() { # binary name [extra...]
  local bin=$1 name=$2
  shift 2
  "$bin" --config "$CONFIG" --traces "$TRACES" --steps "$STEPS" --seed 7 --out "$OUT/$name" \
    --checkpoint-every 1 --run-dir "$OUT/$name-run" "${EXTRA[@]}" "$@" > "$OUT/$name.jsonl"
}
arm "$REF" ref
mid=$(printf '%s/ref/step-%08d/student.mpk' "$OUT" "$half")
arm "$REF" ref-resumed --resume "$mid"
arm "$NEW" new-resumed --resume "$mid"
arm "$NEW" new
python3 -B - "$OUT" "$STEPS" "$half" <<'PY'
import json, sys
out, steps, half = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
def digests(name):
    run = json.load(open(f"{out}/{name}-run/run.json"))
    return {c["step"]: c["parameter_sha256"] for c in run["checkpoints"]}
def lines(name):
    keep = ("step", "group", "completion_ce", "gradient_norm", "sequence_bytes_and_markers")
    return [{k: l.get(k) for k in keep} for l in map(json.loads, open(f"{out}/{name}.jsonl"))
            if "step" in l]
ref, new = digests("ref"), digests("new")
ref_res, new_res = digests("ref-resumed"), digests("new-resumed")
checks = {
    "fresh_runs_same_weights_every_step": ref == new,
    "fresh_runs_same_step_lines": lines("ref") == lines("new"),
    "resumes_same_weights": ref_res == new_res,
    "resumes_same_step_lines": lines("ref-resumed") == lines("new-resumed"),
    "resume_matches_uninterrupted": all(ref_res[s] == ref[s] for s in ref_res),
}
verdict = {"identical": all(checks.values()), "checks": checks, "steps": steps,
           "resumed_from": half, "parameter_sha256_final": ref.get(steps),
           "new_parameter_sha256_final": new.get(steps),
           "resumed_parameter_sha256_final": new_res.get(steps)}
print(json.dumps(verdict, indent=1))
sys.exit(0 if verdict["identical"] else 1)
PY
