#!/usr/bin/env bash
# Paired learning-rate x batch-size sweep for the base model on the GPU box.
#
#   tools/gpu/lr_sweep.sh --bin BIN_DIR --base-config CONFIG --base-pack PACK_DIR --out OUT_DIR \
#       [--backend cuda] [--device 0] [--rows 32768] \
#       [--grid "8:0.005,0.01,0.02 32:0.01,0.02,0.04 64:0.015,0.03,0.06"] \
#       [--heldout-rows 256] [--windows 4] [--guard "FLAGS"]
#
# Ported from the GPU-backend branch (local/gpu-backend-20261129). `--backend ndarray` runs
# the same paired sweep on the CPU backend today; a GPU backend needs the trainer's generic
# `run_on` dispatch wired (see gpu_preflight.sh).
#
# Every arm trains the real base config from the same seed on the same rows: a batch of N reads the
# sampler's slots in the batch-1 order, N per update, so for a fixed --rows budget every arm sees the
# same rows in the same order and differs only in N and lr (paired). Each arm runs --rows / N
# updates under a constant lr, scores held-out bits per byte (--heldout-rows rows of the base
# validation split, row by row, identical for every N) --windows times, and never stops early.
#
# The divergence guard is ON: --guard holds the trainer flags that enable it (default below; the
# guard rolls back with lr x 0.5 and exits 86 after repeated rollbacks). An arm that exits 86 is a
# result ("diverged at this lr"), not a sweep failure.
#
# Resumable: an arm with a DONE marker is skipped; an interrupted arm resumes from its newest
# checkpoint. Writes OUT/sweep.json and prints a table: final and best held-out bpb, updates, median
# update time, rows/s, guard rollbacks, exit code.
set -euo pipefail

if [[ -z "${NINA_INHIBITED:-}" ]] && command -v systemd-inhibit >/dev/null 2>&1; then
  export NINA_INHIBITED=1
  exec systemd-inhibit --what=idle:sleep --who=nina-gpu --why="lr sweep" "$0" "$@"
fi

BIN="" CONFIG="" PACK="" OUT="" DEVICE=0 ROWS=32768 HELDOUT_ROWS=256 WINDOWS=4 BACKEND=cuda
GRID="8:0.005,0.01,0.02 32:0.01,0.02,0.04 64:0.015,0.03,0.06"
# The divergence guard's trainer flags (local/base-stability-20261129). Override with --guard.
GUARD="${NINA_GUARD_FLAGS:---divergence-guard}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --bin) BIN="$2"; shift 2 ;;
    --base-config) CONFIG="$2"; shift 2 ;;
    --base-pack) PACK="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --backend) BACKEND="$2"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    --rows) ROWS="$2"; shift 2 ;;
    --grid) GRID="$2"; shift 2 ;;
    --heldout-rows) HELDOUT_ROWS="$2"; shift 2 ;;
    --windows) WINDOWS="$2"; shift 2 ;;
    --guard) GUARD="$2"; shift 2 ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
done
for v in BIN CONFIG PACK OUT; do
  [[ -n "${!v}" ]] || { echo "--${v,,} is required (see the header)" >&2; exit 2; }
done
TRAINER="$BIN/nim_distill_low_memory"
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
export RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-4}" MATMUL_NUM_THREADS="${MATMUL_NUM_THREADS:-4}"
log() { printf '%s %s\n' "$(date -u +%H:%M:%S)" "$*" | tee -a "$OUT/sweep.log" >&2; }

for cell in $GRID; do
  batch="${cell%%:*}"
  lrs="${cell#*:}"
  steps=$(( (ROWS + batch - 1) / batch ))
  window=$(( steps / WINDOWS ))
  (( window >= 1 )) || window=1
  for lr in ${lrs//,/ }; do
    arm="$OUT/b${batch}-lr${lr}"
    mkdir -p "$arm"
    if [[ -s "$arm/DONE.json" ]]; then log "arm b$batch lr $lr: done"; continue; fi
    latest=$(ls -d "$arm"/out/step-* 2>/dev/null | sort | tail -1 || true)
    resume=()
    [[ -n "$latest" ]] && resume=(--resume "$latest/student.mpk")
    log "arm b$batch lr $lr: $steps updates, window $window ${latest:+(resuming $latest)}"
    rc=0
    # shellcheck disable=SC2086
    "$TRAINER" --config "$CONFIG" --traces "$PACK/train.jsonl" --steps "$steps" --seed 7 \
      --all-groups --sampler epoch-permutation --lr-schedule constant --lr "$lr" \
      --heldout-traces "$PACK/validation.jsonl" --heldout-rows "$HELDOUT_ROWS" \
      --heldout-bits-per-byte --early-stop-window "$window" --early-stop-patience 1000000 \
      --out "$arm/out" --checkpoint-every "$window" --keep-checkpoints 2 --run-dir "$arm/run" \
      --done-marker "$arm/DONE.json" --telemetry --scan-prompt-secrets --gate-version v2 \
      --backend "$BACKEND" $([[ $BACKEND != ndarray ]] && echo --device "$DEVICE") \
      --batch-rows "$batch" $GUARD "${resume[@]}" \
      >> "$arm/stdout.jsonl" 2>> "$arm/stderr.log" || rc=$?
    echo "$rc" > "$arm/exit_code"
    if [[ $rc -ne 0 && $rc -ne 86 ]]; then log "arm b$batch lr $lr: exit $rc (see $arm/stderr.log)"; fi
    if [[ $rc -eq 86 ]]; then
      log "arm b$batch lr $lr: the divergence guard stopped it (exit 86)"
      echo "{\"diverged\": true, \"exit_code\": 86}" > "$arm/DONE.json"
    fi
  done
done

python3 -B - "$OUT" <<'PY'
import glob, json, os, statistics, sys
out = sys.argv[1]
arms = []
for arm in sorted(glob.glob(os.path.join(out, "b*-lr*"))):
    name = os.path.basename(arm)
    batch, lr = name[1:].split("-lr")
    lines = []
    if os.path.exists(os.path.join(arm, "stdout.jsonl")):
        for raw in open(os.path.join(arm, "stdout.jsonl")):
            try:
                lines.append(json.loads(raw))
            except ValueError:
                pass
    steps = [l for l in lines if "step" in l and "completion_ce" in l]
    scores = [l["early_stop"]["value"] for l in lines
              if isinstance(l.get("early_stop"), dict) and l["early_stop"].get("value") is not None]
    secs = [l["step_secs"] for l in steps[10:] if "step_secs" in l]
    guard = sum(1 for l in lines if any(k in l for k in ("divergence", "rollback", "divergence_guard")))
    rc = open(os.path.join(arm, "exit_code")).read().strip() if os.path.exists(
        os.path.join(arm, "exit_code")) else None
    median = statistics.median(secs) if secs else None
    arms.append({"batch_rows": int(batch), "lr": float(lr), "updates": len(steps),
                 "final_bpb": scores[-1] if scores else None, "best_bpb": min(scores) if scores else None,
                 "scores": scores, "median_update_secs": median,
                 "rows_per_sec": int(batch) / median if median else None,
                 "guard_events": guard, "exit_code": rc})
json.dump({"schema": "nina-lr-sweep/1", "arms": arms}, open(os.path.join(out, "sweep.json"), "w"),
          indent=1)
print(f"{'N':>4} {'lr':>8} {'updates':>8} {'final bpb':>10} {'best bpb':>10} {'s/update':>9} "
      f"{'rows/s':>8} {'guard':>6} {'exit':>5}")
for a in sorted(arms, key=lambda a: (a["batch_rows"], a["lr"])):
    f = lambda v, fmt: format(v, fmt) if isinstance(v, (int, float)) else "-"
    print(f"{a['batch_rows']:>4} {a['lr']:>8g} {a['updates']:>8} {f(a['final_bpb'], '10.4f')} "
          f"{f(a['best_bpb'], '10.4f')} {f(a['median_update_secs'], '9.3f')} {f(a['rows_per_sec'], '8.1f')} "
          f"{a['guard_events']:>6} {a['exit_code'] or '-':>5}")
PY
