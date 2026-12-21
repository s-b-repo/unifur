#!/usr/bin/env bash
# GPU-box preflight for the NINA byte-NCM trainer: what the device is, whether the CUDA backend
# computes what the CPU backend computes, and how fast (and how much VRAM) each batch size is.
#
#   tools/gpu/gpu_preflight.sh --bin BIN_DIR --base-config CONFIG --base-pack PACK_DIR --out OUT_DIR \
#       [--device 0] [--batches "1 8 16 32 64"] [--probe-steps 200] [--parity-steps 30] [--force]
#       [--backend cuda|wgpu]
#
# BIN_DIR holds nim_distill_low_memory, checkpoint_diff and expert_modules built with
# `--features cuda` (tools/gpu/build_gpu.sh). PACK_DIR is the base pack (train.jsonl,
# validation.jsonl). `--backend wgpu --device integrated:0` runs the same checks on a WGPU adapter
# (without VRAM figures: nvidia-smi is NVIDIA-only). Writes OUT_DIR/preflight-report.json (and one JSON per phase, so a rerun skips
# the finished phases; --force reruns them). Exits non-zero when the parity bounds fail.
#
# Ported from the GPU-backend branch (local/gpu-backend-20261129). Prerequisite: BIN_DIR must
# hold a trainer whose `--backend wgpu|cuda` dispatch is wired (the generic `run_on` trainer)
# plus `checkpoint_diff`; until central lands that wiring the GPU arms refuse and only the
# ndarray reference arm runs. `--backend ndarray` is accepted for the reference arm alone.
#
# Phases:
#   1 device   nvidia-smi, the driver's CUDA version, nvcc, NVRTC/libcuda as the loader finds them.
#   2 parity   a tiny student, the same seed and rows: --backend ndarray vs --backend cuda for
#              --parity-steps all-group updates at batch 1 and at batch 8. Bounds: first-step loss
#              relative gap < 1e-5, every step's loss < 1e-3, final parameters within 1e-2 of each
#              tensor's RMS (checkpoint_diff --max-rel). The ndarray run is the reference.
#   3 speed    the real base config on the first 16384 rows of the base pack, --probe-steps updates at
#              each batch size: median step time after a 10-step warmup, rows/s, supervised
#              targets/s, and peak VRAM (nvidia-smi sampled every 200 ms) minus the idle level. An
#              out-of-memory batch size is recorded as failed, not fatal.
set -euo pipefail

if [[ -z "${NINA_INHIBITED:-}" ]] && command -v systemd-inhibit >/dev/null 2>&1; then
  export NINA_INHIBITED=1
  exec systemd-inhibit --what=idle:sleep --who=nina-gpu --why="GPU preflight" "$0" "$@"
fi

BIN="" CONFIG="" PACK="" OUT="" DEVICE=0 BATCHES="1 8 16 32 64" PROBE_STEPS=200 PARITY_STEPS=30
FORCE=0 BACKEND=cuda
while [[ $# -gt 0 ]]; do
  case "$1" in
    --bin) BIN="$2"; shift 2 ;;
    --base-config) CONFIG="$2"; shift 2 ;;
    --base-pack) PACK="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    --batches) BATCHES="$2"; shift 2 ;;
    --probe-steps) PROBE_STEPS="$2"; shift 2 ;;
    --parity-steps) PARITY_STEPS="$2"; shift 2 ;;
    --force) FORCE=1; shift ;;
    --backend) BACKEND="$2"; shift 2 ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
done
for v in BIN CONFIG PACK OUT; do
  [[ -n "${!v}" ]] || { echo "--${v,,} is required (see the header)" >&2; exit 2; }
done
TRAINER="$BIN/nim_distill_low_memory"
DIFF="$BIN/checkpoint_diff"
for f in "$TRAINER" "$DIFF" "$CONFIG" "$PACK/train.jsonl"; do
  [[ -e "$f" ]] || { echo "missing $f" >&2; exit 2; }
done
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
export RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-4}" MATMUL_NUM_THREADS="${MATMUL_NUM_THREADS:-4}"
log() { printf '%s %s\n' "$(date -u +%H:%M:%S)" "$*" | tee -a "$OUT/preflight.log" >&2; }
done_phase() { [[ $FORCE -eq 0 && -s "$OUT/$1.json" ]]; }

# ---------------------------------------------------------------- 1 device
if done_phase device; then log "device: done"; else
  log "device: querying"
  python3 -B - "$OUT/device.json" "$DEVICE" "$BIN" <<'PY'
import hashlib, json, os, subprocess, sys
out, device, bindir = sys.argv[1], sys.argv[2], sys.argv[3]
def run(*argv):
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=60)
        return {"rc": p.returncode, "out": p.stdout.strip(), "err": p.stderr.strip()[-2000:]}
    except (OSError, subprocess.TimeoutExpired) as e:
        return {"rc": None, "err": str(e)}
smi = run("nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,driver_version,"
          "compute_cap,pci.bus_id,uuid,power.limit,clocks.max.sm", "--format=csv,noheader,nounits")
header = run("nvidia-smi")
cuda = None
if header.get("out") and "CUDA Version:" in header["out"]:
    cuda = header["out"].split("CUDA Version:")[1].split()[0]
ld = run("sh", "-c", "ldconfig -p | grep -E 'libcuda\\.so|libnvrtc' || true")
sha = {}
for name in sorted(os.listdir(bindir)):
    path = os.path.join(bindir, name)
    if os.path.isfile(path):
        sha[name] = hashlib.sha256(open(path, "rb").read()).hexdigest()
doc = {"nvidia_smi": smi, "driver_cuda_version": cuda, "nvcc": run("nvcc", "--version"),
       "loader": ld, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
       "device": device, "binaries_sha256": sha, "uname": run("uname", "-a")["out"],
       "cpu": run("sh", "-c", "grep -m1 'model name' /proc/cpuinfo")["out"]}
json.dump(doc, open(out, "w"), indent=1)
print(json.dumps({"gpu": smi.get("out"), "driver_cuda": cuda}))
PY
fi

# ---------------------------------------------------------------- 2 parity
FIX="$OUT/fixture"
mkdir -p "$FIX"
python3 -B - "$FIX" <<'PY'
import json, sys, os
fix = sys.argv[1]
config = {"hidden_size": 64, "num_layers": 4, "num_heads": 4, "num_kv_heads": 2, "context": 64,
          "intermediate_size": 32, "cond_hidden_size": 16, "frequency_embedding_size": 16,
          "experts_per_box": 2, "geom_slots": 4, "geom_dim": 8, "geom_refine_steps": 2,
          "geom_cond_hidden": 16, "geom_frequency": 8, "ncm_concept_codes": 4}
json.dump(config, open(os.path.join(fix, "config.json"), "w"))
with open(os.path.join(fix, "traces.jsonl"), "w") as f:
    for k in range(32):
        prompt = f"Q{k}?\nA. a{k}\nB. b\nC. c\nD. d\nAnswer:\n"
        f.write(json.dumps({"id": f"q{k}", "prompt": prompt, "completion": "ABCD"[k % 4],
                            "source": "unit"}) + "\n")
PY
parity_arm() { # backend batch name
  local backend=$1 batch=$2 name=$3
  rm -rf "$FIX/$name"
  "$TRAINER" --config "$FIX/config.json" --traces "$FIX/traces.jsonl" --steps "$PARITY_STEPS" \
    --seed 7 --all-groups --sampler epoch-permutation --profile legacy --out "$FIX/$name" \
    --backend "$backend" $([[ $backend != ndarray ]] && echo --device "$DEVICE") \
    --batch-rows "$batch" > "$FIX/$name.jsonl"
}
if done_phase parity; then log "parity: done"; else
  status=0
  for batch in 1 8; do
    log "parity: batch $batch ndarray"
    parity_arm ndarray "$batch" "cpu-b$batch"
    log "parity: batch $batch $BACKEND"
    parity_arm "$BACKEND" "$batch" "gpu-b$batch"
    last=$(printf 'step-%08d/student.mpk' "$PARITY_STEPS")
    "$DIFF" --config "$FIX/config.json" --max-rel 1e-2 "$FIX/cpu-b$batch/$last" \
      "$FIX/gpu-b$batch/$last" > "$FIX/diff-b$batch.json" || status=1
  done
  python3 -B - "$FIX" "$OUT/parity.json" "$status" <<'PY'
import json, sys
fix, out, status = sys.argv[1], sys.argv[2], int(sys.argv[3])
def steps(path):
    return [l for l in map(json.loads, open(path)) if "step" in l]
report, ok = {}, status == 0
for batch in (1, 8):
    a, b = steps(f"{fix}/cpu-b{batch}.jsonl"), steps(f"{fix}/gpu-b{batch}.jsonl")
    rel = lambda k: max(abs(x[k] - y[k]) / max(abs(x[k]), 1e-12) for x, y in zip(a, b))
    first = abs(a[0]["completion_ce"] - b[0]["completion_ce"]) / abs(a[0]["completion_ce"])
    diff = json.load(open(f"{fix}/diff-b{batch}.json"))
    arm = {"steps": len(a), "first_step_loss_rel": first, "max_step_loss_rel": rel("completion_ce"),
           "max_step_grad_norm_rel": rel("gradient_norm"),
           "final_param_max_abs": diff["max_abs_diff"],
           "final_param_max_rel_to_tensor_rms": diff["max_diff_over_tensor_rms"],
           "worst_tensor": diff["worst_tensor"]}
    arm["pass"] = (len(a) == len(b) and first < 1e-5 and arm["max_step_loss_rel"] < 1e-3
                   and arm["final_param_max_rel_to_tensor_rms"] < 1e-2)
    ok = ok and arm["pass"]
    report[f"batch_{batch}"] = arm
report["pass"] = ok
report["bounds"] = {"first_step_loss_rel": 1e-5, "max_step_loss_rel": 1e-3,
                    "final_param_max_rel_to_tensor_rms": 1e-2}
json.dump(report, open(out, "w"), indent=1)
print(json.dumps(report))
PY
fi

# ---------------------------------------------------------------- 3 speed
SLICE="$OUT/probe-traces.jsonl"
[[ -s "$SLICE" ]] || head -n 16384 "$PACK/train.jsonl" > "$SLICE"
vram_used() {
  [[ $BACKEND == cuda ]] && nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits \
    -i "$DEVICE" 2>/dev/null | head -1
}
for batch in $BATCHES; do
  arm="$OUT/speed-b$batch"
  if [[ $FORCE -eq 0 && -s "$arm.json" ]]; then log "speed: batch $batch done"; continue; fi
  log "speed: batch $batch, $PROBE_STEPS updates"
  idle=$(vram_used || true)
  if [[ $BACKEND == cuda ]]; then
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$DEVICE" -lms 200 \
      > "$arm.vram" 2>/dev/null &
  else
    : > "$arm.vram"
    sleep 1 &
  fi
  sampler=$!
  start=$(date +%s.%N)
  rc=0
  "$TRAINER" --config "$CONFIG" --traces "$SLICE" --steps "$PROBE_STEPS" --seed 7 --all-groups \
    --sampler epoch-permutation --lr-schedule constant --telemetry --scan-prompt-secrets \
    --gate-version v2 --unverified-traces --backend "$BACKEND" --device "$DEVICE" --batch-rows "$batch" \
    > "$arm.jsonl" 2> "$arm.err" || rc=$?
  end=$(date +%s.%N)
  kill "$sampler" 2>/dev/null || true
  wait "$sampler" 2>/dev/null || true
  python3 -B - "$arm" "$batch" "$rc" "$idle" "$start" "$end" <<'PY'
import json, statistics, sys
arm, batch, rc, idle, start, end = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], \
    float(sys.argv[5]), float(sys.argv[6])
lines = []
for raw in open(arm + ".jsonl"):
    try:
        lines.append(json.loads(raw))
    except ValueError:
        pass
steps = [l for l in lines if "step" in l and "step_secs" in l]
vram = [int(x) for x in open(arm + ".vram").read().split() if x.strip().isdigit()]
err = open(arm + ".err").read()
timed = [l["step_secs"] for l in steps[10:]] or [l["step_secs"] for l in steps]
median = statistics.median(timed) if timed else None
targets = [l.get("supervised_targets", l.get("sequence_bytes_and_markers", 0)) for l in steps[10:]]
doc = {"batch_rows": batch, "exit_code": rc, "updates": len(steps), "wall_secs": end - start,
       "median_step_secs": median,
       "rows_per_sec": batch / median if median else None,
       "supervised_targets_per_sec": (statistics.mean(targets) / median) if median and targets else None,
       "vram_peak_mib": max(vram) if vram else None,
       "vram_idle_mib": int(idle) if idle.isdigit() else None,
       "out_of_memory": "out of memory" in err.lower() or "OUT_OF_MEMORY" in err,
       "last_ce": steps[-1]["completion_ce"] if steps else None,
       "stderr_tail": err[-1500:] if rc else ""}
if doc["vram_peak_mib"] is not None and doc["vram_idle_mib"] is not None:
    doc["vram_run_mib"] = doc["vram_peak_mib"] - doc["vram_idle_mib"]
json.dump(doc, open(arm + ".json", "w"), indent=1)
print(json.dumps({k: doc[k] for k in ("batch_rows", "exit_code", "median_step_secs", "rows_per_sec",
                                     "vram_peak_mib", "out_of_memory")}))
PY
done

# ---------------------------------------------------------------- report
python3 -B - "$OUT" "$BATCHES" <<'PY'
import json, os, sys, time
out, batches = sys.argv[1], sys.argv[2].split()
load = lambda name: json.load(open(os.path.join(out, name))) if os.path.exists(os.path.join(out, name)) else None
report = {"schema": "nina-gpu-preflight/1", "written_unix": int(time.time()),
          "device": load("device.json"), "parity": load("parity.json"),
          "speed": [load(f"speed-b{b}.json") for b in batches]}
ok = [s for s in report["speed"] if s and s["exit_code"] == 0]
if ok:
    best = max(ok, key=lambda s: s["rows_per_sec"] or 0)
    report["fastest_batch_rows"] = best["batch_rows"]
json.dump(report, open(os.path.join(out, "preflight-report.json"), "w"), indent=1)
print(f"report: {os.path.join(out, 'preflight-report.json')}")
for s in report["speed"]:
    if s:
        print(f"  batch {s['batch_rows']:>3}: rc {s['exit_code']} median {s['median_step_secs']} s/update, "
              f"{s['rows_per_sec']} rows/s, VRAM peak {s['vram_peak_mib']} MiB")
parity = report["parity"] or {}
print(f"  parity pass: {parity.get('pass')}")
sys.exit(0 if parity.get("pass") else 1)
PY
