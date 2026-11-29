#!/usr/bin/env bash
# Build and pin the CUDA binaries on the GPU box.
#
#   tools/gpu/build_gpu.sh --bin-dir RUN_DIR/bin-gpu [--features cuda] [--jobs N]
#
# Builds nim_distill_low_memory, expert_modules and checkpoint_diff in release with the given
# features (default `cuda`; `cuda,wgpu` also works), copies them into --bin-dir and writes
# --bin-dir/DONE.json: the git commit and state, the CUDA toolkit cudarc bound to, and every
# binary's sha256. Rerunning rebuilds incrementally and rewrites the pin.
#
# CUDA: cudarc picks the CUDA API version from `nvcc --version` at build time (falling back to the
# newest it knows when nvcc is absent, which can name functions an older driver lacks). Build with
# the toolkit on PATH, or set CUDARC_CUDA_VERSION (e.g. 12040 for 12.4) to the box's version. At
# run time the driver (libcuda.so) and NVRTC (libnvrtc.so) are loaded dynamically: the driver must
# support that CUDA version and libnvrtc must be on the loader path (LD_LIBRARY_PATH or ldconfig).
set -euo pipefail

if [[ -z "${NINA_INHIBITED:-}" ]] && command -v systemd-inhibit >/dev/null 2>&1; then
  export NINA_INHIBITED=1
  exec systemd-inhibit --what=idle:sleep --who=nina-gpu --why="GPU build" "$0" "$@"
fi

BIN_DIR="" FEATURES="cuda" JOBS="${CARGO_BUILD_JOBS:-$(nproc)}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --bin-dir) BIN_DIR="$2"; shift 2 ;;
    --features) FEATURES="$2"; shift 2 ;;
    --jobs) JOBS="$2"; shift 2 ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
done
[[ -n "$BIN_DIR" ]] || { echo "--bin-dir is required" >&2; exit 2; }
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
if command -v nvcc >/dev/null 2>&1; then
  nvcc --version | tail -2
elif [[ -z "${CUDARC_CUDA_VERSION:-}" ]]; then
  echo "warning: no nvcc and no CUDARC_CUDA_VERSION: cudarc binds the newest CUDA API it knows;" \
       "set CUDARC_CUDA_VERSION to the driver's CUDA version (nvidia-smi header), e.g. 12040" >&2
fi
export CARGO_INCREMENTAL=0
cargo build --release -j "$JOBS" --features "$FEATURES" \
  --example nim_distill_low_memory --example expert_modules --example checkpoint_diff
TARGET="${CARGO_TARGET_DIR:-$REPO/target}/release/examples"
mkdir -p "$BIN_DIR"
for name in nim_distill_low_memory expert_modules checkpoint_diff; do
  install -m 0755 "$TARGET/$name" "$BIN_DIR/$name.tmp"
  mv -f "$BIN_DIR/$name.tmp" "$BIN_DIR/$name"
done
python3 -B - "$BIN_DIR" "$REPO" "$FEATURES" <<'PY'
import hashlib, json, os, subprocess, sys, time
bin_dir, repo, features = sys.argv[1:4]
git = lambda *a: subprocess.run(["git", "-C", repo, *a], capture_output=True, text=True).stdout.strip()
nvcc = subprocess.run(["sh", "-c", "nvcc --version 2>/dev/null | tail -1"], capture_output=True,
                      text=True).stdout.strip()
doc = {"built_unix": int(time.time()), "features": features,
       "git_commit": git("rev-parse", "HEAD"), "git_branch": git("rev-parse", "--abbrev-ref", "HEAD"),
       "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
       "cudarc_cuda_version": os.environ.get("CUDARC_CUDA_VERSION") or nvcc or "fallback-latest",
       "sha256": {}}
for name in ("nim_distill_low_memory", "expert_modules", "checkpoint_diff"):
    doc["sha256"][name] = hashlib.sha256(open(os.path.join(bin_dir, name), "rb").read()).hexdigest()
tmp = os.path.join(bin_dir, "DONE.json.tmp")
json.dump(doc, open(tmp, "w"), indent=1)
os.replace(tmp, os.path.join(bin_dir, "DONE.json"))
print(json.dumps(doc, indent=1))
PY
