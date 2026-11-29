#!/usr/bin/env bash
# Copy a GPU run's results back to the laptop, verified.
#
#   tools/gpu/fetch_results.sh --from USER@GPU_BOX:/data/nina/run --to LOCAL_DIR [--with-checkpoints]
#
# Pulls (rsync, resumable with --partial) what the laptop needs and nothing else:
#   modules/store/            the module store: config.json, base/, experts/, manifest.json
#   pretrain/base/{DONE.json,out/best.json,run/}    the base's done marker, pinned best, run record
#   modules/train/*/*/{DONE.json,out/best.json,run/} each expert's marker, best and run record
#   pretrain/eval/            the bpb reports
#   jobs/ queue/ logs/ bin-gpu/DONE.json            the job files, queue state, logs and binary pin
# and with --with-checkpoints the checkpoints best.json pins (not every step).
#
# Then writes LOCAL_DIR/FETCHED.json with every pulled file's sha256, and, when the remote has run
# tools/gpu/fetch_results.sh --manifest-only on its side (REMOTE/RESULTS.sha256), checks them all.
#
#   # on the GPU box, before fetching (optional, makes the copy verifiable end to end)
#   tools/gpu/fetch_results.sh --manifest-only --run-dir /data/nina/run
set -euo pipefail

FROM="" TO="" CHECKPOINTS=0 MANIFEST_ONLY=0 RUN_DIR=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --from) FROM="$2"; shift 2 ;;
    --to) TO="$2"; shift 2 ;;
    --with-checkpoints) CHECKPOINTS=1; shift ;;
    --manifest-only) MANIFEST_ONLY=1; shift ;;
    --run-dir) RUN_DIR="$2"; shift 2 ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
done

INCLUDES=(
  --include='modules/' --include='modules/store/***'
  --include='modules/train/' --include='modules/train/*/' --include='modules/train/*/*/'
  --include='modules/train/*/*/DONE.json' --include='modules/train/*/*/run/***'
  --include='modules/train/*/*/out/' --include='modules/train/*/*/out/best.json'
  --include='pretrain/' --include='pretrain/base/' --include='pretrain/base/DONE.json'
  --include='pretrain/base/run/***' --include='pretrain/base/out/' --include='pretrain/base/out/best.json'
  --include='pretrain/eval/***' --include='jobs/***' --include='queue/***' --include='logs/***'
  --include='bin-gpu/' --include='bin-gpu/DONE.json'
  --exclude='*'
)

if [[ $MANIFEST_ONLY -eq 1 ]]; then
  [[ -n "$RUN_DIR" ]] || { echo "--manifest-only needs --run-dir" >&2; exit 2; }
  cd "$RUN_DIR"
  rsync -a --dry-run --out-format='%n' "${INCLUDES[@]}" ./ /nonexistent-target 2>/dev/null \
    | grep -v '/$' | sort | xargs -r -d '\n' sha256sum > RESULTS.sha256.tmp
  mv RESULTS.sha256.tmp RESULTS.sha256
  echo "wrote $RUN_DIR/RESULTS.sha256 ($(wc -l < RESULTS.sha256) files)"
  exit 0
fi

[[ -n "$FROM" && -n "$TO" ]] || { echo "--from and --to are required" >&2; exit 2; }
mkdir -p "$TO"
rsync -a --partial --info=progress2 "${INCLUDES[@]}" "$FROM/" "$TO/"
rsync -a --partial "$FROM/RESULTS.sha256" "$TO/" 2>/dev/null || true
if [[ $CHECKPOINTS -eq 1 ]]; then
  # The checkpoints each best.json pins (their whole step directory).
  find "$TO" -name best.json -path '*/out/*' | while read -r best; do
    ckpt=$(python3 -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["checkpoint"])' "$best")
    step_dir=$(dirname "$ckpt")
    rel=${step_dir#"${FROM#*:}/"}
    rsync -a --partial "$FROM/$rel/" "$TO/$rel/"
  done
fi
cd "$TO"
find . -type f ! -name FETCHED.json ! -name RESULTS.sha256 -print0 | sort -z \
  | xargs -0 -r sha256sum > FETCHED.sha256
if [[ -s RESULTS.sha256 ]]; then
  sha256sum --quiet -c RESULTS.sha256 && echo "verified against the GPU box's RESULTS.sha256"
fi
python3 -B - "$TO" "$FROM" <<'PY'
import json, sys, time
to, src = sys.argv[1], sys.argv[2]
files = [line.split(None, 1) for line in open(f"{to}/FETCHED.sha256") if line.strip()]
json.dump({"fetched_unix": int(time.time()), "from": src,
           "files": {name.strip(): digest for digest, name in files}},
          open(f"{to}/FETCHED.json", "w"), indent=1)
print(f"{len(files)} files in {to} (FETCHED.json)")
PY
