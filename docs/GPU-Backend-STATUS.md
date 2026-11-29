# GPU backend: status (2026-11-29)

This is branch `local/gpu-backend-20261129` (clone `/home/kali/nina-gpu/unifur`). It is rebased
onto `local/base-stability-20261129` at 7478644, and its tip commit is "WIP: GPU backend — gates
pending". The laptop lost AC power, so the post-rebase gates were not run. This page lists what is
done, what passed and when, what is unverified, and the exact commands to finish on the NVIDIA
machine. The user guide is [GPU-Training.md](GPU-Training.md).

## Done

- **Backend-generic trainer** (`examples/nim_distill_low_memory.rs`, with
  `examples/nim_distill_low_memory/compute.rs`):
  - `--backend ndarray|wgpu|cuda` and `--device`, behind the existing `wgpu` and `cuda` Cargo
    features. `run` dispatches to a generic `run_on::<Training>`.
  - A GPU run builds the model on ndarray from the seed and module-store loads, then transfers it
    by record, so it starts from the CPU's weights.
  - `extras.host` records `backend` (and `device` on a GPU: name, VRAM, driver, compute capability
    from `nvidia-smi`, or the WGPU adapter info). The run record carries
    `resources.compute`.
  - A host change is refused on another backend or GPU model unless `--allow-host-change`.
  - On a GPU, the Adafactor step scale is computed on the device. Update statistics, including
    `--tensor-telemetry` moments, and the gradient norm are read once per update.
  - The CPU path keeps the historical arithmetic.
- **Batching** (`--batch-rows N`, default 1):
  - Sampler slots run `step*N .. step*N+N-1`, so the epoch order is consumed in groups of N.
  - Rows are right-padded with `<pad>`.
  - The loss is the mean over rows of each row's batch-1 objective (CE, plus MoSME balance and z
    computed per row over its real tokens). The library side is
    `GeometricStudent::specialist_step_rows`, `LanguageModel::forward_span_states_rows`,
    `LayerCarry.token_rows` and `HierarchicalGates::balance_loss_rows`.
  - The held-out metric is scored row by row, independent of N.
  - `batch_rows` is recorded in the recipe and in `extras.sampler` when above 1.
- **Certificates** (`src/batchrows.rs`, group `student`, six certificates in `dblocks verify`):
  - row CE inside the batch;
  - the padding's content is absent from the loss (exact) and changes gradients only at rounding;
  - loss and gradient equal the row mean, with controls;
  - one row equals the batch-1 step.
- **Rebased onto the stability branch.** The divergence guard, router freezing and
  tensor telemetry run on every backend:
  - guard statistics come from the same quantities;
  - a rollback reloads weights and optimizer moments onto the run's device and rebuilds the
    device-update optimizer;
  - pending GPU statistics are drained on a rollback.
- **Q08 disk guard:**
  - Flags: `--disk-guard [bool]` and `--disk-guard-reserve-mib` (default 1024).
  - Check: before each checkpoint write, the `--out` filesystem (`libc::statvfs`) must have
    3 × the last checkpoint's size + 1 GiB free.
  - Below that: it prints `{"disk_guard": ...}` and then `{"paused_until_unix": now+1800}`, and
    exits 75. The run record says `interrupted`, and nothing is staged.
  - Recorded in the recipe; absent means off. It is a q1 default, and a resume keeps the recorded
    rule.
  - `libc` is now a direct dependency. It was already in Cargo.lock; the lock entry was edited
    by hand.
- **`expert_modules bpb --backend wgpu|cuda --device`.**
- **`examples/checkpoint_diff.rs`**: per-tensor gaps between two checkpoints, plus parameter
  digests.
- **GPU-box kit** (`tools/gpu/`): `build_gpu.sh`, `gpu_preflight.sh` (`--backend cuda|wgpu`),
  `lr_sweep.sh` (guard on), `bundle_data.py`, `relocate_jobs.py`, `fetch_results.sh`,
  `ndarray_identity_check.sh`. Guide: `docs/GPU-Training.md`.
- **Tests added:**
  - trainer: batch sampling and resume, held-out metric independent of N, backend flags,
    disk guard, and (`#[ignore]`, `--features wgpu`) the WGPU parity and WGPU guard drill;
  - library: the batchrows certificate test and the statvfs test.

## What passed, and when (UTC, 2026-11-29, laptop i5-1235U, ndarray)

All of these ran on code from before the rebase, except where marked.

| When | What | Result |
|---|---|---|
| 13:40 | `cargo clippy --all-targets -- -D warnings` (default features, before the rebase) | clean |
| 15:15 | `cargo test --lib batchrows` (certificates) | pass; residuals below |
| 15:08-15:15 | `cargo test --example nim_distill_low_memory --example expert_modules` (before the rebase) | 26/26 and 3/3. One digest assertion failed after the source digest started covering `compute.rs`; it was fixed and the test passed on rerun. |
| 15:25 | `cargo clippy --all-targets -- -D warnings` after the rebase, before Q08, the drill test and the disk test | clean |
| 15:42 | `./audit-bad-patterns.sh --strict` (includes Q08) | STRICT: clean |
| (no cargo) | `tools/gpu/relocate_jobs.py` on the real 48 jobs, then `specialist_queue.py validate` | 48 valid, 0 problems; idempotent |
| (no cargo) | `tools/gpu/bundle_data.py` create / verify / extract / check on one pack | pass |

Certificate residuals, measured before the rebase:

| Certificate | Residual | Tolerance | Control |
|---|---|---|---|
| row CE | 8.6e-8 | 1e-5 | |
| padding absent from the loss | 0 | 0 | 5.6e-3 |
| padding absent from the gradient | 3e-6 | 1e-3 | 0.68 |
| loss equals the row mean | 0 | 1e-5 | 2.4e-3 |
| gradient equals the row mean | 8.2e-5 | 1e-3 | 0.27 |
| one row equals the batch-1 step | 0 | 1e-6 | |

The gradient residuals come from NdArray's approximate SIMD reciprocal: 1.5·2^-12 relative per
element, and which elements take it depends on buffer alignment.

## Unverified

- Clippy and tests on the final tree. That covers the Q08 code, the WGPU guard drill test, the
  disk guard test, the device-side moment statistics, the rebased step loop under the guard, and
  the stability branch's own tests with the generic trainer.
- The ndarray bit-identity proof. It needs a reference binary at d1a6316 built on the same
  machine.
- WGPU parity and the WGPU guard drill (the `#[ignore]` tests); none of the WGPU speed numbers
  were taken.
- `--features cuda`, and `--features wgpu`: neither compiled nor clippy-checked. The CUDA
  preflight, parity and speed probe have never run.
- `make doc` (all features), `dblocks verify` (release), `dblocks cheat scan`, lib tests in full,
  integration tests.
- Whether `cargo build` rewrites Cargo.lock's hand-edited `libc` line. It should not.
- AGENTS.md's test and certificate counts are not updated. Expected: +2 library tests, +4
  default example tests (+2 behind `wgpu`), +6 certificates.

## Finish the gates on the NVIDIA machine

```bash
cd unifur && git checkout local/gpu-backend-20261129
export CARGO_INCREMENTAL=0
# CUDA: build with nvcc on PATH (cudarc reads `nvcc --version`), or set e.g. CUDARC_CUDA_VERSION=12040
cargo fmt --all -- --check
cargo clippy --all-targets -- -D warnings
cargo clippy --all-targets --features wgpu -- -D warnings
cargo clippy --all-targets --features cuda -- -D warnings
cargo test --lib -- --test-threads=1
cargo test --example nim_distill_low_memory --example expert_modules -- --test-threads=1
cargo test --bins --test '*' -- --test-threads=1
./audit-bad-patterns.sh --strict
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features
cargo run --release --bin dblocks -- verify          # expect the 6 `student` certificates to pass
cargo run --release --bin dblocks -- cheat scan --root .

# WGPU (Vulkan on the NVIDIA card): parity and the guard drill, numbers on stdout
NIM_WGPU_DEVICE=discrete:0 cargo test --release --features wgpu --example nim_distill_low_memory \
    -- --ignored --test-threads=1 --nocapture test_wgpu

# ndarray bit identity: a reference built from d1a6316 on this machine against this branch
git worktree add ../unifur-ref d1a6316
(cd ../unifur-ref && cargo build --release --example nim_distill_low_memory)
cargo build --release --example nim_distill_low_memory --example checkpoint_diff
head -n 64 <packs>/code-packs/base/train.jsonl > /tmp/base-slice.jsonl
tools/gpu/ndarray_identity_check.sh --ref ../unifur-ref/target/release/examples/nim_distill_low_memory \
    --new target/release/examples/nim_distill_low_memory --config <run>/pretrain/base-config.json \
    --traces /tmp/base-slice.jsonl --out /tmp/identity --steps 6 --threads 4 -- --profile legacy \
    --all-groups --sampler epoch-permutation --lr-schedule wsd --wsd-decay-fraction 0.2 \
    --wsd-floor 0.1 --telemetry --scan-prompt-secrets --gate-version v2
#   prints {"identical": true, ...}. Under legacy, the stability branch's q1-only
#   changes stay off, so the whole branch must match d1a6316 bit for bit.

# CUDA: build, pin, then parity (must pass) and speed/VRAM per batch size
tools/gpu/build_gpu.sh --bin-dir <run>/bin-gpu
tools/gpu/gpu_preflight.sh --bin <run>/bin-gpu --base-config <run>/pretrain/base-config.json \
    --base-pack <packs>/code-packs/base --out <run>/../preflight
```

Then update AGENTS.md's counts with the numbers these runs print, and squash the WIP commits
into logical ones:

1. library batching and certificates;
2. Q08 libc, `disk_available_bytes` and the defaults;
3. the trainer;
4. `expert_modules bpb`;
5. the kit and docs.

## GPU-box first run

[GPU-Training.md](GPU-Training.md) gives these steps in full, with exact commands; run them in
this order:

1. On the laptop: `tools/gpu/bundle_data.py create` (base pack, the 23 v3 coding packs, the run
   skeleton), then rsync the tar and manifest to the box.
2. On the box: `bundle_data.py verify`, then `extract --dest /data/nina`.
3. `tools/gpu/build_gpu.sh --bin-dir /data/nina/run/bin-gpu`.
4. `tools/gpu/gpu_preflight.sh`: the parity must pass. Pick the largest N whose VRAM peak is about
   2 GB under the card's memory.
5. `tools/gpu/lr_sweep.sh`: a paired grid over N in {8, 32, 64} with the guard on. The starting
   lrs are 0.01, 0.02 and 0.03.
6. `mv run/jobs run/jobs-cpu`, then `tools/gpu/relocate_jobs.py ... --batch-rows N --lr-base X
   --lr-expert Y --gpu-eval --validate`.
7. Run `systemd-inhibit ... specialist_queue.py run --run-dir /data/nina/run --max-heavy 1
   --mount-command`.
8. Copy the results back with `tools/gpu/fetch_results.sh`.

## Open risks

- **CUDA determinism.** The binary is built without autotune and fusion, so kernel choice is fixed,
  but bit-reproducibility is not certified. The WGPU drill test reports
  `wgpu_reproduced_itself_bit_for_bit`; check the same on CUDA.
- **cudarc's CUDA version.** Without nvcc it binds the newest API it knows (13.x); set
  `CUDARC_CUDA_VERSION` if the driver is older.
- **lr at N > 1.** The relative Adafactor step caps each update at lr × RMS(θ), so square-root
  scaling is bounded by stability. 0.01, 0.02 and 0.03 for N = 8, 32 and 64 are untested
  starting points.
- **VRAM per N.** It is estimated at 0.15-0.3 GB per 1,024-byte row and not measured. A 12 GB card
  likely tops out near N = 32.
- **Sync overhead.** At N = 1, the loss and the geometric diagnostics still read from the device
  every update.
