# GPU training for the low-memory trainer

The NINA byte-NCM base and its coding experts train with `examples/nim_distill_low_memory.rs`.
This page covers training them on one NVIDIA GPU: the target is an RTX 3090 (24 GB), and every
default here also fits a 12 GB card such as an RTX 3060. It explains what the backend and batch
flags change and what they leave alone. It then walks through the GPU-box kit in `tools/gpu/`:
building, moving the data, the preflight, the lr sweep, rewriting the jobs and copying the results
back.

## What changes and what does not

| Flag | Default | Effect |
|---|---|---|
| `--backend ndarray\|wgpu\|cuda` | `ndarray` | The compute backend. `wgpu` and `cuda` need a binary built with `--features wgpu` / `--features cuda`. Without the feature, the trainer refuses with the rebuild command. |
| `--device` | `discrete:0` (wgpu), `0` (cuda) | The GPU: `discrete:N` / `integrated:N` for WGPU (no fallback to another adapter class), or the CUDA ordinal. `ndarray` takes none. |
| `--batch-rows N` | `1` | Rows per update (see [Batching](#batching)). Saved in the recipe when above 1. |

- **The CPU path is unchanged, bit for bit.** With `--backend ndarray --batch-rows 1` (the
  defaults), a run computes the same weights as the binary before these flags, at every step and
  across a resume. `tools/gpu/ndarray_identity_check.sh` checks this against a pinned reference
  binary by comparing `parameter_sha256` per checkpoint and the step lines. Its recipes, run ids
  and checkpoint extras are the historical ones.
- **A GPU run starts from the CPU's weights.** A new run on `wgpu` or `cuda` builds the model on the
  ndarray backend from the same seed and module-store loads, forces every parameter and moves the
  record to the GPU. So the GPU run starts from exactly the weights the CPU run would.
- **Records name the device.** Every checkpoint's `extras.host` records `backend`: `ndarray-cpu`,
  `wgpu-<api>` or `cuda`. On a GPU it also records `device`: the name, memory, driver, PCI id and
  compute capability (from `nvidia-smi`). The run record carries the same in `resources.compute`.
- **Resume rules.** A resume on another backend or another GPU model is a class change, refused
  without `--allow-host-change`, as a CPU-model change is. A resume with another `--batch-rows` is
  another recipe and is refused. To continue a CPU checkpoint at another batch size, warm-start
  it with `--init-weights`, which starts a fresh optimizer and sampler.
- **The held-out metric does not depend on N.** Bits per byte, or CE, are scored row by row on the
  inner backend whatever `--batch-rows` is. The same weights therefore give the same number at
  every batch size; a test checks this. It still differs from the CPU's number at float rounding.
- **`expert_modules bpb` scores on a GPU** with `--backend wgpu|cuda --device ...`. Export, import
  and the screens stay on the CPU.

## Batching

`--batch-rows N` turns each update into one pass over N rows:

- **Sampling.** Update `step` trains on the rows the sampler draws for slots `step*N .. step*N+N-1`.
  Each slot is drawn exactly as a batch-1 step of that index would be. With
  `--sampler epoch-permutation`, the epoch order is therefore consumed N rows at a time, and a
  batch-N run sees the batch-1 run's rows in the same order. `extras.sampler` records
  `batch_rows` and the slot rule (`slot(step,j)=step*batch_rows+j`).
- **Padding.** Each row is cut at its last supervised position, which is the batch-1 step's input,
  and the batch is right-padded with `<pad>` to the longest row. The completion mask is zero on
  the padding. The trunk, the geometric stream and the MoSME experts are causal or per token,
  so no real position reads a pad.
- **Loss.** The loss is the mean over the rows of each row's batch-1 objective. That objective is
  three terms:
  - the completion CE over the row's supervised targets: the completion bytes and the closing
    `<eos>`, never a `<pad>` target;
  - the MoSME balance term at 0.01;
  - the router z term.

  Both routing terms are computed per row over its real tokens
  (`GeometricStudent::specialist_step_rows`, `HierarchicalGates::balance_loss_rows`). Padding
  therefore contributes nothing, and a long row weighs no more than a short one, exactly as in
  batch 1.
- **Equivalence.** The gradient of the batch-N loss is the mean of the N rows' batch-1 gradients:
  a batch-N update is N accumulated batch-1 gradients, averaged, followed by one Adafactor step.
  `dblocks verify` certifies this on a six-box student with live routing terms (group `student`).
  It checks six claims. All but the exact one have residuals from f32 summation order only:
  - each row's CE inside a padded batch equals its CE alone;
  - filling the padding with other tokens changes no bit of the loss (exact) and the gradients
    only to f32 rounding;
  - the batch loss equals the mean of the batch-1 losses, with a control that the token-weighted
    padded objective does not;
  - the batch gradient equals the mean of the per-row gradients;
  - one unpadded row equals the batch-1 step.

  The equivalence ends at the optimizer. N Adafactor steps on single rows are not one step on
  their mean: the update normalizes by second moments and rescales per tensor. The batch-N and
  batch-1 trajectories differ by design, not by rounding.
- **The divergence guard** (`--divergence-guard`, a q1 default) sees one completion CE and one
  gradient norm per update. At N rows these are the mean of the rows' CEs and the norm of the
  averaged gradient. Both are less noisy than at batch 1, and the guard's rules are relative to
  the run's own rolling statistics, so they apply unchanged. A rollback reloads the weights and
  the Adafactor moments from the checkpoint onto the run's device. On a GPU the guard reads the
  gradient norm with one host transfer (f32) rather than one per tensor (f64). The WGPU drill
  test checks a rollback against the same drill on ndarray.
- **Step accounting.** `--steps` counts updates, so a budget of R rows is `--steps ceil(R/N)`.
  `--checkpoint-every`, `--early-stop-window` and the WSD decay (a fraction of `--steps`) count
  updates too. `tools/gpu/relocate_jobs.py` rescales all of them. For example, the base job's
  201 016 rows are 6 282 updates at N = 32, and the 23 experts' 609 626 rows are 19 058.

### VRAM

Activation memory grows linearly with N at the 1,024-byte context. Two terms dominate:

- the dense-attention layers' scores and softmax, `[N, 8 heads, L, L]` floats each (one of every
  four trunk layers, by the `3:1` schedule);
- the geometric stream's causal context, whose saved softmax blocks hold about
  `N * L * 16 slots * L / 2` floats.

At `L = 1024`, a rough estimate is 0.15-0.3 GB per row, on top of under 0.5 GB of weights,
moments and workspace. That makes N = 32 about 5-10 GB and N = 64 about 10-20 GB. Expect a
12 GB card to stop at about N = 32 and a 24 GB card at N = 64. The preflight measures the real
peak per N; use the largest N whose peak stays about 2 GB under the card's memory. Rows shorter
than the context use less, because a batch pads only to its own longest row.

### Learning rate and batch size

The optimizer (`Factored` in the trainer) is a momentum-free Adafactor with *relative* steps. For
each tensor it divides the gradient by its factored second-moment estimate. That estimate's
decay is `1 - t^-0.8`, where `t` counts updates. The step is then
`lr * max(RMS(theta), 1e-3) * U / max(1, RMS(U))`.

This has three consequences for N:

1. **The gradient's scale does not matter.** U is invariant to scaling the loss, so averaging
   rather than summing over N rows changes nothing.
2. **One update moves each tensor by at most `lr` of its RMS, whatever N is.** At `lr = 0.01` an
   update changes every trained tensor by up to 1 %. That is the original Adafactor's largest
   relative step.
3. **N changes the noise in U, not its size.** With one ~800-target row per update, the second
   moment is mostly noise. Each step is a 1 %-sized step in a noisy direction, and the useful
   component grows like `sqrt(N)` until U is mostly signal.

So at a fixed lr, a batch-N run makes about `sqrt(N)` times less progress per *row* than batch 1
in the noise-dominated regime, but in N times fewer updates. The usual rule for sign-like
optimizers is square-root scaling of the lr, which compensates. Here the step is already relative
and capped, so square-root scaling is bounded by stability rather than free. The failed CPU base
run diverged at lr 0.01 and batch 1 because Adafactor amplified rounding residue in zero-gradient
routers (the stability branch's guard and router freezing address that). Raising lr multiplies
exactly that effect.

**Starting points.** These are square-root scaling anchored at N = 8, conservatively capped. The
sweep confirms them:

| N | start lr | sweep (paired, guard on) | relative step per update |
|---|---|---|---|
| 8 | 0.01 | 0.005, 0.01, 0.02 | ≤ 1 % |
| 32 | 0.02 | 0.01, 0.02, 0.04 | ≤ 2 % |
| 64 | 0.03 | 0.015, 0.03, 0.06 | ≤ 3 % |

The second-moment decay (`1 - t^-0.8`) also counts updates, so at N rows per update its horizon
in rows is N times longer. Each of its inputs is averaged over N rows, so it needs fewer updates
for the same accuracy. No change is made for this.

Keep the WSD schedule: constant, then a linear decay to 0.1 × lr over the last 20 % of the
updates. The per-update `relative_update_rms` in `--telemetry` should stay well under the lr; a
run whose updates sit at the cap (`rms_capped_tensors` high) is at its stability limit.

## The GPU-box kit (`tools/gpu/`)

Every long command wraps itself in `systemd-inhibit` (idle and sleep), and every step can be
rerun after an interruption.

| Tool | What it does |
|---|---|
| `build_gpu.sh` | Release-builds `nim_distill_low_memory`, `expert_modules` and `checkpoint_diff` with `--features cuda` and pins them in a bin directory. `DONE.json` records the commit, the CUDA version cudarc bound to, and each binary's sha256. |
| `bundle_data.py` | `create` (laptop): writes a tar of the packs and the run directory's skeleton (jobs, runner, contract, base config), with a manifest of every file's sha256. `verify` / `extract` / `check` (box) re-hash everything on arrival. |
| `gpu_preflight.sh` | Writes `preflight-report.json` in three phases: device info; cuda-vs-ndarray parity on a tiny fixture at batch 1 and 8 (fails on a bound); a speed probe of the real base config at each N with median update time, rows/s and peak VRAM. |
| `lr_sweep.sh` | Runs the paired lr × N grid on the base pack with the divergence guard on, scoring held-out bpb. Writes `sweep.json` and a table. |
| `relocate_jobs.py` | Rewrites the run's job files for the box: paths, binaries, `--backend`/`--device`/`--batch-rows`, recomputed steps, checkpoint and window intervals, lr, threads. Then runs `specialist_queue.py validate`. |
| `fetch_results.sh` | Copies back the module store, done markers, `best.json`, run records, bpb reports, queue state and logs (optionally the pinned best checkpoints), all sha256-verified. |
| `ndarray_identity_check.sh` | Proves a new build's CPU path is bit-identical to a reference build: fresh and resumed, per-checkpoint `parameter_sha256`. |

### Requirements on the box

- An NVIDIA driver supporting the CUDA version the binary is built for, for example R550+ for
  CUDA 12.4. `nvidia-smi`'s header shows the newest CUDA the driver supports.
- The CUDA toolkit: `nvcc` at build time, so cudarc binds the matching API, and `libnvrtc.so` at
  run time, because CubeCL compiles its kernels with NVRTC. `libcuda.so` and `libnvrtc.so` are
  loaded dynamically and must be on the loader path (`ldconfig -p | grep -E 'libcuda|libnvrtc'`).
  Without `nvcc`, set `CUDARC_CUDA_VERSION` to the driver's version, for example `12040`.
  Otherwise cudarc falls back to the newest API it knows.
- Rust from `rust-toolchain.toml` (1.96, which rustup installs on first use). The crates come from
  crates.io. On a box without network, copy `~/.cargo/registry` from the laptop and build with
  `--offline`.
- Python 3 (standard library only) for the queue and the kit.

### On the laptop: bundle the data

```bash
python3 -B tools/gpu/bundle_data.py create --out ~/nina-gpu-bundle --root /home/kali \
    --include code-packs/base --include code-packs-v3/coding \
    --run-dir /home/kali/nina-train/specialists-2026-11-28      # ~1.3 GB, uncompressed tar
rsync -a --partial ~/nina-gpu-bundle/ user@gpu-box:/data/nina/incoming/
```

The bundle holds the base pack, the 23 v3 coding packs, and the run directory's skeleton: jobs,
runner, `domains-v1.json`, the base config and the module sizing. It leaves out checkpoints,
logs, queue state and the CPU binaries.

### First commands on the box

```bash
# 0. the repository at this branch; the bundle in /data/nina/incoming
git clone <laptop>:/home/kali/nina-gpu/unifur && cd unifur && git checkout local/gpu-backend-20261129
python3 -B tools/gpu/bundle_data.py verify  --bundle /data/nina/incoming/nina-data.tar \
    --manifest /data/nina/incoming/nina-data.manifest.json
python3 -B tools/gpu/bundle_data.py extract --bundle /data/nina/incoming/nina-data.tar \
    --manifest /data/nina/incoming/nina-data.manifest.json \
    --dest /data/nina          # packs under /data/nina/data/, the run skeleton under /data/nina/run/

# 1. build and pin the CUDA binaries (20-40 min the first time)
tools/gpu/build_gpu.sh --bin-dir /data/nina/run/bin-gpu

# 2. preflight: device, parity (must pass), speed and VRAM per batch size
tools/gpu/gpu_preflight.sh --bin /data/nina/run/bin-gpu \
    --base-config /data/nina/run/pretrain/base-config.json \
    --base-pack /data/nina/data/code-packs/base --out /data/nina/preflight
#    on a 12 GB card, drop the batch sizes that ran out of memory or came within ~2 GB of it

# 3. the lr sweep (about 1-2 h on a 3090 at the default 32 768 rows per arm)
tools/gpu/lr_sweep.sh --bin /data/nina/run/bin-gpu \
    --base-config /data/nina/run/pretrain/base-config.json \
    --base-pack /data/nina/data/code-packs/base --out /data/nina/sweep

# 4. rewrite the jobs for the chosen N and lr, validate them, then run the queue
mv /data/nina/run/jobs /data/nina/run/jobs-cpu
python3 -B tools/gpu/relocate_jobs.py --jobs-from /data/nina/run/jobs-cpu \
    --old-run-dir /home/kali/nina-train/specialists-2026-11-28 --new-run-dir /data/nina/run \
    --map /home/kali/code-packs=/data/nina/data/code-packs \
    --map /home/kali/code-packs-v3=/data/nina/data/code-packs-v3 \
    --bin-dir '{run_dir}/bin-gpu' --backend cuda --device 0 --batch-rows 32 \
    --lr-base 0.02 --lr-expert 0.02 --threads 4 --gpu-eval --out /data/nina/run/jobs --validate
systemd-inhibit --what=idle:sleep --who=nina --why="specialists queue" \
    python3 -B /data/nina/run/runner/specialist_queue.py run --run-dir /data/nina/run \
    --max-heavy 1 --mount-command
```

The queue resumes every interrupted job from its newest checkpoint. Run the same command again
after a reboot. `--mount-command` with no value turns off the laptop's USB-drive remount.
`--max-heavy 1` runs one train or eval job on the GPU at a time. Expert runs are small, so two can
share a 24 GB card once the preflight's VRAM figures show they fit.

### Copying results back

```bash
# on the box (optional, makes the copy verifiable end to end)
tools/gpu/fetch_results.sh --manifest-only --run-dir /data/nina/run
# on the laptop
tools/gpu/fetch_results.sh --from user@gpu-box:/data/nina/run --to ~/nina-gpu-results --with-checkpoints
```

## Determinism on a GPU

- **ndarray** is bit-reproducible per CPU class and thread count, as before.
- **CUDA and WGPU** are built here without Burn's `autotune` and `fusion` features. Kernel choice
  is therefore fixed rather than timed per run, and the same binary on the same GPU should
  reproduce a run. This is not certified. Check it by rerunning `gpu_preflight.sh --force` and
  comparing the two `fixture/gpu-b1` checkpoints with `checkpoint_diff`. Across GPU models, and
  between GPU and CPU, agreement is to rounding only, which the parity bounds quantify.
- **Host round trips.** On a GPU backend, the optimizer computes each tensor's step scale on the
  device in f32; the CPU backend computes it on the host in f64. The update statistics and the
  gradient norm are read once per update rather than once per tensor. The remaining reads per
  update are the loss and a few in the geometric stream's diagnostics. These are what keep
  batch 1 launch-bound; N rows amortize them.
