# DiffusionBlocks++  —  Documentation & Roadmap

<div align="center">

```
  ____  _  __  _          _               _      _           _
 |  _ \(_)/ _|(_)___     / \   _ __   ___| |__ (_)_ __  ___(_)___
 | | | | | |_ | / __|   / _ \ | '_ \ / __| '_ \| | '_ \/ __| / __|
 | |_| | |  _|| \__ \  / ___ \| | | | (__| | | | | |_) \__ \ \__ \
 |____/|_|_|(_)|_|___/ /_/   \_\_| |_|\___|_| |_|_| .__/|___/_|___/
                                                   |_|
```

</div>

> **DiffusionBlocks++**: Block-wise neural network training with parallel depth
> denoising trajectories, consistency regularization, flow-matching objectives,
> mixture-of-experts routing, and block distillation — matching end-to-end
> backpropagation while training multiple blocks simultaneously.

Based on **[DiffusionBlocks: Block-wise Neural Network Training via Diffusion
Interpretation](https://arxiv.org/abs/2506.14202)** (Shing, Koyama, Akiba — ICLR 2026).
Original code: [SakanaAI/DiffusionBlocks](https://github.com/SakanaAI/DiffusionBlocks)

---

## Research-backed pipeline

See [`docs/research-pipeline.md`](docs/research-pipeline.md) for the consolidated 6-stage
research-backed pipeline (shared vector space, scene graph, generation, training
efficiency, optional RL, output translation) and references (DoT, CoT
distillation, GDPO).

**This repository is a Rust crate built on [Burn](https://burn.dev), not a
Python package.** The Python snippets throughout this document are the original
design specification, kept because they state the intent of each feature
clearly; they do not describe files that exist here. The shipped code lives in
`src/*.rs` and is driven by the `dblocks` binary.

Everything implementable without a GPU, a cluster, or a new dependency is
implemented or in flight; each remaining item names its blocker.
See [`TODO.md`](TODO.md) for per-item status, the list of bugs
found and fixed along the way, and the exact blocker on each remaining item;
[`docs/Claims.md`](docs/Claims.md) classifies every claim as VERIFIED,
PLAUSIBLE, REJECTED or UNKNOWN and names the harness that would settle it.
[`docs/Quality-Gate.md`](docs/Quality-Gate.md) covers how correctness is
verified at the implementation, run and step level, and
[`docs/Home.md`](docs/Home.md) indexes the wiki — every page there now opens
with an accurate "In this repository" block naming the module, types and flags
that implement it.

```bash
# Build and run the quality gate: 504 / 504 numerical certificates across 46
# groups at the 2026-12-16 green gate (build/gate.json); non-zero exit on any
# failure. Re-run after rebuilding for the live count.
cargo build --release
./target/release/dblocks verify

# Scan the tree for attempts to defeat that gate rather than satisfy it:
# lint suppressions, weakened or disabled tests, and edits to the gate script,
# the certificate registry or the manifest. Exits non-zero on any finding.
./target/release/dblocks cheat scan --root .

# Train (synthetic data needs no download).
./target/release/dblocks train --steps 200 --num-blocks 3

# Train on CIFAR-100. Fetch the binary distribution first:
#   wget https://www.cs.toronto.edu/~kriz/cifar-100-binary.tar.gz && tar xzf ...
./target/release/dblocks train --dataset cifar100 --data-dir cifar-100 --steps 2000

# Other objectives: consistency regularization, rectified flow, distillation.
./target/release/dblocks train --objective consistency
./target/release/dblocks train --objective flow
./target/release/dblocks train --objective distill --teacher checkpoints/dblocks-<hash>.mpk

# Mixture-of-experts in the trunk, resume from the newest checkpoint.
./target/release/dblocks train --moe-every 2 --moe-experts 4 --moe-top-k 2 --resume

# Training verifies quality at every phase by default (preflight certificates,
# finite loss, gradient norm, finite parameters). Add periodic re-verification
# of the live weights, or turn the checks off:
./target/release/dblocks train --verify-every 100
./target/release/dblocks train --no-checks

# Boxes of specialized micro experts, with an index an engine can route from.
./target/release/dblocks experts init --out boxes.json \
    --box coding:rust,python,secure --box cyber:netsec,malware
./target/release/dblocks train --mosme-spec boxes.json --mosme-every 2
./target/release/dblocks experts list --index checkpoints/dblocks-<hash>.index.json

# Sample with any solver x strategy x gate x precision combination.
./target/release/dblocks sample --solver dpmpp3m --strategy adaptive --k 3 \
    --gate tightening --precision bf16 --precision-switch 1.0

# Sweep every solver against every strategy, reporting cost honestly -- with
# a 95% interval, and every raw trial plus the environment in a JSONL record.
./target/release/dblocks bench --repeats 3 --warmup 1 --json bench.jsonl

# Hyperparameter grids as a protocol (one run per seed, records per cell), an
# error-propagation audit of a checkpoint, and record comparison.
./target/release/dblocks sweep --grid "lr=1e-4,1e-3 num_blocks=2,3" --seeds 1,2,3 --json sweep.jsonl
./target/release/dblocks audit propagation --checkpoint checkpoints/dblocks-<hash>.mpk
./target/release/dblocks experiment compare --a before.jsonl --b after.jsonl

# Resume exactly: the training state (optimizer, schedules, RNG, EMA) lives
# beside every model file and is verified before use.
./target/release/dblocks train --steps 2000 --checkpoint-every 500 --resume

# Several sources, several teachers, a negative teacher, merged checkpoints.
./target/release/dblocks train --dataset cifar100 --data-dir cifar --dataset synthetic --dataset-weights 0.9,0.1
./target/release/dblocks lm train --corpus code.bin --corpus prose.bin --mix composite \
    --teacher a.mpk --teacher b.mpk --distill-weight 0.5 --negative-teacher bad.mpk
./target/release/dblocks merge --input a.mpk --input b.mpk --out checkpoints

# Capability gating like an approval program: blockers refuse before any
# forward pass, signed grants lift named scopes, and the refusal can be trained.
./target/release/dblocks lm policy init --out policy.json --key key.hex
./target/release/dblocks lm approvals issue --key key.hex --policy policy.json --id team-1 \
    --scopes cyber:exploit-development --expires 1800000000 --out grant.json
./target/release/dblocks lm generate --policy policy.json --key key.hex --grant grant.json --prompt "..."

# Direction ablation: find the direction that separates two prompt sets,
# remove it from the weights, or penalize it while training.
./target/release/dblocks lm direction --checkpoint lm.mpk --target bad.txt --baseline ok.txt --out dir.json
./target/release/dblocks lm ablate --checkpoint lm.mpk --direction dir.json --out checkpoints
./target/release/dblocks lm train --corpus code.bin --direction dir.json --direction-weight 0.1
# Heretic: search kernel-weighted ablations against refusals and first-token KL
# and keep the best (github.com/p-e-w/heretic).
./target/release/dblocks lm heretic --checkpoint lm.mpk --target refuse.txt --baseline keep.txt --trials 12 --out checkpoints

# Hybrid attention (Phase 25): three linear layers per dense one, rotary
# positions so decoding runs past the context, a routing state every router
# reads; the architecture is recorded beside the checkpoint and reloaded from
# it. `lm bench --axis` compares the variants with their counted cost.
./target/release/dblocks lm train --corpus repo.bin --attention 3:1 --positions rotary --routing-state 16
./target/release/dblocks lm generate --checkpoint checkpoints/lm-<hash>.mpk --cached --max-new 512
./target/release/dblocks lm bench --corpus repo.bin --axis attention --json bench.jsonl

# Batched inference with top-k output and per-batch profiling.
./target/release/dblocks infer --top-k 3 --solver heun

# Inspect the sigma schedule and block windows.
./target/release/dblocks sigmas --num-blocks 3

# Language model: tokenize, label anti-patterns, train with the unlikelihood
# charge, generate with a KV cache or with lookahead planning.
./target/release/dblocks lm tokenize --input repo.txt --out repo.bin --label
./target/release/dblocks lm train --corpus repo.bin --penalty 1.0
./target/release/dblocks lm generate --prompt "def " --cached --checkpoint checkpoints/lm-<hash>.mpk
```

Development loop — the whole contract is one command (format, clippy with
warnings as errors, the full test suite run single-threaded, the pattern
audit, the docs, and the certificates; results recorded in `build/gate.json`):

```bash
make gate
```

### Where the Rust code lives

| Concern | Module |
|---|---|
| ViT-DiT backbone, adaLN-zero, MoE placement | `vit.rs` |
| Block-wise denoiser, EDM preconditioning | `dblock.rs`, `sigma.rs` |
| ODE solvers (Euler / Heun / DDIM / DPM++ 2M & 3M) | `solver.rs` |
| Sequential / parallel / hybrid / adaptive sampling | `multi_block.rs` |
| Consistency and cross-fork objectives | `consistency.rs` |
| Flow matching | `flow.rs` |
| Flat mixture-of-experts | `moe.rs` |
| Boxes of specialized micro experts | `mosme.rs`, `expert_index.rs` |
| Block distillation | `distill.rs` |
| NF4 quantization + LoRA (QLoRA) | `quantize.rs`, `qwentrain.rs` (adapters-only engine: paged AdamW, resume) |
| Adaptive depth, loop graph | `adaptive.rs`, `loopgraph.rs` |
| Next-step and path prediction (beam search) | `planner.rs` |
| Post-training accuracy: guidance, normalization, ensembling, scaling | `accuracy.rs` |
| LR schedules, EMA, accumulation, clipping; per-sigma reweighting | `schedule.rs`, `reweight.rs` |
| Causal language model, byte tokenizer, corpora | `lm.rs`, `tokenizer.rs`, `corpus.rs` |
| Byte-level NCM runs (hash-sealed manifests) | `ncm/byte_model.rs`, `ncm/cli.rs` (`train-bytes`/`verify-bytes`) |
| Byte-level geometric reasoner (Sophontic-inspired curriculum + counterfactual eval) | `ncm/geom_reasoner.rs`, `ncm/cli.rs` (`train-geometric-bytes`/`geometric-eval`) |
| Batched-row student steps (GPU-capable) | `batchrows.rs` |
| Compute-matched baselines; gate-threshold register | `matched.rs`, `gates.rs` + `gates-v1.json` |
| Code packer, worked lessons, rotation, evidence features | `tools/nina/pack_code_corpus.py`, `worked_lessons.py`, `balance_rotation.py`, `evidence_features.py` |
| Attention modes, rotary positions, per-mode decode state | `hybrid.rs` |
| Routing state, router kinds, routing-locality diagnostics | `routing.rs` |
| Active parameters, FLOPs and decode state, counted from shapes | `cost.rs` |
| Anti-pattern rules and labels for negative supervision | `antipattern.rs` |
| Code-quality signals, window filter, quality regularizer | `codequality/` |
| Quality-coder data contract, adapters, patch-scoring harness; `dblocks qcoder` CLI (no model loaded in-crate) | `quality_coder/` |
| Next-concept modeling: residual-VQ tokenizer + generator; byte-level runs | `ncm/` (`tokenizer.rs`, `generator.rs`, `byte_model.rs`, `geodesic.rs`) |
| Token-block diffusion substrate (`dblocks tblock`) | `tokenblocks.rs` |
| Specialist student, hierarchical router, routing experts | `student.rs`, `hrouter.rs`, `routing_experts.rs`, `routeprobe.rs` |
| Gated DeltaNet reference core; BPE tokenizer | `deltanet.rs`, `bpe.rs` |
| Geometric reasoning (kernel, fusion, 3D/vision/non-Euclidean/augment) | `geometry.rs`, `geomkernel.rs`, `geomfusion.rs`, `geom3d.rs`, `geomvision.rs`, `geomnonclid.rs`, `geomaugment.rs`, `geombaseline.rs` |
| Teacher models (NIM/OpenRouter/custom), teacher screening | `teacher.rs`, `nim.rs`, `teachereval.rs`, `ratelimit.rs` |
| Field corpora normalization; specialist packs/contracts | `fieldnorm.rs`, `specialist/`, `taxonomy.rs`, `langdata.rs`, `polyglot.rs` |
| ALIEN-FINDER candidate ranking; provenance/inventory | `alien.rs`, `alienset.rs`, `provenance/` |
| Parallel I/O engine (mirror-striped, optional io_uring); block execution modes | `peregrine.rs`, `blockexec.rs` |
| Quality profiles (`--profile legacy\|q1`), gate register, compute-matched baselines | `defaults.rs`, `gates.rs` + `gates-v1.json`, `matched.rs` |
| NINA registry/research, vector readout, interop contract | `nina.rs`, `nina_research/`, `vecread.rs`, `interop.rs` |
| Anti-cheat admission for corpora; ML-cheat detectors, cheat harness | `admission.rs`, `mlcheat.rs`, `cheatharness.rs` |
| Quality gates: sampling *and* training phases | `quality.rs` |
| Mixed-precision emulation and policy | `precision.rs` |
| Datasets and streaming I/O | `data.rs`, `rawdata.rs`, `cifar.rs`, `tinyimagenet.rs` |
| Training loop, checkpoints and training state, logging | `train.rs`, `checkpoint.rs`, `logging.rs` |
| Experiment records, sweeps, propagation audit | `experiment.rs`, `sweep.rs`, `audit.rs` |
| Dataset and corpus mixing, checkpoint merging | `mix.rs`, `merge.rs` |
| Blockers, refusals, signed approvals | `policy.rs` |
| Behaviour directions: extraction, orthogonalization, penalty | `ablation.rs` |
| Heretic: kernel-weighted ablation searched against refusals and KL | `heretic.rs` |
| Inference API, profiler | `infer.rs`, `profile.rs` |
| **Numerical certificate suite** | `verify.rs` |

### Deliberate omissions

Three things the design document asks for are intentionally *not* implemented,
each for a stated reason rather than for lack of time:

- **Hosted W&B and HTTP serving** would pull in a network dependency tree. The
  JSONL metrics schema is W&B-compatible and `infer::InferenceEngine` exposes
  everything a server would call.
- **Native `io_uring`** now exists behind the optional `peregrine-uring`
  feature (`src/peregrine.rs`): one `io_uring_enter` per batch of mirror-striped
  reads, falling back to positional `pread` when the ring cannot be created.
  Default builds without the feature use the `pread` path in `rawdata.rs`
  (positional reads and run coalescing, with the syscall count exposed).
- **Native bf16 arithmetic** needs backend support the `ndarray` backend does
  not have. `precision.rs` emulates the format exactly (round-to-nearest-even,
  subnormals, overflow) so the *accuracy* question can be studied today; it is
  not a speedup, and says so.

---

## NCM training efficiency

The target is **20× fewer end-to-end training FLOPs at the same held-out quality** for a TRISKELE NCM specialist. Count the tokenizer, generation training, data scoring and cache preparation when a run pays for them. Report the amortized cost across specialists and elapsed training time on the same device as additional measurements.

### What the papers measure

| Idea | Evidence and application to NCM |
| --- | --- |
| **Next-Concept Modeling** | NCM's tokenizer and generator use 13.36B full-length token exposures on LM1B versus 66B for the diffusion baselines, and 127.22B on OpenWebText versus 500B-plus. These counts include repeated exposures. The 21× LM1B figure is generation wall time. NCM trains all levels together with a frozen codec and already identifies adaptive level lengths as future work. [NCM, §4.6 and Appendix C.2](https://arxiv.org/html/2610.14162) |
| **Loop a small part of the model** | LoopMDM replays two early-middle blocks and reports 2.34–3.34× lower modeled training FLOPs to match the same-size masked diffusion baseline's NLL. Looped uniform diffusion reports up to 2.8× on OpenWebText and 3.3× on FineWeb-Edu, evaluated with loops enabled. Cost-weighted loop sampling favored cheaper depths. These are experiments on diffusion denoisers. Unifur already repeats its whole NCM interaction trunk, so try a full first pass followed by a smaller shared refinement block. [LoopMDM](https://arxiv.org/html/2605.26106), [Looped Uniform Diffusion](https://arxiv.org/html/2610.30066) |
| **Run the wide model on fewer positions** | H-Net learns variable-length chunks and improves bits per byte under matched training bytes and FLOPs at its larger scales. DLCM compares 2, 4 and 8 tokens per concept and selects 4 as the practical setting. It reports a 2.69 percentage-point average gain across 12 evaluations at comparable inference FLOPs. BLT reports training-FLOP parity up to 8B and up to 50% inference FLOP savings. Adapt their local/global split by keeping a narrow full-resolution path for fine NCM codes. [H-Net](https://arxiv.org/html/2507.07955), [DLCM](https://arxiv.org/html/2512.24617), [BLT](https://arxiv.org/html/2412.09871) |
| **Compare simple chunking first** | MEGABYTE uses fixed patches, SpaceByte places large blocks at lexical boundaries, and ATDC gradually raises a learned chunker's compression target. Meta's LCM gives a frozen sentence-codec example and measures the fragility of its embeddings. A small fixed-chunk baseline and a lossless tokenizer give two relatively inexpensive controls before learning boundaries. Keep tests for digits, identifiers, punctuation and indentation. [MEGABYTE](https://arxiv.org/abs/2305.07185), [SpaceByte](https://arxiv.org/html/2404.14408), [ATDC](https://arxiv.org/html/2605.30080), [LCM](https://arxiv.org/html/2412.08821) |
| **Lossless token compression** | SuperBPE's 200k-vocabulary experiments increased encoding density from 4.46 to 6.09–6.63 bytes per token under equal total training FLOPs. The strongest downstream variant won on 25 of 30 tasks. For small NCM specialists, compare byte tokens with small BPE and cross-word BPE vocabularies at matched raw-byte coverage. Include the larger codec vocabulary projection in the cost. [SuperBPE](https://arxiv.org/html/2503.13423), [Vocabulary scaling laws](https://arxiv.org/html/2407.13623) |
| **Execute only selected rows** | Mixture-of-Recursions reports 25% fewer training FLOPs and 19% less training time on a 20B-token comparison. MoD routes selected positions into a fixed-size block. Random-LTD saved 26–31% of layer-token work and 8–12% of GPU cost in its BERT experiment. Unifur's crystal-growth mask freezes states while still running the dense trunk on all rows. Gather active rows and measure the cost of retaining context, packing and scattering. [MoR](https://arxiv.org/html/2507.10524), [MoD](https://arxiv.org/html/2404.02258), [Random-LTD](https://arxiv.org/html/2211.11586), [Current generator](src/ncm/generator.rs) |
| **Make corruption cheaper and reduce estimator variance** | Duo++ reports 25% lower training time and 33% lower peak memory versus Duo with an efficient soft-input curriculum. Block Diffusion shows how changing the sampling schedule reduces loss-estimator variance in a controlled case. LAW counts extra forward-only passes explicitly and tests stop-gradient between them at equal FLOPs. Try uniform-corruption controls, batch-level self-conditioning frequency, and a cost-aware level sampler that preserves the NCM objective with importance weights. [Duo++](https://arxiv.org/html/2602.21185), [Block Diffusion](https://arxiv.org/html/2503.09573), [LAW](https://arxiv.org/html/2610.30068) |
| **Reach quality with fewer data exposures** | DoReMi reaches the baseline's downstream accuracy in 2.6× fewer main-model steps on The Pile, with proxy training costing about 8% of a full main run. Rho-1 reports up to 10× earlier baseline accuracy on math continual pretraining while still feeding the whole sequence through the model. DCLM demonstrates large gains from data curation across different training recipes. ESLM is a useful timing check because its FLOP savings took longer in wall time than standard training on its setup. Start with offline deduplication and source-balanced window selection, then compare against Unifur's existing forward-only selector. [DoReMi](https://arxiv.org/html/2305.10429), [Rho-1](https://arxiv.org/html/2404.07965), [DCLM](https://arxiv.org/html/2406.11794), [ESLM](https://arxiv.org/html/2505.19893), [Deduplication](https://arxiv.org/html/2107.06499), [Unifur window selector](src/datasel.rs) |
| **Reuse learned weights across stages and specialists** | Staged Training reports up to 22% compute savings against a strong from-scratch baseline with depth/width growth. A shared NCM base and codec give a different comparison across a fleet of specialists: count the base once and the actual update FLOPs for each specialist. LoRA reduces trainable weights and memory, and an end-to-end adaptation pass still pays for frozen layers used in the forward computation. Switch shows large sample-efficiency gains from conditional capacity on TPU-scale T5. Profile real expert dispatch before budgeting such gains on the laptop. [Staged Training](https://arxiv.org/html/2203.06211), [LoRA](https://arxiv.org/abs/2106.09685), [Switch](https://arxiv.org/html/2101.03961) |

The arXiv search used queries such as `site:arxiv.org/abs "training FLOPs" "hierarchical" "language models"` and `site:arxiv.org/abs "fewer training FLOPs" "diffusion language models"`. The comparisons above come from the papers' methods and results. Track both FLOPs and elapsed time, and give each training budget its own learning-rate decay. [No Train No Gain](https://arxiv.org/html/2307.06440)

### Unifur baseline and experiments

The generator already has one sampled NCM level per example by default, one-step gradients, Warmup–Stable–Decay, and Level-DoReMi. In the baseline, the self-conditioning path calculates predictions for every preceding level in an eligible group whenever the per-code self-conditioning probability is positive. Prompt length is sampled for each example, and the dense trunk processes a prefix padded to the configured length. [Generator training loop](src/ncm/generator.rs#L3825)

For the documented width-256 smoke shape, batch 8, 64 target tokens per example, prefix capacity 32, two blocks, and level lengths `[2, 4, 8, 16, 32, 64]`, the workspace FLOP counter gives the following **estimates per optimizer step**. The recorded laptop timings and the counter use the NdArray path. [Measurement assumptions](AGENTS.md#training-feasibility-on-the-dev-laptop-for-agents)

| Configuration | Estimated GFLOPs/step | Reduction from the smoke baseline |
| --- | ---: | ---: |
| Two relaxation passes, self-conditioning 0.25 | 23.05 | 1.00× |
| Two passes, self-conditioning off | 13.40 | 1.72× |
| One pass, self-conditioning 0.25 | 12.65 | 1.82× |
| One pass, self-conditioning off | 7.32 | 3.15× |

At unchanged data exposure, 20× requires about 1.15 GFLOPs per equivalent batch. The 7.32-GFLOP variant would need about 6.35× fewer exposures to hit that target. If hierarchical computation halves its FLOPs per raw byte again, the remaining requirement is about 3.17× fewer exposures before charging setup. Use these numbers as experiment budgets.

1. **Remove duplicate work and measure it.** Time the codec, prompt/level preparation, self-conditioning, differentiable forward and backward, and optimizer. Reuse metric terms that are constant within a relaxation and compare objective-equivalent runs. Next, bucket by actual prompt length and reuse prompt projections within a step where the weights and dropout masks agree. Cache frozen codec targets by codec digest, corpus digest and exact window location when repeat reads pay for the cache.
2. **Vary training depth and self-conditioning.** Compare one full pass, fixed two passes, a mixture of one and two passes, and one full pass plus a shorter shared refinement. Measure cheap uniform corruption against occasional self-conditioning and keep the generation pass count fixed for the comparison. Use the existing last-step gradient path as a separate ablation.
3. **Shrink the fine-level path.** At `alpha=0.5` the 32- and 64-code levels account for about 88% of sampled target positions in the smoke schedule. Keep the wide geometry block on coarse levels and test a narrow local fine-code predictor conditioned on coarse states. Compare lossless vocabularies, fixed chunks and entropy-based boundaries before training an end-to-end boundary predictor. Hold the raw bytes per training example and evaluated prompt coverage constant.
4. **Sample levels and windows by what they teach.** Use offline source-balanced deduplication and cheap target-domain scores against random sampling. The cost-only sampler is a baseline for variance-aware sampling. Given per-level mean cost `c[k]` and gradient second moment `m[k]`, `p[k] ∝ q[k]·sqrt(m[k]/c[k])` minimizes expected cost times the uncentered second moment of the importance-weighted gradient. Estimating those moments also costs compute. Weight each sampled loss by `q[k]/p[k]` to retain the expected all-level objective, and monitor fine-level coverage. [Importance sampling for deep learning](https://arxiv.org/abs/1803.00942), [Training data deduplication](https://arxiv.org/abs/2107.06499)
5. **Reuse the base across domains.** Compare an independently trained small specialist against a warm-start from the same shared NCM codec and base. Then compare short full updates, adapters and cached-feature heads at matched quality. Report both marginal specialist cost and total fleet cost. Track unique documents and repeated exposure, especially for small fields. [Data-constrained scaling](https://arxiv.org/html/2305.16264)

Use a document-disjoint held-out split and freeze the quality threshold before each comparison. Record FLOPs per raw target byte and total FLOPs and seconds to reach the threshold. Compare per-level cross-entropy with the same codec, text reconstruction and exact-detail accuracy across codecs, and generated quality with the same decoding budget. Include tokenizer and teacher costs, record all seeds, and run the same fixtures after checkpoint resume.

### Byte-level NCM training

`dblocks ncm train-bytes` trains a byte-level NCM end to end from raw files — one token per byte, the multiscale tokenizer, lexical conversion (finest codes are byte ids, exact by construction), then the concept-field generator, so generation is `K` level calls whose last call emits the whole window's bytes at once. Every stage boundary is hash-verified and the run directory is sealed with `integrity.json`; `dblocks ncm verify-bytes --dir <run>` re-checks sources, corpus, checkpoints, the generator/codec binding and the lexical probe, and names any tampered stage.

```bash
dblocks ncm train-bytes --corpus notes.txt --corpus code.rs --out byte-run \
    --tokenizer-steps 300 --steps 300 --prompt "the quick"
dblocks ncm verify-bytes --dir byte-run
dblocks ncm generate --tokenizer byte-run/lexical-codec/*.mpk \
    --generator byte-run/generator/*.mpk --prompt "the quick" --temperature 0
```

`dblocks ncm train-geometric-bytes` builds on that pipeline: a clean-room byte-level integration of Sophontic's Geometric Reasoner ideas (explicit-trace → latent curriculum stages over computed counterfactual task pairs, scored by strict flips; see `src/ncm/geom_reasoner.rs` for attribution and licence notes). It emits its staged corpus and `pairs.jsonl` into the run directory, trains through `train-bytes` unchanged, and reports per-family/stage strict-flip rates in `geom-eval.json`; `dblocks ncm geometric-eval --dir <run>` re-scores a finished run.

```bash
dblocks ncm train-geometric-bytes --out geom-run --seed 42 --per-task 16 \
    --tokenizer-steps 300 --steps 300
dblocks ncm geometric-eval --dir geom-run
```

### Running the training experiments

`ncm train` accepts `--refinement-blocks` for later passes, `--fine-level-start` and `--fine-level-blocks` for shallower fine levels, `--single-pass-probability` for mixed training depth, `--continuation-windows` for training on second-window continuations (the multi-window generation distribution; aligned-trained generators measured a +1.04 nats/code continuation gap vs ~0 continuation-trained), and `--self-condition-step-probability` for less frequent self-conditioning forwards. `--level-cost-exponent` biases sampling toward less expensive levels and applies importance weights. `--trim-prompt-padding`, `--cache-attractor-norms` and `--cache-codec-windows` exercise three kinds of reuse. The codec window cache is bounded and local to one training run. `--warm-start` loads compatible weights and starts a fresh optimizer. `--paired-batch-sampling` pairs window offsets, prompt lengths and level draws across runs on the same corpus and seed.

The CPU experiment runs offline on synthetic arithmetic text. It compares a byte codec, two fixed patch widths, within-word BPE, cross-word BPE and variable patches from a fitted byte bigram model. The variable patcher splits after a high-entropy byte context with an eight-byte cap. Every encoding round-trips with single-byte fallback before codec training. The generator uses width 32, two blocks, batch size 4 and a 16-token prompt budget. The baseline uses two relaxation passes and a self-conditioning probability of 0.25. Each run keeps a JSON report with cumulative training work, validation curves, setup and training times, and greedy exact-answer probes. [Benchmark runner](tools/benchmark_ncm_training.py)

```bash
CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_DEV_OPT_LEVEL=1 cargo build --locked --bin dblocks
python3 tools/benchmark_ncm_training.py --binary target/debug/dblocks \
  --out /tmp/ncm-training-seed42 --steps 128 --codec-steps 128 --seed 42 --budget-follow-up
python3 tools/benchmark_ncm_training.py --binary target/debug/dblocks \
  --out /tmp/ncm-training-seed43 --steps 128 --codec-steps 128 --seed 43 --byte-only --budget-follow-up
```

### Pilot results (2026-11-20 measurement campaign; historical, not re-run for this revision)

Paper-reported figures in "What the papers measure" above are as published by their authors and are not reproduced in this repo. The pilot ran on the laptop's NdArray backend with optimization level 1. Each seed used 48 held-out documents and 16 fixed validation windows. The byte baseline's 448 training documents contained 192 unique documents. The corpus balanced across templates retained all 192 unique documents. The equal-size random subset retained 113 and 112 unique documents on seeds 42 and 43. The shared base saw 192 additional training documents. The six exact-answer probes keep both operands in the prompt and scored **0/6 for every model**, including the baseline. This pilot measures learning of the codec's code distribution on synthetic text. The 20× end-to-end target at useful quality remains open.

The estimates below count matrix operations in the generator trunk, including forward-only self-conditioning, and estimate the backward cost as twice the corresponding forward cost. Measurements of the tokenizer, data preparation and whole process wall time are in the JSON report. The validation CE in nats is measured with clean lower-level conditioning on the same frozen byte codec within each seed. The warm and cold specialists use 64 steps, and other rows use 128 steps.

| Byte-codec run | Seed 42 final CE | Seed 42 trunk GFLOPs | Seed 43 final CE | Seed 43 trunk GFLOPs |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 3.44246 | 11.94 | 3.43810 | 12.25 |
| Trim padding and cache | 3.44246 | 10.17 | 3.43810 | 10.56 |
| One training pass | 3.45450 | 7.43 | 3.45443 | 7.63 |
| Uniform corruption | 3.44298 | 9.02 | 3.43931 | 9.23 |
| Self-condition on 25% of batches | 3.44255 | 9.69 | 3.43882 | 9.79 |
| One refinement block | 3.44288 | 8.96 | 3.44445 | 9.19 |
| Mixed depth and one refinement block | 3.45305 | 7.21 | 3.45810 | 7.54 |
| Shallower fine levels | 3.44848 | 7.54 | 3.44337 | 7.69 |
| Cost-aware level sampling | 3.44316 | 10.47 | 3.44015 | 10.76 |
| One-step gradient | 3.44859 | 8.94 | 3.44459 | 9.17 |
| Balanced deduplication | 3.43970 | 11.94 | 3.42763 | 12.25 |
| Equal-size random subset | 3.44349 | 11.94 | 3.43801 | 12.25 |
| Combined schedule on original corpus | 3.45325 | 2.65 | 3.45501 | 2.91 |
| Combined schedule on balanced corpus | 3.45107 | 2.65 | 3.44726 | 2.91 |
| Shared base | 3.43998 | 11.94 | 3.43408 | 12.25 |
| Cold specialist | 3.45509 | 1.34 | 3.45549 | 1.54 |
| Warm specialist | 3.44517 | 1.34 | 3.44107 | 1.54 |

- **Reuse** trimmed about 14–15% of modeled trunk work and kept final validation CE within `1e-7`. The frozen cache hit 1–4 of 512 windows in these runs. Generator training time moved from 19.51 s to 18.59 s on seed 42 and from 21.82 s to 25.45 s on seed 43. Timing varied with concurrent work on the machine.
- **Balanced deduplication** reached the 128-step byte baseline CE at step 80 on seed 42 and step 64 on seed 43. This used **1.60× and 1.95× fewer trunk FLOPs**. The random subset reached the target at step 128 on seed 43. Deliberate source duplication in this fixture makes it a controlled test of deduplication.
- **Combined schedule** cut fixed-step trunk work by **4.22–4.51×** and finished above the baseline loss on both seeds. It uses one pass on 75% of batches, one refinement block, one block at the two finest levels, self-conditioning on 25% of eligible batches, cost-weighted level sampling and the reuse options.
- **Warm starts** lowered specialist CE by 0.010–0.014 at the same 64-step cost. The warm run paid 1.34–1.54 trunk GFLOPs after a shared base that cost 11.94–12.25 trunk GFLOPs. Both warm runs finished above their baseline loss. The cold cost of the codec is additional.

The follow-up froze each seed's 128-step baseline CE as the target before extending runs. Each variant is paired with a baseline using the same cosine schedule horizon, warmup and validation interval. The table shows the first recorded step that reached target and cumulative trunk GFLOPs at that point.

| Longer run | Seed 42 step / GFLOPs | Seed 43 step / GFLOPs | Trunk savings, seed 42 / 43 |
| --- | ---: | ---: | ---: |
| Full baseline, 256-step horizon | 96 / 8.924 | 96 / 9.398 | 1.00× / 1.00× |
| Short refinement with scheduled self-conditioning and reuse | 96 / 4.584 | 128 / 6.431 | 1.95× / 1.46× |
| Same refinement on balanced data | 96 / 4.584 | 96 / 4.982 | 1.95× / 1.89× |
| Full baseline, 384-step horizon | 96 / 8.924 | 96 / 9.398 | 1.00× / 1.00× |
| Combined schedule, original corpus | 240 / 4.926 | 192 / 4.278 | 1.81× / 2.20× |

All compressed cases below use the combined schedule on seed 42. Target exposure is estimated at 32.0–33.1 thousand raw bytes per 128 generator steps, including the byte baseline. The codec fits and reconstruction accuracy use each encoding's own symbols. Across codecs the shared task is the six greedy exact-answer probes. The byte baseline's data preparation and tokenizer process took 6.75 s of the 29.35 s cold run before probe evaluation, so the one-time codec matters when amortizing costs.

| Input encoding | Train bytes/token | Target tokens/window | Codec token reconstruction accuracy | Generator trunk GFLOPs |
| --- | ---: | ---: | ---: | ---: |
| Byte, full baseline | 0.98 | 64 | 33.5% | 11.94 |
| Fixed two-byte patches | 1.84 | 35 | 19.6% | 1.62 |
| Fixed four-byte patches | 2.01 | 32 | 34.8% | 1.53 |
| Within-word BPE | 1.65 | 39 | 32.5% | 1.83 |
| Cross-word BPE | 2.81 | 23 | 26.4% | 1.37 |
| Entropy-based patches | 2.45 | 26 | 15.9% | 1.42 |

Cross-word BPE gives **8.72× lower fixed-step trunk FLOPs** against the full byte baseline, including the effect of the combined training schedule. The entropy-based baseline produced 2–8 byte patches and took about 0.035 s to fit its vocabulary and encode the splits. The most direct follow-up for the training path is a narrow local predictor at fine levels. Validate it first on byte-aligned text reconstruction that clears the baseline's exact-detail quality threshold. A true compacted relaxation also needs the active queries gathered before matrix operations and context retained for their keys and values. The pilot does whole-level depth reduction and removes common prompt padding.

The default training traces passed their bit-identical regression check. A step-16 checkpoint resumed through step 32 with a weighted validation CE difference of `6.4e-8` on the paired schedule. Independent repeat runs also showed floating-point rounding differences at that scale. At pilot time the NCM unit suite passed 66 tests and the compiled binary passed all 357 numerical certificates then in the suite; the 2026-12-16 green gate (`build/gate.json`) carries 504 / 504 across 46 groups — re-run `dblocks verify` after rebuilding for the live count.

## Table of Contents

1. [Project Overview](#project-overview)
2. [Core Idea](#core-idea)
3. [Architecture](#architecture)
4. [Parallel Depth Denoising Trajectory](#parallel-depth-denoising-trajectory)
33|5. [Feature Ports & Extensions](#feature-ports--extensions)
34|   - [Multi-Block Denoising](#multi-block-denoising)
35|   - [Parallel Depth Denoising](#parallel-depth-denoising)
36|   - [Hybrid Denoising](#hybrid-denoising)
37|   - [Adaptive Denoising](#adaptive-denoising)
38|   - [Quality-Gated Denoising](#quality-gated-denoising)
39|   - [Precision Denoising](#precision-denoising)
40|   - [Hybrid Loop Graph](#hybrid-loop-graph-dynamic-transformers)
41|   - [Consistency Training](#consistency-training)
42|   - [Flow Matching Objective](#flow-matching-objective)
43|   - [DPM-Solver++ / DDIM Inference](#dpm-solver--ddim-inference)
44|   - [Mixture-of-Experts Routing](#mixture-of-experts-routing)
45|   - [Block Distillation](#block-distillation)
46|   - [Adaptive Depth / Block Skipping](#adaptive-depth--block-skipping)
47|   - [QLoRA / 4-bit Block Training](#qlora--4-bit-block-training)
48|   - [Multi-Task Denoising Heads](#multi-task-denoising-heads)
49|   - [I/O Uring Support](#io-uring-support)
6. [Project Structure](#project-structure)
7. [Installation](#installation)
8. [Quick Start](#quick-start)
9. [Training Guide](#training-guide)
10. [Inference Guide](#inference-guide)
11. [Configuration Reference](#configuration-reference)
12. [Roadmap & TODO](#roadmap--todo)
13. [Contributing](#contributing)
14. [Citation](#citation)
15. [License](#license)

---

> **Design-spec banner.** Everything from "Project Overview" through
> "Configuration Reference" below is the original Python design specification.
> It does not run in this repository: there is no `diffusionblocks` Python
> package (`pyproject.toml` is inert — see `AGENTS.md`), and commands shown as
> `uv run python -m diffusionblocks.main ...`, `pip install`, `pytest`, YAML
> configs, DDP/DeepSpeed and `configs/*.yaml` do not exist here. The shipped
> Rust equivalents are the commands at the top of this file and the pages in
> `docs/` (each opens with an "In this repository" block). The Roadmap table
> further down describes the shipped crate and is kept current.

## Project Overview

DiffusionBlocks++ extends the original DiffusionBlocks framework with parallel
training of multiple blocks, advanced denoising objectives, and production-ready
features ported from other state-of-the-art projects.

**Why?** End-to-end backpropagation requires storing activations for all layers.
DiffusionBlocks partitions a transformer into independently trainable blocks.
DiffusionBlocks++ makes this practical by:

- Training **multiple blocks at once** via parallel depth trajectories
- **Consistency losses** so blocks agree at their boundaries
- **High-order ODE solvers** (DDIM, DPM-Solver++) for fast inference
- **Flow matching** as an alternative to EDM score matching
- **MoE routing** so blocks specialize per noise regime
- **Block distillation** to compress N blocks → fewer at inference
- **Adaptive depth** to skip blocks when confident
- **QLoRA** for memory-efficient block training

---

## Core Idea

A residual network computes:

```
h_{l+1} = h_l + f_θ_l(h_l)
```

This is a discretized ODE: `dh/dt = f_θ(h)`. DiffusionBlocks observes that
the reverse process of a diffusion model is also an ODE, so each block can
learn its own denoising objective independently:

```
Block i:  learns to denoise from σ_i → σ_{i+1}
```

Blocks are trained independently → memory is O(1) instead of O(L).

**DiffusionBlocks++ extends this**: instead of training one block per step,
train K blocks simultaneously on overlapping noise windows. The overlapping
regions act as a soft consensus mechanism.

---

## Architecture

```
                         ┌─────────────────────────────┐
                         │     Input (pixel_values)     │
                         └──────────────┬──────────────┘
                                        │
                              ┌─────────▼─────────┐
                              │  Patch Embedding    │
                              │  (+ Position Emb)   │
                              └─────────┬──────────┘
                                        │
              ┌─────────────────────────┼─────────────────────────┐
              │                         │                         │
     ┌────────▼────────┐       ┌────────▼────────┐       ┌────────▼────────┐
     │   Block 0       │       │   Block 1       │       │   Block 2       │
     │   (σ_max → σ_a) │       │   (σ_a → σ_b)   │       │   (σ_b → σ_min) │
     │                 │       │                 │       │                 │
     │  ┌───────────┐  │       │  ┌───────────┐  │       │  ┌───────────┐  │
     │  │ AdaLN(zt) │  │       │  │ AdaLN(zt) │  │       │  │ AdaLN(zt) │  │
     │  └─────┬─────┘  │       │  └─────┬─────┘  │       │  └─────┬─────┘  │
     │  ┌─────▼─────┐  │       │  ┌─────▼─────┐  │       │  ┌─────▼─────┐  │
     │  │ Attention │  │       │  │ Attention │  │       │  │ Attention │  │
     │  └─────┬─────┘  │       │  └─────┬─────┘  │       │  └─────┬─────┘  │
     │  ┌─────▼─────┐  │       │  ┌─────▼─────┐  │       │  ┌─────▼─────┐  │
     │  │   MLP     │  │       │  │   MLP     │  │       │  │   MLP     │  │
     │  └─────┬─────┘  │       │  └─────┬─────┘  │       │  └─────┬─────┘  │
     └────────┼────────┘       └────────┼────────┘       └────────┼────────┘
              │                         │                         │
              └─────────────────────────┼─────────────────────────┘
                                        │
                              ┌─────────▼─────────┐
                              │   Output Head      │
                              │  (classifier)      │
                              └───────────────────┘
```

---

## Parallel Depth Denoising Trajectory

### The Problem with Single-Block Training

Original DiffusionBlocks trains **one block per step**. With B blocks, you
need B× more steps than end-to-end training. Each block sees only 1/B of
the gradient signal.

### The Parallel Solution

Train **K adjacent blocks simultaneously** on overlapping noise windows.
The denoising trajectory forks into parallel branches that reconverge.

```
Standard (B=3 blocks, K=1 at a time):
  t=0   Block0 (σ_max → σ_a)
  t=1   Block1 (σ_a → σ_b)
  t=2   Block2 (σ_b → σ_min)

Parallel (K=2 blocks at a time):
  t=0   Block0 + Block1   (σ_max → σ_a, σ_a → σ_b, overlap on σ_a)
  t=1   Block1 + Block2   (σ_a → σ_b, σ_b → σ_min, overlap on σ_b)
  t=2   Block0 + Block2   (σ_max → σ_b, σ_b → σ_min, cross-fork)
```

### Fork-Reconverge Protocol

```
FORK:
  z → noise(σ_max) → zt_max
                       ├─► Block0 branch: zt_max at σ_max
                       └─► Block1 branch: noise(σ_a) → zt_a

DENOISE (parallel):
  Block0: zt_max → denoise(σ_max → σ_a) → output_0
  Block1: zt_a   → denoise(σ_a → σ_b)   → output_1

RECONVERGE:
  At boundary σ_a: consistency_loss(output_0, output_1)
  Combined: L_total = L_block0 + L_block1 + λ · L_consistency
```

### Gradient Routing

- Gradients flow **only** through the active block pair
- Inactive blocks are frozen during the step
- Overlapping sigma regions create a soft consensus signal
- Each block gets K× more gradient signal than single-block training

### Benefits

| Metric | Original | Parallel (K=2) | Parallel (K=3) |
|---|---|---|---|
| Steps to cover all blocks | B | ⌈B/(K-1)⌉ | ⌈B/(K-1)⌉ |
| Gradient signal per block | 1/B | K/B | K/B |
| Inter-block communication | None | Via overlap | Via overlap |
| Memory | O(1) | O(K) | O(K) |

---

## Feature Ports & Extensions

### Mathematical Foundation

Mathematical treatment of multi-micro-block denoising, audited in Phase 28
(every claim's status is in [docs/Claims.md](docs/Claims.md)):

- **Theorem 1**: DiffusionBlocks ODE Equivalence — block-wise dynamics as reverse ODE
- **Theorem 2**: Tweedie's Formula — optimal denoiser via score function
- **Theorem 3**: Convergence to Lossless — score matching → optimal denoiser
- **Proposition 4**: Compositional Losslessness — `(Σ√δ)²`, under 1-Lipschitz blocks (statement corrected to match its proof)
- **Proposition 5**: Block-wise Error Propagation — bounded *given* per-block Lipschitz constants; `L ≈ 1` is a heuristic
- **Heuristic 6**: Parallel Training Convergence — the strong-convexity rate does not apply to a neural loss; what remains is the `K/B` update-fraction bookkeeping, and the speed-up claim is an open experiment
- **Proposition 7**: Consistency Loss Bound — two accurate blocks agree (an inequality, not a quality claim)

See [docs/Mathematical-Foundation.md](docs/Mathematical-Foundation.md) for the proofs and the audit notes.

DiffusionBlocks++ supports multiple denoising strategies that can be combined:

| Strategy | Description | Config |
|---|---|---|
| **Sequential** | One block at a time (original) | `--strategy sequential` |
| **Parallel** | K blocks simultaneously | `--strategy parallel --parallel_k 2` |
| **Hybrid** | Mix based on noise regime/phase | `--strategy hybrid` |
| **Adaptive** | Dynamic block selection | `--strategy adaptive` |
| **Quality-Gated** | Per-step quality checks | `--quality_gate` |

```bash
# Sequential (original)
uv run python -m diffusionblocks.main train cifar100 \
    --model_type dblock --strategy sequential

# Parallel (K=2 blocks at a time)
uv run python -m diffusionblocks.main train cifar100 \
    --model_type dblock --strategy parallel --parallel_k 2

# Hybrid (sequential early, parallel late)
uv run python -m diffusionblocks.main train cifar100 \
    --model_type dblock --strategy hybrid --parallel_k 2

# Adaptive (dynamic K based on loss)
uv run python -m diffusionblocks.main train cifar100 \
    --model_type dblock --strategy adaptive --max_parallel_k 3

# With quality gating
uv run python -m diffusionblocks.main train cifar100 \
    --model_type dblock --strategy parallel --parallel_k 2 \
    --quality_gate --mse_threshold 0.1 --cos_threshold 0.9
```

### Parallel Depth Denoising

Train K adjacent blocks simultaneously on overlapping noise windows. The
denoising trajectory forks into parallel branches that reconverge.

```
Standard (K=1):     Block0 → Block1 → Block2
Parallel (K=2):     Block0 + Block1 → Block1 + Block2
Parallel (K=3):     Block0 + Block1 + Block2
```

See [docs/Parallel-Denoising.md](docs/Parallel-Denoising.md) for details.

### Hybrid Denoising

Combines sequential and parallel strategies based on training phase or
noise regime:

```python
# Phase-based: sequential during warmup, parallel after
if epoch < warmup_epochs:
    train_sequential()
else:
    train_parallel(K=2)

# Noise-regime based: parallel at high noise, sequential at low noise
if sigma > 10.0:
    train_parallel(K=3)
else:
    train_sequential()
```

### Adaptive Denoising

Dynamically adjusts the number of blocks and training strategy based on
model confidence:

```python
# Increase K when loss plateaus
if loss_plateau:
    K = min(max_K, K + 1)
# Decrease K when loss is unstable
elif loss_unstable:
    K = max(1, K - 1)
```

### Quality-Gated Denoising

Per-step quality checks prevent bad denoising from corrupting training:

| Check | Threshold | Action |
|---|---|---|
| MSE | < 0.1 × σ | Reject if exceeded |
| Cosine Similarity | > 0.9 | Reject if below |
| Confidence | > 0.5 | Reject if below |
| Gradient Norm | < 10.0 | Clip if exceeded |

```python
# Bad denoising detected → use previous output or skip update
if not quality_gate.check(output, target, sigma):
    output = previous_output  # Fallback
```

### Precision Denoising

Use different numerical precision for different blocks or noise regimes:

| Noise Regime | Precision | Reason |
|---|---|---|
| High noise (σ > 10) | FP32 | Large gradients need precision |
| Medium noise (1 < σ < 10) | BF16 | Balanced precision/memory |
| Low noise (σ < 1) | FP16 | Fine refinement, less precision needed |
| Inference | FP16/INT8 | Maximum speed |

```bash
# Enable precision denoising
uv run python -m diffusionblocks.main train cifar100 \
    --model_type dblock --precision_strategy dynamic
```

### Hybrid Loop Graph Dynamic Transformers

Dynamic computation graph that adapts to what needs to be done:

- **Adaptive Block Selection**: Only run blocks that need training
- **Skip Connections**: Loop graph with skip connections for gradient flow
- **Confidence-Based Early Exit**: Skip remaining blocks when confident
- **Dynamic K**: Adjust parallelism per layer/sample

```bash
# Enable hybrid loop graph
uv run python -m diffusionblocks.main train cifar100 \
    --model_type dblock --hybrid_loop_graph --max_iterations 10
```

### I/O Uring Support

Linux io_uring for high-performance async I/O:

- **Async Data Loading**: Non-blocking file reads
- **Async Checkpointing**: Non-blocking checkpoint saves
- **Batched Syscalls**: Reduce syscall overhead
- **Zero-Copy**: Direct data transfer

```bash
# Enable io_uring
uv run python -m diffusionblocks.main train cifar100 \
    --model_type dblock --io_uring --queue_depth 128
```

See [docs/Multi-Block-Denoising.md](docs/Multi-Block-Denoising.md) for full details
on all multi-block denoising strategies, quality gates, precision denoising,
and hybrid loop graph dynamic transformers.

### Consistency Training

**Source**: [Consistency Models](https://arxiv.org/abs/2303.01469) (Song et al., 2023)

**Idea**: Adjacent blocks should produce consistent predictions at their
boundary sigma. Add a self-consistency loss:

```
L_consistency = E[ || denoise(x, σ_b, Block_i) - denoise(x, σ_b, Block_{i+1}) ||² ]
```

**Benefits**:
- Faster convergence (blocks cooperate instead of competing)
- Fewer inference steps needed
- Smoother denoising trajectory

**Config**: `--consistency_loss --consistency_weight 0.1`

---

### Flow Matching Objective

**Source**: [Flow Matching](https://arxiv.org/abs/2210.02747) (Lipman et al., 2022) / [Rectified Flow](https://arxiv.org/abs/2209.03003) (Liu et al., 2022)

**Idea**: Replace EDM's score-matching objective with rectified flow
(straight paths from noise to data). Useful when you want ODE-based
inference without the complex noise schedule.

```
Rectified flow:
  zt = (1 - t) * z + t * noise
  target_velocity = noise - z
  loss = E[ || v(zt, t) - (noise - z) ||² ]
```

**Benefits**:
- Simpler noise schedule (linear instead of log-normal)
- Straight-line paths → fewer integration steps
- Better suited for some architectures

**Config**: `--denoising_objective flow`

---

### DPM-Solver++ / DDIM Inference

**Source**: [DPM-Solver++](https://arxiv.org/abs/2211.01095) (Lu et al., 2022) / [DDIM](https://arxiv.org/abs/2010.02502) (Song et al., 2020)

**Idea**: High-order ODE solvers for accelerating inference beyond basic Euler.

| Solver | Order | Steps for good quality | Notes |
|---|---|---|---|
| Euler | 1 | 50-100 | Simplest, most evaluations |
| Heun | 2 | 20-50 | Predictor-corrector |
| DDIM | 1 (implicit) | 10-50 | Non-Markovian, fast |
| DPM-Solver++ | 2 | 5-20 | Best accuracy per step |

**Config**: `--solver dpmpp --num_inference_steps 20`

---

### Mixture-of-Experts Routing

**Source**: [MoE](https://arxiv.org/abs/1701.06538) (Shazeer et al., 2017) / [Mixtral](https://arxiv.org/abs/2401.04088) (Jiang et al., 2024)

**Idea**: Each block has N expert sub-networks. A lightweight router selects
which expert performs the denoising for a given (σ, x) pair.

```
Input → Router → Top-K experts → Weighted sum → Output
```

**Benefits**:
- Specialization: different experts handle different noise regimes
- Capacity: more parameters without more compute per token
- Scalability: experts can be distributed across devices

**Config**: `--moe --num_experts 4 --top_k 2`

---

### Block Distillation

**Source**: [Knowledge Distillation](https://arxiv.org/abs/1503.02531) (Hinton et al., 2015) + [QLoRA](https://arxiv.org/abs/2305.14314) (Dettmers et al., 2023)

**Idea**: Train a large DiffusionBlocks model, then distill it into a
smaller one by minimizing the KL divergence between teacher and student
denoising trajectories.

```
Teacher (many blocks) → Student (fewer blocks)
Loss: KL(teacher_denoise(z, σ) || student_denoise(z, σ))
```

**Benefits**:
- Compress N blocks → M < N blocks for inference
- Teacher provides richer training signal than hard labels
- Can combine with QLoRA for efficient student training

**Config**: `--distill --teacher_path logs/teacher/last.ckpt`

---

### Adaptive Depth / Block Skipping

**Source**: [PonderNet](https://arxiv.org/abs/2107.09082) (Banino et al., 2021) / [Looped Transformers](https://arxiv.org/abs/2502.05171) (Geiping et al., 2025)

**Idea**: Each block learns a halting probability. If the model is
confident enough, subsequent blocks are skipped at inference.

```
Block 0 → halting_prob p_0
  if p_0 > threshold: STOP
  else: Block 1 → halting_prob p_1
    if p_1 > threshold: STOP
    else: Block 2 → ...
```

**Benefits**:
- Dynamic compute per sample (easy samples use fewer blocks)
- Regularization toward target depth
- Natural early-exit mechanism

**Config**: `--adaptive_depth --target_depth 2.0 --max_halting_prob 0.5`

---

### QLoRA / 4-bit Block Training

**Source**: [QLoRA](https://arxiv.org/abs/2305.14314) (Dettmers et al., 2023)

**Idea**: Store block weights in 4-bit NormalFloat. Only LoRA adapters
are full-precision. Train 3× more blocks per GPU.

```
Block weight (4-bit) + LoRA adapter (16-bit) = trainable block
```

**Benefits**:
- 4× memory reduction for block weights
- Train more blocks on same hardware
- Minimal quality loss

**Config**: `--use_qlora --lora_rank 16 --lora_alpha 32`

---

### Multi-Task Denoising Heads

**Source**: Multi-task diffusion models

**Idea**: One backbone, multiple task-specific denoising objectives.
Each block can contribute to multiple tasks.

```
Backbone blocks → Task head A (classification)
                → Task head B (segmentation)
                → Task head C (captioning)
```

**Benefits**:
- Shared representation across tasks
- Each task gets its own denoising trajectory
- Efficient multi-task training

**Config**: `--multi_task --tasks classification,segmentation`

---

## Project Structure

```
unifur/  (crate: diffusionblocks, bin: dblocks)
├── Cargo.toml / Cargo.lock       # Rust crate (Burn 0.21); [lints] is the enforced rule set
├── Makefile                      # `make gate` — the whole contract, recorded in build/gate.json
├── audit-bad-patterns.sh         # checks the compiler cannot make (--strict)
├── LICENSE                       # Apache 2.0
├── README.md / AGENTS.md / TODO.md
├── pyproject.toml                # inert (original Python spec only; see AGENTS.md)
├── docs/                         # Wiki pages; each opens with an "In this repository" block
├── src/                          # Rust library: *.rs modules grouped in the table above,
│   │                             # plus ncm/, codequality/, quality_coder/, specialist/, provenance/
│   ├── lib.rs                    # crate overview + module declarations
│   ├── main.rs                   # the `dblocks` CLI; every subcommand returns Result
│   └── verify.rs                 # the numerical certificate suite (the quality gate)
├── tests/                        # integration.rs, resume.rs (single-threaded), ncm_trial_flags.rs, nina_native.rs
├── examples/                     # *.rs examples incl. evalgen/ (repo-native coding eval catalogue)
└── tools/                        # gate_record.py, pack_audit.py, gate_commits.py, nina/*.py, gpu/
```

---

## Installation

### Requirements

- Python 3.12+
- CUDA 12.2+ (for GPU training)
- uv (recommended) or pip

### Quick Install

```bash
# Clone
git clone https://github.com/unifr/diffusionblocks-plusplus.git && cd diffusionblocks-plusplus

# Install with uv (recommended)
uv sync

# Or with pip
pip install -e ".[dev]"

# Login to HuggingFace and W&B
huggingface-cli login
wandb login
```

### Verify Installation

```bash
# Run tests
pytest tests/ -v

# Check imports
python -c "import diffusionblocks; print(diffusionblocks.__version__)"
```

---

## Quick Start

### Train DiffusionBlocks Baseline

```bash
# Standard ViT (end-to-end)
uv run python -m diffusionblocks.main train cifar100 --model_type vit

# DiffusionBlocks (block-wise)
uv run python -m diffusionblocks.main train cifar100 --model_type dblock
```

### Train with Parallel Depth Denoising

```bash
# Train 2 blocks at a time
uv run python -m diffusionblocks.main train cifar100 \
    --model_type dblock --parallel_blocks 2

# Train 3 blocks at a time with consistency loss
uv run python -m diffusionblocks.main train cifar100 \
    --model_type dblock --parallel_blocks 3 \
    --consistency_loss --consistency_weight 0.1
```

### Train with Flow Matching

```bash
uv run python -m diffusionblocks.main train cifar100 \
    --model_type dblock --denoising_objective flow
```

### Train with MoE Routing

```bash
uv run python -m diffusionblocks.main train cifar100 \
    --model_type dblock --moe --num_experts 4 --top_k 2
```

### Train with QLoRA

```bash
uv run python -m diffusionblocks.main train cifar100 \
    --model_type dblock --use_qlora --lora_rank 16
```

### Evaluate

```bash
# Standard evaluation
uv run python -m diffusionblocks.main test cifar100 \
    --model_type dblock --ckpt_path logs/<run>/last.ckpt

# With DPM-Solver++ (faster inference)
uv run python -m diffusionblocks.main test cifar100 \
    --model_type dblock --ckpt_path logs/<run>/last.ckpt \
    --solver dpmpp --num_inference_steps 20

# With adaptive depth
uv run python -m diffusionblocks.main test cifar100 \
    --model_type dblock --ckpt_path logs/<run>/last.ckpt \
    --adaptive_depth
```

---

## Training Guide

For Nina's native concept-field models, the worker guide covers the shared
codec, two latent updates per level, measured CPU and GitHub capacity, the
4B memory budget, and the converted XSum adapter workflow.
[Native Nina workers](docs/Training-Guide.md#native-nina-workers)

### Data Supported

| Dataset | Image Size | Classes | Config Name |
|---|---|---|---|
| CIFAR-100 | 32×32 | 100 | `cifar100` |
| Tiny ImageNet | 64×64 | 200 | `tiny-imagenet` |
| ImageNet-1K | 256×256 | 1000 | — (not accepted by `dblocks train --dataset`) |
| text8 | - | 256 (vocab) | — (not accepted; text goes through `lm tokenize`/`ncm`) |
| OpenWebText | - | 50257 (vocab) | — (not accepted by `dblocks train --dataset`) |

### Training Configs

**Base DiffusionBlocks**:
```yaml
# configs/base.yaml
model_type: dblock
num_blocks: 3
batch_size: 128
num_epochs: 1500  # 500 * num_blocks
lr: 0.001
scheduler: constant_with_warmup
```

**Parallel Denoising**:
```yaml
# configs/parallel_denoise.yaml
model_type: dblock
num_blocks: 3
parallel_blocks: 2
consistency_loss: true
consistency_weight: 0.1
gamma: 0.05
overlap: 0.5
```

**Flow Matching**:
```yaml
# configs/flow_matching.yaml
model_type: dblock
denoising_objective: flow
flow_type: rectified
num_inference_steps: 50
```

**MoE**:
```yaml
# configs/moe.yaml
model_type: dblock
moe: true
num_experts: 4
top_k: 2
noise_std: 0.1
```

### Hyperparameters

| Parameter | Default | Description |
|---|---|---|
| `--num_blocks` | 3 | Number of blocks to partition the network into |
| `--parallel_blocks` | 1 | Number of blocks to train simultaneously (1 = original) |
| `--gamma` | 0.05 | Sigma range extension factor |
| `--lr` | 0.001 | Learning rate |
| `--batch_size` | 128 | Training batch size |
| `--num_epochs` | 500 | Base epoch count (× num_blocks for dblock) |
| `--weight_decay` | 0.01 | Weight decay |
| `--scheduler_type` | constant_with_warmup | LR scheduler |
| `--cfg_scale` | 0.0 | Classifier-free guidance scale |
| `--class_dropout_prob` | 0.0 | Class dropout for CFG |

### Distributed Training

```bash
# Multi-GPU with DDP
uv run python -m diffusionblocks.main train cifar100 \
    --model_type dblock --devices 4

# With DeepSpeed
uv run python -m diffusionblocks.main train cifar100 \
    --model_type dblock --devices 4 --deepspeed
```

---

## Inference Guide

### Solver Selection

| Use Case | Recommended Solver | Steps |
|---|---|---|
| Maximum quality | DPM-Solver++ | 20-30 |
| Balanced | Heun / DDIM | 10-20 |
| Fastest | DDIM | 5-10 |
| Debugging | Euler | 50-100 |

### Classifier-Free Guidance

```bash
# Enable CFG (improves quality at cost of diversity)
uv run python -m diffusionblocks.main test cifar100 \
    --model_type dblock --ckpt_path logs/<run>/last.ckpt \
    --cfg_scale 3.0 --class_dropout_prob 0.1
```

### Adaptive Depth at Inference

```bash
# Enable learned block skipping
uv run python -m diffusionblocks.main test cifar100 \
    --model_type dblock --ckpt_path logs/<run>/last.ckpt \
    --adaptive_depth --halting_threshold 0.9
```

---

## Configuration Reference

### Full Config Example

```yaml
# configs/full_example.yaml
stage: train
data_name: cifar100
model_type: dblock

# Training
devices: 1
num_epochs: 1500
batch_size: 128
lr: 0.001
weight_decay: 0.01
optimizer: adamw
scheduler_type: cosine_with_min_lr
num_warmup_steps: 3900
seed: 42
save_top_k: 1
save_every_n_epochs: 5
accumulate_grad_batches: 1

# DiffusionBlocks
num_blocks: 3
parallel_blocks: 2
gamma: 0.05
overlap: 0.5

# Multi-block denoising
strategy: hybrid           # sequential, parallel, hybrid, adaptive
max_parallel_k: 3
cross_fork: true

# Quality gate
quality_gate: true
mse_threshold: 0.1
cos_threshold: 0.9
min_confidence: 0.5
max_grad_norm: 10.0

# Precision denoising
precision_strategy: dynamic  # fp32, fp16, bf16, dynamic
high_noise_dtype: fp32
low_noise_dtype: bf16

# Hybrid loop graph
hybrid_loop_graph: true
max_iterations: 10
confidence_exit_threshold: 0.9

# I/O uring
io_uring: true
queue_depth: 128
async_checkpoint: true

# Denoising objective
denoising_objective: edm  # "edm" or "flow"
flow_type: rectified      # "rectified" or "ot"

# Consistency training
consistency_loss: true
consistency_weight: 0.1

# Inference
solver: dpmpp              # "euler", "heun", "ddim", "dpmpp"
num_inference_steps: 20
cfg_scale: 0.0
class_dropout_prob: 0.0

# MoE
moe: false
num_experts: 4
top_k: 2

# Adaptive depth
adaptive_depth: false
target_depth: 2.0
max_halting_prob: 0.5

# Distillation
distill: false
teacher_path: null

# QLoRA
use_qlora: false
lora_rank: 16
lora_alpha: 32

# Debug
debug: false
postfix: ""
```

### CLI Flags

```bash
# All CLI flags (see --help for full list)
uv run python -m diffusionblocks.main --help

# Train
uv run python -m diffusionblocks.main train cifar100 \
    --model_type dblock \
    --num_blocks 3 --parallel_blocks 2 \
    --consistency_loss --consistency_weight 0.1 \
    --solver dpmpp --num_inference_steps 20

# Test
uv run python -m diffusionblocks.main test cifar100 \
    --model_type dblock --ckpt_path logs/<run>/last.ckpt \
    --adaptive_depth --solver dpmpp
```

---

## Roadmap & TODO

The roadmap of record is [`TODO.md`](TODO.md): one section per phase with
every item's status, the measured `Status` paragraph, the bugs found along
the way, and the `Remaining` table naming the blocker (GPU compute, cluster
hardware, or a dependency this crate does not take) on each open item. The
table below is generated from it (Phases 34–35 are tracked in `src/cheat.rs` /
`src/codegen_eval.rs` and their certificate groups rather than as TODO.md
phase sections); "blocked" items are all in that table.

| Phase | Items (done / partial / blocked) | Status |
|---|---|---|
| 1. Core DiffusionBlocks (Original Paper Port) | 5 / 0 / 3 | Core port complete, both datasets loadable; reproduction runs pending hardware. |
| 2. Parallel Depth Denoising | 8 / 0 / 2 | Mechanisms and benchmark harness complete; quality numbers pending hardware. |
| 3. Consistency Training | 5 / 0 / 2 | Implemented; ablations pending hardware. |
| 4. Inference Solvers | 8 / 0 / 0 | 5 solvers, order-certified, benchmarked. |
| 5. Flow Matching | 4 / 0 / 1 | Objective, sampler and trainer shipped. |
| 6. MoE Routing | 5 / 0 / 1 | Layer, trunk integration and losses tested. |
| 7. Block Distillation | 6 / 0 / 1 | Implemented; the self-distillation identity is unit-tested. |
| 8. Adaptive Depth | 6 / 0 / 1 | see TODO.md |
| 9. QLoRA / Quantization | 5 / 0 / 0 | Error bound, exact-zero and identity-at-init all certified. |
| 10. Multi-Block Denoising | 7 / 0 / 0 | see TODO.md |
| 11. Hybrid Loop Graph Dynamic Transformers | 5 / 0 / 0 | Termination, budget and partition-of-unity are certified invariants, not assumptions. |
| 12. Quality Gate | 7 / 0 / 1 | see TODO.md |
| 13. I/O & Performance | 4 / 2 / 0 | see TODO.md |
| 14. Mathematical Foundation | 2 / 0 / 0 | See [Quality gate](#quality-gate) below. |
| 15. Production Features | 5 / 0 / 3 | see TODO.md |
| 16. Tests & Documentation | 13 / 0 / 0 | see TODO.md |
| 17. Applications & Demos | 0 / 0 / 1 | see TODO.md |
| 18. Mixture of Specialized Micro Experts | 14 / 0 / 1 | All three expert granularities ship — MLP sub-layer, LoRA adapter, and whole micro-model — sharing one router, one balance loss and one manifest. |
| 19. Language Modeling | 9 / 0 / 1 | Done except the GPU benchmarks. |
| 20. Loss Reduction and Convergence | 8 / 0 / 0 | Done. |
| 21. Next-Step and Path Prediction | 6 / 0 / 0 | Done. |
| 22. Accuracy Improvements | 5 / 0 / 2 | Five of six shipped, plus a new item. |
| 23. MoE Routing Quality | 6 / 0 / 0 | Done. |
| 24. Negative Supervision for Code | 6 / 2 / 0 | Done. |
| 25. Hybrid Attention, Positions and Routing State | 9 / 0 / 0 | Done as mechanisms. |
| 28. Reproducibility and Audit | 6 / 0 / 0 | Done. |
| 29. Multi-Source Training | 5 / 0 / 0 | Done. |
| 30. Cyber Policy -- Blockers, Refusals and Approvals | 4 / 0 / 0 | Done as a mechanism. |
| 31. Direction Ablation and Negative Training for Every Model | 6 / 0 / 0 | Done as a mechanism, end to end on a tiny model (the integration test extracts a direction from a trained model, ablates it, trains with the ... |
| 26. Hierarchical MoVA / Engram / Long-term Memory | partial | Attention modes landed as Phase 25 and MTP heads as `mtp_steps`; the MoVA value-expert trunk and Engram/long-term-memory module are not built (see TODO.md roadmap row 26). |
| 27. Adaptive MTP, Token-level Exits, Compute Policy | mostly done | Speculative decoding (greedy-exact) and token-level halting shipped; sampling-based verification and a learned `PolicyPlanner` remain open (TODO.md roadmap row 27). |
| 32. Latent Reasoning and LM Substrate Gaps | partial | Rotary positions, unified decode state and the geometric-student latent path shipped; progress objective and calibrated verifier as LM-training terms remain open (TODO.md roadmap row 32). |
| 33. Geometric Reasoning over a Learned Riemannian Geometry | 14 / 0 / 0 | Done as a mechanism: the certificates cover the geometry and the exact kernel, not the quality of a trained reasoner (that is a GPU-scale measurement). |
| 34. Reward Integrity -- Detecting Training That Cheats the Gate | 38 / 0 / 0 | Done: `src/cheat.rs` grades *how* the gate was satisfied, not only whether. Three classes ordered by consequence -- `Fraud` (the checker was edited, so a pass was manufactured), `Suppression` (a lint silenced rather than satisfied), `Evasion` (a test weakened, ignored or deleted). Scoring is all-or-nothing by construction: `GateReport` has no partial-credit field, so a green test run plus one new `#[allow]` scores zero. |
| 35. Contamination-Safe Coding Evaluation | 23 / 0 / 0 | Done: `src/codegen_eval.rs` treats the contamination check *as* the eval. A task is admitted only after 13-gram overlap against the named training corpus says it is clean, with overlap measured as a fraction of the task so corpus size cannot launder a contaminated task. Three leak paths get three checks: corpus overlap, teacher memorisation (named benchmarks, advisory), and tests appearing in training. `examples/evalgen.rs` generates the repo-native set: 25 tasks, 93 test functions, every one checked to fail against a plausible lazy implementation and pass against a correct one. |

The original phase-by-phase design checklist that used to live here is
superseded by that file.

## Contributing

### How to Contribute

1. **Pick an item** from the [Roadmap & TODO](#roadmap--todo) above
2. **Create an issue** describing your planned implementation
3. **Fork the repo** and create a feature branch
4. **Implement** with tests
5. **Submit a PR** with:
   - Clear description of what was implemented
   - Test results
   - Updated documentation

### Development Setup

```bash
# Install dev dependencies
uv sync --extra dev

# Install pre-commit hooks
pre-commit install

# Run tests
pytest tests/ -v

# Run linter
ruff check src/

# Run type checking
mypy src/diffusionblocks/
```

### Code Style

- Python 3.12+ type hints
- Ruff for formatting and linting
- Max line length: 100
- Docstrings: Google style

---

## Citation

If you use DiffusionBlocks++, please cite the original paper:

```bibtex
@inproceedings{shing2026diffusionblocks,
  title     = {DiffusionBlocks: Block-wise Neural Network Training via Diffusion Interpretation},
  author    = {Makoto Shing and Masanori Koyama and Takuya Akiba},
  booktitle = {The Fourteenth International Conference on Learning Representations},
  year      = {2026},
  url       = {https://openreview.net/forum?id=pwVSmK71cS}
}
```

---

## License

Apache 2.0 — see [LICENSE](LICENSE).

---

## See Also

- [docs/Parallel-Denoising.md](docs/Parallel-Denoising.md) — Deep dive on parallel depth denoising
- [docs/Consistency-Training.md](docs/Consistency-Training.md) — Consistency training details
- [docs/Flow-Matching.md](docs/Flow-Matching.md) — Flow matching objective
- [docs/MoE-Routing.md](docs/MoE-Routing.md) — Mixture-of-experts routing
- [docs/Block-Distillation.md](docs/Block-Distillation.md) — Block distillation
- [docs/Adaptive-Depth.md](docs/Adaptive-Depth.md) — Adaptive depth / block skipping
- [docs/QLoRA.md](docs/QLoRA.md) — QLoRA / 4-bit training
- [docs/Inference-Solvers.md](docs/Inference-Solvers.md) — Inference solvers reference
- [docs/Configuration.md](docs/Configuration.md) — Full configuration reference
- [docs/FAQ.md](docs/FAQ.md) — Frequently asked questions
