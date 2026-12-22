# TODO & Roadmap

This file tracks the implementation progress for DiffusionBlocks++.
Canonical file is `TODO.md` (uppercase). A lowercase `todo.md` duplicate was
tracked with identical content; on case-insensitive filesystems the two names
are one file and divergence is silent — remove the lowercase duplicate on a
case-sensitive checkout (`git rm todo.md`).

Status legend: `[x]` implemented & tested · `[#]` partial (notes inline) ·
`[ ]` not started / blocked on external resources (noted inline).

**Everything implementable without a GPU, a cluster, or a new dependency is
done or in flight, except the trunk features named as open below** (e.g. the
Phase 26 MoVA/Engram modules and 22.2 self-conditioning in the ViT trunk,
which are not hardware gaps). What cannot be done here is listed under
[Remaining](#remaining-requires-external-resources) with the specific blocker.

## Roadmap (updated 2026-12-16)

Phases 1–25 and 28–33 have landed on the integrated branch
(`local/integrated-20261129`); Phases 26, 27 and 32 are tracked in the table
below (partially) and have no dedicated sections yet — this document jumps
from Phase 31 to Phase 33. Newer subsystems (NCM, cheat/codegen_eval,
defaults/gates, student/router, alien, teacher, corpus) are indexed after
the Quality-gate table:

| Phase | Scope | Source | State |
|---|---|---|---|
| 25 Hybrid attention, rotary positions, decode state, routing state, router diagnostics, cost model | `routing.rs`, attention modes and rotary positions in the LM trunk, a unified decode state, the `hybrid` certificate group (16) | issue #3 steps 1, 3, 4; issue #4 B2, B5–B6, D1; issue #5 §4–5 | landed: d10d321 (see Phase 25 below) |
| 26 Attention modes, hierarchical MoVA, Engram, long-term memory | `hybrid.rs` attention-mode schedules (full / linear / sliding / retrieval / learned) and `mtp_steps` in the LM loss (landed as Phase 25); still to build: MoVA value experts as shared base + low-rank deltas, and a memory module (n-gram Engram, Titans-lite associative memory) — target CLI `lm train --attention kda:3,dsa:1 --mova-spec --engram --long-memory` | issues #2, #3 steps 2, 6, 7; #4 B2–B4, C10 | partial: attention modes landed as Phase 25 (`hybrid.rs` schedules) and MTP heads as `mtp_steps` in the LM loss; the MoVA value-expert trunk and the Engram/long-term-memory module are **not** built — `cost::value_experts_cost` prices MoVA and `routing::RouterKind::Value` names it, but no layer executes it. Those two stay open below |
| 27 Adaptive MTP, token-level exits, compute policy | `mtp.rs` (offset heads, speculative decoding with exact rollback), token-level early exits with self-verification, `PolicyPlanner` over the existing beam, `lm generate --speculative --exit-threshold --policy` | issue #3 steps 5, 8, 9; #4 C3, C8, C9, D2 | mostly landed: MTP offset heads in the LM loss (`mtp_steps`), greedy-exact speculative decoding (`LanguageModel::generate_speculative`, `dblocks lm generate --speculative`, certificate `speculative_decoding_emits_the_greedy_sequence`), token-level halting (`adaptive.rs` / loop graph). Open: sampling-based (non-greedy) speculative verification and a learned `PolicyPlanner` |
| 32 Latent reasoning and LM substrate gaps | persistent latent state with sequential and parallel refinement, progress objective, calibrated verifier, span semantics, LayerNorm conditioning ablation, rotary positions, unified inference state, experiment verdicts and the negative-result ledger, the falsification harness | issue #5 all sections; #4 C4–C8, D3, D6 | partial: rotary positions and the unified decode state landed (Phase 25), persistent latent refinement is the geometric student (`student.rs`, `vecread.rs`) with its cached generation, and experiment verdicts are Phase 28. Open: the progress objective and calibrated verifier as LM-training terms |
| 33 Geometric reasoning over a learned Riemannian geometry | `geometry.rs` (dual-stream reasoner, `MetricField`, geodesic attention, certified attractor relaxation, block-diffusion objectives, synthetic geometric-QA corpus), `geomkernel.rs` (the exact rational kernel), the `geom` certificate group (18) | issue #5 §2–3, §6; #4 D4–D5 | landed: see Phase 33 below |

Each of those adds its certificate group (identity at tolerance 0 when the
mechanism is off, the mechanism's own invariants on the real code path), its
docs page, and its `Status` paragraph here. After they land: this file and
`README.md` consolidated, `docs/Claims.md` rows, then one status comment per
GitHub issue (#1–#5) mapping every requested item to shipped / GPU-blocked /
out of scope; #2 and #3 close (every remaining item is a GPU experiment with
its harness in place), #1, #4 and #5 stay open because their definition of
done is GPU evidence.

What no phase can deliver on this hardware is in
[Remaining](#remaining-requires-external-resources): every quality number
behind the mechanisms, distributed training, native bf16, pretrained-weight
loading, long-context evaluation.

## Phase 1: Core DiffusionBlocks (Original Paper Port)

- [x] **1.1** Port ViT baseline (image classification)
- [x] **1.2** Port DiffusionBlocks training loop
- [x] **1.3** Port EDM noise schedule and loss
- [x] **1.4** Port data loading — CIFAR-100 binary (`cifar.rs`) and Tiny
      ImageNet (`tinyimagenet.rs`) both on the shared fixed-record reader
      (`rawdata.rs`), in-memory or streaming, fixture-tested. Tiny ImageNet
      needs a one-off JPEG→raw conversion (`tinyimagenet::CONVERTER`) since the
      crate carries no image codec.
- [x] **1.5** Port checkpointing and logging — content-addressed checkpoints
      (`checkpoint.rs`, save + load + `latest_in_dir`) and append-mode JSONL
      metrics (`logging.rs`). The JSONL schema is W&B-compatible; a hosted-W&B
      client stays out (network-free crate).
- [ ] **1.6** Reproduce CIFAR-100 results (baseline ViT) — *blocked: GPU hours*
- [ ] **1.7** Reproduce CIFAR-100 results (DiffusionBlocks) — *blocked: GPU hours*
- [ ] **1.8** Reproduce Tiny ImageNet results — *blocked: GPU hours*

**Status**: Core port complete, both datasets loadable; reproduction runs
pending hardware. Measured at CPU smoke scale (2026-12-16): 800 steps at
batch 64 with uncertainty weighting on the official CIFAR-100 train split
reaches **2.0%** test accuracy on the first 1000 test records (20 steps:
1.1%, chance 1.0%) — above chance, far from reproduction quality. The
convergence-length runs (1.6–1.8) remain GPU-blocked.

## Phase 2: Parallel Depth Denoising

- [x] **2.1** Parallel trajectory configuration — `MultiBlockConfig` / `Strategy`
- [x] **2.2** Parallel denoising trajectory — span execution via
      `DblockClassifier::denoise_span`
- [x] **2.3** K-block joint sampling — `Strategy::Parallel{k}` per window
- [x] **2.4** Fork-reconverge protocol — windows re-converge through the shared
      latent between spans
- [x] **2.5** Gradient routing (only active blocks) — inherent: gradients only
      flow through executed span layers
- [x] **2.6** Overlapping sigma windows — extended windows via `gamma`
- [x] **2.7** Cross-fork training (non-adjacent block pairs) —
      `ConsistencyWeights::cross_fork` samples a pair `(i, j)` with `j >= i+2`
      and trains the joint span against the sequential composition of the same
      blocks, which is exactly the property `Strategy::Parallel` relies on
- [x] **2.8** Integration with training loop — `--objective consistency`
- [ ] **2.9** Benchmark K=1 vs K=2 vs K=3 on CIFAR-100 — harness shipped
      (`dblocks bench` reports time, model calls and layers executed per
      strategy); *quality comparison blocked: needs a trained model*
- [ ] **2.10** Document optimal hyperparameters — after 2.9

**Status**: Mechanisms and benchmark harness complete; quality numbers pending
hardware.

## Phase 3: Consistency Training

- [x] **3.1** Boundary consistency loss (`consistency.rs`)
- [x] **3.2** Self-consistency loss (different noise levels)
- [x] **3.3** Trajectory consistency loss
- [x] **3.4** Integrated with multi-block inference (`multi_block.rs`)
- [x] **3.5** Weight scheduling (constant / linear / cosine)
- [ ] **3.6** Ablation: consistency weight sweep — *blocked: GPU*
- [ ] **3.7** Ablation: boundary vs self-consistency — *blocked: GPU*
      (`ConsistencyWeights::boundary_only` / `none` exist for the sweep)

**Status**: Implemented; ablations pending hardware.

## Phase 4: Inference Solvers

- [x] **4.1** Euler solver (`solver.rs`)
- [x] **4.2** Heun solver (2nd order)
- [x] **4.3** DDIM solver (ancestral `eta`, variance-preserving split)
- [x] **4.4** DPM-Solver++ (2nd order multistep, published coefficients)
- [x] **4.5** DPM-Solver++ (3rd order) — exact-kernel exponential integrator
- [x] **4.6** Solver factory/selection (`SolverKind::parse` / `all`)
- [x] **4.7** Solver benchmark — `dblocks bench` sweeps every solver against
      every strategy; convergence order is separately certified against
      closed-form solutions in `verify.rs`
- [x] **4.8** Integrated into inference pipeline — a single `SolverState`
      drives `solve()`, `sample_multi_block` and the distillation teacher

**Status**: 5 solvers, order-certified, benchmarked.

## Phase 5: Flow Matching

- [x] **5.1** Rectified flow objective (`flow::flow_matching_loss`)
- [x] **5.2** OT path (straight-line conditional path)
- [x] **5.3** Linear sigma schedule (`t ~ U(0,1)`, `xt = (1-t)x0 + t·x1`)
- [x] **5.4** Training loop integration (`--objective flow`)
- [ ] **5.5** Compare with EDM objective across tasks — *blocked: GPU*

**Status**: Objective, sampler and trainer shipped.

## Phase 6: MoE Routing

- [x] **6.1** Top-K router (`moe::TopKRouter`, renormalized gates)
- [x] **6.2** Expert MLP pool (`ExpertPool` / `MoELayer`)
- [x] **6.3** Load balancing loss (Switch-style auxiliary, bounds certified)
- [x] **6.4** Noise-aware router — the router is conditioned on the adaLN
      vector, which is a pure function of sigma
- [x] **6.5** Integrate MoE blocks into DiffusionBlocks trunk —
      `ViTDiTConfig::moe` / `MoeTrunkConfig` replaces every n-th layer's MLP;
      the balance loss is summed over the executed span and added to the
      objective (`--moe-every`)
- [ ] **6.6** Benchmark: 1/2/4/8 experts — *blocked: GPU*

**Status**: Layer, trunk integration and losses tested.

## Phase 7: Block Distillation

- [x] **7.1** Teacher/student setup (`distill.rs`, teacher detached)
- [x] **7.2** Trajectory distillation — teacher takes N substeps, student one
- [x] **7.3** KL distillation with temperature and the `T²` correction
- [x] **7.4** Hard-label term
- [x] **7.5** Training-loop integration (`--objective distill --teacher ...`)
- [x] **7.6** QLoRA students — `quantize_module` produces a quantized student
      that distils against the full-precision teacher
- [ ] **7.7** Distillation quality study — *blocked: GPU*

**Status**: Implemented; the self-distillation identity is unit-tested.

## Phase 8: Adaptive Depth

- [x] **8.1** Halting probability module (`adaptive::HaltingHead`)
- [x] **8.2** Adaptive depth controller — confidence-driven span widening *and*
      narrowing in `Strategy::Adaptive`
- [x] **8.3** Depth regularization (expected-depth / ponder cost)
- [x] **8.4** Block skipping policy — cumulative-probability early exit
- [x] **8.5** Inference-pipeline integration — `Strategy::Adaptive` plus the
      loop graph's halting-driven ACT mixture
- [ ] **8.6** Benchmark quality vs expected depth — harness shipped
      (`SamplingStats::layers_executed` / `mean_span_width`); *quality blocked: GPU*
- [x] **8.7** Visualize block usage patterns — `ExecutionTrace::usage_histogram`
      and `SamplingStats::spans` record what actually ran

## Phase 9: QLoRA / Quantization

- [x] **9.1** NF4 quantization (`quantize::Nf4Tensor`, blockwise absmax)
- [x] **9.2** Double quantization of the per-block scales
- [x] **9.3** LoRA adapters (`LoraAdapter`, identity at init)
- [x] **9.4** QLoRA linear layer + adapter merging (`QLoraLinear`)
- [x] **9.5** Whole-model quantization (`quantize_module`, skip lists)

**Status**: Error bound, exact-zero and identity-at-init all certified.

## Phase 10: Multi-Block Denoising

- [x] **10.1** Sequential denoising (`Strategy::Sequential`)
- [x] **10.2** Parallel denoising K blocks (`Strategy::Parallel`)
- [x] **10.3** Hybrid strategies (`Strategy::Hybrid`)
- [x] **10.4** Adaptive dynamic K (`Strategy::Adaptive`)
- [x] **10.5** Quality-gated denoising (`Gated` + `quality.rs`)
- [x] **10.6** Precision denoising (mixed precision) — `precision.rs` emulates
      bf16/f16 exactly (RNE, subnormals, overflow) and `PrecisionPolicy` runs
      high-sigma windows coarse and low-sigma windows in f32. Emulation models
      representation error faithfully but is *not* a speedup; a native cast
      swaps in at `Precision::round_scalar` once a backend offers one.
- [x] **10.7** Benchmark all strategies — `dblocks bench`

## Phase 11: Hybrid Loop Graph Dynamic Transformers

- [x] **11.1** Dynamic graph construction (`loopgraph::LoopPlanner`)
- [x] **11.2** Skip / loop-back / early-exit / budget decisions
- [x] **11.3** Learned skip connections (zero-initialized, identity at init)
- [x] **11.4** Confidence-based early exit (`snr_confidence`, scale-invariant)
- [x] **11.5** Integration — `LoopGraph::x0_estimate` has the same signature as
      the fixed-depth predictor, so it plugs into `solver::integrate`

**Status**: Termination, budget and partition-of-unity are certified
invariants, not assumptions.

## Phase 12: Quality Gate

- [x] **12.1** MSE check (`quality::evaluate`)
- [x] **12.2** Cosine similarity check
- [x] **12.3** Confidence threshold
- [x] **12.4** Gradient norm check — wired into the training loop, which skips
      (rather than clips) a step whose global gradient norm is pathological
- [x] **12.5** Per-layer quality gates — `LayerGates` with per-block overrides,
      `LayerGates::tightening` for monotonically stricter low-sigma blocks, and
      a per-block `GateLedger`
- [x] **12.6** Batch filtering for bad samples (`filter_indices`, gate masks)
- [x] **12.8** Quality verification at **every phase of training**
      (`TrainingChecks` / `StepVerdict` / `TrainingHealth`): preflight
      certificates before step 0, finite-loss check, gradient-norm gate,
      finite-parameter check after the optimizer step, and periodic
      re-verification of the live model. Per-block health (mean loss, gradient
      range, rejection rate, dead-block detection) is reported at the end of
      every run.
- [ ] **12.7** Ablation: thresholds — *blocked: GPU*

## Phase 13: I/O & Performance

- [#] **13.1** io_uring data loading — the measurable goal (fewer syscalls per
      batch) is delivered by positional reads + run coalescing in
      `rawdata::StreamingSplit`. True `io_uring` submission needs an external
      crate and is deliberately not vendored.
- [x] **13.2** Async checkpoint saving (`save_content_addressed_async`)
- [x] **13.3** Batched syscall optimization — sampled indices are sorted and
      contiguous records coalesce into one `pread`; a 16-record contiguous span
      costs one syscall, asserted by test
- [x] **13.4** Zero-copy data transfer — records land in reusable buffers and
      convert straight to `f32`; steady-state batching allocates nothing
- [x] **13.5** Performance profiler (`profile.rs`, exact percentiles)
- [#] **13.6** io_uring benchmark — `StreamingSplit::reads_issued` exposes the
      syscall count the optimization targets; a native io_uring comparison
      depends on 13.1.

## Phase 14: Mathematical Foundation

- [x] **14.1–14.5** Every load-bearing identity is stated as a theorem and
      checked as a residual against a tolerance in `verify.rs`
- [x] **14.6** Numerical verification — 504 / 504 certificates across 46 emitted groups at the 2026-12-16 green gate (`build/gate.json`), run by
      `dblocks verify` (non-zero exit on failure) and by the test suite

**Status**: See [Quality gate](#quality-gate) below.

## Phase 15: Production Features

- [x] **15.1** Mixed precision (bf16) — see 10.6; emulated exactly, native cast
      pending backend support
- [x] **15.2** Gradient checkpointing (`--grad-checkpointing`)
- [ ] **15.3** Distributed training (DDP) — *blocked: cluster hardware*
- [ ] **15.4** DeepSpeed — *N/A outside PyTorch*
- [ ] **15.5** FSDP — *blocked: cluster hardware*
- [x] **15.6** W&B logging — append-mode JSONL in a W&B-compatible schema;
      hosted client intentionally excluded (network-free crate)
- [x] **15.7** Model checkpointing — save, load, and `--resume` (with or
      without a path; bare `--resume` picks the newest in `--out-dir`)
- [x] **15.8** Inference API — `infer::InferenceEngine` (batching, top-k,
      accuracy, per-batch profiling) and `dblocks infer`. An HTTP server is out
      of scope: it would add a network dependency tree this crate avoids.

## Phase 16: Tests & Documentation

- [x] **16.1** Unit tests for model components (vit, dblock, sigma, stats)
- [x] **16.2** Unit tests for parallel trajectory (span selection, cost)
- [x] **16.3** Unit tests for solvers (order, exactness, published formulas)
- [x] **16.4** Unit/integration tests for flow matching
- [x] **16.5** Unit tests for MoE (top-1 exactness, gate partition, bounds)
- [x] **16.6** Unit tests for adaptive depth (exit boundaries, ponder range)
- [x] **16.7** Multi-block denoising — full strategy x solver matrix
- [x] **16.8** Unit tests for quality gate (including per-layer monotonicity)
- [x] **16.9** Unit tests for hybrid loop graph (termination, budget, ACT mass)
- [x] **16.10** Integration test for training
- [x] **16.11** Integration test for inference
- [x] **16.12** Wiki docs — `docs/Home.md`, `Training-Guide.md`,
      `Inference-Guide.md` and `Configuration.md` rewritten against the real
      CLI; new `docs/Quality-Gate.md`; every feature page now opens with an
      accurate "In this repository" block naming the module, types, flags and
      any deliberate deviation from the design spec
- [x] **16.13** Example scripts — `dblocks` subcommands double as examples

## Phase 17: Applications & Demos

- [ ] **17.1–17.4** Gradio/Colab/blog/video — out of scope for this Rust
  repository (different artifact types).

## Phase 18: Mixture of Specialized Micro Experts

Boxes of small specialized experts — a `coding` box holding a Rust expert, a
Python expert and a secure-code expert; a `cybersecurity` box holding its own
specialists — with a queryable index above every box so an inference engine can
route **without loading weights**.

- [x] **18.1** Expert identity and metadata (`expert_index.rs`: `ExpertSpec`,
      `BoxSpec`, `ExpertEntry`, `BoxEntry`, `ExpertKind`, `WeightLocator`)
- [x] **18.2** The index itself — `ExpertIndex`, JSON round trip, structural
      validation, `render()`. **No Burn dependency**, so an external routing
      service can depend on it alone
- [x] **18.3** Two-level router (`mosme::HierarchicalRouter`): box router plus
      one expert router per box, ragged box sizes supported
- [x] **18.4** Gate composition `g(i, j) = g_box(i) * g_expert(j | i)`, both
      levels renormalized so the product is a distribution by construction
- [x] **18.5** Hierarchical balance loss — box-level Switch loss plus a
      *gate-weighted* expert level, aggregated as a convex combination over box
      traffic shares. Weighting matters: a box the router never selects must
      contribute nothing
- [x] **18.6** Disabled experts via a `-inf` routing mask. `exp(-inf - max)` is
      exactly `0.0`, which is what makes adding an expert a bit-exact identity.
      The mask is a `Param<Tensor>` rather than a `Vec<bool>` because Burn gives
      `bool` module fields an `EmptyRecord` and they would not persist
- [x] **18.7** Trunk wiring — `FeedForward::Hierarchical`,
      `ViTDiTConfig::mosme`, `MosmeTrunkConfig`, `--mosme-spec/--mosme-every`
- [x] **18.8** Hot swap — `grown()` widens routers and boxes while preserving
      existing weights bit-exactly; new experts arrive disabled
- [x] **18.9** Index emission from a live module, written next to the
      content-addressed checkpoint and keyed by its hash
- [x] **18.10** CLI — `dblocks experts init | list | validate`
- [x] **18.11** Certificates (`mosme` group, 20 at the 2026-12-16 gate)
- [x] **18.12** Selective freezing and training modes (`TrainingMode`,
      `TrainableSet`): specialist (one expert trainable), router (experts
      frozen), experts (routers frozen), joint. Built on
      `GradientsParams::from_params` plus `burn::module::list_param_ids`.
      `test_specialist_training_moves_only_its_own_expert` takes a real
      optimizer step and asserts the siblings stay bit-identical. Documented
      hazard: `ParamId` does **not** survive `load_record`, so the set must be
      rebuilt after any resume
- [x] **18.13** Adapter site (`MosmeAdapterBank`) — experts as LoRA deltas over
      one shared frozen `Linear`, reusing `quantize::LoraAdapter`. A rank-8
      adapter on 256x128 costs 3072 parameters against 32768 dense.
      `MosmeAdapterBank::quantized` composes it with NF4 for full QLoRA.
      `merged_for` folds a routing decision into one dense weight, asserted
      equal to the factored form
- [x] **18.14** Model site (`MosmeEnsemble`) — whole micro-models mixed in
      *probability* space, so the `model` convex-hull certificate keeps holding.
      Real sparse dispatch: `forward_sparse` never evaluates an unselected
      specialist, and matches `forward_dense` bit-for-bit. Each specialist is
      indexed with its own `WeightLocator::checkpoint`
- [ ] **18.15** Benchmark box/expert counts — *blocked: GPU*

**Status**: All three expert granularities ship — MLP sub-layer, LoRA adapter,
and whole micro-model — sharing one router, one balance loss and one manifest.

## Phase 19: Language Modeling

The crate is an image classifier today: attention is fully bidirectional with no
mask parameter, sequence length is fixed at `num_patches + 1`, the only
`Embedding` is indexed by a rank-1 *class label* tensor, and the output is
`[batch, num_labels]` with no sequence axis. An LM path is new work, not a flag.

- [x] **19.1** Byte-level tokenizer (`tokenizer.rs`) — 256 byte tokens plus
      `<bos>/<eos>/<pad>`, no new dependency. Specials sit *above* the byte
      range so a token id is exactly its byte and a corpus stays readable with
      `xxd`. Lossless by construction on any input, binary included
- [x] **19.2** Pre-tokenized corpora (`corpus.rs`) — a flat little-endian `u16`
      file with no header, the same fixed-stride shape `rawdata.rs` uses, so any
      window is one seek and a corpus larger than memory costs no more per batch
      than one that fits. In-memory and streaming readers are certified to
      return identical windows. A truncated file is rejected rather than read
      with every token after the damage shifted
- [x] **19.3** Causal mask (`vit::causal_mask`, `ViTDiTConfig::causal`), added
      to the *scores* before the softmax so a masked position contributes
      exactly zero — masking probabilities afterwards would leave the
      denominator polluted by the future
- [x] **19.4** Token embedding and a **structurally** tied head: logits are
      `h @ E^T` against the embedding table itself, so there is no output
      projection to drift and the vocabulary is paid for once
- [x] **19.5** Next-token cross-entropy (`LanguageModel::next_token_loss`) with
      padding excluded from the denominator, not merely zeroed
- [x] **19.6** Generation (`generate`, greedy and top-k, reproducible from the
      caller's seed) **and the KV cache** (`lm::KvCache`, `forward_cached`,
      `generate_cached`): `O(n)` per token instead of `O(n^2)`. Not a
      speed-for-accuracy trade — a causal model's keys and values at position
      `i` depend only on tokens up to `i`, so the cache can only reproduce what
      a recompute would. Certified against full recompute under several
      chunkings, and end to end on the emitted tokens. Past the context window
      it stops rather than sliding: dropping the oldest cached positions would
      invalidate every position embedding after them
- [x] **19.7** Block-wise spans carry over — `forward_span` mirrors
      `denoise_span`, so gradient routing works on the LM path unchanged
- [x] **19.8** MoSME on the LM trunk — the same `DbLayer` is reused, so expert
      boxes, balance losses and spans all apply without a second implementation
- [x] **19.9** Certificates (`lm` group): lossless tokenizer round trip, causal
      attention leaking *exactly* nothing backwards, an untrained tied head
      starting at `ln(vocab)`, and top-1 sampling equalling greedy decoding
- [ ] **19.10** Benchmarks — *blocked: GPU*

**Status**: Done except the GPU benchmarks. A causal LM trains (exercised end to
end by `integration_a_language_model_trains_on_a_corpus`: tokenize, stream
windows, take AdamW steps, loss falls), streams a corpus, generates with a KV
cache, and decodes with lookahead — reachable from `dblocks lm`. Loading pretrained Llama/Mistral-class weights stays out of scope — it needs safetensors/GGUF
parsing and a real tokenizer, i.e. dependencies this crate has deliberately
avoided. **Measured convergence (2026-12-16)**: the 1.32M-param trunk above
trained on the 361M-token scale corpus (streaming, admission waived and
recorded) reaches held-out NLL **0.754** (1.087 bits/token) after 6000 steps
≈ 6.1M tokens seen once — from 5.53 untrained — with the full curve in
`docs/Claims.md`. Convergence-length quality-per-FLOP comparisons remain
the GPU harness items below.

## Phase 20: Loss Reduction and Convergence

Motivated by a measurement from this repository's own runs: block 2 shows a mean
loss of **1909.8** against block 0's **13.4**, a ~140x imbalance driven entirely
by the EDM weight `w(sigma) = (sigma^2 + sigma_d^2)/(sigma sigma_d)^2` exploding
near `sigma_min`. That is expected from the objective, but it means the blocks
are not receiving comparable gradient scales.

- [x] **20.1** Learning-rate schedule (`schedule::LrSchedule`): constant,
      warmup+cosine, warmup+plateau. `--lr-schedule`. Certified never to exceed
      its peak and to decay monotonically after warmup
- [x] **20.2** Gradient accumulation (`GradientAccumulator`, `--accumulate`),
      averaging rather than summing so the learning rate survives a change in
      the accumulation count
- [x] **20.3** Gradient clipping (`clip_gradients`, `--clip-norm`). A complement
      to the skip gate, not a replacement: clipping rescales a merely-large
      step, the gate discards a pathological one
- [x] **20.4** EMA of weights (`schedule::Ema`, `--ema-decay`), with bias
      correction so the early shadow is usable rather than stuck on its
      initialization
- [x] **20.5** Uncertainty-weighted per-sigma loss (`reweight::UncertaintyWeighting`,
      `LogVarianceHead`, `--uncertainty`). The loss becomes
      `exp(-l)*L + l` with `l = logvar(sigma)`; the `+ l` term is what stops the
      head buying a smaller number by claiming more uncertainty, since the
      objective in `l` alone is minimized at `l = ln L`. **At that optimum the
      gradient is that of `log` loss, which is invariant under `L -> c*L` for
      any per-sigma constant** — so the 140x imbalance cannot reappear under a
      different weighting convention. The head is zero-initialized (an exact
      no-op at step 0) and lives *outside* the model record, so enabling it
      still writes checkpoints an unmodified build can load
- [x] **20.6** Importance sampling of sigmas (`reweight::SigmaImportanceSampler`,
      `--importance-bins`): equal-probability CDF bins proposed in proportion to
      the observed loss, each sample carrying its `p/q` weight so the estimator
      stays unbiased. The uniform-mixture floor is not optional — a starved bin
      is not merely unvisited, its importance weight explodes, so the floor
      bounds the worst weight at `1/smoothing`
- [x] **20.7** Per-block loss normalization (`LossScales`,
      `--normalize-block-loss`), equalizing on the *geometric* mean because the
      imbalance spans orders of magnitude and an arithmetic mean would be pinned
      to the largest block
- [x] **20.8** Certificates (`optim` group): accumulation over `k` steps equals
      one `k`x batch step *and* fires on exactly that cadence; the EMA
      coefficients sum to 1 and the blend never leaves the interval its inputs
      span; no schedule exceeds its peak, the ramp is non-decreasing and the
      decay non-increasing; the uncertainty objective is stationary and minimal
      at `ln L`; its gradient scale is 1 for every loss magnitude; the
      importance estimator is unbiased and its worst weight is bounded by the
      smoothing floor

**Status**: Done. Every item ships and the properties are certified rather than
asserted.

Measured on 400 CPU steps, 3 blocks, same seed, identical block visit counts:
`--uncertainty 1.0` cut absolute gradient magnitudes ~16x across every block and
took block 2's gradient-gate rejections from 5 (4.3%) to 0. Blocks 0 and 1 —
whose raw losses are within 1.5x — closed from a 2.5x gradient ratio to 1.24x.
Block 2 did **not** close (18x to 41x): 400 steps is not enough for the head to
track a loss 40x larger than its neighbours while that loss is still moving.
The theory says the ratio goes to 1 at the head's optimum; this run does not
reach it, and it is recorded that way rather than rounded up.

What is *not* claimed: that either reweighting improves final accuracy on this
crate's datasets. That needs GPU runs long enough for convergence to mean
something.

## Phase 23: MoE Routing Quality

Motivated by a literature review of MoE training pathologies and by this
repository's own MoSME runs, which showed 5 gradient-gate rejections in 400
steps with `max |g|` reaching **8.2e4**.

- [x] **23.1** Router z-loss (`moe::router_z_loss`, `--z-level`, ST-MoE default
      `1e-3`), applied at both levels of the hierarchy. It penalizes the
      **log-sum-exp**, not the logits, because that is what bounds the largest
      one: `max_e x_e <= logsumexp <= max_e x_e + ln E`. Computed in the shifted
      form — the naive `exp().sum().log()` overflows to `+inf` exactly where the
      loss is needed. A width-1 router is charged **nothing**: a softmax over one
      element is 1 whatever the logit is, so that logit steers nothing
- [x] **23.2** Balance-weight annealing (`schedule::BalanceSchedule`,
      `--balance-schedule anneal`), geometric because the useful range spans two
      decades and a linear ramp spends almost all its steps near the top. Holds
      the weight high while routing *collapse* is the risk, then decays it once
      every expert is alive and the pressure only costs specialization
- [x] **23.3** Certificates (`moe` group): the log-sum-exp sandwich bound; the
      z-loss is exactly the squared distance of the log-sum-exp from zero (so a
      row of `E` equal logits is optimal at `-ln E`, not at 0); and a per-row
      constant shift leaves every routing probability unchanged while the z-loss
      registers it — which is *why* logit drift needs its own term
- [x] **23.4** Global-batch load balancing — Zhu et al., *Demons in the Detail*
      (2501.11873): computing the balance loss per **micro-batch** pushes the
      router to spread tokens evenly *within each batch*, which actively
      **inhibits expert specialization**. The Switch loss is now split into its
      halves (`moe::switch_loss_parts`): the load fraction `f` is an arg-max
      with no gradient, so *where* it is measured is a free choice, and
      `--balance-scope global` measures it over a window of the last
      `--accumulate` micro-batches (`schedule::GlobalLoad`) while `p` stays this
      micro-batch's. Certified: a window of one is the fused loss **bit for
      bit**, and two micro-batches routed entirely to different experts cost
      `E` each alone but `E/2` over the window. Flat MoE only: a MoSME trunk
      weights each box's term by its own gate, which one window per layer
      cannot express, and the run refuses the combination rather than
      approximating it
- [x] **23.5** Loss-free bias balancing — DeepSeek (2408.15664): a per-expert
      bias added to the routing logits **only when choosing** the top-k, never
      in the gate values, and moved by `±rate` per step against the observed
      load with **no gradient** (`TopKRouter::nudge_balance_bias`,
      `--bias-balance-rate`), so load balancing stops competing with the task
      loss for the router's weights. The mutation goes through `&mut` accessors
      on the crate-visible layers rather than a path-parsing `ModuleMapper`,
      which would have had to align record paths with a second ordering
      convention. Certified: a zero or uniform bias is a bitwise identity, a
      bias steers selection without touching a selected expert's gate, one nudge
      moves each bias by exactly the rate, growth widens it with zeros. One
      hazard written down in the code: Burn zips an `Option` field with its
      record, so a bias missing on either side of a checkpoint load comes back
      as `None` — the trainer re-attaches zeros after every load
- [x] **23.6** Routing entropy diagnostics — two normalized entropies per layer
      (`moe::RoutingStats`): **load entropy** over the top-1 expert usage (low =
      collapse) and **per-token routing entropy** (low = confident, specialized
      routing). They can disagree, and the disagreement is the whole diagnostic:
      balanced load with *high* per-token entropy is precisely the 23.4 failure
      mode, and it is invisible in the balance loss. The per-layer load,
      probability mass and entropy now leave the forward pass on the device
      (`vit::RouterAux::layers`), reach the JSONL log, the LM metrics and the
      end-of-run per-block table (`load H` / `token H`), and are certified to
      read as specified — including the disagreement case — and to match a host
      recomputation from the router's own probabilities

**Status**: Done. The first two items shipped early — **and neither helped**,
which is worth recording as plainly as a success; the last three shipped once
the plumbing existed, and their measurement is below the original table.

400 steps, 3 blocks, seed 42, MoSME with 2 boxes / 5 experts on every second
trunk layer. All runs visited the blocks identically (138 / 145 / 117):

| Configuration | mean loss | rejected | block 2 mean \\|g\\| | block 2 peak \\|g\\| |
|---|---|---|---|---|
| MoSME baseline (`--z-level 0`) | 482.90 | 5 | 2.44e3 | 8.19e4 |
| `--z-level 1e-3` | 494.76 | 5 | 2.36e3 | **7.03e4** |
| `--z-level 1e-3 --uncertainty 1.0` | **136.34** | **0** | **1.90e2** | **9.53e3** |

**This table replaces an earlier one that was measured with the z-loss reaching
the objective at 1% of its setting** (see the `mosme.rs`/`vit.rs` row in the bug
table). At full strength the conclusion is narrower than "moves nothing":

The z-loss **does** do its job: block 2's peak gradient falls 14% (8.19e4 to
7.03e4), which is precisely what a stabilizer is for. It is simply not the
binding constraint here — the five gate rejections survive it, because the gate
is firing on the EDM weight `w(sigma)` diverging in block 2, not on router logit
drift. Phase 20's uncertainty weighting is what addresses that, and does:
3.5x lower loss, 13x smaller gradients, every step accepted.

The mean-loss column is not a clean comparison across the first two rows: with
`z_level > 0` the z term is itself part of the reported loss, so some of the
482.90 -> 494.76 rise is the term being counted rather than the model being
worse. The gradient columns are the fair comparison.

So: a real but small effect on the thing it targets, and no effect on the thing
that was actually failing. Router logit drift is a slow failure mode, and 400
CPU steps from random initialization is nowhere near enough for it to bite; the
certificates show the term behaves as specified. It is insurance, correctly
priced at `1e-3`, against something that has not happened yet.

**23.4-23.6 measured** (400 steps, 3 blocks, seed 42, `--uncertainty 1.0`;
the MoSME runs use 2 boxes / 5 experts on every second trunk layer with
`--z-level 1e-3`, the flat-MoE runs 5 experts top-1 on every second layer
with `--accumulate 2`; "end" is the mean of the last five logged steps, the
entropies are the 23.6 diagnostics normalized by `ln E`):

| Configuration | CE at end | load H (end) | token H (end) | min / max expert load (end) |
|---|---|---|---|---|
| A: MoSME baseline | **1.809** | 0.898 | 0.967 | 0.106 / 0.363 |
| B: A + `--bias-balance-rate 1e-3` (23.5) | 1.843 | **0.931** | 0.964 | 0.115 / **0.317** |
| C: flat MoE, `--balance-scope micro` | 1.914 | 0.894 | 0.983 | 0.106 / 0.340 |
| D: C with `--balance-scope global` (23.4) | 1.917 | 0.666 | 0.967 | 0.021 / 0.546 |

Read plainly, one seed each: the loss-free bias does what DeepSeek says it
does — the busiest expert's share drops from 36% to 32% and the load entropy
rises from 0.90 to 0.93 — at a cross-entropy within noise of the baseline
(1.84 vs 1.81; a single-seed difference of that size is not a result either
way). Global-batch balancing behaves exactly as its certificate says and as
Zhu et al. intend: with the window over two micro-batches the per-micro-batch
load entropy *falls* (0.89 to 0.67, one expert down to 2% of a micro-batch)
because the constraint no longer forbids micro-batches from specializing, and
the cross-entropy is unchanged (1.917 vs 1.914). Whether that freedom buys
quality is a GPU question (`Remaining`); at this scale it buys nothing and
costs nothing. Token entropy stays above 0.96 in every run — the routers are
not collapsing, which is the only thing 400 CPU steps can show. The
balance-loss column is not comparable across A/B and C/D (different trunks),
and the earlier "rejected" column of runs C and D read 50% only because the
summary counted every pending accumulation micro-batch as a rejection; that
accounting is fixed in the same commit as this paragraph, and no step in any
of the four runs was actually rejected by a gate.

## Phase 21: Next-Step and Path Prediction

Predict the best next step and evaluate candidate future paths, rather than
always taking the greedy one. Two planners sharing scoring primitives — not
forced into one abstraction, because the state spaces genuinely differ.

- [x] **21.1** Step-value model scoring a candidate next step. On the diffusion
      side the value is the confidence of the x0 estimate at the sigma the
      candidate departs from, less the compute the span costs; on the language
      side it is the model's own log-probability, which makes the model its own
      verifier and keeps this a decoding change rather than a training one
- [x] **21.2** Candidate generation over (sigma, span, step size) —
      `TrajectoryPlanner`, with the sigma ratios and span widths as the
      candidate set and a **progress term in log-sigma**. Without it the planner
      takes the smallest jump available every time (the most accurate single
      step is always the shortest) and never reaches `sigma_min`. Log-sigma
      because that is the coordinate the solvers integrate in
- [x] **21.3** Short-horizon rollouts under a compute budget
      (`DblockClassifier::sample_planned`). Rolled-forward latents are addressed
      by the path that produced them, so a deeper level is scored from where its
      hypothesis actually lands. `Budget` is checked *before* each model call,
      not after: truncating afterwards bounds the bookkeeping, not the compute
- [x] **21.4** Beam search over trajectories (`planner::Beam`), generic over the
      step type so the two planners share one search and one set of guarantees.
      Only paths at the **same** expansion level are ever compared — score
      deltas accumulate, so a partially expanded level would otherwise always
      look better (log-probabilities) or always worse (costs) purely because it
      is shorter. A level the budget cuts short never decides the outcome
- [x] **21.5** LM lookahead decoding (`generate_lookahead`), with prefix caching
      across the beam's shared continuations and a `LookaheadStats` report of
      forward passes per emitted token
- [x] **21.6** Certificates (`planner` group): the budget is never exceeded,
      under any (budget, depth, width) and against an `expand` that ignores its
      allowance; depth 0 is exactly the greedy policy; `beam(1)` reproduces
      greedy step for step and score for score; only the first step of a plan is
      committed; every planned step lowers sigma and none undershoots
      `sigma_min`; and lookahead actually defeats a myopic trap in both planners

**Status**: Done. `dblocks sample --planned` plans the trajectory;
`dblocks lm generate --lookahead N` plans the tokens. The step-value model is
heuristic rather than learned — a *learned* value head is the natural next step
and would need training data this repository does not have.

## Phase 22: Accuracy Improvements

Techniques that raise accuracy *after* training, without touching the weights.
Each has an exact identity setting, and each identity is certified — so a
mis-set knob degrades to the un-improved baseline rather than to garbage.

- [x] **22.1** EMA evaluation weights — `train` returns the shadow when
      `--ema-decay` is set, so evaluation uses the averaged weights rather than
      whichever point the last step happened to land on
- [ ] **22.2** Self-conditioning — **deliberately not built.** Feeding the
      previous x0 estimate back as conditioning only helps a model *trained*
      with it; bolted on at sampling time it degrades results. Doing it properly
      needs a new projection inside `vit.rs`, which adds a parameter to the
      module record and therefore cannot load an existing checkpoint. That cost
      is the reason it is still here rather than shipped half-done
- [x] **22.3** Test-time compute scaling (`accuracy::ScalingCurve`), reported by
      `dblocks bench` over both step counts and planner depths. The Pareto
      frontier is certified to be exactly the undominated set, and the marginal
      accuracy per extra layer is printed — the number a budget is actually set
      from. "More compute is more accuracy" holds up to a point; measuring is
      the only way to know where
- [x] **22.4** Solver and strategy ensembling (`accuracy::Ensemble`,
      `sample_ensemble`, `dblocks sample --ensemble`): probability mean, logit
      mean, and plurality vote. Returns probabilities, because a vote has no
      logit scale and a mean of distributions is not the softmax of anything
- [x] **22.5** Guidance-scale analogue (`accuracy::Guidance`,
      `--guidance`/`--guidance-rescale`). Scale 1 returns the conditional
      estimate **bitwise** rather than computing `u + 1*(c - u)`, which is equal
      only in exact arithmetic — and the result feeds an ODE step, where the
      lost bits would compound
- [x] **22.6** Logit normalization (`accuracy::LogitNorm`): temperature, L2, and
      standardization. Certified never to move the arg-max, which is exactly why
      it is worth having — `Strategy::Adaptive` and the quality gates threshold
      on confidences whose scale is an artifact of how large the trained logits
      happen to be, so a threshold tuned on one checkpoint means something else
      on the next. Label smoothing is a *training* change and is not here
- [ ] **22.7** Learned step-value head for the planner *(follows 21.1)* —
      *blocked: needs trained models to generate the value targets*

**Status**: Five of six shipped, plus a new item. 22.2 is the one deliberate
omission and its cost is written down above.

---

## Phase 24: Negative Supervision for Code

Ordinary next-token training has one signal: *make the corpus more likely*.
Every `except: pass` in the training data is therefore a lesson in writing
`except: pass`. This phase adds the other half of the signal: a rule set names
the idioms that should **not** be learned, every token that belongs to one is
labeled, and the loss charges the model for the probability it assigns to those
tokens instead of rewarding it.

- [x] **24.1** Rule language and built-in rules (`antipattern.rs`): a rule is a
      *context* pattern that is matched but never penalized and a *body* pattern
      that is matched **and** penalized -- for `except:\n    pass` nothing is
      wrong with `except:`, the failure is choosing `pass` after it. Patterns are
      matched by a small backtracking engine (literals, classes, `\s \w \d`, word
      boundaries, greedy quantifiers; no groups or alternation -- an unescaped
      `(` is a parse error, not a silent literal), over **token ids**, so a
      special token ends every match and no rule can span two documents.
      24 built-in rules across 4 categories (`error-swallowing`, `broad-catch`,
      `suppressed-diagnostics`, `hardcoded-secret`) for Python, Rust, Go, Java,
      JS/TS, C-family and language-agnostic secrets; every rule carries the
      examples and counterexamples it is certified against, and `RuleSet` is
      plain `serde` JSON with **no Burn dependency**
- [x] **24.2** Labels on disk (`corpus.rs`): a `book.labels` sidecar holding one
      `u8` per token in the same index space as `book.bin`, read with the same
      one-seek window, plus `book.labels.json` naming the categories and their
      penalty weights so a corpus can be trained on without the rule set that
      produced it. Labels are computed over the whole corpus *before* windows
      are cut, so a match straddling a window boundary is still found. A sidecar
      of the wrong length is refused: it was made from a different corpus, and
      every label after the first divergence would land on the wrong token
- [x] **24.3** The objective (`lm.rs`): Welleck et al.'s unlikelihood
      `-log(1 - p)` on labeled targets, **not** a negative weight on the
      cross-entropy -- `w * log p` is unbounded below and one impossible bad
      token would dominate the batch; `-log(1 - p)` is 0 when the pattern is
      gone and floored at `-ln(eps)`. A charged target is *removed* from the
      likelihood term (charging and rewarding one token is a tug of war, not a
      signal); with `alpha = 0` nothing is removed and the objective is the plain
      loss bit for bit while `p(bad)` is still measured
- [x] **24.4** `train::train_lm` / `LmTrainConfig` / `LmTrainReport`: the LM
      training loop, reporting `p(bad)` at the first and last step whether or
      not it is charged -- which is how a plain run is shown to *learn* the
      anti-patterns rather than merely tolerate them
- [x] **24.5** CLI: `dblocks lm tokenize --label`, `lm label`, `lm scan`
      (findings with line numbers), `lm rules` (export or `--check` a rule
      file), `lm train --penalty`
- [x] **24.6** Certificates (`antipattern` group, 7): every rule matches its
      examples and none of its counterexamples; labels come back on the same
      tokens through both readers; zero weights or zero alpha reproduce the
      plain loss bit for bit; the unlikelihood term is 0 at `p = 0`, `ln 2` at
      `p = 1/2` and `-ln(eps)` at `p = 1`; the objective recomputed from the raw
      logits with each target in exactly one sum; and, on the real optimizer, a
      penalized step ends with the flagged tokens **strictly less probable** than
      the plain step from the same weights, while the plain step raises them
- [#] **24.7** Code-quality signals (`codequality/`): per-language lexical and
      structural scores, a `WindowFilter` (keep / down-weight / drop) and a
      `QualityRegularizer` that pulls the loss toward a target score, with 7
      certificates. Composes with 24.3 as three independent knobs. *Partial*:
      the external-analyzer dimension shells out to `clippy`/`ruff`/`eslint`
      behind the `codequality-external` feature and is unmeasured; without the
      feature a configured analyzer is now refused by name (and contributes
      no dimension) instead of being silently skipped
- [#] **24.8** Quality coder (`quality_coder/`, `docs/Quality-Coder.md`):
      Task/Prompt/Patch contract, JSONL adapters for CodeReviewer, SWE-bench and
      Code-Feedback, and an eval harness, wired as `dblocks qcoder`
      (`dataset|render|synthetic|eval`, gold-target self-check included).
      *Partial*: the data/eval side is shipped and certified; training or
      serving the refiner model itself remains external (a Python pipeline),
      by design

**Status**: Done. Measured end to end by
`integration_negative_supervision_unlearns_error_swallowing`: a corpus in which
every handler swallows its error is trained on twice from one initialization and
one window sequence. The plain run **learns** the anti-pattern -- `p(pass | except:)`
rises above 0.25 -- and the charged run drives it more than 20x lower while its
loss on the clean tokens still falls, and its greedy continuation after `except:`
is no longer `pass`.

One thing the measurement corrected: the unlikelihood gradient scales with `p`,
so for the first few dozen steps generalization from `try:` raises `p(bad)`
faster than the charge lowers it (0.004 -> 0.018 at step 30) before the charge
takes over. "One penalized step lowers `p(bad)`" was therefore a certificate
that failed at residuals near 1e-3 depending on the initialization; the
comparative claim that *is* true to first order for any initialization --
the penalized step ends below the plain step -- replaced it.

What is *not* claimed: that lexical rules find every instance of an idiom, or
that unlearning 24 idioms makes a model write good code. The rules are a
reviewable, extensible floor; a learned detector would be the next step and
needs labeled data this repository does not have.

## Phase 25: Hybrid Attention, Positions and Routing State

The first of the multi-axis LM phases issues #2-#4 ask for: a language
trunk whose attention is a **schedule** rather than a switch, positions that
do not bound the sequence, the decode state each mode needs, one routing
state every router can read, and the locality diagnostics that decide
whether expert residency is worth building. Every mechanism is additive: the
defaults are the Phase 19 trunk bit for bit.

- [x] **25.1** Attention modes (`hybrid.rs`): `Dense` (the control),
      `Sliding{window}` (the last `w` positions), `Retrieval{top_k}` (every
      score computed, only the `k` best values read), `Linear` (causal linear
      attention with the `elu + 1` feature map and a `(S, z)` recurrent
      state), `Learned` (a per-layer softmax mixture of dense and linear, the
      one mode that adds a parameter: a zero-initialized `[2]` logit). An
      `AttentionSchedule` assigns one per layer and parses every form the
      comparison needs -- `3:1`, `2:1@sliding64`, `LLLD`, one mode per layer
      -- so 1:1, 2:1, 3:1, 4:1 and learned schedules are one flag apart.
      Non-dense modes are causal only; the image trunk refuses them
- [x] **25.2** Positions (`PositionKind`): the learned table, **rotary**
      (queries and keys rotated by absolute position, so a score depends only
      on distance and any offset is valid), or none. Under rotary or none the
      LM has no position table and no context bound: cached decoding runs
      past `context`, and with sliding or linear layers the state stays
      bounded however far it goes (issue #5, item 4)
- [x] **25.3** Per-layer decode state (`LayerState`, replacing the Phase 19
      key/value cache): keys and values, a window's tail with the absolute
      position of its oldest key, the linear `(S, z)`, or both;
      `KvCache::resident_floats` reports the footprint
- [x] **25.4** Routing state (`routing.rs`): `r_l = tanh(W_h LN(h_l) + W_r
      r_{l-1} + b)` per token, updated from each layer's input and appended to
      every router's input -- flat MoE, MoSME box and expert routers, and the
      value-expert router of Phase 26 -- through `--routing-state s`. Bounded,
      per pass, and absent at width 0
- [x] **25.5** Common router report: `RoutingStats` gains a `RouterKind`
      (FFN, value, attention mode, depth, branch) so every axis reports
      through one interface (issue #4, D1)
- [x] **25.6** Routing-locality diagnostics: **token stability** (adjacent
      positions, within a sequence, choosing the same top-1 expert) and
      **layer agreement** (this layer's top-1 matching the previous routed
      layer's), in the JSONL log and the end-of-run table. The numbers that
      decide issue #4's B7 -- residency/paging only if locality is high --
      and that the routing state is meant to raise
- [x] **25.7** Cost model (`cost.rs`): active parameters, FLOPs, keys read
      and decode-state floats per token, per layer and per trunk, counted
      from the shapes; `lm train` prints it, `lm bench` records it. On a CPU
      backend every mode is executed densely, so wall-clock measures the
      backend; the quality-per-active-FLOP axis is read from these counts
- [x] **25.8** CLI: `lm train | generate | merge --attention --positions
      --routing-state --window --retrieval-k`; a checkpoint's recorded
      architecture is reloaded from its training state, so a model is decoded
      as the trunk it was trained as; `lm bench --axis attention | positions
      | routing` (28.6 extended per axis, as promised)
- [x] **25.9** Certificates (`hybrid` group, 16): an all-dense schedule is
      the Phase 19 trunk bit for bit; a window or a retrieval set covering
      the sequence is dense bit for bit; the linear recurrence equals the
      masked form; rotary scores depend only on distance; every mode decodes
      from its state exactly as it recomputes, under every position kind and
      several chunkings; rotary decoding continues past the table and matches
      a full recompute there; the routing state is bounded, carries history
      and costs nothing when off; the locality diagnostics read as specified.
      Plus `integration_hybrid_schedules_and_routing_state_train_end_to_end`

**Status**: Done as mechanisms. `dblocks lm bench --axis attention` on the
tiny model, 2 CPU steps, one seed: the six schedules land within 0.005 of
each other in loss (all ~5.48, i.e. untrained) at counted costs of 6.96e4
(sliding8, linear) to 7.78e4 (learned) FLOPs per token against dense's
7.37e4 -- which says only that the plumbing runs and what each mode costs.
Whether any schedule, position kind or routing state buys quality per FLOP
is UNKNOWN and listed as such in `docs/Claims.md`; the harness is the bench
axis on a GPU.

## Phase 28: Reproducibility and Audit

Issue #1 asked for a research-grade audit: every claim classified, every
number traceable to the machine, build, data and seed that produced it, and
the training state complete enough to reproduce a run. The GPU experiments it
lists stay blocked; the protocol and the state they need do not.

- [x] **28.1** Training-state checkpoints (`checkpoint::TrainState`): beside
      every model file the trainer writes a `.state/` directory with
      `state.json` (step, seed, the host RNG serialized whole, the config as
      JSON, the build's git revision / rustc / Burn version, a sha256 of the
      dataset, and a sha256 of every file), the AdamW record, the EMA shadow
      and the uncertainty head with its optimizer. `--resume` restores all of
      it, **verifies every hash first** and refuses a corrupted file or a
      different dataset by name; a model with no state beside it still resumes
      weights-only and says so. The host RNG is `ChaCha12Rng` (serde), and the
      **device** RNG is reseeded every step from `(seed, step)` -- it is a
      process-wide global, so snapshotting the host RNG alone could never have
      made a resume exact. Certified end to end: six steps equal three plus a
      resumed three **bit for bit** in weights, EMA shadow and logged losses,
      with EMA, the uncertainty head, importance sampling, loss normalization
      and dropout on; the same for `train_lm`
- [x] **28.2** Experiment records (`experiment.rs`): environment (host, CPU,
      OS, git revision, compiler, Burn version, profile), config, seeds,
      **every raw trial** with warm-ups flagged rather than dropped, and a
      summary with the 95% **t**-interval -- the interval three to thirty
      repeats justify, not the normal one. Records are appended to JSONL that
      is never truncated. `dblocks bench --warmup --json` writes one per
      solver x strategy and per scaling point and prints the interval in its
      table; `dblocks experiment show | compare` reads them back. Certified
      (`experiment` group): the interval is exactly `t s/sqrt(n)` around the
      mean, more trials narrow it, the median is the middle element, and the
      t table is monotone and bounded by the normal quantile
- [x] **28.3** Sweeps as a protocol (`sweep.rs`, `dblocks sweep --grid`):
      every cell trained once per seed from an otherwise identical
      configuration, one record per cell with the per-seed final losses as
      trials and every per-seed outcome kept; records land as each cell
      finishes so an interrupted sweep keeps what it did. The GPU comparisons
      the roadmap lists -- `K`, learning rate, consistency weight, overlap,
      objective, expert counts, balance scope -- are each one invocation
- [x] **28.4** Error-propagation audit (`audit.rs`, `dblocks audit
      propagation`): per block, the local loss at the window midpoint, the
      boundary mismatch with the next block's `x0` estimate on the same latent,
      a finite-difference sensitivity proxy `||H(z+e) - H(z)|| / ||e||` for the
      block's one-step map, and the downstream amplification -- the product of
      the later blocks' sensitivities -- plus the end-to-end cross-entropy and
      accuracy. This is the measurement Proposition 5 assumes and never had
- [x] **28.5** Claims register (`docs/Claims.md`) and mathematical corrections:
      every claim classified VERIFIED / PLAUSIBLE / REJECTED / UNKNOWN with its
      evidence or its harness. Theorem 4's statement now matches its own proof
      (`(sum sqrt(delta))^2 <= BM sum delta`, not `sum delta`) and states the
      Lipschitz assumption it silently used; Theorem 5 is a proposition
      *given* per-block Lipschitz constants with `L ~ 1` marked heuristic;
      Theorem 6 is relabeled a heuristic -- the strong-convexity rate does not
      apply to a neural loss, and the "K x speedup" is an open experiment;
      Theorem 7 keeps its proof and gains the note that it bounds agreement by
      accuracy, not the reverse. Every default hyperparameter is listed as
      untuned
- [x] **28.6** `dblocks lm bench`: the tiny model trained a few steps per
      trunk variant (dense, MoE, MoE with loss-free bias) with the loss per
      seed and the milliseconds per step recorded. Extended per axis as the
      Phase 25-27 mechanisms land

**Status**: Done. What it does *not* do is run the GPU experiments; what it
does is make each of them a command whose output carries its own provenance.

## Phase 29: Multi-Source Training

Everything a run learns from, and how much, should be a weight: several
datasets or corpora, several teachers, a model to learn *against*, and
averaged checkpoints as a start.

- [x] **29.1** Dataset mixtures and composites (`mix.rs`): repeatable
      `--dataset` / `--corpus` with weights; a **mixture** draws each batch's
      source by weight from the host RNG (so it is resumable), a **composite**
      slices every batch by weight exactly (largest-remainder apportionment).
      Image sources must share image size and label count; corpora keep their
      own labels, with zero penalty weight on windows from unlabeled ones.
      Per-source batches, samples and mean loss in the JSONL, the state and the
      end-of-run table; every source's hash in the training state
- [x] **29.2** Multi-teacher distillation: image trunk (`distill_step_multi`:
      weighted mean of the teachers' substep latents, weighted mixture of their
      softened distributions, single-teacher path unchanged bit for bit) and
      language model (`KL(mixture || student)` at temperature, added to the
      corpus loss), `--teacher` repeatable on both
- [x] **29.3** Negative teacher (`LanguageModel::negative_proposals`): a frozen
      checkpoint's arg-max where it is at least `--negative-confidence` sure
      becomes a charged token unless it equals the corpus target, with the
      bounded unlikelihood term; composes with labeled negatives
- [x] **29.4** Checkpoint merging (`merge.rs`, `dblocks merge`, `dblocks lm
      merge`): parameter-wise weighted average with traversal-order pairing and
      a shape check, the parents' hashes in the result's state
- [x] **29.5** Certificates (`multisource` group, 12): mixture shares follow
      the weights; composite slices are exact; a single-source mix is the
      plain corpus; the teacher mixture of one is its own softened
      distribution and every mixture is a distribution; the probability-target
      KL agrees with the logit-target KL; a negative teacher below its
      confidence is the plain loss bit for bit, never contradicts the corpus,
      and its step ends below a plain step; self-distillation is zero; merging
      is the identity on equal inputs and linear otherwise

**Status**: Done. Whether any of it improves a real model is a GPU question;
the mechanisms are certified and every run records its sources.

## Phase 30: Cyber Policy -- Blockers, Refusals and Approvals

Modelled on an approval program: capabilities in named scopes are blocked by
default, a blocked request is refused **before any forward pass**, and a
signed approval lifts the scopes it names for its holder. Blockers are added
and removed without retraining; the refusal can also be trained into the
weights. No compliance with any organization's criteria is claimed -- this is
a mechanism such a program can adopt.

- [x] **30.1** `policy.rs`: `Policy` (blockers with `antipattern`-syntax
      patterns on the prompt, the output or both, each with a scope and a
      refusal; a revocation list; the id of the signing key), `Grant`
      (an `Approval` -- id, scopes, issued, expiry, note -- plus its
      HMAC-SHA256 under a `Key`), `gated_generate` (refuse before the model,
      prepend the approval marker when a grant lifts the scope, replace an
      output that trips an output blocker), `refusal_documents`, and a starter
      policy with three cyber scopes. HMAC-SHA256 is built on the crate's
      `sha2` and checked against RFC 4231
- [x] **30.2** CLI: `dblocks lm policy init | list | add-blocker |
      remove-blocker | check | revoke`, `dblocks lm approvals issue | verify`,
      `dblocks lm generate --policy --key --grant`
- [x] **30.3** Training the refusal: `dblocks lm refusal-corpus` writes
      `prompt + refusal` for every blocked prompt and `marker + prompt +
      answer` when an answer is supplied, tokenized for `lm train`, so the
      weights learn to refuse the bare request and comply with the approved
      one; mixable with any corpus through Phase 29
- [x] **30.4** Certificates (`policy` group, 5): the HMAC matches RFC 4231;
      a grant signed by another key, edited, expired or revoked fails by name;
      a blocked prompt never reaches the model, a covering grant lifts it with
      the marker, a foreign scope does not, and an output blocker replaces the
      output; removing a blocker allows exactly its prompts; the policy JSON
      round-trips. Plus an end-to-end test against a real model and a trained
      refusal corpus

**Status**: Done as a mechanism. Whether a trained refusal holds up under
adversarial prompting is a GPU-scale evaluation this repository cannot run;
the gate holds regardless of the weights.

## Phase 31: Direction Ablation and Negative Training for Every Model

After mlabonne's abliteration: a behaviour direction is the normalized
difference of mean residual-stream activations between a target and a
baseline prompt set at one layer. Remove it from the weights, project it out
at inference, or penalize it during training -- the last being negative
supervision for any model whose hidden states can be read.

- [x] **31.1** `ablation.rs`: `Direction` (JSON, per-layer separation
      recorded), `extract` / `best`, `orthogonalize` (every weight that
      *writes* the residual stream -- attention `dense`, MLP and expert
      `fc_out`, token and position embeddings -- has each row projected off
      the direction; readers are untouched), `project_out`,
      `projection_penalty`; `LanguageModel::hidden_states`,
      `residuals_at_last_position`, `forward_ablated`, `layer_gates`. The
      trunk's residual adds are adaLN-gated, so a writer inside layer `l` is
      projected off `normalize(g_l ⊙ d)` -- the direction it can actually
      write -- not off `d`
- [x] **31.2** Training with the direction: `--direction dir.json
      --direction-weight` adds `lambda * mean((h_L . d)^2)` at the
      direction's layer to the LM loss, composable with labeled negatives
      and the negative teacher; `direction_projection` in the logs
- [x] **31.3** Negative supervision for the image trunk:
      `DblockClassifier::training_step_negative` charges per-sample negative
      labels with `-log(1 - p_k)`; `--synthetic-negatives p
      --negative-penalty` relabel a fraction of every batch and charge it;
      sweep key `negatives`
- [x] **31.4** CLI: `dblocks lm direction | ablate | direction-score
      [--ablated]`; `docs/Direction-Ablation.md`
- [x] **31.5** Certificates (`ablation` group, 14): the extracted direction
      separates its sets; after ablating the real model no residual writer
      has a component along the gate-scaled direction (tolerance from the
      arithmetic); ablating twice on an axis changes no bit; inference
      ablation removes the direction from every layer; weight 0 is the plain
      loss bit for bit; a penalized step ends below a plain step; a zero
      negative charge costs nothing; the charge is bounded by `-ln eps`; a
      charged image step ends below a rewarded one; plus the five Heretic
      claims of 31.6
- [x] **31.6** Heretic mode (github.com/p-e-w/heretic): `heretic.rs` --
      per-component trapezoid kernels over layers and fractional direction
      indices, weighted gate-aware orthogonalization, a phrase-list
      `RefusalDetector`, first-token KL against the original, a seeded
      TPE-like sampler with the Pareto front kept, every trial recorded;
      `dblocks lm heretic` decensors a checkpoint, `dblocks lm train
      --heretic-target --heretic-baseline` makes the decensored model the
      run's final checkpoint. Certified: the kernel is a trapezoid, identity
      parameters touch nothing and self-KL is 0, an integer index is that
      layer's direction, the best is never worse than any trial, the
      detector matches its phrases

**Status**: Done as a mechanism, end to end on a tiny model (the
integration test extracts a direction from a trained model, ablates it,
trains with the penalty, and runs a three-trial Heretic search). Whether
removing a direction removes a behaviour in a real model, and whether
Heretic's search finds the refusal/KL trade-off it finds on large models,
are UNKNOWN here (GPU-scale evaluation); the gate of Phase 30 is the
control that holds regardless.

## Phase 33: Geometric Reasoning over a Learned Riemannian Geometry

The other policy to scale: instead of earning answers from depth and data, the
model builds an explicit geometric description of a scene — entities as
points in a learned Riemannian space, relations as metric distances — and
answers by *relaxing* that description into an attractor basin, a fixed point
of an explicit energy reached by a certified descent. The learned parameters
shape the landscape; the reasoning is fixed geometric dynamics whose depth and
precision are inference-time knobs. A deterministic exact kernel stands beside
the model as proof: the model proposes, the kernel proves.

- [x] **33.1** `geometry.rs` — `GeometricReasoner` over two coupled streams: a
      symbolic one (`scene_len - 1` byte tokens, no position table: the fixed
      scene layout *is* the position system) and a geometric one (`slots`
      concept points pooled from the scene's chunks). Each block redraws the
      landscape from the refined symbolic stream, so the two descriptions stay
      two views of one recursive trajectory
- [x] **33.2** `MetricField`: a learned Riemannian metric `G = L Lᵀ` with `L`
      lower-triangular and a positive diagonal *by construction* (the strictly
      lower part and `log(diag)` are the parameters), so `G` is positive
      definite for any weights the optimizer can reach; every distance in the
      module is computed under it
- [x] **33.3** `geodesic_attention`: softmax over the *negative* metric
      distance, so attention weights are relations read from the learned
      geometry rather than arbitrary learned logits; learned temperature
- [x] **33.4** Certified attractor relaxation: `E = Σ‖z−c‖²_G + λΣ‖z−z‖²_G`
      descended by `z ← z − 2ηG((z−c) + λ(Kz−Σz))` with `η` from the
      closed-form Lipschitz bound `L = 2(1+2λK)σ_max(G)²` (`σ_max` by power
      iteration, inflated 10%). Monotone decrease and convergence are
      certificates, not assumptions; the report carries energy, displacement
      and converged-step count beside the loss
- [x] **33.5** Block-diffusion objectives (`--objective answer | diffusion`):
      the framework's own scheme applied to the geometric latent — per-block
      sigma windows, EDM preconditioning at the window's scale, boundary
      consistency at the shared sigma between adjacent blocks, and the
      sigma-weighted answer CE. `generate --diffusion` denoises from pure noise
      into the scene's basin
- [x] **33.6** Synthetic geometric-QA corpus generator (`generate_corpus`,
      `GeomMeta`): fixed-width scenes over the five question kinds
      (nearest, farthest, direction, inside, collinear) with balanced y/n
      answers, plus the aligned batch sampler and a JSON sidecar so the
      trainer and evaluator agree on scene alignment
- [x] **33.7** `geomkernel.rs`: the exact rational kernel. `Q` makes
      `1/3 + 1/6 = 1/2` an identity rather than a rounding accident; the
      graph saturates its facts through deduction rules to a fixed point, each
      derived fact carrying the rule that derived it; `falsify` hunts
      randomized counterexamples, refusing premises it cannot sample rather
      than reporting a vacuous pass
- [x] **33.8** MoSME readout: boxes of specialized expert heads (one per
      question kind) with two-level sparse routing over the *selected* logits.
      `--moe-boxes 0` is the certified identity setting
- [x] **33.9** CLI: `dblocks geom data | train | eval | generate` (+ `solve`,
      `counterexample` for the kernel, which never load a model), with the
      `--backend cpu|wgpu --device discrete:N` dispatch shared with the
      language trunk. `eval --refine-sweep` measures the depth scaling curve:
      accuracy against relaxation depth on the *same* weights
- [x] **33.10** Certificates (`geom` group, 18): the five kernel claims
      (rationals exact where floats are not, exact intersection, degenerate
      figures refused, rules derive with certificates and saturate,
      falsification rejects and survives correctly) and the three geometric
      ones (metric positive definite by construction, attention rows are
      distributions, energy descent monotone under the certified step)
- [x] **33.11** Integration tests: the reasoner trains on the generated corpus
      and its answer loss falls; the block-diffusion objective trains and
      denoises. `docs/Geometric-Reasoning.md`
- [x] **33.12** The readout routes through the real `mosme::HierarchicalRouter`
      (`route_on_tokens = false`; the query state is the router input) instead
      of a hand-rolled duplicate: composed gates inherit the partition-of-unity
      certificate, the balance loss is `HierarchicalGates::balance_loss` with
      the z-loss carried separately at its own level, and
      `geom/readout_inherits_mosme_invariants` pins the disabled-expert
      identity in the geom model. The expert heads stay local. Geom
      checkpoints from before the rewire no longer load (record layout)
- [x] **33.13** `--augment M` on `geom data`: M similarity copies per scene
      (rotation + translation + uniform scale; `direction` gets translation +
      scale only, its answer being an absolute compass bearing), labels
      recomputed on the grid and mismatches rejected. Found and fixed the
      inside/collinear render-before-overwrite label bug (bug table). Pinned
      by `geom/augmentation_preserves_labels`
- [x] **33.14** Matched-depth transformer baseline (`geombaseline.rs`):
      `num_blocks × refine_steps` pre-norm layers, same embedding/hidden, no
      position table, same corpus/batching/optimizer/held-out split, scored by
      the same `answer_ce`. `dblocks geom baseline` trains it;
      `geom eval --baseline` prints the side-by-side with both parameter
      counts. `docs/Geometric-Reasoning-Flaws.md` catalogues every known flaw
      with its disposition

**Status**: Done as a mechanism, end to end on a tiny model, and measured on
the GPU (RTX 3060, wgpu). With the MoSME-rewired readout on the label-fixed
uniform corpus (8192 scenes, 3000 answer-objective steps): held-out **0.2920**
(4.7× chance), router healthy (load H ~0.99). The matched-depth transformer
baseline (33.14) at equal budget and parameter count scores **0.3115** — the
"relaxation beats a matched-depth transformer" claim is REJECTED at this
scale (Claims.md), open at larger budgets. The depth sweep is flat past the
trained depth (0.2969 / 0.2920 / 0.2998 / 0.2891 at depths 1–4) with low
agree-with-depth-1 (0.29): depth reshuffles *which* scenes are right without
increasing how many. Stratification + 2× similarity augmentation bought no
generalization at this scale (0.2949 cross-evaluated vs 0.2920). The
pre-rewire demo numbers were trained on the corpus before the
inside/collinear label fix (bug table) and are superseded; their checkpoints
no longer load. The kernel proves regardless of the weights.
**CPU replication (2026-12-16)**: identical protocol (8192 scenes seed 7,
3000 steps, defaults) on CPU with a fully held-out eval corpus (seed 99,
1024 scenes): reasoner **0.2695** at depth 2 (**0.3047** at depths 3–4 on
the refine sweep) vs baseline **0.2949** — same direction as the GPU run on
an independent split, so the REJECTED-at-this-scale verdict now has two
replications; depths 3–4 match the baseline within noise at 1.5–2× the
refine compute.


## Mutation testing the gate

A certificate that recomputes a formula proves the formula, which was never in
doubt. The `--accumulate` bug shipped past a unit test *and* a certificate for
exactly that reason: the test asserted an optimizer-step count and the
certificate validated the averaging identity in f64, neither touching the code
that discarded `k-1` of every `k` gradients.

So the suite was audited the only way that settles it — by breaking the
implementation and checking whether the gate notices. Nine small, plausible
defects, each applied alone:

| Mutation | Before | After |
|---|---|---|
| DPM++2M ratio sign flipped | caught | caught |
| Block routing returns a constant | caught | caught |
| Switch loss drops its `* E` factor | **survived** | caught |
| Importance weight inverted to `q/p` | **survived — and no test caught it either** | caught |
| `UncertaintyWeighting::apply` drops `+ l` | **survived** | caught |
| Guidance ignores its scale | caught | caught |
| `round_scalar` becomes the identity | **survived** | caught |
| z-loss penalizes logits instead of the log-sum-exp | caught | caught |
| EMA drops its bias correction | **survived** | caught |

Five of nine survived. The inverted importance weight survived **all 310 unit tests as well** (the suite size at the time of the sweep; it is ~2k tests now — see Test inventory) — it would have biased every reweighted training run in the
worst possible direction, amplifying the proposal's bias instead of removing it,
with nothing in the repository able to tell.

Every survivor had the same shape: the certificate reimplemented the claim
instead of calling the code. The fixes were correspondingly mechanical —
`balance_loss_bounds` now calls `weighted_switch_loss`, the uncertainty
certificate calls `apply`, the importance certificate calls `sample` and checks
the weight attached to each draw, and the EMA certificate reads
`effective_decay` instead of recomputing the ramp.

Two findings that only a mutation sweep would surface:

- **The precision bound was one-sided.** "Relative error at most `2^-p`" is
  satisfied perfectly by rounding that does nothing. There is now a certificate
  that a value needing more significand bits than the format holds is actually
  changed — and that the tensor path used in sampling agrees with the scalar
  path the bound was measured on, bit for bit.
- **Tolerances moved when the checks became real.** `accumulation` went from
  `1e-12` to `1e-6` and the uncertainty objective from `1e-9` to `1e-6`, because
  gradients and `apply` run in f32 while the formulas they replaced ran in f64.
  A tolerance that tight was evidence the certificate was not touching the code.

The sweep script lives outside the repository; re-running it is a matter of
applying each mutation, running `cargo test && dblocks verify`, and restoring.

## Quality gate

`dblocks verify` runs a suite of numerical certificates. Each one states a
theorem, measures a **residual** that is zero exactly when the theorem holds,
and compares it against a tolerance derived from the arithmetic rather than
from current behaviour. The command exits non-zero on any failure, and
`cargo test` runs the same suite.

| Group | Certified |
|---|---|

> This table is **not exhaustive**: `verify::GROUPS` (`src/verify.rs`) names
> 43 groups (also deltanet, geomfusion, qwennet, cheat, codegen_eval,
> vecread, tokenblocks, cohort, routing, router, ncm, ncm-decode, alien,
> alienset, integrity, datasel, merge, lowrank, second-opinion, defaults).
> Run `dblocks verify` for the live list; do not hand-maintain counts here.
| `schedule` | Endpoints, CDF-uniform spacing, window tiling, and that the training-time sigma sampler and the inference-time block router are mutual inverses |
| `preconditioning` | The EDM identity `D(z) = x` for an exact denoiser; `c_in²(σ²+σ_d²) = 1`; `w(σ)·c_out² = 1` |
| `stats` | `erf + erfc = 1`; `norm_ppf ∘ norm_cdf = id`; scipy reference values |
| `solver` | Closed-form exactness; kernel moments vs quadrature; interpolation nodes; observed order of convergence; ancestral variance preservation |
| `precision` | Relative error ≤ 2⁻ᵖ; rounding idempotence |
| `quantize` | NF4 error ≤ half the widest level gap; exact zero; LoRA identity at init |
| `loopgraph` | ACT weights are a partition of unity; the budget is hard under adversarial signals |
| `moe` | Gates are a distribution; the balance loss lies in `[1, E]` on the diagonal; `max_e x_e <= logsumexp <= max_e x_e + ln E`; the z-loss is the squared distance of the log-sum-exp from zero; a per-row shift moves the z-loss but no routing probability; routing entropies read as specified, including the balanced-but-hedging case; reported statistics match a host recomputation; a load window of one is the fused loss bit for bit and a two-batch window allows cross-batch specialization; a zero or uniform selection bias is a bitwise identity, a bias steers selection not gates, and one nudge moves each bias by exactly the rate |
| `mosme` | Two-level gates compose into a distribution; one box reduces *exactly* to flat MoE; adding a disabled expert is bit-identical; a `-inf` mask gives an exactly zero gate |
| `lm` | Tokenization is lossless; causal attention leaks *exactly* nothing backwards; an untrained tied head starts at `ln(vocab)`; top-1 sampling is greedy decoding; the KV cache matches full recompute under every chunking, and cached decoding emits identical tokens |
| `hybrid` | An all-dense schedule is the Phase 19 trunk bit for bit; a window or retrieval set covering the sequence is dense attention bit for bit; linear attention's recurrent state equals its masked form; rotary scores depend only on distance; every mode decodes from its state exactly as it recomputes, under every position kind; rotary decoding continues past the table and matches a full recompute; the routing state is bounded, carries history and costs nothing when off; token stability and layer agreement read as specified |
| `antipattern` | Every rule matches its examples and none of its counterexamples; labels follow tokens through both readers; zero weights or zero alpha reproduce the plain loss bit for bit; the unlikelihood term is 0 at `p = 0` and bounded at `p = 1`; the objective recomputed from the logits with each target in exactly one sum; a penalized optimizer step ends strictly below the plain step, which raises `p(bad)` |
| `codequality` | A regularizer at strength 0 is an exact zero; the identity filter policies keep every window at weight 1; analyzers are pure functions of the source; the geometric mean collapses on a zero dimension; a *configured* external analyzer without its feature is refused by name (contributing no dimension) while an unconfigured one is a no-op; down-weights lie in the closed interval |
| `planner` | The budget is never exceeded, even against an `expand` that ignores its allowance; depth 0 *is* the greedy policy; `beam(1)` reproduces greedy exactly; only a plan's first step is committed; planned sigmas fall monotonically without undershooting; lookahead defeats a myopic trap |
| `optim` | Accumulation over `k` steps equals one `k`x batch and fires on that cadence; the EMA is a convex combination that never extrapolates; the LR schedule is bounded, its ramp monotone; the uncertainty optimum is `ln L` and its gradient scale is 1 for every loss magnitude; importance sampling is unbiased with weights bounded by the smoothing floor |
| `experiment` | A record's 95% interval is the t interval on the mean; more trials narrow it; the median is the middle element; the t table is monotone and bounded by the normal quantile |
| `policy` | HMAC-SHA256 matches RFC 4231; tampered, foreign-key, expired or revoked grants fail by name; a blocked prompt never reaches the model and a covering grant lifts it with the marker; removing a blocker allows exactly its prompts; the policy JSON round-trips |
| `multisource` | Mixture shares follow the weights; composite slices are exact; a one-corpus mix is the plain corpus; a teacher mixture of one is its own softened distribution and every mixture is a distribution; the probability-target KL agrees with the logit-target KL; a negative teacher below its confidence is the plain loss bit for bit, never contradicts the corpus, and its step ends below a plain step; self-distillation is zero; merging is the identity on equal inputs and linear in its weights |
| `accuracy` | Guidance at scale 1 is bitwise identity and affine in the estimates elsewhere; every logit normalization preserves the arg-max; ensembles emit distributions and N copies of one member are that member; the scaling frontier is exactly the undominated set |
| `model` | Softmax partition; `x0` inside the label-embedding convex hull; unit-norm embeddings; DiT zero-init |
| `autodiff` | Finite-difference gradient check on the distillation loss; Gibbs' inequality |

Two caveats stated plainly: these are numerical checks to a tolerance, not
machine-checked proofs, and a certificate only covers what it measures. The
suite is designed so that a regression in any identity the implementation
rests on surfaces as a *named* failure rather than as slightly worse accuracy
months later — which is how the `erf`/`erfc` crossover bug in this repository
was found.

### Verification during training

The same discipline is applied inside a run, because block-wise training fails
quietly: a step trains one block, so a dead block or a poisoned parameter stays
hidden in the aggregate loss for a long time. Each phase is checked separately
and reports separately.

| Phase | Checked | On failure |
|---|---|---|
| `preflight` | Schedule, preconditioning and statistics certificates | **Abort before step 0** |
| `loss` | The loss is finite | Reject the step |
| `gradients` | Global gradient norm within `[1e-8, 1e4]` | Reject the step |
| `parameters` | Every parameter still finite after the optimizer step | **Abort the run** |
| `periodic` | `verify::model_health` against the live weights | Log and record |

Preflight and the parameter check are fatal on purpose: training against a
broken schedule wastes the whole run, and a NaN in the weights poisons every
step after it. The others reject and continue — intermittent rejection is
normal in block-wise training, a *streak* is not, so 50 consecutive rejections
abort.

Every run ends with a per-block table (steps, rejections, mean loss, gradient
range) and an explicit warning for any block that ran without ever receiving a
non-zero gradient. Flags: `--verify-every N`, `--no-preflight`, `--no-checks`.
See [`docs/Quality-Gate.md`](docs/Quality-Gate.md).

## Bugs fixed while completing the roadmap

| Where | Bug |
|---|---|
| `qwennet.rs` | `QloraLinear::forward` reshaped the adapter's output back to the **input's** shape, so the two terms of `base(x) + adapted` only lined up for a square projection. Every projection with `d_out != d_in` — which is all of them — was mis-shaped and died at the reshape. Invisible for the whole of Task 3b because the module was never declared. |
| `qwennet.rs` | `QwenLinear` gained a `Qlora` variant and two test closures matching on it were left non-exhaustive, so the crate stopped compiling the moment the variant landed. A new enum variant is a breaking change to every `match` on it; `grep -rn "match.*linear" -A4` finds them. |
| `qwentrain.rs` | The pager partitioned a `std::collections::HashMap`, which does not implement burn's `Record`, so `save_record` could not serialize a page at all. The adaptor's record is a `hashbrown::HashMap` — the only `HashMap` that does. Two crates, same name, one of them a `Record`. |
| `qwentrain.rs` | The optimizer record is keyed by `ParamId`, which comes from a process-global counter, so every test comparing two independently built trunks by id failed for structural reasons and could not tell a real numerical divergence from a renamed key. Replaced with a traversal-ordered value comparison. |
| `schedule.rs` | The EMA blended `decay * shadow + (1 - decay) * live`, inverting the convention its own `effective_decay` docstring fixes: `min(decay, (1+t)/(10+t))` starts near `0.1` and ramps up, which only means "start tracking the live weights slowly" if a small `decay` is a small pull toward the *new* value. As written the warm-up accelerated toward the stale shadow instead, pinning the early average to its initialization. Found by an unwired-module test that had never run. |
| `cheat.rs` (test) | The detector's own test fixtures spell out `#[allow(…)]` as string literals and comments, and a substring scan reported every one of them as a finding — so the detector would have flagged its own test suite. String and comment contents are now blanked before matching, with certificates pinning the negative direction. |
| `codegen_eval.rs` (test) | Three eval specs asserted falsehoods of their own: "rows must sum to 1" where the invariant is that each box's experts sum to that box's load; "entropy is never negative" for a row the same spec said must be refused; and `1/3 + 1/6 != 0.5` in f64, which is exactly `0.5`. A spec whose tests contradict it measures nothing, and in two of the three cases the *correct* implementation failed. |
| `sigma.rs` | `extended_window` indexed block windows in the opposite order to `estimate_target_layer`, so every block was **trained on one noise range and evaluated on another**. Now one documented convention (`block_window`), certified by a round-trip test. |
| `solver.rs` | DPM++2M used `r = (t_prev - t)/h`, which is negative in λ-space, so the multistep extrapolated backwards and was *worse than Euler*. |
| `solver.rs` | DDIM added ancestral noise *before* the drift step and computed the drift from the noised latent; the k-diffusion order is step-then-noise. `eta > 1` could also request more noise than the target level holds. |
| `solver.rs` | `integrate` ignored the caller's RNG, so seeded stochastic trajectories were not reproducible. |
| `reweight.rs` (test) | The head-convergence test trained with Adam at `beta_2 = 0.999` from whatever initialization the process-wide device RNG handed out. From an unlucky one the objective's gradient `1 - L exp(-l)` starts in the thousands and settles near one, and the second-moment memory of the early magnitude left the later steps too small to close the gap: a flake that reproduced under `cargo test --all` about one run in five. `beta_2 = 0.9` forgets it in ten steps and the test now trains to tolerance under a cap instead of for a fixed count. |
| `train.rs` | With `--accumulate k > 1`, every accepted micro-batch that did not complete a cycle was counted as a *rejected* step: the summary of a 400-step run reported "200 rejected by a quality check, 50% reject rate" when no gate had fired. The counter now separates `steps_accumulated` (persisted in the training state) from rejections; the reject rate and the mean-loss denominator use all three. |
| `consistency.rs` | Each residual was scaled by *its own value*, silently optimizing `L²` — a gradient that vanishes exactly where the residual is already small. |
| `consistency.rs` | The trajectory rollout multiplied sigma by a factor > 1, so the "chain" ran *up* the noise schedule. |
| `multi_block.rs` | `config.solver` was stored and never used: `sample --solver` was silently ignored and everything ran Euler. |
| `stats.rs` | `erf` used its Maclaurin series up to \|x\|=3, losing ~4 digits to cancellation; the crossover now matches `erfc` at \|x\|=2. Found by the `erf + erfc = 1` certificate. |
| `flow.rs` | `flow_sample` documented cosine similarity but computed an unnormalized dot product, ranking labels partly by embedding norm. |
| `logging.rs` | `File::create` truncated an "append-only" log, erasing history on resume. |
| `checkpoint.rs` | A fixed temp filename let concurrent saves rename each other's half-written files. |
| `quantize.rs` | `QLoraLinear::merged` built a `Param` from a tracked non-leaf tensor, panicking on the autodiff backend. |
| `quality.rs` | Merging per-batch gate ledgers added only the rejection counts, so any block that ever rejected anything reported a 100% rejection rate. |
| `lm.rs` | Burn's default embedding initializer is `N(0, 1)`, which with a *tied* output head gives logits of scale `sqrt(hidden)` — an untrained model that is confidently wrong. The initial loss was 28.6 against the `ln(259) = 5.56` a uniform model should show, so training would have begun by undoing a spurious prior. Caught by the certificate asserting the untrained loss. |
| `schedule.rs` | The EMA paired shadow and live parameters by `ParamId`, which `load_record` reassigns — so after a `--resume` the average would silently stop updating with nothing looking wrong. Now paired by traversal order, with a shape assertion, and `test_ema_survives_a_checkpoint_round_trip` pins it. |
| `expert_index.rs` | `ExpertKind` serialized *nested* as `"kind": {"kind": "mlp", ...}`, forcing an external engine to descend a level it has no reason to know about. The wire-format test passed because it only checked for the inner substring; the CLI smoke test exposed it. Now `#[serde(flatten)]`, and the test asserts the *absence* of nesting. |
| `moe.rs` | `TopKRouter::from_parts` built a `Param` from a tensor assembled with `cat`, which is a tracked non-leaf on an autodiff backend — so growing a model panicked there while passing every unit test on the plain `NdArray` backend. Caught by the integration test, which runs on autodiff. |
| `tensor_ext.rs` | Burn initializes `Linear` weights **lazily**, and `Param::clone` on an un-forced parameter gives the clone its *own* deferred initializer — so two clones draw **different random weights while keeping the same `ParamId`**. Found by the MoSME reduction certificate. `force_initialization` fixes it; `test_cloning_an_unforced_module_draws_different_weights` pins the behaviour. |
| `moe.rs` | Documented as per-token routing but the router only saw the per-example condition, so every token routed identically. |
| `multi_block.rs` | `SamplingStats::mean_span_width` divided `layers_executed` by the window count, but `layers_executed` also carries a solver's corrector evaluations and any planning work. Heun's spans were therefore reported at **twice** their real width, which inverts a strategy comparison. It now averages the recorded `spans`. |
| `multi_block.rs` | Planned sampling could stop above `sigma_min` when `max_steps` bound first, and then denoise the latent at `sigma_min` anyway — an estimate conditioned on a noise level the latent did not have. The remaining distance is now closed explicitly and `PlanTrace::forced_final_step` records that it happened. |
| `planner.rs` | The first beam search compared paths of *different* depths on raw accumulated score. Because deltas accumulate, a shorter path always wins under log-probabilities and always loses under costs — so lookahead could never beat greedy. Only fully expanded levels are compared now, and `test_lookahead_can_beat_greedy` is the regression. |
| `planner.rs` | The budget was charged *after* `expand` returned, so a scoring function that calls a model had already spent the compute by the time it was truncated. The allowance is now passed into `expand`, with truncation kept only as a backstop. |
| `schedule.rs`, `train.rs` | **`--accumulate` did not accumulate.** `GradientAccumulator` held only a counter: the loop scaled each micro-batch loss by `1/k`, backpropagated, and then stepped with *only the k-th* micro-batch's gradients — the other `k-1` were computed and dropped. `--accumulate 4` meant "run 4 passes, discard 3, take a quarter-sized step". Both existing checks passed anyway: the unit test asserted only the optimizer-step *count*, and the certificate validated the averaging *formula* in f64 without ever touching the code path. Now the accumulator sums real gradients through a `ModuleVisitor`, clipping applies to the accumulated step, and the certificate folds real gradients through a real module and compares against one `k`x batch. |
| `dblock.rs`, `train.rs` | The importance sampler was estimating its proposal from **its own reweighted output**: `per_sample` already carried the `p/q` factor, so a favoured bin reported a smaller loss, which lowered its own `q`, which raised `w` again. It oscillated instead of converging on the loss profile. |
| `dblock.rs`, `train.rs` | Importance and uncertainty weighting composed wrongly: `exp(-l)(wL) + l` instead of `w(exp(-l)L + l)`. The `+ l` term went unweighted, moving the head's optimum from `ln L` to `ln(wL)` — it would have learned to absorb the *proposal* rather than the loss scale, silently violating a certified property in the one configuration where both features are on. Weights are now carried out of `StepParts` and applied at aggregation, after any transform. |
| `mosme.rs`, `vit.rs`, `dblock.rs` | **The router z-loss reached the objective at 1% of its setting.** It was summed into the balance term, which is then scaled by `moe_aux_weight` (0.01), so `z_level = 1e-3` arrived as `1e-5` — and `--balance-schedule anneal` decayed the *stabilizer* along with the regularizer, weakening it exactly as a run gets long enough for logit drift to matter. Balance and z-loss are now carried separately end to end (`vit::RouterAux`), and `z_level` means what ST-MoE means by it. This invalidated a null result already reported and required re-measuring. |
| `train.rs` | `logvar_head.take()` sat inside a tuple pattern, so a failed match on any *later* element would move the head out and drop it — silently disabling uncertainty weighting for the rest of the run while the startup banner still announced it. Latent rather than live, but one refactor away from firing. |
| `multi_block.rs` | The trajectory planner rolled candidates forward with plain `euler_step` while the committed step used `SolverState`. For DPM++ 2M/3M — which integrate from a history of past x0 predictions — the planner was scoring candidates under dynamics the sampler would not follow. Rollouts now clone the real solver state per path, and draw noise from their own seeded RNG so speculation cannot perturb the committed trajectory's reproducibility. |
| `tests/integration.rs` | `integration_mosme_trunk_trains_end_to_end` asserted `balance_loss >= 2.0`, treating the Switch bound `L >= 1` as unconditional. It holds only on the diagonal `f == p`, which hard top-k routing does not give — so the test was really pinning one draw from a *global* backend RNG, and adding any concurrent test that builds a model broke it. It now asserts the structural upper bound, which is a theorem. |
| `verify.rs` | The certificate "one penalized step lowers `p(bad)`" asserted something that is not a theorem: the clean targets' likelihood gradient can raise `p(bad)` faster than the charge lowers it in one step, so it failed at residuals near 1e-3 that moved with the global backend RNG. Replaced by the comparative claim that holds to first order for any initialization: the penalized step ends strictly below the plain step from the same weights. |
| `geometry.rs` | `energy_grad_step` applied the repulsion term with coefficient `lambda` where the energy's is `2*lambda` (`d/dz_k` of the ordered-pair sum `sum_{k != l}` is `4 G (K z_k - sum z)`, since it counts each unordered pair twice). The step was therefore descending a *different* quadratic than the `energy_value` it reported, and the "monotone descent" certificate passed or failed depending on the draw: over 400 random landscapes the step raised the energy it claimed to lower by up to **0.34**, and the `geom` group went red roughly one run in three. Fixed to `2*lambda`, which makes the reported energy the one actually minimized and the descent monotone to float noise (~6e-9). The fixed point moved with it, to `(c + 2*lambda*sum(c))/(1 + 2*lambda*K)`. The monotone-descent test had passed by luck because a small `eta` hides the mismatch; added `test_the_step_is_the_gradient_of_the_reported_energy`, which finite-differences `energy_value` against the step's own direction and fails (rel. error 1.90) if the coefficient drifts again. |
| `geometry.rs` | The corpus generator rendered scene tokens *before* the inside/collinear kinds overwrote `coords[0..]` with the construction the label was computed from, so every inside/collinear scene stored an answer about points the scene did not show (decode check: `...D1008iABCD?y` claimed (10,8) inside triangle (6,0)(2,4)(0,2)). Found by the `--augment` work, which recomputes labels from transformed coordinates and therefore noticed. Rendering now happens after the coordinates are final (`render_scene`), construction-failure fallbacks take the recomputed label, and the end-to-end decode pass inside `geom/augmentation_preserves_labels` fails if a stored answer ever stops matching the scene again. All geom measurements taken before this fix trained partly on those mislabeled scenes. |
| `verify.rs` | Two `#[test]`s in this module both call `run_all()`, and the policy certificate wrote a fixed `policy.json` under a path keyed only on the process id, so under the default parallel test runner they truncated each other's file and one read zero bytes. The scratch name is now unique per call. |
| `wgpu` (NVIDIA driver, not this crate) | `dblocks geom eval --backend wgpu --refine-sweep` prints every depth's accuracy and then the driver logs `NVVM compilation failed: 3` as the process tears the device down. The same command on `--backend cpu` exits 0, and a non-sweep `--backend wgpu` eval exits clean, so it is the NVIDIA Vulkan path failing to release its shader cache at exit rather than anything in the model or the sweep. Not worked around here: a nonzero exit on a finished, fully-printed run is a driver bug, and papering over it in this crate would hide the same message from every other command that uses the backend. |

## Remaining (requires external resources)

| Item | Blocker |
|---|---|
| 1.6–1.8 result reproduction | GPU compute |
| 2.9–2.10, 3.6–3.7, 5.5, 6.6, 7.7, 8.6, 12.7 ablations | Trained models (GPU). Harnesses exist; only the runs are missing. |
| 13.1 / 13.6 native io_uring | Shipped behind the optional `peregrine-uring` feature (`src/peregrine.rs`, one `io_uring_enter` per batch, `pread` fallback); remaining is anything beyond that read path |
| 15.1 native bf16 | Backend support (ndarray = f32); emulation ships today |
| 15.3 / 15.5 distributed | Cluster hardware |
| 15.8 HTTP serving | Would require a network dependency tree; the library API ships today |
| 17.x demos | Different artifact type (web/notebook/video) |
| 18.15 MoSME benchmarks | GPU compute |
| 19.10 language-model benchmarks | GPU compute. The LM path itself ships. Pretrained loading: Qwen3.8 safetensors + BPE loading shipped (`src/import.rs`, `src/bpe.rs`, `src/qwennet.rs`); generic Llama/Mistral layouts and GGUF remain out of scope, and real-weight proof needs shards not on this machine |
| 20.x convergence *results* | GPU compute. The mechanisms ship and are certified; whether they improve final accuracy needs runs long enough for convergence to mean something |
| 22.2 self-conditioning (image ViT trunk) | Needs a new module parameter, which breaks existing checkpoint records — see the phase note. (The NCM generator, a separate trunk, ships self-conditioning.) |
| 26 MoVA value-expert trunk, Engram / long-term memory | Not built: only the cost model (`cost::value_experts_cost`) and the router kind exist. A trunk feature, not a harness gap |
| 27 sampling-based speculative verification (LM trunk) | Greedy-exact speculation ships in the LM; exact *sampling* speculation needs the rejection-sampling correction, not implemented there. (NCM level-decoding ships speculative sampling with rejection correction, `src/ncm/decode`.) |
| 22.7 learned step-value head | Trained models, to generate the value targets |
| 23.4–23.6 quality effect of balancing | GPU compute: at 400 CPU steps the mechanisms move the load entropies as specified and CE not at all (measured, Phase 23); whether specialization buys quality needs convergence-length runs |
| 24.x / 29.3 / 31.2 effect of negative supervision on generated code | GPU compute and a real corpus: the terms are certified to move the flagged probabilities per step; their effect on a trained model's output is unmeasured |
| 28 GPU reproduction matrix (issue #1 §3–6, #4 A1) | GPU compute; `dblocks sweep` / `dblocks bench --json` / `dblocks experiment compare` are the harness |
| 29.2 / 29.4 quality of multi-teacher distillation and merged checkpoints | GPU compute; certified as mechanisms |
| 30.3 whether the refusal corpus teaches a real model to refuse and to comply under an approval marker | GPU compute and an instruction-tuned checkpoint; the gate holds regardless (`policy` certificates) |
| 31 whether ablating a direction removes a behaviour; whether Heretic's search finds a better refusal/KL trade-off than uniform ablation | GPU compute and an instruction-tuned checkpoint with real prompt sets; `lm direction-score --ablated` and `lm heretic --json` are the harness |
| 33 whether attractor relaxation beats a matched-depth transformer at *convergence-length* budgets | Measured at the 3000-step scale and REJECTED there (0.292 reasoner vs 0.312 baseline, equal budget — Claims.md); open at larger budgets. `dblocks geom baseline` + `geom eval --baseline --refine-sweep` are the harness |

## Subsystems index (no phase section)

These shipped outside any single phase above; pointers so their absence from
the phase list is a decision, not an oversight:

| Subsystem | Where |
|---|---|
| NCM tokenizer/generator/decode, byte runs | `src/ncm/`, `dblocks ncm ...` (`ncm`, `ncm-decode` groups) |
| Token-block substrate | `src/tokenblocks.rs`, `dblocks tblock` (`tokenblocks` group) |
| Specialist student + vector readout | `src/student.rs`, `src/vecread.rs`, `dblocks student ...` (`vecread` group; batch-rows checks in `src/batchrows.rs` wired into `run_all` at `src/verify.rs:382`) |
| Hierarchical router / routing experts / cohort | `src/hrouter.rs`, `src/routing_experts.rs`, `src/cohort.rs` (`router`, `routing`, `cohort` groups) |
| Cheat scan, admission, ML-cheat, codegen eval | `src/cheat.rs`, `src/admission.rs`, `src/mlcheat.rs`, `src/codegen_eval.rs` (`cheat`, `codegen_eval` groups) |
| Quality profiles + q1 divergence guard; gate register | `src/defaults.rs` (`defaults` group), `src/gates.rs` + `gates-v1.json` (drift cert in `cheat` group) |
| ALIEN-FINDER | `src/alien.rs`, `src/alienset.rs`, `dblocks alien ...` |
| Teacher pool (NIM/OpenRouter/custom) | `src/teacher.rs`, `src/nim.rs`, `dblocks teacher ...` |
| Field corpora | `src/fieldnorm.rs`, `dblocks corpus build-field` |
| Qwen3.8 wiring (BPE, DeltaNet, safetensors, NF4 trunk, fusion) | `src/bpe.rs`, `src/deltanet.rs`, `src/import.rs`, `src/qwen.rs`, `src/qwennet.rs`, `src/qwentrain.rs`, `src/geomfusion.rs`; plan in `docs/Frontier-27B-Plan.md` |
| NINA registry/research | `src/nina.rs`, `src/nina_research/`, `dblocks nina ...` |

## Test inventory

Latest green gate (2026-12-16, dirty tree, `matches_commit: true`,
`build/gate.json`): **2,163** tests passed / **7** ignored in aggregate across
all targets, `cargo clippy --all-targets -- -D warnings` and
`make all-features` clean, `cargo doc --no-deps --all-features` warning-free,
**504 / 504** numerical certificates across 46 emitted groups (per-target test
splits are not recorded in `gate.json` — do not hand-split). Recent additions
verified on 2026-12-16: byte-NCM `--include-code` Python/Rust oracle curriculum
(`ncm-byte::byte_code_oracle_executes_rendered_python_and_rust`), `Normalized`
attractor scale + `alpha = 1.0` recipes, progressive `stage_thinking_steps`,
Subnext `evid_* -> s_*` span-provenance validation (`src/nina/context.rs`),
live `peregrine-serve --nina-modules` + Subnext `dcr` serving over a 5-expert
coding `ModuleStore`, rate-limit-aware `stepfun-ai/step-5-preview` NIM
distillation job flags in `examples/specialist_data.rs`, and exact training
FLOP optimizations (token-gather/scatter sparse MoSME dispatch, single-pass
batched `specialist_step_rows`, zero-sync detached `spectral_norm` + fast
`geometric_pass_with`, frozen Layer-0 inner-backend `PrefixCache` giving a
measured `3.42×` speedup on the 7.95M coding specialist store, and exact
chunkwise WY parallel Gated DeltaNet `gated_delta_chunkwise`). Plus five-phase
verification inside every training run and a bit-identity test for resumed
training.

## How to Contribute

1. Pick an unchecked item from above
2. Create an issue referencing the item number (e.g., "Implement 2.9")
3. Fork the repo, implement, and submit a PR
4. Run `cargo test && cargo clippy --all-targets && dblocks verify` before
   opening it — new mathematical claims belong in `verify.rs` as certificates
5. Update this file when your PR is merged
