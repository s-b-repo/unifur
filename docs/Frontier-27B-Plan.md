# Frontier-27B Plan (Path 2): fine-tune Qwen3.8-27B in-repo on consumer hardware

Goal (user-defined success): the 27B behaves better on the user's tasks.
Benchmarks secondary; side-by-side task behavior vs base is the gate.
Honest ceiling: a fine-tuned 27B specialist, not a frontier foundation model.

Target weights: `DavidAU/Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-NEO-CODER-MAX-MTP-GGUF`
(reference) + BF16 safetensors source (`…-NM-DAU` collection) for training.
Downloading now (background retry loop `/srv/m-sdd/unifur/dl-loop.sh`, 25
attempts): 12 shards, 55.6 GB total, to
`/srv/m-sdd/unifur/weights/qwen38-bf16/`. Arch confirmed from its
`config.json`: 64 layers, 24Q/4KV, hidden 5120, inter 17408, head-dim 256,
vocab 248320, 3:1 DeltaNet/full hybrid, MTP 1 layer, untied head, BF16,
text-only scope (vision encoder out). NOTE: unauthenticated pulls are
throttled and one xet transfer already died mid-shard (partials wiped,
completed files intact); a `HF_TOKEN` would raise limits and speed this up
several-fold.

> **Snapshot disclaimer (added 2026-12-15 docs audit).** §0–§1 below are a
> plan-start snapshot from the original machine. Since then BPE
> (`src/bpe.rs`), the safetensors reader (`src/import.rs`), DeltaNet
> (`src/deltanet.rs`), the Qwen trunk loaders + `GatedDeltaHead`
> (`src/qwennet.rs`) and the adapters-only trainer (`src/qwentrain.rs`) have
> landed in source, so "Repo today" and several REMAINING notes below are
> stale where they say otherwise; per-phase fixes are marked inline.

## 0. Measured constraints (verified, not assumed — plan-start snapshot)

| Fact | Number | Consequence |
|---|---|---|
| Free disk (`/`, 906 GB total) | **7.3 GB** | Blocks every download (Q4_K_M = 18.5 GB). Need ≥70 GB on the user's other drive before anything starts |
| Free RAM / swap | 14 GB free / swap 100% full | 16 GB quant file needs app-closing + free disk first; close desktop apps or OOM |
| Free VRAM (RTX 3060) | 11.2 of 12 GB | Q4_K_M never fits whole; partial GPU+CPU offload only |
| QLoRA 27B floor | ~22 GB (Unsloth / QLoRA-paper math) | Weights borrow RAM; expect pageround throughput |
| Block diffusion saves | Activations O(1), **not parameters** | 27B params = ~13.5 GB at 4-bit before one gradient exists |
| 3 days at ~10 tok/s | ~2.6M tokens ≈ 5K samples × 500 tok | Unsloth-scale LoRA fine-tune (1–10K samples, 1–3 epochs). Qwen3 trained on ~36T: ratio ≈ 1:10,000,000 |
| Repo today (then) | 259-token byte LM, no BPE, no safetensors/GGUF loader, f32 CPU training, largest runs = tiny CPU demos | 13 audited gap items (see Phase A–F). **Update:** BPE + safetensors/Qwen loaders + DeltaNet core + NF4 trunk load have since landed in source (see banner above); GGUF export remains future work |

Retired claim: nobody trains frontier-scale models on consumer hardware.
DavidAU's ARC numbers are fine-tunes/merges of Alibaba's cluster-trained
Qwen; Unsloth runs target 24 GB+ cards. Memory tricks change what fits;
only data × compute change how good it gets.

## 1. Datasets (public; Polar-STRICT / F451-STRICT are private 401s)

Landed on `/srv/m-sdd/unifur/datasets/` (all drives writable; `m-sdd` chosen, 484 GB free):

| Pick | Dataset | Landed | Role |
|---|---|---|---|
| 1 (core code SFT) | `ise-uiuc/Magicoder-OSS-Instruct-75K` (75,197 rows, card: MIT) + `ise-uiuc/Magicoder-Evol-Instruct-110K` (111,183 rows, card: Apache-2.0) | 194 MB + 244 MB JSONL, decontaminated splits | Re-verify licenses before any release |
| 1a (train subset) | `sft-12k.jsonl` via `datasets/build_subset.py` (seed 7, deterministic) | 12,000 rows (4,800 OSS + 7,200 Evol), 26.3M chars | **6,525,976 real Qwen tokens** (measured with `examples/tokcount.rs`, 0 failures, 0 over-8K, mean 544/row) |
| 2 (reasoning traces) | `nvidia/OpenMathInstruct-1` (1.8M, permissive) or `-2` 1M-split | Not yet downloaded | Qwen's own recipe: math inclusion doesn't hurt code |
| 3 (harder reasoning) | `AI-MO/NuminaMath-1.5` (~900K CoT, Apache-2.0) | Not yet downloaded | Hard slice |
| 4 (reserve) | `OpenCodeInstruct` (5M) / `OpenCoder-LLM` SFT (435K) | Not yet downloaded | Later runs only |

Run math (measured, not estimated): 6.53M tokens ≈ **7.5 days at 10 tok/s per epoch**.
Phase G config decision: ~1 epoch on 12K in a week, or trim to 8K for 2 epochs.
Qwen `tokenizer.json` (20 MB, 248K vocab) landed at
`/srv/m-sdd/unifur/tokenizers/qwen38-source/`; the Qwen round-trip parity
test (`qwen_tokenizer_parity_against_reference`) exercises it when the file
is present and skips cleanly when absent (it is a plain test, not an
`#[ignore]`d gate — see Phase A correction).

## 2. Engineering phases

### Phase 0 — prerequisites (user, ~1 hr, blocks everything)
- [x] Writable workspace: `/srv/m-sdd/unifur/` (`datasets/`, `tokenizers/`,
      `.hf-cache/` with `HF_HOME` pointed there so `~/.cache` stays empty).
      `m-sdd` verified 484 GB free; all `/srv/m-sd*` writable.
- [ ] Confirm dataset picks (§1 landed per this file) or adjust
- [ ] Close desktop apps / free RAM before any 16 GB+ file lands (14 GB free
      now, swap full — required before Phase B's BF16 source download)

### Phase A — BPE tokenizer (est. 2–4 d) → `src/bpe.rs` — DONE
- `tokenizer.json` loader (Qwen 248K BPE); `u32` ids (current `Vec<u16>` overflows at 65K — `src/tokenizer.rs:63,83`); encode/decode round-trip cert; chat templates.
- Gate: `dblocks lm tokenize` reproduces HF token ids on samples.
- Status: complete. GPT-2-family pipeline fully implemented: regex splitter
  (original + GLM dialects, hand scanner, no regex crate), byte alphabet
  (exact mapping, bijective), file-derived defaults (strategy/dialect/
  byte-level/prefix-space), feasible normalizers (Lowercase/Strip/Prepend/
  literal-Replace/Sequence; NFC normalization is covered via
  `icu_properties` + `unicode_normalization`, regex-Replace stays a loud
  error), `"a b"` + `["a","b"]`
  merge forms, `#version` skip, added ids past vocab range, merge-rank
  fidelity. 19 tests green incl. real-file validation (the 154K-vocab /
  321K-merge / 36-added-tokens file is the **GLM** fixture; diverse
  round-trips; merges fire; added bypass), clippy-clean, audit-clean
  (remaining hits: in-test asserts per repo culture, guarded indexing).
  Qwen parity is a *round-trip* test
  (`qwen_tokenizer_parity_against_reference`, `QWEN_TOKENIZER_JSON` env; Qwen
  vocab is 248,320) which skips with a note when no reference file is
  present — round-trip is not id-parity until reference id vectors are
  recorded, so do not describe it as a green parity gate.

### Phase C — Qwen3.8 arch, DeltaNet core DONE → `src/deltanet.rs`
- Gated delta rule (Yang et al. Eq. 10, verified against the paper text +
  vLLM's `QwenGatedDeltaNetAttention` splits): per-pair recurrence,
  L2-normalized q/k, causal depthwise conv (kernel 4), Qwen3.8 grouping
  (16 groups × 1Q/1K dim-128 + 3V dim-128, α/β per V head), config +
  `state_floats_per_pair` size helper. 9 unit tests + 7 gate certs (`deltanet` group) green.
- REMAINING (as written): chunkwise/WY training form (paper §3.3), `GatedDeltaHead`
  module with projections + decode state, full `src/qwen.rs` 64-layer
  wiring (awaits Phase B remap against real shard names).
  **Update:** `GatedDeltaHead` + loaders have since been built
  (`src/qwennet.rs:489,2042`); chunkwise training form and the full
  64-layer Burn wiring remain open.

### Phase B — weight loader → `src/import.rs` + `src/qwen.rs` — READER + REMAP DONE
- Reader: header index, ranged reads, exact F16/BF16, 7 tests green.
- Remap (`src/qwen.rs`): SOURCED from HF `modeling_qwen3_5.py`, not vLLM
  (which fuses/renames). This generation uses separate `in_proj_qkv` +
  `in_proj_z`, `in_proj_b` + `in_proj_a`, and a **bias-free** `conv1d` —
  confirmed against the real `model.safetensors.index.json` (1,199 names:
  851 text = 48×14 + 16×11 + 3, 15 MTP, 333 vision; prefix
  `model.language_model.`; test `test_remap_covers_the_real_shard_map`
  pins the whole inventory). MTP/vision are allow-listed skips.
- REMAINING: per-shard shape audit against landed weight files
  ([`audit_tensors`] is written; needs the bytes), then Burn module fill
  (Phase C `qwen.rs` wiring + Phase D NF4/offload).
- Status: ALL 12 shards + MTP shard landed (55.7 GB) and audited
  (`test_all_landed_shards_audit_clean`: every tensor name parsed, every
  shape checked, per-shard spot decodes finite). Two real findings from
  real weights, both fixed in `src/qwen.rs`: PyTorch stores linears as
  `[out, in]` (transpose on Burn fill), and full-attention `q_proj` is
  double-width (output gate concatenated, `attn_output_gate`). Also fixed:
  parallel-test temp-file collision in `src/import.rs` fixtures (unique
  names via atomic counter).
- Tolerant loader: partial load + shape-mismatch *report*, never abort
  (`audit_tensors` in `src/qwen.rs`, shard index in `src/import.rs::open_index`).
- Gate: BF16 source loads, every tensor accounted, hash-manifested.
- Status: reader DONE (`src/import.rs`: header index, ranged reads — never
  loads whole shards, exact F16 (incl. subnormals) / BF16 conversions, 7
  tests green, clippy + audit clean). Burn's `burn-store` exists upstream
  but the remap needs raw named tensors, so self-owned reader stands. (Remap
  since implemented from the real shard names — see above.)

### Phase C (continued) — Qwen3.8 arch in Burn (est. 1–2 wk, the hard one) → `src/qwen.rs`
- 64 layers of 3×Gated-DeltaNet + 1×Gated-Attention (DeltaNet per spec — repo's ELU-linear is different math: `src/hybrid.rs:400-407`).
- GQA 24Q/4KV head-dim 256, partial RoPE-64, SwiGLU-17408, RMSNorm, 248K embedding; start ctx 8–32K (not 256K).
- Reuse: gated-attention, QK-norm, RMSNorm, rotary-fraction.
- Gate: random-init forward finite + `verify` group for DeltaNet recurrence vs masked form (same discipline as the linear cert).

### Phase D — memory engine (est. ~1 wk) → `quantize.rs`, `blockexec.rs`, `schedule.rs`
- NF4-*resident* (today f32-simulated: `src/quantize.rs:26-28`), CPU offload paging (one block on GPU, prefetch next), paged AdamW for adapters only.
  **Update:** the adapters-only pieces have since landed in `src/qwentrain.rs`
  (`attach_lora`, segmented backward, `OptimPager`, resume); what remains of
  Phase D is 27B-scale residency/offload, gated on real shards + a GPU.
- Budget target: base ~14 GB RAM + active block + adapters + activations ≤ 11 GB VRAM.
- Gate: 27B resident across RAM/VRAM, step completes, resume bit-identical.

### Phase E — LoRA-blockwise loop (est. 3–5 d) → `quantize.rs`, `mosme.rs`, `main.rs`, `train.rs`
- Auto-LoRA on q/k/v/o/gate/up/down (rank/alpha CLI); adapters-only scope (`LmTrainingScope::{Joint,Specialist}` in `src/train.rs`; `freeze_non_adapter_params` in `src/qwentrain.rs` — never Joint=all on 27B); LM gradient checkpointing (image-path only — re-verify scope in `src/train.rs` before relying on it); carry over blockwise + accumulation + EMA + maxlogit monitoring.
- Gate: loss falls on 100-step shakedown; adapters-only delta verified (frozen base bit-identical).

### Phase F — GGUF export (est. 2–3 d)
- Merge adapters → BF16 → GGUF via `gguf-rs` (read/write+mmap exist). Train against the BF16 source; quantize only at export (K-quant *dequant* for training-time reads is the alternative — porting dequant tables costs more, do it only if source is unavailable).
- Gate: exported file loads in llama.cpp; perplexity within noise of in-repo eval.

### Phase G — the run (days, RTX 3060 at 100%)
- 5–15K code + 2–5K reasoning traces → tokenize → SFT, cosine schedule, small LR, batch via accumulation, checkpoint every N steps with full verified state, watch `maxlogit`/balance.
- Eval per §0 success metric: side-by-side task behavior vs base 27B.

## 3. Risks
- **Throughput, not memory, is the risk**: every PCIe round-trip taxes each step; plan sample counts from single-digit tok/s, not hope.
- **Long-run stability** (driver timeouts, OOM creep, power loss): checkpoint-every-N + verified resume (already repo discipline).
- **Scope guardrails**: vision encoder out (text-only coder); 256K context out (start 8–32K); Muon/speculative-MTP out (separate projects).

## Status update (fused stack)

The fused geometric stack (`src/geomfusion.rs`: `GeomFusion`, `FusedQwen`,
`FusedQwenTrainer`, `train_fused_qwen`, `prove`) and its CLI
(`dblocks geom fused train|eval|prove`) are wired, with validated configs
(`GeomFusionConfig::validate`, `FusedTrainConfig::validate`,
`ProofConfig::validate`) and `serde(default)` on every config field. The trunk
loads through the NF4 path (`qwennet::load_qwen_trunk_nf4`). Adapters-only
training, accumulation, EMA and verified resume are reused from
`src/qwentrain.rs`. No fused run has been recorded yet; the stack sits at the
identity at birth and is unmeasured. See `docs/Geometric-Reasoning.md` (Fused
section) and `docs/Claims.md` for the UNKNOWN row and its harness.
## Status update (Path C hybrid distillation flywheel, 2026-12-16)

Alongside Path 2 (QLoRA + `GeomFusion` on Qwen3.8-27B above), the **Path C**
hybrid flywheel is wired and drill-verified across `unifur` + `peregrine` +
`subnext`:
- **Rate-limit-aware NVIDIA NIM distillation (`stepfun-ai/step-5-preview`):**
  `examples/specialist_data.rs` supports `--forbid-mixing`, `--direct-answers`,
  `--max-tokens`, proactive RPM spacing (`--interval-ms 2000`), proactive
  `X-RateLimit-Remaining`/`Reset` pacing (`src/teacher.rs`), reactive HTTP
  429/402/5xx backoff with exit-75 pause/resume (`src/ratelimit.rs`), locked
  UTC daily/per-domain budgets (`src/specialist/budget.rs`), and `bwrap`
  no-network execution verification + AntiCheat + 13-gram `evalgen`
  decontamination.
- **Modular coding-specialist store + serving + memory:** Verified traces pack
  directly into `nim_distill_low_memory --train-expert coding/<lang>` against a
  frozen base `ModuleStore` (`src/modules.rs`), served on demand by
  `peregrine-serve --nina-modules` with live Subnext (`dcr context-read`)
  external memory (`src/nina/context.rs`). See
  [Training Guide](Training-Guide.md#specialist-teacher-data-and-the-resumable-queue-specialists-wave)
  and [MoSME](Mixture-of-Specialized-Micro-Experts.md#serving-off-disk-with-peregrine-and-infinite-memory-with-subnext).
- **Phase C DeltaNet chunkwise WY parallel scan landed (2026-12-16):**
  `src/deltanet.rs::gated_delta_chunkwise` (plus vectorized
  `gated_delta_recurrent_batched` and `QwenTrunk::forward_chunkwise` in
  `src/qwennet.rs`) computes within-chunk decays and WY inverses in parallel via
  exact `ceil(log2(c))` Neumann doubling (no `ln(0)` singularity even at
  `alpha = 0`), certified in `deltanet::chunkwise_matches_recurrent_forward`
  (`5.960e-8`) and `deltanet::chunkwise_matches_recurrent_gradients` (`1.341e-7`).

## 4. Open inputs (blocking Phase 0)

- [ ] Other-drive mount path + `df -h` showing ≥70 GB free
- [ ] Dataset confirm (default §1 table) or replacements
- [ ] Go-ahead to start Phase A

## Hardware solution: rotating-cohort MoE training

For MoE specialists on a single 12 GB card, the rotating-cohort strategy (shared
expert, rotating 2–3 expert groups, dual-method fingerprinting with agreement
gate, early gatekeeping, cross-cohort replay, continuously resident router,
load balancing, light calibration, cheap pilot) keeps only a cohort resident at
once while the router learns the full population over time. Documented in
`.kilo/plans/1792339877955-geometric-reasoning-frontier-plan.md`. Status:
mechanism implemented in `src/cohort.rs` (pure logic + `cohort` cert group);
GPU training loops that consume it remain blocked on weights/compute.
