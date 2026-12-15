# Claims

Every load-bearing claim in this repository, classified the way issue #1 asks:

| Status | Meaning |
|---|---|
| **VERIFIED** | Reproduced: a certificate in `dblocks verify`, a test, or a measurement recorded in `TODO.md` |
| **PLAUSIBLE** | Mathematically or empirically motivated, not yet demonstrated here |
| **REJECTED** | Tested here and shown not to do what was hoped |
| **UNKNOWN** | Insufficient evidence; the harness that would settle it is named |

A mechanism being VERIFIED means it does what its documentation says, to a
stated tolerance. It does **not** mean it improves accuracy: no converged
end-to-end quality claim exists for the image/LM trunks on this hardware, and
every quality claim below is UNKNOWN with its harness named (scoped
measurements that *were* made are listed as such). The governing rule is
the one the issue states: an optimization hypothesis does not become a fact
without a measurement.

> **In this repository.** Certificates: `src/verify.rs` (`dblocks verify`,
> 43 named groups in `verify::GROUPS`; the last recorded gate carried 445
> certificates — recount after rebuilding, source is ahead of that gate).
> Measurements: the `Status` paragraphs of `TODO.md`. Harnesses:
> `dblocks sweep`, `dblocks bench --json`, `dblocks audit propagation`,
> `dblocks lm bench`, `dblocks experiment compare`.

---

## Mathematical results

| Claim | Status | Evidence / assumption |
|---|---|---|
| Block-wise dynamics are a reverse-ODE discretization (Thm 1) | PLAUSIBLE | Interpretation; the schedule/preconditioning identities it relies on are VERIFIED (`schedule`, `preconditioning` groups) |
| Tweedie's formula (Thm 2) | VERIFIED | Classical; the EDM denoiser identity `D(z) = x` is certified (`preconditioning::edm_denoiser_identity`) |
| Score-matching loss → optimal denoiser in `L²` (Thm 3) | PLAUSIBLE | Standard for the idealized objective; nothing here measures the trained trunk against `D*` |
| Compositional losslessness (Prop 4) | PLAUSIBLE | **Corrected**: bound is `(Σ√δ)² ≤ BM·Σδ`, not `Σδ`, and needs 1-Lipschitz blocks. `dblocks audit propagation` measures the sensitivity proxy that assumption needs |
| Block-wise error propagation (Prop 5) | PLAUSIBLE | Holds *given* per-block Lipschitz constants; `L ≈ 1` is a heuristic. Same harness |
| Parallel training convergence rate (Heur 6) | UNKNOWN | **Relabeled**: strong-convexity rate does not apply to a neural loss. What survives is the `K/B` update-fraction bookkeeping. Harness: `dblocks sweep --grid num_blocks=2,3,4` (GPU) |
| Consistency loss bound (Prop 7) | VERIFIED | Elementary inequality; bounds agreement by accuracy, not accuracy by agreement |
| `w(σ)·c_out² = 1`, `c_in²(σ²+σ_d²) = 1` | VERIFIED | `preconditioning` group |
| Sigma windows tile `[σ_min, σ_max]`, CDF-uniform, train/inference agree on ownership | VERIFIED | `schedule` group; the ownership bug this found is in the `TODO.md` bug table |
| Solvers achieve their classical order; kernel moments; DDIM preserves variance | VERIFIED | `solver` group |
| `erf + erfc = 1`, `ppf ∘ cdf = id` | VERIFIED | `stats` group (found the `erf` crossover bug) |

## Mechanisms (do what they say)

| Claim | Status | Evidence |
|---|---|---|
| Uncertainty weighting is minimized at `l = ln L` and its gradient is scale-free | VERIFIED | `optim` group, measured through `apply` |
| Importance sampling is unbiased with weights bounded by the smoothing floor | VERIFIED | `optim` group, measured through `sample` |
| Gradient accumulation over `k` micro-batches equals one `k×` batch | VERIFIED | `optim::accumulation_equals_one_large_batch` (real gradients, after the `--accumulate` bug) |
| EMA is a convex combination that never extrapolates | VERIFIED | `optim` group |
| MoE gates are a distribution; Switch loss in `[1, E]`; z-loss bounds the largest logit | VERIFIED | `moe` group |
| Routing entropies read as specified, incl. the balanced-but-hedging case | VERIFIED | `moe::routing_entropies_read_as_specified` (Phase 23.6) |
| Global-batch load with a window of one is the fused loss bit for bit; a two-batch window allows cross-batch specialization | VERIFIED | `moe` group (23.4) |
| A zero or uniform selection bias is a bitwise identity; bias steers selection, not gates; one nudge moves exactly the rate | VERIFIED | `moe` group (23.5) |
| One box reduces MoSME to flat MoE exactly; hot swap is bit-identical; disabled experts contribute exactly 0 | VERIFIED | `mosme` group |
| Tokenizer is lossless; causal attention leaks exactly nothing; KV cache equals recompute | VERIFIED | `lm` group |
| Unlikelihood objective: zero charge reproduces the plain loss bit for bit; each target in exactly one sum; penalized step ends below plain step | VERIFIED | `antipattern` group |
| Planner budget is never exceeded; depth 0 is greedy; only the first step is committed | VERIFIED | `planner` group |
| Guidance at scale 1 is bitwise identity; logit normalization preserves the arg-max; ensembles emit distributions | VERIFIED | `accuracy` group |
| NF4 error ≤ half the widest level gap; LoRA is the identity at init | VERIFIED | `quantize` group |
| bf16/f16 emulation: relative error ≤ 2⁻ᵖ **and** rounding actually rounds | VERIFIED | `precision` group (the one-sided bound was a mutation-testing finding) |
| ACT weights are a partition of unity; the loop-graph budget is hard | VERIFIED | `loopgraph` group |
| Coalesced positional reads: a 16-record contiguous span costs one read (`pread` on Unix) | VERIFIED | `rawdata` test (`reads_issued` delta = 1) |
| A resumed run is bit-identical to an uninterrupted one (weights, EMA shadow, logged losses) | VERIFIED | `integration_resume_is_bit_identical_for_the_*_trainer` (Phase 28) |
| A corrupted checkpoint file is refused by name | VERIFIED | same test |
| Experiment intervals are the t interval on the mean; more trials narrow it | VERIFIED | `experiment` group |
| Dataset/corpus mixtures follow their weights and composites slice exactly; a one-source mix is the plain source | VERIFIED | `multisource` group (Phase 29) |
| Multi-teacher distillation reduces to single-teacher distillation for one teacher; the mixture target is a distribution | VERIFIED | `multisource` group |
| A negative teacher below its confidence is the plain loss bit for bit and never contradicts the corpus; its step lowers its proposals relative to a plain step | VERIFIED | `multisource` group |
| Checkpoint merging is the identity on equal inputs and linear in its weights | VERIFIED | `multisource` group |
| The policy gate refuses a blocked prompt before any forward pass; grants are unforgeable without the key (HMAC-SHA256 per RFC 4231), expire and can be revoked; removing a blocker allows exactly its prompts | VERIFIED | `policy` group (Phase 30) |
| Direction ablation removes every residual writer's component along the (gate-scaled) direction, is idempotent on an axis, and inference-time projection leaves no component at any layer; the direction penalty at weight 0 is the plain loss and a penalized step lowers the projection relative to a plain step; image negatives at charge 0 cost nothing, are bounded by `−ln ε`, and a charged step lowers the label probability relative to a rewarded one | VERIFIED | `ablation` group (Phase 31) |
| Heretic's kernel is a trapezoid, its identity parameters change no bit, an integer direction index is that layer's direction, the reported best is the lowest-scoring trial, the detector matches its phrases | VERIFIED | `ablation` group (Phase 31.6) |
| The learned metric `G = L Lᵀ` is positive definite by construction for any parameters; geodesic attention rows are distributions; the Lipschitz step never increases the relaxation energy | VERIFIED | `geom` group (Phase 33) |
| The exact rational kernel computes `1/3 + 1/6 = 1/2` exactly, intersects segments exactly, refuses degenerate figures, derives facts with their rule certificate to a fixed point, and falsification both rejects a false claim and survives a true one | VERIFIED | `geom` group |
| Attractor relaxation beats a matched-depth transformer on real geometric questions | REJECTED at this scale | `geombaseline.rs` (`dblocks geom baseline` / `geom eval --baseline`): at 8192 scenes, 3000 steps, equal optimizer and held-out split on an RTX 3060, the matched transformer (4 layers, 233k params) reached **0.312** held-out against the reasoner's **0.292** (243k params). A larger budget could move this; the harness is the rerun |
| The depth scaling curve flattens past convergence | VERIFIED (this setting) | `geom eval --refine-sweep` on the same weights: 0.297 / 0.292 / 0.300 / 0.289 at depths 1–4; agree-with-depth-1 drops to ~0.29 at depth 2, so depth changes *which* scenes are right without changing how many |
| A trained refusal holds under adversarial prompting | UNKNOWN | needs a real model and an evaluation set; `dblocks lm refusal-corpus` + `lm train` build it, the gate holds regardless |
| An all-dense attention schedule is the Phase 19 trunk bit for bit; a window or retrieval set covering the sequence is dense attention bit for bit | VERIFIED | `hybrid` group (Phase 25) |
| Linear attention's recurrent state equals its masked matrix form; every attention mode decodes from its state exactly as it recomputes, under every position kind | VERIFIED | `hybrid` group |
| Rotary scores depend only on the distance between positions; a rotary sliding/linear trunk decodes past the context and matches a full recompute there | VERIFIED | `hybrid` group |
| The routing state is bounded and carries history; with width 0 it adds no parameter and changes no router input | VERIFIED | `hybrid` group |
| Token stability and layer agreement read as specified | VERIFIED | `hybrid` group |
| The counted cost model (active parameters, FLOPs, keys read, decode state) matches a hand count | VERIFIED | `cost` unit tests (Phase 25) |
| The certificate suite catches plausible defects | VERIFIED, with limits | Mutation sweep (historical): 5 of 9 mutants survived until the certificates were rewritten to call the code; see `TODO.md` |
| Quality profiles: the legacy defaults table is frozen; a resume keeps its recorded profile; the q1 guard fires on the recorded base divergence at step 1212 and stays quiet on the frozen-router arm | VERIFIED | `defaults` group (8 certs); `src/defaults.rs` |
| The gate-threshold register matches the constants in force (drift is a certificate) | VERIFIED | `gates` (`src/gates.rs`, `gates-v1.json`; cert in the `cheat` group) |
| Gated DeltaNet reference core: recurrent step, norms, causal conv, per-pair state as specified | VERIFIED (reference core) | `deltanet` group (7 certs); `src/deltanet.rs` — standalone, not selectable via `--attention` |
| Token-block substrate certificates (block-causal attention, KV cache, adaptive sizing) | VERIFIED (mechanism) | `tokenblocks` group; `src/tokenblocks.rs`, `dblocks tblock` |
| Vector readout: logit-lens decoding and causal-validation properties | VERIFIED | `vecread` group (4 certs); `src/vecread.rs` |
| Hierarchical routing: route weights are distributions; chosen specialists belong to chosen categories; deterministic | VERIFIED | `router` group (4 certs); `src/hrouter.rs` |
| NCM tokenizer/generator/decode certificates (incl. byte model, stitch, schedule probe) | VERIFIED (mechanisms) | `ncm` and `ncm-decode` groups in `src/verify.rs::run_all`; counts are build-dependent — run `dblocks verify --group ncm` after rebuilding |
| Cheat scan + gate scoring: suppression/evasion/fraud classes, all-or-nothing score | VERIFIED | `cheat` group (60 at the 2026-12-02 gate); `src/cheat.rs` |
| Contamination-safe eval: 13-gram decontamination, threshold 0.10, split stability | VERIFIED | `codegen_eval` group (19 certs); `src/codegen_eval.rs` |

## Measurements made here (CPU, ≤ 400 steps)

| Claim | Status | Where |
|---|---|---|
| Uncertainty weighting cuts gradient magnitudes ~16× and the gate rejections to 0 on a 3-block run | VERIFIED (this setting) | `TODO.md` Phase 20 |
| Uncertainty weighting closes the block-2 gradient imbalance | REJECTED at 400 steps (18–41× remains) | `TODO.md` Phase 20 |
| Router z-loss lowers block-2 peak gradient (14%) | VERIFIED (small) | `TODO.md` Phase 23 |
| Router z-loss removes the gate rejections | REJECTED | `TODO.md` Phase 23: they come from `w(σ)`, not logit drift |
| Balance-weight annealing changes anything at 400 steps | REJECTED (no effect observed) | `TODO.md` Phase 23 |
| Negative supervision drives a labeled idiom >20× down while the clean tokens still learn | VERIFIED (tiny model) | `integration_negative_supervision_unlearns_error_swallowing`, `TODO.md` Phase 24 |
| Plain training *learns* `except: pass` | VERIFIED | same |
| Stratification + similarity augmentation improve geom generalization | REJECTED at 3000 steps | own-corpus 0.3457 (inflated by augmented copies in the split) vs 0.2949 cross-eval on the uniform corpus ≈ uniform-trained 0.2920; `docs/Geometric-Reasoning.md` Measured |
| Loss-free bias balancing / global-batch load on the 400-step MoSME run | see `TODO.md` Phase 23 status | measured with `dblocks train`; entropies reported |

## Quality claims (all GPU-blocked)

Every quality/accuracy row below is UNKNOWN (the one mechanism row, cohort,
is VERIFIED as a mechanism and says so). The harness column is a single
command once hardware exists; the records it writes carry environment,
config, seeds and raw trials.

| Claim | Harness |
|---|---|
| Parallel `K = 2, 3` reaches equal quality with less compute or wall-clock than `K = 1` | `dblocks sweep --grid num_blocks=1,2,3 --seeds 1,2,3 --dataset cifar100`, then `dblocks bench --json` for inference cost |
| Any recommended learning rate, batch size, block count, `gamma`, consistency weight, balance weight, `z_level` | `dblocks sweep --grid lr=1e-4,3e-4,1e-3 ...` — every default in `TrainConfig` is **untuned**; none has been swept |
| Consistency training improves end-to-end quality (vs merely making blocks agree) | `dblocks sweep --grid consistency=0,0.01,0.1,1` |
| Overlap `gamma` buys enough boundary consistency to justify its compute | `dblocks sweep --grid gamma=0,0.05,0.1` + `dblocks audit propagation` for the boundary column |
| Flow matching vs EDM objective at equal compute | `dblocks sweep --grid objective=dblock,flow` |
| MoE expert counts improve quality per FLOP; global-batch load / loss-free bias improve specialization | `dblocks sweep --grid moe_experts=2,4,8 balance_scope=micro,global bias_balance_rate=0,1e-3`; routing entropies are in every record's log |
| Adaptive depth / early exit is a Pareto improvement | `dblocks bench --json` (scaling curve with the Pareto frontier marked) on a trained checkpoint |
| Precision policy (bf16 high-σ, f32 low-σ) preserves accuracy | `dblocks sample --precision` on a trained checkpoint; emulation only, no speed claim |
| Ablating a refusal direction removes refusals without harming other behaviour (abliteration) | `dblocks lm direction` / `lm ablate` / `lm direction-score --ablated` on an instruction-tuned checkpoint with real refusal and benign prompt sets; refusal rate and held-out loss before/after |
| Heretic's search finds a lower refusal rate at a bounded first-token KL than uniform ablation | `dblocks lm heretic --json` on the same checkpoint; the Pareto front versus `lm ablate` at full strength |
| The direction penalty during training suppresses a behaviour as ablation does | `dblocks lm train --direction --direction-weight` versus the ablated checkpoint on the refusal set |
| Block distillation compensates for fewer blocks | `dblocks train --objective distill --teacher` on a trained teacher, then `dblocks bench` |
| Solver choice changes accuracy (not just agreement with Euler) | `dblocks bench --json` on a trained checkpoint |
| A locally good block cannot damage end-to-end quality | `dblocks audit propagation --checkpoint` — the sensitivity and amplification columns |
| Every Phase 25–27 mechanism (routing state, attention modes, MoVA, adaptive MTP, token-level exits) improves quality per active FLOP | `dblocks lm bench --json --axis attention \| positions \| routing \| ...` per axis, on a real corpus and a GPU; each record carries the counted active parameters and FLOPs per token |
| A 3:1 (or any) linear/dense schedule, a sliding window, or retrieval attention at `k` keys matches dense attention's quality at lower cost | `dblocks lm bench --axis attention`, then a GPU run long enough to converge |
| Rotary positions generalize a model trained at one length to longer sequences | a GPU run; the mechanism decodes past the context, nothing here says how well |
| A routing state raises layer agreement or expert specialization; routing locality justifies expert residency (issue #4, B7) | `dblocks lm bench --axis routing`; the `stability` and `agreement` columns of the routing log |
| Rotating-cohort MoE: cohort plan covers every expert, replay schedule covers every expert, gatekeeping reinits redundant experts, redundancy requires dual-method agreement, load imbalance zero for uniform usage, calibration touches only the router when all experts are frozen | VERIFIED (mechanism) | `cohort` group (7 certs); `src/cohort.rs`. Training loops that consume these decisions are GPU-blocked |
| The fused Qwen trunk + `GeomFusion` vector stream + MoSME readout beats the matched-depth transformer baseline on held-out geometric scenes and Geometry3K/GeoQA, with every emitted answer kernel-checked by `geomkernel` | UNKNOWN | `dblocks geom fused train ...` then `dblocks geom fused prove --checkpoint ...` (accuracy, margin vs chance, verified/falsified/indeterminate, refine sweep, per-kind accuracy) and `dblocks geom eval --baseline` for the side-by-side. Harness exists (`geomfusion::train_fused_qwen`, `geomfusion::prove`); no run recorded yet |
| Rotating-cohort MoE training (shared expert, rotating groups, dual-method fingerprinting, early gatekeeping, cross-cohort replay, resident router, load balancing, light calibration) produces genuinely distinct expert specialization vs. training the same experts fully resident together | UNKNOWN | The pure-logic mechanism is implemented (`src/cohort.rs`, `cohort` group, 7 certs — coverage, replay, gatekeeping, dual-method agreement, calibration scope); no trainer consumes those decisions yet, and specialization vs. fully-resident training is unmeasured. Stage 9 pilot: run the pipeline on 3–4 experts + a small held-out task and compare |
 
## Out of scope, and why

Distributed training (needs a cluster), native bf16 (backend), hosted W&B and
HTTP serving (network dependency tree), GGUF loading/export, and
self-conditioning *in the image ViT trunk* (breaks existing checkpoint
records). In scope and shipped since: safetensors parsing
(`src/import.rs`, Qwen trunk in `src/qwennet.rs`), a BPE tokenizer
(`src/bpe.rs`), and self-conditioning in the NCM generator. Each remaining
item is listed with its blocker in `TODO.md`.

---

See also: [Mathematical Foundation](Mathematical-Foundation.md) · [Quality Gate](Quality-Gate.md) ·
[Training Guide](Training-Guide.md) · [Configuration](Configuration.md) · [Home](Home.md)
