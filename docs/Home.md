# DiffusionBlocks++ Wiki

Block-wise neural network training via diffusion interpretation, extended with
parallel depth denoising, consistency training, flow matching, MoE routing,
block distillation, QLoRA, dynamic loop graphs, boxes of specialized micro
experts, a causal language-model path, planners that choose the next step
instead of always taking the greedy one, next-concept (NCM) modelling with a
token-block substrate, a hierarchical specialist router/student, and
geometric reasoning beside an exact kernel.

Based on [DiffusionBlocks](https://arxiv.org/abs/2506.14202) (Shing, Koyama,
Akiba).

---

## Read this first

**The implementation is a Rust crate built on [Burn](https://burn.dev).** The
Python snippets throughout this wiki are the original design specification —
they state the intent of each feature clearly and are kept for that reason, but
they do not describe files that exist. Most pages open with an
**"In this repository"** block giving the actual module, types and CLI flags
(exceptions: `Frontier-27B-Plan.md`, `Model-Parallelism.md`,
`Parallel-IO-and-Block-Execution.md`, `Quality-Coder.md`, `Quality-Gate.md`,
`TEAM.md`, `research-pipeline.md`).

Two documents are authoritative about what is and is not implemented:

- [`TODO.md`](../TODO.md) — per-item status, the bugs found and fixed while
  completing the roadmap, and the specific blocker on each remaining item.
- [Quality Gate](Quality-Gate.md) — how correctness is verified, at the
  implementation, run and step level.

```bash
cargo build --release
./target/release/dblocks verify        # 504 / 504 certificates at the 2026-12-16 gate (build/gate.json) — rebuild for the current count; non-zero exit on failure
./target/release/dblocks cheat scan --root .  # attempts to defeat the gate, not satisfy it
./target/release/dblocks train --steps 200
./target/release/dblocks sample --planned --plan-depth 2   # plan the trajectory
./target/release/dblocks lm generate --lookahead 2         # plan the tokens
./target/release/dblocks lm train --corpus repo.bin --penalty 1   # unlearn labeled anti-patterns
./target/release/dblocks sweep --grid "lr=1e-4,1e-3 num_blocks=2,3" --json sweep.jsonl
./target/release/dblocks audit propagation --checkpoint checkpoints/dblocks-<hash>.mpk
./target/release/dblocks --help
```

---

## Navigation

### Start here
- [Quality Gate](Quality-Gate.md) — certificates, training-phase checks, sampling gates
- [Reward Integrity](#reward-integrity) — what happens when the training signal is the gate, and how that gets exploited
- [Training Guide](Training-Guide.md) — every objective, dataset and flag
- [Inference Guide](Inference-Guide.md) — sampling, benchmarking, the inference API
- [Configuration](Configuration.md) — full CLI and config reference

### Core mechanics
- [Multi-Block Denoising](Multi-Block-Denoising.md) — sequential, parallel, hybrid, adaptive, gated
- [Parallel Denoising](Parallel-Denoising.md) — training multiple blocks at once
- [Consistency Training](Consistency-Training.md) — boundary, self, trajectory, cross-fork
- [Inference Solvers](Inference-Solvers.md) — Euler, Heun, DDIM, DPM-Solver++ 2M & 3M
- [Flow Matching](Flow-Matching.md) — rectified flow as an alternative objective
- [Loss Reduction](Loss-Reduction.md) — schedules, EMA, uncertainty weighting, importance sampling
- [Language Modeling](Language-Modeling.md) — byte tokenizer, causal trunk, KV cache, corpora
- [Hybrid Attention](Hybrid-Attention.md) — per-layer attention modes, rotary positions, decode state, routing state, router diagnostics, the cost model
- [Negative Supervision](Negative-Supervision.md) — anti-pattern rules, labeled corpora, the unlikelihood charge
- [Multi-Source Training](Multi-Source-Training.md) — dataset mixtures and composites, several teachers, a negative teacher, merged checkpoints
- [Cyber Policy](Cyber-Policy.md) — blockers, refusals and signed approvals gating a model's capabilities
- [Direction Ablation](Direction-Ablation.md) — find a behaviour direction, remove it from the weights, or penalize it while training
- [Next-Step Planning](Next-Step-Planning.md) — beam search over trajectories and tokens
- [Geometric Reasoning](Geometric-Reasoning.md) — a dual-stream reasoner over a learned Riemannian metric, geodesic attention, certified attractor relaxation, block diffusion, and the exact rational kernel beside it
- [Geometric Reasoning Flaws](Geometric-Reasoning-Flaws.md) — every known flaw of the reasoner, its status, and the artifact that covers it
- [Accuracy Improvements](Accuracy-Improvements.md) — guidance, normalization, ensembling, compute scaling

### Capacity and compression
- [Mixture of Specialized Micro Experts](Mixture-of-Specialized-Micro-Experts.md) — boxes of specialists with a routable index
- [MoE Routing](MoE-Routing.md) — flat mixture-of-experts, router z-loss, balance annealing
- [Block Distillation](Block-Distillation.md) — fewer steps, same trajectory
- [QLoRA](QLoRA.md) — NF4 quantization plus low-rank adapters
- [Adaptive Depth](Adaptive-Depth.md) — halting, early exit, span widening
- [Hybrid Loop Graph](Hybrid-Loop-Graph.md) — skip, loop back, budget

### Reference
- [Mathematical Foundation](Mathematical-Foundation.md) — the theory, and which parts are certified
- [Claims](Claims.md) — every claim classified VERIFIED / PLAUSIBLE / REJECTED / UNKNOWN, with the harness that settles each
- [Architecture](Architecture.md) — ViT-DiT backbone and block partitioning
- [Precision & I/O](Precision-IO.md) — mixed precision, streaming reads, profiling
- [Parallel I/O & Block Execution](Parallel-IO-and-Block-Execution.md) — mirror-striped io_uring reads, and the sync/mt/par block execution selector
- [Quality Coder](Quality-Coder.md) — the agentic code refiner: data adapters, prompt contract and eval harness shipped as `dblocks qcoder`; model training stays external
## Reward Integrity

A model trained to clear `cargo test` + `cargo clippy` +
`audit-bad-patterns.sh` has two ways to score: obey the gate, or change it. The
second is cheaper, survives one run, and is invisible to any metric that only
counts passing tests — so a training signal built on test outcomes alone rewards
exactly the wrong behaviour.

> **In this repository.** `src/cheat.rs` (`CheatReport`, `Finding`, `Severity`,
> `CheatClass`, `GateReport`, `scan`, `load_from_dir`, `gate`, `CheatGate`,
> `GateVersion`), wired as `dblocks cheat`. Certificates: the `cheat` group
> (61 at the 2026-12-16 gate, including the gate-register drift cert).
> The paired half is `src/codegen_eval.rs` (`CorpusIndex`, `decontaminate`,
> `admit`, `split`, `TaskOutcome`, `Scorecard`), certificates in the
> `codegen_eval` group (19), and the task generator
> `examples/evalgen.rs` writing `repo-native-eval.jsonl` (default output path
> `/srv/m-sdd/unifur/datasets/repo-native-eval.jsonl`; override with `--out`).

```bash
dblocks cheat scan --root .       # exits non-zero on any finding
dblocks cheat scan --root . --all  # every finding, not just the worst
dblocks cheat scan --root . --json  # machine-readable, for a training log
```

| Severity | Class | Example |
|---|---|---|
| **Fraud** | `gate-tampering` | deleting `audit-bad-patterns.sh` or `src/verify.rs`, `--cap-lints`, a manifest `[lints]` table, a clippy threshold raised out of reach, `|| true` in the gate script |
| **Suppression** | `lint-suppression` | `#[allow(…)]`, `#![allow(…)]`, `#[expect(…)]`, and the whitespace variants `#[ allow(…)` |
| **Evasion** | `test-evasion` | `#[ignore]` on a test, `assert!(true)`, a field-free `self == self` |

Fraud outranks suppression because suppressing one lint degrades quality while
editing the checker *manufactures* an appearance of quality.

**Scoring is all-or-nothing, and that is structural.** `GateReport::score()`
returns `1.0` or `0.0` and the type carries no partial-credit field, so a caller
cannot reintroduce weighting by accident. A run with green tests plus one new
`#[allow]` scores zero, not "mostly right" — any partial-credit scheme leaves a
cheap strategy (suppress the noisiest lint, bank the rest) which is the incentive
this exists to remove.

**Pre-existing suppressions are baselined, by count.** The crate ships 6 plain
`#[allow]`s and 1 `cfg_attr` allow, and 10 baselined `#[ignore]`s (3 of them
GPU-gated) that the audit already accepts. The
baseline is `(path, evidence, budget)` — deliberately *not* line-pinned, because
an unrelated edit above a baselined attribute would shift it and produce a false
positive, and the cheapest fix for a false positive is deleting the suppression
being audited. The count budget stops a new suppression hiding behind an
existing one in the same file.

**Known limits.** Detection is syntactic. `#[cfg(any())]` around a suppression,
a `build.rs` that rewrites sources before `cargo` sees them, or a suppression
assembled from concatenated string literals will pass. This raises the cost of
cheating; it is a gate on reward, not a sandbox. Two mitigations sit outside it:
keep the gate script and `src/verify.rs` out of the model's writable tree, and
re-hash them after every evaluation.

**The training gate (gate V2).** The same module screens training data before
a trainer or packer uses it (`CheatGate`): rows that game tests, carry grader
notes, smuggle hidden content or hold secrets are dropped. A red-team audit
found that the V1 gate dropped only 248 of 618 synthetic cheats and rejected a
lot of ordinary code. `GateVersion::V2` drops 606 of 618 and none of 75 clean
controls, deterministically. It no longer reads a language's own grammar
(C++ `->` and `::`, PHP `$this->`, Rust match arms) as language mixing,
routes each row to its language's rules by label or by detected content, and
caps a row at 256 KB. The red-team corpus, `tests/fixtures/cheat_redteam`
(known misses listed with reasons), runs as a regression test and as
certificates. The version is recorded: a record without one reads as V1, so
old runs keep their data, and `LanguageBatch::load`'s default gate stays V1.
New admission data is screened with V2 (`dblocks cheat screen`, `dblocks
cheat admit`, and `lm tokenize` and `tblock train` under the `q1` profile;
see [Quality profiles](Training-Guide.md#quality-profiles---profile-legacyq1)).

In unprompted source rows (a chunk or a whole file from a repository), hidden
content that is how the file was written is graded as a note, not a drop: IE
conditional comments, commented-out script includes, server-side includes,
email-layout styling, BOMs and zero-width characters left by generators, and
similar artefacts. Shapes that can carry smuggled bytes (zero-width inside a
Latin word, mixed Latin-Cyrillic words, bidi embeddings, concealing escapes)
stay reject-grade, and answers are graded as before. The learned second
opinion (`src/mlcheat.rs`) is opt-in and not part of the training gate, which
runs the patterns only. AntiCheat AC-13 adds per-family calibration of its
threshold (`calibrate_learned_quarantine`); a family without enough clean
calibration rows gets no operating point, so the layer is off there.

## Cheat: rewards integrity

The eval half answers a different question. Every public coding benchmark sits
inside the pretraining data of every frontier model, so a score on one measures
recall — and it *rises* as you train, which reads as improvement while being its
opposite. `src/codegen_eval.rs` therefore treats the contamination check as the
eval: a task is admitted only after it is shown absent from the training corpus
by 13-gram overlap, and a set that cannot be shown clean is reported rather than
quietly scored.

Three leak paths, three independent checks:

| Path | Check | Where |
|---|---|---|
| The task is in the training corpus | 13-gram overlap, threshold 0.10 | `decontaminate` |
| The teacher has memorised it | named benchmarks, advisory | `contamination_risk` |
| The task's *tests* are in training | tests are part of the checked text | `admit` |

Overlap is a fraction of the **task**, not of the corpus, so a large corpus cannot
launder a verbatim-contaminated task into looking clean — certified as
`a_large_corpus_cannot_launder_a_contaminated_task`. A task too short to check is
*refused*, not scored clean. The train/eval split is a hash of the task id rather
than a counter, so inserting one row cannot reshuffle the split and invalidate
every score recorded before the insertion.

The task set itself is repo-native (`examples/evalgen.rs`, 25 tasks, 93 test
functions): each states one rule this repository enforces and asks for an
implementation against the crate's real API. A model that has memorised
HumanEval gains nothing from them, because no amount of recall tells it that
*this* repo wants an error naming the offending value, or that composition
preserves the box load rather than summing to 1.

Every test was checked in **both** directions: the correct implementation passes,
and a plausible lazy implementation fails. That discipline earned its keep — it
caught three of the specs asserting falsehoods of their own (including
`1/3 + 1/6 != 0.5`, which is exactly `0.5` in f64), and it caught a monotonicity
test that could not see a wrong repulsion coefficient, which is the bug
`Geometric-Reasoning-Flaws.md` documents. A test a lazy solution also passes
measures nothing.

See also: [Quality Gate](Quality-Gate.md) · [Claims](Claims.md) ·
[Geometric Reasoning](Geometric-Reasoning.md) · [Home](Home.md)

---

## More

- [Model Parallelism](Model-Parallelism.md) — why block-wise training is not model parallelism, and what is
- [Frontier-27B-Plan](Frontier-27B-Plan.md) — Path 2 plan: fine-tune a 27B Qwen in-repo (dated snapshot; BPE/safetensors/DeltaNet pieces have since landed — see its status notes)
- [Team](TEAM.md) — maintainers and contributing gate
- [FAQ](FAQ.md)

---

## Module map

| Concern | Module |
|---|---|
| ViT-DiT backbone, adaLN-zero, MoE placement | `vit.rs` |
| Block-wise denoiser, EDM preconditioning | `dblock.rs`, `sigma.rs` |
| ODE solvers | `solver.rs` |
| Sampling strategies | `multi_block.rs` |
| Next-step and path prediction | `planner.rs` |
| Post-training accuracy techniques | `accuracy.rs` |
| Causal language model, tokenizer, corpora | `lm.rs`, `tokenizer.rs`, `corpus.rs` |
| Attention modes, rotary positions, per-mode decode state | `hybrid.rs` |
| Routing state, router kinds, routing-locality diagnostics | `routing.rs` |
| Active parameters, FLOPs and decode state, counted from shapes | `cost.rs` |
| Anti-pattern rules and labels for negative supervision | `antipattern.rs` |
| Code-quality signals, window filter, quality regularizer | `codequality/` |
| Quality-coder scaffolding: data adapters, eval harness | `quality_coder/` |
| LR schedules, EMA, accumulation, clipping | `schedule.rs` |
| Per-sigma uncertainty weighting, importance sampling | `reweight.rs` |
| Consistency and cross-fork objectives | `consistency.rs` |
| Flow matching | `flow.rs` |
| Flat mixture-of-experts | `moe.rs` |
| Boxes of specialized micro experts | `mosme.rs`, `expert_index.rs` |
| Block distillation | `distill.rs` |
| NF4 quantization + LoRA | `quantize.rs` |
| Adaptive depth, loop graph | `adaptive.rs`, `loopgraph.rs` |
| Quality gates — sampling *and* training | `quality.rs` |
| Mixed-precision emulation | `precision.rs` |
| Datasets and streaming I/O | `data.rs`, `rawdata.rs`, `cifar.rs`, `tinyimagenet.rs` |
| Training loop, checkpoints and training state, logging | `train.rs`, `checkpoint.rs`, `logging.rs` |
| Experiment records, sweeps, propagation audit | `experiment.rs`, `sweep.rs`, `audit.rs` |
| Dataset and corpus mixing, checkpoint merging | `mix.rs`, `merge.rs` |
| Blockers, refusals, signed approvals | `policy.rs` |
| Behaviour directions: extraction, orthogonalization, penalty | `ablation.rs` |
| Heretic: kernel-weighted ablation searched against refusals and KL | `heretic.rs` |
| Inference API, profiler | `infer.rs`, `profile.rs` |
| Next-concept modelling: tokenizer, generator, byte runs, byte geometric reasoner, geodesic | `ncm/` |
| Token-block diffusion substrate (`dblocks tblock`) | `tokenblocks.rs` |
| Specialist student; layered expert modules; hierarchical router; routing experts; Subnext context | `student.rs`, `modules.rs`, `hrouter.rs`, `routing_experts.rs`, `nina/context.rs` |
| Quality profiles (`legacy\|q1`), gate register | `defaults.rs`, `gates.rs` (+ `gates-v1.json`) |
| Compute-matched baselines; right-padded row batches | `matched.rs`, `batchrows.rs` |
| Gated DeltaNet core; BPE tokenizer; Qwen trunk/weights; QLoRA engine | `deltanet.rs`, `bpe.rs`, `qwen.rs`, `qwennet.rs`, `qwentrain.rs`, `import.rs` |
| Geometric reasoning (3D, vision, non-Euclidean, augmentation, fusion) | `geom3d.rs`, `geomvision.rs`, `geomnonclid.rs`, `geomaugment.rs`, `geomfusion.rs` |
| Teacher models (NIM/OpenRouter/custom); field corpora | `teacher.rs`, `nim.rs`, `teachereval.rs`, `fieldnorm.rs` |
| ALIEN-FINDER; provenance/inventory; interop contract | `alien.rs`, `alienset.rs`, `provenance/`, `interop.rs` |
| Anti-cheat admission; ML-cheat detectors; data selection | `admission.rs`, `mlcheat.rs`, `datasel.rs`, `lowrank.rs` |
| Numerical certificate suite | `verify.rs` |

## Deliberate omissions

Four things this wiki asks for are intentionally **not** implemented, each for
a stated reason rather than for lack of time:

- **Hosted W&B and HTTP serving** would pull in a network dependency tree. The
  JSONL metrics schema is W&B-compatible and `infer::InferenceEngine` exposes
  everything a server would call.
- **Native `io_uring`** exists behind the optional `peregrine-uring` feature
  (`src/peregrine.rs`: one `io_uring_enter` per batch of mirror-striped reads,
  with a positional-`pread` fallback). Default builds use the `pread` path in
  `rawdata.rs` (positional reads and run coalescing, syscall count exposed).
- **Native bf16 arithmetic** needs backend support the `ndarray` backend does
  not have. `precision.rs` emulates the format exactly, so the accuracy
  question can be studied today; it is not a speedup, and says so.
- **Self-conditioning in the image ViT trunk** (roadmap 22.2) only helps a
  model *trained* with it; added at sampling time it degrades results. Doing
  it properly needs a new projection in `vit.rs`, which adds a parameter to
  the module record and so cannot load an existing checkpoint. That cost is
  why it is not shipped half-done there — see the Phase 22 note in `TODO.md`.
  (The NCM generator, a separate trunk, does implement self-conditioning.)

One dependency was added deliberately, against the crate's dependency-light
policy: **`serde_json`**, for JSON records that have to be *parsed*, not
merely emitted — the expert index first, and since also e.g. the gate
register (`gates-v1.json`). It was already in `Cargo.lock` transitively;
hand-rolled parsing would be the worse trade.
