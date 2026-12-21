# AGENTS.md — how to work in this repository

Machine-readable rules first. Everything in the "The law" section below is
enforced by a tool that fails the build. If a rule here and a tool disagree, the
tool is right and this file is stale — fix this file in the same change.

**Run `make gate` before you stop.** It is the whole contract: format, clippy
with warnings as errors, the test suite (library, binary, integration, resume
and example tests), the pattern audit, the docs, and the numerical certificate
suite. It takes several minutes. CI runs these targets plus `all-features`
clippy and the gate-commits signature report (`.github/workflows/ci.yml`), so
a green `make gate` is necessary for green CI but covers slightly less than CI.

`make gate` also writes `build/gate.json`: the commit it ran on, the source
digest, every target's exit code and duration, the counts its logs carried and
the release binary's digest with the git revision embedded in it. Those
numbers are what this file claims, checked against the run that produced them,
and a stale `target/release/dblocks` fails the gate rather than passing
certificates it was never rebuilt for.

Quote counts from `build/gate.json`, not from this file: the 2026-12-16 green
gate (`build/gate.json`, dirty tree, `matches_commit: true`) carried
**504/504** numerical certificates across 46 emitted groups and **2,163** tests
passed / **7** ignored in aggregate across targets (superseding the earlier
2026-12-02 gate at 445/445 and the earlier 2026-12-16 gate at 499/499). Those breakdowns
(library / CLI / integration+resume / example) are not recorded per-target in
`gate.json`, so do not hand-split the aggregate. Re-run `make gate` and quote
the fresh `gate.json`. If your change makes a number smaller, that is the
finding.

Two records exist so a long run's cost and its data are stated rather than
remembered: the run record carries median and p95 step time over every timed
update (`--step-p95-budget` declares the budget and records the alert), and
`tools/pack_audit.py` states a pack's end-of-sequence and split-overlap
counts (`make pack-audit PACK_DIR=...`). `tools/gate_commits.py` lists the
commits that touched the gate and whether they are signed, because a
co-author trailer is a claim and not proof.

---

## The law

### 1. Errors are returned, not raised

```rust
// Avoid panicking or leaving the failure unexplained.
let weights = self.experts[0].unwrap();
anyhow::ensure!(count > 0, "need at least one expert");

// Yes: return the error, and name the value that made it fail.
let weights = self.experts.first().ok_or_else(|| anyhow::anyhow!(
    "a mixture needs at least one expert, this one has {}",
    self.experts.len()
))?;
```

`unwrap`, `expect`, `panic!`, `todo!`, `unimplemented!` and `unreachable!` are
**denied** across all targets in `Cargo.toml`'s `[lints]` table. Fallible
test setup and fixture loading use `anyhow::Result<()>` and `?`. Use
`assert!` to check test expectations and invariants.

### 2. Errors are not swallowed

```rust
let _ = f();                        // denied
if let Ok(v) = f() { /* ... */ }    // denied
```

A `Result` that is genuinely not needed has to say so: `drop(f())` with a comment
naming why the value does not matter. Silence is how a failure becomes a number
somebody trusts.

`std::process::exit` is denied for the same reason the crate returns
`Result<()>` from `main`.

### 3. Numerical claims are certificates

Every load-bearing mathematical identity goes in `src/verify.rs` as a theorem with
a residual, not as an ad-hoc test. An exact identity gets tolerance `0.0`. A new
solver, schedule, preconditioning constant or routing rule is not done until
`dblocks verify` states and checks it.

```rust
out.push(cert(
    "solver",                       // group
    "euler_matches_the_closed_form", // stable name
    "Euler on y' = -y reproduces the closed form to the tolerance.", // the claim
    residual,                        // 0.0 means exactly satisfied
    1e-6,                            // tolerance; 0.0 for an exact identity
));
```

A certificate that cannot be set up is a **failing** certificate, not a skipped
one — hence `checks_or_failed`, which turns a group that returns `Err` into a
certificate with an infinite residual. Certificate groups return
`anyhow::Result<Vec<Certificate>>` for that reason.

### 4. Suppressions are visible and cost something

`./audit-bad-patterns.sh --strict` rejects attributes that suppress
the error-handling and source-hygiene lints across all targets.

`#[allow(clippy::all)]`, `#[allow(unused)]`, `#[allow(dead_code)]` and a
crate-level `#![allow(...)]` in `src/` are all failures. Fix the code the
attribute was covering.

One finding may be waived for one line, and the waiver must carry a reason:

```rust
let scale = (v / max * 255.0).round() as u8; // audit-allow: mirrors Nf4Tensor::decode exactly
```

A bare `// audit-allow:` waives nothing, because the reason is the part worth
reading.

### 5. Config is validated, not assumed

A constructor that can be handed a bad config returns `anyhow::Result` and names
the field at fault. `LanguageModel::new`, `DblockClassifier::new`,
`ViTDiTModel::new`, `GeometricReasoner::new` and `LmConfig::cost` are all
fallible for this reason. If you add a constructor that validates, it returns
`Result` too.

New `serde` config fields get `#[serde(default)]`, so a checkpoint sidecar
written by an older build still parses.

---

## Things that are easy to get wrong here

**Burn 0.21 API.** These cost time to learn once:

- `unsqueeze_dim::<2>(1)` — a bare `unsqueeze` hits dim 0.
- `squeeze::<1>()` takes no argument.
- `from_floats` needs rank-nesting to match the literal; rank 1 then `reshape`.
- `repeat_dim` *tiles*; document any grouping assumption it implies.
- `argmax` keeps its reduced dim. `reshape` before reading a scalar.

**Weights must be forced before they are cloned.** `force_initialization` exists
because Burn initialises lazily: `Param::clone` on an unforced parameter draws a
*different* value while keeping the same id. Clone-then-compare silently
produces two different models. Call it first.

**Integration tests run single-threaded, and that is load-bearing.** Burn's
backend RNG is a process-wide global, so two tests drawing from it at once makes
a seeded run unreproducible. `tests/resume.rs` asserts bit-identical resume and
can only do so because its binary is serialized. Do not "fix" the slowness by
raising the thread count.

**Temp files need unique names.** Parallel tests share `/tmp`; the crate's test
helpers include the process id and a counter.

**`pyproject.toml` is inert.** This is a Rust crate. The Python snippets in the
README are the original design specification, not files that exist here. Do not
try to `pip install -e .` or add Python tests — nothing will run them.

`src/geomnonclid.rs` was the one module that sat un-`mod`-declared and never
compiled, and it confirmed the rule when it was wired in: two `unreachable_pub`
errors the compiler had never seen, a formatting pass the file had never been
through, and three of its forty-seven tests failing — all three test-side
mistakes the suite itself caught (a harmonic-conjugate expectation of `1/2`
where the convention's value is `-1`, a Klein-disk "outside point" that was in
fact *on* the line it meant to parallel, and a "zero normal is refused" test
that built a non-zero normal). The production code was right each time; the
tests had never run, so nobody knew they were wrong.

`src/qwentrain.rs` used to be the second one, and cost more than that sentence
suggests: it sat unwired for the whole of Task 3b, so its eight tests — including
the bit-identical resume and the paged-optimizer round trip — had never run once.
Three real defects were inside it and were invisible until it was declared:
`QloraLinear::forward` reshaped the adapter's output to the *input's* shape, so
every projection with `d_out != d_in` was silently wrong; the resume path and the
pager partitioned `std::collections::HashMap` where the optimizer record is a
`hashbrown::HashMap`, the only `HashMap` that implements `Record`; and the tests
compared parameters by `ParamId` across two independently built trunks, which
can never match because the ids come from a process-global counter. The lesson
generalises: **an unwired module is not "not yet", it is "not checked".** Wire it
in and fix what the compiler finds before trusting any claim about it.

---

## Training feasibility on the dev laptop (for agents)

Read this before you promise a user that a model "can be trained here", or
before you start a long training run on this machine. The throughput below
was measured on a busy machine (see "Measured"); re-measure when the model
shape changes much. Recompute the times; don't round them down.

**Machine (2026-11-20):** i5-1235U (12 threads, AVX2, no AVX-512), 23 GB RAM,
**no GPU**. Training here runs on Burn's `NdArray` CPU backend. The GPU box
is a single RTX 3090 (24 GB). (Distinct from the RTX 3060 12 GB machine the
geometric-reasoning measurements and the Frontier-27B plan were run against —
different boxes; the 3060 figures in `docs/Geometric-Reasoning.md` and
`docs/Frontier-27B-Plan.md` are that machine's, not this GPU box's.)

**Rules:**

1. **NCM's speed-up is a decode result, not a training result.** The paper
   (arXiv:2610.14162) reports 10–31× fewer *generation-time* network calls
   (NFE = K level calls instead of many diffusion steps). It does not reduce
   training FLOPs, and the paper's models were trained on GPUs for
   50k–350k updates. Never cite it as a reason training is cheap.
2. **Training cost** is about `FLOPs ≈ 6 · N · D`, where N is the parameter
   count and D is the number of training tokens.
   - The unified TRISKELE generator (`ncm::generator`, the concept-field
     operator) runs its block `T = thinking_steps` times per level call
     (`T ≥ 1`; `T = 1` is one pass, plain NCM's cost). Its generator cost is
     therefore × `T`; the presets use `T = 2`.
   - At the smoke settings (prompt prefix 32, self-conditioning 0.25) the
     analytic count is ≈ 2.2 × `6 · N · D · T`: self-conditioning is ~40 % of
     a step's FLOPs, and every level call re-processes the prompt rows.
   - The NCM tokenizer (0 encoder + 1 decoder block) is cheap by comparison.
     It is trained once and shared by every field.
3. **Throughput: measured 2.7e9–1.5e10 FLOP/s** (below), for the `NdArray`
   backend in a *release* build, rising with model width. Use 7.5e9 for
   widths around 256 and 1.5e10 for 512 and up. A debug build is 10–13×
   slower: never time or train in debug.
4. **Decision rule:**
   `days ≈ 6 · N · D · T / (throughput · 86 400)`. Train here only if
   that is ≤ ~10 days. Anything bigger goes to the 3090, which is roughly
   30–100× faster.

| N (params) | D (tokens, ≈20·N) | Throughput used (measured) | Laptop time at T = 1 | Verdict |
|---|---|---|---|---|
| ~5M | ~100M | 7.5e9 (width 256) | ~4.6 days | train here (≈ 9 days at T = 2) |
| ~10M | ~200M | 7.5e9–1.5e10 (width 256–512) | ~9–19 days | borderline: 3090 at T = 2 |
| ~25M (paper's smallest, Sudoku config) | ~500M | 1.5e10 (width 512) | ~58 days | 3090 |
| ~90M (paper's TinyStories config) | ~2B | 1.5e10 measured, 2e10 extrapolated (width 768) | ~1.7–2.3 years | 3090 only |

**Why small fused models work here:**
- The on-device target is small anyway: 2–10M parameters per field.
- At D ≈ 20·N, that is 5e14–1.2e16 FLOPs: about 1 day (2M) to 9–19 days
  (10M) at the measured throughput, before the × T thinking factor. So the
  low end trains here and 10M already wants the 3090.
- 23 GB RAM holds activations for an unrolled thinking loop at these sizes.

**The real blocker is data, not compute.** The shared tokenizer corpus is
~142k tokens (`nina-data/field-corpora/all-fields.corpus.bin`, 2026-11-20;
path on the training host, not present in this checkout).
That is enough for smoke tests only; a useful specialist needs tens of
millions of tokens per field.

**Measured (2026-11-20, release build, other agents running: load average
18–54 on 12 threads, so these are lower bounds for an idle machine).**
FLOPs are counted analytically (multiply-add = 2; backward = 2 × forward for
trained parts; frozen codec and no-grad self-conditioning forwards counted
once).

- **`dblocks ncm tokenizer train --config tiny`** (L = 64, d = 64, 256 codes,
  K = 6, batch 16 = 1 024 tokens/step): 300 steps in 44.0 s, 0.147 s/step
  (debug: 573.9 s, 13× slower). ≈ 0.57 GFLOP/step, so **≈ 3.9 GFLOP/s**.
- **`dblocks ncm train --config tiny`** (width 64, 2 layers, T = 2, prompt
  32, self-conditioning 0.25, batch 8 = 768 tokens/step of which 512 are
  targets): 0.66 s/step alone, 1.04 s/step with two runs in parallel,
  1.42 s/step with five. ≈ 1.76 GFLOP/step, so **≈ 2.7 GFLOP/s**.
- **Generator width sweep** (same settings, 2 layers): **4.3** (width 128),
  **7.5** (256) and **15.3 GFLOP/s** (512, 5.95 s/step, 90.7 GFLOP/step).
- **Small-tensor overhead dominates at toy size.** Per-op overhead swamps
  matrices of width 64 and sequences of 64. Throughput roughly doubles per
  doubling of width from 256 to 512 and had not plateaued at 512, so wider
  models probably run faster per FLOP, but nothing above width 512 was
  measured.
- **A release build takes 38–56 min** on this machine when other agents
  are compiling.

Public GitHub Actions completed 40 independent Geometry3K fits, with up to
20 active jobs and 80 verified checkpoints. The single-device 4B recipe
needs about 64 GB of FP32 parameter, gradient, and AdamW state before
activations and codec buffers. A 24 GiB GPU can run smaller pilots.
Qualify a device for a full replica or verify a sharded backend before
scheduling the production run.

Use the relevant manifest for the 367 million byte-token archive or the
145,310-record combined instruction training split. The latter has about
33 million non-padding target tokens per pass. Measure training throughput
separately from NCM generation call counts.
[Training resources and worker dispatch](docs/Training-Guide.md#training-resources)

## Where things are

| Path | What lives there |
|---|---|
| `src/verify.rs` | the certificate suite — the quality gate's actual subject |
| `src/main.rs` | the `dblocks` CLI; every subcommand returns `Result` |
| `src/cheat.rs` | `dblocks cheat`: suppression, test evasion and gate tampering |
| `src/codegen_eval.rs` | n-gram decontamination and the all-or-nothing scorecard |
| `examples/evalgen.rs` | generates the repo-native coding eval (`examples/evalgen/catalogue.rs`) |
| `src/qwentrain.rs` | adapters-only engine: LoRA attach, segmented backward, paged AdamW, resume |
| `src/fieldnorm.rs` | `dblocks corpus build-field`: field datasets → cybercorpus layout, cheat-filtered |
| `Cargo.toml` `[lints]` | the enforced rule set, with the reasoning inline |
| `audit-bad-patterns.sh` | the checks the compiler cannot make |
| `scripts/` | the wider audit suite `make audit` also runs: full-matrix pattern audit (strict on production code), dead-code/wiring audit, docs gate, baselines in `scripts/*.baseline` |
| `Makefile` | `make gate` and the targets it is made of |
| `tools/gate_record.py` | what `make gate` runs, and the `build/gate.json` it writes |
| `tools/pack_audit.py` | a pack's EOS and split-overlap counts, from the pack itself |
| `tools/gate_commits.py` | the gate-affecting commits and their signature status |
| `.github/workflows/ci.yml` | the same targets, on a clean machine |
| `.githooks/pre-commit` | the fast subset; `make install-hooks` to enable |
| `src/lib.rs` | the crate overview and the error-handling contract |

---

## Working with someone else in the tree

Another agent or a teammate may be editing at the same time. Before you start:

```bash
git status --short          # what is already modified, and by whom
git log --oneline -3
```

Re-read any file you are about to edit — it may have changed since you last
looked. Do not revert a modification you did not make; ask, or work around it.

## Scope discipline

Do not refactor code the task did not ask you to touch. This repository's gate
turns an unrelated style change into a whole-file diff, and a reviewer has to
read both. If something nearby is genuinely wrong, say so rather than fixing it
in the same change.

Do not add `.md` files. The contract lives in rustdoc and in certificates;
`docs/TEAM.md` says the same.

If you find yourself wanting `#[allow]`, `unwrap`, or `as` without a guard: the
answer is usually a type change, not an attribute. `push_kv` returning what it
just stored, and a zero-width "no state" tensor instead of an `Option`, each
removed an `expect` from the crate without making a caller harder to write.
