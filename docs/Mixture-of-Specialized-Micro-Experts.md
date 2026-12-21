# Mixture of Specialized Micro Experts

Boxes of small specialized experts — a `coding` box holding a Rust expert, a
Python expert and a secure-code expert; a `cybersecurity` box holding its own
specialists — with an index above every box so an inference engine can decide
what to load before loading anything.

> **In this repository.** `src/mosme.rs` (routing and the layer) and
> `src/expert_index.rs` (the manifest, with **no Burn dependency** so an external
> routing service can depend on it alone).
>
> | Piece | Type |
> |---|---|
> | Authoring document | `MosmeSpec` / `BoxSpec` / `ExpertSpec` |
> | Emitted manifest | `ExpertIndex` / `BoxEntry` / `ExpertEntry` |
> | Two-level router | `HierarchicalRouter`, `HierarchicalGates` |
> | Balance loss | `BalanceBreakdown` |
> | Layer | `MosmeFeedForward`, wired as `vit::FeedForward::Hierarchical` |
> | Trunk placement | `ViTDiTConfig::mosme`, `MosmeTrunkConfig` |
>
> | Adapter site | `MosmeAdapterBank` |
> | Model site | `MosmeEnsemble`, `SharedMicroExpert` |
>
> CLI: `dblocks experts init | list | validate | taxonomy`, and
> `dblocks train --mosme-spec boxes.json --mosme-every 2 [--shared-experts N]`.

---

## What it is

Routing happens twice. A **box router** picks domains; a per-box **expert
router** picks specialists within them. The composed gate is

```text
g(box i, expert j) = g_box(i) · g_expert(j | i)
```

Both levels are renormalized after top-k, so their product is a distribution
over `(box, expert)` pairs by construction:

```text
Σ_{i,j} g(i,j) = Σ_i g_box(i) · (Σ_j g_expert(j|i)) = Σ_i g_box(i) · 1 = 1
```

That is not a nicety. The layer output is a gate-weighted sum of expert
outputs, so if the gates did not sum to one the result would be an arbitrarily
scaled mixture rather than a convex combination — and every downstream bound,
including the convex-hull certificate on `x0`, would stop holding. It is
certified as `mosme::composed_gates_partition_of_unity`.

Boxes may be **ragged**: three coding experts and two cybersecurity experts is
fine. Each box gets its own `Linear` router rather than one padded matrix, which
avoids padding masks entirely at identical parameter cost.

---

## Why there is no single `Expert` trait

A specialist can be three different things, and they are not variants of one
idea — they sit at different levels and mix in different spaces:

| Kind | Signature | Mixed in | Valid because |
|---|---|---|---|
| MLP sub-layer | `[T,h] → [T,h]` | feature space | the result feeds a residual add |
| LoRA adapter | delta on one `Linear` | weight-delta space | branches are linear in `x`, so `Σ gₑ·x AₑBₑ = x·(Σ gₑ ΔWₑ)` |
| Micro-model | `(pixels, zt, σ) → logits` | probability space | a convex combination of distributions is a distribution |

A common trait would have to accept the union of three input shapes and return
the union of three output shapes — a sum type pretending to be a product, with
an `expect()` at every call site. Burn also removes the usual escape hatch:
`Module` is not implemented for `Box<T>`, so `Box<dyn Trait>` is unavailable.

**What is genuinely shared is the router and the index, not the expert.** So
there is one router, one balance loss and one manifest, applied at three
*sites*. A box is homogeneous in kind, and `kind` is a property of the site
rather than of the individual expert — which costs nothing, since "coding:
Rust, Python, secure-code" is naturally homogeneous.

All three sites ship: the **MLP sub-layer** (`MosmeFeedForward`), the
**adapter** site (`MosmeAdapterBank`, `src/mosme.rs:1445` — LoRA deltas over one
shared frozen `Linear`), and the **model** site (`MosmeEnsemble`,
`src/mosme.rs:1739` — whole micro-models mixed in probability space with real
sparse dispatch). Selective freezing / training modes
(`TrainingMode::{Joint,Router,Experts,Specialist}`, `TrainableSet`) also ship
(TODO 18.12–18.14, all `[x]`). A shared always-on expert is implemented as
`--shared-experts N` (requires `--mosme-spec`; 0 is bit-identical), and
`MosmeFeedForward::forward_sparse` (`src/mosme.rs:1200`) skips switched-off
experts exactly instead of evaluating them behind a zero gate.

---

## The index

Names, domains and tags cannot live inside the model. Burn gives `String`,
`bool` and `usize` fields of a `#[derive(Module)]` struct an `EmptyRecord`, so
**metadata stored in a module does not survive a checkpoint round trip**. That
is not a limitation to route around but a reason the manifest should be separate
anyway: an engine deciding *which* expert to load must read the catalogue before
it has loaded anything.

Two documents, deliberately distinct:

- **`MosmeSpec`** is what a human writes: boxes, experts, labels, tags. Input.
- **`ExpertIndex`** is what training emits: the spec plus measured shapes,
  parameter counts, per-expert content hashes, the live enabled mask, and the id
  of the checkpoint the weights sit in. Output.

Keeping them apart matters because the index makes claims about weights that
only the trainer can substantiate. The enabled flags come from the **mask**, not
from the spec — the module is the authority on what is actually switched on.

```json
{
  "schema_version": 1,
  "model_id": "dblocks-384d2b2c25dabf51",
  "site": "mlp",
  "routing": { "top_box": 1, "top_expert": 1, "hidden_size": 128, ... },
  "boxes": [
    { "id": "coding", "label": "Code", "index": 0,
      "experts": [
        { "id": "coding/rust", "label": "Rust", "index": 0, "global_index": 0,
          "kind": "mlp", "hidden_size": 128, "intermediate_size": 512,
          "enabled": true, "num_parameters": 131712,
          "weights": { "param_path": "vit.layers.mlp.boxes.0.0", "sha256": "..." },
          "tags": ["rust"] } ] } ]
}
```

`ExpertKind` is serialized with an explicit `"kind"` tag rather than serde's
default externally-tagged form, so an engine in another language does not have
to know how Rust encodes enums. `test_wire_format_is_externally_readable` pins
that.

`validate()` enforces what every consumer is entitled to assume: unique ids,
dense indices matching vec positions, a consistent flattened order, one site
kind, and **at least one enabled expert per box**. That last one is not
cosmetic: masking every logit in a box to `-inf` makes the softmax denominator
zero and yields NaN, so an index permitting it would poison a run rather than
misroute it.

---

## Adding an expert without retraining the others

An expert is switched off by adding `-inf` to its router logit.
`exp(-inf - max)` is exactly `0.0`, so:

1. the disabled expert's gate is **exactly** zero, not merely small;
2. the softmax denominator gains `+0.0`, which is exact, so every other gate is
   bit-identical to what it was;
3. `y + 0.0 · expert(x)` is exactly `y`.

Therefore growing a model is a **bit-exact identity** until the new expert is
deliberately enabled:

```rust
let grown_spec = spec.extended_with("coding", ExpertSpec::new("coding/go", "Go"))?;
let model = model.grown(&grown_spec, &config, &device)?;   // outputs unchanged
// ...train only coding/go...
model.router_mut().set_enabled(box_idx, new_idx, true)?;
```

Certified as `mosme::hot_swap_is_an_exact_identity` and
`mosme::disabled_expert_gate_is_exactly_zero`, both at tolerance **0.0**. The
mask is a `Param<Tensor>` rather than a `Vec<bool>` precisely so it persists.

`grown()` splices three tensors per widened box — the router weight, its bias,
and the mask — assuming row-major `Linear` weights, which is what
`LinearConfig::new` produces throughout this crate. `weight_dims()` asserts the
rank so a layout change cannot corrupt it silently.

---

## Balance loss

Per level, the Switch auxiliary `L = N · Σₑ fₑ pₑ`. The box level is the plain
unweighted form. The expert level is computed **per box, weighted by that box's
gate**, then combined as a convex sum over box traffic shares
`mᵢ = mean_t g_box(t, i)`:

```text
L_expert = Σᵢ mᵢ · L_i        with  Σᵢ mᵢ = 1
```

The weighting is the point. Balancing experts uniformly over all tokens would
push balance pressure into boxes the router never selects — a gradient
decoupled from actual use. A box receiving no traffic must contribute nothing,
which `test_expert_balance_ignores_boxes_with_no_traffic` checks directly.

Because `Σᵢ mᵢ = 1` exactly, `L_expert` inherits the per-level bounds termwise,
which is what `mosme::hierarchical_balance_bounds` measures.

---

## Reduction to flat MoE

With exactly one box the hierarchical path must **be** the flat
[`MoE`](MoE-Routing.md) path — same output, same balance loss, bit-for-bit — or
it is a second subtly different implementation rather than a generalization.

Softmax over a single logit is exactly `1.0`, so the degenerate box gate is
exactly `1.0`, `mᵢ = 1.0`, and the box-level loss is exactly `1`. Multiplying
by `1.0f32` and adding `0.0f32` are exact operations, and both paths share the
same `scatter_gates` and `weighted_switch_loss` kernels and the same
accumulation order.

`mosme::single_box_reduces_to_flat_moe` therefore runs at tolerance **0.0**, and
`MosmeFeedForward::as_flat()` hands back a real `MoELayer` sharing this layer's
weights so the two are compared directly rather than by re-deriving what the
flat path would have done.

> **A Burn footgun this certificate caught.** `Param` initialization is
> **lazy**, and `Param::clone` on a parameter that has not been forced yet gives
> the clone *its own* deferred initializer — Burn's own comment says
> "initializing one does not affect the other". So two clones draw **different
> random weights while keeping the same `ParamId`**. `as_flat()` looked correct
> and produced a different model. `tensor_ext::force_initialization` fixes it,
> and `test_cloning_an_unforced_module_draws_different_weights` pins the
> behaviour so nobody rediscovers it the hard way.

---

## Training modes

Which parameters a run is allowed to move:

```rust
use diffusionblocks::mosme::{TrainingMode, TrainableSet};

TrainingMode::Joint                                          // everything
TrainingMode::Router                                         // routers only, experts frozen
TrainingMode::Experts                                        // experts only, routers frozen
TrainingMode::Specialist { expert_id: "coding/rust".into() } // one expert only
```

`layer.trainable(&mode, &spec)` returns a `TrainableSet` — an allowlist of
`ParamId`s — and `set.gradients(&mut grads, &model)` collects only those. Frozen
parameters simply produce no gradient entry, so the optimizer leaves them
untouched; there is no need to also flip `require_grad`, and doing so would
change what the backward pass computes.

`test_specialist_training_moves_only_its_own_expert` takes a real optimizer step
and asserts the target expert's weights change while a sibling in the same box
and an expert in another box stay **bit-identical**.

> **Rebuild the set after any checkpoint load.** Burn's `load_record` adopts the
> *record's* `ParamId` for every parameter, so a set captured before a
> `--resume` refers to ids that no longer exist. The failure is at least loud —
> the filtered gradients come back empty, the global gradient norm is `0.0`, and
> the existing gradient gate rejects every step — but build the set from the live
> model, after all loading, and the question does not arise. It *does* survive
> `optim.step`, which preserves ids.

The full workflow for adding a specialist to a trained model:

```rust
let grown_spec = spec.extended_with("coding", ExpertSpec::new("coding/go", "Go"))?;
let model = model.grown(&grown_spec, &config, &device)?;      // bit-exact identity
let trainable = model.trainable(
    &TrainingMode::Specialist { expert_id: "coding/go".into() }, &grown_spec)?;
// ...train...
model.router_mut().set_enabled(box_idx, new_idx, true)?;      // switch it on
```

---

## Expert modules: one base, one plug-in file set per box

> **In this repository.** `src/modules.rs` (format, compose, expert training
> plan), `examples/expert_modules.rs` (CLI), and the `--train-expert` mode of
> `examples/nim_distill_low_memory.rs`.

In the coding student (`src/student.rs`) every box is one domain: `coding:rust`,
`cybersecurity:hardening`, `field:pentest`. A box with everything it owns is one
**expert module**, named `group/key` (`coding/rust`). Adding, training, swapping
or removing a module never touches another module's bytes.

### The registry

`CodeLanguage::REGISTRY` is append-only: the frozen ten (`KNOWN`, indices 0-9,
unchanged) and the thirteen languages of the domain contract
(`PROMOTED`: `ruby` = 10 ... `haskell` = 22, keys as in `domains-v1.json`).
`expert_index::CYBERSECURITY_FIELDS` holds the 18 security fields in contract
order (their positions are their indices). A config names cybersecurity boxes
in `StudentConfig::cybersecurity_boxes` (`cybersecurity:{key}`, appended after
the field boxes); empty by default and not serialized when empty, so every
existing config and recipe is byte-for-byte what it was. The contract spells
JavaScript/TypeScript `js_ts`; the frozen registry key is `jsts` (it names the
shipped box `coding:jsts` in every checkpoint), and `CodeLanguage::parse`
accepts both.

### Switching a whole box off

`HierarchicalRouter` carries an optional `[1, K]` **box mask** next to the
per-box expert masks: `0.0` for an enabled box, `-inf` for a disabled one,
added to the box-router logits before the softmax. The argument is the one
above, one level up: the disabled box's gate is exactly zero, every other gate
is bit-identical, and its experts contribute `0 * expert(x) = 0` exactly. A
router built with every box enabled has no mask (`None`), adds nothing, and so
computes exactly what it always did; a checkpoint saved before the mask existed
loads with `None` (`test_a_router_saved_before_box_masks_loads_unchanged`).
The flag lives in the spec (`BoxSpec::enabled`, omitted from JSON when `true`)
and in the config (`StudentConfig::disabled_boxes`), so every construction
path builds the mask.

Certified at tolerance **0.0**: `mosme::disabled_box_growth_is_identity`
(growing a layer by a disabled box, `top_box` 1 and 2) and
`mosme::disabled_box_gate_is_exactly_zero`.

### What a module owns, and the directory

| Owner | Tensors |
|---|---|
| module `g/k` (box index `b`) | at every MoSME site and in the probe: `expert_routers.b.*`, `masks.b`, column `b` of the box router's weight, its bias entry (and selection-bias entry); at every MoSME site: `boxes.b.*.*` (the micro experts) |
| base | everything else: embedding, time embedder, attention, norms, adaLN, dense feed-forwards, geometric stream, readout |
| neither | the box mask: composition decides it |

```text
manifest.json                    sorted index of every file (rewritten by `index`)
config.json                      the base student config
base/base.json                   base part: base digest, config, layout, files
base/{embed,head,norm}.safetensors, base/layer-000.safetensors ...
experts/<group>/<key>/expert.json             trained_against_base, module digest, files
experts/<group>/<key>/layer-NNN.safetensors   one per MoSME layer
experts/<group>/<key>/probe.safetensors       the probe-router slice
```

Each file is plain safetensors (`F32` little endian, header padded to 8
bytes, tensors tiling the data section in sorted name order), readable by
Peregrine's reader and by `import::open_index`. Tensor names follow Peregrine's
`model.layers.{i}.` convention; expert tensors are box-relative
(`model.layers.3.mlp.experts.1.fc_in.weight`, `probe.box_router.weight`) and
record the Burn parameter path with a `{box}` placeholder, so the same files
compose into any layout. Every file entry carries its sha256, the tensors'
dtype, shape, parameter path and slice kind, and its trunk layer.

### Compose, and the absent expert

`ModuleStore::compose` builds a student from the base and any subset of the
stored modules. Under the **full** layout the base's box list is kept (box
indices match the base) and a box without a selected module is zero-filled and
disabled; the **minimal** layout builds only the selected boxes. An expert
whose `trained_against_base` is not the store's base digest is refused, as is a
second base exported over a store. Certified at tolerance **0.0**:
`mosme::module_export_import_round_trip` (export, import, `parameter_digest`
and logits equal), `mosme::absent_module_is_an_exact_identity` (composing
without one module, full or minimal, gives exactly the logits of the original
student with that box disabled) and `mosme::module_files_tile_and_reread_exactly`.

### Expert-only training

`ExpertTrainingPlan` names what one expert run may move: the module's own
expert routers and micro experts (exclusive tensors) and the box routers'
weight and bias, which every module shares column by column. Their gradient is
masked to the module's column before the optimizer sees it, and after every
step the other columns are put back bit for bit (an optimizer with decoupled
weight decay, or a `-0.0` turned `+0.0`, would otherwise move them). Masks and
selection biases are never trainable. `test_expert_training_moves_only_its_own_module`
takes an AdamW step with weight decay and checks the base and every other
module are bit-identical while the trained one moved.

`nim_distill_low_memory --train-expert <box>/<key> --base-modules <dir>`
trains the composition of the base with that **one** module (minimal layout;
grown with seeded fresh weights and a zero router column when the store lacks
it). That isolation is deliberate: an expert's training does not depend on
which other experts exist, so jobs can run in any order or in parallel. Its
cost: with one box enabled, the box router's softmax is constant, so the
module's box-router column gets no gradient beyond the z-loss (it stays at
zero from a grown start). Routing *between* independently trained modules
composed together is therefore not learned by these runs; it is the request
router's job (compose the module a request needs) or a later router-only pass.

The default dense forward evaluates every expert of every box and gates them,
so a forward costs every resident box's experts, enabled or not;
`forward_sparse` (`src/mosme.rs`) skips switched-off boxes and experts, while
`forward_token_sparse` (`src/mosme.rs`, certified at `0.000e0` forward+grad
residual in `mosme::token_sparse_matches_dense_forward_and_grads`) gathers only
routed tokens (`gate > 0`) per active expert via `select` / `select_assign`
(default on in `specialist_step_rows` and `--train-expert`). The minimal layout
keeps an expert run's resident memory to the base plus one box, and
`forward_token_sparse` cuts active expert FFN FLOPs in half on 2-expert boxes
(and up to `10×–24×` on multi-box trunks). Above the trunk sits the hierarchical
prompt
router (`src/hrouter.rs`, `dblocks route` / `dblocks router train`, `router`
group) and the rotating-cohort policy (`src/cohort.rs`, `cohort` group —
coverage/replay/gatekeeping decisions only; no trainer consumes them yet).
The serving/selection layer is `src/routing_experts.rs` (`ModuleServing`),
distinct from `src/modules.rs` (compose/train).

### Folder-of-specialists: Layered Module Store vs. Standalone Models

Two ways to keep one folder of independent coding specialists exist in this crate:

| Approach | Layout on disk | Pros | Tradeoffs |
|---|---|---|---|
| **Layered module store** (`src/modules.rs`, recommended) | `base/layer-000..N.safetensors` + `experts/coding/<lang>/layer-NNN.safetensors` | Frozen base is stored and trained once; every coding specialist trains in isolation (`--train-expert coding/<lang> --init-expert-from field/general --freeze-degenerate-routers`) without touching sibling bytes; `LayoutPolicy::Minimal` loads only `base + selected expert(s)` so unselected specialists cost zero RAM and zero FLOPs; natively served by `peregrine-serve --nina-modules`. | All experts share the base's architecture and `base_digest`. |
| **Standalone specialist models** (`src/nina.rs` + `src/hrouter.rs`, or `MosmeEnsemble`) | `<root>/models/coding/<lang>/<checkpoint>.mpk` indexed in `registry.json` (Merkle-chained log) | Each language is a completely independent checkpoint (can differ in width, depth, or objective); routed per prompt by `dblocks route` (L3 `MetaRouter` → L2 `CategoryRouter` → L1 `.mpk`), or mixed in probability space for classifiers via `MosmeEnsemble::forward_sparse`. | Duplicates base parameters and general syntax training `N`× across languages. |

### Serving off disk with Peregrine and infinite memory with Subnext

The sibling `peregrine` and `subnext` repositories connect directly to a `ModuleStore`:

1. **Peregrine (`peregrine-serve --nina-modules` + `peregrine-core::module_store`):**
   - `peregrine-core::module_store::ModuleStore` indexes `manifest.json`, `base/layer-*.safetensors`, and `experts/<group>/<key>/layer-*.safetensors`, reading requested layer slices in parallel (`io_uring` or positional `pread` thread pool) with mandatory SHA-256 verification before use.
   - `peregrine-serve --nina-modules <store> --nina-decoder <dblocks> --nina-root <root> --nina-sessions <dir>` exposes OpenAI-compatible `/v1/models` (`nina/auto` plus every `nina/<box>/<key>`) and `/v1/chat/completions`, holding zero model weights while idle (~7.4 MiB RSS) and composing only `base + selected expert(s)` on demand per request (auto-routed by `routing_experts::classify` + `domain_files`, or explicit `nina/coding/<lang>`).
   - **Scope note on layer-by-layer execution:** In `--nina-modules` mode, Peregrine keeps all unselected specialist folders on disk and invokes `dblocks nina chat --modules` to compose and run the active `base + 1 expert` in Burn RAM. Peregrine's native per-layer `COLI_STREAM=1` transformer streaming engine (`peregrine-engine --model`) currently executes GLM-5.2, DeepSeek-V3, Step-5, and Qwen4 checkpoints rather than Burn `GeometricStudent` modules.
2. **Subnext (`dcr context-read` via `src/nina/context.rs`):**
   - Pin the `subnext` `dcr` binary and its SHA-256 in `<root>/control/subnext.json` (`0600` permissions inside a `0700` `control/` directory — keep `<root>` on a local POSIX filesystem such as ext4, not an exFAT USB mount whose permissions are fixed at `0755`).
   - Ingest long-lived memory per field (`<root>/subnext/{coding,general,field}`) with `dcr --store ... ingest`, `checkpoint`, and `verify`. Every `dblocks nina chat --modules` turn (direct or via `peregrine-serve --nina-modules`) queries `dcr context-read --budget 768` for the routed group (`coding`, `general`, or `field`), validates both state-node (`path == id`) and Evidence-span (`evid_*` → `s_*`) provenance, and injects the bounded working set alongside optional `--nina-sessions` durable conversation history.

---

## Usage

```bash
# Scaffold a spec.
dblocks experts init --out boxes.json \
    --box coding:rust,python,secure \
    --box cyber:netsec,malware

dblocks experts list --index boxes.json

# Train with expert boxes on every second trunk layer. The manifest is written
# next to the content-addressed checkpoint and keyed by its hash.
dblocks train --mosme-spec boxes.json --mosme-every 2 --steps 2000

dblocks experts validate --index checkpoints/dblocks-<hash>.index.json
dblocks verify --group mosme
```

`--mosme-spec` and `--moe-every` are mutually exclusive: they contend for the
same feed-forward slot, and the hierarchical path already generalizes the flat
one.

---

## Sizing boxes from other labs' numbers

Industry consensus for small MoE, mapped to boxes:

- **Fine-grained beats few-large.** Granularity studies (100+ runs, 129M–3.7B)
  put the sweet spot at expert width `FFN/4`–`FFN/8` sub-1B; OLMoE (1.3B
  active) runs 64 experts top-8; Qwen3 segments `moe_inter = dense_inter/8`
  (128 top-8); Kimi K2 pushes sparsity 48 (384 top-8+1). Start boxes at
  16–32 tiny experts, top-3/4 — not 8 large ones.
- **Shared expert: yes-but-one.** DeepSeekMoE, Kimi K2, GLM-4.5, Hunyuan and
  MiniMax M2 all carry exactly one shared expert; OLMoE is the outlier (none
  at 1B, arguing it kills routing combos). One shared + routed rest is the
  safe default; zero shared is the experiment. In this crate the shared path
  is implemented (`--shared-experts N`, always-on `SharedMicroExpert` added to
  the routed output; zero shared experts is bit-identical to no shared path).
- **Balance globally, decay the pressure.** Qwen's global-batch study: sync
  the load fraction across the batch (micro-batch balancing kills
  single-domain specialization — the failure this crate refuses for MoSME in
  `TODO.md` 23.4). DeepSeek V3's schedule (bias-rate 1e-3, then 0) and
  `--balance-schedule anneal` are the same lesson: balance early, specialize
  late. Watch the `load H` / `token H` columns, not just the loss.
- **Aux loss small or zero.** V3 keeps `1e-4` seq-aux + z-loss `1e-3`
  (ST-MoE's value); large balance weights degrade the LM loss directly.
- **Upcycle, don't start sparse.** Komatsuzaki et al.: train dense, copy each
  MLP into N experts, then specialize — beats from-scratch sparse below ~120%
  extra budget. Cheapest path to a first MoSME readout: dense warmup, then
  `extended_with` new experts (a bit-exact identity until enabled).
- **RL later: sequence-level, never token-clip on MoE.** Qwen's GSPO paper is
  explicit that token-level GRPO collapses high-sparsity MoE routing; use
  sequence ratios when that phase comes.

## Shipped sites and modes (TODO 18.12–18.14)

- **Selective freezing** (18.12) — `TrainingMode::{Joint,Router,Experts,
  Specialist}` with `TrainableSet`, built on `GradientsParams::from_params`
  plus `burn::module::list_param_ids`. The hazard to design around: `ParamId`
  does **not** survive `load_record`, so a trainable set captured before a
  `--resume` is stale and must be rebuilt after load.
- **Adapter site** (18.13) — `MosmeAdapterBank`: experts as LoRA deltas over
  one shared frozen `Linear`, reusing `quantize::LoraAdapter`, whose
  zero-initialized `B` makes a fresh adapter an exact no-op for *any* routing
  condition.
- **Model site** (18.14) — `MosmeEnsemble`: whole micro-models mixed in
  probability space, with real sparse dispatch (`forward_sparse` never
  evaluates an unselected specialist) and per-expert checkpoints.

---

See also: [Quality Gate](Quality-Gate.md) · [MoE Routing](MoE-Routing.md) · [QLoRA](QLoRA.md) · [Language Modeling](Language-Modeling.md) · [Training Guide](Training-Guide.md) · [Home](Home.md)
