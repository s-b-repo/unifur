# FAQ

Frequently asked questions about DiffusionBlocks++.

> **In this repository.** Answers below that reference Python APIs describe
> the original design spec. The implementation is a Rust crate — see
> [Home](Home.md) for the module map and [`TODO.md`](../TODO.md) for what is
> and is not implemented.


## General

### What is DiffusionBlocks++?

DiffusionBlocks++ is an extension of the DiffusionBlocks framework (ICLR 2026)
that partitions transformer networks into independently trainable blocks.
It adds parallel depth denoising, consistency training, flow matching, MoE
routing, block distillation, adaptive depth, and QLoRA support.

### How does it differ from the original DiffusionBlocks?

The original DiffusionBlocks trains one block per step. DiffusionBlocks++ adds:

- **Parallel training**: Train K blocks simultaneously
- **Consistency losses**: Blocks cooperate at boundaries
- **Advanced solvers**: DPM-Solver++, DDIM for fast inference
- **Flow matching**: Alternative to EDM score matching
- **MoE routing**: Experts specialize in noise regimes
- **Block distillation**: Compress N blocks → fewer blocks
- **Adaptive depth**: Skip blocks when confident
- **QLoRA**: 4-bit training for memory efficiency

### What tasks does it support?

- Image classification (ViT) — implemented
- **Causal language modeling** — implemented (`lm.rs`), over the same trunk:
  byte tokenizer, tied head, KV cache, streamed corpora. See
  [Language Modeling](Language-Modeling.md). Loading pretrained Llama- or
  Mistral-class weights is out of scope; the trunk trains from scratch
- Image generation (DiT) — the ViT-DiT backbone is implemented as a
  classification denoiser; standalone image generation is planned
- Masked-diffusion text generation — planned
- Multi-task learning — planned

## Training

### What hardware does Nina training need?

Standard public GitHub Actions jobs handle the four-step CPU preflight and
independent small fits. The full 4B generator takes about 64 GB of FP32
parameter, gradient and AdamW state before activations and codec buffers.
Choose an accelerator and checkpoint storage using a measured footprint and
throughput for the target shape. [Nina training resources](Training-Guide.md#training-resources)

### How much memory does it use? How long does training take?

No GPU memory or wall-clock table is reproduced here: none has been measured
for this crate (the dev machine has no GPU; see `AGENTS.md` for the measured
CPU throughput and the training-cost rule `6·N·D`). Claims like "Parallel K=2
reaches equal quality faster" are UNKNOWN with named harnesses in
[Claims](Claims.md) — e.g. `dblocks sweep --grid num_blocks=1,2,3 --dataset
cifar100`. QLoRA here is storage quantization (NF4-resident, dequantised to
f32 for the matmul), so do not budget a measured memory saving from it.

### Can I use my own dataset?

The image path accepts `synthetic`, `cifar100` and `tiny-imagenet`
(`DatasetChoice` in `src/train.rs`); custom image data goes through the
fixed-record streaming format in `src/rawdata.rs` (`RawImageDataset`,
`StreamingSplit`). Text corpora are tokenized with `dblocks lm tokenize`
into the u16 corpus format in `src/corpus.rs`. There is no Python data
module in this crate.

## Inference

### Which solver should I use?

Valid `--solver` values are `euler|heun|ddim|dpmpp2m|dpmpp3m` (the sample
default is `euler` with `--num-inference-steps 3`). Which solver is best at
equal compute is unmeasured here (UNKNOWN, [Claims](Claims.md)); compare with
`dblocks bench --json` on a trained checkpoint. Note the CLI's `ddim` parses
as η=1.0 (ancestral). Step counts in the original design spec
(10–30) are literature expectations, not measurements in this repo.

### What is classifier-free guidance?

Guidance improves quality by extrapolating away from the unconditional
prediction:

```
x0 = x0_uncond + scale * (x0_cond - x0_uncond)
```

Higher scale → sharper conditioning, less diversity, and past some point worse
fidelity. The values `--guidance 3.0` / `--guidance-rescale 0.7` below are
*examples*, not tuned recommendations (no quality claim here is swept; see
[Claims](Claims.md)).

Two things worth knowing here. "Unconditional" means a **zero image**, not a
learned null embedding — this model has no null token, and a learned one is the
natural upgrade if guidance proves worth training for. And `--guidance 1.0`
returns the conditional estimate *bitwise*, not via `u + 1*(c - u)`, which is
equal only in exact arithmetic. Details:
[Accuracy Improvements](Accuracy-Improvements.md).

### Can it plan ahead instead of taking the greedy step?

Yes, on both paths. `dblocks sample --planned` scores candidate
`(sigma, span)` pairs and short rollouts of what follows them;
`dblocks lm generate --lookahead N` scores candidate token *continuations* and
commits only the first token.

Both are certified to reduce **exactly** to the greedy policy at depth 0, and
both enforce a hard evaluation budget — the allowance is handed to the scoring
function before it does the work, not applied afterwards. See
[Next-Step Planning](Next-Step-Planning.md).

### How does adaptive depth work?

Two mechanisms: `Strategy::Adaptive` widens the executed span while batch
confidence is below threshold and narrows it again once confident; the loop
graph's ACT halting head instead exits when the *cumulative* halting
probability crosses its threshold (default 0.99), skipping the rest. See
[Adaptive Depth](Adaptive-Depth.md).

## Troubleshooting

### Out of memory during training

Solutions:
1. Reduce batch size: `--batch-size 64`
2. Narrow the span: `--strategy sequential --k 1`
3. On the CPU dev machine, prefer streaming datasets (`--streaming`) so the
   corpus need not fit in RAM. (Gradient checkpointing exists as
   `--grad-checkpointing` on the image trainer; there is no `--use-qlora`
   flag — quantization is `src/quantize.rs`/`src/qwentrain.rs`, not a train
   flag.)

### Why is one block's loss two orders of magnitude larger than another's?

Because the EDM weight `w(sigma) = (sigma^2 + sigma_d^2)/(sigma*sigma_d)^2`
diverges as sigma goes to zero, and the block owning the low-noise end inherits
that. This repository measured 13.4 for block 0 against 1909.8 for block 2 — a
~140x spread — and it is expected from the objective, not a bug.

It still matters: a shared trunk trained on a sum of terms that differ by two
orders of magnitude is, in effect, trained almost entirely on the largest one.
Three flags address it:

```bash
dblocks train --normalize-block-loss     # equalize on the geometric mean
dblocks train --uncertainty 1.0          # learn the per-sigma scale and divide it out
dblocks train --importance-bins 16       # spend samples where the loss varies
```

`--uncertainty` is the principled one: at its optimum the gradient becomes that
of *log* loss, which is invariant to any per-sigma rescaling — so no weighting
convention can reintroduce the imbalance. See
[Loss Reduction](Loss-Reduction.md).

### Poor convergence

Solutions:
1. Use a schedule with warmup and decay: `--lr-schedule wsd` (the `q1`
   quality-profile default for `lm train`) or `--lr-schedule cosine`
2. Clip the global gradient norm: `--clip-norm 1`
3. Normalize per-block losses: `dblocks train --normalize-block-loss` (see
   the block-loss question above)
4. Inspect the sigma schedule with `dblocks sigmas` and the JSONL run log
   (`--log-file`); there is no hosted W&B integration

### Slow inference

Solutions:
1. Use DPM-Solver++: `--solver dpmpp2m` (or `dpmpp3m`)
2. Reduce steps: `--num-inference-steps 10`
3. Enable adaptive depth: `--strategy adaptive`
4. Use DDIM: `--solver ddim`

## Contributing

### How do I contribute?

1. Pick an item from [TODO.md](../TODO.md)
2. Create an issue describing your plan
3. Fork, implement, and submit a PR
4. Update documentation

### What's the priority order?

Phases 1–11 are long landed. Current open work and its blockers are listed in
[`TODO.md`](../TODO.md)'s roadmap table and Remaining table — read the
blocker named there rather than a fixed order here.

### How do I build and run it?

```bash
cargo build --release
./target/release/dblocks --help
```

Rebuild before quoting certificate counts: `target/release/dblocks` can be
older than `src/` (the recorded gate passes its binary revision in
`build/gate.json`). The full contract is `make gate`.

## Citation

### How do I cite this work?

Please cite the original DiffusionBlocks paper:

```bibtex
@inproceedings{shing2026diffusionblocks,
  title     = {DiffusionBlocks: Block-wise Neural Network Training via Diffusion Interpretation},
  author    = {Makoto Shing and Masanori Koyama and Takuya Akiba},
  booktitle = {The Fourteenth International Conference on Learning Representations},
  year      = {2026},
  url       = {https://openreview.net/forum?id=pwVSmK71cS}
}
```

## License

### What license is this?

Apache 2.0. See [LICENSE](../LICENSE).

### Can I use this commercially?

Yes, Apache 2.0 permits commercial use.
