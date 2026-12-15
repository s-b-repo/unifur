# Architecture

Detailed architecture description for DiffusionBlocks++.

> **In this repository.** `src/vit.rs` (`ViTDiTModel`,
> `ViTDiTForImageClassification`, `DbLayer`, `DbOutputHead`) and `src/dblock.rs`
> (`DblockClassifier`).
>
> The noisy class embedding takes the CLS slot; every layer is conditioned by
> adaLN-zero on a sinusoidal timestep embedding of `c_noise = 0.25 log sigma`.
> The `1/sqrt(head_dim)` attention scale is folded into the Q projection at
> initialization, so the forward pass needs no extra elementwise multiply.
>
> A layer's feed-forward is `FeedForward::{Dense, Sparse, Hierarchical, DenseSwiGlu}` — an enum rather
> than a boxed trait, so a checkpoint carries its own dense/sparse layout
> through Burn's serialization.
>
> `forward_block(range, ..)` runs only a contiguous layer window and applies
> the final norm (LayerNorm by default, RMSNorm when `norm_kind=Rms`); that primitive is what block-wise training, parallel
> spans and the loop graph are all built on.
>
> DiT initialization zeroes every adaLN modulation linear and the classifier,
> so a fresh model outputs **exactly** zero logits — certified as
> `model::dit_zero_init`.


## Overview

DiffusionBlocks++ partitions a transformer into independently trainable blocks.
Each block learns to denoise from a high noise level to a lower one, following
the EDM (Elucidating Diffusion Models) framework.

## Base Architecture: Vision Transformer (ViT)

The base model is a standard Vision Transformer (this diagram is the CIFAR
preset, `with_image_size(32, ·)`; the shipped trunk adds adaLN timestep
conditioning on every layer, omitted here):

```
Input Image (3×32×32)
    │
    ▼
Patch Embedding (16 patches of 4×4×3 = 48 dims → 128 dims)
    │
    ▼
Position Embedding (learnable, 16+1 positions)
    │
    ▼
Transformer Layer × 12
    ├── Multi-Head Self-Attention (4 heads)
    ├── LayerNorm
    ├── MLP (128 → 512 → 128)
    └── Residual Connection
    │
    ▼
Classification Head (128 → 100 classes)
```

## DiffusionBlocks Architecture

The 12 transformer layers are partitioned into B blocks (default B=3):

```
Input Image (3×32×32)
    │
    ▼
Patch Embedding
    │
    ▼
Block 0 (Layers 0-3)
    ├── AdaLN conditioning on noise level σ (per layer, not per block)
    ├── Multi-Head Self-Attention
    ├── MLP
    └── Residual Connection
    │
    ▼
Block 1 (Layers 4-7)
    ├── AdaLN conditioning on noise level σ
    ├── Multi-Head Self-Attention
    ├── MLP
    └── Residual Connection
    │
    ▼
Block 2 (Layers 8-11)
    ├── AdaLN conditioning on noise level σ
    ├── Multi-Head Self-Attention
    ├── MLP
    └── Residual Connection
    │
    ▼
Classification Head
```

## AdaLN Conditioning

Each block uses Adaptive Layer Normalization (AdaLN) to condition on the
noise level:

The shipped modulation is six-way, not `chunk(2)`: the adaLN-zero linear
emits (shift, scale, gate) for both the attention and MLP sublayers
(`src/vit.rs`), each sublayer computing `gate * (x*(1+scale) + shift)` on the
normed input with the gate zero-initialised. In Rust terms:

```rust
let (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp) =
    adaLN(sigma_embedding).chunk::<6>();
```

The sigma embedding is computed by a TimestepEmbedder (2-layer MLP with sinusoidal
embeddings).

## EDM Preconditioning

Following EDM, the denoising function uses preconditioning:

```
c_skip = σ_data² / (σ² + σ_data²)
c_out  = σ * σ_data / √(σ² + σ_data²)
c_in   = 1 / √(σ² + σ_data²)
c_noise = 0.25 * log(σ)

denoise(x, z_t, σ):
    return hidden_states * c_out + z_t * c_skip
```

## Parallel Depth Architecture

With parallel depth denoising (K=2) a *contiguous span* of blocks is executed
layer-by-layer in one shot on one latent — sequentially through the layers
(`run_layers` loop in `src/vit.rs`), not as simultaneous branches:

```
                    ┌─────────────────────────────┐
                    │     Input (pixel_values)     │
                    └──────────────┬──────────────┘
                                   │
                         ┌─────────▼─────────┐
                         │  Patch Embedding    │
                         └─────────┬──────────┘
                                   │
              ┌────────────────────┼────────────────────┐
              │                    │                    │
     ┌────────▼────────┐  ┌───────▼────────┐  ┌────────▼────────┐
     │   Block 0       │  │   Block 1      │  │   Block 2       │
     │   (σ_max → σ_a) │  │   (σ_a → σ_b)  │  │   (σ_b → σ_min) │
     │                 │  │                │  │                 │
     │  ┌───────────┐  │  │  ┌───────────┐ │  │  ┌───────────┐  │
     │  │ AdaLN(σ)  │  │  │  │ AdaLN(σ)  │ │  │  │ AdaLN(σ)  │  │
     │  └─────┬─────┘  │  │  └─────┬─────┘ │  │  └─────┬─────┘  │
     │  ┌─────▼─────┐  │  │  ┌─────▼─────┐ │  │  ┌─────▼─────┐  │
     │  │ Attention │  │  │  │ Attention │ │  │  │ Attention │  │
     │  └─────┬─────┘  │  │  └─────┬─────┘ │  │  └─────┬─────┘  │
     │  ┌─────▼─────┐  │  │  ┌─────▼─────┐ │  │  ┌─────▼─────┐  │
     │  │   MLP     │  │  │  │   MLP     │ │  │  │   MLP     │  │
     │  └─────┬─────┘  │  │  └─────┬─────┘ │  │  └─────┬─────┘  │
     └────────┼────────┘  └────────┼────────┘  └────────┼────────┘
              │                    │                    │
              └────────────────────┼────────────────────┘
                                   │
                         ┌─────────▼─────────┐
                         │   Output Head      │
                         └───────────────────┘
```

## MoE Block Architecture

With MoE routing enabled, sparse layers (every `moe_every`-th layer, router
conditioned on hidden + adaLN vector; MoSME supersedes flat MoE when both are
set) have multiple expert MLPs:

```
Input
  │
  ├──► Router (Linear → num_experts)
  │       └──► Top-K selection
  │
  ├──► Expert 0 ──┐
  ├──► Expert 1 ──┼──► Weighted sum
  ├──► Expert 2 ──┤
  └──► Expert 3 ──┘
  │
  ▼
Output
```

## Adaptive Depth Architecture

Not a per-block halting module in the diffusion sampler: `Strategy::Adaptive`
widens or narrows the executed span by batch confidence (see
[Adaptive Depth](Adaptive-Depth.md)). The halting/ACT machinery belongs to the
loop graph (`HaltingHead` in `src/loopgraph.rs`, cumulative-probability exit).

## QLoRA Block Architecture

Not in the ViT-DiT trunk: `DbLayer` construction contains Attention +
FeedForward only — no NF4/LoRA in the trunk. NF4 quantization and LoRA live
in `src/quantize.rs` (certified in the `quantize` group) and the
adapters-only trainer in `src/qwentrain.rs`; see [QLoRA](QLoRA.md).

## Model Sizes

| Model | Layers | Hidden | Heads | Params | Memory (FP16) | Memory (QLoRA) |
|---|---|---|---|---|---|---|
| ViT-S (CIFAR) | 12 | 128 | 4 | 1.2M | 2.4 MB | 0.6 MB |
| ViT-B (TinyImgNet) | 12 | 768 | 12 | 26M | 52 MB | 13 MB |
| DiT-S/B (ImageNet) | 28 | — | — | — | — | — | external DiT reference sizes; no 28-layer constructor exists in this crate |


---

See also: [Quality Gate](Quality-Gate.md) · [Training Guide](Training-Guide.md) · [Inference Guide](Inference-Guide.md) · [Home](Home.md)
