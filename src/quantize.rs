//! QLoRA: 4-bit NormalFloat quantization plus low-rank adapters
//! (roadmap Phase 9).
//!
//! Two independent pieces that compose into QLoRA (Dettmers et al., 2023):
//!
//! 1. [`Nf4Block`] / [`Nf4Tensor`]: blockwise NF4 quantization. Weights are
//!    split into blocks of [`BLOCK_SIZE`]; each block is divided by its
//!    absolute maximum so its values land in `[-1, 1]`, then every value is
//!    mapped to the nearest of 16 levels drawn from the *quantiles of a
//!    standard normal*. The levels are information-theoretically optimal for
//!    normally distributed weights, which is what neural-network weight blocks
//!    approximately are -- and the absmax normalization is what makes that
//!    assumption hold per block rather than globally.
//!    [`Nf4Tensor::with_double_quantization`] additionally quantizes the
//!    per-block scales themselves to 8 bits, the "double quantization" of the
//!    paper, taking the amortized overhead from 32 to ~8.5 bits per block.
//!
//! 2. [`LoraAdapter`]: a rank-`r` update `dW = (alpha / r) * B A` with `B`
//!    zero-initialized, so an adapted layer starts *exactly* equal to the
//!    frozen base layer and training only ever moves it deliberately.
//!
//! [`QLoraLinear`] combines them: a frozen NF4 base weight plus a trainable
//! `f32` adapter, which is the whole point of QLoRA -- the memory of 4-bit
//! weights with the trainability of full precision.
//!
//! Quantization here is *storage* quantization: values are dequantized to
//! `f32` before the matmul, exactly as bitsandbytes does. The saving is in
//! resident weight memory, not in arithmetic throughput.

use std::sync::Arc;

use burn::{
    module::{Module, ModuleMapper, Param},
    tensor::{backend::Backend, Distribution, Tensor},
};
use burn_nn::{Linear, LinearConfig};

/// Values per quantization block. 64 matches the QLoRA default.
pub const BLOCK_SIZE: usize = 64;

/// The 16 NF4 levels: quantiles of a standard normal, rescaled so the extreme
/// levels sit exactly at `-1` and `+1` and zero is exactly representable.
///
/// Exact representation of zero matters: padding, masked entries and pruned
/// weights must survive a round trip unchanged, which a symmetric 16-level
/// grid without a zero would not guarantee.
///
/// These are the QLoRA paper's / bitsandbytes' published NF4 values
/// (`create_normal_map(offset=0.9677083)`), so a code here means what it means
/// in every other NF4 implementation.
pub const NF4_LEVELS: [f32; 16] = [
    -1.0,
    -0.696_192_8,
    -0.525_073_05,
    -0.394_917_5,
    -0.284_441_38,
    -0.184_773_43,
    -0.091_050_036,
    0.0,
    0.079_580_3,
    0.160_930_2,
    0.246_112_3,
    0.337_915_24,
    0.440_709_83,
    0.562_617,
    0.722_956_84,
    1.0,
];

/// One quantized block: 4-bit codes plus the `f32` scale they share.
#[derive(Debug, Clone, PartialEq)]
pub struct Nf4Block {
    /// One code in `0..16` per value (stored one per byte; packing two codes
    /// per byte is a storage detail that does not change the numerics).
    pub codes: Vec<u8>,
    /// Absolute maximum of the block before quantization.
    pub absmax: f32,
}

/// A tensor stored as NF4 blocks.
#[derive(Debug, Clone)]
pub struct Nf4Tensor {
    blocks: Vec<Nf4Block>,
    /// Logical element count (the last block may be shorter than
    /// [`BLOCK_SIZE`]).
    len: usize,
    /// Set when the per-block scales are themselves quantized: the 8-bit
    /// codes and the shared scale of scales.
    double_quantized: Option<DoubleQuantScales>,
}

/// Second-level quantization of the per-block `absmax` values.
#[derive(Debug, Clone)]
struct DoubleQuantScales {
    codes: Vec<u8>,
    scale_of_scales: f32,
}

impl Nf4Tensor {
    /// Quantize `values` blockwise.
    pub fn quantize(values: &[f32]) -> Self {
        let blocks = values
            .chunks(BLOCK_SIZE)
            .map(|chunk| {
                let absmax = chunk.iter().fold(0.0f32, |acc, v| acc.max(v.abs()));
                let codes = chunk
                    .iter()
                    .map(|&v| {
                        // An all-zero block has no scale; every value maps to
                        // the exact zero level.
                        if absmax == 0.0 {
                            nearest_level_code(0.0)
                        } else {
                            nearest_level_code(v / absmax)
                        }
                    })
                    .collect();
                Nf4Block { codes, absmax }
            })
            .collect();
        Self {
            blocks,
            len: values.len(),
            double_quantized: None,
        }
    }

    /// Additionally quantize the per-block scales to 8 bits ("double
    /// quantization"): the scales share one `f32`, so per-block overhead falls
    /// from 32 bits to 8 + 32/`num_blocks`.
    pub fn with_double_quantization(mut self) -> Self {
        let max_scale = self.blocks.iter().fold(0.0f32, |acc, b| acc.max(b.absmax));
        let codes = self
            .blocks
            .iter()
            .map(|b| {
                if max_scale == 0.0 {
                    0u8
                } else {
                    // Scales are non-negative, so the full 0..=255 range is
                    // spent on [0, max_scale].
                    (b.absmax / max_scale * 255.0).round().clamp(0.0, 255.0) as u8
                }
            })
            .collect();
        self.double_quantized = Some(DoubleQuantScales {
            codes,
            scale_of_scales: max_scale,
        });
        self
    }

    /// Whether the scales are themselves quantized.
    pub fn is_double_quantized(&self) -> bool {
        self.double_quantized.is_some()
    }

    /// Number of quantized values.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// Effective scale of block `i`, honouring double quantization.
    fn block_scale(&self, i: usize) -> f32 {
        match &self.double_quantized {
            None => self.blocks[i].absmax,
            Some(dq) => dq.codes[i] as f32 / 255.0 * dq.scale_of_scales,
        }
    }

    /// Reconstruct the `f32` values.
    pub fn dequantize(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.len);
        for (i, block) in self.blocks.iter().enumerate() {
            let scale = self.block_scale(i);
            out.extend(block.codes.iter().map(|&c| NF4_LEVELS[c as usize] * scale));
        }
        out
    }

    /// Resident bits per stored value, including the scale overhead. This is
    /// the number the whole scheme exists to reduce, so it is computed rather
    /// than quoted.
    pub fn bits_per_value(&self) -> f64 {
        if self.len == 0 {
            return 0.0;
        }
        let payload = 4.0 * self.len as f64;
        let scales = match &self.double_quantized {
            None => 32.0 * self.blocks.len() as f64,
            Some(_) => 8.0 * self.blocks.len() as f64 + 32.0,
        };
        (payload + scales) / self.len as f64
    }
}

/// Nearest NF4 level to `v` (which must already be normalized to `[-1, 1]`).
///
/// Linear scan over 16 entries: branch-free enough at this size, and it keeps
/// the level table the single source of truth rather than duplicating it as
/// hard-coded thresholds.
fn nearest_level_code(v: f32) -> u8 {
    let mut best = 0usize;
    let mut best_dist = f32::INFINITY;
    for (i, &level) in NF4_LEVELS.iter().enumerate() {
        let d = (v - level).abs();
        if d < best_dist {
            best_dist = d;
            best = i;
        }
    }
    best as u8
}

/// How the per-block scales of a [`PackedNf4Tensor`] are stored.
#[derive(Debug, Clone, PartialEq)]
enum PackedScales {
    /// One `f32` absmax per block.
    F32(Arc<[f32]>),
    /// 8-bit codes plus the one shared `f32` scale of scales ("double
    /// quantization", computed exactly as
    /// [`Nf4Tensor::with_double_quantization`]).
    DoubleQuantized {
        codes: Arc<[u8]>,
        scale_of_scales: f32,
    },
}

/// Packed 4-bit NF4 storage: the same numerics as [`Nf4Tensor`] at half the
/// bytes (plus the scale overhead), built for weight-RESIDENT models whose
/// simulated one-code-per-byte form would still be too large (the 27B trunk
/// is ~14 GB packed versus ~111 GB f32).
///
/// Two codes per byte, LOW NIBBLE FIRST: value `2i` lives in bits 0..4 of
/// byte `i`, value `2i+1` in bits 4..8. Codes are produced by
/// [`Nf4Tensor::quantize`] itself (the simulated form stays the single
/// source of quantization truth) and dequantization multiplies the same
/// levels by the same scales in the same order, so
/// [`PackedNf4Tensor::dequantize`] is BIT-IDENTICAL to
/// [`Nf4Tensor::dequantize`] for the same input -- packing is a storage
/// detail, exactly as [`Nf4Block`]'s doc comment promises.
#[derive(Debug, Clone, PartialEq)]
pub struct PackedNf4Tensor {
    /// `ceil(len / 2)` bytes, two codes per byte, low nibble first.
    /// Wrapped in `Arc` so cloning a packed tensor is O(1).
    codes: Arc<[u8]>,
    /// Logical element count (the last block may be short, and the last
    /// byte's high nibble may be unused).
    len: usize,
    num_blocks: usize,
    scales: PackedScales,
}

impl PackedNf4Tensor {
    /// Quantize `values` blockwise (f32 scales). Codes come from
    /// [`Nf4Tensor::quantize`] so the two forms can never disagree.
    pub fn quantize(values: &[f32]) -> Self {
        let simulated = Nf4Tensor::quantize(values);
        let num_blocks = simulated.blocks.len();
        let mut codes = Vec::with_capacity(values.len().div_ceil(2));
        for block in &simulated.blocks {
            for pair in block.codes.chunks(2) {
                let low = pair[0];
                let high = pair.get(1).copied().unwrap_or(0);
                codes.push(low | (high << 4));
            }
        }
        Self {
            codes: Arc::from(codes),
            len: values.len(),
            num_blocks,
            scales: PackedScales::F32(simulated.blocks.iter().map(|b| b.absmax).collect()),
        }
    }

    /// Additionally quantize the per-block scales to 8 bits, with the same
    /// formula [`Nf4Tensor::with_double_quantization`] uses on the same
    /// values, so the reconstruction stays bit-identical.
    pub fn with_double_quantization(mut self) -> Self {
        let scales = match &self.scales {
            PackedScales::F32(scales) => Arc::clone(scales),
            // Idempotent: re-doubling changes nothing.
            PackedScales::DoubleQuantized { .. } => return self,
        };
        let max_scale = scales.iter().fold(0.0f32, |acc, s| acc.max(*s));
        let codes: Arc<[u8]> = scales
            .iter()
            .map(|s| {
                if max_scale == 0.0 {
                    0u8
                } else {
                    // Scales are non-negative, so the full 0..=255 range is
                    // spent on [0, max_scale] -- the same rounding
                    // `Nf4Tensor::with_double_quantization` applies.
                    (s / max_scale * 255.0).round().clamp(0.0, 255.0) as u8 // audit-allow: mirrors Nf4Tensor::with_double_quantization exactly
                }
            })
            .collect();
        self.scales = PackedScales::DoubleQuantized {
            codes,
            scale_of_scales: max_scale,
        };
        self
    }

    /// Whether the scales are themselves quantized.
    pub fn is_double_quantized(&self) -> bool {
        matches!(self.scales, PackedScales::DoubleQuantized { .. })
    }

    /// Number of quantized values.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn num_blocks(&self) -> usize {
        self.num_blocks
    }

    /// One code of value `i` (low nibble first).
    fn code(&self, i: usize) -> u8 {
        let byte = self.codes[i / 2];
        if i.is_multiple_of(2) {
            byte & 0x0F
        } else {
            byte >> 4
        }
    }

    /// Effective scale of block `i`, honouring double quantization (same
    /// formula as [`Nf4Tensor::block_scale`]).
    fn block_scale(&self, i: usize) -> f32 {
        match &self.scales {
            PackedScales::F32(scales) => scales[i],
            PackedScales::DoubleQuantized {
                codes,
                scale_of_scales,
            } => {
                codes[i] as f32 / 255.0 * scale_of_scales // audit-allow: u8 -> f32 scale decode, mirrors Nf4Tensor
            }
        }
    }

    /// Reconstruct the `f32` values, block by block in the same order as
    /// [`Nf4Tensor::dequantize`] -- bit-identical to it.
    pub fn dequantize(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.len);
        for block in 0..self.num_blocks {
            let scale = self.block_scale(block);
            let start = block * BLOCK_SIZE;
            let end = (start + BLOCK_SIZE).min(self.len);
            for i in start..end {
                out.push(NF4_LEVELS[self.code(i) as usize] * scale);
            }
        }
        out
    }

    /// Reconstruct only the requested rows from a packed row-major matrix of
    /// width `row_width`, in the exact order of `ids`, without allocating the
    /// full dequantized matrix.
    ///
    /// Handles both plain `F32` and `DoubleQuantized` scales and arbitrary
    /// `row_width` (including widths that do not divide [`BLOCK_SIZE`]),
    /// producing values bit-identical to slicing [`Self::dequantize`].
    pub fn dequantize_rows(&self, ids: &[usize], row_width: usize) -> anyhow::Result<Vec<f32>> {
        anyhow::ensure!(row_width > 0, "row_width must be positive, got 0");
        anyhow::ensure!(
            self.len.is_multiple_of(row_width),
            "packed length {} is not divisible by row_width {row_width}",
            self.len
        );
        let num_rows = self.len / row_width;
        let total = ids.len().checked_mul(row_width).ok_or_else(|| {
            anyhow::anyhow!(
                "dequantize_rows output size overflow: {} * {row_width}",
                ids.len()
            )
        })?;
        let mut out = Vec::with_capacity(total);
        for &row_id in ids {
            anyhow::ensure!(
                row_id < num_rows,
                "row id {row_id} out of range for {num_rows} rows (len={}, row_width={row_width})",
                self.len
            );
            let start = row_id * row_width;
            let end = start + row_width;
            let mut block = start / BLOCK_SIZE;
            let mut scale = self.block_scale(block);
            for i in start..end {
                let b = i / BLOCK_SIZE;
                if b != block {
                    block = b;
                    scale = self.block_scale(b);
                }
                out.push(NF4_LEVELS[usize::from(self.code(i))] * scale);
            }
        }
        Ok(out)
    }

    /// Heap bytes actually held (codes + scales), not counting the handful
    /// of struct fields. This is the number the residency budget reads.
    pub fn resident_bytes(&self) -> usize {
        let scale_bytes = match &self.scales {
            PackedScales::F32(scales) => 4 * scales.len(),
            PackedScales::DoubleQuantized { codes, .. } => codes.len() + 4,
        };
        self.codes.len() + scale_bytes
    }

    /// Resident bits per stored value of the PACKED form: a true 4-bit
    /// payload plus the scale overhead (the simulated form's
    /// [`Nf4Tensor::bits_per_value`] quotes the same payload it does not
    /// actually store).
    pub fn bits_per_value(&self) -> f64 {
        if self.len == 0 {
            return 0.0;
        }
        8.0 * self.resident_bytes() as f64 / self.len as f64 // audit-allow: byte/bit counts as f64 ratios
    }

    /// What `len` values would occupy packed, without quantizing them
    /// (residency estimates): `ceil(len/2)` code bytes plus scale bytes.
    pub fn estimated_resident_bytes(len: usize, double_quantized: bool) -> usize {
        let blocks = len.div_ceil(BLOCK_SIZE);
        let scale_bytes = if double_quantized {
            blocks + 4
        } else {
            4 * blocks
        };
        len.div_ceil(2) + scale_bytes
    }
}

/// Quantize a rank-2 tensor and reconstruct it, i.e. apply exactly the error
/// a frozen NF4 weight would carry.
pub fn quantize_dequantize_tensor<B: Backend<FloatElem = f32>>(
    tensor: Tensor<B, 2>,
    double_quantization: bool,
) -> Tensor<B, 2> {
    let device = tensor.device();
    let dims = tensor.dims();
    let values: Vec<f32> = tensor.into_data().convert::<f32>().iter::<f32>().collect();
    let mut q = Nf4Tensor::quantize(&values);
    if double_quantization {
        q = q.with_double_quantization();
    }
    Tensor::<B, 1>::from_floats(q.dequantize().as_slice(), &device).reshape(dims)
}

/// Quantizes every weight-shaped parameter of a module to the NF4 grid
/// in place (roadmap 9.1: "quantize the base model").
///
/// Rank-1 parameters -- biases, LayerNorm scales -- are left alone: they are a
/// vanishing fraction of the parameters and by far the most sensitive to
/// quantization error, which is exactly the trade bitsandbytes makes. Modules
/// named in `skip` are excluded wholesale; the label-embedding table is the
/// usual candidate, since it *is* the diffusion process's data space.
pub struct Nf4Quantizer {
    double_quantization: bool,
    skip: Vec<String>,
    path: Vec<String>,
    /// Values quantized so far, for reporting.
    pub quantized_values: usize,
    /// Parameters left untouched.
    pub skipped_params: usize,
}

impl Nf4Quantizer {
    pub fn new(double_quantization: bool) -> Self {
        Self {
            double_quantization,
            skip: Vec::new(),
            path: Vec::new(),
            quantized_values: 0,
            skipped_params: 0,
        }
    }

    /// Exclude any parameter whose path contains `name`.
    pub fn skipping(mut self, name: &str) -> Self {
        self.skip.push(name.to_string());
        self
    }

    fn is_skipped(&self) -> bool {
        self.skip
            .iter()
            .any(|needle| self.path.iter().any(|part| part.contains(needle.as_str())))
    }
}

impl<B: Backend<FloatElem = f32>> ModuleMapper<B> for Nf4Quantizer {
    fn enter_module(&mut self, name: &str, container_type: &str) {
        _ = container_type; // skip matching is by module name only
        self.path.push(name.to_string());
    }

    fn exit_module(&mut self, name: &str, container_type: &str) {
        _ = container_type;
        if self.path.last().is_some_and(|last| last.as_str() == name) {
            self.path.pop();
        }
    }

    fn map_float<const D: usize>(&mut self, param: Param<Tensor<B, D>>) -> Param<Tensor<B, D>> {
        let tensor = param.val();
        let numel: usize = tensor.dims().iter().product();
        if D < 2 || numel < BLOCK_SIZE || self.is_skipped() {
            self.skipped_params += 1;
            return param;
        }

        let device = tensor.device();
        let dims = tensor.dims();
        let values: Vec<f32> = tensor
            .set_require_grad(false)
            .into_data()
            .convert::<f32>()
            .iter::<f32>()
            .collect();
        let mut q = Nf4Tensor::quantize(&values);
        if self.double_quantization {
            q = q.with_double_quantization();
        }
        self.quantized_values += numel;
        Param::from_tensor(
            Tensor::<B, 1>::from_floats(q.dequantize().as_slice(), &device).reshape(dims),
        )
    }
}

/// Quantize a whole model's weights to NF4, returning the model and the number
/// of values quantized.
pub fn quantize_module<B, M>(module: M, double_quantization: bool, skip: &[&str]) -> (M, usize)
where
    B: Backend<FloatElem = f32>,
    M: Module<B>,
{
    let mut mapper = skip
        .iter()
        .fold(Nf4Quantizer::new(double_quantization), |m, name| {
            m.skipping(name)
        });
    let module = module.map(&mut mapper);
    let count = mapper.quantized_values;
    (module, count)
}

/// Configuration of a [`LoraAdapter`].
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct LoraConfig {
    pub in_features: usize,
    pub out_features: usize,
    /// Adapter rank `r`.
    pub rank: usize,
    /// Scaling numerator; the update is multiplied by `alpha / rank`
    /// (or `alpha / sqrt(rank)` when `rs_lora` is set).
    pub alpha: f64,
    /// Rank-stabilized LoRA scaling (`alpha / sqrt(rank)` instead of
    /// `alpha / rank`). Defaults to `false` to preserve legacy configs.
    #[serde(default)]
    pub rs_lora: bool,
}

impl LoraConfig {
    pub fn new(in_features: usize, out_features: usize, rank: usize) -> Self {
        Self {
            in_features,
            out_features,
            rank: rank.max(1),
            alpha: rank.max(1) as f64,
            rs_lora: false,
        }
    }

    pub fn with_alpha(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self
    }

    pub fn with_rs_lora(mut self, rs_lora: bool) -> Self {
        self.rs_lora = rs_lora;
        self
    }

    /// Effective scaling: `alpha / rank`, or `alpha / sqrt(rank)` when
    /// `rs_lora` is enabled.
    pub fn scaling(&self) -> f64 {
        let r = self.rank.max(1) as f64;
        if self.rs_lora {
            self.alpha / r.sqrt()
        } else {
            self.alpha / r
        }
    }

    /// Trainable parameters, versus `in * out` for a full update.
    pub fn num_parameters(&self) -> usize {
        self.rank * (self.in_features + self.out_features)
    }
}

/// Low-rank update `dW = (alpha / r) * B A`, with `A ~ N(0, 1/r)` and `B = 0`.
///
/// The zero-initialized `B` is what makes an adapted model start out
/// numerically identical to its base -- attaching an adapter can never perturb
/// a trained network before a single gradient step.
#[derive(Module, Debug)]
pub struct LoraAdapter<B: Backend> {
    /// `[in_features, rank]`
    a: Param<Tensor<B, 2>>,
    /// `[rank, out_features]`
    b: Param<Tensor<B, 2>>,
    scaling: f64,
}

impl<B: Backend> LoraAdapter<B> {
    pub fn new(config: &LoraConfig, device: &B::Device) -> Self {
        let std = 1.0 / (config.rank.max(1) as f64).sqrt();
        Self {
            a: Param::from_tensor(Tensor::random(
                [config.in_features, config.rank],
                Distribution::Normal(0.0, std),
                device,
            )),
            b: Param::from_tensor(Tensor::zeros([config.rank, config.out_features], device)),
            scaling: config.scaling(),
        }
    }

    /// Rebuild from raw factors. Mirrors [`crate::moe::TopKRouter::from_parts`]
    /// and lets a trained or merged adapter be reconstructed without going
    /// through random initialization.
    ///
    /// Inputs are detached: `Param::from_tensor` needs a leaf, and factors
    /// derived from existing parameters are not one on an autodiff backend.
    pub fn from_parts(a: Tensor<B, 2>, b: Tensor<B, 2>, scaling: f64) -> Self {
        Self {
            a: Param::from_tensor(a.detach()),
            b: Param::from_tensor(b.detach()),
            scaling,
        }
    }

    /// `[in_features, rank]`.
    pub fn a(&self) -> Tensor<B, 2> {
        self.a.val()
    }

    /// `[rank, out_features]`. Zero at initialization, which is what makes a
    /// fresh adapter an exact no-op.
    pub fn b(&self) -> Tensor<B, 2> {
        self.b.val()
    }

    pub fn in_features(&self) -> usize {
        self.a.dims()[0]
    }

    pub fn out_features(&self) -> usize {
        self.b.dims()[1]
    }

    pub fn rank(&self) -> usize {
        self.a.dims()[1]
    }

    pub fn scaling(&self) -> f64 {
        self.scaling
    }

    /// `x @ A @ B * scaling` for `x: [b, in_features]`.
    pub fn forward(&self, x: Tensor<B, 2>) -> Tensor<B, 2> {
        x.matmul(self.a.val())
            .matmul(self.b.val())
            .mul_scalar(self.scaling as f32)
    }

    /// The dense update `dW = scaling * A B`, `[in_features, out_features]`.
    /// Materializing it defeats the memory saving, so this is for merging and
    /// for verification, not for the forward path.
    pub fn delta_weight(&self) -> Tensor<B, 2> {
        self.a
            .val()
            .matmul(self.b.val())
            .mul_scalar(self.scaling as f32)
    }
}

/// A linear layer with a frozen NF4-quantized base weight and a trainable
/// low-rank adapter.
///
/// The base weight is stored dequantized (`f32` values on the NF4 grid) so the
/// existing `f32`-only backend can use it directly; [`Self::resident_bits`]
/// reports what the same weight *would* occupy in packed NF4 form, which is
/// the figure QLoRA is chosen for.
#[derive(Module, Debug)]
pub struct QLoraLinear<B: Backend> {
    base: Linear<B>,
    adapter: LoraAdapter<B>,
    quantized_values: usize,
    double_quantized: bool,
}

impl<B: Backend<FloatElem = f32>> QLoraLinear<B> {
    /// Quantize `base`'s weight to NF4 and attach a fresh adapter.
    ///
    /// The bias (if any) is left in `f32`: biases are a vanishing fraction of
    /// the parameters and are the most sensitive to quantization error.
    pub fn from_linear(
        base: Linear<B>,
        config: &LoraConfig,
        double_quantization: bool,
        device: &B::Device,
    ) -> Self {
        let weight = base.weight.val();
        let quantized_values = weight.dims().iter().product();
        let q = quantize_dequantize_tensor(weight, double_quantization);

        let mut base = base;
        base.weight = Param::from_tensor(q);

        Self {
            base,
            adapter: LoraAdapter::new(config, device),
            quantized_values,
            double_quantized: double_quantization,
        }
    }

    /// Build a fresh quantized+adapted layer.
    pub fn new(
        in_features: usize,
        out_features: usize,
        config: &LoraConfig,
        double_quantization: bool,
        device: &B::Device,
    ) -> Self {
        let base = LinearConfig::new(in_features, out_features)
            .with_bias(true)
            .init(device);
        Self::from_linear(base, config, double_quantization, device)
    }

    pub fn forward(&self, x: Tensor<B, 2>) -> Tensor<B, 2> {
        self.base.forward(x.clone()) + self.adapter.forward(x)
    }

    pub fn adapter(&self) -> &LoraAdapter<B> {
        &self.adapter
    }

    /// Resident bits of the base weight in packed NF4 form, versus `f32`.
    pub fn resident_bits(&self) -> (f64, f64) {
        let blocks = self.quantized_values.div_ceil(BLOCK_SIZE) as f64;
        let scale_bits = if self.double_quantized {
            8.0 * blocks + 32.0
        } else {
            32.0 * blocks
        };
        (
            4.0 * self.quantized_values as f64 + scale_bits,
            32.0 * self.quantized_values as f64,
        )
    }

    /// Fold the adapter into the (already quantized) base weight, returning a
    /// plain linear layer. Used at the end of fine-tuning so inference costs
    /// nothing extra.
    pub fn merged(&self) -> Linear<B> {
        let mut base = self.base.clone();
        // `Param::from_tensor` requires a leaf; the sum of two tracked tensors
        // is not one, so the merged weight is detached first. That is also the
        // right semantics: merging ends fine-tuning, and the result is a plain
        // frozen weight rather than a node in the student's graph.
        let merged = (self.base.weight.val() + self.adapter.delta_weight()).detach();
        base.weight = Param::from_tensor(merged);
        base
    }
}

// ------------------------------------------------ decision GPTQ --
//
// Decision-preserving post-training quantisation (alien idea 07).
//
// GPTQ quantises a weight matrix column by column, compensating each
// rounding error into the still-unquantised columns through the inverse
// Hessian of the calibration Gram `H = XᵀX`, minimising `‖WX − W_qX‖²`.
// That objective treats every output direction equally. In NCM the output
// of the concept field is consumed by exactly one decision —
// `argmin_j ‖u − a_j‖²_G` over the level's attractors — and only a flip of
// that argmin changes a generated code. This section weights the
// calibration rows by that decision geometry: a row whose full-precision
// output sits near a decision boundary (small margin between the nearest
// and runner-up attractor) counts more in the Hessian than a row deep
// inside a cell, because the former is where rounding can flip a code.
// With `margin_floor_frac = None` the weights are uniform and the
// procedure is plain GPTQ, which the tests use as the control.
//
// The result is dequantised `f32` values on the grid, like the NF4
// section above: the saving this buys is resident weight memory and
// (where used) decision stability, not arithmetic throughput.

/// Configuration of [`quantize_decision_gptq`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DecisionQuantConfig {
    /// Bits per weight, `2..=8`. The grid is symmetric uniform per
    /// (row, column-group): levels `−(2^{b−1}−1) ..= 2^{b−1}−1` times the
    /// group's scale.
    pub bits: u32,
    /// Columns per row-group sharing one scale.
    pub group_size: usize,
    /// GPTQ damping as a fraction of the Hessian's mean diagonal added to
    /// the diagonal before inversion.
    pub damp_frac: f64,
    /// Decision weighting: `Some(frac)` weights calibration row `i` by
    /// `1 / (margin_i + frac · mean_margin)`, normalised to mean 1;
    /// `None` (the default) is plain GPTQ.
    pub margin_floor_frac: Option<f64>,
}

impl Default for DecisionQuantConfig {
    fn default() -> Self {
        Self {
            bits: 4,
            group_size: 128,
            damp_frac: 0.01,
            margin_floor_frac: None,
        }
    }
}

impl DecisionQuantConfig {
    /// Refuse a configuration that cannot quantise anything sane.
    pub fn validate(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            (2..=8).contains(&self.bits),
            "bits must be in [2, 8], got {}",
            self.bits
        );
        anyhow::ensure!(
            self.group_size >= 1,
            "group_size must be at least 1, got {}",
            self.group_size
        );
        anyhow::ensure!(
            self.damp_frac.is_finite() && self.damp_frac >= 0.0,
            "damp_frac must be finite and non-negative, got {}",
            self.damp_frac
        );
        if let Some(frac) = self.margin_floor_frac {
            anyhow::ensure!(
                frac.is_finite() && frac >= 0.0,
                "margin_floor_frac must be finite and non-negative, got {frac}"
            );
        }
        Ok(())
    }
}

/// What a decision-preserving quantisation did to the calibration set.
#[derive(Debug, Clone, PartialEq)]
pub struct DecisionQuantReport {
    /// Calibration rows whose nearest attractor changed under `W_q`.
    pub flips: usize,
    /// Calibration rows evaluated.
    pub samples: usize,
    /// Mean nearest−runner-up margin (in the `G` metric) at full precision.
    pub mean_margin_before: f64,
    /// The same mean under the quantised weights.
    pub mean_margin_after: f64,
    /// Mean squared output error `‖W_qx − Wx‖²` over the calibration rows
    /// (plain Euclidean, the quantity plain GPTQ minimises).
    pub output_error: f64,
}

/// Squared `G`-distances from each output row to every attractor:
/// `out[i·n_attr + j] = ‖u_i − a_j‖²_G` with `G` row-major `[d, d]`.
fn attractor_distances(
    outputs: &[f64],
    out_dim: usize,
    attractors: &[f64],
    n_attr: usize,
    metric: &[f64],
) -> Vec<f64> {
    let rows = outputs.len() / out_dim;
    let mut dist = vec![0.0f64; rows * n_attr];
    for i in 0..rows {
        for j in 0..n_attr {
            let mut acc = 0.0f64;
            for r in 0..out_dim {
                let mut quad = 0.0f64;
                for c in 0..out_dim {
                    quad += metric[r * out_dim + c]
                        * (outputs[i * out_dim + c] - attractors[j * out_dim + c]);
                }
                acc += (outputs[i * out_dim + r] - attractors[j * out_dim + r]) * quad;
            }
            dist[i * n_attr + j] = acc;
        }
    }
    dist
}

/// Per-row decision margins and nearest-attractor indices: margin is the
/// runner-up distance minus the nearest distance (≥ 0; 0 is a tie).
fn margins_and_nearest(distances: &[f64], n_attr: usize) -> (Vec<f64>, Vec<usize>) {
    let rows = distances.len() / n_attr;
    let mut margins = Vec::with_capacity(rows);
    let mut nearest = Vec::with_capacity(rows);
    for i in 0..rows {
        let row = &distances[i * n_attr..(i + 1) * n_attr];
        // Track the best and runner-up distances explicitly: seeding
        // `best = 0` and then running the else-branch over index 0 sets
        // `second` to the nearest distance itself, collapsing every
        // margin to (at most) the gap to the *third* attractor.
        let mut best = 0usize;
        let mut best_d = f64::INFINITY;
        let mut second = f64::INFINITY;
        for (j, &d) in row.iter().enumerate() {
            if d < best_d {
                second = best_d;
                best_d = d;
                best = j;
            } else if d < second {
                second = d;
            }
        }
        margins.push(second - best_d);
        nearest.push(best);
    }
    (margins, nearest)
}

/// The decision margin of every output row against `attractors` under the
/// metric `G`: runner-up distance minus nearest distance (see
/// `margins_and_nearest`).
pub fn decision_margins(
    outputs: &[f32],
    out_dim: usize,
    attractors: &[f32],
    metric: &[f32],
) -> anyhow::Result<Vec<f64>> {
    anyhow::ensure!(out_dim >= 1, "out_dim must be at least 1, got {out_dim}");
    anyhow::ensure!(
        !outputs.is_empty() && outputs.len().is_multiple_of(out_dim),
        "outputs length {} is not a positive multiple of out_dim {out_dim}",
        outputs.len()
    );
    anyhow::ensure!(
        attractors.len() >= 2 * out_dim && attractors.len().is_multiple_of(out_dim),
        "attractors length {} must hold at least two rows of width {out_dim}",
        attractors.len()
    );
    anyhow::ensure!(
        metric.len() == out_dim * out_dim,
        "metric length {} is not out_dim² ({})",
        metric.len(),
        out_dim * out_dim
    );
    let outputs64: Vec<f64> = outputs.iter().map(|&v| f64::from(v)).collect();
    let attractors64: Vec<f64> = attractors.iter().map(|&v| f64::from(v)).collect();
    let metric64: Vec<f64> = metric.iter().map(|&v| f64::from(v)).collect();
    let dist = attractor_distances(
        &outputs64,
        out_dim,
        &attractors64,
        attractors.len() / out_dim,
        &metric64,
    );
    Ok(margins_and_nearest(&dist, attractors.len() / out_dim).0)
}

/// Gauss–Jordan inverse of a dense `n × n` matrix (row-major), partial
/// pivoting. Errors name the singular pivot so a bad calibration set is
/// diagnosed at the column that failed.
fn invert_dense(matrix: &[f64], n: usize) -> anyhow::Result<Vec<f64>> {
    // Augmented `[A | I]`, reduced to `[I | A⁻¹]`. The halves must sit
    // this way round: pivoting and elimination run on the left block, so
    // with `[I | A]` the pivot column is the identity's, every factor is
    // 0 or 1, the right block is never touched, and the "inverse"
    // extracted from the left block is the identity itself — which is
    // exactly what shipped: GPTQ error propagation through an identity
    // Cholesky factor is no propagation at all, and decision-GPTQ
    // scored identically to naive rounding.
    let mut aug = vec![0.0f64; n * 2 * n];
    for i in 0..n {
        aug[i * 2 * n + n + i] = 1.0;
        for j in 0..n {
            aug[i * 2 * n + j] = matrix[i * n + j];
        }
    }
    for col in 0..n {
        let mut pivot = col;
        let mut best = aug[col * 2 * n + col].abs();
        for r in (col + 1)..n {
            let v = aug[r * 2 * n + col].abs();
            if v > best {
                best = v;
                pivot = r;
            }
        }
        anyhow::ensure!(
            best > 0.0 && best.is_finite(),
            "Hessian inversion failed at column {col} (pivot {best}); the calibration Gram \
             is singular — add damping or more calibration rows"
        );
        if pivot != col {
            for k in 0..2 * n {
                aug.swap(col * 2 * n + k, pivot * 2 * n + k);
            }
        }
        let diag = aug[col * 2 * n + col];
        for k in 0..2 * n {
            aug[col * 2 * n + k] /= diag;
        }
        for r in 0..n {
            if r == col {
                continue;
            }
            let factor = aug[r * 2 * n + col];
            if factor != 0.0 {
                for k in 0..2 * n {
                    let v = aug[col * 2 * n + k] * factor;
                    aug[r * 2 * n + k] -= v;
                }
            }
        }
    }
    let mut inverse = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            inverse[i * n + j] = aug[i * 2 * n + n + j];
        }
    }
    Ok(inverse)
}

/// Upper-triangular Cholesky factor `U` with `UᵀU = matrix` (row-major).
fn cholesky_upper(matrix: &[f64], n: usize) -> anyhow::Result<Vec<f64>> {
    let mut u = vec![0.0f64; n * n];
    for i in 0..n {
        for j in i..n {
            let mut acc = matrix[i * n + j];
            for k in 0..i {
                acc -= u[k * n + i] * u[k * n + j];
            }
            if i == j {
                anyhow::ensure!(
                    acc > 0.0 && acc.is_finite(),
                    "Cholesky failed at diagonal {i} (value {acc}); the damped Hessian inverse \
                     is not positive definite"
                );
                u[i * n + i] = acc.sqrt();
            } else {
                u[i * n + j] = acc / u[i * n + i];
            }
        }
    }
    Ok(u)
}

/// Quantise `weight` (`[out_dim, in_dim]`, row-major) by decision-weighted
/// GPTQ against `calibration` (`[n_cal, in_dim]`) and the decision geometry
/// (`attractors` `[n_attr, out_dim]`, metric `G` row-major `[out_dim²]`).
///
/// Returns the dequantised grid values (same layout) and the report of
/// what the quantisation did to the calibration decisions. See the section
/// docs for the objective and the plain-GPTQ control.
pub fn quantize_decision_gptq(
    weight: &[f32],
    out_dim: usize,
    in_dim: usize,
    calibration: &[f32],
    attractors: &[f32],
    metric: &[f32],
    config: &DecisionQuantConfig,
) -> anyhow::Result<(Vec<f32>, DecisionQuantReport)> {
    config.validate()?;
    anyhow::ensure!(
        out_dim >= 1 && in_dim >= 1,
        "weight dims must be positive, got [{out_dim}, {in_dim}]"
    );
    anyhow::ensure!(
        weight.len() == out_dim * in_dim,
        "weight length {} is not out_dim·in_dim ({})",
        weight.len(),
        out_dim * in_dim
    );
    anyhow::ensure!(
        !calibration.is_empty() && calibration.len().is_multiple_of(in_dim),
        "calibration length {} is not a positive multiple of in_dim {in_dim}",
        calibration.len()
    );
    let n_cal = calibration.len() / in_dim;
    anyhow::ensure!(
        attractors.len() >= 2 * out_dim && attractors.len().is_multiple_of(out_dim),
        "attractors length {} must hold at least two rows of width {out_dim}",
        attractors.len()
    );
    let n_attr = attractors.len() / out_dim;
    anyhow::ensure!(
        metric.len() == out_dim * out_dim,
        "metric length {} is not out_dim² ({})",
        metric.len(),
        out_dim * out_dim
    );
    anyhow::ensure!(
        weight.iter().all(|v| v.is_finite())
            && calibration.iter().all(|v| v.is_finite())
            && attractors.iter().all(|v| v.is_finite())
            && metric.iter().all(|v| v.is_finite()),
        "decision-GPTQ inputs must all be finite"
    );
    // The metric must be symmetric for the distance to be a distance;
    // refuse a quietly asymmetric one rather than quantise against it.
    for r in 0..out_dim {
        for c in (r + 1)..out_dim {
            let diff =
                (f64::from(metric[r * out_dim + c]) - f64::from(metric[c * out_dim + r])).abs();
            let scale = f64::from(metric[r * out_dim + c]).abs().max(1.0);
            anyhow::ensure!(
                diff <= 1e-5 * scale,
                "metric is asymmetric at ({r}, {c}): {} vs {}",
                metric[r * out_dim + c],
                metric[c * out_dim + r]
            );
        }
    }

    let weight64: Vec<f64> = weight.iter().map(|&v| f64::from(v)).collect();
    let calib64: Vec<f64> = calibration.iter().map(|&v| f64::from(v)).collect();
    let attractors64: Vec<f64> = attractors.iter().map(|&v| f64::from(v)).collect();
    let metric64: Vec<f64> = metric.iter().map(|&v| f64::from(v)).collect();

    let outputs = |w: &[f64]| -> Vec<f64> {
        let mut out = vec![0.0f64; n_cal * out_dim];
        for i in 0..n_cal {
            for r in 0..out_dim {
                let mut acc = 0.0f64;
                for c in 0..in_dim {
                    acc += w[r * in_dim + c] * calib64[i * in_dim + c];
                }
                out[i * out_dim + r] = acc;
            }
        }
        out
    };
    let before = outputs(&weight64);
    let dist_before = attractor_distances(&before, out_dim, &attractors64, n_attr, &metric64);
    let (margins_before, nearest_before) = margins_and_nearest(&dist_before, n_attr);
    let mean_margin_before = margins_before.iter().sum::<f64>() / n_cal as f64;

    // Calibration row weights: uniform for plain GPTQ, decision-weighted
    // otherwise (boundary rows count more).
    let mut row_weights = vec![1.0f64; n_cal];
    if let Some(frac) = config.margin_floor_frac {
        let floor = frac * mean_margin_before;
        for (weight, margin) in row_weights.iter_mut().zip(&margins_before) {
            *weight = 1.0 / (*margin + floor + 1e-12);
        }
        let mean: f64 = row_weights.iter().sum::<f64>() / n_cal as f64;
        anyhow::ensure!(
            mean > 0.0 && mean.is_finite(),
            "decision row weights degenerate (mean {mean})"
        );
        for w in &mut row_weights {
            *w /= mean;
        }
    }

    // Hessian H = Σ_i s_i x_i x_iᵀ, damped, inverted, Cholesky-factored.
    let mut hessian = vec![0.0f64; in_dim * in_dim];
    for i in 0..n_cal {
        let s = row_weights[i];
        for r in 0..in_dim {
            let xr = calib64[i * in_dim + r] * s;
            for c in 0..in_dim {
                hessian[r * in_dim + c] += xr * calib64[i * in_dim + c];
            }
        }
    }
    let mean_diag = (0..in_dim).map(|i| hessian[i * in_dim + i]).sum::<f64>() / in_dim as f64;
    for i in 0..in_dim {
        hessian[i * in_dim + i] += config.damp_frac * mean_diag + 1e-12;
    }
    let h_inv = invert_dense(&hessian, in_dim)?;
    let h_inv_chol = cholesky_upper(&h_inv, in_dim)?;

    // Per-row, per-group symmetric scales from the original weights.
    let levels = ((1u32 << (config.bits - 1)) - 1) as f64;
    anyhow::ensure!(
        levels >= 1.0,
        "bits {} has no interior grid level",
        config.bits
    );
    let groups = in_dim.div_ceil(config.group_size);
    let mut scales = vec![1.0f64; out_dim * groups];
    for r in 0..out_dim {
        for g in 0..groups {
            let mut absmax = 0.0f64;
            for c in (g * config.group_size)..((g + 1) * config.group_size).min(in_dim) {
                absmax = absmax.max(weight64[r * in_dim + c].abs());
            }
            scales[r * groups + g] = if absmax == 0.0 { 1.0 } else { absmax / levels };
        }
    }

    // GPTQ sweep: quantise column i, push the error into columns > i.
    let mut work = weight64.clone();
    for col in 0..in_dim {
        let group = col / config.group_size;
        let diag = h_inv_chol[col * in_dim + col];
        for r in 0..out_dim {
            let scale = scales[r * groups + group];
            let v = work[r * in_dim + col];
            let q = (v / scale).round().clamp(-levels, levels) * scale;
            let err = (v - q) / diag;
            work[r * in_dim + col] = q;
            if col + 1 < in_dim {
                for c in (col + 1)..in_dim {
                    work[r * in_dim + c] -= err * h_inv_chol[col * in_dim + c];
                }
            }
        }
    }

    let quantized: Vec<f32> = work.iter().map(|&v| v as f32).collect();
    let after = outputs(&work);
    let dist_after = attractor_distances(&after, out_dim, &attractors64, n_attr, &metric64);
    let (margins_after, nearest_after) = margins_and_nearest(&dist_after, n_attr);
    let flips = nearest_before
        .iter()
        .zip(&nearest_after)
        .filter(|(a, b)| a != b)
        .count();
    let output_error = before
        .iter()
        .zip(&after)
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f64>()
        / n_cal as f64;
    Ok((
        quantized,
        DecisionQuantReport {
            flips,
            samples: n_cal,
            mean_margin_before,
            mean_margin_after: margins_after.iter().sum::<f64>() / n_cal as f64,
            output_error,
        },
    ))
}

/// Wave 1 certificates for `quantize` (ready to be wired into
/// `src/verify.rs::run_all`).
pub fn wave1_certificate_checks() -> anyhow::Result<Vec<crate::verify::Certificate>> {
    use crate::verify::Certificate;

    let worst = |a: f64, b: f64| -> f64 {
        if a.is_nan() || b.is_nan() {
            f64::NAN
        } else {
            a.max(b)
        }
    };

    // 1. Arc-backed O(1) clone and exact selective row dequantization across
    //    non-block-aligned rows, an all-zero block, and both scale modes.
    let rows = 9usize;
    let row_width = 73usize;
    let mut state = 0x51A7_E001u32;
    let mut values: Vec<f32> = (0..(rows * row_width))
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let unit = (state >> 8) as f64 / 16_777_216.0; // audit-allow: deterministic 24-bit LCG -> [0, 1)
            ((unit * 2.0 - 1.0) * 1.5) as f32 // audit-allow: bounded test fixture in [-1.5, 1.5]
        })
        .collect();
    for v in values.iter_mut().skip(BLOCK_SIZE).take(BLOCK_SIZE) {
        *v = 0.0;
    }

    let plain = PackedNf4Tensor::quantize(&values);
    let plain_clone = plain.clone();
    let double = plain.clone().with_double_quantization();
    let double_clone = double.clone();

    let mut row_gap = 0.0f64;
    let plain_shared = Arc::ptr_eq(&plain.codes, &plain_clone.codes)
        && matches!(
            (&plain.scales, &plain_clone.scales),
            (PackedScales::F32(a), PackedScales::F32(b)) if Arc::ptr_eq(a, b)
        );
    let double_shared = Arc::ptr_eq(&double.codes, &double_clone.codes)
        && matches!(
            (&double.scales, &double_clone.scales),
            (
                PackedScales::DoubleQuantized { codes: a, .. },
                PackedScales::DoubleQuantized { codes: b, .. }
            ) if Arc::ptr_eq(a, b)
        );
    if !plain_shared || !double_shared {
        row_gap = f64::INFINITY;
    }

    let ids = [8usize, 0, 5, 5, 3];
    for packed in [&plain, &double] {
        let full = packed.dequantize();
        let got = packed.dequantize_rows(&ids, row_width)?;
        let mut expected = Vec::with_capacity(ids.len() * row_width);
        for &id in &ids {
            expected.extend_from_slice(&full[id * row_width..(id + 1) * row_width]);
        }
        if got.len() != expected.len() {
            row_gap = f64::INFINITY;
        } else {
            for (&g, &e) in got.iter().zip(&expected) {
                row_gap = worst(row_gap, f64::from((g - e).abs()));
            }
        }
        if !packed.dequantize_rows(&[], row_width)?.is_empty()
            || packed.dequantize_rows(&[rows], row_width).is_ok()
            || packed.dequantize_rows(&[0], 0).is_ok()
            || packed.dequantize_rows(&[0], row_width + 1).is_ok()
        {
            row_gap = f64::INFINITY;
        }
    }

    // 2. RS-LoRA scaling and serde backward compatibility.
    let device =
        <burn_ndarray::NdArray<f32> as burn::tensor::backend::BackendTypes>::Device::default();
    let mut rs_gap = 0.0f64;
    for rank in [1usize, 4, 9, 16, 64] {
        let alpha = 12.0f64;
        let legacy = LoraConfig::new(32, 16, rank).with_alpha(alpha);
        let rs = legacy.with_rs_lora(true);
        if legacy.rs_lora || !rs.rs_lora {
            rs_gap = f64::INFINITY;
        }
        let r = rank as f64; // audit-allow: rank usize -> f64 scaling denominator
        rs_gap = worst(rs_gap, (legacy.scaling() - alpha / r).abs());
        rs_gap = worst(rs_gap, (rs.scaling() - alpha / r.sqrt()).abs());
        let adapter = LoraAdapter::<burn_ndarray::NdArray<f32>>::new(&rs, &device);
        rs_gap = worst(rs_gap, (adapter.scaling() - rs.scaling()).abs());
    }
    let old_json = r#"{"in_features":32,"out_features":16,"rank":16,"alpha":32.0}"#;
    let parsed_old: LoraConfig = serde_json::from_str(old_json)?;
    if parsed_old.rs_lora {
        rs_gap = f64::INFINITY;
    }
    rs_gap = worst(rs_gap, (parsed_old.scaling() - 2.0).abs());
    let roundtrip_rs: LoraConfig = serde_json::from_str(&serde_json::to_string(
        &LoraConfig::new(32, 16, 16)
            .with_alpha(32.0)
            .with_rs_lora(true),
    )?)?;
    if !roundtrip_rs.rs_lora {
        rs_gap = f64::INFINITY;
    }
    rs_gap = worst(rs_gap, (roundtrip_rs.scaling() - 8.0).abs());

    Ok(vec![
        Certificate {
            group: "quantize",
            name: "nf4_arc_clone_and_dequant_rows_exact",
            theorem: "Cloning a PackedNf4Tensor shares its Arc-backed codes and scales in O(1), and dequantize_rows reproduces sliced dequantize() bit-for-bit across both F32 and DoubleQuantized scales and non-block-aligned row widths while rejecting invalid arguments.",
            residual: row_gap,
            tolerance: 0.0,
        },
        Certificate {
            group: "quantize",
            name: "rs_lora_scaling_exact",
            theorem: "LoraConfig defaults rs_lora to false (including legacy JSON without the field) with scaling alpha / r, and uses alpha / sqrt(r) when rs_lora is true, propagated identically to LoraAdapter.",
            residual: rs_gap,
            tolerance: 1e-12,
        },
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn_ndarray::NdArray;

    type B = NdArray<f32>;

    #[test]
    fn test_packed_nf4_roundtrip_matches_simulated_exactly() {
        // Packing is a storage detail: the packed form must dequantize to
        // BIT-IDENTICAL values as the simulated one-code-per-byte form, in
        // plain and double-quantized modes, on ragged lengths and with
        // all-zero blocks mixed in.
        let device = Default::default();
        for n in [1000usize, 63, 128 * 3] {
            let mut values: Vec<f32> =
                Tensor::<B, 1>::random([n], Distribution::Normal(0.0, 1.7), &device)
                    .into_data()
                    .convert::<f32>()
                    .iter::<f32>()
                    .collect();
            // Two all-zero blocks in the middle (exact-zero path).
            if n >= 128 + 64 {
                for v in values.iter_mut().skip(64).take(64) {
                    *v = 0.0;
                }
            }
            let plain_sim = Nf4Tensor::quantize(&values);
            let plain_packed = PackedNf4Tensor::quantize(&values);
            assert_eq!(
                plain_packed.dequantize(),
                plain_sim.dequantize(),
                "plain packed vs simulated diverged at len {n}"
            );
            let double_sim = Nf4Tensor::quantize(&values).with_double_quantization();
            let double_packed = PackedNf4Tensor::quantize(&values).with_double_quantization();
            assert!(double_packed.is_double_quantized());
            assert_eq!(
                double_packed.dequantize(),
                double_sim.dequantize(),
                "double-quantized packed vs simulated diverged at len {n}"
            );
        }
    }

    #[test]
    fn test_packed_nf4_actually_packs() {
        // The whole point: pin the residency formula. 640 values = 10 blocks.
        let n = 640usize;
        let values: Vec<f32> =
            Tensor::<B, 1>::random([n], Distribution::Normal(0.0, 1.0), &Default::default())
                .into_data()
                .convert::<f32>()
                .iter::<f32>()
                .collect();
        let plain = PackedNf4Tensor::quantize(&values);
        assert_eq!(plain.resident_bytes(), n / 2 + 10 * 4, "codes + f32 scales");
        assert!((plain.bits_per_value() - 4.5).abs() < 1e-9);
        let double = PackedNf4Tensor::quantize(&values).with_double_quantization();
        assert_eq!(
            double.resident_bytes(),
            n / 2 + 10 + 4,
            "codes + 8-bit scales + SoS"
        );
        assert!(double.bits_per_value() < 4.2);
        assert_eq!(
            double.resident_bytes(),
            PackedNf4Tensor::estimated_resident_bytes(n, true),
            "estimate must match the real figure"
        );
        // ...and the simulated form holds one byte per code: packing really
        // is half the payload.
        let simulated = Nf4Tensor::quantize(&values);
        assert_eq!(simulated.len(), n);
    }

    #[test]
    fn test_levels_are_sorted_symmetric_and_contain_zero() {
        assert!(
            NF4_LEVELS.windows(2).all(|w| w[0] < w[1]),
            "levels must be sorted"
        );
        assert_eq!(NF4_LEVELS[0], -1.0);
        assert_eq!(NF4_LEVELS[NF4_LEVELS.len() - 1], 1.0);
        assert!(
            NF4_LEVELS.contains(&0.0),
            "zero must be exactly representable"
        );
        assert_eq!(NF4_LEVELS.len(), 16, "NF4 is a 4-bit code");
    }

    #[test]
    fn test_levels_are_the_published_nf4_codebook() {
        // bitsandbytes `get_4bit_type("nf4")` / QLoRA appendix E, verbatim.
        // A level that drifts (one was 0.33766543 instead of 0.33791524)
        // moves the decision boundaries and makes the codes mean something
        // other than NF4 while every structural test still passes.
        let published: [f64; 16] = [
            -1.0,
            -0.6961928009986877,
            -0.5250730514526367,
            -0.39491748809814453,
            -0.28444138169288635,
            -0.18477343022823334,
            -0.09105003625154495,
            0.0,
            0.07958029955625534,
            0.16093020141124725,
            0.24611230194568634,
            0.33791524171829224,
            0.44070982933044434,
            0.5626170039176941,
            0.7229568362236023,
            1.0,
        ];
        for (i, (&ours, &theirs)) in NF4_LEVELS.iter().zip(&published).enumerate() {
            assert_eq!(ours, theirs as f32, "level {i}: {ours} != {theirs}");
        }
    }

    #[test]
    fn test_exact_values_survive_a_roundtrip() {
        // Anything already on the grid (scaled by the block absmax) must come
        // back bit-identical -- in particular zeros, which padding and masks
        // depend on.
        let scale = 0.75f32;
        let values: Vec<f32> = NF4_LEVELS.iter().map(|&l| l * scale).collect();
        let restored = Nf4Tensor::quantize(&values).dequantize();
        for (r, v) in restored.iter().zip(&values) {
            assert!((r - v).abs() < 1e-6, "{r} != {v}");
        }
    }

    #[test]
    fn test_absmax_endpoints_are_exact() {
        // The largest-magnitude value of every block maps to level +/-1 and so
        // is reconstructed exactly; that is what the per-block absmax buys.
        let mut values = vec![0.01f32; BLOCK_SIZE];
        values[7] = -4.25;
        values[9] = 2.0;
        let restored = Nf4Tensor::quantize(&values).dequantize();
        assert!(
            (restored[7] + 4.25).abs() < 1e-6,
            "block max must be exact: {}",
            restored[7]
        );
    }

    #[test]
    fn test_quantization_error_is_bounded_by_half_the_level_gap() {
        // The bound that makes NF4 usable at all: round-to-nearest on a fixed
        // grid cannot err by more than half the widest gap, times the block
        // scale. Checked on normally distributed data, which is the regime the
        // levels are designed for.
        let max_gap = NF4_LEVELS
            .windows(2)
            .map(|w| w[1] - w[0])
            .fold(0.0f32, f32::max);

        let device = Default::default();
        let n = BLOCK_SIZE * 32;
        let values: Vec<f32> = Tensor::<B, 1>::random([n], Distribution::Normal(0.0, 1.0), &device)
            .into_data()
            .convert::<f32>()
            .iter::<f32>()
            .collect();

        let q = Nf4Tensor::quantize(&values);
        let restored = q.dequantize();
        assert_eq!(restored.len(), values.len());

        for (block_idx, chunk) in values.chunks(BLOCK_SIZE).enumerate() {
            let absmax = chunk.iter().fold(0.0f32, |a, v| a.max(v.abs()));
            let bound = 0.5 * max_gap * absmax + 1e-6;
            for (i, &v) in chunk.iter().enumerate() {
                let r = restored[block_idx * BLOCK_SIZE + i];
                assert!(
                    (r - v).abs() <= bound,
                    "error {} exceeds bound {bound} at {v}",
                    (r - v).abs()
                );
            }
        }

        // ...and NF4 must actually beat a uniform 16-level grid on normal
        // data, otherwise the quantile construction earns nothing.
        let nf4_err: f32 = values
            .iter()
            .zip(&restored)
            .map(|(v, r)| (v - r).powi(2))
            .sum();
        let uniform_err: f32 = values
            .chunks(BLOCK_SIZE)
            .flat_map(|chunk| {
                let absmax = chunk.iter().fold(0.0f32, |a, v| a.max(v.abs())).max(1e-12);
                chunk.iter().map(move |&v| {
                    // 16 uniformly spaced levels on [-absmax, absmax].
                    let step = 2.0 * absmax / 15.0;
                    let r = ((v + absmax) / step).round() * step - absmax;
                    (v - r).powi(2)
                })
            })
            .sum();
        assert!(
            nf4_err < uniform_err,
            "NF4 ({nf4_err}) should beat a uniform grid ({uniform_err}) on normal data"
        );
    }

    #[test]
    fn test_all_zero_block_is_exact() {
        let values = vec![0.0f32; BLOCK_SIZE];
        assert!(Nf4Tensor::quantize(&values)
            .dequantize()
            .iter()
            .all(|&v| v == 0.0));
    }

    #[test]
    fn test_ragged_last_block() {
        let values: Vec<f32> = (0..BLOCK_SIZE + 5).map(|i| i as f32 * 0.01).collect();
        let q = Nf4Tensor::quantize(&values);
        assert_eq!(q.num_blocks(), 2);
        assert_eq!(q.len(), BLOCK_SIZE + 5);
        assert_eq!(q.dequantize().len(), values.len());
    }

    #[test]
    fn test_double_quantization_shrinks_overhead_and_keeps_accuracy() {
        let device = Default::default();
        let n = BLOCK_SIZE * 64;
        let values: Vec<f32> = Tensor::<B, 1>::random([n], Distribution::Normal(0.0, 1.0), &device)
            .into_data()
            .convert::<f32>()
            .iter::<f32>()
            .collect();

        let plain = Nf4Tensor::quantize(&values);
        let double = Nf4Tensor::quantize(&values).with_double_quantization();

        assert!(!plain.is_double_quantized() && double.is_double_quantized());
        // 4 + 32/64 = 4.5 bits/value plain, 4 + 8/64 + eps ~ 4.13 doubled.
        assert!((plain.bits_per_value() - 4.5).abs() < 1e-9);
        assert!(double.bits_per_value() < plain.bits_per_value());
        assert!(double.bits_per_value() < 4.2);

        // The second level of quantization must stay a small perturbation:
        // 8 bits on a non-negative scale is <= 0.4% relative error, so the
        // reconstruction error should not grow by more than a few percent.
        let err = |t: &Nf4Tensor| -> f32 {
            t.dequantize()
                .iter()
                .zip(&values)
                .map(|(r, v)| (r - v).powi(2))
                .sum()
        };
        let (e_plain, e_double) = (err(&plain), err(&double));
        assert!(
            e_double < e_plain * 1.1,
            "double quantization degraded accuracy too much: {e_plain} -> {e_double}"
        );
    }

    #[test]
    fn test_lora_starts_as_an_exact_identity() {
        // B = 0 means an attached adapter is a no-op until trained. This is
        // the property that makes it safe to wrap a trained checkpoint.
        let device = Default::default();
        let config = LoraConfig::new(16, 8, 4);
        let adapter = LoraAdapter::<B>::new(&config, &device);

        let x = Tensor::<B, 2>::random([3, 16], Distribution::Uniform(-1.0, 1.0), &device);
        let out = adapter.forward(x).abs().max().into_scalar();
        assert_eq!(out, 0.0, "zero-initialized B must give an exact no-op");
        assert_eq!(adapter.delta_weight().abs().max().into_scalar(), 0.0);
        assert_eq!(adapter.rank(), 4);
        assert!((adapter.scaling() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_lora_forward_matches_the_dense_update() {
        // x @ (scaling * A B) computed factored must equal the same thing
        // computed through the materialized delta.
        let device = Default::default();
        let config = LoraConfig::new(12, 6, 3).with_alpha(6.0);
        let mut adapter = LoraAdapter::<B>::new(&config, &device);
        // Give B a non-zero value so the check is not trivially 0 == 0.
        adapter.b = Param::from_tensor(Tensor::random(
            [3, 6],
            Distribution::Uniform(-0.5, 0.5),
            &device,
        ));

        let x = Tensor::<B, 2>::random([4, 12], Distribution::Uniform(-1.0, 1.0), &device);
        let factored = adapter.forward(x.clone());
        let dense = x.matmul(adapter.delta_weight());
        let diff = (factored - dense).abs().max().into_scalar();
        assert!(diff < 1e-5, "factored and dense LoRA disagree: {diff}");
        assert!((adapter.scaling() - 2.0).abs() < 1e-12, "alpha/rank = 6/3");
    }

    #[test]
    fn test_lora_parameter_count_beats_a_full_update() {
        let config = LoraConfig::new(768, 768, 8);
        assert_eq!(config.num_parameters(), 8 * (768 + 768));
        assert!(
            config.num_parameters() * 40 < 768 * 768,
            "rank 8 should be ~50x smaller"
        );
    }

    #[test]
    fn test_qlora_linear_is_the_base_layer_at_init() {
        let device = Default::default();
        let base = LinearConfig::new(BLOCK_SIZE, 8)
            .with_bias(true)
            .init(&device);
        let config = LoraConfig::new(BLOCK_SIZE, 8, 2);
        let q = QLoraLinear::<B>::from_linear(base, &config, true, &device);

        // With B = 0 the layer is exactly its quantized base.
        let x = Tensor::<B, 2>::random([2, BLOCK_SIZE], Distribution::Uniform(-1.0, 1.0), &device);
        let diff = (q.forward(x.clone()) - q.base.forward(x))
            .abs()
            .max()
            .into_scalar();
        assert_eq!(diff, 0.0);

        let (nf4_bits, f32_bits) = q.resident_bits();
        assert!(
            nf4_bits * 7.0 < f32_bits,
            "NF4 should be ~7x smaller: {nf4_bits} vs {f32_bits}"
        );
    }

    #[test]
    fn test_qlora_merge_preserves_outputs() {
        let device = Default::default();
        let config = LoraConfig::new(BLOCK_SIZE, 8, 2);
        let mut q = QLoraLinear::<B>::new(BLOCK_SIZE, 8, &config, false, &device);
        q.adapter.b = Param::from_tensor(Tensor::random(
            [2, 8],
            Distribution::Uniform(-0.3, 0.3),
            &device,
        ));

        let x = Tensor::<B, 2>::random([5, BLOCK_SIZE], Distribution::Uniform(-1.0, 1.0), &device);
        let before = q.forward(x.clone());
        let after = q.merged().forward(x);
        let diff = (before - after).abs().max().into_scalar();
        assert!(diff < 1e-5, "merging must not change the function: {diff}");
    }

    #[test]
    fn test_quantize_module_touches_only_weight_shaped_params() -> anyhow::Result<()> {
        use crate::dblock::{DblockClassifier, DblockConfig};
        use crate::vit::ViTDiTConfig;

        let device = Default::default();
        let cfg = ViTDiTConfig {
            num_hidden_layers: 2,
            ..ViTDiTConfig::tiny(10)
        };
        let model = DblockClassifier::<B>::new(
            &cfg,
            &DblockConfig {
                num_blocks: 2,
                ..DblockConfig::default()
            },
            &device,
        )?;

        // The label table is the diffusion process's data space; quantizing it
        // would move the targets, so it must survive untouched.
        let before = model.model().label_embedding_weight();
        let (quantized, count) = quantize_module(model, true, &["label_embeddings"]);
        assert!(count > 0, "some weights must have been quantized");

        let after = quantized.model().label_embedding_weight();
        let diff = (before - after).abs().max().into_scalar();
        assert_eq!(diff, 0.0, "skipped module must be bit-identical");
        Ok(())
    }

    #[test]
    fn test_quantized_weights_stay_on_the_grid() {
        // Every dequantized value must be an exact level times its block
        // scale; if it is not, something reconstructed off-grid.
        let device = Default::default();
        let t = Tensor::<B, 2>::random([4, BLOCK_SIZE], Distribution::Normal(0.0, 1.0), &device);
        let values: Vec<f32> = t
            .clone()
            .into_data()
            .convert::<f32>()
            .iter::<f32>()
            .collect();
        let restored: Vec<f32> = quantize_dequantize_tensor(t, false)
            .into_data()
            .convert::<f32>()
            .iter::<f32>()
            .collect();

        for (block_idx, chunk) in values.chunks(BLOCK_SIZE).enumerate() {
            let absmax = chunk.iter().fold(0.0f32, |a, v| a.max(v.abs()));
            for i in 0..chunk.len() {
                let r = restored[block_idx * BLOCK_SIZE + i];
                let on_grid = NF4_LEVELS
                    .iter()
                    .any(|&l| (l * absmax - r).abs() <= 1e-6 * absmax.max(1.0));
                assert!(
                    on_grid,
                    "value {r} is not on the NF4 grid (absmax {absmax})"
                );
            }
        }
    }

    /// Deterministic pseudo-random fixture values in `[-1, 1)` (no RNG:
    /// a quantisation test must be reproducible on every machine).
    fn decision_fixture(n: usize, seed: u32) -> Vec<f32> {
        let mut state = seed.max(1);
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((state >> 8) as f32 / 16_777_216.0) * 2.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn test_decision_margins_match_hand_computation() -> anyhow::Result<()> {
        // Attractors at (0,0) and (10,0) under the identity metric; the
        // output (2, 5) is 29 from the first and 89 from the second.
        let attractors = vec![0.0f32, 0.0, 10.0, 0.0];
        let metric = vec![1.0f32, 0.0, 0.0, 1.0];
        let margins = decision_margins(&[2.0, 5.0], 2, &attractors, &metric)?;
        assert_eq!(margins.len(), 1);
        assert!(
            (margins[0] - 60.0).abs() < 1e-9,
            "margin {} is not the hand-computed 60",
            margins[0]
        );
        Ok(())
    }

    #[test]
    fn test_invert_dense_actually_inverts() -> anyhow::Result<()> {
        // `A · A⁻¹ = I` entry by entry, on a matrix whose inverse is not
        // the identity — the regression this pins is the augmented-half
        // swap that returned I for every input (GPTQ then propagated no
        // error at all and scored exactly like naive rounding).
        let a = vec![4.0f64, 1.0, 2.0, 1.0, 3.0, 0.5, 2.0, 0.5, 5.0];
        let inv = invert_dense(&a, 3)?;
        for i in 0..3 {
            for j in 0..3 {
                let mut acc = 0.0f64;
                for k in 0..3 {
                    acc += a[i * 3 + k] * inv[k * 3 + j];
                }
                let want = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (acc - want).abs() < 1e-9,
                    "(A·A⁻¹)[{i},{j}] = {acc}, want {want}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn test_decision_gptq_beats_naive_rounding_on_output_error() -> anyhow::Result<()> {
        let (out_dim, in_dim, n_cal) = (4usize, 8usize, 32usize);
        let weight = decision_fixture(out_dim * in_dim, 7);
        let calibration = decision_fixture(n_cal * in_dim, 11);
        let attractors = decision_fixture(6 * out_dim, 13)
            .into_iter()
            .map(|v| v * 3.0)
            .collect::<Vec<_>>();
        let mut metric = vec![0.0f32; out_dim * out_dim];
        for i in 0..out_dim {
            metric[i * out_dim + i] = 1.0;
        }
        let config = DecisionQuantConfig {
            bits: 3,
            group_size: 4,
            ..DecisionQuantConfig::default()
        };
        let (quantized, report) = quantize_decision_gptq(
            &weight,
            out_dim,
            in_dim,
            &calibration,
            &attractors,
            &metric,
            &config,
        )?;
        // Naive round-to-nearest on the same per-group scales.
        let levels = 3.0f32;
        let mut naive = weight.clone();
        for r in 0..out_dim {
            for g in 0..in_dim.div_ceil(4) {
                let mut absmax = 0.0f32;
                for c in (g * 4)..((g + 1) * 4).min(in_dim) {
                    absmax = absmax.max(weight[r * in_dim + c].abs());
                }
                let scale = if absmax == 0.0 { 1.0 } else { absmax / levels };
                for c in (g * 4)..((g + 1) * 4).min(in_dim) {
                    let v = weight[r * in_dim + c];
                    naive[r * in_dim + c] = (v / scale).round().clamp(-levels, levels) * scale;
                }
            }
        }
        let error_of = |w: &[f32]| -> f64 {
            let mut acc = 0.0f64;
            for i in 0..n_cal {
                for r in 0..out_dim {
                    let mut full = 0.0f64;
                    let mut quant = 0.0f64;
                    for c in 0..in_dim {
                        full += f64::from(weight[r * in_dim + c])
                            * f64::from(calibration[i * in_dim + c]);
                        quant +=
                            f64::from(w[r * in_dim + c]) * f64::from(calibration[i * in_dim + c]);
                    }
                    acc += (full - quant) * (full - quant);
                }
            }
            acc / n_cal as f64
        };
        let naive_error = error_of(&naive);
        assert!(
            report.output_error < naive_error,
            "GPTQ output error {} is not below naive rounding {}",
            report.output_error,
            naive_error
        );
        // Every quantised value sits on its (row, group) grid.
        for r in 0..out_dim {
            for g in 0..in_dim.div_ceil(4) {
                let mut absmax = 0.0f64;
                for c in (g * 4)..((g + 1) * 4).min(in_dim) {
                    absmax = absmax.max(f64::from(weight[r * in_dim + c]).abs());
                }
                let scale = if absmax == 0.0 { 1.0 } else { absmax / 3.0 };
                for c in (g * 4)..((g + 1) * 4).min(in_dim) {
                    let v = f64::from(quantized[r * in_dim + c]);
                    let steps = v / scale;
                    assert!(
                        (steps - steps.round()).abs() < 1e-4,
                        "value {v} at ({r}, {c}) is off-grid (scale {scale})"
                    );
                }
            }
        }
        assert_eq!(report.samples, n_cal);
        Ok(())
    }

    #[test]
    fn test_decision_weighting_flips_nothing_when_margins_are_wide() -> anyhow::Result<()> {
        // Well-separated attractors and 8-bit weights: no calibration
        // decision may flip, weighted or not.
        let (out_dim, in_dim, n_cal) = (4usize, 8usize, 16usize);
        let weight = decision_fixture(out_dim * in_dim, 3)
            .into_iter()
            .map(|v| v * 0.25)
            .collect::<Vec<_>>();
        let calibration = decision_fixture(n_cal * in_dim, 5);
        let attractors: Vec<f32> = (0..4)
            .flat_map(|j| (0..out_dim).map(move |r| if r == j { 8.0 } else { 0.0 }))
            .collect();
        let mut metric = vec![0.0f32; out_dim * out_dim];
        for i in 0..out_dim {
            metric[i * out_dim + i] = 1.0;
        }
        for margin_floor_frac in [None, Some(0.05)] {
            let config = DecisionQuantConfig {
                bits: 8,
                group_size: 8,
                margin_floor_frac,
                ..DecisionQuantConfig::default()
            };
            let (_, report) = quantize_decision_gptq(
                &weight,
                out_dim,
                in_dim,
                &calibration,
                &attractors,
                &metric,
                &config,
            )?;
            assert_eq!(
                report.flips, 0,
                "margin_floor_frac {margin_floor_frac:?} flipped a wide-margin decision"
            );
        }
        Ok(())
    }

    #[test]
    fn test_decision_gptq_refuses_bad_inputs() {
        let weight = vec![1.0f32; 4];
        let calibration = vec![1.0f32; 4];
        let attractors = vec![0.0f32; 4];
        let metric = vec![1.0f32, 0.0, 0.0, 1.0];
        let bad_bits = DecisionQuantConfig {
            bits: 1,
            ..DecisionQuantConfig::default()
        };
        assert!(quantize_decision_gptq(
            &weight,
            2,
            2,
            &calibration,
            &attractors,
            &metric,
            &bad_bits
        )
        .is_err());
        let asymmetric = vec![1.0f32, 0.5, 0.0, 1.0];
        assert!(quantize_decision_gptq(
            &weight,
            2,
            2,
            &calibration,
            &attractors,
            &asymmetric,
            &DecisionQuantConfig::default()
        )
        .is_err());
        assert!(quantize_decision_gptq(
            &weight,
            2,
            2,
            &[1.0, f32::NAN, 0.0, 0.0],
            &attractors,
            &metric,
            &DecisionQuantConfig::default()
        )
        .is_err());
    }

    #[test]
    fn test_wave1_certificate_checks_pass() -> anyhow::Result<()> {
        let certs = wave1_certificate_checks()?;
        assert_eq!(certs.len(), 2);
        for c in certs {
            assert!(
                c.passed(),
                "cert {} failed: residual={} > tol={}",
                c.name,
                c.residual,
                c.tolerance
            );
        }
        Ok(())
    }
}
