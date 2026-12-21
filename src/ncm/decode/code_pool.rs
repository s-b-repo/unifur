//! Code n-gram pool drafting (idea 18): a corpus-built table from
//! coarse codes to finer-level child codes, proposed at zero network
//! cost and verified by ordinary level speculation.
//!
//! [`CodePool::build`] encodes the training corpus once (the caller
//! supplies the encoded level-code sequences) and histograms, for each
//! transition `j -> j + 1` and each level-`j` code, the level-`j+1`
//! codes of its children. A finer position `p` belongs to coarse
//! position `p · ℓ_j / ℓ_{j+1}`; that grouping is the pool's one
//! structural assumption. The draft distribution is the smoothed
//! histogram `p(c) = (count(c) + α) / (total + α·codebook)`; a coarse
//! code never seen drafts uniformly.
//!
//! [`PoolDraft`] is the [`LevelModel`] face of the pool: it returns the
//! log-probabilities above as logits, so it plugs into
//! [`super::Decoder::with_draft`] and `Speculation` exactly, and the
//! emitted codes are the target's distribution whatever the pool says.
//! A draft level is conditioned on the coarser reconstruction `ẑ`, not
//! on codes, so `PoolDraft` recovers the coarse codes by peeling:
//! level by level it pools the residual `ẑ` over each coarse segment,
//! snaps the mean to the nearest row of that level's codebook (codebooks
//! supplied at construction, e.g. from
//! [`SoftConceptCodec::level_codebook`]), and subtracts the snapped
//! contribution. For an additive piecewise-constant reconstruction this
//! peeling is exact; otherwise it is the approximation the available
//! `ẑ` supports, and a wrong peel only costs acceptance, never
//! correctness — verification decides.

use std::collections::HashMap;

use anyhow::{anyhow, ensure, Context, Result};
use burn::tensor::{backend::Backend, Int, Tensor};

use super::segment_span;
use crate::ncm::{LevelModel, SoftConceptCodec};

/// Histograms of finer-level child codes per (transition, coarse code).
#[derive(Debug, Clone, PartialEq)]
pub struct CodePool {
    lengths: Vec<usize>,
    codebook: usize,
    alpha: f64,
    /// `tables[t][coarse_code][child_code]` counts for transition `t -> t+1`.
    tables: Vec<HashMap<usize, Vec<f32>>>,
}

impl CodePool {
    /// Build a pool from encoded level-code sequences:
    /// `sequences[s][level]` is one sequence's codes at that level.
    /// Shapes are validated against `lengths` and `codebook`, and
    /// `alpha` (the add-α smoothing mass per code) must be finite and
    /// positive.
    pub fn build(
        sequences: &[Vec<Vec<usize>>],
        lengths: &[usize],
        codebook: usize,
        alpha: f64,
    ) -> Result<Self> {
        ensure!(
            !lengths.is_empty(),
            "code pool needs a schedule with at least one level"
        );
        ensure!(
            lengths.iter().all(|&l| l >= 1),
            "code pool lengths must all be at least 1, got {lengths:?}"
        );
        ensure!(
            lengths.windows(2).all(|w| w[0] < w[1]),
            "code pool lengths must strictly increase, got {lengths:?}"
        );
        ensure!(
            codebook >= 1,
            "code pool codebook must be at least 1, got {codebook}"
        );
        ensure!(
            alpha.is_finite() && alpha > 0.0,
            "code pool alpha must be finite and > 0, got {alpha}"
        );
        ensure!(
            !sequences.is_empty(),
            "code pool needs at least one encoded sequence"
        );
        for (s, sequence) in sequences.iter().enumerate() {
            ensure!(
                sequence.len() == lengths.len(),
                "sequence {s} has {} levels, the schedule has {}",
                sequence.len(),
                lengths.len()
            );
            for (level, (codes, &len)) in sequence.iter().zip(lengths).enumerate() {
                ensure!(
                    codes.len() == len,
                    "sequence {s} level {level} has {} codes, the schedule says {len}",
                    codes.len()
                );
                ensure!(
                    codes.iter().all(|&c| c < codebook),
                    "sequence {s} level {level} holds a code outside 0..{codebook}"
                );
            }
        }
        let mut tables: Vec<HashMap<usize, Vec<f32>>> = (0..lengths.len().saturating_sub(1))
            .map(|_| HashMap::new())
            .collect();
        for sequence in sequences {
            for t in 0..tables.len() {
                let coarse_len = lengths
                    .get(t)
                    .copied()
                    .ok_or_else(|| anyhow!("code pool transition {t} has no coarse length"))?;
                let fine_len = lengths
                    .get(t + 1)
                    .copied()
                    .ok_or_else(|| anyhow!("code pool transition {t} has no fine length"))?;
                let coarse = sequence
                    .get(t)
                    .ok_or_else(|| anyhow!("sequence has no level {t}"))?;
                let fine = sequence
                    .get(t + 1)
                    .ok_or_else(|| anyhow!("sequence has no level {}", t + 1))?;
                let table = tables
                    .get_mut(t)
                    .ok_or_else(|| anyhow!("code pool has no transition {t}"))?;
                for (position, &child) in fine.iter().enumerate() {
                    let coarse_code = coarse
                        .get(position * coarse_len / fine_len)
                        .copied()
                        .ok_or_else(|| anyhow!("child position {position} has no coarse code"))?;
                    let counts = table
                        .entry(coarse_code)
                        .or_insert_with(|| vec![0.0; codebook]);
                    if let Some(slot) = counts.get_mut(child) {
                        *slot += 1.0;
                    }
                }
            }
        }
        Ok(Self {
            lengths: lengths.to_vec(),
            codebook,
            alpha,
            tables,
        })
    }

    /// Level lengths `ℓ_1 < … < ℓ_K` the pool was built for.
    pub fn lengths(&self) -> &[usize] {
        &self.lengths
    }

    /// Number of levels `K`.
    pub fn levels(&self) -> usize {
        self.lengths.len()
    }

    /// Sequence length `ℓ_K`.
    pub fn seq_len(&self) -> usize {
        self.lengths.last().copied().unwrap_or(0)
    }

    /// Codebook size.
    pub fn codebook(&self) -> usize {
        self.codebook
    }

    /// Add-α smoothing mass per code.
    pub fn alpha(&self) -> f64 {
        self.alpha
    }

    fn transition(&self, level: usize, coarse_code: usize) -> Result<&HashMap<usize, Vec<f32>>> {
        ensure!(
            level >= 1 && level < self.levels(),
            "code pool draft level {level} is outside 1..{}",
            self.levels()
        );
        ensure!(
            coarse_code < self.codebook,
            "code pool coarse_code {coarse_code} is outside 0..{}",
            self.codebook
        );
        self.tables
            .get(level - 1)
            .ok_or_else(|| anyhow!("code pool has no transition into level {level}"))
    }

    /// Total histogram count behind (level, coarse code): 0 when the
    /// coarse code was never seen at that transition (the draft is then
    /// uniform).
    pub fn transition_total(&self, level: usize, coarse_code: usize) -> Result<usize> {
        let table = self.transition(level, coarse_code)?;
        Ok(table
            .get(&coarse_code)
            .map_or(0.0, |counts| counts.iter().sum::<f32>()) as usize)
    }

    /// The smoothed draft distribution over child codes at `level`
    /// given coarse code `coarse_code` at level `level − 1`. Sums to 1;
    /// every entry is positive (add-α smoothing).
    pub fn draft_distribution(&self, level: usize, coarse_code: usize) -> Result<Vec<f64>> {
        let table = self.transition(level, coarse_code)?;
        let zeros = vec![0.0f32; self.codebook];
        let counts = table.get(&coarse_code).unwrap_or(&zeros);
        let total: f64 = counts.iter().map(|&c| f64::from(c)).sum();
        let denom = total + self.alpha * self.codebook as f64;
        Ok(counts
            .iter()
            .map(|&c| (f64::from(c) + self.alpha) / denom)
            .collect())
    }

    /// The most likely child code at `level` given `coarse_code`
    /// (ties to the lowest code).
    pub fn argmax_child(&self, level: usize, coarse_code: usize) -> Result<usize> {
        let dist = self.draft_distribution(level, coarse_code)?;
        let mut best = 0usize;
        let mut best_value = f64::NEG_INFINITY;
        for (index, &value) in dist.iter().enumerate() {
            if value > best_value {
                best = index;
                best_value = value;
            }
        }
        Ok(best)
    }
}

/// A [`CodePool`] as a draft [`LevelModel`], returning log-probability
/// logits. Constructed from the pool and the host codebooks
/// (`codebooks[t]` is level `t`'s flat `[codebook × dim]` codebook, for
/// the `K − 1` coarse levels a draft can condition on), or from a
/// [`SoftConceptCodec`] via [`PoolDraft::from_codec`].
#[derive(Debug, Clone)]
pub struct PoolDraft<B: Backend> {
    pool: CodePool,
    codebooks: Vec<Vec<f32>>,
    dim: usize,
    device: B::Device,
}

impl<B: Backend> PoolDraft<B> {
    /// A pool draft over `pool`, peeling coarse codes out of `ẑ` with
    /// the supplied host codebooks. Shapes are validated: one codebook
    /// per coarse level (`levels − 1` of them), each holding
    /// `codebook × dim` finite values for a common `dim >= 1`.
    pub fn new(pool: CodePool, codebooks: Vec<Vec<f32>>, device: &B::Device) -> Result<Self> {
        let expected = pool.levels().saturating_sub(1);
        ensure!(
            codebooks.len() == expected,
            "pool draft needs {expected} codebooks (one per coarse level), got {}",
            codebooks.len()
        );
        let mut dim = 0usize;
        for (level, book) in codebooks.iter().enumerate() {
            ensure!(
                !book.is_empty() && book.len() % pool.codebook == 0,
                "pool draft codebook[{level}] holds {} values, not a multiple of the codebook {}",
                book.len(),
                pool.codebook
            );
            let width = book.len() / pool.codebook;
            if dim == 0 {
                dim = width;
            }
            ensure!(
                width == dim,
                "pool draft codebook[{level}] has latent width {width}, the first has {dim}"
            );
            ensure!(
                book.iter().all(|v| v.is_finite()),
                "pool draft codebook[{level}] holds a non-finite value"
            );
        }
        Ok(Self {
            pool,
            codebooks,
            dim,
            device: device.clone(),
        })
    }

    /// A pool draft whose codebooks are read from `codec` (planes
    /// `0..levels−1` of the pool's schedule).
    pub fn from_codec(
        pool: CodePool,
        codec: &dyn SoftConceptCodec<B>,
        device: &B::Device,
    ) -> Result<Self> {
        let mut codebooks = Vec::new();
        for level in 0..pool.levels().saturating_sub(1) {
            let tensor = codec
                .level_codebook(level)
                .with_context(|| format!("pool draft codebook for level {level}"))?;
            let dims = tensor.dims();
            ensure!(
                dims.first().copied() == Some(pool.codebook)
                    && dims.get(1).copied().unwrap_or(0) >= 1,
                "pool draft codebook for level {level} has shape {dims:?}, expected [{}]",
                pool.codebook
            );
            let values: Vec<f32> = tensor.into_data().convert::<f32>().iter::<f32>().collect();
            codebooks.push(values);
        }
        Self::new(pool, codebooks, device)
    }

    /// The pool this draft proposes from.
    pub fn pool(&self) -> &CodePool {
        &self.pool
    }

    /// Peel levels `0..level` out of the host `ẑ` and return the
    /// recovered codes of level `level − 1`, row-major.
    fn extract_coarse(
        &self,
        zhat: &[f32],
        rows: usize,
        seq_len: usize,
        dim: usize,
        level: usize,
    ) -> Result<Vec<usize>> {
        let mut residual = zhat.to_vec();
        let mut chosen_last: Vec<usize> = Vec::new();
        for t in 0..level {
            let len_t = self
                .pool
                .lengths
                .get(t)
                .copied()
                .ok_or_else(|| anyhow!("pool draft has no level {t}"))?;
            let book = self
                .codebooks
                .get(t)
                .ok_or_else(|| anyhow!("pool draft has no codebook for level {t}"))?;
            let mut chosen = vec![0usize; rows * len_t];
            for row in 0..rows {
                for seg in 0..len_t {
                    let span = segment_span(seg, len_t, seq_len);
                    let mut mean = vec![0.0f32; dim];
                    let lo = (row * seq_len + span.start) * dim;
                    let hi = (row * seq_len + span.end) * dim;
                    let block = residual.get(lo..hi).ok_or_else(|| {
                        anyhow!("pool draft: row {row} segment {seg} is outside ẑ")
                    })?;
                    for position in block.chunks_exact(dim) {
                        for (m, &v) in mean.iter_mut().zip(position) {
                            *m += v;
                        }
                    }
                    let count = span.len().max(1) as f32;
                    for m in &mut mean {
                        *m /= count;
                    }
                    let mut best = 0usize;
                    let mut best_distance = f32::INFINITY;
                    for (code, entry) in book.chunks_exact(dim).enumerate() {
                        let distance: f32 = entry
                            .iter()
                            .zip(&mean)
                            .map(|(e, m)| (e - m) * (e - m))
                            .sum();
                        if distance < best_distance {
                            best = code;
                            best_distance = distance;
                        }
                    }
                    if let Some(slot) = chosen.get_mut(row * len_t + seg) {
                        *slot = best;
                    }
                }
            }
            if t + 1 < level {
                // Subtract the snapped level before peeling the next.
                for row in 0..rows {
                    for position in 0..seq_len {
                        let seg = position * len_t / seq_len;
                        let code = chosen
                            .get(row * len_t + seg)
                            .copied()
                            .ok_or_else(|| anyhow!("pool draft: no peeled code at row {row}"))?;
                        let entry_start = code * dim;
                        let base = (row * seq_len + position) * dim;
                        let entry = book
                            .get(entry_start..entry_start + dim)
                            .ok_or_else(|| anyhow!("pool draft codebook row {code} is missing"))?;
                        let cell = residual.get_mut(base..base + dim).ok_or_else(|| {
                            anyhow!("pool draft: position {position} is outside ẑ")
                        })?;
                        for (slot, &e) in cell.iter_mut().zip(entry) {
                            *slot -= e;
                        }
                    }
                }
            }
            chosen_last = chosen;
        }
        Ok(chosen_last)
    }
}

impl<B: Backend> LevelModel<B> for PoolDraft<B> {
    fn level_logits(
        &self,
        level: usize,
        zhat_coarser: Tensor<B, 3>,
        prompt: Option<Tensor<B, 2, Int>>,
    ) -> Result<Tensor<B, 3>> {
        drop(prompt);
        let len = self
            .pool
            .lengths
            .get(level)
            .copied()
            .ok_or_else(|| anyhow!("pool draft level {level} is outside the pool schedule"))?;
        let [rows, seq_len, dim] = zhat_coarser.dims();
        ensure!(
            seq_len == self.pool.seq_len(),
            "pool draft: ẑ has sequence length {seq_len}, the pool schedule ends at {}",
            self.pool.seq_len()
        );
        ensure!(rows >= 1, "pool draft: ẑ has no rows");
        let codebook = self.pool.codebook;
        let zhat: Vec<f32> = zhat_coarser
            .into_data()
            .convert::<f32>()
            .iter::<f32>()
            .collect();
        ensure!(
            zhat.iter().all(|v| v.is_finite()),
            "pool draft: ẑ holds a non-finite value"
        );
        let mut logits = Vec::with_capacity(rows * len * codebook);
        if level == 0 {
            // No coarser level to condition on: draft uniformly.
            let uniform = (-(codebook as f64).ln()) as f32;
            logits.resize(rows * len * codebook, uniform);
        } else {
            ensure!(
                dim == self.dim,
                "pool draft: ẑ latent width {dim}, the codebooks have {}",
                self.dim
            );
            let coarse_len = self
                .pool
                .lengths
                .get(level - 1)
                .copied()
                .ok_or_else(|| anyhow!("pool draft has no coarse level for {level}"))?;
            let coarse = self.extract_coarse(&zhat, rows, seq_len, dim, level)?;
            for row in 0..rows {
                for position in 0..len {
                    let coarse_code = coarse
                        .get(row * coarse_len + position * coarse_len / len)
                        .copied()
                        .ok_or_else(|| anyhow!("pool draft: no coarse code for row {row}"))?;
                    let dist = self.pool.draft_distribution(level, coarse_code)?;
                    for &p in &dist {
                        logits.push((p.max(f64::MIN_POSITIVE)).ln() as f32);
                    }
                }
            }
        }
        Ok(Tensor::<B, 1>::from_floats(logits.as_slice(), &self.device)
            .reshape([rows, len, codebook]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ncm::decode::doubles::{ToyCodec, ToyModel};
    use crate::ncm::decode::{CodeSampler, DecodeBudget, DecodeConfig, Decoder, Speculation};
    use crate::ncm::ConceptCodec as _;
    use burn_ndarray::NdArray;
    use rand::{Rng, SeedableRng};

    type B = NdArray<f32>;

    fn fixture_pool() -> Result<CodePool> {
        // lengths [1, 2, 4, 8], codebook 4. Level-0 code 2 mostly has
        // children [3, 3]; code 1 has children [0, 2].
        let mut sequences = Vec::new();
        for _ in 0..3 {
            sequences.push(vec![
                vec![2],
                vec![3, 3],
                vec![0, 1, 2, 3],
                vec![0, 0, 1, 1, 2, 2, 3, 3],
            ]);
        }
        sequences.push(vec![
            vec![1],
            vec![0, 2],
            vec![3, 3, 3, 3],
            vec![0, 0, 0, 0, 0, 0, 0, 0],
        ]);
        CodePool::build(&sequences, &[1, 2, 4, 8], 4, 0.5)
    }

    #[test]
    fn test_pool_draft_argmax_is_the_majority_child() -> Result<()> {
        let pool = fixture_pool()?;
        assert_eq!(pool.argmax_child(1, 2)?, 3);
        assert_eq!(pool.argmax_child(1, 1)?, 0);
        let dist = pool.draft_distribution(1, 2)?;
        let total: f64 = dist.iter().sum();
        assert!((total - 1.0).abs() < 1e-12, "distribution sums to {total}");
        // Add-α smoothing: every code has positive mass, and the
        // majority child's mass is the smoothed histogram value:
        // counts for code 2 at level 1 are [0,0,1,6] (children of the
        // three code-2 sequences are [3,3] each, plus the code-1
        // sequence contributes two children to code 1's histogram, not
        // code 2's). For coarse code 2: total 6, p(3) = 6.5 / (6 + 2).
        assert!((dist.get(3).copied().unwrap_or(0.0) - 6.5 / 8.0).abs() < 1e-12);
        assert!(dist.iter().all(|&p| p > 0.0));
        // Unseen coarse code (3 at level 1 never occurred): uniform.
        assert_eq!(pool.transition_total(1, 3)?, 0);
        let uniform = pool.draft_distribution(1, 3)?;
        assert!(uniform.iter().all(|&p| (p - 0.25).abs() < 1e-12));
        // Bad queries name the field.
        assert!(pool.draft_distribution(0, 0).is_err());
        assert!(pool.draft_distribution(1, 4).is_err());
        assert!(pool.argmax_child(4, 0).is_err());
        Ok(())
    }

    #[test]
    fn test_pool_build_validates_shapes() -> Result<()> {
        let bad_alpha = CodePool::build(&[vec![vec![0]]], &[1], 2, 0.0);
        assert!(bad_alpha.is_err());
        let bad_len = CodePool::build(&[vec![vec![0, 1]]], &[1, 2], 2, 0.5);
        assert!(bad_len.is_err());
        let bad_code = CodePool::build(&[vec![vec![5]]], &[1], 2, 0.5);
        assert!(bad_code.is_err());
        let bad_schedule = CodePool::build(&[vec![vec![0], vec![0]]], &[2, 1], 2, 0.5);
        assert!(bad_schedule.is_err());
        assert!(CodePool::build(&[], &[1], 2, 0.5).is_err());
        Ok(())
    }

    fn host_sequences(
        codec: &ToyCodec<B>,
        rows: usize,
        seed: u64,
        device: &burn_ndarray::NdArrayDevice,
    ) -> Result<Vec<Vec<Vec<usize>>>> {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
        // Token ids must stay inside the codec's vocabulary: the range is
        // the codec's own vocab, not a hard-coded 6 (the pool test builds
        // its codec with vocab 5, where a drawn 5 is outside 0..5).
        let vocab = i64::try_from(codec.vocab_size())
            .map_err(|err| anyhow!("toy vocab {} does not fit i64: {err}", codec.vocab_size()))?;
        let tokens: Vec<i64> = (0..rows * 8).map(|_| rng.random_range(0..vocab)).collect();
        let tensor = Tensor::<B, 1, Int>::from_ints(tokens.as_slice(), device).reshape([rows, 8]);
        let encoded = codec.encode(tensor)?;
        let mut sequences = vec![vec![Vec::new(); encoded.codes.len()]; rows];
        for (level, codes) in encoded.codes.iter().enumerate() {
            let len = codes.dims()[1];
            let flat: Vec<i64> = codes
                .clone()
                .into_data()
                .convert::<i64>()
                .iter::<i64>()
                .collect();
            for (row, sequence) in sequences.iter_mut().enumerate() {
                let slice = flat
                    .get(row * len..(row + 1) * len)
                    .ok_or_else(|| anyhow!("encoded row {row} is missing"))?;
                let host: Vec<usize> = slice.iter().map(|&v| v as usize).collect();
                if let Some(slot) = sequence.get_mut(level) {
                    *slot = host;
                }
            }
        }
        Ok(sequences)
    }

    #[test]
    fn test_pool_speculation_emits_target_exact_greedy_codes() -> Result<()> {
        let device = burn_ndarray::NdArrayDevice::default();
        let codec = ToyCodec::<B>::new(vec![1, 2, 4, 8], 6, 4, 5, 3.0, 11, &device)?;
        let target = ToyModel::<B>::random(vec![1, 2, 4, 8], 6, 4, 1.0, 111, &device)?;
        let sequences = host_sequences(&codec, 5, 7, &device)?;
        let pool = CodePool::build(&sequences, &[1, 2, 4, 8], 6, 0.5)?;
        let draft = PoolDraft::<B>::from_codec(pool, &codec as &dyn SoftConceptCodec<B>, &device)?;
        let config = DecodeConfig {
            speculation: Some(Speculation { draft_levels: 3 }),
            ..DecodeConfig::default()
        };
        let budget = DecodeBudget::unlimited();
        let speculated = Decoder::new(&codec, &target, &device)
            .with_draft(&draft)
            .decode(None, 2, &config, &budget, None)?;
        let plain = Decoder::new(&codec, &target, &device).decode(
            None,
            2,
            &DecodeConfig::default(),
            &budget,
            None,
        )?;
        assert_eq!(speculated.codes, plain.codes);
        assert_eq!(speculated.tokens, plain.tokens);
        assert!(speculated.report.draft_calls > 0);
        assert!(CodeSampler::greedy().is_greedy());
        Ok(())
    }
}
