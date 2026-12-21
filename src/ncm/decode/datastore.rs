//! JL-keyed kNN level datastore (as-12): near-exact strings a small
//! specialist trained on, retrieved at decode time by a seeded random
//! projection of the pooled coarse reconstruction.
//!
//! A [`LevelDatastore`] holds, for one level, keys
//! `k = R · pool(ẑ^(level−1))` — `R ∈ R^{64×d}` Gaussian with entries
//! `N(0, 1/64)`, seeded, so projected distances estimate input
//! distances — and the level codes actually used at those windows in
//! the encoded corpus. The builder takes host entries
//! `(key_input, code)` where `key_input` is the pooled `ẑ` segment
//! (one vector per window) and `code` is that window's true code at
//! this level. Retrieval is brute-force squared Euclidean distance
//! over the projected keys; `p_kNN(c) ∝ Σ_j exp(−‖k−k_j‖²/h)·1[c_j=c]`
//! over the `m` nearest neighbours.
//!
//! Two uses: interpolation `p = (1−λ_k)·p_gen + λ_k·p_kNN` with a
//! per-level schedule [`lambda_at`] (larger at fine levels — local
//! detail is what a datastore remembers), which changes the sampling
//! distribution and is therefore *not* applied by the decoder; and
//! the draft-only form, [`DatastoreDraft`] as a [`LevelModel`] under
//! `Speculation` ([`super::DatastoreUse`]), which is target-exact.
//! The decoder wires only the draft form.

use std::cell::Cell;

use anyhow::{anyhow, ensure, Result};
use burn::tensor::{backend::Backend, Int, Tensor};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use super::{segment_span, standard_normal};
use crate::ncm::LevelModel;

/// Default JL projection width.
pub const DEFAULT_PROJECTION_DIM: usize = 64;

/// One retrieved neighbour: its entry index, its code, and the squared
/// Euclidean distance between the projected query and key.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KnnNeighbour {
    pub index: usize,
    pub code: usize,
    pub distance2: f64,
}

/// λ at `level` of `levels` under the coarse-to-fine schedule: 0 at
/// the coarsest level, `max_lambda` at the finest, linear between.
/// `max_lambda` must lie in `[0, 1]`.
pub fn lambda_at(level: usize, levels: usize, max_lambda: f64) -> Result<f64> {
    ensure!(levels >= 1, "lambda schedule needs at least one level");
    ensure!(
        level < levels,
        "lambda schedule level {level} is outside 0..{levels}"
    );
    ensure!(
        max_lambda.is_finite() && (0.0..=1.0).contains(&max_lambda),
        "lambda schedule max_lambda must be in [0, 1], got {max_lambda}"
    );
    if levels == 1 {
        return Ok(0.0);
    }
    Ok(max_lambda * level as f64 / (levels - 1) as f64)
}

/// The full coarse-to-fine λ schedule for `levels` levels.
pub fn lambda_schedule(levels: usize, max_lambda: f64) -> Result<Vec<f64>> {
    (0..levels)
        .map(|level| lambda_at(level, levels, max_lambda))
        .collect()
}

/// One level's datastore: projected keys and their codes.
#[derive(Debug, Clone, PartialEq)]
pub struct LevelDatastore {
    projection: Vec<f32>,
    proj_dim: usize,
    input_dim: usize,
    keys: Vec<Vec<f32>>,
    codes: Vec<usize>,
    codebook: usize,
    level: usize,
}

fn check_entries(entries: &[(Vec<f32>, usize)], input_dim: usize, codebook: usize) -> Result<()> {
    ensure!(
        input_dim >= 1,
        "datastore input_dim must be at least 1, got {input_dim}"
    );
    ensure!(
        codebook >= 1,
        "datastore codebook must be at least 1, got {codebook}"
    );
    ensure!(
        !entries.is_empty(),
        "datastore needs at least one (key_input, code) entry"
    );
    for (index, (key, code)) in entries.iter().enumerate() {
        ensure!(
            key.len() == input_dim,
            "datastore entry {index} key_input has length {}, input_dim is {input_dim}",
            key.len()
        );
        ensure!(
            key.iter().all(|v| v.is_finite()),
            "datastore entry {index} key_input holds a non-finite value"
        );
        ensure!(
            *code < codebook,
            "datastore entry {index} code {code} is outside 0..{codebook}"
        );
    }
    Ok(())
}

impl LevelDatastore {
    /// Build with a seeded Gaussian JL projection (`proj_dim × input_dim`,
    /// entries `N(0, 1/proj_dim)`), projecting every entry's key_input.
    pub fn build(
        entries: &[(Vec<f32>, usize)],
        input_dim: usize,
        proj_dim: usize,
        codebook: usize,
        level: usize,
        seed: u64,
    ) -> Result<Self> {
        ensure!(
            proj_dim >= 1,
            "datastore proj_dim must be at least 1, got {proj_dim}"
        );
        check_entries(entries, input_dim, codebook)?;
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let scale = 1.0 / (proj_dim as f64).sqrt();
        let projection: Vec<f32> = (0..proj_dim * input_dim)
            .map(|_| (standard_normal(&mut rng) * scale) as f32)
            .collect();
        Self::build_with_projection(entries, projection, proj_dim, input_dim, codebook, level)
    }

    /// Build with a caller-supplied projection (row-major
    /// `[proj_dim, input_dim]`, finite), projecting every entry's
    /// key_input with it.
    pub fn build_with_projection(
        entries: &[(Vec<f32>, usize)],
        projection: Vec<f32>,
        proj_dim: usize,
        input_dim: usize,
        codebook: usize,
        level: usize,
    ) -> Result<Self> {
        ensure!(
            proj_dim >= 1,
            "datastore proj_dim must be at least 1, got {proj_dim}"
        );
        check_entries(entries, input_dim, codebook)?;
        ensure!(
            projection.len() == proj_dim * input_dim,
            "datastore projection holds {} values, expected {proj_dim}×{input_dim}",
            projection.len()
        );
        ensure!(
            projection.iter().all(|v| v.is_finite()),
            "datastore projection holds a non-finite value"
        );
        let mut keys = Vec::with_capacity(entries.len());
        let mut codes = Vec::with_capacity(entries.len());
        for (key, code) in entries {
            keys.push(project_with(&projection, proj_dim, input_dim, key)?);
            codes.push(*code);
        }
        Ok(Self {
            projection,
            proj_dim,
            input_dim,
            keys,
            codes,
            codebook,
            level,
        })
    }

    /// Entries stored.
    pub fn len(&self) -> usize {
        self.keys.len()
    }

    /// Whether nothing is stored (builders refuse empty entries, so a
    /// built datastore is never empty).
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    /// JL width.
    pub fn proj_dim(&self) -> usize {
        self.proj_dim
    }

    /// Key-input width.
    pub fn input_dim(&self) -> usize {
        self.input_dim
    }

    /// Codebook size the codes index.
    pub fn codebook(&self) -> usize {
        self.codebook
    }

    /// Level these entries belong to.
    pub fn level(&self) -> usize {
        self.level
    }

    /// Project one key_input: `R · key_input`.
    pub fn project(&self, key_input: &[f32]) -> Result<Vec<f32>> {
        ensure!(
            key_input.len() == self.input_dim,
            "datastore query has length {}, input_dim is {}",
            key_input.len(),
            self.input_dim
        );
        ensure!(
            key_input.iter().all(|v| v.is_finite()),
            "datastore query holds a non-finite value"
        );
        project_with(&self.projection, self.proj_dim, self.input_dim, key_input)
    }

    /// The `m` nearest neighbours of `query_input` by projected
    /// squared Euclidean distance, nearest first (ties to the lower
    /// entry index); `m` above the entry count takes every entry.
    pub fn knn(&self, query_input: &[f32], m: usize) -> Result<Vec<KnnNeighbour>> {
        ensure!(m >= 1, "datastore neighbours m must be at least 1, got {m}");
        let query = self.project(query_input)?;
        let mut scored: Vec<KnnNeighbour> = self
            .keys
            .iter()
            .zip(&self.codes)
            .enumerate()
            .map(|(index, (key, &code))| KnnNeighbour {
                index,
                code,
                distance2: key
                    .iter()
                    .zip(&query)
                    .map(|(&a, &b)| {
                        let d = f64::from(a) - f64::from(b);
                        d * d
                    })
                    .sum(),
            })
            .collect();
        scored.sort_by(|a, b| {
            a.distance2
                .total_cmp(&b.distance2)
                .then(a.index.cmp(&b.index))
        });
        scored.truncate(m);
        Ok(scored)
    }

    /// `p_kNN` over the codebook from the `m` nearest neighbours of
    /// `query_input`, kernel `exp(−distance²/h)`. `bandwidth` (`h`)
    /// must be finite and positive. The kernel is evaluated relative
    /// to the nearest neighbour's distance (a constant factor that
    /// cancels in the normalisation), so distant entries underflow to
    /// zero weight rather than the whole distribution doing so.
    pub fn knn_distribution(
        &self,
        query_input: &[f32],
        m: usize,
        bandwidth: f64,
    ) -> Result<Vec<f64>> {
        ensure!(
            bandwidth.is_finite() && bandwidth > 0.0,
            "datastore bandwidth must be finite and > 0, got {bandwidth}"
        );
        let neighbours = self.knn(query_input, m)?;
        let nearest = neighbours.first().map_or(0.0, |n| n.distance2);
        let mut dist = vec![0.0f64; self.codebook];
        for neighbour in &neighbours {
            let weight = (-(neighbour.distance2 - nearest) / bandwidth).exp();
            if let Some(slot) = dist.get_mut(neighbour.code) {
                *slot += weight;
            }
        }
        let total: f64 = dist.iter().sum();
        ensure!(
            total > 0.0 && total.is_finite(),
            "datastore p_kNN weights sum to {total} for level {}",
            self.level
        );
        for slot in &mut dist {
            *slot /= total;
        }
        Ok(dist)
    }

    /// `(1 − λ)·p_gen + λ·p_kNN(query_input)` — the interpolating form
    /// of the datastore (as-12). `lambda` must lie in `[0, 1]`;
    /// `p_gen` must be a finite, non-negative distribution over the
    /// codebook (it is renormalised). This changes the sampling
    /// distribution; the decoder does not apply it.
    pub fn interpolated_distribution(
        &self,
        p_gen: &[f64],
        query_input: &[f32],
        m: usize,
        bandwidth: f64,
        lambda: f64,
    ) -> Result<Vec<f64>> {
        ensure!(
            lambda.is_finite() && (0.0..=1.0).contains(&lambda),
            "datastore lambda must be in [0, 1], got {lambda}"
        );
        ensure!(
            p_gen.len() == self.codebook,
            "datastore p_gen holds {} values, the codebook is {}",
            p_gen.len(),
            self.codebook
        );
        ensure!(
            p_gen.iter().all(|&p| p.is_finite() && p >= 0.0),
            "datastore p_gen holds a negative or non-finite value"
        );
        let gen_total: f64 = p_gen.iter().sum();
        ensure!(
            gen_total > 0.0,
            "datastore p_gen sums to {gen_total}, so it is not a distribution"
        );
        let knn = self.knn_distribution(query_input, m, bandwidth)?;
        Ok(p_gen
            .iter()
            .zip(&knn)
            .map(|(&g, &k)| (1.0 - lambda) * (g / gen_total) + lambda * k)
            .collect())
    }
}

fn project_with(
    projection: &[f32],
    proj_dim: usize,
    input_dim: usize,
    key_input: &[f32],
) -> Result<Vec<f32>> {
    let mut out = Vec::with_capacity(proj_dim);
    for row in 0..proj_dim {
        let start = row * input_dim;
        let weights = projection
            .get(start..start + input_dim)
            .ok_or_else(|| anyhow!("datastore projection row {row} is missing"))?;
        out.push(
            weights
                .iter()
                .zip(key_input)
                .map(|(&w, &x)| f64::from(w) * f64::from(x))
                .sum::<f64>() as f32,
        );
    }
    Ok(out)
}

/// A per-level datastore set as a draft [`LevelModel`]: at `level`,
/// each position's window of `ẑ^(level−1)` is pooled (mean over the
/// position's segment), projected, and answered with `p_kNN` as
/// log-probability logits. Levels without a datastore draft uniformly.
/// Lookups are counted ([`DatastoreDraft::lookups`]).
#[derive(Debug, Clone)]
pub struct DatastoreDraft<B: Backend> {
    stores: Vec<Option<LevelDatastore>>,
    lengths: Vec<usize>,
    codebook: usize,
    neighbours: usize,
    bandwidth: f64,
    lookups: Cell<usize>,
    device: B::Device,
}

impl<B: Backend> DatastoreDraft<B> {
    /// A datastore draft over per-level `stores` (one slot per level,
    /// `None` drafting uniformly). Shapes are validated: the schedule
    /// strictly increases, every present store sits at its slot's level
    /// with the draft's codebook, and all present stores share one
    /// key-input width. `neighbours` and `bandwidth` are the `m` and
    /// `h` of `p_kNN`.
    pub fn new(
        stores: Vec<Option<LevelDatastore>>,
        lengths: Vec<usize>,
        codebook: usize,
        neighbours: usize,
        bandwidth: f64,
        device: &B::Device,
    ) -> Result<Self> {
        ensure!(
            !lengths.is_empty() && lengths.iter().all(|&l| l >= 1),
            "datastore draft lengths must be non-empty and >= 1, got {lengths:?}"
        );
        ensure!(
            lengths.windows(2).all(|w| w[0] < w[1]),
            "datastore draft lengths must strictly increase, got {lengths:?}"
        );
        ensure!(
            stores.len() == lengths.len(),
            "datastore draft holds {} stores for {} levels",
            stores.len(),
            lengths.len()
        );
        ensure!(
            codebook >= 1,
            "datastore draft codebook must be at least 1, got {codebook}"
        );
        ensure!(
            neighbours >= 1,
            "datastore draft neighbours must be at least 1, got {neighbours}"
        );
        ensure!(
            bandwidth.is_finite() && bandwidth > 0.0,
            "datastore draft bandwidth must be finite and > 0, got {bandwidth}"
        );
        let mut input_dim: Option<usize> = None;
        let mut present = 0usize;
        for (level, store) in stores.iter().enumerate() {
            if let Some(store) = store {
                present += 1;
                ensure!(
                    store.level == level,
                    "datastore draft store at slot {level} belongs to level {}",
                    store.level
                );
                ensure!(
                    store.codebook == codebook,
                    "datastore draft store at level {level} has codebook {}, the draft's is {codebook}",
                    store.codebook
                );
                match input_dim {
                    None => input_dim = Some(store.input_dim),
                    Some(w) => ensure!(
                        store.input_dim == w,
                        "datastore draft store at level {level} has input_dim {}, the rest have {w}",
                        store.input_dim
                    ),
                }
            }
        }
        ensure!(
            present >= 1,
            "datastore draft needs at least one level store; every slot was None"
        );
        Ok(Self {
            stores,
            lengths,
            codebook,
            neighbours,
            bandwidth,
            lookups: Cell::new(0),
            device: device.clone(),
        })
    }

    /// Window lookups made so far (one per drafted position with a
    /// datastore at its level).
    pub fn lookups(&self) -> usize {
        self.lookups.get()
    }
}

impl<B: Backend> LevelModel<B> for DatastoreDraft<B> {
    fn level_logits(
        &self,
        level: usize,
        zhat_coarser: Tensor<B, 3>,
        prompt: Option<Tensor<B, 2, Int>>,
    ) -> Result<Tensor<B, 3>> {
        drop(prompt);
        let len = self
            .lengths
            .get(level)
            .copied()
            .ok_or_else(|| anyhow!("datastore draft level {level} is outside the schedule"))?;
        let seq_len = self
            .lengths
            .last()
            .copied()
            .ok_or_else(|| anyhow!("datastore draft schedule is empty"))?;
        let [rows, z_seq_len, dim] = zhat_coarser.dims();
        ensure!(
            z_seq_len == seq_len,
            "datastore draft: ẑ has sequence length {z_seq_len}, the schedule ends at {seq_len}"
        );
        ensure!(rows >= 1, "datastore draft: ẑ has no rows");
        let codebook = self.codebook;
        let zhat: Vec<f32> = zhat_coarser
            .into_data()
            .convert::<f32>()
            .iter::<f32>()
            .collect();
        ensure!(
            zhat.iter().all(|v| v.is_finite()),
            "datastore draft: ẑ holds a non-finite value"
        );
        let mut logits = Vec::with_capacity(rows * len * codebook);
        let store = self.stores.get(level).and_then(|s| s.as_ref());
        match store {
            None => {
                let uniform = (-(codebook as f64).ln()) as f32;
                logits.resize(rows * len * codebook, uniform);
            }
            Some(store) => {
                ensure!(
                    dim == store.input_dim,
                    "datastore draft: ẑ latent width {dim}, level {level} keys take {}",
                    store.input_dim
                );
                for row in 0..rows {
                    for position in 0..len {
                        let span = segment_span(position, len, seq_len);
                        let lo = (row * seq_len + span.start) * dim;
                        let hi = (row * seq_len + span.end) * dim;
                        let block = zhat.get(lo..hi).ok_or_else(|| {
                            anyhow!("datastore draft: row {row} position {position} is outside ẑ")
                        })?;
                        let mut pooled = vec![0.0f32; dim];
                        for window in block.chunks_exact(dim) {
                            for (slot, &v) in pooled.iter_mut().zip(window) {
                                *slot += v;
                            }
                        }
                        let count = span.len().max(1) as f32;
                        for slot in &mut pooled {
                            *slot /= count;
                        }
                        self.lookups.set(self.lookups.get() + 1);
                        let dist =
                            store.knn_distribution(&pooled, self.neighbours, self.bandwidth)?;
                        for &p in &dist {
                            // p_kNN is exactly zero off the neighbours'
                            // codes; the floor keeps logits finite, at a
                            // mass no sampler can distinguish from zero.
                            logits.push((p.max(1e-12)).ln() as f32);
                        }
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
    use crate::ncm::decode::{DecodeBudget, DecodeConfig, Decoder};
    use crate::ncm::ConceptCodec;
    use burn_ndarray::NdArray;
    use rand::Rng;

    type B = NdArray<f32>;

    fn identity_store() -> Result<LevelDatastore> {
        // Identity projection in 2-D, so retrieval is exact input-space
        // nearest neighbour and the fixture's expectations are known.
        LevelDatastore::build_with_projection(
            &[
                (vec![0.0, 0.0], 1),
                (vec![0.1, 0.0], 2),
                (vec![5.0, 5.0], 3),
                (vec![0.0, 0.2], 2),
            ],
            vec![1.0, 0.0, 0.0, 1.0],
            2,
            2,
            4,
            1,
        )
    }

    #[test]
    fn test_retrieval_returns_the_fixture_neighbours() -> Result<()> {
        let store = identity_store()?;
        let neighbours = store.knn(&[0.05, 0.0], 2)?;
        assert_eq!(neighbours.len(), 2);
        assert_eq!(neighbours.first().map(|n| n.index), Some(0));
        assert_eq!(neighbours.first().map(|n| n.code), Some(1));
        assert_eq!(neighbours.get(1).map(|n| n.index), Some(1));
        assert_eq!(neighbours.get(1).map(|n| n.code), Some(2));
        // The far entry only appears when everything is retrieved.
        let all = store.knn(&[0.05, 0.0], 99)?;
        assert_eq!(all.len(), 4);
        assert_eq!(all.last().map(|n| n.code), Some(3));
        assert!(store.knn(&[0.0, 0.0], 0).is_err());
        // Seeded Gaussian build: a stored key retrieves itself first.
        let entries: Vec<(Vec<f32>, usize)> = (0..6)
            .map(|i| (vec![i as f32, (i * 3) as f32, 1.0], i % 4))
            .collect();
        let built = LevelDatastore::build(&entries, 3, DEFAULT_PROJECTION_DIM, 4, 0, 42)?;
        assert_eq!(built.proj_dim(), DEFAULT_PROJECTION_DIM);
        let me = entries.get(3).ok_or_else(|| anyhow!("fixture entry 3"))?;
        let found = built.knn(&me.0, 1)?;
        assert_eq!(found.first().map(|n| n.index), Some(3));
        assert_eq!(found.first().map(|n| n.distance2), Some(0.0));
        Ok(())
    }

    #[test]
    fn test_interpolation_weights_are_validated() -> Result<()> {
        let store = identity_store()?;
        let p_gen = [0.4, 0.3, 0.2, 0.1];
        let at_gen = store.interpolated_distribution(&p_gen, &[0.05, 0.0], 2, 1.0, 0.0)?;
        assert!((at_gen.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        for (a, &g) in at_gen.iter().zip(&p_gen) {
            assert!((a - g).abs() < 1e-12, "λ=0 must be p_gen, got {at_gen:?}");
        }
        let at_knn = store.interpolated_distribution(&p_gen, &[0.05, 0.0], 2, 1.0, 1.0)?;
        assert!((at_knn.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!(store
            .interpolated_distribution(&p_gen, &[0.0, 0.0], 2, 1.0, -0.1)
            .is_err());
        assert!(store
            .interpolated_distribution(&p_gen, &[0.0, 0.0], 2, 1.0, 1.5)
            .is_err());
        assert!(store
            .interpolated_distribution(&[0.0, 0.0], &[0.0, 0.0], 2, 1.0, 0.5)
            .is_err());
        assert!(store.knn_distribution(&[0.0, 0.0], 2, 0.0).is_err());
        // The schedule rises coarse to fine and ends at max_lambda.
        let schedule = lambda_schedule(4, 0.6)?;
        assert_eq!(schedule.len(), 4);
        assert_eq!(schedule.first().copied(), Some(0.0));
        assert_eq!(schedule.last().copied(), Some(0.6));
        assert!(schedule.windows(2).all(|w| w[0] < w[1]));
        assert!(lambda_at(4, 4, 0.5).is_err());
        assert!(lambda_schedule(4, 1.5).is_err());
        // Builder validation.
        assert!(LevelDatastore::build(&[(vec![0.0], 9)], 1, 4, 4, 0, 1).is_err());
        assert!(LevelDatastore::build(&[], 2, 4, 4, 0, 1).is_err());
        Ok(())
    }

    #[test]
    fn test_datastore_draft_speculation_is_target_exact_greedy() -> Result<()> {
        let device = burn_ndarray::NdArrayDevice::default();
        let codec = ToyCodec::<B>::new(vec![1, 2, 4, 8], 6, 4, 5, 3.0, 13, &device)?;
        let target = ToyModel::<B>::random(vec![1, 2, 4, 8], 6, 4, 1.0, 113, &device)?;
        let lengths = codec.schedule().lengths().to_vec();
        let codebook = codec.codebook_size();
        let dim = codec.latent_dim();
        // Encoded corpus rows, then per-level entries from the pooled
        // coarse reconstruction and the true fine code.
        let rows = 5usize;
        let mut rng = rand_chacha::ChaCha12Rng::seed_from_u64(9);
        let tokens: Vec<i64> = (0..rows * 8).map(|_| rng.random_range(0..5i64)).collect();
        let tokens = Tensor::<B, 1, Int>::from_ints(tokens.as_slice(), &device).reshape([rows, 8]);
        let encoded = codec.encode(tokens)?;
        let mut stores: Vec<Option<LevelDatastore>> = Vec::new();
        for level in 0..lengths.len() {
            if level == 0 {
                stores.push(None);
                continue;
            }
            let prefix: Vec<Tensor<B, 2, Int>> =
                encoded.codes.iter().take(level).cloned().collect();
            let zhat = codec.reconstruct(&prefix, rows)?;
            let [_, seq_len, _] = zhat.dims();
            let host: Vec<f32> = zhat.into_data().convert::<f32>().iter::<f32>().collect();
            let true_codes: Vec<i64> = encoded
                .codes
                .get(level)
                .ok_or_else(|| anyhow!("level {level} codes"))?
                .clone()
                .into_data()
                .convert::<i64>()
                .iter::<i64>()
                .collect();
            let len = lengths.get(level).copied().unwrap_or(0);
            let mut entries: Vec<(Vec<f32>, usize)> = Vec::new();
            for row in 0..rows {
                for position in 0..len {
                    let span = segment_span(position, len, seq_len);
                    let mut pooled = vec![0.0f32; dim];
                    for pos in span.clone() {
                        let base = (row * seq_len + pos) * dim;
                        let slice = host
                            .get(base..base + dim)
                            .ok_or_else(|| anyhow!("corpus window is missing"))?;
                        for (slot, &v) in pooled.iter_mut().zip(slice) {
                            *slot += v;
                        }
                    }
                    let count = span.len().max(1) as f32;
                    for slot in &mut pooled {
                        *slot /= count;
                    }
                    let code = true_codes
                        .get(row * len + position)
                        .copied()
                        .ok_or_else(|| anyhow!("true code is missing"))?;
                    entries.push((pooled, code as usize));
                }
            }
            stores.push(Some(LevelDatastore::build(
                &entries,
                dim,
                DEFAULT_PROJECTION_DIM,
                codebook,
                level,
                100 + level as u64,
            )?));
        }
        let draft = DatastoreDraft::<B>::new(stores, lengths, codebook, 4, 1.0, &device)?;
        let config = DecodeConfig {
            datastore: Some(crate::ncm::decode::DatastoreUse { draft_levels: 3 }),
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
        assert!(
            speculated.report.datastore_calls > 0,
            "{:?}",
            speculated.report
        );
        assert!(draft.lookups() > 0);
        Ok(())
    }
}
