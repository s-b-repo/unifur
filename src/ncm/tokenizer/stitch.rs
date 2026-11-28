//! Exact stitching: reconstruct token rows longer than the codec window `L`.
//!
//! A codec reads windows of exactly `L` tokens, so a target longer than `L`
//! could not be reconstructed at all, and packs drop such records as
//! "over width". Stitching removes that ceiling without touching the codec:
//!
//! - [`windows`] cuts a row of `n ≥ 1` tokens into `⌈n/L⌉` consecutive
//!   windows of `L` tokens; only the last one is padded, with `pad`.
//! - [`reconstruct_windows`] is the fixed-window path `ncm tokenizer
//!   reconstruct` always ran: encode, reconstruct from every level, decode,
//!   argmax, 16 windows per batch.
//! - [`reconstruct_rows`] feeds every row's windows, in order, through
//!   [`reconstruct_windows`], concatenates each row's windows and keeps its
//!   first `n` tokens.
//!
//! The codec carries no state across windows, so what stitching changes is
//! only which windows are formed. Certified identities (group `ncm`):
//!
//! - the windows partition the row: their concatenation, cut to `n`, is the
//!   row, and everything after `n` is `pad` (`stitch_windows_partition_every_length`);
//! - a row of exactly `L` tokens is one window, so stitching it is the
//!   fixed-window path bit for bit (`stitched_rows_of_length_l_are_the_fixed_window_path`);
//! - each window of a stitched row reconstructs to what that window gives
//!   alone (`stitched_window_equals_the_window_alone`);
//! - with a lexical codec, whose finest code is the token ID, stitched
//!   reconstruction is the identity at every length
//!   (`stitched_lexical_codec_round_trips_every_length`).
//!
//! Stitching does not make a lossy codec exact: a row of `n` tokens is
//! still exact only when all `n` reconstructions are, so a codec with
//! per-token accuracy `p` keeps roughly `p^n` of long rows. The exact
//! remedy for that is the lexical finest level ([`super::NcmTokenizer::into_lexical`]).

use super::super::{instruction::SpecialTokens, ConceptCodec};
use super::{micro_config, micro_tokenizer, NcmTokenizer, NcmTokenizerConfig};
use anyhow::{ensure, Result};
use burn::tensor::backend::Backend;
use burn::tensor::{Int, Tensor};

/// Windows per encode/decode batch, as the fixed-window CLI path always used.
pub const WINDOWS_PER_BATCH: usize = 16;

/// Cut `ids` into `⌈n/len⌉` windows of `len` tokens, padding only the last.
pub fn windows(ids: &[u16], len: usize, pad: u16) -> Result<Vec<Vec<u16>>> {
    ensure!(len >= 1, "a codec window holds at least one token");
    ensure!(!ids.is_empty(), "an empty row has nothing to reconstruct");
    Ok(ids
        .chunks(len)
        .map(|chunk| {
            let mut window = chunk.to_vec();
            window.resize(len, pad);
            window
        })
        .collect())
}

/// Reconstruct windows of exactly `L` in-vocabulary tokens through `codec`:
/// encode, reconstruct from every level, decode, argmax.
pub fn reconstruct_windows<B: Backend, C: ConceptCodec<B>>(
    codec: &C,
    rows: &[Vec<u16>],
    device: &B::Device,
) -> Result<Vec<Vec<i64>>> {
    let len = codec.schedule().seq_len();
    ensure!(
        !rows.is_empty()
            && rows.iter().all(|row| row.len() == len
                && row.iter().all(|&id| usize::from(id) < codec.vocab_size())),
        "each target needs {len} in-vocabulary token IDs"
    );
    let mut decoded = Vec::with_capacity(rows.len());
    for batch in rows.chunks(WINDOWS_PER_BATCH) {
        let flat: Vec<i64> = batch.iter().flatten().map(|&id| i64::from(id)).collect();
        let tokens =
            Tensor::<B, 1, Int>::from_ints(flat.as_slice(), device).reshape([batch.len(), len]);
        let codes = codec.encode(tokens)?;
        let logits = codec.decode_logits(codec.reconstruct(&codes.codes, batch.len())?)?;
        let ids: Vec<i64> = logits.argmax(2).into_data().iter::<i64>().collect();
        ensure!(
            ids.len() == batch.len() * len,
            "the codec decoded {} token IDs for {} windows of {len}",
            ids.len(),
            batch.len()
        );
        decoded.extend(ids.chunks_exact(len).map(<[i64]>::to_vec));
    }
    Ok(decoded)
}

/// Reconstruct rows of any positive length: each row is cut into windows
/// ([`windows`], last one padded with `pad`), every window goes through
/// [`reconstruct_windows`], and each row comes back at its own length.
pub fn reconstruct_rows<B: Backend, C: ConceptCodec<B>>(
    codec: &C,
    rows: &[Vec<u16>],
    pad: u16,
    device: &B::Device,
) -> Result<Vec<Vec<i64>>> {
    let len = codec.schedule().seq_len();
    ensure!(
        usize::from(pad) < codec.vocab_size(),
        "pad ID {pad} is outside the codec vocabulary of {}",
        codec.vocab_size()
    );
    ensure!(!rows.is_empty(), "there are no rows to reconstruct");
    let mut flat = Vec::new();
    let mut counts = Vec::with_capacity(rows.len());
    for row in rows {
        let cut = windows(row, len, pad)?;
        counts.push(cut.len());
        flat.extend(cut);
    }
    let mut decoded = reconstruct_windows(codec, &flat, device)?.into_iter();
    let mut out = Vec::with_capacity(rows.len());
    for (row, count) in rows.iter().zip(counts) {
        let mut ids: Vec<i64> = decoded.by_ref().take(count).flatten().collect();
        ensure!(
            ids.len() == count * len,
            "a row of {} tokens came back with {} of its {count} windows' IDs",
            row.len(),
            ids.len()
        );
        ids.truncate(row.len());
        out.push(ids);
    }
    Ok(out)
}

// ------------------------------------------------------------ certificates --

type CertBackend = burn::backend::NdArray<f32>;

fn stitch_cert(
    name: &'static str,
    theorem: &'static str,
    residual: f64,
) -> crate::verify::Certificate {
    crate::verify::Certificate {
        group: "ncm",
        name,
        theorem,
        residual,
        tolerance: 0.0,
    }
}

/// Positions where two ID rows differ, a length mismatch counting as a
/// difference at every missing position.
fn mismatches(got: &[Vec<i64>], want: &[Vec<i64>]) -> usize {
    let rows = got.len().abs_diff(want.len());
    let cells: usize = got
        .iter()
        .zip(want)
        .map(|(a, b)| a.iter().zip(b).filter(|(x, y)| x != y).count() + a.len().abs_diff(b.len()))
        .sum();
    rows + cells
}

fn widen(rows: &[Vec<u16>]) -> Vec<Vec<i64>> {
    rows.iter()
        .map(|row| row.iter().map(|&id| i64::from(id)).collect())
        .collect()
}

/// Deterministic token rows: row `r` has `lengths[r]` IDs below `vocab`.
fn rows_of(lengths: &[usize], vocab: u16, salt: u64) -> Vec<Vec<u16>> {
    use rand::{Rng as _, SeedableRng as _};
    let mut rng = rand_chacha::ChaCha12Rng::seed_from_u64(0x5717_c4ed ^ salt);
    lengths
        .iter()
        .map(|&n| (0..n).map(|_| rng.random_range(0..vocab)).collect())
        .collect()
}

fn partition_residual() -> Result<f64> {
    const PAD: u16 = 7;
    let mut violations = 0usize;
    for len in [1usize, 5, 12] {
        for n in 1..=3 * len + 2 {
            let ids: Vec<u16> = (0..n)
                .map(|i| u16::try_from(i % 251).unwrap_or(0) + 1000)
                .collect();
            let cut = windows(&ids, len, PAD)?;
            let joined: Vec<u16> = cut.iter().flatten().copied().collect();
            violations += usize::from(cut.len() != n.div_ceil(len));
            violations += cut.iter().filter(|w| w.len() != len).count();
            violations += usize::from(joined.get(..n) != Some(ids.as_slice()));
            violations += joined.iter().skip(n).filter(|&&id| id != PAD).count();
        }
    }
    violations += usize::from(windows(&[], 4, PAD).is_ok());
    violations += usize::from(windows(&[1], 0, PAD).is_ok());
    Ok(violations as f64)
}

/// A non-lexical micro codec whose reconstruction is genuinely lossy.
fn lossy_codec() -> Result<(NcmTokenizer<CertBackend>, usize)> {
    let device = Default::default();
    let (model, _) = micro_tokenizer::<CertBackend>(23, 3, &device)?;
    let len = model.config().seq_len();
    Ok((model, len))
}

fn fixed_window_residual() -> Result<f64> {
    let device = Default::default();
    let (codec, len) = lossy_codec()?;
    // More rows than one batch, so the batch boundary is crossed too.
    let rows = rows_of(&[len; 2 * WINDOWS_PER_BATCH + 3], 259, 1);
    let fixed = reconstruct_windows(&codec, &rows, &device)?;
    let stitched = reconstruct_rows(&codec, &rows, 258, &device)?;
    Ok(mismatches(&stitched, &fixed) as f64)
}

fn window_alone_residual() -> Result<f64> {
    let device = Default::default();
    let (codec, len) = lossy_codec()?;
    let pad = 258;
    let lengths = [1, len - 1, len + 1, 2 * len + 3, 3 * len, 5 * len + 7];
    let rows = rows_of(&lengths, 259, 2);
    let stitched = reconstruct_rows(&codec, &rows, pad, &device)?;
    let mut alone = Vec::with_capacity(rows.len());
    for row in &rows {
        let mut ids = Vec::with_capacity(row.len());
        for window in windows(row, len, pad)? {
            ids.extend(reconstruct_windows(&codec, &[window], &device)?.concat());
        }
        ids.truncate(row.len());
        alone.push(ids);
    }
    Ok(mismatches(&stitched, &alone) as f64)
}

fn lexical_stitch_residual() -> Result<f64> {
    let device = Default::default();
    let config = NcmTokenizerConfig {
        vocab: 12,
        codebook_size: 12,
        encoder_blocks: 0,
        ..micro_config()?
    };
    let source = NcmTokenizer::<CertBackend>::new(&config, &device)?.randomize_lifts(0.2, &device);
    crate::tensor_ext::force_initialization(&source);
    let codec = source.into_lexical(SpecialTokens {
        bos: 0,
        eos: 1,
        pad: 2,
    })?;
    let len = config.seq_len();
    let lengths: Vec<usize> = (1..=3 * len + 1).collect();
    let rows = rows_of(&lengths, 12, 3);
    let stitched = reconstruct_rows(&codec, &rows, 2, &device)?;
    Ok(mismatches(&stitched, &widen(&rows)) as f64)
}

/// The stitching certificates, in the `ncm` group.
pub fn certificate_checks() -> Result<Vec<crate::verify::Certificate>> {
    Ok(vec![
        stitch_cert(
            "stitch_windows_partition_every_length",
            "For window lengths 1, 5, 12 and every row length n up to 3L+2, stitching cuts \
             ceil(n/L) windows of exactly L tokens whose concatenation, cut to n, is the row and \
             whose tail is all PAD; an empty row and a zero-length window are refused.",
            partition_residual()?,
        ),
        stitch_cert(
            "stitched_rows_of_length_l_are_the_fixed_window_path",
            "On a lossy (non-lexical) codec, stitched reconstruction of rows of exactly L tokens, \
             across a batch boundary, equals the fixed-window reconstruct path ID for ID.",
            fixed_window_residual()?,
        ),
        stitch_cert(
            "stitched_window_equals_the_window_alone",
            "On a lossy codec, every window of a stitched row (lengths 1, L-1, L+1, 2L+3, 3L, \
             5L+7) reconstructs to exactly what that window gives when reconstructed alone.",
            window_alone_residual()?,
        ),
        stitch_cert(
            "stitched_lexical_codec_round_trips_every_length",
            "With a lexical codec (finest code = token ID), stitched reconstruction returns every \
             row of every length 1..=3L+1 unchanged.",
            lexical_stitch_residual()?,
        ),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_stitch_certificates_hold() -> Result<()> {
        let certificates = certificate_checks()?;
        assert_eq!(certificates.len(), 4);
        for cert in certificates {
            assert!(
                cert.passed(),
                "{}: residual {} > tolerance {}",
                cert.name,
                cert.residual,
                cert.tolerance
            );
        }
        Ok(())
    }

    #[test]
    fn test_windows_pad_only_the_last_window() -> Result<()> {
        assert_eq!(
            windows(&[1, 2, 3, 4, 5], 2, 9)?,
            vec![vec![1, 2], vec![3, 4], vec![5, 9]]
        );
        assert_eq!(windows(&[1, 2], 2, 9)?, vec![vec![1, 2]]);
        assert_eq!(windows(&[1], 3, 9)?, vec![vec![1, 9, 9]]);
        Ok(())
    }

    #[test]
    fn test_the_lossy_codec_is_not_trivially_exact() -> Result<()> {
        // The certificates on the lossy codec would be vacuous if it
        // reconstructed every token anyway.
        let device = Default::default();
        let (codec, len) = lossy_codec()?;
        let rows = rows_of(&[len; 8], 259, 4);
        let decoded = reconstruct_windows(&codec, &rows, &device)?;
        assert!(mismatches(&decoded, &widen(&rows)) > 0);
        Ok(())
    }

    #[test]
    fn test_reconstruct_rows_refuses_bad_input() -> Result<()> {
        let device = Default::default();
        let (codec, len) = lossy_codec()?;
        assert!(reconstruct_rows(&codec, &[], 258, &device).is_err());
        assert!(reconstruct_rows(&codec, &[vec![]], 258, &device).is_err());
        assert!(reconstruct_rows(&codec, &[vec![1; len]], 259, &device).is_err());
        assert!(reconstruct_rows(&codec, &[vec![300; len + 1]], 258, &device).is_err());
        assert!(reconstruct_windows(&codec, &[vec![1; len + 1]], &device).is_err());
        Ok(())
    }
}
