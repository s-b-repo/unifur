//! Token framing and response metrics for ordered instruction records.

use anyhow::{ensure, Context as _, Result};
use serde::{Deserialize, Serialize};

/// The special token IDs recorded in a Nina pack and lexical codec.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpecialTokens {
    pub bos: u16,
    pub eos: u16,
    pub pad: u16,
}

impl SpecialTokens {
    pub fn validate(self, vocab: usize) -> Result<()> {
        ensure!(
            self.bos != self.eos && self.bos != self.pad && self.eos != self.pad,
            "BOS, EOS and PAD must use distinct IDs"
        );
        ensure!(
            vocab > 3
                && [self.bos, self.eos, self.pad]
                    .iter()
                    .all(|&id| usize::from(id) < vocab),
            "BOS, EOS and PAD must be in a vocabulary with content tokens"
        );
        Ok(())
    }
}

/// The plain-question framing used by Nina's BPE instruction pack.
pub fn frame_question(question: &str) -> String {
    format!("Question:\n{question}\nAnswer:\n")
}

/// Score generated tokens up to their first EOS. Reference padding is ignored.
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize)]
pub struct ResponseScores {
    pub cases: usize,
    pub exact_through_eos: usize,
    pub eos_at_reference_position: usize,
    pub invalid_special: usize,
    pub terminated: usize,
    pub content_tokens_correct: usize,
    pub content_tokens_expected: usize,
}

impl ResponseScores {
    pub fn observe(
        &mut self,
        output: &[u32],
        reference: &[u16],
        special: SpecialTokens,
    ) -> Result<f32> {
        let expected = reference
            .iter()
            .position(|&token| token == special.eos)
            .context("reference response has no EOS")?;
        ensure!(
            reference[..expected]
                .iter()
                .all(|&id| id != special.bos && id != special.pad)
                && reference[expected + 1..]
                    .iter()
                    .all(|&id| id == special.pad),
            "reference response needs content, one EOS, and right padding"
        );
        let stop = output
            .iter()
            .position(|&token| token == u32::from(special.eos));
        let visible = &output[..stop.unwrap_or(output.len())];
        let invalid = visible
            .iter()
            .any(|&token| token == u32::from(special.bos) || token == u32::from(special.pad));
        let correct = visible
            .iter()
            .zip(&reference[..expected])
            .filter(|&(actual, target)| *actual == u32::from(*target))
            .count();
        let eos = stop == Some(expected);
        let exact = eos && correct == expected && !invalid;
        self.cases += 1;
        self.exact_through_eos += usize::from(exact);
        self.eos_at_reference_position += usize::from(eos);
        self.invalid_special += usize::from(invalid);
        self.terminated += usize::from(stop.is_some());
        self.content_tokens_correct += correct;
        self.content_tokens_expected += expected;
        let content = if expected == 0 {
            0.0
        } else {
            correct as f32 / expected as f32
        };
        Ok(if invalid {
            0.0
        } else {
            0.5 * content + 0.25 * f32::from(u8::from(eos)) + 0.25 * f32::from(u8::from(exact))
        })
    }
}

/// Whether a lexical window must contain EOS or may continue into another window.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LexicalStop {
    /// Preserve the fixed-answer decoder's forced final EOS.
    Forced,
    /// Emit EOS only when it beats content; a full content window continues.
    Natural,
}

/// Greedy lexical decoding chooses content, then one EOS and right padding.
/// If EOS loses at every position, use its highest margin over content.
pub(super) fn lexical_row(
    logits: &[f32],
    vocab: usize,
    special: SpecialTokens,
) -> Result<Vec<u32>> {
    lexical_row_with_stop(logits, vocab, special, LexicalStop::Forced)
}

/// Decode one lexical window without inventing an end marker in continuation mode.
pub(super) fn lexical_row_with_stop(
    logits: &[f32],
    vocab: usize,
    special: SpecialTokens,
    stopping: LexicalStop,
) -> Result<Vec<u32>> {
    special.validate(vocab)?;
    ensure!(
        !logits.is_empty() && logits.len().is_multiple_of(vocab),
        "invalid lexical logit shape"
    );
    let mut first_stop = None;
    let mut best_stop = (0, f32::NEG_INFINITY);
    let mut tokens = Vec::with_capacity(logits.len() / vocab);
    for (pos, row) in logits.chunks_exact(vocab).enumerate() {
        let mut best = (0, f32::NEG_INFINITY);
        for (id, &logit) in row.iter().enumerate() {
            ensure!(
                logit.is_finite(),
                "nonfinite lexical logit at position {pos}, token {id}"
            );
            if id != usize::from(special.bos)
                && id != usize::from(special.eos)
                && id != usize::from(special.pad)
                && logit > best.1
            {
                best = (id, logit);
            }
        }
        let margin = row[usize::from(special.eos)] - best.1;
        if first_stop.is_none() && margin >= 0.0 {
            first_stop = Some(pos);
        }
        if margin > best_stop.1 {
            best_stop = (pos, margin);
        }
        tokens.push(u32::try_from(best.0)?);
    }
    let end = first_stop.or_else(|| (stopping == LexicalStop::Forced).then_some(best_stop.0));
    if let Some(end) = end {
        tokens[end] = u32::from(special.eos);
        tokens[end + 1..].fill(u32::from(special.pad));
    }
    Ok(tokens)
}

/// Per-position weights with one unit of mass per answer. The total padding
/// mass is at most `pad_budget` times the content and EOS mass.
pub(super) fn balance_answer(weights: &mut [f32], pad_budget: f32) {
    let active = weights.iter().filter(|&&weight| weight == 1.0).count();
    let pads = weights.len() - active;
    if active == 0 {
        weights.fill(0.0);
        return;
    }
    let pad_mass = if pads == 0 { 0.0 } else { pad_budget };
    let content_weight = 1.0 / ((1.0 + pad_mass) * active as f32);
    let pad_weight = if pads == 0 {
        0.0
    } else {
        pad_mass / ((1.0 + pad_mass) * pads as f32)
    };
    for weight in weights {
        *weight = if *weight == 1.0 {
            content_weight
        } else {
            pad_weight
        };
    }
}

pub(crate) fn certificates() -> Result<Vec<crate::verify::Certificate>> {
    let budget = 0.05;
    let mut weights = [0.; 128];
    weights[..2].fill(1.0);
    balance_answer(&mut weights, budget);
    let content = weights[..2].iter().sum::<f32>();
    let pad = weights[2..].iter().sum::<f32>();
    let special = SpecialTokens {
        bos: 0,
        eos: 1,
        pad: 2,
    };
    let early = lexical_row(
        &[9., 1., 8., 3., 0., 8., 6., 9., 0., 4., 0., 7., 0., 5., 0.],
        5,
        special,
    )?;
    let fallback = lexical_row(
        &[0., 1., 0., 4., 0., 0., 2., 0., 4., 0., 0., 3., 9., 4., 0.],
        5,
        special,
    )?;
    Ok(vec![
        crate::verify::Certificate {group: "ncm", name: "answer_padding_has_bounded_loss_mass",
            theorem: "One-token answers with EOS keep unit loss mass and padding has the configured ratio to visible content.",
            residual: f64::from((content + pad - 1.0).abs().max((pad - budget * content).abs())), tolerance: 1e-6},
        crate::verify::Certificate {group: "ncm", name: "lexical_decode_frames_a_single_eos",
            theorem: "Lexical decoding picks the first winning EOS or the strongest EOS margin, and excludes BOS and PAD before it.",
            residual: f64::from(u8::from(early != [3, 1, 2] || fallback != [3, 3, 1])), tolerance: 0.0},
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn response_scores_use_first_eos_and_ignore_padding() -> Result<()> {
        let special = SpecialTokens {
            bos: 0,
            eos: 1,
            pad: 2,
        };
        let mut scores = ResponseScores::default();
        let reference = [5, 6, 1, 2];
        assert_eq!(scores.observe(&[5, 6, 1, 9], &reference, special)?, 1.0);
        assert_eq!(scores.observe(&[1, 6, 1, 2], &reference, special)?, 0.0);
        assert_eq!(scores.observe(&[5, 0, 1, 2], &reference, special)?, 0.0);
        assert_eq!(scores.observe(&[5, 6, 7, 8], &reference, special)?, 0.5);
        assert_eq!(
            scores,
            ResponseScores {
                cases: 4,
                exact_through_eos: 1,
                eos_at_reference_position: 2,
                invalid_special: 1,
                terminated: 3,
                content_tokens_correct: 5,
                content_tokens_expected: 8
            }
        );
        Ok(())
    }
}
