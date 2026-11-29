//! Quality profiles: the defaults a new run gets, recorded so that every run
//! keeps the defaults it started with.
//!
//! Before profiles, every trainer and evaluator default in this crate was a
//! hard-coded CLI value. Changing one silently changed what an old command
//! line, a resumed run or a pinned evaluation did. A profile is a named,
//! frozen table of those defaults ([`defaults`]), and a run records the
//! profile it resolved to:
//!
//! - [`QualityProfile::Legacy`] is the table every run used before
//!   profiles existed. It is frozen: the certificate
//!   `defaults::legacy_table_is_frozen` compares it with a JSON literal at
//!   tolerance 0, so a change to it fails `dblocks verify`.
//! - [`QualityProfile::Q1`] (December 2026) turns on the defaults the
//!   2026-11-28 quality inventory found evidence for. Each field's rustdoc
//!   below names that evidence.
//!
//! **Resolution rule** ([`resolve`]):
//!
//! - a new run uses `--profile` if given, otherwise [`QualityProfile::NEWEST`];
//! - a resumed run uses the profile its record names, and a record without a
//!   `quality_profile` key is a legacy run (`#[serde(default)]`), so every run
//!   written before profiles keeps its historical defaults;
//! - an explicit `--profile` that differs from the recorded one is refused;
//! - a warm start (new weights from an old checkpoint, fresh optimizer) is a
//!   new run with its own record, so it gets the newest profile.
//!
//! **Records.** A config records `quality_profile` only when it is not
//! `legacy` ([`QualityProfile::is_legacy`] as `skip_serializing_if`), so a run
//! under `--profile legacy` writes exactly the record an older build wrote
//! and an old record compares equal to a legacy one.
//!
//! An explicit flag always wins over the profile: the profile only fills the
//! values a command line leaves unset.

use anyhow::Result;
use serde::{Deserialize, Serialize};

/// The named table of defaults a run was started under.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize, clap::ValueEnum,
)]
#[serde(rename_all = "lowercase")]
pub enum QualityProfile {
    /// The defaults of every run before profiles existed. A record without a
    /// `quality_profile` key is a legacy record.
    #[default]
    Legacy,
    /// December 2026: the evidence-backed defaults of the 2026-11-28 quality
    /// inventory (see the fields of [`Defaults`]).
    Q1,
}

impl QualityProfile {
    /// What a new run gets when it names no profile.
    pub const NEWEST: Self = Self::Q1;

    /// `true` for [`QualityProfile::Legacy`]: the `skip_serializing_if` that
    /// keeps a legacy record byte-identical to a pre-profile one.
    pub fn is_legacy(&self) -> bool {
        *self == Self::Legacy
    }

    /// The spelling used on the command line and in records.
    pub fn name(self) -> &'static str {
        match self {
            Self::Legacy => "legacy",
            Self::Q1 => "q1",
        }
    }

    /// The profile a recorded config names: its `quality_profile` key, and
    /// [`QualityProfile::Legacy`] when the key is absent or `null`.
    pub fn of_record(config: &serde_json::Value) -> Result<Self> {
        match config.get("quality_profile") {
            None | Some(serde_json::Value::Null) => Ok(Self::Legacy),
            Some(value) => serde_json::from_value(value.clone()).map_err(|err| {
                anyhow::anyhow!("the record names an unknown quality_profile {value}: {err}")
            }),
        }
    }

    /// The profile of the run that wrote `model_path`: the one its training
    /// state records, legacy when the state has no key, and legacy when the
    /// checkpoint has no training state at all (only pre-profile trainers
    /// wrote such files).
    pub fn of_checkpoint(model_path: &std::path::Path) -> Result<Self> {
        match crate::checkpoint::TrainState::for_model(model_path)? {
            Some(state) => Self::of_record(&state.config),
            None => Ok(Self::Legacy),
        }
    }
}

impl std::fmt::Display for QualityProfile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// The profile a run uses. `requested` is `--profile`; `saved` is the
/// recorded profile when the run continues a recorded one (a resume), and
/// `None` for a new run.
pub fn resolve(
    requested: Option<QualityProfile>,
    saved: Option<QualityProfile>,
) -> Result<QualityProfile> {
    match (requested, saved) {
        (Some(requested), Some(saved)) => {
            anyhow::ensure!(
                requested == saved,
                "refusing to resume: the run was recorded under --profile {saved}, not {requested}; \
                 resume it without --profile or start a new run"
            );
            Ok(saved)
        }
        (None, Some(saved)) => Ok(saved),
        (Some(requested), None) => Ok(requested),
        (None, None) => Ok(QualityProfile::NEWEST),
    }
}

/// Every default a profile sets, by consumer.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Defaults {
    pub profile: QualityProfile,
    pub lm_train: LmTrainDefaults,
    pub ncm_generator: NcmGeneratorDefaults,
    pub ncm_codec: NcmCodecDefaults,
    pub ncm_reconstruct: NcmReconstructDefaults,
    pub science_eval: ScienceEvalDefaults,
    pub admission: AdmissionDefaults,
    pub low_memory_trainer: LowMemoryTrainerDefaults,
}

/// `dblocks lm train`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LmTrainDefaults {
    /// `--lr-schedule`. Q1: `wsd`. Evidence (alien set as-01, 3 paired
    /// seeds, 1,000 steps, clip 0): test NLL WSD-80% 2.141 / 2.138 / 2.165
    /// against cosine 2.376 / 2.376 / 2.397 (cosine 10.9% worse). No arm
    /// compares WSD with a constant rate; WSD's plateau is the constant rate.
    pub lr_schedule: &'static str,
    /// `--wsd-decay-start`, `--wsd-decay`, `--wsd-floor`: the as-01 arm
    /// (decay over the last 20% to 0.1x; the later start won, 800 > 700 >
    /// 600 of 1,000 steps).
    pub wsd_decay_start: f64,
    pub wsd_decay: f64,
    pub wsd_floor: f64,
    /// `--clip-norm`. Unchanged in Q1: the WSD evidence was measured with
    /// clipping off and no clip value was ever compared on this trainer.
    pub clip_norm: f32,
}

/// `dblocks ncm train` (the concept-field generator).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct NcmGeneratorDefaults {
    /// `--lr-schedule`. Q1: `wsd` (decay from 80% of the steps; a run too
    /// short for a decay after its warmup keeps `cosine`). Evidence
    /// (alien-ideas INDEX:92-94, 600 steps, 64 windows, 3 seeds): full-BPTT
    /// WSD CE 4.676 and code accuracy 6.15% against cosine 4.890 and 3.39%.
    pub lr_schedule: &'static str,
    /// `--ordered-records` when the run samples whole records
    /// (`--aligned-records` or `--aligned-windows`). Q1: on, so every packed
    /// response is trained intact once per pass and a non-finite ordered
    /// batch is an error instead of a skip (dev 68f6402). No accuracy
    /// measurement either way.
    pub ordered_records_when_aligned: bool,
    /// Refuse a codec whose training recorded no separate held-out
    /// validation corpus and no held-out evaluation (Q1: on). Evidence: the
    /// grounding pilot's codec reproduced 60/72 targets while the generator
    /// scored 0/36; generator numbers on an unqualified codec are not
    /// interpretable.
    pub require_codec_qualification: bool,
}

/// `dblocks ncm tokenizer train` (the codec).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct NcmCodecDefaults {
    /// `--recon-pad-weight` when the corpus's pack manifest names a PAD id
    /// and the command line names none (Q1: 0.05, as `ncm recipe` already
    /// does). Evidence: downweighted padding 675 against 501 of 1,334 exact,
    /// 13 against 0 of 331 at 65-256 bytes (imp.md:447-448; confounded with
    /// a larger codebook); 85.5% of the shipped codec's window positions are
    /// PAD.
    pub recon_pad_weight_from_manifest: Option<f64>,
    /// `--balance-recon-padding` with the manifest PAD weight above.
    pub balance_recon_padding: bool,
    /// `--ordered-records` when the codec samples whole records
    /// (`--aligned-records`) and has a separate `--val-corpus` (ordered
    /// traversal needs one) and no field-DRO mixture. Q1: on (dev 68f6402:
    /// every packed response is trained intact once per pass). No accuracy
    /// measurement either way.
    pub ordered_records_when_aligned: bool,
}

/// `dblocks ncm tokenizer reconstruct`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct NcmReconstructDefaults {
    /// Stitch rows that are not exactly one window long, with the codec
    /// state's PAD id, when no `--stitch-pad` is given (Q1: on). Rows of
    /// exactly L reconstruct ID-for-ID as before (certificate
    /// `stitched_rows_of_length_l_are_the_fixed_window_path`, tolerance 0);
    /// other rows were refused before. Fixture: stitched 49/41/18 of 56 per
    /// band against 0 in both long bands unstitched.
    pub stitch_long_rows: bool,
}

/// `examples/nina_science_eval.rs`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ScienceEvalDefaults {
    /// `prepare --layouts`. Q1: `all-positions`, which adds the
    /// position-debiased score beside the canonical one; canonical scores
    /// are identical in both layout sets (test
    /// `canonical_scores_are_identical_in_both_layout_sets`), so pinned
    /// canonical results (v2: 16/48, 43/122) still reproduce. Evidence:
    /// real v2 dev canonical 16/48 against debiased 10/48, outer-pair picks
    /// 42/48.
    pub layouts: &'static str,
    /// `prepare --controls` (blank and swapped-question controls). Q1: on.
    pub controls: bool,
    /// `audit-splits --fail-on-overlap`. Q1: on (R03: 115 stems / 127
    /// long-record validation rows were in training).
    pub fail_on_overlap: bool,
    /// `audit-data --fail-on-skew`. Q1: on (A01: 947/1,434 'A' targets).
    pub fail_on_skew: bool,
}

/// AntiCheat admission of text that reaches a tokenizer outside
/// `LanguageBatch::load` (AntiCheat audit gap AC-04).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct AdmissionDefaults {
    /// Text read by a trainer from raw lines (`tblock train`) or tokenized
    /// by `lm tokenize` goes through `CheatGate::patterns_only`, and
    /// dropped text is counted in the record. Q1: on.
    pub gate_text_inputs: bool,
    /// `lm train`, `ncm tokenizer train` and `ncm train` refuse a token
    /// corpus without a matching admission record
    /// (`<corpus>.admission.json`, see [`crate::admission`]). Q1: on.
    pub require_admitted_corpora: bool,
}

/// `examples/nim_distill_low_memory.rs`. This crate does not wire these
/// (the trainer has its own owner); the table is the specification the
/// trainer reads, with the inventory evidence per field.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LowMemoryTrainerDefaults {
    /// `--sampler` (Q03). Q1: `epoch-permutation` (v1 leaves ~31.9% of the
    /// base pack unseen at 202,735 draws over 177,230 rows).
    pub sampler: &'static str,
    /// `--lr-schedule` (Q02). Q1: `wsd` with the decay over the final 20%
    /// to 0.1x (as-01; see [`LmTrainDefaults::lr_schedule`]).
    pub lr_schedule: &'static str,
    pub wsd_decay_fraction: f64,
    pub wsd_floor: f64,
    /// `--heldout-bits-per-byte` (Q07). Q1: on, a tokenizer-independent unit.
    pub heldout_bits_per_byte: bool,
    /// `--heldout-rows` (Q07). Q1: `min(512, validation rows)`; legacy 32.
    pub heldout_rows: usize,
    /// `--keep-checkpoints` (Q08). `None` keeps every checkpoint. Q1 keeps
    /// at least 12 so the stable-phase tail can be averaged offline.
    pub keep_checkpoints_at_least: Option<usize>,
    /// `--run-dir` defaults to `<out>/run` (Q10). Q1: on.
    pub run_dir_under_out: bool,
    /// The finite-update check runs every step, not only with
    /// `--telemetry` (Q10). Q1: on.
    pub always_check_finite_updates: bool,
    /// `--trace-preflight` (Q11): refuse trace files with more than 40% of
    /// targets on one answer letter. Q1: on (947/1,434 'A' targets in the
    /// original science traces; a no-op for unlettered code).
    pub trace_preflight: bool,
    /// Default `--lr` of a warm start (`--init-weights`) (Q25). Q1: 0.001
    /// (v2 used 0.001: 16/48, 43/122; 0.01 continuations regressed 37 to
    /// 23/122, confounded). From-scratch runs keep 0.01.
    pub warm_start_lr: Option<f64>,
    /// `--require-full-cycles` in rotation mode (Q38). Q1: on (fresh 24-
    /// and 8-update warm starts trained only the top 24 or 8 of 29 groups).
    pub require_full_cycles: bool,
    /// Verify `--traces` against the sha256 a `manifest.json` beside it
    /// records before training (Q12; `--unverified-traces` to bypass). Q1:
    /// on (a staged FineWeb shard with the planned size had a different
    /// sha256; size checks counted it present).
    pub verify_traces_against_manifest: bool,
}

/// The defaults of `profile`.
pub fn defaults(profile: QualityProfile) -> Defaults {
    let q1 = profile == QualityProfile::Q1;
    Defaults {
        profile,
        lm_train: LmTrainDefaults {
            lr_schedule: if q1 { "wsd" } else { "constant" },
            wsd_decay_start: 0.8,
            wsd_decay: 0.2,
            wsd_floor: 0.1,
            clip_norm: 0.0,
        },
        ncm_generator: NcmGeneratorDefaults {
            lr_schedule: if q1 { "wsd" } else { "cosine" },
            ordered_records_when_aligned: q1,
            require_codec_qualification: q1,
        },
        ncm_codec: NcmCodecDefaults {
            recon_pad_weight_from_manifest: q1.then_some(0.05),
            balance_recon_padding: q1,
            ordered_records_when_aligned: q1,
        },
        ncm_reconstruct: NcmReconstructDefaults {
            stitch_long_rows: q1,
        },
        science_eval: ScienceEvalDefaults {
            layouts: if q1 { "all-positions" } else { "canonical" },
            controls: q1,
            fail_on_overlap: q1,
            fail_on_skew: q1,
        },
        admission: AdmissionDefaults {
            gate_text_inputs: q1,
            require_admitted_corpora: q1,
        },
        low_memory_trainer: LowMemoryTrainerDefaults {
            sampler: if q1 {
                "epoch-permutation"
            } else {
                "with-replacement"
            },
            lr_schedule: if q1 { "wsd" } else { "constant" },
            wsd_decay_fraction: 0.2,
            wsd_floor: 0.1,
            heldout_bits_per_byte: q1,
            heldout_rows: if q1 { 512 } else { 32 },
            keep_checkpoints_at_least: q1.then_some(12),
            run_dir_under_out: q1,
            always_check_finite_updates: q1,
            trace_preflight: q1,
            warm_start_lr: q1.then_some(0.001),
            require_full_cycles: q1,
            verify_traces_against_manifest: q1,
        },
    }
}

/// [`Defaults`] of [`QualityProfile::Legacy`] as JSON, frozen. The
/// certificate `defaults::legacy_table_is_frozen` requires
/// `serde_json::to_string(&defaults(Legacy))` to equal this byte for byte.
pub const LEGACY_TABLE_JSON: &str = concat!(
    r#"{"profile":"legacy","#,
    r#""lm_train":{"lr_schedule":"constant","wsd_decay_start":0.8,"wsd_decay":0.2,"wsd_floor":0.1,"clip_norm":0.0},"#,
    r#""ncm_generator":{"lr_schedule":"cosine","ordered_records_when_aligned":false,"require_codec_qualification":false},"#,
    r#""ncm_codec":{"recon_pad_weight_from_manifest":null,"balance_recon_padding":false,"ordered_records_when_aligned":false},"#,
    r#""ncm_reconstruct":{"stitch_long_rows":false},"#,
    r#""science_eval":{"layouts":"canonical","controls":false,"fail_on_overlap":false,"fail_on_skew":false},"#,
    r#""admission":{"gate_text_inputs":false,"require_admitted_corpora":false},"#,
    r#""low_memory_trainer":{"sampler":"with-replacement","lr_schedule":"constant","wsd_decay_fraction":0.2,"wsd_floor":0.1,"#,
    r#""heldout_bits_per_byte":false,"heldout_rows":32,"keep_checkpoints_at_least":null,"run_dir_under_out":false,"#,
    r#""always_check_finite_updates":false,"trace_preflight":false,"warm_start_lr":null,"require_full_cycles":false,"#,
    r#""verify_traces_against_manifest":false}}"#
);

/// One line for stdout: which profile a run resolved to and why.
pub fn describe(profile: QualityProfile, resumed: bool) -> String {
    let why = match (resumed, profile) {
        (true, QualityProfile::Legacy) => "recorded by the run (absent means legacy)",
        (true, _) => "recorded by the run",
        (false, p) if p == QualityProfile::NEWEST => "the newest profile, for a new run",
        (false, _) => "requested with --profile",
    };
    format!("quality profile: {profile} ({why})")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, Serialize, Deserialize, PartialEq)]
    struct Record {
        steps: usize,
        #[serde(default, skip_serializing_if = "QualityProfile::is_legacy")]
        quality_profile: QualityProfile,
    }

    #[test]
    fn legacy_table_matches_the_frozen_json() -> Result<()> {
        assert_eq!(
            serde_json::to_string(&defaults(QualityProfile::Legacy))?,
            LEGACY_TABLE_JSON
        );
        Ok(())
    }

    #[test]
    fn absent_means_legacy_and_legacy_is_not_written() -> Result<()> {
        let old: Record = serde_json::from_str(r#"{"steps":3}"#)?;
        assert_eq!(old.quality_profile, QualityProfile::Legacy);
        assert_eq!(serde_json::to_string(&old)?, r#"{"steps":3}"#);
        let new = Record {
            steps: 3,
            quality_profile: QualityProfile::Q1,
        };
        assert_eq!(
            serde_json::to_string(&new)?,
            r#"{"steps":3,"quality_profile":"q1"}"#
        );
        assert_eq!(
            QualityProfile::of_record(&serde_json::json!({"steps": 3}))?,
            QualityProfile::Legacy
        );
        assert_eq!(
            QualityProfile::of_record(&serde_json::json!({"quality_profile": "q1"}))?,
            QualityProfile::Q1
        );
        assert!(QualityProfile::of_record(&serde_json::json!({"quality_profile": "q9"})).is_err());
        Ok(())
    }

    #[test]
    fn resolution_follows_the_record() -> Result<()> {
        use QualityProfile::{Legacy, Q1};
        assert_eq!(resolve(None, None)?, QualityProfile::NEWEST);
        assert_eq!(resolve(Some(Legacy), None)?, Legacy);
        assert_eq!(resolve(None, Some(Legacy))?, Legacy);
        assert_eq!(resolve(None, Some(Q1))?, Q1);
        assert_eq!(resolve(Some(Q1), Some(Q1))?, Q1);
        assert!(resolve(Some(Q1), Some(Legacy)).is_err());
        assert!(resolve(Some(Legacy), Some(Q1)).is_err());
        Ok(())
    }

    #[test]
    fn q1_differs_from_legacy_only_where_documented() {
        let legacy = defaults(QualityProfile::Legacy);
        let q1 = defaults(QualityProfile::Q1);
        assert_eq!(q1.lm_train.clip_norm, legacy.lm_train.clip_norm);
        assert_eq!(q1.lm_train.wsd_decay_start, legacy.lm_train.wsd_decay_start);
        assert_ne!(q1.lm_train.lr_schedule, legacy.lm_train.lr_schedule);
        assert_ne!(q1.science_eval.layouts, legacy.science_eval.layouts);
        assert!(
            q1.admission.require_admitted_corpora && !legacy.admission.require_admitted_corpora
        );
    }
}
