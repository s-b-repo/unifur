use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

fn temp_dir(label: &str) -> Result<std::path::PathBuf> {
    let dir = std::env::temp_dir().join(format!(
        "nina-science-{label}-{}-{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::SeqCst)
    ));
    if dir.try_exists()? {
        std::fs::remove_dir_all(&dir)?;
    }
    std::fs::create_dir_all(&dir)?;
    Ok(dir)
}

fn case(id: &str, question: &str, options: &[&str], correct: usize) -> ScienceCase {
    ScienceCase {
        id: id.to_owned(),
        question: question.to_owned(),
        options: options.iter().map(|s| (*s).to_owned()).collect(),
        correct,
        source: Some("fixture".to_owned()),
        domain: None,
    }
}

const SCORER: &str = "1111111111111111111111111111111111111111111111111111111111111111";
const CASES_SHA: &str = "2222222222222222222222222222222222222222222222222222222222222222";

fn options(layouts: LayoutSet, variants: &[Variant], context: usize) -> PrepareOptions {
    PrepareOptions {
        context,
        layouts,
        variants: variants.to_vec(),
        log_probs: false,
        threads: 12,
        cases_sha256: CASES_SHA.to_owned(),
        scorer_sha256: SCORER.to_owned(),
        readout_sha256: None,
        checkpoint_sha256: None,
        config_sha256: None,
    }
}

fn number(value: f64) -> Result<serde_json::Number> {
    serde_json::Number::from_f64(value).context("fixture value is not finite")
}

/// Prepare a plan and fill every row from `model(case, variant, order)`.
fn scored(
    cases: Vec<ScienceCase>,
    prepare_with: &PrepareOptions,
    model: impl Fn(&ScienceCase, Variant, &[usize]) -> Vec<f64>,
) -> Result<ScoredSplit> {
    let (plan, _) = prepare(cases, prepare_with)?;
    let logits = plan
        .rows
        .iter()
        .map(|row| {
            let case = plan
                .cases
                .iter()
                .find(|c| c.id == row.case)
                .context("row names an unknown case")?;
            model(case, row.variant, &row.order)
                .into_iter()
                .map(number)
                .collect::<Result<Vec<_>>>()
        })
        .collect::<Result<Vec<_>>>()?;
    join_plan(
        &plan,
        &logits,
        Provenance {
            provider: "fixture".to_owned(),
            ..Provenance::default()
        },
    )
}

/// Deterministic pseudo-random stream for fixtures.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }
}

fn synthetic_cases(count: usize, seed: u64) -> Vec<ScienceCase> {
    let mut rng = Lcg(seed);
    (0..count)
        .map(|i| {
            let words: Vec<String> = (0..4)
                .map(|_| {
                    let a = char::from(b'a' + u8::try_from(rng.next() % 26).unwrap_or(0));
                    let b = char::from(b'a' + u8::try_from(rng.next() % 26).unwrap_or(0));
                    format!("{a}{b} option {i}")
                })
                .collect();
            let refs: Vec<&str> = words.iter().map(String::as_str).collect();
            let gold = usize::try_from(rng.next() % 4).unwrap_or(0);
            case(
                &format!("s{seed}-{i}"),
                &format!("Synthetic question {seed} {i}?"),
                &refs,
                gold,
            )
        })
        .collect()
}

/// A model with only a per-letter preference, blind to content.
const BIAS: [f64; 4] = [3.0, 1.0, 0.5, 2.5];

fn bias_only(_: &ScienceCase, _: Variant, order: &[usize]) -> Vec<f64> {
    BIAS.iter().take(order.len()).copied().collect()
}

fn content_model(case: &ScienceCase, variant: Variant, order: &[usize]) -> Vec<f64> {
    order
        .iter()
        .zip(BIAS)
        .map(|(&option, bias)| {
            bias + if variant == Variant::Real && option == case.correct {
                3.0
            } else {
                0.0
            }
        })
        .collect()
}

#[test]
fn prompts_match_arc_readout_byte_for_byte() -> Result<()> {
    // Expected strings were produced by `arc_readout.make_prompt`.
    let long_question = format!(
        "{}Which statement best explains these observations?",
        "A student mixes baking soda and vinegar in a sealed plastic bag and observes that the bag inflates and feels cold to the touch. ".repeat(2)
    );
    let opts = [
        "A gas is produced and the reaction absorbs energy",
        "A solid forms and the reaction releases energy",
        "The bag melts because heat is produced",
        "Nothing happens chemically",
    ];
    let (prompt, intact) = render_prompt(&long_question, &opts, 256)?;
    assert!(!intact);
    assert_eq!(prompt, "Question:\nA student mixes baking soda a  explains these observations?\nA. A gas is produced and the reaction absorbs energy\nB. A solid forms and the reaction releases energy\nC. The bag melts because heat is produced\nD. Nothing happens chemically\nAnswer:\n");
    let (prompt, intact) = render_prompt(
        "Which gas do plants absorb?",
        &["carbon dioxide", "oxygen", "nitrogen", "helium"],
        256,
    )?;
    assert!(intact);
    assert_eq!(prompt, "Question:\nWhich gas do plants absorb?\nA. carbon dioxide\nB. oxygen\nC. nitrogen\nD. helium\nAnswer:\n");
    let first = format!(
        "{} option one is very long indeed and keeps going",
        "\u{00e9}".repeat(30)
    );
    let x70 = "x".repeat(70);
    let third = "\u{00dc}n\u{00ef}c\u{00f6}d\u{00e9} ".repeat(9);
    let long_options = [first.as_str(), x70.as_str(), third.as_str(), "short"];
    let (prompt, _) = render_prompt("Pick the caf\u{00e9} option?", &long_options, 256)?;
    assert_eq!(prompt, "Question:\nPick the caf\u{00e9} option?\nA. \u{00e9}\u{00e9}\u{00e9}\u{00e9}\u{00e9}\u{00e9}\u{00e9}\u{00e9}\u{00e9}\u{00e9} eed and keeps going\nB. xxxxxxxxxxxxxxxxxxxx xxxxxxxxxxxxxxxxxxx\nC. \u{00dc}n\u{00ef}c\u{00f6}d\u{00e9} \u{00dc}n\u{00ef}c\u{00f6} c\u{00f6}d\u{00e9} \u{00dc}n\u{00ef}c\u{00f6}d\u{00e9} \nD. short\nAnswer:\n");
    let (prompt, _) = render_prompt("Pick the caf\u{00e9} option?", &long_options, 200)?;
    assert_eq!(prompt, "Question:\nPick the caf\u{00e9} option?\nA. \u{00e9}\u{00e9}\u{00e9}\u{00e9}\u{00e9}\u{00e9} d keeps going\nB. xxxxxxxxxxxxx xxxxxxxxxxxx\nC. \u{00dc}n\u{00ef}c\u{00f6}d\u{00e9}   \u{00dc}n\u{00ef}c\u{00f6}d\u{00e9} \nD. short\nAnswer:\n");
    let (prompt, _) = render_prompt(&"\u{00e9}".repeat(300), &["a", "b"], 64)?;
    assert_eq!(prompt, "Question:\n\u{00e9}\u{00e9}\u{00e9}\u{00e9}\u{00e9}\u{00e9}\u{00e9}\u{00e9} \u{00e9}\u{00e9}\u{00e9}\u{00e9}\u{00e9}\u{00e9}\u{00e9}\nA. a\nB. b\nAnswer:\n");
    // Python raises here; so does the port.
    let wide = "w".repeat(200);
    assert!(render_prompt(
        "q",
        &[wide.as_str(), wide.as_str(), wide.as_str(), wide.as_str()],
        90
    )
    .is_err());
    Ok(())
}

#[test]
fn orders_and_choices_match_arc_readout() -> Result<()> {
    let owned = |o: &[&str]| o.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>();
    // Expected values were produced by `arc_readout.orders_for`.
    let o = owned(&["carbon dioxide", "Oxygen", "nitrogen", "helium"]);
    assert_eq!(
        canonical_order("Which gas do plants absorb?", &o)?,
        [2, 1, 0, 3]
    );
    let all = layout_orders("Which gas do plants absorb?", &o, LayoutSet::AllPositions)?;
    let cyclic: Vec<Vec<usize>> = all
        .iter()
        .filter(|(_, r)| !r)
        .map(|(o, _)| o.clone())
        .collect();
    assert_eq!(
        cyclic,
        [[2, 1, 0, 3], [1, 0, 3, 2], [0, 3, 2, 1], [3, 2, 1, 0]]
    );
    assert_eq!(
        all.last().map(|(o, r)| (o.clone(), *r)),
        Some((vec![3, 0, 1, 2], true))
    );
    let o = owned(&["Mars", "jupiter", "Earth", "Venus"]);
    assert_eq!(
        canonical_order("Which planet is largest?", &o)?,
        [2, 1, 0, 3]
    );
    assert_eq!(canonical_order("x", &owned(&["b", "a"]))?, [0, 1]);
    // Casefold, not lowercase: sharp s and the micro sign.
    let o = owned(&["Stra\u{00df}e", "strasse", "STRASSE", "\u{00b5}m"]);
    assert_eq!(canonical_order("Stra\u{00df}e?", &o)?, [1, 2, 3, 0]);
    assert_eq!(
        choose(&[1.0, 2.0, 2.0, 0.5], &owned(&["b", "a", "c", "d"])),
        Some(2)
    );
    assert_eq!(choose(&[1.0, 1.0], &owned(&["Apple", "apple"])), Some(0));
    Ok(())
}

#[test]
fn position_only_model_is_exposed_by_all_position_scoring() -> Result<()> {
    let cases = synthetic_cases(200, 7);
    let split = scored(
        cases,
        &options(LayoutSet::AllPositions, &[], 256),
        bias_only,
    )?;
    let report = analyze(
        &split,
        &AnalyzeOptions {
            wrong_penalty: 1.0,
            ..AnalyzeOptions::default()
        },
    )?;
    let outer = &report["position"]["outer_pair"];
    assert_eq!(outer["canonical_outer_pick_rate"], 1.0, "{outer:#}");
    let debiased = report["accuracy"]["debiased"]["accuracy"]
        .as_f64()
        .context("debiased accuracy")?;
    assert!((0.15..=0.35).contains(&debiased), "{debiased}");
    let prior = &report["position"]["letter_prior"]["4"]["mean_centred_value_by_letter"];
    for (letter, expected) in [("A", 1.25), ("B", -0.75), ("C", -1.25), ("D", 0.75)] {
        let value = prior[letter].as_f64().context("prior value")?;
        assert!((value - expected).abs() < 1e-12, "{letter} {value}");
    }
    assert_eq!(
        report["position"]["letter_prior"]["4"]["basis"],
        "cyclic_rotations"
    );
    assert_eq!(
        report["position"]["cases_whose_winner_changes_across_layouts"],
        200
    );
    assert!(
        report["position"]["mean_rotation_variance"]
            .as_f64()
            .unwrap_or(0.0)
            > 1.0
    );
    // The prior-only comparator reproduces the canonical score exactly.
    let canonical = &report["accuracy"]["canonical"]["correct"];
    let prior_only = report["baselines"]
        .as_array()
        .into_iter()
        .flatten()
        .find(|b| b["name"] == "letter_prior_only_canonical")
        .context("prior baseline")?;
    assert_eq!(&prior_only["score"]["correct"], canonical);
    assert_eq!(prior_only["paired_vs_model_canonical"]["gains"], 0);
    assert_eq!(prior_only["paired_vs_model_canonical"]["losses"], 0);
    // A content model is untouched by debiasing and never flips.
    let split = scored(
        synthetic_cases(50, 8),
        &options(LayoutSet::AllPositions, &[], 256),
        content_model,
    )?;
    let report = analyze(&split, &AnalyzeOptions::default())?;
    assert_eq!(report["accuracy"]["canonical"]["correct"], 50);
    assert_eq!(report["accuracy"]["debiased"]["correct"], 50);
    assert_eq!(
        report["position"]["cases_whose_winner_changes_across_layouts"],
        0
    );
    Ok(())
}

#[test]
fn canonical_scores_are_identical_in_both_layout_sets() -> Result<()> {
    let cases = synthetic_cases(20, 3);
    let model = |c: &ScienceCase, _: Variant, order: &[usize]| -> Vec<f64> {
        // Content- and position-dependent values with non-trivial decimals.
        order
            .iter()
            .enumerate()
            .map(|(p, &o)| {
                0.1 * (p as f64) + 1.37 * (o as f64) + f64::from(u8::from(o == c.correct)) / 3.0
            })
            .collect()
    };
    let (plan_c, payload_c) = prepare(cases.clone(), &options(LayoutSet::Canonical, &[], 256))?;
    let (plan_a, payload_a) = prepare(cases.clone(), &options(LayoutSet::AllPositions, &[], 256))?;
    assert_eq!(payload_c.len(), 40);
    assert_eq!(payload_a.len(), 100);
    // Canonical rows are exactly rotation 0 and the reverse of the
    // all-positions plan, in the same per-case order.
    let picked: Vec<&ReadoutItem> = plan_a
        .rows
        .iter()
        .zip(&payload_a)
        .filter(|(r, _)| r.reverse || r.layout == 0)
        .map(|(_, p)| p)
        .collect();
    assert_eq!(picked, payload_c.iter().collect::<Vec<_>>());
    assert!(!serde_json::to_string(&payload_c)?.contains("log_probs"));
    let a = scored(
        cases.clone(),
        &options(LayoutSet::Canonical, &[], 256),
        model,
    )?;
    let b = scored(cases, &options(LayoutSet::AllPositions, &[], 256), model)?;
    let (sa, sb) = (score_split(&a), score_split(&b));
    for (key, score) in &sa {
        let other = sb.get(key).context("missing case")?;
        let bits = |s: &VariantScore| {
            s.canonical
                .as_ref()
                .map(|v| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>())
        };
        assert_eq!(bits(score), bits(other));
        assert_eq!(score.canonical_choice, other.canonical_choice);
        assert!(score.debiased.is_none() && other.debiased.is_some());
    }
    assert_eq!(plan_c.contract.layouts, LayoutSet::Canonical);
    assert_ne!(
        plan_c.contract.payload_sha256,
        plan_a.contract.payload_sha256
    );
    Ok(())
}

#[test]
fn conditioning_claim_needs_real_to_beat_both_controls() -> Result<()> {
    let prepare_with = options(
        LayoutSet::AllPositions,
        &[Variant::Blank, Variant::Swap],
        256,
    );
    let split = scored(synthetic_cases(60, 11), &prepare_with, content_model)?;
    let report = analyze(&split, &AnalyzeOptions::default())?;
    let conditioning = &report["conditioning"];
    assert_eq!(conditioning["claim"], true, "{conditioning:#}");
    assert_eq!(
        conditioning["controls"]["blank"]["real_beats_control"],
        true
    );
    assert_eq!(conditioning["controls"]["swap"]["real_beats_control"], true);
    assert_eq!(
        conditioning["controls"]["swap"]["swap_uses_identical_question"],
        0
    );
    // A question-blind model makes the same choice under every variant.
    let split = scored(synthetic_cases(60, 12), &prepare_with, bias_only)?;
    let report = analyze(&split, &AnalyzeOptions::default())?;
    let conditioning = &report["conditioning"];
    assert_eq!(conditioning["claim"], false);
    assert_eq!(conditioning["controls"]["blank"]["same_choice_as_real"], 60);
    assert_eq!(
        conditioning["controls"]["blank"]["paired_real_vs_control"]["mcnemar_exact_p"],
        1.0
    );
    Ok(())
}

#[test]
fn calibration_is_fitted_on_dev_and_counts_abstentions() -> Result<()> {
    // Signal strength varies per case, so confidence tracks correctness.
    let strength = |case: &ScienceCase| -> f64 {
        let digest = Sha256::digest(case.id.as_bytes());
        f64::from(digest.as_slice().first().copied().unwrap_or(0)) / 255.0 * 6.0 - 2.0
    };
    let model = |case: &ScienceCase, _: Variant, order: &[usize]| -> Vec<f64> {
        order
            .iter()
            .zip(BIAS)
            .map(|(&o, b)| {
                b + if o == case.correct {
                    strength(case)
                } else {
                    0.0
                }
            })
            .collect()
    };
    let prepare_with = options(LayoutSet::AllPositions, &[], 256);
    let dev = scored(synthetic_cases(150, 21), &prepare_with, model)?;
    let heldout = scored(synthetic_cases(150, 22), &prepare_with, model)?;
    let report = analyze(
        &heldout,
        &AnalyzeOptions {
            fit: Some(&dev),
            wrong_penalty: 1.0,
            ..AnalyzeOptions::default()
        },
    )?;
    let calibration = &report["calibration"];
    assert_eq!(calibration["fit"]["in_sample"], false, "{calibration:#}");
    assert_eq!(calibration["fit"]["basis"], "debiased");
    let temperature = calibration["fit"]["temperature"]
        .as_f64()
        .context("temperature")?;
    assert!(temperature.is_finite() && temperature > 0.0);
    let threshold = calibration["fit"]["threshold"]
        .as_f64()
        .context("threshold")?;
    assert!(threshold > 0.25 && threshold < 1.0);
    let answered = calibration["answered"].as_u64().context("answered")?;
    let abstained = calibration["abstained"].as_u64().context("abstained")?;
    assert!(answered > 0 && abstained > 0 && answered + abstained == 150);
    let selective = calibration["selective_accuracy"]["accuracy"]
        .as_f64()
        .context("selective accuracy")?;
    let overall = report["accuracy"]["debiased"]["accuracy"]
        .as_f64()
        .context("overall")?;
    assert!(selective > overall, "{selective} vs {overall}");
    let accounting = &report["accounting"]["selective"];
    assert_eq!(accounting["reconciled"], true);
    assert_eq!(accounting["abstained"], abstained);
    assert_eq!(
        calibration["risk_coverage"].as_array().map(Vec::len),
        Some(150)
    );
    // In-sample fits are flagged.
    let report = analyze(
        &heldout,
        &AnalyzeOptions {
            wrong_penalty: 1.0,
            ..AnalyzeOptions::default()
        },
    )?;
    assert_eq!(report["calibration"]["fit"]["in_sample"], true);
    assert!(report["calibration"]["warning"].is_string());
    Ok(())
}

#[test]
fn thresholds_maximise_utility_and_keep_coverage_on_ties() {
    let samples = [
        (0.9, true),
        (0.8, true),
        (0.7, false),
        (0.6, false),
        (0.5, true),
    ];
    assert_eq!(fit_threshold(&samples, 1.0), Some(0.8));
    assert_eq!(fit_threshold(&[(0.9, false), (0.4, false)], 1.0), None);
    assert_eq!(fit_threshold(&[(0.9, true), (0.4, false)], 1.0), Some(0.9));
    // Answering both ties abstention at zero: keep the coverage.
    assert_eq!(fit_threshold(&[(0.9, false), (0.4, true)], 1.0), Some(0.4));
    assert_eq!(fit_threshold(&[(0.6, true), (0.6, false)], 2.0), None);
}

#[test]
fn accounting_reconciles_render_and_readout_errors() -> Result<()> {
    let long = "q".repeat(300);
    let wide = "w".repeat(60);
    let cases = vec![
        case("ok", "Short?", &["a", "b", "c", "d"], 0),
        case(
            "unrenderable",
            &long,
            &[wide.as_str(), wide.as_str(), wide.as_str(), wide.as_str()],
            1,
        ),
        case("bad-row", "Also short?", &["a", "b", "c", "d"], 2),
    ];
    let (plan, payload) = prepare(cases, &options(LayoutSet::Canonical, &[], 100))?;
    assert_eq!(payload.len(), 4);
    assert!(plan
        .renderings
        .iter()
        .any(|r| r.case == "unrenderable" && r.error.is_some()));
    let mut logits = Vec::new();
    for row in &plan.rows {
        let width = if row.case == "bad-row" && row.reverse {
            3
        } else {
            4
        };
        logits.push(
            [4.0, 1.0, 2.0, 0.5]
                .iter()
                .take(width)
                .map(|v| number(*v))
                .collect::<Result<Vec<_>>>()?,
        );
    }
    let split = join_plan(
        &plan,
        &logits,
        Provenance {
            provider: "fixture".to_owned(),
            ..Provenance::default()
        },
    )?;
    let report = analyze(&split, &AnalyzeOptions::default())?;
    let accounting = &report["accounting"]["canonical"];
    assert_eq!(accounting["sampled"], 3, "{accounting:#}");
    assert_eq!(accounting["error"], 2);
    assert_eq!(accounting["reconciled"], true);
    assert_eq!(accounting["provider"], "fixture");
    let errors: Vec<&str> = accounting["ids"]["error"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect();
    assert_eq!(errors, ["unrenderable", "bad-row"]);
    assert_eq!(
        report["truncation"]["unrenderable"]["canonical"]["cases"],
        1
    );
    Ok(())
}

#[test]
fn truncation_is_measured_per_case() -> Result<()> {
    let long_question = "Why ".repeat(80);
    let long_gold = format!("gold {}", "g".repeat(225));
    let c = case("cut", &long_question, &["a", "b", "c", "d"], 0);
    let profile = clip_profile(&c, &c.question, 256)?;
    assert_eq!(profile.truncation, Truncation::QuestionCut);
    assert_eq!(profile.question_bytes, 320);
    assert!(profile.question_kept_bytes < 320 && profile.consumed_width <= 256);
    assert!(profile.unclipped_width > 256);
    let c = case(
        "gold",
        &long_question,
        &[long_gold.as_str(), "b", "c", "d"],
        0,
    );
    let profile = clip_profile(&c, &c.question, 256)?;
    assert_eq!(profile.truncation, Truncation::GoldOptionClipped);
    assert!(profile.option_kept_bytes.first().copied().unwrap_or(0) < long_gold.len());
    let c = case(
        "wrong",
        &long_question,
        &[long_gold.as_str(), "b", "c", "d"],
        1,
    );
    assert_eq!(
        clip_profile(&c, &c.question, 256)?.truncation,
        Truncation::OptionsClipped
    );
    let c = case("fits", "Short?", &["a", "b"], 1);
    assert_eq!(
        clip_profile(&c, &c.question, 256)?.truncation,
        Truncation::Intact
    );
    Ok(())
}

#[test]
fn paired_comparison_uses_every_sampled_id() -> Result<()> {
    let cases = synthetic_cases(30, 5);
    let split = scored(
        cases.clone(),
        &options(LayoutSet::Canonical, &[], 256),
        content_model,
    )?;
    // The incumbent is right on the first ten only and misses five IDs.
    let incumbent: BTreeMap<String, usize> = cases
        .iter()
        .enumerate()
        .filter(|(i, _)| *i < 25)
        .map(|(i, c)| {
            (
                c.id.clone(),
                if i < 10 {
                    c.correct
                } else {
                    (c.correct + 1) % 4
                },
            )
        })
        .collect();
    let report = analyze(
        &split,
        &AnalyzeOptions {
            incumbent: Some(&incumbent),
            incumbent_name: Some("fixture".to_owned()),
            ..AnalyzeOptions::default()
        },
    )?;
    let paired = &report["paired_vs_incumbent"]["canonical"];
    assert_eq!(paired["cases"], 30, "{paired:#}");
    assert_eq!(paired["gains"], 20);
    assert_eq!(paired["losses"], 0);
    assert_eq!(paired["both_correct"], 10);
    // 2 * 2^-20.
    let p = paired["mcnemar_exact_p"].as_f64().context("p")?;
    assert!((p - 2.0 / 1_048_576.0).abs() < 1e-15);
    assert_eq!(
        report["paired_vs_incumbent"]["incumbent_missing_ids"]
            .as_array()
            .map(Vec::len),
        Some(5)
    );
    let ci = paired["difference_newcombe95"].as_array().context("ci")?;
    let lo = ci.first().and_then(Value::as_f64).context("lo")?;
    assert!(lo > 0.0);
    let parsed = parse_incumbent(br#"{"predictions": [{"id": "x", "choice": 2, "correct": false}, {"id": "y", "choice": null}]}"#)?;
    assert_eq!(parsed.get("x"), Some(&2));
    assert!(!parsed.contains_key("y"));
    Ok(())
}

#[test]
fn layout_probe_files_are_scored_offline() -> Result<()> {
    let c = case(
        "p1",
        "Which gas do plants absorb?",
        &["carbon dioxide", "Oxygen", "nitrogen", "helium"],
        0,
    );
    let orders = layout_orders(&c.question, &c.options, LayoutSet::AllPositions)?;
    let rows: Vec<Value> = orders
        .iter()
        .enumerate()
        .map(|(layout, (order, reverse))| {
            json!({"case": "p1", "variant": "real", "layout": layout, "order": order,
                   "reverse": reverse, "status": "intact",
                   "logits": order.iter().zip(BIAS).map(|(&o, b)| b + if o == 0 { 3.0 } else { 0.0 }).collect::<Vec<_>>()})
        })
        .collect();
    let probe = json!({"checkpoint": "/x/student.mpk", "threads": 12, "split_sha256": CASES_SHA,
                       "variants": ["real"], "cases": [c], "rows": rows});
    let split = parse_probe(&serde_json::to_vec(&probe)?, 256, Provenance::default())?;
    let scores = score_split(&split);
    let score = scores
        .get(&("p1".to_owned(), Variant::Real))
        .context("scored")?;
    assert_eq!(score.canonical_choice, Some(0));
    assert_eq!(score.debiased_choice, Some(0));
    assert_eq!(score.distinct_winners, 1);
    // Round trip through the native probe format.
    let again = parse_probe(
        &serde_json::to_vec(&probe_json(&split))?,
        256,
        Provenance::default(),
    )?;
    assert_eq!(score_split(&again), scores);
    assert_eq!(split.provenance.threads, Some(12));
    assert_eq!(split.provenance.provider, "readout:/x/student.mpk");
    Ok(())
}

#[test]
fn prepare_refuses_to_resume_under_a_changed_contract() -> Result<()> {
    let dir = temp_dir("prepare")?;
    let cases = synthetic_cases(5, 1);
    let (plan, payload) = prepare(cases.clone(), &options(LayoutSet::Canonical, &[], 256))?;
    assert!(prepare_into(&dir, &plan, &payload)?);
    assert!(!prepare_into(&dir, &plan, &payload)?);
    let before = std::fs::read(dir.join("plan.json"))?;
    let (changed, payload2) = prepare(cases, &options(LayoutSet::AllPositions, &[], 256))?;
    let error = prepare_into(&dir, &changed, &payload2)
        .err()
        .context("a changed layout set must be refused")?;
    let message = format!("{error:#}");
    assert!(
        message.contains("layouts") && message.contains("payload_sha256"),
        "{message}"
    );
    assert_eq!(std::fs::read(dir.join("plan.json"))?, before);
    std::fs::remove_dir_all(&dir)?;
    Ok(())
}

#[test]
fn journal_refuses_changed_threads_scorer_and_protocol() -> Result<()> {
    let dir = temp_dir("journal")?;
    let path = dir.join("journal.json");
    let (plan, _) = prepare(
        synthetic_cases(3, 2),
        &options(LayoutSet::Canonical, &[], 256),
    )?;
    let runtime = RuntimePins {
        threads: 12,
        scorer_sha256: SCORER.to_owned(),
        readout_sha256: None,
        checkpoint_sha256: None,
    };
    let chunk = |start: usize, rows: usize| -> Result<JournalChunk> {
        Ok(JournalChunk {
            start,
            values: (0..rows)
                .map(|_| {
                    [1.5, 0.25, -1.0, 2.0]
                        .into_iter()
                        .map(number)
                        .collect::<Result<Vec<_>>>()
                })
                .collect::<Result<_>>()?,
        })
    };
    let progress = journal_append(&path, &plan, "plan", &runtime, chunk(0, 2)?)?;
    assert_eq!(
        (progress.completed, progress.planned, progress.appended),
        (2, 6, true)
    );
    let retry = journal_append(&path, &plan, "plan", &runtime, chunk(0, 2)?)?;
    assert!(!retry.appended);
    let evidence = std::fs::read(&path)?;
    let threads = RuntimePins {
        threads: 8,
        ..runtime.clone()
    };
    let error = journal_append(&path, &plan, "plan", &threads, chunk(2, 2)?)
        .err()
        .context("thread change must be refused")?;
    assert!(format!("{error:#}").contains("threads"), "{error:#}");
    let scorer = RuntimePins {
        scorer_sha256: "3".repeat(64),
        ..runtime.clone()
    };
    let error = journal_append(&path, &plan, "plan", &scorer, chunk(2, 2)?)
        .err()
        .context("scorer change must be refused")?;
    assert!(format!("{error:#}").contains("scorer_sha256"));
    let (other, _) = prepare(
        synthetic_cases(3, 2),
        &options(LayoutSet::AllPositions, &[], 256),
    )?;
    let error = journal_append(&path, &other, "plan", &runtime, chunk(2, 2)?)
        .err()
        .context("a different protocol must be refused")?;
    assert!(format!("{error:#}").contains("layouts"), "{error:#}");
    assert!(journal_append(&path, &plan, "other-plan", &runtime, chunk(2, 2)?).is_err());
    assert!(journal_append(&path, &plan, "plan", &runtime, chunk(3, 1)?).is_err());
    assert_eq!(
        std::fs::read(&path)?,
        evidence,
        "refusals must not touch the journal"
    );
    journal_append(&path, &plan, "plan", &runtime, chunk(2, 4)?)?;
    let journal: ScienceJournal = serde_json::from_slice(&std::fs::read(&path)?)?;
    assert_eq!(journal.values(&plan)?.len(), 6);
    assert_eq!(journal.contract.threads, 12);
    std::fs::remove_dir_all(&dir)?;
    Ok(())
}

#[test]
fn report_comparison_counts_missing_answers_as_wrong() -> Result<()> {
    let cases: Vec<ScienceCase> = (0..6)
        .map(|i| case(&format!("c{i}"), "Short?", &["a", "b", "c", "d"], i % 4))
        .collect();
    let answers = |picks: &[(usize, usize)]| -> BTreeMap<String, usize> {
        picks.iter().map(|(i, c)| (format!("c{i}"), *c)).collect()
    };
    // Challenger: right on c0..c3, missing c5. Incumbent: right on c0 and c4.
    let challenger = answers(&[(0, 0), (1, 1), (2, 2), (3, 3), (4, 3)]);
    let incumbent = answers(&[(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (5, 0)]);
    let report = compare_predictions(&cases, &challenger, &incumbent, 256);
    let paired = &report["paired"];
    assert_eq!(paired["both_correct"], 1, "{report:#}");
    assert_eq!(paired["gains"], 3);
    assert_eq!(paired["losses"], 1);
    assert_eq!(paired["neither"], 1);
    // 2 * (C(4,0) + C(4,1)) / 2^4.
    let p = paired["mcnemar_exact_p"].as_f64().context("p")?;
    assert!((p - 0.625).abs() < 1e-12, "{p}");
    assert_eq!(report["challenger_missing_ids"], json!(["c5"]));
    assert_eq!(report["by_truncation"]["intact"]["cases"], 6);
    Ok(())
}
