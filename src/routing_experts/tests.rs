//! Tests of per-request expert selection.

use super::*;

type Cpu = burn_ndarray::NdArray<f32>;

fn scratch(name: &str) -> Result<PathBuf> {
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let unique = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "unifur-routing-experts-{name}-{}-{unique}",
        std::process::id()
    ));
    if dir.exists() {
        std::fs::remove_dir_all(&dir)?;
    }
    Ok(dir)
}

fn module(text: &str) -> Result<ModuleId> {
    ModuleId::parse(text)
}

/// rust, python, js_ts and web_security: a store with both boxes.
fn fixture(name: &str) -> Result<(PathBuf, ModuleServing)> {
    let dir = scratch(name)?;
    let modules = vec![
        module("coding/rust")?,
        module("coding/python")?,
        module("coding/js_ts")?,
        module("cybersecurity/web_security")?,
    ];
    write_fixture_store(&dir, &modules, 64, 3)?;
    let serving = ModuleServing::open(&dir)?;
    Ok((dir, serving))
}

#[test]
fn test_strong_signals_name_their_domain() {
    let fence = classify("```go\nx := 1\n```", &[]);
    assert_eq!(fence.domain.as_deref(), Some("coding/go"));
    assert!(fence.confidence > 0.8, "{fence:?}");
    let shebang = classify("#!/usr/bin/env python3\nprint(1)", &[]);
    assert_eq!(shebang.domain.as_deref(), Some("coding/python"));
    let hint = classify("make this faster", &["src/lib.rs".to_string()]);
    assert_eq!(hint.domain.as_deref(), Some("coding/rust"));
    let in_text = classify("refactor handlers.rb please", &[]);
    assert_eq!(in_text.domain.as_deref(), Some("coding/ruby"));
    let manifest = classify("bump the version in Cargo.toml", &[]);
    assert_eq!(manifest.domain.as_deref(), Some("coding/rust"));
    let js = classify("x", &["app/index.tsx".to_string()]);
    assert_eq!(
        js.domain.as_deref(),
        Some("coding/js_ts"),
        "contract spelling"
    );
}

#[test]
fn test_no_evidence_is_no_domain() {
    let c = classify("hello there, how are you today?", &[]);
    assert_eq!(c.domain, None);
    assert_eq!(c.confidence, 0.0);
    assert!(c.top_k.is_empty());
    // Version numbers and abbreviations are not file names.
    let c = classify("use version 3.14, e.g. the latest", &[]);
    assert_eq!(c.domain, None, "{c:?}");
}

#[test]
fn test_security_intent_outranks_the_medium() {
    let c = classify(
        "Is this vulnerable to SQL injection?\n```php\n<?php echo $_GET['q']; ?>\n```",
        &[],
    );
    assert_eq!(c.group.as_deref(), Some("cybersecurity"), "{c:?}");
    assert_eq!(c.domain.as_deref(), Some("cybersecurity/web_security"));
    // The language is still visible in the top-k.
    assert!(c.top_k.iter().any(|s| s.domain == "coding/php"), "{c:?}");
}

#[test]
fn test_ctf_setting_moves_evidence_to_the_ctf_twin() {
    let general = classify("How do I prevent XSS in our comments page?", &[]);
    assert_eq!(
        general.domain.as_deref(),
        Some("cybersecurity/web_security")
    );
    let ctf = classify(
        "CTF web challenge: how could XSS reach the admin cookie?",
        &[],
    );
    assert_eq!(
        ctf.domain.as_deref(),
        Some("cybersecurity/ctf_web"),
        "{ctf:?}"
    );
}

#[test]
fn test_classification_is_deterministic_and_bounded() -> Result<()> {
    for row in parse_labelled(LABELLED_FIXTURE)? {
        let a = classify(&row.prompt, &row.files);
        let b = classify(&row.prompt, &row.files);
        assert_eq!(a, b);
        assert!((0.0..1.0).contains(&a.confidence), "{a:?}");
        assert!(a.top_k.len() <= TOP_K);
        if let (Some(d), Some(first)) = (&a.domain, a.top_k.first()) {
            assert_eq!(d, &first.domain, "the chosen domain leads the top-k");
        }
    }
    Ok(())
}

#[test]
fn test_domain_choice_parses_both_spellings() -> Result<()> {
    assert_eq!(DomainChoice::parse("auto")?, DomainChoice::Auto);
    assert_eq!(DomainChoice::parse("")?, DomainChoice::Auto);
    assert_eq!(
        DomainChoice::parse("coding/js_ts")?,
        DomainChoice::parse("coding/jsts")?
    );
    assert_eq!(
        DomainChoice::parse("coding/rust,cybersecurity/web_security,coding/rust")?,
        DomainChoice::Explicit(vec![
            module("coding/rust")?,
            module("cybersecurity/web_security")?
        ])
    );
    assert!(DomainChoice::parse("coding/cobol").is_err());
    assert!(DomainChoice::parse("field/base-only").is_err());
    Ok(())
}

#[test]
fn test_the_labelled_fixture_covers_every_domain() -> Result<()> {
    let rows = parse_labelled(LABELLED_FIXTURE)?;
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for row in &rows {
        *counts.entry(row.domain.clone()).or_insert(0) += 1;
        assert!(matches!(row.difficulty.as_str(), "clear" | "hard"));
    }
    assert_eq!(counts.len(), 41, "all 41 contract domains");
    assert!(counts.values().all(|n| *n == 5), "{counts:?}");
    assert!(parse_labelled(
        "{\"domain\":\"coding/cobol\",\"difficulty\":\"clear\",\"prompt\":\"x\"}"
    )
    .is_err());
    Ok(())
}

/// The accuracy floor this classifier is held to on its own (author-written,
/// in-distribution) fixture. It guards against regressions; it is not a
/// held-out quality claim.
#[test]
fn test_fixture_accuracy_floor() -> Result<()> {
    let rows = parse_labelled(LABELLED_FIXTURE)?;
    let report = evaluate(&rows, DEFAULT_THRESHOLD);
    let table = render_eval(&report);
    assert_eq!(report.total, 205, "{table}");
    assert_eq!(
        report.correct + report.base_only + report.wrong,
        report.total
    );
    assert!(report.accuracy >= 0.80, "{table}");
    let clear = report.by_difficulty.get("clear").copied().unwrap_or([0, 0]);
    assert!(
        clear[0] * 10 >= clear[1] * 9,
        "clear prompts below 90%:\n{table}"
    );
    let missed: Vec<&str> = report
        .per_domain
        .iter()
        .filter(|row| row.correct == 0)
        .map(|row| row.domain.as_str())
        .collect();
    assert!(
        missed.is_empty(),
        "domains never routed: {missed:?}\n{table}"
    );
    Ok(())
}

#[test]
fn test_explicit_domain_wins_and_missing_experts_are_named() -> Result<()> {
    let (dir, serving) = fixture("explicit")?;
    // The prompt says Python; the explicit domain still wins.
    let selection = serving.select(
        &DomainChoice::parse("coding/rust")?,
        "```python\nprint(1)\n```",
        &[],
        DEFAULT_THRESHOLD,
    )?;
    assert_eq!(selection.mode, SelectionMode::Explicit);
    assert_eq!(selection.modules, vec![module("coding/rust")?]);
    let err = serving
        .select(
            &DomainChoice::parse("coding/go")?,
            "x",
            &[],
            DEFAULT_THRESHOLD,
        )
        .err()
        .map(|e| format!("{e:#}"))
        .unwrap_or_default(); // audit-allow: an absent Option uses its existing default value; this does not discard a Result
    assert!(err.contains("coding/go"), "{err}");
    assert!(
        err.contains("coding/rust"),
        "names what the store holds: {err}"
    );
    std::fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
fn test_auto_routes_falls_back_and_says_why() -> Result<()> {
    let (dir, serving) = fixture("auto")?;
    let routed = serving.select(
        &DomainChoice::Auto,
        "```rust\nfn main() {}\n```",
        &[],
        DEFAULT_THRESHOLD,
    )?;
    assert_eq!(routed.mode, SelectionMode::Auto);
    assert_eq!(routed.modules, vec![module("coding/rust")?]);
    let vague = serving.select(
        &DomainChoice::Auto,
        "tell me a joke",
        &[],
        DEFAULT_THRESHOLD,
    )?;
    assert_eq!(vague.mode, SelectionMode::BaseOnly);
    assert!(vague.modules.is_empty());
    assert!(
        vague.reason.contains("no domain evidence"),
        "{}",
        vague.reason
    );
    let below = serving.select(&DomainChoice::Auto, "make a query", &[], DEFAULT_THRESHOLD)?;
    assert_eq!(below.mode, SelectionMode::BaseOnly, "{below:?}");
    assert!(
        below.reason.contains("below the threshold"),
        "{}",
        below.reason
    );
    let absent = serving.select(
        &DomainChoice::Auto,
        "```go\npackage main\n```",
        &[],
        DEFAULT_THRESHOLD,
    )?;
    assert_eq!(absent.mode, SelectionMode::BaseOnly);
    assert!(
        absent.reason.contains("holds no coding/go"),
        "{}",
        absent.reason
    );
    assert!(serving
        .select(&DomainChoice::Auto, "x", &[], f64::NAN)
        .is_err());
    std::fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
fn test_minimal_composition_holds_only_the_served_experts() -> Result<()> {
    let (dir, serving) = fixture("compose")?;
    let device = Default::default();
    let selection = serving.select(
        &DomainChoice::parse("cybersecurity/web_security")?,
        "",
        &[],
        DEFAULT_THRESHOLD,
    )?;
    let (_, config) = serving.compose::<Cpu>(&selection, &device)?;
    assert_eq!(
        config.box_ids(),
        vec!["cybersecurity:web_security".to_string()]
    );
    assert!(config.disabled_boxes.is_empty());
    let pair = serving.select(
        &DomainChoice::parse("coding/js_ts,coding/rust")?,
        "",
        &[],
        DEFAULT_THRESHOLD,
    )?;
    let (_, config) = serving.compose::<Cpu>(&pair, &device)?;
    assert_eq!(config.num_boxes(), 2);
    let base = serving.select(&DomainChoice::Auto, "hello", &[], DEFAULT_THRESHOLD)?;
    let (model, config) = serving.compose::<Cpu>(&base, &device)?;
    assert_eq!(config.box_ids(), vec![format!("field:{BASE_ONLY_BOX}")]);
    let tokens =
        Tensor::<Cpu, 1, burn::tensor::Int>::from_ints([1i64, 104, 105].as_slice(), &device)
            .reshape([1, 3]);
    let logits = model.forward(tokens)?.logits;
    assert_eq!(logits.dims()[1], 3);
    std::fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
fn test_served_by_records_the_store_and_expert_digests() -> Result<()> {
    let (dir, serving) = fixture("provenance")?;
    let manifest_bytes = std::fs::read(dir.join(MANIFEST_FILE))?;
    let manifest: Manifest = serde_json::from_slice(&manifest_bytes)?;
    let selection = serving.select(
        &DomainChoice::Auto,
        "```ts\nconst x: string = 'a';\n```",
        &[],
        DEFAULT_THRESHOLD,
    )?;
    let served = serving.served_by(&selection)?;
    assert_eq!(served.schema, SERVED_SCHEMA);
    assert_eq!(served.manifest_sha256, sha256_hex(&manifest_bytes));
    assert_eq!(served.base_digest, manifest.base_digest);
    assert!(!served.base_only);
    assert_eq!(served.experts.len(), 1);
    let expert = &served.experts[0];
    assert_eq!(expert.contract_domain, "coding/js_ts");
    assert_eq!(expert.box_id, "coding:jsts");
    let recorded = manifest
        .domains
        .iter()
        .find(|d| d.contract_domain == "coding/js_ts")
        .map(|d| d.module_digest.clone());
    assert_eq!(Some(expert.module_digest.clone()), recorded);
    let json = serde_json::to_value(&served)?;
    assert_eq!(json["selection"]["mode"], "auto");
    let base = serving.served_by(&serving.select(&DomainChoice::Auto, "hi", &[], 0.5)?)?;
    assert!(base.base_only && base.experts.is_empty());
    std::fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
fn test_a_stale_or_tampered_store_is_refused() -> Result<()> {
    let (dir, _) = fixture("stale")?;
    let path = dir.join(MANIFEST_FILE);
    let mut manifest: Manifest = serde_json::from_slice(&std::fs::read(&path)?)?;
    if let Some(first) = manifest.domains.first_mut() {
        first.module_digest = "0".repeat(64);
    }
    crate::modules::write_json(&path, &manifest)?;
    let err = ModuleServing::open(&dir)
        .err()
        .map(|e| format!("{e:#}"))
        .unwrap_or_default(); // audit-allow: an absent Option uses its existing default value; this does not discard a Result
    assert!(err.contains("not the merge"), "{err}");
    std::fs::remove_dir_all(dir)?;

    // A tensor file changed under an intact index fails at compose time.
    let (dir, serving) = fixture("tampered")?;
    let file = dir.join("experts/coding/rust/layer-000.safetensors");
    let mut bytes = std::fs::read(&file)?;
    if let Some(last) = bytes.last_mut() {
        *last ^= 1;
    }
    std::fs::write(&file, bytes)?;
    let selection = serving.select(
        &DomainChoice::parse("coding/rust")?,
        "",
        &[],
        DEFAULT_THRESHOLD,
    )?;
    let device = Default::default();
    assert!(serving.compose::<Cpu>(&selection, &device).is_err());
    std::fs::remove_dir_all(dir)?;
    Ok(())
}

#[test]
fn test_routing_certificates_hold() -> Result<()> {
    let certificates = certificate_checks()?;
    assert_eq!(certificates.len(), 2);
    for c in certificates {
        assert!(
            c.residual <= c.tolerance,
            "{}: residual {}",
            c.name,
            c.residual
        );
    }
    Ok(())
}

#[test]
fn test_deps_module_box_compose_and_source_disjoint_three_box_routing() -> Result<()> {
    use crate::modules::{all_specialist_modules, deps_modules};

    assert_eq!(deps_modules().len(), 23);
    assert_eq!(all_specialist_modules().len(), 64);
    assert_eq!(ModuleId::parse("deps/rust")?.box_id(), "deps:rust");
    assert_eq!(
        ModuleId::parse("deps/jsts")?.contract_domain(),
        "deps/js_ts"
    );

    // Source-disjoint held-out probes covering coding/*, deps/*, cybersecurity/*,
    // cross-domain disambiguation, and abstention (None).
    let cases: &[(&str, &[&str], Option<&str>)] = &[
        (
            "Fix the borrow checker lifetime error in parse_header.",
            &[],
            Some("coding/rust"),
        ),
        (
            "Resolve a conflicting transitive feature flag in Cargo.lock.",
            &["Cargo.lock"],
            Some("deps/rust"),
        ),
        (
            "Audit Cargo.lock for a known CVE and supply chain vulnerability.",
            &["Cargo.lock"],
            Some("cybersecurity/vulnerability_triage"),
        ),
        (
            "Pin exact wheels with uv lock and poetry add for offline CI.",
            &["pyproject.toml"],
            Some("deps/python"),
        ),
        (
            "Write a generator yielding lines lazily in Python.",
            &["stream.py"],
            Some("coding/python"),
        ),
        (
            "Explain peer dependency conflicts after pnpm add in a monorepo.",
            &["pnpm-lock.yaml"],
            Some("deps/js_ts"),
        ),
        (
            "Run go mod tidy and verify checksums in go.sum.",
            &["go.mod"],
            Some("deps/go"),
        ),
        (
            "Update maven dependency version in pom.xml.",
            &["pom.xml"],
            Some("deps/java"),
        ),
        (
            "Configure gradle dependencies in build.gradle.kts.",
            &["build.gradle.kts"],
            Some("deps/kotlin"),
        ),
        (
            "Add a NuGet package reference inside my app.csproj.",
            &["app.csproj"],
            Some("deps/csharp"),
        ),
        (
            "Freeze gems with bundler in Gemfile.lock.",
            &["Gemfile.lock"],
            Some("deps/ruby"),
        ),
        (
            "Require a package in composer.json from packagist.",
            &["composer.json"],
            Some("deps/php"),
        ),
        (
            "Pin a SwiftPM package in Package.resolved.",
            &["Package.resolved"],
            Some("deps/swift"),
        ),
        (
            "Resolve pubspec.yaml conflicts using pub get.",
            &["pubspec.yaml"],
            Some("deps/dart"),
        ),
        (
            "Add a library via coursier in build.sbt.",
            &["build.sbt"],
            Some("deps/scala"),
        ),
        (
            "Select a resolver in stack.yaml from hackage.",
            &["stack.yaml"],
            Some("deps/haskell"),
        ),
        (
            "Install cmake dependencies using vcpkg.json and conan.",
            &["vcpkg.json"],
            Some("deps/cpp"),
        ),
        (
            "Update forge install remappings in foundry.toml.",
            &["foundry.toml"],
            Some("deps/solidity"),
        ),
        (
            "Install a Lua module via luarocks.",
            &["app-1.0.rockspec"],
            Some("deps/lua"),
        ),
        (
            "Restore package versions from renv.lock on CRAN.",
            &["renv.lock"],
            Some("deps/r"),
        ),
        (
            "Check SQL injection in a PHP login handler.",
            &["login.php"],
            Some("cybersecurity/web_security"),
        ),
        ("What time is dinner tonight?", &[], None),
    ];

    let mut exact = 0usize;
    for (prompt, files, expected) in cases {
        let fvec: Vec<String> = files.iter().map(|s| (*s).to_string()).collect();
        let got = classify_with_deps(prompt, &fvec);
        if got.domain.as_deref() == *expected {
            exact += 1;
        }
    }
    assert!(
        exact >= 20,
        "three-box source-disjoint routing regressed: {exact}/{}",
        cases.len()
    );

    // End-to-end store composition with a deps/rust expert auto-routes Cargo.lock.
    let dir = scratch("deps-store")?;
    let modules = vec![
        module("coding/rust")?,
        module("deps/rust")?,
        module("cybersecurity/vulnerability_triage")?,
    ];
    write_fixture_store(&dir, &modules, 64, 11)?;
    let serving = ModuleServing::open(&dir)?;
    let sel = serving.select(
        &DomainChoice::Auto,
        "update crates.io version pin in Cargo.lock",
        &["Cargo.lock".to_string()],
        DEFAULT_THRESHOLD,
    )?;
    assert_eq!(sel.mode, SelectionMode::Auto);
    assert_eq!(sel.modules, vec![module("deps/rust")?]);
    let device = Default::default();
    let (_model, cfg) = serving.compose::<Cpu>(&sel, &device)?;
    assert_eq!(cfg.deps_boxes, vec!["rust".to_string()]);
    std::fs::remove_dir_all(dir)?;
    Ok(())
}
