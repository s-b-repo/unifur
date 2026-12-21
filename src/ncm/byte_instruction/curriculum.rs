//! Oracle-labelled reasoning data with held-out chain depth and numeric ranges.

use super::pack::{Instruction, PackArgs, PairMembership};
use anyhow::{ensure, Context as _, Result};
use clap::Args;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::PathBuf;

#[derive(Debug, Clone, Args)]
pub struct CurriculumArgs {
    #[arg(long)]
    pub out: PathBuf,
    #[arg(long, default_value_t = 64)]
    pub train_puzzles: usize,
    #[arg(long, default_value_t = 16)]
    pub validation_puzzles: usize,
    #[arg(long, default_value_t = 16)]
    pub test_puzzles: usize,
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    #[arg(long, default_value_t = 1024)]
    pub prompt_bytes: usize,
    #[arg(long, default_value_t = 64)]
    pub response_bytes: usize,
    /// Training and validation chains have 1..=train_hops edges; test chains
    /// are longer, train_hops+1..=test_hops.
    #[arg(long, default_value_t = 3)]
    pub train_hops: usize,
    #[arg(long, default_value_t = 5)]
    pub test_hops: usize,
    #[arg(long, default_value_t = 1)]
    pub distractors: usize,
    /// Include oracle-verified Python and Rust code-execution flip/hold tasks.
    #[arg(long, default_value_t = false)]
    pub include_code: bool,
}

fn trace_chain(side: &crate::ncm::perturbation::PairSide) -> Result<Vec<String>> {
    use crate::ncm::perturbation::Premise;
    let mut frontier = VecDeque::new();
    let mut paths = BTreeMap::new();
    for premise in &side.premises {
        if let Premise::EntityKind { entity, kind } = premise {
            if entity == &side.entity && !paths.contains_key(kind) {
                paths.insert(kind.clone(), vec![premise.render()]);
                frontier.push_back(kind.clone());
            }
        }
    }
    while let Some(kind) = frontier.pop_front() {
        let path = paths.get(&kind).context("oracle path disappeared")?.clone();
        for premise in &side.premises {
            match premise {
                Premise::Property {
                    kind: k,
                    property,
                    positive,
                } if k == &kind && property == &side.property => {
                    ensure!(
                        *positive == side.answer,
                        "trace disagrees with the reachability oracle"
                    );
                    let mut trace = path;
                    trace.push(premise.render());
                    trace.push(format!(
                        "Therefore {} is {}{}.",
                        side.entity,
                        if *positive { "" } else { "not " },
                        side.property
                    ));
                    return Ok(trace);
                }
                Premise::Subkind { sub, sup } if sub == &kind && !paths.contains_key(sup) => {
                    let mut next = path.clone();
                    next.push(premise.render());
                    paths.insert(sup.clone(), next);
                    frontier.push_back(sup.clone());
                }
                _ => {}
            }
        }
    }
    anyhow::bail!("no proof path for {} / {}", side.entity, side.property)
}

fn chain_records(
    split: &str,
    count: usize,
    seed: u64,
    min_hops: usize,
    max_hops: usize,
    distractors: usize,
) -> Result<Vec<Instruction>> {
    let pairs = crate::ncm::perturbation::generate_pairs(
        count,
        seed,
        &crate::ncm::perturbation::PerturbationConfig {
            min_hops,
            max_hops,
            distractors,
        },
    )?;
    let mut records: BTreeMap<String, Instruction> = BTreeMap::new();
    for pair in pairs {
        for (perturbed, side) in [(false, &pair.original), (true, &pair.perturbed)] {
            let key = super::pack::hash(side.prompt.as_bytes());
            let member = PairMembership {
                id: format!("{split}-{}", pair.pair_id),
                perturbed,
                flip: pair.expected_behavior == crate::ncm::perturbation::ExpectedBehavior::Flip,
            };
            match records.entry(key.clone()) {
                std::collections::btree_map::Entry::Occupied(mut entry) => {
                    entry.get_mut().pairs.push(member)
                }
                std::collections::btree_map::Entry::Vacant(entry) => {
                    entry.insert(Instruction {
                        id: format!("{split}-chain-{key}"),
                        group: format!("chain-{seed}-{}", pair.puzzle_index),
                        prompt: side.prompt.clone(),
                        answer: crate::ncm::perturbation::label(side.answer).to_string(),
                        family: "chain".to_string(),
                        trace: trace_chain(side)?,
                        history: Vec::new(),
                        pairs: vec![member],
                        provenance: serde_json::Value::Null,
                    });
                }
            }
        }
    }
    Ok(records.into_values().collect())
}

/// Parse the rendered numeric problem again, independently of the generator's
/// arithmetic. These oracles label data only; inference never calls them.
pub(super) fn solve_numeric(prompt: &str) -> Result<(i64, Vec<String>)> {
    if let Some(body) = prompt.strip_prefix("Add ") {
        let (a, rest) = body
            .split_once(" and ")
            .context("addition needs two operands")?;
        let (b, spare) = rest
            .split_once(". A spare number is ")
            .context("addition needs its spare premise")?;
        let spare = spare
            .strip_suffix(". Return the sum.")
            .context("invalid addition question")?;
        let a: i64 = a.parse()?;
        let b: i64 = b.parse()?;
        let spare: i64 = spare.parse()?;
        let value = a.checked_add(b).context("addition overflows i64")?;
        Ok((
            value,
            vec![
                format!("{a} + {b} = {value}."),
                format!("The spare number {spare} is not an operand."),
            ],
        ))
    } else {
        let body = prompt
            .strip_prefix("Start at ")
            .context("unknown numeric question")?;
        let parts: Vec<_> = body.split("; ").collect();
        ensure!(parts.len() == 4, "program needs four statements");
        let a: i64 = parts[0].parse()?;
        let b: i64 = parts[1]
            .strip_prefix("add ")
            .context("program needs add")?
            .parse()?;
        let multiplier: i64 = parts[2]
            .strip_prefix("multiply by ")
            .context("program needs multiply")?
            .parse()?;
        let spare: i64 = parts[3]
            .strip_prefix("return the value. A spare number is ")
            .and_then(|text| text.strip_suffix('.'))
            .context("program needs return")?
            .parse()?;
        let sum = a.checked_add(b).context("program addition overflows i64")?;
        let value = sum
            .checked_mul(multiplier)
            .context("program multiplication overflows i64")?;
        Ok((
            value,
            vec![
                format!("After add: {a} + {b} = {sum}."),
                format!("After multiply: {sum} * {multiplier} = {value}."),
                format!("Return {value}; the spare number {spare} is unused."),
            ],
        ))
    }
}

fn numeric_records(split: &str, count: usize, seed: u64, offset: i64) -> Result<Vec<Instruction>> {
    ensure!(
        count <= 1024,
        "numeric curriculum supports at most 1024 puzzles per split, got {count}"
    );
    let mut output = Vec::new();
    for family in ["addition", "program"] {
        for index in 0..count {
            let a = offset + i64::try_from(index % 32)?;
            let b = offset + i64::try_from(index / 32)?;
            let spare = i64::try_from((u64::try_from(index)? + seed) % 997)?;
            let multiplier = 2 + i64::try_from(index % 4)?;
            let render = |b, spare| {
                if family == "addition" {
                    format!("Add {a} and {b}. A spare number is {spare}. Return the sum.")
                } else {
                    format!("Start at {a}; add {b}; multiply by {multiplier}; return the value. A spare number is {spare}.")
                }
            };
            let group = format!("{family}-{a}-{b}-{multiplier}");
            for (side, prompt) in [
                ("original", render(b, spare)),
                ("flip", render(b + 1, spare)),
                ("hold", render(b, spare + 1)),
            ] {
                let (answer, trace) = solve_numeric(&prompt)?;
                let expected = (a + b + i64::from(u8::from(side == "flip")))
                    * if family == "program" { multiplier } else { 1 };
                ensure!(
                    answer == expected,
                    "rendered {family} oracle disagrees with the generated operands"
                );
                let members = match side {
                    "original" => vec![
                        PairMembership {
                            id: format!("{split}-{family}-{index}-flip"),
                            perturbed: false,
                            flip: true,
                        },
                        PairMembership {
                            id: format!("{split}-{family}-{index}-hold"),
                            perturbed: false,
                            flip: false,
                        },
                    ],
                    "flip" => vec![PairMembership {
                        id: format!("{split}-{family}-{index}-flip"),
                        perturbed: true,
                        flip: true,
                    }],
                    _ => vec![PairMembership {
                        id: format!("{split}-{family}-{index}-hold"),
                        perturbed: true,
                        flip: false,
                    }],
                };
                output.push(Instruction {
                    id: format!("{split}-{family}-{index}-{side}"),
                    group: group.clone(),
                    prompt,
                    answer: answer.to_string(),
                    family: family.to_string(),
                    trace,
                    history: Vec::new(),
                    pairs: members,
                    provenance: serde_json::Value::Null,
                });
            }
        }
    }
    Ok(output)
}

/// Parse and execute a rendered Python or Rust `compute(x)` snippet
/// independently of the generator. Used only for oracle labelling and
/// certificates; inference never calls this function.
pub(super) fn solve_code(prompt: &str) -> Result<(i64, Vec<String>)> {
    let lines: Vec<&str> = prompt.lines().collect();
    let header = lines.first().copied().context("code snippet is empty")?;
    let (
        init_line,
        loop_line,
        body_line,
        call_line,
        spare_prefix,
        init_prefix,
        init_suffix,
        loop_prefix,
        loop_suffix,
        body_suffix,
        call_prefix,
    ) = if header == "def compute(x):" {
        ensure!(lines.len() == 7, "python snippet must have 7 lines");
        (
            lines.get(2).copied().context("missing python init")?,
            lines.get(3).copied().context("missing python loop")?,
            lines.get(4).copied().context("missing python body")?,
            lines.get(6).copied().context("missing python call")?,
            "    # tag: ",
            "    acc = ",
            "",
            "    for i in range(",
            "):",
            "",
            "# Evaluate compute(",
        )
    } else if header == "fn compute(x: i64) -> i64 {" {
        ensure!(lines.len() == 9, "rust snippet must have 9 lines");
        (
            lines.get(2).copied().context("missing rust init")?,
            lines.get(3).copied().context("missing rust loop")?,
            lines.get(4).copied().context("missing rust body")?,
            lines.get(8).copied().context("missing rust call")?,
            "    // tag: ",
            "    let mut acc = ",
            ";",
            "    for i in 0..",
            " {",
            ";",
            "// Evaluate compute(",
        )
    } else {
        anyhow::bail!("unsupported code snippet header {header:?}");
    };
    let tag_line = lines.get(1).copied().context("missing tag comment")?;
    let spare: i64 = tag_line
        .strip_prefix(spare_prefix)
        .context("missing tag prefix")?
        .parse()
        .context("invalid tag integer")?;
    let init: i64 = init_line
        .strip_prefix(init_prefix)
        .and_then(|s| s.strip_suffix(init_suffix))
        .context("invalid acc initializer")?
        .parse()
        .context("invalid init integer")?;
    let count: usize = loop_line
        .strip_prefix(loop_prefix)
        .and_then(|s| s.strip_suffix(loop_suffix))
        .context("invalid loop header")?
        .parse()
        .context("invalid loop bound")?;
    ensure!(
        (1..=16).contains(&count),
        "code loop bound out of range: {count}"
    );
    let body_trimmed = body_line
        .strip_suffix(body_suffix)
        .context("invalid loop body suffix")?;
    let (add_op, op_str) = if body_trimmed == "        acc += x + i" {
        (true, "+=")
    } else if body_trimmed == "        acc -= x + i" {
        (false, "-=")
    } else {
        anyhow::bail!("unsupported loop body {body_line:?}");
    };
    let x: i64 = call_line
        .strip_prefix(call_prefix)
        .and_then(|s| s.strip_suffix(')'))
        .context("invalid call comment")?
        .parse()
        .context("invalid call argument")?;
    let mut acc = init;
    let mut trace = vec![format!("init acc = {init} (tag {spare} is a comment)")];
    for i in 0..count {
        let i_val = i64::try_from(i)?;
        let delta = x.checked_add(i_val).context("code delta overflow")?;
        acc = if add_op {
            acc.checked_add(delta).context("code add overflow")?
        } else {
            acc.checked_sub(delta).context("code sub overflow")?
        };
        trace.push(format!("i={i}: acc {op_str} ({x} + {i}) -> {acc}"));
    }
    trace.push(format!("return {acc}"));
    Ok((acc, trace))
}

fn code_records(
    split: &str,
    count: usize,
    seed: u64,
    offset: i64,
    loop_base: usize,
) -> Result<Vec<Instruction>> {
    ensure!(
        count <= 1024,
        "code curriculum supports at most 1024 puzzles per split, got {count}"
    );
    let mut output = Vec::new();
    for index in 0..count {
        let is_python = index.is_multiple_of(2);
        let x = offset + i64::try_from(index % 16)? + 1;
        let init = offset / 2 + i64::try_from(index / 16)?;
        let n = loop_base + (index % 2);
        let spare = i64::try_from((u64::try_from(index)? + seed) % 997)?;
        let orig_add = index % 4 < 2;
        let render = |add_op: bool, tag: i64| -> String {
            let op = if add_op { "+=" } else { "-=" };
            if is_python {
                format!(
                    "def compute(x):\n    # tag: {tag}\n    acc = {init}\n    for i in range({n}):\n        acc {op} x + i\n    return acc\n# Evaluate compute({x})"
                )
            } else {
                format!(
                    "fn compute(x: i64) -> i64 {{\n    // tag: {tag}\n    let mut acc = {init};\n    for i in 0..{n} {{\n        acc {op} x + i;\n    }}\n    acc\n}}\n// Evaluate compute({x})"
                )
            }
        };
        let lang = if is_python { "py" } else { "rs" };
        let group = format!("code-{lang}-{init}-{x}-{n}");
        let orig_prompt = render(orig_add, spare);
        let flip_prompt = render(!orig_add, spare);
        let hold_prompt = render(orig_add, spare + 1);
        let (orig_ans, orig_trace) = solve_code(&orig_prompt)?;
        let (flip_ans, flip_trace) = solve_code(&flip_prompt)?;
        let (hold_ans, hold_trace) = solve_code(&hold_prompt)?;
        ensure!(
            orig_ans != flip_ans,
            "code flip mutation failed to change return value for {group}"
        );
        ensure!(
            orig_ans == hold_ans,
            "code hold comment mutation changed return value for {group}"
        );
        for (side, prompt, answer, trace) in [
            ("original", orig_prompt, orig_ans, orig_trace),
            ("flip", flip_prompt, flip_ans, flip_trace),
            ("hold", hold_prompt, hold_ans, hold_trace),
        ] {
            let members = match side {
                "original" => vec![
                    PairMembership {
                        id: format!("{split}-code-{index}-flip"),
                        perturbed: false,
                        flip: true,
                    },
                    PairMembership {
                        id: format!("{split}-code-{index}-hold"),
                        perturbed: false,
                        flip: false,
                    },
                ],
                "flip" => vec![PairMembership {
                    id: format!("{split}-code-{index}-flip"),
                    perturbed: true,
                    flip: true,
                }],
                _ => vec![PairMembership {
                    id: format!("{split}-code-{index}-hold"),
                    perturbed: true,
                    flip: false,
                }],
            };
            output.push(Instruction {
                id: format!("{split}-code-{index}-{side}"),
                group: group.clone(),
                prompt,
                answer: answer.to_string(),
                family: "code".to_string(),
                trace,
                history: Vec::new(),
                pairs: members,
                provenance: serde_json::Value::Null,
            });
        }
    }
    Ok(output)
}

pub(super) fn generate(args: &CurriculumArgs) -> Result<String> {
    ensure!(
        args.train_hops >= 1 && args.test_hops > args.train_hops && args.test_hops <= 8,
        "test_hops must be greater than train_hops and at most 8"
    );
    ensure!(
        !args.out.exists() || std::fs::read_dir(&args.out)?.next().is_none(),
        "curriculum output must be empty"
    );
    std::fs::create_dir_all(&args.out)?;
    let mut paths = BTreeMap::new();
    let mut all = BTreeMap::new();
    for (index, (split, count, offset)) in [
        ("train", args.train_puzzles, 0),
        ("validation", args.validation_puzzles, 64),
        ("test", args.test_puzzles, 128),
    ]
    .into_iter()
    .enumerate()
    {
        let seed = crate::train::step_seed(args.seed, index);
        let (min, max) = if split == "test" {
            (args.train_hops + 1, args.test_hops)
        } else {
            (1, args.train_hops)
        };
        let mut records = chain_records(split, count, seed, min, max, args.distractors)?;
        records.extend(numeric_records(split, count, seed, offset)?);
        if args.include_code {
            let loop_base = if split == "test" { 4 } else { 2 };
            records.extend(code_records(split, count, seed, offset, loop_base)?);
        }
        let mut unique = BTreeSet::new();
        ensure!(
            records
                .iter()
                .all(|record| unique.insert(super::pack::frame(&record.prompt, &record.history))),
            "generated duplicate prompts in {split}"
        );
        let path = args.out.join(format!("{split}.jsonl"));
        let mut bytes = Vec::new();
        for record in &records {
            serde_json::to_writer(&mut bytes, record)?;
            bytes.push(b'\n');
        }
        crate::interop::write_atomic(&path, &bytes)?;
        paths.insert(split, path);
        all.insert(split.to_string(), records);
    }
    super::pack::validate_splits(&all)?;
    let path = |split| {
        paths
            .get(split)
            .cloned()
            .with_context(|| format!("missing generated split {split}"))
    };
    super::pack::build(&PackArgs {
        train: path("train")?,
        validation: path("validation")?,
        test: path("test")?,
        out: args.out.join("pack"),
        prompt_bytes: args.prompt_bytes,
        response_bytes: args.response_bytes,
        trace_steps: "all,1,0".to_string(),
        seed: args.seed,
    })
}
