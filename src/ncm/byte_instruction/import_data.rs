//! Import existing text instructions without reinterpreting packed token IDs.

use super::pack::{frame, hash, Instruction, PackArgs};
use anyhow::{ensure, Context as _, Result};
use clap::Args;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufRead as _, Write as _};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Args)]
pub struct ImportArgs {
    /// Repeat to mix existing text-instruction corpora and oracle curricula.
    #[arg(long, required = true)]
    pub train: Vec<PathBuf>,
    #[arg(long, required = true)]
    pub validation: Vec<PathBuf>,
    /// If absent, hold out whole training groups using test_fraction and seed.
    #[arg(long)]
    pub test: Vec<PathBuf>,
    #[arg(long)]
    pub out: PathBuf,
    #[arg(long, default_value_t = 1024)]
    pub prompt_bytes: usize,
    #[arg(long, default_value_t = 64)]
    pub response_bytes: usize,
    #[arg(long, default_value = "all,1,0")]
    pub trace_steps: String,
    #[arg(long, default_value_t = 0.05)]
    pub test_fraction: f64,
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
}

/// Native instruction JSONL and Nina's existing prompt/answer JSONL share
/// their text fields. No trace is inferred from an answer or fabricated.
pub(super) fn convert(mut value: Value, source_hash: &str, split: &str) -> Result<Instruction> {
    let object = value
        .as_object_mut()
        .context("instruction must be a JSON object")?;
    let prompt = object
        .get("prompt")
        .and_then(Value::as_str)
        .context("instruction needs a string prompt")?
        .to_string();
    let answer = object
        .get("answer")
        .and_then(Value::as_str)
        .context("instruction needs a string answer")?
        .to_string();
    ensure!(
        !prompt.trim().is_empty() && !answer.is_empty(),
        "instruction prompt/answer must be nonempty"
    );
    let id = object
        .get("id")
        .and_then(Value::as_str)
        .map(str::to_string)
        .unwrap_or_else(|| hash(frame(&prompt, &[]).as_bytes()));
    let group = match object.get("group") {
        Some(value) => value
            .as_str()
            .context("instruction group must be a string")?
            .to_string(),
        None => match (
            object.get("source").and_then(Value::as_str),
            object.get("source_id"),
        ) {
            (Some(source), Some(source_id)) => format!("{source}/{source_id}"),
            _ => id.clone(),
        },
    };
    ensure!(
        !id.trim().is_empty() && !group.trim().is_empty(),
        "instruction id/group must be nonempty"
    );
    let family = object
        .get("family")
        .or_else(|| object.get("field"))
        .and_then(Value::as_str)
        .unwrap_or("instruction")
        .to_string();
    let trace = match object.remove("trace") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::String(text)) => text
            .lines()
            .filter(|line| !line.trim().is_empty())
            .map(str::to_string)
            .collect(),
        Some(value) => {
            serde_json::from_value(value).context("trace must contain explicit string steps")?
        }
    };
    ensure!(
        trace.iter().all(|step| !step.trim().is_empty()),
        "instruction trace has an empty step"
    );
    let history = object
        .remove("history")
        .map(serde_json::from_value)
        .transpose()?
        .unwrap_or_default(); // audit-allow: absent optional history means no previous turns
    let pairs = object
        .remove("pairs")
        .map(serde_json::from_value)
        .transpose()?
        .unwrap_or_default(); // audit-allow: absent optional pair metadata means no annotated pairs
    for key in ["id", "group", "prompt", "answer", "family", "question"] {
        object.remove(key);
    }
    let provenance = json!({"input_sha256":source_hash,"input_split":split,"metadata":object});
    Ok(Instruction {
        id,
        group,
        prompt,
        answer,
        family,
        trace,
        history,
        pairs,
        provenance,
    })
}

pub(super) fn held_out(group: &str, seed: u64, fraction: f64) -> Result<bool> {
    let digest = hash(format!("{seed}/{group}").as_bytes());
    let bucket = u32::from_str_radix(&digest[..8], 16)?;
    Ok(f64::from(bucket) / f64::from(u32::MAX) < fraction)
}

fn read(path: &Path, split: &str, source_hash: &str) -> Result<Vec<Instruction>> {
    let mut records = Vec::new();
    for (index, line) in std::io::BufReader::new(std::fs::File::open(path)?)
        .lines()
        .enumerate()
    {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let record = convert(serde_json::from_str(&line)?, source_hash, split)
            .with_context(|| format!("{} line {}", path.display(), index + 1))?;
        records.push(record);
    }
    ensure!(
        !records.is_empty(),
        "{} has no instruction records",
        path.display()
    );
    Ok(records)
}

pub(super) fn run(args: &ImportArgs) -> Result<String> {
    ensure!(
        !args.train.is_empty() && !args.validation.is_empty(),
        "import needs train and validation inputs"
    );
    ensure!(
        args.prompt_bytes > 0 && args.response_bytes >= 2,
        "invalid import record widths"
    );
    ensure!(
        args.test_fraction.is_finite() && args.test_fraction > 0.0 && args.test_fraction < 0.5,
        "test_fraction must be in (0,0.5)"
    );
    super::pack::parse_stages(&args.trace_steps)?;
    let mut data = BTreeMap::new();
    let mut sources = Vec::new();
    for (split, paths) in [
        ("train", &args.train),
        ("validation", &args.validation),
        ("test", &args.test),
    ] {
        let mut records = Vec::new();
        for path in paths {
            let sha = crate::checkpoint::file_sha256_hex(path)?;
            let input = read(path, split, &sha)?;
            sources.push(json!({"path":path,"split":split,"sha256":sha,"records":input.len()}));
            records.extend(input);
        }
        data.insert(split.to_string(), records);
    }
    // Refuse leaked groups before filtering; dropping an over-width example
    // must not hide an input split error or leave half a counterfactual pair.
    super::pack::validate_splits(&data)?;
    let rejected: BTreeSet<_> = data
        .values()
        .flatten()
        .filter(|record| frame(&record.prompt, &record.history).len() > args.prompt_bytes)
        .map(|record| record.group.clone())
        .collect();
    let before: usize = data.values().map(Vec::len).sum();
    for records in data.values_mut() {
        records.retain(|record| !rejected.contains(&record.group));
    }
    let after: usize = data.values().map(Vec::len).sum();
    if args.test.is_empty() {
        let train = data.remove("train").context("missing training split")?;
        let mut retained = Vec::new();
        let mut test = Vec::new();
        for record in train {
            if held_out(&record.group, args.seed, args.test_fraction)? {
                test.push(record);
            } else {
                retained.push(record);
            }
        }
        data.insert("train".to_string(), retained);
        data.insert("test".to_string(), test);
    }
    super::pack::validate_splits(&data)?;
    ensure!(
        data.values().all(|records| !records.is_empty()),
        "an import split is empty; widen prompt_bytes or provide more groups for the test holdout"
    );
    // audit-allow: the RAII guard prevents concurrent import writers to this directory
    let _lock = crate::ncm::workflow::lock_run(&args.out)?;
    let entries = std::fs::read_dir(&args.out)?.collect::<std::io::Result<Vec<_>>>()?;
    ensure!(
        entries.iter().all(|entry| entry.file_name() == ".run.lock"),
        "import output directory must be empty"
    );
    let input_dir = args.out.join("records");
    std::fs::create_dir(&input_dir)?;
    for (split, records) in &data {
        let mut writer = std::io::BufWriter::new(std::fs::File::create(
            input_dir.join(format!("{split}.jsonl")),
        )?);
        for record in records {
            serde_json::to_writer(&mut writer, record)?;
            writer.write_all(b"\n")?;
        }
        writer.flush()?;
        writer.get_ref().sync_all()?;
    }
    let output = super::pack::build(&PackArgs {
        train: input_dir.join("train.jsonl"),
        validation: input_dir.join("validation.jsonl"),
        test: input_dir.join("test.jsonl"),
        out: args.out.join("pack"),
        prompt_bytes: args.prompt_bytes,
        response_bytes: args.response_bytes,
        trace_steps: args.trace_steps.clone(),
        seed: args.seed,
    })?;
    let counts: BTreeMap<_, _> = data
        .iter()
        .map(|(split, records)| (split, records.len()))
        .collect();
    let report = json!({"format":"unifur-byte-import/1","inputs":sources,"split_records":counts,"excluded_prompt_width_groups":rejected.len(),"excluded_prompt_width_records":before-after,"holdout_from_train":args.test.is_empty(),"holdout_seed":args.seed,"holdout_fraction":args.test_fraction,"pack":output});
    crate::interop::write_atomic(
        &args.out.join("import.json"),
        &serde_json::to_vec_pretty(&report)?,
    )?;
    serde_json::to_string_pretty(&report).map_err(Into::into)
}
