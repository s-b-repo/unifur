//! Lossless byte instruction records, staged traces, and explicit continuation rows.

use anyhow::{ensure, Context as _, Result};
use clap::Args;
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufRead as _, Write as _};
use std::path::{Path, PathBuf};

pub(super) const FORMAT: &str = "unifur-byte-instructions/1";
pub(super) const VOCABULARY: &[u8] =
    b"{\"type\":\"byte\",\"version\":1,\"vocab_size\":259,\"bos\":256,\"eos\":257,\"pad\":258}\n";

/// One complete historical turn, shared by packing and persistent chat.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Turn {
    pub question: String,
    pub answer: String,
}

/// A source instruction. `group` identifies related variants that must stay
/// in one split. Traces contain independently supplied or oracle-derived steps.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Instruction {
    pub id: String,
    pub group: String,
    pub prompt: String,
    pub answer: String,
    #[serde(default)]
    pub family: String,
    #[serde(default)]
    pub trace: Vec<String>,
    #[serde(default)]
    pub history: Vec<Turn>,
    #[serde(default)]
    pub pairs: Vec<PairMembership>,
    /// Source metadata retained by importers, including publisher and file hashes.
    #[serde(default)]
    pub provenance: serde_json::Value,
}

/// A generic counterfactual pair annotation, including non-boolean answers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PairMembership {
    pub id: String,
    pub perturbed: bool,
    pub flip: bool,
}

/// How many visible reasoning steps one training stage retains.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Stage {
    pub name: String,
    /// `None` keeps the complete trace; zero emits only the final answer.
    #[serde(default)]
    pub trace_steps: Option<usize>,
}

impl Stage {
    pub(super) fn response(&self, record: &Instruction) -> String {
        let count = self
            .trace_steps
            .unwrap_or(record.trace.len())
            .min(record.trace.len());
        if count == 0 {
            record.answer.clone()
        } else {
            format!(
                "Trace:\n{}\nAnswer:\n{}",
                record.trace[..count].join("\n"),
                record.answer
            )
        }
    }

    pub(super) fn corpus(&self, split: &str) -> String {
        format!("{}.{split}.aligned.bin", self.name)
    }
}

/// Byte pack creation. Existing BPE IDs are never reinterpreted as bytes.
#[derive(Debug, Clone, Args)]
pub struct PackArgs {
    #[arg(long)]
    pub train: PathBuf,
    #[arg(long)]
    pub validation: PathBuf,
    #[arg(long)]
    pub test: PathBuf,
    #[arg(long)]
    pub out: PathBuf,
    #[arg(long, default_value_t = 512)]
    pub prompt_bytes: usize,
    #[arg(long, default_value_t = 64)]
    pub response_bytes: usize,
    /// Strictly decreasing trace budgets, ending at zero; `all` retains every step.
    #[arg(long, default_value = "all,1,0")]
    pub trace_steps: String,
    /// Seed for the complete-record training shuffle, shared across stages.
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct SplitRecord {
    pub records_file: String,
    pub records: usize,
    pub continuation_rows: usize,
    pub target_bytes: usize,
}

/// The hashes bind record metadata, all training stages, and every evaluation split.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Manifest {
    pub format: String,
    pub prompt_bytes: usize,
    pub response_bytes: usize,
    pub vocab_size: usize,
    pub stages: Vec<Stage>,
    pub splits: BTreeMap<String, SplitRecord>,
    pub files: BTreeMap<String, String>,
    pub source_sha256: BTreeMap<String, String>,
    #[serde(default)]
    pub shuffle_seed: u64,
}

pub(super) struct BytePack {
    pub dir: PathBuf,
    pub manifest: Manifest,
    pub digest: String,
}

pub(super) fn hash(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

pub(super) fn parse_stages(text: &str) -> Result<Vec<Stage>> {
    let mut stages = Vec::new();
    let mut previous = None;
    for (index, part) in text.split(',').enumerate() {
        let part = part.trim();
        let budget = if part == "all" {
            ensure!(index == 0, "all may only be the first trace budget");
            None
        } else {
            Some(
                part.parse::<usize>()
                    .with_context(|| format!("invalid trace budget {part:?}"))?,
            )
        };
        if index > 0 {
            ensure!(budget.is_some(), "a later trace budget must be finite");
            if let (Some(old), Some(new)) = (previous, budget) {
                ensure!(
                    new < old,
                    "trace budgets must strictly decrease: {old} then {new}"
                );
            }
        }
        stages.push(Stage {
            name: format!("stage-{index:02}"),
            trace_steps: budget,
        });
        previous = budget;
    }
    ensure!(
        stages
            .last()
            .is_some_and(|stage| stage.trace_steps == Some(0)),
        "trace budgets must end at 0 (answer only)"
    );
    Ok(stages)
}

/// Render whole historical turns and the current question without cutting a premise.
pub(super) fn frame(prompt: &str, history: &[Turn]) -> String {
    let mut text = String::new();
    for turn in history {
        text.push_str(&super::super::instruction::frame_question(&turn.question));
        text.push_str(&turn.answer);
        text.push('\n');
    }
    text.push_str(&super::super::instruction::frame_question(prompt));
    text
}

pub(super) fn read_records(path: &Path) -> Result<Vec<Instruction>> {
    let file = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut records = Vec::new();
    for (line, text) in std::io::BufReader::new(file).lines().enumerate() {
        let text = text?;
        if text.trim().is_empty() {
            continue;
        }
        let record: Instruction = serde_json::from_str(&text).with_context(|| {
            format!(
                "{} line {} is not an instruction record",
                path.display(),
                line + 1
            )
        })?;
        ensure!(
            !record.id.trim().is_empty() && !record.group.trim().is_empty(),
            "{} line {} needs nonempty id and group",
            path.display(),
            line + 1
        );
        ensure!(
            !record.prompt.trim().is_empty() && !record.answer.is_empty(),
            "record {} needs a prompt and answer",
            record.id
        );
        ensure!(
            record.trace.iter().all(|step| !step.trim().is_empty()),
            "record {} has an empty trace step",
            record.id
        );
        records.push(record);
    }
    ensure!(
        !records.is_empty(),
        "{} contains no instruction records",
        path.display()
    );
    Ok(records)
}

pub(super) fn validate_splits(splits: &BTreeMap<String, Vec<Instruction>>) -> Result<()> {
    let mut groups = BTreeMap::new();
    let mut prompts = BTreeMap::new();
    let mut ids = BTreeSet::new();
    for (split, records) in splits {
        for record in records {
            ensure!(
                ids.insert(record.id.as_str()),
                "instruction id {} is repeated",
                record.id
            );
            if let Some(previous) = groups.insert(record.group.as_str(), split) {
                ensure!(
                    previous == split,
                    "group {} overlaps {previous} and {split}",
                    record.group
                );
            }
            let key = hash(frame(&record.prompt, &record.history).as_bytes());
            if let Some((previous, answer)) = prompts.insert(key, (split, &record.answer)) {
                ensure!(
                    previous == split,
                    "prompt of record {} overlaps {previous} and {split}",
                    record.id
                );
                ensure!(
                    answer == &record.answer,
                    "prompt of record {} has conflicting answers",
                    record.id
                );
            }
        }
        validate_pairs(records)?;
    }
    Ok(())
}

fn validate_pairs(records: &[Instruction]) -> Result<()> {
    let mut pairs: BTreeMap<&str, (bool, Option<&Instruction>, Option<&Instruction>)> =
        BTreeMap::new();
    for record in records {
        for member in &record.pairs {
            ensure!(
                !member.id.is_empty(),
                "record {} has an empty pair id",
                record.id
            );
            let entry = pairs.entry(&member.id).or_insert((member.flip, None, None));
            ensure!(
                entry.0 == member.flip,
                "pair {} changes its expected behavior",
                member.id
            );
            let side = if member.perturbed {
                &mut entry.2
            } else {
                &mut entry.1
            };
            ensure!(
                side.replace(record).is_none(),
                "pair {} repeats a side",
                member.id
            );
        }
    }
    for (id, (flip, original, perturbed)) in pairs {
        let a = original.with_context(|| format!("pair {id} has no original"))?;
        let b = perturbed.with_context(|| format!("pair {id} has no perturbed side"))?;
        ensure!(
            a.group == b.group && a.prompt != b.prompt,
            "pair {id} must have distinct prompts in one group"
        );
        ensure!(
            (a.answer != b.answer) == flip,
            "pair {id} labels disagree with its flip/hold contract"
        );
    }
    Ok(())
}

/// Complete fixed-width rows. Non-final windows contain content only; the
/// final window has one EOS and right PAD. Every next prompt is exactly the
/// last P bytes/tokens of the preceding prompt plus generated content.
pub(super) fn rows(
    record: &Instruction,
    stage: &Stage,
    prompt: usize,
    response: usize,
) -> Result<Vec<Vec<u16>>> {
    ensure!(
        prompt > 0 && response > 0 && prompt.checked_add(response).is_some(),
        "invalid prompt_bytes/response_bytes"
    );
    let text = frame(&record.prompt, &record.history);
    ensure!(
        text.len() <= prompt,
        "record {} needs {} prompt bytes, prompt_bytes is {prompt}; no question is truncated",
        record.id,
        text.len()
    );
    let special = super::super::byte_model::byte_specials();
    let mut prefix = vec![special.pad; prompt - text.len()];
    prefix.extend(text.bytes().map(u16::from));
    let mut target: Vec<u16> = stage.response(record).bytes().map(u16::from).collect();
    target.push(special.eos);
    let mut output = Vec::new();
    for window in target.chunks(response) {
        let mut row = prefix.clone();
        row.extend_from_slice(window);
        row.resize(prompt + response, special.pad);
        output.push(row);
        if !window.contains(&special.eos) {
            prefix.extend_from_slice(window);
            prefix = prefix.split_off(prefix.len() - prompt);
        }
    }
    Ok(output)
}

fn write_rows(
    path: &Path,
    codec: Option<&Path>,
    records: &[Instruction],
    stage: &Stage,
    prompt: usize,
    response: usize,
) -> Result<usize> {
    let mut writer = std::io::BufWriter::new(std::fs::File::create(path)?);
    let mut codec_writer = codec
        .map(std::fs::File::create)
        .transpose()?
        .map(std::io::BufWriter::new);
    let mut count = 0;
    for record in records {
        for row in rows(record, stage, prompt, response)? {
            for id in &row {
                writer.write_all(&id.to_le_bytes())?;
            }
            if let Some(codec) = &mut codec_writer {
                for id in &row[prompt..] {
                    codec.write_all(&id.to_le_bytes())?;
                }
            }
            count += 1;
        }
    }
    writer.flush()?;
    writer.get_ref().sync_all()?;
    if let Some(codec) = &mut codec_writer {
        codec.flush()?;
        codec.get_ref().sync_all()?;
    }
    Ok(count)
}

pub(super) fn is_pack(dir: &Path) -> Result<bool> {
    let path = dir.join("manifest.json");
    let value: serde_json::Value = serde_json::from_slice(
        &std::fs::read(&path).with_context(|| format!("read {}", path.display()))?,
    )?;
    Ok(value.get("format").and_then(serde_json::Value::as_str) == Some(FORMAT))
}

pub(super) fn build(args: &PackArgs) -> Result<String> {
    ensure!(
        args.prompt_bytes > 0 && args.response_bytes >= 2,
        "prompt_bytes must be positive and response_bytes at least 2"
    );
    let stages = parse_stages(&args.trace_steps)?;
    let mut data = BTreeMap::new();
    let mut sources = BTreeMap::new();
    for (name, path) in [
        ("train", &args.train),
        ("validation", &args.validation),
        ("test", &args.test),
    ] {
        sources.insert(name.to_string(), crate::checkpoint::file_sha256_hex(path)?);
        data.insert(name.to_string(), read_records(path)?);
    }
    validate_splits(&data)?;
    {
        use rand::seq::SliceRandom as _;
        use rand::SeedableRng as _;
        let train = data
            .get_mut("train")
            .context("missing training instructions")?;
        train.shuffle(&mut rand_chacha::ChaCha12Rng::seed_from_u64(args.seed));
    }
    let _lock = super::super::workflow::lock_run(&args.out)?; // audit-allow: the RAII guard keeps this output directory exclusively locked through pack creation
    let entries = std::fs::read_dir(&args.out)?.collect::<std::io::Result<Vec<_>>>()?;
    ensure!(
        entries.iter().all(|entry| entry.file_name() == ".run.lock"),
        "byte pack output {} must be empty",
        args.out.display()
    );
    crate::interop::write_atomic(&args.out.join("tokenizer.json"), VOCABULARY)?;
    let mut files = BTreeMap::new();
    files.insert("tokenizer.json".to_string(), hash(VOCABULARY));
    let mut splits = BTreeMap::new();
    for (name, records) in &data {
        let records_file = format!("{name}.records.jsonl");
        let mut text = Vec::new();
        for record in records {
            serde_json::to_writer(&mut text, record)?;
            text.push(b'\n');
        }
        crate::interop::write_atomic(&args.out.join(&records_file), &text)?;
        files.insert(records_file.clone(), hash(&text));
        let mut final_rows = 0;
        for (index, stage) in stages.iter().enumerate() {
            let aligned = stage.corpus(name);
            let codec = format!("{}.{name}.codec.bin", stage.name);
            let count = write_rows(
                &args.out.join(&aligned),
                Some(&args.out.join(&codec)),
                records,
                stage,
                args.prompt_bytes,
                args.response_bytes,
            )?;
            for file in [&aligned, &codec] {
                files.insert(
                    file.clone(),
                    crate::checkpoint::file_sha256_hex(&args.out.join(file))?,
                );
            }
            if index + 1 == stages.len() {
                final_rows = count;
            }
        }
        splits.insert(
            name.clone(),
            SplitRecord {
                records_file,
                records: records.len(),
                continuation_rows: final_rows,
                target_bytes: records.iter().map(|record| record.answer.len()).sum(),
            },
        );
    }
    // A shared codec sees all trace stages, not just the final answer tokens.
    for split in ["train", "validation"] {
        let file = format!("{split}.codec.bin");
        let mut output = std::fs::File::create(args.out.join(&file))?;
        for stage in &stages {
            let mut input =
                std::fs::File::open(args.out.join(format!("{}.{split}.codec.bin", stage.name)))?;
            std::io::copy(&mut input, &mut output)?;
        }
        output.sync_all()?;
        files.insert(
            file.clone(),
            crate::checkpoint::file_sha256_hex(&args.out.join(file))?,
        );
    }
    let manifest = Manifest {
        format: FORMAT.to_string(),
        prompt_bytes: args.prompt_bytes,
        response_bytes: args.response_bytes,
        vocab_size: crate::tokenizer::VOCAB_SIZE,
        stages,
        splits,
        files,
        source_sha256: sources,
        shuffle_seed: args.seed,
    };
    crate::interop::write_atomic(
        &args.out.join("manifest.json"),
        &serde_json::to_vec_pretty(&manifest)?,
    )?;
    let pack = BytePack::load(&args.out)?;
    Ok(format!(
        "byte instruction pack {} verified ({} stages, sha256 {})",
        args.out.display(),
        pack.manifest.stages.len(),
        pack.digest
    ))
}

impl BytePack {
    pub(super) fn load(dir: &Path) -> Result<Self> {
        let bytes = std::fs::read(dir.join("manifest.json"))?;
        let manifest: Manifest =
            serde_json::from_slice(&bytes).context("parse byte instruction manifest")?;
        ensure!(
            manifest.format == FORMAT && manifest.vocab_size == crate::tokenizer::VOCAB_SIZE,
            "unsupported byte instruction format/vocabulary"
        );
        ensure!(
            manifest.prompt_bytes > 0
                && manifest.response_bytes >= 2
                && manifest
                    .prompt_bytes
                    .checked_add(manifest.response_bytes)
                    .is_some(),
            "invalid byte pack record widths"
        );
        ensure!(
            !manifest.stages.is_empty()
                && manifest
                    .stages
                    .last()
                    .is_some_and(|stage| stage.trace_steps == Some(0)),
            "byte curriculum must finish with answer-only records"
        );
        let mut stage_names = BTreeSet::new();
        let mut previous = None;
        for (index, stage) in manifest.stages.iter().enumerate() {
            ensure!(
                !stage.name.is_empty()
                    && stage
                        .name
                        .bytes()
                        .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_')
                    && stage_names.insert(&stage.name),
                "invalid or repeated byte stage name {:?}",
                stage.name
            );
            if index > 0 {
                ensure!(
                    stage.trace_steps.is_some()
                        && previous
                            .is_none_or(|old| stage.trace_steps.is_some_and(|new| new < old)),
                    "trace budgets must strictly decrease"
                );
            }
            previous = stage.trace_steps;
        }
        for (file, expected) in &manifest.files {
            ensure!(
                Path::new(file).components().count() == 1 && file != "." && file != "..",
                "pack file must be a plain filename: {file}"
            );
            ensure!(
                crate::checkpoint::file_sha256_hex(&dir.join(file))? == *expected,
                "byte pack file {file} failed its checksum"
            );
        }
        ensure!(
            std::fs::read(dir.join("tokenizer.json"))? == VOCABULARY,
            "byte vocabulary descriptor differs from the fixed 259-token mapping"
        );
        let pack = Self {
            dir: dir.to_path_buf(),
            manifest,
            digest: hash(&bytes),
        };
        let mut data = BTreeMap::new();
        for split in ["train", "validation", "test"] {
            let records = pack.records(split)?;
            let mut final_rows = 0;
            for stage in &pack.manifest.stages {
                final_rows = pack.validate_rows(split, stage, &records)?;
            }
            let info = pack
                .manifest
                .splits
                .get(split)
                .with_context(|| format!("missing byte split {split}"))?;
            ensure!(
                info.continuation_rows == final_rows
                    && info.target_bytes
                        == records
                            .iter()
                            .map(|record| record.answer.len())
                            .sum::<usize>(),
                "byte split {split} counts differ from its complete records"
            );
            if split != "test" {
                let joined = pack.file(&format!("{split}.codec.bin"))?;
                let mut expected = Sha256::new();
                for stage in &pack.manifest.stages {
                    let path = pack.file(&format!("{}.{split}.codec.bin", stage.name))?;
                    std::io::copy(&mut std::fs::File::open(path)?, &mut expected)?;
                }
                ensure!(
                    crate::checkpoint::file_sha256_hex(&joined)?
                        == format!("{:x}", expected.finalize()),
                    "shared codec corpus for {split} differs from its staged targets"
                );
            }
            data.insert(split.to_string(), records);
        }
        validate_splits(&data)?;
        Ok(pack)
    }

    pub(super) fn file(&self, name: &str) -> Result<PathBuf> {
        ensure!(
            self.manifest.files.contains_key(name),
            "byte manifest does not bind file {name}"
        );
        Ok(self.dir.join(name))
    }

    pub(super) fn records(&self, split: &str) -> Result<Vec<Instruction>> {
        let info = self
            .manifest
            .splits
            .get(split)
            .with_context(|| format!("missing byte split {split}"))?;
        let records = read_records(&self.file(&info.records_file)?)?;
        ensure!(
            records.len() == info.records,
            "byte split {split} record count differs from its manifest"
        );
        Ok(records)
    }

    fn validate_rows(&self, split: &str, stage: &Stage, records: &[Instruction]) -> Result<usize> {
        let file = self.file(&stage.corpus(split))?;
        let mut input = std::io::BufReader::new(std::fs::File::open(&file)?);
        let codec_file = self.file(&format!("{}.{split}.codec.bin", stage.name))?;
        let mut codec = std::io::BufReader::new(std::fs::File::open(&codec_file)?);
        use std::io::Read as _;
        let mut actual = vec![
            0u8;
            (self.manifest.prompt_bytes + self.manifest.response_bytes)
                .checked_mul(2)
                .context("byte row overflow")?
        ];
        let mut codec_actual = vec![
            0u8;
            self.manifest
                .response_bytes
                .checked_mul(2)
                .context("codec row overflow")?
        ];
        let mut count = 0usize;
        for record in records {
            for row in rows(
                record,
                stage,
                self.manifest.prompt_bytes,
                self.manifest.response_bytes,
            )? {
                input.read_exact(&mut actual).with_context(|| {
                    format!("missing row for {} in {}", record.id, file.display())
                })?;
                ensure!(
                    actual
                        .chunks_exact(2)
                        .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
                        .eq(row.iter().copied()),
                    "byte row for {} differs from its complete question/response framing",
                    record.id
                );
                codec
                    .read_exact(&mut codec_actual)
                    .with_context(|| format!("missing codec target for {}", record.id))?;
                ensure!(
                    codec_actual
                        .chunks_exact(2)
                        .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
                        .eq(row[self.manifest.prompt_bytes..].iter().copied()),
                    "codec target for {} differs from the aligned response",
                    record.id
                );
                count = count.checked_add(1).context("byte row count overflow")?;
            }
        }
        let mut trailing = [0u8; 1];
        ensure!(
            input.read(&mut trailing)? == 0 && codec.read(&mut trailing)? == 0,
            "byte corpus {} has unrecorded trailing rows",
            file.display()
        );
        Ok(count)
    }
}
