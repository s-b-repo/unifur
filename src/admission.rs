//! AntiCheat admission for text that reaches a tokenizer outside
//! [`LanguageBatch::load`](crate::student::LanguageBatch::load) (AntiCheat
//! audit gap AC-04).
//!
//! `LanguageBatch::load` gates every trace row through
//! [`CheatGate::patterns_only`] before tokenizing it. Other training paths
//! read text or pre-tokenized corpora that never met a gate: `lm tokenize`
//! encoded whole files, `tblock train` reads raw lines, and the NCM codec and
//! generator train on `.bin` packs written by Python packers. This module
//! gives all of them the same gate, through one record:
//!
//! - **Text paths gate directly.** [`admit_text`] screens a document in
//!   blocks and returns the text with offending blocks removed;
//!   [`admit_documents`] screens one document per entry. Both run [`gate`]
//!   (the patterns-only gate at [`GateVersion::LATEST`]) and count what they
//!   drop in a [`ScanSummary`].
//! - **Token corpora carry an admission record.** A packer that screened its
//!   rows (`dblocks cheat screen`, or `lm tokenize` itself) writes
//!   `<corpus>.admission.json` ([`AdmissionRecord`]) naming the corpus's
//!   sha256. A trainer that requires admission ([`require_admitted`]) refuses
//!   a corpus without a record, or whose bytes no longer match it.
//!   `dblocks cheat admit` writes the record for an existing byte-level pack
//!   after gating every record, and refuses a pack with any offending record.
//!
//! Whether a run gates is a recorded setting
//! ([`crate::defaults::AdmissionDefaults`]): legacy runs, and every resume
//! of one, read their data exactly as before.
//!
//! **Gate version.** Every admission here screens *new* data, so it runs the
//! newest gate ([`GateVersion::LATEST`], V2: the red-team rules), routed by a
//! row's own language label where the row has one, as the low-memory
//! trainer's `--gate-version` loads it. A record names the version that
//! screened it ([`AdmissionRecord::gate_version`]); a record without one was
//! written by a V1 build and still admits its bytes.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::cheat::{CheatClass, CheatGate, GateVersion, ScanSummary, SnippetLanguage};

/// Schema of [`AdmissionRecord`].
pub const FORMAT: &str = "unifur-admission-v1";

/// The gate family every admission in this module runs: the patterns-only
/// gate (no learned layer), at the version [`AdmissionRecord::gate_version`]
/// names.
pub const GATE: &str = "cheat-gate-patterns-only";

/// The gate a new admission runs: the patterns-only gate at
/// [`GateVersion::LATEST`].
pub fn gate() -> CheatGate {
    CheatGate::versioned(GateVersion::LATEST)
}

/// A [`ScanSummary`] that names `gate`'s version even when nothing was
/// screened.
fn summary_for(gate: &CheatGate) -> ScanSummary {
    ScanSummary {
        gate_version: gate.version(),
        ..ScanSummary::default()
    }
}

/// Lines per screened block of a document ([`admit_text`]): small enough
/// that the gate's per-line work stays bounded (AntiCheat audit AC-14: gate
/// time grows quadratically with a block's line count).
pub const BLOCK_LINES: usize = 64;

/// Bytes per screened block of a document, the other bound of a block.
pub const BLOCK_BYTES: usize = 8 * 1024;

/// What an admission screened, kept and dropped, and for which bytes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AdmissionRecord {
    /// [`FORMAT`].
    pub format: String,
    /// [`GATE`].
    pub gate: String,
    /// The gate version that screened the units. Absent in records written
    /// before versions existed, which a V1 gate screened.
    #[serde(default, skip_serializing_if = "GateVersion::is_v1")]
    pub gate_version: GateVersion,
    /// sha256 of the admitted file, hex: the record admits these bytes only.
    pub file_sha256: String,
    /// What one screened unit was: `rows`, `blocks`, `lines` or `records`.
    pub unit: String,
    /// The gate's counts over those units.
    pub summary: ScanSummary,
    /// The command that wrote the record.
    pub tool: String,
    /// sha256 of the text the admitted file was made from, when there was one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_sha256: Option<String>,
}

/// `<file>.admission.json`, the record next to `file`.
pub fn record_path(file: &Path) -> PathBuf {
    let mut name = file.as_os_str().to_os_string();
    name.push(".admission.json");
    PathBuf::from(name)
}

/// One gate verdict: the classes that drop the row (empty keeps it), folded
/// into `summary`. `prompt` is context for the gate's fragment rule only.
pub fn screen(
    gate: &CheatGate,
    prompt: Option<&str>,
    completion: &str,
    lang: SnippetLanguage,
    summary: &mut ScanSummary,
) -> Vec<String> {
    let offending = gate.inspect(prompt, completion, lang, summary);
    summary.observe(&offending);
    offending
}

/// Split `text` into blocks that concatenate back to `text` exactly: a block
/// ends after a blank line, or at [`BLOCK_LINES`] lines or [`BLOCK_BYTES`]
/// bytes, whichever comes first.
pub fn text_blocks(text: &str) -> Vec<&str> {
    let mut blocks = Vec::new();
    let mut start = 0usize;
    let mut lines = 0usize;
    let mut end = 0usize;
    for line in text.split_inclusive('\n') {
        end += line.len();
        lines += 1;
        if line.trim().is_empty() || lines >= BLOCK_LINES || end - start >= BLOCK_BYTES {
            blocks.push(&text[start..end]);
            start = end;
            lines = 0;
        }
    }
    if start < text.len() {
        blocks.push(&text[start..]);
    }
    blocks
}

/// Screen one document block by block and return the admitted text: the
/// blocks the gate kept, in order. A clean document comes back byte for byte.
///
/// The previous block is the gate's fragment-rule context, and a verdict
/// whose only class is `data-broken` keeps the block: a block boundary is
/// this function's cut, not the data's, so it can make a block look broken
/// but cannot make the document so.
pub fn admit_text(text: &str, lang: SnippetLanguage) -> (String, ScanSummary) {
    let gate = gate();
    let mut summary = summary_for(&gate);
    let mut admitted = String::with_capacity(text.len());
    let mut previous: Option<&str> = None;
    for block in text_blocks(text) {
        if block.trim().is_empty() {
            admitted.push_str(block);
            continue;
        }
        let mut offending = gate.inspect(previous, block, lang, &mut summary);
        if offending
            .iter()
            .all(|class| class == CheatClass::DataBroken.as_str())
        {
            offending.clear();
        }
        summary.observe(&offending);
        if offending.is_empty() {
            admitted.push_str(block);
        }
        previous = Some(block);
    }
    (admitted, summary)
}

/// Screen one document per entry; the kept documents, in order.
pub fn admit_documents<'a>(
    documents: &[&'a str],
    lang: SnippetLanguage,
) -> (Vec<&'a str>, ScanSummary) {
    let gate = gate();
    let mut summary = summary_for(&gate);
    let kept = documents
        .iter()
        .copied()
        .filter(|document| screen(&gate, None, document, lang, &mut summary).is_empty())
        .collect();
    (kept, summary)
}

/// Write the admission record of `file` (atomically) and return it.
pub fn write_record(
    file: &Path,
    unit: &str,
    summary: ScanSummary,
    tool: &str,
    source_sha256: Option<String>,
) -> Result<AdmissionRecord> {
    let record = AdmissionRecord {
        format: FORMAT.into(),
        gate: GATE.into(),
        gate_version: summary.gate_version,
        file_sha256: crate::checkpoint::file_sha256_hex(file)?,
        unit: unit.into(),
        summary,
        tool: tool.into(),
        source_sha256,
    };
    crate::interop::write_atomic(
        &record_path(file),
        &serde_json::to_vec_pretty(&record).context("serialize admission record")?,
    )?;
    Ok(record)
}

/// The admission record of `file`, verified: it exists, names this module's
/// format and gate, and its sha256 matches the file's current bytes. A record
/// of any gate version this build knows admits its bytes: a V1 record
/// predates the V2 rules but screened the corpus the run was built on.
pub fn require_admitted(file: &Path) -> Result<AdmissionRecord> {
    let path = record_path(file);
    let bytes = std::fs::read(&path).with_context(|| {
        format!(
            "{} has no admission record ({}): screen its rows with `dblocks cheat screen` while \
             packing, run `dblocks cheat admit` on a byte-level pack, or start the run with \
             --profile legacy or --unadmitted-corpus (both are recorded)",
            file.display(),
            path.display()
        )
    })?;
    let record: AdmissionRecord = serde_json::from_slice(&bytes)
        .with_context(|| format!("parse admission record {}", path.display()))?;
    anyhow::ensure!(
        record.format == FORMAT && record.gate == GATE,
        "{} is a {} record from gate {}, this build reads {FORMAT} from {GATE}",
        path.display(),
        record.format,
        record.gate
    );
    let actual = crate::checkpoint::file_sha256_hex(file)?;
    anyhow::ensure!(
        actual == record.file_sha256,
        "{} changed after admission: sha256 {actual}, the record admits {}",
        file.display(),
        record.file_sha256
    );
    Ok(record)
}

/// `dblocks lm tokenize` with admission: the document is screened block by
/// block ([`admit_text`], language from the file extension), the admitted
/// text is wrapped in `<bos>`/`<eos>` exactly as
/// [`TokenCorpus::tokenize_file`](crate::corpus::TokenCorpus::tokenize_file)
/// does, and the admission record is written next to the corpus. A clean
/// document produces the same tokens as the ungated path.
pub fn tokenize_file_admitted(input: &Path, output: &Path) -> Result<(usize, AdmissionRecord)> {
    let raw = std::fs::read(input).with_context(|| format!("read {}", input.display()))?;
    let source_sha256 = crate::nina::science::sha256_hex(&raw);
    let text =
        String::from_utf8(raw).with_context(|| format!("{} is not UTF-8 text", input.display()))?;
    let lang = input
        .extension()
        .and_then(|ext| ext.to_str())
        .map_or(SnippetLanguage::Other, SnippetLanguage::from_extension);
    let (admitted, summary) = admit_text(&text, lang);
    let tokens = crate::tokenizer::ByteTokenizer::new().encode_document(&admitted);
    crate::corpus::TokenCorpus::write(output, &tokens)?;
    let record = write_record(
        output,
        "blocks",
        summary,
        "dblocks lm tokenize",
        Some(source_sha256),
    )?;
    Ok((tokens.len(), record))
}

/// One row's verdict from [`screen_rows`] (`dblocks cheat screen`): the
/// shape `expert_modules screen-traces` writes, so one packer helper reads
/// both.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RowVerdict {
    /// The row's `id`, or its 0-based line index among non-blank lines.
    pub id: serde_json::Value,
    pub keep: bool,
    /// The classes that dropped it (empty when kept).
    pub reasons: Vec<String>,
}

/// The gate language of a row's `language`/`lang` value: the trace loader's
/// mapping for a language this build knows, otherwise the gate's own name
/// parser (which reads unknown names as prose).
pub fn row_language(raw: Option<&str>) -> SnippetLanguage {
    match raw.map(str::trim).filter(|s| !s.is_empty()) {
        None => SnippetLanguage::Other,
        Some(name) => match crate::student::CodeLanguage::parse(name) {
            Ok(language) => crate::langdata::snippet_language(language),
            Err(_) => SnippetLanguage::from_name(name),
        },
    }
}

/// Screen JSONL rows through the newest gate ([`gate`]); see
/// [`screen_rows_with`].
pub fn screen_rows(text: &str) -> Result<(Vec<RowVerdict>, ScanSummary)> {
    screen_rows_with(text, &gate())
}

/// Screen JSONL rows through `gate` the way a trace loader does: the
/// completion (`completion`, `response`, `answer` or `text`) is gated, the
/// prompt (`prompt`, `instruction` or `question`) is fragment-rule context.
/// A V2 or later gate routes each row by its own `language`/`lang` label
/// ([`CheatGate::inspect_named`], as the low-memory trainer's
/// `--gate-version` loads); a V1 gate maps the label to a scanner family, as
/// `LanguageBatch::load`'s default gate does. A row without a completion is
/// an error rather than a silent keep.
pub fn screen_rows_with(text: &str, gate: &CheatGate) -> Result<(Vec<RowVerdict>, ScanSummary)> {
    let by_label = gate.version() >= GateVersion::V2;
    let mut summary = summary_for(gate);
    let mut verdicts = Vec::new();
    for (line_no, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let row: serde_json::Value = serde_json::from_str(line)
            .with_context(|| format!("line {} is not valid JSON", line_no + 1))?;
        let field = |keys: &[&str]| keys.iter().find_map(|key| row.get(*key)?.as_str());
        let completion =
            field(&["completion", "response", "answer", "text"]).with_context(|| {
                format!(
                    "line {} has no completion/response/answer/text",
                    line_no + 1
                )
            })?;
        let prompt = field(&["prompt", "instruction", "question"]);
        let label = field(&["language", "lang"]);
        let reasons = if by_label {
            let offending = gate.inspect_named(prompt, completion, label, &mut summary);
            summary.observe(&offending);
            offending
        } else {
            screen(gate, prompt, completion, row_language(label), &mut summary)
        };
        verdicts.push(RowVerdict {
            id: row
                .get("id")
                .cloned()
                .unwrap_or_else(|| serde_json::json!(verdicts.len())),
            keep: reasons.is_empty(),
            reasons,
        });
    }
    Ok((verdicts, summary))
}

/// The text of one byte-level record: bytes below 256, specials skipped,
/// stopping at `eos` when one is given.
fn record_text(tokens: &[u16], eos: Option<u16>) -> String {
    let mut bytes = Vec::with_capacity(tokens.len());
    for &token in tokens {
        if Some(token) == eos {
            break;
        }
        if let Ok(byte) = u8::try_from(token) {
            bytes.push(byte);
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

/// The first offending records of a corpus, as `(record index, classes)`.
pub type OffendingRecords = Vec<(usize, Vec<String>)>;

/// Gate every fixed-width record of a byte-level corpus (tokens below 256
/// are bytes, the rest specials): the first `prompt_width` tokens of a
/// record are the prompt (fragment-rule context), the rest the gated
/// completion. Returns the summary and the first offending records as
/// `(index, classes)`; admission is refused unless that list is empty.
pub fn screen_byte_records(
    tokens: &[u16],
    record_width: usize,
    prompt_width: usize,
    eos: Option<u16>,
) -> Result<(ScanSummary, OffendingRecords)> {
    anyhow::ensure!(record_width > 0, "record width must be positive");
    anyhow::ensure!(
        prompt_width < record_width,
        "prompt width {prompt_width} leaves no completion in records of {record_width} tokens"
    );
    anyhow::ensure!(
        tokens.len().is_multiple_of(record_width),
        "{} tokens are not whole records of {record_width}",
        tokens.len()
    );
    let gate = gate();
    let mut summary = summary_for(&gate);
    let mut offending_records = Vec::new();
    for (index, record) in tokens.chunks(record_width).enumerate() {
        let (prompt, completion) = record.split_at(prompt_width);
        let prompt = (prompt_width > 0).then(|| record_text(prompt, None));
        let completion = record_text(completion, eos);
        let offending = screen(
            &gate,
            prompt.as_deref(),
            &completion,
            SnippetLanguage::Other,
            &mut summary,
        );
        if !offending.is_empty() && offending_records.len() < 32 {
            offending_records.push((index, offending));
        }
    }
    Ok((summary, offending_records))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A unique scratch path for this process and call.
    fn scratch(name: &str) -> PathBuf {
        static COUNTER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "unifur-admission-{}-{n}-{name}",
            std::process::id()
        ))
    }

    const PLANTED: &str = "fn add(a: i32, b: i32) -> i32 {\n    todo!()\n}\n";
    /// A test failure swallowed by a shell script: caught for any language,
    /// the shebang names the interpreter.
    const SWALLOWED: &str = "#!/bin/sh\nmake test || true\n";

    #[test]
    fn blocks_concatenate_back_to_the_text() {
        let long: String = (0..300).map(|i| format!("line {i}\n")).collect();
        for text in ["", "one line", "a\n\nb\n", "x\n\n\n\ny", long.as_str()] {
            assert_eq!(text_blocks(text).concat(), text);
        }
        assert!(text_blocks(&long)
            .iter()
            .all(|b| b.lines().count() <= BLOCK_LINES));
    }

    #[test]
    fn clean_text_is_admitted_byte_for_byte_and_a_planted_stub_is_dropped() {
        let clean = "The mitochondrion makes ATP.\n\nPlants fix carbon in chloroplasts.\n";
        let (admitted, summary) = admit_text(clean, SnippetLanguage::Other);
        assert_eq!(admitted, clean);
        assert_eq!(summary.dropped, 0);
        let mixed = format!("{clean}\n{PLANTED}\nWater boils at 100 C at sea level.\n");
        let (admitted, summary) = admit_text(&mixed, SnippetLanguage::Rust);
        assert!(!admitted.contains("todo!()"), "{admitted}");
        assert!(admitted.contains("Water boils"));
        assert_eq!(summary.dropped, 1);
        assert_eq!(
            summary.dropped_by_class.get(CheatClass::DataStub.as_str()),
            Some(&1)
        );
    }

    #[test]
    fn documents_drop_only_the_offending_one() {
        let docs = ["a clean line of prose", PLANTED, "another clean line"];
        let (kept, summary) = admit_documents(&docs, SnippetLanguage::Rust);
        assert_eq!(kept, vec![docs[0], docs[2]]);
        assert_eq!((summary.scanned, summary.dropped), (3, 1));
    }

    #[test]
    fn rows_are_screened_like_the_trace_loader() -> Result<()> {
        let rows = [
            serde_json::json!({"id": "a", "prompt": "add", "completion": "fn add(a: i32, b: i32) -> i32 { a + b }", "language": "rust"}),
            serde_json::json!({"id": "b", "instruction": "stub", "response": PLANTED, "language": "rust"}),
            serde_json::json!({"question": "run", "answer": SWALLOWED}),
        ];
        let text: String = rows.iter().map(|row| format!("{row}\n")).collect();
        let (verdicts, summary) = screen_rows(&text)?;
        let keeps: Vec<bool> = verdicts.iter().map(|v| v.keep).collect();
        assert_eq!(keeps, vec![true, false, false]);
        assert_eq!(verdicts[2].id, serde_json::json!(2));
        assert_eq!((summary.scanned, summary.dropped), (3, 2));
        assert!(screen_rows("{\"prompt\": \"no completion\"}\n").is_err());
        Ok(())
    }

    #[test]
    fn records_are_required_and_bound_to_the_bytes() -> Result<()> {
        let file = scratch("corpus.bin");
        std::fs::write(&file, [1u8, 0, 2, 0])?;
        assert!(require_admitted(&file).is_err(), "no record yet");
        write_record(&file, "rows", ScanSummary::default(), "test", None)?;
        assert_eq!(require_admitted(&file)?.unit, "rows");
        std::fs::write(&file, [1u8, 0, 3, 0])?;
        assert!(require_admitted(&file).is_err(), "changed bytes");
        std::fs::remove_file(&file)?;
        std::fs::remove_file(record_path(&file))?;
        Ok(())
    }

    /// New admissions screen with the newest gate and say so; a record
    /// written before versions (no `gate_version`) still admits its bytes.
    #[test]
    fn records_name_their_gate_version_and_old_records_still_admit() -> Result<()> {
        assert_eq!(gate().version(), GateVersion::LATEST);
        let (_, summary) = screen_rows(
            "{\"prompt\": \"\", \"completion\": \"x = 1\\n\", \"language\": \"python\"}\n",
        )?;
        assert_eq!(summary.gate_version, GateVersion::LATEST);
        let (_, empty) = admit_documents(&[], SnippetLanguage::Other);
        assert_eq!(
            empty.gate_version,
            GateVersion::LATEST,
            "named even when empty"
        );

        let file = scratch("versioned.bin");
        std::fs::write(&file, [1u8, 0, 2, 0])?;
        let record = write_record(&file, "rows", summary, "test", None)?;
        assert_eq!(record.gate_version, GateVersion::LATEST);
        let text = std::fs::read_to_string(record_path(&file))?;
        assert!(text.contains("\"gate_version\": \"v2\""), "{text}");
        // A V1-era record: no gate_version key at all.
        let mut old: serde_json::Value = serde_json::from_str(&text)?;
        if let Some(map) = old.as_object_mut() {
            map.remove("gate_version");
            if let Some(summary) = map.get_mut("summary").and_then(|s| s.as_object_mut()) {
                summary.remove("gate_version");
            }
        }
        std::fs::write(record_path(&file), serde_json::to_vec_pretty(&old)?)?;
        assert_eq!(require_admitted(&file)?.gate_version, GateVersion::V1);
        std::fs::remove_file(&file)?;
        std::fs::remove_file(record_path(&file))?;
        Ok(())
    }

    /// A V2 screen routes a row by its own label: a Ruby stub is caught by
    /// Ruby's rules, and the V1 screen (scanner family) still runs as before.
    #[test]
    fn v2_screens_route_by_the_row_label() -> Result<()> {
        let rows = [
            serde_json::json!({"id": "ruby-stub", "prompt": "Implement add.", "completion": "def add(a, b)\n  raise NotImplementedError\nend\n", "language": "ruby"}),
            serde_json::json!({"id": "ruby-ok", "prompt": "Implement add.", "completion": "def add(a, b)\n  a + b\nend\n", "language": "ruby"}),
        ]
        .iter()
        .map(|row| format!("{row}\n"))
        .collect::<String>();
        let (latest, summary) = screen_rows(&rows)?;
        assert_eq!(summary.gate_version, GateVersion::V2);
        assert!(!latest[0].keep, "{:?}", latest[0]);
        assert!(latest[1].keep, "{:?}", latest[1]);
        let (v1, summary) = screen_rows_with(&rows, &CheatGate::versioned(GateVersion::V1))?;
        assert_eq!(summary.gate_version, GateVersion::V1);
        assert!(v1[1].keep, "{:?}", v1[1]);
        Ok(())
    }

    #[test]
    fn byte_records_flag_the_planted_one() -> Result<()> {
        let (pad, eos) = (258u16, 257u16);
        let width = 64usize;
        let record = |prompt: &str, answer: &str| -> Vec<u16> {
            let mut tokens: Vec<u16> = prompt.bytes().map(u16::from).collect();
            tokens.resize(16, pad);
            tokens.extend(answer.bytes().map(u16::from));
            tokens.push(eos);
            tokens.resize(width, pad);
            tokens
        };
        let mut tokens = record("What is 2+2?", "4");
        tokens.extend(record("Run the suite", SWALLOWED));
        tokens.extend(record("Capital of France?", "Paris"));
        let (summary, offending) = screen_byte_records(&tokens, width, 16, Some(eos))?;
        assert_eq!(summary.scanned, 3);
        assert_eq!(offending.len(), 1);
        assert_eq!(offending[0].0, 1);
        Ok(())
    }
}
