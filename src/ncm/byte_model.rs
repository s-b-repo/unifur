//! Byte-level Next-Concept Modeling: raw bytes in, bytes out, hashes between.
//!
//! A byte-level NCM model is the ordinary [`super::ConceptCodec`] pipeline
//! with one promise added at every stage: **the sequence length `L` counts
//! bytes**, token id `b` *is* byte `b` for `b < 256`
//! ([`crate::tokenizer::ByteTokenizer`]), and the specials are the byte
//! tokenizer's BOS/EOS/PAD at 256/257/258. Nothing here learns a vocabulary:
//! there is no BPE table to drift, and every byte value — including `0x00`
//! and `0xFF` — is representable.
//!
//! # Why the finest level is lexical by default
//!
//! Generation in NCM is `K` level calls, coarse to fine, and the last call
//! emits all `L` positions of the finest level at once. With a lexical
//! codec ([`super::tokenizer::NcmTokenizer::into_lexical`]) the finest
//! level's codes *are* the token ids, so that last call emits `L` byte ids
//! directly and reconstruction is exact by construction. With a plain
//! residual-VQ codec the finest level emits VQ codes instead and bytes come
//! back through the learned decoder — lossy until the codec is well trained.
//! `dblocks ncm train-bytes` defaults to lexical and verifies the exactness
//! on a probe window before the generator is allowed to train against it.
//!
//! # Integrity, stage by stage
//!
//! Training a byte model has more places to silently go wrong than loading
//! one: a text file fed where a `.corpus.bin` was expected trains on ASCII
//! pairs read as `u16`s; a swapped codec checkpoint trains the generator
//! against the wrong codebooks; a truncated checkpoint loads as subtly
//! wrong weights. So every stage boundary here is checked and hashed:
//!
//! 1. **Sources.** Each input file is classified (raw bytes, or a
//!    pre-tokenized `.corpus.bin` whose every id is checked `< 259`) and
//!    sha256'd. Raw files are framed `BOS … EOS` per document.
//! 2. **Derived corpus.** The written `corpus.bin` is re-hashed from disk
//!    and compared with the encoding computed in memory; token count and
//!    id range are verified by streaming the file back.
//! 3. **Tokenizer checkpoint.** Loaded through
//!    [`super::cli::load_tokenizer`], which verifies every file in the
//!    training-state sidecar against its recorded sha256 and refuses
//!    non-finite parameters. The recorded config must show the byte
//!    vocabulary (259) or the stage is refused.
//! 4. **Lexical codec.** Loaded the same way, then probed: a window holding
//!    every byte value must encode to finest codes equal to its token ids,
//!    bit for bit.
//! 5. **Generator checkpoint.** Loaded through
//!    [`super::generator::load_generator`]; the tokenizer sha256 it records
//!    must equal the codec checkpoint's sha256, or the run is refused.
//! 6. **Manifest.** `integrity.json` in the run directory records every
//!    stage's sha256 plus a `chain_sha256` over the canonical stage list.
//!    `dblocks ncm verify-bytes --dir <run>` recomputes all of it; editing
//!    any recorded file — or the manifest — breaks the chain. The manifest
//!    is written last, after every stage verified, so a crashed training
//!    run leaves no manifest and therefore no claim of integrity.
//!
//! Hashes here are tamper-*evidence*, not tamper-proofing against an
//! attacker who can rewrite the whole run directory and recompute the
//! chain: that would take a signature. What they guarantee is that any
//! single-file change, truncation, or swap after the run is detected and
//! named, which is the failure mode training pipelines actually have.

use crate::tokenizer::{Special, VOCAB_SIZE};
use anyhow::{ensure, Context as _, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};
use std::io::Read as _;
use std::path::{Path, PathBuf};

/// File name of the run manifest inside a byte-model run directory.
pub const MANIFEST_NAME: &str = "integrity.json";

/// The specials of the byte vocabulary, as a lexical codec records them.
pub fn byte_specials() -> super::instruction::SpecialTokens {
    super::instruction::SpecialTokens {
        bos: Special::Bos.id(),
        eos: Special::Eos.id(),
        pad: Special::Pad.id(),
    }
}

/// Whether `path` names a pre-tokenized byte corpus (little-endian `u16`
/// ids) rather than a raw byte file. This is the one classification the
/// whole pipeline depends on, so it is a function, not a convention left
/// to each caller: a `.corpus.bin` suffix means ids, anything else means
/// the file's bytes are the tokens.
pub fn is_pre_tokenized(path: &Path) -> bool {
    path.extension().is_some_and(|ext| ext == "bin")
        && path
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.ends_with(".corpus.bin"))
}

/// One input file of a byte corpus, as recorded in the manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ByteSourceRecord {
    /// The path as the user gave it.
    pub path: String,
    /// `raw-bytes` or `pre-tokenized`.
    pub kind: String,
    /// sha256 of the file's bytes.
    pub sha256: String,
    /// Bytes in the file.
    pub bytes: usize,
    /// Tokens this source contributed: file bytes plus BOS/EOS for a raw
    /// document, `bytes / 2` for a pre-tokenized corpus.
    pub tokens: usize,
}

/// What materialising a byte corpus produced.
#[derive(Debug, Clone)]
pub struct ByteCorpusRecord {
    pub sources: Vec<ByteSourceRecord>,
    /// Tokens in the derived corpus.
    pub tokens: usize,
    /// sha256 of the derived corpus file, re-read from disk after writing.
    pub corpus_sha256: String,
}

/// Encode one raw document: BOS, one token per byte, EOS.
pub fn encode_document_bytes(bytes: &[u8]) -> Vec<u16> {
    let mut ids = Vec::with_capacity(bytes.len() + 2);
    ids.push(Special::Bos.id());
    ids.extend(bytes.iter().map(|b| u16::from(*b)));
    ids.push(Special::Eos.id());
    ids
}

/// Decode every id of a pre-tokenized corpus file, refusing any id outside
/// the byte vocabulary. The refusal names the id and its position: a BPE
/// corpus fed here by mistake fails at the first id above 258 instead of
/// training on garbage.
fn read_pre_tokenized(path: &Path) -> Result<(Vec<u16>, String, usize)> {
    let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    ensure!(
        bytes.len().is_multiple_of(2),
        "{} is {} bytes, not a whole number of u16 byte tokens",
        path.display(),
        bytes.len()
    );
    let sha256 = hex(&Sha256::digest(&bytes));
    let ids: Vec<u16> = bytes
        .chunks_exact(2)
        .map(|pair| u16::from_le_bytes([pair[0], pair[1]]))
        .collect();
    if let Some((position, &id)) = ids
        .iter()
        .enumerate()
        .find(|(_, &id)| usize::from(id) >= VOCAB_SIZE)
    {
        anyhow::bail!(
            "{} holds token id {id} at position {position}, outside the byte vocabulary \
             of {VOCAB_SIZE}: a byte corpus holds raw bytes (ids 0..256) plus BOS/EOS/PAD \
             (256/257/258). Was a BPE corpus passed by mistake?",
            path.display()
        );
    }
    Ok((ids, sha256, bytes.len()))
}

/// Turn raw byte files (and/or pre-tokenized `.corpus.bin` files) into one
/// byte corpus at `out`, recording a sha256 per source and for the result.
///
/// Raw documents are framed `BOS … EOS` so document boundaries survive.
/// Pre-tokenized inputs are concatenated as they are. The corpus is held
/// in memory while encoding — the same trade
/// [`crate::corpus::TokenCorpus::tokenize_file`] makes — and the written
/// file is re-hashed from disk and compared before this returns, so a
/// short or torn write is refused here rather than trained on later.
pub fn materialize_byte_corpus(sources: &[PathBuf], out: &Path) -> Result<ByteCorpusRecord> {
    ensure!(
        !sources.is_empty(),
        "a byte corpus needs at least one --corpus file"
    );
    let mut ids: Vec<u16> = Vec::new();
    let mut records = Vec::with_capacity(sources.len());
    for source in sources {
        if is_pre_tokenized(source) {
            let (mut part, sha256, bytes) = read_pre_tokenized(source)?;
            let tokens = part.len();
            ids.append(&mut part);
            records.push(ByteSourceRecord {
                path: source.display().to_string(),
                kind: "pre-tokenized".to_string(),
                sha256,
                bytes,
                tokens,
            });
        } else {
            let bytes =
                std::fs::read(source).with_context(|| format!("read {}", source.display()))?;
            let sha256 = hex(&Sha256::digest(&bytes));
            let token_count = bytes.len() + 2;
            ids.extend(encode_document_bytes(&bytes));
            records.push(ByteSourceRecord {
                path: source.display().to_string(),
                kind: "raw-bytes".to_string(),
                sha256,
                bytes: bytes.len(),
                tokens: token_count,
            });
        }
    }
    ensure!(
        !ids.is_empty(),
        "the byte corpus is empty: no source contributed a token"
    );
    let expected: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
    crate::corpus::TokenCorpus::write(out, &ids)
        .with_context(|| format!("write byte corpus {}", out.display()))?;
    let corpus_sha256 = crate::checkpoint::file_sha256_hex(out)?;
    ensure!(
        corpus_sha256 == hex(&Sha256::digest(&expected)),
        "byte corpus {} changed between writing and re-reading: on-disk sha256 \
         {corpus_sha256} differs from the encoding just written",
        out.display()
    );
    Ok(ByteCorpusRecord {
        sources: records,
        tokens: ids.len(),
        corpus_sha256,
    })
}

/// Verify a derived byte corpus file: sha256, token count, and every id in
/// range, streamed so a large corpus is never resident twice. Returns the
/// token count actually read.
pub fn verify_byte_corpus_file(
    path: &Path,
    expected_sha256: &str,
    expected_tokens: usize,
) -> Result<usize> {
    let actual = crate::checkpoint::file_sha256_hex(path)?;
    ensure!(
        actual == expected_sha256,
        "byte corpus {} is corrupted or was replaced: sha256 {actual} does not \
         match the recorded {expected_sha256}",
        path.display()
    );
    let mut file = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut scratch = [0u8; 64 * 1024];
    let mut tokens = 0usize;
    let mut pending: Option<u8> = None;
    loop {
        let read = file
            .read(&mut scratch)
            .with_context(|| format!("read {}", path.display()))?;
        if read == 0 {
            break;
        }
        let mut bytes = &scratch[..read];
        if let Some(lo) = pending.take() {
            ensure!(!bytes.is_empty(), "{} ends mid-token", path.display());
            let id = u16::from_le_bytes([lo, bytes[0]]);
            ensure!(
                usize::from(id) < VOCAB_SIZE,
                "{} holds token id {id} at position {tokens}, outside the byte \
                 vocabulary of {VOCAB_SIZE}",
                path.display()
            );
            tokens += 1;
            bytes = &bytes[1..];
        }
        let whole = bytes.len() / 2;
        for pair in bytes[..whole * 2].chunks_exact(2) {
            let id = u16::from_le_bytes([pair[0], pair[1]]);
            ensure!(
                usize::from(id) < VOCAB_SIZE,
                "{} holds token id {id} at position {tokens}, outside the byte \
                 vocabulary of {VOCAB_SIZE}",
                path.display()
            );
            tokens += 1;
        }
        if bytes.len() % 2 == 1 {
            pending = Some(bytes[bytes.len() - 1]);
        }
    }
    ensure!(pending.is_none(), "{} ends mid-token", path.display());
    ensure!(
        tokens == expected_tokens,
        "{} holds {tokens} tokens, the manifest records {expected_tokens}",
        path.display()
    );
    Ok(tokens)
}

fn hex(digest: &[u8]) -> String {
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// The sample a byte run generated after training, when one was requested.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ByteSampleRecord {
    /// sha256 of the prompt's byte ids (empty prompt: sha256 of nothing).
    pub prompt_sha256: String,
    /// Prompt bytes fed to the generator.
    pub prompt_bytes: usize,
    /// sha256 of the generated token ids as little-endian `u16`.
    pub output_sha256: String,
    /// Generated tokens, specials included.
    pub output_tokens: usize,
    /// Level calls the generation took: `K`, one per concept level.
    pub level_calls: usize,
    /// Tokens in the finest level: bytes emitted by the final call.
    pub bytes_per_finest_call: usize,
}

/// sha256 of token ids in corpus-file encoding, the hash a sample records.
pub fn token_ids_sha256(ids: &[u16]) -> String {
    let bytes: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
    hex(&Sha256::digest(&bytes))
}

/// The tamper-evident record of one byte-model run: every stage's sha256,
/// chained. Written last by `train-bytes`, recomputed by `verify-bytes`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ByteRunManifest {
    /// Manifest format. Only 1 exists; anything else is refused.
    pub format: u32,
    /// Always the byte vocabulary size (259).
    pub vocab: usize,
    /// Byte window length `L` of the codec.
    pub seq_len: usize,
    /// Level lengths, coarse to fine.
    pub levels: Vec<usize>,
    /// `lexical` (finest codes are byte ids) or `vq`.
    pub codec_kind: String,
    pub sources: Vec<ByteSourceRecord>,
    /// Derived corpus, path as recorded (relative to the run directory
    /// when it lives inside it, so a run directory stays movable).
    pub corpus_path: String,
    pub corpus_sha256: String,
    pub corpus_tokens: usize,
    pub val_corpus_path: Option<String>,
    pub val_corpus_sha256: Option<String>,
    pub val_corpus_tokens: Option<usize>,
    pub tokenizer_checkpoint: String,
    pub tokenizer_sha256: String,
    pub codec_checkpoint: String,
    pub codec_sha256: String,
    pub generator_checkpoint: String,
    pub generator_sha256: String,
    /// The tokenizer sha256 the generator checkpoint itself records; must
    /// equal `codec_sha256`.
    pub generator_tokenizer_sha256: String,
    pub sample: Option<ByteSampleRecord>,
    /// sha256 over the canonical stage list; see [`Self::chain_text`].
    pub chain_sha256: String,
}

impl ByteRunManifest {
    /// The canonical text the chain hash covers: one `stage value` line
    /// per fact, in a fixed order, so the hash is reproducible by hand
    /// with `sha256sum` over the same lines.
    pub fn chain_text(&self) -> String {
        let mut out = format!(
            "format {}\nvocab {}\nseq_len {}\nlevels {}\ncodec_kind {}\n",
            self.format,
            self.vocab,
            self.seq_len,
            self.levels
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(","),
            self.codec_kind
        );
        for source in &self.sources {
            out.push_str(&format!(
                "source {} {} {} {} {}\n",
                source.path, source.kind, source.sha256, source.bytes, source.tokens
            ));
        }
        out.push_str(&format!(
            "corpus {} {} {}\n",
            self.corpus_path, self.corpus_sha256, self.corpus_tokens
        ));
        if let (Some(path), Some(sha), Some(tokens)) = (
            &self.val_corpus_path,
            &self.val_corpus_sha256,
            &self.val_corpus_tokens,
        ) {
            out.push_str(&format!("val_corpus {path} {sha} {tokens}\n"));
        }
        out.push_str(&format!(
            "tokenizer {} {}\ncodec {} {}\ncodec_checkpoint {}\ngenerator {} {}\ngenerator_tokenizer {}\n",
            self.tokenizer_checkpoint,
            self.tokenizer_sha256,
            self.codec_kind,
            self.codec_sha256,
            self.codec_checkpoint,
            self.generator_checkpoint,
            self.generator_sha256,
            self.generator_tokenizer_sha256
        ));
        match &self.sample {
            Some(sample) => out.push_str(&format!(
                "sample {} {} {} {} {} {}\n",
                sample.prompt_sha256,
                sample.prompt_bytes,
                sample.output_sha256,
                sample.output_tokens,
                sample.level_calls,
                sample.bytes_per_finest_call
            )),
            None => out.push_str("sample none\n"),
        }
        out
    }

    /// Recompute `chain_sha256` over [`Self::chain_text`].
    pub fn compute_chain(&self) -> String {
        hex(&Sha256::digest(self.chain_text().as_bytes()))
    }

    /// Seal the manifest: fill in the chain hash over its current facts.
    pub fn seal(&mut self) {
        self.chain_sha256 = self.compute_chain();
    }

    /// Refuse unless the recorded chain hash matches the facts.
    pub fn verify_chain(&self) -> Result<()> {
        ensure!(
            self.format == 1,
            "byte run manifest format {} is not understood (this build reads format 1)",
            self.format
        );
        ensure!(
            self.vocab == VOCAB_SIZE,
            "byte run manifest records a vocabulary of {}, a byte model has {}",
            self.vocab,
            VOCAB_SIZE
        );
        // The validation corpus is recorded as a triple (path, sha256,
        // tokens): all three present, or none. A partial triple would
        // otherwise fall through both the chain text and the file checks
        // below (`if let (Some, Some, Some)`) and silently exempt the
        // validation corpus from verification — exactly the file a run's
        // held-out numbers rest on.
        let val_present = [
            self.val_corpus_path.is_some(),
            self.val_corpus_sha256.is_some(),
            self.val_corpus_tokens.is_some(),
        ];
        ensure!(
            val_present.iter().all(|&present| present == val_present[0]),
            "byte run manifest records a partial validation corpus (val_corpus_path present: {}, \
             val_corpus_sha256 present: {}, val_corpus_tokens present: {}): the three fields \
             must be recorded together or not at all",
            val_present[0],
            val_present[1],
            val_present[2]
        );
        let computed = self.compute_chain();
        ensure!(
            computed == self.chain_sha256,
            "byte run manifest chain is broken: recomputed sha256 {computed} over \
             the recorded stage hashes differs from the recorded chain {} — the \
             manifest, or a file it names, was edited after the run",
            self.chain_sha256
        );
        Ok(())
    }
}

/// Resolve a path recorded in a manifest: absolute paths stand, relative
/// ones are taken against the run directory (then the working directory,
/// for user-supplied source paths recorded before the run directory was
/// known).
pub fn resolve_recorded(dir: &Path, recorded: &str) -> PathBuf {
    let path = Path::new(recorded);
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        let in_run = dir.join(path);
        if in_run.exists() {
            in_run
        } else {
            path.to_path_buf()
        }
    }
}

/// Verify one recorded file against its sha256, naming the stage.
fn verify_file_sha(path: &Path, expected: &str, stage: &str) -> Result<()> {
    ensure!(path.exists(), "{stage} file {} is missing", path.display());
    let actual = crate::checkpoint::file_sha256_hex(path)
        .with_context(|| format!("hash {stage} file {}", path.display()))?;
    ensure!(
        actual == expected,
        "{stage} file {} was replaced or corrupted: sha256 {actual} does not \
         match the recorded {expected}",
        path.display()
    );
    Ok(())
}

/// Verify a checkpoint file and its training-state sidecar: the recorded
/// file hash, then every file the sidecar itself records.
fn verify_checkpoint(path: &Path, expected_sha256: &str, stage: &str) -> Result<()> {
    verify_file_sha(path, expected_sha256, stage)?;
    let state = crate::checkpoint::TrainState::for_model(path)?.with_context(|| {
        format!(
            "{stage} checkpoint {} has no training-state sidecar",
            path.display()
        )
    })?;
    state
        .verify_files(&crate::checkpoint::TrainState::dir_for(path))
        .with_context(|| format!("{stage} checkpoint {}", path.display()))?;
    Ok(())
}

/// Verify everything a byte run manifest records that needs no backend:
/// the chain, every source file, the derived corpora (hash, count, id
/// range), and every checkpoint file plus its sidecar. The backend checks
/// — loading the codec and generator and binding their hashes — live in
/// `super::cli::verify_bytes`, which calls this first. Returns one line
/// per verified stage for the report.
pub fn verify_run_files(dir: &Path) -> Result<Vec<String>> {
    let manifest_path = dir.join(MANIFEST_NAME);
    ensure!(
        manifest_path.exists(),
        "no {} in {}: this is not a byte-model run directory (or the run never \
         finished — the manifest is written last)",
        MANIFEST_NAME,
        dir.display()
    );
    let text = std::fs::read_to_string(&manifest_path)
        .with_context(|| format!("read {}", manifest_path.display()))?;
    let manifest: ByteRunManifest = serde_json::from_str(&text)
        .with_context(|| format!("parse {}", manifest_path.display()))?;
    manifest.verify_chain()?;
    let mut lines = vec![format!(
        "chain ok: {}",
        manifest.chain_sha256.chars().take(16).collect::<String>()
    )];
    for source in &manifest.sources {
        let path = resolve_recorded(dir, &source.path);
        verify_file_sha(&path, &source.sha256, "source")?;
        let bytes = std::fs::metadata(&path)
            .with_context(|| format!("stat {}", path.display()))?
            .len() as usize;
        ensure!(
            bytes == source.bytes,
            "source {} is {bytes} bytes, the manifest records {}",
            path.display(),
            source.bytes
        );
        lines.push(format!(
            "source ok: {} ({} bytes, {} tokens, {})",
            source.path, source.bytes, source.tokens, source.kind
        ));
    }
    let corpus = resolve_recorded(dir, &manifest.corpus_path);
    verify_byte_corpus_file(&corpus, &manifest.corpus_sha256, manifest.corpus_tokens)?;
    lines.push(format!(
        "corpus ok: {} tokens, {} byte ids in range",
        manifest.corpus_tokens, manifest.vocab
    ));
    if let (Some(path), Some(sha), Some(tokens)) = (
        &manifest.val_corpus_path,
        &manifest.val_corpus_sha256,
        &manifest.val_corpus_tokens,
    ) {
        verify_byte_corpus_file(&resolve_recorded(dir, path), sha, *tokens)?;
        lines.push(format!("validation corpus ok: {tokens} tokens"));
    }
    verify_checkpoint(
        &resolve_recorded(dir, &manifest.tokenizer_checkpoint),
        &manifest.tokenizer_sha256,
        "tokenizer",
    )?;
    lines.push("tokenizer checkpoint ok: file and sidecar hashes match".to_string());
    verify_checkpoint(
        &resolve_recorded(dir, &manifest.codec_checkpoint),
        &manifest.codec_sha256,
        "codec",
    )?;
    lines.push(format!(
        "codec checkpoint ok: {} file and sidecar hashes match",
        manifest.codec_kind
    ));
    verify_checkpoint(
        &resolve_recorded(dir, &manifest.generator_checkpoint),
        &manifest.generator_sha256,
        "generator",
    )?;
    lines.push("generator checkpoint ok: file and sidecar hashes match".to_string());
    ensure!(
        manifest.generator_tokenizer_sha256 == manifest.codec_sha256,
        "generator records codec sha256 {} but the manifest's codec is {}: the \
         generator was not trained against this codec",
        manifest.generator_tokenizer_sha256,
        manifest.codec_sha256
    );
    lines.push("generator/codec binding ok: generator records this codec's sha256".to_string());
    Ok(lines)
}

/// Load a run manifest without verifying it (the CLI verifies, then reads
/// the facts it needs).
pub fn load_manifest(dir: &Path) -> Result<ByteRunManifest> {
    let path = dir.join(MANIFEST_NAME);
    let text =
        std::fs::read_to_string(&path).with_context(|| format!("read {}", path.display()))?;
    serde_json::from_str(&text).with_context(|| format!("parse {}", path.display()))
}

// ------------------------------------------------------------ certificates --

fn byte_cert(
    name: &'static str,
    theorem: &'static str,
    residual: f64,
    tolerance: f64,
) -> crate::verify::Certificate {
    crate::verify::Certificate {
        group: "ncm",
        name,
        theorem,
        residual,
        tolerance,
    }
}

/// Residual 0.0 iff byte encoding is the identity on every byte value and
/// frames documents exactly: for each of the 256 byte values, a document
/// holding that byte encodes to `[BOS, byte, EOS]`; a document holding all
/// 256 bytes round-trips through [`crate::tokenizer::ByteTokenizer`].
fn byte_encoding_residual() -> f64 {
    let tokenizer = crate::tokenizer::ByteTokenizer::new();
    let every_byte: Vec<u8> = (0u16..256).map(|b| u8::try_from(b).unwrap_or(0)).collect();
    let framed = encode_document_bytes(&every_byte);
    let identity = framed.len() == 258
        && framed.first() == Some(&Special::Bos.id())
        && framed.last() == Some(&Special::Eos.id())
        && framed[1..257]
            .iter()
            .enumerate()
            .all(|(i, &id)| id == u16::try_from(i).unwrap_or(u16::MAX));
    let round_trip = tokenizer.decode_bytes(&framed) == every_byte;
    let singletons = (0u16..256).all(|b| {
        let byte = u8::try_from(b).unwrap_or(0);
        encode_document_bytes(&[byte]) == vec![Special::Bos.id(), b, Special::Eos.id()]
    });
    f64::from(!(identity && round_trip && singletons))
}

/// A manifest builder with valid hashes over in-memory facts, for the
/// tamper certificate and the tests.
fn fixture_manifest() -> ByteRunManifest {
    let mut manifest = ByteRunManifest {
        format: 1,
        vocab: VOCAB_SIZE,
        seq_len: 4,
        levels: vec![1, 4],
        codec_kind: "lexical".to_string(),
        sources: vec![ByteSourceRecord {
            path: "doc.txt".to_string(),
            kind: "raw-bytes".to_string(),
            sha256: hex(&Sha256::digest(b"hello")),
            bytes: 5,
            tokens: 7,
        }],
        corpus_path: "corpus.bin".to_string(),
        corpus_sha256: hex(&Sha256::digest(b"corpus")),
        corpus_tokens: 7,
        val_corpus_path: None,
        val_corpus_sha256: None,
        val_corpus_tokens: None,
        tokenizer_checkpoint: "tokenizer/m.mpk".to_string(),
        tokenizer_sha256: hex(&Sha256::digest(b"tokenizer")),
        codec_checkpoint: "lexical-codec/m.mpk".to_string(),
        codec_sha256: hex(&Sha256::digest(b"codec")),
        generator_checkpoint: "generator/m.mpk".to_string(),
        generator_sha256: hex(&Sha256::digest(b"generator")),
        generator_tokenizer_sha256: hex(&Sha256::digest(b"codec")),
        sample: None,
        chain_sha256: String::new(),
    };
    manifest.seal();
    manifest
}

/// Residual 0.0 iff the sealed fixture manifest verifies, and tampering
/// with any single recorded fact — a source hash, the corpus hash, a
/// checkpoint hash, the sample, or half the validation-corpus triple —
/// breaks the chain or is refused outright.
fn tamper_chain_residual() -> f64 {
    let sealed = fixture_manifest();
    if sealed.verify_chain().is_err() {
        return 1.0;
    }
    let mut detected = true;
    let mut by_source = sealed.clone();
    by_source.sources[0].sha256 = hex(&Sha256::digest(b"hellp"));
    detected = detected && by_source.verify_chain().is_err();
    let mut by_corpus = sealed.clone();
    by_corpus.corpus_sha256 = hex(&Sha256::digest(b"corpxs"));
    detected = detected && by_corpus.verify_chain().is_err();
    let mut by_codec = sealed.clone();
    by_codec.codec_sha256 = hex(&Sha256::digest(b"codex"));
    detected = detected && by_codec.verify_chain().is_err();
    let mut by_level = sealed.clone();
    by_level.levels = vec![2, 4];
    detected = detected && by_level.verify_chain().is_err();
    // A partial validation-corpus triple is refused even after re-sealing:
    // the chain text and the file checks both key on the full triple, so
    // half a record would otherwise exempt that corpus from verification.
    let mut partial_val = sealed.clone();
    partial_val.val_corpus_path = Some("val.bin".to_string());
    partial_val.seal();
    detected = detected && partial_val.verify_chain().is_err();
    let mut recovered = sealed.clone();
    recovered.corpus_sha256 = hex(&Sha256::digest(b"corpxs"));
    recovered.seal();
    // Re-sealing a tampered manifest makes it self-consistent again, which
    // is exactly why the corpus hash is also checked against the file on
    // disk in verify_run_files: the chain binds the manifest to itself,
    // the file hashes bind it to the run.
    detected = detected && recovered.verify_chain().is_ok();
    f64::from(!detected)
}

/// The byte-model certificates for `dblocks verify` (group `ncm`).
pub fn certificate_checks() -> Result<Vec<crate::verify::Certificate>> {
    Ok(vec![
        byte_cert(
            "byte_encoding_is_the_identity_on_every_byte",
            "Byte corpus encoding maps byte b to token id b for all 256 values \
             (0x00 and 0xFF included), frames each raw document BOS..EOS, and \
             round-trips through the byte tokenizer: the sequence length of a \
             byte NCM window is a byte count.",
            byte_encoding_residual(),
            0.0,
        ),
        byte_cert(
            "byte_run_manifest_detects_tampering",
            "A sealed byte-run manifest verifies exactly, and changing any one \
             recorded stage hash (source, corpus, codec, level schedule) makes \
             the recomputed chain differ from the recorded chain_sha256.",
            tamper_chain_residual(),
            0.0,
        ),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> Result<PathBuf> {
        let dir =
            std::env::temp_dir().join(format!("dblocks-byte-model-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        Ok(dir)
    }

    #[test]
    fn every_byte_value_is_its_own_token() -> Result<()> {
        let all: Vec<u8> = (0u16..256).map(|b| u8::try_from(b).unwrap_or(0)).collect();
        let ids = encode_document_bytes(&all);
        assert_eq!(ids.len(), 258, "BOS + 256 bytes + EOS");
        assert_eq!(ids[0], 256);
        assert_eq!(ids[257], 257);
        for (byte, &id) in all.iter().zip(&ids[1..257]) {
            assert_eq!(id, u16::from(*byte), "byte {byte} must be token {byte}");
        }
        assert_eq!(
            crate::tokenizer::ByteTokenizer::new().decode_bytes(&ids),
            all
        );
        assert_eq!(byte_specials().pad, 258);
        Ok(())
    }

    #[test]
    fn materialize_frames_raw_documents_and_hashes_them() -> Result<()> {
        let dir = scratch("materialize")?;
        let a = dir.join("a.txt");
        let b = dir.join("b.bin");
        std::fs::write(&a, b"hi")?;
        std::fs::write(&b, [0u8, 255, 10])?;
        let out = dir.join("corpus.bin");
        let record = materialize_byte_corpus(&[a.clone(), b.clone()], &out)?;
        assert_eq!(record.tokens, 4 + 5, "two framed documents");
        assert_eq!(record.sources.len(), 2);
        assert_eq!(record.sources[0].kind, "raw-bytes");
        assert_eq!(record.sources[1].tokens, 5);
        let corpus = crate::corpus::TokenCorpus::in_memory(&out)?;
        assert_eq!(corpus.len(), 9);
        let mut resident = crate::corpus::TokenCorpus::in_memory(&out)?;
        let ids = resident.window(0, 9)?;
        assert_eq!(ids, vec![256, 104, 105, 257, 256, 0, 255, 10, 257]);
        verify_byte_corpus_file(&out, &record.corpus_sha256, record.tokens)?;
        // A flipped byte in the derived corpus is refused by hash.
        let mut bytes = std::fs::read(&out)?;
        if let Some(first) = bytes.first_mut() {
            *first ^= 0xFF;
        }
        std::fs::write(&out, &bytes)?;
        assert!(verify_byte_corpus_file(&out, &record.corpus_sha256, record.tokens).is_err());
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn pre_tokenized_corpus_is_range_checked() -> Result<()> {
        let dir = scratch("pretokenized")?;
        let good = dir.join("good.corpus.bin");
        crate::corpus::TokenCorpus::write(&good, &[256, 65, 257])?;
        let record = materialize_byte_corpus(&[good], &dir.join("out.bin"))?;
        assert_eq!(record.sources[0].kind, "pre-tokenized");
        assert_eq!(record.tokens, 3);
        let bad = dir.join("bad.corpus.bin");
        crate::corpus::TokenCorpus::write(&bad, &[65, 999])?;
        let err = materialize_byte_corpus(&[bad], &dir.join("out2.bin"))
            .err()
            .with_context(|| "a BPE id in a byte corpus must be refused")?;
        assert!(err.to_string().contains("999"), "error names the id: {err}");
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn manifest_chain_seals_and_detects_edits() -> Result<()> {
        let manifest = fixture_manifest();
        manifest.verify_chain()?;
        let mut edited = manifest.clone();
        edited.generator_sha256 = hex(&Sha256::digest(b"generatoR"));
        assert!(
            edited.verify_chain().is_err(),
            "one edited hash must break the chain"
        );
        let mut edited_levels = manifest.clone();
        edited_levels.seq_len = 8;
        assert!(edited_levels.verify_chain().is_err());
        Ok(())
    }

    #[test]
    fn certificates_hold() -> Result<()> {
        for certificate in certificate_checks()? {
            assert!(
                certificate.passed(),
                "{} residual {} exceeds {}",
                certificate.name,
                certificate.residual,
                certificate.tolerance
            );
        }
        Ok(())
    }
}
