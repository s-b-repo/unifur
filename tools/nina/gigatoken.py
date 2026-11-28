"""Fit a compact BPE vocabulary and encode training records with Gigatoken."""

import json
import os
from pathlib import Path
import subprocess
import tempfile


CONTROL_TOKENS = ("<|nina_bos|>", "<|nina_eos|>", "<|nina_pad|>")
BOS, EOS, PAD = range(len(CONTROL_TOKENS))
DEFAULT_VOCAB_SIZE = 2048


def fit_tokenizer(texts, output, vocab_size=DEFAULT_VOCAB_SIZE):
    """Fit on training text and atomically save a portable ByteLevel BPE tokenizer."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    if not 256 + len(CONTROL_TOKENS) <= vocab_size <= 65_536:
        raise ValueError("BPE vocab size must include all 256 bytes and three controls and fit in u16")
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator(texts, trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=list(CONTROL_TOKENS),
        show_progress=False,
    ))
    spec = json.loads(tokenizer.to_str())
    vocabulary = spec["model"]["vocab"]
    if any(vocabulary.get(token) != index for index, token in enumerate(CONTROL_TOKENS)):
        raise RuntimeError("BPE control IDs differ from the corpus format")
    # The packer appends controls directly. A literal marker in a user prompt
    # or a document must remain ordinary text when it is encoded.
    spec["added_tokens"] = []
    output = Path(output)
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        pending = Path(directory) / output.name
        pending.write_text(json.dumps(spec, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(pending, output)
    return len(vocabulary)


class Gigatoken:
    """Batch encode and decode through the vendored Rust worker."""

    def __init__(self, binary, tokenizer, workers=1):
        if workers < 1:
            raise ValueError("Gigatoken needs at least one worker")
        self.command = [str(Path(binary).resolve()), str(Path(tokenizer).resolve()), str(workers)]
        self.process = None

    def __enter__(self):
        self.process = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        text=True, encoding="utf-8")
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        process = self.process
        self.process = None
        process.stdin.close()
        process.stdout.close()
        if process.wait() and exc_type is None:
            raise RuntimeError(f"Gigatoken worker exited {process.returncode}")

    def _request(self, operation, batch):
        process = self.process
        if process is None:
            raise RuntimeError("use Gigatoken as a context manager")
        rows = list(batch)
        process.stdin.write(json.dumps({operation: rows}, ensure_ascii=False) + "\n")
        process.stdin.flush()
        reply = process.stdout.readline()
        if not reply:
            raise RuntimeError(f"Gigatoken worker exited without a {operation} response")
        result = json.loads(reply)
        if len(result) != len(rows):
            raise RuntimeError(f"Gigatoken returned a partial {operation} response")
        return result

    def encode_batch(self, texts):
        return self._request("encode", texts)

    def decode_batch(self, rows):
        return self._request("decode", rows)
