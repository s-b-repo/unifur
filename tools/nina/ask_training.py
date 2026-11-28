"""Ask a finished native NCM training run a question using its pinned BPE vocabulary."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

if __package__:
    from .datasets import file_digest
    from .gigatoken import Gigatoken
    from .numeric_adapter import NumericAdapter
    from .pack_training import frame
else:
    from datasets import file_digest
    from gigatoken import Gigatoken
    from numeric_adapter import NumericAdapter
    from pack_training import frame


ROOT = Path(__file__).resolve().parents[2]
NATIVE_FAMILY = "native NCM generation"
COMPUTATION = re.compile(
    r"^NFE (?P<level_calls>\d+) level calls per sample \(K = (?P<levels>\d+)\), "
    r"\d+ total over 1 sample\(s\); trunk evaluations (?P<trunk_evaluations>\d+); "
    r"position-steps (?P<position_steps>\d+) of budget (?P<position_budget>\d+) "
    r"\(\d+ crystallised\); codec reconstruct (?P<codec_reconstructions>\d+) decode (?P<codec_decodes>\d+)$",
    re.MULTILINE,
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_digest(path, expected):
    actual = file_digest(path)
    if actual != expected:
        raise ValueError(f"{path} differs from the training run")
    return actual


def load_checkpoint(run, saved_path, kind, step):
    path = run / kind / Path(saved_path).name
    state = read_json(path.with_suffix(".state") / "state.json")
    if state["kind"] != kind or state["step"] != step:
        raise ValueError(f"{path} does not record the expected {kind} step {step}")
    return path, verify_digest(path, state["model"]["sha256"]), state


class NativeNina:
    def __init__(self, run, *, data=None, binary, encoder):
        status = read_json(run / "status.json")
        if status["phase"] != "finished" or "error" in status:
            raise ValueError(f"training run is in {status['phase']}, expected a completed review")
        recipe = read_json(run / "recipe.json")
        self.step = recipe["generator_steps"]
        self.post_steps = 0
        self.numeric_adapter = None
        self.numeric_adapter_hash = recipe.get("numeric_adapter_sha256")
        self.threads = recipe["threads"]
        if status["generator_steps"] != self.step:
            raise ValueError("training status and recipe disagree on the generator step")
        self.manifest = (data or Path(recipe["data"])) / "manifest.json"
        verify_digest(self.manifest, recipe["data_manifest_sha256"])
        manifest = read_json(self.manifest)
        self.vocabulary = self.manifest.with_name("tokenizer.json")
        self.vocab = manifest["vocab_size"]
        self.prompt_width = manifest["prompt_width_tokens"]
        self.response_width = manifest["response_width_tokens"]
        self.specials = manifest["special_ids"]
        if (manifest["tokenizer_sha256"] != recipe["bpe_sha256"]
                or manifest["gigatoken_sha256"] != recipe["encoder_sha256"]
                or self.prompt_width != recipe["generator"]["prompt_len"]
                or self.specials["pad"] != recipe["generator"]["pad_id"]
                or self.response_width != recipe["codec"]["schedule"]["lengths"][-1]
                or self.vocab != recipe["codec"]["vocab"]):
            raise ValueError("pack manifest does not match the training recipe")
        self.binary = binary
        self.encoder = encoder
        bpe_sha = verify_digest(self.vocabulary, recipe["bpe_sha256"])
        verify_digest(binary, recipe["binary_sha256"])
        verify_digest(encoder, recipe["encoder_sha256"])
        self.codec, codec_sha, _ = load_checkpoint(run, status["codec"], "ncm-tokenizer", recipe["codec_steps"])
        self.generator, generator_sha, generator_state = load_checkpoint(
            run, status["generator"], "ncm-generator", self.step,
        )
        if generator_state["extras"]["tokenizer_sha256"] != codec_sha:
            raise ValueError("generator was trained against a different codec")
        self.sha256 = {"codec": codec_sha, "generator": generator_sha, "bpe": bpe_sha}
        self.review_sha256 = {
            "codec": codec_sha, "generator": generator_sha, "vocabulary": bpe_sha,
            "manifest": recipe["data_manifest_sha256"], "runtime": recipe["binary_sha256"],
            "encoder": recipe["encoder_sha256"], "heldout": manifest["records_hashes"]["test.jsonl"],
        }

    @classmethod
    def from_bundle(cls, directory):
        nina = cls(directory, data=directory / "data", binary=directory / "dblocks", encoder=directory / "giga_jsonl")
        adapter = directory / "numeric-adapter.json"
        if nina.numeric_adapter_hash is not None:
            verify_digest(adapter, nina.numeric_adapter_hash)
            nina.use_numeric_adapter(adapter)
        return nina

    def use_numeric_adapter(self, path):
        self.numeric_adapter = NumericAdapter(path, self.sha256["generator"])

    def use_post_training(self, directory):
        status = read_json(directory / "status.json")
        recipe = read_json(directory / "recipe.json")
        if (status["phase"] != "finished" or "error" in status
                or recipe["baseline_sha256"] != self.sha256["generator"]
                or recipe["codec_sha256"] != self.sha256["codec"]
                or recipe["runtime_sha256"] != self.review_sha256["runtime"]
                or recipe["encoder_sha256"] != self.review_sha256["encoder"]):
            raise ValueError("post-training must be finished and match the chosen baseline")
        post_steps = status["post_training_steps"]
        if post_steps != recipe["steps"]:
            raise ValueError("post-training status and recipe disagree on the generator step")
        path, digest, state = load_checkpoint(directory, status["generator"], "ncm-generator", post_steps)
        if state["extras"]["tokenizer_sha256"] != self.sha256["codec"]:
            raise ValueError("post-trained generator uses a different codec")
        self.generator, self.post_steps = path, post_steps
        self.sha256["generator"] = digest
        self.numeric_adapter = None

    def encode(self, tokenizer, question, evidence):
        [prompt] = tokenizer.encode_batch([frame({"prompt": question})])
        if len(prompt) > self.prompt_width:
            raise ValueError(f"framed question uses {len(prompt)} tokens, limit is {self.prompt_width}")
        used = []
        for index, passage in enumerate(evidence):
            [candidate] = tokenizer.encode_batch([frame({
                "prompt": question, "evidence": [*(evidence[item] for item in used), passage],
            })])
            if len(candidate) <= self.prompt_width:
                prompt = candidate
                used.append(index)
        if not prompt or any(token in self.specials.values() or not 0 <= token < self.vocab for token in prompt):
            raise ValueError("the encoded prompt contains an invalid token")
        return prompt, used

    def generate(self, prompt, threads, timeout):
        with tempfile.TemporaryDirectory(prefix="nina-ask-") as directory:
            source, destination = (Path(directory) / name for name in ("prompt.json", "answer.json"))
            source.write_text(json.dumps(prompt), encoding="utf-8")
            env = {**os.environ, "RAYON_NUM_THREADS": str(threads), "MATMUL_NUM_THREADS": str(threads)}
            try:
                result = subprocess.run(
                    [self.binary, "ncm", "generate", "--tokenizer", self.codec, "--generator", self.generator,
                     "--prompt-token-ids", source, "--token-ids-json", destination,
                     "--temperature", "0", "--token-temperature", "0"],
                    env=env, check=True, capture_output=True, text=True, timeout=timeout,
                )
            except subprocess.CalledProcessError as error:
                raise RuntimeError(error.stderr.strip() or str(error)) from error
            except subprocess.TimeoutExpired as error:
                raise RuntimeError(f"native generation exceeded {timeout} seconds") from error
            rows = read_json(destination)
        if len(rows) != 1 or len(rows[0]) != self.response_width:
            raise RuntimeError("native generation returned an unexpected token array shape")
        tokens = rows[0]
        if any(type(token) is not int or not 0 <= token < self.vocab for token in tokens):
            raise RuntimeError("native generation returned an out-of-range token")
        match = COMPUTATION.search(result.stdout)
        if match is None:
            raise RuntimeError("the native generation report did not contain its computation counters")
        return tokens, {key: int(value) for key, value in match.groupdict().items()}

    def ask(self, question, *, evidence=(), threads=None, timeout=90, max_tokens=None):
        question = question.strip()
        if not question:
            raise ValueError("a question is required")
        if max_tokens is not None and max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        with Gigatoken(self.encoder, self.vocabulary) as tokenizer:
            prompt, used = self.encode(tokenizer, question, evidence)
            eos = self.specials["eos"]
            tokens = (self.numeric_adapter.token_ids(question, tokenizer, self.response_width, self.vocab, self.specials)
                      if self.numeric_adapter is not None and not evidence else None)
            if tokens is None:
                tokens, generation = self.generate(prompt, threads or self.threads, timeout)
                response_source = "native_ncm"
            else:
                generation = dict.fromkeys(COMPUTATION.groupindex, 0)
                response_source = "calculation_adapter"
            stop = tokens.index(eos) if eos in tokens else len(tokens)
            visible = tokens[:stop][:max_tokens]
            answer, issue = None, None
            if any(token in self.specials.values() for token in visible):
                issue = "unexpected_special_token"
            else:
                [decoded] = tokenizer.decode_batch([visible])
                if "\ufffd" in decoded:
                    issue = "unicode_replacement_character"
                elif not decoded.strip():
                    issue = "empty_generation"
                else:
                    answer = decoded
        terminated = stop < len(tokens)
        return {
            "question": question, "text": answer, "issue": issue,
            "checkpoint_step": self.post_steps or self.step, "baseline_steps": self.step,
            "post_training_steps": self.post_steps, "prompt_tokens": len(prompt), "response_tokens": len(visible),
            "terminated": terminated, "finish_reason": "stop" if terminated and len(visible) == stop else "length",
            "evidence_indices": used, "generation": generation, "sha256": self.sha256,
            "response_source": response_source,
        }


def ask(args):
    question = sys.stdin.read() if args.question == "-" else args.question
    nina = (NativeNina.from_bundle(args.bundle) if args.bundle is not None
            else NativeNina(args.run, data=args.data, binary=args.binary, encoder=args.encoder))
    if args.post_run:
        nina.use_post_training(args.post_run)
    if args.numeric_adapter:
        nina.use_numeric_adapter(args.numeric_adapter)
    return nina.ask(question, threads=args.threads, timeout=args.timeout, max_tokens=args.max_tokens)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", help="question text, or - to read a question from stdin")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--bundle", type=Path, help="use a self-contained native inference bundle")
    source.add_argument("--run", type=Path)
    parser.add_argument("--post-run", type=Path, help="use a completed continuation of the baseline")
    parser.add_argument("--numeric-adapter", type=Path, help="use a calculation adapter fitted for the chosen generator")
    parser.add_argument("--data", type=Path, help="override the pack path saved by the run")
    parser.add_argument("--binary", type=Path, default=ROOT / "target/release/dblocks")
    parser.add_argument("--encoder", type=Path, help="Gigatoken executable for an unbundled run")
    parser.add_argument("--threads", type=int, help="override the decoding thread count saved by the run")
    parser.add_argument("--timeout", type=int, default=90, help="native generation timeout in seconds")
    parser.add_argument("--max-tokens", type=int, help="limit returned BPE tokens")
    args = parser.parse_args()
    if args.run is not None and args.encoder is None:
        parser.error("--run requires --encoder")
    if args.timeout < 1 or (args.threads is not None and args.threads < 1):
        parser.error("timeout and threads must be positive")
    try:
        print(json.dumps(ask(args), ensure_ascii=False, indent=2))
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
