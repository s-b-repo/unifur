"""Certify a legacy lexical codec and add native metadata without rewriting weights."""

from argparse import ArgumentParser
import json
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

import msgpack
import numpy as np

from datasets import file_digest, write_json


def tensor(parameter):
    record = parameter["param"]
    if record["dtype"] != "F32":
        raise ValueError("lexical attestation needs float32 weights")
    array = np.frombuffer(record["bytes"], dtype="<f4").reshape(record["shape"]).astype(np.float64)
    if not np.isfinite(array).all():
        raise ValueError("codec contains a non-finite tensor")
    return array


def bound_codebook(level, epsilon):
    masses = tensor(level["cluster_size"])
    total = masses.sum()
    adjusted = (masses + epsilon) / (total + masses.size * epsilon) * total
    if not np.all(adjusted > 0):
        raise ValueError("codec contains invalid codebook counts")
    return tensor(level["embed_sum"]) / adjusted[:, None]


def verify(model, config):
    embedding = tensor(model["token_embedding"]["weight"])
    codebook = bound_codebook(model["levels"][-1], config["ema_epsilon"])
    vocab, width = embedding.shape
    if vocab != config["vocab"] or config["codebook_size"] != vocab or not np.array_equal(embedding, codebook):
        raise ValueError("finest code vectors must be the token embeddings in vocabulary order")
    if (config["encoder_blocks"] or config["decoder_blocks"] or model["encoder"] or model["decoder"]
            or np.any(tensor(model["encoder_positions"])) or np.any(tensor(model["decoder_positions"]))):
        raise ValueError("legacy codec must have identity encoder geometry and no decoder blocks")
    fine_lift = model["levels"][-1]["lift"]
    if np.any(tensor(fine_lift["weight"])) or np.any(tensor(fine_lift["bias"])):
        raise ValueError("finest level must contribute its vocabulary vector directly")

    head = tensor(model["head"]["weight"])
    bias = tensor(model["head"]["bias"])
    norms = np.linalg.norm(embedding, axis=1)
    classifier_norms = np.linalg.norm(head, axis=0)
    if not np.all(norms > 0) or not np.all(classifier_norms > 0):
        raise ValueError("lexical vectors and classifier columns must have positive norms")
    coarse = sum(float(np.linalg.norm(
        bound_codebook(level, config["ema_epsilon"]) @ (np.eye(width) + tensor(level["lift"]["weight"]))
        + tensor(level["lift"]["bias"]), axis=1).max()) for level in model["levels"][:-1])

    # A coarse perturbation of norm at most c changes the difference between
    # logits i and j by at most c times the distance between classifier columns.
    minimum = float("inf")
    for start in range(0, vocab, 128):
        end = min(start + 128, vocab)
        local = np.arange(end - start)
        own = np.arange(start, end)
        logits = embedding[start:end] @ head + bias
        differences = logits[local, own, None] - logits
        distances_squared = (classifier_norms[start:end, None] ** 2 + classifier_norms[None, :] ** 2
                             - 2 * (head[:, start:end].T @ head))
        margin = differences - coarse * np.sqrt(np.maximum(distances_squared, 0))
        margin[local, own] = np.inf
        minimum = min(minimum, float(margin.min()))
    if not np.isfinite(minimum) or minimum <= 1e-4:
        raise ValueError("encoder vocabulary does not have a verified decoder margin under every coarse prefix")
    return {"vocabulary_size": vocab, "maximum_coarse_norm": coarse, "minimum_decoder_margin": minimum}


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("checkpoint", "pack", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out must be a fresh directory")

    manifest = json.loads((args.pack / "manifest.json").read_text(encoding="utf-8"))
    if file_digest(args.pack / "tokenizer.json") != manifest["tokenizer_sha256"]:
        raise ValueError("BPE vocabulary does not match the pack manifest")
    state = json.loads((args.checkpoint.with_suffix(".state") / "state.json").read_text(encoding="utf-8"))
    digest = file_digest(args.checkpoint)
    if state["kind"] != "ncm-tokenizer" or state["model"]["sha256"] != digest or state.get("optimizer"):
        raise ValueError("source must be a frozen codec with verified weights")
    config = state["config"]["tokenizer"]
    if config.get("lexical") or config["vocab"] != manifest["vocab_size"]:
        raise ValueError("source must be an unmarked codec with the pack vocabulary size")
    if config["schedule"]["lengths"][-1] != manifest["response_width_tokens"]:
        raise ValueError("source codec response length differs from the pack")
    special = manifest["special_ids"]
    if set(special) != {"bos", "eos", "pad"} or len(set(special.values())) != 3 or any(
        type(value) is not int or not 0 <= value < config["vocab"] for value in special.values()
    ):
        raise ValueError("pack special token IDs are invalid")

    proof = verify(msgpack.unpackb(args.checkpoint.read_bytes())["item"], config)
    config["lexical"] = special
    state["extras"]["legacy_lexical_attestation"] = proof
    state["extras"]["vocabulary_sha256"] = manifest["tokenizer_sha256"]
    target = args.out.resolve() / args.checkpoint.name
    state["model"]["path"] = str(target)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".ncm-attest-", dir=args.out.parent) as directory:
        stage = Path(directory) / "codec"
        stage.mkdir()
        weights = stage / target.name
        copy2(args.checkpoint, weights)
        if file_digest(weights) != digest:
            raise ValueError("codec weights changed during the copy")
        sidecar = weights.with_suffix(".state")
        sidecar.mkdir()
        write_json(sidecar / "state.json", state)
        stage.rename(args.out)
    print(target)


if __name__ == "__main__":
    main()
