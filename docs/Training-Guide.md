# Training Guide

Everything `dblocks train` can do, and how to read what it reports.

## Native Nina workers

Nina's NCM codec and concept-field generator train in two stages. The
generator's level update combines vector refinement and geometric metric
scoring before it commits NCM codes. Keep the codec and generator state
sidecars together for reproducible inference and resume.

The November 2026 training branch contains the Geometry3K and CIFAR-100
pilots plus the GitHub worker for the long-answer recipe. Use the public
preflight to build both backends, train small public examples, and reload the
two native checkpoints. Profile the 4B shape on a registered discrete
accelerator worker before starting a corpus-scale run.
[Worker workflow](https://github.com/s-b-repo/unifur/blob/training/model-matrix/.github/workflows/nina-worker.yml)

In the integrated workspace, the [Nina runbook](../../nina-local/README.md)
tracks data, commands and measured results. The direct Omni route reads
Subnext evidence outside the model and supplies one bounded prompt to
Unifur. The generator retains request-local latent thinking.

### Required checks for new Nina checkpoints

Train codecs for fixed-width padded Nina text packs with `--recon-pad-id`
set from the corpus manifest, `--recon-pad-weight 0.05`, and
`--balance-recon-padding`. PAD and EOS use distinct IDs. Content and EOS
share the visible-token loss mass. Padding receives at most 5% of that mass
regardless of the response length. Use the original objective when reproducing
an existing checkpoint.

Qualify reconstruction on the validation split with reference tokens as
input. Record exact matches through EOS, the first EOS position, invalid
controls before EOS, and content accuracy excluding trailing PAD. Break
the results down by field and answer length. Keep native loss and
per-level code usage as diagnostics.

Freeze the qualified codec and pin its digest. Match the validation sample,
seed, update budget, and decoding settings when comparing the generator
with and without its own predicted lower-level codes as training
conditioning. On aligned records, `--target-pad-budget 0.05` caps the total
weight of PAD-only concept windows per answer. Run greedy decoding with the
real prompt, a same-domain prompt for a different answer, and a blank prompt.
Use this comparison to
check prompt dependence and report improvements to actual answers.

For a greedy conditioning comparison, `ncm train --rollout-probability 0.5`
uses the model's committed coarser predictions on half the batches. The
other batches use the configured corruption process. For aligned responses,
`--decoded-token-weight 0.5` adds token cross-entropy at the finest level.
The forward pass decodes hard codes with the frozen codec and backpropagates
through a soft code mixture. Use the same frozen codec, warm-start weights,
seed, batch size, and `--paired-batch-sampling` when comparing these settings.
Compare free-running accuracy alongside the training loss.

Use `examples/ncm_decoder_tune.rs` to test decoder-only repair. Supply
`train.codec.bin` for reference reconstructions or add `--generator` and
supply `train.aligned.bin` to alternate reference codes with greedy codes
from the frozen generator. Compare the codec's encoder, codebook, and lift
tensors before and after. Then measure both reference reconstruction and
free-running output using the same generator weights. Preserve the original
generator and codec pair for the comparison.

`examples/ncm_sequence_tune.rs` measures where a free-running generator
loses an answer. Run it with `--probe-cases` and the validation aligned
stream to report exact reconstruction when successively more coarser
levels come from the reference encoding. A run on the training aligned
stream with `--steps` backpropagates answer-token error through the complete
greedy prediction using a straight-through gradient. The codec stays frozen.
Use `--resume` with a saved generator state and the original training
arguments, then compare the candidate against its warm start on validation.
Use `--finest-residual` to run a separate comparison. It generates the
coarser codes greedily and supervises each finest position using the lifted
code closest to the target latent minus the generated prefix. It also scores
the decoded answer tokens. Select checkpoints on free-running validation
and the prompt controls above.

The demo's lexical codec experiment assigns one finest-level code to each
vocabulary ID, bounds the combined contribution of the coarser lifts, and
uses the vocabulary vectors as the decoder head. Verify every vocabulary
ID and the full validation split through native reconstruction before
training the paired generator. A changed finest-level code assignment
requires training a new generator. Use free-running and swapped-prompt
results to measure the generator separately from reconstruction.

For a lexical checkpoint, `ncm_sequence_tune --negative-prompts` accepts a
second stream with one prompt-width row per aligned training record. Pair
each question with a similar training question that requires a different
answer. The loss scores the correct response under both prompts after each
has produced its own greedy coarser codes. Select using free-running
validation and keep the independent test split out of prompt matching.
Select on validation, then score the fixed candidate on independent test
data. Record the pinned recipe and verify checkpoint resume before promotion.

### Native instruction training recipe

`dblocks ncm recipe` reads the checksummed BPE pack and a versioned JSON recipe.
It trains a residual-VQ codec with a bounded projection loss, converts the finest
level to token IDs, and checks reference reconstruction before using the frozen
codec for supervised training. The final concept loss also uses bounded row
projections. Supervision caps total padding mass per answer,
reserves half the level loss for the finest level, and uses greedy predicted
coarse codes on half the batches by default. A separate `policy` object enables
grouped rollouts and clipped policy updates. Equal rewards in a group contribute
zero advantage. Rerunning the recipe resumes from the saved optimizer state.

```sh
dblocks=./target/release/dblocks
pack=/path/to/bpe-pack
run=data/nina-native
printf '%s\n' '{"version":1}' > nina-recipe.json
"$dblocks" ncm recipe --config nina-recipe.json --pack "$pack" --out "$run"
codec=$(jq -r .tokenizer "$run/status.json")
generator=$(jq -r .supervised_generator "$run/status.json")
"$dblocks" ncm evaluate --pack "$pack" --tokenizer "$codec" --generator "$generator" --diagnostics
"$dblocks" ncm evaluate --pack "$pack" --tokenizer "$codec" --generator "$generator" --split test
"$dblocks" ncm generate --pack "$pack" --tokenizer "$codec" --generator "$generator" --prompt 'What keeps planets in orbit?'
```

`ncm evaluate --codec-only` reports exact reference reconstruction. With a
generator, the diagnostics report compares free generation with the reference
coarse codes and with rotated prompts. Pass the exact generator checkpoint
selected on validation when scoring the test split. Lexical greedy generation
emits content followed by EOS. Use `--framed` when the text already has the
pack's question and answer framing.

Packed greedy generation computes answers directly for recognized coordinate
geometry, file permission, IPv4 subnet, resource accounting, defensive policy,
and assessment record questions. The last two use the values and rules in the
prompt. Assessment results describe evidence completeness for human review.
Other prompts use the trained generator. Evaluation reports the deployed
score as `generator`, the raw model score as `generator_neural_only`, and
coverage and accuracy by calculation under `exact_solver`. Use `--neural-only`
to score or generate with the model alone.

The lower-level controls are `ncm tokenizer train --balance-recon-padding
--loss-chunk-rows`, `ncm tokenizer lexicalize --pack`, and `ncm train --target-pad-budget
--finest-loss-share --rollout-probability --loss-chunk-rows`. `ncm policy-train` also accepts a
supervised checkpoint directly and supports `--stop-after` for a resume check.

New supervised runs verify candidate weights and AdamW moments before
accepting an update. The default is three retries with a learning-rate
multiplier of 0.5. A
rejected optimizer candidate is retried with the same gradients and a smaller
learning rate. A rejected forward or backward pass replays the same training
rows. If all attempts fail, the trainer saves the last accepted state and
returns an error at the failing step. Add `--max-batch-loss-increase 0.01`
to also check clean teacher-forced cross-entropy on the same training rows
before and after the update. Held-out free generation is still the accuracy
check for a candidate.

`--step-batches 2 --batch-size 8` prepares two independent groups and computes
one gradient update over all eight rows. Two groups are the default for new
runs. Each optimizer step starts from the weights accepted by the preceding
step. To override the defaults, use `--step-batches 1`,
`--update-retries <count>`, or `--verify-updates=false`. The corresponding
recipe options are `generator_step_batches`, `verified_updates`, and
`verify_updates`. Existing runs retain their saved settings.
`ncm generate --parallel-thinking 4 --temperature 0.7` generates four
sampled trajectories in one batch, then selects by minimum Bayes risk. The
trajectories share the field calls at each level. A fixed seed reproduces a
run in the same mode and backend. Use `ncm evaluate --parallel-thinking 4`
to measure that setting against greedy decoding.

The Nina packer always runs the local `dblocks cheat inspect` checks on training
prompts, completions and codec support passages before fitting the vocabulary.
The manifest records the scanner digest and decision counts. Validation and
test membership stay fixed. To review an older pack before a raw aligned
training run, use `tools/nina/anti_cheat.py --pack <pack> --out <new-dir>` and
train from its approved `train.aligned.bin`. The repository quality gate also
runs `dblocks cheat scan`.

Use `ncm prompts --catalog prompts.csv list` to browse a local prompts.chat CSV
export. `ncm prompts --catalog prompts.csv render --template TITLE --var
NAME=VALUE` renders `${name}` and `${name:default}` variables. The same catalog,
template and variable arguments work on `ncm generate`.

### Native research controls

`examples/nina_science_eval.rs` wraps the science letter readout
(`examples/nina_arc_choice.rs`) with position, conditioning, calibration and
paired-comparison controls. `prepare` renders prompts with a byte-for-byte port
of `v2/tools/arc_readout.py`. The default `--layouts canonical` payload is the
historical two-layout protocol, so pinned scores reproduce. `analyze` and both
audits read saved files and never load a model. The library code is
`src/nina/science.rs`.

```bash
cargo build --release --example nina_science_eval --example nina_arc_choice
E=target/release/examples
$E/nina_science_eval prepare --cases v2/development.jsonl \
  --config v2/student-config.json --model-manifest v2/science-model.json \
  --threads 12 --layouts all-positions --controls --out-dir runs/science/dev
RAYON_NUM_THREADS=12 MATMUL_NUM_THREADS=12 $E/nina_arc_choice \
  --config v2/student-config.json --checkpoint v2/student.mpk \
  < runs/science/dev/readout-input.json > runs/science/dev/logits.json
$E/nina_science_eval analyze --plan runs/science/dev/plan.json \
  --logits runs/science/dev/logits.json --out runs/science/dev/report.json
```

`--layouts all-positions` scores every cyclic rotation of the canonical order
plus its reverse. The canonical score is rebuilt from rotation 0 and the
reverse with the same arithmetic, so it is bit-identical to a canonical-only
run. Each option appears once at each letter across the rotations, so their
mean cancels any constant per-letter bias. The report lists every layout's
values and winner for each question, the layouts that disagree with the
canonical choice and the variance across rotations. Aggregates include the
per-letter prior, winner-letter counts and the outer-pair pick rate next to
the gold-in-pair rate. Accuracy is broken out by source.

`--controls` adds a blank question (one space) and the question of the case
half the split away, both with the real question's option layouts.
`conditioning.claim` is true only when the real question beats both controls.
The report also gives paired McNemar tests and the real-minus-blank score.

Calibration fits a softmax temperature and a confidence threshold on a
development split passed as `--fit-plan` and `--fit-logits` or `--fit-probe`.
A fit split that shares case IDs with the evaluated split is refused. The
threshold maximises correct answers minus `--wrong-penalty` (default 1) times
wrong ones. The report gives NLL, Brier score, ECE, the selective-risk and
coverage curve, AURC, and answered and abstained counts. Without a fit split
the fit is in-sample and flagged. `prepare --log-probs` sets the readout's
opt-in `"log_probs": true` field, which returns letter log-probabilities over
the full vocabulary. Items without the field keep the raw-logit output.

`--incumbent REPORT` takes any file with `predictions: [{id, choice}]`, such as
an `eval_official.py` evaluation or a native report. Every sampled ID stays in
the denominator, and a missing answer counts as wrong. The report gives gains
and losses, the exact two-sided McNemar p, Wilson intervals for both arms, and
Newcombe and Wald intervals for the difference. The same harness scores the
first, longest, shortest and hash-order-first options plus a letter-prior-only
model. The prior comes from `--prior-probe`, or from the evaluated split
marked as hindsight. `--train` adds the most frequent training gold position.
Each comparator is paired with the model. `compare --cases F --challenger R1
--incumbent R2` applies the same paired statistics to two saved prediction
reports, overall and by truncation stratum. On the archived held-out reports
it gives v2 against v1 as 16 gains and 10 losses, McNemar p = 0.327.

Each case records its original and consumed byte widths and a truncation type:
`intact`, `question_cut`, `options_clipped` or `gold_option_clipped`. Results
are reported for each stratum and for the whole population. Outcome
accounting assigns every sampled ID one of correct, wrong, abstained or error
under each protocol. It reports whether the counts reconcile and carries the
provider, checkpoint and dataset digests. A prompt that cannot be rendered or
a malformed readout row becomes an error outcome; the run still completes.
`analyze --probe` reads `v2/tools/layout_probe.py` output directly, and
`--write-probe` writes a native run in that format.

`plan.json` pins the scorer digest, flags, objective, thread count, prompt
protocol, layouts, variants, context, case and payload digests, and the
readout, checkpoint and config pins. The contract also counts non-ASCII
options, whose casefold order should be reviewed against Python. Preparing
into a directory whose plan has a different contract fails, naming the
changed fields, and leaves the files untouched. For chunked readouts, run
`journal --plan P --journal J --start ROW --logits CHUNK --threads N`. It
refuses a changed thread count, scorer, readout or checkpoint pin, contract
or plan, as well as a chunk that does not extend the recorded prefix. An
identical retry changes nothing. Finish with `analyze --plan P --journal J`.

`audit-splits --train A --eval B` reports exact text and ID matches,
NFKC-normalized stems, near-lexical matches (word-trigram Jaccard at least
`--jaccard 0.5` or edit similarity at least `--edit 0.85`), declared
family, support and source identity, and shared answer sets. It also counts the
record groups that cross the split. Semantic paraphrase detection is not
included. `audit-data --records FILE` reports gold-position counts for each
source with a chi-square skew gate (`--max-share-ratio 1.25 --alpha 0.01`)
and the label-prior baseline. It also reports unique families,
exposures and rotation-balanced families, and accepted and excluded counts by
domain with exclusion reasons, width quantiles and `--buckets`. Both audits
accept science rows (`question`, `options`, `correct`) or lesson rows
(`prompt`, `completion`). Pass `--fail-on-overlap` or `--fail-on-skew` to
turn a finding into a failing exit.

### Data provenance controls

`examples/data_provenance.rs` (module `provenance`) reads and writes files
only. Every control is opt-in; default builds and splits are unchanged.

- `inventory --plan P --root R --out I.json` reports each download-plan entry
  as `verified`, `found`, `partial`, `corrupt` or `absent`, with planned,
  present and verified bytes kept apart. `--verified-out M --name N` writes
  the named verified subset. `require-verified --manifest M --name N FILE...`
  fails unless every file's size and SHA-256 are listed. `corpus build-field`
  enforces the same rule when its config sidecar sets
  `"verified_manifest": {"path": M, "name": N}`, and the triskele trainer
  `tools/train_ncm.py` accepts `--require-verified-manifest`.
- `lock --dir D --name N [--ingest-provenance P]` pins every file digest,
  the approved IDs of every JSONL file per source, and the ingest record from
  `cybercorpus/ingest_hf.py --provenance P` (revision, selection, limit and
  per-document SHA-256). `rebuild-check --lock L --dir D2 [--require-pinned]`
  fails on any changed digest, missing or extra ID, changed ingest spec, or
  an unpinned head revision.
- `family-split --input [split=]FILE ...` groups records by explicit keys
  (`family`, `template`, `group`, `project`, `source_id`, `support`), template
  signature and near-duplicates (digit-masked word-trigram Jaccard at least
  `--near-dup-jaccard`, default 0.5) before the historical hash split, writes
  the cross-source near-duplicate decisions, and labels validation rows
  `seen-source`, `unseen-source` or `holdout-source`. A signature shared by
  more than `--max-template-family` records (default 32) is a task format,
  one generator prompt filled many times: its records link only through
  explicit keys and to same-source records with the same digits (one instance
  asked another way), so a generator's instances do not chain into one family
  (they did for the 28 Geometry3K spatial-query formats, 36,628 records).
  Inputs that already carry a split get a list of the families crossing it.
  `cybercorpus/make_val_splits.py --assignments FILE` applies the result.
- `decisions-report`, `review-queue --per-stratum K --seed S` and
  `review-score` read filter decisions (`corpus build-field` writes them to
  `dataset/.decisions/` when the sidecar sets `"decision_log": true`). They
  report per-source keep, quarantine and reject reasons, a seeded stratified
  review queue with `verdict`, `false_accept` and `false_reject` fields, and
  the resulting false-accept and false-reject estimates.

### Codec length ceiling, stitching and the shared byte codec

An answer is exact through a codec only when every one of its tokens is
reconstructed, so a codec with per-token accuracy `p` keeps roughly `p^n` of
`n`-token answers. The Nov 22 Nina bundle codec (BPE, `L = 128`, 256 codes)
reconstructs 73% of content tokens on the test split. That is why it is exact
on 54% of 1-64-byte answers (4.8 tokens on average) and on none of the 407
answers with 17 or more tokens. There is no 64-token cutoff in the code. A
second ceiling is the window itself: packs drop answers longer than `L`
("over width"), and `ncm tokenizer reconstruct` accepts only `L`-token rows.

- Exactness: a lexical codec (`ncm tokenizer lexicalize`, or the lexical step
  of `ncm recipe`) makes the finest code the token ID, so reconstruction is
  exact by construction (certificate `lexical_finest_codes_round_trip`). The
  source codec needs `codebook_size == vocab` and `encoder_blocks == 0`. On
  the Nina BPE pack, the lexical form of a 2048-code codec reconstructs the
  whole validation split and passes the freeze gate in every length band.
- Length: `ncm tokenizer reconstruct --stitch-pad <PAD>` accepts rows of any
  length. It cuts each row into `L`-token windows, pads only the last one, and
  reconstructs each window independently
  (`crate::ncm::tokenizer::stitch`). Without the flag, the command behaves as
  before. The certificates in group `ncm` cover four facts. The windows
  partition the row. A row of exactly `L` tokens follows the fixed-window path
  ID for ID. Each stitched window reconstructs as it does alone. A lexical
  codec round-trips every length. Stitching does not make a lossy codec
  exact.
- Gate: triskele `tools/codec_gate.py --fixture rows.jsonl --binary dblocks
  --codec C` reviews a byte codec at any answer length. It stitches long
  answers by default, and `--no-stitch` scores them as failures. Fixture
  reviews add `language` and `language_x_length` slices. `--domains
  domains-v1.json` checks the field and language keys and lists the domains
  that have no cases.
- Job: triskele `tools/train_byte_codec.py` runs as one resumable command.
  It writes aligned byte corpora, trains, lexicalizes and gates the codec,
  then writes `DONE.json`, but only after the gate passes.

Changing the codec changes the code targets, so every NCM generator paired
with a codec needs retraining against the new codec. Generators record the
digest of their codec. Old generators keep decoding through their old codec,
and that path is unchanged.

---

## In this repository

| | |
|---|---|
| **Module** | `src/train.rs` |
| **Key types** | `TrainConfig`, `Objective`, `DatasetChoice`, `TrainSummary` |
| **Quality** | `quality::TrainingChecks`, `quality::TrainingHealth` |
| **Convergence** | `schedule.rs`, `reweight.rs` — see [Loss Reduction](Loss-Reduction.md) |
| **CLI** | `dblocks train` |

---

## The shortest useful run

```bash
cargo build --release
./target/release/dblocks train --steps 200 --num-blocks 3
```

Synthetic data needs no download, so this exercises the whole loop — model
construction, block-wise loss, gradient gating, checkpointing — in seconds. It
will not learn anything: the images are noise. Use it to check plumbing and to
measure step throughput, not accuracy.

---

## Datasets

| Flag | Image size | Classes | Notes |
|---|---|---|---|
| `--dataset synthetic` | 32 | as `--num-labels` | Default; random images |
| `--dataset cifar100 --data-dir DIR` | 32 | 100 | Needs `train.bin` / `test.bin` |
| `--dataset tiny-imagenet --data-dir DIR` | 64 | 200 | Needs a one-off conversion |

A real dataset **dictates** the image size and class count — they are taken
from the dataset rather than from `--image-size` / `--num-labels`. Silently
training a 32×32 / 100-class model on 64×64 / 200-class data would otherwise be
an easy mistake to make.

### CIFAR-100

```bash
wget https://www.cs.toronto.edu/~kriz/cifar-100-binary.tar.gz
tar xzf cifar-100-binary.tar.gz          # -> cifar-100/train.bin, test.bin

./target/release/dblocks train \
    --dataset cifar100 --data-dir cifar-100 \
    --steps 20000 --batch-size 128 --num-blocks 3
```

The **fine** label (byte 1 of each record) is the 100-way target; byte 0 is the
20-way coarse label and is ignored.

### Tiny ImageNet

Tiny ImageNet ships as JPEGs, and this crate carries no image codec on purpose,
so convert once to the raw fixed-record layout
(`[label_u16_le, R(4096), G(4096), B(4096)]`, planar CHW):

```python
import numpy as np, pathlib
from PIL import Image
root = pathlib.Path('tiny-imagenet-200/train')
wnids = sorted(p.name for p in root.iterdir() if p.is_dir())
with open('tiny-imagenet/train.bin', 'wb') as out:
    for label, wnid in enumerate(wnids):
        for img in sorted((root / wnid / 'images').glob('*.JPEG')):
            a = np.asarray(Image.open(img).convert('RGB'), dtype=np.uint8)
            out.write(np.uint16(label).tobytes())
            out.write(a.transpose(2, 0, 1).tobytes())   # HWC -> CHW
```

The same script is available as `tinyimagenet::CONVERTER`. Then:

```bash
./target/release/dblocks train \
    --dataset tiny-imagenet --data-dir tiny-imagenet --streaming \
    --steps 50000 --batch-size 64
```

### `--streaming`

Without it the whole split is loaded into memory; with it records are fetched
per batch. Streaming is worth it for Tiny ImageNet (~1.2 GB in this layout) and
usually not for CIFAR-100 (~150 MB).

The two paths are **bit-identical** — same seed, same batches, same checkpoint
hash — which `test_streaming_matches_in_memory_exactly` asserts. Switching to
streaming for memory reasons must not silently change what the model sees.

---

## Objectives

```bash
--objective dblock        # EDM-weighted cross-entropy on one random block (default)
--objective consistency   # + boundary / self / trajectory / cross-fork residuals
--objective flow          # rectified-flow velocity regression
--objective distill       # block distillation against a frozen teacher
```

### `dblock`

The original paper's loss. Each step picks a random block, samples per-example
sigmas inside that block's (gamma-extended) window, noises the label
embeddings, and trains the block to recover them — cross-entropy weighted by
`w(σ) = (σ² + σ_d²)/(σσ_d)²`.

That weight grows very large near `sigma_min`, so **the block owning the lowest
sigma window legitimately shows a much higher loss** than the others. This is
expected, not a bug; the per-block table exists partly so it is visible rather
than confusing.

### `consistency`

Adds four residuals, each a plain MSE scaled by `weight × λ(step)`:

- **boundary** — blocks `b` and `b+1` must agree at their shared sigma
- **self** — one block at two noise levels of the same clean state
- **trajectory** — a full chain rollout must land where direct noising lands
- **cross-fork** — a joint span `i..=j` must reproduce the sequential
  composition of those blocks, which is exactly what `Strategy::Parallel`
  relies on

It costs roughly 12 forward passes per step instead of one, so expect it to be
an order of magnitude slower. Disable terms you are not studying with
`ConsistencyWeights::boundary_only()` or by zeroing individual weights.

With every weight zero it reduces **exactly** to the `dblock` loss —
`integration_disabling_every_consistency_term_reduces_to_the_plain_loss` pins
that, so `consistency` is a strict superset rather than a parallel
implementation.

### `flow`

Samples `t ~ U(0,1)`, builds the straight-line OT path
`x_t = (1-t)x_0 + t x_1`, and regresses the pooled hidden onto `v* = x_1 - x_0`.

### `distill`

```bash
# Against a separately trained teacher.
./target/release/dblocks train --objective distill \
    --teacher checkpoints/dblocks-<hash>.mpk --steps 5000

# Without --teacher: the initial model is frozen as the teacher. This is
# self-distillation, and still meaningful -- the student must cover several
# teacher substeps in one.
./target/release/dblocks train --objective distill --steps 5000
```

The teacher takes `teacher_substeps` solver steps across a window; the student
must reach the same latent in **one**. Teacher outputs are detached, so no
gradient reaches it even though both share a backend.

---

## Quality verification during training

Block-wise training fails quietly, so every phase of a step is verified
separately. See [Quality Gate](Quality-Gate.md) for the full design.

```bash
--verify-every 100     # re-verify the live model every 100 steps
--no-preflight         # skip the pre-run certificate check
--no-checks            # disable all training-time verification
```

Default behaviour:

1. **Before step 0** the schedule, preconditioning and statistics certificates
   run. A failure aborts — training against a broken schedule is wasted.
2. **Each step** the loss must be finite and the global gradient norm must lie
   in `[1e-8, 1e4]`. A failure rejects that step (skip, not clip) and continues.
3. **After each optimizer step** every parameter must still be finite. A
   failure aborts: a NaN in the weights poisons everything after it.
4. **50 consecutive rejections** abort the run.

### Reading the report

```text
preflight: 12 certificates passed
step      0 | loss 25.5619 | grad 2.321e1 | avg 25.5619 | skipped 0 | 4.0 steps/s
...
done: 200 steps in 51.2s (mean loss 18.3, 0 rejected by a quality check, 0.0% reject rate)

per-block quality:
block     steps   rejected    mean loss     mean |g|      max |g|   reject%
--------------------------------------------------------------------------
0            67          0      14.2251    1.443e+01    2.331e+01      0.0%
1            65          0      29.6249    1.611e+01    4.605e+01      0.0%
2            68          2    3418.1597    2.008e+03    9.912e+03      2.9%
```

What to look for:

| Symptom | Meaning |
|---|---|
| `max \|g\| == 0` for a block that ran | The block is **dead**; also reported explicitly with a warning |
| One block's `reject%` far above the others | That block's sigma window is badly conditioned |
| High mean loss on the last block | Expected — the EDM weight explodes near `sigma_min` |
| Run aborted at `parameters` | A NaN reached the weights; lower the learning rate |
| Run aborted after 50 rejections | Something systematic; check `num_blocks` divides `num_hidden_layers` |

---

## Mixture-of-experts

```bash
./target/release/dblocks train --moe-every 2 --moe-experts 4 --moe-top-k 2
```

Replaces every *n*-th layer's dense MLP with a mixture of experts. The router
is conditioned on the adaLN vector, which is a pure function of sigma — that is
what makes the routing noise-aware without extra plumbing.

The Switch load-balancing loss of the executed span is added to the objective
automatically (weight `DblockConfig::moe_aux_weight`, default 0.01) and logged
as `balance_loss`. Without it the router is free to collapse onto one expert.
Expect it near `1.0` per sparse layer — the uniform-routing minimum.

---

## Checkpoints and resuming

Checkpoints are **content-addressed**: the filename embeds a canonical hash of
every parameter tensor, so identical weights always map to the same filename
and saving the same model twice writes one file.

```bash
--out-dir checkpoints        # where to write
--checkpoint-every 500       # also checkpoint every n steps
--async-save                 # serialize the weights on a background thread (weights only)
--resume                     # newest checkpoint in --out-dir
--resume path/to/ckpt.mpk    # a specific one
```

Bare `--resume` on an empty directory starts fresh and says so, rather than
failing — a first run has nothing to resume from.

### The training state beside the model (Phase 28)

A model file alone cannot continue a run: the optimizer's moments, the
schedules' positions, the RNG, the EMA shadow and every host-side estimator
would restart, and the "resumed" run would quietly be a different one. The
trainer therefore writes a directory next to every model file it saves:

```text
checkpoints/dblocks-3f9c…​.mpk          the weights (content-addressed, as before)
checkpoints/dblocks-3f9c…​.state/
    state.json      step, seed, host RNG, config, build (git revision, rustc,
                    Burn version), dataset identity (sha256 of the data),
                    sha256 of every file below, host-side estimators
    optimizer.mpk   AdamW moments
    ema.mpk         the EMA shadow, when --ema-decay is on
    head.mpk, head-optimizer.mpk   the uncertainty head and its optimizer
```

`--resume` restores all of it and **verifies every file's hash first**: a
truncated or edited file is refused by name rather than loaded. It also
refuses a checkpoint whose dataset hash differs from the data it was asked to
continue on, and warns when the configuration differs in anything but the
step count and paths. A model file with no state directory (one written by an
earlier version, or with `--async-save`) still resumes — weights only, and it
says so.

The guarantee is bit-identity: six steps in one run and three steps plus a
resumed three produce the same weights, the same EMA shadow and the same
logged losses. `integration_resume_is_bit_identical_for_the_image_trainer`
holds that line with EMA, the uncertainty head, importance sampling, loss
normalization and dropout all on. What makes it possible is that the
**device** RNG is reseeded at the top of every step from `(seed, step)`: the
backend's random stream is a process-wide global, and snapshotting the host
RNG alone would have left it at a different position.

### Low-memory trainer run controls

`examples/nim_distill_low_memory.rs` trains one group per update: trunk layers
from the last to the first, then one shared group (29 groups for the 28-layer
science student). Update `step` trains group
`(step / steps_per_group + group_offset) % groups` on row
`splitmix64(seed, step) % rows` of a ChaCha12 shuffle of the traces. Every
control below is opt-in. Without them, arguments, stdout and arithmetic are the
historical ones (the arithmetic is now bit-reproducible; see **Determinism**
below), and a recipe with offset 0 is unchanged, so earlier checkpoints resume. Each checkpoint's `student.state/state.json` `extras`
records `group_cursor` (`next_group`, `updates_into_group`), `sampler`
(version, row count, shuffle seed), `dataset_events` (`warm-start` and
`prefix-extension` with previous and new row counts and digests),
`build_provenance` and `trainer_source_sha256`.

| Flag | Effect |
|---|---|
| `--group-offset N` | First group slot trains group `N` (0 = last layer, layer count = shared). Saved in the recipe; `--resume` keeps it. |
| `--continue-group-cursor` | With `--init-weights`: start where the parent's rotation stopped. Parents without `extras.group_cursor` derive it from their recipe and step. |
| `--require-full-cycles` | Refuse a window whose groups would not all get the same positive number of updates; the error names a valid end step. |
| `--trace-preflight` | Print `{"trace_preflight": ...}` with target-letter counts and the label-prior baseline overall and per `source`; refuse when one letter exceeds `--max-letter-share` (0.40) overall or in a source with at least 20 lettered rows. `--allow-letter-skew` reports without refusing. |
| `--telemetry` | Add `relative_update_rms` (`‖Δθ‖/‖θ‖` of the trained group), `max_tensor_relative_update` (per tensor, against the larger of its RMS and the optimizer's 1e-3 floor), `rms_capped_tensors`, `updated_tensors`, `finite_update`, `step_secs` and `peak_rss_kib` (VmHWM) to each step line, and `write_secs`, `bytes`, `mem_available_kib` and `peak_rss_kib` to each checkpoint line. A non-finite update stops the run before it is checkpointed. |
| `--min-available-mib N` | Refuse to start unless `/proc/meminfo` MemAvailable is at least `N` MiB. Serializing a 1.0B student needs room for the recorder as well as the resident weights. |
| `--run-dir D` (`--label`, `--hypothesis`) | Write the files below. A directory whose heartbeat names a live process is refused; an earlier `run.json` moves to `D/history/`. |
| `--early-stop-window W` | Every `W` steps, compare a metric with the best so far (the incumbent's value before the first update counts). Stop after `--early-stop-patience` (2) windows that do not improve by more than `--early-stop-min-delta` (0). |
| `--heldout-traces F --heldout-rows K` | Early-stop metric: token-weighted completion CE of the first `K` rows (32) of `F` in seeded order, lower is better. |
| `--early-stop-metric-file F` | Early-stop metric: `{"step": N, "value": x}` lines written by an evaluator for each window's checkpoint (`W` must be a multiple of `--checkpoint-every`). `--early-stop-goal max|min`; `--early-stop-wait-secs` waits for the line, and a missing value fails the run. |
| `--fail-before-publish STEP` | Recovery drill: fail after staging the checkpoint of `STEP` and before publishing it, as an interrupted write would. |

`--run-dir` writes:

- `heartbeat.json`: run id, pid and its `/proc` start time, host, state
  (`running`, `complete`, `failed`), last completed and last durable step,
  last checkpoint, rewritten after every update and checkpoint.
- `run.json`: the run record, written at start and rewritten after every
  checkpoint and at the end. It holds the label, hypothesis, command line,
  build provenance, trainer source digest, the manifest (recipe, seed, steps,
  trace identity, parent digest and intervention flags), the parent
  checkpoint, the exposure summary, checkpoints with release IDs, sizes,
  write times and `parameter_sha256` (below), peak RSS, mean and maximum step time, the early-stop history
  and the stop reason. `run_id` is `run-` plus 16 hex digits of
  sha256(manifest digest, parent weight digest, label); a checkpoint's
  `release_id` hashes its weight digest, the parent digest and the label.
- `exposure.jsonl`: one line per update with the table row, traces line,
  row and family hashes, `id`, `source`, target completion and letter,
  supervised bytes, group, sampler version and the update telemetry. The
  family hash covers the prompt before its first option line, lower-cased
  with whitespace collapsed, so rotations of one question share it.
- `exposure-summary.json`: updates, unique rows and families, repeated
  draws, updates per group (untouched groups listed as 0), updates per target
  letter and per source, and supervised non-padding target bytes.

```bash
nim_distill_low_memory --config v2/student-config.json \
  --traces v2/training/train_label_balanced.jsonl --out runs/w1 \
  --steps 29 --seed 42 --lr 0.0003 --steps-per-group 1 --checkpoint-every 29 \
  --init-weights v2/student.mpk --continue-group-cursor --require-full-cycles \
  --trace-preflight --telemetry --min-available-mib 9000 \
  --run-dir runs/w1/run --label w1-full-cycle --hypothesis "a whole cycle beats the late-layer window"
cargo run --release --example run_status -- runs/w1/run
```

`examples/run_status.rs` classifies run directories. A `running` heartbeat is
`interrupted` when its process is gone or its pid belongs to a newer process,
and `stale` when it is older than `--stale-after-secs` (3600). A killed
trainer cannot write its own state, so this is the check for one. The report
also lists `.step-*` staging directories left beside the published
checkpoints. A checkpoint directory appears only after its weights,
optimizer and sidecar are written and flushed, so a staged step is never
loaded. The trainer's tests use `--fail-before-publish` to fail between staging
and publication. They check that the run records `failed` with the last durable step, that a
corrupt optimizer is refused, and that resuming from the durable step
replays the uninterrupted run exactly.

**Determinism.** Two runs with the same seed, traces, arguments and thread
count compute the same bits: every step line's `completion_ce` and
`gradient_norm` (timing and memory fields aside), the optimizer state and the
weights. A `--resume` from any checkpoint reproduces the uninterrupted run's
later step lines and its final `student.mpk` byte for byte. The trainer gets
this by installing `experiment::run::SimdAlignedAllocator` as its global
allocator. Burn 0.21's NdArray backend computes the reciprocal in the
backward pass of every tensor-by-tensor division (softmax, RMS norm, router
gate renormalization) in place. It uses exact scalar `1/x` on a buffer's
unaligned head and tail and the approximate x86 `rcp` instruction (relative
error up to 1.5 * 2^-12) on its 32-byte-aligned body
(`burn-ndarray-0.21.0/src/ops/simd/unary.rs:205`,
`macerator-0.3.4/src/backend/x86/v3.rs:99`,
`burn-autodiff-0.21.0/src/ops/tensor.rs:396`). So which gradient elements
were approximated depended on where the allocator happened to place each
buffer, which differs from process to process. Before the fix, two identical
runs on the test fixture had the same first loss but first-update
`gradient_norm` values of 2.7415833 and 2.7415786, even single-threaded; the
digits after step 1 drifted further. With every buffer of 64 bytes or more
starting on a 64-byte boundary, the split depends only on the buffer's
length. The arithmetic is the backend's own. The fix changes results relative
to the old trainer only within the old trainer's own run-to-run spread: the
fixed value is the one the old trainer produced whenever every buffer
happened to be aligned. On the fixture the results are also identical at 1, 2,
4 and 12 threads, but the guarantee is per thread count, and per CPU type:
an AVX-512 machine takes macerator's `_mm512_rcp14` reciprocal
(`macerator-0.3.4/src/backend/x86/v4.rs:366`, 14-bit) instead of AVX2's
12-bit `rcp`, so it computes different (equally reproducible) bits. `dblocks` installs the
allocator too (28 Nov), so `ncm tokenizer train` and the other seeded training
commands are bit-reproducible in the same sense. The other examples do not.
The fix removes the run-to-run variation, not the approximation: the
gradient of every tensor-by-tensor division still carries the SIMD
reciprocal's error (up to 1.5 * 2^-12 relative on AVX2), as it did before.

A weight file is not a determinism check. Burn writes each parameter's
randomly generated id into `student.mpk` and keys the optimizer record by
those ids, so two fresh runs with identical weights write different bytes,
`model_sha256` and `release_id`. Compare the `parameter_sha256` of `run.json`'s
checkpoints instead. It is sha256 over parameter paths, shapes and value
bytes (`experiment::run::parameter_digest`). A resume keeps its parent's ids,
so its weight file does match the uninterrupted run's.

Run the tests with
`cargo test --example nim_distill_low_memory -- --test-threads=1`.
`test_runs_match_across_processes_and_thread_counts` re-runs the test binary
as child processes at 1 and 4 threads.

---

## Logging

```bash
--log-file runs/metrics.jsonl
```

One flat JSON object per logged step, in a W&B-compatible schema:

```json
{"step":0,"loss":25.56,"ce_loss":2.30,"balance_loss":0,"block":1,
 "grad_norm":23.21,"steps_per_s":4.04,"skipped":0,"accepted":true}
```

The file is opened in **append** mode, so a resumed run extends its own history
rather than erasing what it is resuming from.

---

## Memory and speed

```bash
--grad-checkpointing   # recompute activations during backward
--batch-size 64        # the other lever
```

The `ndarray` CPU backend computes in f32 only. `precision.rs` can *emulate*
bf16/f16 for accuracy studies at inference, but it is not a speedup and does
not apply to training — see [Precision & I/O](Precision-IO.md).

The low-memory distillation trainer can refuse to start below a stated
memory budget (`--min-available-mib`) and record peak RSS, step time and
checkpoint write time and size (`--telemetry`, `--run-dir`); see
[Low-memory trainer run controls](#low-memory-trainer-run-controls).

---

## Reproducibility

`--seed` seeds both the host RNG (block choice, sigma draws, data sampling) and
the on-device RNG (initialization, dropout). Two runs with the same config and
seed produce bit-identical checkpoints — the same content hash, which is a
convenient way to check — and a resumed run is bit-identical to an
uninterrupted one (above).

What a run was is recorded, not remembered: the state file carries the git
revision the binary was built from (`-dirty` if the tree had changes), the
compiler, the Burn version, and a hash of the dataset. `dblocks bench --json`,
`dblocks sweep --json` and `dblocks lm bench --json` write the same
provenance into every experiment record, with every raw trial, so a number
can be traced to the machine, build, data and seed that produced it.

A `-dirty` revision cannot say which patch was built, so the binaries also
embed `checkpoint::BuildProvenance`: the dirty flag, Cargo's profile, opt
level and target, and a digest of the library's uncommitted source. The
digest is `clean`, `unknown` (no git at build time; the build never fails for
it), or `git-blob-sha1:<id>` of the bytes of
`git diff HEAD --binary --no-color --no-ext-diff -- src build.rs Cargo.toml Cargo.lock`
followed by one `untracked <path> <blob id>` line per file listed by
`git ls-files --others --exclude-standard -z -- <same paths>`, piped through
`git hash-object --stdin`. `build.rs` reruns when those paths change, so the
digest describes the source the library was compiled from. Run records and
the low-memory trainer's state extras carry it, and the trainer adds the
sha256 of its own source file. None of
the defaults in `TrainConfig` has been tuned; [Claims](Claims.md) lists them
as UNKNOWN with the sweep that would settle each.

Stochastic solvers take their noise from the caller's RNG rather than the
backend's, so a seeded DDIM trajectory replays exactly.

---

## Field notes: diffusion labs (what ports, what does not)

- **Absorbing diffusion for text, never uniform** (D3PM, Austin et al.:
  uniform schedules waste capacity on text). The byte LM path has no MASK
  token and no masked-diffusion objective yet — that is the prerequisite
  project, not a flag.
- **Weight by surprisal, not uniform time** (DiffusionBERT spindle beat
  `(T-t+1)⁻¹` 77.5 vs 125 PPL): the sigma-importance sampler
  (`--importance-bins`) is this idea on the continuous side; keep it on for
  text-adjacent data.
- **Train the denoiser target, normalize per noise level** (EDM/EDM2): the
  `F`-target with unit weight plus `--uncertainty` per-sigma normalization
  is already the loop's shape; the EDM2 follow-up (post-hoc power-EMA
  snapshots instead of one fixed decay) is not built.
- **Masked-CE only, `t ~ U`, semi-AR blocks** (MDLM/LLaDA/BD3-LM recipe:
  loss on masked tokens, block-diffusion sampling, low-confidence remask
  with top-k margin re-scored on current context). Applies the day the MASK
  objective lands; the block machinery (`L' = 4–8`) already matches BD3.
- **One trunk, two losses** (Transfusion/Show-o: causal AR head +
  diffusion head, separate masks, summed losses) is the shape a future
  AR+denoise byte trunk takes — not built.
- **Inference: Heun for quality, DPM++2M for budgets, annealed guidance
  with thresholding** (high-order solvers without data-prediction +
  multistep + thresholding fail under large guidance; high CFG
  oversaturates). Already the sampler set; annealed `--guidance` is not.
- **Data beats denoiser size** (Imagen: frozen T5-XXL + fused dense
  captions; hard negatives fix attribute binding): recaption code comments
  densely and mine swapped-attribute blocks rather than adding depth.
- **Watch diversity vs steps** (SEDD follow-up: entropy *falls* with steps
  under FP bugs): if samples get more stereotyped with more steps, check
  precision before blaming the schedule.

## See also

- [Quality Gate](Quality-Gate.md) — what is verified and why
- [Loss Reduction](Loss-Reduction.md) — schedules, EMA, uncertainty weighting, importance sampling
- [Configuration](Configuration.md) — every flag
- [Consistency Training](Consistency-Training.md) — the four residuals in detail
- [Block Distillation](Block-Distillation.md) — teacher/student setup

## Specialist teacher data and the resumable queue (specialists wave)

Per-domain teacher data for every domain of the wave's contract
(`<run dir>/domains-v1.json`: 23 languages, 18 security fields) comes from
`examples/specialist_data.rs` (library: `src/specialist/`) and is run by the
durable queue `triskele-nina-demo/tools/specialist_queue.py`. Teachers are
open-weight models through NVIDIA NIM (default), OpenRouter or a custom
OpenAI-compatible endpoint; an Anthropic/Claude endpoint or model is refused
(`data_policy.teachers`).

Stages per domain, each a queue job and each idempotent:

| Job | Command | Writes | Done marker |
|---|---|---|---|
| `generate-<box>-<key>` | `specialist_data generate` | `curriculum/<box>/<key>/items.jsonl`, `teacher/<box>/<key>/traces.jsonl` (+ journal, `attempts.json`, `rejects.jsonl`) | `teacher/<box>/<key>/DONE.json` |
| `verify-<box>-<key>` | `specialist_data verify` | `verified/<box>/<key>/{decisions,accepted,quarantine}.jsonl`, `report.json` | `verified/<box>/<key>/DONE.json` |
| `pack-<box>-<key>` | `specialist_data pack` | `packs/<box>/<key>/{train,validation}.jsonl`, `manifest.json`, `pack.lock.json`, `coverage.json` | `packs/<box>/<key>/DONE.json` |

`generate` exits `75` with a last stdout line `{"paused_until_unix": N}` when
a daily budget, a provider quota or a rate limit longer than
`--max-idle-secs` (900 s) stops it; the queue retries at `N`. Nothing is
lost: traces are appended and fsynced one by one, keyed by stable ids, and a
rerun skips them.

### How to run it (once `NVIDIA_API_KEY` exists)

```bash
RUN=/run/media/kali/632F-C23C/nina-byte-ncm/runs/specialists-2026-11-28
TRISKELE="/run/media/kali/632F-C23C/nina-byte-ncm/cybersec ai/triskele-nina-demo"
# 1. The key: a 0600 file outside every repository and off the drive.
install -d -m 0700 ~/.config/specialist-queue
install -m 0600 /dev/null ~/.config/specialist-queue/env
$EDITOR ~/.config/specialist-queue/env       # NVIDIA_API_KEY=nvapi-...
# 2. The job files are already in $RUN/jobs (re-create with
#    cargo run --offline --example specialist_data -- jobs --run-dir "$RUN" --eval ...).
python3 -B "$TRISKELE/tools/specialist_queue.py" validate --run-dir "$RUN"
# 3. Either a one-off foreground run (Ctrl-C requeues the running jobs):
set -a; . ~/.config/specialist-queue/env; set +a
python3 -B "$TRISKELE/tools/specialist_queue.py" run --run-dir "$RUN"
#    or the systemd --user service: follow the header of
#    "$TRISKELE/deploy/specialist-queue.service" (copy the runner off the drive,
#    install the unit, systemctl --user enable --now specialist-queue).
# 4. Watch it.
python3 -B "$TRISKELE/tools/specialist_queue.py" status --run-dir "$RUN"
journalctl --user -u specialist-queue -f            # with the service
tail -f "$RUN/queue/logs/generate-coding-ruby.log"  # one job
cargo run --offline --quiet --example specialist_data -- budget --run-dir "$RUN"
```

One domain by hand, without the queue:

```bash
cargo run --offline --example specialist_data -- generate --run-dir "$RUN" --domain coding/ruby \
    --models moonshotai/kimi-k3          # comma-separated pool, priority order
cargo run --offline --example specialist_data -- verify --run-dir "$RUN" --domain coding/ruby
cargo run --offline --example specialist_data -- pack   --run-dir "$RUN" --domain coding/ruby
```

Defaults: 40 items per task kind (6 kinds, 240 items per domain), 10 % of
topic families held out for validation, completion caps 1536 (code) / 1024
(prose) tokens, at most 3 failed or refused answers per item before it is
abandoned and recorded. Budgets per UTC day (`--daily-requests 4000`,
`--daily-tokens 8000000`, `--domain-daily-requests 400`,
`--domain-daily-tokens 800000`; `0` disables a cap), at least 1.6 s between
requests. The queue runs at most 2 jobs at once, at most one of them a
training job, and holds a job back until `MemAvailable` reaches its
`min_available_mib`.

### What verification means

`run` languages (Rust, Python, C, C++, JS/TS, Go, Java, C#, PHP, Ruby, SQL,
shell, PowerShell) compile and execute the answer's own checks in a
bubblewrap sandbox with no network, a private `/tmp`, the host home hidden,
a cgroup memory and task limit (`systemd-run --user --scope`) and CPU and
wall-clock limits; `compile` (NASM, Solidity) assembles or compiles;
`syntax` (HTML/CSS) checks well-formedness; `none` (Swift, Kotlin, Dart,
Scala, Lua, R, Haskell: no toolchain here) is labelled
`unverified:no-toolchain-on-host`; prose answers (explanations, reviews,
every security field) are `policy-only`. Every trace also passes the
offensive-content policy, AntiCheat's secret scan (stored text is redacted),
the trainer loader's AntiCheat gate and n-gram decontamination against the
eval sets. Each pack row carries its `verification` class, so a trainer or a
report can stratify by it.

### How much the NIM free tier yields (estimate, not a measurement)

- **Throughput.** NVIDIA documents about 40 requests a minute for the hosted
  free tier; with one request at a time to a large open-weight teacher
  (10–40 s for a 1k-token answer) latency is the real limit: roughly
  3,000–5,000 requests a day. The 4,000-request daily default sits there.
- **Credits.** If the account is on the credit-based trial (1,000 credits at
  sign-up, more on request; about one credit per request), the whole free
  allowance is that many requests, not per day: 1,000 credits is about four
  domains' curriculum. The pipeline then pauses (HTTP 402 disables the
  model; the job is retried hourly) rather than failing.
- **Per domain.** A 240-item curriculum costs about 250–300 requests with
  retries and refusals, so one domain finishes in a day under the 400-request
  domain cap, and all 41 domains take about three days at 4,000 a day.
  Expected acceptance: about 50–75 % of run-verified code answers (lower for
  SQL, PowerShell and assembly), 85–95 % of prose answers. That is roughly
  **150–190 accepted rows per coding domain and 200–220 per security
  domain**, about 0.15–0.25 M completion tokens per domain per curriculum
  pass, or about 2.5 M accepted tokens a day across all domains (≈ 60 k per
  domain per day averaged over 41).
- **Against the need.** AGENTS.md puts a useful specialist at tens of
  millions of tokens per field. The free tier gives a seed and evaluation set
  per domain, not specialist-scale training data; growing `--items-per-kind`
  appends items without disturbing completed ones, so a paid or local NIM can
  continue the same files.

## Expert modules: one base, one plug-in per domain (specialists wave)

The shared byte NCM base and one expert module per contract domain (23
languages, 18 security fields) live in a **module directory**: the base as
per-layer safetensors files, each expert as its own per-MoSME-layer files with
an `expert.json` naming the base digest it was trained against. The format,
the box mask that makes an absent expert an exact identity, and what each
module owns are in [MoSME](Mixture-of-Specialized-Micro-Experts.md#expert-modules-one-base-one-plug-in-file-set-per-box).

```bash
EM=target/release/examples/expert_modules
# Split a trained student into the base and one module per box.
$EM export --config student.json --checkpoint step-N/student.mpk --out store/
$EM list --dir store/
$EM verify --dir store/ --roundtrip      # hashes, digests, base pins, import round trip
# Compose the base with a subset (absent experts disabled), or import all.
$EM compose --dir store/ --experts coding/rust,cybersecurity/hardening --out composed/
$EM import --dir store/ --out imported/
# Train one expert on the frozen base (grown when store/ lacks it); only its
# files are written, and the next `index` adds it to manifest.json.
cargo run --release --offline --example nim_distill_low_memory -- \
    --config store/config.json --traces pack/train.jsonl --steps 41499 \
    --train-expert coding/ruby --base-modules store/ \
    --out train/coding/ruby/out --checkpoint-every 2000 \
    --export-expert store/ --done-marker train/coding/ruby/DONE.json
$EM index --dir store/
```

| Flag (`nim_distill_low_memory`) | Effect |
|---|---|
| `--train-expert <box>/<key>` | Expert-only run. The model is the base composed with that one expert (minimal layout). Trainable: the expert's routers and micro experts, and its column of every box router (gradient masked to the column; the other columns restored bit for bit after each step). Optimizer state exists for those tensors only. Conflicts with `--init-weights` and the group-rotation flags. |
| `--base-modules D` | The module directory; `--config` must be its `config.json`. A resume checks the recipe's base digest against it. |
| `--export-expert D` | At `--steps`, write only the expert's files into `D/experts/<box>/<key>/` (staged, then renamed into place). A finished run re-run with `--resume` on its last checkpoint only exports. |
| `--done-marker F` | Written after the export: the job queue's completion marker. |
| `--wait-for-base` | When `D` holds no base yet, print `{"paused_until_unix": now+1800}` and exit 75, the queue's pause. |

Resume and determinism work as for the rotating trainer: the recipe gains
`training_mode: causal-ncm-expert-factored-v1` and `expert_training: {module,
base_digest}`, and `test_expert_only_training_freezes_the_rest_and_resumes_exactly`
checks three updates, the base digest and every stored expert unchanged, the
expert moved, an identical second run and a resume from step 1 bit-identical.

**Sizing** (`expert_modules size`, counts from the built model, laptop time
from AGENTS.md's rule at D = 20 tokens per expert parameter and its measured
throughput, 1.5e10 FLOP/s from width 512). With a frozen base, base weight
gradients are skipped but activation gradients still flow back through every
layer above the expert's first MoSME site (all but layer 0), so a token costs
about `4 N_forward + 2 N_expert` FLOPs rather than `6 N`. Not counted: the
causal geometric stream (quadratic in context) and batch-1 small-tensor
overhead; both make the real time longer.

| Config | Base params | Params per expert | 41 experts | D per expert | Laptop h / expert (frozen base) | 6·N·D bound |
|---|---|---|---|---|---|---|
| `StudentConfig::default()` (512 wide, 8 layers, 4 micro experts x 256) | 8.47M | 4.22M | 173M | 84M tokens | 93 | 119 |
| **recommended**: default with `experts_per_box: 2`, `intermediate_size: 128`, `ncm_concept_codes: 64` | 7.95M | 1.06M | 43.6M | 21M tokens | **15** | 21 |
| `specialist-nim-distillation-1b` shape (1536 wide, 28 layers) | 279M | 121M | 4.97B | 2.4B tokens | 82,800 | 108,000 |

Recommendation: about 1M parameters per expert (two micro experts of width
128 at four MoSME sites of a 512-wide, 8-layer base). That is ~13% of the
base, keeps D at the "tens of millions of tokens per field" AGENTS.md calls
useful, and costs ~15 laptop hours per expert, ~26 days for all 41 in series
(run two at once at 4 threads each to roughly halve it); the 3090 (30-100x)
does all 41 in hours. The base's cost dominates an expert run, so shrinking
the expert further saves little. The 1b shape is 3090-only.

**Jobs.** `expert_modules jobs --run-dir <run dir> --config <config> --unifur
<checkout>` writes `<run dir>/jobs/train-<box>-<key>.json` for all 41 domains
(contract key spelling, e.g. `train-coding-js_ts`), each depending on
`pack-<box>-<key>`, reading `{pack}/train.jsonl`, sized from the config
(`--steps` = D / 512 bytes per row, `est_cpu_hours` from the frozen-base
estimate), writing checkpoints under `<run dir>/modules/train/<box>/<key>/out`,
exporting into `<run dir>/modules/store` and marking
`<run dir>/modules/train/<box>/<key>/DONE.json`. They need two things that do
not exist yet: a release build of the trainer and an exported base in
`modules/store` (until then they pause with exit 75).
