# Training Guide

Everything `dblocks train` can do, and how to read what it reports.

> Outputs and counts below were captured on earlier builds; the release
> binary in tree can predate `src/` (see `build/gate.json` for the last gate
> it passed). Rebuild (`cargo build --release` / `make gate`) before comparing
> numbers, and treat dated tables as historical measurements, not current
> claims.

## Other command trees (summary — see `--help` per tree)

- `dblocks ncm train-bytes` / `verify-bytes`: byte-level NCM runs over raw
  bytes; the run directory is hash-sealed (`integrity.json`) and
  `verify-bytes` re-checks it against the manifest. Also `ncm calibrate-exit`,
  `ncm quality`, `ncm tokenizer schedules` (training-free CKA-surrogate
  schedules).
- `dblocks tblock train|bench`: token-block diffusion substrate (block-causal
  attention, per-block KV cache, entropy-adaptive block sizing); defaults in
  `src/main.rs` (`TblockTrainArgs`).
- `dblocks student think|classify|classify-eval`: specialist-student inference
  and its routing readout (flags in `src/main.rs` `StudentAction`).
- `dblocks router train` / `dblocks route`: hierarchical meta-router training
  and prompt routing above the trunk router.
- `dblocks teacher models|eval|pipeline`: teacher discovery/screening and the
  trace-generation pool (distinct from the `--objective distill` teacher).
- `dblocks alien rank|embed|survival|sets`: ALIEN-FINDER candidate ranking —
  it ranks coherent-but-unproposed points; it does not establish that any of
  them works.
- `dblocks qcoder dataset|render|synthetic|eval`: quality-coder data/eval
  surface; no model is loaded in-crate.
- `dblocks interop-contract`: prints the versioned file-channel contract
  built into this runtime.
- Certificate groups for all of the above are wired in `src/verify.rs`
  (`run_all`/`GROUPS`: `ncm`, `ncm-decode`, `tokenblocks`, `router`, `alien`,
  `alienset`, `defaults`, …); `dblocks verify --group <name>` runs one group,
  and the preflight subset is schedule + preconditioning + stats.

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

In the integrated workspace, the Nina runbook (`../../nina-local/README.md`,
external to this repository) tracks data, commands and measured results. The direct Omni route reads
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
Two recipe fields deserve naming: `decoded_token_weight` (absent = off) adds the
decoded-token term — token cross-entropy through the frozen decoder at the
finest level on top of greedy rollouts, the strongest arm in the matched
repair-v3 continuations (146 vs 138 rollout-only vs 76 code-loss response
tokens) — and turns loss-row chunking off while it is positive, because the
generator validator requires hard-target training for chunked projections.
`ncm train --continuation-windows` trains odd rows one codec window later
(prompt = tail of prompt + first window, target = second window), the
distribution multi-window generation samples from; qualification
(`continuation_gap`) measured a +1.04 nats/code gap for aligned-trained
generators on continuation windows vs ~0 for continuation-trained ones.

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

### Byte-level NCM runs: `train-bytes` and `verify-bytes`

`dblocks ncm train-bytes` trains a byte-level NCM end to end from raw files:
one token per byte (id = byte value, plus BOS/EOS/PAD at 256/257/258), the
multiscale residual-VQ tokenizer, lexical conversion, then the concept-field
generator — generation is `K` level calls with the finest call emitting the
whole window's byte ids at once (lexical by default; `--byte-output vq` keeps
the learned finest level). Inputs are raw byte files, or `*.corpus.bin`
(pre-tokenized ids, range-checked against the 259-token byte vocabulary);
the tokenizer config's `vocab` must be 259 or the run is refused by name.
Every stage boundary is hash-verified and the run directory is sealed last
with `integrity.json` (sources, derived corpus, tokenizer, codec, generator,
the generator's recorded codec hash, an optional sample's hashes, chained by
`chain_sha256`):

```sh
dblocks ncm train-bytes --corpus notes.txt --corpus code.rs --out byte-run \
    --tokenizer-steps 300 --steps 300 --prompt "the quick"
dblocks ncm verify-bytes --dir byte-run
dblocks ncm generate --tokenizer byte-run/lexical-codec/*.mpk \
    --generator byte-run/generator/*.mpk --prompt "the quick" --temperature 0
```

`verify-bytes` recomputes the chain, every source/corpus/checkpoint hash
(including each training-state sidecar), the generator-to-codec binding, and
the lexical probe (finest codes equal the byte window, id for id). Editing
any recorded file or the manifest is detected and named by stage; a crashed
run leaves no manifest and therefore no integrity claim. The hashes are
tamper-evidence over the run directory, not a signature.

### Staged byte instruction training on a laptop

`dblocks ncm byte` is the native byte instruction path. It uses the fixed
259-token mapping and the existing NCM concept-field generator. Trace removal
is scheduled across distinct training stages. The codec is trained once,
converted to a lexical codec, checked on every validation target window, and
frozen. Generator stages warm-start the selected preceding weights with a new
optimizer; interruption inside a stage restores its optimizer, random stream,
and full learning-rate schedule. `ncm recipe` and `ncm evaluate` also recognise
this byte pack format.

Build an optimized binary, generate a bounded reasoning instrument, then run
the pilot recipe:

```sh
cargo build --release --bin dblocks
target/release/dblocks ncm byte curriculum --out build/byte-curriculum \
    --train-puzzles 64 --validation-puzzles 24 --test-puzzles 24
target/release/dblocks ncm byte train \
    --config experiments/ncm_bytes/pilot.json \
    --pack build/byte-curriculum/pack --out build/byte-pilot
# Pause after this invocation's next 100 accepted updates; rerun without
# --stop-after to finish the same pinned schedules.
target/release/dblocks ncm byte train \
    --config experiments/ncm_bytes/pilot.json \
    --pack build/byte-curriculum/pack --out build/byte-pilot --stop-after 100
target/release/dblocks ncm byte qualify --model build/byte-pilot \
    --pack build/byte-curriculum/pack --out build/byte-pilot/test.json
target/release/dblocks ncm byte export --model build/byte-pilot \
    --out build/byte-inference
target/release/dblocks ncm byte chat --model build/byte-inference --jsonl
```

The generated instrument has logical chains with irrelevant branches, integer
addition, and short arithmetic programs. Labels and trace steps are computed
from the rendered premises. Flip and hold variants share one split group;
test chains are longer and test numbers occupy a separate range. This is a
small qualification instrument. A useful specialist still needs a sufficiently
large, varied instruction corpus with appropriate provenance. The pilot recipe
does not establish useful reasoning or general assistant quality.

Import external data with `ncm byte pack --train train.jsonl --validation
validation.jsonl --test test.jsonl --out PACK --prompt-bytes 1024
--response-bytes 64 --trace-steps all,1,0`. Each JSONL record has this schema:

```json
{"id":"example-1","group":"problem-1","prompt":"Add 3 and 4.","answer":"7","family":"addition","trace":["3 + 4 = 7."],"history":[],"pairs":[]}
```

`ncm byte import` also reads the existing Nina `prompt`/`answer` JSONL, maps
`field` to the evaluation family, and preserves publisher metadata and input
file hashes in each record's `provenance`. It only accepts explicitly supplied
trace steps. Without `--test`, it holds out complete training groups using the
declared seed and fraction. Over-width questions exclude their complete group;
the import report records the excluded record and group counts. Repeated
`--train`, `--validation`, and `--test` arguments mix canonical instruction
files and generated curricula while preserving split integrity.

For example, import the existing local text corpus with `--trace-steps 0`,
then combine its `records/{train,validation,test}.jsonl` with the corresponding
generated curriculum files using a second import and `--trace-steps all,1,0`.
The resulting three-stage pack works with `experiments/ncm_bytes/laptop.json`.
A pack made with `--trace-steps 0` needs a one-element `stage_steps` recipe.
Existing BPE binary IDs are never converted by treating them as byte IDs.

`history` contains complete `question`/`answer` turns. Optional pair entries
contain `id`, `perturbed`, and `flip`; both sides must occur in the same group
and split. IDs must be unique. Groups and complete framed prompts cannot cross
splits, and a repeated prompt cannot have conflicting answers. Questions must
fit completely. Long targets become continuation rows with no invented EOS at
window boundaries; every next prompt is the preceding prompt/response tail.
The loader verifies file hashes and re-derives aligned and codec targets from
the source records, including the joined codec corpus. The training records
are shuffled once with the pack seed and retain that order across stages.

`experiments/ncm_bytes/laptop.json` supplies a width-256, two-block recipe with
60,000 candidate updates. At batch 8 and response width 64 this schedules
30.72 million target positions, including padding and repeated passes. Those
positions are not a count of unique training bytes. The independently trained
single-step arm uses explicit stage budgets of 13,500, 13,500 and 40,500 updates.
These budgets come from a short width-256 preflight with 1,024-byte prompts,
where equal update counts cost the two-step model about 1.13 times as much
matrix work. The generic default of multiplying updates by recurrent depth
does not match work at this shape. Recheck the allocation when changing widths
or prompt sizes. Qualification compares the completed runs' recorded matrix
work; the preflight does not establish that their final budgets will match.
Native update checks reject non-finite or unacceptable updates.
The laptop recipe allows 96 continuation windows, covering the imported
training answers at response width 64. Use `--max-windows 96` with `qualify`
or `evaluate` to score that same response budget; their CLI default is 16.
The trainer saves each generator update's measured duration, median, p95, declared
`step_p95_budget`, and its alert in `status.json`. A measured projection above
`max_training_days` stops with resumable state; the laptop recipe allows at
most ten days and ten million generator parameters. NCM generation call
counts are separate from training work.

Checkpoint selection uses only validation. `qualify` scores the fixed candidate
and its independently trained single-step baseline on test data, including
exact terminated bytes, valid UTF-8, strict flips, holds, and latency. The
`min_cases` requirement counts independent problem groups, not correlated
variants. Missing measurements, unmatched work, absent gain, or failed quality
thresholds remain failed requirements. Inference depth overrides are ablations
and do not replace the separately trained baseline.

`generate` and `chat` load native weights and perform neural generation at
every window. They stop when EOS wins or the declared window limit is reached;
the JSON result preserves raw bytes and termination status. UTF-8 is decoded
after complete windows have been joined. Chat evicts whole oldest turns when
necessary, and refuses a new question that cannot fit. Exported bundles carry
native weights, metadata, and verified codec binding, without optimizers or a
dependency on the original training directory. Measure a loaded bundle with
`ncm byte benchmark --model BUNDLE --prompts test.jsonl --out benchmark.json`;
the optimized-build report includes every response latency, median/p95, load
time, output bytes per second, and peak process RSS where available.

### Byte geometric reasoner: `train-geometric-bytes` and `geometric-eval`

`dblocks ncm train-geometric-bytes` integrates Sophontic's Geometric
Reasoner programme (Michels, Sophontic Inc., 2026) as a byte-level NCM
model: a clean-room Rust reimplementation of its *ideas* — the COCONUT
staged curriculum, the MiniBench task families, and Perturbation Paradigm
strict-flip scoring — trained end-to-end on raw bytes through the sealed
`train-bytes` pipeline above. No upstream code, data, or checkpoints are
used. The coarse NCM concept levels are the latent thoughts between prompt
and answer (continuous vectors, relaxed for `T` thinking steps per level
call); the finest lexical level crystallises the answer bytes. See
`src/ncm/geom_reasoner.rs` for the module contract, attribution, and the
upstream licence summary (manuscripts CC-BY-4.0; upstream code/checkpoints
BSD-3-Clause with an Explicit Patent Reservation — no patent licence is
conveyed by that grant, and none is claimed here).

The generator is deterministic from `--seed` and computes every answer
during construction across six families (`C1`, `C2`, `C4`, `D1`, `D2`,
`D3`). Each task appears as a counterfactual pair (a load-bearing premise
change flips the Yes/No answer) rendered at two curriculum stages:
**A** carries an explicit `Trace:` line before `Answer:`, **B** omits the
trace entirely. The current random-window trainer mixes these document
forms; it does not schedule progressive trace removal or establish that
reasoning has been internalised. Corpus files land in `<run>/geom-corpus/stage-{a,b}.txt` with a
`pairs.jsonl` (`id`, `family`, `stage`, original/perturbed prompts and
answers); those files are the `train-bytes` sources, so `verify-bytes`
hails them by hash like any other source.

```sh
dblocks ncm train-geometric-bytes --out geom-run --seed 42 --per-task 16 \
    --tokenizer-steps 300 --steps 300
dblocks ncm verify-bytes --dir geom-run
dblocks ncm geometric-eval --dir geom-run            # re-score, any time
dblocks ncm geometric-eval --dir geom-run --max-pairs 12
```

After training (unless `--no-eval-pairs`), the command generates greedily
for both members of every pair — stage A prompts ask for the trace, stage B
prompts are bare questions — and appends strict-flip metrics (both answers
correct and different) overall and per family/stage to the report, writing
`geom-eval.json` (full per-pair outcomes included) into the run directory.
`geometric-eval` re-runs that scoring on a finished run against its sealed
manifest. Tiny-step smoke runs will report flip rates near zero; that is
the honest reading of an untrained model, not a pipeline failure. This
generator is MiniBench-*spirit*, not the upstream MiniBench dataset, and
upstream's published 124M flip rates were measured on a GPT-2/COCONUT
substrate this crate does not have — do not compare numbers across them.

`ncm perturb generate` supplies a separate flip/hold instrument with decoy
branches that defeat the majority-polarity shortcut. Its optional `--corpus`
exports each unique side once as a BOS/EOS-framed byte document, ready for
`train-bytes`. `ncm perturb evaluate` runs a sealed byte model directly on
these pairs, using neural generation throughout. It saves raw token rows,
strict-flip and hold scores, abstentions, and measured level calls and
recurrent updates for configured, single-update, and zero-update arms.
The zero-update arm is an inference ablation with the same learned weights,
not an independently trained baseline. Full prompts, including the response
separator, must fit the checkpoint's prompt width; truncation is refused.

```sh
# Two steps check the pipeline; they do not train a useful reasoner.
dblocks ncm perturb generate --seed 7 --out train-pairs.jsonl --corpus train.corpus.bin
dblocks ncm train-bytes --corpus train.corpus.bin --out byte-reasoner \
    --prompt-len 1024 --tokenizer-steps 2 --steps 2 \
    --tokenizer-batch-size 1 --batch-size 1
dblocks ncm perturb generate --seed 11 --out eval-pairs.jsonl
dblocks ncm perturb evaluate --dir byte-reasoner --pairs eval-pairs.jsonl --out eval.json
```

Use separate training and evaluation pairs. The report records pair and
checkpoint hashes but does not certify split separation. The original
`geometric-eval` defaults to the training generator's own pairs, so treat
those results as a reconstruction check, not a generalisation score.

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

### Native research controls: science readout harness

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

The code packer lives in-tree at `tools/nina/pack_code_corpus.py` (with
`tools/nina/gate_view.py`): gate-aware line-boundary chunking against the
trainer loader's own AntiCheat gate, whole-file screening (a file drops
entirely on any non-chunk-only rejection, so a cheat split across chunks
cannot leak half in), base/expert quota partitioning with a frozen base
(`--base-from`), the Q05 near-duplicate family split, and exact-duplicate
holdout quarantine. Its `jobs` subcommand writes the `specialist-job/1`
queue files (pack → base train/export → per-language expert/eval/finetune)
with steps sized `min(20 tokens/param × params, 2 × pack tokens) / mean
supervised tokens per row` from the pack manifests; `upcycle-jobs` adds
`--init-expert-from field/general` to existing expert jobs. The companion
builders (`tools/nina/worked_lessons.py`, `balance_rotation.py`,
`evidence_features.py`) emit worked-example rows, label-balanced rotations
and evidence-feature prompts; `python3 tools/nina/test_pack_builders.py`
covers all of it.

Compute-matched comparisons live in `src/matched.rs`: every score that
claims progress should sit beside a plain causal baseline trained on the
same data with the same `6·N·D` budget (`matched::baseline_row` attaches
the row and refuses to read incomparable budgets as a win). The student
trainer records its budget in every checkpoint (`extras.training_compute`,
counted across resumes and rollbacks), and `expert_modules bpb
--baseline-score SCORE --checkpoint CKPT` attaches the row to its report.
AntiCheat's gate thresholds are registered in `gates-v1.json` and checked
against the code constants by the `gate_thresholds_match_their_record`
certificate (`src/gates.rs`): drift between the record and the code fails
`dblocks verify`.

- `inventory --plan P --root R --out I.json` reports each download-plan entry
  as `verified`, `found`, `partial`, `corrupt` or `absent`, with planned,
  present and verified bytes kept apart. `--verified-out M --name N` writes
  the named verified subset. `require-verified --manifest M --name N FILE...`
  fails unless every file's size and SHA-256 are listed. `corpus build-field`
  enforces the same rule when its config sidecar sets
  `"verified_manifest": {"path": M, "name": N}`, and the triskele trainer
  `triskele-nina-demo` sibling checkout's `tools/train_ncm.py` accepts `--require-verified-manifest` (external tool; not in this repo).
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
- Gate: triskele (sibling checkout) `tools/codec_gate.py --fixture rows.jsonl --binary dblocks
  --codec C` reviews a byte codec at any answer length. It stitches long
  answers by default, and `--no-stitch` scores them as failures. Fixture
  reviews add `language` and `language_x_length` slices. `--domains
  domains-v1.json` checks the field and language keys and lists the domains
  that have no cases.
- Job: triskele (sibling checkout) `tools/train_byte_codec.py` runs as one resumable command.
  It writes aligned byte corpora, trains, lexicalizes and gates the codec,
  then writes `DONE.json`, but only after the gate passes.
- Multi-window generation (opt-in, library only, unqualified):
  `ncm::generator::generate_windows` makes window `k` one `generate` call
  whose prompt is the last `P` tokens of the prompt followed by windows
  `1..k`, and stops at the first EOS or PAD or after `max_windows`. Window 1 is
  exactly the single-window generator (same prompt and seed); window `k > 1`
  draws with `step_seed(seed, k - 1)`. Nothing calls it by default and no
  command exposes it yet (`ncm generate --max-windows`, continuation pairs in
  the packs and a qualification on the 257-1024-byte band are the next
  steps). No generator has been trained with an earlier answer window as its
  prompt, so continuation windows are outside every current generator's
  training distribution.

Changing the codec changes the code targets, so every NCM generator paired
with a codec needs retraining against the new codec. Generators record the
digest of their codec. Old generators keep decoding through their old codec,
and that path is unchanged.
Nina trains a multiscale residual-VQ codec with `dblocks ncm tokenizer train`.
The concept-field generator uses the frozen codec and combines geometric
scoring with latent vector updates at each NCM level. The 4B worker recipe
uses two latent updates per level. At inference, Omni passes the current
question and a bounded Subnext working set to `dblocks ncm generate
--prompt-stdin --json`. Subnext stores durable context, and the generator
reports its level calls and trunk evaluations. [Omni contract](https://github.com/s-b-repo/omni/blob/main/docs/CONTRACT.md#the-native-nina-route)

### Training resources

| Resource | Verified work and limits |
|---|---|
| Laptop, i5-1235U, 12 threads, 23 GiB RAM | CPU pilots, corpus preparation and checkpoint replay. Release-build samples measured 3.9 GFLOP/s for the tiny codec and 2.7–15.3 GFLOP/s for generator widths 64–512. |
| Standard public GitHub Ubuntu runner | 4 vCPUs, 16 GB RAM and 14 GB SSD per job. The capacity run completed 40 independent Geometry3K fits of 384 updates each, peaked at 20 active fits, and verified 80 checkpoints. |
| Single discrete GPU worker | The self-hosted workflow uses one WGPU device. Profile peak memory, scratch disk, sustained non-padding tokens per second and resume on the actual device. A 24 GiB card can run smaller pilots. |
| Multi-GPU worker group | The native gradient probe compares synchronized CPU ranks with a full-batch update on one machine. Production multi-host collectives and sharded resume still require implementation and profiling. |

The 40-job run validated independent fits. One hosted checkpoint resumed on
the laptop at step 192 and agreed on all 120 development predictions through
step 384. The two final weight hashes differ. The local gradient probe with a
trained codec passed at two and 40 ranks. The four-step codec exceeded the
gradient tolerance at 40 ranks, so the hosted preflight checks two ranks.
[Hosted capacity run](https://github.com/s-b-repo/unifur/actions/runs/44946149797)
· [Gradient probe](../examples/ncm_grid_probe.rs)

Standard hosted jobs have a six-hour cap. GitHub lists 20, 40 and 60 concurrent
standard jobs for Free, Pro and Team respectively. Concurrent jobs each get
their own VM and memory. GitHub lists larger CPU runners up to 96 vCPUs and
384 GB RAM and a larger GPU option with a 16 GB T4. Access and billing depend
on the repository's account and runner group.
[Hosted runner specs](https://docs.github.com/en/actions/reference/runners/github-hosted-runners)
· [Actions limits](https://docs.github.com/en/actions/reference/limits)
· [Larger runner specs](https://docs.github.com/en/actions/reference/runners/larger-runners)

The proposed **3.98 billion generator parameters per text model** use 35
blocks, width 3,072, 48 heads and aligned 1,024-byte prompt and target
records. FP32 weights, gradients and two AdamW moments alone take about
64 GB (59 GiB). A checkpoint retaining weights and both moments needs
roughly 48 GB (45 GiB) of uncompressed tensor data before codec files,
staging copies and retained checkpoints. The full fit and its wall time
are unverified. Qualify one full replica per device or verify the sharded
backend, then estimate duration from measured throughput at the chosen
batch and sequence size.

### Dispatch a worker

Run the public four-step codec and generator preflight with the [Nina worker workflow](../.github/workflows/nina-worker.yml).

```bash
gh workflow run nina-worker.yml --repo s-b-repo/unifur --ref main -f mode=preflight
```

For a full fit, set the repository variable `NINA_WORKER_ROOT` to durable
storage on the authorized runner labeled `nina-gpu`. Place the corpus under
`$NINA_WORKER_ROOT/corpora/$corpus_id` with `manifest.json` and each of
`{train,validation}.{aligned,codec}.bin`. The [worker script](../experiments/model_matrix/nina_worker.py)
validates the hashes, record widths, split counts and disjoint packed IDs.
The current combined instruction pack has 145,310 training and 7,662
validation records, with about 33.0 million non-padding target tokens per
training pass. Its inputs include an expanded pool of 120,807 training and
6,711 validation pairs and 110,178 packed longer-response records. The
367 million byte-token field archive is a separate corpus. Track unique
target tokens and repeated exposures explicitly if the campaign also targets
four billion **training tokens**.

```bash
records=$(python3 -B experiments/model_matrix/nina_worker.py \
  validate "$NINA_WORKER_ROOT/corpora/$corpus_id" | jq -er .records.train)
codec_steps=$(( (records + codec_batch - 1) / codec_batch ))
recipe=(-f stage=codec -f corpus="$corpus_id" -f run_key="$run_key"
  -F steps="$codec_steps" -F batch_size="$codec_batch" -F checkpoint_every="$save_every")
gh workflow run nina-worker.yml --repo s-b-repo/unifur --ref "$training_ref" \
  -f mode=gpu-qualify "${recipe[@]}"
gh workflow run nina-worker.yml --repo s-b-repo/unifur --ref "$training_ref" \
  -f mode=gpu-fit -F stop_at="$next_step" "${recipe[@]}"
```

Pin `training_ref` for both stages and any retries. Wait for qualification
before the first fit. Qualification performs four updates of the full
schedule and reloads a verified model and optimizer after the first step.
It records end-to-end non-padding target throughput, peak host RSS, sampled
GPU framebuffer use and the runtime, corpus and recipe fingerprints. Use
a discrete WGPU accelerator with NVIDIA or AMD Linux framebuffer telemetry.
Generator qualification checks the FP32 parameter-state lower bound and
room for two checkpoint writes before allocating the model.

Set `next_step` to an absolute optimizer step above the saved step. Choose
slices that fit the workflow's 300-minute runtime and retain the planned
total `steps` across retries. Training uses that total for the learning-rate
schedule and visits prepared records in order. The codec must finish
before generator qualification. Use the same run key and corpus with
`stage=generator` and the generator batch and step counts. Set
`validation_windows` in both dispatches if the chosen GPU needs a smaller
validation batch. Keep the runtime, matching codec and generator, and both
`.state` sidecars together. Cosine is the default. WSD remains available for
measured comparisons.

The standard generation path reuses prompt embeddings, masks, the frozen
concept metric and fixed codebook statistics. On the local CPU parity set, 64 greedy and eight
seeded sampling requests reproduced the previous reports. For public
release, verify clean-restart reproducibility and evaluate long-answer
reconstruction, held-out answer quality, geometry and external-context
behavior.

### Reproduce the compact grounding pilot

The [grounding scripts](../experiments/nina_grounding/) build paired questions
with two different supported answers, related distractors and evidence-free
controls. The codec defaults to 16-byte targets with balanced frequencies,
disjoint synthetic values and 160 ordered updates. Evaluation uses different
source identities and paraphrased questions.

```bash
cargo build --locked --release --bin dblocks
pilot=experiments/nina_grounding
run=$(mktemp -d)
python3 -B "$pilot/grounding.py" prepare --out "$run/corpus"
python3 -B "$pilot/pilot.py" --data "$run/corpus" --out "$run/codec" \
  --codec-only --threads 3 --val-windows 24
tokenizer=$(jq -er '.tokenizer.path' "$run/codec/codec.json")
python3 -B "$pilot/grounding.py" oracle --cases "$run/corpus/test.jsonl" \
  --tokenizer "$tokenizer" --out "$run/codec-test.json"
```

The codec reproduced 60 of 72 targets through EOS, including 24 of 36
supported answers. The generator trained with this codec scored 0 of 36
on the supported holdout. `--no-balance-codec`, `--no-augment-codec` and
`--no-ordered-codec` provide corpus and training controls. Use
`grounding.py evaluate` to score a generator with the same cases.

`grounding_stress.py` uses the pinned Subnext reader and answerability
models to measure the trade-off between abstention and exact supported
answers. Set `NINA_SUBNEXT_SCRIPTS` if Subnext is outside the sibling
checkout layout. Pass the public SQuAD 2.0 development set with
`--squad-dev`, the prepared corpus with `--corpus`, the Subnext model
directory with `--model`, and a report path with `--out`.
[Subnext semantic model setup](https://github.com/s-b-repo/subnext/blob/main/README.md#learned-retrieval-for-compact-evidence) · [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) · [Selective QA under domain shift](https://aclanthology.org/2020.acl-main.503/)

GLM-5.2 uses index reuse to reduce repeated attention selection. The
Nina runtime applies the related idea to tensors fixed within one request.
Subnext's hybrid shortlist and reranking follow the same broad two-stage
pattern as the context selection studied by DeepSeek and MiniMax.
[GLM-5.2](https://huggingface.co/blog/zai-org/glm-52-blog) · [DeepSeek-V4](https://arxiv.org/abs/2606.19348) · [MiniMax Sparse Attention](https://arxiv.org/abs/2606.13392)

### Gate a trained candidate

Stage `cases.jsonl` and `policy.json` under
`$NINA_WORKER_ROOT/evaluations/$run_key` and dispatch `mode=gpu-release-eval`
with the corpus, run key and training revision. Set the worker variables
`NINA_OMNI_BIN` and `NINA_DCR_BIN` for the external-context cases.

Each case carries `id`, `field`, `source`, `prompt` and `answers`
(accepted answer strings). Context cases also carry `context.relevant`
and `context.distractor` source text. The policy gives
`min_codec_token_accuracy`, a `fields` map with `min_cases` and
`min_accuracy` for every trained field, and a `context` section with
`min_cases`, `min_relevant_accuracy` and `min_distractor_accuracy`.
Use reviewed held-out questions with answers that normalized exact match
can score. The evaluator checks case IDs and normalized prompts against both
packed splits, verifies the checkpoint digests, and compares one and two
latent updates. It uses isolated Subnext stores for the context controls
and writes the pass or fail report and fingerprints to `report.json`.
[Evaluator source](../experiments/model_matrix/nina_release.py)

### Native research controls: `dblocks nina research`

Use `dblocks nina research check-grader` to check the seven pinned numeric
fixtures. `compare` scores a single greedy output per case under a shared
limit. The report keeps every planned case in its denominator and records
strict correctness, semantic correctness, output status, paired gains and
losses, and joint correctness on reworded and answer-changing pairs. The
`runtime` command crosses two checkpoints with two runtimes using the same
case plan. Use its per-case output comparison to detect changes that leave
aggregate accuracy unchanged.

`first-draws` joins the first prediction for every scheduled case, with
coverage broken out by skill or length slice. Its report records pending
draws, timeouts and incomplete outputs. Wait for its readiness flag before
spending a retry budget. The archived capped pass decoded 58 of 96 prompts,
including ten multiplication prompts and zero division prompts. `early-rank`
requires both rungs to cover every candidate and seed on the same cohort.
The historical science ranking reversed all three pairs from 60 to 120
updates, so use the early screen for integrity and minimum-quality checks.

```bash
RAYON_NUM_THREADS=2 MATMUL_NUM_THREADS=2 dblocks nina research arithmetic \
  --cases experiments/nina_research/arithmetic-cases.json \
  --out-dir runs/arithmetic-96
```

The CPU pilot checks arithmetic independently and rejects any additive or
multiplicative family shared by training and development. It fits two seeds
with verified labels and two matched scrambled controls. The controls keep
the same answer histogram, byte lengths and supervised positions. The run
directory records the protocol before fitting, every attempt's elapsed time,
the checkpoint digests, and the two CPU readouts for each fit. Use
`--prepare-only` to inspect the protocol and byte masks before scheduling fits.

Advancement requires both solver seeds to beat the train-only majority and
their matched controls on canonical cases, improve on alternate phrasing,
and answer both members of at least one answer-changing pair. In the original
research the 384-step solver arms got 4/96 and 3/96, with zero jointly correct
answer-changing pairs. Both fit all ten repeated training mappings. The
result closed that recipe at development.

`science-screen --development PATH --out-dir DIR` preserves unabridged
science prompts, supplies the first- and longest-answer reference scores,
and prepares four-choice rotations for `positions`. The historical 256-byte
screen included 131 of 297 cases. The full plan retains the over-width slice
for a longer-context evaluation. `long-record-validation --source PACK
--out-dir DIR` verifies the existing byte pack, excludes normalized stems
seen in raw training, and emits aligned and codec validation views together.
The historical pack yielded 7,531 clean rows and a 384-row stratified screen.
Treat both fast screens as development evidence. The retained research plan
defines the separate family-disjoint confirmation gate.

During a dense masked `lm train --accumulate N` run, `--accumulation-weighting
auto` pools the loss and gradients over the accepted supervised targets.
`tokens` requires a poolable objective, and `microbatches` selects the
equal-window weighting. Resuming uses the reduction recorded in the sidecar.
Keep the optimizer and state JSON with the weight file. LM and student
snapshots retain distinct training boundaries when canonical weights repeat.
The archived control measured the difference using windows with six and ten
targets. Compare effective target exposure before interpreting a throughput or
accuracy change. [Accumulation study](https://huggingface.co/blog/gradient_accumulation)

#### Evaluation contracts and staged releases

`nina research benchmark freeze` binds an ordered case file to a JSON spec
containing `incumbent` and `challenger` model pins, a `readout` pin and a
`policy`. A model pin identifies weights, config and an optional codec by
SHA-256. The readout pin records the binary, prompt and decoder digests,
route, backend, precision, fallback, seed, thread count, batch size and
timeout. The command records its own executable digest as the scorer.

For each arm, pass `benchmark append` a batch with its plan digest, arm,
model and readout pins, zero-based start index, elapsed milliseconds and
ordered predictions. An identical retry is idempotent. `benchmark decide`
counts all ordered outcomes, protects the named slices, and weights
questions by family. A quality policy takes
`{"quality":{"minimum_gain":0.05}}` as its objective. An efficiency policy
takes `{"efficiency":{"minimum_wall_saving":0.10,"maximum_accuracy_drop":0.01}}`.
Specify minimum families, answer coverage and the per-arm wall budget in
both policies.

Use `benchmark freeze-confirmation` with the qualified development plan,
both development journals and a fresh case file. Keep the confirmation case
file and journals in the evaluator's storage. The decision reports aggregate
counts and a one-sided 95% lower bound from paired family resampling. Use
`bundle --root DIR stage` with a request containing the confirmation
inputs, pinned runtime shadow matrix, staged readout and release assets.
Staging verifies both checkpoints across the two runtimes, copies checked
bytes and writes the manifest last. `activate` compares the expected
generation before changing the reference. `rollback` verifies the stored
previous generation before switching back.

#### Publisher targets, grounding and training exposure

`publisher-answers` takes the archived publisher lessons with rendered
questions and answer letters, plus the structured development file from
`science-screen`. It compares the letters and publisher answer text at
the same model width, seed, context and ordered row exposure. Each corpus
row occupies one complete record. The saved plans measure intact and
longer prompts, swapped questions, output status, supervised targets and
fit and scoring time. Use `--prepare-only` to inspect the contracts.
The equal-row trial reports target bytes and wall time for each arm.

`grounding` reads independent labels, supporting passages and two foil
sets, then runs the local block retriever on the corresponding context
world directories. It reports retrieved and fully rendered support, with
literal answer coverage identified explicitly. The five plans cover
gold, retrieved, omitted, irrelevant and contradictory evidence.
`infer` runs a byte LM over one such plan. `score` reports strict and
semantic results for its predictions, including explicit abstentions.

`corpus-audit` takes a source manifest pinned to a JSONL ledger of record
IDs, families, splits, source revisions, prompts and completions. It
reports approved training records, exact normalized prompt and family
conflicts, and intact short, long and over-width counts.
`verified-yield` audits the first wave before allowing retries, checks the
parent and verifier digests, and reports admitted families, target
diversity and wall cost under a pinned policy.

Use `nina research padding-check` to measure variable-width CPU
qualification. A qualified `lm train --trim-right-padding` run retains
each supervised prefix and records processed positions and supervised
targets separately. The trainer requires the CPU fixture to meet the fixed
loss and gradient tolerances. Resume with the saved padding policy.

Trimming is exact in real arithmetic for the dense trunk the gate requires
(no dropout, no MoE/MoSME balance term, no MTP): the measured remainder is
summation-order noise between matrix shapes, proven by a same-shape
trailing-token swap control that moves retained logits and gradients by
exactly 0.0. The qualification tolerances are set from a 17-case scan
(seeds, contexts 16–256, trims, batch 2/4/8, widths, depths): worst
gradient residual 4.758e-5 and worst loss residual 1.431e-6, tolerances
`1.5e-4` / `5e-6` (three times the worsts, rounded up), enforced at
run time against the same scan envelope and certified by
`right_padding_scan_worst_loss_within_tolerance` and
`right_padding_scan_worst_gradient_within_tolerance`. Trimming stays
opt-in (`--trim-right-padding`, default off).

### Converted XSum checkpoints

The native Rust CLI also loads the converted Hazy Research XSum release with
MoSME routing and geometric scoring. The bundle includes the trained codec,
shared generator and 17 initially byte-identical expert shards with
`specialized_training_steps: 0`. The optional adapter fits expert output
biases. Full expert specialization and public instruction quality need
their own training and behavioral evaluations. [Upstream XSum weights](https://huggingface.co/hazyresearch/ncm-checkpoints/tree/main/xsum)

| Native XSum probe | Result |
|---|---|
| Shared-prefix adapter training | Source passes fell from 4 to 1 and concept-level passes from 36 to 33. The original release probe returned identical adapter biases and held-out losses. |
| Pooling before the value projection | The isolated diagnostic moved from 360 to 48 value projections with maximum FP32 difference `8.94e-8`. |
| Certified integer attention | All 48 decisions matched the full integer reference, and 32 of 1,440 token scores were skipped. Agreement with the floating-point readout was 46/48. |
| Generation and certificates | The reference comparison matched 200 concept codes and 48 output tokens. At that build the XSum build passed all 34 NCM certificates with LTO disabled, and the integrated build then passed all 36 NCM and eight NCM-decode certificates. (Historical counts — current source carries far more NCM sources; recount with `dblocks verify --group ncm` after rebuilding.) |

Shared-prefix reuse is the adapter training default. The pooled projection
comparison and integer readout run on demand with
`--attention-certificate`. Generation uses its floating-point path.
An integrated two-thread debug replay reproduced the training pass counts
with maximum differences of `3.63e-7` in adapter biases and `1.06e-5` nats
in held-out losses. Record the build and thread settings with parity results.

```bash
CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
  cargo build --locked --release --bin dblocks
target/release/dblocks ncm released --model weights/nina-1b \
  --prompt 'The library approved its revised opening schedule.' \
  --attention-certificate --json
```

Prepare `weights/nina-1b` with
[the release converter](../experiments/nina_1b/convert_release.py). Run
`ncm released-tune` with disjoint labeled training and validation JSONL
files, or dispatch the [CPU adapter workflow](../.github/workflows/nina-adapter.yml)
with the run ID of a labeled corpus artifact. Use `--no-share-prefix` for a
reference run with the same records and optimizer settings.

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
preflight: 13 certificates passed   # schedule + preconditioning + stats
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

### Quality profiles (`--profile legacy|q1`)

A quality profile is a named, frozen table of defaults (`src/defaults.rs`).
New runs get the newest profile, `q1`; `--profile legacy` gives every
historical default back. A run records the profile it resolved to as
`quality_profile` in its training state (LM, codec and generator configs), and
records nothing when it is legacy, so a legacy record is byte for byte a
pre-profile record. A resume uses the recorded profile, a record without the
key is legacy, and an explicit `--profile` that differs from the recorded one
is refused. A warm start (`--base-weights`, `--warm-start`) is a new run and
gets the newest profile. Explicit flags always win: a profile only fills
values the command line leaves unset. `dblocks verify --group defaults`
certifies that the legacy table is unchanged (frozen JSON, tolerance 0), that
an absent key reads as legacy, the resume rule, and that the `q1` LM schedule
is exactly the measured as-01 arm.

What `q1` changes, with the evidence for each value:

| Consumer | `q1` default (legacy) | Evidence |
|---|---|---|
| `lm train --lr-schedule` | `wsd`, decay over the last 20% to 0.1x (`constant`) | as-01, 3 seeds: test NLL 2.141/2.138/2.165 against cosine 2.376/2.376/2.397. No arm compared WSD with constant. Clipping stays off: the WSD arm ran without it. |
| `ncm train --lr-schedule` | `wsd` from 80% of the steps; a run whose decay would start inside the warmup keeps `cosine` (`cosine`) | Generator, 600 steps, 3 seeds: CE 4.676 and code accuracy 6.15% against 4.890 and 3.39%. |
| `ncm train --ordered-records` | on when `--aligned-records`/`--aligned-windows` (off) | Every packed response trained intact once per pass; a non-finite ordered batch is an error. No accuracy measurement. |
| `ncm train` codec qualification | refuses a codec without a separate `--val-corpus` and a held-out evaluation in its state; lexical codecs pass (off) | Grounding pilot: codec 60/72 targets reproduced while the generator scored 0/36. `--unqualified-codec` waives it (recorded). |
| `ncm tokenizer train` padding loss | PAD weight 0.05, balanced, when the corpus's pack `manifest.json` names a PAD id and no `--recon-pad-id` is given (none) | 675 against 501 of 1,334 exact; 13 against 0 of 331 at 65-256 bytes (confounded with a larger codebook). `ncm recipe` already used it. |
| `ncm tokenizer reconstruct` | stitches rows that are not one window long with the codec's recorded PAD id (refuses them) | Rows of exactly L are certified ID-for-ID identical either way. |
| `nina_science_eval prepare` | `--layouts all-positions --controls` (canonical, no controls) | Canonical scores are identical in both layout sets, so pinned canonical results (16/48, 43/122) still reproduce; the debiased score is added beside them (v2 dev: canonical 16/48, debiased 10/48). A resumed plan keeps its recorded layouts. |
| `nina_science_eval audit-splits` / `audit-data` | fail on overlap / skew (report only) | R03: 115 stems in training; A01: 947/1,434 'A' targets. |
| `lm tokenize`, `tblock train` | text screened by the training gate, offending blocks or lines dropped and counted (unscreened) | AntiCheat audit AC-04. |
| `lm train`, `ncm tokenizer train`, `ncm train` | refuse a training corpus without a matching `<corpus>.admission.json` (no check) | AntiCheat audit AC-04. `--unadmitted-corpus` waives it (recorded). |

**Admission records (AntiCheat AC-04).** `LanguageBatch::load` gates every
trace row; the token corpora other trainers read never met a gate. Under `q1`:

```bash
# Text: lm tokenize screens the file in blocks and writes the record itself.
dblocks lm tokenize --input notes.txt --out notes.corpus.bin
# Packers: screen JSONL rows (one verdict per row; the gate's summary on stdout).
dblocks cheat screen --input rows.jsonl --out verdicts.jsonl
# An existing byte-level pack: gate every record; refused if any offends.
dblocks cheat admit --corpus pack/train.aligned.bin --record-width 768 --prompt-width 512 --eos 257
```

The triskele packers (`pack_training.py`, `pack_full.py`, `pack_lessons.py`,
`train_byte_codec.py`, `train_chat.py`, and `pack_code_corpus.py` through
`expert_modules screen-traces`) screen their rows and write the records. A
record binds the corpus's sha256: a corpus changed after admission is refused.

Admission screens new data, so it runs the newest AntiCheat gate
(`GateVersion::LATEST`, V2: the red-team rules), routed by each row's own
`language` label the way the low-memory trainer's `--gate-version` loads
traces. `cheat screen --gate-version v1` screens by scanner family instead,
as `LanguageBatch::load`'s default gate does. A record names its version
(`"gate_version": "v2"`); a record without one was screened by V1 and still
admits its bytes.

The table also specifies the `q1` defaults of `examples/nim_distill_low_memory.rs`
(sampler `epoch-permutation`, WSD with a 20% decay to 0.1x, held-out bits per
byte on 512 rows, at least 12 kept checkpoints, run directory under `--out`,
an always-on finite-update check, the answer-letter preflight, warm-start LR
0.001 and full rotation cycles) in
`diffusionblocks::defaults::defaults(profile).low_memory_trainer`, and that
trainer reads it: see [Low-memory trainer run controls](#low-memory-trainer-run-controls).

### Low-memory trainer run controls

`examples/nim_distill_low_memory.rs` trains one group per update: trunk layers
from the last to the first, then one shared group (29 groups for the 28-layer
science student). Update `step` trains group
`(step / steps_per_group + group_offset) % groups` on row
`splitmix64(seed, step) % rows` of a ChaCha12 shuffle of the traces. Under
`--profile legacy` every control below is opt-in: without them, arguments,
stdout and arithmetic are the historical ones (the arithmetic is now
bit-reproducible; see **Determinism** below), and a recipe with offset 0 is
unchanged, so earlier checkpoints resume. Each checkpoint's
`student.state/state.json` `extras` records `group_cursor` (`next_group`,
`updates_into_group`), `sampler` (version, row count, shuffle seed),
`dataset_events` (`warm-start` and `prefix-extension` with previous and new
row counts and digests), `build_provenance`, `trainer_source_sha256` and
`host` (backend, CPU model, AVX2/AVX-512, compute threads).

**Profiles.** The trainer reads `defaults(profile).low_memory_trainer`. A new
run (and a warm start with `--init-weights`) takes the newest profile, `q1`,
unless `--profile legacy` is given; a resume takes the profile its checkpoint
recorded, a checkpoint without `quality_profile` (every checkpoint written
before profiles) is `legacy`, and a different `--profile` on a resume is
refused. Explicit flags always win; the boolean controls take `false` to turn
a `q1` default off (`--trace-preflight false`). A non-legacy run prints
`{"quality_profile": ...}` (the resolved values) first and saves
`quality_profile` in its recipe; a legacy run prints and saves exactly what it
did before. Under `q1`, a run with no explicit flags gets: `--sampler
epoch-permutation`; `--lr-schedule wsd` (decay over the last 20% to 0.1x);
held-out bits per byte on 512 rows (with `--heldout-traces`); 12 kept
checkpoints and `--run-dir <out>/run` (with `--out`); the finite-update check
on every step; `--trace-preflight`; `--lr 0.001` for a warm start (from
scratch, 0.01 as before); `--freeze-degenerate-routers`; the divergence
guard, with checkpoints also at steps 500, 1000 and 2000 (see **Divergence
guard** and **The 2026-11-29 base divergence** below); full
rotation cycles for a new rotating run; and a check that `--traces` and
`--heldout-traces` are the bytes a `manifest.json` beside them records
(`files.<name>.sha256`; `--unverified-traces` trains anyway and is recorded).
Without `--lr`, a resume uses its recorded rate, and a resume takes the guard,
`--warmup-steps` and `--relative-step` from its recipe: a recipe without them
(every checkpoint written before 2026-11-29, q1 ones included) resumes without
them, bit for bit.

**Host records.** A resume compares the host in the checkpoint's
`extras.host` with this one. A different backend or CPU class (model or vector
extensions) is refused unless `--allow-host-change`: bits are reproducible
only within one class. A different thread count alone is reported. Either
change is printed as `{"host_change": ...}` and kept in `extras.host_changes`
and the run record; `run.json` also records `resources.host`. A checkpoint
without `extras.host` resumes as before. Moving a run to another machine, or
later to a GPU backend, is that one flag.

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
| `--all-groups` | One group: every parameter trains on every update (pretraining a base whose gradients fit). Saved in the recipe. |
| `--sampler epoch-permutation` | Every row once per epoch, in a seeded per-epoch permutation indexed by the step (resume-exact). Saved in the recipe and as the sampler version. `q1` default. |
| `--lr-schedule wsd` (`--wsd-decay-fraction 0.2`, `--wsd-floor 0.1`) | `--lr` as the stable phase, then a linear decay to `floor x lr` over the final fraction of `--steps`. Saved in the recipe. `q1` default. |
| `--heldout-bits-per-byte` | The held-out metric is bits per byte (summed completion NLL / ln 2 / supervised completion bytes). Saved in the recipe. `q1` default with `--heldout-traces`. |
| `--keep-checkpoints N` | Keep the newest `N` published checkpoints, never the one `best.json` pins. With early stopping and `--out`, `best.json` names the best held-out checkpoint; an early stop exports it, and the done marker names it as `export_checkpoint`. `q1`: 12. |
| `--scan-prompt-secrets`, `--gate-version v2` | The loader also drops rows whose prompt holds a credential; gate with that AntiCheat gate version, routed by each row's `language` label. Absent `--gate-version`, the profile's gate runs: `q1` is V2 by label with the calibrated mixing pairs (the audit-measured C/C++/PHP false switches), `legacy` is V1 patterns-only, byte-identical to the historical loader. Both saved in the recipe when by-label routing is on. |
| `--learned-model F --learned-threshold T` | Stack the learned second-opinion layer (`MlCheatModel` artifact `F`) behind the pattern gate: a trace the patterns pass whose learned score reaches `T` in [0, 1] is dropped anyway. Opt-in (no artifact ships with the repo; `T` is the operator's calibrated operating point). Both are required together and recorded in the recipe with the model's sha256. |
| `--backend ndarray\|wgpu\|cuda --device D` | Compute backend. `ndarray` (default) is the historical CPU path, bit-identical. `wgpu` (`discrete:N`/`integrated:N`/`virtual:N`, default `discrete:0`) and `cuda` (ordinal, default 0) are cfg-gated on `--features wgpu`/`cuda`: the model is built on the CPU backend with the run's seed and moved over by record, so a fresh GPU run starts from the CPU run's weights. The backend is named in the checkpoint host record (`extras.host.backend`); a cross-backend resume is a refused host change unless `--allow-host-change`. Verified on WGpu/Vulkan (Iris Xe): step-1 CE identical to CPU, cross-backend parity ~1e-6. |
| `--batch-rows N` | Each update trains on the next `N` sampler slots (`slot(step,j) = step*N + j`), right-padded, on the mean of the rows' batch-1 objectives (`diffusionblocks::batchrows`, certified against the row-wise objectives). Default 1 is the historical step op for op. Recorded in the recipe and checkpoint sampler extras when above 1. |
| `--disk-guard [--disk-guard-reserve-mib M]` | Before each checkpoint write, the `--out` filesystem must hold at least 3x the last checkpoint plus `M` MiB (default 1024) free (`statvfs`); below that the run prints `paused_until_unix`, exits 75 and stages nothing (the queue's pause). `q1` default on (profile table `disk_guard`); a resume keeps the recorded rule. Saved in the recipe. |
| `--ema-decay D` | Shadow EMA of the weights, updated after every update and scored beside the raw weights at held-out windows (`ema_heldout` lines). The shadow and its update count are checkpointed with the run (`ema` record + `extras.ema_updates`); a resume of an older checkpoint without them restarts the shadow from the resumed weights. Saved in the recipe. |
| (checkpoint extras) `training_compute` | Every checkpoint records its run's training compute (`src/matched.rs`): supervised tokens counted over every accepted update — resumes carry the count forward, a guard rollback restores its checkpoint's count — beside the student's active parameters (`6·N·D`). Read back with `matched::student_training_compute` for a compute-matched baseline row. |
| `--train-expert ... --init-expert-from <box>/<key>` | Start a grown expert from a stored module's weights (upcycling from `field/general`), checked by digest. Saved in the recipe. |
| `--done-marker F` | Without `--export-expert`: written when the run stops, naming the last and best checkpoints. |
| `--profile legacy\|q1`, `--unverified-traces`, `--allow-host-change` | See **Profiles** and **Host records** above. |
| `--warmup-steps N` | With `--lr-schedule wsd`: ramp the rate linearly from `lr/N` to `lr` over the first `N` updates. Saved in the recipe (`lr_schedule.wsd.warmup_steps`; absent = 0). |
| `--relative-step` | Cap update `t`'s rate at `1/sqrt(t)` on top of the schedule (Adafactor's relative step, `rho_t = min(lr_t, 1/sqrt(t))`). Saved in the recipe (`relative_step`; absent = off). |
| `--tensor-telemetry F` | Append one JSON line per update to `F`: every trained tensor's parameter and gradient RMS, largest magnitude and subnormal count, preconditioned update RMS, step scale and second-moment extremes (column-wise; the names in the first line). Read-only: the arithmetic is unchanged. |
| `--freeze-degenerate-routers` | Leave every router parameter whose output has one column (a MoSME box router over one box, as in a base with only `field/general` or an expert run's one-box layout) out of training; the tensors are named on stdout and in the recipe (`frozen_degenerate_routers`). `q1` default for a new run. See **The 2026-11-29 base divergence** below. |
| `--divergence-guard` (`--guard-grad-factor 20`, `--guard-ce-rise 0.5`, `--guard-ce-patience 200`, `--guard-warmup 200`, `--guard-max-rollbacks 2`, `--guard-lr-factor 0.5`, `--guard-early-checkpoints 500,1000,2000`) | Roll back a diverging run to its newest healthy checkpoint at a lower rate, then stop with exit 86 (`diverged`) once the rollbacks are spent. Saved in the recipe. `q1` default for a new run; `--divergence-guard false` turns it off. See **Divergence guard** below. |

`--run-dir` writes:

- `heartbeat.json`: run id, pid and its `/proc` start time, host, state
  (`running`, `complete`, `failed`), last completed and last durable step,
  last checkpoint, rewritten after every update and checkpoint.
- `run.json`: the run record, written at start and rewritten after every
  checkpoint and at the end. It holds the label, hypothesis, command line,
  build provenance, trainer source digest, the manifest (recipe, seed, steps,
  trace identity, parent digest and intervention flags), the parent
  checkpoint, the exposure summary, checkpoints with release IDs, sizes,
  write times and `parameter_sha256` (below), peak RSS, mean and maximum step time, the
  exact median and p95 step time (`resources.step_time`, over every update this process timed),
  the RMS-cap counts and the early-stop history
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
commands are bit-reproducible in the same sense. Since 29 Nov the training
examples `ncm_decoder_tune`, `ncm_sequence_tune`, `ncm_grid_probe`,
`fused_scene`, `train_probe` and `queue_runner` install it as well (before,
seeded reruns of them differed: a codec gradient norm of 0.93958979845047
against 0.9395906925201416, identical after). The published-eval readouts
(`nina_arc_choice`, `nina_science_eval`) and the other examples do not.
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

**Divergence guard.** `--divergence-guard` watches three rules
(`experiment::guard`, recorded as `log-gradient-norm-ema-and-ce-ema-over-floor-v1`):
the EMA (decay 0.98) of `ln(gradient norm)` more than `ln 20` above its lowest
value since the guard armed (after 200 updates); the train-CE EMA (decay 0.99)
more than 0.5 nats above its lowest value for 200 consecutive updates; and a
non-finite loss, gradient norm or update from the first update on (without
the guard these stop the run with an error, as before). The log makes one
outlier row move the EMA by at most 2% of its log-ratio, so a single
10,000x spike is not a divergence and a sustained 20x rise is. On a
divergence the trainer prints `{"divergence": ...}`, picks the newest
published checkpoint before it whose saved guard state was *healthy*
(gradient-norm EMA within sqrt(20) of its floor and CE EMA within 0.25 nats of
its floor), or the state the process started from, moves the published
checkpoints after it to `<out>/diverged-<k>/`, reloads its weights, optimizer
and guard statistics, multiplies the rate by 0.5 (the whole schedule, floor
included), restores the early-stop state of that step, and replays from it
(the sampler is a function of the step, so the replay sees the same rows).
`{"rollback": ...}` names the detected step, the rule, the target and the new
rate scale; every rollback is also kept in each later checkpoint's
`extras.divergence_guard` (with the guard statistics and `healthy`) and in
`run.json`'s `divergence_guard`. After two rollbacks the next divergence
writes `<out>/diverged.json`, records the run as failed and exits 86; a resume
of that run is refused while the file exists. When `--done-marker` was given
the stop is recorded there too: `stop_reason: "diverged"` with the rule, the
divergence detail, the rollback ledger and the checkpoint the last rollback
went back to, so a caller reading the marker learns the run diverged instead
of finding no marker and re-submitting it. The exposure ledger keeps the
replayed updates (each again, after the rollback). With `--out`, the guard
adds checkpoints at steps 500, 1000 and 2000 so an early rollback loses
little. A rollback, a resume after one and the whole run stay
bit-reproducible (tests `test_guard_rolls_back_a_planted_spike_and_resumes_exactly`
and `test_guard_stops_as_diverged_after_its_rollbacks` plant a gradient spike
with the hidden `--divergence-drill STEP[:PASSES]`, which scales the loss by
1e6 from `STEP` on). `dblocks verify --group defaults` replays the recorded
2026-11-29 divergence through the q1 rules (they fire at step 1,212, 62 updates
after the onset, with the step-1,000 checkpoint still healthy) and updates
1-1,250 of the frozen-router arm F on the same rows (they never fire; the
gradient-norm EMA stays within 1.51x of its floor).

**The 2026-11-29 base divergence.** The base pretraining run (9.0M
parameters, `field/general` as its only box, lr 0.01, one row per update)
diverged at step ~1,150: median gradient norm ~3 to 96 (steps 1,151-1,200),
1,341 (1,201-1,250) and 36k-320k after, train CE 2.94 to ~3.8, every update
finite. Per-tensor telemetry of a bit-identical rerun (`--tensor-telemetry`;
the rerun at 4 threads reproduces the logged 8-thread run's every printed
digit) shows the cause: the four MoSME box routers, `trunk.layers.{1,3,5,7}.
mlp.Hierarchical.router.box_router.linear`, route among one box, so their
gate is the constant 1 and their true gradient is zero. Their measured
gradient RMS is ~1e-6, constant: the residue of the SIMD reciprocal in the
softmax and gate-renormalization backward (see **Determinism**), of constant
sign. It is exactly zero on every row of at most 30 tokens (17 of 1,300
updates), where the backend takes the exact scalar reciprocal, and nonzero on
every row of 35 tokens or more. Adafactor normalizes each tensor's update (`update_rms` 0.93 for these
tensors, the same as for tensors with real gradients) and steps by
`lr x param_rms`, so the routers grew by a factor of about `1 + lr` per update:
biases at 0.0098 per update and weights at 0.0054-0.0071 per update in log
terms, x4,000 and x100-760 by step 1,000, while every other tensor's RMS
moved by less than 10%. The first tensor whose gradient left its range was
layer 7's two-expert router (`expert_routers.0.linear.weight`, 10x its
median at step 1,148, the layer whose box router had grown most); it held 56%
of the squared gradient norm at step 1,150 and 99-100% from step 1,200 on:
the 36k-320k gradient norms are that one tensor. Subnormal gradients appeared
only from step 1,130 (the experts' `fc_in` of layers 7, 5 and 3). The step
time had already doubled before that: under the same host load, the rerun took
8.8-11.3 s/kB at steps 1,000-1,220 against 4.0-5.1 s/kB for a frozen-router
arm at the same moment (and 1.2x-1.7x a healthy arm's from step ~500, as the
routers grew), so the slowdown is the diverging state's, not the host's.
At lr 0.003 the same tensors had grown x19 (biases)
and x3.4-5.1 (weights) by step 1,000: the growth is `exp(c x sum of lr)`, so
a lower rate only postpones the divergence, to about step 1,150 x 0.01 / lr
(~3,800 at 0.003, ~11,500 at 0.001), far inside a 201,016-step run. Freezing
the degenerate routers removes the cause; the guard is the net for whatever
else comes.

The paired arms (seed 7, the base pack's epoch-permutation rows, WSD over
201,016 steps, 4 threads each; the q1 guard column replays each arm's recorded
updates through the q1 rules):

| Arm | Recipe | Updates run | q1 guard | Max gradient norm | Train CE 751-1,000 / 1,001-1,298 | Held-out bits/byte at 1,000 |
|---|---|---|---|---|---|---|
| control | lr 0.01 (the logged run, 8 threads) | 3,128 | fires at 1,212 | 3,959,298 | 2.967 / 3.292 | 4.146 (D) |
| D | lr 0.01, rerun with `--tensor-telemetry` (bit-identical) | 1,300 | fires at 1,212 | 27,517 | 2.967 / 3.292 | 4.146 |
| A | lr 0.003 | 1,438 | quiet | 39.6 | 2.929 / 2.833 | 4.045 |
| F | lr 0.01, routers frozen | 1,299 | quiet | 32.2 | 2.957 / 2.901 | 4.140 |
| G | lr 0.003, routers frozen | 1,299 | quiet | 27.7 | 2.977 / 2.893 | 4.134 |

Frozen, both rates run calmly through the steps where the base run diverged
(median gradient norm at updates 1,101-1,298: F 4.5, G 6.4; D 358). They tie on
held-out bits per byte at step 1,000 (4.140 against 4.134); 0.01 learns
faster early (train CE 0.055 nats lower over updates 1-1,298, paired) and 0.003
is 0.008 nats lower over 1,001-1,298, so q1 keeps the historical 0.01. A (lr
0.003, routers growing) scores best at step 1,000, but its routers had already
grown x19 (biases) and x3.4-5.1 (weights) and keep growing at 0.3% per update.
Step times from different moments are not comparable on this shared host; the
paired timings above are.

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

Step time is recorded as a median and a p95 over every update the process
timed, not as a mean over one window: a run that slows down after its first
checkpoint, and a run with one update that stalled on a swap, are different
records, and only the tail separates them. `--step-p95-budget SECONDS`
declares the wall-clock budget a job queue plans against; a run whose p95
exceeds it by more than 10% prints the alert, emits it as a `step_time_alert`
line, records `resources.step_time_alert` and keeps going, because a slow step
is a fact to report rather than a reason to abandon a long run. Test
`test_a_step_time_over_budget_is_recorded_and_emitted`.

A data pack's EOS and split-overlap counts are properties of the pack, and
they belong in a run's evidence rather than in a reader's memory:

```
tools/pack_audit.py /path/to/pack            # the counts, as JSON
tools/pack_audit.py /path/to/pack --strict    # exit 1 on a 50% overlap row
```

It states how many rows end their file, how many mid-file chunks carry no
end-of-sequence marker (the correct arrangement), how many validation rows
share 50%, 25% and 10% of their 4-line shingles with the same language's train
split, how many are exact duplicates, how many are too short to compare, and
whether the file digests match the pack manifest.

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
digest is `clean`, or `git-blob-sha1:<id>` of the bytes of
`git diff HEAD --binary --no-color --no-ext-diff -- src build.rs Cargo.toml Cargo.lock`
followed by one `untracked <path> <blob id>` line per file listed by
`git ls-files --others --exclude-standard -z -- <same paths>`, piped through
`git hash-object --stdin`. `build.rs` reruns when those paths change, so the
digest describes the source the library was compiled from. Outside a git
repository (a copied or archived tree) the digest is `sha256-tree:<hex>`,
sha256 over the bytes of every file under `src`, `build.rs`, `Cargo.toml` and
`Cargo.lock`, so a binary built from a non-git copy names its source; binaries
built before 29 Nov recorded `unknown` there. Provenance never fails the
build: anything that cannot be computed is recorded as `unknown`. Run records and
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
./target/release/examples/specialist_data generate --run-dir "$RUN" --domain coding/python \
    --provider nim --models stepfun-ai/step-5-preview \
    --forbid-mixing --direct-answers --max-tokens 2048 --interval-ms 2000
./target/release/examples/specialist_data verify --run-dir "$RUN" --domain coding/python
./target/release/examples/specialist_data pack   --run-dir "$RUN" --domain coding/python
```

To generate the full rate-limit-aware 41-domain `stepfun-ai/step-5-preview`
queue chained directly into specialist training (`164` jobs total):

```bash
./target/release/examples/specialist_data jobs --run-dir "$RUN" \
    --binary ./target/release/examples/specialist_data \
    --provider nim --models stepfun-ai/step-5-preview \
    --forbid-mixing --direct-answers --items-per-kind 40 \
    --max-tokens 2048 --interval-ms 2000 --max-idle-secs 900 \
    --daily-requests 4000 --daily-tokens 8000000 \
    --domain-daily-requests 400 --domain-daily-tokens 800000
./target/release/examples/expert_modules jobs --run-dir "$RUN" \
    --config "$RUN/modules/store/config.json" --unifur "$PWD"
```

Rate-limit handling combines four layers: proactive inter-request spacing
(`--interval-ms`, default 1.6 s; 2.0 s keeps single-worker NIM traffic ≤ 30
RPM), proactive `X-RateLimit-Remaining`/`X-RateLimit-Reset` header pacing in
`src/teacher.rs`, reactive classification of NVIDIA NIM HTTP 429 problem
documents / `Retry-After` / HTTP 402 credits / 502–529 overloads in
`src/ratelimit.rs` (exiting `75` with `{"paused_until_unix": N}` when a wait
exceeds `--max-idle-secs`), and locked per-UTC-day global and per-domain
request/token caps in `src/specialist/budget.rs`. `--forbid-mixing` locks every
trace file to a single teacher model rather than rotating on pause.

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

Solidity through `solc-select`: the shim it installs as `solc` is a Python
script that picks a compiler from `~/.solc-select` at run time and downloads
one when it is missing, which the sandbox (private home, no network) cannot
do. `Toolchains::discover` therefore hands the sandbox the installed compiler
the shim would run (`SOLC_VERSION`, else `global-version`). A shim with no
installed compiler is reported missing, so its traces are labelled unverified
instead of failing every compile.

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

### End-to-end coding-specialist folder with Peregrine and Subnext

For single-box expert runs, always keep `--freeze-degenerate-routers` (the `q1`
default) so Adafactor cannot amplify SIMD rounding residue on a degenerate
1-column box router, and pass `--init-expert-from field/general` to sparse-upcycle
each new specialist from the pretrained base's general box:

```bash
STORE=/path/to/coding-specialists-store
PACKS=/path/to/datasets/coding/specialist-packs/coding
ROOT="$HOME/.local/share/unifur/coding-specialists-root"   # must be POSIX (0700/0600)

# 1. Export the pretrained base once (layer-by-layer safetensors).
./target/release/examples/expert_modules export \
    --config base-config.json --checkpoint step-6000/student.mpk --out "$STORE"

# 2. Train each coding specialist in isolation into $STORE/experts/coding/<lang>/.
for LANG in python rust js_ts sql; do
  ./target/release/examples/nim_distill_low_memory \
      --config "$STORE/config.json" \
      --traces "$PACKS/$LANG/train.jsonl" \
      --heldout-traces "$PACKS/$LANG/validation.jsonl" \
      --heldout-rows 24 --early-stop-window 500 --checkpoint-every 500 \
      --train-expert "coding/$LANG" --base-modules "$STORE" \
      --init-expert-from field/general --export-expert "$STORE" \
      --out "train/$LANG/out" --steps 5000 --lr 0.005 \
      --trace-preflight false --scan-prompt-secrets
done
./target/release/examples/expert_modules index --dir "$STORE"
./target/release/examples/expert_modules verify --dir "$STORE" --roundtrip

# 3. Wire Subnext infinite memory (dcr) on a local POSIX root (not exFAT).
install -d -m 0700 "$ROOT/control" "$ROOT/subnext" "$ROOT/sessions"
DCR=/path/to/subnext/target/release/dcr
printf '{"binary":"%s","sha256":"%s"}\n' "$DCR" "$(sha256sum "$DCR" | awk '{print $1}')" \
    > "$ROOT/control/subnext.json"
chmod 600 "$ROOT/control/subnext.json"
for FIELD in coding general field; do
  "$DCR" --store "$ROOT/subnext/$FIELD" ingest AGENTS.md docs/Mixture-of-Specialized-Micro-Experts.md
  "$DCR" --store "$ROOT/subnext/$FIELD" checkpoint
  "$DCR" --store "$ROOT/subnext/$FIELD" verify
done

# 4. Serve the coding-specialist folder over OpenAI HTTP via Peregrine.
/path/to/peregrine/target/release/peregrine-serve \
    --nina-modules "$STORE" \
    --nina-decoder ./target/release/dblocks \
    --nina-root "$ROOT" \
    --nina-sessions "$ROOT/sessions" \
    --host 127.0.0.1 --port 8080 --max-batch 2
```

**Canonical deduplicated dataset layout:** On the external data volume, keep
all training corpora under one deduplicated `datasets/` tree with a SHA-256
`CATALOG.json`:

- `datasets/coding/specialist-packs/{base,coding/<23 langs>,screen}` — canonical
  `gate_version=v2` per-language specialist JSONL packs + base pretraining pack
- `datasets/coding/{stack-edu-sample,stack-smol-xl,raw-instruction}` — source
  code samples and cleaned instruction pairs
- `datasets/cybersecurity/{cisa-scuba,nist-oscal}` — structured security baselines
- `datasets/field-corpora/{scaled,small-and-router}` — single copy of multi-field
  byte `.corpus.bin` files and router traces (no `*-scale` duplicates)
- `datasets/general/{fineweb-edu/data,raw-scale}` — complete Parquet shards
  (incomplete `.part` downloads quarantined under `fineweb-edu/incomplete/`) and
  cleaned math/science/tech JSONL
- `datasets/ncm-packs/{triskele-1024,bpe-pack,codex-lessons,overnight-curriculum}` —
  aligned NCM packs

**Byte-NCM recipe hygiene:** JSON recipes under `experiments/ncm_bytes/` should
explicitly set `"attractor_scale": "Normalized"` (serde defaults to legacy `Raw`
when omitted, which causes EBRM hull drift), `"alpha": 1.0` (avoids level-0
starvation), `"reuse_prompt_projections": true`, and `"baseline_stage_steps"` at
~`1.15×` `stage_steps` so the `T=1` baseline matches `T=2` FLOPs within 10%.
Optional `"stage_thinking_steps": [1, 1, 2]` lets warmup stages run at `T=1`
(halving recurrent generator FLOPs) while keeping `T=2` in the final reasoning
stage. Pass `--include-code` to `dblocks ncm byte curriculum` to add
oracle-verified Python and Rust execution-trace pairs (certified by
`ncm-byte::byte_code_oracle_executes_rendered_python_and_rust`).

**Checking older sparse runs**

The router adds a mask to each logit. Fresh masks use zero for active
experts and negative infinity for disabled ones. Older full-model trainers
could update those zeros. An older sparse build skipped every expert whose
mask differed from zero, even when the dense router assigned it a positive
gate. This can make different modules produce identical bits per byte and
leave expert MLP weights unchanged as the shared trunk trains.

The corrected sparse paths keep finite offsets active. The low-memory
trainer excludes masks and load-balancing state from optimizer groups.
Compare individual expert tensors across checkpoints and check the dense
and sparse scores on the same rows before interpreting earlier results.
Record the evaluator build for both arms. Rebuilding a decoder cannot
recover updates missed during training. Keep an ongoing run on its original
binary and use a separate output directory for a corrected run.

**Training FLOP optimizations (`nim_distill_low_memory` & `expert_modules`)**
- `--sparse-dispatch` (default on for `--train-expert` and `--batch-rows > 1`):
  true token-gather/scatter sparse MoSME dispatch (`MosmeFeedForward::forward_token_sparse`,
  certified at `0.000e0` residual in `mosme::token_sparse_matches_dense_forward_and_grads`),
  halving expert FFN FLOPs on 2-expert boxes and cutting up to `10×–24×` on
  multi-box trunks.
- `--prefix-cache-mib` (default `128` for `--train-expert`): computes frozen base
  layers `0..first_mosme_layer` on `model.valid()` (zero autodiff overhead) and
  caches each row's exact unpadded hidden tensor (`student::prefix_split_matches_full_expert_gradients`,
  residual `0.000e0`).
- Fast geometric pass + single-pass batched rows: `specialist_step_boxes_with`
  and `specialist_step_rows_with` skip unused `RefineTrace` scalar syncs, cache
  the metric's Lipschitz step size `eta` across frozen-metric steps, bypass
  frozen zero-readout geometric streams (`student::fast_geometric_pass_matches_full_forward_and_grads`,
  residual `0.000e0`), avoid the discarded duplicate trunk LM-head matmul, and
  run `--batch-rows N` as ONE batched `[b, n]` forward pass.
- **Historical timing, pending a rerun with verified expert activity.**
  Measured on the 7.95M `coding-specialists-store` (`coding/python`, 16 rows,
  release CPU):** dense uncached batch-1 took `212.26 s` (`13.27 s/row`) vs.
  sparse + prefix-cached batch-1 at `62.10 s` (`3.88 s/row`, **`3.42×` faster**),
  and single-pass `--batch-rows 4` at `68.73 s` (`4.30 s/row`; prefer
  `--batch-rows 1` on CPU when row lengths vary, and `--batch-rows 4..8` with
  `--backend cuda` on GPU — pass `--batch-rows`, `--prefix-cache-mib`,
  `--backend`, `--device` directly to `expert_modules jobs`).

**Screening, held-out scores and export from a done marker.**

```bash
# The trainer loader's AntiCheat gate (optionally a gate version, routed by each
# row's language label), the secret scan and n-gram decontamination against the
# compiled-in eval catalogue and any --eval sets: one {id, keep, reasons} line per row.
$EM screen-traces --input pack/train.jsonl --out verdicts.jsonl --gate-version v2
# Held-out bits per byte of the base with each --module alone (minimal layout),
# overall and per slice; the first --module is the reference for the deltas.
$EM bpb --dir store/ --traces pack/validation.jsonl \
    --module coding/rust --module coding/ruby --out bpb.json
# Export the checkpoint a trainer done marker names: its export_checkpoint (the
# best held-out checkpoint after an early stop), else its last_checkpoint.
$EM export --config student.json --checkpoint-from train/coding/ruby/DONE.json --out store/
```

`bpb` divides the summed completion NLL (the bytes and the closing EOS) by
`ln 2` and the supervised completion bytes. Besides the overall number it
reports the slices triskele's `eval_slices.py` uses (Q13): `language` (the
row's label), `length` (completion bytes 1-64, 65-256, 257-1024, 1025+),
`field` (`field` or `domain`), `utf8` (`ascii` or `non-ascii`) and
`document_end` (`eos`, or `mid-document` for a code-pack chunk with
`"eos": false`). Each slice value carries rows, supervised bytes, nats and
bits per byte, and is flagged `below_minimum` when fewer than
`--min-slice-rows` rows (30, as in `eval_slices.py`) scored it. The deltas
against the reference module are reported per slice as well; the overall
numbers are computed as before. `--gate-version` loads the traces with that
gate, as the trainer's flag does.

**Serving from a module store.** `dblocks nina chat --modules <store>` and
`dblocks nina serve --modules <store>` answer from the base composed with the
selected expert(s) in the minimal layout instead of a registry checkpoint
(`src/routing_experts.rs`). Experts trained in isolation never learned to
choose between each other, so the choice is made outside the weights:

- An explicit `--domain box/key[,box/key...]` wins; naming an expert the
  store does not hold is an error that lists the experts it does hold.
- Otherwise (`auto`, the default) a deterministic classifier scores the 41
  contract domains from code fences, file names and extensions
  (`--domain-file PATH`, repeatable, `nina chat` only), shebangs, language
  keywords and security-field vocabulary, and reports a confidence and a
  top-k.
- Below `--route-threshold` (0.55) the base serves alone: the composition
  uses one placeholder box whose weights are exactly zero, so every MoSME site
  adds exactly 0 (certified at tolerance 0). No expert was trained against
  that path, so its quality is whatever the base gives on its own, and the
  selection records it.

The turn is logged with `served_by`: the store's `manifest.json` sha256 and
base digest, each served expert's digest and contract domain, and the
selection with its confidence; `nina chat --modules --json` prints one object
with the answer, `served_by`, the context and the log row. A store whose
`manifest.json` is not the merge of its parts is refused, and every tensor
file is checked against its recorded sha256 when it is read. Subnext context
is added exactly as on the registry path; `--model` becomes optional and only
names the Subnext field and the log row. This path is opt-in, and no trained
expert store has been qualified through it yet.
