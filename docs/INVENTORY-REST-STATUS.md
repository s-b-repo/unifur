# Inventory rest (Q05, Q15, Q20, Q40): status, 2026-11-29

Branch `local/inventory-rest-20261129` in both clones:
- unifur, from `local/base-stability-20261129` (7478644);
- triskele-nina-demo, from `local/expert-repack-20261129` (ca4add1).

Work stopped at the coordinator's request. The laptop ran on battery from about 15:25 UTC, so no cargo build was started after the Rust edits.

**What that means:**
- Q05 (Python) is done and verified.
- The unifur Rust work for Q20, Q40 and Q15 is written, rustfmt-clean and passes the strict audit, but it has **not been compiled or tested yet**.

No file owned by the GPU agent was edited (`examples/nim_distill_low_memory.rs`, `examples/expert_modules.rs`, `tools/gpu/`, `docs/GPU-Training.md`).

## Summary

| Item | Done | Verified | q1 |
|---|---|---|---|
| Q05 near-duplicate family split (triskele) | yes | yes: triskele unittests 118 OK; legacy packs byte-identical to ca4add1; real dry run | **on** (default profile q1) |
| Q20 gate threshold register (unifur) | yes | rustfmt and strict audit only; **not compiled** | n/a (a check, not a default) |
| Q40 compute-matched `lm train` baseline row (unifur) | yes (library, CLI, test) | rustfmt and strict audit only; **not compiled** | n/a (report row, evaluation only) |
| Q15 multi-window generation validation (unifur) | yes (qualification function, tiny-trained test, decision) | rustfmt and strict audit only; **not compiled or run** | **off** (no field added; legacy JSON unchanged) |

## Q05: near-duplicate family split (triskele `tools/pack_code_corpus.py`, commit ccd71ba)

### Done
- **`pack --family-split`** is on under `--profile q1` (the default for a new pack). `--profile legacy` packs exactly as before.
  - **Signatures:** files are grouped across every stratum at once. Each file gets 4-line shingles of its whitespace-normalized lines over 20 characters.
  - **Links:** two files are linked when their normalized content is identical, or when at least 0.25 of a validation or test file's shingles occur in one other file. Only shingles held by at most 256 train files count.
  - **Same-repo links:** validation and test files of the same repository are not linked to each other (repo-level boilerplate).
  - **Moves:** a family that holds a train file packs its validation files as train. With `--base-from` they go to the expert, never into the frozen base.
  - **Test files** never move. They are listed instead.
- **q1 also turns on `--exact-dup-holdout`.** The row-level leak quarantine still runs afterwards.
- **Manifests:** every manifest records `family_split` (rule, threshold, `max_df`, counts, seconds) and `quality_profile`.
  - `screen/families.jsonl` lists the moved files and the flagged test files.
  - A manifest without these fields is a legacy pack.
- `families` is the read-only dry-run subcommand.
- `pack-code` jobs written by `jobs` now carry `--profile` explicitly (default q1).

### Evidence for the threshold
Probes are in `/home/kali/nina-rest/q05/` (`probe2.py`, `label.py`, `residual.py`, `p2/`).

- **The label:** a file counts as a copy when at least half of its non-comment code lines, and at least 4, appear verbatim in one train file. This independent label marks 189 of the 448 validation files that any measure scores at ≥ 0.2.
- **Uncapped shingle containment:** precision is 0.50 at a threshold of 0.3 and 0.60 at 0.5. Licence headers drive the false positives; for example, the Swift validation files match Alamofire only through the MIT header.
- **Capped at 256 train files:**

  | Threshold | Precision | Recall | F1 |
  |---:|---:|---:|---:|
  | 0.20 | 0.64 | 0.93 | |
  | **0.25** | **0.69** | **0.87** | **0.773 (best; a cap of 64 ties)** |
  | 0.30 | 0.73 | 0.80 | |
  | 0.50 | 0.85 | 0.49 | |

### Dry run
Read-only, unscreened, over `/home/kali/code-sample/content` plus `selection`. Output: `/home/kali/nina-rest/q05/dryrun/families.json` and `families.jsonl`.

**264 of 3,985 validation files would move to train**, per language:

| Language | Moved / validation files |
|---|---|
| assembly_x86_64 | 2/16 |
| c | 17/176 |
| cpp | 22/151 |
| csharp | 15/144 |
| dart | 4/152 |
| go | 4/181 |
| haskell | 9/158 |
| java | 9/206 |
| js_ts | 9/297 |
| kotlin | 10/195 |
| lua | 11/187 |
| markdown | 3/146 |
| php | 26/182 |
| powershell | 21/148 |
| python | 10/172 |
| r | 11/178 |
| ruby | 12/189 |
| rust | 8/191 |
| scala | 8/183 |
| shell | 8/137 |
| solidity | 14/104 |
| sql | 11/132 |
| swift | 0/174 |
| web | 20/186 |

- 284 test files have a train twin. They are flagged, not moved, and should be quarantined at the final evaluation.
- 24 of the moves are cross-language twins.
- The largest held-out family has 22 files.
- **Cost:** 68 s on top of a pack (11 s held-out pass, 56 s train pass, 0.5 s links), about 0.9 GB RSS peak.

### Verified
- **Unit tests:** `python3 -B -m unittest tools.test_admission tools.test_codec_gate tools.test_data_provenance tools.test_findings tools.test_offense_answers tools.test_pack_code_corpus tools.test_route_registry tools.test_specialist_queue` gives 118 OK (1 skipped). The pack tests are 23, 3 of them new:
  - q1 moves the fork, a cross-language twin and the repeated Markdown;
  - no packed validation file has a twin in train, checked independently;
  - the dry run reports the same moves;
  - a legacy manifest has no new key;
  - an old pack still freezes a q1 rebuild and still feeds `jobs`.
- **Legacy byte-identity:** `/home/kali/nina-rest/q05/legacy-check/check.py` runs the ca4add1 packer against `--profile legacy` on the fixture, plain, with `--exact-dup-holdout` and with `--gate-version v2`. All 42 output files are identical (`created_utc` excepted).

### Left
Nothing for Q05. The live packs were not repacked, as instructed.

## Q20: gate threshold register (unifur)

### Done
- **`gates-v1.json`** at the repo root holds 32 entries. Each has `id`, `value`, `source`, `status` (calibrated, measured, convention, example or policy), `evidence` (measured FP/FN and the file or certificate) and `decided` + `commit` (from `git log -S`).
  - It covers `cheat.rs`: gate V2, the mixing policy, content routing, secrets, the row cap, decode depth, near-dup shingles and the learned layer.
  - `cheat.learned.training_gate` is `off`, with the AC-13 evidence: 842/854 caught with or without the layer, 0 gained.
  - It also covers `cheatharness.rs`, the `mlcheat` CV budgets and the `provenance::family` defaults.
- **`src/gates.rs`:**
  - `code_values()` reads the live constants. `cheat::gate_threshold_values()` and `cheatharness::gate_threshold_values()` are new.
  - `drift_against()` reports value drift, unlisted thresholds, stale entries, and entries without evidence, status or date.
- **Certificate** `cheat::gate_thresholds_match_their_record` in `verify.rs`: residual = number of problems, tolerance 0.
- **New constants:** `cheat::ADAPT_MAX_FIRE_RATE` (now the `cheat adapt` default, still 0.5) and `cheatharness::MAX_FALSE_DROPS_ADDED` (0, used by `accept`).
- `gates-v1.json` was added to `GATE_FILES`.
- AGENTS.md has a rule paragraph.

### Left
Compile and run:
- the 5 unit tests in `gates::tests`;
- the certificate (`dblocks verify --group cheat`);
- `cheat::tests::every_gate_file_change_is_fraud_grade`, which now includes `gates-v1.json`.

## Q40: compute-matched `lm train` baseline row (unifur)

### Done
- **`src/matched.rs`:**
  - `TrainingCompute` (6·N·D, rule recorded) and `lm_active_params` (trunk active parameters + head);
  - `lm_training_compute` (from the LM sidecar's `extras.tokens_seen`) and `plan_lm_baseline`;
  - `EvalScore` (`unifur-eval-score/1`) and `baseline_row`, which is `not comparable` unless the metric, the direction, the eval data, the train data (when both are known) and the compute rule match and the budgets agree within ±10%;
  - `attach_baseline_row`, which adds `compute_matched_baseline` to any JSON report.
  - 4 unit tests.
- **CLI (`src/main.rs`):**
  - `dblocks lm evaluate --sequential --report SCORE [--eval-data-sha256 HEX]`. The metric is `bits_per_byte` when every target is a byte token.
  - `dblocks lm baseline-plan (--match SCORE | --budget-flops F) [arch flags] --batch-size --accumulate [--out]`
  - `dblocks lm baseline-row --model A --baseline B [--report R --out O]`
- **Bins test** `lm_cli_tests::a_tiny_lm_baseline_gets_a_compute_matched_row`:
  - trains a 6-step tiny LM, scores it and checks that the compute is 6·N·`tokens_seen`;
  - checks that the plan reproduces 6 steps and the row says "beats";
  - checks that a 2× budget is "not comparable".

### Left
Compile and run the tests.

### Trainer hooks for the GPU branch
Not done, because the files belong to the GPU agent.

1. **`examples/expert_modules.rs` `bpb`**, with the run record from `examples/nim_distill_low_memory.rs`: also write an `unifur-eval-score/1` file. Build it with `diffusionblocks::matched::{EvalScore, TrainingCompute, SCORE_FORMAT}`:
   - `metric: "bits_per_byte"`, `lower_is_better: true`;
   - `eval_data_sha256` = the sha256 of the pack's `validation.jsonl` (as its manifest records it);
   - `eval_units` = bytes scored;
   - `training_compute: Some(TrainingCompute::six_nd(active_params_per_token, supervised_tokens_seen))`;
   - `train_data_sha256` = the sha256 of the `train.jsonl`.
2. **`nim_distill_low_memory`:** record `supervised_tokens_seen`, summed over updates and kept across resumes, plus the active parameters per token in its run record or done marker, so (1) can read them.
3. **Baseline job:**
   1. Concatenate the pack's train completions into a text file.
   2. `dblocks lm tokenize`.
   3. `dblocks lm baseline-plan --match <model score> <arch> --batch-size B`.
   4. `dblocks lm train --steps <plan>`.
   5. `dblocks lm evaluate --sequential --report base.score.json --eval-data-sha256 <validation.jsonl sha256>` on the tokenized validation completions.
   6. `dblocks lm baseline-row --model model.score.json --baseline base.score.json --report <eval report> --out <eval report>`.

## Q15: validate multi-window generation (unifur)

### Done
- **No old checkpoint fits.** `defaults/compat/sidecars/gen-*` are 4-step smoke generators with a 4-step codec (CE ≈ 5, accuracy 0.16). The compat stores `old-1..4` are student checkpoints, not generators. The real generators are on the USB drive, which is off limits.
- **`src/ncm/generator.rs`:**
  - `answer_windows` returns the first windows `[P | A[..L]]` and the continuation windows `[tail P | A[L..2L]]`.
  - `continuation_gap` gives the held-out loss on continuation windows minus the loss on first windows (the qualification to run on the 257-1024 byte band).
- **Test** `continuation_windows_are_out_of_distribution_for_aligned_training`:
  - trains two tiny generators, 80 steps each, on a 36-distinct-byte cycle: one with aligned records (the regime of every shipped generator), one on continuous text;
  - asserts that the aligned gap is above 0 and above the continuous gap;
  - asserts that `generate_windows` with a trained generator is deterministic and that its window 1 is the single-window answer.

### Decision: q1 keeps it off
Every triskele generator trainer samples aligned question → first-window records:
- `train_ncm.py:219,256`
- `ncm_discover.py:125-127`
- `train_byte_codec.py:196`
- `train_agent_actions.py:94`
- `train_byte_geometry.py:92`

So no generator has ever seen an answer window as its prompt. This is documented on `defaults::NcmGeneratorDefaults` and `generate_windows`. No field was added, so `LEGACY_TABLE_JSON` and the q1 table are unchanged.

### Left
- Compile and run the test.
- If the strict ordering assert proves flaky at 80 steps, raise the steps or report the gap without the ordering, and keep the decision.
- The `ncm generate --max-windows` CLI was **not** added; it belongs with the first generator trained on continuation windows.

## Gates still to run

All of these need AC power and MemAvailable ≥ 7 GiB. Each cargo step goes through `/home/kali/nina-rest/scripts/cargo.sh`, which handles the lock, `-j 2`, the environment and a memory watchdog.

```
cd /home/kali/nina-rest/unifur
/home/kali/nina-rest/scripts/gates-unifur.sh fmt audit compile clippy libtest spec bins release verify cheatscan doc
cat /home/kali/nina-rest/logs/gates-summary.log
```

### Expected results
- **verify:** 429/429 (428 plus `gate_thresholds_match_their_record`).
- **lib tests:**
  - 9 new: 5 gates, 4 matched;
  - 1 new generator test;
  - the cheat test already covers the new gate file.
- **bins:** +1.

Then update the AGENTS.md counts.

### Fix commits
Squash them over this WIP commit, or follow on from it.

### Cleanup
Delete `/home/kali/.cache/nina-target/rest` (896 MB now) when finished.

### Already run
- rustfmt `--check` over lib, bin, examples and tests: clean.
- `./audit-bad-patterns.sh --strict`: `STRICT: clean.`
- triskele: 118 tests OK.
