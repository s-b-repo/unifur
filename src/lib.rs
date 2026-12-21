//! DiffusionBlocks++ in Rust.
//!
//! Block-wise neural network training via diffusion interpretation, ported
//! from the reference PyTorch implementation (SakanaAI/DiffusionBlocks) to
//! the Burn deep-learning framework.
//!
//! # Quality gate
//!
//! Every load-bearing mathematical identity in this crate is stated as a
//! theorem and checked as a numerical residual by [`verify`], which
//! `dblocks verify` and the test suite both run. A regression in a solver
//! coefficient, a schedule convention or a preconditioning identity therefore
//! surfaces as a named certificate failure rather than as quietly worse
//! results.
//!
//! # The error-handling contract
//!
//! Two rules, both machine-enforced rather than conventional (see the `[lints]`
//! table in `Cargo.toml`):
//!
//! 1. **Return errors from fallible paths.** Clippy denies `unwrap`,
//!    `expect`, `panic!`, `todo!`, `unimplemented!` and `unreachable!`
//!    across all targets. Use [`anyhow::Result`] and describe the operation
//!    or value that failed where it adds context.
//! 2. **Use assertions to verify behavior.** A test can return
//!    [`anyhow::Result`] to propagate setup and fixture errors. Assertions
//!    check the outcome the test is meant to verify.
//!
//! `assert!` is *not* denied, and that is deliberate. An assertion states an
//! invariant the caller established -- "the block index is in range", "these
//! two shapes match" -- and there is no error channel to return through at that
//! point. What is denied is reaching for a runtime value that might be absent.
//!
//! `audit-bad-patterns.sh --strict --section C` checks for attributes that
//! suppress the error-handling and source-hygiene lints.
//!
//! # Layout
//!
//! - [`stats`]: scalar statistics helpers (erf, normal CDF / quantile)
//! - [`sigma`]: EDM / dblock noise schedules and preconditioning
//! - [`vit`]: ViT-DiT backbone with adaLN-zero timestep conditioning
//! - [`dblock`]: block-wise denoising classifier (train + Euler sampling)
//! - [`deltanet`]: Gated DeltaNet reference core (Phase C of
//!   `docs/Frontier-27B-Plan.md`): the gated delta rule, L2-normalized
//!   queries/keys, causal short convolution, per-pair recurrent state
//! - [`data`]: batch abstraction, synthetic dataset
//! - [`rawdata`]: fixed-record image datasets + streaming/coalesced I/O
//! - [`cifar`]: CIFAR-100 binary-format dataset
//! - [`tinyimagenet`]: Tiny ImageNet raw-format dataset
//! - [`tokenizer`]: dependency-free byte-level tokenizer
//! - [`bpe`]: BPE merge engine over `u32` ids, compatible with HuggingFace
//!   `tokenizer.json` (Phase A of `docs/Frontier-27B-Plan.md`)
//! - [`antipattern`]: anti-pattern rules and per-token labels for negative supervision
//! - [`corpus`]: pre-tokenized text corpora, in memory or streamed
//! - [`lm`]: causal language model over the shared trunk
//! - [`hybrid`]: per-layer attention modes (dense, sliding, retrieval,
//!   linear, learned), rotary positions and per-mode decode state
//! - [`import`]: safetensors reader (header index + ranged `f32` decode)
//!   for Phase B of `docs/Frontier-27B-Plan.md`
//! - [`routing`]: the per-token routing state carried through the layers,
//!   router kinds and routing-locality diagnostics
//! - [`blockexec`]: how a batch of independent blocks is executed -- one at a
//!   time, one thread per item, or on a persistent pool -- with the guarantee
//!   that the mode is a performance decision and never a different program
//! - [`cost`]: active parameters, FLOPs and resident state per token, counted
//!   from the configuration
//! - [`matched`]: compute-matched baselines -- `6·N·D` training-compute
//!   accounting and a baseline row that refuses incomparable comparisons
//! - [`schedule`]: LR schedules, EMA, gradient accumulation and clipping
//! - [`reweight`]: per-sigma uncertainty weighting and importance sampling
//! - [`train`]: block-wise training loop
//! - [`checkpoint`]: content-addressed checkpoints and training-state sidecars
//! - [`experiment`]: experiment records with environment, seeds, raw trials and t-intervals
//! - [`sweep`]: hyperparameter grids trained per seed into experiment records
//! - [`mix`]: several datasets or corpora in one run, as a mixture or composite
//! - [`merge`]: weighted averaging of same-architecture checkpoints
//! - [`policy`]: blockers, refusals and signed approvals gating a model's capabilities
//! - [`audit`]: error-propagation audit of a block-wise model
//! - [`solver`]: ODE solvers (Euler / Heun / DDIM / DPM-Solver++ 2M & 3M)
//! - [`multi_block`]: sequential / parallel / hybrid / adaptive strategies
//! - [`precision`]: reduced-precision emulation + mixed-precision policy
//! - [`quality`]: quality gates for sampling and batch filtering
//! - [`codequality`]: per-language code-quality signals, pre-training window
//!   filter, and a regularizer that pulls the loss toward a target score
//! - [`accuracy`]: guidance, logit normalization, ensembling, compute scaling
//! - [`quantize`]: NF4 blockwise quantization + LoRA adapters (QLoRA)
//! - [`qwen`]: Qwen3.8 weight inventory: architecture dims, checkpoint
//!   tensor-name remap and per-shard audit (Phase B/C of
//!   `docs/Frontier-27B-Plan.md`)
//! - [`quality_coder`]: the agentic code refiner's data adapters, prompt
//!   contract, synthetic fixtures and patch-eval harness, wired as
//!   `dblocks qcoder` (`dataset|render|synthetic|eval`). No model is
//!   loaded — predictions are scored from a file, gold targets included.
//! - [`consistency`]: boundary / self / trajectory consistency losses
//! - [`distill`]: teacher/student block distillation (KL + trajectory)
//! - [`flow`]: rectified-flow objective and sampler
//! - [`moe`]: top-k mixture-of-experts layer with load balancing
//! - [`expert_index`]: the expert manifest an inference engine routes from
//! - [`mosme`]: boxes of specialized micro experts, two-level routing
//! - [`taxonomy`]: the field / sub-field taxonomy (TRISKELE §13) as versioned,
//!   mergeable data, and the mapping of the shipped specialists onto it
//! - [`hrouter`]: the three-layer hierarchical router -- meta-router over
//!   categories, MoSME category routers, specialists resolved through the
//!   registry / expert index
//! - [`peregrine`]: the parallel I/O engine -- mirror-striped reads split
//!   across every drive, batched through io_uring where the kernel allows it,
//!   checked byte-for-byte against a single-drive read
//! - [`adaptive`]: halting head + early-exit logic
//! - [`loopgraph`]: dynamic loop-graph execution (skip / loop / budget)
//! - [`profile`]: scope-level timing harness
//! - [`planner`]: next-step and path prediction (beam search over trajectories)
//! - [`geometry`]: geometric reasoning over a learned Riemannian scene
//!   geometry -- a dual-stream reasoner whose answer is a certified attractor
//!   relaxation, trained with the block-diffusion objectives. See
//!   `docs/Geometric-Reasoning.md`
//! - [`geomkernel`]: the exact rational geometry kernel: scene-graph
//!   saturation to a fixed point and randomized counterexample search. The
//!   model proposes; this proves
//! - [`infer`]: batched offline inference API
//! - [`vecread`]: the interpretable readout layer — decodes the student's
//!   raw-vector thinking (hidden/slot states at each refine depth) through
//!   the trunk's own readout (logit lens, with optional tuned-lens affine
//!   translators), rendered as a thought trace with the slot geometry under
//!   the learned metric
//! - [`alien`]: ALIEN-FINDER -- ranks coherent-but-unproposed points between
//!   specialist vectors (affine-hull coherence x KDE unlikelihood), with
//!   pilot-outcome records and a survival predictor that refuses tiny samples
//! - [`logging`]: JSONL metrics logger
//! - [`defaults`]: quality profiles -- the recorded table of defaults a new
//!   run gets (`--profile legacy|q1`; absent in a record means legacy)
//! - [`admission`]: AntiCheat admission for text and token corpora that
//!   reach a tokenizer outside the trace loader (AC-04)
//! - [`batchrows`]: right-padded row batches of the specialist objective --
//!   the per-row mean loss, its gradients, and the padding's absence from
//!   both, certified (`student` group of [`verify`], registered centrally)
//! - [`gates`]: the gate-threshold register (`gates-v1.json`, Q20) -- every
//!   registered threshold checked against the public constant in force
//! - [`ncm::byte_model`]: byte-level NCM runs — raw bytes framed as
//!   BOS/EOS documents, sha256 at every stage boundary, and the
//!   tamper-evident `integrity.json` a finished run is verified against
//!   (`dblocks ncm train-bytes` / `verify-bytes`)
//! - [`ncm::geom_reasoner`]: the byte-level geometric reasoner — a
//!   Sophontic-inspired staged curriculum (explicit trace → latent answer)
//!   over byte documents with counterfactual pairs, trained through the
//!   sealed `train-bytes` pipeline and scored by strict flips
//!   (`dblocks ncm train-geometric-bytes` / `geometric-eval`)
//! - [`verify`]: numerical certificate suite (the quality gate)

pub mod ablation;
pub mod accuracy;
pub mod adaptive;
pub mod admission;
pub mod alien;
pub mod alienset;
pub mod antipattern;
pub mod audit;
pub mod batchrows;
pub mod blockexec;
pub mod boxedmodule;
pub mod bpe;
pub mod character;
pub mod cheat;
pub mod cheat_anvarea;
pub mod cheatharness;
pub mod checkpoint;
pub mod cifar;
pub mod codegen_eval;
pub mod codequality;
pub mod cohort;
pub mod consistency;
pub mod corpus;
pub mod cost;
pub mod data;
pub mod datasel;
pub mod dblock;
pub mod defaults;
pub mod deltanet;
pub mod distill;
pub mod experiment;
pub mod expert_index;
pub mod expertlayout;
pub mod flow;
pub mod gates;

pub mod geom3d;
pub mod geomaugment;
pub mod geombaseline;
pub mod geometry;
pub mod geomkernel;
pub mod geomnonclid;
pub mod geomvision;

pub mod fieldnorm;
pub mod geomfusion;
pub mod grade;
pub mod heretic;
pub mod hrouter;
pub mod hybrid;
pub mod import;
pub mod infer;
pub mod integrity;
pub mod interop;
pub mod langdata;
pub mod lintrunner;
pub mod llmjudge;
pub mod lm;
pub mod logging;
pub mod loopgraph;
pub mod lowrank;
pub mod matched;
pub mod merge;
pub mod mix;
pub mod mlcheat;
pub mod modules;
pub mod moe;
pub mod mosme;
pub mod multi_block;
pub mod ncm;
pub mod nim;
pub mod nina;
pub mod nina_eval;
pub mod nina_research;
pub mod ninagui;
pub mod peregrine;
pub mod planner;
pub mod policy;
pub mod polyglot;
pub mod precision;
pub mod profile;
pub mod provenance;
pub mod quality;
pub mod quality_coder;
pub mod quantize;
pub mod qwen;
pub mod qwennet;
pub mod qwentrain;
pub mod ratelimit;
pub mod rawdata;
pub mod reweight;
pub mod rogue;
pub mod routeprobe;
pub mod routing;
pub mod routing_experts;
pub mod schedule;
pub mod sigma;
pub mod smuggle;
pub mod solver;
pub mod specialist;
pub mod stats;
pub mod student;
pub mod sweep;
pub mod taxonomy;
pub mod teacher;
pub mod teachereval;
pub mod tensor_ext;
pub mod tinyimagenet;
pub mod tokenblocks;
pub mod tokenizer;
pub mod train;
pub mod vecread;
pub mod verify;
pub mod vit;

#[cfg(test)]
pub(crate) fn ignore_missing_test_path(result: std::io::Result<()>) -> std::io::Result<()> {
    match result {
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        result => result,
    }
}
