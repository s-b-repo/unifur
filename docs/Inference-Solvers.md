# Inference Solvers Reference

High-order ODE solvers for accelerating DiffusionBlocks++ inference beyond
basic Euler integration.

> **In this repository.** `src/solver.rs`. Five solvers, selected with
> `SolverKind::parse`: `euler`, `heun`, `ddim`, `dpmpp2m`, `dpmpp3m`.
>
> All five share one implementation of each update rule (`SolverState::step`),
> which both the monolithic `integrate()` and the gated multi-block sampler
> drive — so neither path re-derives the arithmetic.
>
> Substituting `lambda = -log sigma` turns the ODE into `dz/dlambda = -z + x0(lambda)`,
> whose exact one-step solution is
> `z(lambda + h) = e^-h z + int_0^h e^-(h-s) x0(lambda + s) ds`. The
> DPM-Solver++ family replaces `x0` inside that integral with a polynomial
> interpolant, so the stiff linear part is always handled exactly.
>
> Two deliberate details:
>
> - **`dpmpp2m` is the published algorithm**, weighting the slope by
>   `(1 - e^-h)h/2` rather than the exact `h - 1 + e^-h`. The two differ at
>   order `h^3`, which is why it is second- and not third-order. Kept faithful
>   so published results reproduce, and pinned by a test.
> - **`dpmpp3m` is the exact-kernel variant**: it integrates the quadratic
>   interpolant against the true exponential kernel.
>
> Correctness is certified rather than assumed — closed-form exactness on a
> constant oracle, kernel moments against Simpson quadrature, interpolation
> nodes, ancestral variance preservation, and the **measured** order of
> convergence (log-log slope of error against step count). See
> [Quality Gate](Quality-Gate.md).


## Available Solvers

The shipped implementations step in sigma space (`dz/dσ = (z − x0)/σ`, see
`src/solver.rs`); step counts below are the caller's `--num-inference-steps`
choice, not guidance from this crate. Solver *order* and evaluation counts
are certified (`solver` group); quality at equal compute is unmeasured here
([Claims](Claims.md)).

### Euler
1 evaluation/step. `euler|heun|ddim|dpmpp2m|dpmpp3m` are the valid
`--solver` values.

### Heun (2nd order)
2 evaluations/step (predictor + corrector).

### DDIM
Not the textbook `c_skip` formula: an Euler step to `sigma_down` plus noise
re-injected to `sigma_up` (ancestral split). η=0 reduces exactly to Euler;
the CLI's `ddim` parses as η=1.0. Ancestral variance preservation is
certified (`ancestral_variance_preserved`).

### DPM-Solver++ (2M)
Multi-step, **1 evaluation/step** (reuses the previous x0 estimate; only
the warm-up takes an extra evaluation). Published 2M update:
`e^{−h}·z + (1−e^{−h})·D̃`.

### DPM-Solver++ (3M)
Three-step multi-step variant with the exact kernel; warm-up steps behave
as 2M/1st-order until enough history exists (`src/solver.rs`).

## Implementation

Rust API (there is no Python solver factory in this crate):

```rust
SolverKind::parse("dpmpp2m")?;  // euler | heun | ddim | dpmpp2m | dpmpp3m
// solver::integrate(initial, schedule, predictor, kind, rng)
//   with SolverState::step driving every strategy x solver combination
```

CLI: `dblocks sample --solver dpmpp2m --num-inference-steps 20`, and
`dblocks bench` sweeps solvers × strategies reporting cost and agreement.

## Benchmark Results

No CIFAR-100 accuracy/time table is reproduced here: no such harness or
measurement exists in this repo (bench runs a synthetic batch). The table
that stood here was literature expectation, removed in the 2026-12-15 docs
audit. Solver-choice quality is the UNKNOWN harness
`dblocks bench --json` on a trained checkpoint ([Claims](Claims.md)).

## References

- DPM-Solver++ (Lu et al., 2022)
- DDIM (Song et al., 2020)
- EDM (Karras et al., 2022)
- Original DiffusionBlocks paper (Shing et al., 2026)
