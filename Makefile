# The quality gate, as make targets.
#
# `make gate` is the whole contract: if it passes, the change is submittable. CI
# runs exactly these targets, so "it passed locally" and "it passed in CI" are the
# same command -- there is no second, weaker list for a laptop.
#
# Every target here is also runnable on its own, which is the point: a failure
# three hours into `gate` should have been findable in three minutes.

CARGO ?= cargo
# Integration tests run single-threaded, and that is not a performance setting:
# Burn's backend RNG is a process-wide global, so two tests drawing from it at
# once makes a seeded run non-reproducible. `tests/resume.rs` asserts exactly
# that property, which is only assertable because the binary is serialized.
TEST_THREADS ?= 1

.DEFAULT_GOAL := help
.PHONY: help gate gate-steps fmt fmt-check lint lint-strict test test-lib test-integration \
        test-examples anti-cheat audit doc verify clean all-features hooks install-hooks \
        pack-audit provenance

help: ## List the targets
	@grep -hE '^[a-z-]+:.*?## ' $(MAKEFILE_LIST) \
	  | sed 's/:.*## /\t/' \
	  | awk -F'\t' '{printf "  %-20s %s\n", $$1, $$2}'

# --------------------------------------------------------------------------
# The gate
# --------------------------------------------------------------------------

gate: ## The whole contract, recorded: build/gate.json names the commit, the counts and the log digest
	@tools/gate_record.py

# The gate's steps, as dependencies, for anyone who wants to run one by name.
gate-steps: fmt-check anti-cheat lint-strict test audit doc verify ## Everything CI runs, in order
	@echo
	@echo "gate: green."

# --------------------------------------------------------------------------
# Run records and packs
#
# The trainer's run record carries its step-time percentiles, so a run whose
# p95 is over `--step-p95-budget` says so; `pack-audit` is what states a data
# pack's EOS and split-overlap counts rather than leaving them to be inferred.
# --------------------------------------------------------------------------

pack-audit: ## State a pack's EOS and split-overlap counts (PACK_DIR=... make pack-audit)
	tools/pack_audit.py $(PACK_DIR)

provenance: ## Report gate-affecting commits and whether they are signed
	tools/gate_commits.py

# The three WGPU tests in tests/integration.rs are ignored because they need a
# discrete GPU with native WGPU compute, and a laptop without one cannot run
# them. That is a device limit, not a pass: this target runs them on a host with
# a device, and says plainly that they did not run where there is none, instead
# of leaving the suite green and the GPU path unverified. On such a host,
# `GPU=1 make gpu-parity` turns "no device" into a failure, which is what a
# release job on a GPU box should see.
gpu-parity: ## Run the WGPU integration tests that a GPU box must answer for
	@if $(CARGO) test --offline --features wgpu --test integration -- --ignored \
	  --test-threads=$(TEST_THREADS) gpu_ ; then \
	  echo "gpu-parity: green"; \
	else \
	  status=$$?; \
	  echo "gpu-parity: the WGPU tests did not pass (exit $$status)"; \
	  if [ "$$GPU" = "1" ]; then exit 1; fi; \
	  echo "gpu-parity: no WGPU device here, so this is a device limit and not a \
pass; rerun with GPU=1 on a host with a discrete GPU"; \
	fi

all-features: ## Check every optional feature compiles clean, not just the default set
	$(CARGO) clippy --all-targets --all-features -- -D warnings

# --------------------------------------------------------------------------
# Formatting
#
# rustfmt only. `cargo fmt` also formats generated code if any target has a
# rustfmt.toml pointing elsewhere; there is none, so this is `cargo fmt` spelled
# out for the two halves it would otherwise do at once.
# --------------------------------------------------------------------------

fmt: ## Format in place
	$(CARGO) fmt --all

fmt-check: ## Fail if anything is unformatted
	$(CARGO) fmt --all -- --check

# --------------------------------------------------------------------------
# Lints
#
# Two levels on purpose. `lint` is what you run while working -- it surfaces
# problems without failing your build over a lint you have not seen yet.
# `lint-strict` is what CI runs and what `gate` runs: every warning is an error,
# including ones this repository has never seen. Without the `-D warnings`, a
# newly-introduced lint is a warning nobody reads.
#
# The error-handling rules themselves are `deny` in Cargo.toml's `[lints]` table,
# so they apply at both levels. `-D warnings` is what stops *other* lints.
# --------------------------------------------------------------------------

lint: ## Clippy over every target, warnings shown
	$(CARGO) clippy --all-targets

lint-strict: ## Clippy with every warning promoted to an error (the CI level)
	$(CARGO) clippy --all-targets -- -D warnings

# --------------------------------------------------------------------------
# Tests
#
# `test` is the full suite. The `--test-threads=$(TEST_THREADS)` is load-bearing,
# not a speed trade: see the note at the top of this file.
# --------------------------------------------------------------------------

test: test-lib test-integration test-examples ## Every test target

test-lib: ## Unit tests, including the numerical certificate suite
	$(CARGO) test --lib -- --test-threads=$(TEST_THREADS)

# Named integration targets and binary unit tests complement test-lib.
test-integration: ## Binary unit, integration and resume tests
	$(CARGO) test --bins --test '*' -- --test-threads=$(TEST_THREADS)

# The examples are where the trainer's behaviour lives: bit-identical resume,
# the batch-loss guard, the divergence guard's rollback and drill, and the
# early-stop export. `--bins --test '*'` does not run them, and a suite nobody
# runs is a suite nobody trusts -- the crate learned that from a module that
# sat undeclared for months. `--all-targets` would rerun the library and the
# integration tests, so this names the examples alone.
test-examples: ## Example tests, including the trainer's guard and resume tests
	$(CARGO) test --examples -- --test-threads=$(TEST_THREADS)

# --------------------------------------------------------------------------
# Static audit
#
# The checks clippy cannot do: is there a suppression, a hard-coded secret,
# or an injected command somewhere the compiler is happy about? Reports
# production findings as failures; test findings are reported and not fatal.
# Both pattern audits run: the root script (prod/test split, gate sections
# C/D/M/N/L) and scripts/audit-bad-patterns.sh (full A-P matrix, strict on
# production-code hits). scripts/audit-deadcode.sh --no-cargo wires every
# .rs file (the cargo dead-code half duplicates lint-strict, so it stays a
# manual/full check), and scripts/check-docs.sh keeps docs links current.
# --------------------------------------------------------------------------

audit: ## Pattern audit over the tree (production findings fail)
	./audit-bad-patterns.sh --strict
	scripts/audit-bad-patterns.sh --strict
	scripts/audit-deadcode.sh --no-cargo
	scripts/check-docs.sh

anti-cheat: ## Check the source tree for suppression, test evasion and gate tampering
	$(CARGO) run --release --quiet --bin dblocks -- cheat scan --root .

# --------------------------------------------------------------------------
# Docs and certificates
# --------------------------------------------------------------------------

doc: ## Build the docs with warnings as errors
	RUSTDOCFLAGS="-D warnings" $(CARGO) doc --no-deps --all-features

verify: ## Run the numerical certificate suite through the built binary
	$(CARGO) run --release --quiet --bin dblocks -- verify

# --------------------------------------------------------------------------
# Git hooks
#
# Opt-in, because a hook that rewrites someone's working tree without warning is
# worse than no hook. `install-hooks` is what you run once after cloning.
# --------------------------------------------------------------------------

install-hooks: ## Point git at .githooks/ (run once after cloning)
	git config core.hooksPath .githooks
	@echo "hooks installed. 'make hooks' runs the fast subset by hand."

hooks: ## The fast checks, as the pre-commit hook runs them
	@$(MAKE) --no-print-directory fmt-check lint-strict audit

clean: ## Remove build artefacts
	$(CARGO) clean
