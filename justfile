# vernier task runner. Run `just` to list all recipes.
# Requires: just, uv, cargo, cargo-nextest, cargo-deny, cargo-hack.

set shell := ["bash", "-cu"]
# A git-ignored .env may override the variables below.
set dotenv-load

# Several agents share one machine, each in its own worktree: cap test
# workers per run instead of letting every run claim all cores
# (pytest-xdist's `-n auto` and nextest both honour these).
export PYTEST_XDIST_AUTO_NUM_WORKERS := env("PYTEST_XDIST_AUTO_NUM_WORKERS", "3")
export NEXTEST_TEST_THREADS := env("NEXTEST_TEST_THREADS", "3")

# No exported build env: `just` and bare `cargo` must build identically,
# or every switch between them rebuilds the tree. Host speedups go in cargo
# config instead (`just setup-host`, `just bootstrap`; see tools/dev/).
# Cargo recipes run outside `uv run`, whose sync would first rebuild the
# Python extension after any Rust edit; ruff/pyright use `--no-sync`.

# Default recipe: list available recipes.
default:
    @just --list

# ---------------------------------------------------------------------------
# Bootstrap & build
# ---------------------------------------------------------------------------

# Set up the dev environment from a fresh clone or a new worktree. Builds
# the extension with the `pyext` profile (see `[tool.uv]` in pyproject.toml).
bootstrap:
    uv sync --all-extras
    tools/dev/pin-python.sh
    tools/dev/link-data-cache.sh

# Fetch the generated bench data (real-model and jittered predictions)
# from the private Hugging Face dataset pinned in tools/dev/bench-data.json:
# hours of inference, in seconds. Needs HF_TOKEN. Args: --only ROOT, --dry-run.
data-pull *ARGS:
    uv run --no-sync python tools/dev/bench_data.py pull {{ARGS}}

# Upload generated bench data that is new or changed, then commit the
# updated tools/dev/bench-data.json. Args: --dry-run.
data-push *ARGS:
    uv run --no-sync python tools/dev/bench_data.py push {{ARGS}}

# Which pinned bench-data artifacts are present on this machine.
data-status:
    uv run --no-sync python tools/dev/bench_data.py status

# Rebuild the extension if any Rust source changed since the last build.
# `uv run` makes the same check on its own, so this is rarely needed.
develop:
    uv sync --inexact

# Optimized wheel into target/wheels/.
build:
    uv run --no-sync maturin build --release

# One-time host setup: sccache and clang + mold in the user-level cargo
# config. Shows the diff and asks before writing.
setup-host *ARGS:
    tools/dev/setup-host.sh {{ARGS}}

# Ultra-fast static analysis (compile check + ruff + pyright) without linking binaries.
check:
    cargo check --workspace
    uv run --no-sync ruff check .
    uv run --no-sync pyright

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

# Run all tests (Rust + Python) except `slow` ones — the same set CI runs.
test: test-rust test-py

# Fast iterative loop: every Rust test (the whole suite takes seconds) and
# the Python tests outside the parity and slow sets.
test-fast:
    cargo nextest run --workspace
    uv run pytest -m "not slow and not parity"

# Run only what the branch's changes can affect, judged from the diff
# against origin/main. Prints its reasoning; extra args go to pytest.
test-changed *ARGS:
    uv run --no-sync python tools/dev/affected.py --run {{ARGS}}

# The `slow` tests. Once the real-model caches are populated this includes
# real-model inference (hours on CPU); see the real_models marker.
test-slow:
    uv run pytest -m slow

# Run tests for a specific workspace crate (e.g. `just test-crate core`).
test-crate CRATE:
    cargo nextest run -p vernier-{{CRATE}}

test-rust:
    #!/usr/bin/env bash
    set -euo pipefail
    profile_args=()
    if [[ "${CI:-}" == "true" ]]; then
        profile_args=(--profile ci)
    fi
    cargo nextest run "${profile_args[@]}" --workspace

# `--verifytypes` needs vernier *installed* (it reads the packaged
# `py.typed`), so it rides the test lane rather than `lint-py`, which CI
# runs with `--no-install-project`. See docs/engineering/python-type-stubs.md.
test-py:
    uv run pytest
    uv run --no-sync pyright --verifytypes vernier --ignoreexternal

# Run only parity tests (against pycocotools reference).
test-parity:
    uv run pytest -m parity

# Run ADR-0047 cross-thread bit-equality parity tests. Each existing
# fixture is replayed under `num_threads ∈ {None, 1, 2, 4, 8}` and
# asserted bit-equal to the sequential baseline.
test-parity-threads:
    uv run pytest -m parity_threads

# Run LVIS parity tests against the vendored lvis-api reference oracle
# (ADR-0026). The oracle lives at tests/python/parity_lvis/oracle/lvis_api/;
# the parity harness is added in subsequent PRs of the LVIS rollout.
test-parity-lvis:
    uv run pytest -m parity_lvis

# Run the LVIS v1 val whole-dataset parity smoke. Requires
# VERNIER_LVIS_GT_PATH and VERNIER_LVIS_DT_PATH to point at the GT
# annotations and a detector predictions JSON. See
# `python -m lvis_val_cache` for the canonical setup.
test-parity-lvis-val:
    uv run pytest -m parity_lvis_val -v

# Run panoptic parity tests against the vendored panopticapi reference
# oracle (ADR-0025). The oracle lives at
# tests/python/parity_panoptic/oracle/panopticapi/.
test-parity-panoptic:
    uv run pytest -m parity_panoptic

# Run the COCO panoptic val2017 whole-dataset parity smoke. Requires
# VERNIER_PANOPTIC_GT_PATH, VERNIER_PANOPTIC_GT_PNG_DIR,
# VERNIER_PANOPTIC_DT_PATH, and VERNIER_PANOPTIC_DT_PNG_DIR. See
# `python -m panoptic_val_cache` for the canonical setup.
test-parity-panoptic-val:
    uv run pytest -m parity_panoptic_val -v

# Run the COCO val2017 whole-dataset parity smoke.
# Requires VERNIER_COCO_GT_PATH and VERNIER_COCO_DT_PATH to point at
# the GT annotations and a detector predictions JSON. See
# docs/engineering/coco-val-parity.md (and tools/fetch-coco-val.sh)
# for the canonical setup.
test-coco-val:
    uv run pytest -m coco_val -v

# ---------------------------------------------------------------------------
# Lint & format
# ---------------------------------------------------------------------------

# Fast local lint loop (clippy + ruff + pyright, skips powerset and wasm cross-compile checks).
lint-fast:
    cargo fmt --all -- --check
    cargo clippy --workspace --all-targets -- -D warnings
    uv run --no-sync ruff check .
    uv run --no-sync pyright

# Run all linters (CI-equivalent, read-only).
lint: lint-rust lint-py lint-citations

lint-rust: check-features check-wasm
    cargo fmt --all -- --check
    cargo clippy --workspace --all-targets -- -D warnings

# Feature-powerset check for the `vernier` facade (ADR-0048). Its three
# features are additive and re-export-only, so every combination must
# compile and none may be empty. Also builds the extension on the system
# allocator (ADR-0070). Mirrors CI's lint-rust steps.
check-features:
    cargo hack --feature-powerset check -p vernier
    cargo check -p vernier-ffi --no-default-features

# Check that all workspace library crates compile cleanly for wasm32.
# vernier-cli (clap binary) and vernier-ffi (PyO3 cdylib) are excluded.
# Mirrors CI's lint-rust step.
check-wasm:
    cargo check --target wasm32-unknown-unknown --workspace --exclude vernier-cli --exclude vernier-ffi

lint-py:
    uv run --no-sync ruff check .
    uv run --no-sync ruff format --check .
    # bench/ is excluded from the bare `.` run (own pyproject + ruff
    # config, ADR-0017) but is a first-class consumer of the public
    # Python surface, so lint it here rather than nowhere: an explicit
    # path bypasses `extend-exclude`, and ruff picks up bench's own
    # config hierarchically. Needs no bench env -- only ruff.
    uv run --no-sync ruff check bench/
    uv run --no-sync ruff format --check bench/
    uv run --no-sync pyright

# Validate the `Wired-by` citations in docs/engineering/pycocotools-quirks.md.
# Names, never line numbers: the check fails on a stale path, an ambiguous
# one, or a name with no definition. Stdlib-only, no build, no network.
lint-citations:
    python3 tools/check_quirk_citations.py

# Auto-format Rust and Python (writes changes).
fmt:
    cargo fmt --all
    uv run --no-sync ruff format .
    uv run --no-sync ruff check --fix .

# ---------------------------------------------------------------------------
# Docs
# ---------------------------------------------------------------------------

# Build the docs site into site/ (strict — mirrors CI check).
build-docs:
    uv run --group docs mkdocs build --strict

# Serve docs with live-reload at http://127.0.0.1:8000.
serve-docs:
    uv run --group docs mkdocs serve

# Spell-check user-facing docs (excludes adr/ and engineering/ internal dirs).
lint-docs:
    uv run --group docs codespell docs/ --skip "docs/adr,docs/engineering"

# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------

# Run Rust microbenchmarks (divan). Dev-only — divan is a dev-dep and never
# linked into the production wheel or any non-bench target.
ubench:
    cargo bench --workspace

# Sync the local bench harness env and every per-impl env (ADR-0017).
#
# `--reinstall-package vernier` rebuilds vernier from the checkout on every
# sync. The envs install it as a non-editable path dependency, and uv only
# rebuilds one of those when its `pyproject.toml` changes: a Rust change
# without a version bump would otherwise be benchmarked as the previous
# build while the results are filed under the new git SHA. It is a no-op
# in the envs that do not install vernier.
bench-sync:
    uv sync --directory bench
    for env in bench/envs/*/; do uv sync --directory "$env" --reinstall-package vernier; done

# Run the bench harness's own pytest suite. Isolated from `just test-py`.
bench-test:
    uv run --directory bench pytest tests/

# Typecheck the bench harness. Separate from `just lint` because pyright
# needs the bench env (`just bench-sync`); bench's ruff half runs in
# `lint-py`, which needs no env.
#
# This is the check that catches an FFI surface change breaking a runner:
# `extraPaths` resolves `vernier` from `python/`, so `_core.pyi` is the
# shared contract, and both shapes ADR-0061's break took (`unknown import
# symbol`, `Expected 2 positional arguments`) are diagnostics here.
#
# It does NOT pass yet. Pre-existing debt from never having been run --
# protocol ClassVar mismatches in the registry tests, `Metric` vs
# `IouType` in orchestrate, optional impls that legitimately live in
# per-impl envs. Clearing it is its own change; until then this reports
# rather than gates.
bench-typecheck:
    uv run --directory bench pyright

# Run the bench harness end-to-end. Forwards all args to `vernier-bench run`.
# Example: just bench-run --impl vernier --workload smoke --iou bbox
bench-run *ARGS:
    uv run --directory bench python -m bench run {{ARGS}}

# ADR-0067 twin gate: measure REAL and TWIN (`twin:<profile>`) in release
# mode, then check structure, cost and ranking. Exits non-zero unless the
# twin passes. Each impl runs real then twin back to back: host speed
# drifts by ~10% over the minutes a whole `--impl all` pass takes, which
# is the tolerance itself. Profiles: `python -m bench twin profile`.
bench-twin-check REAL TWIN IOU="bbox" IMPLS="vernier pycocotools faster-coco-eval hotcoco":
    for impl in {{IMPLS}}; do \
        for w in {{REAL}} {{TWIN}}; do \
            uv run --directory bench python -m bench run --impl "$impl" --workload "$w" --iou {{IOU}} --mode release --no-parity || exit 1; \
        done; \
    done
    uv run --directory bench python -m bench twin compare {{REAL}} {{TWIN}} --iou {{IOU}}

# ADR-0047 threading-scaling smoke. Runs the `synthetic_threads_smoke`
# workload — a tiny synthetic fixture pinned to `num_threads ∈ {1, 2, 4, 8}`
# — and exists to validate the bench-harness threading axis end to end.
# The full scaling sweep (val2017 / LVIS / panoptic / ADE20K) is its
# own operation; this is plumbing-validation only. Runs vernier-only
# (the threading axis is a no-op for the third-party impls) and skips
# parity for the same reason.
bench-threads-smoke:
    uv run --directory bench python -m bench run \
        --impl vernier --workload synthetic_threads_smoke --iou bbox --no-parity

# Rebuild vernier with the `bench-histogram` feature into the bench env's
# venv. Surfaces `vernier._core.dump_bbox_iou_histogram(path)` for
# Stage-0 measurement of the bbox-IoU optimization plan. Run
# `just bench-sync` afterwards to revert the bench env to a stock build.
bench-develop-histogram:
    @[ -d bench/envs/vernier/.venv ] || { echo "bench env venv missing — run 'just bench-sync' first" >&2; exit 1; }
    VIRTUAL_ENV=$(realpath bench/envs/vernier/.venv) .venv/bin/maturin develop --features bench-histogram

# ---------------------------------------------------------------------------
# Audit & maintenance
# ---------------------------------------------------------------------------

# Security/license audit of Rust dependencies.
audit:
    cargo deny check

# Check compilation against the workspace MSRV declared in Cargo.toml.
msrv:
    #!/usr/bin/env bash
    set -euo pipefail
    want=$(sed -n 's/^rust-version = "\([^"]*\)"/\1/p' Cargo.toml | head -n1)
    if [[ -z "$want" ]]; then
        echo "error: rust-version not found in Cargo.toml" >&2
        exit 1
    fi
    if ! rustup toolchain list | grep -qE "^${want}(-| )"; then
        echo "error: Rust $want toolchain is not installed (rustup toolchain install $want)" >&2
        exit 1
    fi
    cargo +"$want" check --workspace --lib --bins --locked

# Prune workspace build artifacts without destroying .venv or caches.
prune:
    cargo clean -p vernier -p vernier-core -p vernier-cli -p vernier-ffi -p vernier-panoptic -p vernier-semantic -p vernier-partial -p vernier-mask

# Drop incremental caches untouched for DAYS in every worktree's target/.
gc DAYS="3":
    tools/dev/gc.sh {{DAYS}}

# Remove all build artifacts and the venv.
clean:
    cargo clean
    rm -rf .venv target/wheels
    find python -name "_core*.so" -delete -o -name "_core*.pyd" -delete

# Print toolchain versions (paste into bug reports).
versions:
    @echo "rustc:  $(rustc --version)"
    @echo "cargo:  $(cargo --version)"
    @echo "uv:     $(uv --version)"
    @echo "python: $(uv run --no-sync python --version)"
