# AGENTS.md

Machine-facing project instructions (`CLAUDE.md` imports this via `@AGENTS.md`).

## Commands

All workflows go through `just` (`just --list` for all recipes):

```bash
just bootstrap    # uv sync --all-extras + pin-python + link-data-cache
just develop      # incremental pyext rebuild (`uv sync --inexact`)
just check        # fast static check: cargo check + ruff + pyright (~1s)
just test-changed # run only tests affected by diff against origin/main
just test         # Rust nextest + pytest (`-m "not slow"`) + `--verifytypes`
just test-fast    # Rust nextest + pytest minus slow & parity
just lint         # check-features (cargo hack) + wasm + fmt + clippy + ruff (incl. bench/) + pyright + citations
just lint-fast    # cargo fmt/clippy + ruff + pyright (skips powerset & wasm)
just msrv         # cargo +1.88 check --workspace --lib --bins --locked
just audit        # cargo deny check
just build-docs   # mkdocs build --strict
just lint-docs    # codespell docs/ (excluding docs/adr and docs/engineering)
```

Test workers default to `3` per run (`PYTEST_XDIST_AUTO_NUM_WORKERS`, `NEXTEST_TEST_THREADS`) because parallel agents share the machine; override via a git-ignored `.env`. Single-test runs:
- Rust: `cargo nextest run -p vernier-core <test_name>`
- Python: `uv run pytest tests/python/parity/test_parity.py::test_perfect_match_baseline_ap`

## Architecture & firewalls

```text
crates/vernier/          facade crate (ADR-0048): ONLY `pub use` aliases + rustdoc in src/lib.rs — NEVER logic
crates/vernier-core/     pure Rust eval core; #![forbid(unsafe_code)]; zero Python deps
crates/vernier-mask/     COCO RLE, polygon rasterizer, mask ops (ADR-0009); leaf crate; #![forbid(unsafe_code)]
crates/vernier-ffi/      PyO3 bindings → `vernier._core`; conversion only (`publish = false`)
python/vernier/          Python wrapper + hand-written `_core.pyi` (strict Pyright)
docs/{adr,changelog,engineering}/  MADR ADRs (`proposed` before PR), frozen changelogs, engineering specs
```

## Hard constraints

- **Parity (`pycocotools==2.0.11`):** Pinned **exact** in `pyproject.toml`; bumping requires an ADR. Two tiers only per `docs/engineering/pycocotools-quirks.md`: **strict** (bit-exact default) and **corrected** (opt-in divergence) — never reintroduce `aligned`. `_run_vernier` in `tests/python/parity/harness.py` is the single swap point; cite quirks by ID (e.g. `B1`, `D6`).
- **Hand-written `_core.pyi`:** Never auto-generate stubs (`PYI021`/`PYI048`). Update `python/vernier/_core.pyi` in the same commit as FFI changes; `tests/python/test_core_stub_conformance.py` and `pyright --verifytypes` gate it.
- **ADRs & frozen changelogs:** Significant API, FFI, crate-boundary, or parity changes start as a `proposed` ADR in `docs/adr/`; `accepted` ADRs are immutable. Never search, sweep, or edit archived files under `docs/changelog/` (only `[Unreleased]` and the latest release live in `CHANGELOG.md`).
- **Crate registry rule (ADR-0048):** Never publish empty placeholder crates ahead of a real release.
- **Rust toolchain & lints:** Stable Rust (`rust-toolchain.toml`), edition `2021`, MSRV `1.88`. Workspace lints deny `unwrap_used`, `expect_used`, `panic`, `todo`, `unimplemented`, `dbg_macro`, `unused_must_use`, and warn `missing_docs`, `unreachable_pub`, `print_stdout`, `print_stderr`. Pin shared deps by minor version in `[workspace.dependencies]`; keep PyO3 pinned to `abi3-py310`.

## Skills & finishing

Project skills live in `.agents/skills/`: `adr`, `release`, `perf-benchmark`, `dep-bump`.
Before finishing, run `just lint-fast && just test && just audit` (plus `just lint && just msrv && just build-docs && just lint-docs` before PRs/releases).
