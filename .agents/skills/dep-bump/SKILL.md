---
name: dep-bump
description: >-
  Safely review, bump, and verify Rust (Cargo) or Python (uv) dependencies in
  vernier while respecting minor-version pinning, ADR rules, and supply-chain checks.
---

# Dependency Bump Workflow

## 1. Respect pinning & ADR policies

- Bump shared Rust dependencies in `[workspace.dependencies]` in root
  `Cargo.toml` (minor-version pinned), never ad hoc per-crate.
- `pycocotools==2.0.11` is pinned **exact** in `pyproject.toml` — bumping it or
  altering FFI/parity contracts (`pyo3`, `numpy`, `arrow-*`) requires an ADR in
  `docs/adr/` (see `.agents/skills/adr/SKILL.md`).
- Check MSRV (`rust-version = "1.88"`) and `deny.toml` when updating Rust deps.

## 2. Update lockfiles via package tools (never hand-edit)

- Rust: `cargo update -p <crate>` (or edit `Cargo.toml` and run `cargo update --workspace`).
- Python: `uv lock --upgrade-package <pkg>` (then `uv sync --all-extras`).

## 3. Verify locally before pushing

```bash
just develop
just audit
just msrv
just lint
just test
just build-docs
just lint-docs
```
