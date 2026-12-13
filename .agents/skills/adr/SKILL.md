---
name: adr
description: >-
  Create, amend, or supersede an architecture decision record (ADR) in
  docs/adr/. Use when changing public APIs, FFI, parity contracts, crate
  boundaries, or platform targets, or when a task conflicts with an accepted ADR.
---

# Architecture Decision Records (MADR)

## When a record is required

Per [`docs/adr/0001-record-architecture-decisions.md`](../../../docs/adr/0001-record-architecture-decisions.md),
write an ADR for changes touching the public API (Python, Rust, or CLI), FFI
boundary, reference-oracle parity contract, data/error/threading model, top-level
dependencies, build targets/platforms, or project-wide conventions. Skip ADRs for
typo fixes, dependency version bumps, internal refactors without API impact, or
test additions.

## Status semantics

- `proposed` — under discussion in a PR; do not treat as binding unless explicitly
  asked.
- `accepted` — binding and immutable. Implement as stated; never edit or silently
  work around it (supersede with a new ADR if circumstances change).
- `superseded by ADR-NNNN` / `deprecated` — historical; follow the superseding
  record instead.

## Creating or superseding a record

1. Copy [`docs/adr/template.md`](../../../docs/adr/template.md) to
   `docs/adr/NNNN-short-kebab-title.md` with imperative mood and status `proposed`.
   Numbers are assigned on merge to avoid renumbering churn across PRs.
2. When superseding an older record, mark the older record's status as
   `superseded by ADR-NNNN` in the same PR.
3. Update `docs/adr/README.md` if the repo's ADR index lists entries manually
   (check existing format in `docs/adr/`).
