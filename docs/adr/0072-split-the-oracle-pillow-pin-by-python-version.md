# ADR-0072: Split the oracle Pillow pin by Python version

- **Status:** proposed
- **Date:** 2026-12-22
- **Deciders:** @NoeFontana
- **Consulted:** —
- **Informed:** all contributors

## Context and problem statement

The panopticapi oracle (ADR-0025) decodes panoptic PNGs with Pillow, so
the Pillow release is pinned exact and mirrored in
`vernier-panoptic`'s `parity` module. The pinned 12.2.0 carries dozens of
published advisories. Some are fixed in 12.3.0, the rest only in 13.0.0,
and Pillow 13 drops Python 3.10, which vernier still supports.

## Decision drivers

- Remove known vulnerabilities wherever a fixed release can be installed.
- Keep the oracle pin exact on every interpreter.
- Keep Python 3.10 in the test matrix.

## Considered options

1. **Keep 12.2.0.**
2. **Pin 13.0.0 on Python 3.11+ and 12.3.0 on Python 3.10.**
3. **Drop Python 3.10 and pin 13.0.0 only.**

## Decision outcome

Chosen option: **2**. It takes every available fix without changing the
supported Python range.

### Consequences

- **Positive:** Python 3.11+ resolves to the newest fixed Pillow.
- **Negative:** Two pins to keep in step. Python 3.10 keeps the advisories
  that are fixed only in 13.0.0 until 3.10 support ends.
- **Neutral:** The pin affects tests and benchmarks only; wheels do not
  depend on Pillow. GHSA-rr9w-vmjp-9cg9 has no fixed release on either line.

## Links and references

- Related ADRs: ADR-0025 (panoptic parity strategy).
- Pillow 13.0.0 release notes:
  <https://pillow.readthedocs.io/en/stable/releasenotes/13.0.0.html>
