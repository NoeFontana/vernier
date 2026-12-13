# Changelog

All notable changes to this project will be documented in this file. The format
follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
The project graduated out of the 0.0.x line with 0.1.0 — the four
evaluation paradigms (instance, panoptic, semantic, LVIS federated)
plus the LRP / oLRP and detection-calibration diagnostic surfaces are
all wired with strict bit-equal parity against their oracles, the
local bench harness is stable, and the public API surface has held its
shape across the last three patches. Pre-1.0 still means the API can
break between minor versions; the bar moves from "every patch is
exploratory" to "minor bumps signal breakage, patch bumps are
additive / perf / docs".

## [Unreleased]

## [0.6.1] - 2026-12-13

### Performance

- **Polygon rasterization finds crossings by threshold.** The y-major edge
  walk locates each kept column move directly instead of stepping every
  supersampled row, and crossings are counting-sorted by column.
  Rasterizing COCO val2017 ground truth is 1.7× faster; jittered segm
  evaluation 20 % faster. Bit-exact against pycocotools.
- **`COCOeval` serializes only the ground-truth fields its kernel reads.**
  Each annotation is projected to the fields the evaluator reads for the
  iouType (`segmentation` only for `segm` / `boundary`, `keypoints` only for
  `keypoints`), in the same pass as the `params.catIds` filter. Printing
  every polygon coordinate through `json.dumps` was ~80 % of a bbox
  `evaluate()`: COCO val2017 jittered bbox drops from ~750 to ~155 ms. A
  ground-truth field pycocotools does not read for the iouType (a malformed
  mask or keypoint list under `bbox`, an unserializable custom field) no
  longer fails the evaluation.
- **Panoptic folds walk label maps run by run.** DT area marginals, the
  GT × DT intersection matrices and boundary PQ's segment boxes count runs
  of identical ids, found 64 pixels at a time (a constant compare for a
  block inside a run, a boundary bitmask otherwise), instead of bumping a
  counter and doing a lookup per pixel. COCO panoptic val2017 on one CPU:
  ~35 % faster; the per-image kernel is 5–6× faster on smooth maps and
  1.5× on noisy ones.
- **Label-map PNGs decode through a fast path** (ADR-0069). Panoptic RGB
  and semantic grayscale label maps unfilter zero-residual spans as copies
  (Paeth in step with the row above) or repeats (Sub); the `png` crate's
  streaming decoder still parses and inflates the file, and anything
  outside 8-bit gray / RGB decodes with the `png` crate as before.
  Decoding COCO val2017 label maps: panoptic 2.3×, semantic 2.2× faster.
- **The Python extension allocates through mimalloc** (ADR-0070). On
  Linux with transparent huge pages enabled (`madvise`, the common
  default), its arenas are huge-page backed, so a fresh process faults its
  working set in 2 MiB at a time instead of 4 KiB. One-shot COCO val2017
  evaluation is 10–16 % faster at one CPU (jittered bbox 168 → 141 ms)
  and 14–21 % at four, for 8–60 MiB more peak RSS; a warm process runs at
  the same speed and settles at a lower RSS. Where THP is disabled the
  speed matches the system allocator. Tools that hook `malloc` no longer
  see the extension's allocations; build with `--no-default-features` to
  profile them.

### Packaging & CI

- Raise MSRV to Rust `1.88` (matching `arrow-*@60.2.0`), pin GitHub Actions
  to commit SHAs with explicit job timeouts, add CI coverage for `msrv`,
  `actionlint`, `test-poison`, and `bench/` formatting/linting, enable MkDocs
  link/nav validation, and standardize `AGENTS.md` and `.agents/skills/`.

## Released versions

Frozen history, newest first, in [`docs/changelog/`](docs/changelog/); leave it
out of searches and sweeps.

- [0.6.0](docs/changelog/0.6.0.md) — 2026-10-30
- [0.5.5](docs/changelog/0.5.5.md) — 2026-10-29
- [0.5.4](docs/changelog/0.5.4.md) — 2026-09-24
- [0.5.3](docs/changelog/0.5.3.md) — 2026-09-23
- [0.5.2](docs/changelog/0.5.2.md) — 2026-09-22
- [0.5.1](docs/changelog/0.5.1.md) — 2026-09-19
- [0.5.0](docs/changelog/0.5.0.md) — 2026-09-19
- [0.4.1](docs/changelog/0.4.1.md) — 2026-09-18
- [0.4.0](docs/changelog/0.4.0.md) — 2026-09-18
- [0.3.0](docs/changelog/0.3.0.md) — 2026-09-16
- [0.2.0](docs/changelog/0.2.0.md) — 2026-06-09
- [0.1.0](docs/changelog/0.1.0.md) — 2026-05-19
- [0.0.4](docs/changelog/0.0.4.md) — 2026-05-16
- [0.0.3](docs/changelog/0.0.3.md) — 2026-05-15
- [0.0.2](docs/changelog/0.0.2.md) — 2026-05-12
- [0.0.1](docs/changelog/0.0.1.md) — 2026-04-30

[Unreleased]: https://github.com/NoeFontana/vernier/compare/v0.6.1...HEAD
[0.6.1]: https://github.com/NoeFontana/vernier/compare/v0.6.0...v0.6.1
