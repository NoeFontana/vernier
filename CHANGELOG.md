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

## [0.6.3] - 2026-12-22

### Security

- **Dependency advisories:** Update the locked development, benchmark and docs
  dependencies to releases that fix published advisories (`anyio`, `certifi`,
  `filelock`, `fsspec`, `Pillow`, `pymdown-extensions`, `setuptools`, `torch`,
  `transformers`, `urllib3`). The wheel's base requirements are unchanged.
  The oracle Pillow pin becomes `13.0.0`, with `12.3.0` on Python 3.10, and
  `vernier-panoptic` gains `ORACLE_PILLOW_PIN_PY310` (ADR-0072). Python 3.10
  environments keep the `Pillow`, `filelock` and `transformers` advisories
  whose fixes require Python 3.11. The benchmark harness and its runner
  environments (`bench/`) now require Python 3.11, so their locks carry none of
  those.

### Changed

- **`real-models` extra:** pins `rfdetr==1.13.0` (from `1.12.1`) and requires
  `Pillow>=11`, which that release needs.

### Fixed

- **rf-detr prediction cache:** a cache miss no longer runs inference with a
  different `rfdetr` release and saves the output under the published
  `1.6.5.post0` name. It now refuses and points at `just data-pull`
  (ADR-0071).

## Released versions

Frozen history, newest first, in [`docs/changelog/`](docs/changelog/); leave it
out of searches and sweeps.

- [0.6.2](docs/changelog/0.6.2.md) — 2026-12-13
- [0.6.1](docs/changelog/0.6.1.md) — 2026-12-13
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

[Unreleased]: https://github.com/NoeFontana/vernier/compare/v0.6.3...HEAD
[0.6.3]: https://github.com/NoeFontana/vernier/compare/v0.6.2...v0.6.3
