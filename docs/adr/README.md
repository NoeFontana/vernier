# Architecture Decision Records

This directory holds vernier's Architecture Decision Records (ADRs): the
immutable record of *why* the project is built the way it is. Format is
[MADR](https://adr.github.io/madr/).

To propose a new ADR: copy `template.md` to `NNNN-short-kebab-title.md`
with the next free number, fill in *Context / Decision / Consequences*,
open a PR with status `proposed`. On merge, status flips to `accepted`.
Accepted ADRs are immutable — supersede with a later ADR rather than
editing in place.

## Suggested reading order for newcomers

Five themes explain the project's load-bearing decisions; everything
else is detail.

1. **[0002 — parity model](0002-three-tier-parity-model.md).**
   The contract that distinguishes vernier from every other fast COCO
   evaluator: each pycocotools quirk gets a `strict` or `corrected`
   disposition. (Originally three-tier; `aligned` was folded into
   `strict` by the 2026-05-10 amendment.)
2. **[0005 — Similarity trait + matching engine API](0005-similarity-trait-and-matching-engine-api.md).**
   The kernel-vs-engine split that lets bbox / segm / boundary /
   keypoints share one matching loop.
3. **[0009 — vernier-mask crate split](0009-split-mask-kernels-into-vernier-mask-crate.md)**
   and **[0025 — panoptic sibling crate](0025-panoptic-api.md)** /
   **[0028 — semantic sibling crate](0028-sem-seg.md).** The
   architectural firewall that keeps AP, PQ, and mIoU from leaking
   into each other.
4. **[0029 — per-paradigm submodules](0029-namespace.md).** Why the
   public Python surface is `vernier.{instance, panoptic, semantic}`
   instead of one flat namespace.
5. **[0017 — local bench harness](0017-local-bench-harness.md).** How
   the numbers in [`docs/benchmarks.md`](../benchmarks.md) and
   [`docs/comparison.md`](../comparison.md) are produced and gated by
   parity.

## Index

### Foundations

| #    | Title                                                       | Status   |
| ---- | ----------------------------------------------------------- | -------- |
| [0001](0001-record-architecture-decisions.md) | Record architecture decisions (the meta-ADR) | accepted |
| [0027](0027-doc-framework.md) | Diátaxis + mkdocs-material as the docs framework, gated in CI | accepted |

### Parity contract

| #    | Title                                                       | Status   |
| ---- | ----------------------------------------------------------- | -------- |
| [0002](0002-three-tier-parity-model.md) | Parity model — `strict` / `corrected` | accepted (amended 2026-05-10) |
| [0007](0007-patch-pycocotools-policy.md) | `patch_pycocotools` — opt-in `sys.modules` monkey-patch shim | accepted |

### Numerics

| #    | Title                                                       | Status   |
| ---- | ----------------------------------------------------------- | -------- |
| [0003](0003-stable-rust-simd-via-pulp.md) | `pulp` for stable-Rust SIMD with runtime CPU dispatch | accepted |
| [0004](0004-numerical-layout-policy.md) | f32 internal, f64 boundary, SoA, pinned constants | accepted (bbox clause superseded by 0008) |
| [0008](0008-bbox-iou-f64-end-to-end.md) | Bbox IoU computes in f64 end-to-end | accepted (supersedes 0004's bbox clause) |
| [0056](0056-pin-no-fp-contraction-for-bbox-iou.md) | Pin the no-FP-contraction invariant for the bbox IoU kernel (cross-arch golden bits) | proposed |

### Architecture

| #    | Title                                                       | Status   |
| ---- | ----------------------------------------------------------- | -------- |
| [0005](0005-similarity-trait-and-matching-engine-api.md) | Lock the `Similarity` trait + matching-engine API for Phases 1–3 | accepted |
| [0006](0006-threading-model.md) | GIL-drop at every PyO3 entry; single-threaded compute for Phase 1 | accepted |
| [0009](0009-split-mask-kernels-into-vernier-mask-crate.md) | Split mask kernels into the `vernier-mask` workspace crate | accepted |
| [0011](0011-discriminated-kernel-config.md) | Discriminated kernel config replaces the `iou_type` string literal | accepted |
| [0029](0029-namespace.md) | Public Python API as per-paradigm submodules | accepted |

### Instance kernels

| #    | Title                                                       | Status   |
| ---- | ----------------------------------------------------------- | -------- |
| [0010](0010-boundary-iou-isolated-subsystem.md) | Boundary IoU as an isolated subsystem with its own oracle + quirks | accepted |
| [0012](0012-oks-keypoints-surface.md) | OKS keypoints public surface and kernel-coupled defaults | accepted |
| [0043](0043-lrp-oracle-and-namespace.md) | LRP / oLRP — numpy oracle, kemaloksuz tripwire, cross-paradigm namespace | accepted |
| [0044](0044-lrp-thresholds-and-tau-grid.md) | LRP — tau grid resolution and per-kernel TP thresholds | accepted |
| [0045](0045-lrp-keypoints-shipped.md) | LRP for keypoints — shipped, not deferred | accepted |
| [0063](0063-oriented-box-evaluation.md) | Oriented-box evaluation — `RotatedBox` and `Quad` kernels | proposed |

### Public surfaces — dataset, results, streaming, CLI

| #    | Title                                                       | Status   |
| ---- | ----------------------------------------------------------- | -------- |
| [0013](0013-streaming-evaluator.md) | Streaming evaluator — store per-image evals, fold on snapshot | accepted |
| [0014](0014-background-evaluator.md) | `BackgroundEvaluator` — single-worker async wrapper | accepted (amended by 0035) |
| [0015](0015-vernier-cli.md) | Ship `vernier-cli` as a workspace binary linking `vernier-core` directly | accepted |
| [0016](0016-generalized-breakdown-axis.md) | Generalize the A-axis as a value-typed `Breakdown` | accepted |
| [0019](0019-result-tables.md) | Result tables — opt-in, Arrow-backed, zero-overhead by default | accepted (stub-gen claim is errata — see `docs/engineering/python-type-stubs.md`) |
| [0020](0020-parsed-once-dataset-handle.md) | Parsed-once `Dataset` handle as the GT-side derivation cache | accepted |
| [0030](0030-buffer-protocol.md) | Accept detection arrays alongside JSON bytes in streaming update | accepted (amended 2026-05-09 — bitmask + compressed-bytes ingest readmitted) |
| [0035](0035-api-surface-consolidation.md) | Consolidate the streaming / DDP / background public surface | proposed |
| [0038](0038-tables-panoptic-semantic.md) | Result tables for panoptic and semantic — per-class only, sibling result types | accepted |
| [0046](0046-slice-and-aggregate.md) | Slice-and-aggregate — partition manifest, `vernier eval --manifest`, `vernier aggregate` | accepted |
| [0047](0047-threading-model.md) | Opt-in `num_threads` parallelism — zero overhead on the default path | accepted (`_with_dataset` references superseded by 0061) |
| [0059](0059-remove-cli-aligned-parity-value.md) | Remove the `aligned` value from `vernier eval --parity-mode` | proposed |
| [0062](0062-summary-plan-on-the-grid-handle.md) | Carry the summary plan on the grid handle; `summarize()` defaults to its kernel's | proposed |

### Sibling paradigms

| #    | Title                                                       | Status   |
| ---- | ----------------------------------------------------------- | -------- |
| [0025](0025-panoptic-api.md) | Add panoptic-quality (PQ) evaluation as a sibling crate | accepted |
| [0026](0026-lvis-support.md) | Add LVIS federated evaluation in `vernier-core` | accepted |
| [0028](0028-sem-seg.md) | Add semantic segmentation as a `vernier-semantic` sibling crate | accepted |
| [0036](0036-vendor-mmsegmentation-ioumetric.md) | Vendor `mmsegmentation` `IoUMetric` standalone for semantic-segmentation parity | proposed |
| [0037](0037-generalize-semantic-kernel-class-id.md) | Generalize the semantic kernel over class-id type | proposed |

### User-parametrizable evaluation

| #    | Title                                                       | Status   |
| ---- | ----------------------------------------------------------- | -------- |
| [0039](0039-cross-paradigm-evaluator-parameterization.md) | Cross-paradigm conventions for user-parametrizable evaluation | accepted |
| [0040](0040-user-parametrizable-instance-evaluation-grid.md) | User-parametrizable instance evaluation grid | accepted |
| [0041](0041-user-parametrizable-semantic-evaluation.md) | User-parametrizable semantic evaluation (`class_filter`, `class_grouping`) | accepted |
| [0042](0042-user-parametrizable-panoptic-evaluation.md) | User-parametrizable panoptic evaluation | accepted |

### Distributed evaluation

| #    | Title                                                       | Status   |
| ---- | ----------------------------------------------------------- | -------- |
| [0031](0031-dist-eval.md) | `from_partials` and the partial wire format (instance) | accepted (cross-paradigm carve-out superseded by 0032) |
| [0032](0032-dist-eval-paradigms.md) | Distributed evaluation across paradigms | accepted (supersedes 0031's cross-paradigm carve-out) |

### Bench harness

| #    | Title                                                       | Status   |
| ---- | ----------------------------------------------------------- | -------- |
| [0017](0017-local-bench-harness.md) | Local bench harness — subprocess-isolated, uv-managed, parity-coupled | accepted (streaming carve-out superseded by 0033) |
| [0033](0033-multi-paradigm-bench.md) | Extend the bench harness across paradigms (panoptic, semantic, streaming) | accepted (supersedes 0017's streaming carve-out) |
| [0049](0049-bench-cpu-budget.md) | Enforce a per-cell CPU budget and measure memory exactly (and add hotcoco as a baseline) | accepted |
| [0050](0050-parallel-accumulate.md) | Parallelize `accumulate` across the category axis (bit-identical) | proposed |
| [0051](0051-occupied-cell-visiting.md) | Visit only occupied cells; fill the grid in parallel | proposed |
| [0052](0052-accumulate-single-sort.md) | Derive every `accumulate` sort from one permutation per category | proposed |
| [0053](0053-matching-dt-prefilter.md) | Skip the GT scan for detections that cannot match (per-cell column maxima) | proposed |
| [0054](0054-split-parallel-json-ingestion.md) | Split JSON ingestion across the thread budget; round floats correctly | proposed (amended 2026-09-17) |
| [0055](0055-drop-in-params-surface-and-coco-json-adapters.md) | Finish the `COCOeval` drop-in's mutable surface (`ious`, `catIds`); publish the COCO-JSON normalizers | accepted |
| [0057](0057-python-detection-ingest-routes.md) | Two direct detection-ingest routes for in-process callers (list of result dicts, `(N, 7)` matrix) | proposed |
| [0058](0058-keypoints-usecats-zero-disposition.md) | Dispose of keypoints-under-`useCats=0` as `corrected` (quirk F6) | proposed |
| [0060](0060-python-ground-truth-array-ingest.md) | Columnar ground-truth ingest for in-process callers (`CocoDataset.from_arrays`) | proposed |
| [0061](0061-one-ground-truth-parameter-keyword-only-options.md) | One ground-truth parameter (`bytes \| CocoDataset`) and keyword-only options on the instance evaluate surface | accepted |
| [0063](0063-per-sample-ingest-route.md) | A per-sample ingest route for training loops (`coco_inputs`, `coco_metrics`) | accepted (erratum 2026-09-22) |
| [0064](0064-dataset-handle-on-diagnostic-surfaces.md) | The parsed pair (`CocoDataset` + `DetectionsInput`) on every instance surface — TIDE, LRP, confusion matrix, FP-IoU histogram, `tables=` / `manifest=` | proposed |
| [0065](0065-federated-cap-on-the-streaming-evaluators.md) | Apply the LVIS per-image cap per streaming batch (`StreamingEvaluator`, `BackgroundEvaluator`) | proposed |
| [0066](0066-columnar-detections-and-packed-eval-grid.md) | Columnar detection storage, `DetectionsBatch` ingest, and packed evaluation grids | proposed |
| [0067](0067-synthetic-twin-workloads.md) | Gate synthetic twins of real bench workloads on measured equivalence | accepted |
| [0068](0068-accumulate-from-true-positive-events.md) | Accumulate PR curves from their true-positive events | proposed |
| [0069](0069-label-map-png-fast-path.md) | Decode label-map PNGs through a fast path, the `png` crate as fallback | proposed |
| [0070](0070-mimalloc-extension-allocator.md) | Ship mimalloc as the Python extension's global allocator | proposed |
| [0071](0071-rfdetr-cache-key-names-the-generating-release.md) | Key rf-detr predictions on the release that generated them, not the installed pin | proposed |
| [0072](0072-split-the-oracle-pillow-pin-by-python-version.md) | Split the oracle Pillow pin by Python version | proposed |

### TIDE design package — proposed cluster

The four ADRs below were drafted together (2026-05-02) as a single
TIDE-error-decomposition design. Read them as a set; the kernel
implementation under `crates/vernier-core/src/tide/` cites them
individually and the per-decision precision matters for future
supersession.

| #    | Title                                                       | Status   |
| ---- | ----------------------------------------------------------- | -------- |
| [0021](0021-tide-oracle.md) | TIDE error decomposition — numpy oracle as the correctness model | proposed |
| [0022](0022-tide-thresholds.md) | TIDE thresholds and per-kernel defaults | proposed (machinery shipped; val2017 cross-model run + amendment pending) |
| [0023](0023-tide-cross-class-strategy.md) | Cross-class IoU as an orchestrator-level side pass | proposed |
| [0024](0024-tide-keypoints-deferred.md) | TIDE on keypoints (OKS) — deferred | proposed |

### Calibration — proposed

| #    | Title                                                       | Status   |
| ---- | ----------------------------------------------------------- | -------- |
| [0018](0018-calibration.md) | Calibration metrics for modern detection architectures (Phase 5) | proposed |

### Operational

| #    | Title                                                       | Status   |
| ---- | ----------------------------------------------------------- | -------- |
| [0034](0034-aarch64-linux-gnu-release-target.md) | Add `aarch64-unknown-linux-gnu` to the `vernier-cli` Release target list | proposed |
| [0048](0048-vernier-facade-crate.md) | Promote `vernier` to a facade crate and retire speculative name reservations | accepted (first-publish version is errata — see the ADR's §"Versioning and publish order") |
