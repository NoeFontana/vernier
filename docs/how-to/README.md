# How-to guides

Task-oriented recipes for specific evaluation workflows.

## Core evaluation

- [Configure the evaluator](configure-evaluator.md) — `iou`, `parity_mode`, `max_dets`, `use_cats`, and `cast_inputs`.
- [Custom evaluation grids](custom-evaluation-grids.md) — custom `iou_thresholds`, `recall_thresholds`, `area_ranges`, and `evaluate_tables`.
- [Evaluate with boundary IoU](boundary-iou.md) — the `Boundary()` kernel and dilation configuration.
- [Evaluate keypoints with OKS](keypoints-oks.md) — `Keypoints()` with per-category sigmas.
- [Submit detections as numpy arrays or DLPack tensors](array-ingest.md) — skip JSON for tight model-to-evaluator loops.

## Training loops & scale

- [Metrics inside a training loop](training-loop-metrics.md) — streaming evaluation over batches per epoch.
- [Evaluate on a background thread](background-evaluator.md) — overlap evaluation with training via `BackgroundEvaluator`.
- [Distributed evaluation across ranks](distributed-eval.md) — rank-local evaluation and gather across instance, semantic, and panoptic.
- [Evaluate with `vernier eval`](cli-eval.md) — static CLI binary for CI pipelines without Python.

## Diagnostics & slicing

- [Use result tables](result-tables.md) — per-image, per-class, per-detection, and per-pair Polars DataFrames.
- [Evaluate model calibration](calibration.md) — detection ECE, MCE, reliability bins, and `StreamingSnapshot`.
- [Slice an evaluation by scenario](scenario-slicing.md) — partition manifests, joint `cross_axes`, and `vernier aggregate` (`mPC`/`rPC`).
- [Per-class metrics broken down by manifest slice](per-class-by-slice.md) — combining `tables=` and `manifest=` workflows.
