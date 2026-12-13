# Debugging mAP drops with TIDE

`Evaluator.evaluate` tells you *how much* mAP moved; `vernier.instance.error_decomposition` implements TIDE (Bolya et al., 2020) to tell you *why*. It decomposes the COCO `AP@[.50:.95]` gap into six mutually exclusive error bins (`cls`, `loc`, `both`, `dupe`, `bkg`, `missed`), each reported as the ΔmAP your model would gain if that error type were fixed.

**Prerequisites:** `pip install vernier`

## 1. Run a minimal example

This self-contained script builds one 200×200 image with four ground-truth objects (`cat #1`, `cat #2`, `dog #1`, `dog #2`) and four detections that introduce one background false positive, one localization error, one classification error, and one missed object:

```python
import json
from vernier.instance import error_decomposition

gt = json.dumps(
    {
        "images": [{"id": 1, "width": 200, "height": 200}],
        "categories": [{"id": 1, "name": "cat"}, {"id": 2, "name": "dog"}],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [0, 0, 20, 20], "area": 400},
            {"id": 2, "image_id": 1, "category_id": 1, "bbox": [40, 0, 20, 20], "area": 400},
            {"id": 3, "image_id": 1, "category_id": 2, "bbox": [80, 0, 20, 20], "area": 400},
            {"id": 4, "image_id": 1, "category_id": 2, "bbox": [120, 0, 20, 20], "area": 400},
        ],
    }
).encode()

dt = json.dumps(
    [
        # High-score background FP on cat ranked above the real cat TP
        {"image_id": 1, "category_id": 1, "bbox": [0, 150, 20, 20], "score": 0.98},
        # True positive on cat #1
        {"image_id": 1, "category_id": 1, "bbox": [0, 0, 20, 20], "score": 0.95},
        # Localization error on cat #2 (shifted 10px -> IoU = 1/3, in [t_b, t_f))
        {"image_id": 1, "category_id": 1, "bbox": [50, 0, 20, 20], "score": 0.85},
        # Classification error: predicts cat on dog #1 (IoU = 1.0, wrong class)
        {"image_id": 1, "category_id": 1, "bbox": [80, 0, 20, 20], "score": 0.80},
        # dog #2 has no detection -> missed
    ]
).encode()

report = error_decomposition(gt, dt)
print(f"baseline_map: {report.baseline_map:.4f}")
for name, delta in sorted(report.delta.items(), key=lambda kv: -kv[1]):
    print(f"  {name:<7s} +{delta:.4f}")
print(f"all_fp:       +{report.delta_all_fp_removed:.4f}")
print(f"config:       {report.config}")
```

Running it produces:

```text
baseline_map: 0.1262
  missed  +0.3738
  cls     +0.2525
  loc     +0.2071
  bkg     +0.1262
  both    +0.0000
  dupe    +0.0000
all_fp:       +0.1262
config:       TideConfig(t_f=0.5, t_b=0.1, kernel='bbox')
```

## 2. Read the report

`TideReport` returns four fields:

- **`baseline_map`** — COCO `AP@[.50:.95]` (`area=all`, `max_dets=max_dets_per_image`) before any correction. Under TIDE's convention, a category that has ground-truth objects and zero detections contributes `0.0` to the mean rather than being dropped.
- **`delta`** — per-bin ΔmAP dictionary. All six keys are always present (`0.0` when empty). Sort descending to see the highest-leverage failure mode first.
- **`delta_all_fp_removed`** — reference ΔmAP if every false positive were dropped ("perfect rejection", lifting precision only). **Per-bin deltas do not sum to `1 - baseline_map` or `delta_all_fp_removed`:** each bin is evaluated by independently fixing that error class, and `cls`/`loc` reclassify FPs into true positives (lifting both precision and recall) while `missed` removes unmatched GTs from the recall denominator — so `missed`, `cls`, and `loc` can each exceed `delta_all_fp_removed`, as seen above. The only universal bound is `baseline_map + delta[k] <= 1.0`.
- **`config`** — the resolved `TideConfig(t_f, t_b, kernel)`, keeping saved reports self-describing.

| Bin | Condition at `(t_f, t_b)` | Correction applied | Where to look |
| --- | --- | --- | --- |
| `cls` | Wrong-class GT with `IoU >= t_f` | Relabel DT to that GT's class | Classification head, class imbalance, label noise; follow up with `confusion_matrix` |
| `loc` | Same-class GT with `t_b <= IoU < t_f` (and `>=` cross-class IoU) | Snap DT box/mask onto that GT | Box/mask regression loss, anchor/query alignment |
| `both` | Wrong-class GT with `t_b <= IoU < t_f` (and no same-class `>=` it) | Drop DT | Joint classification and localization, often small or occluded objects |
| `dupe` | Same-class GT with `IoU >= t_f`, already matched by a higher-scoring DT | Drop DT | NMS threshold, duplicate-suppression / matching loss |
| `bkg` | `IoU < t_b` against every GT | Drop DT | Score calibration, confidence threshold, hard-negative mining |
| `missed` | Ground-truth object with no same-class match at `t_f` | Remove missed GT from recall denominator | Input resolution, small-object recall, score cutoff |

## 3. Run on COCO files and drill down

On real datasets, parse the ground truth once with `CocoDataset.from_json` and pass the handle to both `error_decomposition` and `confusion_matrix`:

```python
from pathlib import Path
from vernier.instance import CocoDataset, Segm, confusion_matrix, error_decomposition

dataset = CocoDataset.from_json(Path("instances_val2017.json").read_bytes())
dt = Path("detections.json").read_bytes()

report = error_decomposition(dataset, dt, iou=Segm())
print(report.delta)

if report.delta["cls"] > 0.02:
    # Raw (gt_class, dt_class) counts complement TIDE's ΔmAP cost view.
    cm = confusion_matrix(dataset, dt)
    print(cm.head(10))
```

- `dt` accepts COCO results JSON `bytes`, result dicts, columnar `Detections`, or an `(N, 7)` array.
- Supported kernels: `Bbox()` (default), `Segm()`, and `Boundary(dilation_ratio=0.02)`.
- `parity_mode` defaults to `"corrected"`; pass `parity_mode="strict"` to match pycocotools matching semantics.
- `confusion_matrix` reports raw `(gt_class, dt_class)` counts (frequency view), complementing TIDE's `cls` ΔmAP (cost view).

## Choosing thresholds

`t_f` is the foreground match threshold (default `0.5`); `t_b` separates localized near-misses (`loc` / `both`) from background false positives (`bkg`).

| Kernel | Default `t_f` | Default `t_b` | Why |
| --- | --- | --- | --- |
| `Bbox()` | `0.5` | `0.1` | Standard COCO foreground and paper background floor |
| `Segm()` | `0.5` | `0.1` | Mask IoU tracks bbox IoU closely for `t_b` |
| `Boundary(dilation_ratio=0.02)` | `0.5` | `0.05` | Boundary bands compress IoU values |

Override either threshold per call:

```python
from vernier.instance import Boundary, error_decomposition

report = error_decomposition(dataset, dt, iou=Boundary(), t_f=0.5, t_b=0.05)
```

Before tuning `t_b`, inspect your false positives' IoU spread with `fp_iou_histogram`:

```python
import numpy as np
from vernier.instance import Boundary, fp_iou_histogram

h = fp_iou_histogram(dataset, dt, iou=Boundary())
max_iou = np.maximum(h.iou_same, h.iou_cross)
bkg_frac = (max_iou < 0.05).mean()
```

Keep `(t_f, t_b)` fixed when comparing models: changing thresholds moves error mass between bins rather than removing errors.

## What TIDE does NOT do

- **Keypoints (OKS)** — `error_decomposition(..., iou=Keypoints(...))` raises `NotImplementedError`: COCO keypoints is single-class (so `cls` and `both` are structurally empty), and OKS is not an IoU.
- **Per-class breakdown** — `TideReport` is dataset-wide. Pair it with `Evaluator(..., tables="per_class")` to find weak classes and `confusion_matrix` to inspect class swaps.
- **In-loop training evaluation** — `error_decomposition` runs up to 8 evaluation passes (baseline + non-empty bins + all-FP-removed), roughly 6× `Evaluator.evaluate`. Run it offline on saved checkpoints rather than on every validation step.

## Next steps

- [TIDE: what it answers, and what it doesn't](../explanation/tide-and-its-limits.md)
- [`vernier.instance` reference](../reference/python/instance.md)
- [TIDE paper (Bolya et al., ECCV 2020)](https://arxiv.org/abs/2008.08115)
