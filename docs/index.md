# vernier

Fast, bit-exact Rust/Python evaluator for COCO instance (bbox, segm, boundary
IoU, OKS keypoints), LVIS federated evaluation, panoptic PQ, and semantic mIoU —
plus TIDE, oLRP, calibration (ECE / MCE), and scenario slicing.
`strict` parity (default) is bit-equal to `pycocotools==2.0.11`, `panopticapi`,
and `lvis-api`; semantic mIoU is calibrated against `mmsegmentation`.

## Install

=== "Python"

    ```sh
    pip install vernier
    ```

=== "CLI"

    ```sh
    cargo binstall vernier-cli
    # or build from source:
    cargo install vernier-cli
    ```

=== "Rust"

    ```sh
    cargo add vernier
    ```

    `vernier` is a facade re-exporting `vernier::{instance, mask, panoptic, semantic, partial}`; leaf crates (e.g. `vernier-core`) can also be used standalone.

## Quickstart

```python
from pathlib import Path
from vernier.instance import Bbox, CocoDataset, Evaluator

gt_bytes = Path("instances_val2017.json").read_bytes()
dt_bytes = Path("detections.json").read_bytes()

dataset = CocoDataset.from_json(gt_bytes)
summary = Evaluator(iou=Bbox()).evaluate(dataset, dt_bytes)
for line in summary.pretty_lines():
    print(line)
```

Already using `pycocotools`? Call `vernier.patch_pycocotools()` to swap `COCOeval` in place — see [Migrate from `pycocotools`](migrate/from-pycocotools.md).

## Paradigms

| Submodule | Input | Metrics | Guide |
| :--- | :--- | :--- | :--- |
| `vernier.instance` | Boxes, RLE/polygon masks, or keypoints + scores | AP, boundary IoU, LVIS AP, TIDE, oLRP, ECE | [Three paradigms](explanation/three-paradigms.md) |
| `vernier.panoptic` | RGB panoptic PNGs + `segments_info` JSON | PQ, SQ, RQ | [Three paradigms](explanation/three-paradigms.md) |
| `vernier.semantic` | Single-channel class-ID label maps | mIoU, FWIoU, pAcc, mAcc | [Three paradigms](explanation/three-paradigms.md) |

## Next steps

- **[Tutorials](tutorials/README.md):** end-to-end COCO evaluation and TIDE error breakdown.
- **[How-to](how-to/README.md):** recipes for arrays, training loops, distributed eval, CLI, calibration, and slicing.
- **[Explanation](explanation/README.md) & [Reference](reference/README.md):** parity design, metric limits, Python API, CLI, and JSON schemas.
- **[Migrate](migrate/README.md):** drop-in guides from `pycocotools`, `faster-coco-eval`, `lvis-api`, `mmsegmentation`, and `panopticapi`.
- **[Benchmarks](benchmarks.md) & [Comparison](comparison.md):** speed/memory tables and when to pick vernier vs alternatives.
