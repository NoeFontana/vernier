# How vernier compares

Concise decision aid for COCO-style evaluation libraries. See
[Benchmarks](benchmarks.md) for raw timings/RSS and [Migrate](migrate/README.md)
for drop-in migration guides.

## TL;DR

| Library | Scope | Parity vs reference | Speed vs vernier | Pick it when… |
| :--- | :--- | :--- | :--- | :--- |
| `pycocotools` | Instance (`bbox` / `segm` / `keypoints`) | Reference | 20–54× slower (real val2017) | Downstream strictly scrapes pycocotools private attributes |
| `faster-coco-eval` | Instance (+ `boundary`) | Approximate (undocumented quirk fixes) | 8.2–11.4× slower (real); 19.9× (`boundary`) | Existing CI already runs it and strict parity isn't needed |
| `hotcoco` | Instance (+ OBB, Open Images), LVIS, panoptic, semantic, tracking | Float-tolerant ("double precision", differs on LVIS) | 1.56–1.68× slower (real); 1.78× (LVIS); 1.92× (PQ) | You want TIDE, visualization, tracking, or OBB in one dep |
| `ultrafast-pycocotools` | Instance (+ `boundary`) | Matches evaluator arrays (no quirk table; boundary differs) | 1.21–1.52× slower (real); ~2× at 8 CPUs; ~79× (`boundary`) | You rely on `COCO` Python object internals or minimal bbox RSS |
| `panopticapi` | Panoptic | Reference | 9.6× slower (val2017) | Tooling parses `pq_compute_*` script behavior directly |
| `lvis-api` | LVIS federated | Reference | 217× slower · 20× higher peak RSS | Tooling depends on `LVISEval` Python attributes |
| `boundary-iou-api` | Boundary IoU | Reference | 22.3× slower (val2017) | Scripts import `boundary_iou.coco_instance_api.COCOeval` |
| `mmsegmentation` | Semantic segmentation (training + eval) | Reference (`IoUMetric`) | 28.6× slower (val2017) | You need the full training framework, not just evaluation |

## Fast alternatives

- **[`hotcoco`](https://github.com/derekallman/hotcoco):** Rust + PyO3 evaluator with broader task tooling (OBB, Open Images, tracking, TIDE, confusion matrices, dataset browser). Claims double-precision parity without a per-quirk disposition table (LVIS differs on 629 per-cell precision entries vs `lvis-api`, whereas `vernier` is bit-equal). `vernier` leads every shared cell (1.56–1.92× on 1 CPU; 1.45× on 8-CPU Objects365) and uses less RSS on Seg-Nano `segm` (502 vs 648 MiB) and Objects365 (987 MiB vs 1.23 GiB); `hotcoco` uses less RSS on panoptic (91 vs 204 MiB).
- **[`ultrafast-pycocotools` (ufcoco)](https://github.com/developer0hye/ultrafast-pycocotools):** Rust + PyO3 `COCO`/`COCOeval` keeping pycocotools' Python object model, without panoptic/semantic/LVIS or a published quirk contract. `vernier` is faster on every cell (1.25× Nano `bbox`, 1.52× Seg-Nano `segm`, 1.94–2.21× at 8 threads, ~79–84× on `boundary`, 2.6×/5.3× on RF-DETR in-loop `compute()`). `ufcoco` keeps the smallest peak RSS on COCO `bbox`/`segm`/`keypoints` (224 vs 276 MiB on Nano `bbox`).
- **[`faster-coco-eval`](https://github.com/MiXaiLL76/faster_coco_eval):** C++/Python reimplementation with undocumented quirk changes and implicit thread pools on C++/Python sides. `vernier` is 8.2–11.4× faster per CPU on real val2017 (`boundary` 19.9×; 34.5× on 8-CPU `segm`) with an explicit `strict` vs `corrected` parity contract.

## Reference implementations

- **[`pycocotools`](https://github.com/cocodataset/cocoapi/tree/master/PythonAPI/pycocotools):** Canonical COCO bbox/segm/keypoints oracle. `vernier` reproduces `2.0.11` bit-for-bit in `strict` mode (including CLI `--emit text`) and offers one-line `vernier.patch_pycocotools()`. Keep `pycocotools` only if external code inspects internal `COCOeval` attributes beyond the shim.
- **[`panopticapi`](https://github.com/cocodataset/panopticapi):** Reference PQ evaluator (`9.6×` slower than `vernier`, vs `hotcoco` `7.07 s`); `vernier.panoptic` matches per-class TP/FP/FN bit-exactly in `strict` mode.
- **[`lvis-api`](https://github.com/lvis-dataset/lvis-api):** Reference LVIS federated evaluator (`217×` slower, `15.08 GiB` vs `787 MiB` peak RSS); `vernier` matches LVIS `bbox` bit-for-bit in `strict` mode.
- **[`boundary-iou-api`](https://github.com/bowenc0221/boundary-iou-api):** Reference boundary IoU subclass (`22.3×` slower than `vernier`). Matches `dilation_ratio=0.02` default.
- **[`mmsegmentation`](https://github.com/open-mmlab/mmsegmentation):** Full semantic segmentation training framework; `vernier.semantic` covers evaluation (`mIoU`, `FWIoU`, `pAcc`, `mAcc`) calibrated against `IoUMetric` (`28.6×` faster).

## Beyond AP

All computed in a single matching pass from `Evaluator.evaluate(...)` / `vernier eval` — avoiding `N` separate libraries with divergent TP/FP rules:

- **oLRP (`vernier.instance.optimal_lrp` / `--metric olrp`):** Optimal Localization-Recall-Precision (`oLRP_Loc`, `oLRP_FP`, `oLRP_FN`, optimal `tau`), gated against a clean-room oracle and `kemaloksuz/LRP-Error`. See [LRP and its limits](explanation/lrp-and-its-limits.md).
- **Detection calibration (`calibration=True`):** ECE / MCE / reliability folded directly over COCO's own matched TP/FP pairs (unlike `torchmetrics` or `netcal`, which require manual matching). See [Calibration and its limits](explanation/calibration-and-its-limits.md).
- **Scenario slicing & aggregation (`--manifest` + `vernier aggregate`):** Per-`(axis, value)` metrics in one pass plus cross-run `mPC`/`rPC` tables. See [Slice an evaluation by scenario](how-to/scenario-slicing.md).

## Non-goals

- **Visualization:** produces metrics and Polars/Arrow tables, not box overlays (use [`supervision`](https://github.com/roboflow/supervision) or [`fiftyone`](https://github.com/voxel51/fiftyone)).
- **Training-framework callbacks:** provides `Evaluator.evaluate()`, GIL-free `BackgroundEvaluator`, and rank-local distributed gather rather than framework-specific loggers.
- **HTML reports:** emits structured JSON/text for downstream reporting.
- **Model zoo / inference:** evaluates predictions you already generated.
