# Benchmarking results

Captured runs of `vernier-bench` (ADR-0017). Each file is a snapshot of one
machine on one day — cross-machine aggregation is intentionally absent (the
harness scopes everything by machine fingerprint, see ADR-0017 §"Out of
scope"). One file per snapshot — typically a month's worth of cells captured
together.

## Index

* [2026-11-hotcoco-1.5-fce-1.8.1-round.md](./2026-11-hotcoco-1.5-fce-1.8.1-round.md)
  — **current headline snapshot for every paradigm.** Full release-mode
  re-measurement at `b7b160d56be0` updating actively developed baselines
  (`hotcoco` `1.0.1` → `1.5.0`, `faster-coco-eval` `1.8.0` → `1.8.1`;
  `ufcoco` still at `0.1.14`) and adding `hotcoco_panoptic`. `vernier` at HEAD
  (with mimalloc + PNG fast path) now wins every cell including 1-CPU
  jittered bbox (`134.3 ms` vs `ufcoco` `154.7 ms`), panoptic drops to `3.68 s`
  (`1.92×` faster than `hotcoco_panoptic` `7.07 s`, `9.61×` faster than
  `panopticapi`), and semantic drops to `1.56 s` (`28.60×` faster than
  `mmsegmentation`). `hotcoco 1.5.0` cuts COCO/Objects365 latency ~64–84% and
  reduces its LVIS tensor divergences from 7,069 to 629 cells (still failing
  float-tolerance).
* [2026-10-release-0.6.0-round.md](./2026-10-release-0.6.0-round.md)
  — superseded by the 2026-11 round. Full release-mode
  re-measurement for the 0.6.0 tag, same host fingerprint as 0.5.5, and the
  first round with ufcoco (`ultrafast-pycocotools`) as a baseline. On real
  RF-DETR Nano bbox, vernier is 47.4× / 11.2× / 4.7× / 1.09× faster than
  pycocotools / faster-coco-eval / hotcoco / ufcoco (954.6 → 492.5 ms); LVIS
  −45 %, Objects365 −52 % / −57 % (1 / 8 CPUs). ufcoco wins one cell,
  jittered bbox at one CPU (0.95×). Adds a replay of RF-DETR's own validation
  `compute()`: 2.6× (det) and 5.3× (seg) faster than ufcoco.
* [2026-10-release-0.5.5-round.md](./2026-10-release-0.5.5-round.md)
  — superseded by the 0.6.0 round. Full release-mode
  re-measurement for the 0.5.5 tag. It is the first round to render the real
  RF-DETR cells directly, and the first to measure the competitor thread
  columns on the same SHA. On real RF-DETR Nano bbox, vernier is 23.8× /
  5.7× / 2.4× faster than pycocotools / faster-coco-eval / hotcoco. LVIS is
  −7.2 % and Objects365 −7.2 % / −10.7 % (1 / 8 CPUs), with the competitor
  controls flat. Records a kernel update that changed the host fingerprint
  and made pycocotools 17.5 % slower on jittered COCO bbox.
* [2026-09-rfdetr-real-predictions.md](./2026-09-rfdetr-real-predictions.md)
  — superseded by the 0.6.0 round for bbox / segm numbers; still the
  source for the real ViTPose keypoints row. Release-mode cells
  against real RF-DETR `Nano` and `SegNano` predictions on COCO
  val2017 (513,808 and 430,516 detections) — the first segm cell
  measured on real predicted masks, and the first rf-detr round after
  the `v3` prediction-cache fix. 22.4× / 5.4× / 2.3× on bbox and
  9.4× / 4.2× / 2.0× on segm against pycocotools / faster-coco-eval /
  hotcoco, with AP bit-identical across all four. Records the one cell
  where hotcoco's evaluate kernel beats vernier's, and does not cover
  boundary (a release-mode cell is a multi-hour job) or thread
  scaling.
* [2026-09-release-0.4.0-round.md](./2026-09-release-0.4.0-round.md)
  — superseded by the 0.5.5 round. Full release-mode re-measurement for
  the 0.4.0 tag, same host as the two rounds below. Objects365 8.771 s →
  6.60 s at one CPU and 4.702 s → 3.20 s at eight, with both competitor
  arms flat within 2 % as controls; LVIS 80.98× over lvis-api and
  bit-equal to it; COCO bbox 354 → 305 ms. Also records the two
  measurement failures this round caught — a contaminated thread job
  that produced a fake segm regression, and a refresh recipe that had
  been silently emitting `dev`-mode data.
* [2026-09-longtail-perf-round.md](./2026-09-longtail-perf-round.md)
  — superseded by the round above. Before/after for the four changes that
  stopped the evaluate path paying for empty cells (ADR-0050, ADR-0051).
  Objects365 at 8 threads 8.76 s → 4.70 s (from losing to hotcoco to
  1.7× ahead), LVIS −23 %, COCO flat.
* [2026-09-hotcoco-fce-1.8-and-scale.md](./2026-09-hotcoco-fce-1.8-and-scale.md)
  — the round that added hotcoco as a baseline, moved
  faster-coco-eval to 1.8.0, enforces a per-cell CPU budget so every
  impl gets equal compute (ADR-0049), measures memory exactly
  (per-stage `VmHWM`), and adds an Objects365 scale cell where
  faster-coco-eval OOMs. Supersedes the 2026-05 numbers below: the
  budget changed what a "single-thread" cell means, and the host
  differs.
* [2026-05-vernier-vs-alternatives.md](./2026-05-vernier-vs-alternatives.md)
  — current cross-paradigm dev-mode snapshot. Instance (bbox / segm /
  boundary / keypoints), panoptic, and the vernier-only synthetic
  semantic baseline. Carries the perf-round timeline so a reader can
  see how each cell got to its current numbers.
* [2026-05-detr-r50-real-predictions.md](./2026-05-detr-r50-real-predictions.md)
  — release-mode snapshot of the bbox cell against real
  `facebook/detr-resnet-50` predictions on COCO val2017 (150,680
  detections). Companion to the jittered-DT cells; documents the
  real-distribution gap that synthetic workloads don't exercise.
* [2026-05-mask2former-real-predictions.md](./2026-05-mask2former-real-predictions.md)
  — release-mode panoptic + semantic cells against real
  `facebook/mask2former-swin-tiny-coco-panoptic` (COCO val2017) and
  `facebook/mask2former-swin-tiny-ade-semantic` (ADE20K val)
  predictions. Companion to the perfect-DT panoptic / synthetic
  semantic cells; closes the real-distribution gap on two more
  paradigms.
* [2026-05-bbox-cdf.md](./2026-05-bbox-cdf.md) — Stage 0 measurement
  for the bbox-IoU optimization plan. **Two regimes**: multi-category
  sparse (val2017: median `G·D = 1`, drop 1b/1c/2c, lever is per-call
  overhead) vs single-category dense (synthetic G=200/c=1: median
  `G·D = 20k`, 1b/1c/2c become positive ROI, lever is the inner loop).
  Drove the call to drop explicit `pulp::Simd` lanes for the val2017
  shape.

## Instrumentation guides

* [bbox-iou-stage0-instrumentation.md](./bbox-iou-stage0-instrumentation.md)
  — `bench-histogram` Cargo-feature workflow for capturing the
  per-call `(G, D, wall_ns)` distribution. The feature still ships in
  `vernier-core` / `vernier-ffi`; this is the live how-to.

## Reproducing a run

One cell, to check the harness resolves before committing to a round:

```bash
just bench-run --impl all --workload coco_val2017_jittered_seed0 \
    --iou bbox --mode release

just bench-run --help          # every flag
uv run --directory bench python -m bench report --since 1h
uv run --directory bench python -m bench compare --base <sha> --head <sha>
```

> **`--mode` defaults to `dev`, which is one rep with no warmup and no
> IQR gate.** A cell run without `--mode release` produces a single
> sample whose reported IQR is `0 ns` — it is a smoke test, not a
> measurement, and it must never reach a published table. This is not
> hypothetical: the refresh recipe carried in the 2026-09 snapshot
> omitted the flag under a comment that said "release", and the
> `0 ns` IQR is what gave it away.

The harness writes JSON + `.npy` per impl under
`bench/results/<git_sha>/<machine_fp>/<paradigm>/<workload>/<iou>/<impl>.json`.
The COCO GT is sha256-pinned (`tools/fetch-coco-val.sh` matches); set
`VERNIER_COCO_GT_PATH` to skip the harness's own download. See ADR-0017
and `bench/README.md` for the full surface.

## Refreshing the published numbers

**This is the canonical command list.** It lives here and nowhere else:
it used to be copied into each snapshot and into the release runbook,
and the copies drifted — one of them silently produced `dev`-mode data
for a table captioned "release". Link to this section rather than
pasting it.

```bash
just bench-sync                 # rebuild vernier + every competitor venv

# --- instance: the headline cells -------------------------------------
# `--impl all` selects the impls that support each metric
# (matrix.py: IMPL_PARADIGM_SUPPORT) — boundary has no pycocotools or
# hotcoco arm, so its row set is deliberately smaller.
for iou in bbox segm boundary; do
  just bench-run --impl all --workload coco_val2017_jittered_seed0 \
      --iou "$iou" --mode release
done

# Keypoints has its OWN workload — the bbox/segm/boundary one does not
# carry keypoint annotations and rejects `--iou keypoints`.
just bench-run --impl all --workload coco_val2017_keypoints_jittered_seed0 \
    --iou keypoints --mode release

# --- thread scaling ---------------------------------------------------
for iou in bbox segm boundary; do
  just bench-run --impl vernier --workload coco_val2017_jittered_seed0 \
      --iou "$iou" --num-threads 1,2,4,8 --mode release --no-parity
done
just bench-run --impl vernier --workload coco_val2017_keypoints_jittered_seed0 \
    --iou keypoints --num-threads 1,2,4,8 --mode release --no-parity
# The competitor columns. README's thread table quotes their nt=8
# ratios, and the renderer draws one SHA, so skipping them silently drops
# those columns from docs/benchmarks.md. pycocotools is single-threaded
# and boundary has no hotcoco arm.
for impl in hotcoco ufcoco faster-coco-eval; do
  for iou in bbox segm; do
    just bench-run --impl "$impl" --workload coco_val2017_jittered_seed0 \
        --iou "$iou" --num-threads 1,2,4,8 --mode release --no-parity
  done
  just bench-run --impl "$impl" --workload coco_val2017_keypoints_jittered_seed0 \
      --iou keypoints --num-threads 1,2,4,8 --mode release --no-parity
done
for impl in ufcoco faster-coco-eval; do
  just bench-run --impl "$impl" --workload coco_val2017_jittered_seed0 \
      --iou boundary --num-threads 1,2,4,8 --mode release --no-parity
done

# --- real predictions: the headline bbox / segm rows ------------------
# These back README's bbox and segm rows. Fetch the caches with
# `just data-pull --only real-models`; they are keyed by the generating
# rfdetr release + blob version, see
# docs/engineering/real-predictions-parity.md.
# Boundary is deliberately absent: one vernier pass over the segnano
# masks costs ~470 s, so a release-mode cell is an overnight job.
just bench-run --impl all --workload coco_val2017_rfdetr_nano_v1.6.5.post0 \
    --iou bbox --mode release
for iou in bbox segm; do
  just bench-run --impl all --workload coco_val2017_rfdetr_segnano_v1.6.5.post0 \
      --iou "$iou" --mode release
done

# --- LVIS v1 val ------------------------------------------------------
just bench-run --impl all --workload lvis_v1_val_jittered_seed0 \
    --iou bbox --mode release

# --- panoptic / semantic ---------------------------------------------
# No `--iou` here: `--paradigm` auto-derives from the workload, and each
# of these paradigms has exactly one metric (`pq`, `miou`), chosen by the
# paradigm rather than the flag. `--iou` only accepts the four *instance*
# metrics and rejects `pq` / `miou` outright.
just bench-run --impl all --workload coco_panoptic_val2017_perfect --mode release
just bench-run --impl all --workload coco_val2017_semantic_perfect --mode release

# --- Objects365 scale cell -------------------------------------------
# Per-impl, and `dev` on purpose: one rep takes minutes, and a runner
# that OOMs (faster-coco-eval, ~30 GiB) aborts its whole cell, so one
# OOM must not take the others with it.
for impl in vernier hotcoco ufcoco pycocotools; do
  just bench-run --impl "$impl" --workload objects365_val_jittered_seed0 \
      --iou bbox --mode dev --no-parity
done
# README's Objects365 row also quotes the 8-CPU figure.
for impl in vernier hotcoco ufcoco; do
  just bench-run --impl "$impl" --workload objects365_val_jittered_seed0 \
      --iou bbox --num-threads 8 --mode dev --no-parity
done

python tools/render_benchmarks.py
```

`render_benchmarks.py` regenerates **`docs/benchmarks.md` only**. These
files hand-mirror numbers from it and have to be updated in the same
commit, or they drift — which is how `docs/comparison.md` came to claim
`~57×` against lvis-api while `README.md` claimed `73.1×`:

`render_benchmarks.py` renders one SHA at a time. The rf-detr cells
above are in it, so README's bbox / segm rows mirror `docs/benchmarks.md`
like the others. The real ViTPose keypoints row is still not in it, and
stays mirrored from the 2026-09 rf-detr snapshot.

| file | what it mirrors |
| --- | --- |
| `README.md` (tagline, headline table, thread table, host footer) | instance + panoptic + semantic + LVIS + rf-detr cells, version pins; keypoints row from the 2026-09 rf-detr snapshot |
| `docs/comparison.md` ("At a glance", per-library sections) | per-library ratios and peak-RSS figures |
| `docs/index.md` | the thread-scaling headline |
| `docs/migrate/from-faster-coco-eval.md` | boundary and segm ratios at 1 and 8 CPUs |
| `docs/how-to/configure-evaluator.md`, `docs/how-to/cli-eval.md` | the `num_threads` scaling figures |

Then add a dated snapshot under this directory and re-point the index
above at it.
