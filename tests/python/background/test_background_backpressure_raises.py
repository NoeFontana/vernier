"""``submit(timeout=0.0)`` raises a structured ``QueueFullError`` on saturation.

The ``timeout=0.0`` (try-send) backpressure mode is documented to raise
``vernier.instance.QueueFullError`` immediately if the channel has no space. The
exception carries the configured ``queue_capacity`` and the request's
``timeout`` so callers can build retry policy on top.

Saturation must not depend on the caller outrunning the worker, so the
first batch is one the worker is slow to *evaluate*. ``submit`` parses on
the calling thread and only matching runs on the worker, so the cost lives
in the ground truth: many annotations on one image, against a small
detection payload.
"""

from __future__ import annotations

import json

import vernier


def test_queue_full_raises_with_structured_attrs() -> None:
    box = [10, 10, 50, 50]
    gt = json.dumps(
        {
            "images": [{"id": 1, "width": 100, "height": 100}],
            "categories": [{"id": 1, "name": "widget"}],
            "annotations": [
                {
                    "id": i + 1,
                    "image_id": 1,
                    "category_id": 1,
                    "bbox": box,
                    "area": 2500,
                    "iscrowd": 0,
                }
                for i in range(20_000)
            ],
        }
    ).encode()
    heavy_dt = {"image_id": 1, "category_id": 1, "bbox": box, "score": 0.5}
    heavy = json.dumps([heavy_dt] * 100).encode()
    # `worker_nice=19` (lowest priority) gives the calling thread a
    # better chance at filling the queue before the worker drains it.
    ev = vernier.instance.BackgroundEvaluator(gt, queue_capacity=1, worker_nice=19)
    captured: vernier.instance.QueueFullError | None = None
    try:
        # Matching this batch takes about a hundred milliseconds; each
        # `b"[]"` below takes microseconds. One of them fills the
        # capacity-1 queue and the next finds it full.
        ev.submit(heavy)
        for _ in range(50):
            try:
                ev.submit(b"[]", timeout=0.0)
            except vernier.instance.QueueFullError as e:
                captured = e
                break
    finally:
        ev.finalize()

    assert captured is not None, "expected QueueFullError under saturation"
    # Inspect the structured attrs outside the `except` block so ruff's
    # PT017 (no-asserts-in-except) stays happy and the failure message
    # is plain.
    assert captured.queue_capacity == 1, (
        f"expected queue_capacity=1 on QueueFullError, got {captured.queue_capacity}"
    )
    assert captured.timeout == 0.0, (
        f"expected timeout=0.0 on QueueFullError, got {captured.timeout}"
    )
