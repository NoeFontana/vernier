# ADR-0071: Key rf-detr predictions on the release that generated them, not the installed pin

- **Status:** proposed
- **Date:** 2026-12-22
- **Deciders:** @NoeFontana
- **Consulted:** —
- **Informed:** all contributors

## Context and problem statement

[ADR-0017](0017-local-bench-harness.md) §"Reference-model predictions"
names the rf-detr workloads `coco_val2017_rfdetr_*_v<rfdetr-pin>` so that
snapshots cannot silently mix model versions. `RFDETR_VERSION` carried
that value into both the workload ids and the cache filenames, on the
assumption that it equals the `rfdetr` pin of the `real-models` extra.

The assumption no longer holds. The extra pins `rfdetr==1.13.0`, while
the published, SHA-pinned blobs (`tools/dev/bench-data.json`) were
generated with `1.6.5.post0`. The label on those blobs is correct. The
hazard is a cache miss: inference would run with the installed release
and write its output under the older release's name.

## Decision drivers

- A cache filename or workload id must not misstate what produced the
  bytes.
- Published blobs, committed benchmark reports and workload ids stay
  comparable.
- Routine dependency updates must not require hours of re-inference.

## Considered options

1. **`RFDETR_VERSION` follows the installed pin.** Every pin move renames
   the cache and the workloads.
2. **Pin the extra back to `1.6.5.post0`.**
3. **`RFDETR_VERSION` names the generating release**, and a miss under
   another release is refused.

## Decision outcome

Chosen option: **3**. `RFDETR_VERSION` is the release that generated the
published blobs. On a cache miss the harness compares it with the
installed `rfdetr` and raises before instantiating a model if they
differ. Regenerating means bumping the constant, publishing new blobs and
taking the new workload ids.

This amends one point of ADR-0017: `<rfdetr-pin>` in the rf-detr
workload ids reads as "the release that generated the predictions".

### Consequences

- **Positive:** the labels stay truthful whatever is installed, and
  dependency updates leave the benchmark series intact.
- **Negative:** with the pins apart, predictions cannot be regenerated
  from the default `real-models` environment; contributors without access
  to the published blobs cannot run the rf-detr cells.
- **Neutral:** a harness change to on-disk bytes is still tracked
  separately by the cache blob version.

## Links and references

- [ADR-0017](0017-local-bench-harness.md)
- [`docs/engineering/vendoring.md`](../engineering/vendoring.md)
