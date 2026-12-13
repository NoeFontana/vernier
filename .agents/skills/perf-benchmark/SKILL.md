---
name: perf-benchmark
description: Run Rust divan microbenchmarks and the isolated vernier-bench comparison harness cleanly and reproducibly.
---

# Performance Benchmark Skill

Guides benchmarking `vernier` using `just` recipes and the isolated
[`bench/`](../../../bench/) harness (ADR-0017).

## 1. Refreshing published numbers

For the canonical multi-workload / thread-scaling / release-mode procedure,
follow **[`docs/engineering/benchmarking/README.md` §"Refreshing the published numbers"](../../../docs/engineering/benchmarking/README.md#refreshing-the-published-numbers)**
verbatim — do not guess flags or copy subsets (use `--mode release`, not `dev`).

## 2. Standard harness workflows

```bash
just bench-sync                      # sync bench + per-impl venvs & rebuild vernier
just bench-run --impl vernier --workload smoke --iou bbox
just bench-threads-smoke             # validate threading plumbing
just bench-twin-check <REAL> <TWIN>  # ADR-0067 structural twin gate
just bench-test                      # harness unit tests
just ubench                          # Rust divan microbenchmarks (`cargo bench --workspace`)
```

## 3. Feature-gated allocation instrumentation

```bash
just bench-develop-histogram         # build bench env with `bench-histogram`
just bench-sync                      # ALWAYS restore stock build afterwards
```

- Always report host hardware (`lscpu`), `--mode`, and thread count alongside
  numbers; avoid running other heavy jobs while measuring.
