## Summary

<!-- Describe what this change does and why. -->

## Checklist

- [ ] `just lint && just test && just audit` passes locally
- [ ] `just build-docs` and `just lint-docs` pass if docs or Python API changed
- [ ] If changing public API, parity disposition, or build/release rules, an ADR under `docs/adr/` is included
- [ ] `python/vernier/_core.pyi` updated if FFI bindings changed (`tests/python/test_core_stub_conformance.py`)
