# ADR-0003: Content-Verifying Spec Gate, Active-Feature Contracts & Dual-Tier CI

- **Status**: Accepted (v3.8.1)
- **Date**: 2026-12-20

## Context

Earlier revisions computed a `sha256` digest in `spec_gate.py` only for display, left `acceptance_gate` as free text, ran CI solely with `.[web]` (never executing core ML modules), and silently accepted all-zero placeholder vectors for unpersisted edge-pruner features.

## Decision

1. **Content-verifying Spec Gate (`spatial_imc/governance/spec_gate.py`)**:
   - Optionally enforce exact `artifact_sha256` prefix pinning (detects silent file tampering).
   - Cross-check `metric_sources` using RFC-6901 JSON pointers against source benchmark JSONs.
   - Evaluate structured `acceptance_gate` rules (`{"metric": ..., "op": ..., "value": ...}`) and fail CI when `decision == "accepted"` violates any rule.
   - Distinguish `schema-valid` from `content_verified` explicitly in JSON reports.
2. **Fail-fast active-feature contract (`edge_pruner.py`)**:
   - Inside `predict_proba(..., strict_active_features=True)`, reject multi-row batches where any non-zero-weight feature whose training mean is far from zero is identically `0.0`.
3. **Dual-tier CI & explicit import contract**:
   - Keep heavy optional dependencies (`torch`, `timm`, `pycolmap`, `redis`, `boto3`) lazily imported, locked by `tests/test_import_contract.py`.
   - Run a `test-full-cpu-core` CI job installing CPU `torch` + `.[all]`, executing `tests/test_3dgs_renderer_autograd.py` (including `torch.autograd.gradcheck`), `scripts/run_smoke.py`, and `docker compose --profile distributed config`.

## Consequences

- **Positive**: Eliminates accidental drift between code, benchmarks, and spec ledgers; guarantees CI actually exercises core geometry, renderer autograd, and distributed queue logic on every push.
- **Trade-off**: Slightly longer CI runtime for the `full-cpu` job (~60–90s) in exchange for real end-to-end verification.
