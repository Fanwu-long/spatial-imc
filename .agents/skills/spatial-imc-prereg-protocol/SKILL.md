---
name: spatial-imc-prereg-protocol
description: >-
  Enforces Spatial-IMC's immutable pre-registered experiment workflow: freeze hypotheses,
  hyperparameters, and falsifiable acceptance gates in experiments/E*.json BEFORE running
  evaluation, publish a GitHub pre-release timestamp, execute single-threaded deterministic
  benchmarks, pin content-verifying result ledgers with SHA-256 prefixes and JSON pointers,
  and validate web-only + full CI. Use whenever designing or running any new benchmark study
  (E29+).
---

# Spatial-IMC Pre-Registered Experiment Protocol

## Non-Negotiable Invariants

1. **Freeze First, Timestamp Externally**:
   - Create `experiments/E<N>.json` with `status: "frozen"`, `decision: "pending"`, explicit `frozen_parameters`, `invariants`, and falsifiable `acceptance_gate` predicates.
   - Commit `experiments/E<N>.json` in a **standalone git commit** BEFORE writing or running the benchmark script.
   - Tag and publish an immutable GitHub Pre-Release (`git tag -a e<n>-prereg -m "..." && git push origin e<n>-prereg && gh release create e<n>-prereg --prerelease ...`) as a third-party timestamp.
   - **NEVER edit `experiments/E<N>.json` after execution begins.**
2. **Read-Only Historical Benchmarks**:
   - Never overwrite existing `benchmarks/routing_study/*.json` files (`e09_routing_study.json` SHA-16 `1dfe4e99f7e3e24b`, `e24_external_validation.json` SHA-16 `91ae1b903504bd04`). Always write new results to a new JSON file.
3. **Zero Ground-Truth Leakage & Determinism**:
   - All inference-time routing, pruning, fold detection, and OOD checks must be strictly GT-free.
   - All COLMAP incremental BA runs must use `num_threads=1` and fixed `seed=42`.
   - Any threshold tuning must use strict leave-one-dataset-out (LODO) on IMC25 train and zero-shot transfer on ETH3D / E24 / external suites.
4. **GPU Memory Safety (Windows WDDM)**:
   - Call `torch.cuda.set_per_process_memory_fraction(0.92)` on 12 GB laptops to prevent silent WDDM shared-RAM thrashing.
   - Never hold two large foundation-model weights simultaneously on GPU; unload and call `torch.cuda.empty_cache()` between backends.
5. **Truthful Paired Result Ledger**:
   - Create `experiments/E<N>b_<name>_results.json` with `status: "completed"`, `decision: "accepted"` iff **100%** of `acceptance_gate` rules pass else `"rejected"`.
   - Include `metric_sources` (JSON pointers) and `artifact_sha256` (16-hex prefix) for all outputs.

## Mandatory Post-Experiment Verification

```powershell
# 1. Confirm immutable pre-reg & historical JSONs are untouched
git diff <prereg-commit> -- experiments/E<N>.json benchmarks/routing_study/e09_routing_study.json benchmarks/routing_study/e24_external_validation.json

# 2. Update CLAIM_EVIDENCE_MATRIX.md, report tables/macros, README/README_zh, REPRODUCIBILITY.md, docs/index.html
python scripts/make_report_figures.py
python scripts/build_project_page.py

# 3. Pass BOTH web-only CI and full-env CI + smoke + ruff
D:\tmp\venv-web-ci\Scripts\python.exe scripts/run_ci.py
D:\venv-wn\Scripts\python.exe scripts/run_ci.py
D:\venv-wn\Scripts\python.exe scripts/run_smoke.py
D:\venv-wn\Scripts\ruff.exe check spatial_imc research scripts tests
```
