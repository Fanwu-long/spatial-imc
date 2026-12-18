# Spec-Driven Research & Engineering Workflow

This repository follows a **6-step Spec-Driven Development (SDD) workflow** designed to prevent data leakage, post-processing overfitting, and silent regressions:

1. **Proposal (`experiments/*.json`)**: Pre-register a falsifiable hypothesis, a **single isolated change**, explicit invariants, split definition, and a quantitative acceptance gate before training or submitting.
2. **Registry & Gate Check (`spatial-imc check-specs` / `spatial_imc/governance/spec_gate.py`)**: Validate machine-readable specs and verify all declared artifacts exist before promotion.
3. **Contract Tests First (`tests/`)**: Write unit and negative tests proving invalid inputs are rejected and the intervention behaves deterministically.
4. **Single Bounded Run**: Execute one controlled run per experiment ID; record exact hardware, seeds, and elapsed time.
5. **Un-Refitted Evaluation & Negative-Result Preservation**: Evaluate on strict grouped splits (scene/prompt-grouped); **never delete rejected experiments**—mark `"decision": "rejected"` with root-cause notes so failure modes become permanent engineering assets.
6. **Separated Release Gate**: Verify end-to-end packaging, offline mounts, and clean test status before pushing to GitHub or submitting to Kaggle.
