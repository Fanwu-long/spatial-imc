# Spatial-IMC v4.6.0 — Audit Remediation: Real GT-Free Collapse Trigger, Production Fold Guard & Honest OOD Reframing

Addresses every issue raised in the v4.5.0 external technical audit:

1. **Removed hardcoded `ds == "stairs"` from `E22`**:
   - Replaced with `spatial_imc.graph_ml.fold_guard.should_fallback_dataset_collapse(models_dir, n_images, min_reg_ratio=0.40)` (pure GT-free observable BA registration ratio: `stairs` = `0.333 < 0.40`, all other 12 sets `>= 0.598`).
2. **Promoted fold guard into the production library**:
   - New module [`spatial_imc/graph_ml/fold_guard.py`](spatial_imc/graph_ml/fold_guard.py) wired into `OrchestratorConfig(enable_fold_guard=True)` and `spatial-imc reconstruct --fold-guard`, with 4 synthetic 3D geometric unit tests in [`tests/test_fold_guard.py`](tests/test_fold_guard.py).
3. **Strict scientific honesty & statistical fixes**:
   - Replaced all inaccurate no-hyperparameter claims with explicit documentation of the 13 heuristic detector constants calibrated in-sample on IMC25 after E17 GT audit, and added pre-registered E23 (`spatial_imc/diagnostics/fold.py`, 13 IMC25 + 3 ETH3D, exact sign tests).
   - Added exact two-sided sign tests to E22 (`p = 0.50` for 2/0 fold guard, `p = 0.25` for 3/0 combined) and harmonized report bootstrap resamples (`5,000 -> 2,000`).
   - Made the **negative OOD macro result** (`V5 Router 70.46`, `V2 Clean BA 70.18` < `V0 SIFT 71.48` < `V1 Unpruned BA 74.96`) the lead headline of E21 across README, report Abstract, and project page.
   - Clarified 64-bit SHA-256 artifact prefixes and post-hoc Spec Gate artifact-integrity semantics; removed legacy non-reproducible E08b v2 from the README headline gains table.
4. **Real-data hero & chart clarity**:
   - Replaced AI hero banner with 100% real pipeline outputs (`docs/assets/fig_real_hero_v46.png`); explicitly labeled conceptual schematics as AI illustrations.
   - Rebuilt `fig_main_results.png` with bold emphasis on `V2 Clean BA` (actual best E09 base), distinct `OOM`/`MEM` markers, and clean x-axis labels.
   - Updated technical report Abstract (`v4.6.0`, 10-page PDF), `22/22` Spec Gate, `116` test functions, `audit_claims.py` OK.
