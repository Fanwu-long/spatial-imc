# Spatial-IMC v4.8.0 — GLOMAP Partition Fix (E28), Sub-Model Audit (E27), Verified Literature & Clean Core Wheel

## Highlights

1. **E28 — Fixed GLOMAP 1.2.0 Partitioned Crash & E24 Threshold Sensitivity (`accepted`, commit `820ec3c`)**
   - Diagnosed and fixed the COLMAP 3.12+ SQLite rig/camera-ID crash (`Check failed: existing_rig.RefSensorId() == rig.RefSensorId()`, exit `0xC0000409`) in `_extract_cluster_sqlite_db` by rebuilding contiguous `1..N` camera and image IDs in ascending order.
   - Across all 5 pre-registered E24 external collections (`464` images), fixed partitioned GLOMAP 1.2.0 jumps from buggy `9.86` to **`76.28`** (`+48.06` over unpartitioned GLOMAP `28.22`, `5/0/0`, `0` failed clusters), confirming that match-graph partitioning consistently unlocks every multi-view backend externally (`Pi3`: `26.41 → 81.16`, `GLOMAP 1.2.0`: `28.22 → 76.28`, `DA3` on ETH3D: `24.86 → 55.19`).
   - Re-scoring E24 under official-style fixed translation thresholds (`0.025..1.0`) changes macro scores by `< 0.10` points (`V0 -0.07`, `V1 +0.09`, `V2 0.00`, `GLOMAP +0.02`), proving rankings are insensitive to threshold scale.

2. **E27 — Sub-Model Assignment Falsification Audit Across Mainstream Pipelines (`accepted`, commit `296ce77`)**
   - Audited upstream COLMAP `multiple_models=true` + `max_model_overlap=20` (`incremental_pipeline.h#L33-L47`, `.cc#L706-L710`), `hloc/reconstruction.py#L117-L139`, and IMC25 Kaggle baseline overwrite loop on identical cached `amy_gardens` and `church` models.
   - Both `hloc` single-largest (`15.67 / 32.04`, mean `23.86`) and COLMAP creation-order first-registered (`15.67 / 53.02`, mean `34.35`) assign `20/20` overlapping cameras to folded `model 0`; IMC25 last-overwrite rescues `amy_gardens` (`19.89`) but degrades `church` (`53.02 → 47.41`, mean `33.65`).

3. **Scholarly Calibration & Verified Classic Citations**
   - Scoped the claim to *"a recurring failure mode in multi-scene IMC-style pipelines"* with explicit fold denominators (`3/21`: IMC25 `2/13` in-sample, ETH3D `1/3`, E24 `0/5`) and exact Clopper–Pearson 95% CIs (`recall 3/3 [29.2%, 100.0%]`, `FPR 0/18 [0.0%, 18.5%]`).
   - Fixed `\bibitem{jiang2012}` (**N. Jiang, P. Tan, L.-F. Cheong**, CVPR 2012), added verified citations for **Roberts et al. (CVPR 2011)**, **Wilson & Snavely (ICCV 2013)**, **Heinly et al. (ECCV 2014)**, **Yan et al. (CVPR 2017)**, and **GLUEMAP (CVPR 2026)**, and added a Related Work comparison table (`Table 1`).
   - De-bolded in-sample IMC25 numbers in README and relegated rejected E23 collapse macro (`61.16`) strictly to Appendix A / `docs/RESULTS.md`.

4. **Engineering & Wheel Packaging Cleanup**
   - Decoupled `research/studies/` and `research/reporting/` out of the installable `spatial_imc` wheel (`pyproject.toml` ships core library + `web/static/*` only).
   - Split `spatial_imc/diagnostics/fold.py` (`1,256` L) into modular `_fold/{constants,loops,ncut,repair,bridge,collapse}.py` (`≤ 400` L each) behind a `74`-line `fold.py` facade with wall-clock timing.
   - Added `--prune-mode {monotone,off}` CLI/orchestrator option for clean OOD captures, `SceneMethodMetrics` invariant validation, `scripts/run_ci.py` dependency preflight, and removed the last dataset-name branch (`if ds == "ETs"`).
   - Verified: **138 test functions**, **33/33 Spec Gate PASS**, `audit_claims.py` OK, 15-rule `ruff` 0 warnings, strictly **8-page PDF**, and clean `sdist` + `wheel` build.
