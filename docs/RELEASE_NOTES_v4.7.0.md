# Spatial-IMC `v4.7.0` — Complete Audit Closure, Full-Stack Fold Guard & Pre-Registered Repair Ablations (E24b / E25 / E26)

## Highlights
- **Pre-Registered External Validation & Content-Verified Ledgers (`29/29` Spec Gate PASS)**:
  - Paired immutable pre-registrations `E24.json` (`73592b5`), `E25_fold_bridge_unification.json` (`b23825f`), and `E26_selective_fold_blacklist.json` (`59bedab`) with content-verifying result ledgers `E24b`, `E25b`, and `E26b` (SHA-256 prefix + JSON-pointer verified in CI).
  - **E24** (5 never-used collections, 464 images, 11 baselines, `rejected`): `0/5` fold FP, `0/5` collapse FP, `V2/FG/Collapse 76.33` vs `V1 Unpruned BA 79.06` (`-2.72`), while match-graph partitioning unlocks `Pi3` from `26.41 → 81.16` (`+54.75`, `5/0`).
  - **E25 `Fold-Bridge`** (targeted `Pi3` Sim(3) re-unification across all 21 collections, `rejected`): discovered that `Pi3` itself folds by `176.73°` p90 on symmetric ETH3D `relief` (`60%` center inliers) and `25.81°` median on `amy_gardens`; frozen GT-free joint rigidity gate safely rejected both merges (`0` harmful merges).
  - **E26 Selective `<90°` Blacklisting** (preserving opposing `≥90°` bridges across all 21 collections, `rejected`): underperformed `K=all` on both `church` (`60.35` vs `61.73`, reproducing legacy E22's exact `60.3491` and resolving the E22/E23 gap) and ETH3D `relief` (`61.68` vs `63.28`), confirming `K=all` as the strongest single-stage deletion policy.
- **Architecture & Productization**:
  - Single source of truth for fold diagnostics (`spatial_imc/diagnostics/fold.py`, deduplicated `detect_fold_runner.py`).
  - Exposed `fold_guard: bool = Form(False)` on FastAPI `POST /api/reconstruct` and refreshed Studio UI (`v4.7`, removing stale `v3.7` / `CGRSB` default labels).
  - Centralized `pydantic-settings` configuration (`spatial_imc/config.py`, zero drive letters), modular `web/{auth,jobs,routes}` & `foundation/{partition,route,fuse}`, thin `scripts/*.py` wrappers (`≤136` lines), wheel `web/static/*` packaging, and `CITATION.cff`.
- **8-Page CVPR-Style Technical Report, Visual System & CI**:
  - Single-claim 8-page PDF (`docs/report/spatial_imc_report.pdf`), real-data Hero (`docs/assets/hero_pipeline.png`), 300-dpi Delta dot plot, synced `docs/index.html` & `.zenodo.json`, `134` test functions, and 15-rule `ruff` CI enforcement.
