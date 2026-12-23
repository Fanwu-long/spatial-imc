# Spatial-IMC `v4.3.0`

Round 6 review response addressing **P0-A (GT-free rotational fold detection & repair ablation)**, **P1 (GLUEMAP novelty repositioning)**, and **P2 (engineering closure & report figure restoration)** — plus `P0-B` single-factor 3DGS protocol-control runner staged pending GPU availability.

## Highlights

- **P0-A — 100% GT-free rotational fold detector (`E19`, `scripts/detect_pose_fold.py`, `benchmarks/routing_study/fold_audit.json`)**:
  - Combines `Zach CVPR 2010` `L<=4` loop constraints, `Xiao CVPR 2012` BA-vs-E consistency, and error-weighted normalized cut.
  - Across all 13 IMC25 `clean_ba models/0` reconstructions: **`amy_gardens` `19/19 TP, 0 FP`**, **`church` `20/20 TP, 3 FP`** (**`100.0%` recall (`39/39`), `0/11` dataset-level false positives**).
  - Unit-tested (`tests/test_detect_pose_fold.py`, strictly GT-free static check + synthetic folded/clean graphs).
- **P0-A — Fold repair ablation (`scripts/repair_fold.py`, `benchmarks/routing_study/fold_repair.json`)**:
  - **`amy_gardens`** (`baseline m0: med=178.23°, n_bad=19`): **`split` PASS (`0/0`)** and **`blacklist K=1` PASS (`m0: n=32, med=0.70°, <5°=100.0%, n_bad=0`)**.
  - **`church`** (`baseline m0: med=18.47°, n_bad=20`): `split` gives `half_g n_bad=0` (`24` views) / `half_b n_bad=3` (`23` views, 3 FP boundary frames > 2); direct cross-edge `blacklist (K=1..261)` stays at `n_bad=21` due to 2-hop transitive bridges through the 3 extra unregistered views in `database.db`. Overall `E19` ledger is therefore honestly recorded as **`decision: rejected`**.
  - `edge_feedforward` probed honestly: `pi3=False`, `vggt=False`, `da3=False` (in `venv-wn`), GPU occupied by an external job.
- **P1 — Novelty repositioning vs. `GLUEMAP` (`Pan/Schönberger/Pollefeys, arXiv:2605.26103, CVPR 2026`)**:
  - Updated Related Work & Contributions around the 3 defensible differences: (a) IMC25 multi-scene routing/clustering, (b) verifiable GT-free fold detector, (c) "when to trust BA" cost model.
- **P2 — Engineering closure & report restoration**:
  - Restored `fig_method.pdf` and `fig_3dgs_v2.pdf` into the report (`8` pages, `1.74 MB`, zero undefined refs/citations); cleaned dead `\GsplatVideoSec{12}` macro.
  - Added `table_fold_audit.tex` (13 rows with `GT bad`, `Pred`, and `Repaired`), `amy_gardens` `V5 = V6 = 10.35 < V2 = 15.67` limitation, `|z|=1.00` EXIF 90° in-plane roll diagnosis, permanent non-reproducibility notice for legacy `e08_3dgs_closure`, and explicit statement that CPU/web-only CI does **not** cover GPU 3DGS.
- **P0-B — Staged (pending GPU availability)**:
  - Added `scripts/run_e19_protocol_control.py` for single-factor `fountain` protocol control (`20k / SH-2 / warmup 700` vs. isolated flips). External process currently occupies ~9.7 GB / 12 GB VRAM on RTX 5070 Ti.

## Verification

- Web-only CI (`D:\tmp\venv-web-ci\Scripts\python.exe scripts\run_ci.py`): **exit `0`**, `Ran 105 tests (skipped=16)` / `108` total test functions, **`19/19` Spec Gate PASS**, **`[AUDIT_CLAIMS] OK`**, README links OK.
- `scripts/run_smoke.py`: **exit `0`** (`ok: true`).
- `ruff check --select E9,F`: **exit `0`** (`All checks passed!`).
- `E09_SHA16`: **`1dfe4e99f7e3e24b`** (unchanged).
