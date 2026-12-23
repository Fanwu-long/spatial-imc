# Spatial-IMC `v4.3.1`

Closes **both `P0-A` hard gates** (`E19` upgraded from `decision: rejected` → **`decision: accepted`**), proves the 2-hop bridge mechanism on `church`, and adds publication-grade visualization + `CLAIM_EVIDENCE_MATRIX.md` coverage.

## Highlights

- **Pure normalized-cut fold detector (`refine_on_ang=False`) passes BOTH `P0-A` hard gates (`E19: accepted`)**:
  - `amy_gardens` (`42` views, GT `19` folded): **`19/19 TP, 0 FP, FN=0`**; `split` **`0/0`**, `blacklist K=1` **`0`** (`<5°=100.0%`).
  - `church` (`47` views, GT `20` folded): **`20/20 TP, 2 FP, FN=0`** (`FP: church_00026, church_00053`, down from `3`); `split` (`25/22`) yields **`half_g` `med=0.635°, <5°=100.0%, n_bad=0`** (13.5× error reduction from `8.616°`) and **`half_b` `n_bad=2 ≤ 2`** (**PASS**).
  - `0/11` dataset-level false positives (`100.0%` recall `39/39` across both folded collections).
- **2-hop bridge mechanism proven on `church`**:
  - Unregistered views `church_00041` (`9↔7`), `church_00046` (`11↔10`), and `church_00047` (`5↔1`) in `database.db` explain why direct cross-edge blacklisting (`K=1..261`) stayed at `n_bad=21`.
  - Removing those 3 views + cross-cut edges collapses largest-model blacklist **`n_bad: 21 → 0`** (`model 1`: `24` views, `med=0.689°`, `<5°=100.0%`, `n_bad=0`; `model 0`: `23` views, `n_bad=3`; `model 2`: `8` views, `n_bad=0`).
- **Visualization & claim–evidence coverage**:
  - Added 2-panel `docs/report/figures/fig_fold_audit.{pdf,png}` embedded in both the 8-page technical report (`1.78 MB`) and `docs/index.html` (`#folds`).
  - Updated `docs/index.html` with `19/19` Spec Gate, `GLUEMAP`, `amy_gardens` `V5 < V2`, EXIF `90°`, `e08_3dgs_closure` non-reproducible notice, and explicit statement that CI does not cover GPU 3DGS.
  - Added 8 `E19` JSON-pointer assertions to `docs/CLAIM_EVIDENCE_MATRIX.md` (verified automatically in CI).
