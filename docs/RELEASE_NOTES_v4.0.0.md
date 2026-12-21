# Spatial-IMC `v4.0.0` Release Notes

**Release Date**: 2026-12-21  
**Tag**: `v4.0.0`  
**Core Positioning**: A reproducible measurement & negative-results study, dual-candidate evaluation protocol, and LODO-verified Sim(3) cluster re-merging engine (`E15`) for unordered multi-scene 3D reconstruction.

---

## Headline Verified Findings (All Pointers Audited in `docs/CLAIM_EVIDENCE_MATRIX.md`)

| Finding | Result | Evidence |
|---|---|---|
| **Strongest deployable baseline (`E09`)** | **Clean BA `59.41`** vs. unpruned ALIKED+LG `57.94`, SIFT `51.55`, naive DA3 `4.78`, partitioned DA3 `23.06` | `e09_routing_study.json` |
| **Per-cluster routing (`E09`, honest negative)** | Router **`58.47`** vs. Clean BA `59.41` (**95% CI `[-3.50, +1.48]`**); Router-LODO **`57.70`**; acts as collapse fallback (`stairs`: `1.10 → 10.89`) | `e09_routing_study.json` |
| **Ex-post routing ceilings (`E12`, `E13`)** | 2-backend `max(V2, V6)` = **`60.53`** (`+1.12`); 3-backend w/ GLOMAP 1.2.0 = **`60.75`**; LODO dataset gate = `59.41` | `e12_joint_candidate.json`, `e13_three_backend_and_wins.json` |
| **Verified Sim(3) re-merging (`E15`, method win)** | All 13 LODO folds pick `(τ=0.65, m=80)`: `V4b 57.71 →` **`58.83`** (**`+1.12 [0.00, +2.46]`**, **`9/9` true / `0` false merges**, all same-BA-model fragments); 5-set rescued Clean BA **`+0.81`** vs. `V2` | `e15_cluster_merge.json` |
| **Cross-paradigm partition wins (`E13`)** | Partition unlocks DA3 **`+18.29 [+11.11, +25.20]`** (`13/0`), chunking+Sim(3) eliminates OOMs **`+10.98`** (`10/1`), partition unlocks GLOMAP 1.2.0 **`+15.30 [+4.59, +26.16]`** (`44.18`, `church 60.70`) | `e13_three_backend_and_wins.json` |
| **`DA3-LARGE` 5-set evaluation (`E10` ext.)** | Unanimous 5/5 win over `DA3-BASE`: `V4` **`36.88`** vs. `24.13` (**`+12.75`**); `church 61.39`, `stairs 15.89`; `V5` Router **`52.47`** (`+1.00`), `V6` Oracle **`56.92`** | `e10_external_baselines.json` |
| **Non-IMC25 external validity (`E14`)** | 79-image EXIF-stripped ETH3D dump (`pipes`/`office`/`meadow` + 24 outliers): **`3/3` clusters**, purity **`0.8947`**, `0.0%` fragmentation, `18/24` outliers rejected, `100.05s`, 0 crashes | `e14_external_validity.json` |
| **Edge-threshold ablation (`E13`)** | Deterministic single-thread BA at `τ=0.30` recovers **`+5.15`** mean across 3 over-pruned sets while costing only `-0.79` on `fbk_vineyard` (`54.12`) | `e13_three_backend_and_wins.json` |
| **Monotone GBDT pruner check (`E11`, rejected)** | 14-D monotone GBDT pooled ROC-AUC `0.9364 [0.9296, 0.9425]` vs. shipped 5-D logreg `0.9447 [0.9405, 0.9490]`; shipped model retained | `monotone_gbdt_vs_logreg.json` |
| **3DGS v2 equal-budget pilot (`E08b`)** | `20,000` iters, `10` shared views, equal `init_gaussians` (`100k/100k`, `80k/80k`, `80k/80k`), `lpips_alex`: `10.63 → 12.48 dB` (**`+1.85 dB`**), LPIPS `0.7386 → 0.6284`, `2/3` positive; absolute PSNR ≤`13.91 dB` (qualitative pilot only) | `e08b_gsplat_showcase.json` |

## Reproducibility & Verification Guarantees

- **16/16 Spec Gate PASS** (`E01`–`E15`, SHA-256 + JSON-pointer verified)
- **Automated Claims Auditing**: `scripts/audit_claims.py` + `tests/test_claim_evidence_matrix.py` enforce zero drift across README, project page, LaTeX macros, and `docs/CLAIM_EVIDENCE_MATRIX.md`
- **Packaging**: clean `sdist` + `wheel` (`python -m build` + `twine check dist/*`)
- **6-page LaTeX Technical Report**: `docs/report/spatial_imc_report.pdf`
- **Academic Project Page**: https://fanwu-long.github.io/spatial-imc/

## Known Honest Boundaries

- `VGGT` (`5.03 GB`) and `MASt3R-SfM` (`2.75 GB`) remain `skipped` locally (packages not installed, weights not downloaded).
- `E15` LODO merges (`9/9` true) all resided inside the same COLMAP BA sub-model (`cross_ba_model_merged = 0`).
- `E08b v2` 3DGS is strictly a qualitative pilot (sparse tourist views, ≤`13.91 dB` absolute PSNR).
- `docker-compose.yml` is verified statically if Docker Engine is absent on the build host.
