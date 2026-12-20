# Case Study: `imc2023_theather_imc2024_church` Cluster 0 (`rule != oracle`)

Across all 75 recovered clusters in E09 (`benchmarks/routing_study/e09_routing_study.json`), the default routing rule (`ba_reg_ratio >= 0.40` and `ba_best_model_pts >= 200`) agrees with the exhaustive/greedy oracle on **74/75 clusters (98.7%)**. The sole disagreement is **cluster 0 (`church`)** in `imc2023_theather_imc2024_church` (`size=50`, `gt_purity=1.0`, `ba_reg_ratio=0.94`, `ba_any_reg_ratio=0.98`, `ba_best_model_pts=7412`, `ba_n_models=3`, `da3_mean_conf=2.7779`, `rule_choice=ba`, `oracle_choice=da3`, regret **4.8496**).

Reproduce with: `python scripts/case_study_church.py` (reads `e09_routing_study.json` only, no COLMAP/DA3 rerun).

## 1. Whole-Dataset IMC25 Scores (Holding Cluster 1 Fixed to BA)

| Assignment (`cluster 0`, `cluster 1`) | Variant | IMC25 | mAA | Clusterness | `F1(mAA, C)` check |
|---|---|---:|---:|---:|---:|
| (`BA`, `BA`) | `V5_router` / `V4b` / `V2_clean_ba` | 53.0184 | 36.07 | 100.00 | 53.0168 |
| (`DA3`, `BA`) | `V6_oracle` | 57.8680 | 40.71 | 100.00 | 57.8637 |
| (`DA3`, `DA3`) | `V4_always_fm` | 44.0111 | 28.21 | 100.00 | 44.0059 |
| Reference: unpruned BA | `V1_unpruned_ba` | 54.9223 | 37.86 | 100.00 | 54.9253 |

**Delta (`cluster 0`: DA3 − BA, with `cluster 1` = BA):**
- `Δ IMC25 = +4.8496` (`53.0184 → 57.8680`)
- `Δ mAA = +4.64` (`36.07 → 40.71`)
- `Δ clusterness = 0.00` (`100.00 → 100.00`)

*(Minor 0.002–0.006 difference between `IMC25` and `F1_check` is solely rounding of `maa` to 2 decimals in the logged regex output.)*

## 2. Exact Additivity Decomposition of Official IMC25 Metric

In `metric.py` (lines 346–394, 653), each ground-truth scene greedily matches one predicted cluster, and:

- `mAA = (num_church + num_theater) / [lt * (n_church + n_theater - |G| * to_dec)]`
- `score = 2 * mAA * clusterness / (mAA + clusterness)`

Here `n_church = 50`, `n_theater = 26`, `|G| = 2`, `lt = 6 - 2 = 4`, `to_dec = 3`, giving exact integer denominators: `den_church = 4 × 47 = 188`, `den_theater = 4 × 23 = 92`, `den_total = 280`.

Evaluating the cached `clean_ba` and `unpruned_ba` COLMAP models directly with `metric.py` confirms exact additivity:

| Pipeline | `church` hits (`/188`) | `theater` hits (`/92`) | Total (`/280`) | Dataset mAA |
|---|---:|---:|---:|---:|
| `V2_clean_ba` / `V5_router` | 66 (35.11%) | 35 (38.04%) | 101 | 36.07% |
| `V1_unpruned_ba` | 66 (35.11%) | 40 (43.48%) | 106 | 37.86% |
| `V6_oracle` (`c0=DA3, c1=BA`) | **79 (42.02%)** | 35 (38.04%) | 114 | 40.71% |
| `V4_always_fm` (`c0=DA3, c1=DA3`) | 79 (42.02%) | **0 (0.00%)** | 79 | 28.21% |

Switching `cluster 0` (`church`) from BA to DA3 adds **+13 threshold-camera hits (+6.91% per-scene mAA, +4.64% dataset mAA, +4.8496 IMC25)**; switching `cluster 1` (`kyiv-puppet-theater`) from BA to DA3 drops **−35 hits (−38.04% per-scene mAA, −12.50% dataset mAA)**.

Although `clean_ba` produced 3 overlapping sub-models for `church` (`model 0`: 47 views / 7,412 pts; `model 1`: 21 views / 4,546 pts; `model 2`: 21 views / 4,539 pts; losing `church_00041` and `church_00047` relative to `model 0`), `unpruned_ba` kept 49/50 views in a single model and still scored the exact same `66/188` hits (35.11%).

## 3. Verdict

**`oracle_choice = "da3"` on `church` cluster 0 is NOT caused by IMC25 metric non-additivity or cross-cluster coupling.** Because both clusters are 100% pure (`gt_purity = 1.0`, 1-to-1 matched) and `clusterness` stays identically `100.00%` across all assignments, `mAA` decomposes strictly additively across the two scenes and `F1(mAA, 1) = 2·mAA / (1 + mAA)` is strictly monotone in `mAA`. DA3 genuinely beats both Clean BA and unpruned BA on `church` (`79/188` vs `66/188`), while completely failing on `kyiv-puppet-theater` (`0/92` vs `35/92`) — a pose-accuracy inversion that neither `ba_reg_ratio` (0.94 vs 0.96) nor `ba_best_model_pts` (7,412 vs 2,448) can distinguish.
