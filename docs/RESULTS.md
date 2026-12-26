# Spatial-IMC Detailed Benchmark Results (`v6.0.0`)

Every headline number in this document is audited against its JSON pointer in [`CLAIM_EVIDENCE_MATRIX.md`](CLAIM_EVIDENCE_MATRIX.md) (`tests/test_claim_evidence_matrix.py` + `scripts/audit_claims.py`). Spec Gate (`47/47` ledgers, `E01..E34b`) verifies 64-bit SHA-256 artifact prefixes and JSON-pointer provenance (`E23`–`E34` were committed in immutable pre-registration commits prior to execution, including GitHub Pre-Releases/tags `e28-prereg`, `e29-prereg`, `e30-prereg`, `e32-prereg`, `e33-prereg`, and `e34-prereg`, with paired content-verifying result ledgers `E24b`–`E34b`).

![Delta IMC25 relative to Clean BA across 13 IMC25 collections](report/figures/fig_main_results.png)

---

## 1. Summary of Measured Contrasts (`E13` / `E21` / `E23` / `E24` / `E29` / `E30` / `E31` / `E32` / `E33` / `E34`)

| Mechanism / Contrast | Score Shift | Δ Mean | Statistical Test (Exact Sign / 95% CI) | Win / Loss |
|---|---:|---:|---:|---:|
| **E34 Pre-Reg. 28-Set Pruning vs. V1 Unpruned BA (`e34-prereg`, `rejected` 2/6, `1.18 ms` CPU)** | `V1 69.25` · `Edge 69.10` · `Rule 69.33` · `E31 70.92` · `V2 68.05` | **`-0.15`** (Edge vs V1) | Edge vs V1 `p=0.607` (`6/9/13`); Edge vs E31 `-1.83` (`p=0.143`); **V2 harms V1** (`-1.21`, `p=0.015`); **zero-ML Rule-Only `69.33`** (`+0.08`, `p=1.000`, `stpeters +27.68`); Mixed-6: Edge `+4.85` vs V1 (`-3.15` vs E31) | `2/6` gates PASS |
| **E33 Pre-Reg. BA Co-Visibility-Gated Stage 1 (`e33-prereg`, `rejected` 3/5) + Blind 4-Scene ScanNet++ (168 imgs)** | `E32 1.21× → 1.55×` (`65.5%` edges, `589.1s/914.5s`) | `6/6` rec. | **`0/4` blind ScanNet++ FP**; E32 FP `3/4 → 2/4` (`Caterpillar` removed); E29 `v1` FP `4/10 → 3/10`; **strict `(10, None)` collapses E32 recall to `0/2`** (`25-set 3/4`) | `3/5` gates PASS |
| **E32 Strictly Blind TnT (`e32-prereg`, 3 sets / 6 scenes / 252 imgs, laser-aligned SfM poses from TnT official `COLMAP_SfM.log`, `rejected` 3/5)** | `V2 88.21 → Surg.@0.5 94.22` (`Naive@0.5 94.57`) | **`+6.01`** | `2/2` blind folds `n_bad=0` (`Church`, `Meeting Room`); `3/4` clean-orbit FP → **`1,967/2,358 (83.4%)` edges, `1.21×` GPU (`758.1 s vs. 914.5 s`)**, `0.00` drop | **`2/0`** (`1` tie) |
| **E32 Strictly Blind TnT: Partitioning across all 4 solvers (`3/3` gates PASS)** | `Pi3 39.81 → 94.16` | **`+54.36`** | `DA3 +67.97` · `VGGT +39.52` · `GLOMAP +37.74` (`31/36` OOD rej.) | **`3/0`** |
| **E31 Drop-Set Clique-Contamination Guard (`accepted` 5/5, `1.12 ms` CPU)** | `IMC25 LODO 59.41 → 61.68` | **`+2.27`** | Retrosp. Ext-12 **`+4.41`** (`72.36 → 76.77`, `p=0.002`, HW-GT `+6.70`); Blind TnT `-0.61` | **`15/1`** (All-25, `p=0.0005`) |
| **E29 Pure Hardware-GT: Partition unlocks VGGT-1B (12 external sets)** | `20.43 → 76.38` | **`+55.96`** | ETH3D `+41.83` · E24 `+70.28` · HW-GT `+48.64` | **`12/0`** |
| **E29 Pure Hardware-GT: Partition unlocks $\pi^3$ / DA3 / GLOMAP (4 sets, 0% COLMAP GT)** | `Pi3 36.35 → 74.66` | **`+38.31`** | `DA3 +43.20` · `GLOMAP +37.26` · `48/48` OOD rej. (Gate 3 OOD-z `0.00`, `rejected`) | **`4/0`** |
| **E30 Loop-Triggered Surgical DPP @ `τ=0.5` (3 observed folds, `accepted` 4/4)** | `church 53.02 → 86.18` | **`+13.26`** | `amy +4.21` · `relief +2.41` · `n_bad=0` (`τ=0.8`: `+6.40`, `church` `n_bad=19`) | **`3/0`** |
| **E30 IMC25 13-set Macro with Loop-Triggered Surgical DPP @ `τ=0.5`** | `59.41 → 62.28` | **`+2.87`** | `0/22` clean false triggers · `Clean4 77.5×` GPU speedup · `0.00` drop (`τ=0.8`: `60.70`) | **`2/0`** (`11` tied) |
| **E30 Blind VisymScenes (5 unseen symmetric sites, 250 imgs)** | `siteSTR0023` flagged | `4 → 0` neg | `0.87 s` CPU trigger; `16/17` (`94.1%`) GT pos kept; `N`-way sites (`10/26/28`) scope boundary | `1/1` bimodal |
| **E23 Pre-Reg. Fold Guard + BA-Stats Collapse (13 IMC25)** | `59.41 → 61.16` | **`+1.75`** | exact sign `p=0.25` (`FG` only: `60.40`, `p=0.50`) | **`3/0`** (`10` tied) |
| **E23 Same Pipeline Zero-Shot on 3 Unseen ETH3D (`rejected`)** | `70.18 → 69.90` | `-0.28` | exact sign `p=1.00` (`0/3` collapse FP; `relief -0.83`) | `0/1` (`2` tied) |
| **E23 Combined All-16 Collections (2,239 imgs)** | `61.43 → 62.80` | `+1.37` | exact sign `p=0.625` (pre-reg. `n_hurt==0` failed) | `3/1` (`12` tied) |
| **E24 Pre-Reg. External (5 sets, 464 imgs, `rejected`)** | `V1 79.06` vs `FG 76.33` | `-2.72` | exact sign `p=0.125` (`FG vs SIFT +16.56`, `p=0.0625`) | `0/4` (`1` tied) |
| **E24 Partition unlocks $\pi^3$ (5 never-used sets)** | `26.41 → 81.16` | **`+54.75`** | exact sign `p=0.0625` (`+10.24` vs `V4 DA3 70.92`) | **`5/0`** |
| **E21 Unseen ETH3D OOD: Partition unlocks DA3** (still `< BA`) | `24.86 → 55.19` | **`+30.33`** | `36/36 (100%)` OOD rejected | **`3/0`** |
| **Partition unlocks DA3, resource-matched** (`V4 − E10 chunked DA3`) | `15.76 → 23.06` | **`+7.31`** | **`[+2.00, +13.35]`** | **`9/3` (1 tie)** |
| **Same partition unlocks GLOMAP 1.2.0** (`E10`) | `28.88 → 44.18` | **`+15.30`** | **`[+4.59, +26.16]`** | **`7/5`** (`church`: `60.70`) |
| **Monotone 5-D pruner transfers zero-shot to GLOMAP** | `28.12 → 28.88` | `+0.76` | `[-1.60, +2.89]` | `9/2` |
| **Monotone 5-D pruner lifts COLMAP BA** (`V2 − V1`) | `57.94 → 59.41` | `+1.47` | `[-4.01, +8.03]` | `5/7` (`stpeters +27.68`, `fbk +20.32`) |
| **Edge-threshold ablation (`τ=0.30` vs. `0.45`, post-hoc, 4/13, in-sample)** | 3 over-pruned sets | **`+5.15`** mean | `fbk_vineyard`: `-0.79` (`54.12`) | `3/3` rescued |
| **3-backend oracle** `max(V2, GL_part, V6)` (`E13`) | `59.41 → 60.75` | `+1.34` | `[0.00, +3.28]` | `church→GL`, `stairs→DA3` |

> <sup>†</sup> End-to-end feasibility incl. 7 resource-failure zeros in `V3` (5 `OOM*` skipped + 2 host `MemoryError`): `V4 − V3` = **`+18.29`** (`[+11.11, +25.20]`, `13/0`); `E10 chunked − V3` = **`+10.98`** (`[+6.02, +15.89]`, `10/1`).

---

## 2. GT-Free Fold Detection & Repair (`E19` / `E23`)

![GT-free rotational fold detection schematic](report/figures/fig_fold_method.png)

- **Mechanism**: Combines exact $L=3$ and sampled $L=4$ rotation loop residuals, BA-vs-$E$ angular discrepancy, and error-weighted normalized spectral cuts (`spatial_imc/diagnostics/fold.py`, CLI `--fold-guard`; 13 internal constants calibrated in-sample on IMC25 train, 4 pre-registered BA-collapse constants; zero GT at inference).
- **Detection across 28 collections (`e29_model2_audit.json` + `e32_blind_tnt_symmetric.json`)**: Under V2 `models/0` scanning on the initial 25 sets, Stage 1 flagged 3/25 (`amy_gardens`, `church`, and unseen ETH3D `doppelganger_relief` at `179.99°`) with `0/22` false triggers. Full all-submodel (`n_reg>=10`) forensic auditing of E29 (`benchmarks/routing_study/e29_model2_audit.json`) verified one additional genuine bimodal fold on `e29_hwgt_tum_vicon_3lab` `v1/models/2` (`tum_fr2_pioneer_360`, `n=14`, inter-half rotation `173.94°`, `det=+1.0`, `45/45` cross-half pairs in `157.69°–178.89°` vs. intra-half max `18.09°`, `7.30°–7.96°` per-half rolling-shutter warp): Stage 1 detects it zero-shot (`64` edges, max loop `179.96°`, `Δ_ang=15.05°`, `5/5` exact view precision/recall), yielding **6/6 bimodal-fold recall** across all 28 sets while exposing **`4/10` unpruned E29 `v1` clean-orbit FPs** and **`3/4` blind TnT clean-orbit FPs** (`1,967/2,358 = 83.4%` edges scored, `1.21×` real blind GPU speedup `758.1 s vs. 914.5 s`, Surgical DPP@0.5 `94.22` vs. Naive DPP@0.5 `94.57`).
- **IMC25 (`E23`, 13 sets)**: Fold guard lifts Clean BA `59.41 → 60.40` (`+0.99`, `2/0/11`, `p=0.50`); adding the BA-statistics collapse trigger (`dataset_ba_reg_ratio < 0.40` OR `largest_model_sparse_pts < 200` OR `(ratio < 0.50 AND share < 0.15)`, firing solely on `stairs`: `reg=0.333`, `share=0.176`, `pts=436`) reaches **`61.16`** (`+1.75`, `3/0/10`, `p=0.25`).
- **ETH3D OOD (`E23`, 3 sets, `rejected`)**: `0/3` false collapse triggers; live `K=all` cross-cut deletion (`28` edges) shifts `doppelganger_relief` from `64.11 → 63.28` (`-0.83`; clusterness `64.21 → 77.78`, `mAA 64.00 → 53.33`), yielding ETH3D macro **`69.90`** (`-0.28`, `0/1/2`, `p=1.00`) and all-16 macro **`62.80`** (`+1.37`, `3/1/12`, `p=0.625`), failing E23's pre-registered `total_n_hurt == 0` gate.
- **Pre-Registered Repair Ablations (`E25` & `E26`, all 21 collections, both `rejected`)**:
  - **E25 `Fold-Bridge` (`Pi3` Sim(3) re-unification, commit `b23825f`)**: Invoked strictly on the 2 fragmented fold repairs (`amy_gardens`, ETH3D `relief`; 0-cost no-op on the other 19 sets). Even `Pi3` itself exhibited **`176.73°` p90** rotation error (`60%` center inliers) on symmetric ETH3D `relief` and `25.81°` median rotation error (`52%` center inliers) on `amy_gardens`; the frozen joint center+rotation rigidity gate (`<=15°`, `>=70%`) safely rejected both merges (`0` harmful merges; 21-set macro stays `65.55`).
  - **E26 Selective `<90°` cross-cut blacklisting (commit `59bedab`)**: Preserving fold-opposing (`>=90°`) cross-cut edges underperformed `K=all` on both `church` (`60.35` vs. `61.73`, `-1.38`, reproducing legacy E22's exact `60.3491` and resolving the E22/E23 gap) and ETH3D `relief` (`61.68` vs. `63.28`, `-1.60`; 21-set macro `65.41`), confirming `K=all` as the strongest single-stage deletion policy.

---

## 3. 13-Dataset Controlled Routing Study (`E09` · 1,945 Images · 75 Clusters)

Clean BA (`59.41`) is the strongest E09 base pipeline; per-cluster Router (`58.47`, paired 95% CI vs. Clean BA `[-3.50, +1.48]`, mean `-0.94`) acts as a collapse fallback whose entire `+0.75` gain over same-partition always-BA (`V4b`, `57.71`) comes from `stairs` (`1.10 → 10.89`). Given the E09 partition, the 2-backend ceiling is `60.53` (`E12`) and the 3-backend ceiling is `60.75` (`E13`).

| Dataset | `N` | `V0` SIFT | `V1` Unpruned BA | `V2` Clean BA | `V3` Naive DA3 | `V4` Partition+DA3 | `V5` Router | `V6` Oracle | Clusters (`k`) / Purity / Frag. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ETs` | 22 | **64.94** | 63.16 | 63.16 | 3.68 | 3.70 | 63.16 | 63.16 | `1 / 0.53 / 0/2` |
| `stairs` | 51 | 0.00 | 0.00 | 1.10 | 0.00 | **10.89** | **10.89** | 10.89 | `1 / 0.51 / 0/2` |
| `imc2023_haiper` | 54 | 58.30 | **61.12** | 57.74 | 7.84 | 25.70 | 57.74 | 57.74 | `2 / 0.72 / 0/3` |
| `theater + church` | 76 | 44.44 | **54.92** | 53.02 | 15.66 | 44.01 | 53.02 | 57.87 | `2 / 1.00 / 0/2` |
| `dioscuri + baalshamin` | 138 | 68.49 | **76.57** | 75.50 | 18.64 | 36.36 | 72.57 | 72.57 | `8 / 1.00 / 1/2` |
| `fbk_vineyard` | 163 | 0.64 | 34.59 | **54.91** | 11.54 | 14.69 | 54.57 | 54.57 | `2 / 0.56 / 1/3` |
| `sanmarco + grandplace` | 168 | 80.99 | 83.24 | **84.18** | `OOM*` | 19.50 | **84.18** | 84.18 | `3 / 1.00 / 1/2` |
| `amy_gardens` | 200 | 8.74 | **23.12** | 15.67 | 4.71 | 7.10 | 10.35 | 10.35 | `20 / 1.00 / 1/1` |
| `stpeters + stpauls` | 200 | 84.52 | 61.55 | **89.22** | `OOM*` | 32.94 | **89.22** | 89.22 | `2 / 1.00 / 0/2` |
| `imc2023_heritage` | 209 | **76.44** | 55.02 | 56.14 | 0.00 | 3.86 | 55.02 | 55.02 | `11 / 1.00 / 2/3` |
| `imc2024_lizard_pond` | 214 | 14.65 | **61.77** | 43.77 | `OOM*` | 22.90 | 31.48 | 31.48 | `17 / 1.00 / 2/2` |
| `brandenburg+` | 225 | 80.50 | **87.06** | 86.91 | `OOM*` | 36.52 | 86.91 | 86.91 | `3 / 1.00 / 0/3` |
| `sacrecoeur+` | 225 | 87.43 | **91.05** | 90.98 | `OOM*` | 41.61 | 90.98 | 90.98 | `3 / 1.00 / 0/3` |
| **Macro Mean (13)** | **1,945** | **51.55** | **57.94** | **59.41** | **4.78** | **23.06** | **58.47** | **58.84** | **`74/75 (98.7%)` agree** |

- <sup>*</sup>E09 `V3` = `4.78` (7 zeros = 5 `OOM*` skipped at `N > 128` + 2 host `MemoryError` on `stairs`/`heritage`; `6/13` ok mean `10.35`); E10 chunked DA3 = `15.76` (13/13 ok, 0 OOM); E10 pad-chunked DA3 = `21.05`; E10 GLOMAP 1.2.0 = `28.12` unpruned / `28.88` pruned 1-comp. / `44.18` E09-partitioned; E10 full-13 `DA3-LARGE` on E09 partition = `V4 34.24` (`+11.18 [+6.88, +15.86]`, `12/13` improved), `V5 Router 58.85` vs. Clean BA `59.41` (CI `[-3.41, +2.78]`).
- **Routing & LODO statistics**: Router (`58.47`) vs. Clean BA (`59.41`) paired 95% CI `[-3.50, +1.48]`; vs. Unpruned BA (`57.94`) `+0.53 [-6.67, +8.18]`; LODO out-of-sample Router `57.70`. Sole disagreement with Oracle (`58.84`, mean regret `0.37`): `church` cluster (`size=50`, `ratio=0.94`, `7,412` pts, `oracle=DA3`, regret `4.85`; see [`CASE_STUDY_church.md`](CASE_STUDY_church.md)).

---

## 4. Zero-Shot ETH3D OOD (`E21`) & Pre-Registered External Validation (`E24`)

### A. Unseen ETH3D DSLR Collections (`E21` · 10 Scenes · 294 Photos · Laser GT)

With zero retraining or retuning, **V5 Router (`70.46`) and V2 Clean BA (`70.18`) trail V0 COLMAP SIFT (`71.48`) and V1 Unpruned BA (`74.96`)** due to pruner over-pruning (`-4.78`) and learned-matcher aliasing on `courtyard`. Partitioning rejects `36/36 (100%)` OOD distractors, lifts DA3 `+30.33` (`24.86 → 55.19`), and `E19` catches the `179.99°` `relief/relief_2` fold zero-shot with `0` FP on clean models:

| Unseen ETH3D Collection | `N` | Purity | OOD Rej. | `V0` SIFT | `V1` Unpruned | `V2` Clean BA | `V3` Naive DA3 | `V4` Part+DA3 | `V5` Router | E19 Fold Audit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `eth3d_doppelganger_relief` | 96 | `68.7%` | `12 of 12` | **`71.26`** | `64.96` | `64.11` | `24.42` | `56.01` | `64.11` | **Caught 179.99° fold** |
| `eth3d_architecture_courtyard` | 99 | `73.6%` | `12 of 12` | **`92.04`** | `66.68` | `58.59` | `20.72` | `36.94` | `58.59` | `0` FP |
| `eth3d_indoor_outdoor_4scene` | 99 | `100.0%` | `12 of 12` | `51.14` | **`93.24`** | `87.85` | `29.45` | `72.61` | `88.68` | `0` FP |
| **Macro Mean (3 Unseen OOD Sets)** | **294** | **`80.7%`** | **`36/36`** | `71.48` | **`74.96`** | `70.18` | `24.86` | `55.19` (`+30.33`) | `70.46` | **1 real fold, 0 FP** |

### B. Pre-Registered External Validation (`E24` · 5 Never-Used Collections · 464 Photos · 11 Baselines · `rejected`)

Frozen in immutable commit `73592b5` ([`../experiments/E24.json`](../experiments/E24.json), zero post-commit edits) across Tanks & Temples, Deep Blending, Mip-NeRF 360, and unused ETH3D laser-GT (`60/60` OOD distractors rejected, `100%` purity, `0%` leakage, `0` EXIF bytes):

| Unseen Collection (`N`) | Purity / OOD Rej. | `V0` SIFT | `V1` Unpruned | `V2` Clean / FG | `V5` Router | `GLOMAP` (cl / pt) | `V4` Part+DA3 | **`Pi3` unpart → part** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `e24_tnt_vehicles_outdoor` (96) | `1.00 / 12 of 12` | `51.49` | `81.89` | `80.95` | `80.95` | `25.51 / 18.70` | `90.71` | `35.19 →` **`99.33`** |
| `e24_deepblending_mip360_indoor` (96) | `1.00 / 12 of 12` | `19.05` | `33.33` | `31.46` | `31.46` | `33.33 / 6.34` | `36.51` | `0.00* →` **`47.72`** |
| `e24_mip360_tabletop_interior` (96) | `1.00 / 12 of 12` | `96.01` | **`100.00`** | **`100.00`** | **`100.00`** | `33.33 / 0.00` | `96.19` | `36.66 → 99.33` |
| `e24_mip360_botanical_foliage` (92) | `1.00 / 12 of 12` | `62.20` | **`90.10`** | `82.25` | `71.39` | `25.00 / 24.27` | `66.67` | `29.96 → 71.70` |
| `e24_eth3d_unused_laser_gt` (84) | `1.00 / 12 of 12` | `70.10` | **`89.96`** | `87.00` | `87.00` | `23.92 / 0.00` | `64.52` | `30.25 → 87.75` |
| **5-Collection Macro (464 imgs)** | **`1.00 / 60/60`** | `59.77` | `79.06` | `76.33` | `74.16` | `28.22 / 9.86` | `70.92` | `26.41 →` **`81.16`** |

- <sup>*</sup>`Pi3_unpartitioned` hit 12 GB CUDA OOM on `e24_deepblending_mip360_indoor` (scored `0.00`; 4 non-OOM sets `33.02 → 89.53`).
- **Pre-registered verdict (`rejected`, 6/7 passed)**: `V5 Fold-Guarded + Collapse` (`76.33`, `0/5` fold FP, `0/5` collapse FP) exceeds `V0 SIFT` (`+16.56`, `5/0`, `p=0.0625`) and `GLOMAP`, and partitioning lifts $\pi^3$ by `+54.75` (`5/0`, `p=0.0625`), but trails `V1 Unpruned BA` (`79.06`, `-2.72`, `0/4/1`, `p=0.125`).
- **E28b GLOMAP 1.2.0 SQLite Fix & Threshold Sensitivity (`accepted`)**: Fixing the COLMAP 3.12+ SQLite rig-ID mismatch (`1..N` contiguous camera/image re-indexing in `_extract_cluster_sqlite_db`) lifts E24 partitioned GLOMAP 1.2.0 from buggy `9.86` to **`76.28`** (`e28_glomap_fix_and_e24_sensitivity.json`, `+48.06` vs. unpartitioned `28.22`, `0/20` failed clusters; standalone re-run `e24_glomap_fix.json`: **`76.41`**). Fixed-threshold re-scoring (`0.025..1.0`) shifts E24 macros by `< 0.10` points (`V1 +0.09`, `V2 0.00`).
- **E27 Sub-Model Selection Audit (`accepted`)**: On cached `amy_gardens` and `church` models, both `hloc` single-largest (`23.86` mean) and COLMAP creation-order (`34.35`) assign `20/20` overlaps to folded `model 0`; IMC25 Kaggle last-overwrite (`33.65`) rescues `amy_gardens` (`19.89`) but drops `church` (`53.02 → 47.41`).

### C. Pre-Registered Partition-First Backends, Router v2 & OOD-Safe Pruner (`E28` · All 21 Collections · 2,703 Photos · `rejected`)

Pre-registered in immutable commit `78343d3` and GitHub Pre-Release [`e28-prereg`](https://github.com/Fanwu-long/spatial-imc/releases/tag/e28-prereg) (`experiments/E28.json`, paired ledger `experiments/E28c_router_v2_results.json`) BEFORE running any evaluation. Unified `FeedForwardBackend` runs `DA3` (`DA3-BASE`), `Pi3` (Sim(3) sliding-window chunking `max_window_views=64, overlap=8`), and optional `VGGT` (cleanly skipped: `"vggt package not installed in current environment"`). Router v2 uses strictly GT-free per-cluster signals (`ba_reg_ratio`, `ba_median_reproj_px`, pairwise cross-backend rotation disagreement, `ba_fold_detected`, `cluster_size`) with thresholds selected strictly via 13-fold LODO on IMC25 (`13/13` folds unanimously pick policy `#36`: BA-primary `ba_min_reg_ratio=0.40`, `ba_max_reproj_px=1.20`) and evaluated zero-shot on ETH3D (3) and E24 (5):

| Benchmark Suite | `V1` Unpr. BA | `V2` Clean BA | `OOD-Safe` BA | `Pi3` Unpart. | `Pi3` Part. | `Pi3+BA` Ref. | `DA3` Part. | `Router v2` | `Δ Pi3` (Scene-Clustered 95% CI) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **IMC25 Train** (13 sets, 13-fold LODO) | `57.94` | `59.41` | `59.42` | `7.02` | `32.50` | `22.29` | `25.25` | **`59.98`** | `+25.47 [+16.96, +34.68]` |
| **ETH3D OOD** (3 sets, zero-shot) | **`74.96`** | `70.18` | `70.18` | `0.00*` | `61.02` | `54.08` | `56.40` | `68.03` | `+61.02 [+54.53, +72.07]` |
| **External E24** (5 sets, zero-shot) | `79.06` | `76.33` | `77.86` | `26.41` | **`89.42`** | `63.92` | `78.37` | `76.33` | `+63.01 [+60.02, +65.47]` |
| **All 21 Collections (2,703 imgs)** | **`65.40`** | `64.98` | `65.34` | `10.64` | `50.13` | `36.74` | `42.35` | `65.02` | **`+39.49 [+30.05, +49.41]`** |

- **Pre-registered verdict (`rejected`, 3/4 gates passed)**:
  1. `pi3_part_minus_unpart_all21_macro > 15.0` → **`+39.49` (`[+30.05, +49.41]`) — PASS**. On E24, clean-DB partitioned `Pi3` reaches **`89.42`** (surpassing E24's single-pass `81.16`, `V1 79.06`, and `V2 76.33`).
  2. `router_v2_e24_macro >= 79.06` → **`76.33` (`-2.72` vs V1; `-13.09 [-25.13, -2.33]` vs `Pi3_partitioned 89.42`) — FAIL**. Because BA beats `Pi3_partitioned` by `+26.91` on crowdsourced IMC25, IMC25-LODO freezes a BA-primary policy that never invokes `Pi3` on clean E24 clusters — demonstrating a genuine domain-regime split between phototourism (BA-dominant) and structured/object-centric captures (`Pi3`-dominant).
  3. `router_v2_imc25_lodo_macro >= 59.41` → **`59.98` (`+0.57 [-1.60, +2.89]` vs V2, `+2.28` vs Router v1 LODO `57.70`) — PASS**.
  4. `ood_safe_pruner_e24_macro > 76.33` → **`77.86` (`+1.53 [0.00, +4.58]` vs V2; `botanical_foliage 82.25 → 89.88`; All-21 `65.34` vs V1 `65.40`) — PASS**.
- **Naive `Pi3+BA-refine` negative finding**: Triangulating and refining from Pi3 poses with uncalibrated DB EXIF intrinsics degrades `Pi3_partitioned` across every suite (`50.13 → 36.74` All-21; `89.42 → 63.92` E24).

---

## 5. Additional Studies (`E11`, `E14`, `E15`, `E16`, `E18`, `E20`, Determinism)

- **Monotone Pruner Capacity (`E11`, `rejected`)**: On 13-fold LODO (`19,701` edges), shipped 5-D monotone logreg reaches pooled ROC-AUC `0.9447` (`[0.9405, 0.9490]`), macro-dataset `0.8713`, `neg≥30` `0.6073`. 14-D monotone `HistGradientBoostingClassifier` (`E11`) scores `0.9364` (`[0.9296, 0.9425]`), so the shipped 5-D model is retained.
- **External Sanity Check (`E14`, non-IMC25 ETH3D, `n=79`)**: Unmodified `routed_hybrid` (`100.05s`, 0 crashes) recovers `3/3` clusters, weighted purity `0.8947`, `0.0%` fragmentation, `18/24` distractors rejected (6 leaked distractors were same-scene degraded variants, non-OOD).
- **Sim(3) Cluster Re-Merging (`E15` / `E16`)**: `E15` LODO (`τ=0.65, m=80` across 13/13 folds) lifts partitioned BA `57.71 → 58.83` (`+1.12`, `[0.00, +2.46]`, `9/9` true merges, `0` false merges; 5-set rescued BA mean `+0.81`, driven by `amy_gardens +4.21`; `lizard_pond -0.18`; `3/5` unchanged). `E16` cross-BA-model Sim(3) reaches `59.49` in-sample but drops to `58.83` under strict 13-fold LODO (`rejected`).
- **Downstream 3DGS Quantitative Ablation (`E08b v2`, `E18`, `E20`, non-SOTA / `rejected`)**: Both legacy `E08b v2` arms (`da3_unposed`, deprecated alias `clean`, vs. `naive`; `12.48` vs. `10.63 dB`, `+1.85 dB`, `20,000` iters, `SH-2`, `e08_3dgs_closure` removed from disk) used unposed DA3 poses. Controlled 3-seed `E18` (`30,000` iters, `SH-3`, `lpips_alex`) measured `A0 11.94 dB` → `A3 13.69 dB` (`+1.76 dB`) → `A4 13.37 dB / LPIPS 0.5341` (`+1.43 dB`), failing all 3 gates (`still <15 dB / not usable`). `E20` measured `A0` export variance `std 0.61 dB` and reached `21.46 dB / LPIPS 0.159` on `heritage_wall` and `14.19 dB` on repaired `church` (`1/4 ≥ 18 dB`, `rejected`). CI runs CPU/web-only checks and does not execute GPU 3DGS tests (`tests/test_3dgs_smoke.py`).
- **Single-Thread BA Determinism (`n=5`)**: 8-thread COLMAP BA varies by `±1.66` on `ETs` (`59.46–63.16`); 1-thread BA with fixed seed 42 is bit-identical (`ETs 63.16 ± 0.00`, `haiper 57.74 ± 0.00`).
- **Fold Detector Runtime Scaling (`benchmarks/routing_study/fold_runtime_profile.json`, vectorized + BLAS CPU, `61×` faster than pre-vectorized `43.66 s`, `tracemalloc` peak Python heap)**:
  - Controlled ($\bar{d}=18$): `N=50` (`450` edges, `4,300` loops) = **`0.23 s` / `3.72 MB`**; `N=100` (`900` edges, `6,100` loops) = **`0.41 s` / `6.05 MB`**; `N=200` (`1,800` edges, `9,700` loops) = **`0.71 s` / `11.50 MB`**.
  - Real IMC25 `models/0`: `church` (`N=47`, `585` edges, `6,327` loops) = `0.60 s` / `12.36 MB`; `baalshamin` (`N=49`, `533` edges, `5,838` loops) = `0.51 s` / `13.63 MB`; `stpeters+` (`N=100`, `1,750` edges, `15,847` loops) = `1.49 s` / `65.50 MB`.
