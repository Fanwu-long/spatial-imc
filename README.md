<div align="center">

# Spatial-IMC

**When to Trust Bundle Adjustment? Topology-Aware Routing Between Incremental SfM and Feed-Forward 3D Foundation Models**

**English** | [简体中文](README_zh.md) | [**Project Page**](https://fanwu-long.github.io/spatial-imc/) | [**Technical Report (PDF)**](docs/report/spatial_imc_report.pdf) | [**Reproducibility**](REPRODUCIBILITY.md) | [Engineering Design](docs/ENGINEERING_DESIGN.md)

![Release](https://img.shields.io/badge/release-v4.6.0-0ea5e9)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB)
[![CI](https://github.com/Fanwu-long/spatial-imc/actions/workflows/ci.yml/badge.svg)](https://github.com/Fanwu-long/spatial-imc/actions/workflows/ci.yml)
![Spec Gate](https://img.shields.io/badge/spec--gate-24%2F24%20valid%20%7C%20E07%E2%80%93E24%2064b--sha256-10b981)
![License](https://img.shields.io/badge/license-MIT-64748b)

<br/>

![Spatial-IMC Real Pipeline Outputs](docs/assets/fig_real_hero_v46.png)

</div>

---

## 1. Thesis & Problem Statement

Unordered photo dumps from phones, drones, and inspection robots mix **multiple landmarks, visual doppelgangers, stray outliers, textureless interiors, and mixed portrait/landscape orientations**. Neither dominant 3D reconstruction paradigm works reliably alone:

| Paradigm | Failure Mode on Multi-Scene Dumps | Role in Spatial-IMC |
|---|---|---|
| **Incremental SfM** (`COLMAP` + `ALIKED/LightGlue`) | Sub-degree accuracy when textured, but registers `0/51` views on repetitive/textureless interiors (`stairs`) and outputs only sparse points | **Path A**: trusted on well-supported clusters; poses are preserved and densified by pose-conditioned DA3 |
| **Feed-Forward 3D Foundation** (`Depth Anything 3`) | Never "fails to register", yet silently merges unrelated scenes into one broken frame (**`4.78`** macro IMC25 unpartitioned) and hits `12 GB` VRAM limits above ~128 images | **Path B**: fallback on collapsed clusters after graph separation (`stairs`: `0.00 → 10.89`) |

**Main Findings (v4.6.0)**:
- **IMC25 (13 collections, 1,945 images)**: Pruned deterministic **Clean BA (`59.41`)** remains the strongest base pipeline; per-cluster **Router (`58.47`** vs. Clean BA `59.41`, paired 95% CI **`[-3.50, +1.48]`**) is a collapse fallback (`stairs`: `1.10 → 10.89`, 100% of its `+0.75` over `V4b = 57.71`). Given the E09 partition, 2- and 3-backend ceilings are **`60.53`** (`E12`) and **`60.75`** (`E13`).
- **Pre-Registered GT-Free BA-Stats Collapse Trigger & Fold Guard (`E23`, `spatial_imc.diagnostics.fold`, CLI `--fold-guard`, `decision: rejected`)**: Pre-registered in commit `9201858` *before* execution using strictly BA output statistics (`dataset_ba_reg_ratio < 0.40` OR `largest_model_sparse_pts < 200` OR `(dataset_ba_reg_ratio < 0.50 AND largest_model_share < 0.15)`) + 13 documented heuristic fold-detector constants (in-sample on IMC25, zero GT at inference, `K=all` cross-cut blacklist), evaluated live across **all 16 collections (13 IMC25 + 3 unseen ETH3D)**:
  - **IMC25 (13 sets)**: Fold guard lifts Clean BA `59.41 → 60.40` (`+0.99`, `2/0/11`: `amy_gardens +4.21`, `church +8.71`; exact sign test `p = 0.50`); adding the BA-stats collapse trigger (firing solely on `stairs`: `reg=0.333`, `share=0.176`, `pts=436`) reaches **`61.16` (`+1.75`, `3/0/10`, exact sign test `p = 0.25`)**.
  - **Unseen ETH3D OOD (3 sets)**: **`0/3` false collapse triggers**, zero-shot catches `eth3d_doppelganger_relief` fold (`0` FP on clean sets), but live `K=all` blacklisting shifts `eth3d_doppelganger_relief` from `64.11 → 63.28` (`-0.83`; `clusterness 64.21 → 77.78` `+13.57`, `mAA 64.00 → 53.33`), yielding ETH3D macro **`69.90` (`-0.28`, `0/1/2`, sign test `p = 1.00`)** and combined 16-collection macro **`62.80` (`+1.37`, `3/1/12`, sign test `p = 0.625`)** — honestly failing the pre-registered `total_n_hurt == 0` gate (`decision: rejected`).
- **Pre-Registered External Validation (`E24`, 5 never-used collections, 16 disjoint scenes across Tanks & Temples / Deep Blending / Mip-NeRF 360 / unused ETH3D, 464 photos, 11 baselines incl. GLOMAP 1.2.0 & $\pi^3$; `experiments/E24.json` frozen at `73592b5` prior to run, `verdict: rejected`)**: On 5-collection macro IMC25, **partitioned $\pi^3$ (`81.16`)** leads all 11 arms (`+54.75` over unpartitioned $\pi^3$ `26.41`, `5/5` improved, exact sign test `p = 0.0625`; `+10.24` over partitioned DA3 `70.92`, `5/5`), while `V5 Fold-Guarded + Collapse` / `V2 Clean BA` (`76.33`) beats `V0 COLMAP SIFT` (`59.77`, `+16.56`, `5/0`, `p = 0.0625`) and `GLOMAP` (`28.22` clean / `9.86` part.) with `60/60 (100%)` OOD distractors rejected, `1.000` cluster purity, `0/5` fold FP, and `0/5` collapse FP — **but trails `V1 Unpruned BA` (`79.06`, `-2.72`, `0/4/1`, `p = 0.125`)**, honestly failing its pre-registered `>= V1` gate.

### Measured Mechanisms & Contrasts (`E13` / `E21` / `E23` · Exact Two-Sided Sign Test / Paired Bootstrap)

| Mechanism / Contrast | Score Shift | Δ Mean | Statistical Test (Exact Sign / 95% CI) | Win / Loss |
|---|---:|---:|---:|---:|
| **E23 Pre-Reg. Fold Guard + BA-Stats Collapse (13 IMC25)** | `59.41 → 61.16` | **`+1.75`** | exact sign `p=0.25` (`FG` only: `60.40`, `p=0.50`) | **`3/0`** (`10` tied) |
| **E23 Same Pipeline Zero-Shot on 3 Unseen ETH3D (`rejected`)** | `70.18 → 69.90` | `-0.28` | exact sign `p=1.00` (`0/3` collapse FP; `relief -0.83`) | `0/1` (`2` tied) |
| **E23 Combined All-16 Collections (2,239 imgs)** | `61.43 → 62.80` | `+1.37` | exact sign `p=0.625` (pre-reg. `n_hurt==0` failed) | `3/1` (`12` tied) |
| **E21 Unseen ETH3D OOD: Partition unlocks DA3** (still `< BA`) | `24.86 → 55.19` | **`+30.33`** | `36/36 (100%)` OOD rejected | **`3/0`** (zero retuning) |
| **Partition unlocks DA3, resource-matched** (`V4 − E10 chunked DA3`) | `15.76 → 23.06` | **`+7.31`** | **`[+2.00, +13.35]`** | **`9/3` (1 tie)** |
| **Same partition unlocks GLOMAP 1.2.0** (`E10`) | `28.88 → 44.18` | **`+15.30`** | **`[+4.59, +26.16]`** | **`7/5`** (`church`: `60.70`) |
| **Monotone 5-D pruner transfers zero-shot to GLOMAP** | `28.12 → 28.88` | `+0.76` | `[-1.60, +2.89]` | `9/2` |
| **Monotone 5-D pruner lifts COLMAP BA** (`V2 − V1`) | `57.94 → 59.41` | `+1.47` | `[-4.01, +8.03]` | `5/7` (`stpeters +27.68`, `fbk +20.32`) |
| **Edge-threshold ablation (`τ=0.30` vs. `0.45`, post-hoc, 4/13, in-sample)** | 3 over-pruned sets | **`+5.15`** mean | `fbk_vineyard`: `-0.79` (`54.12`) | `3/3` rescued |
| **3-backend oracle** `max(V2, GL_part, V6)` (`E13`) | `59.41 → 60.75` | `+1.34` | `[0.00, +3.28]` | `church→GL`, `stairs→DA3` |

> <sup>†</sup> End-to-end feasibility incl. 7 resource-failure zeros in `V3` (5 `OOM*` skipped + 2 host `MemoryError`): `V4 − V3` = **`+18.29`** (`[+11.11, +25.20]`, `13/0`); `E10 chunked − V3` = **`+10.98`** (`[+6.02, +15.89]`, `10/1`).

---

## 2. Method Overview

```mermaid
flowchart LR
    IN["Unordered Photos<br/>(Multi-scene · Outliers · Mixed Aspect)"] --> S1["1. Match Graph<br/>DINOv2 Retrieval + ALIKED/LightGlue"]
    S1 --> S2["2. Monotone Edge Pruner<br/>Non-negative 5-D Logistic + Connectivity Floor"]
    S2 --> S3["3. Partition<br/>Tarjan Bridges + Spectral Split (|C| <= 128)"]
    S3 --> R{"4. Router (Per Cluster)<br/>reg_ratio >= 0.40 & sparse_pts >= 200?"}
    R -- "Yes (Path A)" --> PA["Keep Deterministic BA Poses<br/>+ Pose-Conditioned DA3 Densification"]
    R -- "No (Path B)" --> PB["CGRSB (optional purity gate)<br/>+ Unposed DA3 Rescue"]
    PA --> OUT["Outputs<br/>Binary .PLY · transforms.json<br/>sparse_txt/ · fused_global.ply · QA"]
    PB --> OUT
```

1. **Monotone Non-Negative Edge Pruner (`models/edge_pruner_lodo.json`)** — Fits a class-weighted logistic model with `w ≥ 0` so stronger geometric evidence can never lower an edge's score (eliminating collinear sign inversions from unconstrained fits). **Five of 14 schema features are active**: `log_inliers`, `inlier_ratio`, `deg_min_norm`, `deg_max_norm`, `common_neighbors_jaccard`; the remaining 9 are explicitly zeroed and guarded by a fail-fast contract in `predict_proba`.
2. **Match-Graph Partitioning & Clean BA** — Prunes `two_view_geometries` *before* single-thread deterministic COLMAP incremental BA (`num_threads=1`), cuts weak bridges, and spectrally bisects oversized components (`|C| ≤ 128`).
3. **Topology-Aware Router** — Evaluates BA registration ratio (`ρ_C`) and best-model sparse support (`s_C`) per cluster. Default rule: `ρ* = 0.40`, `s* = 200`. Path A preserves BA poses and uses pose-conditioned DA3 for dense geometry and surface normals; Path B falls back to unposed DA3 (with optional CGRSB purity splitting when BA fails).
4. **Geometry & Systems Engineering** — Exact mixed-aspect batch center-crop intrinsics inversion (`ply_exporter.py`), depth-gradient surface normals, RANSAC Umeyama Sim(3) submap fusion for oversized scenes, SQLite WAL single-node queue with stage-boundary cancellation/heartbeat/watchdog, and Redis/S3 lease-based at-least-once distributed queue (`RPOPLPUSH` + TTL lease + exponential backoff + DLQ + idempotency keys).

---

## 3. Verified `v4.6.0` Results (Auto-Generated From JSON)

Every headline claim in this README, the report, and the project page is audited against its JSON pointer in [`docs/CLAIM_EVIDENCE_MATRIX.md`](docs/CLAIM_EVIDENCE_MATRIX.md) (verified by `tests/test_claim_evidence_matrix.py` and `scripts/audit_claims.py`). Note: `24/24` Spec Gate ledgers verify 64-bit SHA-256 artifact prefixes and JSON-pointer integrity (`E23` and `E24` were pre-registered in standalone commits `9201858` and `73592b5` prior to execution and honestly marked `rejected`; earlier ledgers E07–E22 were recorded post-hoc).

All figures and tables in the [8-page CVPR-style PDF report](docs/report/spatial_imc_report.pdf) and [project page](https://fanwu-long.github.io/spatial-imc/) are generated directly from [`e09_routing_study.json`](benchmarks/routing_study/e09_routing_study.json), [`e10_external_baselines.json`](benchmarks/routing_study/e10_external_baselines.json), [`e12_joint_candidate.json`](benchmarks/routing_study/e12_joint_candidate.json), [`e13_three_backend_and_wins.json`](benchmarks/routing_study/e13_three_backend_and_wins.json), [`e21_eth3d_ood.json`](benchmarks/routing_study/e21_eth3d_ood.json), and [`e23_collapse_and_fold_guard.json`](benchmarks/routing_study/e23_collapse_and_fold_guard.json). **Bottom line**: Clean BA (`59.41`) is the strongest E09 baseline; Router (`58.47`, paired 95% CI vs. Clean BA `[-3.50, +1.48]`) is a collapse fallback whose entire `+0.75` advantage over same-partition always-BA (`57.71`) comes from `stairs` (`1.10 → 10.89`).

### A. 13-Dataset Controlled Routing Study (`E09` · 1,945 Images · 75 Clusters · Official IMC25)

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

- <sup>*</sup>E09 `V3` = `4.78` (13 collections, 7 zeros = 5 `OOM*` skipped at `N > 128` + 2 host `MemoryError` on `stairs`/`heritage`; `6/13` ok mean `10.35`); configuration-aligned chunked DA3 (`E10`) = `15.76` (13/13 ok, 0 OOM).
- **Key routing statistics**: Router (`58.47`) vs. Clean BA (`59.41`, paired 95% CI **`[-3.50, +1.48]`**); Router vs. Oracle (`58.84`) agreement **`74/75` (`98.7%`)**, mean regret **`0.37`**. The single disagreement is the `church` cluster (`size=50`, `ratio=0.94`, `7,412` pts, `oracle=DA3`, regret `4.85`). Among the 75 clusters, `56` have `ba_reg_ratio=1.0`, `9` have `0.0`, and `10` are partial; threshold sweep `(0.4, 0)` and `(0.4, 200)` both score `58.4675` (`min_pts` is inactive).
- **Paired bootstrap 95% CIs**: Router (`58.47`) vs. Clean BA (`59.41`) **`-0.94 [-3.50, +1.48]`**; Router (`58.47`) vs. Unpruned BA (`57.94`) **`+0.53 [-6.67, +8.18]`**; Router (`58.47`) vs. same-partition always-BA (`V4b`, `57.71`) is **`+0.75`**, 100% from `stairs` (`1.10 → 10.89`).

### B. Downstream 3DGS Quantitative Ablation (`E18`, non-SOTA / `rejected`) & Legacy `E08b v2`

> **Quantitative ablation (non-SOTA / not a contribution): all 3 E18 gates failed (`still <15 dB / not usable`).**

Per E17 audit ([`pose_audit.json`](benchmarks/routing_study/pose_audit.json)), both `E08b v2` arms (`da3_unposed`, deprecated alias `clean`, and `naive`; mean `12.48` vs. `10.63 dB`, `+1.85 dB`, `20,000` iters, `SH-2`) used `pose_conditioned=false` DA3 self-predicted poses without BA poses. Controlled `E18` ablation ([`e17_gsplat_ablation.json`](benchmarks/routing_study/e17_gsplat_ablation.json): `30,000` iters, `SH-3`, `560 px`, `seeds {42,43,44}`, `lpips_alex`) evaluates `fountain` (`13+10`) and `baalshamin` (`39+10`); `church` (`20/47` folded ~178° excluded → `17 train < 20` + `10 test`) is excluded per pre-registered rule: **`A0` `11.94 dB` → `A3` (`BA+undist+DA3 pc 100k`) `13.69 dB` (`+1.76 dB [+0.32, +3.40]`) → `A4` (`+full sparse stack`) `13.37 dB` / LPIPS `0.5341` (`A4−A0 = +1.43 dB [+0.43, +2.64]`, `A4−no_depth = +0.17 dB [-0.39, +0.69]`)**.

![Legacy equal-budget E08b v2 3DGS comparison (non-SOTA, DA3-unposed poses)](docs/report/figures/fig_3dgs_v2.png)

*(Legacy 12s side-by-side MP4 demos in `docs/media/sbs_*.mp4` and the v1 JSON fields are retained as historical artifacts only; see [Interactive switcher](https://fanwu-long.github.io/spatial-imc/#rendering).)*

### C. BA Determinism Audit (`n=5` Repeats)

| Collection | Unpruned | 8 Threads (`mean ± std`) | **1 Thread (`mean ± std`)** | Takeaway |
|---|---:|---:|---:|---|
| `ETs` (1 edge dropped) | `59.46` | `60.57 ± 1.66` (`[59.46, 63.16]`) | **`63.16 ± 0.00`** | Multithreaded BA introduces real variance; `t=1` is bit-identical |
| `imc2023_haiper` (163 edges dropped) | `60.82` | `57.74 ± 0.00` | **`57.74 ± 0.00`** | `-3.08` regression is deterministic over-pruning, not noise |

### D. Honest Negative Results & Limitations

- **Fragmentation hurts BA**: Over-splitting true scenes in `amy_gardens` (`k=20`, `-12.77` vs. unpruned BA), `lizard_pond` (`k=17`, `-30.29`), and `dioscuri` (`-4.00`) causes the router (`58.47`) paired 95% CI vs. Clean BA (`59.41`) to span zero (`[-3.50, +1.48]`).
- **Mixed-aspect center-cropping in DA3**: When portrait, landscape, and panoramic shots mix in one batch (`baalshamin`), DA3 crops every image to the smallest common size (`224×336` clean / `168×252` naive), hurting both unposed poses and downstream 3DGS (`-0.84 dB`).
- **Monotone pruner capacity**: Non-negativity zeroed 9 of 14 features; on the 3-class 13-fold LODO benchmark (`19,701` edges), shipped 5-D monotone logreg reaches pooled ROC-AUC `0.9447` (**95% CI `[0.9405, 0.9490]`**), macro-dataset `0.8713`, and `0.6073` on the 3 collections with ≥30 negative edges. Replacing it with a 14-D monotone `HistGradientBoostingClassifier` (`E11`, 7 non-zero DB features) yields pooled `0.9364` (**95% CI `[0.9296, 0.9425]`**, Δ `-0.0083 [-0.0135, -0.0041]`), macro-dataset `0.8721` (Δ `+0.0008 [-0.0198, +0.0241]`), and `0.6073` on `neg≥30` — so the shipped model is retained. `deg_max_norm > 0` risks keeping high-degree doppelganger hubs.
- **Pose-only benchmark & external baselines**: IMC25 does not score the dense geometry generated on Path A; legacy 3DGS (`E08b v2`, `20,000` iters, `10` shared views, equal `init_gaussians`, `lpips_alex`) used DA3 self-predicted poses (`12.48` vs. `10.63 dB`, non-reproducible after `e08_3dgs_closure` workspace removal), and the controlled 3-seed `E18` ablation failed all 3 gates (`still <15 dB / not usable`). **Note: CI runs CPU/web-only checks and does not execute GPU 3DGS tests (`tests/test_3dgs_smoke.py` skips without CUDA+`gsplat`).** `E10` benchmarks official GLOMAP 1.2.0 (`28.12` unpruned / `28.88` pruned 1-comp. / `44.18` E09-partitioned), DA3 chunked (`15.76`), DA3 pad-chunked (`21.05`), **`DA3-LARGE` on 5 representative sets** (`V4` mean **`36.88` vs. `DA3-BASE` `24.13`, `+12.75`**, 0 errors; `church`: **`61.39`**, `stairs`: **`15.89`**, `V5` Router **`52.47` vs. `51.47`**, `V6` Oracle **`56.92` vs. `52.44`**), and **full 13-dataset `DA3-LARGE` on the E09 partition** (`V4` **`34.24` vs. `DA3-BASE` `23.06`, `+11.18 [+6.88, +15.86]`**, `12/13` improved, `0` errors; `V5` Router **`58.85` vs. Clean BA `59.41`**, CI `[-3.41, +2.78]`). `VGGT` (`find_spec('vggt') is None`, `5.03 GB` ungated weight not downloaded), `MASt3R-SfM` (`find_spec('mast3r'/'dust3r') is None`, `2.75 GB` ungated weight not downloaded), `pi3` (`find_spec('pi3') is None`), and `mapanything` (`find_spec('mapanything') is None`) remain `skipped` due to local absence.

### E. External sanity check (non-IMC25, n=79, `E14` · Metadata Only)

*(Numbered **`E14`** because `E13` is already occupied by `E13_three_backend_and_wins.json`.)* To sanity-check pipeline execution outside IMC25 without redistributing images, we assembled an EXIF-stripped (`0` bytes remaining), `≤1600px`, anonymized shuffled dump from **ETH3D Multi-View Training DSLR JPG** (Schöps et al., CVPR 2017; `CC BY-NC-SA 4.0`): `pipes` (`14`), `office` (`26`), `meadow` (`15`), plus `24` synthetic distractors (`8` blur, `6` low-texture strips, `5` dark, `5` overexposed; `14` portrait / `65` landscape; **6 of the 24 distractors are same-scene degraded variants, non-OOD**). Unmodified `routed_hybrid` (`100.05s`, **0 crashes**, zero GT) recovered **`3/3` clusters**, weighted purity **`0.8947`**, fragmented GT **`0.0%`**, `0` cross-scene merges, and rejected **`18/24` (`75.0%`)** distractors (all `3` clusters routed to Path A BA + pose-conditioned DA3, peak VRAM ≤`2.14 GB`):

| Cluster (ETH3D Scene) | Size (`GT/out`) | Purity | Route (`reg` / sparse pts) | Peak VRAM |
|---|---:|---:|---:|---:|
| `0` (`office`; COLMAP SIFT+exh. ref: `20/26`, `941` pts) | `27` (`22/5`) | `0.8148` | `ba_pose_conditioned_da3` (`25 / 1,796`) | `2.14 GB` |
| `1` (`meadow`) | `16` (`15/1`) | `0.9375` | `ba_pose_conditioned_da3` (`16 / 1,016`) | `1.88 GB` |
| `2` (`pipes`) | `14` (`14/0`) | `1.0000` | `ba_pose_conditioned_da3` (`14 / 1,596`) | `1.77 GB` |

**Honest limitations / minor failure notes**: `4/26` real `office` views were dropped as isolated outliers; `6/24` distractors leaked into `office`/`meadow` because they are same-scene degraded variants (non-OOD, sharing ALIKED+LG matches); DA3 logged mixed-aspect center-crop warnings (`336×504 + 504×364 → 336×364`) on all 3 clusters. See [`e14_external_validity.json`](benchmarks/routing_study/e14_external_validity.json).

### F. Verified 3D-3D RANSAC Sim(3) Cluster Re-Merging (`E15` · 13-Fold LODO)

[`spatial_imc/graph_ml/cluster_merge.py`](spatial_imc/graph_ml/cluster_merge.py) tests every cross-cluster verified edge pair with 3D-3D RANSAC Umeyama Sim(3) (`rel_tol=0.08`). All `13/13` LODO folds select the exact same threshold (`τ=0.65, m=80`), lifting partitioned Clean BA (`V4b`) from **`57.71`** to **`58.83`** (**`+1.12`**, 95% CI `[0.00, +2.46]`; **`9/9` true same-GT merges, `0` false merges**, all `9` already inside the same COLMAP BA sub-model), and raising real rescued Clean BA by **`+0.81`** mean on the 5 most-fragmented collections (driven by `amy_gardens` `+4.21`; `lizard_pond` `-0.18`; `3/5` unchanged (`0.00`)).

| Collection (5 Most Fragmented) | `k` Before→After | `V4b` | `Merge_LODO` (`ΔV4b`) | `V2` Clean BA | Rescued BA (`ΔV2`) |
|---|---:|---:|---:|---:|---:|
| `imc2024_lizard_pond` | `17→14` | `31.48` | **`38.89` (`+7.41`)** | `43.77` | `43.60` (`-0.18`) |
| `amy_gardens` | `20→16` | `10.35` | **`15.24` (`+4.89`)** | `15.67` | **`19.89` (`+4.21`)** |
| `imc2024_dioscuri_baalshamin` | `8→7` | `72.57` | **`74.78` (`+2.22`)** | `75.50` | `75.50` (`+0.00`) |
| `imc2023_heritage` | `11→10` | `55.02` | `55.02` (`+0.00`) | `56.14` | `56.14` (`+0.00`) |
| `fbk_vineyard` | `2→2` | `54.57` | `54.57` (`+0.00`) | `54.91` | `54.91` (`+0.00`) |
| **5-Set Mean `Δ` / 13-Set Macro** | — | `57.71` | **`58.83` (`+1.12`)** | `59.41` | **`+0.81` vs V2** |

### G. Cross-BA-Model Sim(3) Re-Merging (`E16` · Honest LODO Negative Result · `rejected`)

[`scripts/run_e16_cross_model_merge.py`](scripts/run_e16_cross_model_merge.py) extends `E15` with explicit 3D-3D RANSAC Umeyama Sim(3) pose-frame transformation across distinct COLMAP BA sub-models (`same_ba_model` fixed at `E15` `(0.65, 80)`; `cross_ba_model` swept over `tau_cross ∈ {0.40..1.01}`, `m_cross ∈ {3..20}`). **Key lesson — in-sample vs. LODO**: in-sample `(0.50, 3)` reaches **`59.49`** (`heritage` `55.02→61.52`, `+6.50`; `lizard_pond` `38.89→40.91`, `+2.03`; **`+0.66`** over `E15`, `0` false merges; ablation without Sim(3) pose transform stays at `58.83`), **but strict 13-fold LODO collapses to `58.83` (`+0.00` vs. `E15`, `-0.58 [-1.38, -0.09]` vs. `V2`, `decision: rejected`)**. Eleven of 13 folds pick `(0.50, 3)`, while holding out `heritage` (`m=3`) shifts `m_cross→5` and holding out `lizard_pond` (`τ=0.50`) shifts `tau_cross→0.70`, missing the other's sole positive signal. Track B cross-model edge rescue on `amy_gardens` (`46` vs. `35` dropped edges) stays at `19.89` (`+0.00` vs. `E15`). See [`e16_cross_model_merge.json`](benchmarks/routing_study/e16_cross_model_merge.json).

### H. Zero-Shot Validation on Unseen Non-IMC25 ETH3D Collections (`E21` · 10 Scenes · 294 Photos · Laser GT)

**Main OOD conclusion (negative)**: With zero retraining or threshold retuning on 3 unseen ETH3D DSLR multi-scene collections (`36` genuine cross-scene OOD distractors, `0%` leakage, `0` EXIF bytes, exact official `metric.py` vs. laser-scanned GT poses), **the pruned/routed pipeline (`V5 Router 70.46`, `V2 Clean BA 70.18`) does not beat 2016 COLMAP SIFT (`71.48`) or unpruned BA (`74.96`)** because the IMC25 pruner (`τ=0.45`) over-prunes clean DSLR edges (`-4.78`) and learned ALIKED+LightGlue aliases adjacent walls on `courtyard` (`58.59` vs. SIFT `92.04`). Three components still transfer cleanly: `36/36 (100%)` OOD distractors rejected, partitioning lifts DA3 `+30.33` (`24.86 → 55.19`, still `< BA`), and `E19` achieves its first out-of-sample positive detection by catching the `179.99°` `relief/relief_2` fold with `0` FP on clean models:

| Unseen ETH3D Collection | `N` | Purity | OOD Rej. | `V0` SIFT | `V1` Unpruned | `V2` Clean BA | `V3` Naive DA3 | `V4` Part+DA3 | `V5` Router | E19 Fold Audit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `eth3d_doppelganger_relief` (`relief`+`relief_2`+`kicker`) | 96 | `68.7%` | **`12 of 12`** | `71.26` | `64.96` | `64.11` | `24.42` | **`56.01`** | `64.11` | **Caught 179.99° fold** |
| `eth3d_architecture_courtyard` (`courtyard`+`terrace`+`delivery`) | 99 | `73.6%` | **`12 of 12`** | **`92.04`** | `66.68` | `58.59` | `20.72` | `36.94` | `58.59` | `0` FP |
| `eth3d_indoor_outdoor_4scene` (`office`+`pipes`+`meadow`+`terrains`) | 99 | **`100.0%`** | **`12 of 12`** | `51.14` | `93.24` | `87.85` | `29.45` | `72.61` | **`88.68`** | `0` FP |
| **Macro Mean (3 Unseen OOD Sets)** | **294** | **`80.7%`** | **`36/36 (100%)`** | `71.48` | **`74.96`** | `70.18` | `24.86` | **`55.19` (`+30.33`)** | `70.46` | **`1` real fold, `0` FP** |

![E21 Unseen ETH3D OOD Walkthrough](docs/report/figures/fig_ood_indoor.png)

**Honest OOD lessons**: On clean DSLR scenes, the IMC25-trained 5-D pruner (`τ=0.45`) over-prunes slightly (`V2 70.18` vs. `V1 74.96`, `-4.78`), and learned matching aliases adjacent ETH Zurich walls vs. 10× slower exhaustive SIFT. Downstream `gsplat 1.5.3` renders (15k iters, BA+undistort+`fixed_bg`+`cap300k`, median held-out views; non-SOTA) on three unseen ETH3D scenes average **`18.76 dB` / SSIM `0.686` / LPIPS `0.345`** (`kicker 20.25 dB`, `courtyard 18.91 dB`, `delivery_area 17.13 dB`), alongside `heritage_wall` at **`21.99 dB / LPIPS 0.190`**. Interactive sliders live on the [Project Page](https://fanwu-long.github.io/spatial-imc/#rendering).

### I. Pre-Registered External Validation (`E24` · 5 Never-Used Collections · 16 Disjoint Scenes · 464 Photos · 11 Baselines · `rejected`)

Pre-registered in immutable commit `73592b5` ([`experiments/E24.json`](experiments/E24.json), unmodified post-commit) across 5 completely unseen multi-scene collections spanning **Tanks & Temples**, **Deep Blending**, **Mip-NeRF 360**, and **unused ETH3D laser-GT** (`60/60` genuine cross-scene OOD distractors, `0%` leakage, `0` EXIF bytes, zero retuning; raw output in [`e24_external_validation.json`](benchmarks/routing_study/e24_external_validation.json)):

| Unseen Collection (`N`) | Purity / OOD Rej. | `V0` SIFT | `V1` Unpruned | `V2` Clean / FG | `V5` Router | `GLOMAP` (cl / pt) | `V4` Part+DA3 | **`Pi3` unpart → part** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `e24_tnt_vehicles_outdoor` (96) | `1.00 / 12 of 12` | `51.49` | `81.89` | `80.95` | `80.95` | `25.51 / 18.70` | `90.71` | `35.19 →` **`99.33`** |
| `e24_deepblending_mip360_indoor` (96) | `1.00 / 12 of 12` | `19.05` | `33.33` | `31.46` | `31.46` | `33.33 / 6.34` | `36.51` | `0.00* →` **`47.72`** |
| `e24_mip360_tabletop_interior` (96) | `1.00 / 12 of 12` | `96.01` | **`100.00`** | **`100.00`** | **`100.00`** | `33.33 / 0.00` | `96.19` | `36.66 → 99.33` |
| `e24_mip360_botanical_foliage` (92) | `1.00 / 12 of 12` | `62.20` | **`90.10`** | `82.25` | `71.39` | `25.00 / 24.27` | `66.67` | `29.96 → 71.70` |
| `e24_eth3d_unused_laser_gt` (84) | `1.00 / 12 of 12` | `70.10` | **`89.96`** | `87.00` | `87.00` | `23.92 / 0.00` | `64.52` | `30.25 → 87.75` |
| **5-Collection Macro (464 imgs)** | **`1.00 / 60/60`** | `59.77` | `79.06` | `76.33` | `74.16` | `28.22 / 9.86` | `70.92` | `26.41 →` **`81.16`** |

- <sup>*</sup>`Pi3_unpartitioned` hit CUDA OOM (`12 GB` VRAM) on 96-image `e24_deepblending_mip360_indoor` (recorded honestly as `0.00`; 4-set non-OOM mean `33.02 → 89.53`, `+56.51`).
- **Pre-registered verdict (`rejected`, 6/7 gates passed)**: `V5 Fold-Guarded + Collapse` (`76.33`, `0/5` fold FP, `0/5` collapse FP) beats `V0 SIFT` (`+16.56`, `5/0`, exact sign test `p=0.0625`) and `GLOMAP`, and partitioning lifts $\pi^3$ by **`+54.75`** (`5/0`, `p=0.0625`, beating partitioned DA3 `70.92` by `+10.24`, `5/0`, `p=0.0625`), **but trails `V1 Unpruned BA` (`79.06`, `-2.72`, `0/4/1`, `p=0.125`)** due to IMC25 pruner over-pruning (`τ=0.45`) on clean 360° captures.

---

## 4. How to Use (On Your Own Data)

### Option 1 — Zero-Data Verification & Local Dashboard (CPU, 20s)
```bash
git clone https://github.com/Fanwu-long/spatial-imc && cd spatial-imc
pip install -e ".[web]"
python scripts/run_ci.py       # 120 test functions; [web,distributed] collects 117, 17 skipped; [all] 120/120 + 24/24 Spec Gate + audit_claims + link check
python scripts/run_smoke.py    # Synthetic end-to-end pipeline verification (no downloads needed)
spatial-imc serve --host 127.0.0.1 --port 8080
```
> **Windows PowerShell 5.1 note**: replace `&&` with `;` (e.g., `git clone https://github.com/Fanwu-long/spatial-imc; cd spatial-imc`).

### Option 2 — Reconstruct Your Own Unordered Photo Folder (GPU)
```bash
pip install -e ".[all]"
# --no-deps is mandatory: Depth-Anything-3 pins numpy<2, xformers, open3d, moviepy==1.0.3,
# and requires-python <=3.13. On Python 3.14, add --ignore-requires-python if pip enforces it.
pip install --no-deps "git+https://github.com/ByteDance-Seed/Depth-Anything-3.git"
# Runtime deps skipped by --no-deps (if not already installed):
pip install einops safetensors torchvision

# Works on arbitrary .jpg/.png folders (no GT labels needed! Add --fold-guard to enable spatial_imc.diagnostics.fold + BA-collapse rescue)
spatial-imc reconstruct /path/to/your_photos --method routed_hybrid --fold-guard --out-dir out_3d

# Export a source-resolution-aligned 3DGS / Nerfstudio workspace for any cluster
# (Windows PowerShell: replace trailing `\` with backtick `` ` ``)
python scripts/export_to_3dgs.py \
  --cluster-dir out_3d/clusters/cluster_0 \
  --images-dir /path/to/your_photos \
  --out-dir gs_workspace
```
> **Offline / local DA3 checkout**: skip the `git+https` install and set `DA3_SRC_PATH=/path/to/depth-anything-3/src` (plus `HF_HOME` and `HF_HUB_OFFLINE=1` once `DA3-BASE` weights are cached).

### Option 3 — Production Service & Horizontal Scaling
| Profile | Command | Architecture |
|---|---|---|
| **CPU Dashboard** | `SPATIAL_IMC_API_KEY=<key> docker compose up -d spatial-imc-dashboard` | Non-root container serving API, 3D Studio & benchmarks |
| **Single-Node GPU** | `SPATIAL_IMC_API_KEY=<key> docker compose --profile full up -d` | SQLite WAL + shared `gpu_lock` + API key / rate limit / `/api/metrics` |
| **Distributed** | `SPATIAL_IMC_API_KEY=<key> MINIO_ROOT_USER=<u> MINIO_ROOT_PASSWORD=<p> docker compose --profile distributed up -d` | Stateless API + `RedisJobQueue` (lease/retry/DLQ/idempotency) + `MinIO/S3` + `spatial-imc-gpu-worker` service |

`SPATIAL_IMC_API_KEY` is required by `docker-compose.yml` even for the CPU dashboard (PowerShell: `$env:SPATIAL_IMC_API_KEY="<key>"; docker compose ...`). Note: Docker Engine was not installed on the local verification host, so Compose profiles are config-inspected only.

---

## 5. Generalizability Guide (Adapting to New Domains)

Spatial-IMC requires **no ground-truth labels** at inference time and generalizes to arbitrary unordered photo sets (phones, drones, indoor walks, heritage sites). Key knobs when moving to a new domain:

| Knob (`spatial-imc reconstruct`) | Default | When to Adjust |
|---|---|---|
| `--fold-guard` | `False` | Enable `spatial_imc.diagnostics.fold` 180° fold detection/repair + GT-free BA-stats collapse rescue |
| `--edge-threshold` | `0.45` | Lower to `0.30–0.35` on dense single-landmark captures to avoid over-pruning (`haiper`, `lizard_pond`) |
| `--max-cluster-size` | `64` | Raise to `128` on 12 GB+ GPUs for fewer spectral splits (matches E09); lower to `32–48` for `< 8 GB` VRAM |
| `--process-res` | `504` | Lower to `378` for faster previews or tight VRAM |
| `--no-cgrsb` / `--no-ba` | enabled | Pass `--no-cgrsb` to disable purity splitting, or `--no-ba` for fast DINOv2+DA3 without COLMAP BA |
| **BA determinism / Router thresholds** | `t=1` / `0.40, 200` | Single-thread BA is fixed by default; cluster router `(0.40, 200)` is configured via `RoutingPolicy` in Python |

**Where it works best out of the box**: multi-landmark dumps, textured outdoor/indoor orbits, mixed collections containing stray outliers, and weak-texture rescue (`stairs`). **Where to be careful**: repetitive botanical/foliage scenes with weak geometry (`amy_gardens`, `lizard_pond`) and wild mixed-aspect/exposure internet collections (`baalshamin`).

---

## 6. Reproducibility & Repository Map

Full pinned environment, Windows MSVC `gsplat` notes, offline HuggingFace flags, clean-venv verification log, and script-to-artifact provenance live in **[`REPRODUCIBILITY.md`](REPRODUCIBILITY.md)**. See also [`CHANGELOG.md`](CHANGELOG.md), [`docs/THROUGHPUT.md`](docs/THROUGHPUT.md), and [`docs/CASE_STUDY_church.md`](docs/CASE_STUDY_church.md).

```text
spatial-imc/
├── spatial_imc/            # Core library (graph ML, partition, CGRSB, DA3, Sim(3), queue, FastAPI)
├── models/                 # Shipped monotone 5-D LODO edge pruner (edge_pruner_lodo.json)
├── experiments/            # 24 content-verified Spec Gate JSON ledgers (E01–E24; E23 & E24 pre-registered before run)
├── benchmarks/             # Raw reproducible JSON outputs (E09, E10, E08b, E11–E24)
├── scripts/                # Runners (run_routing_study, run_e21_eth3d_ood_benchmark, run_e23_collapse_and_fold_guard, detect_pose_fold, repair_fold, make_e21_visuals_and_3dgs, audit_claims, make_report_figures, run_ci, run_smoke)
├── tests/                  # 120 test functions; [web,distributed] collects 117, 17 skipped; [all] 120/120
├── CHANGELOG.md            # Release history (through v4.6.0)
├── .zenodo.json            # Zenodo metadata (v4.6.0; not auto-minted until Zenodo webhook is connected)
├── docs/
│   ├── index.html          # White academic project page (GitHub Pages)
│   ├── THROUGHPUT.md       # E09 per-dataset timings, s/img & peak VRAM summary
│   ├── CASE_STUDY_church.md# Exact integer decomposition of sole rule != oracle disagreement
│   ├── report/             # 8-page CVPR-style claim-first LaTeX report source, generated tables/macros, figures & compiled PDF
│   ├── media/              # 3 slow 12s side-by-side gsplat comparison MP4s (8.0 MB total)
│   └── adr/                # Architecture Decision Records (0001–0003)
├── REPRODUCIBILITY.md      # Exact commands, determinism rules, provenance map
└── THIRD_PARTY_NOTICES.md  # Commercial model license audit
```

---

## 7. Citation & License

```bibtex
@techreport{long2026spatialimc,
  title  = {When to Trust Bundle Adjustment? Topology-Aware Routing Between
            Incremental SfM and Feed-Forward 3D Foundation Models},
  author = {Long, Fanwu},
  year   = {2026},
  version = {4.6.0},
  url    = {https://github.com/Fanwu-long/spatial-imc}
}
```

Source code is **MIT Licensed** ([`LICENSE`](LICENSE)). Third-party model weights (`DA3-SMALL/BASE`, `DINOv2`, `ALIKED`, `LightGlue`) remain under their respective licenses—see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
