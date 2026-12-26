# Spatial-IMC v5.0.0 — Partition-First 3D Reconstruction & Loop-Triggered Surgical Disambiguation

## Highlights

### 1. Pre-Registered Pure Hardware-GT External Benchmark & VGGT-1B 12-Set Completion (`E29` / [`e29-prereg`](https://github.com/Fanwu-long/spatial-imc/releases/tag/e29-prereg))
- **0% COLMAP pseudo-GT**: 4 mutually disjoint collections (12 physical scenes, 384 images, 48/48 singleton OOD distractors rejected) scored strictly against Vicon/MotionAnalysis optical MoCap (7 TUM RGB-D scenes) and KinectFusion RGB-D tracking (5 Microsoft 7-Scenes scenes) at physical metric thresholds (`0.025–0.25m`, verified with `0.05–0.50m` sensitivity).
- **All 4 modern paradigms unlocked by partitioning on pure hardware GT**:
  - **GLOMAP 1.2.0**: `35.06 → 72.32` (**`+37.26`**)
  - **DA3-BASE**: `26.30 → 69.50` (**`+43.20`**)
  - **$\pi^3$**: `36.35 → 74.66` (**`+38.31`**, `98.65` on 7-Scenes)
  - **VGGT-1B**: `23.43 → 72.07` (**`+48.64`**)
- **VGGT-1B across all 12 external collections (1,142 images)**: **`20.43 → 76.38` (`+55.96`, 12/12 wins)** — ETH3D (`21.74 → 63.57`), E24 (`17.24 → 87.52`, beating V1 BA `79.06` by `+8.46`), and E29 pure hardware GT (`23.43 → 72.07`).
- **Honest negative gate (`E29b`: `rejected`)**: 3/4 gates crushed by 2–3× margin; Gate 3 (`OOD-safe pruner > V2 Clean BA`) stayed at `0.00` on indoor RGB-D (where V2 over-pruned V1 by `-6.70`), recorded truthfully as `rejected`.

### 2. Pre-Registered Loop-Triggered Surgical Disambiguation (`E30` / [`e30-prereg`](https://github.com/Fanwu-long/spatial-imc/releases/tag/e30-prereg) — **`ACCEPTED` 4/4 Gates**)
- **25-collection multi-scene trigger audit (3,087 images)**: Flags exactly `3/25` folded collections (`church`, `amy_gardens`, unseen ETH3D `relief`) with **`0/22` false triggers** on clean collections, reducing GPU-scored verified edges from `~20,500` to `860` (`4.2%`).
- **Clean4 head-to-head**: **`77.5×` GPU speedup** (`5.39 s` CPU vs `417.6 s` Naive Doppelgangers++ GPU) and **`0.00` over-pruning drop** (Naive DPP hurts `ETs` by `-5.62` at `0.5` / `-7.60` at `0.8`, while helping cross-scene merges on `courtyard` `+34.01` at `183.1 s` GPU).
- **Observed-3 fold repair (`τ=0.5` & paper-default `τ=0.8` side-by-side)**: Eliminates all 3 folds (`n_bad=0` on 3/3 at `τ=0.5`) with mean **`+13.26`** vs `K=all +4.03` (`church 53.02 → 86.18`, `amy_gardens 15.67 → 19.89`, unseen ETH3D `relief 64.11 → 66.52`), lifting **IMC25 13-set macro from `59.41 → 62.28` (`+2.87`, surpassing the 2-backend ex-post oracle `60.53`)**. At paper-default `τ=0.8`, `church` drops to `65.38` (`n_bad=19`).
- **Blind VisymScenes test sites (5 unseen symmetric sites, 250 imgs)**: Stage 1 catches `siteSTR0023` zero-shot in `0.87 s` CPU and Stage 2 surgical DPP eliminates `4/4` GT negative edges while preserving `16/17` (`94.1%`) GT positive edges; extreme $N$-way symmetry sites (`siteSTR0010/26/28`) establish the bimodal two-half scope boundary.

### 3. 61× Accelerated Fold Detector & Full-Stack `v5.0.0` Productization
- **61× BLAS + vectorized detector**: Synthetic `N=200` runtime slashed from **`43.66 s → 0.715 s`** (`N=50/100`: `0.23 / 0.42 s`; real IMC25 `church`: `0.60 s`, `stpeters+`: `1.49 s`) with bit-exact parity.
- **Full-stack CLI / FastAPI / Redis hooks**: `--foundation-backend {da3,pi3,vggt}`, `--prune-mode {monotone,ood_safe,off}`, and `--fold-repair {crosscut,dpp}` (lazy-loaded `DoppelgangersPPDisambiguator`).
- **Verification**: **151 unit tests** (`[web,distributed]` 148 collected / 19 skipped; `[all]` 151/151), **39/39 Spec Gate PASS**, `audit_claims.py` OK, 23-rule `ruff` 0 warnings, clean wheel/sdist build (`twine check` PASSED), and 10-page CVPR-style technical report PDF (`v5.0.0`).
