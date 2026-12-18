# Spatial-IMC

**English** | [简体中文](README_zh.md) | [**Interactive 3D & Video Showcase (中文 / EN)**](https://fanwu-long.github.io/spatial-imc/)

Multi-scene 3D reconstruction from unordered photo collections using graph-partitioned **Depth Anything 3 (ICLR 2026)**, **CGRSB** confidence-guided spectral bisection, and Bundle Adjustment.

Given a raw folder of mixed photos—multiple landmarks, near-duplicate distractors, outlier images, and textureless interiors—`spatial-imc` separates scenes automatically and exports dense RGB `.ply` point clouds and calibrated `cameras.json` poses.

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB)
![Tests](https://img.shields.io/badge/tests-40%20passing-2ea043)
![Spec Gate](https://img.shields.io/badge/spec--gate-5%2F5%20verified-1f6feb)

![Spatial-IMC Multi-Scene 3D Reconstruction Cover](docs/assets/imc_studio_cover.png)

### Watch HD Comparison Videos (Click Any Card to Play in Browser)

<table>
  <tr>
    <td width="33%" align="center">
      <a href="https://fanwu-long.github.io/spatial-imc/#videos">
        <img src="docs/assets/video_card_ets.png" alt="Watch ETs HD 3D Video" width="100%"/>
      </a>
      <sub><b>ETs (22 Photos)</b> · Naive <code>0.00</code> → <code>120k pts / 0.29°</code> (1.3s)</sub>
    </td>
    <td width="33%" align="center">
      <a href="https://fanwu-long.github.io/spatial-imc/#videos">
        <img src="docs/assets/video_card_stairs.png" alt="Watch stairs Rescue HD Video" width="100%"/>
      </a>
      <sub><b>stairs (51 Photos)</b> · SfM <code>0 pts</code> → <code>180k pts</code> (3.5s)</sub>
    </td>
    <td width="33%" align="center">
      <a href="https://fanwu-long.github.io/spatial-imc/#videos">
        <img src="docs/assets/video_card_church.png" alt="Watch church+theater HD Video" width="100%"/>
      </a>
      <sub><b>church+theater (76)</b> · <code>29.4s → 4.6s</code> (6.3× faster)</sub>
    </td>
  </tr>
</table>

![Spatial-IMC Input vs Existing Failures vs Output](docs/assets/overview_input_output.png)

---

## Live 3D Results (RTX 5070 Ti, 504px GPU)

### 1. Mixed Multi-Scene Photos (`ETs`, 22 photos)

Feeding unordered multi-scene photos directly into `Depth Anything 3` collapses unrelated views into a corrupted point cloud (`IMC25 = 0.00`). Partitioning the match graph first and conditioning `DA3` on Bundle-Adjusted poses reconstructs **120,000 colored 3D points (`67.8×` denser than sparse SfM) at `0.29°` median rotation error in `1.3s`**.

![ETs 3D Turntable: Naive DA3 vs Spatial-IMC](docs/assets/ets_3d_turntable.gif)

### 2. Textureless Repetitive Interior (`stairs`, 51 photos)

Both `COLMAP SIFT` (`0/51` views) and `ALIKED + LightGlue` (`0.00`) fail completely on white walls and repetitive stairs. Routing collapsed clusters to unposed graph-partitioned `DA3` recovers full staircase geometry (**`0.00 → 13.46` IMC25**, **`180,000` dense RGB points in `3.5s`**, cutting median rotation error from `85.1°` down to **`7.23°`**).

![stairs 3D Rescue: Traditional SfM Collapse vs Spatial-IMC](docs/assets/stairs_3d_rescue.gif)

### 3. Four-Scene Case Study Gallery

![Real-Photo Case Study Gallery](docs/assets/real_examples_before_after.png)

> **Interactive Showcase & HD Videos:** Watch the 3 HD comparison videos (`ETs`, `stairs`, `church+theater`), drag real 3D point clouds in your browser, or download a real `.ply` sample at **[fanwu-long.github.io/spatial-imc](https://fanwu-long.github.io/spatial-imc/)**.

---

## Why Existing Pipelines Fail & How Spatial-IMC Works

1. **Classical SfM (`COLMAP SIFT`, `ALIKED + LightGlue`)** achieves sub-degree pose accuracy on textured landmarks, but breaks completely on repetitive textureless scenes (`stairs = 0.00`) and produces sparse clouds (`1k–10k` points).
2. **Naive Feed-Forward 3D Models (`Depth Anything 3`)** reconstruct dense geometry in seconds, but assume every input photo belongs to one scene. On mixed photo dumps (`ETs`, `church + theater`), global cross-view attention merges unrelated scenes (`IMC25 = 0.00` on `ETs`, `29.4s` on `church + theater`).
3. **Spatial-IMC** bridges both paradigms:
   - **Match-Graph Partitioning** ([`hybrid_pipeline.py`](spatial_imc/foundation/hybrid_pipeline.py), [`edge_pruner.py`](spatial_imc/graph_ml/edge_pruner.py)): Builds a geometrically verified retrieval graph (`DINOv2 + ALIKED + LightGlue`), prunes cross-scene false edges via Leave-One-Dataset-Out (LODO) scoring, and cuts weak doppelganger bridges with Tarjan's algorithm.
   - **CGRSB — Confidence-Guided Recursive Spectral Bisection** ([`cgrsb.py`](spatial_imc/foundation/cgrsb.py)): Uses `DA3`'s internal geometric confidence as an unsupervised purity check (`1.0–1.5` when mixed vs. `3.0–4.7` when pure). Low-confidence clusters are bisected via the Fiedler eigenvector of the normalized Laplacian and accepted iff weighted confidence rises by `>= 1.12×`. On `ETs`, confidence jumps **`1.495 → 3.908` (`2.61×`)**, yielding a `100%` pure `[10, 9]` + `3` outliers split with zero hand-tuned thresholds.
   - **Topology-Routed Reconstruction** ([`da3_reconstructor.py`](spatial_imc/foundation/da3_reconstructor.py)): Textured clusters run sparse Bundle Adjustment followed by pose-conditioned `DA3` dense lifting (`0.29°` accuracy + `12×–68×` denser RGB geometry); collapsed textureless clusters fall back to unposed `DA3`.

![CGRSB Spectral Bisection on ETs](docs/assets/cgrsb_visual_proof.png)

![Spatial-IMC System Architecture](docs/assets/architecture_v35_pipeline.png)

---

## Benchmark Results

### 4-Generation Comparison (RTX 5070 Ti, 504px GPU, Official IMC25 Metric)

| Method | 4-Scene Mean IMC25 | Clusterness | `RRA@5°` | Med. Rot Err | Dense Points | GPU Time |
|---|---:|---:|---:|---:|---:|---:|
| Gen 1 (2016) · COLMAP SIFT | `41.92` (`stairs = 0.00`) | `92.2%` | `48.3%` | — | `3,000` | `74.6s` |
| Gen 2 (2023) · DINOv2 + ALIKED + LightGlue | `43.80` (`stairs = 0.00`) | `78.4%` | `60.0%` | — | `5,029` | `71.5s` |
| Gen 3 (2026) · Naive `DA3-BASE` (`504px`) | `9.12` (mixed collapse) | `44.1%` | `28.3%` | `47.0°` | `60,000` | `10.2s` |
| Gen 4a (2026) · Graph-Partitioned `DA3` | `26.33` (`2.9×` vs Naive) | `78.4%` | `57.0%` | `6.23°` (`7.5×↓`) | `135,000` | `3.4s` |
| **Gen 4 Routed Hybrid (`Spatial-IMC`)** | **`47.17`** (`+5.25` vs COLMAP, 0 collapses) | **`78.4%`** | **`57.0%`** | **`0.29°–7.23°`** | **`135,000` (`26.8×↑`)** | **`13.7s`** |

![4-Generation Benchmark Chart](docs/assets/foundation_4gen_breakthrough.png)

<details>
<summary>Full 4-Generation Per-Scene Breakdown (ETs, stairs, haiper, theater+church)</summary>

<br/>

| Dataset (`N`) | Method | Official IMC25 | Clusterness | `RRA@5°` | `RRA@15°` | Med. Rot Err | 3D Points | GPU Time |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`ETs` (22)** | COLMAP SIFT | `64.94` | `100.0%` | `100.0%` | `100.0%` | `0.33°` | `1,974` | `6.3s` |
| | ALIKED + LightGlue | `59.46` (`70.00`\*) | `100.0%` | `100.0%` | `100.0%` | `0.29°` | `1,769` | `11.4s` |
| | Naive `DA3-BASE` (504px) | `0.00` | `43.2%` | `51.9%` | `77.8%` | `4.63°` | `60,000` | `1.8s` |
| | Graph-Part `DA3-BASE` (504px) | `20.69` | `100.0%` | `100.0%` | `100.0%` | `0.94°` | `120,000` | `1.4s` |
| | **Hybrid `BA + DA3` Lift** | **`59.46` / `70.00`**\* | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`0.29°`** | **`120,000`** | **`1.3s`** |
| **`stairs` (51)** | COLMAP SIFT | `0.00` | `100.0%` | `0.0%` | `0.0%` | — | `0` | `17.4s` |
| | ALIKED + LightGlue | `0.00` | `50.0%` | `0.0%` | `0.2%` | `28.44°` | `763` | `50.4s` |
| | Naive `DA3-BASE` (504px) | `12.62` | `50.0%` | `13.5%` | `29.8%` | `85.07°` | `60,000` | `4.8s` |
| | **Graph-Part `DA3-BASE` (504px)** | **`13.46`** | `50.0%` | `10.6%` | `21.1%` | **`7.23°`** | **`180,000`** | **`3.5s`** |
| **`haiper` (54)** | COLMAP SIFT | `58.30` | `68.9%` | `76.2%` | `76.2%` | `0.22°` | `5,122` | `123.5s` |
| | ALIKED + LightGlue | `60.82` | `63.5%` | `94.6%` | `94.6%` | `0.32°` | `7,483` | `64.2s` |
| | Naive `DA3-BASE` (504px) | `8.70` | `33.3%` | `40.0%` | `64.4%` | `27.62°` | `60,000` | `4.6s` |
| | Graph-Part `DA3-BASE` (504px) | `28.46` | `63.5%` | `96.9%` | `100.0%` | `2.46°` | `120,000` | `4.1s` |
| | **Hybrid `BA + DA3` Lift** | **`60.82`** | `63.5%` | **`94.6%`** | **`94.6%`** | **`0.32°`** | **`120,000`** | **`4.0s`** |
| **`theater+church` (76)** | COLMAP SIFT | `44.44` | `100.0%` | `17.0%` | `17.0%` | `0.41°` | `4,905` | `151.2s` |
| | ALIKED + LightGlue | `54.92` | `100.0%` | `45.2%` | `54.4%` | `5.96°` | `10,102` | `160.0s` |
| | Naive `DA3-BASE` (504px) | `15.15` | `50.0%` | `7.7%` | `24.0%` | `70.64°` | `60,000` | `29.4s` |
| | Graph-Part `DA3-BASE` (504px) | `42.70` | `100.0%` | `20.6%` | `51.1%` | `14.28°` | `120,000` | `4.7s` |
| | **Hybrid `BA + DA3` Lift** | **`54.92`** | **`100.0%`** | `45.2%` | `54.4%` | `5.96°` | **`120,000`** | **`4.6s`** |

*\*Confidence-gated SIFT+LightGlue (`min_score=0.50`, [E03](experiments/E03_sift_lightglue_gated_050.json)) reaches `70.00` on `ETs`, whereas ungated `min_score=0.10` ([E02](experiments/E02_sift_lightglue_naive_010.json)) drops to `36.59`.*

</details>

### Full 13-Dataset Multi-Scene Benchmark (1,945 Real Images, RTX 5070 Ti)

Across all 13 IMC25 multi-scene datasets (**1,945 real photos**, **19,986 verified graph edges**), `DINOv2 + ALIKED + LightGlue` raises macro IMC25 from **`51.55` → `60.11` (`+8.56`)** while running **`4.2×` faster** (`4.18h → 1.00h`). Routing textureless `stairs` through `DA3` (`504px`) brings the 13-scene macro mean to **`61.15` (`+9.60` over COLMAP SIFT)**. Our strict 13-fold LODO Edge Pruner (`models/edge_pruner_lodo.json`, `ROC-AUC = 0.8392`, `PR-AUC = 0.9885`) yields large gains on contaminated multi-scene graphs (`fbk_vineyard`: `39.99 → 57.22`, `theater+church`: `54.92 → 63.41`), while its domain-shift drop on `lizard_pond` (`61.77 → 39.63` at fixed `p=0.50`) empirically explains why `CGRSB` verifies every split via `DA3` confidence instead of a fixed threshold ([`E05`](experiments/E05_cluster_13scenes_lodo.json)).

![Full 13-Dataset IMC25 Benchmark and LODO Edge Pruner Audit](docs/assets/cluster_13scenes_lodo.png)

<details>
<summary>Full 13-Dataset Table (1,945 Real Images · COLMAP SIFT vs. ALIKED+LG vs. LODO Pruner)</summary>

<br/>

| Dataset | Imgs | COLMAP SIFT | DINOv2 + ALIKED + LG | + LODO Pruner | Reg. Views (ALG) | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `ETs` | 22 | `64.94` | `59.46` (`70.00` gated) | `57.53` | `19 / 22` | `0.6×` |
| `stairs` | 51 | `0.00` | `0.00` → **`13.46` (DA3)** | `1.10` | `40 / 51` (DA3) | `5.0×` (DA3) |
| `imc2023_haiper` | 54 | `58.30` | **`60.82`** | `60.21` | `54 / 54` | `1.9×` |
| `imc2023_theather_imc2024_church` | 76 | `44.44` | `54.92` | **`63.41` (`+8.49`)** | `74 / 76` | `1.0×` |
| `imc2024_dioscuri_baalshamin` | 138 | `68.49` | **`76.04`** | `72.00` | `129 / 138` | `3.1×` |
| `fbk_vineyard` | 163 | `0.64` | `39.99` | **`57.22` (`+17.23`)** | `160 / 163` | `1.5×` |
| `pt_piazzasanmarco_grandplace` | 168 | `80.99` | **`84.18`** | `83.97` | `167 / 168` | `3.9×` |
| `amy_gardens` | 200 | `8.74` | **`23.12`** | `19.68` | `143 / 200` | `6.8×` |
| `pt_stpeters_stpauls` | 200 | `84.52` | **`88.90`** | `88.83` | `200 / 200` | `2.6×` |
| `imc2023_heritage` | 209 | `76.44` | `54.64` | `54.64` | `121 / 209` | `4.1×` |
| `imc2024_lizard_pond` | 214 | `14.65` | **`61.77` (`+47.12`)** | `39.63` | `154 / 214` | **`10.9×`** |
| `pt_brandenburg_british_buckingham` | 225 | `80.50` | `86.54` | **`86.84`** | `224 / 225` | `6.8×` |
| `pt_sacrecoeur_trevi_tajmahal` | 225 | `87.43` | **`91.05`** | **`91.05`** | `225 / 225` | `5.4×` |
| **13-Scene Macro Mean** | **1,945** | **`51.55`** (`4.18h`) | **`60.11` (`61.15` w/ DA3)** | `59.70` | — | **`4.2×` faster** |

</details>

---

## Systems Profiling (GPU Latency & Peak VRAM Scaling)

Measured on RTX 5070 Ti (`12 GB` VRAM, CUDA 12.8, `DA3-BASE 504px`, end-to-end inference + `.ply` export; raw log in [`benchmarks/system_profile.json`](benchmarks/system_profile.json), served at `GET /api/system/profile`):
- **Cold model load:** `3.30s` · **Throughput:** `10.0–11.1 imgs/sec` across `16–76` views.
- **Graph partitioning bounds GPU memory:** splitting `76` mixed photos into two pure clusters (`38 + 38`) reduces peak VRAM from **`4.83 GB → 3.34 GB` (`-31.0%`)** and lowers warm end-to-end runtime (`7.62s → 6.73s`; `29.4s → 4.6s` across uncropped multi-aspect landmarks).

![RTX 5070 Ti GPU Latency and Peak VRAM Scaling](docs/assets/system_profile_scaling.png)

---

## Web Service, Docker, `.PLY` Export & Quickstart

`spatial-imc` includes a FastAPI web service ([`spatial_imc/web/server.py`](spatial_imc/web/server.py)) that accepts uploaded photos via `POST /api/reconstruct`, runs reconstruction asynchronously, and returns downloadable `.ply` point clouds and `cameras.json`. Verified end-to-end on 4 real `ETs` photos: `1.48s` `DA3` GPU forward pass (`7.56s` total HTTP round-trip) → valid `2.34 MB` / `60,000`-vertex `.ply`.

```bash
pip install -e ".[web]"
python -m unittest discover -s tests -v     # 40/40 unit tests
spatial-imc check-specs                     # 5/5 experiment ledgers
spatial-imc serve --host 127.0.0.1 --port 8080
```

<details>
<summary>Project Structure & References</summary>

<br/>

```text
spatial-imc/
├── spatial_imc/
│   ├── foundation/
│   │   ├── da3_reconstructor.py        # Depth Anything 3 unposed & pose-conditioned dense lift + .PLY export
│   │   ├── cgrsb.py                    # Confidence-Guided Recursive Spectral Bisection
│   │   └── hybrid_pipeline.py          # Tarjan weak-bridge partitioner & topology router
│   ├── graph_ml/edge_pruner.py         # LODO calibrated match-graph edge pruner
│   ├── matching/                       # ALIKED & confidence-gated LightGlue matchers
│   ├── retrieval/dinov2_retriever.py   # DINOv2 top-K visual retrieval
│   ├── reconstruction/                 # Cluster benchmark, ablation runner & .PLY exporter
│   ├── web/server.py                   # FastAPI reconstruction service & 3D web frontend
│   └── cli.py                          # CLI: serve | check-specs | reconstruct
├── docs/                               # GitHub Pages interactive 3D showcase (index.html) & visual assets
├── experiments/                        # Machine-checked experiment ledgers (E01–E04)
├── benchmarks/                         # Saved 4-generation GPU and cluster evaluation logs
└── tests/                              # 40 unit & API contract tests
```

- **Depth Anything 3** (ByteDance-Seed, ICLR 2026) — [`da3_reconstructor.py`](spatial_imc/foundation/da3_reconstructor.py)
- **VGGT** (Wang et al., CVPR 2025) — `RRA@5°/15°` relative pose evaluation
- **LightGlue & ALIKED** (ICCV 2023 / TCSVT 2023) — [`aliked_matcher.py`](spatial_imc/matching/aliked_matcher.py), [`lightglue_matcher.py`](spatial_imc/matching/lightglue_matcher.py)
- **COLMAP** (Schönberger & Frahm, CVPR 2016) — [`cluster_benchmark.py`](spatial_imc/reconstruction/cluster_benchmark.py)

</details>
