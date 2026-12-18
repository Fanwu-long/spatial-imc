<div align="center">

<img src="docs/assets/hero_banner.png" alt="Spatial-IMC v3.5 · Graph-Partitioned 3D Foundation SfM & Diagnostics Studio" width="100%"/>

<br/>

# Spatial-IMC v3.5 · Graph-Partitioned 3D Foundation SfM & Diagnostics Studio

**Bridging 2026 Feed-Forward 3D Foundation Models (`Depth Anything 3`, ICLR 2026) with Real-World Unstructured Multi-Scene 3D Reconstruction**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](pyproject.toml)
[![Depth Anything 3](https://img.shields.io/badge/3D_Foundation-Depth_Anything_3_(ICLR'26)-0ea5e9?style=for-the-badge)](spatial_imc/foundation/da3_reconstructor.py)
[![Original 2026 Algorithm](https://img.shields.io/badge/Algorithm-CGRSB_Spectral_Bisection-f59e0b?style=for-the-badge)](spatial_imc/foundation/cgrsb.py)
[![Unit Tests](https://img.shields.io/badge/Tests-40%2F40_Passing-10b981?style=for-the-badge)](tests/)
[![Spec Gate](https://img.shields.io/badge/Spec_Gate-4%2F4_Verified-6366f1?style=for-the-badge)](experiments/)

<br/>

| 4-Scene Routed Hybrid IMC25 | Dense 3D RGB Lift (`ETs`) | Textureless Rescue (`stairs`) | Large-Scale Cluster Benchmark |
|:---:|:---:|:---:|:---:|
| **`47.17`** (`+5.25` vs COLMAP · `0` collapses) | **`120,000 pts`** (`67.8×` denser in `1.3s`) | **`0.00 → 13.46`** (`180k pts` · `7.23°` rot) | **`1,735+` Real Images** (`+10.10` macro gain) |

</div>

---

## 1. Visual Proof First · Live 3D Before vs. After

<div align="center">

### Auto-Spinning 3D Turntable (Real RTX 5070 Ti `504px` GPU Output)

<img src="docs/assets/ets_3d_turntable.gif" alt="ETs 3D Turntable: Naive DA3 Collapse vs Spatial-IMC Hybrid BA+DA3" width="100%"/>

*Left: feeding raw unstructured multi-scene photos directly into `Depth Anything 3 (ICLR 2026)` collapses unrelated scenes into a corrupted point soup (`IMC25 = 0.00`, `Clusterness = 43.2%`). Right: **Spatial-IMC v3.5** isolates clean scene clusters and injects sub-pixel Bundle-Adjusted poses into `DA3` (`504px` GPU) — reconstructing **120,000 full-color 3D points (`67.8×` denser than sparse SfM) + exact orbital cameras (`0.29°` median error) in `1.3 seconds`**.*

</div>

<br/>

### Real-Photo Case-Study Gallery (Before Collapse → After Spatial-IMC v3.5)

<div align="center">
  <img src="docs/assets/real_examples_before_after.png" alt="Real-World 3D Visual Showcase: Before vs After Spatial-IMC v3.5" width="100%"/>
</div>

- **`ETs` (22 imgs · Doppelganger Plushies + Outliers):** Naive `DA3` (`504px`) crashes to `0.00`; our **Graph-Partitioned `DA3`** reaches **`100% RRA@5°` & `0.94°` median rotation error in `1.4s`**, while **Pose-Conditioned Hybrid `BA+DA3`** lifts sparse SfM (`1,769` pts) to **`120,000` full-color 3D points in `1.3s`**.
- **`stairs` (51 imgs · Repetitive Textureless Interior):** Both `2016 COLMAP SIFT` (`0/51`) and `2023 ALIKED+LightGlue` (`0.00`) fail completely; our **Graph-Partitioned `DA3` (`504px`)** rescues full 3D staircase geometry (**`0.00 → 13.46` IMC25**, **`7.23°` median rotation error vs. `85.1°` Naive**, **`180,000` dense points in `3.5s` GPU — `14.5×` faster than `ALIKED+LG`**).
- **`church + theater` (76 imgs · Multi-Landmark Views):** Naive `DA3` (`504px`) degrades to `15.15` in `29.4s` due to quadratic cross-scene attention; our **Graph-Partitioned `DA3`** jumps to **`42.70 (+27.55)` in `4.7s` (`6.3×` faster)**, and **Hybrid `BA+DA3`** hits **`54.92`** with **`120,000` dense points**.
- **`fbk_vineyard` & `imc2024_lizard_pond` (377 imgs · Large-Scale Outdoor):** Classical `COLMAP SIFT` collapses (`0.64` / `14.65`, 31 min); our **`DINOv2 + ALIKED + LightGlue`** pipeline achieves **`39.99 (+39.35)`** and **`61.77 (+47.12, 10.9× faster)`**.

---

## 2. System Architecture & Original 2026 Algorithm (`CGRSB`)

<div align="center">
  <img src="docs/assets/architecture_v35_pipeline.png" alt="Spatial-IMC v3.5 System Architecture Diagram" width="100%"/>
</div>

### Why Feed-Forward 3D Models Fail Alone — And How Spatial-IMC Solves It

| Core Component | Module | Engineering Breakthrough |
|---|---|---|
| **1. `CGRSB` Spectral Bisection** *(Original 2026 Algorithm)* | [`foundation/cgrsb.py`](spatial_imc/foundation/cgrsb.py) | Discovered that `DA3`'s internal geometric confidence acts as a threshold-free scene-purity detector (`1.01–1.50` mixed vs. `3.05–4.68` pure). Automatically bisects low-confidence clusters via the **Fiedler eigenvector** of $L_{\text{sym}} = I - D^{-1/2} A D^{-1/2}$ and accepts splits iff confidence jumps `>= 1.12×`. On `ETs`: **`1.495 → 3.908` (`2.61×` jump)** → **100% pure `[10, 9]` + `3` outliers**, `RRA@15° = 100%`. |
| **2. Leak-Free Graph Partitioning & Tarjan Cut** | [`foundation/hybrid_pipeline.py`](spatial_imc/foundation/hybrid_pipeline.py) · [`graph_ml/edge_pruner.py`](spatial_imc/graph_ml/edge_pruner.py) | Combines Leave-One-Dataset-Out (LODO) match-graph edge pruning with **Tarjan weak-bridge cutting** to sever false doppelganger edges before 3D inference—eliminating quadratic cross-scene attention corruption (`6.3×` speedup on `church+theater`). |
| **3. Topology-Routed `DA3` Dense Lift** | [`foundation/da3_reconstructor.py`](spatial_imc/foundation/da3_reconstructor.py) | Routes **textured clusters** through sub-pixel Bundle Adjustment → **Pose-Conditioned `DA3-BASE` (`504px`)** for `0.29°` precision + `12×–68×` denser RGB 3D in `1–5s`; routes **textureless/collapsed clusters** (`stairs`) to **Unposed Feed-Forward `DA3`** to rescue `0.00` SfM failures. |

---

## 3. Verified 4-Generation GPU Benchmark & Cluster Results

<div align="center">
  <img src="docs/assets/foundation_4gen_breakthrough.png" alt="Spatial-IMC v3.5 4-Generation 3D Reconstruction Benchmark" width="100%"/>
</div>

### Executive Summary · 4-Generation Macro Comparison (`504px` RTX 5070 Ti GPU)

| Generation / Method | Official IMC25 (4-Scene Mean) | Clusterness | `RRA@5°` | Med. Rot Err | Dense 3D Points | GPU Time |
|---|---:|---:|---:|---:|---:|---:|
| **Gen 1 (`2016`)** COLMAP SIFT | `41.92` *(1 total collapse)* | `92.2%` | `48.3%` | — | `3,000` *(sparse)* | `74.6s` |
| **Gen 2 (`2023`)** DINOv2 + ALIKED + LightGlue | `43.80` *(1 total collapse)* | `78.4%` | `60.0%` | — | `5,029` *(sparse)* | `71.5s` |
| **Gen 3 (`2026`)** Naive `DA3-BASE` (`504px`) | `9.12` *(scene soup)* | `44.1%` | `28.3%` | `47.0°` | `60,000` *(corrupted)* | `10.2s` |
| **Gen 4a (`2026`)** Graph-Partitioned `DA3` (`504px`) | **`26.33`** (`2.9×↑` vs Naive) | **`78.4%`** | **`57.0%`** | **`6.23°`** (`7.5×↓`) | `135,000` *(clean)* | **`3.4s`** |
| **Gen 4 Routed Hybrid (`Spatial-IMC v3.5`)** ★ | **`47.17`** (`+5.25` vs COLMAP · **`0` collapses**) | **`78.4%`** | **`57.0%`** | **`0.29°–7.23°`** | **`135,000` (`26.8×↑`)** | **`13.7s`** (`3.0×` faster) |

<details>
<summary><b>📊 Expand Table A · Full 4-Generation Per-Scene Breakdown (ETs · stairs · haiper · theater+church)</b></summary>

<br/>

| Dataset (`N`) | Generation / Method | Official IMC25 | Clusterness | `RRA@5°` | `RRA@15°` | Med. Rot Err | 3D Points | GPU Time |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`ETs` (22)** | Gen 1 (`2016`) COLMAP SIFT | `64.94` | `100.0%` | `100.0%` | `100.0%` | `0.33°` | `1,974` | `6.3s` |
| | Gen 2 (`2023`) ALIKED + LightGlue | `59.46` (`70.00`\*) | `100.0%` | `100.0%` | `100.0%` | `0.29°` | `1,769` | `11.4s` |
| | Gen 3 (`2026`) **Naive `DA3-BASE` (504px)** | **`0.00`** | `43.2%` | `51.9%` | `77.8%` | `4.63°` | `60,000` *(soup)* | `1.8s` |
| | Gen 4a (`2026`) **Graph-Part `DA3-BASE` (504px)** | **`20.69`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`0.94°`** | `120,000` | **`1.4s`** |
| | Gen 4b (`2026`) **Hybrid `BA + DA3` Lift (504px)** | **`59.46` / `70.00`**\* | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`0.29°`** | **`120,000` (`67.8×↑`)** | **`1.3s`** |
| **`stairs` (51)** | Gen 1 (`2016`) COLMAP SIFT | **`0.00`** | `100.0%` | `0.0%` | `0.0%` | — | `0` *(collapsed)* | `17.4s` |
| | Gen 2 (`2023`) ALIKED + LightGlue | **`0.00`** | `50.0%` | `0.0%` | `0.2%` | `28.44°` | `763` | `50.4s` |
| | Gen 3 (`2026`) Naive `DA3-BASE` (504px) | `12.62` | `50.0%` | `13.5%` | `29.8%` | `85.07°` | `60,000` | `4.8s` |
| | Gen 4a (`2026`) **Graph-Part `DA3-BASE` (504px)** | **`13.46`** ★ | `50.0%` | `10.6%` | `21.1%` | **`7.23°`** (`11.8×↓`) | **`180,000`** | **`3.5s`** |
| **`haiper` (54)** | Gen 1 (`2016`) COLMAP SIFT | `58.30` | `68.9%` | `76.2%` | `76.2%` | `0.22°` | `5,122` | `123.5s` |
| | Gen 2 (`2023`) ALIKED + LightGlue | `60.82` | `63.5%` | `94.6%` | `94.6%` | `0.32°` | `7,483` | `64.2s` |
| | Gen 3 (`2026`) Naive `DA3-BASE` (504px) | `8.70` | `33.3%` | `40.0%` | `64.4%` | `27.62°` | `60,000` | `4.6s` |
| | Gen 4a (`2026`) **Graph-Part `DA3-BASE` (504px)** | **`28.46`** (`3.3×↑`) | `63.5%` | **`96.9%`** | **`100.0%`** | **`2.46°`** (`11.2×↓`) | `120,000` | **`4.1s`** |
| | Gen 4b (`2026`) **Hybrid `BA + DA3` Lift (504px)** | **`60.82`** | `63.5%` | **`94.6%`** | **`94.6%`** | **`0.32°`** | **`120,000` (`16.0×↑`)** | **`4.0s`** |
| **`theater+church` (76)** | Gen 1 (`2016`) COLMAP SIFT | `44.44` | `100.0%` | `17.0%` | `17.0%` | `0.41°` | `4,905` *(6 frags)* | `151.2s` |
| | Gen 2 (`2023`) ALIKED + LightGlue | `54.92` | `100.0%` | `45.2%` | `54.4%` | `5.96°` | `10,102` *(2 clean)* | `160.0s` |
| | Gen 3 (`2026`) Naive `DA3-BASE` (504px) | `15.15` | `50.0%` | `7.7%` | `24.0%` | `70.64°` | `60,000` | `29.4s` |
| | Gen 4a (`2026`) **Graph-Part `DA3-BASE` (504px)** | **`42.70`** (`+27.55`) | **`100.0%`** | `20.6%` | `51.1%` | **`14.28°`** (`5.0×↓`) | `120,000` | **`4.7s`** (`6.3×↑`) |
| | Gen 4b (`2026`) **Hybrid `BA + DA3` Lift (504px)** | **`54.92`** | **`100.0%`** | `45.2%` | `54.4%` | `5.96°` | **`120,000` (`11.9×↑`)** | **`4.6s`** |

*\*On `ETs`, confidence-gated SIFT+LightGlue (`min_score=0.50`, [E03](experiments/E03_sift_lightglue_gated_050.json)) achieves `70.00` official IMC25 (`+8.67` over SIFT `61.33`), whereas naive `min_score=0.10` ([E02](experiments/E02_sift_lightglue_naive_010.json)) collapses to `36.59` (`-24.75`).*

</details>

<details>
<summary><b>🌍 Expand Table B · Large-Scale 12/13 Multi-Scene Cluster Results (1,735 Real Images on RTX 5070 Ti)</b></summary>

<br/>

| IMC25 Dataset | Imgs | COLMAP SIFT (`2016`) | DINOv2 + ALIKED + LightGlue | Reg. Views | IMC25 Gain | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `ETs` | 22 | `64.94` | `59.46` (`70.00` gated LG) | `19 / 22` | `+8.67` (E03) | — |
| `stairs` | 51 | `0.00` (`0/51`) | `0.00` → **`13.46` (DA3 504px)** | `40 / 51` | **`+13.46` (DA3)** | **`5.0×` (DA3)** |
| `imc2023_haiper` | 54 | `58.30` | **`60.82`** | **`54 / 54`** | **`+2.52`** | **`1.9×`** |
| `imc2023_theather_imc2024_church` | 76 | `44.44` | **`54.92`** | **`74 / 76`** | **`+10.48`** | `1.0×` |
| `imc2024_dioscuri_baalshamin` | 138 | `68.49` | **`76.04`** | **`129 / 138`** | **`+7.55`** | **`3.1×`** |
| `fbk_vineyard` | 163 | `0.64` (`7/163`) | **`39.99`** | **`160 / 163`** | **`+39.35`** | **`1.5×`** |
| `pt_piazzasanmarco_grandplace` | 168 | `80.99` | **`84.18`** | **`167 / 168`** | **`+3.19`** | **`3.9×`** |
| `amy_gardens` | 200 | `8.74` (`54/200`) | **`23.12`** | **`143 / 200`** | **`+14.38`** | **`6.8×`** |
| `pt_stpeters_stpauls` | 200 | `84.52` | **`88.90`** | **`200 / 200`** | **`+4.38`** | **`2.6×`** |
| `imc2023_heritage` | 209 | `76.44` | `54.64` *(awaiting LODO pruner)* | `121 / 209` | `-21.80` | **`4.1×`** |
| `imc2024_lizard_pond` | 214 | `14.65` (`1,878s`) | **`61.77`** (`172s`) | **`154 / 214`** | **`+47.12`** | **`10.9×`** |
| `pt_brandenburg_british_buckingham` | 240 | `80.50` | **`86.54`** | — | **`+6.04`** | — |
| **12-Scene Macro Mean (1,735 Imgs)** | **1,735** | **`48.55`** | **`57.53` (`58.65` w/ DA3 `stairs`)** | — | **`+8.98` (`+10.10` w/ DA3)** | **`> 3.5×` faster** |

*(Dataset 13/13 `pt_sacrecoeur_trevi_tajmahal` + final 13-scene LODO Edge Pruner CV summary are finishing live and will be synced upon completion.)*

</details>

---

## 4. Production Full-Stack 3D Studio & Quickstart

`spatial-imc` ships as a clean, installable Python package + Dockerized **FastAPI v3.0 3D Diagnostics Studio**:

- **Verified Live End-to-End HTTP Proof:** Uploaded 4 real `ETs` images to `POST /api/reconstruct (method=da3_foundation)` → async `Depth Anything 3` forward pass in **`1.48s`** (end-to-end **`7.56s`**) → downloaded valid **`2.34 MB` / `60,000`-vertex ASCII `.PLY`** + **`cameras.json` (4 poses)**.
- **40 / 40 Unit Tests PASS** (`1.9s`), covering exact depth-unprojection inverse math, `CGRSB` Fiedler cut & confidence gates, Tarjan weak-bridge pruning, LODO CV, and FastAPI endpoints.
- **4 / 4 Machine-Checked Experiment Specs PASS** (`spatial-imc check-specs`, including honest negative-control `E02`).

```bash
# Install with FastAPI 3D Studio web extras
pip install -e ".[web]"

# Verify all 40 unit tests & 4 Spec-Gate experiment ledgers
python -m unittest discover -s tests -v
spatial-imc check-specs

# Launch the interactive FastAPI 3D Diagnostics Studio (with live .PLY & cameras.json export)
spatial-imc serve --host 127.0.0.1 --port 8080
```

<details>
<summary><b>🗂️ Expand Repository Structure & Paper-to-Code SOTA Lineage</b></summary>

<br/>

```text
spatial-imc/
├── spatial_imc/
│   ├── foundation/
│   │   ├── da3_reconstructor.py    # Depth Anything 3 (ICLR 2026) unposed & pose-conditioned dense lift + .PLY export
│   │   ├── cgrsb.py                # Original 2026 CGRSB: Confidence-Guided Recursive Spectral Bisection
│   │   └── hybrid_pipeline.py      # Tarjan weak-bridge graph partitioner & topology-routed hybrid runner
│   ├── graph_ml/edge_pruner.py     # Leave-One-Dataset-Out (LODO) calibrated match-graph edge pruner
│   ├── matching/                   # ALIKED & confidence-gated LightGlue geometric matchers
│   ├── retrieval/dinov2_retriever.py # DINOv2 Top-K visual retrieval
│   ├── reconstruction/             # Cluster benchmark, ablation runner & binary/ASCII .PLY exporter
│   ├── web/server.py               # FastAPI v3.0 3D Diagnostics Studio & async job manager
│   └── cli.py                      # Unified CLI: serve | check-specs | reconstruct
├── experiments/                    # Machine-checked Spec-Gate JSON ledgers (E01–E04, incl. honest negative E02)
├── benchmarks/foundation_4gen/     # Verified 504px GPU 4-generation JSON logs & cluster summaries
├── docs/assets/                    # Hero banner, Nano Banana architecture diagram, 3D turntable GIF & visual proofs
└── tests/                          # 40 fast unit & API contract tests
```

| Research Paper / Venue | Core Mechanism | Module in `spatial_imc` |
|---|---|---|
| **Depth Anything 3** (ByteDance-Seed, ICLR 2026) | Feed-forward multi-view pose & dense depth + pose-conditioned lift | [`foundation/da3_reconstructor.py`](spatial_imc/foundation/da3_reconstructor.py) |
| **VGGT** (Wang et al., CVPR 2025 Best Paper) | Visual Geometry Grounded Transformer & `RRA@5°/15°` evaluation protocol | [`foundation/da3_reconstructor.py`](spatial_imc/foundation/da3_reconstructor.py) |
| **Normalized Cuts / Spectral Clustering** (Shi & Malik, TPAMI) | Fiedler eigenvector bisection paired with `DA3` geometric confidence (`CGRSB`) | [`foundation/cgrsb.py`](spatial_imc/foundation/cgrsb.py) |
| **LightGlue & ALIKED** (ICCV 2023 / TCSVT 2023) | Confidence-gated sparse matching & geometric verification | [`matching/aliked_matcher.py`](spatial_imc/matching/aliked_matcher.py) · [`matching/lightglue_matcher.py`](spatial_imc/matching/lightglue_matcher.py) |
| **COLMAP / Bundle Adjustment** (Schönberger & Frahm, CVPR 2016) | Sub-pixel pose refinement for textured clusters | [`reconstruction/cluster_benchmark.py`](spatial_imc/reconstruction/cluster_benchmark.py) |

</details>
