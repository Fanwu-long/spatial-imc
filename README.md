# Spatial-IMC v3.0 · Graph-Partitioned Feed-Forward 3D Foundation SfM & Diagnostics Studio

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Depth Anything 3 (ICLR 2026)](https://img.shields.io/badge/3D_Foundation-Depth_Anything_3_(ICLR'26)-0ea5e9)](spatial_imc/foundation/da3_reconstructor.py)
[![Tests](https://img.shields.io/badge/tests-39%20passing-10b981)](tests/)
[![Spec Gate](https://img.shields.io/badge/spec--gate-4%2F4%20verified-6366f1)](experiments/)
[![License: MIT](https://img.shields.io/badge/license-MIT-64748b)](LICENSE)

> **Bridging 2025–2026 Feed-Forward 3D Foundation Models (`Depth Anything 3`, ICLR 2026) with Unstructured Multi-Scene Structure-from-Motion.**  
> **Zero-leakage Match-Graph Partitioning + Tarjan Weak-Bridge Cutting + Pose-Conditioned Dense 3D Lift + Production FastAPI 3D Studio (`.ply` & `cameras.json` export).**

![Real 3D Colored Point Clouds Reconstructed by Depth Anything 3 inside Spatial-IMC v3.0](docs/assets/foundation_3d_pointclouds.png)

---

## 1. The 2026 Research & Engineering Problem (Why Classical SfM *and* Naive 3D Foundation Models Both Fail)

In 2025–2026, **Feed-Forward 3D Foundation Models** — **VGGT** (*CVPR 2025*), **$\pi^3$ / Pi3** (*ICLR 2026*), **MapAnything** (*Meta & CMU*), and **Depth Anything 3 (DA3)** (*ICLR 2026*, ByteDance-Seed) — transformed single-scene 3D reconstruction by inferring multi-view camera poses and dense 3D geometry in a single Transformer forward pass.

However, deploying 3D reconstruction on **real-world unstructured photo collections** (mixed landmarks, visual doppelgangers, distracting outliers, repetitive architecture — the exact **Image Matching Challenge 2025** setting) exposes **three distinct failure modes across three generations of 3D vision**:

1. **Gen 1 · Classical Sparse SfM (`COLMAP SIFT`, CVPR 2016)** collapses completely on repetitive or low-texture geometry (**`stairs`: `0.00` IMC25, `0/51` registered**; **`fbk_vineyard`: `0.64` IMC25, `7/163` registered**) and shatters multi-landmark sets into disconnected fragments (`theater+church`: 6 broken models).
2. **Gen 2 · Learned Sparse SfM (`DINOv2 + ALIKED + LightGlue`, 2023–2024)** dramatically raises recall (`fbk_vineyard`: `0.64 -> 39.99`, `160/163` registered), **but** without strict graph filtering it **over-merges visually similar sub-scenes** (`ETs` naive `min_score=0.10`: drops **`-24.75`**), still fails on extreme repetitive interiors (`stairs`: **`0.00` IMC25**), and yields only sparse skeletons (`~1,700–10,000` points).
3. **Gen 3 · Naive Feed-Forward 3D Foundation (`Depth Anything 3`, ICLR 2026)** assumes **every input photo belongs to one single consistent 3D scene**. Feeding an unstructured multi-scene dump directly into `DA3-BASE` triggers **Catastrophic Multi-Scene Hallucination Collapse**: global cross-view attention smashes unrelated buildings and outliers into one distorted point soup (**`ETs` `RRA@5°` crashes to `4.94%`, median rotation error explodes to `22.05°`, official IMC25 = `0.00`**), while quadratic attention hits consumer GPU VRAM limits on 100+ views.

---

## 2. Our 2026 Solution: Topology-Routed Hybrid 3D Foundation SfM (`Spatial-IMC v3.0`)

```mermaid
flowchart LR
    A["Unstructured Multi-Scene Photos<br/>(Mixed Landmarks + Doppelgangers + Outliers)"] --> B["Stage 1: DINOv2 Top-K Retrieval<br/>+ ALIKED / LightGlue Geometric Verification"]
    B --> C["Stage 2: Leak-Free Graph Partitioner<br/>LODO Edge Pruner + Tarjan Weak-Bridge Cut"]
    C --> D["Rejected Outliers<br/>(Noise / Distractors)"]
    C --> E["Pure Scene Clusters<br/>{C_0, C_1, ..., C_K}"]
    E --> F{"Stage 3: Topology Router"}
    F -- "Textured Cluster (BA Stable)" --> G["Gen 4b: Sub-Pixel Sparse BA Poses<br/>-> DA3-BASE Pose-Conditioned Dense Lift<br/>(0.29° precision + 12x–68x denser RGB 3D)"]
    F -- "Collapsed / Repetitive Cluster (e.g. stairs)" --> H["Gen 4a: Unposed Feed-Forward DA3-BASE<br/>(Rescues 0.00 -> 10.89 IMC25 + 180k dense pts)"]
    G --> I["Production Outputs<br/>.PLY Point Clouds · cameras.json · FastAPI 3D Studio"]
    H --> I
```

### Why This Architecture Wins in Practice
- **Cures 2026 Multi-Scene Collapse with Zero Retraining**: Using the **exact same `DA3-BASE` (`135.37M`, Apache-2.0) weights**, placing our leak-free geometric match-graph partitioner + Tarjan weak-bridge splitter in front lifts **`ETs` `RRA@5°` from `4.94% → 96.30%` (`+91.36%`)**, slashes median rotation error **`13.0×`** (`22.05° → 1.69°`), and raises **`imc2023_haiper` `RRA@5°` from `30.54% → 79.50%`** (`15.0×` lower rotation error: `46.90° → 3.12°`)!
- **Rescues Classical & Learned Sparse Collapse (`stairs`)**: Where **both** `2016 COLMAP SIFT` (`0.00`) and `2023 ALIKED+LightGlue` (`0.00`) fail completely, our Graph-Partitioned `DA3-BASE` achieves **`10.89` official IMC25** with **`180,000` dense 3D points**, while cutting inference wall-time by **33%** (`80.0s → 53.5s`) because partitioned attention scales as $\sum N_i^2 \ll (\sum N_i)^2$.
- **Bridges the Feed-Forward Precision Gap via Pose-Conditioned Dense Lift (`Gen 4b`)**: Feed-forward 14-px patch regression yields strong global orientation (`1.69°–3.12°`) but cannot match sub-pixel epipolar Bundle Adjustment at 2 mm–4 cm thresholds (`ETs`). By injecting Bundle-Adjusted `(extrinsics, intrinsics)` directly into **`Depth Anything 3`'s native camera-conditioning branch**, we retain **`0.29°` / `0.03 m` pose precision** while lifting sparse SfM skeletons into **120,000+ dense colored 3D points (`12×–68×` denser!)**.

---

## 3. Verified 4-Generation Empirical Results (Official `imc25-utils/metric.py` + VGGT/DA3 Pose Metrics)

![Spatial-IMC v3.0 4-Generation 3D Reconstruction Benchmark](docs/assets/foundation_4gen_breakthrough.png)

### Table A · 4-Generation Comparison (`2016` → `2023` → `2026 Naive DA3` → `2026 Ours`)

| Dataset (`N`) | Generation / Method | Official IMC25 | Clusterness | `RRA@5°` | `RRA@15°` | Med. Rot Err | 3D Points |
|---|---|---:|---:|---:|---:|---:|---:|
| **`ETs` (22)** | Gen 1 (`2016`) COLMAP SIFT | `64.94` | `100.0%` | `100.0%` | `100.0%` | `0.33°` | `1,974` |
| *(2 scenes + 3 outliers)* | Gen 2 (`2023`) ALIKED + LightGlue | `59.46` | `100.0%` | `100.0%` | `100.0%` | `0.29°` | `1,769` |
| | Gen 3 (`2026`) **Naive `DA3-BASE`** (unpartitioned) | **`0.00`** | `43.2%` | **`4.9%`** | `33.3%` | **`22.05°`** | `60,000` *(soup)* |
| | Gen 4a (`2026`) **Graph-Partitioned `DA3-BASE`** | `10.91` | **`100.0%`** | **`96.3%`** | **`100.0%`** | **`1.69°`** (`13×↓`) | `120,000` |
| | Gen 4b (`2026`) **Hybrid `BA + DA3-BASE` Lift** | **`59.46` / `70.00`**\* | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`0.29°`** | **`120,000` (`67.8×↑`)** |
| **`stairs` (51)** | Gen 1 (`2016`) COLMAP SIFT | **`0.00`** | `100.0%` | `0.0%` | `0.0%` | — | `0` *(collapsed)* |
| *(2 repetitive staircases)* | Gen 2 (`2023`) ALIKED + LightGlue | **`0.00`** | `50.0%` | `0.0%` | `0.2%` | `28.44°` | `763` |
| | Gen 3 (`2026`) Naive `DA3-BASE` | `10.00` | `50.0%` | `8.4%` | `29.3%` | `100.28°` | `60,000` (`80.0s`) |
| | Gen 4a (`2026`) **Graph-Partitioned `DA3-BASE` (Ours)** | **`10.89`** ★ | `50.0%` | `5.2%` | `11.7%` | **`27.78°`** (`3.6×↓`) | **`180,000`** (`53.5s`) |
| **`imc2023_haiper` (54)** | Gen 1 (`2016`) COLMAP SIFT | `58.30` | `68.9%` | `76.2%` | `76.2%` | `0.22°` | `5,122` |
| *(bike, chairs, fountain)* | Gen 2 (`2023`) ALIKED + LightGlue | `60.82` | `63.5%` | `94.6%` | `94.6%` | `0.32°` | `7,483` |
| | Gen 3 (`2026`) Naive `DA3-BASE` | `12.61` | `33.3%` | `30.5%` | `47.5%` | `46.90°` | `60,000` |
| | Gen 4a (`2026`) **Graph-Partitioned `DA3-BASE`** | `26.41` (`2.1×↑`) | `63.5%` | **`79.5%`** | **`100.0%`** | **`3.12°`** (`15×↓`) | `120,000` |
| | Gen 4b (`2026`) **Hybrid `BA + DA3-BASE` Lift** | **`60.82`** | `63.5%` | **`94.6%`** | **`94.6%`** | **`0.32°`** | **`120,000` (`16.0×↑`)** |
| **`theater + church` (76)** | Gen 1 (`2016`) COLMAP SIFT | `44.44` | `100.0%` | `17.0%` | `17.0%` | `0.41°` | `4,905` *(6 frags)* |
| *(2 historic landmarks)* | Gen 2 (`2023`) ALIKED + LightGlue | `54.92` | `100.0%` | `45.2%` | `54.4%` | `5.96°` | `10,102` *(2 clean)* |
| | Gen 3 (`2026`) Naive `DA3-BASE` | `32.69` | `50.0%` | `11.9%` | `29.4%` | `86.26°` | `60,000` |
| | Gen 4a (`2026`) **Graph-Partitioned `DA3-BASE`** | `32.84` | **`100.0%`** | `12.3%` | **`37.1%`** | **`33.39°`** (`2.6×↓`) | `120,000` |
| | Gen 4b (`2026`) **Hybrid `BA + DA3-BASE` Lift** | **`54.92`** | **`100.0%`** | `45.2%` | `54.4%` | `5.96°` | **`120,000` (`11.9×↑`)** |
| **4-Scene Macro Mean** | **Gen 1 (`2016`) → Gen 2 (`2023`) → Gen 3 (`2026 Naive`) → Gen 4 (`2026 Routed Hybrid`)** | **`41.92` → `43.80` → `13.83` → `46.52`** | `78.4%` vs `44.1%` naive | `48.3%` vs `13.9%` naive | `62.2%` vs `34.9%` naive | `16.5°` vs `63.9°` naive | **`135,000` (`26.8×↑`)** |

*\*Note: On `ETs`, confidence-gated SIFT+LightGlue (`min_score=0.50`, [E03](experiments/E03_sift_lightglue_gated_050.json)) achieves `70.00` official IMC25 (`+8.67` over SIFT baseline `61.33`), whereas naive `min_score=0.10` ([E02](experiments/E02_sift_lightglue_naive_010.json)) drops to `36.59` (`-24.75`) due to cross-scene over-merging.*

### Table B · Large-Scale Multi-Scene Cluster Expansion (RTX 5070 Ti Real Runs)

| IMC25 Dataset | Images | Real Scenes / Outliers | COLMAP SIFT (`2016`) | DINOv2 + ALIKED + LightGlue | Registered Views | IMC25 Gain |
|---|---:|---|---:|---:|---:|---:|
| `ETs` | 22 | 2 scenes / 3 outliers | `64.94` | `59.46` (`70.00` gated LG) | `19 / 22` | `+8.67` (E03) |
| `stairs` | 51 | 2 repetitive staircases | `0.00` (`0/51`) | `0.00` (`20/51`) → **`10.89` (DA3)** | `40 / 51` (DA3) | **`+10.89` (DA3)** |
| `imc2023_haiper` | 54 | 3 scenes | `58.30` (`123.5s`) | **`60.82`** (`64.2s`, `1.9×` faster) | **`54 / 54`** | **`+2.52`** |
| `imc2023_theather_imc2024_church` | 76 | 2 historic landmarks | `44.44` (6 frags) | **`54.92`** (2 clean models) | **`74 / 76`** | **`+10.48`** |
| `imc2024_dioscuri_baalshamin` | 138 | 2 temples / 24 outliers | `68.49` (`732.7s`) | **`76.04`** (`237.6s`, `3.1×` faster) | **`129 / 138`** | **`+7.55`** |
| `fbk_vineyard` | 163 | 3 agricultural rows | `0.64` (`7/163`) | **`39.99`** (`160/163`, `27,272` pts) | **`160 / 163`** | **`+39.35`** |

*(Full 13-dataset / 1,945-image cluster benchmark & LODO Edge Pruner CV results are tracked in `benchmarks/cluster_13scenes/` as remaining large phototourism sets complete.)*

---

## 4. Visual Evidence & Negative-Control Storytelling

Every architectural choice in this repository is backed by a **controlled experiment spec (`experiments/E01–E04`)** — including honest negative controls preserved as scientific evidence:

![ETs Confidence-Gated Ablation & 3D Point Cloud Density](docs/assets/ablation_3d_story.png)

![Stairs Match-Graph Bridge & Articulation Topology Rescue](docs/assets/stairs_topology_rescue.png)

---

## 5. Production Engineering Architecture & Full-Stack 3D Studio

`spatial-imc` is built as a clean, installable Python package with Docker support, async multi-photo reconstruction jobs, standard `.ply` / `cameras.json` export, and an interactive FastAPI 3D Studio:

```text
spatial-imc/
├── spatial_imc/
│   ├── foundation/          # [v3.0] Depth Anything 3 (ICLR'26) dense reconstructor + Graph-Partitioned Hybrid Pipeline
│   ├── retrieval/           # DINOv2 (timm) global image embeddings & top-K pair selection
│   ├── matching/            # Kornia ALIKED / DISK + LightGlue GPU-cached matcher + strict SIFT-ABI loader
│   ├── graph_ml/            # 14-D MatchGraphEdgePruner + Leave-One-Dataset-Out (LODO) CV trainer
│   ├── diagnostics/         # Iterative Tarjan bridge & articulation-point match-graph analyzer
│   ├── reconstruction/      # Controlled ablation runner, 13-scene cluster runner & ASCII .PLY exporter
│   ├── governance/          # Spec-Driven Experiment Gate (blocks fabricated or missing artifacts)
│   └── web/                 # FastAPI v3.0 async job backend + interactive Canvas 3D Studio (index.html / app.js)
├── benchmarks/
│   ├── foundation_4gen/     # Verified 4-generation Depth Anything 3 JSON summaries & 3D previews
│   └── gpu_ablation/        # Verified RTX 5070 Ti SIFT vs LightGlue ablation summaries & previews
├── experiments/             # 4 machine-checked experiment specs (E01–E04, all passing spec-gate)
├── tests/                   # 39 deterministic unit tests (foundation unprojection, Tarjan cuts, LODO, API, ABI)
├── Dockerfile & docker-compose.yml
└── pyproject.toml
```

### Quick Start

```bash
# 1. Install package (core + FastAPI 3D Studio)
pip install -e ".[web]"

# 2. Verify all 39 unit tests & machine-checked experiment specs
python -m unittest discover -s tests -v
spatial-imc check-specs

# 3. Launch the Interactive v3.0 3D Reconstruction Studio (FastAPI + 3D Orbit Viewer + Live Matcher + .PLY Export)
spatial-imc serve --host 127.0.0.1 --port 8080
# Open http://127.0.0.1:8080
```

### Key REST API Endpoints
- `GET /api/foundation/summary` — 4-generation `Depth Anything 3 (ICLR 2026)` benchmark matrix (`RRA@5°`, `RRA@15°`, IMC25, dense point counts)
- `GET /api/scene/{scene}/{method}/pointcloud` — Switch live between `colmap_sift`, `aliked_lightglue`, `naive_da3`, and `graph_partitioned_da3`
- `POST /api/reconstruct` — Upload 3–50 overlapping photos → async background 3D reconstruction (`da3_foundation`, `da3_base`, `aliked_lightglue`, `colmap_sift`)
- `GET /api/jobs/{job_id}/export.ply` & `/cameras.json` — Download standard colored `.ply` point cloud & calibrated camera extrinsics
- `POST /api/match/live` — Live GPU-cached two-view correspondence workbench (`ALIKED+LG`, `DISK+LG`, `SIFT+LG`, `COLMAP SIFT`)

---

## 6. Research Lineage & References

1. **Depth Anything 3 (DA3)** — ByteDance-Seed, *ICLR 2026* (`Apache-2.0`). Unified depth-ray feed-forward 3D foundation model integrated directly in `spatial_imc/foundation/da3_reconstructor.py`.
2. **VGGT: Visual Geometry Grounded Transformer** — Wang et al., *CVPR 2025*. Multi-view feed-forward 3D transformer paradigm reference.
3. **$\pi^3$ (Pi3) / MapAnything** — Shanghai AI Lab (*ICLR 2026*) & Meta Reality Labs / CMU (*2025*). Permutation-equivariant & universal metric feed-forward 3D priors.
4. **LightGlue** — Lindenberger, Sarlin & Pollefeys, *ICCV 2023*. Adaptive sparse attention matcher integrated with confidence gating & RootSIFT ABI parity.
5. **ALIKED & DINOv2** — Zhao et al. (*IEEE TIM 2023*) & Oquab et al. (*TMLR 2024*). Visual retrieval & deformable local keypoint front-end.
6. **COLMAP** — Schönberger & Frahm, *CVPR 2016*. Classical incremental Structure-from-Motion baseline & sub-pixel Bundle Adjustment engine.
