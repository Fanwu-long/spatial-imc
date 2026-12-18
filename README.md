<div align="center">

# Spatial-IMC · 3D Reconstruction & Match-Graph Diagnostics Studio

**From Fragile SIFT Graphs to Confidence-Gated LightGlue (ICCV 2023) & Interactive Full-Stack 3D SfM**

[![Official IMC25 Ablation](https://img.shields.io/badge/Official_IMC25_ETs-70.00_(+8.67)-10b981?style=for-the-badge)](experiments/E03_sift_lightglue_gated_050.json)
[![Public LB Anchor](https://img.shields.io/badge/Kaggle_CPU_Anchor-10.71503-38bdf8?style=for-the-badge)](experiments/E01_colmap_sift_cpu.json)
[![Unit Tests](https://img.shields.io/badge/Unit_&_Contract_Tests-33_PASS-6366f1?style=for-the-badge)](tests/)
[![Hardware](https://img.shields.io/badge/Verified_On-RTX_5070_Ti_CUDA_12.8-76b900?style=for-the-badge)](benchmarks/gpu_ablation/)
[![Full Stack](https://img.shields.io/badge/Web_Studio-FastAPI_+_3D_Canvas-f59e0b?style=for-the-badge)](spatial_imc/web/server.py)

<br/>

<img src="docs/assets/ablation_3d_story.png" alt="Spatial-IMC RTX 5070 Ti Controlled 3D Ablation Story" width="100%"/>

*Controlled RTX 5070 Ti ablation on `train/ETs` (22 views = two visually similar sculptures `another_et` + `et` + 3 outliers). Naive LightGlue (`min=0.10`) over-merges the two sculptures and **crashes official IMC25 score by −24.75**; confidence gating (`min=0.50`) restores clean 2-model separation with **+53% denser 3D geometry** and lifts official IMC25 score from **61.33 → 70.00 (+8.67)**.*

</div>

---

## The Research Story (3 Acts)

> [!IMPORTANT]
> **Why this project is more than a Kaggle script:** Every design choice follows a strict [6-step Spec-Driven Development workflow](WORKFLOW.md) (`experiments/*.json` + `spatial-imc check-specs`). Rejected experiments are preserved verbatim as scientific evidence.

### Act I · The Repetitive-Scene Collapse (`0 / 51` Registered Views)
Our offline CPU **COLMAP SIFT** baseline ([CVPR 2016](https://openaccess.thecvf.com/content_cvpr_2016/html/Schonberger_Structure-From-Motion_Revisited_CVPR_2016_paper.html)) established a reproducible **`10.71503` Public LB** anchor and **`61.33`** on `train/ETs`, hardened with an explicit `largest-first` multi-model overlap export guard. Yet on repetitive architectural scenes (`test/stairs`, 51 images), classical SIFT registered **zero cameras**.

Instead of blindly tuning RANSAC thresholds, we built a read-only **Match-Graph Topology Analyzer** (`spatial_imc/diagnostics/match_graph.py`). The diagnosis was unmistakable: while `ETs` had **0 bridges** and **0 articulation points**, `stairs` shattered into **19 single-edge bridges and 11 fragile articulation hubs** before bundle adjustment could even initialize.

<div align="center">
  <img src="docs/assets/stairs_topology_rescue.png" alt="Match-Graph Topology Diagnosis and stairs 3D Rescue" width="96%"/>
</div>

### Act II · The Hidden Trap of Naive Learned Matching (`61.33 → 36.59`)
We engineered a **bit-exact COLMAP SIFT → LightGlue ABI** (`spatial_imc/features/sift_adapter.py`: 6-DOF affine → `xy − 0.5`, scale, radians, L1-RootSIFT) and strict offline `weights_only=True` legacy buffer migration (`spatial_imc/matching/lightglue_loader.py`).

Running **SIFT + LightGlue (`min_score=0.10`)** on **RTX 5070 Ti** immediately rescued `stairs` (`0 → 4` reconstructed models, 109 3D points). **However**, on `train/ETs`, official `imc25-utils/metric.py` evaluation revealed a surprise: **official IMC25 harmonic-mean score plunged from `61.33` to `36.59` (`−24.75`)!** Why? Because loose attention matching (`0.10`) linked two visually similar sculptures (`et` and `another_et`) into a single distorted 19-camera model (`0.834 px` reprojection error), destroying the clustering term of IMC's metric.

### Act III · Confidence-Gated LightGlue Breakthrough (`36.59 → 70.00`, `+8.67` over SIFT)
Guided by that diagnosis, we tested a **single-variable intervention** (`experiments/E03_sift_lightglue_gated_050.json`): raising LightGlue's reciprocal confidence gate to **`min_score=0.50`**. Cross-scene false merges vanished completely (`models = [10, 9]`, `3/3` outliers rejected), 3D point density jumped **+53%** over COLMAP SIFT (`1,481 + 1,542` vs `812 + 1,160`), and the official IMC25 score surged to **`70.00` (`+8.67` over COLMAP SIFT)** in ~13 seconds on RTX 5070 Ti.

<div align="center">
  <img src="docs/assets/match_comparison.png" alt="Real Two-View Feature Matching: COLMAP SIFT vs SIFT+LightGlue" width="94%"/>
</div>

---

## System Architecture

```mermaid
flowchart LR
    A[Raw Multi-View Scene] --> B[COLMAP SIFT Extraction<br/>8192 pts · SIMPLE_RADIAL]
    B --> C[Bit-Exact RootSIFT ABI<br/>spatial_imc/features/sift_adapter.py]
    C --> D[LightGlue Attention Matcher<br/>ICCV 2023 · min_score=0.50]
    D --> E[Two-View RANSAC &<br/>Incremental SfM]
    E --> F[Spec-Gate Governance<br/>spatial_imc/governance/spec_gate.py]
    E --> G[Match-Graph Topology<br/>spatial_imc/diagnostics/match_graph.py]
    E --> H[FastAPI + 3D Canvas Studio<br/>spatial-imc serve]
    G --> H
```

---

## Controlled RTX 5070 Ti Ablation Ledger

| Experiment Spec | Scene | Method | Official IMC25 Score | Models (Views) | 3D Points | Mean Reproj. | Gate Decision |
|---|---|---|---:|---|---:|---:|---|
| [`E01`](experiments/E01_colmap_sift_cpu.json) | `train/ETs` | COLMAP SIFT (CVPR '16) | `61.33` | 2 (`[10, 9]`) | 812 / 1,160 | 0.430 / 0.364 px | `accepted` (Anchor) |
| [`E02`](experiments/E02_sift_lightglue_naive_010.json) | `train/ETs` | SIFT + LightGlue (`min=0.10`) | `36.59` (`-24.75`) | 1 (`[19]`, merged) | 3,717 | 0.834 px | `rejected` (Preserved) |
| [`E03`](experiments/E03_sift_lightglue_gated_050.json) | `train/ETs` | **SIFT + LightGlue (`min=0.50`)** | **`70.00` (`+8.67`)** | **2 (`[10, 9]`)** | **1,481 / 1,542** | **0.577 / 0.462 px** | **`accepted`** |
| [`E02`](experiments/E02_sift_lightglue_naive_010.json) | `test/stairs` | COLMAP SIFT vs LightGlue GPU | — | `0/51` → **`4` models** | `0` → **`109`** | `0.770 px` | Rescue Verified |

---

## Repository Structure

```text
spatial-imc/
├── pyproject.toml                   # Installable package metadata, extras [web, vision], CLI entry point
├── WORKFLOW.md                      # 6-step Spec-Driven Research & Engineering workflow
├── spatial_imc/
│   ├── cli.py                       # Unified CLI: serve | ablate | check-specs
│   ├── features/
│   │   └── sift_adapter.py          # Read-only COLMAP RootSIFT -> LightGlue ABI contract
│   ├── matching/
│   │   ├── lightglue_loader.py      # Offline strict checkpoint remapping & derived buffer migration
│   │   └── lightglue_matcher.py     # Batched reciprocal SIFT+LightGlue confidence-gated matcher
│   ├── reconstruction/
│   │   └── ablation.py              # Single-scene COLMAP SIFT vs SIFT+LightGlue ablation runner
│   ├── diagnostics/
│   │   └── match_graph.py           # Iterative Tarjan bridges, articulation points & components
│   ├── governance/
│   │   └── spec_gate.py             # Zero-dependency experiment registry & artifact gate validator
│   └── web/
│       ├── server.py                # FastAPI 3D Studio backend (point clouds, live matching, telemetry)
│       └── static/                  # Zero-CDN 3D orbit canvas & correspondence visualizer
├── benchmarks/gpu_ablation/         # Verified RTX 5070 Ti summaries & 3D point-cloud previews
├── experiments/                     # Spec-driven experiment ledger (E01–E03)
├── docs/assets/                     # High-DPI ablation, topology rescue & two-view matching figures
├── scripts/run_107_imc.sbatch       # Slurm GPU cluster batch template
└── tests/                           # Fast, focused unit & contract test suite
```

---

## Quickstart & CLI

### 1. Install the Package

```bash
# Core package (feature adapter, match-graph diagnostics, spec gate, CLI)
pip install -e .

# With FastAPI + 3D Canvas Web Studio
pip install -e ".[web]"

# With PyTorch + pycolmap 3D SfM & LightGlue matching
pip install -e ".[vision]"

# Full stack (web + vision)
pip install -e ".[all]"
```

### 2. Launch the Interactive 3D Web Studio

Orbit real reconstructed 3D sparse point clouds from `benchmarks/gpu_ablation/`, inspect ablation tables & match-graph topology, and upload any image pair for live SIFT vs. LightGlue matching:

```bash
spatial-imc serve --host 127.0.0.1 --port 8000
# Open http://127.0.0.1:8000
```

- **Backend (`spatial_imc/web/server.py`)**: `/api/health`, `/api/ablation/runs`, `/api/scene/{scene}/{method}/pointcloud`, `/api/diagnostics/graphs`, `/api/match/live`, `/api/papers`.
- **Frontend (`spatial_imc/web/static/`)**: Interactive 3D orbit/zoom point-cloud renderer + live confidence-colored correspondence workbench.

### 3. Run Scene Ablation & Spec Governance

```bash
# Validate spec-driven experiment ledger (E01–E03) & declared artifacts
spatial-imc check-specs

# Run controlled COLMAP SIFT vs confidence-gated SIFT+LightGlue ablation on any image folder
spatial-imc ablate \
  --scene-dir /path/to/scene_images \
  --output-dir ./results/my_scene \
  --device auto \
  --min-score 0.50
```

### 4. Run Unit & Contract Tests

```bash
# Standard library unittest (runs in <1s)
python -m unittest discover -s tests -v

# Or with pytest
pytest -v
```

---

## Paper-to-Code SOTA Roadmap

| Paper / Venue | Role in Pipeline | Code / Spec |
|---|---|---|
| **COLMAP** (Schönberger & Frahm, CVPR 2016) | Incremental SfM baseline & `SIMPLE_RADIAL` reconstruction | [`spatial_imc/reconstruction/ablation.py`](spatial_imc/reconstruction/ablation.py) |
| **LightGlue** (Lindenberger et al., ICCV 2023) | Early-exit attention sparse matcher + strict RootSIFT ABI & migration | [`spatial_imc/features/sift_adapter.py`](spatial_imc/features/sift_adapter.py), [`spatial_imc/matching/`](spatial_imc/matching/) |
| **ALIKED** (Zhao et al., IEEE TIM 2023) | Stage-2 Apache-2.0 learned sparse extractor upgrade | [`WORKFLOW.md`](WORKFLOW.md) |
| **RoMa / RoMa-v2** (CVPR 2024 / ECCV 2026 Spotlight) | Dense matcher fallback for repetitive low-texture scenes (`stairs`) | [`spatial_imc/diagnostics/match_graph.py`](spatial_imc/diagnostics/match_graph.py) |
| **MASt3R / VGGT** (ECCV 2024 / CVPR 2025) | Feed-forward 3D foundation priors frontier | [`spatial_imc/web/server.py`](spatial_imc/web/server.py) |
