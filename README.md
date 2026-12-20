<div align="center">

# Spatial-IMC

**When to Trust Bundle Adjustment? Topology-Aware Routing Between Incremental SfM and Feed-Forward 3D Foundation Models**

**English** | [简体中文](README_zh.md) | [**Project Page**](https://fanwu-long.github.io/spatial-imc/) | [**Technical Report (PDF)**](docs/report/spatial_imc_report.pdf) | [**Reproducibility**](REPRODUCIBILITY.md) | [Engineering Design](docs/ENGINEERING_DESIGN.md)

![Release](https://img.shields.io/badge/release-v3.9.0-0ea5e9)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB)
[![CI](https://github.com/Fanwu-long/spatial-imc/actions/workflows/ci.yml/badge.svg)](https://github.com/Fanwu-long/spatial-imc/actions/workflows/ci.yml)
![Spec Gate](https://img.shields.io/badge/spec--gate-10%2F10%20valid%20%7C%20E07%E2%80%93E09%20sha256-10b981)
![License](https://img.shields.io/badge/license-MIT-64748b)

</div>

---

## 1. Thesis & Problem Statement

Unordered photo dumps from phones, drones, and inspection robots mix **multiple landmarks, visual doppelgangers, stray outliers, textureless interiors, and mixed portrait/landscape orientations**. Neither dominant 3D reconstruction paradigm works reliably alone:

| Paradigm | Failure Mode on Multi-Scene Dumps | Role in Spatial-IMC |
|---|---|---|
| **Incremental SfM** (`COLMAP` + `ALIKED/LightGlue`) | Sub-degree accuracy when textured, but registers `0/51` views on repetitive/textureless interiors (`stairs`) and outputs only sparse points | **Path A**: trusted on well-supported clusters; poses are preserved and densified by pose-conditioned DA3 |
| **Feed-Forward 3D Foundation** (`Depth Anything 3`) | Never "fails to register", yet silently merges unrelated scenes into one broken frame (**`4.78`** macro IMC25 unpartitioned) and hits `12 GB` VRAM limits above ~128 images | **Path B**: fallback on collapsed clusters after graph separation (`stairs`: `0.00 → 10.89`) |

**Core Research Question**: *Given a partitioned view graph, for which clusters should we trust bundle adjustment (BA), and for which should we fall back to a feed-forward 3D foundation model?*

Instead of anecdotal comparisons, `v3.9.0` introduces a **dual-candidate evaluation protocol**: for every match-graph cluster we cache *both* a deterministic BA hypothesis and a DA3 hypothesis, so any routing policy—including an exhaustive/greedy oracle upper bound—is scored exactly with the unchanged official IMC25 metric.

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

## 3. Verified `v3.9.0` Results (Auto-Generated From JSON)

All figures and tables in the [5-page PDF technical report](docs/report/spatial_imc_report.pdf) and [project page](https://fanwu-long.github.io/spatial-imc/) are generated directly from [`benchmarks/routing_study/e09_routing_study.json`](benchmarks/routing_study/e09_routing_study.json) and [`benchmarks/routing_study/e08b_gsplat_showcase.json`](benchmarks/routing_study/e08b_gsplat_showcase.json).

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

- <sup>*</sup>`OOM*`: collections with `N > 128` exceed the single-batch `12 GB` VRAM budget for unpartitioned `DA3-BASE` and contribute `0.0` to the macro mean (across the 8 collections within budget, `V3` mean is `7.76`).
- **Key routing statistics**: Router vs. Oracle agreement **`98.7%`** (`74/75` clusters), mean regret **`0.37`** IMC25 points (max `4.85` on `theater+church`), oracle prefers DA3 on **`14.7%`** of clusters.
- **Paired bootstrap 95% CIs**: Router vs. Clean BA **`-0.94 [-3.50, +1.48]`**; Router vs. Unpruned BA **`+0.53 [-6.67, +8.18]`**; Partitioned BA (`V4b`) is `57.71` vs. unpartitioned Clean BA `59.41` (reflecting fragmentation loss).

### B. 3-Scene Official `gsplat 1.5.3` Side-by-Side 3DGS Comparison (`E08b` · 12s Slow Videos)

Both clean routed clusters and unpartitioned mixed collections are trained under **identical** settings (`100k` DA3 init, `SH` degree `2`, `3,500` iterations, `DefaultStrategy`, anisotropy hinge `>5:1`) and scored on the **exact same shared held-out camera views**:

| Scene | Clean Views (`tr+te`) | Naive Views (`tr+te`) | Clean PSNR / SSIM | Naive PSNR / SSIM | ΔPSNR | Side-by-Side 12s Video |
|---|---:|---:|---:|---:|---:|---|
| **`fountain`** (`haiper`) | `20+3` | `51+3` | **`13.58 dB / 0.401`** | `8.96 dB / 0.152` | **`+4.62 dB`** | [`sbs_fountain.mp4`](docs/media/sbs_fountain.mp4) (`3.6 MB`) |
| **`church`** (`theater+church`) | `47+3` | `73+3` | **`14.31 dB / 0.551`** | `12.81 dB / 0.546` | **`+1.50 dB`** | [`sbs_church.mp4`](docs/media/sbs_church.mp4) (`2.2 MB`) |
| **`baalshamin`** (`dioscuri`) | `46+3` | `57+3` | `10.98 dB / 0.427` | **`11.82 dB / 0.491`** | `-0.84 dB` | [`sbs_baalshamin.mp4`](docs/media/sbs_baalshamin.mp4) (`2.2 MB`) |
| **Mean (3 scenes)** | — | — | **`12.96 dB / 0.460`** | `11.20 dB / 0.396` | **`+1.76 dB`** | [Interactive switcher](https://fanwu-long.github.io/spatial-imc/#rendering) |

### C. BA Determinism Audit (`n=5` Repeats)

| Collection | Unpruned | 8 Threads (`mean ± std`) | **1 Thread (`mean ± std`)** | Takeaway |
|---|---:|---:|---:|---|
| `ETs` (1 edge dropped) | `59.46` | `60.57 ± 1.66` (`[59.46, 63.16]`) | **`63.16 ± 0.00`** | Multithreaded BA introduces real variance; `t=1` is bit-identical |
| `imc2023_haiper` (163 edges dropped) | `60.82` | `57.74 ± 0.00` | **`57.74 ± 0.00`** | `-3.08` regression is deterministic over-pruning, not noise |

### D. Honest Negative Results & Limitations

- **Fragmentation hurts BA**: Over-splitting true scenes in `amy_gardens` (`k=20`, `-12.77` vs. unpruned BA), `lizard_pond` (`k=17`, `-30.29`), and `dioscuri` (`-4.00`) causes the router's paired 95% CI vs. Clean BA to span zero.
- **Mixed-aspect center-cropping in DA3**: When portrait, landscape, and panoramic shots mix in one batch (`baalshamin`), DA3 crops every image to the smallest common size (`224×336` clean / `168×252` naive), hurting both unposed poses and downstream 3DGS (`-0.84 dB`).
- **Monotone pruner capacity**: Non-negativity zeroed 9 of 14 features; on the 3 collections with ≥30 true cross-scene edges, LODO ROC-AUC is `0.6073` (vs. `0.9447` pooled). `deg_max_norm > 0` risks keeping high-degree doppelganger hubs.
- **Pose-only benchmark**: IMC25 does not score the dense geometry generated on Path A; only `E08b` (3 scenes) evaluates rendered appearance. No external global SfM baseline (e.g., GLOMAP) was benchmarked yet.

---

## 4. How to Use (On Your Own Data)

### Option 1 — Zero-Data Verification & Local Dashboard (CPU, 20s)
```bash
git clone https://github.com/Fanwu-long/spatial-imc && cd spatial-imc
pip install -e ".[web]"
python scripts/run_ci.py       # 86 unit/API/autograd/chaos tests + 10/10 Spec Gate + link check
python scripts/run_smoke.py    # Synthetic end-to-end pipeline verification (no downloads needed)
spatial-imc serve --host 127.0.0.1 --port 8080
```

### Option 2 — Reconstruct Your Own Unordered Photo Folder (GPU)
```bash
pip install -e ".[all]"
pip install --no-deps "git+https://github.com/ByteDance-Seed/Depth-Anything-3.git"

# Works on arbitrary .jpg/.png folders (no GT labels needed!)
spatial-imc reconstruct /path/to/your_photos --method routed_hybrid --out-dir out_3d

# Export a source-resolution-aligned 3DGS / Nerfstudio workspace for any cluster
python scripts/export_to_3dgs.py \
  --cluster-dir out_3d/clusters/cluster_0 \
  --images-dir /path/to/your_photos \
  --out-dir gs_workspace
```

### Option 3 — Production Service & Horizontal Scaling
| Profile | Command | Architecture |
|---|---|---|
| **CPU Dashboard** | `docker compose up -d spatial-imc-dashboard` | Non-root container serving API, 3D Studio & benchmarks |
| **Single-Node GPU** | `docker compose --profile full up -d` | SQLite WAL + shared `gpu_lock` + API key / rate limit / `/api/metrics` |
| **Distributed** | `docker compose --profile distributed up -d` | Stateless API replicas + `RedisJobQueue` (lease/retry/DLQ/idempotency) + `MinIO/S3` + `spatial-imc worker` |

Set `SPATIAL_IMC_API_KEY` (and `MINIO_ROOT_USER`/`MINIO_ROOT_PASSWORD` for `--profile distributed`).

---

## 5. Generalizability Guide (Adapting to New Domains)

Spatial-IMC requires **no ground-truth labels** at inference time and generalizes to arbitrary unordered photo sets (phones, drones, indoor walks, heritage sites). Key knobs when moving to a new domain:

| Knob | Default | When to Adjust |
|---|---|---|
| `--ba-threads` | `1` | Keep `1` for reproducible benchmarks; increase only for non-canonical throughput |
| `--edge-threshold` | `0.45` | Lower to `0.30–0.35` on dense single-landmark captures to avoid over-pruning (`haiper`, `lizard_pond`) |
| `--min-ratio` / `--min-sparse` | `0.40` / `200` | Raise `min-ratio` to `0.60` if sparse partial BA models hurt your scenes; lower to keep BA on borderline views |
| `--max-cluster-size` | `128` | Lower to `48–64` on GPUs with `< 12 GB` VRAM |
| `--process-res` | `504` | Lower to `378` for faster previews or tight VRAM |
| **Mixed-aspect input** | Auto-inverted `K` | For best 3DGS quality, pre-group portrait and landscape photos into separate folders to avoid DA3 center-cropping |

**Where it works best out of the box**: multi-landmark dumps, textured outdoor/indoor orbits, mixed collections containing stray outliers, and weak-texture rescue (`stairs`). **Where to be careful**: repetitive botanical/foliage scenes with weak geometry (`amy_gardens`, `lizard_pond`) and wild mixed-aspect/exposure internet collections (`baalshamin`).

---

## 6. Reproducibility & Repository Map

Full pinned environment, Windows MSVC `gsplat` notes, offline HuggingFace flags, sharding advice, and script-to-artifact provenance live in **[`REPRODUCIBILITY.md`](REPRODUCIBILITY.md)**.

```text
spatial-imc/
├── spatial_imc/            # Core library (graph ML, partition, CGRSB, DA3, Sim(3), queue, FastAPI)
├── models/                 # Shipped monotone 5-D LODO edge pruner (edge_pruner_lodo.json)
├── experiments/            # 10 content-verified Spec Gate JSON ledgers (E01–E09)
├── benchmarks/             # Raw reproducible JSON outputs (e09_routing_study.json, e08b_gsplat_showcase.json)
├── scripts/                # Runners (run_routing_study, train_gsplat_compare, make_report_figures, build_project_page, run_ci, run_smoke)
├── tests/                  # 86 unit, API, import-contract, gradcheck & distributed chaos tests
├── docs/
│   ├── index.html          # White academic project page (GitHub Pages)
│   ├── report/             # 5-page LaTeX technical report source, generated tables/macros, figures & compiled PDF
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
  url    = {https://github.com/Fanwu-long/spatial-imc}
}
```

Source code is **MIT Licensed** ([`LICENSE`](LICENSE)). Third-party model weights (`DA3-SMALL/BASE`, `DINOv2`, `ALIKED`, `LightGlue`) remain under their respective licenses—see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
