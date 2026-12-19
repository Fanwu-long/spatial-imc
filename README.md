<div align="center">

# Spatial-IMC

**Production Multi-Scene 3D Reconstruction & 3DGS Ingest Engine**

**Depth Anything 3 (ICLR 2026)** · **Monotone LODO Two-Pass Clean BA** · **CGRSB Spectral Bisection** · **RANSAC Sim(3) Submap Fusion** · **FastAPI / Redis / S3 Service**

**English** | [简体中文](README_zh.md) | [**Interactive 3D & Video Showcase**](https://fanwu-long.github.io/spatial-imc/) | [Engineering Design](docs/ENGINEERING_DESIGN.md)

![Version](https://img.shields.io/badge/version-v3.8.0-0ea5e9)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB)
[![CI](https://github.com/Fanwu-long/spatial-imc/actions/workflows/ci.yml/badge.svg)](https://github.com/Fanwu-long/spatial-imc/actions/workflows/ci.yml)
![Spec Gate](https://img.shields.io/badge/spec--gate-7%2F7%20verified-10b981)
![License](https://img.shields.io/badge/license-MIT-64748b)

<br/>

![Spatial-IMC v3.8.0 End-to-End Architecture & Commercial Workflow](docs/assets/v38_system_blueprint.png)

</div>

---

## 1. What Does Spatial-IMC Solve?

Real-world photo dumps from smartphones, drones, and inspection robots are rarely clean single-object orbits—they mix **multiple landmarks, visual doppelgangers, stray outlier shots, textureless white walls, and mixed landscape/portrait orientations**. Both dominant paradigms break down alone:

| Paradigm | Representative Stack | Real-World Failure Mode | Spatial-IMC `v3.8.0` |
|---|---|---|---|
| **Classical Incremental SfM** | `COLMAP SIFT` / `ALIKED + LightGlue` | Collapses completely on repetitive/textureless interiors (`stairs`: `0/51` registered) and outputs sparse clouds unusable for direct rendering | **Path A** keeps `0.30°` BA accuracy & lifts dense geometry; **Path B** auto-rescues collapsed scenes via DA3 |
| **Feed-Forward 3D Foundation** | Naive `Depth Anything 3` / `VGGT` | Assumes one scene per batch; mixed collections trigger cross-scene attention collapse (`ETs` drops to **`0.00`**) and high VRAM | Graph cleaning + Two-Pass Clean BA + CGRSB + RANSAC Sim(3) fusion isolate pure sub-scenes cleanly |

**Input → Output**: Drop in an unordered folder of photos and `spatial-imc` automatically decomposes pure sub-scenes, rejects distractors, flags weak capture links for retakes, and delivers:
- **Compact Binary `.PLY` with true depth-gradient surface normals** (`model.ply` — ready for MeshLab / CloudCompare / Blender)
- **Source-resolution-aligned 3DGS / Nerfstudio workspaces** (`transforms.json` + `sparse_txt/` + `cameras.json`)
- **Sim(3)-fused global point cloud** (`fused_global.ply`) and one-click **`bundle.zip`**

---

## 2. Verified Technical Innovations

Every claim below is backed by code, unit/contract tests, and measured RTX 5070 Ti ablations:

1. **Physically Monotone Non-Negative LODO Edge Pruner (`models/edge_pruner_lodo.json`)** — Eliminated collinear sign inversions observed in unconstrained logistic regression (`log_inliers: -3.19 → +0.95`, `jaccard: -0.19 → +0.10`) so all active weights stay strictly $\ge 0$. Paired with connectivity-safe degree flooring (`min_node_degree=3, min_rescue_prob=0.20`), strict 13-dataset LODO **`ROC-AUC` improved `0.8392 → 0.8451`** (`ETs`: `0.700 → 0.844`, `theater+church`: `0.936 → 0.966`).
2. **Two-Pass Clean BA + Multi-BA Sub-Model Preservation (`orchestrator.py` / `hybrid_pipeline.py`)** — Prunes `two_view_geometries` *before* COLMAP incremental BA (`theater+church`: **`+8.82` IMC25** to `63.75`), and routes *every* valid coherent BA sub-model when doppelganger edges merge two scenes into one graph component (preserving both `10+9` `ETs` clusters and lifting unified 4-scene macro IMC25 to **`47.48`**).
3. **CGRSB Confidence-Guided Recursive Spectral Bisection + NCut Pre-Filter (`cgrsb.py`)** — Uses DA3's internal geometric confidence drop as an unsupervised purity gate (`ETs` `DA3-BASE`: mixed `1.13` → pure `5.61 / 3.85`, `4.23×` jump), now guarded by an **NCut pre-filter (`max_ncut_to_probe=0.85`)** and model/resolution-aware triggers to prevent wasted GPU probes on homogeneous single scenes.
4. **Exact Mixed-Aspect Batch Center-Crop Intrinsics Inversion (`ply_exporter.py` / `da3_reconstructor.py`)** — Mirrors DA3's exact `InputProcessor` resize, 14px divisibility, and batch `(min_w, min_h)` center-crop transforms to invert `(fx, fy, cx, cy)` back to full original photo resolution—eliminating up to 33% focal-length distortion on mixed landscape/portrait batches (`resolution_mismatches=0`, `2/2` clusters compensated on `theater+church`).
5. **True Depth-Gradient Surface Normals + Fast Single-Pass `float32` Unprojection** — Replaces camera view-ray approximations with camera-space finite-difference cross products ($\partial P/\partial v \times \partial P/\partial u$, discontinuity fallback) and removes multi-million-point `float64` CPU unprojection overhead (`ETs` 10-view warm pass: **`1.195s`** total wall, `1.77 GB` VRAM).
6. **Robust RANSAC Sim(3) Submap Fusion + Horizontal Scaling Architecture** — Partitions oversized scenes with halo overlap and aligns submaps + point clouds via RANSAC Umeyama Sim(3) with scale/RMSE gating (`theater+church` 2×24 views: `inliers=4/6`, `scale=1.1478`, `rmse=0.0202`, `fused_pts=100,000`). Supports both **standalone SQLite WAL + shared `gpu_lock`** and **distributed Redis + S3/MinIO + `spatial-imc worker`**.

![Spatial-IMC v3.8.0 Verified RTX 5070 Ti Benchmark & Monotone Pruner Audit](docs/assets/v38_breakthrough_dashboard.png)

---

## 3. How the Pipeline Works

```mermaid
flowchart LR
    IN["Unordered Photos<br/>(Mixed Landmarks · Outliers · Textureless · Mixed Aspect)"] --> S1["1. DINOv2 Retrieval<br/>+ ALIKED/LightGlue Verification"]
    S1 --> S2["2. Monotone LODO Pruner<br/>+ Two-Pass Clean BA"]
    S2 --> S3["3. Iterative Tarjan Bridges<br/>+ Overlapping Spectral Split"]
    S3 --> R{"Topology Router (Per Sub-Model)<br/>Reg≥40% & Sparse Pts≥200?"}
    R -- "Yes (Path A)" --> PA["Preserve ALL Valid BA Sub-Models<br/>Pose-Conditioned DA3 Dense Lift"]
    R -- "No (Path B)" --> PB["CGRSB (NCut Pre-Filter + Conf Gate)<br/>+ Unposed DA3 Rescue"]
    PA --> FUSE["4. RANSAC Sim(3) Fusion<br/>+ True Normals + Crop-Inverted K"]
    PB --> FUSE
    FUSE --> OUT["Deliverables<br/>Binary .PLY · transforms.json<br/>sparse_txt/ · fused_global.ply · Capture QA"]
```

### Real 720p Side-by-Side Videos & Interactive 3D Showcase

<table>
  <tr>
    <td width="33%" align="center">
      <a href="https://fanwu-long.github.io/spatial-imc/#videos">
        <img src="docs/assets/video_card_ets.png" alt="Play ETs 3D comparison video" width="100%"/>
      </a>
      <sub><b>ETs (22 imgs)</b> · Naive <code>0.00</code> → <code>10+9 / 0.30°</code></sub>
    </td>
    <td width="33%" align="center">
      <a href="https://fanwu-long.github.io/spatial-imc/#videos">
        <img src="docs/assets/video_card_stairs.png" alt="Play stairs rescue video" width="100%"/>
      </a>
      <sub><b>stairs (51 imgs)</b> · SfM <code>0.00</code> → <code>10.89 / 4.77M raw pts</code></sub>
    </td>
    <td width="33%" align="center">
      <a href="https://fanwu-long.github.io/spatial-imc/#videos">
        <img src="docs/assets/video_card_church.png" alt="Play church+theater video" width="100%"/>
      </a>
      <sub><b>church+theater (76 imgs)</b> · Clean BA <code>54.92 → 63.75 (+8.82)</code></sub>
    </td>
  </tr>
</table>

<p align="center">
  <img src="docs/assets/ets_3d_turntable.gif" width="49%" alt="ETs 3D turntable comparison"/>
  <img src="docs/assets/stairs_3d_rescue.gif" width="49%" alt="stairs textureless rescue"/>
</p>

---

## 4. Verified Benchmarks (RTX 5070 Ti · Official IMC25 Scorer)

### Unified End-to-End `v3.8.0` 4-Scene Benchmark ([`E07`](experiments/E07_v38_monotone_clean_ba_and_crop.json) · `DA3-BASE 504px`)

| Dataset | Images | Unpruned BA | Two-Pass Clean BA | **`v3.8.0` Routed Hybrid** | `RRA@5°` | Med. Rot. Err. | Raw Dense Pts | DA3 Fwd | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ETs` | 22 | `59.46` | `57.53` | **`57.53`** (`10+9` dual) | `100.0%` | `0.30°` | `1,872,321` | `2.27s` | `2.19 GB` |
| `stairs` | 51 | `0.00` | `1.10` | **`10.89`** (auto Path B) | `19.49%` | `12.15°` | `4,772,833` | `2.56s` | `3.89 GB` |
| `imc2023_haiper` | 54 | `60.82` | `57.74` | **`57.74`** | `88.28%` | `0.30°` | `6,169,438` | `3.74s` | `3.12 GB` |
| `imc2023_theather_imc2024_church` | 76 | `54.92` | **`63.75` (`+8.82`)** | **`63.75`** (`crop_fix=2/2`) | `52.00%` | `2.09°` | `7,005,161` | `3.68s` | `3.30 GB` |
| **4-Scene Macro Mean** | **203** | **`43.80`** | **`45.03` (`+1.23`)** | **`47.48` (best)** | — | — | **`19,819,753`** | **`12.25s`** | **`≤3.89 GB`** |

*Reference Progression: `Gen 3 Naive DA3 504px = 9.12` · `Gen 4a Part-DA3 = 26.33` · `Gen 1 COLMAP SIFT = 41.92` · `Gen 2 ALIKED+LG = 43.80` · `E06 v3.7 (392px) = 45.98` · **`E07 v3.8.0 (504px) = 47.48`** (single unified entry point, zero manual stitching).*  
*Real Sim(3) Fusion (`theater+church` 2×24 views, 6 overlap): `aligned=True`, `RANSAC inliers=4/6`, `scale=1.1478`, `rmse=0.0202`, `merged_cams=42`, `fused_pts=100,000` (`5.75s`).*

<details>
<summary>Expand: Full 13-Dataset Cluster Benchmark (1,945 real photos · E05) & Scaling Charts</summary>

<br/>

![13-Dataset IMC25 Benchmark & LODO Audit](docs/assets/cluster_13scenes_lodo.png)

| Dataset | Images | COLMAP SIFT | DINOv2 + ALIKED + LG | + Legacy LODO | Reg. Views (ALG) | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `ETs` | 22 | `64.94` | `59.46` (gated `70.00`) | `57.53` | `19 / 22` | `0.6×` |
| `stairs` | 51 | `0.00` | `0.00` → **`13.46` (DA3)** | `1.10` | `40 / 51` (DA3) | `5.0×` |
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
| **13-Scene Macro Mean** | **1,945** | **`51.55`** (`4.18h`) | **`60.11` (w/ DA3 `61.15`)** | `59.70` | — | **`4.2×`** |

![CGRSB visual proof on ETs](docs/assets/cgrsb_visual_proof.png)
![RTX 5070 Ti Latency & VRAM Scaling](docs/assets/system_profile_scaling.png)

</details>

---

## 5. Applications & Production Deployment

### Four High-Value Use Cases
- **3DGS / Nerfstudio Upstream Ingest** — Automatically isolates clean views, drops outliers, inverts intrinsics to exact source photo dimensions, and feeds `scripts/export_to_3dgs.py` straight into `ns-train splatfacto` / `gsplat`.
- **Field Capture QA Radar ("Capture-and-Verify")** — Scores view redundancy (0–100%), pinpoints fragile single-edge bridges, weak-degree cameras, and isolated strays with actionable retake advice before leaving the site.
- **Interior, Construction & Warehouse Scanning** — Recovers dense geometry on blank walls and repetitive stairs where COLMAP registers zero cameras, in seconds on a single 12 GB consumer GPU.
- **Cultural Heritage & Multi-Zone Drone Mapping** — Separates mixed landmark photo sets cleanly and fuses oversized overlapping submaps into one unified metric frame via RANSAC Sim(3).

### 30-Second Quick Start

```bash
# 1. Lightweight CPU dashboard, API & local CI (15 seconds)
pip install -e ".[web]"
python scripts/run_ci.py                    # Unit/API tests + 7/7 Spec Gate + link audit
spatial-imc serve --host 127.0.0.1 --port 8080

# 2. Full GPU vision & Depth Anything 3 stack
pip install -e ".[all]"
pip install --no-deps "git+https://github.com/ByteDance-Seed/Depth-Anything-3.git"
spatial-imc reconstruct <scene_dir> --method routed_hybrid --out-dir out_3d

# 3. Turnkey 3DGS / Nerfstudio workspace builder (resolution-checked + Zip-Slip safe)
python scripts/export_to_3dgs.py --cluster-dir out_3d/clusters/cluster_0 --images-dir <scene_dir> --out-dir gs_workspace
ns-train splatfacto --data gs_workspace
```

### Deployment Profiles

| Profile | Command | Architecture |
|---|---|---|
| **CPU Dashboard** | `docker compose up -d spatial-imc-dashboard` | Non-root container serving API, 3D Studio & benchmarks |
| **Single-Node GPU** | `docker compose --profile full up -d` | SQLite WAL + shared `gpu_lock` + API key / rate limit / `/api/metrics` |
| **Distributed Scale** | `docker compose --profile distributed up -d` | Stateless API replicas + `RedisJobQueue` (retry/DLQ) + `MinIO/S3` + `spatial-imc worker` |

### Key Hardened Endpoints
- `POST /api/reconstruct` — Chunked streaming upload limits, 40 MP decompression-bomb guard, API key auth, per-IP rate limiting
- `POST /api/match/live` — Live pair matcher sharing `gpu_lock` with reconstruction worker (returns `503` when busy; zero OOM races)
- `GET /api/jobs/{id}` · `DELETE /api/jobs/{id}` — Status, Capture QA radar, cancel/delete, presigned S3/MinIO URLs in distributed mode
- `GET /api/jobs/{id}/fused.ply` · `bundle.zip` · `filename_map.json` — Sim(3)-fused cloud, full archive, and original-filename traceability
- `GET /api/metrics` — Prometheus metrics (job status gauges, queue depth, `gpu_locked`)

---

## 6. Licenses & Documentation

- Repository code: [MIT License](LICENSE). Commercial third-party model inventory (`DA3-SMALL/BASE`, `DINOv2`, `ALIKED`, `LightGlue`): [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
- Deep architecture diagrams & paper lineage: [`docs/ENGINEERING_DESIGN.md`](docs/ENGINEERING_DESIGN.md) · Experiment governance: [`WORKFLOW.md`](WORKFLOW.md).
