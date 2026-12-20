<div align="center">

# Spatial-IMC

**Production Multi-Scene 3D Reconstruction & 3DGS Ingest Engine**

**Depth Anything 3 (ICLR 2026)** · **Monotone LODO Two-Pass Clean BA** · **CGRSB Spectral Bisection** · **RANSAC Sim(3) Submap Fusion** · **FastAPI / Redis / S3 Service**

**English** | [简体中文](README_zh.md) | [**Project Page**](https://fanwu-long.github.io/spatial-imc/) | [**Technical Report (PDF)**](docs/report/spatial_imc_report.pdf) | [Engineering Design](docs/ENGINEERING_DESIGN.md)

![Version](https://img.shields.io/badge/version-v3.9-0ea5e9)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB)
[![CI](https://github.com/Fanwu-long/spatial-imc/actions/workflows/ci.yml/badge.svg)](https://github.com/Fanwu-long/spatial-imc/actions/workflows/ci.yml)
![Spec Gate](https://img.shields.io/badge/spec--gate-10%2F10%20valid%20%7C%20E07%E2%80%93E09%20sha256-10b981)
![License](https://img.shields.io/badge/license-MIT-64748b)

<br/>

> **New in v3.9 — *When to Trust Bundle Adjustment?*** Controlled 13-dataset (1,945-image, 75-cluster) routing study (`E09`) + 3-scene official `gsplat 1.5.3` slow 12s side-by-side 3DGS comparisons (`E08b`) + compiled 5-page LaTeX technical report: **Naive DA3 `4.78` → Partition+DA3 `23.06` (`4.82×`), SIFT `51.55`, Unpruned BA `57.94`, Clean BA `59.41`, Router `58.47` vs. Oracle `58.84` (`98.7%` cluster agreement, mean regret `0.37`).** Read the [PDF report](docs/report/spatial_imc_report.pdf) or explore the [project page](https://fanwu-long.github.io/spatial-imc/).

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

1. **Monotone Non-Negative 5-D Geometric+Topology LODO Edge Pruner (`models/edge_pruner_lodo.json`)** — Eliminated collinear sign inversions (`log_inliers: -3.19 → +0.95`, `jaccard: -0.19 → +0.10`). **Only 5 dims are active (all weights $\ge 0$)**: `log_inliers`, `inlier_ratio`, `deg_min_norm`, `deg_max_norm`, `common_neighbors_jaccard`; the other 9 schema dims are zeroed and guarded by a fail-fast active-feature contract in `predict_proba`. **3-class 13-dataset LODO** (`285` unknown/outlier edges dropped, `1.43%`): **`macro-ds ROC = 0.8713`** (`10` datasets), **`pooled ROC = 0.9447 [0.9405, 0.9490]`**, **`macro-ds ROC (≥30 true neg, n=3) = 0.6073`** (`fbk_vineyard 0.7200`, `haiper 0.5885`, `stairs 0.5134`). *Honest caveats: `deg_max_norm > 0` risks keeping high-degree doppelganger hubs; on `haiper`, pruning deterministically regresses `-3.08` (`163` edges dropped); on `lizard_pond`, pruning drops `61.77 → 43.77`.*
2. **Two-Pass Clean BA + Multi-BA Sub-Model Preservation (`orchestrator.py` / `hybrid_pipeline.py`)** — Prunes `two_view_geometries` *before* COLMAP incremental BA (`theater+church`: **`+8.82` IMC25** to `63.75`), and routes *every* valid coherent BA sub-model when doppelganger edges merge two scenes into one graph component (preserving both `10+9` `ETs` clusters).
3. **CGRSB Confidence-Guided Bisection — *Path B / Unposed Fallback Purity Splitter* (`cgrsb.py`)** — **Honest scoping**: in default `routed_hybrid`, `ETs / haiper / theater+church` satisfy BA coverage ≥40% and take Path A directly, so **CGRSB does NOT drive the `47.48` headline**. It is invoked on demand only when BA collapses (Path B) or in unposed `graph_da3` mode, guarded by an **NCut pre-filter (`max_ncut_to_probe=0.85`)**. *Controlled unposed ablation* ([`cgrsb_and_sim3_ablation.json`](benchmarks/foundation_4gen/cgrsb_and_sim3_ablation.json), `DA3-BASE 504px`, Path A disabled): `ETs` without CGRSB **`3.68` (`RRA@5=43.2%`, `6.20°`, `conf=1.13`)** → with CGRSB **`14.13` (`RRA@5=100%`, `1.35°`, `w_conf=3.22`, `2.85×`)**.
4. **Exact Mixed-Aspect Batch Center-Crop Intrinsics Inversion (`ply_exporter.py` / `da3_reconstructor.py`)** — Mirrors DA3's exact `InputProcessor` resize, 14px divisibility, and batch `(min_w, min_h)` center-crop transforms to invert `(fx, fy, cx, cy)` back to full original photo resolution—eliminating up to 33% focal-length distortion on mixed landscape/portrait batches (`resolution_mismatches=0`, `2/2` clusters compensated on `theater+church`).
5. **True Depth-Gradient Surface Normals + Fast Single-Pass `float32` Unprojection** — Replaces camera view-ray approximations with camera-space finite-difference cross products ($\partial P/\partial v \times \partial P/\partial u$, discontinuity fallback) and removes multi-million-point `float64` CPU unprojection overhead (`ETs` 10-view warm pass: **`1.195s`** total wall, `1.77 GB` VRAM).
6. **RANSAC Sim(3) Submap Fusion (*Independent Large-Scene Demo — not in 4-scene IMC25 score*) + Horizontal Scaling** — Partitions oversized scenes with halo overlap and aligns submaps + point clouds via RANSAC Umeyama Sim(3) with scale/RMSE gating (`theater+church` 2×28 views / **12 overlap**: `inliers=8/12`, `scale=0.6472`, `rmse=0.1025`, `merged_cams=44`; 2×24 / 6 overlap: `inliers=4/6`, `rmse=0.0202`, `fused_pts=100,000`). Supports **SQLite WAL + shared `gpu_lock`** standalone and **Redis + S3/MinIO + `spatial-imc worker`** distributed.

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

### Real End-to-End 3DGS Pipeline Smoke Validation ([`E08`](experiments/E08_real_3dgs_end_to_end_closure.json) · `decision: hold`)

Fed 54 unordered mixed photos from `imc2023_haiper` (`bike` 15, `chairs` 16, `fountain` 23), `spatial-imc v3.8.0` auto-isolated **`cluster_1` (`23/23` `fountain`, `purity=1.00`, `intrinsics_rescaled_frames=0` at `1440×1920`)** and trained a real 14,000-Gaussian 3DGS model via our zero-compiler pure-PyTorch CUDA trainer ([`scripts/train_3dgs_pytorch.py`](scripts/train_3dgs_pytorch.py), finite-difference `gradcheck` verified in [`tests/test_3dgs_renderer_autograd.py`](tests/test_3dgs_renderer_autograd.py)):

![Real End-to-End 3DGS Closure Comparison](docs/assets/real_3dgs_fountain_compare.png)

<p align="center">
  <img src="docs/assets/fountain_3dgs_flythrough.gif" width="240" alt="Real fountain 3DGS orbital flythrough"/>
  <br/>
  <sub><b>Smooth 48-frame SLERP flythrough</b> rendered from real trained 3DGS (<code>14,000</code> anisotropic Gaussians · <a href="docs/media/demo_fountain_3dgs.mp4">H.264 MP4</a>)</sub>
</p>

| Pipeline (`176×240` eval · `14k` Gaussians) | Iters | Train Loss | Init → Final `fountain` PSNR | Init → Final `fountain` SSIM |
|---|---:|---:|---:|---:|
| **Naive Mixed 54-View → DA3 → 3DGS** | `180` | `0.0832` | `11.67 → 11.32 dB` *(fountain-3)* | `0.1958 → 0.1967` *(all-9: `12.39 dB / 0.1998`)* |
| **Spatial-IMC Auto-Isolated → 3DGS (`E08`)** | `220` | **`0.0425`** | **`13.42 → 13.46 dB`** | **`0.2721 → 0.3930`** *(train SSIM `0.247 → 0.511`)* |

> **Why `decision: hold` (methodological rigor)**: `E08` validates end-to-end pipeline wiring and exposed the 3D `voxel` vs pixel-space `random` sampling issue (`16,868 → 44,437` single-view z-buffer hits, `2.63×`). Formal quality comparison is **held** pending equal-iteration (`220 vs 220`), per-view-scaled Gaussian budget, and an official `gsplat` baseline rerun.

---

## 4. Verified Benchmarks (RTX 5070 Ti · Official IMC25 Scorer)

### Split Reporting: Table A (Pose Accuracy) vs Table B (Dense Geometry & Systems) · [`E07`](experiments/E07_v38_monotone_clean_ba_and_crop.json)

**Table A — Camera Pose Accuracy (Official IMC25 Scorer · single-run `E07` reference at `num_threads=8`)**

| Dataset | Images | Unpruned BA | Clean BA (5-D Mono) | `v3.8` Routed | Routed − Clean | `RRA@5°` | Med. Rot. Err. |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ETs` | 22 | `59.46` | `57.53` | `57.53` (`10+9` dual) | `0.00` | `100.0%` | `0.30°` |
| `stairs` | 51 | `0.00` | `1.10` | **`10.89`** (auto Path B) | **`+9.79`** | `19.49%` | `12.15°` |
| `imc2023_haiper` | 54 | `60.82` | `57.74` | `57.74` | `0.00` | `88.28%` | `0.30°` |
| `imc2023_theather_imc2024_church` | 76 | `54.92` | **`63.75`** | `63.75` (`crop_fix=2/2`) | `0.00` | `52.00%` | `2.09°` |
| **4-Scene Macro Mean** | **203** | **`43.80`** | **`45.03`** | **`47.48`** | **`+2.45`** *(stairs only)* | — | — |

**Table B — Dense Geometry, Surface Normals, Latency & VRAM (`DA3-BASE 504px`, RTX 5070 Ti)**

| Dataset | Route Selected | Raw Valid Dense Pts | Exported PLY Pts | Wall Time (DA3 Fwd) | Peak VRAM |
|---|---|---:|---:|---:|---:|
| `ETs` | Path A (pose-conditioned DA3 ×2) | `1,872,321` | `113,254` | `16.9s` (`2.27s`) | `2.19 GB` |
| `stairs` | Path B (unposed DA3 rescue) | `4,772,833` | `60,000` | `21.6s` (`2.56s`) | `3.89 GB` |
| `imc2023_haiper` | Path A (pose-conditioned DA3 ×2) | `6,169,438` | `120,000` | `36.7s` (`3.74s`) | `3.12 GB` |
| `imc2023_theather_imc2024_church` | Path A (pose-conditioned DA3 ×2) | `7,005,161` | `106,828` | `157.2s` (`3.68s`) | `3.30 GB` |
| **Total (4 Scenes)** | — | **`19,819,753`** | **`400,082`** | **`232.4s` (`12.25s`)** | **`≤3.89 GB`** |

**Measured COLMAP BA Variance Audit ([`scripts/measure_ba_variance.py`](scripts/measure_ba_variance.py) → [`ba_variance_audit.json`](benchmarks/foundation_4gen/ba_variance_audit.json), `n=5` repeats)**

| Dataset | Unpruned | `multithread_t8` (`mean ± std`, range) | **`deterministic_t1`** (`mean ± std`, range) | Interpretation |
|---|---:|---:|---:|---|
| `ETs` (`1` edge dropped) | `59.46` | `60.57 ± 1.66` (`[59.46, 63.16]`) | **`63.16 ± 0.00`** (`[63.16, 63.16]`) | `t=8` introduces real nondeterministic variance; `t=1` is bit-for-bit reproducible |
| `imc2023_haiper` (`163` edges dropped) | `60.82` | `57.74 ± 0.00` (`[57.74, 57.74]`) | **`57.74 ± 0.00`** (`[57.74, 57.74]`) | Real deterministic `-3.08` regression from over-pruning, not noise |

> `run_pruned_sfm_from_db` now defaults to **`num_threads=1`** for deterministic canonical runs (opt-in higher threads for throughput). Canonical `stairs` score: **`10.89`** (`E07`; legacy parallel runs: `13.46` in `E04`, `9.09` in `E06`).

<details>
<summary>Expand: Full 13-Dataset Cluster Benchmark (1,945 real photos) · Monotone Re-Run & Legacy Snapshot</summary>

<br/>

**Reproducible Runner**: [`scripts/run_13scene_monotone_lodo.py`](scripts/run_13scene_monotone_lodo.py) → [`monotone_13scenes_summary.json`](benchmarks/cluster_13scenes/monotone_13scenes_summary.json) (3-class labels dropping `285` unknown/outlier edges [`1.43%`]: **`macro-ds ROC = 0.8713`**, **`pooled ROC = 0.9447 [0.9405, 0.9490]`**, **`macro-ds ROC (≥30 true neg, n=3) = 0.6073`**, `Rec@FPR20% = 0.9199`; `dioscuri 0.9789`, `lizard_pond 0.9256`, `heritage 0.9885`, `fbk_vineyard 0.7200`, `haiper 0.5885`, `stairs 0.5134`).

**Real COLMAP BA Re-Eval (Monotone 5-D Safe Pruner, 4 key scenes)**:
- `ETs`: `59.46 → 64.94 (+5.48)` *(cf. `57.53` in `E07` run — multithreaded BA variance)*
- `fbk_vineyard`: `39.99 → 54.91 (+14.92)`
- `imc2023_theather_imc2024_church`: `54.92 → 63.75 (+8.82)`
- `imc2024_lizard_pond`: `61.77 → 43.77 (-18.00)` *(+4.14 vs legacy `39.63`, still negative vs unpruned)*

![13-Dataset IMC25 Benchmark & Legacy LODO Audit](docs/assets/cluster_13scenes_lodo.png)

*Legacy table preserved from **`E05`** (old unconstrained pruner `ROC 0.8392`, `stairs 13.46` from `E04`):*

| Dataset | Images | COLMAP SIFT | DINOv2 + ALIKED + LG | + Legacy LODO | Reg. Views (ALG) | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `ETs` | 22 | `64.94` | `59.46` (gated `70.00`) | `57.53` | `19 / 22` | `0.6×` |
| `stairs` | 51 | `0.00` | `0.00` → `13.46` *(E04)* | `1.10` | `40 / 51` | `5.0×` |
| `imc2023_haiper` | 54 | `58.30` | **`60.82`** | `60.21` | `54 / 54` | `1.9×` |
| `imc2023_theather_imc2024_church` | 76 | `44.44` | `54.92` | **`63.41`** | `74 / 76` | `1.0×` |
| `imc2024_dioscuri_baalshamin` | 138 | `68.49` | **`76.04`** | `72.00` | `129 / 138` | `3.1×` |
| `fbk_vineyard` | 163 | `0.64` | `39.99` | **`57.22`** | `160 / 163` | `1.5×` |
| `pt_piazzasanmarco_grandplace` | 168 | `80.99` | **`84.18`** | `83.97` | `167 / 168` | `3.9×` |
| `amy_gardens` | 200 | `8.74` | **`23.12`** | `19.68` | `143 / 200` | `6.8×` |
| `pt_stpeters_stpauls` | 200 | `84.52` | **`88.90`** | `88.83` | `200 / 200` | `2.6×` |
| `imc2023_heritage` | 209 | `76.44` | `54.64` | `54.64` | `121 / 209` | `4.1×` |
| `imc2024_lizard_pond` | 214 | `14.65` | **`61.77`** | `39.63` | `154 / 214` | **`10.9×`** |
| `pt_brandenburg_british_buckingham` | 225 | `80.50` | `86.54` | **`86.84`** | `224 / 225` | `6.8×` |
| `pt_sacrecoeur_trevi_tajmahal` | 225 | `87.43` | **`91.05`** | **`91.05`** | `225 / 225` | `5.4×` |
| **13-Scene Macro Mean** | **1,945** | **`51.55`** (`4.18h`) | **`60.11`** | `59.70` | — | **`4.2×`** |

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
python scripts/run_ci.py                    # Unit/API/autograd/chaos tests + 8/8 Spec Gate + link audit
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
- Deep architecture diagrams & paper lineage: [`docs/ENGINEERING_DESIGN.md`](docs/ENGINEERING_DESIGN.md) · Architecture Decision Records: [`docs/adr/`](docs/adr/0001-sqlite-wal-and-lease-queue.md) · Experiment governance: [`WORKFLOW.md`](WORKFLOW.md).
- Reproducible zero-data smoke test: `python scripts/run_smoke.py` · Compose security: set `SPATIAL_IMC_API_KEY` (and `MINIO_ROOT_USER`/`MINIO_ROOT_PASSWORD` for `--profile distributed`).
