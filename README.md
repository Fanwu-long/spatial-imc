# Spatial-IMC

**English** | [简体中文](README_zh.md) | [**Interactive 3D & Video Showcase (中文 / EN)**](https://fanwu-long.github.io/spatial-imc/)

Multi-scene 3D reconstruction from unordered photo collections using graph-partitioned **Depth Anything 3 (ICLR 2026)**, **CGRSB** confidence-guided spectral bisection, and Bundle Adjustment.

Given a raw folder of mixed photos—multiple landmarks, near-duplicate distractors, outlier images, and textureless interiors—`spatial-imc` separates scenes automatically and exports dense RGB `.ply` point clouds and calibrated `cameras.json` poses.

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB)
[![CI](https://github.com/Fanwu-long/spatial-imc/actions/workflows/ci.yml/badge.svg)](https://github.com/Fanwu-long/spatial-imc/actions/workflows/ci.yml)
![Spec Gate](https://img.shields.io/badge/spec--gate-7%2F7%20verified-1f6feb)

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

Feeding unordered multi-scene photos directly into `Depth Anything 3` merges two distinct scenes plus 3 outliers into a single cluster—Sim(3) alignment fails to fit both coordinate frames simultaneously (`IMC25 = 0.00`, `Clusterness = 43.2%`, even though intra-scene `RRA@5° = 51.9%`). Partitioning the match graph first raises unposed `DA3` to `20.69` (`RRA@5° = 100%`, `0.94°` median rot in `1.4s`). Conditioning `DA3` on Gen 2 Bundle-Adjusted poses (`11.4s` BA + `1.3s` `DA3` lift = `12.7s` end-to-end) preserves BA's `0.29°` rotation accuracy (`59.46` IMC25; `70.00` with confidence-gated SIFT+LightGlue) while lifting sparse tracks (`1,769` pts) into dense colored `.ply` geometry (`60,000` exported vertices/cluster, `120,000` across 2 clusters).

![ETs 3D Turntable: Naive DA3 vs Spatial-IMC](docs/assets/ets_3d_turntable.gif)

### 2. Textureless Repetitive Interior (`stairs`, 51 photos)

Both `COLMAP SIFT` (`0/51` views) and `ALIKED + LightGlue` (`0.00`) fail on repetitive white walls and stairs. Feed-forward `DA3-BASE` (`504px`) recovers staircase geometry where sparse SfM collapses: Naive `DA3` scores `12.62` (`4.8s`), and Graph-Partitioned `DA3` reaches **`13.46` (`+0.84` vs. Naive, `3.5s`)**, reducing *within-cluster* median rotation error from `85.1°` down to **`7.23°`** (note: splitting into 3 sub-clusters trades off global all-pair `RRA@5°`, `13.5% → 10.6%`, because cross-cluster pairs have undefined relative pose).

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
   - **CGRSB — Confidence-Guided Recursive Spectral Bisection** ([`cgrsb.py`](spatial_imc/foundation/cgrsb.py)): Replaces dataset-specific inlier-count thresholds with a single relative geometric-confidence acceptance criterion (`conf_trigger=2.4`, `min_conf_gain_ratio=1.12`, `min_side=5`, `max_depth=2`). Low-confidence clusters are bisected via the Fiedler eigenvector of the normalized Laplacian and accepted iff weighted `DA3` confidence jumps `>= 1.12×` (`ETs`: `DA3-SMALL` `1.495 → 3.908` [`2.61×`]; `DA3-BASE 504px` `1.128 → 4.78` weighted [`5.61 / 3.85`, `4.23×`]).
   - **Topology-Routed Reconstruction** ([`run_routed_hybrid_3d`](spatial_imc/foundation/hybrid_pipeline.py), [`da3_reconstructor.py`](spatial_imc/foundation/da3_reconstructor.py)): Explicit quantitative router (`registered_ratio >= 0.40` and `sparse_points >= 200`): textured clusters run Path A (sparse BA followed by pose-conditioned `DA3` via `input_extrinsics`, preserving BA poses while exporting dense RGB `.ply` clouds capped at `60k` uniform-random vertices/cluster); collapsed clusters run Path B (unposed `DA3`).

![CGRSB Spectral Bisection on ETs](docs/assets/cgrsb_visual_proof.png)

![Spatial-IMC System Architecture](docs/assets/architecture_v35_pipeline.png)

```mermaid
flowchart LR
    IN["Unordered Photos<br/>(Mixed + Outliers)"] --> S1["Stage 1: DINOv2 + ALIKED + LightGlue<br/>+ COLMAP Sparse BA"]
    S1 --> S2["Stage 2: Connectivity-Safe LODO Pruner<br/>+ Iterative Tarjan Cut + Spectral Split"]
    S2 --> R{"Router: BA Reg ≥ 40%<br/>& Sparse Pts ≥ 200?"}
    R -- "Yes (Path A)" --> PA["Pose-Conditioned DA3 Lift<br/>Preserves 0.29° BA Poses"]
    R -- "No (Path B)" --> PB["CGRSB Closed-Loop (c₀ < 2.4 → Fiedler<br/>→ Gain ≥ 1.12×) + Unposed DA3 Rescue"]
    PA --> OUT["Multi-Cluster Delivery<br/>Binary .PLY (+Normals) · transforms.json<br/>COLMAP sparse_txt · bundle.zip"]
    PB --> OUT
```

*Full algorithm & FastAPI GPU-serialized service diagrams live in [`docs/ENGINEERING_DESIGN.md`](docs/ENGINEERING_DESIGN.md).*

---

## Benchmark Results

### 4-Generation Comparison (RTX 5070 Ti, 504px GPU, Official IMC25 Metric)

| Method | 4-Scene Mean IMC25 | Clusterness | `RRA@5°` | Intra-Cluster Med. Rot | Exported Pts (Cap 60k/cluster) | Notes |
|---|---:|---:|---:|---:|---:|---|
| Gen 1 (2016) · COLMAP SIFT (CPU) | `41.92` (`stairs = 0.00`) | `92.2%` | `48.3%` | — | `3,000` (sparse) | `74.6s` mean |
| Gen 2 (2023) · DINOv2 + ALIKED + LightGlue | `43.80` (`stairs = 0.00`) | `78.4%` | `60.0%` | — | `5,029` (sparse) | `71.5s` mean |
| Gen 3 (2026) · Naive `DA3-BASE` (`504px`) | `9.12` (1 mixed cluster) | `44.1%` | `28.3%` | `47.0°` | `60,000` (`1` cluster cap) | `10.2s` DA3 only |
| **Gen 4a (2026) · Graph-Part `DA3` (Unposed)** | **`26.33`** (`2.9×` vs Naive DA3) | **`78.4%`** | **`57.0%`** | **`6.23°`** (`7.5×↓`) | `60k/cluster` (`120k–180k` total) | `3.4s` DA3 only |
| **Gen 4 Routed Hybrid (BA+DA3 / DA3 Rescue)** | **`47.17`** (`+5.25` vs COLMAP) | **`78.4%`** | **`57.0%`** | `0.29°–7.23°` | `60k/cluster` (`120k–180k` total) | Preserves BA poses on 3 textured scenes + DA3 on `stairs` |

*Methodological note: The 504px composite row (`47.17`) combines Gen 2 BA poses with Gen 4a `stairs` (`13.46`). To eliminate any stitched-metric ambiguity, Experiment **`E06`** ([`scripts/run_routed_hybrid_benchmark.py`](scripts/run_routed_hybrid_benchmark.py) → [`routed_hybrid_summary.json`](benchmarks/foundation_4gen/routed_hybrid_summary.json)) executes the single unified `run_routed_hybrid_3d` pipeline end-to-end on RTX 5070 Ti (`DA3-BASE 392px`, single-model BA coherence gate + CGRSB), scoring **`45.98` real end-to-end macro IMC25** (`ETs 59.46`, `haiper 60.82`, `theater+church 54.55`, `stairs 9.09` auto-routed to Path B) while lifting **`12,069,921` raw pre-cap dense 3D points** (`1.15M–4.29M` per scene) in **`6.01s` total DA3 GPU forward time** (`peak VRAM ≤ 2.18 GB`). Binary little-endian `.ply` with view-consistent normals ([`ets_hybrid_sample_binary.ply`](docs/data/ets_hybrid_sample_binary.ply), `32.7 KB` vs `270 KB` ASCII) and connectivity-safe degree-floor pruning ([`lizard_pond_safe_pruner_ablation.json`](benchmarks/cluster_13scenes/lizard_pond_safe_pruner_ablation.json): `+0.53` IMC25, `+9` registered views on `lizard_pond`) are also bundled and unit-tested.*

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
| | **Graph-Part `DA3-BASE` (504px)** | **`13.46`** | `50.0%` | `10.6%` | `17.0%` | **`7.23°`** | `180,000` *(3×60k cap)* | **`3.5s`** |
| **`haiper` (54)** | COLMAP SIFT | `58.30` | `68.9%` | `76.2%` | `76.2%` | `0.22°` | `5,122` | `123.5s` |
| | ALIKED + LightGlue | `60.82` | `63.5%` | `94.6%` | `94.6%` | `0.32°` | `7,483` | `64.2s` |
| | Naive `DA3-BASE` (504px) | `8.70` | `33.3%` | `40.0%` | `48.1%` | `27.62°` | `60,000` | `4.6s` |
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

Across all 13 IMC25 multi-scene datasets (**1,945 real photos**, **19,986 verified graph edges**), **GPU `DINOv2 + ALIKED + LightGlue`** raises macro IMC25 over **CPU `COLMAP SIFT`** from **`51.55` → `60.11` (`+8.56`)** while reducing wall-clock runtime by **`4.2×`** (`4.18h` CPU → `1.00h` GPU on RTX 5070 Ti). Routing textureless `stairs` through `DA3` (`504px`) brings the 13-scene macro mean to **`61.15` (`+9.60`)**. Under strict 13-fold LODO CV (`p=0.50`), our Match-Graph Edge Pruner achieves `ROC-AUC = 0.8392`, `PR-AUC = 0.9885`, and strong gains on contaminated multi-scene graphs (`fbk_vineyard`: `39.99 → 57.22`, `theater+church`: `54.92 → 63.41`), **but is net negative on the 13-scene macro mean (`60.11 → 59.70`, `-0.41`)** due to domain-shift over-pruning on `lizard_pond` (`61.77 → 39.63`). The shipped inference weights (`models/edge_pruner_lodo.json`, `default_threshold=0.45`) are refit on all 13 datasets after LODO evaluation ([`E05`](experiments/E05_cluster_13scenes_lodo.json)).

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
- **Cold model load:** `3.30s` · **Warm throughput:** `10.0–11.1 imgs/sec` across `16–76` views (`378×378` center-cropped mixed aspect ratio).
- **Graph partitioning bounds GPU memory:** splitting `76` photos into two clusters (`38 + 38`) reduces peak VRAM from **`4.83 GB → 3.34 GB` (`-31.0%`)** and cuts warm end-to-end runtime `7.62s → 6.73s` (`1.13×`; note: the earlier `29.4s → 4.7s` gap in `summary.json` reflected first-pass/unpartitioned overhead on the full 4-gen benchmark script).

![RTX 5070 Ti GPU Latency and Peak VRAM Scaling](docs/assets/system_profile_scaling.png)

---

## Web Service, Docker, `.PLY` / 3DGS Export & 30-Second Quickstart

`spatial-imc` ships a unified production orchestrator ([`orchestrator.py`](spatial_imc/foundation/orchestrator.py)) shared by both the CLI and hardened FastAPI service ([`server.py`](spatial_imc/web/server.py)):
- **SQLite-persisted GPU-serialized queue** (`max_queued=8`, atomic admission control, `20 MB`/file & `150 MB`/job caps, Pillow image verification, stale workspace eviction)
- **Full multi-cluster export**: per-cluster voxel-downsampled **Binary `.PLY` with view-consistent normals**, `cameras.json`, **Nerfstudio / 3DGS `transforms.json`**, **COLMAP `sparse_txt/`**, and unified **`bundle.zip`** (`/api/jobs/{job_id}/bundle.zip`)
- **Automatic CUDA OOM resolution fallback** (`504 → 392 → 280`) and multi-stage Docker (`--target dashboard` CPU vs. `--target full --build-arg INSTALL_DA3=1` GPU with NVIDIA passthrough in `docker-compose.yml`).

### Which Mode Should I Use?

| Mode (`--method`) | Best For | Hardware | Outputs |
|---|---|---|---|
| **`routed_hybrid`** *(Default)* | Mixed real-world photos (landmarks + distractors + weak-texture rooms) | CUDA GPU (≥ 8 GB) | Binary `.PLY` (+normals), `cameras.json`, `transforms.json`, `sparse_txt/`, `bundle.zip` |
| **`graph_da3`** | Fast multi-scene dense preview without running COLMAP BA | CUDA GPU (≥ 6 GB) | Same multi-cluster bundle (unposed DA3 + CGRSB) |
| **`aliked_lightglue`** | Sparse high-precision SfM only (no foundation depth model needed) | CUDA GPU / CPU | Binary `.PLY` + `cameras.json` |
| **`colmap_sift`** | Classical deterministic SfM baseline on textured scenes | CPU-only | Binary `.PLY` + `cameras.json` |

### Quickstart

```bash
# 1. Lightweight web dashboard, benchmark API & CI verification (CPU-only, < 15s)
pip install -e ".[web]"
python scripts/run_ci.py                    # Unit/API tests + 6/6 Spec Gate + link check
spatial-imc serve --host 127.0.0.1 --port 8080

# 2. Full GPU vision + Depth Anything 3 reconstruction stack
pip install -e ".[all]"
pip install --no-deps "git+https://github.com/ByteDance-Seed/Depth-Anything-3.git"
spatial-imc reconstruct <scene_dir> --method routed_hybrid --out-dir out_3d
```

### Downstream 3DGS / Nerfstudio / Blender Integration

Every reconstructed cluster in `out_3d/clusters/cluster_k/` (or `bundle.zip` from `GET /api/jobs/{job_id}/bundle.zip`) is directly consumable downstream:
- **MeshLab / CloudCompare / Blender**: open `model.ply` directly (compact little-endian binary PLY with RGB colors and view-consistent unit normals).
- **Nerfstudio / gsplat / 3DGS (Turnkey Bridge)**: assemble a clean, outlier-free 3DGS training workspace in one command using [`scripts/export_to_3dgs.py`](scripts/export_to_3dgs.py):

```bash
python scripts/export_to_3dgs.py --cluster-dir out_3d/clusters/cluster_0 --images-dir <scene_dir> --out-dir gs_workspace
ns-train splatfacto --data gs_workspace
```

> **Engineering highlights (`v3.7.0`)**: Two-Pass Clean BA (connectivity-safe LODO pruning purges doppelganger edges *before* COLMAP BA), Umeyama **Sim(3)** overlapping submap fusion (`split_cluster_with_overlap` + `merge_overlapping_submap_poses`) for large single scenes, and **Capture-and-Verify QA Radar** flagging weak-connectivity cameras & single-edge bridges in both CLI JSON and the 3D Web Studio UI.

<details>
<summary>Project Structure & References</summary>

<br/>

```text
spatial-imc/
├── spatial_imc/
│   ├── foundation/
│   │   ├── orchestrator.py             # Unified Two-Pass Clean BA + Capture QA orchestrator (CLI + API)
│   │   ├── da3_reconstructor.py        # Depth Anything 3 + voxel sampling + Binary PLY + 3DGS export
│   │   ├── cgrsb.py                    # Confidence-Guided Recursive Spectral Bisection
│   │   └── hybrid_pipeline.py          # Iterative Tarjan cut, Sim(3) submap fusion & topology router
│   ├── graph_ml/edge_pruner.py         # LODO calibrated + connectivity-safe match-graph edge pruner
│   ├── matching/                       # ALIKED & confidence-gated LightGlue matchers
│   ├── retrieval/dinov2_retriever.py   # DINOv2 top-K visual retrieval
│   ├── reconstruction/                 # Cluster benchmark, ablation runner, Binary PLY & 3DGS exporters
│   ├── web/                            # FastAPI server, SQLite-persisted GPU job manager & 3D Studio UI
│   └── cli.py                          # CLI: serve | reconstruct | ablate | check-specs
├── scripts/                            # CI runner, E06 benchmark & turnkey 3DGS bridge (export_to_3dgs.py)
├── .github/workflows/ci.yml            # GitHub Actions matrix CI (Python 3.10 & 3.12 · 60/60 tests + Spec Gate)
├── docs/                               # GitHub Pages 3D showcase, ENGINEERING_DESIGN.md & visual assets
├── experiments/                        # Machine-checked experiment ledgers (E01–E06)
├── benchmarks/                         # Saved 4-generation GPU and 13-scene cluster logs
└── tests/                              # 60 unit, contract, persistence & API tests
```

- **Depth Anything 3** (ByteDance-Seed, ICLR 2026) — [`da3_reconstructor.py`](spatial_imc/foundation/da3_reconstructor.py)
- **VGGT** (Wang et al., CVPR 2025) — `RRA@5°/15°` relative pose evaluation
- **LightGlue & ALIKED** (ICCV 2023 / TCSVT 2023) — [`aliked_matcher.py`](spatial_imc/matching/aliked_matcher.py), [`lightglue_matcher.py`](spatial_imc/matching/lightglue_matcher.py)
- **COLMAP** (Schönberger & Frahm, CVPR 2016) — [`cluster_benchmark.py`](spatial_imc/reconstruction/cluster_benchmark.py)

</details>


---

## `v3.8.0` Production Hardening & Verified E07 Benchmark (RTX 5070 Ti)

Experiment **[`E07`](experiments/E07_v38_monotone_clean_ba_and_crop.json)** ([`v38_full_benchmark.json`](benchmarks/foundation_4gen/v38_full_benchmark.json)) executes the unified `v3.8.0` pipeline end-to-end on real IMC25 datasets (`DA3-BASE 504px`, monotone non-negative LODO pruner, real COLMAP Two-Pass Clean BA, true depth-gradient surface normals, exact mixed-aspect batch center-crop intrinsics inversion, and multi-BA-submodel routing):

- **4-Scene Macro IMC25**: Unpruned BA **`43.80`** → Two-Pass Clean BA **`45.03`** (`theater+church` **`54.92 → 63.75`**, `+8.82`) → **`v3.8.0` Routed Hybrid `47.48`** (`ETs 57.53 / RRA@5=100%`, `stairs 10.89 / medRot=12.15°`, `haiper 57.74`, `theater+church 63.75` with `2/2` mixed-aspect crop-compensated clusters).
- **Dense Geometry**: **`19,819,753`** raw valid pre-cap 3D points with true surface unit normals in **`12.25s`** total DA3 GPU forward time (peak VRAM `≤ 3.89 GB`).
- **Real Sim(3) Overlapping Submap Fusion** (`theater+church` 2×24 views, 6 overlap): `aligned=True`, `RANSAC inliers=4/6`, `scale=1.1478`, `rmse=0.0202`, `merged_cameras=42`, `fused_points3d=100,000` (`5.75s`).
- **Production & Horizontal Scaling**: Opt-in `RedisJobQueue` + `S3/MinIO` `ArtifactStore` + `spatial-imc worker` (`docker-compose.yml --profile distributed`), SQLite WAL mode, shared `gpu_lock` guarding `/api/match/live`, API-key auth, per-IP rate limiting, chunked upload limits, `DELETE /api/jobs/{id}`, Prometheus `/api/metrics`, decompression-bomb protection, Zip-Slip protection, non-root Dockerfile, `.dockerignore`, and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
