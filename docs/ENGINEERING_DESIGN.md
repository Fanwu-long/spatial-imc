# Spatial-IMC v3.9 · Engineering Architecture, Paper Lineage & Production Deployment

## 1. The Scientific Problem: Unstructured Multi-Scene SfM & "Visual Doppelgangers"

Real-world 3D reconstruction from unorganized photo collections (drone surveys, crowd-sourced heritage photos, multi-room robotic inspection, 3DGS ingest pipelines) faces two opposing failure modes simultaneously:

1. **Fragmentation Collapse (Low Recall)**: Under wide baselines, illumination shifts, or repetitive textureless architecture (e.g., `stairs`), hand-crafted and learned sparse matchers lose correspondences. The match graph shatters into fragile **bridges** and **articulation hubs**, causing incremental Structure-from-Motion (SfM) to fail initialization (`0 / 51` registered views).
2. **Doppelganger Over-Merging & Cross-Scene Attention Collapse**: Inspired by **Doppelgangers** (*Cai et al., ICCV 2023*), high-recall matchers merge physically distinct structures (`ET` vs. `another_ET`), while feed-forward 3D foundation transformers (**Depth Anything 3**, **VGGT**) assume every input photo belongs to one scene—merging mixed photo dumps into a single corrupted coordinate frame (`ETs = 0.00` IMC25) and scaling VRAM quadratically.

---

## 2. Baseline → Modern SOTA → Frontier Landscape

| Paradigm | Representative Papers | Role in `Spatial-IMC v3.9` | Strengths & Failure Modes |
|---|---|---|---|
| **Classical Baseline** | **COLMAP + SIFT** (*Schönberger & Frahm, CVPR 2016*) | Implemented baseline (`colmap_sift`) | Sub-pixel accuracy on textured scenes; collapses on repetitive `stairs` (`0/51`) and $O(N^2)$ exhaustive scaling. |
| **Global Visual Retrieval** | **DINOv2** (*Oquab et al., TMLR 2024*) | Implemented (`spatial_imc/retrieval/dinov2_retriever.py`) | Compresses $O(N^2)$ pairs to $O(N \cdot K)$ top-25 candidates and provides semantic cosine similarity. |
| **Learned Sparse SOTA** | **ALIKED** (*Zhao et al., IEEE TIM 2023*) + **LightGlue** (*Lindenberger et al., ICCV 2023*) | Implemented (`spatial_imc/matching/aliked_matcher.py`, `lightglue_matcher.py`) | Adaptive early-exit attention boosts registration (`haiper` 54/54, `theater_church` +10.48), but amplifies doppelganger cross-scene false edges without graph pruning. |
| **Visual Disambiguation (LODO ML)** | Inspired by **Doppelgangers** (*Cai et al., ICCV 2023*) | Implemented & LODO-trained (`spatial_imc/graph_ml/edge_pruner.py`) | **5-D active monotone** geometric+topology classifier (`log_inliers`, `inlier_ratio`, `deg_min_norm`, `deg_max_norm`, `common_neighbors_jaccard`; remaining 9 dims zeroed in compat 14-D schema) with **connectivity-safe degree-floor protection** (`min_node_degree=3`, `min_rescue_prob=0.20`). |
| **3D Foundation + CGRSB + Topology Routing** | **Depth Anything 3** (*ICLR 2026*), **VGGT** (*CVPR 2025*) | Unified Orchestrator (`spatial_imc/foundation/orchestrator.py`, `hybrid_pipeline.py`, `cgrsb.py`, `da3_reconstructor.py`) | BA-coherent clusters route directly to Path A (pose-conditioned DA3 lift); collapsed clusters route to Path B (CGRSB confidence-verified spectral bisection + unposed DA3 rescue). |

---

## 3. Unified Algorithm & Topology-Routed Dataflow (`v3.9`)

Both `spatial-imc reconstruct` (CLI) and `POST /api/reconstruct` (FastAPI) execute the exact same unified orchestrator (`spatial_imc/foundation/orchestrator.py`):

```mermaid
flowchart TB
    IN["Unordered Multi-Scene Photos<br/>(Mixed Landmarks · Doppelgangers · Outliers · Textureless Interiors)"]

    subgraph S1["Stage 1 · Retrieval, Matching & Sparse BA"]
        RET["DINOv2 Top-K Retrieval<br/>O(N²) → O(N·K)"]
        MAT["ALIKED + LightGlue + RANSAC<br/>14-D Verified Edge Observations"]
        BA["COLMAP Incremental Sparse BA<br/>Single-Model Coherent (R, t, K)"]
        RET --> MAT --> BA
    end

    subgraph S2["Stage 2 · Connectivity-Safe Graph Partitioning"]
        PRUNE["Monotone 5-D LODO Pruner (14-D schema)<br/>Degree-Floor Safe (min_deg=3, rescue≥0.20)"]
        TARJAN["Iterative Tarjan Weak-Bridge Cut<br/>+ Spectral VRAM Split (max_cluster_size=128)"]
        PRUNE --> TARJAN
    end

    OUTLIER(["Rejected Outliers / Noise"])
    TARJAN -. "component < min_size" .-> OUTLIER

    ROUTER{"Topology Router (Per Cluster)<br/>BA Registered ≥ 40% AND Sparse Pts ≥ 200 ?"}

    subgraph PA["Path A · BA Pose-Conditioned DA3 Dense Lift"]
        DA3_A["Inject Single-Model BA Extrinsics & Intrinsics<br/>Preserves 0.29° BA Accuracy · Skips Redundant CGRSB"]
    end

    subgraph PB["Path B · CGRSB Confidence-Guided Spectral Rescue"]
        DA3_B["Unposed DA3 Probe<br/>Read Mean Geometric Confidence c₀"]
        GATE{"c₀ < 2.4 ?"}
        SPEC["Fiedler Normalized-Cut Bisection<br/>Reconstruct (C_L, C_R) & Measure Gain c_split / c₀"]
        ACC{"Gain ≥ 1.12× ?"}
        KEEP["Accept Cluster & Reuse DA3 Output"]
        DA3_B --> GATE
        GATE -- "Yes" --> SPEC --> ACC
        ACC -- "Yes (Recurse)" --> DA3_B
        ACC -- "No (Revert & Clean Temp)" --> KEEP
        GATE -- "No (Pure)" --> KEEP
    end

    OUT["Multi-Cluster 3D Asset Delivery<br/>Voxel-Downsampled Binary .PLY (+Normals) · cameras.json · 3DGS transforms.json · COLMAP sparse_txt · bundle.zip"]

    IN --> S1 --> S2 --> ROUTER
    ROUTER -- "Yes (Textured / Coherent BA)" --> PA --> OUT
    ROUTER -- "No (Textureless / BA Collapse)" --> PB --> OUT
```

---

## 3.1 Canonical Default Parameters (`v3.9`, Synchronized With `README.md`)

| Knob | Default | Role / Operational Guidance |
|---|---|---|
| `--ba-threads` | `1` | Keep `1` for reproducible deterministic benchmarks; increase only for non-canonical throughput |
| `--edge-threshold` | `0.45` | Monotone 5-D LODO edge pruner threshold; lower to `0.30–0.35` on dense single-landmark captures (`haiper`, `lizard_pond`) |
| `--min-ratio` / `--min-sparse` | `0.40` / `200` | Topology router BA-trust gate (`ρ* = 0.40`, `s* = 200`); raise `min-ratio` to `0.60` if sparse partial BA models hurt your scenes |
| `--max-cluster-size` | `128` | Spectral split cap per cluster (`|C| ≤ 128`); lower to `48–64` on GPUs with `< 12 GB` VRAM |
| `--process-res` | `504` | DA3 inference resolution; lower to `378` for faster previews or tight VRAM |

---

## 4. Production FastAPI & GPU-Serialized Service Architecture

```mermaid
flowchart LR
    CLIENT["Client<br/>Web 3D Studio · CLI · Downstream 3DGS Pipeline"]

    subgraph API["FastAPI Ingestion & Control Plane"]
        VAL["Validation & Quota Guard<br/>20 MB/file · 150 MB/job · Pillow Image Verification"]
        MATCH["POST /api/match/live<br/>asyncio.to_thread Non-Blocking Pair Matcher"]
        SUBMIT["POST /api/reconstruct<br/>Atomic Queue Admission (max_queued=8)"]
        SERVE["GET /api/jobs/{id}/clusters/{k}/* & /bundle.zip<br/>Per-Cluster 3D Preview, Binary .PLY & 3DGS Export"]
    end

    subgraph EXEC["GPU Serialized Execution Plane"]
        DB[("SQLite Job Store<br/>jobs.sqlite3 (Survives Restarts)")]
        WORKER["Single GPU Worker (max_workers=1)<br/>Singleton Model Cache + OOM Res Fallback (504→392→280)"]
        ORCH["Unified Orchestrator<br/>orchestrator.py → hybrid_pipeline.py → da3_reconstructor.py"]
        DB <--> WORKER --> ORCH
    end

    subgraph ART["Artifacts & Downstream Ecosystem"]
        WS[("Bounded Job Workspaces<br/>LRU Stale Eviction")]
        ECO["3DGS / Nerfstudio / Blender / MeshLab / CloudCompare"]
        WS --> ECO
    end

    CLIENT --> VAL
    VAL --> MATCH
    VAL --> SUBMIT --> DB
    CLIENT --> SERVE --> WS
    ORCH --> WS
```

---

## 5. Production Deployment & Real-World Engineering Applications

- **3D Gaussian Splatting (3DGS) & Nerfstudio Upstream Ingestion**: Upload raw phone/drone photo dumps to `POST /api/reconstruct` (or `spatial-imc reconstruct`), separate mixed scenes via **Two-Pass Clean BA** (monotone non-negative LODO pruning before COLMAP BA), reject distractors, invert mixed-aspect DA3 center-crop intrinsics back to source resolution, and download `bundle.zip` containing per-cluster **Binary `.PLY` (XYZ + RGB + true depth-gradient surface normals)**, **Nerfstudio `transforms.json`**, and **COLMAP `sparse_txt/`** — ready for 1-line conversion via `scripts/export_to_3dgs.py`.
- **Field Capture QA ("Capture-and-Verify")**: `compute_capture_qa` inspects the surviving match graph for single-edge bridges, degree-≤2 weak cameras, and isolated outliers, surfacing a 0–100% coverage score and concrete retake recommendations directly in the FastAPI response and Web 3D Studio UI.
- **Large Single-Scene Scaling**: `split_cluster_with_overlap` + `merge_overlapping_submap_poses` (RANSAC Umeyama **Sim(3)** alignment with scale/RMSE gating) + `fuse_submap_pointclouds_sim3` partition oversized single scenes into bounded-VRAM overlapping submaps and fuse both poses and point clouds into `fused_global.ply`.
- **Single-Node Hardening & Distributed Multi-Node Scaling**: Supports SQLite WAL + shared `gpu_lock` + API-key auth + rate limiting + Prometheus `/api/metrics` + 40 MP decompression-bomb guard standalone, or stateless FastAPI replicas + `RedisJobQueue` (retry/DLQ) + `S3/MinIO` `ArtifactStore` + `spatial-imc worker` (`docker compose --profile distributed up -d`). See [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md) for commercial model license inventory.
