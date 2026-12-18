# Spatial-IMC v3.5 · Engineering Architecture, Paper Lineage & Baseline-to-SOTA Story

## 1. The Scientific Problem: Unstructured Multi-Scene SfM & "Visual Doppelgangers"

Real-world 3D reconstruction from unorganized photo collections (drone surveys, crowd-sourced heritage photos, multi-room robotic inspection) faces two opposing failure modes simultaneously:

1. **Fragmentation Collapse (Low Recall)**: Under wide baselines, illumination shifts, or repetitive architecture (e.g., `stairs`), hand-crafted features lose correspondences. The match graph shatters into single-edge **bridges** and fragile **articulation hubs**, causing incremental Structure-from-Motion (SfM) to fail initialization (`0 / 51` registered views).
2. **Doppelganger Over-Merging (False Precision)**: Inspired by **Doppelgangers** (*Cai et al., ICCV 2023*), modern learned matchers achieve such high recall that visually deceptive, physically distinct structures (e.g., twin sculptures `ET` vs. `another_ET`, or symmetric architectural splits `stairs_split_1` vs. `stairs_split_2`) accumulate geometrically consistent RANSAC inliers across scenes—collapsing separate 3D worlds into one distorted coordinate frame and destroying multi-scene clustering scores.

---

## 2. Baseline → Modern SOTA → Frontier Landscape

| Paradigm | Representative Papers | Role in `Spatial-IMC v3.5` | Strengths & Failure Modes |
|---|---|---|---|
| **Classical Baseline** | **COLMAP + SIFT** (*Schönberger & Frahm, CVPR 2016*) | Implemented baseline (`colmap_sift`) | Sub-pixel accuracy on textured scenes; collapses on repetitive `stairs` (`0/51`) and $O(N^2)$ exhaustive scaling. |
| **Global Visual Retrieval** | **DINOv2** (*Oquab et al., TMLR 2024*) | Implemented (`spatial_imc/retrieval/dinov2_retriever.py`) | Compresses $O(N^2)$ pairs to $O(N \cdot K)$ top-25 candidates and provides semantic cosine similarity. |
| **Learned Sparse SOTA** | **ALIKED** (*Zhao et al., IEEE TIM 2023*) + **LightGlue** (*Lindenberger et al., ICCV 2023*) | Implemented (`spatial_imc/matching/aliked_matcher.py`, `lightglue_matcher.py`) | Adaptive early-exit attention boosts registration (`haiper` 54/54, `theater_church` +10.48), but amplifies doppelganger cross-scene false edges without graph pruning. |
| **Visual Disambiguation (LODO ML)** | Inspired by **Doppelgangers** (*Cai et al., ICCV 2023*) | Implemented & LODO-trained (`spatial_imc/graph_ml/edge_pruner.py`) | 14-D multi-modal edge classifier (DINOv2 cosine + LightGlue confidence quantiles + RANSAC geometry + Jaccard common-neighbor topology) evaluated via strict 13-dataset LODO CV (ROC-AUC 0.8392; documented net macro `-0.41` trade-off due to `lizard_pond` over-pruning). |
| **3D Foundation + Topology Routing** | **Depth Anything 3** (*2025/2026*), **VGGT** (*CVPR 2025*), **MASt3R** (*ECCV 2024*) | Implemented (`spatial_imc/foundation/da3_reconstructor.py`, `cgrsb.py`, `hybrid_pipeline.py`) | Topology-partitioned & CGRSB-verified feed-forward 3D lifting (`run_routed_hybrid_3d`): Path A feeds BA `input_extrinsics` into DA3 when BA succeeds; Path B rescues textureless scenes (`stairs`) via unposed DA3. |

---

## 3. Why Our 4-Stage Engineering Architecture Improves Over Traditional Pipelines

```mermaid
flowchart LR
    IMG[Unorganized Photos<br/>13-Scene / User Upload] --> RET[Stage 1 · DINOv2 Retrieval<br/>O(N·K) Top-25 Candidates]
    RET --> MATCH[Stage 2 · ALIKED + LightGlue<br/>GPU Singleton Cache · Early-Exit]
    MATCH --> VER[Stage 3 · RANSAC Verification<br/>+ 14-D Edge Feature Extraction]
    VER --> PRUNE[Stage 4 · LODO Match-Graph Pruner<br/>Prune Doppelganger / Outlier Edges]
    PRUNE --> SFM[COLMAP Incremental SfM<br/>+ largest-first Non-Overlap Export]
    SFM --> PLY[.PLY 3D Point Cloud<br/>+ cameras.json + 3D Web Studio]
```

1. **Speed & Scalability**: Replacing $O(N^2)$ exhaustive matching with `DINOv2` top-$K$ retrieval + GPU singleton model caching (`MODEL_CACHE`) avoids reloading weights per request and scales smoothly to 200+ image landmark collections.
2. **Simultaneous High Recall & High Clustering Purity**: `ALIKED + LightGlue` recovers difficult wide-baseline views (`haiper` 42 → 54/54, `theater_church` 55 → 74/76), while `MatchGraphEdgePruner` removes cross-scene doppelganger edges before bundle adjustment.
3. **Observability & Spec-Driven Discipline**: Instead of opaque black-box failures, `spatial_imc.diagnostics.match_graph` quantitatively flags bridges & articulation hubs, while `spatial_imc.governance.spec_gate` enforces pre-registered single-variable hypotheses and preserves negative experiments (`E02`).

---

## 4. Production Deployment & Real-World Engineering Applications

- **3D Gaussian Splatting (3DGS) / NeRF Upstream Ingestion**: Raw phone/drone photo dumps are uploaded to `POST /api/reconstruct` (or `spatial-imc` CLI), automatically separated into clean scenes with distractors rejected, and exported as standard **`.ply` point clouds + `cameras.json`** camera extrinsics ready for 3DGS, MeshLab, CloudCompare, or Blender.
- **Field Capture QA ("Capture-and-Verify")**: Engineers inspect live 3D sparse previews and match-graph bridges in the browser before leaving the site, immediately catching under-covered angles.
- **Containerized Microservice Delivery**: Ships with `pyproject.toml`, `Dockerfile` (with `/api/health` readiness probe), `docker-compose.yml`, `Makefile`, and Slurm cluster templates (`scripts/run_107_imc.sbatch`).
