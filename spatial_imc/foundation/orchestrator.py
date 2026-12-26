"""Unified end-to-end Spatial-IMC Topology-Routed Hybrid 3D Orchestrator.

Serves as the single execution engine shared by:
  - ``spatial-imc reconstruct`` CLI
  - ``POST /api/reconstruct`` FastAPI backend
  - Programmatic Python API and benchmark runners

Pipeline stages:
  1. Stage 1 (Frontend & Sparse BA): Runs ``DINOv2`` top-K retrieval +
     ``ALIKED + LightGlue`` geometric verification + COLMAP incremental BA when
     the full vision stack is installed (gracefully degrading to DINOv2
     retrieval graph with explicit diagnostics when ``pycolmap``/vision extras
     are absent or disabled).
  2. Stage 2 (Graph Cleaning & Partitioning): Applies the shipped LODO
     ``MatchGraphEdgePruner`` with connectivity-safe degree-floor protection
     (``min_node_degree=3``, ``min_rescue_prob=0.20``), followed by iterative
     Tarjan weak-bridge cutting and spectral VRAM-bounded splitting.
  3. Stage 3 (Topology-Routed Reconstruction + CGRSB):
     - Path A (``ba_pose_conditioned_da3``): Feeds coherent BA extrinsics &
       intrinsics directly into Depth Anything 3 (preserving sub-degree BA poses
       while lifting voxel-uniform dense RGB + normals Binary ``.PLY``).
     - Path B (``unposed_da3_rescue``): Runs CGRSB confidence-guided spectral
       bisection + unposed DA3 rescue on BA-collapsed / weak-texture clusters.
  4. Stage 4 (Multi-Cluster Packaging): Exports per-cluster Binary ``.PLY``,
     ``cameras.json``, Nerfstudio/3DGS ``transforms.json``, COLMAP text model,
     and a unified multi-scene ``bundle.zip``.
"""
from __future__ import annotations

from contextlib import closing
from dataclasses import dataclass, field
import json
from pathlib import Path
import sqlite3
from typing import Any
from collections.abc import Callable, Mapping
import zipfile

import numpy as np

from spatial_imc.diagnostics._fold.constants import COLMAP_PAIR_ID_STRIDE
from spatial_imc.foundation.da3_reconstructor import DA3Config
from spatial_imc.foundation.hybrid_pipeline import (
    FoundationSceneBenchmark,
    GraphPartitionResult,
    RoutingPolicy,
    _find_bridges,
    fuse_submap_pointclouds_sim3,
    list_scene_images,
    merge_overlapping_submap_poses,
    partition_match_graph_to_clusters,
    run_naive_foundation_3d,
    run_routed_hybrid_3d,
)
from spatial_imc.graph_ml.edge_pruner import (
    EdgeObservation,
    MatchGraphEdgePruner,
    build_edge_feature_matrix,
)

DEFAULT_PRUNER_PATH = Path(__file__).resolve().parents[2] / "models" / "edge_pruner_lodo.json"


@dataclass
class OrchestratorConfig:
    """Configuration for unified end-to-end multi-scene 3D reconstruction."""

    method: str = "routed_hybrid"  # routed_hybrid | partition_ff | partition_only | graph_da3 | naive_da3
    foundation_backend: str = "da3"  # da3 | pi3 | vggt
    model_id: str = "depth-anything/DA3-BASE"
    process_res: int = 504
    max_points: int = 60_000
    min_score: float = 0.25
    edge_threshold: float = 0.45
    weak_bridge_threshold: float = 0.62
    top_k: int = 25
    use_cgrsb: bool = True
    enable_sparse_ba: bool = True
    enable_fold_guard: bool = False
    fold_repair: str = "crosscut"  # crosscut | dpp (Loop-Triggered Surgical Doppelgangers++)
    dpp_threshold: float = 0.5
    prune_mode: str = "clique_guard"  # clique_guard | monotone | ood_safe | off
    use_connectivity_safe_pruner: bool = True
    pruner_min_node_degree: int = 3
    pruner_min_rescue_prob: float = 0.20
    pruner_weights_path: Path | None = None
    max_cluster_size: int | None = 64
    enable_sim3_overlap: bool = True
    overlap_size: int = 6
    strict_frontend: bool = False
    binary_ply: bool = True
    sampling_method: str = "voxel"
    normal_mode: str = "surface"
    rescale_intrinsics_to_source: bool = True
    export_3dgs: bool = True
    device: str | None = None


@dataclass
class SparseFrontendOutput:
    """Structured output returned by the sparse matching + BA frontend."""

    frontend_mode: str  # "aliked_lightglue_ba" | "dinov2_retrieval_only" | "complete_fallback"
    edges: list[tuple[str, str]]
    edge_weights: dict[tuple[str, str], float]
    edge_observations: list[EdgeObservation] = field(default_factory=list)
    ba_poses_by_image: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray | None]] = field(
        default_factory=dict
    )
    ba_model_id_by_image: dict[str, str] = field(default_factory=dict)
    ba_sparse_points: int = 0
    ba_sparse_points_by_model: dict[str, int] = field(default_factory=dict)
    ba_models_dir: str | None = None
    pruned_edge_probs: dict[tuple[str, str], float] = field(default_factory=dict)
    pruner_applied: bool = False
    pruner_backoff_skipped: bool = False
    fold_guard_summary: dict[str, Any] | None = None
    collapse_fallback_triggered: bool = False
    warnings: list[str] = field(default_factory=list)


@dataclass
class EndToEndResult:
    """Complete result from ``run_end_to_end_routed_hybrid``."""

    benchmark: FoundationSceneBenchmark
    predictions: dict[str, tuple[str, np.ndarray | None, np.ndarray | None]]
    frontend_mode: str
    pruner_applied: bool
    partition: GraphPartitionResult | None
    bundle_zip_path: str | None
    diagnostics: dict[str, Any] = field(default_factory=dict)


def extract_ba_poses_from_models(
    models_dir: Path,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray, np.ndarray | None]], dict[str, str], int]:
    """Load largest-first non-overlapping COLMAP BA (R, t, K) poses, model IDs & sparse point count."""
    poses, model_ids, total_pts, _ = extract_ba_poses_with_model_counts(models_dir)
    return poses, model_ids, total_pts


def extract_ba_poses_with_model_counts(
    models_dir: Path,
) -> tuple[dict[str, tuple[np.ndarray, np.ndarray, np.ndarray | None]], dict[str, str], int, dict[str, int]]:
    """Load largest-first COLMAP BA poses, model IDs, total sparse pts & per-model sparse pts."""
    import pycolmap

    recs: list[tuple[int, int, Path, Any]] = []
    if models_dir.is_dir():
        for d in sorted(p for p in models_dir.iterdir() if p.is_dir()):
            try:
                r = pycolmap.Reconstruction(str(d))
                if r.num_reg_images() >= 3:
                    recs.append((r.num_reg_images(), int(r.num_points3D()), d, r))
            except Exception:
                continue
    recs.sort(key=lambda x: (-x[0], -x[1], x[2].name))

    poses: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray | None]] = {}
    model_ids: dict[str, str] = {}
    model_pts: dict[str, int] = {}
    total_pts = 0
    for m_idx, (_, n_pts, _, rec) in enumerate(recs):
        total_pts += n_pts
        m_tag = f"ba_model_{m_idx}"
        model_pts[m_tag] = int(n_pts)
        for img in rec.images.values():
            if img.name in poses:
                continue
            cfw = img.cam_from_world()
            cam = rec.cameras[img.camera_id]
            k = np.eye(3, dtype=np.float64)
            params = np.asarray(cam.params, dtype=np.float64)
            if len(params) >= 4 and cam.model.name in ("PINHOLE", "OPENCV", "OPENCV_FISHEYE"):
                k[0, 0], k[1, 1], k[0, 2], k[1, 2] = params[0], params[1], params[2], params[3]
            else:
                k[0, 0] = k[1, 1] = params[0]
                k[0, 2], k[1, 2] = params[1], params[2]
            poses[img.name] = (cfw.rotation.matrix().copy(), cfw.translation.copy(), k)
            model_ids[img.name] = m_tag
    return poses, model_ids, total_pts, model_pts


def _read_verified_edges_from_db(db_path: Path) -> set[tuple[str, str]]:
    """Return sorted verified image-name pairs surviving in a COLMAP SQLite database."""
    if not db_path.is_file():
        return set()
    surviving: set[tuple[str, str]] = set()
    with closing(sqlite3.connect(str(db_path))) as con:
        id_to_name = dict(con.execute("SELECT image_id, name FROM images").fetchall())
        for (pid,) in con.execute("SELECT pair_id FROM two_view_geometries").fetchall():
            pid_i = int(pid)
            n0 = id_to_name.get(pid_i // COLMAP_PAIR_ID_STRIDE)
            n1 = id_to_name.get(pid_i % COLMAP_PAIR_ID_STRIDE)
            if not n0 or not n1 or n0 == n1:
                continue
            surviving.add((n0, n1) if n0 < n1 else (n1, n0))
    return surviving


def sync_frontend_with_repaired_db(
    frontend: SparseFrontendOutput,
    repaired_db_path: Path,
) -> int:
    """Filter ``frontend`` edges/weights/observations to surviving pairs in ``repaired_db_path``.

    Returns the number of frontend edges removed to match the fold-repaired database.
    """
    if not repaired_db_path.is_file():
        return 0
    surviving = _read_verified_edges_from_db(repaired_db_path)
    before = len(frontend.edges)
    frontend.edges = [
        e for e in frontend.edges
        if ((e[0], e[1]) if e[0] < e[1] else (e[1], e[0])) in surviving
    ]
    frontend.edge_weights = {
        k: v
        for k, v in frontend.edge_weights.items()
        if ((k[0], k[1]) if k[0] < k[1] else (k[1], k[0])) in surviving
    }
    if frontend.pruned_edge_probs:
        frontend.pruned_edge_probs = {
            k: v
            for k, v in frontend.pruned_edge_probs.items()
            if ((k[0], k[1]) if k[0] < k[1] else (k[1], k[0])) in surviving
        }
    if frontend.edge_observations:
        frontend.edge_observations = [
            obs
            for obs in frontend.edge_observations
            if (
                (obs.image0, obs.image1) if obs.image0 < obs.image1 else (obs.image1, obs.image0)
            )
            in surviving
        ]
    return max(0, before - len(frontend.edges))


def _extract_ba_cluster_points(
    models_dir: Path | None,
    image_names: set[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Extract world 3D sparse points & RGB colors observed by ``image_names`` from COLMAP BA models."""
    if models_dir is None or not models_dir.is_dir() or not image_names:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.uint8)
    try:
        import pycolmap
    except Exception:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.uint8)

    best_rec = None
    best_overlap = 0
    best_pts = -1
    for sub in sorted(p for p in models_dir.iterdir() if p.is_dir()):
        try:
            rec = pycolmap.Reconstruction(str(sub))
            ov = sum(1 for im in rec.images.values() if im.has_pose and im.name in image_names)
            n_pts = int(rec.num_points3D())
            if (ov, n_pts) > (best_overlap, best_pts):
                best_overlap = ov
                best_pts = n_pts
                best_rec = rec
        except Exception:
            continue
    if best_rec is None or best_rec.num_points3D() <= 0:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.uint8)

    pts: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    for p3d in best_rec.points3D.values():
        xyz = np.asarray(p3d.xyz, dtype=np.float32)
        if np.isfinite(xyz).all():
            pts.append(xyz)
            cols.append(np.asarray(p3d.color, dtype=np.uint8))
    if not pts:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.uint8)
    return np.vstack(pts), np.vstack(cols)


def _run_default_sparse_frontend(
    dataset_name: str,
    image_dir: Path,
    image_names: list[str],
    work_dir: Path,
    cfg: OrchestratorConfig,
) -> SparseFrontendOutput:
    """Attempt full ALIKED+LightGlue+BA frontend; cleanly fall back to DINOv2 retrieval."""
    warnings: list[str] = []
    dev = cfg.device or "auto"

    if cfg.enable_sparse_ba and cfg.method == "routed_hybrid":
        try:
            from spatial_imc.reconstruction.cluster_benchmark import (
                build_aliked_lightglue_match_db,
                run_pruned_sfm_from_db,
            )
            from spatial_imc.retrieval.dinov2_retriever import VisualRetriever

            retriever = VisualRetriever(device=dev, allow_fallback=not cfg.strict_frontend)
            db_path, edge_obs, _ = build_aliked_lightglue_match_db(
                dataset_name=dataset_name,
                scene_dir=image_dir,
                image_names=image_names,
                work_dir=work_dir / "sparse_match_db",
                retriever=retriever,
                gt_scene_by_image={},
                top_k=min(cfg.top_k, max(1, len(image_names) - 1)),
                min_score=cfg.min_score,
                device=dev,
            )
            if retriever.backend_name == "histogram_fallback":
                warnings.append(
                    f"VisualRetriever silently degraded to color histogram fallback ({retriever.last_error or 'timm unavailable'})."
                )

            # Two-Pass Clean BA: run connectivity-safe LODO pruning ONCE BEFORE COLMAP
            # incremental BA and cache pruned edge probabilities to avoid double-pruning.
            drop_pairs: set[tuple[str, str]] = set()
            pruned_weights: dict[tuple[str, str], float] = {}
            cleaned_before_ba = False
            pruner_backoff_skipped = False
            pruner_path = cfg.pruner_weights_path or DEFAULT_PRUNER_PATH
            if (
                cfg.prune_mode in ("monotone", "ood_safe", "clique_guard", "edge_clique_guard")
                and cfg.use_connectivity_safe_pruner
                and edge_obs
                and pruner_path.is_file()
            ):
                pruner = MatchGraphEdgePruner.load(pruner_path)
                X = build_edge_feature_matrix(edge_obs)
                probs = pruner.predict_proba(X)
                if cfg.prune_mode == "ood_safe":
                    keep_mask, ood_meta = pruner.keep_mask_ood_safe(
                        edge_obs,
                        X,
                        num_images=len(image_names),
                        base_threshold=cfg.edge_threshold,
                        min_node_degree=cfg.pruner_min_node_degree,
                        min_rescue_prob=cfg.pruner_min_rescue_prob,
                    )
                    if ood_meta.get("ood_mode") != "standard":
                        warnings.append(
                            f"OOD-safe pruner activated mode={ood_meta['ood_mode']} "
                            f"(z={ood_meta['ood_shift_z']:.2f}, eff_th={ood_meta['effective_threshold']:.2f})."
                        )
                    if ood_meta.get("ood_mode") == "skip_ood":
                        pruner_backoff_skipped = True
                elif cfg.prune_mode == "clique_guard":
                    keep_mask, cg_meta = pruner.keep_mask_clique_guarded(
                        edge_obs,
                        X,
                        base_threshold=cfg.edge_threshold,
                        min_node_degree=cfg.pruner_min_node_degree,
                        min_rescue_prob=cfg.pruner_min_rescue_prob,
                    )
                    if cg_meta.get("guard_mode") == "skip_clique_contaminated":
                        pruner_backoff_skipped = True
                        warnings.append(
                            "Clique-contamination guard skipped pruning "
                            f"(drop_frac={cg_meta['drop_frac']:.2f}, f_clq={cg_meta['clique_contamination']:.2f})."
                        )
                elif cfg.prune_mode == "edge_clique_guard":
                    keep_mask, _ecg_meta = pruner.keep_mask_edge_clique_guard(
                        edge_obs,
                        X,
                        base_threshold=cfg.edge_threshold,
                        min_node_degree=cfg.pruner_min_node_degree,
                        min_rescue_prob=cfg.pruner_min_rescue_prob,
                    )
                else:
                    keep_mask = pruner.keep_mask_connectivity_safe(
                        edge_obs,
                        X,
                        threshold=cfg.edge_threshold,
                        min_node_degree=cfg.pruner_min_node_degree,
                        min_rescue_prob=cfg.pruner_min_rescue_prob,
                    )
                if not pruner_backoff_skipped:
                    for obs, prob, kept in zip(edge_obs, probs, keep_mask):
                        key = (obs.image0, obs.image1) if obs.image0 < obs.image1 else (obs.image1, obs.image0)
                        if not kept:
                            drop_pairs.add(key)
                        else:
                            floor_w = float(cfg.weak_bridge_threshold) if cfg.prune_mode == "edge_clique_guard" else float(cfg.edge_threshold)
                            eff = max(float(prob), floor_w)
                            if key not in pruned_weights or eff > pruned_weights[key]:
                                pruned_weights[key] = eff
                    cleaned_before_ba = True

            models_dir, _ = run_pruned_sfm_from_db(
                source_db_path=db_path,
                scene_dir=image_dir,
                image_names=image_names,
                pruned_work_dir=work_dir / "sparse_clean_ba",
                drop_pairs=drop_pairs,
            )
            fold_guard_summary: dict[str, Any] | None = None
            collapse_triggered = False
            repaired_db_for_sync: Path | None = None
            if cfg.enable_fold_guard:
                try:
                    from spatial_imc.diagnostics.fold import run_fold_guarded_clean_ba

                    fg = run_fold_guarded_clean_ba(
                        clean_db_path=work_dir / "sparse_clean_ba" / "database.db",
                        models_dir=models_dir,
                        scene_dir=image_dir,
                        work_dir=work_dir / "sparse_clean_ba",
                        total_images=len(image_names),
                        num_threads=1,
                        repair_mode=str(cfg.fold_repair),
                        dpp_threshold=float(cfg.dpp_threshold),
                    )
                    collapse_triggered = bool(fg.collapse_fallback_triggered)
                    if fg.warnings:
                        warnings.extend(fg.warnings)
                    fold_guard_summary = {
                        "checked_models": list(fg.checked_models),
                        "flagged_models": list(fg.flagged_models),
                        "fold_detected": fg.fold_detected,
                        "n_folded_pred": fg.n_folded_pred,
                        "n_cross_cut_edges_removed": fg.n_cross_cut_edges_removed,
                        "requested_repair_mode": str(cfg.fold_repair),
                        "actual_repair_mode": fg.actual_repair_mode,
                        "fallback_reason": fg.fallback_reason,
                        "repaired_db_path": fg.repaired_db_path,
                        "collapse_fallback_triggered": collapse_triggered,
                        "ba_collapse_stats": fg.ba_collapse_stats.to_dict(),
                    }
                    if fg.fold_detected and fg.repaired_models_dir:
                        models_dir = Path(fg.repaired_models_dir)
                        if fg.repaired_db_path and fg.n_cross_cut_edges_removed > 0:
                            repaired_db_for_sync = Path(fg.repaired_db_path)
                        if fg.actual_repair_mode == "dpp":
                            warnings.append(
                                f"Fold guard repaired detected 180-deg fold via surgical Doppelgangers++ "
                                f"({fg.n_folded_pred} views, {fg.n_cross_cut_edges_removed} low-probability edges filtered)."
                            )
                        else:
                            warnings.append(
                                f"Fold guard repaired detected 180-deg fold via cross-cut blacklisting "
                                f"({fg.n_folded_pred} views, {fg.n_cross_cut_edges_removed} cross-cut edges blacklisted)."
                            )
                    if collapse_triggered:
                        warnings.append(
                            "GT-free BA collapse criterion triggered "
                            f"({'; '.join(fg.ba_collapse_stats.trigger_reasons)}); "
                            f"bypassing BA poses for Path B unposed {str(cfg.foundation_backend).upper()} rescue."
                        )
                except Exception as exc:
                    warnings.append(f"Fold guard skipped ({type(exc).__name__}: {exc}).")
            if collapse_triggered:
                ba_poses, ba_model_ids, ba_pts, ba_model_pts = {}, {}, 0, {}
            else:
                ba_poses, ba_model_ids, ba_pts, ba_model_pts = extract_ba_poses_with_model_counts(models_dir)
            edge_weights: dict[tuple[str, str], float] = {}
            for e in edge_obs:
                key = (e.image0, e.image1) if e.image0 < e.image1 else (e.image1, e.image0)
                ratio = float(e.inliers) / float(max(1, e.raw_matches))
                w = float(min(1.0, (e.inliers / 80.0) * ratio))
                if key not in edge_weights or w > edge_weights[key]:
                    edge_weights[key] = w
            edges = sorted(pruned_weights.keys()) if cleaned_before_ba else sorted(edge_weights.keys())
            fe_out = SparseFrontendOutput(
                frontend_mode="aliked_lightglue_clean_ba" if cleaned_before_ba else "aliked_lightglue_ba",
                edges=edges,
                edge_weights=edge_weights,
                edge_observations=edge_obs,
                ba_poses_by_image=ba_poses,
                ba_model_id_by_image=ba_model_ids,
                ba_sparse_points=ba_pts,
                ba_sparse_points_by_model=ba_model_pts,
                ba_models_dir=str(models_dir) if models_dir.is_dir() else None,
                pruned_edge_probs=pruned_weights,
                pruner_applied=cleaned_before_ba,
                pruner_backoff_skipped=pruner_backoff_skipped,
                fold_guard_summary=fold_guard_summary,
                collapse_fallback_triggered=collapse_triggered,
                warnings=warnings,
            )
            if repaired_db_for_sync is not None:
                sync_frontend_with_repaired_db(fe_out, repaired_db_for_sync)
            return fe_out
        except Exception as exc:
            if cfg.strict_frontend:
                raise
            warnings.append(f"Sparse ALIKED+BA frontend unavailable ({type(exc).__name__}: {exc}); falling back to DINOv2 retrieval.")

    try:
        from spatial_imc.retrieval.dinov2_retriever import VisualRetriever, select_topk_pairs

        retriever = VisualRetriever(device=dev, allow_fallback=not cfg.strict_frontend)
        embs = retriever.embed_images([image_dir / n for n in image_names])
        if retriever.backend_name == "histogram_fallback":
            warnings.append(
                f"VisualRetriever degraded to color histogram fallback ({retriever.last_error or 'timm unavailable'})."
            )
        cands, _ = select_topk_pairs(embs, image_names, top_k=min(15, max(1, len(image_names) - 1)))
        edge_weights = {}
        for c in cands:
            key = (c.name0, c.name1) if c.name0 < c.name1 else (c.name1, c.name0)
            edge_weights[key] = max(edge_weights.get(key, 0.0), float(max(0.0, c.similarity)))
        return SparseFrontendOutput(
            frontend_mode="dinov2_retrieval_only" if retriever.backend_name != "histogram_fallback" else "histogram_fallback",
            edges=sorted(edge_weights.keys()),
            edge_weights=edge_weights,
            warnings=warnings,
        )
    except Exception as exc:
        if cfg.strict_frontend:
            raise
        warnings.append(f"DINOv2 retrieval unavailable ({type(exc).__name__}: {exc}); falling back to complete graph.")
        edges = []
        edge_weights = {}
        for i in range(len(image_names)):
            for j in range(i + 1, len(image_names)):
                key = (image_names[i], image_names[j])
                edges.append(key)
                edge_weights[key] = 1.0
        return SparseFrontendOutput(
            frontend_mode="complete_fallback",
            edges=edges,
            edge_weights=edge_weights,
            warnings=warnings,
        )


def _apply_lodo_pruner(
    frontend: SparseFrontendOutput,
    cfg: OrchestratorConfig,
) -> tuple[list[tuple[str, str]], list[float], dict[tuple[str, str], float], bool]:
    """Score verified edges with the configured pruner (or raw geometric weights when off/backed off)."""
    def _raw_geometric_result() -> tuple[list[tuple[str, str]], list[float], dict[tuple[str, str], float], bool]:
        edges = list(frontend.edges)
        default_w = max(float(cfg.edge_threshold), float(cfg.weak_bridge_threshold))
        raw_map: dict[tuple[str, str], float] = {}
        scores: list[float] = []
        for e in edges:
            key = (e[0], e[1]) if e[0] < e[1] else (e[1], e[0])
            w = frontend.edge_weights.get(e, frontend.edge_weights.get(key))
            val = float(w) if w is not None else default_w
            scores.append(val)
            raw_map[key] = val
        return edges, scores, raw_map, False

    if cfg.prune_mode == "off" or not cfg.use_connectivity_safe_pruner or frontend.pruner_backoff_skipped:
        return _raw_geometric_result()

    if frontend.pruner_applied and frontend.pruned_edge_probs:
        edges = sorted(frontend.pruned_edge_probs.keys())
        scores = [frontend.pruned_edge_probs[e] for e in edges]
        return edges, scores, dict(frontend.pruned_edge_probs), True

    pruner_path = cfg.pruner_weights_path or DEFAULT_PRUNER_PATH
    if (
        cfg.prune_mode in ("monotone", "ood_safe", "clique_guard", "edge_clique_guard")
        and frontend.edge_observations
        and pruner_path.is_file()
    ):
        pruner = MatchGraphEdgePruner.load(pruner_path)
        X = build_edge_feature_matrix(frontend.edge_observations)
        probs = pruner.predict_proba(X)
        if cfg.prune_mode == "ood_safe":
            keep_mask, ood_meta = pruner.keep_mask_ood_safe(
                frontend.edge_observations,
                X,
                base_threshold=cfg.edge_threshold,
                min_node_degree=cfg.pruner_min_node_degree,
                min_rescue_prob=cfg.pruner_min_rescue_prob,
            )
            if ood_meta.get("ood_mode") == "skip_ood":
                frontend.pruner_backoff_skipped = True
                frontend.warnings.append(
                    f"OOD-safe pruner skipped pruning (z={ood_meta['ood_shift_z']:.2f}); using raw geometric weights."
                )
                return _raw_geometric_result()
        elif cfg.prune_mode == "clique_guard":
            keep_mask, cg_meta = pruner.keep_mask_clique_guarded(
                frontend.edge_observations,
                X,
                base_threshold=cfg.edge_threshold,
                min_node_degree=cfg.pruner_min_node_degree,
                min_rescue_prob=cfg.pruner_min_rescue_prob,
            )
            if cg_meta.get("guard_mode") == "skip_clique_contaminated":
                frontend.pruner_backoff_skipped = True
                frontend.warnings.append(
                    "Clique-contamination guard skipped pruning "
                    f"(drop_frac={cg_meta['drop_frac']:.2f}, f_clq={cg_meta['clique_contamination']:.2f}); "
                    "using raw geometric weights."
                )
                return _raw_geometric_result()
        elif cfg.prune_mode == "edge_clique_guard":
            keep_mask, _ecg_meta = pruner.keep_mask_edge_clique_guard(
                frontend.edge_observations,
                X,
                base_threshold=cfg.edge_threshold,
                min_node_degree=cfg.pruner_min_node_degree,
                min_rescue_prob=cfg.pruner_min_rescue_prob,
            )
        else:
            keep_mask = pruner.keep_mask_connectivity_safe(
                frontend.edge_observations,
                X,
                threshold=cfg.edge_threshold,
                min_node_degree=cfg.pruner_min_node_degree,
                min_rescue_prob=cfg.pruner_min_rescue_prob,
            )
        pruned_weights: dict[tuple[str, str], float] = {}
        for obs, prob, kept in zip(frontend.edge_observations, probs, keep_mask):
            if not kept:
                continue
            key = (obs.image0, obs.image1) if obs.image0 < obs.image1 else (obs.image1, obs.image0)
            # Rescued connectivity-floor edges carry at least edge_threshold so partitioner keeps them
            effective_score = max(float(prob), float(cfg.edge_threshold))
            if key not in pruned_weights or effective_score > pruned_weights[key]:
                pruned_weights[key] = effective_score
        edges = sorted(pruned_weights.keys())
        scores = [pruned_weights[e] for e in edges]
        return edges, scores, pruned_weights, True

    return _raw_geometric_result()


def compute_capture_qa(
    image_names: list[str],
    edges: list[tuple[str, str]],
    edge_scores: list[float],
    partition: GraphPartitionResult,
    *,
    score_threshold: float = 0.45,
    weak_degree_limit: int = 2,
) -> dict[str, Any]:
    """Compute Field Capture QA ('Capture-and-Verify') health radar on the match graph.

    Flags low-degree viewpoints, surviving topological bridges (fragile viewpoint
    transitions at risk of drift), and isolated outliers with actionable capture tips.
    """
    node_set = set(image_names)
    adj: dict[str, set[str]] = {n: set() for n in image_names}
    for (u, v), sc in zip(edges, edge_scores):
        if u != v and u in node_set and v in node_set and sc >= score_threshold:
            adj[u].add(v)
            adj[v].add(u)

    bridges = sorted(_find_bridges(image_names, adj))
    bridge_nodes: set[str] = set()
    for u, v in bridges:
        bridge_nodes.add(u)
        bridge_nodes.add(v)

    outliers_set = set(partition.outliers)
    weak_cameras = sorted(
        n
        for n in image_names
        if n not in outliers_set and (len(adj[n]) <= weak_degree_limit or n in bridge_nodes)
    )
    n_total = max(1, len(image_names))
    n_healthy = sum(1 for n in image_names if n not in outliers_set and n not in weak_cameras)
    coverage_score = round(100.0 * (n_healthy + 0.5 * len(weak_cameras)) / float(n_total), 1)

    if len(partition.outliers) > 0.35 * n_total or coverage_score < 55.0:
        health_status = "critical"
    elif weak_cameras or partition.outliers:
        health_status = "warning"
    else:
        health_status = "healthy"

    recommendations: list[str] = []
    if partition.outliers:
        sample = ", ".join(partition.outliers[:4])
        more = f" (+{len(partition.outliers) - 4} more)" if len(partition.outliers) > 4 else ""
        recommendations.append(
            f"{len(partition.outliers)} isolated/outlier view(s) rejected ({sample}{more}); verify overlap or remove stray photos."
        )
    if bridges:
        pair_txt = ", ".join(f"{u}<->{v}" for u, v in bridges[:3])
        recommendations.append(
            f"{len(bridges)} single-edge bridge(s) detected ({pair_txt}); capture 2-3 intermediate transition views to prevent pose drift."
        )
    if weak_cameras and not bridges:
        sample = ", ".join(weak_cameras[:4])
        recommendations.append(
            f"{len(weak_cameras)} weakly connected view(s) ({sample}) have degree <= {weak_degree_limit}; add wider-overlap shots."
        )
    if not recommendations:
        recommendations.append("All captured views have strong multi-view redundancy; ready for downstream 3DGS / meshing.")

    return {
        "status": health_status,
        "coverage_score": coverage_score,
        "total_images": len(image_names),
        "healthy_cameras": n_healthy,
        "weak_cameras": weak_cameras,
        "isolated_outliers": list(partition.outliers),
        "bridge_count": len(bridges),
        "bridge_edges": [[u, v] for u, v in bridges[:10]],
        "recommendations": recommendations,
    }


def package_clusters_bundle_zip(
    cluster_results: list[Mapping[str, Any]],
    out_zip_path: Path,
    *,
    manifest: dict[str, Any] | None = None,
    extra_files: Mapping[str, Path | str] | None = None,
) -> str | None:
    """Package all reconstructed cluster outputs (.PLY, cameras.json, transforms.json, sparse_txt, fused PLY) into a ZIP."""
    if not cluster_results:
        return None
    out_zip_path.parent.mkdir(parents=True, exist_ok=True)
    added = 0
    with zipfile.ZipFile(out_zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        if manifest is not None:
            zf.writestr("manifest.json", json.dumps(manifest, indent=2, default=str))
        for arcname, fpath in (extra_files or {}).items():
            if fpath and Path(fpath).is_file():
                zf.write(fpath, arcname=arcname)
                added += 1
        for idx, cl in enumerate(cluster_results):
            cname = str(cl.get("cluster") or f"cluster_{idx}")
            for key, arcname in (
                ("ply_path", f"{cname}/model.ply"),
                ("cameras_path", f"{cname}/cameras.json"),
                ("transforms_path", f"{cname}/transforms.json"),
                ("pointcloud_path", f"{cname}/pointcloud.json"),
            ):
                raw_p = cl.get(key)
                if raw_p and Path(raw_p).is_file():
                    zf.write(raw_p, arcname=arcname)
                    added += 1
            colmap_dir = cl.get("colmap_txt_dir")
            if colmap_dir and Path(colmap_dir).is_dir():
                for txt_file in sorted(Path(colmap_dir).glob("*.txt")):
                    zf.write(txt_file, arcname=f"{cname}/sparse_txt/{txt_file.name}")
                    added += 1
    return str(out_zip_path) if added > 0 else None


def run_end_to_end_routed_hybrid(
    dataset_name: str,
    image_dir: Path,
    out_dir: Path,
    cfg: OrchestratorConfig | None = None,
    *,
    stage_callback: Callable[[str], None] | None = None,
    sparse_frontend_fn: Callable[[str, Path, list[str], Path, OrchestratorConfig], SparseFrontendOutput] | None = None,
    reconstruct_fn: Any | None = None,
    backend_override: Any | None = None,
) -> EndToEndResult:
    """Execute the full Spatial-IMC multi-scene 3D reconstruction pipeline end-to-end."""
    cfg = cfg or OrchestratorConfig()
    images = list_scene_images(image_dir)
    if len(images) < 2:
        raise ValueError(f"Need at least 2 images in {image_dir}, found {len(images)}")
    image_names = [p.name for p in images]
    out_dir.mkdir(parents=True, exist_ok=True)

    def _stage(name: str) -> None:
        if stage_callback is not None:
            stage_callback(name)

    da3_cfg = DA3Config(
        model_id=cfg.model_id,
        process_res=cfg.process_res,
        max_points=cfg.max_points,
        binary_ply=cfg.binary_ply,
        sampling_method=cfg.sampling_method,
        normal_mode=cfg.normal_mode,
        rescale_intrinsics_to_source=cfg.rescale_intrinsics_to_source,
        export_3dgs=cfg.export_3dgs,
    )

    if cfg.method == "naive_da3":
        _stage("foundation_3d_inference")
        bench, preds = run_naive_foundation_3d(
            dataset_name, image_dir, out_dir, cfg=da3_cfg, device=cfg.device
        )
        bundle = package_clusters_bundle_zip(
            bench.cluster_results,
            out_dir / "reconstruction_bundle.zip",
            manifest={"dataset": dataset_name, "mode": bench.mode, "clusters": bench.cluster_results},
        )
        return EndToEndResult(
            benchmark=bench,
            predictions=preds,
            frontend_mode="naive_unpartitioned",
            pruner_applied=False,
            partition=None,
            bundle_zip_path=bundle,
            diagnostics={"warnings": []},
        )

    _stage("building_match_graph")
    fe_call = sparse_frontend_fn or _run_default_sparse_frontend
    frontend = fe_call(dataset_name, image_dir, image_names, out_dir, cfg)
    if (
        cfg.enable_fold_guard
        and isinstance(frontend.fold_guard_summary, Mapping)
        and frontend.fold_guard_summary.get("fold_detected")
        and frontend.fold_guard_summary.get("repaired_db_path")
    ):
        sync_frontend_with_repaired_db(frontend, Path(str(frontend.fold_guard_summary["repaired_db_path"])))

    _stage("partitioning_graph")
    edges, scores, effective_weights, pruner_applied = _apply_lodo_pruner(frontend, cfg)
    partition = partition_match_graph_to_clusters(
        image_names,
        edges,
        scores,
        score_threshold=cfg.edge_threshold,
        min_cluster_size=min(3, len(image_names)),
        prune_weak_bridges=True,
        weak_bridge_threshold=cfg.weak_bridge_threshold,
        max_cluster_size=cfg.max_cluster_size,
        use_overlap=cfg.enable_sim3_overlap,
        overlap_size=cfg.overlap_size,
    )
    if not partition.clusters:
        partition.clusters = [list(image_names)]
        partition.outliers = []

    _stage("foundation_3d_inference")
    fb = str(cfg.foundation_backend or "da3").lower()
    is_partition_ff = cfg.method in ("partition_ff", "partition_only", "graph_da3")
    if fb in ("pi3", "vggt") and reconstruct_fn is None:
        from spatial_imc.foundation.backends import (
            Pi3Backend,
            VGGTBackend,
            export_feedforward_cluster_artifacts,
        )

        backend = backend_override or (Pi3Backend() if fb == "pi3" else VGGTBackend())
        pol = RoutingPolicy(use_cgrsb=bool(cfg.use_cgrsb))
        t_ff = 0.0
        total_exported_pts = 0
        preds_ff: dict[str, tuple[str, np.ndarray | None, np.ndarray | None]] = dict.fromkeys(
            image_names, ("outliers", None, None)
        )
        cl_results: list[dict[str, Any]] = []
        ba_models_path = Path(frontend.ba_models_dir) if frontend.ba_models_dir else None

        def _cluster_ba_groups(cl_names: list[str]) -> list[tuple[list[str], int]]:
            if is_partition_ff or frontend.collapse_fallback_triggered or not frontend.ba_poses_by_image:
                return []
            present = [n for n in cl_names if n in frontend.ba_poses_by_image]
            if not present:
                return []
            if frontend.ba_model_id_by_image:
                by_m: dict[str, list[str]] = {}
                for n in present:
                    mid = frontend.ba_model_id_by_image.get(n, "ba_model_0")
                    by_m.setdefault(mid, []).append(n)
                groups = [
                    (
                        v,
                        int(frontend.ba_sparse_points_by_model.get(mid, frontend.ba_sparse_points)),
                    )
                    for mid, v in by_m.items()
                ]
                groups.sort(key=lambda item: (-len(item[0]), -item[1]))
                return groups
            return [(present, int(frontend.ba_sparse_points))]

        backend_checked = False
        c_counter = 0
        for cl in partition.clusters:
            groups = _cluster_ba_groups(cl)
            valid_ba = [
                (v, m_pts) for v, m_pts in groups if len(v) >= 2 and m_pts >= pol.min_sparse_points3d
            ]
            total_ba_views = sum(len(v) for v, _ in valid_ba)
            use_ba_path_a = (
                not is_partition_ff
                and not frontend.collapse_fallback_triggered
                and bool(valid_ba)
                and (total_ba_views / float(max(1, len(cl)))) >= pol.min_registered_ratio
            )

            if use_ba_path_a:
                for views, _ in valid_ba:
                    cname = f"cluster_{c_counter}"
                    c_counter += 1
                    c_out = out_dir / "clusters" / cname
                    c_out.mkdir(parents=True, exist_ok=True)
                    ba_poses_cl: dict[str, tuple[np.ndarray, np.ndarray]] = {}
                    ba_intr_cl: dict[str, dict[str, Any]] = {}
                    for nm in views:
                        r_m, t_v, k_m = frontend.ba_poses_by_image[nm]
                        r_arr = np.asarray(r_m, dtype=np.float64)
                        t_arr = np.asarray(t_v, dtype=np.float64)
                        ba_poses_cl[nm] = (r_arr, t_arr)
                        preds_ff[nm] = (cname, r_arr, t_arr)
                        if k_m is not None:
                            k_arr = np.asarray(k_m, dtype=np.float64)
                            ba_intr_cl[nm] = {
                                "fl_x": float(k_arr[0, 0]),
                                "fl_y": float(k_arr[1, 1]),
                                "cx": float(k_arr[0, 2]),
                                "cy": float(k_arr[1, 2]),
                            }
                    pts_ba, cols_ba = _extract_ba_cluster_points(ba_models_path, set(views))
                    art = export_feedforward_cluster_artifacts(
                        out_dir=c_out,
                        backend_name="colmap_ba_retained",
                        image_paths=[image_dir / n for n in views],
                        poses_w2c=ba_poses_cl,
                        intrinsics_by_image=ba_intr_cl,
                        points3d=pts_ba,
                        colors_rgb=cols_ba,
                        raw_valid_points3d=int(len(pts_ba)),
                        max_points=cfg.max_points,
                        binary_ply=cfg.binary_ply,
                        sampling_method=cfg.sampling_method,
                        export_3dgs=cfg.export_3dgs,
                        status="ok",
                    )
                    n_exp = int(art["exported_points3d"])
                    total_exported_pts += n_exp
                    cl_results.append(
                        {
                            "cluster": cname,
                            "route": "ba_retained",
                            "status": "ok",
                            "num_images": len(views),
                            "registered_images": len(ba_poses_cl),
                            "exported_points3d": n_exp,
                            "num_points3d": n_exp,
                            "elapsed_seconds": 0.0,
                            "peak_vram_gb": 0.0,
                            "ply_path": art["ply_path"],
                            "cameras_path": art["cameras_path"],
                            "transforms_path": art["transforms_path"],
                            "pointcloud_path": art["pointcloud_path"],
                            "colmap_txt_dir": art["colmap_txt_dir"],
                            "error": None,
                        }
                    )
                continue

            if not backend_checked:
                if not backend.is_available():
                    raise ValueError(
                        f"Requested foundation_backend={fb!r} unavailable: {backend.unavailable_reason()}"
                    )
                backend_checked = True
            cname = f"cluster_{c_counter}"
            c_counter += 1
            c_out = out_dir / "clusters" / cname
            c_out.mkdir(parents=True, exist_ok=True)
            cres = backend.reconstruct_cluster(
                [image_dir / n for n in cl],
                c_out,
                device=cfg.device or "cuda",
                export_artifacts=True,
                max_points=cfg.max_points,
                binary_ply=cfg.binary_ply,
                sampling_method=cfg.sampling_method,
                export_3dgs=cfg.export_3dgs,
            )
            t_ff += float(cres.elapsed_seconds)
            for nm, (r_m, t_v) in sorted(cres.poses_w2c.items()):
                preds_ff[nm] = (cname, r_m, t_v)
            if not cres.cameras_path:
                art = export_feedforward_cluster_artifacts(
                    out_dir=c_out,
                    backend_name=backend.name,
                    image_paths=[image_dir / n for n in cl],
                    poses_w2c=cres.poses_w2c,
                    intrinsics_by_image=cres.intrinsics_by_image,
                    points3d=cres.points3d,
                    colors_rgb=cres.colors_rgb,
                    raw_valid_points3d=int(cres.raw_valid_points3d),
                    max_points=cfg.max_points,
                    binary_ply=cfg.binary_ply,
                    sampling_method=cfg.sampling_method,
                    export_3dgs=cfg.export_3dgs,
                    elapsed_seconds=cres.elapsed_seconds,
                    peak_vram_gb=cres.peak_vram_gb,
                    status=cres.status,
                )
                ply_p = art["ply_path"]
                cams_p = art["cameras_path"]
                trans_p = art["transforms_path"]
                pc_p = art["pointcloud_path"]
                colmap_p = art["colmap_txt_dir"]
                n_exp = int(art["exported_points3d"])
            else:
                ply_p = cres.ply_path
                cams_p = cres.cameras_path
                trans_p = cres.transforms_path
                pc_p = cres.pointcloud_path
                colmap_p = cres.colmap_txt_dir
                n_exp = int(cres.exported_points3d)
            total_exported_pts += n_exp
            cl_results.append(
                {
                    "cluster": cname,
                    "route": f"partition_{fb}" if is_partition_ff else f"unposed_{fb}_rescue",
                    "status": cres.status,
                    "num_images": len(cl),
                    "registered_images": len(cres.poses_w2c),
                    "exported_points3d": n_exp,
                    "num_points3d": n_exp,
                    "elapsed_seconds": cres.elapsed_seconds,
                    "peak_vram_gb": cres.peak_vram_gb,
                    "ply_path": ply_p,
                    "cameras_path": cams_p,
                    "transforms_path": trans_p,
                    "pointcloud_path": pc_p,
                    "colmap_txt_dir": colmap_p,
                    "error": cres.error,
                }
            )
        if backend_checked and hasattr(backend, "unload"):
            backend.unload()
        n_reg_total = sum(int(r["num_images"]) for r in cl_results)
        bench = FoundationSceneBenchmark(
            dataset=dataset_name,
            mode=f"partition_{fb}" if is_partition_ff else f"routed_hybrid_{fb}",
            model_id=backend.name,
            num_images=len(image_names),
            num_clusters=len(cl_results),
            cluster_sizes=[int(r["num_images"]) for r in cl_results],
            num_outliers=max(0, len(image_names) - n_reg_total),
            total_points3d=total_exported_pts,
            elapsed_seconds=round(t_ff, 3),
            cluster_results=cl_results,
        )
        preds = preds_ff
    else:
        pol = RoutingPolicy(use_cgrsb=bool(cfg.use_cgrsb))
        bench, preds = run_routed_hybrid_3d(
            dataset_name=dataset_name,
            image_dir=image_dir,
            partition=partition,
            out_dir=out_dir / "clusters",
            edge_weights=effective_weights,
            ba_poses_by_image=frontend.ba_poses_by_image or None,
            ba_model_id_by_image=frontend.ba_model_id_by_image or None,
            ba_sparse_points=frontend.ba_sparse_points,
            ba_sparse_points_by_model=frontend.ba_sparse_points_by_model or None,
            cfg=da3_cfg,
            policy=pol,
            device=cfg.device,
            reconstruct_fn=reconstruct_fn,
        )

    # Wire robust Sim(3) overlapping submap fusion when oversized clusters were split with halo views.
    sim3_fusion_reports: list[dict[str, Any]] = []
    fused_ply_path: str | None = None
    if cfg.enable_sim3_overlap and len(bench.cluster_results) >= 2:
        has_overlap = False
        for i in range(len(partition.clusters)):
            for j in range(i + 1, len(partition.clusters)):
                if len(set(partition.clusters[i]) & set(partition.clusters[j])) >= 3:
                    has_overlap = True
                    break
            if has_overlap:
                break
        if has_overlap:
            submap_poses_list: list[dict[str, tuple[np.ndarray, np.ndarray]]] = []
            submap_plys: list[Path] = []
            for cl in bench.cluster_results:
                cam_p = cl.get("cameras_path")
                poses_i: dict[str, tuple[np.ndarray, np.ndarray]] = {}
                if cam_p and Path(str(cam_p)).is_file():
                    cam_data = json.loads(Path(str(cam_p)).read_text(encoding="utf-8"))
                    for rec_c in cam_data.get("cameras", []):
                        r_m = np.asarray(rec_c["rotation_matrix"], dtype=np.float64).reshape(3, 3)
                        t_v = np.asarray(rec_c["translation_vector"], dtype=np.float64).reshape(3)
                        poses_i[str(rec_c["image"])] = (r_m, t_v)
                submap_poses_list.append(poses_i)
                submap_plys.append(Path(str(cl["ply_path"])) if cl.get("ply_path") else Path("__missing__"))
            if all(len(p) >= 3 for p in submap_poses_list):
                merged_poses, reports = merge_overlapping_submap_poses(submap_poses_list)
                for rep in reports:
                    sim3_fusion_reports.append(
                        {k: v for k, v in rep.items() if k != "sim3"}
                    )
                if any(r.get("aligned") and r.get("submap_index", 0) > 0 for r in reports):
                    for img_n, (r_m, t_v) in merged_poses.items():
                        preds[img_n] = ("fused_global", r_m, t_v)
                    fused_ply = out_dir / "fused_global.ply"
                    n_fused = fuse_submap_pointclouds_sim3(
                        submap_plys,
                        [r.get("sim3") for r in reports],
                        fused_ply,
                        max_points=max(cfg.max_points * 2, 120_000),
                    )
                    if n_fused > 0:
                        fused_ply_path = str(fused_ply)

    _stage("packaging_outputs")
    capture_qa = compute_capture_qa(
        image_names,
        edges,
        scores,
        partition,
        score_threshold=cfg.edge_threshold,
    )
    diagnostics = {
        "frontend_mode": frontend.frontend_mode,
        "pruner_applied": pruner_applied,
        "ba_registered_images": len(frontend.ba_poses_by_image),
        "ba_sparse_points": frontend.ba_sparse_points,
        "kept_edges": partition.kept_edges,
        "dropped_edges": partition.dropped_edges,
        "pruned_weak_bridges": partition.pruned_weak_bridges,
        "num_outliers": len(partition.outliers),
        "sim3_fusion_reports": sim3_fusion_reports,
        "fused_ply_path": fused_ply_path,
        "fold_guard": frontend.fold_guard_summary,
        "collapse_fallback_triggered": frontend.collapse_fallback_triggered,
        "capture_qa": capture_qa,
        "warnings": frontend.warnings,
    }
    extra_bundle: dict[str, Path | str] = {}
    if fused_ply_path:
        extra_bundle["fused_global.ply"] = fused_ply_path
    bundle = package_clusters_bundle_zip(
        bench.cluster_results,
        out_dir / "reconstruction_bundle.zip",
        manifest={
            "dataset": dataset_name,
            "mode": bench.mode,
            "diagnostics": diagnostics,
            "clusters": bench.cluster_results,
        },
        extra_files=extra_bundle,
    )
    return EndToEndResult(
        benchmark=bench,
        predictions=preds,
        frontend_mode=frontend.frontend_mode,
        pruner_applied=pruner_applied,
        partition=partition,
        bundle_zip_path=bundle,
        diagnostics=diagnostics,
    )
