"""Topology-aware cluster routing between deterministic BA and feed-forward DA3."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from collections.abc import Mapping, Sequence

import numpy as np

from spatial_imc.foundation.da3_reconstructor import (
    DA3Config,
    DA3ReconstructionResult,
    reconstruct_cluster_da3,
)
from spatial_imc.foundation.partition import GraphPartitionResult, list_scene_images


@dataclass
class FoundationSceneBenchmark:
    """Benchmark output for Naive, Graph-Partitioned, or Routed Hybrid 3D reconstruction."""

    dataset: str
    mode: str
    model_id: str
    num_images: int
    num_clusters: int
    cluster_sizes: list[int]
    num_outliers: int
    total_points3d: int
    elapsed_seconds: float
    peak_vram_gb: float | None = None
    imc25_score: float | None = None
    imc25_maa: float | None = None
    imc25_clust: float | None = None
    cluster_results: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.num_images < 0:
            raise ValueError(f"num_images must be >= 0, got {self.num_images}")
        if self.num_clusters < 0:
            raise ValueError(f"num_clusters must be >= 0, got {self.num_clusters}")
        if self.num_outliers < 0:
            raise ValueError(f"num_outliers must be >= 0, got {self.num_outliers}")
        if self.total_points3d < 0:
            raise ValueError(f"total_points3d must be >= 0, got {self.total_points3d}")
        if self.elapsed_seconds < 0:
            raise ValueError(f"elapsed_seconds must be >= 0, got {self.elapsed_seconds}")


@dataclass
class RoutingPolicy:
    """Explicit quantitative decision rule for the Topology Router."""

    min_registered_ratio: float = 0.40
    min_sparse_points3d: int = 200
    use_cgrsb: bool = True


def should_route_pose_conditioned(
    registered_images: int,
    cluster_size: int,
    sparse_points3d: int,
    policy: RoutingPolicy | None = None,
) -> bool:
    """Return True if sparse BA is stable enough for Path A (pose-conditioned DA3)."""
    pol = policy or RoutingPolicy()
    if cluster_size <= 0:
        return False
    ratio = registered_images / float(cluster_size)
    return ratio >= pol.min_registered_ratio and sparse_points3d >= pol.min_sparse_points3d


def run_naive_foundation_3d(
    dataset_name: str,
    image_dir: Path,
    out_dir: Path,
    cfg: DA3Config | None = None,
    *,
    device: str | None = None,
) -> tuple[FoundationSceneBenchmark, dict[str, tuple[str, np.ndarray | None, np.ndarray | None]]]:
    """Feed ALL images unpartitioned into Depth Anything 3."""
    images = list_scene_images(image_dir)
    res: DA3ReconstructionResult = reconstruct_cluster_da3(
        images, out_dir / "cluster_0", cfg=cfg, device=device
    )
    preds: dict[str, tuple[str, np.ndarray | None, np.ndarray | None]] = {}
    for img_path in images:
        r_mat, t_vec = res.poses_w2c[img_path.name]
        preds[img_path.name] = ("cluster_0", r_mat, t_vec)

    bench = FoundationSceneBenchmark(
        dataset=dataset_name,
        mode="naive_da3",
        model_id=res.model_id,
        num_images=len(images),
        num_clusters=1,
        cluster_sizes=[len(images)],
        num_outliers=0,
        total_points3d=res.num_points3d,
        elapsed_seconds=res.elapsed_seconds,
        peak_vram_gb=res.peak_vram_gb,
        cluster_results=[
            {
                "cluster": "cluster_0",
                "num_images": res.num_images,
                "num_points3d": res.num_points3d,
                "mean_confidence": res.mean_confidence,
                "elapsed_seconds": res.elapsed_seconds,
                "ply_path": res.ply_path,
                "pointcloud_path": res.pointcloud_path,
            }
        ],
    )
    return bench, preds


def run_graph_partitioned_foundation_3d(
    dataset_name: str,
    image_dir: Path,
    partition: GraphPartitionResult,
    out_dir: Path,
    cfg: DA3Config | None = None,
    *,
    device: str | None = None,
) -> tuple[FoundationSceneBenchmark, dict[str, tuple[str, np.ndarray | None, np.ndarray | None]]]:
    """Reconstruct each graph-pruned scene cluster independently via Depth Anything 3."""
    cfg = cfg or DA3Config()
    images = list_scene_images(image_dir)
    by_name = {p.name: p for p in images}

    preds: dict[str, tuple[str, np.ndarray | None, np.ndarray | None]] = {}
    cluster_results: list[dict[str, Any]] = []
    total_pts = 0
    total_elapsed = 0.0
    max_vram: float | None = None

    for c_idx, cluster_names in enumerate(partition.clusters):
        cname = f"cluster_{c_idx}"
        c_paths = [by_name[n] for n in cluster_names if n in by_name]
        if len(c_paths) < 2:
            for n in cluster_names:
                preds[n] = ("outliers", None, None)
            continue
        res = reconstruct_cluster_da3(c_paths, out_dir / cname, cfg=cfg, device=device)
        total_pts += res.num_points3d
        total_elapsed += res.elapsed_seconds
        if res.peak_vram_gb is not None:
            max_vram = max(max_vram or 0.0, res.peak_vram_gb)
        for img_name, (r_mat, t_vec) in res.poses_w2c.items():
            preds[img_name] = (cname, r_mat, t_vec)
        cluster_results.append(
            {
                "cluster": cname,
                "num_images": res.num_images,
                "num_points3d": res.num_points3d,
                "mean_confidence": res.mean_confidence,
                "elapsed_seconds": res.elapsed_seconds,
                "ply_path": res.ply_path,
                "pointcloud_path": res.pointcloud_path,
            }
        )

    for out_name in partition.outliers:
        preds[out_name] = ("outliers", None, None)
    for img_path in images:
        preds.setdefault(img_path.name, ("outliers", None, None))

    bench = FoundationSceneBenchmark(
        dataset=dataset_name,
        mode="graph_partitioned_da3",
        model_id=cfg.model_id,
        num_images=len(images),
        num_clusters=len(cluster_results),
        cluster_sizes=[int(r["num_images"]) for r in cluster_results],
        num_outliers=len(images) - sum(int(r["num_images"]) for r in cluster_results),
        total_points3d=total_pts,
        elapsed_seconds=round(total_elapsed, 3),
        peak_vram_gb=max_vram,
        cluster_results=cluster_results,
    )
    return bench, preds


def run_routed_hybrid_3d(
    dataset_name: str,
    image_dir: Path,
    partition: GraphPartitionResult,
    out_dir: Path,
    *,
    edge_weights: Mapping[tuple[str, str], float] | None = None,
    ba_poses_by_image: Mapping[str, tuple[np.ndarray, np.ndarray, np.ndarray | None]] | None = None,
    ba_model_id_by_image: Mapping[str, str] | None = None,
    ba_sparse_points: int = 0,
    ba_sparse_points_by_model: Mapping[str, int] | None = None,
    cfg: DA3Config | None = None,
    policy: RoutingPolicy | None = None,
    device: str | None = None,
    reconstruct_fn: Any | None = None,
) -> tuple[FoundationSceneBenchmark, dict[str, tuple[str, np.ndarray | None, np.ndarray | None]]]:
    """Run the Spatial-IMC Topology-Routed Hybrid + CGRSB 3D pipeline."""
    from spatial_imc.foundation.cgrsb import confidence_guided_spectral_bisect

    cfg = cfg or DA3Config()
    pol = policy or RoutingPolicy()
    recon_call = reconstruct_fn or reconstruct_cluster_da3
    images = list_scene_images(image_dir)
    by_name = {p.name: p for p in images}

    def _group_coherent_ba_models(c_paths: list[Path]) -> list[tuple[list[Path], int]]:
        ba_present = [p for p in c_paths if ba_poses_by_image and p.name in ba_poses_by_image]
        if not ba_present:
            return []
        if ba_model_id_by_image:
            by_model: dict[str, list[Path]] = {}
            for p in ba_present:
                mid = ba_model_id_by_image.get(p.name, "model_0")
                by_model.setdefault(mid, []).append(p)
            groups = [
                (
                    views,
                    int(ba_sparse_points_by_model[mid])
                    if (ba_sparse_points_by_model and mid in ba_sparse_points_by_model)
                    else int(ba_sparse_points),
                )
                for mid, views in by_model.items()
            ]
            groups.sort(key=lambda item: (-len(item[0]), -item[1]))
            return groups
        return [(ba_present, int(ba_sparse_points))]

    work_items: list[tuple[list[str], str, list[Path], DA3ReconstructionResult | None]] = []
    for cl_idx, cl in enumerate(partition.clusters):
        c_paths = [by_name[n] for n in cl if n in by_name]
        if len(c_paths) < 2:
            work_items.append((list(cl), "outliers", [], None))
            continue

        model_groups = _group_coherent_ba_models(c_paths)
        valid_ba_groups = [
            (views, m_pts)
            for views, m_pts in model_groups
            if len(views) >= 2 and m_pts >= pol.min_sparse_points3d
        ]
        total_valid_ba_views = sum(len(views) for views, _ in valid_ba_groups)
        if valid_ba_groups and (total_valid_ba_views / float(len(c_paths))) >= pol.min_registered_ratio:
            used_names: set[str] = set()
            for views, _ in valid_ba_groups:
                v_names = [p.name for p in views]
                used_names.update(v_names)
                work_items.append((v_names, "ba_pose_conditioned_da3", views, None))
            leftover = [n for n in cl if n not in used_names]
            for n in leftover:
                work_items.append(([n], "outliers", [], None))
            continue

        if pol.use_cgrsb and edge_weights and len(cl) >= 10:
            n_cl = len(cl)
            idx_map = {name: i for i, name in enumerate(cl)}
            aff = np.zeros((n_cl, n_cl), dtype=np.float64)
            for (u, v), w in edge_weights.items():
                if u in idx_map and v in idx_map and u != v:
                    i, j = idx_map[u], idx_map[v]
                    val = max(0.0, float(w))
                    if val > aff[i, j]:
                        aff[i, j] = val
                        aff[j, i] = val

            def _cgrsb_recon(sub_paths: Sequence[Path], sub_out: Path) -> DA3ReconstructionResult:
                return recon_call(sub_paths, sub_out, cfg=cfg, device=device)

            cgrsb_out = confidence_guided_spectral_bisect(
                image_dir=image_dir,
                names=cl,
                affinity=aff,
                out_dir=out_dir / f"_cgrsb_cl{cl_idx}",
                cfg=cfg,
                device=device,
                reconstructor=_cgrsb_recon,
            )
            for c_item in cgrsb_out:
                sub_paths = [by_name[n] for n in c_item.image_names if n in by_name]
                sub_groups = _group_coherent_ba_models(sub_paths)
                sub_ba, sub_sparse_pts = sub_groups[0] if sub_groups else ([], 0)
                sub_path_a = should_route_pose_conditioned(
                    registered_images=len(sub_ba),
                    cluster_size=len(sub_paths),
                    sparse_points3d=sub_sparse_pts,
                    policy=pol,
                )
                if sub_path_a and len(sub_ba) >= 2:
                    work_items.append((c_item.image_names, "ba_pose_conditioned_da3", sub_ba, None))
                else:
                    work_items.append((c_item.image_names, "unposed_da3_rescue", sub_paths, c_item.result))
        else:
            work_items.append((list(cl), "unposed_da3_rescue", c_paths, None))

    preds: dict[str, tuple[str, np.ndarray | None, np.ndarray | None]] = {}
    cluster_results: list[dict[str, Any]] = []
    total_pts = 0
    total_raw_pts = 0
    total_elapsed = 0.0
    max_vram: float | None = None

    c_counter = 0
    for cluster_names, route, active_paths, precomputed_res in work_items:
        if route == "outliers" or len(active_paths) < 2:
            for n in cluster_names:
                preds[n] = ("outliers", None, None)
            continue

        cname = f"cluster_{c_counter}"
        c_counter += 1

        if route == "ba_pose_conditioned_da3":
            ext_arr = np.zeros((len(active_paths), 4, 4), dtype=np.float64)
            ext_arr[:, 3, 3] = 1.0
            ixt_list: list[np.ndarray] = []
            for idx, p in enumerate(active_paths):
                r_m, t_v, k_m = ba_poses_by_image[p.name]  # type: ignore[index]
                ext_arr[idx, :3, :3] = np.asarray(r_m, dtype=np.float64)
                ext_arr[idx, :3, 3] = np.asarray(t_v, dtype=np.float64).reshape(3)
                if k_m is not None:
                    ixt_list.append(np.asarray(k_m, dtype=np.float64))
            ixt_arr = np.stack(ixt_list, axis=0) if len(ixt_list) == len(active_paths) else None
            res = recon_call(
                active_paths,
                out_dir / cname,
                cfg=cfg,
                device=device,
                input_extrinsics=ext_arr,
                input_intrinsics=ixt_arr,
            )
            for p in active_paths:
                r_m, t_v, _ = ba_poses_by_image[p.name]  # type: ignore[index]
                preds[p.name] = (cname, np.asarray(r_m, dtype=np.float64), np.asarray(t_v, dtype=np.float64))
        else:
            if precomputed_res is not None and precomputed_res.ply_path and Path(precomputed_res.ply_path).is_file():
                res = precomputed_res
            else:
                res = recon_call(active_paths, out_dir / cname, cfg=cfg, device=device)
            for img_name, (r_mat, t_vec) in res.poses_w2c.items():
                preds[img_name] = (cname, r_mat, t_vec)

        total_pts += res.num_points3d
        total_raw_pts += int(getattr(res, "raw_valid_points3d", res.num_points3d))
        total_elapsed += res.elapsed_seconds
        if res.peak_vram_gb is not None:
            max_vram = max(max_vram or 0.0, res.peak_vram_gb)
        cluster_results.append(
            {
                "cluster": cname,
                "route": route,
                "num_images": res.num_images,
                "exported_points3d": res.num_points3d,
                "raw_valid_points3d": int(getattr(res, "raw_valid_points3d", res.num_points3d)),
                "mean_confidence": res.mean_confidence,
                "elapsed_seconds": res.elapsed_seconds,
                "ply_path": res.ply_path,
                "cameras_path": getattr(res, "cameras_path", None),
                "transforms_path": getattr(res, "transforms_path", None),
                "colmap_txt_dir": getattr(res, "colmap_txt_dir", None),
                "pointcloud_path": res.pointcloud_path,
            }
        )

    for out_name in partition.outliers:
        preds[out_name] = ("outliers", None, None)
    for img_path in images:
        preds.setdefault(img_path.name, ("outliers", None, None))

    bench = FoundationSceneBenchmark(
        dataset=dataset_name,
        mode="routed_hybrid",
        model_id=cfg.model_id,
        num_images=len(images),
        num_clusters=len(cluster_results),
        cluster_sizes=[int(r["num_images"]) for r in cluster_results],
        num_outliers=len(images) - sum(int(r["num_images"]) for r in cluster_results),
        total_points3d=total_pts,
        elapsed_seconds=round(total_elapsed, 3),
        peak_vram_gb=max_vram,
        cluster_results=cluster_results,
    )
    return bench, preds
