"""E14 — Non-IMC25 External Validity Benchmark (ETH3D mixed multi-scene dump + distractors).

Downloads/extracts three independent non-IMC25 ETH3D DSLR JPG scenes (``pipes``,
``office``, ``meadow``; CC BY-NC-SA 4.0) into a local scratch directory, builds a
shuffled, EXIF-stripped, <=1600px mixed dump containing realistic junk/outlier frames
and mixed portrait/landscape aspect ratios, runs Spatial-IMC's unmodified end-to-end
``routed_hybrid`` pipeline (with ZERO ground-truth labels), and evaluates:

  1. Cluster count vs. true scene count (3)
  2. Weighted cluster purity (matching E09's exact definition)
  3. Fragmented GT fraction (and per-scene cluster breakdown)
  4. Which clusters routed to DA3 vs. Clean BA (and why)
  5. Wall time, crash status, frontend mode, and warnings
  6. Optional official COLMAP (SIFT + exhaustive) pseudo-reference on one scene subset
  7. Explicit go/no-go failure-mode audit (scene merge or >2-cluster fragmentation)

No original images are stored in the repository; only anonymized metadata and summary
metrics are written to ``benchmarks/routing_study/e14_external_validity.json``.
"""
from __future__ import annotations
from spatial_imc.config import get_settings

import argparse
import hashlib
import json
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Any

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

DEFAULT_OUT = REPO / "benchmarks" / "routing_study" / "e14_external_validity.json"


def _strip_resize_save(im: Image.Image, out_path: Path, max_side: int = 1600, quality: int = 92) -> tuple[int, int]:
    """Convert to RGB, cap max side to ``max_side``, strip all EXIF metadata, and save JPEG."""
    im = im.convert("RGB")
    w, h = im.size
    if max(w, h) > max_side:
        sc = float(max_side) / float(max(w, h))
        w = max(16, int(round(w * sc)))
        h = max(16, int(round(h * sc)))
        im = im.resize((w, h), Image.Resampling.LANCZOS)
    # Create clean pixel copy with no EXIF/info metadata attached
    clean = Image.new("RGB", im.size)
    clean.paste(im)
    clean.save(out_path, format="JPEG", quality=quality)
    return w, h


def _extract_7z(archive: Path, dest: Path) -> None:
    import py7zr

    if dest.is_dir() and any(dest.rglob("*.JPG")) or any(dest.rglob("*.jpg")):
        print(f"[E14 cache] {archive.name} already extracted -> {dest}", flush=True)
        return
    dest.mkdir(parents=True, exist_ok=True)
    print(f"[E14 extract] {archive.name} -> {dest}", flush=True)
    with py7zr.SevenZipFile(archive, mode="r") as zf:
        zf.extractall(path=dest)


def _list_scene_jpgs(scene_root: Path) -> list[Path]:
    cands = sorted(
        p for p in scene_root.rglob("*")
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")
        and "masks" not in str(p).lower() and "dslr_images_undistorted" not in str(p).lower()
    )
    if not cands:
        cands = sorted(p for p in scene_root.rglob("*") if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    return cands


def build_mixed_dump(
    raw_scenes: dict[str, list[Path]],
    dump_dir: Path,
    *,
    per_scene_max: int = 32,
    n_portrait_crops: int = 4,
    n_outliers: int = 24,
    max_side: int = 1600,
    seed: int = 42,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Build anonymized, EXIF-stripped, shuffled mixed multi-scene dump with outliers."""
    if dump_dir.exists():
        shutil.rmtree(dump_dir)
    dump_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    selected: list[tuple[Path, str, str]] = []  # (path, gt_scene, kind)
    unused_pool: list[tuple[Path, str]] = []
    for scene, paths in sorted(raw_scenes.items()):
        paths = list(paths)
        if len(paths) > per_scene_max:
            idx = np.linspace(0, len(paths) - 1, num=per_scene_max, dtype=int)
            keep_set = {int(i) for i in idx}
            chosen = [paths[i] for i in sorted(keep_set)]
            unused = [paths[i] for i in range(len(paths)) if i not in keep_set]
        else:
            chosen, unused = paths, []
        for k, p in enumerate(chosen):
            kind = "portrait_crop" if k < n_portrait_crops else "native"
            selected.append((p, scene, kind))
        unused_pool.extend((p, scene) for p in unused)

    rng.shuffle(unused_pool)
    records: list[dict[str, Any]] = []
    gt_map: dict[str, str] = {}
    items: list[tuple[str, Any, str]] = []  # (tag_id, builder_fn, gt_label)

    # True scene frames
    for idx, (src, scene, kind) in enumerate(selected):
        tag = hashlib.sha256(f"{seed}:{scene}:{src.name}:{idx}".encode()).hexdigest()[:10]
        def _mk_real(p=src, k=kind):
            im = Image.open(p).convert("RGB")
            if k == "portrait_crop":
                w, h = im.size
                cw = min(w, int(h * 0.72))
                x0 = (w - cw) // 2
                im = im.crop((x0, 0, x0 + cw, h))
            return im
        items.append((tag, _mk_real, scene))
        records.append({"tag": tag, "gt": scene, "kind": kind})

    # Realistic junk / outlier frames drawn from unused pool (or fallback from selected)
    src_pool = [p for p, _ in unused_pool] if len(unused_pool) >= n_outliers else [p for p, _, _ in selected]
    outlier_specs = (
        ["blur"] * 8
        + ["low_texture_strip"] * 6
        + ["dark_underexposed"] * 5
        + ["overexposed_washout"] * 5
    )[:n_outliers]
    for oi, okind in enumerate(outlier_specs):
        src = src_pool[oi % len(src_pool)]
        tag = hashlib.sha256(f"{seed}:outlier:{okind}:{oi}:{src.name}".encode()).hexdigest()[:10]
        def _mk_out(p=src, k=okind, j=oi):
            im = Image.open(p).convert("RGB")
            w, h = im.size
            if k == "blur":
                return im.filter(ImageFilter.GaussianBlur(radius=22)).resize((max(64, w // 3), max(64, h // 3)))
            if k == "low_texture_strip":
                # Small uniform ceiling/wall/sky corner crop, heavily smoothed
                y0 = 0 if j % 2 == 0 else int(h * 0.78)
                crop = im.crop((int(w * 0.2), y0, int(w * 0.6), y0 + int(h * 0.22)))
                return crop.resize((900, 1200) if j % 3 == 0 else (1200, 900)).filter(ImageFilter.GaussianBlur(radius=8))
            if k == "dark_underexposed":
                return ImageEnhance.Brightness(im).enhance(0.10).filter(ImageFilter.GaussianBlur(radius=3))
            return ImageEnhance.Brightness(im).enhance(3.6).filter(ImageFilter.GaussianBlur(radius=3))
        items.append((tag, _mk_out, "outliers"))
        records.append({"tag": tag, "gt": "outliers", "kind": f"outlier_{okind}"})

    # Shuffle filenames so pipeline has zero ordering or name hints
    rng.shuffle(items)
    n_portrait = 0
    n_landscape = 0
    exif_bytes_total = 0
    for fi, (tag, fn, gt_label) in enumerate(items):
        fname = f"photo_{fi:04d}_{tag[:6]}.jpg"
        out_p = dump_dir / fname
        w, h = _strip_resize_save(fn(), out_p, max_side=max_side)
        with Image.open(out_p) as check_im:
            exif_bytes_total += len(check_im.info.get("exif", b""))
        if h > w:
            n_portrait += 1
        else:
            n_landscape += 1
        gt_map[fname] = gt_label

    meta = {
        "total_images": len(gt_map),
        "n_true_scenes": len(raw_scenes),
        "per_scene_counts": {s: sum(1 for v in gt_map.values() if v == s) for s in sorted(raw_scenes)},
        "n_gt_outliers": sum(1 for v in gt_map.values() if v == "outliers"),
        "outlier_breakdown": {
            k: sum(1 for r in records if r["kind"] == f"outlier_{k}")
            for k in sorted({r["kind"].replace("outlier_", "") for r in records if r["gt"] == "outliers"})
        },
        "n_portrait": n_portrait,
        "n_landscape": n_landscape,
        "n_simulated_portrait_crops": sum(1 for r in records if r["kind"] == "portrait_crop"),
        "max_side_px": max_side,
        "exif_bytes_remaining": exif_bytes_total,
    }
    return gt_map, meta


def partition_diagnostics(clusters: list[list[str]], outliers: list[str], gt_map: dict[str, str]) -> dict[str, Any]:
    """Exact same purity / fragmentation math as E09."""
    purities, sizes = [], []
    scene_to_clusters: dict[str, list[int]] = {}
    per_cluster: list[dict[str, Any]] = []
    merged_clusters: list[dict[str, Any]] = []
    for ci, cl in enumerate(clusters):
        labels = [gt_map.get(n, "outliers") for n in cl]
        non_out = [l for l in labels if l != "outliers"]
        counts = {s: non_out.count(s) for s in sorted(set(non_out))}
        if non_out:
            top = max(counts, key=counts.get)
            purity = counts[top] / float(len(cl))
            purities.append(purity)
            sizes.append(len(cl))
        else:
            top = "outliers"
            purity = 0.0
        for s in counts:
            scene_to_clusters.setdefault(s, []).append(ci)
        if len(counts) > 1:
            merged_clusters.append({"cluster": ci, "scene_counts": counts})
        per_cluster.append({
            "cluster": ci,
            "size": len(cl),
            "top_gt_scene": top,
            "purity": round(purity, 4),
            "gt_scene_counts": counts,
            "n_gt_outliers_in_cluster": labels.count("outliers"),
        })
    gt_scenes = sorted({v for v in gt_map.values() if v != "outliers"})
    gt_out = {n for n, v in gt_map.items() if v == "outliers"}
    frag_scenes = sorted(s for s in gt_scenes if len(scene_to_clusters.get(s, ())) > 1)
    over_frag = sorted(s for s in gt_scenes if len(scene_to_clusters.get(s, ())) > 2)
    return {
        "n_clusters": len(clusters),
        "n_gt_scenes": len(gt_scenes),
        "weighted_purity": round(float(np.average(purities, weights=sizes)), 4) if purities else 0.0,
        "min_purity": round(float(min(purities)), 4) if purities else 0.0,
        "fragmented_scenes": frag_scenes,
        "fragmented_gt_fraction": round(float(len(frag_scenes)) / float(max(1, len(gt_scenes))), 4),
        "over_fragmented_gt2_scenes": over_frag,
        "missing_scenes": sorted(s for s in gt_scenes if s not in scene_to_clusters),
        "merged_clusters": merged_clusters,
        "scene_to_clusters": {s: scene_to_clusters.get(s, []) for s in gt_scenes},
        "gt_outliers": len(gt_out),
        "gt_outliers_rejected": len(gt_out & set(outliers)),
        "outlier_rejection_rate": round(float(len(gt_out & set(outliers))) / float(max(1, len(gt_out))), 4),
        "per_cluster": per_cluster,
    }


def run_colmap_pseudo_ref(dump_dir: Path, gt_map: dict[str, str], scene_name: str, work_dir: Path) -> dict[str, Any]:
    """Optional official COLMAP SIFT + exhaustive pseudo-reference on one single-scene subset."""
    import pycolmap

    if work_dir.exists():
        shutil.rmtree(work_dir)
    sub_dir = work_dir / "images"
    sub_dir.mkdir(parents=True, exist_ok=True)
    names = sorted(n for n, v in gt_map.items() if v == scene_name)
    for n in names:
        shutil.copy2(dump_dir / n, sub_dir / n)
    db_path = work_dir / "database.db"
    models_dir = work_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    pycolmap.extract_features(str(db_path), str(sub_dir))
    pycolmap.match_exhaustive(str(db_path))
    pycolmap.set_random_seed(42)
    opts = pycolmap.IncrementalPipelineOptions()
    opts.multiple_models = True
    opts.num_threads = 1
    opts.random_seed = 42
    opts.ba_use_gpu = False
    opts.mapper.num_threads = 1
    opts.mapper.random_seed = 42
    opts.triangulation.random_seed = 42
    pycolmap.incremental_mapping(str(db_path), str(sub_dir), str(models_dir), options=opts)
    wall_s = round(time.perf_counter() - t0, 2)
    models = sorted(p for p in models_dir.iterdir() if p.is_dir())
    best_reg, best_pts, total_reg = 0, 0, 0
    for mp in models:
        try:
            rec = pycolmap.Reconstruction(str(mp))
            nr = rec.num_reg_images()
            np3 = rec.num_points3D()
            total_reg += nr
            if nr > best_reg:
                best_reg, best_pts = nr, np3
        except Exception:
            continue
    shutil.rmtree(work_dir, ignore_errors=True)
    return {
        "scene": scene_name,
        "method": "colmap_sift_exhaustive_t1",
        "n_input_images": len(names),
        "n_models": len(models),
        "total_registered_images": total_reg,
        "largest_model_registered": best_reg,
        "largest_model_sparse_pts": best_pts,
        "wall_seconds": wall_s,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--downloads-dir", type=Path, default=get_settings().runs_root / "e14_eth3d" / "downloads")
    ap.add_argument("--work-dir", type=Path, default=get_settings().runs_root / "e14_eth3d")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--per-scene-max", type=int, default=32)
    ap.add_argument("--n-outliers", type=int, default=24)
    ap.add_argument("--max-side", type=int, default=1600)
    ap.add_argument("--edge-threshold", type=float, default=0.45)
    ap.add_argument("--max-cluster-size", type=int, default=128)
    ap.add_argument("--pseudo-ref-scene", default="office")
    ap.add_argument("--skip-pseudo-ref", action="store_true")
    args = ap.parse_args()

    from spatial_imc.foundation.orchestrator import OrchestratorConfig, run_end_to_end_routed_hybrid

    archives = {
        "pipes": args.downloads_dir / "pipes_dslr_jpg.7z",
        "office": args.downloads_dir / "office_dslr_jpg.7z",
        "meadow": args.downloads_dir / "meadow_dslr_jpg.7z",
    }
    raw_scenes: dict[str, list[Path]] = {}
    for scene, arc in archives.items():
        if not arc.is_file():
            print(f"ERROR: missing archive {arc}", file=sys.stderr)
            return 1
        ext_dir = args.work_dir / "extracted" / scene
        _extract_7z(arc, ext_dir)
        raw_scenes[scene] = _list_scene_jpgs(ext_dir)
        print(f"[E14 scene] {scene}: {len(raw_scenes[scene])} raw images", flush=True)

    dump_dir = args.work_dir / "mixed_dump"
    gt_map, dump_meta = build_mixed_dump(
        raw_scenes,
        dump_dir,
        per_scene_max=args.per_scene_max,
        n_outliers=args.n_outliers,
        max_side=args.max_side,
    )
    print(f"[E14 dump] {json.dumps(dump_meta)}", flush=True)

    # Run Spatial-IMC unmodified end-to-end routed hybrid pipeline (zero GT passed!)
    run_out = args.work_dir / "pipeline_out"
    if run_out.exists():
        shutil.rmtree(run_out)
    cfg = OrchestratorConfig(
        method="routed_hybrid",
        model_id="depth-anything/DA3-BASE",
        process_res=504,
        max_points=20_000,
        edge_threshold=args.edge_threshold,
        use_cgrsb=True,
        enable_sparse_ba=True,
        strict_frontend=False,
        max_cluster_size=args.max_cluster_size,
        binary_ply=True,
        export_3dgs=False,
        device="cuda",
    )
    t0 = time.perf_counter()
    crashed = False
    error_msg: str | None = None
    res = None
    try:
        res = run_end_to_end_routed_hybrid("e14_eth3d_mixed", dump_dir, run_out, cfg=cfg)
    except Exception as exc:
        crashed = True
        error_msg = f"{type(exc).__name__}: {exc}"
    wall_s = round(time.perf_counter() - t0, 2)

    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "experiment_id": "E14_external_validity_non_imc",
        "note": "Numbered E14 because E13 is already occupied by E13_three_backend_and_wins.json.",
        "dataset_source": {
            "name": "ETH3D Multi-View Training DSLR JPG (Schops et al., CVPR 2017) + synthetic distractors",
            "url": "https://www.eth3d.net/datasets",
            "license": "CC BY-NC-SA 4.0 (original images NOT redistributed in repo; metadata only)",
            "scenes_used": ["pipes", "office", "meadow"],
            "is_imc25": False,
        },
        "privacy": {
            "exif_stripped": True,
            "exif_bytes_remaining": dump_meta["exif_bytes_remaining"],
            "max_side_px": dump_meta["max_side_px"],
            "filenames_anonymized": True,
            "original_images_published": False,
        },
        "dump_stats": dump_meta,
        "config": {
            "method": cfg.method,
            "edge_threshold": cfg.edge_threshold,
            "max_cluster_size": cfg.max_cluster_size,
            "process_res": cfg.process_res,
            "use_cgrsb": cfg.use_cgrsb,
            "enable_sparse_ba": cfg.enable_sparse_ba,
        },
        "execution": {
            "crashed": crashed,
            "error": error_msg,
            "wall_seconds": wall_s,
            "frontend_mode": res.frontend_mode if res else None,
            "pruner_applied": bool(res.pruner_applied) if res else False,
            "warnings": list(res.diagnostics.get("warnings", [])) if (res and res.diagnostics) else [],
        },
    }

    if res is not None and res.partition is not None:
        diag = partition_diagnostics(res.partition.clusters, list(res.partition.outliers), gt_map)
        route_details = []
        cl_diags = list(res.diagnostics.get("cluster_diagnostics", [])) if res.diagnostics else []
        by_idx = {}
        for cd in cl_diags:
            cid = cd.get("cluster", "")
            if isinstance(cid, str) and cid.startswith("cluster_"):
                try:
                    by_idx[int(cid.split("_")[1])] = cd
                except Exception:
                    pass
        da3_clusters = []
        ba_clusters = []
        for pc in diag["per_cluster"]:
            ci = pc["cluster"]
            cd = by_idx.get(ci, {})
            route = str(cd.get("route") or cd.get("path") or "unknown")
            entry = {
                **pc,
                "route": route,
                "ba_reg_ratio": cd.get("ba_reg_ratio"),
                "ba_sparse_pts": cd.get("ba_sparse_pts") or cd.get("sparse_points"),
                "peak_vram_gb": cd.get("peak_vram_gb"),
            }
            if "unposed" in route or "da3_rescue" in route:
                da3_clusters.append(ci)
            elif "ba" in route:
                ba_clusters.append(ci)
            route_details.append(entry)
        diag["per_cluster"] = route_details
        diag["da3_routed_clusters"] = da3_clusters
        diag["ba_routed_clusters"] = ba_clusters
        diag["n_da3_routed_clusters"] = len(da3_clusters)
        diag["n_ba_routed_clusters"] = len(ba_clusters)

        # Honest go/no-go failure mode check
        failure_modes: list[str] = []
        if diag["merged_clusters"]:
            failure_modes.append(
                f"merged_scenes: {len(diag['merged_clusters'])} cluster(s) mixed multiple true scenes ({diag['merged_clusters']})"
            )
        if diag["over_fragmented_gt2_scenes"]:
            failure_modes.append(
                f"over_fragmented_gt2: scene(s) {diag['over_fragmented_gt2_scenes']} split into >2 clusters"
            )
        if diag["missing_scenes"]:
            failure_modes.append(f"missing_scenes: {diag['missing_scenes']}")
        payload["partition_and_routing"] = diag
        payload["go_no_go"] = {
            "pass_no_merge_no_gt2_frag": len(failure_modes) == 0,
            "failure_modes": failure_modes,
            "verdict": (
                "PASS (no cross-scene merge, no >2-cluster fragmentation)"
                if not failure_modes
                else "FAIL — honest non-IMC failure mode(s): " + "; ".join(failure_modes)
            ),
        }
        payload["raw_benchmark_summary"] = {
            k: v for k, v in res.benchmark.__dict__.items()
            if isinstance(v, (int, float, str, bool, type(None)))
        }
        payload["raw_diagnostics_keys"] = sorted(list((res.diagnostics or {}).keys()))

    if not args.skip_pseudo_ref and args.pseudo_ref_scene in raw_scenes:
        print(f"[E14 pseudo-ref] running official COLMAP SIFT+exhaustive on '{args.pseudo_ref_scene}'", flush=True)
        payload["colmap_pseudo_ref"] = run_colmap_pseudo_ref(
            dump_dir, gt_map, args.pseudo_ref_scene, args.work_dir / "colmap_pseudo_ref"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({
        "execution": payload["execution"],
        "partition_summary": {
            k: payload["partition_and_routing"][k]
            for k in ("n_clusters", "n_gt_scenes", "weighted_purity", "fragmented_scenes", "fragmented_gt_fraction", "gt_outliers", "gt_outliers_rejected", "n_da3_routed_clusters", "n_ba_routed_clusters")
        } if "partition_and_routing" in payload else None,
        "go_no_go": payload.get("go_no_go"),
        "colmap_pseudo_ref": payload.get("colmap_pseudo_ref"),
    }, indent=2))
    print(f"[E14 DONE] -> {args.out}")
    return 0 if not crashed else 1


if __name__ == "__main__":
    raise SystemExit(main())
