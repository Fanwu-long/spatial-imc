"""E24 — Pre-Registered External Validation Across 5 Never-Used Multi-Scene Collections.

Reads ALL frozen parameters and collection definitions strictly from the
pre-registered commit ``experiments/E24.json`` (never modified after commit)
and evaluates all 11 baselines in a single pass across 5 completely unseen
multi-scene collections (16 strictly disjoint scenes, 464 EXIF-stripped shuffled
photos, 60 genuine cross-scene OOD distractors, 0% same-scene leakage):

  1. ``e24_tnt_vehicles_outdoor``       (T&T truck, train + Mip360 bicycle)
  2. ``e24_deepblending_mip360_indoor`` (Deep Blending drjohnson, playroom + Mip360 room)
  3. ``e24_mip360_tabletop_interior``   (Mip360 bonsai, counter, kitchen)
  4. ``e24_mip360_botanical_foliage``   (Mip360 flowers, garden, stump, treehill)
  5. ``e24_eth3d_unused_laser_gt``      (Unused ETH3D facade, electro, playground)

Baselines (all scored with exact official IMC25 ``metric.py``):
  V0_colmap_sift, V1_unpruned_ba, V2_clean_ba, V2_fold_guarded_ba,
  V4_partition_da3, V5_router, V5_fold_guarded_collapse,
  GLOMAP_clean, GLOMAP_partitioned, Pi3_unpartitioned, Pi3_partitioned.

Outputs: ``benchmarks/routing_study/e24_external_validation.json``.
"""
from __future__ import annotations
from spatial_imc.config import get_settings

import argparse
from contextlib import redirect_stdout
import gc
import io
import json
import math
from pathlib import Path
import random
import re
import shutil
import sys
import tempfile
import time
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from spatial_imc.diagnostics.fold import (  # noqa: E402
    CollapseCriterion,
    compute_ba_collapse_stats,
    exact_sign_test_two_sided,
    run_fold_guarded_clean_ba,
)
from spatial_imc.foundation.da3_reconstructor import DA3Config, reconstruct_cluster_da3  # noqa: E402
from spatial_imc.foundation.hybrid_pipeline import partition_match_graph_to_clusters  # noqa: E402
from spatial_imc.foundation.orchestrator import extract_ba_poses_with_model_counts  # noqa: E402
from spatial_imc.graph_ml.edge_pruner import MatchGraphEdgePruner, build_edge_feature_matrix  # noqa: E402
from spatial_imc.reconstruction.cluster_benchmark import (  # noqa: E402
    build_aliked_lightglue_match_db,
    rank_reconstruction_dirs,
    run_pruned_sfm_from_db,
)
from spatial_imc.retrieval.dinov2_retriever import VisualRetriever  # noqa: E402

DEFAULT_PREREG = REPO / "experiments" / "E24.json"
DEFAULT_OUT = REPO / "benchmarks" / "routing_study" / "e24_external_validation.json"
DEFAULT_RAW_SCENES = get_settings().resolved_e24_raw_scenes()
DEFAULT_WORK = get_settings().resolved_e24_work_root()
DEFAULT_METRIC_DIR = get_settings().resolved_metric_dir()
DEFAULT_DA3_SRC = get_settings().resolved_da3_src()
DEFAULT_PI3_SRC = get_settings().resolved_pi3_src()
DEFAULT_PI3_CKPT = get_settings().resolved_pi3_ckpt()
DEFAULT_GLOMAP_BIN = Path(get_settings().glomap_bin)

# Strictly disjoint distractor source pools per collection (0% target overlap!)
DISTRACTOR_POOLS: dict[str, list[str]] = {
    "e24_tnt_vehicles_outdoor": [
        "mip360_flowers", "mip360_garden", "mip360_stump", "mip360_treehill", "db_playroom", "mip360_bonsai"
    ],
    "e24_deepblending_mip360_indoor": [
        "tnt_truck", "tnt_train", "mip360_bicycle", "mip360_garden", "eth3d_facade", "eth3d_playground"
    ],
    "e24_mip360_tabletop_interior": [
        "tnt_truck", "tnt_train", "db_drjohnson", "db_playroom", "eth3d_facade", "eth3d_electro"
    ],
    "e24_mip360_botanical_foliage": [
        "mip360_bonsai", "mip360_counter", "mip360_kitchen", "mip360_room", "db_drjohnson", "db_playroom"
    ],
    "e24_eth3d_unused_laser_gt": [
        "tnt_truck", "tnt_train", "mip360_bicycle", "mip360_bonsai", "mip360_kitchen", "db_playroom"
    ],
}


def _qvec_to_rotmat(qvec: np.ndarray) -> np.ndarray:
    qw, qx, qy, qz = [float(v) for v in qvec]
    return np.array(
        [
            [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qw * qz), 2.0 * (qx * qz + qw * qy)],
            [2.0 * (qx * qy + qw * qz), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qw * qx)],
            [2.0 * (qx * qz - qw * qy), 2.0 * (qy * qz + qw * qx), 1.0 - 2.0 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )


def _load_scene_gt(raw_root: Path, scene_key: str) -> tuple[dict[str, tuple[Path, np.ndarray, np.ndarray]], bool]:
    """Return ({img_name: (img_path, R_w2c, t_w2c)}, is_metric_meters)."""
    if scene_key.startswith("eth3d_"):
        sc = scene_key.split("eth3d_", 1)[1]
        base = raw_root / scene_key / sc
        images_txt = base / "dslr_calibration_jpg" / "images.txt"
        img_root = base / "images"
        out: dict[str, tuple[Path, np.ndarray, np.ndarray]] = {}
        lines = [ln.strip() for ln in images_txt.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
        for i in range(0, len(lines), 2):
            toks = lines[i].split()
            if len(toks) < 10:
                continue
            qvec = np.array([float(toks[1]), float(toks[2]), float(toks[3]), float(toks[4])], dtype=np.float64)
            tvec = np.array([float(toks[5]), float(toks[6]), float(toks[7])], dtype=np.float64)
            rel_name = " ".join(toks[9:])
            p = img_root / rel_name
            if not p.is_file():
                p = img_root / Path(rel_name).name
            if p.is_file():
                out[Path(rel_name).name] = (p, _qvec_to_rotmat(qvec), tvec)
        return out, True

    import pycolmap

    if scene_key.startswith("tnt_"):
        sc = scene_key.split("tnt_", 1)[1].lower()
        base = raw_root / "tandt_db" / "tandt" / sc
    elif scene_key.startswith("db_"):
        sc = scene_key.split("db_", 1)[1].lower()
        base = raw_root / "tandt_db" / "db" / sc
    elif scene_key.startswith("mip360_"):
        sc = scene_key.split("mip360_", 1)[1]
        base = raw_root / scene_key / sc
    else:
        raise ValueError(f"Unknown scene_key: {scene_key}")

    rec = pycolmap.Reconstruction(str(base / "sparse" / "0"))
    img_dir = base / "images"
    out = {}
    for im in rec.images.values():
        if not im.has_pose:
            continue
        p = img_dir / im.name
        if not p.is_file():
            p = img_dir / Path(im.name).name
        if not p.is_file():
            continue
        cfw = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
        out[Path(im.name).name] = (p, np.asarray(cfw.rotation.matrix(), dtype=np.float64), np.asarray(cfw.translation, dtype=np.float64))
    return out, False


def _equispaced_keys(keys: list[str], n: int) -> list[str]:
    sk = sorted(keys)
    if len(sk) <= n:
        return sk
    idxs = [int(round(i * (len(sk) - 1) / float(n - 1))) for i in range(n)]
    picked = [sk[i] for i in sorted(set(idxs))]
    # Ensure exact count n if rounding collided
    for k in sk:
        if len(picked) >= n:
            break
        if k not in picked:
            picked.append(k)
    return sorted(picked[:n])


def _scene_thresholds_str(poses: list[tuple[np.ndarray, np.ndarray]], is_metric: bool) -> str:
    if is_metric:
        return "0.025;0.05;0.1;0.2;0.5;1.0"
    centers = np.array([-(R.T @ t) for R, t in poses], dtype=np.float64)
    if len(centers) < 2:
        return "0.025;0.05;0.1;0.2;0.5;1.0"
    dists = np.linalg.norm(centers[:, None, :] - centers[None, :, :], axis=-1)
    iu = np.triu_indices(len(centers), k=1)
    med = float(np.median(dists[iu]))
    if not math.isfinite(med) or med <= 1e-9:
        med = 1.0
    # Standard IMC25 scale-normalized translation thresholds (0.5%, 1%, 2%, 4%, 10%, 20% of median baseline)
    ratios = [0.005, 0.01, 0.02, 0.04, 0.1, 0.2]
    return ";".join(f"{med * r:.6f}" for r in ratios)


def _strip_resize_save(src: Path, dst: Path, max_side: int = 1600) -> int:
    with Image.open(src) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        if max(w, h) > max_side:
            sc = float(max_side) / float(max(w, h))
            rgb = rgb.resize((max(1, int(round(w * sc))), max(1, int(round(h * sc)))), Image.Resampling.LANCZOS)
        dst.parent.mkdir(parents=True, exist_ok=True)
        rgb.save(dst, format="JPEG", quality=92)
    with Image.open(dst) as check:
        return len(check.info.get("exif", b""))


def build_collection_dump(
    col_name: str,
    spec: dict[str, Any],
    raw_root: Path,
    dump_dir: Path,
    seed: int = 42,
) -> dict[str, Any]:
    meta_p = dump_dir / "dump_meta.json"
    if meta_p.is_file() and (dump_dir / "gt_labels.csv").is_file() and (dump_dir / "thresholds.csv").is_file():
        return json.loads(meta_p.read_text(encoding="utf-8"))

    img_dir = dump_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    targets: dict[str, int] = spec["targets"]
    d_pool = DISTRACTOR_POOLS[col_name]
    assert set(targets.keys()).isdisjoint(set(d_pool)), f"Distractor leakage in {col_name}!"

    items: list[tuple[str, Path, str, np.ndarray | None, np.ndarray | None, str]] = []
    th_rows: list[dict[str, str]] = []
    for sk, count in sorted(targets.items()):
        gt_map, is_metric = _load_scene_gt(raw_root, sk)
        chosen = _equispaced_keys(list(gt_map.keys()), int(count))
        assert len(chosen) == int(count), f"{sk}: expected {count} imgs, got {len(chosen)}"
        poses_for_th = []
        for nm in chosen:
            p, R, t = gt_map[nm]
            poses_for_th.append((R, t))
            items.append((f"{sk}__{nm}", p, sk, R, t, sk))
        th_rows.append({"dataset": col_name, "scene": sk, "thresholds": _scene_thresholds_str(poses_for_th, is_metric)})

    n_dist_target = int(spec["distractors"])
    per_pool = max(1, n_dist_target // len(d_pool))
    d_added = 0
    for dsk in d_pool:
        if d_added >= n_dist_target:
            break
        gt_map, _ = _load_scene_gt(raw_root, dsk)
        chosen = _equispaced_keys(list(gt_map.keys()), per_pool)
        for nm in chosen:
            if d_added >= n_dist_target:
                break
            p, _, _ = gt_map[nm]
            items.append((f"ood_{dsk}__{nm}", p, "outliers", None, None, dsk))
            d_added += 1

    rng = random.Random(seed + sum(ord(c) for c in col_name))
    rng.shuffle(items)

    gt_rows = []
    manifest: dict[str, Any] = {}
    exif_bytes = 0
    for idx, (_tag, src_p, gt_sc, R, t, src_scene) in enumerate(items):
        anon = f"img_{idx:04d}.jpg"
        exif_bytes += _strip_resize_save(src_p, img_dir / anon, max_side=1600)
        if R is not None and t is not None:
            rs = ";".join(f"{float(v):.8f}" for v in R.reshape(-1))
            ts = ";".join(f"{float(v):.8f}" for v in t.reshape(-1))
        else:
            rs = ";".join(["nan"] * 9)
            ts = ";".join(["nan"] * 3)
        gt_rows.append({"dataset": col_name, "scene": gt_sc, "image": anon, "rotation_matrix": rs, "translation_vector": ts})
        manifest[anon] = {"gt_scene": gt_sc, "source_scene": src_scene}

    gt_df = pd.DataFrame(gt_rows)
    th_df = pd.DataFrame(th_rows)
    gt_df.to_csv(dump_dir / "gt_labels.csv", index=False)
    th_df.to_csv(dump_dir / "thresholds.csv", index=False)

    same_scene_leak = sum(
        1 for m in manifest.values() if m["gt_scene"] == "outliers" and m["source_scene"] in targets
    )
    meta = {
        "collection": col_name,
        "total_images": len(items),
        "per_scene_counts": {s: int((gt_df["scene"] == s).sum()) for s in sorted(targets)},
        "n_gt_outliers": int((gt_df["scene"] == "outliers").sum()),
        "same_scene_distractor_leakage": int(same_scene_leak),
        "exif_bytes_remaining": int(exif_bytes),
        "manifest": manifest,
    }
    meta_p.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def _score_preds(
    preds: dict[str, tuple[str, np.ndarray | None, np.ndarray | None]],
    col_name: str,
    gt_df: pd.DataFrame,
    th_df: pd.DataFrame,
    imc_metric: Any,
) -> dict[str, Any]:
    rows = []
    n_reg = 0
    for _, row in gt_df.iterrows():
        n = row["image"]
        if n in preds and preds[n][0] != "outliers" and preds[n][1] is not None and preds[n][2] is not None:
            sc, R, t = preds[n]
            rs = ";".join(f"{float(v):.8f}" for v in np.asarray(R, dtype=np.float64).reshape(-1))
            ts = ";".join(f"{float(v):.8f}" for v in np.asarray(t, dtype=np.float64).reshape(-1))
            n_reg += 1
        else:
            sc, rs, ts = "outliers", ";".join(["nan"] * 9), ";".join(["nan"] * 3)
        rows.append({"dataset": col_name, "scene": sc, "image": n, "rotation_matrix": rs, "translation_vector": ts})
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "pred.csv"
        gt_p = Path(td) / "gt.csv"
        th_p = Path(td) / "th.csv"
        pd.DataFrame(rows).to_csv(p, index=False)
        gt_df.to_csv(gt_p, index=False)
        th_df.to_csv(th_p, index=False)
        buf = io.StringIO()
        with redirect_stdout(buf):
            res = imc_metric.score(gt_csv=str(gt_p), user_csv=str(p), thresholds_csv=str(th_p), verbose=True)
        txt = buf.getvalue()
        val = float(res[0][0]) if isinstance(res, tuple) and isinstance(res[0], (tuple, list)) else float(res)
        mm = re.search(r"mAA=([0-9.]+)%,\s*clusterness=([0-9.]+)%", txt)
        return {
            "imc25": round(val, 4),
            "maa": round(float(mm.group(1)), 4) if mm else 0.0,
            "clusterness": round(float(mm.group(2)), 4) if mm else 0.0,
            "n_reg": int(n_reg),
        }


def _models_dir_to_preds(models_dir: Path, image_names: list[str]) -> dict[str, tuple[str, np.ndarray | None, np.ndarray | None]]:
    import pycolmap

    recs = []
    if models_dir.is_dir():
        for d in sorted(p for p in models_dir.iterdir() if p.is_dir()):
            try:
                r = pycolmap.Reconstruction(str(d))
                if r.num_reg_images() > 0:
                    recs.append((r.num_reg_images(), int(r.num_points3D()), d, r))
            except Exception:
                continue
    recs = rank_reconstruction_dirs(recs, prefer_consistency=False)
    assigned: dict[str, tuple[str, np.ndarray | None, np.ndarray | None]] = {}
    for ci, (_, _, _, rec) in enumerate(recs):
        cname = f"cluster_{ci}"
        for img in rec.images.values():
            if img.name not in assigned and img.has_pose:
                cfw = img.cam_from_world() if callable(img.cam_from_world) else img.cam_from_world
                assigned[img.name] = (cname, np.asarray(cfw.rotation.matrix(), dtype=np.float64), np.asarray(cfw.translation, dtype=np.float64))
    for n in image_names:
        if n not in assigned:
            assigned[n] = ("outliers", None, None)
    return assigned


def _run_colmap_sift_t1(image_dir: Path, work_dir: Path, seed: int = 42) -> Path:
    import subprocess

    models_dir = work_dir / "models"
    if models_dir.is_dir() and any(models_dir.iterdir()):
        return models_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    db_path = work_dir / "database.db"
    if db_path.exists():
        db_path.unlink()
    # Run COLMAP SIFT extraction + matching + t=1 BA in a fresh subprocess to isolate
    # Windows FreeImage/OpenCV memory from PyTorch/Pi3/DA3 allocations in the parent process.
    code = (
        "from pathlib import Path; import pycolmap; "
        f"db=Path(r'{db_path}'); img=Path(r'{image_dir}'); out=Path(r'{models_dir}'); "
        "ext_opts=pycolmap.FeatureExtractionOptions(); ext_opts.num_threads=4; "
        "pycolmap.extract_features(str(db), str(img), extraction_options=ext_opts); "
        "pycolmap.match_exhaustive(str(db)); "
        "out.mkdir(parents=True, exist_ok=True); "
        "opts=pycolmap.IncrementalPipelineOptions(); opts.num_threads=1; "
        f"setattr(opts, 'random_seed', {int(seed)}) if hasattr(opts, 'random_seed') else None; "
        "recs=pycolmap.incremental_mapping(str(db), str(img), str(out), options=opts); "
        "[((out/str(k)).mkdir(parents=True, exist_ok=True), r.write(str(out/str(k)))) for k, r in recs.items()]"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
    return models_dir


def _run_pi3_poses(
    pi3_model: Any,
    img_paths: list[Path],
    pixel_limit: int = 255000,
    device: str = "cuda",
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Run Pi3 inference on a list of image paths and return {name: (R_w2c, t_w2c)}."""
    import torch
    from torchvision import transforms

    if len(img_paths) < 2:
        return {}
    pils = [Image.open(p).convert("RGB") for p in img_paths]
    w0, h0 = pils[0].size
    scale = math.sqrt(float(pixel_limit) / float(max(1, w0 * h0)))
    wt, ht = w0 * scale, h0 * scale
    k, m = round(wt / 14.0), round(ht / 14.0)
    while (k * 14) * (m * 14) > pixel_limit and (k > 1 or m > 1):
        if k / max(1, m) > wt / max(1e-6, ht):
            k -= 1
        else:
            m -= 1
    tw, th = max(1, k) * 14, max(1, m) * 14
    to_t = transforms.ToTensor()
    tensors = [to_t(im.resize((tw, th), Image.Resampling.LANCZOS)) for im in pils]
    batch = torch.stack(tensors, dim=0).unsqueeze(0).to(device)  # (1, N, 3, H, W)
    dtype = torch.float16
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=dtype):
        res = pi3_model(batch)
    c2w = res["camera_poses"][0].detach().float().cpu().numpy()  # (N, 4, 4)
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for p, mat in zip(img_paths, c2w):
        r_c2w = mat[:3, :3]
        t_c2w = mat[:3, 3]
        r_w2c = r_c2w.T
        t_w2c = -(r_w2c @ t_c2w)
        out[p.name] = (r_w2c, t_w2c)
    del batch, res
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def _partition_diagnostics(clusters: list[list[str]], outliers: list[str], gt_map: dict[str, str]) -> dict[str, Any]:
    gt_scenes = sorted({v for v in gt_map.values() if v != "outliers"})
    gt_out = {n for n, v in gt_map.items() if v == "outliers"}
    pred_out = set(outliers)
    tot_c = 0
    pure_hits = 0
    scene_to_cl: dict[str, set[int]] = {s: set() for s in gt_scenes}
    for ci, cl in enumerate(clusters):
        counts: dict[str, int] = {}
        for n in cl:
            g = gt_map.get(n, "outliers")
            counts[g] = counts.get(g, 0) + 1
            if g in scene_to_cl:
                scene_to_cl[g].add(ci)
        tot_c += len(cl)
        if counts:
            pure_hits += max(counts.values())
    frag = sum(1 for s in gt_scenes if len(scene_to_cl[s]) > 1)
    return {
        "n_clusters": len(clusters),
        "n_gt_scenes": len(gt_scenes),
        "weighted_purity": round(pure_hits / float(max(1, tot_c)), 4),
        "fragmented_gt_scenes": frag,
        "gt_outliers": len(gt_out),
        "gt_outliers_rejected": len(gt_out & pred_out),
    }


def _sign_test_summary(a: list[float], b: list[float]) -> dict[str, Any]:
    va = np.asarray(a, dtype=float)
    vb = np.asarray(b, dtype=float)
    diff = va - vb
    n_pos = int(np.sum(diff > 1e-6))
    n_neg = int(np.sum(diff < -1e-6))
    n_tie = int(np.sum(np.abs(diff) <= 1e-6))
    return {
        "n_collections": int(len(diff)),
        "a_macro": round(float(va.mean()), 4),
        "b_macro": round(float(vb.mean()), 4),
        "delta_mean": round(float(diff.mean()), 4),
        "n_improved": n_pos,
        "n_hurt": n_neg,
        "n_tied": n_tie,
        "n_nonzero": n_pos + n_neg,
        "exact_sign_test_p_two_sided": exact_sign_test_two_sided(n_pos, n_neg),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--prereg", type=Path, default=DEFAULT_PREREG)
    ap.add_argument("--raw-scenes", type=Path, default=DEFAULT_RAW_SCENES)
    ap.add_argument("--work-root", type=Path, default=DEFAULT_WORK)
    ap.add_argument("--metric-dir", type=Path, default=DEFAULT_METRIC_DIR)
    ap.add_argument("--da3-src", type=Path, default=DEFAULT_DA3_SRC)
    ap.add_argument("--pi3-src", type=Path, default=DEFAULT_PI3_SRC)
    ap.add_argument("--pi3-ckpt", type=Path, default=DEFAULT_PI3_CKPT)
    ap.add_argument("--glomap-bin", type=Path, default=DEFAULT_GLOMAP_BIN)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--worker-collection", type=str, default=None, help="Internal: run single collection in isolated process.")
    args = ap.parse_args()

    prereg = json.loads(args.prereg.read_text(encoding="utf-8"))
    if args.worker_collection is None:
        import subprocess

        for col_name in prereg["collections_spec"]:
            col_cache = args.work_root / col_name / "e24_col_result.json"
            if col_cache.is_file():
                print(f"[CACHE] {col_name} already completed -> {col_cache}", flush=True)
                continue
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--prereg", str(args.prereg),
                "--raw-scenes", str(args.raw_scenes),
                "--work-root", str(args.work_root),
                "--metric-dir", str(args.metric_dir),
                "--da3-src", str(args.da3_src),
                "--pi3-src", str(args.pi3_src),
                "--pi3-ckpt", str(args.pi3_ckpt),
                "--glomap-bin", str(args.glomap_bin),
                "--out", str(args.out),
                "--worker-collection", col_name,
            ]
            subprocess.run(cmd, check=True)
        # All 5 collections finished; load cached JSONs and aggregate cleanly!
        per_collection = {
            col_name: json.loads((args.work_root / col_name / "e24_col_result.json").read_text(encoding="utf-8"))
            for col_name in prereg["collections_spec"]
        }
        fp = prereg["frozen_parameters"]
    else:
        fp = prereg["frozen_parameters"]
        cc = fp["collapse_criterion"]
        criterion = CollapseCriterion(
            min_dataset_reg_ratio=float(cc["min_dataset_reg_ratio"]),
            min_largest_model_sparse_pts=int(cc["min_largest_model_sparse_pts"]),
            partial_reg_ratio_ceil=float(cc["partial_reg_ratio_ceil"]),
            min_largest_model_share_when_partial=float(cc["min_largest_model_share_when_partial"]),
        )
        sys.path.insert(0, str(args.metric_dir))
        import metric as imc_metric  # noqa: E402
        from scripts.run_external_baselines import run_glomap_on_db, run_glomap_partitioned_dataset  # noqa: E402

        pruner = MatchGraphEdgePruner.load(REPO / fp["pruner_weights"])
        retriever = VisualRetriever(device="cuda", allow_fallback=False)
        sys.path.insert(0, str(args.pi3_src))
        import torch  # noqa: E402
        from pi3.models.pi3 import Pi3  # noqa: E402
        from safetensors.torch import load_file  # noqa: E402

        per_collection = {}
        target_items = [(args.worker_collection, prereg["collections_spec"][args.worker_collection])]
        pi3_model = None
        for col_name, spec in target_items:
            print(f"\n================ {col_name} ================", flush=True)
            col_dir = args.work_root / col_name
            col_cache = col_dir / "e24_col_result.json"
            dump_dir = col_dir / "dump"
            meta = build_collection_dump(col_name, spec, args.raw_scenes, dump_dir, seed=int(fp["ba_seed"]))
            img_dir = dump_dir / "images"
            gt_df = pd.read_csv(dump_dir / "gt_labels.csv")
            th_df = pd.read_csv(dump_dir / "thresholds.csv")
            image_names = sorted(gt_df["image"].tolist())
            gt_map = dict(zip(gt_df["image"], gt_df["scene"]))
            timings: dict[str, float] = {}
            variants: dict[str, Any] = {}

            t0 = time.perf_counter()
            v0_models = _run_colmap_sift_t1(img_dir, col_dir / "v0_sift", seed=int(fp["ba_seed"]))
            timings["V0_colmap_sift_s"] = round(time.perf_counter() - t0, 2)
            variants["V0_colmap_sift"] = _score_preds(_models_dir_to_preds(v0_models, image_names), col_name, gt_df, th_df, imc_metric)
            print(f"  V0 SIFT: {variants['V0_colmap_sift']} ({timings['V0_colmap_sift_s']}s)", flush=True)

            t0 = time.perf_counter()
            db_path, edge_obs, _ = build_aliked_lightglue_match_db(
                dataset_name=col_name,
                scene_dir=img_dir,
                image_names=image_names,
                work_dir=col_dir / "match_db",
                retriever=retriever,
                gt_scene_by_image={},
                top_k=min(25, len(image_names) - 1),
                min_score=0.25,
                device="cuda",
            )
            timings["match_db_s"] = round(time.perf_counter() - t0, 2)
            # Release retriever GPU/CPU memory once match DB is built
            del retriever
            torch.cuda.empty_cache()
            gc.collect()

            t0 = time.perf_counter()
            v1_models, _ = run_pruned_sfm_from_db(
                source_db_path=db_path,
                scene_dir=img_dir,
                image_names=image_names,
                pruned_work_dir=col_dir / "v1_unpruned_ba",
                drop_pairs=set(),
                num_threads=int(fp["ba_num_threads"]),
                seed=int(fp["ba_seed"]),
            )
            timings["V1_unpruned_ba_s"] = round(time.perf_counter() - t0, 2)
            variants["V1_unpruned_ba"] = _score_preds(_models_dir_to_preds(v1_models, image_names), col_name, gt_df, th_df, imc_metric)
            print(f"  V1 Unpruned BA: {variants['V1_unpruned_ba']} ({timings['V1_unpruned_ba_s']}s)", flush=True)

            X = build_edge_feature_matrix(edge_obs)
            probs = pruner.predict_proba(X)
            keep_mask = pruner.keep_mask_connectivity_safe(
                edge_obs,
                X,
                threshold=float(fp["edge_threshold"]),
                min_node_degree=int(fp["pruner_min_node_degree"]),
                min_rescue_prob=float(fp["pruner_min_rescue_prob"]),
            )
            drop_pairs: set[tuple[str, str]] = set()
            kept_weights: dict[tuple[str, str], float] = {}
            for obs, prob, kept in zip(edge_obs, probs, keep_mask):
                key = (obs.image0, obs.image1) if obs.image0 < obs.image1 else (obs.image1, obs.image0)
                if not kept:
                    drop_pairs.add(key)
                else:
                    eff = max(float(prob), float(fp["edge_threshold"]))
                    if key not in kept_weights or eff > kept_weights[key]:
                        kept_weights[key] = eff

            t0 = time.perf_counter()
            v2_models, _ = run_pruned_sfm_from_db(
                source_db_path=db_path,
                scene_dir=img_dir,
                image_names=image_names,
                pruned_work_dir=col_dir / "v2_clean_ba",
                drop_pairs=drop_pairs,
                num_threads=int(fp["ba_num_threads"]),
                seed=int(fp["ba_seed"]),
            )
            timings["V2_clean_ba_s"] = round(time.perf_counter() - t0, 2)
            v2_poses, v2_mids, _, v2_mpts = extract_ba_poses_with_model_counts(v2_models)
            variants["V2_clean_ba"] = _score_preds(_models_dir_to_preds(v2_models, image_names), col_name, gt_df, th_df, imc_metric)
            print(f"  V2 Clean BA: {variants['V2_clean_ba']} (dropped {len(drop_pairs)}/{len(edge_obs)})", flush=True)

            clean_db = col_dir / "v2_clean_ba" / "database.db"
            t0 = time.perf_counter()
            stats_before = compute_ba_collapse_stats(v2_models, len(image_names), criterion=criterion)
            fg = run_fold_guarded_clean_ba(
                clean_db_path=clean_db,
                models_dir=v2_models,
                scene_dir=img_dir,
                work_dir=col_dir / "v2_fold_guard",
                total_images=len(image_names),
                num_threads=int(fp["ba_num_threads"]),
                seed=int(fp["ba_seed"]),
                criterion=criterion,
            )
            timings["V2_fold_guard_s"] = round(time.perf_counter() - t0, 2)
            if fg.fold_detected and fg.repaired_models_dir:
                variants["V2_fold_guarded_ba"] = _score_preds(
                    _models_dir_to_preds(Path(fg.repaired_models_dir), image_names), col_name, gt_df, th_df, imc_metric
                )
            else:
                variants["V2_fold_guarded_ba"] = dict(variants["V2_clean_ba"])
            print(
                f"  V2 Fold-Guarded: {variants['V2_fold_guarded_ba']} "
                f"(fold={fg.fold_detected}, flagged={list(fg.flagged_models)}, coll={fg.collapse_fallback_triggered})",
                flush=True,
            )

            e_sorted = sorted(kept_weights.keys())
            part = partition_match_graph_to_clusters(
                image_names,
                e_sorted,
                [kept_weights[e] for e in e_sorted],
                score_threshold=float(fp["edge_threshold"]),
                min_cluster_size=int(fp["partition_min_cluster_size"]),
                prune_weak_bridges=bool(fp["partition_prune_weak_bridges"]),
                weak_bridge_threshold=float(fp["partition_weak_bridge_threshold"]),
                max_cluster_size=int(fp["partition_max_cluster_size"]),
                use_overlap=False,
            )
            pdiag = _partition_diagnostics(part.clusters, list(part.outliers), gt_map)
            print(f"  Partition: {pdiag}", flush=True)

            def gl_scorer(p: Any, _col: str = col_name, _gt: Any = gt_df, _th: Any = th_df) -> dict[str, Any]:
                return _score_preds(p, _col, _gt, _th, imc_metric)
            t0 = time.perf_counter()
            try:
                gl_res_c = run_glomap_on_db(
                    str(args.glomap_bin), clean_db, img_dir, col_dir / "glomap_clean", image_names, gl_scorer
                )
                variants["GLOMAP_clean"] = {
                    "imc25": round(float(gl_res_c["imc25"] or 0.0), 4),
                    "maa": round(float(gl_res_c.get("maa") or 0.0), 4),
                    "clusterness": round(float(gl_res_c.get("clusterness") or 0.0), 4),
                    "n_reg": int(gl_res_c.get("registered_images") or 0),
                    "status": gl_res_c.get("status", "ok"),
                    **({"error": gl_res_c["error"]} if gl_res_c.get("error") else {}),
                }
            except Exception as exc:
                variants["GLOMAP_clean"] = {
                    "imc25": 0.0, "maa": 0.0, "clusterness": 0.0, "n_reg": 0, "error": f"{type(exc).__name__}: {str(exc)[:180]}"
                }
            timings["GLOMAP_clean_s"] = round(time.perf_counter() - t0, 2)

            t0 = time.perf_counter()
            try:
                gl_res_p = run_glomap_partitioned_dataset(
                    str(args.glomap_bin), clean_db, img_dir, part.clusters, col_dir / "glomap_part", image_names, gl_scorer
                )
                variants["GLOMAP_partitioned"] = {
                    "imc25": round(float(gl_res_p["imc25"] or 0.0), 4),
                    "maa": round(float(gl_res_p.get("maa") or 0.0), 4),
                    "clusterness": round(float(gl_res_p.get("clusterness") or 0.0), 4),
                    "n_reg": int(gl_res_p.get("registered_images") or 0),
                    "status": gl_res_p.get("status", "ok"),
                    **({"error": gl_res_p["error"]} if gl_res_p.get("error") else {}),
                }
            except Exception as exc:
                variants["GLOMAP_partitioned"] = {
                    "imc25": 0.0, "maa": 0.0, "clusterness": 0.0, "n_reg": 0, "error": f"{type(exc).__name__}: {str(exc)[:180]}"
                }
            timings["GLOMAP_partitioned_s"] = round(time.perf_counter() - t0, 2)
            print(f"  GLOMAP clean={variants['GLOMAP_clean']['imc25']:.2f}, part={variants['GLOMAP_partitioned']['imc25']:.2f}", flush=True)

            # Load Pi3 strictly for step 7, then free completely before DA3
            print(f"  [Pi3] Loading weights from {args.pi3_ckpt}...", flush=True)
            pi3_model = Pi3().eval()
            pi3_model.load_state_dict(load_file(str(args.pi3_ckpt)))
            pi3_model = pi3_model.to("cuda")
            t0 = time.perf_counter()
            try:
                pi3_u_poses = _run_pi3_poses(
                    pi3_model, [img_dir / n for n in image_names], pixel_limit=int(fp["pi3_pixel_limit"]), device="cuda"
                )
                pi3_u_preds = {n: ("cluster_0", pi3_u_poses[n][0], pi3_u_poses[n][1]) if n in pi3_u_poses else ("outliers", None, None) for n in image_names}
                variants["Pi3_unpartitioned"] = _score_preds(pi3_u_preds, col_name, gt_df, th_df, imc_metric)
            except Exception as exc:
                variants["Pi3_unpartitioned"] = {
                    "imc25": 0.0, "maa": 0.0, "clusterness": 0.0, "n_reg": 0, "error": f"{type(exc).__name__}: {str(exc)[:180]}"
                }
            timings["Pi3_unpartitioned_s"] = round(time.perf_counter() - t0, 2)

            t0 = time.perf_counter()
            pi3_p_preds: dict[str, tuple[str, np.ndarray | None, np.ndarray | None]] = {}
            pi3_p_errors: list[str] = []
            for ci, cl in enumerate(part.clusters):
                cid = f"cluster_{ci}"
                try:
                    cp = _run_pi3_poses(
                        pi3_model, [img_dir / n for n in cl], pixel_limit=int(fp["pi3_pixel_limit"]), device="cuda"
                    )
                    for n in cl:
                        if n in cp:
                            pi3_p_preds[n] = (cid, cp[n][0], cp[n][1])
                except Exception as exc:
                    pi3_p_errors.append(f"{cid}: {type(exc).__name__}: {str(exc)[:100]}")
            for n in image_names:
                if n not in pi3_p_preds:
                    pi3_p_preds[n] = ("outliers", None, None)
            variants["Pi3_partitioned"] = _score_preds(pi3_p_preds, col_name, gt_df, th_df, imc_metric)
            if pi3_p_errors:
                variants["Pi3_partitioned"]["cluster_errors"] = pi3_p_errors
            timings["Pi3_partitioned_s"] = round(time.perf_counter() - t0, 2)
            del pi3_model
            torch.cuda.empty_cache()
            gc.collect()
            print(
                f"  Pi3 unpart={variants['Pi3_unpartitioned']['imc25']:.2f} ({timings['Pi3_unpartitioned_s']}s), "
                f"part={variants['Pi3_partitioned']['imc25']:.2f} ({timings['Pi3_partitioned_s']}s)",
                flush=True,
            )

            da3_cfg = DA3Config(
                model_id=str(fp["da3_model_id"]),
                process_res=int(fp["da3_process_res"]),
                conf_thresh_percentile=20.0,
                max_points=20_000,
                web_max_points=2_000,
                binary_ply=True,
                sampling_method="random",
                normal_mode="view_ray",
                rescale_intrinsics_to_source=True,
                da3_src_path=args.da3_src,
                export_3dgs=False,
            )
            t0 = time.perf_counter()
            v4_preds: dict[str, tuple[str, np.ndarray | None, np.ndarray | None]] = {}
            v5_preds: dict[str, tuple[str, np.ndarray | None, np.ndarray | None]] = {}
            cluster_routing: list[dict[str, Any]] = []
            for ci, cl in enumerate(part.clusters):
                cid = f"cluster_{ci}"
                da3_out = col_dir / f"_da3_c{ci}"
                try:
                    cres = reconstruct_cluster_da3([img_dir / n for n in cl], da3_out, cfg=da3_cfg, device="cuda")
                    da3_poses = cres.poses_w2c
                except Exception:
                    da3_poses = {}
                shutil.rmtree(da3_out, ignore_errors=True)
                for n in cl:
                    if n in da3_poses:
                        v4_preds[n] = (cid, da3_poses[n][0], da3_poses[n][1])

                reg_in_cl = [n for n in cl if n in v2_poses]
                ba_ratio = len(reg_in_cl) / float(max(1, len(cl)))
                m_counts: dict[str, int] = {}
                for n in reg_in_cl:
                    mid = v2_mids[n]
                    m_counts[mid] = m_counts.get(mid, 0) + 1
                best_mid = max(m_counts.items(), key=lambda kv: (kv[1], v2_mpts.get(kv[0], 0)))[0] if m_counts else None
                best_pts = int(v2_mpts.get(best_mid, 0)) if best_mid else 0
                choose_ba = (ba_ratio >= float(fp["router_min_ratio"])) and (best_pts >= int(fp["router_min_sparse_pts"]))
                cluster_routing.append({
                    "cluster": cid, "size": len(cl), "ba_reg_ratio": round(ba_ratio, 4),
                    "ba_best_model_pts": best_pts, "choice": "ba" if choose_ba else "da3",
                })
                if choose_ba:
                    for n in cl:
                        if n in v2_poses:
                            v5_preds[n] = (f"{cid}_{v2_mids[n]}", v2_poses[n][0], v2_poses[n][1])
                else:
                    for n in cl:
                        if n in da3_poses:
                            v5_preds[n] = (cid, da3_poses[n][0], da3_poses[n][1])
            for n in image_names:
                v4_preds.setdefault(n, ("outliers", None, None))
                v5_preds.setdefault(n, ("outliers", None, None))
            timings["V4_V5_da3_s"] = round(time.perf_counter() - t0, 2)
            variants["V4_partition_da3"] = _score_preds(v4_preds, col_name, gt_df, th_df, imc_metric)
            variants["V5_router"] = _score_preds(v5_preds, col_name, gt_df, th_df, imc_metric)
            variants["V5_fold_guarded_collapse"] = (
                dict(variants["V5_router"]) if fg.collapse_fallback_triggered else dict(variants["V2_fold_guarded_ba"])
            )
            print(
                f"  V4 Part+DA3={variants['V4_partition_da3']['imc25']:.2f}, "
                f"V5 Router={variants['V5_router']['imc25']:.2f}, "
                f"V5 FG+Coll={variants['V5_fold_guarded_collapse']['imc25']:.2f}",
                flush=True,
            )

            res_obj = {
                "dump_stats": {k: v for k, v in meta.items() if k != "manifest"},
                "edges_total": len(edge_obs),
                "edges_dropped": len(drop_pairs),
                "partition": pdiag,
                "ba_collapse_stats_before": stats_before.to_dict(),
                "ba_collapse_stats_after": fg.ba_collapse_stats.to_dict(),
                "fold_guard": {
                    "checked_models": list(fg.checked_models),
                    "flagged_models": list(fg.flagged_models),
                    "fold_detected": bool(fg.fold_detected),
                    "n_folded_pred": int(fg.n_folded_pred),
                    "n_cross_cut_edges_removed": int(fg.n_cross_cut_edges_removed),
                    "collapse_fallback_triggered": bool(fg.collapse_fallback_triggered),
                },
                "cluster_routing": cluster_routing,
                "variants": variants,
                "timings": timings,
            }
            col_cache.write_text(json.dumps(res_obj, indent=2) + "\n", encoding="utf-8")
            print(f"  [SAVED] {col_cache}", flush=True)
        return 0

    # Aggregate 5-collection macro & exact two-sided sign tests
    cols = list(per_collection.keys())
    arms = list(prereg["baselines"])
    macro_imc25 = {
        arm: round(float(np.mean([per_collection[c]["variants"][arm]["imc25"] for c in cols])), 4)
        for arm in arms
    }
    def _vec(arm: str) -> list[float]:
        return [float(per_collection[c]["variants"][arm]["imc25"]) for c in cols]

    sign_tests = {
        "fg_collapse_vs_sift": _sign_test_summary(_vec("V5_fold_guarded_collapse"), _vec("V0_colmap_sift")),
        "fg_collapse_vs_unpruned_ba": _sign_test_summary(_vec("V5_fold_guarded_collapse"), _vec("V1_unpruned_ba")),
        "fg_collapse_vs_clean_ba": _sign_test_summary(_vec("V5_fold_guarded_collapse"), _vec("V2_clean_ba")),
        "fg_collapse_vs_glomap_part": _sign_test_summary(_vec("V5_fold_guarded_collapse"), _vec("GLOMAP_partitioned")),
        "fg_collapse_vs_pi3_part": _sign_test_summary(_vec("V5_fold_guarded_collapse"), _vec("Pi3_partitioned")),
        "v2_clean_vs_v1_unpruned": _sign_test_summary(_vec("V2_clean_ba"), _vec("V1_unpruned_ba")),
        "v5_router_vs_v2_clean": _sign_test_summary(_vec("V5_router"), _vec("V2_clean_ba")),
        "pi3_part_vs_unpart": _sign_test_summary(_vec("Pi3_partitioned"), _vec("Pi3_unpartitioned")),
        "glomap_part_vs_clean": _sign_test_summary(_vec("GLOMAP_partitioned"), _vec("GLOMAP_clean")),
        "pi3_part_vs_da3_part": _sign_test_summary(_vec("Pi3_partitioned"), _vec("V4_partition_da3")),
    }

    total_out = sum(per_collection[c]["partition"]["gt_outliers"] for c in cols)
    total_out_rej = sum(per_collection[c]["partition"]["gt_outliers_rejected"] for c in cols)
    leak_sum = sum(per_collection[c]["dump_stats"]["same_scene_distractor_leakage"] for c in cols)
    exif_sum = sum(per_collection[c]["dump_stats"]["exif_bytes_remaining"] for c in cols)
    coll_triggers = sum(1 for c in cols if per_collection[c]["fold_guard"]["collapse_fallback_triggered"])

    gate_metrics = {
        "n_collections": len(cols),
        "same_scene_distractor_leakage": int(leak_sum),
        "exif_bytes_remaining": int(exif_sum),
        "collapse_false_triggers": int(coll_triggers),
        "fg_collapse_minus_sift": round(macro_imc25["V5_fold_guarded_collapse"] - macro_imc25["V0_colmap_sift"], 4),
        "fg_collapse_minus_unpruned_ba": round(macro_imc25["V5_fold_guarded_collapse"] - macro_imc25["V1_unpruned_ba"], 4),
        "pi3_partitioned_minus_unpartitioned": round(macro_imc25["Pi3_partitioned"] - macro_imc25["Pi3_unpartitioned"], 4),
    }
    ops = {
        "==": lambda a, b: abs(a - b) <= 1e-6,
        ">=": lambda a, b: a >= b,
        ">": lambda a, b: a > b,
        "<=": lambda a, b: a <= b,
        "<": lambda a, b: a < b,
    }
    gate_eval = []
    for rule in prereg["acceptance_gate"]:
        m, op, val = rule["metric"], rule["op"], rule["value"]
        act = gate_metrics[m]
        passed = bool(ops[op](float(act), float(val)))
        gate_eval.append({"metric": m, "op": op, "target": val, "actual": act, "passed": passed})
    all_passed = all(g["passed"] for g in gate_eval)

    payload = {
        "schema_version": "1.0",
        "experiment_id": prereg["id"],
        "preregistration_file": "experiments/E24.json",
        "preregistration_immutable_note": "experiments/E24.json was committed in git prior to creating/executing this script and is never modified post-commit.",
        "frozen_parameters": fp,
        "summary": {
            "n_collections": len(cols),
            "total_images": int(sum(per_collection[c]["dump_stats"]["total_images"] for c in cols)),
            "total_ood_outliers": int(total_out),
            "total_ood_outliers_rejected": int(total_out_rej),
            "ood_outlier_rejection_rate": round(total_out_rej / float(max(1, total_out)), 4),
            "mean_weighted_purity": round(float(np.mean([per_collection[c]["partition"]["weighted_purity"] for c in cols])), 4),
            "n_fold_flagged": int(sum(1 for c in cols if per_collection[c]["fold_guard"]["fold_detected"])),
            "n_collapse_triggered": int(coll_triggers),
            "preregistered_gate_all_passed": all_passed,
            "preregistered_verdict": "accepted" if all_passed else "rejected",
        },
        "macro_imc25": macro_imc25,
        "sign_tests": sign_tests,
        "preregistered_gate_evaluation": gate_eval,
        "per_collection": per_collection,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("\n================ E24 5-COLLECTION MACRO SUMMARY ================")
    print(json.dumps({"macro_imc25": macro_imc25, "verdict": payload["summary"]["preregistered_verdict"], "gates": gate_eval}, indent=2))
    print(f"[E24 DONE] -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
