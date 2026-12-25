"""Prepare all E18 3DGS ablation workspaces cleanly and deterministically.

Under ``--out-root`` (default ``$SPATIAL_IMC_RUNS_ROOT/e18_ws``), creates per scene
(``fountain``, ``baalshamin``, ``church``):
  - ``A0_da3_unposed``: pose_conditioned=false DA3-BASE (process_res=504, 100k pts)
  - ``A1_ba_raw``: clean_ba/models/0 exported WITHOUT undistort (raw pinhole, sparse pts)
  - ``A2_ba_undist``: clean_ba/models/0 exported WITH --undistort (newK=K, sparse pts)
  - ``A3_ba_undist_da3pc``: A2 undistorted images + BA w2c/K fed into pose-conditioned
    DA3-BASE (process_res=504) -> 100k dense RGB ply + per-view float16 depth maps in depths/

For ``church``, applies the E17.2 folded-pose exclusion list from
``benchmarks/routing_study/church_pose_excluded.json`` (20/47 excluded -> 27 kept) and
records ``church_test_views_v2`` (10 equispaced views via ``_select_equispaced_test_views``).
"""
from __future__ import annotations
from spatial_imc.config import get_settings

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts"))


SCENES: dict[str, dict[str, str]] = {
    "fountain": {
        "dataset": "imc2023_haiper",
        "only_scene": "fountain",
        "existing_a0": str(get_settings().runs_root / "gsplat_ws" / "fountain_clean_da3"),
    },
    "baalshamin": {
        "dataset": "imc2024_dioscuri_baalshamin",
        "only_scene": "baalshamin",
        "existing_a0": str(get_settings().runs_root / "gsplat_ws" / "baalshamin_clean_da3"),
    },
    "church": {
        "dataset": "imc2023_theather_imc2024_church",
        "only_scene": "church",
        "existing_a0": str(get_settings().runs_root / "gsplat_ws" / "church_clean_da3"),
    },
}


def _write_binary_ply(path: Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    xyz = np.asarray(xyz, dtype=np.float32)
    rgb = np.clip(np.asarray(rgb, dtype=np.float32), 0, 255).astype(np.uint8)
    n = len(xyz)
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    ).encode("ascii")
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    buf = np.empty(n, dtype=dt)
    buf["x"], buf["y"], buf["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    buf["red"], buf["green"], buf["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    path.write_bytes(header + buf.tobytes())


def _filter_transforms_exclude(ws_dir: Path, exclude_names: set[str]) -> int:
    """Drop excluded camera names from ``transforms.json`` in-place; return kept count."""
    tp = ws_dir / "transforms.json"
    tr = json.loads(tp.read_text(encoding="utf-8"))
    kept = [fr for fr in tr["frames"] if Path(fr["file_path"]).name not in exclude_names]
    tr["frames"] = kept
    tr["excluded_folded_count"] = len(exclude_names)
    tp.write_text(json.dumps(tr, indent=2), encoding="utf-8")
    return len(kept)


def _export_pose_conditioned_da3(
    a2_dir: Path,
    a3_dir: Path,
    *,
    process_res: int = 504,
    max_points: int = 100_000,
    model_id: str = "depth-anything/DA3-BASE",
) -> dict[str, Any]:
    """Run pose-conditioned DA3 on ``A2`` undistorted frames -> 100k dense ply + depth maps."""
    import torch

    from spatial_imc.foundation.da3_reconstructor import _ensure_da3_importable

    _ensure_da3_importable(os.environ.get("DA3_SRC_PATH"))
    from depth_anything_3.api import DepthAnything3

    from spatial_imc.foundation.da3_reconstructor import unproject_depth_to_world_points as unproject_depth_to_points

    tr = json.loads((a2_dir / "transforms.json").read_text(encoding="utf-8"))
    frames = tr["frames"]
    if a3_dir.exists():
        shutil.rmtree(a3_dir)
    shutil.copytree(a2_dir, a3_dir)
    depth_dir = a3_dir / "depths"
    depth_dir.mkdir(parents=True, exist_ok=True)

    gl_to_cv = np.diag([1.0, -1.0, -1.0, 1.0])
    img_paths: list[str] = []
    exts: list[np.ndarray] = []
    ixts: list[np.ndarray] = []
    for fr in frames:
        ip = a3_dir / fr["file_path"]
        img_paths.append(str(ip))
        c2w_cv = np.asarray(fr["transform_matrix"], dtype=np.float64).reshape(4, 4) @ gl_to_cv
        exts.append(np.linalg.inv(c2w_cv).astype(np.float32))
        ixts.append(
            np.array(
                [
                    [float(fr["fl_x"]), 0.0, float(fr["cx"])],
                    [0.0, float(fr["fl_y"]), float(fr["cy"])],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float32,
            )
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = DepthAnything3.from_pretrained(model_id).to(device).eval()
    with torch.no_grad():
        pred = model.inference(
            img_paths,
            extrinsics=np.stack(exts, axis=0),
            intrinsics=np.stack(ixts, axis=0),
            process_res=process_res,
        )

    depths = np.asarray(pred.depth, dtype=np.float32)  # (N, Hp, Wp)
    proc_imgs = getattr(pred, "processed_images", None)
    confs = getattr(pred, "conf", None)
    p_ixts = np.asarray(pred.intrinsics, dtype=np.float32)
    p_exts = np.asarray(pred.extrinsics, dtype=np.float32)

    all_xyz: list[np.ndarray] = []
    all_rgb: list[np.ndarray] = []
    for i, fr in enumerate(frames):
        name = Path(fr["file_path"]).stem
        d = depths[i]
        # Save float16 depth map aligned to DA3 output grid
        np.save(depth_dir / f"{name}.npy", d.astype(np.float16))
        if proc_imgs is not None:
            rgb_i = np.asarray(proc_imgs[i], dtype=np.uint8)
        else:
            with Image.open(img_paths[i]) as raw_im:
                rgb_i = np.asarray(raw_im.convert("RGB").resize((d.shape[1], d.shape[0])), dtype=np.uint8)
        # Ensure pose is (4,4)
        e_i = p_exts[i]
        if e_i.shape == (3, 4):
            e4 = np.eye(4, dtype=np.float32)
            e4[:3, :] = e_i
            e_i = e4
        c_i = np.asarray(confs[i], dtype=np.float32) if confs is not None else np.ones_like(d)
        try:
            xyz_i, rgb_out, _ = unproject_depth_to_points(
                d,
                rgb_i,
                p_ixts[i],
                e_i,
                conf=c_i,
                conf_percentile=20.0,
            )
        except Exception:
            # Fallback vectorized unprojection using BA w2c
            hh, ww = d.shape[:2]
            ys, xs = np.mgrid[0:hh, 0:ww]
            k_i = p_ixts[i]
            z = d.reshape(-1)
            valid = np.isfinite(z) & (z > 1e-3)
            xc = ((xs.reshape(-1) - k_i[0, 2]) / max(k_i[0, 0], 1e-6)) * z
            yc = ((ys.reshape(-1) - k_i[1, 2]) / max(k_i[1, 1], 1e-6)) * z
            pts_c = np.stack([xc[valid], yc[valid], z[valid]], axis=1)
            c2w_i = np.linalg.inv(exts[i])
            xyz_i = (c2w_i[:3, :3] @ pts_c.T).T + c2w_i[:3, 3]
            rgb_out = rgb_i.reshape(-1, 3)[valid]
        if len(xyz_i) > 0:
            all_xyz.append(np.asarray(xyz_i, dtype=np.float32))
            all_rgb.append(np.asarray(rgb_out, dtype=np.float32))

    xyz = np.concatenate(all_xyz, axis=0)
    rgb = np.concatenate(all_rgb, axis=0)
    # Remove any non-finite outliers
    fin = np.all(np.isfinite(xyz), axis=1)
    xyz, rgb = xyz[fin], rgb[fin]
    if len(xyz) > max_points:
        rng = np.random.default_rng(42)
        idx = np.sort(rng.choice(len(xyz), size=max_points, replace=False))
        xyz, rgb = xyz[idx], rgb[idx]

    _write_binary_ply(a3_dir / "points3d_init.ply", xyz, rgb)
    tr["ply_file_path"] = "points3d_init.ply"
    tr["depth_dir"] = "depths"
    tr["pose_conditioned_da3"] = {
        "model_id": model_id,
        "process_res": process_res,
        "n_dense_points": int(len(xyz)),
        "n_depth_maps": len(frames),
    }
    (a3_dir / "transforms.json").write_text(json.dumps(tr, indent=2), encoding="utf-8")
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"n_views": len(frames), "n_points": int(len(xyz)), "depth_maps": len(frames)}


def main() -> int:
    import subprocess
    from spatial_imc.rendering.export_colmap import export_model
    from spatial_imc.rendering.gsplat_compare import _select_equispaced_test_views

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-root", type=Path, default=get_settings().runs_root / "e18_ws")
    ap.add_argument("--e09-runs-dir", type=Path, default=get_settings().resolved_e09_root())
    ap.add_argument("--raw-dir", type=Path, default=get_settings().resolved_raw_dir())
    ap.add_argument("--process-res", type=int, default=504)
    ap.add_argument("--max-points", type=int, default=100_000)
    args = ap.parse_args()

    church_excl_p = REPO / "benchmarks" / "routing_study" / "church_pose_excluded.json"
    church_excl = set(json.loads(church_excl_p.read_text(encoding="utf-8"))["excluded_images"]) if church_excl_p.is_file() else set()

    summary: dict[str, Any] = {}
    for sc, cfg in SCENES.items():
        ds = cfg["dataset"]
        img_dir = args.raw_dir / "train" / ds
        model_dir = args.e09_runs_dir / ds / "clean_ba" / "models" / "0"
        sc_root = args.out_root / sc
        sc_root.mkdir(parents=True, exist_ok=True)
        print(f"\n=== Preparing {sc} ({ds}) ===", flush=True)

        # A0: da3_unposed (reuse existing DA3-BASE 504 workspace if present)
        a0_dir = sc_root / "A0_da3_unposed"
        existing_a0 = Path(cfg["existing_a0"])
        if not (a0_dir / "transforms.json").is_file():
            if existing_a0.is_dir() and (existing_a0 / "transforms.json").is_file():
                if a0_dir.exists():
                    shutil.rmtree(a0_dir)
                shutil.copytree(existing_a0, a0_dir)
                print(f"  [A0] copied from {existing_a0}", flush=True)
            else:
                subprocess.run(
                    [
                        sys.executable,
                        str(REPO / "scripts" / "export_naive_da3_3dgs.py"),
                        "--dataset", ds,
                        "--only-scene", cfg["only_scene"],
                        "--out-dir", str(a0_dir),
                        "--max-images", "60",
                        "--process-res", str(args.process_res),
                        "--max-points", str(args.max_points),
                    ],
                    check=True,
                )
                print(f"  [A0] exported fresh DA3-unposed -> {a0_dir}", flush=True)

        # A1: BA raw (pinhole, NO undistort)
        a1_dir = sc_root / "A1_ba_raw"
        if not (a1_dir / "transforms.json").is_file():
            export_model(model_dir, img_dir, a1_dir, max_points=args.max_points, undistort=False)
            if sc == "church" and church_excl:
                kept = _filter_transforms_exclude(a1_dir, church_excl)
                print(f"  [A1] church folded exclusion applied: kept {kept}", flush=True)

        # A2: BA undistorted (newK=K)
        a2_dir = sc_root / "A2_ba_undist"
        if not (a2_dir / "transforms.json").is_file():
            export_model(model_dir, img_dir, a2_dir, max_points=args.max_points, undistort=True, alpha=0.0)
            if sc == "church" and church_excl:
                kept = _filter_transforms_exclude(a2_dir, church_excl)
                print(f"  [A2] church folded exclusion applied: kept {kept}", flush=True)

        # A3: A2 + pose-conditioned DA3 100k dense pts + monocular depth maps
        a3_dir = sc_root / "A3_ba_undist_da3pc"
        if not (a3_dir / "depths").is_dir() or not (a3_dir / "transforms.json").is_file():
            m3 = _export_pose_conditioned_da3(a2_dir, a3_dir, process_res=args.process_res, max_points=args.max_points)
            print(f"  [A3] pose-conditioned DA3 done: {m3}", flush=True)

        tr_a2 = json.loads((a2_dir / "transforms.json").read_text(encoding="utf-8"))
        a2_names = sorted(Path(fr["file_path"]).name for fr in tr_a2["frames"])
        tr_a0 = json.loads((a0_dir / "transforms.json").read_text(encoding="utf-8"))
        a0_names = sorted(Path(fr["file_path"]).name for fr in tr_a0["frames"])
        info: dict[str, Any] = {
            "n_a0_views": len(a0_names),
            "n_ba_views": len(a2_names),
            "n_shared": len(set(a0_names) & set(a2_names)),
        }
        if sc == "church":
            shared_ch = sorted(set(a2_names) & set(a0_names))
            test_v2 = _select_equispaced_test_views(shared_ch, shared_ch[0], 10)
            info["church_excluded_folded"] = len(church_excl)
            info["church_kept_views"] = len(a2_names)
            info["church_train_views_v2"] = len(a2_names) - len(test_v2)
            info["church_test_views_v2"] = test_v2
        summary[sc] = info

    (args.out_root / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== E18 WORKSPACES READY ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
