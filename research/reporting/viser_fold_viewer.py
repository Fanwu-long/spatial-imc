"""Interactive 3D Fold-Comparison & SfM Viewer powered by Viser (Three.js).

Loads a COLMAP binary reconstruction (e.g., a folded ``models/0`` sub-model and an
optional repaired sub-model), renders RGB-textured camera frustums colored by state,
sparse 3D points, and provides live browser controls to toggle Folded vs. Repaired.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import time
from typing import Any

import numpy as np
from PIL import Image


def _rotmat_to_wxyz(r_mat: np.ndarray) -> tuple[float, float, float, float]:
    """Convert a 3x3 proper rotation matrix (c2w) to a unit quaternion (w, x, y, z)."""
    m = np.asarray(r_mat, dtype=np.float64)
    tr = float(m[0, 0] + m[1, 1] + m[2, 2])
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        w, x, y, z = 0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w, x, y, z = (m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w, x, y, z = (m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w, x, y, z = (m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    q /= max(float(np.linalg.norm(q)), 1e-12)
    return (float(q[0]), float(q[1]), float(q[2]), float(q[3]))


def load_colmap_scene(model_dir: Path, max_points: int = 30_000) -> dict[str, Any]:
    import pycolmap

    rec = pycolmap.Reconstruction()
    rec.read_binary(str(model_dir))

    pts_xyz, pts_rgb = [], []
    for p in rec.points3D.values():
        pts_xyz.append(np.asarray(p.xyz, dtype=np.float32))
        pts_rgb.append(np.asarray(p.color, dtype=np.uint8))
    if pts_xyz:
        xyz = np.stack(pts_xyz, axis=0)
        rgb = np.stack(pts_rgb, axis=0)
        if len(xyz) > max_points:
            rng = np.random.default_rng(42)
            idx = rng.choice(len(xyz), size=max_points, replace=False)
            xyz, rgb = xyz[idx], rgb[idx]
        center = np.median(xyz, axis=0)
        scale = max(float(np.percentile(np.linalg.norm(xyz - center, axis=1), 90)), 1e-3)
        xyz = (xyz - center) / scale
    else:
        xyz = np.zeros((0, 3), dtype=np.float32)
        rgb = np.zeros((0, 3), dtype=np.uint8)
        center = np.zeros(3, dtype=np.float32)
        scale = 1.0

    cams = []
    for im in rec.images.values():
        if not im.has_pose:
            continue
        cam = rec.cameras[im.camera_id]
        cfw = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
        r_c2w = np.asarray(cfw.rotation.matrix(), dtype=np.float64).T
        t_w2c = np.asarray(cfw.translation, dtype=np.float64)
        pos = (-r_c2w @ t_w2c - center) / scale
        fy = float(cam.focal_length_y) if hasattr(cam, "focal_length_y") else float(cam.params[0])
        fov = float(2.0 * np.arctan2(float(cam.height) * 0.5, max(fy, 1.0)))
        aspect = float(cam.width) / float(max(1, cam.height))
        cams.append({
            "name": im.name,
            "wxyz": _rotmat_to_wxyz(r_c2w),
            "position": tuple(float(v) for v in pos),
            "fov": fov,
            "aspect": aspect,
        })
    return {"xyz": xyz, "rgb": rgb, "cameras": cams}


def _load_thumb(image_dir: Path | None, name: str, max_side: int = 160) -> np.ndarray | None:
    if image_dir is None:
        return None
    p = image_dir / name
    if not p.is_file():
        return None
    with Image.open(p) as im:
        im = im.convert("RGB")
        im.thumbnail((max_side, max_side))
        return np.asarray(im, dtype=np.uint8)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folded-model", type=Path, required=True, help="COLMAP binary model dir (e.g. models/0)")
    ap.add_argument("--repaired-model", type=Path, default=None, help="Optional repaired COLMAP binary model dir")
    ap.add_argument("--image-dir", type=Path, default=None, help="Optional image dir for frustum thumbnails")
    ap.add_argument("--host", type=str, default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8088)
    ap.add_argument("--max-points", type=int, default=30_000)
    ap.add_argument("--smoke", action="store_true", help="Populate scene, verify handles, and exit immediately.")
    args = ap.parse_args(argv)

    import viser

    folded = load_colmap_scene(args.folded_model, max_points=args.max_points)
    repaired = load_colmap_scene(args.repaired_model, max_points=args.max_points) if args.repaired_model else None

    server = viser.ViserServer(host=args.host, port=args.port)
    server.scene.set_up_direction("-y")

    def _populate(prefix: str, scene: dict[str, Any], color: tuple[int, int, int], visible: bool) -> list[Any]:
        handles: list[Any] = []
        if len(scene["xyz"]) > 0:
            handles.append(
                server.scene.add_point_cloud(
                    f"/{prefix}/points",
                    points=scene["xyz"],
                    colors=scene["rgb"],
                    point_size=0.012,
                    visible=visible,
                )
            )
        for idx, cam in enumerate(scene["cameras"]):
            handles.append(
                server.scene.add_camera_frustum(
                    f"/{prefix}/cam_{idx:03d}",
                    fov=cam["fov"],
                    aspect=cam["aspect"],
                    scale=0.08,
                    color=color,
                    wxyz=cam["wxyz"],
                    position=cam["position"],
                    image=_load_thumb(args.image_dir, cam["name"]),
                    visible=visible,
                )
            )
        return handles

    h_folded = _populate("folded", folded, color=(220, 38, 38), visible=True)
    h_repaired = _populate("repaired", repaired, color=(37, 99, 235), visible=False) if repaired else []

    with server.gui.add_folder("Spatial-IMC 3D Fold Inspector"):
        mode = server.gui.add_dropdown(
            "View",
            options=("Folded (models/0)", "Repaired") if repaired else ("Folded (models/0)",),
            initial_value="Folded (models/0)",
        )
        frustum_scale = server.gui.add_slider("Frustum scale", min=0.02, max=0.25, step=0.01, initial_value=0.08)

        @mode.on_update
        def _(_event: Any) -> None:
            show_rep = mode.value == "Repaired"
            for h in h_folded:
                h.visible = not show_rep
            for h in h_repaired:
                h.visible = show_rep

        @frustum_scale.on_update
        def _(_event: Any) -> None:
            for h in h_folded + h_repaired:
                if hasattr(h, "scale"):
                    h.scale = float(frustum_scale.value)

    print(
        f"[viser] Serving {len(folded['cameras'])} folded cams"
        + (f" & {len(repaired['cameras'])} repaired cams" if repaired else "")
        + f" at http://{args.host}:{args.port}",
        flush=True,
    )
    if args.smoke:
        server.stop()
        return 0
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        server.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
