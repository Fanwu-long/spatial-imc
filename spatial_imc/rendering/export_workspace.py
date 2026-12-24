"""Turnkey 3D Gaussian Splatting (3DGS) / Nerfstudio workspace builder from Spatial-IMC outputs.

Takes a reconstructed Spatial-IMC cluster directory (or ``reconstruction_bundle.zip``)
plus the source photo folder and produces a clean, outlier-free 3DGS workspace:

    <out_dir>/
      images/                  # Only clean registered views for this scene cluster
      sparse/0/                # COLMAP text model (cameras.txt, images.txt, points3D.txt)
      transforms.json          # Nerfstudio / gsplat / Blender OpenGL c2w poses
      points3d_init.ply        # Dense Binary .PLY (+normals) initialization cloud
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile


def _safe_extract_zip(zip_path: Path, dst_dir: Path) -> None:
    """Extract ZIP entries safely, rejecting path traversal (Zip-Slip) members."""
    root = dst_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            target = (root / info.filename).resolve()
            if not str(target).startswith(str(root) + "/") and not str(target).startswith(str(root) + "\\") and target != root:
                raise ValueError(f"Unsafe ZIP member path rejected: {info.filename}")
        zf.extractall(root)


def _rescale_frame_to_image_size(frame: dict[str, object], target_w: int, target_h: int) -> bool:
    """Rescale Nerfstudio frame intrinsics in-place if they differ from the image dimensions."""
    fw = frame.get("w")
    fh = frame.get("h")
    if fw is None or fh is None:
        return False
    src_w = float(fw)
    src_h = float(fh)
    if src_w <= 0 or src_h <= 0:
        return False
    if int(round(src_w)) == int(target_w) and int(round(src_h)) == int(target_h):
        return False
    sx = float(target_w) / src_w
    sy = float(target_h) / src_h
    frame["w"] = int(target_w)
    frame["h"] = int(target_h)
    for k, s in (("fl_x", sx), ("cx", sx), ("fl_y", sy), ("cy", sy)):
        if frame.get(k) is not None:
            frame[k] = round(float(frame[k]) * s, 4)
    return True


def _rescale_colmap_cameras_txt(cameras_txt: Path, sizes_by_idx: dict[int, tuple[int, int]]) -> int:
    """Rescale COLMAP PINHOLE/OPENCV lines in ``cameras.txt`` to match actual copied image sizes."""
    if not cameras_txt.is_file() or not sizes_by_idx:
        return 0
    lines = cameras_txt.read_text(encoding="utf-8").splitlines()
    out_lines: list[str] = []
    rescaled = 0
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            out_lines.append(line)
            continue
        parts = stripped.split()
        if len(parts) >= 8 and parts[0].isdigit():
            cid = int(parts[0])
            if cid in sizes_by_idx:
                tw, th = sizes_by_idx[cid]
                sw, sh = int(parts[2]), int(parts[3])
                if sw > 0 and sh > 0 and (sw != tw or sh != th):
                    sx, sy = float(tw) / float(sw), float(th) / float(sh)
                    model = parts[1]
                    if model in ("PINHOLE", "OPENCV", "OPENCV_FISHEYE") and len(parts) >= 8:
                        fx, fy, cx, cy = float(parts[4]) * sx, float(parts[5]) * sy, float(parts[6]) * sx, float(parts[7]) * sy
                        rest = " ".join(parts[8:])
                        tail = f" {rest}" if rest else ""
                        out_lines.append(f"{cid} {model} {tw} {th} {fx:.6f} {fy:.6f} {cx:.6f} {cy:.6f}{tail}")
                        rescaled += 1
                        continue
        out_lines.append(line)
    if rescaled > 0:
        cameras_txt.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return rescaled


def prepare_3dgs_workspace(
    *,
    cluster_dir: Path,
    images_dir: Path | None,
    out_dir: Path,
) -> dict[str, object]:
    """Assemble a clean, resolution-consistent 3DGS / Nerfstudio training directory."""
    from PIL import Image

    out_dir.mkdir(parents=True, exist_ok=True)
    cameras_json = cluster_dir / "cameras.json"
    transforms_json = cluster_dir / "transforms.json"
    ply_file = cluster_dir / "model.ply"
    sparse_txt = cluster_dir / "sparse_txt"

    if not cameras_json.is_file():
        raise FileNotFoundError(f"cameras.json not found in {cluster_dir}")

    meta = json.loads(cameras_json.read_text(encoding="utf-8"))
    cam_records = meta.get("cameras", [])
    registered_names = [str(c["image"]) for c in cam_records if c.get("image")]

    copied_images = 0
    actual_sizes: dict[str, tuple[int, int]] = {}
    sizes_by_idx: dict[int, tuple[int, int]] = {}
    if images_dir is not None and images_dir.is_dir():
        dst_images = out_dir / "images"
        dst_images.mkdir(parents=True, exist_ok=True)
        for idx, name in enumerate(registered_names, start=1):
            src = images_dir / name
            if src.is_file():
                shutil.copy2(src, dst_images / name)
                copied_images += 1
                try:
                    with Image.open(src) as im:
                        actual_sizes[name] = im.size
                        sizes_by_idx[idx] = im.size
                except Exception:
                    pass

    rescaled_frames = 0
    if transforms_json.is_file():
        payload = json.loads(transforms_json.read_text(encoding="utf-8"))
        for frame in payload.get("frames", []):
            fp = str(frame.get("file_path", ""))
            img_name = Path(fp).name
            if img_name in actual_sizes:
                tw, th = actual_sizes[img_name]
                if _rescale_frame_to_image_size(frame, tw, th):
                    rescaled_frames += 1
        (out_dir / "transforms.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if ply_file.is_file():
        shutil.copy2(ply_file, out_dir / "points3d_init.ply")

    rescaled_colmap = 0
    if sparse_txt.is_dir():
        dst_sparse = out_dir / "sparse" / "0"
        dst_sparse.mkdir(parents=True, exist_ok=True)
        for txt in sorted(sparse_txt.glob("*.txt")):
            shutil.copy2(txt, dst_sparse / txt.name)
        rescaled_colmap = _rescale_colmap_cameras_txt(dst_sparse / "cameras.txt", sizes_by_idx)

    return {
        "out_dir": str(out_dir),
        "registered_cameras": len(registered_names),
        "copied_images": copied_images,
        "intrinsics_rescaled_frames": rescaled_frames,
        "intrinsics_rescaled_colmap": rescaled_colmap,
        "has_transforms": (out_dir / "transforms.json").is_file(),
        "has_dense_ply": (out_dir / "points3d_init.ply").is_file(),
        "has_colmap_sparse": (out_dir / "sparse" / "0" / "cameras.txt").is_file(),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Prepare a ready-to-train 3DGS / Nerfstudio dataset from Spatial-IMC outputs."
    )
    src_group = ap.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--cluster-dir", type=Path, help="Path to Spatial-IMC cluster directory (e.g. out_3d/clusters/cluster_0)")
    src_group.add_argument("--bundle-zip", type=Path, help="Path to downloaded Spatial-IMC bundle.zip")
    ap.add_argument("--cluster-name", default="cluster_0", help="Cluster name inside bundle.zip (default: cluster_0)")
    ap.add_argument("--images-dir", type=Path, default=None, help="Source photo folder to copy clean registered views from")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output 3DGS / Nerfstudio dataset directory")
    args = ap.parse_args(argv)

    if args.bundle_zip is not None:
        with tempfile.TemporaryDirectory(prefix="spatial_imc_3dgs_") as tmp:
            _safe_extract_zip(args.bundle_zip, Path(tmp))
            cdir = Path(tmp) / args.cluster_name
            if not cdir.is_dir():
                print(f"Cluster '{args.cluster_name}' not found inside {args.bundle_zip}", file=sys.stderr)
                return 2
            summary = prepare_3dgs_workspace(
                cluster_dir=cdir,
                images_dir=args.images_dir,
                out_dir=args.out_dir,
            )
    else:
        summary = prepare_3dgs_workspace(
            cluster_dir=args.cluster_dir,
            images_dir=args.images_dir,
            out_dir=args.out_dir,
        )

    print(json.dumps(summary, indent=2))
    print("\nReady for downstream 3DGS / Nerfstudio training:")
    print(f"  ns-train splatfacto --data {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
