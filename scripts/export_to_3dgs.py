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


def prepare_3dgs_workspace(
    *,
    cluster_dir: Path,
    images_dir: Path | None,
    out_dir: Path,
) -> dict[str, object]:
    """Assemble a clean 3DGS / Nerfstudio training directory from a Spatial-IMC cluster."""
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
    if images_dir is not None and images_dir.is_dir():
        dst_images = out_dir / "images"
        dst_images.mkdir(parents=True, exist_ok=True)
        for name in registered_names:
            src = images_dir / name
            if src.is_file():
                shutil.copy2(src, dst_images / name)
                copied_images += 1

    if transforms_json.is_file():
        shutil.copy2(transforms_json, out_dir / "transforms.json")
    if ply_file.is_file():
        shutil.copy2(ply_file, out_dir / "points3d_init.ply")
    if sparse_txt.is_dir():
        dst_sparse = out_dir / "sparse" / "0"
        dst_sparse.mkdir(parents=True, exist_ok=True)
        for txt in sorted(sparse_txt.glob("*.txt")):
            shutil.copy2(txt, dst_sparse / txt.name)

    return {
        "out_dir": str(out_dir),
        "registered_cameras": len(registered_names),
        "copied_images": copied_images,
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
            with zipfile.ZipFile(args.bundle_zip, "r") as zf:
                zf.extractall(tmp)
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
