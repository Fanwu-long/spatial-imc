"""Export an unpartitioned mixed IMC collection through naive DA3 -> 3DGS workspace."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import sys

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from spatial_imc.foundation.da3_reconstructor import DA3Config, reconstruct_cluster_da3  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--only-scene", default=None, help="Export only images belonging to this GT scene (for clean cluster ablation).")
    ap.add_argument("--max-images", type=int, default=76)
    ap.add_argument("--must-include-scene", default=None)
    ap.add_argument("--process-res", type=int, default=378)
    ap.add_argument("--max-points", type=int, default=100_000)
    args = ap.parse_args()

    data_root = Path(os.environ.get("IMC_DATA_ROOT", str(REPO / "data")))
    img_dir = data_root / "raw" / "train" / args.dataset
    gt = pd.read_csv(data_root / "raw" / "train_labels.csv")
    df = gt[gt["dataset"] == args.dataset]

    all_paths = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    if args.only_scene:
        allowed = set(df[df["scene"] == args.only_scene]["image"])
        all_paths = [p for p in all_paths if p.name in allowed]
    if len(all_paths) > args.max_images:
        by_name = {p.name: p for p in all_paths}
        keep: list[Path] = []
        if args.must_include_scene:
            tgt = [n for n in df[df["scene"] == args.must_include_scene]["image"] if n in by_name]
            keep.extend(by_name[n] for n in tgt[: args.max_images // 2])
        rest = [p for p in all_paths if p not in set(keep)]
        step = max(1, len(rest) // max(1, args.max_images - len(keep)))
        keep.extend(rest[::step][: args.max_images - len(keep)])
        paths = sorted(set(keep))
    else:
        paths = all_paths

    tmp_da3 = args.out_dir.parent / f"_tmp_da3_{args.dataset}"
    if tmp_da3.exists():
        shutil.rmtree(tmp_da3)
    if args.out_dir.exists():
        shutil.rmtree(args.out_dir)

    cfg = DA3Config(
        model_id="depth-anything/DA3-BASE",
        process_res=args.process_res,
        conf_thresh_percentile=20.0,
        max_points=args.max_points,
        web_max_points=4_000,
        binary_ply=True,
        sampling_method="random",
        normal_mode="view_ray",
        rescale_intrinsics_to_source=True,
        export_3dgs=True,
        da3_src_path=os.environ.get("DA3_SRC_PATH") or None,
    )
    res = reconstruct_cluster_da3(paths, tmp_da3, cfg=cfg, device="cuda")
    found = list(tmp_da3.rglob("transforms.json"))
    if not found:
        raise RuntimeError(f"DA3 did not write transforms.json under {tmp_da3}")
    src_ws = found[0].parent
    shutil.move(str(src_ws), str(args.out_dir))
    shutil.rmtree(tmp_da3, ignore_errors=True)
    # Ensure every frame's image is resolvable inside args.out_dir/images/
    img_out = args.out_dir / "images"
    img_out.mkdir(exist_ok=True)
    by_name = {p.name: p for p in paths}
    for p in by_name.values():
        dst = img_out / p.name
        if not dst.is_file():
            shutil.copy2(p, dst)
    print(f"Exported naive DA3 3DGS workspace for {args.dataset}: {len(res.poses_w2c)} views -> {args.out_dir}")


if __name__ == "__main__":
    main()
