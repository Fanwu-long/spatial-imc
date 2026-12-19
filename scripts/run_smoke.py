"""Zero-data synthetic end-to-end smoke check runnable on any machine or CI runner."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from spatial_imc.foundation.da3_reconstructor import unproject_depth_to_world_points_with_normals
from spatial_imc.foundation.hybrid_pipeline import fuse_submap_pointclouds_sim3
from spatial_imc.reconstruction.ply_exporter import (
    compute_da3_batch_preprocess_params,
    invert_da3_intrinsics_to_source,
    write_binary_ply,
)
from spatial_imc.web.distributed import (
    DistributedJobSpec,
    InMemoryRedisLike,
    LocalArtifactStore,
    RedisJobQueue,
    process_one_distributed_job,
)


def run_smoke() -> dict[str, object]:
    with tempfile.TemporaryDirectory(prefix="spatial_imc_smoke_") as tmp:
        root = Path(tmp)
        # 1. Mixed-aspect crop intrinsics round-trip check
        sizes = [(1200, 900), (900, 1200), (1000, 1000)]
        params = compute_da3_batch_preprocess_params(sizes, process_res=504, process_res_method="upper_bound_resize")
        for (ow, oh), p in zip(sizes, params):
            rec = {
                "image": "v.png",
                "w": p["batch_w"],
                "h": p["batch_h"],
                "fl_x": 500.0,
                "fl_y": 500.0,
                "cx": p["batch_w"] / 2.0,
                "cy": p["batch_h"] / 2.0,
            }
            inv = invert_da3_intrinsics_to_source(rec, p)
            assert (inv["w"], inv["h"]) == (ow, oh), f"Size mismatch: {inv} vs {(ow, oh)}"

        # 2. Synthetic 3-view unprojection -> true normals -> binary PLY
        depths = np.full((3, 32, 32), 2.5, dtype=np.float32)
        ixts = np.repeat(np.array([[[40.0, 0.0, 16.0], [0.0, 40.0, 16.0], [0.0, 0.0, 1.0]]], dtype=np.float32), 3, axis=0)
        exts = np.repeat(np.eye(4, dtype=np.float32)[None, :, :], 3, axis=0)
        imgs = np.full((3, 32, 32, 3), 180, dtype=np.uint8)
        pts, cols, nrms, raw_cnt = unproject_depth_to_world_points_with_normals(
            depths=depths, intrinsics=ixts, extrinsics_w2c=exts, images_rgb=imgs,
            max_points=500, normal_mode="surface", return_raw_count=True,
        )
        assert len(pts) > 0 and raw_cnt == 3 * 32 * 32
        ply_p = root / "smoke.ply"
        n_w = write_binary_ply(ply_p, pts, cols, normals=nrms)
        assert n_w == len(pts) and ply_p.stat().st_size > 100

        # 3. Distributed lease queue + artifact store round-trip
        q = RedisJobQueue(InMemoryRedisLike(), lease_seconds=60)
        store = LocalArtifactStore(root / "store")
        in_img = root / "in.png"
        Image.fromarray(imgs[0]).save(in_img)
        uri = store.upload_file(in_img, "inputs/smoke/in.png")
        q.enqueue(DistributedJobSpec(job_id="smoke1", method="routed_hybrid", min_score=0.45, images_uri=uri))
        ok = process_one_distributed_job(
            q, store, worker_id="smoke-w1",
            runner=lambda spec, cb: (cb("smoke_ok") or {"points": n_w}, {"ply": ply_p}),
        )
        assert ok and q.get_job("smoke1").status == "completed"

        # 4. Sim(3) identity cloud fusion sanity
        fused_ply = root / "fused.ply"
        n_fused = fuse_submap_pointclouds_sim3(
            [ply_p, ply_p],
            [None, (1.0, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64))],
            fused_ply,
            max_points=500,
        )
        assert n_fused > 0 and fused_ply.is_file()

        report = {
            "ok": True,
            "mixed_aspect_checked": len(sizes),
            "raw_valid_points": raw_cnt,
            "binary_ply_vertices": n_w,
            "sim3_fused_vertices": int(n_fused),
            "distributed_job_status": "completed",
        }
        print(json.dumps(report, indent=2))
        return report


if __name__ == "__main__":
    run_smoke()
