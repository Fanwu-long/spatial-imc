"""GPU smoke test for gsplat 1.5.3 3DGS ablation trainer (E19).

Creates a tiny synthetic 12-frame pinhole workspace, runs 200 iterations, and asserts:
  - PSNR is finite
  - final_gaussians > 0
  - runtime < 60 s

Skips cleanly on CPU / web-only CI environments without CUDA + gsplat.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import time
import unittest

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts"))


def _probe_gsplat_cuda() -> bool:
    try:
        import gsplat  # noqa: F401
        from gsplat.cuda import _wrapper as gsplat_wrapper
        import torch

        if not torch.cuda.is_available():
            return False
        # gsplat lazily sets `_C = None` when no CUDA toolkit / MSVC compiler is in PATH.
        return getattr(gsplat_wrapper, "_C", None) is not None
    except Exception:
        return False


HAVE_GSPLAT_CUDA = _probe_gsplat_cuda()


@unittest.skipUnless(HAVE_GSPLAT_CUDA, "CUDA + compiled gsplat _C extension unavailable")
class Test3DGSSmoke(unittest.TestCase):
    def test_synthetic_12_frame_200_iters_smoke(self) -> None:
        from PIL import Image

        from export_colmap_to_3dgs import _write_binary_ply
        from run_e17_gsplat_ablation import _train_single_run
        from train_gsplat_compare import _patch_win_msvc_jit

        _patch_win_msvc_jit()
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            img_dir = ws / "images"
            img_dir.mkdir(parents=True, exist_ok=True)
            w, h = 160, 120
            rng = np.random.default_rng(11)
            pts = rng.uniform([-0.8, -0.6, 2.5], [0.8, 0.6, 4.0], size=(400, 3)).astype(np.float32)
            cols = np.full((400, 3), 180.0, dtype=np.float32)
            _write_binary_ply(ws / "points3d_init.ply", pts, cols)

            gl_to_cv = np.diag([1.0, -1.0, -1.0, 1.0])
            frames = []
            for i in range(12):
                nm = f"v_{i:02d}.png"
                arr = np.full((h, w, 3), 120 + (i * 5) % 80, dtype=np.uint8)
                Image.fromarray(arr).save(img_dir / nm)
                w2c = np.eye(4, dtype=np.float64)
                w2c[0, 3] = (i - 5.5) * 0.05
                c2w_gl = np.linalg.inv(w2c) @ gl_to_cv
                frames.append(
                    {
                        "file_path": f"images/{nm}",
                        "w": w,
                        "h": h,
                        "fl_x": 140.0,
                        "fl_y": 140.0,
                        "cx": w * 0.5,
                        "cy": h * 0.5,
                        "k1": 0.0,
                        "k2": 0.0,
                        "p1": 0.0,
                        "p2": 0.0,
                        "camera_model": "PINHOLE",
                        "undistorted": True,
                        "transform_matrix": c2w_gl.tolist(),
                    }
                )
            (ws / "transforms.json").write_text(
                json.dumps({"camera_model": "PINHOLE", "ply_file_path": "points3d_init.ply", "frames": frames}),
                encoding="utf-8",
            )

            t0 = time.perf_counter()
            res = _train_single_run(
                ws,
                arm="A0",
                test_names={"v_00.png", "v_11.png"},
                seed=42,
                iters=200,
                sh_degree=2,
                max_side=160,
                lpips_fn=None,
            )
            dt = time.perf_counter() - t0
            self.assertTrue(math.isfinite(res["test_psnr_db"]), f"Non-finite PSNR: {res}")
            self.assertGreater(res["final_gaussians"], 0)
            self.assertLess(dt, 60.0, f"Smoke test exceeded 60 s: {dt:.2f} s")


if __name__ == "__main__":
    unittest.main()
