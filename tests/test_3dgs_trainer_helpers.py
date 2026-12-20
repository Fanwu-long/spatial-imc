from __future__ import annotations

import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np

try:
    import torch  # noqa: F401
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

REPO = Path(__file__).resolve().parents[1]


def _load_trainer_module():
    spec = importlib.util.spec_from_file_location("train_3dgs_pytorch", REPO / "scripts" / "train_3dgs_pytorch.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Test3DGSTrainerHelpers(unittest.TestCase):
    @unittest.skipUnless(HAVE_TORCH, "torch unavailable")
    def test_write_3dgs_ply_binary_schema(self) -> None:
        mod = _load_trainer_module()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "gaussians.ply"
            means = np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]], dtype=np.float32)
            scales = np.full((2, 3), -1.5, dtype=np.float32)
            quats = np.array([[1.0, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0]], dtype=np.float32)
            opac = np.array([0.2, -0.3], dtype=np.float32)
            rgb = np.array([[0.5, 0.5, 0.5], [1.0, 0.0, 0.5]], dtype=np.float32)
            n = mod._write_3dgs_ply(out, means, scales, quats, opac, rgb)
            self.assertEqual(n, 2)
            raw = out.read_bytes()
            header, body = raw.split(b"end_header\n", 1)
            text = header.decode("ascii")
            for prop in ("f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "rot_0", "rot_3"):
                self.assertIn(prop, text)
            # 14 float32 fields * 4 bytes * 2 vertices = 112 bytes
            self.assertEqual(len(body), 14 * 4 * 2)

    def test_ssim_simple_constant_patch_is_finite_and_bounded(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch unavailable")
        mod = _load_trainer_module()
        img1 = torch.full((32, 32, 3), 0.74, dtype=torch.float32, requires_grad=True)
        img2 = torch.full((32, 32, 3), 0.74, dtype=torch.float32)
        val = mod._ssim_simple(img1, img2)
        self.assertTrue(bool(torch.isfinite(val).item()))
        self.assertGreater(float(val.item()), 0.99)
        val.backward()
        self.assertTrue(bool(torch.isfinite(img1.grad).all().item()))

    def test_e08_artifacts_and_ledger_consistency(self) -> None:
        import json

        ledger = json.loads((REPO / "experiments" / "E08_real_3dgs_end_to_end_closure.json").read_text(encoding="utf-8"))
        self.assertIn(ledger["decision"], ("accepted", "hold"))
        self.assertEqual(ledger["metrics"]["clean_fountain_purity"], 1.0)
        self.assertGreater(
            ledger["metrics"]["clean_test_ssim"],
            ledger["metrics"]["naive_fountain3_test_ssim"],
        )
        for rel in ledger["artifacts"]:
            self.assertTrue((REPO / rel).is_file(), f"Missing E08 artifact: {rel}")


if __name__ == "__main__":
    unittest.main()
