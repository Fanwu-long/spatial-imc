from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest

REPO = Path(__file__).resolve().parents[1]


def _load_trainer_module():
    spec = importlib.util.spec_from_file_location("train_3dgs_pytorch", REPO / "scripts" / "train_3dgs_pytorch.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Test3DGSRendererMathAndAutograd(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        try:
            import torch  # noqa: F401
        except ImportError as exc:
            raise unittest.SkipTest("torch unavailable") from exc
        cls.mod = _load_trainer_module()

    def test_depth_sorting_front_occludes_back(self) -> None:
        import torch

        means = torch.tensor([[0.0, 0.0, 3.0], [0.0, 0.0, 6.0]], dtype=torch.float32)
        log_scales = torch.full((2, 3), -0.6, dtype=torch.float32)
        quats = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
        logit_opac = torch.tensor([4.5, 4.5], dtype=torch.float32)  # ~0.989 opaque
        # Front = pure red, Back = pure blue
        rgb_logits = torch.tensor([[5.0, -5.0, -5.0], [-5.0, -5.0, 5.0]], dtype=torch.float32)
        bg = torch.zeros(3, dtype=torch.float32)

        img = self.mod.render_gaussians_tiled(
            means, log_scales, quats, logit_opac, rgb_logits,
            w=32, h=32, fx=60.0, fy=60.0, cx=16.0, cy=16.0,
            r_w2c=torch.eye(3), t_w2c=torch.zeros(3), bg_color=bg, tile_size=16,
        )
        center = img[16, 16]
        self.assertGreater(float(center[0].item()), 0.90)
        self.assertLess(float(center[2].item()), 0.08)

    def test_tile_boundaries_are_seamless(self) -> None:
        import torch

        torch.manual_seed(7)
        means = torch.tensor([[0.0, 0.0, 4.0], [0.15, -0.1, 4.5], [-0.2, 0.2, 5.0]], dtype=torch.float32)
        log_scales = torch.full((3, 3), -0.8, dtype=torch.float32)
        quats = torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 3, dtype=torch.float32)
        logit_opac = torch.tensor([0.5, 0.8, 0.3], dtype=torch.float32)
        rgb_logits = torch.randn(3, 3, dtype=torch.float32)
        bg = torch.tensor([0.5, 0.5, 0.5], dtype=torch.float32)

        img_t16 = self.mod.render_gaussians_tiled(
            means, log_scales, quats, logit_opac, rgb_logits,
            w=64, h=64, fx=90.0, fy=90.0, cx=32.0, cy=32.0,
            r_w2c=torch.eye(3), t_w2c=torch.zeros(3), bg_color=bg, tile_size=16,
        )
        img_t64 = self.mod.render_gaussians_tiled(
            means, log_scales, quats, logit_opac, rgb_logits,
            w=64, h=64, fx=90.0, fy=90.0, cx=32.0, cy=32.0,
            r_w2c=torch.eye(3), t_w2c=torch.zeros(3), bg_color=bg, tile_size=64,
        )
        self.assertLess(float((img_t16 - img_t64).abs().max().item()), 1e-5)

    def test_finite_difference_gradcheck_on_renderer(self) -> None:
        import torch
        import torch.nn.functional as F

        torch.manual_seed(0)
        means = torch.tensor([[0.05, -0.02, 4.0], [-0.08, 0.06, 4.8]], dtype=torch.float64, requires_grad=True)
        log_scales = torch.full((2, 3), -1.5, dtype=torch.float64, requires_grad=True)
        quats = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=torch.float64)
        logit_opac = torch.tensor([0.2, 0.4], dtype=torch.float64, requires_grad=True)
        rgb_logits = torch.tensor([[0.3, -0.2, 0.5], [-0.4, 0.6, 0.1]], dtype=torch.float64, requires_grad=True)
        bg = torch.tensor([0.5, 0.5, 0.5], dtype=torch.float64)
        gt = torch.full((16, 16, 3), 0.35, dtype=torch.float64)
        r_eye = torch.eye(3, dtype=torch.float64)
        t_zero = torch.zeros(3, dtype=torch.float64)

        def _fn(m, ls, op, rgb):
            pred = self.mod.render_gaussians_tiled(
                m, ls, quats, op, rgb,
                w=16, h=16, fx=40.0, fy=40.0, cx=8.0, cy=8.0,
                r_w2c=r_eye, t_w2c=t_zero, bg_color=bg, tile_size=8, chunk_size=1,
            )
            return F.mse_loss(pred, gt)

        self.assertTrue(torch.autograd.gradcheck(_fn, (means, log_scales, logit_opac, rgb_logits), eps=1e-6, atol=1e-4))


if __name__ == "__main__":
    unittest.main()
