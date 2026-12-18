"""Unit tests for LightGlue strict checkpoint migration and SIFT+LightGlue pair matching."""
from __future__ import annotations

import socket
from types import SimpleNamespace
import unittest

import numpy as np

from spatial_imc.matching.lightglue_loader import (
    BUFFER,
    BUFFER_HEX,
    Rejected,
    derived_buffer,
    offline,
    remap_legacy_state_dict,
    tensor_bytes,
    validate_and_migrate,
)
from spatial_imc.matching.lightglue_matcher import (
    extract_reciprocal_matches,
    match_sift_pair,
    to_lightglue_tensors,
)

try:
    import torch
except ImportError:
    torch = None


class _FakeModel:
    def __init__(self, m0, m1, s0, stop=6):
        self.m0 = m0
        self.m1 = m1
        self.s0 = s0
        self.stop = stop
        self.calls = 0
        self.last_payload = None

    def __call__(self, payload):
        self.calls += 1
        self.last_payload = payload
        return {
            "matches0": self.m0,
            "matches1": self.m1,
            "matching_scores0": self.s0,
            "stop": self.stop,
        }


def _sample_sift(n: int, seed: int):
    rng = np.random.default_rng(seed)
    kpts = np.zeros((n, 6), dtype=np.float32)
    if n:
        kpts[:, 0] = rng.uniform(0.0, 640.0, size=n)
        kpts[:, 1] = rng.uniform(0.0, 480.0, size=n)
        kpts[:, 2] = rng.uniform(0.5, 3.0, size=n)
        kpts[:, 5] = rng.uniform(0.5, 3.0, size=n)
    desc = rng.integers(1, 255, size=(n, 128), dtype=np.uint8)
    return kpts, desc


class LightGlueLoaderPureTests(unittest.TestCase):
    def test_remap_legacy_keys_and_collision_rejection(self):
        legacy = {
            "self_attn.0.Wqkv.weight": "w0",
            "cross_attn.1.out_proj.bias": "b1",
            "input_proj.weight": "p",
        }
        mapped = remap_legacy_state_dict(legacy, n_layers=9)
        self.assertIn("transformers.0.self_attn.Wqkv.weight", mapped)
        self.assertIn("transformers.1.cross_attn.out_proj.bias", mapped)
        self.assertEqual(mapped["input_proj.weight"], "p")

        colliding = {
            "self_attn.0.w": 1,
            "transformers.0.self_attn.w": 2,
        }
        with self.assertRaises(Rejected):
            remap_legacy_state_dict(colliding, n_layers=9)

    def test_offline_guard_blocks_sockets(self):
        with offline():
            with self.assertRaises(Rejected):
                socket.create_connection(("example.com", 443))


@unittest.skipIf(torch is None, "torch not installed")
class SiftLightGlueMatcherAndMigrationTests(unittest.TestCase):
    def test_derived_confidence_buffer_matches_reference_bytes(self):
        buf = derived_buffer(np, torch, n_layers=9)
        self.assertEqual(tuple(buf.shape), (9,))
        self.assertEqual(buf.dtype, torch.float32)
        self.assertEqual(tensor_bytes(buf, torch).hex(), BUFFER_HEX)

    def test_validate_and_migrate_injects_missing_derived_buffer_only(self):
        class _ToyLightGlue(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conf = SimpleNamespace(n_layers=9)
                self.transformers = torch.nn.ModuleList(
                    [torch.nn.ModuleDict({"self_attn": torch.nn.Linear(4, 4)})]
                )
                self.register_buffer(BUFFER, derived_buffer(np, torch, n_layers=9))

        model = _ToyLightGlue()
        legacy_state = {
            "self_attn.0.weight": torch.ones((4, 4), dtype=torch.float32),
            "self_attn.0.bias": torch.zeros((4,), dtype=torch.float32),
        }
        migrated, report = validate_and_migrate(model, legacy_state, torch, np)
        self.assertEqual(report["missing_before"], [BUFFER])
        self.assertEqual(report["migrated_names"], [BUFFER])
        self.assertEqual(report["remapped_key_count"], 2)
        self.assertIn(BUFFER, migrated)

        # Missing a learned parameter must fail closed.
        with self.assertRaises(Rejected):
            validate_and_migrate(model, {"self_attn.0.weight": legacy_state["self_attn.0.weight"]}, torch, np)

    def test_empty_keypoints_short_circuits_without_model_call(self):
        k0, d0 = _sample_sift(0, 1)
        k1, d1 = _sample_sift(5, 2)
        model = _FakeModel(None, None, None)
        res = match_sift_pair(model, k0, d0, (640, 480), k1, d1, (640, 480), torch)
        self.assertEqual(model.calls, 0)
        self.assertEqual(res.matches.shape, (0, 2))
        self.assertEqual(res.matches.dtype, np.uint32)
        self.assertEqual(res.scores.shape, (0,))
        self.assertIsNone(res.stop_layer)

    def test_reciprocal_match_and_threshold_filtering(self):
        k0, d0 = _sample_sift(4, 10)
        k1, d1 = _sample_sift(3, 20)
        m0 = torch.tensor([[2, -1, 0, -1]], dtype=torch.int64)
        m1 = torch.tensor([[2, -1, 0]], dtype=torch.int64)
        s0 = torch.tensor([[0.91, 0.0, 0.35, 0.0]], dtype=torch.float32)
        model = _FakeModel(m0, m1, s0, stop=7)

        res_all = match_sift_pair(model, k0, d0, (640, 480), k1, d1, (640, 480), torch, min_score=0.0)
        self.assertEqual(model.calls, 1)
        self.assertEqual(res_all.stop_layer, 7)
        np.testing.assert_array_equal(res_all.matches, np.array([[0, 2], [2, 0]], dtype=np.uint32))
        np.testing.assert_allclose(res_all.scores, np.array([0.91, 0.35], dtype=np.float32), atol=1e-6)

        res_hi = match_sift_pair(model, k0, d0, (640, 480), k1, d1, (640, 480), torch, min_score=0.5)
        np.testing.assert_array_equal(res_hi.matches, np.array([[0, 2]], dtype=np.uint32))
        np.testing.assert_allclose(res_hi.scores, np.array([0.91], dtype=np.float32), atol=1e-6)

    def test_nonreciprocal_output_rejected(self):
        out = {
            "matches0": np.array([[1, -1]], dtype=np.int64),
            "matches1": np.array([[-1, -1]], dtype=np.int64),
            "matching_scores0": np.array([[0.8, 0.0]], dtype=np.float32),
        }
        with self.assertRaisesRegex(ValueError, "nonreciprocal"):
            extract_reciprocal_matches(out, 2, 2)

    def test_to_lightglue_tensors_batched_shapes(self):
        k0, d0 = _sample_sift(6, 30)
        t = to_lightglue_tensors(k0, d0, (640, 480), torch)
        self.assertEqual(tuple(t["keypoints"].shape), (1, 6, 2))
        self.assertEqual(tuple(t["descriptors"].shape), (1, 6, 128))
        self.assertEqual(tuple(t["image_size"].shape), (1, 2))


if __name__ == "__main__":
    unittest.main()
