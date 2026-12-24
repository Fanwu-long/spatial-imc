"""Unit tests for E21 (ETH3D OOD GT pose parser) and E22 (GT-free fold-guarded IMC25)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts"))


class TestE21AndE22Contracts(unittest.TestCase):
    def test_qvec_to_rotmat_orthonormal_and_proper(self) -> None:
        from scripts.run_e21_eth3d_ood_benchmark import _qvec_to_rotmat

        # Identity quaternion
        R_id = _qvec_to_rotmat(np.array([1.0, 0.0, 0.0, 0.0]))
        np.testing.assert_allclose(R_id, np.eye(3), atol=1e-12)

        # Arbitrary unit quaternion from ETH3D terrace calibration
        q = np.array([0.418534, 0.384941, 0.544284, -0.616769])
        q = q / np.linalg.norm(q)
        R = _qvec_to_rotmat(q)
        np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-10)
        self.assertAlmostEqual(float(np.linalg.det(R)), 1.0, places=10)

    def test_e21_collections_have_zero_same_scene_distractor_overlap(self) -> None:
        from scripts.run_e21_eth3d_ood_benchmark import COLLECTIONS

        self.assertGreaterEqual(len(COLLECTIONS), 3)
        for name, spec in COLLECTIONS.items():
            targets = set(spec["targets"].keys())
            distractors = set(spec["distractor_sources"])
            self.assertEqual(
                targets & distractors,
                set(),
                f"{name}: distractor sources must be strictly disjoint from target scenes",
            )

    def test_e22_json_invariants(self) -> None:
        p = REPO / "benchmarks" / "routing_study" / "e22_fold_guarded_imc25.json"
        if not p.is_file():
            self.skipTest("e22_fold_guarded_imc25.json not present")
        d = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(d["n_datasets"], 13)
        self.assertEqual(d["n_flagged_folded"], 2)
        self.assertEqual(d["n_clean_untouched"], 11)
        boot = d["paired_bootstrap"]["fold_guarded_ba_vs_v2_clean_ba"]
        self.assertEqual(boot["n_hurt"], 0)
        self.assertEqual(boot["n_improved"], 2)
        self.assertGreater(d["macros"]["V2_fold_guarded_clean_ba"], d["macros"]["V2_clean_ba"])


if __name__ == "__main__":
    unittest.main()
