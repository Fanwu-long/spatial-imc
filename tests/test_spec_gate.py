"""Unit tests for the spec-driven experiment gate validator."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from spatial_imc.governance import spec_gate

ROOT = Path(__file__).resolve().parents[1]


class SpecGateTests(unittest.TestCase):
    def test_repo_experiment_specs_pass_gate(self):
        ok, results = spec_gate.check_directory(ROOT / "experiments", ROOT)
        self.assertTrue(ok, results)
        self.assertGreaterEqual(len(results), 3)
        decisions = {r["id"]: r["decision"] for r in results}
        self.assertEqual(decisions["E01_colmap_sift_cpu"], "accepted")
        self.assertEqual(decisions["E02_sift_lightglue_naive_010"], "rejected")
        self.assertEqual(decisions["E03_sift_lightglue_gated_050"], "accepted")

    def test_missing_artifact_and_pending_completed_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spec = {
                "id": "E99_bad",
                "date": "2026-12-18",
                "status": "completed",
                "decision": "pending",
                "hypothesis": "Bad experiment missing declared artifact.",
                "single_change": "none",
                "invariants": ["seed=42"],
                "split": "mock",
                "acceptance_gate": ">0",
                "metrics": {},
                "artifacts": ["nonexistent/file.json"],
            }
            errs = spec_gate.validate_spec(spec, root)
            self.assertTrue(any("missing declared artifact" in e for e in errs))
            self.assertTrue(any("explicit decision" in e for e in errs))


if __name__ == "__main__":
    unittest.main()
