"""Verify every row of docs/CLAIM_EVIDENCE_MATRIX.md resolves cleanly to its JSON pointer."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
MATRIX = REPO / "docs" / "CLAIM_EVIDENCE_MATRIX.md"


def _resolve_pointer(doc: object, pointer: str) -> object:
    if not pointer.startswith("/"):
        raise ValueError(f"Invalid JSON pointer: {pointer!r}")
    cur = doc
    for raw in pointer[1:].split("/"):
        tok = raw.replace("~1", "/").replace("~0", "~")
        if isinstance(cur, list):
            cur = cur[int(tok)]
        elif isinstance(cur, dict):
            cur = cur[tok]
        else:
            raise TypeError(f"Cannot descend into {type(cur).__name__} at {pointer!r}")
    return cur


class TestClaimEvidenceMatrix(unittest.TestCase):
    def test_all_matrix_pointers_resolve_and_match_values(self) -> None:
        self.assertTrue(MATRIX.is_file(), f"Missing {MATRIX}")
        rows = []
        for line in MATRIX.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s.startswith("|") or s.startswith("| Claim |") or s.startswith("|---"):
                continue
            cols = [c.strip() for c in s.strip("|").split("|")]
            self.assertEqual(len(cols), 7, f"Expected 7 columns in row: {s}")
            rows.append(cols)

        self.assertGreaterEqual(len(rows), 20, "Matrix should cover all major headline claims")
        cache: dict[str, object] = {}
        for claim, jfile_cell, ptr_cell, val_cell, _ci, _script, _lodo in rows:
            jrel = jfile_cell.strip("`")
            ptr = ptr_cell.strip("`")
            expected_s = val_cell.strip("`")
            if jrel not in cache:
                jp = REPO / jrel
                self.assertTrue(jp.is_file(), f"Missing JSON artifact {jrel} for claim: {claim}")
                cache[jrel] = json.loads(jp.read_text(encoding="utf-8"))
            actual = _resolve_pointer(cache[jrel], ptr)
            expected_val = float(expected_s)
            self.assertAlmostEqual(
                float(actual),
                expected_val,
                places=4,
                msg=f"Mismatch for '{claim}' ({jrel}#{ptr}): json={actual} vs table={expected_s}",
            )

    def test_audit_claims_passes_on_live_repo(self) -> None:
        from scripts.audit_claims import check_claims

        errs = check_claims(REPO)
        self.assertEqual(errs, [], "audit_claims failed:\n" + "\n".join(errs))

    def test_audit_claims_catches_stale_regressions(self) -> None:
        from scripts.audit_claims import check_claims

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rel in (
                "benchmarks/routing_study/e09_routing_study.json",
                "benchmarks/routing_study/e10_external_baselines.json",
                "benchmarks/routing_study/e12_joint_candidate.json",
                "benchmarks/routing_study/e13_three_backend_and_wins.json",
                "benchmarks/routing_study/e14_external_validity.json",
                "benchmarks/routing_study/e15_cluster_merge.json",
                "benchmarks/routing_study/e08b_gsplat_showcase.json",
                "benchmarks/routing_study/e23_collapse_and_fold_guard.json",
                "benchmarks/routing_study/e24_external_validation.json",
                "README.md",
                "README_zh.md",
                "docs/RESULTS.md",
                "REPRODUCIBILITY.md",
                "CHANGELOG.md",
                "pyproject.toml",
                ".zenodo.json",
                "docs/index.html",
                "docs/report/spatial_imc_report.tex",
                "docs/report/tables/macros.tex",
                "docs/report/sections/limitations.tex",
                "docs/report/sections/conclusion.tex",
                "docs/report/sections/results_discussion.tex",
            ):
                src = REPO / rel
                if src.is_file():
                    dst = root / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
            (root / "experiments").mkdir(parents=True, exist_ok=True)
            for sp in (REPO / "experiments").glob("*.json"):
                shutil.copy2(sp, root / "experiments" / sp.name)
            (root / "tests").mkdir(parents=True, exist_ok=True)
            for tp in (REPO / "tests").glob("test_*.py"):
                shutil.copy2(tp, root / "tests" / tp.name)

            # Inject each stale regression and assert audit_claims catches it
            readme = root / "README.md"
            orig = readme.read_text(encoding="utf-8")
            for needle in ("14/14", "12/12", "v3.9.4", "93 test functions", "83 tests"):
                readme.write_text(orig + f"\nRegression marker: {needle}\n", encoding="utf-8")
                errs = check_claims(root)
                self.assertTrue(
                    any(needle in e for e in errs),
                    f"Expected audit_claims to flag {needle!r}, got: {errs}",
                )
            readme.write_text(orig, encoding="utf-8")


if __name__ == "__main__":
    unittest.main()
