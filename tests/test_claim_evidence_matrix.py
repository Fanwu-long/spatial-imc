"""Verify every row of docs/CLAIM_EVIDENCE_MATRIX.md resolves cleanly to its JSON pointer."""
from __future__ import annotations

import json
from pathlib import Path
import unittest

REPO = Path(__file__).resolve().parents[1]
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


if __name__ == "__main__":
    unittest.main()
