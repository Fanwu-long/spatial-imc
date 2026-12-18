"""Unit tests for read-only match-graph topology diagnostics."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from spatial_imc.diagnostics import match_graph as diag


def fixture():
    names = ["a.png", "b.png", "c.png", "d.png", "e.png"]
    raw = [
        (["b.png", "a.png"], 20),
        (["b.png", "c.png"], 30),
        (["c.png", "a.png"], 25),
        (["d.png", "c.png"], 20),
    ]
    geometry = [
        (["a.png", "b.png"], 15, 3),
        (["c.png", "b.png"], 20, 3),
        (["a.png", "c.png"], 25, 3),
        (["c.png", "d.png"], 15, 6),
    ]
    return {
        "status": "saved",
        "config": {"dataset": "synthetic"},
        "images": [{"image": n} for n in names],
        "database": {
            "image_count": 5,
            "keypoints_total": 500,
            "sift_keypoints": [{"image": n, "count": 100} for n in names],
            "matches": [{"images": p, "count": n} for p, n in raw],
            "raw_match_count": sum(n for _, n in raw),
            "match_pair_count": len(raw),
            "two_view_geometries": [{"images": p, "inliers": n, "config": c} for p, n, c in geometry],
            "verified_pair_count": 4,
            "verified_inlier_count": 75,
        },
    }


class MatchGraphDiagnosticsTests(unittest.TestCase):
    def test_graph_triangle_tail_and_isolate(self):
        a = diag.analyze_report(fixture())
        g = a["saved_nonempty_config_positive_graph"]
        self.assertEqual(g["component_sizes"], [4, 1])
        self.assertEqual(g["isolated_images"], ["e.png"])
        self.assertEqual(g["bridges"], [["c.png", "d.png"]])
        self.assertEqual(g["articulation_images"], ["c.png"])
        self.assertEqual(g["degree"]["c.png"], 3)
        self.assertEqual(g["incident_count_weight"]["c.png"], 60)
        self.assertEqual(a["saved_geometry_counts"]["positive_pair_configs"], {"3": 3, "6": 1})
        self.assertEqual(a["geometry_config_labels"]["6"], "PLANAR_OR_PANORAMIC")
        self.assertEqual(a["geometry_config_labels"]["7"], "WATERMARK")

    def test_pair_order_join_and_no_input_change(self):
        r = fixture()
        before = copy.deepcopy(r)
        a = diag.analyze_report(r)
        pair = next(p for p in a["nonempty_geometry_pairs"] if p["images"] == ["a.png", "b.png"])
        self.assertEqual(pair["geometry_to_raw_count_ratio"], 0.75)
        self.assertEqual(r, before)
        other = copy.deepcopy(r)
        for key in ("matches", "two_view_geometries"):
            other["database"][key].reverse()
            for item in other["database"][key]:
                item["images"].reverse()
        self.assertEqual(a, diag.analyze_report(other))

    def test_fixed_descriptive_bins_and_empty_geometry(self):
        a = diag.analyze_report(fixture())
        self.assertEqual(set(a["fixed_descriptive_inlier_bins"]), {"15", "30", "100"})
        self.assertEqual(a["fixed_descriptive_inlier_bins"]["100"]["graph"]["component_sizes"], [1] * 5)

        r = fixture()
        d = r["database"]
        d["two_view_geometries"] = []
        d["verified_pair_count"] = 0
        d["verified_inlier_count"] = 0
        a2 = diag.analyze_report(r)
        g2 = a2["saved_nonempty_config_positive_graph"]
        self.assertEqual(g2["edges"], 0)
        self.assertEqual(g2["component_sizes"], [1] * 5)
        self.assertEqual(g2["bridges"], [])

    def test_unknown_and_zero_geometry_configs_and_anomalies(self):
        r = fixture()
        d = r["database"]
        d["two_view_geometries"][0]["config"] = 99
        a = diag.analyze_report(r)
        self.assertEqual(a["nonempty_geometry_pairs"][0]["config_label"], "UNKNOWN_VERSION_VALUE")
        d["two_view_geometries"][0]["config"] = 0
        d["verified_pair_count"] -= 1
        a = diag.analyze_report(r)
        self.assertEqual(a["saved_nonempty_config_positive_graph"]["edges"], 3)
        self.assertEqual(a["count_relationship_anomalies"][0]["reason"], "nonempty_undefined_geometry")

    def test_invalid_inputs_refused(self):
        for names in (["a.png", "a.png"], ["a.png", "unknown.png"]):
            r = fixture()
            r["database"]["matches"][0]["images"] = names
            with self.assertRaises(ValueError):
                diag.analyze_report(r)
        r = fixture()
        r["database"]["matches"].append({"images": ["a.png", "b.png"], "count": 1})
        with self.assertRaisesRegex(ValueError, "duplicate"):
            diag.analyze_report(r)
        for value in (True, -1, 1.5, "1"):
            r = fixture()
            r["database"]["matches"][0]["count"] = value
            with self.assertRaises(ValueError):
                diag.analyze_report(r)
        for name in ("../a.png", "/a.png", "a\\b.png", " "):
            r = fixture()
            r["database"]["sift_keypoints"][0]["image"] = name
            with self.assertRaises(ValueError):
                diag.analyze_report(r)

    def test_long_chain_iterative_tarjan_no_recursion(self):
        n = 1500
        names = [f"{i:04d}.png" for i in range(n)]
        pairs = {(names[i], names[i + 1]): 1 for i in range(n - 1)}
        g = diag.graph_summary(names, pairs)
        self.assertEqual(g["component_sizes"], [n])
        self.assertEqual(len(g["bridges"]), n - 1)
        self.assertEqual(len(g["articulation_images"]), n - 2)

    def test_file_io_new_only_hashes_unchanged_no_native_or_database(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            source = base / "inputs/source.json"
            source.parent.mkdir()
            source.write_text(json.dumps(fixture()), encoding="utf-8")
            output = base / "outputs/report.json"
            original = source.read_bytes()
            real_import = __import__

            def guard(name, *args, **kw):
                if name.split(".")[0] in {"torch", "numpy", "pycolmap", "sqlite3", "lightglue"}:
                    raise AssertionError("Native/database dependency prohibited")
                return real_import(name, *args, **kw)

            with mock.patch("builtins.__import__", side_effect=guard):
                result = diag.analyze_files([source], output)
            self.assertTrue(result["all_source_reports_unchanged"])
            self.assertEqual(source.read_bytes(), original)
            with self.assertRaises(FileExistsError):
                diag.analyze_files([source], output)
            with self.assertRaises(ValueError):
                diag.analyze_files([source], source.parent / "new.json")
            with self.assertRaises(ValueError):
                diag.analyze_files([source], base / "raw/new.json")


if __name__ == "__main__":
    unittest.main()
