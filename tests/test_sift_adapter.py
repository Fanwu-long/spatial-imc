"""Unit tests for the read-only COLMAP RootSIFT -> LightGlue feature adapter."""
from __future__ import annotations

import builtins
from contextlib import closing
import importlib
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest import mock

import numpy as np

from spatial_imc.features import sift_adapter as adapter


class SiftAdapterLazyImportTests(unittest.TestCase):
    def test_import_needs_no_numpy_or_native_dependencies(self):
        original = builtins.__import__

        def guarded(name, *args, **kwargs):
            if name.split(".")[0] in {"numpy", "torch", "pycolmap", "lightglue"}:
                raise AssertionError(f"forbidden eager import: {name}")
            return original(name, *args, **kwargs)

        with mock.patch("builtins.__import__", side_effect=guarded):
            importlib.reload(adapter)


class SiftAdapterArrayTests(unittest.TestCase):
    def setUp(self):
        self.k = np.array([[0, 0, 2, 0.75], [100, 80, 3, -1.25], [4, 7, 1, 0]], dtype=np.float32)
        self.d = np.zeros((3, 128), np.uint8)
        self.d[:, :2] = [[3, 4], [5, 12], [9, 12]]

    def adapt(self, k=None, d=None, size=(100, 80), **kwargs):
        return adapter.adapt_features(
            self.k if k is None else k,
            self.d if d is None else d,
            size,
            normalization=kwargs.pop("normalization", "L1_ROOT"),
            **kwargs,
        )

    def test_four_columns_preserve_order_and_no_second_root(self):
        k, d = self.k.copy(), self.d.copy()
        out = self.adapt()
        for value in out.values():
            self.assertEqual(value.dtype, np.float32)
            self.assertTrue(np.isfinite(value).all())
        np.testing.assert_array_equal(out["keypoints"], self.k[:, :2] - 0.5)
        np.testing.assert_array_equal(out["scales"], self.k[:, 2])
        np.testing.assert_array_equal(out["oris"], self.k[:, 3])
        np.testing.assert_allclose(out["descriptors"][0, :2], [0.6, 0.8])
        np.testing.assert_allclose(out["descriptors"][1, :2], [5 / 13, 12 / 13])
        np.testing.assert_array_equal(self.k, k)
        np.testing.assert_array_equal(self.d, d)
        self.assertEqual(adapter.validate_coordinates_contract(self.k, (100, 80))["outside_count"], 0)
        outside = self.k.copy()
        outside[0, 0] = -0.1
        self.assertEqual(adapter.validate_coordinates_contract(outside, (100, 80))["outside_count"], 1)
        self.assertEqual(self.adapt(outside)["keypoints"].shape, (3, 2))

    def test_affine_geometry_and_empty_exact_shapes(self):
        k = np.array([[1, 2, 0, -4, 2, 0], [8, 7, 3, 1, 4, 0]], dtype=np.float64)
        out = self.adapt(k, self.d[:2])
        np.testing.assert_allclose(out["scales"], [3, 3])
        np.testing.assert_allclose(out["oris"], [np.pi / 2, np.arctan2(4, 3)])
        for columns in (4, 6):
            empty = self.adapt(np.empty((0, columns), np.float32), np.empty((0, 128), np.uint8))
            self.assertEqual([v.shape for v in empty.values()], [(0, 2), (0,), (0,), (0, 128), (2,)])

    def test_reject_invalid_arrays_and_metadata(self):
        bad_k = [self.k[:, :2], self.k.astype(np.int32), self.k.astype(np.float16), self.k[:, :3], self.k.ravel()]
        for k in bad_k:
            with self.subTest(shape=k.shape, dtype=k.dtype), self.assertRaises(ValueError):
                self.adapt(k)
        for value in (np.nan, np.inf, -1, 0):
            k = self.k.copy()
            k[0, 2] = value
            with self.assertRaises(ValueError):
                self.adapt(k)
        for d in (self.d.astype(np.float32), self.d[:, :127], self.d[:2], np.zeros_like(self.d)):
            with self.assertRaises(ValueError):
                self.adapt(d=d)
        for size in ((0, 80), (-1, 80), (100.5, 80), (np.nan, 80), (True, True), [100], [[100, 80]]):
            with self.assertRaises(ValueError):
                self.adapt(size=size)
        with self.assertRaises(ValueError):
            self.adapt(normalization="L2")
        with self.assertRaises(TypeError):
            adapter.adapt_features(self.k, self.d, (100, 80))


class SiftAdapterDatabaseTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "input # cache"
        self.source.mkdir()
        self.db = self.source / "features # %.db"
        self.options = self.source / "colmap_options.json"
        self.options.write_text(
            json.dumps(
                dict(
                    extraction=dict(
                        max_image_size=1280,
                        sift=dict(max_num_features=8192, normalization="Normalization.L1_ROOT"),
                    )
                )
            ),
            encoding="utf-8",
        )
        self.baseline = self.source / "baseline.json"
        self.baseline.write_text(
            json.dumps(
                dict(
                    config=dict(max_image_size=1280, max_num_features=8192),
                    images=[dict(image=n) for n in ("a.png", "nested/b.png", "empty.png")],
                )
            ),
            encoding="utf-8",
        )
        self.report = self.root / "reports" / "preflight.json"
        with closing(sqlite3.connect(self.db)) as c, c:
            c.executescript(
                "CREATE TABLE cameras(camera_id,width,height); "
                "CREATE TABLE images(image_id,name,camera_id);"
                "CREATE TABLE keypoints(image_id,rows,cols,data); "
                "CREATE TABLE descriptors(image_id,rows,cols,data);"
                "CREATE TABLE matches(pair_id,rows);"
            )
            c.executemany("INSERT INTO cameras VALUES(?,?,?)", [(90, 100, 80), (91, 50, 60)])
            c.executemany(
                "INSERT INTO images VALUES(?,?,?)",
                [(7, "a.png", 90), (2, "nested/b.png", 91), (12, "empty.png", 90)],
            )
            k4 = np.array([[0, 0, 2, 0.4], [100, 80, 3, -0.7]], dtype="<f4")
            k6 = np.array([[5, 6, 0, -4, 2, 0]], dtype="<f4")
            c.executemany(
                "INSERT INTO keypoints VALUES(?,?,?,?)",
                [(7, 2, 4, k4.tobytes()), (2, 1, 6, k6.tobytes()), (12, 0, 6, b"")],
            )
            c.executemany(
                "INSERT INTO descriptors VALUES(?,?,?,?)",
                [(7, 2, 128, bytes([3, 4] + [0] * 126) * 2), (2, 1, 128, bytes([1] * 128)), (12, 0, 128, b"")],
            )
            c.execute("INSERT INTO matches VALUES(?,?)", (2 * 2147483647 + 7, 4))

    def check(self):
        before = {p: p.read_bytes() for p in (self.db, self.options, self.baseline)}
        result = adapter.check_contract(self.db, self.options, self.report, self.baseline)
        for p, data in before.items():
            self.assertEqual(p.read_bytes(), data)
        self.assertEqual(json.loads(self.report.read_text(encoding="utf-8")), result)
        self.assertTrue(result["database_unchanged"])
        return result

    def test_pass_readonly_ids_cameras_edges_and_summaries(self):
        with mock.patch("builtins.__import__", wraps=builtins.__import__) as imports:
            result = self.check()
        self.assertFalse(
            any(
                call.args[0].split(".")[0] in {"torch", "pycolmap", "lightglue"}
                for call in imports.call_args_list
            )
        )
        self.assertEqual(result["status"], "passed", result["errors"])
        self.assertEqual([i["image_id"] for i in result["images"]], [7, 2, 12])
        self.assertEqual(result["images"][1]["image_size"], [50, 60])
        self.assertEqual(result["existing_edges"], [dict(image_ids=[2, 7], saved_match_rows=4)])
        self.assertTrue(all(len(i["keypoints_blob_sha256"]) == 64 for i in result["images"]))

    def test_malformed_database_failure_partial_reports(self):
        mutations = [
            ("UPDATE keypoints SET data=? WHERE image_id=7", (b"bad",)),
            ("UPDATE descriptors SET rows=3 WHERE image_id=7", ()),
            ("UPDATE descriptors SET cols=64 WHERE image_id=7", ()),
            ("UPDATE descriptors SET data=? WHERE image_id=7", (bytes(256),)),
            ("UPDATE images SET name='../escape.png' WHERE image_id=7", ()),
            ("UPDATE images SET name='A.PNG' WHERE image_id=2", ()),
            ("UPDATE cameras SET width=0 WHERE camera_id=90", ()),
            ("DELETE FROM images", ()),
            ("UPDATE keypoints SET data=? WHERE image_id=7", (np.array([[101, 0, 1, 0], [1, 1, 1, 0]], dtype="<f4").tobytes(),)),
        ]
        original = self.db.read_bytes()
        for index, (sql, args) in enumerate(mutations):
            with self.subTest(sql=sql):
                self.db.write_bytes(original)
                self.report = self.root / "reports" / f"bad{index}.json"
                with closing(sqlite3.connect(self.db)) as c, c:
                    c.execute(sql, args)
                self.assertEqual(self.check()["status"], "failed")

    def test_report_collisions_no_overwrite_and_raw_guard(self):
        self.check()
        before = self.report.read_bytes()
        with self.assertRaises(FileExistsError):
            adapter.check_contract(self.db, self.options, self.report)
        self.assertEqual(self.report.read_bytes(), before)
        for path in (self.db, self.options, self.source / "new.json", self.root / "raw" / "new.json"):
            with self.assertRaises((ValueError, FileExistsError)):
                adapter.check_contract(self.db, self.options, path)

    def test_options_fail_closed(self):
        self.options.write_text(
            '{"extraction":{"max_image_size":1280,"sift":{"max_num_features":8192,"normalization":"L2"}}}',
            encoding="utf-8",
        )
        self.assertEqual(self.check()["status"], "failed")


if __name__ == "__main__":
    unittest.main()
