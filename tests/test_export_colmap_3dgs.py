"""Unit tests for scripts/export_colmap_to_3dgs.py (E17.1 k1 export & undistortion)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts"))

try:
    import cv2  # noqa: F401
    import pycolmap  # noqa: F401

    HAVE_DEPS = True
except Exception:
    HAVE_DEPS = False


@unittest.skipUnless(HAVE_DEPS, "pycolmap or cv2 unavailable")
class TestExportColmapTo3dgs(unittest.TestCase):
    def _make_synthetic_model(self, root: Path, k1: float) -> tuple[Path, Path]:
        import cv2
        import pycolmap

        model_dir = root / "model"
        img_dir = root / "images"
        model_dir.mkdir(parents=True, exist_ok=True)
        img_dir.mkdir(parents=True, exist_ok=True)

        w, h, f, cx, cy = 320, 240, 280.0, 160.0, 120.0
        rec = pycolmap.Reconstruction()
        cam = pycolmap.Camera(
            camera_id=1,
            model=pycolmap.CameraModelId.SIMPLE_RADIAL,
            width=w,
            height=h,
            params=[f, cx, cy, k1],
        )
        rec.add_camera(cam)
        rig_obj = pycolmap.Rig(rig_id=1)
        rig_obj.add_ref_sensor(cam.sensor_id)
        rec.add_rig(rig_obj)

        rng = np.random.default_rng(7)
        pts3d = rng.uniform([-1.5, -1.0, 3.5], [1.5, 1.0, 5.5], size=(40, 3))
        pid_map = []
        for p in pts3d:
            pid = rec.add_point3D(p, pycolmap.Track(), np.array([180, 140, 100], dtype=np.uint8))
            pid_map.append(pid)

        # Render 3 synthetic cameras with distorted SIMPLE_RADIAL dots
        for i, tx in enumerate((-0.4, 0.0, 0.4)):
            name = f"view_{i:02d}.png"
            canvas = np.full((h, w, 3), 240, dtype=np.uint8)
            rig_pose = pycolmap.Rigid3d(pycolmap.Rotation3d(np.eye(3)), np.array([tx, 0.0, 0.0]))
            obs_pts2d = []
            for p, pid in zip(pts3d, pid_map):
                pc = p + np.array([tx, 0.0, 0.0])
                xn, yn = pc[0] / pc[2], pc[1] / pc[2]
                r2 = xn * xn + yn * yn
                fac = 1.0 + k1 * r2
                u, v = f * xn * fac + cx, f * yn * fac + cy
                cv2.circle(canvas, (int(round(u)), int(round(v))), 2, (20, 20, 20), -1)
                obs_pts2d.append(pycolmap.Point2D(np.array([u, v]), pid))
            cv2.imwrite(str(img_dir / name), canvas)
            img = pycolmap.Image(
                image_id=i + 1,
                camera_id=1,
                name=name,
                points2D=obs_pts2d,
            )
            fr = pycolmap.Frame(frame_id=i + 1, rig_id=1, rig_from_world=rig_pose)
            fr.add_data_id(img.data_id)
            rec.add_frame(fr)
            img.frame_id = i + 1
            rec.add_image(img)
            rec.register_frame(i + 1)
        rec.write(str(model_dir))
        return model_dir, img_dir

    def test_simple_radial_k1_export_and_undistort_reprojection(self) -> None:
        import cv2
        import pycolmap

        from export_colmap_to_3dgs import export_model

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            k1 = 0.30
            model_dir, img_dir = self._make_synthetic_model(root, k1=k1)

            # 1) Non-undistorted export preserves k1/k2/p1/p2 + original camera_model
            out_raw = root / "ws_raw"
            meta_raw = export_model(model_dir, img_dir, out_raw, undistort=False)
            self.assertEqual(meta_raw["n_views"], 3)
            tr_raw = json.loads((out_raw / "transforms.json").read_text(encoding="utf-8"))
            self.assertEqual(len(tr_raw["frames"]), 3)
            for fr in tr_raw["frames"]:
                self.assertEqual(fr["camera_model"], "SIMPLE_RADIAL")
                self.assertAlmostEqual(fr["k1"], k1, places=6)
                self.assertIn("k2", fr)
                self.assertIn("p1", fr)
                self.assertIn("p2", fr)
                self.assertFalse(fr["undistorted"])

            # 2) Undistorted export writes images_undist/ & achieves < 0.5 px median reprojection error
            out_u = root / "ws_undist"
            meta_u = export_model(model_dir, img_dir, out_u, undistort=True, alpha=0.0)
            self.assertEqual(meta_u["n_views"], 3)
            tr_u = json.loads((out_u / "transforms.json").read_text(encoding="utf-8"))
            rec = pycolmap.Reconstruction(str(model_dir))
            errs = []
            for fr in tr_u["frames"]:
                self.assertTrue(fr["undistorted"])
                self.assertTrue(fr["file_path"].startswith("images_undist/"))
                self.assertTrue((out_u / fr["file_path"]).is_file())
                self.assertAlmostEqual(fr["source_k1"], k1, places=6)
                self.assertAlmostEqual(fr["k1"], 0.0, places=6)
                # Compare cv2.undistortPoints vs pinhole projection of 3D points
                K = np.array([[fr["fl_x"], 0.0, fr["cx"]], [0.0, fr["fl_y"], fr["cy"]], [0.0, 0.0, 1.0]])
                dist = np.array([fr["source_k1"], 0.0, 0.0, 0.0])
                im_obj = next(im for im in rec.images.values() if im.name == Path(fr["file_path"]).name)
                cfw = im_obj.cam_from_world() if callable(im_obj.cam_from_world) else im_obj.cam_from_world
                R, t = cfw.rotation.matrix(), cfw.translation
                pts_2d = np.array([p.xy for p in im_obj.points2D if p.has_point3D()], dtype=np.float64)
                pts_3d = np.array([rec.points3D[p.point3D_id].xyz for p in im_obj.points2D if p.has_point3D()], dtype=np.float64)
                und = cv2.undistortPoints(pts_2d.reshape(-1, 1, 2), K, dist, P=K).reshape(-1, 2)
                pc = (R @ pts_3d.T).T + t
                proj = np.column_stack([fr["fl_x"] * (pc[:, 0] / pc[:, 2]) + fr["cx"], fr["fl_y"] * (pc[:, 1] / pc[:, 2]) + fr["cy"]])
                errs.extend(np.linalg.norm(und - proj, axis=1).tolist())
            self.assertLess(float(np.median(errs)), 0.5)

    def test_k1_zero_matches_legacy_pinhole(self) -> None:
        from export_colmap_to_3dgs import export_model

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_dir, img_dir = self._make_synthetic_model(root, k1=0.0)
            out_raw = root / "ws_raw"
            out_u = root / "ws_u"
            export_model(model_dir, img_dir, out_raw, undistort=False)
            export_model(model_dir, img_dir, out_u, undistort=True)
            tr_raw = json.loads((out_raw / "transforms.json").read_text(encoding="utf-8"))
            tr_u = json.loads((out_u / "transforms.json").read_text(encoding="utf-8"))
            for fr_r, fr_u in zip(tr_raw["frames"], tr_u["frames"]):
                self.assertAlmostEqual(fr_r["fl_x"], fr_u["fl_x"], places=6)
                self.assertAlmostEqual(fr_r["k1"], 0.0, places=6)
                np.testing.assert_allclose(fr_r["transform_matrix"], fr_u["transform_matrix"], atol=1e-9)
                im_r = cv2.imread(str(out_raw / fr_r["file_path"]))
                im_u = cv2.imread(str(out_u / fr_u["file_path"]))
                np.testing.assert_array_equal(im_r, im_u)


if __name__ == "__main__":
    unittest.main()
