"""E33: Pre-registered BA Co-Visibility Gated Stage-1 Fold Detector Evaluation.

Evaluates three frozen Stage-1 configurations side-by-side:
  1. ``ungated_raw_db``: ``min_ba_covis_pts=0, min_nocovis_inliers=None`` (legacy v6.0 baseline)
  2. ``covis5_or_inl30`` (PRIMARY, chosen strictly from 25-set mechanism check):
     ``min_ba_covis_pts=5, min_nocovis_inliers=30``
  3. ``strict_covis10`` (ABLATION): ``min_ba_covis_pts=10, min_nocovis_inliers=None``

Across:
  - Retrospective 25-set suite (IMC25 13 + ETH3D 3 + E24 5 + E29 pure HW-GT 4)
  - Retrospective E32 TnT (3 sets, 6 scenes) with exact Surgical DPP edge/speedup accounting
  - Strictly blind 4-scene ScanNet++ benchmark (2 multi-scene collections, 168 images incl.
    24 disjoint non-ScanNet++ OOD distractors) downloaded strictly AFTER git tag ``e33-prereg``.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import random
import shutil
import struct
import time
from typing import Any
import zipfile
import zlib

import cv2
import numpy as np
from PIL import Image

from spatial_imc.config import get_settings
from spatial_imc.diagnostics._fold.dpp_disambiguator import collect_verified_pairs
from spatial_imc.diagnostics._fold.ncut import detect_fold_for_model

REPO = Path(__file__).resolve().parents[2]
PREREG_PATH = REPO / "experiments" / "E33_covis_gated_stage1.json"
OUT_JSON = REPO / "benchmarks" / "routing_study" / "e33_covis_gated_stage1.json"

RULES: list[tuple[str, int, int | None]] = [
    ("ungated_raw_db", 0, None),
    ("covis5_or_inl30", 5, 30),
    ("strict_covis10", 10, None),
]


def _eval_three_rules(db_path: Path, model_dir: Path, *, seed: int = 42) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for rname, cov_pts, nocov_inl in RULES:
        fres = detect_fold_for_model(
            db_path,
            model_dir,
            seed=seed,
            min_ba_covis_pts=cov_pts,
            min_nocovis_inliers=nocov_inl,
        )
        sp = fres.get("spectral") or {}
        out[rname] = {
            "fold_detected": bool(fres["fold_detected"]),
            "n_images": int(fres["n_images"]),
            "n_edges_checked": int(fres["n_edges_checked"]),
            "n_edges_filtered_covis": int(fres.get("n_edges_filtered_covis", 0)),
            "max_loop_residual_deg": round(float(fres["max_loop_residual_deg"]), 3),
            "ang_gap_deg": round(float(sp.get("ang_gap_deg", 0.0)), 3),
            "n_folded_pred": int(fres["n_folded_pred"]),
            "elapsed_seconds": round(float(fres.get("elapsed_seconds", 0.0)), 4),
        }
    return out


def _largest_model_dir(models_dir: Path) -> Path | None:
    import pycolmap

    best: tuple[int, Path] | None = None
    if not models_dir.is_dir():
        return None
    for d in sorted(p for p in models_dir.iterdir() if p.is_dir() and (p / "images.bin").is_file()):
        try:
            r = pycolmap.Reconstruction(str(d))
            nr = int(r.num_reg_images())
            if nr >= 10 and (best is None or nr > best[0]):
                best = (nr, d)
        except Exception:
            continue
    return best[1] if best is not None else None


def _all_model_dirs_ge10(models_dir: Path) -> list[tuple[str, int, Path]]:
    import pycolmap

    out: list[tuple[str, int, Path]] = []
    if not models_dir.is_dir():
        return out
    for d in sorted(p for p in models_dir.iterdir() if p.is_dir() and (p / "images.bin").is_file()):
        try:
            r = pycolmap.Reconstruction(str(d))
            nr = int(r.num_reg_images())
            if nr >= 10:
                out.append((d.name, nr, d))
        except Exception:
            continue
    return out


def _run_retrospective_25_and_e32(runs_root: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    import pycolmap

    e09 = json.loads((REPO / "benchmarks/routing_study/e09_routing_study.json").read_text(encoding="utf-8"))
    e21 = json.loads((REPO / "benchmarks/routing_study/e21_eth3d_ood.json").read_text(encoding="utf-8"))
    e24 = json.loads((REPO / "benchmarks/routing_study/e24_external_validation.json").read_text(encoding="utf-8"))
    e29 = json.loads((REPO / "benchmarks/routing_study/e29_hardware_gt.json").read_text(encoding="utf-8"))
    e32 = json.loads((REPO / "benchmarks/routing_study/e32_blind_tnt_symmetric.json").read_text(encoding="utf-8"))

    # --- 1. Prior 25-set retrospective audit ---
    prior_entries: list[dict[str, Any]] = []
    known_25_folds = {
        ("imc25", "imc2023_theather_imc2024_church", "0"),
        ("imc25", "amy_gardens", "0"),
        ("eth3d", "eth3d_doppelganger_relief", "0"),
        ("e29", "e29_hwgt_tum_vicon_3lab", "2"),
    }

    # IMC25 (13 sets, clean_ba largest model >= 10)
    for ds in e09["per_dataset"]:
        db = runs_root / "e09" / ds / "clean_ba" / "database.db"
        mdir = _largest_model_dir(runs_root / "e09" / ds / "clean_ba" / "models")
        if db.is_file() and mdir is not None:
            is_fold = ("imc25", ds, mdir.name) in known_25_folds
            prior_entries.append({
                "suite": "imc25",
                "dataset": ds,
                "model": mdir.name,
                "gt_folded": is_fold,
                "rules": _eval_three_rules(db, mdir),
            })

    # ETH3D (3 sets, v2_clean_ba largest model >= 10)
    for ds in e21["per_collection"]:
        db = runs_root / "e21_eth3d_ood" / "runs" / ds / "v2_clean_ba" / "database.db"
        mdir = _largest_model_dir(runs_root / "e21_eth3d_ood" / "runs" / ds / "v2_clean_ba" / "models")
        if db.is_file() and mdir is not None:
            is_fold = ("eth3d", ds, mdir.name) in known_25_folds
            prior_entries.append({
                "suite": "eth3d",
                "dataset": ds,
                "model": mdir.name,
                "gt_folded": is_fold,
                "rules": _eval_three_rules(db, mdir),
            })

    # E24 (5 sets, v2_clean_ba largest model >= 10)
    for ds in e24["per_collection"]:
        db = runs_root / "e24_external" / "runs" / ds / "v2_clean_ba" / "database.db"
        mdir = _largest_model_dir(runs_root / "e24_external" / "runs" / ds / "v2_clean_ba" / "models")
        if db.is_file() and mdir is not None:
            prior_entries.append({
                "suite": "e24",
                "dataset": ds,
                "model": mdir.name,
                "gt_folded": False,
                "rules": _eval_three_rules(db, mdir),
            })

    # E29 (4 sets, ALL v1_unpruned_ba sub-models n_reg >= 10)
    for ds, rec in e29["per_collection_hwgt"].items():
        db = runs_root / "e29_hwgt" / "runs" / ds / "v1_unpruned_ba" / "database.db"
        gt_by_m = {str(m["model"]): bool(m["bimodal_folded"]) for m in rec.get("v1_vs_hwgt_audit", [])}
        for mid, _, mdir in _all_model_dirs_ge10(runs_root / "e29_hwgt" / "runs" / ds / "v1_unpruned_ba" / "models"):
            prior_entries.append({
                "suite": "e29_v1_all",
                "dataset": ds,
                "model": mid,
                "gt_folded": gt_by_m.get(mid, False),
                "rules": _eval_three_rules(db, mdir),
            })

    prior_summary: dict[str, Any] = {}
    for rname, _, _ in RULES:
        folded = [e for e in prior_entries if e["gt_folded"]]
        clean_v2 = [e for e in prior_entries if (not e["gt_folded"]) and e["suite"] != "e29_v1_all"]
        clean_e29 = [e for e in prior_entries if (not e["gt_folded"]) and e["suite"] == "e29_v1_all"]
        tp = sum(1 for e in folded if e["rules"][rname]["fold_detected"])
        fp_v2 = sum(1 for e in clean_v2 if e["rules"][rname]["fold_detected"])
        fp_e29 = sum(1 for e in clean_e29 if e["rules"][rname]["fold_detected"])
        prior_summary[rname] = {
            "n_gt_folds": len(folded),
            "fold_tp": tp,
            "fold_recall": round(float(tp) / float(max(1, len(folded))), 4),
            "clean_v2_fp": fp_v2,
            "clean_v2_total": len(clean_v2),
            "clean_e29_v1_fp": fp_e29,
            "clean_e29_v1_total": len(clean_e29),
            "missed_folds": [
                f"{e['suite']}:{e['dataset']}:m{e['model']}"
                for e in folded
                if not e["rules"][rname]["fold_detected"]
            ],
        }

    # --- 2. E32 TnT retrospective audit (ALL 6 sub-models + Surgical DPP edge/speedup) ---
    e32_entries: list[dict[str, Any]] = []
    e32_dpp_by_rule: dict[str, dict[str, Any]] = {rname: {"per_collection": {}} for rname, _, _ in RULES}

    for col_name, col_rec in e32["per_collection"].items():
        # In E32, Clique-Guard skipped on 3/3 sets so cg_db == v1_unpruned_ba/database.db
        db = runs_root / "e32_blind_tnt" / "runs" / col_name / "v1_unpruned_ba" / "database.db"
        models_root = runs_root / "e32_blind_tnt" / "runs" / col_name / "v1_unpruned_ba" / "models"
        gt_by_m = {str(m["model"]): m for m in col_rec.get("cg_gt_pose_audits", [])}
        da = col_rec["dpp_ablation"]
        n_tot_edges = int(da["n_verified_edges_total"])
        naive_gpu_s = float(da["naive_gpu_s"])
        sec_per_edge = naive_gpu_s / float(max(1, n_tot_edges))

        flagged_views_by_rule: dict[str, set[str]] = {rname: set() for rname, _, _ in RULES}
        for mid, nr, mdir in _all_model_dirs_ge10(models_root):
            gm = gt_by_m.get(mid, {})
            gt_folded = bool(gm.get("bimodal_folded", False))
            res_r = _eval_three_rules(db, mdir)
            rec_m = pycolmap.Reconstruction(str(mdir))
            m_views = {str(im.name) for im in rec_m.images.values() if im.has_pose}
            for rname, _, _ in RULES:
                if res_r[rname]["fold_detected"]:
                    flagged_views_by_rule[rname].update(m_views)
            e32_entries.append({
                "collection": col_name,
                "model": mid,
                "n_reg": nr,
                "majority_scene": str(gm.get("majority_scene", "unknown")),
                "gt_median_deg": gm.get("median_deg"),
                "gt_n_bad": gm.get("n_bad"),
                "gt_bimodal_folded": gt_folded,
                "rules": res_r,
            })

        for rname, _, _ in RULES:
            fv = flagged_views_by_rule[rname]
            n_surg = len(collect_verified_pairs(db, node_subset=fv)) if fv else 0
            # Exact 0.0 s when unflagged; exact E32 measured surgical_gpu_s when edge set matches E32; else linear per-edge GPU rate
            if n_surg == 0:
                surg_s = 0.0
            elif n_surg == int(da["n_verified_edges_surgical"]):
                surg_s = float(da["surgical_gpu_s"])
            else:
                surg_s = round(n_surg * sec_per_edge, 3)
            e32_dpp_by_rule[rname]["per_collection"][col_name] = {
                "n_edges_total": n_tot_edges,
                "n_edges_surgical": n_surg,
                "surgical_gpu_s": round(surg_s, 3),
                "naive_gpu_s": round(naive_gpu_s, 3),
                "n_flagged_views": len(fv),
            }

    e32_summary: dict[str, Any] = {}
    for rname, _, _ in RULES:
        folded = [e for e in e32_entries if e["gt_bimodal_folded"]]
        clean = [e for e in e32_entries if not e["gt_bimodal_folded"]]
        tp = sum(1 for e in folded if e["rules"][rname]["fold_detected"])
        fp = sum(1 for e in clean if e["rules"][rname]["fold_detected"])
        pc = e32_dpp_by_rule[rname]["per_collection"]
        tot_e = sum(v["n_edges_total"] for v in pc.values())
        surg_e = sum(v["n_edges_surgical"] for v in pc.values())
        tot_ns = sum(v["naive_gpu_s"] for v in pc.values())
        tot_ss = sum(v["surgical_gpu_s"] for v in pc.values())
        speedup = (tot_ns / tot_ss) if tot_ss > 1e-6 else float("inf")
        e32_summary[rname] = {
            "fold_tp": tp,
            "fold_total": len(folded),
            "fold_recall": round(float(tp) / float(max(1, len(folded))), 4),
            "clean_fp": fp,
            "clean_total": len(clean),
            "flagged_clean_models": [
                f"{e['collection']}:{e['majority_scene']}(m{e['model']})"
                for e in clean
                if e["rules"][rname]["fold_detected"]
            ],
            "n_edges_surgical": surg_e,
            "n_edges_total": tot_e,
            "surgical_edge_pct": round(100.0 * surg_e / float(max(1, tot_e)), 1),
            "surgical_gpu_s": round(tot_ss, 1),
            "naive_gpu_s": round(tot_ns, 1),
            "gpu_speedup": round(speedup, 2),
            "per_collection": pc,
        }

    return (
        {"summary": prior_summary, "entries": prior_entries},
        {"summary": e32_summary, "entries": e32_entries},
    )


class _HttpRangeFile(io.RawIOBase):
    """Minimal seekable read-only file backed by persistent HTTP keep-alive Range requests."""

    def __init__(self, url: str) -> None:
        import requests

        self._sess = requests.Session()
        self._sess.headers.update({"User-Agent": "spatial-imc-e33"})
        # Resolve HF 302 redirect ONCE so subsequent Range requests hit CDN directly
        r = self._sess.get(url, headers={"Range": "bytes=0-0"}, allow_redirects=True, timeout=30)
        r.raise_for_status()
        self.url = r.url
        cr = r.headers.get("Content-Range", "")
        self._size = int(cr.split("/")[-1]) if "/" in cr else int(r.headers["Content-Length"])
        self._pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self._pos = offset
        elif whence == io.SEEK_CUR:
            self._pos += offset
        elif whence == io.SEEK_END:
            self._pos = self._size + offset
        self._pos = max(0, min(self._pos, self._size))
        return self._pos

    def tell(self) -> int:
        return self._pos

    def readinto(self, b: bytearray | memoryview) -> int:
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n

    def read(self, size: int = -1) -> bytes:
        if self._pos >= self._size:
            return b""
        end = self._size - 1 if (size is None or size < 0) else min(self._size - 1, self._pos + size - 1)
        data = self.read_range(self._pos, end)
        self._pos += len(data)
        return data

    def read_range(self, start: int, end: int) -> bytes:
        for attempt in range(5):
            try:
                r = self._sess.get(self.url, headers={"Range": f"bytes={start}-{end}"}, timeout=60)
                r.raise_for_status()
                return r.content
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(1.5 * (attempt + 1))
        return b""

    def close(self) -> None:
        self._sess.close()
        super().close()


def _read_zip_member_direct(http_rf: _HttpRangeFile, info: zipfile.ZipInfo) -> bytes:
    """Fetch a single ZIP member in 1 HTTP Range call using its central-directory offset."""
    start = int(info.header_offset)
    # Local header is 30 + fname_len + extra_len bytes (generous 256B margin)
    end = min(http_rf._size - 1, start + 30 + len(info.filename.encode("utf-8")) + 256 + int(info.compress_size))
    blob = http_rf.read_range(start, end)
    if blob[:4] != b"PK\x03\x04":
        raise RuntimeError(f"Bad local ZIP header for {info.filename}")
    fn_len, ex_len = struct.unpack("<HH", blob[26:30])
    data_start = 30 + fn_len + ex_len
    comp = blob[data_start : data_start + int(info.compress_size)]
    if len(comp) < int(info.compress_size):
        # Extra field larger than margin; fetch exact remaining bytes
        more = http_rf.read_range(start + len(blob), start + data_start + int(info.compress_size) - 1)
        comp = (blob + more)[data_start : data_start + int(info.compress_size)]
    if info.compress_type == zipfile.ZIP_STORED:
        return comp
    if info.compress_type == zipfile.ZIP_DEFLATED:
        return zlib.decompress(comp, -zlib.MAX_WBITS)
    raise RuntimeError(f"Unsupported ZIP compression {info.compress_type}")


def _laplacian_var(img_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _extract_scannetpp_scene(
    scene_id: str,
    zips_dir: Path,
    extracted_root: Path,
    *,
    n_views: int = 36,
    max_side: int = 1600,
) -> tuple[list[Path], dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Stream COLMAP GT + candidate RGB frames in parallel via HTTP Range (skips ~450 MB depth blobs)."""
    del zips_dir
    from concurrent.futures import ThreadPoolExecutor

    import pycolmap

    scene_out = extracted_root / scene_id
    meta_p = scene_out / "scene_gt.json"
    if meta_p.is_file():
        meta = json.loads(meta_p.read_text(encoding="utf-8"))
        paths = [scene_out / "images" / fn for fn in meta["images"]]
        gt = {
            fn: (np.asarray(v["R"], dtype=np.float64), np.asarray(v["t"], dtype=np.float64))
            for fn, v in meta["poses"].items()
        }
        return paths, gt

    url = f"https://huggingface.co/datasets/haotongl/scannetpp_zipnerf/resolve/main/{scene_id}.zip"
    print(f"  [range-zip] streaming GT + RGB frames (keep-alive 6x) from {scene_id}.zip ...", flush=True)
    tmp_colmap = scene_out / "_colmap_gt"
    tmp_colmap.mkdir(parents=True, exist_ok=True)
    raw_rf = _HttpRangeFile(url)
    try:
        http_fh = io.BufferedReader(raw_rf, buffer_size=262_144)
        with zipfile.ZipFile(http_fh, "r") as zf:
            infos = {zi.filename: zi for zi in zf.infolist()}
        names_in_zip = list(infos.keys())
        colmap_files = [n for n in names_in_zip if n.endswith(("cameras.bin", "images.bin", "points3D.bin"))]
        for cf in colmap_files:
            (tmp_colmap / Path(cf).name).write_bytes(_read_zip_member_direct(raw_rf, infos[cf]))

        rec = pycolmap.Reconstruction(str(tmp_colmap))
        img_entries = {
            Path(n).name: n
            for n in names_in_zip
            if n.lower().endswith((".jpg", ".jpeg", ".png")) and "/images" in n.lower()
        }
        if not img_entries:
            img_entries = {
                Path(n).name: n
                for n in names_in_zip
                if n.lower().endswith((".jpg", ".jpeg", ".png")) and "depth" not in n.lower()
            }

        posed: list[tuple[str, str, np.ndarray, np.ndarray]] = []
        for im in rec.images.values():
            if not im.has_pose:
                continue
            bn = Path(str(im.name)).name
            if bn not in img_entries:
                continue
            cfw = im.cam_from_world()
            posed.append((
                bn,
                img_entries[bn],
                np.asarray(cfw.rotation.matrix(), dtype=np.float64),
                np.asarray(cfw.translation, dtype=np.float64),
            ))
        posed.sort(key=lambda x: x[0])
        if len(posed) < n_views:
            raise RuntimeError(f"ScanNet++ {scene_id} has only {len(posed)} posed frames (< {n_views})")

        bins = np.array_split(np.arange(len(posed)), n_views)
        out_img_dir = scene_out / "images"
        out_img_dir.mkdir(parents=True, exist_ok=True)

        def _process_bin(b_idx: int) -> tuple[int, str, np.ndarray, np.ndarray]:
            idxs = bins[b_idx]
            best_var = -1.0
            best_item = None
            best_rgb = None
            cand_pos = idxs if len(idxs) <= 3 else [idxs[0], idxs[len(idxs) // 2], idxs[-1]]
            for ci in cand_pos:
                bn, zname, r_m, t_v = posed[int(ci)]
                raw = _read_zip_member_direct(raw_rf, infos[zname])
                arr = np.frombuffer(raw, dtype=np.uint8)
                bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if bgr is None:
                    continue
                lv = _laplacian_var(bgr)
                if lv > best_var:
                    best_var = lv
                    best_item = (bn, r_m, t_v)
                    best_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            assert best_item is not None and best_rgb is not None
            _, r_m, t_v = best_item
            pil_im = Image.fromarray(best_rgb)
            w, h = pil_im.size
            if max(w, h) > max_side:
                sc = float(max_side) / float(max(w, h))
                pil_im = pil_im.resize((max(1, int(round(w * sc))), max(1, int(round(h * sc)))), Image.Resampling.LANCZOS)
            out_name = f"spp_{scene_id}_{b_idx:03d}.jpg"
            pil_im.save(out_img_dir / out_name, format="JPEG", quality=92)
            return b_idx, out_name, r_m, t_v

        with ThreadPoolExecutor(max_workers=6) as pool:
            results = sorted(pool.map(_process_bin, range(len(bins))), key=lambda x: x[0])

        selected_names: list[str] = []
        gt_out: dict[str, dict[str, Any]] = {}
        gt_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for _, out_name, r_m, t_v in results:
            selected_names.append(out_name)
            gt_out[out_name] = {"R": r_m.tolist(), "t": t_v.tolist()}
            gt_map[out_name] = (r_m, t_v)
    finally:
        raw_rf.close()

    shutil.rmtree(tmp_colmap, ignore_errors=True)
    meta_p.write_text(json.dumps({"scene_id": scene_id, "images": selected_names, "poses": gt_out}, indent=2), encoding="utf-8")
    print(f"  [range-zip] extracted {len(selected_names)} views for {scene_id}", flush=True)
    return [scene_out / "images" / fn for fn in selected_names], gt_map


def _collect_ood_distractors(runs_root: Path, count: int, seed: int) -> list[Path]:
    """Gather disjoint non-ScanNet++ outdoor/ETH3D/Mip360 singleton distractors."""
    cands: list[Path] = []
    for base in (
        runs_root / "e24_external" / "runs" / "e24_tnt_vehicles_outdoor" / "dump" / "images",
        runs_root / "e24_external" / "runs" / "e24_mip360_botanical_foliage" / "dump" / "images",
        runs_root / "e21_eth3d_ood" / "runs" / "eth3d_architecture_courtyard" / "dump" / "images",
    ):
        if base.is_dir():
            imgs = sorted(p for p in base.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
            cands.extend(imgs[:: max(1, len(imgs) // 12)][:12])
    rng = random.Random(seed)
    rng.shuffle(cands)
    return cands[:count]


def _run_blind_scannetpp(runs_root: Path, prereg: dict[str, Any], *, device: str = "cpu") -> dict[str, Any]:
    from research.studies.e29_hardware_gt import _load_model_rots, audit_rotations
    from spatial_imc.reconstruction.cluster_benchmark import run_aliked_lightglue_scene
    from spatial_imc.retrieval.dinov2_retriever import VisualRetriever

    fc = prereg["frozen_new_blind_collections"]
    spp_root = runs_root / "e33_scannetpp"
    zips_dir = spp_root / "raw_zips"
    extracted_root = spp_root / "scenes_extracted"
    cols_root = spp_root / "runs"
    ood_pool = _collect_ood_distractors(runs_root, 24, seed=int(fc["shuffle_seed"]))

    retriever = VisualRetriever(device=device)
    per_col: dict[str, Any] = {}
    all_entries: list[dict[str, Any]] = []

    for c_idx, (col_name, scene_ids) in enumerate(fc["collections"].items()):
        print(f"\n=== [E33 Blind ScanNet++] {col_name} ({scene_ids}) ===", flush=True)
        cdir = cols_root / col_name
        img_dir = cdir / "dump" / "images"
        img_dir.mkdir(parents=True, exist_ok=True)
        gt_rots: dict[str, tuple[np.ndarray, str]] = {}

        # Extract scenes + copy EXIF-stripped images
        all_items: list[tuple[Path, str | None, np.ndarray | None]] = []
        for sid in scene_ids:
            s_paths, s_gt = _extract_scannetpp_scene(
                sid, zips_dir, extracted_root, n_views=int(fc["views_per_scene"])
            )
            for sp in s_paths:
                all_items.append((sp, sid, s_gt[sp.name][0]))

        ood_slice = ood_pool[c_idx * 12 : (c_idx + 1) * 12]
        for op in ood_slice:
            all_items.append((op, None, None))

        rng = random.Random(int(fc["shuffle_seed"]) + c_idx)
        rng.shuffle(all_items)
        all_names: list[str] = []
        for idx, (src_p, sid, r_m) in enumerate(all_items):
            dst_name = f"view_{idx:03d}.jpg"
            dst_p = img_dir / dst_name
            if not dst_p.is_file():
                with Image.open(src_p) as im:
                    im.convert("RGB").save(dst_p, format="JPEG", quality=92)
            all_names.append(dst_name)
            if sid is not None and r_m is not None:
                gt_rots[dst_name] = (r_m, sid)

        v1_dir = cdir / "v1_unpruned_ba"
        v1_db = v1_dir / "database.db"
        v1_models = v1_dir / "models"
        t0 = time.perf_counter()
        if not (v1_db.is_file() and v1_models.is_dir() and any(v1_models.glob("*/images.bin"))):
            v1_models, v1_db, _, _ = run_aliked_lightglue_scene(
                col_name,
                img_dir,
                all_names,
                v1_dir,
                retriever=retriever,
                gt_scene_by_image={},
                min_score=0.20,
                device=device,
                num_threads=1,
            )
        elapsed_ba = round(time.perf_counter() - t0, 2)

        sub_entries: list[dict[str, Any]] = []
        for mid, nr, mdir in _all_model_dirs_ge10(v1_models):
            pr = _load_model_rots(mdir)
            scs = [gt_rots[n][1] for n in pr if n in gt_rots]
            maj = max(set(scs), key=scs.count) if scs else None
            aud = audit_rotations(pr, gt_rots, filter_scene=maj)
            rules_res = _eval_three_rules(v1_db, mdir)
            entry = {
                "collection": col_name,
                "model": mid,
                "n_reg": nr,
                "majority_scene": maj,
                "gt_median_deg": aud.get("median_deg"),
                "gt_frac_lt_5deg": aud.get("frac_lt_5deg"),
                "gt_n_bad": aud.get("n_bad_images"),
                "gt_bimodal_folded": bool(aud.get("bimodal_folded")),
                "rules": rules_res,
            }
            sub_entries.append(entry)
            all_entries.append(entry)
            print(
                f"  m{mid} ({maj}, n={nr}, gt_med={aud.get('median_deg')}, gt_fold={entry['gt_bimodal_folded']}) -> "
                + ", ".join(f"{rn}={rules_res[rn]['fold_detected']}({rules_res[rn]['ang_gap_deg']})" for rn, _, _ in RULES),
                flush=True,
            )

        per_col[col_name] = {
            "scenes": list(scene_ids),
            "n_images": len(all_names),
            "n_ood": len(ood_slice),
            "elapsed_ba_s": elapsed_ba,
            "submodels_ge10": sub_entries,
        }

    summary: dict[str, Any] = {}
    for rname, _, _ in RULES:
        folded = [e for e in all_entries if e["gt_bimodal_folded"]]
        clean = [e for e in all_entries if not e["gt_bimodal_folded"]]
        tp = sum(1 for e in folded if e["rules"][rname]["fold_detected"])
        fp = sum(1 for e in clean if e["rules"][rname]["fold_detected"])
        summary[rname] = {
            "n_submodels_ge10": len(all_entries),
            "fold_tp": tp,
            "fold_total": len(folded),
            "clean_fp": fp,
            "clean_total": len(clean),
            "flagged_clean": [
                f"{e['collection']}:{e['majority_scene']}(m{e['model']})"
                for e in clean
                if e["rules"][rname]["fold_detected"]
            ],
        }
    return {"summary": summary, "per_collection": per_col, "entries": all_entries}


def run_e33(runs_root: Path, *, device: str = "cpu", out_path: Path = OUT_JSON) -> dict[str, Any]:
    prereg = json.loads(PREREG_PATH.read_text(encoding="utf-8"))
    print("=== [E33 Part A] Retrospective 25-set + E32 TnT ===", flush=True)
    prior_25, e32_retro = _run_retrospective_25_and_e32(runs_root)
    print("25-set summary:", json.dumps(prior_25["summary"], indent=2), flush=True)
    print("E32 summary:", json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "per_collection"} for k, v in e32_retro["summary"].items()}, indent=2), flush=True)

    print("\n=== [E33 Part B] Strictly Blind 4-Scene ScanNet++ (post e33-prereg) ===", flush=True)
    scannetpp = _run_blind_scannetpp(runs_root, prereg, device=device)
    print("ScanNet++ summary:", json.dumps(scannetpp["summary"], indent=2), flush=True)

    p25 = prior_25["summary"]["covis5_or_inl30"]
    pe32 = e32_retro["summary"]["covis5_or_inl30"]
    pspp = scannetpp["summary"]["covis5_or_inl30"]
    s25 = prior_25["summary"]["strict_covis10"]
    se32 = e32_retro["summary"]["strict_covis10"]
    sspp = scannetpp["summary"]["strict_covis10"]

    gate_metrics = {
        "e33_primary_25set_fold_recall": float(p25["fold_recall"]),
        "e33_primary_e32_fold_recall": float(pe32["fold_recall"]),
        "e33_primary_e32_clean_fp": int(pe32["clean_fp"]),
        "e33_primary_e32_gpu_speedup": float(pe32["gpu_speedup"]),
        "e33_primary_scannetpp_clean_fp": int(pspp["clean_fp"]),
        "e33_primary_scannetpp_clean_total": int(pspp["clean_total"]),
        "e33_primary_e32_surgical_edge_pct": float(pe32["surgical_edge_pct"]),
        "e33_primary_e29_v1_clean_fp": int(p25["clean_e29_v1_fp"]),
        "e33_strict10_25set_fold_recall": float(s25["fold_recall"]),
        "e33_strict10_e32_fold_recall": float(se32["fold_recall"]),
        "e33_strict10_e32_clean_fp": int(se32["clean_fp"]),
        "e33_strict10_e32_gpu_speedup": float(se32["gpu_speedup"]),
        "e33_strict10_scannetpp_clean_fp": int(sspp["clean_fp"]),
    }

    gate_checks: list[dict[str, Any]] = []
    all_pass = True
    for g in prereg["acceptance_gate"]:
        mk = g["metric"]
        op = g["op"]
        thr = g["value"]
        val = gate_metrics[mk]
        if op == "==":
            ok = val == thr
        elif op == ">=":
            ok = val >= thr
        elif op == ">":
            ok = val > thr
        elif op == "<=":
            ok = val <= thr
        else:
            ok = val < thr
        all_pass = all_pass and bool(ok)
        gate_checks.append({"metric": mk, "op": op, "target": thr, "observed": val, "pass": bool(ok)})

    payload = {
        "schema_version": "1.0",
        "experiment_id": "E33_covis_gated_stage1",
        "prereg_tag": "e33-prereg",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "decision": "accepted" if all_pass else "rejected",
        "device_used": device,
        "gate_metrics": gate_metrics,
        "gate_checks": gate_checks,
        "retrospective_25_sets": prior_25,
        "retrospective_e32_tnt": e32_retro,
        "blind_scannetpp_4scenes": scannetpp,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nWrote {out_path} (decision={payload['decision']})", flush=True)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Run pre-registered E33 co-visibility-gated Stage-1 evaluation.")
    parser.add_argument("--runs-root", type=Path, default=get_settings().runs_root)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--out", type=Path, default=OUT_JSON)
    args = parser.parse_args()
    run_e33(args.runs_root, device=args.device, out_path=args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
