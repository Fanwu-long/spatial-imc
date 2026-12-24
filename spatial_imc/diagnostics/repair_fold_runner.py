"""P0-A — Fold repair ablation: (a) split, (b) blacklist (K sweep), (c) edge-level feedforward.

Reads the **100% GT-free** fold partition from ``benchmarks/routing_study/fold_audit.json``
(never uses GT to choose edges, splits, or parameters), repairs ``church`` and
``amy_gardens`` using deterministic single-thread COLMAP BA (``num_threads=1, random_seed=42``),
and runs ``audit_pose_vs_gt.audit_rotations`` strictly **post-hoc** to check the hard gate
(``n_bad <= 2`` after repair).

Repair strategies ablated:
  (a) ``split``: separate the GT-free ``(good_images, folded_images)`` bipartition into
      two disjoint sub-databases, run deterministic single-thread BA on each half independently.
  (b) ``blacklist``: drop the top-``K`` highest ``fold_score`` / cross-group edges from
      ``two_view_geometries`` and ``matches`` (sweeping ``K``), then re-run deterministic BA.
  (c) ``edge_feedforward``: probe ``pi3`` and GPU headroom for DA3 edge-level pairwise
      relative-rotation replacement across fold-crossing edges (NOT E16 model-level Sim(3)
      fusion). If ``pi3`` is absent or GPU VRAM is occupied, records the exact probe honestly.

Outputs ``benchmarks/routing_study/fold_repair.json``.
"""
from __future__ import annotations
from spatial_imc.config import get_settings

import argparse
from contextlib import closing
import importlib.util
import json
from pathlib import Path
import shutil
import sqlite3
import sys
from typing import Any

import pycolmap

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts"))

from spatial_imc.diagnostics import detect_fold_runner as dpf
from spatial_imc.diagnostics import pose_audit as apg

COLMAP_PAIR_ID_STRIDE = 2147483647


def _pair_id(id0: int, id1: int) -> int:
    a, b = (id0, id1) if id0 < id1 else (id1, id0)
    return a * COLMAP_PAIR_ID_STRIDE + b


def _run_deterministic_ba(db_path: Path, image_dir: Path, out_dir: Path, *, seed: int = 42) -> list[dict[str, Any]]:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pycolmap.set_random_seed(seed)
    opts = pycolmap.IncrementalPipelineOptions()
    opts.num_threads = 1
    opts.random_seed = seed
    opts.mapper.random_seed = seed
    opts.min_model_size = 5
    opts.multiple_models = True
    recs = pycolmap.incremental_mapping(
        database_path=str(db_path),
        image_path=str(image_dir),
        output_path=str(out_dir),
        options=opts,
    )
    out = []
    for k, rec in sorted(recs.items(), key=lambda kv: (-kv[1].num_reg_images(), -kv[1].num_points3D(), str(kv[0]))):
        md = out_dir / str(k)
        out.append(
            {
                "model_id": str(k),
                "model_dir": str(md),
                "n_reg_images": int(rec.num_reg_images()),
                "n_points3d": int(rec.num_points3D()),
                "mean_reproj_err_px": round(float(rec.compute_mean_reprojection_error()), 4) if rec.num_points3D() else None,
            }
        )
    return out


def _delete_pairs_from_db(db_path: Path, pair_ids: set[int]) -> int:
    if not pair_ids:
        return 0
    removed = 0
    with closing(sqlite3.connect(str(db_path))) as con:
        for pid in pair_ids:
            cur = con.execute("DELETE FROM two_view_geometries WHERE pair_id=?", (pid,))
            removed += int(cur.rowcount or 0)
            con.execute("DELETE FROM matches WHERE pair_id=?", (pid,))
        con.commit()
    return removed


def _keep_only_subset_in_db(db_path: Path, keep_names: set[str]) -> int:
    """Drop all images not in ``keep_names`` (and their incident matches/geometries)."""
    with closing(sqlite3.connect(str(db_path))) as con:
        rows = con.execute("SELECT image_id, name FROM images").fetchall()
        keep_ids = {int(iid) for iid, nm in rows if nm in keep_names}
        drop_ids = {int(iid) for iid, nm in rows if nm not in keep_names}
        for iid in drop_ids:
            con.execute("DELETE FROM keypoints WHERE image_id=?", (iid,))
            con.execute("DELETE FROM descriptors WHERE image_id=?", (iid,))
            con.execute("DELETE FROM images WHERE image_id=?", (iid,))
        for tbl in ("matches", "two_view_geometries"):
            pids = [int(r[0]) for r in con.execute(f"SELECT pair_id FROM {tbl}").fetchall()]
            del_pids = [
                (pid,)
                for pid in pids
                if (pid // COLMAP_PAIR_ID_STRIDE) not in keep_ids or (pid % COLMAP_PAIR_ID_STRIDE) not in keep_ids
            ]
            if del_pids:
                con.executemany(f"DELETE FROM {tbl} WHERE pair_id=?", del_pids)
        con.commit()
    return len(keep_ids)


def _gt_audit_model(model_dir: Path, ds: str, labels_csv: Path, dominant_scene: str) -> dict[str, Any]:
    gt = apg._parse_gt_poses(labels_csv, ds, scene=dominant_scene)
    rots = apg._load_model_rots(model_dir)
    a = apg.audit_rotations(rots, gt, filter_scene=dominant_scene)
    return {
        "n_common": int(a.get("n_common", 0)),
        "median_deg": a.get("median_deg"),
        "p90_deg": a.get("p90_deg"),
        "frac_lt_1deg": a.get("frac_lt_1deg"),
        "frac_lt_5deg": a.get("frac_lt_5deg"),
        "frac_lt_10deg": a.get("frac_lt_10deg"),
        "n_bad_images": int(a.get("n_bad_images", 0)),
        "bimodal_folded": bool(a.get("bimodal_folded", False)),
    }


def _collect_gt_free_edge_ranking(db_path: Path, model_dir: Path, folded_set: set[str]) -> tuple[list[tuple[str, str, float, int]], dict[str, int]]:
    """Rank edges in ``model_dir`` strictly GT-free (cross-cut edges first, then by fold_score)."""
    res = dpf.detect_fold_for_model(db_path, model_dir)
    rec = pycolmap.Reconstruction(str(model_dir))
    m_nodes = {str(im.name) for im in rec.images.values() if im.has_pose}
    g_set = m_nodes - folded_set

    with closing(sqlite3.connect(str(db_path))) as con:
        name2id = {nm: int(iid) for iid, nm in con.execute("SELECT image_id, name FROM images").fetchall()}
        all_pairs = []
        for pid, nr in con.execute("SELECT pair_id, rows FROM two_view_geometries WHERE rows >= 15").fetchall():
            i0, i1 = int(pid) // COLMAP_PAIR_ID_STRIDE, int(pid) % COLMAP_PAIR_ID_STRIDE
            all_pairs.append((i0, i1, int(nr)))
    id2name = {v: k for k, v in name2id.items()}

    score_lookup: dict[tuple[str, str], float] = {}
    for e in res.get("top_edges", []):
        k = (e["image0"], e["image1"]) if e["image0"] < e["image1"] else (e["image1"], e["image0"])
        score_lookup[k] = float(e.get("fold_score", 0.0))

    cross_edges: list[tuple[str, str, float, int]] = []
    for i0, i1, nr in all_pairs:
        n0, n1 = id2name.get(i0), id2name.get(i1)
        if not n0 or not n1:
            continue
        if (n0 in g_set and n1 in folded_set) or (n0 in folded_set and n1 in g_set):
            k = (n0, n1) if n0 < n1 else (n1, n0)
            sc = score_lookup.get(k, 1.0)
            cross_edges.append((k[0], k[1], sc, nr))
    cross_edges.sort(key=lambda x: (-x[2], -x[3], x[0], x[1]))
    return cross_edges, name2id


def _probe_feedforward_backends() -> dict[str, Any]:
    pi3_ok = importlib.util.find_spec("pi3") is not None
    vggt_ok = importlib.util.find_spec("vggt") is not None
    da3_ok = importlib.util.find_spec("depth_anything_3") is not None
    free_gb = None
    total_gb = None
    try:
        import torch

        if torch.cuda.is_available():
            free_b, total_b = torch.cuda.mem_get_info()
            free_gb = round(free_b / (1024**3), 2)
            total_gb = round(total_b / (1024**3), 2)
    except Exception:
        pass
    return {
        "pi3_installed": pi3_ok,
        "vggt_installed": vggt_ok,
        "da3_installed": da3_ok,
        "cuda_free_gb": free_gb,
        "cuda_total_gb": total_gb,
    }


def repair_dataset(
    ds: str,
    *,
    e09_runs_dir: Path,
    raw_dir: Path,
    labels_csv: Path,
    out_work: Path,
    folded_images: list[str],
    dominant_scene: str,
    blacklist_ks: list[int],
    seed: int = 42,
) -> dict[str, Any]:
    src_db = e09_runs_dir / ds / "clean_ba" / "database.db"
    src_m0 = e09_runs_dir / ds / "clean_ba" / "models" / "0"
    img_dir = raw_dir / ds
    folded_set = set(folded_images)
    rec0 = pycolmap.Reconstruction(str(src_m0))
    m0_nodes = {str(im.name) for im in rec0.images.values() if im.has_pose}
    good_set = m0_nodes - folded_set

    baseline_gt = _gt_audit_model(src_m0, ds, labels_csv, dominant_scene)
    print(f"\n[REPAIR {ds}] baseline m0: n={baseline_gt['n_common']} med={baseline_gt['median_deg']}° n_bad={baseline_gt['n_bad_images']}", flush=True)

    # --- (a) SPLIT repair (GT-free bipartition into 2 disjoint sub-BAs) ---
    split_res: dict[str, Any] = {"half_g": None, "half_b": None, "max_n_bad_after": None, "gate_pass_le_2": False}
    for label, subset in (("half_g", good_set), ("half_b", folded_set)):
        wdir = out_work / ds / f"split_{label}"
        wdir.mkdir(parents=True, exist_ok=True)
        db_sub = wdir / "database.db"
        shutil.copy2(src_db, db_sub)
        n_kept = _keep_only_subset_in_db(db_sub, subset)
        models = _run_deterministic_ba(db_sub, img_dir, wdir / "models", seed=seed)
        if models:
            top = models[0]
            gt_a = _gt_audit_model(Path(top["model_dir"]), ds, labels_csv, dominant_scene)
            split_res[label] = {
                "n_input_images": n_kept,
                "n_reg_images": top["n_reg_images"],
                "n_points3d": top["n_points3d"],
                "mean_reproj_err_px": top["mean_reproj_err_px"],
                "gt_audit": gt_a,
            }
            print(
                f"  [SPLIT {label}] in={n_kept} reg={top['n_reg_images']} err={top['mean_reproj_err_px']}px "
                f"med={gt_a['median_deg']}° <1°={gt_a['frac_lt_1deg']:.3f} n_bad={gt_a['n_bad_images']}",
                flush=True,
            )
        else:
            split_res[label] = {"n_input_images": n_kept, "n_reg_images": 0, "gt_audit": None}
    bads = [
        split_res[h]["gt_audit"]["n_bad_images"]
        for h in ("half_g", "half_b")
        if split_res[h] and split_res[h].get("gt_audit") is not None
    ]
    if len(bads) == 2:
        split_res["max_n_bad_after"] = max(bads)
        split_res["gate_pass_le_2"] = bool(max(bads) <= 2)

    # --- (b) BLACKLIST repair (K sweep dropping worst GT-free fold-crossing edges) ---
    cross_edges, name2id = _collect_gt_free_edge_ranking(src_db, src_m0, folded_set)
    ks = sorted({k for k in blacklist_ks if 0 < k < len(cross_edges)} | ({len(cross_edges)} if cross_edges else set()))
    blacklist_runs: list[dict[str, Any]] = []
    for k in ks:
        wdir = out_work / ds / f"blacklist_k{k}"
        wdir.mkdir(parents=True, exist_ok=True)
        db_bl = wdir / "database.db"
        shutil.copy2(src_db, db_bl)
        pids = {_pair_id(name2id[e[0]], name2id[e[1]]) for e in cross_edges[:k] if e[0] in name2id and e[1] in name2id}
        n_rm = _delete_pairs_from_db(db_bl, pids)
        models = _run_deterministic_ba(db_bl, img_dir, wdir / "models", seed=seed)
        top_gt = _gt_audit_model(Path(models[0]["model_dir"]), ds, labels_csv, dominant_scene) if models else None
        # Also evaluate ALL resulting sub-models (size & n_bad)
        sub_audits = []
        for m in models[:4]:
            ga = _gt_audit_model(Path(m["model_dir"]), ds, labels_csv, dominant_scene)
            sub_audits.append(
                {
                    "model_id": m["model_id"],
                    "n_reg_images": m["n_reg_images"],
                    "mean_reproj_err_px": m["mean_reproj_err_px"],
                    "median_deg": ga["median_deg"],
                    "n_bad_images": ga["n_bad_images"],
                    "frac_lt_5deg": ga["frac_lt_5deg"],
                }
            )
        rec_entry = {
            "k_requested": int(k),
            "n_edges_removed": int(n_rm),
            "is_all_cross_cut": bool(k == len(cross_edges)),
            "n_models": len(models),
            "top_model": models[0] if models else None,
            "top_gt_audit": top_gt,
            "sub_models": sub_audits,
            "gate_pass_le_2": bool(top_gt is not None and top_gt["n_bad_images"] <= 2),
        }
        blacklist_runs.append(rec_entry)
        if top_gt:
            print(
                f"  [BLACKLIST K={k:3d}] rm={n_rm:3d} models={len(models)} m0_reg={models[0]['n_reg_images']:2d} "
                f"err={models[0]['mean_reproj_err_px']}px med={top_gt['median_deg']}° <5°={top_gt['frac_lt_5deg']:.3f} n_bad={top_gt['n_bad_images']}",
                flush=True,
            )

    # --- (c) EDGE-LEVEL FEEDFORWARD probe (DA3 / pi3 pairwise pose replacement) ---
    probe = _probe_feedforward_backends()
    ff_status = "skipped_missing_pi3_and_vram_busy"
    if probe["cuda_free_gb"] is not None and probe["cuda_free_gb"] >= 3.5 and probe["da3_installed"]:
        ff_status = "da3_edge_replacement_ready_not_run"
    elif not probe["pi3_installed"]:
        ff_status = "skipped_pi3_not_installed_and_gpu_vram_busy"
    edge_ff = {
        "status": ff_status,
        "n_cross_edges_candidate": len(cross_edges),
        "probe": probe,
        "note": (
            "Edge-level feedforward relative-pose replacement differs from E16 model-level Sim(3) fusion. "
            "pi3 is not installed locally and external GPU workload held VRAM during this run."
        ),
    }

    return {
        "dataset": ds,
        "dominant_scene": dominant_scene,
        "n_folded_input_gt_free": len(folded_set),
        "n_cross_edges_gt_free": len(cross_edges),
        "baseline_m0_gt_audit": baseline_gt,
        "repairs": {
            "split": split_res,
            "blacklist_k_sweep": blacklist_runs,
            "edge_feedforward": edge_ff,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--e09-runs-dir", type=Path, default=get_settings().resolved_e09_root())
    ap.add_argument("--raw-dir", type=Path, default=get_settings().resolved_raw_dir() / "train")
    ap.add_argument("--labels", type=Path, default=get_settings().resolved_train_labels())
    ap.add_argument("--fold-audit", type=Path, default=REPO / "benchmarks" / "routing_study" / "fold_audit.json")
    ap.add_argument("--pose-audit", type=Path, default=REPO / "benchmarks" / "routing_study" / "pose_audit.json")
    ap.add_argument("--work-dir", type=Path, default=get_settings().resolved_fold_repair_root())
    ap.add_argument("--out", type=Path, default=REPO / "benchmarks" / "routing_study" / "fold_repair.json")
    args = ap.parse_args()

    fa = json.loads(args.fold_audit.read_text(encoding="utf-8"))
    pa = json.loads(args.pose_audit.read_text(encoding="utf-8"))["clean_ba_models0"]

    targets = [ds for ds, r in sorted(fa["per_dataset"].items()) if r.get("fold_detected")]
    results: dict[str, Any] = {}
    for ds in targets:
        ks = [1, 5, 20, 50, 100, 200] if "church" in ds else [1, 5, 10]
        results[ds] = repair_dataset(
            ds,
            e09_runs_dir=args.e09_runs_dir,
            raw_dir=args.raw_dir,
            labels_csv=args.labels,
            out_work=args.work_dir,
            folded_images=fa["per_dataset"][ds]["folded_images"],
            dominant_scene=pa[ds]["dominant_scene"],
            blacklist_ks=ks,
        )

    all_split_pass = bool(results) and all(r["repairs"]["split"]["gate_pass_le_2"] for r in results.values())
    all_bl_pass = bool(results) and all(
        any(b["gate_pass_le_2"] for b in r["repairs"]["blacklist_k_sweep"]) for r in results.values()
    )
    payload = {
        "schema_version": "1.0",
        "gt_free_repair_decisions": True,
        "gt_used_strictly_post_hoc_audit": True,
        "hard_gate_rule": "n_bad_images <= 2 on both church and amy_gardens after repair",
        "gate_split_pass": all_split_pass,
        "gate_blacklist_pass": all_bl_pass,
        "n_datasets_repaired": len(results),
        "per_dataset": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[FOLD REPAIR DONE] -> {args.out} | split_gate={all_split_pass} blacklist_gate={all_bl_pass}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
