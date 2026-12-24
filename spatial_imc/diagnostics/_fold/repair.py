"""GT-free fold repair operators: cross-cut blacklisting and split-BA."""
from __future__ import annotations

from collections.abc import Iterable
from contextlib import closing
from pathlib import Path
import shutil
import sqlite3

from spatial_imc.diagnostics._fold.constants import COLMAP_PAIR_ID_STRIDE

def blacklist_cross_cut_edges(
    source_db: Path,
    dest_db: Path,
    folded_images: Iterable[str],
    good_images: Iterable[str],
) -> int:
    """Copy a COLMAP SQLite DB and remove all verified edges crossing ``good <-> folded``."""
    return blacklist_cross_cut_pairs_multi(source_db, dest_db, [(set(good_images), set(folded_images))])


def blacklist_cross_cut_pairs_multi(
    source_db: Path,
    dest_db: Path,
    cuts: Iterable[tuple[set[str], set[str]]],
) -> int:
    """Copy a COLMAP SQLite DB and remove all verified edges crossing any ``(good, folded)`` cut."""
    cut_list = [(set(g), set(b)) for g, b in cuts if g and b]
    dest_db.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_db, dest_db)
    if not cut_list:
        return 0
    removed = 0
    with closing(sqlite3.connect(str(dest_db))) as con:
        id_to_name = dict(con.execute("SELECT image_id, name FROM images").fetchall())
        drop_pids: list[int] = []
        for (pid,) in con.execute("SELECT pair_id FROM two_view_geometries").fetchall():
            pid_i = int(pid)
            n0 = id_to_name.get(pid_i // COLMAP_PAIR_ID_STRIDE)
            n1 = id_to_name.get(pid_i % COLMAP_PAIR_ID_STRIDE)
            if not n0 or not n1:
                continue
            if any((n0 in g and n1 in b) or (n1 in g and n0 in b) for g, b in cut_list):
                drop_pids.append(pid_i)
        if drop_pids:
            con.executemany("DELETE FROM two_view_geometries WHERE pair_id = ?", [(p,) for p in drop_pids])
            con.executemany("DELETE FROM matches WHERE pair_id = ?", [(p,) for p in drop_pids])
            con.commit()
            removed = len(drop_pids)
    return removed


def run_deterministic_ba(
    db_path: Path,
    scene_dir: Path,
    models_out_dir: Path,
    *,
    num_threads: int = 1,
    seed: int = 42,
) -> int:
    """Run deterministic COLMAP incremental mapping and write sub-models to ``models_out_dir``."""
    import pycolmap

    if models_out_dir.exists():
        shutil.rmtree(models_out_dir, ignore_errors=True)
    models_out_dir.mkdir(parents=True, exist_ok=True)
    opts = pycolmap.IncrementalPipelineOptions()
    opts.num_threads = int(num_threads)
    if hasattr(opts, "random_seed"):
        opts.random_seed = int(seed)
    recs = pycolmap.incremental_mapping(str(db_path), str(scene_dir), str(models_out_dir), options=opts)
    for k, rec in recs.items():
        out_m = models_out_dir / str(k)
        out_m.mkdir(parents=True, exist_ok=True)
        rec.write(str(out_m))
    return len(recs)


def repair_fold_blacklist_all(
    source_db: Path,
    scene_dir: Path,
    out_dir: Path,
    cuts: Iterable[tuple[set[str], set[str]]],
    *,
    num_threads: int = 1,
    seed: int = 42,
) -> tuple[Path, int, int]:
    """Repair detected fold(s) by blacklisting all cross-cut edges and re-running deterministic BA."""
    rep_db = out_dir / "database.db"
    rep_models = out_dir / "models"
    n_removed = blacklist_cross_cut_pairs_multi(source_db, rep_db, cuts)
    n_models = run_deterministic_ba(rep_db, scene_dir, rep_models, num_threads=num_threads, seed=seed)
    return rep_models, n_removed, n_models


def blacklist_fold_supporting_cross_cut_edges(
    source_db: Path,
    dest_db: Path,
    cuts: Iterable[tuple[set[str], set[str]]],
    edge_ba_vs_e_deg: dict[tuple[str, str], float],
    *,
    preserve_opposing_min_deg: float = 90.0,
) -> tuple[int, int]:
    """Copy a COLMAP DB and delete ONLY fold-supporting cross-cut edges (``ang(BA, E) < 90 deg``).

    In a 180-degree folded BA sub-model, cross-cut edges whose two-view Essential matrix
    agrees with the folded BA pose (``ang < 90 deg``) are the doppelganger edges that caused
    the fold, whereas cross-cut edges with ``ang >= 90 deg`` oppose the fold and act as true
    geometric bridges. Returns ``(n_removed, n_preserved_bridges)``.
    """
    cut_list = [(set(g), set(b)) for g, b in cuts if g and b]
    dest_db.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_db, dest_db)
    if not cut_list:
        return 0, 0
    removed = 0
    preserved = 0
    with closing(sqlite3.connect(str(dest_db))) as con:
        id_to_name = dict(con.execute("SELECT image_id, name FROM images").fetchall())
        drop_pids: list[int] = []
        for (pid,) in con.execute("SELECT pair_id FROM two_view_geometries").fetchall():
            pid_i = int(pid)
            n0 = id_to_name.get(pid_i // COLMAP_PAIR_ID_STRIDE)
            n1 = id_to_name.get(pid_i % COLMAP_PAIR_ID_STRIDE)
            if not n0 or not n1:
                continue
            if any((n0 in g and n1 in b) or (n1 in g and n0 in b) for g, b in cut_list):
                ek = (n0, n1) if n0 < n1 else (n1, n0)
                ang = edge_ba_vs_e_deg.get(ek)
                if ang is not None and float(ang) >= float(preserve_opposing_min_deg):
                    preserved += 1
                else:
                    drop_pids.append(pid_i)
        if drop_pids:
            con.executemany("DELETE FROM two_view_geometries WHERE pair_id = ?", [(p,) for p in drop_pids])
            con.executemany("DELETE FROM matches WHERE pair_id = ?", [(p,) for p in drop_pids])
            con.commit()
            removed = len(drop_pids)
    return removed, preserved


def repair_fold_blacklist_supporting(
    source_db: Path,
    scene_dir: Path,
    out_dir: Path,
    cuts: Iterable[tuple[set[str], set[str]]],
    edge_ba_vs_e_deg: dict[tuple[str, str], float],
    *,
    preserve_opposing_min_deg: float = 90.0,
    num_threads: int = 1,
    seed: int = 42,
) -> tuple[Path, int, int, int]:
    """Repair fold(s) by deleting fold-supporting cross-cut edges (<90 deg) while keeping opposing bridges (>=90 deg)."""
    rep_db = out_dir / "database.db"
    rep_models = out_dir / "models"
    n_removed, n_preserved = blacklist_fold_supporting_cross_cut_edges(
        source_db,
        rep_db,
        cuts,
        edge_ba_vs_e_deg,
        preserve_opposing_min_deg=preserve_opposing_min_deg,
    )
    n_models = run_deterministic_ba(rep_db, scene_dir, rep_models, num_threads=num_threads, seed=seed)
    return rep_models, n_removed, n_preserved, n_models


def repair_fold_split(
    source_db: Path,
    scene_dir: Path,
    out_dir: Path,
    good_images: Iterable[str],
    folded_images: Iterable[str],
    *,
    num_threads: int = 1,
    seed: int = 42,
) -> dict[str, Path]:
    """Repair a fold by running two disjoint deterministic sub-BAs on ``good`` and ``folded`` halves."""
    out_dirs: dict[str, Path] = {}
    for label, subset in (("half_g", set(good_images)), ("half_b", set(folded_images))):
        sub_root = out_dir / f"split_{label}"
        sub_db = sub_root / "database.db"
        sub_root.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_db, sub_db)
        with closing(sqlite3.connect(str(sub_db))) as con:
            id_to_name = dict(con.execute("SELECT image_id, name FROM images").fetchall())
            drop_pids = []
            for (pid,) in con.execute("SELECT pair_id FROM two_view_geometries").fetchall():
                pid_i = int(pid)
                n0 = id_to_name.get(pid_i // COLMAP_PAIR_ID_STRIDE)
                n1 = id_to_name.get(pid_i % COLMAP_PAIR_ID_STRIDE)
                if n0 not in subset or n1 not in subset:
                    drop_pids.append((pid_i,))
            if drop_pids:
                con.executemany("DELETE FROM two_view_geometries WHERE pair_id = ?", drop_pids)
                con.executemany("DELETE FROM matches WHERE pair_id = ?", drop_pids)
                con.commit()
        sub_models = sub_root / "models"
        run_deterministic_ba(sub_db, scene_dir, sub_models, num_threads=num_threads, seed=seed)
        out_dirs[label] = sub_models
    return out_dirs
