"""GT-free dataset-level BA collapse criterion and end-to-end fold-guarded Clean BA runner."""
from __future__ import annotations

import logging
from pathlib import Path

from spatial_imc.diagnostics._fold.constants import (
    DEFAULT_COLLAPSE_CRITERION,
    BACollapseStats,
    CollapseCriterion,
    FoldGuardSummary,
)
from spatial_imc.diagnostics._fold.ncut import detect_fold_for_model
from spatial_imc.diagnostics._fold.repair import repair_fold_blacklist_all

_LOG = logging.getLogger(__name__)

def evaluate_dataset_ba_collapse(
    *,
    total_images: int,
    registered_images: int,
    num_models: int,
    largest_model_images: int,
    largest_model_sparse_pts: int,
    total_sparse_pts: int,
    criterion: CollapseCriterion | None = None,
) -> BACollapseStats:
    """Pure numeric evaluator for the pre-registered GT-free BA collapse criterion."""
    crit = criterion or DEFAULT_COLLAPSE_CRITERION
    denom = float(max(1, int(total_images)))
    reg_ratio = float(registered_images) / denom if total_images > 0 else 0.0
    largest_share = float(largest_model_images) / denom if total_images > 0 else 0.0

    reasons: list[str] = []
    if reg_ratio < float(crit.min_dataset_reg_ratio):
        reasons.append(f"dataset_ba_reg_ratio={reg_ratio:.4f} < {crit.min_dataset_reg_ratio:.2f}")
    if int(largest_model_sparse_pts) < int(crit.min_largest_model_sparse_pts):
        reasons.append(
            f"largest_model_sparse_pts={int(largest_model_sparse_pts)} < {int(crit.min_largest_model_sparse_pts)}"
        )
    if reg_ratio < float(crit.partial_reg_ratio_ceil) and largest_share < float(
        crit.min_largest_model_share_when_partial
    ):
        reasons.append(
            f"partial_fragmented(reg_ratio={reg_ratio:.4f} < {crit.partial_reg_ratio_ceil:.2f} "
            f"& largest_share={largest_share:.4f} < {crit.min_largest_model_share_when_partial:.2f})"
        )

    return BACollapseStats(
        total_images=int(total_images),
        registered_images=int(registered_images),
        dataset_ba_reg_ratio=round(reg_ratio, 4),
        num_models=int(num_models),
        largest_model_images=int(largest_model_images),
        largest_model_share=round(largest_share, 4),
        largest_model_sparse_pts=int(largest_model_sparse_pts),
        total_sparse_pts=int(total_sparse_pts),
        collapse_triggered=bool(reasons),
        trigger_reasons=tuple(reasons),
    )


def compute_ba_collapse_stats(
    models_dir: Path,
    total_images: int,
    *,
    criterion: CollapseCriterion | None = None,
) -> BACollapseStats:
    """Extract observable GT-free BA statistics from COLMAP sub-models and apply collapse criterion."""
    if total_images <= 0 or not models_dir.is_dir():
        return evaluate_dataset_ba_collapse(
            total_images=max(0, int(total_images)),
            registered_images=0,
            num_models=0,
            largest_model_images=0,
            largest_model_sparse_pts=0,
            total_sparse_pts=0,
            criterion=criterion,
        )
    import pycolmap

    registered: set[str] = set()
    num_models = 0
    largest_imgs = 0
    largest_pts = 0
    total_pts = 0
    for sub in sorted(p for p in models_dir.iterdir() if p.is_dir()):
        try:
            rec = pycolmap.Reconstruction(str(sub))
            n_reg = int(rec.num_reg_images())
            if n_reg <= 0:
                continue
            n_pts = int(rec.num_points3D())
            num_models += 1
            total_pts += n_pts
            registered.update(str(img.name) for img in rec.images.values() if img.has_pose)
            if (n_reg, n_pts) > (largest_imgs, largest_pts):
                largest_imgs = n_reg
                largest_pts = n_pts
        except Exception:
            continue

    return evaluate_dataset_ba_collapse(
        total_images=int(total_images),
        registered_images=len(registered),
        num_models=num_models,
        largest_model_images=largest_imgs,
        largest_model_sparse_pts=largest_pts,
        total_sparse_pts=total_pts,
        criterion=criterion,
    )


def compute_dataset_ba_reg_ratio(models_dir: Path, total_images: int) -> float:
    """Backwards-compatible wrapper returning dataset-level BA registration ratio."""
    return compute_ba_collapse_stats(models_dir, total_images).dataset_ba_reg_ratio


def should_fallback_dataset_collapse(
    models_dir: Path,
    total_images: int,
    *,
    min_reg_ratio: float = 0.40,
    criterion: CollapseCriterion | None = None,
) -> tuple[bool, float]:
    """Backwards-compatible wrapper returning ``(collapse_triggered, dataset_ba_reg_ratio)``."""
    crit = criterion or CollapseCriterion(min_dataset_reg_ratio=float(min_reg_ratio))
    stats = compute_ba_collapse_stats(models_dir, total_images, criterion=crit)
    return (stats.collapse_triggered, stats.dataset_ba_reg_ratio)


def run_fold_guarded_clean_ba(
    *,
    clean_db_path: Path,
    models_dir: Path,
    scene_dir: Path,
    work_dir: Path,
    total_images: int,
    num_threads: int = 1,
    seed: int = 42,
    criterion: CollapseCriterion | None = None,
    repair_mode: str = "crosscut",
    dpp_threshold: float = 0.5,
    dpp_src_path: Path | None = None,
    dpp_ckpt_path: Path | None = None,
) -> FoldGuardSummary:
    """Inspect all COLMAP sub-models (>=10 views) for 180-deg folds, repair via K=all or surgical DPP, and check collapse."""
    import pycolmap

    if repair_mode not in ("crosscut", "dpp"):
        raise ValueError(f"repair_mode must be 'crosscut' or 'dpp', got {repair_mode!r}")

    crit = criterion or DEFAULT_COLLAPSE_CRITERION
    stats_before = compute_ba_collapse_stats(models_dir, total_images, criterion=crit)
    sub_models: list[tuple[int, int, Path]] = []
    if models_dir.is_dir():
        for sub in sorted(p for p in models_dir.iterdir() if p.is_dir()):
            try:
                r = pycolmap.Reconstruction(str(sub))
                if r.num_reg_images() >= 10:
                    sub_models.append((int(r.num_reg_images()), int(r.num_points3D()), sub))
            except Exception:
                continue
    sub_models.sort(key=lambda x: (-x[0], -x[1], x[2].name))

    checked: list[str] = []
    flagged: list[str] = []
    cuts: list[tuple[set[str], set[str]]] = []
    v_fold_nodes: set[str] = set()
    n_folded_total = 0

    for _, _, mdir in sub_models:
        checked.append(mdir.name)
        fres = detect_fold_for_model(clean_db_path, mdir, seed=seed)
        if fres.get("fold_detected"):
            flagged.append(mdir.name)
            folded = set(fres.get("folded_images") or [])
            good = set(fres.get("good_images") or (fres.get("spectral") or {}).get("good_images") or [])
            if folded and good:
                cuts.append((good, folded))
                v_fold_nodes.update(good)
                v_fold_nodes.update(folded)
                n_folded_total += len(folded)

    if not cuts:
        return FoldGuardSummary(
            checked_models=tuple(checked),
            flagged_models=tuple(flagged),
            fold_detected=False,
            n_folded_pred=0,
            n_cross_cut_edges_removed=0,
            repaired_models_dir=None,
            ba_collapse_stats=stats_before,
            dataset_ba_reg_ratio=stats_before.dataset_ba_reg_ratio,
            collapse_fallback_triggered=stats_before.collapse_triggered,
            actual_repair_mode="none",
            fallback_reason="",
            repaired_db_path=None,
            warnings=(),
        )

    rep_dir_dpp = work_dir / "fold_repaired_dpp_ba"
    rep_dir_cc = work_dir / "fold_repaired_ba"
    used_dpp = False
    fallback_reason = ""
    fg_warnings: list[str] = []
    repaired_db: Path | None = None

    if repair_mode == "dpp":
        from spatial_imc.config import get_settings
        from spatial_imc.diagnostics._fold.dpp_disambiguator import (
            DoppelgangersPPDisambiguator,
            collect_verified_pairs,
            filter_db_by_pair_probs,
        )
        from spatial_imc.diagnostics._fold.repair import run_deterministic_ba

        settings = get_settings()
        dpp = DoppelgangersPPDisambiguator(
            dpp_src_path=dpp_src_path or settings.dpp_src_path,
            dpp_ckpt_path=dpp_ckpt_path or settings.dpp_ckpt_path,
        )
        if dpp.is_available():
            try:
                surg_pairs = collect_verified_pairs(clean_db_path, node_subset=v_fold_nodes)
                probs, _ = dpp.score_pairs(scene_dir, surg_pairs)
                rep_db = rep_dir_dpp / "database.db"
                rep_models = rep_dir_dpp / "models"
                n_removed = filter_db_by_pair_probs(clean_db_path, rep_db, probs, threshold=float(dpp_threshold))
                run_deterministic_ba(rep_db, scene_dir, rep_models, num_threads=num_threads, seed=seed)
                repaired_db = rep_db
                used_dpp = True
            finally:
                dpp.unload()
        else:
            fallback_reason = dpp.unavailable_reason() or "Doppelgangers++ weights or dependencies unavailable"
            msg = (
                f"Requested fold_repair='dpp' unavailable ({fallback_reason}); "
                "falling back to K=all cross-cut edge blacklisting."
            )
            fg_warnings.append(msg)
            _LOG.warning(msg)

    if not used_dpp:
        rep_models, n_removed, _ = repair_fold_blacklist_all(
            clean_db_path,
            scene_dir,
            rep_dir_cc,
            cuts,
            num_threads=num_threads,
            seed=seed,
        )
        repaired_db = rep_dir_cc / "database.db"

    actual_mode = "dpp" if used_dpp else "crosscut"
    stats_after = compute_ba_collapse_stats(rep_models, total_images, criterion=crit)
    return FoldGuardSummary(
        checked_models=tuple(checked),
        flagged_models=tuple(flagged),
        fold_detected=True,
        n_folded_pred=n_folded_total,
        n_cross_cut_edges_removed=n_removed,
        repaired_models_dir=str(rep_models),
        ba_collapse_stats=stats_after,
        dataset_ba_reg_ratio=stats_after.dataset_ba_reg_ratio,
        collapse_fallback_triggered=stats_after.collapse_triggered,
        actual_repair_mode=actual_mode,
        fallback_reason=fallback_reason,
        repaired_db_path=str(repaired_db) if repaired_db is not None else None,
        warnings=tuple(fg_warnings),
    )
