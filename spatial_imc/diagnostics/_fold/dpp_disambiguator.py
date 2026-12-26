"""Zero-shot Doppelgangers++ surgical edge disambiguator (lazy-imported).

Used as Stage 2 of Loop-Triggered Surgical Disambiguation:
  1. Stage 1 CPU rotation-loop detector (~0.1-2s) flags folded BA sub-models.
  2. Stage 2 evaluates Doppelgangers++ (``checkpoint-dg+visym.pth``) strictly on
     verified two-view edges incident to flagged sub-model views, removing
     doppelganger false-positive pairs (``p_positive < threshold``) before
     re-running deterministic COLMAP BA.

All torch / dust3r / mast3r imports stay strictly lazy so lightweight web-only
installs pass import contracts without GPU dependencies.
"""
from __future__ import annotations

from collections.abc import Iterable
from contextlib import closing
from pathlib import Path
import shutil
import sqlite3
import sys
import time
from typing import Any

import numpy as np

from spatial_imc.diagnostics._fold.constants import COLMAP_PAIR_ID_STRIDE


def _vote_symmetric_prob(pred1: np.ndarray, pred2: np.ndarray) -> float:
    """Official Doppelgangers++ symmetric vote aggregation (colmap_usage.py L90-L100)."""
    # Numerically stable 2-class softmax over axis=1
    def _softmax2(x: np.ndarray) -> np.ndarray:
        z = x - np.max(x, axis=1, keepdims=True)
        ez = np.exp(z)
        return ez / np.sum(ez, axis=1, keepdims=True)

    s1 = _softmax2(np.asarray(pred1, dtype=np.float64))
    s2 = _softmax2(np.asarray(pred2, dtype=np.float64))
    vote_0 = int(np.sum(s1[:, 0] > s1[:, 1])) + int(np.sum(s2[:, 0] > s2[:, 1]))
    vote_1 = int(np.sum(s1[:, 1] > s1[:, 0])) + int(np.sum(s2[:, 1] > s2[:, 0]))
    if vote_1 > vote_0:
        return float(np.max((s1[:, 1], s2[:, 1])))
    if vote_1 < vote_0:
        return float(np.min((s1[:, 1], s2[:, 1])))
    return float(np.mean((s1[:, 1], s2[:, 1])))


class DoppelgangersPPDisambiguator:
    """Lazy-loaded Doppelgangers++ pair classifier (``PatchEmbedDust3R``, BF16)."""

    def __init__(
        self,
        *,
        dpp_src_path: Path | None = None,
        dpp_ckpt_path: Path | None = None,
        image_size: int = 512,
        batch_size: int = 16,
        device: str = "cuda",
    ) -> None:
        self.dpp_src_path = Path(dpp_src_path) if dpp_src_path is not None else None
        self.dpp_ckpt_path = Path(dpp_ckpt_path) if dpp_ckpt_path is not None else None
        self.image_size = int(image_size)
        self.batch_size = max(1, int(batch_size))
        self.device = str(device)
        self._model: Any = None

    def is_available(self) -> bool:
        return self.unavailable_reason() is None

    def unavailable_reason(self) -> str | None:
        if self.dpp_src_path is None or not self.dpp_src_path.is_dir():
            return f"Doppelgangers++ source directory missing ({self.dpp_src_path})"
        if self.dpp_ckpt_path is None or not self.dpp_ckpt_path.is_file():
            return f"Doppelgangers++ checkpoint missing ({self.dpp_ckpt_path})"
        try:
            import torch  # noqa: F401
        except Exception as exc:
            return f"torch unavailable ({exc})"
        return None

    def _ensure_loaded(self) -> Any:
        if self._model is not None:
            return self._model
        reason = self.unavailable_reason()
        if reason is not None:
            raise RuntimeError(reason)
        assert self.dpp_src_path is not None and self.dpp_ckpt_path is not None
        for p in (
            self.dpp_src_path,
            self.dpp_src_path / "dust3r",
            self.dpp_src_path / "dust3r" / "croco",
        ):
            sp = str(p)
            if p.is_dir() and sp not in sys.path:
                sys.path.insert(0, sp)

        import torch
        from mast3r.model import AsymmetricMASt3R

        # PatchEmbedDust3R handles mixed portrait/landscape pairs cleanly with 0 missing/unexpected keys.
        model = AsymmetricMASt3R(
            pos_embed="RoPE100",
            patch_embed_cls="PatchEmbedDust3R",
            img_size=(self.image_size, self.image_size),
            head_type="catmlp+dpt",
            head_type_dg="transformer",
            output_mode="pts3d+desc24",
            output_mode_dg="dg_score",
            depth_mode=("exp", -np.inf, np.inf),
            conf_mode=("exp", 1, np.inf),
            enc_embed_dim=1024,
            enc_depth=24,
            enc_num_heads=16,
            dec_embed_dim=768,
            dec_depth=12,
            dec_num_heads=12,
            two_confs=True,
            desc_conf_mode=("exp", 0, np.inf),
            add_dg_pred_head=True,
            freeze=["mask", "encoder", "decoder", "head"],
        )
        ckpt = torch.load(str(self.dpp_ckpt_path), map_location="cpu", weights_only=False)
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        model.load_state_dict(state, strict=True)
        dev = self.device if (self.device == "cpu" or torch.cuda.is_available()) else "cpu"
        model = model.to(dev).eval()
        self._model = model
        self._active_device = dev
        return model

    def unload(self) -> None:
        if self._model is not None:
            self._model = None
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    def score_pairs(
        self,
        image_dir: Path,
        pairs: Iterable[tuple[str, str]],
    ) -> tuple[dict[tuple[str, str], float], float]:
        """Score image pairs; returns ``({(u, v): p_positive}, elapsed_seconds)``."""
        norm_pairs = sorted({(a, b) if a < b else (b, a) for a, b in pairs if a != b})
        if not norm_pairs:
            return {}, 0.0

        model = self._ensure_loaded()
        import torch
        from dust3r.utils.image import load_images

        t0 = time.perf_counter()
        unique_names = sorted({n for pair in norm_pairs for n in pair})
        paths = [str(image_dir / n) for n in unique_names]
        loaded = load_images(paths, size=self.image_size, verbose=False)
        img_by_name: dict[str, dict[str, Any]] = dict(zip(unique_names, loaded))

        # Group pairs by (shape0, shape1) so batched forward passes have uniform tensor shapes
        by_shape: dict[tuple[tuple[int, ...], tuple[int, ...]], list[tuple[str, str]]] = {}
        for u, v in norm_pairs:
            su = tuple(int(x) for x in img_by_name[u]["img"].shape)
            sv = tuple(int(x) for x in img_by_name[v]["img"].shape)
            by_shape.setdefault((su, sv), []).append((u, v))

        probs: dict[tuple[str, str], float] = {}
        dev = self._active_device
        use_bf16 = dev.startswith("cuda") and torch.cuda.is_bf16_supported()
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if use_bf16
            else torch.amp.autocast("cpu", enabled=False)
        )

        def _forward_logits(v1_list: list[dict[str, Any]], v2_list: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
            v1 = {
                "img": torch.cat([d["img"] for d in v1_list], dim=0).to(dev, non_blocking=True),
                "true_shape": torch.from_numpy(np.concatenate([d["true_shape"] for d in v1_list], axis=0)),
                "idx": [int(d["idx"]) for d in v1_list],
                "instance": [str(d["instance"]) for d in v1_list],
            }
            v2 = {
                "img": torch.cat([d["img"] for d in v2_list], dim=0).to(dev, non_blocking=True),
                "true_shape": torch.from_numpy(np.concatenate([d["true_shape"] for d in v2_list], axis=0)),
                "idx": [int(d["idx"]) for d in v2_list],
                "instance": [str(d["instance"]) for d in v2_list],
            }
            _, _, p1, p2 = model(v1, v2)
            return p1.detach().float().cpu().numpy(), p2.detach().float().cpu().numpy()

        bs = min(self.batch_size, 2)
        with torch.no_grad(), amp_ctx:
            for (su, sv), plist in by_shape.items():
                for start in range(0, len(plist), bs):
                    chunk = plist[start : start + bs]
                    fwd_v1 = [img_by_name[u] for u, _ in chunk]
                    fwd_v2 = [img_by_name[v] for _, v in chunk]
                    rev_v1 = [img_by_name[v] for _, v in chunk]
                    rev_v2 = [img_by_name[u] for u, _ in chunk]
                    if su == sv:
                        # Combine forward & reverse into one uniform batch (<=4 pairs -> ~5 GB VRAM, zero spill)
                        p1_np, p2_np = _forward_logits(fwd_v1 + rev_v1, fwd_v2 + rev_v2)
                        k = len(chunk)
                        for idx, (u, v) in enumerate(chunk):
                            lp1 = np.stack([p1_np[idx], p1_np[k + idx]], axis=0)
                            lp2 = np.stack([p2_np[idx], p2_np[k + idx]], axis=0)
                            probs[(u, v)] = round(_vote_symmetric_prob(lp1, lp2), 6)
                    else:
                        fp1_np, fp2_np = _forward_logits(fwd_v1, fwd_v2)
                        rp1_np, rp2_np = _forward_logits(rev_v1, rev_v2)
                        for idx, (u, v) in enumerate(chunk):
                            lp1 = np.stack([fp1_np[idx], rp1_np[idx]], axis=0)
                            lp2 = np.stack([fp2_np[idx], rp2_np[idx]], axis=0)
                            probs[(u, v)] = round(_vote_symmetric_prob(lp1, lp2), 6)
                if dev.startswith("cuda"):
                    torch.cuda.empty_cache()

        elapsed = time.perf_counter() - t0
        return probs, round(elapsed, 3)


def collect_verified_pairs(
    db_path: Path,
    *,
    node_subset: set[str] | None = None,
) -> list[tuple[str, str]]:
    """Collect sorted verified edges ``(u, v)`` from a COLMAP SQLite database.

    When ``node_subset`` is provided, returns strictly verified edges with both
    endpoints inside ``node_subset`` (for surgical Stage-2 disambiguation on a
    flagged folded sub-model).
    """
    pairs: set[tuple[str, str]] = set()
    with closing(sqlite3.connect(str(db_path))) as con:
        id_to_name = {int(i): str(n) for i, n in con.execute("SELECT image_id, name FROM images").fetchall()}
        for (pid, rows) in con.execute("SELECT pair_id, rows FROM two_view_geometries").fetchall():
            if int(rows or 0) <= 0:
                continue
            pid_i = int(pid)
            n0 = id_to_name.get(pid_i // COLMAP_PAIR_ID_STRIDE)
            n1 = id_to_name.get(pid_i % COLMAP_PAIR_ID_STRIDE)
            if not n0 or not n1 or n0 == n1:
                continue
            if node_subset is not None and (n0 not in node_subset or n1 not in node_subset):
                continue
            pairs.add((n0, n1) if n0 < n1 else (n1, n0))
    return sorted(pairs)


def filter_db_by_pair_probs(
    source_db: Path,
    dest_db: Path,
    pair_probs: dict[tuple[str, str], float],
    *,
    threshold: float = 0.5,
) -> int:
    """Copy a COLMAP DB and delete verified edges scored ``p_positive < threshold``."""
    dest_db.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_db, dest_db)
    drop_set = {
        (u, v) if u < v else (v, u)
        for (u, v), p in pair_probs.items()
        if float(p) < float(threshold)
    }
    if not drop_set:
        return 0
    removed = 0
    with closing(sqlite3.connect(str(dest_db))) as con:
        id_to_name = {int(i): str(n) for i, n in con.execute("SELECT image_id, name FROM images").fetchall()}
        drop_pids: list[tuple[int]] = []
        for (pid,) in con.execute("SELECT pair_id FROM two_view_geometries").fetchall():
            pid_i = int(pid)
            n0 = id_to_name.get(pid_i // COLMAP_PAIR_ID_STRIDE)
            n1 = id_to_name.get(pid_i % COLMAP_PAIR_ID_STRIDE)
            if not n0 or not n1:
                continue
            ek = (n0, n1) if n0 < n1 else (n1, n0)
            if ek in drop_set:
                drop_pids.append((pid_i,))
        if drop_pids:
            con.executemany("DELETE FROM two_view_geometries WHERE pair_id = ?", drop_pids)
            con.executemany("DELETE FROM matches WHERE pair_id = ?", drop_pids)
            con.commit()
            removed = len(drop_pids)
    return removed
