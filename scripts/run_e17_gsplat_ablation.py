"""Thin CLI wrapper delegating to ``research.studies.e17_gsplat_ablation``."""
from __future__ import annotations

from pathlib import Path
import sys

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from research.studies.e17_gsplat_ablation import _train_single_run, main  # noqa: E402

__all__ = ["_train_single_run", "main"]

if __name__ == "__main__":
    raise SystemExit(main())
