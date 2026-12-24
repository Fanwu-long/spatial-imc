"""Thin CLI wrapper delegating to ``research.studies.ba_variance``."""
from __future__ import annotations

from pathlib import Path
import sys

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from research.studies.ba_variance import COLMAP_PAIR_ID_STRIDE, main  # noqa: E402

__all__ = ["COLMAP_PAIR_ID_STRIDE", "main"]

if __name__ == "__main__":
    raise SystemExit(main())
