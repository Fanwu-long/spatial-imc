"""Thin CLI wrapper delegating to ``research.reporting.viser_fold_viewer``."""
from __future__ import annotations

from pathlib import Path
import sys

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from research.reporting.viser_fold_viewer import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
