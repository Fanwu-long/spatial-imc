"""Thin CLI wrapper delegating to ``spatial_imc.studies.routing_study``."""
from __future__ import annotations

from pathlib import Path
import sys

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from spatial_imc.studies.routing_study import compute_threshold_lodo, load_edges, main  # noqa: E402

__all__ = ['compute_threshold_lodo', 'load_edges', 'main']

if __name__ == "__main__":
    raise SystemExit(main())
