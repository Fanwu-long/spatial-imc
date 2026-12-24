"""Thin CLI wrapper delegating to ``spatial_imc.diagnostics.detect_fold_runner``."""
from __future__ import annotations

from pathlib import Path
import sys

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from spatial_imc.diagnostics.detect_fold_runner import normalized_cut_fold_bipartition, main  # noqa: E402

__all__ = ['normalized_cut_fold_bipartition', 'main']

if __name__ == "__main__":
    raise SystemExit(main())
