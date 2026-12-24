"""Thin CLI wrapper delegating to ``spatial_imc.reporting.report_figures``."""
from __future__ import annotations

from pathlib import Path
import sys

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from spatial_imc.reporting.report_figures import main, write_macros, fig_main, fig_fold_method  # noqa: E402

__all__ = ['main', 'write_macros', 'fig_main', 'fig_fold_method']

if __name__ == "__main__":
    raise SystemExit(main())
