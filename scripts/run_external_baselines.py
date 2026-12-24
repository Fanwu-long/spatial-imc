"""Thin CLI wrapper delegating to ``spatial_imc.studies.external_baselines``."""
from __future__ import annotations

from pathlib import Path
import sys

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from spatial_imc.studies.external_baselines import apply_sim3_to_w2c, build_padded_pil_batch, run_glomap_on_db, main  # noqa: E402

__all__ = ['apply_sim3_to_w2c', 'build_padded_pil_batch', 'run_glomap_on_db', 'main']

if __name__ == "__main__":
    raise SystemExit(main())
