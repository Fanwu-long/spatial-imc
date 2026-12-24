"""Thin CLI wrapper delegating to ``spatial_imc.studies.e21_eth3d_ood``."""
from __future__ import annotations

from pathlib import Path
import sys

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from spatial_imc.studies.e21_eth3d_ood import COLLECTIONS, _qvec_to_rotmat, main  # noqa: E402

__all__ = ['COLLECTIONS', '_qvec_to_rotmat', 'main']

if __name__ == "__main__":
    raise SystemExit(main())
