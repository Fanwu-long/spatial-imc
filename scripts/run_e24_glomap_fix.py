"""Thin CLI wrapper to audit & rerun both GLOMAP variants on E24 -> benchmarks/routing_study/e24_glomap_fix.json."""
from __future__ import annotations

from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research.studies.e24_glomap_fix import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
