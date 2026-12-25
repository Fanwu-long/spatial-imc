"""Thin CLI wrapper for E28 pre-registered Partition-First Router v2 & OOD-Safe Pruner study."""
from __future__ import annotations

from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research.studies.e28_partition_first_router_v2 import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
