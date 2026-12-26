#!/usr/bin/env python
"""Thin CLI wrapper for E30: Loop-Triggered Surgical Disambiguation."""
from __future__ import annotations

from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from research.studies.e30_loop_triggered_dpp import main

if __name__ == "__main__":
    raise SystemExit(main())
