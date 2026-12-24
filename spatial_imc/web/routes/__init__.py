"""FastAPI route builders for benchmarks/diagnostics and reconstruction jobs."""
from __future__ import annotations

from spatial_imc.web.routes.benchmarks import PAPER_CATALOG, build_benchmarks_router
from spatial_imc.web.routes.jobs import build_jobs_router

__all__ = ["PAPER_CATALOG", "build_benchmarks_router", "build_jobs_router"]
