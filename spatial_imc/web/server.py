"""FastAPI application factory wiring ``auth/``, ``jobs/``, and ``routes/`` modules."""
from __future__ import annotations

from contextlib import asynccontextmanager
import os
from pathlib import Path
import tempfile
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from spatial_imc import __version__
from spatial_imc.config import load_settings
from spatial_imc.web.auth.security import AuthAndRateLimiter, read_upload_limited as _read_upload_limited
from spatial_imc.web.jobs.execution import (
    detect_runtime as _detect_runtime,
    extract_pointcloud_from_model as _extract_pointcloud_from_model,
    find_best_model_dir as _find_best_model_dir,
    init_job_backends,
    run_async_reconstruction as _run_async_reconstruction,
    run_live_pair_match as _run_live_pair_match,
)
from spatial_imc.web.routes.benchmarks import (
    PAPER_CATALOG,
    build_benchmarks_router,
    load_ablation_runs as _load_ablation_runs,
    load_graph_diagnostics as _load_graph_diagnostics,
)
from spatial_imc.web.routes.jobs import build_jobs_router

ROOT = Path(__file__).resolve().parents[2]
STATIC_DIR = Path(__file__).resolve().parent / "static"

DEFAULT_RUNS_DIR = Path(os.environ.get("IMC_RUNS_DIR", str(ROOT / "benchmarks" / "gpu_ablation")))
DEFAULT_CLUSTER_DIR = Path(os.environ.get("IMC_CLUSTER_DIR", str(ROOT / "benchmarks" / "cluster_13scenes")))
DEFAULT_JOBS_DIR = Path(os.environ.get("IMC_JOBS_DIR", str(Path(tempfile.gettempdir()) / "spatial_imc_jobs")))


def create_app(
    runs_dir: Path | None = None,
    cluster_dir: Path | None = None,
    jobs_dir: Path | None = None,
    distributed_queue: Any | None = None,
    artifact_store: Any | None = None,
) -> FastAPI:
    active_runs_dir = runs_dir or DEFAULT_RUNS_DIR
    active_cluster_dir = cluster_dir or DEFAULT_CLUSTER_DIR
    active_jobs_dir = jobs_dir or DEFAULT_JOBS_DIR
    job_manager, distributed_queue, artifact_store = init_job_backends(
        active_jobs_dir,
        distributed_queue=distributed_queue,
        artifact_store=artifact_store,
    )
    settings = load_settings()
    auth = AuthAndRateLimiter(distributed_queue=distributed_queue)
    cors_origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()]

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        try:
            yield
        finally:
            job_manager.shutdown(wait=False)

    app = FastAPI(
        title="Spatial-IMC 3D Reconstruction & Match-Graph Studio",
        version=__version__,
        lifespan=_lifespan,
    )
    app.state.job_manager = job_manager
    app.state.distributed_queue = distributed_queue
    app.state.artifact_store = artifact_store
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=("*" not in cors_origins),
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )
    try:
        from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

        trusted_hosts = settings.trusted_proxies
        app.add_middleware(ProxyHeadersMiddleware, trusted_hosts=trusted_hosts)
    except Exception:
        pass

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    app.include_router(
        build_benchmarks_router(
            active_runs_dir=active_runs_dir,
            active_cluster_dir=active_cluster_dir,
            active_jobs_dir=active_jobs_dir,
            job_manager=job_manager,
            distributed_queue=distributed_queue,
            auth=auth,
        )
    )
    app.include_router(
        build_jobs_router(
            job_manager=job_manager,
            distributed_queue=distributed_queue,
            artifact_store=artifact_store,
            auth=auth,
        )
    )
    return app


_DEFAULT_APP: FastAPI | None = None


def __getattr__(name: str) -> Any:
    """Lazily construct ``app`` on first access so importing ``create_app`` has no side effects."""
    global _DEFAULT_APP
    if name == "app":
        if _DEFAULT_APP is None:
            _DEFAULT_APP = create_app()
        return _DEFAULT_APP
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "PAPER_CATALOG",
    "create_app",
    "app",  # noqa: F822 (resolved lazily via PEP 562 __getattr__)
    "_detect_runtime",
    "_load_ablation_runs",
    "_load_graph_diagnostics",
    "_extract_pointcloud_from_model",
    "_find_best_model_dir",
    "_run_live_pair_match",
    "_run_async_reconstruction",
    "_read_upload_limited",
]
