# Multi-stage Dockerfile for Spatial-IMC:
#   - target `dashboard`: lightweight web dashboard, benchmark API, and diagnostics (fast build, CPU-only)
#   - target `full`:      complete GPU-ready reconstruction runtime (FastAPI + PyTorch + pycolmap + Kornia + timm + optional DA3)
#
# Build examples:
#   docker build --target dashboard -t spatial-imc:dashboard .
#   docker build --target full --build-arg INSTALL_DA3=1 -t spatial-imc:full .

FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    IMC_RUNS_DIR=/app/benchmarks/gpu_ablation \
    IMC_CLUSTER_DIR=/app/benchmarks/cluster_13scenes

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml LICENSE README.md README_zh.md WORKFLOW.md ./
COPY spatial_imc ./spatial_imc
COPY benchmarks ./benchmarks
COPY experiments ./experiments
COPY models ./models

FROM base AS dashboard
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -e ".[web]"

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/api/health || exit 1
CMD ["uvicorn", "spatial_imc.web.server:app", "--host", "0.0.0.0", "--port", "8000"]

FROM base AS full
ARG INSTALL_DA3=0
RUN apt-get update && apt-get install -y --no-install-recommends git && \
    rm -rf /var/lib/apt/lists/* && \
    pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -e ".[all]" && \
    if [ "$INSTALL_DA3" = "1" ]; then \
      pip install --no-cache-dir --no-deps "git+https://github.com/ByteDance-Seed/Depth-Anything-3.git"; \
    fi

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/api/health || exit 1
CMD ["uvicorn", "spatial_imc.web.server:app", "--host", "0.0.0.0", "--port", "8000"]
