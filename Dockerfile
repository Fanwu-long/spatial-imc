# Hardened multi-stage Dockerfile for Spatial-IMC:
#   - target `dashboard`: lightweight CPU web dashboard, benchmark API, and diagnostics
#   - target `full`:      GPU-ready reconstruction runtime (FastAPI + PyTorch + pycolmap + Kornia + timm + optional DA3)
#
# Build examples:
#   docker build --target dashboard -t spatial-imc:dashboard .
#   docker build --target full --build-arg INSTALL_DA3=1 -t spatial-imc:full .

FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    IMC_RUNS_DIR=/app/benchmarks/gpu_ablation \
    IMC_CLUSTER_DIR=/app/benchmarks/cluster_13scenes \
    IMC_JOBS_DIR=/data/spatial_imc_jobs

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 libgomp1 curl \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system appuser && useradd --system --gid appuser --create-home appuser \
    && mkdir -p /data/spatial_imc_jobs /home/appuser/.cache/huggingface \
    && chown -R appuser:appuser /app /data/spatial_imc_jobs /home/appuser/.cache

COPY --chown=appuser:appuser pyproject.toml LICENSE README.md README_zh.md WORKFLOW.md THIRD_PARTY_NOTICES.md ./
COPY --chown=appuser:appuser spatial_imc ./spatial_imc
COPY --chown=appuser:appuser benchmarks ./benchmarks
COPY --chown=appuser:appuser experiments ./experiments
COPY --chown=appuser:appuser models ./models

FROM base AS dashboard
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir ".[web]"

USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/api/health || exit 1
CMD ["uvicorn", "spatial_imc.web.server:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]

FROM base AS full
ARG INSTALL_DA3=0
# Pin DA3 ref for reproducible builds (override with --build-arg DA3_REF=<commit-sha>)
ARG DA3_REF=main
# Install CUDA PyTorch wheel explicitly (override with empty string for CPU-only CI builds)
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128
ARG ALLOW_CPU=0
RUN apt-get update && apt-get install -y --no-install-recommends git && \
    rm -rf /var/lib/apt/lists/* && \
    pip install --no-cache-dir --upgrade pip && \
    if [ -n "$TORCH_INDEX_URL" ]; then \
      pip install --no-cache-dir torch torchvision --index-url "${TORCH_INDEX_URL}"; \
    fi && \
    pip install --no-cache-dir ".[all]" && \
    if [ "$INSTALL_DA3" = "1" ]; then \
      pip install --no-cache-dir --no-deps "git+https://github.com/ByteDance-Seed/Depth-Anything-3.git@${DA3_REF}"; \
    fi && \
    ALLOW_CPU="${ALLOW_CPU}" python -c "import os, torch; ok = torch.cuda.is_available() or ('+cu' in torch.__version__) or os.environ.get('ALLOW_CPU') == '1'; assert ok, f'Expected CUDA torch wheel, got {torch.__version__}'"

ENV HF_HOME=/home/appuser/.cache/huggingface
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/api/health || exit 1
CMD ["uvicorn", "spatial_imc.web.server:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]
