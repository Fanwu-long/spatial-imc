FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    IMC_RUNS_DIR=/app/benchmarks/gpu_ablation

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md WORKFLOW.md ./
COPY spatial_imc ./spatial_imc
COPY benchmarks ./benchmarks
COPY experiments ./experiments

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -e ".[web]"

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/api/health || exit 1

CMD ["uvicorn", "spatial_imc.web.server:app", "--host", "0.0.0.0", "--port", "8000"]
