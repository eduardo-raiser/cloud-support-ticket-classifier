# syntax=docker/dockerfile:1
#
# Slim API image. The default build serves the TF-IDF baseline (trained at build time on the
# synthetic data) and needs no PyTorch. To also serve DistilBERT:
#
#   docker build --build-arg INSTALL_ML=true -t ticket-classifier:ml .
#   docker run -p 8000:8000 -v "$PWD/artifacts:/app/artifacts" ticket-classifier:ml
#
# (train the DistilBERT model first with `make train`; the volume overrides the baked artifacts.)
FROM python:3.12-slim

ARG INSTALL_ML=false

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    ARTIFACTS_DIR=/app/artifacts \
    TELEMETRY_PATH=/app/logs/telemetry.jsonl

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY data ./data

RUN if [ "$INSTALL_ML" = "true" ]; then \
        pip install torch --index-url https://download.pytorch.org/whl/cpu && pip install ".[ml]"; \
    else \
        pip install .; \
    fi

# Bake a baseline model so the container is runnable out of the box.
RUN python data/generate_synthetic_data.py \
    && python -m src.train_baseline \
    && rm -rf data/raw

RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app/logs \
    && chown -R app:app /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).status == 200 else 1)"

CMD ["python", "-m", "uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
