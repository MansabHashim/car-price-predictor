# Production image for the Pakistan used-car price predictor.
#
# Build:  docker build -t car-price-predictor .
# Run:    docker run --rm -p 8000:8000 car-price-predictor
#
# The model, reports and precomputed option lists live in ./models and are baked
# into the image (47 MB compressed model, no dataset needed at runtime). Live
# validation writes to /app/state; mount a volume there to persist it.
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PORT=8000 \
    CARPRED_MODELS_DIR=/app/models \
    CARPRED_STATE_DIR=/app/state

WORKDIR /app

# libgomp1 is required by the LightGBM wheel.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./requirements.txt
# Generous timeout/retries: PyPI can stall on slow links during image builds.
RUN pip install --no-cache-dir --retries 10 --timeout 120 -r requirements.txt

COPY app ./app
COPY src ./src
COPY models ./models

RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/state \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.getenv(\"PORT\",\"8000\")}/api/health', timeout=4)"

# Shell form so Railway's $PORT is honoured; exec keeps uvicorn as PID 1.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
