FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FACENET_CACHE_DIR=/app/.keras-facenet

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY backend/app ./backend/app
COPY models ./models
COPY reports/evaluation ./reports/evaluation
COPY reports/evaluation_extended ./reports/evaluation_extended
COPY data/metadata ./data/metadata

RUN useradd -m -u 10001 appuser && mkdir -p /app/.keras-facenet && chown -R appuser:appuser /app
USER appuser

EXPOSE 8002
WORKDIR /app/backend

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8002/api/health/live')" || exit 1

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8002"]
