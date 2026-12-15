FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY src/ ./src/
COPY backend/ ./backend/
COPY configs/ ./configs/
COPY results/metrics/ ./results/metrics/
COPY results/plots/ ./results/plots/
COPY metrics/ ./metrics/
COPY scripts/register_existing_run_to_mlflow.py ./scripts/register_existing_run_to_mlflow.py
COPY params.yaml .

RUN mkdir -p checkpoints logs mlflow_store

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=15s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=12)" || exit 1

CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
