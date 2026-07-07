# Serving image. Installs ONLY the main (serve) dependency group, so train-only
# deps (imbalanced-learn, evidently, pandera, optuna) never ship to production.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    POETRY_VERSION=1.7.1 \
    POETRY_VIRTUALENVS_CREATE=false

WORKDIR /app

RUN pip install "poetry==${POETRY_VERSION}"

# Dependency manifests + package source (README is referenced by pyproject).
# Copied before install so the fraud_detection package itself can be installed.
COPY pyproject.toml poetry.lock README.md ./
COPY src/ ./src/

# Serving deps + the fraud_detection package only — no dev/train groups.
RUN poetry install --only main

# Static frontend served by the API at "/".
COPY frontend/ ./frontend/

EXPOSE 8000
CMD ["uvicorn", "fraud_detection.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]