from contextlib import asynccontextmanager
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from loguru import logger
from prometheus_client import Counter, Gauge, Histogram
from prometheus_fastapi_instrumentator import Instrumentator

from fraud_detection.config import get_settings
from fraud_detection.monitoring import traffic
from fraud_detection.serving.schemas import PredictionResponse, TransactionPayload

settings = get_settings()
MODEL_NAME = "fraud_xgb"

# Holder for the loaded artifact + its metadata (filled at startup).
STATE: dict = {"model": None, "threshold": settings.decision_threshold, "version": None}

FRONTEND_DIR = Path(__file__).resolve().parents[3] / "frontend"

# ── Prometheus business metrics (the instrumentator can't see domain logic) ──
PREDICTIONS = Counter(
    "fraud_predictions_total",
    "Predictions by class",
    ["predicted_class"],  # "fraud" | "legit"
)

SCORE = Histogram(
    "fraud_score",
    "Distribution of fraud probabilities",
    buckets=[0.05, 0.1, 0.17, 0.3, 0.5, 0.7, 0.9, 1.0],
)

# 1 when a champion model is live, 0 when load failed — alertable health signal.
MODEL_LOADED = Gauge("fraud_model_loaded", "Whether a model is currently loaded")


# ── 1. STARTUP-PHASE helper: load the champion ──
def load_champion():
    """Return (model, threshold, version).

    Registry path reads the threshold from the model-version tag (set in train.py);
    a local-path MODEL_URI (offline dev) falls back to the config threshold.
    """
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    uri = settings.model_uri
    if uri.startswith("models:/"):
        client = mlflow.MlflowClient()
        mv = client.get_model_version_by_alias(MODEL_NAME, "champion")
        threshold = float(
            mv.tags.get("decision_threshold", settings.decision_threshold)
        )
        version = mv.version
    else:
        threshold, version = settings.decision_threshold, None
    model = mlflow.sklearn.load_model(uri)  # sklearn loader -> gives predict_proba
    return model, threshold, version


# ── 2. lifespan: wire startup/shutdown into FastAPI ──
@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        STATE["model"], STATE["threshold"], STATE["version"] = load_champion()
        MODEL_LOADED.set(1)
        logger.success(
            "Loaded model v{} (threshold={})", STATE["version"], STATE["threshold"]
        )
    except Exception as e:
        MODEL_LOADED.set(0)
        logger.error("Model load failed: {}", e)  # stay up; /health reports not-loaded
    yield
    try:
        traffic.flush()  # persist the last partial buffer on shutdown
    except Exception as e:  # never let telemetry cleanup block shutdown
        logger.warning("Final traffic flush failed: {}", e)
    STATE["model"] = None  # shutdown cleanup


app = FastAPI(title="Fraud Detection API", version="1.0.0", lifespan=lifespan)
# Auto HTTP metrics (latency, counts, status by endpoint). Exclude /metrics so
# Prometheus' own scrapes don't inflate the request counts.
Instrumentator(excluded_handlers=["/metrics"]).instrument(app).expose(app)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # local/demo; tighten to the frontend origin in production
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


@app.get("/", response_class=FileResponse)
def serve_index():
    return FileResponse(FRONTEND_DIR / "index.html")


# ── 3. /health — honest status ──
@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": STATE["model"] is not None,
        "model_version": STATE["version"],
        "threshold": STATE["threshold"],
    }


# ── 4. /predict — the per-request flow ──
@app.post("/predict", response_model=PredictionResponse)
def predict(payload: TransactionPayload):
    model = STATE["model"]
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    df = pd.DataFrame([payload.model_dump()])
    df = df.reindex(columns=model.feature_names_in_, fill_value=0)

    prob = float(model.predict_proba(df)[0, 1])
    is_fraud = int(prob >= STATE["threshold"])

    SCORE.observe(prob)
    PREDICTIONS.labels(predicted_class="fraud" if is_fraud else "legit").inc()

    # Capture the raw request for drift monitoring (best-effort: telemetry must
    # never break scoring). The drift job compares this against the reference.
    try:
        traffic.record(payload.model_dump())
    except Exception as e:
        logger.warning("Traffic capture failed: {}", e)

    return PredictionResponse(
        fraud_probability=prob,
        is_fraud=is_fraud,
        threshold=STATE["threshold"],
        model_version=STATE["version"],
    )
