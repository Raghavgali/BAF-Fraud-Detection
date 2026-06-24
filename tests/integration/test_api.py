"""Integration tests for the serving API.

Drives the real FastAPI app (via TestClient) with the tiny model loaded through
the lifespan hook — exercising load → validate → predict_proba → threshold end to
end, plus the Prometheus instrumentation.
"""

from fraud_detection.serving.schemas import TransactionPayload

EXAMPLE_PAYLOAD = TransactionPayload.model_config["json_schema_extra"]["example"]


def test_health_reports_model_loaded(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["threshold"] == 0.17  # config fallback (local-path model)


def test_predict_returns_valid_response(client):
    resp = client.post("/predict", json=EXAMPLE_PAYLOAD)
    assert resp.status_code == 200
    body = resp.json()
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert body["is_fraud"] in (0, 1)
    assert body["threshold"] == 0.17
    # is_fraud is consistent with the probability vs the threshold
    assert body["is_fraud"] == int(body["fraud_probability"] >= body["threshold"])


def test_predict_rejects_out_of_range_field(client):
    bad = {**EXAMPLE_PAYLOAD, "income": 5.0}  # schema bounds income to [0, 1]
    resp = client.post("/predict", json=bad)
    assert resp.status_code == 422


def test_predict_rejects_missing_field(client):
    incomplete = {k: v for k, v in EXAMPLE_PAYLOAD.items() if k != "income"}
    resp = client.post("/predict", json=incomplete)
    assert resp.status_code == 422


def test_metrics_endpoint_exposes_custom_metrics(client):
    client.post("/predict", json=EXAMPLE_PAYLOAD)  # generate some signal
    resp = client.get("/metrics")
    assert resp.status_code == 200
    body = resp.text
    assert "fraud_predictions_total" in body
    assert "fraud_score" in body
    assert "fraud_model_loaded" in body
