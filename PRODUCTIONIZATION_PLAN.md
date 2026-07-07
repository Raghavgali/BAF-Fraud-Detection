# Productionizing BAF Fraud Detection → Full-Lifecycle MLOps (Local / docker-compose)

> A portfolio-grade, production-shaped MLOps system that runs **entirely locally** via `docker-compose`.
> No cloud cost. Demonstrates all four pillars: reproducible training + MLflow registry hardening,
> monitoring + drift detection, retraining orchestration, and CI/CD + testing + IaC.

---

## Context

The repo today is a working-but-prototype fraud detector: a notebook-trained XGBoost model (MLflow
sklearn flavor) served by a single FastAPI container, with the model copied locally from a now-defunct
EC2/RDS/S3 MLflow server. Real gaps block "production-grade":

- **Train/serve skew risk** — serving re-implements `get_dummies` and manually patches columns from
  `expected_columns.json` because the model signature was never logged (noted in code comments).
- **Not reproducible** — training lives in 31MB notebooks; no modular pipeline, no env split, no eval gate.
- **No CI/CD, no tests, no monitoring, no orchestration, no drift detection.**
- **Repo hygiene** — bloated `requirements.txt`, plaintext creds in `config.yaml`/`notes.txt`
  (keys already rotated — just clean up), huge committed notebooks.

**Goal:** `make up` brings up the full stack; `make train` runs a reproducible pipeline that logs a
**signed** model with an evaluation gate and promotes it in the registry; the API serves from the
registry, emits metrics; a scheduled DAG retrains + checks drift; CI runs lint/test/build on every PR.

---

## Target Architecture

```
                 ┌─────────────┐   scrape    ┌────────────┐
   user ───────▶ │  FastAPI    │ ──────────▶ │ Prometheus │ ──▶ Grafana (dashboards)
                 │  serving    │             └────────────┘
                 └─────┬───────┘
                       │ load model:/fraud_xgb@champion
                       ▼
                 ┌─────────────┐  artifacts  ┌────────────┐
                 │   MLflow    │ ──────────▶ │  MinIO (S3)│
                 │ tracking+reg│  metadata   └────────────┘
                 └─────┬───────┘ ──────────▶ ┌────────────┐
                       ▲                      │ Postgres   │
        train / promote│                      └────────────┘
                 ┌─────┴───────┐  drift report
                 │   Airflow   │ ──────────▶ Evidently (HTML + metrics)
                 │ retrain DAG │
                 └─────────────┘
```

All services live in one `docker-compose.yml`. Local S3 = MinIO, mirroring the original AWS S3/RDS
design at zero cost.

### docker-compose services
| Service | Role |
|---|---|
| `postgres` | MLflow backend store (+ Airflow metadata, separate DB) |
| `minio` + `minio-init` | S3-compatible artifact store; bucket auto-created |
| `mlflow` | Tracking server + model registry (backend=postgres, artifacts=s3://minio) |
| `api` | FastAPI serving, instrumented with Prometheus metrics |
| `prometheus` | Scrapes `api:8000/metrics` |
| `grafana` | Provisioned datasource + dashboards |
| `airflow` | Orchestration: retraining & drift DAGs |

---

## Target Repository Structure

```
fraud_detection_mlops/
├── README.md                      # rewritten: architecture, quickstart, screenshots
├── Makefile                       # up/down/train/test/lint/promote shortcuts
├── docker-compose.yml
├── .env.example                   # config template (NO secrets)
├── pyproject.toml                 # deps (groups: train, serve, dev), ruff/pytest config
├── .pre-commit-config.yaml        # ruff, black, nbstripout, detect-secrets
├── .github/workflows/ci.yml       # lint + test + docker build
├── src/fraud_detection/
│   ├── config.py                  # pydantic-settings (env-driven)
│   ├── features.py                # build_features() — SHARED by train & serve
│   ├── data.py                    # load/split, pandera input schema
│   ├── train.py                   # fit → eval gate → log signed model → register
│   ├── evaluate.py                # recall/FPR metrics, threshold tuning, promotion gate
│   └── serving/
│       ├── app.py                 # FastAPI (moved & hardened from backend/inference.py)
│       └── schemas.py             # pydantic request/response
├── pipelines/dags/
│   ├── retrain_dag.py             # scheduled retrain → gate → promote
│   └── drift_dag.py               # Evidently drift report → alert metric
├── monitoring/
│   ├── prometheus/prometheus.yml
│   ├── grafana/provisioning/      # datasource + dashboard JSON
│   └── evidently/run_drift.py
├── tests/
│   ├── unit/                      # features, schema, evaluate
│   └── integration/               # API + model load + /predict
├── infra/terraform/               # OPTIONAL AWS mirror (ECS/RDS/S3), LocalStack-testable
├── data/                          # gitignored; reference/sample parquet
└── notebooks/                     # kept for reference, stripped with nbstripout
```

---

## Implementation Phases

### Phase 0 — Repo hygiene & config (foundation)
- [ ] Delete `configs/config.yaml`; strip credential/connection blocks from `notes.txt` (keys rotated).
      Keep the sanitized AWS/MLflow learnings as docs.
- [ ] Add `pyproject.toml` with dependency groups:
      - `serve`: fastapi, uvicorn, mlflow, pandas, xgboost, scikit-learn,
        prometheus-fastapi-instrumentator, pydantic-settings
      - `train`: + imbalanced-learn, evidently, pandera
      - `dev`: pytest, ruff, black, pre-commit, detect-secrets
      Drop unused `sdv`, `lightgbm`, `awscli`, etc. Generate pinned
      `requirements-serve.txt` / `requirements-train.txt` for Docker.
- [ ] `.env.example` with `MLFLOW_TRACKING_URI`, MinIO keys (dummy local), `MODEL_URI`, `DECISION_THRESHOLD`.
- [ ] `.gitignore` hardening + `nbstripout` to shrink the 31MB notebook; `detect-secrets` pre-commit hook.

### Phase 1 — Reproducible training pipeline + MLflow hardening (core fix)
- [ ] Extract `build_features()` into `src/fraud_detection/features.py` as the **single source of truth**,
      used by both training and serving — eliminates the manual `expected_columns.json` patch and
      train/serve skew. Implement as an sklearn `ColumnTransformer`/`Pipeline`
      (OneHotEncoder `handle_unknown="ignore"`) so unseen categories are handled natively.
- [ ] `train.py`: load data → SMOTE inside an imblearn `Pipeline` (only affects training folds) →
      fit XGBoost → **log model WITH `signature` + `input_example`** (fixes documented gap) →
      register as `fraud_xgb`.
- [ ] `evaluate.py`: recall + FPR; tune the decision threshold to satisfy **FPR < 5%**
      (replaces the magic `0.17` in `inference.py`; store as a model tag/param). **Eval gate**:
      set `@champion` alias only if recall ≥ baseline and FPR < 5%.
- [ ] Save reference dataset snapshot to `data/reference.parquet` for drift comparison.

### Phase 2 — Local infra (docker-compose: postgres, minio, mlflow)
- [ ] `docker-compose.yml`: postgres + minio + minio-init (bucket) + mlflow server
      (backend→postgres, artifacts→`s3://mlflow`). Healthchecks + `depends_on`. `make up` / `make down`.

### Phase 3 — Serving hardening
- [ ] Move `backend/inference.py` → `src/fraud_detection/serving/app.py`. Load from registry alias
      `models:/fraud_xgb@champion` (env-overridable to local path for offline dev). Remove the manual
      column JSON + commented-out registry code.
- [ ] Rely on the logged pyfunc pipeline so serving passes raw features — no manual realignment.
- [ ] Read threshold from config/model tag, not a literal. Structured logging,
      `/health` reports model version, log requests/predictions to feed drift monitoring.
- [ ] Tighten CORS, validate input via pydantic + pandera, keep frontend served as static.

### Phase 4 — Monitoring + drift detection
- [ ] Instrument FastAPI with `prometheus-fastapi-instrumentator` + custom metrics: prediction count
      by class, score histogram, latency. Expose `/metrics`.
- [ ] `prometheus.yml` scrapes the API; Grafana auto-provisioned datasource + fraud-serving dashboard
      (throughput, latency p95, fraud-positive rate, drift gauge).
- [ ] `monitoring/evidently/run_drift.py`: compare recent scored requests vs `data/reference.parquet`,
      emit Evidently HTML report + push a drift-score metric.

### Phase 5 — Retraining orchestration (Airflow)
- [ ] Add Airflow to compose (recommended; matches prior `notes.txt` intent. Prefect = lighter swap).
- [ ] `retrain_dag.py` (scheduled): training pipeline → eval gate → promote `@champion` if it beats
      current prod → log run to MLflow.
- [ ] `drift_dag.py` (scheduled): Evidently drift check → if drift > threshold, trigger retrain / alert.

### Phase 6 — CI/CD + testing
- [ ] `tests/unit`: `build_features` correctness & determinism, pandera schema rejects bad input,
      threshold/gate logic in `evaluate.py`.
- [ ] `tests/integration`: spin up API with a tiny model fixture, POST `/predict` → 200 + schema;
      `/health` reports model loaded.
- [ ] `.github/workflows/ci.yml`: ruff + black --check + pytest (unit always; integration via compose)
      + `docker build` of serving image. Pre-commit mirrors lint locally.

### Phase 7 — (Optional, portfolio stretch) IaC mirror
- [ ] `infra/terraform/`: modules mirroring the original AWS deployment (ECS Fargate, RDS Postgres,
      S3 bucket, IAM). Validatable with `terraform validate` / LocalStack — documents local→cloud mapping.

### Phase 8 — Docs
- [ ] Rewrite `README.md`: **correct the dataset description** (it's BAF bank-account-fraud, not PaySim
      mobile money — current README is mismatched), architecture diagram, one-command quickstart,
      MLflow/Grafana screenshots, map of which pillar lives where.

### Phase 9 — Public demo + live simulation (Modal + Vercel) — portfolio "click-and-try"
**Goal:** remove friction so anyone can test the model and watch the MLOps loop *without reading code*.
Hosted cheaply on Modal ($30/mo free credits, scale-to-zero ≈ near-zero cost) + Vercel (frontend).
The local `docker compose` stack remains the "real topology" showcase; this is the public-facing slice.

- [ ] **Fraud simulator** — generates synthetic transactions, POSTs to `/predict`, and feeds true labels
      back via a `/feedback` endpoint (simulates delayed chargeback labels). Drives the live dashboards.
- [ ] **Deliberate drift injection** — since BAF is a *static* dataset, the simulator shifts feature
      distributions / fraud rate over simulated "months" to create drift. **Framed honestly as a
      controlled drift simulation, not organic drift.**
- [ ] **Serving** — FastAPI as a Modal web endpoint (scale-to-zero; cold start acceptable for a demo).
- [ ] **Scheduled retraining** — Modal Cron (`Period(days≈90)`); quarterly is fine for a portfolio.
      Heavy job (8GB+), runs in minutes, trivial credit. No always-on orchestrator needed in the cloud.
- [ ] **Drift → retrain trigger** — a weekly/monthly Modal Cron drift check that calls the retrain
      function when injected drift exceeds threshold (the hosted version of the Phase 5 loop).
- [ ] **Frontend (Vercel)** — model test UI + embedded dashboards (throughput, fraud rate, drift gauge,
      champion version/threshold) so reviewers see the system working at a glance.

**Open decisions (resolve when we reach this phase):**
- *Registry persistence:* simple `modal.Volume`/Cloudflare R2 "latest model" (recommended — 80% of the
  credibility, 20% of the effort) **vs** full hosted MLflow (Neon/Supabase Postgres + R2).
- *Orchestrator:* keep Airflow as a **local-only** showcase + Modal Cron for the hosted loop (recommended,
  "I know Airflow" résumé signal) **vs** drop Airflow entirely and use Modal Cron as the only orchestrator.

**Notes:** the quarterly cadence is the key simplifier — it removes any need for 24/7 cloud orchestration.
This phase *extends* the plan; Phases 0–8 are unchanged. Build last, after the local loop works end-to-end.

---

## Key Decisions
- **Single shared feature transform logged into the MLflow pipeline** — highest-leverage fix; kills
  train/serve skew and the manual column patch.
- **MinIO for local S3** — faithfully mirrors the original AWS artifact design at zero cost.
- **Airflow** for orchestration (recognizable, matches prior intent); Prefect noted as lighter alt.
- **Registry alias `@champion`** + eval gate (recall ↑, FPR < 5%) drives promotion; threshold becomes
  a tracked param, not the hardcoded `0.17`.
- **pyproject + dependency groups** replace the bloated `requirements.txt`; separate train/serve images.

## Files removed / heavily changed
- **Removed:** `configs/config.yaml`, credential blocks in `notes.txt`.
- **Replaced/moved:** `backend/inference.py` → `src/fraud_detection/serving/app.py`;
  `backend/expected_columns.json` superseded by logged signature; `requirements.txt` → `pyproject.toml`
  + split lockfiles; `Dockerfile` → multi-stage serve image + compose-managed services.
- **Kept:** `frontend/`, `notebooks/` (stripped), `scripts/download_model.py` (repurposed/optional).

---

## Verification (end-to-end)
1. `make up` → all services healthy; MLflow `:5001`, MinIO console, Grafana `:3000`, Airflow `:8080`.
2. `make train` → run in MLflow with **logged signature + input_example**, model registered as
   `fraud_xgb`, `@champion` set only if gate passes; threshold logged as a param.
3. `curl :8000/health` → `model_loaded: true` + version; `POST :8000/predict` with the sample payload
   from `notes.txt` → valid `{"response": 0|1}`.
4. Grafana dashboard shows live request/latency/fraud-rate metrics after a few `/predict` calls.
5. `python monitoring/evidently/run_drift.py` → drift report HTML + drift metric in Grafana.
6. Trigger `retrain_dag` in Airflow → completes, logs a new MLflow run, promotes champion if improved.
7. `make test` → unit + integration green. Push a branch → GitHub Actions CI passes.
8. `pre-commit run --all-files` clean; `detect-secrets` finds no credentials.

---

## Suggested build order for coding along
Phase 0 → 1 (get a signed, registered model locally) → 2 (stand up MLflow+MinIO+Postgres) →
3 (serve from registry) → 4 (monitoring) → 6 (tests/CI, in parallel from the start) →
5 (orchestration) → 8 (docs) → 7 (optional Terraform) → 9 (public Modal/Vercel demo + simulator, last).
```
```
