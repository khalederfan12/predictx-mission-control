# PredictX — Production Deployment Guide

> **Note:** This repository is configured for **local / self-hosted Docker Compose** and **production-ready containerization**. Do not commit `.env`, `*.db`, `data/raw/`, `models/*.joblib`, or `mlflow_data/` to GitHub.

---

## 1. Service Separation

PredictX runs as three separate services:
1. **`mlflow`** (`ghcr.io/mlflow/mlflow:v2.19.0`, port `5000`): Experiment tracking & model registry backed by `./mlflow_data`.
2. **`api`** (`Dockerfile.api`, port `8000`): FastAPI inference & operational backend (`predictx.db` SQLite + ML bundles).
3. **`dashboard`** (`Dockerfile.dashboard`, port `8501`): 12-page Streamlit SaaS UI communicating with `api` over HTTP (`API_URL`).

---

## 2. Environment Variables & Secrets

Copy `.env.example` to `.env` (never commit `.env`):

| Variable | Default / Example | Purpose |
|---|---|---|
| `PREDICTX_DB_URL` | `sqlite:////app/db_data/predictx.db` | Operational SQLite database path |
| `MLFLOW_TRACKING_URI` | `http://mlflow:5000` | MLflow tracking server URI |
| `MODEL_DIR` | `/app/models` | Directory containing `*.joblib` and `*_metadata.json` |
| `RAW_DIR` | `/app/data/raw` | NASA C-MAPSS `FD001` files (for Digital Twin replay) |
| `MONITORING_LOG_PATH` | `/app/monitoring_logs/predictions.jsonl` | Prediction & latency JSONL log |
| `CORS_ALLOW_ORIGINS` | `http://localhost:8501,http://127.0.0.1:8501` | Allowed browser origins for FastAPI CORS |
| `API_URL` | `http://api:8000` | Internal/external FastAPI URL used by Streamlit |
| `OPENAI_API_KEY` / `COPILOT_API_KEY` | *(blank)* | Optional LLM key (falls back to offline TF-IDF RAG if empty) |
| `COPILOT_API_BASE` | `https://api.openai.com/v1` | OpenAI-compatible base URL |
| `COPILOT_MODEL` | `gpt-4o-mini` | Model name when external LLM is enabled |

---

## 3. Persistent Storage & Model Artifacts

Before starting the containers, ensure dataset and model artifacts exist locally:

```bash
python scripts/download_data.py --output-dir data/raw --subsets FD001
python scripts/train_and_evaluate.py
python scripts/train_rul_and_anomaly.py
```

Docker Compose mounts persistent host directories:
- `./models:/app/models` — `champion_bundle.joblib`, `rul_bundle.joblib`, `anomaly_bundle.joblib`, metadata JSONs
- `./db_data:/app/db_data` — `predictx.db`
- `./mlflow_data:/mlflow` — `mlflow.db` & MLflow artifacts
- `./monitoring_logs:/app/monitoring_logs` — `predictions.jsonl`
- `./data/raw:/app/data/raw:ro` — read-only C-MAPSS files for Digital Twin

---

## 4. Health Checks & CORS

- **FastAPI Liveness:** `GET /health` (returns `200`, `model_loaded`, `rul_model_loaded`, `anomaly_model_loaded`, `database_connected`)
- **FastAPI Readiness:** `GET /ready` (returns `200` only when all 3 ML bundles are loaded, else `503`)
- **Streamlit Health:** `GET /_stcore/health`
- **CORS:** Configured via `CORS_ALLOW_ORIGINS` (wildcard `*` is explicitly stripped; `allow_credentials=False`).

---

## 5. Exact Commands

### Docker Compose (Recommended)
```bash
cp .env.example .env
docker compose config -q
docker compose up --build -d
docker compose ps
```

### Local Without Docker
```bash
pip install -r requirements.txt
uvicorn api.main:app --host 0.0.0.0 --port 8000
streamlit run dashboard/app.py --server.port 8501 --server.headless true
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```
