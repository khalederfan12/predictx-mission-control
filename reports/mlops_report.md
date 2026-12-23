# MLOps Report — Tracking, Serving, Monitoring, Retraining & Deployment

## 1. Experiment Tracking & Model Registry (MLflow)

- **Backend Store:** `sqlite:///mlflow.db` (local) / `/mlflow/mlflow.db` (Docker service).
- **Experiment:** `cmapss_fd001_predictive_maintenance`.
- **Registered Model:** `turbofan_failure_classifier` (Champion: **version `1`**, `logistic_regression`, `data_version = ae9e90404ec8fea1`).
- **Logged Artifacts:** Parameters (hyperparameters, horizon `N=30`, cost matrix, feature count `286`, threshold `0.095`), validation & test metrics (`recall`, `precision`, `f1`, `roc_auc`, `pr_auc`, `total_cost`), and the serialized model.

## 2. Training–Serving Parity

Both training (`scripts/train_and_evaluate.py`) and FastAPI inference (`src/inference/predictor.py`) load the exact same serialized artifact `models/champion_bundle.joblib`, containing:
- `preprocessing_pipeline` (`SimpleImputer(strategy="median")` + `StandardScaler`) fitted strictly on training data.
- `active_sensors`, `feature_cols`, `feature_groups`, `rolling_windows`, `ema_spans`.
- `model` (champion estimator).

## 3. Serving Architecture (FastAPI + Simulator + Streamlit)

- **Endpoints (`api/main.py`):**
  - `GET /health` — liveness & `model_loaded` status.
  - `GET /model-info` — champion metadata, data hash, threshold, metrics, active sensors.
  - `POST /predict` — validates chronological cycle window via Pydantic, returns `failure_probability`, `risk_level` (`LOW`/`MEDIUM`/`HIGH`), `alert_flag`, `threshold_used`, and `latency_ms`.
  - `POST /predict/batch` — batch scoring up to 200 engine windows.
- **Simulator (`simulator/replay.py`):** Replays held-out `test_FD001.txt` engines cycle-by-cycle into `/predict`.
- **Dashboard (`dashboard/app.py`):** Streamlit UI showing live API health, champion metrics, engine risk table, risk trajectories, sensor telemetry charts, and alert log.

## 4. Monitoring & Drift Detection (`src/monitoring/monitor.py`)

- **Telemetry Logging:** Every `/predict` call appends JSONL records (timestamp, `unit_id`, `cycle`, `failure_probability`, `predicted_label`, `risk_level`, `latency_ms`, `model_version`, latest sensor snapshot) to `monitoring_logs/predictions.jsonl`.
- **Data Drift:** `compute_drift_report()` runs both **Population Stability Index (PSI)** (`<0.10` OK, `0.10–0.20` WARNING, `>=0.20` DRIFT) and two-sample **Kolmogorov–Smirnov (KS)** tests against `models/reference_sensors.csv`.
- **Performance Tracking:** `evaluate_logged_predictions()` joins logged predictions with arrived ground-truth labels on `(unit_id, cycle)` to compute realized Recall, Precision, F1, ROC-AUC, PR-AUC, cost, and p95 latency.

## 5. Automated Retraining & Rollback (`scripts/retrain.py`)

1. Checks drift against reference training distributions (`--check-drift-only` supported).
2. If drift triggers (or `--force` is passed), trains a challenger model using 5-fold `GroupKFold` by `unit_id`.
3. Compares **Challenger CV Cost** vs **Champion CV Cost**.
4. **Promotes only if challenger strictly beats champion**, backing up the previous `champion_bundle.joblib` and `champion_metadata.json` under `models/backups/`.
5. `--rollback` restores the previous champion instantaneously.

## 6. Containerization, Tests & CI

- **Docker Compose (`docker-compose.yml`):** Starts `mlflow` (`:5000`), `api` (`:8000`), and `dashboard` (`:8501`) with a single `docker-compose up --build`.
- **Automated Tests (`tests/test_pipeline.py`):** 6 `pytest` unit tests covering zero unit-leakage in `GroupKFold`, bit-identical causality guarantee, NaN imputation, cost-sensitive threshold selection, PSI shift detection, and drift report structure.
- **GitHub Actions CI (`.github/workflows/ci.yml`):** Runs `python -m pytest -v` and `compileall` syntax verification on every push and pull request to `main`.

## 7. Optional Free Cloud Deployment Limits (Checked Note)

If deploying a lightweight demo publicly:
- **Streamlit Community Cloud:** Free for public GitHub repos; limited RAM (~1 GB) and sleeps after inactivity — ideal for hosting `dashboard/` pointing to a public API.
- **Render (Free Web Service):** Free tier provides ~512 MB RAM and spins down after 15 minutes of inactivity (cold starts ~30–60s) — suitable for hosting the FastAPI container (`Dockerfile.api`) for live demos.
- **Hugging Face Spaces (Docker SDK):** Free CPU basic tier (2 vCPU, 16 GB RAM, sleeps after inactivity) — can host FastAPI or Streamlit reliably without credit card requirements.
*Note:* Verify current provider quotas before deploying, as free tiers change frequently.
