# PredictX — Advanced Features Report

**Dataset:** NASA C-MAPSS `FD001` (SHA-256 `ae9e90404ec8fea1`)  
**Environment:** Windows 11, CPU-only, Python 3.13.9, SQLite (`predictx.db` + `mlflow.db`)

---

## 1. Remaining Useful Life (RUL) Regression (`RUL_MAX = 125`)

Trained on strictly causal features (`raw`, `rolling`, `roc`, `ema`, `trend`) with 5-fold `GroupKFold` by `unit_id` (zero unit or future-time leakage).

| Model | CV MAE | CV RMSE | CV $R^2$ | Test All MAE | Test All RMSE | Test All $R^2$ | Last-100 RMSE | Last-100 NASA Score |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ridge_regressor` | 12.56 | 15.93 | 0.8538 | 11.31 | 14.94 | 0.7067 | 16.68 | 433.1 |
| `random_forest_regressor` | 10.36 | 14.12 | 0.8852 | 9.45 | 13.09 | 0.7747 | 13.27 | 273.4 |
| **`xgboost_regressor` (Champion)** | **8.44** | **12.19** | **0.9144** | **7.88** | **11.76** | **0.8180** | **12.29** | **224.7** |

Registered in MLflow as `turbofan_rul_regressor` (version `1`).

---

## 2. Independent Anomaly Detection

Trained strictly on healthy training cycles (`RUL > 30` in `train_FD001.txt`) using only documented C-MAPSS active sensors.

| Model | Threshold (95th pct) | Test ROC-AUC (vs Near-Failure) | Near-Failure Flag Rate |
|---|---:|---:|---:|
| **`isolation_forest` (Champion)** | **0.7056** | **0.9624** | **0.6988** |
| `local_outlier_factor` | 0.6258 | 0.6510 | 0.1807 |

---

## 3. Online SHAP Explainability, Operational Backend & Dashboard

- **SHAP Explainability (`src/explainability/shap_service.py`):** `LinearExplainer` for Logistic Regression, `TreeExplainer` for RF/XGBoost, and deterministic coefficient fallback. Exposed at `GET /explain/{engine_id}` and `GET /explain/global/importance`.
- **Operational SQLite (`src/db/`):** `predictx.db` persists engines, predictions, RUL, anomalies, SHAP explanations, tickets, approvals, simulation sessions, cost assumptions, audit logs, and copilot history.
- **Maintenance Tickets & Human Approval (`src/tickets/`, `src/approvals/`):** Enforces `WAITING_FOR_APPROVAL` → `APPROVED`/`REJECTED` transitions, blocks AI Copilot self-approval (`403 Forbidden`), and emits n8n-ready JSON event payloads.
- **Digital Twin Simulator (`src/simulation/twin.py`):** Stateful `FD001` cycle-by-cycle replay with pause/resume/reset and what-if perturbations.
- **AI Maintenance Copilot (`src/copilot/assistant.py`):** Local TF-IDF RAG over `docs/` + `reports/` + SQLite telemetry with optional LLM and offline deterministic fallback.
- **Cost Optimization (`src/costs/optimizer.py`):** Configurable preventive vs. reactive simulation and sensitivity analysis.
- **12-Page Streamlit Dashboard (`dashboard/app.py`):** Full industrial SaaS UI integrating all endpoints.

---

## 4. Automated Test Verification

- `python -m pytest -v`: **17 / 17 PASSED** in 10.00s.
- `python -m compileall -q src api dashboard simulator scripts`: **exit code 0**.
- `docker compose config -q`: **exit code 0**.
