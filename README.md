# AI-Powered Predictive Maintenance for Industrial Equipment

[![CI](https://github.com/X-MOSAB/predictive-maintenance-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/X-MOSAB/predictive-maintenance-mlops/actions/workflows/ci.yml)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Alexandria National University · AI Platforms — Project 8 (PredictX)**  
> End-to-end Predictive Maintenance & MLOps platform on the official **NASA C-MAPSS (`FD001`)** turbofan degradation dataset.  
> Combines **Failure Classification (`RUL <= 30`)**, **RUL Regression (`RUL_MAX = 125`)**, **Online SHAP Explainability**, **Independent Anomaly Detection**, **AI Maintenance Copilot (RAG)**, **Maintenance Tickets & Human-in-the-Loop Approvals**, **Interactive Digital Twin Simulator**, **Cost Optimization**, **MLflow**, **PSI/KS Drift Monitoring**, and **Docker Compose**.

---

## Architecture

```mermaid
flowchart LR
    RAW["NASA C-MAPSS FD001"] --> SPLIT["Unit-Level GroupKFold\n(No Leakage)"]
    SPLIT --> FEAT["Causal Feature Pipeline\n(286 Features, t' <= t)"]
    FEAT --> TRAIN["Failure Classifier (LR/RF/XGB/LSTM)\n+ RUL Regressor (RUL_MAX=125)\n+ Anomaly Detector (IF/LOF)"]
    TRAIN --> MLF["MLflow Tracking\n& Model Registry"]
    MLF --> API["FastAPI v2.0 Service\n(/predict, /rul/predict, /anomaly/detect,\n/explain, /tickets, /approvals,\n/cost/analysis, /simulation, /copilot)"]
    SIM["Interactive Digital Twin\n& CLI Simulator"] --> API
    API --> DB["SQLite (predictx.db)\n& JSONL Monitoring"]
    API --> UI["12-Page Streamlit\nSaaS Dashboard"]
    API --> N8N["n8n-Ready JSON\nEvent Payloads"]
```

---

## Real Results (NASA C-MAPSS FD001 — Data Version `ae9e90404ec8fea1`)

Explicit cost assumption: **$C_{\text{FN}} = 10$, $C_{\text{FP}} = 1$** (missed failure is 10× costlier than a false alarm). Decision thresholds tuned strictly on **5-fold `GroupKFold` CV** before touching the official NASA test set.

### Held-Out Official NASA Test Set (`test_FD001.txt`, 100 Unseen Engines)

| Model | Threshold | All-Cycles Recall | All-Cycles Precision | All-Cycles F1 | ROC-AUC | PR-AUC | Total Cost | Last-100 Recall | Last-100 F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Logistic Regression (Champion)** | `0.095` | **`0.9759`** | **`0.6680`** | **`0.7931`** | **`0.9985`** | **`0.9499`** | **`241.0`** | **`1.0000`** | **`0.9434`** |
| Ensemble (`0.15 LR + 0.35 RF + 0.50 XGB`) | `0.195` | `0.9669` | `0.6524` | `0.7791` | `0.9982` | `0.9436` | `281.0` | `1.0000` | `0.9434` |
| XGBoost (`depth=4, lr=0.05, n=220`) | `0.095` | `0.9669` | `0.6161` | `0.7526` | `0.9979` | `0.9354` | `310.0` | `1.0000` | `0.9434` |
| Random Forest (`depth=16, leaf=4`) | `0.180` | `0.9729` | `0.5820` | `0.7283` | `0.9971` | `0.9049` | `322.0` | `1.0000` | `0.9434` |
| PyTorch LSTM (`window=30`) | `0.360` | `0.9699` | `0.5802` | `0.7260` | `0.9973` | `0.9172` | `333.0` | `1.0000` | `0.9434` |

- **Error Analysis (Champion):** Only `8` FN out of `332` positive cycles (**100%** at `RUL >= 20`, median `30.0`). On the `100` last-observed engines: **0 missed failures (`100%` Recall)**. Out of `161` FP, **96.9%** occurred at `RUL <= 50`.

---

## Quick Start (Reproduce From Scratch)

### 1. Setup & Download Data
```bash
git clone https://github.com/X-MOSAB/predictive-maintenance-mlops.git
cd predictive-maintenance-mlops
python -m pip install -r requirements.txt
python scripts/download_data.py --output-dir data/raw --subsets FD001
```

### 2. Run EDA, Feature Ablation, Training & Tests
```bash
python scripts/run_eda.py
python scripts/run_feature_ablation.py
python scripts/train_and_evaluate.py
python scripts/train_rul_and_anomaly.py
python -m pytest -v
```

### 3. Start API, Dashboard & MLflow (Docker Compose)
```bash
docker-compose up --build
```
- **FastAPI Docs:** http://localhost:8000/docs
- **Streamlit Dashboard:** http://localhost:8501
- **MLflow UI:** http://localhost:5000

### 4. Replay Held-Out Test Engines Into the API
```bash
python simulator/replay.py --api-url http://localhost:8000 --units 24 31 49 81 --step 5 --delay 0.05
```

### 5. Drift Check & Automated Retraining
```bash
python scripts/retrain.py --check-drift-only
python scripts/retrain.py --force
python scripts/retrain.py --rollback
```

---

## API Examples

- `GET /health`
  ```json
  {"status": "ok", "model_loaded": true, "model_name": "logistic_regression", "model_version": "v1"}
  ```
- `POST /predict` (accepts chronological observed cycles for an engine unit):
  ```json
  {
    "unit_id": 31,
    "cycle": 196,
    "window_length": 196,
    "failure_probability": 1.0,
    "risk_level": "HIGH",
    "alert_flag": true,
    "predicted_label": 1,
    "threshold_used": 0.095,
    "model_name": "logistic_regression",
    "model_version": "v1",
    "latency_ms": 29.195
  }
  ```
- Also supports `GET /model-info`, `POST /predict/batch`, `POST /rul/predict`, `POST /anomaly/detect`, `GET /explain/{engine_id}`, `POST /copilot/chat`, `POST/GET/PATCH /tickets`, `POST /approvals/{ticket_id}/approve|reject`, `GET /approvals/pending`, `GET /cost/analysis`, and `POST /simulation/start|step|pause|resume|reset`.

## Advanced Features & 12-Page Dashboard

1. **Remaining Useful Life (`src/rul/`):** Separate regression pipeline (`RUL_MAX = 125`) evaluated with MAE, RMSE, $R^2$, and NASA asymmetric scoring.
2. **SHAP Explainable AI (`src/explainability/`):** Online `LinearExplainer` / `TreeExplainer` per-engine contributions (statistical contributions, not physical causation).
3. **Independent Anomaly Detection (`src/anomaly/`):** Unsupervised `IsolationForest` / `LOF` fitted strictly on healthy training cycles (`RUL > 30`).
4. **AI Maintenance Copilot (`src/copilot/`):** Local TF-IDF RAG over `docs/` & `reports/` + SQLite telemetry + optional LLM via env vars (`OPENAI_API_KEY` / `COPILOT_API_KEY`), with offline deterministic fallback.
5. **Maintenance Tickets & Human Approval (`src/tickets/`, `src/approvals/`):** SQLite-backed ticket lifecycle (`WAITING_FOR_APPROVAL` → `APPROVED`/`REJECTED`), audit trail, AI self-approval block, and n8n-ready JSON event payloads.
6. **Digital Twin Simulator (`src/simulation/`):** Stateful NASA C-MAPSS trajectory replay with pause/resume/reset and what-if perturbations.
7. **Cost Optimization (`src/costs/`):** Configurable preventive vs. reactive simulation & sensitivity analysis (explicitly labeled as simulation assumptions).

---

## Project Structure

```text
predictive-maintenance-mlops/
├── .github/workflows/ci.yml   # GitHub Actions CI
├── api/                       # FastAPI service & Pydantic schemas
├── configs/config.yaml        # Central configuration
├── dashboard/app.py           # Streamlit monitoring & alert dashboard
├── docs/                      # Proposal, architecture, data dict, slides, demo script, task split
├── models/                    # Local saved champion bundle (git-ignored)
├── notebooks/                 # 01_data_eda .. 05_api_demo (all executed, import from src/)
├── reports/                   # Evaluation, MLOps & final reports + figures
├── scripts/                   # download_data, run_eda, ablation, train_and_evaluate, retrain
├── simulator/replay.py        # Cycle-by-cycle test engine replay client
├── src/                       # Reusable modules: data, features, training, inference, monitoring
└── tests/test_pipeline.py     # pytest unit & leakage-prevention tests
```

---

## Key Limitations

1. **No vibration or humidity sensors:** NASA C-MAPSS simulates turbofan thermal, pressure, speed, bleed, and flow channels only.
2. **Single operating condition (`FD001`):** Extending to multi-regime `FD002`–`FD004` is future work.
3. **Class prevalence shift:** Official test set is truncated (`2.53%` positive vs `15.03%` in train), lowering all-cycles precision relative to CV.
4. **Simulated cost matrix:** Relative `10:1` FN:FP cost should be calibrated to real plant downtime costs before production deployment.

---

## Documentation Links

- [Project Proposal](docs/project_proposal.md)
- [Data & Preprocessing Documentation](docs/data_and_preprocessing.md)
- [System Architecture](docs/architecture.md)
- [Evaluation Report](reports/evaluation_report.md)
- [Advanced Features Report](reports/ADVANCED_FEATURES_REPORT.md)
- [RUL Prediction](docs/RUL_PREDICTION.md) · [SHAP Explainability](docs/SHAP_EXPLAINABILITY.md) · [Anomaly Detection](docs/ANOMALY_DETECTION.md)
- [AI Maintenance Copilot](docs/AI_MAINTENANCE_COPILOT.md) · [Tickets](docs/MAINTENANCE_TICKETS.md) · [Human Approval](docs/HUMAN_APPROVAL.md)
- [Digital Twin](docs/DIGITAL_TWIN.md) · [Cost Optimization](docs/COST_OPTIMIZATION.md)
- [MLOps Report](reports/mlops_report.md)
- [Final Report & Acceptance Checklist](reports/final_report.md)
- [Business Stakeholder Slides](docs/presentation_slides.md)
- [Live Demo Script](docs/demo_script.md)
- [2-Person Task Split](docs/task_split.md)

## Team
- **Mosab** ([GitHub: @X-MOSAB](https://github.com/X-MOSAB)) & Teammate — Alexandria National University (AI Platforms)
