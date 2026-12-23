# System Architecture — PredictX

This document describes the end-to-end architecture for **PredictX: AI-Powered Predictive Maintenance and Intelligent Machine Health Platform** (Alexandria National University — AI Platforms).

```mermaid
flowchart LR
    subgraph Data["1. Data & Feature Layer"]
        RAW["NASA C-MAPSS FD001\n(train / test / RUL)"]
        VAL["Unit-Level GroupKFold\n(No Leakage)"]
        FEAT["Causal Feature Pipeline\n(t' <= t, Imputer + Scaler)"]
    end

    subgraph ML["2. ML & Explainability Suite"]
        CLS["Failure Classifier\n(LR, RF, XGB, LSTM, Ensemble)"]
        RUL["RUL Regressor\n(RUL_MAX=125: Ridge, RF, XGB)"]
        ANOM["Anomaly Detector\n(Isolation Forest / LOF)"]
        SHAP["SHAP Explainability\n(Linear / Tree Explainers)"]
    end

    subgraph MLOps["3. MLOps & Persistence"]
        MLF["MLflow Tracking & Registry\n(mlflow.db)"]
        DB["Operational SQLite\n(predictx.db)"]
        MON["Monitoring & Drift\n(JSONL + PSI / KS)"]
        RET["Automated Retraining\n& Rollback"]
    end

    subgraph Backend["4. FastAPI & Business Logic"]
        API["FastAPI Service\n(/predict, /rul/predict, /anomaly/detect,\n/explain, /tickets, /approvals,\n/cost/analysis, /simulation, /copilot)"]
        N8N["n8n-Ready JSON Event Payloads\n(External Integration Point)"]
    end

    subgraph UI["5. Presentation & Simulation"]
        TWIN["Interactive Digital Twin\n(NASA C-MAPSS Replay + What-If)"]
        DASH["12-Page Streamlit SaaS Dashboard\n(Health, RUL, SHAP, Copilot, Approvals, Cost)"]
    end

    RAW --> VAL --> FEAT
    FEAT --> CLS & RUL & ANOM
    CLS --> SHAP
    CLS & RUL & ANOM --> MLF
    TWIN --> API
    API --> DB & MON
    API --> DASH
    API --> N8N
    MON --> RET --> CLS
```

## Component Responsibilities

| Component | Directory | Responsibility |
|---|---|---|
| Data loading & splitting | `src/data/` | Download/load C-MAPSS, label binary target (`RUL <= 30`), unit-level `GroupKFold` |
| Feature engineering | `src/features/` | Strictly causal rolling, rate-of-change, EMA, trend, and FFT features |
| Classification & metrics | `src/training/` | Cost-sensitive threshold optimization ($C_{\text{FN}}=10, C_{\text{FP}}=1$), PyTorch LSTM |
| RUL regression | `src/rul/` | Piecewise-linear `RUL_MAX=125` capping, MAE/RMSE/$R^2$/NASA score, `RULPredictionService` |
| Explainable AI | `src/explainability/` | Online `LinearExplainer` / `TreeExplainer` local & global SHAP contributions |
| Anomaly detection | `src/anomaly/` | Unsupervised `IsolationForest` / `LOF` fitted strictly on healthy training data |
| Operational DB | `src/db/` | SQLite persistence (`predictx.db`) for engines, predictions, tickets, approvals, audit logs |
| Tickets & approvals | `src/tickets/`, `src/approvals/` | Ticket CRUD, human-in-the-loop approval state machine, AI self-approval block |
| Cost optimization | `src/costs/` | Configurable preventive vs. reactive simulation & sensitivity analysis |
| Digital Twin | `src/simulation/` | Stateful cycle-by-cycle simulator with pause/resume/reset & what-if perturbations |
| AI Copilot | `src/copilot/` | Local TF-IDF RAG over docs/reports + SQLite telemetry + optional LLM with safe fallback |
| REST API & Dashboard | `api/`, `dashboard/` | FastAPI v2.0.0 + 12-page Streamlit SaaS application |
