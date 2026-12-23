# Project Proposal: AI-Powered Predictive Maintenance for Industrial Equipment

**Course:** AI Platforms — Alexandria National University  
**Project:** Project 8 (Selected DEPI Project — Microsoft ML Projects, Round 2)  
**Team Size:** 2 members  
**Dataset:** NASA C-MAPSS Turbofan Engine Degradation Simulation (`FD001` baseline; optional extension to `FD002`–`FD004`)

---

## 1. Problem Definition

Unplanned equipment failures in industrial environments cause costly downtime, safety hazards, and inefficient maintenance schedules. Traditional maintenance strategies are either:
- **Reactive (run-to-failure):** expensive breakdowns and unplanned production halts.
- **Preventive (calendar-based):** replacing healthy components too early, wasting useful life and spare parts.

This project builds a **predictive maintenance decision-support prototype** that monitors multivariate engine sensor time series and predicts whether a turbofan engine is likely to fail within the next **N = 30 operational cycles**.

> **Scope & Honesty Note:** While the course booklet mentions generic industrial sensors (vibration, temperature, pressure, humidity), the NASA C-MAPSS dataset consists of **simulated turbofan engine channels** (temperatures, pressures, fan/core speeds, fuel-flow ratios, bleed enthalpy, and coolant flow). It contains **no real vibration or humidity channels**. We document the actual 21 sensors and 3 operational settings honestly without inventing mappings.

---

## 2. ML Formulation & Target

- **Primary Task (Binary Classification):**
  $$y_{u,t} = \begin{cases} 1 & \text{if } \text{RUL}_{u,t} \le 30 \\ 0 & \text{otherwise} \end{cases}$$
  where $\text{RUL}_{u,t}$ is the Remaining Useful Life (in cycles) of engine unit $u$ at cycle $t$.
- **Why N = 30 cycles?** In industrial maintenance, a 30-cycle lead time gives maintenance teams an actionable window to inspect the engine, order spare parts, and schedule downtime during a planned slot—without triggering alarms too early when the engine is still healthy.
- **Optional Secondary Task:** RUL regression (evaluated with RMSE / NASA asymmetric scoring function) if time permits after the full classification pipeline is complete.

---

## 3. Leakage Prevention & Validation Strategy

- **Strict unit-level splitting:** All readings of the same engine unit stay together in either train or validation. We **never** split randomly by row.
- **Grouped & causal validation:** We use `GroupKFold` grouped by `unit_id`, combined with strictly **causal** feature engineering (every rolling window, lag, EMA, and FFT uses past and current cycles $t' \le t$ only).
- **Preprocessing isolation:** Scalers, imputers, PCA, and feature selection are fitted **only on training folds** inside a reusable pipeline saved with the model.
- **Held-out official test set:** NASA's official `test_FD001.txt` + `RUL_FD001.txt` remain untouched until final evaluation in Phase 4.

---

## 4. Cost-Sensitive Evaluation

A **missed failure (False Negative)** is far more expensive than a **false alarm (False Positive)**.
- **Metrics reported:** Precision, Recall, F1, ROC-AUC, PR-AUC, Confusion Matrix, and Expected Cost.
- **Default cost assumption (explicit & configurable):** $C_{\text{FN}} = 10$, $C_{\text{FP}} = 1$.
- The decision threshold is tuned on **validation data only** to minimize expected cost while meeting a minimum recall target.

---

## 5. System & MLOps Scope

1. **Modular codebase (`src/`):** data loading, causal feature engineering, training, inference, and monitoring.
2. **Five reproducible notebooks (`notebooks/`):** EDA, features, modeling, evaluation, and API demo — importing from `src/` only.
3. **Model suite:** Logistic Regression (baseline), Random Forest, XGBoost, LSTM (PyTorch), and an ensemble.
4. **MLflow:** experiment tracking, parameter/metric/artifact logging, data versioning, model registry, and champion promotion.
5. **Serving & Demo:** FastAPI (`/health`, `/model-info`, `/predict`, `/predict/batch`), cycle-by-cycle test engine simulator, and Streamlit dashboard.
6. **Monitoring & Retraining:** prediction/latency logging, PSI/KS drift checks, performance tracking when labels arrive, and automated retraining with champion-vs-challenger gating and rollback.
7. **Engineering quality:** Docker & `docker-compose`, `pytest` unit tests, GitHub Actions CI, and comprehensive documentation.

---

## 6. Acceptance Checklist Mapping (PDF p. 11)

| # | Requirement | Planned Evidence |
|---|---|---|
| 1 | Dataset source, licence, labels, feature definitions | `docs/data_and_preprocessing.md`, data dictionary |
| 2 | Train/val/test separation justified, leakage addressed | `notebooks/01_data_eda.ipynb`, `src/data/` |
| 3 | Final metrics from held-out data + limitations | `reports/evaluation_report.md`, `notebooks/04_evaluation.ipynb` |
| 4 | Same preprocessing in training and inference | Saved pipeline in `src/features/` & `src/inference/`, used by `api/` |
| 5 | API and web interface demonstrated | `api/`, `dashboard/`, `simulator/`, `notebooks/05_api_demo.ipynb` |
| 6 | Experiments, versions, monitoring, retraining documented | MLflow records, `reports/mlops_report.md`, `src/monitoring/` |
| 7 | Final report & presentation with live/recorded demo | `reports/final_report.md`, `docs/presentation_slides.md`, `docs/demo_script.md` |
