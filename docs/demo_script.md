# Live Demo Script (5–7 Minutes)

**Team:** 2 Members (Alexandria National University · AI Platforms — Project 8)

## Pre-Demo Checklist
1. Ensure raw data is downloaded: `python scripts/download_data.py --output-dir data/raw --subsets FD001`
2. Ensure champion model exists in `models/champion_bundle.joblib` and `models/champion_metadata.json`
3. Start services (either Docker or local terminals):
   - **Option A (Docker):** `docker-compose up --build`
   - **Option B (Local):**
     - Terminal 1 (API): `uvicorn api.main:app --host 0.0.0.0 --port 8000`
     - Terminal 2 (Dashboard): `streamlit run dashboard/app.py --server.port 8501`
     - Terminal 3 (MLflow UI): `mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000`

## Step-by-Step Walkthrough

### 1. Problem & Data Honesty (1 min — Member A)
- State the goal: predict whether a turbofan engine will fail within **N = 30 cycles** so maintenance happens before breakdown.
- Highlight the **NASA C-MAPSS FD001** dataset, 100 train / 100 test engines, and the honesty note (no real vibration or humidity sensors).
- Show the **unit-level split** + **causal feature check** proving zero data leakage.

### 2. Modeling & MLflow Registry (1.5 min — Member B)
- Open MLflow UI (`http://localhost:5000`) and show the logged experiments (`logistic_regression`, `random_forest`, `xgboost`, `ensemble_lr_rf_xgb`, `lstm_pytorch`) plus the registered champion model with SHA-256 `data_version`.
- Explain why threshold optimization used `C_FN = 10`, `C_FP = 1` on validation data only.

### 3. Live FastAPI & Simulator Replay (2 min — Member B)
- Open Swagger docs (`http://localhost:8000/docs`) and show `/health` and `/model-info`.
- Run the cycle-by-cycle simulator on held-out test engines:
  ```bash
  python simulator/replay.py --api-url http://localhost:8000 --units 24 31 49 81 --step 5 --delay 0.1
  ```
- Point out how `failure_probability` rises as `true_RUL` approaches 30, triggering `risk_level: HIGH` and `alert_flag: true`.

### 4. 12-Page Streamlit SaaS Dashboard & Advanced Features (2.5 min — Member A)
- Open `http://localhost:8501` and walk through:
  - **Digital Twin Simulator (Page 10):** Select Engine `31`, click **Start / Restart**, step forward, and show live Failure Probability, RUL, and Anomaly Score.
  - **Explainable AI (Page 5):** Compute local SHAP contributions for Engine `31` (note: statistical model contribution, not physical causation).
  - **Maintenance Tickets & Pending Approvals (Pages 8–9):** Create a high-risk ticket and approve it as a human engineer.
  - **AI Maintenance Copilot (Page 7):** Ask *"Why is Engine 31 flagged and what inspection steps should we consider?"* (grounded in SQLite + local RAG).
  - **Cost Optimization (Page 11):** Adjust reactive repair/downtime assumptions and show estimated savings.
- Run the drift check & retraining policy demo:
  ```bash
  python scripts/retrain.py --check-drift-only
  ```

### 5. Business Impact & Limitations (1 min — Both)
- Summarize why fewer missed failures (`Recall`) reduces unplanned downtime and spare-part waste.
- State honest limitations: single operating condition (`FD001`), simulated data, and calibrated cost assumptions required for real plants.
