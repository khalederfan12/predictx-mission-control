# Task Split for a Team of 2

To finish cleanly under tight time constraints while making sure **both** members can defend the entire project orally, responsibilities are split into two balanced tracks with shared checkpoints.

| Phase | Member A (ML & Data Lead) | Member B (MLOps & Platform Lead) | Shared Checkpoint |
|---|---|---|---|
| **0 · Setup** | Review PDF spec, proposal & cost assumptions | Repo setup, architecture diagram, `.gitignore`, config | Both verify Git access & local env |
| **1 · Data & EDA** | `src/data/` loader, data dictionary, licence notes | `notebooks/01_data_eda.ipynb`, plots & PCA checks | Verify zero-leakage unit split |
| **2 · Features** | `src/features/` causal features & ablation check | Saved preprocessing pipeline & unit tests | Verify causal-only guarantee |
| **3 · Modeling** | RF, XGBoost, PyTorch LSTM, Ensemble & tuning | MLflow tracking setup, logging helper & registry | Agree on champion candidate |
| **4 · Evaluation** | Cost-sensitive threshold, SHAP, error analysis | Held-out test eval, limitations & eval report | Confirm no suspicious leakage |
| **5 · Serving** | Engine simulator & demo scenarios | FastAPI service & Streamlit dashboard | End-to-end live replay works |
| **6 · MLOps** | Monitoring metrics & drift tests (PSI/KS) | Retraining/rollback script, Docker, CI workflow | `docker-compose up` passes |
| **7 · Reports** | Final report (ML + business impact) & data docs | MLOps report, slides & demo script | Dry-run oral defense |
| **8 · Polish** | README results table & limitations review | Clean-clone test, GitHub topics/badge & final push | Final checklist verification |
