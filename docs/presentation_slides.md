# Business Stakeholder Presentation Slides

> Ready-to-present slide deck outline (10 slides, ~10 minutes including live demo).

---

### Slide 1 · Title
**AI-Powered Predictive Maintenance for Industrial Equipment**  
Reducing Unplanned Downtime with Real-Time Failure Alerts  
*Alexandria National University · AI Platforms — Project 8*

### Slide 2 · The Business Problem
- Unplanned equipment failures halt operations, inflate emergency repair costs, and risk safety.
- Calendar-based maintenance wastes healthy component life and spare parts.
- **Goal:** Predict failure **30 operational cycles ahead** so maintenance is scheduled, not reactive.

### Slide 3 · Data & Scope Transparency
- **Dataset:** Official NASA C-MAPSS `FD001` turbofan degradation simulation (100 train / 100 test engines, zero missing values).
- **Honesty Note:** Contains thermal, pressure, speed, bleed & flow channels (no real vibration/humidity sensors).
- **Target:** Binary risk alert (`RUL <= 30 cycles`), matching how maintenance teams make decisions.

### Slide 4 · System Architecture
- End-to-end pipeline: **NASA Data → Causal Feature Pipeline → MLflow Registry → FastAPI → Live Dashboard & Alerts → Drift Monitor & Retraining**.
- Same preprocessing bundle runs in training and production (zero training–serving skew).

### Slide 5 · What Drives Failure Risk?
- Feature ablation proved engine-relative causal trends (`baseline_delta`, `slope20`, rolling means) cut expected cost by **>50%** vs raw sensors (`2,747` → `1,313`).
- Top signals: engine cycle age, HPC/LPT temperatures & pressures, fan/core speeds, and fuel-flow ratio.

### Slide 6 · Held-Out Test Performance (100 Unseen Engines)
- **Champion Model:** Logistic Regression (`threshold = 0.095`, tuned for `10:1` FN:FP cost ratio).
- **Last-cycle benchmark (100 engines):** **100% Recall (0 missed failures)**, 89.3% Precision, **94.3% F1**, **0.9984 ROC-AUC**.
- **All test cycles (13,096 rows):** **97.59% Recall**, 66.8% Precision, **0.9985 ROC-AUC**, **0.9499 PR-AUC**.
- All 8 missed cycles were right on the boundary (`RUL >= 20`); 96.9% of false alarms were early warnings (`RUL <= 50`).

### Slide 7 · Live Demo Flow
1. Start API + Dashboard + MLflow (`docker-compose up --build`).
2. Replay held-out test engines cycle-by-cycle via `simulator/replay.py`.
3. Watch `failure_probability` climb and trigger `HIGH` risk alerts (~30 ms latency).
4. Inspect live sensor telemetry and alert log in Streamlit.

### Slide 8 · Production Reliability & MLOps
- **MLflow:** Tracks every run, dataset hash (`ae9e90404ec8fea1`), and champion model version.
- **Monitoring:** Logs every prediction + latency; PSI/KS tests detect sensor drift automatically.
- **Automated Retraining:** Promotes a challenger only if it beats the champion on CV cost, with one-command rollback.
- **CI/CD:** Docker Compose + `pytest` + GitHub Actions CI.

### Slide 9 · Business Impact & Next Steps
- **Impact:** Fewer unplanned breakdowns, targeted inspections, longer asset life, and better spare-parts planning.
- **Limitations:** Single operating condition (`FD001`), simulated data, relative cost ratio (`10:1`).
- **Next Steps:** Extend to `FD002`–`FD004`, calibrate cost matrix with real plant figures, pilot on live plant telemetry.

### Slide 10 · Q&A & Live Discussion
- Repository: `https://github.com/X-MOSAB/predictive-maintenance-mlops`
- Key Evidence: Evaluation Report, MLOps Report, 5 Reproducible Notebooks, Live API & Dashboard.
