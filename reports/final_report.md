# Final Report: AI-Powered Predictive Maintenance for Industrial Equipment

**Course:** AI Platforms — Alexandria National University  
**Project:** Project 8 (Selected DEPI Project — Microsoft ML Projects, Round 2)  
**Repository:** `https://github.com/X-MOSAB/predictive-maintenance-mlops`  
**Licence:** MIT

---

## 1. Executive Summary

This project delivers a complete, reproducible, containerized **predictive maintenance and MLOps platform** built on the official **NASA C-MAPSS (`FD001`)** turbofan degradation dataset (`data_version: ae9e90404ec8fea1`).

The system predicts whether an engine will fail within the next **N = 30 operational cycles**, enabling proactive maintenance scheduling before unplanned breakdown. On the **untouched official NASA test set (`test_FD001.txt`, 100 unseen engines)**:
- **Champion Model (`logistic_regression`, threshold = `0.095`):**
  - **All cycles (`13,096` rows, `332` positive):** Recall = **`97.59%`**, Precision = **`66.80%`**, F1 = **`79.31%`**, ROC-AUC = **`0.9985`**, PR-AUC = **`0.9499`**, Total Cost = **`241.0`** (`8` FN, `161` FP).
  - **Last observed cycle per engine (`100` engines, `25` positive):** **Recall = `100.0%` (`0` missed failures)**, Precision = **`89.29%`**, F1 = **`94.34%`**, ROC-AUC = **`0.9984`**, PR-AUC = **`0.9952`**.
- **Error Profile:** 100% of the 8 missed cycles occurred at `RUL >= 20` (median `30.0`, right on the decision boundary), and 96.9% of false alarms occurred at `RUL <= 50` (early wear-out warnings).

---

## 2. Data, Scope & Honesty Note

- **Dataset:** Official NASA C-MAPSS `FD001` (`train_FD001.txt`: 20,631 rows / 100 engines; `test_FD001.txt`: 13,096 rows / 100 engines; zero missing values; zero duplicates).
- **Sensor Honesty:** C-MAPSS simulates turbofan thermal, pressure, speed, bleed, and flow channels. It contains **no real vibration or humidity channels**; all 21 sensors are documented verbatim in `docs/data_and_preprocessing.md`.
- **Zero-Leakage Guarantee:**
  1. Unit-level `GroupKFold(n_splits=5)` by `unit_id` (no engine appears in both train and validation).
  2. Strictly **causal** feature engineering ($t' \le t$ within each `unit_id`), verified by automated `pytest` perturbation testing.
  3. Preprocessing (`SimpleImputer` + `StandardScaler`) fitted strictly inside training folds.
  4. Official NASA test set untouched until the final evaluation step.

---

## 3. Feature Engineering & Ablation

Using 5-fold `GroupKFold` CV (`C_FN=10, C_FP=1`), each causal feature group was tested incrementally:

| Feature Configuration | Features | CV ROC-AUC | CV PR-AUC | CV F1 | CV Recall | CV Cost |
|---|---:|---:|---:|---:|---:|---:|
| `raw_only` | `16` | `0.9893` | `0.9515` | `0.8290` | `0.9448` | `2,747` |
| `raw+rolling` | `196` | `0.9943` | `0.9719` | `0.8922` | `0.9413` | `2,343` |
| `raw+rolling+roc` | `226` | `0.9942` | `0.9716` | `0.8930` | `0.9410` | `2,346` |
| `raw+rolling+roc+ema` | `256` | `0.9946` | `0.9729` | `0.8975` | `0.9448` | `2,208` |
| **`raw+rolling+roc+ema+trend` (Selected)** | **`286`** | **`0.9981`** | **`0.9898`** | **`0.9408`** | **`0.9665`** | **`1,313`** |
| `all_groups_incl_fft` | `316` | `0.9983` | `0.9909` | `0.9419` | `0.9652` | `1,341` |

Engine-relative causal trends (`baseline_delta` + `slope20`) produced the largest gain, cutting cost by >40% over rolling+EMA alone. FFT added marginal ranking gain at higher cost and latency and was excluded from the production bundle.

---

## 4. Model Comparison & Champion Selection

Five model families were trained and evaluated (`Logistic Regression`, `Random Forest`, `XGBoost`, `PyTorch LSTM`, and soft-voting `Ensemble`). Details and full confusion matrices are reported in [evaluation_report.md](evaluation_report.md).

**Key Engineering Finding:** Once causal degradation features normalized each engine relative to its own operating baseline, the regularized **Logistic Regression** (`C=0.5`, `class_weight="balanced"`) outperformed tuned tree ensembles and the LSTM on both CV cost (`836`) and held-out test cost (`241`), while delivering ~30 ms inference latency per engine.

---

## 5. Business Impact

Replacing reactive maintenance with a **30-cycle early warning** system directly impacts three operational KPIs:
1. **Less Unplanned Downtime:** Catching **100% of near-failure test engines** (and **97.59%** of all imminent-failure cycles) eliminates surprise breakdowns before failure.
2. **Lower Maintenance Cost:** Shifting from emergency repairs to scheduled inspections reduces total misclassification cost dramatically when missed failures are 10× costlier than inspections.
3. **Longer Equipment Life & Smarter Inventory:** High-risk alerts (`RUL <= 30`) give supply chains lead time to procure spare parts without over-replacing healthy engines (median false alarm occurs at `RUL = 35` cycles, just 5 cycles early).

*Note on Cost Quantification:* Because NASA C-MAPSS does not include dollar figures, we report relative cost units (`C_FN = 10`, `C_FP = 1`) rather than invented monetary savings. Real operators plug in their exact downtime and inspection costs to recalibrate `threshold`.

---

## 6. MLOps & Deployment Summary

- **MLflow Registry:** Experiment tracking + registered champion `turbofan_failure_classifier` (`v1`).
- **FastAPI Service:** `/health`, `/model-info`, `/predict`, `/predict/batch` with Pydantic validation and JSONL telemetry logging.
- **Training–Serving Parity Catch:** During live API verification, passing only a 30-cycle tail window caused `baseline_delta` skew on degraded unit `31` (`prob=0.024` vs true `RUL=8`). Switching to the full causal observed prefix restored exact parity (`prob=1.000`, `risk=HIGH`, `latency=29.2ms`).
- **Monitoring & Retraining:** PSI/KS drift checks (`scripts/retrain.py --check-drift-only`), automated champion-vs-challenger gating, and instant `--rollback`.
- **Docker, Tests & CI:** One-command `docker-compose up --build`, 6 passing `pytest` tests, and GitHub Actions CI.

---

## 7. Final Acceptance Checklist Evidence (PDF p. 11)

| # | Requirement | Evidence |
|---|---|---|
| 1 | Dataset source, licence, labels, feature definitions documented | `docs/data_and_preprocessing.md`, `scripts/download_data.py` |
| 2 | Train/val/test separation justified, leakage addressed | `src/data/loader.py`, `notebooks/01_data_eda.ipynb`, `tests/test_pipeline.py` |
| 3 | Final metrics from held-out data + limitations | `reports/evaluation_report.md`, `notebooks/04_evaluation.ipynb` |
| 4 | Same preprocessing in training and inference | `models/champion_bundle.joblib`, `src/inference/predictor.py`, `api/main.py` |
| 5 | API and web interface demonstrated | `api/main.py`, `dashboard/app.py`, `simulator/replay.py`, `notebooks/05_api_demo.ipynb` |
| 6 | Experiments, versions, monitoring, retraining documented | `mlflow.db`, `reports/mlops_report.md`, `src/monitoring/monitor.py`, `scripts/retrain.py` |
| 7 | Final report & presentation with demo | `reports/final_report.md`, `docs/presentation_slides.md`, `docs/demo_script.md` |
