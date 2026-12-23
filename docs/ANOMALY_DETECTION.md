# Independent Anomaly Detection

## Overview
PredictX implements an unsupervised anomaly detection pipeline (`src/anomaly/detector.py`) completely independent of:
1. The supervised failure classifier (`RUL <= 30`), and
2. PSI/KS population data drift monitoring (`src/monitoring/monitor.py`).

## Training & Leakage Prevention
- **Models Compared:** `IsolationForest` and `LocalOutlierFactor(novelty=True)`.
- **Healthy Baseline Fitting:** Fitted **strictly on healthy training cycles** (`RUL > 30` in `train_FD001.txt`). Never fitted on validation folds or `test_FD001.txt`.
- **Threshold Calibration:** Decision function scores are inverted and normalized to $[0, 1]$ using training quantiles (`threshold_quantile = 0.95`).

## Sensor Integrity
Only documented NASA C-MAPSS channels (`s2, s3, s4, s6, s7, s8, s9, s11, s12, s13, s14, s15, s17, s20, s21`) are used. No vibration or humidity channels are fabricated.

## API & Dashboard
- `POST /anomaly/detect`: Returns `anomaly_score`, `is_anomaly`, `anomaly_severity`, `contributing_features` (standardized z-score deviations), and an n8n-ready `event_payload` when an anomaly is triggered.
- **Dashboard:** Page `6. Anomaly Detection`.
