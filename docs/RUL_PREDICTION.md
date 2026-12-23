# Remaining Useful Life (RUL) Prediction

## Overview
PredictX models Remaining Useful Life (RUL) as a **separate regression task** alongside binary failure classification (`RUL <= 30`). Both tasks share the strictly causal feature pipeline (`src/features/pipeline.py`) and unit-level `GroupKFold` splitting (`src/data/loader.py`), while maintaining separate preprocessing pipelines, model bundles (`models/rul_bundle.joblib`), and MLflow experiments (`cmapss_fd001_rul_regression`).

## Piecewise-Linear RUL Capping (`RUL_MAX = 125`)
In NASA C-MAPSS `FD001`, engines operate normally for many initial cycles before measurable degradation begins. Predicting raw uncapped RUL (e.g., 250 vs. 210 cycles) forces regressors to fit sensor noise on healthy cycles. Following standard C-MAPSS literature, training and evaluation targets are capped at `RUL_MAX = 125`:
$$\text{RUL}_{\text{capped}}(u, t) = \min(\text{RUL}(u, t), 125)$$

## Models & Evaluation Metrics
- **Models Compared:** Ridge Regression, Random Forest Regressor, XGBoost Regressor.
- **Metrics:** MAE, RMSE, $R^2$, and the official **NASA Asymmetric Scoring Function** (Saxena et al., 2008), which penalizes late predictions ($\hat{y} > y$, dividing by $10$) more heavily than early predictions ($\hat{y} < y$, dividing by $13$).

## API & Dashboard Integration
- **Endpoint:** `POST /rul/predict`
- **Dashboard:** Page `4. Remaining Useful Life` displays model benchmarks, RUL degradation trends, urgency levels (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`), and stored prediction history.
