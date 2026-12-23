# SHAP Explainable AI

## Overview
PredictX provides online, per-engine model explainability via `src/explainability/shap_service.py` (`SHAPExplainabilityService`).

## Explainer Selection
- **LinearExplainer:** Used for `LogisticRegression` (the baseline champion) against a zero-mean standardized reference background.
- **TreeExplainer:** Used for tree-based models (`RandomForestClassifier`, `XGBClassifier`).
- **Fallback:** Deterministic standardized coefficient attribution when an unsupported model type is loaded.

## Important Epistemic Boundary
> **SHAP values quantify statistical feature contributions to the model's prediction relative to a baseline. They do NOT prove physical causation.** Correlated turbofan channels (e.g., `s4` T50 and `s11` Ps30) may share attribution.

## API & Dashboard
- `GET /explain/{engine_id}`: Returns failure probability, risk level, `explainer_type`, top contributing features, SHAP values, and a human-readable summary.
- `GET /explain/global/importance`: Returns global feature importance.
- **Dashboard:** Page `5. Explainable AI`.
