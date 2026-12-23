"""Unit tests for Phase B ML enhancements: RUL, SHAP, and Anomaly Detection."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge

from src.anomaly import AnomalyDetectionService
from src.data import SENSOR_COLS
from src.explainability import SHAPExplainabilityService
from src.features import build_causal_features, build_preprocessing_pipeline
from src.inference import PredictiveMaintenanceService
from src.rul import (
    RULPredictionService,
    cap_rul,
    compute_regression_metrics,
    map_rul_urgency,
    nasa_scoring_function,
)


def _make_cycles(n_cycles: int = 25, drift: float = 0.0) -> list[dict]:
    rng = np.random.default_rng(42)
    rows = []
    for c in range(1, n_cycles + 1):
        rec = {"cycle": c, "op_setting_1": 0.0, "op_setting_2": 0.0, "op_setting_3": 100.0}
        for s in SENSOR_COLS:
            rec[s] = float(100.0 + drift * c + rng.normal(0, 0.3))
        rows.append(rec)
    return rows


def test_rul_capping_and_nasa_score() -> None:
    raw = np.array([0, 30, 125, 200, 300])
    capped = cap_rul(raw, rul_max=125)
    assert np.array_equal(capped, np.array([0.0, 30.0, 125.0, 125.0, 125.0]))

    # Asymmetric check: over-predicting RUL by +10 (late) must cost more than under-predicting by -10 (early)
    late_score = nasa_scoring_function(np.array([20.0]), np.array([30.0]))
    early_score = nasa_scoring_function(np.array([20.0]), np.array([10.0]))
    assert late_score > early_score

    metrics = compute_regression_metrics(np.array([10.0, 20.0, 30.0]), np.array([12.0, 18.0, 31.0]))
    assert {"mae", "rmse", "r2", "nasa_score", "nasa_score_mean"} <= set(metrics.keys())
    assert map_rul_urgency(10.0)[0] == "CRITICAL"
    assert map_rul_urgency(35.0)[0] == "HIGH"
    assert map_rul_urgency(60.0)[0] == "MEDIUM"
    assert map_rul_urgency(110.0)[0] == "LOW"


def test_rul_service_inference(tmp_path: Path) -> None:
    sensors = ["s2", "s3", "s4"]
    rows = _make_cycles(30, drift=0.2)
    df = pd.DataFrame(rows)
    df["unit_id"] = 1
    feats = build_causal_features(df, sensor_cols=sensors, groups=("raw", "rolling"), rolling_windows=(5,), ema_spans=(5,), fft_window=10)
    fcols = list(feats.columns)
    X = feats[fcols].to_numpy(dtype=np.float64)
    y = np.linspace(125, 10, len(X))

    pipe = build_preprocessing_pipeline()
    Xs = pipe.fit_transform(X)
    reg = Ridge(alpha=1.0).fit(Xs, y)

    joblib.dump({
        "preprocessing_pipeline": pipe,
        "model": reg,
        "active_sensors": sensors,
        "feature_cols": fcols,
        "feature_groups": ["raw", "rolling"],
        "rolling_windows": [5],
        "ema_spans": [5],
        "fft_window": 10,
    }, tmp_path / "rul_bundle.joblib")
    (tmp_path / "rul_metadata.json").write_text(json.dumps({
        "model_name": "ridge_regressor", "model_version": "v1", "rul_max": 125
    }), encoding="utf-8")

    svc = RULPredictionService(model_dir=tmp_path)
    out = svc.predict_window(unit_id=7, cycles_records=rows)
    assert out["engine_id"] == 7
    assert 0.0 <= out["predicted_rul_cycles"] <= 125.0
    assert out["urgency_level"] in {"LOW", "MEDIUM", "HIGH", "CRITICAL"}


@pytest.mark.parametrize("model_kind", ["logistic", "rf"])
def test_shap_explainability_service(tmp_path: Path, model_kind: str) -> None:
    sensors = ["s2", "s3", "s4"]
    rows = _make_cycles(25, drift=0.3)
    df = pd.DataFrame(rows)
    df["unit_id"] = 1
    feats = build_causal_features(df, sensor_cols=sensors, groups=("raw", "rolling"), rolling_windows=(5,), ema_spans=(5,), fft_window=10)
    fcols = list(feats.columns)
    X = feats[fcols].to_numpy(dtype=np.float64)
    y = np.array([0] * 15 + [1] * 10)

    pipe = build_preprocessing_pipeline()
    Xs = pipe.fit_transform(X)
    if model_kind == "logistic":
        clf = LogisticRegression(random_state=42).fit(Xs, y)
    else:
        clf = RandomForestClassifier(n_estimators=10, random_state=42).fit(Xs, y)

    joblib.dump({
        "preprocessing_pipeline": pipe,
        "model": clf,
        "active_sensors": sensors,
        "feature_cols": fcols,
        "feature_groups": ["raw", "rolling"],
        "rolling_windows": [5],
        "ema_spans": [5],
        "fft_window": 10,
    }, tmp_path / "champion_bundle.joblib")
    (tmp_path / "champion_metadata.json").write_text(json.dumps({
        "model_name": model_kind, "model_version": "v1", "threshold": 0.5, "risk_levels": {"low_max": 0.3, "medium_max": 0.6}
    }), encoding="utf-8")

    pred_svc = PredictiveMaintenanceService(model_dir=tmp_path)
    shap_svc = SHAPExplainabilityService(predictor=pred_svc, reports_dir=tmp_path)
    exp = shap_svc.explain_window(engine_id=3, cycles_records=rows, top_k=5)
    assert exp["engine_id"] == 3
    assert len(exp["top_contributing_features"]) == 5
    assert "statistical model contributions" in exp["explanation_summary"]


def test_anomaly_detection_service(tmp_path: Path) -> None:
    sensors = ["s2", "s3", "s4"]
    normal_rows = _make_cycles(40, drift=0.0)
    df_norm = pd.DataFrame(normal_rows)
    X_norm = df_norm[sensors].to_numpy(dtype=np.float64)
    pipe = build_preprocessing_pipeline()
    Xs = pipe.fit_transform(X_norm)
    iso = IsolationForest(n_estimators=50, contamination=0.05, random_state=42).fit(Xs)

    inv = -iso.decision_function(Xs)
    s_min, s_max = float(np.min(inv)), float(np.max(inv))
    joblib.dump({
        "preprocessing_pipeline": pipe,
        "model": iso,
        "active_sensors": sensors,
        "score_min": s_min,
        "score_max": s_max,
        "train_means": {s: float(df_norm[s].mean()) for s in sensors},
        "train_stds": {s: float(df_norm[s].std(ddof=0)) for s in sensors},
    }, tmp_path / "anomaly_bundle.joblib")
    (tmp_path / "anomaly_metadata.json").write_text(json.dumps({
        "model_name": "isolation_forest", "model_version": "v1", "threshold": 0.70
    }), encoding="utf-8")

    svc = AnomalyDetectionService(model_dir=tmp_path)
    res_norm = svc.detect_window(engine_id=1, cycles_records=normal_rows)
    assert 0.0 <= res_norm["anomaly_score"] <= 1.0

    # Inject extreme out-of-distribution sensor spike
    extreme = normal_rows[:-1] + [{"cycle": 40, "op_setting_1": 0.0, "op_setting_2": 0.0, "op_setting_3": 100.0, "s2": 500.0, "s3": 500.0, "s4": 500.0}]
    res_anom = svc.detect_window(engine_id=1, cycles_records=extreme)
    assert res_anom["is_anomaly"] is True
    assert res_anom["anomaly_score"] >= res_norm["anomaly_score"]
