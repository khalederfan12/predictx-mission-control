"""FastAPI end-to-end integration tests using TestClient."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression, Ridge

import api.main as api_main
from src.anomaly import AnomalyDetectionService
from src.data import SENSOR_COLS
from src.db import init_db
from src.explainability import SHAPExplainabilityService
from src.features import build_causal_features, build_preprocessing_pipeline
from src.inference import PredictiveMaintenanceService
from src.rul import RULPredictionService


def _synthetic_cycles(n: int = 25) -> list[dict]:
    rng = np.random.default_rng(11)
    rows = []
    for c in range(1, n + 1):
        rec = {"cycle": c, "op_setting_1": 0.0, "op_setting_2": 0.0, "op_setting_3": 100.0}
        for s in SENSOR_COLS:
            rec[s] = float(100.0 + 0.15 * c + rng.normal(0, 0.2))
        rows.append(rec)
    return rows


def _setup_test_models(model_dir: Path) -> None:
    sensors = ["s2", "s3", "s4", "s7", "s11", "s12"]
    rows = _synthetic_cycles(30)
    df = pd.DataFrame(rows)
    df["unit_id"] = 1
    feats = build_causal_features(
        df, sensor_cols=sensors, groups=("raw", "rolling"), rolling_windows=(5,), ema_spans=(5,), fft_window=10
    )
    fcols = list(feats.columns)
    X = feats[fcols].to_numpy(dtype=np.float64)
    y_cls = np.array([0] * 18 + [1] * 12)
    y_rul = np.linspace(120, 5, len(X))

    pipe = build_preprocessing_pipeline()
    Xs = pipe.fit_transform(X)
    clf = LogisticRegression(random_state=42).fit(Xs, y_cls)
    reg = Ridge(alpha=1.0).fit(Xs, y_rul)

    joblib.dump({
        "preprocessing_pipeline": pipe, "model": clf, "active_sensors": sensors,
        "feature_cols": fcols, "feature_groups": ["raw", "rolling"],
        "rolling_windows": [5], "ema_spans": [5], "fft_window": 10,
    }, model_dir / "champion_bundle.joblib")
    (model_dir / "champion_metadata.json").write_text(json.dumps({
        "model_name": "logistic_regression", "model_version": "v1", "threshold": 0.5,
        "risk_levels": {"low_max": 0.3, "medium_max": 0.6},
    }), encoding="utf-8")

    joblib.dump({
        "preprocessing_pipeline": pipe, "model": reg, "active_sensors": sensors,
        "feature_cols": fcols, "feature_groups": ["raw", "rolling"],
        "rolling_windows": [5], "ema_spans": [5], "fft_window": 10,
    }, model_dir / "rul_bundle.joblib")
    (model_dir / "rul_metadata.json").write_text(json.dumps({
        "model_name": "ridge_regressor", "model_version": "v1", "rul_max": 125,
    }), encoding="utf-8")

    X_anom = df[sensors].to_numpy(dtype=np.float64)
    ap = build_preprocessing_pipeline()
    Xa = ap.fit_transform(X_anom)
    iso = IsolationForest(n_estimators=30, contamination=0.05, random_state=42).fit(Xa)
    inv = -iso.decision_function(Xa)
    joblib.dump({
        "preprocessing_pipeline": ap, "model": iso, "active_sensors": sensors,
        "score_min": float(np.min(inv)), "score_max": float(np.max(inv)),
        "train_means": {s: float(df[s].mean()) for s in sensors},
        "train_stds": {s: float(df[s].std(ddof=0)) for s in sensors},
    }, model_dir / "anomaly_bundle.joblib")
    (model_dir / "anomaly_metadata.json").write_text(json.dumps({
        "model_name": "isolation_forest", "model_version": "v1", "threshold": 0.70,
    }), encoding="utf-8")


def test_api_end_to_end_flows(tmp_path: Path) -> None:
    model_dir = tmp_path / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    _setup_test_models(model_dir)
    init_db(f"sqlite:///{(tmp_path / 'api_test.db').as_posix()}")

    api_main.service = PredictiveMaintenanceService(model_dir=model_dir)
    api_main.rul_service = RULPredictionService(model_dir=model_dir)
    api_main.anomaly_service = AnomalyDetectionService(model_dir=model_dir)
    api_main.shap_service = SHAPExplainabilityService(predictor=api_main.service, reports_dir=tmp_path)
    api_main.service.load()
    api_main.rul_service.load()
    api_main.anomaly_service.load()

    client = TestClient(api_main.app)

    # 1. Health, readiness, CORS & model info
    h = client.get("/health", headers={"Origin": "http://localhost:8501"})
    assert h.status_code == 200
    assert h.json()["model_loaded"] is True
    assert h.headers.get("access-control-allow-origin") == "http://localhost:8501"
    rdy = client.get("/ready")
    assert rdy.status_code == 200
    assert rdy.json()["ready"] is True
    assert client.get("/model-info").status_code == 200

    # 2. Predict, RUL, Anomaly
    cycles = _synthetic_cycles(20)
    pr = client.post("/predict", json={"unit_id": 99, "cycles": cycles})
    assert pr.status_code == 200
    assert pr.json()["unit_id"] == 99

    rr = client.post("/rul/predict", json={"engine_id": 99, "cycles": cycles})
    assert rr.status_code == 200
    assert 0.0 <= rr.json()["predicted_rul_cycles"] <= 125.0

    ar = client.post("/anomaly/detect", json={"engine_id": 99, "cycles": cycles})
    assert ar.status_code == 200
    assert 0.0 <= ar.json()["anomaly_score"] <= 1.0

    # 3. Tickets & Human Approval
    tr = client.post("/tickets", json={
        "engine_id": 99,
        "title": "Inspect Engine 99",
        "description": "High risk flagged",
        "priority": "HIGH",
        "requires_approval": True,
    })
    assert tr.status_code == 201
    tid = tr.json()["id"]
    assert tr.json()["status"] == "WAITING_FOR_APPROVAL"
    assert client.get("/approvals/pending").status_code == 200

    # AI Copilot blocked from approving
    bad_app = client.post(f"/approvals/{tid}/approve", json={"reviewer": "ai_copilot", "comments": "auto"})
    assert bad_app.status_code == 403

    good_app = client.post(f"/approvals/{tid}/approve", json={"reviewer": "eng_mosab", "comments": "ok"})
    assert good_app.status_code == 200
    assert good_app.json()["ticket_status"] == "APPROVED"

    # 4. Cost Analysis & Copilot
    cr = client.get("/cost/analysis")
    assert cr.status_code == 200
    assert "estimated_savings" in cr.json()

    cop = client.post("/copilot/chat", json={"message": "What is the status of Engine 99?", "engine_id": 99})
    assert cop.status_code == 200
    assert "Engine 99" in cop.json()["answer"]
