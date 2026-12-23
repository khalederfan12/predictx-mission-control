"""Remaining Useful Life (RUL) target capping, metrics, and inference service.

Kept strictly separate from binary failure classification (RUL <= 30).
Uses piecewise-linear RUL capping at RUL_MAX = 125 cycles, which is standard
in NASA C-MAPSS literature because early healthy cycles show negligible degradation.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from src.features import build_causal_features

UrgencyLevel = Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]


def cap_rul(rul: np.ndarray | pd.Series, rul_max: int = 125) -> np.ndarray:
    """Apply piecewise-linear upper cap to Remaining Useful Life targets."""
    arr = np.asarray(rul, dtype=np.float64)
    return np.clip(arr, 0.0, float(rul_max))


def nasa_scoring_function(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Official NASA C-MAPSS asymmetric RUL scoring function (Saxena et al., 2008).

    Penalizes late predictions (y_pred > y_true, i.e., over-estimating remaining life)
    more heavily (dividing by 10) than early predictions (dividing by 13).
    Lower score is better (0.0 is perfect).
    """
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    d = yp - yt
    scores = np.where(d < 0.0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)
    return float(np.sum(scores))


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, R^2, and NASA asymmetric score."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.clip(np.asarray(y_pred, dtype=np.float64), 0.0, None)
    nasa_total = nasa_scoring_function(yt, yp)
    return {
        "mae": round(float(mean_absolute_error(yt, yp)), 4),
        "rmse": round(float(root_mean_squared_error(yt, yp)), 4),
        "r2": round(float(r2_score(yt, yp)), 4),
        "nasa_score": round(nasa_total, 2),
        "nasa_score_mean": round(nasa_total / max(len(yt), 1), 4),
    }


def map_rul_urgency(
    predicted_rul: float,
    critical_max: float = 20.0,
    high_max: float = 40.0,
    medium_max: float = 80.0,
) -> tuple[UrgencyLevel, str]:
    """Map predicted RUL cycles to maintenance urgency and health status."""
    if predicted_rul <= critical_max:
        return "CRITICAL", "CRITICAL_DEGRADATION"
    if predicted_rul <= high_max:
        return "HIGH", "WARNING_DEGRADATION"
    if predicted_rul <= medium_max:
        return "MEDIUM", "MODERATE_WEAR"
    return "LOW", "HEALTHY"


class RULPredictionService:
    """Loads a saved RUL regression bundle and predicts remaining useful life."""

    def __init__(self, model_dir: str | Path = "models") -> None:
        self.model_dir = Path(model_dir)
        self.metadata_path = self.model_dir / "rul_metadata.json"
        self.bundle_path = self.model_dir / "rul_bundle.joblib"
        self.metadata: dict[str, Any] = {}
        self.pipeline = None
        self.model = None
        self.active_sensors: list[str] = []
        self.feature_cols: list[str] = []
        self.feature_groups: tuple[str, ...] = ()
        self.rolling_windows: tuple[int, ...] = (5, 10, 20)
        self.ema_spans: tuple[int, ...] = (5, 15)
        self.fft_window: int = 20
        self.rul_max: int = 125
        self.loaded = False

    def load(self) -> None:
        if not self.bundle_path.exists() or not self.metadata_path.exists():
            raise FileNotFoundError(
                f"RUL artifacts not found in {self.model_dir}. Run scripts/train_rul_and_anomaly.py first."
            )
        bundle = joblib.load(self.bundle_path)
        self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        self.pipeline = bundle["preprocessing_pipeline"]
        self.model = bundle["model"]
        self.active_sensors = list(bundle["active_sensors"])
        self.feature_cols = list(bundle["feature_cols"])
        self.feature_groups = tuple(bundle["feature_groups"])
        self.rolling_windows = tuple(bundle["rolling_windows"])
        self.ema_spans = tuple(bundle["ema_spans"])
        self.fft_window = int(bundle["fft_window"])
        self.rul_max = int(self.metadata.get("rul_max", 125))
        self.loaded = True

    def _ensure_loaded(self) -> None:
        if not self.loaded:
            self.load()

    def predict_window(self, unit_id: int, cycles_records: list[dict[str, Any]]) -> dict[str, Any]:
        """Predict RUL (in cycles) at the latest cycle using causal features."""
        self._ensure_loaded()
        if not cycles_records:
            raise ValueError("Window must contain at least one cycle record.")

        df = pd.DataFrame(cycles_records)
        if "unit_id" not in df.columns:
            df["unit_id"] = int(unit_id)
        if "cycle" not in df.columns:
            raise ValueError("Each cycle record must include 'cycle'.")
        missing_sensors = [s for s in self.active_sensors if s not in df.columns]
        if missing_sensors:
            raise ValueError(f"Missing required sensor fields: {missing_sensors}")

        df = df.sort_values("cycle").reset_index(drop=True)
        feats = build_causal_features(
            df=df,
            sensor_cols=self.active_sensors,
            rolling_windows=self.rolling_windows,
            ema_spans=self.ema_spans,
            fft_window=self.fft_window,
            groups=self.feature_groups,
            include_cycle=True,
        )
        X_last = feats[self.feature_cols].iloc[[-1]].to_numpy(dtype=np.float64)
        X_scaled = self.pipeline.transform(X_last)
        raw_pred = float(self.model.predict(X_scaled)[0])
        pred_rul = float(np.clip(raw_pred, 0.0, float(self.rul_max)))
        urgency, health_status = map_rul_urgency(pred_rul)
        latest_cycle = int(df["cycle"].iloc[-1])

        return {
            "engine_id": int(unit_id),
            "cycle": latest_cycle,
            "predicted_rul_cycles": round(pred_rul, 2),
            "estimated_health_status": health_status,
            "urgency_level": urgency,
            "rul_cap_max": self.rul_max,
            "model_name": str(self.metadata.get("model_name", "unknown")),
            "model_version": str(self.metadata.get("model_version", "v1")),
            "prediction_timestamp": datetime.now(timezone.utc).isoformat(),
        }
