"""Unified inference service guaranteeing identical preprocessing in training and serving."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd

from src.features import build_causal_features

RiskLevel = Literal["LOW", "MEDIUM", "HIGH"]


def map_risk_level(prob: float, low_max: float = 0.30, medium_max: float = 0.60) -> RiskLevel:
    if prob < low_max:
        return "LOW"
    if prob < medium_max:
        return "MEDIUM"
    return "HIGH"


class PredictiveMaintenanceService:
    """Loads a saved champion artifact bundle and runs causal inference."""

    def __init__(self, model_dir: str | Path = "models") -> None:
        self.model_dir = Path(model_dir)
        self.metadata_path = self.model_dir / "champion_metadata.json"
        self.bundle_path = self.model_dir / "champion_bundle.joblib"
        self.metadata: dict[str, Any] = {}
        self.pipeline = None
        self.model = None
        self.active_sensors: list[str] = []
        self.feature_cols: list[str] = []
        self.feature_groups: tuple[str, ...] = ()
        self.rolling_windows: tuple[int, ...] = (5, 10, 20)
        self.ema_spans: tuple[int, ...] = (5, 15)
        self.fft_window: int = 20
        self.threshold: float = 0.5
        self.low_max: float = 0.30
        self.medium_max: float = 0.60
        self.loaded = False

    def load(self) -> None:
        if not self.bundle_path.exists() or not self.metadata_path.exists():
            raise FileNotFoundError(
                f"Champion artifacts not found in {self.model_dir}. Run training first."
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
        self.threshold = float(self.metadata["threshold"])
        risk = self.metadata.get("risk_levels", {})
        self.low_max = float(risk.get("low_max", 0.30))
        self.medium_max = float(risk.get("medium_max", 0.60))
        self.loaded = True

    def _ensure_loaded(self) -> None:
        if not self.loaded:
            self.load()

    def predict_window(self, unit_id: int, cycles_records: list[dict[str, Any]]) -> dict[str, Any]:
        """Predict failure risk at the latest cycle given a causal window of recent cycles."""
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
        prob = float(self.model.predict_proba(X_scaled)[0, 1])
        alert = bool(prob >= self.threshold)
        risk = map_risk_level(prob, self.low_max, self.medium_max)
        latest_cycle = int(df["cycle"].iloc[-1])

        return {
            "unit_id": int(unit_id),
            "cycle": latest_cycle,
            "window_length": int(len(df)),
            "failure_probability": round(prob, 6),
            "risk_level": risk,
            "alert_flag": alert,
            "predicted_label": int(alert),
            "threshold_used": round(self.threshold, 4),
            "model_name": str(self.metadata.get("model_name", "unknown")),
            "model_version": str(self.metadata.get("model_version", "unknown")),
        }

    def predict_batch(self, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        self._ensure_loaded()
        return [
            self.predict_window(unit_id=item["unit_id"], cycles_records=item["cycles"])
            for item in items
        ]

    def model_info(self) -> dict[str, Any]:
        self._ensure_loaded()
        return {
            "model_name": self.metadata.get("model_name"),
            "model_version": self.metadata.get("model_version"),
            "dataset_id": self.metadata.get("dataset_id"),
            "data_version": self.metadata.get("data_version"),
            "failure_horizon_cycles": self.metadata.get("failure_horizon_cycles"),
            "threshold": self.metadata.get("threshold"),
            "risk_levels": self.metadata.get("risk_levels"),
            "active_sensors": self.active_sensors,
            "n_features": len(self.feature_cols),
            "feature_groups": list(self.feature_groups),
            "validation_metrics": self.metadata.get("validation_metrics"),
            "test_metrics": self.metadata.get("test_metrics"),
        }
