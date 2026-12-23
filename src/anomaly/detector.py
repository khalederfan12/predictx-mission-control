"""Independent unsupervised anomaly detection pipeline for NASA C-MAPSS FD001.

Trained strictly on training data (never validation or test data) and kept
completely separate from supervised failure classification and PSI/KS data drift.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd

from src.data.loader import SENSOR_DESCRIPTIONS

AnomalySeverity = Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]


def map_anomaly_severity(score: float, is_anomaly: bool) -> AnomalySeverity:
    if not is_anomaly and score < 0.50:
        return "LOW"
    if score < 0.65:
        return "MEDIUM"
    if score < 0.85:
        return "HIGH"
    return "CRITICAL"


class AnomalyDetectionService:
    """Loads a saved Isolation Forest / LOF bundle and scores sensor readings."""

    def __init__(self, model_dir: str | Path = "models") -> None:
        self.model_dir = Path(model_dir)
        self.metadata_path = self.model_dir / "anomaly_metadata.json"
        self.bundle_path = self.model_dir / "anomaly_bundle.joblib"
        self.metadata: dict[str, Any] = {}
        self.pipeline = None
        self.model = None
        self.active_sensors: list[str] = []
        self.score_min: float = -0.5
        self.score_max: float = 0.5
        self.threshold: float = 0.65
        self.train_means: dict[str, float] = {}
        self.train_stds: dict[str, float] = {}
        self.loaded = False

    def load(self) -> None:
        if not self.bundle_path.exists() or not self.metadata_path.exists():
            raise FileNotFoundError(
                f"Anomaly artifacts not found in {self.model_dir}. Run scripts/train_rul_and_anomaly.py first."
            )
        bundle = joblib.load(self.bundle_path)
        self.metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        self.pipeline = bundle["preprocessing_pipeline"]
        self.model = bundle["model"]
        self.active_sensors = list(bundle["active_sensors"])
        self.score_min = float(bundle["score_min"])
        self.score_max = float(bundle["score_max"])
        self.threshold = float(self.metadata["threshold"])
        self.train_means = dict(bundle.get("train_means", {}))
        self.train_stds = dict(bundle.get("train_stds", {}))
        self.loaded = True

    def _ensure_loaded(self) -> None:
        if not self.loaded:
            self.load()

    def _normalize_raw_score(self, raw_anomaly_score: float) -> float:
        """Convert sklearn decision_function (higher=inlier) to [0, 1] anomaly score (higher=more anomalous)."""
        # We negate decision_function so higher = more anomalous
        inverted = -float(raw_anomaly_score)
        denom = max(self.score_max - self.score_min, 1e-6)
        norm = (inverted - self.score_min) / denom
        return float(np.clip(norm, 0.0, 1.0))

    def detect_window(self, engine_id: int, cycles_records: list[dict[str, Any]]) -> dict[str, Any]:
        """Detect whether the latest cycle exhibits an anomalous sensor pattern."""
        self._ensure_loaded()
        if not cycles_records:
            raise ValueError("Window must contain at least one cycle record.")

        df = pd.DataFrame(cycles_records)
        if "cycle" not in df.columns:
            raise ValueError("Each cycle record must include 'cycle'.")
        missing_sensors = [s for s in self.active_sensors if s not in df.columns]
        if missing_sensors:
            raise ValueError(f"Missing required sensor fields: {missing_sensors}")

        df = df.sort_values("cycle").reset_index(drop=True)
        latest = df.iloc[[-1]]
        X = latest[self.active_sensors].to_numpy(dtype=np.float64)
        X_scaled = self.pipeline.transform(X)

        raw_decision = float(self.model.decision_function(X_scaled)[0])
        anomaly_score = self._normalize_raw_score(raw_decision)
        is_anomaly = bool(anomaly_score >= self.threshold)
        severity = map_anomaly_severity(anomaly_score, is_anomaly)

        # Identify sensors with largest standardized deviation from healthy training baseline
        contributing: list[dict[str, Any]] = []
        for idx, s in enumerate(self.active_sensors):
            val = float(latest[s].iloc[0])
            mean = self.train_means.get(s, 0.0)
            std = max(self.train_stds.get(s, 1.0), 1e-6)
            z = (val - mean) / std
            desc = SENSOR_DESCRIPTIONS.get(s, (s, ""))[0]
            contributing.append(
                {
                    "sensor": s,
                    "description": desc,
                    "value": round(val, 4),
                    "z_score": round(float(z), 3),
                }
            )
        contributing.sort(key=lambda d: abs(d["z_score"]), reverse=True)

        return {
            "engine_id": int(engine_id),
            "cycle": int(latest["cycle"].iloc[0]),
            "anomaly_score": round(anomaly_score, 4),
            "is_anomaly": is_anomaly,
            "anomaly_severity": severity,
            "threshold_used": round(self.threshold, 4),
            "contributing_features": contributing[:5],
            "model_name": str(self.metadata.get("model_name", "isolation_forest")),
            "model_version": str(self.metadata.get("model_version", "v1")),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
