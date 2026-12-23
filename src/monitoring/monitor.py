"""Production monitoring helpers: JSONL logging, PSI/KS drift detection, performance tracking."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.training.metrics import compute_binary_metrics


class PredictionLogger:
    """Appends structured prediction & latency records to a JSONL log."""

    def __init__(self, log_path: str | Path = "monitoring_logs/predictions.jsonl") -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(
        self,
        unit_id: int,
        cycle: int,
        failure_probability: float,
        predicted_label: int,
        risk_level: str,
        latency_ms: float,
        model_version: str,
        latest_sensors: dict[str, float] | None = None,
    ) -> None:
        record: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "unit_id": int(unit_id),
            "cycle": int(cycle),
            "failure_probability": float(failure_probability),
            "predicted_label": int(predicted_label),
            "risk_level": str(risk_level),
            "latency_ms": round(float(latency_ms), 3),
            "model_version": str(model_version),
        }
        if latest_sensors is not None:
            record["sensors"] = {k: float(v) for k, v in latest_sensors.items()}
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def read_all(self) -> list[dict[str, Any]]:
        if not self.log_path.exists():
            return []
        rows: list[dict[str, Any]] = []
        with self.log_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows


def compute_psi(
    reference: np.ndarray,
    current: np.ndarray,
    n_bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """Population Stability Index using quantile bins derived from reference data.

    Interpretation:
      < 0.10 : no significant drift
      0.10-0.20 : moderate drift (monitor)
      >= 0.20 : significant drift (trigger investigation / retraining)
    """
    ref = np.asarray(reference, dtype=np.float64)
    cur = np.asarray(current, dtype=np.float64)
    ref = ref[np.isfinite(ref)]
    cur = cur[np.isfinite(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(ref, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    ref_pct = np.clip(ref_counts / len(ref), eps, 1.0)
    cur_pct = np.clip(cur_counts / len(cur), eps, 1.0)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def compute_drift_report(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    sensor_cols: list[str],
    psi_warning: float = 0.10,
    psi_drift: float = 0.20,
    ks_alpha: float = 0.05,
) -> dict[str, Any]:
    """Compare sensor distributions between reference (train) and current data."""
    per_feature: dict[str, dict[str, Any]] = {}
    drifted_features: list[str] = []

    for col in sensor_cols:
        if col not in reference_df.columns or col not in current_df.columns:
            continue
        ref_vals = reference_df[col].to_numpy(dtype=np.float64)
        cur_vals = current_df[col].to_numpy(dtype=np.float64)
        psi = compute_psi(ref_vals, cur_vals)
        ks_stat, ks_p = ks_2samp(ref_vals, cur_vals)
        if psi >= psi_drift:
            status = "DRIFT"
            drifted_features.append(col)
        elif psi >= psi_warning:
            status = "WARNING"
        else:
            status = "OK"
        per_feature[col] = {
            "psi": round(psi, 4),
            "ks_stat": round(float(ks_stat), 4),
            "ks_pvalue": round(float(ks_p), 6),
            "ks_rejected": bool(ks_p < ks_alpha),
            "status": status,
        }

    n_checked = len(per_feature)
    drift_share = len(drifted_features) / max(n_checked, 1)
    overall_drift = len(drifted_features) >= max(2, int(np.ceil(0.2 * n_checked)))

    return {
        "n_reference_rows": int(len(reference_df)),
        "n_current_rows": int(len(current_df)),
        "n_features_checked": n_checked,
        "drifted_features": drifted_features,
        "drift_share": round(drift_share, 4),
        "retraining_recommended": bool(overall_drift),
        "per_feature": per_feature,
    }


def evaluate_logged_predictions(
    logged_records: list[dict[str, Any]],
    ground_truth_df: pd.DataFrame,
    threshold: float = 0.5,
    fn_cost: float = 10.0,
    fp_cost: float = 1.0,
) -> dict[str, Any]:
    """Track realized metrics when true labels arrive for logged (unit_id, cycle) rows."""
    if not logged_records:
        return {"matched_rows": 0, "metrics": None}
    log_df = pd.DataFrame(logged_records)
    merged = log_df.merge(
        ground_truth_df[["unit_id", "cycle", "label"]],
        on=["unit_id", "cycle"],
        how="inner",
    )
    if merged.empty:
        return {"matched_rows": 0, "metrics": None}
    metrics = compute_binary_metrics(
        y_true=merged["label"].to_numpy(),
        y_prob=merged["failure_probability"].to_numpy(),
        threshold=threshold,
        fn_cost=fn_cost,
        fp_cost=fp_cost,
    )
    return {
        "matched_rows": int(len(merged)),
        "avg_latency_ms": round(float(merged["latency_ms"].mean()), 3),
        "p95_latency_ms": round(float(merged["latency_ms"].quantile(0.95)), 3),
        "metrics": metrics,
    }
