"""Online SHAP Explainable AI service for turbofan failure predictions.

Supports LinearExplainer (Logistic Regression), TreeExplainer (Random Forest / XGBoost),
and a deterministic linear-contribution fallback when needed.

IMPORTANT: SHAP values quantify statistical feature contributions to the model's
output relative to a reference baseline. They do NOT prove physical causation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.features import build_causal_features
from src.inference.predictor import PredictiveMaintenanceService, map_risk_level


class SHAPExplainabilityService:
    """Computes local and global SHAP explanations for the champion classifier."""

    def __init__(
        self,
        predictor: PredictiveMaintenanceService,
        reports_dir: str | Path = "reports",
    ) -> None:
        self.predictor = predictor
        self.reports_dir = Path(reports_dir)
        self._explainer = None
        self._explainer_type = "uninitialized"
        self._background: np.ndarray | None = None

    def _init_explainer(self) -> None:
        self.predictor._ensure_loaded()
        if self._explainer is not None:
            return

        model = self.predictor.model
        n_features = len(self.predictor.feature_cols)
        # Standardized space has mean 0; zero-vector background is exact for StandardScaler output
        self._background = np.zeros((1, n_features), dtype=np.float64)

        try:
            import shap  # lazy import so lightweight tests without shap still work if fallback is used

            model_type = type(model).__name__.lower()
            if "logistic" in model_type or "linear" in model_type or "ridge" in model_type:
                self._explainer = shap.LinearExplainer(model, self._background)
                self._explainer_type = "LinearExplainer"
            elif "forest" in model_type or "xgb" in model_type or "tree" in model_type:
                self._explainer = shap.TreeExplainer(model)
                self._explainer_type = "TreeExplainer"
            else:
                self._explainer = None
                self._explainer_type = "coefficient_fallback"
        except Exception:
            self._explainer = None
            self._explainer_type = "coefficient_fallback"

    def _compute_shap_vector(self, X_scaled: np.ndarray) -> tuple[np.ndarray, float]:
        self._init_explainer()
        model = self.predictor.model

        if self._explainer is not None:
            sv = self._explainer.shap_values(X_scaled)
            if isinstance(sv, list):
                sv_vec = np.asarray(sv[1], dtype=np.float64).reshape(-1)
            elif np.ndim(sv) == 3:
                sv_vec = np.asarray(sv[:, :, 1], dtype=np.float64).reshape(-1)
            else:
                sv_vec = np.asarray(sv, dtype=np.float64).reshape(-1)

            ev = getattr(self._explainer, "expected_value", 0.0)
            if isinstance(ev, (list, np.ndarray)):
                base_val = float(np.asarray(ev).ravel()[-1])
            else:
                base_val = float(ev)
            return sv_vec, base_val

        # Fallback: standardized feature * linear coefficient (exact log-odds contribution for linear models)
        if hasattr(model, "coef_"):
            coef = np.asarray(model.coef_[0], dtype=np.float64).reshape(-1)
            sv_vec = X_scaled.reshape(-1) * coef
            base_val = float(model.intercept_[0]) if hasattr(model, "intercept_") else 0.0
            return sv_vec, base_val

        # Generic perturbation-free zero fallback
        return np.zeros(X_scaled.shape[1], dtype=np.float64), 0.0

    def explain_window(
        self,
        engine_id: int,
        cycles_records: list[dict[str, Any]],
        top_k: int = 10,
    ) -> dict[str, Any]:
        """Compute local SHAP feature contributions for an engine's latest cycle."""
        self.predictor._ensure_loaded()
        if not cycles_records:
            raise ValueError("Window must contain at least one cycle record.")

        df = pd.DataFrame(cycles_records)
        if "unit_id" not in df.columns:
            df["unit_id"] = int(engine_id)
        df = df.sort_values("cycle").reset_index(drop=True)

        feats = build_causal_features(
            df=df,
            sensor_cols=self.predictor.active_sensors,
            rolling_windows=self.predictor.rolling_windows,
            ema_spans=self.predictor.ema_spans,
            fft_window=self.predictor.fft_window,
            groups=self.predictor.feature_groups,
            include_cycle=True,
        )
        X_last = feats[self.predictor.feature_cols].iloc[[-1]].to_numpy(dtype=np.float64)
        X_scaled = self.predictor.pipeline.transform(X_last)
        prob = float(self.predictor.model.predict_proba(X_scaled)[0, 1])
        risk_level = map_risk_level(prob, self.predictor.low_max, self.predictor.medium_max)
        latest_cycle = int(df["cycle"].iloc[-1])

        sv_vec, base_val = self._compute_shap_vector(X_scaled)
        feature_cols = self.predictor.feature_cols
        order = np.argsort(np.abs(sv_vec))[::-1][:top_k]

        top_contributions: list[dict[str, Any]] = []
        shap_dict: dict[str, float] = {}
        for idx in order:
            fname = feature_cols[int(idx)]
            sval = round(float(sv_vec[int(idx)]), 6)
            fval = round(float(X_last[0, int(idx)]), 4)
            shap_dict[fname] = sval
            top_contributions.append(
                {
                    "feature": fname,
                    "feature_value": fval,
                    "shap_value": sval,
                    "direction": "increases_risk" if sval >= 0 else "decreases_risk",
                }
            )

        top_pos = [c["feature"] for c in top_contributions if c["shap_value"] > 0][:3]
        top_neg = [c["feature"] for c in top_contributions if c["shap_value"] < 0][:2]
        summary_parts = [
            f"Engine {engine_id} at cycle {latest_cycle} has predicted failure probability {prob:.1%} ({risk_level} risk)."
        ]
        if top_pos:
            summary_parts.append(f"Top features pushing risk higher: {', '.join(top_pos)}.")
        if top_neg:
            summary_parts.append(f"Top features offsetting risk: {', '.join(top_neg)}.")
        summary_parts.append(
            "Note: SHAP values reflect statistical model contributions, not proof of physical causation."
        )

        return {
            "engine_id": int(engine_id),
            "cycle": latest_cycle,
            "model_name": str(self.predictor.metadata.get("model_name", "unknown")),
            "model_version": str(self.predictor.metadata.get("model_version", "v1")),
            "explainer_type": self._explainer_type,
            "prediction": round(prob, 6),
            "risk_level": risk_level,
            "base_value": round(base_val, 6),
            "top_contributing_features": top_contributions,
            "shap_values": shap_dict,
            "explanation_summary": " ".join(summary_parts),
        }

    def global_importance(self, top_k: int = 15) -> list[dict[str, Any]]:
        """Return global feature importance from modeling_results.json or model weights."""
        res_path = self.reports_dir / "modeling_results.json"
        if res_path.exists():
            data = json.loads(res_path.read_text(encoding="utf-8"))
            if data.get("top_features"):
                return data["top_features"][:top_k]

        self.predictor._ensure_loaded()
        model = self.predictor.model
        cols = self.predictor.feature_cols
        if hasattr(model, "coef_"):
            vals = np.abs(model.coef_[0])
        elif hasattr(model, "feature_importances_"):
            vals = np.asarray(model.feature_importances_, dtype=np.float64)
        else:
            return []
        order = np.argsort(vals)[::-1][:top_k]
        return [{"feature": cols[int(i)], "importance": round(float(vals[int(i)]), 6)} for i in order]
