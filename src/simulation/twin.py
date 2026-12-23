"""Stateful Digital Twin / Machine Simulator based on NASA C-MAPSS FD001.

IMPORTANT: This is a software simulation replaying NASA C-MAPSS turbofan trajectories
with optional what-if sensor perturbations, NOT a connection to physical factory equipment.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy.orm import Session

from src.anomaly import AnomalyDetectionService
from src.data.loader import OP_SETTING_COLS, SENSOR_COLS, load_cmapss_fd001
from src.db.models import SimulationSession
from src.inference import PredictiveMaintenanceService
from src.rul import RULPredictionService


class DigitalTwinSimulator:
    """Manages stateful cycle-by-cycle engine simulations connected to all ML services."""

    def __init__(
        self,
        raw_dir: str | Path = "data/raw",
        predictor: PredictiveMaintenanceService | None = None,
        rul_service: RULPredictionService | None = None,
        anomaly_service: AnomalyDetectionService | None = None,
    ) -> None:
        self.raw_dir = Path(raw_dir)
        self.predictor = predictor
        self.rul_service = rul_service
        self.anomaly_service = anomaly_service
        self._test_df: pd.DataFrame | None = None

    def _get_test_df(self) -> pd.DataFrame:
        if self._test_df is None:
            _, test_df, _ = load_cmapss_fd001(self.raw_dir, "FD001", failure_horizon=30)
            self._test_df = test_df
        return self._test_df

    def list_available_engines(self) -> list[int]:
        df = self._get_test_df()
        return sorted(df["unit_id"].unique().astype(int).tolist())

    def _engine_trajectory(self, engine_id: int) -> pd.DataFrame:
        df = self._get_test_df()
        g = df[df["unit_id"] == int(engine_id)].sort_values("cycle").reset_index(drop=True)
        if g.empty:
            raise LookupError(f"Engine {engine_id} not found in NASA C-MAPSS FD001 test set.")
        return g

    def start_session(
        self,
        db: Session,
        engine_id: int,
        scenario_name: str = "historical_replay",
        overrides: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        g = self._engine_trajectory(engine_id)
        session_id = str(uuid.uuid4())[:12]
        clean_overrides = {
            k: float(v)
            for k, v in (overrides or {}).items()
            if k in set(SENSOR_COLS + OP_SETTING_COLS)
        }
        sess = SimulationSession(
            id=session_id,
            engine_id=int(engine_id),
            scenario_name=scenario_name,
            status="RUNNING",
            current_index=0,
            current_cycle=int(g.iloc[0]["cycle"]),
            overrides_json=json.dumps(clean_overrides),
            history_json="[]",
        )
        db.add(sess)
        db.commit()
        db.refresh(sess)
        return self.step_session(db=db, session_id=session_id, step_size=1, overrides=clean_overrides)

    def step_session(
        self,
        db: Session,
        session_id: str,
        step_size: int = 1,
        overrides: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        sess = db.query(SimulationSession).filter(SimulationSession.id == session_id).first()
        if sess is None:
            raise LookupError(f"Simulation session '{session_id}' not found.")
        if sess.status == "PAUSED":
            raise ValueError("Simulation is PAUSED. Resume it before stepping.")

        g = self._engine_trajectory(sess.engine_id)
        total_cycles = len(g)

        active_overrides = json.loads(sess.overrides_json or "{}")
        if overrides:
            for k, v in overrides.items():
                if k in set(SENSOR_COLS + OP_SETTING_COLS):
                    active_overrides[k] = float(v)

        next_idx = min(sess.current_index + max(step_size, 1) - (1 if sess.current_index == 0 and sess.history_json == "[]" else 0), total_cycles - 1)
        win = g.iloc[: next_idx + 1].copy()

        # Apply what-if scenario multiplier/offset on the latest cycle if specified
        if sess.scenario_name == "accelerated_degradation" and active_overrides == {}:
            # Mild simulated thermal/pressure drift on documented channels s4, s11
            progress = (next_idx + 1) / max(total_cycles, 1)
            win.loc[win.index[-1], "s4"] = float(win.iloc[-1]["s4"]) + 15.0 * progress
            win.loc[win.index[-1], "s11"] = float(win.iloc[-1]["s11"]) + 0.35 * progress

        for col, delta in active_overrides.items():
            win.loc[win.index[-1], col] = float(win.iloc[-1][col]) + float(delta)

        cycles_payload = []
        for _, row in win.iterrows():
            rec = {
                "cycle": int(row["cycle"]),
                "op_setting_1": float(row["op_setting_1"]),
                "op_setting_2": float(row["op_setting_2"]),
                "op_setting_3": float(row["op_setting_3"]),
            }
            for s in SENSOR_COLS:
                rec[s] = float(row[s])
            cycles_payload.append(rec)

        pred_out = None
        if self.predictor and self.predictor.loaded:
            pred_out = self.predictor.predict_window(unit_id=sess.engine_id, cycles_records=cycles_payload)

        rul_out = None
        if self.rul_service and self.rul_service.loaded:
            rul_out = self.rul_service.predict_window(unit_id=sess.engine_id, cycles_records=cycles_payload)

        anom_out = None
        if self.anomaly_service and self.anomaly_service.loaded:
            anom_out = self.anomaly_service.detect_window(engine_id=sess.engine_id, cycles_records=cycles_payload)

        current_cycle = int(win.iloc[-1]["cycle"])
        latest_sensors = {s: round(float(win.iloc[-1][s]), 4) for s in SENSOR_COLS}

        history = json.loads(sess.history_json or "[]")
        step_entry = {
            "cycle": current_cycle,
            "failure_probability": pred_out["failure_probability"] if pred_out else None,
            "risk_level": pred_out["risk_level"] if pred_out else None,
            "predicted_rul_cycles": rul_out["predicted_rul_cycles"] if rul_out else None,
            "anomaly_score": anom_out["anomaly_score"] if anom_out else None,
            "is_anomaly": anom_out["is_anomaly"] if anom_out else False,
        }
        history.append(step_entry)

        sess.current_index = int(next_idx)
        sess.current_cycle = current_cycle
        sess.status = "COMPLETED" if next_idx >= total_cycles - 1 else "RUNNING"
        sess.overrides_json = json.dumps(active_overrides)
        sess.history_json = json.dumps(history[-200:])
        db.commit()
        db.refresh(sess)

        return {
            "session_id": sess.id,
            "engine_id": sess.engine_id,
            "scenario_name": sess.scenario_name,
            "simulation_notice": "Software simulation replaying NASA C-MAPSS FD001 data (not physical hardware).",
            "status": sess.status,
            "current_cycle": current_cycle,
            "total_observed_cycles": total_cycles,
            "progress_pct": round((next_idx + 1) / total_cycles * 100.0, 1),
            "active_overrides": active_overrides,
            "latest_sensors": latest_sensors,
            "failure_prediction": pred_out,
            "rul_prediction": rul_out,
            "anomaly_detection": anom_out,
            "timeline": history[-50:],
        }

    def set_status(self, db: Session, session_id: str, status: str) -> dict[str, Any]:
        sess = db.query(SimulationSession).filter(SimulationSession.id == session_id).first()
        if sess is None:
            raise LookupError(f"Simulation session '{session_id}' not found.")
        sess.status = status
        db.commit()
        return {"session_id": sess.id, "engine_id": sess.engine_id, "status": sess.status, "current_cycle": sess.current_cycle}

    def reset_session(self, db: Session, session_id: str) -> dict[str, Any]:
        sess = db.query(SimulationSession).filter(SimulationSession.id == session_id).first()
        if sess is None:
            raise LookupError(f"Simulation session '{session_id}' not found.")
        g = self._engine_trajectory(sess.engine_id)
        sess.status = "RUNNING"
        sess.current_index = 0
        sess.current_cycle = int(g.iloc[0]["cycle"])
        sess.overrides_json = "{}"
        sess.history_json = "[]"
        db.commit()
        return {
            "session_id": sess.id,
            "engine_id": sess.engine_id,
            "status": "RESET",
            "current_cycle": sess.current_cycle,
        }
