"""SQLAlchemy ORM models for PredictX operational persistence."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.db.database import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class EngineRecord(Base):
    __tablename__ = "engines"

    unit_id: Mapped[int] = mapped_column(Integer, primary_key=True)
    dataset_id: Mapped[str] = mapped_column(String(32), default="FD001")
    status: Mapped[str] = mapped_column(String(32), default="MONITORED")
    last_cycle: Mapped[int] = mapped_column(Integer, default=0)
    last_failure_probability: Mapped[float | None] = mapped_column(Float, nullable=True)
    last_risk_level: Mapped[str | None] = mapped_column(String(16), nullable=True)
    last_predicted_rul: Mapped[float | None] = mapped_column(Float, nullable=True)
    last_anomaly_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)


class PredictionRecord(Base):
    __tablename__ = "predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    unit_id: Mapped[int] = mapped_column(Integer, index=True)
    cycle: Mapped[int] = mapped_column(Integer)
    failure_probability: Mapped[float] = mapped_column(Float)
    risk_level: Mapped[str] = mapped_column(String(16))
    alert_flag: Mapped[bool] = mapped_column(Boolean, default=False)
    predicted_label: Mapped[int] = mapped_column(Integer, default=0)
    threshold_used: Mapped[float] = mapped_column(Float)
    model_name: Mapped[str] = mapped_column(String(64))
    model_version: Mapped[str] = mapped_column(String(32))
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class RULPredictionRecord(Base):
    __tablename__ = "rul_predictions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    engine_id: Mapped[int] = mapped_column(Integer, index=True)
    cycle: Mapped[int] = mapped_column(Integer)
    predicted_rul_cycles: Mapped[float] = mapped_column(Float)
    estimated_health_status: Mapped[str] = mapped_column(String(32))
    urgency_level: Mapped[str] = mapped_column(String(16))
    model_name: Mapped[str] = mapped_column(String(64))
    model_version: Mapped[str] = mapped_column(String(32))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class AnomalyEventRecord(Base):
    __tablename__ = "anomaly_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    engine_id: Mapped[int] = mapped_column(Integer, index=True)
    cycle: Mapped[int] = mapped_column(Integer)
    anomaly_score: Mapped[float] = mapped_column(Float)
    is_anomaly: Mapped[bool] = mapped_column(Boolean, default=False)
    anomaly_severity: Mapped[str] = mapped_column(String(16))
    threshold_used: Mapped[float] = mapped_column(Float)
    contributing_features_json: Mapped[str] = mapped_column(Text, default="[]")
    model_name: Mapped[str] = mapped_column(String(64))
    model_version: Mapped[str] = mapped_column(String(32))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class SHAPExplanationRecord(Base):
    __tablename__ = "shap_explanations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    engine_id: Mapped[int] = mapped_column(Integer, index=True)
    cycle: Mapped[int] = mapped_column(Integer)
    model_name: Mapped[str] = mapped_column(String(64))
    model_version: Mapped[str] = mapped_column(String(32))
    prediction: Mapped[float] = mapped_column(Float)
    risk_level: Mapped[str] = mapped_column(String(16))
    top_contributing_json: Mapped[str] = mapped_column(Text, default="[]")
    explanation_summary: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class MaintenanceTicket(Base):
    __tablename__ = "tickets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    engine_id: Mapped[int] = mapped_column(Integer, index=True)
    prediction_id: Mapped[int | None] = mapped_column(Integer, ForeignKey("predictions.id"), nullable=True)
    anomaly_id: Mapped[int | None] = mapped_column(Integer, ForeignKey("anomaly_events.id"), nullable=True)
    title: Mapped[str] = mapped_column(String(200))
    description: Mapped[str] = mapped_column(Text)
    recommended_action: Mapped[str] = mapped_column(Text, default="Inspect engine sensor trends and schedule borescope check.")
    severity: Mapped[str] = mapped_column(String(16), default="HIGH")
    priority: Mapped[str] = mapped_column(String(16), default="HIGH")
    status: Mapped[str] = mapped_column(String(32), default="OPEN", index=True)
    assigned_technician: Mapped[str | None] = mapped_column(String(100), nullable=True)
    requires_approval: Mapped[bool] = mapped_column(Boolean, default=True)
    created_by: Mapped[str] = mapped_column(String(64), default="system")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)

    approvals: Mapped[list["ApprovalRecord"]] = relationship(back_populates="ticket", cascade="all, delete-orphan")


class ApprovalRecord(Base):
    __tablename__ = "approvals"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ticket_id: Mapped[int] = mapped_column(Integer, ForeignKey("tickets.id"), index=True)
    decision: Mapped[str] = mapped_column(String(16))  # APPROVED / REJECTED
    reviewer: Mapped[str] = mapped_column(String(100))
    comments: Mapped[str] = mapped_column(Text, default="")
    decided_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    ticket: Mapped[MaintenanceTicket] = relationship(back_populates="approvals")


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    entity_type: Mapped[str] = mapped_column(String(64), index=True)
    entity_id: Mapped[str] = mapped_column(String(64), index=True)
    action: Mapped[str] = mapped_column(String(64))
    actor: Mapped[str] = mapped_column(String(100))
    old_state: Mapped[str | None] = mapped_column(String(64), nullable=True)
    new_state: Mapped[str | None] = mapped_column(String(64), nullable=True)
    details_json: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class SimulationSession(Base):
    __tablename__ = "simulation_sessions"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    engine_id: Mapped[int] = mapped_column(Integer, index=True)
    scenario_name: Mapped[str] = mapped_column(String(64), default="historical_replay")
    status: Mapped[str] = mapped_column(String(16), default="RUNNING")
    current_index: Mapped[int] = mapped_column(Integer, default=0)
    current_cycle: Mapped[int] = mapped_column(Integer, default=0)
    overrides_json: Mapped[str] = mapped_column(Text, default="{}")
    history_json: Mapped[str] = mapped_column(Text, default="[]")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)


class CostAssumption(Base):
    __tablename__ = "cost_assumptions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(64), unique=True, default="default")
    preventive_cost: Mapped[float] = mapped_column(Float, default=2500.0)
    reactive_repair_cost: Mapped[float] = mapped_column(Float, default=18000.0)
    downtime_cost_per_hour: Mapped[float] = mapped_column(Float, default=1200.0)
    preventive_downtime_hours: Mapped[float] = mapped_column(Float, default=4.0)
    reactive_downtime_hours: Mapped[float] = mapped_column(Float, default=24.0)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)


class CopilotMessage(Base):
    __tablename__ = "copilot_history"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(String(64), index=True)
    engine_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    role: Mapped[str] = mapped_column(String(16))  # user / assistant
    message: Mapped[str] = mapped_column(Text)
    citations_json: Mapped[str] = mapped_column(Text, default="[]")
    provider: Mapped[str] = mapped_column(String(64), default="local_rag_fallback")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
