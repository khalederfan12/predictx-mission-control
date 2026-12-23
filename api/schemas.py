"""Pydantic request and response schemas for the PredictX API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class CycleReading(BaseModel):
    cycle: int = Field(..., ge=1, description="Operational cycle index (1-based).")
    op_setting_1: float = 0.0
    op_setting_2: float = 0.0
    op_setting_3: float = 0.0
    s1: float | None = None
    s2: float
    s3: float
    s4: float
    s5: float | None = None
    s6: float
    s7: float
    s8: float
    s9: float
    s10: float | None = None
    s11: float
    s12: float
    s13: float
    s14: float
    s15: float
    s16: float | None = None
    s17: float
    s18: float | None = None
    s19: float | None = None
    s20: float
    s21: float


class PredictRequest(BaseModel):
    unit_id: int = Field(..., ge=1, description="Engine unit identifier.")
    cycles: list[CycleReading] = Field(
        ...,
        min_length=1,
        max_length=500,
        description="Chronological window of recent cycles for this engine unit.",
    )


class PredictResponse(BaseModel):
    unit_id: int
    cycle: int
    window_length: int
    failure_probability: float
    risk_level: Literal["LOW", "MEDIUM", "HIGH"]
    alert_flag: bool
    predicted_label: int
    threshold_used: float
    model_name: str
    model_version: str
    latency_ms: float


class BatchPredictRequest(BaseModel):
    items: list[PredictRequest] = Field(..., min_length=1, max_length=200)


class BatchPredictResponse(BaseModel):
    predictions: list[PredictResponse]
    count: int
    total_latency_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_name: str | None = None
    model_version: str | None = None
    rul_model_loaded: bool = False
    anomaly_model_loaded: bool = False
    database_connected: bool = True


class ModelInfoResponse(BaseModel):
    model_name: str | None
    model_version: str | None
    dataset_id: str | None
    data_version: str | None
    failure_horizon_cycles: int | None
    threshold: float | None
    risk_levels: dict[str, Any] | None
    active_sensors: list[str]
    n_features: int
    feature_groups: list[str]
    validation_metrics: dict[str, Any] | None
    test_metrics: dict[str, Any] | None


class RULPredictRequest(BaseModel):
    engine_id: int = Field(..., ge=1, description="Engine unit identifier.")
    cycles: list[CycleReading] = Field(..., min_length=1, max_length=500)


class RULPredictResponse(BaseModel):
    engine_id: int
    cycle: int
    predicted_rul_cycles: float
    estimated_health_status: str
    urgency_level: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    rul_cap_max: int
    model_name: str
    model_version: str
    prediction_timestamp: str


class AnomalyDetectRequest(BaseModel):
    engine_id: int = Field(..., ge=1, description="Engine unit identifier.")
    cycles: list[CycleReading] = Field(..., min_length=1, max_length=500)


class AnomalyDetectResponse(BaseModel):
    engine_id: int
    cycle: int
    anomaly_score: float
    is_anomaly: bool
    anomaly_severity: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    threshold_used: float
    contributing_features: list[dict[str, Any]]
    model_name: str
    model_version: str
    timestamp: str
    event_payload: dict[str, Any] | None = None


class ExplainResponse(BaseModel):
    engine_id: int
    cycle: int
    model_name: str
    model_version: str
    explainer_type: str
    prediction: float
    risk_level: str
    base_value: float
    top_contributing_features: list[dict[str, Any]]
    shap_values: dict[str, float]
    explanation_summary: str


class TicketCreateRequest(BaseModel):
    engine_id: int = Field(..., ge=1)
    title: str = Field(..., min_length=3, max_length=200)
    description: str = Field(..., min_length=3)
    severity: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"] = "HIGH"
    priority: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"] = "HIGH"
    recommended_action: str = "Inspect engine telemetry and schedule maintenance check."
    assigned_technician: str | None = None
    prediction_id: int | None = None
    anomaly_id: int | None = None
    requires_approval: bool = True
    created_by: str = "engineer"


class TicketUpdateRequest(BaseModel):
    status: Literal[
        "OPEN",
        "IN_PROGRESS",
        "WAITING_FOR_APPROVAL",
        "APPROVED",
        "REJECTED",
        "COMPLETED",
        "CANCELLED",
    ] | None = None
    priority: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"] | None = None
    assigned_technician: str | None = None
    description: str | None = None
    recommended_action: str | None = None
    actor: str = "engineer"


class TicketResponse(BaseModel):
    id: int
    engine_id: int
    prediction_id: int | None
    anomaly_id: int | None
    title: str
    description: str
    recommended_action: str
    severity: str
    priority: str
    status: str
    assigned_technician: str | None
    requires_approval: bool
    created_by: str
    created_at: datetime
    updated_at: datetime
    event_payload: dict[str, Any] | None = None


class ApprovalDecisionRequest(BaseModel):
    reviewer: str = Field(..., min_length=2, max_length=100)
    comments: str = ""


class ApprovalDecisionResponse(BaseModel):
    ticket_id: int
    decision: str
    reviewer: str
    comments: str
    decided_at: datetime
    ticket_status: str
    event_payload: dict[str, Any]


class SimulationStartRequest(BaseModel):
    engine_id: int = Field(..., ge=1)
    scenario_name: Literal["historical_replay", "accelerated_degradation"] = "historical_replay"
    overrides: dict[str, float] | None = None


class SimulationStepRequest(BaseModel):
    session_id: str = Field(..., min_length=4)
    step_size: int = Field(default=5, ge=1, le=50)
    overrides: dict[str, float] | None = None


class SimulationSessionActionRequest(BaseModel):
    session_id: str = Field(..., min_length=4)


class CopilotChatRequest(BaseModel):
    message: str = Field(..., min_length=2, max_length=2000)
    engine_id: int | None = Field(default=None, ge=1)
    session_id: str = "default"


class CopilotChatResponse(BaseModel):
    session_id: str
    engine_id: int | None
    answer: str
    provider: str
    citations: list[dict[str, Any]]
    safety_notice: str
