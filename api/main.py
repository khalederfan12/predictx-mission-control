"""FastAPI inference and operational backend for PredictX."""

from __future__ import annotations

import json
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session

from api.schemas import (
    AnomalyDetectRequest,
    AnomalyDetectResponse,
    ApprovalDecisionRequest,
    ApprovalDecisionResponse,
    BatchPredictRequest,
    BatchPredictResponse,
    CopilotChatRequest,
    CopilotChatResponse,
    ExplainResponse,
    HealthResponse,
    ModelInfoResponse,
    PredictRequest,
    PredictResponse,
    RULPredictRequest,
    RULPredictResponse,
    SimulationSessionActionRequest,
    SimulationStartRequest,
    SimulationStepRequest,
    TicketCreateRequest,
    TicketResponse,
    TicketUpdateRequest,
)
from src.anomaly import AnomalyDetectionService
from src.approvals import approve_ticket, list_pending_approvals, reject_ticket
from src.copilot import MaintenanceCopilotService
from src.costs import CostParameters, compute_cost_analysis
from src.data.loader import SENSOR_COLS, load_cmapss_fd001
from src.db import (
    AnomalyEventRecord,
    EngineRecord,
    PredictionRecord,
    RULPredictionRecord,
    SHAPExplanationRecord,
    get_db,
    init_db,
)
from src.explainability import SHAPExplainabilityService
from src.inference import PredictiveMaintenanceService
from src.monitoring import PredictionLogger
from src.rul import RULPredictionService
from src.simulation import DigitalTwinSimulator
from src.tickets import (
    build_event_payload,
    create_ticket,
    get_engine_tickets,
    get_ticket,
    list_tickets,
    update_ticket,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = Path(os.getenv("MODEL_DIR", str(PROJECT_ROOT / "models")))
RAW_DIR = Path(os.getenv("RAW_DIR", str(PROJECT_ROOT / "data" / "raw")))
MONITORING_LOG_PATH = Path(
    os.getenv("MONITORING_LOG_PATH", str(PROJECT_ROOT / "monitoring_logs" / "predictions.jsonl"))
)

service = PredictiveMaintenanceService(model_dir=MODEL_DIR)
rul_service = RULPredictionService(model_dir=MODEL_DIR)
anomaly_service = AnomalyDetectionService(model_dir=MODEL_DIR)
shap_service = SHAPExplainabilityService(predictor=service, reports_dir=PROJECT_ROOT / "reports")
pred_logger = PredictionLogger(log_path=MONITORING_LOG_PATH)
simulator = DigitalTwinSimulator(
    raw_dir=RAW_DIR,
    predictor=service,
    rul_service=rul_service,
    anomaly_service=anomaly_service,
)
copilot_service = MaintenanceCopilotService(project_root=PROJECT_ROOT)


def _upsert_engine(db: Session, unit_id: int, cycle: int, **kwargs: Any) -> None:
    eng = db.query(EngineRecord).filter(EngineRecord.unit_id == int(unit_id)).first()
    if eng is None:
        eng = EngineRecord(unit_id=int(unit_id), last_cycle=int(cycle))
        db.add(eng)
    eng.last_cycle = max(int(eng.last_cycle or 0), int(cycle))
    for k, v in kwargs.items():
        if v is not None:
            setattr(eng, k, v)


def _ticket_to_response(t: Any, event_payload: dict[str, Any] | None = None) -> TicketResponse:
    return TicketResponse(
        id=t.id,
        engine_id=t.engine_id,
        prediction_id=t.prediction_id,
        anomaly_id=t.anomaly_id,
        title=t.title,
        description=t.description,
        recommended_action=t.recommended_action,
        severity=t.severity,
        priority=t.priority,
        status=t.status,
        assigned_technician=t.assigned_technician,
        requires_approval=t.requires_approval,
        created_by=t.created_by,
        created_at=t.created_at,
        updated_at=t.updated_at,
        event_payload=event_payload,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    for svc in (service, rul_service, anomaly_service):
        try:
            svc.load()
        except FileNotFoundError:
            pass
    yield


app = FastAPI(
    title="PredictX API — AI-Powered Predictive Maintenance Platform",
    description=(
        "FastAPI backend for NASA C-MAPSS FD001 failure classification, RUL regression, "
        "SHAP explainability, independent anomaly detection, maintenance tickets, human approval, "
        "Digital Twin simulation, cost optimization, and AI Maintenance Copilot."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

_cors_raw = os.getenv("CORS_ALLOW_ORIGINS", "http://localhost:8501,http://127.0.0.1:8501")
_cors_origins = [o.strip() for o in _cors_raw.split(",") if o.strip() and o.strip() != "*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health() -> HealthResponse:
    return HealthResponse(
        status="ok" if service.loaded else "degraded",
        model_loaded=service.loaded,
        model_name=service.metadata.get("model_name") if service.loaded else None,
        model_version=service.metadata.get("model_version") if service.loaded else None,
        rul_model_loaded=rul_service.loaded,
        anomaly_model_loaded=anomaly_service.loaded,
        database_connected=True,
    )


@app.get("/ready", tags=["system"])
def readiness() -> dict[str, Any]:
    ready = bool(service.loaded and rul_service.loaded and anomaly_service.loaded)
    if not ready:
        raise HTTPException(
            status_code=503,
            detail={
                "ready": False,
                "classifier_loaded": service.loaded,
                "rul_loaded": rul_service.loaded,
                "anomaly_loaded": anomaly_service.loaded,
            },
        )
    return {"ready": True, "classifier_loaded": True, "rul_loaded": True, "anomaly_loaded": True}


@app.get("/model-info", response_model=ModelInfoResponse, tags=["system"])
def model_info() -> ModelInfoResponse:
    if not service.loaded:
        raise HTTPException(status_code=503, detail="Champion model is not loaded.")
    return ModelInfoResponse(**service.model_info())


@app.post("/predict", response_model=PredictResponse, tags=["inference"])
def predict(req: PredictRequest, db: Session = Depends(get_db)) -> PredictResponse:
    if not service.loaded:
        raise HTTPException(status_code=503, detail="Champion model is not loaded.")
    t0 = time.perf_counter()
    try:
        records = [c.model_dump() for c in req.cycles]
        result = service.predict_window(unit_id=req.unit_id, cycles_records=records)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}") from exc

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    latest_raw = records[-1]
    latest_sensors = {
        s: float(latest_raw[s]) for s in service.active_sensors if latest_raw.get(s) is not None
    }
    pred_logger.log(
        unit_id=result["unit_id"],
        cycle=result["cycle"],
        failure_probability=result["failure_probability"],
        predicted_label=result["predicted_label"],
        risk_level=result["risk_level"],
        latency_ms=latency_ms,
        model_version=result["model_version"],
        latest_sensors=latest_sensors,
    )

    db.add(
        PredictionRecord(
            unit_id=result["unit_id"],
            cycle=result["cycle"],
            failure_probability=result["failure_probability"],
            risk_level=result["risk_level"],
            alert_flag=result["alert_flag"],
            predicted_label=result["predicted_label"],
            threshold_used=result["threshold_used"],
            model_name=result["model_name"],
            model_version=result["model_version"],
            latency_ms=latency_ms,
        )
    )
    _upsert_engine(
        db,
        unit_id=result["unit_id"],
        cycle=result["cycle"],
        last_failure_probability=result["failure_probability"],
        last_risk_level=result["risk_level"],
    )
    db.commit()

    return PredictResponse(**result, latency_ms=latency_ms)


@app.post("/predict/batch", response_model=BatchPredictResponse, tags=["inference"])
def predict_batch(req: BatchPredictRequest, db: Session = Depends(get_db)) -> BatchPredictResponse:
    if not service.loaded:
        raise HTTPException(status_code=503, detail="Champion model is not loaded.")
    t0 = time.perf_counter()
    outputs = [predict(item, db=db) for item in req.items]
    total_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return BatchPredictResponse(predictions=outputs, count=len(outputs), total_latency_ms=total_ms)


@app.post("/rul/predict", response_model=RULPredictResponse, tags=["rul"])
def predict_rul(req: RULPredictRequest, db: Session = Depends(get_db)) -> RULPredictResponse:
    if not rul_service.loaded:
        raise HTTPException(status_code=503, detail="RUL model is not loaded.")
    try:
        records = [c.model_dump() for c in req.cycles]
        result = rul_service.predict_window(unit_id=req.engine_id, cycles_records=records)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"RUL inference error: {exc}") from exc

    db.add(
        RULPredictionRecord(
            engine_id=result["engine_id"],
            cycle=result["cycle"],
            predicted_rul_cycles=result["predicted_rul_cycles"],
            estimated_health_status=result["estimated_health_status"],
            urgency_level=result["urgency_level"],
            model_name=result["model_name"],
            model_version=result["model_version"],
        )
    )
    _upsert_engine(
        db,
        unit_id=result["engine_id"],
        cycle=result["cycle"],
        last_predicted_rul=result["predicted_rul_cycles"],
    )
    db.commit()
    return RULPredictResponse(**result)


@app.post("/anomaly/detect", response_model=AnomalyDetectResponse, tags=["anomaly"])
def detect_anomaly(req: AnomalyDetectRequest, db: Session = Depends(get_db)) -> AnomalyDetectResponse:
    if not anomaly_service.loaded:
        raise HTTPException(status_code=503, detail="Anomaly detection model is not loaded.")
    try:
        records = [c.model_dump() for c in req.cycles]
        result = anomaly_service.detect_window(engine_id=req.engine_id, cycles_records=records)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Anomaly detection error: {exc}") from exc

    db.add(
        AnomalyEventRecord(
            engine_id=result["engine_id"],
            cycle=result["cycle"],
            anomaly_score=result["anomaly_score"],
            is_anomaly=result["is_anomaly"],
            anomaly_severity=result["anomaly_severity"],
            threshold_used=result["threshold_used"],
            contributing_features_json=json.dumps(result["contributing_features"]),
            model_name=result["model_name"],
            model_version=result["model_version"],
        )
    )
    _upsert_engine(
        db,
        unit_id=result["engine_id"],
        cycle=result["cycle"],
        last_anomaly_score=result["anomaly_score"],
    )
    db.commit()

    event_payload = (
        build_event_payload("anomaly_detected", result) if result["is_anomaly"] else None
    )
    return AnomalyDetectResponse(**result, event_payload=event_payload)


@app.get("/explain/{engine_id}", response_model=ExplainResponse, tags=["explainability"])
def explain_engine(engine_id: int, top_k: int = Query(10, ge=3, le=30), db: Session = Depends(get_db)) -> ExplainResponse:
    if not service.loaded:
        raise HTTPException(status_code=503, detail="Champion model is not loaded.")

    # Try to load engine trajectory from NASA FD001 test set for full causal feature context
    records: list[dict[str, Any]] = []
    if RAW_DIR.exists():
        try:
            _, test_df, _ = load_cmapss_fd001(RAW_DIR, "FD001", failure_horizon=30)
            g = test_df[test_df["unit_id"] == int(engine_id)].sort_values("cycle")
            if not g.empty:
                for _, row in g.iterrows():
                    rec = {
                        "cycle": int(row["cycle"]),
                        "op_setting_1": float(row["op_setting_1"]),
                        "op_setting_2": float(row["op_setting_2"]),
                        "op_setting_3": float(row["op_setting_3"]),
                    }
                    for s in SENSOR_COLS:
                        rec[s] = float(row[s])
                    records.append(rec)
        except Exception:
            records = []

    if not records:
        # Fallback: check monitoring logs for this unit_id
        logged = [r for r in pred_logger.read_all() if int(r.get("unit_id", -1)) == int(engine_id) and r.get("sensors")]
        for r in sorted(logged, key=lambda x: x["cycle"]):
            rec = {"cycle": int(r["cycle"]), "op_setting_1": 0.0, "op_setting_2": 0.0, "op_setting_3": 100.0}
            for s in SENSOR_COLS:
                rec[s] = float(r["sensors"].get(s, 0.0))
            records.append(rec)

    if not records:
        raise HTTPException(
            status_code=404,
            detail=f"No telemetry records found for engine_id={engine_id}. Run prediction or simulation first.",
        )

    exp = shap_service.explain_window(engine_id=engine_id, cycles_records=records, top_k=top_k)
    db.add(
        SHAPExplanationRecord(
            engine_id=exp["engine_id"],
            cycle=exp["cycle"],
            model_name=exp["model_name"],
            model_version=exp["model_version"],
            prediction=exp["prediction"],
            risk_level=exp["risk_level"],
            top_contributing_json=json.dumps(exp["top_contributing_features"]),
            explanation_summary=exp["explanation_summary"],
        )
    )
    db.commit()
    return ExplainResponse(**exp)


@app.get("/explain/global/importance", tags=["explainability"])
def global_feature_importance(top_k: int = Query(15, ge=5, le=50)) -> dict[str, Any]:
    if not service.loaded:
        raise HTTPException(status_code=503, detail="Champion model is not loaded.")
    return {
        "model_name": service.metadata.get("model_name"),
        "features": shap_service.global_importance(top_k=top_k),
        "note": "Global statistical importance across model features; does not imply physical causation.",
    }


@app.post("/tickets", response_model=TicketResponse, status_code=201, tags=["tickets"])
def api_create_ticket(req: TicketCreateRequest, db: Session = Depends(get_db)) -> TicketResponse:
    try:
        t = create_ticket(db=db, **req.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    evt = build_event_payload(
        "ticket_created",
        {"ticket_id": t.id, "engine_id": t.engine_id, "priority": t.priority, "status": t.status},
    )
    return _ticket_to_response(t, event_payload=evt)


@app.get("/tickets", response_model=list[TicketResponse], tags=["tickets"])
def api_list_tickets(
    status: str | None = None,
    priority: str | None = None,
    engine_id: int | None = None,
    db: Session = Depends(get_db),
) -> list[TicketResponse]:
    rows = list_tickets(db=db, status=status, priority=priority, engine_id=engine_id)
    return [_ticket_to_response(t) for t in rows]


@app.get("/tickets/{ticket_id}", response_model=TicketResponse, tags=["tickets"])
def api_get_ticket(ticket_id: int, db: Session = Depends(get_db)) -> TicketResponse:
    t = get_ticket(db=db, ticket_id=ticket_id)
    if t is None:
        raise HTTPException(status_code=404, detail=f"Ticket {ticket_id} not found.")
    return _ticket_to_response(t)


@app.patch("/tickets/{ticket_id}", response_model=TicketResponse, tags=["tickets"])
def api_update_ticket(ticket_id: int, req: TicketUpdateRequest, db: Session = Depends(get_db)) -> TicketResponse:
    try:
        t = update_ticket(db=db, ticket_id=ticket_id, **req.model_dump())
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    evt = (
        build_event_payload("maintenance_completed", {"ticket_id": t.id, "engine_id": t.engine_id})
        if t.status == "COMPLETED"
        else None
    )
    return _ticket_to_response(t, event_payload=evt)


@app.get("/engines/{engine_id}/tickets", response_model=list[TicketResponse], tags=["tickets"])
def api_engine_tickets(engine_id: int, db: Session = Depends(get_db)) -> list[TicketResponse]:
    return [_ticket_to_response(t) for t in get_engine_tickets(db=db, engine_id=engine_id)]


@app.get("/approvals/pending", response_model=list[TicketResponse], tags=["approvals"])
def api_pending_approvals(db: Session = Depends(get_db)) -> list[TicketResponse]:
    return [_ticket_to_response(t) for t in list_pending_approvals(db=db)]


@app.post("/approvals/{ticket_id}/approve", response_model=ApprovalDecisionResponse, tags=["approvals"])
def api_approve_ticket(
    ticket_id: int,
    req: ApprovalDecisionRequest,
    db: Session = Depends(get_db),
) -> ApprovalDecisionResponse:
    try:
        t, app_rec = approve_ticket(db=db, ticket_id=ticket_id, reviewer=req.reviewer, comments=req.comments)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    evt = build_event_payload(
        "approval_decided",
        {"ticket_id": t.id, "engine_id": t.engine_id, "decision": "APPROVED", "reviewer": app_rec.reviewer},
    )
    return ApprovalDecisionResponse(
        ticket_id=t.id,
        decision=app_rec.decision,
        reviewer=app_rec.reviewer,
        comments=app_rec.comments,
        decided_at=app_rec.decided_at,
        ticket_status=t.status,
        event_payload=evt,
    )


@app.post("/approvals/{ticket_id}/reject", response_model=ApprovalDecisionResponse, tags=["approvals"])
def api_reject_ticket(
    ticket_id: int,
    req: ApprovalDecisionRequest,
    db: Session = Depends(get_db),
) -> ApprovalDecisionResponse:
    try:
        t, app_rec = reject_ticket(db=db, ticket_id=ticket_id, reviewer=req.reviewer, comments=req.comments)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    evt = build_event_payload(
        "approval_decided",
        {"ticket_id": t.id, "engine_id": t.engine_id, "decision": "REJECTED", "reviewer": app_rec.reviewer},
    )
    return ApprovalDecisionResponse(
        ticket_id=t.id,
        decision=app_rec.decision,
        reviewer=app_rec.reviewer,
        comments=app_rec.comments,
        decided_at=app_rec.decided_at,
        ticket_status=t.status,
        event_payload=evt,
    )


@app.get("/cost/analysis", tags=["costs"])
def api_cost_analysis(
    preventive_cost: float = Query(2500.0, ge=0.0),
    reactive_repair_cost: float = Query(18000.0, ge=0.0),
    downtime_cost_per_hour: float = Query(1200.0, ge=0.0),
    preventive_downtime_hours: float = Query(4.0, ge=0.0),
    reactive_downtime_hours: float = Query(24.0, ge=0.0),
    n_engines: int = Query(100, ge=1),
    expected_failure_events: int = Query(25, ge=1),
    pdm_detection_recall: float = Query(0.96, ge=0.0, le=1.0),
    false_alarm_rate: float = Query(0.04, ge=0.0, le=1.0),
) -> dict[str, Any]:
    params = CostParameters(
        preventive_cost=preventive_cost,
        reactive_repair_cost=reactive_repair_cost,
        downtime_cost_per_hour=downtime_cost_per_hour,
        preventive_downtime_hours=preventive_downtime_hours,
        reactive_downtime_hours=reactive_downtime_hours,
        n_engines=n_engines,
        expected_failure_events=expected_failure_events,
        pdm_detection_recall=pdm_detection_recall,
        false_alarm_rate=false_alarm_rate,
    )
    return compute_cost_analysis(params)


@app.get("/simulation/engines", tags=["simulation"])
def api_simulation_engines() -> dict[str, Any]:
    try:
        engines = simulator.list_available_engines()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"dataset": "FD001", "engine_ids": engines}


@app.post("/simulation/start", tags=["simulation"])
def api_simulation_start(req: SimulationStartRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    try:
        return simulator.start_session(
            db=db, engine_id=req.engine_id, scenario_name=req.scenario_name, overrides=req.overrides
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/simulation/step", tags=["simulation"])
def api_simulation_step(req: SimulationStepRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    try:
        return simulator.step_session(
            db=db, session_id=req.session_id, step_size=req.step_size, overrides=req.overrides
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/simulation/pause", tags=["simulation"])
def api_simulation_pause(req: SimulationSessionActionRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    try:
        return simulator.set_status(db=db, session_id=req.session_id, status="PAUSED")
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/simulation/resume", tags=["simulation"])
def api_simulation_resume(req: SimulationSessionActionRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    try:
        return simulator.set_status(db=db, session_id=req.session_id, status="RUNNING")
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/simulation/reset", tags=["simulation"])
def api_simulation_reset(req: SimulationSessionActionRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    try:
        return simulator.reset_session(db=db, session_id=req.session_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/copilot/chat", response_model=CopilotChatResponse, tags=["copilot"])
def api_copilot_chat(req: CopilotChatRequest, db: Session = Depends(get_db)) -> CopilotChatResponse:
    res = copilot_service.chat(
        db=db, message=req.message, engine_id=req.engine_id, session_id=req.session_id
    )
    return CopilotChatResponse(**res)


@app.get("/telemetry/summary", tags=["telemetry"])
def api_telemetry_summary(db: Session = Depends(get_db)) -> dict[str, Any]:
    engines = db.query(EngineRecord).order_by(EngineRecord.unit_id.asc()).all()
    rul_hist = db.query(RULPredictionRecord).order_by(RULPredictionRecord.created_at.desc()).limit(200).all()
    anom_hist = db.query(AnomalyEventRecord).order_by(AnomalyEventRecord.created_at.desc()).limit(200).all()
    return {
        "engines": [
            {
                "unit_id": e.unit_id,
                "last_cycle": e.last_cycle,
                "last_failure_probability": e.last_failure_probability,
                "last_risk_level": e.last_risk_level,
                "last_predicted_rul": e.last_predicted_rul,
                "last_anomaly_score": e.last_anomaly_score,
            }
            for e in engines
        ],
        "rul_history": [
            {
                "engine_id": r.engine_id,
                "cycle": r.cycle,
                "predicted_rul_cycles": r.predicted_rul_cycles,
                "urgency_level": r.urgency_level,
                "created_at": r.created_at.isoformat(),
            }
            for r in rul_hist
        ],
        "anomaly_history": [
            {
                "engine_id": a.engine_id,
                "cycle": a.cycle,
                "anomaly_score": a.anomaly_score,
                "is_anomaly": a.is_anomaly,
                "anomaly_severity": a.anomaly_severity,
                "created_at": a.created_at.isoformat(),
            }
            for a in anom_hist
        ],
    }
