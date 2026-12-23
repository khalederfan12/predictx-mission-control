"""Tests for Phase C: Database, Tickets, Human Approvals, Cost Optimization, and FastAPI."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.approvals import approve_ticket, list_pending_approvals, reject_ticket
from src.costs import CostParameters, compute_cost_analysis
from src.db import init_db
from src.db.database import SessionLocal
from src.tickets import create_ticket, get_engine_tickets, get_ticket, list_tickets, update_ticket


def _fresh_session(tmp_path: Path):
    db_path = tmp_path / "test_predictx.db"
    init_db(f"sqlite:///{db_path.as_posix()}")
    return SessionLocal()


def test_ticket_crud_and_state_transitions(tmp_path: Path) -> None:
    db = _fresh_session(tmp_path)
    try:
        t1 = create_ticket(
            db=db,
            engine_id=31,
            title="High failure risk on Engine 31",
            description="Predicted failure probability 0.92 at cycle 190.",
            priority="CRITICAL",
            requires_approval=False,
        )
        assert t1.status == "OPEN"
        assert get_ticket(db, t1.id) is not None
        assert len(get_engine_tickets(db, 31)) == 1

        t1_prog = update_ticket(db, t1.id, status="IN_PROGRESS", assigned_technician="Eng. Omar")
        assert t1_prog.status == "IN_PROGRESS"
        assert t1_prog.assigned_technician == "Eng. Omar"

        t1_done = update_ticket(db, t1.id, status="COMPLETED")
        assert t1_done.status == "COMPLETED"

        # Invalid transition from COMPLETED -> OPEN
        with pytest.raises(ValueError):
            update_ticket(db, t1.id, status="OPEN")
    finally:
        db.close()


def test_human_approval_workflow_and_ai_block(tmp_path: Path) -> None:
    db = _fresh_session(tmp_path)
    try:
        t = create_ticket(
            db=db,
            engine_id=24,
            title="Approval needed for Engine 24 borescope",
            description="RUL <= 20 cycles.",
            priority="HIGH",
            requires_approval=True,
        )
        assert t.status == "WAITING_FOR_APPROVAL"
        assert len(list_pending_approvals(db)) == 1

        # AI Copilot must never approve tickets
        with pytest.raises(PermissionError):
            approve_ticket(db, t.id, reviewer="ai_copilot", comments="Auto-approve")

        # Human approves
        approved_t, app_rec = approve_ticket(db, t.id, reviewer="eng_khaled", comments="Verified SHAP & RUL.")
        assert approved_t.status == "APPROVED"
        assert app_rec.decision == "APPROVED"
        assert len(list_pending_approvals(db)) == 0

        # Cannot reject an already approved ticket
        with pytest.raises(ValueError):
            reject_ticket(db, t.id, reviewer="eng_khaled", comments="Too late")

        # Direct status bypass via update_ticket must be blocked
        t2 = create_ticket(db=db, engine_id=49, title="Check 49", description="Anomaly", requires_approval=True)
        with pytest.raises(ValueError):
            update_ticket(db, t2.id, status="APPROVED")
        rej_t, _ = reject_ticket(db, t2.id, reviewer="eng_mosab", comments="False alarm")
        assert rej_t.status == "REJECTED"
        assert len(list_tickets(db, status="REJECTED")) == 1
    finally:
        db.close()


def test_cost_optimization_calculations() -> None:
    params = CostParameters(
        preventive_cost=2000.0,
        reactive_repair_cost=20000.0,
        downtime_cost_per_hour=1000.0,
        preventive_downtime_hours=4.0,
        reactive_downtime_hours=20.0,
        n_engines=100,
        expected_failure_events=20,
        pdm_detection_recall=0.95,
        false_alarm_rate=0.05,
        false_alarm_inspection_cost=500.0,
    )
    res = compute_cost_analysis(params)
    # Reactive per event = 20000 + 1000*20 = 40000 -> total = 800000
    assert res["reactive_per_event_cost"] == 40000.0
    assert res["reactive_total_cost"] == 800000.0
    assert res["estimated_savings"] > 0
    assert len(res["sensitivity_analysis"]) == 5
