"""Internal maintenance ticket CRUD, state transitions, and n8n-ready event payloads."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from sqlalchemy.orm import Session

from src.db.models import AuditLog, MaintenanceTicket

STATUSES = (
    "OPEN",
    "IN_PROGRESS",
    "WAITING_FOR_APPROVAL",
    "APPROVED",
    "REJECTED",
    "COMPLETED",
    "CANCELLED",
)

PRIORITIES = ("LOW", "MEDIUM", "HIGH", "CRITICAL")

VALID_TRANSITIONS: dict[str, set[str]] = {
    "OPEN": {"IN_PROGRESS", "WAITING_FOR_APPROVAL", "COMPLETED", "CANCELLED"},
    "WAITING_FOR_APPROVAL": {"APPROVED", "REJECTED", "CANCELLED"},
    "APPROVED": {"IN_PROGRESS", "COMPLETED", "CANCELLED"},
    "REJECTED": {"OPEN", "CANCELLED"},
    "IN_PROGRESS": {"COMPLETED", "CANCELLED", "WAITING_FOR_APPROVAL"},
    "COMPLETED": set(),
    "CANCELLED": set(),
}


def build_event_payload(event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Standardized JSON event envelope for future external webhook (e.g., n8n) integration."""
    return {
        "event_type": event_type,
        "schema_version": "1.0",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "source": "predictx-api",
        "data": payload,
    }


def _record_audit(
    db: Session,
    entity_type: str,
    entity_id: int | str,
    action: str,
    actor: str,
    old_state: str | None = None,
    new_state: str | None = None,
    details: dict[str, Any] | None = None,
) -> None:
    db.add(
        AuditLog(
            entity_type=entity_type,
            entity_id=str(entity_id),
            action=action,
            actor=actor,
            old_state=old_state,
            new_state=new_state,
            details_json=json.dumps(details or {}),
        )
    )


def create_ticket(
    db: Session,
    engine_id: int,
    title: str,
    description: str,
    severity: str = "HIGH",
    priority: str = "HIGH",
    recommended_action: str = "Inspect engine telemetry and schedule maintenance check.",
    assigned_technician: str | None = None,
    prediction_id: int | None = None,
    anomaly_id: int | None = None,
    requires_approval: bool = True,
    created_by: str = "system",
) -> MaintenanceTicket:
    prio = priority.upper()
    if prio not in PRIORITIES:
        raise ValueError(f"Invalid priority '{priority}'. Must be one of {PRIORITIES}.")

    initial_status = "WAITING_FOR_APPROVAL" if requires_approval else "OPEN"
    ticket = MaintenanceTicket(
        engine_id=int(engine_id),
        prediction_id=prediction_id,
        anomaly_id=anomaly_id,
        title=title.strip(),
        description=description.strip(),
        recommended_action=recommended_action.strip(),
        severity=severity.upper(),
        priority=prio,
        status=initial_status,
        assigned_technician=assigned_technician,
        requires_approval=bool(requires_approval),
        created_by=created_by,
    )
    db.add(ticket)
    db.flush()
    _record_audit(
        db=db,
        entity_type="ticket",
        entity_id=ticket.id,
        action="TICKET_CREATED",
        actor=created_by,
        old_state=None,
        new_state=initial_status,
        details={"engine_id": engine_id, "priority": prio, "requires_approval": requires_approval},
    )
    db.commit()
    db.refresh(ticket)
    return ticket


def list_tickets(
    db: Session,
    status: str | None = None,
    priority: str | None = None,
    engine_id: int | None = None,
    limit: int = 100,
) -> list[MaintenanceTicket]:
    q = db.query(MaintenanceTicket)
    if status:
        q = q.filter(MaintenanceTicket.status == status.upper())
    if priority:
        q = q.filter(MaintenanceTicket.priority == priority.upper())
    if engine_id is not None:
        q = q.filter(MaintenanceTicket.engine_id == int(engine_id))
    return q.order_by(MaintenanceTicket.created_at.desc()).limit(limit).all()


def get_ticket(db: Session, ticket_id: int) -> MaintenanceTicket | None:
    return db.query(MaintenanceTicket).filter(MaintenanceTicket.id == int(ticket_id)).first()


def get_engine_tickets(db: Session, engine_id: int) -> list[MaintenanceTicket]:
    return (
        db.query(MaintenanceTicket)
        .filter(MaintenanceTicket.engine_id == int(engine_id))
        .order_by(MaintenanceTicket.created_at.desc())
        .all()
    )


def update_ticket(
    db: Session,
    ticket_id: int,
    status: str | None = None,
    priority: str | None = None,
    assigned_technician: str | None = None,
    description: str | None = None,
    recommended_action: str | None = None,
    actor: str = "engineer",
) -> MaintenanceTicket:
    ticket = get_ticket(db, ticket_id)
    if ticket is None:
        raise LookupError(f"Ticket {ticket_id} not found.")

    old_status = ticket.status
    if status is not None:
        new_status = status.upper()
        if new_status not in STATUSES:
            raise ValueError(f"Invalid status '{status}'. Must be one of {STATUSES}.")
        if new_status != old_status:
            # Direct approval/rejection must go through the approval workflow
            if new_status in ("APPROVED", "REJECTED"):
                raise ValueError("Use /approvals/{ticket_id}/approve or /reject to approve or reject tickets.")
            allowed = VALID_TRANSITIONS.get(old_status, set())
            if new_status not in allowed:
                raise ValueError(f"Invalid status transition: {old_status} -> {new_status}.")
            ticket.status = new_status

    if priority is not None:
        prio = priority.upper()
        if prio not in PRIORITIES:
            raise ValueError(f"Invalid priority '{priority}'.")
        ticket.priority = prio
    if assigned_technician is not None:
        ticket.assigned_technician = assigned_technician
    if description is not None:
        ticket.description = description
    if recommended_action is not None:
        ticket.recommended_action = recommended_action

    _record_audit(
        db=db,
        entity_type="ticket",
        entity_id=ticket.id,
        action="TICKET_UPDATED",
        actor=actor,
        old_state=old_status,
        new_state=ticket.status,
        details={"assigned_technician": ticket.assigned_technician, "priority": ticket.priority},
    )
    db.commit()
    db.refresh(ticket)
    return ticket
