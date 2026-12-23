"""Human-in-the-loop approval workflow with strict state validation & audit trail."""

from __future__ import annotations

import json
from typing import Any

from sqlalchemy.orm import Session

from src.db.models import ApprovalRecord, AuditLog, MaintenanceTicket

_DISALLOWED_AI_ACTORS = {"ai", "copilot", "ai_copilot", "assistant", "bot", "system_ai"}


def _validate_human_reviewer(reviewer: str) -> str:
    clean = reviewer.strip()
    if not clean:
        raise ValueError("Reviewer identity is required for approval decisions.")
    if clean.lower() in _DISALLOWED_AI_ACTORS or "copilot" in clean.lower():
        raise PermissionError("AI Copilot is prohibited from approving or rejecting maintenance tickets.")
    return clean


def list_pending_approvals(db: Session) -> list[MaintenanceTicket]:
    return (
        db.query(MaintenanceTicket)
        .filter(MaintenanceTicket.status == "WAITING_FOR_APPROVAL")
        .order_by(MaintenanceTicket.created_at.desc())
        .all()
    )


def _decide_ticket(
    db: Session,
    ticket_id: int,
    decision: str,
    reviewer: str,
    comments: str = "",
) -> tuple[MaintenanceTicket, ApprovalRecord]:
    human_reviewer = _validate_human_reviewer(reviewer)
    ticket = db.query(MaintenanceTicket).filter(MaintenanceTicket.id == int(ticket_id)).first()
    if ticket is None:
        raise LookupError(f"Ticket {ticket_id} not found.")
    if ticket.status != "WAITING_FOR_APPROVAL":
        raise ValueError(
            f"Ticket {ticket_id} cannot be {decision.lower()} because current status is '{ticket.status}' "
            "(expected 'WAITING_FOR_APPROVAL')."
        )

    old_status = ticket.status
    ticket.status = decision
    approval = ApprovalRecord(
        ticket_id=ticket.id,
        decision=decision,
        reviewer=human_reviewer,
        comments=comments.strip(),
    )
    db.add(approval)
    db.add(
        AuditLog(
            entity_type="approval",
            entity_id=str(ticket.id),
            action=f"TICKET_{decision}",
            actor=human_reviewer,
            old_state=old_status,
            new_state=decision,
            details_json=json.dumps({"comments": comments.strip()}),
        )
    )
    db.commit()
    db.refresh(ticket)
    db.refresh(approval)
    return ticket, approval


def approve_ticket(
    db: Session,
    ticket_id: int,
    reviewer: str,
    comments: str = "",
) -> tuple[MaintenanceTicket, ApprovalRecord]:
    return _decide_ticket(db=db, ticket_id=ticket_id, decision="APPROVED", reviewer=reviewer, comments=comments)


def reject_ticket(
    db: Session,
    ticket_id: int,
    reviewer: str,
    comments: str = "",
) -> tuple[MaintenanceTicket, ApprovalRecord]:
    return _decide_ticket(db=db, ticket_id=ticket_id, decision="REJECTED", reviewer=reviewer, comments=comments)
