# Human Approval Workflow

## Overview
PredictX enforces a human-in-the-loop approval workflow (`src/approvals/service.py`) before high-risk maintenance actions are authorized.

## Workflow
1. A high-risk prediction or anomaly triggers a ticket with `requires_approval=True` -> status enters `WAITING_FOR_APPROVAL`.
2. A human reviewer inspects predictions, RUL, and SHAP explanations on Page `9. Pending Approvals`.
3. The reviewer calls `POST /approvals/{ticket_id}/approve` or `POST /approvals/{ticket_id}/reject`.
4. The system validates the state transition, records an `ApprovalRecord` and `AuditLog`, updates the ticket status, and emits an `approval_decided` event payload.

## Security Controls
- AI Copilot actors (e.g., `ai_copilot`, `copilot`, `assistant`, `bot`) are explicitly blocked with HTTP `403 Forbidden`.
- Invalid state transitions (e.g., approving an already `APPROVED` or `COMPLETED` ticket) return HTTP `422`.
