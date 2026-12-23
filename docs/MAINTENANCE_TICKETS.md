# Maintenance Ticket Management

## Overview
Internal ticket management (`src/tickets/service.py`) converts high-risk predictions and anomalies into tracked maintenance records stored in SQLite (`predictx.db`).

## Statuses & Priorities
- **Statuses:** `OPEN`, `IN_PROGRESS`, `WAITING_FOR_APPROVAL`, `APPROVED`, `REJECTED`, `COMPLETED`, `CANCELLED`.
- **Priorities:** `LOW`, `MEDIUM`, `HIGH`, `CRITICAL`.
- **State Machine:** Enforces valid transitions via `VALID_TRANSITIONS`; direct transitions to `APPROVED` or `REJECTED` are blocked unless routed through the Human Approval API.

## API & n8n-Ready Event Payloads
- `POST /tickets`, `GET /tickets`, `GET /tickets/{ticket_id}`, `PATCH /tickets/{ticket_id}`, `GET /engines/{engine_id}/tickets`.
- Returns standardized `event_payload` envelopes (`ticket_created`, `maintenance_completed`) ready for future n8n webhook integration.
- **Dashboard:** Page `8. Maintenance Tickets`.
