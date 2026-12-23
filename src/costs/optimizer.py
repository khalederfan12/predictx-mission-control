"""Configurable financial simulation for preventive vs. reactive maintenance.

IMPORTANT: All financial figures are configurable simulation assumptions, not
verified real-world plant accounting data.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class CostParameters:
    preventive_cost: float = 2500.0
    reactive_repair_cost: float = 18000.0
    downtime_cost_per_hour: float = 1200.0
    preventive_downtime_hours: float = 4.0
    reactive_downtime_hours: float = 24.0
    n_engines: int = 100
    expected_failure_events: int = 25
    pdm_detection_recall: float = 0.96
    false_alarm_rate: float = 0.04
    false_alarm_inspection_cost: float = 450.0


def compute_cost_analysis(params: CostParameters) -> dict[str, Any]:
    """Compute preventive vs. reactive cost comparison and sensitivity analysis."""
    # Reactive baseline (run-to-failure)
    reactive_per_event = params.reactive_repair_cost + (
        params.downtime_cost_per_hour * params.reactive_downtime_hours
    )
    reactive_total_cost = params.expected_failure_events * reactive_per_event

    # Predictive / Preventive PdM scenario
    preventive_per_event = params.preventive_cost + (
        params.downtime_cost_per_hour * params.preventive_downtime_hours
    )
    caught_failures = params.expected_failure_events * params.pdm_detection_recall
    missed_failures = params.expected_failure_events * (1.0 - params.pdm_detection_recall)
    healthy_cycles_engines = max(params.n_engines - params.expected_failure_events, 0)
    false_alarms = healthy_cycles_engines * params.false_alarm_rate

    pdm_preventive_cost = caught_failures * preventive_per_event
    pdm_missed_failure_cost = missed_failures * reactive_per_event
    pdm_false_alarm_cost = false_alarms * params.false_alarm_inspection_cost
    pdm_total_cost = pdm_preventive_cost + pdm_missed_failure_cost + pdm_false_alarm_cost

    estimated_savings = reactive_total_cost - pdm_total_cost
    savings_pct = (estimated_savings / reactive_total_cost * 100.0) if reactive_total_cost > 0 else 0.0

    # Sensitivity analysis across downtime cost and reactive repair multipliers
    sensitivity: list[dict[str, Any]] = []
    for mult in (0.5, 0.75, 1.0, 1.25, 1.5):
        scaled_reactive_event = (params.reactive_repair_cost * mult) + (
            params.downtime_cost_per_hour * mult * params.reactive_downtime_hours
        )
        scaled_reactive_total = params.expected_failure_events * scaled_reactive_event
        scaled_prev_event = params.preventive_cost + (
            params.downtime_cost_per_hour * mult * params.preventive_downtime_hours
        )
        scaled_pdm_total = (
            caught_failures * scaled_prev_event
            + missed_failures * scaled_reactive_event
            + pdm_false_alarm_cost
        )
        sensitivity.append(
            {
                "cost_multiplier": mult,
                "reactive_total_cost": round(scaled_reactive_total, 2),
                "predictive_total_cost": round(scaled_pdm_total, 2),
                "estimated_savings": round(scaled_reactive_total - scaled_pdm_total, 2),
            }
        )

    return {
        "simulation_disclaimer": (
            "All monetary values are configurable simulation assumptions for decision support, "
            "not verified real-world financial records."
        ),
        "assumptions": asdict(params),
        "reactive_per_event_cost": round(reactive_per_event, 2),
        "preventive_per_event_cost": round(preventive_per_event, 2),
        "reactive_total_cost": round(reactive_total_cost, 2),
        "predictive_total_cost": round(pdm_total_cost, 2),
        "estimated_savings": round(estimated_savings, 2),
        "savings_percentage": round(savings_pct, 2),
        "cost_breakdown": {
            "pdm_planned_preventive_cost": round(pdm_preventive_cost, 2),
            "pdm_missed_failure_cost": round(pdm_missed_failure_cost, 2),
            "pdm_false_alarm_inspection_cost": round(pdm_false_alarm_cost, 2),
        },
        "sensitivity_analysis": sensitivity,
        "formulas": {
            "reactive_per_event": "reactive_repair_cost + downtime_cost_per_hour * reactive_downtime_hours",
            "preventive_per_event": "preventive_cost + downtime_cost_per_hour * preventive_downtime_hours",
            "pdm_total_cost": "caught_failures * preventive_per_event + missed_failures * reactive_per_event + false_alarms * false_alarm_inspection_cost",
            "estimated_savings": "reactive_total_cost - pdm_total_cost",
        },
    }
