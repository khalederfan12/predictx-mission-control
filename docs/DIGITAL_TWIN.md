# Digital Twin / Interactive Machine Simulator

## Scope Notice
The Digital Twin (`src/simulation/twin.py`) is a **software simulation** replaying NASA C-MAPSS `FD001` turbofan trajectories with optional what-if perturbations. It is **not** connected to physical factory equipment.

## Capabilities
- **Scenarios:** `historical_replay` and `accelerated_degradation`.
- **Controls:** Start, Step Forward, Pause, Resume, and Reset (`POST /simulation/start`, `/step`, `/pause`, `/resume`, `/reset`).
- **What-If Analysis:** Perturb documented C-MAPSS channels (e.g., `s4` T50, `s11` Ps30, `s12` phi) and immediately observe updated failure probability, RUL, and anomaly score.
- **Persistence:** Session state and event timelines are persisted in SQLite (`simulation_sessions`).
- **Dashboard:** Page `10. Digital Twin Simulator`.
