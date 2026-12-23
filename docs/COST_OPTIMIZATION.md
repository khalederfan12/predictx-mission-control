# Maintenance Cost Optimization

## Scope Notice
All financial values in `src/costs/optimizer.py` are **configurable simulation assumptions** for decision support, not verified real-world accounting data.

## Formulas
- $\text{Reactive Per Event} = \text{reactive\_repair\_cost} + \text{downtime\_cost\_per\_hour} \times \text{reactive\_downtime\_hours}$
- $\text{Preventive Per Event} = \text{preventive\_cost} + \text{downtime\_cost\_per\_hour} \times \text{preventive\_downtime\_hours}$
- $\text{PdM Total Cost} = (\text{caught\_failures} \times \text{Preventive Per Event}) + (\text{missed\_failures} \times \text{Reactive Per Event}) + (\text{false\_alarms} \times \text{false\_alarm\_inspection\_cost})$
- $\text{Estimated Savings} = \text{Reactive Total Cost} - \text{PdM Total Cost}$

## API & Dashboard
- `GET /cost/analysis` accepts query parameters for all cost and scheduling assumptions and returns a full breakdown plus sensitivity analysis (`0.5x` to `1.5x` multipliers).
- **Dashboard:** Page `11. Cost Optimization`.
