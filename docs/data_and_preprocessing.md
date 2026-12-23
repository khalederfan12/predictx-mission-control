# Data & Preprocessing Documentation

## 1. Dataset Source & Licence

- **Dataset:** NASA C-MAPSS (Commercial Modular Aero-Propulsion System Simulation) — Turbofan Engine Degradation Simulation Dataset (`FD001`).
- **Original Authors:** A. Saxena, K. Goebel, D. Simon, and N. Eklund (2008), *"Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation"*, PHM08.
- **Primary Source Used:** NASA Open Data / Prognostics Data Repository archive (`https://data.nasa.gov/docs/legacy/CMAPSSData.zip`), downloaded reproducibly via `scripts/download_data.py`.
- **Licence / Usage Terms:** Public domain / U.S. Government work (NASA PCoE open research dataset). Permitted for educational, research, and commercial use with proper citation.
- **Raw Data Policy:** Raw `.txt` files are **not** committed to Git (`.gitignore` excludes `data/raw/`). Anyone can reproduce them with:
  ```bash
  python scripts/download_data.py --output-dir data/raw --subsets FD001
  ```

## 2. Honesty Note on Sensor Channels

The course booklet mentions generic industrial sensor examples (*vibration, temperature, pressure, humidity*). **NASA C-MAPSS does NOT contain real vibration or humidity channels.** Below is the exact, unmapped data dictionary for all 26 columns.

## 3. Data Dictionary (`FD001`)

| Column | Symbol | Description | Unit |
|---|---|---|---|
| `unit_id` | — | Engine unit identifier (1..100 train, 1..100 test) | integer |
| `cycle` | — | Operational flight cycle index (1-based) | cycles |
| `op_setting_1` | — | Operational setting 1 (altitude proxy) | scaled |
| `op_setting_2` | — | Operational setting 2 (Mach number proxy) | scaled |
| `op_setting_3` | — | Operational setting 3 (TRA / throttle resolver angle) | scaled |
| `s1` | T2 | Total temperature at fan inlet | °R |
| `s2` | T24 | Total temperature at LPC outlet | °R |
| `s3` | T30 | Total temperature at HPC outlet | °R |
| `s4` | T50 | Total temperature at LPT outlet | °R |
| `s5` | P2 | Pressure at fan inlet | psia |
| `s6` | P15 | Total pressure in bypass-duct | psia |
| `s7` | P30 | Total pressure at HPC outlet | psia |
| `s8` | Nf | Physical fan speed | rpm |
| `s9` | Nc | Physical core speed | rpm |
| `s10` | epr | Engine pressure ratio (P50/P2) | dimensionless |
| `s11` | Ps30 | Static pressure at HPC outlet | psia |
| `s12` | phi | Ratio of fuel flow to Ps30 | pps/psi |
| `s13` | NRf | Corrected fan speed | rpm |
| `s14` | NRc | Corrected core speed | rpm |
| `s15` | BPR | Bypass ratio | dimensionless |
| `s16` | farB | Burner fuel-air ratio | dimensionless |
| `s17` | htBleed | Bleed enthalpy | dimensionless |
| `s18` | Nf_dmd | Demanded fan speed | rpm |
| `s19` | PCNfR_dmd | Demanded corrected fan speed | rpm |
| `s20` | W31 | HPT coolant bleed | lbm/s |
| `s21` | W32 | LPT coolant bleed | lbm/s |

## 4. Target Definition

- **Training set (`train_FD001.txt`):** Each engine runs to failure, so $\text{RUL}_{u,t} = \max_{t'}(t'_{u}) - t$.
- **Test set (`test_FD001.txt` + `RUL_FD001.txt`):** Each engine trajectory ends before failure, and `RUL_FD001.txt` gives the remaining cycles after its last observed cycle.
- **Primary binary label:** `label = 1` if `rul <= 30` else `0` (imminent failure within 30 cycles).

## 5. Splitting & Leakage Prevention

1. **Official held-out test set:** `test_FD001.txt` + `RUL_FD001.txt` are never used during EDA decisions, feature selection, scaling, tuning, or threshold selection.
2. **Grouped unit-level cross-validation:** All internal splits use `GroupKFold(n_splits=5)` grouped by `unit_id`, so no engine appears in both train and validation.
3. **Causal time-series guarantee:** Every engineered feature (rolling stats, EMA, delta/rate-of-change, linear degradation slope, FFT spectral energy) uses past and current cycles ($t' \le t$) within the same `unit_id` only. Together with unit-level grouping, this satisfies the time-series cross-validation requirement with zero future or identity leakage.
4. **Fit-on-train-only preprocessing:** Constant-sensor removal, median imputation, and `StandardScaler` are fitted strictly on training folds inside a serialized scikit-learn pipeline saved alongside the model and reused identically by FastAPI during inference.
