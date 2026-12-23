# Evaluation Report — NASA C-MAPSS FD001

**Dataset Version (SHA-256[:16]):** `ae9e90404ec8fea1`  
**Task:** Binary classification — will engine fail within **N = 30 cycles**?  
**Cost Matrix (Explicit Assumption):** $C_{\text{FN}} = 10$, $C_{\text{FP}} = 1$ (missed failure is 10× costlier than a false alarm).

---

## 1. Validation Comparison (5-Fold `GroupKFold` by `unit_id`)

All tuning and threshold optimization occurred strictly on training folds before touching `test_FD001.txt`.

| Model | Opt. Threshold | Recall | Precision | F1 | ROC-AUC | PR-AUC | Total Cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Logistic Regression (Champion)** | `0.095` | `0.9926` | `0.8355` | `0.9073` | `0.9982` | `0.9903` | **`836.0`** |
| Ensemble (0.15 LR + 0.35 RF + 0.50 XGB) | `0.195` | `0.9926` | `0.8108` | `0.8925` | `0.9974` | `0.9858` | `948.0` |
| XGBoost (`depth=4, lr=0.05, n=220`) | `0.095` | `0.9929` | `0.7900` | `0.8799` | `0.9972` | `0.9848` | `1,038.0` |
| Random Forest (`depth=16, leaf=4`) | `0.180` | `0.9913` | `0.7336` | `0.8432` | `0.9949` | `0.9728` | `1,386.0` |
| PyTorch LSTM (`20% unit holdout val`) | `0.360` | `0.9903` | `0.7723` | `0.8678` | `0.9964` | `0.9815` | `241.0`\* |

\*LSTM was evaluated on a single 20% unit-level validation split (`4,070` rows) rather than all 5 folds (`20,631` rows).

---

## 2. Final Held-Out Official NASA Test Set (`test_FD001.txt`, 100 Unseen Engines)

Evaluated **once** with the frozen validation thresholds:

### A. All Observed Cycles (`13,096` rows, `332` positive = `2.53%`)

| Model | Threshold | Recall | Precision | F1 | ROC-AUC | PR-AUC | TN | FP | FN | TP | Total Cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Logistic Regression** | `0.095` | **`0.9759`** | **`0.6680`** | **`0.7931`** | **`0.9985`** | **`0.9499`** | `12,603` | `161` | `8` | `324` | **`241.0`** |
| Ensemble (LR+RF+XGB) | `0.195` | `0.9669` | `0.6524` | `0.7791` | `0.9982` | `0.9436` | `12,593` | `171` | `11` | `321` | `281.0` |
| XGBoost | `0.095` | `0.9669` | `0.6161` | `0.7526` | `0.9979` | `0.9354` | `12,564` | `200` | `11` | `321` | `310.0` |
| Random Forest | `0.180` | `0.9729` | `0.5820` | `0.7283` | `0.9971` | `0.9049` | `12,532` | `232` | `9` | `323` | `322.0` |
| PyTorch LSTM | `0.360` | `0.9699` | `0.5802` | `0.7260` | `0.9973` | `0.9172` | `12,531` | `233` | `10` | `322` | `333.0` |

### B. Standard NASA Benchmark — Last Observed Cycle per Engine (`100` engines, `25` positive)

Every model achieved **100% Recall (`FN = 0`, `TP = 25`)** with only `3` false alarms (`Precision = 0.8929`, `F1 = 0.9434`, `Total Cost = 3.0`). On ranking metrics, Logistic Regression led with **ROC-AUC = `0.9984`** and **PR-AUC = `0.9952`**.

---

## 3. Why Did Logistic Regression Beat Tree Ensembles?

With our engineered **causal degradation features** (expanding `baseline_delta`, rolling means/stds, EMAs, and linear slopes), the decision boundary between healthy and degrading engines becomes nearly linearly separable. A regularized linear model (`C=0.5`) avoids axis-aligned tree overfitting across unseen engine baselines and achieves both lower CV cost (`836` vs `1,038`) and better held-out generalization (`241` vs `310`).

---

## 4. Error Analysis (Champion on Held-Out Test Set)

- **False Negatives (`n = 8` out of `332` positive cycles):** Mean RUL = `29.5` cycles, Median = `30.0` cycles — **100.0%** occurred at `RUL >= 20`, right on the `N = 30` label boundary. Zero engines were missed close to failure.
- **False Positives (`n = 161` out of `12,764` healthy cycles):** Mean RUL = `41.07` cycles, Median = `35.0` cycles — **96.9%** occurred at `RUL <= 50` (early warnings slightly ahead of the 30-cycle cutoff).
- **Diagnostic Plots:** See `reports/figures/eval_roc_pr_curves.png`, `eval_cm_and_threshold_cost.png`, `eval_error_analysis_rul.png`, and `eval_shap_importance.png`.

---

## 5. Stated Limitations

1. **Class prevalence shift:** Test trajectories are truncated prior to failure (`2.53%` positive vs `15.03%` in train), lowering all-cycles precision and PR-AUC relative to CV.
2. **Single operating condition (`FD001`):** Results do not yet cover multi-condition flight regimes (`FD002`–`FD004`).
3. **Simulated data & sensor scope:** NASA C-MAPSS simulates turbofan degradation and does not include real vibration or humidity sensors, sensor dropouts, or maintenance resets.
4. **Calibrated cost ratio:** The `10:1` FN:FP cost assumption should be replaced with actual plant downtime and inspection costs before production deployment.
