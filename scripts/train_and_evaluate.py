"""End-to-end Phase 3 & 4 training, MLflow tracking, threshold tuning, SHAP & final evaluation.

Strict leakage discipline:
- Official NASA test_FD001.txt + RUL_FD001.txt remain untouched until final evaluation.
- All CV splits, model selection, hyperparameter tuning, and threshold selection use
  GroupKFold by engine unit_id on training data only.
- Preprocessing pipeline (SimpleImputer + StandardScaler) is fitted on training folds only.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupShuffleSplit
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.data import (
    OP_SETTING_COLS,
    SENSOR_COLS,
    compute_data_version,
    find_constant_sensors,
    get_unit_group_folds,
    load_cmapss_fd001,
)
from src.features import (
    build_causal_features,
    build_preprocessing_pipeline,
    make_sequence_windows,
)
from src.training.lstm_model import LSTMSequenceClassifier
from src.training.metrics import compute_binary_metrics, find_optimal_threshold

FIG_DIR = ROOT / "reports" / "figures"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
FIG_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def _evaluate_oof_cv(
    model_name: str,
    model_fn,
    X: np.ndarray,
    y: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    fn_cost: float,
    fp_cost: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    oof = np.zeros(len(y), dtype=np.float64)
    for tr_idx, va_idx in folds:
        pipe = build_preprocessing_pipeline()
        X_tr = pipe.fit_transform(X[tr_idx])
        X_va = pipe.transform(X[va_idx])
        clf = model_fn()
        clf.fit(X_tr, y[tr_idx])
        oof[va_idx] = clf.predict_proba(X_va)[:, 1]
    th, opt_m = find_optimal_threshold(y, oof, fn_cost=fn_cost, fp_cost=fp_cost, min_recall=0.90)
    m_default = compute_binary_metrics(y, oof, threshold=0.5, fn_cost=fn_cost, fp_cost=fp_cost)
    return oof, {"default_0.5": m_default, "cost_opt": opt_m, "optimal_threshold": round(th, 4)}


def main() -> None:
    cfg = load_config()
    seed = int(cfg["project"]["random_seed"])
    horizon = int(cfg["data"]["failure_horizon_cycles"])
    fn_cost = float(cfg["cost_matrix"]["false_negative_cost"])
    fp_cost = float(cfg["cost_matrix"]["false_positive_cost"])
    raw_dir = ROOT / cfg["data"]["raw_dir"]

    # Configure local MLflow tracking
    tracking_uri = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(cfg["mlflow"]["experiment_name"])

    data_version = compute_data_version(raw_dir, "FD001")
    train_df, test_df, rul_df = load_cmapss_fd001(raw_dir, "FD001", failure_horizon=horizon)
    const_cols = find_constant_sensors(train_df, OP_SETTING_COLS + SENSOR_COLS, min_std=cfg["data"]["min_sensor_std"])
    active_sensors = [c for c in SENSOR_COLS if c not in const_cols]

    # Causal feature engineering (fit-free, strictly t' <= t per unit_id)
    # Using rolling + roc + ema + trend + raw (fast & strong; fft also tested in ablation)
    feature_groups = ("raw", "rolling", "roc", "ema", "trend")
    rw = tuple(cfg["features"]["rolling_windows"])
    es = tuple(cfg["features"]["ema_spans"])
    fft_w = int(cfg["features"]["fft_window"])

    print("Building causal features for train...")
    X_train_df = build_causal_features(
        train_df, sensor_cols=active_sensors, rolling_windows=rw, ema_spans=es,
        fft_window=fft_w, groups=feature_groups, include_cycle=True,
    )
    feature_cols = list(X_train_df.columns)
    X_train_all = X_train_df.to_numpy(dtype=np.float64)
    y_train_all = train_df["label"].to_numpy(dtype=int)
    folds = list(get_unit_group_folds(train_df, n_splits=5))

    pos_weight = float((y_train_all == 0).sum() / max((y_train_all == 1).sum(), 1))
    print(f"Train shape: {X_train_all.shape} | pos_rate={y_train_all.mean():.4f} | pos_weight={pos_weight:.2f}")

    # --- Light targeted hyperparameter tuning (GroupKFold CV) ---
    print("Tuning Random Forest & XGBoost on 5-fold GroupKFold...")
    best_rf_cfg = None
    best_rf_score = -1.0
    for max_depth, min_samples_leaf in [(8, 4), (12, 2), (16, 4)]:
        _, res = _evaluate_oof_cv(
            "rf_tune",
            lambda d=max_depth, l=min_samples_leaf: RandomForestClassifier(
                n_estimators=180, max_depth=d, min_samples_leaf=l,
                class_weight="balanced", n_jobs=-1, random_state=seed,
            ),
            X_train_all, y_train_all, folds, fn_cost, fp_cost,
        )
        score = res["cost_opt"]["pr_auc"]
        print(f"  RF depth={max_depth} leaf={min_samples_leaf} -> PR-AUC={score:.4f}, cost={res['cost_opt']['total_cost']:.0f}")
        if score > best_rf_score:
            best_rf_score = score
            best_rf_cfg = {"max_depth": max_depth, "min_samples_leaf": min_samples_leaf}

    best_xgb_cfg = None
    best_xgb_score = -1.0
    for max_depth, lr, n_est in [(3, 0.05, 200), (4, 0.05, 220), (5, 0.03, 250)]:
        _, res = _evaluate_oof_cv(
            "xgb_tune",
            lambda d=max_depth, r=lr, n=n_est: XGBClassifier(
                n_estimators=n, max_depth=d, learning_rate=r,
                subsample=0.8, colsample_bytree=0.7, reg_lambda=2.0,
                scale_pos_weight=pos_weight, eval_metric="logloss",
                random_state=seed, n_jobs=4,
            ),
            X_train_all, y_train_all, folds, fn_cost, fp_cost,
        )
        score = res["cost_opt"]["pr_auc"]
        print(f"  XGB depth={max_depth} lr={lr} n={n_est} -> PR-AUC={score:.4f}, cost={res['cost_opt']['total_cost']:.0f}")
        if score > best_xgb_score:
            best_xgb_score = score
            best_xgb_cfg = {"max_depth": max_depth, "learning_rate": lr, "n_estimators": n_est}

    # --- Full 5-fold GroupKFold OOF for tabular models ---
    oof_preds: dict[str, np.ndarray] = {}
    cv_summary: dict[str, dict[str, Any]] = {}

    model_specs = {
        "logistic_regression": (
            {"C": 0.5, "class_weight": "balanced", "max_iter": 500},
            lambda: LogisticRegression(C=0.5, class_weight="balanced", max_iter=500, random_state=seed),
        ),
        "random_forest": (
            {"n_estimators": 220, "class_weight": "balanced", **best_rf_cfg},
            lambda: RandomForestClassifier(
                n_estimators=220, class_weight="balanced", n_jobs=-1, random_state=seed, **best_rf_cfg
            ),
        ),
        "xgboost": (
            {"subsample": 0.8, "colsample_bytree": 0.7, "reg_lambda": 2.0, "scale_pos_weight": round(pos_weight, 3), **best_xgb_cfg},
            lambda: XGBClassifier(
                subsample=0.8, colsample_bytree=0.7, reg_lambda=2.0,
                scale_pos_weight=pos_weight, eval_metric="logloss",
                random_state=seed, n_jobs=4, **best_xgb_cfg
            ),
        ),
    }

    for name, (params, fn) in model_specs.items():
        print(f"\nTraining CV for {name}...")
        oof, res = _evaluate_oof_cv(name, fn, X_train_all, y_train_all, folds, fn_cost, fp_cost)
        oof_preds[name] = oof
        cv_summary[name] = res
        m = res["cost_opt"]
        print(f"  [{name}] ROC={m['roc_auc']:.4f} | PR={m['pr_auc']:.4f} | F1={m['f1']:.4f} | Rec={m['recall']:.4f} | Prec={m['precision']:.4f} | th={m['threshold']:.3f} | cost={m['total_cost']:.0f}")

        with mlflow.start_run(run_name=f"cv_{name}"):
            mlflow.log_params({"model": name, "data_version": data_version, "horizon": horizon, "n_features": len(feature_cols), **params})
            mlflow.log_metrics({
                "cv_roc_auc": m["roc_auc"], "cv_pr_auc": m["pr_auc"],
                "cv_f1": m["f1"], "cv_recall": m["recall"],
                "cv_precision": m["precision"], "cv_total_cost": m["total_cost"],
                "optimal_threshold": m["threshold"],
            })

    # --- Soft-voting Ensemble (LR + RF + XGBoost) ---
    ens_oof = 0.15 * oof_preds["logistic_regression"] + 0.35 * oof_preds["random_forest"] + 0.50 * oof_preds["xgboost"]
    ens_th, ens_m = find_optimal_threshold(y_train_all, ens_oof, fn_cost=fn_cost, fp_cost=fp_cost, min_recall=0.90)
    ens_def = compute_binary_metrics(y_train_all, ens_oof, threshold=0.5, fn_cost=fn_cost, fp_cost=fp_cost)
    oof_preds["ensemble_lr_rf_xgb"] = ens_oof
    cv_summary["ensemble_lr_rf_xgb"] = {"default_0.5": ens_def, "cost_opt": ens_m, "optimal_threshold": round(ens_th, 4)}
    print(f"\n  [ensemble_lr_rf_xgb] ROC={ens_m['roc_auc']:.4f} | PR={ens_m['pr_auc']:.4f} | F1={ens_m['f1']:.4f} | Rec={ens_m['recall']:.4f} | Prec={ens_m['precision']:.4f} | th={ens_m['threshold']:.3f} | cost={ens_m['total_cost']:.0f}")
    with mlflow.start_run(run_name="cv_ensemble_lr_rf_xgb"):
        mlflow.log_params({"model": "ensemble_lr_rf_xgb", "weights": "0.15*LR+0.35*RF+0.50*XGB", "data_version": data_version})
        mlflow.log_metrics({
            "cv_roc_auc": ens_m["roc_auc"], "cv_pr_auc": ens_m["pr_auc"],
            "cv_f1": ens_m["f1"], "cv_recall": ens_m["recall"],
            "cv_precision": ens_m["precision"], "cv_total_cost": ens_m["total_cost"],
            "optimal_threshold": ens_m["threshold"],
        })

    # --- PyTorch LSTM on raw active sensor causal windows (unit-level 80/20 val split) ---
    print("\nTraining PyTorch LSTM on causal 30-cycle windows (unit-level split)...")
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    tr_idx, va_idx = next(gss.split(train_df, y_train_all, groups=train_df["unit_id"]))
    lstm_scaler = build_preprocessing_pipeline()
    lstm_scaler.fit(train_df.iloc[tr_idx][active_sensors].to_numpy(dtype=np.float64))

    X_seq_tr, y_seq_tr, _, _ = make_sequence_windows(
        train_df.iloc[tr_idx], active_sensors, window_size=int(cfg["data"]["window_size"]), scaler=lstm_scaler, label_col="label"
    )
    X_seq_va, y_seq_va, _, _ = make_sequence_windows(
        train_df.iloc[va_idx], active_sensors, window_size=int(cfg["data"]["window_size"]), scaler=lstm_scaler, label_col="label"
    )
    lstm_clf = LSTMSequenceClassifier(
        input_dim=len(active_sensors), hidden_dim=48, num_layers=1, dropout=0.2,
        lr=1e-3, batch_size=256, epochs=12, patience=3, pos_weight=pos_weight, random_state=seed,
    )
    lstm_clf.fit(X_seq_tr, y_seq_tr, X_seq_va, y_seq_va)
    lstm_va_prob = lstm_clf.predict_proba(X_seq_va)[:, 1]
    lstm_th, lstm_m = find_optimal_threshold(y_seq_va, lstm_va_prob, fn_cost=fn_cost, fp_cost=fp_cost, min_recall=0.90)
    lstm_def = compute_binary_metrics(y_seq_va, lstm_va_prob, threshold=0.5, fn_cost=fn_cost, fp_cost=fp_cost)
    cv_summary["lstm_pytorch"] = {
        "eval_split": "unit_holdout_20pct_val",
        "default_0.5": lstm_def,
        "cost_opt": lstm_m,
        "optimal_threshold": round(lstm_th, 4),
        "epochs_run": len(lstm_clf.history_),
    }
    print(f"  [lstm_pytorch (20% unit val)] ROC={lstm_m['roc_auc']:.4f} | PR={lstm_m['pr_auc']:.4f} | F1={lstm_m['f1']:.4f} | Rec={lstm_m['recall']:.4f} | Prec={lstm_m['precision']:.4f} | th={lstm_m['threshold']:.3f} | cost={lstm_m['total_cost']:.0f}")
    with mlflow.start_run(run_name="val_lstm_pytorch"):
        mlflow.log_params({"model": "lstm_pytorch", "window_size": 30, "hidden_dim": 48, "epochs_run": len(lstm_clf.history_), "data_version": data_version})
        mlflow.log_metrics({
            "val_roc_auc": lstm_m["roc_auc"], "val_pr_auc": lstm_m["pr_auc"],
            "val_f1": lstm_m["f1"], "val_recall": lstm_m["recall"],
            "val_precision": lstm_m["precision"], "val_total_cost": lstm_m["total_cost"],
            "optimal_threshold": lstm_m["threshold"],
        })

    # --- Select Champion strictly by CV validation cost (min cost among tabular models with full OOF) ---
    # We keep tabular champion deployable with single saved sklearn pipeline in FastAPI.
    candidates = ["logistic_regression", "random_forest", "xgboost"]
    champion_name = min(candidates, key=lambda k: cv_summary[k]["cost_opt"]["total_cost"])
    champion_th = float(cv_summary[champion_name]["optimal_threshold"])
    print(f"\n>>> Selected Champion (by 5-fold GroupKFold expected cost): {champion_name} (threshold={champion_th:.4f})")

    # --- Fit final models on FULL training set (still NO test touched) ---
    final_pipe = build_preprocessing_pipeline()
    X_train_scaled = final_pipe.fit_transform(X_train_all)

    final_lr = LogisticRegression(C=0.5, class_weight="balanced", max_iter=500, random_state=seed).fit(X_train_scaled, y_train_all)
    final_rf = RandomForestClassifier(n_estimators=220, class_weight="balanced", n_jobs=-1, random_state=seed, **best_rf_cfg).fit(X_train_scaled, y_train_all)
    final_xgb = XGBClassifier(
        subsample=0.8, colsample_bytree=0.7, reg_lambda=2.0,
        scale_pos_weight=pos_weight, eval_metric="logloss",
        random_state=seed, n_jobs=4, **best_xgb_cfg
    ).fit(X_train_scaled, y_train_all)

    fitted_map = {
        "logistic_regression": final_lr,
        "random_forest": final_rf,
        "xgboost": final_xgb,
    }
    champion_model = fitted_map[champion_name]

    # --- SINGLE FINAL EVALUATION on held-out official NASA test_FD001.txt ---
    print("\nRunning FINAL evaluation on untouched official NASA test_FD001.txt...")
    X_test_df = build_causal_features(
        test_df, sensor_cols=active_sensors, rolling_windows=rw, ema_spans=es,
        fft_window=fft_w, groups=feature_groups, include_cycle=True,
    )
    X_test_scaled = final_pipe.transform(X_test_df[feature_cols].to_numpy(dtype=np.float64))
    y_test_all = test_df["label"].to_numpy(dtype=int)

    # Also compute NASA standard last-cycle-per-engine evaluation (100 engines)
    last_idx = test_df.groupby("unit_id")["cycle"].idxmax().sort_values().to_numpy()
    y_test_last = y_test_all[last_idx]

    test_results: dict[str, Any] = {}
    test_probs_all: dict[str, np.ndarray] = {}
    for name, mdl in fitted_map.items():
        p = mdl.predict_proba(X_test_scaled)[:, 1]
        test_probs_all[name] = p
        th = float(cv_summary[name]["optimal_threshold"])
        m_all = compute_binary_metrics(y_test_all, p, threshold=th, fn_cost=fn_cost, fp_cost=fp_cost)
        m_last = compute_binary_metrics(y_test_last, p[last_idx], threshold=th, fn_cost=fn_cost, fp_cost=fp_cost)
        test_results[name] = {"all_cycles": m_all, "last_cycle_100_engines": m_last}
        print(f"  TEST {name:20s} | all-cycles: Rec={m_all['recall']:.4f} Prec={m_all['precision']:.4f} F1={m_all['f1']:.4f} ROC={m_all['roc_auc']:.4f} PR={m_all['pr_auc']:.4f} | last-100: Rec={m_last['recall']:.4f} F1={m_last['f1']:.4f}")

    ens_test_p = 0.15 * test_probs_all["logistic_regression"] + 0.35 * test_probs_all["random_forest"] + 0.50 * test_probs_all["xgboost"]
    test_probs_all["ensemble_lr_rf_xgb"] = ens_test_p
    test_results["ensemble_lr_rf_xgb"] = {
        "all_cycles": compute_binary_metrics(y_test_all, ens_test_p, threshold=ens_th, fn_cost=fn_cost, fp_cost=fp_cost),
        "last_cycle_100_engines": compute_binary_metrics(y_test_last, ens_test_p[last_idx], threshold=ens_th, fn_cost=fn_cost, fp_cost=fp_cost),
    }

    # LSTM held-out test evaluation
    X_seq_te, y_seq_te, te_units, te_cycles = make_sequence_windows(
        test_df, active_sensors, window_size=int(cfg["data"]["window_size"]), scaler=lstm_scaler, label_col="label"
    )
    lstm_te_p = lstm_clf.predict_proba(X_seq_te)[:, 1]
    te_last_mask = np.zeros(len(te_units), dtype=bool)
    for uid in np.unique(te_units):
        idxs = np.where(te_units == uid)[0]
        te_last_mask[idxs[np.argmax(te_cycles[idxs])]] = True
    test_results["lstm_pytorch"] = {
        "all_cycles": compute_binary_metrics(y_seq_te, lstm_te_p, threshold=lstm_th, fn_cost=fn_cost, fp_cost=fp_cost),
        "last_cycle_100_engines": compute_binary_metrics(y_seq_te[te_last_mask], lstm_te_p[te_last_mask], threshold=lstm_th, fn_cost=fn_cost, fp_cost=fp_cost),
    }
    lm_all = test_results["lstm_pytorch"]["all_cycles"]
    lm_last = test_results["lstm_pytorch"]["last_cycle_100_engines"]
    print(f"  TEST {'lstm_pytorch':20s} | all-cycles: Rec={lm_all['recall']:.4f} Prec={lm_all['precision']:.4f} F1={lm_all['f1']:.4f} ROC={lm_all['roc_auc']:.4f} PR={lm_all['pr_auc']:.4f} | last-100: Rec={lm_last['recall']:.4f} F1={lm_last['f1']:.4f}")

    # --- Save Champion Bundle & Metadata ---
    bundle = {
        "preprocessing_pipeline": final_pipe,
        "model": champion_model,
        "active_sensors": active_sensors,
        "feature_cols": feature_cols,
        "feature_groups": list(feature_groups),
        "rolling_windows": list(rw),
        "ema_spans": list(es),
        "fft_window": fft_w,
    }
    joblib.dump(bundle, MODEL_DIR / "champion_bundle.joblib")

    # Log champion model & register in MLflow
    with mlflow.start_run(run_name=f"CHAMPION_{champion_name}") as run:
        champ_test = test_results[champion_name]["all_cycles"]
        mlflow.log_params({
            "champion_model": champion_name,
            "data_version": data_version,
            "horizon_cycles": horizon,
            "threshold": champion_th,
            "fn_cost": fn_cost,
            "fp_cost": fp_cost,
            "n_features": len(feature_cols),
        })
        mlflow.log_metrics({
            "test_recall": champ_test["recall"],
            "test_precision": champ_test["precision"],
            "test_f1": champ_test["f1"],
            "test_roc_auc": champ_test["roc_auc"],
            "test_pr_auc": champ_test["pr_auc"],
            "test_total_cost": champ_test["total_cost"],
        })
        model_info = mlflow.sklearn.log_model(
            champion_model,
            artifact_path="model",
            registered_model_name=cfg["mlflow"]["registered_model_name"],
        )
        run_id = run.info.run_id

    metadata = {
        "model_name": champion_name,
        "model_version": "v1",
        "mlflow_run_id": run_id,
        "dataset_id": "FD001",
        "data_version": data_version,
        "failure_horizon_cycles": horizon,
        "threshold": champion_th,
        "cost_matrix": cfg["cost_matrix"],
        "risk_levels": cfg["risk_levels"],
        "active_sensors": active_sensors,
        "n_features": len(feature_cols),
        "feature_groups": list(feature_groups),
        "validation_metrics": cv_summary[champion_name]["cost_opt"],
        "test_metrics": test_results[champion_name]["all_cycles"],
        "test_last_100_metrics": test_results[champion_name]["last_cycle_100_engines"],
    }
    (MODEL_DIR / "champion_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Save reference sensor sample for drift monitoring
    train_df[active_sensors].to_parquet(ROOT / "data" / "processed" / "reference_sensors.parquet", index=False) if False else train_df[active_sensors].to_csv(MODEL_DIR / "reference_sensors.csv", index=False)

    # --- Error analysis on champion (held-out test) ---
    cp = test_probs_all[champion_name]
    cpred = (cp >= champion_th).astype(int)
    err_df = test_df[["unit_id", "cycle", "rul", "label"]].copy()
    err_df["prob"] = cp
    err_df["pred"] = cpred
    fn_rows = err_df[(err_df["label"] == 1) & (err_df["pred"] == 0)]
    fp_rows = err_df[(err_df["label"] == 0) & (err_df["pred"] == 1)]
    error_analysis = {
        "n_false_negatives": int(len(fn_rows)),
        "fn_mean_rul": round(float(fn_rows["rul"].mean()), 2) if len(fn_rows) else None,
        "fn_median_rul": round(float(fn_rows["rul"].median()), 2) if len(fn_rows) else None,
        "fn_rul_ge_20_pct": round(float((fn_rows["rul"] >= 20).mean() * 100), 1) if len(fn_rows) else None,
        "n_false_positives": int(len(fp_rows)),
        "fp_mean_rul": round(float(fp_rows["rul"].mean()), 2) if len(fp_rows) else None,
        "fp_median_rul": round(float(fp_rows["rul"].median()), 2) if len(fp_rows) else None,
        "fp_rul_le_50_pct": round(float((fp_rows["rul"] <= 50).mean() * 100), 1) if len(fp_rows) else None,
        "top_fn_units": {str(k): int(v) for k, v in fn_rows["unit_id"].value_counts().head(5).items()},
        "top_fp_units": {str(k): int(v) for k, v in fp_rows["unit_id"].value_counts().head(5).items()},
    }

    # --- Plots: ROC, PR, Confusion Matrix, Cost vs Threshold, SHAP ---
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for name, p in test_probs_all.items():
        if name == "lstm_pytorch":
            continue
        fpr, tpr, _ = roc_curve(y_test_all, p)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_test_all, p):.3f})")
        prec, rec, _ = precision_recall_curve(y_test_all, p)
        axes[1].plot(rec, prec, label=f"{name} (AP={average_precision_score(y_test_all, p):.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[0].set_title("Held-Out Test ROC Curves (FD001 All Cycles)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend(fontsize=8)

    axes[1].set_title("Held-Out Test Precision-Recall Curves (FD001 All Cycles)")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eval_roc_pr_curves.png", dpi=150)
    plt.close(fig)

    # Confusion Matrix + Cost vs Threshold
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    cm = confusion_matrix(y_test_all, cpred, labels=[0, 1])
    ConfusionMatrixDisplay(cm, display_labels=["Healthy", "Near Failure"]).plot(ax=axes[0], cmap="Blues", colorbar=False)
    axes[0].set_title(f"Champion ({champion_name}) Test CM @ th={champion_th:.3f}")

    ths = np.linspace(0.05, 0.95, 91)
    costs = [
        compute_binary_metrics(y_train_all, oof_preds[champion_name], threshold=float(t), fn_cost=fn_cost, fp_cost=fp_cost)["total_cost"]
        for t in ths
    ]
    axes[1].plot(ths, costs, color="#d62728", linewidth=2)
    axes[1].axvline(champion_th, color="#1f77b4", linestyle="--", label=f"Chosen th={champion_th:.3f}")
    axes[1].set_title(f"Validation Expected Cost vs Threshold (C_FN={fn_cost:.0f}, C_FP={fp_cost:.0f})")
    axes[1].set_xlabel("Decision Threshold")
    axes[1].set_ylabel("Total Cost (OOF Validation)")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eval_cm_and_threshold_cost.png", dpi=150)
    plt.close(fig)

    # Error analysis RUL distribution
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    if len(fn_rows):
        axes[0].hist(fn_rows["rul"], bins=15, color="#d62728", edgecolor="white")
    axes[0].set_title(f"False Negatives RUL Distribution (n={len(fn_rows)})")
    axes[0].set_xlabel("True RUL (cycles)")
    if len(fp_rows):
        axes[1].hist(fp_rows["rul"], bins=20, color="#ff7f0e", edgecolor="white")
    axes[1].set_title(f"False Positives RUL Distribution (n={len(fp_rows)})")
    axes[1].set_xlabel("True RUL (cycles)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eval_error_analysis_rul.png", dpi=150)
    plt.close(fig)

    # Feature importance / SHAP on champion
    print("Computing feature importance / SHAP...")
    top_features: list[dict[str, Any]] = []
    if champion_name in ("xgboost", "random_forest"):
        rng = np.random.default_rng(seed)
        s_idx = rng.choice(len(X_test_scaled), size=min(400, len(X_test_scaled)), replace=False)
        X_shap_df = pd.DataFrame(X_test_scaled[s_idx], columns=feature_cols)
        explainer = shap.TreeExplainer(champion_model)
        sv = explainer.shap_values(X_shap_df)
        if isinstance(sv, list):
            sv = sv[1]
        elif np.ndim(sv) == 3:
            sv = sv[:, :, 1]
        mean_abs = np.abs(sv).mean(axis=0)
        order = np.argsort(mean_abs)[::-1][:15]
        top_features = [{"feature": feature_cols[i], "mean_abs_shap": round(float(mean_abs[i]), 5)} for i in order]
        fig, ax = plt.subplots(figsize=(9, 6))
        ax.barh([d["feature"] for d in top_features][::-1], [d["mean_abs_shap"] for d in top_features][::-1], color="#1f77b4")
        ax.set_title(f"Top 15 Features by Mean |SHAP| — {champion_name}")
        ax.set_xlabel("Mean |SHAP value|")
        fig.tight_layout()
        fig.savefig(FIG_DIR / "eval_shap_importance.png", dpi=150)
        plt.close(fig)
    else:
        coefs = np.abs(champion_model.coef_[0])
        order = np.argsort(coefs)[::-1][:15]
        top_features = [{"feature": feature_cols[i], "abs_coef": round(float(coefs[i]), 5)} for i in order]
        fig, ax = plt.subplots(figsize=(9, 6))
        ax.barh([d["feature"] for d in top_features][::-1], [d["abs_coef"] for d in top_features][::-1], color="#1f77b4")
        ax.set_title(f"Top 15 Features by |Coefficient| — {champion_name}")
        ax.set_xlabel("|Standardized Coefficient|")
        fig.tight_layout()
        fig.savefig(FIG_DIR / "eval_shap_importance.png", dpi=150)
        plt.close(fig)

    full_report = {
        "data_version": data_version,
        "champion_name": champion_name,
        "champion_threshold": champion_th,
        "best_rf_cfg": best_rf_cfg,
        "best_xgb_cfg": best_xgb_cfg,
        "cv_summary": cv_summary,
        "test_results": test_results,
        "error_analysis": error_analysis,
        "top_features": top_features,
    }
    (REPORT_DIR / "modeling_results.json").write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    print(f"\nSaved full results to {REPORT_DIR / 'modeling_results.json'}")
    print(f"Champion saved to {MODEL_DIR / 'champion_bundle.joblib'}")


if __name__ == "__main__":
    main()
