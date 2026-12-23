"""Train and evaluate RUL Regression (RUL_MAX=125) and Independent Anomaly Detection.

Strict leakage discipline:
- All CV splits use GroupKFold by unit_id on train_FD001.txt only.
- Preprocessing pipelines are fitted on training folds only.
- Anomaly detectors are fitted strictly on training data (healthy cycles RUL > 30),
  never on validation or test_FD001.txt.
- Official test_FD001.txt + RUL_FD001.txt remain untouched until final evaluation.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import LocalOutlierFactor
from xgboost import XGBRegressor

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
from src.features import build_causal_features, build_preprocessing_pipeline
from src.rul import cap_rul, compute_regression_metrics

MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
FIG_DIR = REPORT_DIR / "figures"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)


def train_rul_models(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    active_sensors: list[str],
    cfg: dict[str, Any],
    data_version: str,
) -> dict[str, Any]:
    """Train Ridge, RandomForestRegressor, and XGBRegressor on capped RUL (RUL_MAX=125)."""
    seed = int(cfg["project"]["random_seed"])
    rul_max = int(cfg["rul"]["rul_max"])
    rw = tuple(cfg["features"]["rolling_windows"])
    es = tuple(cfg["features"]["ema_spans"])
    fft_w = int(cfg["features"]["fft_window"])
    feature_groups = ("raw", "rolling", "roc", "ema", "trend")

    print("Building causal features for RUL regression...")
    X_train_df = build_causal_features(
        train_df, sensor_cols=active_sensors, rolling_windows=rw, ema_spans=es,
        fft_window=fft_w, groups=feature_groups, include_cycle=True,
    )
    X_test_df = build_causal_features(
        test_df, sensor_cols=active_sensors, rolling_windows=rw, ema_spans=es,
        fft_window=fft_w, groups=feature_groups, include_cycle=True,
    )
    feature_cols = list(X_train_df.columns)
    X_train = X_train_df.to_numpy(dtype=np.float64)
    X_test = X_test_df[feature_cols].to_numpy(dtype=np.float64)

    y_train_capped = cap_rul(train_df["rul"].to_numpy(), rul_max=rul_max)
    y_test_raw = test_df["rul"].to_numpy(dtype=np.float64)
    y_test_capped = cap_rul(y_test_raw, rul_max=rul_max)
    last_idx = test_df.groupby("unit_id")["cycle"].idxmax().sort_values().to_numpy()

    folds = list(get_unit_group_folds(train_df, n_splits=int(cfg["split"]["n_folds"])))

    candidates = {
        "ridge_regressor": lambda: Ridge(alpha=10.0, random_state=seed),
        "random_forest_regressor": lambda: RandomForestRegressor(
            n_estimators=80, max_depth=12, min_samples_leaf=4, max_features="sqrt", n_jobs=2, random_state=seed
        ),
        "xgboost_regressor": lambda: XGBRegressor(
            n_estimators=180, max_depth=4, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, n_jobs=2, random_state=seed, objective="reg:squarederror",
        ),
    }

    mlflow.set_experiment(cfg["rul"]["experiment_name"])

    cv_results: dict[str, dict[str, float]] = {}
    test_results: dict[str, dict[str, Any]] = {}
    best_name = ""
    best_rmse = float("inf")

    for name, model_fn in candidates.items():
        oof = np.zeros(len(y_train_capped), dtype=np.float64)
        for tr_idx, va_idx in folds:
            pipe = build_preprocessing_pipeline()
            X_tr = pipe.fit_transform(X_train[tr_idx])
            X_va = pipe.transform(X_train[va_idx])
            reg = model_fn()
            reg.fit(X_tr, y_train_capped[tr_idx])
            oof[va_idx] = np.clip(reg.predict(X_va), 0.0, float(rul_max))

        cv_m = compute_regression_metrics(y_train_capped, oof)
        cv_results[name] = cv_m
        print(f"  CV  {name:25s} | MAE={cv_m['mae']:.2f} | RMSE={cv_m['rmse']:.2f} | R2={cv_m['r2']:.4f}")
        if cv_m["rmse"] < best_rmse:
            best_rmse = cv_m["rmse"]
            best_name = name

    # Fit all candidates on full train for held-out test comparison
    final_pipe = build_preprocessing_pipeline()
    X_train_scaled = final_pipe.fit_transform(X_train)
    X_test_scaled = final_pipe.transform(X_test)

    best_model = None
    best_run_id = ""
    best_test_preds = None

    for name, model_fn in candidates.items():
        reg = model_fn()
        reg.fit(X_train_scaled, y_train_capped)
        preds_all = np.clip(reg.predict(X_test_scaled), 0.0, float(rul_max))
        m_all = compute_regression_metrics(y_test_capped, preds_all)
        m_last = compute_regression_metrics(y_test_capped[last_idx], preds_all[last_idx])
        test_results[name] = {"all_cycles": m_all, "last_cycle_100_engines": m_last}
        print(
            f"  TEST {name:24s} | all RMSE={m_all['rmse']:.2f} MAE={m_all['mae']:.2f} R2={m_all['r2']:.4f} | "
            f"last-100 RMSE={m_last['rmse']:.2f} NASA={m_last['nasa_score']:.1f}"
        )

        with mlflow.start_run(run_name=f"RUL_{name}") as run:
            mlflow.log_params({
                "model_name": name,
                "rul_max": rul_max,
                "data_version": data_version,
                "n_features": len(feature_cols),
            })
            mlflow.log_metrics({
                "cv_mae": cv_results[name]["mae"],
                "cv_rmse": cv_results[name]["rmse"],
                "cv_r2": cv_results[name]["r2"],
                "test_mae": m_all["mae"],
                "test_rmse": m_all["rmse"],
                "test_r2": m_all["r2"],
                "test_last100_rmse": m_last["rmse"],
                "test_last100_nasa_score": m_last["nasa_score"],
            })
            if name == best_name:
                best_model = reg
                best_run_id = run.info.run_id
                best_test_preds = preds_all
                if "xgboost" in name:
                    mlflow.xgboost.log_model(
                        reg,
                        name="model",
                        registered_model_name=cfg["rul"]["registered_model_name"],
                    )
                else:
                    mlflow.sklearn.log_model(
                        reg,
                        name="model",
                        registered_model_name=cfg["rul"]["registered_model_name"],
                    )

    bundle = {
        "preprocessing_pipeline": final_pipe,
        "model": best_model,
        "active_sensors": active_sensors,
        "feature_cols": feature_cols,
        "feature_groups": list(feature_groups),
        "rolling_windows": list(rw),
        "ema_spans": list(es),
        "fft_window": fft_w,
    }
    joblib.dump(bundle, MODEL_DIR / "rul_bundle.joblib")

    metadata = {
        "model_name": best_name,
        "model_version": "v1",
        "mlflow_run_id": best_run_id,
        "dataset_id": "FD001",
        "data_version": data_version,
        "rul_max": rul_max,
        "active_sensors": active_sensors,
        "n_features": len(feature_cols),
        "feature_groups": list(feature_groups),
        "validation_metrics": cv_results[best_name],
        "test_metrics": test_results[best_name]["all_cycles"],
        "test_last_100_metrics": test_results[best_name]["last_cycle_100_engines"],
    }
    (MODEL_DIR / "rul_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Plot RUL predicted vs true on last-100 engines
    if best_test_preds is not None:
        fig, ax = plt.subplots(figsize=(7, 5))
        yt_last = y_test_capped[last_idx]
        yp_last = best_test_preds[last_idx]
        ax.scatter(yt_last, yp_last, alpha=0.75, color="#1f77b4", edgecolors="white")
        ax.plot([0, rul_max], [0, rul_max], "r--", label="Ideal (y_pred = y_true)")
        ax.set_xlabel(f"True Capped RUL (max={rul_max})")
        ax.set_ylabel("Predicted RUL (cycles)")
        ax.set_title(f"Held-Out Test RUL Predictions ({best_name}, Last-100 Engines)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(FIG_DIR / "rul_pred_vs_true.png", dpi=150)
        plt.close(fig)

    out = {
        "data_version": data_version,
        "rul_max": rul_max,
        "champion_name": best_name,
        "cv_results": cv_results,
        "test_results": test_results,
    }
    (REPORT_DIR / "rul_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def train_anomaly_models(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    active_sensors: list[str],
    cfg: dict[str, Any],
    data_version: str,
) -> dict[str, Any]:
    """Train Isolation Forest and Local Outlier Factor strictly on healthy training cycles."""
    seed = int(cfg["project"]["random_seed"])
    contamination = float(cfg["anomaly"]["contamination"])
    q_thresh = float(cfg["anomaly"]["threshold_quantile"])

    # Fit strictly on healthy training rows (RUL > 30) so normal baseline is learned without leakage
    healthy_train = train_df[train_df["rul"] > int(cfg["data"]["failure_horizon_cycles"])].copy()
    X_healthy = healthy_train[active_sensors].to_numpy(dtype=np.float64)
    X_train_all = train_df[active_sensors].to_numpy(dtype=np.float64)
    y_train_near_fail = (train_df["label"] == 1).to_numpy(dtype=int)

    X_test = test_df[active_sensors].to_numpy(dtype=np.float64)
    y_test_near_fail = (test_df["label"] == 1).to_numpy(dtype=int)

    pipe = build_preprocessing_pipeline()
    X_healthy_scaled = pipe.fit_transform(X_healthy)
    X_train_scaled = pipe.transform(X_train_all)
    X_test_scaled = pipe.transform(X_test)

    train_means = {s: float(healthy_train[s].mean()) for s in active_sensors}
    train_stds = {s: float(healthy_train[s].std(ddof=0)) for s in active_sensors}

    mlflow.set_experiment(cfg["anomaly"]["experiment_name"])

    models = {
        "isolation_forest": IsolationForest(
            n_estimators=150, contamination=contamination, random_state=seed, n_jobs=2
        ),
        "local_outlier_factor": LocalOutlierFactor(
            n_neighbors=25, contamination=contamination, novelty=True, n_jobs=2
        ),
    }

    results: dict[str, Any] = {}
    best_name = "isolation_forest"
    best_auc = -1.0
    best_bundle = None
    best_meta = None

    for name, mdl in models.items():
        print(f"Training anomaly detector: {name}...")
        mdl.fit(X_healthy_scaled)

        # Negate decision_function so higher = more anomalous
        inv_healthy = -mdl.decision_function(X_healthy_scaled)
        s_min = float(np.percentile(inv_healthy, 1.0))
        s_max = float(np.percentile(inv_healthy, 99.5))
        denom = max(s_max - s_min, 1e-6)

        norm_healthy = np.clip((inv_healthy - s_min) / denom, 0.0, 1.0)
        threshold = float(np.quantile(norm_healthy, q_thresh))

        inv_train = -mdl.decision_function(X_train_scaled)
        norm_train = np.clip((inv_train - s_min) / denom, 0.0, 1.0)
        train_auc = float(roc_auc_score(y_train_near_fail, norm_train))

        inv_test = -mdl.decision_function(X_test_scaled)
        norm_test = np.clip((inv_test - s_min) / denom, 0.0, 1.0)
        test_auc = float(roc_auc_score(y_test_near_fail, norm_test))
        test_anom_rate = float((norm_test >= threshold).mean())
        test_near_fail_recall = float((norm_test[y_test_near_fail == 1] >= threshold).mean())

        results[name] = {
            "threshold": round(threshold, 4),
            "train_near_failure_roc_auc": round(train_auc, 4),
            "test_near_failure_roc_auc": round(test_auc, 4),
            "test_overall_anomaly_rate": round(test_anom_rate, 4),
            "test_near_failure_detection_rate": round(test_near_fail_recall, 4),
        }
        print(
            f"  {name:22s} | th={threshold:.4f} | test_AUC(vs near-fail)={test_auc:.4f} | "
            f"near-fail flag rate={test_near_fail_recall:.4f}"
        )

        with mlflow.start_run(run_name=f"ANOMALY_{name}") as run:
            mlflow.log_params({
                "model_name": name,
                "contamination": contamination,
                "threshold_quantile": q_thresh,
                "data_version": data_version,
                "n_sensors": len(active_sensors),
            })
            mlflow.log_metrics({
                "threshold": threshold,
                "train_near_failure_roc_auc": train_auc,
                "test_near_failure_roc_auc": test_auc,
                "test_near_failure_detection_rate": test_near_fail_recall,
            })
            if train_auc > best_auc:
                best_auc = train_auc
                best_name = name
                best_bundle = {
                    "preprocessing_pipeline": pipe,
                    "model": mdl,
                    "active_sensors": active_sensors,
                    "score_min": s_min,
                    "score_max": s_max,
                    "train_means": train_means,
                    "train_stds": train_stds,
                }
                best_meta = {
                    "model_name": name,
                    "model_version": "v1",
                    "mlflow_run_id": run.info.run_id,
                    "dataset_id": "FD001",
                    "data_version": data_version,
                    "threshold": round(threshold, 4),
                    "contamination": contamination,
                    "active_sensors": active_sensors,
                    "metrics": results[name],
                }

    if best_bundle is not None and best_meta is not None:
        joblib.dump(best_bundle, MODEL_DIR / "anomaly_bundle.joblib")
        (MODEL_DIR / "anomaly_metadata.json").write_text(json.dumps(best_meta, indent=2), encoding="utf-8")

    out = {
        "data_version": data_version,
        "champion_name": best_name,
        "models": results,
    }
    (REPORT_DIR / "anomaly_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> None:
    cfg = load_config()
    raw_dir = ROOT / cfg["data"]["raw_dir"]
    tracking_uri = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)

    data_version = compute_data_version(raw_dir, "FD001")
    train_df, test_df, _ = load_cmapss_fd001(
        raw_dir, "FD001", failure_horizon=int(cfg["data"]["failure_horizon_cycles"])
    )
    const_cols = find_constant_sensors(
        train_df, OP_SETTING_COLS + SENSOR_COLS, min_std=float(cfg["data"]["min_sensor_std"])
    )
    active_sensors = [c for c in SENSOR_COLS if c not in const_cols]

    train_rul_models(train_df, test_df, active_sensors, cfg, data_version)
    train_anomaly_models(train_df, test_df, active_sensors, cfg, data_version)
    print("\nSaved RUL and Anomaly Detection bundles & reports successfully.")


if __name__ == "__main__":
    main()
