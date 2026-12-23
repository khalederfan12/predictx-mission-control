"""Automated retraining script with drift check, champion-vs-challenger gate, and rollback.

Usage:
  python scripts/retrain.py --check-drift-only
  python scripts/retrain.py --force
  python scripts/retrain.py --rollback
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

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
from src.monitoring import compute_drift_report
from src.training import compute_binary_metrics, find_optimal_threshold

MODEL_DIR = ROOT / "models"
BACKUP_DIR = MODEL_DIR / "backups"
BACKUP_DIR.mkdir(parents=True, exist_ok=True)


def rollback_champion() -> int:
    bundle_bak = BACKUP_DIR / "champion_bundle.prev.joblib"
    meta_bak = BACKUP_DIR / "champion_metadata.prev.json"
    if not bundle_bak.exists() or not meta_bak.exists():
        print("No previous champion backup found to rollback.")
        return 1
    shutil.copy2(bundle_bak, MODEL_DIR / "champion_bundle.joblib")
    shutil.copy2(meta_bak, MODEL_DIR / "champion_metadata.json")
    print("Rollback complete: restored previous champion model and metadata.")
    return 0


def run_retrain(force: bool = False, check_drift_only: bool = False, current_csv: Path | None = None) -> int:
    cfg = load_config()
    raw_dir = ROOT / cfg["data"]["raw_dir"]
    meta_path = MODEL_DIR / "champion_metadata.json"
    bundle_path = MODEL_DIR / "champion_bundle.joblib"

    if not meta_path.exists() or not bundle_path.exists():
        print("No existing champion found. Run scripts/train_and_evaluate.py first.")
        return 1

    champion_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    ref_path = MODEL_DIR / "reference_sensors.csv"
    active_sensors = list(champion_meta["active_sensors"])

    drift_triggered = False
    if ref_path.exists():
        ref_df = pd.read_csv(ref_path)
        if current_csv is not None and current_csv.exists():
            cur_df = pd.read_csv(current_csv)
        else:
            _, test_df, _ = load_cmapss_fd001(raw_dir, "FD001", failure_horizon=cfg["data"]["failure_horizon_cycles"])
            cur_df = test_df[active_sensors]
        drift = compute_drift_report(
            reference_df=ref_df,
            current_df=cur_df,
            sensor_cols=active_sensors,
            psi_warning=cfg["monitoring"]["psi_warning_threshold"],
            psi_drift=cfg["monitoring"]["psi_drift_threshold"],
            ks_alpha=cfg["monitoring"]["ks_alpha"],
        )
        print(
            f"Drift check: {len(drift['drifted_features'])}/{drift['n_features_checked']} "
            f"features drifted ({drift['drifted_features']}) | retraining_recommended={drift['retraining_recommended']}"
        )
        drift_triggered = bool(drift["retraining_recommended"])
    else:
        print("Reference sensor file not found; skipping drift comparison.")

    if check_drift_only:
        return 0

    if not force and not drift_triggered:
        print("No drift detected and --force not set. Skipping retraining.")
        return 0

    print("\nTraining challenger model on latest data using 5-fold GroupKFold...")
    seed = int(cfg["project"]["random_seed"])
    horizon = int(cfg["data"]["failure_horizon_cycles"])
    fn_cost = float(cfg["cost_matrix"]["false_negative_cost"])
    fp_cost = float(cfg["cost_matrix"]["false_positive_cost"])

    train_df, _, _ = load_cmapss_fd001(raw_dir, "FD001", failure_horizon=horizon)
    data_version = compute_data_version(raw_dir, "FD001")
    feature_groups = tuple(champion_meta["feature_groups"])
    X_df = build_causal_features(
        train_df, sensor_cols=active_sensors,
        rolling_windows=cfg["features"]["rolling_windows"],
        ema_spans=cfg["features"]["ema_spans"],
        fft_window=cfg["features"]["fft_window"],
        groups=feature_groups,
        include_cycle=True,
    )
    feature_cols = list(X_df.columns)
    X_all = X_df.to_numpy(dtype=np.float64)
    y_all = train_df["label"].to_numpy(dtype=int)
    pos_weight = float((y_all == 0).sum() / max((y_all == 1).sum(), 1))
    folds = list(get_unit_group_folds(train_df, n_splits=5))

    oof = np.zeros(len(y_all), dtype=np.float64)
    for tr_idx, va_idx in folds:
        pipe = build_preprocessing_pipeline()
        X_tr = pipe.fit_transform(X_all[tr_idx])
        X_va = pipe.transform(X_all[va_idx])
        clf = XGBClassifier(
            n_estimators=260, max_depth=4, learning_rate=0.04,
            subsample=0.85, colsample_bytree=0.75, reg_lambda=2.0,
            scale_pos_weight=pos_weight, eval_metric="logloss",
            random_state=seed + 1, n_jobs=4,
        )
        clf.fit(X_tr, y_all[tr_idx])
        oof[va_idx] = clf.predict_proba(X_va)[:, 1]

    th, chal_metrics = find_optimal_threshold(y_all, oof, fn_cost=fn_cost, fp_cost=fp_cost, min_recall=0.90)
    champ_cost = float(champion_meta["validation_metrics"]["total_cost"])
    chal_cost = float(chal_metrics["total_cost"])

    print(f"Champion CV Cost: {champ_cost:.1f} | Challenger CV Cost: {chal_cost:.1f}")
    if chal_cost < champ_cost:
        print("PROMOTING challenger -> new champion (backing up previous champion for rollback).")
        shutil.copy2(bundle_path, BACKUP_DIR / "champion_bundle.prev.joblib")
        shutil.copy2(meta_path, BACKUP_DIR / "champion_metadata.prev.json")

        final_pipe = build_preprocessing_pipeline()
        X_scaled = final_pipe.fit_transform(X_all)
        final_clf = XGBClassifier(
            n_estimators=260, max_depth=4, learning_rate=0.04,
            subsample=0.85, colsample_bytree=0.75, reg_lambda=2.0,
            scale_pos_weight=pos_weight, eval_metric="logloss",
            random_state=seed + 1, n_jobs=4,
        ).fit(X_scaled, y_all)
        bundle = {
            "preprocessing_pipeline": final_pipe,
            "model": final_clf,
            "active_sensors": active_sensors,
            "feature_cols": feature_cols,
            "feature_groups": list(feature_groups),
            "rolling_windows": cfg["features"]["rolling_windows"],
            "ema_spans": cfg["features"]["ema_spans"],
            "fft_window": cfg["features"]["fft_window"],
        }
        joblib.dump(bundle, bundle_path)
        prev_ver = str(champion_meta.get("model_version", "v1"))
        try:
            next_num = int(prev_ver.lstrip("v")) + 1
            new_ver = f"v{next_num}"
        except ValueError:
            new_ver = f"v_{datetime.now(timezone.utc).strftime('%Y%m%d%H%M')}"
        champion_meta.update({
            "model_name": "xgboost",
            "model_version": new_ver,
            "data_version": data_version,
            "threshold": round(float(th), 4),
            "validation_metrics": chal_metrics,
            "promoted_at": datetime.now(timezone.utc).isoformat(),
        })
        meta_path.write_text(json.dumps(champion_meta, indent=2), encoding="utf-8")

        tracking_uri = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(cfg["mlflow"]["experiment_name"])
        with mlflow.start_run(run_name=f"retrain_promoted_{new_ver}"):
            mlflow.log_params({"model_version": new_ver, "data_version": data_version, "threshold": round(float(th), 4)})
            mlflow.log_metrics({"cv_total_cost": chal_cost, "cv_pr_auc": chal_metrics["pr_auc"], "cv_recall": chal_metrics["recall"]})
    else:
        print("KEEPING current champion (challenger did not beat champion validation cost).")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--check-drift-only", action="store_true")
    parser.add_argument("--rollback", action="store_true")
    parser.add_argument("--current-csv", type=Path, default=None)
    args = parser.parse_args()
    if args.rollback:
        return rollback_champion()
    return run_retrain(force=args.force, check_drift_only=args.check_drift_only, current_csv=args.current_csv)


if __name__ == "__main__":
    raise SystemExit(main())
