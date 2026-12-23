"""Phase 2: Causal feature-group ablation using 5-fold GroupKFold by unit_id."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.data import (
    OP_SETTING_COLS,
    SENSOR_COLS,
    find_constant_sensors,
    get_unit_group_folds,
    load_cmapss_fd001,
)
from src.features import build_causal_features, build_preprocessing_pipeline
from src.training import compute_binary_metrics


def main() -> None:
    cfg = load_config()
    raw_dir = ROOT / cfg["data"]["raw_dir"]
    train_df, _, _ = load_cmapss_fd001(raw_dir, "FD001", failure_horizon=cfg["data"]["failure_horizon_cycles"])
    const_cols = find_constant_sensors(train_df, OP_SETTING_COLS + SENSOR_COLS, min_std=cfg["data"]["min_sensor_std"])
    active_sensors = [c for c in SENSOR_COLS if c not in const_cols]

    # Build full feature frame once (strictly causal per unit_id), then slice by group
    t0 = time.perf_counter()
    full_feats = build_causal_features(
        train_df,
        sensor_cols=active_sensors,
        rolling_windows=cfg["features"]["rolling_windows"],
        ema_spans=cfg["features"]["ema_spans"],
        fft_window=cfg["features"]["fft_window"],
        groups=("raw", "rolling", "roc", "ema", "trend", "fft"),
        include_cycle=True,
    )
    print(f"Built {full_feats.shape[1]} causal features in {time.perf_counter() - t0:.2f}s")

    def cols_for(groups: tuple[str, ...]) -> list[str]:
        cols = ["cycle_norm"]
        for c in full_feats.columns:
            if c == "cycle_norm":
                continue
            if "raw" in groups and c in active_sensors:
                cols.append(c)
            elif "rolling" in groups and "_roll" in c:
                cols.append(c)
            elif "roc" in groups and (c.endswith("_diff1") or c.endswith("_roc5")):
                cols.append(c)
            elif "ema" in groups and "_ema" in c:
                cols.append(c)
            elif "trend" in groups and (c.endswith("_baseline_delta") or "_slope" in c):
                cols.append(c)
            elif "fft" in groups and "_fft_" in c:
                cols.append(c)
        return cols

    configs = [
        ("raw_only", ("raw",)),
        ("raw+rolling", ("raw", "rolling")),
        ("raw+rolling+roc", ("raw", "rolling", "roc")),
        ("raw+rolling+roc+ema", ("raw", "rolling", "roc", "ema")),
        ("raw+rolling+roc+ema+trend", ("raw", "rolling", "roc", "ema", "trend")),
        ("all_groups_incl_fft", ("raw", "rolling", "roc", "ema", "trend", "fft")),
    ]

    y = train_df["label"].to_numpy()
    folds = list(get_unit_group_folds(train_df, n_splits=5))
    results = []

    for name, grps in configs:
        cols = cols_for(grps)
        X = full_feats[cols].to_numpy(dtype=np.float64)
        oof = np.zeros(len(train_df), dtype=np.float64)
        for tr_idx, va_idx in folds:
            pipe = build_preprocessing_pipeline()
            X_tr = pipe.fit_transform(X[tr_idx])
            X_va = pipe.transform(X[va_idx])
            clf = LogisticRegression(max_iter=500, class_weight="balanced", random_state=42)
            clf.fit(X_tr, y[tr_idx])
            oof[va_idx] = clf.predict_proba(X_va)[:, 1]
        m = compute_binary_metrics(y, oof, threshold=0.5, fn_cost=10.0, fp_cost=1.0)
        row = {
            "config": name,
            "groups": list(grps),
            "n_features": len(cols),
            "cv_roc_auc": round(m["roc_auc"], 4),
            "cv_pr_auc": round(m["pr_auc"], 4),
            "cv_f1": round(m["f1"], 4),
            "cv_recall": round(m["recall"], 4),
            "cv_precision": round(m["precision"], 4),
            "cv_total_cost": round(m["total_cost"], 1),
        }
        results.append(row)
        print(f"{name:28s} | feats={len(cols):3d} | ROC={row['cv_roc_auc']:.4f} | PR={row['cv_pr_auc']:.4f} | F1={row['cv_f1']:.4f} | Rec={row['cv_recall']:.4f} | Cost={row['cv_total_cost']:.0f}")

    out_path = ROOT / "reports" / "feature_ablation.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
