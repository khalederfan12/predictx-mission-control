"""Unit & integration tests for predictive-maintenance-mlops."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data import SENSOR_COLS, add_binary_failure_label, get_unit_group_folds
from src.features import build_causal_features, build_preprocessing_pipeline
from src.monitoring import compute_drift_report, compute_psi
from src.training import compute_binary_metrics, expected_cost, find_optimal_threshold


def _synthetic_engine_df(n_units: int = 6, cycles_per_unit: int = 35) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows = []
    for uid in range(1, n_units + 1):
        for c in range(1, cycles_per_unit + 1):
            row = {
                "unit_id": uid,
                "cycle": c,
                "op_setting_1": 0.0,
                "op_setting_2": 0.0,
                "op_setting_3": 100.0,
                "rul": cycles_per_unit - c,
            }
            for s in SENSOR_COLS:
                row[s] = float(100.0 + 0.1 * c + rng.normal(0, 0.5))
            rows.append(row)
    return add_binary_failure_label(pd.DataFrame(rows), failure_horizon=30)


def test_group_kfold_has_no_unit_leakage() -> None:
    df = _synthetic_engine_df(n_units=10, cycles_per_unit=20)
    for tr_idx, va_idx in get_unit_group_folds(df, n_splits=5):
        tr_units = set(df.iloc[tr_idx]["unit_id"])
        va_units = set(df.iloc[va_idx]["unit_id"])
        assert tr_units.isdisjoint(va_units), "Engine unit leaked across train and validation folds!"


def test_causal_features_do_not_use_future_rows() -> None:
    df = _synthetic_engine_df(n_units=2, cycles_per_unit=30)
    sensors = ["s2", "s3", "s4"]
    f_orig = build_causal_features(df, sensor_cols=sensors, rolling_windows=(5, 10), ema_spans=(5,), fft_window=10)

    df_mut = df.copy()
    mask_future = (df_mut["unit_id"] == 1) & (df_mut["cycle"] > 15)
    df_mut.loc[mask_future, sensors] = df_mut.loc[mask_future, sensors] + 9999.0
    f_mut = build_causal_features(df_mut, sensor_cols=sensors, rolling_windows=(5, 10), ema_spans=(5,), fft_window=10)

    past_mask = (df["unit_id"] == 1) & (df["cycle"] <= 15)
    pd.testing.assert_frame_equal(f_orig.loc[past_mask], f_mut.loc[past_mask])


def test_preprocessing_pipeline_handles_nans() -> None:
    X_tr = np.array([[1.0, 2.0], [3.0, np.nan], [5.0, 6.0]])
    X_va = np.array([[np.nan, 4.0]])
    pipe = build_preprocessing_pipeline()
    pipe.fit(X_tr)
    transformed = pipe.transform(X_va)
    assert np.isfinite(transformed).all()


def test_expected_cost_and_threshold_optimization() -> None:
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_prob = np.array([0.05, 0.10, 0.25, 0.45, 0.40, 0.70, 0.85, 0.95])
    assert expected_cost(y_true, np.array([0, 0, 0, 0, 0, 1, 1, 1]), fn_cost=10, fp_cost=1) == 10.0
    th, m = find_optimal_threshold(y_true, y_prob, fn_cost=10.0, fp_cost=1.0, min_recall=0.90)
    assert 0.05 <= th <= 0.95
    assert m["recall"] >= 0.90
    full_m = compute_binary_metrics(y_true, y_prob, threshold=th)
    assert "pr_auc" in full_m and "roc_auc" in full_m


def test_psi_detects_distribution_shift() -> None:
    rng = np.random.default_rng(7)
    ref = rng.normal(0.0, 1.0, size=1000)
    same = rng.normal(0.0, 1.0, size=1000)
    shifted = rng.normal(2.0, 1.0, size=1000)
    assert compute_psi(ref, same) < 0.10
    assert compute_psi(ref, shifted) >= 0.20


def test_drift_report_structure() -> None:
    rng = np.random.default_rng(1)
    ref_df = pd.DataFrame({"s2": rng.normal(0, 1, 500), "s3": rng.normal(0, 1, 500)})
    cur_df = pd.DataFrame({"s2": rng.normal(3, 1, 500), "s3": rng.normal(3, 1, 500)})
    rep = compute_drift_report(ref_df, cur_df, sensor_cols=["s2", "s3"])
    assert rep["retraining_recommended"] is True
    assert set(rep["drifted_features"]) == {"s2", "s3"}
