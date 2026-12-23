"""Causal time-series feature engineering & preprocessing pipeline for C-MAPSS.

EVERY transformation here is strictly causal: for engine unit u at cycle t,
features depend ONLY on observations from unit u at cycles t' <= t.
No future rows, no cross-unit statistics, and no target leakage.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_GROUPS = ("raw", "rolling", "roc", "ema", "trend", "fft")


def _causal_linear_slope(values: np.ndarray) -> float:
    """Least-squares slope over a 1D causal window."""
    n = len(values)
    if n < 2:
        return 0.0
    x = np.arange(n, dtype=np.float64)
    x_mean = (n - 1) / 2.0
    dx = x - x_mean
    denom = np.dot(dx, dx)
    if denom == 0.0:
        return 0.0
    y = values.astype(np.float64)
    return float(np.dot(dx, y - y.mean()) / denom)


def _causal_fft_stats(values: np.ndarray) -> tuple[float, float]:
    """Return (spectral_energy, dominant_freq_mag) of detrended causal window."""
    n = len(values)
    if n < 4:
        return 0.0, 0.0
    centered = values.astype(np.float64) - float(np.mean(values))
    spectrum = np.abs(np.fft.rfft(centered))
    if len(spectrum) <= 1:
        return 0.0, 0.0
    ac = spectrum[1:]
    energy = float(np.sum(ac ** 2) / n)
    dom_mag = float(np.max(ac))
    return energy, dom_mag


def _unit_causal_features(
    g: pd.DataFrame,
    sensor_cols: list[str],
    rolling_windows: Iterable[int],
    ema_spans: Iterable[int],
    fft_window: int,
    groups: set[str],
    include_cycle: bool = True,
) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    idx = g.index

    if include_cycle:
        parts.append(pd.DataFrame({"cycle_norm": g["cycle"].astype(np.float64)}, index=idx))

    if "raw" in groups:
        parts.append(g[sensor_cols].astype(np.float64))

    if "rolling" in groups:
        roll_dict: dict[str, np.ndarray] = {}
        for w in rolling_windows:
            rolled = g[sensor_cols].rolling(window=w, min_periods=1)
            rmean = rolled.mean()
            rstd = rolled.std(ddof=0).fillna(0.0)
            rmin = rolled.min()
            rmax = rolled.max()
            for col in sensor_cols:
                roll_dict[f"{col}_roll{w}_mean"] = rmean[col].to_numpy(dtype=np.float64)
                roll_dict[f"{col}_roll{w}_std"] = rstd[col].to_numpy(dtype=np.float64)
                roll_dict[f"{col}_roll{w}_min"] = rmin[col].to_numpy(dtype=np.float64)
                roll_dict[f"{col}_roll{w}_max"] = rmax[col].to_numpy(dtype=np.float64)
        parts.append(pd.DataFrame(roll_dict, index=idx))

    if "roc" in groups:
        roc_dict: dict[str, np.ndarray] = {}
        diff1 = g[sensor_cols].diff(1).fillna(0.0)
        diff5 = g[sensor_cols].diff(5).fillna(0.0) / 5.0
        for col in sensor_cols:
            roc_dict[f"{col}_diff1"] = diff1[col].to_numpy(dtype=np.float64)
            roc_dict[f"{col}_roc5"] = diff5[col].to_numpy(dtype=np.float64)
        parts.append(pd.DataFrame(roc_dict, index=idx))

    if "ema" in groups:
        ema_dict: dict[str, np.ndarray] = {}
        for span in ema_spans:
            ema = g[sensor_cols].ewm(span=span, adjust=False).mean()
            for col in sensor_cols:
                ema_dict[f"{col}_ema{span}"] = ema[col].to_numpy(dtype=np.float64)
        parts.append(pd.DataFrame(ema_dict, index=idx))

    if "trend" in groups:
        trend_dict: dict[str, np.ndarray] = {}
        w_trend = max(rolling_windows) if rolling_windows else 20
        for col in sensor_cols:
            arr = g[col].to_numpy(dtype=np.float64)
            n = len(arr)
            slopes = np.zeros(n, dtype=np.float64)
            cumsum = np.cumsum(arr)
            cum_mean = cumsum / np.arange(1, n + 1, dtype=np.float64)
            # Deviation from engine's own expanding baseline (strictly causal)
            trend_dict[f"{col}_baseline_delta"] = arr - cum_mean
            for i in range(n):
                start = max(0, i - w_trend + 1)
                slopes[i] = _causal_linear_slope(arr[start : i + 1])
            trend_dict[f"{col}_slope{w_trend}"] = slopes
        parts.append(pd.DataFrame(trend_dict, index=idx))

    if "fft" in groups:
        fft_dict: dict[str, np.ndarray] = {}
        for col in sensor_cols:
            arr = g[col].to_numpy(dtype=np.float64)
            n = len(arr)
            energies = np.zeros(n, dtype=np.float64)
            dom_mags = np.zeros(n, dtype=np.float64)
            for i in range(n):
                start = max(0, i - fft_window + 1)
                e, m = _causal_fft_stats(arr[start : i + 1])
                energies[i] = e
                dom_mags[i] = m
            fft_dict[f"{col}_fft_energy"] = energies
            fft_dict[f"{col}_fft_dom"] = dom_mags
        parts.append(pd.DataFrame(fft_dict, index=idx))

    return pd.concat(parts, axis=1)


def build_causal_features(
    df: pd.DataFrame,
    sensor_cols: list[str],
    rolling_windows: Iterable[int] = (5, 10, 20),
    ema_spans: Iterable[int] = (5, 15),
    fft_window: int = 20,
    groups: Iterable[str] = FEATURE_GROUPS,
    include_cycle: bool = True,
) -> pd.DataFrame:
    """Build strictly causal tabular features grouped per engine unit_id.

    Works identically on full training tables and on single-engine inference
    windows passed to the FastAPI service.
    """
    active_groups = set(groups)
    unknown = active_groups - set(FEATURE_GROUPS)
    if unknown:
        raise ValueError(f"Unknown feature groups: {sorted(unknown)}")

    ordered = df.sort_values(["unit_id", "cycle"]).reset_index(drop=True)
    rw = tuple(rolling_windows)
    es = tuple(ema_spans)

    feat_chunks = [
        _unit_causal_features(
            g=g,
            sensor_cols=sensor_cols,
            rolling_windows=rw,
            ema_spans=es,
            fft_window=fft_window,
            groups=active_groups,
            include_cycle=include_cycle,
        )
        for _, g in ordered.groupby("unit_id", sort=False)
    ]
    feats = pd.concat(feat_chunks, axis=0).loc[ordered.index].reset_index(drop=True)
    return feats


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    exclude = {"unit_id", "cycle", "rul", "label"}
    return [c for c in df.columns if c not in exclude]


def build_preprocessing_pipeline() -> Pipeline:
    """Return the exact preprocessing pipeline used in both training and inference.

    Fitted ONLY on training folds; saved and reused unchanged at serving time.
    """
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )


def make_sequence_windows(
    df: pd.DataFrame,
    feature_cols: list[str],
    window_size: int = 30,
    scaler: Pipeline | None = None,
    label_col: str | None = "label",
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray]:
    """Convert engine trajectories into causal fixed-length sequences for LSTM.

    For early cycles (t < window_size), left-pads by repeating the unit's
    first observed row so every cycle has a valid causal window of length
    `window_size` (matching live streaming inference).

    Returns (X_seq, y, unit_ids, cycles) where X_seq has shape
    (n_samples, window_size, n_features).
    """
    ordered = df.sort_values(["unit_id", "cycle"]).reset_index(drop=True)
    raw_x = ordered[feature_cols].to_numpy(dtype=np.float32)
    if scaler is not None:
        raw_x = scaler.transform(raw_x).astype(np.float32)

    X_list: list[np.ndarray] = []
    y_list: list[int] = []
    u_list: list[int] = []
    c_list: list[int] = []

    has_label = label_col is not None and label_col in ordered.columns
    for unit_id, g in ordered.groupby("unit_id", sort=False):
        idx = g.index.to_numpy()
        vals = raw_x[idx]
        cycles = g["cycle"].to_numpy(dtype=np.int64)
        labels = g[label_col].to_numpy(dtype=np.int64) if has_label else None
        n = len(vals)
        for i in range(n):
            start = i - window_size + 1
            if start >= 0:
                seq = vals[start : i + 1]
            else:
                pad_n = -start
                pad = np.repeat(vals[0:1], pad_n, axis=0)
                seq = np.concatenate([pad, vals[: i + 1]], axis=0)
            X_list.append(seq)
            u_list.append(int(unit_id))
            c_list.append(int(cycles[i]))
            if has_label and labels is not None:
                y_list.append(int(labels[i]))

    X_seq = np.stack(X_list, axis=0).astype(np.float32)
    y = np.array(y_list, dtype=np.int64) if has_label else None
    return X_seq, y, np.array(u_list, dtype=np.int64), np.array(c_list, dtype=np.int64)
