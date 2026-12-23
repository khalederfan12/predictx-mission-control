"""NASA C-MAPSS data loader, labeling, data-version hashing, and leakage-free splitting."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

ID_COLS = ["unit_id", "cycle"]
OP_SETTING_COLS = ["op_setting_1", "op_setting_2", "op_setting_3"]
SENSOR_COLS = [f"s{i}" for i in range(1, 22)]
RAW_COLUMNS = ID_COLS + OP_SETTING_COLS + SENSOR_COLS

# Official NASA C-MAPSS channel definitions (Saxena et al., 2008).
# NOTE: C-MAPSS contains NO vibration or humidity channels.
SENSOR_DESCRIPTIONS: dict[str, tuple[str, str]] = {
    "s1": ("T2 - Total temperature at fan inlet", "°R"),
    "s2": ("T24 - Total temperature at LPC outlet", "°R"),
    "s3": ("T30 - Total temperature at HPC outlet", "°R"),
    "s4": ("T50 - Total temperature at LPT outlet", "°R"),
    "s5": ("P2 - Pressure at fan inlet", "psia"),
    "s6": ("P15 - Total pressure in bypass-duct", "psia"),
    "s7": ("P30 - Total pressure at HPC outlet", "psia"),
    "s8": ("Nf - Physical fan speed", "rpm"),
    "s9": ("Nc - Physical core speed", "rpm"),
    "s10": ("epr - Engine pressure ratio (P50/P2)", "dimensionless"),
    "s11": ("Ps30 - Static pressure at HPC outlet", "psia"),
    "s12": ("phi - Ratio of fuel flow to Ps30", "pps/psi"),
    "s13": ("NRf - Corrected fan speed", "rpm"),
    "s14": ("NRc - Corrected core speed", "rpm"),
    "s15": ("BPR - Bypass ratio", "dimensionless"),
    "s16": ("farB - Burner fuel-air ratio", "dimensionless"),
    "s17": ("htBleed - Bleed enthalpy", "dimensionless"),
    "s18": ("Nf_dmd - Demanded fan speed", "rpm"),
    "s19": ("PCNfR_dmd - Demanded corrected fan speed", "rpm"),
    "s20": ("W31 - HPT coolant bleed", "lbm/s"),
    "s21": ("W32 - LPT coolant bleed", "lbm/s"),
}


def compute_data_version(raw_dir: str | Path, dataset_id: str = "FD001") -> str:
    """Return a deterministic short SHA-256 fingerprint of the raw dataset files."""
    raw_path = Path(raw_dir)
    h = hashlib.sha256()
    for fname in (f"train_{dataset_id}.txt", f"test_{dataset_id}.txt", f"RUL_{dataset_id}.txt"):
        fpath = raw_path / fname
        h.update(fname.encode("utf-8"))
        with fpath.open("rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
    return h.hexdigest()[:16]


def _read_cmapss_table(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", header=None, names=RAW_COLUMNS)
    df["unit_id"] = df["unit_id"].astype(int)
    df["cycle"] = df["cycle"].astype(int)
    df = df.sort_values(["unit_id", "cycle"]).reset_index(drop=True)
    return df


def load_cmapss_fd001(
    raw_dir: str | Path,
    dataset_id: str = "FD001",
    failure_horizon: int = 30,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train, test, and RUL ground truth for a C-MAPSS subset.

    For training units, each engine runs until failure, so:
        rul = max_cycle(unit_id) - cycle

    For test units, each trajectory is truncated before failure, and RUL_*.txt
    gives the remaining cycles after the last observed cycle of that unit:
        rul = (max_cycle(unit_id) - cycle) + rul_at_last_cycle

    The binary target is:
        label = 1 if rul <= failure_horizon else 0
    """
    raw_path = Path(raw_dir)
    train_path = raw_path / f"train_{dataset_id}.txt"
    test_path = raw_path / f"test_{dataset_id}.txt"
    rul_path = raw_path / f"RUL_{dataset_id}.txt"

    for p in (train_path, test_path, rul_path):
        if not p.exists():
            raise FileNotFoundError(
                f"Missing {p}. Run: python scripts/download_data.py --subsets {dataset_id}"
            )

    train_df = _read_cmapss_table(train_path)
    max_cycles = train_df.groupby("unit_id")["cycle"].transform("max")
    train_df["rul"] = max_cycles - train_df["cycle"]
    train_df = add_binary_failure_label(train_df, failure_horizon=failure_horizon)

    test_df = _read_cmapss_table(test_path)
    rul_df = pd.read_csv(rul_path, sep=r"\s+", header=None, names=["rul_at_end"])
    rul_df["unit_id"] = np.arange(1, len(rul_df) + 1, dtype=int)
    rul_df = rul_df[["unit_id", "rul_at_end"]]

    test_max = test_df.groupby("unit_id")["cycle"].transform("max")
    test_df = test_df.merge(rul_df, on="unit_id", how="left")
    test_df["rul"] = (test_max - test_df["cycle"]) + test_df["rul_at_end"]
    test_df = test_df.drop(columns=["rul_at_end"])
    test_df = add_binary_failure_label(test_df, failure_horizon=failure_horizon)

    return train_df, test_df, rul_df


def add_binary_failure_label(df: pd.DataFrame, failure_horizon: int = 30) -> pd.DataFrame:
    out = df.copy()
    out["label"] = (out["rul"] <= failure_horizon).astype(int)
    return out


def find_constant_sensors(
    train_df: pd.DataFrame,
    candidate_cols: list[str] | None = None,
    min_std: float = 1e-6,
) -> list[str]:
    """Identify constant or near-constant columns strictly on training data."""
    cols = candidate_cols if candidate_cols is not None else (OP_SETTING_COLS + SENSOR_COLS)
    stds = train_df[cols].std(ddof=0)
    return [c for c in cols if float(stds[c]) <= min_std]


def split_units_train_val(
    df: pd.DataFrame,
    val_size: float = 0.2,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Single leakage-free split grouped by engine unit_id.

    Returns (train_row_indices, val_row_indices).
    """
    gss = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=random_state)
    train_idx, val_idx = next(gss.split(df, df["label"], groups=df["unit_id"]))
    return train_idx, val_idx


def get_unit_group_folds(
    df: pd.DataFrame,
    n_splits: int = 5,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield (train_idx, val_idx) grouped strictly by engine unit_id.

    Every cycle belonging to a given engine stays in the same fold.
    Combined with strictly causal feature engineering (using only t' <= t),
    this prevents both cross-unit identity leakage and future-time leakage.
    """
    gkf = GroupKFold(n_splits=n_splits)
    yield from gkf.split(df, df["label"], groups=df["unit_id"])
