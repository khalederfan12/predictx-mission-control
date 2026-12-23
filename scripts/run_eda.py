"""Phase 1 EDA runner: generates real statistics and figures from NASA C-MAPSS FD001."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import (
    OP_SETTING_COLS,
    SENSOR_COLS,
    compute_data_version,
    find_constant_sensors,
    load_cmapss_fd001,
    split_units_train_val,
)

FIG_DIR = ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR = ROOT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    sns.set_theme(style="whitegrid", palette="deep")
    raw_dir = ROOT / "data" / "raw"
    data_version = compute_data_version(raw_dir, "FD001")
    train_df, test_df, rul_df = load_cmapss_fd001(raw_dir, "FD001", failure_horizon=30)

    const_cols = find_constant_sensors(train_df, OP_SETTING_COLS + SENSOR_COLS, min_std=1e-6)
    active_sensors = [c for c in SENSOR_COLS if c not in const_cols]

    train_lifetimes = train_df.groupby("unit_id")["cycle"].max()
    test_lengths = test_df.groupby("unit_id")["cycle"].max()

    # Outlier check (IQR rule on active sensors, train only)
    outlier_pct = {}
    for c in active_sensors:
        q1, q3 = train_df[c].quantile(0.25), train_df[c].quantile(0.75)
        iqr = q3 - q1
        if iqr > 0:
            mask = (train_df[c] < q1 - 1.5 * iqr) | (train_df[c] > q3 + 1.5 * iqr)
            outlier_pct[c] = round(float(mask.mean() * 100), 2)

    # PCA strictly on a train split (never touching test)
    tr_idx, _ = split_units_train_val(train_df, val_size=0.2, random_state=42)
    X_tr = StandardScaler().fit_transform(train_df.iloc[tr_idx][active_sensors])
    pca = PCA(random_state=42).fit(X_tr)
    cum_var = np.cumsum(pca.explained_variance_ratio_)
    n_90 = int(np.searchsorted(cum_var, 0.90) + 1)
    n_95 = int(np.searchsorted(cum_var, 0.95) + 1)

    summary = {
        "data_version_sha256_16": data_version,
        "train_rows": int(len(train_df)),
        "train_units": int(train_df["unit_id"].nunique()),
        "test_rows": int(len(test_df)),
        "test_units": int(test_df["unit_id"].nunique()),
        "missing_values_train": int(train_df.isna().sum().sum()),
        "missing_values_test": int(test_df.isna().sum().sum()),
        "duplicate_rows_train": int(train_df.duplicated().sum()),
        "lifetime_min": int(train_lifetimes.min()),
        "lifetime_median": float(train_lifetimes.median()),
        "lifetime_mean": round(float(train_lifetimes.mean()), 2),
        "lifetime_max": int(train_lifetimes.max()),
        "test_len_min": int(test_lengths.min()),
        "test_len_max": int(test_lengths.max()),
        "test_rul_end_min": int(rul_df["rul_at_end"].min()),
        "test_rul_end_max": int(rul_df["rul_at_end"].max()),
        "positive_label_rate_train": round(float(train_df["label"].mean()), 4),
        "positive_label_count_train": int(train_df["label"].sum()),
        "negative_label_count_train": int((train_df["label"] == 0).sum()),
        "constant_or_near_constant_cols": const_cols,
        "active_sensors": active_sensors,
        "n_active_sensors": len(active_sensors),
        "outlier_pct_iqr_top5": dict(sorted(outlier_pct.items(), key=lambda x: x[1], reverse=True)[:5]),
        "pca_pc1_var": round(float(pca.explained_variance_ratio_[0]), 4),
        "pca_pc2_var": round(float(pca.explained_variance_ratio_[1]), 4),
        "pca_components_for_90pct": n_90,
        "pca_components_for_95pct": n_95,
    }
    (REPORT_DIR / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 1. Lifetime & class balance plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].hist(train_lifetimes, bins=20, color="#1f77b4", edgecolor="white", alpha=0.9)
    axes[0].axvline(train_lifetimes.mean(), color="#d62728", linestyle="--", label=f"Mean = {train_lifetimes.mean():.1f}")
    axes[0].set_title("FD001 Training Engine Lifetimes (Cycles to Failure)")
    axes[0].set_xlabel("Max Cycle")
    axes[0].set_ylabel("Number of Engines")
    axes[0].legend()

    counts = train_df["label"].value_counts().sort_index()
    bars = axes[1].bar(
        ["Healthy (RUL > 30)", "Near Failure (RUL <= 30)"],
        [counts[0], counts[1]],
        color=["#2ca02c", "#d62728"],
    )
    for b, v in zip(bars, [counts[0], counts[1]]):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 250, f"{v:,} ({v/len(train_df)*100:.1f}%)", ha="center")
    axes[1].set_title("Binary Target Imbalance (N = 30 cycles)")
    axes[1].set_ylabel("Cycle Rows")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eda_lifetime_and_balance.png", dpi=150)
    plt.close(fig)

    # 2. Correlation heatmap of active sensors + RUL (train only)
    corr = train_df[active_sensors + ["rul"]].corr()
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(corr, cmap="coolwarm", center=0, annot=False, square=True, linewidths=0.4, ax=ax)
    ax.set_title("Correlation Heatmap — Active Sensors & RUL (FD001 Train)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eda_correlation_heatmap.png", dpi=150)
    plt.close(fig)

    # 3. Sensor degradation trends (top 6 most correlated with RUL)
    top6 = corr["rul"].drop("rul").abs().sort_values(ascending=False).head(6).index.tolist()
    sample_units = [1, 10, 25, 50, 75]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    for ax, col in zip(axes.flat, top6):
        for uid in sample_units:
            g = train_df[train_df["unit_id"] == uid]
            ax.plot(g["rul"], g[col], alpha=0.8, linewidth=1.2, label=f"Unit {uid}")
        ax.invert_xaxis()
        ax.set_title(f"{col} vs RUL (corr={corr.loc[col, 'rul']:.2f})")
        ax.set_xlabel("Remaining Useful Life (cycles)")
        ax.set_ylabel(col)
    axes[0, 0].legend(fontsize=7, ncol=2)
    fig.suptitle("Degradation Trends Across 5 Sample Training Engines (Top 6 Sensors)", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eda_degradation_trends.png", dpi=150)
    plt.close(fig)

    # 4. Active sensor distributions
    fig, axes = plt.subplots(3, 5, figsize=(16, 8))
    for ax, col in zip(axes.flat, active_sensors):
        ax.hist(train_df[col], bins=30, color="#4c72b0", edgecolor="none", alpha=0.85)
        ax.set_title(col, fontsize=9)
        ax.tick_params(labelsize=7)
    for ax in axes.flat[len(active_sensors):]:
        ax.axis("off")
    fig.suptitle("Distributions of Active Sensors (FD001 Train)", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eda_sensor_distributions.png", dpi=150)
    plt.close(fig)

    # 5. PCA scree + 2D projection colored by failure label
    X_pca_2d = pca.transform(X_tr)[:, :2]
    y_tr = train_df.iloc[tr_idx]["label"].to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].plot(range(1, len(cum_var) + 1), cum_var * 100, marker="o", markersize=4)
    axes[0].axhline(90, color="#d62728", linestyle="--", label=f"90% ({n_90} PCs)")
    axes[0].axhline(95, color="#2ca02c", linestyle="--", label=f"95% ({n_95} PCs)")
    axes[0].set_title("PCA Cumulative Explained Variance (Train Split Only)")
    axes[0].set_xlabel("Number of Components")
    axes[0].set_ylabel("Cumulative Variance (%)")
    axes[0].legend()

    sample_idx = np.random.default_rng(42).choice(len(X_pca_2d), size=min(4000, len(X_pca_2d)), replace=False)
    sc = axes[1].scatter(
        X_pca_2d[sample_idx, 0],
        X_pca_2d[sample_idx, 1],
        c=y_tr[sample_idx],
        cmap="coolwarm",
        alpha=0.45,
        s=10,
    )
    axes[1].set_title("PCA 2D Projection (Healthy=0 vs Near Failure=1)")
    axes[1].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    axes[1].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    plt.colorbar(sc, ax=axes[1], label="Label")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eda_pca.png", dpi=150)
    plt.close(fig)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
