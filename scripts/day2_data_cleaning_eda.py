"""Week 1 - Day 2: Data Cleaning, Time Feature Engineering & EDA Script.

Performs read-only loading of ``data/raw/creditcard.csv``, investigates and
removes exact duplicate rows (``keep='first'``), assigns sequential ``txn_id``
identifiers starting at 1, engineers five cyclical/calendar-agnostic time
features, runs exploratory data analysis on transaction amounts and hourly
fraud patterns, saves the cleaned dataset, and writes structured JSON/Markdown
reports plus visualizations.

Outputs:
  - data/processed/creditcard_cleaned.csv
  - reports/day2_data_cleaning_eda.json
  - reports/day2_data_cleaning_eda_report.md
  - reports/screenshots/w1_eda_amount_distribution.png
  - reports/screenshots/w1_eda_fraud_by_hour.png

Usage:
    .venv/bin/python scripts/day2_data_cleaning_eda.py
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "creditcard.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "creditcard_cleaned.csv"
REPORTS_DIR = PROJECT_ROOT / "reports"
SCREENSHOTS_DIR = REPORTS_DIR / "screenshots"

OUT_JSON_PATH = REPORTS_DIR / "day2_data_cleaning_eda.json"
OUT_MD_PATH = REPORTS_DIR / "day2_data_cleaning_eda_report.md"
PLOT_AMOUNT_PATH = SCREENSHOTS_DIR / "w1_eda_amount_distribution.png"
PLOT_HOUR_PATH = SCREENSHOTS_DIR / "w1_eda_fraud_by_hour.png"

ENGINEERED_TIME_COLS = ["Hour_Index", "Hour_of_Day", "Day_Index", "Hour_Sin", "Hour_Cos"]
BYTES_PER_MB = 1024 * 1024


def compute_sha256(file_path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Compute SHA-256 hash of a file in streaming chunks."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def summarize_amount(series: pd.Series) -> dict[str, float | int]:
    """Compute distribution, quantile, skewness, and IQR outlier stats for Amount."""
    q = series.quantile([0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99])
    q25 = float(q.loc[0.25])
    q75 = float(q.loc[0.75])
    iqr = q75 - q25
    upper_fence = q75 + 1.5 * iqr
    lower_fence = max(0.0, q25 - 1.5 * iqr)
    extreme_upper_fence = q75 + 3.0 * iqr

    return {
        "count": int(series.count()),
        "zero_count": int((series == 0).sum()),
        "zero_percentage": round(float((series == 0).mean() * 100.0), 4),
        "min": round(float(series.min()), 4),
        "q10": round(float(q.loc[0.10]), 4),
        "q25": round(q25, 4),
        "median": round(float(q.loc[0.50]), 4),
        "mean": round(float(series.mean()), 4),
        "q75": round(q75, 4),
        "q90": round(float(q.loc[0.90]), 4),
        "q95": round(float(q.loc[0.95]), 4),
        "q99": round(float(q.loc[0.99]), 4),
        "max": round(float(series.max()), 4),
        "std": round(float(series.std(ddof=1)), 4),
        "skewness": round(float(series.skew()), 4),
        "sum": round(float(series.sum()), 2),
        "iqr": round(iqr, 4),
        "iqr_lower_fence_clipped_0": round(lower_fence, 4),
        "iqr_upper_fence": round(upper_fence, 4),
        "iqr_extreme_upper_fence": round(extreme_upper_fence, 4),
        "outlier_count_iqr_1_5": int((series > upper_fence).sum()),
        "outlier_pct_iqr_1_5": round(float((series > upper_fence).mean() * 100.0), 4),
        "extreme_outlier_count_iqr_3_0": int((series > extreme_upper_fence).sum()),
        "extreme_outlier_pct_iqr_3_0": round(float((series > extreme_upper_fence).mean() * 100.0), 4),
        "mean_minus_median": round(float(series.mean() - series.median()), 4),
    }


def compute_amount_bands(df: pd.DataFrame) -> list[dict]:
    """Summarize transaction volume and fraud rate across Amount bands."""
    bands = [
        ("0.00 (Zero)", df["Amount"] == 0),
        ("0.01 - 10.00", (df["Amount"] > 0) & (df["Amount"] <= 10)),
        ("10.01 - 50.00", (df["Amount"] > 10) & (df["Amount"] <= 50)),
        ("50.01 - 100.00", (df["Amount"] > 50) & (df["Amount"] <= 100)),
        ("100.01 - 500.00", (df["Amount"] > 100) & (df["Amount"] <= 500)),
        ("500.01 - 1,000.00", (df["Amount"] > 500) & (df["Amount"] <= 1000)),
        ("> 1,000.00", df["Amount"] > 1000),
    ]
    total_fraud = int((df["Class"] == 1).sum())
    rows: list[dict] = []
    for label, mask in bands:
        sub = df.loc[mask]
        n_total = int(len(sub))
        n_fraud = int((sub["Class"] == 1).sum())
        n_legit = n_total - n_fraud
        rows.append(
            {
                "band": label,
                "total_count": n_total,
                "legitimate_count": n_legit,
                "fraud_count": n_fraud,
                "pct_of_all_transactions": round((n_total / len(df)) * 100.0, 4),
                "pct_of_all_fraud": round((n_fraud / total_fraud) * 100.0, 4) if total_fraud else 0.0,
                "fraud_rate_pct": round((n_fraud / n_total) * 100.0, 4) if n_total else 0.0,
            }
        )
    return rows


def investigate_duplicates(df_raw: pd.DataFrame) -> dict:
    """Analyze exact duplicates overall, by class, and check for label conflicts."""
    dup_drop_mask = df_raw.duplicated(keep="first")
    dup_all_mask = df_raw.duplicated(keep=False)

    feature_cols = [c for c in df_raw.columns if c != "Class"]
    dup_features_df = df_raw.loc[df_raw.duplicated(subset=feature_cols, keep=False)]
    if len(dup_features_df) > 0:
        label_nunique = dup_features_df.groupby(feature_cols, dropna=False)["Class"].nunique()
        conflicting_label_groups = int((label_nunique > 1).sum())
    else:
        conflicting_label_groups = 0

    dup_groups = (
        df_raw.loc[dup_all_mask]
        .groupby(list(df_raw.columns), dropna=False)
        .size()
    )
    max_group_size = int(dup_groups.max()) if len(dup_groups) > 0 else 0

    return {
        "exact_duplicate_rows_to_drop": int(dup_drop_mask.sum()),
        "exact_duplicate_pct_of_raw": round(float(dup_drop_mask.mean() * 100.0), 4),
        "duplicate_legitimate_rows_to_drop": int((dup_drop_mask & (df_raw["Class"] == 0)).sum()),
        "duplicate_fraud_rows_to_drop": int((dup_drop_mask & (df_raw["Class"] == 1)).sum()),
        "total_rows_in_duplicate_groups_keep_false": int(dup_all_mask.sum()),
        "unique_duplicate_groups": int(len(dup_groups)),
        "max_duplicate_group_size": max_group_size,
        "conflicting_class_label_feature_groups": conflicting_label_groups,
    }


def add_txn_id_and_time_features(df_clean: pd.DataFrame) -> pd.DataFrame:
    """Add sequential txn_id (starting at 1) and five time-based features."""
    df_out = df_clean.copy()

    # Sequential transaction ID starting at 1 (identifier only, never a model feature)
    txn_ids = np.arange(1, len(df_out) + 1, dtype=np.int64)
    df_out.insert(0, "txn_id", txn_ids)

    # Time-based features derived from elapsed seconds in Time (not calendar timestamps)
    hour_index = np.floor(df_out["Time"] / 3600.0).astype(np.int64)
    hour_of_day = (hour_index % 24).astype(np.int64)
    day_index = np.floor(df_out["Time"] / 86400.0).astype(np.int64)
    hour_sin = np.sin(2.0 * np.pi * hour_of_day / 24.0)
    hour_cos = np.cos(2.0 * np.pi * hour_of_day / 24.0)

    df_out["Hour_Index"] = hour_index
    df_out["Hour_of_Day"] = hour_of_day
    df_out["Day_Index"] = day_index
    df_out["Hour_Sin"] = hour_sin
    df_out["Hour_Cos"] = hour_cos

    return df_out


def verify_features(df_out: pd.DataFrame) -> dict:
    """Validate txn_id uniqueness and engineered time feature invariants."""
    n = len(df_out)
    unit_circle_err = float(
        np.max(np.abs((df_out["Hour_Sin"] ** 2 + df_out["Hour_Cos"] ** 2) - 1.0))
    )

    time_valid = bool(
        df_out["Hour_Index"].isna().sum() == 0
        and df_out["Hour_of_Day"].isna().sum() == 0
        and df_out["Day_Index"].isna().sum() == 0
        and np.isfinite(df_out["Hour_Sin"]).all()
        and np.isfinite(df_out["Hour_Cos"]).all()
        and int(df_out["Hour_of_Day"].min()) >= 0
        and int(df_out["Hour_of_Day"].max()) <= 23
        and float(df_out["Hour_Sin"].min()) >= -1.0 - 1e-12
        and float(df_out["Hour_Sin"].max()) <= 1.0 + 1e-12
        and float(df_out["Hour_Cos"].min()) >= -1.0 - 1e-12
        and float(df_out["Hour_Cos"].max()) <= 1.0 + 1e-12
        and unit_circle_err < 1e-12
    )

    txn_id_valid = bool(
        df_out["txn_id"].isna().sum() == 0
        and int(df_out["txn_id"].nunique()) == n
        and int(df_out["txn_id"].min()) == 1
        and int(df_out["txn_id"].max()) == n
        and bool(df_out["txn_id"].is_monotonic_increasing)
    )

    return {
        "txn_id_valid": txn_id_valid,
        "txn_id_min": int(df_out["txn_id"].min()),
        "txn_id_max": int(df_out["txn_id"].max()),
        "txn_id_unique_count": int(df_out["txn_id"].nunique()),
        "txn_id_missing_count": int(df_out["txn_id"].isna().sum()),
        "time_features_valid": time_valid,
        "max_unit_circle_error": unit_circle_err,
        "ranges": {
            "Time": [round(float(df_out["Time"].min()), 2), round(float(df_out["Time"].max()), 2)],
            "Hour_Index": [int(df_out["Hour_Index"].min()), int(df_out["Hour_Index"].max())],
            "Hour_of_Day": [int(df_out["Hour_of_Day"].min()), int(df_out["Hour_of_Day"].max())],
            "Day_Index": [int(df_out["Day_Index"].min()), int(df_out["Day_Index"].max())],
            "Hour_Sin": [round(float(df_out["Hour_Sin"].min()), 6), round(float(df_out["Hour_Sin"].max()), 6)],
            "Hour_Cos": [round(float(df_out["Hour_Cos"].min()), 6), round(float(df_out["Hour_Cos"].max()), 6)],
        },
        "unique_day_indices": sorted(int(x) for x in df_out["Day_Index"].unique().tolist()),
    }


def compute_fraud_by_hour(df_out: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate transactions and fraud metrics by Hour_of_Day and by Day_Index."""
    hourly = (
        df_out.groupby("Hour_of_Day", sort=True)
        .agg(
            total_transactions=("Class", "count"),
            fraud_count=("Class", "sum"),
        )
        .reindex(range(24), fill_value=0)
        .reset_index()
    )
    hourly["legitimate_count"] = hourly["total_transactions"] - hourly["fraud_count"]
    hourly["fraud_rate_pct"] = np.where(
        hourly["total_transactions"] > 0,
        (hourly["fraud_count"] / hourly["total_transactions"]) * 100.0,
        0.0,
    )
    hourly["fraud_per_1000"] = hourly["fraud_rate_pct"] * 10.0

    by_day = (
        df_out.groupby("Day_Index", sort=True)
        .agg(
            total_transactions=("Class", "count"),
            fraud_count=("Class", "sum"),
            min_hour_index=("Hour_Index", "min"),
            max_hour_index=("Hour_Index", "max"),
        )
        .reset_index()
    )
    by_day["legitimate_count"] = by_day["total_transactions"] - by_day["fraud_count"]
    by_day["fraud_rate_pct"] = (by_day["fraud_count"] / by_day["total_transactions"]) * 100.0

    return hourly, by_day


def plot_amount_distribution(
    df_out: pd.DataFrame,
    amount_legit: dict,
    amount_fraud: dict,
    output_path: Path,
) -> None:
    """Create w1_eda_amount_distribution.png comparing legit vs fraud amounts."""
    sns.set_theme(style="whitegrid", context="notebook")
    plot_df = df_out[["Amount", "Class"]].copy()
    plot_df["ClassLabel"] = plot_df["Class"].map({0: "Legitimate (0)", 1: "Fraud (1)"})
    plot_df["Log10Amount"] = np.log10(plot_df["Amount"] + 1.0)

    legit_color = "#2E6F95"
    fraud_color = "#C44536"
    palette = {"Legitimate (0)": legit_color, "Fraud (1)": fraud_color}

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle(
        "Week 1 EDA — Transaction Amount Distribution (Cleaned Dataset, n = {:,})".format(len(df_out)),
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )

    # Panel 1: Normalized density on log10(Amount + 1) scale
    legit_log = plot_df.loc[plot_df["Class"] == 0, "Log10Amount"]
    fraud_log = plot_df.loc[plot_df["Class"] == 1, "Log10Amount"]
    bins = np.linspace(0.0, plot_df["Log10Amount"].max(), 48)

    axes[0].hist(
        legit_log,
        bins=bins,
        density=True,
        alpha=0.52,
        color=legit_color,
        edgecolor="white",
        linewidth=0.3,
        label=f"Legitimate (n={amount_legit['count']:,})",
    )
    axes[0].hist(
        fraud_log,
        bins=bins,
        density=True,
        alpha=0.58,
        color=fraud_color,
        edgecolor="white",
        linewidth=0.3,
        label=f"Fraud (n={amount_fraud['count']:,})",
    )
    axes[0].axvline(
        np.log10(amount_legit["median"] + 1.0),
        color=legit_color,
        linestyle="--",
        linewidth=1.5,
        label=f"Legit Median: {amount_legit['median']:.2f}",
    )
    axes[0].axvline(
        np.log10(amount_fraud["median"] + 1.0),
        color=fraud_color,
        linestyle=":",
        linewidth=1.8,
        label=f"Fraud Median: {amount_fraud['median']:.2f}",
    )
    axes[0].set_title("Normalized Density on log₁₀(Amount + 1) Scale")
    axes[0].set_xlabel("log₁₀(Amount + 1)")
    axes[0].set_ylabel("Density")
    axes[0].legend(frameon=True, fontsize=9)
    sns.despine(ax=axes[0], top=True, right=True)

    # Panel 2: Boxplot on log10(Amount + 1) scale with readable dollar-equivalent ticks
    sns.boxplot(
        data=plot_df,
        x="ClassLabel",
        y="Log10Amount",
        hue="ClassLabel",
        order=["Legitimate (0)", "Fraud (1)"],
        hue_order=["Legitimate (0)", "Fraud (1)"],
        palette=palette,
        legend=False,
        width=0.48,
        fliersize=1.8,
        ax=axes[1],
    )
    tick_amounts = [0, 1, 10, 50, 100, 500, 1000, 5000, 25000]
    axes[1].set_yticks([np.log10(v + 1.0) for v in tick_amounts])
    axes[1].set_yticklabels([f"{v:,}" for v in tick_amounts])
    axes[1].set_title("Spread & Outliers by Class (Log-Scaled Amount Axis)")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Transaction Amount (log₁₀(Amount + 1) scale)")
    sns.despine(ax=axes[1], top=True, right=True)

    fig.text(
        0.5,
        -0.025,
        (
            f"Legitimate — Mean: {amount_legit['mean']:.2f}, Median: {amount_legit['median']:.2f}, "
            f"Max: {amount_legit['max']:,.2f}, Zero-amt: {amount_legit['zero_count']:,} ({amount_legit['zero_percentage']:.2f}%)  |  "
            f"Fraud — Mean: {amount_fraud['mean']:.2f}, Median: {amount_fraud['median']:.2f}, "
            f"Max: {amount_fraud['max']:,.2f}, Zero-amt: {amount_fraud['zero_count']:,} ({amount_fraud['zero_percentage']:.2f}%)"
        ),
        ha="center",
        fontsize=9.2,
        color="#4B5563",
    )

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_fraud_by_hour(
    hourly: pd.DataFrame,
    overall_fraud_rate_pct: float,
    output_path: Path,
) -> None:
    """Create w1_eda_fraud_by_hour.png showing volume, fraud count, and fraud rate."""
    sns.set_theme(style="whitegrid", context="notebook")
    hours = hourly["Hour_of_Day"].to_numpy()
    total_txns = hourly["total_transactions"].to_numpy()
    fraud_cnt = hourly["fraud_count"].to_numpy()
    fraud_rate = hourly["fraud_rate_pct"].to_numpy()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.5, 8.2), sharex=True)
    fig.suptitle(
        "Week 1 EDA — Fraud Activity by Hour of Day (Elapsed Time Mod 24, Cleaned Dataset)",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )

    # Top panel: Total volume bars + Fraud count on secondary y-axis
    bars_vol = ax1.bar(
        hours,
        total_txns,
        color="#93B5C6",
        edgecolor="#2E6F95",
        linewidth=0.6,
        alpha=0.85,
        label="Total Transactions",
        width=0.72,
    )
    ax1.set_ylabel("Total Transactions", color="#2E6F95", fontweight="bold")
    ax1.tick_params(axis="y", labelcolor="#2E6F95")
    ax1.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    ax1.set_ylim(0, total_txns.max() * 1.18)
    ax1.set_title("Hourly Transaction Volume vs. Fraud Count")

    ax1_r = ax1.twinx()
    line_fraud = ax1_r.plot(
        hours,
        fraud_cnt,
        color="#C44536",
        marker="o",
        markersize=6,
        linewidth=2.2,
        label="Fraud Count",
    )
    ax1_r.set_ylabel("Fraud Transaction Count", color="#C44536", fontweight="bold")
    ax1_r.tick_params(axis="y", labelcolor="#C44536")
    ax1_r.set_ylim(0, fraud_cnt.max() * 1.25)
    ax1_r.grid(False)

    # Annotate top fraud-count hours (including ties for 3rd place)
    top_count_cutoff = np.sort(fraud_cnt)[-3]
    for idx in np.where(fraud_cnt >= top_count_cutoff)[0]:
        ax1_r.annotate(
            f"{int(fraud_cnt[idx])}",
            xy=(hours[idx], fraud_cnt[idx]),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color="#9B2C2C",
        )

    handles = [bars_vol] + line_fraud
    labels = [h.get_label() for h in handles]
    ax1.legend(handles, labels, loc="upper left", frameon=True)
    ax1.grid(axis="x", visible=False)
    sns.despine(ax=ax1, top=True, right=False)
    sns.despine(ax=ax1_r, top=True, left=True)

    # Bottom panel: Fraud rate (%) per hour with overall baseline
    bar_colors = ["#C44536" if r >= overall_fraud_rate_pct * 2.0 else "#2E6F95" for r in fraud_rate]
    bars_rate = ax2.bar(
        hours,
        fraud_rate,
        color=bar_colors,
        edgecolor="#1F2933",
        linewidth=0.45,
        width=0.72,
    )
    ax2.axhline(
        overall_fraud_rate_pct,
        color="#1F2933",
        linestyle="--",
        linewidth=1.5,
        label=f"Overall Cleaned Fraud Rate ({overall_fraud_rate_pct:.4f}%)",
    )
    ax2.set_title("Hourly Fraud Rate (%) — Red Bars Highlight ≥ 2× Overall Average")
    ax2.set_xlabel("Hour of Day Index (floor(Time / 3600) mod 24 — elapsed seconds, not calendar time)")
    ax2.set_ylabel("Fraud Rate (%)")
    ax2.set_xticks(range(24))
    ax2.set_xticklabels([f"{h:02d}" for h in range(24)])
    ax2.set_ylim(0, fraud_rate.max() * 1.22)

    for bar, r in zip(bars_rate, fraud_rate):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + fraud_rate.max() * 0.025,
            f"{r:.2f}%",
            ha="center",
            va="bottom",
            fontsize=7.3,
            color="#1F2933",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.88),
            zorder=4,
        )

    ax2.legend(loc="upper right", frameon=True)
    ax2.grid(axis="x", visible=False)
    sns.despine(ax=ax2, top=True, right=True)

    fig.text(
        0.5,
        -0.01,
        "Note: Time is anonymized elapsed seconds from the first observed transaction (~48 h span). Hour bins combine both 24-hour cycles and do not represent verified local wall-clock time.",
        ha="center",
        fontsize=9,
        color="#4B5563",
    )

    plt.tight_layout(rect=[0, 0.01, 1, 0.96])
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def render_markdown_report(result: dict) -> str:
    """Render reports/day2_data_cleaning_eda_report.md from computed results."""
    meta = result["metadata"]
    before = result["before_cleaning"]
    dups = result["duplicate_investigation"]
    after = result["after_cleaning"]
    feats = result["feature_validation"]
    amt_all = result["amount_analysis"]["overall"]
    amt_legit = result["amount_analysis"]["legitimate_0"]
    amt_fraud = result["amount_analysis"]["fraud_1"]
    mw = result["amount_analysis"]["mann_whitney_u_test"]
    bands = result["amount_analysis"]["amount_bands"]
    hourly = result["fraud_by_hour"]["hourly_table"]
    top_rate = result["fraud_by_hour"]["top_5_by_fraud_rate"]
    top_count = result["fraud_by_hour"]["top_5_by_fraud_count"]
    by_day = result["fraud_by_hour"]["by_day_index"]
    checks = result["validation_checks"]

    band_rows = "\n".join(
        f"| {b['band']} | {b['total_count']:,} | {b['pct_of_all_transactions']:.2f}% | {b['fraud_count']:,} | {b['pct_of_all_fraud']:.2f}% | {b['fraud_rate_pct']:.4f}% |"
        for b in bands
    )
    hour_rows = "\n".join(
        f"| `{h['Hour_of_Day']:02d}` | {h['total_transactions']:,} | {h['legitimate_count']:,} | {h['fraud_count']:,} | {h['fraud_rate_pct']:.4f}% |"
        for h in hourly
    )
    top_rate_rows = "\n".join(
        f"| `{h['Hour_of_Day']:02d}` | {h['total_transactions']:,} | {h['fraud_count']:,} | {h['fraud_rate_pct']:.4f}% |"
        for h in top_rate
    )
    top_count_rows = "\n".join(
        f"| `{h['Hour_of_Day']:02d}` | {h['total_transactions']:,} | {h['fraud_count']:,} | {h['fraud_rate_pct']:.4f}% |"
        for h in top_count
    )
    day_rows = "\n".join(
        f"| Day `{d['Day_Index']}` (Hour_Index {d['min_hour_index']}–{d['max_hour_index']}) | {d['total_transactions']:,} | {d['legitimate_count']:,} | {d['fraud_count']:,} | {d['fraud_rate_pct']:.4f}% |"
        for d in by_day
    )
    check_rows = "\n".join(
        f"| {name} | {'**PASS**' if status else '**FAIL**'} |"
        for name, status in checks.items()
    )

    return f"""# Week 1 — Day 2: Data Cleaning & Exploratory Data Analysis Report

**Project:** Visa Credit Card Fraud Detection (`fraud-risk-analytics`)  
**Source dataset (read-only):** `{meta['raw_source_file']}` (`SHA-256: {meta['raw_sha256_before']}`)  
**Cleaned dataset output:** `{meta['cleaned_output_file']}` (`{meta['cleaned_file_size_bytes']:,}` bytes / `{meta['cleaned_file_size_mb']:.2f}` MB)  
**Generated (UTC):** `{meta['generated_utc']}`

---

## 1. Objective

Clean the raw credit card transaction dataset by investigating and removing exact duplicate records, assign a unique sequential transaction identifier (`txn_id`), engineer cyclical and index-based time features from elapsed seconds, and conduct exploratory data analysis (EDA) covering transaction amounts and hourly fraud patterns — without modifying the raw CSV, scaling features, resampling, or training models.

## 2. Tasks Performed

1. Verified raw dataset integrity (SHA-256 before and after processing).
2. Investigated exact duplicate rows overall, by `Class`, by duplicate group size, and for conflicting `Class` labels on identical feature vectors.
3. Removed exact duplicates using `keep='first'` and reset row indices.
4. Generated sequential non-predictive identifier `txn_id` (`1` to `{after['rows']:,}`).
5. Created five time-based features from `Time` while preserving the original `Time` column.
6. Performed overall and class-wise transaction `Amount` EDA, IQR outlier analysis, amount-band breakdown, and Mann-Whitney U distributional comparison.
7. Analyzed fraud counts and fraud rates by `Hour_of_Day` (0–23) and `Day_Index`.
8. Generated two publication-ready EDA charts and saved `data/processed/creditcard_cleaned.csv`.
9. Reloaded and independently validated the exported CSV.

## 3. Duplicate Investigation & Cleaning Rationale

Exact duplicate rows must be investigated before modeling because they can represent either repeated system logs/retries or identical anonymized feature records. Leaving exact duplicates in place can:

- **Inflate evaluation metrics via data leakage** if identical rows appear in both training and test splits.
- **Over-weight repeated patterns** during model training or resampling.
- **Skew descriptive counts** (especially in the tiny minority fraud class).

| Duplicate Investigation Metric | Value |
|---|---:|
| Exact duplicate rows dropped (`keep='first'`) | {dups['exact_duplicate_rows_to_drop']:,} ({dups['exact_duplicate_pct_of_raw']:.4f}%) |
| Duplicate legitimate rows dropped (`Class = 0`) | {dups['duplicate_legitimate_rows_to_drop']:,} |
| Duplicate fraud rows dropped (`Class = 1`) | {dups['duplicate_fraud_rows_to_drop']:,} |
| Total rows participating in duplicate groups (`keep=False`) | {dups['total_rows_in_duplicate_groups_keep_false']:,} |
| Unique duplicate groups | {dups['unique_duplicate_groups']:,} |
| Largest single duplicate group size | {dups['max_duplicate_group_size']} |
| Identical feature groups with conflicting `Class` labels | {dups['conflicting_class_label_feature_groups']} |

> No conflicting `Class` labels were found across identical feature vectors (`{dups['conflicting_class_label_feature_groups']}` conflicts). Note that removing `keep='first'` drops `{dups['duplicate_fraud_rows_to_drop']}` of `{before['fraud_count']}` raw fraud records (`{dups['duplicate_fraud_rows_to_drop'] / before['fraud_count'] * 100:.2f}%`), which slightly lowers the overall fraud rate from `{before['fraud_percentage']:.4f}%` to `{after['fraud_percentage']:.4f}%`.

## 4. Before and After Dataset Statistics

| Metric | Raw Dataset (Before) | Cleaned Dataset (After) | Change |
|---|---:|---:|---:|
| Rows | {before['rows']:,} | {after['rows']:,} | -{dups['exact_duplicate_rows_to_drop']:,} |
| Columns | {before['columns']} | {after['columns']} | +{after['columns'] - before['columns']} (`txn_id` + 5 time features) |
| Legitimate (`Class = 0`) | {before['legitimate_count']:,} ({before['legitimate_percentage']:.4f}%) | {after['legitimate_count']:,} ({after['legitimate_percentage']:.4f}%) | -{dups['duplicate_legitimate_rows_to_drop']:,} |
| Fraud (`Class = 1`) | {before['fraud_count']:,} ({before['fraud_percentage']:.4f}%) | {after['fraud_count']:,} ({after['fraud_percentage']:.4f}%) | -{dups['duplicate_fraud_rows_to_drop']:,} |
| Imbalance ratio (Legit : Fraud) | {before['imbalance_ratio_legit_to_fraud']:,.2f} : 1 | {after['imbalance_ratio_legit_to_fraud']:,.2f} : 1 | +{after['imbalance_ratio_legit_to_fraud'] - before['imbalance_ratio_legit_to_fraud']:.2f} |
| Exact duplicate rows | {dups['exact_duplicate_rows_to_drop']:,} | {after['exact_duplicates_remaining']} | -{dups['exact_duplicate_rows_to_drop']:,} |
| Missing values | {before['total_missing_values']} | {after['total_missing_values']} | 0 |

## 5. Transaction Identifier & Feature Engineering Methodology

### Transaction Identifier (`txn_id`)

- Sequential integer ID from `{feats['txn_id_min']}` to `{feats['txn_id_max']:,}` (`{feats['txn_id_unique_count']:,}` unique values, `{feats['txn_id_missing_count']}` missing).
- Serves strictly as a record-tracking / audit key and **must not** be used as a predictive feature.

### Time-Based Features (Derived from Anonymized Elapsed Seconds)

> **Important caveat:** `Time` records seconds elapsed since the first transaction in the dataset (~48-hour span). These engineered features capture relative elapsed periodicity and **must not** be interpreted as verified local wall-clock timestamps or calendar dates.

| Feature | Formula | Observed Range | Purpose |
|---|---|---|---|
| `Hour_Index` | `floor(Time / 3600)` | `{feats['ranges']['Hour_Index'][0]}` to `{feats['ranges']['Hour_Index'][1]}` | Sequential elapsed hour bin across the 48-hour window |
| `Hour_of_Day` | `Hour_Index mod 24` | `{feats['ranges']['Hour_of_Day'][0]}` to `{feats['ranges']['Hour_of_Day'][1]}` | Relative 24-hour cycle position for aggregation |
| `Day_Index` | `floor(Time / 86400)` | `{feats['ranges']['Day_Index'][0]}` to `{feats['ranges']['Day_Index'][1]}` | Distinguishes first vs. second 24-hour cycle |
| `Hour_Sin` | `sin(2π × Hour_of_Day / 24)` | `{feats['ranges']['Hour_Sin'][0]}` to `{feats['ranges']['Hour_Sin'][1]}` | Cyclical encoding preserving wrap-around continuity (23 → 0) |
| `Hour_Cos` | `cos(2π × Hour_of_Day / 24)` | `{feats['ranges']['Hour_Cos'][0]}` to `{feats['ranges']['Hour_Cos'][1]}` | Complementary cyclical encoding (`sin² + cos² = 1`) |

- Max unit-circle identity deviation (`|Hour_Sin² + Hour_Cos² - 1|`): `{feats['max_unit_circle_error']:.3e}`.

## 6. Exploratory Data Analysis Findings

### A. Transaction Amount Summary (Cleaned Dataset)

| Statistic | Overall | Legitimate (`0`) | Fraud (`1`) |
|---|---:|---:|---:|
| Count | {amt_all['count']:,} | {amt_legit['count']:,} | {amt_fraud['count']:,} |
| Zero-amount count | {amt_all['zero_count']:,} ({amt_all['zero_percentage']:.2f}%) | {amt_legit['zero_count']:,} ({amt_legit['zero_percentage']:.2f}%) | {amt_fraud['zero_count']:,} ({amt_fraud['zero_percentage']:.2f}%) |
| Min | {amt_all['min']:.2f} | {amt_legit['min']:.2f} | {amt_fraud['min']:.2f} |
| Q10 | {amt_all['q10']:.2f} | {amt_legit['q10']:.2f} | {amt_fraud['q10']:.2f} |
| Q25 | {amt_all['q25']:.2f} | {amt_legit['q25']:.2f} | {amt_fraud['q25']:.2f} |
| Median (Q50) | {amt_all['median']:.2f} | {amt_legit['median']:.2f} | {amt_fraud['median']:.2f} |
| Mean | {amt_all['mean']:.2f} | {amt_legit['mean']:.2f} | {amt_fraud['mean']:.2f} |
| Mean − Median | {amt_all['mean_minus_median']:.2f} | {amt_legit['mean_minus_median']:.2f} | {amt_fraud['mean_minus_median']:.2f} |
| Q75 | {amt_all['q75']:.2f} | {amt_legit['q75']:.2f} | {amt_fraud['q75']:.2f} |
| Q90 | {amt_all['q90']:.2f} | {amt_legit['q90']:.2f} | {amt_fraud['q90']:.2f} |
| Q95 | {amt_all['q95']:.2f} | {amt_legit['q95']:.2f} | {amt_fraud['q95']:.2f} |
| Q99 | {amt_all['q99']:,.2f} | {amt_legit['q99']:,.2f} | {amt_fraud['q99']:,.2f} |
| Max | {amt_all['max']:,.2f} | {amt_legit['max']:,.2f} | {amt_fraud['max']:,.2f} |
| Std Dev | {amt_all['std']:.2f} | {amt_legit['std']:.2f} | {amt_fraud['std']:.2f} |
| Skewness | {amt_all['skewness']:.2f} | {amt_legit['skewness']:.2f} | {amt_fraud['skewness']:.2f} |
| IQR (Q75 − Q25) | {amt_all['iqr']:.2f} | {amt_legit['iqr']:.2f} | {amt_fraud['iqr']:.2f} |
| IQR Upper Fence (`Q75 + 1.5×IQR`) | {amt_all['iqr_upper_fence']:.2f} | {amt_legit['iqr_upper_fence']:.2f} | {amt_fraud['iqr_upper_fence']:.2f} |
| Outliers (`> Q75 + 1.5×IQR`) | {amt_all['outlier_count_iqr_1_5']:,} ({amt_all['outlier_pct_iqr_1_5']:.2f}%) | {amt_legit['outlier_count_iqr_1_5']:,} ({amt_legit['outlier_pct_iqr_1_5']:.2f}%) | {amt_fraud['outlier_count_iqr_1_5']:,} ({amt_fraud['outlier_pct_iqr_1_5']:.2f}%) |
| Extreme Outliers (`> Q75 + 3×IQR`) | {amt_all['extreme_outlier_count_iqr_3_0']:,} ({amt_all['extreme_outlier_pct_iqr_3_0']:.2f}%) | {amt_legit['extreme_outlier_count_iqr_3_0']:,} ({amt_legit['extreme_outlier_pct_iqr_3_0']:.2f}%) | {amt_fraud['extreme_outlier_count_iqr_3_0']:,} ({amt_fraud['extreme_outlier_pct_iqr_3_0']:.2f}%) |

- **Why mean exceeds median:** Both classes are heavily right-skewed (legitimate skewness `{amt_legit['skewness']:.2f}`, fraud skewness `{amt_fraud['skewness']:.2f}`). High-value transactions pull the arithmetic mean well above the typical (median) transaction value. This divergence is especially pronounced in fraud (`mean = {amt_fraud['mean']:.2f}` vs `median = {amt_fraud['median']:.2f}`, difference `{amt_fraud['mean_minus_median']:.2f}`).
- **Exploratory distribution test (Mann-Whitney U, two-sided):** `U = {mw['statistic']:,.1f}`, `p = {mw['p_value']:.4e}` — indicates the observed fraud and legitimate amount distributions differ statistically in rank ordering, though `Amount` alone shows substantial overlap and should be combined with the PCA features downstream.

### B. Transaction Amount Bands

| Amount Band | Total Txns | % of All Txns | Fraud Count | % of All Fraud | Fraud Rate (%) |
|---|---:|---:|---:|---:|---:|
{band_rows}

### C. Fraud Activity by `Day_Index`

| Cycle | Total Txns | Legitimate | Fraud | Fraud Rate (%) |
|---|---:|---:|---:|---:|
{day_rows}

### D. Top 5 `Hour_of_Day` Bins by Fraud Rate vs. Fraud Count

#### Highest Fraud Rate (%)

| `Hour_of_Day` | Total Txns | Fraud Count | Fraud Rate (%) |
|---|---:|---:|---:|
{top_rate_rows}

#### Highest Fraud Count

| `Hour_of_Day` | Total Txns | Fraud Count | Fraud Rate (%) |
|---|---:|---:|---:|
{top_count_rows}

> Note that peak fraud **rate** occurs during lower-volume hours (small denominators amplify percentages), whereas peak fraud **counts** occur during busier elapsed hours. With only two 24-hour cycles observed, hourly fluctuations should be treated as exploratory patterns rather than confirmed recurring time-of-day rules.

#### Full 24-Hour Table (`Hour_of_Day`)

| `Hour_of_Day` | Total Txns | Legitimate | Fraud | Fraud Rate (%) |
|---|---:|---:|---:|---:|
{hour_rows}

## 7. Visualizations

- [w1_eda_amount_distribution.png](screenshots/w1_eda_amount_distribution.png) — Normalized density and log-scaled boxplot comparing legitimate and fraudulent transaction amounts.
- [w1_eda_fraud_by_hour.png](screenshots/w1_eda_fraud_by_hour.png) — Hourly transaction volume, fraud count, and fraud rate (%) across all 24 `Hour_of_Day` categories.

## 8. Validation Results

| Validation Check | Status |
|---|---|
{check_rows}

## 9. Issues & Limitations Encountered

- No missing values or conflicting class labels among exact duplicates were encountered.
- Exact duplicate removal reduced fraud count from `{before['fraud_count']}` to `{after['fraud_count']}` (`{dups['duplicate_fraud_rows_to_drop']}` duplicate fraud rows dropped).
- Anonymized elapsed `Time` spans ~48 hours (`Day_Index` 0 and 1 only), limiting generalization of hourly seasonality without longer observation windows.
- `Amount` exhibits heavy right-skewness and high-value outliers; raw outliers were retained during Day 2 cleaning so genuine high-value legitimate or fraudulent behavior is not discarded prematurely.

## 10. Conclusion

Day 2 cleaning and EDA produced a validated, duplicate-free dataset at `data/processed/creditcard_cleaned.csv` (`{after['rows']:,}` rows × `{after['columns']}` columns) with `txn_id` and five verified time-based features, alongside reproducible visualizations and structured reports. The project is ready for Day 3 planning (without starting Day 3 tasks here).
"""


def run_day2_pipeline(raw_path: Path = RAW_DATA_PATH) -> dict:
    """Execute full Week 1 Day 2 cleaning, feature engineering, EDA, and validation."""
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw dataset not found at {raw_path}")

    PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load raw CSV read-only and fingerprint before processing
    sha_before = compute_sha256(raw_path)
    df_raw = pd.read_csv(raw_path)
    raw_cols = list(df_raw.columns)

    raw_rows, raw_cols_n = df_raw.shape
    raw_legit = int((df_raw["Class"] == 0).sum())
    raw_fraud = int((df_raw["Class"] == 1).sum())
    raw_missing = int(df_raw.isna().sum().sum())

    # 2. Duplicate investigation & cleaning
    dup_info = investigate_duplicates(df_raw)
    df_clean = df_raw.drop_duplicates(keep="first").reset_index(drop=True)

    clean_rows = int(len(df_clean))
    clean_legit = int((df_clean["Class"] == 0).sum())
    clean_fraud = int((df_clean["Class"] == 1).sum())
    clean_missing = int(df_clean.isna().sum().sum())
    clean_dups_remaining = int(df_clean.duplicated(keep="first").sum())

    # Verify dtypes are strictly numeric and values finite
    all_numeric_cols = all(pd.api.types.is_numeric_dtype(df_clean[c]) for c in raw_cols)
    all_finite_vals = bool(np.isfinite(df_clean[raw_cols].to_numpy(dtype=np.float64)).all())

    # 3 & 4. Add txn_id and five time-based features
    df_out = add_txn_id_and_time_features(df_clean)
    feat_validation = verify_features(df_out)

    # 5. Exploratory Data Analysis (on cleaned dataset)
    amt_overall = summarize_amount(df_out["Amount"])
    amt_legit = summarize_amount(df_out.loc[df_out["Class"] == 0, "Amount"])
    amt_fraud = summarize_amount(df_out.loc[df_out["Class"] == 1, "Amount"])
    amount_bands = compute_amount_bands(df_out)

    mw_res = stats.mannwhitneyu(
        df_out.loc[df_out["Class"] == 1, "Amount"],
        df_out.loc[df_out["Class"] == 0, "Amount"],
        alternative="two-sided",
    )

    hourly_df, by_day_df = compute_fraud_by_hour(df_out)
    clean_fraud_pct = (clean_fraud / clean_rows) * 100.0
    clean_legit_pct = (clean_legit / clean_rows) * 100.0

    # Round hourly rates for clean JSON export
    hourly_records = []
    for _, r in hourly_df.iterrows():
        hourly_records.append(
            {
                "Hour_of_Day": int(r["Hour_of_Day"]),
                "total_transactions": int(r["total_transactions"]),
                "legitimate_count": int(r["legitimate_count"]),
                "fraud_count": int(r["fraud_count"]),
                "fraud_rate_pct": round(float(r["fraud_rate_pct"]), 4),
                "fraud_per_1000": round(float(r["fraud_per_1000"]), 4),
            }
        )
    top_5_rate = sorted(hourly_records, key=lambda x: x["fraud_rate_pct"], reverse=True)[:5]
    top_5_count = sorted(hourly_records, key=lambda x: x["fraud_count"], reverse=True)[:5]

    day_records = []
    for _, r in by_day_df.iterrows():
        day_records.append(
            {
                "Day_Index": int(r["Day_Index"]),
                "min_hour_index": int(r["min_hour_index"]),
                "max_hour_index": int(r["max_hour_index"]),
                "total_transactions": int(r["total_transactions"]),
                "legitimate_count": int(r["legitimate_count"]),
                "fraud_count": int(r["fraud_count"]),
                "fraud_rate_pct": round(float(r["fraud_rate_pct"]), 4),
            }
        )

    # 6. Visualizations
    plot_amount_distribution(df_out, amt_legit, amt_fraud, PLOT_AMOUNT_PATH)
    plot_fraud_by_hour(hourly_df, clean_fraud_pct, PLOT_HOUR_PATH)

    # 7. Save cleaned dataset & reload check
    df_out.to_csv(PROCESSED_DATA_PATH, index=False)
    cleaned_size_bytes = PROCESSED_DATA_PATH.stat().st_size

    df_reload = pd.read_csv(PROCESSED_DATA_PATH)
    reload_dups_orig_cols = int(df_reload.duplicated(subset=raw_cols, keep="first").sum())
    reload_missing = int(df_reload.isna().sum().sum())
    reload_ok = bool(
        df_reload.shape == df_out.shape
        and list(df_reload.columns) == list(df_out.columns)
        and reload_dups_orig_cols == 0
        and reload_missing == 0
        and int(df_reload["txn_id"].nunique()) == clean_rows
    )

    # Confirm raw CSV completely untouched
    sha_after = compute_sha256(raw_path)

    validation_checks = {
        "raw_csv_sha256_unchanged": sha_before == sha_after,
        "all_original_columns_preserved": all(c in df_out.columns for c in raw_cols),
        "all_original_columns_numeric_and_finite": all_numeric_cols and all_finite_vals,
        "zero_exact_duplicates_after_cleaning": clean_dups_remaining == 0,
        "zero_missing_values_after_cleaning": int(df_out.isna().sum().sum()) == 0,
        "cleaned_row_count_matches_expected_283726": clean_rows == 283726,
        "legitimate_count_matches_expected_283253": clean_legit == 283253,
        "fraud_count_matches_expected_473": clean_fraud == 473,
        "txn_id_unique_sequential_from_1": feat_validation["txn_id_valid"],
        "time_features_valid_and_in_range": feat_validation["time_features_valid"],
        "cleaned_csv_reload_verified": reload_ok,
        "visualizations_exist_and_non_empty": (
            PLOT_AMOUNT_PATH.exists()
            and PLOT_AMOUNT_PATH.stat().st_size > 0
            and PLOT_HOUR_PATH.exists()
            and PLOT_HOUR_PATH.stat().st_size > 0
        ),
    }

    result = {
        "metadata": {
            "raw_source_file": str(raw_path.relative_to(PROJECT_ROOT)),
            "raw_sha256_before": sha_before,
            "raw_sha256_after": sha_after,
            "raw_file_unchanged": sha_before == sha_after,
            "cleaned_output_file": str(PROCESSED_DATA_PATH.relative_to(PROJECT_ROOT)),
            "cleaned_file_size_bytes": cleaned_size_bytes,
            "cleaned_file_size_mb": round(cleaned_size_bytes / BYTES_PER_MB, 4),
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "pandas_version": pd.__version__,
            "numpy_version": np.__version__,
        },
        "before_cleaning": {
            "rows": raw_rows,
            "columns": raw_cols_n,
            "legitimate_count": raw_legit,
            "fraud_count": raw_fraud,
            "legitimate_percentage": round((raw_legit / raw_rows) * 100.0, 4),
            "fraud_percentage": round((raw_fraud / raw_rows) * 100.0, 4),
            "imbalance_ratio_legit_to_fraud": round(raw_legit / raw_fraud, 2),
            "total_missing_values": raw_missing,
        },
        "duplicate_investigation": dup_info,
        "after_cleaning": {
            "rows": clean_rows,
            "columns": int(df_out.shape[1]),
            "column_order": list(df_out.columns),
            "dtypes": {c: str(dt) for c, dt in df_out.dtypes.items()},
            "legitimate_count": clean_legit,
            "fraud_count": clean_fraud,
            "legitimate_percentage": round(clean_legit_pct, 4),
            "fraud_percentage": round(clean_fraud_pct, 4),
            "imbalance_ratio_legit_to_fraud": round(clean_legit / clean_fraud, 2),
            "exact_duplicates_remaining": clean_dups_remaining,
            "total_missing_values": int(df_out.isna().sum().sum()),
            "cleaned_total_missing_after_reload": reload_missing,
            "reload_exact_duplicates_on_original_cols": reload_dups_orig_cols,
        },
        "feature_validation": feat_validation,
        "amount_analysis": {
            "overall": amt_overall,
            "legitimate_0": amt_legit,
            "fraud_1": amt_fraud,
            "mann_whitney_u_test": {
                "statistic": round(float(mw_res.statistic), 2),
                "p_value": float(mw_res.pvalue),
            },
            "amount_bands": amount_bands,
        },
        "fraud_by_hour": {
            "overall_fraud_rate_pct": round(clean_fraud_pct, 4),
            "by_day_index": day_records,
            "top_5_by_fraud_rate": top_5_rate,
            "top_5_by_fraud_count": top_5_count,
            "hourly_table": hourly_records,
        },
        "visualizations": {
            "amount_distribution": str(PLOT_AMOUNT_PATH.relative_to(PROJECT_ROOT)),
            "fraud_by_hour": str(PLOT_HOUR_PATH.relative_to(PROJECT_ROOT)),
        },
        "validation_checks": validation_checks,
        "all_validations_passed": all(validation_checks.values()),
    }

    OUT_JSON_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
    OUT_MD_PATH.write_text(render_markdown_report(result), encoding="utf-8")

    return result


def main() -> None:
    res = run_day2_pipeline()
    before = res["before_cleaning"]
    dups = res["duplicate_investigation"]
    after = res["after_cleaning"]
    print("=== WEEK 1 DAY 2 CLEANING & EDA COMPLETE ===")
    print(f"Raw shape         : {before['rows']:,} x {before['columns']} (legit={before['legitimate_count']:,}, fraud={before['fraud_count']:,})")
    print(
        f"Duplicates dropped: {dups['exact_duplicate_rows_to_drop']:,} "
        f"(legit={dups['duplicate_legitimate_rows_to_drop']:,}, fraud={dups['duplicate_fraud_rows_to_drop']:,}, "
        f"label_conflicts={dups['conflicting_class_label_feature_groups']})"
    )
    print(
        f"Cleaned shape     : {after['rows']:,} x {after['columns']} "
        f"(legit={after['legitimate_count']:,}, fraud={after['fraud_count']:,}, "
        f"fraud%={after['fraud_percentage']:.4f}%, ratio={after['imbalance_ratio_legit_to_fraud']:.2f}:1)"
    )
    print(f"Remaining dups    : {after['exact_duplicates_remaining']} | Missing: {after['total_missing_values']}")
    print(f"All checks passed : {res['all_validations_passed']}")
    for name, ok in res["validation_checks"].items():
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    print("Top 5 hours by fraud rate (%):")
    for h in res["fraud_by_hour"]["top_5_by_fraud_rate"]:
        print(f"  Hour {h['Hour_of_Day']:02d}: {h['fraud_rate_pct']:.4f}% ({h['fraud_count']} / {h['total_transactions']:,})")
    print("Top 5 hours by fraud count:")
    for h in res["fraud_by_hour"]["top_5_by_fraud_count"]:
        print(f"  Hour {h['Hour_of_Day']:02d}: {h['fraud_count']} ({h['fraud_rate_pct']:.4f}% of {h['total_transactions']:,})")
    print("Outputs written:")
    for p in (PROCESSED_DATA_PATH, OUT_JSON_PATH, OUT_MD_PATH, PLOT_AMOUNT_PATH, PLOT_HOUR_PATH):
        print(f"  - {p.relative_to(PROJECT_ROOT)} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
