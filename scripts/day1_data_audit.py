"""Day 1 Data Quality Audit & Memory Optimization Script.

Performs a read-only audit of ``data/raw/creditcard.csv`` without modifying the
raw dataset, optimizes in-memory numeric dtypes, and writes:
  - reports/day1_data_quality_audit.json
  - reports/day1_data_quality_report.md
  - reports/screenshots/class_distribution.png
  - reports/screenshots/amount_distribution.png
  - reports/screenshots/fraud_vs_legitimate_amount.png

Usage:
    .venv/bin/python scripts/day1_data_audit.py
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


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "creditcard.csv"
REPORTS_DIR = PROJECT_ROOT / "reports"
SCREENSHOTS_DIR = REPORTS_DIR / "screenshots"

AUDIT_JSON_PATH = REPORTS_DIR / "day1_data_quality_audit.json"
AUDIT_MD_PATH = REPORTS_DIR / "day1_data_quality_report.md"

CLASS_DIST_PNG = SCREENSHOTS_DIR / "class_distribution.png"
AMOUNT_DIST_PNG = SCREENSHOTS_DIR / "amount_distribution.png"
FRAUD_VS_LEGIT_PNG = SCREENSHOTS_DIR / "fraud_vs_legitimate_amount.png"

PCA_COLUMNS = [f"V{i}" for i in range(1, 29)]
BYTES_PER_MB = 1024 * 1024


def compute_sha256(file_path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Compute SHA-256 checksum of a file without loading it fully into RAM."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def summarize_amount_series(series: pd.Series) -> dict[str, float | int]:
    """Return summary statistics for a transaction Amount series."""
    quantiles = series.quantile([0.25, 0.50, 0.75, 0.90, 0.95, 0.99])
    return {
        "count": int(series.count()),
        "zero_count": int((series == 0).sum()),
        "zero_percentage": round(float((series == 0).mean() * 100.0), 4),
        "min": round(float(series.min()), 4),
        "max": round(float(series.max()), 4),
        "mean": round(float(series.mean()), 4),
        "median": round(float(series.median()), 4),
        "std": round(float(series.std(ddof=1)), 4),
        "sum": round(float(series.sum()), 2),
        "q25": round(float(quantiles.loc[0.25]), 4),
        "q50": round(float(quantiles.loc[0.50]), 4),
        "q75": round(float(quantiles.loc[0.75]), 4),
        "q90": round(float(quantiles.loc[0.90]), 4),
        "q95": round(float(quantiles.loc[0.95]), 4),
        "q99": round(float(quantiles.loc[0.99]), 4),
    }


def optimize_memory(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Downcast V1-V28 to float32 and Class to int8, keeping Time & Amount float64."""
    initial_bytes = int(df.memory_usage(deep=True).sum())
    initial_dtypes = {col: str(dtype) for col, dtype in df.dtypes.items()}

    missing_pca = [col for col in PCA_COLUMNS if col not in df.columns]
    if missing_pca:
        raise ValueError(f"Expected PCA columns missing from dataset: {missing_pca}")

    df_opt = df.copy()
    for col in PCA_COLUMNS:
        df_opt[col] = df_opt[col].astype(np.float32)

    df_opt["Class"] = df_opt["Class"].astype(np.int8)

    # Verify Time and Amount precision were preserved
    assert str(df_opt["Time"].dtype) == initial_dtypes["Time"], (
        f"Time dtype changed unexpectedly: {initial_dtypes['Time']} -> {df_opt['Time'].dtype}"
    )
    assert str(df_opt["Amount"].dtype) == initial_dtypes["Amount"], (
        f"Amount dtype changed unexpectedly: {initial_dtypes['Amount']} -> {df_opt['Amount'].dtype}"
    )

    optimized_bytes = int(df_opt.memory_usage(deep=True).sum())
    optimized_dtypes = {col: str(dtype) for col, dtype in df_opt.dtypes.items()}

    saved_bytes = initial_bytes - optimized_bytes
    reduction_pct = (saved_bytes / initial_bytes) * 100.0 if initial_bytes > 0 else 0.0

    # Measure maximum absolute rounding error introduced by float32 downcast on V1-V28
    max_abs_err = float(
        max(
            np.max(np.abs(df[col].to_numpy(dtype=np.float64) - df_opt[col].to_numpy(dtype=np.float64)))
            for col in PCA_COLUMNS
        )
    )

    summary = {
        "initial_bytes": initial_bytes,
        "initial_mb": round(initial_bytes / BYTES_PER_MB, 4),
        "optimized_bytes": optimized_bytes,
        "optimized_mb": round(optimized_bytes / BYTES_PER_MB, 4),
        "saved_bytes": saved_bytes,
        "saved_mb": round(saved_bytes / BYTES_PER_MB, 4),
        "reduction_percentage": round(reduction_pct, 2),
        "converted_float32_columns": PCA_COLUMNS,
        "converted_int8_columns": ["Class"],
        "preserved_columns": {
            "Time": str(df_opt["Time"].dtype),
            "Amount": str(df_opt["Amount"].dtype),
        },
        "max_abs_float32_conversion_error": max_abs_err,
        "initial_dtypes": initial_dtypes,
        "optimized_dtypes": optimized_dtypes,
    }
    return df_opt, summary


def plot_class_distribution(df: pd.DataFrame, audit: dict, output_path: Path) -> None:
    """Save bar chart (linear + log scale) showing class imbalance."""
    sns.set_theme(style="whitegrid", context="notebook")
    labels = ["Legitimate (0)", "Fraud (1)"]
    counts = [
        audit["class_distribution"]["legitimate_count"],
        audit["class_distribution"]["fraud_count"],
    ]
    pcts = [
        audit["class_distribution"]["legitimate_percentage"],
        audit["class_distribution"]["fraud_percentage"],
    ]
    colors = ["#2E6F95", "#C44536"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(
        "Credit Card Transaction Class Distribution",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )

    for ax, log_scale, subtitle in [
        (axes[0], False, "Linear Scale"),
        (axes[1], True, "Logarithmic Scale"),
    ]:
        bars = ax.bar(labels, counts, color=colors, width=0.55, edgecolor="#1F2933", linewidth=0.7)
        if log_scale:
            ax.set_yscale("log")
            ax.set_ylim(1, max(counts) * 5)
        else:
            ax.set_ylim(0, max(counts) * 1.16)
            ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))

        for bar, cnt, pct in zip(bars, counts, pcts):
            offset_factor = 1.35 if log_scale else 1.02
            y_pos = bar.get_height() * offset_factor
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                y_pos,
                f"{cnt:,}\n({pct:.4f}%)",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
                color="#1F2933",
            )

        ax.set_title(subtitle, fontsize=12)
        ax.set_ylabel("Number of Transactions" + (" (log scale)" if log_scale else ""))
        ax.grid(axis="x", visible=False)
        sns.despine(ax=ax, top=True, right=True)

    ratio = audit["class_distribution"]["imbalance_ratio_legit_to_fraud"]
    fig.text(
        0.5,
        -0.02,
        f"Total: {audit['shape']['rows']:,} transactions | Imbalance ratio: {ratio:,.1f} legitimate per 1 fraud",
        ha="center",
        fontsize=9.5,
        color="#4B5563",
    )

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_amount_distribution(df: pd.DataFrame, audit: dict, output_path: Path) -> None:
    """Save overall transaction Amount distribution (log1p scale + zoomed <= 99th pct)."""
    sns.set_theme(style="whitegrid", context="notebook")
    amounts = df["Amount"]
    q99 = audit["amount_stats"]["q99"]
    mean_amt = audit["amount_stats"]["mean"]
    median_amt = audit["amount_stats"]["median"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(
        "Transaction Amount Distribution (All Transactions)",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )

    # Panel 1: Amount <= 99th percentile
    amt_zoom = amounts[amounts <= q99]
    axes[0].hist(amt_zoom, bins=60, color="#2E6F95", alpha=0.85, edgecolor="white", linewidth=0.3)
    axes[0].axvline(mean_amt, color="#C44536", linestyle="--", linewidth=1.6, label=f"Mean: {mean_amt:.2f}")
    axes[0].axvline(median_amt, color="#1F7A4C", linestyle="-.", linewidth=1.6, label=f"Median: {median_amt:.2f}")
    axes[0].set_title(f"Amount ≤ 99th Percentile ({q99:,.2f})")
    axes[0].set_xlabel("Transaction Amount")
    axes[0].set_ylabel("Count")
    axes[0].yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    axes[0].legend(frameon=True)
    sns.despine(ax=axes[0], top=True, right=True)

    # Panel 2: log10(Amount + 1) across full range
    log_amounts = np.log10(amounts + 1.0)
    axes[1].hist(log_amounts, bins=60, color="#5C7C8A", alpha=0.85, edgecolor="white", linewidth=0.3)
    axes[1].set_title("Full Range on log₁₀(Amount + 1) Scale")
    axes[1].set_xlabel("log₁₀(Amount + 1)")
    axes[1].set_ylabel("Count")
    axes[1].yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    sns.despine(ax=axes[1], top=True, right=True)

    fig.text(
        0.5,
        -0.02,
        (
            f"Min: {audit['amount_stats']['min']:.2f} | "
            f"Median: {median_amt:.2f} | "
            f"Mean: {mean_amt:.2f} | "
            f"Std: {audit['amount_stats']['std']:.2f} | "
            f"Max: {audit['amount_stats']['max']:,.2f} | "
            f"Zero-amount txns: {audit['amount_stats']['zero_count']:,}"
        ),
        ha="center",
        fontsize=9.5,
        color="#4B5563",
    )

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_fraud_vs_legit_amount(df: pd.DataFrame, audit: dict, output_path: Path) -> None:
    """Save boxplot and normalized density comparison of Amount by Class."""
    sns.set_theme(style="whitegrid", context="notebook")
    plot_df = df[["Amount", "Class"]].copy()
    plot_df["ClassLabel"] = plot_df["Class"].map({0: "Legitimate (0)", 1: "Fraud (1)"})
    plot_df["Log10Amount"] = np.log10(plot_df["Amount"] + 1.0)

    palette = {"Legitimate (0)": "#2E6F95", "Fraud (1)": "#C44536"}

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(
        "Transaction Amount Comparison: Fraud vs. Legitimate",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )

    # Panel 1: Boxplot on log10(Amount + 1) scale
    sns.boxplot(
        data=plot_df,
        x="ClassLabel",
        y="Log10Amount",
        hue="ClassLabel",
        order=["Legitimate (0)", "Fraud (1)"],
        hue_order=["Legitimate (0)", "Fraud (1)"],
        palette=palette,
        legend=False,
        width=0.5,
        fliersize=2,
        ax=axes[0],
    )
    axes[0].set_title("Distribution Spread (log₁₀(Amount + 1))")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("log₁₀(Amount + 1)")
    sns.despine(ax=axes[0], top=True, right=True)

    # Panel 2: Normalized histograms (density) for easy shape comparison
    legit_log = plot_df.loc[plot_df["Class"] == 0, "Log10Amount"]
    fraud_log = plot_df.loc[plot_df["Class"] == 1, "Log10Amount"]
    bins = np.linspace(0, plot_df["Log10Amount"].max(), 45)
    axes[1].hist(
        legit_log,
        bins=bins,
        density=True,
        alpha=0.55,
        color="#2E6F95",
        edgecolor="white",
        linewidth=0.3,
        label=f"Legitimate (n={len(legit_log):,})",
    )
    axes[1].hist(
        fraud_log,
        bins=bins,
        density=True,
        alpha=0.60,
        color="#C44536",
        edgecolor="white",
        linewidth=0.3,
        label=f"Fraud (n={len(fraud_log):,})",
    )
    axes[1].set_title("Normalized Density by Class")
    axes[1].set_xlabel("log₁₀(Amount + 1)")
    axes[1].set_ylabel("Density")
    axes[1].legend(frameon=True)
    sns.despine(ax=axes[1], top=True, right=True)

    legit_stats = audit["class_wise_amount_stats"]["legitimate_0"]
    fraud_stats = audit["class_wise_amount_stats"]["fraud_1"]
    fig.text(
        0.5,
        -0.02,
        (
            f"Legitimate — Median: {legit_stats['median']:.2f}, Mean: {legit_stats['mean']:.2f}, Max: {legit_stats['max']:,.2f}  |  "
            f"Fraud — Median: {fraud_stats['median']:.2f}, Mean: {fraud_stats['mean']:.2f}, Max: {fraud_stats['max']:,.2f}"
        ),
        ha="center",
        fontsize=9.5,
        color="#4B5563",
    )

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def render_markdown_report(audit: dict) -> str:
    """Render a concise, accurate Markdown audit report from computed metrics."""
    shape = audit["shape"]
    missing = audit["missing_values"]
    dups = audit["duplicates"]
    cls = audit["class_distribution"]
    amt = audit["amount_stats"]
    tm = audit["time_stats"]
    legit_amt = audit["class_wise_amount_stats"]["legitimate_0"]
    fraud_amt = audit["class_wise_amount_stats"]["fraud_1"]
    mem = audit["memory_optimization"]
    meta = audit["metadata"]

    dtype_rows = "\n".join(
        f"| `{col}` | `{mem['initial_dtypes'][col]}` | `{mem['optimized_dtypes'][col]}` | {missing['per_column'][col]} |"
        for col in audit["columns"]
    )

    return f"""# Day 1 Data Quality Audit Report

**Dataset:** `{meta['source_file']}`  
**File size:** `{meta['file_size_bytes']:,}` bytes (`{meta['file_size_mb']:.2f}` MB)  
**SHA-256:** `{meta['sha256']}`  
**Generated (UTC):** `{meta['generated_utc']}`

> This audit is strictly read-only on `data/raw/creditcard.csv`. No raw records were modified, dropped, imputed, or resampled.

---

## 1. Dataset Overview & Integrity

| Metric | Value |
|--------|-------|
| Rows | {shape['rows']:,} |
| Columns | {shape['columns']} |
| Total missing values | {missing['total']:,} |
| Columns with missing values | {len(missing['columns_with_missing'])} |
| Exact duplicate rows | {dups['exact_duplicate_rows']:,} ({dups['exact_duplicate_percentage']:.4f}%) |
| Zero-amount transactions | {amt['zero_count']:,} ({amt['zero_percentage']:.4f}%) |

## 2. Class Distribution (Severe Imbalance)

| Class | Count | Percentage |
|-------|------:|-----------:|
| Legitimate (`0`) | {cls['legitimate_count']:,} | {cls['legitimate_percentage']:.4f}% |
| Fraud (`1`) | {cls['fraud_count']:,} | {cls['fraud_percentage']:.4f}% |
| **Total** | **{shape['rows']:,}** | **100.0000%** |

- **Imbalance ratio (Legitimate : Fraud):** `{cls['imbalance_ratio_legit_to_fraud']:,.2f} : 1`
- Raw accuracy is unsuitable as a primary metric on this dataset; downstream evaluation should prioritize Precision-Recall AUC (PR-AUC), Recall, Precision, F1, and cost-sensitive business metrics.

## 3. Time Span

| Metric | Value |
|--------|------:|
| Minimum `Time` (seconds) | {tm['min_seconds']:,.1f} |
| Maximum `Time` (seconds) | {tm['max_seconds']:,.1f} |
| Span (seconds) | {tm['span_seconds']:,.1f} |
| Span (hours) | {tm['span_hours']:.2f} |

## 4. Transaction Amount Statistics

### Overall

| Statistic | Value |
|-----------|------:|
| Count | {amt['count']:,} |
| Min | {amt['min']:.2f} |
| Q25 | {amt['q25']:.2f} |
| Median (Q50) | {amt['median']:.2f} |
| Mean | {amt['mean']:.2f} |
| Q75 | {amt['q75']:.2f} |
| Q90 | {amt['q90']:.2f} |
| Q95 | {amt['q95']:.2f} |
| Q99 | {amt['q99']:,.2f} |
| Max | {amt['max']:,.2f} |
| Standard deviation | {amt['std']:.2f} |
| Total sum | {amt['sum']:,.2f} |
| Zero-amount count | {amt['zero_count']:,} ({amt['zero_percentage']:.4f}%) |

### Class-Wise Comparison

| Statistic | Legitimate (`0`) | Fraud (`1`) |
|-----------|-----------------:|------------:|
| Count | {legit_amt['count']:,} | {fraud_amt['count']:,} |
| Min | {legit_amt['min']:.2f} | {fraud_amt['min']:.2f} |
| Q25 | {legit_amt['q25']:.2f} | {fraud_amt['q25']:.2f} |
| Median (Q50) | {legit_amt['median']:.2f} | {fraud_amt['median']:.2f} |
| Mean | {legit_amt['mean']:.2f} | {fraud_amt['mean']:.2f} |
| Q75 | {legit_amt['q75']:.2f} | {fraud_amt['q75']:.2f} |
| Q90 | {legit_amt['q90']:.2f} | {fraud_amt['q90']:.2f} |
| Q95 | {legit_amt['q95']:.2f} | {fraud_amt['q95']:.2f} |
| Q99 | {legit_amt['q99']:,.2f} | {fraud_amt['q99']:,.2f} |
| Max | {legit_amt['max']:,.2f} | {fraud_amt['max']:,.2f} |
| Std Dev | {legit_amt['std']:.2f} | {fraud_amt['std']:.2f} |
| Total Sum | {legit_amt['sum']:,.2f} | {fraud_amt['sum']:,.2f} |
| Zero-amount count | {legit_amt['zero_count']:,} ({legit_amt['zero_percentage']:.4f}%) | {fraud_amt['zero_count']:,} ({fraud_amt['zero_percentage']:.4f}%) |

## 5. In-Memory Optimization Summary

- **Rule applied:** `V1`–`V28` downcast `float64` → `float32`; `Class` downcast `int64` → `int8`; `Time` and `Amount` preserved at original `float64` precision.
- **Initial memory usage:** `{mem['initial_bytes']:,}` bytes (`{mem['initial_mb']:.2f}` MB)
- **Optimized memory usage:** `{mem['optimized_bytes']:,}` bytes (`{mem['optimized_mb']:.2f}` MB)
- **Memory saved:** `{mem['saved_bytes']:,}` bytes (`{mem['saved_mb']:.2f}` MB) — **`{mem['reduction_percentage']:.2f}%` reduction**
- **Max absolute `float32` rounding error (`V1`–`V28`):** `{mem['max_abs_float32_conversion_error']:.3e}`

## 6. Column Schema & Missing Values

| Column | Raw Dtype | Optimized Dtype | Missing Count |
|--------|-----------|-----------------|--------------:|
{dtype_rows}

## 7. Generated Visuals

- [class_distribution.png](screenshots/class_distribution.png)
- [amount_distribution.png](screenshots/amount_distribution.png)
- [fraud_vs_legitimate_amount.png](screenshots/fraud_vs_legitimate_amount.png)
"""


def run_audit(raw_path: Path = RAW_DATA_PATH) -> dict:
    """Execute the full Day 1 audit, write JSON/MD/PNG outputs, and return audit dict."""
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw dataset not found at: {raw_path}")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)

    file_size_bytes = raw_path.stat().st_size
    sha256_before = compute_sha256(raw_path)

    df = pd.read_csv(raw_path)

    rows, cols = df.shape
    missing_per_col = {col: int(cnt) for col, cnt in df.isna().sum().items()}
    total_missing = int(sum(missing_per_col.values()))
    cols_with_missing = [col for col, cnt in missing_per_col.items() if cnt > 0]

    duplicate_rows = int(df.duplicated(keep="first").sum())
    duplicate_pct = round((duplicate_rows / rows) * 100.0, 4) if rows > 0 else 0.0

    # Class counts
    class_values = set(df["Class"].unique().tolist())
    if not class_values.issubset({0, 1}):
        raise ValueError(f"Unexpected values in Class column: {class_values}")

    fraud_count = int((df["Class"] == 1).sum())
    legit_count = int((df["Class"] == 0).sum())
    fraud_pct = round((fraud_count / rows) * 100.0, 4)
    legit_pct = round((legit_count / rows) * 100.0, 4)
    imbalance_ratio = round(legit_count / fraud_count, 2) if fraud_count > 0 else float("inf")

    # Duplicate breakdown by class (useful diagnostic for Day 2 decisions)
    dup_mask = df.duplicated(keep="first")
    dup_fraud_count = int((dup_mask & (df["Class"] == 1)).sum())
    dup_legit_count = int((dup_mask & (df["Class"] == 0)).sum())

    # Time stats
    time_min = float(df["Time"].min())
    time_max = float(df["Time"].max())
    time_span_seconds = time_max - time_min
    time_span_hours = time_span_seconds / 3600.0

    # Amount stats (overall & class-wise)
    amount_overall = summarize_amount_series(df["Amount"])
    amount_legit = summarize_amount_series(df.loc[df["Class"] == 0, "Amount"])
    amount_fraud = summarize_amount_series(df.loc[df["Class"] == 1, "Amount"])

    # Memory optimization (in-memory only)
    df_opt, mem_summary = optimize_memory(df)

    # Confirm raw file unchanged
    sha256_after = compute_sha256(raw_path)
    assert sha256_before == sha256_after, "Raw dataset checksum changed unexpectedly!"

    audit = {
        "metadata": {
            "source_file": str(raw_path.relative_to(PROJECT_ROOT)),
            "file_size_bytes": file_size_bytes,
            "file_size_mb": round(file_size_bytes / BYTES_PER_MB, 4),
            "sha256": sha256_before,
            "raw_file_unchanged": sha256_before == sha256_after,
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "pandas_version": pd.__version__,
            "numpy_version": np.__version__,
        },
        "shape": {
            "rows": int(rows),
            "columns": int(cols),
        },
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_values": {
            "per_column": missing_per_col,
            "total": total_missing,
            "columns_with_missing": cols_with_missing,
        },
        "duplicates": {
            "exact_duplicate_rows": duplicate_rows,
            "exact_duplicate_percentage": duplicate_pct,
            "duplicate_legitimate_rows": dup_legit_count,
            "duplicate_fraud_rows": dup_fraud_count,
        },
        "class_distribution": {
            "fraud_count": fraud_count,
            "legitimate_count": legit_count,
            "fraud_percentage": fraud_pct,
            "legitimate_percentage": legit_pct,
            "imbalance_ratio_legit_to_fraud": imbalance_ratio,
        },
        "amount_stats": amount_overall,
        "time_stats": {
            "min_seconds": round(time_min, 2),
            "max_seconds": round(time_max, 2),
            "span_seconds": round(time_span_seconds, 2),
            "span_hours": round(time_span_hours, 4),
        },
        "class_wise_amount_stats": {
            "legitimate_0": amount_legit,
            "fraud_1": amount_fraud,
        },
        "memory_optimization": mem_summary,
    }

    # Save JSON report
    AUDIT_JSON_PATH.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    # Save Markdown report
    AUDIT_MD_PATH.write_text(render_markdown_report(audit), encoding="utf-8")

    # Save visualizations (from optimized df to also confirm plotting compatibility)
    plot_class_distribution(df_opt, audit, CLASS_DIST_PNG)
    plot_amount_distribution(df_opt, audit, AMOUNT_DIST_PNG)
    plot_fraud_vs_legit_amount(df_opt, audit, FRAUD_VS_LEGIT_PNG)

    return audit


def main() -> None:
    audit = run_audit()
    print("=== DAY 1 DATA QUALITY AUDIT COMPLETE ===")
    print(f"Shape:               {audit['shape']['rows']:,} rows x {audit['shape']['columns']} columns")
    print(f"Missing values:      {audit['missing_values']['total']:,}")
    print(
        f"Exact duplicates:    {audit['duplicates']['exact_duplicate_rows']:,} "
        f"(legit={audit['duplicates']['duplicate_legitimate_rows']:,}, "
        f"fraud={audit['duplicates']['duplicate_fraud_rows']:,})"
    )
    cls = audit["class_distribution"]
    print(f"Legitimate (0):      {cls['legitimate_count']:,} ({cls['legitimate_percentage']:.4f}%)")
    print(f"Fraud (1):           {cls['fraud_count']:,} ({cls['fraud_percentage']:.4f}%)")
    amt = audit["amount_stats"]
    print(
        f"Amount:              min={amt['min']:.2f}, median={amt['median']:.2f}, "
        f"mean={amt['mean']:.2f}, std={amt['std']:.2f}, max={amt['max']:,.2f}, "
        f"zeros={amt['zero_count']:,}"
    )
    tm = audit["time_stats"]
    print(
        f"Time:                min={tm['min_seconds']:,.1f}s, max={tm['max_seconds']:,.1f}s, "
        f"span={tm['span_hours']:.2f}h"
    )
    mem = audit["memory_optimization"]
    print(
        f"Memory:              {mem['initial_mb']:.2f} MB -> {mem['optimized_mb']:.2f} MB "
        f"(saved {mem['saved_mb']:.2f} MB, {mem['reduction_percentage']:.2f}%)"
    )
    print(f"Raw CSV unchanged:   {audit['metadata']['raw_file_unchanged']}")
    print("Outputs written:")
    for out in (AUDIT_JSON_PATH, AUDIT_MD_PATH, CLASS_DIST_PNG, AMOUNT_DIST_PNG, FRAUD_VS_LEGIT_PNG):
        print(f"  - {out.relative_to(PROJECT_ROOT)} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
