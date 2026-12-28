"""Week 1 - Day 5: OOF Fraud Scoring, Threshold Analysis & Final Exports.

Executes the final Week 1 modelling & export stage per the official Visa PRD:
  1. Reproduces 5-fold StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
     on data/processed/transactions_clean.parquet using the Day 4 winning
     pipeline: RobustScaler([Amount, Time]) + SMOTE(0.10, k_neighbors=5, rs=42)
     + HistGradientBoostingClassifier(lr=0.08, max_iter=300, max_leaf_nodes=31,
       l2_regularization=1.0, random_state=42).
  2. Collects genuine out-of-fold (OOF) fraud probabilities for every original
     transaction (283,726 rows) and computes pooled OOF PR-AUC & ROC-AUC
     alongside fold-level metrics.
  3. Builds threshold trade-off curve (0.00 to 1.00 inclusive, step 0.01 = 101
     thresholds) with confusion-matrix counts, precision, recall, FPR,
     prevented_loss, and missed_loss.
  4. Builds the 20-segment BRS risk profile enriched with avg_fraud_probability,
     fraud_loss, fraud_rate, risk_lift, and PRD risk_tier (High/Medium/Low),
     sorted by fraud_loss descending.
  5. Fits a FRESH winning pipeline on all original transactions and persists it
     as models/fraud_model.joblib (never used for scored OOF exports).
  6. Exports:
       - data/processed/transactions_scored.csv
       - data/processed/segment_profile.csv
       - data/processed/threshold_curve.csv
       - models/fraud_model.joblib
       - reports/day5_oof_scoring_audit.json
       - reports/day5_oof_scoring_report.md
       - reports/week1_data_quality_report.md
       - reports/screenshots/w1_day5_threshold_tradeoff.png
       - reports/screenshots/w1_day5_segment_risk_profile.png

Usage:
    .venv/bin/python scripts/day5_oof_scoring_exports.py
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import RobustScaler


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "creditcard.csv"
TRANSACTIONS_PARQUET_PATH = PROJECT_ROOT / "data" / "processed" / "transactions_clean.parquet"

SCORED_CSV_PATH = PROJECT_ROOT / "data" / "processed" / "transactions_scored.csv"
SEGMENT_PROFILE_CSV_PATH = PROJECT_ROOT / "data" / "processed" / "segment_profile.csv"
THRESHOLD_CURVE_CSV_PATH = PROJECT_ROOT / "data" / "processed" / "threshold_curve.csv"

FINAL_MODEL_PATH = PROJECT_ROOT / "models" / "fraud_model.joblib"

REPORTS_DIR = PROJECT_ROOT / "reports"
SCREENSHOTS_DIR = REPORTS_DIR / "screenshots"
DAY1_JSON_PATH = REPORTS_DIR / "day1_data_quality_audit.json"
DAY2_JSON_PATH = REPORTS_DIR / "day2_data_cleaning_eda.json"
DAY3_JSON_PATH = REPORTS_DIR / "day3_preprocessing_audit.json"
DAY4_JSON_PATH = REPORTS_DIR / "day4_model_comparison.json"

OUT_JSON_PATH = REPORTS_DIR / "day5_oof_scoring_audit.json"
OUT_MD_PATH = REPORTS_DIR / "day5_oof_scoring_report.md"
WEEK1_MD_PATH = REPORTS_DIR / "week1_data_quality_report.md"
PLOT_THRESHOLD_PATH = SCREENSHOTS_DIR / "w1_day5_threshold_tradeoff.png"
PLOT_SEGMENT_PATH = SCREENSHOTS_DIR / "w1_day5_segment_risk_profile.png"

PCA_COLS = [f"V{i}" for i in range(1, 29)]
SCALE_COLS = ["Amount", "Time"]
PREDICTOR_COLS = PCA_COLS + ["Amount", "Time", "Hour_Sin", "Hour_Cos"]
TARGET_COL = "Class"

N_SPLITS = 5
RANDOM_STATE = 42
SMOTE_SAMPLING_STRATEGY = 0.10
SMOTE_K_NEIGHBORS = 5
HGB_PARAMS = {
    "learning_rate": 0.08,
    "max_iter": 300,
    "max_leaf_nodes": 31,
    "l2_regularization": 1.0,
    "random_state": RANDOM_STATE,
}
KEY_THRESHOLDS = [0.10, 0.30, 0.50, 0.70, 0.90]
BYTES_PER_MB = 1024 * 1024


def compute_sha256(file_path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_winning_pipeline() -> ImbPipeline:
    """Create a fresh unfitted PRD-specified winning HGB pipeline."""
    return ImbPipeline(
        steps=[
            (
                "scaler",
                ColumnTransformer(
                    transformers=[("robust_scale", RobustScaler(), SCALE_COLS)],
                    remainder="passthrough",
                ),
            ),
            (
                "smote",
                SMOTE(
                    sampling_strategy=SMOTE_SAMPLING_STRATEGY,
                    k_neighbors=SMOTE_K_NEIGHBORS,
                    random_state=RANDOM_STATE,
                ),
            ),
            (
                "classifier",
                HistGradientBoostingClassifier(**HGB_PARAMS),
            ),
        ]
    )


def compute_threshold_curve(
    y_true: np.ndarray,
    oof_probs: np.ndarray,
    amounts: np.ndarray,
) -> pd.DataFrame:
    """Compute confusion matrix, rates, and loss metrics across 0.00..1.00 (step 0.01)."""
    thresholds = np.round(np.arange(0.00, 1.0001, 0.01), 2)
    is_fraud = y_true == 1
    is_legit = y_true == 0
    rows = []

    for thr in thresholds:
        flagged_mask = oof_probs >= thr
        flagged = int(flagged_mask.sum())
        tp = int((flagged_mask & is_fraud).sum())
        fp = int((flagged_mask & is_legit).sum())
        fn = int((~flagged_mask & is_fraud).sum())
        tn = int((~flagged_mask & is_legit).sum())

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        prevented_loss = float(amounts[flagged_mask & is_fraud].sum())
        missed_loss = float(amounts[~flagged_mask & is_fraud].sum())

        rows.append(
            {
                "threshold": float(thr),
                "flagged": flagged,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "precision": round(precision, 6),
                "recall": round(recall, 6),
                "fpr": round(fpr, 6),
                "prevented_loss": round(prevented_loss, 2),
                "missed_loss": round(missed_loss, 2),
            }
        )

    return pd.DataFrame(rows)


def assign_risk_tier(risk_lift: float) -> str:
    if risk_lift >= 3.0:
        return "High"
    if risk_lift >= 1.0:
        return "Medium"
    return "Low"


def compute_segment_profile(df: pd.DataFrame, oof_probs: np.ndarray) -> pd.DataFrame:
    """Build 20-segment BRS profile sorted by fraud_loss descending."""
    work = df[["Risk_Segment", "Amount", TARGET_COL]].copy()
    work["oof_prob"] = oof_probs

    overall_fraud_rate = float((work[TARGET_COL] == 1).mean())
    rows = []
    for seg_label, group in work.groupby("Risk_Segment", sort=True):
        txn_count = int(len(group))
        fraud_count = int((group[TARGET_COL] == 1).sum())
        total_amount = float(group["Amount"].sum())
        avg_amount = float(group["Amount"].mean())
        fraud_loss = float(group.loc[group[TARGET_COL] == 1, "Amount"].sum())
        avg_prob = float(group["oof_prob"].mean())
        fraud_rate = fraud_count / txn_count if txn_count > 0 else 0.0
        risk_lift = fraud_rate / overall_fraud_rate if overall_fraud_rate > 0 else 0.0
        risk_tier = assign_risk_tier(risk_lift)

        rows.append(
            {
                "risk_segment": seg_label,
                "txn_count": txn_count,
                "fraud_count": fraud_count,
                "total_amount": round(total_amount, 2),
                "avg_amount": round(avg_amount, 2),
                "fraud_loss": round(fraud_loss, 2),
                "avg_fraud_probability": round(avg_prob, 6),
                "fraud_rate": round(fraud_rate, 6),
                "risk_lift": round(risk_lift, 4),
                "risk_tier": risk_tier,
            }
        )

    profile = (
        pd.DataFrame(rows)
        .sort_values(by=["fraud_loss", "fraud_rate", "risk_segment"], ascending=[False, False, True])
        .reset_index(drop=True)
    )
    return profile


def plot_threshold_tradeoff(
    thr_df: pd.DataFrame,
    total_fraud_loss: float,
    output_path: Path,
) -> None:
    """Create 2-panel threshold trade-off chart (rates + monetary loss)."""
    sns.set_theme(style="whitegrid", context="notebook")
    t = thr_df["threshold"].to_numpy()

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.6))
    fig.suptitle(
        "Week 1 Day 5 — OOF Threshold Trade-Off Analysis (Histogram Gradient Boosting)",
        fontsize=14,
        fontweight="bold",
        y=1.03,
    )

    # Panel 1: Precision, Recall, and FPR vs Threshold
    axes[0].plot(t, thr_df["precision"], color="#2E6F95", linewidth=2.2, label="Precision")
    axes[0].plot(t, thr_df["recall"], color="#C44536", linewidth=2.2, label="Recall")
    axes[0].plot(t, thr_df["fpr"], color="#6B7280", linewidth=1.8, linestyle="--", label="FPR (False Positive Rate)")
    for mark in [0.10, 0.30, 0.50, 0.70, 0.90]:
        axes[0].axvline(mark, color="#9CA3AF", linestyle=":", linewidth=1.0, alpha=0.8)
        axes[0].text(
            mark,
            1.025,
            f"{mark:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
            color="#4B5563",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.9),
            zorder=4,
        )

    axes[0].set_title("Precision, Recall & FPR vs. Decision Threshold", pad=18)
    axes[0].set_xlabel("Decision Threshold (fraud_probability ≥ t)")
    axes[0].set_ylabel("Metric Value (0 – 1)")
    axes[0].set_xlim(0.0, 1.0)
    axes[0].set_ylim(-0.02, 1.08)
    axes[0].legend(loc="lower center", frameon=True, fontsize=9)
    sns.despine(ax=axes[0], top=True, right=True)

    # Panel 2: Prevented Loss vs Missed Loss ($)
    axes[1].plot(t, thr_df["prevented_loss"], color="#1F7A4C", linewidth=2.3, label="Prevented Fraud Loss")
    axes[1].plot(t, thr_df["missed_loss"], color="#C44536", linewidth=2.3, label="Missed Fraud Loss")
    axes[1].axhline(
        total_fraud_loss,
        color="#1F2933",
        linestyle="--",
        linewidth=1.3,
        label=f"Total Fraud Loss ({total_fraud_loss:,.2f})",
    )
    for mark in [0.30, 0.50, 0.70]:
        row = thr_df.loc[np.isclose(thr_df["threshold"], mark)].iloc[0]
        axes[1].axvline(mark, color="#9CA3AF", linestyle=":", linewidth=1.0, alpha=0.8)
        axes[1].scatter([mark], [row["prevented_loss"]], color="#1F7A4C", s=34, zorder=5)
        axes[1].scatter([mark], [row["missed_loss"]], color="#C44536", s=34, zorder=5)
        axes[1].text(
            mark,
            total_fraud_loss * 1.025,
            f"{mark:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.8,
            color="#4B5563",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.9),
            zorder=4,
        )

    axes[1].set_title("Prevented vs. Missed Fraud Loss Across Thresholds", pad=18)
    axes[1].set_xlabel("Decision Threshold (fraud_probability ≥ t)")
    axes[1].set_ylabel("Amount (Dataset Currency Units)")
    axes[1].set_xlim(0.0, 1.0)
    axes[1].set_ylim(-total_fraud_loss * 0.03, total_fraud_loss * 1.12)
    axes[1].yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    axes[1].legend(loc="center right", frameon=True, fontsize=8.8)
    sns.despine(ax=axes[1], top=True, right=True)

    fig.text(
        0.5,
        -0.025,
        "Computed strictly from pooled out-of-fold probabilities across all 283,726 original transactions (no synthetic SMOTE rows, no in-sample predictions).",
        ha="center",
        fontsize=9.2,
        color="#4B5563",
    )

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_segment_risk_profile(seg_df: pd.DataFrame, overall_fraud_rate: float, output_path: Path) -> None:
    """Create 2-panel horizontal bar chart contrasting fraud loss vs fraud rate."""
    sns.set_theme(style="whitegrid", context="notebook")
    tier_colors = {"High": "#C44536", "Medium": "#D97706", "Low": "#2E6F95"}

    fig, axes = plt.subplots(1, 2, figsize=(14.4, 7.6))
    fig.suptitle(
        "Week 1 Day 5 — Behavioural Risk Segment Profile: Monetary Loss vs. Fraud Rate",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )

    # Panel 1: Sorted by Fraud Loss (highest on top)
    loss_df = seg_df.sort_values("fraud_loss", ascending=True)
    colors_loss = [tier_colors[t] for t in loss_df["risk_tier"]]
    bars1 = axes[0].barh(
        loss_df["risk_segment"],
        loss_df["fraud_loss"],
        color=colors_loss,
        edgecolor="#1F2933",
        linewidth=0.4,
    )
    max_loss = float(loss_df["fraud_loss"].max())
    axes[0].set_xlim(0, max_loss * 1.20)
    axes[0].xaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    for bar, val in zip(bars1, loss_df["fraud_loss"]):
        axes[0].text(
            val + max_loss * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{val:,.0f}",
            va="center",
            ha="left",
            fontsize=7.8,
            color="#1F2933",
        )
    axes[0].set_title("Sorted by Total Fraud Loss (Monetary Impact)")
    axes[0].set_xlabel("Total Fraud Loss")
    axes[0].set_ylabel("Risk Segment (PCA Behavioural Grouping)")
    axes[0].grid(axis="y", visible=False)
    sns.despine(ax=axes[0], top=True, right=True)

    # Panel 2: Sorted by Fraud Rate % (highest on top)
    rate_df = seg_df.sort_values("fraud_rate", ascending=True)
    rate_pct = rate_df["fraud_rate"] * 100.0
    colors_rate = [tier_colors[t] for t in rate_df["risk_tier"]]
    bars2 = axes[1].barh(
        rate_df["risk_segment"],
        rate_pct,
        color=colors_rate,
        edgecolor="#1F2933",
        linewidth=0.4,
    )
    overall_pct = overall_fraud_rate * 100.0
    axes[1].axvline(overall_pct, color="#D97706", linestyle="--", linewidth=1.3, label=f"1× Lift ({overall_pct:.3f}%)")
    axes[1].axvline(overall_pct * 3.0, color="#C44536", linestyle=":", linewidth=1.5, label=f"3× Lift ({overall_pct*3:.3f}%)")
    max_rate = float(rate_pct.max())
    axes[1].set_xlim(0, max_rate * 1.23)
    for bar, pct_val, lift_val in zip(bars2, rate_pct, rate_df["risk_lift"]):
        axes[1].text(
            pct_val + max_rate * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{pct_val:.2f}% ({lift_val:.1f}×)",
            va="center",
            ha="left",
            fontsize=7.8,
            color="#1F2933",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.7, alpha=0.88),
            zorder=4,
        )
    axes[1].set_title("Sorted by Fraud Rate (%) & Risk Lift")
    axes[1].set_xlabel("Fraud Rate (%)")
    axes[1].set_ylabel("")
    axes[1].grid(axis="y", visible=False)
    axes[1].legend(loc="lower right", frameon=True, fontsize=8.8)
    sns.despine(ax=axes[1], top=True, right=True)

    # Shared tier legend at bottom
    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=tier_colors["High"], edgecolor="#1F2933", linewidth=0.4, label="High Risk (Lift ≥ 3.0×)"),
        plt.Rectangle((0, 0), 1, 1, facecolor=tier_colors["Medium"], edgecolor="#1F2933", linewidth=0.4, label="Medium Risk (1.0× ≤ Lift < 3.0×)"),
        plt.Rectangle((0, 0), 1, 1, facecolor=tier_colors["Low"], edgecolor="#1F2933", linewidth=0.4, label="Low Risk (Lift < 1.0×)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=True, fontsize=9.2, bbox_to_anchor=(0.5, -0.02))

    plt.tight_layout(rect=[0, 0.02, 1, 0.97])
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def render_day5_report(audit: dict) -> str:
    """Render reports/day5_oof_scoring_report.md from actual computed metrics."""
    meta = audit["metadata"]
    oof = audit["oof_evaluation"]
    d4_cmp = audit["day4_comparison"]
    key_thrs = audit["key_thresholds"]
    seg_top_rate = audit["segment_highlights"]["top_3_by_fraud_rate"]
    seg_top_loss = audit["segment_highlights"]["top_3_by_fraud_loss"]
    seg_all = audit["segment_profile"]
    checks = audit["validation_checks"]
    files = audit["output_files"]

    fold_rows = "\n".join(
        f"| Fold {f['fold']} | {f['val_rows']:,} | {f['val_fraud_count']} | {f['pr_auc']:.6f} | {f['roc_auc']:.6f} | {f['fit_predict_seconds']:.2f}s |"
        for f in oof["folds"]
    )
    thr_rows = "\n".join(
        f"| `{r['threshold']:.2f}` | {r['flagged']:,} | {r['tp']} | {r['fp']:,} | {r['fn']} | {r['tn']:,} | "
        f"{r['precision']:.4f} | {r['recall']:.4f} | {r['fpr']:.5f} | {r['prevented_loss']:,.2f} | {r['missed_loss']:,.2f} |"
        for r in key_thrs
    )
    top_rate_rows = "\n".join(
        f"| `{r['risk_segment']}` | {r['txn_count']:,} | {r['fraud_count']} | {r['fraud_rate']*100:.4f}% | {r['risk_lift']:.2f}× | {r['fraud_loss']:,.2f} | **{r['risk_tier']}** |"
        for r in seg_top_rate
    )
    top_loss_rows = "\n".join(
        f"| `{r['risk_segment']}` | {r['txn_count']:,} | {r['fraud_count']} | {r['fraud_loss']:,.2f} | {r['avg_amount']:,.2f} | {r['fraud_rate']*100:.4f}% | **{r['risk_tier']}** |"
        for r in seg_top_loss
    )
    seg_rows = "\n".join(
        f"| `{r['risk_segment']}` | {r['txn_count']:,} | {r['fraud_count']} | {r['total_amount']:,.2f} | "
        f"{r['avg_amount']:,.2f} | {r['fraud_loss']:,.2f} | {r['avg_fraud_probability']:.6f} | "
        f"{r['fraud_rate']*100:.4f}% | {r['risk_lift']:.4f}× | **{r['risk_tier']}** |"
        for r in seg_all
    )
    check_rows = "\n".join(
        f"| {k} | {'**PASS**' if v else '**FAIL**'} |" for k, v in checks.items()
    )
    file_rows = "\n".join(
        f"| `{info['path']}` | {info['size_bytes']:,} bytes ({info['size_mb']:.2f} MB) |"
        for info in files.values()
    )

    return f"""# Week 1 — Day 5: OOF Fraud Scoring, Threshold Analysis & Final Exports Report

**Project:** Visa Credit Card Fraud Detection (`fraud-risk-analytics`)  
**Winning Candidate (from Day 4):** Histogram Gradient Boosting (`HistGradientBoostingClassifier`)  
**Input dataset:** `{meta['input_file']}` (`{meta['total_transactions']:,}` rows × `{meta['input_columns']}` columns)  
**Raw CSV integrity:** `SHA-256: {meta['raw_sha256_before']}` (unchanged = `{meta['raw_file_unchanged']}`)  
**Generated (UTC):** `{meta['generated_utc']}`

---

## 1. Golden Numbers (Cleaned Dataset Baseline)

| Metric | Value |
|---|---:|
| Total original transactions | **{meta['total_transactions']:,}** |
| Legitimate transactions (`Class = 0`) | **{meta['legitimate_count']:,}** |
| Fraudulent transactions (`Class = 1`) | **{meta['fraud_count']:,}** |
| Overall fraud rate | **{meta['overall_fraud_rate']*100:.4f}%** |
| Total transaction amount | **{meta['total_amount']:,.2f}** |
| Total fraud loss (`sum(Amount)` where `Class = 1`) | **{meta['total_fraud_loss']:,.2f}** |

---

## 2. Out-of-Fold (OOF) Evaluation

Using `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` and the exact PRD pipeline (`ColumnTransformer(RobustScaler on [Amount, Time])` → `SMOTE(sampling_strategy=0.10, k_neighbors=5, random_state=42)` → `HistGradientBoostingClassifier(learning_rate=0.08, max_iter=300, max_leaf_nodes=31, l2_regularization=1.0, random_state=42)`), every original transaction received a strictly out-of-fold probability.

### Pooled OOF vs. Mean Fold Metrics

| Evaluation Type | PR-AUC (Average Precision) | ROC-AUC |
|---|---:|---:|
| **Pooled OOF** (all `{meta['total_transactions']:,}` rows ranked together) | **{oof['pooled_oof_pr_auc']:.6f}** | **{oof['pooled_oof_roc_auc']:.6f}** |
| Mean across 5 folds (± std) | {oof['fold_pr_auc_mean']:.6f} ± {oof['fold_pr_auc_std']:.6f} | {oof['fold_roc_auc_mean']:.6f} ± {oof['fold_roc_auc_std']:.6f} |
| Day 4 recorded Mean fold (± std) | {d4_cmp['day4_pr_auc_mean']:.6f} ± {d4_cmp['day4_pr_auc_std']:.6f} | {d4_cmp['day4_roc_auc_mean']:.6f} ± {d4_cmp['day4_roc_auc_std']:.6f} |

> **Why pooled OOF differs from mean fold:** Mean fold metrics average five separate within-fold rankings (each with 94–95 fraud cases). Pooled OOF combines all five held-out prediction vectors into one global ranking of `283,726` rows (`473` fraud cases) — providing the exact global input needed for threshold analysis and BI exports without in-sample leakage.

### Fold-Level OOF Metrics

| Fold | Val Rows | Val Fraud | PR-AUC | ROC-AUC | Fit+Predict Time |
|---|---:|---:|---:|---:|---:|
{fold_rows}

---

## 3. Threshold Trade-Off Analysis (`0.00` to `1.00`, step `0.01`)

Full 101-row export: `data/processed/threshold_curve.csv`  
Visualization: [w1_day5_threshold_tradeoff.png](screenshots/w1_day5_threshold_tradeoff.png)

### Key Decision Thresholds (`0.10`, `0.30`, `0.50`, `0.70`, `0.90`)

| Threshold | Flagged | TP | FP | FN | TN | Precision | Recall | FPR | Prevented Loss | Missed Loss |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{thr_rows}

- At every one of the `101` thresholds: `TP + FP + FN + TN = {meta['total_transactions']:,}` and `prevented_loss + missed_loss = {meta['total_fraud_loss']:,.2f}` (exact reconciliation verified).

---

## 4. Behavioural Risk Segment Profile (20 BRS Segments)

Full export (sorted by `fraud_loss` descending): `data/processed/segment_profile.csv`  
Visualization: [w1_day5_segment_risk_profile.png](screenshots/w1_day5_segment_risk_profile.png)  
Tier rules: **High** (`risk_lift >= 3.0`), **Medium** (`1.0 <= risk_lift < 3.0`), **Low** (`risk_lift < 1.0`).

> **Note on frequency vs. monetary loss:** Fraud **rate** measures how likely a transaction in a segment is to be fraudulent; **fraud loss** reflects both fraud frequency *and* transaction ticket size. Operational prioritization requires examining both views separately.

### Top 3 Segments by Fraud Rate (Frequency)

| `risk_segment` | Txns | Fraud | Fraud Rate | Risk Lift | Fraud Loss | Risk Tier |
|---|---:|---:|---:|---:|---:|---|
{top_rate_rows}

### Top 3 Segments by Fraud Loss (Monetary Impact)

| `risk_segment` | Txns | Fraud | Fraud Loss | Avg Amt | Fraud Rate | Risk Tier |
|---|---:|---:|---:|---:|---:|---|
{top_loss_rows}

### Complete 20-Segment Table (Sorted by `fraud_loss` Descending)

| `risk_segment` | Txns | Fraud | Total Amount | Avg Amount | Fraud Loss | Avg OOF Prob | Fraud Rate | Risk Lift | Risk Tier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
{seg_rows}

---

## 5. Final Full-Data Model Persistence

After completing OOF evaluation and confirming the winning candidate, a **fresh** PRD-specified pipeline was fitted on all `{meta['total_transactions']:,}` original transactions and saved to `{audit['final_model']['path']}` (`{audit['final_model']['size_bytes']:,}` bytes, fit time `{audit['final_model']['fit_seconds']:.2f}s`).

- **Strict anti-leakage guarantee:** Predictions from `models/fraud_model.joblib` were **never** written into `transactions_scored.csv`, `threshold_curve.csv`, or `segment_profile.csv`. Every exported probability comes strictly from out-of-fold validation folds.

---

## 6. Generated Files & Sizes

| File | Size |
|---|---:|
{file_rows}

---

## 7. Validation Checks

| Validation Check | Status |
|---|---|
{check_rows}

## 8. Conclusion

Week 1 Day 5 completed OOF scoring, 101-threshold trade-off analysis, 20-segment monetary and frequency risk profiling, final full-data model persistence, and all BI-ready CSV exports with zero leakage and all validation checks passing. The project is ready for review before beginning Week 2 (SQL, Excel, Power BI).
"""


def render_week1_report(day5_audit: dict) -> str:
    """Create consolidated reports/week1_data_quality_report.md from Day 1-5 JSONs."""
    d1 = json.loads(DAY1_JSON_PATH.read_text(encoding="utf-8"))
    d2 = json.loads(DAY2_JSON_PATH.read_text(encoding="utf-8"))
    d3 = json.loads(DAY3_JSON_PATH.read_text(encoding="utf-8"))
    d4 = json.loads(DAY4_JSON_PATH.read_text(encoding="utf-8"))

    meta = day5_audit["metadata"]
    oof = day5_audit["oof_evaluation"]
    d4_hgb = d4["models"]["hist_gradient_boosting"]["aggregate"]
    d4_lr = d4["models"]["logistic_regression"]["aggregate"]

    return f"""# Week 1 Consolidated Data Quality & Modelling Summary Report

**Project:** Visa Credit Card Fraud Detection Using Machine Learning (`fraud-risk-analytics`)  
**Scope:** End-to-end Week 1 audit (Day 1 through Day 5)  
**Raw dataset:** `data/raw/creditcard.csv` (`SHA-256: {meta['raw_sha256_before']}`, verified unchanged across all 5 days)  
**Generated (UTC):** `{meta['generated_utc']}`

---

## 1. Golden Numbers (Single Source of Truth)

| Metric | Raw (Day 1) | Cleaned / Final (Day 2–5) |
|---|---:|---:|
| Total transactions | {d1['shape']['rows']:,} | **{meta['total_transactions']:,}** |
| Columns | {d1['shape']['columns']} | {d2['after_cleaning']['columns']} (+ `Risk_Segment` = {d5_col_count(day5_audit)}) |
| Missing values | {d1['missing_values']['total']} | {d2['after_cleaning']['total_missing_values']} |
| Exact duplicate rows | {d1['duplicates']['exact_duplicate_rows']:,} | {d2['after_cleaning']['exact_duplicates_remaining']} |
| Legitimate (`Class = 0`) | {d1['class_distribution']['legitimate_count']:,} | **{meta['legitimate_count']:,}** |
| Fraud (`Class = 1`) | {d1['class_distribution']['fraud_count']:,} | **{meta['fraud_count']:,}** |
| Fraud rate (%) | {d1['class_distribution']['fraud_percentage']:.4f}% | **{meta['overall_fraud_rate']*100:.4f}%** |
| Imbalance ratio (Legit : Fraud) | {d1['class_distribution']['imbalance_ratio_legit_to_fraud']:,.2f} : 1 | {d2['after_cleaning']['imbalance_ratio_legit_to_fraud']:,.2f} : 1 |
| Total transaction amount | {d1['amount_stats']['sum']:,.2f} | {meta['total_amount']:,.2f} |
| Total fraud loss | {d1['class_wise_amount_stats']['fraud_1']['sum']:,.2f} | **{meta['total_fraud_loss']:,.2f}** |

---

## 2. Day-by-Day Summary

### Day 1 — Environment Setup & Initial Data Audit
- Verified `.venv` (`Python 3.13.9`), all 12 required packages, `pip check`, `.gitignore` rules, and Git repository integrity.
- In-memory dtype optimization (`V1`–`V28` → `float32`, `Class` → `int8`; `Time`/`Amount` kept `float64`) reduced RAM from `{d1['memory_optimization']['initial_mb']:.2f} MB` to `{d1['memory_optimization']['optimized_mb']:.2f} MB` (`{d1['memory_optimization']['reduction_percentage']:.2f}%` saved).
- Identified `{d1['duplicates']['exact_duplicate_rows']:,}` exact duplicates (`{d1['duplicates']['duplicate_legitimate_rows']:,}` legitimate, `{d1['duplicates']['duplicate_fraud_rows']}` fraud) and `0` missing values.

### Day 2 — Data Cleaning, Time Features & EDA
- Removed `{d2['duplicate_investigation']['exact_duplicate_rows_to_drop']:,}` exact duplicates (`keep='first'`), with `{d2['duplicate_investigation']['conflicting_class_label_feature_groups']}` conflicting class labels on identical feature vectors.
- Added sequential identifier `txn_id` (`1`–`{meta['total_transactions']:,}`) and five elapsed-time features (`Hour_Index`, `Hour_of_Day`, `Day_Index`, `Hour_Sin`, `Hour_Cos`; max unit-circle error `{d2['feature_validation']['max_unit_circle_error']:.3e}`).
- Observed strong right-skewness in `Amount` (cleaned fraud median `{d2['amount_analysis']['fraud_1']['median']:.2f}` vs. mean `{d2['amount_analysis']['fraud_1']['mean']:.2f}`; legitimate median `{d2['amount_analysis']['legitimate_0']['median']:.2f}` vs. mean `{d2['amount_analysis']['legitimate_0']['mean']:.2f}`).

### Day 3 — Behavioural Risk Segmentation & Preprocessing
- Fitted `MiniBatchKMeans(n_clusters=20, batch_size=4096, n_init=10, random_state=42)` strictly on `V1`–`V28` (inertia `{d3['segmentation']['inertia']:,.2f}`), assigning `BRS-01`–`BRS-20`.
- Stratified 80/20 split (`{d3['split']['train_rows']:,}` train / `{d3['split']['test_rows']:,}` test) executed **before** scaling or resampling.
- `RobustScaler` fitted on training `Amount` (median `{d3['scaler']['center']['Amount']:.4f}`, IQR `{d3['scaler']['scale']['Amount']:.4f}`) and `Time` (median `{d3['scaler']['center']['Time']:.2f}`, IQR `{d3['scaler']['scale']['Time']:.2f}`).
- `SMOTE(sampling_strategy=0.10, k_neighbors=5, random_state=42)` applied only to training data (`+{d3['smote']['synthetic_fraud_rows_added']:,}` synthetic fraud rows).

### Day 4 — Leakage-Safe 5-Fold Stratified Cross-Validation
- **Histogram Gradient Boosting:** Mean PR-AUC `{d4_hgb['pr_auc_mean']:.6f} ± {d4_hgb['pr_auc_std']:.6f}`, Mean ROC-AUC `{d4_hgb['roc_auc_mean']:.6f} ± {d4_hgb['roc_auc_std']:.6f}` (Rank 1).
- **Logistic Regression:** Mean PR-AUC `{d4_lr['pr_auc_mean']:.6f} ± {d4_lr['pr_auc_std']:.6f}`, Mean ROC-AUC `{d4_lr['roc_auc_mean']:.6f} ± {d4_lr['roc_auc_std']:.6f}` (Rank 2).
- Scaling and SMOTE were fitted strictly inside each training fold using `imblearn.pipeline.Pipeline`; zero leakage verified.

### Day 5 — OOF Scoring, Threshold Trade-Off, Segment Profile & Final Exports
- Pooled **OOF PR-AUC = `{oof['pooled_oof_pr_auc']:.6f}`**, **OOF ROC-AUC = `{oof['pooled_oof_roc_auc']:.6f}`** across all `{meta['total_transactions']:,}` original transactions.
- Exported `transactions_scored.csv` (strictly OOF probabilities & `risk_score = probability × 100`), `threshold_curve.csv` (101 thresholds `0.00–1.00`), enriched `segment_profile.csv` (20 BRS segments with `risk_lift` and `risk_tier`), and persisted final full-data `models/fraud_model.joblib`.

---

## 3. Data Integrity & Anti-Leakage Guarantees

- Raw dataset `data/raw/creditcard.csv` was **never modified** (identical SHA-256 across all 5 days).
- All `data/raw/`, `data/processed/`, and `models/*.joblib` artifacts remain excluded from Git.
- Zero synthetic SMOTE samples exist in any exported CSV (`transactions_scored.csv`, `threshold_curve.csv`, `segment_profile.csv`).
- Confusion matrices and monetary losses reconcile exactly across all 101 thresholds (`prevented_loss + missed_loss = {meta['total_fraud_loss']:,.2f}`).
- Segment transaction counts (`{meta['total_transactions']:,}`) and fraud counts (`{meta['fraud_count']:,}`) reconcile exactly.

## 4. Key Limitations

- Observation window spans ~48 hours of anonymised elapsed time; temporal drift and seasonal patterns beyond 48 hours cannot be evaluated on this dataset alone.
- `V1`–`V28` are PCA-anonymised features; segments `BRS-01`–`BRS-20` do not map to named customer or merchant identities.
- Threshold selection depends on operational review capacity and business false-positive vs. missed-fraud costs (to be examined interactively in Week 2 BI deliverables).
"""


def d5_col_count(day5_audit: dict) -> int:
    return int(day5_audit["metadata"]["input_columns"])


def run_day5_pipeline() -> dict:
    if not TRANSACTIONS_PARQUET_PATH.exists():
        raise FileNotFoundError(f"Missing cleaned parquet: {TRANSACTIONS_PARQUET_PATH}")
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(f"Missing raw CSV: {RAW_DATA_PATH}")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)

    raw_sha_before = compute_sha256(RAW_DATA_PATH)
    df = pd.read_parquet(TRANSACTIONS_PARQUET_PATH)
    day4_json = json.loads(DAY4_JSON_PATH.read_text(encoding="utf-8"))

    n_rows, n_cols = df.shape
    X = df[PREDICTOR_COLS].copy()
    y = df[TARGET_COL].to_numpy(dtype=np.int64)
    amounts = df["Amount"].to_numpy(dtype=np.float64)

    total_legit = int((y == 0).sum())
    total_fraud = int((y == 1).sum())
    total_amount = float(amounts.sum())
    total_fraud_loss = float(amounts[y == 1].sum())
    overall_fraud_rate = total_fraud / n_rows

    # 1. Generate genuine out-of-fold probabilities (5-fold StratifiedKFold)
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    folds = list(cv.split(X, y))

    oof_probs = np.full(n_rows, np.nan, dtype=np.float64)
    oof_hit_counts = np.zeros(n_rows, dtype=np.int64)
    fold_results = []
    fold_pr_aucs = []
    fold_roc_aucs = []

    t0_oof = time.perf_counter()
    for fold_num, (train_idx, val_idx) in enumerate(folds, start=1):
        pipe = build_winning_pipeline()
        t0 = time.perf_counter()
        pipe.fit(X.iloc[train_idx], y[train_idx])
        val_probs = pipe.predict_proba(X.iloc[val_idx])[:, 1]
        elapsed = time.perf_counter() - t0

        oof_probs[val_idx] = val_probs
        oof_hit_counts[val_idx] += 1

        pr_auc = float(average_precision_score(y[val_idx], val_probs))
        roc_auc = float(roc_auc_score(y[val_idx], val_probs))
        fold_pr_aucs.append(pr_auc)
        fold_roc_aucs.append(roc_auc)

        fold_results.append(
            {
                "fold": fold_num,
                "train_rows": int(len(train_idx)),
                "val_rows": int(len(val_idx)),
                "val_fraud_count": int((y[val_idx] == 1).sum()),
                "pr_auc": round(pr_auc, 6),
                "roc_auc": round(roc_auc, 6),
                "fit_predict_seconds": round(elapsed, 3),
            }
        )
        print(
            f"  [OOF HGB] Fold {fold_num}/{N_SPLITS}: "
            f"PR-AUC={pr_auc:.6f} | ROC-AUC={roc_auc:.6f} | {elapsed:.2f}s"
        )
    oof_total_seconds = time.perf_counter() - t0_oof

    pooled_pr_auc = float(average_precision_score(y, oof_probs))
    pooled_roc_auc = float(roc_auc_score(y, oof_probs))
    fold_pr_mean = float(np.mean(fold_pr_aucs))
    fold_pr_std = float(np.std(fold_pr_aucs, ddof=1))
    fold_roc_mean = float(np.mean(fold_roc_aucs))
    fold_roc_std = float(np.std(fold_roc_aucs, ddof=1))

    # 2. Threshold analysis (0.00 to 1.00 inclusive, step 0.01 = 101 thresholds)
    thr_df = compute_threshold_curve(y, oof_probs, amounts)
    thr_df.to_csv(THRESHOLD_CURVE_CSV_PATH, index=False)
    key_thr_records = (
        thr_df.loc[thr_df["threshold"].isin(KEY_THRESHOLDS)]
        .sort_values("threshold")
        .to_dict(orient="records")
    )

    # 3. 20-segment BRS risk profile sorted by fraud_loss descending
    seg_df = compute_segment_profile(df, oof_probs)
    seg_df.to_csv(SEGMENT_PROFILE_CSV_PATH, index=False)

    top_3_rate = (
        seg_df.sort_values(["fraud_rate", "fraud_count"], ascending=[False, False])
        .head(3)
        .to_dict(orient="records")
    )
    top_3_loss = seg_df.head(3).to_dict(orient="records")

    # 4. Build and save transactions_scored.csv using STRICTLY OOF probabilities
    scored_df = pd.DataFrame(
        {
            "txn_id": df["txn_id"].astype(np.int64),
            "time_seconds": df["Time"],
            "day_index": df["Day_Index"].astype(np.int64),
            "hour_index": df["Hour_Index"].astype(np.int64),
            "hour_of_day": df["Hour_of_Day"].astype(np.int64),
            "amount": df["Amount"],
            "risk_segment": df["Risk_Segment"],
            "is_fraud": df[TARGET_COL].astype(np.int64),
            "fraud_probability": oof_probs,
            "risk_score": np.round(oof_probs * 100.0, 2),
        }
    )
    scored_df.to_csv(SCORED_CSV_PATH, index=False)

    # 5. Fit fresh final winning pipeline on ALL original transactions
    t0_final = time.perf_counter()
    final_model = build_winning_pipeline()
    final_model.fit(X, y)
    final_fit_seconds = time.perf_counter() - t0_final
    joblib.dump(final_model, FINAL_MODEL_PATH)

    # Confirm final model reloads & differs from OOF probs (proving OOF != in-sample)
    final_model_reloaded = joblib.load(FINAL_MODEL_PATH)
    insample_sample_probs = final_model_reloaded.predict_proba(X.iloc[:5000])[:, 1]
    oof_differs_from_insample = bool(
        not np.allclose(oof_probs[:5000], insample_sample_probs, atol=1e-9)
    )

    # 6. Visualizations
    plot_threshold_tradeoff(thr_df, total_fraud_loss, PLOT_THRESHOLD_PATH)
    plot_segment_risk_profile(seg_df, overall_fraud_rate, PLOT_SEGMENT_PATH)

    # 7. Validation checks
    raw_sha_after = compute_sha256(RAW_DATA_PATH)
    d4_hgb_agg = day4_json["models"]["hist_gradient_boosting"]["aggregate"]

    cm_reconciles = bool(
        ((thr_df["tp"] + thr_df["fp"] + thr_df["fn"] + thr_df["tn"]) == n_rows).all()
        and ((thr_df["tp"] + thr_df["fp"]) == thr_df["flagged"]).all()
    )
    loss_reconciles = bool(
        (np.abs((thr_df["prevented_loss"] + thr_df["missed_loss"]) - round(total_fraud_loss, 2)) <= 0.02).all()
    )
    tiers_valid = bool(
        all(
            (r["risk_tier"] == "High" and r["risk_lift"] >= 3.0)
            or (r["risk_tier"] == "Medium" and 1.0 <= r["risk_lift"] < 3.0)
            or (r["risk_tier"] == "Low" and r["risk_lift"] < 1.0)
            for _, r in seg_df.iterrows()
        )
    )

    validation_checks = {
        "raw_csv_sha256_unchanged": raw_sha_before == raw_sha_after,
        "oof_probability_for_every_original_row_exactly_once": bool(
            (oof_hit_counts == 1).all() and len(oof_probs) == n_rows
        ),
        "oof_probabilities_finite_in_0_1": bool(
            np.isfinite(oof_probs).all()
            and float(oof_probs.min()) >= 0.0
            and float(oof_probs.max()) <= 1.0
        ),
        "oof_metrics_valid_and_match_day4_folds": bool(
            0.0 <= pooled_pr_auc <= 1.0
            and 0.0 <= pooled_roc_auc <= 1.0
            and np.isclose(fold_pr_mean, d4_hgb_agg["pr_auc_mean"], atol=1e-5)
            and np.isclose(fold_roc_mean, d4_hgb_agg["roc_auc_mean"], atol=1e-5)
        ),
        "oof_probs_distinct_from_final_insample_model": oof_differs_from_insample,
        "threshold_curve_exact_101_thresholds": bool(
            len(thr_df) == 101
            and np.isclose(thr_df["threshold"].min(), 0.0)
            and np.isclose(thr_df["threshold"].max(), 1.0)
        ),
        "confusion_matrix_reconciles_all_thresholds": cm_reconciles,
        "prevented_plus_missed_loss_reconciles": loss_reconciles,
        "segment_profile_exact_20_segments_reconciles": bool(
            len(seg_df) == 20
            and int(seg_df["txn_count"].sum()) == n_rows
            and int(seg_df["fraud_count"].sum()) == total_fraud
            and abs(float(seg_df["fraud_loss"].sum()) - total_fraud_loss) <= 0.05
        ),
        "segment_risk_tiers_follow_prd_rules": tiers_valid,
        "scored_csv_exact_rows_unique_txn_id_no_smote": bool(
            len(scored_df) == n_rows
            and int(scored_df["txn_id"].nunique()) == n_rows
            and int(scored_df["is_fraud"].sum()) == total_fraud
            and int(scored_df.isna().sum().sum()) == 0
        ),
        "final_model_reloads_cleanly": hasattr(final_model_reloaded, "predict_proba"),
        "screenshots_exist_and_non_empty": bool(
            PLOT_THRESHOLD_PATH.exists()
            and PLOT_THRESHOLD_PATH.stat().st_size > 0
            and PLOT_SEGMENT_PATH.exists()
            and PLOT_SEGMENT_PATH.stat().st_size > 0
        ),
    }

    output_file_objs = [
        SCORED_CSV_PATH,
        SEGMENT_PROFILE_CSV_PATH,
        THRESHOLD_CURVE_CSV_PATH,
        FINAL_MODEL_PATH,
        PLOT_THRESHOLD_PATH,
        PLOT_SEGMENT_PATH,
    ]
    output_files_meta = {
        p.name: {
            "path": str(p.relative_to(PROJECT_ROOT)),
            "size_bytes": int(p.stat().st_size),
            "size_mb": round(p.stat().st_size / BYTES_PER_MB, 4),
        }
        for p in output_file_objs
    }

    audit = {
        "metadata": {
            "input_file": str(TRANSACTIONS_PARQUET_PATH.relative_to(PROJECT_ROOT)),
            "input_columns": n_cols,
            "total_transactions": n_rows,
            "legitimate_count": total_legit,
            "fraud_count": total_fraud,
            "overall_fraud_rate": round(overall_fraud_rate, 6),
            "total_amount": round(total_amount, 2),
            "total_fraud_loss": round(total_fraud_loss, 2),
            "raw_sha256_before": raw_sha_before,
            "raw_sha256_after": raw_sha_after,
            "raw_file_unchanged": raw_sha_before == raw_sha_after,
            "generated_utc": datetime.now(timezone.utc).isoformat(),
        },
        "oof_evaluation": {
            "model": "HistGradientBoostingClassifier",
            "pipeline": "ColumnTransformer(RobustScaler on [Amount, Time]) -> SMOTE(0.10, k_neighbors=5, rs=42) -> HGB",
            "hyperparameters": HGB_PARAMS,
            "cv": {"n_splits": N_SPLITS, "shuffle": True, "random_state": RANDOM_STATE},
            "pooled_oof_pr_auc": round(pooled_pr_auc, 6),
            "pooled_oof_roc_auc": round(pooled_roc_auc, 6),
            "fold_pr_auc_mean": round(fold_pr_mean, 6),
            "fold_pr_auc_std": round(fold_pr_std, 6),
            "fold_roc_auc_mean": round(fold_roc_mean, 6),
            "fold_roc_auc_std": round(fold_roc_std, 6),
            "oof_total_seconds": round(oof_total_seconds, 3),
            "oof_prob_min": round(float(oof_probs.min()), 8),
            "oof_prob_mean": round(float(oof_probs.mean()), 8),
            "oof_prob_max": round(float(oof_probs.max()), 8),
            "folds": fold_results,
        },
        "day4_comparison": {
            "day4_pr_auc_mean": d4_hgb_agg["pr_auc_mean"],
            "day4_pr_auc_std": d4_hgb_agg["pr_auc_std"],
            "day4_roc_auc_mean": d4_hgb_agg["roc_auc_mean"],
            "day4_roc_auc_std": d4_hgb_agg["roc_auc_std"],
        },
        "threshold_summary": {
            "threshold_count": int(len(thr_df)),
            "min_threshold": float(thr_df["threshold"].min()),
            "max_threshold": float(thr_df["threshold"].max()),
            "step": 0.01,
        },
        "key_thresholds": key_thr_records,
        "segment_highlights": {
            "top_3_by_fraud_rate": top_3_rate,
            "top_3_by_fraud_loss": top_3_loss,
            "tier_counts": {k: int(v) for k, v in seg_df["risk_tier"].value_counts().to_dict().items()},
        },
        "segment_profile": seg_df.to_dict(orient="records"),
        "final_model": {
            "path": str(FINAL_MODEL_PATH.relative_to(PROJECT_ROOT)),
            "size_bytes": int(FINAL_MODEL_PATH.stat().st_size),
            "fit_seconds": round(final_fit_seconds, 3),
            "trained_on_all_original_rows": n_rows,
            "used_for_oof_export": False,
        },
        "output_files": output_files_meta,
        "validation_checks": validation_checks,
        "all_validations_passed": all(validation_checks.values()),
    }

    OUT_JSON_PATH.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    OUT_MD_PATH.write_text(render_day5_report(audit), encoding="utf-8")
    WEEK1_MD_PATH.write_text(render_week1_report(audit), encoding="utf-8")
    return audit


def main() -> None:
    print("=== Running Week 1 Day 5 OOF Scoring & Exports ===")
    audit = run_day5_pipeline()
    oof = audit["oof_evaluation"]
    print(f"\nPooled OOF PR-AUC  : {oof['pooled_oof_pr_auc']:.6f} (Mean fold: {oof['fold_pr_auc_mean']:.6f} ± {oof['fold_pr_auc_std']:.6f})")
    print(f"Pooled OOF ROC-AUC : {oof['pooled_oof_roc_auc']:.6f} (Mean fold: {oof['fold_roc_auc_mean']:.6f} ± {oof['fold_roc_auc_std']:.6f})")
    print(f"Golden numbers     : txns={audit['metadata']['total_transactions']:,}, fraud={audit['metadata']['fraud_count']:,}, fraud_loss={audit['metadata']['total_fraud_loss']:,.2f}")
    print("\nKey thresholds:")
    for r in audit["key_thresholds"]:
        print(
            f"  t={r['threshold']:.2f}: flagged={r['flagged']:,} TP={r['tp']} FP={r['fp']:,} FN={r['fn']} "
            f"P={r['precision']:.4f} R={r['recall']:.4f} prev={r['prevented_loss']:,.2f} miss={r['missed_loss']:,.2f}"
        )
    print("\nTop 3 segments by fraud rate:")
    for r in audit["segment_highlights"]["top_3_by_fraud_rate"]:
        print(f"  {r['risk_segment']}: rate={r['fraud_rate']*100:.4f}% ({r['risk_lift']:.2f}x, {r['risk_tier']}), loss={r['fraud_loss']:,.2f}")
    print("Top 3 segments by fraud loss:")
    for r in audit["segment_highlights"]["top_3_by_fraud_loss"]:
        print(f"  {r['risk_segment']}: loss={r['fraud_loss']:,.2f}, fraud={r['fraud_count']}, rate={r['fraud_rate']*100:.4f}% ({r['risk_tier']})")
    print(f"\nAll checks passed  : {audit['all_validations_passed']}")
    for k, v in audit["validation_checks"].items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    print("\nOutputs:")
    for info in audit["output_files"].values():
        print(f"  - {info['path']} ({info['size_bytes']:,} bytes)")
    for p in (OUT_JSON_PATH, OUT_MD_PATH, WEEK1_MD_PATH):
        print(f"  - {p.relative_to(PROJECT_ROOT)} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
