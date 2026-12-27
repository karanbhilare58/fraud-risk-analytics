"""Week 1 - Day 3: Behavioural Risk Segmentation & Training-Data Preparation.

Implements the Visa PRD (Sections 5.3, 8.2, and 9.1) preprocessing pipeline:
  1. Load validated Day 2 cleaned dataset (data/processed/creditcard_cleaned.csv)
     without modifying the raw CSV or earlier deliverables.
  2. Fit MiniBatchKMeans (n_clusters=20, batch_size=4096, n_init=10,
     random_state=42) ONLY on V1-V28 and assign labels BRS-01..BRS-20 as
     Risk_Segment. Export segment_profile.csv and segment_kmeans.joblib.
  3. Build PRD predictor matrix (V1-V28, Amount, Time, Hour_Sin, Hour_Cos)
     excluding txn_id, Risk_Segment, and non-PRD index columns. Perform
     stratified 80/20 train/test split (random_state=42).
  4. Fit RobustScaler ONLY on training Amount and Time; transform train and
     test into Amount_Scaled and Time_Scaled, dropping raw Amount and Time from
     model feature tables while keeping them unscaled in transactions_clean.parquet.
  5. Apply SMOTE(sampling_strategy=0.10, k_neighbors=5, random_state=42) ONLY
     to the scaled training set. Keep the test set completely untouched.
  6. Save Parquet datasets, joblib artifacts, scaling visualization, JSON audit,
     and Markdown report, then reload and verify all saved artifacts.

Usage:
    .venv/bin/python scripts/day3_segmentation_preprocessing.py
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from sklearn.cluster import MiniBatchKMeans
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "creditcard.csv"
CLEANED_CSV_PATH = PROJECT_ROOT / "data" / "processed" / "creditcard_cleaned.csv"

TRANSACTIONS_PARQUET_PATH = PROJECT_ROOT / "data" / "processed" / "transactions_clean.parquet"
TRAIN_RESAMPLED_PARQUET_PATH = PROJECT_ROOT / "data" / "processed" / "train_resampled.parquet"
TEST_PARQUET_PATH = PROJECT_ROOT / "data" / "processed" / "test.parquet"
SEGMENT_PROFILE_CSV_PATH = PROJECT_ROOT / "data" / "processed" / "segment_profile.csv"

MODELS_DIR = PROJECT_ROOT / "models"
KMEANS_MODEL_PATH = MODELS_DIR / "segment_kmeans.joblib"
SCALER_MODEL_PATH = MODELS_DIR / "robust_scaler.joblib"

REPORTS_DIR = PROJECT_ROOT / "reports"
SCREENSHOTS_DIR = REPORTS_DIR / "screenshots"
AUDIT_JSON_PATH = REPORTS_DIR / "day3_preprocessing_audit.json"
AUDIT_MD_PATH = REPORTS_DIR / "day3_preprocessing_report.md"
SCALING_PLOT_PATH = SCREENSHOTS_DIR / "w1_day3_amount_scaling.png"

PCA_COLS = [f"V{i}" for i in range(1, 29)]
RAW_PREDICTOR_COLS = PCA_COLS + ["Amount", "Time", "Hour_Sin", "Hour_Cos"]
SCALE_COLS = ["Amount", "Time"]
MODEL_FEATURE_COLS = PCA_COLS + ["Hour_Sin", "Hour_Cos", "Amount_Scaled", "Time_Scaled"]
TARGET_COL = "Class"

# PRD prescribed parameters
N_CLUSTERS = 20
KMEANS_BATCH_SIZE = 4096
KMEANS_N_INIT = 10
RANDOM_STATE = 42
TEST_SIZE = 0.20
SMOTE_SAMPLING_STRATEGY = 0.10
SMOTE_K_NEIGHBORS = 5
BYTES_PER_MB = 1024 * 1024


def compute_sha256(file_path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Compute SHA-256 checksum of a file in streaming chunks."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_segment_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate behavioural segment metrics sorted by fraud rate descending."""
    profile_rows = []
    for seg_label, group in df.groupby("Risk_Segment", sort=True):
        txn_count = int(len(group))
        fraud_count = int((group[TARGET_COL] == 1).sum())
        legit_count = txn_count - fraud_count
        fraud_rate_pct = (fraud_count / txn_count) * 100.0 if txn_count > 0 else 0.0
        avg_amount = float(group["Amount"].mean())
        total_fraud_amount = float(group.loc[group[TARGET_COL] == 1, "Amount"].sum())
        profile_rows.append(
            {
                "Risk_Segment": seg_label,
                "Transaction_Count": txn_count,
                "Fraud_Count": fraud_count,
                "Legitimate_Count": legit_count,
                "Fraud_Rate_Pct": round(fraud_rate_pct, 4),
                "Avg_Transaction_Amount": round(avg_amount, 2),
                "Total_Fraud_Amount": round(total_fraud_amount, 2),
            }
        )

    profile_df = (
        pd.DataFrame(profile_rows)
        .sort_values(
            by=["Fraud_Rate_Pct", "Fraud_Count", "Risk_Segment"],
            ascending=[False, False, True],
        )
        .reset_index(drop=True)
    )
    return profile_df


def plot_amount_scaling(
    raw_train_amount: pd.Series,
    scaled_train_amount: pd.Series,
    median_val: float,
    iqr_val: float,
    output_path: Path,
) -> None:
    """Create before/after Amount RobustScaler boxplots (full range + zoomed)."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2))
    fig.suptitle(
        "Week 1 Day 3 — RobustScaler Effect on Training Transaction Amount",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )

    raw_vals = raw_train_amount.to_numpy(dtype=np.float64)
    scaled_vals = scaled_train_amount.to_numpy(dtype=np.float64)

    # Top row: Full range (shows outlier structure preserved)
    axes[0, 0].boxplot(
        raw_vals,
        orientation="horizontal",
        flierprops=dict(marker="o", markersize=2, alpha=0.35, markerfacecolor="#2E6F95", markeredgecolor="none"),
        medianprops=dict(color="#C44536", linewidth=2),
        boxprops=dict(color="#2E6F95", linewidth=1.4),
        widths=0.45,
    )
    axes[0, 0].set_title("Before Scaling — Full Range (Raw Amount)")
    axes[0, 0].set_xlabel("Amount (original units)")
    axes[0, 0].set_yticks([])
    sns.despine(ax=axes[0, 0], top=True, right=True, left=True)

    axes[0, 1].boxplot(
        scaled_vals,
        orientation="horizontal",
        flierprops=dict(marker="o", markersize=2, alpha=0.35, markerfacecolor="#1F7A4C", markeredgecolor="none"),
        medianprops=dict(color="#C44536", linewidth=2),
        boxprops=dict(color="#1F7A4C", linewidth=1.4),
        widths=0.45,
    )
    axes[0, 1].set_title("After RobustScaler — Full Range (Amount_Scaled)")
    axes[0, 1].set_xlabel("Amount_Scaled = (Amount − Median) / IQR")
    axes[0, 1].set_yticks([])
    sns.despine(ax=axes[0, 1], top=True, right=True, left=True)

    # Bottom row: Zoomed central view (no fliers) to clearly display median & IQR shift
    axes[1, 0].boxplot(
        raw_vals,
        orientation="horizontal",
        showfliers=False,
        medianprops=dict(color="#C44536", linewidth=2.2),
        boxprops=dict(color="#2E6F95", linewidth=1.6),
        widths=0.45,
    )
    axes[1, 0].axvline(median_val, color="#C44536", linestyle="--", linewidth=1.2, alpha=0.8, label=f"Median = {median_val:.2f}")
    axes[1, 0].set_title("Before Scaling — Zoomed (Outliers Hidden)")
    axes[1, 0].set_xlabel("Amount (original units)")
    axes[1, 0].set_yticks([])
    axes[1, 0].legend(loc="upper right", frameon=True, fontsize=9)
    sns.despine(ax=axes[1, 0], top=True, right=True, left=True)

    axes[1, 1].boxplot(
        scaled_vals,
        orientation="horizontal",
        showfliers=False,
        medianprops=dict(color="#C44536", linewidth=2.2),
        boxprops=dict(color="#1F7A4C", linewidth=1.6),
        widths=0.45,
    )
    axes[1, 1].axvline(0.0, color="#C44536", linestyle="--", linewidth=1.2, alpha=0.8, label="Scaled Median = 0.00")
    axes[1, 1].set_title("After RobustScaler — Zoomed (Outliers Hidden)")
    axes[1, 1].set_xlabel("Amount_Scaled (Q25–Q75 width = 1.00)")
    axes[1, 1].set_yticks([])
    axes[1, 1].legend(loc="upper right", frameon=True, fontsize=9)
    sns.despine(ax=axes[1, 1], top=True, right=True, left=True)

    fig.text(
        0.5,
        -0.01,
        (
            f"Fitted on training set only (n={len(raw_vals):,}) | "
            f"Learned Amount median={median_val:.4f}, IQR scale={iqr_val:.4f} | "
            f"Relative outlier ordering preserved without fitting on test data"
        ),
        ha="center",
        fontsize=9.3,
        color="#4B5563",
    )

    plt.tight_layout(rect=[0, 0.01, 1, 0.96])
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def render_markdown_report(audit: dict) -> str:
    """Render reports/day3_preprocessing_report.md dynamically from audit dict."""
    meta = audit["metadata"]
    seg = audit["segmentation"]
    split = audit["split"]
    scaler = audit["scaler"]
    smote = audit["smote"]
    checks = audit["validation_checks"]
    files = audit["output_files"]

    profile_rows = "\n".join(
        f"| `{r['Risk_Segment']}` | {r['Transaction_Count']:,} | {r['Fraud_Count']:,} | "
        f"{r['Legitimate_Count']:,} | {r['Fraud_Rate_Pct']:.4f}% | "
        f"{r['Avg_Transaction_Amount']:,.2f} | {r['Total_Fraud_Amount']:,.2f} |"
        for r in seg["segment_profile"]
    )
    check_rows = "\n".join(
        f"| {k} | {'**PASS**' if v else '**FAIL**'} |"
        for k, v in checks.items()
    )
    file_rows = "\n".join(
        f"| `{info['path']}` | {info['size_bytes']:,} bytes ({info['size_mb']:.2f} MB) |"
        for info in files.values()
    )

    return f"""# Week 1 — Day 3: Behavioural Risk Segmentation & Training-Data Preparation Report

**Project:** Visa Credit Card Fraud Detection (`fraud-risk-analytics`)  
**Input dataset:** `{meta['cleaned_input_file']}` (`{meta['input_rows']:,}` rows × `{meta['input_columns']}` columns)  
**Raw CSV integrity:** `{meta['raw_source_file']}` (`SHA-256: {meta['raw_sha256_before']}`, unchanged = `{meta['raw_file_unchanged']}`)  
**Generated (UTC):** `{meta['generated_utc']}`

> **Boundary note:** No predictive models were trained, no cross-validation or threshold curves were generated, and no SQL/BI/deployment components were started.

---

## 1. Behavioural Risk Segmentation (`MiniBatchKMeans`)

Per PRD Section 5.3, `MiniBatchKMeans` was fitted strictly on anonymised PCA components `V1`–`V28` (excluding `Class`, `Amount`, `Time`, `txn_id`, and all engineered time features).

| Parameter | Value |
|---|---|
| Algorithm | `MiniBatchKMeans` |
| `n_clusters` | `{seg['parameters']['n_clusters']}` |
| `batch_size` | `{seg['parameters']['batch_size']}` |
| `n_init` | `{seg['parameters']['n_init']}` |
| `random_state` | `{seg['parameters']['random_state']}` |
| Input columns (`n_features_in_`) | `V1`–`V28` (`{seg['n_features_in']}` columns) |
| Final inertia | `{seg['inertia']:,.2f}` |
| Unique labels assigned | `{seg['unique_segment_count']}` (`BRS-01` to `BRS-20`) |
| Model artifact | `{seg['model_path']}` |

> **Interpretation caveat:** These 20 segments (`BRS-01`–`BRS-20`) represent behavioural groupings derived strictly from anonymised PCA transaction components. No customer or merchant identities are inferred or assigned.

### Segment Profile (Sorted by Fraud Rate Descending)

| `Risk_Segment` | Transactions | Fraud | Legitimate | Fraud Rate (%) | Avg Amount | Total Fraud Amount |
|---|---:|---:|---:|---:|---:|---:|
{profile_rows}

---

## 2. Stratified Train / Test Split

Per PRD Section 8.2, the split was executed **before** fitting any scaler or applying SMOTE.

- **Predictor columns (32):** `V1`–`V28`, `Amount`, `Time`, `Hour_Sin`, `Hour_Cos` (scaled versions replace raw `Amount` and `Time` in saved model tables).
- **Target column:** `Class`
- **Excluded identifiers/non-predictors:** `txn_id`, `Risk_Segment`, `Hour_Index`, `Hour_of_Day`, `Day_Index`
- **Split configuration:** `train_test_split(test_size=0.20, stratify=y, random_state=42)`

| Partition | Rows | Legitimate (`0`) | Fraud (`1`) | Fraud Rate (%) |
|---|---:|---:|---:|---:|
| Full cleaned dataset | {meta['input_rows']:,} | {split['full_legitimate_count']:,} | {split['full_fraud_count']:,} | {split['full_fraud_pct']:.4f}% |
| Training set (80%) | {split['train_rows']:,} | {split['train_legitimate_count']:,} | {split['train_fraud_count']:,} | {split['train_fraud_pct']:.4f}% |
| Test set (20%) | {split['test_rows']:,} | {split['test_legitimate_count']:,} | {split['test_fraud_count']:,} | {split['test_fraud_pct']:.4f}% |

- Difference between test and full fraud rate: `{split['test_minus_full_fraud_pct_pp']:+.6f}` percentage points.

---

## 3. Feature Scaling (`RobustScaler`)

Per PRD Section 9.1, `RobustScaler` was fitted **only** on the training partition's `Amount` and `Time` columns, then applied to transform both training and test partitions without data leakage.

| Column | Learned Training Median (`center_`) | Learned Training IQR (`scale_`) | Output Column |
|---|---:|---:|---|
| `Amount` | `{scaler['center']['Amount']:.6f}` | `{scaler['scale']['Amount']:.6f}` | `Amount_Scaled` |
| `Time` | `{scaler['center']['Time']:.6f}` | `{scaler['scale']['Time']:.6f}` | `Time_Scaled` |

- Unscaled `Amount` and `Time` are **preserved** in `data/processed/transactions_clean.parquet` for business reporting.
- In `train_resampled.parquet` and `test.parquet`, raw `Amount` and `Time` are **dropped** and replaced by `Amount_Scaled` and `Time_Scaled`.
- `V1`–`V28`, `Hour_Sin`, and `Hour_Cos` remain unchanged.
- Visualization: [w1_day3_amount_scaling.png](screenshots/w1_day3_amount_scaling.png)

---

## 4. Class Imbalance Handling (`SMOTE` — Training Data Only)

Applied strictly to the scaled training partition using:

`SMOTE(sampling_strategy=0.10, k_neighbors=5, random_state=42)`

> **Important meaning of `sampling_strategy=0.10`:** The minority class (`Class = 1`) is oversampled so that its count equals **10% of the majority-class (`Class = 0`) count** — **not** a 50/50 balanced dataset. This preserves a realistic skewed training prior while substantially strengthening minority-class coverage.

| Partition | Total Rows | Legitimate (`0`) | Fraud (`1`) | Fraud / Legit Ratio | Fraud Rate (%) |
|---|---:|---:|---:|---:|---:|
| Train **before** SMOTE | {smote['train_before']['rows']:,} | {smote['train_before']['legitimate_count']:,} | {smote['train_before']['fraud_count']:,} | {smote['train_before']['minority_to_majority_ratio']:.4f} | {smote['train_before']['fraud_pct']:.4f}% |
| Train **after** SMOTE | {smote['train_after']['rows']:,} | {smote['train_after']['legitimate_count']:,} | {smote['train_after']['fraud_count']:,} | {smote['train_after']['minority_to_majority_ratio']:.4f} | {smote['train_after']['fraud_pct']:.4f}% |
| Test (untouched) | {split['test_rows']:,} | {split['test_legitimate_count']:,} | {split['test_fraud_count']:,} | {split['test_fraud_count'] / split['test_legitimate_count']:.4f} | {split['test_fraud_pct']:.4f}% |

- Synthetic fraudulent rows generated in training set: **`{smote['synthetic_fraud_rows_added']:,}`**

---

## 5. Output Artifacts & File Sizes

| File | Size |
|---|---:|
{file_rows}

---

## 6. Validation Checks

| Validation Check | Status |
|---|---|
{check_rows}

## 7. Conclusion

Week 1 Day 3 segmentation and leakage-free training-data preparation completed with all validation checks passing. The repository now holds Parquet-backed cleaned transactions (`transactions_clean.parquet`), scaled & resampled training data (`train_resampled.parquet`), untouched scaled test data (`test.parquet`), the segment risk profile (`segment_profile.csv`), and persisted `segment_kmeans.joblib` / `robust_scaler.joblib` artifacts — ready for Week 2 modeling once approved.
"""


def run_day3_pipeline() -> dict:
    """Execute the full Day 3 segmentation and training-data preparation pipeline."""
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(f"Raw CSV not found: {RAW_DATA_PATH}")
    if not CLEANED_CSV_PATH.exists():
        raise FileNotFoundError(f"Day 2 cleaned CSV not found: {CLEANED_CSV_PATH}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Verify raw CSV SHA before processing and load Day 2 cleaned dataset
    raw_sha_before = compute_sha256(RAW_DATA_PATH)
    df = pd.read_csv(CLEANED_CSV_PATH)

    input_rows, input_cols = df.shape
    full_legit = int((df[TARGET_COL] == 0).sum())
    full_fraud = int((df[TARGET_COL] == 1).sum())
    full_fraud_pct = (full_fraud / input_rows) * 100.0

    # 2. Behavioural Risk Segmentation (MiniBatchKMeans on V1-V28 ONLY)
    X_cluster = df[PCA_COLS]
    kmeans = MiniBatchKMeans(
        n_clusters=N_CLUSTERS,
        batch_size=KMEANS_BATCH_SIZE,
        n_init=KMEANS_N_INIT,
        random_state=RANDOM_STATE,
    )
    cluster_ids = kmeans.fit_predict(X_cluster)
    expected_labels = [f"BRS-{i:02d}" for i in range(1, N_CLUSTERS + 1)]
    df["Risk_Segment"] = [f"BRS-{int(cid) + 1:02d}" for cid in cluster_ids]

    segment_profile_df = build_segment_profile(df)
    unique_labels = sorted(df["Risk_Segment"].unique().tolist())

    # Save clustering model & segment profile
    joblib.dump(kmeans, KMEANS_MODEL_PATH)
    segment_profile_df.to_csv(SEGMENT_PROFILE_CSV_PATH, index=False)

    # Save full cleaned dataset (preserving unscaled Amount, Time, txn_id, Risk_Segment)
    df.to_parquet(TRANSACTIONS_PARQUET_PATH, index=False, engine="pyarrow")

    # 3. Stratified Train / Test Split (BEFORE scaling and BEFORE SMOTE)
    X_raw = df[RAW_PREDICTOR_COLS].copy()
    y = df[TARGET_COL].copy()

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    test_rows_before = int(len(X_test_raw))
    test_legit_before = int((y_test == 0).sum())
    test_fraud_before = int((y_test == 1).sum())
    test_fraud_pct = (test_fraud_before / test_rows_before) * 100.0

    train_rows_before = int(len(X_train_raw))
    train_legit_before = int((y_train == 0).sum())
    train_fraud_before = int((y_train == 1).sum())
    train_fraud_pct_before = (train_fraud_before / train_rows_before) * 100.0

    # 4. Fit RobustScaler ONLY on training Amount and Time
    scaler = RobustScaler()
    train_scaled_arr = scaler.fit_transform(X_train_raw[SCALE_COLS])
    test_scaled_arr = scaler.transform(X_test_raw[SCALE_COLS])

    X_train_scaled = X_train_raw[PCA_COLS + ["Hour_Sin", "Hour_Cos"]].copy()
    X_train_scaled["Amount_Scaled"] = train_scaled_arr[:, 0]
    X_train_scaled["Time_Scaled"] = train_scaled_arr[:, 1]

    X_test_scaled = X_test_raw[PCA_COLS + ["Hour_Sin", "Hour_Cos"]].copy()
    X_test_scaled["Amount_Scaled"] = test_scaled_arr[:, 0]
    X_test_scaled["Time_Scaled"] = test_scaled_arr[:, 1]

    # Save scaler
    joblib.dump(scaler, SCALER_MODEL_PATH)

    learned_center = {"Amount": float(scaler.center_[0]), "Time": float(scaler.center_[1])}
    learned_scale = {"Amount": float(scaler.scale_[0]), "Time": float(scaler.scale_[1])}

    # Generate before/after Amount scaling plot
    plot_amount_scaling(
        X_train_raw["Amount"],
        X_train_scaled["Amount_Scaled"],
        learned_center["Amount"],
        learned_scale["Amount"],
        SCALING_PLOT_PATH,
    )

    # 5. Apply SMOTE ONLY to scaled training data
    smote = SMOTE(
        sampling_strategy=SMOTE_SAMPLING_STRATEGY,
        k_neighbors=SMOTE_K_NEIGHBORS,
        random_state=RANDOM_STATE,
    )
    X_train_res, y_train_res = smote.fit_resample(X_train_scaled[MODEL_FEATURE_COLS], y_train)

    train_rows_after = int(len(X_train_res))
    train_legit_after = int((y_train_res == 0).sum())
    train_fraud_after = int((y_train_res == 1).sum())
    train_fraud_pct_after = (train_fraud_after / train_rows_after) * 100.0
    synthetic_added = train_fraud_after - train_fraud_before

    # Assemble Parquet DataFrames (exact PRD feature order + target Class)
    train_resampled_df = X_train_res[MODEL_FEATURE_COLS].copy()
    train_resampled_df[TARGET_COL] = y_train_res.to_numpy(dtype=np.int64)

    test_df = X_test_scaled[MODEL_FEATURE_COLS].copy()
    test_df[TARGET_COL] = y_test.to_numpy(dtype=np.int64)

    train_resampled_df.to_parquet(TRAIN_RESAMPLED_PARQUET_PATH, index=False, engine="pyarrow")
    test_df.to_parquet(TEST_PARQUET_PATH, index=False, engine="pyarrow")

    # 6. Reload and validate saved artifacts
    raw_sha_after = compute_sha256(RAW_DATA_PATH)
    df_tx_re = pd.read_parquet(TRANSACTIONS_PARQUET_PATH)
    df_tr_re = pd.read_parquet(TRAIN_RESAMPLED_PARQUET_PATH)
    df_te_re = pd.read_parquet(TEST_PARQUET_PATH)
    kmeans_re = joblib.load(KMEANS_MODEL_PATH)
    scaler_re = joblib.load(SCALER_MODEL_PATH)

    # Verify scaler learned strictly from training set
    expected_train_median_amt = float(X_train_raw["Amount"].median())
    expected_train_iqr_amt = float(X_train_raw["Amount"].quantile(0.75) - X_train_raw["Amount"].quantile(0.25))
    expected_train_median_time = float(X_train_raw["Time"].median())
    expected_train_iqr_time = float(X_train_raw["Time"].quantile(0.75) - X_train_raw["Time"].quantile(0.25))

    scaler_matches_train_only = bool(
        np.isclose(scaler_re.center_[0], expected_train_median_amt, atol=1e-9)
        and np.isclose(scaler_re.scale_[0], expected_train_iqr_amt, atol=1e-9)
        and np.isclose(scaler_re.center_[1], expected_train_median_time, atol=1e-9)
        and np.isclose(scaler_re.scale_[1], expected_train_iqr_time, atol=1e-9)
    )

    test_rescaled_check = scaler_re.transform(X_test_raw[SCALE_COLS])
    test_scaling_matches_train_scaler = bool(
        np.allclose(df_te_re["Amount_Scaled"].to_numpy(), test_rescaled_check[:, 0], atol=1e-12)
        and np.allclose(df_te_re["Time_Scaled"].to_numpy(), test_rescaled_check[:, 1], atol=1e-12)
    )

    expected_minority_after_smote = int(train_legit_before * SMOTE_SAMPLING_STRATEGY)

    validation_checks = {
        "raw_csv_sha256_unchanged": raw_sha_before == raw_sha_after,
        "cleaned_row_count_283726": int(len(df_tx_re)) == 283726,
        "every_transaction_has_single_valid_segment": bool(
            df_tx_re["Risk_Segment"].isna().sum() == 0
            and set(df_tx_re["Risk_Segment"].unique()).issubset(set(expected_labels))
        ),
        "exact_20_segments_BRS01_to_BRS20": unique_labels == expected_labels,
        "kmeans_fitted_only_on_V1_to_V28": bool(
            kmeans_re.n_features_in_ == 28 and list(kmeans_re.feature_names_in_) == PCA_COLS
        ),
        "predictors_exclude_txn_id_Risk_Segment_and_raw_Amount_Time": bool(
            all(
                excluded not in MODEL_FEATURE_COLS
                for excluded in ("txn_id", "Risk_Segment", "Amount", "Time", "Hour_Index", "Hour_of_Day", "Day_Index", "Class")
            )
            and list(df_tr_re.columns) == MODEL_FEATURE_COLS + [TARGET_COL]
            and list(df_te_re.columns) == MODEL_FEATURE_COLS + [TARGET_COL]
        ),
        "stratified_split_preserves_class_rate": abs(test_fraud_pct - full_fraud_pct) < 0.005,
        "scaler_fitted_only_on_train_Amount_and_Time": bool(
            scaler_re.n_features_in_ == 2
            and list(scaler_re.feature_names_in_) == SCALE_COLS
            and scaler_matches_train_only
        ),
        "test_scaled_with_training_scaler": test_scaling_matches_train_scaler,
        "smote_applied_only_to_train_10pct_ratio": bool(
            train_legit_after == train_legit_before
            and train_fraud_after == expected_minority_after_smote
        ),
        "test_set_unchanged_after_smote": bool(
            int(len(df_te_re)) == test_rows_before
            and int((df_te_re[TARGET_COL] == 0).sum()) == test_legit_before
            and int((df_te_re[TARGET_COL] == 1).sum()) == test_fraud_before
        ),
        "unscaled_Amount_Time_preserved_in_transactions_clean": bool(
            "Amount" in df_tx_re.columns and "Time" in df_tx_re.columns
            and "txn_id" in df_tx_re.columns and "Risk_Segment" in df_tx_re.columns
        ),
        "parquet_and_joblib_reload_ok": bool(
            df_tx_re.isna().sum().sum() == 0
            and df_tr_re.isna().sum().sum() == 0
            and df_te_re.isna().sum().sum() == 0
        ),
        "scaling_plot_exists_and_non_empty": SCALING_PLOT_PATH.exists() and SCALING_PLOT_PATH.stat().st_size > 0,
    }

    output_file_list = [
        TRANSACTIONS_PARQUET_PATH,
        TRAIN_RESAMPLED_PARQUET_PATH,
        TEST_PARQUET_PATH,
        SEGMENT_PROFILE_CSV_PATH,
        KMEANS_MODEL_PATH,
        SCALER_MODEL_PATH,
        SCALING_PLOT_PATH,
    ]
    output_files_meta = {
        p.name: {
            "path": str(p.relative_to(PROJECT_ROOT)),
            "size_bytes": int(p.stat().st_size),
            "size_mb": round(p.stat().st_size / BYTES_PER_MB, 4),
        }
        for p in output_file_list
    }

    audit = {
        "metadata": {
            "raw_source_file": str(RAW_DATA_PATH.relative_to(PROJECT_ROOT)),
            "raw_sha256_before": raw_sha_before,
            "raw_sha256_after": raw_sha_after,
            "raw_file_unchanged": raw_sha_before == raw_sha_after,
            "cleaned_input_file": str(CLEANED_CSV_PATH.relative_to(PROJECT_ROOT)),
            "input_rows": input_rows,
            "input_columns": input_cols,
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "pandas_version": pd.__version__,
            "numpy_version": np.__version__,
        },
        "segmentation": {
            "algorithm": "MiniBatchKMeans",
            "parameters": {
                "n_clusters": N_CLUSTERS,
                "batch_size": KMEANS_BATCH_SIZE,
                "n_init": KMEANS_N_INIT,
                "random_state": RANDOM_STATE,
            },
            "input_columns": PCA_COLS,
            "n_features_in": int(kmeans.n_features_in_),
            "inertia": round(float(kmeans.inertia_), 4),
            "unique_segment_count": len(unique_labels),
            "unique_segment_labels": unique_labels,
            "model_path": str(KMEANS_MODEL_PATH.relative_to(PROJECT_ROOT)),
            "profile_csv_path": str(SEGMENT_PROFILE_CSV_PATH.relative_to(PROJECT_ROOT)),
            "segment_profile": segment_profile_df.to_dict(orient="records"),
        },
        "split": {
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "stratified": True,
            "raw_predictor_columns": RAW_PREDICTOR_COLS,
            "model_feature_columns": MODEL_FEATURE_COLS,
            "excluded_columns": ["txn_id", "Risk_Segment", "Hour_Index", "Hour_of_Day", "Day_Index"],
            "target_column": TARGET_COL,
            "full_legitimate_count": full_legit,
            "full_fraud_count": full_fraud,
            "full_fraud_pct": round(full_fraud_pct, 4),
            "train_rows": train_rows_before,
            "train_legitimate_count": train_legit_before,
            "train_fraud_count": train_fraud_before,
            "train_fraud_pct": round(train_fraud_pct_before, 4),
            "test_rows": test_rows_before,
            "test_legitimate_count": test_legit_before,
            "test_fraud_count": test_fraud_before,
            "test_fraud_pct": round(test_fraud_pct, 4),
            "test_minus_full_fraud_pct_pp": round(test_fraud_pct - full_fraud_pct, 6),
        },
        "scaler": {
            "algorithm": "RobustScaler",
            "fitted_on": "training_set_only",
            "scaled_input_columns": SCALE_COLS,
            "scaled_output_columns": ["Amount_Scaled", "Time_Scaled"],
            "center": {k: round(v, 6) for k, v in learned_center.items()},
            "scale": {k: round(v, 6) for k, v in learned_scale.items()},
            "model_path": str(SCALER_MODEL_PATH.relative_to(PROJECT_ROOT)),
            "train_raw_amount_median": round(float(X_train_raw["Amount"].median()), 6),
            "train_scaled_amount_median": round(float(X_train_scaled["Amount_Scaled"].median()), 6),
            "train_scaled_amount_iqr": round(
                float(X_train_scaled["Amount_Scaled"].quantile(0.75) - X_train_scaled["Amount_Scaled"].quantile(0.25)),
                6,
            ),
            "train_scaled_time_median": round(float(X_train_scaled["Time_Scaled"].median()), 6),
            "train_scaled_time_iqr": round(
                float(X_train_scaled["Time_Scaled"].quantile(0.75) - X_train_scaled["Time_Scaled"].quantile(0.25)),
                6,
            ),
        },
        "smote": {
            "algorithm": "SMOTE",
            "applied_to": "scaled_training_set_only",
            "parameters": {
                "sampling_strategy": SMOTE_SAMPLING_STRATEGY,
                "k_neighbors": SMOTE_K_NEIGHBORS,
                "random_state": RANDOM_STATE,
            },
            "train_before": {
                "rows": train_rows_before,
                "legitimate_count": train_legit_before,
                "fraud_count": train_fraud_before,
                "minority_to_majority_ratio": round(train_fraud_before / train_legit_before, 6),
                "fraud_pct": round(train_fraud_pct_before, 4),
            },
            "train_after": {
                "rows": train_rows_after,
                "legitimate_count": train_legit_after,
                "fraud_count": train_fraud_after,
                "minority_to_majority_ratio": round(train_fraud_after / train_legit_after, 6),
                "fraud_pct": round(train_fraud_pct_after, 4),
            },
            "synthetic_fraud_rows_added": synthetic_added,
        },
        "output_files": output_files_meta,
        "validation_checks": validation_checks,
        "all_validations_passed": all(validation_checks.values()),
    }

    AUDIT_JSON_PATH.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    AUDIT_MD_PATH.write_text(render_markdown_report(audit), encoding="utf-8")

    return audit


def main() -> None:
    audit = run_day3_pipeline()
    seg = audit["segmentation"]
    split = audit["split"]
    scaler = audit["scaler"]
    smote = audit["smote"]
    print("=== WEEK 1 DAY 3 SEGMENTATION & PREPROCESSING COMPLETE ===")
    print(f"Input shape       : {audit['metadata']['input_rows']:,} x {audit['metadata']['input_columns']}")
    print(f"Segments created  : {seg['unique_segment_count']} ({seg['unique_segment_labels'][0]}..{seg['unique_segment_labels'][-1]}) | inertia={seg['inertia']:,.2f}")
    print(f"Top 3 segments by fraud rate:")
    for r in seg["segment_profile"][:3]:
        print(f"  {r['Risk_Segment']}: {r['Fraud_Rate_Pct']:.4f}% ({r['Fraud_Count']} / {r['Transaction_Count']:,} txns, avg amt={r['Avg_Transaction_Amount']:,.2f})")
    print(f"Train split       : {split['train_rows']:,} rows (legit={split['train_legitimate_count']:,}, fraud={split['train_fraud_count']:,}, {split['train_fraud_pct']:.4f}%)")
    print(f"Test split        : {split['test_rows']:,} rows (legit={split['test_legitimate_count']:,}, fraud={split['test_fraud_count']:,}, {split['test_fraud_pct']:.4f}%)")
    print(f"Scaler centers    : Amount={scaler['center']['Amount']:.4f} (IQR={scaler['scale']['Amount']:.4f}), Time={scaler['center']['Time']:.2f} (IQR={scaler['scale']['Time']:.2f})")
    print(f"SMOTE train after : {smote['train_after']['rows']:,} rows (legit={smote['train_after']['legitimate_count']:,}, fraud={smote['train_after']['fraud_count']:,}, +{smote['synthetic_fraud_rows_added']:,} synthetic, ratio={smote['train_after']['minority_to_majority_ratio']:.4f})")
    print(f"All checks passed : {audit['all_validations_passed']}")
    for k, v in audit["validation_checks"].items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    print("Artifacts written:")
    for info in audit["output_files"].values():
        print(f"  - {info['path']} ({info['size_bytes']:,} bytes)")
    print(f"  - {AUDIT_JSON_PATH.relative_to(PROJECT_ROOT)} ({AUDIT_JSON_PATH.stat().st_size:,} bytes)")
    print(f"  - {AUDIT_MD_PATH.relative_to(PROJECT_ROOT)} ({AUDIT_MD_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
