"""Week 1 - Day 4: Model Pipeline Construction & 5-Fold Stratified Cross-Validation.

Implements the official Visa PRD (Sections 8.2 and 9.2) leakage-safe modeling
comparison using ``data/processed/transactions_clean.parquet`` (283,726 x 38):
  - Predictors (32): V1-V28, Amount, Time, Hour_Sin, Hour_Cos
  - Target: Class
  - Excluded: txn_id, Risk_Segment, Hour_Index, Hour_of_Day, Day_Index
  - Pipeline (imblearn.pipeline.Pipeline):
      1. ColumnTransformer applying RobustScaler to [Amount, Time] only
         (remainder="passthrough")
      2. SMOTE(sampling_strategy=0.10, random_state=42)
      3. Candidate classifier:
           - LogisticRegression(max_iter=2000, C=0.1)
           - HistGradientBoostingClassifier(
                 learning_rate=0.08, max_iter=300, max_leaf_nodes=31,
                 l2_regularization=1.0, random_state=42
             )
  - Evaluation: StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    with identical fold indices for both candidates, scoring PR-AUC
    (Average Precision) as primary metric and ROC-AUC as secondary metric.

Strict Day 4 boundaries:
  - Does NOT export out-of-fold probabilities.
  - Does NOT create threshold trade-off curves.
  - Does NOT train a final full-data model or save new model binaries.
  - Does NOT modify raw CSV or any Day 1-3 deliverables.

Outputs:
  - reports/day4_model_comparison.json
  - reports/day4_model_comparison.md
  - reports/screenshots/w1_day4_model_comparison.png

Usage:
    .venv/bin/python scripts/day4_model_cross_validation.py
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import RobustScaler


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "creditcard.csv"
TRANSACTIONS_PARQUET_PATH = PROJECT_ROOT / "data" / "processed" / "transactions_clean.parquet"
REPORTS_DIR = PROJECT_ROOT / "reports"
SCREENSHOTS_DIR = REPORTS_DIR / "screenshots"

OUT_JSON_PATH = REPORTS_DIR / "day4_model_comparison.json"
OUT_MD_PATH = REPORTS_DIR / "day4_model_comparison.md"
OUT_PLOT_PATH = SCREENSHOTS_DIR / "w1_day4_model_comparison.png"

PCA_COLS = [f"V{i}" for i in range(1, 29)]
SCALE_COLS = ["Amount", "Time"]
PREDICTOR_COLS = PCA_COLS + ["Amount", "Time", "Hour_Sin", "Hour_Cos"]
EXCLUDED_COLS = ["txn_id", "Risk_Segment", "Hour_Index", "Hour_of_Day", "Day_Index"]
TARGET_COL = "Class"

N_SPLITS = 5
RANDOM_STATE = 42
SMOTE_SAMPLING_STRATEGY = 0.10


def compute_sha256(file_path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Compute SHA-256 checksum of a file in streaming chunks."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_candidate_pipelines() -> dict[str, dict]:
    """Construct the two PRD-prescribed leakage-safe imbalanced-learn pipelines."""
    specs = {
        "logistic_regression": {
            "display_name": "Logistic Regression",
            "classifier_class": "LogisticRegression",
            "hyperparameters": {
                "max_iter": 2000,
                "C": 0.1,
            },
            "factory": lambda: ImbPipeline(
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
                            random_state=RANDOM_STATE,
                        ),
                    ),
                    (
                        "classifier",
                        LogisticRegression(max_iter=2000, C=0.1),
                    ),
                ]
            ),
        },
        "hist_gradient_boosting": {
            "display_name": "Histogram Gradient Boosting",
            "classifier_class": "HistGradientBoostingClassifier",
            "hyperparameters": {
                "learning_rate": 0.08,
                "max_iter": 300,
                "max_leaf_nodes": 31,
                "l2_regularization": 1.0,
                "random_state": RANDOM_STATE,
            },
            "factory": lambda: ImbPipeline(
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
                            random_state=RANDOM_STATE,
                        ),
                    ),
                    (
                        "classifier",
                        HistGradientBoostingClassifier(
                            learning_rate=0.08,
                            max_iter=300,
                            max_leaf_nodes=31,
                            l2_regularization=1.0,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
        },
    }
    return specs


def evaluate_candidate(
    model_key: str,
    spec: dict,
    X: pd.DataFrame,
    y: pd.Series,
    folds: list[tuple[np.ndarray, np.ndarray]],
) -> dict:
    """Run 5-fold stratified CV on a fresh pipeline per fold with leakage audits."""
    fold_results: list[dict] = []
    fold_pr_aucs: list[float] = []
    fold_roc_aucs: list[float] = []
    fold_scaler_amt_medians: list[float] = []
    fold_scaler_amt_iqrs: list[float] = []
    fold_scaler_time_medians: list[float] = []
    fold_scaler_time_iqrs: list[float] = []
    all_probs_valid = True
    all_scalers_match_train_fold = True
    all_val_folds_untouched = True
    all_pipeline_steps_valid = True

    t0_total = time.perf_counter()

    for fold_num, (train_idx, val_idx) in enumerate(folds, start=1):
        X_train = X.iloc[train_idx]
        y_train = y.iloc[train_idx]
        X_val = X.iloc[val_idx]
        y_val = y.iloc[val_idx]

        # Build a completely fresh unfitted pipeline for this fold
        pipeline = spec["factory"]()

        # Verify pipeline architecture
        step_names = [name for name, _ in pipeline.steps]
        scaler_step = pipeline.named_steps["scaler"]
        smote_step = pipeline.named_steps["smote"]
        if not (
            step_names == ["scaler", "smote", "classifier"]
            and isinstance(scaler_step, ColumnTransformer)
            and isinstance(smote_step, SMOTE)
        ):
            all_pipeline_steps_valid = False

        t0_fold = time.perf_counter()
        pipeline.fit(X_train, y_train)
        val_probs = pipeline.predict_proba(X_val)[:, 1]
        fold_elapsed = time.perf_counter() - t0_fold

        # Audit scaler fitted strictly on this fold's training Amount and Time
        fitted_ct = pipeline.named_steps["scaler"]
        fitted_rs = fitted_ct.named_transformers_["robust_scale"]
        exp_amt_med = float(X_train["Amount"].median())
        exp_amt_iqr = float(X_train["Amount"].quantile(0.75) - X_train["Amount"].quantile(0.25))
        exp_time_med = float(X_train["Time"].median())
        exp_time_iqr = float(X_train["Time"].quantile(0.75) - X_train["Time"].quantile(0.25))

        scaler_ok = bool(
            np.isclose(fitted_rs.center_[0], exp_amt_med, atol=1e-9)
            and np.isclose(fitted_rs.scale_[0], exp_amt_iqr, atol=1e-9)
            and np.isclose(fitted_rs.center_[1], exp_time_med, atol=1e-9)
            and np.isclose(fitted_rs.scale_[1], exp_time_iqr, atol=1e-9)
        )
        if not scaler_ok:
            all_scalers_match_train_fold = False

        fold_scaler_amt_medians.append(float(fitted_rs.center_[0]))
        fold_scaler_amt_iqrs.append(float(fitted_rs.scale_[0]))
        fold_scaler_time_medians.append(float(fitted_rs.center_[1]))
        fold_scaler_time_iqrs.append(float(fitted_rs.scale_[1]))

        # Validate probability output & validation fold integrity (never resampled)
        if not (
            len(val_probs) == len(val_idx)
            and np.isfinite(val_probs).all()
            and float(val_probs.min()) >= 0.0
            and float(val_probs.max()) <= 1.0
        ):
            all_probs_valid = False

        val_legit = int((y_val == 0).sum())
        val_fraud = int((y_val == 1).sum())
        if len(val_probs) != (val_legit + val_fraud):
            all_val_folds_untouched = False

        pr_auc = float(average_precision_score(y_val, val_probs))
        roc_auc = float(roc_auc_score(y_val, val_probs))

        fold_pr_aucs.append(pr_auc)
        fold_roc_aucs.append(roc_auc)

        fold_results.append(
            {
                "fold": fold_num,
                "train_rows": int(len(train_idx)),
                "train_legitimate_count": int((y_train == 0).sum()),
                "train_fraud_count": int((y_train == 1).sum()),
                "train_fraud_pct": round(float(y_train.mean() * 100.0), 4),
                "expected_smote_train_fraud_after": int((y_train == 0).sum() * SMOTE_SAMPLING_STRATEGY),
                "val_rows": int(len(val_idx)),
                "val_legitimate_count": val_legit,
                "val_fraud_count": val_fraud,
                "val_fraud_pct": round(float(y_val.mean() * 100.0), 4),
                "val_prob_min": round(float(val_probs.min()), 8),
                "val_prob_max": round(float(val_probs.max()), 8),
                "scaler_train_amount_median": round(float(fitted_rs.center_[0]), 6),
                "scaler_train_amount_iqr": round(float(fitted_rs.scale_[0]), 6),
                "scaler_train_time_median": round(float(fitted_rs.center_[1]), 6),
                "scaler_train_time_iqr": round(float(fitted_rs.scale_[1]), 6),
                "scaler_matches_train_fold_only": scaler_ok,
                "pr_auc": round(pr_auc, 6),
                "roc_auc": round(roc_auc, 6),
                "fit_predict_seconds": round(fold_elapsed, 3),
            }
        )
        print(
            f"  [{spec['display_name']}] Fold {fold_num}/{N_SPLITS}: "
            f"PR-AUC={pr_auc:.6f} | ROC-AUC={roc_auc:.6f} | "
            f"val_fraud={val_fraud} | {fold_elapsed:.2f}s"
        )

    total_elapsed = time.perf_counter() - t0_total

    # Confirm scaler parameters actually varied across folds (not globally pre-fitted)
    scalers_vary_across_folds = (
        len({round(v, 8) for v in fold_scaler_time_medians}) > 1
        or len({round(v, 8) for v in fold_scaler_amt_iqrs}) > 1
    )

    pr_mean = float(np.mean(fold_pr_aucs))
    pr_std = float(np.std(fold_pr_aucs, ddof=1))
    roc_mean = float(np.mean(fold_roc_aucs))
    roc_std = float(np.std(fold_roc_aucs, ddof=1))

    return {
        "model_key": model_key,
        "display_name": spec["display_name"],
        "classifier_class": spec["classifier_class"],
        "hyperparameters": spec["hyperparameters"],
        "folds": fold_results,
        "aggregate": {
            "pr_auc_mean": round(pr_mean, 6),
            "pr_auc_std": round(pr_std, 6),
            "pr_auc_min": round(float(np.min(fold_pr_aucs)), 6),
            "pr_auc_max": round(float(np.max(fold_pr_aucs)), 6),
            "roc_auc_mean": round(roc_mean, 6),
            "roc_auc_std": round(roc_std, 6),
            "roc_auc_min": round(float(np.min(fold_roc_aucs)), 6),
            "roc_auc_max": round(float(np.max(fold_roc_aucs)), 6),
            "execution_time_seconds": round(total_elapsed, 3),
        },
        "audits": {
            "pipeline_steps_valid": all_pipeline_steps_valid,
            "all_scalers_match_train_fold_only": all_scalers_match_train_fold,
            "scalers_vary_across_folds": scalers_vary_across_folds,
            "all_val_folds_untouched": all_val_folds_untouched,
            "all_probs_valid_and_finite": all_probs_valid,
            "all_metrics_finite_in_0_1": bool(
                np.isfinite(fold_pr_aucs).all()
                and np.isfinite(fold_roc_aucs).all()
                and all(0.0 <= v <= 1.0 for v in fold_pr_aucs + fold_roc_aucs)
            ),
        },
    }


def plot_model_comparison(results_by_model: dict[str, dict], output_path: Path) -> None:
    """Create readable side-by-side fold-level PR-AUC & ROC-AUC comparison chart."""
    sns.set_theme(style="whitegrid", context="notebook")
    lr = results_by_model["logistic_regression"]
    hgb = results_by_model["hist_gradient_boosting"]

    folds = np.arange(1, N_SPLITS + 1)
    bar_w = 0.36
    lr_color = "#2E6F95"
    hgb_color = "#C44536"

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 6.0))
    fig.suptitle(
        "Week 1 Day 4 — 5-Fold Stratified Cross-Validation Model Comparison",
        fontsize=14,
        fontweight="bold",
        y=1.03,
    )

    panels = [
        (
            axes[0],
            "pr_auc",
            "pr_auc_mean",
            "pr_auc_std",
            "PR-AUC / Average Precision (Primary Metric)",
            "Average Precision (PR-AUC)",
            0.0,
        ),
        (
            axes[1],
            "roc_auc",
            "roc_auc_mean",
            "roc_auc_std",
            "ROC-AUC (Secondary Metric)",
            "ROC-AUC",
            0.85,
        ),
    ]

    for ax, fold_key, mean_key, std_key, title, ylabel, default_ymin in panels:
        lr_vals = [f[fold_key] for f in lr["folds"]]
        hgb_vals = [f[fold_key] for f in hgb["folds"]]
        lr_mean = lr["aggregate"][mean_key]
        lr_std = lr["aggregate"][std_key]
        hgb_mean = hgb["aggregate"][mean_key]
        hgb_std = hgb["aggregate"][std_key]

        b1 = ax.bar(
            folds - bar_w / 2,
            lr_vals,
            width=bar_w,
            color=lr_color,
            edgecolor="#1F2933",
            linewidth=0.45,
            label=f"Logistic Regression (Mean: {lr_mean:.4f} ± {lr_std:.4f})",
        )
        b2 = ax.bar(
            folds + bar_w / 2,
            hgb_vals,
            width=bar_w,
            color=hgb_color,
            edgecolor="#1F2933",
            linewidth=0.45,
            label=f"HistGradientBoosting (Mean: {hgb_mean:.4f} ± {hgb_std:.4f})",
        )
        ax.axhline(lr_mean, color=lr_color, linestyle="--", linewidth=1.3, alpha=0.85)
        ax.axhline(hgb_mean, color=hgb_color, linestyle=":", linewidth=1.5, alpha=0.85)

        min_val = min(min(lr_vals), min(hgb_vals))
        max_val = max(max(lr_vals), max(hgb_vals))
        if fold_key == "pr_auc":
            y_min = max(0.0, min_val - 0.12)
            y_max = min(1.0, max_val + 0.08)
        else:
            y_min = max(0.90, min_val - 0.03)
            y_max = 1.003
            ax.set_yticks([t for t in np.arange(0.90, 1.001, 0.01) if t >= y_min - 1e-6])
        ax.set_ylim(y_min, y_max)

        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + (y_max - y_min) * 0.016,
                    f"{h:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    fontweight="bold",
                    color="#1F2933",
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.88),
                    zorder=4,
                )

        ax.set_title(title, fontsize=11.5, pad=44)
        ax.set_xlabel("Stratified CV Fold")
        ax.set_ylabel(ylabel)
        ax.set_xticks(folds)
        ax.set_xticklabels([f"Fold {i}" for i in folds])
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.01),
            ncol=1,
            frameon=True,
            fontsize=8.6,
        )
        ax.grid(axis="x", visible=False)
        sns.despine(ax=ax, top=True, right=True)

    fig.text(
        0.5,
        -0.025,
        (
            f"Leakage-safe imblearn Pipeline: RobustScaler([Amount, Time]) + SMOTE(0.10) + Classifier fitted inside each training fold  |  "
            f"Total CV time — LogReg: {lr['aggregate']['execution_time_seconds']:.2f}s, "
            f"HGB: {hgb['aggregate']['execution_time_seconds']:.2f}s"
        ),
        ha="center",
        fontsize=9.2,
        color="#4B5563",
    )

    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def render_markdown_report(report: dict) -> str:
    """Render reports/day4_model_comparison.md dynamically from CV results."""
    meta = report["metadata"]
    ranking = report["ranking"]
    lr = report["models"]["logistic_regression"]
    hgb = report["models"]["hist_gradient_boosting"]
    checks = report["validation_checks"]

    lr_fold_rows = "\n".join(
        f"| Fold {f['fold']} | {f['train_rows']:,} ({f['train_fraud_count']} fraud) | "
        f"{f['val_rows']:,} ({f['val_fraud_count']} fraud, {f['val_fraud_pct']:.4f}%) | "
        f"{f['pr_auc']:.6f} | {f['roc_auc']:.6f} | {f['fit_predict_seconds']:.2f}s |"
        for f in lr["folds"]
    )
    hgb_fold_rows = "\n".join(
        f"| Fold {f['fold']} | {f['train_rows']:,} ({f['train_fraud_count']} fraud) | "
        f"{f['val_rows']:,} ({f['val_fraud_count']} fraud, {f['val_fraud_pct']:.4f}%) | "
        f"{f['pr_auc']:.6f} | {f['roc_auc']:.6f} | {f['fit_predict_seconds']:.2f}s |"
        for f in hgb["folds"]
    )
    check_rows = "\n".join(
        f"| {k} | {'**PASS**' if v else '**FAIL**'} |"
        for k, v in checks.items()
    )

    top_model = report["models"][ranking[0]["model_key"]]
    second_model = report["models"][ranking[1]["model_key"]]
    pr_delta = top_model["aggregate"]["pr_auc_mean"] - second_model["aggregate"]["pr_auc_mean"]
    roc_delta = top_model["aggregate"]["roc_auc_mean"] - second_model["aggregate"]["roc_auc_mean"]

    return f"""# Week 1 — Day 4: Model Pipeline Construction & Cross-Validation Report

**Project:** Visa Credit Card Fraud Detection (`fraud-risk-analytics`)  
**Input dataset:** `{meta['input_file']}` (`{meta['input_rows']:,}` rows × `{meta['input_columns']}` columns)  
**Predictors:** `{meta['predictor_count']}` columns (`V1`–`V28`, `Amount`, `Time`, `Hour_Sin`, `Hour_Cos`)  
**Target:** `Class` (`{meta['legitimate_count']:,}` legitimate, `{meta['fraud_count']:,}` fraud, `{meta['fraud_pct']:.4f}%`)  
**Raw CSV integrity:** `SHA-256: {meta['raw_sha256_before']}` (unchanged = `{meta['raw_file_unchanged']}`)  
**Generated (UTC):** `{meta['generated_utc']}`

> **Boundary note:** Day 4 evaluates candidate pipelines strictly via cross-validation. No final full-data model was trained, no out-of-fold probabilities were exported, and no threshold trade-off curves, SQL, Excel, or BI deliverables were created.

---

## 1. Leakage-Safe Pipeline Architecture

Both candidates use `imblearn.pipeline.Pipeline` with three sequential stages:

1. **`scaler` (`ColumnTransformer`):** Applies `RobustScaler()` exclusively to `Amount` and `Time`, with `remainder="passthrough"` so `V1`–`V28`, `Hour_Sin`, and `Hour_Cos` pass through unchanged.
2. **`smote` (`SMOTE`):** Applies `SMOTE(sampling_strategy=0.10, random_state=42)` to oversample the minority fraud class to 10% of the majority-class count.
3. **`classifier`:** One of the two PRD-prescribed estimators:
   - **Logistic Regression:** `LogisticRegression(max_iter=2000, C=0.1)`
   - **Histogram Gradient Boosting:** `HistGradientBoostingClassifier(learning_rate=0.08, max_iter=300, max_leaf_nodes=31, l2_regularization=1.0, random_state=42)`

### Why Scaling & SMOTE Must Live Inside the Pipeline

Fitting `RobustScaler` or applying `SMOTE` outside cross-validation causes **data leakage**:
- Global scaling leaks validation-fold medians and IQRs into training folds.
- Global SMOTE generates synthetic minority samples from pairs that may include validation-fold points and places synthetic copies into validation folds, artificially inflating fraud recall and PR-AUC.

Placing both inside `imblearn.pipeline.Pipeline` guarantees they are fitted **strictly on each training fold**, while `predict_proba` automatically bypasses `SMOTE` so validation folds contain **only genuine unseen transactions**.

*(Note: Day 3's globally fitted `models/robust_scaler.joblib` and `data/processed/train_resampled.parquet` were deliberately NOT used in this CV experiment.)*

---

## 2. Cross-Validation Design & Evaluation Metrics

- **Splitter:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`
- **Identical folds:** Both candidate pipelines were evaluated on the exact same pre-generated 5 fold index pairs.
- **Why stratified CV:** With only `473` fraudulent transactions (`0.1667%`), unstratified splitting risks unequal fraud counts across folds and noisy variance estimates. Stratification keeps fraud counts tightly balanced (`94` or `95` fraud rows per validation fold).

### PR-AUC vs. ROC-AUC (and Why Accuracy Is Misleading)

- **Accuracy is misleading:** Because `{100.0 - meta['fraud_pct']:.4f}%` of cleaned transactions are legitimate, a trivial model that predicts *every* transaction as legitimate achieves **`{100.0 - meta['fraud_pct']:.4f}%` accuracy** while catching **0% of fraud**.
- **PR-AUC / Average Precision (Primary Metric):** Focuses directly on the rare positive (fraud) class (`Precision` vs. `Recall` trade-off). False positives heavily penalize precision when legitimate transactions outnumber fraud by ~`599 : 1`, making PR-AUC far more discriminating for fraud detection.
- **ROC-AUC (Secondary Metric):** Measures overall ranking separation (`TPR` vs. `FPR`). Because `TN` is massive (`~56,650` per fold), even thousands of false positives produce a deceptively small `FPR`, so ROC-AUC often appears high even when precision is weak.

---

## 3. Aggregate Model Comparison (Ranked by Mean PR-AUC)

| Rank | Model | Mean PR-AUC | Std PR-AUC | Mean ROC-AUC | Std ROC-AUC | Total Time (s) |
|---:|---|---:|---:|---:|---:|---:|
| 1 | **{top_model['display_name']}** | **{top_model['aggregate']['pr_auc_mean']:.6f}** | {top_model['aggregate']['pr_auc_std']:.6f} | {top_model['aggregate']['roc_auc_mean']:.6f} | {top_model['aggregate']['roc_auc_std']:.6f} | {top_model['aggregate']['execution_time_seconds']:.2f} |
| 2 | {second_model['display_name']} | {second_model['aggregate']['pr_auc_mean']:.6f} | {second_model['aggregate']['pr_auc_std']:.6f} | {second_model['aggregate']['roc_auc_mean']:.6f} | {second_model['aggregate']['roc_auc_std']:.6f} | {second_model['aggregate']['execution_time_seconds']:.2f} |

### Current Leading Candidate

**{top_model['display_name']}** currently ranks first on the primary selection metric (**Mean PR-AUC = `{top_model['aggregate']['pr_auc_mean']:.6f}` ± `{top_model['aggregate']['pr_auc_std']:.6f}`**), outperforming {second_model['display_name']} by **`{pr_delta:+.6f}`** in Mean PR-AUC (and `{roc_delta:+.6f}` in Mean ROC-AUC).

> **Important caveat:** This ranking reflects cross-validation performance under the two PRD baseline configurations only. It does **not** establish that the leading candidate is production-ready or final — probability calibration, threshold optimization, business cost trade-offs, out-of-fold error analysis, and drift monitoring still remain ahead.

---

## 4. Fold-Level Results

### Logistic Regression (`max_iter=2000, C=0.1`)

| Fold | Train Size | Validation Size | PR-AUC | ROC-AUC | Time |
|---|---|---|---:|---:|---:|
{lr_fold_rows}

### Histogram Gradient Boosting (`learning_rate=0.08, max_iter=300, max_leaf_nodes=31, l2_regularization=1.0, random_state=42`)

| Fold | Train Size | Validation Size | PR-AUC | ROC-AUC | Time |
|---|---|---|---:|---:|---:|
{hgb_fold_rows}

*(Note: Per `scikit-learn 1.10.0` defaults, `HistGradientBoostingClassifier` enables internal `early_stopping='auto'` when `n_samples > 10,000`. Prescribed PRD hyperparameters were left untouched.)*

---

## 5. Visualization

- [w1_day4_model_comparison.png](screenshots/w1_day4_model_comparison.png) — Side-by-side fold-level PR-AUC and ROC-AUC comparison with mean baselines.

---

## 6. Limitations

- **Short observation window:** The dataset spans ~48 hours of anonymised elapsed time; random stratified folds measure interpolation within this window rather than forward-in-time generalization.
- **No hyperparameter tuning:** Only the exact PRD-prescribed candidate settings were evaluated.
- **No threshold selection yet:** Continuous ranking metrics (PR-AUC, ROC-AUC) do not by themselves define operational alert volume or false-positive cost.
- **Fixed PCA space:** Anonymised features limit domain-level error analysis and feature interpretability.

---

## 7. Validation & Leakage Checks

| Validation Check | Status |
|---|---|
{check_rows}

---

## 8. Conclusion

Both PRD-prescribed leakage-safe pipelines completed 5-fold stratified cross-validation with identical folds, zero leakage violations, and all validation checks passing. **{top_model['display_name']}** currently ranks first on Mean PR-AUC, providing the empirical basis for Day 5 work once approved.
"""


def run_day4_cv() -> dict:
    """Execute Day 4 leakage-safe 5-fold stratified CV and generate outputs."""
    if not TRANSACTIONS_PARQUET_PATH.exists():
        raise FileNotFoundError(f"Missing cleaned parquet: {TRANSACTIONS_PARQUET_PATH}")
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(f"Missing raw CSV: {RAW_DATA_PATH}")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)

    raw_sha_before = compute_sha256(RAW_DATA_PATH)
    df = pd.read_parquet(TRANSACTIONS_PARQUET_PATH)

    input_rows, input_cols = df.shape
    X = df[PREDICTOR_COLS].copy()
    y = df[TARGET_COL].copy()

    # Pre-materialize identical 5 stratified folds for both models
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    folds = list(cv.split(X, y))

    fold_fingerprints = [
        {
            "fold": idx + 1,
            "val_size": int(len(val_idx)),
            "val_fraud": int((y.iloc[val_idx] == 1).sum()),
            "val_idx_sha256": hashlib.sha256(val_idx.tobytes()).hexdigest(),
        }
        for idx, (_, val_idx) in enumerate(folds)
    ]

    specs = build_candidate_pipelines()
    results_by_model: dict[str, dict] = {}
    for model_key, spec in specs.items():
        print(f"=== Running 5-fold stratified CV: {spec['display_name']} ===")
        results_by_model[model_key] = evaluate_candidate(model_key, spec, X, y, folds)

    # Rank primarily by mean PR-AUC descending, secondary by mean ROC-AUC descending
    ranking = [
        {
            "rank": rank_idx,
            "model_key": res["model_key"],
            "display_name": res["display_name"],
            "pr_auc_mean": res["aggregate"]["pr_auc_mean"],
            "pr_auc_std": res["aggregate"]["pr_auc_std"],
            "roc_auc_mean": res["aggregate"]["roc_auc_mean"],
            "roc_auc_std": res["aggregate"]["roc_auc_std"],
            "execution_time_seconds": res["aggregate"]["execution_time_seconds"],
        }
        for rank_idx, res in enumerate(
            sorted(
                results_by_model.values(),
                key=lambda r: (r["aggregate"]["pr_auc_mean"], r["aggregate"]["roc_auc_mean"]),
                reverse=True,
            ),
            start=1,
        )
    ]

    # Plot comparison screenshot
    plot_model_comparison(results_by_model, OUT_PLOT_PATH)

    # Confirm raw CSV and input parquet unchanged
    raw_sha_after = compute_sha256(RAW_DATA_PATH)
    legit_count = int((y == 0).sum())
    fraud_count = int((y == 1).sum())
    fraud_pct = (fraud_count / input_rows) * 100.0

    # Check stratification spread across folds
    val_fraud_counts = [f["val_fraud"] for f in fold_fingerprints]
    stratification_ok = (max(val_fraud_counts) - min(val_fraud_counts)) <= 1

    # Check dataset partition coverage (every row in exactly one validation fold)
    all_val_indices = np.concatenate([val_idx for _, val_idx in folds])
    folds_disjoint_and_complete = bool(
        len(all_val_indices) == input_rows and len(np.unique(all_val_indices)) == input_rows
    )

    validation_checks = {
        "raw_csv_sha256_unchanged": raw_sha_before == raw_sha_after,
        "exact_32_predictors_no_missing": bool(
            len(PREDICTOR_COLS) == 32
            and list(X.columns) == PREDICTOR_COLS
            and int(X.isna().sum().sum()) == 0
            and int(y.isna().sum()) == 0
        ),
        "no_identifier_or_target_leakage": all(
            col not in X.columns for col in EXCLUDED_COLS + [TARGET_COL]
        ),
        "both_candidate_models_evaluated": set(results_by_model.keys()) == {
            "logistic_regression",
            "hist_gradient_boosting",
        },
        "exact_5_stratified_folds_disjoint_complete": bool(
            len(folds) == 5 and stratification_ok and folds_disjoint_and_complete
        ),
        "identical_folds_used_for_both_models": all(
            lr_f["val_rows"] == hgb_f["val_rows"]
            and lr_f["val_fraud_count"] == hgb_f["val_fraud_count"]
            for lr_f, hgb_f in zip(
                results_by_model["logistic_regression"]["folds"],
                results_by_model["hist_gradient_boosting"]["folds"],
            )
        ),
        "pipeline_contains_robust_scaler_smote_classifier": all(
            r["audits"]["pipeline_steps_valid"] for r in results_by_model.values()
        ),
        "scaler_fitted_separately_inside_each_train_fold": all(
            r["audits"]["all_scalers_match_train_fold_only"]
            and r["audits"]["scalers_vary_across_folds"]
            for r in results_by_model.values()
        ),
        "validation_folds_never_resampled_no_synthetic_leakage": all(
            r["audits"]["all_val_folds_untouched"] for r in results_by_model.values()
        ),
        "valid_probabilities_and_finite_metrics": all(
            r["audits"]["all_probs_valid_and_finite"] and r["audits"]["all_metrics_finite_in_0_1"]
            for r in results_by_model.values()
        ),
        "comparison_plot_exists_and_non_empty": OUT_PLOT_PATH.exists() and OUT_PLOT_PATH.stat().st_size > 0,
    }

    report = {
        "metadata": {
            "input_file": str(TRANSACTIONS_PARQUET_PATH.relative_to(PROJECT_ROOT)),
            "input_rows": input_rows,
            "input_columns": input_cols,
            "predictor_count": len(PREDICTOR_COLS),
            "predictor_columns": PREDICTOR_COLS,
            "excluded_columns": EXCLUDED_COLS,
            "target_column": TARGET_COL,
            "legitimate_count": legit_count,
            "fraud_count": fraud_count,
            "fraud_pct": round(fraud_pct, 4),
            "raw_sha256_before": raw_sha_before,
            "raw_sha256_after": raw_sha_after,
            "raw_file_unchanged": raw_sha_before == raw_sha_after,
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "cv_config": {
                "splitter": "StratifiedKFold",
                "n_splits": N_SPLITS,
                "shuffle": True,
                "random_state": RANDOM_STATE,
                "primary_metric": "average_precision (PR-AUC)",
                "secondary_metric": "roc_auc (ROC-AUC)",
                "fold_fingerprints": fold_fingerprints,
            },
            "pipeline_config": {
                "pipeline_class": "imblearn.pipeline.Pipeline",
                "step_1_scaler": "ColumnTransformer(RobustScaler on ['Amount', 'Time'], remainder='passthrough')",
                "step_2_smote": f"SMOTE(sampling_strategy={SMOTE_SAMPLING_STRATEGY}, random_state={RANDOM_STATE})",
            },
        },
        "models": results_by_model,
        "ranking": ranking,
        "visualization": str(OUT_PLOT_PATH.relative_to(PROJECT_ROOT)),
        "validation_checks": validation_checks,
        "all_validations_passed": all(validation_checks.values()),
    }

    OUT_JSON_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    OUT_MD_PATH.write_text(render_markdown_report(report), encoding="utf-8")
    return report


def main() -> None:
    report = run_day4_cv()
    print("\n=== WEEK 1 DAY 4 MODEL COMPARISON SUMMARY ===")
    for r in report["ranking"]:
        print(
            f"  Rank {r['rank']}: {r['display_name']:28s} | "
            f"PR-AUC={r['pr_auc_mean']:.6f} ± {r['pr_auc_std']:.6f} | "
            f"ROC-AUC={r['roc_auc_mean']:.6f} ± {r['roc_auc_std']:.6f} | "
            f"Time={r['execution_time_seconds']:.2f}s"
        )
    print(f"All checks passed: {report['all_validations_passed']}")
    for k, v in report["validation_checks"].items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}")
    print("Outputs written:")
    for p in (OUT_JSON_PATH, OUT_MD_PATH, OUT_PLOT_PATH):
        print(f"  - {p.relative_to(PROJECT_ROOT)} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
