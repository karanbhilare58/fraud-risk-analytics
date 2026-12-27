# Week 1 — Day 4: Model Pipeline Construction & Cross-Validation Report

**Project:** Visa Credit Card Fraud Detection (`fraud-risk-analytics`)  
**Input dataset:** `data/processed/transactions_clean.parquet` (`283,726` rows × `38` columns)  
**Predictors:** `32` columns (`V1`–`V28`, `Amount`, `Time`, `Hour_Sin`, `Hour_Cos`)  
**Target:** `Class` (`283,253` legitimate, `473` fraud, `0.1667%`)  
**Raw CSV integrity:** `SHA-256: 76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89` (unchanged = `True`)  
**Generated (UTC):** `2026-12-27T05:00:12.075664+00:00`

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

- **Accuracy is misleading:** Because `99.8333%` of cleaned transactions are legitimate, a trivial model that predicts *every* transaction as legitimate achieves **`99.8333%` accuracy** while catching **0% of fraud**.
- **PR-AUC / Average Precision (Primary Metric):** Focuses directly on the rare positive (fraud) class (`Precision` vs. `Recall` trade-off). False positives heavily penalize precision when legitimate transactions outnumber fraud by ~`599 : 1`, making PR-AUC far more discriminating for fraud detection.
- **ROC-AUC (Secondary Metric):** Measures overall ranking separation (`TPR` vs. `FPR`). Because `TN` is massive (`~56,650` per fold), even thousands of false positives produce a deceptively small `FPR`, so ROC-AUC often appears high even when precision is weak.

---

## 3. Aggregate Model Comparison (Ranked by Mean PR-AUC)

| Rank | Model | Mean PR-AUC | Std PR-AUC | Mean ROC-AUC | Std ROC-AUC | Total Time (s) |
|---:|---|---:|---:|---:|---:|---:|
| 1 | **Histogram Gradient Boosting** | **0.848336** | 0.018119 | 0.983161 | 0.004506 | 52.11 |
| 2 | Logistic Regression | 0.741749 | 0.023260 | 0.978185 | 0.004001 | 22.20 |

### Current Leading Candidate

**Histogram Gradient Boosting** currently ranks first on the primary selection metric (**Mean PR-AUC = `0.848336` ± `0.018119`**), outperforming Logistic Regression by **`+0.106587`** in Mean PR-AUC (and `+0.004976` in Mean ROC-AUC).

> **Important caveat:** This ranking reflects cross-validation performance under the two PRD baseline configurations only. It does **not** establish that the leading candidate is production-ready or final — probability calibration, threshold optimization, business cost trade-offs, out-of-fold error analysis, and drift monitoring still remain ahead.

---

## 4. Fold-Level Results

### Logistic Regression (`max_iter=2000, C=0.1`)

| Fold | Train Size | Validation Size | PR-AUC | ROC-AUC | Time |
|---|---|---|---:|---:|---:|
| Fold 1 | 226,980 (378 fraud) | 56,746 (95 fraud, 0.1674%) | 0.778537 | 0.980048 | 3.56s |
| Fold 2 | 226,981 (379 fraud) | 56,745 (94 fraud, 0.1657%) | 0.742917 | 0.976366 | 3.99s |
| Fold 3 | 226,981 (379 fraud) | 56,745 (94 fraud, 0.1657%) | 0.714296 | 0.982946 | 3.86s |
| Fold 4 | 226,981 (378 fraud) | 56,745 (95 fraud, 0.1674%) | 0.735992 | 0.972388 | 4.90s |
| Fold 5 | 226,981 (378 fraud) | 56,745 (95 fraud, 0.1674%) | 0.737004 | 0.979177 | 4.23s |

### Histogram Gradient Boosting (`learning_rate=0.08, max_iter=300, max_leaf_nodes=31, l2_regularization=1.0, random_state=42`)

| Fold | Train Size | Validation Size | PR-AUC | ROC-AUC | Time |
|---|---|---|---:|---:|---:|
| Fold 1 | 226,980 (378 fraud) | 56,746 (95 fraud, 0.1674%) | 0.830206 | 0.988850 | 10.12s |
| Fold 2 | 226,981 (379 fraud) | 56,745 (94 fraud, 0.1657%) | 0.864185 | 0.984477 | 9.98s |
| Fold 3 | 226,981 (379 fraud) | 56,745 (94 fraud, 0.1657%) | 0.832901 | 0.982378 | 11.04s |
| Fold 4 | 226,981 (378 fraud) | 56,745 (95 fraud, 0.1674%) | 0.844191 | 0.976366 | 10.10s |
| Fold 5 | 226,981 (378 fraud) | 56,745 (95 fraud, 0.1674%) | 0.870197 | 0.983734 | 9.40s |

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
| raw_csv_sha256_unchanged | **PASS** |
| exact_32_predictors_no_missing | **PASS** |
| no_identifier_or_target_leakage | **PASS** |
| both_candidate_models_evaluated | **PASS** |
| exact_5_stratified_folds_disjoint_complete | **PASS** |
| identical_folds_used_for_both_models | **PASS** |
| pipeline_contains_robust_scaler_smote_classifier | **PASS** |
| scaler_fitted_separately_inside_each_train_fold | **PASS** |
| validation_folds_never_resampled_no_synthetic_leakage | **PASS** |
| valid_probabilities_and_finite_metrics | **PASS** |
| comparison_plot_exists_and_non_empty | **PASS** |

---

## 8. Conclusion

Both PRD-prescribed leakage-safe pipelines completed 5-fold stratified cross-validation with identical folds, zero leakage violations, and all validation checks passing. **Histogram Gradient Boosting** currently ranks first on Mean PR-AUC, providing the empirical basis for Day 5 work once approved.
