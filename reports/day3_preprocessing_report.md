# Week 1 — Day 3: Behavioural Risk Segmentation & Training-Data Preparation Report

**Project:** Visa Credit Card Fraud Detection (`fraud-risk-analytics`)  
**Input dataset:** `data/processed/creditcard_cleaned.csv` (`283,726` rows × `37` columns)  
**Raw CSV integrity:** `data/raw/creditcard.csv` (`SHA-256: 76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`, unchanged = `True`)  
**Generated (UTC):** `2026-12-27T04:51:11.058054+00:00`

> **Boundary note:** No predictive models were trained, no cross-validation or threshold curves were generated, and no SQL/BI/deployment components were started.

---

## 1. Behavioural Risk Segmentation (`MiniBatchKMeans`)

Per PRD Section 5.3, `MiniBatchKMeans` was fitted strictly on anonymised PCA components `V1`–`V28` (excluding `Class`, `Amount`, `Time`, `txn_id`, and all engineered time features).

| Parameter | Value |
|---|---|
| Algorithm | `MiniBatchKMeans` |
| `n_clusters` | `20` |
| `batch_size` | `4096` |
| `n_init` | `10` |
| `random_state` | `42` |
| Input columns (`n_features_in_`) | `V1`–`V28` (`28` columns) |
| Final inertia | `4,916,097.20` |
| Unique labels assigned | `20` (`BRS-01` to `BRS-20`) |
| Model artifact | `models/segment_kmeans.joblib` |

> **Interpretation caveat:** These 20 segments (`BRS-01`–`BRS-20`) represent behavioural groupings derived strictly from anonymised PCA transaction components. No customer or merchant identities are inferred or assigned.

### Segment Profile (Sorted by Fraud Rate Descending)

| `Risk_Segment` | Transactions | Fraud | Legitimate | Fraud Rate (%) | Avg Amount | Total Fraud Amount |
|---|---:|---:|---:|---:|---:|---:|
| `BRS-11` | 2,266 | 69 | 2,197 | 3.0450% | 25.17 | 6,240.29 |
| `BRS-17` | 1,575 | 23 | 1,552 | 1.4603% | 107.34 | 463.05 |
| `BRS-03` | 7,035 | 101 | 6,934 | 1.4357% | 44.87 | 11,788.58 |
| `BRS-13` | 18,583 | 102 | 18,481 | 0.5489% | 35.37 | 5,493.40 |
| `BRS-08` | 9,408 | 38 | 9,370 | 0.4039% | 60.88 | 4,798.61 |
| `BRS-14` | 4,154 | 15 | 4,139 | 0.3611% | 173.56 | 2,982.09 |
| `BRS-16` | 2,829 | 10 | 2,819 | 0.3535% | 1,703.18 | 12,503.58 |
| `BRS-06` | 5,848 | 11 | 5,837 | 0.1881% | 50.92 | 183.58 |
| `BRS-20` | 23,204 | 39 | 23,165 | 0.1681% | 63.64 | 5,723.27 |
| `BRS-01` | 29,814 | 27 | 29,787 | 0.0906% | 42.53 | 3,535.83 |
| `BRS-18` | 11,102 | 10 | 11,092 | 0.0901% | 50.64 | 539.56 |
| `BRS-05` | 38,829 | 13 | 38,816 | 0.0335% | 56.11 | 2,225.16 |
| `BRS-12` | 7,949 | 2 | 7,947 | 0.0252% | 86.67 | 723.22 |
| `BRS-10` | 30,022 | 5 | 30,017 | 0.0167% | 53.47 | 39.57 |
| `BRS-15` | 13,501 | 2 | 13,499 | 0.0148% | 86.14 | 54.85 |
| `BRS-09` | 21,945 | 3 | 21,942 | 0.0137% | 112.03 | 81.80 |
| `BRS-19` | 22,208 | 2 | 22,206 | 0.0090% | 101.02 | 117.96 |
| `BRS-02` | 16,575 | 1 | 16,574 | 0.0060% | 148.96 | 1,096.99 |
| `BRS-04` | 394 | 0 | 394 | 0.0000% | 927.11 | 0.00 |
| `BRS-07` | 16,485 | 0 | 16,485 | 0.0000% | 61.51 | 0.00 |

---

## 2. Stratified Train / Test Split

Per PRD Section 8.2, the split was executed **before** fitting any scaler or applying SMOTE.

- **Predictor columns (32):** `V1`–`V28`, `Amount`, `Time`, `Hour_Sin`, `Hour_Cos` (scaled versions replace raw `Amount` and `Time` in saved model tables).
- **Target column:** `Class`
- **Excluded identifiers/non-predictors:** `txn_id`, `Risk_Segment`, `Hour_Index`, `Hour_of_Day`, `Day_Index`
- **Split configuration:** `train_test_split(test_size=0.20, stratify=y, random_state=42)`

| Partition | Rows | Legitimate (`0`) | Fraud (`1`) | Fraud Rate (%) |
|---|---:|---:|---:|---:|
| Full cleaned dataset | 283,726 | 283,253 | 473 | 0.1667% |
| Training set (80%) | 226,980 | 226,602 | 378 | 0.1665% |
| Test set (20%) | 56,746 | 56,651 | 95 | 0.1674% |

- Difference between test and full fraud rate: `+0.000703` percentage points.

---

## 3. Feature Scaling (`RobustScaler`)

Per PRD Section 9.1, `RobustScaler` was fitted **only** on the training partition's `Amount` and `Time` columns, then applied to transform both training and test partitions without data leakage.

| Column | Learned Training Median (`center_`) | Learned Training IQR (`scale_`) | Output Column |
|---|---:|---:|---|
| `Amount` | `22.080000` | `72.160000` | `Amount_Scaled` |
| `Time` | `84816.000000` | `85122.500000` | `Time_Scaled` |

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
| Train **before** SMOTE | 226,980 | 226,602 | 378 | 0.0017 | 0.1665% |
| Train **after** SMOTE | 249,262 | 226,602 | 22,660 | 0.1000 | 9.0908% |
| Test (untouched) | 56,746 | 56,651 | 95 | 0.0017 | 0.1674% |

- Synthetic fraudulent rows generated in training set: **`22,282`**

---

## 5. Output Artifacts & File Sizes

| File | Size |
|---|---:|
| `data/processed/transactions_clean.parquet` | 73,939,928 bytes (70.51 MB) |
| `data/processed/train_resampled.parquet` | 66,066,240 bytes (63.01 MB) |
| `data/processed/test.parquet` | 16,443,783 bytes (15.68 MB) |
| `data/processed/segment_profile.csv` | 931 bytes (0.00 MB) |
| `models/segment_kmeans.joblib` | 1,140,916 bytes (1.09 MB) |
| `models/robust_scaler.joblib` | 808 bytes (0.00 MB) |
| `reports/screenshots/w1_day3_amount_scaling.png` | 147,599 bytes (0.14 MB) |

---

## 6. Validation Checks

| Validation Check | Status |
|---|---|
| raw_csv_sha256_unchanged | **PASS** |
| cleaned_row_count_283726 | **PASS** |
| every_transaction_has_single_valid_segment | **PASS** |
| exact_20_segments_BRS01_to_BRS20 | **PASS** |
| kmeans_fitted_only_on_V1_to_V28 | **PASS** |
| predictors_exclude_txn_id_Risk_Segment_and_raw_Amount_Time | **PASS** |
| stratified_split_preserves_class_rate | **PASS** |
| scaler_fitted_only_on_train_Amount_and_Time | **PASS** |
| test_scaled_with_training_scaler | **PASS** |
| smote_applied_only_to_train_10pct_ratio | **PASS** |
| test_set_unchanged_after_smote | **PASS** |
| unscaled_Amount_Time_preserved_in_transactions_clean | **PASS** |
| parquet_and_joblib_reload_ok | **PASS** |
| scaling_plot_exists_and_non_empty | **PASS** |

## 7. Conclusion

Week 1 Day 3 segmentation and leakage-free training-data preparation completed with all validation checks passing. The repository now holds Parquet-backed cleaned transactions (`transactions_clean.parquet`), scaled & resampled training data (`train_resampled.parquet`), untouched scaled test data (`test.parquet`), the segment risk profile (`segment_profile.csv`), and persisted `segment_kmeans.joblib` / `robust_scaler.joblib` artifacts — ready for Week 2 modeling once approved.
