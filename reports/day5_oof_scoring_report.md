# Week 1 — Day 5: OOF Fraud Scoring, Threshold Analysis & Final Exports Report

**Project:** Visa Credit Card Fraud Detection (`fraud-risk-analytics`)  
**Winning Candidate (from Day 4):** Histogram Gradient Boosting (`HistGradientBoostingClassifier`)  
**Input dataset:** `data/processed/transactions_clean.parquet` (`283,726` rows × `38` columns)  
**Raw CSV integrity:** `SHA-256: 76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89` (unchanged = `True`)  
**Generated (UTC):** `2026-12-28T05:36:35.434012+00:00`

---

## 1. Golden Numbers (Cleaned Dataset Baseline)

| Metric | Value |
|---|---:|
| Total original transactions | **283,726** |
| Legitimate transactions (`Class = 0`) | **283,253** |
| Fraudulent transactions (`Class = 1`) | **473** |
| Overall fraud rate | **0.1667%** |
| Total transaction amount | **25,102,001.68** |
| Total fraud loss (`sum(Amount)` where `Class = 1`) | **58,591.39** |

---

## 2. Out-of-Fold (OOF) Evaluation

Using `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` and the exact PRD pipeline (`ColumnTransformer(RobustScaler on [Amount, Time])` → `SMOTE(sampling_strategy=0.10, k_neighbors=5, random_state=42)` → `HistGradientBoostingClassifier(learning_rate=0.08, max_iter=300, max_leaf_nodes=31, l2_regularization=1.0, random_state=42)`), every original transaction received a strictly out-of-fold probability.

### Pooled OOF vs. Mean Fold Metrics

| Evaluation Type | PR-AUC (Average Precision) | ROC-AUC |
|---|---:|---:|
| **Pooled OOF** (all `283,726` rows ranked together) | **0.847466** | **0.983094** |
| Mean across 5 folds (± std) | 0.848336 ± 0.018119 | 0.983161 ± 0.004506 |
| Day 4 recorded Mean fold (± std) | 0.848336 ± 0.018119 | 0.983161 ± 0.004506 |

> **Why pooled OOF differs from mean fold:** Mean fold metrics average five separate within-fold rankings (each with 94–95 fraud cases). Pooled OOF combines all five held-out prediction vectors into one global ranking of `283,726` rows (`473` fraud cases) — providing the exact global input needed for threshold analysis and BI exports without in-sample leakage.

### Fold-Level OOF Metrics

| Fold | Val Rows | Val Fraud | PR-AUC | ROC-AUC | Fit+Predict Time |
|---|---:|---:|---:|---:|---:|
| Fold 1 | 56,746 | 95 | 0.830206 | 0.988850 | 12.30s |
| Fold 2 | 56,745 | 94 | 0.864185 | 0.984477 | 13.92s |
| Fold 3 | 56,745 | 94 | 0.832901 | 0.982378 | 12.76s |
| Fold 4 | 56,745 | 95 | 0.844191 | 0.976366 | 12.66s |
| Fold 5 | 56,745 | 95 | 0.870197 | 0.983734 | 12.75s |

---

## 3. Threshold Trade-Off Analysis (`0.00` to `1.00`, step `0.01`)

Full 101-row export: `data/processed/threshold_curve.csv`  
Visualization: [w1_day5_threshold_tradeoff.png](screenshots/w1_day5_threshold_tradeoff.png)

### Key Decision Thresholds (`0.10`, `0.30`, `0.50`, `0.70`, `0.90`)

| Threshold | Flagged | TP | FP | FN | TN | Precision | Recall | FPR | Prevented Loss | Missed Loss |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.10` | 502 | 400 | 102 | 73 | 283,151 | 0.7968 | 0.8457 | 0.00036 | 44,101.34 | 14,490.05 |
| `0.30` | 446 | 394 | 52 | 79 | 283,201 | 0.8834 | 0.8330 | 0.00018 | 43,995.23 | 14,596.16 |
| `0.50` | 426 | 386 | 40 | 87 | 283,213 | 0.9061 | 0.8161 | 0.00014 | 42,701.43 | 15,889.96 |
| `0.70` | 411 | 382 | 29 | 91 | 283,224 | 0.9294 | 0.8076 | 0.00010 | 42,669.48 | 15,921.91 |
| `0.90` | 388 | 369 | 19 | 104 | 283,234 | 0.9510 | 0.7801 | 0.00007 | 40,598.36 | 17,993.03 |

- At every one of the `101` thresholds: `TP + FP + FN + TN = 283,726` and `prevented_loss + missed_loss = 58,591.39` (exact reconciliation verified).

---

## 4. Behavioural Risk Segment Profile (20 BRS Segments)

Full export (sorted by `fraud_loss` descending): `data/processed/segment_profile.csv`  
Visualization: [w1_day5_segment_risk_profile.png](screenshots/w1_day5_segment_risk_profile.png)  
Tier rules: **High** (`risk_lift >= 3.0`), **Medium** (`1.0 <= risk_lift < 3.0`), **Low** (`risk_lift < 1.0`).

> **Note on risk dimensions:** Fraud **count** (volume of incidents), fraud **rate** (likelihood per transaction), and fraud **loss** (monetary impact combining frequency and ticket size) represent distinct risk dimensions. Operational prioritization requires reviewing all three views together rather than treating any single ranking as interchangeable.

### Top 3 Segments by Fraud Count (Incident Volume)

| Segment | Transactions | Fraud Count |
|---|---:|---:|
| `BRS-13` | 18,583 | 102 |
| `BRS-03` | 7,035 | 101 |
| `BRS-11` | 2,266 | 69 |

### Top 3 Segments by Fraud Rate (Frequency)

| `risk_segment` | Txns | Fraud | Fraud Rate | Risk Lift | Fraud Loss | Risk Tier |
|---|---:|---:|---:|---:|---:|---|
| `BRS-11` | 2,266 | 69 | 3.0450% | 18.27× | 6,240.29 | **High** |
| `BRS-17` | 1,575 | 23 | 1.4603% | 8.76× | 463.05 | **High** |
| `BRS-03` | 7,035 | 101 | 1.4357% | 8.61× | 11,788.58 | **High** |

### Top 3 Segments by Fraud Loss (Monetary Impact)

| `risk_segment` | Txns | Fraud | Fraud Loss | Avg Amt | Fraud Rate | Risk Tier |
|---|---:|---:|---:|---:|---:|---|
| `BRS-16` | 2,829 | 10 | 12,503.58 | 1,703.18 | 0.3535% | **Medium** |
| `BRS-03` | 7,035 | 101 | 11,788.58 | 44.87 | 1.4357% | **High** |
| `BRS-11` | 2,266 | 69 | 6,240.29 | 25.17 | 3.0450% | **High** |

### Complete 20-Segment Table (Sorted by `fraud_loss` Descending)

| `risk_segment` | Txns | Fraud | Total Amount | Avg Amount | Fraud Loss | Avg OOF Prob | Fraud Rate | Risk Lift | Risk Tier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `BRS-16` | 2,829 | 10 | 4,818,307.02 | 1,703.18 | 12,503.58 | 0.003955 | 0.3535% | 2.1203× | **Medium** |
| `BRS-03` | 7,035 | 101 | 315,673.60 | 44.87 | 11,788.58 | 0.014902 | 1.4357% | 8.6118× | **High** |
| `BRS-11` | 2,266 | 69 | 57,028.38 | 25.17 | 6,240.29 | 0.031729 | 3.0450% | 18.2653× | **High** |
| `BRS-20` | 23,204 | 39 | 1,476,762.06 | 63.64 | 5,723.27 | 0.001434 | 0.1681% | 1.0082× | **Medium** |
| `BRS-13` | 18,583 | 102 | 657,346.35 | 35.37 | 5,493.40 | 0.005385 | 0.5489% | 3.2925× | **High** |
| `BRS-08` | 9,408 | 38 | 572,788.87 | 60.88 | 4,798.61 | 0.003394 | 0.4039% | 2.4228× | **Medium** |
| `BRS-01` | 29,814 | 27 | 1,267,942.85 | 42.53 | 3,535.83 | 0.000750 | 0.0906% | 0.5432× | **Low** |
| `BRS-14` | 4,154 | 15 | 720,955.84 | 173.56 | 2,982.09 | 0.002783 | 0.3611% | 2.1660× | **Medium** |
| `BRS-05` | 38,829 | 13 | 2,178,770.08 | 56.11 | 2,225.16 | 0.000220 | 0.0335% | 0.2008× | **Low** |
| `BRS-02` | 16,575 | 1 | 2,469,076.21 | 148.96 | 1,096.99 | 0.000020 | 0.0060% | 0.0362× | **Low** |
| `BRS-12` | 7,949 | 2 | 688,934.31 | 86.67 | 723.22 | 0.000260 | 0.0252% | 0.1509× | **Low** |
| `BRS-18` | 11,102 | 10 | 562,180.51 | 50.64 | 539.56 | 0.000890 | 0.0901% | 0.5403× | **Low** |
| `BRS-17` | 1,575 | 23 | 169,053.13 | 107.34 | 463.05 | 0.012692 | 1.4603% | 8.7596× | **High** |
| `BRS-06` | 5,848 | 11 | 297,777.02 | 50.92 | 183.58 | 0.002181 | 0.1881% | 1.1283× | **Medium** |
| `BRS-19` | 22,208 | 2 | 2,243,352.88 | 101.02 | 117.96 | 0.000085 | 0.0090% | 0.0540× | **Low** |
| `BRS-09` | 21,945 | 3 | 2,458,524.96 | 112.03 | 81.80 | 0.000058 | 0.0137% | 0.0820× | **Low** |
| `BRS-15` | 13,501 | 2 | 1,163,038.34 | 86.14 | 54.85 | 0.000151 | 0.0148% | 0.0889× | **Low** |
| `BRS-10` | 30,022 | 5 | 1,605,297.05 | 53.47 | 39.57 | 0.000144 | 0.0167% | 0.0999× | **Low** |
| `BRS-04` | 394 | 0 | 365,279.78 | 927.11 | 0.00 | 0.000486 | 0.0000% | 0.0000× | **Low** |
| `BRS-07` | 16,485 | 0 | 1,013,912.44 | 61.51 | 0.00 | 0.000030 | 0.0000% | 0.0000× | **Low** |

---

## 5. Final Full-Data Model Persistence

After completing OOF evaluation and confirming the winning candidate, a **fresh** PRD-specified pipeline was fitted on all `283,726` original transactions and saved to `models/fraud_model.joblib` (`1,279,965` bytes, fit time `13.92s`).

- **Strict anti-leakage guarantee:** Predictions from `models/fraud_model.joblib` were **never** written into `transactions_scored.csv`, `threshold_curve.csv`, or `segment_profile.csv`. Every exported probability comes strictly from out-of-fold validation folds.

---

## 6. Generated Files & Sizes

| File | Size |
|---|---:|
| `data/processed/transactions_scored.csv` | 18,053,370 bytes (17.22 MB) |
| `data/processed/segment_profile.csv` | 1,466 bytes (0.00 MB) |
| `data/processed/threshold_curve.csv` | 7,149 bytes (0.01 MB) |
| `models/fraud_model.joblib` | 1,279,965 bytes (1.22 MB) |
| `reports/screenshots/w1_day5_threshold_tradeoff.png` | 193,649 bytes (0.18 MB) |
| `reports/screenshots/w1_day5_segment_risk_profile.png` | 266,010 bytes (0.25 MB) |

---

## 7. Validation Checks

| Validation Check | Status |
|---|---|
| raw_csv_sha256_unchanged | **PASS** |
| oof_probability_for_every_original_row_exactly_once | **PASS** |
| oof_probabilities_finite_in_0_1 | **PASS** |
| oof_metrics_valid_and_match_day4_folds | **PASS** |
| oof_probs_distinct_from_final_insample_model | **PASS** |
| threshold_curve_exact_101_thresholds | **PASS** |
| confusion_matrix_reconciles_all_thresholds | **PASS** |
| prevented_plus_missed_loss_reconciles | **PASS** |
| segment_profile_exact_20_segments_reconciles | **PASS** |
| segment_risk_tiers_follow_prd_rules | **PASS** |
| scored_csv_exact_rows_unique_txn_id_no_smote | **PASS** |
| final_model_reloads_cleanly | **PASS** |
| screenshots_exist_and_non_empty | **PASS** |

## 8. Conclusion

Week 1 Day 5 completed OOF scoring, 101-threshold trade-off analysis, 20-segment monetary and frequency risk profiling, final full-data model persistence, and all BI-ready CSV exports with zero leakage and all validation checks passing. The project is ready for review before beginning Week 2 (SQL, Excel, Power BI).
