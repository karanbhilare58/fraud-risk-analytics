# Week 1 Consolidated Data Quality & Modelling Summary Report

**Project:** Visa Credit Card Fraud Detection Using Machine Learning (`fraud-risk-analytics`)  
**Scope:** End-to-end Week 1 audit (Day 1 through Day 5)  
**Raw dataset:** `data/raw/creditcard.csv` (`SHA-256: 76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`, verified unchanged across all 5 days)  
**Generated (UTC):** `2026-12-28T05:36:35.434012+00:00`

---

## 1. Golden Numbers (Single Source of Truth)

| Metric | Raw (Day 1) | Cleaned / Final (Day 2–5) |
|---|---:|---:|
| Total transactions | 284,807 | **283,726** |
| Columns | 31 | 37 (+ `Risk_Segment` = 38) |
| Missing values | 0 | 0 |
| Exact duplicate rows | 1,081 | 0 |
| Legitimate (`Class = 0`) | 284,315 | **283,253** |
| Fraud (`Class = 1`) | 492 | **473** |
| Fraud rate (%) | 0.1727% | **0.1667%** |
| Imbalance ratio (Legit : Fraud) | 577.88 : 1 | 598.84 : 1 |
| Total transaction amount | 25,162,590.01 | 25,102,001.68 |
| Total fraud loss | 60,127.97 | **58,591.39** |

---

## 2. Day-by-Day Summary

### Day 1 — Environment Setup & Initial Data Audit
- Verified `.venv` (`Python 3.13.9`), all 12 required packages, `pip check`, `.gitignore` rules, and Git repository integrity.
- In-memory dtype optimization (`V1`–`V28` → `float32`, `Class` → `int8`; `Time`/`Amount` kept `float64`) reduced RAM from `67.36 MB` to `35.04 MB` (`47.98%` saved).
- Identified `1,081` exact duplicates (`1,062` legitimate, `19` fraud) and `0` missing values.

### Day 2 — Data Cleaning, Time Features & EDA
- Removed `1,081` exact duplicates (`keep='first'`), with `0` conflicting class labels on identical feature vectors.
- Added sequential identifier `txn_id` (`1`–`283,726`) and five elapsed-time features (`Hour_Index`, `Hour_of_Day`, `Day_Index`, `Hour_Sin`, `Hour_Cos`; max unit-circle error `1.110e-16`).
- Observed strong right-skewness in `Amount` (cleaned fraud median `9.82` vs. mean `123.87`; legitimate median `22.00` vs. mean `88.41`).

### Day 3 — Behavioural Risk Segmentation & Preprocessing
- Fitted `MiniBatchKMeans(n_clusters=20, batch_size=4096, n_init=10, random_state=42)` strictly on `V1`–`V28` (inertia `4,916,097.20`), assigning `BRS-01`–`BRS-20`.
- Stratified 80/20 split (`226,980` train / `56,746` test) executed **before** scaling or resampling.
- `RobustScaler` fitted on training `Amount` (median `22.0800`, IQR `72.1600`) and `Time` (median `84816.00`, IQR `85122.50`).
- `SMOTE(sampling_strategy=0.10, k_neighbors=5, random_state=42)` applied only to training data (`+22,282` synthetic fraud rows).

### Day 4 — Leakage-Safe 5-Fold Stratified Cross-Validation
- **Histogram Gradient Boosting:** Mean PR-AUC `0.848336 ± 0.018119`, Mean ROC-AUC `0.983161 ± 0.004506` (Rank 1).
- **Logistic Regression:** Mean PR-AUC `0.741749 ± 0.023260`, Mean ROC-AUC `0.978185 ± 0.004001` (Rank 2).
- Scaling and SMOTE were fitted strictly inside each training fold using `imblearn.pipeline.Pipeline`; zero leakage verified.

### Day 5 — OOF Scoring, Threshold Trade-Off, Segment Profile & Final Exports
- Pooled **OOF PR-AUC = `0.847466`**, **OOF ROC-AUC = `0.983094`** across all `283,726` original transactions.
- Exported `transactions_scored.csv` (strictly OOF probabilities & `risk_score = probability × 100`), `threshold_curve.csv` (101 thresholds `0.00–1.00`), enriched `segment_profile.csv` (20 BRS segments with `risk_lift` and `risk_tier`), and persisted final full-data `models/fraud_model.joblib`.

---

## 3. Data Integrity & Anti-Leakage Guarantees

- Raw dataset `data/raw/creditcard.csv` was **never modified** (identical SHA-256 across all 5 days).
- All `data/raw/`, `data/processed/`, and `models/*.joblib` artifacts remain excluded from Git.
- Zero synthetic SMOTE samples exist in any exported CSV (`transactions_scored.csv`, `threshold_curve.csv`, `segment_profile.csv`).
- Confusion matrices and monetary losses reconcile exactly across all 101 thresholds (`prevented_loss + missed_loss = 58,591.39`).
- Segment transaction counts (`283,726`) and fraud counts (`473`) reconcile exactly.

## 4. Key Limitations

- Observation window spans ~48 hours of anonymised elapsed time; temporal drift and seasonal patterns beyond 48 hours cannot be evaluated on this dataset alone.
- `V1`–`V28` are PCA-anonymised features; segments `BRS-01`–`BRS-20` do not map to named customer or merchant identities.
- Threshold selection depends on operational review capacity and business false-positive vs. missed-fraud costs (to be examined interactively in Week 2 BI deliverables).
