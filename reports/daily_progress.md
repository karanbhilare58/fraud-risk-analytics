# Internship Daily Progress Report

## Project Information

| Field | Details |
|---|---|
| Project | Visa Inc. – Credit Card Fraud Detection Using Machine Learning |
| Platform | Internmo |
| Domain | Data Science |
| Week | Week 1 |
| Day | Day 1 |
| Date | 25 December 2026 |
| Status | Completed |
| Development Environment | Ubuntu Linux, VS Code, Antigravity IDE |
| Programming Language | Python 3.13.9 |

---

## 1. Objective

The objective of Day 1 was to establish the project development environment, configure the GitHub repository, download and inspect the official Credit Card Fraud Detection dataset, and perform an initial data-quality audit.

The work focused on dataset integrity, class distribution, transaction statistics and memory optimization.

## 2. Tasks Completed

### A. Development Environment Setup

- Created the project directory and required folder structure.
- Configured a Python virtual environment using `.venv`.
- Installed and verified all 12 required Python libraries.
- Registered a dedicated Jupyter kernel for the project.
- Verified package compatibility using `pip check`.
- Configured Git and connected the project to GitHub.

### B. GitHub Repository Configuration

Repository: https://github.com/karanbhilare58/fraud-risk-analytics

- Initialized the Git repository.
- Configured the main branch.
- Added `.gitignore` rules for raw datasets, virtual environments, credentials and temporary files.
- Verified that the raw dataset is excluded from Git.
- Committed and pushed the completed Day 1 deliverables.

### C. Dataset Acquisition and Inspection

Dataset: Kaggle Credit Card Fraud Detection Dataset.

Dataset dimensions:
- Total records: 284,807
- Total columns: 31
- Legitimate transactions: 284,315
- Fraudulent transactions: 492
- Missing values: 0

The original dataset was preserved without modification.

## 3. Exploratory Data and Quality Audit

The following checks were performed:

- Dataset dimensions and column inspection.
- Data type verification.
- Missing-value analysis.
- Duplicate transaction detection.
- Fraud versus legitimate transaction distribution.
- Transaction amount statistics.
- Transaction time-range analysis.
- Zero-amount transaction analysis.

### Key Findings

| Metric | Result |
|---|---:|
| Total transactions | 284,807 |
| Legitimate transactions | 284,315 |
| Fraudulent transactions | 492 |
| Fraud percentage | 0.1727% |
| Legitimate percentage | 99.8273% |
| Exact duplicate rows | 1,081 |
| Missing values | 0 |
| Imbalance ratio | 577.88 : 1 |
| Dataset time span | Approximately 48 hours |

### Transaction Amount Analysis

| Statistic | Legitimate | Fraudulent |
|---|---:|---:|
| Mean amount | 88.29 | 122.21 |
| Median amount | 22.00 | 9.25 |
| Standard deviation | 250.11 | 256.68 |
| Maximum amount | 25,691.16 | 2,125.87 |

An important observation is that fraudulent transactions have a lower median transaction amount but a higher mean amount than legitimate transactions.

This indicates that the transaction amount distribution requires further investigation during exploratory data analysis.

## 4. Memory Optimization

Applied in-memory data type optimization:

- Converted V1–V28 from float64 to float32.
- Converted Class from int64 to int8.
- Preserved Time and Amount at float64 precision.

| Metric | Result |
|---|---:|
| Initial memory usage | 67.36 MB |
| Optimized memory usage | 35.04 MB |
| Memory saved | 32.32 MB |
| Memory reduction | 47.98% |

The original raw CSV was not modified.

## 5. Visualizations Generated

The following visualizations were created:

1. Class distribution chart.
2. Transaction amount distribution histogram.
3. Fraudulent versus legitimate transaction amount boxplot.

Location: `reports/screenshots/`

## 6. Deliverables Created

| File | Description |
|---|---|
| `scripts/day1_data_audit.py` | Reusable data-quality audit script |
| `notebooks/01_data_preparation.ipynb` | Data inspection and audit notebook |
| `reports/day1_data_quality_audit.json` | Structured audit results |
| `reports/day1_data_quality_report.md` | Detailed data-quality report |
| `reports/screenshots/class_distribution.png` | Class distribution visualization |
| `reports/screenshots/amount_distribution.png` | Transaction amount distribution |
| `reports/screenshots/fraud_vs_legitimate_amount.png` | Class-wise amount comparison |

## 7. Testing and Validation

The following validations were successfully completed:

- Python environment verification.
- Required library import verification.
- Dataset dimension validation.
- Fraud and legitimate transaction count validation.
- Missing-value and duplicate checks.
- Memory optimization verification.
- Raw dataset integrity verification using SHA-256.
- Audit JSON validation.
- Notebook execution with zero errors.
- Git exclusion verification for the raw dataset.

**Overall validation status: PASSED**

## 8. Issues and Observations

1. Identified 1,081 exact duplicate records, including 19 fraudulent records. These require investigation and appropriate handling during Day 2 preprocessing.
2. The dataset is highly imbalanced, with approximately 578 legitimate transactions for every fraudulent transaction.
3. The dataset covers approximately 48 hours, limiting long-term temporal analysis.
4. Fraudulent transactions show a higher mean but lower median transaction amount than legitimate transactions.

## 9. GitHub Submission

**Repository:**  
https://github.com/karanbhilare58/fraud-risk-analytics

**Commit message:**  
`feat: complete week 1 day 1 data audit and environment setup`

**Commit URL:**  
https://github.com/karanbhilare58/fraud-risk-analytics/commit/cb75c2730c0cd2867835bfb981cc3aa5606e5bad

All eight Day 1 deliverables were committed and pushed successfully.

The raw dataset was excluded from GitHub.

## 10. Next Working Day – Day 2

Planned activities:

- Investigate and handle duplicate transactions.
- Create sequential transaction identifiers.
- Perform data cleaning.
- Generate time-based features.
- Analyse fraudulent transaction patterns by time.
- Perform detailed exploratory data analysis.
- Generate additional visualizations.
- Update the data-quality report.

---

**Day 1 Conclusion**

The development environment, GitHub repository and dataset audit have been successfully completed. The dataset has been verified, its class imbalance and duplicate records have been identified, and memory optimization has been performed.

The project is ready to proceed to Week 1 – Day 2: Data Cleaning and Exploratory Data Analysis.

---

# Week 1 – Day 2: Data Cleaning and Exploratory Data Analysis (EDA)

## Project Information

| Field | Details |
|---|---|
| Project | Visa Inc. – Credit Card Fraud Detection Using Machine Learning |
| Platform | Internmo |
| Domain | Data Science |
| Week | Week 1 |
| Day | Day 2 |
| Date | 26 December 2026 |
| Status | Completed (Pending GitHub Approval / Submission) |
| Development Environment | Ubuntu Linux, VS Code, Antigravity IDE |
| Programming Language | Python 3.13.9 (`.venv`) |

---

## 1. Objective

Investigate and remove exact duplicate rows from the raw dataset without modifying `data/raw/creditcard.csv`, assign a unique sequential identifier (`txn_id`), engineer five time-based features from elapsed seconds, conduct exploratory data analysis (transaction amount distributions, outliers, amount bands, and hourly fraud patterns), export `data/processed/creditcard_cleaned.csv`, and validate all deliverables.

No feature scaling, SMOTE/resampling, model training, SQL loading, or dashboard development was performed.

## 2. Tasks Completed

- Verified raw dataset integrity using SHA-256 (`76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`) before and after processing.
- Investigated exact duplicate rows overall, by `Class`, by duplicate group size, and for conflicting labels on identical feature vectors.
- Removed exact duplicate rows using `keep='first'` and reset row indices.
- Added sequential non-predictive transaction identifier `txn_id` (`1` to `283,726`).
- Engineered five time-based features from `Time` while preserving the original `Time` column.
- Performed overall and class-wise `Amount` EDA, IQR outlier analysis, amount-band breakdown, Mann-Whitney U test, and hourly / day-cycle fraud analysis.
- Generated two EDA visualizations in `reports/screenshots/`.
- Exported and reload-verified `data/processed/creditcard_cleaned.csv`.
- Created and executed `notebooks/02_data_cleaning_eda.ipynb` with zero errors.
- Created structured JSON and Markdown Day 2 reports.

## 3. Duplicate Investigation & Cleaning Results

| Metric | Raw (Before) | Cleaned (After) | Change |
|---|---:|---:|---:|
| Rows | 284,807 | 283,726 | -1,081 |
| Columns | 31 | 37 | +6 |
| Legitimate (`Class = 0`) | 284,315 (99.8273%) | 283,253 (99.8333%) | -1,062 |
| Fraud (`Class = 1`) | 492 (0.1727%) | 473 (0.1667%) | -19 |
| Imbalance ratio (Legit : Fraud) | 577.88 : 1 | 598.84 : 1 | +20.96 |
| Exact duplicates | 1,081 (0.3796%) | 0 | -1,081 |
| Missing values | 0 | 0 | 0 |

Additional duplicate findings:
- Total rows participating in duplicate groups (`keep=False`): `1,854` across `773` unique groups (largest group size: `18`).
- Identical feature groups with conflicting `Class` labels: `0`.

## 4. Transaction Identifier & Engineered Time Features

- **`txn_id`:** Sequential `int64` identifier from `1` to `283,726` (`283,726` unique, `0` missing). Strictly an audit/join key; not to be used as a predictive feature.
- **Time-based features** (derived from anonymized elapsed seconds in `Time`, **not** calendar timestamps):
  - `Hour_Index = floor(Time / 3600)` — range `0` to `47`
  - `Hour_of_Day = Hour_Index mod 24` — range `0` to `23`
  - `Day_Index = floor(Time / 86400)` — range `0` to `1`
  - `Hour_Sin = sin(2π × Hour_of_Day / 24)` — range `-1.0` to `1.0`
  - `Hour_Cos = cos(2π × Hour_of_Day / 24)` — range `-1.0` to `1.0`
  - Max unit-circle identity deviation (`|Hour_Sin² + Hour_Cos² - 1|`): `1.110e-16`

## 5. EDA Findings

### Transaction Amount (Cleaned Dataset)

| Statistic | Overall | Legitimate (`0`) | Fraud (`1`) |
|---|---:|---:|---:|
| Mean | 88.47 | 88.41 | 123.87 |
| Median | 22.00 | 22.00 | 9.82 |
| Std Dev | 250.40 | 250.38 | 260.21 |
| Max | 25,691.16 | 25,691.16 | 2,125.87 |
| Skewness | 16.98 | 17.00 | 3.72 |
| Zero-amount count | 1,808 (0.64%) | 1,783 (0.63%) | 25 (5.29%) |
| IQR Outliers (`> Q75 + 1.5×IQR`) | 31,685 (11.17%) | 31,621 (11.16%) | 67 (14.16%) |

- Both classes are heavily right-skewed, pulling means well above medians (fraud mean − median = `114.05`).
- Two-sided Mann-Whitney U test (`Amount`, fraud vs. legitimate): `U = 59,517,129.5`, `p = 2.6861e-05` (distributional rank difference, though substantial overlap remains).
- Amount bands: zero-amount transactions have the highest fraud rate (`1.3827%`, `25 / 1,808`); `0.01 – 10.00` contains `45.03%` of all fraud events (`213 / 473`).

### Fraud by Hour & Day Cycle

- `Day_Index 0` (`Hour_Index` 0–23): `144,236` transactions, `272` fraud (`0.1886%`).
- `Day_Index 1` (`Hour_Index` 24–47): `139,490` transactions, `201` fraud (`0.1441%`).
- Highest fraud-rate hours: `02` (`1.4510%`, `48 / 3,308`), `04` (`1.0436%`, `23 / 2,204`), `03` (`0.4875%`, `17 / 3,487`), `05` (`0.3681%`, `11 / 2,988`), `07` (`0.3180%`, `23 / 7,233`).
- Highest fraud-count hours: `11` (`53`), `02` (`48`), `17` (`28`), `18` (`28`), `15` (`26`).

## 6. Deliverables Created

| File | Description |
|---|---|
| `scripts/day2_data_cleaning_eda.py` | Reusable Day 2 cleaning, feature engineering, EDA, and plotting script |
| `data/processed/creditcard_cleaned.csv` | Cleaned dataset (`283,726 × 37`, `157.36 MB`) |
| `notebooks/02_data_cleaning_eda.ipynb` | Executed Day 2 notebook (12 sections, 0 errors) |
| `reports/day2_data_cleaning_eda.json` | Structured Day 2 statistics and validation results |
| `reports/day2_data_cleaning_eda_report.md` | Detailed Day 2 cleaning and EDA report |
| `reports/screenshots/w1_eda_amount_distribution.png` | Legitimate vs. fraud transaction amount comparison |
| `reports/screenshots/w1_eda_fraud_by_hour.png` | Hourly transaction volume, fraud count, and fraud rate chart |
| `reports/daily_progress.md` | Updated with Week 1 Day 2 progress entry |

## 7. Validation Status

All 12 automated pipeline checks passed (raw SHA-256 unchanged, original columns preserved, numeric/finite values, zero duplicates remaining, zero missing values, `283,726` / `283,253` / `473` exact counts, `txn_id` uniqueness, time-feature ranges & unit-circle identity, CSV reload verification, and non-empty visualizations). Notebook executed cleanly with zero errors.

## 8. GitHub Submission

**Status:** Pending user review and approval (Day 2 changes have **not** been committed or pushed yet).

**Repository:**  
https://github.com/karanbhilare58/fraud-risk-analytics

*(Commit URL will be added after approval and push.)*

---

**Day 2 Conclusion**

The cleaned, duplicate-free dataset (`283,726` rows × `37` columns) and full EDA deliverables are complete and validated. The project is ready to move to Week 1 – Day 3 after user review.

---

# Week 1 – Day 2: Data Cleaning and Exploratory Data Analysis (EDA)

## Project Information

| Field | Details |
|---|---|
| Project | Visa Inc. – Credit Card Fraud Detection Using Machine Learning |
| Platform | Internmo |
| Domain | Data Science |
| Week | Week 1 |
| Day | Day 2 |
| Date | 26 December 2026 |
| Status | Completed (Pending GitHub Approval / Submission) |
| Development Environment | Ubuntu Linux, VS Code, Antigravity IDE |
| Programming Language | Python 3.13.9 (`.venv`) |

---

## 1. Objective

Investigate and remove exact duplicate rows from the raw dataset without modifying `data/raw/creditcard.csv`, assign a unique sequential identifier (`txn_id`), engineer five time-based features from elapsed seconds, conduct exploratory data analysis (transaction amount distributions, outliers, amount bands, and hourly fraud patterns), export `data/processed/creditcard_cleaned.csv`, and validate all deliverables.

No feature scaling, SMOTE/resampling, model training, SQL loading, or dashboard development was performed.

## 2. Tasks Completed

- Verified raw dataset integrity using SHA-256 (`76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`) before and after processing.
- Investigated exact duplicate rows overall, by `Class`, by duplicate group size, and for conflicting labels on identical feature vectors.
- Removed exact duplicate rows using `keep='first'` and reset row indices.
- Added sequential non-predictive transaction identifier `txn_id` (`1` to `283,726`).
- Engineered five time-based features from `Time` while preserving the original `Time` column.
- Performed overall and class-wise `Amount` EDA, IQR outlier analysis, amount-band breakdown, Mann-Whitney U test, and hourly / day-cycle fraud analysis.
- Generated two EDA visualizations in `reports/screenshots/`.
- Exported and reload-verified `data/processed/creditcard_cleaned.csv`.
- Created and executed `notebooks/02_data_cleaning_eda.ipynb` with zero errors.
- Created structured JSON and Markdown Day 2 reports.

## 3. Duplicate Investigation & Cleaning Results

| Metric | Raw (Before) | Cleaned (After) | Change |
|---|---:|---:|---:|
| Rows | 284,807 | 283,726 | -1,081 |
| Columns | 31 | 37 | +6 |
| Legitimate (`Class = 0`) | 284,315 (99.8273%) | 283,253 (99.8333%) | -1,062 |
| Fraud (`Class = 1`) | 492 (0.1727%) | 473 (0.1667%) | -19 |
| Imbalance ratio (Legit : Fraud) | 577.88 : 1 | 598.84 : 1 | +20.96 |
| Exact duplicates | 1,081 (0.3796%) | 0 | -1,081 |
| Missing values | 0 | 0 | 0 |

Additional duplicate findings:
- Total rows participating in duplicate groups (`keep=False`): `1,854` across `773` unique groups (largest group size: `18`).
- Identical feature groups with conflicting `Class` labels: `0`.

## 4. Transaction Identifier & Engineered Time Features

- **`txn_id`:** Sequential `int64` identifier from `1` to `283,726` (`283,726` unique, `0` missing). Strictly an audit/join key; not to be used as a predictive feature.
- **Time-based features** (derived from anonymized elapsed seconds in `Time`, **not** calendar timestamps):
  - `Hour_Index = floor(Time / 3600)` — range `0` to `47`
  - `Hour_of_Day = Hour_Index mod 24` — range `0` to `23`
  - `Day_Index = floor(Time / 86400)` — range `0` to `1`
  - `Hour_Sin = sin(2π × Hour_of_Day / 24)` — range `-1.0` to `1.0`
  - `Hour_Cos = cos(2π × Hour_of_Day / 24)` — range `-1.0` to `1.0`
  - Max unit-circle identity deviation (`|Hour_Sin² + Hour_Cos² - 1|`): `1.110e-16`

## 5. EDA Findings

### Transaction Amount (Cleaned Dataset)

| Statistic | Overall | Legitimate (`0`) | Fraud (`1`) |
|---|---:|---:|---:|
| Mean | 88.47 | 88.41 | 123.87 |
| Median | 22.00 | 22.00 | 9.82 |
| Std Dev | 250.40 | 250.38 | 260.21 |
| Max | 25,691.16 | 25,691.16 | 2,125.87 |
| Skewness | 16.98 | 17.00 | 3.72 |
| Zero-amount count | 1,808 (0.64%) | 1,783 (0.63%) | 25 (5.29%) |
| IQR Outliers (`> Q75 + 1.5×IQR`) | 31,685 (11.17%) | 31,621 (11.16%) | 67 (14.16%) |

- Both classes are heavily right-skewed, pulling means well above medians (fraud mean − median = `114.05`).
- Two-sided Mann-Whitney U test (`Amount`, fraud vs. legitimate): `U = 59,517,129.5`, `p = 2.6861e-05` (distributional rank difference, though substantial overlap remains).
- Amount bands: zero-amount transactions have the highest fraud rate (`1.3827%`, `25 / 1,808`); `0.01 – 10.00` contains `45.03%` of all fraud events (`213 / 473`).

### Fraud by Hour & Day Cycle

- `Day_Index 0` (`Hour_Index` 0–23): `144,236` transactions, `272` fraud (`0.1886%`).
- `Day_Index 1` (`Hour_Index` 24–47): `139,490` transactions, `201` fraud (`0.1441%`).
- Highest fraud-rate hours: `02` (`1.4510%`, `48 / 3,308`), `04` (`1.0436%`, `23 / 2,204`), `03` (`0.4875%`, `17 / 3,487`), `05` (`0.3681%`, `11 / 2,988`), `07` (`0.3180%`, `23 / 7,233`).
- Highest fraud-count hours: `11` (`53`), `02` (`48`), `17` (`28`), `18` (`28`), `15` (`26`).

## 6. Deliverables Created

| File | Description |
|---|---|
| `scripts/day2_data_cleaning_eda.py` | Reusable Day 2 cleaning, feature engineering, EDA, and plotting script |
| `data/processed/creditcard_cleaned.csv` | Cleaned dataset (`283,726 × 37`, `157.36 MB`) |
| `notebooks/02_data_cleaning_eda.ipynb` | Executed Day 2 notebook (12 sections, 0 errors) |
| `reports/day2_data_cleaning_eda.json` | Structured Day 2 statistics and validation results |
| `reports/day2_data_cleaning_eda_report.md` | Detailed Day 2 cleaning and EDA report |
| `reports/screenshots/w1_eda_amount_distribution.png` | Legitimate vs. fraud transaction amount comparison |
| `reports/screenshots/w1_eda_fraud_by_hour.png` | Hourly transaction volume, fraud count, and fraud rate chart |
| `reports/daily_progress.md` | Updated with Week 1 Day 2 progress entry |

## 7. Validation Status

All 12 automated pipeline checks passed (raw SHA-256 unchanged, original columns preserved, numeric/finite values, zero duplicates remaining, zero missing values, `283,726` / `283,253` / `473` exact counts, `txn_id` uniqueness, time-feature ranges & unit-circle identity, CSV reload verification, and non-empty visualizations). Notebook executed cleanly with zero errors.

## 8. GitHub Submission

**Status:** Pending user review and approval (Day 2 changes have **not** been committed or pushed yet).

**Repository:**  
https://github.com/karanbhilare58/fraud-risk-analytics

*(Commit URL will be added after approval and push.)*

---

**Day 2 Conclusion**

The cleaned, duplicate-free dataset (`283,726` rows × `37` columns) and full EDA deliverables are complete and validated. The project is ready to move to Week 1 – Day 3 after user review.

---

# Week 1 – Day 3: Behavioural Risk Segmentation & Training-Data Preparation

## Project Information

| Field | Details |
|---|---|
| Project | Visa Inc. – Credit Card Fraud Detection Using Machine Learning |
| Platform | Internmo |
| Domain | Data Science |
| Week | Week 1 |
| Day | Day 3 |
| Date | 27 December 2026 |
| Status | Completed (Pending GitHub Approval / Submission) |
| Development Environment | Ubuntu Linux, VS Code, Antigravity IDE |
| Programming Language | Python 3.13.9 (`.venv`) |

---

## 1. Objective

Implement the official Visa PRD (Sections 5.3, 8.2, and 9.1) behavioural risk segmentation and leakage-free training-data preparation pipeline using `data/processed/creditcard_cleaned.csv`:
- Fit `MiniBatchKMeans` strictly on `V1`–`V28` to assign `BRS-01`–`BRS-20`.
- Perform a stratified 80/20 train/test split **before** scaling or resampling.
- Fit `RobustScaler` **only** on training `Amount` and `Time`.
- Apply `SMOTE(sampling_strategy=0.10, k_neighbors=5, random_state=42)` **only** to the scaled training set.
- Export Parquet datasets, joblib models, scaling visualization, and audit reports.

No model training, cross-validation, out-of-fold probabilities, threshold curves, SQL, BI dashboards, or deployment work was started.

## 2. Behavioural Risk Segmentation (`MiniBatchKMeans`)

- Configuration: `MiniBatchKMeans(n_clusters=20, batch_size=4096, n_init=10, random_state=42)`
- Input columns: `V1`–`V28` only (`28` features; excluded `Class`, `Amount`, `Time`, `txn_id`, and time features).
- Final inertia: `4,916,097.20`
- Labels assigned: `20` non-empty segments (`BRS-01` through `BRS-20`), derived from anonymised PCA components (no inferred customer/merchant identities).
- Highest fraud-rate segments:
  - `BRS-11`: `3.0450%` (`69 / 2,266` txns, avg amt `25.17`, total fraud amt `6,240.29`)
  - `BRS-17`: `1.4603%` (`23 / 1,575` txns, avg amt `107.34`, total fraud amt `463.05`)
  - `BRS-03`: `1.4357%` (`101 / 7,035` txns, avg amt `44.87`, total fraud amt `11,788.58`)
- Highest total fraud amount segment: `BRS-16` (`12,503.58` across `10` fraud txns; avg amt `1,703.18`).
- Highest fraud count segment: `BRS-13` (`102` fraud txns out of `18,583`; `0.5489%`).
- Zero-fraud segments observed: `BRS-04` (`394` txns) and `BRS-07` (`16,485` txns).

## 3. Stratified Train / Test Split, `RobustScaler` & `SMOTE`

| Partition | Rows | Legitimate (`0`) | Fraud (`1`) | Fraud Rate (%) |
|---|---:|---:|---:|---:|
| Full cleaned (`transactions_clean.parquet`) | 283,726 | 283,253 | 473 | 0.1667% |
| Train before SMOTE (80%) | 226,980 | 226,602 | 378 | 0.1665% |
| Train after SMOTE (`train_resampled.parquet`) | 249,262 | 226,602 | 22,660 | 9.0908% |
| Test untouched (`test.parquet`, 20%) | 56,746 | 56,651 | 95 | 0.1674% |

- `RobustScaler` (training set only):
  - `Amount`: median (`center_`) = `22.080000`, IQR (`scale_`) = `72.160000`
  - `Time`: median (`center_`) = `84816.000000`, IQR (`scale_`) = `85122.500000`
- `SMOTE(sampling_strategy=0.10, k_neighbors=5, random_state=42)` added **`22,282`** synthetic fraud rows strictly to the scaled training set (10% of the majority class — not 50/50). Test set remained untouched.
- Predictor exclusion verified: `txn_id`, `Risk_Segment`, `Hour_Index`, `Hour_of_Day`, `Day_Index`, and unscaled `Amount`/`Time` are excluded from `train_resampled.parquet` and `test.parquet`. Unscaled `Amount` and `Time` are preserved in `transactions_clean.parquet`.

## 4. Deliverables Created

| File | Description |
|---|---|
| `scripts/day3_segmentation_preprocessing.py` | Reproducible Day 3 segmentation & preprocessing pipeline |
| `notebooks/03_segmentation_preprocessing.ipynb` | Executed Day 3 notebook (0 errors) |
| `data/processed/transactions_clean.parquet` | Full cleaned + `Risk_Segment` dataset (`283,726 × 38`, ignored by Git) |
| `data/processed/train_resampled.parquet` | Scaled + SMOTE training set (`249,262 × 33`, ignored by Git) |
| `data/processed/test.parquet` | Untouched scaled test set (`56,746 × 33`, ignored by Git) |
| `data/processed/segment_profile.csv` | Segment risk profile sorted by fraud rate descending |
| `models/segment_kmeans.joblib` | Fitted `MiniBatchKMeans` artifact (ignored by Git) |
| `models/robust_scaler.joblib` | Fitted training `RobustScaler` artifact (ignored by Git) |
| `reports/day3_preprocessing_audit.json` | Structured Day 3 audit and validation results |
| `reports/day3_preprocessing_report.md` | Detailed Day 3 report |
| `reports/screenshots/w1_day3_amount_scaling.png` | Before/after `Amount` `RobustScaler` boxplots |
| `reports/daily_progress.md` | Appended Week 1 Day 3 progress entry |

## 5. GitHub Submission

**Status:** Pending user review and approval (Day 3 changes have **not** been committed or pushed yet).

**Repository:**  
https://github.com/karanbhilare58/fraud-risk-analytics

*(Commit URL will be added after approval and push.)*

---

**Day 3 Conclusion**

All segmentation, stratified splitting, scaling, SMOTE resampling, persistence, and validation steps passed with zero errors. The project is ready for Week 2 modelling after user review.


---

# Week 1 – Day 4: Model Pipeline Construction & Cross-Validation

## Project Information

| Field | Details |
|---|---|
| Project | Visa Inc. – Credit Card Fraud Detection Using Machine Learning |
| Platform | Internmo |
| Domain | Data Science |
| Week | Week 1 |
| Day | Day 4 |
| Date | 27 December 2026 |
| Status | Completed (Pending GitHub Approval / Submission) |
| Development Environment | Ubuntu Linux, VS Code, Antigravity IDE |
| Programming Language | Python 3.13.9 (`.venv`) |

---

## 1. Objective

Build leakage-safe `imblearn.pipeline.Pipeline` models on `data/processed/transactions_clean.parquet` (`283,726 × 38`, exact 32 PRD predictors) and compare the two prescribed candidate classifiers using identical 5-fold stratified cross-validation folds:
- **Logistic Regression:** `LogisticRegression(max_iter=2000, C=0.1)`
- **Histogram Gradient Boosting:** `HistGradientBoostingClassifier(learning_rate=0.08, max_iter=300, max_leaf_nodes=31, l2_regularization=1.0, random_state=42)`

No out-of-fold probability export, threshold curve, final full-data model training, SQL, Excel, or BI work was started.

## 2. Aggregate 5-Fold Stratified CV Results (Ranked by Mean PR-AUC)

| Rank | Model | Mean PR-AUC | Std PR-AUC | Mean ROC-AUC | Std ROC-AUC | Total Time (s) |
|---:|---|---:|---:|---:|---:|---:|
| 1 | **Histogram Gradient Boosting** | **0.848336** | 0.018119 | 0.983161 | 0.004506 | 52.11 |
| 2 | Logistic Regression | 0.741749 | 0.023260 | 0.978185 | 0.004001 | 22.20 |

- **Current leading candidate:** **Histogram Gradient Boosting** leads by **`+0.106587`** in Mean PR-AUC and `+0.004976` in Mean ROC-AUC.
- **Accuracy excluded:** With `99.8333%` legitimate transactions, a trivial always-legitimate classifier scores `99.8333%` accuracy while detecting `0%` of fraud.
- **Not a production claim:** Further calibration, thresholding, error analysis, and monitoring are required before any deployment decision.

## 3. Deliverables Created

| File | Description |
|---|---|
| `scripts/day4_model_cross_validation.py` | Leakage-safe 5-fold stratified CV script |
| `notebooks/04_model_cross_validation.ipynb` | Executed Day 4 CV notebook (0 errors) |
| `reports/day4_model_comparison.json` | Fold-level and aggregate CV metrics + leakage audits |
| `reports/day4_model_comparison.md` | Detailed Day 4 model comparison report |
| `reports/screenshots/w1_day4_model_comparison.png` | Side-by-side PR-AUC & ROC-AUC fold comparison chart |
| `reports/daily_progress.md` | Appended Week 1 Day 4 progress entry |

## 4. Validation Status

All 11 pipeline audits and all 15 independent validation checks passed (identical 5 stratified folds, 32 exact predictors, no identifier/target leakage, fold-only scaling verified, untouched validation folds, finite valid probabilities/metrics, notebook executed cleanly, Day 1–3 files intact, nothing staged/committed/pushed).

## 5. GitHub Submission

**Status:** Pending user review and approval (Day 4 changes have **not** been committed or pushed yet).

**Repository:**  
https://github.com/karanbhilare58/fraud-risk-analytics

*(Commit URL will be added after approval and push.)*

---

**Day 4 Conclusion**

Both leakage-safe candidate pipelines completed 5-fold stratified CV cleanly with zero leakage violations. **Histogram Gradient Boosting** currently ranks first on Mean PR-AUC and is ready for Day 5 review and approval.

---

# Week 1 – Day 5: OOF Fraud Scoring, Threshold Analysis & Final Exports

## Project Information

| Field | Details |
|---|---|
| Project | Visa Inc. – Credit Card Fraud Detection Using Machine Learning |
| Platform | Internmo |
| Domain | Data Science |
| Week | Week 1 |
| Day | Day 5 |
| Date | 28 December 2026 |
| Status | Completed (Pending GitHub Approval / Submission) |
| Development Environment | Ubuntu Linux, VS Code, Antigravity IDE |
| Programming Language | Python 3.13.9 (`.venv`) |

---

## 1. Objective

Generate genuine out-of-fold (OOF) fraud probabilities for every original transaction (`283,726` rows) using the Day 4 winning **Histogram Gradient Boosting** pipeline, compute pooled OOF PR-AUC and ROC-AUC, build the 101-threshold trade-off curve (`0.00`–`1.00`, step `0.01`), create the 20-segment BRS monetary & frequency risk profile, fit and persist the fresh final full-data model (`models/fraud_model.joblib`), and export all BI-ready CSVs and Week 1 summary documentation.

No Week 2 SQL, Excel, Power BI, or deployment work was started.

## 2. Golden Numbers & OOF Results

- **Total transactions:** `283,726` (`283,253` legitimate, `473` fraud, `0.1667%`)
- **Total fraud loss:** `58,591.39` (total amount `25,102,001.68`)
- **Pooled OOF PR-AUC:** **`0.847466`** (Mean fold: `0.848336 ± 0.018119`)
- **Pooled OOF ROC-AUC:** **`0.983094`** (Mean fold: `0.983161 ± 0.004506`)

## 3. Threshold Highlights

| Threshold | Flagged | TP | FP | FN | Precision | Recall | Prevented Loss | Missed Loss |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.10` | 502 | 400 | 102 | 73 | 0.7968 | 0.8457 | 44,101.34 | 14,490.05 |
| `0.30` | 446 | 394 | 52 | 79 | 0.8834 | 0.8330 | 43,995.23 | 14,596.16 |
| `0.50` | 426 | 386 | 40 | 87 | 0.9061 | 0.8161 | 42,701.43 | 15,889.96 |
| `0.70` | 411 | 382 | 29 | 91 | 0.9294 | 0.8076 | 42,669.48 | 15,921.91 |
| `0.90` | 388 | 369 | 19 | 104 | 0.9510 | 0.7801 | 40,598.36 | 17,993.03 |

## 4. Segment Risk Profile Highlights

- **Top 3 by fraud rate (frequency):** `BRS-11` (`3.0450%`, `18.27×`, High), `BRS-17` (`1.4603%`, `8.76×`, High), `BRS-03` (`1.4357%`, `8.61×`, High).
- **Top 3 by fraud loss (monetary impact):** `BRS-16` (`12,503.58`, Medium — high avg ticket size), `BRS-03` (`11,788.58`, High), `BRS-11` (`6,240.29`, High).

## 5. Deliverables Created

- `scripts/day5_oof_scoring_exports.py`
- `notebooks/05_oof_scoring_threshold_analysis.ipynb`
- `data/processed/transactions_scored.csv` (ignored by Git; strictly OOF)
- `data/processed/segment_profile.csv` (ignored by Git; 20 BRS segments, sorted by `fraud_loss` descending)
- `data/processed/threshold_curve.csv` (ignored by Git; 101 thresholds)
- `models/fraud_model.joblib` (ignored by Git; fresh full-data fit)
- `reports/day5_oof_scoring_audit.json`
- `reports/day5_oof_scoring_report.md`
- `reports/week1_data_quality_report.md`
- `reports/screenshots/w1_day5_threshold_tradeoff.png`
- `reports/screenshots/w1_day5_segment_risk_profile.png`
- `README.md` (created with verified golden numbers)
- `reports/daily_progress.md` (appended Week 1 Day 5 entry)

## 6. GitHub Submission

**Status:** Pending user review and approval (Day 5 changes have **not** been committed or pushed yet).

**Repository:**  
https://github.com/karanbhilare58/fraud-risk-analytics

*(Commit URL will be added after approval and push.)*

---

**Day 5 & Week 1 Conclusion**

All Week 1 (Days 1–5) data engineering, segmentation, CV benchmarking, OOF scoring, threshold analysis, risk profiling, and export deliverables are complete and independently validated. Ready to proceed to Week 2 after user review.

---

# Week 2 – Day 6: PostgreSQL Environment & Data Loading

## Project Information

| Field | Details |
|---|---|
| Project | Visa Inc. – Credit Card Fraud Detection Using Machine Learning |
| Platform | Internmo |
| Domain | Data Science |
| Week | Week 2 |
| Day | Day 6 |
| Date | 30 December 2026 |
| Base Commit | `31ffe705e4211e63209b61cd9ad633bb809214ed` |
| Status | Completed (Pending Review / Not Committed) |
| Database | `fraud_risk_analytics` (PostgreSQL 16.16 via Docker, `127.0.0.1:5432`) |

---

## 1. Environment & Database Setup

- Native PostgreSQL was not pre-installed on Ubuntu 24.04.5 LTS and `sudo` required a password; with user approval, launched official `postgres:16` Docker container `fraud-risk-postgres` (persistent volume `fraud_risk_pgdata`, loopback-only `127.0.0.1:5432`, credentials stored solely in gitignored `.env`).
- Verified `PostgreSQL 16.16` accepting connections and created database `fraud_risk_analytics`.

## 2. Schema, Client-Side Load & Indexing

- Created `sql/00_schema_and_load.sql` with PRD Section 10.1 definitions for `fraud_txn` and `segment_profile` (primary keys, `CHECK` constraints, exact `NUMERIC` monetary types).
- Loaded both Week 1 exports using client-side `\copy`: `283,726` rows into `fraud_txn` (`23 MB` table, `16 MB` indexes) and `20` rows into `segment_profile` (`8,192 bytes`).
- Created all three PRD indexes: `idx_txn_segment_hour`, `idx_txn_hour_of_day`, `idx_txn_probability`.
- Ran `ANALYZE fraud_txn;` and `ANALYZE segment_profile;`.

## 3. Reconciliation Results

- Transactions: `283,726` (`283,253` legitimate, `473` fraud) — **PASS**
- Total fraud loss: `58,591.39` (total amount `25,102,001.68`) — **PASS**
- Distinct segments: `20` in both tables; cross-table mismatched segments: `0` — **PASS**
- Duplicate `txn_id`: `0`; NULL required columns: `0`; out-of-range probabilities/scores: `0` — **PASS**

## 4. Deliverables Created

- `sql/00_schema_and_load.sql`
- `reports/day6_database_setup_report.md`
- `reports/day6_database_audit.json`
- `reports/screenshots/w2_database_reconciliation.png`
- `reports/daily_progress.md` (appended Week 2 Day 6 entry)

## 5. GitHub Submission

**Status:** Pending user review (not committed or pushed yet). No Week 2 analytical queries or views started.

---

# Week 2 – Day 7: PRD Query 1 (3-Hour Rolling Fraud Rate)

## Project Information

| Field | Details |
|---|---|
| Project | Visa Inc. – Credit Card Fraud Detection Using Machine Learning |
| Platform | Internmo |
| Domain | Data Science |
| Week | Week 2 |
| Day | Day 7 |
| Date | 2 January 2027 |
| Base Commit (Day 6 Verified on `origin/main`) | `56b413d469ad75d7f62544ab774594d2ff919389` |
| Status | Completed (Pending Review / Not Committed) |

---

## 1. Tasks Completed

- Verified Day 6 commit `56b413d` is present on `origin/main` with clean working tree.
- Completed PostgreSQL pre-flight: container `fraud-risk-postgres` up, golden numbers intact (`283,726` txns, `473` fraud, `58,591.39` loss, `20` segments), and all three PRD indexes exact.
- Created `sql/01_rolling_fraud_rate.sql` implementing **PRD Section 10.2 Query 1 only** (Query 1A full rolling series with `RANGE BETWEEN 2 PRECEDING AND CURRENT ROW`, weighted primary + simple-avg comparison; Query 1B `ROW_NUMBER()` peak eligible hour with `txn_3h >= 100`).
- Exported both query result sets to `reports/sql_results/`.
- Independently validated **all 817 rows** and **all 19 peak eligible segments** against Python calculations from `data/processed/transactions_scored.csv`.
- Documented `RANGE` vs. `ROWS` (`46 / 817` rows differ; `12` segments have `143` missing hours) and weighted vs. unweighted distortion (`BRS-03` hour `26`: `4.9327%` weighted vs. `21.6124%` simple average).

## 2. Key Results & Exported Row Counts

- `reports/sql_results/q1_rolling_fraud_rate.csv`: `817` rows (`0` max diff on `txn_3h`, `fraud_3h`, `fraud_loss_3h`, `window_hours_present`, and `rolling_fraud_rate_simple_avg`; `0.000001` rounding diff on `rolling_fraud_rate_weighted`).
- `reports/sql_results/q1_peak_eligible_hour_per_segment.csv`: `19` rows (`BRS-04` excluded: max `txn_3h = 85 < 100`).
- Highest eligible 3-hour rolling weighted fraud rate: `BRS-11` at `hour_index = 7` (`25.7813%`, `33 / 128`, loss `3,517.46`).

## 3. Deliverables Created

- `sql/01_rolling_fraud_rate.sql`
- `reports/sql_results/q1_rolling_fraud_rate.csv`
- `reports/sql_results/q1_peak_eligible_hour_per_segment.csv`
- `reports/day7_query1_validation_report.md`
- `reports/screenshots/w2_day7_q1_results.png`
- `reports/screenshots/w2_day7_q1_validation.png`
- `reports/daily_progress.md` (appended Week 2 Day 7 entry)

## 4. Restrictions & Git Status

- Query 2, Query 2b, Query 3, and reporting views have **not** been started.
- No Week 1 files, schema objects, or source data were modified.
- Nothing has been staged, committed, or pushed.

---

# Week 2 – Day 8: PRD Query 2 (Dense Hourly Grid & Volume Spike Detection) & Query 2b

## Project Information

| Field | Details |
|---|---|
| Project | Visa Inc. – Credit Card Fraud Detection Using Machine Learning |
| Platform | Internmo |
| Domain | Data Science |
| Week | Week 2 |
| Day | Day 8 |
| Date | 2 January 2027 |
| Base Commit (Day 7) | `8ac9a277c58b4af3be2773df8b671f9cb1bcc89c` |
| Status | Completed (Pending Review / Not Committed) |

---

## 1. Tasks Completed

- Verified clean Git state at `8ac9a27`, running `fraud-risk-postgres` container, and golden counts (`283,726` / `283,253` / `473` / `58,591.39` / `20` segments).
- Created `sql/02_volume_spike_detection.sql` implementing exact PRD Query 2 CTEs (`params`, `grid`, `hourly_volume`, `baseline`, `scored`), dense 960-row grid, `COUNT(t.txn_id)`, literal `ROWS BETWEEN 24 PRECEDING AND 1 PRECEDING`, `LAG(txn_count, 24)`, `NULLIF` division-by-zero protection, `risk_tier` join, and `spike_type` classification.
- Created `sql/02b_volume_spike_30day_production.sql` preserving exact PRD production schema (`payments.transactions`, `txn_ts`, `merchant_id`, trailing 30-day `INTERVAL` range, `>= 14` history days, `>= 4.0×`, `CURRENT_DATE - 1`) with clear non-executability header comment.
- Executed Query 2, exported `reports/sql_results/q2_volume_spikes.csv`, confirmed determinism via SHA-256, and independently validated all 960 grid rows & 24 spikes in Python (`0.0000` max diff).

## 2. Key Results

- Dense grid: `960` rows (`20 × 48`), `143` zero-volume hours preserved, `20` clean NULL baselines at `hour_index = 0`, `2` zero-baseline rows safely guarded (`BRS-06 h=1`, `BRS-18 h=1`).
- Eligibility funnel: `960` → `720` (`history >= 12`) → `547` (`txn_count >= 20`) → **`24` spikes** (`spike_ratio >= 4.0`).
- Spike breakdown: `18` *vs baseline AND vs same hour yesterday*, `6` *vs baseline only*.
- Top spike: `BRS-01, hour_index = 24` (`1,121` txns vs `71.6667` baseline, `15.6419×`, `+1,464.19%`).
- High-tier spikes: `6` in `BRS-13` (`6` fraud txns across spike hours).

## 3. Deliverables Created

- `sql/02_volume_spike_detection.sql`
- `sql/02b_volume_spike_30day_production.sql`
- `reports/sql_results/q2_volume_spikes.csv`
- `reports/day8_query2_validation_report.md`
- `reports/screenshots/w2_day8_q2_results.png`
- `reports/screenshots/w2_day8_q2_validation.png`
- `reports/daily_progress.md` (appended Week 2 Day 8 entry)

## 4. Limitations & Restrictions

- Query 2b is a production reference query only; `payments.transactions`, `txn_ts`, and `merchant_id` do not exist in the 48-hour `fraud_risk_analytics` database.
- All `24` detected spikes occur in `hour_index 24–36` amid Day 0 empty-hour gaps; volume spikes alone do not imply elevated fraud.
- No Week 1, Day 6, or Day 7 deliverables modified; Day 9 not started; nothing staged, committed, or pushed.
