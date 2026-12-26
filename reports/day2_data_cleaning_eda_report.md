# Week 1 — Day 2: Data Cleaning & Exploratory Data Analysis Report

**Project:** Visa Credit Card Fraud Detection (`fraud-risk-analytics`)  
**Source dataset (read-only):** `data/raw/creditcard.csv` (`SHA-256: 76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`)  
**Cleaned dataset output:** `data/processed/creditcard_cleaned.csv` (`164,999,458` bytes / `157.36` MB)  
**Generated (UTC):** `2026-12-26T08:17:47.186060+00:00`

---

## 1. Objective

Clean the raw credit card transaction dataset by investigating and removing exact duplicate records, assign a unique sequential transaction identifier (`txn_id`), engineer cyclical and index-based time features from elapsed seconds, and conduct exploratory data analysis (EDA) covering transaction amounts and hourly fraud patterns — without modifying the raw CSV, scaling features, resampling, or training models.

## 2. Tasks Performed

1. Verified raw dataset integrity (SHA-256 before and after processing).
2. Investigated exact duplicate rows overall, by `Class`, by duplicate group size, and for conflicting `Class` labels on identical feature vectors.
3. Removed exact duplicates using `keep='first'` and reset row indices.
4. Generated sequential non-predictive identifier `txn_id` (`1` to `283,726`).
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
| Exact duplicate rows dropped (`keep='first'`) | 1,081 (0.3796%) |
| Duplicate legitimate rows dropped (`Class = 0`) | 1,062 |
| Duplicate fraud rows dropped (`Class = 1`) | 19 |
| Total rows participating in duplicate groups (`keep=False`) | 1,854 |
| Unique duplicate groups | 773 |
| Largest single duplicate group size | 18 |
| Identical feature groups with conflicting `Class` labels | 0 |

> No conflicting `Class` labels were found across identical feature vectors (`0` conflicts). Note that removing `keep='first'` drops `19` of `492` raw fraud records (`3.86%`), which slightly lowers the overall fraud rate from `0.1727%` to `0.1667%`.

## 4. Before and After Dataset Statistics

| Metric | Raw Dataset (Before) | Cleaned Dataset (After) | Change |
|---|---:|---:|---:|
| Rows | 284,807 | 283,726 | -1,081 |
| Columns | 31 | 37 | +6 (`txn_id` + 5 time features) |
| Legitimate (`Class = 0`) | 284,315 (99.8273%) | 283,253 (99.8333%) | -1,062 |
| Fraud (`Class = 1`) | 492 (0.1727%) | 473 (0.1667%) | -19 |
| Imbalance ratio (Legit : Fraud) | 577.88 : 1 | 598.84 : 1 | +20.96 |
| Exact duplicate rows | 1,081 | 0 | -1,081 |
| Missing values | 0 | 0 | 0 |

## 5. Transaction Identifier & Feature Engineering Methodology

### Transaction Identifier (`txn_id`)

- Sequential integer ID from `1` to `283,726` (`283,726` unique values, `0` missing).
- Serves strictly as a record-tracking / audit key and **must not** be used as a predictive feature.

### Time-Based Features (Derived from Anonymized Elapsed Seconds)

> **Important caveat:** `Time` records seconds elapsed since the first transaction in the dataset (~48-hour span). These engineered features capture relative elapsed periodicity and **must not** be interpreted as verified local wall-clock timestamps or calendar dates.

| Feature | Formula | Observed Range | Purpose |
|---|---|---|---|
| `Hour_Index` | `floor(Time / 3600)` | `0` to `47` | Sequential elapsed hour bin across the 48-hour window |
| `Hour_of_Day` | `Hour_Index mod 24` | `0` to `23` | Relative 24-hour cycle position for aggregation |
| `Day_Index` | `floor(Time / 86400)` | `0` to `1` | Distinguishes first vs. second 24-hour cycle |
| `Hour_Sin` | `sin(2π × Hour_of_Day / 24)` | `-1.0` to `1.0` | Cyclical encoding preserving wrap-around continuity (23 → 0) |
| `Hour_Cos` | `cos(2π × Hour_of_Day / 24)` | `-1.0` to `1.0` | Complementary cyclical encoding (`sin² + cos² = 1`) |

- Max unit-circle identity deviation (`|Hour_Sin² + Hour_Cos² - 1|`): `1.110e-16`.

## 6. Exploratory Data Analysis Findings

### A. Transaction Amount Summary (Cleaned Dataset)

| Statistic | Overall | Legitimate (`0`) | Fraud (`1`) |
|---|---:|---:|---:|
| Count | 283,726 | 283,253 | 473 |
| Zero-amount count | 1,808 (0.64%) | 1,783 (0.63%) | 25 (5.29%) |
| Min | 0.00 | 0.00 | 0.00 |
| Q10 | 1.00 | 1.00 | 0.76 |
| Q25 | 5.60 | 5.67 | 1.00 |
| Median (Q50) | 22.00 | 22.00 | 9.82 |
| Mean | 88.47 | 88.41 | 123.87 |
| Mean − Median | 66.47 | 66.41 | 114.05 |
| Q75 | 77.51 | 77.46 | 105.89 |
| Q90 | 203.38 | 203.00 | 348.65 |
| Q95 | 365.34 | 365.00 | 655.82 |
| Q99 | 1,018.97 | 1,018.06 | 1,364.14 |
| Max | 25,691.16 | 25,691.16 | 2,125.87 |
| Std Dev | 250.40 | 250.38 | 260.21 |
| Skewness | 16.98 | 17.00 | 3.72 |
| IQR (Q75 − Q25) | 71.91 | 71.79 | 104.89 |
| IQR Upper Fence (`Q75 + 1.5×IQR`) | 185.38 | 185.15 | 263.23 |
| Outliers (`> Q75 + 1.5×IQR`) | 31,685 (11.17%) | 31,621 (11.16%) | 67 (14.16%) |
| Extreme Outliers (`> Q75 + 3×IQR`) | 18,802 (6.63%) | 18,762 (6.62%) | 41 (8.67%) |

- **Why mean exceeds median:** Both classes are heavily right-skewed (legitimate skewness `17.00`, fraud skewness `3.72`). High-value transactions pull the arithmetic mean well above the typical (median) transaction value. This divergence is especially pronounced in fraud (`mean = 123.87` vs `median = 9.82`, difference `114.05`).
- **Exploratory distribution test (Mann-Whitney U, two-sided):** `U = 59,517,129.5`, `p = 2.6861e-05` — indicates the observed fraud and legitimate amount distributions differ statistically in rank ordering, though `Amount` alone shows substantial overlap and should be combined with the PCA features downstream.

### B. Transaction Amount Bands

| Amount Band | Total Txns | % of All Txns | Fraud Count | % of All Fraud | Fraud Rate (%) |
|---|---:|---:|---:|---:|---:|
| 0.00 (Zero) | 1,808 | 0.64% | 25 | 5.29% | 1.3827% |
| 0.01 - 10.00 | 98,013 | 34.54% | 213 | 45.03% | 0.2173% |
| 10.01 - 50.00 | 90,327 | 31.84% | 55 | 11.63% | 0.0609% |
| 50.01 - 100.00 | 37,179 | 13.10% | 55 | 11.63% | 0.1479% |
| 100.01 - 500.00 | 47,290 | 16.67% | 91 | 19.24% | 0.1924% |
| 500.01 - 1,000.00 | 6,174 | 2.18% | 25 | 5.29% | 0.4049% |
| > 1,000.00 | 2,935 | 1.03% | 9 | 1.90% | 0.3066% |

### C. Fraud Activity by `Day_Index`

| Cycle | Total Txns | Legitimate | Fraud | Fraud Rate (%) |
|---|---:|---:|---:|---:|
| Day `0` (Hour_Index 0–23) | 144,236 | 143,964 | 272 | 0.1886% |
| Day `1` (Hour_Index 24–47) | 139,490 | 139,289 | 201 | 0.1441% |

### D. Top 5 `Hour_of_Day` Bins by Fraud Rate vs. Fraud Count

#### Highest Fraud Rate (%)

| `Hour_of_Day` | Total Txns | Fraud Count | Fraud Rate (%) |
|---|---:|---:|---:|
| `02` | 3,308 | 48 | 1.4510% |
| `04` | 2,204 | 23 | 1.0436% |
| `03` | 3,487 | 17 | 0.4875% |
| `05` | 2,988 | 11 | 0.3681% |
| `07` | 7,233 | 23 | 0.3180% |

#### Highest Fraud Count

| `Hour_of_Day` | Total Txns | Fraud Count | Fraud Rate (%) |
|---|---:|---:|---:|
| `11` | 16,781 | 53 | 0.3158% |
| `02` | 3,308 | 48 | 1.4510% |
| `17` | 16,130 | 28 | 0.1736% |
| `18` | 16,959 | 28 | 0.1651% |
| `15` | 16,374 | 26 | 0.1588% |

> Note that peak fraud **rate** occurs during lower-volume hours (small denominators amplify percentages), whereas peak fraud **counts** occur during busier elapsed hours. With only two 24-hour cycles observed, hourly fluctuations should be treated as exploratory patterns rather than confirmed recurring time-of-day rules.

#### Full 24-Hour Table (`Hour_of_Day`)

| `Hour_of_Day` | Total Txns | Legitimate | Fraud | Fraud Rate (%) |
|---|---:|---:|---:|---:|
| `00` | 7,647 | 7,641 | 6 | 0.0785% |
| `01` | 4,208 | 4,198 | 10 | 0.2376% |
| `02` | 3,308 | 3,260 | 48 | 1.4510% |
| `03` | 3,487 | 3,470 | 17 | 0.4875% |
| `04` | 2,204 | 2,181 | 23 | 1.0436% |
| `05` | 2,988 | 2,977 | 11 | 0.3681% |
| `06` | 4,082 | 4,073 | 9 | 0.2205% |
| `07` | 7,233 | 7,210 | 23 | 0.3180% |
| `08` | 10,232 | 10,223 | 9 | 0.0880% |
| `09` | 15,767 | 15,751 | 16 | 0.1015% |
| `10` | 16,548 | 16,540 | 8 | 0.0483% |
| `11` | 16,781 | 16,728 | 53 | 0.3158% |
| `12` | 15,378 | 15,361 | 17 | 0.1105% |
| `13` | 15,323 | 15,306 | 17 | 0.1109% |
| `14` | 16,520 | 16,497 | 23 | 0.1392% |
| `15` | 16,374 | 16,348 | 26 | 0.1588% |
| `16` | 16,396 | 16,374 | 22 | 0.1342% |
| `17` | 16,130 | 16,102 | 28 | 0.1736% |
| `18` | 16,959 | 16,931 | 28 | 0.1651% |
| `19` | 15,566 | 15,547 | 19 | 0.1221% |
| `20` | 16,705 | 16,687 | 18 | 0.1078% |
| `21` | 17,629 | 17,613 | 16 | 0.0908% |
| `22` | 15,378 | 15,369 | 9 | 0.0585% |
| `23` | 10,883 | 10,866 | 17 | 0.1562% |

## 7. Visualizations

- [w1_eda_amount_distribution.png](screenshots/w1_eda_amount_distribution.png) — Normalized density and log-scaled boxplot comparing legitimate and fraudulent transaction amounts.
- [w1_eda_fraud_by_hour.png](screenshots/w1_eda_fraud_by_hour.png) — Hourly transaction volume, fraud count, and fraud rate (%) across all 24 `Hour_of_Day` categories.

## 8. Validation Results

| Validation Check | Status |
|---|---|
| raw_csv_sha256_unchanged | **PASS** |
| all_original_columns_preserved | **PASS** |
| all_original_columns_numeric_and_finite | **PASS** |
| zero_exact_duplicates_after_cleaning | **PASS** |
| zero_missing_values_after_cleaning | **PASS** |
| cleaned_row_count_matches_expected_283726 | **PASS** |
| legitimate_count_matches_expected_283253 | **PASS** |
| fraud_count_matches_expected_473 | **PASS** |
| txn_id_unique_sequential_from_1 | **PASS** |
| time_features_valid_and_in_range | **PASS** |
| cleaned_csv_reload_verified | **PASS** |
| visualizations_exist_and_non_empty | **PASS** |

## 9. Issues & Limitations Encountered

- No missing values or conflicting class labels among exact duplicates were encountered.
- Exact duplicate removal reduced fraud count from `492` to `473` (`19` duplicate fraud rows dropped).
- Anonymized elapsed `Time` spans ~48 hours (`Day_Index` 0 and 1 only), limiting generalization of hourly seasonality without longer observation windows.
- `Amount` exhibits heavy right-skewness and high-value outliers; raw outliers were retained during Day 2 cleaning so genuine high-value legitimate or fraudulent behavior is not discarded prematurely.

## 10. Conclusion

Day 2 cleaning and EDA produced a validated, duplicate-free dataset at `data/processed/creditcard_cleaned.csv` (`283,726` rows × `37` columns) with `txn_id` and five verified time-based features, alongside reproducible visualizations and structured reports. The project is ready for Day 3 planning (without starting Day 3 tasks here).
