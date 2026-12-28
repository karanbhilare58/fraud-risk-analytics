# Fraud Risk Analytics — Visa Credit Card Fraud Detection

End-to-end machine learning and fraud risk analytics pipeline built on the Kaggle Credit Card Fraud Detection dataset following the official Visa PRD specifications.

## Verified Golden Numbers (Cleaned Baseline)

| Metric | Value |
|---|---:|
| Total original transactions | **283,726** |
| Legitimate transactions (`Class = 0`) | **283,253** (`99.8333%`) |
| Fraudulent transactions (`Class = 1`) | **473** (`0.1667%`) |
| Total transaction amount | **25,102,001.68** |
| Total fraud loss (`sum(Amount)` where `Class = 1`) | **58,591.39** |

*(Derived from `data/raw/creditcard.csv`: `284,807` raw rows with `1,081` exact duplicates removed via `keep='first'`, `0` missing values. Raw dataset SHA-256 verified unchanged across Week 1.)*

## Week 1 Model Results (Leakage-Safe 5-Fold Stratified CV)

Pipeline (`imblearn.pipeline.Pipeline`): `ColumnTransformer(RobustScaler on [Amount, Time])` → `SMOTE(sampling_strategy=0.10, k_neighbors=5, random_state=42)` → Classifier.

| Evaluation | Model | PR-AUC (Average Precision) | ROC-AUC |
|---|---|---:|---:|
| Mean across 5 folds (Day 4) | **Histogram Gradient Boosting** (Rank 1) | `0.848336 ± 0.018119` | `0.983161 ± 0.004506` |
| Mean across 5 folds (Day 4) | Logistic Regression (Rank 2) | `0.741749 ± 0.023260` | `0.978185 ± 0.004001` |
| **Pooled OOF** (Day 5, all `283,726` rows) | **Histogram Gradient Boosting** | **`0.847466`** | **`0.983094`** |

## Key Behavioural Risk Insights (Week 1)

Fraud **count** (incident volume), fraud **rate** (likelihood per transaction), and fraud **loss** (monetary impact combining frequency and ticket size) capture distinct risk dimensions and should be evaluated separately:

### Top 3 Segments by Fraud Count (Incident Volume)

| Segment | Transactions | Fraud Count |
|---|---:|---:|
| `BRS-13` | 18,583 | 102 |
| `BRS-03` | 7,035 | 101 |
| `BRS-11` | 2,266 | 69 |

### Top 3 Segments by Fraud Rate (Frequency)

| Segment | Fraud Rate | Risk Lift | Risk Tier |
|---|---:|---:|---|
| `BRS-11` | 3.0450% | 18.27× | High |
| `BRS-17` | 1.4603% | 8.76× | High |
| `BRS-03` | 1.4357% | 8.61× | High |

### Top 3 Segments by Fraud Loss (Monetary Impact)

| Segment | Fraud Loss | Risk Tier | Notes |
|---|---:|---|---|
| `BRS-16` | 12,503.58 | Medium | High average ticket size (`1,703.18`) |
| `BRS-03` | 11,788.58 | High | High fraud volume & rate |
| `BRS-11` | 6,240.29 | High | Highest fraud rate |

## Repository Structure

```text
.
├── data/
│   ├── raw/                  # Raw Kaggle CSV (ignored by Git)
│   └── processed/            # Cleaned Parquet, OOF scored CSVs & profiles (ignored by Git)
├── models/                   # Persisted joblib artifacts (ignored by Git)
├── notebooks/
│   ├── 01_data_preparation.ipynb
│   ├── 02_data_cleaning_eda.ipynb
│   ├── 03_segmentation_preprocessing.ipynb
│   ├── 04_model_cross_validation.ipynb
│   └── 05_oof_scoring_threshold_analysis.ipynb
├── reports/
│   ├── daily_progress.md
│   ├── week1_data_quality_report.md
│   ├── day1_data_quality_audit.json / .md
│   ├── day2_data_cleaning_eda.json / .md
│   ├── day3_preprocessing_audit.json / .md
│   ├── day4_model_comparison.json / .md
│   ├── day5_oof_scoring_audit.json / .md
│   └── screenshots/
├── scripts/
│   ├── day1_data_audit.py
│   ├── day2_data_cleaning_eda.py
│   ├── day3_segmentation_preprocessing.py
│   ├── day4_model_cross_validation.py
│   └── day5_oof_scoring_exports.py
└── requirements.txt
```

## Reproducing Week 1

Activate `.venv` and place `creditcard.csv` at `data/raw/creditcard.csv`:

```bash
source .venv/bin/activate
python scripts/day1_data_audit.py
python scripts/day2_data_cleaning_eda.py
python scripts/day3_segmentation_preprocessing.py
python scripts/day4_model_cross_validation.py
python scripts/day5_oof_scoring_exports.py
```

## Status

- **Week 1 (Days 1–5):** Complete (Day 5 pending review/commit).
- **Week 2 (SQL, Excel, Power BI):** Not started yet.
