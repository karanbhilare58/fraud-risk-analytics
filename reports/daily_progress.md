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