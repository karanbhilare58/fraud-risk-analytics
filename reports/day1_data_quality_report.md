# Day 1 Data Quality Audit Report

**Dataset:** `data/raw/creditcard.csv`  
**File size:** `150,828,752` bytes (`143.84` MB)  
**SHA-256:** `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`  
**Generated (UTC):** `2026-12-25T05:45:00.230476+00:00`

> This audit is strictly read-only on `data/raw/creditcard.csv`. No raw records were modified, dropped, imputed, or resampled.

---

## 1. Dataset Overview & Integrity

| Metric | Value |
|--------|-------|
| Rows | 284,807 |
| Columns | 31 |
| Total missing values | 0 |
| Columns with missing values | 0 |
| Exact duplicate rows | 1,081 (0.3796%) |
| Zero-amount transactions | 1,825 (0.6408%) |

## 2. Class Distribution (Severe Imbalance)

| Class | Count | Percentage |
|-------|------:|-----------:|
| Legitimate (`0`) | 284,315 | 99.8273% |
| Fraud (`1`) | 492 | 0.1727% |
| **Total** | **284,807** | **100.0000%** |

- **Imbalance ratio (Legitimate : Fraud):** `577.88 : 1`
- Raw accuracy is unsuitable as a primary metric on this dataset; downstream evaluation should prioritize Precision-Recall AUC (PR-AUC), Recall, Precision, F1, and cost-sensitive business metrics.

## 3. Time Span

| Metric | Value |
|--------|------:|
| Minimum `Time` (seconds) | 0.0 |
| Maximum `Time` (seconds) | 172,792.0 |
| Span (seconds) | 172,792.0 |
| Span (hours) | 48.00 |

## 4. Transaction Amount Statistics

### Overall

| Statistic | Value |
|-----------|------:|
| Count | 284,807 |
| Min | 0.00 |
| Q25 | 5.60 |
| Median (Q50) | 22.00 |
| Mean | 88.35 |
| Q75 | 77.17 |
| Q90 | 203.00 |
| Q95 | 365.00 |
| Q99 | 1,017.97 |
| Max | 25,691.16 |
| Standard deviation | 250.12 |
| Total sum | 25,162,590.01 |
| Zero-amount count | 1,825 (0.6408%) |

### Class-Wise Comparison

| Statistic | Legitimate (`0`) | Fraud (`1`) |
|-----------|-----------------:|------------:|
| Count | 284,315 | 492 |
| Min | 0.00 | 0.00 |
| Q25 | 5.65 | 1.00 |
| Median (Q50) | 22.00 | 9.25 |
| Mean | 88.29 | 122.21 |
| Q75 | 77.05 | 105.89 |
| Q90 | 202.72 | 346.75 |
| Q95 | 364.41 | 640.90 |
| Q99 | 1,016.97 | 1,357.43 |
| Max | 25,691.16 | 2,125.87 |
| Std Dev | 250.11 | 256.68 |
| Total Sum | 25,102,462.04 | 60,127.97 |
| Zero-amount count | 1,798 (0.6324%) | 27 (5.4878%) |

## 5. In-Memory Optimization Summary

- **Rule applied:** `V1`–`V28` downcast `float64` → `float32`; `Class` downcast `int64` → `int8`; `Time` and `Amount` preserved at original `float64` precision.
- **Initial memory usage:** `70,632,268` bytes (`67.36` MB)
- **Optimized memory usage:** `36,740,235` bytes (`35.04` MB)
- **Memory saved:** `33,892,033` bytes (`32.32` MB) — **`47.98%` reduction**
- **Max absolute `float32` rounding error (`V1`–`V28`):** `2.567e-06`

## 6. Column Schema & Missing Values

| Column | Raw Dtype | Optimized Dtype | Missing Count |
|--------|-----------|-----------------|--------------:|
| `Time` | `float64` | `float64` | 0 |
| `V1` | `float64` | `float32` | 0 |
| `V2` | `float64` | `float32` | 0 |
| `V3` | `float64` | `float32` | 0 |
| `V4` | `float64` | `float32` | 0 |
| `V5` | `float64` | `float32` | 0 |
| `V6` | `float64` | `float32` | 0 |
| `V7` | `float64` | `float32` | 0 |
| `V8` | `float64` | `float32` | 0 |
| `V9` | `float64` | `float32` | 0 |
| `V10` | `float64` | `float32` | 0 |
| `V11` | `float64` | `float32` | 0 |
| `V12` | `float64` | `float32` | 0 |
| `V13` | `float64` | `float32` | 0 |
| `V14` | `float64` | `float32` | 0 |
| `V15` | `float64` | `float32` | 0 |
| `V16` | `float64` | `float32` | 0 |
| `V17` | `float64` | `float32` | 0 |
| `V18` | `float64` | `float32` | 0 |
| `V19` | `float64` | `float32` | 0 |
| `V20` | `float64` | `float32` | 0 |
| `V21` | `float64` | `float32` | 0 |
| `V22` | `float64` | `float32` | 0 |
| `V23` | `float64` | `float32` | 0 |
| `V24` | `float64` | `float32` | 0 |
| `V25` | `float64` | `float32` | 0 |
| `V26` | `float64` | `float32` | 0 |
| `V27` | `float64` | `float32` | 0 |
| `V28` | `float64` | `float32` | 0 |
| `Amount` | `float64` | `float64` | 0 |
| `Class` | `int64` | `int8` | 0 |

## 7. Generated Visuals

- [class_distribution.png](screenshots/class_distribution.png)
- [amount_distribution.png](screenshots/amount_distribution.png)
- [fraud_vs_legitimate_amount.png](screenshots/fraud_vs_legitimate_amount.png)
