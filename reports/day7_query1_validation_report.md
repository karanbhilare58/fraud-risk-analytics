# Week 2 — Day 7: PRD Query 1 (3-Hour Rolling Fraud Rate) Validation Report

**Project:** Visa Credit Card Fraud Detection (`fraud-risk-analytics`)  
**Base Commit (Day 6):** `56b413d469ad75d7f62544ab774594d2ff919389`  
**SQL Script:** [sql/01_rolling_fraud_rate.sql](../sql/01_rolling_fraud_rate.sql)  
**Database:** `fraud_risk_analytics` (`PostgreSQL 16.16`, loopback Docker `127.0.0.1:5432`)

> **Scope note:** Implements PRD Section 10.2 **Query 1 only** (Query 1A rolling series + Query 1B `ROW_NUMBER()` follow-up). Query 2, Query 2b, Query 3, and reporting views have **not** been started. No Week 1 files, schema objects, or source data were modified, and nothing has been committed or pushed.

---

## 1. Pre-Flight & Day 6 Verification

- Local `main` matches `origin/main` at `56b413d` (`Complete Week 2 Day 6 PostgreSQL database setup`); clean working tree prior to Day 7.
- PostgreSQL container `fraud-risk-postgres` is running and accepting connections.
- Golden numbers verified intact: `283,726` transactions, `473` fraud, `58,591.39` fraud loss, `20` distinct segments.
- All three PRD indexes verified intact: `idx_txn_segment_hour (risk_segment, hour_index)`, `idx_txn_hour_of_day (hour_of_day)`, `idx_txn_probability (fraud_probability)`.

---

## 2. Exported Result Sets

| File | Rows (excl. header) | Purpose |
|---|---:|---|
| `reports/sql_results/q1_rolling_fraud_rate.csv` | `817` | Full segment-hour 3-hour rolling fraud-rate series (Query 1A) |
| `reports/sql_results/q1_peak_eligible_hour_per_segment.csv` | `19` | Peak eligible (`txn_3h >= 100`) rolling fraud-rate hour per segment (Query 1B) |

*(Note: `19` of `20` segments appear in Query 1B because `BRS-04` never reaches `txn_3h >= 100`; its maximum 3-hour rolling volume across all `45` active hours is `85`.)*

---

## 3. Why `RANGE` Beats `ROWS` (Proven on Real Data)

Out of `20 × 48 = 960` possible `(risk_segment, hour_index)` pairs, only **`817`** exist — **`12` segments have `143` missing hours** (e.g., `BRS-06`: `36` missing, `BRS-18`: `35` missing, `BRS-13`: `6` missing).

- **`ROWS BETWEEN 2 PRECEDING AND CURRENT ROW`** counts the prior 2 *table rows*, silently pulling stale transactions from 4–10+ hours earlier whenever a gap occurs.
- **`RANGE BETWEEN 2 PRECEDING AND CURRENT ROW`** evaluates `hour_index` numerically, strictly bounding the window to `[hour_index - 2, hour_index]` (a genuine 3-hour elapsed window).

**Impact observed:** **`46 / 817` rows** produce different `txn_3h` / `fraud_3h` totals under `ROWS` vs `RANGE`.

| `risk_segment` | `hour_index` | Present Hours in `RANGE` | `txn_3h` (`RANGE`) | `txn_3h` (naive `ROWS`) |
|---|---:|---:|---:|---:|
| `BRS-01` | `7` | `1` | `43` | `130` |
| `BRS-01` | `28` | `2` | `2` | `1,123` |
| `BRS-02` | `31` | `1` | `549` | `876` |
| `BRS-04` | `6` | `1` | `1` | `4` |

---

## 4. Weighted vs. Unweighted (Simple Average) Rolling Rates

- **Weighted rolling fraud rate (Primary):** `SUM(fraud_count) OVER w / SUM(txn_count) OVER w` — treats every transaction equally, preventing tiny-volume hours from dominating the window.
- **Simple average of hourly rates (Comparison):** `AVG(hourly_fraud_rate) OVER w` — weights every hour equally regardless of volume, heavily inflating rates when a burst hits a low-volume hour.

### Concrete Example: `BRS-03` at `hour_index = 26`

| `hour_index` | `txn_count` | `fraud_count` | Hourly Fraud Rate | `txn_3h` | `fraud_3h` | Weighted 3h Rate | Simple Avg 3h Rate | Diff (W − S) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `24` | `191` | `1` | `0.5236%` | `683` | `7` | `1.0249%` | `1.0674%` | `-0.0425 pp` |
| `25` | `17` | `3` | `17.6471%` | `432` | `10` | `2.3148%` | `6.9497%` | `-4.6349 pp` |
| **`26`** | **`15`** | **`7`** | **`46.6667%`** | **`223`** | **`11`** | **`4.9327%`** | **`21.6124%`** | **`-16.6797 pp`** |

Here, the naive unweighted average (`21.61%`) overstates the true transaction-weighted 3-hour fraud rate (`4.93%`) by **`+16.68 percentage points`**.

---

## 5. Query 1B: Peak Eligible Hour per Segment (`txn_3h >= 100`, `ROW_NUMBER()`)

| `risk_segment` | `hour_index` | Hrs Present | `txn_3h` | `fraud_3h` | `fraud_loss_3h` | Weighted Rate (%) | Simple Avg (%) | Diff (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `BRS-11` | `7` | `3` | `128` | `33` | `3,517.46` | **`25.7813%`** | `28.0184%` | `-2.2372` |
| `BRS-03` | `26` | `3` | `223` | `11` | `1,328.62` | **`4.9327%`** | `21.6124%` | `-16.6797` |
| `BRS-13` | `8` | `2` | `152` | `4` | `5.80` | `2.6316%` | `2.4604%` | `+0.1712` |
| `BRS-08` | `30` | `3` | `273` | `4` | `822.23` | `1.4652%` | `1.2403%` | `+0.2249` |
| `BRS-16` | `18` | `3` | `300` | `4` | `4,465.17` | `1.3333%` | `1.3320%` | `+0.0013` |
| `BRS-01` | `9` | `3` | `188` | `2` | `185.90` | `1.0638%` | `0.7018%` | `+0.3621` |
| `BRS-17` | `35` | `3` | `101` | `1` | `1.00` | `0.9901%` | `1.1111%` | `-0.1210` |
| `BRS-14` | `39` | `3` | `442` | `4` | `819.33` | `0.9050%` | `0.8454%` | `+0.0595` |
| `BRS-06` | `4` | `3` | `799` | `7` | `9.79` | `0.8761%` | `0.9645%` | `-0.0884` |
| `BRS-20` | `28` | `3` | `148` | `1` | `18.96` | `0.6757%` | `0.6061%` | `+0.0696` |
| `BRS-12` | `38` | `3` | `734` | `2` | `723.22` | `0.2725%` | `0.2604%` | `+0.0121` |
| `BRS-18` | `4` | `3` | `3,169` | `7` | `201.87` | `0.2209%` | `0.2479%` | `-0.0270` |
| `BRS-10` | `7` | `1` | `688` | `1` | `23.36` | `0.1453%` | `0.1453%` | `0.0000` |
| `BRS-09` | `8` | `3` | `746` | `1` | `30.30` | `0.1340%` | `0.0692%` | `+0.0649` |
| `BRS-05` | `13` | `3` | `4,682` | `5` | `1,035.10` | `0.1068%` | `0.1066%` | `+0.0002` |
| `BRS-19` | `47` | `3` | `1,140` | `1` | `19.95` | `0.0877%` | `0.0908%` | `-0.0031` |
| `BRS-15` | `22` | `3` | `1,174` | `1` | `29.95` | `0.0852%` | `0.0848%` | `+0.0004` |
| `BRS-02` | `44` | `3` | `2,500` | `1` | `1,096.99` | `0.0400%` | `0.0367%` | `+0.0033` |
| `BRS-07` | `22` | `3` | `1,499` | `0` | `0.00` | `0.0000%` | `0.0000%` | `0.0000` |

*(Excluded: `BRS-04` — max `txn_3h = 85 < 100`.)*

---

## 6. Independent Python Validation (Full 817-Row Parity)

Independently recomputed from `data/processed/transactions_scored.csv` (pandas) and compared against PostgreSQL exports:

| Metric | Max Absolute Diff (SQL vs. Python) | Status |
|---|---:|---|
| `window_hours_present` (`817` rows) | `0` | **PASS** |
| `txn_3h` (`817` rows) | `0` | **PASS** |
| `fraud_3h` (`817` rows) | `0` | **PASS** |
| `fraud_loss_3h` (`817` rows) | `0.000000` | **PASS** |
| `rolling_fraud_rate_weighted` (`817` rows) | `0.000001` *(rounding boundary at 6th dec.)* | **PASS** |
| `rolling_fraud_rate_simple_avg` (`817` rows) | `0.000000` | **PASS** |
| Peak eligible segment-hour (`19` segments) | Exact match on `hour_index`, `txn_3h`, `fraud_3h` | **PASS** |
| All Q1B rows satisfy `txn_3h >= 100`, unique segments | Verified (`0` duplicates) | **PASS** |

---

## 7. Screenshots

- [w2_day7_q1_results.png](screenshots/w2_day7_q1_results.png) — Query 1B peak eligible 3-hour rolling fraud rate per segment + `BRS-03` weighted vs. unweighted timeline.
- [w2_day7_q1_validation.png](screenshots/w2_day7_q1_validation.png) — SQL vs. Python parity table, `BRS-03` walkthrough, and real `RANGE` vs. `ROWS` gap evidence.
