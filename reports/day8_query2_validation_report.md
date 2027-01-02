# Week 2 — Day 8: PRD Query 2 (Dense Hourly Grid & Volume Spikes) Validation Report

**Project:** Visa Credit Card Fraud Detection (`fraud-risk-analytics`)  
**Base Commit (Day 7):** `8ac9a277c58b4af3be2773df8b671f9cb1bcc89c`  
**SQL Artifacts:**  
- [sql/02_volume_spike_detection.sql](../sql/02_volume_spike_detection.sql) *(executed & validated)*  
- [sql/02b_volume_spike_30day_production.sql](../sql/02b_volume_spike_30day_production.sql) *(production reference variant — not executable on current 48-hour dataset)*  
**Exported Results:** `reports/sql_results/q2_volume_spikes.csv` (`24` rows)  
**Database:** `fraud_risk_analytics` (`PostgreSQL 16.16`, Docker `127.0.0.1:5432`)

> **Scope note:** Implements PRD Section 10.2 Query 2 and Query 2b only. No Day 9 tasks, views, or Week 1/Day 6/Day 7 edits were made. Nothing has been committed or pushed.

---

## 1. Database & Dataset Pre-Flight Checks

| Check | Observed Value | Status |
|---|---:|---|
| PostgreSQL container `fraud-risk-postgres` | `Up` / accepting connections | **PASS** |
| `fraud_txn` total rows | `283,726` | **PASS** |
| Legitimate / Fraud counts | `283,253` / `473` | **PASS** |
| Total fraud loss | `58,591.39` | **PASS** |
| Distinct `risk_segment` values | `20` | **PASS** |

---

## 2. Dense Grid & Zero-Volume Hour Checks

- **Dense grid size:** **`960` rows** (`20` distinct segments × `48` hour indexes `0..47` via `CROSS JOIN generate_series(0, 47)`).
- **Zero-volume hours preserved:** **`143` rows** (`COUNT(t.txn_id) = 0`, NOT `COUNT(*)`) — matches Day 7 missing-hour audit (`960 - 817 = 143`).
- **Totals across dense grid:** `SUM(txn_count) = 283,726`, `SUM(fraud_count) = 473`.
- **First-hour boundary (`hour_index = 0`):** All `20` segments have `history_hours = 0` and `baseline_avg IS NULL` (current hour excluded from its own baseline).
- **Zero-baseline division-by-zero protection (`NULLIF`):** **`2` rows** have `baseline_avg = 0.0` (`BRS-06, hour_index = 1` and `BRS-18, hour_index = 1`); both evaluated safely with zero errors.

---

## 3. Baseline Methodology & Eligibility Funnel

- **Frame:** `ROWS BETWEEN 24 PRECEDING AND 1 PRECEDING` (literal `24` inside `PARTITION BY risk_segment ORDER BY hour_index`) over the **dense** 960-row grid — strictly excludes the current hour and preserves zero-volume hours inside the trailing 24-hour window.
- **Same-hour previous day comparison:** `LAG(txn_count, 24)` over the dense grid.
- **Thresholds (`params` CTE):** `spike_multiplier = 4.0`, `baseline_hours = 24`, `min_history_hours = 12`, `min_volume = 20`.

| Stage | Row Count |
|---|---:|
| Dense grid (`20 × 48`) | `960` |
| `history_hours >= 12` (hours `12..47`) | `720` |
| Eligible (`history_hours >= 12 AND txn_count >= 20`) | **`547`** |
| **Detected volume spikes (`spike_ratio >= 4.0`)** | **`24`** |

---

## 4. Spike Results & Segment Distribution

### By `spike_type`

| `spike_type` | Spikes | Share |
|---|---:|---:|
| `Spike vs baseline AND vs same hour yesterday` | `18` | `75.0%` |
| `Spike vs baseline only` | `6` | `25.0%` |

### By `risk_segment` & `risk_tier`

| `risk_segment` | `risk_tier` | Spikes | Total Spike Txns | Total Spike Fraud | Max `spike_ratio` |
|---|---|---:|---:|---:|---:|
| `BRS-01` | Low | `7` | `9,214` | `7` | `15.6419×` |
| `BRS-13` | **High** | `6` | `4,543` | `6` | `6.8070×` |
| `BRS-02` | Low | `5` | `4,018` | `0` | `6.2393×` |
| `BRS-06` | Medium | `5` | `3,499` | `3` | `9.0047×` |
| `BRS-18` | Low | `1` | `997` | `0` | `5.3953×` |

- **By `risk_tier`:** Low = `13`, High = `6`, Medium = `5`.
- **Top spike overall:** `BRS-01`, `hour_index = 24` (`hour_of_day = 0`): `txn_count = 1,121`, `baseline_avg = 71.6667`, `spike_ratio = 15.6419×` (`+1,464.19%`), `same_hour_prev_day = 87`, `fraud_count = 0`.
- **Zero-or-NULL `same_hour_prev_day` among spikes:** `0` (all `24` spikes occur at `hour_index >= 24`).

### Complete 24-Spike Table (Sorted by `spike_ratio` Descending)

| Segment | `hour_index` | `hour_of_day` | `txn_count` | `baseline_avg` | `spike_ratio` | `pct_change` | Prev Day | Fraud | Tier | `spike_type` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `BRS-01` | `24` | `0` | `1,121` | `71.6667` | `15.6419` | `1464.19%` | `87` | `0` | Low | Both |
| `BRS-06` | `25` | `1` | `720` | `79.9583` | `9.0047` | `800.47%` | `355` | `0` | Medium | Baseline only |
| `BRS-01` | `33` | `9` | `1,473` | `188.2500` | `7.8247` | `682.47%` | `95` | `1` | Low | Both |
| `BRS-06` | `27` | `3` | `787` | `110.1250` | `7.1464` | `614.64%` | `375` | `0` | Medium | Baseline only |
| `BRS-01` | `32` | `8` | `1,045` | `146.7917` | `7.1189` | `611.89%` | `50` | `1` | Low | Both |
| `BRS-01` | `31` | `7` | `810` | `114.8333` | `7.0537` | `605.37%` | `43` | `0` | Low | Both |
| `BRS-13` | `31` | `7` | `660` | `96.9583` | `6.8070` | `580.70%` | `59` | `0` | High | Both |
| `BRS-01` | `34` | `10` | `1,588` | `245.6667` | `6.4640` | `546.40%` | `108` | `2` | Low | Both |
| `BRS-13` | `33` | `9` | `927` | `143.8333` | `6.4450` | `544.50%` | `98` | `0` | High | Both |
| `BRS-06` | `26` | `2` | `599` | `95.1667` | `6.2942` | `529.42%` | `240` | `0` | Medium | Baseline only |
| `BRS-02` | `33` | `9` | `919` | `147.2917` | `6.2393` | `523.93%` | `145` | `0` | Low | Both |
| `BRS-06` | `30` | `6` | `877` | `143.6667` | `6.1044` | `510.44%` | `396` | `1` | Medium | Baseline only |
| `BRS-02` | `34` | `10` | `1,028` | `179.5417` | `5.7257` | `472.57%` | `150` | `0` | Low | Both |
| `BRS-18` | `30` | `6` | `997` | `184.7917` | `5.3953` | `439.53%` | `1,137` | `0` | Low | Baseline only |
| `BRS-13` | `34` | `10` | `949` | `178.3750` | `5.3203` | `432.03%` | `111` | `1` | High | Both |
| `BRS-13` | `24` | `0` | `426` | `81.0417` | `5.2566` | `425.66%` | `46` | `0` | High | Both |
| `BRS-02` | `31` | `7` | `549` | `105.5417` | `5.2017` | `420.17%` | `30` | `0` | Low | Both |
| `BRS-01` | `35` | `11` | `1,566` | `307.3333` | `5.0954` | `409.54%` | `105` | `2` | Low | Both |
| `BRS-13` | `32` | `8` | `617` | `122.0000` | `5.0574` | `405.74%` | `93` | `1` | High | Both |
| `BRS-02` | `35` | `11` | `980` | `216.1250` | `4.5344` | `353.44%` | `154` | `0` | Low | Both |
| `BRS-13` | `35` | `11` | `964` | `213.2917` | `4.5196` | `351.96%` | `119` | `4` | High | Both |
| `BRS-01` | `36` | `12` | `1,611` | `368.2083` | `4.3752` | `337.52%` | `95` | `1` | Low | Both |
| `BRS-02` | `32` | `8` | `542` | `127.1667` | `4.2621` | `326.21%` | `59` | `0` | Low | Both |
| `BRS-06` | `28` | `4` | `516` | `127.2917` | `4.0537` | `305.37%` | `184` | `2` | Medium | Baseline only |

---

## 5. Independent Python vs. PostgreSQL Validation

Recomputed directly from `data/processed/transactions_scored.csv` and `data/processed/segment_profile.csv`:

| Check | Result | Status |
|---|---:|---|
| Dense grid rows / segments / hours | `960` / `20` / `48` each | **PASS** |
| Zero-volume hours preserved | `143` | **PASS** |
| First-hour `history_hours = 0`, `baseline_avg IS NULL` | `20 / 20` segments | **PASS** |
| Zero-baseline rows handled without error | `2` (`BRS-06 h=1`, `BRS-18 h=1`) | **PASS** |
| Eligible rows (`history >= 12 AND txn_count >= 20`) | `547` | **PASS** |
| Detected spikes count | `24` | **PASS** |
| Row-by-row parity across all `24` spikes (`txn_count`, `fraud_count`, `same_hour_prev_day`, `risk_tier`, `spike_type`) | `24 / 24` exact (`0` diffs) | **PASS** |
| Max abs diff: `baseline_avg`, `spike_ratio`, `pct_change` | `0.0000` / `0.0000` / `0.00` | **PASS** |
| Determinism (two consecutive CSV export SHA-256) | `f52d18fdc2fe...8480b5a5f614` (identical) | **PASS** |

---

## 6. Limitations & Analytical Caveats

- **Query 2b non-executability:** `sql/02b_volume_spike_30day_production.sql` preserves the official PRD production schema (`payments.transactions`, `txn_ts`, `merchant_id`, 30-day trailing window) and cannot run against the 48-hour anonymised `fraud_txn` table.
- **Day 0 → Day 1 shift:** All `24` detected spikes occur during `hour_index 24–36` inside segments that had substantial empty-hour gaps in Day 0. In particular, `BRS-18` at `hour_index = 30` (`997` txns) is actually *lower* than `same_hour_prev_day` (`1,137`) — illustrating why the `spike_type` flag distinguishing *baseline only* vs *baseline AND yesterday* is essential.
- **Volume spike ≠ fraud spike:** Most detected spikes occur in Low-risk segments (`13 / 24`) with low fraud counts (`16` total fraud across `22,271` spike-hour txns); volume anomalies should be combined with risk-tier and fraud-probability signals.

---

## 7. Screenshots

- [w2_day8_q2_results.png](screenshots/w2_day8_q2_results.png) — Top spikes ranked by `spike_ratio` (colored by `spike_type`) and segment-level spike/fraud summary.
- [w2_day8_q2_validation.png](screenshots/w2_day8_q2_validation.png) — Dense-grid funnel, 10/10 SQL vs. Python validation checks, determinism SHA-256, and Query 2b status.
