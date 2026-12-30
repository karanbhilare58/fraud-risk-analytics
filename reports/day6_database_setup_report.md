# Week 2 — Day 6: PostgreSQL Environment & Data Loading Report

**Project:** Visa Credit Card Fraud Detection (`fraud-risk-analytics`)  
**Base Commit (Week 1 Final):** `31ffe705e4211e63209b61cd9ad633bb809214ed`  
**Generated (UTC):** `2026-12-30T04:34:00+00:00`

> **Security note:** No database passwords, connection strings with credentials, or secrets are stored in this report, SQL scripts, JSON audit, screenshots, or Git history. Local container credentials reside exclusively in gitignored `.env` (`chmod 600`).

---

## 1. PostgreSQL Environment Setup

- Native PostgreSQL (`psql`, `pg_isready`, `postgres`) was not pre-installed on the Ubuntu 24.04.5 LTS host and non-interactive `sudo` required a password.
- Per user approval, PostgreSQL 16 was launched via Docker using the official `postgres:16` image:
  - **Container name:** `fraud-risk-postgres` (persistent named volume: `fraud_risk_pgdata`)
  - **Binding:** `127.0.0.1:5432` (loopback only)
  - **Server version:** `PostgreSQL 16.16 (Debian 16.16-1.pgdg13+1) on x86_64-pc-linux-gnu`
  - **Service status:** `/var/run/postgresql:5432 - accepting connections`
  - **Database created:** `fraud_risk_analytics` (checked for existence before creating; no existing DB dropped or overwritten)

*(Note: `psycopg` / `psycopg2` / `SQLAlchemy` were not installed in `.venv`; none were required for Day 6 since loading and reconciliation executed directly via `psql` client-side `\copy`.)*

---

## 2. Schema, Client-Side `\copy` Load & Indexing

Script created: [sql/00_schema_and_load.sql](../sql/00_schema_and_load.sql)

### Tables Loaded

| Table | Source CSV | Rows Loaded | Table Size | Index Size | Last `ANALYZE` (UTC) |
|---|---|---:|---:|---:|---|
| `fraud_txn` | `data/processed/transactions_scored.csv` | `283,726` | `23 MB` | `16 MB` | `2026-12-30 04:41:48+00` |
| `segment_profile` | `data/processed/segment_profile.csv` | `20` | `8,192 bytes` | `16 kB` | `2026-12-30 04:33:51+00` |

- Loading used PostgreSQL client-side `\copy` (not server-side `COPY`) with explicit column lists matching the exact Week 1 CSV exports.
- Primary keys and `CHECK` constraints enforce non-negativity, `hour_of_day BETWEEN 0 AND 23`, `is_fraud IN (0, 1)`, `risk_segment ~ '^BRS-[0-9]{2}$'`, `fraud_probability BETWEEN 0.0 AND 1.0`, `risk_score BETWEEN 0.00 AND 100.00`, `fraud_count <= txn_count`, and `risk_tier IN ('High', 'Medium', 'Low')`.
- Monetary columns use exact `NUMERIC` types to eliminate floating-point drift during reconciliation.

### Indexes Verified

| Table | Index Name | Definition |
|---|---|---|
| `fraud_txn` | `fraud_txn_pkey` | `UNIQUE btree (txn_id)` |
| `fraud_txn` | `idx_txn_segment_hour` | `btree (risk_segment, hour_index)` |
| `fraud_txn` | `idx_txn_hour_of_day` | `btree (hour_of_day)` |
| `fraud_txn` | `idx_txn_probability` | `btree (fraud_probability)` |
| `segment_profile` | `segment_profile_pkey` | `UNIQUE btree (risk_segment)` |

`ANALYZE fraud_txn;` and `ANALYZE segment_profile;` completed cleanly.

---

## 3. Reconciliation & Data-Quality Results

| Check | Value | Expected | Status |
|---|---:|---:|---|
| `fraud_txn_count` | `283,726` | `283,726` | **PASS** |
| `legitimate_count` | `283,253` | `283,253` | **PASS** |
| `fraud_count` | `473` | `473` | **PASS** |
| `total_fraud_loss` | `58,591.39` | `58,591.39` | **PASS** |
| `total_amount` | `25,102,001.68` | `25,102,001.68` | **PASS** |
| `distinct_segments_fraud_txn` | `20` | `20` | **PASS** |
| `segment_profile_rows` | `20` | `20` | **PASS** |
| `duplicate_txn_ids` | `0` | `0` | **PASS** |
| `null_required_cols_fraud_txn` | `0` | `0` | **PASS** |
| `prob_out_of_range` (`[0, 1]`) | `0` | `0` | **PASS** |
| `risk_score_out_of_range` (`[0, 100]`) | `0` | `0` | **PASS** |
| `segment_profile_txn_sum` | `283,726` | `283,726` | **PASS** |
| `segment_profile_fraud_sum` | `473` | `473` | **PASS** |
| `segment_profile_loss_sum` | `58,591.39` | `58,591.39` | **PASS** |
| Cross-table mismatched segments (`fraud_txn` vs `segment_profile`) | `0` | `0` | **PASS** |

---

## 4. Visual Evidence

- [w2_database_reconciliation.png](screenshots/w2_database_reconciliation.png) — Summary card of PostgreSQL 16 reconciliation checks, golden KPIs, table/index footprints, and segment risk-tier counts.

---

## 5. Restrictions Respected

- No Week 2 analytical queries (Query 1, Query 2, Query 2b, Query 3) or reporting views were created yet.
- Zero Week 1 data, scripts, models, or notebooks were modified.
- Golden numbers remain unchanged.
- No credentials were written to tracked files.
- Nothing was committed or pushed to GitHub.
