-- =============================================================================
-- Week 2 - Day 6: PostgreSQL Schema, Client-Side CSV Load & Indexing
-- Project : fraud-risk-analytics (Visa Credit Card Fraud Detection)
-- Source  : Official Visa PRD Section 10.1
--
-- Usage (from repository root with PostgreSQL 15+ client psql):
--   psql -h 127.0.0.1 -p 5432 -U postgres -d fraud_risk_analytics \
--        -v ON_ERROR_STOP=1 -f sql/00_schema_and_load.sql
--
-- Note: Uses client-side \copy (not server-side COPY) so no superuser file
--       privileges are required and paths resolve relative to the repo root.
-- =============================================================================

\set ON_ERROR_STOP on

-- -----------------------------------------------------------------------------
-- 1. Core Transaction Table: fraud_txn (scored OOF transactions)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS fraud_txn (
    txn_id            BIGINT PRIMARY KEY,
    time_seconds      DOUBLE PRECISION NOT NULL CHECK (time_seconds >= 0),
    day_index         SMALLINT NOT NULL CHECK (day_index >= 0),
    hour_index        SMALLINT NOT NULL CHECK (hour_index >= 0),
    hour_of_day       SMALLINT NOT NULL CHECK (hour_of_day BETWEEN 0 AND 23),
    amount            NUMERIC(14, 2) NOT NULL CHECK (amount >= 0),
    risk_segment      VARCHAR(10) NOT NULL CHECK (risk_segment ~ '^BRS-[0-9]{2}$'),
    is_fraud          SMALLINT NOT NULL CHECK (is_fraud IN (0, 1)),
    fraud_probability DOUBLE PRECISION NOT NULL CHECK (fraud_probability >= 0.0 AND fraud_probability <= 1.0),
    risk_score        NUMERIC(6, 2) NOT NULL CHECK (risk_score >= 0.00 AND risk_score <= 100.00)
);

-- -----------------------------------------------------------------------------
-- 2. Segment Risk Profile Table: segment_profile (20 BRS segments)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS segment_profile (
    risk_segment          VARCHAR(10) PRIMARY KEY CHECK (risk_segment ~ '^BRS-[0-9]{2}$'),
    txn_count             INTEGER NOT NULL CHECK (txn_count >= 0),
    fraud_count           INTEGER NOT NULL CHECK (fraud_count >= 0 AND fraud_count <= txn_count),
    total_amount          NUMERIC(16, 2) NOT NULL CHECK (total_amount >= 0),
    avg_amount            NUMERIC(14, 2) NOT NULL CHECK (avg_amount >= 0),
    fraud_loss            NUMERIC(16, 2) NOT NULL CHECK (fraud_loss >= 0),
    avg_fraud_probability DOUBLE PRECISION NOT NULL CHECK (avg_fraud_probability >= 0.0 AND avg_fraud_probability <= 1.0),
    fraud_rate            DOUBLE PRECISION NOT NULL CHECK (fraud_rate >= 0.0 AND fraud_rate <= 1.0),
    risk_lift             NUMERIC(10, 4) NOT NULL CHECK (risk_lift >= 0),
    risk_tier             VARCHAR(10) NOT NULL CHECK (risk_tier IN ('High', 'Medium', 'Low'))
);

-- -----------------------------------------------------------------------------
-- 3. Client-Side CSV Loading (\copy) — Week 1 Final Exports
--    Column order matches data/processed/transactions_scored.csv and
--    data/processed/segment_profile.csv exactly.
-- -----------------------------------------------------------------------------
\copy fraud_txn (txn_id, time_seconds, day_index, hour_index, hour_of_day, amount, risk_segment, is_fraud, fraud_probability, risk_score) FROM 'data/processed/transactions_scored.csv' WITH (FORMAT csv, HEADER true);

\copy segment_profile (risk_segment, txn_count, fraud_count, total_amount, avg_amount, fraud_loss, avg_fraud_probability, fraud_rate, risk_lift, risk_tier) FROM 'data/processed/segment_profile.csv' WITH (FORMAT csv, HEADER true);

-- -----------------------------------------------------------------------------
-- 4. PRD-Prescribed Indexes (Section 10.1)
-- -----------------------------------------------------------------------------
CREATE INDEX IF NOT EXISTS idx_txn_segment_hour
    ON fraud_txn (risk_segment, hour_index);

CREATE INDEX IF NOT EXISTS idx_txn_hour_of_day
    ON fraud_txn (hour_of_day);

CREATE INDEX IF NOT EXISTS idx_txn_probability
    ON fraud_txn (fraud_probability);

-- -----------------------------------------------------------------------------
-- 5. Refresh Planner Statistics
-- -----------------------------------------------------------------------------
ANALYZE fraud_txn;
ANALYZE segment_profile;

-- -----------------------------------------------------------------------------
-- 6. Golden-Number Reconciliation Check (PRD Section 10)
-- -----------------------------------------------------------------------------
SELECT
    COUNT(*) AS total_transactions,
    SUM(CASE WHEN is_fraud = 1 THEN 1 ELSE 0 END) AS fraud_count,
    SUM(CASE WHEN is_fraud = 0 THEN 1 ELSE 0 END) AS legitimate_count,
    ROUND(SUM(CASE WHEN is_fraud = 1 THEN amount ELSE 0 END), 2) AS total_fraud_loss,
    COUNT(DISTINCT risk_segment) AS distinct_segments
FROM fraud_txn;
