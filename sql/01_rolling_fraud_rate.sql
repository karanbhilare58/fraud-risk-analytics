-- =============================================================================
-- Week 2 - Day 7: PRD Section 10.2 — Query 1 (3-Hour Rolling Fraud Rate)
-- Project : fraud-risk-analytics (Visa Credit Card Fraud Detection)
-- Source  : Official Visa PRD Section 10.2, Query 1 ONLY
--
-- Usage:
--   psql -h 127.0.0.1 -p 5432 -U postgres -d fraud_risk_analytics \
--        -v ON_ERROR_STOP=1 -f sql/01_rolling_fraud_rate.sql
--
-- Notes:
--   * Uses RANGE BETWEEN 2 PRECEDING AND CURRENT ROW on integer hour_index
--     so the rolling window always spans [hour_index - 2, hour_index], even
--     when a segment has missing/empty hours (unlike ROWS BETWEEN, which
--     counts preceding table rows regardless of hour gaps).
--   * Primary metric    : Weighted rolling fraud rate (SUM(fraud) / SUM(txn))
--   * Comparison metric : Unweighted simple average of hourly fraud rates
-- =============================================================================

\set ON_ERROR_STOP on

-- -----------------------------------------------------------------------------
-- Query 1A: Full 3-Hour Rolling Fraud Rate by Segment and Hour Index
-- -----------------------------------------------------------------------------
WITH hourly_segment AS (
    SELECT
        risk_segment,
        hour_index,
        COUNT(*) AS txn_count,
        SUM(CASE WHEN is_fraud = 1 THEN 1 ELSE 0 END) AS fraud_count,
        ROUND(SUM(CASE WHEN is_fraud = 1 THEN amount ELSE 0 END), 2) AS fraud_loss,
        (
            SUM(CASE WHEN is_fraud = 1 THEN 1 ELSE 0 END)::numeric
            / NULLIF(COUNT(*), 0)
        ) AS hourly_fraud_rate
    FROM fraud_txn
    GROUP BY risk_segment, hour_index
),
rolling AS (
    SELECT
        risk_segment,
        hour_index,
        txn_count,
        fraud_count,
        fraud_loss,
        hourly_fraud_rate,
        COUNT(*) OVER w AS window_hours_present,
        SUM(txn_count) OVER w AS txn_3h,
        SUM(fraud_count) OVER w AS fraud_3h,
        ROUND(SUM(fraud_loss) OVER w, 2) AS fraud_loss_3h,
        (
            SUM(fraud_count) OVER w::numeric
            / NULLIF(SUM(txn_count) OVER w, 0)
        ) AS rolling_fraud_rate_weighted,
        AVG(hourly_fraud_rate) OVER w AS rolling_fraud_rate_simple_avg
    FROM hourly_segment
    WINDOW w AS (
        PARTITION BY risk_segment
        ORDER BY hour_index
        RANGE BETWEEN 2 PRECEDING AND CURRENT ROW
    )
)
SELECT
    risk_segment,
    hour_index,
    window_hours_present,
    txn_count,
    fraud_count,
    fraud_loss,
    ROUND(hourly_fraud_rate, 6) AS hourly_fraud_rate,
    txn_3h,
    fraud_3h,
    fraud_loss_3h,
    ROUND(rolling_fraud_rate_weighted, 6) AS rolling_fraud_rate_weighted,
    ROUND(rolling_fraud_rate_weighted * 100.0, 4) AS rolling_fraud_rate_weighted_pct,
    ROUND(rolling_fraud_rate_simple_avg, 6) AS rolling_fraud_rate_simple_avg,
    ROUND(rolling_fraud_rate_simple_avg * 100.0, 4) AS rolling_fraud_rate_simple_avg_pct,
    ROUND((rolling_fraud_rate_weighted - rolling_fraud_rate_simple_avg) * 100.0, 4) AS weighted_minus_simple_pp
FROM rolling
ORDER BY risk_segment, hour_index;

-- -----------------------------------------------------------------------------
-- Query 1B (Follow-up): Peak Eligible 3-Hour Rolling Fraud-Rate Hour per Segment
-- Eligibility rule: txn_3h >= 100 | Tie-breaker: fraud_3h DESC, txn_3h DESC,
--                                               hour_index ASC
-- -----------------------------------------------------------------------------
WITH hourly_segment AS (
    SELECT
        risk_segment,
        hour_index,
        COUNT(*) AS txn_count,
        SUM(CASE WHEN is_fraud = 1 THEN 1 ELSE 0 END) AS fraud_count,
        ROUND(SUM(CASE WHEN is_fraud = 1 THEN amount ELSE 0 END), 2) AS fraud_loss,
        (
            SUM(CASE WHEN is_fraud = 1 THEN 1 ELSE 0 END)::numeric
            / NULLIF(COUNT(*), 0)
        ) AS hourly_fraud_rate
    FROM fraud_txn
    GROUP BY risk_segment, hour_index
),
rolling AS (
    SELECT
        risk_segment,
        hour_index,
        txn_count,
        fraud_count,
        fraud_loss,
        COUNT(*) OVER w AS window_hours_present,
        SUM(txn_count) OVER w AS txn_3h,
        SUM(fraud_count) OVER w AS fraud_3h,
        ROUND(SUM(fraud_loss) OVER w, 2) AS fraud_loss_3h,
        (
            SUM(fraud_count) OVER w::numeric
            / NULLIF(SUM(txn_count) OVER w, 0)
        ) AS rolling_fraud_rate_weighted,
        AVG(hourly_fraud_rate) OVER w AS rolling_fraud_rate_simple_avg
    FROM hourly_segment
    WINDOW w AS (
        PARTITION BY risk_segment
        ORDER BY hour_index
        RANGE BETWEEN 2 PRECEDING AND CURRENT ROW
    )
),
ranked AS (
    SELECT
        risk_segment,
        hour_index,
        window_hours_present,
        txn_3h,
        fraud_3h,
        fraud_loss_3h,
        ROUND(rolling_fraud_rate_weighted, 6) AS rolling_fraud_rate_weighted,
        ROUND(rolling_fraud_rate_weighted * 100.0, 4) AS rolling_fraud_rate_weighted_pct,
        ROUND(rolling_fraud_rate_simple_avg, 6) AS rolling_fraud_rate_simple_avg,
        ROUND(rolling_fraud_rate_simple_avg * 100.0, 4) AS rolling_fraud_rate_simple_avg_pct,
        ROUND((rolling_fraud_rate_weighted - rolling_fraud_rate_simple_avg) * 100.0, 4) AS weighted_minus_simple_pp,
        ROW_NUMBER() OVER (
            PARTITION BY risk_segment
            ORDER BY rolling_fraud_rate_weighted DESC, fraud_3h DESC, txn_3h DESC, hour_index ASC
        ) AS rn
    FROM rolling
    WHERE txn_3h >= 100
)
SELECT
    risk_segment,
    hour_index,
    window_hours_present,
    txn_3h,
    fraud_3h,
    fraud_loss_3h,
    rolling_fraud_rate_weighted,
    rolling_fraud_rate_weighted_pct,
    rolling_fraud_rate_simple_avg,
    rolling_fraud_rate_simple_avg_pct,
    weighted_minus_simple_pp
FROM ranked
WHERE rn = 1
ORDER BY rolling_fraud_rate_weighted DESC, fraud_3h DESC, risk_segment;
