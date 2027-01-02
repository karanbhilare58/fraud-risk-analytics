-- =============================================================================
-- Week 2 - Day 8: PRD Section 10.2 — Query 2b (30-Day Production Variant)
-- Project : fraud-risk-analytics (Visa Credit Card Fraud Detection)
-- Source  : Official Visa PRD Section 10.2, Query 2b
--
-- IMPORTANT EXECUTION NOTICE:
--   This production reference query CANNOT be executed against the current
--   48-hour fraud_txn dataset in database `fraud_risk_analytics` because:
--     1. Schema/table `payments.transactions` does not exist in this project.
--     2. Columns `txn_ts` (real calendar timestamp) and `merchant_id` are not
--        present in the anonymised Kaggle creditcard dataset (`fraud_txn`).
--     3. Only ~48 hours of elapsed data exist, not a 30-day trailing window.
--   Table and column names are preserved verbatim from the official PRD.
-- =============================================================================

WITH daily_volume AS (
    SELECT
        merchant_id,
        DATE(txn_ts)::timestamp AS txn_date,
        COUNT(*) AS daily_txn_count
    FROM payments.transactions
    WHERE txn_ts >= (CURRENT_DATE - INTERVAL '31 days')
      AND txn_ts <  CURRENT_DATE
    GROUP BY merchant_id, DATE(txn_ts)
),
baseline AS (
    SELECT
        merchant_id,
        txn_date::date AS txn_date,
        daily_txn_count,
        AVG(daily_txn_count) OVER (
            PARTITION BY merchant_id
            ORDER BY txn_date
            RANGE BETWEEN INTERVAL '30 days' PRECEDING AND INTERVAL '1 day' PRECEDING
        ) AS baseline_avg_30d,
        COUNT(*) OVER (
            PARTITION BY merchant_id
            ORDER BY txn_date
            RANGE BETWEEN INTERVAL '30 days' PRECEDING AND INTERVAL '1 day' PRECEDING
        ) AS active_history_days
    FROM daily_volume
),
scored AS (
    SELECT
        merchant_id,
        txn_date,
        daily_txn_count,
        baseline_avg_30d,
        active_history_days,
        (daily_txn_count::numeric / NULLIF(baseline_avg_30d, 0)) AS spike_ratio,
        ((daily_txn_count::numeric - baseline_avg_30d) / NULLIF(baseline_avg_30d, 0)) * 100.0 AS pct_over_baseline
    FROM baseline
)
SELECT
    merchant_id,
    txn_date,
    daily_txn_count,
    ROUND(baseline_avg_30d, 2) AS baseline_avg_30d,
    active_history_days,
    ROUND(spike_ratio, 2) AS spike_ratio,
    ROUND(pct_over_baseline, 2) AS pct_over_baseline
FROM scored
WHERE txn_date = CURRENT_DATE - 1
  AND active_history_days >= 14
  AND spike_ratio >= 4.0
ORDER BY pct_over_baseline DESC;
