-- =============================================================================
-- Week 2 - Day 8: PRD Section 10.2 — Query 2 (Dense Hourly Grid & Volume Spikes)
-- Project : fraud-risk-analytics (Visa Credit Card Fraud Detection)
-- Source  : Official Visa PRD Section 10.2, Query 2
--
-- Usage:
--   psql -h 127.0.0.1 -p 5432 -U postgres -d fraud_risk_analytics \
--        -v ON_ERROR_STOP=1 -f sql/02_volume_spike_detection.sql
--
-- Methodology notes:
--   * Builds a dense 960-row grid (20 risk segments x 48 hour indexes 0..47)
--     so zero-volume hours are explicitly preserved in the 24-hour baseline.
--   * Uses COUNT(t.txn_id), NOT COUNT(*), so empty hours evaluate to 0.
--   * Uses literal ROWS BETWEEN 24 PRECEDING AND 1 PRECEDING over the dense
--     grid (PostgreSQL does not allow a parameter expression inside the frame
--     clause); the current hour is strictly excluded from its own baseline.
-- =============================================================================

\set ON_ERROR_STOP on

WITH params AS (
    SELECT
        4.0::numeric AS spike_multiplier,
        24           AS baseline_hours,
        12           AS min_history_hours,
        20           AS min_volume
),
grid AS (
    SELECT
        s.risk_segment,
        gs.hour_index
    FROM (SELECT DISTINCT risk_segment FROM fraud_txn) AS s
    CROSS JOIN generate_series(0, 47) AS gs(hour_index)
),
hourly_volume AS (
    SELECT
        g.risk_segment,
        g.hour_index,
        (g.hour_index % 24) AS hour_of_day,
        COUNT(t.txn_id) AS txn_count,
        COALESCE(SUM(t.is_fraud), 0) AS fraud_count,
        COALESCE(SUM(t.amount), 0)::numeric(16, 2) AS txn_amount
    FROM grid AS g
    LEFT JOIN fraud_txn AS t
        ON g.risk_segment = t.risk_segment
       AND g.hour_index = t.hour_index
    GROUP BY g.risk_segment, g.hour_index
),
baseline AS (
    SELECT
        hv.risk_segment,
        hv.hour_index,
        hv.hour_of_day,
        hv.txn_count,
        hv.fraud_count,
        hv.txn_amount,
        AVG(hv.txn_count) OVER (
            PARTITION BY hv.risk_segment
            ORDER BY hv.hour_index
            ROWS BETWEEN 24 PRECEDING AND 1 PRECEDING
        ) AS baseline_avg,
        COUNT(*) OVER (
            PARTITION BY hv.risk_segment
            ORDER BY hv.hour_index
            ROWS BETWEEN 24 PRECEDING AND 1 PRECEDING
        ) AS history_hours,
        LAG(hv.txn_count, 24) OVER (
            PARTITION BY hv.risk_segment
            ORDER BY hv.hour_index
        ) AS same_hour_prev_day
    FROM hourly_volume AS hv
),
scored AS (
    SELECT
        b.risk_segment,
        b.hour_index,
        b.hour_of_day,
        b.txn_count,
        b.fraud_count,
        b.txn_amount,
        b.baseline_avg,
        b.history_hours,
        b.same_hour_prev_day,
        (b.txn_count::numeric / NULLIF(b.baseline_avg, 0)) AS spike_ratio,
        ((b.txn_count::numeric - b.baseline_avg) / NULLIF(b.baseline_avg, 0)) * 100.0 AS pct_change,
        p.spike_multiplier,
        p.min_history_hours,
        p.min_volume
    FROM baseline AS b
    CROSS JOIN params AS p
)
SELECT
    s.risk_segment,
    s.hour_index,
    s.hour_of_day,
    s.txn_count,
    ROUND(s.baseline_avg, 4) AS baseline_avg,
    ROUND(s.spike_ratio, 4) AS spike_ratio,
    ROUND(s.pct_change, 2) AS pct_change,
    s.same_hour_prev_day,
    s.fraud_count,
    sp.risk_tier,
    CASE
        WHEN s.same_hour_prev_day IS NOT NULL
             AND s.same_hour_prev_day > 0
             AND (s.txn_count::numeric / s.same_hour_prev_day) >= s.spike_multiplier
            THEN 'Spike vs baseline AND vs same hour yesterday'
        ELSE 'Spike vs baseline only'
    END AS spike_type
FROM scored AS s
JOIN segment_profile AS sp
    ON s.risk_segment = sp.risk_segment
WHERE s.history_hours >= s.min_history_hours
  AND s.txn_count >= s.min_volume
  AND s.spike_ratio >= s.spike_multiplier
ORDER BY s.spike_ratio DESC, s.risk_segment, s.hour_index;
