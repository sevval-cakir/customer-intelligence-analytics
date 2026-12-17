-- Descriptive profile of the loaded data (record counts, date ranges, mix).
-- Format: every query starts with "-- query: <name>".

-- query: record_counts
SELECT 'customers' AS table_name, COUNT(*) AS row_count FROM customers
UNION ALL SELECT 'transactions', COUNT(*) FROM transactions
UNION ALL SELECT 'loyalty_events', COUNT(*) FROM loyalty_events;

-- query: date_ranges
SELECT 'customers.registration_date' AS column_name,
       MIN(registration_date) AS min_date, MAX(registration_date) AS max_date FROM customers
UNION ALL SELECT 'transactions.transaction_date', MIN(transaction_date), MAX(transaction_date) FROM transactions
UNION ALL SELECT 'loyalty_events.event_date', MIN(event_date), MAX(event_date) FROM loyalty_events;

-- query: transaction_amount_summary
SELECT ROUND(MIN(transaction_amount), 2) AS min_amount,
       ROUND(AVG(transaction_amount), 2) AS avg_amount,
       ROUND(MAX(transaction_amount), 2) AS max_amount,
       ROUND(SUM(transaction_amount), 2) AS total_revenue
FROM transactions;

-- query: loyalty_event_types
SELECT event_type, COUNT(*) AS events,
       SUM(points_earned) AS points_earned, SUM(points_redeemed) AS points_redeemed
FROM loyalty_events GROUP BY event_type ORDER BY events DESC;

-- query: transaction_loyalty_link_rate
SELECT COUNT(*) AS transactions,
       SUM(e.transaction_id IS NOT NULL) AS linked_to_loyalty,
       ROUND(100.0 * SUM(e.transaction_id IS NOT NULL) / COUNT(*), 1) AS linked_pct
FROM transactions t
LEFT JOIN (SELECT DISTINCT transaction_id FROM loyalty_events
           WHERE event_type = 'purchase_earn') e USING (transaction_id);

-- query: membership_tier_mix
SELECT membership_tier, COUNT(*) AS customers,
       ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM customers), 1) AS pct
FROM customers GROUP BY membership_tier ORDER BY customers DESC;

-- query: sales_channel_mix
SELECT sales_channel, COUNT(*) AS transactions,
       ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM transactions), 1) AS pct
FROM transactions GROUP BY sales_channel;

-- query: customers_without_purchases
SELECT COUNT(*) AS customers_without_purchases
FROM customers c
WHERE NOT EXISTS (SELECT 1 FROM transactions t WHERE t.customer_id = c.customer_id);

-- query: activity_status_at_snapshots
-- Share of customers (registered by the snapshot) with no purchase in the
-- following 6 months. Preview of the outcome rate used later for modeling.
WITH snapshots(snapshot_date, horizon_end) AS (
    VALUES (:train_snapshot, :train_horizon_end), (:test_snapshot, :test_horizon_end)
)
SELECT s.snapshot_date,
       COUNT(*) AS customers_registered,
       SUM(NOT EXISTS (SELECT 1 FROM transactions t
                       WHERE t.customer_id = c.customer_id
                         AND t.transaction_date >  s.snapshot_date
                         AND t.transaction_date <= s.horizon_end)) AS inactive_next_6m,
       ROUND(100.0 * SUM(NOT EXISTS (SELECT 1 FROM transactions t
                       WHERE t.customer_id = c.customer_id
                         AND t.transaction_date >  s.snapshot_date
                         AND t.transaction_date <= s.horizon_end)) / COUNT(*), 1) AS inactive_pct
FROM snapshots s
JOIN customers c ON c.registration_date <= s.snapshot_date
GROUP BY s.snapshot_date;
