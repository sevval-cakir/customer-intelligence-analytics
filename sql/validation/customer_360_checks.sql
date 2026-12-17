-- Customer 360 validation checks, run once per snapshot.
--
-- Each check returns the number of violating records; 0 = pass.
-- Parameter: :snapshot_date
-- Format: "-- check: <name>" and "-- description: <text>" (same as source_data_checks.sql).

-- check: c360_duplicate_customer_snapshot
-- description: One row per customer per snapshot (no fan-out or duplicate loads)
SELECT COUNT(*) - COUNT(DISTINCT customer_id)
FROM customer_360 WHERE snapshot_date = :snapshot_date;

-- check: c360_missing_registered_customers
-- description: Every customer registered on or before the snapshot is present
SELECT COUNT(*) FROM customers c
WHERE c.registration_date <= :snapshot_date
  AND NOT EXISTS (SELECT 1 FROM customer_360 x
                  WHERE x.customer_id = c.customer_id AND x.snapshot_date = :snapshot_date);

-- check: c360_registered_after_snapshot
-- description: No customer registered after the snapshot is included
SELECT COUNT(*) FROM customer_360
WHERE snapshot_date = :snapshot_date AND registration_date > snapshot_date;

-- check: c360_future_activity
-- description: No recency or tenure value points to a date after the snapshot
SELECT COUNT(*) FROM customer_360
WHERE snapshot_date = :snapshot_date
  AND (days_since_last_purchase < 0 OR days_since_last_loyalty_activity < 0 OR customer_tenure_days < 0);

-- check: c360_last_purchase_mismatch
-- description: Purchase recency matches the latest source transaction on or before the snapshot
SELECT COUNT(*) FROM customer_360 x
LEFT JOIN (SELECT customer_id, MAX(transaction_date) AS last_date
           FROM transactions WHERE transaction_date <= :snapshot_date
           GROUP BY customer_id) s USING (customer_id)
WHERE x.snapshot_date = :snapshot_date
  AND x.days_since_last_purchase IS NOT CAST(julianday(:snapshot_date) - julianday(s.last_date) AS INTEGER);

-- check: c360_missing_required_values
-- description: Attributes, counts, spending and points are never NULL
SELECT COUNT(*) FROM customer_360
WHERE snapshot_date = :snapshot_date
  AND (registration_date IS NULL OR customer_tenure_days IS NULL OR region IS NULL OR acquisition_channel IS NULL
       OR transaction_count_30d IS NULL OR transaction_count_90d IS NULL OR transaction_count_180d IS NULL
       OR spending_90d IS NULL OR spending_180d IS NULL
       OR loyalty_activity_count_30d IS NULL OR loyalty_activity_count_90d IS NULL OR loyalty_activity_count_180d IS NULL
       OR points_earned_180d IS NULL OR points_redeemed_180d IS NULL OR redemption_count_180d IS NULL
       OR transaction_count_previous_90d IS NULL OR loyalty_activity_count_previous_90d IS NULL
       OR purchase_activity_change IS NULL OR loyalty_activity_change IS NULL);

-- check: c360_negative_values
-- description: Counts, spending and points are non-negative
SELECT COUNT(*) FROM customer_360
WHERE snapshot_date = :snapshot_date
  AND MIN(transaction_count_30d, transaction_count_90d, transaction_count_180d, transaction_count_previous_90d,
          spending_90d, spending_180d,
          loyalty_activity_count_30d, loyalty_activity_count_90d, loyalty_activity_count_180d,
          loyalty_activity_count_previous_90d, points_earned_180d, points_redeemed_180d, redemption_count_180d) < 0;

-- check: c360_window_nesting
-- description: Shorter windows never exceed longer ones (30d <= 90d <= 180d)
SELECT COUNT(*) FROM customer_360
WHERE snapshot_date = :snapshot_date
  AND (transaction_count_30d > transaction_count_90d
       OR transaction_count_90d > transaction_count_180d
       OR transaction_count_90d + transaction_count_previous_90d <> transaction_count_180d
       OR spending_90d > spending_180d + 0.005
       OR loyalty_activity_count_30d > loyalty_activity_count_90d
       OR loyalty_activity_count_90d > loyalty_activity_count_180d
       OR loyalty_activity_count_90d + loyalty_activity_count_previous_90d <> loyalty_activity_count_180d
       OR redemption_count_180d > loyalty_activity_count_180d);

-- check: c360_invalid_feature_ranges
-- description: Shares in [0, 1], change scores in [-1, 1], averages positive
SELECT COUNT(*) FROM customer_360
WHERE snapshot_date = :snapshot_date
  AND (online_transaction_share_180d NOT BETWEEN 0 AND 1
       OR purchase_activity_change NOT BETWEEN -1 AND 1
       OR loyalty_activity_change  NOT BETWEEN -1 AND 1
       OR average_transaction_value_180d <= 0
       OR customer_tenure_days > julianday(:snapshot_date) - julianday(:start_date));

-- check: c360_no_activity_handling
-- description: NULLs are used only where activity is absent, and always where it is absent
SELECT COUNT(*) FROM customer_360
WHERE snapshot_date = :snapshot_date
  AND (   (transaction_count_180d = 0 AND (average_transaction_value_180d IS NOT NULL OR online_transaction_share_180d IS NOT NULL))
       OR (transaction_count_180d > 0 AND (average_transaction_value_180d IS NULL OR online_transaction_share_180d IS NULL))
       OR (days_since_last_purchase IS NULL AND transaction_count_180d > 0)
       OR (days_since_last_purchase > 180 AND transaction_count_180d > 0)
       OR (days_since_last_loyalty_activity IS NULL AND loyalty_activity_count_180d > 0)
       OR (days_since_last_loyalty_activity > 180 AND loyalty_activity_count_180d > 0));
