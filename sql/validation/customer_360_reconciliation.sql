-- Source-to-target reconciliation for one Customer 360 snapshot.
--
-- source_value is computed directly from the raw tables, independently of the
-- Customer 360 logic. target_value is the sum of the feature over all customers
-- in the snapshot. Any join fan-out or leakage of future activity would make
-- them differ.
-- Parameter: :snapshot_date

WITH
w AS (
    SELECT :snapshot_date                    AS s,
           date(:snapshot_date, '-30 days')  AS d30,
           date(:snapshot_date, '-90 days')  AS d90,
           date(:snapshot_date, '-180 days') AS d180
),
tx AS (SELECT t.* FROM transactions t, w WHERE t.transaction_date <= w.s),
ev AS (SELECT e.* FROM loyalty_events e, w WHERE e.event_date <= w.s),
x  AS (SELECT * FROM customer_360 WHERE snapshot_date = :snapshot_date)

SELECT 'customer_count' AS metric,
       (SELECT COUNT(*) FROM customers, w WHERE registration_date <= w.s) AS source_value,
       (SELECT COUNT(*) FROM x) AS target_value
UNION ALL
SELECT 'customers_with_purchase_history',
       (SELECT COUNT(DISTINCT customer_id) FROM tx),
       (SELECT COUNT(*) FROM x WHERE days_since_last_purchase IS NOT NULL)
UNION ALL
SELECT 'transaction_count_30d',
       (SELECT COUNT(*) FROM tx, w WHERE transaction_date > w.d30),
       (SELECT SUM(transaction_count_30d) FROM x)
UNION ALL
SELECT 'transaction_count_90d',
       (SELECT COUNT(*) FROM tx, w WHERE transaction_date > w.d90),
       (SELECT SUM(transaction_count_90d) FROM x)
UNION ALL
SELECT 'transaction_count_180d',
       (SELECT COUNT(*) FROM tx, w WHERE transaction_date > w.d180),
       (SELECT SUM(transaction_count_180d) FROM x)
UNION ALL
SELECT 'transaction_count_previous_90d',
       (SELECT COUNT(*) FROM tx, w WHERE transaction_date > w.d180 AND transaction_date <= w.d90),
       (SELECT SUM(transaction_count_previous_90d) FROM x)
UNION ALL
SELECT 'spending_90d',
       (SELECT ROUND(SUM(transaction_amount), 2) FROM tx, w WHERE transaction_date > w.d90),
       (SELECT ROUND(SUM(spending_90d), 2) FROM x)
UNION ALL
SELECT 'spending_180d',
       (SELECT ROUND(SUM(transaction_amount), 2) FROM tx, w WHERE transaction_date > w.d180),
       (SELECT ROUND(SUM(spending_180d), 2) FROM x)
UNION ALL
SELECT 'online_transaction_count_180d',
       (SELECT COUNT(*) FROM tx, w WHERE transaction_date > w.d180 AND sales_channel = 'Online'),
       (SELECT SUM(ROUND(online_transaction_share_180d * transaction_count_180d)) FROM x)
UNION ALL
SELECT 'loyalty_activity_count_180d',
       (SELECT COUNT(*) FROM ev, w WHERE event_date > w.d180 AND event_type IN ('purchase_earn', 'redemption')),
       (SELECT SUM(loyalty_activity_count_180d) FROM x)
UNION ALL
SELECT 'loyalty_activity_count_previous_90d',
       (SELECT COUNT(*) FROM ev, w WHERE event_date > w.d180 AND event_date <= w.d90
                                     AND event_type IN ('purchase_earn', 'redemption')),
       (SELECT SUM(loyalty_activity_count_previous_90d) FROM x)
UNION ALL
SELECT 'points_earned_180d',
       (SELECT SUM(points_earned) FROM ev, w WHERE event_date > w.d180),
       (SELECT SUM(points_earned_180d) FROM x)
UNION ALL
SELECT 'points_redeemed_180d',
       (SELECT SUM(points_redeemed) FROM ev, w WHERE event_date > w.d180),
       (SELECT SUM(points_redeemed_180d) FROM x)
UNION ALL
SELECT 'redemption_count_180d',
       (SELECT COUNT(*) FROM ev, w WHERE event_date > w.d180 AND event_type = 'redemption'),
       (SELECT SUM(redemption_count_180d) FROM x);
