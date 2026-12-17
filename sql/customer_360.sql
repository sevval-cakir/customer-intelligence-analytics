-- Customer 360: point-in-time customer features for ONE snapshot date.
--
-- Parameter: :snapshot_date (YYYY-MM-DD)
-- Grain:     one row per customer registered on or before :snapshot_date
--
-- Point-in-time rules
--   * Only activity dated on or before :snapshot_date is read.
--   * "Last N days" means the N days ending on the snapshot date (inclusive):
--         activity_date >  date(:snapshot_date, '-N days')
--     AND activity_date <= :snapshot_date
--   * "Previous 90 days" means days 91-180 before the snapshot.
--   * membership_tier is NOT used: it was derived from activity through the
--     final extract date and would leak future information.
--
-- Fan-out prevention
--   Transactions and loyalty events are aggregated to one row per customer in
--   separate CTEs BEFORE joining to the customer base. Joining raw transactions
--   to raw loyalty events would multiply rows (n purchases x m events) and
--   inflate spending and points.
--
-- Missing values
--   * Counts, spending and points default to 0 (no activity = zero activity).
--   * Recency is NULL when there is no activity at all. 0 means activity ON the
--     snapshot date, so NULL and 0 must stay distinct.
--   * Averages and shares are NULL when there were no purchases in the window
--     (undefined, not zero).

WITH
params AS (
    SELECT :snapshot_date                       AS snapshot_date,
           date(:snapshot_date, '-30 days')     AS start_30d,
           date(:snapshot_date, '-90 days')     AS start_90d,
           date(:snapshot_date, '-180 days')    AS start_180d
),

customer_base AS (
    SELECT c.customer_id,
           p.snapshot_date,
           c.registration_date,
           CAST(julianday(p.snapshot_date) - julianday(c.registration_date) AS INTEGER) AS customer_tenure_days,
           c.region,
           c.acquisition_channel
    FROM customers AS c
    CROSS JOIN params AS p
    WHERE c.registration_date <= p.snapshot_date
),

-- One row per customer: purchase behavior up to the snapshot.
transaction_features AS (
    SELECT t.customer_id,
           MAX(t.transaction_date)                                                       AS last_purchase_date,
           SUM(t.transaction_date > p.start_30d)                                          AS transaction_count_30d,
           SUM(t.transaction_date > p.start_90d)                                          AS transaction_count_90d,
           SUM(t.transaction_date > p.start_180d)                                         AS transaction_count_180d,
           SUM(t.transaction_date > p.start_180d AND t.transaction_date <= p.start_90d)   AS transaction_count_previous_90d,
           SUM(CASE WHEN t.transaction_date > p.start_90d  THEN t.transaction_amount ELSE 0 END) AS spending_90d,
           SUM(CASE WHEN t.transaction_date > p.start_180d THEN t.transaction_amount ELSE 0 END) AS spending_180d,
           SUM(t.transaction_date > p.start_180d AND t.sales_channel = 'Online')         AS online_count_180d
    FROM transactions AS t
    CROSS JOIN params AS p
    WHERE t.transaction_date <= p.snapshot_date
    GROUP BY t.customer_id
),

-- Qualifying behavioral activity = the customer acted (purchase_earn, redemption).
-- Enrollment, birthday and campaign bonuses are issued by the program and do not
-- show engagement, so they count toward points but not toward activity.
loyalty_events_tagged AS (
    SELECT e.*,
           e.event_type IN ('purchase_earn', 'redemption') AS is_qualifying
    FROM loyalty_events AS e
    CROSS JOIN params AS p
    WHERE e.event_date <= p.snapshot_date
),

-- One row per customer: loyalty behavior up to the snapshot.
loyalty_features AS (
    SELECT l.customer_id,
           MAX(CASE WHEN l.is_qualifying THEN l.event_date END)                                     AS last_loyalty_activity_date,
           SUM(l.is_qualifying AND l.event_date > p.start_30d)                                       AS loyalty_activity_count_30d,
           SUM(l.is_qualifying AND l.event_date > p.start_90d)                                       AS loyalty_activity_count_90d,
           SUM(l.is_qualifying AND l.event_date > p.start_180d)                                      AS loyalty_activity_count_180d,
           SUM(l.is_qualifying AND l.event_date > p.start_180d AND l.event_date <= p.start_90d)      AS loyalty_activity_count_previous_90d,
           SUM(CASE WHEN l.event_date > p.start_180d THEN l.points_earned   ELSE 0 END)             AS points_earned_180d,
           SUM(CASE WHEN l.event_date > p.start_180d THEN l.points_redeemed ELSE 0 END)             AS points_redeemed_180d,
           SUM(l.event_type = 'redemption' AND l.event_date > p.start_180d)                          AS redemption_count_180d
    FROM loyalty_events_tagged AS l
    CROSS JOIN params AS p
    GROUP BY l.customer_id
),

-- Both aggregates are at customer grain, so these LEFT JOINs cannot fan out.
-- LEFT JOIN keeps customers with no activity.
joined AS (
    SELECT b.*,
           t.last_purchase_date,
           COALESCE(t.transaction_count_30d, 0)              AS transaction_count_30d,
           COALESCE(t.transaction_count_90d, 0)              AS transaction_count_90d,
           COALESCE(t.transaction_count_180d, 0)             AS transaction_count_180d,
           COALESCE(t.transaction_count_previous_90d, 0)     AS transaction_count_previous_90d,
           COALESCE(t.spending_90d, 0)                       AS spending_90d,
           COALESCE(t.spending_180d, 0)                      AS spending_180d,
           COALESCE(t.online_count_180d, 0)                  AS online_count_180d,
           l.last_loyalty_activity_date,
           COALESCE(l.loyalty_activity_count_30d, 0)         AS loyalty_activity_count_30d,
           COALESCE(l.loyalty_activity_count_90d, 0)         AS loyalty_activity_count_90d,
           COALESCE(l.loyalty_activity_count_180d, 0)        AS loyalty_activity_count_180d,
           COALESCE(l.loyalty_activity_count_previous_90d, 0) AS loyalty_activity_count_previous_90d,
           COALESCE(l.points_earned_180d, 0)                 AS points_earned_180d,
           COALESCE(l.points_redeemed_180d, 0)               AS points_redeemed_180d,
           COALESCE(l.redemption_count_180d, 0)              AS redemption_count_180d
    FROM customer_base AS b
    LEFT JOIN transaction_features AS t ON t.customer_id = b.customer_id
    LEFT JOIN loyalty_features     AS l ON l.customer_id = b.customer_id
)

SELECT
    customer_id,
    snapshot_date,
    registration_date,
    customer_tenure_days,
    region,
    acquisition_channel,

    CAST(julianday(snapshot_date) - julianday(last_purchase_date) AS INTEGER)         AS days_since_last_purchase,
    transaction_count_30d,
    transaction_count_90d,
    transaction_count_180d,
    ROUND(spending_90d, 2)                                                             AS spending_90d,
    ROUND(spending_180d, 2)                                                            AS spending_180d,
    ROUND(spending_180d / NULLIF(transaction_count_180d, 0), 2)                        AS average_transaction_value_180d,
    ROUND(1.0 * online_count_180d / NULLIF(transaction_count_180d, 0), 4)              AS online_transaction_share_180d,

    CAST(julianday(snapshot_date) - julianday(last_loyalty_activity_date) AS INTEGER) AS days_since_last_loyalty_activity,
    loyalty_activity_count_30d,
    loyalty_activity_count_90d,
    loyalty_activity_count_180d,
    points_earned_180d,
    points_redeemed_180d,
    redemption_count_180d,

    transaction_count_previous_90d,
    loyalty_activity_count_previous_90d,
    -- Symmetric change, bounded to [-1, 1]: -1 = stopped, 0 = unchanged (or no
    -- activity in either period), +1 = new activity. Avoids division by zero
    -- and the unbounded values of a plain percentage change.
    CASE WHEN transaction_count_90d + transaction_count_previous_90d = 0 THEN 0.0
         ELSE ROUND(1.0 * (transaction_count_90d - transaction_count_previous_90d)
                        / (transaction_count_90d + transaction_count_previous_90d), 4)
    END                                                                                AS purchase_activity_change,
    CASE WHEN loyalty_activity_count_90d + loyalty_activity_count_previous_90d = 0 THEN 0.0
         ELSE ROUND(1.0 * (loyalty_activity_count_90d - loyalty_activity_count_previous_90d)
                        / (loyalty_activity_count_90d + loyalty_activity_count_previous_90d), 4)
    END                                                                                AS loyalty_activity_change
FROM joined
ORDER BY customer_id;
