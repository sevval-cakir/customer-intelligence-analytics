-- Governed monthly loyalty KPIs: one row per calendar month.
--
-- Parameters: :start_date, :end_date (the observed data window)
-- Metric definitions live in config/metrics.json; every KPI column below is
-- registered there with its numerator, denominator and limitations.
--
-- Rules
--   * Qualifying (behavioral) loyalty activity = purchase_earn, redemption.
--     Enrollment, birthday and campaign bonuses are excluded from activity
--     metrics but included in points accounting (existing points rule).
--   * A member counts in a month only for activity dated inside that month,
--     and as registered only if registration_date <= month end.
--   * Rates use NULLIF so a zero denominator yields NULL, never an error or a
--     misleading 0.
--   * Retention is NULL for the first month (no prior month observed).

WITH RECURSIVE
months (month_start) AS (
    SELECT date(:start_date, 'start of month')
    UNION ALL
    SELECT date(month_start, '+1 month') FROM months
    WHERE date(month_start, '+1 month') <= :end_date
),

calendar AS (
    SELECT month_start, date(month_start, '+1 month', '-1 day') AS month_end
    FROM months
),

-- One row per member per month with qualifying activity.
member_month_activity AS (
    SELECT customer_id,
           date(event_date, 'start of month')   AS month_start,
           COUNT(*)                             AS qualifying_events,
           MAX(event_type = 'redemption')       AS redeemed
    FROM loyalty_events
    WHERE event_type IN ('purchase_earn', 'redemption')
    GROUP BY customer_id, date(event_date, 'start of month')
),

monthly_activity AS (
    SELECT month_start,
           COUNT(*)               AS active_members,
           SUM(qualifying_events) AS loyalty_activity_count,
           SUM(redeemed)          AS redeeming_members
    FROM member_month_activity
    GROUP BY month_start
),

-- Members active in both the previous month and the current month.
monthly_retained AS (
    SELECT cur.month_start, COUNT(*) AS retained_members
    FROM member_month_activity AS cur
    JOIN member_month_activity AS prev
      ON prev.customer_id = cur.customer_id
     AND prev.month_start = date(cur.month_start, '-1 month')
    GROUP BY cur.month_start
),

monthly_points AS (
    SELECT date(event_date, 'start of month') AS month_start,
           SUM(points_earned)   AS points_earned,
           SUM(points_redeemed) AS points_redeemed
    FROM loyalty_events
    GROUP BY 1
),

monthly_revenue AS (
    SELECT date(transaction_date, 'start of month') AS month_start,
           SUM(transaction_amount) AS retail_revenue,
           COUNT(*)                AS retail_transactions
    FROM transactions
    GROUP BY 1
),

monthly_registrations AS (
    SELECT k.month_start,
           SUM(c.registration_date <= k.month_end)                               AS registered_members,
           SUM(c.registration_date >= k.month_start AND c.registration_date <= k.month_end) AS new_members
    FROM calendar AS k
    CROSS JOIN customers AS c
    GROUP BY k.month_start
),

assembled AS (
    SELECT k.month_start,
           k.month_end,
           r.registered_members,
           r.new_members,
           COALESCE(a.active_members, 0)          AS active_members,
           COALESCE(a.loyalty_activity_count, 0)  AS loyalty_activity_count,
           COALESCE(a.redeeming_members, 0)       AS redeeming_members,
           COALESCE(p.points_earned, 0)           AS points_earned,
           COALESCE(p.points_redeemed, 0)         AS points_redeemed,
           COALESCE(v.retail_revenue, 0)          AS retail_revenue,
           COALESCE(v.retail_transactions, 0)     AS retail_transactions,
           COALESCE(t.retained_members, 0)        AS retained_members,
           -- Previous month's active population; NULL for the first month.
           LAG(COALESCE(a.active_members, 0)) OVER (ORDER BY k.month_start) AS prior_month_active_members
    FROM calendar AS k
    JOIN monthly_registrations AS r ON r.month_start = k.month_start
    LEFT JOIN monthly_activity  AS a ON a.month_start = k.month_start
    LEFT JOIN monthly_points    AS p ON p.month_start = k.month_start
    LEFT JOIN monthly_revenue   AS v ON v.month_start = k.month_start
    LEFT JOIN monthly_retained  AS t ON t.month_start = k.month_start
)

SELECT
    month_start,
    month_end,
    registered_members,
    new_members,
    active_members,
    ROUND(1.0 * active_members / NULLIF(registered_members, 0), 4)            AS active_member_rate,
    loyalty_activity_count,
    redeeming_members,
    ROUND(1.0 * redeeming_members / NULLIF(active_members, 0), 4)             AS redemption_participation_rate,
    points_earned,
    points_redeemed,
    CASE WHEN prior_month_active_members IS NULL THEN NULL ELSE retained_members END AS retained_members,
    prior_month_active_members,
    ROUND(1.0 * retained_members / NULLIF(prior_month_active_members, 0), 4)  AS member_retention_rate,
    ROUND(retail_revenue, 2)                                                  AS retail_revenue,
    retail_transactions
FROM assembled
ORDER BY month_start;
