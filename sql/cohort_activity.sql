-- Registration-month cohort activity.
--
-- Parameters: :start_date, :end_date (the observed data window)
--
-- For each registration-month cohort and each OBSERVED month since
-- registration, the share of the cohort with at least one qualifying loyalty
-- event (purchase_earn, redemption) IN THAT MONTH.
--
-- This is point-in-month activity, not continuous retention: a member inactive
-- in month 3 but active again in month 4 counts in month 4. Months after the
-- end of the data window are not generated, so unobserved periods never
-- appear as zero activity. Month 0 is the (partial) registration month.

WITH RECURSIVE
months (month_start) AS (
    SELECT date(:start_date, 'start of month')
    UNION ALL
    SELECT date(month_start, '+1 month') FROM months
    WHERE date(month_start, '+1 month') <= :end_date
),

cohort_members AS (
    SELECT customer_id, date(registration_date, 'start of month') AS cohort_month
    FROM customers
),

cohort_sizes AS (
    SELECT cohort_month, COUNT(*) AS cohort_size
    FROM cohort_members
    GROUP BY cohort_month
),

active_member_months AS (
    SELECT DISTINCT customer_id, date(event_date, 'start of month') AS activity_month
    FROM loyalty_events
    WHERE event_type IN ('purchase_earn', 'redemption')
),

-- Only observed (cohort, month) combinations.
cohort_grid AS (
    SELECT s.cohort_month, s.cohort_size, m.month_start AS activity_month
    FROM cohort_sizes AS s
    JOIN months AS m ON m.month_start >= s.cohort_month
)

SELECT
    g.cohort_month,
    (CAST(strftime('%Y', g.activity_month) AS INTEGER) - CAST(strftime('%Y', g.cohort_month) AS INTEGER)) * 12
      + (CAST(strftime('%m', g.activity_month) AS INTEGER) - CAST(strftime('%m', g.cohort_month) AS INTEGER))
                                                               AS months_since_registration,
    g.activity_month,
    g.cohort_size,
    COUNT(a.customer_id)                                       AS active_members,
    ROUND(1.0 * COUNT(a.customer_id) / g.cohort_size, 4)       AS activity_rate
FROM cohort_grid AS g
JOIN cohort_members AS c ON c.cohort_month = g.cohort_month
LEFT JOIN active_member_months AS a
       ON a.customer_id = c.customer_id
      AND a.activity_month = g.activity_month
GROUP BY g.cohort_month, g.activity_month, g.cohort_size
ORDER BY g.cohort_month, g.activity_month;
