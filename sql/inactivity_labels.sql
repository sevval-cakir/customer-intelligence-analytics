-- Six-month loyalty inactivity labels for ONE historical snapshot.
--
-- Parameters: :snapshot_date, :outcome_end_date (snapshot + 6 months, month end)
--
-- Eligible population (who is scored)
--   Customers in the Customer 360 snapshot (registered on or before the
--   snapshot date) with at least one qualifying loyalty event in the 90 days
--   ending on the snapshot date, i.e. currently active loyalty members.
--
-- Target (what is predicted)
--   inactive_next_6m = 1 when the customer has NO qualifying loyalty event in
--   the outcome window (snapshot_date, outcome_end_date]; otherwise 0.
--   Qualifying events: purchase_earn and redemption. Enrollment and bonus
--   events are issued by the program and do not count as customer activity.
--
-- This is loyalty inactivity: it differs from purchase inactivity and from the
-- rule-based "Inactive" lifecycle segment. The caller verifies that the whole
-- outcome window lies inside the observed data before using these labels.

WITH
eligible AS (
    SELECT customer_id, snapshot_date
    FROM customer_360
    WHERE snapshot_date = :snapshot_date
      AND loyalty_activity_count_90d >= 1
),

future_activity AS (
    SELECT customer_id, COUNT(*) AS qualifying_events_next_6m
    FROM loyalty_events
    WHERE event_type IN ('purchase_earn', 'redemption')
      AND event_date >  :snapshot_date
      AND event_date <= :outcome_end_date
    GROUP BY customer_id
)

SELECT
    e.customer_id,
    e.snapshot_date,
    date(:snapshot_date, '+1 day')                  AS outcome_start_date,
    :outcome_end_date                               AS outcome_end_date,
    COALESCE(f.qualifying_events_next_6m, 0)        AS qualifying_events_next_6m,
    CASE WHEN f.customer_id IS NULL THEN 1 ELSE 0 END AS inactive_next_6m
FROM eligible AS e
LEFT JOIN future_activity AS f ON f.customer_id = e.customer_id;
