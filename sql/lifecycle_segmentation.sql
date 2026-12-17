-- Rule-based lifecycle segmentation for ONE Customer 360 snapshot.
--
-- Parameters (from config/settings.json -> segmentation.lifecycle):
--   :snapshot_date, :new_member_max_tenure_days, :declining_max_activity_change,
--   :declining_min_previous_activity, :highly_engaged_min_transactions_90d,
--   :highly_engaged_max_loyalty_recency_days
--
-- Segments are mutually exclusive. The CASE expression is evaluated top to
-- bottom, so earlier rules take precedence:
--
--   1. New Members           Tenure <= 90 days. Too little history for the
--                            other rules (the "previous 90 days" window does
--                            not exist yet), whatever their activity.
--   2. Inactive              No purchase AND no qualifying loyalty activity in
--                            the last 180 days. Includes customers who have
--                            never been active (NULL recency).
--   3. Declining Engagement  No qualifying loyalty activity in the last 90 days
--                            (but some activity within 180 days), OR loyalty
--                            activity fell sharply: change score <= -0.5
--                            (recent <= 1/3 of previous) from a base of at
--                            least 3 events in the previous 90 days.
--   4. Highly Engaged        >= 8 purchases in the last 90 days AND qualifying
--                            loyalty activity within the last 30 days.
--   5. Regular Active        Everyone else: active in the last 90 days without
--                            a sharp decline.
--
-- Rule 2 runs before any change-score rule, so a long-inactive customer whose
-- change score is 0 (zero activity in both periods) is never treated as stable.

SELECT
    customer_id,
    snapshot_date,
    CASE
        WHEN customer_tenure_days <= :new_member_max_tenure_days
            THEN 'New Members'
        WHEN transaction_count_180d = 0 AND loyalty_activity_count_180d = 0
            THEN 'Inactive'
        WHEN loyalty_activity_count_90d = 0
          OR (loyalty_activity_change <= :declining_max_activity_change
              AND loyalty_activity_count_previous_90d >= :declining_min_previous_activity)
            THEN 'Declining Engagement'
        WHEN transaction_count_90d >= :highly_engaged_min_transactions_90d
         AND days_since_last_loyalty_activity <= :highly_engaged_max_loyalty_recency_days
            THEN 'Highly Engaged'
        ELSE 'Regular Active'
    END AS lifecycle_segment
FROM customer_360
WHERE snapshot_date = :snapshot_date;
