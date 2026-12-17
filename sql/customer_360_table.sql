-- Customer 360 analytical table: exactly one row per customer per snapshot date.
-- The composite primary key enforces that grain. Rows are rebuilt per snapshot
-- by src/build_customer_360.py (delete snapshot, then insert), so reruns never duplicate.

CREATE TABLE IF NOT EXISTS customer_360 (
    customer_id                          INTEGER NOT NULL REFERENCES customers (customer_id),
    snapshot_date                        TEXT    NOT NULL,

    -- Customer attributes
    registration_date                    TEXT    NOT NULL,
    customer_tenure_days                 INTEGER NOT NULL,
    region                               TEXT    NOT NULL,
    acquisition_channel                  TEXT    NOT NULL,

    -- Purchase behavior
    days_since_last_purchase             INTEGER,          -- NULL = no purchase on or before the snapshot
    transaction_count_30d                INTEGER NOT NULL,
    transaction_count_90d                INTEGER NOT NULL,
    transaction_count_180d               INTEGER NOT NULL,
    spending_90d                         REAL    NOT NULL,
    spending_180d                        REAL    NOT NULL,
    average_transaction_value_180d       REAL,             -- NULL = no purchase in the last 180 days
    online_transaction_share_180d        REAL,             -- NULL = no purchase in the last 180 days

    -- Loyalty behavior (qualifying activity = purchase_earn, redemption)
    days_since_last_loyalty_activity     INTEGER,          -- NULL = no qualifying activity on or before the snapshot
    loyalty_activity_count_30d           INTEGER NOT NULL,
    loyalty_activity_count_90d           INTEGER NOT NULL,
    loyalty_activity_count_180d          INTEGER NOT NULL,
    points_earned_180d                   INTEGER NOT NULL, -- includes bonus and enrollment points
    points_redeemed_180d                 INTEGER NOT NULL,
    redemption_count_180d                INTEGER NOT NULL,

    -- Behavioral change: last 90 days vs the 90 days before
    transaction_count_previous_90d       INTEGER NOT NULL,
    loyalty_activity_count_previous_90d  INTEGER NOT NULL,
    purchase_activity_change             REAL    NOT NULL, -- (recent - previous) / (recent + previous), 0 if both 0
    loyalty_activity_change              REAL    NOT NULL,

    PRIMARY KEY (customer_id, snapshot_date)
);

CREATE INDEX IF NOT EXISTS idx_customer_360_snapshot ON customer_360 (snapshot_date);
