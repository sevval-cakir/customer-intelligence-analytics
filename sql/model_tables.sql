-- Labels and scores for the six-month loyalty inactivity model.

CREATE TABLE IF NOT EXISTS model_labels (
    customer_id                INTEGER NOT NULL REFERENCES customers (customer_id),
    snapshot_date              TEXT    NOT NULL,
    outcome_start_date         TEXT    NOT NULL,
    outcome_end_date           TEXT    NOT NULL,
    qualifying_events_next_6m  INTEGER NOT NULL CHECK (qualifying_events_next_6m >= 0),
    inactive_next_6m           INTEGER NOT NULL CHECK (inactive_next_6m IN (0, 1)),
    PRIMARY KEY (customer_id, snapshot_date)
);

-- One row per eligible customer per scored snapshot. Decile 1 = highest risk.
-- inactive_next_6m is NULL for the latest snapshot (outcome not yet observable).
CREATE TABLE IF NOT EXISTS model_scores (
    customer_id                       INTEGER NOT NULL REFERENCES customers (customer_id),
    snapshot_date                     TEXT    NOT NULL,
    dataset                           TEXT    NOT NULL CHECK (dataset IN ('train', 'test', 'latest')),
    predicted_inactivity_probability  REAL    NOT NULL CHECK (predicted_inactivity_probability BETWEEN 0 AND 1),
    risk_decile                       INTEGER NOT NULL CHECK (risk_decile BETWEEN 1 AND 10),
    days_since_last_loyalty_activity  INTEGER,
    inactive_next_6m                  INTEGER CHECK (inactive_next_6m IN (0, 1)),
    PRIMARY KEY (customer_id, snapshot_date)
);
