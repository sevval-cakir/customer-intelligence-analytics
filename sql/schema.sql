-- Core schema for the Customer Intelligence & Predictive Analytics project.
--
-- Dates are stored as ISO-8601 text (YYYY-MM-DD), which SQLite's date
-- functions understand and which sorts correctly as text.
--
-- Structural rules (keys, NOT NULL, foreign keys) are enforced here.
-- Business-value rules (allowed categories, amount ranges, event logic) are
-- checked separately in sql/validation/ so that problems are reported, not
-- silently rejected at load time.

PRAGMA foreign_keys = ON;

DROP TABLE IF EXISTS loyalty_events;
DROP TABLE IF EXISTS transactions;
DROP TABLE IF EXISTS customers;

CREATE TABLE customers (
    customer_id          INTEGER PRIMARY KEY,
    registration_date    TEXT    NOT NULL,
    region               TEXT    NOT NULL,
    acquisition_channel  TEXT    NOT NULL,
    membership_tier      TEXT    NOT NULL
);

CREATE TABLE transactions (
    transaction_id       INTEGER PRIMARY KEY,
    customer_id          INTEGER NOT NULL REFERENCES customers (customer_id),
    transaction_date     TEXT    NOT NULL,
    transaction_amount   REAL    NOT NULL,
    product_category     TEXT    NOT NULL,
    sales_channel        TEXT    NOT NULL
);

CREATE TABLE loyalty_events (
    event_id             INTEGER PRIMARY KEY,
    customer_id          INTEGER NOT NULL REFERENCES customers (customer_id),
    event_date           TEXT    NOT NULL,
    event_type           TEXT    NOT NULL,
    points_earned        INTEGER NOT NULL DEFAULT 0,
    points_redeemed      INTEGER NOT NULL DEFAULT 0,
    transaction_id       INTEGER REFERENCES transactions (transaction_id)  -- NULL for non-purchase events
);

CREATE INDEX idx_transactions_customer_date ON transactions (customer_id, transaction_date);
CREATE INDEX idx_transactions_date          ON transactions (transaction_date);
CREATE INDEX idx_loyalty_customer_date      ON loyalty_events (customer_id, event_date);
CREATE INDEX idx_loyalty_transaction        ON loyalty_events (transaction_id);
