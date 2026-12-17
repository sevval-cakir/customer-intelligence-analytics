"""Customer 360 tests on a small, hand-built dataset with known expected values.

Snapshot: 2025-06-30. Window boundaries (exclusive start, inclusive end):
  30d  -> after 2025-05-31     90d  -> after 2025-04-01
  180d -> after 2025-01-01     previous 90d -> 2025-01-02 .. 2025-04-01

Customers
  1  Active: 3 purchases + loyalty events in the window, plus FUTURE activity.
  2  Registered, never purchased; only enrollment and campaign bonus events.
  3  Registered after the snapshot -> must be excluded.
  4  Lapsed: last purchase on 2024-10-01, outside every window.
"""
from __future__ import annotations

import sqlite3

import pytest

from src.build_customer_360 import build_customer_360
from src.config import load_config, project_path
from src.validate_data import validate_customer_360

SNAPSHOT = "2025-06-30"

CUSTOMERS = [
    (1, "2025-01-01", "North", "Website", "Gold"),
    (2, "2025-03-01", "South", "Referral", "Bronze"),
    (3, "2025-08-01", "East", "Mobile App", "Bronze"),
    (4, "2024-01-01", "West", "In-Store Signup", "Bronze"),
]
TRANSACTIONS = [
    (101, 1, "2025-06-30", 100.00, "Apparel", "Online"),    # on the snapshot date
    (102, 1, "2025-05-15", 50.00, "Beauty", "Store"),
    (103, 1, "2025-02-01", 30.00, "Grocery", "Store"),      # previous 90d
    (104, 1, "2025-07-15", 999.00, "Electronics", "Online"),  # FUTURE
    (105, 3, "2025-08-01", 75.00, "Apparel", "Store"),      # customer not yet registered
    (106, 4, "2024-10-01", 40.00, "Footwear", "Store"),
]
LOYALTY_EVENTS = [
    (1, 1, "2025-01-01", "enrollment", 100, 0, None),       # exactly 180 days before -> outside window
    (2, 1, "2025-02-01", "purchase_earn", 30, 0, 103),
    (3, 1, "2025-03-01", "birthday_bonus", 100, 0, None),
    (4, 1, "2025-05-15", "purchase_earn", 50, 0, 102),
    (5, 1, "2025-06-30", "purchase_earn", 100, 0, 101),
    (6, 1, "2025-06-30", "redemption", 0, 100, 101),
    (7, 1, "2025-07-15", "purchase_earn", 999, 0, 104),     # FUTURE
    (8, 2, "2025-03-01", "enrollment", 100, 0, None),
    (9, 2, "2025-06-15", "campaign_bonus", 250, 0, None),
    (10, 3, "2025-08-01", "enrollment", 100, 0, None),
    (11, 4, "2024-01-01", "enrollment", 100, 0, None),
    (12, 4, "2024-10-01", "purchase_earn", 40, 0, 106),
]


@pytest.fixture(scope="module")
def config():
    return load_config()


@pytest.fixture
def conn(config):
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.executescript(project_path(config["paths"]["schema_sql"]).read_text())
    conn.executemany("INSERT INTO customers VALUES (?,?,?,?,?)", CUSTOMERS)
    conn.executemany("INSERT INTO transactions VALUES (?,?,?,?,?,?)", TRANSACTIONS)
    conn.executemany("INSERT INTO loyalty_events VALUES (?,?,?,?,?,?,?)", LOYALTY_EVENTS)
    build_customer_360(conn, [SNAPSHOT], config)
    yield conn
    conn.close()


def row(conn, customer_id, snapshot=SNAPSHOT):
    return conn.execute("SELECT * FROM customer_360 WHERE customer_id = ? AND snapshot_date = ?",
                        (customer_id, snapshot)).fetchone()


def snapshot_rows(conn, snapshot=SNAPSHOT):
    return [tuple(r) for r in conn.execute(
        "SELECT * FROM customer_360 WHERE snapshot_date = ? ORDER BY customer_id", (snapshot,))]


def test_multiple_transactions_and_events_do_not_inflate_aggregates(conn):
    r = row(conn, 1)
    # Purchases: 3 in the window, not 3 x (number of loyalty events).
    assert (r["transaction_count_30d"], r["transaction_count_90d"], r["transaction_count_180d"]) == (1, 2, 3)
    assert r["transaction_count_previous_90d"] == 1
    assert r["spending_90d"] == 150.00
    assert r["spending_180d"] == 180.00
    assert r["average_transaction_value_180d"] == 60.00
    assert r["online_transaction_share_180d"] == pytest.approx(1 / 3, abs=1e-4)
    # Loyalty: 3 purchase_earn + 1 redemption; points include the birthday bonus.
    assert (r["loyalty_activity_count_30d"], r["loyalty_activity_count_90d"],
            r["loyalty_activity_count_180d"]) == (2, 3, 4)
    assert r["points_earned_180d"] == 30 + 100 + 50 + 100
    assert r["points_redeemed_180d"] == 100
    assert r["redemption_count_180d"] == 1
    # Change: (recent - previous) / (recent + previous)
    assert r["purchase_activity_change"] == pytest.approx((2 - 1) / 3, abs=1e-4)
    assert r["loyalty_activity_change"] == pytest.approx((3 - 1) / 4, abs=1e-4)


def test_future_activity_does_not_affect_earlier_snapshot(conn, config):
    r = row(conn, 1)
    assert r["days_since_last_purchase"] == 0          # snapshot-day purchase, not the future one
    assert r["spending_180d"] == 180.00                # excludes the 999.00 future purchase

    before = snapshot_rows(conn)
    conn.execute("INSERT INTO transactions VALUES (200, 1, '2025-07-01', 5000, 'Electronics', 'Store')")
    conn.execute("INSERT INTO loyalty_events VALUES (100, 1, '2025-07-01', 'redemption', 0, 500, 200)")
    conn.execute("INSERT INTO transactions VALUES (201, 2, '2025-09-01', 20, 'Beauty', 'Online')")
    build_customer_360(conn, [SNAPSHOT], config)
    assert snapshot_rows(conn) == before


def test_customers_without_transactions_are_retained(conn):
    r = row(conn, 2)
    assert r is not None
    assert r["days_since_last_purchase"] is None        # missing recency stays NULL, not 0
    assert r["transaction_count_180d"] == 0 and r["spending_180d"] == 0
    assert r["average_transaction_value_180d"] is None
    assert r["online_transaction_share_180d"] is None
    assert r["purchase_activity_change"] == 0.0


def test_only_customers_registered_by_snapshot_are_included(conn):
    ids = [r[0] for r in conn.execute(
        "SELECT customer_id FROM customer_360 WHERE snapshot_date = ? ORDER BY 1", (SNAPSHOT,))]
    assert ids == [1, 2, 4]


def test_bonus_and_enrollment_events_are_not_behavioral_activity(conn):
    r = row(conn, 2)
    assert r["days_since_last_loyalty_activity"] is None
    assert r["loyalty_activity_count_180d"] == 0
    assert r["loyalty_activity_change"] == 0.0
    assert r["points_earned_180d"] == 350               # bonuses still count as points


def test_lapsed_customer_recency_and_empty_windows(conn):
    r = row(conn, 4)
    assert r["days_since_last_purchase"] == 272         # 2024-10-01 -> 2025-06-30
    assert r["days_since_last_loyalty_activity"] == 272
    assert r["transaction_count_180d"] == 0 and r["average_transaction_value_180d"] is None
    assert r["customer_tenure_days"] == 546


def test_customer_snapshot_is_unique_and_rerun_is_idempotent(conn, config):
    build_customer_360(conn, [SNAPSHOT, SNAPSHOT], config)
    n, distinct = conn.execute(
        "SELECT COUNT(*), COUNT(DISTINCT customer_id || '|' || snapshot_date) FROM customer_360").fetchone()
    assert n == distinct == 3
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO customer_360 SELECT * FROM customer_360 WHERE customer_id = 1")


def test_quality_checks_pass_on_clean_data(conn, config):
    checks, recon = validate_customer_360(conn, config, [SNAPSHOT])
    assert (checks["status"] == "PASS").all(), checks[checks["status"] == "FAIL"].to_string()
    assert (recon["status"] == "PASS").all(), recon[recon["status"] == "FAIL"].to_string()


def test_quality_checks_detect_invalid_data(conn, config):
    # Simulate an inflated aggregate (as a join fan-out would cause) and a future-dated recency.
    conn.execute("UPDATE customer_360 SET spending_180d = spending_180d * 2 WHERE customer_id = 1")
    conn.execute("UPDATE customer_360 SET days_since_last_purchase = -5 WHERE customer_id = 4")
    checks, recon = validate_customer_360(conn, config, [SNAPSHOT])

    failed_recon = set(recon.loc[recon["status"] == "FAIL", "metric"])
    assert failed_recon == {"spending_180d"}
    failed_checks = set(checks.loc[checks["status"] == "FAIL", "check"])
    assert {"c360_future_activity", "c360_last_purchase_mismatch"} <= failed_checks
