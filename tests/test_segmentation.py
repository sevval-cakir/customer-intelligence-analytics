"""Segmentation tests.

Rule tests use hand-built Customer 360 rows that sit exactly on the configured
thresholds. Pipeline tests run the full segmentation on a small generated dataset.
"""
from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd
import pytest

from src import segmentation as segm
from src.build_customer_360 import build_customer_360
from src.build_database import build_database
from src.config import load_config, project_path, snapshot_dates
from src.generate_data import generate_all, write_csvs

SNAPSHOT = "2025-06-30"


@pytest.fixture(scope="module")
def config():
    return load_config()


# --- Rule-based lifecycle segments -------------------------------------------

def c360_row(customer_id, **overrides):
    """An active, unremarkable customer; tests override only what matters."""
    row = dict(customer_id=customer_id, snapshot_date=SNAPSHOT, registration_date="2024-01-01",
               customer_tenure_days=500, region="North", acquisition_channel="Website",
               days_since_last_purchase=10, transaction_count_30d=1, transaction_count_90d=3,
               transaction_count_180d=6, spending_90d=150.0, spending_180d=300.0,
               average_transaction_value_180d=50.0, online_transaction_share_180d=0.5,
               days_since_last_loyalty_activity=10, loyalty_activity_count_30d=1,
               loyalty_activity_count_90d=3, loyalty_activity_count_180d=6, points_earned_180d=300,
               points_redeemed_180d=0, redemption_count_180d=0, transaction_count_previous_90d=3,
               loyalty_activity_count_previous_90d=3, purchase_activity_change=0.0,
               loyalty_activity_change=0.0)
    row.update(overrides)
    return row


NO_ACTIVITY = dict(days_since_last_purchase=None, transaction_count_30d=0, transaction_count_90d=0,
                   transaction_count_180d=0, spending_90d=0.0, spending_180d=0.0,
                   average_transaction_value_180d=None, online_transaction_share_180d=None,
                   days_since_last_loyalty_activity=None, loyalty_activity_count_30d=0,
                   loyalty_activity_count_90d=0, loyalty_activity_count_180d=0, points_earned_180d=100,
                   transaction_count_previous_90d=0, loyalty_activity_count_previous_90d=0)

# (customer_id, overrides, expected segment, reason)
RULE_CASES = [
    (1, dict(customer_tenure_days=90, **NO_ACTIVITY), "New Members", "tenure boundary (<= 90) wins over inactivity"),
    (2, dict(customer_tenure_days=91, **NO_ACTIVITY), "Inactive", "never active, just past the new-member window"),
    (3, dict(days_since_last_purchase=400, days_since_last_loyalty_activity=400,
             **{k: v for k, v in NO_ACTIVITY.items() if not k.startswith("days_since")}),
     "Inactive", "long inactive with change score 0 is not stable"),
    (4, dict(loyalty_activity_count_30d=0, loyalty_activity_count_90d=0, loyalty_activity_count_180d=2,
             loyalty_activity_count_previous_90d=2, loyalty_activity_change=-1.0,
             days_since_last_loyalty_activity=120), "Declining Engagement", "no loyalty activity in 90 days"),
    (5, dict(transaction_count_90d=8, loyalty_activity_count_90d=1, loyalty_activity_count_previous_90d=3,
             loyalty_activity_change=-0.5, days_since_last_loyalty_activity=5),
     "Declining Engagement", "change boundary (-0.5) beats Highly Engaged"),
    (6, dict(loyalty_activity_change=-0.49, loyalty_activity_count_previous_90d=10),
     "Regular Active", "change just above the decline threshold"),
    (7, dict(loyalty_activity_change=-0.6, loyalty_activity_count_previous_90d=2, loyalty_activity_count_90d=1),
     "Regular Active", "sharp drop from a base below 3 events is noise"),
    (8, dict(transaction_count_90d=8, days_since_last_loyalty_activity=30), "Highly Engaged", "both boundaries met"),
    (9, dict(transaction_count_90d=7, days_since_last_loyalty_activity=30), "Regular Active", "one purchase short"),
    (10, dict(transaction_count_90d=8, days_since_last_loyalty_activity=31), "Regular Active", "loyalty recency 31"),
    (11, dict(loyalty_activity_count_30d=0, loyalty_activity_count_90d=0, loyalty_activity_count_180d=0,
              loyalty_activity_count_previous_90d=0, days_since_last_loyalty_activity=None),
     "Declining Engagement", "purchasing but never using the loyalty card"),
]


@pytest.fixture
def rule_conn(config):
    conn = sqlite3.connect(":memory:")
    conn.executescript(project_path(config["paths"]["customer_360_table_sql"]).read_text())
    rows = pd.DataFrame([c360_row(cid, **ov) for cid, ov, _, _ in RULE_CASES])
    rows.to_sql("customer_360", conn, if_exists="append", index=False)
    segm.assign_lifecycle_segments(conn, [SNAPSHOT], config)
    yield conn
    conn.close()


@pytest.mark.parametrize("customer_id, _overrides, expected, reason", RULE_CASES, ids=[c[3] for c in RULE_CASES])
def test_lifecycle_rule_precedence_and_boundaries(rule_conn, customer_id, _overrides, expected, reason):
    got = rule_conn.execute("SELECT lifecycle_segment FROM customer_segments WHERE customer_id = ?",
                            (customer_id,)).fetchone()[0]
    assert got == expected, reason


def test_every_customer_gets_exactly_one_segment_and_rerun_is_safe(rule_conn, config):
    segm.assign_lifecycle_segments(rule_conn, [SNAPSHOT], config)  # rerun
    n, distinct, nulls = rule_conn.execute(
        "SELECT COUNT(*), COUNT(DISTINCT customer_id), SUM(lifecycle_segment IS NULL) FROM customer_segments"
    ).fetchone()
    assert n == distinct == len(RULE_CASES) and nulls == 0


# --- Full pipeline on a small generated dataset ------------------------------

@pytest.fixture(scope="module")
def pipeline(config, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("segmentation")
    write_csvs(generate_all(config, 500), tmp / "raw")
    db = tmp / "test.db"
    build_database(tmp / "raw", db, project_path(config["paths"]["schema_sql"]))
    conn = sqlite3.connect(db)
    build_customer_360(conn, snapshot_dates(config), config)
    result = segm.run(conn, config, tmp / "out")
    yield conn, result
    conn.close()


def test_segment_counts_match_source_population(pipeline, config):
    conn, result = pipeline
    for s in snapshot_dates(config):
        population = conn.execute("SELECT COUNT(*) FROM customers WHERE registration_date <= ?", (s,)).fetchone()[0]
        assert result["segment_counts"][s] == population
        summary = result["lifecycle_summary"]
        assert summary.loc[summary["snapshot_date"] == s, "customers"].sum() == population


def test_pipeline_validation_checks_pass(pipeline):
    _, result = pipeline
    assert (result["checks"]["status"] == "PASS").all(), result["checks"].to_string()


def test_cluster_assignments_are_complete_and_valid(pipeline, config):
    conn, _ = pipeline
    km = config["segmentation"]["kmeans"]
    df = pd.read_sql_query("""
        SELECT x.customer_id, x.days_since_last_purchase, c.cluster_id, c.cluster_name
        FROM customer_360 x LEFT JOIN customer_clusters c USING (customer_id, snapshot_date)
        WHERE x.snapshot_date = ?""", conn, params=(km["snapshot_date"],))
    assert df["cluster_id"].notna().all() and df["customer_id"].is_unique
    assert set(df["cluster_id"]) <= set(range(km["selected_k"] + 1))
    no_history = df["days_since_last_purchase"].isna()
    assert (df.loc[no_history, "cluster_id"] == segm.NO_HISTORY_CLUSTER_ID).all()
    assert (df.loc[~no_history, "cluster_id"] != segm.NO_HISTORY_CLUSTER_ID).all()
    assert df.groupby("cluster_id")["cluster_name"].nunique().eq(1).all()


def test_cluster_features_exclude_no_history_and_have_no_missing_values(pipeline, config):
    conn, _ = pipeline
    c360 = pd.read_sql_query("SELECT * FROM customer_360 WHERE snapshot_date = ?", conn,
                             params=(config["segmentation"]["kmeans"]["snapshot_date"],))
    features = segm.build_cluster_features(c360)
    assert len(features) == c360["days_since_last_purchase"].notna().sum()
    assert list(features.columns) == list(segm.CLUSTER_FEATURES)
    assert np.isfinite(features.to_numpy()).all()


def test_clustering_is_reproducible(pipeline, config):
    conn, _ = pipeline
    km = config["segmentation"]["kmeans"]
    c360 = pd.read_sql_query("SELECT * FROM customer_360 WHERE snapshot_date = ?", conn,
                             params=(km["snapshot_date"],))
    features = segm.build_cluster_features(c360)
    first = segm.fit_clusters(features, km["selected_k"], km["random_state"], km["n_init"])
    second = segm.fit_clusters(features, km["selected_k"], km["random_state"], km["n_init"])
    pd.testing.assert_series_equal(first, second)
    stored = pd.read_sql_query("SELECT customer_id, cluster_id FROM customer_clusters WHERE cluster_id > 0",
                               conn).set_index("customer_id")["cluster_id"]
    pd.testing.assert_series_equal(stored.sort_index(), first.sort_index(), check_names=False)


def test_transition_matrix_separates_new_registrations(pipeline, config):
    conn, _ = pipeline
    first, second = snapshot_dates(config)[:2]
    seg = pd.read_sql_query("SELECT * FROM customer_segments", conn)
    m = segm.transition_matrix(seg, first, second)
    existing = conn.execute("SELECT COUNT(*) FROM customers WHERE registration_date <= ?", (first,)).fetchone()[0]
    new = conn.execute("SELECT COUNT(*) FROM customers WHERE registration_date > ? AND registration_date <= ?",
                       (first, second)).fetchone()[0]
    assert m.drop(index="Newly registered").to_numpy().sum() == existing
    assert m.loc["Newly registered"].sum() == new
