"""Predictive model tests.

Label tests use a hand-built dataset (snapshot 2025-06-30, outcome window
2025-07-01..2025-12-31, eligibility window 2025-04-02..2025-06-30).
Model tests run the full workflow on a small generated dataset.
"""
from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd
import pytest

from src import predictive_model as pm
from src.build_customer_360 import build_customer_360
from src.build_database import build_database
from src.config import load_config, project_path, snapshot_dates
from src.generate_data import generate_all, write_csvs
from src.segmentation import assign_lifecycle_segments

SNAPSHOT = "2025-06-30"


@pytest.fixture(scope="module")
def config():
    return load_config()


# --- Labels on hand-built data -----------------------------------------------

CUSTOMERS = [(i, "2025-01-01", "North", "Website", "Bronze") for i in range(1, 6)] + \
            [(6, "2025-08-01", "North", "Website", "Bronze")]
EVENTS = [  # (event_id, customer_id, date, type, earned, redeemed, transaction_id)
    (1, 1, "2025-06-01", "purchase_earn", 50, 0, None),
    (2, 1, "2025-09-01", "purchase_earn", 50, 0, None),      # active in window -> 0
    (3, 2, "2025-05-01", "purchase_earn", 50, 0, None),
    (4, 2, "2025-09-15", "campaign_bonus", 250, 0, None),    # bonuses do not count -> 1
    (5, 2, "2025-10-01", "birthday_bonus", 100, 0, None),
    (6, 3, "2025-03-01", "purchase_earn", 50, 0, None),      # last activity > 90 days ago -> not eligible
    (7, 3, "2025-06-10", "campaign_bonus", 250, 0, None),    # bonus does not make it eligible
    (8, 3, "2025-08-01", "purchase_earn", 50, 0, None),
    (9, 4, "2025-06-30", "purchase_earn", 50, 0, None),      # on the snapshot date = history, not outcome
    (10, 4, "2025-12-31", "redemption", 0, 500, None),       # last day of window counts -> 0
    (11, 5, "2025-04-02", "purchase_earn", 50, 0, None),     # first day of the 90-day eligibility window
    (12, 5, "2026-01-01", "purchase_earn", 50, 0, None),     # after the window -> 1
    (13, 6, "2025-08-01", "purchase_earn", 50, 0, None),     # registered after snapshot -> not eligible
]
EXPECTED = {1: 0, 2: 1, 4: 0, 5: 1}


@pytest.fixture
def label_conn(config):
    conn = sqlite3.connect(":memory:")
    conn.executescript(project_path(config["paths"]["schema_sql"]).read_text())
    conn.executemany("INSERT INTO customers VALUES (?,?,?,?,?)", CUSTOMERS)
    conn.executemany("INSERT INTO loyalty_events VALUES (?,?,?,?,?,?,?)", EVENTS)
    build_customer_360(conn, [SNAPSHOT], config)
    pm.build_labels(conn, SNAPSHOT, config)
    yield conn
    conn.close()


def labels(conn):
    return dict(conn.execute("SELECT customer_id, inactive_next_6m FROM model_labels ORDER BY 1").fetchall())


def test_eligibility_rules(label_conn):
    assert set(labels(label_conn)) == set(EXPECTED)   # customers 3 and 6 excluded


def test_future_labels_are_correct(label_conn):
    assert labels(label_conn) == EXPECTED


def test_non_qualifying_events_do_not_count(label_conn):
    events = label_conn.execute(
        "SELECT qualifying_events_next_6m FROM model_labels WHERE customer_id = 2").fetchone()[0]
    assert events == 0


def test_label_validation_passes(label_conn, config):
    checks = pm.validate_labels(label_conn, [SNAPSHOT], config)
    assert (checks["status"] == "PASS").all(), checks.to_string()


@pytest.mark.parametrize("snapshot", ["2026-06-30", "2026-01-31"])
def test_incomplete_outcome_window_is_rejected(label_conn, config, snapshot):
    with pytest.raises(ValueError, match="Outcome window"):
        pm.build_labels(label_conn, snapshot, config)


def test_outcome_window_matches_design(label_conn):
    start, end = label_conn.execute(
        "SELECT DISTINCT outcome_start_date, outcome_end_date FROM model_labels").fetchone()
    assert (start, end) == ("2025-07-01", "2025-12-31")


# --- Features ----------------------------------------------------------------

def test_no_future_derived_or_identifier_features(config):
    conn = sqlite3.connect(":memory:")
    conn.executescript(project_path(config["paths"]["customer_360_table_sql"]).read_text())
    c360_columns = {r[1] for r in conn.execute("PRAGMA table_info(customer_360)")}
    assert set(pm.FEATURES) <= c360_columns            # point-in-time snapshot features only
    assert not set(pm.FEATURES) & pm.FORBIDDEN_FEATURES
    assert set(pm.LOG_FEATURES) | set(pm.LINEAR_FEATURES) == set(pm.FEATURES)


# --- Model on a small generated dataset --------------------------------------

@pytest.fixture(scope="module")
def workflow(config, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("model")
    write_csvs(generate_all(config, 600), tmp / "raw")
    db = tmp / "test.db"
    build_database(tmp / "raw", db, project_path(config["paths"]["schema_sql"]))
    conn = sqlite3.connect(db)
    build_customer_360(conn, snapshot_dates(config), config)
    assign_lifecycle_segments(conn, snapshot_dates(config), config)
    result = pm.run(conn, config, tmp / "out")
    yield conn, result, tmp
    conn.close()


def test_preprocessing_and_model_fitted_on_training_rows_only(workflow, config):
    _, r, _ = workflow
    pipe, train, test = r["pipeline"], r["train"], r["test"]
    scaler = pipe.named_steps["scale"]
    assert scaler.n_samples_seen_ == len(train)
    transformed_train = pipe.named_steps["preprocess"].transform(train[list(pm.FEATURES)])
    np.testing.assert_allclose(scaler.mean_, transformed_train.mean(axis=0))
    assert not np.allclose(scaler.mean_, pipe.named_steps["preprocess"].transform(test[list(pm.FEATURES)]).mean(axis=0))
    # Refitting on training rows alone reproduces the evaluated model exactly,
    # so no test row or test outcome influenced it.
    refit = pm.train_model(train, config)
    np.testing.assert_array_equal(refit.named_steps["model"].coef_, pipe.named_steps["model"].coef_)
    assert set(train["snapshot_date"]) == {config["observation_design"]["train_snapshot_date"]}


def test_prediction_probabilities_are_valid(workflow):
    conn, _, _ = workflow
    df = pd.read_sql_query("SELECT * FROM model_scores", conn)
    assert df["predicted_inactivity_probability"].between(0, 1).all()
    assert df["predicted_inactivity_probability"].notna().all()
    assert df["risk_decile"].between(1, 10).all()
    assert set(df["dataset"]) == {"train", "test", "latest"}
    assert df.loc[df["dataset"] == "latest", "inactive_next_6m"].isna().all()


def test_baseline_and_model_select_equal_sizes(workflow, config):
    _, r, _ = workflow
    c = r["comparison"].set_index("approach")
    n_test = len(r["test"])
    expected = int(np.ceil(config["model"]["top_share"] * n_test))
    assert c.loc["logistic_regression", "selected_customers"] == c.loc["recency_rule", "selected_customers"] == expected


def test_top_selection_ties_are_deterministic():
    df = pd.DataFrame({"customer_id": [5, 3, 9, 1, 7], "score": [10, 10, 10, 2, 10]})
    picked = pm.select_top(df, "score", 0.4)                  # 2 of 5; four-way tie on 10
    assert picked["customer_id"].tolist() == [3, 5]
    assert pm.select_top(df.sample(frac=1, random_state=1), "score", 0.4)["customer_id"].tolist() == [3, 5]


def test_model_results_are_reproducible(workflow, config):
    conn, r, tmp = workflow
    before = pd.read_sql_query("SELECT * FROM model_scores ORDER BY customer_id, snapshot_date", conn)
    rerun = pm.run(conn, config, tmp / "out_rerun")
    after = pd.read_sql_query("SELECT * FROM model_scores ORDER BY customer_id, snapshot_date", conn)
    pd.testing.assert_frame_equal(before, after)
    pd.testing.assert_frame_equal(r["metrics"], rerun["metrics"])
