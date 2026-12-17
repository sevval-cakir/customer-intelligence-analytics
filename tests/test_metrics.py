"""Governed loyalty metric tests on a small fixture with hand-calculated answers.

Window: 2025-01-01 .. 2025-03-31 (three months).
  c1  registered 2025-01-15; purchases Jan + Feb, redeems in Feb
  c2  registered 2025-01-31 (last day of Jan); only bonus events and an
      unlinked store purchase -> never an active loyalty member
  c3  registered 2025-02-01 (first day of Feb); one linked purchase in Feb
  c4  registered 2025-03-31 (last day of Mar); enrollment only
  March has no qualifying activity at all.
"""
from __future__ import annotations

import copy
import sqlite3

import pandas as pd
import pytest

from src import metrics as gm
from src.config import load_config, project_path

WINDOW = {"start_date": "2025-01-01", "end_date": "2025-03-31"}
CUSTOMERS = [(1, "2025-01-15", "North", "Website", "Bronze"), (2, "2025-01-31", "South", "Referral", "Bronze"),
             (3, "2025-02-01", "East", "Website", "Bronze"), (4, "2025-03-31", "West", "Website", "Bronze")]
TRANSACTIONS = [(1, 1, "2025-01-20", 100.00, "Apparel", "Store"), (2, 1, "2025-02-10", 50.00, "Beauty", "Online"),
                (3, 3, "2025-02-05", 25.50, "Grocery", "Store"), (4, 2, "2025-02-20", 10.00, "Grocery", "Store")]
EVENTS = [
    (1, 1, "2025-01-15", "enrollment", 100, 0, None),
    (2, 1, "2025-01-20", "purchase_earn", 100, 0, 1),
    (3, 2, "2025-01-31", "enrollment", 100, 0, None),
    (4, 3, "2025-02-01", "enrollment", 100, 0, None),
    (5, 2, "2025-02-01", "birthday_bonus", 100, 0, None),
    (6, 3, "2025-02-05", "purchase_earn", 25, 0, 3),
    (7, 1, "2025-02-10", "purchase_earn", 50, 0, 2),
    (8, 1, "2025-02-10", "redemption", 0, 500, 2),
    (9, 2, "2025-02-15", "campaign_bonus", 250, 0, None),
    (10, 4, "2025-03-31", "enrollment", 100, 0, None),
]


@pytest.fixture(scope="module")
def config():
    cfg = copy.deepcopy(load_config())
    cfg["data_window"].update(WINDOW)
    return cfg


@pytest.fixture(scope="module")
def conn(config):
    conn = sqlite3.connect(":memory:")
    conn.executescript(project_path(config["paths"]["schema_sql"]).read_text())
    conn.executemany("INSERT INTO customers VALUES (?,?,?,?,?)", CUSTOMERS)
    conn.executemany("INSERT INTO transactions VALUES (?,?,?,?,?,?)", TRANSACTIONS)
    conn.executemany("INSERT INTO loyalty_events VALUES (?,?,?,?,?,?,?)", EVENTS)
    yield conn
    conn.close()


@pytest.fixture(scope="module")
def monthly(conn, config):
    df = gm.compute_monthly_metrics(conn, config)
    gm.store_monthly_metrics(conn, df, gm.load_registry(config))
    return df.set_index("month_start")


JAN, FEB, MAR = "2025-01-01", "2025-02-01", "2025-03-01"


def test_active_members(monthly):
    assert monthly["active_members"].to_dict() == {JAN: 1, FEB: 2, MAR: 0}
    assert monthly.at[FEB, "active_member_rate"] == round(2 / 3, 4)
    assert monthly.at[MAR, "active_member_rate"] == 0.0


def test_bonus_and_enrollment_events_are_not_activity(monthly):
    # c2 has birthday and campaign bonuses (and an unlinked purchase) in Feb but is not active.
    assert monthly.at[FEB, "active_members"] == 2
    assert monthly.at[FEB, "loyalty_activity_count"] == 3          # 2 purchase_earn + 1 redemption
    # Points accounting still includes the bonuses: 50 + 25 + 100 (enrollment) + 100 + 250.
    assert monthly.at[FEB, "points_earned"] == 525
    assert monthly.at[FEB, "points_redeemed"] == 500


def test_redemption_participation_uses_active_members_as_denominator(monthly):
    assert monthly.at[JAN, "redemption_participation_rate"] == 0.0     # 0 of 1 active
    assert monthly.at[FEB, "redeeming_members"] == 1
    assert monthly.at[FEB, "redemption_participation_rate"] == 0.5     # 1 of 2 active, not 1 of 3 registered


def test_monthly_retention(monthly):
    assert pd.isna(monthly.at[JAN, "member_retention_rate"])         # no prior month observed
    assert pd.isna(monthly.at[JAN, "prior_month_active_members"])
    assert (monthly.at[FEB, "retained_members"], monthly.at[FEB, "prior_month_active_members"]) == (1, 1)
    assert monthly.at[FEB, "member_retention_rate"] == 1.0             # c1 active Jan and Feb
    assert monthly.at[MAR, "member_retention_rate"] == 0.0             # 0 of Feb's 2 active


def test_registration_date_boundaries(monthly):
    assert monthly["registered_members"].to_dict() == {JAN: 2, FEB: 3, MAR: 4}
    assert monthly["new_members"].to_dict() == {JAN: 2, FEB: 1, MAR: 1}


def test_revenue_reconciles(monthly, conn):
    assert monthly["retail_revenue"].to_dict() == {JAN: 100.0, FEB: 85.5, MAR: 0.0}
    total = conn.execute("SELECT SUM(transaction_amount) FROM transactions").fetchone()[0]
    assert monthly["retail_revenue"].sum() == pytest.approx(total)


def test_zero_denominator_returns_null(monthly):
    assert monthly.at[MAR, "active_members"] == 0
    assert pd.isna(monthly.at[MAR, "redemption_participation_rate"])


def test_registry_and_sql_stay_consistent(monthly, config):
    registry = gm.load_registry(config)
    ids = [m["metric_id"] for m in registry["metrics"]]
    assert len(ids) == len(set(ids)) == 10
    required = {"metric_id", "display_name", "business_definition", "source_tables", "calculation", "numerator",
                "denominator", "reporting_grain", "supported_dimensions", "known_limitations", "output_column"}
    df = monthly.reset_index()
    for m in registry["metrics"]:
        assert required <= set(m), m["metric_id"]
        assert m["output_column"] in df.columns
        if m["denominator"]:   # documented ratio == numerator / denominator in the executed output
            expected = (df[m["numerator"]] / df[m["denominator"]].where(df[m["denominator"]] != 0)).round(4)
            pd.testing.assert_series_equal(df[m["output_column"]], expected, check_names=False)
    documented = {m["output_column"] for m in registry["metrics"]} | set(registry["supporting_columns"])
    assert set(df.columns) <= documented


def test_get_metric_returns_definition_and_governed_value(conn, config, monthly):
    registry = gm.load_registry(config)
    result = gm.get_metric(conn, registry, "active_member_rate", FEB)
    assert result["value"] == round(2 / 3, 4)
    assert (result["numerator_value"], result["denominator_value"]) == (2, 3)
    spec = next(m for m in registry["metrics"] if m["metric_id"] == "active_member_rate")
    assert result["display_name"] == spec["display_name"]
    assert result["business_definition"] == spec["business_definition"]   # approved text, not re-written
    with pytest.raises(KeyError):
        gm.get_metric(conn, registry, "made_up_metric", FEB)


def test_validation_checks_pass_on_fixture(conn, config, monthly):
    registry = gm.load_registry(config)
    cohort = gm.compute_cohort_activity(conn, config)
    checks = gm.validate_metrics(conn, monthly.reset_index(), cohort, registry, config)
    assert (checks["status"] == "PASS").all(), checks[checks["status"] == "FAIL"].to_string()


def test_cohort_activity_excludes_unobserved_periods(conn, config):
    cohort = gm.compute_cohort_activity(conn, config)
    jan = cohort[cohort["cohort_month"] == JAN].set_index("months_since_registration")
    assert jan["cohort_size"].iloc[0] == 2
    assert jan["active_members"].to_dict() == {0: 1, 1: 1, 2: 0}   # c1 active Jan and Feb; c2 never
    mar = cohort[cohort["cohort_month"] == MAR]
    assert mar["months_since_registration"].tolist() == [0]        # no April row -> no fake zeros
