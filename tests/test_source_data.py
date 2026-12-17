"""Source data tests: reproducibility of the generator and integrity of the database.

A small customer sample keeps the suite fast; the generation logic is identical
to the full run.
"""
from __future__ import annotations

import sqlite3

import pandas as pd
import pytest

from src.build_database import build_database
from src.config import load_config, project_path
from src.generate_data import generate_all, write_csvs
from src.validate_data import run_checks, sql_parameters

N_TEST_CUSTOMERS = 400


@pytest.fixture(scope="module")
def config():
    return load_config()


@pytest.fixture(scope="module")
def tables(config):
    return generate_all(config, N_TEST_CUSTOMERS)


@pytest.fixture(scope="module")
def db_conn(tables, config, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("source_data")
    write_csvs(tables, tmp / "raw")
    db_path = tmp / "test.db"
    build_database(tmp / "raw", db_path, project_path(config["paths"]["schema_sql"]))
    conn = sqlite3.connect(db_path)
    yield conn
    conn.close()


def test_generation_is_reproducible(config, tables):
    again = generate_all(config, N_TEST_CUSTOMERS)
    for name, df in tables.items():
        pd.testing.assert_frame_equal(df, again[name], obj=name)


def test_expected_columns(tables):
    assert list(tables["customers"].columns) == [
        "customer_id", "registration_date", "region", "acquisition_channel", "membership_tier"]
    assert list(tables["transactions"].columns) == [
        "transaction_id", "customer_id", "transaction_date", "transaction_amount",
        "product_category", "sales_channel"]
    assert list(tables["loyalty_events"].columns) == [
        "event_id", "customer_id", "event_date", "event_type",
        "points_earned", "points_redeemed", "transaction_id"]


def test_hidden_profile_not_exported(tables):
    assert "profile" not in tables["customers"].columns


def test_not_every_transaction_earns_points(tables):
    earn = tables["loyalty_events"].query("event_type == 'purchase_earn'")
    linked_share = earn["transaction_id"].nunique() / len(tables["transactions"])
    assert 0.5 < linked_share < 1.0


def test_loaded_row_counts_match_generated(db_conn, tables):
    for name, df in tables.items():
        assert db_conn.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0] == len(df)


def test_foreign_keys_hold(db_conn):
    assert db_conn.execute("PRAGMA foreign_key_check").fetchall() == []


def test_all_validation_checks_pass(db_conn, config):
    results = run_checks(db_conn, project_path(config["paths"]["validation_sql"]),
                         sql_parameters(config))
    failed = results[results["status"] == "FAIL"]
    assert failed.empty, failed.to_string()
