"""Dashboard smoke tests (Streamlit AppTest).

These run the real app against the project database, so they are skipped if the
pipeline has not been executed yet. They check that every tab renders, that
interactive controls work, that displayed KPIs equal the governed table, and
that the dashboard never modifies the database.
"""
from __future__ import annotations

import hashlib
import sqlite3

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.config import load_config, project_path

CONFIG = load_config()
DB = project_path(CONFIG["paths"]["database"])
REQUIRED = {"loyalty_monthly_metrics", "customer_segments", "model_scores", "loyalty_cohort_activity"}


def _db_ready() -> bool:
    if not DB.exists():
        return False
    with sqlite3.connect(DB) as conn:
        return REQUIRED <= {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}


pytestmark = pytest.mark.skipif(not _db_ready(), reason="pipeline outputs not built")


def _digest() -> str:
    return hashlib.md5(DB.read_bytes()).hexdigest()


def _governed() -> pd.DataFrame:
    with sqlite3.connect(DB) as conn:
        return pd.read_sql_query("SELECT * FROM loyalty_monthly_metrics ORDER BY month_start", conn)


@pytest.fixture(scope="module")
def app():
    before = _digest()
    at = AppTest.from_file(str(project_path("app.py")), default_timeout=90).run()
    yield at
    assert _digest() == before, "dashboard modified the database"


def metric_values(at) -> dict:
    return {m.label: (m.value, m.delta) for m in at.metric}


def test_all_tabs_render_without_errors(app):
    assert not app.exception
    assert not app.error
    assert not app.warning                     # e.g. no deprecation banners
    assert [t.label for t in app.tabs] == ["Executive Overview", "Customer Segmentation",
                                           "Predictive Analytics", "Data Quality & Governance"]


def test_default_month_kpis_match_governed_table(app):
    latest = _governed().iloc[-1]
    prev = _governed().iloc[-2]
    v = metric_values(app)
    assert app.selectbox(key="exec_month").value == latest.month_start
    assert v["Total Registered Members"] == (f"{latest.registered_members:,}",
                                             f"{latest.registered_members - prev.registered_members:+,}")
    assert v["Monthly Active Members"][0] == f"{latest.active_members:,}"
    assert v["Active Member Rate"] == (f"{100 * latest.active_member_rate:.1f}%",
                                       f"{100 * (latest.active_member_rate - prev.active_member_rate):+.1f} pp")
    assert v["Member Retention Rate"][0] == f"{100 * latest.member_retention_rate:.1f}%"
    assert v["Redemption Participation Rate"][0] == f"{100 * latest.redemption_participation_rate:.1f}%"
    assert v["Retail Revenue"][0] == f"${latest.retail_revenue:,.0f}"


def test_month_selector_updates_kpis_and_handles_first_month(app):
    first = _governed().iloc[0]
    app.selectbox(key="exec_month").set_value(first.month_start).run()
    v = metric_values(app)
    assert not app.exception
    assert v["Total Registered Members"][0] == f"{first.registered_members:,}"
    assert v["Member Retention Rate"][0] == "n/a"        # no prior month observed
    assert not v["Total Registered Members"][1]          # no previous-month comparison


def test_segmentation_and_governance_controls(app):
    app.radio(key="seg_snapshot").set_value(sorted(app.radio(key="seg_snapshot").options)[0]).run()
    app.selectbox(key="seg_transition").select_index(1).run()   # second transition period
    app.selectbox(key="gov_metric").set_value("Member Retention Rate").run()
    app.selectbox(key="gov_month").set_value(_governed().iloc[0].month_start).run()
    assert not app.exception
    lookup = [m for m in app.metric if m.label.startswith("Member Retention Rate ·")]
    assert lookup and lookup[0].value == "n/a"


def test_model_tab_shows_saved_evaluation(app):
    metrics = pd.read_csv(project_path("outputs/model/evaluation_metrics.csv")).set_index("metric")
    v = metric_values(app)
    assert v["ROC-AUC"][0] == f"{metrics.at['roc_auc', 'model']:.3f}"
    assert v["Average precision"][0] == f"{metrics.at['average_precision', 'model']:.3f}"


def test_cloud_entry_point_opens_dashboard_without_rebuilding():
    from run import completion_marker
    marker = completion_marker()
    if not marker.exists():
        pytest.skip("no completed pipeline run (python run.py)")
    marker_time, db_before = marker.stat().st_mtime_ns, _digest()
    at = AppTest.from_file(str(project_path("streamlit_app.py")), default_timeout=90).run()
    assert not at.exception and not at.error
    assert [t.label for t in at.tabs] == ["Executive Overview", "Customer Segmentation",
                                          "Predictive Analytics", "Data Quality & Governance"]
    assert marker.stat().st_mtime_ns == marker_time and _digest() == db_before  # pipeline not rerun
