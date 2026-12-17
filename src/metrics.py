"""Governed loyalty program metrics.

Definitions live in config/metrics.json; the calculation lives in
sql/loyalty_metrics.sql. This module runs the SQL once, stores the result in
the SQLite table loyalty_monthly_metrics, validates it, and exposes
get_metric() so any consumer (reports, the future dashboard, or a future AI
assistant) returns the approved definition together with the governed value.

Run:  python -m src.metrics
"""
from __future__ import annotations

import json
import sqlite3
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import load_config, project_path  # noqa: E402

RATE_METRICS = ("active_member_rate", "redemption_participation_rate", "member_retention_rate")


def load_registry(config: dict) -> dict:
    with open(project_path(config["paths"]["metrics_registry"]), encoding="utf-8") as f:
        return json.load(f)


def _window(config: dict) -> dict:
    return {"start_date": config["data_window"]["start_date"], "end_date": config["data_window"]["end_date"]}


def compute_monthly_metrics(conn: sqlite3.Connection, config: dict, params: dict | None = None) -> pd.DataFrame:
    sql = project_path(config["paths"]["loyalty_metrics_sql"]).read_text(encoding="utf-8")
    return pd.read_sql_query(sql, conn, params=params or _window(config))


def compute_cohort_activity(conn: sqlite3.Connection, config: dict, params: dict | None = None) -> pd.DataFrame:
    sql = project_path(config["paths"]["cohort_activity_sql"]).read_text(encoding="utf-8")
    return pd.read_sql_query(sql, conn, params=params or _window(config))


def store_monthly_metrics(conn: sqlite3.Connection, monthly: pd.DataFrame, registry: dict) -> None:
    """Replace the governed table (it is fully derived and small)."""
    with conn:
        monthly.to_sql(registry["output_table"], conn, if_exists="replace", index=False)
        conn.execute(f"CREATE UNIQUE INDEX IF NOT EXISTS idx_{registry['output_table']}_month "
                     f"ON {registry['output_table']} (month_start)")


def get_metric(conn: sqlite3.Connection, registry: dict, metric_id: str, month_start: str) -> dict:
    """Approved definition + governed value for one metric and month.

    This is the single lookup path a dashboard or a future AI assistant would
    use, instead of writing its own SQL for the KPI.
    """
    spec = next((m for m in registry["metrics"] if m["metric_id"] == metric_id), None)
    if spec is None:
        raise KeyError(f"Unknown metric_id: {metric_id}")
    cols = [spec["output_column"]] + [c for c in (spec["numerator"], spec["denominator"]) if c]
    row = conn.execute(f"SELECT {', '.join(cols)} FROM {registry['output_table']} WHERE month_start = ?",
                       (month_start,)).fetchone()
    if row is None:
        raise KeyError(f"No governed value for month {month_start}")
    values = dict(zip(cols, row))
    return {**{k: spec[k] for k in ("metric_id", "display_name", "business_definition", "calculation",
                                    "known_limitations")},
            "month_start": month_start, "value": values[spec["output_column"]],
            "numerator_value": values.get(spec["numerator"]), "denominator_value": values.get(spec["denominator"])}


# --- Summaries ---------------------------------------------------------------

def latest_period_summary(monthly: pd.DataFrame, registry: dict) -> pd.DataFrame:
    m = monthly.set_index("month_start")
    latest = m.index.max()
    prev = (pd.Timestamp(latest) - pd.DateOffset(months=1)).strftime("%Y-%m-%d")
    year_ago = (pd.Timestamp(latest) - pd.DateOffset(years=1)).strftime("%Y-%m-%d")
    rows = []
    for spec in registry["metrics"]:
        col = spec["output_column"]
        cur, p, y = m.at[latest, col], m[col].get(prev), m[col].get(year_ago)
        rows.append({"metric_id": spec["metric_id"], "display_name": spec["display_name"], "unit": spec["unit"],
                     "month_start": latest, "value": cur, "previous_month": p,
                     "change_vs_previous_month": None if pd.isna(p) or pd.isna(cur) else round(cur - p, 4),
                     "same_month_prior_year": y,
                     "change_vs_prior_year": None if pd.isna(y) or pd.isna(cur) else round(cur - y, 4)})
    return pd.DataFrame(rows)


def cohort_summary(cohort: pd.DataFrame, months: tuple[int, ...] = (0, 1, 3, 6, 12, 24)) -> pd.DataFrame:
    """Compact pivot: activity rate at selected months since registration, by registration quarter."""
    df = cohort.copy()
    df["registration_quarter"] = pd.PeriodIndex(df["cohort_month"], freq="Q").astype(str)
    df = df[df["months_since_registration"].isin(months)]
    g = df.groupby(["registration_quarter", "months_since_registration"])[["active_members", "cohort_size"]].sum()
    rate = (g["active_members"] / g["cohort_size"]).round(3).unstack()
    rate.columns = [f"month_{c}" for c in rate.columns]
    sizes = cohort.assign(registration_quarter=pd.PeriodIndex(cohort["cohort_month"], freq="Q").astype(str)) \
        .drop_duplicates("cohort_month").groupby("registration_quarter")["cohort_size"].sum()
    return rate.join(sizes).reset_index()[["registration_quarter", "cohort_size"] + list(rate.columns)]


# --- Validation --------------------------------------------------------------

def validate_metrics(conn: sqlite3.Connection, monthly: pd.DataFrame, cohort: pd.DataFrame,
                     registry: dict, config: dict) -> pd.DataFrame:
    q = lambda sql: conn.execute(sql).fetchone()[0]  # noqa: E731
    first = monthly.iloc[0]
    rest = monthly.iloc[1:]
    end = config["data_window"]["end_date"]

    # Independent recalculation of monthly active members with pandas.
    ev = pd.read_sql_query("SELECT customer_id, event_date, event_type FROM loyalty_events", conn)
    ev = ev[ev["event_type"].isin(registry["qualifying_event_types"])]
    ev["month_start"] = pd.to_datetime(ev["event_date"]).dt.to_period("M").dt.start_time.dt.strftime("%Y-%m-%d")
    active_pd = ev.groupby("month_start")["customer_id"].nunique()
    active_sql = monthly.set_index("month_start")["active_members"]

    registry_cols = {m["output_column"] for m in registry["metrics"]}
    referenced = {c for m in registry["metrics"] for c in (m["numerator"], m["denominator"]) if c}
    documented = registry_cols | set(registry["supporting_columns"])
    rates = monthly[list(RATE_METRICS)]

    checks = [
        ("one_row_per_month", int(monthly["month_start"].duplicated().sum())),
        ("months_cover_data_window", abs(len(monthly) - len(pd.period_range(config["data_window"]["start_date"],
                                                                             end, freq="M")))),
        ("revenue_reconciles_to_transactions",
         int(abs(monthly["retail_revenue"].sum() - q("SELECT SUM(transaction_amount) FROM transactions")) > 0.01)),
        ("transactions_reconcile", int(monthly["retail_transactions"].sum() != q("SELECT COUNT(*) FROM transactions"))),
        ("points_earned_reconcile", int(monthly["points_earned"].sum() != q("SELECT SUM(points_earned) FROM loyalty_events"))),
        ("points_redeemed_reconcile",
         int(monthly["points_redeemed"].sum() != q("SELECT SUM(points_redeemed) FROM loyalty_events"))),
        ("new_members_sum_to_customers", int(monthly["new_members"].sum() != q("SELECT COUNT(*) FROM customers"))),
        ("registered_equals_cumulative_new",
         int((monthly["registered_members"] != monthly["new_members"].cumsum()).sum())),
        ("activity_events_reconcile", int(monthly["loyalty_activity_count"].sum() != q(
            "SELECT COUNT(*) FROM loyalty_events WHERE event_type IN ('purchase_earn', 'redemption')"))),
        ("active_members_match_independent_calc",
         int((active_sql.sub(active_pd.reindex(active_sql.index).fillna(0)).abs() > 0).sum())),
        ("active_not_above_registered", int((monthly["active_members"] > monthly["registered_members"]).sum())),
        ("redeeming_not_above_active", int((monthly["redeeming_members"] > monthly["active_members"]).sum())),
        ("retained_not_above_prior_active",
         int((rest["retained_members"] > rest["prior_month_active_members"]).sum())),
        ("rates_between_0_and_1", int(((rates < 0) | (rates > 1)).sum().sum())),
        ("first_month_retention_unavailable",
         int(pd.notna(first["member_retention_rate"]) or pd.notna(first["prior_month_active_members"]))),
        ("retention_available_after_first_month",
         int((rest["member_retention_rate"].isna() & (rest["prior_month_active_members"] > 0)).sum())),
        ("registry_columns_exist_in_sql_output", len((registry_cols | referenced) - set(monthly.columns))),
        ("sql_output_columns_documented", len(set(monthly.columns) - documented)),
        ("cohort_no_unobserved_periods", int((cohort["activity_month"] > end).sum())),
        ("cohort_active_not_above_size", int((cohort["active_members"] > cohort["cohort_size"]).sum())),
        ("cohort_sizes_sum_to_customers",
         int(cohort.drop_duplicates("cohort_month")["cohort_size"].sum() != q("SELECT COUNT(*) FROM customers"))),
    ]
    out = pd.DataFrame(checks, columns=["check", "violations"])
    out["status"] = np.where(out["violations"] == 0, "PASS", "FAIL")
    return out


# --- Charts ------------------------------------------------------------------

INK, INK_2, GRID = "#191919", "#666666", "#e5e5e5"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=8.5)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def chart_kpi_trends(monthly: pd.DataFrame, path: Path) -> None:
    x = pd.to_datetime(monthly["month_start"])
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.6), dpi=150, sharex=True)
    (a, b), (c, d) = axes

    a.plot(x, monthly["registered_members"], color=BLUE, linewidth=2, label="Registered members")
    a.plot(x, monthly["active_members"], color=ORANGE, linewidth=2, label="Active members")
    a.set_title("Members (month end) and monthly active members", loc="left", fontsize=10, color=INK)
    a.legend(frameon=False, fontsize=8)

    b.plot(x, 100 * monthly["active_member_rate"], color=BLUE, linewidth=2)
    b.set_title("Active member rate (%)", loc="left", fontsize=10, color=INK)

    c.plot(x, 100 * monthly["member_retention_rate"], color=BLUE, linewidth=2, label="Month-to-month retention")
    c.plot(x, 100 * monthly["redemption_participation_rate"], color=AQUA, linewidth=2,
           label="Redemption participation")
    c.set_title("Retention and redemption participation (%)", loc="left", fontsize=10, color=INK)
    c.legend(frameon=False, fontsize=8)
    c.set_ylim(0, 100)

    d.bar(x, monthly["retail_revenue"] / 1000, width=20, color=BLUE)
    d.set_title("Retail revenue ($ thousands)", loc="left", fontsize=10, color=INK)

    for ax in axes.flat:
        _style(ax)
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.suptitle("Loyalty program monthly KPIs, Jul 2023 - Jun 2026 (synthetic data)", x=0.01, ha="left",
                 color=INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_cohort_curves(cohort: pd.DataFrame, path: Path) -> None:
    df = cohort.copy()
    df["registration_year"] = df["cohort_month"].str[:4]
    curves = (df.groupby(["registration_year", "months_since_registration"])[["active_members", "cohort_size"]].sum())
    curves = (curves["active_members"] / curves["cohort_size"]).unstack(0)
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=150)
    for year, color in zip(curves.columns, [BLUE, ORANGE, AQUA, "#f2a600"]):
        s = curves[year].dropna()
        ax.plot(s.index, 100 * s, color=color, linewidth=2, label=f"Registered {year}")
    ax.set_xlabel("Months since registration (0 = registration month)", color=INK_2, fontsize=9)
    ax.set_ylabel("% of cohort active in that month", color=INK_2, fontsize=9)
    ax.set_title("Cohort activity by registration year (point-in-month activity, observed periods only)",
                 loc="left", color=INK, fontsize=10.5)
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, fontsize=8.5)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# --- Pipeline ----------------------------------------------------------------

def run(conn: sqlite3.Connection, config: dict, out_dir: Path) -> dict:
    registry = load_registry(config)
    monthly = compute_monthly_metrics(conn, config)
    cohort = compute_cohort_activity(conn, config)
    store_monthly_metrics(conn, monthly, registry)
    with conn:  # month-level cohort grid for the dashboard heatmap (observed periods only)
        cohort.to_sql("loyalty_cohort_activity", conn, if_exists="replace", index=False)
    checks = validate_metrics(conn, monthly, cohort, registry, config)
    latest = latest_period_summary(monthly, registry)
    cohorts = cohort_summary(cohort)

    out_dir.mkdir(parents=True, exist_ok=True)
    monthly.to_csv(out_dir / "monthly_kpis.csv", index=False)
    latest.to_csv(out_dir / "latest_period_summary.csv", index=False)
    checks.to_csv(out_dir / "metric_validation.csv", index=False)
    cohorts.to_csv(out_dir / "cohort_activity_summary.csv", index=False)
    chart_kpi_trends(monthly, out_dir / "kpi_trends.png")
    chart_cohort_curves(cohort, out_dir / "cohort_activity.png")
    return {"registry": registry, "monthly": monthly, "cohort": cohort, "checks": checks,
            "latest": latest, "cohorts": cohorts}


def main() -> int:
    config = load_config()
    out_dir = project_path(config["paths"]["loyalty_output_dir"])
    started = time.perf_counter()
    with sqlite3.connect(project_path(config["paths"]["database"])) as conn:
        r = run(conn, config, out_dir)
        example = get_metric(conn, r["registry"], "active_member_rate", r["monthly"]["month_start"].max())
    total = time.perf_counter() - started
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print("== latest period ==\n" + r["latest"].to_string(index=False))
        print("\n== monthly KPIs (every 6th month) ==\n" + r["monthly"].iloc[::6].to_string(index=False))
        print("\n== cohort summary ==\n" + r["cohorts"].to_string(index=False))
        print("\n== validation ==\n" + r["checks"].to_string(index=False))
    print("\n== get_metric example ==")
    for k, v in example.items():
        print(f"  {k}: {v}")
    print(f"\nTotal {total:.2f}s. Outputs written to {out_dir}")
    return 0 if (r["checks"]["status"] == "PASS").all() else 1


if __name__ == "__main__":
    sys.exit(main())
