"""Build the point-in-time Customer 360 table in SQLite.

For each snapshot date the SQL in sql/customer_360.sql is executed and its rows
replace any existing rows for that snapshot, inside one transaction. Reruns are
therefore safe, and the (customer_id, snapshot_date) primary key guarantees the
grain. After the build, validation checks and reconciliation run, and small
summaries are written to outputs/customer_360/.

Run:  python -m src.build_customer_360                      # configured snapshots
      python -m src.build_customer_360 --snapshot 2025-09-30 # any single date
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
import time
from pathlib import Path

import pandas as pd

from src.config import load_config, project_path, snapshot_dates
from src.validate_data import validate_customer_360

TABLE = "customer_360"
ID_COLUMNS = ["customer_id", "snapshot_date", "registration_date", "region", "acquisition_channel"]


def create_table(conn: sqlite3.Connection, table_sql_path: Path) -> None:
    conn.executescript(table_sql_path.read_text(encoding="utf-8"))


def build_snapshot(conn: sqlite3.Connection, snapshot_date: str, c360_sql: str) -> int:
    """Replace one snapshot's rows. Returns the number of rows written."""
    snapshot_date = pd.Timestamp(snapshot_date).strftime("%Y-%m-%d")  # fails fast on an invalid date
    with conn:  # one transaction: delete + insert succeed or fail together
        conn.execute(f"DELETE FROM {TABLE} WHERE snapshot_date = ?", (snapshot_date,))
        conn.execute(f"INSERT INTO {TABLE} {c360_sql.rstrip().rstrip(';')}",
                     {"snapshot_date": snapshot_date})
    return conn.execute(f"SELECT COUNT(*) FROM {TABLE} WHERE snapshot_date = ?",
                        (snapshot_date,)).fetchone()[0]


def build_customer_360(conn: sqlite3.Connection, snapshots: list[str], config: dict) -> dict[str, int]:
    paths = config["paths"]
    create_table(conn, project_path(paths["customer_360_table_sql"]))
    c360_sql = project_path(paths["customer_360_sql"]).read_text(encoding="utf-8")
    return {s: build_snapshot(conn, s, c360_sql) for s in snapshots}


def feature_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Distribution and missing values of every numeric feature, per snapshot."""
    numeric = [c for c in df.columns if c not in ID_COLUMNS]
    rows = []
    for snapshot, g in df.groupby("snapshot_date"):
        for col in numeric:
            s = g[col]
            rows.append({
                "snapshot_date": snapshot, "feature": col,
                "missing": int(s.isna().sum()), "missing_pct": round(100 * s.isna().mean(), 1),
                "zero_pct": round(100 * (s == 0).mean(), 1),
                "min": s.min(), "median": s.median(), "mean": round(s.mean(), 2),
                "p95": s.quantile(0.95), "max": s.max(),
            })
    return pd.DataFrame(rows)


def snapshot_summary(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby("snapshot_date").agg(
        customers=("customer_id", "count"),
        no_purchase_history=("days_since_last_purchase", lambda s: int(s.isna().sum())),
        purchased_last_90d=("transaction_count_90d", lambda s: int((s > 0).sum())),
        purchased_last_180d=("transaction_count_180d", lambda s: int((s > 0).sum())),
        median_tenure_days=("customer_tenure_days", "median"),
        total_spending_180d=("spending_180d", "sum"),
        avg_spending_180d=("spending_180d", "mean"),
        median_days_since_last_purchase=("days_since_last_purchase", "median"),
    ).round(2).reset_index()


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the Customer 360 table.")
    parser.add_argument("--snapshot", action="append",
                        help="Snapshot date (YYYY-MM-DD). Repeatable. Defaults to the configured snapshots.")
    args = parser.parse_args()

    config = load_config()
    snapshots = args.snapshot or snapshot_dates(config)
    out_dir = project_path(config["paths"]["customer_360_output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    with sqlite3.connect(project_path(config["paths"]["database"])) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        counts = build_customer_360(conn, snapshots, config)
        build_seconds = time.perf_counter() - started
        checks, recon = validate_customer_360(conn, config, snapshots)
        df = pd.read_sql_query(f"SELECT * FROM {TABLE} WHERE snapshot_date IN ({','.join('?' * len(snapshots))})",
                               conn, params=snapshots)
    total_seconds = time.perf_counter() - started

    summary = snapshot_summary(df)
    profile = feature_profile(df)
    summary.to_csv(out_dir / "snapshot_summary.csv", index=False)
    profile.to_csv(out_dir / "feature_profile.csv", index=False)
    checks.to_csv(out_dir / "validation_results.csv", index=False)
    recon.to_csv(out_dir / "reconciliation.csv", index=False)
    sample_snapshot = config["observation_design"]["test_snapshot_date"]
    if sample_snapshot in snapshots:
        df[df["snapshot_date"] == sample_snapshot].sort_values("customer_id").head(5).to_csv(
            out_dir / "sample_records.csv", index=False)

    with pd.option_context("display.width", 160, "display.max_columns", 30):
        print("== rows per snapshot ==")
        for s, n in counts.items():
            print(f"  {s}: {n:,}")
        print(f"\nFeatures (excluding customer_id, snapshot_date): {df.shape[1] - 2}")
        print("\n== snapshot summary ==\n" + summary.to_string(index=False))
        print("\n== reconciliation ==\n" + recon.to_string(index=False))
        failed_checks = checks[checks["status"] == "FAIL"]
        print(f"\nValidation checks: {len(checks) - len(failed_checks)}/{len(checks)} passed")
        if not failed_checks.empty:
            print(failed_checks.to_string(index=False))
    failed_recon = int((recon["status"] == "FAIL").sum())
    print(f"Reconciliation:    {len(recon) - failed_recon}/{len(recon)} passed")
    print(f"Build time {build_seconds:.2f}s, total with validation {total_seconds:.2f}s")
    print(f"Summaries written to {out_dir}")
    return 1 if (len(failed_checks) or failed_recon) else 0


if __name__ == "__main__":
    sys.exit(main())
