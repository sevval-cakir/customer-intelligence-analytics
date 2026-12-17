"""Run the source data validation checks and data profile against the SQLite database.

Checks live in sql/validation/source_data_checks.sql; each returns a violation count.
Results are printed and saved to outputs/validation/. The script exits with a
non-zero status if any check fails.

Run:  python -m src.validate_data
"""
from __future__ import annotations

import re
import sqlite3
import sys
from pathlib import Path

import pandas as pd

from src.config import load_config, project_path


def parse_named_sql(path: Path, marker: str) -> list[dict]:
    """Split a SQL file into blocks that start with '-- <marker>: <name>'."""
    blocks = []
    for chunk in re.split(rf"^--\s*{marker}:\s*", path.read_text(encoding="utf-8"), flags=re.M)[1:]:
        name, _, body = chunk.partition("\n")
        desc = re.search(r"^--\s*description:\s*(.+)$", body, flags=re.M)
        blocks.append({"name": name.strip(), "description": desc.group(1).strip() if desc else "",
                       "sql": body.strip()})
    return blocks


def sql_parameters(config: dict) -> dict:
    obs = config["observation_design"]
    horizon = pd.DateOffset(months=obs["prediction_horizon_months"])

    def end_of(snapshot: str) -> str:
        """Last day of the prediction horizon that follows a snapshot date."""
        return (pd.Timestamp(snapshot) + horizon + pd.offsets.MonthEnd(0)).strftime("%Y-%m-%d")

    return {
        "start_date": config["data_window"]["start_date"],
        "end_date": config["data_window"]["end_date"],
        "max_amount": config["validation"]["max_plausible_transaction_amount"],
        "train_snapshot": obs["train_snapshot_date"],
        "train_horizon_end": end_of(obs["train_snapshot_date"]),
        "test_snapshot": obs["test_snapshot_date"],
        "test_horizon_end": end_of(obs["test_snapshot_date"]),
    }


def run_checks(conn: sqlite3.Connection, checks_path: Path, params: dict) -> pd.DataFrame:
    results = []
    for check in parse_named_sql(checks_path, "check"):
        violations = conn.execute(check["sql"], params).fetchone()[0]
        results.append({"check": check["name"], "description": check["description"],
                        "violations": violations, "status": "PASS" if violations == 0 else "FAIL"})
    return pd.DataFrame(results)


def run_profile(conn: sqlite3.Connection, profile_path: Path, params: dict) -> dict[str, pd.DataFrame]:
    return {q["name"]: pd.read_sql_query(q["sql"], conn, params=params)
            for q in parse_named_sql(profile_path, "query")}


RECONCILIATION_TOLERANCE = 0.01  # currency units; counts must match exactly


def validate_customer_360(conn: sqlite3.Connection, config: dict,
                          snapshots: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run Customer 360 checks and source-to-target reconciliation for each snapshot."""
    paths = config["paths"]
    checks_path = project_path(paths["customer_360_checks_sql"])
    recon_sql = project_path(paths["customer_360_reconciliation_sql"]).read_text(encoding="utf-8")

    checks, recons = [], []
    for snapshot in snapshots:
        params = {"snapshot_date": snapshot, "start_date": config["data_window"]["start_date"]}
        checks.append(run_checks(conn, checks_path, params).assign(snapshot_date=snapshot))
        recons.append(pd.read_sql_query(recon_sql, conn, params=params).assign(snapshot_date=snapshot))

    checks_df = pd.concat(checks, ignore_index=True)
    recon_df = pd.concat(recons, ignore_index=True)
    recon_df["difference"] = (recon_df["target_value"].fillna(0) - recon_df["source_value"].fillna(0)).round(2)
    recon_df["status"] = (recon_df["difference"].abs() <= RECONCILIATION_TOLERANCE).map({True: "PASS", False: "FAIL"})
    cols = ["snapshot_date", "metric", "source_value", "target_value", "difference", "status"]
    return checks_df[["snapshot_date", "check", "description", "violations", "status"]], recon_df[cols]


def main() -> int:
    config = load_config()
    paths = config["paths"]
    params = sql_parameters(config)

    with sqlite3.connect(project_path(paths["database"])) as conn:
        profile = run_profile(conn, project_path(paths["profile_sql"]), params)
        results = run_checks(conn, project_path(paths["validation_sql"]), params)
        has_c360 = conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'customer_360'").fetchone()
        c360_checks = recon = None
        if has_c360:
            snapshots = [r[0] for r in conn.execute(
                "SELECT DISTINCT snapshot_date FROM customer_360 ORDER BY 1")]
            c360_checks, recon = validate_customer_360(conn, config, snapshots)

    with pd.option_context("display.width", 140, "display.max_colwidth", 80):
        for name, df in profile.items():
            print(f"\n== {name} ==")
            print(df.to_string(index=False))
        print("\n== validation_checks ==")
        print(results.to_string(index=False))

    out = project_path(paths["validation_output"])
    out.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(out, index=False)

    failed = int((results["status"] == "FAIL").sum())
    print(f"\nSource data checks: {len(results) - failed}/{len(results)} passed. Results saved to {out}")
    if c360_checks is not None:
        c360_failed = int((c360_checks["status"] == "FAIL").sum())
        recon_failed = int((recon["status"] == "FAIL").sum())
        failed += c360_failed + recon_failed
        print(f"Customer 360 checks: {len(c360_checks) - c360_failed}/{len(c360_checks)} passed, "
              f"reconciliation: {len(recon) - recon_failed}/{len(recon)} passed "
              f"(details: python -m src.build_customer_360)")
    return 1 if failed else 0

if __name__ == "__main__":
    sys.exit(main())
