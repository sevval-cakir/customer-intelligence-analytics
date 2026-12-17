"""Load the generated CSV files into a local SQLite database.

Run:  python -m src.build_database
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

from src.config import load_config, project_path

TABLES = ["customers", "transactions", "loyalty_events"]  # load order respects foreign keys


def build_database(raw_dir: Path, db_path: Path, schema_path: Path) -> dict[str, int]:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()

    counts = {}
    with sqlite3.connect(db_path) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.executescript(schema_path.read_text(encoding="utf-8"))
        for table in TABLES:
            df = pd.read_csv(raw_dir / f"{table}.csv")
            if table == "loyalty_events":  # nullable integer, not float
                df["transaction_id"] = df["transaction_id"].astype("Int64")
            # append keeps the schema (keys and constraints) defined in schema.sql
            df.to_sql(table, conn, if_exists="append", index=False, chunksize=10_000)
            counts[table] = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        violations = conn.execute("PRAGMA foreign_key_check").fetchall()
        if violations:
            raise RuntimeError(f"Foreign key violations after load: {violations[:5]}")
    return counts


def main() -> None:
    config = load_config()
    paths = config["paths"]
    db_path = project_path(paths["database"])
    counts = build_database(project_path(paths["raw_data_dir"]), db_path,
                            project_path(paths["schema_sql"]))
    for table, n in counts.items():
        print(f"{table:<15} {n:>9,} rows loaded")
    print(f"Database: {db_path}")


if __name__ == "__main__":
    main()
