"""Project configuration loader."""
from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config" / "settings.json"


def load_config(path: Path = CONFIG_PATH) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def project_path(relative: str) -> Path:
    """Resolve a path from settings.json relative to the project root."""
    return PROJECT_ROOT / relative


def snapshot_dates(config: dict) -> list[str]:
    """Customer 360 snapshots: training, testing, and latest descriptive snapshot."""
    obs = config["observation_design"]
    return [obs["train_snapshot_date"], obs["test_snapshot_date"], obs["descriptive_snapshot_date"]]


def outcome_end_date(snapshot: str, config: dict) -> str:
    """Last day of the prediction horizon that follows a snapshot (month-end aligned)."""
    import pandas as pd  # local import keeps this module lightweight

    months = config["observation_design"]["prediction_horizon_months"]
    end = pd.Timestamp(snapshot) + pd.DateOffset(months=months) + pd.offsets.MonthEnd(0)
    return end.strftime("%Y-%m-%d")
