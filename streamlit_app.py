"""Streamlit Community Cloud entry point.

The SQLite database and raw data are generated, not committed. On a fresh
server this script runs the existing pipeline (run.py) once, then hands over
to the unchanged dashboard (app.py). Later reruns and sessions only perform a
quick read-only readiness check.

Locally, `streamlit run app.py` after `python run.py` remains the normal path.
"""
from __future__ import annotations

import contextlib
import runpy
import sqlite3
import subprocess
import sys
import threading

import streamlit as st

from run import completion_marker
from src.config import PROJECT_ROOT, load_config, project_path

st.set_page_config(page_title="Customer Intelligence Analytics", layout="wide")

DB_PATH = project_path(load_config()["paths"]["database"])
LOCK_PATH = DB_PATH.parent / ".pipeline.lock"
REQUIRED_TABLES = {"customers", "transactions", "loyalty_events", "customer_360", "customer_segments",
                   "customer_clusters", "model_scores", "loyalty_monthly_metrics", "loyalty_cohort_activity"}
PIPELINE_TIMEOUT_SECONDS = 900
_THREAD_LOCK = threading.Lock()  # sessions are threads of one server process


def data_ready() -> bool:
    """True only if the last pipeline run completed and the dashboard's tables exist."""
    if not (completion_marker().exists() and DB_PATH.exists()):
        return False
    try:
        with contextlib.closing(sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)) as conn:
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    except sqlite3.Error:
        return False
    return REQUIRED_TABLES <= tables


@contextlib.contextmanager
def pipeline_lock():
    """Serialize initialization across sessions (threads) and, on Linux/macOS, processes."""
    with _THREAD_LOCK:
        LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(LOCK_PATH, "w") as handle:
            try:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX)  # released when the file is closed
            except ImportError:  # Windows: the thread lock covers a single server process
                pass
            yield


def initialize() -> None:
    """Run the pipeline unless another session completed it while we waited."""
    with pipeline_lock():
        if data_ready():
            return
        proc = subprocess.run([sys.executable, "run.py", "--quiet"], cwd=PROJECT_ROOT,
                              capture_output=True, text=True, timeout=PIPELINE_TIMEOUT_SECONDS)
        if proc.returncode != 0 or not data_ready():
            output = (proc.stdout + proc.stderr).strip()
            raise RuntimeError("\n".join(output.splitlines()[-60:]) or f"run.py exited with {proc.returncode}")


if not data_ready():
    loading = st.empty()
    with loading.container():
        st.title("Customer Intelligence & Loyalty Analytics")
        st.info("First start on this server: generating the synthetic data and running the analytics pipeline "
                "(usually under a minute). This happens once; later visits open the dashboard directly.")
        try:
            with st.spinner("Running pipeline: data generation, validation, Customer 360, segmentation, "
                            "model and governed metrics..."):
                initialize()
        except Exception as exc:  # show the failure instead of a broken dashboard
            st.error("The analytics pipeline could not be completed, so the dashboard cannot be shown.")
            with st.expander("Pipeline output"):
                st.code(str(exc) or type(exc).__name__)
            st.button("Retry")
            st.stop()
    loading.empty()

runpy.run_path(str(PROJECT_ROOT / "app.py"), run_name="__main__")
