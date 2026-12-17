"""Run the full analytical pipeline in order.

Each stage is the module's own command-line entry point (python -m src.<module>),
so this script adds no analytical logic. Execution stops at the first failing stage.

Run:  python run.py            # full output from every stage
      python run.py --quiet    # progress and summary only; a failing stage's output is shown
The dashboard is a separate command:  streamlit run app.py
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time

from src.config import PROJECT_ROOT, load_config, project_path

# Written only after every stage succeeds; removed when a run starts. Lets
# streamlit_app.py tell a complete build from an interrupted one.
COMPLETION_MARKER = ".pipeline_complete"


def completion_marker():
    return project_path(load_config()["paths"]["database"]).parent / COMPLETION_MARKER


STAGES = [
    ("Generate synthetic data", "src.generate_data"),
    ("Build SQLite database", "src.build_database"),
    ("Validate source data", "src.validate_data"),
    ("Build Customer 360 snapshots", "src.build_customer_360"),
    ("Segmentation (lifecycle rules and K-Means)", "src.segmentation"),
    ("Predictive model (train and evaluate)", "src.predictive_model"),
    ("Governed loyalty metrics and cohorts", "src.metrics"),
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the full analytical pipeline.")
    parser.add_argument("--quiet", action="store_true", help="show only progress and the summary")
    args = parser.parse_args()

    marker = completion_marker()
    marker.unlink(missing_ok=True)
    results = []
    started = time.perf_counter()
    for i, (name, module) in enumerate(STAGES, start=1):
        print(f"\n[{i}/{len(STAGES)}] {name}  (python -m {module})", flush=True)
        t0 = time.perf_counter()
        proc = subprocess.run([sys.executable, "-m", module], cwd=PROJECT_ROOT,
                              capture_output=args.quiet, text=True)
        seconds = time.perf_counter() - t0
        ok = proc.returncode == 0
        results.append((name, "OK" if ok else f"FAILED (exit {proc.returncode})", seconds))
        if not ok:
            if args.quiet:
                print(proc.stdout + proc.stderr)
            break
        print(f"      done in {seconds:.1f}s", flush=True)

    print("\n== Pipeline summary ==")
    for name, status, seconds in results:
        print(f"  {name:<46} {status:<18} {seconds:6.1f}s")
    for name, _ in STAGES[len(results):]:
        print(f"  {name:<46} {'not run':<18}")
    failed = any(status != "OK" for _, status, _ in results)
    print(f"\n{'Pipeline stopped: a stage failed.' if failed else 'All stages completed.'} "
          f"Total {time.perf_counter() - started:.1f}s")
    if not failed:
        marker.write_text("ok\n", encoding="utf-8")
        print("Next: pytest   |   streamlit run app.py")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
