"""Six-month loyalty inactivity model (Logistic Regression) and business-rule baseline.

Design
  * Train on the 2025-06-30 snapshot (outcomes 2025-07-01..2025-12-31).
  * Test on the 2025-12-31 snapshot (outcomes 2026-01-01..2026-06-30).
  * Score the 2026-06-30 snapshot for illustration only (outcomes unknown).
  * Everything that is fitted (imputer, scaler, model) sees training rows only.
  * The same customer can appear in both historical snapshots: this is a
    temporal evaluation of a recurring population, not of unseen customers.

Run:  python -m src.predictive_model
"""
from __future__ import annotations

import math
import sqlite3
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,  # noqa: E402
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import FunctionTransformer, StandardScaler  # noqa: E402

from src.config import load_config, outcome_end_date, project_path  # noqa: E402

TARGET = "inactive_next_6m"
BASELINE_FEATURE = "days_since_last_loyalty_activity"

# One feature per behavior. Redundant alternatives (Spearman |rho| >= 0.86 on the
# TRAINING snapshot) were dropped: days_since_last_purchase (vs loyalty recency),
# transaction_count_180d and loyalty_activity_count_90d/180d (vs 90-day purchase
# count), purchase_activity_change (vs loyalty_activity_change). spending_180d
# largely repeats frequency, so basket size represents monetary value instead.
FEATURES = {
    "days_since_last_loyalty_activity": "Loyalty recency (the baseline's signal)",
    "transaction_count_90d": "Recent purchase frequency",
    "redemption_count_180d": "Rewards redemption frequency",
    "average_transaction_value_180d": "Monetary value per purchase",
    "loyalty_activity_change": "Trend: last 90 vs previous 90 days, bounded [-1, 1]",
    "customer_tenure_days": "Membership tenure",
}
LOG_FEATURES = ["days_since_last_loyalty_activity", "transaction_count_90d",
                "redemption_count_180d", "average_transaction_value_180d"]   # right-skewed
LINEAR_FEATURES = [f for f in FEATURES if f not in LOG_FEATURES]
FORBIDDEN_FEATURES = {"customer_id", "membership_tier", "cluster_id", "cluster_name",
                      "lifecycle_segment", TARGET, "qualifying_events_next_6m"}


# --- Labels ------------------------------------------------------------------

def build_labels(conn: sqlite3.Connection, snapshot: str, config: dict) -> int:
    """Create labels for one snapshot; refuses if the outcome window is incomplete."""
    end = outcome_end_date(snapshot, config)
    data_end = config["data_window"]["end_date"]
    if end > data_end:
        raise ValueError(f"Outcome window for {snapshot} ends {end}, after the last observed date {data_end}")
    paths = config["paths"]
    conn.executescript(project_path(paths["model_tables_sql"]).read_text(encoding="utf-8"))
    sql = project_path(paths["inactivity_labels_sql"]).read_text(encoding="utf-8").rstrip().rstrip(";")
    with conn:
        conn.execute("DELETE FROM model_labels WHERE snapshot_date = ?", (snapshot,))
        conn.execute(f"INSERT INTO model_labels {sql}", {"snapshot_date": snapshot, "outcome_end_date": end})
    return conn.execute("SELECT COUNT(*) FROM model_labels WHERE snapshot_date = ?", (snapshot,)).fetchone()[0]


def load_labeled(conn: sqlite3.Connection, snapshot: str) -> pd.DataFrame:
    return pd.read_sql_query("""
        SELECT x.*, l.inactive_next_6m
        FROM customer_360 x
        JOIN model_labels l USING (customer_id, snapshot_date)
        WHERE x.snapshot_date = ?
        ORDER BY x.customer_id""", conn, params=(snapshot,))


def load_eligible_unlabeled(conn: sqlite3.Connection, snapshot: str) -> pd.DataFrame:
    """Same eligibility rule as the label SQL, for a snapshot without outcomes."""
    return pd.read_sql_query("""
        SELECT * FROM customer_360
        WHERE snapshot_date = ? AND loyalty_activity_count_90d >= 1
        ORDER BY customer_id""", conn, params=(snapshot,))


def validate_labels(conn: sqlite3.Connection, snapshots: list[str], config: dict) -> pd.DataFrame:
    rows = []
    for s in snapshots:
        q = lambda sql: conn.execute(sql, {"s": s, "end": outcome_end_date(s, config)}).fetchone()[0]  # noqa: E731
        rows += [
            (s, "labels_cover_all_eligible", q("""
                SELECT COUNT(*) FROM customer_360 x WHERE snapshot_date = :s AND loyalty_activity_count_90d >= 1
                AND NOT EXISTS (SELECT 1 FROM model_labels l WHERE l.customer_id = x.customer_id
                                AND l.snapshot_date = :s)""")),
            (s, "labels_only_eligible", q("""
                SELECT COUNT(*) FROM model_labels l JOIN customer_360 x USING (customer_id, snapshot_date)
                WHERE l.snapshot_date = :s AND x.loyalty_activity_count_90d < 1""")),
            (s, "labels_no_duplicates", q("""
                SELECT COUNT(*) - COUNT(DISTINCT customer_id) FROM model_labels WHERE snapshot_date = :s""")),
            (s, "label_matches_event_count", q("""
                SELECT COUNT(*) FROM model_labels WHERE snapshot_date = :s
                AND inactive_next_6m <> (qualifying_events_next_6m = 0)""")),
            (s, "outcome_window_complete", int(outcome_end_date(s, config) > config["data_window"]["end_date"])),
            (s, "outcome_window_dates", q("""
                SELECT COUNT(*) FROM model_labels WHERE snapshot_date = :s
                AND (outcome_start_date <> date(:s, '+1 day') OR outcome_end_date <> :end)""")),
        ]
    out = pd.DataFrame(rows, columns=["snapshot_date", "check", "violations"])
    out["status"] = np.where(out["violations"] == 0, "PASS", "FAIL")
    return out


# --- Model -------------------------------------------------------------------

def build_pipeline(config: dict) -> Pipeline:
    lr = config["model"]["logistic_regression"]
    preprocess = ColumnTransformer([
        ("log", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one"))]), LOG_FEATURES),
        ("linear", SimpleImputer(strategy="median"), LINEAR_FEATURES),
    ])
    return Pipeline([
        ("preprocess", preprocess),
        ("scale", StandardScaler()),
        ("model", LogisticRegression(C=lr["C"], penalty=lr["penalty"], solver=lr["solver"],
                                     max_iter=lr["max_iter"])),
    ])


def train_model(train: pd.DataFrame, config: dict) -> Pipeline:
    """Fit on training rows only. Raises if the solver does not converge."""
    pipe = build_pipeline(config)
    # np.errstate: numpy 2.0 + Apple Accelerate raises spurious floating-point
    # warnings inside matmul on macOS; results are checked to be finite instead.
    with warnings.catch_warnings(), np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        warnings.simplefilter("error", ConvergenceWarning)
        pipe.fit(train[list(FEATURES)], train[TARGET])
    if not np.isfinite(pipe.named_steps["model"].coef_).all():
        raise RuntimeError("Logistic regression produced non-finite coefficients")
    return pipe


def predict(pipe: Pipeline, df: pd.DataFrame) -> np.ndarray:
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        prob = pipe.predict_proba(df[list(FEATURES)])[:, 1]
    if not np.isfinite(prob).all():
        raise RuntimeError("Non-finite predicted probabilities")
    return prob


def coefficients(pipe: Pipeline) -> pd.DataFrame:
    names = [n.split("__", 1)[1] for n in pipe.named_steps["preprocess"].get_feature_names_out()]
    coef = pipe.named_steps["model"].coef_[0]
    out = pd.DataFrame({
        "feature": names,
        "transform": ["log1p, standardized" if n in LOG_FEATURES else "standardized" for n in names],
        "coefficient": coef.round(4),
        "odds_ratio_per_1sd": np.exp(coef).round(3),
        "description": [FEATURES[n] for n in names],
    })
    return out.reindex(out["coefficient"].abs().sort_values(ascending=False).index).reset_index(drop=True)


# --- Evaluation --------------------------------------------------------------

def rank_order(df: pd.DataFrame, score_col: str) -> pd.DataFrame:
    """Highest score first; ties broken by customer_id ascending (deterministic)."""
    return df.sort_values([score_col, "customer_id"], ascending=[False, True], kind="mergesort")


def select_top(df: pd.DataFrame, score_col: str, share: float) -> pd.DataFrame:
    n = math.ceil(share * len(df))
    return rank_order(df, score_col).head(n)


def assign_deciles(df: pd.DataFrame, score_col: str) -> pd.Series:
    """Decile 1 = highest risk; equal-sized groups using the deterministic rank."""
    ranked = rank_order(df, score_col)
    deciles = pd.Series(np.arange(len(ranked)) * 10 // len(ranked) + 1, index=ranked.index)
    return deciles.reindex(df.index)


def classification_metrics(y: np.ndarray, prob: np.ndarray, baseline_score: np.ndarray, threshold: float) -> pd.DataFrame:
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    rows = [
        ("roc_auc", roc_auc_score(y, prob), roc_auc_score(y, baseline_score)),
        ("average_precision", average_precision_score(y, prob), average_precision_score(y, baseline_score)),
        (f"precision_at_{threshold}", precision_score(y, pred, zero_division=0), np.nan),
        (f"recall_at_{threshold}", recall_score(y, pred, zero_division=0), np.nan),
        (f"f1_at_{threshold}", f1_score(y, pred, zero_division=0), np.nan),
        ("predicted_positive_at_threshold", pred.sum(), np.nan),
        ("true_negative", tn, np.nan), ("false_positive", fp, np.nan),
        ("false_negative", fn, np.nan), ("true_positive", tp, np.nan),
    ]
    return pd.DataFrame(rows, columns=["metric", "model", "baseline_recency_rule"]).round(4)


def decile_summary(df: pd.DataFrame) -> pd.DataFrame:
    overall = df[TARGET].mean()
    g = df.groupby("risk_decile")
    out = pd.DataFrame({
        "customers": g.size(),
        "min_predicted_probability": g["probability"].min().round(4),
        "mean_predicted_probability": g["probability"].mean().round(4),
        "observed_inactive": g[TARGET].sum(),
        "observed_inactivity_rate": g[TARGET].mean().round(4),
    })
    out["lift_vs_overall"] = (out["observed_inactivity_rate"] / overall).round(2)
    out["cumulative_share_of_inactive"] = (out["observed_inactive"].cumsum() / df[TARGET].sum()).round(4)
    return out.reset_index()


def baseline_comparison(df: pd.DataFrame, share: float) -> pd.DataFrame:
    overall = df[TARGET].mean()
    total_inactive = int(df[TARGET].sum())
    rows = []
    for name, col in [("logistic_regression", "probability"), ("recency_rule", BASELINE_FEATURE)]:
        top = select_top(df, col, share)
        rate = top[TARGET].mean()
        rows.append({"approach": name, "ranking_score": col, "population": len(df),
                     "overall_inactivity_rate": round(overall, 4), "selected_customers": len(top),
                     "selected_inactivity_rate": round(rate, 4), "inactive_identified": int(top[TARGET].sum()),
                     "share_of_all_inactive_captured": round(top[TARGET].sum() / total_inactive, 4),
                     "lift_vs_overall": round(rate / overall, 3)})
    out = pd.DataFrame(rows)
    m, b = out.iloc[0], out.iloc[1]
    out = pd.concat([out, pd.DataFrame([{
        "approach": "difference_model_minus_rule", "ranking_score": "",
        "population": m["population"], "overall_inactivity_rate": m["overall_inactivity_rate"],
        "selected_customers": m["selected_customers"] - b["selected_customers"],
        "selected_inactivity_rate": round(m["selected_inactivity_rate"] - b["selected_inactivity_rate"], 4),
        "inactive_identified": m["inactive_identified"] - b["inactive_identified"],
        "share_of_all_inactive_captured": round(m["share_of_all_inactive_captured"] - b["share_of_all_inactive_captured"], 4),
        "lift_vs_overall": round(m["lift_vs_overall"] - b["lift_vs_overall"], 3)}])], ignore_index=True)
    return out


def population_summary(df: pd.DataFrame, dataset: str, registered: int) -> dict:
    row = {"dataset": dataset, "snapshot_date": df["snapshot_date"].iloc[0], "registered_customers": registered,
           "eligible_customers": len(df)}
    if TARGET in df and df[TARGET].notna().all():
        row.update({"inactive_next_6m": int(df[TARGET].sum()), "active_next_6m": int((df[TARGET] == 0).sum()),
                    "inactivity_rate": round(df[TARGET].mean(), 4)})
    for f in FEATURES:
        row[f"median_{f}"] = df[f].median()
    return row


# --- Charts ------------------------------------------------------------------

INK, INK_2, GRID = "#191919", "#666666", "#e5e5e5"
MODEL_COLOR, RULE_COLOR, REF_COLOR = "#257de0", "#f47230", "#9c9c9c"


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def chart_curves(y, prob, baseline, metrics: pd.DataFrame, path: Path) -> None:
    m = metrics.set_index("metric")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.4), dpi=150)
    for score, color, label, key in [(prob, MODEL_COLOR, "Logistic regression", "model"),
                                     (baseline, RULE_COLOR, "Recency rule", "baseline_recency_rule")]:
        fpr, tpr, _ = roc_curve(y, score)
        a1.plot(fpr, tpr, color=color, linewidth=2, label=f"{label} (AUC {m.loc['roc_auc', key]:.3f})")
        prec, rec, _ = precision_recall_curve(y, score)
        a2.plot(rec, prec, color=color, linewidth=2, label=f"{label} (AP {m.loc['average_precision', key]:.3f})")
    a1.plot([0, 1], [0, 1], color=REF_COLOR, linewidth=1, linestyle="--", label="Random")
    a2.axhline(y.mean(), color=REF_COLOR, linewidth=1, linestyle="--", label=f"Base rate ({y.mean():.1%})")
    for ax, title, xl, yl in [(a1, "ROC curve", "False positive rate", "True positive rate"),
                              (a2, "Precision-recall curve", "Recall", "Precision")]:
        ax.set_title(title, loc="left", color=INK, fontsize=11)
        ax.set_xlabel(xl, color=INK_2, fontsize=9)
        ax.set_ylabel(yl, color=INK_2, fontsize=9)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.legend(frameon=False, fontsize=8.5, loc="lower right" if ax is a1 else "upper right")
        _style(ax)
    fig.suptitle("Test snapshot 2025-12-31: six-month loyalty inactivity", x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_baseline(comparison: pd.DataFrame, path: Path) -> None:
    c = comparison.iloc[:2]
    labels = ["Logistic regression", "Recency rule"]
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    bars = ax.bar(labels, 100 * c["selected_inactivity_rate"], color=[MODEL_COLOR, RULE_COLOR], width=0.5)
    overall = 100 * c["overall_inactivity_rate"].iloc[0]
    ax.axhline(overall, color=REF_COLOR, linestyle="--", linewidth=1.2)
    ax.text(1.32, overall, f"All eligible\ncustomers {overall:.1f}%", va="center", fontsize=8, color=INK_2)
    for bar, (_, r) in zip(bars, c.iterrows()):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.6,
                f"{100 * r.selected_inactivity_rate:.1f}%  (lift {r.lift_vs_overall:.2f}x)\n"
                f"{r.inactive_identified} of {r.selected_customers} became inactive",
                ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.set_ylabel("Observed inactivity rate in top 20% (%)", color=INK_2, fontsize=9)
    ax.set_ylim(0, 100 * c["selected_inactivity_rate"].max() * 1.35)
    ax.set_xlim(-0.6, 1.9)
    ax.set_title("Highest-risk 20%: model vs recency rule (test snapshot)", loc="left", color=INK, fontsize=11)
    _style(ax)
    ax.xaxis.grid(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_deciles(deciles: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.2), dpi=150)
    x = deciles["risk_decile"]
    ax.bar(x, 100 * deciles["observed_inactivity_rate"], color=MODEL_COLOR, width=0.7, label="Observed inactivity rate")
    ax.plot(x, 100 * deciles["mean_predicted_probability"], color=INK, marker="o", markersize=5, linewidth=1.5,
            label="Mean predicted probability")
    ax.set_xticks(x)
    ax.set_xlabel("Predicted risk decile (1 = highest risk)", color=INK_2, fontsize=9)
    ax.set_ylabel("%", color=INK_2, fontsize=9)
    ax.set_title("Observed vs predicted inactivity by risk decile (test snapshot)", loc="left", color=INK, fontsize=11)
    ax.legend(frameon=False, fontsize=8.5)
    _style(ax)
    ax.xaxis.grid(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# --- Pipeline ----------------------------------------------------------------

def run(conn: sqlite3.Connection, config: dict, out_dir: Path) -> dict:
    obs, mcfg = config["observation_design"], config["model"]
    train_s, test_s, latest_s = obs["train_snapshot_date"], obs["test_snapshot_date"], obs["descriptive_snapshot_date"]
    timings = {}

    t = time.perf_counter()
    label_counts = {s: build_labels(conn, s, config) for s in (train_s, test_s)}
    label_checks = validate_labels(conn, [train_s, test_s], config)
    train, test = load_labeled(conn, train_s), load_labeled(conn, test_s)
    latest = load_eligible_unlabeled(conn, latest_s)
    timings["labels"] = time.perf_counter() - t

    t = time.perf_counter()
    pipe = train_model(train, config)
    n_iter = int(pipe.named_steps["model"].n_iter_[0])
    for df in (train, test, latest):
        df["probability"] = predict(pipe, df)
        df["risk_decile"] = assign_deciles(df, "probability")
    timings["train_and_score"] = time.perf_counter() - t

    # Evaluation on the test snapshot only.
    y = test[TARGET].to_numpy()
    metrics = classification_metrics(y, test["probability"].to_numpy(), test[BASELINE_FEATURE].to_numpy(),
                                      mcfg["positive_threshold"])
    top = select_top(test, "probability", mcfg["top_share"])
    metrics = pd.concat([metrics, pd.DataFrame([
        ("top_20pct_lift", top[TARGET].mean() / y.mean(), np.nan),
        ("train_roc_auc", roc_auc_score(train[TARGET], train["probability"]), np.nan),
        ("solver_iterations", n_iter, np.nan),
    ], columns=metrics.columns)], ignore_index=True).round(4)
    deciles = decile_summary(test)
    comparison = baseline_comparison(test, mcfg["top_share"])
    coefs = coefficients(pipe)

    registered = lambda s: conn.execute("SELECT COUNT(*) FROM customer_360 WHERE snapshot_date = ?", (s,)).fetchone()[0]  # noqa: E731
    populations = pd.DataFrame([population_summary(train, "train", registered(train_s)),
                                population_summary(test, "test", registered(test_s)),
                                population_summary(latest, "latest", registered(latest_s))])

    segments = pd.read_sql_query("SELECT customer_id, lifecycle_segment FROM customer_segments WHERE snapshot_date = ?",
                                 conn, params=(latest_s,))
    latest = latest.merge(segments, on="customer_id", how="left", validate="one_to_one")
    bands = pd.cut(latest["probability"], [0, 0.05, 0.10, 0.25, 0.50, 1.0], include_lowest=True,
                   labels=["<5%", "5-10%", "10-25%", "25-50%", ">=50%"])
    latest_risk = pd.concat([
        latest.groupby(bands, observed=False)["probability"].agg(customers="size", mean_probability="mean",
                                                                 expected_inactive="sum")
              .reset_index().rename(columns={"probability": "group"}).assign(grouping="risk_band"),
        latest.groupby("lifecycle_segment")["probability"].agg(customers="size", mean_probability="mean",
                                                               expected_inactive="sum")
              .reset_index().rename(columns={"lifecycle_segment": "group"}).assign(grouping="lifecycle_segment"),
    ])[["grouping", "group", "customers", "mean_probability", "expected_inactive"]].round(3)

    # Customer-level scores -> SQLite.
    scored = pd.concat([train.assign(dataset="train"), test.assign(dataset="test"),
                        latest.assign(dataset="latest", **{TARGET: np.nan})])
    with conn:
        conn.execute("DELETE FROM model_scores WHERE snapshot_date IN (?, ?, ?)", (train_s, test_s, latest_s))
        conn.executemany("INSERT INTO model_scores VALUES (?, ?, ?, ?, ?, ?, ?)", [
            (int(r.customer_id), r.snapshot_date, r.dataset, float(r.probability), int(r.risk_decile),
             None if pd.isna(r.days_since_last_loyalty_activity) else int(r.days_since_last_loyalty_activity),
             None if pd.isna(r.inactive_next_6m) else int(r.inactive_next_6m))
            for r in scored.itertuples(index=False)])

    out_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out_dir / "evaluation_metrics.csv", index=False)
    deciles.to_csv(out_dir / "risk_deciles.csv", index=False)
    comparison.to_csv(out_dir / "baseline_comparison.csv", index=False)
    coefs.to_csv(out_dir / "model_coefficients.csv", index=False)
    populations.to_csv(out_dir / "population_summary.csv", index=False)
    latest_risk.to_csv(out_dir / "latest_snapshot_risk_summary.csv", index=False)
    label_checks.to_csv(out_dir / "label_validation.csv", index=False)

    t = time.perf_counter()
    chart_curves(y, test["probability"].to_numpy(), test[BASELINE_FEATURE].to_numpy(), metrics,
                 out_dir / "roc_pr_curves.png")
    chart_baseline(comparison, out_dir / "model_vs_rule.png")
    chart_deciles(deciles, out_dir / "risk_deciles.png")
    timings["charts"] = time.perf_counter() - t

    return {"label_counts": label_counts, "label_checks": label_checks, "metrics": metrics, "deciles": deciles,
            "comparison": comparison, "coefficients": coefs, "populations": populations,
            "latest_risk": latest_risk, "pipeline": pipe, "train": train, "test": test, "timings": timings}


def main() -> int:
    config = load_config()
    out_dir = project_path(config["paths"]["model_output_dir"])
    started = time.perf_counter()
    with sqlite3.connect(project_path(config["paths"]["database"])) as conn:
        r = run(conn, config, out_dir)
    total = time.perf_counter() - started
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        for key in ["populations", "metrics", "deciles", "comparison", "coefficients", "latest_risk", "label_checks"]:
            print(f"\n== {key} ==\n" + r[key].to_string(index=False))
    print("\nTimings: " + ", ".join(f"{k} {v:.2f}s" for k, v in r["timings"].items()) + f", total {total:.2f}s")
    print(f"Outputs written to {out_dir}")
    return 0 if (r["label_checks"]["status"] == "PASS").all() else 1


if __name__ == "__main__":
    sys.exit(main())
