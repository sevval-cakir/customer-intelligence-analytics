"""Customer segmentation: rule-based lifecycle segments and K-Means behavioral clusters.

1. Lifecycle segments (sql/lifecycle_segmentation.sql) for every Customer 360
   snapshot -> SQLite table customer_segments.
2. K-Means on the latest descriptive snapshot -> SQLite table customer_clusters.
3. Segment analytics, comparisons, transition matrices and charts ->
   outputs/segmentation/.

Run:  python -m src.segmentation
"""
from __future__ import annotations

import sqlite3
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.metrics import silhouette_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from src.config import load_config, project_path, snapshot_dates  # noqa: E402

SEGMENT_ORDER = ["New Members", "Highly Engaged", "Regular Active", "Declining Engagement", "Inactive"]

# --- Rule-based lifecycle segments -------------------------------------------

def assign_lifecycle_segments(conn: sqlite3.Connection, snapshots: list[str], config: dict) -> dict[str, int]:
    """Rebuild lifecycle segments for each snapshot (delete + insert, so reruns are safe)."""
    paths = config["paths"]
    conn.executescript(project_path(paths["segmentation_tables_sql"]).read_text(encoding="utf-8"))
    sql = project_path(paths["lifecycle_segmentation_sql"]).read_text(encoding="utf-8").rstrip().rstrip(";")
    rules = {k: v for k, v in config["segmentation"]["lifecycle"].items() if k != "note"}
    counts = {}
    for snapshot in snapshots:
        with conn:
            conn.execute("DELETE FROM customer_segments WHERE snapshot_date = ?", (snapshot,))
            conn.execute(f"INSERT INTO customer_segments (customer_id, snapshot_date, lifecycle_segment) {sql}",
                         {"snapshot_date": snapshot, **rules})
        counts[snapshot] = conn.execute("SELECT COUNT(*) FROM customer_segments WHERE snapshot_date = ?",
                                        (snapshot,)).fetchone()[0]
    return counts


# --- K-Means behavioral clustering -------------------------------------------

# One feature per behavioral dimension. Highly redundant alternatives were left
# out (Spearman correlation with the chosen feature >= 0.9 on the 2026-06-30
# snapshot): spending_180d and loyalty_activity_count_180d vs frequency, and
# days_since_last_loyalty_activity vs purchase recency.
CLUSTER_FEATURES = {
    "log_recency_days":        "Recency: log(1 + days_since_last_purchase)",
    "log_frequency_180d":      "Frequency: log(1 + transaction_count_180d)",
    "log_avg_basket_180d":     "Monetary: log(average_transaction_value_180d); median-imputed when no purchase in 180 days",
    "log_redemptions_180d":    "Loyalty engagement: log(1 + redemption_count_180d)",
    "purchase_activity_change": "Behavioral change: last 90 vs previous 90 days, already bounded to [-1, 1]",
}
NO_HISTORY_CLUSTER_ID = 0
NO_HISTORY_CLUSTER_NAME = "No Purchase History"


def build_cluster_features(c360: pd.DataFrame) -> pd.DataFrame:
    """Model inputs for customers WITH purchase history (indexed by customer_id).

    Customers who have never purchased are excluded: they have no recency,
    frequency or basket to describe, and any imputed value would place them
    artificially among recent or lapsed buyers. They are assigned to a separate
    'No Purchase History' group instead of a fitted cluster.
    """
    df = c360[c360["days_since_last_purchase"].notna()].set_index("customer_id")
    # No purchase in the last 180 days -> basket size is undefined. Use the
    # observed median so this feature stays neutral; inactivity is already
    # captured by recency and frequency.
    basket = df["average_transaction_value_180d"].fillna(df["average_transaction_value_180d"].median())
    return pd.DataFrame({
        "log_recency_days": np.log1p(df["days_since_last_purchase"]),
        "log_frequency_180d": np.log1p(df["transaction_count_180d"]),
        "log_avg_basket_180d": np.log(basket),
        "log_redemptions_180d": np.log1p(df["redemption_count_180d"]),
        "purchase_activity_change": df["purchase_activity_change"],
    })


def _fit_kmeans(X: np.ndarray, k: int, random_state: int, n_init: int) -> KMeans:
    # numpy 2.0 + Apple Accelerate emits spurious floating-point warnings inside
    # matmul on macOS; results are finite and correct (checked below).
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        model = KMeans(n_clusters=k, random_state=random_state, n_init=n_init).fit(X)
    if not np.isfinite(model.inertia_):
        raise RuntimeError(f"K-Means produced a non-finite inertia for k={k}")
    return model


def evaluate_k(X: np.ndarray, k_values: range, random_state: int, n_init: int) -> pd.DataFrame:
    rows = []
    for k in k_values:
        model = _fit_kmeans(X, k, random_state, n_init)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            silhouette = silhouette_score(X, model.labels_)
        sizes = np.sort(np.bincount(model.labels_))[::-1]
        rows.append({"k": k, "inertia": round(model.inertia_, 1), "silhouette": round(silhouette, 4),
                     "smallest_cluster_pct": round(100 * sizes[-1] / len(X), 1),
                     "cluster_sizes": " / ".join(map(str, sizes))})
    return pd.DataFrame(rows)


def fit_clusters(features: pd.DataFrame, k: int, random_state: int, n_init: int) -> pd.Series:
    """Fit the final model; relabel clusters 1..k by ascending median recency so IDs are stable."""
    X = StandardScaler().fit_transform(features)
    labels = _fit_kmeans(X, k, random_state, n_init).labels_
    order = (features.groupby(labels)["log_recency_days"].median().sort_values().index)
    relabel = {old: new for new, old in enumerate(order, start=1)}
    return pd.Series(labels, index=features.index).map(relabel).rename("cluster_id")


# --- Segment analytics -------------------------------------------------------

def segment_profile(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Business profile per group, from original (unscaled) Customer 360 features."""
    g = df.groupby(group_col, sort=False)
    out = pd.DataFrame({
        "customers": g.size(),
        "pct_customers": (100 * g.size() / len(df)).round(1),
        "median_days_since_last_purchase": g["days_since_last_purchase"].median(),
        "no_purchase_history": g["days_since_last_purchase"].apply(lambda s: int(s.isna().sum())),
        "median_days_since_last_loyalty_activity": g["days_since_last_loyalty_activity"].median(),
        "no_loyalty_activity_history": g["days_since_last_loyalty_activity"].apply(lambda s: int(s.isna().sum())),
        "purchased_180d": g["transaction_count_180d"].apply(lambda s: int((s > 0).sum())),
        "avg_transactions_180d": g["transaction_count_180d"].mean().round(2),
        "avg_spending_180d": g["spending_180d"].mean().round(2),
        "median_avg_basket_180d": g["average_transaction_value_180d"].median().round(2),
        "avg_loyalty_activity_180d": g["loyalty_activity_count_180d"].mean().round(2),
        "redemption_participation_pct": g["redemption_count_180d"].apply(lambda s: round(100 * (s > 0).mean(), 1)),
        "avg_purchase_activity_change": g["purchase_activity_change"].mean().round(3),
        "median_tenure_days": g["customer_tenure_days"].median(),
    })
    return out.reset_index()


def transition_matrix(seg: pd.DataFrame, from_snapshot: str, to_snapshot: str) -> pd.DataFrame:
    """Lifecycle movement between two snapshots. Customers registered after the
    first snapshot appear in a separate 'Newly registered' row."""
    a = seg[seg["snapshot_date"] == from_snapshot].set_index("customer_id")["lifecycle_segment"]
    b = seg[seg["snapshot_date"] == to_snapshot].set_index("customer_id")["lifecycle_segment"]
    origin = a.reindex(b.index).fillna("Newly registered")
    m = pd.crosstab(origin, b).reindex(index=SEGMENT_ORDER + ["Newly registered"], columns=SEGMENT_ORDER,
                                       fill_value=0)
    m.index.name, m.columns.name = f"from_{from_snapshot}", f"to_{to_snapshot}"
    return m


def validate_segmentation(conn: sqlite3.Connection, snapshots: list[str], cluster_snapshot: str) -> pd.DataFrame:
    checks = []
    for s in snapshots:
        population, assigned, distinct, missing = conn.execute("""
            SELECT (SELECT COUNT(*) FROM customer_360 WHERE snapshot_date = :s),
                   (SELECT COUNT(*) FROM customer_segments WHERE snapshot_date = :s),
                   (SELECT COUNT(DISTINCT customer_id) FROM customer_segments WHERE snapshot_date = :s),
                   (SELECT COUNT(*) FROM customer_360 x WHERE snapshot_date = :s AND NOT EXISTS (
                        SELECT 1 FROM customer_segments g
                        WHERE g.customer_id = x.customer_id AND g.snapshot_date = x.snapshot_date))
        """, {"s": s}).fetchone()
        checks += [(s, "segment_count_matches_population", abs(population - assigned)),
                   (s, "segment_no_duplicates", assigned - distinct),
                   (s, "segment_every_customer_assigned", missing)]
    population, assigned, distinct, invalid = conn.execute("""
        SELECT (SELECT COUNT(*) FROM customer_360 WHERE snapshot_date = :s),
               (SELECT COUNT(*) FROM customer_clusters WHERE snapshot_date = :s),
               (SELECT COUNT(DISTINCT customer_id) FROM customer_clusters WHERE snapshot_date = :s),
               (SELECT COUNT(*) FROM customer_clusters WHERE snapshot_date = :s
                 AND (cluster_id IS NULL OR cluster_name IS NULL OR cluster_name = ''))
    """, {"s": cluster_snapshot}).fetchone()
    checks += [(cluster_snapshot, "cluster_count_matches_population", abs(population - assigned)),
               (cluster_snapshot, "cluster_no_duplicates", assigned - distinct),
               (cluster_snapshot, "cluster_valid_assignment", invalid)]
    out = pd.DataFrame(checks, columns=["snapshot_date", "check", "violations"])
    out["status"] = np.where(out["violations"] == 0, "PASS", "FAIL")
    return out


# --- Charts (static PNGs for the README; colors from a validated palette) ----

INK, INK_2, GRID = "#191919", "#666666", "#e5e5e5"
SERIES = ["#257de0", "#f47230", "#00b894"]           # categorical slots 1-3, fixed order
DIVERGING = LinearSegmentedColormap.from_list("div", ["#84b9f3", "#efefef", "#f4908f"])


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def chart_segment_distribution(summary: pd.DataFrame, path: Path) -> None:
    pivot = summary.pivot(index="lifecycle_segment", columns="snapshot_date", values="pct_customers").reindex(SEGMENT_ORDER)
    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=150)
    width, x = 0.26, np.arange(len(pivot))
    for i, snap in enumerate(pivot.columns):
        ax.bar(x + (i - 1) * width, pivot[snap], width - 0.03, color=SERIES[i], label=snap)
    ax.set_xticks(x, pivot.index)
    ax.set_ylabel("% of customers", color=INK_2, fontsize=9)
    ax.set_title("Lifecycle segment distribution by snapshot", loc="left", color=INK, fontsize=12)
    ax.legend(frameon=False, fontsize=9, title="Snapshot", title_fontsize=9, loc="upper right")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_k_selection(evaluation: pd.DataFrame, selected_k: int, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), dpi=150)
    for ax, col, title in [(axes[0], "inertia", "Inertia (lower = tighter clusters)"),
                           (axes[1], "silhouette", "Silhouette score (higher = better separated)")]:
        ax.plot(evaluation["k"], evaluation[col], color=SERIES[0], linewidth=2, marker="o", markersize=6)
        sel = evaluation[evaluation["k"] == selected_k]
        ax.plot(sel["k"], sel[col], marker="o", markersize=11, markerfacecolor="none",
                markeredgecolor=INK, markeredgewidth=1.5, linestyle="none")
        ax.annotate(f"selected k={selected_k}", (selected_k, sel[col].iloc[0]), textcoords="offset points",
                    xytext=(0, -20), ha="center", fontsize=8, color=INK)
        ax.set_title(title, loc="left", color=INK, fontsize=10)
        ax.set_xlabel("Number of clusters (k)", color=INK_2, fontsize=9)
        ax.set_xticks(evaluation["k"])
        _style(ax)
    fig.suptitle("K-Means cluster count evaluation (2026-06-30 snapshot)", x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_cluster_profiles(profiles: pd.DataFrame, path: Path) -> None:
    cols = {"median_days_since_last_purchase": ("Median days\nsince purchase", "{:.0f}"),
            "avg_transactions_180d": ("Avg purchases\n(180d)", "{:.1f}"),
            "avg_spending_180d": ("Avg spending\n(180d)", "${:,.0f}"),
            "median_avg_basket_180d": ("Median basket\n(180d)", "${:.0f}"),
            "redemption_participation_pct": ("Redeemed\n(180d, %)", "{:.0f}%"),
            "avg_purchase_activity_change": ("Avg activity\nchange", "{:+.2f}")}
    p = profiles[profiles["cluster_id"] != NO_HISTORY_CLUSTER_ID].set_index("cluster_name")
    values = p[list(cols)].astype(float)
    # A basket median from very few buyers is not representative: show n/a.
    thin_basket = p["purchased_180d"] < 0.05 * p["customers"]
    values.loc[thin_basket, "median_avg_basket_180d"] = np.nan
    z = ((values - values.mean()) / values.std(ddof=0).replace(0, 1)).fillna(0)

    fig, ax = plt.subplots(figsize=(10, 0.75 * len(p) + 1.6), dpi=150)
    ax.imshow(z.to_numpy(), cmap=DIVERGING, vmin=-2, vmax=2, aspect="auto")
    for i in range(len(p)):
        for j, (col, (_, fmt)) in enumerate(cols.items()):
            v = values.iloc[i, j]
            ax.text(j, i, "n/a*" if pd.isna(v) else fmt.format(v), ha="center", va="center", fontsize=9, color=INK)
    ax.set_xticks(range(len(cols)), [label for label, _ in cols.values()], fontsize=8.5, color=INK_2)
    ax.set_yticks(range(len(p)), [f"{name}  (n={n:,})" for name, n in zip(p.index, p["customers"])],
                  fontsize=9, color=INK)
    ax.tick_params(which="both", length=0)
    ax.set_xticks(np.arange(-0.5, len(cols)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(p)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("K-Means cluster profiles (unscaled values; color = relative level across clusters)",
                 loc="left", color=INK, fontsize=11)
    if thin_basket.any():
        fig.text(0.01, 0.01, "* n/a: fewer than 5% of the cluster purchased in the last 180 days, "
                 "so a basket median is not representative. Customers with no purchase history "
                 "are excluded from clustering.", fontsize=7.5, color=INK_2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# --- Pipeline ----------------------------------------------------------------

def run(conn: sqlite3.Connection, config: dict, out_dir: Path) -> dict:
    snapshots = snapshot_dates(config)
    km_cfg = config["segmentation"]["kmeans"]
    cluster_snapshot = km_cfg["snapshot_date"]
    timings = {}

    t = time.perf_counter()
    segment_counts = assign_lifecycle_segments(conn, snapshots, config)
    timings["lifecycle_segments"] = time.perf_counter() - t

    c360 = pd.read_sql_query("SELECT * FROM customer_360", conn)
    seg = pd.read_sql_query("SELECT * FROM customer_segments", conn)
    data = c360.merge(seg, on=["customer_id", "snapshot_date"], how="left", validate="one_to_one")

    # K-Means on the descriptive snapshot.
    t = time.perf_counter()
    latest = data[data["snapshot_date"] == cluster_snapshot].copy()
    features = build_cluster_features(latest)
    X = StandardScaler().fit_transform(features)
    evaluation = evaluate_k(X, range(km_cfg["k_min"], km_cfg["k_max"] + 1), km_cfg["random_state"], km_cfg["n_init"])
    k = km_cfg["selected_k"]
    names = {int(i): n for i, n in km_cfg["cluster_names"].items()}
    if sorted(names) != list(range(1, k + 1)):
        raise ValueError("cluster_names in config must cover cluster IDs 1..selected_k")
    labels = fit_clusters(features, k, km_cfg["random_state"], km_cfg["n_init"])
    latest["cluster_id"] = latest["customer_id"].map(labels).fillna(NO_HISTORY_CLUSTER_ID).astype(int)
    latest["cluster_name"] = latest["cluster_id"].map({**names, NO_HISTORY_CLUSTER_ID: NO_HISTORY_CLUSTER_NAME})
    with conn:
        conn.execute("DELETE FROM customer_clusters WHERE snapshot_date = ?", (cluster_snapshot,))
        conn.executemany("INSERT INTO customer_clusters VALUES (?, ?, ?, ?)",
                         latest[["customer_id", "snapshot_date", "cluster_id", "cluster_name"]]
                         .itertuples(index=False, name=None))
    timings["kmeans"] = time.perf_counter() - t

    # Analytics.
    lifecycle_summary = pd.concat(
        [segment_profile(g, "lifecycle_segment").assign(snapshot_date=s) for s, g in data.groupby("snapshot_date")])
    lifecycle_summary["order"] = lifecycle_summary["lifecycle_segment"].map(SEGMENT_ORDER.index)
    lifecycle_summary = (lifecycle_summary.sort_values(["snapshot_date", "order"]).drop(columns="order")
                         [["snapshot_date"] + [c for c in lifecycle_summary.columns if c not in ("snapshot_date", "order")]])
    cluster_profiles = segment_profile(latest, "cluster_name").merge(
        latest[["cluster_name", "cluster_id"]].drop_duplicates(), on="cluster_name").sort_values("cluster_id")
    cluster_profiles = cluster_profiles[["cluster_id"] + [c for c in cluster_profiles.columns if c != "cluster_id"]]
    cluster_order = cluster_profiles["cluster_name"].tolist()
    crosstab = pd.crosstab(latest["lifecycle_segment"], latest["cluster_name"]).reindex(
        index=SEGMENT_ORDER, columns=cluster_order, fill_value=0)
    crosstab_pct = (100 * crosstab.div(crosstab.sum(axis=1), axis=0)).round(1)
    transitions = {(a, b): transition_matrix(seg, a, b) for a, b in zip(snapshots, snapshots[1:])}
    feature_summary = features.describe().T.round(3)
    feature_summary.insert(0, "definition", pd.Series(CLUSTER_FEATURES))
    checks = validate_segmentation(conn, snapshots, cluster_snapshot)

    # Outputs.
    out_dir.mkdir(parents=True, exist_ok=True)
    lifecycle_summary.to_csv(out_dir / "lifecycle_segment_summary.csv", index=False)
    evaluation.to_csv(out_dir / "kmeans_evaluation.csv", index=False)
    cluster_profiles.to_csv(out_dir / "cluster_profiles.csv", index=False)
    feature_summary.to_csv(out_dir / "kmeans_feature_summary.csv")
    crosstab.to_csv(out_dir / "lifecycle_vs_cluster_counts.csv")
    crosstab_pct.to_csv(out_dir / "lifecycle_vs_cluster_row_pct.csv")
    for (a, b), m in transitions.items():
        m.to_csv(out_dir / f"lifecycle_transitions_{a}_to_{b}.csv")
    checks.to_csv(out_dir / "validation_results.csv", index=False)

    t = time.perf_counter()
    chart_segment_distribution(lifecycle_summary, out_dir / "segment_distribution.png")
    chart_k_selection(evaluation, k, out_dir / "kmeans_selection.png")
    chart_cluster_profiles(cluster_profiles, out_dir / "cluster_profiles.png")
    timings["charts"] = time.perf_counter() - t

    return {"segment_counts": segment_counts, "evaluation": evaluation, "cluster_profiles": cluster_profiles,
            "lifecycle_summary": lifecycle_summary, "crosstab": crosstab, "crosstab_pct": crosstab_pct,
            "transitions": transitions, "checks": checks, "timings": timings,
            "n_clustered": len(features), "feature_summary": feature_summary}


def main() -> int:
    config = load_config()
    out_dir = project_path(config["paths"]["segmentation_output_dir"])
    started = time.perf_counter()
    with sqlite3.connect(project_path(config["paths"]["database"])) as conn:
        r = run(conn, config, out_dir)
    total = time.perf_counter() - started

    with pd.option_context("display.width", 220, "display.max_columns", 30):
        cols = ["snapshot_date", "lifecycle_segment", "customers", "pct_customers"]
        print("== lifecycle segments ==\n" + r["lifecycle_summary"][cols].to_string(index=False))
        print(f"\n== K-Means evaluation ({r['n_clustered']:,} customers with purchase history) ==\n"
              + r["evaluation"].to_string(index=False))
        print("\n== cluster profiles ==\n" + r["cluster_profiles"].to_string(index=False))
        print("\n== lifecycle vs cluster (row %) ==\n" + r["crosstab_pct"].to_string())
        for (a, b), m in r["transitions"].items():
            print(f"\n== transitions {a} -> {b} ==\n" + m.to_string())
        print("\n== validation ==\n" + r["checks"].to_string(index=False))
    print("\nTimings: " + ", ".join(f"{k} {v:.2f}s" for k, v in r["timings"].items()) + f", total {total:.2f}s")
    print(f"Outputs written to {out_dir}")
    return 0 if (r["checks"]["status"] == "PASS").all() else 1


if __name__ == "__main__":
    sys.exit(main())
