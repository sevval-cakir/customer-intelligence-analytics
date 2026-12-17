# Methodology and Detailed Results

Detailed design decisions and results behind the [project README](../README.md). **All data is synthetic**; figures illustrate the methods and do not describe real customers or business outcomes. Every number here comes from the saved files in `outputs/`, produced by `python run.py`.

## Contents

- [Business scenario](#business-scenario)
- [Synthetic data generation](#how-the-synthetic-data-is-generated)
- [Observation design](#observation-design)
- [Customer 360](#customer-360)
- [Customer segmentation](#customer-segmentation)
- [Predictive modeling](#predictive-modeling-six-month-loyalty-inactivity)
- [Loyalty measurement framework](#loyalty-program-measurement-framework)

## Business scenario

The loyalty program launched on **2023-07-01**. The data extract covers the 36 months from **2023-07-01 to 2026-06-30** for 6,000 enrolled members.

| Table | Grain | Key columns |
|---|---|---|
| `customers` | One row per loyalty member | `customer_id`, `registration_date`, `region`, `acquisition_channel`, `membership_tier` |
| `transactions` | One row per purchase (store or online) | `transaction_id`, `customer_id`, `transaction_date`, `transaction_amount`, `product_category`, `sales_channel` |
| `loyalty_events` | One row per points movement | `event_id`, `customer_id`, `event_date`, `event_type`, `points_earned`, `points_redeemed`, `transaction_id` |

Loyalty event types: `enrollment`, `purchase_earn`, `redemption`, `birthday_bonus`, `campaign_bonus`. A purchase earns points only when the customer is identified at checkout (roughly 88% of transactions), so not every transaction has a loyalty event.

## How the synthetic data is generated

`src/generate_data.py` assigns each customer a hidden behavioral profile: frequent, steady, occasional, declining, or short-lived. The profile sets a baseline monthly purchase rate and a monthly chance of lapsing. Purchases are drawn month by month from a Poisson distribution with seasonality (holiday peak, January dip) and random month-to-month noise. Lapsed customers keep a small residual purchase rate, so some of them come back. Future inactivity is therefore related to past behavior but not perfectly predictable.

The profile is **not** exported. All downstream analysis has to infer behavior from activity, as an analyst would with real data.

## Observation design

Defined once in `config/settings.json` so every step uses the same dates:

| Role | Feature window ends | Outcome window |
|---|---|---|
| Training snapshot | 2025-06-30 | 2025-07-01 to 2025-12-31 |
| Test snapshot | 2025-12-31 | 2026-01-01 to 2026-06-30 |

The training labels end exactly where the test features end, so the test period is never seen during training.

`membership_tier` is a snapshot taken on the extract date (2026-06-30), based on trailing 12-month spend. Because it reflects activity after both snapshot dates, it must not be used as a model feature.

## Customer 360

`sql/customer_360.sql` builds one row per customer per snapshot date, with 23 features covering tenure, purchase recency, frequency and spending, channel mix, loyalty activity, points, and the change between the last 90 days and the 90 days before. It is built for the training (2025-06-30), test (2025-12-31) and latest descriptive (2026-06-30) snapshots into the `customer_360` table. Definitions are in [docs/customer_360_data_dictionary.md](customer_360_data_dictionary.md).

Two design choices matter most:

- **Pre-aggregation before joining.** Transactions and loyalty events are each reduced to one row per customer before being joined to the customer list. Joining the raw tables directly would pair every purchase with every loyalty event and multiply spending and points. Reconciliation checks confirm that feature totals equal the source totals for every snapshot.
- **Point-in-time features.** Each snapshot reads only activity dated on or before the snapshot date and includes only customers registered by then. A model trained on such features sees exactly what would have been known at the time. Without this, future behavior leaks into the features and evaluation results look better than they would in practice. `membership_tier` is excluded for the same reason.

The build replaces a snapshot's rows inside a single transaction, and the composite primary key enforces the grain, so reruns never create duplicates.

## Customer segmentation

Two complementary views of the same customers, built by `python -m src.segmentation`. Results below come from the synthetic data and illustrate the method. They do not describe real customer behavior.

**Business purpose.** Lifecycle segments give a stable, explainable status that the business can act on and track over time, for example to target win-back campaigns. Behavioral clusters are data-driven and show which groups of customers behave alike, without fixed thresholds.

### Rule-based lifecycle segments

`sql/lifecycle_segmentation.sql` uses one CASE expression, with thresholds in `config/settings.json`. The rules are applied in this order, and the first match wins:

| # | Segment | Rule |
|---|---|---|
| 1 | New Members | Tenure of 90 days or less (too little history for the other rules) |
| 2 | Inactive | No purchase and no qualifying loyalty activity in the last 180 days, including customers who were never active |
| 3 | Declining Engagement | No qualifying loyalty activity in the last 90 days, **or** a loyalty change score of -0.5 or below from at least 3 events in the previous 90 days |
| 4 | Highly Engaged | 8 or more purchases in the last 90 days (about the top quartile of recently active customers) **and** loyalty activity within the last 30 days |
| 5 | Regular Active | Everyone else |

Inactivity is tested before any change-score rule. A long-inactive customer has a change score of 0 (nothing in either period), so this order stops them from being read as stable. Segments are assigned for all three snapshots, and every customer gets exactly one.

![Lifecycle segment distribution](../outputs/segmentation/segment_distribution.png)

### K-Means behavioral clusters (2026-06-30 snapshot)

**Features.** The model uses one feature per behavioral dimension. Several candidate features were near-duplicates of each other (Spearman correlation ≥ 0.9, for example spending versus purchase count, or loyalty recency versus purchase recency), so only one was kept for each.

| Dimension | Feature |
|---|---|
| Recency | log(1 + days since last purchase) |
| Frequency | log(1 + purchases in 180 days) |
| Monetary | log(average basket in 180 days) |
| Loyalty engagement | log(1 + redemptions in 180 days) |
| Behavioral change | purchase change score (-1 to 1) |

**Missing values.**
- The 143 customers with no purchase history are **not clustered**. They have no recency, frequency or basket to describe, and any value filled in would place them artificially among recent or lapsed buyers. They are labeled "No Purchase History".
- When a customer made no purchase in the last 180 days, their basket size is set to the median. That keeps the basket feature neutral, because the inactivity already shows in recency and frequency.

**Preprocessing.**
- **Log transforms** reduce the strong right skew in counts and days.
- **StandardScaler** puts every feature on the same scale. K-Means measures Euclidean distance, so without scaling, days since last purchase (0 to 1,000) would outweigh the change score (-1 to 1).

**Why K-Means.** It is simple, fast and reproducible (`random_state=42`, `n_init=20`). Each cluster is described by a centroid that can be explained directly in business terms.

**Choosing K.** K from 2 to 6 was evaluated on inertia, silhouette and cluster sizes:

| K | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|
| Silhouette | 0.340 | 0.362 | 0.386 | 0.390 | 0.377 |
| Smallest cluster | 46.8% | 26.7% | 21.7% | 14.6% | 11.6% |

K=4 was selected:
- Its silhouette is within 0.004 of the best (K=5), so the separation is about as good.
- Its clusters are more balanced.
- Each of its clusters calls for a different business action.

K=5 only splits the "growing" group by basket size ($31 versus $81).

![K selection](../outputs/segmentation/kmeans_selection.png)

![Cluster profiles](../outputs/segmentation/cluster_profiles.png)

### How the two approaches compare

- **They agree at the extremes.** 92% of Highly Engaged customers are Loyal Frequent Redeemers, 95% of Inactive customers are Lapsed Customers, and 83% of Declining Engagement customers are Cooling Occasional Shoppers.
- **Clustering splits the broad Regular Active segment.** Its customers divide into Loyal Frequent Redeemers (43%), Growing Occasional Shoppers (37%) and Cooling Occasional Shoppers (19%). That is the main extra insight from clustering.
- **Rules are better for operational status.** They are stable, explainable, comparable across snapshots, and cover new and never-active customers explicitly.
- **Clusters are better for discovery.** They are refit on each snapshot, so cluster IDs must never be compared across separately fitted models.

Lifecycle movement between snapshots is in `outputs/segmentation/lifecycle_transitions_*.csv`, with newly registered customers kept in a separate row.

### K-Means limitations

- It assumes roughly spherical clusters of similar spread.
- It is sensitive to the choice of features, their scaling and outliers.
- It assigns every point to a cluster, even points between groups.
- Its results describe one snapshot and need re-interpreting after each refit.
- Cluster names are assigned by a person after inspecting the profiles.

## Predictive modeling: six-month loyalty inactivity

Built by `python -m src.predictive_model`. **All figures come from synthetic data.** They show the method working; they are not real company outcomes.

**Business problem.** Which currently active loyalty members are most likely to stop engaging with the program in the next six months? And does a model rank them better than a simple "longest since last activity" rule?

**Target** (`sql/inactivity_labels.sql`):
- **Eligible:** members registered by the snapshot date with at least one qualifying loyalty event (`purchase_earn` or `redemption`) in the previous 90 days.
- **Label:** `1` if they have **no** qualifying event in the following six months, otherwise `0`. Enrollment and bonus events are excluded.

This is loyalty inactivity, which is different from purchase inactivity and from the rule-based Inactive lifecycle segment. Labels are only created when the full six-month outcome window lies inside the observed data.

**Historical evaluation design.** The model is trained on one snapshot and tested on a later one, never on a random row-level split:

| Role | Feature snapshot | Outcome window | Eligible | Became inactive |
|---|---|---|---|---|
| Train | 2025-06-30 | 2025-07-01 to 2025-12-31 | 3,034 | 246 (8.1%) |
| Test | 2025-12-31 | 2026-01-01 to 2026-06-30 | 3,576 | 415 (11.6%) |
| Illustrative scoring | 2026-06-30 | not yet observable | 3,702 | none |

The same customer can appear in both historical snapshots. This evaluates a recurring customer base over time, not completely unseen customers.

**Features** (six, all from the Customer 360 snapshot):

| Feature | Behavior it represents |
|---|---|
| `days_since_last_loyalty_activity` | Loyalty recency |
| `transaction_count_90d` | Recent purchase frequency |
| `redemption_count_180d` | Rewards redemption |
| `average_transaction_value_180d` | Monetary value per purchase |
| `loyalty_activity_change` | Recent trend in loyalty activity |
| `customer_tenure_days` | Membership tenure |

Near-duplicate features (Spearman |ρ| ≥ 0.86 on the training snapshot) were dropped. Examples are purchase recency against loyalty recency, and the 90-day against the 180-day counts. The model never uses membership tier, segment or cluster assignments, identifiers, or future activity.

**Model.**
- A scikit-learn `Pipeline` with these steps:
  1. Median imputation (a safeguard; the eligible population has no missing values).
  2. `log1p` on the skewed features.
  3. `StandardScaler`.
  4. `LogisticRegression(C=1.0, L2, lbfgs, max_iter=1000)`.
- The settings are fixed in advance, with no hyperparameter search.
- The solver converged in 11 iterations.

Logistic regression was chosen because it:
- gives directly interpretable coefficients;
- produces probabilities that can be turned into risk tiers;
- trains quickly;
- is a strong, honest benchmark for tabular behavior data.

**How data leakage is prevented.**
- Features come only from point-in-time snapshots.
- Training labels end exactly where the test snapshot begins.
- The imputer, scaler and model are fitted on training rows only, and a test confirms this.
- The 0.5 threshold and the top-20% selection were fixed before evaluation. Test outcomes were not used for feature choice, tuning or thresholds.

### Results on the test snapshot (2025-12-31)

| Metric | Logistic regression | Recency rule |
|---|---|---|
| ROC-AUC | 0.824 | 0.703 |
| Average precision | 0.421 | 0.236 |
| Top-20% selection (716 customers): inactivity rate | 35.9% | 25.7% |
| Top-20% selection: inactive customers identified | 257 of 415 | 184 of 415 |
| Lift vs the 11.6% base rate | 3.09x | 2.21x |

At the predefined 0.5 threshold the model flags only 50 customers: precision 0.64, recall 0.08, F1 0.14. With an 11.6% base rate, few customers reach a 50% probability, so ranking by risk (deciles or top 20%) is the more useful way to use the model. The highest-risk decile had a 46.1% inactivity rate, and the top two deciles captured 62% of all customers who became inactive.

The base rate rose from 8.1% in training to 11.6% in the test period. The model's probabilities therefore underestimate the observed rate in the highest-risk deciles, although its ranking stays strong.

**How to read these results.** The model is evaluated mainly as a **risk-ranking** tool: who to prioritize, measured with ROC-AUC, average precision, deciles and top-20% lift. It is not evaluated as a source of exact probabilities. Its predicted probabilities may need recalibration before being quoted as expected inactivity rates. The training ROC-AUC (0.822) is similar to the test ROC-AUC (0.824). That is reassuring, but it does not conclusively rule out overfitting, especially with one test period and customers who appear in both snapshots.

![ROC and PR curves](../outputs/model/roc_pr_curves.png)

![Model vs rule](../outputs/model/model_vs_rule.png)

![Risk deciles](../outputs/model/risk_deciles.png)

**Interpretation.** The table shows standardized coefficients, as the change in the odds of inactivity for a one standard deviation increase in each feature. They describe associations, not causes.

| Feature | Odds ratio per 1 SD | Direction |
|---|---|---|
| Recent purchase frequency | 0.34 | Strongest signal; more purchases means lower risk |
| Loyalty recency | 1.50 | Longer since activity means higher risk |
| Tenure | 1.36 | Longer tenure means somewhat higher risk |
| Loyalty activity change | 1.34 | See below |
| Basket value | 0.85 | Weaker effect |
| Redemptions | 0.86 | Weaker effect |

The positive coefficient on the change score holds *after accounting for frequency*. It most likely reflects customers who have only just become active from a low base, rather than a sign that "growth causes churn".

**Business interpretation.** On this synthetic data, the model would focus a retention list of the same size on 73 more customers who later became inactive than the recency rule would (257 against 184). That is **predictive lift** only. It does not show that contacting those customers would change their behavior; measuring incremental impact would need a controlled experiment, for example a holdout group.

### Limitations

- The data is synthetic, with behavior patterns designed by the simulator. Real customers are noisier, and real performance would likely differ.
- The model was evaluated on one train/test pair. A single period shift (the base rate rising from 8.1% to 11.6%) already affects calibration, so the model would need monitoring and periodic recalibration.
- Customers recur across snapshots, so the evaluation is temporal but not on independent customers.
- The 0.5 threshold is a fixed convention and is not optimal for imbalanced classes.
- Similar training and test ROC-AUC values do not conclusively rule out overfitting.
- Predictive lift is not causal campaign lift. Only a controlled experiment can measure the effect of an intervention.
- The 2026-06-30 scores are illustrative. They use the model trained on the 2025-06-30 snapshot.

## Loyalty program measurement framework

Built by `python -m src.metrics`. One governed monthly table (`loyalty_monthly_metrics` in SQLite, exported to `outputs/loyalty/monthly_kpis.csv`) holds the ten core KPIs for every month from July 2023 to June 2026. **All figures are synthetic** and illustrate the framework; they are not business results.

### Core KPI definitions

The full definitions are in `config/metrics.json`. Each entry lists the business definition, source tables, calculation, numerator, denominator, grain, dimensions and known limitations.

| KPI | Definition (monthly) |
|---|---|
| Total Registered Members | Members registered on or before the month end |
| New Members | Members registered during the month |
| Active Members | Unique members with at least one qualifying event (`purchase_earn` or `redemption`) in the month |
| Active Member Rate | Active members divided by registered members at month end |
| Loyalty Activity Count | Number of qualifying events in the month |
| Redemption Participation Rate | Active members who redeemed, divided by active members |
| Total Points Earned | All points credited, **including** enrollment, birthday and campaign bonuses (the existing points rule) |
| Total Points Redeemed | Points redeemed in the month |
| Member Retention Rate | Members active last month and this month, divided by members active last month (unavailable for July 2023) |
| Retail Revenue | Sum of transaction amounts in the month |

Bonus and enrollment events never count as activity. Retail purchases that were not linked to the loyalty card are revenue, but not loyalty activity. Every rate returns NULL rather than 0 when its denominator is zero.

Monthly retention is a different measure from the six-month inactivity model target and from the lifecycle segments. The program has no points expiration, so no expiration metrics are reported.

### Key findings (synthetic data)

- **Membership:** registered members grew from 588 to 6,000. Monthly active members grew from 438 to 2,444 (June 2026).
- **Active member rate:** it fell from 74.5% at launch to 40.7% in June 2026. This is largely structural: there are no cancellations, so lapsed members stay in the denominator. It should be read alongside retention and cohort activity, not on its own.
- **Retention:** month-to-month retention was fairly stable (median 67.8% since 2024; 65.5% in June 2026). It rose each December (peak 75.5% in December 2024) and was lowest each January (60.3% in January 2026).
- **Redemption participation:** it was near zero at launch, because points are redeemed in 500-point blocks. It then settled between 17% and 28% from 2024, and was 25.5% in June 2026.
- **Revenue:** revenue peaks every November and December ($495k in December 2025) and dips in January.
- **Points:** June 2026 points earned (682k) is inflated by the quarterly campaign bonus (296k points on June 15). Points earned is not a pure engagement measure.
- **Cohorts:** cohort activity looks similar across registration years. By registration quarter, 70–77% of members are active in their registration month, 52–66% a month later, and 38–42% after 24 months for the cohorts observed that long (`outputs/loyalty/cohort_activity_summary.csv`). The values are point-in-month activity, not continuous retention, and months after June 2026 are never shown as zero.

![Monthly KPIs](../outputs/loyalty/kpi_trends.png)

![Cohort activity](../outputs/loyalty/cohort_activity.png)

### Semantic layer architecture

```
config/metrics.json      approved definitions (what each KPI means)
        |
sql/loyalty_metrics.sql  the single governed calculation (how it is computed)
        |
src/metrics.py           runs the SQL, validates it, stores loyalty_monthly_metrics
        |                get_metric(metric_id, month) -> definition + value + numerator/denominator
        v
reports / dashboard (app.py) / future AI assistant   (read governed values; never re-implement KPIs)
```

There are 21 automated checks:
- **Reconciliation:** revenue, transactions, points and qualifying events reconcile to the source tables.
- **Independent recount:** monthly active members are recalculated independently in pandas and match.
- **Bounds:** active members never exceed registered members, every rate lies between 0 and 1, and first-month retention is NULL.
- **Registry consistency:** every registry entry maps to a column of the SQL output, and every output column is documented.

Tests also confirm that each ratio in the output equals its documented numerator divided by its documented denominator. The definitions and the calculation cannot silently drift apart.

### AI readiness (conceptual; not implemented)

No AI component exists in this project. The governed layer is designed so a future AI analytics assistant could answer questions from approved logic rather than generating its own SQL.

Suppose a business user asks: *"What was our active member rate last month?"* The assistant would:

1. Match the question to `active_member_rate` in `config/metrics.json`.
2. Call the governed lookup, for example `get_metric(conn, registry, "active_member_rate", "2026-06-01")`, instead of writing new SQL.
3. Answer with the validated value and its approved context: **40.7% (2,444 active of 6,000 registered members)**, plus the definition ("qualifying loyalty activity; bonuses excluded") and the known limitation that the denominator includes long-lapsed members.

Because every consumer reads the same definition and the same validated table, two people (or a person and an AI tool) asking the same question get the same number. Ad-hoc queries that, for example, count bonus events as activity or divide by the wrong population cannot produce a conflicting answer.

### Limitations

- All data is synthetic, so the trends reflect the simulation design (seasonality, launch wave, campaign dates), not real customers.
- Only the `month` dimension is implemented. Region and channel cuts would need the SQL extended and the registry updated.
- There are no member cancellations, returns or points expiration in the source data. Metrics that depend on them are deliberately not reported.
- The governed table is rebuilt in full on each run. This is a lightweight portfolio pattern, not a production metric store.
