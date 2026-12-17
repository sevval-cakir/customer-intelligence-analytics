# Customer 360 Data Dictionary

**Table:** `customer_360` (SQLite) · **Grain:** one row per customer per snapshot date · **Key:** (`customer_id`, `snapshot_date`)
**Built by:** `sql/customer_360.sql` via `python -m src.build_customer_360`

## Conventions

| Term | Meaning |
|---|---|
| Snapshot date (S) | The "as of" date. Only activity dated on or before S is used. |
| Last N days | N days ending on S, inclusive: `date > S - N days AND date <= S`. |
| Previous 90 days | Days 91 to 180 before S: `date > S - 180 days AND date <= S - 90 days`. |
| Qualifying loyalty activity | `purchase_earn` and `redemption` events, which show that the customer did something. `enrollment`, `birthday_bonus` and `campaign_bonus` are issued by the program and are excluded. |
| Points accounting | Points totals include **all** earning events, bonuses included, because bonus points are real liability on the member's balance. |
| Population | Customers with `registration_date <= S`. Customers with no activity are kept. |

**Missing values:**
- Counts, spending and points are `0` when there is no activity.
- Recency is `NULL` when the customer has never had that activity. `0` means activity on the snapshot date itself.
- Averages and shares are `NULL` when there are no purchases in the window, because the value is undefined.

| Snapshot | Purpose |
|---|---|
| 2025-06-30 | Historical training snapshot |
| 2025-12-31 | Historical test snapshot |
| 2026-06-30 | Latest descriptive snapshot (no future outcome window available) |

## Customer attributes

| Feature | Business definition | Source | Calculation | Window | Missing values |
|---|---|---|---|---|---|
| `customer_id` | Loyalty member identifier | customers | As stored | n/a | Never missing |
| `snapshot_date` | Date the features are measured as of | parameter | `:snapshot_date` | n/a | Never missing |
| `registration_date` | Date the customer joined the program | customers | As stored | n/a | Never missing |
| `customer_tenure_days` | Days since enrollment | customers | `S - registration_date` | Up to S | Never missing; 0 if enrolled on S |
| `region` | Home region | customers | As stored | Static | Never missing |
| `acquisition_channel` | Channel through which the member enrolled | customers | As stored | Static | Never missing |

`membership_tier` is deliberately excluded. It was computed from spend through the final extract date (2026-06-30), so it would leak future behavior into earlier snapshots.

## Purchase behavior

| Feature | Business definition | Source | Calculation | Window | Missing values |
|---|---|---|---|---|---|
| `days_since_last_purchase` | Purchase recency | transactions | `S - MAX(transaction_date)` | All history up to S | `NULL` = never purchased |
| `transaction_count_30d` | Purchases in the last month | transactions | `COUNT(*)` | Last 30 days | 0 |
| `transaction_count_90d` | Purchases in the last quarter | transactions | `COUNT(*)` | Last 90 days | 0 |
| `transaction_count_180d` | Purchases in the last half-year | transactions | `COUNT(*)` | Last 180 days | 0 |
| `spending_90d` | Revenue from the customer | transactions | `SUM(transaction_amount)` | Last 90 days | 0 |
| `spending_180d` | Revenue from the customer | transactions | `SUM(transaction_amount)` | Last 180 days | 0 |
| `average_transaction_value_180d` | Typical basket size | transactions | `spending_180d / transaction_count_180d` | Last 180 days | `NULL` if no purchases in the window |
| `online_transaction_share_180d` | Share of purchases made online | transactions | `online purchases / transaction_count_180d` (0 to 1) | Last 180 days | `NULL` if no purchases in the window |

## Loyalty behavior

| Feature | Business definition | Source | Calculation | Window | Missing values |
|---|---|---|---|---|---|
| `days_since_last_loyalty_activity` | Recency of qualifying loyalty activity | loyalty_events | `S - MAX(event_date)`, qualifying events only | All history up to S | `NULL` = no qualifying activity ever |
| `loyalty_activity_count_30d` | Qualifying loyalty events | loyalty_events | `COUNT` of qualifying events | Last 30 days | 0 |
| `loyalty_activity_count_90d` | Qualifying loyalty events | loyalty_events | `COUNT` of qualifying events | Last 90 days | 0 |
| `loyalty_activity_count_180d` | Qualifying loyalty events | loyalty_events | `COUNT` of qualifying events | Last 180 days | 0 |
| `points_earned_180d` | Points credited | loyalty_events | `SUM(points_earned)` over **all** event types | Last 180 days | 0 |
| `points_redeemed_180d` | Points spent | loyalty_events | `SUM(points_redeemed)` | Last 180 days | 0 |
| `redemption_count_180d` | Number of redemptions | loyalty_events | `COUNT` of `redemption` events | Last 180 days | 0 |

A redemption made at checkout creates two qualifying events for one visit: a `purchase_earn` and a `redemption`. The loyalty activity counts are therefore event counts, not visit counts.

## Behavioral change

| Feature | Business definition | Source | Calculation | Window | Missing values |
|---|---|---|---|---|---|
| `transaction_count_previous_90d` | Purchases in the prior quarter | transactions | `COUNT(*)` | Previous 90 days | 0 |
| `loyalty_activity_count_previous_90d` | Qualifying loyalty events in the prior quarter | loyalty_events | `COUNT` of qualifying events | Previous 90 days | 0 |
| `purchase_activity_change` | Direction and strength of the change in purchase frequency | derived | `(recent - previous) / (recent + previous)`, where recent = last 90 days | Last 180 days | Never missing; `0` when both periods are 0 |
| `loyalty_activity_change` | Same, for qualifying loyalty activity | derived | Same formula | Last 180 days | Never missing; `0` when both periods are 0 |

The change score ranges from **-1** (activity stopped) through **0** (no change) to **+1** (new activity). It avoids dividing by zero and avoids the unbounded values a plain percentage change gives when the earlier period is small.

When both periods are zero the score is `0`, meaning no observable change. Use it alongside the count features so that customers who were inactive in both periods can still be identified.
