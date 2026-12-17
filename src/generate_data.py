"""Generate reproducible synthetic retail data.

Outputs three CSV files (customers, transactions, loyalty_events) for a
fictional retailer with physical stores, online sales, and a loyalty program.

How the simulation works
------------------------
Each customer is given a hidden behavioral profile (frequent, steady,
occasional, declining, short-lived). The profile sets a baseline monthly
purchase rate and a monthly probability of lapsing into inactivity. Purchases
are then drawn month by month from a Poisson distribution, with seasonality
and random month-to-month noise. Lapsed customers keep a small residual
purchase rate, so inactivity is never perfectly predictable.

The profile is deliberately NOT written to the output. Downstream analysis has to
infer behavior from activity, the same way an analyst would with real data.

Run:  python -m src.generate_data
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config, project_path

# --- Reference data ---------------------------------------------------------

REGIONS = {"North": 0.22, "South": 0.24, "East": 0.20, "West": 0.21, "Central": 0.13}

ACQUISITION_CHANNELS = {
    "In-Store Signup": 0.38,
    "Website": 0.20,
    "Mobile App": 0.17,
    "Referral": 0.10,
    "Social Media": 0.09,
    "Paid Search": 0.06,
}
ONLINE_LEANING_CHANNELS = {"Website", "Mobile App", "Social Media", "Paid Search"}

# category -> (popularity weight, typical basket-size multiplier)
PRODUCT_CATEGORIES = {
    "Apparel": (0.24, 1.00),
    "Footwear": (0.12, 1.30),
    "Home & Living": (0.14, 1.40),
    "Beauty": (0.14, 0.60),
    "Grocery": (0.18, 0.50),
    "Electronics": (0.08, 2.60),
    "Sports & Outdoors": (0.10, 1.15),
}

# Mild retail seasonality by calendar month (holiday peak, January dip).
SEASONALITY = {1: 0.85, 2: 0.90, 3: 0.98, 4: 1.00, 5: 1.02, 6: 1.00,
               7: 0.97, 8: 1.03, 9: 0.97, 10: 1.00, 11: 1.15, 12: 1.35}

# Quarterly loyalty campaigns (month, day).
CAMPAIGN_DATES = [(3, 15), (6, 15), (9, 15), (11, 20)]

LAPSED_RESIDUAL_RATE = 0.04  # monthly purchases for a lapsed customer


@dataclass(frozen=True)
class Profile:
    share: float
    monthly_rate: tuple[float, float]   # uniform range of baseline purchases/month
    lapse_hazard: tuple[float, float]   # uniform range of monthly lapse probability
    redeem_beta: tuple[float, float]    # beta(a, b) for redemption propensity
    basket_factor: float                # frequent shoppers buy smaller baskets


PROFILES = {
    "frequent":    Profile(0.15, (2.5, 5.0), (0.003, 0.010), (4, 3), 0.85),
    "steady":      Profile(0.22, (1.2, 2.5), (0.003, 0.010), (6, 2), 1.00),
    "occasional":  Profile(0.30, (0.3, 0.9), (0.010, 0.025), (2, 4), 1.10),
    "declining":   Profile(0.15, (1.2, 3.0), (0.005, 0.015), (3, 3), 1.00),
    "short_lived": Profile(0.18, (0.6, 1.8), (0.080, 0.200), (1, 5), 1.00),
}


# --- Customers --------------------------------------------------------------

def _registration_dates(rng: np.random.Generator, n: int, start: pd.Timestamp,
                        end: pd.Timestamp) -> pd.DatetimeIndex:
    """30% enroll in the 3-month launch wave; the rest enroll steadily afterwards."""
    launch_end = start + pd.DateOffset(months=3)
    in_launch = rng.random(n) < 0.30
    launch_days = (launch_end - start).days
    steady_days = (end - launch_end).days + 1
    offsets = np.where(
        in_launch,
        rng.integers(0, launch_days, n),
        launch_days + rng.integers(0, steady_days, n),
    )
    return pd.DatetimeIndex(start + pd.to_timedelta(offsets, unit="D"))


def generate_customer_base(rng: np.random.Generator, n: int, start: pd.Timestamp,
                           end: pd.Timestamp) -> pd.DataFrame:
    """Customer attributes plus hidden behavioral parameters (dropped before export)."""
    profile_names = list(PROFILES)
    profile_shares = np.array([PROFILES[p].share for p in profile_names])
    acq = rng.choice(list(ACQUISITION_CHANNELS), n, p=list(ACQUISITION_CHANNELS.values()))
    online_leaning = np.isin(acq, list(ONLINE_LEANING_CHANNELS))

    df = pd.DataFrame({
        "customer_id": np.arange(1, n + 1),
        "registration_date": _registration_dates(rng, n, start, end),
        "region": rng.choice(list(REGIONS), n, p=list(REGIONS.values())),
        "acquisition_channel": acq,
        # hidden parameters
        "profile": rng.choice(profile_names, n, p=profile_shares / profile_shares.sum()),
        "spend_level": rng.lognormal(np.log(45), 0.45, n),
        "online_propensity": np.where(online_leaning, rng.beta(4, 4, n), rng.beta(2, 6, n)),
        "scan_propensity": rng.beta(8, 2, n),        # chance a store purchase is linked to the card
        "birthday_on_file": rng.random(n) < 0.70,
        "birth_month": rng.integers(1, 13, n),
    })
    return df


# --- Transactions -----------------------------------------------------------

def _monthly_rates(rng: np.random.Generator, profile: Profile, profile_name: str,
                   n_months: int) -> np.ndarray:
    """Expected purchases for each active month of one customer's tenure."""
    base = rng.uniform(*profile.monthly_rate)
    rates = np.full(n_months, base)

    if profile_name == "declining" and n_months > 3:
        change = int(rng.uniform(0.2, 0.9) * n_months)
        decay = rng.uniform(0.08, 0.25)
        steps = np.arange(n_months) - change
        rates = np.where(steps > 0, base * np.exp(-decay * steps), base)

    # Lapse: once a customer lapses they only make rare stray purchases.
    hazard = rng.uniform(*profile.lapse_hazard)
    lapsed = np.cumsum(rng.random(n_months) < hazard) > 0
    rates = np.where(lapsed, LAPSED_RESIDUAL_RATE, rates)

    # Month-to-month noise (mean 1).
    return rates * rng.gamma(4.0, 0.25, n_months)


def generate_transactions(rng: np.random.Generator, customers: pd.DataFrame,
                          end: pd.Timestamp) -> pd.DataFrame:
    categories = list(PRODUCT_CATEGORIES)
    cat_weights = np.array([PRODUCT_CATEGORIES[c][0] for c in categories])
    cat_multipliers = np.array([PRODUCT_CATEGORIES[c][1] for c in categories])
    program_start = customers["registration_date"].min().to_period("M")

    frames = []
    for c in customers.itertuples(index=False):
        profile = PROFILES[c.profile]
        reg = c.registration_date
        months = pd.period_range(reg.to_period("M"), end.to_period("M"), freq="M")
        rates = _monthly_rates(rng, profile, c.profile, len(months))

        dates = []
        for month, rate in zip(months, rates):
            first_day = max(month.start_time.normalize(), reg)
            last_day = min(month.end_time.normalize(), end)
            span = (last_day - first_day).days + 1
            month_rate = rate * SEASONALITY[month.month] * span / month.days_in_month
            k = rng.poisson(month_rate)
            if k:
                dates.append(first_day + pd.to_timedelta(rng.integers(0, span, k), unit="D"))

        # Many customers enroll at the point of a first purchase.
        p_first_purchase = 0.85 if c.acquisition_channel == "In-Store Signup" else 0.50
        if rng.random() < p_first_purchase:
            dates.append(pd.DatetimeIndex([reg]))

        if not dates:
            continue
        tx_dates = pd.DatetimeIndex(np.concatenate([d.values for d in dates])).sort_values()
        k = len(tx_dates)

        # Category preference: customer-specific mix around the population mix.
        cat_pref = rng.dirichlet(cat_weights * 6)
        cat_idx = rng.choice(len(categories), k, p=cat_pref)

        # Online share drifts upward over time.
        months_since_launch = (tx_dates.to_period("M") - program_start).map(lambda x: x.n).to_numpy()
        p_online = np.clip(c.online_propensity + 0.004 * months_since_launch, 0.02, 0.95)
        channel = np.where(rng.random(k) < p_online, "Online", "Store")

        amount = (c.spend_level * profile.basket_factor * cat_multipliers[cat_idx]
                  * rng.lognormal(0, 0.5, k))
        amount = np.clip(np.round(amount, 2), 1.99, None)

        frames.append(pd.DataFrame({
            "customer_id": c.customer_id,
            "transaction_date": tx_dates,
            "transaction_amount": amount,
            "product_category": np.array(categories)[cat_idx],
            "sales_channel": channel,
        }))

    tx = pd.concat(frames, ignore_index=True)
    tx = tx.sort_values(["transaction_date", "customer_id"], kind="mergesort").reset_index(drop=True)
    tx.insert(0, "transaction_id", np.arange(1, len(tx) + 1))
    return tx


# --- Loyalty events ---------------------------------------------------------

EVENT_ORDER = {"enrollment": 0, "birthday_bonus": 1, "campaign_bonus": 2,
               "purchase_earn": 3, "redemption": 4}


def _campaign_dates(start: pd.Timestamp, end: pd.Timestamp) -> list[pd.Timestamp]:
    dates = [pd.Timestamp(year=y, month=m, day=d)
             for y in range(start.year, end.year + 1) for m, d in CAMPAIGN_DATES]
    return [d for d in dates if start <= d <= end]


def generate_loyalty_events(rng: np.random.Generator, customers: pd.DataFrame,
                            transactions: pd.DataFrame, rules: dict,
                            start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    campaigns = _campaign_dates(start, end)
    block = rules["redemption_block_points"]
    tx_by_customer = {cid: g for cid, g in transactions.groupby("customer_id", sort=False)}
    rows = []  # (customer_id, date, type, earned, redeemed, transaction_id)

    for c in customers.itertuples(index=False):
        reg = c.registration_date
        redeem_propensity = rng.beta(*PROFILES[c.profile].redeem_beta)

        # Non-purchase events: enrollment, birthday bonuses, campaign bonuses.
        other = [(reg, "enrollment", rules["welcome_bonus_points"])]
        if c.birthday_on_file:
            for year in range(reg.year, end.year + 1):
                bday = pd.Timestamp(year=year, month=c.birth_month, day=1)
                if reg < bday <= end:
                    other.append((bday, "birthday_bonus", rules["birthday_bonus_points"]))

        tx = tx_by_customer.get(c.customer_id)
        tx_dates = tx["transaction_date"].to_numpy() if tx is not None else np.array([], "datetime64[ns]")
        for d in campaigns:
            if d <= reg:
                continue
            # Eligible if the customer purchased in the 60 days before the campaign.
            recent = ((tx_dates > np.datetime64(d - pd.Timedelta(days=60)))
                      & (tx_dates <= np.datetime64(d))).any()
            if recent and rng.random() < 0.35:
                other.append((d, "campaign_bonus", rules["campaign_bonus_points"]))
        other.sort(key=lambda e: (e[0], EVENT_ORDER[e[1]]))

        balance, i = 0, 0
        for date, etype, pts in other:
            rows.append((c.customer_id, date, etype, pts, 0, None))

        if tx is None:
            continue

        # Walk purchases in date order, tracking the points balance.
        for t in tx.itertuples(index=False):
            while i < len(other) and other[i][0] <= t.transaction_date:
                balance += other[i][2]
                i += 1
            # Not every purchase is linked to the loyalty card.
            p_linked = 0.97 if t.sales_channel == "Online" else c.scan_propensity
            if rng.random() >= p_linked:
                continue
            earned = int(t.transaction_amount * rules["points_per_currency_unit"])
            rows.append((c.customer_id, t.transaction_date, "purchase_earn", earned, 0, t.transaction_id))
            balance += earned
            if balance >= block and rng.random() < redeem_propensity * 0.5:
                blocks = min(balance // block, int(rng.integers(1, 4)))
                redeemed = blocks * block
                rows.append((c.customer_id, t.transaction_date, "redemption", 0, redeemed, t.transaction_id))
                balance -= redeemed

    ev = pd.DataFrame(rows, columns=["customer_id", "event_date", "event_type",
                                     "points_earned", "points_redeemed", "transaction_id"])
    ev["transaction_id"] = ev["transaction_id"].astype("Int64")
    ev["_order"] = ev["event_type"].map(EVENT_ORDER)
    ev = (ev.sort_values(["event_date", "customer_id", "_order", "transaction_id"], kind="mergesort")
            .drop(columns="_order").reset_index(drop=True))
    ev.insert(0, "event_id", np.arange(1, len(ev) + 1))
    return ev


# --- Membership tier --------------------------------------------------------

def assign_membership_tier(customers: pd.DataFrame, transactions: pd.DataFrame,
                           tiers: dict, end: pd.Timestamp) -> pd.Series:
    """Tier as of the extract date, from trailing 12-month spend."""
    window_start = end - pd.DateOffset(years=1) + pd.Timedelta(days=1)
    recent = transactions[transactions["transaction_date"] >= window_start]
    spend = recent.groupby("customer_id")["transaction_amount"].sum()
    spend = customers["customer_id"].map(spend).fillna(0.0)
    return pd.Series(np.select(
        [spend >= tiers["platinum_min_spend"], spend >= tiers["gold_min_spend"],
         spend >= tiers["silver_min_spend"]],
        ["Platinum", "Gold", "Silver"], default="Bronze"), index=customers.index)


# --- Orchestration ----------------------------------------------------------

def generate_all(config: dict, n_customers: int | None = None) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(config["random_seed"])
    start = pd.Timestamp(config["data_window"]["start_date"])
    end = pd.Timestamp(config["data_window"]["end_date"])
    n = n_customers or config["n_customers"]

    base = generate_customer_base(rng, n, start, end)
    transactions = generate_transactions(rng, base, end)
    loyalty = generate_loyalty_events(rng, base, transactions, config["loyalty_rules"], start, end)
    base["membership_tier"] = assign_membership_tier(base, transactions, config["membership_tiers"], end)

    customers = base[["customer_id", "registration_date", "region",
                      "acquisition_channel", "membership_tier"]].copy()
    return {"customers": customers, "transactions": transactions, "loyalty_events": loyalty}


def write_csvs(tables: dict[str, pd.DataFrame], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(out_dir / f"{name}.csv", index=False, date_format="%Y-%m-%d")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-customers", type=int, default=None)
    args = parser.parse_args()

    config = load_config()
    tables = generate_all(config, args.n_customers)
    out_dir = project_path(config["paths"]["raw_data_dir"])
    write_csvs(tables, out_dir)
    for name, df in tables.items():
        print(f"{name:<15} {len(df):>9,} rows -> {out_dir / (name + '.csv')}")


if __name__ == "__main__":
    main()
