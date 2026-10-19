"""Synthetic transaction stream with controlled concept drift and label delay.

Builds on the Fraud Detection Handbook simulator (see handbook_sim.py):

1. Genuine transactions come from the handbook generator unchanged.
2. Frauds are injected with the handbook's three scenarios, but each
   scenario's parameters can change on a given day (a DriftEvent), so the
   fraud patterns themselves move over time.
3. Two extra drift types the handbook does not have:
   - spending shift: genuine amounts scale by a factor from a given day
     (e.g. holiday season), so large amounts are no longer a reliable sign
     of fraud;
   - card testing: a new fraud pattern appears (many tiny amounts on
     compromised cards) that the model has never seen before that day.
4. Every transaction gets LABEL_AVAILABLE_AT, the time its true label
   reaches the model: frauds after an investigation delay, genuine
   transactions after a fixed confirmation delay.

With no drift events the fraud labels follow the handbook's add_frauds.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from .handbook_sim import generate_genuine_dataset


@dataclass(frozen=True)
class FraudParams:
    """Parameters of the fraud scenarios that are in force on a given day."""

    # Scenario 1: every transaction above this amount is fraud.
    amount_threshold: float = 220.0
    # Scenario 2: compromised terminals per day, and how long they stay compromised.
    terminals_per_day: int = 2
    terminal_window_days: int = 28
    # Scenario 3: compromised cards per day, window, share of their tx that are fraud, amount multiplier.
    customers_per_day: int = 3
    customer_window_days: int = 14
    customer_fraud_share: float = 1 / 3
    customer_amount_factor: float = 5.0
    # Extra pattern (off by default): card testing with tiny amounts.
    card_testing_per_day: int = 0
    card_testing_window_days: int = 3
    card_testing_share: float = 0.5
    card_testing_max_amount: float = 5.0
    # Covariate shift on genuine spending (1.0 = none).
    spending_factor: float = 1.0


@dataclass(frozen=True)
class DriftEvent:
    """From `day` on (inclusive), override some FraudParams fields."""

    day: int
    changes: dict = field(default_factory=dict)
    name: str = ""


def params_for_day(day: int, base: FraudParams, events: list[DriftEvent]) -> FraudParams:
    p = base
    for e in sorted(events, key=lambda e: e.day):
        if e.day <= day:
            p = replace(p, **e.changes)
    return p


def inject_frauds(customers: pd.DataFrame, terminals: pd.DataFrame, tx: pd.DataFrame,
                  base: FraudParams = FraudParams(),
                  events: list[DriftEvent] | None = None) -> pd.DataFrame:
    events = events or []
    tx = tx.copy()
    tx["TX_FRAUD"] = 0
    tx["TX_FRAUD_SCENARIO"] = 0
    n_days = int(tx.TX_TIME_DAYS.max())
    daily = {d: params_for_day(d, base, events) for d in range(n_days + 1)}

    # Scenario 1: amount above the threshold in force that day.
    threshold = tx.TX_TIME_DAYS.map(lambda d: daily[d].amount_threshold)
    s1 = tx.TX_AMOUNT > threshold
    tx.loc[s1, ["TX_FRAUD", "TX_FRAUD_SCENARIO"]] = [1, 1]

    # Covariate shift: genuine customers spend more on affected days. Applied
    # after scenario 1, so some large genuine purchases now exceed the
    # threshold: a model that learned "large amount = fraud" starts to fail.
    factor = tx.TX_TIME_DAYS.map(lambda d: daily[d].spending_factor)
    genuine = tx.TX_FRAUD == 0
    tx.loc[genuine, "TX_AMOUNT"] = (tx.loc[genuine, "TX_AMOUNT"] * factor[genuine]).round(2)

    for day in range(n_days):
        p = daily[day]

        # Scenario 2: compromised terminals.
        if p.terminals_per_day > 0:
            comp_t = terminals.TERMINAL_ID.sample(n=p.terminals_per_day, random_state=day)
            idx = tx.index[(tx.TX_TIME_DAYS >= day) & (tx.TX_TIME_DAYS < day + p.terminal_window_days)
                           & tx.TERMINAL_ID.isin(comp_t)]
            tx.loc[idx, ["TX_FRAUD", "TX_FRAUD_SCENARIO"]] = [1, 2]

        # Scenario 3: compromised cards, some transactions with inflated amounts.
        if p.customers_per_day > 0:
            comp_c = customers.CUSTOMER_ID.sample(n=p.customers_per_day, random_state=day).values
            cand = tx.index[(tx.TX_TIME_DAYS >= day) & (tx.TX_TIME_DAYS < day + p.customer_window_days)
                            & tx.CUSTOMER_ID.isin(comp_c)]
            random.seed(day)
            chosen = random.sample(list(cand), k=int(len(cand) * p.customer_fraud_share))
            tx.loc[chosen, "TX_AMOUNT"] = tx.loc[chosen, "TX_AMOUNT"] * p.customer_amount_factor
            tx.loc[chosen, ["TX_FRAUD", "TX_FRAUD_SCENARIO"]] = [1, 3]

        # Scenario 4 (new): card testing, tiny amounts on compromised cards.
        if p.card_testing_per_day > 0:
            comp_c = customers.CUSTOMER_ID.sample(n=p.card_testing_per_day,
                                                  random_state=10_000 + day).values
            cand = tx.index[(tx.TX_TIME_DAYS >= day) & (tx.TX_TIME_DAYS < day + p.card_testing_window_days)
                            & tx.CUSTOMER_ID.isin(comp_c) & (tx.TX_FRAUD == 0)]
            rng = np.random.default_rng(10_000 + day)
            chosen = rng.choice(cand, size=int(len(cand) * p.card_testing_share), replace=False)
            tx.loc[chosen, "TX_AMOUNT"] = rng.uniform(0.5, p.card_testing_max_amount, len(chosen)).round(2)
            tx.loc[chosen, ["TX_FRAUD", "TX_FRAUD_SCENARIO"]] = [1, 4]

    return tx


def add_label_delay(tx: pd.DataFrame, genuine_delay_days: float = 7.0,
                    fraud_delay_mean_days: float = 2.0, seed: int = 0) -> pd.DataFrame:
    """Add LABEL_AVAILABLE_AT.

    Genuine transactions are confirmed after a fixed delay (no complaint
    within the period). Frauds are confirmed after an investigation whose
    length is exponential with the given mean, so some arrive the same day
    and some much later.
    """
    tx = tx.copy()
    rng = np.random.default_rng(seed)
    delay_days = np.where(
        tx["TX_FRAUD"].to_numpy() == 1,
        rng.exponential(fraud_delay_mean_days, len(tx)),
        genuine_delay_days,
    )
    tx["LABEL_AVAILABLE_AT"] = tx["TX_DATETIME"] + pd.to_timedelta(delay_days, unit="D")
    return tx


def generate_stream(n_customers: int = 5000, n_terminals: int = 10000, nb_days: int = 183,
                    start_date: str = "2018-04-01", r: float = 5,
                    base: FraudParams = FraudParams(),
                    events: list[DriftEvent] | None = None,
                    genuine_delay_days: float = 7.0, fraud_delay_mean_days: float = 2.0,
                    seed: int = 0) -> pd.DataFrame:
    """One call: genuine transactions, frauds with drift, label delays."""
    customers, terminals, tx = generate_genuine_dataset(
        n_customers=n_customers, n_terminals=n_terminals, nb_days=nb_days,
        start_date=start_date, r=r,
    )
    tx = inject_frauds(customers, terminals, tx, base=base, events=events)
    return add_label_delay(tx, genuine_delay_days, fraud_delay_mean_days, seed=seed)


# Ready-made drift setups for experiments.
DRIFT_PRESETS: dict[str, list[DriftEvent]] = {
    "none": [],
    # Fraudsters adapt: smaller amount inflation on stolen cards (harder to
    # spot) and more compromised terminals.
    "fraud_adapts": [
        DriftEvent(day=90, name="smaller_inflation_more_terminals",
                   changes={"customer_amount_factor": 2.0, "terminals_per_day": 4}),
    ],
    # Holiday season: everyone spends 40% more for a month.
    "holiday": [
        DriftEvent(day=100, name="holiday_start", changes={"spending_factor": 1.4}),
        DriftEvent(day=130, name="holiday_end", changes={"spending_factor": 1.0}),
    ],
    # A new attack type appears that the model has never seen.
    "new_attack": [
        DriftEvent(day=110, name="card_testing", changes={"card_testing_per_day": 5}),
    ],
}
