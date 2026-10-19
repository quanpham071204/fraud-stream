"""Transaction simulator from the Fraud Detection Handbook (Chapter 3).

Adapted from Le Borgne et al., "Reproducible Machine Learning for Credit
Card Fraud Detection - Practical Handbook", Chapter_3_GettingStarted/
SimulatedDataset.ipynb, https://github.com/Fraud-Detection-Handbook/
fraud-detection-handbook. Original code licensed under GPL-3.0; this
adaptation is distributed under the same license.

Changes from the original:
- transactions are generated with a plain loop instead of groupby.apply,
  which behaves differently in pandas >= 3;
- the fraud injection lives in fraudstream.generator, where its parameters
  can change over time to simulate concept drift.

Seeds and random draws follow the original, so with the default settings
the genuine transactions match the handbook dataset.
"""

from __future__ import annotations

import random

import numpy as np
import pandas as pd


def generate_customer_profiles_table(n_customers: int, random_state: int = 0) -> pd.DataFrame:
    np.random.seed(random_state)
    rows = []
    for customer_id in range(n_customers):
        x = np.random.uniform(0, 100)
        y = np.random.uniform(0, 100)
        mean_amount = np.random.uniform(5, 100)
        std_amount = mean_amount / 2
        mean_nb_tx_per_day = np.random.uniform(0, 4)
        rows.append([customer_id, x, y, mean_amount, std_amount, mean_nb_tx_per_day])
    return pd.DataFrame(
        rows,
        columns=["CUSTOMER_ID", "x_customer_id", "y_customer_id",
                 "mean_amount", "std_amount", "mean_nb_tx_per_day"],
    )


def generate_terminal_profiles_table(n_terminals: int, random_state: int = 0) -> pd.DataFrame:
    np.random.seed(random_state)
    rows = []
    for terminal_id in range(n_terminals):
        rows.append([terminal_id, np.random.uniform(0, 100), np.random.uniform(0, 100)])
    return pd.DataFrame(rows, columns=["TERMINAL_ID", "x_terminal_id", "y_terminal_id"])


def get_list_terminals_within_radius(customer_profile, x_y_terminals: np.ndarray, r: float) -> list:
    x_y_customer = customer_profile[["x_customer_id", "y_customer_id"]].values.astype(float)
    dist = np.sqrt(np.sum(np.square(x_y_customer - x_y_terminals), axis=1))
    return list(np.where(dist < r)[0])


def generate_transactions_table(customer_profile, start_date: str = "2018-04-01",
                                nb_days: int = 10) -> pd.DataFrame:
    customer_id = int(customer_profile.CUSTOMER_ID)
    random.seed(customer_id)
    np.random.seed(customer_id)
    rows = []
    for day in range(nb_days):
        nb_tx = np.random.poisson(customer_profile.mean_nb_tx_per_day)
        for _ in range(nb_tx):
            # Most transactions happen during the day, around noon.
            time_tx = int(np.random.normal(86400 / 2, 20000))
            if 0 < time_tx < 86400:
                amount = np.random.normal(customer_profile.mean_amount, customer_profile.std_amount)
                if amount < 0:
                    amount = np.random.uniform(0, customer_profile.mean_amount * 2)
                amount = np.round(amount, decimals=2)
                if len(customer_profile.available_terminals) > 0:
                    terminal_id = random.choice(customer_profile.available_terminals)
                    rows.append([time_tx + day * 86400, day, customer_id, terminal_id, amount])

    df = pd.DataFrame(rows, columns=["TX_TIME_SECONDS", "TX_TIME_DAYS", "CUSTOMER_ID",
                                     "TERMINAL_ID", "TX_AMOUNT"])
    if len(df) > 0:
        df["TX_DATETIME"] = pd.to_datetime(df["TX_TIME_SECONDS"], unit="s", origin=start_date)
        df = df[["TX_DATETIME", "CUSTOMER_ID", "TERMINAL_ID", "TX_AMOUNT",
                 "TX_TIME_SECONDS", "TX_TIME_DAYS"]]
    return df


def generate_genuine_dataset(n_customers: int = 5000, n_terminals: int = 10000,
                             nb_days: int = 183, start_date: str = "2018-04-01",
                             r: float = 5):
    """Customers, terminals and genuine transactions (no fraud yet)."""
    customers = generate_customer_profiles_table(n_customers, random_state=0)
    terminals = generate_terminal_profiles_table(n_terminals, random_state=1)

    x_y_terminals = terminals[["x_terminal_id", "y_terminal_id"]].values.astype(float)
    customers["available_terminals"] = customers.apply(
        lambda c: get_list_terminals_within_radius(c, x_y_terminals=x_y_terminals, r=r), axis=1
    )
    customers["nb_terminals"] = customers.available_terminals.apply(len)

    parts = [generate_transactions_table(c, start_date=start_date, nb_days=nb_days)
             for c in customers.itertuples(index=False)]
    tx = pd.concat([p for p in parts if len(p)], ignore_index=True)
    tx = tx.sort_values("TX_DATETIME", kind="stable").reset_index(drop=True)
    tx.insert(0, "TRANSACTION_ID", np.arange(len(tx)))
    return customers, terminals, tx
