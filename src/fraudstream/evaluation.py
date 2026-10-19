"""Prequential (test-then-train) evaluation for online fraud detectors.

Input: a DataFrame in the Fraud Detection Handbook format
(TX_DATETIME, CUSTOMER_ID, TX_FRAUD, plus feature columns).
Model: any River-style classifier with predict_proba_one / learn_one.

Label delay: a transaction's true label only reaches the model
`label_delay_days` after it happened, which mimics investigators
confirming fraud some days later. With delay 0 this is plain prequential.
"""

from __future__ import annotations

import time
from collections import deque
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

TIME_COL = "TX_DATETIME"
CARD_COL = "CUSTOMER_ID"
LABEL_COL = "TX_FRAUD"
ID_COL = "TRANSACTION_ID"


def prequential(
    df: pd.DataFrame,
    model,
    features: Iterable[str],
    label_delay_days: float = 0.0,
) -> pd.DataFrame:
    """Score each transaction before learning from it.

    Returns one row per transaction: id, time, card, true label,
    predicted fraud probability and scoring latency in milliseconds.
    """
    features = list(features)
    data = df.sort_values(TIME_COL).reset_index(drop=True)
    times = pd.to_datetime(data[TIME_COL])
    delay = pd.Timedelta(days=label_delay_days)

    pending: deque = deque()  # (time label becomes known, x, y)
    rows = []

    for i, (t, x_vals, y) in enumerate(
        zip(times, data[features].itertuples(index=False, name=None), data[LABEL_COL])
    ):
        # Learn from every label that has arrived by now.
        while pending and pending[0][0] <= t:
            _, x_old, y_old = pending.popleft()
            model.learn_one(x_old, y_old)

        x = dict(zip(features, x_vals))
        start = time.perf_counter()
        proba = model.predict_proba_one(x)
        latency_ms = (time.perf_counter() - start) * 1000.0
        score = float(proba.get(1, proba.get(True, 0.0))) if proba else 0.0

        rows.append(
            {
                ID_COL: data[ID_COL].iat[i] if ID_COL in data else i,
                TIME_COL: t,
                CARD_COL: data[CARD_COL].iat[i],
                LABEL_COL: int(y),
                "score": score,
                "latency_ms": latency_ms,
            }
        )
        pending.append((t + delay, x, int(y)))

    return pd.DataFrame(rows)


def precision_at_k(records: pd.DataFrame, k: int = 100) -> pd.Series:
    """Per day: share of fraud among the k highest-scored transactions."""
    day = records[TIME_COL].dt.floor("D")
    return records.groupby(day).apply(
        lambda g: g.nlargest(k, "score")[LABEL_COL].mean(), include_groups=False
    )


def card_precision_at_k(records: pd.DataFrame, k: int = 100) -> pd.Series:
    """Per day: share of compromised cards among the k riskiest cards.

    A card's risk for the day is its highest transaction score; a card is
    compromised that day if any of its transactions is fraudulent.
    """
    day = records[TIME_COL].dt.floor("D").rename("day")
    per_card = (
        records.assign(day=day)
        .groupby(["day", CARD_COL])
        .agg(score=("score", "max"), fraud=(LABEL_COL, "max"))
        .reset_index()
    )
    return per_card.groupby("day").apply(
        lambda g: g.nlargest(k, "score")["fraud"].mean(), include_groups=False
    )


def summarize(records: pd.DataFrame, k: int = 100, burn_in_days: int = 0) -> dict:
    """Headline numbers for one run.

    burn_in_days drops the first days, when the model has seen few labels.
    """
    if burn_in_days:
        start = records[TIME_COL].min().floor("D") + pd.Timedelta(days=burn_in_days)
        records = records[records[TIME_COL] >= start]

    y, s = records[LABEL_COL], records["score"]
    has_both = y.nunique() == 2
    lat = records["latency_ms"].to_numpy()
    elapsed_s = lat.sum() / 1000.0

    return {
        "n_transactions": int(len(records)),
        "fraud_rate": float(y.mean()),
        "pr_auc": float(average_precision_score(y, s)) if has_both else float("nan"),
        "roc_auc": float(roc_auc_score(y, s)) if has_both else float("nan"),
        f"precision@{k}": float(precision_at_k(records, k).mean()),
        f"card_precision@{k}": float(card_precision_at_k(records, k).mean()),
        "latency_p50_ms": float(np.percentile(lat, 50)),
        "latency_p95_ms": float(np.percentile(lat, 95)),
        "throughput_tx_per_s": float(len(records) / elapsed_s) if elapsed_s else float("inf"),
    }
