"""Prequential (test-then-train) evaluation for online fraud detectors.

Input: a DataFrame in the Fraud Detection Handbook format
(TX_DATETIME, CUSTOMER_ID, TX_FRAUD, plus feature columns).
Model: any River-style classifier with predict_proba_one / learn_one.

Label delay: a transaction's true label only reaches the model some time
after it happened, which mimics investigators confirming fraud later.
Either pass a fixed `label_delay_days`, or leave it as None and give the
data a LABEL_AVAILABLE_AT column (fraudstream.generator adds one).
With no delay this is plain prequential.
"""

from __future__ import annotations

import heapq
import time
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

TIME_COL = "TX_DATETIME"
CARD_COL = "CUSTOMER_ID"
LABEL_COL = "TX_FRAUD"
ID_COL = "TRANSACTION_ID"
AVAILABLE_COL = "LABEL_AVAILABLE_AT"


def prequential(
    df: pd.DataFrame,
    model,
    features: Iterable[str],
    label_delay_days: float | None = None,
) -> pd.DataFrame:
    """Score each transaction before learning from it.

    label_delay_days: fixed delay for every label. None means: use the
    LABEL_AVAILABLE_AT column if present, otherwise no delay.

    Returns one row per transaction: id, time, card, true label,
    predicted fraud probability and scoring latency in milliseconds.
    """
    features = list(features)
    data = df.sort_values(TIME_COL, kind="stable").reset_index(drop=True)
    times = pd.to_datetime(data[TIME_COL])
    if label_delay_days is None and AVAILABLE_COL in data:
        available = pd.to_datetime(data[AVAILABLE_COL])
    else:
        available = times + pd.Timedelta(days=label_delay_days or 0.0)

    pending: list = []  # heap of (time label becomes known, order, x, y)
    rows = []
    loop_start = time.perf_counter()

    for i, (t, avail, x_vals, y) in enumerate(
        zip(times, available, data[features].itertuples(index=False, name=None), data[LABEL_COL])
    ):
        # Learn from every label that has arrived by now.
        while pending and pending[0][0] <= t:
            _, _, x_old, y_old = heapq.heappop(pending)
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
        heapq.heappush(pending, (avail, i, x, int(y)))

    records = pd.DataFrame(rows)
    # Wall time of the whole loop (scoring + learning), for throughput.
    records.attrs["elapsed_s"] = time.perf_counter() - loop_start
    return records


def precision_at_k(records: pd.DataFrame, k: int = 100) -> pd.Series:
    """Per day: share of fraud among the k highest-scored transactions."""
    day = records[TIME_COL].dt.floor("D")
    return records.groupby(day).apply(
        lambda g: g.nlargest(k, "score")[LABEL_COL].mean(), include_groups=False
    )


def card_precision_at_k(records: pd.DataFrame, k: int = 100,
                        remove_detected: bool = True) -> pd.Series:
    """Per day: share of compromised cards among the k riskiest cards.

    A card's risk for the day is its highest transaction score; a card is
    compromised that day if any of its transactions is fraudulent.
    Precision is divided by k, as in the handbook (fewer than k cards in a
    day counts as misses).

    remove_detected: as in the handbook, a compromised card caught in the
    top k on one day is blocked and excluded from later days.
    """
    day = records[TIME_COL].dt.floor("D").rename("day")
    per_card = (
        records.assign(day=day)
        .groupby(["day", CARD_COL])
        .agg(score=("score", "max"), fraud=(LABEL_COL, "max"))
        .reset_index()
    )
    detected: set = set()
    out = {}
    for d, g in per_card.groupby("day", sort=True):
        if remove_detected and detected:
            g = g[~g[CARD_COL].isin(detected)]
        top = g.nlargest(k, "score")
        hits = top[top["fraud"] == 1]
        out[d] = len(hits) / k
        if remove_detected:
            detected.update(hits[CARD_COL])
    return pd.Series(out, name=f"card_precision@{k}")


def summarize(records: pd.DataFrame, k: int = 100, burn_in_days: int = 0) -> dict:
    """Headline numbers for one run.

    burn_in_days drops the first days, when the model has seen few labels.
    """
    n_all = len(records)
    elapsed_all = records.attrs.get("elapsed_s")
    if burn_in_days:
        start = records[TIME_COL].min().floor("D") + pd.Timedelta(days=burn_in_days)
        records = records[records[TIME_COL] >= start]

    y, s = records[LABEL_COL], records["score"]
    has_both = y.nunique() == 2
    lat = records["latency_ms"].to_numpy()
    # Throughput over the full run (scoring + learning); falls back to scoring time only.
    if elapsed_all:
        throughput = n_all / elapsed_all
    else:
        throughput = len(records) / (lat.sum() / 1000.0) if lat.sum() else float("inf")

    return {
        "n_transactions": int(len(records)),
        "fraud_rate": float(y.mean()),
        "pr_auc": float(average_precision_score(y, s)) if has_both else float("nan"),
        "roc_auc": float(roc_auc_score(y, s)) if has_both else float("nan"),
        f"precision@{k}": float(precision_at_k(records, k).mean()),
        f"card_precision@{k}": float(card_precision_at_k(records, k).mean()),
        "latency_p50_ms": float(np.percentile(lat, 50)),
        "latency_p95_ms": float(np.percentile(lat, 95)),
        "throughput_tx_per_s": float(throughput),
    }
