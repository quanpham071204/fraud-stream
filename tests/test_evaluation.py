import numpy as np
import pandas as pd
import pytest
from river import linear_model, preprocessing

from fraudstream.evaluation import (
    card_precision_at_k,
    precision_at_k,
    prequential,
    summarize,
)


def make_stream(n_days=20, per_day=200, seed=0):
    """Toy stream: fraud has larger amounts, about 2% fraud."""
    rng = np.random.default_rng(seed)
    n = n_days * per_day
    t0 = pd.Timestamp("2026-04-01")
    seconds = np.sort(rng.integers(0, n_days * 86400, n))
    fraud = rng.random(n) < 0.02
    amount = np.where(fraud, rng.normal(200, 30, n), rng.normal(50, 20, n))
    return pd.DataFrame(
        {
            "TRANSACTION_ID": np.arange(n),
            "TX_DATETIME": t0 + pd.to_timedelta(seconds, unit="s"),
            "CUSTOMER_ID": rng.integers(0, 500, n),
            "TX_AMOUNT": amount,
            "TX_FRAUD": fraud.astype(int),
        }
    )


def model():
    return preprocessing.StandardScaler() | linear_model.LogisticRegression()


def test_learns_useful_signal():
    rec = prequential(make_stream(), model(), ["TX_AMOUNT"])
    out = summarize(rec, k=10, burn_in_days=2)
    assert out["pr_auc"] > 0.5
    assert out["roc_auc"] > 0.9


def test_throughput_counts_learning_time():
    rec = prequential(make_stream(n_days=5), model(), ["TX_AMOUNT"])
    out = summarize(rec, k=10)
    scoring_only = len(rec) / (rec["latency_ms"].sum() / 1000.0)
    assert out["throughput_tx_per_s"] < scoring_only


def test_label_delay_hurts_early_days():
    df = make_stream(n_days=10)
    no_delay = summarize(prequential(df, model(), ["TX_AMOUNT"]), k=10)
    delayed = summarize(prequential(df, model(), ["TX_AMOUNT"], label_delay_days=7), k=10)
    assert delayed["pr_auc"] < no_delay["pr_auc"]


def test_score_before_learn():
    """The first transaction must be scored by an untrained model."""
    df = make_stream(n_days=1, per_day=5)
    rec = prequential(df, model(), ["TX_AMOUNT"])
    assert len(rec) == len(df)
    assert rec["score"].iloc[0] == pytest.approx(0.5)


def test_uses_label_available_column():
    """A label that only arrives at the end must not be learned earlier."""
    df = make_stream(n_days=10)
    df["LABEL_AVAILABLE_AT"] = df["TX_DATETIME"].max() + pd.Timedelta(days=1)
    rec = prequential(df, model(), ["TX_AMOUNT"])
    assert rec["score"].nunique() == 1  # never learned, so every score is the prior


def test_card_precision_removes_detected_cards():
    d1, d2 = pd.Timestamp("2026-04-01 10:00"), pd.Timestamp("2026-04-02 10:00")
    rec = pd.DataFrame(
        {
            "TX_DATETIME": [d1, d1, d2, d2],
            "CUSTOMER_ID": [1, 2, 1, 2],
            "TX_FRAUD": [1, 0, 1, 0],
            "score": [0.9, 0.1, 0.9, 0.1],
        }
    )
    kept = card_precision_at_k(rec, k=1, remove_detected=False)
    removed = card_precision_at_k(rec, k=1, remove_detected=True)
    assert list(kept) == [1.0, 1.0]
    assert list(removed) == [1.0, 0.0]  # card 1 already blocked on day 2


def test_card_precision_counts_cards_once():
    t = pd.Timestamp("2026-04-01 10:00")
    rec = pd.DataFrame(
        {
            "TX_DATETIME": [t] * 4,
            "CUSTOMER_ID": [1, 1, 2, 3],
            "TX_FRAUD": [1, 1, 0, 0],
            "score": [0.9, 0.8, 0.7, 0.1],
            "latency_ms": [0.1] * 4,
        }
    )
    assert precision_at_k(rec, k=2).iloc[0] == pytest.approx(1.0)
    assert card_precision_at_k(rec, k=2).iloc[0] == pytest.approx(0.5)
