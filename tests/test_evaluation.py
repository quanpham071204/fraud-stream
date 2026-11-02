import numpy as np
import pandas as pd
import pytest
from river import linear_model, preprocessing

from fraudstream.evaluation import (
    alert_budget,
    block_bootstrap_ci,
    expected_hits_at_k,
    holm,
    paired_comparison,
    precision_recall_at_k,
    prequential,
    summarize,
    threshold_metrics,
    windowed_pr_auc,
)

DAY = pd.Timedelta(days=1)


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
    out = summarize(rec[rec.TX_DATETIME >= rec.TX_DATETIME.min() + 2 * DAY], DAY,
                    prefix_fraud_rate=0.02, min_frauds=10)
    assert out["precision@k"] > 0.5
    assert out["pr_auc"] > 0.5
    assert out["precision@k_ci_low"] <= out["precision@k"] <= out["precision@k_ci_high"]


def test_throughput_counts_learning_time():
    rec = prequential(make_stream(n_days=5), model(), ["TX_AMOUNT"])
    out = summarize(rec, DAY, prefix_fraud_rate=0.02)
    scoring_only = len(rec) / (rec["latency_ms"].sum() / 1000.0)
    assert out["throughput_tx_per_s"] < scoring_only
    assert out["update_time_s"] > 0
    assert out["latency_p50_ms"] <= out["latency_p99_ms"]


def test_label_delay_hurts_early_days():
    df = make_stream(n_days=10)
    no_delay = summarize(prequential(df, model(), ["TX_AMOUNT"]), DAY, 0.02, min_frauds=10)
    delayed = summarize(prequential(df, model(), ["TX_AMOUNT"], label_delay_days=7), DAY, 0.02,
                        min_frauds=10)
    assert delayed["pr_auc"] < no_delay["pr_auc"]


def test_score_before_learn():
    """The first transaction must be scored by an untrained model."""
    df = make_stream(n_days=1, per_day=5)
    rec = prequential(df, model(), ["TX_AMOUNT"])
    assert len(rec) == len(df)
    assert rec["score"].iloc[0] == pytest.approx(0.5)
    assert rec["labels_seen"].iloc[0] == 0


def test_uses_label_available_column():
    """A label that only arrives at the end must not be learned earlier."""
    df = make_stream(n_days=10)
    df["LABEL_AVAILABLE_AT"] = df["TX_DATETIME"].max() + DAY
    rec = prequential(df, model(), ["TX_AMOUNT"])
    assert rec["score"].nunique() == 1  # never learned, so every score is the prior
    assert rec.attrs["labels_learned"] == 0


def test_learns_observed_label_but_scores_true_label():
    df = make_stream(n_days=5)
    df["OBSERVED_LABEL"] = 0  # every fraud unreported
    rec = prequential(df, model(), ["TX_AMOUNT"])
    assert rec.attrs["fraud_labels_learned"] == 0
    assert rec.attrs["noisy_labels_learned"] > 0
    assert rec["TX_FRAUD"].sum() == df["TX_FRAUD"].sum()


def test_alert_budget():
    assert alert_budget(0.002, 10_000) == 20
    assert alert_budget(0.002, 10_000, alpha=0.5) == 10
    assert alert_budget(0.0001, 100) == 1


def records(scores, labels, days):
    """Hand-built records with every transaction of a day at 10:00. Each day
    spans no time, so tests on these pass drop_partial=False."""
    t0 = pd.Timestamp("2026-04-01 10:00")
    return pd.DataFrame({"TX_DATETIME": [t0 + d * DAY for d in days],
                         "TX_FRAUD": labels, "score": scores})


def test_precision_recall_at_k_per_chunk():
    rec = records(scores=[0.9, 0.8, 0.1, 0.2, 0.9, 0.3, 0.2, 0.1],
                  labels=[1, 0, 1, 0, 0, 1, 0, 0],
                  days=[0, 0, 0, 0, 1, 1, 1, 1])
    out = precision_recall_at_k(rec, DAY, prefix_fraud_rate=0.25, drop_partial=False)  # k = 1
    assert list(out["k"]) == [1, 1]
    assert list(out["precision"]) == [1.0, 0.0]
    assert list(out["recall"]) == [0.5, 0.0]


def test_threshold_from_previous_chunk():
    rec = records(scores=[0.9, 0.5, 0.1, 0.0, 0.95, 0.6, 0.4, 0.2],
                  labels=[1, 0, 0, 0, 1, 1, 0, 0],
                  days=[0, 0, 0, 0, 1, 1, 1, 1])
    out = threshold_metrics(rec, DAY, prefix_fraud_rate=0.25, drop_partial=False)
    assert len(out) == 1  # first chunk has no previous chunk
    row = out.iloc[0]
    assert 0.5 <= row["threshold"] < 0.9  # top 1 of 4 on day 0
    assert row["threshold"] == pytest.approx(0.6)  # 0.75 quantile of day 0
    assert row["alerts"] == 1 and row["precision"] == 1.0 and row["recall"] == 0.5


def test_windowed_pr_auc_merges_until_enough_frauds():
    rec = records(scores=[0.9, 0.1] * 6, labels=[1, 0] * 6, days=[0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5])
    out = windowed_pr_auc(rec, DAY, min_frauds=2, drop_partial=False)
    assert list(out["n_fraud"]) == [2, 2, 2]
    assert (out["pr_auc"] == 1.0).all()


def test_block_bootstrap_ci_contains_mean():
    x = np.random.default_rng(0).normal(0.3, 0.1, 60)
    mean, lo, hi = block_bootstrap_ci(x)
    assert lo < mean < hi
    assert hi - lo < 0.1


def test_short_last_chunk_is_dropped():
    # Two full days, then a remainder covering only 2 hours of day 2.
    t0 = pd.Timestamp("2026-04-01 00:00")
    hours = [0, 6, 12, 23, 24, 30, 36, 47, 48, 50]
    rec = pd.DataFrame({"TX_DATETIME": [t0 + pd.Timedelta(hours=h) for h in hours],
                        "TX_FRAUD": [1, 0, 0, 0] * 2 + [0, 0], "score": [0.5] * 10})
    assert len(precision_recall_at_k(rec, DAY, prefix_fraud_rate=0.25)) == 2
    assert len(precision_recall_at_k(rec, DAY, prefix_fraud_rate=0.25, drop_partial=False)) == 3


def test_quiet_full_last_chunk_is_kept():
    # The last day has few transactions but covers the whole day.
    t0 = pd.Timestamp("2026-04-01 00:00")
    hours = list(range(0, 24)) + list(range(24, 48)) + [48, 71]
    rec = pd.DataFrame({"TX_DATETIME": [t0 + pd.Timedelta(hours=h) for h in hours],
                        "TX_FRAUD": 0, "score": 0.5})
    assert len(precision_recall_at_k(rec, DAY, prefix_fraud_rate=0.1)) == 3


def test_ties_at_k_do_not_depend_on_row_order():
    # k = 2; one clear top score, then 4 transactions tied, 1 of them fraud.
    scores = np.array([0.9, 0.5, 0.5, 0.5, 0.5, 0.1])
    labels = np.array([1, 1, 0, 0, 0, 0])
    hits, tied = expected_hits_at_k(scores, labels, 2)
    assert hits == pytest.approx(1.25) and tied == 4
    hits_rev, _ = expected_hits_at_k(scores, labels[[0, 4, 3, 2, 1, 5]], 2)
    assert hits_rev == pytest.approx(hits)


def test_constant_scores_give_base_rate():
    rec = records(scores=[0.5] * 8, labels=[1, 0, 0, 0, 1, 0, 0, 0], days=[0] * 8)
    out = precision_recall_at_k(rec, DAY, prefix_fraud_rate=0.25, drop_partial=False)  # k = 2
    assert out["precision"].iat[0] == pytest.approx(0.25)
    assert out["tied"].iat[0] == 8


def test_few_chunks_ci_warns_and_is_flagged():
    with pytest.warns(UserWarning, match="not reliable"):
        block_bootstrap_ci([0.13, 0.0, 0.11, 0.0])
    rec = prequential(make_stream(n_days=4), model(), ["TX_AMOUNT"])
    assert summarize(rec, DAY, prefix_fraud_rate=0.02)["ci_reliable"] is False


def test_holm_matches_hand_computation():
    # sorted 0.01, 0.02, 0.04 -> 3*0.01, 2*0.02, max(0.04, 0.04)
    assert np.allclose(holm([0.04, 0.01, 0.02]), [0.04, 0.03, 0.04])


def test_paired_comparison_non_inferiority():
    rng = np.random.default_rng(1)
    idx = pd.date_range("2026-01-01", periods=30, freq="D")
    batch = pd.Series(rng.uniform(0.2, 0.4, 30), index=idx)
    close = batch - 0.01 + rng.normal(0, 0.005, 30)
    worse = batch - 0.10 + rng.normal(0, 0.005, 30)
    assert paired_comparison(close, batch, margin=0.05)["non_inferior"]
    out = paired_comparison(worse, batch, margin=0.05)
    assert not out["non_inferior"] and out["p_wilcoxon"] < 0.01


def test_threshold_ties_alert_in_expectation():
    # Day 0: all scores tied, k = 1 of 4 -> each tied score alerts with q = 1/4.
    rec = records(scores=[0.0] * 8, labels=[0, 0, 0, 1, 1, 0, 0, 0],
                  days=[0, 0, 0, 0, 1, 1, 1, 1])
    row = threshold_metrics(rec, DAY, prefix_fraud_rate=0.25, drop_partial=False).iloc[0]
    assert row["alerts"] == pytest.approx(1.0)
    assert row["precision"] == pytest.approx(0.25) and row["recall"] == pytest.approx(0.25)


def test_nan_scores_rank_last():
    hits, _ = expected_hits_at_k(np.array([np.nan, 0.9, 0.1]), np.array([0, 1, 0]), 1)
    assert hits == pytest.approx(1.0)
