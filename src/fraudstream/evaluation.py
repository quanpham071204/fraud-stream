"""Prequential evaluation and metrics following Experimental Protocol v2.

Input: a DataFrame with TX_DATETIME, TX_FRAUD and feature columns,
optionally LABEL_AVAILABLE_AT and OBSERVED_LABEL (see fraudstream.labels).
Model: any River-style classifier with predict_proba_one / learn_one.

The loop scores every transaction on arrival, then learns from its label
once that label arrives. The model learns from OBSERVED_LABEL (which
includes unreported frauds labelled genuine); every metric uses the true
TX_FRAUD.

Comparative metrics (protocol, Table 4), computed per chunk (chunks start
at the first transaction passed in; a short last chunk is dropped):
- Pr@k and Recall@k, k = alpha * prefix fraud rate * chunk size (primary),
  with lift = Pr@k / chunk fraud rate for chunks shorter than a day, whose
  fraud rate varies a lot (see SENSITIVITY below);
- AUC-PR per window with at least 30 frauds, block-bootstrap CI;
- precision, recall, F1 at a threshold set from the previous chunk;
- cost: latency p50/p95/p99, total update time, throughput, peak memory.
Paired comparison of two models on the same chunks: mean difference with
block-bootstrap CI, Wilcoxon signed-rank test (Holm across comparisons)
and non-inferiority against a margin delta.
Accuracy and ROC-AUC are not reported.

SENSITIVITY. The primary chunk is the dataset's (1 day on PaySim). A
shorter chunk (6 hours on PaySim, see datasets.CONFIGS) is a sensitivity
analysis only: it reuses the same prequential records, so only the
scoring changes. Sub-day chunks differ in fraud rate (PaySim 03:00-09:00
has ~70 transactions, nearly all fraud), so per chunk:
- `informative` marks chunks where Pr@k says something about ranking:
  k >= MIN_K (10) and fraud rate <= MAX_INFORMATIVE_RATE (0.5). Elsewhere Pr@k is
  coarse noise (k = 1 at night, 2-5 in the trimmed tail) or reached by
  any ranking (all-fraud chunk);
- lift = Pr@k / chunk fraud rate (1 = random) puts chunks on one scale.
compare_at_chunk() runs the paired comparison on informative chunks and
bootstraps whole days (day_groups), so a block keeps the daily cycle even
though dropped chunks leave 2-4 chunks per day.
"""

from __future__ import annotations

import heapq
import math
import time
import tracemalloc
import warnings
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

TIME_COL = "TX_DATETIME"
CARD_COL = "CUSTOMER_ID"
LABEL_COL = "TX_FRAUD"
ID_COL = "TRANSACTION_ID"
AVAILABLE_COL = "LABEL_AVAILABLE_AT"
OBSERVED_COL = "OBSERVED_LABEL"


def prequential(
    df: pd.DataFrame,
    model,
    features: Iterable[str],
    label_delay_days: float | None = None,
    track_memory: bool = False,
) -> pd.DataFrame:
    """Score each transaction before learning from it.

    label_delay_days: fixed delay for every label. None means: use the
    LABEL_AVAILABLE_AT column if present, otherwise no delay.
    track_memory: record peak Python memory (tracemalloc, slows the loop).

    Returns one row per transaction: id, time, true label, score, scoring
    latency in ms, and how many labels (and fraud labels) the model had
    learned from when it scored. Run totals are in records.attrs.
    """
    features = list(features)
    data = df.sort_values(TIME_COL, kind="stable").reset_index(drop=True)
    times = pd.to_datetime(data[TIME_COL])
    if label_delay_days is None and AVAILABLE_COL in data:
        available = pd.to_datetime(data[AVAILABLE_COL])
    else:
        available = times + pd.Timedelta(days=label_delay_days or 0.0)
    observed = data[OBSERVED_COL] if OBSERVED_COL in data else data[LABEL_COL]
    ids = data[ID_COL] if ID_COL in data else pd.Series(range(len(data)))

    pending: list = []  # heap of (time label becomes known, order, x, observed y, true y)
    n = len(data)
    scores = np.empty(n)
    latency_ms = np.empty(n)
    labels_seen = np.empty(n, dtype=np.int64)
    fraud_seen = np.empty(n, dtype=np.int64)
    n_labels = n_fraud = n_noisy = 0
    update_s = 0.0

    if track_memory:
        tracemalloc.start()
    loop_start = time.perf_counter()

    for i, (t, avail, x_vals, y_obs, y) in enumerate(
        zip(times, available, data[features].itertuples(index=False, name=None),
            observed, data[LABEL_COL])
    ):
        # Learn from every label that has arrived by now.
        while pending and pending[0][0] <= t:
            _, _, x_old, y_old, y_true = heapq.heappop(pending)
            start = time.perf_counter()
            model.learn_one(x_old, y_old)
            update_s += time.perf_counter() - start
            n_labels += 1
            n_fraud += y_old
            n_noisy += int(y_old != y_true)

        x = dict(zip(features, x_vals))
        start = time.perf_counter()
        proba = model.predict_proba_one(x)
        latency_ms[i] = (time.perf_counter() - start) * 1000.0
        scores[i] = float(proba.get(1, proba.get(True, 0.0))) if proba else 0.0
        labels_seen[i] = n_labels
        fraud_seen[i] = n_fraud
        heapq.heappush(pending, (avail, i, x, int(y_obs), int(y)))

    elapsed = time.perf_counter() - loop_start
    peak_mb = None
    if track_memory:
        peak_mb = tracemalloc.get_traced_memory()[1] / 2**20
        tracemalloc.stop()

    records = pd.DataFrame(
        {
            ID_COL: ids.to_numpy(),
            TIME_COL: times.to_numpy(),
            LABEL_COL: data[LABEL_COL].to_numpy().astype(int),
            "score": scores,
            "latency_ms": latency_ms,
            "labels_seen": labels_seen,
            "fraud_labels_seen": fraud_seen,
        }
    )
    if CARD_COL in data:
        records[CARD_COL] = data[CARD_COL].to_numpy()
    # Parity tracking (protocol, Section 2.1) and cost totals.
    records.attrs.update(
        elapsed_s=elapsed,
        update_s=update_s,
        peak_memory_mb=peak_mb,
        labels_learned=n_labels,
        fraud_labels_learned=n_fraud,
        noisy_labels_learned=n_noisy,
    )
    return records


def chunk_index(records: pd.DataFrame, chunk: pd.Timedelta,
                origin: pd.Timestamp | None = None) -> pd.Series:
    """Start time of the chunk each transaction falls in."""
    t = records[TIME_COL]
    origin = t.min() if origin is None else origin
    n = ((t - origin) // chunk).astype(int)
    return (origin + n * chunk).rename("chunk")


def iter_chunks(records: pd.DataFrame, chunk: pd.Timedelta, drop_partial: bool = True,
                min_fraction: float = 0.5):
    """Yield (chunk start, rows) in time order.

    Chunks start at the first transaction, so only the last one can be cut
    short by the end of the segment (e.g. 2 hours of a 1-day chunk). With
    drop_partial it is left out when its transactions span less than
    `min_fraction` of the chunk length. The test is on time, not on row
    count, so a full but quiet chunk is kept.
    """
    groups = list(records.groupby(chunk_index(records, chunk), sort=True))
    if drop_partial and len(groups) > 1:
        start, last = groups[-1]
        if last[TIME_COL].max() - start < min_fraction * chunk:
            groups = groups[:-1]
    return groups


MIN_K = 10
MAX_INFORMATIVE_RATE = 0.5


def alert_budget(prefix_fraud_rate: float, chunk_size: int, alpha: float = 1.0) -> int:
    """k = alpha * prefix fraud rate * chunk size, at least 1."""
    return max(1, round(alpha * prefix_fraud_rate * chunk_size))


def expected_hits_at_k(scores: np.ndarray, labels: np.ndarray, k: int) -> tuple[float, int]:
    """Expected frauds among the top k under a random tie-break, and the
    number of transactions tied at the k-th score."""
    # A NaN score would never compare equal to the cut; rank it last.
    scores = np.nan_to_num(np.asarray(scores, dtype=float), nan=-np.inf)
    k = min(k, len(scores))
    if k == 0:
        return 0.0, 0
    cut = np.partition(scores, len(scores) - k)[len(scores) - k]
    above = scores > cut
    at = scores == cut
    n_at = int(at.sum())
    hits = labels[above].sum() + (k - above.sum()) * labels[at].sum() / n_at
    return float(hits), n_at


def precision_recall_at_k(records: pd.DataFrame, chunk: pd.Timedelta,
                          prefix_fraud_rate: float, alpha: float = 1.0,
                          drop_partial: bool = True, min_k: int = MIN_K,
                          max_rate: float = MAX_INFORMATIVE_RATE) -> pd.DataFrame:
    """Per chunk: Pr@k (share of fraud among the k highest scores) and
    Recall@k (share of the chunk's frauds caught in the top k).

    Scores tied at the k-th place are broken at random in expectation:
    the slots left after the strictly higher scores are filled with the
    tied group's fraud rate, so row order never changes the result.
    `tied` counts the transactions sharing the k-th score.

    Also: `fraud_rate` of the chunk, `lift` = precision / fraud_rate
    (expected value under random ranking is 1; NaN without frauds) and
    `informative` = k >= min_k and fraud_rate <= max_rate (see module
    docstring, SENSITIVITY). Every daily PaySim chunk is informative."""
    rows = {}
    for start, g in iter_chunks(records, chunk, drop_partial):
        k = alert_budget(prefix_fraud_rate, len(g), alpha)
        hits, tied = expected_hits_at_k(g["score"].to_numpy(), g[LABEL_COL].to_numpy(), k)
        n_fraud = int(g[LABEL_COL].sum())
        rate = n_fraud / len(g)
        rows[start] = {
            "n": len(g),
            "n_fraud": n_fraud,
            "fraud_rate": rate,
            "k": k,
            "tied": tied,
            "precision": hits / k,
            "recall": hits / n_fraud if n_fraud else np.nan,
            "lift": hits / k / rate if n_fraud else np.nan,
            "informative": bool(k >= min_k and rate <= max_rate),
            "labels_seen": int(g["labels_seen"].iat[-1]) if "labels_seen" in g else np.nan,
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def threshold_metrics(records: pd.DataFrame, chunk: pd.Timedelta,
                      prefix_fraud_rate: float, alpha: float = 1.0,
                      drop_partial: bool = True) -> pd.DataFrame:
    """Per chunk: precision, recall and F1 at a threshold equal to the
    previous chunk's score quantile that matches the alert budget.
    The first chunk has no previous chunk and is left out."""
    rows = {}
    prev = None
    for start, g in iter_chunks(records, chunk, drop_partial):
        if prev is not None:
            k_prev = alert_budget(prefix_fraud_rate, len(prev), alpha)
            thr = np.quantile(prev["score"], 1 - k_prev / len(prev))
            # Scores equal to the threshold alert with the probability that
            # gives k_prev alerts on the previous chunk (random tie-break).
            prev_above = int((prev["score"] > thr).sum())
            prev_at = int((prev["score"] == thr).sum())
            q = min(1.0, max(0.0, (k_prev - prev_above) / prev_at)) if prev_at else 0.0
            weight = (g["score"] > thr) + q * (g["score"] == thr)
            y = g[LABEL_COL] == 1
            alerts = float(weight.sum())
            tp = float(weight[y].sum())
            precision = tp / alerts if alerts else 0.0
            recall = tp / y.sum() if y.sum() else np.nan
            f1 = (2 * precision * recall / (precision + recall)
                  if recall == recall and precision + recall > 0 else 0.0)
            rows[start] = {"threshold": thr, "alerts": alerts,
                           "precision": precision, "recall": recall, "f1": f1}
        prev = g
    return pd.DataFrame.from_dict(rows, orient="index")


def windowed_pr_auc(records: pd.DataFrame, chunk: pd.Timedelta,
                    min_frauds: int = 30, drop_partial: bool = True) -> pd.DataFrame:
    """AUC-PR per window. Consecutive chunks are merged until a window has
    at least `min_frauds` frauds; a short tail is dropped."""
    rows = []
    buf: list[pd.DataFrame] = []
    for start, g in iter_chunks(records, chunk, drop_partial):
        buf.append(g)
        w = pd.concat(buf)
        n_fraud = int(w[LABEL_COL].sum())
        if n_fraud >= min_frauds:
            rows.append({"start": buf[0][TIME_COL].min(), "end": w[TIME_COL].max(),
                         "n": len(w), "n_fraud": n_fraud,
                         "pr_auc": average_precision_score(w[LABEL_COL], w["score"])})
            buf = []
    return pd.DataFrame(rows)


MIN_CI_CHUNKS = 10


def day_groups(index, origin: pd.Timestamp | None = None) -> np.ndarray:
    """Day number of each chunk start, counted from `origin` (default: the
    first start). Used to bootstrap sub-day chunks by whole days: after
    non-informative chunks are dropped a day can hold 2, 3 or 4 chunks, so
    a fixed number of consecutive chunks would not be one day."""
    t = pd.to_datetime(pd.Index(index))
    origin = t.min() if origin is None else pd.Timestamp(origin)
    return np.asarray((t - origin) // pd.Timedelta(days=1), dtype=int)


def block_bootstrap_ci(values, block_len: int | None = None, n_boot: int = 2000,
                       level: float = 0.95, seed: int = 0,
                       groups=None) -> tuple[float, float, float]:
    """Mean and moving-block bootstrap CI of a series of per-chunk values.

    Blocks of consecutive chunks keep their time dependence. For a paired
    comparison pass the per-chunk differences (online - batch).
    block_len defaults to round(n ** (1/3)).

    groups (optional, aligned with values, non-decreasing, e.g. day_groups):
    resample whole groups instead of single chunks. A block is then
    block_len consecutive groups (default round(n_groups ** (1/3))), and
    each resample's mean is over all chunks in its groups. Days missing
    from `groups` (no chunk left) are simply not drawn. Reliability then
    depends on the number of groups, not chunks: 23 six-hour chunks over 8
    days are 8 resampling units.

    With fewer than MIN_CI_CHUNKS values there are too few distinct block
    resamples for a meaningful interval (4 chunks with blocks of 2 give
    only 3 blocks), so a warning is raised and the CI should not be
    reported; summarize() marks it with ci_reliable = False.
    """
    v = pd.Series(np.asarray(values, dtype=float))
    g = None if groups is None else pd.Series(np.asarray(groups))
    keep = v.notna().to_numpy()
    x = v.to_numpy()[keep]
    n = len(x)
    if n == 0:
        return (np.nan, np.nan, np.nan)
    units = n if groups is None else len(pd.unique(np.asarray(groups)[keep]))
    if units < MIN_CI_CHUNKS:
        warnings.warn(f"bootstrap CI from only {units} resampling units (chunks or days) "
                      f"is not reliable (need {MIN_CI_CHUNKS})", stacklevel=2)
    rng = np.random.default_rng(seed)
    tail = (1 - level) / 2
    if g is not None:
        gk = g.to_numpy()[keep]
        labels = pd.unique(gk)
        sums = np.array([x[gk == lab].sum() for lab in labels])
        counts = np.array([(gk == lab).sum() for lab in labels], dtype=float)
        m = len(labels)
        b = min(block_len or max(1, round(m ** (1 / 3))), m)
        n_blocks = math.ceil(m / b)
        starts = rng.integers(0, m - b + 1, size=(n_boot, n_blocks))
        idx = (starts[:, :, None] + np.arange(b)).reshape(n_boot, -1)[:, :m]
        means = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
        return (float(x.mean()), float(np.quantile(means, tail)), float(np.quantile(means, 1 - tail)))
    b = min(block_len or max(1, round(n ** (1 / 3))), n)
    n_blocks = math.ceil(n / b)
    starts = rng.integers(0, n - b + 1, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(b)).reshape(n_boot, -1)[:, :n]
    means = x[idx].mean(axis=1)
    return (float(x.mean()), float(np.quantile(means, tail)), float(np.quantile(means, 1 - tail)))


def cost_summary(records: pd.DataFrame) -> dict:
    """Latency percentiles, total update time, throughput and peak memory."""
    lat = records["latency_ms"].to_numpy()
    elapsed = records.attrs.get("elapsed_s")
    return {
        "latency_p50_ms": float(np.percentile(lat, 50)),
        "latency_p95_ms": float(np.percentile(lat, 95)),
        "latency_p99_ms": float(np.percentile(lat, 99)),
        "update_time_s": records.attrs.get("update_s"),
        # Over the whole loop (scoring + learning).
        "throughput_tx_per_s": len(records) / elapsed if elapsed else float("nan"),
        "peak_memory_mb": records.attrs.get("peak_memory_mb"),
    }


def summarize(records: pd.DataFrame, chunk: pd.Timedelta, prefix_fraud_rate: float,
              alpha: float = 1.0, min_frauds: int = 30, drop_partial: bool = True) -> dict:
    """Headline numbers for one run. Pass only the segment to report
    (e.g. the suffix) and the fraud rate measured on the prefix."""
    prk = precision_recall_at_k(records, chunk, prefix_fraud_rate, alpha, drop_partial)
    thr = threshold_metrics(records, chunk, prefix_fraud_rate, alpha, drop_partial)
    auc = windowed_pr_auc(records, chunk, min_frauds, drop_partial)
    info = prk[prk["informative"]] if len(prk) else prk
    out = {"n_transactions": len(records), "fraud_rate": float(records[LABEL_COL].mean()),
           "n_chunks": len(prk), "n_informative": len(info),
           # Sub-day CIs resample whole days, so count days, not chunks.
           "ci_reliable": (len(prk) if chunk >= pd.Timedelta(days=1) else
                           len(np.unique(day_groups(prk.index, records[TIME_COL].min())))
                           if len(prk) else 0) >= MIN_CI_CHUNKS,
           "tied_at_k": int(prk["tied"].max()) if len(prk) else 0}
    sub_day = chunk < pd.Timedelta(days=1)
    for name, series in [("precision@k", prk["precision"]), ("recall@k", prk["recall"]),
                         ("lift@k", info["lift"] if len(info) else []),
                         ("pr_auc", auc["pr_auc"] if len(auc) else [])]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # reported once via ci_reliable
            groups = day_groups(series.index, records[TIME_COL].min()) if (
                sub_day and len(series)) else None
            mean, lo, hi = block_bootstrap_ci(series, groups=groups)
        out[name], out[f"{name}_ci_low"], out[f"{name}_ci_high"] = mean, lo, hi
    for name in ["precision", "recall", "f1"]:
        out[f"threshold_{name}"] = float(thr[name].mean()) if len(thr) else float("nan")
    out.update(cost_summary(records))
    out.update({k: records.attrs.get(k) for k in
                ["labels_learned", "fraud_labels_learned", "noisy_labels_learned"]})
    return out


def holm(pvalues) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values, in the input order."""
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adjusted[i] = running
    return adjusted


def paired_comparison(a: pd.Series, b: pd.Series, margin: float, by_day: bool = False,
                      origin: pd.Timestamp | None = None, **ci_kwargs) -> dict:
    """Compare two models on the same chunks (protocol, Section 5).

    a, b: per-chunk metric (e.g. Pr@k) indexed by chunk start, higher is
    better; a is the candidate (online), b the reference (batch).
    Returns the mean difference a - b with its block-bootstrap CI, the
    two-sided Wilcoxon signed-rank p-value over chunks, and whether a is
    non-inferior to b: the lower CI bound of a - b is above -margin.
    Apply holm() to the p-values of all comparisons in a table.
    by_day: bootstrap whole days of chunks (use for sub-day chunks); days
    are counted from `origin`, by default the first chunk start.
    """
    from scipy.stats import wilcoxon

    pair = pd.concat({"a": a, "b": b}, axis=1, join="inner").dropna().sort_index()
    diff = pair["a"] - pair["b"]
    units = len(diff)
    if by_day and len(diff):
        ci_kwargs["groups"] = day_groups(diff.index, origin)
        units = len(np.unique(ci_kwargs["groups"]))
    mean, lo, hi = block_bootstrap_ci(diff, **ci_kwargs)
    p = float(wilcoxon(diff).pvalue) if (diff != 0).any() else 1.0
    return {"n_chunks": len(diff), "n_units": units, "mean_diff": mean, "ci_low": lo,
            "ci_high": hi, "p_wilcoxon": p, "non_inferior": bool(lo > -margin),
            "ci_reliable": units >= MIN_CI_CHUNKS}


def protocol_margin(batch_dev: pd.Series, static_dev: pd.Series, by_day: bool = False,
                    origin: pd.Timestamp | None = None, **ci_kwargs) -> dict:
    """Non-inferiority margin delta from dev (protocol, Eq. 1).

    batch_dev, static_dev: per-chunk metric of the reference batch and the
    static model on the dev chunks. M1 = lower 95% bound of batch - static;
    delta = 0.5 * M1, or 0.10 * mean batch metric when M1 <= 0. The same
    rule is applied to whatever metric and chunk length is passed, so the
    6-hour sensitivity run derives its own delta on its own dev chunks.
    """
    pair = pd.concat({"b": batch_dev, "s": static_dev}, axis=1, join="inner").dropna().sort_index()
    if by_day and len(pair):
        ci_kwargs["groups"] = day_groups(pair.index, origin)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, m1, _ = block_bootstrap_ci(pair["b"] - pair["s"], **ci_kwargs)
    fallback = not m1 > 0
    delta = 0.10 * float(pair["b"].mean()) if fallback else 0.5 * m1
    return {"delta": delta, "m1": m1, "fallback": fallback, "n_chunks": len(pair)}


def chunk_metric(records: pd.DataFrame, chunk: pd.Timedelta, prefix_fraud_rate: float,
                 metric: str = "precision", informative_only: bool | None = None,
                 alpha: float = 1.0) -> pd.Series:
    """One per-chunk metric column of precision_recall_at_k, indexed by
    chunk start. informative_only defaults to True for sub-day chunks."""
    prk = precision_recall_at_k(records, chunk, prefix_fraud_rate, alpha)
    if informative_only is None:
        informative_only = chunk < pd.Timedelta(days=1)
    if informative_only:
        prk = prk[prk["informative"]]
    return prk[metric]


def compare_at_chunk(a: pd.DataFrame, b: pd.DataFrame, chunk: pd.Timedelta,
                     prefix_fraud_rate: float, margin: float, metric: str = "precision",
                     informative_only: bool | None = None, alpha: float = 1.0) -> dict:
    """paired_comparison of two models' records (a = online, b = batch) on
    the same segment, scored with `chunk`. Sub-day chunks keep only
    informative chunks and are bootstrapped by whole days (counted from
    the segment start, so a day matches a 1-day chunk)."""
    kw = dict(metric=metric, informative_only=informative_only, alpha=alpha)
    out = paired_comparison(chunk_metric(a, chunk, prefix_fraud_rate, **kw),
                            chunk_metric(b, chunk, prefix_fraud_rate, **kw),
                            margin, by_day=chunk < pd.Timedelta(days=1),
                            origin=min(a[TIME_COL].min(), b[TIME_COL].min()))
    return {"chunk_h": chunk / pd.Timedelta(hours=1), "metric": metric, "margin": margin, **out}
