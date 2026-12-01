"""Protocol v2 XGBoost baselines: static, expanding, sliding.

Dev is a separate model-selection pass. Suffix is a locked final pass:
call with segment_name="suffix" only after selecting params on dev.
Training uses OBSERVED_LABEL and strictly TX_DATETIME < cutoff - D.
"""
from __future__ import annotations

import time
from typing import Callable, Mapping

import numpy as np
import pandas as pd

from .labels import (
    TIME_COL, LABEL_COL, OBSERVED_COL, AVAILABLE_COL,
    Splits, matured, segment,
)

MODES = ("static", "expanding", "sliding")
ID_COL = "TRANSACTION_ID"


def xgb_records(
    df: pd.DataFrame,
    features: list[str],
    splits: Splits,
    delay: pd.Timedelta,
    seed: int,
    mode: str,
    segment_name: str,
    params: Mapping | None = None,
    retrain_every: pd.Timedelta = pd.Timedelta(days=1),
    model_factory: Callable | None = None,
) -> pd.DataFrame:
    """Score dev or suffix without lookahead; returns prequential-compatible records.

    At t20 (dev) or t0 (suffix), fit a fresh model. Static never refits
    inside the selected segment. Expanding/sliding refit at every
    nonempty retrain_every boundary in BOTH dev and suffix (information
    parity with online learners, advisor feedback 2026-11-19), always on
    OBSERVED_LABEL of rows strictly before cutoff - D. Sliding duration is
    the matured span at the segment's first fit: t20-D-start on dev,
    t0-D-start on suffix (on dev, t0-D-start would never drop any row,
    making Sliding identical to Expanding).

    model_factory is injectable for deterministic lightweight tests. It must
    accept **XGBClassifier-like constructor arguments and return an estimator
    with fit(X,y), predict_proba(X), classes_.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if segment_name not in ("dev", "suffix"):
        raise ValueError("segment_name must be 'dev' or 'suffix'")
    if not features or len(set(features)) != len(features):
        raise ValueError("features must be nonempty and unique")
    if any(f in (LABEL_COL, OBSERVED_COL, AVAILABLE_COL, TIME_COL) for f in features):
        raise ValueError("target/label availability/time cannot be model features")
    required = set(features) | {TIME_COL, LABEL_COL, OBSERVED_COL}
    if missing := required - set(df.columns):
        raise ValueError(f"missing columns: {sorted(missing)}")
    if delay <= pd.Timedelta(0) or retrain_every <= pd.Timedelta(0):
        raise ValueError("delay and retrain_every must be positive")
    if segment_name == "dev" and (df[TIME_COL] >= splits.t0).any():
        # Caller must supply only prefix data for model selection.
        raise ValueError("dev tuning input contains suffix rows; pass df before t0")
    if segment_name == "suffix" and not (df[TIME_COL] >= splits.t0).any():
        raise ValueError("suffix evaluation input has no suffix rows")

    part = segment(df, splits, segment_name).sort_values(TIME_COL, kind="stable")
    if part.empty:
        raise ValueError(f"no {segment_name} rows")
    start = splits.t20 if segment_name == "dev" else splits.t0
    sliding_span = start - delay - splits.start
    if mode == "sliding" and sliding_span <= pd.Timedelta(0):
        raise ValueError("matured-at-first-fit sliding window has nonpositive duration")

    if model_factory is None:
        from xgboost import XGBClassifier
        model_factory = XGBClassifier
    settings = dict(objective="binary:logistic", tree_method="hist",
                    random_state=seed, n_jobs=1)
    if params:
        # Explicit params may not override reproducibility settings.
        forbidden = set(params) & {"random_state", "n_jobs"}
        if forbidden:
            raise ValueError(f"params must not override {sorted(forbidden)}")
        settings.update(params)

    began = time.perf_counter()
    update_s = 0.0
    rows = []
    training_log = []
    last_train = None
    estimator = None
    constant_score = None

    # Score each segment's transactions under the model valid at that time.
    groups = part.groupby((part[TIME_COL] - start) // retrain_every, sort=True)
    for group_id, window in groups:
        boundary = start + int(group_id) * retrain_every
        cutoffs = [start] if last_train is None else []
        if mode != "static" and boundary != start:
            cutoffs.append(boundary)
        for cutoff in cutoffs:
            train = matured(df, cutoff, delay)
            if mode == "sliding":
                train = train[train[TIME_COL] >= cutoff - delay - sliding_span]
            if segment_name == "dev" and (train[TIME_COL] >= splits.t0).any():
                raise AssertionError("suffix leakage")
            if len(train) and (train[TIME_COL] >= cutoff - delay).any():
                raise AssertionError("unmatured labels in training")
            y = train[OBSERVED_COL].astype(int)
            t_fit = time.perf_counter()
            if y.nunique() < 2:
                estimator = None
                constant_score = float(y.iloc[0]) if len(y) else 0.0
            else:
                estimator = model_factory(**settings)
                estimator.fit(train[features], y)
                constant_score = None
            fit_s = time.perf_counter() - t_fit
            update_s += fit_s
            last_train = cutoff
            training_log.append({
                "cutoff": cutoff,
                "max_train_time_exclusive": cutoff - delay,
                "window_start_inclusive": cutoff - delay - sliding_span if mode == "sliding" else splits.start,
                "n_train": len(train),
                "fraud_labels_train": int(y.sum()),
                "noisy_labels_train": int((train[OBSERVED_COL] != train[LABEL_COL]).sum()),
                "fit_s": fit_s,
            })

        # Vectorized prediction per retraining window. latency_ms is an
        # amortized per-transaction average, NOT individual prediction p99.
        t_score = time.perf_counter()
        if estimator is None:
            scores = np.full(len(window), constant_score, dtype=float)
        else:
            probabilities = estimator.predict_proba(window[features])
            classes = np.asarray(estimator.classes_)
            matches = np.flatnonzero(classes == 1)
            if len(matches) != 1:
                raise ValueError("estimator classes_ lacks fraud class 1")
            scores = np.asarray(probabilities[:, matches[0]], dtype=float)
        per_item_ms = (time.perf_counter() - t_score) * 1000 / len(window)
        latencies = np.full(len(window), per_item_ms, dtype=float)
        scored = window[[TIME_COL, LABEL_COL]].copy()
        scored[ID_COL] = window[ID_COL].to_numpy() if ID_COL in window else window.index.to_numpy()
        scored["score"] = scores
        scored["latency_ms"] = latencies
        # For batch, these counts describe the training snapshot, not online updates.
        scored["labels_seen"] = training_log[-1]["n_train"]
        scored["fraud_labels_seen"] = training_log[-1]["fraud_labels_train"]
        rows.append(scored[[ID_COL, TIME_COL, LABEL_COL, "score",
                            "latency_ms", "labels_seen", "fraud_labels_seen"]])

    result = pd.concat(rows, ignore_index=True)
    result.attrs.update(
        elapsed_s=time.perf_counter() - began,
        update_s=update_s,
        labels_learned=training_log[-1]["n_train"],
        fraud_labels_learned=training_log[-1]["fraud_labels_train"],
        noisy_labels_learned=training_log[-1]["noisy_labels_train"],
        peak_memory_mb=None,
        training_log=training_log,
        n_fits=len(training_log),
        cost_scope=f"{segment_name}_only",
        latency_method="amortized_batch_prediction",
    )
    return result
