"""Guards and the dev objective shared by tuning and controlled reruns.

Protocol v2, Section 4: tuning and every selection use only the 50% prefix
(train 0-20%, dev 20-50%). The suffix (50-100%) is locked and evaluated
once with fixed configurations. `assert_no_suffix` makes that a hard
error instead of a convention (advisor feedback 2026-11-09: say in which
stage tuning happens).
"""

from __future__ import annotations

import pandas as pd

from .evaluation import TIME_COL, precision_recall_at_k, prequential
from .labels import Splits, segment


def assert_no_suffix(frame: pd.DataFrame, splits: Splits, what: str = "tuning data") -> None:
    """Raise if `frame` holds any transaction at or after t0 (the suffix)."""
    if len(frame) and (pd.to_datetime(frame[TIME_COL]) >= splits.t0).any():
        n = int((pd.to_datetime(frame[TIME_COL]) >= splits.t0).sum())
        raise ValueError(f"{what} contains {n} suffix rows (time >= t0 = {splits.t0}); "
                         "tuning and selection may only use the 0-50% prefix")


def dev_chunks(prefix: pd.DataFrame, model, features, splits: Splits, chunk: pd.Timedelta,
               prefix_fraud_rate: float, alpha: float = 1.0):
    """Run the prequential loop over the prefix and score dev per chunk,
    exactly as tune_hat.py's objective (drop_partial=True, tie-aware Pr@k).
    Returns (per-chunk table, records). The objective is
    chunks["precision"].mean()."""
    assert_no_suffix(prefix, splits, "prefix passed to the dev objective")
    records = prequential(prefix, model, features)
    dev = segment(records, splits, "dev")
    assert_no_suffix(dev, splits, "dev records")
    chunks = precision_recall_at_k(dev, chunk, prefix_fraud_rate, alpha=alpha, drop_partial=True)
    if chunks.empty:
        raise ValueError("no dev chunks; use more data")
    return chunks, records
