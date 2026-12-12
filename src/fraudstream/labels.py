"""Delayed labels and data splits from Experimental Protocol v2.

Label arrival (protocol, Table 2), with D the confirmation period:

- genuine: label arrives at t + D, labelled genuine;
- reported fraud: label arrives at t + d, d ~ log-normal with median
  0.3 * D and sigma 1.41, capped at D, labelled fraud;
- unreported fraud (default 5% of frauds): label arrives at t + D,
  labelled genuine. This is label noise the model learns from, while
  evaluation always uses the true label.

With D = 7 days about 30% of fraud labels arrive within 1 day and 80%
within 7 days.

Splits (protocol, Section 4): cut-offs at 20% and 50% of the rows, mapped
to time. 0-20% trains tuning candidates, 20-50% is dev, 50-100% is the
locked suffix. Batch models only train on rows whose labels have matured.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TIME_COL = "TX_DATETIME"
LABEL_COL = "TX_FRAUD"
AVAILABLE_COL = "LABEL_AVAILABLE_AT"
OBSERVED_COL = "OBSERVED_LABEL"

FRAUD_MEDIAN_FACTOR = 0.3
FRAUD_SIGMA = 1.41
UNREPORTED_RATE = 0.05


def add_protocol_labels(df: pd.DataFrame, delay: pd.Timedelta,
                        unreported_rate: float = UNREPORTED_RATE,
                        median_factor: float = FRAUD_MEDIAN_FACTOR,
                        sigma: float = FRAUD_SIGMA, seed: int = 0) -> pd.DataFrame:
    """Add LABEL_AVAILABLE_AT and OBSERVED_LABEL following the protocol.

    delay: the confirmation period D.
    """
    df = df.copy()
    rng = np.random.default_rng(seed)
    y = df[LABEL_COL].to_numpy().astype(int)
    n = len(df)
    d_days = delay / pd.Timedelta(days=1)

    fraud_delay = np.minimum(
        rng.lognormal(mean=np.log(median_factor * d_days), sigma=sigma, size=n), d_days
    )
    unreported = (y == 1) & (rng.random(n) < unreported_rate)
    reported = (y == 1) & ~unreported

    # A float day round trip can move an exact hourly deadline past the
    # next prediction (e.g. 28 h + 2 ns). Keep all capped draws at D too.
    offsets_ns = np.full(n, delay.value, dtype=np.int64)
    early = reported & (fraud_delay < d_days)
    early_ns = pd.to_timedelta(fraud_delay[early], unit="D").as_unit("ns").asi8
    offsets_ns[early] = np.minimum(early_ns, delay.value)
    df[AVAILABLE_COL] = df[TIME_COL] + pd.to_timedelta(offsets_ns, unit="ns")
    df[OBSERVED_COL] = reported.astype(int)
    return df


@dataclass(frozen=True)
class Splits:
    """Protocol cut-off times: tuning ends at t20, dev ends at t0."""

    start: pd.Timestamp
    t20: pd.Timestamp
    t0: pd.Timestamp
    end: pd.Timestamp


def protocol_splits(df: pd.DataFrame, tuning: float = 0.2, prefix: float = 0.5) -> Splits:
    """Cut-offs by row count, mapped to time via the timestamps."""
    times = df[TIME_COL].sort_values(kind="stable").reset_index(drop=True)
    n = len(times)
    return Splits(
        start=times.iat[0],
        t20=times.iat[int(n * tuning)],
        t0=times.iat[int(n * prefix)],
        end=times.iat[-1],
    )


def protocol_delay(df: pd.DataFrame, factor: float = 0.12,
                   unit: pd.Timedelta = pd.Timedelta(hours=1)) -> pd.Timedelta:
    """Confirmation period D = factor * length of the 50% prefix, rounded to
    `unit` (protocol, Section 2). Call it on the data actually used, e.g.
    PaySim after tail trimming."""
    s = protocol_splits(df)
    return max(unit, ((s.t0 - s.start) * factor).round(unit))


def segment(df: pd.DataFrame, splits: Splits, name: str) -> pd.DataFrame:
    """Rows of one segment: 'tuning' [start, t20), 'dev' [t20, t0),
    'prefix' [start, t0) or 'suffix' [t0, end]."""
    t = df[TIME_COL]
    masks = {
        "tuning": t < splits.t20,
        "dev": (t >= splits.t20) & (t < splits.t0),
        "prefix": t < splits.t0,
        "suffix": t >= splits.t0,
    }
    return df[masks[name]]


def matured(df: pd.DataFrame, cutoff: pd.Timestamp, delay: pd.Timedelta) -> pd.DataFrame:
    """Rows a batch model may train on at `cutoff`: transactions before
    cutoff - D, whose labels have all arrived (protocol, Section 2.1)."""
    return df[df[TIME_COL] < cutoff - delay]
