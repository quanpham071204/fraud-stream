"""Loaders for the protocol's benchmark datasets.

Download the CSV files yourself into data/ (they are not committed):
- ULB: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud (creditcard.csv)
- PaySim: https://www.kaggle.com/datasets/ealaxi/paysim1

Each loader returns transactions in the common format (TRANSACTION_ID,
TX_DATETIME, TX_AMOUNT, TX_FRAUD, plus features), sorted by time, and the
list of feature columns. Settings per dataset follow protocol Table 3.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import pandas as pd

ORIGIN = pd.Timestamp("2020-01-01")
PAYSIM_FEATURES = ["TX_AMOUNT", "is_transfer", "hour_of_day"]


@dataclass(frozen=True)
class DatasetConfig:
    delay: pd.Timedelta          # confirmation period D on the untrimmed data;
                                 # after trimming use labels.protocol_delay(df)
    chunk: pd.Timedelta          # evaluation chunk
    retrain_every: pd.Timedelta  # batch retraining schedule
    # Shorter evaluation chunks for sensitivity analysis only; `chunk`
    # stays the primary protocol and decides H1. Retraining is unchanged.
    sensitivity_chunks: tuple[pd.Timedelta, ...] = ()


CONFIGS = {
    "ulb": DatasetConfig(pd.Timedelta(hours=3), pd.Timedelta(hours=3), pd.Timedelta(hours=3)),
    # PaySim: 1-day chunks are primary (8 in the trimmed suffix); 6-hour
    # chunks (~33) are a sensitivity check (advisor, 2026-11-02).
    "paysim": DatasetConfig(pd.Timedelta(hours=48), pd.Timedelta(days=1), pd.Timedelta(days=1),
                            sensitivity_chunks=(pd.Timedelta(hours=6),)),
}


def select_features(features: list[str], drop: Iterable[str] = ()) -> list[str]:
    """Feature list without the columns in `drop`, order kept (ablation,
    e.g. drop=["hour_of_day"] on PaySim). Unknown names and an empty
    result are errors, so a typo cannot silently run the full feature set."""
    drop = [d for d in drop if d]
    unknown = sorted(set(drop) - set(features))
    if unknown:
        raise ValueError(f"unknown features to drop: {unknown}; available: {features}")
    kept = [f for f in features if f not in set(drop)]
    if not kept:
        raise ValueError("dropping every feature leaves nothing to learn from")
    return kept


def load_ulb(path: str = "data/creditcard.csv") -> tuple[pd.DataFrame, list[str]]:
    """ULB: 2 days, Time in seconds, PCA features V1-V28. No card id."""
    raw = pd.read_csv(path)
    features = [f"V{i}" for i in range(1, 29)] + ["Amount"]
    df = raw[features].copy()
    df.insert(0, "TRANSACTION_ID", range(len(df)))
    df.insert(1, "TX_DATETIME", ORIGIN + pd.to_timedelta(raw["Time"], unit="s"))
    df["TX_AMOUNT"] = raw["Amount"]
    df["TX_FRAUD"] = raw["Class"].astype(int)
    return df.sort_values("TX_DATETIME", kind="stable").reset_index(drop=True), features


def trim_tail_step(steps: pd.Series, window: int = 24, head: int = 168,
                   ratio: float = 0.25) -> int | None:
    """First step after which the rolling `window`-step volume stays below
    `ratio` of the mean volume over the first `head` steps (protocol,
    Table 3 note a). None if the volume never drops for good."""
    volume = steps.value_counts().sort_index()
    volume = volume.reindex(range(int(volume.index.min()), int(volume.index.max()) + 1),
                            fill_value=0)
    baseline = volume.iloc[:head].mean()
    low = volume.rolling(window, min_periods=1).mean() < ratio * baseline
    # Last step that is not low; the tail starts right after it.
    high_steps = low.index[~low.to_numpy()]
    if len(high_steps) == 0 or high_steps[-1] == volume.index[-1]:
        return None
    return int(high_steps[-1]) + 1


def load_paysim(path: str = "data/paysim.csv", trim_tail: bool = True
                ) -> tuple[pd.DataFrame, list[str]]:
    """PaySim: 744 hourly steps. Preprocessing from protocol Table 3 note a:
    keep TRANSFER and CASH_OUT, drop isFlaggedFraud and the 4 balance
    columns, optionally trim the low-volume tail."""
    raw = pd.read_csv(path)
    raw = raw[raw["type"].isin(["TRANSFER", "CASH_OUT"])]
    raw = raw.drop(columns=["isFlaggedFraud", "oldbalanceOrg", "newbalanceOrig",
                            "oldbalanceDest", "newbalanceDest"])
    if trim_tail:
        cut = trim_tail_step(raw["step"])
        if cut is not None:
            raw = raw[raw["step"] < cut]

    df = pd.DataFrame({
        "TRANSACTION_ID": raw.index,
        "TX_DATETIME": ORIGIN + pd.to_timedelta(raw["step"], unit="h"),
        "CUSTOMER_ID": raw["nameOrig"],
        "TX_AMOUNT": raw["amount"],
        "TX_FRAUD": raw["isFraud"].astype(int),
        "is_transfer": (raw["type"] == "TRANSFER").astype(int),
        "hour_of_day": raw["step"] % 24,
    })
    features = list(PAYSIM_FEATURES)
    return df.sort_values("TX_DATETIME", kind="stable").reset_index(drop=True), features
