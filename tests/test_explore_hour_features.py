"""Run from repo root: pytest -q tests/test_explore_hour_features.py"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts")]
import explore_hour_features as e  # noqa: E402


def fake_load(_):
    times = pd.date_range("2020-01-01 00:00", periods=48, freq="h")
    df = pd.DataFrame({"TX_DATETIME": times, "hour_of_day": times.hour, "TX_AMOUNT": 1.0,
                       "is_transfer": 0, "TX_FRAUD": 0})
    splits = SimpleNamespace(t0=pd.Timestamp("2020-01-02 00:00"))
    return df, None, pd.Timedelta(hours=1), splits, 0.1


def test_hour_features(monkeypatch):
    monkeypatch.setattr(e.h1, "load", fake_load)
    df, *_ = e.load("x")
    night = df.loc[df.is_night == 1, "hour_of_day"].unique()
    assert sorted(night) == [0, 1, 2, 3, 4, 5, 6, 7, 8, 21, 22, 23]
    assert np.allclose(df.hour_sin**2 + df.hour_cos**2, 1)
    # 23h and 0h are neighbours on the circle.
    a, b = df[df.hour_of_day == 23].iloc[0], df[df.hour_of_day == 0].iloc[0]
    assert np.hypot(a.hour_sin - b.hour_sin, a.hour_cos - b.hour_cos) < 0.3


def test_online_stream_never_contains_suffix(monkeypatch):
    monkeypatch.setattr(e.h1, "load", fake_load)
    e._init("x")
    assert e._G["df"]["TX_DATETIME"].max() < pd.Timestamp("2020-01-02 00:00")
    assert len(e._G["df"]) == 24
