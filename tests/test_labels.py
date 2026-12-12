import numpy as np
import pandas as pd
import pytest

from fraudstream.labels import add_protocol_labels, matured, protocol_delay, protocol_splits, segment

D = pd.Timedelta(days=7)


@pytest.fixture(scope="module")
def stream():
    rng = np.random.default_rng(0)
    n = 200_000
    t = pd.Timestamp("2026-01-01") + pd.to_timedelta(np.sort(rng.integers(0, 100 * 86400, n)), unit="s")
    df = pd.DataFrame({"TX_DATETIME": t, "TX_FRAUD": (rng.random(n) < 0.05).astype(int)})
    return add_protocol_labels(df, D)


def test_genuine_labels_arrive_after_d(stream):
    g = stream[stream.TX_FRAUD == 0]
    assert ((g.LABEL_AVAILABLE_AT - g.TX_DATETIME) == D).all()
    assert (g.OBSERVED_LABEL == 0).all()


@pytest.mark.parametrize(
    "delay",
    [pd.Timedelta(hours=h) for h in (1, 14, 28, 56)]
    + [pd.Timedelta(hours=7, minutes=13, nanoseconds=17)],
    ids=["1h", "14h", "28h", "56h", "fractional"],
)
def test_exact_deadlines_and_legacy_observed_labels(delay):
    y = np.tile([0, 1], 512)
    times = pd.date_range("2020-01-01", periods=len(y), freq="h", unit="ns")
    df = pd.DataFrame({"TX_DATETIME": times, "TX_FRAUD": y})

    # Replay the old RNG sequence independently, including draws for genuine rows.
    rng = np.random.default_rng(42)
    days = delay / pd.Timedelta(days=1)
    draws = rng.lognormal(mean=np.log(0.3 * days), sigma=1.41, size=len(y))
    reported = (y == 1) & (rng.random(len(y)) >= 0.05)
    out = add_protocol_labels(df, delay, seed=42)
    np.testing.assert_array_equal(out.OBSERVED_LABEL, reported.astype(int))

    elapsed = out.LABEL_AVAILABLE_AT - out.TX_DATETIME
    assert ((y == 1) & ~reported).any()
    assert (elapsed[~reported] == delay).all()  # genuine and unreported
    assert (elapsed[reported] <= delay).all()
    capped = reported & (draws >= days)
    assert capped.any() and (elapsed[capped] == delay).all()
    early = reported & (draws < days)
    assert early.any()
    expected = pd.to_timedelta(draws[early], unit="D")
    np.testing.assert_array_equal(elapsed[early].to_numpy(), expected.to_numpy())


def test_fraud_delay_matches_protocol(stream):
    reported = stream[(stream.TX_FRAUD == 1) & (stream.OBSERVED_LABEL == 1)]
    delay = reported.LABEL_AVAILABLE_AT - reported.TX_DATETIME
    assert (delay <= D).all()
    assert (delay <= pd.Timedelta(days=1)).mean() == pytest.approx(0.30, abs=0.02)
    assert (delay < D).mean() == pytest.approx(0.80, abs=0.02)


def test_unreported_frauds_are_label_noise(stream):
    fraud = stream[stream.TX_FRAUD == 1]
    unreported = fraud[fraud.OBSERVED_LABEL == 0]
    assert len(unreported) / len(fraud) == pytest.approx(0.05, abs=0.01)
    assert ((unreported.LABEL_AVAILABLE_AT - unreported.TX_DATETIME) == D).all()


def test_no_label_noise_option():
    df = pd.DataFrame({"TX_DATETIME": pd.date_range("2026-01-01", periods=1000, freq="h"),
                       "TX_FRAUD": 1})
    out = add_protocol_labels(df, D, unreported_rate=0.0)
    assert (out.OBSERVED_LABEL == 1).all()


def test_splits_by_row_count(stream):
    s = protocol_splits(stream)
    n = len(stream)
    assert len(segment(stream, s, "tuning")) == pytest.approx(0.2 * n, rel=0.01)
    assert len(segment(stream, s, "dev")) == pytest.approx(0.3 * n, rel=0.01)
    assert len(segment(stream, s, "suffix")) == pytest.approx(0.5 * n, rel=0.01)
    assert len(segment(stream, s, "prefix")) + len(segment(stream, s, "suffix")) == n


def test_matured_rows_have_all_labels_by_cutoff(stream):
    s = protocol_splits(stream)
    m = matured(stream, s.t0, D)
    assert (m.LABEL_AVAILABLE_AT <= s.t0).all()
    assert m.TX_DATETIME.max() < s.t0 - D


def test_protocol_delay_scales_with_prefix():
    # 20 days of hourly transactions: prefix = 10 days, D = 0.12 * 240 h = 28.8 h -> 29 h.
    df = pd.DataFrame({"TX_DATETIME": pd.date_range("2026-01-01", periods=480, freq="h"),
                       "TX_FRAUD": 0})
    assert protocol_delay(df) == pd.Timedelta(hours=29)
