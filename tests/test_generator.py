import pandas as pd
import pytest

from fraudstream.generator import (
    DRIFT_PRESETS,
    DriftEvent,
    FraudParams,
    generate_stream,
    params_for_day,
)

SMALL = dict(n_customers=300, n_terminals=600, nb_days=40)


@pytest.fixture(scope="module")
def base_stream():
    return generate_stream(**SMALL)


def test_columns_and_label_times(base_stream):
    df = base_stream
    for col in ["TRANSACTION_ID", "TX_DATETIME", "CUSTOMER_ID", "TERMINAL_ID", "TX_AMOUNT",
                "TX_TIME_DAYS", "TX_FRAUD", "TX_FRAUD_SCENARIO", "LABEL_AVAILABLE_AT"]:
        assert col in df
    assert (df.LABEL_AVAILABLE_AT >= df.TX_DATETIME).all()
    genuine_delay = (df.LABEL_AVAILABLE_AT - df.TX_DATETIME)[df.TX_FRAUD == 0]
    assert (genuine_delay == pd.Timedelta(days=7)).all()
    # Small configs have few terminals, so 2 compromised terminals per day weigh
    # more than in the full handbook setup (about 0.8% fraud there).
    assert 0 < df.TX_FRAUD.mean() < 0.2
    assert df.TX_DATETIME.is_monotonic_increasing


def test_reproducible():
    a = generate_stream(n_customers=50, n_terminals=100, nb_days=10)
    b = generate_stream(n_customers=50, n_terminals=100, nb_days=10)
    pd.testing.assert_frame_equal(a, b)


def test_params_for_day_applies_events_in_order():
    events = [DriftEvent(10, {"amount_threshold": 150.0}), DriftEvent(20, {"amount_threshold": 100.0})]
    assert params_for_day(5, FraudParams(), events).amount_threshold == 220.0
    assert params_for_day(10, FraudParams(), events).amount_threshold == 150.0
    assert params_for_day(25, FraudParams(), events).amount_threshold == 100.0


def test_fraud_adapts_lowers_threshold():
    events = [DriftEvent(day=20, changes={"amount_threshold": 150.0})]
    df = generate_stream(**SMALL, events=events)
    s1 = df[df.TX_FRAUD_SCENARIO == 1]
    mid = s1[(s1.TX_AMOUNT > 150) & (s1.TX_AMOUNT <= 220)]
    assert len(mid) > 0
    assert (mid.TX_TIME_DAYS >= 20).all()


def test_fraud_adapts_preset_keeps_fraud_rate_plausible():
    events = DRIFT_PRESETS["fraud_adapts"]
    df = generate_stream(n_customers=300, n_terminals=600, nb_days=120, events=events)
    s3 = df[df.TX_FRAUD_SCENARIO == 3]
    before = df[df.TX_TIME_DAYS < 90].TX_FRAUD.mean()
    after = df[df.TX_TIME_DAYS >= 90].TX_FRAUD.mean()
    assert after < 3 * before  # drift changes the pattern, not the scale of fraud
    assert s3[s3.TX_TIME_DAYS >= 100].TX_AMOUNT.median() < s3[s3.TX_TIME_DAYS < 80].TX_AMOUNT.median()


def test_holiday_creates_large_genuine_purchases(base_stream):
    events = [DriftEvent(day=20, changes={"spending_factor": 2.0})]
    df = generate_stream(**SMALL, events=events)
    big_genuine = df[(df.TX_FRAUD == 0) & (df.TX_AMOUNT > 220)]
    assert len(big_genuine) > 0
    assert (big_genuine.TX_TIME_DAYS >= 20).all()
    assert not ((base_stream.TX_FRAUD == 0) & (base_stream.TX_AMOUNT > 220)).any()


def test_card_testing_appears_only_after_drift():
    df = generate_stream(**SMALL, events=[DriftEvent(day=25, changes={"card_testing_per_day": 5})])
    s4 = df[df.TX_FRAUD_SCENARIO == 4]
    assert len(s4) > 0
    assert (s4.TX_TIME_DAYS >= 25).all()
    assert (s4.TX_AMOUNT <= 5).all()


def test_presets_are_valid():
    for name, events in DRIFT_PRESETS.items():
        for e in events:
            params_for_day(e.day, FraudParams(), events)  # raises if a field name is wrong
