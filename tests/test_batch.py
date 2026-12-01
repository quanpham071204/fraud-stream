"""Run from repo root: pytest -q tests/test_batch.py"""
import numpy as np
import pandas as pd
import pytest

from fraudstream.batch import xgb_records
from fraudstream.labels import Splits

class SpyEstimator:
    fits = []
    def __init__(self, **kwargs):
        self.seed = kwargs["random_state"]
        self.classes_ = np.array([0, 1])
    def fit(self, X, y):
        self.__class__.fits.append((X.copy(), y.copy()))
        return self
    def predict_proba(self, X):
        p = np.full(len(X), 0.2)
        return np.column_stack([1-p, p])

@pytest.fixture
def fixture_data():
    # 12 daily observations; t20=day 4, t0=day 7, D=1 day
    t = pd.date_range("2026-01-01", periods=12, freq="D")
    df = pd.DataFrame({
        "TRANSACTION_ID": np.arange(12),
        "TX_DATETIME": t,
        "TX_FRAUD": [0,1,0,1,0,1,0,1,0,1,0,1],
        "OBSERVED_LABEL": [0,0,0,1,0,1,0,1,0,1,0,1],
        "f": np.arange(12),
    })
    splits = Splits(t[0], t[4], t[7], t[-1])
    return df, splits

def run(df, splits, mode="static", segment_name="suffix", seed=0):
    return xgb_records(df, ["f"], splits, pd.Timedelta(days=1), seed,
                       mode, segment_name, retrain_every=pd.Timedelta(days=1),
                       model_factory=SpyEstimator)

def test_static_fits_once_and_excludes_recent(fixture_data):
    df, splits = fixture_data
    SpyEstimator.fits.clear()
    rec = run(df, splits)
    assert len(SpyEstimator.fits) == 1
    X, y = SpyEstimator.fits[0]
    assert X["f"].max() == 5  # strictly before t0 - 1 day = day 6
    assert y.iloc[1] == 0     # OBSERVED_LABEL, not TX_FRAUD
    assert len(rec) == 5
    assert len(rec.attrs["training_log"]) == 1
    assert rec["score"].nunique() == 1

def test_expanding_retrains_daily(fixture_data):
    df, splits = fixture_data
    SpyEstimator.fits.clear()
    rec = run(df, splits, "expanding")
    assert len(SpyEstimator.fits) == 5
    assert [len(x) for x, _ in SpyEstimator.fits] == [6,7,8,9,10]
    assert len(rec.attrs["training_log"]) == 5

def test_sliding_keeps_time_window(fixture_data):
    df, splits = fixture_data
    SpyEstimator.fits.clear()
    run(df, splits, "sliding")
    # sliding span = t0 - D - start = 6 days
    assert [list(x["f"]) for x, _ in SpyEstimator.fits] == [
        list(range(0,6)), list(range(1,7)), list(range(2,8)),
        list(range(3,9)), list(range(4,10)),
    ]

def test_dev_rejects_suffix_and_scores_only_dev(fixture_data):
    df, splits = fixture_data
    with pytest.raises(ValueError, match="suffix"):
        run(df, splits, segment_name="dev")
    SpyEstimator.fits.clear()
    rec = run(df[df.TX_DATETIME < splits.t0], splits, segment_name="dev")
    assert len(rec) == 3
    assert rec.attrs["training_log"][0]["n_train"] == 3
    assert rec.attrs["training_log"][0]["max_train_time_exclusive"] == splits.t20 - pd.Timedelta(days=1)

def test_repeatable_scores(fixture_data):
    df, splits = fixture_data
    a = run(df, splits, "expanding", seed=3)
    b = run(df, splits, "expanding", seed=3)
    np.testing.assert_array_equal(a["score"], b["score"])

def test_feature_leakage_guard(fixture_data):
    df, splits = fixture_data
    with pytest.raises(ValueError, match="target/label"):
        xgb_records(df, ["TX_FRAUD"], splits, pd.Timedelta(days=1),
                    0, "static", "suffix", model_factory=SpyEstimator)

def test_dev_static_fits_once_at_t20(fixture_data):
    df, splits = fixture_data
    SpyEstimator.fits.clear()
    rec = run(df[df.TX_DATETIME < splits.t0], splits, 'static', 'dev')
    # Labels before t20 - D are all 0 here: constant score, no estimator fit.
    assert len(SpyEstimator.fits) == 0
    assert rec.attrs['n_fits'] == 1
    assert len(rec.attrs['training_log']) == 1
    assert rec.attrs['training_log'][0]['cutoff'] == splits.t20
    assert rec['labels_seen'].tolist() == [3, 3, 3]
    assert rec['fraud_labels_seen'].tolist() == [0, 0, 0]


# Advisor feedback 2026-11-19 (information parity): on dev, Expanding and
# Sliding retrain at every daily boundary, like the online learners that
# keep learning from arriving labels; Static stays frozen at t20.
@pytest.mark.parametrize('mode,expected_f', [
    # Dev = days 4,5,6; D = 1 day -> train strictly before day 3,4,5.
    ('expanding', [list(range(0, 3)), list(range(0, 4)), list(range(0, 5))]),
    # Sliding span on dev = t20 - D - start = 3 days.
    ('sliding', [list(range(0, 3)), list(range(1, 4)), list(range(2, 5))]),
])
def test_dev_batch_retrains_daily_on_matured_labels_only(fixture_data, mode, expected_f):
    df, splits = fixture_data
    df = df.copy()
    df.loc[2, 'OBSERVED_LABEL'] = 1  # noisy positive (TX_FRAUD=0) so every window has 2 classes
    prefix = df[df.TX_DATETIME < splits.t0]
    SpyEstimator.fits.clear()
    rec = run(prefix, splits, mode, 'dev')
    delay = pd.Timedelta(days=1)
    dev_days = prefix.loc[prefix.TX_DATETIME >= splits.t20, 'TX_DATETIME']
    # Exactly one fit per nonempty dev day, first one at t20.
    assert len(SpyEstimator.fits) == dev_days.dt.normalize().nunique() == 3
    assert rec.attrs['n_fits'] == 3
    log = rec.attrs['training_log']
    assert [e['cutoff'] for e in log] == list(dev_days)
    assert [list(x['f']) for x, _ in SpyEstimator.fits] == expected_f
    for entry, (X, y) in zip(log, SpyEstimator.fits):
        times = df.loc[X.index, 'TX_DATETIME']
        # No unmatured label: every training row is strictly before cutoff - D.
        assert (times < entry['cutoff'] - delay).all()
        assert entry['max_train_time_exclusive'] == entry['cutoff'] - delay
        assert (times >= entry['window_start_inclusive']).all()
        assert entry['n_train'] == len(X)
        # Trains on noisy OBSERVED_LABEL, never on the true TX_FRAUD.
        assert y.tolist() == df.loc[X.index, 'OBSERVED_LABEL'].tolist()
        assert y.tolist() != df.loc[X.index, 'TX_FRAUD'].tolist()
        assert 'fit_s' in entry
        # Never touches suffix rows.
        assert (times < splits.t0).all()
    # Each dev transaction is scored by the model fitted at its own day.
    assert rec['labels_seen'].tolist() == [len(f) for f in expected_f]


def test_dev_batch_skips_refit_on_empty_day(fixture_data):
    df, splits = fixture_data
    prefix = df[(df.TX_DATETIME < splits.t0) & (df.TX_DATETIME != splits.t20 + pd.Timedelta(days=1))]
    SpyEstimator.fits.clear()
    rec = run(prefix, splits, 'expanding', 'dev')
    assert [e['cutoff'] for e in rec.attrs['training_log']] == [
        splits.t20, splits.t20 + pd.Timedelta(days=2)]
    assert [e['n_train'] for e in rec.attrs['training_log']] == [3, 5]  # day 5 removed; rows 0..4 matured


def test_static_refit_stays_at_t0_if_first_suffix_window_is_empty(fixture_data):
    df, splits = fixture_data
    df = df[df.TX_DATETIME != splits.t0]
    rec = run(df, splits)
    assert rec.attrs['training_log'][0]['cutoff'] == splits.t0
    assert rec['labels_seen'].eq(6).all()

@pytest.mark.parametrize('mode', ['expanding', 'sliding'])
def test_batch_initializes_at_t0_then_refits_at_first_nonempty_boundary(fixture_data, mode):
    df, splits = fixture_data
    df = df[df.TX_DATETIME != splits.t0]
    rec = run(df, splits, mode)
    audit = rec.attrs['training_log']
    assert audit[0]['cutoff'] == splits.t0
    assert audit[1]['cutoff'] == splits.t0 + pd.Timedelta(days=1)
    assert rec['labels_seen'].iat[0] == (7 if mode == 'expanding' else 6)
