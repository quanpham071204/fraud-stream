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

@pytest.mark.parametrize('mode', ['static', 'expanding', 'sliding'])
def test_dev_never_retrains_or_learns_dev_labels(fixture_data, mode):
    df, splits = fixture_data
    SpyEstimator.fits.clear()
    rec = run(df[df.TX_DATETIME < splits.t0], splits, mode, 'dev')
    assert len(rec.attrs['training_log']) == 1
    assert rec.attrs['training_log'][0]['cutoff'] == splits.t20
    assert rec['labels_seen'].tolist() == [3, 3, 3]
    assert rec['fraud_labels_seen'].tolist() == [0, 0, 0]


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
