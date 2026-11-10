"""Plan item B5: tuning and selection never touch the suffix."""

import pandas as pd
import pytest
from river import naive_bayes

from fraudstream.datasets import CONFIGS, load_paysim
from fraudstream.evaluation import precision_recall_at_k, prequential
from fraudstream.labels import add_protocol_labels, protocol_delay, protocol_splits, segment
from fraudstream.tuning import assert_no_suffix, dev_chunks


def prepared(path):
    df, features = load_paysim(path)
    df = add_protocol_labels(df, protocol_delay(df), seed=0)
    splits = protocol_splits(df)
    prefix = segment(df, splits, "prefix")
    return df, features, splits, prefix, float(prefix["TX_FRAUD"].mean())


def test_guard_accepts_prefix_and_rejects_suffix(fake_paysim):
    df, _, splits, prefix, _ = prepared(fake_paysim)
    assert_no_suffix(prefix, splits)
    assert_no_suffix(segment(df, splits, "dev"), splits)
    with pytest.raises(ValueError, match="suffix rows"):
        assert_no_suffix(df, splits)
    one_suffix_row = pd.concat([prefix, segment(df, splits, "suffix").head(1)])
    with pytest.raises(ValueError, match="1 suffix rows"):
        assert_no_suffix(one_suffix_row, splits)


def test_dev_objective_refuses_full_stream(fake_paysim):
    df, features, splits, _, rate = prepared(fake_paysim)
    with pytest.raises(ValueError, match="suffix"):
        dev_chunks(df, naive_bayes.GaussianNB(), features, splits, CONFIGS["paysim"].chunk, rate)


def test_dev_objective_matches_tune_hat_scoring(fake_paysim):
    """Same numbers as tune_hat.py's objective: prequential over the prefix,
    Pr@k on dev chunks with drop_partial=True."""
    _, features, splits, prefix, rate = prepared(fake_paysim)
    chunk = CONFIGS["paysim"].chunk
    chunks, records = dev_chunks(prefix, naive_bayes.GaussianNB(), features, splits, chunk, rate)
    ref = prequential(prefix, naive_bayes.GaussianNB(), features)
    expected = precision_recall_at_k(segment(ref, splits, "dev"), chunk, rate, drop_partial=True)
    pd.testing.assert_series_equal(chunks["precision"], expected["precision"])
    assert records[records["TX_DATETIME"] >= splits.t0].empty
    assert chunks.index.min() >= splits.t20 and chunks.index.max() < splits.t0


def test_tune_hat_checks_prefix():
    """tune_hat.py calls the guard on the prefix and on the dev records."""
    from conftest import ROOT
    src = (ROOT / "scripts" / "tune_hat.py").read_text(encoding="utf-8")
    assert 'assert_no_suffix(prefix, splits, "tuning prefix")' in src
    assert 'assert_no_suffix(dev_records, splits, "dev records")' in src
