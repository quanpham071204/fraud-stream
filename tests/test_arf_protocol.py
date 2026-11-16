"""Place in tests/test_arf_protocol.py. Run with: python -m pytest -q tests/test_arf_protocol.py"""
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("river")

from fraudstream.evaluation import prequential
from fraudstream.labels import (
    TIME_COL, LABEL_COL, OBSERVED_COL, AVAILABLE_COL,
)

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "compare_hat_paysim.py"


def load_compare():
    spec = importlib.util.spec_from_file_location("compare_hat_paysim", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def small_stream():
    times = pd.date_range("2026-01-01", periods=6, freq="h")
    return pd.DataFrame({
        "TRANSACTION_ID": range(6), TIME_COL: times,
        LABEL_COL: [1, 0, 0, 1, 0, 0],
        OBSERVED_COL: [0, 0, 0, 1, 0, 0],  # first fraud is unreported
        AVAILABLE_COL: times + pd.Timedelta(hours=2),
        "TX_AMOUNT": [10., 20., 30., 40., 50., 60.],
        "is_transfer": [1, 0, 1, 0, 1, 0],
        "hour_of_day": list(range(6)),
    })


def test_arf_interface_and_determinism():
    compare = load_compare()
    x = {"TX_AMOUNT": 100., "is_transfer": 1, "hour_of_day": 12}
    outputs = []
    for _ in range(2):
        model = compare.make_model("arf", seed=0)
        assert isinstance(model.predict_proba_one(x), dict)
        for i in range(12):
            model.learn_one({**x, "TX_AMOUNT": float(i)}, i % 2)
        scores = model.predict_proba_one(x)
        assert isinstance(scores, dict)
        outputs.append(scores)
    assert outputs[0] == outputs[1]


def test_arf_delayed_observed_labels_and_costs():
    compare = load_compare()
    rec = prequential(small_stream(), compare.make_model("arf", seed=0),
                     ["TX_AMOUNT", "is_transfer", "hour_of_day"])
    assert rec["labels_seen"].tolist() == [0, 0, 1, 2, 3, 4]
    assert rec["fraud_labels_seen"].tolist() == [0, 0, 0, 0, 0, 1]
    assert rec.attrs["labels_learned"] == 4
    assert rec.attrs["fraud_labels_learned"] == 1
    assert rec.attrs["noisy_labels_learned"] == 1
    assert rec.attrs["elapsed_s"] > 0
    assert rec.attrs["update_s"] >= 0
    assert rec["latency_ms"].ge(0).all()
    assert rec["score"].between(0, 1).all()


def test_arf_job_generation():
    compare = load_compare()
    jobs = [job for job in compare.configs(range(5)) if job[0] == "arf"]
    assert len(jobs) == 5
    assert [job[2] for job in jobs] == list(range(5))
