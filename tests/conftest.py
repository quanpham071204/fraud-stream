"""Shared fixtures: a tiny PaySim-format CSV for end-to-end script tests."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def make_fake_paysim(path, days: int = 24, per_step: int = 20, seed: int = 0):
    """PaySim-format CSV, constant volume (no tail to trim), more fraud at
    night, so hour_of_day carries signal as in the real data."""
    rng = np.random.default_rng(seed)
    steps = np.repeat(np.arange(days * 24), per_step)
    hour = steps % 24
    n = len(steps)
    p_fraud = np.where((hour >= 3) & (hour < 9), 0.15, 0.01)
    fraud = rng.random(n) < p_fraud
    kind = np.where(rng.random(n) < 0.4, "TRANSFER", "CASH_OUT")
    amount = np.where(fraud, rng.lognormal(12, 1, n), rng.lognormal(10, 1, n))
    pd.DataFrame({
        "step": steps, "type": kind, "amount": amount,
        "nameOrig": [f"C{i % 500}" for i in range(n)],
        "oldbalanceOrg": 0, "newbalanceOrig": 0, "nameDest": "M1",
        "oldbalanceDest": 0, "newbalanceDest": 0,
        "isFraud": fraud.astype(int), "isFlaggedFraud": 0,
    }).to_csv(path, index=False)
    return path


def load_script(name: str):
    """Import scripts/<name>.py as a module (scripts/ is not a package)."""
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def fake_paysim(tmp_path):
    return make_fake_paysim(tmp_path / "paysim.csv")
