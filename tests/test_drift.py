import numpy as np
from river import drift, tree

from fraudstream import drift as pcd
from fraudstream.drift import PerClassDetector, PerClassHAT


def feed(detector, ys, errors):
    """Feed (class, error) pairs; return indices where drift is signalled."""
    hits = []
    for i, (y, e) in enumerate(zip(ys, errors)):
        token = pcd._current_class.set(y)
        detector.update(e)
        pcd._current_class.reset(token)
        if detector.drift_detected:
            hits.append(i)
    return hits


def fraud_only_change(n=60_000, rate=0.005, seed=0):
    """Genuine error stays at 2%; fraud error jumps from 10% to 90% halfway."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < rate).astype(int)
    after = np.arange(n) >= n // 2
    p_err = np.where(y == 1, np.where(after, 0.9, 0.1), 0.02)
    return y, (rng.random(n) < p_err).astype(float)


def test_per_class_detector_sees_minority_drift():
    y, err = fraud_only_change()
    per_class = feed(PerClassDetector(drift.ADWIN()), y, err)
    aggregate = feed(drift.ADWIN(), y, err)
    half = len(y) // 2
    assert any(i >= half for i in per_class)
    assert not any(i >= half for i in aggregate)


def test_per_class_hat_is_a_drop_in_hat():
    m = PerClassHAT(seed=1, max_share_to_split=1.0)
    c = m.clone()
    assert isinstance(c, PerClassHAT) and isinstance(c.drift_detector, PerClassDetector)
    rng = np.random.default_rng(0)
    for _ in range(3000):
        y = int(rng.random() < 0.05)
        m.learn_one({"a": rng.normal(2.5 if y else 0, 1)}, y)
    assert m.height > 1
    assert m.predict_proba_one({"a": 3.0})[1] > m.predict_proba_one({"a": -1.0})[1]
    assert pcd._current_class.get() is None


def test_river_hat_does_not_split_under_heavy_imbalance():
    """With the default max_share_to_split=0.99 a leaf with over 99%
    genuine never tries to split, so the tree (and its per-node drift
    detectors) stays a single leaf at fraud-like class ratios."""
    rng = np.random.default_rng(0)
    data = [(int(f), rng.normal(2.5 if f else 0, 0.7), rng.normal())
            for f in rng.random(30_000) < 0.003]  # about PaySim's fraud rate
    default = tree.HoeffdingAdaptiveTreeClassifier(seed=0)
    raised = tree.HoeffdingAdaptiveTreeClassifier(seed=0, max_share_to_split=1.0)
    for y, a, b in data:
        default.learn_one({"a": a, "b": b}, y)
        raised.learn_one({"a": a, "b": b}, y)
    assert default.height == 1
    assert raised.height > 1
