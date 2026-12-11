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



def _agrawal_drift(n=20_000):
    """Abrupt concept change (Agrawal function 0 -> 4) that makes River's HAT
    start, swap and prune alternate trees, so the logged copy is compared on
    every drift code path."""
    from river.datasets import synth
    stream = synth.ConceptDriftStream(
        synth.Agrawal(classification_function=0, seed=1),
        synth.Agrawal(classification_function=4, seed=2),
        position=5000, width=100, seed=3)
    return list(stream.take(n))


def test_logged_hat_matches_river_hat_exactly():
    from fraudstream.drift import LoggedHAT, reset_drift_counts, DRIFT_COUNTS
    params = dict(seed=1, max_share_to_split=1.0, grace_period=50)
    ref, logged = tree.HoeffdingAdaptiveTreeClassifier(**params), LoggedHAT(**params)
    reset_drift_counts()
    for x, y in _agrawal_drift():
        assert ref.predict_proba_one(x) == logged.predict_proba_one(x)
        ref.learn_one(x, y)
        logged.learn_one(x, y)
    stats = lambda m: (m.n_leaves, m.height, m.n_alternate_trees,
                       m.n_switch_alternate_trees, m.n_pruned_alternate_trees)
    assert stats(ref) == stats(logged)
    assert logged.n_alternate_trees > 0 and logged.n_switch_alternate_trees > 0
    assert logged.n_pruned_alternate_trees > 0
    assert sum(DRIFT_COUNTS.values()) > 0 and set(DRIFT_COUNTS) <= {0, 1}
    assert isinstance(logged.clone(), LoggedHAT)

def test_per_class_detector_counts_by_class():
    from fraudstream.drift import reset_drift_counts, DRIFT_COUNTS
    y, err = fraud_only_change()
    reset_drift_counts()
    hits = feed(PerClassDetector(drift.ADWIN()), y, err)
    assert sum(DRIFT_COUNTS.values()) == len(hits) > 0
    assert DRIFT_COUNTS[1] > 0


def test_clone_keeps_parameters():
    from fraudstream.drift import LoggedHAT
    params = dict(seed=7, grace_period=123, delta=1e-4, tau=0.07, max_share_to_split=1.0,
                  split_criterion="gini", leaf_prediction="mc", drift_detector=drift.ADWIN(delta=0.01))
    for cls in (LoggedHAT, PerClassHAT):
        c = cls(**params).clone()
        assert type(c) is cls
        for k in ("seed", "grace_period", "delta", "tau", "max_share_to_split", "split_criterion", "leaf_prediction"):
            assert getattr(c, k) == params[k], (cls.__name__, k)
        inner = c.drift_detector_inner if cls is LoggedHAT else c.drift_detector_per_class
        assert isinstance(inner, drift.ADWIN) and inner.delta == 0.01
