import numpy as np
import pytest
from river import drift, tree

from fraudstream import drift as pcd
from fraudstream.drift import PerClassDetector, PerClassHAT


@pytest.mark.parametrize("label, expected_error", [(0, 1 - 3 / 4), (1, 1 - 1 / 4)])
def test_soft_error_reaches_detector_and_balanced_error(label, expected_error):
    m = PerClassHAT(seed=0, leaf_prediction="mc", bootstrap_sampling=False)
    leaf = m._root = m._new_leaf(initial_stats={0: 3.0, 1: 1.0})
    m.learn_one({"a": 0.0}, label)

    # One observation per fresh detector. Both values must use the pre-update
    # distribution, even when the majority prediction is correct.
    assert leaf.drift_detector._by_class[label].width == 1
    assert leaf.drift_detector._by_class[label].estimation == pytest.approx(expected_error)
    assert leaf._mean_error.n == 1
    assert leaf._mean_error.get() == pytest.approx(expected_error)
    assert pcd._last_dist.get() is None


@pytest.mark.parametrize("cls", [pcd.LoggedHAT, PerClassHAT])
@pytest.mark.parametrize("nested", [False, True], ids=["root", "child"])
def test_alternate_leaf_split_counts_only_untested_replacement(cls, nested):
    m = cls(seed=0, max_share_to_split=1.0, split_criterion="gini",
            leaf_prediction="mc", grace_period=100)
    for i in range(1000):
        m.learn_one({"a": float(i % 2)}, i % 2)
        if m.height > 1:
            break
    assert m.height > 1
    assert m.n_untested_replacements == 0  # ordinary leaf split

    # Install an alternate exactly as River does, without waiting for ADWIN.
    main = m._root
    if nested:
        # Both input values follow the left branch of this extra parent.
        m._root = m._branch_selector()(
            {}, "a", 2.0, 0, main, m._new_leaf(), drift_detector=m.drift_detector.clone()
        )
    alternate = m._new_leaf(parent=main)
    alternate.depth = main.depth
    main._alternate_tree = alternate
    # A failed attempt also targets the main branch but replaces nothing.
    m._attempt_to_split(alternate, m._root if nested else None, 0 if nested else None,
                        drift_detector=m.drift_detector.clone())
    assert m.n_untested_replacements == 0

    for i in range(1000):
        switches = m.n_switch_alternate_trees
        m.learn_one({"a": float(i % 2)}, i % 2)
        target = m._root.children[0] if nested else m._root
        if target is not main:
            assert target is not alternate and target.stats == alternate.stats
            assert m.n_switch_alternate_trees == switches
            assert m.n_untested_replacements == 1
            fresh = m.clone()
            assert type(fresh) is cls and fresh.n_untested_replacements == 0
            assert m.n_untested_replacements == 1
            return
        assert m.n_untested_replacements == 0
    pytest.fail("The alternate leaf did not split into the main branch's slot")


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
