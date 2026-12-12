"""Per-class drift detection for the Hoeffding Adaptive Tree.

River's HAT feeds every node's drift detector one error stream (1 if the
node misclassifies the instance) and compares a node with its alternate
tree on the mean of that stream. Under class imbalance (PaySim: about
0.1% fraud) that error is almost entirely the genuine-class error, so a
change in how frauds look barely moves it: the tree reacts late or not at
all (Amekoe et al. 2024 report HAT at 1.95% AUC-PR).

PerClassHAT keeps the HAT algorithm and changes only the signal:

- each node runs one detector per class (by default ADWIN) on that
  class's errors, and signals drift when any of them does;
- the node error used to accept a drift ("error went up, not down"), to
  weight leaf votes and to swap in an alternate tree is the
  class-balanced error, the mean of the per-class error rates.

Each error is the probabilistic error 1 - p(true class) at the node, not
the 0/1 error: under imbalance a leaf's majority is genuine, so the 0/1
error of a fraud is almost always 1 and cannot change when frauds drift.

The class of an instance is the observed label the tree learns from, so
unreported frauds count as genuine, as in the protocol.

max_share_to_split: River's default 0.99 never tries to split a leaf that
is over 99% one class, so at PaySim's fraud rate the tree stays a single
(naive Bayes) leaf and per-node drift detection never comes into play.
With 1.0 the tree splits, but on PaySim dev (3 features) the split trees
ranked frauds at the base rate while the single leaf did far better, so
compare both settings rather than fixing one.

Status (prototype): on a synthetic stream where only the fraud pattern
changes, PerClassHAT starts alternate trees after the drift (3-4 per run,
plain HAT 0-1) but none has replaced the main tree yet, and post-drift
Pr@k is not consistently better. Next: the alternate-tree swap test.
"""

from __future__ import annotations

import contextvars
import inspect
from collections import Counter

from river import base, drift, tree
from river import stats as st

# Class of the instance being learned. The tree sets it before passing an
# instance down, and the node-level detectors and error estimators read it.
_current_class: contextvars.ContextVar = contextvars.ContextVar("current_class", default=None)
# Class distribution of the last leaf prediction made while learning. HAT
# predicts at a node right before updating that node's detector, so the
# detector can turn the 0/1 error into the probabilistic error 1 - p(y).
_last_dist: contextvars.ContextVar = contextvars.ContextVar("last_dist", default=None)


# Drift signals counted by the class of the instance that triggered them,
# summed over every node (leaves and branches) of every tree in this process.
# Runners call reset_drift_counts() before each run and run one model per
# process at a time.
DRIFT_COUNTS: Counter = Counter()


def reset_drift_counts() -> None:
    DRIFT_COUNTS.clear()


def _soft_error(hard: float) -> float:
    """1 - p(true class) from the last prediction, or the 0/1 error when
    there was none. Under imbalance the 0/1 error of a fraud is almost
    always 1 (the leaf majority is genuine), so it carries no signal."""
    y, dist = _current_class.get(), _last_dist.get()
    if not dist:
        return hard
    total = sum(dist.values())
    return 1.0 - dist.get(y, 0.0) / total if total > 0 else hard


class PerClassDetector(base.DriftDetector):
    """One drift detector per class on that class's error stream.

    `update(error)` routes the error to the detector of the class being
    learned. drift_detected is True when that detector signals drift.
    """

    def __init__(self, detector: base.DriftDetector | None = None):
        self.detector = detector
        super().__init__()
        self._by_class: dict = {}

    def _reset(self):
        super()._reset()
        self._by_class: dict = {}

    def update(self, x):
        y = _current_class.get()
        det = self._by_class.get(y)
        if det is None:
            det = self._by_class[y] = (self.detector or drift.ADWIN()).clone()
        det.update(_soft_error(x))
        self._drift_detected = det.drift_detected
        if self._drift_detected:
            DRIFT_COUNTS[y] += 1

    @property
    def n_classes(self) -> int:
        return len(self._by_class)


def _hat_params(model, detector) -> dict:
    """Constructor parameters of a HAT subclass whose __init__ takes
    *args/**kwargs: River's _get_params reads the subclass signature and
    would drop them, so clone() would return a default HAT. Read them from
    HoeffdingAdaptiveTreeClassifier's signature instead."""
    params = {}
    sig = inspect.signature(tree.HoeffdingAdaptiveTreeClassifier.__init__)
    for name in list(sig.parameters)[1:]:
        if name == "drift_detector":
            # The tree's own detector is the wrapper, so River's clone would
            # rebuild the wrapper from the inner detector's parameters. Pass
            # the user's detector itself: the wrappers only clone it.
            params[name] = detector
            continue
        attr = getattr(model, name)
        params[name] = (attr.__class__, attr._get_params()) if isinstance(attr, base.Base) else attr
    return params


class CountingDetector(base.DriftDetector):
    """One detector, unchanged, whose drift signals are counted in
    DRIFT_COUNTS by the class of the instance being learned. Used to log
    plain HAT without changing what it computes."""

    def __init__(self, detector: base.DriftDetector | None = None):
        self.detector = detector
        super().__init__()
        self._inner = (detector or drift.ADWIN()).clone()

    def _reset(self):
        super()._reset()
        self._inner = (self.detector or drift.ADWIN()).clone()

    def update(self, x):
        self._inner.update(x)
        self._drift_detected = self._inner.drift_detected
        if self._drift_detected:
            DRIFT_COUNTS[_current_class.get()] += 1


class _ReplacementCounter:
    """Observe River's split destination without changing how it is assigned."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.n_untested_replacements = 0

    def _attempt_to_split(self, leaf, parent, parent_branch, **kwargs):
        # An alternate can split into the main branch's slot. A normal
        # split replaces the splitting leaf itself and must not count.
        before = self._root if parent is None else parent.children[parent_branch]
        result = super()._attempt_to_split(leaf, parent, parent_branch, **kwargs)
        after = self._root if parent is None else parent.children[parent_branch]
        if before is not leaf and after is not before:
            self.n_untested_replacements += 1
        return result


class LoggedHAT(_ReplacementCounter, tree.HoeffdingAdaptiveTreeClassifier):
    """River's HAT with its drift signals counted by class. Learning and
    predictions are identical to river.tree.HoeffdingAdaptiveTreeClassifier
    (tested); only the instance's class is made visible to the detector."""

    def __init__(self, *args, drift_detector: base.DriftDetector | None = None, **kwargs):
        super().__init__(*args, drift_detector=CountingDetector(drift_detector), **kwargs)
        self.drift_detector_inner = drift_detector

    def _get_params(self):
        return _hat_params(self, self.drift_detector_inner)

    def learn_one(self, x, y, *, w=1.0):
        token = _current_class.set(y)
        try:
            super().learn_one(x, y, w=w)
        finally:
            _current_class.reset(token)


class BalancedError:
    """Drop-in for the stats.Mean HAT keeps per node: the error rate is the
    mean of the per-class error rates; n counts all instances."""

    def __init__(self):
        self._by_class: dict = {}

    def update(self, x, w=1.0):
        y = _current_class.get()
        m = self._by_class.get(y)
        if m is None:
            m = self._by_class[y] = st.Mean()
        m.update(_soft_error(x), w)

    def get(self) -> float:
        if not self._by_class:
            return 0.0
        return sum(m.get() for m in self._by_class.values()) / len(self._by_class)

    @property
    def n(self) -> float:
        return sum(m.n for m in self._by_class.values())

    def clone(self) -> BalancedError:
        return BalancedError()


_balanced_types: dict = {}


def _with_balanced_error(cls):
    """Subclass of a River HAT node type whose error estimator is balanced."""
    if cls not in _balanced_types:
        def __init__(self, *args, **kwargs):
            cls.__init__(self, *args, **kwargs)
            self._mean_error = BalancedError()

        _balanced_types[cls] = type(f"Balanced{cls.__name__}", (cls,), {"__init__": __init__})
    return _balanced_types[cls]


class _RecordingLeaf(tree.nodes.hatc_nodes.AdaLeafClassifier):
    """HAT leaf that records its prediction while the tree is learning."""

    def prediction(self, x, *, tree=None):
        dist = super().prediction(x, tree=tree)
        if _current_class.get() is not None:
            _last_dist.set(dist)
        return dist


class PerClassHAT(_ReplacementCounter, tree.HoeffdingAdaptiveTreeClassifier):
    """Hoeffding Adaptive Tree with per-class drift detection.

    Takes the same parameters as river.tree.HoeffdingAdaptiveTreeClassifier.
    `drift_detector` is the detector run for each class (default ADWIN).
    """

    def __init__(self, *args, drift_detector: base.DriftDetector | None = None, **kwargs):
        super().__init__(*args, drift_detector=PerClassDetector(drift_detector), **kwargs)
        # Keep the user's detector as the parameter so clone() and repr work.
        self.drift_detector_per_class = drift_detector

    def _get_params(self):
        return _hat_params(self, self.drift_detector_per_class)

    def learn_one(self, x, y, *, w=1.0):
        token = _current_class.set(y)
        try:
            super().learn_one(x, y, w=w)
        finally:
            _current_class.reset(token)
            _last_dist.set(None)

    def _new_leaf(self, initial_stats=None, parent=None):
        leaf = super()._new_leaf(initial_stats, parent)
        leaf.__class__ = _RecordingLeaf
        leaf._mean_error = BalancedError()
        return leaf

    def _branch_selector(self, numerical_feature=True, multiway_split=False):
        return _with_balanced_error(super()._branch_selector(numerical_feature, multiway_split))
