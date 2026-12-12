from types import SimpleNamespace

import pandas as pd
import pytest

from conftest import ROOT, load_script


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return load_script("run_per_class_hat")


def test_snapshot_and_dev_counter_boundaries(runner, monkeypatch):
    t20 = pd.Timestamp("2020-01-06 13:00")
    model = SimpleNamespace(n_leaves=1, n_nodes=1, height=1)
    probe = runner.Probe(model, times=[])
    monkeypatch.setattr(runner, "DRIFT_COUNTS", {})
    # Counts at t20 must contribute, counts at hour 96 or later must not.
    for hour, value in [(-2, 1), (-1, 3), (0, 5), (95, 11), (96, 13), (97, 17)]:
        model.n_alternate_trees = 10 * value
        model.n_pruned_alternate_trees = 2 * value
        model.n_switch_alternate_trees = 3 * value
        model.n_untested_replacements = 4 * value
        runner.DRIFT_COUNTS.update({0: 5 * value, 1: 6 * value})
        probe.snapshot(t20 + pd.Timedelta(hours=hour))

    snaps = pd.DataFrame(probe.snapshots)
    assert snaps.alt_untested.tolist() == [4, 12, 20, 44, 52, 68]
    counts = runner.event_counts(snaps, t20)
    factors = {"alt_started": 10, "alt_pruned": 2, "alt_swapped": 3,
               "alt_untested": 4, "drift_genuine": 5, "drift_fraud": 6}
    for name, factor in factors.items():
        assert counts[name] == 17 * factor
        assert counts[f"dev_{name}"] == (11 - 3) * factor


def test_resume_requires_scores_only_when_requested(runner, tmp_path):
    job = ("pchat", 1.0, 2)
    jobs = [job]
    assert runner.pending_jobs(tmp_path, jobs, save_scores=False) == jobs
    for suffix in (".json", "_chunks.csv", "_snapshots.csv"):
        (tmp_path / f"pchat_share1_2{suffix}").touch()
    assert runner.pending_jobs(tmp_path, jobs, save_scores=False) == []
    assert runner.pending_jobs(tmp_path, jobs, save_scores=True) == jobs
    (tmp_path / "pchat_share1_2_dev_scores.csv.gz").touch()
    assert runner.pending_jobs(tmp_path, jobs, save_scores=True) == []
