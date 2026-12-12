"""Post-H1 DEV-only ablation: PerClassHAT vs HAT-Gini-MC (Mr. Kien, 10-11/12/2026).

Research question: compared with plain HAT under the same configuration,
does PerClassHAT detect drift and replace subtrees more often, does it
improve daily Pr@k on dev, and what does it cost?

Pre-registered design (fixed before any run):
- models: `hat` = river HAT (LoggedHAT, identical learning, drift signals
  counted by class) and `pchat` = PerClassHAT (one ADWIN per class,
  class-balanced node error);
- shared parameters: HAT Gini/MC trial_025, features TX_AMOUNT, is_transfer,
  hour_of_day, is_night; only max_share_to_split varies (0.99 = control,
  where the tree is expected not to split; 1.0 = tuned setting);
- model seeds 0-4, label seed 0, D = 28 h unless --delay-hours is given;
- prequential on the prefix (tuning + dev), metrics on the 4 daily dev
  chunks (tie-aware Pr@k, alpha 1), suffix rows never reach a model;
- logs: drift signals by class, alternate trees started / pruned /
  swapped, untested replacements, leaves, nodes and height, ties at
  k, distinct scores, wall time, update time, scoring latency.

Dev event counts cover the four scored days. Full-run counts include
the warm-up and the partial final day.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import river

from explore_leaf_prediction import (EXPECTED_HASH, FEATURES, add_night, assert_prefix,
                                     atomic_csv, atomic_json, digest)
from fraudstream import datasets, drift as drift_mod, evaluation, labels
from fraudstream.datasets import CONFIGS, load_paysim
from fraudstream.drift import DRIFT_COUNTS, LoggedHAT, PerClassHAT, reset_drift_counts
from fraudstream.evaluation import iter_chunks, precision_recall_at_k, prequential
from fraudstream.labels import TIME_COL, add_protocol_labels, protocol_splits, segment

MODELS = {'hat': LoggedHAT, 'pchat': PerClassHAT}
RUN_FEATURES = FEATURES + ['is_night']
COUNTERS = ('alt_started', 'alt_pruned', 'alt_swapped', 'alt_untested',
            'drift_genuine', 'drift_fraud')
_DATA = None


class Probe:
    """Pass-through wrapper that snapshots the tree once per hour of stream
    time. prequential() calls predict_proba_one once per row in time order,
    so the i-th call is the i-th row of the time-sorted frame."""

    def __init__(self, model, times):
        self.model, self.times, self.i, self.next = model, times, 0, None
        self.n_learned = 0
        self.snapshots = []

    def learn_one(self, x, y):
        self.model.learn_one(x, y)
        self.n_learned += 1

    def predict_proba_one(self, x):
        t = self.times[self.i]
        self.i += 1
        if self.next is None or t >= self.next:
            self.snapshot(t.floor('h'))
            self.next = t.floor('h') + pd.Timedelta(hours=1)
        return self.model.predict_proba_one(x)

    def snapshot(self, t):
        m = self.model
        self.snapshots.append(dict(
            time=t, n_learned=self.n_learned, n_leaves=m.n_leaves, n_nodes=m.n_nodes,
            height=m.height, alt_started=m.n_alternate_trees, alt_pruned=m.n_pruned_alternate_trees,
            alt_swapped=m.n_switch_alternate_trees, alt_untested=m.n_untested_replacements,
            drift_genuine=DRIFT_COUNTS.get(0, 0), drift_fraud=DRIFT_COUNTS.get(1, 0)))


def event_counts(snaps, t20):
    # The snapshot at t already includes the updates due at t.
    before = snaps.loc[snaps.time < t20].iloc[-1]
    end = snaps.loc[snaps.time < t20 + pd.Timedelta(hours=96)].iloc[-1]
    last = snaps.iloc[-1]
    totals = {name: int(last[name]) for name in COUNTERS}
    totals.update({f'dev_{name}': int(end[name] - before[name]) for name in COUNTERS})
    return totals


def read_params(path):
    obj = json.loads(Path(path).read_text(encoding='utf-8'))
    p = dict(obj['model_params'])
    if (obj.get('config'), p.get('split_criterion'), p.get('leaf_prediction')) != ('trial_025', 'gini', 'mc'):
        raise ValueError('Expected HAT Gini/MC trial_025')
    p.pop('max_share_to_split')
    return p


def prepare(path, delay_hours):
    raw, features = load_paysim(str(path))
    if list(features) != FEATURES:
        raise ValueError('Unexpected PaySim features')
    splits = protocol_splits(raw)
    prefix = segment(add_protocol_labels(raw, pd.Timedelta(hours=delay_hours), seed=0), splits, 'prefix').copy()
    assert_prefix(prefix, splits)
    rate = float(prefix['TX_FRAUD'].mean())
    if len(raw) != 2621525 or not np.isclose(rate, .0019974531702644164, rtol=0, atol=1e-14):
        raise ValueError('Unexpected dataset or prefix rate')
    return add_night(prefix), splits, rate, CONFIGS['paysim'].chunk


def init_worker(data):
    global _DATA
    _DATA = data


def evaluate(model, params, share, seed, scores_path=None):
    prefix, splits, rate, chunk = _DATA
    assert_prefix(prefix, splits)
    reset_drift_counts()
    estimator = MODELS[model](**dict(params, max_share_to_split=share, seed=seed,
                                     memory_estimate_period=len(prefix) + 1))
    times = pd.to_datetime(prefix.sort_values(TIME_COL, kind='stable')[TIME_COL]).reset_index(drop=True)
    probe = Probe(estimator, times)
    records = prequential(prefix, probe, RUN_FEATURES)
    probe.snapshot(times.iloc[-1].ceil('h'))
    if probe.i != len(prefix):
        raise RuntimeError('Probe saw a different number of rows')
    dev = segment(records, splits, 'dev')
    if not np.isfinite(dev.score).all():
        raise RuntimeError('Nonfinite scores')
    if scores_path is not None:
        # Dev scores per transaction, for re-scoring subsets (e.g. excluding hours).
        dev[[TIME_COL, 'TX_FRAUD', 'score']].to_csv(scores_path, index=False, compression='gzip')
    frames = []
    for duration in (chunk, pd.Timedelta(hours=6)):
        metrics = precision_recall_at_k(dev, duration, rate, alpha=1., drop_partial=True)
        if metrics.empty or not np.isfinite(metrics.precision).all():
            raise RuntimeError('Invalid metrics')
        for start, group in iter_chunks(dev, duration, drop_partial=True):
            metrics.loc[start, 'score_nunique'] = group.score.nunique()
        metrics['tied_over_k'] = metrics.tied / metrics.k
        frames.append(metrics.rename_axis('chunk_start').reset_index().assign(chunk_hours=duration.total_seconds() / 3600))
    daily = frames[0]
    if len(daily) != 4:
        raise RuntimeError('Expected four daily dev chunks')
    snaps = pd.DataFrame(probe.snapshots)
    last = snaps.iloc[-1]
    row = dict(model=model, max_share_to_split=share, model_seed=seed, label_seed=0,
               delay_hours=_DELAY, precision_at_k=float(daily.precision.mean()),
               recall_at_k=float(daily.recall.mean()), max_tied_at_k=int(daily.tied.max()),
               mean_tied_at_k=float(daily.tied.mean()), mean_score_nunique=float(daily.score_nunique.mean()),
               mean_tied_over_k=float(daily.tied_over_k.mean()), n_chunks=len(daily),
               elapsed_s=float(records.attrs['elapsed_s']), update_s=float(records.attrs['update_s']),
               dev_latency_mean_ms=float(dev.latency_ms.mean()),
               dev_latency_p99_ms=float(dev.latency_ms.quantile(.99)),
               n_leaves=int(last.n_leaves), n_nodes=int(last.n_nodes), height=int(last.height),
               **event_counts(snaps, splits.t20))
    tag = dict(model=model, max_share_to_split=share, model_seed=seed)
    return row, pd.concat(frames, ignore_index=True).assign(**tag), snaps.assign(**tag)


_DELAY = 28


def job_paths(out, job):
    stem = f'{job[0]}_share{job[1]:g}_{job[2]}'
    return (out / f'{stem}.json', out / f'{stem}_chunks.csv',
            out / f'{stem}_snapshots.csv', out / f'{stem}_dev_scores.csv.gz')


def pending_jobs(out, jobs, save_scores):
    required = 4 if save_scores else 3
    return [job for job in jobs if not all(p.is_file() for p in job_paths(out, job)[:required])]


def main():
    global _DELAY
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', required=True, type=Path)
    p.add_argument('--hat-params', type=Path, default=Path('results/h1/_hat_gini_selected.json'))
    p.add_argument('--output', type=Path, default=Path('results/per_class_hat_v2/d28'))
    p.add_argument('--models', nargs='+', choices=list(MODELS), default=list(MODELS))
    p.add_argument('--shares', nargs='+', type=float, default=[0.99, 1.0])
    p.add_argument('--seeds', nargs='+', type=int, default=list(range(5)))
    p.add_argument('--delay-hours', type=float, default=28.0)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--save-scores', action='store_true', help='also write dev scores per transaction (csv.gz)')
    a = p.parse_args()
    if a.workers < 1:
        p.error('workers must be positive')
    if river.__version__ != '0.26.1':
        p.error('Expected River 0.26.1')
    if digest(a.data) != EXPECTED_HASH:
        p.error('Dataset SHA256 mismatch')
    _DELAY = a.delay_hours
    params = read_params(a.hat_params)
    meta = dict(dataset_sha256=EXPECTED_HASH, params=params, params_hash=digest(a.hat_params),
                river=river.__version__, numpy=np.__version__, pandas=pd.__version__,
                python=platform.python_version(), workers=a.workers,
                source_hashes={Path(f).name: digest(f) for f in
                               [__file__, datasets.__file__, drift_mod.__file__, evaluation.__file__, labels.__file__]},
                label_seed=0, alpha=1., delay_hours=a.delay_hours, features=RUN_FEATURES, primary_chunk_hours=24,
                drift_counts='signals by class of the triggering instance, summed over all nodes incl. alternates',
                dev_counter_window='[t20, t20 + 96 hours)',
                cost_scope='prefix training and scoring; latency dev only; includes hourly snapshot overhead',
                scope='post-H1 exploratory dev only')
    out = a.output
    out.mkdir(parents=True, exist_ok=True)
    lock = out / 'run_metadata.json'
    if lock.exists() and json.loads(lock.read_text(encoding='utf-8')) != meta:
        p.error('Output metadata mismatch; use a new output directory')
    atomic_json(lock, meta)
    jobs = sorted((m, s, seed) for m in a.models for s in a.shares for seed in a.seeds)

    pending = pending_jobs(out, jobs, a.save_scores)
    if pending:
        data = prepare(a.data, a.delay_hours)
        start = time.perf_counter()
        with ProcessPoolExecutor(max_workers=a.workers, initializer=_init, initargs=(data, a.delay_hours)) as pool:
            futures = {pool.submit(evaluate, m, params, s, seed,
                                   job_paths(out, (m, s, seed))[3] if a.save_scores else None): (m, s, seed)
                       for m, s, seed in pending}
            for f in as_completed(futures):
                job = futures[f]
                row, chunks, snaps = f.result()
                j, c, sn, _ = job_paths(out, job)
                atomic_csv(c, chunks)
                atomic_csv(sn, snaps)
                atomic_json(j, row)
                print(job, round(row['precision_at_k'], 6), f'{time.perf_counter() - start:.0f}s', flush=True)
    rows = [json.loads(job_paths(out, j)[0].read_text(encoding='utf-8')) for j in jobs]
    scores = pd.DataFrame(rows)
    atomic_csv(out / 'seed_scores.csv', scores)
    summary = scores.groupby(['model', 'max_share_to_split']).agg(
        mean_precision_at_k=('precision_at_k', 'mean'), sd_precision_at_k=('precision_at_k', 'std'),
        mean_recall_at_k=('recall_at_k', 'mean'), n_seeds=('model_seed', 'nunique'),
        mean_tied_at_k=('mean_tied_at_k', 'mean'), mean_score_nunique=('mean_score_nunique', 'mean'),
        mean_leaves=('n_leaves', 'mean'), mean_alt_started=('alt_started', 'mean'),
        mean_alt_pruned=('alt_pruned', 'mean'), mean_alt_swapped=('alt_swapped', 'mean'),
        mean_alt_untested=('alt_untested', 'mean'),
        mean_dev_alt_untested=('dev_alt_untested', 'mean'),
        mean_drift_genuine=('drift_genuine', 'mean'), mean_drift_fraud=('drift_fraud', 'mean'),
        mean_elapsed_s=('elapsed_s', 'mean'), mean_update_s=('update_s', 'mean'),
        mean_latency_p99_ms=('dev_latency_p99_ms', 'mean')).reset_index()
    atomic_csv(out / 'summary.csv', summary)
    print(summary.to_string(index=False))


def _init(data, delay):
    global _DELAY
    init_worker(data)
    _DELAY = delay


if __name__ == '__main__':
    main()
