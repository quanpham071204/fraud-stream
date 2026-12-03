"""Post-H1 exploratory DEV-only leaf/feature experiments. One coordinator per output directory."""
from __future__ import annotations
import argparse
import hashlib
import json
import platform
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import river
from river import tree, forest
from fraudstream import datasets, evaluation, labels
from fraudstream.datasets import CONFIGS, load_paysim
from fraudstream.evaluation import prequential, precision_recall_at_k, iter_chunks
from fraudstream.labels import TIME_COL, add_protocol_labels, protocol_delay, protocol_splits, segment

CONFIGS_LEAF = {f'E{i}': (leaf, night) for i, (night, leaf) in enumerate(
    ( (night, leaf) for night in (False, True) for leaf in ('mc', 'nb', 'nba')))}
BASELINE = {'hat': 'E0', 'arf': 'E2'}
EXPECTED_HASH = '16910f90577b0d981bf8ff289714510bb89bc71bff7d3f220f024e287e4eea6b'
FEATURES = ['TX_AMOUNT', 'is_transfer', 'hour_of_day']
_DATA = None


def digest(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def read_params(path, model):
    obj = json.loads(Path(path).read_text(encoding='utf-8'))
    if obj['label_seed'] != 0 or obj['model_seeds'] != list(range(5)):
        raise ValueError('Unexpected tuning seeds')
    p = dict(obj['model_params' if model == 'hat' else 'params'])
    if model == 'hat' and (p.get('split_criterion'), p.get('leaf_prediction')) != ('gini', 'mc'):
        raise ValueError('Expected selected Gini/MC HAT')
    if model == 'arf' and p.get('leaf_prediction', forest.ARFClassifier().leaf_prediction) != 'nba':
        raise ValueError('Expected NBA ARF baseline')
    return p


def assert_prefix(prefix, splits):
    if prefix.empty or not prefix[TIME_COL].lt(splits.t0).all():
        raise ValueError('Empty prefix or suffix leakage')


def add_night(frame):
    frame = frame.copy()
    h = frame['hour_of_day']
    frame['is_night'] = ((h >= 21) | (h <= 8)).astype(int)
    return frame


def make_model(model, params, experiment, seed, n):
    p = dict(params, leaf_prediction=CONFIGS_LEAF[experiment][0], seed=seed)
    if model == 'hat':
        return tree.HoeffdingAdaptiveTreeClassifier(**dict(p, memory_estimate_period=n+1))
    if model == 'arf':
        return forest.ARFClassifier(**p)
    raise ValueError(model)


def prepare(path):
    raw, features = load_paysim(str(path))
    splits, delay = protocol_splits(raw), protocol_delay(raw)
    if list(features) != FEATURES or delay != pd.Timedelta(hours=28):
        raise ValueError('Unexpected PaySim protocol')
    prefix = segment(add_protocol_labels(raw, delay, seed=0), splits, 'prefix').copy()
    assert_prefix(prefix, splits)
    rate = float(prefix['TX_FRAUD'].mean())
    if len(raw) != 2621525 or not np.isclose(rate, .0019974531702644164, rtol=0, atol=1e-14):
        raise ValueError('Unexpected dataset or prefix rate')
    return add_night(prefix), splits, rate, CONFIGS['paysim'].chunk


def init_worker(data):
    global _DATA
    _DATA = data


def evaluate(model, params, experiment, seed):
    prefix, splits, rate, chunk = _DATA
    assert_prefix(prefix, splits)
    leaf, night = CONFIGS_LEAF[experiment]
    features = FEATURES + (['is_night'] if night else [])
    estimator = make_model(model, params, experiment, seed, len(prefix))
    records = prequential(prefix, estimator, features)
    dev = segment(records, splits, 'dev')
    if not np.isfinite(dev.score).all():
        raise RuntimeError('Nonfinite scores')
    frames = []
    for duration in (chunk, pd.Timedelta(hours=6)):
        metrics = precision_recall_at_k(dev, duration, rate, alpha=1., drop_partial=True)
        if metrics.empty or not np.isfinite(metrics.precision).all():
            raise RuntimeError('Invalid metrics')
        for start, group in iter_chunks(dev, duration, drop_partial=True):
            metrics.loc[start, 'score_nunique'] = group.score.nunique()
        metrics['tied_over_k'] = metrics.tied / metrics.k
        frames.append(metrics.rename_axis('chunk_start').reset_index().assign(chunk_hours=duration.total_seconds()/3600))
    daily = frames[0]
    if len(daily) != 4:
        raise RuntimeError('Expected four daily dev chunks')
    row = dict(model=model, experiment=experiment, model_seed=seed, label_seed=0,
               leaf_prediction=leaf, is_night=night, baseline=experiment==BASELINE[model],
               precision_at_k=float(daily.precision.mean()), recall_at_k=float(daily.recall.mean()),
               max_tied_at_k=int(daily.tied.max()), mean_score_nunique=float(daily.score_nunique.mean()),
               mean_tied_over_k=float(daily.tied_over_k.mean()), n_chunks=len(daily),
               elapsed_s=float(records.attrs['elapsed_s']), update_s=float(records.attrs['update_s']),
               dev_latency_p99_ms=float(dev.latency_ms.quantile(.99)),
               n_leaves=int(estimator.n_leaves) if model=='hat' else None,
               height=int(estimator.height) if model=='hat' else None)
    return row, pd.concat(frames, ignore_index=True).assign(model=model, experiment=experiment, model_seed=seed, label_seed=0)


def atomic_json(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def atomic_csv(path, frame):
    tmp = path.with_suffix('.tmp')
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', required=True, type=Path)
    p.add_argument('--hat-params', type=Path, default=Path('results/hat_multiseed/gini/selected_params.json'))
    p.add_argument('--arf-params', type=Path, default=Path('results/arf/optuna_final/selected_params.json'))
    p.add_argument('--output', type=Path, default=Path('results/hat_arf_leaf_experiments/stage1'))
    p.add_argument('--models', nargs='+', choices=['hat','arf'], default=['hat','arf'])
    p.add_argument('--experiments', nargs='+', choices=list(CONFIGS_LEAF), default=list(CONFIGS_LEAF))
    p.add_argument('--seeds', nargs='+', type=int, choices=range(5), default=[0])
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--baseline-only', action='store_true')
    a = p.parse_args()
    if a.workers < 1: p.error('workers must be positive')
    if river.__version__ != '0.26.1': p.error('Expected River 0.26.1')
    if digest(a.data) != EXPECTED_HASH: p.error('Dataset SHA256 mismatch')
    paths = {'hat': a.hat_params, 'arf': a.arf_params}
    params = {m: read_params(path,m) for m,path in paths.items()}
    meta = dict(dataset_sha256=EXPECTED_HASH, params=params, params_hashes={m:digest(path) for m,path in paths.items()},
                river=river.__version__, numpy=np.__version__, pandas=pd.__version__, python=platform.python_version(),
                source_hashes={Path(f).name:digest(f) for f in [__file__,datasets.__file__,evaluation.__file__,labels.__file__]},
                label_seed=0, alpha=1., delay_hours=28, features=FEATURES, primary_chunk_hours=24,
                cost_scope='prefix training and scoring; latency dev only', scope='post-H1 exploratory dev only')
    out = a.output; out.mkdir(parents=True, exist_ok=True)
    lock = out/'run_metadata.json'
    if lock.exists() and json.loads(lock.read_text(encoding='utf-8')) != meta:
        p.error('Output metadata mismatch; use a new output directory')
    atomic_json(lock,meta)
    jobs = sorted(set((m,e,s) for m in a.models for e in ([BASELINE[m]] if a.baseline_only else a.experiments) for s in a.seeds))
    def paths_for(job):
        stem = '_'.join(map(str,job))
        return out/f'{stem}.json', out/f'{stem}_chunks.csv'
    pending = []
    for job in jobs:
        j,c = paths_for(job)
        if not (j.exists() and c.exists()): pending.append(job)
    if pending:
        data = prepare(a.data)
        with ProcessPoolExecutor(max_workers=a.workers, initializer=init_worker, initargs=(data,)) as pool:
            futures = {pool.submit(evaluate,m,params[m],e,s):(m,e,s) for m,e,s in pending}
            for f in as_completed(futures):
                job=futures[f]; row,chunks=f.result(); j,c=paths_for(job)
                atomic_csv(c,chunks); atomic_json(j,row)
                print(job, row['precision_at_k'], flush=True)
    rows=[]; chunks=[]
    for j in sorted(out.glob('*_E[0-5]_[0-4].json')):
        c=j.with_name(j.stem+'_chunks.csv')
        if not c.exists(): raise RuntimeError(f'Missing {c}')
        row=json.loads(j.read_text(encoding='utf-8')); frame=pd.read_csv(c)
        if len(frame[frame.chunk_hours==24])!=4: raise RuntimeError(f'Invalid {c}')
        rows.append(row); chunks.append(frame)
    scores=pd.DataFrame(rows)
    atomic_csv(out/'seed_scores.csv',scores)
    atomic_csv(out/'chunks.csv',pd.concat(chunks,ignore_index=True))
    summary=scores.groupby(['model','experiment','leaf_prediction','is_night','baseline']).agg(
        mean_precision_at_k=('precision_at_k','mean'), sd_precision_at_k=('precision_at_k','std'),
        mean_recall_at_k=('recall_at_k','mean'), n_seeds=('model_seed','nunique'),
        max_tied_at_k=('max_tied_at_k','max'), mean_score_nunique=('mean_score_nunique','mean'),
        mean_tied_over_k=('mean_tied_over_k','mean'), mean_elapsed_s=('elapsed_s','mean')).reset_index()
    atomic_csv(out/'summary.csv',summary)
    print(summary.to_string(index=False))


if __name__=='__main__':
    main()
