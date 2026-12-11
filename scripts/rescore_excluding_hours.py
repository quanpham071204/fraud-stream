"""Re-score saved dev scores of run_per_class_hat.py on a subset of hours.

PaySim dev contains hours (04-08) where every transaction is fraud; a model
that isolates them reaches daily Pr@k ~0.14 from them alone. This script
recomputes tie-aware daily Pr@k (same metric, k from the prefix fraud rate
and the subset size) after excluding --exclude-hours, as a sensitivity
analysis. It first checks that re-scoring the full dev set reproduces the
saved precision_at_k of each run exactly.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fraudstream.evaluation import precision_recall_at_k
from fraudstream.labels import TIME_COL

PREFIX_RATE = 0.0019974531702644164


def daily(dev):
    m = precision_recall_at_k(dev, pd.Timedelta(hours=24), PREFIX_RATE, alpha=1., drop_partial=True)
    if len(m) != 4:
        raise RuntimeError('Expected four daily dev chunks')
    return m


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run_dir', type=Path)
    p.add_argument('--exclude-hours', nargs='+', type=int, default=[2, 3, 4, 5, 6, 7, 8])
    a = p.parse_args()
    rows = []
    for f in sorted(a.run_dir.glob('*_dev_scores.csv.gz')):
        run = json.loads(f.with_name(f.name.replace('_dev_scores.csv.gz', '.json')).read_text(encoding='utf-8'))
        dev = pd.read_csv(f, parse_dates=[TIME_COL], float_precision='round_trip')  # exact ties
        full = daily(dev)
        if not np.isclose(full.precision.mean(), run['precision_at_k'], rtol=0, atol=1e-12):
            raise RuntimeError(f'{f.name}: re-scored Pr@k differs from the saved run')
        keep = ~dev[TIME_COL].dt.hour.isin(a.exclude_hours)
        sub = daily(dev[keep])
        rows.append(dict(model=run['model'], max_share_to_split=run['max_share_to_split'], model_seed=run['model_seed'],
                         precision_full=full.precision.mean(), precision_excl=sub.precision.mean(),
                         recall_excl=sub.recall.mean(), tied_excl=sub.tied.mean(), k_excl=sub.k.mean(),
                         fraud_rate_excl=sub.n_fraud.sum() / sub.n.sum(), n_excl=int(sub.n.sum()),
                         fraud_excl=int(sub.n_fraud.sum())))
    s = pd.DataFrame(rows)
    out = a.run_dir / f'rescored_excl_{"-".join(map(str, a.exclude_hours))}.csv'
    s.to_csv(out, index=False)
    pd.set_option('display.width', 200)
    s['max_share_to_split'] = s.max_share_to_split.fillna(-1)
    print(s.groupby(['model', 'max_share_to_split'])[['precision_full', 'precision_excl', 'recall_excl', 'tied_excl']]
          .mean().round(4).to_string())
    print('subset: n', s.n_excl.iloc[0], 'fraud', s.fraud_excl.iloc[0], 'rate', round(s.fraud_rate_excl.iloc[0], 5),
          'mean k', round(s.k_excl.iloc[0], 1))
    if not {'hat', 'pchat'} <= set(s.model):
        print('wrote', out)
        return
    piv = s.pivot_table(index='model_seed', columns=['model', 'max_share_to_split'], values='precision_excl')
    for share in sorted(s.max_share_to_split.unique()):
        d = piv[('pchat', share)] - piv[('hat', share)]
        print(f'share {share}: pchat - hat (excl) mean {d.mean():.4f}, pchat worse in {(d < 0).sum()}/5,',
              'per seed', d.round(4).tolist())
    print('wrote', out)


if __name__ == '__main__':
    main()
