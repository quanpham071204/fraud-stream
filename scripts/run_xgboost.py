"""Run Protocol v2 XGBoost dev smoke/evaluation.

Example:
 python scripts/run_xgboost.py --data data/paysim.csv --segment dev --mode all \
   --out results/xgboost/dev.csv --drop-features hour_of_day

Suffix is intentionally disabled here: final evaluation requires a separate
locked-configuration workflow, not this smoke/dev script.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from fraudstream.batch import xgb_records
from fraudstream.datasets import CONFIGS, load_paysim
from fraudstream.evaluation import precision_recall_at_k, summarize
from fraudstream.labels import add_protocol_labels, protocol_delay, protocol_splits, segment


# Dev lifecycle after advisor feedback (2026-11-19, information parity):
# Static is frozen at t20; Expanding/Sliding retrain daily on matured labels.
DEV_LIFECYCLE = {
    'static': 'fit_at_t20_frozen',
    'expanding': 'fit_at_t20_then_daily_retrain_matured',
    'sliding': 'fit_at_t20_then_daily_retrain_matured_window_t20_minus_D',
}

TUNED_KEYS = {
    'max_depth', 'learning_rate', 'n_estimators',
    'subsample', 'colsample_bytree', 'scale_pos_weight',
}


def load_tuned_params(path: str) -> dict:
    """Read the six trial parameters from Optuna's best_params JSON."""
    source = Path(path)
    data = json.loads(source.read_text(encoding='utf-8'))
    if not isinstance(data, dict) or not isinstance(data.get('best_params'), dict):
        raise ValueError('expected JSON object with a best_params dictionary')
    params = data['best_params']
    missing = TUNED_KEYS - params.keys()
    unexpected = params.keys() - TUNED_KEYS
    if missing or unexpected:
        raise ValueError(f'best_params mismatch: missing={sorted(missing)}, '
                         f'unexpected={sorted(unexpected)}')
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in params.values()):
        raise ValueError('all six best_params values must be numeric')
    if not isinstance(params['max_depth'], int) or not isinstance(params['n_estimators'], int):
        raise ValueError('max_depth and n_estimators must be integers')
    if params['max_depth'] < 1 or params['n_estimators'] < 1 or params['learning_rate'] <= 0 or params['scale_pos_weight'] <= 0:
        raise ValueError('invalid positive-valued XGBoost parameter')
    if not (0 < params['subsample'] <= 1 and 0 < params['colsample_bytree'] <= 1):
        raise ValueError('subsample and colsample_bytree must be in (0, 1]')
    return dict(params)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True)
    parser.add_argument('--out', default='results/xgboost/dev.csv')
    parser.add_argument('--mode', choices=('all', 'static', 'expanding', 'sliding'), default='all')
    parser.add_argument('--segment', choices=('dev',), default='dev',
                        help='Dev only: suffix must be evaluated with locked params separately')
    parser.add_argument('--drop-features', default='')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--label-seed', type=int, default=0)
    parser.add_argument('--n-estimators', type=int, default=100)
    parser.add_argument('--max-depth', type=int, default=4)
    parser.add_argument('--learning-rate', type=float, default=0.1)
    parser.add_argument('--save-scores', action='store_true',
                        help='also write dev scores per transaction and a run json per mode')
    parser.add_argument('--params-json', help='Optuna static_best_params.json; loads all six tuned hyperparameters')
    args = parser.parse_args()

    if args.params_json:
        try:
            params = load_tuned_params(args.params_json)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            parser.error(f'cannot load --params-json: {exc}')
    else:
        params = dict(n_estimators=args.n_estimators, max_depth=args.max_depth,
                      learning_rate=args.learning_rate)

    df, features = load_paysim(args.data)
    drop = [x.strip() for x in args.drop_features.split(',') if x.strip()]
    unknown = sorted(set(drop) - set(features))
    if unknown or len(drop) >= len(features) and set(drop) == set(features):
        parser.error(f'invalid drop-features: {drop}; available: {features}')
    features = [x for x in features if x not in set(drop)]
    delay = protocol_delay(df)
    df = add_protocol_labels(df, delay, seed=args.label_seed)
    splits = protocol_splits(df)
    prefix_rate = float(segment(df, splits, 'prefix')['TX_FRAUD'].mean())
    prefix = segment(df, splits, 'prefix').copy()
    cfg = CONFIGS['paysim']
    modes = ('static', 'expanding', 'sliding') if args.mode == 'all' else (args.mode,)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    chunk_rows = []
    print(f"XGBoost params={json.dumps(params, sort_keys=True)}", flush=True)

    print(f'rows={len(df)} dev_rows={len(segment(df, splits, "dev"))} '
          f'D={delay} features={features} prefix_fraud_rate={prefix_rate:.6f}', flush=True)
    for mode in modes:
        print(f'Running {mode} ...', flush=True)
        records = xgb_records(prefix, features, splits, delay, args.seed, mode,
                              'dev', params=params, retrain_every=cfg.retrain_every)
        metrics = summarize(records, cfg.chunk, prefix_rate)
        summary_rows.append(dict(mode=mode, seed=args.seed, segment='dev',
                                 features=','.join(features), delay=str(delay),
                                 label_seed=args.label_seed, prefix_fraud_rate=prefix_rate,
                                 alert_rate_source='prefix_0_50',
                                 cost_scope=records.attrs['cost_scope'],
                                 latency_method=records.attrs['latency_method'],
                                 dev_lifecycle=DEV_LIFECYCLE[mode],
                                 n_fits=records.attrs['n_fits'], **metrics))
        chunks = precision_recall_at_k(records, cfg.chunk, prefix_rate,
                                       drop_partial=True).reset_index()
        chunks.insert(0, 'mode', mode)
        chunks.insert(1, 'seed', args.seed)
        chunk_rows.append(chunks)
        print(f'  Pr@k={metrics["precision@k"]:.6f} '
              f'chunks={metrics["n_chunks"]} fits={records.attrs["n_fits"]} '
              f'update_s={records.attrs["update_s"]:.1f} '
              f'elapsed_s={records.attrs["elapsed_s"]:.1f}', flush=True)
        if args.save_scores:
            stem = out.with_name(out.stem + f'_{mode}')
            records[['TX_DATETIME', 'TX_FRAUD', 'score']].to_csv(
                stem.with_name(stem.name + '_dev_scores.csv.gz'), index=False, compression='gzip')
            stem.with_suffix('.json').write_text(json.dumps(dict(
                model=f'xgb_{mode}', max_share_to_split=None, model_seed=args.seed,
                precision_at_k=float(chunks.precision.mean()))), encoding='utf-8')
        # Save per-mode training audit, including exact matured cutoffs.
        audit = out.with_name(out.stem + f'_{mode}_training_log.json')
        audit.write_text(json.dumps(records.attrs['training_log'], default=str, indent=2),
                         encoding='utf-8')
    pd.DataFrame(summary_rows).to_csv(out, index=False)
    if chunk_rows:
        pd.concat(chunk_rows, ignore_index=True).to_csv(
            out.with_name(out.stem + '_chunks.csv'), index=False)
    manifest = {
        'segment': 'dev', 'mode': args.mode, 'features': features,
        'model_seed': args.seed, 'label_seed': args.label_seed,
        'params': params, 'params_json': args.params_json,
        'prefix_fraud_rate': prefix_rate,
        'alert_rate_source': 'prefix_0_50',
        'dev_lifecycle': {m: DEV_LIFECYCLE[m] for m in modes},
    }
    out.with_name(out.stem + '_config.json').write_text(
        json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'Wrote {out}', flush=True)


if __name__ == '__main__':
    main()
