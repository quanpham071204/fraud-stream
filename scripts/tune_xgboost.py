"""Tune Protocol v2 XGBoost on PaySim dev ONLY (never suffix).

Example:
 python scripts/tune_xgboost.py --data data/paysim.csv --mode all \
   --trials 30 --out-dir results/xgboost/optuna

Resume uses per-mode SQLite storage. Keep dataset/features/seeds/search space
unchanged when resuming; the script rejects conflicting study metadata.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import optuna
import pandas as pd

from fraudstream.batch import xgb_records
from fraudstream.datasets import CONFIGS, load_paysim
from fraudstream.evaluation import precision_recall_at_k
from fraudstream.labels import (
    TIME_COL, add_protocol_labels, protocol_delay, protocol_splits, segment
)

MODES = ("static", "expanding", "sliding")
SPACE_VERSION = "xgb-v1-depth3-10-est50-300-spw1-100"


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def search_space(trial: optuna.Trial) -> dict:
    return {
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "n_estimators": trial.suggest_int("n_estimators", 50, 300),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "scale_pos_weight": trial.suggest_float("scale_pos_weight", 1.0, 100.0, log=True),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--mode", choices=("all",) + MODES, default="all")
    p.add_argument("--trials", type=int, default=30,
                   help="TARGET completed trials per mode, including resumed trials")
    p.add_argument("--out-dir", default="results/xgboost/optuna")
    p.add_argument("--seed", type=int, default=0, help="first XGBoost seed")
    p.add_argument("--model-seeds", type=int, default=1,
                   help="number of consecutive XGBoost seeds to average per trial")
    p.add_argument("--label-seed", type=int, default=0)
    p.add_argument("--sampler-seed", type=int, default=42)
    p.add_argument("--drop-features", default="")
    p.add_argument("--alpha", type=float, default=1.0)
    args = p.parse_args()
    if args.trials < 1 or args.model_seeds < 1 or args.alpha <= 0:
        p.error("--trials and --model-seeds must be positive; --alpha > 0")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df, features = load_paysim(args.data)
    drop = [s.strip() for s in args.drop_features.split(",") if s.strip()]
    if set(drop) - set(features):
        p.error(f"unknown features: {sorted(set(drop) - set(features))}")
    features = [f for f in features if f not in set(drop)]
    if not features:
        p.error("cannot drop all features")

    delay = protocol_delay(df)
    df = add_protocol_labels(df, delay, seed=args.label_seed)
    splits = protocol_splits(df)
    prefix = segment(df, splits, "prefix").copy()
    # Guard BEFORE the first trial. This is the ONLY frame passed to xgb_records.
    if prefix.empty or (prefix[TIME_COL] >= splits.t0).any():
        raise RuntimeError("tuning prefix is empty or contains suffix transactions")
    fraud_rate = float(segment(df, splits, "prefix")["TX_FRAUD"].mean())
    if not np.isfinite(fraud_rate) or fraud_rate <= 0:
        raise RuntimeError("invalid prefix fraud rate")
    cfg = CONFIGS["paysim"]
    seeds = list(range(args.seed, args.seed + args.model_seeds))
    modes = MODES if args.mode == "all" else (args.mode,)

    metadata = {
        "dataset_sha256": file_sha256(args.data),
        "rows": int(len(df)), "prefix_rows": int(len(prefix)),
        "t20": str(splits.t20), "t0": str(splits.t0),
        "delay": str(delay), "chunk": str(cfg.chunk),
        "retrain_every": str(cfg.retrain_every),
        "features": features, "alpha": args.alpha,
        "prefix_fraud_rate": fraud_rate,
        "alert_rate_source": "prefix_0_50",
        "dev_lifecycle": "fit_at_t20_then_score_only_table5",
        "model_seeds": seeds, "label_seed": args.label_seed,
        "sampler_seed": args.sampler_seed,
        "search_space_version": SPACE_VERSION,
        "objective": "mean over model seeds of mean dev daily precision@k",
        "split": "dev_only", "xgboost": __import__("xgboost").__version__,
        "optuna": optuna.__version__,
    }
    try:
        metadata["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        metadata["git_commit"] = None

    print(f"PaySim rows={len(df)} dev={len(segment(prefix, splits, 'dev'))} "
          f"D={delay} features={features} seeds={seeds} rate={fraud_rate:.6f}",
          flush=True)
    for mode in modes:
        meta_path = out_dir / f"{mode}_metadata.json"
        mode_meta = dict(metadata, mode=mode)
        if meta_path.exists():
            previous = json.loads(meta_path.read_text(encoding="utf-8"))
            # Commit can change while the experimental settings remain the same.
            for key in mode_meta:
                if key == "git_commit":
                    continue
                if previous.get(key) != mode_meta[key]:
                    raise RuntimeError(f"Cannot resume {mode}: changed {key}; "
                                       "use another --out-dir")
        else:
            if (out_dir / (mode + ".db")).exists():
                raise RuntimeError("Existing study DB lacks metadata; use another --out-dir")
            meta_path.write_text(json.dumps(mode_meta, indent=2, ensure_ascii=False),
                                 encoding="utf-8")

        storage = f"sqlite:///{(out_dir / (mode + '.db')).resolve().as_posix()}"
        study = optuna.create_study(
            study_name=f"xgb_{mode}", storage=storage, load_if_exists=True,
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=args.sampler_seed),
        )

        def objective(trial: optuna.Trial) -> float:
            params = search_space(trial)
            seed_scores = []
            began = time.perf_counter()
            for seed in seeds:
                records = xgb_records(
                    prefix, features, splits, delay, seed, mode, "dev",
                    params=params, retrain_every=cfg.retrain_every
                )
                chunks = precision_recall_at_k(
                    records, cfg.chunk, fraud_rate,
                    alpha=args.alpha, drop_partial=True
                )
                if chunks.empty:
                    raise ValueError("No dev chunks available for objective")
                value = float(chunks["precision"].mean())
                if not np.isfinite(value):
                    raise ValueError("Non-finite mean precision@k")
                seed_scores.append(value)
            trial.set_user_attr("seed_scores", seed_scores)
            trial.set_user_attr("elapsed_s", time.perf_counter() - began)
            trial.set_user_attr("n_model_seeds", len(seeds))
            return float(np.mean(seed_scores))

        completed = sum(t.state == optuna.trial.TrialState.COMPLETE
                        for t in study.trials)
        remaining = max(0, args.trials - completed)
        print(f"[{mode}] complete={completed}, remaining={remaining}", flush=True)

        def save_results(study: optuna.Study, _trial=None) -> None:
            study.trials_dataframe(attrs=(
                "number", "value", "datetime_start", "datetime_complete",
                "duration", "params", "user_attrs", "state"
            )).to_csv(out_dir / f"{mode}_trials.csv", index=False)
            completed_trials = [t for t in study.trials
                                if t.state == optuna.trial.TrialState.COMPLETE]
            if not completed_trials:
                return
            best = study.best_trial
            payload = {
                "mode": mode, "best_trial_number": best.number,
                "best_dev_precision_at_k": best.value,
                "best_params": best.params,
                "completed_trials": len(completed_trials),
                "model_seeds": seeds, "features": features,
                "sampler_seed": args.sampler_seed,
                "metadata_file": meta_path.name,
            }
            (out_dir / f"{mode}_best_params.json").write_text(
                json.dumps(payload, indent=2, ensure_ascii=False),
                encoding="utf-8"
            )

        save_results(study)
        if remaining:
            study.optimize(objective, n_trials=remaining,
                           callbacks=[save_results], gc_after_trial=True)
        save_results(study)
        if any(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials):
            print(f"[{mode}] best trial={study.best_trial.number} "
                  f"dev Pr@k={study.best_value:.6f}", flush=True)
    print(f"Saved studies, trials, params and metadata in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
