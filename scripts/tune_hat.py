"""Two-stage HAT DEV tuning. Run one coordinator per output directory.
Parallel stage 1 uses batched TPE; resume may change proposal sequence.
Default is variant-conditioned, with max_share_to_split=1.0.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import time
import hashlib
import inspect
import json
import math
import platform
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import river
from river import tree

from fraudstream import datasets, evaluation, labels
from fraudstream.datasets import CONFIGS, load_paysim
from fraudstream.evaluation import (
    MIN_CI_CHUNKS, block_bootstrap_ci, iter_chunks, precision_recall_at_k, prequential,
)
from fraudstream.labels import (
    add_protocol_labels, protocol_delay, protocol_splits, segment,
)


VARIANTS = {
    "info_gain": ("info_gain", "nba"),
    "gini": ("gini", "mc"),
    "hellinger": ("hellinger", "nba"),
}
# Suggested search space: agree these ranges with the team before the final run.
SEARCH_SPACE = {
    "grace_period": [50, 100, 200, 500, 1000],
    "delta": [1e-9, 1e-3],  # log-uniform
    "tau": [0.01, 0.10],
    "nb_threshold": [0, 10, 30, 100],
}
DEFAULT_PARAMS = {
    "grace_period": 200, "delta": 1e-7, "tau": 0.05, "nb_threshold": 0,
}


def write_json(path, payload):
    """Atomic writes avoid half-written result files on interruption."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def finite_or_none(value):
    value = float(value)
    return value if math.isfinite(value) else None


def model_params(trial, variant, seed):
    criterion, leaf = VARIANTS[variant]
    params = {
        "split_criterion": criterion,
        "leaf_prediction": leaf,
        "seed": seed,
        "max_share_to_split": 1.0,  # Fixed for all variants, including default trials.
        "grace_period": trial.suggest_categorical(
            "grace_period", SEARCH_SPACE["grace_period"]),
        "delta": trial.suggest_float("delta", *SEARCH_SPACE["delta"], log=True),
        "tau": trial.suggest_float("tau", *SEARCH_SPACE["tau"]),
        # Naive Bayes is unused by MC; do not waste a search dimension on it.
        "nb_threshold": (trial.suggest_categorical(
            "nb_threshold", SEARCH_SPACE["nb_threshold"]) if leaf == "nba" else 0),
    }
    return params



_DATA = None

def file_hash(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def init_worker(prefix, features, splits, chunk, rate, track_memory):
    global _DATA
    _DATA = prefix, features, splits, chunk, rate, track_memory

def evaluate(params, seed):
    prefix, features, splits, chunk, rate, track_memory = _DATA
    model = tree.HoeffdingAdaptiveTreeClassifier(**dict(params, seed=seed, memory_estimate_period=len(prefix)+1))
    records = prequential(prefix, model, features, track_memory=track_memory)
    dev = segment(records, splits, "dev")
    chunks = precision_recall_at_k(dev, chunk, rate, alpha=1.0, drop_partial=True)
    if len(chunks) != 4 or "tied" not in chunks or not np.isfinite(chunks.precision).all():
        raise RuntimeError("Invalid dev metrics")
    for start, group in iter_chunks(dev, chunk, drop_partial=True):
        chunks.loc[start, "score_nunique"] = group.score.nunique()
    row = dict(model_seed=seed, label_seed=0, precision_at_k=float(chunks.precision.mean()),
               recall_at_k=float(chunks.recall.mean()), n_chunks=len(chunks),
               ci_reliable=len(chunks)>=MIN_CI_CHUNKS, max_tied_at_k=int(chunks.tied.max()),
               n_leaves=int(model.n_leaves), height=int(model.height), elapsed_s=float(records.attrs["elapsed_s"]))
    for key in ("labels_learned", "fraud_labels_learned", "peak_memory_mb"):
        value = records.attrs.get(key)
        row[key] = finite_or_none(value) if value is not None else None
    return row, chunks.rename_axis("chunk_start").reset_index()

def atomic_csv(frame, path):
    tmp = path.with_suffix(".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)

def default_params(variant):
    criterion, leaf = VARIANTS[variant]
    return dict(DEFAULT_PARAMS, split_criterion=criterion, leaf_prediction=leaf, max_share_to_split=1.0)

def key(params):
    return json.dumps(params, sort_keys=True)

def stage1(study, variant, folder, pool, args):
    # One coordinator owns SQLite; workers only evaluate models.
    for t in study.get_trials(states=(optuna.trial.TrialState.RUNNING,)):
        study.tell(t.number, state=optuna.trial.TrialState.FAIL)
    if not study.trials:
        defaults = dict(DEFAULT_PARAMS)
        if variant == "gini": defaults.pop("nb_threshold")
        study.enqueue_trial(defaults, user_attrs={"is_default": True})
    complete = lambda: study.get_trials(states=(optuna.trial.TrialState.COMPLETE,))
    while len(complete()) < args.trials:
        batch = []
        for _ in range(min(args.workers, args.trials-len(complete()))):
            t = study.ask()
            params = model_params(t, variant, 0)
            params.pop("seed")
            t.set_user_attr("model_params", params)
            batch.append((t, pool.submit(evaluate, params, 0)))
        # Tell in proposal order for deterministic batch updates.
        for t, future in batch:
            row, chunks = future.result()
            atomic_csv(chunks.assign(trial=t.number, model_seed=0, label_seed=0), folder / f"stage1_trial_{t.number:03d}_chunks.csv")
            for k,v in row.items(): t.set_user_attr(k,v)
            study.tell(t, row["precision_at_k"])
            atomic_csv(study.trials_dataframe(), folder / "stage1_trials.csv")
            print(f"{variant} trial {t.number}: {row['precision_at_k']:.6f}", flush=True)
    atomic_csv(study.trials_dataframe(), folder / "stage1_trials.csv")

def stage2(study, variant, folder, pool, args):
    complete = study.get_trials(states=(optuna.trial.TrialState.COMPLETE,))
    if len(complete) != args.trials: raise RuntimeError("Finish stage 1 first")
    candidates = {"default": default_params(variant)}
    seen = set()
    for t in sorted(complete, key=lambda t: (-t.value,t.number)):
        params = t.user_attrs["model_params"]
        if key(params) in seen: continue
        seen.add(key(params))
        candidates[f"trial_{t.number:03d}"] = params
        if len(seen)==5: break
    if len(seen)!=5: raise RuntimeError("Fewer than five unique configurations")
    manifest = folder / "stage2_manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != candidates: raise RuntimeError("Stage 2 manifest changed")
    write_json(manifest,candidates)
    jobs = {}; rows=[]; frames=[]; aliases={}
    for name, params in candidates.items():
        canonical = aliases.setdefault(key(params),name)
        if canonical != name: continue
        for seed in range(5):
            stem = folder / f"stage2_{name}_seed{seed}"
            if stem.with_suffix(".json").exists():
                row=json.loads(stem.with_suffix(".json").read_text()); chunks=pd.read_csv(stem.with_suffix(".csv"))
                if row["model_seed"]!=seed or len(chunks)!=4 or not math.isclose(chunks.precision.mean(),row["precision_at_k"],abs_tol=1e-12): raise RuntimeError("Invalid cached result")
                rows.append(dict(row,config=name)); frames.append(chunks.assign(config=name,model_seed=seed,label_seed=0))
            else: jobs[pool.submit(evaluate,params,seed)]=(name,seed,stem)
    for future in as_completed(jobs):
        name,seed,stem=jobs[future]; row,chunks=future.result()
        atomic_csv(chunks,stem.with_suffix(".csv")); write_json(stem.with_suffix(".json"),row)
        rows.append(dict(row,config=name)); frames.append(chunks.assign(config=name,model_seed=seed,label_seed=0))
        print(f"{variant} {name} seed={seed}: {row['precision_at_k']:.6f}",flush=True)
    scores=pd.DataFrame(rows); chunks=pd.concat(frames,ignore_index=True)
    for name,params in candidates.items():
        canonical=aliases[key(params)]
        if canonical!=name:
            scores=pd.concat([scores,scores[scores.config==canonical].assign(config=name)],ignore_index=True)
            chunks=pd.concat([chunks,chunks[chunks.config==canonical].assign(config=name)],ignore_index=True)
    summary=scores.groupby("config").precision_at_k.agg(mean_precision_at_k="mean",sd_precision_at_k="std",n_seeds="count").reset_index()
    if not summary.n_seeds.eq(5).all(): raise RuntimeError("Incomplete seeds")
    summary=summary.sort_values(["mean_precision_at_k","config"],ascending=[False,True])
    best=summary.iloc[0]; default=summary[summary.config=="default"].iloc[0]
    if math.isclose(best.mean_precision_at_k,default.mean_precision_at_k,rel_tol=0,abs_tol=1e-12): best=default
    atomic_csv(scores,folder/"stage2_seed_scores.csv"); atomic_csv(chunks,folder/"stage2_chunks.csv"); atomic_csv(summary,folder/"stage2_summary.csv")
    write_json(folder/"selected_params.json",dict(variant=variant,config=best.config,model_params=candidates[best.config],mean_dev_precision_at_k=float(best.mean_precision_at_k),model_seeds=list(range(5)),label_seed=0,note="DEV selection only"))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=Path("data/paysim.csv"))
    parser.add_argument("--output",type=Path,default=Path("results/hat_multiseed"))
    parser.add_argument("--stage",choices=["1","2","all"],default="all")
    parser.add_argument("--variant",choices=["all",*VARIANTS],default="all")
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--trials",type=int,choices=[30],default=30)
    parser.add_argument("--track-memory",action="store_true")
    args=parser.parse_args()
    args.label_seed=0; args.alpha=1.0; args.slow_trial_seconds=3600
    if args.workers<1: parser.error("workers must be positive")
    print("Loading and preprocessing PaySim...", flush=True)
    df, features = load_paysim(str(args.data))
    total = len(df)
    n = total
    if n < 10:
        parser.error("Too few transactions after preprocessing/selection")
    df = df.iloc[:n].copy()
    delay = protocol_delay(df)
    df = add_protocol_labels(df, delay, seed=args.label_seed)
    splits = protocol_splits(df)
    prefix = segment(df, splits, "prefix").copy()
    dev = segment(prefix, splits, "dev")
    if prefix.empty or dev.empty:
        parser.error("Empty prefix/dev; use more data")
    rate = float(prefix["TX_FRAUD"].mean())
    chunk = CONFIGS["paysim"].chunk
    groups = iter_chunks(dev, chunk, drop_partial=True)
    if not groups:
        parser.error("No dev chunks; use more data")
    n_chunks = len(groups)
    del groups, dev
    if n_chunks < MIN_CI_CHUNKS:
        print(f"NOTE: only {n_chunks} dev chunks; unreliable CI bounds will be omitted. "
              "Tuning may overfit these few chunks.", flush=True)
    if args.alpha * rate > 1:
        parser.error("alpha * prefix fraud rate exceeds 1; alert budget would exceed chunk size")

    # Prevent accidental resume with changed data, labels, code, or dependencies.
    data_hash = hashlib.sha256(
        pd.util.hash_pandas_object(prefix, index=True).values.tobytes()).hexdigest()
    code_hash = hashlib.sha256()
    for module in (datasets, labels, evaluation):
        code_hash.update(inspect.getsource(module).encode())
    code_hash.update(Path(__file__).read_bytes())
    metadata = {
        "selected_rows": len(df), "prefix_rows": len(prefix),
        "start": str(splits.start), "t20": str(splits.t20),
        "t0": str(splits.t0), "end": str(splits.end),
        "delay": str(delay), "chunk": str(chunk), "n_dev_chunks": n_chunks,
        "prefix_fraud_rate": rate, "seed": 0,
        "label_seed": args.label_seed,
        "sampler_seed": 42, "bootstrap_seed": 0,
        "max_share_to_split": 1.0,
        "track_memory": args.track_memory,
        "slow_trial_seconds": args.slow_trial_seconds,
        "memory_estimate_period": len(prefix) + 1,
        "memory_workaround": "defer periodic memory checks beyond prefix; no periodic cap enforcement",
        "fraction": 1.0, "alpha": args.alpha, "features": list(features),
        "dataset_sha256": file_hash(args.data), "prefix_sha256": data_hash, "code_sha256": code_hash.hexdigest(),
        "search_space": SEARCH_SPACE,
        "default_params": DEFAULT_PARAMS,
        "tie_policy": "expected hits under uniform random tie breaking at k",
        "versions": {"python": platform.python_version(), "river": river.__version__,
                     "optuna": optuna.__version__, "pandas": pd.__version__,
                     "numpy": np.__version__},
        "stage1_trials": args.trials, "stage2_seeds": list(range(5)),
        "objective": "mean dev chunk precision@k; delayed-label continuous learning",
    }
    del df
    if set(features) != {"TX_AMOUNT", "is_transfer", "hour_of_day"} or delay != pd.Timedelta(hours=28) or not math.isclose(rate, 0.0019974531702644164, abs_tol=1e-10) or chunk != pd.Timedelta(days=1) or n_chunks != 4 or not prefix[labels.TIME_COL].lt(splits.t0).all():
        raise RuntimeError("Protocol mismatch: check features, delay, rate, chunks and split")
    print(f"Features={features}; pi_prefix={rate:.12f}", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    meta_path = args.output / "run_metadata.json"
    if meta_path.exists():
        if json.loads(meta_path.read_text(encoding="utf-8")) != metadata:
            parser.error("Saved run differs in data/config/code. Use a different --output directory.")
    else:
        if any(args.output.iterdir()):
            raise RuntimeError("Nonempty output without metadata")
        write_json(meta_path, metadata)
    print(f"Rows selected: {n:,}/{total:,}; prefix: {len(prefix):,}; D={delay}; "
          f"dev chunks={n_chunks}; HAT seed=0; label seed={args.label_seed}", flush=True)
    print(f"River workaround: memory_estimate_period={len(prefix) + 1}; "
          "periodic memory checks deferred beyond prefix. Monitor RAM usage.", flush=True)

    selected = list(VARIANTS) if args.variant == "all" else [args.variant]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker,
                             initargs=(prefix,features,splits,chunk,rate,args.track_memory)) as pool:
        for variant in selected:
            folder=args.output/variant; folder.mkdir(exist_ok=True)
            db=folder/"stage1.sqlite3"
            if args.stage=="2" and not db.exists(): raise RuntimeError("Missing stage 1 database")
            study=optuna.create_study(study_name=f"hat_{variant}_multiseed",storage="sqlite:///"+db.resolve().as_posix(),load_if_exists=True,direction="maximize",sampler=optuna.samplers.TPESampler(seed=42),pruner=optuna.pruners.NopPruner())
            if args.stage in ("1","all"): stage1(study,variant,folder,pool,args)
            if args.stage in ("2","all"): stage2(study,variant,folder,pool,args)
    rows=[json.loads(p.read_text()) for p in args.output.glob("*/selected_params.json")]
    if rows: atomic_csv(pd.DataFrame(rows),args.output/"summary.csv")

if __name__ == "__main__":
    main()
