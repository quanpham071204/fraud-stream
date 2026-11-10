"""Tune three HAT variants on dev using the project's delayed-label loop.

Run from the repository root after: python -m pip install -e . optuna
Example: python scripts/tune_hat.py --trials 30 --fraction 1 --seed 42 --label-seed 0

Search ranges below are proposed defaults, not protocol requirements.
Every trial learns continuously over prefix (0-50%), scores dev (20-50%),
and leaves suffix predictions/evaluation unused. Dev labels may be learned
when they arrive, exactly as in run_hat_defaults.py.
--trials is the target number of COMPLETE trials per variant, including
previously saved trials. Run only one process per output directory.

Workaround for River's zero-denominator model-size estimator: each trial
sets memory_estimate_period=len(prefix)+1. The current prequential loop
learns each row at most once with default weight 1, so periodic memory
checks cannot run during prefix. This defers periodic memory enforcement;
it does not repair River. Apply the same setting to baseline comparisons.
"""

from __future__ import annotations

import argparse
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
from fraudstream.tuning import assert_no_suffix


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


def make_objective(prefix, features, splits, chunk, rate, args, variant, folder):
    def objective(trial):
        params = model_params(trial, variant, args.seed)
        params["memory_estimate_period"] = len(prefix) + 1
        trial.set_user_attr("model_params", params)
        trial.set_user_attr("label_seed", args.label_seed)
        print(f"\n{variant}: trial {trial.number}, params={params}", flush=True)
        model = tree.HoeffdingAdaptiveTreeClassifier(**params)
        records = prequential(prefix, model, features, track_memory=args.track_memory)
        elapsed = float(records.attrs["elapsed_s"])
        trial.set_user_attr("elapsed_s", elapsed)
        trial.set_user_attr("n_leaves", int(model.n_leaves))
        trial.set_user_attr("height", int(model.height))
        trial.set_user_attr("peak_memory_mb", records.attrs.get("peak_memory_mb"))
        trial.set_user_attr("slow_trial", elapsed >= args.slow_trial_seconds)
        trial.set_user_attr("runtime_note", (
            f"Loop exceeded configured {args.slow_trial_seconds:g}s flag; inspect runtime."
            if elapsed >= args.slow_trial_seconds else ""))
        dev_records = segment(records, splits, "dev")
        assert_no_suffix(dev_records, splits, "dev records")  # suffix is never scored here
        chunks = precision_recall_at_k(
            dev_records, chunk, rate, alpha=args.alpha, drop_partial=True)
        if chunks.empty:
            raise ValueError("No dev chunks remain; use more data.")
        if "tied" not in chunks:
            raise ValueError("Update fraudstream.evaluation to the tie-aware version first.")
        for chunk_start, group in iter_chunks(dev_records, chunk, drop_partial=True):
            chunks.loc[chunk_start, "score_nunique"] = group["score"].nunique()
        score = float(chunks["precision"].mean())
        if not math.isfinite(score):
            raise ValueError("Non-finite mean dev Pr@k.")
        for metric in ("precision", "recall"):
            valid = chunks[metric].dropna()
            reliable = len(valid) >= MIN_CI_CHUNKS
            # Do not publish bootstrap bounds from too few chunks.
            if reliable:
                mean, low, high = block_bootstrap_ci(valid, seed=0)
            else:
                mean, low, high = valid.mean(), float("nan"), float("nan")
            trial.set_user_attr(metric + "_ci_reliable", reliable)
            for key, value in ((metric, mean), (metric + "_ci_low", low),
                               (metric + "_ci_high", high)):
                trial.set_user_attr(key, finite_or_none(value))
        trial.set_user_attr("elapsed_s", elapsed)
        trial.set_user_attr("n_chunks", len(chunks))
        trial.set_user_attr("ci_reliable", all(
            trial.user_attrs[m + "_ci_reliable"] for m in ("precision", "recall")))
        trial.set_user_attr("tied_at_k", int(chunks["tied"].max()))
        trial.set_user_attr("tied_at_k_per_chunk", [int(v) for v in chunks["tied"]])
        trial.set_user_attr("score_nunique", [int(v) for v in chunks["score_nunique"]])
        trial.set_user_attr("chunk_starts", [str(v) for v in chunks.index])
        trial.set_user_attr("constant_score_chunks", int((chunks.score_nunique == 1).sum()))
        for key in ("labels_learned", "fraud_labels_learned"):
            trial.set_user_attr(key, int(records.attrs[key]))
        chunks.to_csv(folder / f"trial_{trial.number:03d}_chunks.csv", index_label="chunk_start")
        print(f"Dev Pr@k={score:.6f}, chunks={len(chunks)}, loop={elapsed:.1f}s", flush=True)
        return score
    return objective


def export_study(study, folder):
    study.trials_dataframe().to_csv(folder / "trials.csv", index=False)
    complete = study.get_trials(states=(optuna.trial.TrialState.COMPLETE,))
    if not complete:
        return None
    best = study.best_trial
    defaults = [t for t in complete if t.user_attrs.get("is_default", False)]
    default_precision = defaults[0].value if defaults else None
    result = {
        "study_name": study.study_name,
        "complete_trials": len(complete),
        "best_trial": best.number,
        "best_dev_precision": best.value,
        "default_dev_precision": default_precision,
        "improvement_over_default": (
            best.value - default_precision if default_precision is not None else None),
        "model_params": best.user_attrs["model_params"],
        "metrics": best.user_attrs,
        "note": "Selected on dev; these are not final suffix test results.",
    }
    write_json(folder / "best_params.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data/paysim.csv"))
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--label-seed", type=int, default=0,
                        help="Fixed delayed-label seed, independent of the HAT seed")
    parser.add_argument("--track-memory", action="store_true",
                        help="Record Python peak memory with tracemalloc (slower)")
    parser.add_argument("--slow-trial-seconds", type=float, default=3600,
                        help="Flag long trials for review without stopping them")
    parser.add_argument("--trials", type=int, default=30,
                        help="Target COMPLETE trials per variant, including saved trials")
    parser.add_argument("--variant", choices=["all", *VARIANTS], default="all")
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--output", type=Path, default=Path("results/hat_optuna_v4"))
    args = parser.parse_args()
    if not hasattr(evaluation, "expected_hits_at_k"):
        parser.error("Update fraudstream.evaluation to the tie-aware version first")
    if not 0 < args.fraction <= 1:
        parser.error("--fraction must be in (0, 1]")
    if args.trials < 1:
        parser.error("--trials must be positive")
    if not math.isfinite(args.slow_trial_seconds) or args.slow_trial_seconds <= 0:
        parser.error("--slow-trial-seconds must be finite and positive")
    if not math.isfinite(args.alpha) or args.alpha <= 0:
        parser.error("--alpha must be finite and positive")

    print("Loading and preprocessing PaySim...", flush=True)
    df, features = load_paysim(str(args.data))
    total = len(df)
    n = int(total * args.fraction)
    if n < 10:
        parser.error("Too few transactions after preprocessing/selection")
    df = df.iloc[:n].copy()
    delay = protocol_delay(df)
    df = add_protocol_labels(df, delay, seed=args.label_seed)
    splits = protocol_splits(df)
    prefix = segment(df, splits, "prefix").copy()
    # Protocol: tuning sees only the 0-50% prefix; the suffix is locked.
    assert_no_suffix(prefix, splits, "tuning prefix")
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
        "prefix_fraud_rate": rate, "seed": args.seed,
        "label_seed": args.label_seed,
        "sampler_seed": 42, "bootstrap_seed": 0,
        "max_share_to_split": 1.0,
        "track_memory": args.track_memory,
        "slow_trial_seconds": args.slow_trial_seconds,
        "memory_estimate_period": len(prefix) + 1,
        "memory_workaround": "defer periodic memory checks beyond prefix; no periodic cap enforcement",
        "fraction": args.fraction, "alpha": args.alpha, "features": list(features),
        "prefix_sha256": data_hash, "code_sha256": code_hash.hexdigest(),
        "search_space": SEARCH_SPACE,
        "default_params": DEFAULT_PARAMS,
        "tie_policy": "expected hits under uniform random tie breaking at k",
        "versions": {"python": platform.python_version(), "river": river.__version__,
                     "optuna": optuna.__version__, "pandas": pd.__version__,
                     "numpy": np.__version__},
        "objective": "mean dev chunk precision@k; delayed-label continuous learning",
    }
    del df
    args.output.mkdir(parents=True, exist_ok=True)
    meta_path = args.output / "run_metadata.json"
    if meta_path.exists():
        if json.loads(meta_path.read_text(encoding="utf-8")) != metadata:
            parser.error("Saved run differs in data/config/code. Use a different --output directory.")
    else:
        write_json(meta_path, metadata)
    print(f"Rows selected: {n:,}/{total:,}; prefix: {len(prefix):,}; D={delay}; "
          f"dev chunks={n_chunks}; HAT seed={args.seed}; label seed={args.label_seed}", flush=True)
    print(f"River workaround: memory_estimate_period={len(prefix) + 1}; "
          "periodic memory checks deferred beyond prefix. Monitor RAM usage.", flush=True)

    selected = list(VARIANTS) if args.variant == "all" else [args.variant]
    for variant in selected:
        folder = args.output / variant
        folder.mkdir(parents=True, exist_ok=True)
        storage = "sqlite:///" + (folder / "study.sqlite3").resolve().as_posix()
        study = optuna.create_study(
            study_name=f"HAT_{variant}_{VARIANTS[variant][1]}_v4",
            storage=storage, load_if_exists=True, direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=42),
            pruner=optuna.pruners.NopPruner(),
        )
        if not study.trials:
            defaults = dict(DEFAULT_PARAMS)
            if VARIANTS[variant][1] == "mc":
                defaults.pop("nb_threshold")  # MC fixes it to 0 in model_params.
            study.enqueue_trial(defaults, user_attrs={"is_default": True})
        done = len(study.get_trials(states=(optuna.trial.TrialState.COMPLETE,)))
        remaining = max(0, args.trials - done)
        print(f"\n{variant}: {done} complete, {remaining} additional trials", flush=True)
        try:
            study.optimize(
                make_objective(prefix, features, splits, chunk, rate, args, variant, folder),
                n_trials=remaining, n_jobs=1, gc_after_trial=True,
                callbacks=[lambda current, trial: export_study(current, folder)],
            )
        finally:
            export_study(study, folder)

    # Include all available variants, also when they were tuned in separate runs.
    rows = []
    for variant in VARIANTS:
        best_path = args.output / variant / "best_params.json"
        if best_path.exists():
            best = json.loads(best_path.read_text(encoding="utf-8"))
            rows.append({"variant": variant, "complete_trials": best["complete_trials"],
                         "best_trial": best["best_trial"],
                         "default_precision": best["default_dev_precision"],
                         "improvement_over_default": best["improvement_over_default"],
                         **{key: best["metrics"].get(key) for key in (
                             "precision", "precision_ci_low", "precision_ci_high",
                             "recall", "recall_ci_low", "recall_ci_high", "elapsed_s",
                             "ci_reliable", "tied_at_k", "score_nunique",
                             "n_leaves", "height", "label_seed", "peak_memory_mb",
                             "slow_trial", "runtime_note")},
                         **best["model_params"]})
    if rows:
        summary = pd.DataFrame(rows)
        summary.to_csv(args.output / "summary.csv", index=False)
        print("\n=== BEST CONFIGURATIONS ON DEV (selection scores) ===")
        print(summary.to_string(index=False))
    print(f"\nResults: {args.output.resolve()}")
    print("Resume keeps completed trials. A restarted TPE sampler may propose a different "
          "sequence than an uninterrupted run. Suffix evaluation is a separate step.")


if __name__ == "__main__":
    main()
