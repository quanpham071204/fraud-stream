"""Two-stage ARF tuning on PaySim Protocol v2, DEV only.

Stage 1: 30 Optuna COMPLETE trials, label seed 0, ARF seed 0.
Stage 2: top 5 UNIQUE Stage-1 configurations + untouched River ARF default,
         each evaluated on model seeds 0..4, label seed 0. Select by the
         five-seed mean daily dev precision@k; exact/numerical ties favor default.

Examples (PowerShell):
    python scripts/tune_arf.py --stage 1 --data data/paysim.csv --output results/arf/optuna_final
    python scripts/tune_arf.py --stage 2 --data data/paysim.csv --output results/arf/optuna_final --workers 2

Use a NEW output directory, not the old pilot study. The search space below is
proposed, not a protocol requirement. Suffix is NEVER supplied to prequential.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import platform
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import river
from river import forest

from fraudstream.datasets import CONFIGS, load_paysim
from fraudstream.evaluation import precision_recall_at_k, prequential
from fraudstream.labels import TIME_COL, add_protocol_labels, protocol_delay, protocol_splits, segment

SEARCH_SPACE = {
    "n_models": [5, 10, 15],
    "max_features": [1, 2, 3],
    "lambda_value": [2, 4, 6],
    "grace_period": [50, 100, 200],
}
SPACE_VERSION = "arf-v1-small-categorical"
STAGE1_TRIALS = 30
TOP_N = 5
MODEL_SEEDS = tuple(range(5))
LABEL_SEED = 0
TIE_ATOL = 1e-12
_WORKER = {}


def atomic_json(path: Path, obj) -> None:
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    temp = path.with_name(path.name + ".tmp")
    frame.to_csv(temp, index=False)
    temp.replace(path)


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def params_key(params: dict) -> str:
    return json.dumps(params, sort_keys=True, separators=(",", ":"))


def prepare(data_path: Path):
    raw, features = load_paysim(str(data_path))
    if "hour_of_day" not in features:
        raise RuntimeError(f"hour_of_day missing from features: {features}")
    if len(features) != 3:
        raise RuntimeError(f"Expected 3 PaySim features for search space, got {features}")
    delay = protocol_delay(raw)
    splits = protocol_splits(raw)
    raw_prefix = segment(raw, splits, "prefix")
    if raw_prefix.empty or not raw_prefix[TIME_COL].lt(splits.t0).all():
        raise RuntimeError("Suffix leakage or empty prefix")
    rate = float(raw_prefix["TX_FRAUD"].mean())
    if not math.isfinite(rate) or not 0 < rate < 1:
        raise RuntimeError("Invalid prefix fraud rate")
    # Apply delayed labels with the SAME seed and procedure as baseline.
    labeled = add_protocol_labels(raw, delay, seed=LABEL_SEED)
    prefix = segment(labeled, splits, "prefix").copy()
    if prefix.empty or not prefix[TIME_COL].lt(splits.t0).all():
        raise RuntimeError("Suffix leakage after adding labels")
    if segment(prefix, splits, "dev").empty:
        raise RuntimeError("Empty dev")
    return prefix, list(features), splits, delay, rate, CONFIGS["paysim"].chunk, len(raw)


def evaluate(prefix, features, splits, chunk, rate, alpha, params, seed):
    # {} intentionally means the actual River default ARFClassifier(seed=seed).
    model = forest.ARFClassifier(**params, seed=seed)
    records = prequential(prefix, model, features)
    dev = segment(records, splits, "dev")
    chunks = precision_recall_at_k(dev, chunk, rate, alpha=alpha, drop_partial=True)
    if chunks.empty or "tied" not in chunks:
        raise RuntimeError("No dev chunks or tie-aware Pr@k unavailable")
    score = float(chunks["precision"].mean())
    if not math.isfinite(score):
        raise RuntimeError("Non-finite mean dev Pr@k")
    stats = {
        "model_seed": seed,
        "label_seed": LABEL_SEED,
        "precision_at_k": score,
        "recall_at_k": float(chunks["recall"].mean()),
        "n_chunks": len(chunks),
        "elapsed_s": float(records.attrs["elapsed_s"]),
        "labels_learned": int(records.attrs["labels_learned"]),
        "fraud_labels_learned": int(records.attrs["fraud_labels_learned"]),
        "max_tied_at_k": int(chunks["tied"].max()),
    }
    return stats, chunks.rename_axis("chunk_start").reset_index()


def export_stage1(study, output):
    atomic_csv(output / "stage1_trials.csv", study.trials_dataframe())
    complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if complete:
        best = max(complete, key=lambda t: (t.value, -t.number))
        atomic_json(output / "stage1_best.json", {
            "trial": best.number, "dev_precision_at_k": best.value,
            "params": best.params, "complete_trials": len(complete),
            "note": "Stage 1 is screening only; NOT the final selected configuration",
        })


def stage1(study, output, prefix, features, splits, chunk, rate, alpha):
    completed = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
    if completed > STAGE1_TRIALS:
        raise RuntimeError("Study has more than 30 completed trials")
    if any(t.state in (optuna.trial.TrialState.RUNNING, optuna.trial.TrialState.WAITING)
           for t in study.trials):
        raise RuntimeError("Study has pending/running trials; resolve them before resuming")
    if any(t.state != optuna.trial.TrialState.COMPLETE for t in study.trials):
        raise RuntimeError("Study has failed/pruned trials; inspect before continuing")

    def objective(trial):
        params = {k: trial.suggest_categorical(k, choices) for k, choices in SEARCH_SPACE.items()}
        stats, chunks = evaluate(prefix, features, splits, chunk, rate, alpha, params, 0)
        trial.set_user_attr("seed_scores", [stats])
        atomic_csv(output / f"stage1_trial_{trial.number:03d}_chunks.csv",
                   chunks.assign(trial=trial.number, model_seed=0, label_seed=0))
        print(f"Stage 1 trial {trial.number}: Pr@k={stats['precision_at_k']:.6f}, "
              f"elapsed={stats['elapsed_s']:.1f}s", flush=True)
        return stats["precision_at_k"]

    remaining = STAGE1_TRIALS - completed
    print(f"Stage 1: {completed} COMPLETE; {remaining} remaining", flush=True)
    export_stage1(study, output)
    try:
        if remaining:
            study.optimize(objective, n_trials=remaining, n_jobs=1,
                           gc_after_trial=True,
                           callbacks=[lambda s, t: export_stage1(s, output)])
    finally:
        export_stage1(study, output)


def shortlist(study):
    complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if len(complete) != STAGE1_TRIALS:
        raise RuntimeError(f"Stage 2 requires exactly 30 COMPLETE Stage-1 trials; found {len(complete)}")
    ranked = sorted(complete, key=lambda t: (-t.value, t.number))
    unique = []
    seen = set()
    for trial in ranked:
        key = params_key(trial.params)
        if key not in seen:
            seen.add(key)
            unique.append({"id": f"trial_{trial.number:03d}", "stage1_trial": trial.number,
                           "stage1_precision_at_k": trial.value, "params": trial.params})
        if len(unique) == TOP_N:
            break
    if len(unique) < TOP_N:
        raise RuntimeError("Fewer than 5 unique Stage-1 configurations")
    # Default is an independent candidate, NOT a tuned parameter dictionary.
    # If a tuned candidate equals the actual River defaults, deduplicate only
    # when that equivalence can be established; here {} is always a distinct
    # explicit baseline invocation, and is kept for transparency.
    return unique + [{"id": "default", "stage1_trial": None,
                      "stage1_precision_at_k": None, "params": {}}]


def init_worker(data_path):
    prefix, features, splits, delay, rate, chunk, rows = prepare(Path(data_path))
    _WORKER.update(prefix=prefix, features=features, splits=splits,
                   chunk=chunk, rate=rate)


def stage2_job(job):
    candidate, seed, alpha, output = job
    stats, chunks = evaluate(_WORKER["prefix"], _WORKER["features"], _WORKER["splits"],
                             _WORKER["chunk"], _WORKER["rate"], alpha,
                             candidate["params"], seed)
    path = Path(output)
    stem = f"stage2_{candidate['id']}_seed{seed}"
    atomic_csv(path / f"{stem}_chunks.csv", chunks.assign(
        config=candidate["id"], model_seed=seed, label_seed=LABEL_SEED))
    payload = {"config": candidate["id"], "params": candidate["params"], **stats}
    atomic_json(path / f"{stem}.json", payload)
    return payload


def stage2(study, output, data_path, alpha, workers, local_data):
    candidates = shortlist(study)
    manifest_path = output / "stage2_manifest.json"
    manifest = {"candidates": candidates, "model_seeds": list(MODEL_SEEDS),
                "label_seed": LABEL_SEED, "tie_atol": TIE_ATOL,
                "selection_rule": "highest 5-seed mean dev daily Pr@k; ties favor default"}
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise RuntimeError("Stage 2 shortlist changed; use a fresh output directory")
    else:
        atomic_json(manifest_path, manifest)
    jobs = []
    for candidate in candidates:
        for seed in MODEL_SEEDS:
            stem = f"stage2_{candidate['id']}_seed{seed}"
            result_path = output / f"{stem}.json"
            chunks_path = output / f"{stem}_chunks.csv"
            if result_path.exists() != chunks_path.exists():
                raise RuntimeError(f"Incomplete Stage-2 output: {stem}; inspect before resume")
            if result_path.exists():
                saved = json.loads(result_path.read_text(encoding="utf-8"))
                if saved.get("config") != candidate["id"] or saved.get("params") != candidate["params"] \
                        or saved.get("model_seed") != seed or saved.get("label_seed") != LABEL_SEED:
                    raise RuntimeError(f"Inconsistent saved Stage-2 result: {stem}")
                continue
            jobs.append((candidate, seed, alpha, str(output)))
    print(f"Stage 2: {len(candidates)} configs x 5 seeds; {len(jobs)} jobs remaining; "
          f"workers={workers}", flush=True)
    if workers == 1:
        _WORKER.update(prefix=local_data[0], features=local_data[1],
                       splits=local_data[2], chunk=local_data[5], rate=local_data[4])
        for job in jobs:
            result = stage2_job(job)
            print(f"Stage 2 {result['config']} seed={result['model_seed']}: "
                  f"Pr@k={result['precision_at_k']:.6f}", flush=True)
    elif jobs:
        # Windows-safe: top-level initializer/function; each worker loads its own
        # PaySim copy. Watch RAM. Stage 1 stays sequential for reproducible TPE.
        with ProcessPoolExecutor(max_workers=workers, initializer=init_worker,
                                 initargs=(str(data_path),)) as pool:
            futures = [pool.submit(stage2_job, job) for job in jobs]
            for future in as_completed(futures):
                result = future.result()
                print(f"Stage 2 {result['config']} seed={result['model_seed']}: "
                      f"Pr@k={result['precision_at_k']:.6f}", flush=True)
    rows = []
    for candidate in candidates:
        for seed in MODEL_SEEDS:
            path = output / f"stage2_{candidate['id']}_seed{seed}.json"
            if not path.exists():
                raise RuntimeError(f"Missing Stage-2 result: {path}")
            rows.append(json.loads(path.read_text(encoding="utf-8")))
    atomic_csv(output / "stage2_seed_scores.csv", pd.DataFrame(rows))
    summary = []
    for candidate in candidates:
        sub = [r for r in rows if r["config"] == candidate["id"]]
        scores = [float(r["precision_at_k"]) for r in sub]
        summary.append({"config": candidate["id"], "stage1_trial": candidate["stage1_trial"],
                        "stage1_precision_at_k": candidate["stage1_precision_at_k"],
                        "mean_dev_precision_at_k": float(np.mean(scores)),
                        "std_dev_precision_at_k": float(np.std(scores, ddof=1)),
                        "n_model_seeds": len(scores), "params": params_key(candidate["params"])})
    atomic_csv(output / "stage2_summary.csv", pd.DataFrame(summary).sort_values(
        "mean_dev_precision_at_k", ascending=False))
    highest = max(r["mean_dev_precision_at_k"] for r in summary)
    ties = [r for r in summary if math.isclose(r["mean_dev_precision_at_k"], highest,
                                                rel_tol=0, abs_tol=TIE_ATOL)]
    # Default wins ties. Otherwise deterministic lowest Stage-1 trial number.
    selected = next((r for r in ties if r["config"] == "default"), None)
    if selected is None:
        selected = min(ties, key=lambda r: r["stage1_trial"])
    chosen = next(c for c in candidates if c["id"] == selected["config"])
    atomic_json(output / "selected_params.json", {
        "selected_config": selected["config"], "params": chosen["params"],
        "mean_dev_precision_at_k": selected["mean_dev_precision_at_k"],
        "model_seeds": list(MODEL_SEEDS), "label_seed": LABEL_SEED,
        "selection_rule": manifest["selection_rule"], "tie_atol": TIE_ATOL,
        "note": "Selected on DEV; not a suffix/H1 score. Default params={} means River defaults.",
    })
    print(f"SELECTED: {selected['config']}, 5-seed dev Pr@k="
          f"{selected['mean_dev_precision_at_k']:.6f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data/paysim.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/arf/optuna_final"))
    parser.add_argument("--stage", choices=["1", "2", "all"], default="all")
    parser.add_argument("--workers", type=int, default=1,
                        help="Stage-2 processes only; start with 1 or 2 on Windows")
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--sampler-seed", type=int, default=42)
    args = parser.parse_args()
    if not args.data.is_file():
        parser.error(f"Dataset not found: {args.data}")
    if args.workers < 1 or not math.isfinite(args.alpha) or args.alpha <= 0:
        parser.error("workers must be >=1 and alpha must be finite and positive")
    unsupported = set(SEARCH_SPACE) - set(inspect.signature(forest.ARFClassifier).parameters)
    if unsupported:
        parser.error(f"River {river.__version__} ARFClassifier lacks: {sorted(unsupported)}")
    data = prepare(args.data)
    prefix, features, splits, delay, rate, chunk, n_rows = data
    if args.alpha * rate > 1:
        parser.error("alpha * prefix fraud rate exceeds 1")
    print(f"Protocol: rows={n_rows:,}, prefix={len(prefix):,}, D={delay}, "
          f"chunk={chunk}, features={features}, pi_prefix={rate:.9f}, "
          f"label_seed={LABEL_SEED}, stage1_seed=0, stage2_seeds={MODEL_SEEDS}", flush=True)
    if delay != pd.Timedelta(hours=28):
        raise RuntimeError(f"Expected Protocol-v2 PaySim D=28h, got {delay}")
    if abs(rate - 0.001997453) > 1e-6:
        raise RuntimeError(f"Unexpected pi_prefix={rate}; check dataset and split")
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "dataset_sha256": file_hash(args.data), "rows": n_rows,
        "prefix_rows": len(prefix), "t20": str(splits.t20), "t0": str(splits.t0),
        "delay": str(delay), "chunk": str(chunk), "features": features,
        "prefix_fraud_rate": rate, "alpha": args.alpha,
        "label_seed": LABEL_SEED, "stage1_model_seed": 0,
        "stage2_model_seeds": list(MODEL_SEEDS),
        "stage1_trials": STAGE1_TRIALS, "top_n": TOP_N,
        "sampler_seed": args.sampler_seed, "search_space": SEARCH_SPACE,
        "search_space_version": SPACE_VERSION, "tie_atol": TIE_ATOL,
        "objective": "mean DEV daily tie-aware precision@k (stage1 one seed, stage2 five seeds)",
        "split": "dev_only", "learning": "prequential_delayed_observed_labels",
        "river": river.__version__, "optuna": optuna.__version__,
        "python": platform.python_version(), "git_commit": git_commit(),
    }
    meta_path = args.output / "run_metadata.json"
    db_path = args.output / "stage1.sqlite3"
    if meta_path.exists():
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        for key, value in metadata.items():
            if key != "git_commit" and old.get(key) != value:
                raise RuntimeError(f"Resume mismatch: {key}; use new --output")
    else:
        if db_path.exists():
            raise RuntimeError("Study DB exists without metadata")
        atomic_json(meta_path, metadata)
    study = optuna.create_study(
        study_name="arf_stage1_v1", storage="sqlite:///" + db_path.resolve().as_posix(),
        load_if_exists=True, direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=args.sampler_seed),
        pruner=optuna.pruners.NopPruner())
    if args.stage in ("1", "all"):
        stage1(study, args.output, prefix, features, splits, chunk, rate, args.alpha)
    if args.stage in ("2", "all"):
        stage2(study, args.output, args.data, args.alpha, args.workers, data)
    print(f"Outputs: {args.output.resolve()}")


if __name__ == "__main__":
    main()
