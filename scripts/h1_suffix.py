"""Protocol v2 H1: locked suffix evaluation (online vs reference batch).

Four steps, run in order. `lock` must run before anything touches the
suffix; later steps refuse to run without the lock file and never change it.

    python scripts/h1_suffix.py lock    --data data/paysim.csv --out-dir results/h1 ...
    python scripts/h1_suffix.py batch   --data data/paysim.csv --out-dir results/h1
    python scripts/h1_suffix.py online  --data data/paysim.csv --out-dir results/h1 --workers 3
    python scripts/h1_suffix.py analyze --out-dir results/h1

lock:    delta from dev (Eq. 1): M1 = LB95[Pr@k(Expanding) - Pr@k(Static)] over
         dev daily chunks (seed-averaged), delta = 0.5*M1, or 0.10*mean
         Pr@k(Expanding) on dev when M1 <= 0. Also fixes the best online
         model, the reference batch (Expanding), the comparisons and seeds.
batch:   XGBoost Static/Expanding/Sliding on the suffix (refit at t0 on
         labels matured by t0 - D; Expanding/Sliding retrain daily).
online:  online models run prequentially over the whole stream (replay
         0 -> t0, then predict + learn on label arrival); dev chunks are
         kept as a reproduction check, suffix chunks for H1.
analyze: per-chunk Pr@k averaged over seeds, paired block-bootstrap CI of
         online - batch, Wilcoxon over chunks, Holm across the declared family.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from fraudstream.batch import xgb_records
from fraudstream.datasets import CONFIGS, load_paysim
from fraudstream.evaluation import (
    holm, paired_comparison, precision_recall_at_k, prequential, protocol_margin,
)
from fraudstream.labels import add_protocol_labels, protocol_delay, protocol_splits, segment

MODEL_SEEDS = [0, 1, 2, 3, 4]
LABEL_SEED = 0
BATCH_MODES = ("static", "expanding", "sliding")
REFERENCE_BATCH = "expanding"


def sha256(path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(data):
    df, features = load_paysim(data)
    delay = protocol_delay(df)
    df = add_protocol_labels(df, delay, seed=LABEL_SEED)
    splits = protocol_splits(df)
    rate = float(segment(df, splits, "prefix")["TX_FRAUD"].mean())
    return df, features, delay, splits, rate


def read_lock(out_dir: Path) -> dict:
    path = out_dir / "lock.json"
    if not path.exists():
        raise SystemExit(f"{path} missing: run `lock` first (before touching the suffix)")
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- lock
def cmd_lock(args):
    out_dir = Path(args.out_dir)
    path = out_dir / "lock.json"
    if path.exists():
        raise SystemExit(f"{path} exists; the lock is written once and never overwritten")
    dev = pd.concat(pd.read_csv(Path(args.dev_xgb_dir) / f"full_seed{s}_chunks.csv")
                    for s in MODEL_SEEDS)
    dev["chunk_start"] = pd.to_datetime(dev["index"] if "index" in dev else dev["chunk_start"])
    per_chunk = dev.groupby(["mode", "chunk_start"])["precision"].mean()
    margin = protocol_margin(per_chunk["expanding"], per_chunk["static"])
    online = json.loads(Path(args.online_json).read_text(encoding="utf-8"))
    best = max(online, key=lambda c: c["dev_precision_at_k"])
    lock = {
        "written_at": dt.datetime.now().isoformat(timespec="seconds"),
        "decision": args.decision,
        "data_sha256": sha256(args.data),
        "label_seed": LABEL_SEED, "model_seeds": MODEL_SEEDS,
        "metric": "daily Pr@k, alpha=1, k from prefix (0-50%) fraud rate, tie-aware",
        "xgboost_params_json": args.xgb_params,
        "xgboost_params": json.loads(Path(args.xgb_params).read_text(encoding="utf-8"))["best_params"],
        "reference_batch": REFERENCE_BATCH,
        "margin": {**margin, "rule": "delta=0.5*M1, M1=LB95[Expanding-Static] on dev; "
                                     "fallback 0.10*mean Expanding dev Pr@k if M1<=0",
                   "dev_expanding_mean": float(per_chunk["expanding"].mean()),
                   "dev_static_mean": float(per_chunk["static"].mean()),
                   "dev_source": str(args.dev_xgb_dir)},
        "online_candidates": online,
        "best_online": best["name"],
        # Protocol's family (IA-SGBT vs SGBT, IA-SGBT vs ARF, best online vs
        # batch) needs models this project does not have; this family is the
        # pre-declared replacement: each online family vs the reference batch.
        "holm_family": [[c["name"], REFERENCE_BATCH] for c in online],
        "h1_comparison": [best["name"], REFERENCE_BATCH],
        "descriptive": [[best["name"], "static"], [best["name"], "sliding"]],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(lock, indent=2, default=str), encoding="utf-8")
    print(json.dumps(lock["margin"], indent=2, default=str))
    print(f"best online on dev: {best['name']} ({best['dev_precision_at_k']:.6f}); wrote {path}")


# ---------------------------------------------------------------- batch
def cmd_batch(args):
    out_dir = Path(args.out_dir)
    lock = read_lock(out_dir)
    if sha256(args.data) != lock["data_sha256"]:
        raise SystemExit("dataset differs from the locked one")
    df, features, delay, splits, rate = load(args.data)
    cfg = CONFIGS["paysim"]
    for mode in BATCH_MODES:
        for seed in MODEL_SEEDS:
            stem = out_dir / "batch" / f"{mode}_seed{seed}"
            if stem.with_suffix(".done").exists():
                continue
            stem.parent.mkdir(parents=True, exist_ok=True)
            rec = xgb_records(df, features, splits, delay, seed, mode, "suffix",
                              params=lock["xgboost_params"], retrain_every=cfg.retrain_every)
            prk = precision_recall_at_k(rec, cfg.chunk, rate, drop_partial=True)
            prk.rename_axis("chunk_start").reset_index().assign(
                model=mode, seed=seed, segment="suffix").to_csv(
                stem.with_name(stem.name + "_chunks.csv"), index=False)
            stem.with_name(stem.name + "_training_log.json").write_text(
                json.dumps(rec.attrs["training_log"], default=str, indent=2), encoding="utf-8")
            info = dict(model=mode, seed=seed, precision_at_k=float(prk["precision"].mean()),
                        n_chunks=len(prk), n_fits=rec.attrs["n_fits"],
                        update_s=rec.attrs["update_s"], elapsed_s=rec.attrs["elapsed_s"])
            stem.with_suffix(".done").write_text(json.dumps(info), encoding="utf-8")
            print(f"batch {mode} seed={seed} fits={info['n_fits']} "
                  f"update_s={info['update_s']:.1f}", flush=True)


# ---------------------------------------------------------------- online
_G = {}


def _init(data):
    _G["df"], _G["features"], _G["delay"], _G["splits"], _G["rate"] = load(data)


def make_online(kind, params, seed):
    from river import forest, naive_bayes, tree
    if kind == "gaussian_nb":
        return naive_bayes.GaussianNB()
    if kind == "arf":
        return forest.ARFClassifier(**params, seed=seed)
    if kind == "hat":
        # River 0.26 periodic memory estimate divides by zero (see tune_hat.py);
        # a period longer than the stream never triggers it, as in tuning.
        return tree.HoeffdingAdaptiveTreeClassifier(**params, seed=seed, memory_estimate_period=10**9)
    raise ValueError(kind)


def _run_online(job):
    name, kind, params, seed = job
    df, splits, rate = _G["df"], _G["splits"], _G["rate"]
    began = time.perf_counter()
    rec = prequential(df, make_online(kind, params, seed), _G["features"])
    frames = []
    for seg in ("dev", "suffix"):
        prk = precision_recall_at_k(segment(rec, splits, seg), CONFIGS["paysim"].chunk, rate,
                                    drop_partial=True)
        frames.append(prk.rename_axis("chunk_start").reset_index().assign(
            model=name, seed=seed, segment=seg))
    info = dict(model=name, seed=seed, elapsed_s=time.perf_counter() - began,
                update_s=rec.attrs.get("update_s"))
    return name, seed, pd.concat(frames, ignore_index=True), info


def cmd_online(args):
    out_dir = Path(args.out_dir)
    lock = read_lock(out_dir)
    if sha256(args.data) != lock["data_sha256"]:
        raise SystemExit("dataset differs from the locked one")
    jobs = []
    for c in lock["online_candidates"]:
        seeds = [0] if c["kind"] == "gaussian_nb" else MODEL_SEEDS  # NB is deterministic
        for seed in seeds:
            if not (out_dir / "online" / f"{c['name']}_seed{seed}.done").exists():
                jobs.append((c["name"], c["kind"], c["params"], seed))
    (out_dir / "online").mkdir(parents=True, exist_ok=True)
    print(f"{len(jobs)} online runs on {args.workers} workers", flush=True)
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.data,)) as ex:
        for fut in as_completed([ex.submit(_run_online, j) for j in jobs]):
            name, seed, chunks, info = fut.result()
            stem = out_dir / "online" / f"{name}_seed{seed}"
            chunks.to_csv(stem.with_name(stem.name + "_chunks.csv"), index=False)
            dev = chunks[chunks.segment == "dev"]["precision"].mean()
            info["dev_precision_at_k"] = float(dev)
            stem.with_suffix(".done").write_text(json.dumps(info), encoding="utf-8")
            print(f"online {name} seed={seed} dev={dev:.6f} {info['elapsed_s']:.0f}s", flush=True)


# ---------------------------------------------------------------- analyze
def per_chunk(out_dir: Path, sub: str, model: str, seeds) -> pd.Series:
    files = [out_dir / sub / f"{model}_seed{s}_chunks.csv" for s in seeds]
    missing = [f.name for f in files if not f.exists()]
    if missing:  # never conclude H1 from a partial set of the locked seeds
        raise SystemExit(f"missing locked-seed results for {model} in {sub}: {missing}")
    d = pd.concat(pd.read_csv(f) for f in files)
    d = d[d["segment"] == "suffix"]
    d["chunk_start"] = pd.to_datetime(d["chunk_start"])
    return d.groupby("chunk_start")["precision"].mean()


def cmd_analyze(args):
    out_dir = Path(args.out_dir)
    lock = read_lock(out_dir)
    delta = lock["margin"]["delta"]
    series = {}
    for c in lock["online_candidates"]:
        seeds = [0] if c["kind"] == "gaussian_nb" else MODEL_SEEDS  # same rule as `online`
        series[c["name"]] = per_chunk(out_dir, "online", c["name"], seeds)
    for mode in BATCH_MODES:
        series[mode] = per_chunk(out_dir, "batch", mode, MODEL_SEEDS)

    rows = []
    for role, pairs in (("holm_family", lock["holm_family"]), ("descriptive", lock["descriptive"])):
        for a, b in pairs:
            r = paired_comparison(series[a], series[b], delta, n_boot=args.n_boot, seed=0)
            rows.append(dict(role=role, online=a, batch=b, online_mean=float(series[a].mean()),
                             batch_mean=float(series[b].mean()), **r))
    res = pd.DataFrame(rows)
    fam = res["role"] == "holm_family"
    res.loc[fam, "p_holm"] = holm(res.loc[fam, "p_wilcoxon"])
    h1 = res[fam & (res["online"] == lock["h1_comparison"][0])
             & (res["batch"] == lock["h1_comparison"][1])].iloc[0]
    res.to_csv(out_dir / "h1_comparisons.csv", index=False)
    table = pd.DataFrame(series).sort_index()
    table.to_csv(out_dir / "suffix_per_chunk_seed_mean.csv")
    summary = {
        "delta": delta, "margin": lock["margin"],
        "h1": {"online": h1["online"], "batch": h1["batch"], "mean_diff": h1["mean_diff"],
               "ci_low": h1["ci_low"], "ci_high": h1["ci_high"], "-delta": -delta,
               "non_inferior": bool(h1["non_inferior"]), "p_wilcoxon": h1["p_wilcoxon"],
               "p_holm": h1["p_holm"], "n_chunks": int(h1["n_chunks"])},
        "suffix_means": {k: float(v.mean()) for k, v in series.items()},
        "decision": lock["decision"],
    }
    (out_dir / "h1_summary.json").write_text(json.dumps(summary, indent=2, default=str),
                                             encoding="utf-8")
    print(res.to_string(index=False))
    print(json.dumps(summary["h1"], indent=2, default=str))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("lock", "batch", "online", "analyze"):
        s = sub.add_parser(name)
        s.add_argument("--out-dir", default="results/h1")
        if name != "analyze":
            s.add_argument("--data", required=True)
    sub.choices["lock"].add_argument("--dev-xgb-dir", default="results/xgboost/dev_daily_retrain")
    sub.choices["lock"].add_argument("--xgb-params",
                                     default="results/xgboost/optuna_v2_final/static_best_params.json")
    sub.choices["lock"].add_argument("--online-json", required=True,
                                     help="list of {name, kind, params, dev_precision_at_k, source}")
    sub.choices["lock"].add_argument("--decision", required=True,
                                     help="who approved opening the suffix, and when")
    sub.choices["online"].add_argument("--workers", type=int, default=3)
    sub.choices["analyze"].add_argument("--n-boot", type=int, default=2000)
    args = p.parse_args()
    {"lock": cmd_lock, "batch": cmd_batch, "online": cmd_online, "analyze": cmd_analyze}[args.cmd](args)


if __name__ == "__main__":
    main()
