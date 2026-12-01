"""EXPLORATORY (not part of locked H1): does a better hour encoding close the
online-vs-batch gap on DEV?

Fraud in PaySim concentrates in a night window wrapping midnight. On the
tuning segment only (rows before t20) the fraud rate is above average for
hours 21-23 and 0-8, so is_night = hour >= 21 or hour <= 8 (chosen from
tuning data, never from dev/suffix).

Variants (base = locked H1 features, already measured in results/h1):
  night: TX_AMOUNT, is_transfer, hour_of_day, is_night
  cyc:   TX_AMOUNT, is_transfer, hour_sin, hour_cos

The CSV is loaded whole (protocol labels are drawn with one seeded RNG over
the full stream, so dev labels match the locked runs), then every row at or
after t0 is dropped before any model sees it: no model trains on or is
scored on suffix rows. Online runs replay the stream only up to t0. Batch XGBoost (Static/Expanding, trial-27 params) is scored on
dev with the same features for a like-for-like comparison.

    PYTHONPATH=src python scripts/explore_hour_features.py --data ../fraud-stream/data/paysim.csv --workers 7
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

import h1_suffix as h1
from fraudstream.batch import xgb_records
from fraudstream.datasets import CONFIGS
from fraudstream.evaluation import TIME_COL, precision_recall_at_k, prequential
from fraudstream.labels import segment

BASE = ["TX_AMOUNT", "is_transfer"]
VARIANTS = {
    "night": BASE + ["hour_of_day", "is_night"],
    "cyc": BASE + ["hour_sin", "hour_cos"],
}
_G = {}


def load(data):
    df, _, delay, splits, rate = h1.load(data)
    hour = df["hour_of_day"]
    df["is_night"] = ((hour >= 21) | (hour <= 8)).astype(int)
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    return df, delay, splits, rate


def _init(data):
    df, _G["delay"], _G["splits"], _G["rate"] = load(data)
    # Online only needs the stream up to the end of dev: never read the suffix.
    _G["df"] = df[pd.to_datetime(df[TIME_COL]) < _G["splits"].t0].reset_index(drop=True)


def _run(job):
    variant, name, kind, params, seed = job
    began = time.perf_counter()
    rec = prequential(_G["df"], h1.make_online(kind, params, seed), VARIANTS[variant])
    prk = precision_recall_at_k(segment(rec, _G["splits"], "dev"), CONFIGS["paysim"].chunk,
                                _G["rate"], drop_partial=True)
    return dict(variant=variant, model=name, seed=seed, dev=float(prk["precision"].mean()),
                n_chunks=len(prk), elapsed_s=time.perf_counter() - began)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out-dir", default="results/explore_hour")
    ap.add_argument("--h1-dir", default="results/h1")
    ap.add_argument("--workers", type=int, default=7)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    lock = h1.read_lock(Path(args.h1_dir))
    rows_path = out / "runs.jsonl"
    done = set()
    if rows_path.exists():
        for line in rows_path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["variant"], r["model"], r["seed"]))

    # Batch on dev (fast, in-process).
    df, delay, splits, rate = load(args.data)
    df = df[pd.to_datetime(df[TIME_COL]) < splits.t0].reset_index(drop=True)  # no suffix rows
    cfg = CONFIGS["paysim"]
    for variant, feats in VARIANTS.items():
        for mode in ("static", "expanding"):
            for seed in h1.MODEL_SEEDS:
                if (variant, mode, seed) in done:
                    continue
                began = time.perf_counter()
                rec = xgb_records(df, feats, splits, delay, seed, mode, "dev",
                                  params=lock["xgboost_params"], retrain_every=cfg.retrain_every)
                prk = precision_recall_at_k(rec, cfg.chunk, rate, drop_partial=True)
                r = dict(variant=variant, model=mode, seed=seed, dev=float(prk["precision"].mean()),
                         n_chunks=len(prk), elapsed_s=time.perf_counter() - began)
                with rows_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(r) + "\n")
                print(f"{variant} {mode} seed={seed} dev={r['dev']:.6f}", flush=True)
    del df

    jobs = []
    for variant in VARIANTS:
        for c in lock["online_candidates"]:
            seeds = [0] if c["kind"] == "gaussian_nb" else h1.MODEL_SEEDS
            for seed in seeds:
                if (variant, c["name"], seed) not in done:
                    jobs.append((variant, c["name"], c["kind"], c["params"], seed))
    jobs.sort(key=lambda j: j[2] != "arf")  # longest jobs first
    print(f"{len(jobs)} online runs on {args.workers} workers", flush=True)
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.data,)) as ex:
        for fut in as_completed([ex.submit(_run, j) for j in jobs]):
            r = fut.result()
            with rows_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(r) + "\n")
            print(f"{r['variant']} {r['model']} seed={r['seed']} dev={r['dev']:.6f} "
                  f"{r['elapsed_s']:.0f}s", flush=True)

    runs = pd.read_json(rows_path, lines=True)
    summary = runs.groupby(["variant", "model"])["dev"].agg(["mean", "std", "count"])
    summary.to_csv(out / "summary.csv")
    print(summary.round(6).to_string())


if __name__ == "__main__":
    main()
