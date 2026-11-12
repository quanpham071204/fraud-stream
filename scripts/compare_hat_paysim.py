"""Compare HAT settings on PaySim under the protocol, on dev and suffix.

Each configuration runs the prequential loop over the whole trimmed stream
(labels arrive with the protocol delay) and is scored per chunk on the dev
segment (20-50%) and on the locked suffix (50-100%), with the primary
chunk (1 day) and the sensitivity chunks of CONFIGS["paysim"] (6 hours).
The run itself does not depend on the chunk length.

Writes one row per (configuration, seed, segment, chunk length) to --out
and one row per chunk to --chunks-out (input of sensitivity_report.py).

    python scripts/compare_hat_paysim.py --data data/paysim.csv --out results/compare.csv \
        --configs "gaussian_nb|share0.99"
    python scripts/sensitivity_report.py results/compare_chunks.csv --reference gaussian_nb
"""

from __future__ import annotations

import argparse
import itertools
import os
import re
import time
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd
from river import forest, naive_bayes, tree

from fraudstream.datasets import CONFIGS, load_paysim
from fraudstream.evaluation import precision_recall_at_k, prequential, windowed_pr_auc
from fraudstream.labels import (
    OBSERVED_COL, TIME_COL, add_protocol_labels, matured, protocol_delay, protocol_splits, segment,
)

HAT_VARIANTS = {
    "info_gain_nba": dict(split_criterion="info_gain", leaf_prediction="nba"),
    "gini_mc": dict(split_criterion="gini", leaf_prediction="mc"),
    "hellinger_nba": dict(split_criterion="hellinger", leaf_prediction="nba"),
}


# Best dev trials of Vinh's Optuna v4 study (max_share_to_split=1.0).
TUNED_V4 = {
    "info_gain_nba": dict(grace_period=1000, delta=4.888788896053342e-06, tau=0.052037335393992135,
                          nb_threshold=0),
    "gini_mc": dict(grace_period=1000, delta=4.2471166626171525e-08, tau=0.08458637582367365),
    "hellinger_nba": dict(grace_period=500, delta=1.5324164244014392e-06, tau=0.02411764805986319,
                          nb_threshold=100),
}


def configs(seeds):
    yield "gaussian_nb", None, 0
    for seed in seeds:
        yield "arf", "arf", seed
        yield "xgb_static", "xgb_static", seed
        yield "xgb_batch", "xgb_batch", seed
    for (name, params), share, seed in itertools.product(HAT_VARIANTS.items(), [0.99, 1.0], seeds):
        yield f"hat_{name}_share{share}", dict(params, max_share_to_split=share), seed
    for (name, tuned), seed in itertools.product(TUNED_V4.items(), seeds):
        yield f"hat_{name}_tunedv4", dict(HAT_VARIANTS[name], **tuned, max_share_to_split=1.0), seed


def make_model(params, seed):
    if params == "arf":
        return forest.ARFClassifier(seed=seed)
    if params is None:
        return naive_bayes.GaussianNB()
    # River 0.26 divides by zero in its periodic memory estimate once the
    # tree has many unsplit leaves; skip that check (no size cap is hit
    # on PaySim with 3 features).
    return tree.HoeffdingAdaptiveTreeClassifier(**params, seed=seed, memory_estimate_period=10**9)


def xgb_records(df, features, splits, delay, seed, *, batch):
    from xgboost import XGBClassifier

    started = time.perf_counter()
    records = []
    retrain_every = CONFIGS["paysim"].retrain_every
    for name, start in (("dev", splits.t20), ("suffix", splits.t0)):
        part = segment(df, splits, name)
        if part.empty:
            continue
        times = part[TIME_COL]
        if batch:
            windows = part.groupby((times - start) // retrain_every, sort=True)
        else:
            windows = [(0, part)]
        for index, window in windows:
            cutoff = start + index * retrain_every
            train = matured(df, cutoff, delay)
            labels = train[OBSERVED_COL]
            scored = window[["TRANSACTION_ID", TIME_COL, "TX_FRAUD"]].copy()
            if labels.nunique() < 2:
                # A binary classifier cannot be fitted before both classes arrive.
                scored["score"] = float(labels.iloc[0]) if len(labels) else 0.0
            else:
                model = XGBClassifier(
                    objective="binary:logistic", tree_method="hist",
                    random_state=seed, n_jobs=1,
                )
                model.fit(train[features], labels)
                scored["score"] = model.predict_proba(window[features])[:, 1]
            records.append(scored)
    result = pd.concat(records, ignore_index=True)
    result.attrs["elapsed_s"] = time.perf_counter() - started
    return result


_DATA = {}


def run(job):
    name, params, seed = job
    df, features, splits, prefix_rate = _DATA["df"], _DATA["features"], _DATA["splits"], _DATA["rate"]
    model = None
    if name in ("xgb_static", "xgb_batch"):
        rec = xgb_records(df, features, splits, _DATA["delay"], seed, batch=name == "xgb_batch")
    else:
        model = make_model(params, seed)
        rec = prequential(df, model, features)
    cfg = CONFIGS["paysim"]
    # These are WHOLE-STREAM costs (prefix + dev + suffix), not segment costs.
    # XGBoost's legacy path does not record per-transaction latency/update costs.
    elapsed = rec.attrs.get("elapsed_s")
    latency = rec["latency_ms"].to_numpy() if "latency_ms" in rec else np.array([])
    costs = {
        "update_s": rec.attrs.get("update_s", float("nan")),
        "latency_p50_ms": float(np.percentile(latency, 50)) if latency.size else float("nan"),
        "latency_p95_ms": float(np.percentile(latency, 95)) if latency.size else float("nan"),
        "latency_p99_ms": float(np.percentile(latency, 99)) if latency.size else float("nan"),
        "throughput_tx_per_s": len(rec) / elapsed if elapsed and elapsed > 0 else float("nan"),
        "peak_memory_mb": rec.attrs.get("peak_memory_mb"),
        "labels_learned": rec.attrs.get("labels_learned"),
        "fraud_labels_learned": rec.attrs.get("fraud_labels_learned"),
        "noisy_labels_learned": rec.attrs.get("noisy_labels_learned"),
        "cost_scope": "whole_stream",
        "label_seed": 0,
    }
    rows, chunk_rows = [], []
    for seg in ["dev", "suffix"]:
        part = segment(rec, splits, seg)
        for chunk in (cfg.chunk, *cfg.sensitivity_chunks):
            hours = chunk / pd.Timedelta(hours=1)
            prk = precision_recall_at_k(part, chunk, prefix_rate)
            info = prk[prk["informative"]]
            auc = windowed_pr_auc(part, chunk)
            rows.append({
                "config": name, "seed": seed, "segment": seg, "chunk_h": hours,
                "primary": chunk == cfg.chunk,
                "n_chunks": len(prk), "n_informative": len(info),
                "precision_at_k": prk["precision"].mean(),
                # Sensitivity metrics: informative chunks only (see evaluation.py).
                "precision_informative": info["precision"].mean(),
                "lift_at_k": info["lift"].mean(),
                "lift_median": info["lift"].median(),
                "precision_median": prk["precision"].median(),
                "chunks_above_base": int((info["lift"] > 2).sum()),
                "recall_at_k": prk["recall"].mean(),
                "pr_auc": auc["pr_auc"].mean() if len(auc) else float("nan"),
                "max_tied_at_k": int(prk["tied"].max()),
                "n_leaves": getattr(model, "n_leaves", None), "height": getattr(model, "height", None),
                "elapsed_s": rec.attrs["elapsed_s"],
                **costs,
            })
            chunk_rows.append(prk.rename_axis("chunk_start").reset_index().assign(
                config=name, seed=seed, segment=seg, chunk_h=hours, prefix_fraud_rate=prefix_rate))
    print(f"done {name} seed={seed} suffix Pr@k={rows[2]['precision_at_k']:.4f} "
          f"lift(6h)={rows[3]['lift_at_k']:.1f} leaves={rows[0]['n_leaves']} "
          f"{rec.attrs['elapsed_s']:.0f}s", flush=True)
    return rows, pd.concat(chunk_rows, ignore_index=True)


def init(data_path):
    df, features = load_paysim(data_path)
    delay = protocol_delay(df)
    df = add_protocol_labels(df, delay, seed=0)
    splits = protocol_splits(df)
    _DATA.update(df=df, features=features, splits=splits, delay=delay,
                 rate=float(segment(df, splits, "prefix")["TX_FRAUD"].mean()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/paysim.csv")
    p.add_argument("--out", default="results/compare_hat_paysim.csv")
    p.add_argument("--chunks-out", default=None,
                   help="per-chunk CSV (default: --out with _chunks before .csv)")
    p.add_argument("--configs", default=r"^(?!xgb_)",
                   help="regex on configuration names, e.g. '^xgb_(static|batch)$'")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--workers", type=int, default=min(2, os.cpu_count() or 1),
                   help="Each worker loads a full copy of PaySim; default 2")
    args = p.parse_args()

    chunks_out = args.chunks_out or re.sub(r"(\.csv)?$", "_chunks.csv", args.out, count=1)
    if args.seeds < 1 or args.workers < 1:
        p.error("--seeds and --workers must be positive")
    jobs = [j for j in configs(range(args.seeds)) if re.search(args.configs, j[0])]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    # A run is complete only when BOTH outputs contain it.
    # Refuse an inconsistent partial state instead of silently duplicating rows.
    done = set()
    summary_exists, chunks_exist = os.path.exists(args.out), os.path.exists(chunks_out)
    if summary_exists != chunks_exist:
        raise RuntimeError("Only one output CSV exists. Repair/remove it before resuming.")
    if summary_exists:
        prev = pd.read_csv(args.out)
        prev_chunks = pd.read_csv(chunks_out)
        required_costs = {"update_s", "latency_p99_ms", "throughput_tx_per_s", "cost_scope"}
        if not required_costs.issubset(prev.columns):
            raise RuntimeError("Existing summary is from an older schema without cost metrics. "
                               "Use new output paths; CSV cannot recover missing timing data.")
        expected_segments = {"dev", "suffix"}
        expected_hours = {float(c / pd.Timedelta(hours=1))
                          for c in (CONFIGS["paysim"].chunk, *CONFIGS["paysim"].sensitivity_chunks)}
        for (config, seed), group in prev.groupby(["config", "seed"]):
            cg = prev_chunks[(prev_chunks["config"] == config) & (prev_chunks["seed"] == seed)]
            keys = set(zip(group["segment"], group["chunk_h"]))
            expected = {(seg, h) for seg in expected_segments for h in expected_hours}
            chunk_keys = set(zip(cg["segment"], cg["chunk_h"]))
            if keys != expected or chunk_keys != expected or len(group) != len(expected):
                raise RuntimeError(f"Incomplete output for {config} seed={seed}; repair before resume")
            for _, r in group.iterrows():
                count = len(cg[(cg["segment"] == r["segment"]) & (cg["chunk_h"] == r["chunk_h"])])
                if count != int(r["n_chunks"]):
                    raise RuntimeError(f"Chunk count mismatch for {config} seed={seed}")
            done.add((config, seed))
    jobs = [j for j in jobs if (j[0], j[2]) not in done]
    os.makedirs(os.path.dirname(chunks_out) or ".", exist_ok=True)
    print(f"{len(jobs)} runs on {args.workers} workers", flush=True)
    with ProcessPoolExecutor(args.workers, initializer=init, initargs=(args.data,)) as ex:
        for fut in as_completed([ex.submit(run, j) for j in jobs]):
            rows, chunk_rows = fut.result()
            # Per-chunk rows first, so a run counted as done in --out has them.
            chunk_rows.to_csv(chunks_out, mode="a", index=False,
                              header=not os.path.exists(chunks_out))
            pd.DataFrame(rows).to_csv(args.out, mode="a", index=False,
                                      header=not os.path.exists(args.out))
    print(f"wrote {args.out} and {chunks_out}")


if __name__ == "__main__":
    main()
