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

Ablation (advisor, 2026-11-09): --drop-features hour_of_day keeps everything
else (labels, splits, delay, seeds) and only removes the feature.
"""

from __future__ import annotations

import argparse
import itertools
import os
import re
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd
from river import naive_bayes, tree

from fraudstream.datasets import CONFIGS, PAYSIM_FEATURES, load_paysim, select_features
from fraudstream.evaluation import precision_recall_at_k, prequential, windowed_pr_auc
from fraudstream.labels import add_protocol_labels, protocol_delay, protocol_splits, segment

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
    for (name, params), share, seed in itertools.product(HAT_VARIANTS.items(), [0.99, 1.0], seeds):
        yield f"hat_{name}_share{share}", dict(params, max_share_to_split=share), seed
    for (name, tuned), seed in itertools.product(TUNED_V4.items(), seeds):
        yield f"hat_{name}_tunedv4", dict(HAT_VARIANTS[name], **tuned, max_share_to_split=1.0), seed


def make_model(params, seed):
    if params is None:
        return naive_bayes.GaussianNB()
    # River 0.26 divides by zero in its periodic memory estimate once the
    # tree has many unsplit leaves; skip that check (no size cap is hit
    # on PaySim with 3 features).
    return tree.HoeffdingAdaptiveTreeClassifier(**params, seed=seed, memory_estimate_period=10**9)


_DATA = {}


def run(job):
    name, params, seed = job
    df, features, splits, prefix_rate = _DATA["df"], _DATA["features"], _DATA["splits"], _DATA["rate"]
    model = make_model(params, seed)
    rec = prequential(df, model, features)
    cfg = CONFIGS["paysim"]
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
            })
            chunk_rows.append(prk.rename_axis("chunk_start").reset_index().assign(
                config=name, seed=seed, segment=seg, chunk_h=hours, prefix_fraud_rate=prefix_rate))
    print(f"done {name} seed={seed} suffix Pr@k={rows[2]['precision_at_k']:.4f} "
          f"lift(6h)={rows[3]['lift_at_k']:.1f} leaves={rows[0]['n_leaves']} "
          f"{rec.attrs['elapsed_s']:.0f}s", flush=True)
    return rows, pd.concat(chunk_rows, ignore_index=True)


def init(data_path, drop_features=()):
    df, features = load_paysim(data_path)
    features = select_features(features, drop_features)
    delay = protocol_delay(df)
    df = add_protocol_labels(df, delay, seed=0)
    splits = protocol_splits(df)
    _DATA.update(df=df, features=features, splits=splits,
                 rate=float(segment(df, splits, "prefix")["TX_FRAUD"].mean()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/paysim.csv")
    p.add_argument("--out", default="results/compare_hat_paysim.csv")
    p.add_argument("--chunks-out", default=None,
                   help="per-chunk CSV (default: --out with _chunks before .csv)")
    p.add_argument("--configs", default=".*",
                   help="regex on configuration names, e.g. 'gaussian_nb|share0.99'")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--drop-features", default="",
                   help="comma-separated features to leave out (ablation), e.g. hour_of_day; "
                        "use a separate --out, since config names do not change")
    args = p.parse_args()
    drop = [f.strip() for f in args.drop_features.split(",") if f.strip()]
    try:  # fail here, not inside the worker initializer
        select_features(PAYSIM_FEATURES, drop)
    except ValueError as e:
        p.error(str(e))

    chunks_out = args.chunks_out or re.sub(r"(\.csv)?$", "_chunks.csv", args.out, count=1)
    jobs = [j for j in configs(range(args.seeds)) if re.search(args.configs, j[0])]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    done = set()
    if os.path.exists(args.out):  # resume: skip runs already written
        prev = pd.read_csv(args.out)
        done = set(zip(prev["config"], prev["seed"]))
    jobs = [j for j in jobs if (j[0], j[2]) not in done]
    print(f"{len(jobs)} runs on {args.workers} workers"
          + (f", without {drop}" if drop else ""), flush=True)
    with ProcessPoolExecutor(args.workers, initializer=init, initargs=(args.data, drop)) as ex:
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
