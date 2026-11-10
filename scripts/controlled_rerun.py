"""Controlled rerun of the Optuna v3/v4 dev scores (plan item B2).

Advisor feedback (2026-11-09): explain why v3 and v4 differ by changing
ONE factor at a time. From the git history of tune_hat.py (49109dd = v3,
6697a0a = v4) the two studies differ in:

- F1 label seed: v3 draws delayed/unreported labels with the HAT seed (42),
  v4 with a fixed label seed 0;
- F2 max_share_to_split: v3 keeps River's default 0.99, v4 fixes 1.0;
- F3 (optional) confirmation period D: both use protocol_delay(df); only
  pass --delays protocol,48h if v3 turns out to have used a fixed 48 h.

Every run reproduces tune_hat.py's objective (prequential loop over the
0-50% prefix, mean daily Pr@k on dev 20-50%, tie-aware, partial chunk
dropped, memory_estimate_period = len(prefix) + 1) for a full factorial
grid of parameter set x variant x F1 x F2 (x F3) x HAT seed. The suffix
is never loaded into the loop (fraudstream.tuning.assert_no_suffix).

Parameter sets: `default` (exact, the enqueued default trial of both
studies), `v4` (exact best trials, as in compare_hat_paysim.TUNED_V4) and
`v3` (best trials as printed in the weekly report, Table 4, ROUNDED:
replace them with the exact values from Vinh's v3 run log when available,
via --v3-params file.json). The cells that match a study's own setting
carry the score reported in the weekly report (`reported`) and the
difference (`diff`); a non-zero diff on the default/v4 cells means the
current code or data differs from the study, which is itself a finding.

    # 36 runs (3 sets x 3 variants x 2 x 2), HAT seed 42 like the studies
    python scripts/controlled_rerun.py --data data/paysim.csv --out results/b2_rerun.csv
    # same grid over HAT seeds 0-4 (seed stability), only the exact sets
    python scripts/controlled_rerun.py --param-sets default,v4 --hat-seeds 0,1,2,3,4 \
        --out results/b2_rerun_5seeds.csv
    # factor table (2x2 per set/variant and main effects) from any output
    python scripts/controlled_rerun.py --summarize results/b2_rerun.csv

Resumable: runs already in --out are skipped. --dry-run lists the grid.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd
from river import tree

from fraudstream.datasets import CONFIGS, PAYSIM_FEATURES, load_paysim, select_features
from fraudstream.labels import add_protocol_labels, protocol_delay, protocol_splits, segment
from fraudstream.tuning import assert_no_suffix, dev_chunks

VARIANTS = {  # same names as tune_hat.py
    "info_gain": dict(split_criterion="info_gain", leaf_prediction="nba"),
    "gini": dict(split_criterion="gini", leaf_prediction="mc"),
    "hellinger": dict(split_criterion="hellinger", leaf_prediction="nba"),
}

# tune_hat.py DEFAULT_PARAMS (enqueued as trial 0 in v3 and v4; exact).
DEFAULT = dict(grace_period=200, delta=1e-7, tau=0.05, nb_threshold=0)

PARAM_SETS = {
    "default": {v: dict(DEFAULT) for v in VARIANTS},
    # Best v4 trials (exact; scripts/compare_hat_paysim.py TUNED_V4).
    "v4": {
        "info_gain": dict(grace_period=1000, delta=4.888788896053342e-06,
                          tau=0.052037335393992135, nb_threshold=0),
        "gini": dict(grace_period=1000, delta=4.2471166626171525e-08,
                     tau=0.08458637582367365, nb_threshold=0),
        "hellinger": dict(grace_period=500, delta=1.5324164244014392e-06,
                          tau=0.02411764805986319, nb_threshold=100),
    },
    # Best v3 trials from the weekly report Table 4 (rounded; info_gain's
    # best was the default trial, so it is exact).
    "v3": {
        "info_gain": dict(DEFAULT),
        "gini": dict(grace_period=200, delta=9.79e-9, tau=0.04232, nb_threshold=0),
        "hellinger": dict(grace_period=500, delta=1.56e-8, tau=0.01050, nb_threshold=0),
    },
}
ROUNDED = {("v3", "gini"), ("v3", "hellinger")}

# Study settings: (label_seed, max_share_to_split) of each version.
STUDY = {"v3": (42, 0.99), "v4": (0, 1.0)}

# Dev Pr@k from the weekly report 2026-11-02, Table 3 (HAT seed 42, D = protocol).
REPORTED = {
    ("default", "info_gain", "v3"): 0.05592, ("default", "gini", "v3"): 0.06709,
    ("default", "hellinger", "v3"): 0.05130,
    ("v3", "info_gain", "v3"): 0.05592, ("v3", "gini", "v3"): 0.07052,
    ("v3", "hellinger", "v3"): 0.06219,
    ("default", "info_gain", "v4"): 0.00233, ("default", "gini", "v4"): 0.00167,
    ("default", "hellinger", "v4"): 0.00236,
    ("v4", "info_gain", "v4"): 0.03181, ("v4", "gini", "v4"): 0.05618,
    ("v4", "hellinger", "v4"): 0.02100,
}
REPORTED_HAT_SEED = 42
KEY = ["param_set", "variant", "label_seed", "max_share_to_split", "delay", "hat_seed"]


def model_params(param_set: str, variant: str, share: float, hat_seed: int,
                 memory_period: int, param_sets=PARAM_SETS) -> dict:
    p = dict(VARIANTS[variant], **param_sets[param_set][variant])
    if p["leaf_prediction"] == "mc":
        p["nb_threshold"] = 0  # unused by MC, as in tune_hat.model_params
    return dict(p, max_share_to_split=share, seed=hat_seed,
                memory_estimate_period=memory_period)


def reported_for(param_set, variant, label_seed, max_share_to_split, delay, hat_seed):
    """Weekly-report score of the cell that matches a study, else None."""
    if delay != "protocol" or hat_seed != REPORTED_HAT_SEED:
        return None
    for version, setting in STUDY.items():
        if setting == (label_seed, max_share_to_split):
            return REPORTED.get((param_set, variant, version))
    return None


def grid(param_sets, variants, label_seeds, shares, delays, hat_seeds):
    return [dict(zip(KEY, combo)) for combo in
            itertools.product(param_sets, variants, label_seeds, shares, delays, hat_seeds)]


def parse_delay(text: str, df: pd.DataFrame) -> pd.Timedelta:
    return protocol_delay(df) if text == "protocol" else pd.Timedelta(text)


_DATA: dict = {}


def init(data_path, fraction, drop_features, param_sets):
    df, features = load_paysim(data_path)
    df = df.iloc[:int(len(df) * fraction)].copy()
    _DATA.update(raw=df, features=select_features(features, drop_features),
                 param_sets=param_sets, cache={},
                 # Reported scores are comparable only on the study setup.
                 comparable=(fraction == 1.0 and not drop_features))


def labelled_prefix(label_seed: int, delay_text: str):
    """Prefix with protocol labels for one (label seed, D); cached per worker."""
    key = (label_seed, delay_text)
    if key not in _DATA["cache"]:
        _DATA["cache"].clear()  # one labelled copy at a time keeps RAM bounded
        raw = _DATA["raw"]
        delay = parse_delay(delay_text, raw)
        df = add_protocol_labels(raw, delay, seed=label_seed)
        splits = protocol_splits(df)
        prefix = segment(df, splits, "prefix").copy()
        assert_no_suffix(prefix, splits, "rerun prefix")
        rate = float(prefix["TX_FRAUD"].mean())
        _DATA["cache"][key] = (prefix, splits, rate, delay)
    return _DATA["cache"][key]


def run(job: dict):
    prefix, splits, rate, delay = labelled_prefix(job["label_seed"], job["delay"])
    params = model_params(job["param_set"], job["variant"], job["max_share_to_split"],
                          job["hat_seed"], len(prefix) + 1, _DATA["param_sets"])
    model = tree.HoeffdingAdaptiveTreeClassifier(**params)
    chunks, records = dev_chunks(prefix, model, _DATA["features"], splits,
                                 CONFIGS["paysim"].chunk, rate)
    score = float(chunks["precision"].mean())
    reported = reported_for(**job) if _DATA["comparable"] else None
    row = dict(job, dev_precision=score, dev_recall=float(chunks["recall"].mean()),
               n_dev_chunks=len(chunks), max_tied_at_k=int(chunks["tied"].max()),
               delay_value=str(delay), prefix_fraud_rate=rate,
               features="|".join(_DATA["features"]),
               rounded_params=(job["param_set"], job["variant"]) in ROUNDED,
               n_leaves=int(model.n_leaves), height=int(model.height),
               labels_learned=int(records.attrs["labels_learned"]),
               fraud_labels_learned=int(records.attrs["fraud_labels_learned"]),
               noisy_labels_learned=int(records.attrs["noisy_labels_learned"]),
               elapsed_s=float(records.attrs["elapsed_s"]),
               reported=reported,
               diff=None if reported is None else score - reported,
               **{f"p_{k}": params[k] for k in ("grace_period", "delta", "tau", "nb_threshold")})
    chunk_rows = chunks.rename_axis("chunk_start").reset_index().assign(**job)
    return row, chunk_rows


def factor_effects(res: pd.DataFrame) -> pd.DataFrame:
    """Per (param set, variant, delay): mean dev Pr@k over HAT seeds in each
    F1 x F2 cell, and the effect of each factor with the other held fixed
    (one factor at a time), plus their interaction."""
    rows = []
    cell = (res.groupby(["param_set", "variant", "delay", "label_seed", "max_share_to_split"])
               ["dev_precision"].agg(["mean", "std", "count"]).reset_index())
    for (ps, var, d), g in cell.groupby(["param_set", "variant", "delay"]):
        m = {(r.label_seed, r.max_share_to_split): r["mean"] for _, r in g.iterrows()}
        row = {"param_set": ps, "variant": var, "delay": d,
               "n_seeds": int(g["count"].min())}
        for (ls, sh), v in sorted(m.items()):
            row[f"ls{ls}_share{sh}"] = v
        seeds = sorted({ls for ls, _ in m})
        shares = sorted({sh for _, sh in m})
        if len(seeds) == 2 and len(shares) == 2 and len(m) == 4:
            (a, b), (lo, hi) = seeds, shares  # a < b label seeds, lo < hi shares
            # Effect of moving from v3 setting to v4 setting for each factor.
            first, second = (42, 0) if set(seeds) == {0, 42} else (a, b)
            for sh in shares:
                row[f"F1_label_seed_effect@share{sh}"] = m[(second, sh)] - m[(first, sh)]
            for ls in seeds:
                row[f"F2_share_effect@ls{ls}"] = m[(ls, hi)] - m[(ls, lo)]
            v3 = m.get((42, 0.99))
            v4 = m.get((0, 1.0))
            if v3 is not None and v4 is not None:
                row["total_v3_to_v4"] = v4 - v3
                row["interaction"] = (v4 - m[(0, 0.99)]) - (m[(42, 1.0)] - v3)
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(path: str) -> str:
    res = pd.read_csv(path)
    eff = factor_effects(res)
    lines = [f"# Controlled rerun summary ({path})", "",
             "Dev Pr@k, mean over HAT seeds. F1 = label seed 42 -> 0, "
             "F2 = max_share_to_split 0.99 -> 1.0 (v3 -> v4 direction).", "",
             eff.to_string(index=False, float_format=lambda v: f"{v:+.5f}")]
    rep = res.dropna(subset=["reported"])
    if len(rep):
        lines += ["", "## Reproduction of the weekly-report cells", "",
                  rep[["param_set", "variant", "label_seed", "max_share_to_split",
                       "rounded_params", "reported", "dev_precision", "diff"]]
                  .to_string(index=False, float_format=lambda v: f"{v:.5f}")]
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/paysim.csv")
    p.add_argument("--out", default="results/b2_controlled_rerun.csv")
    p.add_argument("--chunks-out", default=None)
    p.add_argument("--param-sets", default="default,v3,v4")
    p.add_argument("--variants", default=",".join(VARIANTS))
    p.add_argument("--label-seeds", default="42,0")
    p.add_argument("--shares", default="0.99,1.0")
    p.add_argument("--delays", default="protocol",
                   help="comma list: 'protocol' and/or a Timedelta such as 48h (F3)")
    p.add_argument("--hat-seeds", default="42")
    p.add_argument("--fraction", type=float, default=1.0,
                   help="leading share of the trimmed stream (smoke tests only; studies used 1)")
    p.add_argument("--drop-features", default="")
    p.add_argument("--v3-params", default=None,
                   help="JSON {variant: {grace_period, delta, tau, nb_threshold}} with the exact "
                        "v3 best trials; replaces the rounded Table 4 values")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--summarize", metavar="CSV", default=None)
    args = p.parse_args()

    if args.summarize:
        print(summarize(args.summarize))
        return

    def split(text, cast=str):
        return [cast(x.strip()) for x in text.split(",") if x.strip()]

    param_sets = {k: {v: dict(p) for v, p in vs.items()} for k, vs in PARAM_SETS.items()}
    if args.v3_params:
        with open(args.v3_params, encoding="utf-8") as f:
            for variant, params in json.load(f).items():
                param_sets["v3"][variant] = dict(params)
                ROUNDED.discard(("v3", variant))
    jobs = grid(split(args.param_sets), split(args.variants), split(args.label_seeds, int),
                split(args.shares, float), split(args.delays), split(args.hat_seeds, int))
    for j in jobs:
        if j["param_set"] not in param_sets or j["variant"] not in VARIANTS:
            p.error(f"unknown parameter set or variant in {j}")
    chunks_out = args.chunks_out or re.sub(r"(\.csv)?$", "_chunks.csv", args.out, count=1)
    if os.path.exists(args.out):
        prev = pd.read_csv(args.out)
        done = {tuple(r) for r in prev[KEY].astype(str).itertuples(index=False)}
        jobs = [j for j in jobs if tuple(str(j[k]) for k in KEY) not in done]
    print(f"{len(jobs)} runs on {args.workers} workers", flush=True)
    if args.dry_run:
        for j in jobs:
            print(j, "reported:", reported_for(**j))
        return
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    drop = split(args.drop_features)
    try:  # fail here, not inside the worker initializer
        select_features(PAYSIM_FEATURES, drop)
    except ValueError as e:
        p.error(str(e))
    # Group jobs by label setting so each worker relabels rarely.
    jobs.sort(key=lambda j: (j["label_seed"], j["delay"]))
    initargs = (args.data, args.fraction, drop, param_sets)
    if args.workers == 1:  # in-process: easier to debug, no pickling
        init(*initargs)
        results = map(run, jobs)
    else:
        ex = ProcessPoolExecutor(args.workers, initializer=init, initargs=initargs)
        results = (f.result() for f in as_completed([ex.submit(run, j) for j in jobs]))
    for row, chunk_rows in results:
        chunk_rows.to_csv(chunks_out, mode="a", index=False,
                          header=not os.path.exists(chunks_out))
        pd.DataFrame([row]).to_csv(args.out, mode="a", index=False,
                                   header=not os.path.exists(args.out))
        rep = "" if row["reported"] is None else \
            f" reported={row['reported']:.5f} diff={row['diff']:+.5f}"
        print(f"done {row['param_set']}/{row['variant']} ls={row['label_seed']} "
              f"share={row['max_share_to_split']} D={row['delay_value']} "
              f"seed={row['hat_seed']}: dev Pr@k={row['dev_precision']:.5f}{rep} "
              f"({row['elapsed_s']:.0f}s)", flush=True)
    if args.workers != 1:
        ex.shutdown()
    print(f"wrote {args.out} and {chunks_out}")
    print(summarize(args.out))


if __name__ == "__main__":
    main()
