"""Other causes behind the GaussianNB vs HAT ranking on PaySim (plan item C3).

Advisor (2026-11-09): after the hour_of_day ablation, check whether other
causes remain. This script reads the per-chunk CSV(s) written by
compare_hat_paysim.py (no new model runs) and, on the suffix, checks the
suspects listed in the plan:

1. ties at the k-th score (Pr@k is then an expectation over random
   tie-breaking, not a ranking): share of chunks with tied > 1, median
   tied / k;
2. the last N daily chunks (trimmed tail, low volume): mean Pr@k with and
   without them, and whether the ranking changes;
3. night chunks (6-hour chunks overlapping 03:00-09:00, ~70 transactions,
   nearly all fraud): mean Pr@k / lift with and without them;
4. the ranking of the configurations in each subset.

Every number is a seed average per chunk first (protocol, Section 5), then
a mean over chunks. Descriptive only: no test, too few chunks.

    python scripts/other_causes.py results/default_all_chunks.csv --label with_hour \
        results/ablation_no_hour_chunks.csv --label no_hour --out results/c3_other_causes.md
"""

from __future__ import annotations

import argparse

import pandas as pd

NIGHT = (3, 9)  # PaySim hours with very few, mostly fraudulent transactions


def seed_mean(chunks: pd.DataFrame, cols=("precision", "lift", "tied", "k", "n",
                                           "fraud_rate", "informative")) -> pd.DataFrame:
    """One row per (config, chunk_h, chunk_start): metrics averaged over seeds."""
    cols = [c for c in cols if c in chunks]
    d = chunks.copy()
    if "informative" in d:
        d["informative"] = d["informative"].astype(str).str.lower().isin(["true", "1"])
    return d.groupby(["config", "chunk_h", "chunk_start"], as_index=False)[cols].mean()


def overlaps_night(start: pd.Series, hours: float, night=NIGHT) -> pd.Series:
    """True when [start, start + hours) overlaps the night window of the
    same or the next day."""
    s = start.dt.hour + start.dt.minute / 60
    e = s + hours
    lo, hi = night
    return ((s < hi) & (e > lo)) | ((s < hi + 24) & (e > lo + 24))


def tail_flags(starts: pd.Series, n_tail: int) -> pd.Series:
    last = sorted(starts.unique())[-n_tail:] if n_tail else []
    return starts.isin(last)


def ranking(table: pd.DataFrame, col: str) -> str:
    order = table.sort_values(col, ascending=False)
    return " > ".join(order["config"])


def analyse(chunks: pd.DataFrame, n_tail: int = 3) -> dict[str, pd.DataFrame]:
    suf = chunks[chunks["segment"] == "suffix"] if "segment" in chunks else chunks
    m = seed_mean(suf)
    out = {}

    # 1. ties, per run (before seed averaging, so `tied` stays an integer)
    ties = (suf.assign(tie_ratio=suf["tied"] / suf["k"], has_tie=suf["tied"] > 1)
             .groupby(["config", "chunk_h"])
             .agg(n_chunk_runs=("tied", "size"), share_tied=("has_tie", "mean"),
                  median_tied_over_k=("tie_ratio", "median"), max_tied=("tied", "max"))
             .reset_index())
    out["ties"] = ties

    # 2. tail, primary daily chunks
    day = m[m["chunk_h"] >= 24].copy()
    if len(day):
        day["tail"] = tail_flags(day["chunk_start"], n_tail)
        t = (day.groupby("config")
                .apply(lambda g: pd.Series({
                    "pr_all": g["precision"].mean(),
                    "pr_without_tail": g.loc[~g["tail"], "precision"].mean(),
                    "pr_tail_only": g.loc[g["tail"], "precision"].mean()}),
                    include_groups=False)
                .reset_index())
        t["tail_effect"] = t["pr_all"] - t["pr_without_tail"]
        out["tail"] = t

    # 3. night, sub-day chunks
    sub = m[m["chunk_h"] < 24].copy()
    if len(sub):
        sub["night"] = overlaps_night(sub["chunk_start"], float(sub["chunk_h"].iat[0]))
        info = sub["informative"] if "informative" in sub else True
        n = (sub.assign(info=info)
                .groupby("config")
                .apply(lambda g: pd.Series({
                    "pr_all": g["precision"].mean(),
                    "pr_day_only": g.loc[~g["night"], "precision"].mean(),
                    "pr_night_only": g.loc[g["night"], "precision"].mean(),
                    "lift_informative": g.loc[g["info"] > 0.5, "lift"].mean(),
                    "lift_informative_day": g.loc[(g["info"] > 0.5) & ~g["night"], "lift"].mean(),
                    "n_night": int(g["night"].sum()), "n_chunks": len(g)}),
                    include_groups=False)
                .reset_index())
        n["night_effect"] = n["pr_all"] - n["pr_day_only"]
        out["night"] = n

    # 4. rankings
    ranks = []
    if "tail" in out:
        for col in ("pr_all", "pr_without_tail"):
            ranks.append({"subset": f"1 day, {col}", "ranking": ranking(out["tail"], col)})
    if "night" in out:
        for col in ("pr_all", "pr_day_only", "lift_informative", "lift_informative_day"):
            ranks.append({"subset": f"sub-day, {col}", "ranking": ranking(out["night"], col)})
    out["ranking"] = pd.DataFrame(ranks)
    return out


def render(label: str, res: dict[str, pd.DataFrame]) -> str:
    fmt = lambda v: f"{v:.4f}"  # noqa: E731
    parts = [f"## {label}"]
    titles = {"ties": "Ties at k (suffix)", "tail": "Tail of the suffix (daily chunks)",
              "night": "Night chunks 03:00-09:00 (sub-day chunks)", "ranking": "Rankings"}
    for key, title in titles.items():
        if key in res and len(res[key]):
            parts += [f"### {title}", "```", res[key].to_string(index=False, float_format=fmt), "```"]
    return "\n".join(parts)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("chunks", nargs="+", help="per-chunk CSVs from compare_hat_paysim.py")
    p.add_argument("--label", action="append", default=None,
                   help="one label per CSV, in order (default: file names)")
    p.add_argument("--tail-chunks", type=int, default=3)
    p.add_argument("--out", default=None)
    args = p.parse_intermixed_args()
    labels = args.label or args.chunks
    if len(labels) != len(args.chunks):
        p.error("give one --label per CSV")
    text = ["# C3: other causes (descriptive, suffix only)",
            f"Inputs: {', '.join(args.chunks)}; tail = last {args.tail_chunks} daily chunks; "
            f"night = sub-day chunks overlapping {NIGHT[0]:02d}:00-{NIGHT[1]:02d}:00."]
    for path, label in zip(args.chunks, labels):
        chunks = pd.read_csv(path, parse_dates=["chunk_start"])
        text.append(render(label, analyse(chunks, args.tail_chunks)))
    md = "\n\n".join(text)
    print(md)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(md + "\n")


if __name__ == "__main__":
    main()
