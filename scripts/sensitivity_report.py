"""Paired comparisons for the primary and the sensitivity chunk lengths.

Reads the per-chunk CSV written by compare_hat_paysim.py, averages each
chunk over seeds (protocol, Section 5), and for every chunk length
compares each candidate configuration with the reference on the suffix:
mean difference with block-bootstrap CI, Wilcoxon p (Holm across the
candidates of one table), and non-inferiority against delta.

- Primary chunk (1 day): Pr@k on every chunk, as in H1.
- Sub-day chunks (6 h): Pr@k and lift on informative chunks only, with
  bootstrap by whole days, counted from the segment start (see
  fraudstream.evaluation, SENSITIVITY).

delta is derived on dev for each chunk length and metric with the
protocol rule (Eq. 1): 0.5 * M1 with M1 = LB95[reference - static] when
--static is given, otherwise the fallback 0.10 * reference mean on dev.
--margin overrides it for Pr@k.

    python scripts/sensitivity_report.py results/compare_chunks.csv \
        --reference gaussian_nb --out results/sensitivity.md
"""

from __future__ import annotations

import argparse
import warnings

import pandas as pd

from fraudstream.evaluation import (MAX_INFORMATIVE_RATE, MIN_K, holm,
                                   paired_comparison, protocol_margin)


def per_chunk(chunks: pd.DataFrame, config: str, segment: str, hours: float,
              metric: str) -> pd.Series:
    """Seed-averaged per-chunk metric, informative chunks only below 1 day."""
    d = chunks[(chunks["config"] == config) & (chunks["segment"] == segment)
               & (chunks["chunk_h"] == hours)]
    if hours < 24:  # recomputed so the current MIN_K / MAX_INFORMATIVE_RATE apply
        d = d[(d["k"] >= MIN_K) & (d["fraud_rate"] <= MAX_INFORMATIVE_RATE)]
    return d.groupby("chunk_start")[metric].mean()


def report(chunks: pd.DataFrame, reference: str, static: str | None,
           margin: float | None) -> pd.DataFrame:
    candidates = [c for c in chunks["config"].unique() if c not in (reference, static)]
    rows = []
    for hours in sorted(chunks["chunk_h"].unique(), reverse=True):
        sub_day = hours < 24
        # Day boundaries from the segment start, so a day matches a 1-day chunk.
        origin = {seg: chunks.loc[(chunks["segment"] == seg) & (chunks["chunk_h"] == hours),
                                  "chunk_start"].min() for seg in ("dev", "suffix")}
        for metric in (["precision"] if hours >= 24 else ["precision", "lift"]):
            ref_dev = per_chunk(chunks, reference, "dev", hours, metric)
            if static is not None:
                m = protocol_margin(ref_dev, per_chunk(chunks, static, "dev", hours, metric),
                                    by_day=sub_day, origin=origin["dev"])
            else:
                m = {"delta": 0.10 * ref_dev.mean(), "fallback": True}
            delta = margin if (margin is not None and metric == "precision") else m["delta"]
            ref = per_chunk(chunks, reference, "suffix", hours, metric)
            table = []
            for cand in candidates:
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always")
                    out = paired_comparison(per_chunk(chunks, cand, "suffix", hours, metric),
                                            ref, delta, by_day=sub_day,
                                            origin=origin["suffix"])
                table.append({"chunk_h": hours, "metric": metric, "candidate": cand,
                              "reference": reference, "delta": delta,
                              "delta_rule": "fallback" if m["fallback"] else "eq1",
                              "cand_mean": per_chunk(chunks, cand, "suffix", hours, metric).mean(),
                              "ref_mean": ref.mean(), **out, "warned": bool(w)})
            if table:
                adj = holm([r["p_wilcoxon"] for r in table])
                for r, p in zip(table, adj):
                    r["p_holm"] = p
            rows += table
    return pd.DataFrame(rows)


def to_markdown(res: pd.DataFrame) -> str:
    cols = ["chunk_h", "metric", "candidate", "n_chunks", "n_units", "cand_mean", "ref_mean", "mean_diff",
            "ci_low", "ci_high", "delta", "non_inferior", "p_holm", "ci_reliable"]
    t = res[cols].copy()
    for c in ["cand_mean", "ref_mean", "mean_diff", "ci_low", "ci_high", "delta", "p_holm"]:
        t[c] = t[c].map(lambda v: f"{v:.4g}")
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in t.itertuples(index=False)]
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("chunks", help="per-chunk CSV from compare_hat_paysim.py")
    p.add_argument("--reference", required=True,
                   help="reference configuration (the batch model for H1)")
    p.add_argument("--static", default=None, help="static configuration for delta (Eq. 1)")
    p.add_argument("--margin", type=float, default=None, help="fixed delta for Pr@k")
    p.add_argument("--out", default=None, help="write the table as Markdown")
    p.add_argument("--csv", default=None, help="write the full table as CSV")
    args = p.parse_args()

    chunks = pd.read_csv(args.chunks, parse_dates=["chunk_start"])
    res = report(chunks, args.reference, args.static, args.margin)
    md = to_markdown(res)
    print(md)
    if args.out:
        with open(args.out, "w") as f:
            f.write(md + "\n")
    if args.csv:
        res.to_csv(args.csv, index=False)


if __name__ == "__main__":
    main()
