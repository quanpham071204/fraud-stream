# PaySim: 1-day primary vs 6-hour sensitivity (cloud run, 2026-11-02)

Protocol decision (advisor, 2026-11-02): 1-day chunks stay the primary protocol and decide H1; 6-hour chunks are a sensitivity analysis only. The two need not agree; with too little evidence the result is "inconclusive".

Setup: same as `paysim_hat_vs_nb_2026-10-31.md` (2,621,525 rows after trimming, D = 28 h, label seed 0, features TX_AMOUNT, is_transfer, hour_of_day). GaussianNB (1 run) and the three HAT variants with River defaults (max_share_to_split 0.99), seeds 0-4. One prequential run per model, scored with both chunk lengths.

    python scripts/compare_hat_paysim.py --data data/paysim.csv --out results/compare.csv --configs "gaussian_nb|share0.99"
    python scripts/sensitivity_report.py results/compare_chunks.csv --reference gaussian_nb

There is no batch model yet, so this is not H1. GaussianNB is the reference here because it was the best online model so far; the same commands with `--reference <batch XGBoost> --static <static XGBoost>` give the H1 tables once those runs exist.

## Why 6-hour chunks need lift and a filter

| 6-hour chunk of the suffix | transactions | fraud rate | k |
|---|---|---|---|
| 09:00-15:00, 15:00-21:00 | 57k-100k | 0.05-0.14% | 114-200 |
| 21:00-03:00 | 12k-14k | 0.4-0.65% | 24-29 |
| 03:00-09:00 | 46-106 | 64-100% | 1 |
| last day (trimmed tail) | 900-2,700 | 2.4-8.6% | 2-5 |

PaySim keeps generating fraud at night while genuine volume almost stops. In the 03:00-09:00 chunk k = 1 and Pr@k = 1 for any ranking, so raw mean Pr@k over 6-hour chunks is about 0.24-0.30 for every model, random included (the inflated numbers in the 2026-10-31 run). Fix: a chunk is *informative* when k >= 10 and fraud rate <= 50%; 23 of 33 suffix chunks and 12 of 16 dev chunks are informative (the 7 night chunks and 3 tail chunks are left out). Lift = Pr@k / chunk fraud rate (1 = random) is reported next to Pr@k. The bootstrap resamples whole days of chunks.

## Results (suffix, seed-averaged per chunk, reference GaussianNB)

delta: protocol fallback 0.10 x reference mean on dev (no static model yet), derived separately for each chunk length and metric.

| Chunks | Metric | Candidate | n | Candidate | NB | Diff [95% CI] | delta | Non-inf. | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|
| 1 day | Pr@k | HAT gini/mc | 8 | 0.029 | 0.053 | -0.024 [-0.035, -0.020] | 0.004 | no | 0.078 |
| 1 day | Pr@k | HAT hellinger/nba | 8 | 0.021 | 0.053 | -0.032 [-0.062, -0.007] | 0.004 | no | 0.078 |
| 1 day | Pr@k | HAT info_gain/nba | 8 | 0.009 | 0.053 | -0.044 [-0.069, -0.028] | 0.004 | no | 0.023 |
| 6 h | Pr@k | HAT gini/mc | 23 | 0.046 | 0.026 | +0.020 [-0.005, +0.043] | 0.002 | no | 0.53 |
| 6 h | Pr@k | HAT hellinger/nba | 23 | 0.017 | 0.026 | -0.008 [-0.015, +0.001] | 0.002 | no | 0.54 |
| 6 h | Pr@k | HAT info_gain/nba | 23 | 0.002 | 0.026 | -0.024 [-0.041, -0.008] | 0.002 | no | 0.010 |
| 6 h | lift | HAT gini/mc | 23 | 15.3 | 8.0 | +7.3 [-0.5, +13.7] | 1.6 | yes | 0.38 |
| 6 h | lift | HAT hellinger/nba | 23 | 6.2 | 8.0 | -1.9 [-4.2, +0.8] | 1.6 | no | 0.46 |
| 6 h | lift | HAT info_gain/nba | 23 | 0.98 | 8.0 | -7.1 [-12.1, -1.9] | 1.6 | no | 0.010 |

(The run CSV counted 24 informative suffix chunks under an earlier k >= 5; the report recomputes the flag with k >= 10.) 6-hour CIs resample whole days (counted from the segment start), since dropping night chunks leaves 2-4 chunks per day and fixed blocks of 4 chunks would straddle days (raised by Vĩnh on PR #5). Both chunk lengths therefore rest on the same 8 suffix days and all CIs are flagged unreliable (< 10 resampling units): the 6-hour analysis adds resolution within a day, not independent days.

## Findings

1. **The two chunk lengths agree for info_gain HAT** (worse than NB on both, Holm p = 0.01-0.02) and **disagree for gini HAT**: NB is better on daily chunks, while on informative 6-hour chunks gini HAT is as good or better (Pr@k +0.020, lift +7.3, CIs touch 0). Hellinger is inconclusive at 6 h.
2. **Part of the daily Pr@k is the night window.** Decomposing the daily top-k (seed 0): 58 of GaussianNB's 135 suffix hits (43%) are 03:00-09:00 transactions, against 33 of 96 for gini HAT. The 1-day metric rewards learning "hour_of_day in 3-8 means fraud", a PaySim artifact (fraud generated evenly over hours, genuine traffic diurnal), and NB learns it more reliably than a 3-leaf tree. The 6-hour informative chunks remove that window and measure ranking within a period of the day, where every model is weak (NB Pr@k 0-0.07 per chunk; gini HAT seed 0 had 0-1 hits on four suffix days).
3. **HAT is erratic across seeds and days**: per-seed 6 h lift ranges 3.9-27.9 for gini and 1.0-15.4 for hellinger; gini HAT's 6 h advantage comes mostly from the first three suffix days (lift 13-65 per chunk); from 14 Jan on it is mostly below NB.
4. For the report: the H1 conclusion should come from 1-day chunks as agreed; the 6-hour analysis is a robustness check that, on PaySim, partly measures something different (no night window). Where the two disagree, report the disagreement and the night-window explanation, and call the comparison inconclusive rather than pick one.

## Not done

- Batch and static XGBoost (needed for H1 and for delta by Eq. 1). `protocol_margin` and `sensitivity_report.py --static` are ready for them; batch retraining stays daily for both chunk lengths.
- A run without `hour_of_day` would show how much of each model's daily score is the night artifact.
