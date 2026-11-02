# HAT vs GaussianNB on PaySim (cloud run, 2026-10-31)

Setup: PaySim TRANSFER/CASH_OUT, tail trimmed, 2,621,525 rows, features TX_AMOUNT, is_transfer, hour_of_day.
Protocol labels: D = 28 h, label seed 0. Prequential over the whole stream, k = prefix fraud rate x chunk size.
Dev = 20-50% (4 daily chunks, fraud rate 0.14%), suffix = 50-100% (8 daily chunks, 0.17%).
HAT: 5 seeds (0-4), River 0.26.1. GaussianNB has no randomness (1 run).
Script: `scripts/compare_hat_paysim.py` (branch `quan/hat-script-fixes`). Raw results (CSV) are not committed (repo keeps results out of git); rerun the script or ask Quân for the file.

## Suffix, daily chunks (main result)

| Model | Pr@k mean | sd over seeds | Recall@k | AUC-PR | days > 2x base rate (of 8) | leaves |
|---|---|---|---|---|---|---|
| GaussianNB | **0.053** | - | 0.062 | 0.021 | 8.0 | - |
| HAT gini/mc, share 0.99 (default) | 0.029 | 0.007 | 0.032 | 0.019 | 3.8 | 3.4 |
| HAT hellinger/nba, 0.99 | 0.021 | 0.017 | 0.022 | 0.016 | 3.0 | 2.2 |
| HAT gini/mc, 1.0 | 0.020 | 0.014 | 0.021 | 0.018 | 5.4 | 25 |
| HAT gini/mc, Optuna v4 best | 0.019 | 0.014 | 0.023 | 0.016 | 2.6 | 21 |
| HAT info_gain/nba, 0.99 | 0.009 | 0.004 | 0.007 | 0.006 | 0.8 | 1 |
| HAT hellinger/nba, Optuna v4 best | 0.006 | 0.002 | 0.007 | 0.003 | 3.0 | 25 |
| HAT info_gain/nba, 1.0 | 0.004 | 0.003 | 0.005 | 0.002 | 2.0 | 21 |
| HAT info_gain/nba, Optuna v4 best | 0.003 | 0.002 | 0.003 | 0.002 | 2.0 | 22 |
| HAT hellinger/nba, 1.0 | 0.003 | 0.001 | 0.003 | 0.002 | 1.4 | 29 |

Random ranking gives Pr@k about 0.0017 on the suffix.

## Dev, daily chunks

GaussianNB 0.041; HAT gini 0.99 0.032 (sd 0.020); hellinger 0.99 0.029 (sd 0.029); gini v4-best 0.019; all others <= 0.012.
The v4 best trials (dev 0.056 / 0.032 / 0.021 in Vinh's run with seed 42) give 0.019 / 0.003 / 0.005 on dev with seeds 0-4: they were chosen on one seed and one lucky day.

## Findings

1. GaussianNB beats every HAT setting on dev and suffix, and is above twice the base rate on all 8 suffix days. HAT is erratic day to day (e.g. gini 0.99 seed 0: 0.118, 0.029, 0.003, 0.001, 0, 0.001, 0.056, 0.115).
   Paired over the 8 suffix days, NB - HAT is positive for every seed (gini 0.99: +0.012 to +0.030; hellinger 0.99: +0.010 to +0.049); Wilcoxon p < 0.05 for 5 of 10 seed pairs, so not yet a clean significance claim with 8 days.
2. max_share_to_split=1.0 hurts on PaySim for every variant. Keep River's default 0.99.
3. Optuna on 4 dev days with one seed does not transfer: tuned settings are no better than defaults on other seeds.
4. A single-leaf HAT with nba (info_gain 0.99) ranks near random: under 0.2% fraud the adaptive leaf picks majority class over naive Bayes, so scores are constant. This is not the same model as GaussianNB.
5. 6-hour chunks are not usable for Pr@k on PaySim: some night chunks are 64-100% fraud (fraud continues while genuine volume drops), so every model gets Pr@k 0.2-0.3 there. If a finer chunk is used it must report lift (Pr@k / chunk fraud rate) or drop such chunks.

## Not explained

Vinh's v3 dev results (info_gain default 0.056 with max_share 0.99) could not be reproduced here (0.001-0.006 over 5 seeds). His script needs to be compared line by line with this one.
