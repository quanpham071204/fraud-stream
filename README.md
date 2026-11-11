# Optuna v3–v4 Reproduction and Ablation Study

This document summarizes the reproduction and controlled ablation experiments for three Hoeffding Adaptive Tree (HAT) variants evaluated on the PaySim fraud-detection dataset:

- **Info Gain + Naive Bayes Adaptive (NBA)**
- **Gini + Majority Class (MC)**
- **Hellinger + Naive Bayes Adaptive (NBA)**

## Completed Work

- Inspected the Git changes between the historical Optuna v3 and v4 scripts, including the delayed-label random seed and `max_share_to_split` configuration.
- Re-evaluated the saved best hyperparameter configurations for all three HAT variants from both versions (six configurations total).
- Matched all six reproduced development-set Precision@k values to the archived results.
- Ran a controlled 2 × 2 ablation of `label_seed` (`42` or `0`) and `max_share_to_split` (`0.99` or `1.0`) using fixed default HAT hyperparameters.
- Verified the PaySim input SHA-256 and documented the experimental protocol and limitations.
- Archived the original Optuna v3/v4 study summaries and per-trial logs (30 completed trials per variant and version).

## Historical Optuna Tuning Logs

The historical studies contain **90 completed trials in v3** and **90 completed trials in v4**, across three HAT variants (30 completed trials each). The v4 Info Gain log also contains an unfinished trial **#13 (`RUNNING`)**; it is preserved for auditability and is **not** counted among completed trials or used to select the best configuration.

| Archived file | Contents |
|---|---|
| [summary_v3.csv](results/optuna/summary_v3.csv) | Historical v3 best trials, parameters, and metrics |
| [summary_v4.csv](results/optuna/summary_v4.csv) | Historical v4 best trials, parameters, and metrics |
| [trials_v3.csv](results/optuna/trials_v3.csv) | 90 v3 trial records, combined with a `variant` column |
| [trials_v4.csv](results/optuna/trials_v4.csv) | 91 v4 trial records, including unfinished trial #13 and a `variant` column |
| [Results provenance](results/optuna/README.md) | Archive metadata and reproducibility notes |

The current `scripts/tune_hat.py` configures `optuna.samplers.TPESampler(seed=42)` and records a bootstrap seed of `0`. Historical sampler settings should be attributed to historical code/metadata only after separately verifying that provenance. The archived study logs are **not** a reproduction of the full Optuna search trajectory.

## Key Results

### Saved best configurations

| HAT variant | v3 best dev Precision@k | v4 best dev Precision@k |
|---|---:|---:|
| Info Gain + NBA | 0.055918 | 0.031806 |
| Gini + MC | 0.070520 | 0.056183 |
| Hellinger + NBA | 0.062187 | 0.020995 |

All six saved best configurations reproduced their archived development-set Precision@k scores. These values describe **different selected configurations** and should not be interpreted as a paired causal comparison of v3 and v4.

### Controlled ablation: default hyperparameters

| Variant | Label seed 42 / split 0.99 | Label seed 0 / split 0.99 | Label seed 42 / split 1.0 | Label seed 0 / split 1.0 |
|---|---:|---:|---:|---:|
| Info Gain + NBA | 0.055918 | 0.001111 | 0.001090 | 0.002327 |
| Gini + MC | 0.067091 | 0.011708 | 0.000791 | 0.001668 |
| Hellinger + NBA | 0.051296 | 0.081647 | 0.011844 | 0.002360 |

Both the delayed-label seed and the splitting parameter materially affected observed Precision@k, with interactions varying by HAT variant. In the tested conditions, `max_share_to_split=1.0` generally performed worse than `0.99`, but these limited experiments do **not** establish a universally better setting.

**Limitations:** The development evaluation contains only four daily chunks, so confidence intervals are unreliable. This study reproduces **saved configuration-level results**, not the full Optuna trial-search trajectories. The held-out suffix is not evaluated in this reproduction study; no claim of generalization or statistical superiority is made.

## Reproduction Resources

- [Reproduction script](scripts/reproduce_optuna.py)
- [Detailed reproduction report](docs/optuna_v3_v4_reproduction.md)
- [Committed Optuna summaries and trial logs](results/optuna/)
- Local reproduction outputs: `results/optuna_reproduction_result/` (Git-ignored; not available through the repository unless explicitly added).
- Best-configuration JSON files must be available at the location expected by `scripts/reproduce_optuna.py`; check the script before running.

The original PaySim CSV is **not** committed to Git. Its SHA-256 in the reproduced runs is:

```text
16910f90577b0d981bf8ff289714510bb89bc71bff7d3f220f024e287e4eea6b
```

From the repository root, after installing the project's dependencies and placing the JSON configuration files at the path expected by the script:

```powershell
python scripts/reproduce_optuna.py --data <path-to-paysim.csv> --variant all --mode defaults --output results/optuna_reproduction_result/results_all_defaults
python scripts/reproduce_optuna.py --data <path-to-paysim.csv> --variant all --mode best --output results/optuna_reproduction_result/results_all_best
```

The `best` mode requires six saved configuration JSON files. Confirm their actual location in the reproduction script before running; the README alone does not establish the script's reference path. Replace `<path-to-paysim.csv>` with the local PaySim dataset path.

For methodology, historical differences, interpretation, and additional limitations, see the [full report](docs/optuna_v3_v4_reproduction.md).
