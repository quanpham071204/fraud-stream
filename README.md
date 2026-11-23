# ARF Optuna Tuning — Protocol v2

## Overview

This branch implements and evaluates two-stage Optuna hyperparameter tuning for River's Adaptive Random Forest (ARF) on PaySim under Fraud Detection Experimental Protocol v2.

The objective is to select an ARF configuration using development data only, while maintaining comparability with the existing HAT and XGBoost experiments.

## Key Results

| Metric | Result |
|---|---|
| Stage 1 | 30 Optuna trials, model seed 0 |
| Stage 2 | Top 5 unique configurations + default, seeds 0–4 |
| Label seed | 0 |
| Selected configuration | Trial #27 |
| ARF default DEV Pr@k | 0.006004 |
| ARF tuned DEV Pr@k | **0.011292** |
| Relative improvement | **+88.1%** |

**Selected ARF parameters:**

```python
{
    "n_models": 15,
    "max_features": 2,
    "lambda_value": 2,
    "grace_period": 50
}
```

These are DEV selection results, not final suffix evaluation results.

## Experimental Protocol

- Dataset: PaySim, TRANSFER and CASH_OUT transactions.
- Chronological split: 20/30/50, with DEV contained in the 0–50% prefix.
- Features: `TX_AMOUNT`, `is_transfer`, `hour_of_day`.
- Label delay: D = 28 hours, including the protocol's delayed fraud labels and 5% unreported fraud.
- Alert budget: α = 1, prefix fraud rate ≈ 0.001997453.
- Primary metric: mean daily DEV Precision@k, with tie-aware handling.
- Selection seeds: label seed 0, model seeds 0–4.
- No suffix data used for hyperparameter selection.

## Reproduction

Run from the repository root after installing the project's dependencies and Optuna.

**Stage 1 — Optuna screening**

```powershell
python scripts/tune_arf.py --data data/paysim.csv --stage 1 --output results/arf/optuna_final
```

**Stage 2 — Multi-seed selection**

```powershell
python scripts/tune_arf.py --data data/paysim.csv --stage 2 --workers 2 --output results/arf/optuna_final
```

Stage 2 selects the configuration with the highest mean DEV Pr@k across five model seeds. Ties favor the default configuration.

## Outputs

- `stage1_trials.csv` — Optuna screening results.
- `stage2_seed_scores.csv` — Per-seed evaluation.
- `stage2_summary.csv` — Configuration ranking.
- `selected_params.json` — Final selected hyperparameters.
- `run_metadata.json` — Dataset, protocol and environment metadata.
- `stage1.sqlite3` — Optuna study database.

## Limitations and Next Steps

ARF tuned improves over its default configuration on DEV, but the result is sensitive to model seeds and based on only four daily DEV chunks per seed.

The selected ARF configuration should remain frozen before final comparison with HAT and XGBoost. Final H1 conclusions require the approved suffix evaluation and statistical analysis.

For complete methodology, experimental results, reproducibility details and limitations, see [ARF Optuna Tuning Report](../../report/experiments/arf_optuna_tuning.md).
