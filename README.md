## HAT Multi-Model-Seed Tuning — Completed

Extended HAT hyperparameter tuning to a two-stage Optuna workflow under Protocol v2 for three independent variants: Info Gain/NBA, Gini/MC, and Hellinger/NBA.

- **Stage 1:** 30 completed trials per variant with model seed 0.
- **Stage 2:** Top 5 configurations + default, evaluated across model seeds 0–4.
- Fixed label seed 0, retained the existing search space, and added multiprocessing and resume support.

### Results

| HAT variant | Default Pr@k | Tuned Pr@k | Selected trial |
|---|---:|---:|---:|
| Gini/MC | 0.011646 | 0.027510 | #25 |
| Info Gain/NBA | 0.002379 | 0.014566 | #21 |
| Hellinger/NBA | 0.004059 | 0.006841 | #3 |

All three variants completed both tuning stages. Hyperparameters were selected independently using mean DEV Pr@k across five model seeds. No suffix evaluation was performed.

**Implementation:** `scripts/tune_hat.py`

**Results:** `results/hat_multiseed/`

**Detailed report:** [HAT Multi-Seed Tuning Report](report/experiments/HAT_Optuna_Multiseed_Report.md)