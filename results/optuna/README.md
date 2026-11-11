# Optuna v3/v4 Results

- Dataset: PaySim, 2,621,525 rows; fraction=1.0.
- Models: HAT Info Gain/NBA, Gini/MC, Hellinger/NBA.
- Protocol: 20/30/50 split, 28-hour label delay, 1-day chunks.
- Environment: River 0.26.1; Optuna TPE sampler seed=42 in current script.
- Model seed: 42; v3 label seed: 42; v4 label seed: 0.
- max_share_to_split: v3=0.99; v4=1.0.
- Trials: 30 completed per variant per version.
- v4 Info Gain additionally has one unfinished RUNNING trial (#13).
- Reproduction: all six best Precision@k values match historical summaries.
- Note: only four dev chunks; confidence intervals are unreliable.
- Script: python scripts/reproduce_optuna.py --variant all --mode best
- Historical tuning dates: 2026-10-30 to 2026-10-31.
- Reproduction documentation commit: 1499167.
