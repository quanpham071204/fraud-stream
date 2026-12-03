# HAT/ARF Leaf Prediction and Temporal Feature Experiments

**Branch:** `vinh/hat-arf-leaf-experiments`  
**Status:** Stage 1 and targeted five-seed validation completed (2026-12-03).  
**Scope:** Post-H1 exploratory experiments on dev only; original H1 results remain unchanged.

## 1. Motivation

Following the H1 evaluation, we investigated whether the weak ranking performance of online models could be improved by changing leaf prediction or adding a temporal feature. In particular, large groups of transactions tied at the top-k boundary motivated a comparison of majority class (MC), Naive Bayes (NB), and adaptive Naive Bayes (NBA).

The experiment isolates these changes while retaining previously selected hyperparameters. It is not a new hyperparameter search.

## 2. Implementation

- `scripts/explore_leaf_prediction.py`: independent experiment runner, with model/configuration/seed selection, multiprocessing, resumable per-run artifacts, dataset SHA256 and protocol checks, and metadata compatibility checks.
- `tests/test_leaf_experiments.py`: tests for the experiment matrix, baseline definitions, night-hour boundaries, suffix guard, and preservation of model parameters.
- `results/hat_arf_leaf_experiments/stage1/`: experiment metadata, per-run results and aggregated CSVs. Both stages share this directory to reuse completed runs.

The existing dataset, delayed-label and prequential evaluation pipeline is reused. No changes to H1 or the original tuning scripts are required.

## 3. Experimental protocol

| Setting | Value |
|---|---|
| Dataset | PaySim, TRANSFER/CASH_OUT, 2,621,525 retained rows |
| Split | 20% tuning prefix / 30% dev / 50% suffix |
| Model input | First 50% only; metrics on dev only |
| Label delay | Protocol v2, D = 28 hours |
| Label noise | 5% unreported frauds |
| Label seed | 0 |
| Model seeds | Stage 1: 0; Stage 2: 0–4 for HAT E0/E3 |
| Primary metric | Mean daily tie-aware Precision@k |
| Primary / sensitivity chunks | 24h / 6h |
| Daily dev chunks | 4 |
| Alert budget | alpha = 1; prefix fraud rate = 0.0019974531702644164 |
| River | 0.26.1 |

Base features: `TX_AMOUNT`, `is_transfer`, `hour_of_day`.

The additional feature follows the existing temporal-feature experiment:

```python
is_night = ((hour_of_day >= 21) | (hour_of_day <= 8)).astype(int)
```

Previously selected parameters are loaded from:

- `results/hat_multiseed/gini/selected_params.json` (HAT Gini/MC, trial 025).
- `results/arf/optuna_final/selected_params.json` (ARF, trial 027).

ARF's default leaf prediction was verified as NBA in River 0.26.1; its baseline is therefore E2, not E0. Other tuned parameters remain fixed.

## 4. Stage 1 — controlled screening

All six configurations were evaluated for each model with model seed 0.

| ID | Leaf prediction | is_night | HAT Pr@k | ARF Pr@k |
|---|---|---|---:|---:|
| E0 | MC | No | **0.036141** (baseline) | 0.003531 |
| E1 | NB | No | 0.001445 | 0.001583 |
| E2 | NBA | No | 0.001852 | **0.013513** (baseline) |
| E3 | MC | Yes | **0.053219** | 0.006562 |
| E4 | NB | Yes | 0.001314 | 0.002579 |
| E5 | NBA | Yes | 0.003370 | 0.005409 |

Both seed-0 baselines reproduce the earlier tuning results. HAT E3 improves over E0 by 47.25%. ARF E2 remains the best ARF configuration in this screening.

Switching HAT from MC to NB/NBA increases the number of distinct scores but also increases ties at the top-k boundary and substantially reduces Pr@k. More distinct scores do not necessarily imply better fraud ranking.

## 5. Stage 2 — targeted multi-seed validation

HAT E0 and E3 were evaluated on model seeds 0–4, reusing seed 0 from Stage 1 (eight additional runs).

| Seed | E0: MC | E3: MC + is_night | Difference |
|---|---:|---:|---:|
| 0 | 0.036141 | 0.053219 | +0.017078 |
| 1 | 0.030520 | 0.042119 | +0.011599 |
| 2 | 0.013295 | 0.078369 | +0.065074 |
| 3 | 0.035738 | 0.062576 | +0.026838 |
| 4 | 0.021854 | 0.067311 | +0.045456 |
| **Mean** | **0.027510** | **0.060719** | **+0.033209** |

| Metric | E0 | E3 | Relative change |
|---|---:|---:|---:|
| Mean daily Pr@k | 0.027510 | 0.060719 | +120.7% |
| Mean daily Recall@k | 0.038865 | 0.087577 | +125.3% |
| Pr@k standard deviation | 0.009815 | 0.013790 | +40.5% |
| Maximum tied at k | 85,694 | 26,288 | -69.3% |
| Mean unique scores | 166.30 | 87.60 | -47.3% |
| Mean tied/k | 25.450656 | 17.910318 | -29.6% |
| Mean elapsed time (s) | 379.23 | 444.19 | +17.1% |

E3 outperforms E0 on all five seeds. The improvement occurs without retuning HAT. Both precision and recall improve, while ties at the alert boundary decrease in aggregate despite fewer distinct scores.

Elapsed time covers prefix training and scoring; prediction p99 latency is measured on dev. The elapsed-time comparison is descriptive because parallel workloads differ.

## 6. Reproduction

Run from the repository root in the project environment. Both selected-parameter JSON files must be available, even for HAT-only runs. Replace the dataset path if necessary. Use PowerShell:

```powershell
python -m pytest tests/test_leaf_experiments.py -v

# Reproduce seed-0 baselines
python scripts/explore_leaf_prediction.py --data data/paysim.csv --baseline-only --seeds 0 --workers 2

# Stage 1: all 12 configurations
python scripts/explore_leaf_prediction.py --data data/paysim.csv --models hat arf --seeds 0 --workers 4

# Stage 2: HAT E0 and E3, five seeds
python scripts/explore_leaf_prediction.py --data data/paysim.csv --models hat --experiments E0 E3 --seeds 0 1 2 3 4 --workers 4
```

Keep the same output directory and environment to resume completed jobs. The runner rejects incompatible metadata; use `--output` with a new directory for a changed experiment. Run only one coordinator per output directory. Use `--hat-params` and `--arf-params` to override parameter file paths.

Output files:

| File | Contents |
|---|---|
| `run_metadata.json` | Dataset, parameter and source hashes; environment and protocol settings |
| `summary.csv` | Aggregated metrics by model and configuration, including seed count |
| `seed_scores.csv` | Per-seed metrics, runtime, update time, dev p99 latency and HAT tree statistics |
| `chunks.csv` | Daily and 6-hour chunk metrics, ties and distinct scores |
| `<model>_<experiment>_<seed>.json` | Individual run summary |
| `<model>_<experiment>_<seed>_chunks.csv` | Individual run chunk metrics |

The completed experiment contains 20 model runs: 12 screening runs and 8 additional HAT runs. Aggregated results retain the single-seed screening configurations alongside the five-seed HAT configurations.

## 7. Conclusions and limitations

- Adding `is_night` to HAT Gini/MC is promising: mean dev Pr@k improves from 0.027510 to 0.060719 across five seeds.
- Changing leaf prediction alone does not improve HAT or ARF over their respective baselines in the tested seed-0 configurations.
- ARF alternatives and HAT NB/NBA alternatives were screened with only one seed and fixed hyperparameters; their results do not rule out improvements after retuning.
- Five model seeds share the same dev period and label realization. They do not constitute five independent datasets or establish out-of-sample generalization. Only four daily dev chunks are available.
- These are exploratory experiments after H1. No suffix evaluation was performed and no H1 conclusion is replaced. The H1 lock file was unavailable for exact configuration cross-checking.
- The full Stage 2 daily-chunk analysis and independent clean-working-tree test verification remain to be confirmed.

## 8. Proposed next step (pending team/advisor agreement)

Review Stage 2 daily chunks and cost metrics, then consider targeted two-stage tuning of HAT Gini/MC with `is_night` on dev only. Use E3 (mean Pr@k = 0.060719) as the reference candidate. Retain E3 if retuning does not improve the five-seed mean. Do not reopen suffix for model selection or alter the original H1 evaluation.
