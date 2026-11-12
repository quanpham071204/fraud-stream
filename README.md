# XGBoost baselines and Optuna tuning — PaySim Protocol v2

**Status (2026-11-12):** Dev baseline evaluation and Optuna tuning completed; suffix evaluation and cross-model comparisons pending.

## Scope and implementation

- `src/fraudstream/batch.py`: XGBoost Static (one fit per evaluation segment), Batch Expanding (retrain periodically on all eligible matured labels), and Batch Sliding (retrain periodically on a fixed-duration recent window of eligible matured labels).
- `scripts/run_xgboost.py`: dev smoke/baseline evaluation; deliberately disallows suffix.
- `scripts/tune_xgboost.py`: separate Optuna TPE studies per mode, SQLite resume, per-trial CSV, best-parameters JSON, and metadata JSON.
- `tests/test_batch.py`: checks static fit count, maturity cutoff, observed-label training, expanding/sliding behavior, leakage guard, repeatability, and target-feature guard (subject to the committed test version).

## Protocol and evaluation

- Dataset: PaySim, 2,621,525 rows after preprocessing; features: `TX_AMOUNT`, `is_transfer`, `hour_of_day`.
- Chronological split: 20% prefix / 30% dev / 50% suffix; `t20=2020-01-06 13:00`, `t0=2020-01-10 15:00`.
- Protocol delay: `D=1 day 04:00`; training uses matured `OBSERVED_LABEL` only, not unavailable future ground-truth labels.
- Primary evaluation: daily chunks; tie-aware Precision@k; alert budget derived from the prefix fraud rate (`0.002899` in this XGBoost run), alpha 1.
- Dev has four reported daily chunks; confidence intervals based on so few chunks should not be treated as reliable.
- No suffix results were used to choose XGBoost hyperparameters.

## IMPORTANT: vectorized batch inference vs. transaction-wise inference

**Performance optimization:** The optimized `batch.py` predicts scores for a group of transactions with a single vectorized `predict_proba(window[features])` call, rather than invoking `predict_proba()` once per transaction in a Python loop. **Each transaction still receives its own prediction score.** This is an inference implementation change, not permission to use future labels.

Within a scoring window, the model remains fixed; retraining is performed only at the configured boundary using labels matured by that boundary. Batch inference is distinct from Batch Expanding/Sliding **retraining**.

**Latency caveat:** `latency_ms` in the optimized implementation is *amortized batch prediction time per transaction*. Its p99 must not be interpreted as actual end-to-end per-transaction online serving latency, nor compared directly with the old row-by-row latency p99. Throughput and training/update cost can be reported separately. Batch scoring may also change the execution setting relative to strictly event-by-event streaming, even when predictions are causally valid.

## Optuna design

- Three separate studies: `static`, `expanding`, `sliding`.
- 30 completed trials per study; TPE sampler seed 42; model seed 0; delayed-label seed 0.
- Objective: mean daily dev Precision@k. Search parameters: `max_depth`, `learning_rate`, `n_estimators`, `subsample`, `colsample_bytree`, `scale_pos_weight`.
- An additional **Static-only** 30-trial study optimized mean performance across model seeds 0–4. This is a different objective and must not be directly ranked against the single-seed best objective.
- The single-seed Static study resumed after 3 trials. Reseeding the TPE sampler on resume means its trial sequence is not guaranteed to match a single uninterrupted 30-trial study.

## Dev results

| Model | Baseline Pr@k | Best Optuna Pr@k | Best trial | Trials | Model seeds |
|---|---:|---:|---:|---:|---|
| Static | 0.184798 | 0.191652 | 16 | 30 | 0 |
| Expanding | 0.189321 | 0.195722 | 12 | 30 | 0 |
| Sliding | 0.189321 | 0.195722 | 12 | 30 | 0 |
| Static, five-seed study | — | 0.189306 | 11 | 30 | 0–4 |

Exact best parameters are stored in each study's `*_best_params.json`; do not reconstruct them from rounded table values.

Expanding and Sliding produced identical dev objective values for all 30 matched trials. During this dev interval, the configured sliding window still covered the available matured history, so this does **not** establish that the methods behave identically once older observations leave the window.

## Reproduction

```powershell
python -m pytest tests/test_batch.py -v

python scripts/run_xgboost.py `
  --data data/paysim.csv `
  --segment dev `
  --mode all `
  --out results/xgboost/dev_all.csv

python scripts/tune_xgboost.py `
  --data data/paysim.csv `
  --mode all `
  --trials 30 `
  --out-dir results/xgboost/optuna

# Separate multi-seed objective study (Static only)
python scripts/tune_xgboost.py `
  --data data/paysim.csv `
  --mode static `
  --trials 30 `
  --model-seeds 5 `
  --out-dir results/xgboost/optuna_5seeds
```

`--trials` is the target number of completed trials, including those already stored in SQLite. For a clean reproduction, use an empty output directory. Record dependency versions and the Git commit from the metadata.

## Artifacts to commit

- Source scripts, tests, and this report.
- `results/xgboost/dev_all.csv`, `results/xgboost/dev_all_chunks.csv`, and applicable training audit logs.
- `results/xgboost/optuna/{static,expanding,sliding}_{trials.csv,best_params.json,metadata.json}` (explicit file paths rather than brace expansion in PowerShell).
- `results/xgboost/optuna_5seeds/static_{trials.csv,best_params.json,metadata.json}`.

Keep raw PaySim data, virtual environments, caches, and SQLite `.db` files out of ordinary Git history. Preserve `.db` files separately if study resumption/audit is needed.

