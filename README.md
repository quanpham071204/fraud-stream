# XGBoost baselines and Optuna tuning — PaySim Protocol v2

**Status (2026-11-14):** Corrected dev baseline and Static Optuna tuning completed and reviewed. The team has agreed to standardize on **XGBoost 3.4.1** with **Python >= 3.12**; independent reproduction of best trial #27 succeeded on that XGBoost version. The dev `hour_of_day` feature ablation is complete; suffix evaluation and cross-model comparisons remain pending.

## Environment and version agreement

- **Python:** `>=3.12` (minimum team requirement; the exact Python version used for the original study should be recorded separately after checking `python --version`).
- **XGBoost:** `==3.4.1` (agreed and pinned in `requirements.txt`).
- **Independent reproduction:** a teammate reproduced all five model-seed scores of trial #27 exactly using XGBoost 3.4.1 on Python 3.12.10, NumPy 2.4.6, pandas 3.0.6, and River 0.26.1. These are the teammate's environment versions, not necessarily the original study environment.
- **Version sensitivity:** running the same trial with XGBoost 3.2.0 gave mean dev Precision@k `0.253647` instead of `0.255112` on 3.4.1. Do not mix results across XGBoost versions in final comparisons.

## Scope and implementation

- `src/fraudstream/batch.py`: XGBoost Static, Batch Expanding, and Batch Sliding, with matured-label training and a dev/suffix lifecycle.
- `scripts/run_xgboost.py`: dev baseline/smoke evaluation; suffix evaluation is deliberately blocked in this workflow.
- `scripts/tune_xgboost.py`: Optuna TPE tuning, per-trial CSV, best-parameters JSON, metadata JSON, and SQLite study storage.
- `scripts/explore_leaf_prediction.py`: post-H1 exploratory HAT/ARF leaf-prediction and `is_night` experiments on dev only; see `results/hat_arf_leaf_experiments/README.md`.
- `tests/test_batch.py`: tests for model lifecycle, label maturity, observed-label training, leakage controls, and repeatability. Run tests again on the final integrated branch; the broader phase-2 suite has not yet passed in the user's checkout.

## Protocol and evaluation

- **Dataset:** PaySim, 2,621,525 rows after preprocessing. Primary features: `TX_AMOUNT`, `is_transfer`, `hour_of_day`.
- **Chronological split:** 20% initial training prefix / 30% dev / 50% suffix; `t20 = 2020-01-06 13:00`, `t0 = 2020-01-10 15:00`.
- **Delayed labels:** `D = 1 day 04:00` (28 hours); training uses only matured `OBSERVED_LABEL` values, never future ground-truth labels.
- **Alert budget:** `k = alpha × prefix_fraud_rate × chunk_size`, with `alpha = 1` and **`prefix_fraud_rate ≈ 0.001997` from the entire 0–50% prefix**, consistent with HAT/ARF. The previous value `0.002899` from the 0–20% tuning segment was incorrect for this comparison.
- **Evaluation:** daily chunks, tie-aware Precision@k; dev contains only four reported daily chunks. Confidence intervals and claims of improvement based on so few chunks are not reliable.
- **Dev lifecycle (revised 2026-11-20, advisor feedback on information parity):** Static fits once at `t20` and stays frozen. Expanding and Sliding also fit at `t20`, then **retrain every day** during dev (cutoffs `t20 + k days`), each time on `OBSERVED_LABEL` of transactions strictly before `cutoff − D`, like the online learners that keep learning from arriving labels. Sliding keeps a fixed window equal to the matured span at its first fit (`t20 − D − start` on dev, `t0 − D − start` on suffix). Every fit is logged (`cutoff`, `window_start_inclusive`, `max_train_time_exclusive`, `n_train`, `fit_s`) in `*_training_log.json`.
  - The earlier rule (all three modes frozen at `t20`, Table 5 reading) gave identical dev scores for the three modes; those results remain in `results/xgboost/ablation/` and `results/xgboost/optuna_v2_final/` for provenance.
- **Suffix lifecycle (subject to final protocol approval):** refit at `t0`; Static remains frozen; Expanding/Sliding retrain on the prescribed schedule using matured labels, with Sliding restricted to its specified historical window. **No suffix data were used for tuning. Do not run suffix until the advisor/team confirms the Batch rule and feature set.**

## Corrected dev baseline

Run on PaySim with model seed 0, label seed 0, the primary three-feature set, and the corrected alert budget:

| Mode | Dev Precision@k | Daily chunks | Fit events during dev |
|---|---:|---:|---:|
| Static | 0.248300 | 4 | 1 |
| Expanding | 0.248300 | 4 | 1 |
| Sliding | 0.248300 | 4 | 1 |

The equality is an expected lifecycle consistency check, **not** evidence that Expanding and Sliding are equivalent on suffix. The training audit logs should be retained alongside the baseline CSV.

## Corrected Optuna study (primary result)

- **Study:** Static only; one shared dev tuning objective for all three XGBoost modes.
- **Trials:** 30/30 `COMPLETE`; TPE sampler seed **42**.
- **Model seeds:** **0, 1, 2, 3, 4**; **label seed: 0** (fixed). These are distinct sources of randomness: five model seeds do **not** replace testing multiple label seeds.
- **Objective:** mean daily dev Precision@k for each model seed, averaged across the five model seeds.
- **Search parameters:** `max_depth`, `learning_rate`, `n_estimators`, `subsample`, `colsample_bytree`, `scale_pos_weight`.
- **Best trial:** **#27**, mean dev Precision@k **0.255112** on **XGBoost 3.4.1**.
- **Best parameters:**

| Parameter | Best value (rounded for display) |
|---|---:|
| `max_depth` | 3 |
| `learning_rate` | 0.105916 |
| `n_estimators` | 123 |
| `subsample` | 0.856107 |
| `colsample_bytree` | 0.696175 |
| `scale_pos_weight` | 2.761192 |

**Use the exact unrounded values from `static_best_params.json`**, not the rounded values above, for reproduction and evaluation.

**Search-boundary caveat:** `max_depth = 3` is the **lower bound** of the tested `[3, 10]` range. The result does not establish that depth 3 is globally optimal; no expanded search is required for this study.

**Interpretation caveat:** The corrected default baseline is approximately 0.2497 in the team's reference run, versus tuned mean dev Precision@k 0.255112 (a difference of roughly 0.0054). These figures must not be presented as a demonstrated tuning improvement: baseline and tuned scores must first be compared under exactly matched model seeds and evaluation settings, and dev has only four daily chunks. The local single-seed smoke baseline of 0.248300 is likewise not directly comparable to a five-seed tuned objective.

**Version agreement and verification:** The team has **confirmed XGBoost 3.4.1** as the shared version. A teammate independently reproduced all five trial #27 seed scores exactly on XGBoost 3.4.1 (mean dev Precision@k `0.255112`). The same trial on XGBoost 3.2.0 yielded `0.253647`; this is evidence of version sensitivity, not a reason to rerun the completed 3.4.1 study.

## XGBoost `hour_of_day` ablation (dev only; completed)

**Question:** How sensitive is the selected Static XGBoost configuration to removal of the `hour_of_day` feature? This is a **fixed-hyperparameter feature ablation**, not a new Optuna search. It does not establish the best achievable performance of a separately tuned two-feature model.

- **Full features:** `TX_AMOUNT`, `is_transfer`, `hour_of_day`.
- **Ablated features:** `TX_AMOUNT`, `is_transfer`.
- **Controlled settings:** exact six hyperparameters from Optuna trial #27 (`static_best_params.json`), XGBoost `3.4.1`, model seeds `0–4`, fixed label seed `0`, the same PaySim split, `D=28 h`, one-day chunks, and `alpha=1` with the fraud rate computed from the 0–50% prefix (`~0.001997`).
- **Lifecycle:** Static XGBoost fitted once at `t20` using matured `OBSERVED_LABEL` data, then scored on **dev only**. Suffix was not evaluated.

| Model seed | Full-feature dev Pr@k | Without `hour_of_day` dev Pr@k | Difference (without − full) |
|---|---:|---:|---:|
| 0 | 0.255125 | 0.028887 | -0.226238 |
| 1 | 0.253291 | 0.028887 | -0.224404 |
| 2 | 0.254998 | 0.028887 | -0.226111 |
| 3 | 0.255328 | 0.028887 | -0.226441 |
| 4 | 0.256818 | 0.028887 | -0.227931 |
| **Mean** | **0.255112** | **0.028887** | **-0.226225** |

Values are rounded to six decimal places for presentation; compute any formal differences from the original CSV values. Removing `hour_of_day` reduced the **mean dev Pr@k by approximately 88.7% relative to the full-feature setting**. The full-feature scores reproduce the five model-seed results from Optuna trial #27. All five no-hour runs reported the same rounded Pr@k (`0.028887`); this is not five independent confirmations, since they share the same label realization and four dev chunks.

**Interpretation and limitations:** The large decrease indicates substantial dependence on `hour_of_day` **for this fixed, dev-selected configuration on PaySim**. Removing the feature can also increase score ties and reduce ranking resolution; inspect the per-chunk `tied_at_k` and related diagnostics before making a mechanistic claim. The experiment does not prove a causal effect, generalization to real-world transaction streams, or that a separately tuned two-feature model would perform equally poorly. The four daily dev chunks are insufficient for reliable confidence intervals. Compare the direction of this sensitivity with the HAT/NB ablations, but do not pool their differing model-seed and label-seed designs as independent replicates.

**Reproduction (PowerShell, after `run_xgboost.py` supports `--params-json`):**

```powershell
foreach ($seed in 0..4) {
    foreach ($variant in @('full', 'no_hour')) {
        $dropArgs = @()
        if ($variant -eq 'no_hour') {
            $dropArgs = @('--drop-features', 'hour_of_day')
        }
        python scripts/run_xgboost.py `
          --data data/paysim.csv `
          --segment dev `
          --mode static `
          --seed $seed `
          --label-seed 0 `
          --params-json results/xgboost/optuna_v2_final/static_best_params.json `
          --out "results/xgboost/ablation/${variant}_seed${seed}.csv" `
          @dropArgs
        if ($LASTEXITCODE -ne 0) { throw "Failed: $variant seed=$seed" }
    }
}
```

For each of the ten runs, preserve `<variant>_seed<seed>.csv`, the corresponding `_chunks.csv`, `_config.json`, and `_static_training_log.json`. The summary and daily-chunk CSVs are the main numerical evidence; the config and training logs support reproducibility. The output directory can be ignored by Git, so check repository policy before explicitly adding selected artifacts.

## Reproduction commands (PowerShell)

```powershell
# Targeted tests
python -m pytest tests/test_batch.py -q

# Corrected dev baseline; all modes should match on dev
python scripts/run_xgboost.py `
  --data data/paysim.csv `
  --segment dev `
  --mode all `
  --seed 0 `
  --label-seed 0 `
  --out results/xgboost/protocol_v2_corrected/dev_baseline.csv

# Corrected Optuna study: 30 trials × 5 model seeds
# Use a NEW, EMPTY output directory; do not resume the legacy objective.
python scripts/tune_xgboost.py `
  --data data/paysim.csv `
  --mode static `
  --trials 30 `
  --seed 0 `
  --model-seeds 5 `
  --label-seed 0 `
  --sampler-seed 42 `
  --out-dir results/xgboost/optuna_v2_final
```

Primary study artifacts: `results/xgboost/optuna_v2_final/static_trials.csv`, `static_best_params.json`, `static_metadata.json`, and `static.db`. Preserve the console log when available; if it was not captured, state that explicitly rather than inventing one.

## Reproducibility and Git provenance

The original `static_metadata.json` records `git_commit = fadfe9a...`, but the corrected protocol code was executed in a **modified, uncommitted working tree**. **That hash alone does not identify the exact code that produced the study.**

1. Commit the corrected code and tests on the working branch; record the new full commit hash here or in an accompanying run manifest.
2. Preserve the original metadata as an immutable historical artifact. Add a separate provenance note associating the reviewed study with the corrected-code commit, and document any differences between that commit and the code actually executed.
3. Record Python, XGBoost, Optuna, dataset hash, exact feature list, seeds, and commands. The study DB/CSV and legacy outputs should remain available for audit.

**Corrected-code commit:** `PENDING — replace with git rev-parse HEAD after committing and verifying the diff`.

## Legacy experiments — historical only, not Protocol v2 evidence

The earlier studies used an incorrect alert-rate source (`0.002899` from the 0–20% segment), and the Batch modes retrained during dev. **Do not use their objective values to select the final configuration or compare against the corrected study.** Preserve these results solely for provenance:

| Legacy study | Best dev Pr@k | Best trial | Model seeds |
|---|---:|---:|---|
| Static | 0.191652 | 16 | 0 |
| Expanding | 0.195722 | 12 | 0 |
| Sliding | 0.195722 | 12 | 0 |
| Static, five-seed study | 0.189306 | 11 | 0–4 |

The original single-seed Static study was resumed after three trials; reseeding the sampler on resume means its trial sequence is not necessarily identical to an uninterrupted 30-trial run. Legacy DB/CSV/JSON should not be overwritten or resumed with the corrected objective.

## Inference and latency caveat

The optimized implementation uses vectorized `predict_proba(window[features])` to score multiple transactions, while returning a separate score per transaction. This is **batch inference**, not Batch Expanding/Sliding **retraining**. Model updates use only labels matured at the update cutoff.

The reported `latency_ms` is amortized batch prediction time per transaction; its p99 is **not** end-to-end online per-transaction latency and should not be compared directly to row-by-row serving latency. Report throughput and retraining/update cost separately.

## Remaining work and decisions

- [x] Agree on XGBoost **3.4.1** and independently reproduce trial #27 with all five model-seed scores matching.
- [ ] Record the original study machine's exact Python version (`python --version`) in the run provenance.
- [ ] Commit the corrected code, capture its full Git hash, and add a truthful provenance note for the original uncommitted run.
- [x] Run the fixed-parameter XGBoost dev ablation **without `hour_of_day`** across model seeds 0–4 (label seed 0); results and reproduction command documented above.
- [ ] Compare and discuss the XGBoost ablation alongside the HAT/NB feature sensitivity findings in the team report.
- [ ] Obtain advisor confirmation of Expanding as the primary Batch comparison, Sliding as sensitivity, the exact retraining boundary/window, and the primary feature set.
- [ ] Only then lock the configuration and run suffix evaluation (Static/Expanding/Sliding, five model seeds); report paired daily-chunk comparisons with appropriate small-sample cautions.
- [ ] Complete ARF/HAT comparison and broader integration tests.

Commit source code, tests, this README, and lightweight CSV/JSON audit artifacts where repository policy permits. Keep raw PaySim data, `.venv`, caches, and large SQLite databases out of ordinary Git history; retain the DB separately for audit.
