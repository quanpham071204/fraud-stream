# HAT multi-model-seed tuning — Protocol v2

## 1. Scope

Reworked `scripts/tune_hat.py` from single-seed Optuna tuning to two-stage tuning of three HAT variants independently. All selection uses DEV only; no suffix evaluation or cross-model comparison was performed in this task.

## 2. Implementation

- Stage 1: 30 completed Optuna trials per variant, including an enqueued variant-specific default, model seed 0. TPE sampler seed 42; no pruning.
- Stage 2: top five distinct parameter configurations plus the variant-specific default, evaluated with model seeds 0–4. Select by mean DEV Pr@k; ties with default within 1e-12 favor default.
- Fixed label seed 0 throughout; retained the previous search space and `max_share_to_split=1.0`.
- Added process-based parallel evaluation, coordinator-owned SQLite studies, saved per-trial/per-seed results, and resume metadata checks. Parallel TPE proposals may differ from sequential runs.
- Deferred River periodic memory estimation beyond the prefix (`memory_estimate_period=1299656`); this does not repair River or enforce periodic memory limits.

## 3. Run configuration

| Setting | Value |
|---|---|
| `selected_rows` | `2621525` |
| `prefix_rows` | `1299655` |
| `start` | `2020-01-01 01:00:00` |
| `t20` | `2020-01-06 13:00:00` |
| `t0` | `2020-01-10 15:00:00` |
| `end` | `2020-01-18 19:00:00` |
| `delay` | `1 days 04:00:00` |
| `chunk` | `1 days 00:00:00` |
| `n_dev_chunks` | `4` |
| `prefix_fraud_rate` | `0.0019974531702644164` |
| `alpha` | `1.0` |
| `fraction` | `1.0` |
| `features` | `['TX_AMOUNT', 'is_transfer', 'hour_of_day']` |
| `label_seed` | `0` |
| `sampler_seed` | `42` |
| `stage2_seeds` | `[0, 1, 2, 3, 4]` |
| `track_memory` | `False` |
| `dataset_sha256` | `16910f90577b0d981bf8ff289714510bb89bc71bff7d3f220f024e287e4eea6b` |
| `prefix_sha256` | `fe1fe8ff7d6da134749539bddceb9c48053af6672d42e21ba9200a6fd3aadb17` |
| `code_sha256` | `d40016db0deab4d547eb998d68942c09637131f0b0e6e78a74805a4ae5939bb1` |
| `versions` | `{'python': '3.14.0', 'river': '0.26.1', 'optuna': '5.0.0', 'pandas': '3.1.0', 'numpy': '2.5.4'}` |

The prequential loop processes the 0–50% prefix and scores the 20–50% DEV segment using mean daily tie-aware Precision@k, excluding partial chunks.

### Search space

| Parameter | Values |
|---|---|
| grace_period | 50, 100, 200, 500, 1000 |
| delta | 1e-9 to 1e-3 (log scale) |
| tau | 0.01 to 0.10 |
| nb_threshold | 0, 10, 30, 100 (NBA only; MC fixed at 0) |
| max_share_to_split | 1.0 |

Variant-specific defaults: grace_period=200, delta=1e-7, tau=0.05, nb_threshold=0.

## 4. Execution

Commands for the implemented workflow (assuming the new script is installed as `scripts/tune_hat.py`; worker count is an example, not recorded in metadata):

```powershell
python scripts/tune_hat.py --data data/paysim.csv --stage 1 --variant all --workers 2 --output results/hat_multiseed
python scripts/tune_hat.py --data data/paysim.csv --stage 2 --variant all --workers 2 --output results/hat_multiseed
```

## 5. Results

| Variant | Stage 1 complete / fail | Stage 2 rows | Default mean Pr@k | Selected trial | Selected mean Pr@k | SD (5 seeds) |
|---|---:|---:|---:|---|---:|---:|
| gini | 30 / 0 | 30 | 0.011646 | trial_025 | 0.027510 | 0.009815 |
| info_gain | 30 / 2 | 30 | 0.002379 | trial_021 | 0.014566 | 0.010792 |
| hellinger | 30 / 0 | 30 | 0.004059 | trial_003 | 0.006841 | 0.005109 |

90 completed Stage 1 trials and 90 Stage 2 configuration/seed records were produced. Info Gain trials #6 and #7 are marked FAIL; their cause is not established by the archive.

### Selected parameters

```json
{
  "gini": {
    "split_criterion": "gini",
    "leaf_prediction": "mc",
    "max_share_to_split": 1.0,
    "grace_period": 100,
    "delta": 3.1338365727321063e-07,
    "tau": 0.07551764617225368,
    "nb_threshold": 0
  },
  "info_gain": {
    "split_criterion": "info_gain",
    "leaf_prediction": "nba",
    "max_share_to_split": 1.0,
    "grace_period": 100,
    "delta": 1.3253210965336259e-09,
    "tau": 0.054538131796210594,
    "nb_threshold": 0
  },
  "hellinger": {
    "split_criterion": "hellinger",
    "leaf_prediction": "nba",
    "max_share_to_split": 1.0,
    "grace_period": 500,
    "delta": 1.2173252504194038e-06,
    "tau": 0.06331731119758383,
    "nb_threshold": 10
  }
}
```

### Selected configurations by seed

| Variant | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 |
|---|---:|---:|---:|---:|---:|
| gini | 0.036141 | 0.030520 | 0.013295 | 0.035738 | 0.021854 |
| info_gain | 0.021747 | 0.001703 | 0.024784 | 0.020488 | 0.004107 |
| hellinger | 0.013889 | 0.007213 | 0.001114 | 0.002803 | 0.009187 |

## 6. Output verification

- gini: 120 chunk rows; maximum Stage 1 vs Stage 2 seed-0 difference = 0.
- info_gain: 120 chunk rows; maximum Stage 1 vs Stage 2 seed-0 difference = 0.
- hellinger: 120 chunk rows; maximum Stage 1 vs Stage 2 seed-0 difference = 0.

All Stage 2 seed records contain four daily chunks. The selected configurations differ from the highest-scoring Stage 1 trials for all three variants. CI reliability is false because only four daily chunks are available; these are DEV selection results, not independent test results. No independent model rerun was performed for this report.

## 7. Saved artifacts

Under `results/hat_multiseed/`:

- `run_metadata.json`, `summary.csv` — run configuration and selected results.
- Per variant (`gini/`, `info_gain/`, `hellinger/`): `stage1.sqlite3`, `stage1_trials.csv`, `stage1_trial_*_chunks.csv`, `stage2_manifest.json`, `stage2_seed_scores.csv`, `stage2_chunks.csv`, `stage2_summary.csv`, `selected_params.json`, and individual Stage 2 seed CSV/JSON files.

Source: `hat_multiseed.zip` and `tune_hat_multiseed.py`.
