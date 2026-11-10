# Optuna v3–v4: Reproduction and Controlled Ablation Study

**Project:** Online Learning for Credit Card Fraud Detection (`fraud-stream`)  
**Dataset:** PaySim (TRANSFER/CASH_OUT)  
**Experiment date:** 10 November 2026  
**Status:** Configuration-level reproduction completed; exploratory controlled ablation completed; full Optuna search replay not performed.

## 1. Objective and scope

The original Optuna v4 experiment reported substantially lower development-set Precision@k than v3 for three Hoeffding Adaptive Tree (HAT) variants. This study asks: **(1)** can the recorded best configurations be reproduced, and **(2)** how do two changed experimental settings—delayed-label random seed and `max_share_to_split`—affect performance when the remaining model hyperparameters are fixed?

This is a **fixed-configuration replay and ablation**, not a replay of Optuna's TPE optimization trajectory. It does not establish statistically significant superiority or held-out generalization.

## 2. Experimental setup

### 2.1 Dataset and evaluation protocol

| Property | Value |
|---|---|
| Raw data SHA-256 | `16910f90577b0d981bf8ff289714510bb89bc71bff7d3f220f024e287e4eea6b` |
| Selected transactions | 2,621,525 |
| Dataset fraction | 1.0 (chronological selection) |
| Features | `TX_AMOUNT`, `is_transfer`, `hour_of_day` |
| First timestamp | 2020-01-01 01:00:00 |
| 20% boundary (`t20`) | 2020-01-06 13:00:00 |
| 50% boundary (`t0`) | 2020-01-10 15:00:00 |
| Last timestamp | 2020-01-18 19:00:00 |
| Label delay D | 1 days 04:00:00 (28 hours) |
| Primary evaluation chunk | 1 day |
| Development chunks evaluated | 4 |
| Model seed | 42 |
| River | 0.26.1 |
| Memory tracking | Disabled |

The protocol uses a 20/30/50 chronological prefix/development/suffix partition. Model scoring follows the delayed-label prequential evaluation implementation supplied with the reproduction bundle. The reported metric is **mean daily development Precision@k**, calculated using the project's tie-aware ranking implementation; Recall@k is also exported. These runs **do not evaluate the held-out suffix**.

The reproduction script uses the supplied `datasets.py`, `labels.py`, and `evaluation.py` snapshot, and explicitly sets `memory_estimate_period=len(prefix)+1` to align with the archived tuning configuration. Exact historical source-tree replay was not performed.

### 2.2 HAT variants and fixed defaults

| Variant | Split criterion | Leaf prediction |
|---|---|---|
| Info Gain | `info_gain` | `nba` |
| Gini | `gini` | `mc` |
| Hellinger | `hellinger` | `nba` |

For the ablation, all variants use `grace_period=200`, `delta=1e-7`, `tau=0.05`, and `nb_threshold=0` (where applicable). Each configuration is initialized as a fresh model. The two factors are `label_seed ∈ {42, 0}` and `max_share_to_split ∈ {0.99, 1.0}`. This is a **2×2 factorial design per variant**, yielding 12 default-configuration evaluations. A separate six-job experiment evaluates the archived v3/v4 best hyperparameters.

## 3. Relevant changes between v3 and v4

The Git diff at commit `6697a0a` (`scripts/tune_hat.py`) documents the following relevant changes:

| Setting | v3 | v4 | Potential effect |
|---|---|---|---|
| Delayed-label seed | Tied to model `--seed` (42 in archived run) | Independent `--label-seed`, default 0 | Changes when/which feedback labels become available, affecting training |
| `max_share_to_split` | Omitted from script; effective library default requires verification | Explicit `1.0` | Changes tree-splitting behavior |
| TPE seed | `args.seed` | Fixed 42 | No seed-value difference for these runs with `--seed 42`; study history still matters |
| Bootstrap seed | `args.seed` | 0 | Can change confidence intervals, not chunk-level scores |
| Runtime/diagnostics | Earlier measurement/logging | Additional timing, memory and tree diagnostics | Mainly measurement/reporting effects |

The commit **did not introduce** `protocol_delay(df)` or the initial tie-aware metric implementation. The reproduction bundle explicitly uses 0.99 for its *v3-like* configurations; that assignment is supported by matching archived scores but is not, by itself, proof of the historical River constructor default. For a strict source-level audit, inspect the River 0.26.1 signature and the exact original Git revision.

## 4. Results: archived best configurations reproduced

The six fixed-configuration evaluations reproduce the archived development Precision@k scores to the precision shown below.

| Variant | v3 archived | v3 replay | Δ v3 | v4 archived | v4 replay | Δ v4 |
| --- | --- | --- | --- | --- | --- | --- |
| Info Gain + NBA | 0.055918 | 0.055918 | 0.000000 | 0.031806 | 0.031806 | 0.000000 |
| Gini + MC | 0.070520 | 0.070520 | 0.000000 | 0.056183 | 0.056183 | 0.000000 |
| Hellinger + NBA | 0.062187 | 0.062187 | 0.000000 | 0.020995 | 0.020995 | 0.000000 |


The absolute differences are zero at six decimal places for all six configurations. The replay used the respective archived best hyperparameters, v3-like (`label_seed=42`, `max_share_to_split=0.99`) or v4-like (`label_seed=0`, `max_share_to_split=1.0`) settings. **This verifies the recorded best configurations' evaluation outcomes under the supplied snapshot, not that a new Optuna search would select the same trials.**

The archived v3 best scores exceed the corresponding v4 best scores for each variant, but the selected hyperparameters and feedback streams differ. The historical comparison therefore cannot isolate the effect of a single setting.

## 5. Controlled 2×2 ablation: default HAT hyperparameters

### 5.1 Mean development Precision@k

| Variant | Seed 42 / 0.99 | Seed 0 / 0.99 | Seed 42 / 1.0 | Seed 0 / 1.0 |
| --- | --- | --- | --- | --- |
| Info Gain + NBA | 0.055918 | 0.001111 | 0.001090 | 0.002327 |
| Gini + MC | 0.067091 | 0.011708 | 0.000791 | 0.001668 |
| Hellinger + NBA | 0.051296 | 0.081647 | 0.011844 | 0.002360 |


Each cell is a separate fixed-configuration evaluation on the same selected transactions and four development chunks. Higher Precision@k is better.

### 5.2 Interpretation and counterarguments

**Claim — Both factors can materially change outcomes.** For Info Gain, changing the label seed from 42 to 0 while holding `max_share_to_split=0.99` reduces mean Precision@k from 0.055918 to 0.001111. For Gini, changing the split parameter from 0.99 to 1.0 while holding seed 42 reduces it from 0.067091 to 0.000791.

**Counterargument — Neither factor has a universally monotonic effect.** Hellinger improves from 0.051296 to 0.081647 when the label seed changes from 42 to 0 at split setting 0.99. Info Gain slightly improves from 0.001111 to 0.002327 when split setting increases from 0.99 to 1.0 at seed 0.

**Reply — The effect is conditional on the model variant and the other factor.** In five of the six variant-by-seed contrasts, 0.99 outperforms 1.0, but the exception matters. The experiment demonstrates sensitivity and possible interaction; it does not identify a globally optimal setting.

**Further challenge — Only two label seeds and four temporal chunks were examined.** The outcomes may be sensitive to a particular delayed-label realization, and the effective sample of temporal blocks is too small for reliable inferential confidence intervals.

**Conclusion — The v3/v4 performance gap is consistent with the joint change in label-feedback realization and splitting configuration.** The fixed-parameter ablation provides more diagnostic evidence than comparing two independently optimized best trials, but it does not justify a statistical superiority claim.

### 5.3 Model-state evidence

The recorded diagnostics further illustrate that feedback randomness can change the learned tree structure. With `max_share_to_split=0.99`, Info Gain has **13 leaves** at `label_seed=42` versus **1 leaf** at `label_seed=0`. The corresponding total numbers of learned labels are **1,052,807** and **1,052,810**, respectively. Similar label counts therefore do not imply equivalent label arrival sequences or equivalent learned models. These are observations, not proof of the internal mechanism behind the difference.

## 6. Limitations and reproducibility boundaries

1. **No full Optuna replay:** the original TPE sampler trajectories, trial ordering, and study resumption were not reconstructed. The six best parameter sets were evaluated directly.
2. **Development-only evidence:** all displayed Precision@k values come from four daily dev chunks. The exported `ci_reliable` flag is `False` for these runs. No statistical significance is claimed.
3. **Limited stochastic coverage:** only delayed-label seeds 0 and 42 were tested, with HAT seed fixed at 42. Multi-seed sensitivity remains open.
4. **Not a strict historical source replay:** the reproduction uses the supplied implementation snapshot and explicit parameter values rather than checking out and executing each original Git revision.
5. **Potential model-selection bias:** archived best hyperparameters were selected on dev. Their dev performance is not an unbiased estimate of generalization; a pre-specified held-out suffix evaluation is required.
6. **Runtime comparability:** elapsed times depend on environment and measurement details. This report does not claim v3/v4 speed differences.
7. **Archived study accounting:** the prior archive review found an apparent v4 Info Gain trial-count inconsistency (31 COMPLETE rows in `trials.csv` versus 30 in the summary). It does not affect the fixed-configuration replay but should be reconciled before claiming full study-level reproduction.

## 7. How to reproduce

Use the **controlled reproduction bundle** containing `reproduce.py`, its bundled project modules, and the archived best-parameter specifications. From the extracted bundle directory in PowerShell, with the required Python environment activated and River 0.26.1 installed:

```powershell
# Optional smoke test: Gini only (four 2×2 cells)
python reproduce.py --data "C:\study material\HK261-DADN\fraud-stream\data\paysim.csv" --variant gini --mode defaults --output results_gini_defaults

# Main default-parameter ablation: all three variants (12 cells)
python reproduce.py --data "C:\study material\HK261-DADN\fraud-stream\data\paysim.csv" --variant all --mode defaults --output results_all_defaults

# Replay six archived best configurations
python reproduce.py --data "C:\study material\HK261-DADN\fraud-stream\data\paysim.csv" --variant all --mode best --output results_all_best
```

**Input verification:** the raw PaySim file must have SHA-256 `16910f90577b0d981bf8ff289714510bb89bc71bff7d3f220f024e287e4eea6b`. The script records its own metadata. Keep the data file outside Git and do not overwrite original Optuna studies.

**Outputs:** each output directory contains `results.csv`, `metadata.json`, and one `*_chunks.csv` per evaluated configuration. The supplied results archive includes all three directories. `results_gini_defaults` duplicates the Gini subset of `results_all_defaults` and is not an additional independent experiment.

For repository integration, preserve the exact module snapshot or pin a tested Git commit. Avoid copying bundled `datasets.py`, `labels.py`, and `evaluation.py` over newer project versions without reviewing differences. If the script is relocated to `scripts/`, confirm its import paths and bundled best-parameter paths before publishing the command as a repository-root invocation.

## 8. Conclusion and next steps

**Configuration-level reproduction succeeded:** the six recorded v3/v4 best configurations reproduced the archived mean dev Precision@k values. The 12-cell controlled ablation shows that both delayed-label seed and `max_share_to_split` can substantially change model outcomes and that their effects depend on the HAT variant and one another.

**What remains unproven:** full Optuna search reproducibility, statistical superiority of v3 over v4, and out-of-sample superiority of either splitting setting. The next scientifically meaningful step is to freeze candidate configurations, repeat selected contrasts across additional delayed-label seeds, and evaluate preselected models on the untouched suffix using the same protocol as the ARF and XGBoost comparisons. Do not select hyperparameters based on suffix outcomes.

## 9. Evidence and artifacts

- `optuna_v3_v4_change.md`: Git-verified historical change analysis and archived metadata comparison.
- `hat_optuna_ties_v3.zip`, `hat_optuna_v4.zip`: archived Optuna results and best-parameter specifications.
- `results_all_best/results.csv` and `results_all_best/*_chunks.csv`: six reproduced best configurations.
- `results_all_defaults/results.csv` and `results_all_defaults/*_chunks.csv`: twelve default-parameter ablation evaluations.
- `results_gini_defaults/`: initial four-cell Gini run (duplicated in all-defaults output).
- `*/metadata.json`: data hash, split boundaries, selected rows, River version and execution mode.
- Git change reference: commit `6697a0a`, `scripts/tune_hat.py`.

*Reporting note: this document reports observed, supplied experimental results. It does not claim that the raw dataset or full Optuna studies were rerun in the report-authoring environment.*
