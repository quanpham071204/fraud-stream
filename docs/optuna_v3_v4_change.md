# Optuna v3 → v4: Git-verified changes, impact analysis, and reproduction guide

## 1. Evidence, scope.

The different between the script tune hat when running v3 and v4 was show bellow. We using `git show 6697a0a -- scripts/tune_hat.py` (commit `6697a0a`, *update tune hat (new one)*, 2026-10-30) to see the different. The comparisons establish changes introduced by the commit

## 2. Changes established by the Git diff

| Setting / behavior | Before `6697a0a` | After `6697a0a` | Interpretation |
|---|---|---|---|
| HAT `max_share_to_split` | Not explicitly supplied in `model_params()`; effective River default requires verification | Explicitly `1.0` | May change tree splitting and Pr@k; **not a logging-only change** |
| Delayed-label seed | `add_protocol_labels(..., seed=args.seed)` | `seed=args.label_seed`, default `0` | May change delayed/noisy label realization, hence learning and scores |
| TPE sampler seed | `TPESampler(seed=args.seed)` | `TPESampler(seed=42)` | May change trial suggestions when CLI `--seed` differs from 42; study history also matters |
| Bootstrap seed | `block_bootstrap_ci(..., seed=args.seed)` | `seed=0` | Can change reported CI bounds, not the underlying chunk-level Pr@k |
| Delay computation | `protocol_delay(df)` | `protocol_delay(df)` | **No change in this commit** |
| Runtime | Outer `time.perf_counter()` around `prequential` | `float(records.attrs['elapsed_s'])` | Changes timing source/coverage; not intended to change predictions |
| Memory instrumentation | No CLI `--track-memory` in diff | Optional `--track-memory`, passed to `prequential` | Can increase runtime overhead; peak is `tracemalloc`-based if implemented that way upstream |
| Trial attributes | Fewer diagnostics | `label_seed`, `elapsed_s`, `n_leaves`, `height`, `peak_memory_mb`, `slow_trial`, `runtime_note` | Adds traceability and end-of-run tree diagnostics |
| Slow-trial threshold | Not present | `--slow-trial-seconds` default 3600, validated finite and positive | **Flags only; does not stop a trial** |
| Study identity | `..._ties_v3` | `..._v4` | Different study name; separate SQLite path is also used by default |
| Default output | `results/hat_optuna` | `results/hat_optuna_v4` | Avoids default-path collision, but user-supplied `--output` may still collide |
| Summary export | Previous fields | Adds `n_leaves`, `height`, `label_seed`, `peak_memory_mb`, `slow_trial`, `runtime_note` | Reporting-only fields |
| CI reliability | Already checks `MIN_CI_CHUNKS` in pre-commit code | Same condition, new bootstrap seed | Reliability safeguard was **not introduced here** |
| Tie-aware evaluation | Already checks `evaluation.expected_hits_at_k` | Same check | Tie-aware support was **not introduced here** |
| CLI example | No explicit label seed | Adds `--label-seed 0` | Documentation change |
| Console output | Prints `seed` | Prints `HAT seed` and `label seed` separately | Logging change |
| Run metadata | Previous metadata fields | Adds `label_seed`, `sampler_seed`, `bootstrap_seed`, `max_share_to_split`, `track_memory`, `slow_trial_seconds` | Better provenance; does not by itself prove resume compatibility |

**Not demonstrated as new by this diff:** initial tie-aware Pr@k (`tied`, `tied_at_k`), `paired_comparison`, `holm`, the original transition from fixed 48h to `protocol_delay`, or changes inside `labels.py`/`evaluation.py`. Locate these in their own commit histories before describing them as v3→v4 changes.

## 3. Effect on experimental outcomes

| Change | Could alter chunk-level Pr@k? | Could alter CI? | Could alter runtime? | Notes |
|---|---|---|---|---|
| `max_share_to_split` | **Yes** | Yes, indirectly | Yes | Effective pre-commit default and installed River version must be checked |
| Delayed-label seed | **Yes** | Yes, indirectly | Possibly | Changes the simulated feedback stream, even with same model seed |
| TPE sampler seed | **Yes, via selected trials** | Yes, indirectly | Possibly | For `--seed 42`, seed value itself stays 42; history still matters |
| Bootstrap seed | No | **Yes** | Minor | Affects bootstrap resampling only |
| Runtime measurement source | Not by design | No | Changes reported duration | Compare timing definitions before interpreting speedups |
| `--track-memory` | Not by design | No | **Yes** | Compare runtime only under matching instrumentation |
| Diagnostics, console, summary, output directory | Not by design | No | Negligible or I/O-related | Resume behavior can indirectly matter if studies are mixed |

### 3.1 Causal interpretation: claim → counterargument → reply → further challenge → conclusion

**Claim:** v4 results can differ from v3 because code changed. **Counterargument:** many differences are metadata or reporting only. **Reply:** the label seed and explicit splitting parameter can affect fitted models; sampler differences can affect which configurations are selected. **Further challenge:** even with the uploaded metadata and CSVs, no specific observed discrepancy can be attributed to one change without controlled reruns. **Conclusion:** perform controlled, one-factor-at-a-time comparisons and separate them from historical reproduction.

With `--seed 42`, the TPE seed is 42 in both versions; however, the delayed-label seed changes from 42 before the commit to 0 afterward, unless `--label-seed` is explicitly overridden. Do not assert that the old effective `max_share_to_split` was 0.99 without inspecting the relevant River version.

### 3.2 Statistical limitations

The tuning objective operates on the dev portion and may have very few valid chunks (earlier PaySim experiments reported approximately four). A bootstrap seed does **not** repair insufficient independent chunks. Treat unreliable CI as unavailable and avoid claiming significance from small dev differences. Repeated tuning against the same dev metric can overfit model selection to that dev period. Keep the suffix held out for final comparison and do not choose variants or hyperparameters based on suffix results.

### 3.3 Resume risk

`optuna.create_study(..., load_if_exists=True)` can resume a pre-existing study. A shared study must not mix trials from different datasets, selected fractions, feature sets, preprocessing, delay rules, chunk rules, label seeds, model seeds, search spaces, fixed HAT parameters, objectives, or dependency versions. **Writing metadata is not sufficient unless the script checks and rejects incompatible metadata on resume.** The complete resume-validation code was not visible in the supplied diff; verify it before relying on an existing `study.sqlite3`.

## 4. Reproducing historical experiments safely

### 4.1 Prerequisites and preservation

Use PowerShell from the repository root. Start with a clean working tree and preserve original results **before** rerunning. Do not rewrite `main`, cherry-pick a commit already in `main`, or overwrite historical CSVs/SQLite files. The commands below use separate Git worktrees and new result directories.

```powershell
git status --short
git fetch origin
git show --stat 6697a0a
git diff 6697a0a^ 6697a0a -- scripts/tune_hat.py
git log --oneline -- scripts/tune_hat.py src/fraudstream/labels.py src/fraudstream/evaluation.py
```

Record the exact commit hashes corresponding to the **actual** historical v3/v4 runs if available. If those are unknown, the parent/commit pair below reproduces only the code difference at `6697a0a`, not necessarily the published historical experiments.

### 4.2 Create isolated code snapshots

Run these from the original repository root (PowerShell). Paths are sibling folders; adjust if they already exist.

```powershell
git worktree add --detach ../fraud-stream-before-6697a0a '6697a0a^'
git worktree add --detach ../fraud-stream-at-6697a0a 6697a0a
```

The pre-commit snapshot may depend on older versions of `labels.py`/`evaluation.py`. The worktrees preserve each complete repository snapshot rather than copying only `tune_hat.py` into current `main`.

For each worktree, create an isolated virtual environment and install the repository dependencies according to its own README/lockfiles. If the project has no lockfile, record exact package versions. Example:

```powershell
cd ../fraud-stream-before-6697a0a
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e . optuna
python -m pip freeze > environment-before.txt
python -c "import river,optuna; print('River',river.__version__,'Optuna',optuna.__version__)"
python -c "import inspect; from river import tree; print(inspect.signature(tree.HoeffdingAdaptiveTreeClassifier))"
git rev-parse HEAD
```

Repeat for `../fraud-stream-at-6697a0a`, saving `environment-after.txt`. For **exact** reproduction, install the versions used in the original run instead of merely taking the latest packages. Inspect whether the old River default for `max_share_to_split` differs from the new explicit `1.0`.

### 4.3 Verify identical input data and protocol

The script defaults to `data/paysim.csv`. Ensure each worktree has the **same original dataset**, at the same relative path, and record its SHA-256 hash:

```powershell
Get-FileHash data/paysim.csv -Algorithm SHA256
```

Check the data loader, feature exclusions, row ordering, preprocessing, tail trimming, split boundaries, `protocol_delay`, label generation, chunking, tie handling, and objective aggregation in each snapshot. In particular, `fraction` is a time-ordered prefix selection, not a random sample, in the previously discussed workflow; changing it changes the evaluated time horizon and may leave too few chunks. Verify the implementation in the selected commit rather than assuming it.

### 4.4 Historical-style reruns (not a controlled ablation)

The following commands illustrate the **defaults** for the before/after script with matching CLI HAT seed and fraction. Use separate output directories that do not contain original results. Run in the corresponding worktree, with its environment activated:

**Before commit:**

```powershell
python scripts/tune_hat.py --trials 30 --fraction 1 --seed 42 --variant all --output results/repro_before_6697a0a
```

**At commit:**

```powershell
python scripts/tune_hat.py --trials 30 --fraction 1 --seed 42 --label-seed 0 --variant all --output results/repro_at_6697a0a
```

These commands **do not isolate a single cause**: the label seed differs and `max_share_to_split` may differ; instrumentation and timing also differ. They are not guaranteed to recreate historical results without matching dependencies, original study history, dataset, and all CLI flags. Check `--help` in each snapshot before running. `--trials` is documented as the target number of COMPLETE trials per variant, including saved trials; do not reuse a nonempty study when aiming for a fresh search.

### 4.5 Controlled comparisons to identify causes

Create **new, separately named studies** for each condition, holding dataset hash, code snapshot, dependencies, preprocessing, feature set, chunking, HAT seed, TPE seed, search space, objective, and trial budget fixed whenever possible.

| Comparison | Hold fixed | Change only | What it tests |
|---|---|---|---|
| Label-seed effect | Same post-commit code, same HAT seed, same other settings | `--label-seed 42` vs `--label-seed 0` | Effect of feedback/noise realization |
| `max_share_to_split` effect | Same code, label seed, sampler, objective | `max_share_to_split` effective old value vs `1.0` | Effect of tree split configuration |
| Bootstrap-seed effect | Identical saved chunk metrics | Bootstrap seed 42 vs 0 | CI changes only; no model rerun needed |
| Sampler-seed effect | Same objective, dataset, model seed and search budget | TPE seed | Search-path sensitivity, **not** a model-level change |
| Runtime instrumentation | Same model/config/data/environment | Memory tracking off vs on | Measurement overhead |

**Important:** `max_share_to_split` and TPE seed are hard-coded in the post-commit script, so the table is an experimental design, **not a set of immediately runnable CLI switches**. Implement them as explicit, recorded CLI options in a new experimental branch (or separate clean worktrees), and commit the experiment-only changes. Do not edit the historical snapshots and then label them exact historical reproductions. For paired model comparisons, evaluate identical candidate hyperparameters and fixed seeds; independent Optuna searches confound search-path effects with model effects.

Example label-seed contrast supported by the shown post-commit CLI (use two **empty** output folders):

```powershell
python scripts/tune_hat.py --trials 30 --fraction 1 --seed 42 --label-seed 42 --variant all --output results/ablation_label42
python scripts/tune_hat.py --trials 30 --fraction 1 --seed 42 --label-seed 0  --variant all --output results/ablation_label0
```

Both runs use the same TPE seed **at initialization**; their proposed sequences may still diverge as objective outcomes differ. This is a comparison of full tuning workflows, not a strictly paired same-parameter evaluation.

### 4.6 Verification and comparison outputs

For each run, archive the full command, Git hash, dataset SHA-256, Python/OS versions, `pip freeze`, CLI parameters, model fixed parameters, Optuna study database, study name, trial statuses, per-trial parameters and objective, best trial, `run_metadata.json` (if produced), summary CSV, chunk-level metrics (if exported), and execution logs. Confirm output filenames by inspecting the actual script; they are not all established by the supplied diff.

Compare at least:

1. Dataset and protocol invariants: selected rows, split timestamps, delay, dev chunk count, features, prefix fraud rate, label seed, HAT seed, `max_share_to_split`.
2. Search invariants: sampler seed, search space, number of COMPLETE/failed trials, pruner, objective definition, study history.
3. Results: best-trial parameters and dev Pr@k, Recall@k, tied-at-k, score uniqueness, CI reliability, elapsed time, leaves/height, and peak memory only when available and comparable.
4. Original reported results: match each historical CSV/metadata row to the correct commit and trial, then calculate **absolute differences** from Table 3. Never invent a missing metric.
5. Final evaluation: freeze candidate configurations using dev, then evaluate on held-out suffix using the project's agreed multiple HAT seeds and the same delayed-label/chunk/metric protocol as ARF and XGBoost. Do not tune on suffix.

**Interpretation rule:** if historical reruns differ, first check input hash, dependency versions, run flags, study history and stochastic seeds. Only after those match should the discrepancy be attributed to a code change. Runtime comparisons additionally require comparable hardware and instrumentation.

## 5. Reproducibility checklist

- [ ] Identify actual historical v3/v4 Git hashes (not just the commit boundary).
- [ ] Preserve original CSVs, study SQLite files, metadata, logs and Table 3.
- [ ] Record dataset hash, ordered rows, preprocessing, feature list and split/chunk details.
- [ ] Record Python, River, Optuna and other dependency versions.
- [ ] Verify effective old River `max_share_to_split` default.
- [ ] Record HAT seed, label seed, sampler seed, bootstrap seed, alpha and search space.
- [ ] Ensure each fresh run uses an empty output/study directory.
- [ ] Inspect resume compatibility checks before using `load_if_exists=True`.
- [ ] Verify objective and tie-aware metric implementation in each snapshot.
- [ ] Compare trial counts/statuses, best params and per-chunk metrics.
- [ ] Report missing/unreliable CI explicitly; do not infer significance from few dev chunks.
- [ ] Keep suffix held out until model/parameter selection is frozen.
- [ ] State whether each result is a historical reproduction, controlled ablation, or new evaluation.

## 6. Suggested repository workflow

Keep historical commit `6697a0a` unchanged. On a review branch such as `vinh/optuna-scripts`, commit this documentation, any permissible original results/metadata, and separately reviewed reproducibility improvements. A cherry-pick of a commit already merged into `main` is not a useful new PR diff. Keep large datasets and transient SQLite/temporary outputs out of Git unless the team explicitly agrees to version them.

## 7. Verification status

**Verified from supplied Git diff:** the script-level changes in §2 and the directly visible CLI/study behavior. **Not verified:** original v3/v4 run settings, effective old River defaults, complete evaluation and label implementations, resume-validation logic, actual results/CSV values, Table 3, and reproducibility of historical scores. **No code execution or reruns performed for this document.**


## 8. Historical v3 vs v4: evidence from the uploaded result archives (2026-11-10)

**Sources inspected:** `hat_optuna_ties_v3.zip` and `hat_optuna_v4.zip` (each includes `run_metadata.json`, `summary.csv`, per-variant `best_params.json`, trial CSVs, per-trial chunk CSVs, and SQLite studies). Values below are **dev-only**, not suffix test performance. No models were retrained as part of this review.

### 8.1 Actual recorded results

| Variant | v3 best dev Pr@k | v4 best dev Pr@k | v4 − v3 (absolute) | v3 default | v4 default | v3 best trial | v4 best trial |
|---|---:|---:|---:|---:|---:|---:|---:|
| info_gain | 0.055918 | 0.031806 | -0.024112 | 0.055918 | 0.002327 | 0 | 27 |
| gini | 0.070520 | 0.056183 | -0.014337 | 0.067091 | 0.001668 | 29 | 9 |
| hellinger | 0.062187 | 0.020995 | -0.041192 | 0.051296 | 0.002360 | 7 | 27 |

**Observed:** all three v4 best dev Pr@k values are lower than their v3 counterparts. More strikingly, the v4 *default* Pr@k collapses from roughly 0.051–0.067 to 0.0017–0.0024. This is a recorded association, **not proof** that `max_share_to_split=1.0` alone caused the drop: both label-seed realization and the explicit split parameter changed. The v4 best-vs-default improvement therefore must not be read as evidence that v4 tuning is generally better than v3 tuning.

### 8.2 Matched and unmatched conditions

| Metadata field | v3 | v4 | Assessment |
|---|---|---|---|
| Selected rows | 2621525 | 2621525 | Match |
| Prefix rows | 1299655 | 1299655 | Match |
| Delay | `1 days 04:00:00` | `1 days 04:00:00` | Match |
| Chunk size | `1 days 00:00:00` | `1 days 00:00:00` | Match |
| Dev chunks | 4 | 4 | Match |
| Prefix fraud rate | 0.0019974531702644164 | 0.0019974531702644164 | Match |
| HAT seed | 42 | 42 | Match |
| Fraction | 1.0 | 1.0 | Match |
| Alpha | 1.0 | 1.0 | Match |
| Features | `['TX_AMOUNT', 'is_transfer', 'hour_of_day']` | `['TX_AMOUNT', 'is_transfer', 'hour_of_day']` | Match |
| Prefix SHA-256 | `0d6d42187a990c383ac01388ded3ec9772d2bed80523b005b432f499815ff7b5` | `fe1fe8ff7d6da134749539bddceb9c48053af6672d42e21ba9200a6fd3aadb17` | Different |
| Script SHA-256 | `2b45207f26a32a77a2edf9d9c114224a085a5d535a8979cf8d3e2b8a6b0d81c8` | `72741a505d1a6d5cb4525071d4df1cc6acdfdfdfc7f39e86ebbd3c88ab08b394` | Different |

Both archives report Python 3.14.0, River 0.26.1, Optuna 5.0.0, pandas 3.1.0 and NumPy 2.5.4; the same search space, default tuning hyperparameters, tie policy, and objective. The v3 label seed was not recorded separately, but the pre-commit script used `args.seed` for labels, and recorded `seed=42`; this supports an **inferred** v3 label seed of 42. The v4 metadata explicitly records `label_seed=0`, `sampler_seed=42`, `bootstrap_seed=0`, and `max_share_to_split=1.0`.

**Important:** `prefix_sha256` differs. Since the selected row counts, timestamps, feature list, and other visible dataset metadata match, this hash difference is consistent with changed protocol labels; it does **not** independently establish that the underlying raw transactions are identical. Check raw-file hashes and the hash construction in `tune_hat.py`. `code_sha256` also differs as expected.

### 8.3 Statistical and interpretation cautions

- v3 has 30 completed trials per variant; v4 has 30 for Gini and Hellinger but **31 completed Info Gain trials** in `trials.csv` (numbers 0–30), despite `summary.csv` reporting 30. This inconsistency needs investigation; each best result is based on only **4 dev chunks**. All six best rows report `ci_reliable=False`, with no valid CI bounds.
- The comparison is **not paired at the model/trial level**: different trial numbers and often different best hyperparameters were selected. Do not use the six best scores to estimate a treatment effect of one parameter.
- The dev ranking changes: v3 Gini (0.070520) > Hellinger (0.062187) > Info Gain (0.055918); v4 Gini (0.056183) > Info Gain (0.031806) > Hellinger (0.020995). These are descriptive rankings, not statistically supported superiority claims.
- Runtime values for the selected best trials are not paired benchmarks. The selected models differ, and the measurement location changed. Avoid interpreting them as speedups or slowdowns caused by the commit.

### 8.4 Exact historical configuration to reconstruct

For both archived runs: PaySim, 2,621,525 selected rows, 1,299,655 prefix rows, `fraction=1`, `alpha=1`, HAT seed 42, 28-hour delay, one-day chunks, four dev chunks, and features `TX_AMOUNT`, `is_transfer`, `hour_of_day`.

```powershell
# Run in isolated worktrees with the exact historical dataset and dependencies.
# Use a NEW output path; never reuse the archived SQLite/CSV directories.
# Historical-style v3 (parent of commit 6697a0a):
python scripts/tune_hat.py --trials 30 --fraction 1 --seed 42 --variant all --alpha 1 --output results/repro_v3_20261110

# Historical-style v4 (commit 6697a0a):
python scripts/tune_hat.py --trials 30 --fraction 1 --seed 42 --label-seed 0 --variant all --alpha 1 --output results/repro_v4_20261110
```

**These commands are conditional on the actual script supporting the shown flags, the same input file being present, and each worktree containing the appropriate source snapshot.** A clean rerun is necessary because the archived studies may have been resumed. Compare `run_metadata.json` hashes, trial counts, default trials, best-trial parameters, and per-chunk Pr@k; allow for differences in elapsed time.

### 8.5 Controlled causal checks (requires a small script modification)

The v4 code hardcodes `max_share_to_split=1.0`, so simply adding a CLI flag **will not** test the effect of that parameter unless `model_params()` is updated to read the flag. On an experimental branch, expose `--max-share-to-split` (and record it in metadata) or modify the fixed value in separate code snapshots. Run a 2 × 2 design, keeping all other parameters, raw data, model seed and **fixed default HAT hyperparameters** identical:

| Cell | Label seed | `max_share_to_split` | Purpose |
|---|---:|---:|---|
| A | 42 | verified River v3 effective default | v3-like baseline |
| B | 0 | verified River v3 effective default | isolate label-seed effect |
| C | 42 | 1.0 | isolate splitting effect |
| D | 0 | 1.0 | v4-like setting |

First run the **default trial** for each cell, using the same dev chunks. Then, if needed, repeat tuning with a new empty study per cell and sampler seed 42. Verify the installed River default with `inspect.signature(tree.HoeffdingAdaptiveTreeClassifier)`; do not assume it without checking. Comparing B−A and D−C probes label-seed effects; C−A and D−B probe the split-setting effects. Interactions are possible. For scientific reporting, repeat over multiple label/model seeds and evaluate preselected candidates on untouched suffix data.

### 8.6 Evidence status and next action

**Confirmed from archives:** summary metrics, model parameters, recorded seeds, 30 completed trials per v3 variant and v4 Gini/Hellinger, 31 v4 Info Gain trials in its CSV (summary says 30), four dev chunks, CI unreliability, matching reported dependency versions, and differing prefix/script hashes. **Not confirmed:** raw PaySim file identity, exact Git commits used to produce both archives, runtime reproducibility, source-code behavior beyond the provided diff, or any causal attribution for the performance drop.

**Recommended next step:** reproduce the two recorded default trials first, then run the four controlled cells above. This is far cheaper and more informative than immediately launching another 90-trial tuning campaign.
