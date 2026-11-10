# Optuna v3 → v4: Git-verified change log

## Evidence and scope

Source: `git show 6697a0a -- scripts/tune_hat.py` (commit `6697a0a`, *update tune hat (new one)*, 2026-10-30). This establishes the changes **in this commit**, not necessarily the exact configuration of every historical v3/v4 run. Historical CSVs, metadata, trial logs, and Table 3 have not been independently checked.

## Changes confirmed by the diff

| Setting / behavior | Before `6697a0a` | After `6697a0a` | Potential effect |
|---|---|---|---|
| HAT `max_share_to_split` | Not explicitly passed in `model_params()`; effective default must be checked against installed River version | Explicitly `1.0` | Can change tree splitting, predictions and Pr@k |
| Delayed-label seed | `add_protocol_labels(..., seed=args.seed)` | `seed=args.label_seed`, CLI default `0` | Can change label arrival/noise realization |
| TPE sampler seed | `args.seed` | Fixed `42` | Can change trial sequence if `args.seed != 42` |
| Bootstrap seed | `args.seed` | `0` | Can change CI bounds; not underlying daily Pr@k |
| Delay | `protocol_delay(df)` | `protocol_delay(df)` | **No change in this commit** |
| Runtime measurement | Outer `time.perf_counter()` | `records.attrs['elapsed_s']` | Changes runtime reporting, not intended predictions |
| Memory diagnostics | No `--track-memory` flag in diff | Optional `--track-memory`; peak memory user attribute | Instrumentation and possible runtime overhead |
| Trial diagnostics | Fewer attributes | Adds elapsed, leaves, height, peak memory, slow-trial flag, runtime note and label seed | Reporting only |
| Study name | `..._ties_v3` | `..._v4` | Separate study identity |
| Default output directory | `results/hat_optuna` | `results/hat_optuna_v4` | Output location only |
| Summary fields | Existing metrics | Adds leaves, height, label seed, peak memory, slow-trial and runtime notes | Reporting only |
| CI reliability | Already uses `MIN_CI_CHUNKS` in visible pre-commit code | Same condition; bootstrap seed changed | Do not attribute initial CI reliability feature to this commit |
| Tie-aware evaluation | Pre-commit code already checks for `expected_hits_at_k` | Same check | Do not attribute original tie-aware implementation to this commit |

Other previously reported changes (`tied`, `tied_at_k`, `paired_comparison`, `holm`, fixed 48h → `protocol_delay`) may exist in **earlier commits or other files**, but are not demonstrated as new changes by this particular `tune_hat.py` diff.

## Key interpretation

**Claim:** v4 may produce different results from v3. **Counterpoint:** some changes only affect diagnostics, confidence intervals, or output files. **Response:** the label seed and explicit splitting parameter can change learned models, and the sampler seed can change tuning when the CLI seed differs from 42. **Further caveat:** the effective River default, original run flags, installed versions, and stored trials remain unverified. **Conclusion:** no causal attribution or numerical discrepancy should be claimed until controlled reruns are compared with original CSVs.

With `--seed 42`, the TPE sampler seed is 42 in both code versions, but the label seed changes from 42 to 0 (unless v4 explicitly overrides `--label-seed`).

## How to inspect history without rewriting main

```powershell
git show --stat 6697a0a
git diff 6697a0a^ 6697a0a -- scripts/tune_hat.py
git show 6697a0a^:scripts/tune_hat.py
git show 6697a0a:scripts/tune_hat.py
git log --oneline -- src/fraudstream/labels.py src/fraudstream/evaluation.py scripts/run_hat_defaults.py
```

To create a reviewable PR, keep historical commit `6697a0a` in `main` unchanged. On `vinh/optuna-scripts`, add this evidence note and the **original** CSVs/metadata (where permitted), plus any new reproducibility improvements. Cherry-picking an already-merged commit does not create a meaningful new diff against `main`.

## Reproducibility checklist (pending)

- [ ] Recover original v3/v4 CSVs, per-trial logs, and metadata without overwriting them.
- [ ] Verify actual `--seed`, `--label-seed`, sampler, trial count, dataset hash, fraction, River/Optuna versions, and effective `max_share_to_split`.
- [ ] Confirm which historical commits produced each run.
- [ ] Rerun each best trial with original configuration, compare with Table 3, and report absolute differences.
- [ ] Do not use suffix results to select hyperparameters or variants.

**Status:** Git diff reviewed; no tests or reruns performed; no original CSV values verified.
