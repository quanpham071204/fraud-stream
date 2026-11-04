# fraud-stream

Multidisciplinary Project, Group 8 (HCMUT): online machine learning on data streams for credit card fraud detection.

Members: Phạm Anh Quân, Tôn Vĩnh.

## Scope

The project is one branch of a larger study comparing Online ML, Batch ML and Static ML under a fair evaluation (Experimental Protocol v2). This group studies **Hoeffding Adaptive Trees (HAT) under class imbalance and delayed labels**:

- compare the HAT variants of the protocol (info gain + NBA, Gini + MC, Hellinger + NBA);
- test a per-class drift detector that monitors errors on fraud separately from genuine transactions;
- compare the best HAT with ARF and Static/Batch XGBoost on Pr@k per chunk.

All experiments follow the protocol: PaySim as the main stream, ULB as a pipeline check, 20/30/50 split by row count, log-normal fraud label delay with 5% unreported frauds, Optuna tuning on the prefix, at least 5 seeds.

## Layout

```
src/fraudstream/
  labels.py        protocol v2 label delay, label noise, 20/30/50 splits, matured segment
  datasets.py      ULB and PaySim loaders + per-dataset settings (D, chunk, retraining)
  evaluation.py    prequential loop + protocol metrics (Pr@k, Recall@k, AUC-PR windows, CI, cost)
  generator.py     synthetic stream with controlled drift (supplementary scenario)
  handbook_sim.py  transaction simulator adapted from the Fraud Detection Handbook (GPL-3.0)
notebooks/         experiments
tests/             pytest
scripts/           setup_env.bat, push_to_github.bat, check_env.ps1
report/            LaTeX report (main copy on Overleaf, compile with XeLaTeX)
data/              datasets, downloaded by hand (not committed)
external/          external repos, e.g. fraud-detection-handbook (not committed)
```

## Data

Download into `data/` (not committed):

- ULB: [creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), save as `data/creditcard.csv`
- PaySim: [paysim1](https://www.kaggle.com/datasets/ealaxi/paysim1), save as `data/paysim.csv`

## Setup (Windows)

Double-click `scripts\setup_env.bat`, or:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
pytest
```

## Quick start

```python
from river import tree
from fraudstream.datasets import CONFIGS, load_paysim
from fraudstream.labels import add_protocol_labels, protocol_delay, protocol_splits, segment
from fraudstream.evaluation import prequential, summarize

cfg = CONFIGS["paysim"]
df, features = load_paysim("data/paysim.csv")
delay = protocol_delay(df)                          # D = 0.12 x prefix, ~28 h after trimming
df = add_protocol_labels(df, delay)                 # LABEL_AVAILABLE_AT, OBSERVED_LABEL
splits = protocol_splits(df)
prefix_rate = segment(df, splits, "prefix").TX_FRAUD.mean()

model = tree.HoeffdingAdaptiveTreeClassifier(split_criterion="hellinger", leaf_prediction="nba")
records = prequential(df, model, features)
print(summarize(segment(records, splits, "suffix"), cfg.chunk, prefix_rate))
```

`summarize` reports Pr@k and Recall@k per chunk (k = alpha x prefix fraud rate x chunk size), AUC-PR per window with at least 30 frauds, block-bootstrap confidence intervals, threshold-based precision/recall/F1, latency p50/p95/p99, update time, throughput, and how many labels (true, fraud, noisy) the model learned from.

### Chunk length: primary 1 day, sensitivity 6 hours (PaySim)

H1 is decided on 1-day chunks (`cfg.chunk`). 6-hour chunks (`cfg.sensitivity_chunks`, about 33 in the suffix) are a sensitivity analysis only; the two need not agree, and with too few informative chunks the result is reported as inconclusive. The same prequential records are scored again with the shorter chunk:

```python
six = cfg.sensitivity_chunks[0]
print(summarize(segment(records, splits, "suffix"), six, prefix_rate))   # adds lift@k, n_informative
# compare_at_chunk(online_suffix, batch_suffix, six, prefix_rate, margin, metric="lift")
```

PaySim has almost no genuine transactions between 03:00 and 09:00 while fraud continues, so that 6-hour chunk holds ~70 transactions, nearly all fraud, and k = 1: Pr@k is 1 for any model. Such chunks are flagged `informative = False` (k < 10 or fraud rate > 50%) and left out; lift = Pr@k / chunk fraud rate (1 = random) is reported next to Pr@k, and the bootstrap resamples whole days (a day can keep 2-4 chunks after the filter). `protocol_margin` derives delta on dev with protocol Eq. 1 for any chunk length and metric. `scripts/compare_hat_paysim.py` writes both chunk lengths and a per-chunk CSV; `scripts/sensitivity_report.py` turns that into paired comparison tables.

The synthetic generator (`generate_stream`, drift presets `none`, `fraud_adapts`, `holiday`, `new_attack`) stays available as a supplementary scenario; see `notebooks/01_end_to_end_demo.ipynb`.

## Conventions

- Column names follow the handbook: `TRANSACTION_ID`, `TX_DATETIME`, `CUSTOMER_ID`, `TERMINAL_ID`, `TX_AMOUNT`, `TX_TIME_DAYS`, `TX_FRAUD`, plus `LABEL_AVAILABLE_AT` and `OBSERVED_LABEL` (the label the model learns from; unreported frauds are 0).
- Models follow the River API: `predict_proba_one(x)` and `learn_one(x, y)`.
- Work on your own branch (`vinh/...`, `quan/...`) and merge into `main` through a pull request.
- Do not commit data, `.venv` or run outputs.

## License

`handbook_sim.py` is adapted from the [Fraud Detection Handbook](https://github.com/Fraud-Detection-Handbook/fraud-detection-handbook), licensed under GPL-3.0.
