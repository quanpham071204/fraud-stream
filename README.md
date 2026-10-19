# fraud-stream

Multidisciplinary Project, Group 8 (HCMUT): online machine learning on data streams for real-time credit card fraud detection.

Members: Phạm Anh Quân, Tôn Vĩnh.

## Layout

```
src/fraudstream/
  handbook_sim.py  transaction simulator adapted from the Fraud Detection Handbook (GPL-3.0)
  generator.py     fraud injection with controlled concept drift + delayed labels
  evaluation.py    prequential loop + metrics (PR-AUC, Precision@k, Card Precision@k, latency)
notebooks/         EDA and experiments
tests/             pytest
scripts/           setup_env.bat, push_to_github.bat, check_env.ps1
report/            LaTeX report (main copy on Overleaf, compile with XeLaTeX)
data/              generated data (not committed)
external/          external repos, e.g. fraud-detection-handbook (not committed)
```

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
from river import linear_model, preprocessing
from fraudstream.generator import generate_stream, DRIFT_PRESETS
from fraudstream.evaluation import prequential, summarize

df = generate_stream(events=DRIFT_PRESETS["fraud_adapts"])   # ~1.75M transactions, ~40 s
model = preprocessing.StandardScaler() | linear_model.LogisticRegression()
records = prequential(df, model, features=["TX_AMOUNT"])     # uses LABEL_AVAILABLE_AT
print(summarize(records, k=100, burn_in_days=7))
```

Drift presets: `none`, `fraud_adapts` (day 90), `holiday` (days 100-129), `new_attack` (day 110).

## Conventions

- Column names follow the handbook: `TRANSACTION_ID`, `TX_DATETIME`, `CUSTOMER_ID`, `TERMINAL_ID`, `TX_AMOUNT`, `TX_TIME_DAYS`, `TX_FRAUD`, plus `TX_FRAUD_SCENARIO` and `LABEL_AVAILABLE_AT`.
- Models follow the River API: `predict_proba_one(x)` and `learn_one(x, y)`.
- Work on your own branch (`vinh/...`, `quan/...`) and merge into `main` through a pull request.
- Do not commit data, `.venv` or run outputs.

## License

`handbook_sim.py` is adapted from the [Fraud Detection Handbook](https://github.com/Fraud-Detection-Handbook/fraud-detection-handbook), licensed under GPL-3.0.
