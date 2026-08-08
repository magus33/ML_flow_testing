# Demand Forecasting Pipeline with MLflow

A small, self-contained example of an ML pipeline with proper experiment
tracking and model versioning — the pattern I use for production
forecasting work (e.g. demand/volume forecasting for operational
capacity planning).

It's deliberately minimal so the whole thing can be read in five
minutes, but the MLflow usage — tracking, comparison, and registry-based
promotion — is the same pattern you'd use on a much larger pipeline.

## What it does

1. **`src/data_prep.py`** — loads a time-series dataset (synthetic by
   default; swap in a real CSV, see `data/README.md`) and builds simple
   calendar features. Splits chronologically (never shuffled) into
   train/test.
2. **`src/train.py`** — trains a `RandomForestRegressor`, and logs the
   full run to **MLflow**:
   - **Parameters**: model type, hyperparameters, feature set, split sizes
   - **Metrics**: MAE, RMSE on the holdout set
   - **Artifacts**: the fitted model, plus a feature-importance JSON
   - **Model Registry**: registers the model under a named model
     (`demand-forecast-rf`), creating a new version on every run
3. **`src/evaluate.py`** — loads a model **from the registry** (not from
   a local file) and scores it — the same call an evaluation/promotion
   job would make against whatever is currently tagged `Staging` or
   `Production`.

## Why track with MLflow instead of just printing metrics

- Every run is comparable side-by-side in the MLflow UI — no more
  digging through notebook output or spreadsheets to remember which
  hyperparameters produced which result.
- The registry gives a single source of truth for "what model is live
  right now," decoupled from whichever laptop or notebook trained it.
- Promoting a model (e.g. Staging → Production) becomes a deliberate,
  auditable step rather than overwriting a file on disk.

## Running it

```bash
python -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt

# Train a model — logs params, metrics, and registers the model
python src/train.py --n-estimators 200 --max-depth 6

# Try a different configuration — creates a second, comparable run
python src/train.py --n-estimators 400 --max-depth 8

# Evaluate whatever's currently in the registry
python src/evaluate.py --stage None
```

Then inspect and compare runs in the MLflow UI:

```bash
mlflow ui --port 5000
# open http://localhost:5000
```

From the UI you can compare runs side-by-side, inspect the
feature-importance artifact, and promote a model version to
`Staging`/`Production` in the Model Registry tab.

## Project structure

```
mlflow-forecasting-pipeline/
├── README.md
├── requirements.txt
├── data/
│   └── README.md          # where to source a real dataset
└── src/
    ├── data_prep.py        # loading + feature engineering
    ├── train.py             # training + MLflow tracking + registry
    └── evaluate.py           # loads model from registry, scores it
```

## Extending this

- Swap the model for anything scikit-learn-compatible, or a proper
  time-series library (e.g. Prophet, statsmodels) — the MLflow calls
  don't change.
- Add a `Dockerfile` and a CI workflow (GitHub Actions) that runs
  `train.py` and fails the build if holdout MAE regresses beyond a
  threshold — turns this into a lightweight CI/CD-for-ML example.
- Point `mlflow.set_tracking_uri()` at a remote tracking server
  (e.g. Databricks-hosted MLflow) instead of the local file store, to
  mirror an enterprise-platform setup.
