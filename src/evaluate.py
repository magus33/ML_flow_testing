"""
evaluate.py

Loads the latest version of the registered model straight from the MLflow
Model Registry (not from a local file) and scores it against a fresh
holdout set. This is the pattern that supports a controlled
staging -> production promotion process: you always evaluate the model
that's actually in the registry, not whatever happens to be on disk.

Run:
    python src/evaluate.py --stage None      # latest version, any stage
    python src/evaluate.py --stage Production
"""

import argparse

import mlflow
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error

from data_prep import add_features, load_synthetic_data, train_test_split_by_date
from train import FEATURE_COLUMNS, REGISTERED_MODEL_NAME, TARGET_COLUMN


def evaluate(stage: str = "None") -> None:
    model_uri = f"models:/{REGISTERED_MODEL_NAME}/{stage}"
    print(f"Loading model from registry: {model_uri}")
    model = mlflow.sklearn.load_model(model_uri)

    data = add_features(load_synthetic_data())
    _, test = train_test_split_by_date(data)
    X_test, y_test = test[FEATURE_COLUMNS], test[TARGET_COLUMN]

    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))

    print(f"Holdout MAE: {mae:.2f}")
    print(f"Holdout RMSE: {rmse:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a registered MLflow model.")
    parser.add_argument(
        "--stage",
        type=str,
        default="None",
        help="Registry stage to load: None, Staging, Production, or a version number.",
    )
    args = parser.parse_args()
    evaluate(stage=args.stage)
