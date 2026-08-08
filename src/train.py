"""
train.py

Trains a forecasting model and logs the full experiment to MLflow:
  - parameters (model type, hyperparameters, feature set)
  - metrics (MAE, RMSE on a chronological holdout)
  - the fitted model artifact
  - registration of the model into the MLflow Model Registry

Run:
    python src/train.py --n-estimators 200 --max-depth 6

Then inspect results with:
    mlflow ui --port 5000
"""

import argparse

import mlflow
import mlflow.sklearn
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

from data_prep import add_features, load_synthetic_data, train_test_split_by_date

EXPERIMENT_NAME = "demand-forecasting"
REGISTERED_MODEL_NAME = "demand-forecast-rf"
FEATURE_COLUMNS = ["day_of_week", "day_of_year", "week_of_year", "days_since_start"]
TARGET_COLUMN = "count"


def run_training(n_estimators: int, max_depth: int, test_size_days: int = 60) -> None:
    mlflow.set_experiment(EXPERIMENT_NAME)

    data = add_features(load_synthetic_data())
    train, test = train_test_split_by_date(data, test_size_days=test_size_days)

    X_train, y_train = train[FEATURE_COLUMNS], train[TARGET_COLUMN]
    X_test, y_test = test[FEATURE_COLUMNS], test[TARGET_COLUMN]

    with mlflow.start_run(run_name=f"rf_n{n_estimators}_d{max_depth}") as run:
        # --- log parameters up front, so every run is traceable even if it fails later ---
        mlflow.log_params(
            {
                "model_type": "RandomForestRegressor",
                "n_estimators": n_estimators,
                "max_depth": max_depth,
                "test_size_days": test_size_days,
                "feature_columns": ",".join(FEATURE_COLUMNS),
                "n_train_rows": len(train),
                "n_test_rows": len(test),
            }
        )

        model = RandomForestRegressor(
            n_estimators=n_estimators, max_depth=max_depth, random_state=42
        )
        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        # --- log metrics ---
        mae = mean_absolute_error(y_test, predictions)
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        mlflow.log_metrics({"mae": mae, "rmse": rmse})

        # --- log feature importance as an artifact for reproducibility ---
        importances = dict(zip(FEATURE_COLUMNS, model.feature_importances_.round(4)))
        mlflow.log_dict(importances, "feature_importance.json")

        # --- log and register the model ---
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            registered_model_name=REGISTERED_MODEL_NAME,
        )

        print(f"Run ID: {run.info.run_id}")
        print(f"MAE: {mae:.2f}  RMSE: {rmse:.2f}")
        print(f"Model registered as '{REGISTERED_MODEL_NAME}'")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and track a demand forecasting model.")
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--test-size-days", type=int, default=60)
    args = parser.parse_args()

    run_training(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        test_size_days=args.test_size_days,
    )
