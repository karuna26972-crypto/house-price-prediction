"""
train.py
--------
End-to-end training pipeline:
  1. Load raw data
  2. Engineer features
  3. Train/test split
  4. Fit preprocessing pipeline (impute -> scale -> encode)
  5. Train 4 models:
       - Linear Regression
       - Decision Tree Regressor
       - Random Forest Regressor
       - Gradient Boosting Regressor
  6. Evaluate each with RMSE / MAE / R2
  7. Compare performances, pick the best model by RMSE
  8. Persist the best model + fitted preprocessor + metadata to disk

Run directly:
    python -m src.train
"""

import json
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.pipeline import Pipeline

from src import config
from src.data_loader import load_raw_data
from src.feature_engineering import engineer_features
from src.preprocessing import build_preprocessor
from src.evaluate import evaluate_predictions, print_metrics


MODEL_REGISTRY = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(max_depth=8, random_state=config.RANDOM_STATE),
    "Random Forest": RandomForestRegressor(
        n_estimators=300, max_depth=12, min_samples_leaf=2,
        random_state=config.RANDOM_STATE, n_jobs=-1
    ),
    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=300, max_depth=3, learning_rate=0.05,
        random_state=config.RANDOM_STATE
    ),
}


def prepare_data():
    df = load_raw_data()
    df = engineer_features(df)

    X = df.drop(columns=[config.TARGET_COL, config.ID_COL], errors="ignore")
    y = df[config.TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE
    )
    return X_train, X_test, y_train, y_test


def train_all_models(X_train, X_test, y_train, y_test):
    """Fit the preprocessor once, then train/evaluate every model on the same
    transformed data for a fair, consistent comparison."""
    preprocessor = build_preprocessor()
    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)

    results = []
    fitted_models = {}

    for name, model in MODEL_REGISTRY.items():
        start = time.time()
        model.fit(X_train_t, y_train)
        train_time = time.time() - start

        preds = model.predict(X_test_t)
        metrics = evaluate_predictions(y_test, preds)
        metrics["Model"] = name
        metrics["TrainTime_sec"] = round(train_time, 3)
        results.append(metrics)
        fitted_models[name] = model
        print_metrics(name, metrics)

    results_df = pd.DataFrame(results)[["Model", "RMSE", "MAE", "R2", "TrainTime_sec"]]
    results_df = results_df.sort_values("RMSE").reset_index(drop=True)
    return results_df, fitted_models, preprocessor


def select_and_save_best_model(results_df, fitted_models, preprocessor):
    best_model_name = results_df.iloc[0]["Model"]
    best_model = fitted_models[best_model_name]

    import os
    os.makedirs(config.MODELS_DIR, exist_ok=True)
    os.makedirs(config.ARTIFACTS_DIR, exist_ok=True)

    joblib.dump(best_model, config.BEST_MODEL_PATH)
    joblib.dump(preprocessor, config.PREPROCESSOR_PATH)
    results_df.to_csv(config.METRICS_PATH, index=False)

    metadata = {
        "best_model_name": best_model_name,
        "metrics": results_df.iloc[0].to_dict(),
        "all_results": results_df.to_dict(orient="records"),
    }
    with open(config.MODEL_METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nBest model: {best_model_name}")
    print(f"Saved model to:        {config.BEST_MODEL_PATH}")
    print(f"Saved preprocessor to: {config.PREPROCESSOR_PATH}")
    print(f"Saved comparison to:   {config.METRICS_PATH}")
    return best_model_name, best_model


def run_training_pipeline():
    print("=" * 70)
    print("Loading data and engineering features...")
    X_train, X_test, y_train, y_test = prepare_data()
    print(f"Train shape: {X_train.shape} | Test shape: {X_test.shape}")

    print("\nTraining & evaluating models...")
    print("-" * 70)
    results_df, fitted_models, preprocessor = train_all_models(
        X_train, X_test, y_train, y_test
    )

    print("\nModel comparison (sorted by RMSE, best first):")
    print(results_df.to_string(index=False))

    best_name, best_model = select_and_save_best_model(results_df, fitted_models, preprocessor)
    print("=" * 70)
    return results_df, best_name, best_model


if __name__ == "__main__":
    run_training_pipeline()
