"""
evaluate.py
-----------
Standard regression evaluation metrics used to compare models:
  - RMSE  (Root Mean Squared Error)
  - MAE   (Mean Absolute Error)
  - R2    (Coefficient of Determination)
"""

import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


def evaluate_predictions(y_true, y_pred) -> dict:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return {"RMSE": rmse, "MAE": mae, "R2": r2}


def print_metrics(name: str, metrics: dict):
    print(f"{name:25s} | RMSE: {metrics['RMSE']:>10,.2f} | "
          f"MAE: {metrics['MAE']:>10,.2f} | R2: {metrics['R2']:.4f}")
