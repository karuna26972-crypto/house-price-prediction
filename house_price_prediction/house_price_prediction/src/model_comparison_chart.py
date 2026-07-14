"""
model_comparison_chart.py
--------------------------
Generates bar charts comparing RMSE / MAE / R2 across all trained models.
Used by both the CLI pipeline (saved to artifacts/) and the Streamlit app
(rendered live).
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src import config


def plot_model_comparison(results_df: pd.DataFrame, save=True):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    metrics = ["RMSE", "MAE", "R2"]
    colors = ["#C44E52", "#DD8452", "#55A868"]

    for ax, metric, color in zip(axes, metrics, colors):
        ordered = results_df.sort_values(metric, ascending=(metric != "R2"))
        ax.barh(ordered["Model"], ordered[metric], color=color)
        ax.set_title(metric)
        ax.invert_yaxis()
        for i, v in enumerate(ordered[metric]):
            ax.text(v, i, f" {v:,.2f}" if metric != "R2" else f" {v:.3f}",
                    va="center", fontsize=9)

    fig.suptitle("Model Performance Comparison", fontsize=13)
    fig.tight_layout()
    if save:
        os.makedirs(config.ARTIFACTS_DIR, exist_ok=True)
        fig.savefig(os.path.join(config.ARTIFACTS_DIR, "model_comparison_chart.png"), dpi=110)
    return fig


if __name__ == "__main__":
    df = pd.read_csv(config.METRICS_PATH)
    plot_model_comparison(df)
    print(f"Saved chart to {os.path.join(config.ARTIFACTS_DIR, 'model_comparison_chart.png')}")
