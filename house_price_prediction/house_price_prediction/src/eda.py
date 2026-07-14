"""
eda.py
------
Full exploratory data analysis:
  - dataset overview (shape, dtypes, missing values)
  - target variable distribution (raw + log-transformed)
  - numeric feature distributions
  - categorical feature counts
  - correlation heatmap
  - scatter plots of top correlated features vs target

All figures are saved to `artifacts/eda/` as PNG files so they can be
viewed outside a notebook, and also returned as matplotlib Figure objects
so the Streamlit app can render them live.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src import config

sns.set_style("whitegrid")
EDA_DIR = os.path.join(config.ARTIFACTS_DIR, "eda")


def _ensure_dir():
    os.makedirs(EDA_DIR, exist_ok=True)


def dataset_overview(df: pd.DataFrame) -> dict:
    """Return a dict summary: shape, dtypes, missing counts/percentages, duplicates."""
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    overview = {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_counts": missing[missing > 0].to_dict(),
        "missing_pct": missing_pct[missing_pct > 0].to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_summary": df.describe().T,
    }
    return overview


def plot_target_distribution(df: pd.DataFrame, target: str = config.TARGET_COL, save=True):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    sns.histplot(df[target], kde=True, ax=axes[0], color="#4C72B0")
    axes[0].set_title(f"{target} Distribution (raw)")
    sns.histplot(np.log1p(df[target]), kde=True, ax=axes[1], color="#DD8452")
    axes[1].set_title(f"log1p({target}) Distribution")
    fig.tight_layout()
    if save:
        _ensure_dir()
        fig.savefig(os.path.join(EDA_DIR, "target_distribution.png"), dpi=110)
    return fig


def plot_numeric_distributions(df: pd.DataFrame, columns=None, save=True):
    columns = columns or config.NUMERIC_FEATURES
    columns = [c for c in columns if c in df.columns]
    n_cols = 4
    n_rows = int(np.ceil(len(columns) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3.6, n_rows * 3.0))
    axes = axes.flatten()
    for i, col in enumerate(columns):
        sns.histplot(df[col].dropna(), kde=True, ax=axes[i], color="#55A868")
        axes[i].set_title(col, fontsize=10)
        axes[i].set_xlabel("")
    for j in range(len(columns), len(axes)):
        fig.delaxes(axes[j])
    fig.tight_layout()
    if save:
        _ensure_dir()
        fig.savefig(os.path.join(EDA_DIR, "numeric_distributions.png"), dpi=110)
    return fig


def plot_categorical_counts(df: pd.DataFrame, columns=None, save=True):
    columns = columns or config.ONE_HOT_FEATURES
    columns = [c for c in columns if c in df.columns]
    n_cols = 2
    n_rows = int(np.ceil(len(columns) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 6.5, n_rows * 3.5))
    axes = axes.flatten()
    for i, col in enumerate(columns):
        order = df[col].value_counts().index
        sns.countplot(y=df[col], order=order, hue=df[col], legend=False, ax=axes[i], palette="viridis")
        axes[i].set_title(f"{col} counts", fontsize=10)
    for j in range(len(columns), len(axes)):
        fig.delaxes(axes[j])
    fig.tight_layout()
    if save:
        _ensure_dir()
        fig.savefig(os.path.join(EDA_DIR, "categorical_counts.png"), dpi=110)
    return fig


def plot_correlation_heatmap(df: pd.DataFrame, target: str = config.TARGET_COL, save=True):
    numeric_df = df.select_dtypes(include=[np.number]).drop(columns=[config.ID_COL], errors="ignore")
    corr = numeric_df.corr()
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr, cmap="coolwarm", center=0, annot=False, linewidths=0.4, ax=ax)
    ax.set_title("Correlation Heatmap (numeric features)")
    fig.tight_layout()
    if save:
        _ensure_dir()
        fig.savefig(os.path.join(EDA_DIR, "correlation_heatmap.png"), dpi=110)
    return fig, corr


def top_correlated_features(df: pd.DataFrame, target: str = config.TARGET_COL, n: int = 10):
    numeric_df = df.select_dtypes(include=[np.number]).drop(columns=[config.ID_COL], errors="ignore")
    corr = numeric_df.corr()[target].drop(target).sort_values(key=abs, ascending=False)
    return corr.head(n)


def plot_top_feature_scatter(df: pd.DataFrame, target: str = config.TARGET_COL, n: int = 6, save=True):
    top_feats = top_correlated_features(df, target, n).index.tolist()
    n_cols = 3
    n_rows = int(np.ceil(len(top_feats) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 4.2, n_rows * 3.6))
    axes = axes.flatten()
    for i, feat in enumerate(top_feats):
        sns.scatterplot(x=df[feat], y=df[target], ax=axes[i], alpha=0.5, color="#4C72B0")
        axes[i].set_title(f"{feat} vs {target}", fontsize=10)
    for j in range(len(top_feats), len(axes)):
        fig.delaxes(axes[j])
    fig.tight_layout()
    if save:
        _ensure_dir()
        fig.savefig(os.path.join(EDA_DIR, "top_feature_scatter.png"), dpi=110)
    return fig


def run_full_eda(df: pd.DataFrame = None, verbose: bool = True):
    """Run the complete EDA suite and save all plots to artifacts/eda/."""
    from src.data_loader import load_raw_data
    df = df if df is not None else load_raw_data()

    overview = dataset_overview(df)
    if verbose:
        print("Shape:", overview["shape"])
        print("\nMissing values (%):")
        for k, v in overview["missing_pct"].items():
            print(f"  {k}: {v}%")
        print("\nDuplicate rows:", overview["duplicate_rows"])

    plot_target_distribution(df)
    plot_numeric_distributions(df)
    plot_categorical_counts(df)
    fig, corr = plot_correlation_heatmap(df)
    plot_top_feature_scatter(df)

    if verbose:
        print("\nTop correlated features with target:")
        print(top_correlated_features(df))
        print(f"\nAll EDA plots saved to: {EDA_DIR}")

    return overview, corr


if __name__ == "__main__":
    run_full_eda()
