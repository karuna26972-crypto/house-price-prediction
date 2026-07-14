"""
data_loader.py
--------------
Responsible for loading the raw dataset from disk. Keeping I/O isolated
here means the rest of the pipeline never has to know or care where the
data physically lives.
"""

import os
import pandas as pd
from src import config


def load_raw_data(path: str = None) -> pd.DataFrame:
    """
    Load the raw housing dataset.

    If the file at `path` doesn't exist, a synthetic dataset mirroring the
    Kaggle schema is generated automatically so the pipeline never breaks
    for a fresh clone of this repo.
    """
    path = path or config.TRAIN_CSV_PATH

    if not os.path.exists(path):
        from src.generate_data import generate_synthetic_housing_data
        print(f"[data_loader] '{path}' not found -- generating synthetic dataset.")
        df = generate_synthetic_housing_data()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        df.to_csv(path, index=False)
        return df

    df = pd.read_csv(path)
    return df


if __name__ == "__main__":
    df = load_raw_data()
    print(df.shape)
    print(df.head())
