"""
feature_engineering.py
-----------------------
Creates derived features that typically improve model performance on the
Ames/Kaggle House Prices dataset, based on well-established domain
knowledge from top Kaggle solutions for this exact competition:

  - TotalSF        : total finished square footage (basement + 1st + 2nd floor)
  - HouseAge       : age of the house at time of sale reference point
  - RemodAge       : years since last remodel
  - TotalBath      : combined full + half baths (weighted)
  - TotalPorchSF   : combined porch + deck square footage
  - IsRemodeled    : binary flag, 1 if YearRemodAdd != YearBuilt
  - HasGarage      : binary flag
  - HasFireplace   : binary flag
  - HasPool        : binary flag
"""

import pandas as pd
from src import config


def engineer_features(df: pd.DataFrame, reference_year: int = 2011) -> pd.DataFrame:
    df = df.copy()

    df["TotalSF"] = (
        df.get("TotalBsmtSF", 0).fillna(0)
        + df.get("1stFlrSF", 0).fillna(0)
        + df.get("2ndFlrSF", 0).fillna(0)
    )

    df["HouseAge"] = reference_year - df["YearBuilt"]
    df["RemodAge"] = reference_year - df["YearRemodAdd"]

    df["TotalBath"] = (
        df.get("FullBath", 0).fillna(0)
        + 0.5 * df.get("HalfBath", 0).fillna(0)
    )

    df["TotalPorchSF"] = (
        df.get("WoodDeckSF", 0).fillna(0)
        + df.get("OpenPorchSF", 0).fillna(0)
    )

    df["IsRemodeled"] = (df["YearRemodAdd"] != df["YearBuilt"]).astype(int)
    df["HasGarage"] = (df.get("GarageArea", 0).fillna(0) > 0).astype(int)
    df["HasFireplace"] = (df.get("Fireplaces", 0).fillna(0) > 0).astype(int)
    df["HasPool"] = (df.get("PoolArea", 0).fillna(0) > 0).astype(int)

    # Guard against negative ages from any bad input (e.g. remodel before built)
    df["HouseAge"] = df["HouseAge"].clip(lower=0)
    df["RemodAge"] = df["RemodAge"].clip(lower=0)

    return df


def get_all_feature_lists():
    """Return the final feature lists (raw + engineered) used for modeling."""
    numeric = config.NUMERIC_FEATURES + config.ENGINEERED_NUMERIC_FEATURES + [
        "IsRemodeled", "HasGarage", "HasFireplace", "HasPool"
    ]
    ordinal = config.ORDINAL_FEATURES
    one_hot = config.ONE_HOT_FEATURES
    return numeric, ordinal, one_hot


if __name__ == "__main__":
    from src.data_loader import load_raw_data
    df = load_raw_data()
    df_fe = engineer_features(df)
    print(df_fe[["TotalSF", "HouseAge", "RemodAge", "TotalBath", "TotalPorchSF"]].describe())
