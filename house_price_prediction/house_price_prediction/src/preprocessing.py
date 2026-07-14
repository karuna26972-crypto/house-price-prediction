"""
preprocessing.py
-----------------
Builds a production-ready scikit-learn preprocessing pipeline that handles:

  - Missing value imputation
      * numeric columns -> median imputation
      * ordinal columns -> most-frequent imputation
      * one-hot columns -> constant "Missing" category (missingness itself
        can be informative, e.g. GarageType missing == no garage)
  - Feature scaling (StandardScaler) for numeric columns
  - Label/ordinal encoding for quality-style categorical columns
    (Fa < TA < Gd < Ex)
  - One-hot encoding for nominal categorical columns

Using ColumnTransformer + Pipeline (instead of manual pandas transforms)
means the exact same fitted object can be reused at inference time in the
Streamlit app with zero risk of train/inference skew.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder

from src import config
from src.feature_engineering import get_all_feature_lists


def build_preprocessor() -> ColumnTransformer:
    numeric_features, ordinal_features, one_hot_features = get_all_feature_lists()

    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    ordinal_categories = [list(config.ORDINAL_MAPPING.keys())] * len(ordinal_features)
    # ORDINAL_MAPPING keys are already in rank order: Fa, TA, Gd, Ex
    ordinal_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(categories=ordinal_categories,
                                    handle_unknown="use_encoded_value",
                                    unknown_value=-1)),
    ])

    one_hot_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("ord", ordinal_pipeline, ordinal_features),
            ("cat", one_hot_pipeline, one_hot_features),
        ],
        remainder="drop",
    )
    return preprocessor


def get_feature_names(preprocessor: ColumnTransformer) -> list:
    """Extract human-readable feature names after fitting (for feature importance plots)."""
    numeric_features, ordinal_features, one_hot_features = get_all_feature_lists()
    cat_encoder = preprocessor.named_transformers_["cat"].named_steps["encoder"]
    one_hot_names = list(cat_encoder.get_feature_names_out(one_hot_features))
    return numeric_features + ordinal_features + one_hot_names


if __name__ == "__main__":
    from src.data_loader import load_raw_data
    from src.feature_engineering import engineer_features

    df = load_raw_data()
    df = engineer_features(df)
    pre = build_preprocessor()
    X = df.drop(columns=[config.TARGET_COL, config.ID_COL], errors="ignore")
    X_transformed = pre.fit_transform(X)
    print("Transformed shape:", X_transformed.shape)
    print("Feature names (first 15):", get_feature_names(pre)[:15])
