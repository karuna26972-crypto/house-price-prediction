"""
config.py
---------
Central configuration: file paths and column-type definitions used across
the whole pipeline (EDA, preprocessing, training, and the Streamlit app).
Keeping this in one place means every module stays in sync.
"""

import os

# ---------------------------------------------------------------- Paths ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")

TRAIN_CSV_PATH = os.path.join(DATA_DIR, "train.csv")

BEST_MODEL_PATH = os.path.join(MODELS_DIR, "best_model.pkl")
PREPROCESSOR_PATH = os.path.join(MODELS_DIR, "preprocessor.pkl")
MODEL_METADATA_PATH = os.path.join(MODELS_DIR, "model_metadata.json")
METRICS_PATH = os.path.join(ARTIFACTS_DIR, "model_comparison.csv")

TARGET_COL = "SalePrice"
ID_COL = "Id"

# ------------------------------------------------------------- Columns ---
# Numeric columns used as model inputs (raw, before feature engineering)
NUMERIC_FEATURES = [
    "LotFrontage", "LotArea", "OverallQual", "OverallCond", "YearBuilt",
    "YearRemodAdd", "MasVnrArea", "TotalBsmtSF", "1stFlrSF", "2ndFlrSF",
    "GrLivArea", "FullBath", "HalfBath", "BedroomAbvGr", "TotRmsAbvGrd",
    "Fireplaces", "GarageCars", "GarageArea", "WoodDeckSF", "OpenPorchSF",
    "PoolArea",
]

# Categorical columns that are one-hot encoded (nominal, no inherent order)
ONE_HOT_FEATURES = [
    "MSZoning", "Neighborhood", "BldgType", "HouseStyle", "RoofStyle",
    "GarageType", "SaleCondition",
]

# Categorical columns that are label/ordinal encoded (have a natural order)
ORDINAL_FEATURES = ["ExterQual", "KitchenQual"]
ORDINAL_MAPPING = {"Fa": 0, "TA": 1, "Gd": 2, "Ex": 3}

# Columns engineered downstream (see feature_engineering.py) that also
# need scaling once created
ENGINEERED_NUMERIC_FEATURES = [
    "TotalSF", "HouseAge", "RemodAge", "TotalBath", "TotalPorchSF",
]

RANDOM_STATE = 42
TEST_SIZE = 0.2
