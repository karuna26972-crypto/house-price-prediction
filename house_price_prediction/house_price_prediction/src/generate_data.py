"""
generate_data.py
----------------
Generates a synthetic housing dataset that mirrors the structure, column
names, and statistical relationships of the real Kaggle "House Prices -
Advanced Regression Techniques" (Ames Housing) dataset.

WHY THIS EXISTS
================
This environment has no internet access, so the real Kaggle CSV can't be
downloaded automatically. This script produces a stand-in dataset with the
SAME column names and realistic value ranges/correlations, so the entire
pipeline (EDA -> preprocessing -> feature engineering -> training ->
Streamlit app) is fully runnable out of the box.

TO USE THE REAL DATASET INSTEAD
================================
1. Download `train.csv` from:
   https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data
2. Place it at: data/train.csv  (overwriting the synthetic one)
3. Re-run the pipeline (src/train.py). No code changes needed, since
   column names match the real competition schema.
"""

import numpy as np
import pandas as pd
import os

RANDOM_SEED = 42


def generate_synthetic_housing_data(n_samples: int = 1460) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_SEED)

    ids = np.arange(1, n_samples + 1)

    ms_zoning = rng.choice(
        ["RL", "RM", "FV", "RH", "C (all)"], size=n_samples, p=[0.65, 0.18, 0.09, 0.05, 0.03]
    )
    neighborhood = rng.choice(
        ["NAmes", "CollgCr", "OldTown", "Edwards", "Somerset", "NridgHt",
         "Gilbert", "Sawyer", "NWAmes", "SawyerW", "Mitchel", "BrkSide",
         "Crawfor", "IDOTRR", "Timber", "NoRidge", "StoneBr"],
        size=n_samples,
    )
    bldg_type = rng.choice(["1Fam", "2fmCon", "Duplex", "TwnhsE", "Twnhs"],
                            size=n_samples, p=[0.82, 0.04, 0.04, 0.07, 0.03])
    house_style = rng.choice(
        ["1Story", "2Story", "1.5Fin", "SLvl", "SFoyer"], size=n_samples,
        p=[0.5, 0.3, 0.1, 0.06, 0.04]
    )
    roof_style = rng.choice(["Gable", "Hip", "Flat", "Gambrel"], size=n_samples,
                             p=[0.78, 0.19, 0.02, 0.01])
    exter_qual = rng.choice(["Ex", "Gd", "TA", "Fa"], size=n_samples,
                             p=[0.05, 0.33, 0.58, 0.04])
    kitchen_qual = rng.choice(["Ex", "Gd", "TA", "Fa"], size=n_samples,
                               p=[0.07, 0.40, 0.48, 0.05])
    garage_type = rng.choice(["Attchd", "Detchd", "BuiltIn", "None", "Basment"],
                              size=n_samples, p=[0.60, 0.25, 0.06, 0.06, 0.03])
    sale_condition = rng.choice(["Normal", "Abnorml", "Partial", "Family"],
                                 size=n_samples, p=[0.82, 0.07, 0.08, 0.03])

    overall_qual = rng.integers(1, 11, size=n_samples)
    overall_cond = rng.integers(1, 10, size=n_samples)
    year_built = rng.integers(1900, 2011, size=n_samples)
    year_remod = np.array([
        yb + rng.integers(0, 2011 - yb) if (2011 - yb) > 0 else yb
        for yb in year_built
    ])
    lot_area = np.clip(rng.normal(10500, 5000, size=n_samples), 1500, 60000).astype(int)
    total_bsmt_sf = np.clip(rng.normal(1050, 400, size=n_samples), 0, 3000).astype(int)
    first_flr_sf = np.clip(rng.normal(1150, 380, size=n_samples), 400, 3000).astype(int)
    second_flr_sf = np.where(
        house_style == "2Story",
        np.clip(rng.normal(700, 350, size=n_samples), 0, 2000),
        np.where(rng.random(n_samples) < 0.2, rng.normal(200, 150, n_samples), 0)
    ).clip(min=0).astype(int)
    gr_liv_area = first_flr_sf + second_flr_sf + rng.integers(0, 100, size=n_samples)
    full_bath = rng.integers(1, 4, size=n_samples)
    half_bath = rng.integers(0, 3, size=n_samples)
    bedroom_abv_gr = rng.integers(1, 6, size=n_samples)
    tot_rms_abv_grd = np.clip(
        bedroom_abv_gr + full_bath + rng.integers(1, 4, size=n_samples), 3, 14
    )
    garage_cars = np.clip(rng.integers(0, 4, size=n_samples), 0, 4)
    garage_area = (garage_cars * rng.normal(280, 40, size=n_samples)).clip(min=0).astype(int)
    wood_deck_sf = np.where(rng.random(n_samples) < 0.55,
                             np.clip(rng.normal(120, 90, n_samples), 0, 700), 0).astype(int)
    open_porch_sf = np.where(rng.random(n_samples) < 0.6,
                              np.clip(rng.normal(50, 45, n_samples), 0, 400), 0).astype(int)
    pool_area = np.where(rng.random(n_samples) < 0.02,
                          rng.integers(300, 800, n_samples), 0)
    mas_vnr_area = np.where(rng.random(n_samples) < 0.6,
                             np.clip(rng.normal(120, 100, n_samples), 0, 1000), 0).astype(int)
    fireplaces = rng.integers(0, 3, size=n_samples)
    lot_frontage = np.clip(rng.normal(70, 22, size=n_samples), 21, 200)

    # --- Build SalePrice from a realistic underlying formula + noise ---
    neighborhood_premium = pd.Series(neighborhood).map({
        "NoRidge": 45000, "NridgHt": 42000, "StoneBr": 40000, "Somerset": 15000,
        "Timber": 18000, "CollgCr": 10000, "Gilbert": 5000, "NWAmes": 4000,
        "SawyerW": 2000, "Crawfor": 8000, "Sawyer": -8000, "NAmes": -5000,
        "Mitchel": -3000, "Edwards": -12000, "BrkSide": -15000,
        "OldTown": -18000, "IDOTRR": -22000,
    }).values

    qual_score = pd.Series(exter_qual).map({"Ex": 20000, "Gd": 8000, "TA": 0, "Fa": -15000}).values
    kitchen_score = pd.Series(kitchen_qual).map({"Ex": 18000, "Gd": 7000, "TA": 0, "Fa": -12000}).values

    sale_price = (
        20000
        + overall_qual * 15000
        + overall_cond * 2500
        + (year_built - 1900) * 300
        + (year_remod - year_built) * -150
        + gr_liv_area * 55
        + total_bsmt_sf * 25
        + garage_cars * 9000
        + full_bath * 6000
        + fireplaces * 4000
        + mas_vnr_area * 20
        + wood_deck_sf * 15
        + open_porch_sf * 10
        + lot_area * 1.2
        + neighborhood_premium
        + qual_score
        + kitchen_score
        + rng.normal(0, 18000, size=n_samples)
    )
    sale_price = np.clip(sale_price, 34900, 755000).astype(int)

    df = pd.DataFrame({
        "Id": ids,
        "MSZoning": ms_zoning,
        "LotFrontage": lot_frontage,
        "LotArea": lot_area,
        "Neighborhood": neighborhood,
        "BldgType": bldg_type,
        "HouseStyle": house_style,
        "OverallQual": overall_qual,
        "OverallCond": overall_cond,
        "YearBuilt": year_built,
        "YearRemodAdd": year_remod,
        "RoofStyle": roof_style,
        "MasVnrArea": mas_vnr_area,
        "ExterQual": exter_qual,
        "TotalBsmtSF": total_bsmt_sf,
        "1stFlrSF": first_flr_sf,
        "2ndFlrSF": second_flr_sf,
        "GrLivArea": gr_liv_area,
        "FullBath": full_bath,
        "HalfBath": half_bath,
        "BedroomAbvGr": bedroom_abv_gr,
        "KitchenQual": kitchen_qual,
        "TotRmsAbvGrd": tot_rms_abv_grd,
        "Fireplaces": fireplaces,
        "GarageType": garage_type,
        "GarageCars": garage_cars,
        "GarageArea": garage_area,
        "WoodDeckSF": wood_deck_sf,
        "OpenPorchSF": open_porch_sf,
        "PoolArea": pool_area,
        "SaleCondition": sale_condition,
        "SalePrice": sale_price,
    })

    # --- Inject realistic missing values (mirrors real Kaggle dataset) ---
    def inject_missing(col, frac):
        idx = rng.choice(df.index, size=int(len(df) * frac), replace=False)
        df.loc[idx, col] = np.nan

    inject_missing("LotFrontage", 0.177)   # ~real dataset missing rate
    inject_missing("MasVnrArea", 0.005)
    inject_missing("GarageType", 0.055)
    df.loc[df["GarageType"].isna(), ["GarageCars", "GarageArea"]] = [0, 0]

    return df


if __name__ == "__main__":
    df = generate_synthetic_housing_data()
    out_path = os.path.join(os.path.dirname(__file__), "..", "data", "train.csv")
    df.to_csv(out_path, index=False)
    print(f"Synthetic dataset saved to {out_path} -- shape={df.shape}")
