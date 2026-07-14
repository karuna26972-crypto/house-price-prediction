"""
app.py
------
Streamlit application for the House Price Prediction project.

Run with:
    streamlit run app.py

Tabs:
  1. Predict     - interactive form; user enters house features, gets a
                   predicted SalePrice from the saved best model.
  2. Explore Data - EDA charts (distributions, correlation heatmap).
  3. Model Comparison - RMSE / MAE / R2 comparison across all 4 models.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import config
from src.feature_engineering import engineer_features
from src.data_loader import load_raw_data
from src import eda as eda_module
from src.model_comparison_chart import plot_model_comparison

st.set_page_config(page_title="House Price Predictor", page_icon="🏠", layout="wide")


# --------------------------------------------------------------------- #
# Cached loaders
# --------------------------------------------------------------------- #
@st.cache_resource
def load_artifacts():
    if not os.path.exists(config.BEST_MODEL_PATH):
        return None, None, None
    model = joblib.load(config.BEST_MODEL_PATH)
    preprocessor = joblib.load(config.PREPROCESSOR_PATH)
    with open(config.MODEL_METADATA_PATH) as f:
        metadata = json.load(f)
    return model, preprocessor, metadata


@st.cache_data
def load_data():
    return load_raw_data()


model, preprocessor, metadata = load_artifacts()
df_raw = load_data()

st.title("🏠 House Price Prediction")
st.caption(
    "Ames/Kaggle-style House Prices dataset · Linear Regression, Decision Tree, "
    "Random Forest & Gradient Boosting compared · best model served live"
)

if model is None:
    st.error(
        "No trained model found. Run `python -m src.train` first to train "
        "and save the model, then reload this app."
    )
    st.stop()

tab_predict, tab_eda, tab_compare = st.tabs(
    ["🔮 Predict Price", "📊 Explore Data", "⚖️ Model Comparison"]
)

# --------------------------------------------------------------------- #
# TAB 1 -- Predict
# --------------------------------------------------------------------- #
with tab_predict:
    st.subheader("Enter house features")
    st.caption(f"Currently serving: **{metadata['best_model_name']}** "
               f"(test RMSE ≈ ${metadata['metrics']['RMSE']:,.0f}, "
               f"R² ≈ {metadata['metrics']['R2']:.3f})")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Location & Zoning**")
        ms_zoning = st.selectbox("MS Zoning", sorted(df_raw["MSZoning"].unique()))
        neighborhood = st.selectbox("Neighborhood", sorted(df_raw["Neighborhood"].unique()))
        bldg_type = st.selectbox("Building Type", sorted(df_raw["BldgType"].unique()))
        house_style = st.selectbox("House Style", sorted(df_raw["HouseStyle"].unique()))
        roof_style = st.selectbox("Roof Style", sorted(df_raw["RoofStyle"].unique()))
        sale_condition = st.selectbox("Sale Condition", sorted(df_raw["SaleCondition"].unique()))

        st.markdown("**Lot**")
        lot_frontage = st.slider("Lot Frontage (ft)", 21, 200, 70)
        lot_area = st.number_input("Lot Area (sqft)", 1500, 60000, 9500, step=100)

    with col2:
        st.markdown("**Quality & Age**")
        overall_qual = st.slider("Overall Quality (1-10)", 1, 10, 6)
        overall_cond = st.slider("Overall Condition (1-9)", 1, 9, 5)
        year_built = st.slider("Year Built", 1900, 2011, 1975)
        year_remod = st.slider("Year Remodeled", year_built, 2011, max(year_built, 2000))
        exter_qual = st.selectbox("Exterior Quality", ["Fa", "TA", "Gd", "Ex"], index=1)
        kitchen_qual = st.selectbox("Kitchen Quality", ["Fa", "TA", "Gd", "Ex"], index=1)

        st.markdown("**Area (sqft)**")
        total_bsmt_sf = st.number_input("Total Basement SF", 0, 3000, 900, step=50)
        first_flr_sf = st.number_input("1st Floor SF", 400, 3000, 1100, step=50)
        second_flr_sf = st.number_input("2nd Floor SF", 0, 2000, 400, step=50)

    with col3:
        st.markdown("**Rooms & Garage**")
        full_bath = st.slider("Full Bathrooms", 0, 4, 2)
        half_bath = st.slider("Half Bathrooms", 0, 3, 1)
        bedroom_abv_gr = st.slider("Bedrooms Above Grade", 1, 6, 3)
        tot_rms_abv_grd = st.slider("Total Rooms Above Grade", 3, 14, 7)
        fireplaces = st.slider("Fireplaces", 0, 3, 1)
        garage_type = st.selectbox("Garage Type", sorted(df_raw["GarageType"].dropna().unique()))
        garage_cars = st.slider("Garage Capacity (cars)", 0, 4, 2)
        garage_area = st.number_input("Garage Area SF", 0, 1200, 450, step=25)

        st.markdown("**Extras**")
        mas_vnr_area = st.number_input("Masonry Veneer Area SF", 0, 1000, 100, step=25)
        wood_deck_sf = st.number_input("Wood Deck SF", 0, 700, 100, step=25)
        open_porch_sf = st.number_input("Open Porch SF", 0, 400, 40, step=10)
        pool_area = st.number_input("Pool Area SF", 0, 800, 0, step=25)

    st.markdown("---")
    predict_clicked = st.button("🔮 Predict Sale Price", type="primary", use_container_width=True)

    if predict_clicked:
        input_row = pd.DataFrame([{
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
            "GrLivArea": first_flr_sf + second_flr_sf,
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
        }])

        input_fe = engineer_features(input_row)
        input_transformed = preprocessor.transform(input_fe)
        prediction = model.predict(input_transformed)[0]

        st.success(f"### 💰 Predicted Sale Price: **${prediction:,.0f}**")

        # Show where this prediction falls relative to the training distribution
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.hist(df_raw[config.TARGET_COL], bins=40, color="#8fb4d9")
        ax.axvline(prediction, color="red", linewidth=2, label=f"Prediction: ${prediction:,.0f}")
        ax.set_title("Predicted price vs. training data distribution")
        ax.set_xlabel("SalePrice")
        ax.legend()
        st.pyplot(fig)

# --------------------------------------------------------------------- #
# TAB 2 -- Explore Data (EDA)
# --------------------------------------------------------------------- #
with tab_eda:
    st.subheader("Dataset Overview")
    overview = eda_module.dataset_overview(df_raw)
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", overview["shape"][0])
    c2.metric("Columns", overview["shape"][1])
    c3.metric("Duplicate Rows", overview["duplicate_rows"])

    if overview["missing_pct"]:
        st.markdown("**Missing Values (%)**")
        st.dataframe(
            pd.Series(overview["missing_pct"], name="Missing %").sort_values(ascending=False)
        )

    st.markdown("---")
    st.subheader("Target Distribution")
    st.pyplot(eda_module.plot_target_distribution(df_raw, save=False))

    st.subheader("Numeric Feature Distributions")
    st.pyplot(eda_module.plot_numeric_distributions(df_raw, save=False))

    st.subheader("Categorical Feature Counts")
    st.pyplot(eda_module.plot_categorical_counts(df_raw, save=False))

    st.subheader("Correlation Heatmap")
    fig_corr, _ = eda_module.plot_correlation_heatmap(df_raw, save=False)
    st.pyplot(fig_corr)

    st.subheader("Top Correlated Features vs Sale Price")
    st.pyplot(eda_module.plot_top_feature_scatter(df_raw, save=False))

# --------------------------------------------------------------------- #
# TAB 3 -- Model Comparison
# --------------------------------------------------------------------- #
with tab_compare:
    st.subheader("Model Performance Comparison")
    results_df = pd.DataFrame(metadata["all_results"])
    st.dataframe(
        results_df.style.format({"RMSE": "{:,.2f}", "MAE": "{:,.2f}", "R2": "{:.4f}"}),
        use_container_width=True,
    )
    st.pyplot(plot_model_comparison(results_df, save=False))
    st.info(f"**Best model selected: {metadata['best_model_name']}** "
            "(lowest RMSE on the held-out test set)")
