import os

import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Real Estate Price Estimator", page_icon="🏠")
st.title("🏠 Real Estate Price Estimator")
st.caption("Trained on the Ames, Iowa house prices dataset (Kaggle). Estimates are illustrative, not appraisals.")

NEIGHBORHOODS = [
    "Blmngtn", "Blueste", "BrDale", "BrkSide", "ClearCr", "CollgCr", "Crawfor",
    "Edwards", "Gilbert", "IDOTRR", "MeadowV", "Mitchel", "NAmes", "NPkVill",
    "NWAmes", "NoRidge", "NridgHt", "OldTown", "SWISU", "Sawyer", "SawyerW",
    "Somerst", "StoneBr", "Timber", "Veenker",
]
QUALITY_OPTIONS = ["Ex", "Gd", "TA", "Fa", "Po"]

with st.form("house_form"):
    col1, col2 = st.columns(2)
    with col1:
        overall_qual = st.slider("Overall quality (1-10)", 1, 10, 7)
        gr_liv_area = st.number_input("Above-ground living area (sq ft)", min_value=100, value=1500)
        total_bsmt_sf = st.number_input("Basement area (sq ft, 0 if none)", min_value=0, value=800)
        garage_cars = st.slider("Garage capacity (cars)", 0, 4, 2)
        full_bath = st.slider("Full bathrooms", 0, 4, 2)
        half_bath = st.slider("Half bathrooms", 0, 2, 0)
        fireplaces = st.slider("Fireplaces", 0, 4, 0)
    with col2:
        year_built = st.number_input("Year built", min_value=1870, max_value=2026, value=2000)
        neighborhood = st.selectbox("Neighborhood", NEIGHBORHOODS, index=NEIGHBORHOODS.index("NAmes"))
        ms_zoning = st.selectbox("Zoning", ["RL", "RM", "RH", "FV", "C (all)"])
        exter_qual = st.selectbox("Exterior quality", QUALITY_OPTIONS, index=2)
        kitchen_qual = st.selectbox("Kitchen quality", QUALITY_OPTIONS, index=2)
        bsmt_qual = st.selectbox("Basement quality", QUALITY_OPTIONS + ["None"], index=2)
        central_air = st.radio("Central air", ["Y", "N"], horizontal=True)
        garage_type = st.selectbox(
            "Garage type",
            ["Attchd", "Detchd", "BuiltIn", "Basment", "CarPort", "2Types", "None"],
        )

    submitted = st.form_submit_button("Estimate price")

if submitted:
    payload = {
        "overall_qual": overall_qual,
        "gr_liv_area": gr_liv_area,
        "total_bsmt_sf": total_bsmt_sf,
        "garage_cars": garage_cars,
        "full_bath": full_bath,
        "half_bath": half_bath,
        "year_built": year_built,
        "fireplaces": fireplaces,
        "exter_qual": exter_qual,
        "kitchen_qual": kitchen_qual,
        "bsmt_qual": bsmt_qual,
        "central_air": central_air,
        "neighborhood": neighborhood,
        "ms_zoning": ms_zoning,
        "garage_type": garage_type,
    }
    try:
        resp = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
        resp.raise_for_status()
        price = resp.json()["predicted_price"]
        st.success(f"Estimated price: **${price:,.0f}**")
    except requests.exceptions.RequestException as e:
        st.error(f"Could not reach the prediction API at {API_URL}: {e}")
