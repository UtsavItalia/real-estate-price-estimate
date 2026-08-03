from datetime import date
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "xgb_house_price.joblib"
ARTIFACT = joblib.load(MODEL_PATH)

app = FastAPI(title="Real Estate Price Estimator")


class HouseFeatures(BaseModel):
    overall_qual: int = Field(ge=1, le=10, description="Overall material/finish rating, 1-10")
    gr_liv_area: float = Field(ge=100, description="Above-ground living area, sq ft")
    total_bsmt_sf: float = Field(default=0, ge=0, description="Basement area, sq ft (0 if none)")
    garage_cars: int = Field(ge=0, le=4, description="Garage capacity, cars")
    full_bath: int = Field(ge=0, le=4, description="Full bathrooms")
    half_bath: int = Field(default=0, ge=0, le=2, description="Half bathrooms")
    year_built: int = Field(ge=1870, le=date.today().year, description="Year built")
    fireplaces: int = Field(default=0, ge=0, le=4)
    exter_qual: Literal["Ex", "Gd", "TA", "Fa", "Po"] = "TA"
    kitchen_qual: Literal["Ex", "Gd", "TA", "Fa", "Po"] = "TA"
    bsmt_qual: Literal["Ex", "Gd", "TA", "Fa", "Po", "None"] = "TA"
    central_air: Literal["Y", "N"] = "Y"
    neighborhood: str = "NAmes"
    ms_zoning: Literal["RL", "RM", "RH", "FV", "C (all)"] = "RL"
    garage_type: Literal["Attchd", "Detchd", "BuiltIn", "Basment", "CarPort", "2Types", "None"] = "Attchd"


def build_feature_row(features: HouseFeatures) -> pd.DataFrame:
    row = dict(ARTIFACT["raw_defaults"])

    sale_year = date.today().year
    row["OverallQual"] = features.overall_qual
    row["GrLivArea"] = features.gr_liv_area
    row["TotalBsmtSF"] = features.total_bsmt_sf
    row["1stFlrSF"] = features.gr_liv_area
    row["2ndFlrSF"] = 0
    row["GarageCars"] = features.garage_cars
    row["FullBath"] = features.full_bath
    row["HalfBath"] = features.half_bath
    row["BsmtFullBath"] = 0
    row["BsmtHalfBath"] = 0
    row["YearBuilt"] = features.year_built
    row["YearRemodAdd"] = features.year_built
    row["GarageYrBlt"] = features.year_built
    row["YrSold"] = sale_year
    row["Fireplaces"] = features.fireplaces
    row["CentralAir"] = features.central_air
    row["Neighborhood"] = features.neighborhood
    row["MSZoning"] = features.ms_zoning
    row["GarageType"] = features.garage_type

    row["ExterQual"] = ARTIFACT["quality_scale"][features.exter_qual]
    row["KitchenQual"] = ARTIFACT["quality_scale"][features.kitchen_qual]
    row["BsmtQual"] = ARTIFACT["quality_scale"][features.bsmt_qual]
    for col in ARTIFACT["quality_cols"]:
        if isinstance(row[col], str):
            row[col] = ARTIFACT["quality_scale"].get(row[col], 3)
    for col in ("BsmtExposure",):
        if isinstance(row[col], str):
            row[col] = ARTIFACT["bsmt_exposure_scale"].get(row[col], 1)
    for col in ("BsmtFinType1", "BsmtFinType2"):
        if isinstance(row[col], str):
            row[col] = ARTIFACT["bsmt_fin_scale"].get(row[col], 1)

    row["TotalSF"] = row["TotalBsmtSF"] + row["1stFlrSF"] + row["2ndFlrSF"]
    row["HouseAge"] = row["YrSold"] - row["YearBuilt"]
    row["RemodAge"] = row["YrSold"] - row["YearRemodAdd"]
    row["GarageAge"] = row["YrSold"] - row["GarageYrBlt"]
    row["TotalBath"] = row["FullBath"] + 0.5 * row["HalfBath"] + row["BsmtFullBath"] + 0.5 * row["BsmtHalfBath"]

    raw_df = pd.DataFrame([row])[ARTIFACT["raw_columns"]]
    encoded = pd.get_dummies(raw_df).reindex(columns=ARTIFACT["feature_columns"], fill_value=0)
    return encoded


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(features: HouseFeatures):
    X = build_feature_row(features)
    log_price = ARTIFACT["model"].predict(X)[0]
    price = float(np.expm1(log_price))
    return {"predicted_price": round(price, 2)}
