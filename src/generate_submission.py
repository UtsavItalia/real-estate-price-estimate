"""Apply the trained model artifact to the Kaggle test set and write submission.csv.

Mirrors the exact preprocessing pipeline from notebooks/02_features_and_modeling.ipynb
(add_features -> ordinal encoding -> one-hot + reindex), but driven off the saved
model artifact instead of notebook state, so it can run standalone.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TRAIN_PATH = ROOT / "data" / "processed" / "train_cleaned.csv"
TEST_PATH = ROOT / "data" / "processed" / "test_cleaned.csv"
MODEL_PATH = ROOT / "models" / "xgb_house_price.joblib"
OUTPUT_PATH = ROOT / "submission.csv"


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["TotalSF"] = df["TotalBsmtSF"] + df["1stFlrSF"] + df["2ndFlrSF"]
    df["HouseAge"] = df["YrSold"] - df["YearBuilt"]
    df["RemodAge"] = df["YrSold"] - df["YearRemodAdd"]
    df["GarageAge"] = df["YrSold"] - df["GarageYrBlt"]
    df["TotalBath"] = (
        df["FullBath"]
        + 0.5 * df["HalfBath"]
        + df["BsmtFullBath"]
        + 0.5 * df["BsmtHalfBath"]
    )
    return df


def encode_ordinal(df: pd.DataFrame, artifact: dict) -> pd.DataFrame:
    df = df.copy()
    for col in artifact["quality_cols"]:
        df[col] = df[col].map(artifact["quality_scale"])
    df["BsmtExposure"] = df["BsmtExposure"].map(artifact["bsmt_exposure_scale"])
    df["BsmtFinType1"] = df["BsmtFinType1"].map(artifact["bsmt_fin_scale"])
    df["BsmtFinType2"] = df["BsmtFinType2"].map(artifact["bsmt_fin_scale"])
    return df


def sanity_check(pred_price: pd.Series, train_price: pd.Series):
    quantiles = [0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0]
    comparison = pd.DataFrame(
        {
            "train_SalePrice": train_price.quantile(quantiles),
            "pred_SalePrice": pred_price.quantile(quantiles),
        }
    )
    comparison.index = [f"{int(q * 100)}%" for q in quantiles]
    print("\nTrain vs. predicted SalePrice distribution:")
    print(comparison.round(0))

    below = (pred_price < train_price.min()).sum()
    above = (pred_price > train_price.max()).sum()
    print(
        f"\nPredictions outside train's observed SalePrice range "
        f"[{train_price.min():.0f}, {train_price.max():.0f}]: "
        f"{below} below, {above} above (out of {len(pred_price)})"
    )


def main():
    artifact = joblib.load(MODEL_PATH)
    train = pd.read_csv(TRAIN_PATH, keep_default_na=False, na_values=[""])
    test = pd.read_csv(TEST_PATH, keep_default_na=False, na_values=[""])

    test_fe = add_features(test)
    test_fe = encode_ordinal(test_fe, artifact)

    X_test_raw = test_fe[artifact["raw_columns"]]
    X_test = pd.get_dummies(X_test_raw).reindex(
        columns=artifact["feature_columns"], fill_value=0
    )

    log_price = artifact["model"].predict(X_test)
    price = np.expm1(log_price)

    submission = pd.DataFrame({"Id": test["Id"], "SalePrice": price})
    submission.to_csv(OUTPUT_PATH, index=False)
    print(f"Wrote {len(submission)} rows to {OUTPUT_PATH}")
    print(submission.head())

    sanity_check(submission["SalePrice"], train["SalePrice"])


if __name__ == "__main__":
    main()
