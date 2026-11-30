# Real Estate Price Estimator

Predict a house's sale price from its size, quality and location, using the Kaggle [House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) data (Ames, Iowa). A regression project with a FastAPI backend and a Streamlit demo.

Built with an AI-assisted workflow: Claude Code acted as guide and reviewer, and the modeling decisions were made by the author.

## Results

| Model | Features | RMSE on log price (5-fold CV) |
|---|---|---|
| Ridge | 251 | 0.1459 ± 0.0399 |
| **XGBoost** | **251** | **0.1253 ± 0.0187** |

XGBoost has both a lower error and a more stable error across folds, so it is the final model. The most important features by gain are `ExterQual`, `OverallQual`, `TotalSF`, `CentralAir_N` and `GarageCars`. A submission file was generated and sanity-checked, but it has not been submitted to the leaderboard.

## Decisions worth reading

- **Log target.** Raw `SalePrice` has a skew of 1.88, and `log1p` brings it to 0.12. The model trains on the log price, and predictions are converted back with `expm1`. This also matches the competition's metric.
- **"NA" is a real answer.** In 15 columns, `NA` means "no pool", "no garage" and so on, but pandas reads it as missing. Those columns are filled with `'None'` instead of being imputed.
- **Missing values handled per column.** `LotFrontage` uses the median of its neighborhood, `GarageYrBlt` falls back to `YearBuilt` so no impossible garage ages appear, and `MasVnrArea` becomes 0.
- **Ordinal and nominal encodings kept apart.** Thirteen quality-scale columns map to 0 to 5, which preserves their ordering. The remaining categories are one-hot encoded, fit on train only, with the test set aligned to the train columns.

## Layout

```
notebooks/01_eda_and_cleaning.ipynb     EDA, target transform, missing-value handling
notebooks/02_features_and_modeling.ipynb  Features, Ridge vs XGBoost, saves models/xgb_house_price.joblib
src/generate_submission.py              Builds submission.csv from the saved model
api/main.py                             FastAPI app: GET /health, POST /predict
app/streamlit_app.py                    Streamlit form that calls the API
```

## Run it

The data and the trained model are not in this repository. Download `train.csv`, `test.csv` and `data_description.txt` from Kaggle into `data/raw/`.

```bash
pip install -r requirements.txt
```

1. Run `notebooks/01_eda_and_cleaning.ipynb`, then `notebooks/02_features_and_modeling.ipynb`. The second one saves the model to `models/`.
2. Start the API: `uvicorn api.main:app --reload` (port 8000).
3. Start the demo: `streamlit run app/streamlit_app.py` (port 8501).

The API takes 15 curated inputs, such as overall quality, living area and neighborhood. It fills every other field of the 251-column feature vector from medians and modes saved with the model.

## Status

Complete as a modeling project. Not yet done: tests, a container and a deployment.
