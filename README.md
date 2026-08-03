# Real Estate Price Estimator

Predicts house sale prices from property features, trained on the Kaggle
"House Prices - Advanced Regression Techniques" (Ames, Iowa) dataset.

## Project layout

```
data/raw/          Original Kaggle CSVs (train.csv, test.csv, data_description.txt)
data/processed/     Cleaned/engineered datasets
notebooks/          EDA and experimentation
src/                Reusable data processing, feature engineering, and training code
models/             Saved trained model artifacts
api/                FastAPI app serving predictions
app/                Streamlit frontend calling the FastAPI backend
tests/              Tests for src/ and api/
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Workflow

1. Explore the data in `notebooks/`.
2. Train a model with `src/train.py`, which saves the fitted pipeline to `models/`.
3. Serve predictions with `uvicorn api.main:app --reload`.
4. Run the demo UI with `streamlit run app/streamlit_app.py` (calls the FastAPI backend).

## Dataset

Source: [Kaggle House Prices - Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques).
See `data/raw/data_description.txt` for the full feature dictionary.
Target column: `SalePrice`.
