# Retail Demand Forecasting

Predicts daily sales for each store and item so a retailer can plan inventory and avoid stockouts or overstock.

**Live demo:** [https://retail-demand-forecasting-f7fk6gmxsqkcrulwqdwtaq.streamlit.app/]

## Problem

Retailers lose money when they stock too little (lost sales) or too much (holding cost). This project forecasts daily demand at the store–item level using historical sales data.

## Dataset

Store Item Demand Forecasting Challenge (Kaggle): 5 years of daily sales for 50 items across 10 stores.
Download `train.csv` from Kaggle and place it in the `data/` folder. The raw data is not included in this repository.

## Approach

1. Explored the data and plotted trends and weekly seasonality.
2. Split the data by time (the last 90 days for validation), not randomly.
3. Built a seasonal naive baseline (same weekday last week).
4. Engineered features: day of week, month, day of year, weekend flag, lags (1, 7, 14, 28, 365 days), and rolling means (7 and 28 days).
5. Trained an XGBoost regressor.
6. Built a Streamlit app for interactive forecasts.

## Results

Validation period: last 90 days.

| Model | MAE | RMSE | WMAPE |
|---|---|---|---|
| Seasonal naive baseline | [your value] | [your value] | [your value] |
| XGBoost | [your value] | [your value] | [your value] |

XGBoost reduced MAE by [X]% compared with the baseline.

## Project structure

```text
retail-demand/
├── app.py               # Streamlit app
├── requirements.txt
├── xgb_model.pkl        # Trained model
├── features.pkl         # Feature list
├── clean_sales.csv      # Cleaned data used by the app
└── notebooks/
    ├── 01_explore.ipynb
    └── 02_xgboost.ipynb
```

## Run locally

```bash
pip install -r requirements.txt
python -m streamlit run app.py
```

## Screenshot

![App screenshot](screenshot.png)

## Limitations

- The app forecasts one day at a time using real past sales as lag inputs, not a recursive multi-day forecast.
- No promotions, holidays, price, or weather features are included.
- New products with no sales history cannot be forecast.

## Future work

- Add an LSTM or GRU model and compare it with XGBoost.
- Add reorder quantity and safety stock recommendations.
- Add multi-day recursive forecasting.
- Add holiday and promotion features.

## Tech stack

Python, pandas, NumPy, scikit-learn, XGBoost, Streamlit, Matplotlib