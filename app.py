import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="Retail Demand Forecasting", page_icon="📈")

@st.cache_resource
def load_model():
    return joblib.load("xgb_model.pkl")

@st.cache_data
def load_data():
    return pd.read_csv("clean_sales.csv", parse_dates=["date"])

model = load_model()
features = joblib.load("features.pkl")
df = load_data()

st.title("📈 Retail Demand Forecasting")
st.write("Predict daily sales for a store and item.")

store = st.selectbox("Store", sorted(df["store"].unique()))
item = st.selectbox("Item", sorted(df["item"].unique()))
forecast_date = st.date_input("Forecast date", pd.Timestamp("2018-01-01"))

if st.button("Predict demand"):
    history = df[
        (df["store"] == store)
        & (df["item"] == item)
        & (df["date"] < pd.Timestamp(forecast_date))
    ].sort_values("date")

    if len(history) < 30:
        st.error("Not enough history for this store and item.")
    else:
        def lag_value(days):
            target = pd.Timestamp(forecast_date) - pd.Timedelta(days=days)
            row = history[history["date"] == target]
            return float(row["sales"].iloc[0]) if len(row) else np.nan

        row = {
            "store": store,
            "item": item,
            "dayofweek": pd.Timestamp(forecast_date).day_of_week,
            "month": pd.Timestamp(forecast_date).month,
            "dayofyear": pd.Timestamp(forecast_date).day_of_year,
            "is_weekend": int(pd.Timestamp(forecast_date).day_of_week >= 5),
            "lag_1": lag_value(1),
            "lag_7": lag_value(7),
            "lag_14": lag_value(14),
            "lag_28": lag_value(28),
            "lag_365": lag_value(365),
            "roll_mean_7": history["sales"].tail(7).mean(),
            "roll_mean_28": history["sales"].tail(28).mean(),
        }

        X = pd.DataFrame([row], columns=features)
        X = X.fillna(history["sales"].median())

        prediction = max(float(model.predict(X)[0]), 0)

        st.metric("Predicted sales", f"{prediction:.0f} units")
        st.caption("Forecast is for a single store-item-day.")