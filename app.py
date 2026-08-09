"""
Streamlit dashboard — Energy Demand Forecasting results.
Shows the model benchmark and the 72-hour forecast.
Run:  streamlit run app.py
"""
import json
import os
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Energy Demand Forecasting", page_icon="⚡", layout="wide")
st.title("⚡ Energy Demand Forecasting — PJME")
st.caption("Benchmark of Seasonal-Naive, ARIMA, Prophet, XGBoost and LSTM on a 72-hour horizon")

metrics_path = os.path.join("outputs", "metrics.json")
if not os.path.exists(metrics_path):
    st.warning("Run `python energy_forecasting.py` first to generate results.")
    st.stop()

data = json.load(open(metrics_path))
ds = data["dataset"]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Hourly points", f"{ds['points']:,}")
c2.metric("Years of data", ds["years"])
c3.metric("Forecast horizon", f"{ds['test_horizon_hours']} h")
c4.metric("Best model", data["best_model"])

st.subheader("Model comparison (lower is better)")
df = pd.DataFrame(data["results"]).T[["MAPE", "RMSE"]].sort_values("MAPE")
st.dataframe(df, use_container_width=True)

st.subheader("72-hour forecast vs actual")
if os.path.exists("outputs/forecast_72h.png"):
    st.image("outputs/forecast_72h.png", use_container_width=True)

st.subheader("What drives demand (XGBoost feature importance)")
if os.path.exists("outputs/feature_importance.png"):
    st.image("outputs/feature_importance.png", use_container_width=True)
