"""
Streamlit dashboard — Energy Demand Forecasting (rolling-origin backtest).
Run:  streamlit run app.py
"""
import json
import os
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Energy Demand Forecasting", page_icon="⚡", layout="wide")
st.title("⚡ Energy Demand Forecasting — PJME")
st.caption("Rolling-origin backtest (4 windows × 72h) of Seasonal-Naive, ARIMA, Prophet, XGBoost, LSTM")

mp = os.path.join("outputs", "metrics.json")
if not os.path.exists(mp):
    st.warning("Run `python energy_forecasting.py` first.")
    st.stop()

data = json.load(open(mp))
ds, bt = data["dataset"], data["backtest"]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Hourly points", f"{ds['points']:,}")
c2.metric("Years", ds["years"])
c3.metric("Backtest windows", f"{bt['n_origins']} × {bt['horizon_hours']}h")
c4.metric("Best model", data["best_model"])

st.subheader("Backtest results (MAPE mean ± std, skill vs naive)")
df = pd.DataFrame(data["results"]).T[["MAPE_mean", "MAPE_std", "RMSE_mean", "skill_vs_naive"]]
df = df.sort_values("MAPE_mean")
st.dataframe(df, use_container_width=True)
st.caption("skill_vs_naive < 1 means the model beats the seasonal-naive baseline. "
           "Only XGBoost does — a reminder to always benchmark against a simple baseline.")

col1, col2 = st.columns(2)
with col1:
    st.subheader("MAPE across backtest origins")
    st.image("outputs/backtest_mape.png", use_container_width=True)
with col2:
    st.subheader("Example 72-hour forecast")
    st.image("outputs/forecast_72h.png", use_container_width=True)

st.subheader("What drives demand (XGBoost feature importance)")
st.image("outputs/feature_importance.png", use_container_width=True)
