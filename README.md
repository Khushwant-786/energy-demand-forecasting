# ⚡ Energy Demand Time-Series Forecasting

Forecast **72-hour** PJM East (PJME) electricity demand and benchmark five models
with **rolling-origin backtesting** — so the comparison is stable, not dependent on
one lucky window.

> Data: [Kaggle — Hourly Energy Consumption](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption)
> (`PJME_hourly.csv`): **145,392 hourly readings over 16.6 years** (2002–2018).

---

## 🔬 Why this is rigorous
- **Rolling-origin backtesting:** every model is evaluated on **4 separate 72-hour
  windows** and reported as **MAPE mean ± std** — not a single slice.
- **Skill vs a baseline:** each model is scored against a **seasonal-naive** baseline
  (`skill < 1` = better than naive). This is the honest test of whether a model is worth its complexity.
- **Feature engineering:** 23 calendar / cyclical / lag / rolling features for the ML model.

## 📊 Results (rolling-origin backtest, 4 × 72h)

| Model | MAPE (mean ± std) | Skill vs naive |
|---|---|---|
| **XGBoost (23 features)** | **8.29% ± 3.59** | **0.94 ✅ beats naive** |
| Seasonal-Naive (t − 168h) | 8.88% ± 1.14 | 1.00 (baseline) |
| Prophet | 10.27% ± 2.06 | 1.15 |
| LSTM (PyTorch) | 17.21% ± 4.03 | 1.88 |
| ARIMA (non-seasonal) | 20.15% ± 9.30 | 2.31 |

**The honest takeaway:** demand has such strong weekly seasonality that a **seasonal-naive
baseline is very hard to beat**. Only the **feature-based XGBoost** beat it (skill 0.94).
The LSTM (trained once, recursive multi-step) and non-seasonal ARIMA did **not** justify
their complexity here — a mature result you only see *because* of proper backtesting.

![backtest](outputs/backtest_mape.png)
![forecast](outputs/forecast_72h.png)

---

## ▶️ How to run
```bash
pip install -r requirements.txt
kaggle datasets download -d robikscube/hourly-energy-consumption -p data --unzip
python energy_forecasting.py     # rolling-origin backtest of 5 models
streamlit run app.py             # results dashboard
```

## 📁 Structure
```
energy-demand-forecasting/
├── energy_forecasting.py   # feature engineering + 5-model rolling-origin backtest
├── app.py                  # Streamlit results dashboard
├── requirements.txt
├── data/                   # PJME_hourly.csv (gitignored — download from Kaggle)
└── outputs/                # metrics.json + plots
```

## 🧠 Key takeaways
- **Backtest, don't trust one window** — a single test slice can flip the ranking.
- **Always benchmark against a naive baseline** — here it beat Prophet, LSTM and ARIMA.
- **Simpler can win**: a gradient-boosted model on good features beat a deep LSTM for this horizon.
- **ARIMA needs seasonal terms**; plain ARIMA fails (and is high-variance) on strongly seasonal data.

*Tech: Python, Prophet, ARIMA (statsmodels), XGBoost, LSTM (PyTorch), Pandas, Streamlit.*
