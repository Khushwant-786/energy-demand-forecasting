# ⚡ Energy Demand Time-Series Forecasting

Forecast the next **72 hours** of electricity demand for **PJM East (PJME)** and
benchmark five approaches — from a simple seasonal baseline to an LSTM.

> Data: [Kaggle — Hourly Energy Consumption](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption)
> (`PJME_hourly.csv`): **145,392 hourly readings over 16.6 years** (2002–2018).

---

## 🔧 Approach
1. **Clean** — regular hourly index, interpolate gaps.
2. **Feature engineering (23 features)** — calendar (hour, day-of-week, month, …),
   cyclical (sin/cos), lags (1, 2, 3, 24, 48, 168 h) and rolling mean/std.
3. **Chronological split** — final **72 hours** held out for testing.
4. **Benchmark 5 models** — Seasonal-Naive, ARIMA, Prophet, XGBoost (recursive
   multi-step on the 23 features), and an **LSTM (PyTorch)**.
5. **Evaluate** — MAPE and RMSE on the 72-hour horizon.

## 📊 Results (72-hour hold-out)

| Model | MAPE | RMSE (MW) |
|---|---|---|
| **Seasonal-Naive** (t − 168 h) | **8.22%** | 3,469 |
| Prophet | 8.92% | 4,357 |
| LSTM (PyTorch) | 12.57% | 5,459 |
| XGBoost (23 features) | 13.11% | 5,736 |
| ARIMA | 36.08% | 16,287 |

**Key insight:** electricity demand has very strong **daily + weekly seasonality**, so a
Seasonal-Naive baseline (same hour last week) is surprisingly hard to beat on a short
horizon — a reminder to **always benchmark against a simple baseline**. Among learned
models, **Prophet** came closest, and the **LSTM cut MAPE by ~65% vs ARIMA** (12.6% vs 36.1%),
which struggles without explicit seasonal terms.

![forecast](outputs/forecast_72h.png)
![importance](outputs/feature_importance.png)

---

## ▶️ How to run
```bash
pip install -r requirements.txt
kaggle datasets download -d robikscube/hourly-energy-consumption -p data --unzip
python energy_forecasting.py     # trains + benchmarks, saves metrics/plots
streamlit run app.py             # results dashboard
```

## 📁 Structure
```
energy-demand-forecasting/
├── energy_forecasting.py   # feature engineering + 5-model benchmark
├── app.py                  # Streamlit results dashboard
├── requirements.txt
├── data/                   # PJME_hourly.csv (gitignored — download from Kaggle)
└── outputs/                # metrics.json + forecast & feature-importance plots
```

## 🧠 Key takeaways
- **Baselines matter** — a seasonal-naive model beat several sophisticated ones here.
- **Feature engineering** (lags, calendar, cyclical encodings) turns time-series into a supervised ML problem.
- **ARIMA needs seasonal terms**; without them it fails on strongly seasonal data.
- **Recursive multi-step** forecasting feeds predictions back as inputs for the next step.

*Tech: Python, Prophet, ARIMA (statsmodels), XGBoost, LSTM (PyTorch), Pandas, Streamlit.*
