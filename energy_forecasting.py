"""
Energy Demand Time-Series Forecasting
=====================================
Forecast the next 72 hours of PJM East (PJME) electricity demand and benchmark:
  Seasonal-Naive (baseline) | ARIMA | Prophet | XGBoost (23 features) | LSTM (PyTorch)
Metrics: MAPE and RMSE on the 72-hour hold-out.

Run:  python energy_forecasting.py
"""
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

DATA = os.path.join("data", "PJME_hourly.csv")
OUT = "outputs"
os.makedirs(OUT, exist_ok=True)
TEST_H = 72
LAGS = [1, 2, 3, 24, 48, 168]


def mape(y, yhat):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(np.mean(np.abs((y - yhat) / y)) * 100)


def rmse(y, yhat):
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(yhat, float)) ** 2)))


def compute_features(series):
    """23 calendar + cyclical + lag + rolling features (row at time T uses only history < T)."""
    df = pd.DataFrame({"y": series})
    idx = df.index
    df["hour"] = idx.hour
    df["dow"] = idx.dayofweek
    df["month"] = idx.month
    df["quarter"] = idx.quarter
    df["year"] = idx.year
    df["doy"] = idx.dayofyear
    df["woy"] = idx.isocalendar().week.astype(int)
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df["dow_sin"] = np.sin(2 * np.pi * df["dow"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["dow"] / 7)
    for k in LAGS:
        df[f"lag_{k}"] = df["y"].shift(k)
    df["roll_mean_24"] = df["y"].shift(1).rolling(24).mean()
    df["roll_mean_168"] = df["y"].shift(1).rolling(168).mean()
    df["roll_std_24"] = df["y"].shift(1).rolling(24).std()
    return df


FEATURES = ["hour", "dow", "month", "quarter", "year", "doy", "woy", "is_weekend",
            "hour_sin", "hour_cos", "month_sin", "month_cos", "dow_sin", "dow_cos",
            *[f"lag_{k}" for k in LAGS], "roll_mean_24", "roll_mean_168", "roll_std_24"]


def load_series():
    df = pd.read_csv(DATA, parse_dates=["Datetime"])
    df = df.drop_duplicates("Datetime").sort_values("Datetime").set_index("Datetime")
    s = df["PJME_MW"].asfreq("h").interpolate()  # regular hourly, fill gaps
    return s


def main():
    print(">> Loading series ...")
    y = load_series()
    print(f"   {len(y)} hourly points, {y.index.min()} -> {y.index.max()} ({len(y)/8760:.1f} years)")
    train, test = y.iloc[:-TEST_H], y.iloc[-TEST_H:]
    results = {}
    preds = {}

    # --- 1. Seasonal naive (same hour, previous week) ---
    snaive = y.shift(168).iloc[-TEST_H:]
    preds["Seasonal-Naive"] = snaive.values
    results["Seasonal-Naive"] = {"MAPE": round(mape(test, snaive), 2), "RMSE": round(rmse(test, snaive), 1)}

    # --- 2. ARIMA (recent window for tractability) ---
    print(">> ARIMA ...")
    from statsmodels.tsa.arima.model import ARIMA
    arima = ARIMA(train.iloc[-1500:], order=(2, 1, 2)).fit()
    arima_fc = np.asarray(arima.forecast(TEST_H))
    preds["ARIMA"] = arima_fc
    results["ARIMA"] = {"MAPE": round(mape(test, arima_fc), 2), "RMSE": round(rmse(test, arima_fc), 1)}

    # --- 3. Prophet (last 3 years, full seasonality) ---
    print(">> Prophet ...")
    from prophet import Prophet
    dfp = train.iloc[-24 * 365 * 3:].reset_index()
    dfp.columns = ["ds", "y"]
    m = Prophet(daily_seasonality=True, weekly_seasonality=True, yearly_seasonality=True)
    m.fit(dfp)
    future = m.make_future_dataframe(periods=TEST_H, freq="h")
    prophet_fc = m.predict(future).set_index("ds")["yhat"].iloc[-TEST_H:].values
    preds["Prophet"] = prophet_fc
    results["Prophet"] = {"MAPE": round(mape(test, prophet_fc), 2), "RMSE": round(rmse(test, prophet_fc), 1)}

    # --- 4. XGBoost (23 features, recursive multi-step) ---
    print(">> XGBoost (feature-based, recursive) ...")
    from xgboost import XGBRegressor
    feat = compute_features(train).dropna()
    model = XGBRegressor(n_estimators=400, max_depth=8, learning_rate=0.05,
                         subsample=0.9, colsample_bytree=0.9, n_jobs=-1, random_state=42)
    model.fit(feat[FEATURES], feat["y"])
    hist = train.copy()
    xgb_fc = []
    for ts in test.index:
        row = {}
        for k in LAGS:
            row[f"lag_{k}"] = hist.iloc[-k]
        row["roll_mean_24"] = hist.iloc[-24:].mean()
        row["roll_mean_168"] = hist.iloc[-168:].mean()
        row["roll_std_24"] = hist.iloc[-24:].std()
        row.update({"hour": ts.hour, "dow": ts.dayofweek, "month": ts.month,
                    "quarter": ts.quarter, "year": ts.year, "doy": ts.dayofyear,
                    "woy": int(ts.isocalendar().week), "is_weekend": int(ts.dayofweek >= 5),
                    "hour_sin": np.sin(2*np.pi*ts.hour/24), "hour_cos": np.cos(2*np.pi*ts.hour/24),
                    "month_sin": np.sin(2*np.pi*ts.month/12), "month_cos": np.cos(2*np.pi*ts.month/12),
                    "dow_sin": np.sin(2*np.pi*ts.dayofweek/7), "dow_cos": np.cos(2*np.pi*ts.dayofweek/7)})
        pred = float(model.predict(pd.DataFrame([row])[FEATURES])[0])
        xgb_fc.append(pred)
        hist.loc[ts] = pred
    xgb_fc = np.array(xgb_fc)
    preds["XGBoost"] = xgb_fc
    results["XGBoost"] = {"MAPE": round(mape(test, xgb_fc), 2), "RMSE": round(rmse(test, xgb_fc), 1)}

    # --- 5. LSTM (PyTorch, recursive multi-step) ---
    print(">> LSTM (PyTorch) ...")
    import torch
    import torch.nn as nn
    torch.manual_seed(42)
    WIN = 168
    tr = train.iloc[-24 * 365:].values.astype("float32")  # last year for speed
    mu, sd = tr.mean(), tr.std()
    trs = (tr - mu) / sd
    X, Y = [], []
    for i in range(len(trs) - WIN):
        X.append(trs[i:i + WIN]); Y.append(trs[i + WIN])
    X = torch.tensor(np.array(X)).unsqueeze(-1)
    Y = torch.tensor(np.array(Y)).unsqueeze(-1)

    class LSTMNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(1, 32, batch_first=True)
            self.fc = nn.Linear(32, 1)
        def forward(self, x):
            out, _ = self.lstm(x)
            return self.fc(out[:, -1, :])

    net = LSTMNet()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    lossf = nn.MSELoss()
    bs = 256
    for epoch in range(8):
        perm = torch.randperm(len(X))
        tot = 0.0
        for i in range(0, len(X), bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            out = net(X[idx])
            loss = lossf(out, Y[idx])
            loss.backward(); opt.step()
            tot += loss.item() * len(idx)
        print(f"   LSTM epoch {epoch+1}/8 loss={tot/len(X):.4f}")
    net.eval()
    window = list(trs[-WIN:])
    lstm_fc = []
    with torch.no_grad():
        for _ in range(TEST_H):
            x = torch.tensor(np.array(window[-WIN:], dtype="float32")).view(1, WIN, 1)
            p = net(x).item()
            lstm_fc.append(p * sd + mu)
            window.append(p)
    lstm_fc = np.array(lstm_fc)
    preds["LSTM"] = lstm_fc
    results["LSTM"] = {"MAPE": round(mape(test, lstm_fc), 2), "RMSE": round(rmse(test, lstm_fc), 1)}

    # --- plots ---
    plt.figure(figsize=(11, 5))
    plt.plot(test.index, test.values, "k-", lw=2, label="Actual")
    for name, p in preds.items():
        plt.plot(test.index, p, "--", alpha=0.8, label=f"{name} (MAPE {results[name]['MAPE']}%)")
    plt.title("72-hour demand forecast — PJME"); plt.ylabel("MW"); plt.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(f"{OUT}/forecast_72h.png", dpi=120); plt.close()

    # feature importance (XGBoost)
    imp = pd.Series(model.feature_importances_, index=FEATURES).sort_values().tail(12)
    plt.figure(figsize=(7, 5)); imp.plot(kind="barh")
    plt.title("XGBoost feature importance (top 12)"); plt.tight_layout()
    plt.savefig(f"{OUT}/feature_importance.png", dpi=120); plt.close()

    best = min(results, key=lambda k: results[k]["MAPE"])
    summary = {"dataset": {"points": len(y), "years": round(len(y)/8760, 1),
                           "test_horizon_hours": TEST_H, "num_features": len(FEATURES)},
               "results": results, "best_model": best}
    with open(f"{OUT}/metrics.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\n===== SUMMARY =====")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
