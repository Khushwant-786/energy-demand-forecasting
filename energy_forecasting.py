"""
Energy Demand Time-Series Forecasting  (rolling-origin backtested)
=================================================================
Forecast 72-hour PJM East (PJME) electricity demand and benchmark five models
with ROLLING-ORIGIN BACKTESTING (4 forecast origins), so results are stable and
not dependent on one lucky window:

  Seasonal-Naive (baseline) | ARIMA (non-seasonal baseline) | Prophet |
  XGBoost (23 features, recursive) | LSTM (PyTorch, recursive)

Reports MAPE & RMSE as mean ± std across origins, plus skill vs the seasonal baseline.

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
H = 72            # forecast horizon (hours)
N_ORIGINS = 4     # rolling-origin backtest windows (non-overlapping, most recent)
LAGS = [1, 2, 3, 24, 48, 168]
FEATURES = ["hour", "dow", "month", "quarter", "year", "doy", "woy", "is_weekend",
            "hour_sin", "hour_cos", "month_sin", "month_cos", "dow_sin", "dow_cos",
            *[f"lag_{k}" for k in LAGS], "roll_mean_24", "roll_mean_168", "roll_std_24"]


def mape(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.mean(np.abs((y - p) / y)) * 100)


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(p, float)) ** 2)))


def load_series():
    df = pd.read_csv(DATA, parse_dates=["Datetime"])
    df = df.drop_duplicates("Datetime").sort_values("Datetime").set_index("Datetime")
    return df["PJME_MW"].asfreq("h").interpolate()


def compute_features(series):
    df = pd.DataFrame({"y": series})
    idx = df.index
    df["hour"], df["dow"], df["month"] = idx.hour, idx.dayofweek, idx.month
    df["quarter"], df["year"], df["doy"] = idx.quarter, idx.year, idx.dayofyear
    df["woy"] = idx.isocalendar().week.astype(int)
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    df["hour_sin"], df["hour_cos"] = np.sin(2*np.pi*df["hour"]/24), np.cos(2*np.pi*df["hour"]/24)
    df["month_sin"], df["month_cos"] = np.sin(2*np.pi*df["month"]/12), np.cos(2*np.pi*df["month"]/12)
    df["dow_sin"], df["dow_cos"] = np.sin(2*np.pi*df["dow"]/7), np.cos(2*np.pi*df["dow"]/7)
    for k in LAGS:
        df[f"lag_{k}"] = df["y"].shift(k)
    df["roll_mean_24"] = df["y"].shift(1).rolling(24).mean()
    df["roll_mean_168"] = df["y"].shift(1).rolling(168).mean()
    df["roll_std_24"] = df["y"].shift(1).rolling(24).std()
    return df


def xgb_recursive(model, hist, index):
    hist = hist.copy()
    out = []
    for ts in index:
        row = {f"lag_{k}": hist.iloc[-k] for k in LAGS}
        row["roll_mean_24"] = hist.iloc[-24:].mean()
        row["roll_mean_168"] = hist.iloc[-168:].mean()
        row["roll_std_24"] = hist.iloc[-24:].std()
        row.update({"hour": ts.hour, "dow": ts.dayofweek, "month": ts.month, "quarter": ts.quarter,
                    "year": ts.year, "doy": ts.dayofyear, "woy": int(ts.isocalendar().week),
                    "is_weekend": int(ts.dayofweek >= 5),
                    "hour_sin": np.sin(2*np.pi*ts.hour/24), "hour_cos": np.cos(2*np.pi*ts.hour/24),
                    "month_sin": np.sin(2*np.pi*ts.month/12), "month_cos": np.cos(2*np.pi*ts.month/12),
                    "dow_sin": np.sin(2*np.pi*ts.dayofweek/7), "dow_cos": np.cos(2*np.pi*ts.dayofweek/7)})
        p = float(model.predict(pd.DataFrame([row])[FEATURES])[0])
        out.append(p); hist.loc[ts] = p
    return np.array(out)


def build_lstm():
    import torch.nn as nn
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(1, 32, batch_first=True)
            self.fc = nn.Linear(32, 1)
        def forward(self, x):
            o, _ = self.lstm(x)
            return self.fc(o[:, -1, :])
    return Net()


def train_lstm(series, win=168, epochs=8):
    import torch
    torch.manual_seed(42)
    arr = series.values.astype("float32")
    mu, sd = arr.mean(), arr.std()
    s = (arr - mu) / sd
    X = np.array([s[i:i+win] for i in range(len(s)-win)])
    Y = np.array([s[i+win] for i in range(len(s)-win)])
    X = torch.tensor(X).unsqueeze(-1); Y = torch.tensor(Y).unsqueeze(-1)
    net = build_lstm(); opt = torch.optim.Adam(net.parameters(), 1e-3)
    lossf = torch.nn.MSELoss(); bs = 256
    for _ in range(epochs):
        perm = torch.randperm(len(X))
        for i in range(0, len(X), bs):
            idx = perm[i:i+bs]; opt.zero_grad()
            loss = lossf(net(X[idx]), Y[idx]); loss.backward(); opt.step()
    return net, mu, sd, win


def lstm_forecast(net, hist, horizon, mu, sd, win):
    import torch
    net.eval()
    window = list(((hist.values[-win:].astype("float32")) - mu) / sd)
    out = []
    with torch.no_grad():
        for _ in range(horizon):
            x = torch.tensor(np.array(window[-win:], dtype="float32")).view(1, win, 1)
            p = net(x).item(); out.append(p*sd + mu); window.append(p)
    return np.array(out)


def main():
    from statsmodels.tsa.arima.model import ARIMA
    from prophet import Prophet
    from xgboost import XGBRegressor

    y = load_series()
    print(f">> {len(y)} hourly points, {y.index.min()} -> {y.index.max()} ({len(y)/8760:.1f} yrs)")

    origins = sorted(len(y) - (i + 1) * H for i in range(N_ORIGINS))   # ascending indices
    print(f">> Rolling-origin backtest: {N_ORIGINS} windows of {H}h at indices {origins}")

    # train LSTM ONCE on data before the earliest origin (last 1 year of it)
    print(">> Training LSTM once (reused across origins) ...")
    net, mu, sd, win = train_lstm(y.iloc[:origins[0]].iloc[-24*365:])

    models = ["Seasonal-Naive", "ARIMA", "Prophet", "XGBoost", "LSTM"]
    per = {m: {"mape": [], "rmse": []} for m in models}
    last_preds = {}

    for oi, o in enumerate(origins):
        train, test = y.iloc[:o], y.iloc[o:o + H]
        print(f"   origin {oi+1}/{N_ORIGINS} @ {test.index[0]} ...")
        fc = {}
        fc["Seasonal-Naive"] = y.shift(168).iloc[o:o + H].values
        fc["ARIMA"] = np.asarray(ARIMA(train.iloc[-1500:], order=(2, 1, 2)).fit().forecast(H))
        dfp = train.iloc[-24*365:].reset_index(); dfp.columns = ["ds", "y"]
        pm = Prophet(daily_seasonality=True, weekly_seasonality=True, yearly_seasonality=True)
        pm.fit(dfp)
        fut = pm.make_future_dataframe(periods=H, freq="h")
        fc["Prophet"] = pm.predict(fut).set_index("ds")["yhat"].iloc[-H:].values
        feat = compute_features(train).dropna()
        xgb = XGBRegressor(n_estimators=400, max_depth=8, learning_rate=0.05,
                           subsample=0.9, colsample_bytree=0.9, n_jobs=-1, random_state=42)
        xgb.fit(feat[FEATURES], feat["y"])
        fc["XGBoost"] = xgb_recursive(xgb, train, test.index)
        fc["LSTM"] = lstm_forecast(net, train, H, mu, sd, win)
        for m in models:
            per[m]["mape"].append(mape(test, fc[m]))
            per[m]["rmse"].append(rmse(test, fc[m]))
        if oi == len(origins) - 1:
            last_preds = {"index": test.index, "actual": test.values, **fc, "xgb_model": xgb}

    # aggregate
    snaive_mae = np.mean([per["Seasonal-Naive"]["rmse"][i] for i in range(N_ORIGINS)])
    results = {}
    for m in models:
        results[m] = {
            "MAPE_mean": round(float(np.mean(per[m]["mape"])), 2),
            "MAPE_std": round(float(np.std(per[m]["mape"])), 2),
            "RMSE_mean": round(float(np.mean(per[m]["rmse"])), 1),
            "skill_vs_naive": round(float(np.mean(per[m]["rmse"]) / snaive_mae), 3),  # <1 = better than naive
        }
        print(f"   {m:15} MAPE {results[m]['MAPE_mean']}% +/- {results[m]['MAPE_std']}  "
              f"skill_vs_naive={results[m]['skill_vs_naive']}")

    # ---------- plots ----------
    plt.figure(figsize=(7, 4))
    names = list(results.keys())
    means = [results[m]["MAPE_mean"] for m in names]
    stds = [results[m]["MAPE_std"] for m in names]
    plt.bar(names, means, yerr=stds, capsize=4, color="#1F3B63")
    plt.ylabel("MAPE % (mean ± std over 4 origins)"); plt.title("Rolling-origin backtest — MAPE")
    plt.xticks(rotation=20); plt.tight_layout(); plt.savefig(f"{OUT}/backtest_mape.png", dpi=120); plt.close()

    lp = last_preds
    plt.figure(figsize=(11, 5))
    plt.plot(lp["index"], lp["actual"], "k-", lw=2, label="Actual")
    for m in models:
        plt.plot(lp["index"], lp[m], "--", alpha=0.8, label=f"{m} ({results[m]['MAPE_mean']}%)")
    plt.title("Example 72-hour forecast (last backtest origin)"); plt.ylabel("MW"); plt.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(f"{OUT}/forecast_72h.png", dpi=120); plt.close()

    imp = pd.Series(lp["xgb_model"].feature_importances_, index=FEATURES).sort_values().tail(12)
    plt.figure(figsize=(7, 5)); imp.plot(kind="barh")
    plt.title("XGBoost feature importance (top 12)"); plt.tight_layout()
    plt.savefig(f"{OUT}/feature_importance.png", dpi=120); plt.close()

    best = min(results, key=lambda k: results[k]["MAPE_mean"])
    summary = {"dataset": {"points": len(y), "years": round(len(y)/8760, 1)},
               "backtest": {"horizon_hours": H, "n_origins": N_ORIGINS, "num_features": len(FEATURES)},
               "results": results, "best_model": best}
    with open(f"{OUT}/metrics.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\n===== SUMMARY =====")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
