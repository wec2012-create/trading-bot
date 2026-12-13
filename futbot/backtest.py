"""Backtest the futures bot and its two sleeves. Writes futures_equity.csv. python futbot/backtest.py"""
import os, sys
import pandas as pd
import yfinance as yf
sys.path.insert(0, os.path.dirname(__file__))
import strategy as fs

px = fs.load(); r, nbad = fs.returns(px)
if os.path.exists("data/fut/IRX.parquet"):
    irx = pd.read_parquet("data/fut/IRX.parquet")["close"]
else:
    irx = yf.Ticker("^IRX").history(period="max")["Close"]; irx.index = irx.index.tz_localize(None).normalize()
    irx.to_frame("close").to_parquet("data/fut/IRX.parquet")
rf = (irx.reindex(r.index).ffill() / 100 / 252).fillna(0)

w, a, b = fs.target_weights(r)
start = w.abs().sum(axis=1).gt(0).idxmax() + pd.Timedelta(days=90)
curves = {}
for k, ww in {"fut_v2": w, "fut_trend": a, "fut_rp": b}.items():
    curves[k] = fs.simulate(fs.weekly_hold(ww), r, rf).loc[start:]
curves["ES_hold"] = (r["ES"].fillna(0) + rf).loc[start:]  # S&P futures buy & hold (+T-bills on collateral)
R = pd.DataFrame(curves)
E = (1 + R).cumprod() * 100_000; E["tbill"] = (1 + rf.loc[R.index]).cumprod() * 100_000
E.index.name = "date"; E.to_csv("futbot_equity.csv")

end = R.index[-1]
W = {"FULL": (None, None), "01-13": (None, "2013-12-31"), "14-26": ("2014-01-01", None),
     "10Y": (end - pd.DateOffset(years=10), None), "5Y": (end - pd.DateOffset(years=5), None),
     "3Y": (end - pd.DateOffset(years=3), None), "1Y": (end - pd.DateOffset(years=1), None)}
rows = {}
for k in R:
    for n, (s, e) in W.items():
        x = R[k].loc[s:e]; xs = x - rf.loc[x.index]; eq = (1 + x).cumprod()
        rows.setdefault(k, {})[f"{n} CAGR"] = eq.iloc[-1] ** (252 / len(x)) - 1
        rows[k][f"{n} Sh"] = xs.mean() / xs.std() * 252**.5
    eq = (1 + R[k]).cumprod(); rows[k]["MaxDD"] = (eq / eq.cummax() - 1).min()
    rows[k]["Vol"] = R[k].std() * 252**.5
pd.set_option("display.width", 300)
print(f"start {start:%Y-%m-%d}, roll/bad-print days filtered: {nbad}; Sharpe = excess over T-bills")
print(pd.DataFrame(rows).T.to_string(float_format=lambda v: f"{v:.2f}"))
print("corr trend vs rp:", round(R.fut_trend.corr(R.fut_rp), 2))
yr = (1 + R).groupby(R.index.year).prod() - 1
print(yr.round(3).to_string())
