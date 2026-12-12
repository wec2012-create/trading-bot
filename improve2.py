"""Round 2 pre-registered improvement test for the bot (v5 = current). Candidates fixed before running.
Fair comparison: every candidate is levered to the SAME volatility as v5 (borrow at T-bill + 1.5%), so
Sharpe decides return. Accept only if Sharpe beats v5 in >= 5 of 6 windows (incl. 3Y and 5Y).
python improve2.py"""
import numpy as np
import pandas as pd
import backtest as bt

E = pd.read_csv("equity.csv", index_col=0, parse_dates=True); R = E.pct_change().dropna()
d = bt.load(["BIL"]); rf = bt.total_return(pd.DataFrame({"BIL": d["BIL"]["close"]}), bt.load_divs())["BIL"].pct_change().reindex(R.index).fillna(0)
lev = lambda r, L: L * r - (L - 1) * (rf + 0.015 / 252) if L >= 1 else L * r + (1 - L) * rf
baa = lev(R.baa_agg_t, 1.25)


def invvol(cols, look=63):
    X = pd.concat(cols, axis=1); iv = 1 / X.rolling(look).std()
    w = iv.div(iv.sum(axis=1), axis=0).resample("ME").last().reindex(X.index).ffill().shift(1).fillna(1 / X.shape[1])
    return (X * w).sum(axis=1)


base = {"v5 current": (baa + R.gtaa6 + R.static) / 3,
        "a +trend sleeve (1/4 each)": (baa + R.gtaa6 + R.static + R.trend) / 4,
        "b risk-weighted 3 sleeves": invvol([R.baa_agg_t, R.gtaa6, R.static]),
        "c risk-weighted 4 sleeves (+trend)": invvol([R.baa_agg_t, R.gtaa6, R.static, R.trend]),
        "d +trend, BAA balanced instead of aggressive": (lev(R.baa_bal_t, 1.25) + R.gtaa6 + R.static + R.trend) / 4}
v5 = lev(base["v5 current"], 1.25); target_vol = v5.std()
C = {}
for k, r in base.items():
    L = 1.25 if k == "v5 current" else target_vol / r.std()
    C[f"{k} @{L:.2f}x"] = lev(r, L)
end = R.index[-1]
W = {"FULL": (None, None), "08-16": (None, "2016-12-31"), "17-26": ("2017-01-01", None),
     "10Y": (end - pd.DateOffset(years=10), None), "5Y": (end - pd.DateOffset(years=5), None),
     "3Y": (end - pd.DateOffset(years=3), None)}
rows = {}
for k, r in C.items():
    for w, (a, b) in W.items():
        x = r.loc[a:b]; e = (1 + x).cumprod()
        rows.setdefault(k, {})[f"{w} CAGR"] = e.iloc[-1] ** (252 / len(x)) - 1; rows[k][f"{w} Sh"] = x.mean() / x.std() * 252**.5
    e = (1 + r).cumprod(); rows[k]["MaxDD"] = (e / e.cummax() - 1).min()
    rows[k]["WorstYr"] = ((1 + r).groupby(r.index.year).prod() - 1).min()
df = pd.DataFrame(rows).T; b0 = df.iloc[0]
df["Sh wins"] = [sum(df.loc[k, f"{w} Sh"] > b0[f"{w} Sh"] + 1e-9 for w in W) for k in df.index]
pd.set_option("display.width", 260)
print(df.to_string(float_format=lambda v: f"{v:.3f}"))
print("\ncorr(trend, v5 mix) =", round(R.trend.corr(base["v5 current"]), 2))
