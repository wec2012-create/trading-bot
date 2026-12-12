"""python cryptobot/backtest.py -> crypto_equity.csv"""
import os, sys
import pandas as pd, yfinance as yf
sys.path.insert(0, os.path.dirname(__file__))
import strategy as cs
os.makedirs("data/crypto", exist_ok=True)
px = {}
for c, tk in cs.COINS.items():
    d = yf.Ticker(tk).history(period="max")["Close"]; d.index = d.index.tz_localize(None).normalize()
    d.to_frame("close").to_parquet(f"data/crypto/{c}.parquet"); px[c] = d
px = pd.DataFrame(px).sort_index()
irx = yf.Ticker("^IRX").history(period="max")["Close"]; irx.index = irx.index.tz_localize(None).normalize()
rf = (irx.reindex(px.index).ffill() / 100 / 365).fillna(0)
h = cs.hold(cs.target_weights(px))
start = h.sum(axis=1).gt(0).idxmax()
R = pd.DataFrame({"crypto_bot": cs.simulate(h, px, rf), "BTC_hold": px.BTC.pct_change(fill_method=None)}).loc[start:].fillna(0)
E = (1 + R).cumprod() * 100_000; E.index.name = "date"; E.to_csv("crypto_equity.csv")
end = R.index[-1]
W = {"FULL": None, "15-20": ("2015", "2020"), "21-26": ("2021", None), "5Y": 5, "3Y": 3, "1Y": 1}
for k in R:
    out = []
    for n, s in W.items():
        x = R[k] if s is None else R[k].loc[s[0]:s[1]] if isinstance(s, tuple) else R[k].loc[end - pd.DateOffset(years=s):]
        xs = x - rf.loc[x.index]; cagr = (1 + x).prod() ** (365 / len(x)) - 1
        out.append(f"{n} {cagr:6.1%} Sh {xs.mean() / xs.std() * 365 ** .5:4.2f}")
    eq = (1 + R[k]).cumprod()
    print(f"{k:10} " + " | ".join(out) + f" | MaxDD {(eq / eq.cummax() - 1).min():.0%} Vol {R[k].std() * 365 ** .5:.0%}")
print("start", start.date(), "avg invested", f"{h.loc[start:].sum(axis=1).mean():.0%}", "trades/yr",
      round((h.diff().abs().sum(axis=1) > 0).loc[start:].sum() / (len(R) / 365), 1))
