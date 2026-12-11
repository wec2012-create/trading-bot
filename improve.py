"""Pre-registered improvement test (fixed candidate list, no parameter search).
Accept a candidate only if Sharpe beats the current bot in >= 4 of 5 windows.
python improve.py   (needs equity.csv from `backtest.py --tranches 4`)"""
import pandas as pd
import backtest as bt

E = pd.read_csv("equity.csv", index_col=0, parse_dates=True); R = E.pct_change().dropna()
syms = ["SPY", "IEF", "GLD", "BIL", "TLT"]; d = bt.load(syms)
TR = bt.total_return(pd.DataFrame({s: d[s]["close"] for s in syms}), bt.load_divs()).pct_change().reindex(R.index).fillna(0)
rf = TR.BIL


def lev(r, L, spread=0.015): return L * r - (L - 1) * (rf + spread / 252)


baa_lev = lev(R.baa_agg_t, 1.25)
bot = 0.5 * baa_lev + 0.5 * R.gtaa6
static = 0.4 * TR.SPY + 0.4 * TR.IEF + 0.2 * TR.GLD          # fixed balanced sleeve, rebalanced (daily approx)
taa_all = R[["gtaa6_t", "baa_bal_t", "baa_agg_t", "vaa_t", "gem_t", "trend"]].mean(axis=1)


def invvol(cols, look=63):  # risk-parity across sleeves: weights ∝ 1/trailing vol, set monthly, 1-day lag
    X = pd.concat(cols, axis=1); iv = 1 / X.rolling(look).std()
    w = (iv.div(iv.sum(axis=1), axis=0)).resample("ME").last().reindex(X.index).ffill().shift(1).fillna(1 / X.shape[1])
    return (X * w).sum(axis=1)


C = {
    "A current bot (50/50)": bot,
    "B 1/3 BAAx1.25 + 1/3 GTAA + 1/3 static": (baa_lev + R.gtaa6 + static) / 3,
    "C  = B at 1.25x": lev((baa_lev + R.gtaa6 + static) / 3, 1.25),
    "D inv-vol(BAA_t, GTAA, static)": invvol([R.baa_agg_t, R.gtaa6, static]),
    "E  = D at 1.5x": lev(invvol([R.baa_agg_t, R.gtaa6, static]), 1.5),
    "F all TAA ensemble at 1.25x": lev(taa_all, 1.25),
    "static 40/40/20 alone": static, "SPY": TR.SPY,
}
end = R.index[-1]
W = {"FULL": (None, None), "08-16": (None, "2016-12-31"), "17-26": ("2017-01-01", None),
     "5Y": (end - pd.DateOffset(years=5), None), "3Y": (end - pd.DateOffset(years=3), None)}


def st(r):
    e = (1 + r).cumprod(); yr = (1 + r).groupby(r.index.year).prod() - 1
    return e.iloc[-1] ** (252 / len(r)) - 1, r.mean() / r.std() * 252**.5, (e / e.cummax() - 1).min(), yr.min()


rows = {}
for k, r in C.items():
    for w, (a, b) in W.items():
        c, s, dd, wy = st(r.loc[a:b]); rows.setdefault(k, {})[f"{w} CAGR"] = c; rows[k][f"{w} Sh"] = s
        if w == "FULL": rows[k]["MaxDD"] = dd; rows[k]["WorstYr"] = wy
df = pd.DataFrame(rows).T
base = df.loc["A current bot (50/50)"]
df["Sh wins"] = [sum(df.loc[k, f"{w} Sh"] > base[f"{w} Sh"] for w in W) for k in df.index]
pd.set_option("display.width", 250)
print(df.to_string(float_format=lambda x: f"{x:.3f}"))
print("\ncorr(bot, static) =", round(bot.corr(static), 2))
