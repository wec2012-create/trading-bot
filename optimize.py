"""Compare every strategy in equity.csv plus PRE-SPECIFIED ensembles, on the full period and
on two halves (2008-2016 / 2017-2026), to check results aren't a one-period fluke.
Ensembles = daily-rebalanced equal blends of the return streams. python optimize.py"""
import numpy as np, pandas as pd
import backtest as bt

E = pd.read_csv("equity.csv", index_col=0, parse_dates=True)
R = E.pct_change().dropna()
bil = bt.total_return(pd.DataFrame({"BIL": bt.load(["BIL"])["BIL"]["close"]}), bt.load_divs())["BIL"]
rf = bil.pct_change().reindex(R.index).fillna(0)


def stats(r):
    e = (1 + r).cumprod(); yrs = len(r) / 252; yr = (1 + r).groupby(r.index.year).prod() - 1
    x = r - rf.loc[r.index]
    return dict(CAGR=e.iloc[-1] ** (1 / yrs) - 1, Vol=r.std() * 252**.5, Sharpe=r.mean() / r.std() * 252**.5,
                SharpeXS=x.mean() / x.std() * 252**.5, MaxDD=(e / e.cummax() - 1).min(),
                WorstYr=yr.min(), PosYrs=(yr > 0).mean(), Worst12m=e.pct_change(252).min())


C = {k: R[k] for k in R if k != "SPY"}
T = [k for k in R if k.endswith("_t")]
if {"gtaa6_t", "baa_bal_t"} <= set(R): C["ENS gtaa6+baa_bal"] = R[["gtaa6_t", "baa_bal_t"]].mean(axis=1)
if T: C["ENS all tranched+trend"] = R[T + ["trend"]].mean(axis=1)
C["SPY"] = R.SPY
pd.DataFrame(C).to_csv("optimize_returns.csv")
for lbl, (a, b) in {"FULL": (None, None), "2008-2016": (None, "2016-12-31"), "2017-2026": ("2017-01-01", None)}.items():
    df = pd.DataFrame({k: stats(v.loc[a:b]) for k, v in C.items()}).T.sort_values("Sharpe", ascending=False)
    print(f"\n== {lbl} ==\n" + df.to_string(float_format=lambda x: f"{x:.3f}"))
print("\nCorrelation of daily returns:\n" + pd.DataFrame(C).corr().round(2).to_string())
