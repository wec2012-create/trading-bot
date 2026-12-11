"""Fixed-leverage test on the smoothest strategies (borrow at BIL + 1.5%/yr). Run after optimize.py."""
import pandas as pd
import backtest as bt

C = pd.read_csv("optimize_returns.csv", index_col=0, parse_dates=True)
bil = bt.total_return(pd.DataFrame({"BIL": bt.load(["BIL"])["BIL"]["close"]}), bt.load_divs())["BIL"]
rf = bil.pct_change().reindex(C.index).fillna(0)


def stats(r):
    e = (1 + r).cumprod(); yr = (1 + r).groupby(r.index.year).prod() - 1; x = r - rf.loc[r.index]
    return dict(CAGR=e.iloc[-1] ** (252 / len(r)) - 1, Sharpe=r.mean() / r.std() * 252**.5,
                SharpeXS=x.mean() / x.std() * 252**.5, MaxDD=(e / e.cummax() - 1).min(),
                WorstYr=yr.min(), PosYrs=(yr > 0).mean())


out = {}
for k in ["baa_bal_t", "baa_agg_t", "ENS all tranched+trend"]:
    for L in (1.0, 1.25, 1.5):
        r = L * C[k] - (L - 1) * (rf + 0.015 / 252)
        for lbl, (a, b) in {"FULL": (None, None), "08-16": (None, "2016-12-31"), "17-26": ("2017-01-01", None)}.items():
            out[(f"{k} x{L}", lbl)] = stats(r.loc[a:b])
print(pd.DataFrame(out).T.to_string(float_format=lambda x: f"{x:.3f}"))
