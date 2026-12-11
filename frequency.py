"""Does trading more often help? Compares the bot built from monthly vs weekly-tranched vs fully-weekly sleeves.
Weekly = every sleeve re-evaluated and rebalanced on the last trading day of each week (same costs, 2% band).
python frequency.py"""
import pandas as pd
import backtest as bt
from strategy import STRATEGIES, ALL_SYMBOLS

data = bt.load(ALL_SYMBOLS); divs = bt.load_divs()
E = pd.read_csv("equity.csv", index_col=0, parse_dates=True)
R = E.pct_change()
for n in ("baa_agg", "gtaa6", "static"):
    e, ntr = bt.run(STRATEGIES[n], data, divs, freq="W"); R[n + "_w"] = e.pct_change(); print(n, "weekly trades:", ntr)
R = R.dropna()
bil = bt.total_return(pd.DataFrame({"BIL": data["BIL"]["close"]}), divs)["BIL"]; rf = bil.pct_change().reindex(R.index).fillna(0)


def bot(baa, gtaa, static):
    mix = ((1.25 * R[baa] - 0.25 * (rf + .015 / 252)) + R[gtaa] + R[static]) / 3
    return 1.25 * mix - 0.25 * (rf + .015 / 252)


C = {"current: monthly (BAA in 4 weekly tranches)": bot("baa_agg_t", "gtaa6", "static"),
     "all sleeves monthly, no tranches": bot("baa_agg", "gtaa6", "static"),
     "all sleeves in 4 weekly tranches": bot("baa_agg_t", "gtaa6_t", "static_t"),
     "all sleeves fully WEEKLY": bot("baa_agg_w", "gtaa6_w", "static_w")}
end = R.index[-1]
W = {"FULL": (None, None), "08-16": (None, "2016-12-31"), "17-26": ("2017-01-01", None),
     "5Y": (end - pd.DateOffset(years=5), None), "3Y": (end - pd.DateOffset(years=3), None)}
rows = {}
for k, r in C.items():
    for w, (a, b) in W.items():
        x = r.loc[a:b]; e = (1 + x).cumprod()
        rows.setdefault(k, {})[f"{w} CAGR"] = e.iloc[-1] ** (252 / len(x)) - 1
        rows[k][f"{w} Sh"] = x.mean() / x.std() * 252**.5
    rows[k]["MaxDD"] = ((1 + r).cumprod() / (1 + r).cumprod().cummax() - 1).min()
pd.set_option("display.width", 250)
print(pd.DataFrame(rows).T.to_string(float_format=lambda v: f"{v:.3f}"))
