"""Build site/index.html (interactive, self-contained) from equity.csv + data/. Run after backtest.py."""
import json, os
import pandas as pd
import backtest as bt
from strategy import STRATEGIES

E = pd.read_csv("equity.csv", index_col=0, parse_dates=True).dropna(how="all")
src = open("equity.meta").read().strip() if os.path.exists("equity.meta") else "synthetic"
LEV, BORROW = 1.25, 0.015  # recommended: BAA-aggressive, 4 tranches, 1.25x exposure, borrow at BIL+1.5%
_bd = bt.synthetic() if src == "synthetic" else bt.load(["BIL"])
_bil = bt.total_return(pd.DataFrame({"BIL": _bd["BIL"]["close"]}), None if src == "synthetic" else bt.load_divs())["BIL"]
rf = _bil.pct_change().reindex(E.index).fillna(0)
if "baa_agg_t" in E:
    r = E["baa_agg_t"].pct_change().fillna(0)
    E.insert(0, "baa_lev", (1 + LEV * r - (LEV - 1) * (rf + BORROW / 252)).cumprod() * E["baa_agg_t"].iloc[0])
    ret = lambda c: E[c].pct_change().fillna(0)
    E.insert(0, "prev", (1 + 0.5 * ret("baa_lev") + 0.5 * ret("gtaa6")).cumprod() * E["gtaa6"].iloc[0])  # previous bot
    if "static" in E:  # the bot (bot_signal.SLEEVES x TOTAL_LEV), daily-rebalanced approximation of the sleeves
        mix = (ret("baa_lev") + ret("gtaa6") + ret("static")) / 3
        E.insert(0, "blend", (1 + 1.25 * mix - 0.25 * (rf + BORROW / 252)).cumprod() * E["gtaa6"].iloc[0])
E = E[[c for c in ("blend", "prev", "static", "SPY") if c in E]].ffill().bfill()

# Monthly + calendar-year returns per series
mon = {}
for c in E:
    s = E[c]; m = pd.concat([s.iloc[[0]], s.resample("ME").last()]); m = m[~m.index.duplicated()]
    y = pd.concat([s.iloc[[0]], s.resample("YE").last()]); y = y[~y.index.duplicated()]
    r, yr = m.pct_change().iloc[1:], y.pct_change().iloc[1:]
    rows = {}
    for d, v in r.items(): rows.setdefault(d.year, [None] * 12)[d.month - 1] = round(float(v), 5)
    mon[c] = [{"y": k, "m": v, "t": round(float(yr[yr.index.year == k].iloc[0]), 5)} for k, v in sorted(rows.items(), reverse=True)]

# Current signal + recent month-end allocations for the recommended strategy
alloc = hist = None
try:
    import bot_signal as bs
    sig = bs.load_signals(); idx = sig.index
    me = idx[:-1][idx.month[:-1] != idx.month[1:]]
    W = lambda d: [[k, round(v, 4)] for k, v in bs.targets(sig, d).items() if abs(v) > 1e-6]
    alloc = {"date": f"{idx[-1]:%Y-%m-%d}", "w": W(idx[-1])}
    hist = [{"date": f"{d:%Y-%m-%d}", "w": W(d)} for d in me[-12:][::-1]]
except Exception as ex:
    print("allocation skipped:", ex)

D = {"src": src, "dates": [f"{d:%Y-%m-%d}" for d in E.index],
     "series": {c: [round(float(v), 2) for v in E[c]] for c in E}, "mon": mon, "alloc": alloc, "hist": hist,
     "cash": "BIL", "lev": LEV}
if os.environ.get("EMBED_PAPER") and os.path.exists("site/paper.json"):  # GitHub build: page is encrypted as one file
    D["paper"] = json.load(open("site/paper.json"))
tpl = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard_template.html"), encoding="utf-8").read()
os.makedirs("site", exist_ok=True)
open("site/index.html", "w", encoding="utf-8").write(tpl.replace("__DATA__", json.dumps(D, separators=(",", ":"))))
print("wrote site/index.html")
