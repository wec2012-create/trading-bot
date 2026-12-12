"""python orbbot/backtest.py  -> prints the user's rules, split in-sample (2016-21) / out-of-sample (2022-26)."""
import os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
import strategy as S
b, ratio, rel, fomc = S.load()
days = pd.DatetimeIndex(sorted(b.day.unique()))
IS, OOS = days[days < "2022-01-01"], days[days >= "2022-01-01"]
VAR = {"user rules": {}} if len(sys.argv) < 2 else eval(sys.argv[1])
rows = []
for name, kw in VAR.items():
    t = S.run(b, ratio, rel, fomc, **kw)
    for lab, dd in [("ALL", days), ("IS 16-21", IS), ("OOS 22-26", OOS)]:
        tt = t[t.day.isin(dd)] if len(t) else t
        rows.append({"variant": name, **S.stats(tt, dd, lab)})
    if name == "user rules":
        t.to_csv("data/orb/trades_user.csv", index=False)
        t[["day", "side", "pnl", "skip", "why"]].to_csv("orb_backtest.csv", index=False)  # committed; used by the dashboard
print(pd.DataFrame(rows).to_string(index=False))
