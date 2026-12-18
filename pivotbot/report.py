"""Backtest numbers for the site -> pivot_stats.json. python pivotbot/report.py <folder with QQQ_ext5m.parquet from fetch.py>
QQQ bars are scaled to NQ points with the previous day's NQ/QQQ price ratio (data/orb/daily.parquet). Also runs the same rules on the
last ~60 days of real NQ futures bars (Yahoo NQ=F) to show how close the stand-in is."""
import json, os, sys
import numpy as np, pandas as pd, yfinance as yf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import strategy as S

q = pd.read_parquet(sys.argv[1] + "/QQQ_ext5m.parquet"); d = pd.read_parquet("data/orb/daily.parquet"); k = (d.NQ / d.QQQ).shift(1)
day = q.index.tz_convert("America/New_York").tz_localize(None).normalize(); b = q[["o", "h", "l", "c"]].mul(k.reindex(day, method="ffill").to_numpy(), axis=0).dropna()
sd = lambda ts: (pd.DatetimeIndex(ts).tz_convert("America/New_York") + pd.Timedelta(hours=6)).tz_localize(None).normalize()  # CME session date (starts 6 pm ET)
V = [("main", "As written (the bot)", {}), ("norev", "No reversing", {"reverse": False}), ("run", "No target: whole trade trails", {"exit": "run"}), ("one", "All out at the first target", {"exit": "one"}), ("free", "As written, no costs", {"comm": 0, "slip": 0})]
R = {}
for key, _, kw in V: R[key] = S.run(b, **kw)[0]
days = pd.DatetimeIndex(sorted(set(sd(b.index)))); wk = days[days.to_series().dt.day_of_week.diff().fillna(-1).lt(0).to_numpy() | (days == days[-1])]  # last session of each week
cum = {key: T.pnl.groupby(sd(T.to)).sum().reindex(days, fill_value=0).cumsum() for key, T in R.items()}
last = days[-1] - pd.DateOffset(years=1)
per = lambda T, a=pd.Timestamp(0), z=pd.Timestamp("2100-01-01"): float(T[(sd(T.to) >= a) & (sd(T.to) <= z)].pnl.sum())
dd = lambda c: float((c - np.maximum.accumulate(np.r_[0, c.to_numpy()])[1:]).min())
rows = [[lab, len(R[key]), round(float((R[key].pnl > 0).mean()), 3), round(float(R[key].pnl.mean()), 2), round(per(R[key], z=pd.Timestamp("2019-12-31"))), round(per(R[key], pd.Timestamp("2020-01-01"))), round(per(R[key], last)), round(per(R[key])), round(dd(cum[key]))] for key, lab, _ in V]
M = R["main"].copy(); M["day"] = sd(M.to); M["s"] = S.session(pd.DatetimeIndex(M.ti))
grp = lambda g: [[n, len(f), round(float((f.pnl > 0).mean()), 3), round(float(f.pnl.mean()), 2), round(float(f.pnl.sum()))] for n, f in g]
why = M.why.where(M.why == "reverse", np.where(M.hit, "runner", "stop"))
nq = yf.download("NQ=F", period="60d", interval="5m", prepost=True, progress=False); nq.columns = [c[0].lower()[0] for c in nq.columns]; nq = nq[["o", "h", "l", "c"]]; nq.index = nq.index.tz_convert("UTC")
nq = nq[nq.index <= b.index[-1]]; bp = b[b.index >= nq.index[0]]; r1, r2 = S.run(nq)[0], S.run(bp)[0]
hm = lambda ts: pd.Timestamp(ts).tz_convert("America/New_York").strftime("%Y-%m-%d %H:%M")
X = M[M.day >= "2026-01-01"]
out = {"start": f"{days[0]:%Y-%m-%d}", "asof": f"{days[-1]:%Y-%m-%d}", "dates": [f"{x:%Y-%m-%d}" for x in wk], "series": {key: [round(float(cum[key][x])) for x in wk] for key in cum}, "names": {key: lab for key, lab, _ in V},
       "rows": rows, "years": [[int(y), len(f), round(float((f.pnl > 0).mean()), 3), round(float(f.pnl.sum()))] for y, f in M.groupby(M.day.dt.year)],
       "groups": [["By session (New York time, entry)", "Session", grp(M.groupby("s"))], ["By how the trade ended", "Ending", grp(M.groupby(why.map({"stop": "Stopped before the first target", "runner": "First target hit, runner stopped", "reverse": "Closed by an opposite fill"})))]],
       "check": {"from": f"{nq.index[0]:%Y-%m-%d}", "to": f"{nq.index[-1]:%Y-%m-%d}", "nq": [len(r1), round(float(r1.pnl.sum()))], "proxy": [len(r2), round(float(r2.pnl.sum()))]},
       "kpi": {"n": len(M), "win": round(float((M.pnl > 0).mean()), 3), "avg": round(float(M.pnl.mean()), 2), "gross": round(float(M.gross.mean()), 2), "pts": round(float(M.pts.mean()), 1), "perday": round(len(M) / len(days), 1), "capped": round(float(M.capped.mean()), 3), "risk": round(float(M.risk.median()), 1)},
       "tcols": ["Exit (session day)", "In (New York time)", "Out", "Side", "Entry", "Exit price", "Stop distance (pts)", "Ending", "Points (avg of 2)", "Profit after costs"], "tnote": f"all {len(X):,} trades of 2026",
       "trades": [[f"{t.day:%Y-%m-%d}", hm(t.ti), hm(t.to), "Long" if t.dir > 0 else "Short", round(t.entry, 2), round(t.exit, 2), round(t.risk, 2), w, round(t.pts, 2), round(t.pnl, 2)] for t, w in zip(X.itertuples(), why[X.index].map({"stop": "stop", "runner": "runner stop", "reverse": "reversed"}))]}
json.dump(out, open("pivot_stats.json", "w"), separators=(",", ":")); print(json.dumps({k: out[k] for k in ("rows", "years", "groups", "check", "kpi")}))
