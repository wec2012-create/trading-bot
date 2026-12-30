"""Backtest numbers for the site -> ctrend_stats.json. python fattail/report.py <allpairs.parquet> <irx.parquet> (same as improve.py)"""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import crypto as C
U = pd.read_parquet(sys.argv[1]); PA, QV = C.clean(U["c"], U["qv"]); p = PA[C.COINS].dropna(how="all"); RATE = pd.read_parquet(sys.argv[2]).iloc[:, 0]
IMP = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "improve.json"))); FIN = IMP["final"]; SPLIT = pd.Timestamp("2023-01-01")
PREV = {"risk": 0.01}  # the version before this update: rounds 1-3 on the 8 hand-picked coins
run = lambda q, **kw: C.sim(PA, qv=QV, rate=RATE, **kw) if kw.get("top") else C.sim(q, rate=RATE, **kw)
E, T, O = run(p, **FIN); B, TB, _ = C.sim(p); PV, TP, _ = C.sim(p, **PREV)
# holding benchmark: equal weight in the same top-8-by-volume coins the bot may buy each day, rebalanced daily
top = (QV.rolling(30, min_periods=30).mean().shift(1).rank(axis=1, ascending=False) <= FIN.get("top", 99)).reindex(E.index)
rr = PA.pct_change(fill_method=None).reindex(E.index).where(top); hold = 1e5 * (1 + rr.mean(axis=1).fillna(0)).cumprod()
btc = 1e5 * p.BTC.reindex(E.index) / p.BTC.reindex(E.index).iloc[0]
S = {"bot": E, "prev": PV, "base": B, "hold": hold, "btc": btc}
# fresh check: the earlier rules on coins they never saw: the 8 most-traded each day, leaving out the hand-picked 8
# coins Alpaca sold on 2026-12-26 (for a real-money version through Alpaca); POL was MATIC until 2024
ALP = [c for c in ["BTC", "ETH", "XRP", "LTC", "ADA", "LINK", "DOGE", "SOL", "AVAX", "DOT", "BCH", "UNI", "FIL", "XTZ", "BAT", "MATIC", "POL", "AAVE", "CRV", "LDO", "GRT", "SUSHI", "YFI", "SHIB", "PEPE", "ARB", "ONDO", "RENDER", "WIF", "BONK", "TRUMP", "HYPE", "SKY"] if c in PA.columns]
AE, AT, _ = C.sim(PA[ALP], qv=QV[ALP], rate=RATE, **FIN)
NEWC = [c for c in PA.columns if c not in C.COINS]; FE, FT, _ = C.sim(PA[NEWC], qv=QV[NEWC], top=8, **PREV); FE = FE[FE.index >= "2019-01-01"]


def st(e):
    r = e.pct_change().dropna(); y = (e.index[-1] - e.index[0]).days / 365.25
    return {"cagr": round(float((e.iloc[-1] / e.iloc[0]) ** (1 / y) - 1), 4), "dd": round(float((e / e.cummax() - 1).min()), 4), "sh": round(float(r.mean() / r.std() * 365 ** .5), 2), "end": round(float(e.iloc[-1] / e.iloc[0] * 1e5))}


win = lambda e: {"all": st(e), "train": st(e[e.index < SPLIT]), "test": st(e[e.index >= SPLIT - pd.Timedelta(days=1)]), "1y": st(e[e.index >= e.index[-1] - pd.DateOffset(years=1)])}
yr = lambda e: (lambda g: g / g.shift(1).fillna(1e5) - 1)(e.groupby(e.index.year).last())
bk = [(-99, -1, "Stopped out: lost about 1R (fees and gaps add a little)"), (-1, 0, "Small loss"), (0, 1, "Small win"), (1, 5, "1–5R"), (5, 10, "5–10R"), (10, 20, "10–20R"), (20, 999, "20R or more")]
w = T.iloc[::-1]
out = {"start": f"{E.index[0]:%Y-%m-%d}", "asof": f"{E.index[-1]:%Y-%m-%d}", "split": "2023-01-01", "final": FIN,
       "dates": [f"{d:%Y-%m-%d}" for d in E.index[::3]] + [f"{E.index[-1]:%Y-%m-%d}"], "series": {k: [round(float(v), 1) for v in list(s.iloc[::3]) + [s.iloc[-1]]] for k, s in S.items()},
       "rows": [[n, win(S[k])] for k, n in (("bot", "The bot (now: top 8 coins by volume)"), ("prev", "Before this update: 8 hand-picked coins"), ("base", "Original Turtle rules"), ("hold", "Holding the same top 8 coins"), ("btc", "Holding Bitcoin"))],
       "years": [[int(y), *(round(float(yr(S[k])[y]), 4) for k in ("bot", "prev", "base", "hold", "btc"))] for y in sorted(set(E.index.year))],
       "kpi": {"n": len(T), "win": round(float((T.R > 0).mean()), 3), "r10": int((T.R >= 10).sum()), "r20": int((T.R >= 20).sum()), "max": round(float(T.R.max()), 1), "min": round(float(T.R.min()), 1), "minrow": [f"{T.loc[T.R.idxmin(), 'out']:%Y-%m-%d}", T.loc[T.R.idxmin(), "coin"], round(float(T.pl.min()))], "avgR": round(float(T.R.mean()), 2), "days_w": round(float(T[T.R > 0].days.mean())), "days_l": round(float(T[T.R <= 0].days.mean())),
               "top10": round(float(T.pl.nlargest(10).sum() / T.pl.sum()), 2), "peryear": round(len(T) / ((E.index[-1] - E.index[0]).days / 365.25), 1), "yr10": round(float((T.R >= 10).sum() / ((E.index[-1] - E.index[0]).days / 365.25)), 1)},
       "buckets": [[lab, int(((T.R > a) & (T.R <= b)).sum()), round(float(T[(T.R > a) & (T.R <= b)].pl.sum()))] for a, b, lab in bk],
       "coins": [[c, len(f), round(float((f.R > 0).mean()), 3), round(float(f.R.max()), 1), round(float(f.pl.sum()))] for c, f in T.groupby("coin")],
       "big": [[f"{t.in_:%Y-%m-%d}", f"{t.out:%Y-%m-%d}", t.coin, round(t.pin, 6), round(t.pout, 6), int(t.days), round(t.R, 1), round(t.pl)] for t in T.rename(columns={"in": "in_"}).nlargest(15, "R").itertuples()],
       "improve": IMP["rounds"], "r56": IMP.get("r56"), "base_score": IMP["base"], "coinlist": IMP["coinlist"], "universe": int(PA.shape[1]), "cashstep": IMP["cash"], "alpaca": {**win(AE)["all"], "test": win(AE)["test"], "n": len(AT), "coins": len(ALP)}, "weekly": {"dates": [f"{d:%Y-%m-%d}" for d in E.resample("W-FRI").last().index], "bot": [round(float(v), 1) for v in E.resample("W-FRI").last()]},
       "fresh": {**st(FE), "n": len(FT), "coins": len(NEWC), "r10": int((FT.R >= 10).sum()), "from": f"{FE.index[0]:%Y-%m-%d}"}, "cmp": {"lt2": [int((TP.R < -2).sum()), int((T.R < -2).sum())], "min": [round(float(TP.R.min()), 1), round(float(T.R.min()), 1)]}, "free": st(run(p, **{**FIN, "cost": 0.0})[0]),
       "tcols": ["Bought", "Sold", "Coin", "Buy price", "Sell price", "Days held", "Exit", "R (profit ÷ risk)", "Profit"],
       "trades": [[f"{t.in_:%Y-%m-%d}", f"{t.out:%Y-%m-%d}", t.coin, round(t.pin, 6), round(t.pout, 6), int(t.days), {"stop": "stop", "halted": "trading halted"}.get(t.why, "trend exit (20/10-day low)"), round(t.R, 2), round(t.pl, 2)] for t in T.rename(columns={"in": "in_"}).itertuples()]}
json.dump(out, open("ctrend_stats.json", "w"), separators=(",", ":")); print(json.dumps({k: out[k] for k in ("rows", "years", "kpi", "buckets", "coins", "big")})[:6000])
