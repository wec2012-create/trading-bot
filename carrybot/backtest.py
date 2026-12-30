"""Crypto carry backtest -> carry_stats.json. Runs at most once a UTC day (the inputs change daily). python carrybot/backtest.py
From January 2020 (the first month in Binance's funding archive) to the last day with Binance funding data."""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as DA, strategy as S

OUT = "carry_stats.json"
today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
if os.path.exists(OUT) and json.load(open(OUT)).get("built") == f"{today:%Y-%m-%d}": print("carry backtest: already built today"); sys.exit()
C = S.COINS
pc, ph, fr, fm = DA.archive(C, "2020-01-01", today - pd.Timedelta(days=1))
fd = S.daily_funding(fr); end = min(fd.index[-1], pc.index[-1])
sp = DA.spot(C, "2019-12-01"); irx = DA.tbill("2019-12-01")
days = pd.date_range("2020-01-01", end, freq="D")
spot, perp, high = sp.reindex(days).ffill(), pc.reindex(days).ffill(), ph.reindex(days).ffill()
fund = fd.reindex(days).fillna(0.0); idle = ((irx.reindex(days.union(irx.index)).ffill().reindex(days) / 100 - 0.003).clip(lower=0) / 365).fillna(0)
E, T, _ = S.sim(spot, perp, high, fund, idle)
E = E * 1e5; btc = 1e5 * spot.BTC.reindex(E.index) / spot.BTC.reindex(E.index).iloc[0]; tb = 1e5 * (1 + idle.reindex(E.index)).cumprod()
# the same trade held all the time, for comparison (no on/off rule)
EA, _, _ = S.sim(spot, perp, high, fund, idle, open_=-9.0, close_=-9.0); EA = EA * 1e5


def st(e):
    r = e.pct_change().dropna(); y = (e.index[-1] - e.index[0]).days / 365.25
    return {"cagr": round(float((e.iloc[-1] / e.iloc[0]) ** (1 / y) - 1), 4), "sh": round(float(r.mean() / r.std() * 365 ** .5), 2) if r.std() else 0.0,
            "dd": round(float((e / e.cummax() - 1).min()), 4), "end": round(float(e.iloc[-1] / e.iloc[0] * 1e5))}


SPLIT = pd.Timestamp("2023-01-01")
win = lambda e: {"all": st(e), "train": st(e[e.index < SPLIT]), "test": st(e[e.index >= SPLIT - pd.Timedelta(days=1)]), "1y": st(e[e.index >= e.index[-1] - pd.DateOffset(years=1)])}
yr = lambda e: (lambda g: g / g.shift(1).fillna(1e5) - 1)(e.groupby(e.index.year).last())
ann = fund.groupby(fund.index.year).mean() * 365
inn = pd.DataFrame({c: [any(t["in"] <= f"{d:%Y-%m-%d}" < t["out"] for t in T if t["coin"] == c) for d in days[::7]] for c in C}, index=days[::7])
W = pd.DataFrame({"bot": E, "always": EA, "btc": btc, "tbill": tb}).resample("W-SUN").last(); W.iloc[-1] = [E.iloc[-1], EA.iloc[-1], btc.iloc[-1], tb.iloc[-1]]
out = {"built": f"{today:%Y-%m-%d}", "start": f"{E.index[0]:%Y-%m-%d}", "asof": f"{E.index[-1]:%Y-%m-%d}", "funding_to": fm,
       "dates": [f"{d:%Y-%m-%d}" for d in W.index], "series": {k: [round(float(v), 1) for v in W[k]] for k in W},
       "rows": [[n, win(x)] for n, x in (("The bot (on/off rule)", E), ("Same trade held all the time", EA), ("T-bills", tb), ("Holding Bitcoin", btc))],
       "years": [[int(y), round(float(yr(E)[y]), 4), round(float(yr(tb)[y]), 4), round(float(ann.BTC[y]), 4), round(float(ann.ETH[y]), 4), round(float(inn.loc[str(y)].mean().mean()), 2)] for y in sorted(set(E.index.year))],
       "kpi": {"n": len(T), "liq": sum(t["why"] == "short liquidated" for t in T), "intrade": round(float(inn.mean().mean()), 2),
               "fund_now": {c: round(float(fund[c].iloc[-7:].mean() * 365), 4) for c in C}},
       "weekly": {"dates": [f"{d:%Y-%m-%d}" for d in E.resample("W-FRI").last().index], "bot": [round(float(v), 1) for v in E.resample("W-FRI").last()]},
       "trades": [[t["coin"], t["in"], t["out"], t["why"], round(t["pl"] * 1e5, 2), round(t["funding"] * 1e5, 2)] for t in T][::-1]}
json.dump(out, open(OUT, "w"), separators=(",", ":"))
for n, w in out["rows"]: print(f"{n:30} {w['all']} | 2020-22 {w['train']['cagr']:.1%} | 2023+ {w['test']['cagr']:.1%} | 1y {w['1y']['cagr']:.1%}")
print("years", out["years"]); print("kpi", out["kpi"], "funding archive to", fm)
