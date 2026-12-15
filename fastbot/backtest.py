"""One-off backtest of the fast strategies -> fast_stats.json (committed; the paper accounts carry the record on from there).
Run it by hand: python fastbot/backtest.py [folder to keep the hourly price files in]"""
import json, os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import strategies as S

DIR, START = sys.argv[1] if len(sys.argv) > 1 else "data/fast", "2018-07-01"
os.makedirs(DIR, exist_ok=True); H = {}
for c in S.COINS:
    f = f"{DIR}/{c}.parquet"
    if not os.path.exists(f): S.fetch(c, "2017-08-01").to_parquet(f)
    H[c] = pd.read_parquet(f)
hours = pd.date_range(START, min(d.index[-1] for d in H.values()), freq="h")
O, C = (pd.DataFrame({c: d[k].reindex(hours) for c, d in H.items()}) for k in ("Open", "Close")); C = C.ffill()  # exchange outages: no fills, last price


def stats(e):
    d = e.resample("D").last(); r = d.pct_change().dropna(); n = len(r) / 365
    return {"cagr": round(float((d.iloc[-1] / d.iloc[0]) ** (1 / n) - 1), 4), "sh": round(float(r.mean() / r.std() * 365 ** .5), 2), "dd": round(float((d / d.cummax() - 1).min()), 4), "end": round(float(d.iloc[-1] / d.iloc[0] * 1e5), 2)}


def windows(e): return {n: stats(e if y is None else e.loc[e.index[-1] - pd.DateOffset(years=y):]) for n, y in (("all", None), ("3y", 3), ("1y", 1))}


btc = C.BTC / C.BTC.iloc[0] * 1e5; wk = lambda e: [round(float(v), 2) for v in e.resample("W-SUN").last()]
out = {"asof": f"{hours[-1]:%Y-%m-%d}", "start": START, "dates": [f"{d:%Y-%m-%d}" for d in btc.resample("W-SUN").last().index], "btc": wk(btc), "btc_w": windows(btc), "s": {}}
for k in S.RULE:
    t = S.targets(k, H); R = {}; T = []
    for n, cost in (("gross", 0.0), ("cheap", S.CHEAP), ("net", S.COST)):
        R[n] = S.run({"cash": 1e5, "pos": {}}, hours, O, C, t, cost, (lambda *x: T.append(x)) if n == "net" else None)
    days = len(hours) / 24; op, hold = {}, []
    for h, c, side, v, p in T:
        if side == "buy": op[c] = (h, p)
        else: hold.append(((h - op[c][0]).total_seconds() / 3600, p / op[c][1] - 1))
    hold = pd.DataFrame(hold, columns=["h", "r"])
    out["s"][k] = {"every": round(days * 24 / len(T), 1), "perday": round(len(T) / days, 1), "hold": round(float(hold.h.mean()), 1), "win": round(float((hold.r > 0).mean()), 3), "avg": round(float(hold.r.mean()), 5),
                   **{n: wk(R[n]) for n in R}, "w": {n: windows(R[n]) for n in R}}
    s = out["s"][k]; print(f"{k:11} every {s['every']}h hold {s['hold']}h win {s['win']:.0%} avg {s['avg']:.2%} | " + " | ".join(f"{n} {w['all']['cagr']:.1%} dd {w['all']['dd']:.0%} 3y {w['3y']['cagr']:.1%} 1y {w['1y']['cagr']:.1%}" for n, w in s["w"].items()))
print("BTC", out["btc_w"]); json.dump(out, open("fast_stats.json", "w"), separators=(",", ":"))
