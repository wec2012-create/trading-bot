"""Backtest numbers for the $150 moonshot account -> moon_stats.json.
Starts $150 on every 30th day from Mar 2018 to Nov 2025 and follows each for a year with the moonshot settings (crypto.MOON),
plus the leverage table that picked them. python fattail/moon.py <allpairs.parquet> <irx.parquet>"""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import crypto as C

U = pd.read_parquet(sys.argv[1]); RATE = pd.read_parquet(sys.argv[2]).iloc[:, 0]; PA, QV = C.clean(U["c"], U["qv"]); LO = C.split_luna(U["l"])[PA.columns]
top = QV.rolling(30, min_periods=30).mean().shift(1).rank(axis=1, ascending=False) <= 8; keep = [c for c in PA.columns if top[c].any()]  # coins that were ever tradable: same result, faster
PA, QV, LO = PA[keep], QV[keep], LO[keep]
FIN = {**json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "improve.json")))["final"], "bexit": None, "bcoin": False};  # round 4 rules LEV = {k: C.MOON[k] for k in ("borrow", "liq")}


def run(kw, s0, days):
    a, b = s0 - pd.Timedelta(days=150), s0 + pd.Timedelta(days=days)
    e, _, _ = C.sim(PA[a:b], qv=QV[a:b], lo=LO[a:b], rate=RATE, start=s0, **{**FIN, **kw}); sw = e.attrs.get("switched"); e = e[e.index >= s0] / 1e5
    return e, sw


grid, starts = [], pd.date_range("2018-03-01", "2026-11-20", freq="30D")
for risk, cap in [(FIN["risk"], 1), (0.015, 2), (0.02, 3), (0.04, 5), (0.08, 10), (0.15, 10), (0.2, 20), (0.4, 20)]:
    r = np.array([(lambda e: (e.iloc[-1], e.max(), float((e <= 0).any())))(run({**LEV, "risk": risk, "cap": cap}, s, 30)[0]) for s in starts])
    e, _, _ = C.sim(PA, qv=QV, lo=LO, rate=RATE, **{**FIN, **LEV, "risk": risk, "cap": cap}); y = (e.index[-1] - e.index[0]).days / 365.25; dead = bool((e <= 0).any())
    grid.append({"risk": risk, "cap": cap, "hit": round(float(np.mean(r[:, 1] >= 6.67)), 3), "end": round(float(np.mean(r[:, 0] >= 6.67)), 3), "wiped": round(float(r[:, 2].mean()), 3), "half": round(float(np.mean(r[:, 0] < .5)), 3),
                 "med": round(float(np.median(r[:, 0])), 2), "long": None if dead else round(float((e.iloc[-1] / 1e5) ** (1 / y) - 1), 3), "longdd": round(float((e / e.cummax() - 1).min()), 3), "dead": f"{e[e <= 0].index[0]:%Y-%m-%d}" if dead else None})
    print(grid[-1], flush=True)
rows, ys = [], pd.date_range("2018-03-01", "2025-11-20", freq="30D")
for s in ys:
    e, sw = run(C.MOON, s, 365); m = e.iloc[:31]
    rows.append({"start": f"{s:%Y-%m-%d}", "m1": round(float(m.iloc[-1] * 150), 2), "hit30": bool(sw is not None and (sw - s).days <= 30), "hit": f"{sw:%Y-%m-%d}" if sw is not None else None,
                 "dead": f"{e[e <= 0].index[0]:%Y-%m-%d}" if (e <= 0).any() else None, "y1": round(float(e.iloc[-1] * 150), 2), "best": round(float(e.max() * 150), 2)})
R = pd.DataFrame(rows); dead30 = R.dead.notna() & (pd.to_datetime(R.dead) - pd.to_datetime(R.start)).dt.days.le(30)
out = {"grid": grid, "rows": rows, "n": len(R), "hit30": round(float(R.hit30.mean()), 3), "dead30": round(float(dead30.mean()), 3), "hit1y": round(float(R.hit.notna().mean()), 3), "dead1y": round(float(R.dead.notna().mean()), 3),
       "y1_med": round(float(R.y1.median()), 2), "y1_best": round(float(R.y1.max()), 2), "y1_ge1000": round(float((R.y1 >= 1000).mean()), 3), "y1_hit_med": round(float(R[R.hit.notna()].y1.median()), 2) if R.hit.notna().any() else None,
       "m1_med": round(float(R.m1.median()), 2), "settings": C.MOON}
json.dump(out, open("moon_stats.json", "w"), separators=(",", ":")); print({k: v for k, v in out.items() if k not in ("grid", "rows")})
