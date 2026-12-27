"""Can a top-20 coin list be made to work? Fixes chosen before running, settings from the research or the existing rules, no tuning.
Checks: 2017-22, 2023+, and two random halves of the coins (3 different splits, top 10 of each half) - a real fix should help in all.
Adds "top20" to ctrend_stats.json. python fattail/top20.py <allpairs.parquet> <irx.parquet>  (after report.py)"""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import crypto as C

U = pd.read_parquet(sys.argv[1]); RATE = pd.read_parquet(sys.argv[2]).iloc[:, 0]; PA, QV = C.clean(U["c"], U["qv"])
FIN = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "improve.json")))["final"]


def st(e):
    r = e.pct_change().dropna(); y = (e.index[-1] - e.index[0]).days / 365.25
    return {"cagr": round(float((e.iloc[-1] / e.iloc[0]) ** (1 / y) - 1), 4), "sh": round(float(r.mean() / r.std() * 365 ** .5), 2), "dd": round(float((e / e.cummax() - 1).min()), 4)}


CANDS = [("Top 20 coins (otherwise the same rules as the bot now)", dict(top=20)),
         ("Top 20, same total risk spread over 20 coins (0.3% a trade)", dict(top=20, risk=FIN["risk"] * 8 / 20)),
         ("Top 20, a coin must also be at a 55-day high against Bitcoin", dict(top=20, rs=55)),
         ("Top 20, both of the above", dict(top=20, risk=FIN["risk"] * 8 / 20, rs=55)),
         ("Top 20, three breakout speeds (20/55/100 days)", dict(top=20, systems=((20, 10), (55, 20), (100, 50)))),
         ("Top 20, size by volatility", dict(top=20, volsize=0.8)),
         ("The bot now: top 8", dict(top=8))]
others = [c for c in PA.columns if c != "BTC"]; splits = []
for seed in range(3):
    perm = list(np.random.default_rng(seed).permutation(others)); h = len(perm) // 2; splits += [["BTC"] + perm[:h], ["BTC"] + perm[h:]]
rows = []
for lab, kw in CANDS:
    k = {**FIN, **kw}; e, T, _ = C.sim(PA, qv=QV, rate=RATE, **k); hs = []
    for cols in splits:
        eh, _, _ = C.sim(PA[cols], qv=QV[cols], rate=RATE, **{**k, "top": k["top"] // 2}); hs.append((st(eh[eh.index < "2023-01-01"])["sh"], st(eh[eh.index >= "2023-01-01"])["sh"]))
    hs = np.array(hs); late = T[T["in"] >= "2023-01-01"]
    rows.append({"label": lab, "train": st(e[e.index < "2023-01-01"]), "test": st(e[e.index >= "2023-01-01"]), "half_train": round(float(hs[:, 0].mean()), 2), "half_test": round(float(hs[:, 1].mean()), 2), "half_min": round(float(hs.min()), 2), "n": len(T)})
    print(rows[-1], flush=True)
s = json.load(open("ctrend_stats.json")); s["top20"] = rows; json.dump(s, open("ctrend_stats.json", "w"), separators=(",", ":"))
