"""Series for the Improved bots tab -> improved/site.json (one-off, after test.py). python improved/build.py <folder with hourly coin files>"""
import importlib.util, json, os, sys
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT); folder = sys.argv[1]


def mod(n, p):
    sys.path.insert(0, os.path.dirname(p))
    for m in ("strategy", "strategies", "fetch"): sys.modules.pop(m, None)
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


def st(e, per):
    r = e.pct_change().dropna(); yrs = (e.index[-1] - e.index[0]).days / 365.25
    return {"cagr": round(float((e.iloc[-1] / e.iloc[0]) ** (1 / yrs) - 1), 4), "dd": round(float((e / e.cummax() - 1).min()), 4)}


def pack(a, b, h0, per):
    J = pd.DataFrame({"o": a, "i": b}).ffill().dropna(); J = J / J.iloc[0] * 1e5; wk = J.resample("W-FRI").last(); wk.iloc[-1] = J.iloc[-1]; end = J.index[-1]
    return {"dates": [f"{min(d, end):%Y-%m-%d}" for d in wk.index], "o": [round(float(x), 2) for x in wk.o], "i": [round(float(x), 2) for x in wk.i], "hold": h0,
            "w": [[n, {k: st(J[k].loc[s:e], per) for k in "oi"}] for n, s, e in (("Development years", None, h0), ("Holdout years", h0, None), ("Last 3 years", end - pd.DateOffset(years=3), None), ("Last year", end - pd.DateOffset(years=1), None))]}


S = mod("fs", "fastbot/strategies.py"); H = {c: pd.read_parquet(f"{folder}/{c}.parquet") for c in S.COINS}; hrs = pd.date_range("2018-07-01", "2026-12-14 23:00", freq="h")
O, C = (pd.DataFrame({c: d[k].reindex(hrs) for c, d in H.items()}) for k in ("Open", "Close")); C = C.ffill(); n = {}; E = {}
for k, t in (("o", S.targets("ema", H)), ("i", S.improved(H))):
    T = []; E[k] = S.run({"cash": 1e5, "pos": {}}, hrs, O, C, t, S.COST, lambda *x: T.append(x)).resample("D").last(); n[k] = round(len(hrs) / len(T), 1)
out = {"fast": {**pack(E["o"], E["i"], "2023-01-01", 365), "every": n}}
fs = mod("fu", "futbot/strategy.py"); r, _ = fs.returns(fs.load()); irx = pd.read_parquet("data/fut/IRX.parquet")["close"]; rf = (irx.reindex(r.index).ffill() / 100 / 252).fillna(0); import numpy as np
h0 = fs.weekly_hold(fs.target_weights(r)[0]); h1 = fs.weekly_hold(fs.target_weights(r, fs.forecast_improved)[0]); V, Z = fs.vol(r).shift(1).values, h1.values; cur, o = Z[0].copy(), np.zeros_like(Z)
for i in range(len(Z)):
    b = np.where(np.isnan(V[i]), 0, fs.BUFFER / V[i]); cur = np.where(Z[i] == 0, 0, np.clip(cur, Z[i] - b, Z[i] + b)); o[i] = cur
e = lambda h: (1 + fs.simulate(h, r, rf).loc["2000-03-01":]).cumprod()
out["fut"] = pack(e(h0), e(pd.DataFrame(o, h1.index, h1.columns)), "2015-01-01", 252); out["tests"] = json.load(open("improved/results.json"))
json.dump(out, open("improved/site.json", "w"), separators=(",", ":"), default=float)
for k in ("fast", "fut"): print(k, out[k]["w"], out[k].get("every"))
