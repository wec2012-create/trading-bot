"""Full backtest detail of the improved EMA bot -> improved/fast_detail.json (one-off). python improved/detail.py <folder with hourly coin files>"""
import json, os, sys
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT); sys.path.insert(0, "fastbot")
import strategies as S

H = {c: pd.read_parquet(f"{sys.argv[1]}/{c}.parquet") for c in S.COINS}
hrs = pd.date_range("2018-07-01", min(d.index[-1] for d in H.values()), freq="h")
O, C = (pd.DataFrame({c: d[k].reindex(hrs) for c, d in H.items()}) for k in ("Open", "Close")); C = C.ffill()
day = lambda e: pd.concat([pd.Series([1e5], [hrs[0] - pd.Timedelta(days=1)]), e.resample("D").last()])


def st(d):
    r = d.pct_change().dropna(); n = len(r) / 365
    return {"cagr": round(float((d.iloc[-1] / d.iloc[0]) ** (1 / n) - 1), 4), "sh": round(float(r.mean() / r.std() * 365 ** .5), 2), "vol": round(float(r.std() * 365 ** .5), 4), "dd": round(float((d / d.cummax() - 1).min()), 4), "end": round(float(d.iloc[-1] / d.iloc[0] * 1e5), 2)}


def windows(d): return {n: st(d if s is None else d.loc[s:]) for n, s in (("all", None), ("hold", "2022-12-31"), ("3y", d.index[-1] - pd.DateOffset(years=3)), ("1y", d.index[-1] - pd.DateOffset(years=1)))}


t = S.improved(H); E, T = {}, []
for n, c in (("gross", 0.0), ("cheap", S.CHEAP), ("net", S.COST)):
    E[n] = day(S.run({"cash": 1e5, "pos": {}}, hrs, O, C, t, c, (lambda *x: T.append(x)) if n == "net" else None))
E["orig"] = day(S.run({"cash": 1e5, "pos": {}}, hrs, O, C, S.targets("ema", H), S.COST)); E["btc"] = day(C.BTC / O.BTC.iloc[0] * 1e5)
op, tr = {}, []
for h, c, side, v, p in T:
    if side == "buy": op[c] = (h, v, p)
    else:
        b = op.pop(c); tr.append([c, f"{b[0]:%Y-%m-%d %H:%M}", f"{h:%Y-%m-%d %H:%M}", b[2], p, round(b[1], 2), round(v * (1 - S.COST) - b[1] * (1 + S.COST), 2)])
D = pd.DataFrame(tr, columns=["c", "i", "o", "pi", "po", "v", "pl"]); D["r"] = D.pl / (D.v * (1 + S.COST)); D["h"] = (pd.to_datetime(D.o) - pd.to_datetime(D.i)).dt.total_seconds() / 3600
yr = lambda d: d.groupby(d.index.year).last().pct_change()
Y = {k: yr(E[k]) for k in ("net", "orig", "btc")}
for k in Y: Y[k][2018] = E[k][E[k].index.year == 2018].iloc[-1] / 1e5 - 1
buys = pd.Series([pd.Timestamp(x[0]).year for x in T]).value_counts()
g = lambda d: {"n": len(d), "win": round(float((d.r > 0).mean()), 3), "avg": round(float(d.r.mean()), 4), "h": round(float(d.h.mean()), 1), "pl": round(float(d.pl.sum()), 2)}
m = E["net"].resample("ME").last(); m = m.pct_change().fillna(m.iloc[0] / 1e5 - 1); w, l = D[D.pl > 0], D[D.pl <= 0]
top = m.idxmax(); ex = lambda k: round(float(E[k].iloc[-1] / E[k].loc["2022-12-31"] / (E[k].loc[f"{top:%Y-%m}"].iloc[-1] / E[k].loc[:top.replace(day=1) - pd.Timedelta(days=1)].iloc[-1]) - 1), 4)  # since 2023 without the best month
uw = E["net"] / E["net"].cummax() - 1; lo = uw.idxmin(); pk = E["net"].loc[:lo].idxmax()
out = {"start": f"{hrs[0]:%Y-%m-%d}", "asof": f"{hrs[-1]:%Y-%m-%d}", "w": {k: windows(E[k]) for k in E},
       "btc": [round(float(x), 2) for x in E["btc"].reindex(pd.to_datetime(json.load(open("improved/site.json"))["fast"]["dates"]), method="ffill")],
       "years": [[int(y), *(round(float(Y[k][y]), 4) for k in ("net", "orig", "btc")), int(buys.get(y, 0))] for y in sorted(Y["net"].index)],
       "stats": {**g(D), "orders": len(T), "open": len(op), "awin": round(float(w.r.mean()), 4), "aloss": round(float(l.r.mean()), 4), "best": round(float(D.r.max()), 4), "worst": round(float(D.r.min()), 4), "pf": round(float(w.pl.sum() / -l.pl.sum()), 2),
                 "cash": round(float((t.reindex(hrs, method="ffill").fillna(0).sum(axis=1) == 0).mean()), 3), "mwin": round(float((m > 0).mean()), 3), "mbest": round(float(m.max()), 4), "mworst": round(float(m.min()), 4), "mtop": f"{top:%Y-%m-%d}", "ex": ex("net"), "exo": ex("orig"), "top2": round(float(D.pl.nlargest(2).sum() / D.pl.sum()), 3), "fees": round(sum(x[3] for x in T) * S.COST, 2), "pk": f"{pk:%Y-%m-%d}", "lo": f"{lo:%Y-%m-%d}"},
       "coins": {c: g(D[D.c == c]) for c in S.COINS}, "trades": tr}
assert abs(D.pl.sum() + 1e5 - E["net"].iloc[-1]) < 1 or op, (D.pl.sum(), E["net"].iloc[-1])
json.dump(out, open("improved/fast_detail.json", "w"), separators=(",", ":"))
print({k: v for k, v in out.items() if k not in ("trades", "btc")}); print(json.load(open("improved/site.json"))["fast"]["i"][-1], E["net"].iloc[-1], D.pl.sum())
