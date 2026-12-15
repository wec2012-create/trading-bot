"""Full backtest detail of the improved futures bot -> improved/fut_detail.json (one-off). python improved/fut_detail.py
A "trade" = one unbroken long or short stretch in one market (the bot resizes positions weekly). Dollars: $100,000 start, compounded."""
import json, os, sys
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT); sys.path.insert(0, "futbot")
import strategy as fs
from fetch import MARKETS

site = json.load(open("improved/site.json"))["fut"]; START = "2000-03-01"
r, _ = fs.returns(fs.load()); r = r.loc[:site["dates"][-1]]; irx = pd.read_parquet("data/fut/IRX.parquet")["close"]; rf = (irx.reindex(r.index).ffill() / 100 / 252).fillna(0)
h0 = fs.weekly_hold(fs.target_weights(r)[0]); Z = fs.weekly_hold(fs.target_weights(r, fs.forecast_improved)[0]); V = fs.vol(r).shift(1).values
z, cur, o = Z.values, Z.values[0].copy(), np.zeros(Z.shape)  # same buffer as improved/build.py
for i in range(len(z)):
    b = np.where(np.isnan(V[i]), 0, fs.BUFFER / V[i]); cur = np.where(z[i] == 0, 0, np.clip(cur, z[i] - b, z[i] + b)); o[i] = cur
h1 = pd.DataFrame(o, Z.index, Z.columns); R = r.fillna(0)


def net(h, c): return ((h * R).sum(axis=1) - h.diff().abs().sum(axis=1).fillna(0) * c + rf).loc[START:]


def eq(x): return pd.concat([pd.Series([1e5], [x.index[0] - pd.Timedelta(days=1)]), (1 + x).cumprod() * 1e5])


def st(d, rf_):
    x = d.pct_change().dropna(); n = (d.index[-1] - d.index[0]).days / 365.25; ex = x - rf_.reindex(x.index).fillna(0)
    return {"cagr": round(float((d.iloc[-1] / d.iloc[0]) ** (1 / n) - 1), 4), "sh": round(float(ex.mean() / x.std() * 252 ** .5), 2), "vol": round(float(x.std() * 252 ** .5), 4), "dd": round(float((d / d.cummax() - 1).min()), 4), "end": round(float(d.iloc[-1] / d.iloc[0] * 1e5), 2)}


X = {"net": net(h1, fs.COST), "orig": net(h0, fs.COST), "es": (R["ES"] + rf).loc[START:], "gross": net(h1, 0), "twice": net(h1, 2 * fs.COST), "origtwice": net(h0, 2 * fs.COST)}
E = {k: eq(v) for k, v in X.items()}; end = r.index[-1]
win = lambda d: {n: st(d if s is None else d.loc[s:], rf) for n, s in (("all", None), ("hold", d.loc[:"2014-12-31"].index[-1]), ("3y", end - pd.DateOffset(years=3)), ("1y", end - pd.DateOffset(years=1)))}
# dollars per market and day
B = E["net"].shift(1).iloc[1:]; h = h1.loc[START:]; dh = h1.diff().abs().fillna(0).loc[START:]
pnl = (h * R.loc[START:]).mul(B, axis=0); cost = dh.mul(B, axis=0) * fs.COST; P = pnl - cost; interest = float((rf.loc[START:] * B).sum())
assert abs(P.values.sum() + interest + 1e5 - E["net"].iloc[-1]) < 1
tr, idx = [], h.index
for s in h:
    sg = np.sign(h[s].values); p = P[s].values; w = np.abs(h[s].values); dol = w * B.values; i = 0
    while i < len(sg):
        if sg[i] == 0: i += 1; continue
        j = i
        while j + 1 < len(sg) and sg[j + 1] == sg[i]: j += 1
        tr.append([MARKETS[s][0], "long" if sg[i] > 0 else "short", f"{idx[i]:%Y-%m-%d}", f"{idx[j]:%Y-%m-%d}" if j + 1 < len(sg) else "", j - i + 1, round(float(dol[i:j + 1].mean()), 2), round(float(p[i:j + 1].sum()), 2), s]); i = j + 1
flat = float(P.values.sum()) - sum(t[6] for t in tr); D = pd.DataFrame(tr, columns="m side i o d v pl s".split()); D["cls"] = D.s.map(fs.CLASS); D["r"] = D.pl / D.v
done = D[D.o != ""]
yr = lambda d: (lambda g: (g / g.shift(1).fillna(1e5) - 1))(d.iloc[1:].groupby(d.iloc[1:].index.year).last())
Y = {k: yr(E[k]) for k in ("net", "orig", "es")}
mo = lambda d: (lambda g: g / g.shift(1).fillna(1e5) - 1)(d.iloc[1:].resample("ME").last())
m, mo0 = mo(E["net"]), mo(E["orig"]); uw = E["net"] / E["net"].cummax() - 1; lo = uw.idxmin(); pk = E["net"].loc[:lo].idxmax()
rec = E["net"].loc[lo:]; rec = rec[rec >= E["net"][pk]]; yrs = (idx[-1] - idx[0]).days / 365.25
g = lambda d, c: {"n": len(c), "win": round(float((c.pl > 0).mean()), 3) if len(c) else None, "d": round(float(c.d.mean()), 1) if len(c) else None, "pl": round(float(d.pl.sum()), 2)}
simple = P.div(B, axis=0)  # contribution to return, free of compounding
con = lambda cols, d=simple: round(float(d[cols].values.sum() / yrs), 4)
cl = {}
for c in dict.fromkeys(fs.CLASS.values()):
    cols = [s for s in h if fs.CLASS[s] == c]; hd = simple.loc["2015":]; cl[c] = {"k": len(cols), **g(D[D.cls == c], done[done.cls == c]), "con": con(cols), "conh": round(float(hd[cols].values.sum() / ((idx[-1] - hd.index[0]).days / 365.25)), 4)}
mk = {s: {"m": MARKETS[s][0], "c": fs.CLASS[s], **g(D[D.s == s], done[done.s == s]), "con": con([s]), "conh": round(float(simple.loc["2015":, s].sum() / ((idx[-1] - simple.loc["2015":].index[0]).days / 365.25)), 4)} for s in h}
top5 = m.nlargest(5); xh = m.loc["2015":]; keep = lambda q, drop: round(float((1 + q.loc["2015":].drop(drop)).prod() ** (12 / (len(q.loc["2015":]) - len(drop))) - 1), 4); b5 = xh.nlargest(5).index
out = {"start": f"{idx[0]:%Y-%m-%d}", "asof": f"{end:%Y-%m-%d}", "w": {k: win(E[k]) for k in E},
       "es": [round(float(x), 2) for x in E["es"].reindex(pd.to_datetime(site["dates"]), method="ffill")],
       "years": [[int(y), *(round(float(Y[k][y]), 4) for k in ("net", "orig", "es"))] for y in Y["net"].index],
       "stats": {**g(D, done), "open": int((D.o == "").sum()), "turn": round(float(dh.values.sum() / yrs), 1), "turno": round(float(h0.diff().abs().loc[START:].values.sum() / yrs), 1),
                 "awin": round(float(done[done.pl > 0].r.mean()), 4), "aloss": round(float(done[done.pl <= 0].r.mean()), 4), "pf": round(float(D[D.pl > 0].pl.sum() / -D[D.pl <= 0].pl.sum()), 2),
                 "long": con(list(h), simple.where(h > 0, 0)), "short": con(list(h), simple.where(h < 0, 0)), "trading": round(float(P.values.sum()), 2), "gold": round(float(P["GC"].sum() / P.values.sum()), 3), "int": round(float(rf.loc[START:].sum() / yrs), 4), "interest": round(interest, 2), "fees": round(float(cost.values.sum()), 2),
                 "gross": round(float(h.abs().sum(axis=1).mean()), 2), "held": round(float((h != 0).sum(axis=1).mean()), 1), "mwin": round(float((m > 0).mean()), 3), "mbest": round(float(m.max()), 4), "mworst": round(float(m.min()), 4), "mtop": f"{m.idxmax():%Y-%m-%d}", "mlow": f"{m.idxmin():%Y-%m-%d}",
                 "pk": f"{pk:%Y-%m-%d}", "lo": f"{lo:%Y-%m-%d}", "rec": f"{rec.index[0]:%Y-%m-%d}" if len(rec) else "", "ahead": int((Y["net"] > Y["orig"]).sum()), "ny": len(Y["net"]), "ex5": keep(m, b5), "ex5o": keep(mo0, b5)},
       "cls": cl, "mk": mk, "trades": [t[:7] for t in sorted(tr, key=lambda t: (t[3] or "9999", t[2]))]}
json.dump(out, open("improved/fut_detail.json", "w"), separators=(",", ":"), default=float)
for k in ("w", "years", "stats", "cls", "mk"): print(k, *(out[k].items() if isinstance(out[k], dict) else out[k]), sep="\n ")
wd = pd.Series(h1.index.to_period("W"), h1.index); mid = (h1.diff().abs() > 1e-9).loc[START:][(wd == wd.shift(1)).loc[START:]]
print("published end", site["i"][-1], site["o"][-1], "mine", E["net"].iloc[-1], E["orig"].iloc[-1], "flat residual", flat, "mid-week changes", int(mid.values.sum()), "turn", float(h1.diff().abs().loc[START:][(wd == wd.shift(1)).loc[START:]].values.sum() / yrs))
k1 = fs.weekly_hold(h1.shift(-1).ffill()); print("weekly-only variant", st(eq(net(k1, fs.COST)), rf), "site w", site["w"])
