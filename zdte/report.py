"""Backtest numbers for the site -> zdte_stats.json. python zdte/report.py <folder from backtest.py>"""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as Z
S = Z.S
D = sys.argv[1]; T = pd.read_parquet(D + "/trades.parquet"); days = pd.DatetimeIndex(pd.read_parquet(D + "/days.parquet").day); L = pd.read_parquet(D + "/lean.parquet").lean
b = pd.read_parquet("data/prop/SPY_5m.parquet"); e = b.index.tz_convert("America/New_York"); spy = b.c.groupby(e.tz_localize(None).normalize()).last()


def curve(mode, slip=S.SLIP, fee=S.FEE):
    x = T[T["mode"] == mode]; r = pd.Series([S.ret(t, slip, fee) for t in x.to_dict("records")], x.index, dtype=float); eq = [1e5]
    by = {d: list(v) for d, v in r.groupby(x.day)}
    for d in days:
        q = eq[-1]
        for v in by.get(d, []): q *= 1 + S.SIZE * v
        eq.append(q)
    return pd.Series(eq, [days[0] - pd.Timedelta(days=1), *days])


def st(q):
    r = q.pct_change().dropna(); n = len(r) / 252
    return {"cagr": round(float((q.iloc[-1] / q.iloc[0]) ** (1 / n) - 1), 4), "dd": round(float((q / q.cummax() - 1).min()), 4), "sh": round(float(r.mean() / r.std() * 252 ** .5), 2), "end": round(float(q.iloc[-1] / q.iloc[0] * 1e5))}


E = {m: curve(m) for m in ("both", "momentum", "premium")}; E["spy"] = pd.Series([spy[spy.index < days[0]].iloc[-1], *spy.reindex(days).ffill()], E["both"].index); E["spy"] *= 1e5 / E["spy"].iloc[0]
win = lambda q: {"all": st(q), "1y": st(q.loc[days[-1] - pd.DateOffset(years=1):])}
rows = [["Both signals (the bot)", win(E["both"])], ["Momentum alone", win(E["momentum"])], ["Options premium alone", win(E["premium"])], ["Holding SPY", win(E["spy"])], ["The bot with no costs", win(curve("both", 0, 0))], ["The bot with double the slippage", win(curve("both", 2 * S.SLIP))]]
yr = lambda q: (lambda g: g / g.shift(1).fillna(1e5) - 1)(q.iloc[1:].groupby(q.index[1:].year).last())
x = T[T["mode"] == "both"].copy(); x["r"] = [S.ret(t) for t in x.to_dict("records")]; x["g"] = [S.ret(t, 0, 0) for t in x.to_dict("records")]
start = E["both"].shift(1); prof = []; q = None; cur = None
for t in x.itertuples():  # dollar profit of each trade on the growing account
    if t.day != cur: cur, q = t.day, float(start[t.day])
    prof.append(round(q * S.SIZE * t.r, 2)); q *= 1 + S.SIZE * t.r
x["pl"] = prof; assert abs(x.pl.sum() + 1e5 - E["both"].iloc[-1]) < 1
hm = lambda m: f"{int(m) // 60}:{int(m) % 60:02d}"; pc = lambda v, d=0: f"{'−' if v < 0 else ''}{abs(v) * 100:.{d}f}%"; daily = E["both"].pct_change().dropna(); tstat = float(daily.mean() / daily.std() * len(daily) ** .5); bp = lambda f: f.r.mean()
grp = lambda k, names: [[names.get(a, str(a)), len(f), round(float((f.r > 0).mean()), 3), round(float(f.r.mean()), 4), round(float(f.pl.sum()), 2)] for a, f in x.groupby(k)]
top5 = x.pl.nlargest(5).sum(); A = {m: T[T["mode"] == m] for m in ("momentum", "premium")}; avg = {m: float(np.mean([S.ret(t) for t in v.to_dict("records")])) for m, v in A.items()}
out = {"start": f"{days[0]:%Y-%m-%d}", "asof": f"{days[-1]:%Y-%m-%d}", "dates": [f"{d:%Y-%m-%d}" for d in E["both"].index], "series": {k: [round(float(v), 1) for v in q] for k, q in E.items()}, "wins": [["all", "Whole test"], ["1y", "Last year"]], "rows": rows,
       "ycols": ["Both signals", "Momentum alone", "Premium alone", "Holding SPY"], "years": [[int(y), *(round(float(yr(E[k])[y]), 4) for k in ("both", "momentum", "premium", "spy"))] for y in sorted(set(days.year))],
       "kpi": [["Trades", f"{len(x):,}", f"{len(x) / len(days) * 5:.1f} a week"], ["Winning trades", pc((x.r > 0).mean()), f"Average win {pc(x[x.r > 0].r.mean())} of the premium, average loss {pc(x[x.r <= 0].r.mean())}"], ["Average trade", pc(x.r.mean(), 1), f"{pc(x.g.mean(), 1)} before costs"],
               ["Best and worst trade", f"{pc(x.r.max())} / {pc(x.r.min())}", "Of the premium paid"], ["Time held", f"{(x.mo - x.mi).mean():.0f} min", "On average"], ["Statistical strength", f"t = {tstat:.1f}".replace("-", "−"), "Between −2 and 2 can easily be luck"]],
       "groups": [["By direction", "Direction", grp("cp", {"C": "Calls (betting up)", "P": "Puts (betting down)"})], ["By exit", "Exit", grp("why", {"signal": "Signal faded", "stop": "Option lost half its value", "time": "Held to 3:45 pm"})]],
       "raw": {"t": round(tstat, 2), "top5": round(float(top5), 2), "pl": round(float(x.pl.sum()), 2), "avg": round(float(x.r.mean()), 4), "gross": round(float(x.g.mean()), 4), "mom": round(avg["momentum"], 4), "prem": round(avg["premium"], 4), "n": {m: int((T["mode"] == m).sum()) for m in E if m != "spy"}},
       "tcols": ["Day", "Option", "Bought", "Sold", "Buy price", "Sell price", "Exit", "Return after costs", "Profit"],
       "trades": [[f"{t.day:%Y-%m-%d}", f"SPY {t.strike} {'call' if t.cp == 'C' else 'put'}", hm(t.mi), hm(t.mo), f"${t.buy:.2f}", f"${t.sell:.2f}", {"signal": "signal faded", "stop": "stop", "time": "3:45 pm"}[t.why], round(t.r, 4), t.pl] for t in x.itertuples()]}
json.dump(out, open("zdte_stats.json", "w"), separators=(",", ":")); print(json.dumps({k: out[k] for k in ("start", "rows", "years", "kpi", "groups", "raw")}, indent=0, ensure_ascii=True))
