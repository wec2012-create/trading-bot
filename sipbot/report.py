"""Backtest numbers for the site -> sip_stats.json. python sipbot/report.py <folder from backtest.py and spread.py>"""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import strategy as S
D = sys.argv[1]; T = pd.read_parquet(D + "/trades.parquet"); P = pd.read_parquet(D + "/picks.parquet"); days = pd.DatetimeIndex(sorted(P.day.unique()))
F = T[T.ent.notna()].copy(); Q = pd.read_parquet(D + "/slip.parquet")
ret = lambda slip: pd.Series([S.net(x.side, x.ent, x.ex, x.atr, x.why, slip) for x in F.itertuples()], F.index)
F["r"], F["g"] = ret(S.SLIP), ret(0.0)
eqc = lambda r: pd.Series(np.r_[1e5, 1e5 * np.cumprod(1 + (r / S.TOP).groupby(F.day).sum().reindex(days).fillna(0).to_numpy())], [days[0] - pd.Timedelta(days=1), *days])
E = {"net": eqc(F.r), "paper": eqc(F.g), "half": eqc(ret(S.SLIP / 2))}
spy = pd.read_parquet("data/SPY.parquet").close; E["spy"] = pd.Series([float(spy[spy.index < days[0]].iloc[-1]), *spy.reindex(days).ffill()], E["net"].index) ; E["spy"] *= 1e5 / E["spy"].iloc[0]


def st(q):
    r = q.pct_change().dropna(); n = len(r) / 252
    return {"cagr": round(float((q.iloc[-1] / q.iloc[0]) ** (1 / n) - 1), 4), "dd": round(float((q / q.cummax() - 1).min()), 4), "sh": round(float(r.mean() / r.std() * 252 ** .5), 2), "end": round(float(q.iloc[-1] / q.iloc[0] * 1e5))}


cut = lambda q, a, z=None: q[(q.index >= pd.Timestamp(a) - pd.Timedelta(days=5)) & (q.index <= pd.Timestamp(z or "2100"))].pipe(lambda x: x.iloc[max(0, (x.index < pd.Timestamp(a)).sum() - 1):])
win = lambda q: {"all": st(q), "is": st(cut(q, "2016-01-01", "2023-12-31")), "oos": st(cut(q, "2024-01-01")), "1y": st(cut(q, days[-1] - pd.DateOffset(years=1)))}
names = {"net": "With measured slippage (the bot)", "paper": "As published (no slippage)", "half": "With half the measured slippage", "spy": "Holding SPY"}
yr = lambda q: (lambda g: g / g.shift(1).fillna(1e5) - 1)(q.iloc[1:].groupby(q.index[1:].year).last())
F = F.sort_values(["day", "mi"]); F["pl"] = (1e5 / S.TOP * F.r).round(2)  # profit on a fixed $100,000 account (no compounding), so periods compare
pc = lambda v, d=0: f"{'−' if v < 0 else ''}{abs(v) * 100:.{d}f}%"; hm = lambda m: f"{int(m) // 60}:{int(m) % 60:02d}"
grp = lambda k, nm: [[nm.get(a, str(a)), len(f), round(float((f.r > 0).mean()), 3), round(float(f.r.mean()), 4), round(float(f.pl.sum()), 2)] for a, f in F.groupby(k)]
Fy = F.assign(p=np.where(F.day.dt.year >= 2024, "2024 on (after the paper)", "2016–2023 (the paper's years)"))
X = F.tail(500)
out = {"start": f"{days[0]:%Y-%m-%d}", "asof": f"{days[-1]:%Y-%m-%d}", "dates": [f"{d:%Y-%m-%d}" for d in E["net"].index[::5]] + ([f"{E['net'].index[-1]:%Y-%m-%d}"] if (len(E["net"]) - 1) % 5 else []),
       "wins": [["all", "Whole test"], ["is", "2016–2023"], ["oos", "2024 on"], ["1y", "Last year"]], "rows": [[names[k], win(E[k])] for k in ("net", "half", "paper", "spy")],
       "ycols": ["With slippage", "As published", "Holding SPY"], "years": [[int(y), *(round(float(yr(E[k])[y]), 4) for k in ("net", "paper", "spy"))] for y in sorted(set(days.year))],
       "kpi": [["Trades", f"{len(F):,}", f"of {len(T):,} orders; the rest never triggered"], ["Winning trades", pc((F.r > 0).mean()), "Most trades hit the stop; a few big winners carry it"],
               ["Average trade", pc(F.r.mean() / S.TOP, 3), f"of the account; {pc(F.g.mean() / S.TOP, 3)} with no slippage"], ["Stopped out", pc((F.why == "stop").mean()), f"{pc((F.mi == F.mo).mean())} in the minute they were bought"],
               ["Measured slippage", f"{Q.ein.astype(float).mean() * 1e4:.0f} bp", f"average on entries (median {Q.ein.astype(float).median() * 1e4:.0f} bp), from {Q.ein.notna().sum():,} sampled fills"], ["Typical borrowing", f"{np.minimum(S.RISK / (S.STOP * F.atr / F.ent), S.LEV).mean():.1f}×", "of each 1/20 slice, at most 4×"]],
       "groups": [["By period", "Period", grp(Fy.p, {})], ["By side", "Side", grp("side", {1: "Long (buying breakouts up)", -1: "Short (selling breakouts down)"})], ["By exit", "Exit", grp("why", {"stop": "Stop loss", "close": "Held to the close"})]],
       "tcols": ["Day", "Stock", "Side", "Opening volume", "In", "Entry", "Out", "Exit", "Exit type", "Return on its slice", "Profit"], "tnote": "the last 500 trades",
       "trades": [[f"{t.day:%Y-%m-%d}", t.s, "Long" if t.side > 0 else "Short", f"{t.rel:.1f}×", hm(t.mi), f"${t.ent:.2f}", hm(t.mo), f"${t.ex:.2f}", "stop" if t.why == "stop" else "close", round(t.r, 4), t.pl] for t in X.itertuples()],
       "series": {k: [round(float(v), 1) for v in q.iloc[::5].tolist() + ([q.iloc[-1]] if (len(q) - 1) % 5 else [])] for k, q in E.items() if k != "half"},
       "raw": {"slip_in": round(float(Q.ein.astype(float).mean()), 5), "slip_stop": round(float(Q.sin.astype(float).mean()), 5)}}
json.dump(out, open("sip_stats.json", "w"), separators=(",", ":")); print(json.dumps({k: out[k] for k in ("rows", "years", "kpi", "groups", "raw")}, ensure_ascii=True))
