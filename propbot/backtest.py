"""Backtest the ten prop-firm strategies (propbot/strategies.py) and simulate prop-firm challenges.
-> prop_equity.csv (daily growth of $100k at 1x, each strategy) and prop_stats.json. python propbot/backtest.py
Challenges, started every month (each is a separate attempt), sized so the strategy runs at 10%/yr volatility:
  intraday -> Topstep-style $50k: pass at +$3,000 (6%), fail if the balance falls $2,000 (4%) below its highest
              end-of-day value (the floor stops rising once it reaches the starting balance)
  swing    -> FTMO-style $100k: pass at +10%, fail at -10% from the start or a -5% day"""
import json, os, sys
import numpy as np, pandas as pd, yfinance as yf
sys.path.insert(0, os.path.dirname(__file__))
import strategies as S

META = {  # published (for the out-of-sample check), instrument, kind
    "noise": ("2024-05", "SPY", "intraday"), "vwap": ("2023-09", "QQQ", "intraday"), "orb5": ("2023-04", "QQQ", "intraday"),
    "gao": ("2014-08", "SPY", "intraday"), "gap": (None, "SPY", "intraday"),
    "crsi": ("2009-01", "SPY", "swing"), "d7": ("2008-01", "SPY", "swing"), "ibs": (None, "SPY", "swing"),
    "tom": ("2008-03", "SPY", "swing"), "r3": ("2009-01", "SPY", "swing"), "rsi2": ("2008-01", "SPY", "swing")}
VOL = 0.10


def stats(r, n=None):
    r = r.dropna(); eq = (1 + r).cumprod(); yrs = len(r) / 252
    out = {"cagr": float(eq.iloc[-1] ** (1 / yrs) - 1), "sh": float(r.mean() / r.std() * 252 ** .5) if r.std() else 0.0,
           "dd": float((eq / eq.cummax() - 1).min()), "vol": float(r.std() * 252 ** .5)}
    if n is not None:
        nn = n.reindex(r.index).fillna(0); out["tpy"] = float(nn.sum() / yrs)
        act = r[nn > 0] if nn.sum() else r[r != 0]; out["win"] = float((act > 0).mean()) if len(act) else 0.0
    return out


def challenge(r, kind):
    lev = VOL / (r.std() * 252 ** .5); x = r * lev; res = []
    for s in range(0, len(x) - 21, 21):
        bal, peak, out = 1.0, 1.0, None
        for j in range(s, len(x)):
            d = x.iloc[j]
            if kind == "swing" and d <= -0.05: out = ("fail", j - s + 1); break
            bal *= 1 + d
            if kind == "intraday":
                if bal >= 1.06: out = ("pass", j - s + 1); break
                peak = max(peak, bal)
                if bal <= min(peak - 0.04, 1.0): out = ("fail", j - s + 1); break
            else:
                if bal >= 1.10: out = ("pass", j - s + 1); break
                if bal <= 0.90: out = ("fail", j - s + 1); break
        if out: res.append(out)
    R = pd.DataFrame(res, columns=["o", "d"])
    p = R[R.o == "pass"]; f = R[R.o == "fail"]
    return {"lev": float(lev), "n": len(R), "pass": float((R.o == "pass").mean()) if len(R) else None,
            "days_pass": float(p.d.median()) if len(p) else None, "days_fail": float(f.d.median()) if len(f) else None}


if __name__ == "__main__":
    R, N, G, LC, TW = {}, {}, {}, {}, {}
    for sym in ("SPY", "QQQ"):
        df = pd.read_parquet(f"data/prop/{sym}_5m.parquet")
        for k, fn in {"SPY": {"noise": S.noise, "gao": S.gao, "gap": S.gap}, "QQQ": {"vwap": S.vwap, "orb5": S.orb5}}[sym].items():
            R[k], N[k] = fn(df)
            ic = S.IC; S.IC = 0.0; G[k] = stats(fn(df)[0]); S.IC = ic / 2; LC[k] = stats(fn(df)[0]); S.IC = ic  # before costs / half costs
    d = yf.Ticker("SPY").history(period="max", auto_adjust=True)[["Open", "High", "Low", "Close"]].dropna()
    d.index = d.index.tz_localize(None).normalize()
    now = pd.Timestamp.now(tz="America/New_York"); d = d.loc[:now.normalize().tz_localize(None) - pd.Timedelta(days=0 if now.hour >= 16 else 1)]
    for k, (r, n, pos) in S.swing_all(d).items():
        st = pos.ne(0).idxmax(); R[k], N[k] = r.loc[st:], n.loc[st:]
        h = pos.shift(1).fillna(0); tid = (pos.diff() > 0).cumsum(); m = (h > 0) | (pos.diff() > 0)  # per-trade win rate
        TW[k] = float(((1 + r[m]).groupby(tid[m]).prod() - 1 > 0).mean())
    sc, fi = S.SC, S.FIN; S.SC = S.FIN = 0.0
    for k, (r, n, pos) in S.swing_all(d).items(): G[k] = stats(r.loc[R[k].index[0]:])
    S.SC, S.FIN = sc, fi
    out = {}
    for k in META:
        pub, sym, kind = META[k]; r = R[k]; s = stats(r, N[k])
        s.update(start=f"{r.index[0]:%Y-%m-%d}", sym=sym, kind=kind, pub=pub, chal=challenge(r, kind),
                 since16=stats(r.loc["2016":], N[k]), y5=stats(r.loc[r.index[-1] - pd.DateOffset(years=5):]),
                 y3=stats(r.loc[r.index[-1] - pd.DateOffset(years=3):]), y1=stats(r.loc[r.index[-1] - pd.DateOffset(years=1):]))
        s["gross"] = G[k]
        if k in LC: s["half"] = LC[k]
        if k in TW: s["win"] = TW[k]
        if pub and (r.index >= pub).sum() > 120: s["post"] = stats(r.loc[pub:], N[k])
        out[k] = s
        c = s["chal"]; p = s.get("post")
        print(f"{k:5} {sym} {kind:8} from {s['start'][:7]} CAGR {s['cagr']:6.1%} Sh {s['sh']:5.2f} DD {s['dd']:5.0%} vol {s['vol']:4.0%} "
              f"trades/yr {s['tpy']:5.0f} win {s['win']:4.0%} | since2016 Sh {s['since16']['sh']:5.2f} | 3Y {s['y3']['sh']:5.2f} 1Y {s['y1']['sh']:5.2f} | "
              f"gross Sh {G[k]['sh']:5.2f} half-cost Sh {LC[k]['sh'] if k in LC else float('nan'):5.2f} | post-pub {'' if not p else f'{p['cagr']:.1%} Sh {p['sh']:.2f}'} | prop {c['lev']:.1f}x pass {c['pass']:.0%} "
              f"in {c['days_pass'] or 0:.0f}d (fail {c['days_fail'] or 0:.0f}d)")
    E = (1 + pd.DataFrame(R).loc["1994":]).cumprod() * 100_000
    for k in E: E.loc[:R[k].index[0] - pd.Timedelta(days=1), k] = None
    E.index.name = "date"; E.round(2).to_csv("prop_equity.csv")
    json.dump({"asof": f"{E.index[-1]:%Y-%m-%d}", "s": out}, open("prop_stats.json", "w"), indent=1)
