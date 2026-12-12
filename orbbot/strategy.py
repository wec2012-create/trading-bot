"""Opening-range breakout on Micro Nasdaq (MNQ, $2/point), the user's rules:
  range = high/low of 9:30-9:45 ET (7:30-7:45 Arizona in winter, 6:30-6:45 in summer: always the first 15 min of the US open)
  first 5-min candle that CLOSES above the high -> buy (below the low -> sell), filled at that close + 1 tick
  stop = other side of the range; skip the day if the stop is > 100 points away; target = 1.5 x risk
  flat by 1:00 pm Arizona (20:00 UTC); 1 trade/day, 1 contract; skip big-news days.
Backtest data: QQQ 5-min bars (Alpaca SIP), converted to NQ points with the prior day's NQ/QQQ price ratio.
Costs: 1 tick (0.25 pt) slippage on entry and on stop exits + $1.24 commission/fees per round trip.
If a bar touches both stop and target, the stop is assumed (conservative)."""
import os
import numpy as np
import pandas as pd

PT, TICK, FEES = 2.0, 0.25, 1.24
BASE = dict(target=1.5, stop="range", max_risk=100, news=True, news_x=3.0, exit_utc=20 * 60, follow_first=False, rvol=0.0, max_risk_pct=None)


def prep(b):
    """Add ET day, ET minute-of-day and bar-end UTC minute to 5-min bars indexed in UTC."""
    et = b.index.tz_convert("America/New_York")
    return b.assign(day=et.tz_localize(None).normalize(), etm=et.hour * 60 + et.minute,
                    utcm=b.index.hour * 60 + b.index.minute + 5)


def news_rel(pv):
    """8:30-8:45 ET pre-market volume vs. its trailing 20-day median (before today). > news_x = big-news morning."""
    return pv / pv.rolling(20, min_periods=10).median().shift(1)


def load():
    b = pd.read_parquet("data/orb/QQQ_5m.parquet")
    d = pd.read_parquet("data/orb/daily.parquet"); ratio = (d.NQ / d.QQQ).shift(1)
    pv = pd.read_parquet("data/orb/premkt.parquet").v830
    return prep(b), ratio, news_rel(pv), fomc_days()


def fomc_days():
    return set(pd.to_datetime(pd.read_csv(os.path.join(os.path.dirname(__file__), "fomc.csv")).date))


def run(b, ratio, rel, fomc, **kw):
    p = {**BASE, **kw}; out = []
    ov = b[b.etm < 585].groupby("day").v.sum(); p["_ov"] = ov.rolling(14).mean().shift(1)
    for day, g in b.groupby("day", sort=True):
        k = ratio.asof(day) if len(ratio) else np.nan
        if not np.isfinite(k): continue
        news = day in fomc or rel.get(day, 0) > p["news_x"]
        if p["news"] and news: out.append({"day": day, "skip": "news"}); continue
        rng = g[g.etm < 585]
        if len(rng) < 3 or rng.etm.iloc[0] != 570: continue
        hi, lo = rng.h.max() * k, rng.l.min() * k
        first = np.sign(rng.c.iloc[0] - rng.o.iloc[0])  # direction of the first 5-min candle
        if p["rvol"]:  # opening-range volume vs. its trailing 14-day average (computed before today)
            rv = rng.v.sum() / p["_ov"].get(day, np.nan)
            if not rv > p["rvol"]: continue
        post = g[(g.etm >= 585) & (g.utcm <= p["exit_utc"])]
        if post.empty: continue
        o, h, l, c = (post[x].values * k for x in "ohlc")
        tr = None
        for i in range(len(post)):
            if c[i] > hi: side = 1
            elif c[i] < lo: side = -1
            else: continue
            if p["follow_first"] and side != first: tr = {"day": day, "skip": "dir"}; break
            entry = c[i] + side * TICK
            stop = (lo if side == 1 else hi) if p["stop"] == "range" else (hi + lo) / 2
            risk = (entry - stop) * side
            cap = p["max_risk_pct"] * entry if p["max_risk_pct"] else p["max_risk"]
            if risk <= 0 or risk > cap: tr = {"day": day, "skip": "risk"}; break
            tgt = entry + side * p["target"] * risk if p["target"] else None
            ex, why = c[-1], "time"
            for j in range(i + 1, len(post)):
                if (l[j] <= stop) if side == 1 else (h[j] >= stop):
                    ex = (min(o[j], stop) if side == 1 else max(o[j], stop)) - side * TICK; why = "stop"; break
                if tgt is not None and ((h[j] >= tgt) if side == 1 else (l[j] <= tgt)):
                    ex = max(o[j], tgt) if side == 1 else min(o[j], tgt); why = "target"; break
            pnl = (ex - entry) * side * PT - FEES
            tr = {"day": day, "side": side, "entry": round(entry, 2), "stop": round(stop, 2), "exit": round(ex, 2),
                  "risk_pts": round(risk, 2), "why": why, "pnl": round(pnl, 2), "t_entry": post.index[i]}
            break
        out.append(tr or {"day": day, "skip": "no breakout"})
    return pd.DataFrame(out)


def stats(t, days, label=""):
    t = t[t.get("pnl").notna()] if "pnl" in t else t.iloc[:0]
    d = t.groupby("day").pnl.sum().reindex(days, fill_value=0.0)
    sh = d.mean() / d.std() * 252 ** .5 if d.std() > 0 else 0
    eq = d.cumsum(); dd = (eq - eq.cummax()).min()
    return {"label": label, "trades": len(t), "win%": round((t.pnl > 0).mean() * 100, 1) if len(t) else 0,
            "$/yr": round(d.sum() / (len(days) / 252)), "avg$": round(t.pnl.mean(), 1) if len(t) else 0,
            "sharpe": round(sh, 2), "maxDD$": round(dd)}
