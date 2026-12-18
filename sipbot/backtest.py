"""Backtest of the stocks-in-play opening-range bot. Run after data.py: python sipbot/backtest.py <folder>  -> <folder>/trades.parquet"""
import glob, json, os, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as A, strategy as S


def candidates(d, sp):
    """d: daily bars (s, day, o h l c v). Adds avgvol, atr (14 sessions BEFORE the day) and ok (passes the filters known before the open)."""
    d = d.sort_values(["s", "day"]).reset_index(drop=True); g = d.groupby("s"); pc = g.c.shift(1)
    d["tr"] = np.maximum(d.h, pc.fillna(d.h)) - np.minimum(d.l, pc.fillna(d.l))
    for k, x in (("avgvol", "v"), ("atr", "tr")): d[k] = g[x].transform(lambda z: z.rolling(S.LOOK).mean().shift(1))
    n = g.cumcount(); x = d.merge(sp.rename(columns={"d": "day"}).drop_duplicates().assign(sp=1), on=["s", "day"], how="left").sp.fillna(0)
    d["split"] = x.groupby(d.s).transform(lambda z: z.rolling(S.LOOK + 1, min_periods=1).max()) > 0
    gap = (d.day - g.day.shift(S.LOOK)).dt.days  # 14 sessions must span under 40 days (reused tickers, long halts)
    d["ok"] = (d.avgvol >= S.MINVOL) & (d.atr > S.MINATR) & ~d.split & (n >= S.LOOK) & (gap < 40); return d


def picks(d, op):
    """op: opening bars (s, day, o h l c v). The day's top 20 by relative opening volume."""
    m = d.merge(op.rename(columns={k: "r" + k for k in "ohlcv"}), on=["s", "day"], how="left").sort_values(["s", "day"])
    m["rv0"] = m.rv.fillna(0); m["base"] = m.groupby("s").rv0.transform(lambda z: z.rolling(S.LOOK).mean().shift(1)); m["rel"] = m.rv / m.base
    e = m[m.ok & (m.ro > S.MINPX) & (m.rel >= S.MINREL) & np.isfinite(m.rel)].copy(); e["elig"] = e.groupby("day").s.transform("size")
    e["rank"] = e.groupby("day").rel.rank(ascending=False, method="first"); e = e[e["rank"] <= S.TOP].copy()
    e["side"] = np.sign(e.rc - e.ro).astype(int); e["trig"] = np.where(e.side > 0, e.rh, e.rl); return e


def trade_day(day, close, e, cache=None):
    e = e[e.side != 0]
    if not len(e): return []
    if cache and os.path.exists(cache): b = pd.read_parquet(cache)
    else:
        b = A.bars(sorted(e.s), "1Min", A.et(day, "09:35"), (pd.Timestamp(A.et(day, close)) - pd.Timedelta(seconds=1)).isoformat())
        if cache: b.to_parquet(cache)
    t = pd.to_datetime(b.t, utc=True).dt.tz_convert("America/New_York"); b["m"] = t.dt.hour * 60 + t.dt.minute; G = dict(tuple(b.groupby("s"))); out = []
    for x in e.itertuples():
        r = S.simulate(G[x.s][["m", "o", "h", "l", "c"]].values.astype(float), x.side, x.trig, x.atr, lambda m: A.ticks(x.s, day, m)) if x.s in G else None
        out.append((x.s, day, x.side, x.rel, x.atr, x.trig, int(x.rank)) + (r or (np.nan,) * 4 + ("",)))
    return out


COLS = ["s", "day", "side", "rel", "atr", "trig", "rank", "mi", "ent", "mo", "ex", "why"]
if __name__ == "__main__":
    D = sys.argv[1]; pool = ThreadPoolExecutor(10)
    d = pd.concat(pd.read_parquet(f) for f in glob.glob(D + "/d/*.parquet")).drop_duplicates(["s", "t"]); d["day"] = pd.to_datetime(d.t, utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    cal = A.get("https://paper-api.alpaca.markets/v2/calendar", {"start": "2015-11-20", "end": "2026-12-15"}); cal = {pd.Timestamp(c["date"]): c["close"] for c in cal}
    d = S.drop_funds(d, json.load(open(D + "/assets.json")))
    d = candidates(d[d.day.isin(cal.keys())].drop(columns="t"), pd.read_parquet(D + "/splits.parquet")); print(len(d), "stock-days,", int(d.ok.sum()), "candidates", flush=True)
    r = d.sort_values(["s", "day"], ascending=[True, False]); need = r.ok.astype(int).groupby(r.s).transform(lambda z: z.rolling(S.LOOK + 1, min_periods=1).max()) > 0
    W = {k: sorted(v.s) for k, v in r[need].groupby("day")}; print(len(W), "days,", np.mean([len(v) for v in W.values()]), "names a day", flush=True)

    def opening(x):
        day, syms = x; p = f"{D}/open/{day:%Y%m%d}.parquet"
        if not os.path.exists(p): pd.concat(A.bars(syms[i:i + 2000], "5Min", A.et(day, "09:30"), A.et(day, "09:34:59")) for i in range(0, len(syms), 2000)).to_parquet(p)
        return pd.read_parquet(p).assign(day=day)
    op = pd.concat(pool.map(opening, W.items())).drop(columns="t").drop_duplicates(["s", "day"]); print("opening bars", len(op), flush=True)
    e = picks(d, op); e = e[e.day >= "2016-01-01"]; e.to_parquet(D + "/picks.parquet"); print(len(e), "picks", e.day.nunique(), "days", flush=True)

    os.makedirs(D + "/min", exist_ok=True)

    def one(x):
        day, g = x; p = f"{D}/min/t{day:%Y%m%d}.parquet"
        if not os.path.exists(p): pd.DataFrame(trade_day(day, cal[day], g, f"{D}/min/b{day:%Y%m%d}.parquet"), columns=COLS).to_parquet(p)
        return pd.read_parquet(p)
    T = pd.concat(pool.map(one, e.groupby("day"))); T.to_parquet(D + "/trades.parquet"); print(len(T), "orders,", int(T.ent.notna().sum()), "filled", flush=True)
