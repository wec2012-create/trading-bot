"""Backtest of the 0DTE bot. python zdte/backtest.py <folder for the downloads> -> <folder>/trades.parquet (needs data/prop/SPY_5m.parquet)"""
import os, sys
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as Z
S, A = Z.S, Z.A
if __name__ == "__main__":
    D = sys.argv[1]; os.makedirs(D + "/flow", exist_ok=True); os.makedirs(D + "/opt", exist_ok=True); pool = ThreadPoolExecutor(6)
    cal = A.get("https://paper-api.alpaca.markets/v2/calendar", {"start": "2024-02-01", "end": "2026-12-14"}); days = [pd.Timestamp(c["date"]) for c in cal if c["close"] == "16:00"]  # full sessions only
    o = A.bars(S.FUNDS, "1Day", "2024-02-01", "2026-12-14T23:00:00Z"); o["day"] = pd.to_datetime(o.t, utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize(); o = o.pivot_table(index="day", columns="s", values="o")

    def fl(day):
        p = f"{D}/flow/{day:%Y%m%d}.parquet"
        if not os.path.exists(p): Z.flow(day, o.loc[day].to_dict()).to_parquet(p)
        return pd.read_parquet(p)
    F = pd.concat(pool.map(fl, [x for x in days if x in o.index])); print(F.groupby("sym").day.nunique().to_dict(), F.day.min(), flush=True)
    L = S.premium(F).reindex(columns=S.FUNDS); L["lean"] = L.apply(S.agree, axis=1); G = S.spy_signals(pd.read_parquet("data/prop/SPY_5m.parquet"))
    first = F[F.sym == "SPY"].groupby("day").size().index[S.LOOK]; T = []  # all versions start once the premium average exists

    def opt(day, cp, k):
        p = f"{D}/opt/{S.occ('SPY', day, cp, k)}.parquet"
        if not os.path.exists(p):
            q = Z.contract(day, cp, k); (q if q is not None else pd.DataFrame({"c": [], "vw": []})).to_parquet(p)
        q = pd.read_parquet(p); return q if len(q) else None

    def one(day):
        if day not in G.index.get_level_values(0): return []
        l = L.loc[day].lean.to_dict() if day in L.index.get_level_values(0) else {}
        return [{"day": day, "mode": m, **t} for m in ("both", "momentum", "premium") for t in S.day_trades(m, G.loc[day], l, lambda cp, k: opt(day, cp, k))]
    run = [x for x in days if x >= first and x in o.index]; T = pd.DataFrame([t for r in pool.map(one, run) for t in r]); T.to_parquet(D + "/trades.parquet"); L.to_parquet(D + "/lean.parquet"); pd.Series(run, name="day").to_frame().to_parquet(D + "/days.parquet")
    print(len(run), "days from", run[0], T.groupby("mode").size().to_dict(), flush=True)
