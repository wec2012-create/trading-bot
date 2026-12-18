"""Measure real slippage on a random sample of backtest fills: the NBBO price 0.5 s after the first trade through the trigger / stop,
against the price the backtest assumes. python sipbot/spread.py <folder> <trades to sample>"""
import os, sys
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as A
D, N = sys.argv[1], int(sys.argv[2]); T = pd.read_parquet(D + "/trades.parquet"); T = T[T.ent.notna()].sample(N, random_state=1)


def fill(s, day, m, px, buy):
    """Slippage (fraction) of a stop order at px triggered in minute m."""
    t0 = pd.Timestamp(A.et(day, f"{int(m) // 60:02d}:{int(m) % 60:02d}")); q = {"symbols": s, "start": t0.isoformat(), "end": (t0 + pd.Timedelta(seconds=59.9)).isoformat(), "feed": "sip", "limit": 10000, "asof": "-"}; tok = None; hit = None
    for _ in range(4):
        j = A.get("https://data.alpaca.markets/v2/stocks/trades", {**q, **({"page_token": tok} if tok else {})}); bad = A.BADC
        hit = next((x["t"] for x in (j.get("trades") or {}).get(s, []) if (x["p"] >= px if buy else x["p"] <= px) and not bad & set("".join(x.get("c", [])))), None); tok = j.get("next_page_token")
        if hit or not tok: break
    if not hit: return None
    a = pd.Timestamp(hit) + pd.Timedelta(seconds=.5); j = A.get("https://data.alpaca.markets/v2/stocks/quotes", {"symbols": s, "start": (a - pd.Timedelta(seconds=5)).isoformat(), "end": a.isoformat(), "feed": "sip", "limit": 1, "asof": "-", "sort": "desc"}); Q = (j.get("quotes") or {}).get(s)
    if not Q or not Q[0]["bp"] or not Q[0]["ap"] or Q[0]["ap"] <= Q[0]["bp"]: return None
    f = Q[0]["ap"] if buy else Q[0]["bp"]; return (f / px - 1) * (1 if buy else -1), (Q[0]["ap"] - Q[0]["bp"]) / px


def one(x):
    try: e = fill(x.s, x.day, x.mi, x.ent, x.side > 0); z = fill(x.s, x.day, x.mo, x.ex, x.side < 0) if x.why == "stop" and x.mo > x.mi else None
    except (RuntimeError, SystemExit) as err: print(err); return None
    return (x.s, x.day, *(e or (None, None)), *(z or (None, None)))


R = pd.DataFrame([r for r in ThreadPoolExecutor(8).map(one, T.itertuples()) if r], columns=["s", "day", "ein", "esp", "sin", "ssp"]); R.to_parquet(D + "/slip.parquet")
print(R.drop(columns=["s", "day"]).astype(float).describe(percentiles=[.1, .25, .5, .75, .9]).mul(1e4).round(1).to_string()); y = R.day.dt.year >= 2024; print("2024+ mean bp", (R[y][["ein", "sin"]].astype(float).mean() * 1e4).round(1).to_dict())
