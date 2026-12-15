"""5-minute regular-hours bars (Alpaca SIP feed, free) for SPY and QQQ -> data/prop/{SYM}_5m.parquet, incremental.
Needs ALPACA_API_KEY / ALPACA_SECRET_KEY. python propbot/fetch.py"""
import os, shutil, time, requests, pandas as pd

H = {"APCA-API-KEY-ID": os.environ["ALPACA_API_KEY"], "APCA-API-SECRET-KEY": os.environ["ALPACA_SECRET_KEY"]}
os.makedirs("data/prop", exist_ok=True)


def bars(sym, start, end):
    rows, tok = [], None
    while True:
        q = {"timeframe": "5Min", "start": start, "end": end, "feed": "sip", "limit": 10000, "adjustment": "raw"}
        if tok: q["page_token"] = tok
        for i in range(5):
            r = requests.get(f"https://data.alpaca.markets/v2/stocks/{sym}/bars", headers=H, params=q, timeout=60)
            if r.status_code == 200: break
            time.sleep(3 * (i + 1))
        r.raise_for_status(); j = r.json(); rows += j.get("bars") or []; tok = j.get("next_page_token")
        if not tok: return pd.DataFrame(rows)


for sym in ("SPY", "QQQ"):
    P = f"data/prop/{sym}_5m.parquet"
    if sym == "QQQ" and not os.path.exists(P) and os.path.exists("data/orb/QQQ_5m.parquet"): shutil.copy("data/orb/QQQ_5m.parquet", P)
    old = pd.read_parquet(P) if os.path.exists(P) else None
    start = (old.index[-1] + pd.Timedelta(minutes=5)).isoformat() if old is not None else "2016-01-01T00:00:00Z"
    df = bars(sym, start, (pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=20)).isoformat())
    if len(df):
        df["t"] = pd.to_datetime(df.t); df = df.set_index("t")[["o", "h", "l", "c", "v"]]
        et = df.index.tz_convert("America/New_York"); m = et.hour * 60 + et.minute
        df = df[(m >= 570) & (m < 960)]
        df = pd.concat([old, df]) if old is not None else df
        df = df[~df.index.duplicated()].sort_index(); df.to_parquet(P)
    x = pd.read_parquet(P); print(sym, len(x), "bars", x.index[0], "->", x.index[-1])
