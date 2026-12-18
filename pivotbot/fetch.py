"""QQQ 5-minute bars with extended hours (4 am - 8 pm ET), Alpaca SIP, raw prices -> <folder>/QQQ_ext5m.parquet. python pivotbot/fetch.py <folder>"""
import os, sys, time, requests, pandas as pd
H = {"APCA-API-KEY-ID": os.environ["ALPACA_API_KEY"], "APCA-API-SECRET-KEY": os.environ["ALPACA_SECRET_KEY"]}; P = sys.argv[1] + "/QQQ_ext5m.parquet"; rows, tok = [], None
while True:
    q = {"timeframe": "5Min", "start": "2016-01-01T00:00:00Z", "end": "2026-12-14T23:59:00Z", "feed": "sip", "limit": 10000, "adjustment": "raw", **({"page_token": tok} if tok else {})}
    for k in range(6):
        r = requests.get("https://data.alpaca.markets/v2/stocks/QQQ/bars", headers=H, params=q, timeout=60)
        if r.status_code == 200: break
        time.sleep(5 * (k + 1))
    r.raise_for_status(); j = r.json(); rows += j.get("bars") or []; tok = j.get("next_page_token"); time.sleep(0.5)
    if not tok: break
d = pd.DataFrame(rows); d.index = pd.to_datetime(d.pop("t"), utc=True); d[["o", "h", "l", "c", "v"]].to_parquet(P); print(len(d), d.index[0], d.index[-1])
