"""Download QQQ 5-minute bars (regular hours, SIP feed) from Alpaca's free market-data API into data/orb/QQQ_5m.parquet,
plus daily NQ=F and QQQ closes (Yahoo, unadjusted) used to convert QQQ moves into NQ points.
Needs ALPACA_API_KEY / ALPACA_SECRET_KEY. python orbbot/fetch.py"""
import os, time, requests, pandas as pd, yfinance as yf

H = {"APCA-API-KEY-ID": os.environ["ALPACA_API_KEY"], "APCA-API-SECRET-KEY": os.environ["ALPACA_SECRET_KEY"]}
os.makedirs("data/orb", exist_ok=True); P = "data/orb/QQQ_5m.parquet"
old = pd.read_parquet(P) if os.path.exists(P) else None
start = (old.index[-1] + pd.Timedelta(minutes=5)).isoformat() if old is not None else "2016-01-01T00:00:00Z"
end = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=20)).isoformat()
def bars(tf, start, end):
    rows, tok = [], None
    while True:
        q = {"timeframe": tf, "start": start, "end": end, "feed": "sip", "limit": 10000, "adjustment": "raw"}
        if tok: q["page_token"] = tok
        for i in range(5):
            r = requests.get("https://data.alpaca.markets/v2/stocks/QQQ/bars", headers=H, params=q, timeout=60)
            if r.status_code == 200: break
            time.sleep(3 * (i + 1))
        r.raise_for_status(); j = r.json(); rows += j.get("bars") or []; tok = j.get("next_page_token")
        if not tok: return pd.DataFrame(rows)


df = bars("5Min", start, end)
if len(df):
    df["t"] = pd.to_datetime(df.t); df = df.set_index("t")[["o", "h", "l", "c", "v"]]
    et = df.index.tz_convert("America/New_York"); m = et.hour * 60 + et.minute
    df = df[(m >= 570) & (m < 960)]  # 9:30-16:00 ET bars only
    df = pd.concat([old, df]) if old is not None else df
    df = df[~df.index.duplicated()].sort_index(); df.to_parquet(P)
# 8:30-8:45 ET pre-market volume: CPI / jobs report / other 8:30 releases show up as a spike (news-day detector)
PV = "data/orb/premkt.parquet"; pv_old = pd.read_parquet(PV) if os.path.exists(PV) else None
pstart = (pv_old.index[-1] + pd.Timedelta(days=1)).strftime("%Y-%m-%dT00:00:00Z") if pv_old is not None else "2016-01-01T00:00:00Z"
pm = bars("15Min", pstart, end)
if len(pm):
    pm["t"] = pd.to_datetime(pm.t); et = pm.t.dt.tz_convert("America/New_York")
    pm = pm[(et.dt.hour == 8) & (et.dt.minute == 30)]
    pm = pd.Series(pm.v.values, index=et[pm.index].dt.tz_localize(None).dt.normalize(), name="v830").to_frame()
    pm = pd.concat([pv_old, pm]) if pv_old is not None else pm
    pm[~pm.index.duplicated(keep="last")].sort_index().to_parquet(PV)
d = {}
for k, tk in {"NQ": "NQ=F", "QQQ": "QQQ"}.items():
    s = yf.Ticker(tk).history(period="max", auto_adjust=False)["Close"]; s.index = s.index.tz_localize(None).normalize(); d[k] = s
pd.DataFrame(d).dropna().to_parquet("data/orb/daily.parquet")
x = pd.read_parquet(P); print(len(x), "bars", x.index[0], "->", x.index[-1])
