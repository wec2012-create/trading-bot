"""Simulated MNQ paper account for the opening-range bot (no broker account needed). State: orb_paper.json.
After each US session (1:00 pm Arizona = 20:00 UTC), replays that day's real NQ futures 5-minute bars (Yahoo NQ=F)
through the exact rules in strategy.py. Days already recorded are never redone. python orbbot/paper.py
News filter: FOMC days (orbbot/fomc.csv) + 8:30 ET pre-market volume spike (QQQ, Alpaca market data, needs API keys)."""
import datetime as dt, json, os, sys, time
import pandas as pd, requests, yfinance as yf
sys.path.insert(0, os.path.dirname(__file__))
import strategy as S

STATE, START = "orb_paper.json", 10_000.0


def premarket_rel():
    H = {"APCA-API-KEY-ID": os.environ["ALPACA_API_KEY"], "APCA-API-SECRET-KEY": os.environ["ALPACA_SECRET_KEY"]}
    start = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=50)).strftime("%Y-%m-%dT00:00:00Z")
    end = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=20)).isoformat()
    rows, tok = [], None
    while True:
        q = {"timeframe": "15Min", "start": start, "end": end, "feed": "sip", "limit": 10000}
        if tok: q["page_token"] = tok
        r = requests.get("https://data.alpaca.markets/v2/stocks/QQQ/bars", headers=H, params=q, timeout=60); r.raise_for_status()
        j = r.json(); rows += j.get("bars") or []; tok = j.get("next_page_token")
        if not tok: break
    pm = pd.DataFrame(rows); pm["t"] = pd.to_datetime(pm.t); et = pm.t.dt.tz_convert("America/New_York")
    pm = pm[(et.dt.hour == 8) & (et.dt.minute == 30)]
    pv = pd.Series(pm.v.values, index=et[pm.index].dt.tz_localize(None).dt.normalize())
    return S.news_rel(pv)


def main():
    now = pd.Timestamp.now(tz="UTC")
    S0 = json.load(open(STATE)) if os.path.exists(STATE) else {
        "start": f"{(now.tz_convert('America/New_York') + pd.Timedelta(days=1)).normalize():%Y-%m-%d}",
        "days": [], "hist": {"dates": [], "equity": []}}
    nq = None
    for i in range(3):
        nq = yf.Ticker("NQ=F").history(period="5d", interval="5m")
        if len(nq): break
        time.sleep(10)
    nq = nq.rename(columns={"Open": "o", "High": "h", "Low": "l", "Close": "c", "Volume": "v"})[list("ohlcv")].tz_convert("UTC")
    b = S.prep(nq); b = b[(b.etm >= 570) & (b.etm < 960)]
    done = {d["day"] for d in S0["days"]}
    todo = [d for d in sorted(b.day.unique()) if f"{d:%Y-%m-%d}" >= S0["start"] and f"{d:%Y-%m-%d}" not in done
            and now >= d.tz_localize("UTC") + pd.Timedelta(hours=20, minutes=10)]  # session over (1:00 pm AZ) + data lag
    if todo:
        rel = premarket_rel(); fomc = S.fomc_days()
        one = pd.Series(1.0, index=pd.DatetimeIndex(todo))
        for d in todo:
            t = S.run(b[b.day == d], one, rel, fomc)
            r = t.iloc[0].to_dict() if len(t) else {"day": d, "skip": "no data"}
            rec = {"day": f"{d:%Y-%m-%d}", "news_x": round(float(rel.get(d, 0) or 0), 1), "fomc": d in fomc}
            for k in ("side", "entry", "stop", "exit", "risk_pts", "why", "pnl", "skip"):
                v = r.get(k)
                if v is not None and v == v: rec[k] = v.item() if hasattr(v, "item") else v
            if "t_entry" in r and r["t_entry"] == r["t_entry"]: rec["t_entry"] = str(r["t_entry"])
            S0["days"].insert(0, rec); print(rec)
    eq = START + sum(d.get("pnl", 0) for d in S0["days"])
    for d in sorted(S0["days"], key=lambda x: x["day"]):
        if d["day"] not in S0["hist"]["dates"]:
            S0["hist"]["dates"].append(d["day"])
            S0["hist"]["equity"].append(round(START + sum(x.get("pnl", 0) for x in S0["days"] if x["day"] <= d["day"]), 2))
    S0["equity"] = round(eq, 2); S0["updated"] = now.isoformat(timespec="seconds"); S0["days"] = S0["days"][:400]
    json.dump(S0, open(STATE, "w"), indent=1)
    print(f"ORB paper: equity ${eq:,.2f}, {sum('pnl' in d for d in S0['days'])} trades, {len(todo)} new day(s)")


if __name__ == "__main__":
    main()
