"""Simulated $100,000 paper account for the crypto trend bot (no broker orders). State: ctrend_paper.json.
Every run it downloads the finished daily closes and dollar volumes of every Binance USDT coin (public data) from 300 days before
the start, plus the T-bill yield for interest on idle cash, and replays them
through crypto.sim with the final settings from fattail/improve.json, opening trades only from the start day. Same code as the backtest,
so a missed run simply catches up. A day counts once its candle has closed (00:00 UTC). python fattail/paper.py"""
import json, os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import crypto as C

STATE, CASH = "ctrend_paper.json", 100_000.0
FIN = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "improve.json")))["final"]


def main():
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    st = json.load(open(STATE)) if os.path.exists(STATE) else {"start": f"{now.normalize():%Y-%m-%d}"}  # today's candle is not finished yet: nothing is backfilled
    s0 = pd.Timestamp(st["start"]); p, qv = C.load(s0 - pd.Timedelta(days=300), extra=st.get("seen", []))  # seen: coins from earlier runs, kept even if Binance drops them
    rate = C.tbill(s0 - pd.Timedelta(days=300))
    e, T, O = C.sim(p, start=s0, qv=qv, rate=rate, **FIN) if len(p) and p.index[-1] >= s0 else (pd.Series(dtype=float, index=pd.DatetimeIndex([])), pd.DataFrame(), [])
    e = e[e.index >= s0]; btc = p.BTC.reindex(e.index)
    fmt = lambda x: round(float(x), 6)
    st.update({"equity": round(float(e.iloc[-1]), 2) if len(e) else CASH, "n": len(T), "wins": int((T.R > 0).sum()) if len(T) else 0, "settings": FIN, "seen": sorted(set(st.get("seen", [])) | set(p.columns) - {"LUNA2"}),
               "hist": {"dates": [f"{d:%Y-%m-%d}" for d in e.index], "equity": [round(float(v), 2) for v in e], "btc": [round(CASH * float(v) / float(btc.iloc[0]), 2) for v in btc] if len(e) else []},
               "trades": [{"coin": t.coin, "in": f"{t.in_:%Y-%m-%d}", "out": f"{t.out:%Y-%m-%d}", "pin": fmt(t.pin), "pout": fmt(t.pout), "R": round(t.R, 2), "pl": round(t.pl, 2), "why": t.why} for t in T.rename(columns={"in": "in_"}).iloc[::-1].itertuples()][:60] if len(T) else [],
               "open": [{"coin": o["coin"], "in": f"{o['in']:%Y-%m-%d}", "pin": fmt(o["pin"]), "stop": fmt(o["stop"]), "value": round(o["value"], 2), "R": round(o["R"], 2), "price": fmt(p[o["coin"]].dropna().iloc[-1])} for o in O],
               "last_day": f"{p.index[-1]:%Y-%m-%d}" if len(p) else None, "updated": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")})
    json.dump(st, open(STATE + ".tmp", "w"), indent=1); os.replace(STATE + ".tmp", STATE)
    print(f"crypto trend: equity ${st['equity']:,.2f}, {st['n']} closed trades, {len(st['open'])} open, starts {st['start']}, last day {st['last_day']}")


if __name__ == "__main__": main()
