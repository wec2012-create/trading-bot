"""Simulated paper accounts for the crypto trend bot (no broker orders):
  ctrend_paper.json  $100,000 with the final settings from fattail/improve.json
  moon_paper.json    $150 "moonshot": the same bot with leverage (crypto.MOON), started 2026-12-28
  small_paper.json   $100,000 small-coin experiment (crypto.SMALL: coins ranked 21-100), started on its first run
Every run it downloads the finished daily candles of every Binance USDT coin (public data) from 300 days before the start, plus the
T-bill yield for interest on idle cash, and replays them through crypto.sim, opening trades only from the start day. Same code as the
backtest, so a missed run simply catches up. A day counts once its candle has closed (00:00 UTC). python fattail/paper.py"""
import json, os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import crypto as C

FIN = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "improve.json")))["final"]
ACCOUNTS = [("ctrend_paper.json", 100_000.0, FIN, "crypto trend"), ("moon_paper.json", 150.0, {**FIN, **C.MOON}, "moonshot"),
            ("small_paper.json", 100_000.0, {**FIN, **C.SMALL}, "small coins")]


def main():
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    S = {f: json.load(open(f)) if os.path.exists(f) else {"start": f"{now.normalize():%Y-%m-%d}"} for f, *_ in ACCOUNTS}  # today's candle is not finished yet: nothing is backfilled
    s_min = min(pd.Timestamp(st["start"]) for st in S.values()); seen = sorted({c for st in S.values() for c in st.get("seen", [])})
    p, qv, lo = C.load(s_min - pd.Timedelta(days=300), extra=seen, lows=True)  # seen: coins from earlier runs, kept even if Binance drops them
    rate = C.tbill(s_min - pd.Timedelta(days=300)); fmt = lambda x: round(float(x), 6) if pd.notna(x) else None
    for f, cash, kw, name in ACCOUNTS:
        st = S[f]; s0 = pd.Timestamp(st["start"]); k = cash / 1e5
        e, T, O = C.sim(p, start=s0, qv=qv, lo=lo, rate=rate, **kw) if len(p) and p.index[-1] >= s0 else (pd.Series(dtype=float, index=pd.DatetimeIndex([])), pd.DataFrame(), [])
        sw = e.attrs.get("switched"); e = e[e.index >= s0] * k; btc = p.BTC.reindex(e.index)
        st.update({"cash0": cash, "equity": round(float(e.iloc[-1]), 2) if len(e) else cash, "n": len(T), "wins": int((T.R > 0).sum()) if len(T) else 0, "settings": kw,
                   "seen": sorted(set(st.get("seen", [])) | set(p.columns) - {"LUNA2"}),
                   "hist": {"dates": [f"{d:%Y-%m-%d}" for d in e.index], "equity": [round(float(v), 2) for v in e], "btc": [round(cash * float(v) / float(btc.iloc[0]), 2) for v in btc] if len(e) else []},
                   "trades": [{"coin": t.coin, "in": f"{t.in_:%Y-%m-%d}", "out": f"{t.out:%Y-%m-%d}", "pin": fmt(t.pin), "pout": fmt(t.pout), "R": round(t.R, 2) if pd.notna(t.R) else None, "pl": round(t.pl * k, 2), "why": t.why} for t in T.rename(columns={"in": "in_"}).iloc[::-1].itertuples()][:60] if len(T) else [],
                   "open": [{"coin": o["coin"], "in": f"{o['in']:%Y-%m-%d}", "pin": fmt(o["pin"]), "stop": fmt(o["stop"]), "value": round(o["value"] * k, 2), "R": round(o["R"], 2), "price": fmt(p[o["coin"]].dropna().iloc[-1])} for o in O],
                   "last_day": f"{p.index[-1]:%Y-%m-%d}" if len(p) else None, "updated": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")})
        if f.startswith("moon"): st.update({"phase": "liquidated" if len(e) and e.iloc[-1] <= 0 else "scaling" if sw is not None else "moonshot", "switched": f"{sw:%Y-%m-%d}" if sw is not None else None,
                                            "exposure": round(sum(o["value"] for o in O) * k / max(float(e.iloc[-1]), 1e-9), 2) if len(e) and O else 0.0})
        json.dump(st, open(f + ".tmp", "w"), indent=1); os.replace(f + ".tmp", f)
        print(f"{name}: equity ${st['equity']:,.2f}, {st['n']} closed trades, {len(st['open'])} open, starts {st['start']}, last day {st['last_day']}" + (f", phase {st['phase']}" if "phase" in st else ""))


if __name__ == "__main__": main()
