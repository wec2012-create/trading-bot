"""Simulated $100,000 paper account for the NQ pivot-break bot (2 MNQ, no broker orders). State: pivot_paper.json.
Every run it adds the newest finished real NQ futures 5-minute bars (Yahoo NQ=F, delayed) to data/pivot/NQ_5m.parquet, which keeps
them for good (Yahoo only serves 60 days), then replays every bar since the start through strategy.py. Bars are only ever added,
so a session's result never changes once it is recorded. A session runs 6 pm - 5 pm New York time and is counted after it closes."""
import json, os, sys
import pandas as pd, yfinance as yf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import strategy as S

STATE, BARS, CASH = "pivot_paper.json", "data/pivot/NQ_5m.parquet", 100_000.0
ET = "America/New_York"
sd = lambda ts: (pd.DatetimeIndex(ts).tz_convert(ET) + pd.Timedelta(hours=6)).tz_localize(None).normalize()  # session date


def bars(start):
    x = yf.download("NQ=F", period="60d", interval="5m", prepost=True, progress=False, auto_adjust=False)
    if x is None or not len(x): raise SystemExit("no NQ=F bars from Yahoo")
    x.columns = [c[0].lower()[0] for c in x.columns]; x = x[["o", "h", "l", "c"]].dropna(); x.index = x.index.tz_convert("UTC")
    x = x[x.index + pd.Timedelta(minutes=7) <= pd.Timestamp.now(tz="UTC")]  # finished bars only
    old = pd.read_parquet(BARS) if os.path.exists(BARS) else x.iloc[:0]
    new = x[(x.index > old.index[-1]) if len(old) else (x.index >= start)]
    b = pd.concat([old, new]); os.makedirs(os.path.dirname(BARS), exist_ok=True); b.to_parquet(BARS); return b


def main():
    now = pd.Timestamp.now(tz=ET)
    st = json.load(open(STATE)) if os.path.exists(STATE) else {"start": f"{sd([now])[0] + pd.offsets.BDay(1):%Y-%m-%d}"}
    t0 = pd.Timestamp(st["start"]).tz_localize(ET) - pd.Timedelta(hours=6)  # 6 pm New York time the evening before the first session
    b = bars(t0 - pd.Timedelta(days=4))  # four days of warm-up for the pivots and the ATR
    T, pos = S.run(b) if len(b) > 50 else (pd.DataFrame(), None)
    T = T[T.ti >= t0] if len(T) else T
    done = [d for d in pd.date_range(st["start"], sd([now])[0]) if d.dayofweek < 5 and now >= d.tz_localize(ET) + pd.Timedelta(hours=17, minutes=15) and len(b) and b.index[-1] >= (d.tz_localize(ET) + pd.Timedelta(hours=16, minutes=50)).tz_convert("UTC")]
    pnl = T.pnl.groupby(sd(T.to)).sum() if len(T) else pd.Series(dtype=float)
    px = b.c.groupby(sd(b.index)).last() if len(b) else pd.Series(dtype=float); p0 = b.c[b.index < t0].iloc[-1] if len(b) and (b.index < t0).any() else None
    done = [d for d in done if d in px.index]; eq = [round(CASH + float(pnl[pnl.index <= d].sum()), 2) for d in done]
    closed = T[sd(T.to) <= done[-1]] if done and len(T) else T.iloc[:0] if len(T) else T
    hm = lambda ts: ts.tz_convert(ET).strftime("%Y-%m-%d %H:%M")
    st.update({"equity": eq[-1] if eq else CASH, "n": int(len(closed)), "wins": int((closed.pnl > 0).sum()) if len(closed) else 0,
               "hist": {"dates": [f"{d:%Y-%m-%d}" for d in done], "equity": eq, "nq": [round(CASH * float(px[d]) / float(p0), 2) for d in done] if p0 else []},
               "trades": [{"in": hm(t.ti), "out": hm(t.to), "dir": int(t.dir), "entry": round(t.entry, 2), "exit": round(t.exit, 2), "risk": round(t.risk, 2), "why": "reversed" if t.why == "reverse" else "runner stop" if t.hit else "stop", "pts": round(t.pts, 2), "pnl": round(t.pnl, 2)} for t in closed.iloc[::-1][:40].itertuples()],
               "open": {"dir": pos["dir"], "entry": round(pos["entry"], 2), "stop": round(pos["stop"], 2), "tp": None if pos["hit"] else round(pos["tp"], 2), "since": hm(b.index[pos["bar"]])} if pos and b.index[pos["bar"]] >= t0 else None,
               "last_bar": hm(b.index[-1]) if len(b) else None, "updated": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")})
    json.dump(st, open(STATE + ".tmp", "w"), indent=1); os.replace(STATE + ".tmp", STATE)
    print(f"NQ pivot bot: equity ${st['equity']:,.2f}, {st['n']} trades, {len(done)} session(s), starts {st['start']}, last bar {st['last_bar']}")


if __name__ == "__main__": main()
