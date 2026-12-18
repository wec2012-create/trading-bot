"""Simulated $100,000 paper account for the stocks-in-play opening-range bot (no broker orders). State: sip_paper.json.
After each US session it replays the day's real 1-minute prices through the same code as the backtest, in whole shares, with commission
and the measured slippage. Every finished session since the last run is processed, so missed runs catch up. python sipbot/paper.py"""
import json, os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import backtest as B, data as A, strategy as S

STATE, CASH = "sip_paper.json", 100_000.0


def book(st, day, T, spy):
    """Add one session: T = rows of backtest.COLS."""
    eq0, g0, rows, pnl, gross = st["equity"], st["hist"]["gross"][-1] if st["hist"]["gross"] else CASH, [], 0.0, 0.0
    for x in T.itertuples():
        r = {"s": x.s, "side": int(x.side), "rel": round(float(x.rel), 1), "trig": round(float(x.trig), 2)}
        if x.ent == x.ent:
            lev = S.leverage(x.ent, x.atr); n = int(eq0 / S.TOP * lev / x.ent); k = g0 / S.TOP * lev / x.ent
            mv = x.side * (x.ex - x.ent); p = n * (mv - S.SLIP * (x.ent + x.ex * (x.why == "stop")) - 2 * S.COMM); pnl += p; gross += k * (mv - 2 * S.COMM)
            r.update(n=n, ent=round(float(x.ent), 2), ex=round(float(x.ex), 2), mi=int(x.mi), mo=int(x.mo), why=x.why, pnl=round(p, 2))
        rows.append(r)
    st["equity"] = round(eq0 + pnl, 2); h = st["hist"]; h["dates"].append(f"{day:%Y-%m-%d}"); h["equity"].append(st["equity"]); h["gross"].append(round(g0 + gross, 2)); h["spy"].append(round(CASH * spy, 2))
    st["filled"] += sum("n" in r for r in rows); st["wins"] += sum(r.get("pnl", 0) > 0 for r in rows)
    st["days"] = [{"day": f"{day:%Y-%m-%d}", "pnl": round(pnl, 2), "orders": rows}] + st["days"][:9]; return st


def sessions(st, days, cal):
    """Replay the given finished sessions with fresh data."""
    start = (days[0] - pd.Timedelta(days=62)).strftime("%Y-%m-%d"); end = A.et(days[-1], cal[days[-1]])
    syms = sorted({a["symbol"] for a in A.assets() if S.is_stock(a) and a["status"] == "active"}) + ["SPY"]
    d = pd.concat(A.bars(syms[i:i + 400], "1Day", start, end) for i in range(0, len(syms), 400)).drop_duplicates(["s", "t"])
    d["day"] = pd.to_datetime(d.t, utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize(); spy = d[d.s == "SPY"].set_index("day").c
    d = B.candidates(d[(d.s != "SPY") & d.day.isin(list(cal))].drop(columns="t"), A.splits(start, f"{days[-1]:%Y-%m-%d}")); names = sorted(d[d.ok & d.day.isin(days)].s.unique()); op = []
    look = [x for x in sorted(cal) if x <= days[-1]]; look = look[look.index(days[0]) - S.LOOK - 1:]
    for x in look: op += [A.bars(names[i:i + 2000], "5Min", A.et(x, "09:30"), A.et(x, "09:34:59")).assign(day=x) for i in range(0, len(names), 2000)]
    e = B.picks(d, pd.concat(op).drop(columns="t"))
    if st["spy0"] is None: st["spy0"] = float(spy[spy.index < days[0]].iloc[-1])
    for day in days:
        g = e[e.day == day]
        if not len(g): raise SystemExit(f"no opening data for {day:%Y-%m-%d} yet")
        book(st, day, pd.DataFrame(B.trade_day(day, cal[day], g), columns=B.COLS), float(spy[day]) / st["spy0"])
    return st


def main():
    now = pd.Timestamp.now(tz="America/New_York"); today = now.tz_localize(None).normalize()
    st = json.load(open(STATE)) if os.path.exists(STATE) else {"start": f"{today + pd.offsets.BDay(1):%Y-%m-%d}", "equity": CASH, "spy0": None, "filled": 0, "wins": 0, "hist": {k: [] for k in ("dates", "equity", "gross", "spy")}, "days": []}
    c = A.get("https://paper-api.alpaca.markets/v2/calendar", {"start": f"{today - pd.Timedelta(days=120):%Y-%m-%d}", "end": f"{today:%Y-%m-%d}"}); cal = {pd.Timestamp(x["date"]): x["close"] for x in c}
    last = st["hist"]["dates"][-1] if st["hist"]["dates"] else ""
    todo = [x for x in sorted(cal) if f"{x:%Y-%m-%d}" >= st["start"] and f"{x:%Y-%m-%d}" > last and now >= pd.Timestamp(A.et(x, cal[x])) + pd.Timedelta(minutes=25)]
    if todo: sessions(st, todo, cal)
    st["updated"] = pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"); json.dump(st, open(STATE + ".tmp", "w"), indent=1); os.replace(STATE + ".tmp", STATE)
    print(f"stocks in play: equity ${st['equity']:,.2f}, {st['filled']} trades, {len(todo)} new day(s), starts {st['start']}")


if __name__ == "__main__": main()
