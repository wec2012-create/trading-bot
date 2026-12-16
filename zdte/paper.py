"""Simulated $100,000 paper account for the 0DTE bot (no broker orders). State: zdte_paper.json. After each full US session it replays the day's
real option prices through the same code as the backtest, in whole contracts, with costs. Missed sessions are caught up. python zdte/paper.py"""
import json, os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as Z
S, A = Z.S, Z.A
STATE, CASH = "zdte_paper.json", 100_000.0


def spy5(start, end):
    b = A.bars(["SPY"], "5Min", start, end); b.index = pd.to_datetime(b.pop("t"), utc=True); m = b.index.tz_convert("America/New_York"); m = m.hour * 60 + m.minute; return b[(m >= 570) & (m < 960)]


def sessions(st, days, full, px=None):
    """Replay finished sessions. full = the list of full (not shortened) sessions up to the last of them."""
    need = [x for x in full if x <= days[-1]]; need = need[need.index(days[0]) - S.LOOK - 2:]; a, z = f"{need[0]:%Y-%m-%d}", A.et(days[-1], "16:05")
    o = A.bars(S.FUNDS, "1Day", a, z); o["day"] = pd.to_datetime(o.t, utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize(); p = o.pivot_table(index="day", columns="s", values="o"); spy = o[o.s == "SPY"].set_index("day").c
    L = S.premium(pd.concat(Z.flow(x, p.loc[x].to_dict()) for x in need)).reindex(columns=S.FUNDS); L["lean"] = L.apply(S.agree, axis=1)
    G = S.spy_signals(px if px is not None else spy5((need[0] - pd.Timedelta(days=5)).strftime("%Y-%m-%d"), z))
    if st["spy0"] is None: st["spy0"] = float(spy[spy.index < days[0]].iloc[-1])
    for day in days:
        l = L.loc[day]; g = G.loc[day]; eq = st["equity"]; rows = []
        for t in S.day_trades("both", g, l.lean.to_dict(), lambda cp, k: Z.contract(day, cp, k)):
            cost = (t["buy"] + S.SLIP) * 100 + S.FEE; n = int(eq * S.SIZE / cost)
            if not n: continue
            pnl = n * (max(t["sell"] - S.SLIP, 0) * 100 - S.FEE - cost); st["equity"] += pnl; st["n"] += 1; st["wins"] += pnl > 0
            rows.append({**t, "buy": round(t["buy"], 2), "sell": round(t["sell"], 2), "n": n, "pnl": round(pnl, 2)})
        st["equity"] = round(st["equity"], 2); h = st["hist"]; h["dates"].append(f"{day:%Y-%m-%d}"); h["equity"].append(st["equity"]); h["spy"].append(round(CASH * float(spy[day]) / st["spy0"], 2))
        chk = [[m, int(g.dir.get(m, 0) or 0)] + [None if v != v else round(float(v), 3) for v in l[S.FUNDS].loc[m]] + [int(l.lean[m])] for m in S.CHECKS if m in l.index and m in g.index]
        st["days"] = [{"day": f"{day:%Y-%m-%d}", "trades": rows, "checks": chk}] + st["days"][:29]
    return st


def new(start): return {"start": start, "equity": CASH, "spy0": None, "n": 0, "wins": 0, "hist": {k: [] for k in ("dates", "equity", "spy")}, "days": []}


def main():
    now = pd.Timestamp.now(tz="America/New_York"); today = now.tz_localize(None).normalize()
    st = json.load(open(STATE)) if os.path.exists(STATE) else new(f"{today + pd.offsets.BDay(1):%Y-%m-%d}")
    c = A.get("https://paper-api.alpaca.markets/v2/calendar", {"start": f"{today - pd.Timedelta(days=150):%Y-%m-%d}", "end": f"{today:%Y-%m-%d}"}); full = [pd.Timestamp(x["date"]) for x in c if x["close"] == "16:00"]
    last = st["hist"]["dates"][-1] if st["hist"]["dates"] else ""
    todo = [x for x in full if f"{x:%Y-%m-%d}" >= st["start"] and f"{x:%Y-%m-%d}" > last and now >= pd.Timestamp(A.et(x, "16:30"))]
    if todo: sessions(st, todo, full)
    st["updated"] = pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"); json.dump(st, open(STATE + ".tmp", "w"), indent=1); os.replace(STATE + ".tmp", STATE)
    print(f"0DTE: equity ${st['equity']:,.2f}, {st['n']} trades, {len(todo)} new day(s), starts {st['start']}")


if __name__ == "__main__": main()
