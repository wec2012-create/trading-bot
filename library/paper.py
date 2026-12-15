"""Simulated $100,000 paper accounts for two library strategies (no broker account; state in library_paper.json).
  gem   Dual Momentum: holds one of SPY / EFA / AGG, picked from month-end 12-month returns
  hfea  Hedgefundie's Excellent Adventure: 55% UPRO / 45% TMF, rebalanced each quarter
Orders fill at a daily close that comes AFTER the signal: the first close of a new month (gem) or quarter (hfea). The
backtest trades one close earlier. Cost 5 bp of the amount traded; dividends reinvested (adjusted-close returns).
Each run processes every completed session since the last one, so missed runs catch up. python library/paper.py"""
import importlib.util, json, os
import pandas as pd

_sp = importlib.util.spec_from_file_location("popbt", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "popular", "backtest.py"))
pop = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(pop)
START, CASH, F = "2026-12-14", 100_000.0, "library_paper.json"
TICK = ["SPY", "EFA", "AGG", "UPRO", "TMF"]
MIX = {"UPRO": 0.55, "TMF": 0.45}


def new_account(start):
    return {"start": start, "last": start, "cash": CASH, "hold": {}, "trades": [], "spy": CASH,
            "hist": {"dates": [start], "equity": [CASH], "spy": [CASH]}}


def step(a, k, day, prev, r, px, w_gem):
    """One completed session: earn the day's return on what was held, then trade at that close if the rules say so."""
    a["hold"] = {t: v * (1 + float(r.at[day, t])) for t, v in a["hold"].items()}
    a["spy"] *= 1 + float(r.at[day, "SPY"])
    eq = a["cash"] + sum(a["hold"].values())
    if k == "gem":
        tgt = {t: 1.0 for t in w_gem.columns if w_gem.at[day, t] > 0}  # picked at the last month-end
        trade = set(tgt) != set(a["hold"]); why = "monthly pick"
    else:
        tgt = MIX; trade = not a["hold"] or day.quarter != prev.quarter; why = "quarterly rebalance"
    if trade:
        if not a["hold"]: why = "first buy"
        moves = {t: eq * tgt.get(t, 0) - a["hold"].get(t, 0.0) for t in {**a["hold"], **tgt}}
        eq -= sum(abs(v) for v in moves.values()) * pop.COST
        a["hold"] = {t: eq * x for t, x in tgt.items()}; a["cash"] = 0.0
        for t, v in sorted(moves.items(), key=lambda m: m[1]):  # sells first
            a["trades"].append({"date": f"{day:%Y-%m-%d}", "side": "buy" if v > 0 else "sell", "symbol": t,
                                "value": round(abs(v), 2), "price": round(float(px.at[day, t]), 2), "why": why})
    a["last"] = f"{day:%Y-%m-%d}"
    for c, v in (("dates", a["last"]), ("equity", round(eq, 2)), ("spy", round(a["spy"], 2))): a["hist"][c].append(v)


def run(st, px, rf, start=START):
    r = px.pct_change(fill_method=None); _, w_gem = pop.gem(px, rf)
    for k in ("gem", "hfea"):
        a = st.setdefault(k, new_account(start))
        for day in px.index[px.index > pd.Timestamp(a["last"])]:
            step(a, k, day, px.index[px.index.get_loc(day) - 1], r, px, w_gem)
        a["price"] = {t: round(float(px[t].iloc[-1]), 2) for t in a["hold"]}
        a["next"] = {t: 1.0 for t in w_gem.columns if w_gem[t].iloc[-1] > 0} if k == "gem" else MIX
    return st


def load():
    px = pd.DataFrame({t: pop.get(t) for t in TICK}).dropna()  # only sessions where every fund has a price
    now = pd.Timestamp.now(tz="America/New_York"); done = now.hour * 60 + now.minute >= 16 * 60 + 20
    px = px.loc[:now.normalize().tz_localize(None) - pd.Timedelta(days=0 if done else 1)]
    return px, (pop.get("^IRX").reindex(px.index).ffill() / 100 / 252).fillna(0)


if __name__ == "__main__":
    px, rf = load()
    st = run(json.load(open(F)) if os.path.exists(F) else {}, px, rf)
    for k, a in st.items():
        a["updated"] = pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")
        print(f"{k:5} ${a['hist']['equity'][-1]:,.2f} holding {({t: round(v) for t, v in a['hold'].items()}) or 'cash'} | {len(a['trades'])} trades | last {a['last']}")
    json.dump(st, open(F + ".tmp", "w"), indent=1); os.replace(F + ".tmp", F)
