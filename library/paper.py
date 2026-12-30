"""Simulated $100,000 paper accounts for 15 library strategies (no broker account; state in library_paper.json).
RSI(2) is the 16th: it paper trades in propbot/paper.py.

Timing: signals that depend on prices use the PREVIOUS session's close and fill at the next one, so every fill could
really have been placed (the backtests fill at the signal's own close, one session earlier). Calendar trades are known in
advance and fill on the day. Costs are the backtest's; idle cash earns T-bills; dividends are reinvested (adjusted closes).
Stand-ins for things nobody can buy: smallvalue holds the VBR fund (the Fama-French data is months late); putwrite follows
the Cboe PUT index minus 0.5%/yr; lrr holds the real 2x fund SSO.
Each run processes every completed session since the last one, so missed runs catch up. python library/paper.py"""
import importlib.util, json, os
import numpy as np, pandas as pd, yfinance as yf

_sp = importlib.util.spec_from_file_location("popbt", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "popular", "backtest.py"))
pop = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(pop)
_sx = importlib.util.spec_from_file_location("libextra", os.path.join(os.path.dirname(os.path.abspath(__file__)), "extra.py"))
X = importlib.util.module_from_spec(_sx); _sx.loader.exec_module(X)
_sm = importlib.util.spec_from_file_location("libmore10", os.path.join(os.path.dirname(os.path.abspath(__file__)), "more10.py"))
M10 = importlib.util.module_from_spec(_sm); _sm.loader.exec_module(M10)
OPEN = {"ibs": "QQQ", "double7": "SPY"}  # short-term trades: decided at a close, filled at the next open (as a real order could be)
CASH, F, KEEP = 100_000.0, "library_paper.json", 40  # KEEP = trades kept in the log (the count keeps going)

# strategy -> price series it needs ("SPY" is added to all for the benchmark)
NEED = {"gem": ["EFA", "AGG"], "hfea": ["UPRO", "TMF"], "lrr": ["SSO"], "permanent": ["TLT", "GLD"],
        "allweather": ["VTI", "TLT", "IEF", "GLD", "DBC"], "halloween": [], "shortvol": ["SVXY", "^VIX", "^VIX3M"],
        "putwrite": ["^PUT"], "pairs": ["KO", "PEP"], "yieldcurve": ["^TNX", "^IRX"], "smallvalue": ["VBR"], "overnight": ["SPY_OPEN"],
        "vaa": ["EFA", "EEM", "AGG", "LQD", "IEF", "SHY"], "sig9": ["TQQQ", "AGG"], "volman": [],
        **{k: [t for t in M10.U[k] if t != "SPY"] + ([OPEN[k] + "_OPEN"] if k in OPEN else []) for k in M10.KEYS}}  # the ten from more10.py
COST = {"shortvol": 0.001, "overnight": 0.0001}  # per $ traded; everything else 5 bp
MIX = {"hfea": {"UPRO": .55, "TMF": .45}, "permanent": {"SPY": .25, "TLT": .25, "GLD": .25},  # the rest is T-bills
       "allweather": {"VTI": .30, "TLT": .40, "IEF": .15, "GLD": .075, "DBC": .075}, "putwrite": {"^PUT": 1.0}, "smallvalue": {"VBR": 1.0}}
WINTER = (11, 12, 1, 2, 3, 4)


def signals(k, px, rf, S):
    """Everything the rules look at, indexed by session."""
    if k in M10.KEYS: return M10.weights(k, px[M10.U[k]])
    if k == "gem": return pop.gem(px, rf)[1]  # already the pick from the last month-end
    if k == "vaa": return X.vaa(px)  # same: the pick from the last month-end
    if k == "volman": return X.volman(S["^GSPC"], px.index)  # the weight from the last month-end
    if k == "sig9": return px.TQQQ.loc[X.month_ends(px.index, True)]  # quarterly closes
    if k == "lrr": return px.SPY > px.SPY.rolling(200).mean()
    if k == "shortvol": return px["^VIX"] < px["^VIX3M"]
    if k == "yieldcurve": return px["^TNX"] > px["^IRX"]
    if k == "pairs":
        s = np.log(px.KO / px.PEP); return (s - s.rolling(252).mean()) / s.rolling(252).std()


def target(k, a, day, prev, sig):
    """(target weights, trade now?, reason) at the close of `day`, knowing prices up to `prev` (calendar rules: the date)."""
    held = set(a["hold"])
    if k in M10.KEYS:  # calendar rules use the next session's known holding; the others the last close's decision
        row = sig.loc[sig.index > day].iloc[0] if k in M10.CAL else sig.loc[day]
        t = {c: float(v) for c, v in row.items() if v > 1e-9}
        new = (k in M10.MONTHLY and day.month != prev.month) or (k == "paired" and day.quarter != prev.quarter)
        why = {"gtaa": "monthly trend check", "sector": "monthly top 3", "adm": "monthly pick", "haa": "monthly pick", "aaa": "monthly top 5",
               "paired": "quarterly switch", "tom": "turn of the month" if t else "turn of the month over", "tltme": "last 5 days of the month" if t else "month over"}[k]
        return t, not held or set(t) != held or (new and bool(t)), why
    if k in MIX:
        new = {"hfea": day.quarter != prev.quarter, "permanent": day.year != prev.year, "allweather": day.year != prev.year}.get(k, False)
        return MIX[k], not held or new, "quarterly rebalance" if k == "hfea" else "yearly rebalance"
    if k == "volman": return {"SPY": float(sig[day])}, not held or day.month != prev.month, "monthly resize"
    if k in ("gem", "vaa"): t, why = {c: 1.0 for c in sig.columns if sig.at[day, c] > 0}, "monthly pick"
    elif k == "lrr": t, why = ({"SSO": 1.0}, "back above 200-day average") if sig[prev] else ({}, "below 200-day average")
    elif k == "shortvol": t, why = ({"SVXY": 1.0}, "VIX below 3-month VIX") if sig[prev] else ({}, "VIX above 3-month VIX")
    elif k == "yieldcurve": t, why = ({"SPY": 1.0}, "curve back to normal") if sig[prev] else ({}, "curve inverted")
    elif k == "halloween": t, why = ({"SPY": 1.0}, "winter half starts") if (day + pd.offsets.BDay(1)).month in WINTER else ({}, "summer half starts")
    elif k == "pairs":
        z, p = sig[prev], np.sign(a["hold"].get("KO", 0.0))
        if p == 0 and abs(z) > 2: p = -np.sign(z)
        elif p != 0 and np.sign(z) == p: p = 0
        t, why = ({"KO": float(p), "PEP": float(-p)}, "gap wider than 2 sigma") if p else ({}, "gap closed")
    return t, set(t) != held, why


def log(a, day, sym, v, price, why):
    a["trades"] = (a["trades"] + [{"date": f"{day:%Y-%m-%d}", "side": "buy" if v > 0 else "sell", "symbol": sym.lstrip("^"),
                                   "value": round(abs(v), 2), "price": round(float(price), 2), "why": why}])[-KEEP:]
    a["n"] += 1


def step(k, a, day, prev, px, r, rf, sig):
    cost = COST.get(k, pop.COST)
    a["cash"] *= 1 + float(rf[day]) + (pop.SPREAD / 252 if a["cash"] < 0 else 0)  # volman can borrow
    nine = None
    if k == "sig9":  # decided on last quarter's closing balances, filled at this close; the first one needs half a quarter of history
        if not a["hold"]: nine = (0.6, "first buy"); a["sig9"] = {"base": 0.0, "skip": None, "since": f"{day:%Y-%m-%d}"}
        elif day.quarter != prev.quarter and (prev - pd.Timestamp(a["sig9"]["since"])).days >= 45:
            b = a["hold"].get("AGG", 0.0); w, why9 = X.sig9(a["sig9"], a["hold"]["TQQQ"], b, sig.loc[:prev]); nine = (w, why9)
    a["spy"] *= 1 + float(r.at[day, "SPY"])
    if k == "overnight":  # bought at the last close: sell at this open, sit out the day, buy again at this close
        v = a["hold"].pop("SPY", 0.0)
        if v:
            v *= float(px.at[day, "SPY_OPEN"] / px.at[prev, "SPY"]); a["cash"] += v * (1 - cost)
            log(a, day, "SPY", -v, px.at[day, "SPY_OPEN"], "sell at the open")
        eq = a["cash"] * (1 - cost); a["cash"], a["hold"] = 0.0, {"SPY": eq}
        log(a, day, "SPY", eq, px.at[day, "SPY"], "buy at the close")
    elif k in OPEN:  # fill at this open what the last close decided, then mark to this close
        sym = OPEN[k]; want, v = float(sig.at[day, sym]) > 0, a["hold"].get(sym, 0.0); o = float(px.at[day, sym + "_OPEN"])
        if want and not v:
            v = a["cash"] * (1 - cost); log(a, day, sym, v, o, "first buy" if a["n"] == 0 else "buy at the open"); a["cash"] = 0.0
            a["hold"] = {sym: v * float(px.at[day, sym]) / o}
        elif v and not want:
            v *= o / float(px.at[prev, sym]); a["cash"] += v * (1 - cost); log(a, day, sym, -v, o, "sell at the open"); a["hold"] = {}
        elif v: a["hold"][sym] = v * (1 + float(r.at[day, sym]))
        eq = a["cash"] + sum(a["hold"].values())
    else:
        short = -sum(v for v in a["hold"].values() if v < 0)
        a["hold"] = {t: v * (1 + float(r.at[day, t])) for t, v in a["hold"].items()}
        a["cash"] -= short * 0.005 / 252  # stock-borrow fee on the short leg
        if k == "putwrite" and a["hold"]: a["hold"]["^PUT"] *= 1 - 0.005 / 252
        eq = a["cash"] + sum(a["hold"].values())
        if k == "sig9":
            skip = nine is None or nine[1].startswith("sell skipped") or (nine[0] > 1 - 1e-9 and not a["hold"].get("AGG"))
            tgt, trade, why = ({"TQQQ": nine[0], "AGG": 1 - nine[0]}, True, nine[1]) if not skip else ({}, False, "")
        else: tgt, trade, why = target(k, a, day, prev, sig)
        if trade:
            if a["n"] == 0: why = "first buy"
            moves = {t: eq * tgt.get(t, 0.0) - a["hold"].get(t, 0.0) for t in {**a["hold"], **tgt}}
            eq -= sum(abs(v) for v in moves.values()) * cost
            a["hold"] = {t: eq * w for t, w in tgt.items()}; a["cash"] = eq - sum(a["hold"].values())
            for t, v in sorted(moves.items(), key=lambda m: m[1]): log(a, day, t, v, px.at[day, t], why)  # sells first
    if nine: a["sig9"]["base"] = a["hold"]["TQQQ"]  # next quarter's line grows from here
    a["last"] = f"{day:%Y-%m-%d}"
    for c, v in (("dates", a["last"]), ("equity", round(eq, 2)), ("spy", round(a["spy"], 2))): a["hist"][c].append(v)


def plan(k, a, px, sig):
    """What happens next, in plain words, from the latest close."""
    first, nxt = not a["hold"], "at the next close"
    if k in M10.KEYS: return plan10(k, a, px, sig)
    if k == "gem":
        pick = sig.columns[sig.iloc[-1] > 0][0]
        return f"Buys {pick} {nxt}." if first else "Checks its pick again at month-end and switches only if it changed."
    if k == "vaa":
        pick = sig.columns[sig.iloc[-1] > 0][0]
        return f"Buys {pick} {nxt}." if first else f"Holds {pick}. Scores all seven funds again at month-end."
    if k == "sig9":
        if first: return f"Buys 60% TQQQ / 40% AGG {nxt}."
        line = a["sig9"]["base"] * 1.09; return f"TQQQ balance ${a['hold']['TQQQ']:,.0f} vs. its quarter-end target ${line:,.0f}. " + (
            "A 30 Down period is on: the next sells are skipped." if a["sig9"]["skip"] is not None else "Sells the surplus or buys the shortfall after a quarter-end (the first one at least 45 days after the start).")
    if k == "volman":
        w = float(sig.iloc[-1]); return f"Stock weight this month: {w:.0%}. " + (f"Buys SPY {nxt}." if first else "Resizes at the first close of next month.")
    if k in MIX:
        mix = " / ".join(f"{w:.1%}".replace(".0%", "%") + f" {t.lstrip('^')}" for t, w in MIX[k].items()) + (" / 25% T-bills" if k == "permanent" else "")
        if first: return f"Starts following the Cboe PutWrite index {nxt}." if k == "putwrite" else f"Buys {mix} {nxt}."
        return {"hfea": "Rebalances to 55/45 at the first close of next quarter.", "putwrite": "Keeps following the index; the index itself sells new puts every month.",
                "smallvalue": "Holds VBR; the fund does its own rebalancing."}.get(k, f"Rebalances to {mix} at the first close of next year.")
    if k == "overnight": return f"Buys SPY {nxt}." if first else "Sells SPY at the next open, then buys again at the close."
    s = sig.iloc[-1] if sig is not None else None
    if k == "lrr":
        what = f"SPY ${px.SPY.iloc[-1]:.2f} vs. its 200-day average ${px.SPY.rolling(200).mean().iloc[-1]:.2f}."
        return what + (f" Buys SSO {nxt}." if first and s else " Stays in T-bills until SPY closes above it." if first else " Holds SSO until SPY closes below it." if s else f" Sells SSO {nxt}.")
    if k == "shortvol":
        what = f"VIX {px['^VIX'].iloc[-1]:.1f} vs. 3-month VIX {px['^VIX3M'].iloc[-1]:.1f}."
        return what + (f" Buys SVXY {nxt}." if first and s else " Stays in T-bills until the VIX is the lower one." if first else " Holds SVXY while the VIX is the lower one." if s else f" Sells SVXY {nxt}.")
    if k == "yieldcurve":
        what = f"10-year yield minus 3-month: {px['^TNX'].iloc[-1] - px['^IRX'].iloc[-1]:+.2f} points."
        return what + (f" Buys SPY {nxt}." if first and s else " Stays in T-bills until it turns positive." if first else " Holds SPY while it is positive." if s else f" Sells SPY {nxt}.")
    if k == "halloween":
        win = (px.index[-1] + pd.offsets.BDay(1) * 2).month in WINTER
        return (f"Buys SPY {nxt} (November-April half)." if win else "In T-bills; buys SPY at the last close of October.") if first else "Holds SPY until the last close of April."
    p = np.sign(a["hold"].get("KO", 0.0)); what = f"The Coke/Pepsi gap is {s:+.1f} sigma from normal."
    if p == 0: return what + (f" Opens a trade {nxt}." if abs(s) > 2 else " Opens a trade when it passes 2 either way.")
    return what + (f" Closes the trade {nxt}." if np.sign(s) == p else " Closes the trade when it is back to 0.")


def plan10(k, a, px, sig):
    h = " / ".join(f"{t} {v / (a['cash'] + sum(a['hold'].values())):.0%}" for t, v in a["hold"].items()) if a["hold"] else "T-bills"
    if k in OPEN:
        sym = OPEN[k]; c = px[sym]; want = float(sig[sym].iloc[-1]) > 0  # what the latest close decided
        if k == "ibs":
            hi, lo = float(px.QQQ_HIGH.iloc[-1]), float(px.QQQ_LOW.iloc[-1]); v = (c.iloc[-1] - lo) / (hi - lo) if hi > lo else .5
            what = f"Last close ${c.iloc[-1]:.2f}, IBS {v:.2f} (0 = closed at the day's low)."
            if want and not a["hold"]: return what + " Buys QQQ at the next open."
            if not want and a["hold"]: return what + " Sells QQQ at the next open."
            return what + (f" Holds QQQ until a close above the day before's high (${hi:.2f})." if a["hold"] else " Waits in T-bills for a close with IBS below 0.2.")
        m200, lo7, hi7 = c.rolling(200).mean().iloc[-1], c.iloc[-7:].min(), c.iloc[-7:].max()
        what = f"SPY ${c.iloc[-1]:.2f}, 200-day average ${m200:.2f}."
        if want and not a["hold"]: return what + " Buys SPY at the next open (7-day closing low)."
        if not want and a["hold"]: return what + " Sells SPY at the next open (7-day closing high)."
        return what + (f" Holds SPY until a 7-day closing high (now ${hi7:.2f})." if a["hold"] else f" Waits in T-bills for a 7-day closing low (now ${lo7:.2f}) while above the average.")
    if k in M10.CAL:
        fut = sig.loc[sig.index > px.index[-1]]; cur = fut.iloc[0].iloc[0]; ch = fut.index[(fut.iloc[:, 0] != cur).values]
        sym = fut.columns[0]; when = f"{fut.index[fut.index < ch[0]][-1] if (fut.index < ch[0]).any() else px.index[-1]:%b %d}" if len(ch) else "later"
        if not a["hold"] and cur > 0: return f"Buys {sym} at the next close."
        return (f"Holds {sym}; sells at the close on about {when}." if a["hold"] else f"In T-bills; buys {sym} at the close on about {when}.") + " Calendar dates are estimated (holidays can shift them a day)."
    row = sig.iloc[-1]; t = " / ".join(f"{c} {v:.0%}" for c, v in row.items() if v > 1e-9) or "T-bills"
    when = "quarter" if k == "paired" else "month"
    if not a["hold"] and t != "T-bills": return f"Buys {t} at the next close."
    return f"Holds {h}{' (the rest in T-bills)' if a['cash'] > 1 and a['hold'] else ''}. Picks again at the {when}-end and trades at the first close of the next {when}."


def load():
    now = pd.Timestamp.now(tz="America/New_York"); done = now.hour * 60 + now.minute >= 16 * 60 + 20
    cut = now.normalize().tz_localize(None) - pd.Timedelta(days=0 if done else 1)  # completed sessions only
    S = {}
    for t in sorted({"SPY", "^IRX", "^GSPC"} | {t.split("_")[0] for v in NEED.values() for t in v}):
        try:
            d = yf.Ticker(t).history(period="max", auto_adjust=True); d.index = d.index.tz_localize(None).normalize()
            S[t] = d["Close"].dropna().loc[:cut]
            if t in ("SPY", "QQQ"):
                for c in ("Open", "High", "Low"): S[f"{t}_{c.upper()}"] = d[c].dropna().loc[:cut]
        except Exception as ex: print(f"{t}: no data ({ex})")
    return S


def update(st, S, start=None, names=NEED):
    """Bring every account up to the latest session for which ALL of its prices exist."""
    for k in names:
        try:
            px = pd.DataFrame({t: S[t] for t in ["SPY", *NEED[k]]}).dropna()
            rf = (S["^IRX"].reindex(px.index).ffill() / 100 / 252).fillna(0); r = px.pct_change(fill_method=None); sig = signals(k, px, rf, S)
            s0 = start or f"{px.index[-1]:%Y-%m-%d}"  # a new account starts today in cash: nothing is backfilled
            old = st.get(k) or {"start": s0, "last": s0, "cash": CASH, "hold": {}, "trades": [], "spy": CASH,
                                "hist": {"dates": [s0], "equity": [CASH], "spy": [CASH]}}
            a = json.loads(json.dumps(old)); a.setdefault("n", len(a["trades"])); a.pop("next", None)
            for day in px.index[px.index > pd.Timestamp(a["last"])]:
                step(k, a, day, px.index[px.index.get_loc(day) - 1], px, r, rf, sig)
            a["price"] = {t: round(float(px[t].iloc[-1]), 2) for t in a["hold"]}; a["plan"] = plan(k, a, px, sig)
            a["updated"] = pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"); st[k] = a
        except Exception as ex: print(f"{k}: not updated, keeps its last state ({type(ex).__name__}: {ex})")
    return st


if __name__ == "__main__":
    st = update(json.load(open(F)) if os.path.exists(F) else {}, load())
    for k, a in st.items():
        print(f"{k:10} ${a['hist']['equity'][-1]:,.2f} holding {({t: round(v) for t, v in a['hold'].items()}) or 'cash'} | {a['n']} trades | last {a['last']} | {a['plan']}")
    json.dump(st, open(F + ".tmp", "w"), indent=1); os.replace(F + ".tmp", F)
