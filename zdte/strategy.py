"""0DTE momentum + cross-asset net options premium. PLAN, written before any result was seen; nothing is tuned afterwards.
Idea: buy a same-day SPY option when SPY breaks out of its normal range AND option money in several index funds leans the same way.
  Decisions every half hour, 10:00 to 14:30 New York time. One position at a time, at most 2 entries a day.
  1 Momentum (Zarattini, Aziz & Barbon 2024, the "noise area"): SPY above open x (1 + its average move by that time over 14 days),
    measured from the higher of today's open and yesterday's close, and above today's VWAP = up. Mirror image = down.
  2 Net options premium: for SPY, QQQ and IWM, same-day options with strikes within 2% of the open: dollars traded in calls minus puts
    since 9:30, divided by the total. Each fund's lean = that share minus its own average at the same time over the last 14 days.
    Agreement = at least 2 funds lean the trade's way (and at least 2 have data). Every print counts: free data has no bid/ask history, so who
    started a trade is unknown. This is "premium traded", not the paid-for ask-minus-bid version.
  Up + agreement: buy the SPY call nearest the money; down: the put. Fill = the volume-weighted price of the NEXT minute with a trade (within 5 min).
  Exit: SPY back inside the range or through VWAP at a half-hour check, the option down 50% (checked on each minute's close, sold at the next minute's
    price), or 15:45. Always flat overnight.
  Size: 2% of the account in premium per trade, so the most one trade can lose is about 2% (plus costs).
  Costs: $0.02 a share per fill (about 1-2 ticks past the traded price) + $0.65 a contract per fill.
  Comparisons, same rules and size: momentum alone, premium alone (2+ funds leaning, no range test). These show whether the premium filter adds anything.
  Data: Alpaca 1-minute option prices, which start in February 2024. Short history, so treat results as weak evidence."""
import numpy as np, pandas as pd

FUNDS, LOOK, BAND, SIZE, STOP, SLIP, FEE, MAXN = ["SPY", "QQQ", "IWM"], 14, 0.02, 0.02, 0.5, 0.02, 0.65, 2
CHECKS = list(range(600, 871, 30)); EXITS = list(range(600, 931, 30)); LAST = 945  # minutes after midnight ET; 945 = 15:45


def occ(sym, day, cp, k): return f"{sym}{day:%y%m%d}{cp}{int(round(k * 1000)):08d}"


def spy_signals(b):
    """b: 5-min SPY bars (UTC index, o h l c v). Per day and check time: direction (+1/0/-1), price, upper/lower exit lines."""
    et = b.index.tz_convert("America/New_York"); b = b.assign(day=et.tz_localize(None).normalize(), m=et.hour * 60 + et.minute + 5)
    C = b.pivot_table(index="day", columns="m", values="c", aggfunc="last"); O = b.groupby("day").o.first(); tp = (b.h + b.l + b.c) / 3
    g = b.day; W = ((tp * b.v).groupby(g).cumsum() / b.v.groupby(g).cumsum()).to_frame("w").assign(day=g, m=b.m).pivot_table(index="day", columns="m", values="w", aggfunc="last")
    pc = C.ffill(axis=1).iloc[:, -1].shift(1); full = C[EXITS[-1]].notna()  # shortened sessions have no afternoon, so they stay out of the 14-day average
    sig = C[full].div(O[full], axis=0).sub(1).abs().rolling(LOOK).mean().reindex(C.index).ffill().shift(1); out = {}
    for m in EXITS:
        if m not in C: continue
        up = np.maximum(O, pc) * (1 + sig[m]); dn = np.minimum(O, pc) * (1 - sig[m]); hi = np.maximum(up, W[m]); lo = np.minimum(dn, W[m]); c = C[m]
        out[m] = pd.DataFrame({"px": c, "hi": hi, "lo": lo, "dir": np.where(c > hi, 1, np.where(c < lo, -1, 0))}).where(hi.notna())
    return pd.concat(out, names=["m"]).swaplevel().sort_index()  # index (day, m)


def premium(fl):
    """fl: rows (day, sym, m, call, put) = dollars traded in each 5-min bar ending at m. Returns lean per (day, m), columns FUNDS."""
    out = {}
    for s, g in fl.groupby("sym"):
        P = g.pivot_table(index="day", columns="m", values=["call", "put"], aggfunc="sum").fillna(0); ms = list(range(575, 931, 5))
        c, p = (P[k].reindex(columns=ms, fill_value=0).cumsum(axis=1) for k in ("call", "put")); tot = (c + p).where(lambda x: x > 0); share = (c - p) / tot
        out[s] = (share - share.rolling(LOOK, min_periods=10).mean().shift(1)).stack()
    return pd.DataFrame(out)


def agree(row):
    """+1 / -1 if at least two funds lean one way, else 0."""
    v = row.dropna(); u, d = (v > 0).sum(), (v < 0).sum()
    return 1 if u >= 2 and u > d else -1 if d >= 2 and d > u else 0


def want(mode, dir_, lean): return {"both": dir_ if dir_ == lean else 0, "momentum": dir_, "premium": lean}[mode]


def day_trades(mode, sig, lean, get, stop_at=LAST):
    """sig: the day's rows of spy_signals by minute; lean: {minute: -1/0/1}; get(cp, strike) -> option 1-min frame (index minute; c, vw) or None.
    Returns trades: dicts with cp, strike, mi, buy, mo, sell, why (traded prices, before costs)."""
    out, free = [], 0
    for m in CHECKS:
        if m < free or len(out) >= MAXN or m not in sig.index or not np.isfinite(sig.hi[m]): continue
        d = want(mode, int(sig.dir[m]), lean.get(m, 0))
        if not d: continue
        cp, k = "C" if d > 0 else "P", round(float(sig.px[m])); q = get(cp, k)
        if q is None: continue
        e = q[(q.index >= m) & (q.index < m + 5)]
        if not len(e): continue
        mi, buy = e.index[0], float(e.vw.iloc[0]); end, why = stop_at, "time"
        for x in EXITS:  # momentum exit (premium-alone: exit when the lean flips)
            if x <= m or x not in sig.index or x >= stop_at: continue
            gone = (sig.px[x] < sig.hi[x] if d > 0 else sig.px[x] > sig.lo[x]) if mode != "premium" else lean.get(x, 0) == -d
            if gone: end, why = x, "signal"; break
        s = q[(q.index > mi) & (q.index < end) & (q.c <= buy * (1 - STOP))]
        if len(s): end, why = s.index[0] + 1, "stop"
        f = q[q.index >= end]; f = f if len(f) else q.iloc[-1:]
        out.append({"cp": cp, "strike": k, "mi": int(mi), "buy": buy, "mo": int(max(f.index[0], mi)), "sell": float(f.vw.iloc[0]), "why": why}); free = out[-1]["mo"]
    return out


def ret(t, slip=SLIP, fee=FEE):
    """Return on the premium paid, after costs."""
    b = t["buy"] + slip + fee / 100; s = max(t["sell"] - slip, 0) - fee / 100; return s / b - 1
