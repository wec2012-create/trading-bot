"""NQ pivot break, limit retest, two-leg runner: a line-by-line Python copy of the TradingView script a friend of the user sent
("NQ Pivot Break & Limit Retest, Two-Leg Runner v3", itself a reconstruction of a Reddit post). Default settings only; nothing tuned here.
  - A pivot high/low is confirmed 5 bars after it (5 bars each side). When price trades through the last pivot, a LIMIT order rests back
    at that price for 5 bars (a new pivot on that side cancels it). It fills only if price trades 1 tick through it.
  - Stop: behind the last opposite pivot + 2 points, at least 25 points, and 85 points if it would be further (or on the wrong side).
  - 2 contracts. Leg 1 exits at 2.85 x ATR(14); then the runner's stop goes to break-even and trails 78 points behind the best price.
    If leg 1 is never reached, both take the full stop. An opposite fill closes the trade and reverses.
  - Stops are checked before targets within a bar; a moved stop applies from the next bar.
  - Size: 2 Micro Nasdaq (MNQ) contracts, $2 a point (the script's NQ default is 10x larger and would empty a $100,000 account within weeks).
  - Costs: $0.60 a contract per side (the script's MNQ figure), plus 1 tick of slippage on stop / market exits.
Bars: 5-minute. Backtest: QQQ 4 am - 8 pm ET bars (Alpaca) scaled to NQ points by the previous day's NQ/QQQ price ratio, because free
NQ futures intraday history only covers about 60 days; the paper account uses real NQ futures bars (Yahoo NQ=F)."""
import numpy as np, pandas as pd

P = dict(pv=2.0, piv=5, wait=5, thru=1, buf=2.0, minr=25.0, cap=85.0, atr=14, tp=2.85, trail=78.0, q1=1, q2=1, comm=0.6, slip=1, reverse=True, exit="two")
TICK = 0.25


def pivots(x, n, hi):
    """Pine ta.pivothigh/low: value of bar i-n, known at bar i, if it is the extreme of bars i-2n..i (strictly beyond the left side)."""
    s = pd.Series(x); w = s.rolling(2 * n + 1).max() if hi else s.rolling(2 * n + 1).min(); c = s.shift(n)
    left = s.shift(n + 1).rolling(n).max() if hi else s.shift(n + 1).rolling(n).min()
    ok = (c == w) & ((c > left) if hi else (c < left)); return np.where(ok, c, np.nan)


def atr(h, l, c, n):
    pc = np.r_[np.nan, c[:-1]]; tr = np.nanmax(np.c_[h - l, np.abs(h - pc), np.abs(l - pc)], axis=1); tr[0] = h[0] - l[0]
    out = np.full(len(c), np.nan); 
    if len(c) < n: return out
    out[n - 1] = tr[:n].mean()
    for i in range(n, len(c)): out[i] = (out[i - 1] * (n - 1) + tr[i]) / n
    return out


def run(b, **kw):
    """b: DataFrame of 5-min bars (index = bar start, UTC) with o h l c in NQ points. Returns closed trades (list of dicts)."""
    p = {**P, **kw}; o, h, l, c = (b[k].to_numpy(float) for k in "ohlc"); t = b.index; n = len(c)
    PH, PL, A = pivots(h, p["piv"], True), pivots(l, p["piv"], False), atr(h, l, c, p["atr"])
    PV = p["pv"]; q1, q2, thru, slip = p["q1"], p["q2"], p["thru"] * TICK, p["slip"] * TICK
    two, one, runr = p["exit"] == "two", p["exit"] == "one", p["exit"] == "run"
    out = []; T = None; lastPH = lastPL = np.nan; pendL = pendS = np.nan; pLb = pSb = -1; usedH = usedL = True

    def close(px, why, mkt, i):
        nonlocal T
        mv = T["dir"] * (px - T["entry"]); l1 = (T["l1"] if T["hit"] else mv) * q1 * PV; l2 = mv * q2 * PV
        cost = (q1 + q2) * 2 * p["comm"] + (slip * PV * (q2 if T["hit"] else q1 + q2) if mkt else 0.0)
        out.append({"ti": t[T["bar"]], "to": t[i], "dir": T["dir"], "entry": T["entry"], "exit": px, "risk": T["risk"], "capped": T["cap"], "hit": T["hit"] or why == "target",
                    "why": why, "pts": (l1 + l2) / PV / (q1 + q2), "gross": l1 + l2, "cost": cost, "pnl": l1 + l2 - cost}); T = None

    def open_(d, px, ref, i):
        nonlocal T
        raw = np.nan if np.isnan(ref) else d * (px - ref) + p["buf"]; cap = np.isnan(raw) or raw <= 0 or raw > p["cap"]
        r = p["cap"] if cap else max(raw, p["minr"]); T = {"dir": d, "entry": px, "risk": r, "stop": px - d * r, "tp": px + d * p["tp"] * A[i], "best": px, "trail": False, "hit": False, "l1": 0.0, "bar": i, "cap": cap}

    for i in range(n):
        if not np.isnan(PH[i]):
            lastPH, usedH = PH[i], False
            pendL = np.nan
        if not np.isnan(PL[i]):
            lastPL, usedL = PL[i], False
            pendS = np.nan
        if T and i > T["bar"]:  # 2) manage the open trade
            d = T["dir"]; adv, fav = (l[i], h[i]) if d == 1 else (h[i], l[i])
            if d * (o[i] - T["stop"]) <= 0: close(o[i], "stop", True, i)
            elif d * (adv - T["stop"]) <= 0: close(T["stop"], "stop", True, i)
            elif one and d * (fav - T["tp"]) >= 0: close(max(T["tp"], o[i]) if d == 1 else min(T["tp"], o[i]), "target", False, i)
            else:
                if two and not T["hit"] and d * (fav - T["tp"]) >= 0:
                    T["hit"] = T["trail"] = True; T["l1"] = d * ((max(T["tp"], o[i]) if d == 1 else min(T["tp"], o[i])) - T["entry"])
                    T["stop"] = max(T["stop"], T["entry"]) if d == 1 else min(T["stop"], T["entry"])
                T["best"] = max(T["best"], h[i]) if d == 1 else min(T["best"], l[i])
                if runr and not T["trail"] and d * (T["best"] - T["entry"]) >= T["risk"]:
                    T["trail"] = True; T["stop"] = max(T["stop"], T["entry"]) if d == 1 else min(T["stop"], T["entry"])
                if T["trail"]: T["stop"] = max(T["stop"], T["best"] - p["trail"]) if d == 1 else min(T["stop"], T["best"] + p["trail"])
        # 4) a broken pivot places a limit order back at it
        if np.isnan(pendL) and not usedH and not np.isnan(lastPH) and h[i] > lastPH: pendL, pLb, usedH = lastPH, i, True
        if np.isnan(pendS) and not usedL and not np.isnan(lastPL) and l[i] < lastPL: pendS, pSb, usedL = lastPL, i, True
        can = not np.isnan(A[i])
        # 5) fills
        if not np.isnan(pendL) and ((i > pLb and l[i] <= pendL - thru) or (i == pLb and c[i] <= pendL - thru)):
            px = min(o[i], pendL) if i > pLb else pendL; later = i > pLb
            if T and T["dir"] == -1 and p["reverse"]: close(px, "reverse", True, i)
            if T is None and can:
                open_(1, px, lastPL, i)
                if later and l[i] <= T["stop"]: close(T["stop"], "stop", True, i)
            pendL = np.nan
        if not np.isnan(pendS) and ((i > pSb and h[i] >= pendS + thru) or (i == pSb and c[i] >= pendS + thru)):
            px = max(o[i], pendS) if i > pSb else pendS; later = i > pSb
            if T and T["dir"] == 1 and p["reverse"]: close(px, "reverse", True, i)
            if T is None and can:
                open_(-1, px, lastPH, i)
                if later and h[i] >= T["stop"]: close(T["stop"], "stop", True, i)
            pendS = np.nan
        # 6) expiry
        if not np.isnan(pendL) and i - pLb > p["wait"]: pendL = np.nan
        if not np.isnan(pendS) and i - pSb > p["wait"]: pendS = np.nan
    return pd.DataFrame(out), T


def session(ts):
    """Pine's sessions in New York time: Asia 18:00-03:00, London 03:00-08:00, New York 08:00-16:00, else other."""
    m = ts.tz_convert("America/New_York"); m = m.hour * 60 + m.minute
    return np.select([(m >= 1080) | (m < 180), m < 480, m < 960], ["Asia", "London", "New York"], "Other")
