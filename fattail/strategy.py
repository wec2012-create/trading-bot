"""Fat-tail trend follower ("let winners run"). PLAN, written before any result was seen; nothing is tuned afterwards.
Goal (the user's): lose often on single trades, but catch a few trends worth 10-20x the risk, and make money most years.
Rules = the Turtle traders' long-term system (Faith, "Way of the Turtle", 2007), on the 40 futures markets of futbot/fetch.py:
  Entry: close above the highest close of the previous 55 days -> buy at the NEXT day's close; below the lowest -> sell short.
  Stop: 2 N from the entry, N = 20-day average absolute daily change. Exit: close below the 20-day low (shorts: above the
    20-day high) or through the stop, executed at the next close. No target, no pyramiding.
  Size: each trade risks 0.5% of the account (distance to the stop x size); at most 1x the account per position,
    6x for all positions together (new entries that would break it are skipped).
  Costs: 0.05% of the position each way. Idle cash and collateral earn the T-bill rate (^IRX).
  Prices: closes only (that is the data), rolled contracts stitched with futbot's roll-gap filter.
  Data rule added after the first run (a data fix, not tuning): N uses only days on which the price changed, and a market takes no
    new trade while over a quarter of its last 20 closes were unchanged (early Yahoo platinum: 51% stale days in 2006).
  R = a trade's profit / the money at risk when it was entered (0.5% of the account then).
Tests: 2001-2013 and 2014-2026 separately, share of profitable calendar years, how many trades reach 10R and 20R."""
import importlib.util, os, sys
import numpy as np, pandas as pd
_FB = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "futbot"); sys.path.insert(0, _FB)
_s = importlib.util.spec_from_file_location("futbot_strategy", os.path.join(_FB, "strategy.py")); F = importlib.util.module_from_spec(_s); _s.loader.exec_module(F)  # by path: same file name
sys.path.remove(_FB)

ENTRY, EXIT, NLEN, STOPN, RISK, MAXPOS, GROSS, COST = 55, 20, 20, 2.0, 0.005, 1.0, 6.0, 5e-4


def prices():
    """Stitched price index per market (roll gaps removed) and the T-bill rate per day."""
    px = F.load(); r, _ = F.returns(px); p = (1 + r.fillna(0)).cumprod().where(r.notna().cumsum() > 0)
    irx = pd.read_parquet("data/fut/IRX.parquet")["close"].reindex(p.index).ffill() / 100
    return p, irx


def run(p, irx, entry=ENTRY, exit_=EXIT, risk=RISK, cost=COST, cash=True, start=None, shorts=True):
    """Daily simulation. Returns (equity Series, trades DataFrame)."""
    hi, lo = p.rolling(entry).max().shift(1), p.rolling(entry).min().shift(1)
    xhi, xlo = p.rolling(exit_).max().shift(1), p.rolling(exit_).min().shift(1)
    d = p.diff(); live = d.ne(0) & d.notna()  # stale Yahoo prints (unchanged closes) would make N, and so the risk, look tiny
    N = d.abs().where(live).rolling(NLEN, min_periods=NLEN // 2).mean().where(live.rolling(NLEN).mean() >= 0.75)
    P, H, L, XH, XL, NN = (x.to_numpy() for x in (p, hi, lo, xhi, xlo, N)); R = (irx.fillna(0).to_numpy() / 252) if cash else np.zeros(len(p))
    days, cols = p.index, list(p.columns); eq = 1.0; pos = {}; want = {}; out = []; curve = []
    for t in range(1, len(days)):
        # 1) mark to market and earn interest on the account
        eq0 = eq
        for j, q in pos.items():
            if np.isfinite(P[t, j]) and np.isfinite(P[t - 1, j]): eq += q["units"] * (P[t, j] - P[t - 1, j])
        eq += eq0 * R[t - 1]
        # 2) execute yesterday's decisions at today's close
        for j, d in list(want.items()):
            px = P[t, j]
            if not np.isfinite(px): continue
            if d == 0 and j in pos:
                q = pos.pop(j); c = abs(q["units"]) * px * cost; eq -= c; q["cost"] += c
                pl = q["units"] * (px - q["px"]) - q["cost"]
                out.append({"m": cols[j], "side": int(np.sign(q["units"])), "in": days[q["t"]], "out": days[t], "pin": q["px"], "pout": px, "pl": pl, "R": pl / q["risk"], "days": t - q["t"], "why": q.get("why", "")})
            elif d != 0 and j not in pos:
                n = NN[t - 1, j]
                if not (np.isfinite(n) and n > 0): continue
                units = risk * eq / (STOPN * n); units = min(units, MAXPOS * eq / px)
                gross = sum(abs(q["units"]) * P[t, k] for k, q in pos.items() if np.isfinite(P[t, k]))
                if gross + units * px > GROSS * eq: continue
                c = units * px * cost; eq -= c
                pos[j] = {"units": d * units, "px": px, "t": t, "stop": px - d * STOPN * n, "risk": units * STOPN * n, "cost": c}
        want = {}
        if start is not None and days[t] < start: pos = {}; eq = 1.0
        curve.append(eq)
        # 3) decide on today's close (executed tomorrow)
        for j in range(len(cols)):
            px = P[t, j]
            if not np.isfinite(px): continue
            if j in pos:
                q = pos[j]; s = np.sign(q["units"])
                if (s > 0 and (px <= q["stop"] or px < XL[t, j])) or (s < 0 and (px >= q["stop"] or px > XH[t, j])):
                    want[j] = 0; q["why"] = "stop" if (px - q["stop"]) * s <= 0 else "trail"
            elif np.isfinite(H[t, j]):
                if px > H[t, j]: want[j] = 1
                elif shorts and px < L[t, j]: want[j] = -1
    return pd.Series(curve, days[1:]), pd.DataFrame(out)
