"""Ten published short-term strategies that prop firms allow, implemented as published (parameters from the sources,
not tuned here). Each returns a daily return series at 1x notional (no interest on idle cash) plus a trade count.

INTRADAY (flat by the close: allowed at every futures prop firm, e.g. Topstep, Apex), 5-minute bars, traded as
micro futures (MES/MNQ) via the SPY/QQQ price; cost 1 bp per side (1 tick slippage + fees):
  noise  Zarattini, Aziz & Barbon (2024) SPY "noise area" intraday momentum
  vwap   Zarattini & Aziz (2023) QQQ VWAP trend: long above VWAP, short below
  orb5   Zarattini & Aziz (2023) QQQ 5-minute opening-range breakout, stop at the first candle, 10R target
  gao    Gao, Han, Li & Zhou (2018) first half-hour return predicts the last half-hour (SPY)
  gap    Gap fill: fade a 0.15-1% opening gap toward the prior close, stop = gap size, out by 10:30 (SPY)
SWING (holds overnight like RSI(2): only at firms that allow it, e.g. FTMO), daily SPY bars, traded as a CFD;
cost 5 bp per side + 3%/yr financing while held:
  crsi   Connors Cumulative RSI      d7   Connors Double 7s      ibs   IBS + RSI(21) mean reversion
  tom    Turn of the month (McConnell & Xu 2008)                 r3    Connors & Alvarez R3
  rsi2   Connors RSI(2) (reference: the one already on the site)"""
import numpy as np, pandas as pd

IC, SC, FIN = 0.0001, 0.0005, 0.03  # intraday cost/side, swing cost/side, swing financing per year


# ---------- intraday helpers ----------
def day_grid(df):
    """5-min RTH bars -> dict of (days x 78 slots) arrays O,H,L,C,V (slot 0 = 9:30 bar), NaN where missing."""
    et = df.index.tz_convert("America/New_York"); slot = ((et.hour * 60 + et.minute) - 570) // 5
    day = et.tz_localize(None).normalize()
    g = {}
    for k, col in zip("OHLCV", "ohlcv"):
        g[k] = pd.DataFrame({"d": day, "s": slot, "x": df[col].values}).pivot_table(index="d", columns="s", values="x", aggfunc="last").reindex(columns=range(78))
    days = g["C"].index; ok = g["C"][0].notna() & (g["C"].notna().sum(axis=1) >= 70)  # full days only (skip half days)
    G = {k: v.values for k, v in g.items()}
    last = g["C"].ffill(axis=1).iloc[:, -1].values
    pc = np.r_[np.nan, last[:-1]]  # prior session's close
    tp = (G["H"] + G["L"] + G["C"]) / 3; vol = np.nan_to_num(G["V"])
    G["VWAP"] = np.nancumsum(np.nan_to_num(tp) * vol, axis=1) / np.maximum(np.cumsum(vol, axis=1), 1)
    return days, ok.values, G, last, pc


def noise(df):
    days, ok, G, last, pc = day_grid(df); O0 = G["O"][:, 0]
    mv = pd.DataFrame(np.abs(G["C"] / O0[:, None] - 1)); sig = mv.rolling(14, min_periods=14).mean().shift(1).values
    ret = np.zeros(len(days)); n = np.zeros(len(days))
    checks = list(range(5, 72, 6))  # bar closes at 10:00, 10:30, ..., 15:30
    for i in range(len(days)):
        if not ok[i] or np.isnan(pc[i]) or np.isnan(sig[i]).any(): continue
        pos, ent, r, t = 0, 0.0, 0.0, 0
        for k in checks:
            p = G["C"][i, k]
            if np.isnan(p): continue
            ub, lb, vw = max(O0[i], pc[i]) * (1 + sig[i, k]), min(O0[i], pc[i]) * (1 - sig[i, k]), G["VWAP"][i, k]
            if pos == 1 and p < max(ub, vw): r += p / ent - 1 - IC; pos = 0
            elif pos == -1 and p > min(lb, vw): r += 1 - p / ent - IC; pos = 0
            if pos == 0 and (p > ub or p < lb): pos = 1 if p > ub else -1; ent = p; r -= IC; t += 1
        if pos: r += pos * (last[i] / ent - 1) - IC
        ret[i], n[i] = r, t
    return pd.Series(ret, days)[ok], pd.Series(n, days)[ok]


def vwap(df):
    days, ok, G, last, pc = day_grid(df); C = pd.DataFrame(G["C"]).ffill(axis=1).values
    pos = np.sign(C - G["VWAP"])[:, :-1]  # decided at each bar's close, held to the next bar's close
    r = np.nansum(pos * (C[:, 1:] / C[:, :-1] - 1), axis=1)
    flips = np.abs(np.diff(np.c_[np.zeros(len(days)), pos, np.zeros(len(days))], axis=1)).sum(axis=1)
    ret = r - flips * IC
    return pd.Series(ret, days)[ok], pd.Series(flips / 2, days)[ok]


def orb5(df, target_r=10):
    days, ok, G, last, pc = day_grid(df); ret = np.zeros(len(days)); n = np.zeros(len(days))
    for i in range(len(days)):
        o, c, h, l = G["O"][i, 0], G["C"][i, 0], G["H"][i, 0], G["L"][i, 0]
        if not ok[i] or c == o: continue
        d = 1 if c > o else -1; stop = l if d == 1 else h; risk = abs(c - stop)
        if risk <= 0: continue
        tgt = c + d * target_r * risk; ex = last[i]
        for k in range(1, 78):
            hi, lo = G["H"][i, k], G["L"][i, k]
            if np.isnan(hi): continue
            if (d == 1 and lo <= stop) or (d == -1 and hi >= stop): ex = stop; break
            if (d == 1 and hi >= tgt) or (d == -1 and lo <= tgt): ex = tgt; break
        ret[i] = d * (ex / c - 1) - 2 * IC; n[i] = 1
    return pd.Series(ret, days)[ok], pd.Series(n, days)[ok]


def gao(df):
    days, ok, G, last, pc = day_grid(df)
    r1 = G["C"][:, 5] / pc - 1; ent = G["C"][:, 71]
    ret = np.sign(r1) * (last / ent - 1) - 2 * IC * (r1 != 0)
    good = ok & ~np.isnan(ret)
    return pd.Series(np.nan_to_num(ret), days)[good], pd.Series((r1 != 0).astype(float), days)[good]


def gap(df, lo=0.0015, hi=0.01):
    days, ok, G, last, pc = day_grid(df); ret = np.zeros(len(days)); n = np.zeros(len(days))
    for i in range(len(days)):
        o = G["O"][i, 0]
        if not ok[i] or np.isnan(pc[i]): continue
        g = o / pc[i] - 1
        if not lo <= abs(g) <= hi: continue
        d = -np.sign(g); stop = o + np.sign(g) * abs(o - pc[i]); ex = G["C"][i, 11]
        for k in range(0, 12):  # until the 10:30 bar close
            hi_, lo_ = G["H"][i, k], G["L"][i, k]
            if np.isnan(hi_): continue
            if (d == 1 and lo_ <= stop) or (d == -1 and hi_ >= stop): ex = stop; break
            if (d == 1 and hi_ >= pc[i]) or (d == -1 and lo_ <= pc[i]): ex = pc[i]; break
        ret[i] = d * (ex / o - 1) - 2 * IC; n[i] = 1
    return pd.Series(ret, days)[ok], pd.Series(n, days)[ok]


# ---------- swing (daily) ----------
def rsi(c, n):
    d = c.diff(); up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean(); dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def run_rules(c, entry, exit_):
    """Long-only state machine on daily closes: enter at the close when entry[t], exit at the close when exit_[t]."""
    pos = np.zeros(len(c)); inn = False
    for t in range(len(c)):
        if not inn and entry.iloc[t]: inn = True
        elif inn and exit_.iloc[t]: inn = False
        pos[t] = inn
    return pd.Series(pos, c.index)


def swing_returns(c, pos):
    h = pos.shift(1).fillna(0)
    r = h * c.pct_change().fillna(0) - pos.diff().abs().fillna(0) * SC - h * FIN / 252
    trades = (pos.diff() > 0).astype(float)
    return r, trades


def swing_all(d):
    c, h, l = d["Close"], d["High"], d["Low"]
    up = c > c.rolling(200).mean(); r2 = rsi(c, 2); P = {}
    P["crsi"] = run_rules(c, up & (r2 + r2.shift(1) < 45), r2 > 65)
    P["d7"] = run_rules(c, up & (c <= c.rolling(7).min()), c >= c.rolling(7).max())
    ibs = (c - l) / (h - l).replace(0, np.nan)
    P["ibs"] = run_rules(c, (ibs < 0.25) & (rsi(c, 21) < 45), c > c.shift(1))
    m = c.index.to_period("M"); k = pd.Series(range(len(c)), c.index).groupby(m).cumcount()
    n_in = pd.Series(1, c.index).groupby(m).transform("size"); from_end = n_in - k  # 1 = last trading day
    P["tom"] = pd.Series(((from_end <= 2) | (k <= 1)).astype(float).values, c.index)  # in from the 2nd-last close to the 3rd day's close
    drop3 = (r2 < r2.shift(1)) & (r2.shift(1) < r2.shift(2)) & (r2.shift(2) < r2.shift(3)) & (r2.shift(3) < 60)
    P["r3"] = run_rules(c, up & drop3 & (r2 < 10), r2 > 70)
    sma5 = c.rolling(5).mean()
    P["rsi2"] = run_rules(c, up & (r2 < 10), c > sma5)
    out = {}
    for k_, pos in P.items():
        pos = pos.where(c.rolling(200).count() >= 200, 0.0)
        out[k_] = swing_returns(c, pos) + (pos,)
    return out
