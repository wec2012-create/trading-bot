"""Futures bot v2. PRE-REGISTERED (written before any v2 test; parameters are published defaults, NOT tuned):
  Universe: all 40 markets in fetch.py (rule: every liquid US future Yahoo carries).
  Sleeve A, trend: EWMAC crossovers 8/32, 16/64, 32/128, 64/256 (Carver, "Systematic Trading" 2015), each
    scaled by its published forecast scalar (5.3, 3.75, 2.65, 1.87), averaged, capped at +/-20.
    Risk budget: equal per asset class (6 classes), equal per market inside a class, 1/vol sizing.
  Sleeve B, risk parity: long equities / rates / gold, equal risk per class, 1/vol inside (unchanged from v1).
  Each sleeve scaled to 10% trailing vol, combined 50/50, book scaled to 12% vol, gross notional <= 6x.
  Weekly rebalance on the week's last close, executed next day, 3 bp cost per unit of notional traded.
Weights are notional exposure / account equity; collateral earns T-bills."""
import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from fetch import MARKETS

TARGET_VOL, SLEEVE_VOL, GROSS_CAP, COST = 0.12, 0.10, 6.0, 3e-4
EWMAC = [(8, 32, 5.3), (16, 64, 3.75), (32, 128, 2.65), (64, 256, 1.87)]
RP_CLASSES = {"equity": ["ES", "NQ", "YM", "RTY", "NKD"], "rates": ["ZT", "ZF", "ZN", "ZB"], "gold": ["GC"]}
CLASS = {s: m[1] for s, m in MARKETS.items()}


def load(path="data/fut"):
    px = pd.DataFrame({s: pd.read_parquet(f"{path}/{s}.parquet")["close"] for s in MARKETS}).sort_index()
    return px[px.index.dayofweek < 5]


def returns(px):
    """Daily returns. Commodities: roll-gap filter (|r| > 5 x trailing vol and > 3% -> 0).
    All markets: >10-sigma and >5% prints treated as data errors (real crashes are ~4-5 sigma)."""
    r = px.pct_change(fill_method=None)
    sd = r.rolling(60, min_periods=20).std().shift(1)
    com = [s for s in r.columns if CLASS[s] in ("metals", "energy", "ags")]
    bad = ((r.abs() > 5 * sd) & (r.abs() > 0.03))
    bad.loc[:, [c for c in r.columns if c not in com]] = False
    bad |= (r.abs() > 10 * sd) & (r.abs() > 0.05)
    return r.mask(bad, 0.0), int(bad.sum().sum())


def vol(r): return r.ewm(span=60, min_periods=40).std() * np.sqrt(252)


def forecast(r):
    """EWMAC forecast in [-20, 20], computed on the filtered cumulative-return index."""
    p = (1 + r.fillna(0)).cumprod().where(r.notna().cumsum() > 0)
    sdp = p * r.ewm(span=36, min_periods=20).std()  # daily price vol in price units
    f = sum(((p.ewm(span=a, min_periods=b).mean() - p.ewm(span=b, min_periods=b).mean()) / sdp) * k
            for a, b, k in EWMAC) / len(EWMAC)
    return f.clip(-20, 20)


def forecast_improved(r):
    """Improved bot (improved/test.py, U3): average of EWMAC and Carver's breakout rule (20-320 day ranges), capped at +/-20."""
    p = (1 + r.fillna(0)).cumprod().where(r.notna().cumsum() > 0); f = 0
    for n, k in ((20, .67), (40, .70), (80, .73), (160, .74), (320, .74)):
        hi, lo = p.rolling(n).max(), p.rolling(n).min()
        f = f + (40 * (p - (hi + lo) / 2) / (hi - lo)).ewm(span=n // 4, min_periods=n // 4).mean() * k / 5
    return ((forecast(r) + f.clip(-20, 20)) / 2).clip(-20, 20)


BUFFER = 0.10 * 0.02  # improved bot: no trade within this much of the target, divided by the market's volatility


def trend_weights(r, fc=None):
    fc = fc or forecast
    live = vol(r).notna() & fc(r).notna()
    cls = pd.Series(CLASS)
    w = pd.DataFrame(0.0, index=r.index, columns=r.columns)
    n_cls = sum(live[cls[cls == c].index].any(axis=1).astype(int) for c in cls.unique()).replace(0, np.nan)
    f, v = fc(r), vol(r)
    for c in cls.unique():
        m = cls[cls == c].index
        n_in = live[m].sum(axis=1).replace(0, np.nan)
        w[m] = (f[m] / 10 / v[m]).div(n_in, axis=0).div(n_cls, axis=0)
    return w.where(live, 0.0).fillna(0)


def rp_weights(r):
    iv = 1 / vol(r); w = pd.DataFrame(0.0, index=r.index, columns=r.columns)
    ncls = sum(iv[m].notna().any(axis=1).astype(int) for m in RP_CLASSES.values()).replace(0, np.nan)
    for c, m in RP_CLASSES.items():
        sub = iv[m]; cnt = sub.notna().sum(axis=1).replace(0, np.nan)
        w[m] = sub.div(cnt, axis=0).div(ncls, axis=0)
    return w.fillna(0)


def scale_to_vol(w, r, target):
    """Scale so trailing 60d realized vol of the (lagged) portfolio hits target. No look-ahead."""
    pr = (w.shift(1) * r.fillna(0)).sum(axis=1)
    rv = pr.rolling(60, min_periods=40).std().shift(1) * np.sqrt(252)
    return w.mul((target / rv).clip(upper=20).fillna(0), axis=0)


def target_weights(r, fc=None):
    a = scale_to_vol(trend_weights(r, fc), r, SLEEVE_VOL)
    b = scale_to_vol(rp_weights(r), r, SLEEVE_VOL)
    w = scale_to_vol(0.5 * a + 0.5 * b, r, TARGET_VOL)
    g = w.abs().sum(axis=1); w = w.mul((GROSS_CAP / g).clip(upper=1).fillna(0), axis=0)
    return w, a, b


def weekly_hold(w):
    """Target set on each week's last trading day; held from the next day (1-day lag)."""
    wk = pd.Series(w.index.to_period("W"), index=w.index)
    return w.where(wk != wk.shift(-1)).ffill().shift(1).fillna(0)


def simulate(w_hold, r, rf):
    gross = (w_hold * r.fillna(0)).sum(axis=1)
    cost = w_hold.diff().abs().sum(axis=1).fillna(0) * COST
    return gross - cost + rf.reindex(r.index).fillna(0)
