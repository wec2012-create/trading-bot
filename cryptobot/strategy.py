"""Crypto bot. PRE-REGISTERED (rules written before the first test; published-style defaults, NOT tuned):
  Universe: BTC and ETH (the only coins with long history and deep liquidity). Long or cash only, no leverage.
  Signal per coin: average of 4 trend votes, each 1 if price > its N-day moving average else 0,
    N = 20, 50, 100, 200 (trend in crypto: Liu & Tsyvinski 2021; Detzel et al. 2021). Signal in {0, .25, .5, .75, 1}.
  Size: each coin gets half the risk budget, 1/vol sized for 40%/yr per coin at full signal, capped at 50% of
    the account per coin. Rest sits in cash (earns T-bills in the backtest; 0 in the paper sim).
  Daily check at 00:00 UTC; trade only if a weight moves by > 5 points. Cost 0.25% per dollar traded (Alpaca taker fee + spread)."""
import numpy as np
import pandas as pd

COINS = {"BTC": "BTC-USD", "ETH": "ETH-USD"}
LOOKBACKS, COIN_VOL, CAP, BAND, COST = (20, 50, 100, 200), 0.40, 0.5, 0.05, 0.0025


def target_weights(px):
    r = px.pct_change(fill_method=None)
    sig = sum((px > px.rolling(n, min_periods=n).mean()).astype(float) for n in LOOKBACKS) / len(LOOKBACKS)
    v = r.ewm(span=30, min_periods=30).std() * np.sqrt(365)
    w = (sig * COIN_VOL / v).clip(upper=CAP)
    return w.where(px.rolling(200).mean().notna(), 0.0).fillna(0)


def hold(w):
    """Apply the 5-point band; target from day t close is held from day t+1."""
    out, cur = [], pd.Series(0.0, index=w.columns)
    for _, row in w.iterrows():
        for c in w.columns:
            if abs(row[c] - cur[c]) > BAND or (row[c] == 0 and cur[c] != 0): cur[c] = row[c]
        out.append(cur.copy())
    return pd.DataFrame(out, index=w.index).shift(1).fillna(0)


def simulate(h, px, rf):
    r = px.pct_change(fill_method=None).fillna(0)
    cash = (1 - h.sum(axis=1)) * rf.reindex(px.index).ffill().fillna(0)
    return (h * r).sum(axis=1) + cash - h.diff().abs().sum(axis=1).fillna(0) * COST
