"""Crypto carry (cash-and-carry): own the coin and short the same amount of its perpetual future, so price moves cancel out, and
collect the funding that perpetual buyers pay shorts when the market leans long. Source: Schmeling, Schrimpf & Todorov,
"Crypto Carry" (BIS working paper 1087, 2023). Rules fixed before the first backtest (Dec 30, 2026), no tuning:
  - Bitcoin and Ethereum, half the account each.
  - In a trade, 2/3 of a half buys the coin and 1/3 is margin for a short perpetual of the same size (2x on the margin).
  - Open when the last 7 days' funding averages more than 5% a year; close when that average turns negative. Decided on data up
    to the previous day's close (00:00 UTC), done at the next close.
  - Every day the two legs are set back to 2/3 : 1/3 (the short's profit or loss moves between them), 0.1% on what moves.
  - Costs: 0.25% per side on each leg to open or close (fees + slippage). Out of a trade, cash earns T-bills minus 0.3% a year;
    margin cash in a trade earns nothing.
  - If the perpetual's daily mark-price high (what Binance liquidates on) rises far enough to use up the margin (less 0.5%
    maintenance), the short is liquidated: the
    margin is lost, the coin is kept and sold at that close, and the half sits in cash until the next signal.
Shared by backtest.py and paper.py. sim(...) -> (daily equity of $1, trades list, state of each half)."""
import numpy as np, pandas as pd

COINS, K, OPEN, CLOSE, COST, MOVE, PCOST, MM = ["BTC", "ETH"], 2 / 3, 0.05, 0.0, 0.0025, 0.001, 0.0005, 0.005


def sim(spot, perp, high, fund, rf, start=None, open_=OPEN, close_=CLOSE):
    """spot/perp/high: daily spot closes, perp closes and perp mark-price highs per coin; fund: funding earned per day by a $1 short (sum of the day's payments);
    rf: daily rate earned on idle cash. All indexed by the same days. start: no trade opens before this day."""
    days = spot.index; n = len(days); ann = fund.rolling(7).mean() * 365
    half = {c: {"v": 0.5, "on": False, "S": 0.0, "M": 0.0, "pin": None, "tin": None, "fsum": 0.0} for c in COINS}
    eq, trades = [], []
    s0 = 0 if start is None else int(np.searchsorted(days, pd.Timestamp(start)))
    for t in range(1, n):
        d = days[t]
        for c in COINS:
            h = half[c]; a = ann[c].iloc[t - 1]  # known at yesterday's close
            if h["on"]:
                rs, rp = spot[c].iloc[t] / spot[c].iloc[t - 1] - 1, perp[c].iloc[t] / perp[c].iloc[t - 1] - 1
                up = high[c].iloc[t] / perp[c].iloc[t - 1] - 1
                if h["S"] * up >= h["M"] - MM * h["S"] * (1 + up):  # the day's high used up the margin: short liquidated
                    S = h["S"] * (1 + rs); h["v"] = S * (1 - COST); trades.append({"coin": c, "in": h["tin"], "out": f"{d:%Y-%m-%d}", "why": "short liquidated",
                                                                                 "pl": h["v"] - h["v0"], "funding": h["fsum"]}); h.update(on=False, S=0.0, M=0.0); continue
                f = fund[c].iloc[t]; S = h["S"] * (1 + rs); M = h["M"] - h["S"] * rp + h["S"] * f; h["fsum"] += h["S"] * f
                v = S + M; tgt = K * v; cost = MOVE * abs(S - tgt) + PCOST * abs(tgt - h["S"] * (1 + rp)); v -= cost
                h.update(v=v, S=K * v, M=(1 - K) * v)
                if a < close_:  # funding turned negative: close both legs at this close
                    h["v"] = v * (1 - COST * K * 2); trades.append({"coin": c, "in": h["tin"], "out": f"{d:%Y-%m-%d}", "why": "funding below 0", "pl": h["v"] - h["v0"], "funding": h["fsum"]})
                    h.update(on=False, S=0.0, M=0.0)
            else:
                h["v"] *= 1 + rf.iloc[t]
                if t >= s0 and np.isfinite(a) and a > open_:
                    h["v0"] = h["v"]; v = h["v"] * (1 - COST * K * 2)
                    h.update(on=True, v=v, S=K * v, M=(1 - K) * v, pin=float(spot[c].iloc[t]), tin=f"{d:%Y-%m-%d}", fsum=0.0)
        if t < s0:
            for c in COINS: half[c].update(v=0.5, on=False, S=0.0, M=0.0)
            trades = []
        eq.append(sum(h["v"] for h in half.values()))
    return pd.Series(eq, days[1:]), trades, half


def daily_funding(raw):
    """raw: funding payments per coin (index = payment time UTC) -> sum per UTC day."""
    return raw.groupby(raw.index.floor("D")).sum()
