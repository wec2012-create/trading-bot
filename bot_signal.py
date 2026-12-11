"""THE BOT'S CURRENT STRATEGY: 1.25x of [1/3 BAA-Aggressive at 1.25x + 1/3 GTAA Agg-6 + 1/3 static 40/40/20 SPY/IEF/GLD].
Schedule (matches the backtest): GTAA and static use the signal from the last month-end; the BAA sleeve is
split into 4 tranches whose signals refresh 0/5/10/15 trading days after month-end, so the bot trades
roughly weekly in small pieces. Targets are stateless: recomputed from price history each run.
python bot_signal.py [--date YYYY-MM-DD] [--month-end]"""
import argparse
import numpy as np
import pandas as pd
import backtest as bt
from strategy import STRATEGIES

# (strategy, capital share, sleeve leverage); whole portfolio then scaled by TOTAL_LEV.
# Chosen by improve.py (pre-registered test) and frequency.py (tranching BAA: Sharpe 0.91 vs 0.87 untranched).
SLEEVES = [("baa_agg", 1 / 3, 1.25), ("gtaa6", 1 / 3, 1.0), ("static", 1 / 3, 1.0)]
TOTAL_LEV = 1.25
TRANCHED = {"baa_agg"}
OFFSETS = (0, 5, 10, 15)  # trading days after month-end (same as backtest.py --tranches 4)
BORROW = "BORROWED (margin)"


def month_end_positions(idx, today_is_month_end=False):
    me = list(np.where(idx.month[:-1] != idx.month[1:])[0])
    if today_is_month_end and (not me or me[-1] != len(idx) - 1): me.append(len(idx) - 1)
    return me


def rebalance_dates(idx, today_is_month_end=False):
    """offset -> latest date <= idx[-1] on which that tranche last refreshed its signal."""
    me = month_end_positions(idx, today_is_month_end); out = {}
    for off in OFFSETS:
        c = [j + off for j in me if j + off <= len(idx) - 1]
        out[off] = idx[c[-1]] if c else idx[0]
    return out


def targets(sig, date, today_is_month_end=False):
    """Combined target weights (fractions of equity); leverage beyond cash shows as a negative BORROW line."""
    s = sig.loc[:date]; rd = rebalance_dates(s.index, today_is_month_end); w = {}
    for name, share, lev in SLEEVES:
        dates = [rd[o] for o in OFFSETS] if name in TRANCHED else [rd[0]]
        for d in dates:
            for a, x in STRATEGIES[name].weights(s, d).items():
                if x > 1e-9: w[a] = w.get(a, 0) + TOTAL_LEV * share * lev * x / len(dates)
    excess = sum(w.values()) - 1
    for cash in ("BIL", "SHY"):  # never borrow to hold T-bills: net borrowing against cash first
        if excess > 1e-9 and cash in w:
            cut = min(excess, w[cash]); w[cash] -= cut; excess -= cut
            if w[cash] < 1e-9: del w[cash]
    if excess > 1e-9: w[BORROW] = -excess
    return dict(sorted(w.items(), key=lambda t: -t[1]))


def load_signals():
    syms = sorted({s for n, _, _ in SLEEVES for s in STRATEGIES[n].UNIVERSE + [STRATEGIES[n].CASH]})
    data = bt.load(syms)
    return bt.total_return(pd.DataFrame({s: data[s]["close"] for s in syms}).dropna(), bt.load_divs())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--date"); ap.add_argument("--month-end", action="store_true")
    a = ap.parse_args(); sig = load_signals(); d = pd.Timestamp(a.date) if a.date else sig.index[-1]
    print(f"Target portfolio as of {d:%Y-%m-%d} close (trade next open):")
    for k, x in targets(sig, d, a.month_end).items(): print(f"  {k:<18} {x:7.1%}")
