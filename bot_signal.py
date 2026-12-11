"""THE BOT'S CURRENT STRATEGY: 1.25x of [1/3 BAA-Aggressive at 1.25x + 1/3 GTAA Agg-6 + 1/3 static 40/40/20 SPY/IEF/GLD].
Prints the target portfolio (fractions of account equity) as of the latest close.
python bot_signal.py [--date YYYY-MM-DD]
Note: the backtest splits the BAA sleeve into 4 tranches rebalanced 0/5/10/15 trading days
after month-end; this prints the month-end (tranche 1) signal."""
import argparse
import pandas as pd
import backtest as bt
from strategy import STRATEGIES

# (strategy, capital share, sleeve leverage); whole portfolio then scaled by TOTAL_LEV.
# Chosen by improve.py (pre-registered test): Sharpe 0.92 vs 0.87, CAGR 11.1% vs 10.1% (2008-2026 backtest).
SLEEVES = [("baa_agg", 1 / 3, 1.25), ("gtaa6", 1 / 3, 1.0), ("static", 1 / 3, 1.0)]
TOTAL_LEV = 1.25
BORROW = "BORROWED (margin)"


def targets(sig, date):
    """Combined target weights; leverage shows up as a negative BORROW line."""
    w = {}
    for name, share, lev in SLEEVES:
        for a, x in STRATEGIES[name].weights(sig, date).items():
            if x > 1e-9: w[a] = w.get(a, 0) + TOTAL_LEV * share * lev * x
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
    ap = argparse.ArgumentParser(); ap.add_argument("--date")
    sig = load_signals(); d = pd.Timestamp(ap.parse_args().date) if ap.parse_args().date else sig.index[-1]
    print(f"Target portfolio as of {d:%Y-%m-%d} close (trade next open):")
    for a, x in targets(sig, d).items(): print(f"  {a:<18} {x:7.1%}")
