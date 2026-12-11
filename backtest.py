"""python backtest.py [--synthetic] [--strategy trend|gtaa6|all]"""
import argparse, os
import numpy as np
import pandas as pd
from strategy import STRATEGIES, ALL_SYMBOLS

WIDE = {"EFA", "VNQ", "VGK", "EWJ", "EEM", "DBC", "HYG"}  # 5 bp/side, others 2 bp
BP = {s: (5e-4 if s in WIDE else 2e-4) for s in ALL_SYMBOLS}
CAP0, MIN_CHG, WARMUP = 100_000.0, 0.02, 260


def synthetic(n=3000, seed=1):
    rng = np.random.default_rng(seed); idx = pd.bdate_range("2014-01-01", periods=n); out = {}
    for s in ALL_SYMBOLS:
        mu, sg = (0.015, 0.01) if s in ("SHY", "BIL") else (0.06, 0.16)
        r = rng.normal((mu - sg**2 / 2) / 252, sg / np.sqrt(252), n); c = 100 * np.exp(np.cumsum(r))
        o = np.r_[100, c[:-1]] * (1 + rng.normal(0, sg / np.sqrt(252) / 4, n))
        out[s] = pd.DataFrame({"open": o, "close": c}, index=idx)
    return out


def load(syms):
    return {s: pd.read_parquet(f"data/{s}.parquet") for s in syms}


def load_divs():
    if not os.path.exists("data/dividends.csv"): return None
    return pd.read_csv("data/dividends.csv", parse_dates=["ex_date"]).set_index("ex_date")


def total_return(px, divs):
    """Dividend-adjusted closes for signals (raw prices still used for fills)."""
    if divs is None: return px
    f = pd.DataFrame(1.0, index=px.index, columns=px.columns)
    for d, r in divs.iterrows():
        if r.symbol in px and d in px.index:
            prev = px[r.symbol].shift(1).loc[d]
            if prev > 0: f.loc[d, r.symbol] = 1 + r.amount / prev
    return px * f.cumprod()


def run(strat, data, divs=None, offset=0, freq="M"):
    """offset = trading days after month-end to rebalance (used for tranching); freq "W" = every week's last day."""
    syms = list(dict.fromkeys(strat.UNIVERSE + [strat.CASH]))
    px = pd.DataFrame({s: data[s]["close"] for s in syms}).dropna()
    op = pd.DataFrame({s: data[s]["open"] for s in syms}).reindex(px.index)
    sig = total_return(px, divs); idx = px.index
    wk = idx.to_period("W")
    me = np.where((idx.month[:-1] != idx.month[1:]) if freq == "M" else (wk[:-1] != wk[1:]))[0]
    month_end = set(idx[np.minimum(me + offset, len(idx) - 1)])
    shares = pd.Series(0.0, index=syms); cash = CAP0; ntr = 0; pending = None; eq = {}
    for i, d in enumerate(idx):
        if divs is not None and d in divs.index:
            for _, r in divs.loc[[d]].iterrows():
                if r.symbol in shares: cash += shares[r.symbol] * r.amount
        if pending is not None:  # fill at next day's open
            o = op.loc[d]; E = cash + (shares * o).sum()
            for s in syms:
                dw = pending.get(s, 0.0) - shares[s] * o[s] / E
                if abs(dw) < MIN_CHG: continue
                q = dw * E / o[s]; shares[s] += q; cash -= q * o[s] + abs(q) * o[s] * BP[s]; ntr += 1
            pending = None
        if i >= WARMUP: eq[d] = cash + (shares * px.loc[d]).sum()
        if d in month_end and i >= WARMUP: pending = strat.weights(sig, d)
    return pd.Series(eq), ntr


def stats(e):
    r = e.pct_change().dropna(); yrs = (e.index[-1] - e.index[0]).days / 365.25
    return ((e.iloc[-1] / e.iloc[0]) ** (1 / yrs) - 1, r.std() * 252**.5,
            r.mean() / r.std() * 252**.5, (e / e.cummax() - 1).min())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--strategy", default="all", choices=["all", *STRATEGIES])
    ap.add_argument("--tranches", type=int, default=1, help="also run N staggered-rebalance tranches")
    a = ap.parse_args()
    names = list(STRATEGIES) if a.strategy == "all" else [a.strategy]
    data = synthetic() if a.synthetic else load(ALL_SYMBOLS)
    divs = None if a.synthetic else load_divs()
    if not a.synthetic and divs is None:
        print("NOTE: no data/dividends.csv -> price-only returns (understates bonds/BIL ~1-5%/yr)")
    curves = {}
    for n in names:
        e, ntr = run(STRATEGIES[n], data, divs); curves[n] = e
        c, v, sh, dd = stats(e)
        print(f"[{n}] CAGR {c:.2%} | Vol {v:.2%} | Sharpe {sh:.2f} | MaxDD {dd:.2%} | Trades {ntr}")
        if a.tranches > 1 and n != "trend":  # N equal sub-accounts rebalancing on staggered days
            offs = [round(k * 20 / a.tranches) for k in range(a.tranches)]
            parts = [run(STRATEGIES[n], data, divs, o)[0] for o in offs]
            t = sum(p.reindex(e.index).ffill() / a.tranches for p in parts); curves[n + "_t"] = t
            c, v, sh, dd = stats(t)
            print(f"[{n}_t{a.tranches}] CAGR {c:.2%} | Vol {v:.2%} | Sharpe {sh:.2f} | MaxDD {dd:.2%}")
    first = min(e.index[0] for e in curves.values())
    spy = total_return(pd.DataFrame({"SPY": data["SPY"]["close"]}), divs)["SPY"].loc[first:]
    curves["SPY"] = spy / spy.iloc[0] * CAP0
    bc, _, _, bdd = stats(curves["SPY"])
    print(f"[SPY buy&hold, same period] CAGR {bc:.2%} | MaxDD {bdd:.2%}")
    out = pd.DataFrame(curves); out.index.name = "date"; out.to_csv("equity.csv")
    src = open("data/SOURCE").read().strip() if os.path.exists("data/SOURCE") else "databento"
    open("equity.meta", "w").write("synthetic" if a.synthetic else src)


if __name__ == "__main__":
    main()
