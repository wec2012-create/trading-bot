"""Strategies. Each exposes UNIVERSE, CASH and weights(closes_df, date) -> dict.
closes_df should be total-return adjusted when dividends are available."""
import numpy as np
import pandas as pd


class Trend:
    """Baseline: Faber 200d SMA filter, inverse-vol weights, cap 35%, SHY cash."""
    name, UNIVERSE, CASH, CAP = "trend", ["SPY", "EFA", "IEF", "TLT", "GLD", "VNQ"], "SHY", 0.35

    def weights(self, closes, date):
        c = closes.loc[:date]
        inv, on = {}, {}
        for s in self.UNIVERSE:
            x = c[s].dropna()
            if len(x) < 201:
                inv[s], on[s] = 0.0, False; continue
            vol = x.pct_change().iloc[-60:].std() * np.sqrt(252)
            inv[s] = 1 / vol if vol > 0 else 0.0
            on[s] = x.iloc[-1] > x.iloc[-200:].mean()
        tot = sum(inv.values())
        w = {s: (min(inv[s] / tot, self.CAP) if on[s] and tot > 0 else 0.0) for s in self.UNIVERSE}
        w[self.CASH] = 1.0 - sum(w.values())
        return w


class GTAAAgg:
    """RESEARCH.md pick: top 6 of 12 by mean 1/3/6/12m momentum; each slot needs
    close > 10-month SMA and mom > 0, else BIL. Equal 1/6 slots. Params untuned."""
    name = "gtaa6"
    UNIVERSE = ["SPY", "QQQ", "IWM", "VGK", "EWJ", "EEM", "VNQ", "DBC", "GLD", "TLT", "HYG", "LQD"]
    CASH, N_TOP, SMA_M, LOOKBACKS = "BIL", 6, 10, (1, 3, 6, 12)

    def weights(self, closes, date):
        m = closes.loc[:date].resample("ME").last()
        m.iloc[-1] = closes.loc[:date].iloc[-1]  # today's close as current month-end
        mom, ok = {}, {}
        for a in self.UNIVERSE:
            p = m[a].dropna()
            if len(p) < 13: continue
            mom[a] = np.mean([p.iloc[-1] / p.iloc[-1 - k] - 1 for k in self.LOOKBACKS])
            ok[a] = p.iloc[-1] > p.iloc[-self.SMA_M:].mean() and mom[a] > 0
        w = {a: 0.0 for a in self.UNIVERSE} | {self.CASH: 0.0}
        for a in sorted(mom, key=mom.get, reverse=True)[: self.N_TOP]:
            w[a if ok[a] else self.CASH] += 1 / self.N_TOP
        w[self.CASH] += 1 - sum(w.values())  # unfilled slots (short history) -> cash
        return w


def month_px(closes, date, cols):
    """Month-end total-return closes up to `date`, with today's close as the latest row."""
    c = closes.loc[:date, cols]; m = c.resample("ME").last(); m.iloc[-1] = c.iloc[-1]
    return m.dropna()


def m13612w(p):  # Keller's weighted momentum: 12*r1 + 4*r3 + 2*r6 + r12
    return 12 * (p.iloc[-1] / p.iloc[-2] - 1) + 4 * (p.iloc[-1] / p.iloc[-4] - 1) + \
        2 * (p.iloc[-1] / p.iloc[-7] - 1) + (p.iloc[-1] / p.iloc[-13] - 1)


class BAA:
    """Keller (2022) Bold Asset Allocation, published rules. Canary: all 13612W momentums > 0
    -> top N offensive by SMA(13) ratio; else top 3 defensive, each replaced by BIL if weaker than BIL."""
    CASH = "BIL"; CANARY = ["SPY", "EFA", "EEM", "AGG"]
    DEFENSIVE = ["TIP", "DBC", "BIL", "IEF", "TLT", "LQD", "AGG"]

    def __init__(self, name, offensive, n_off):
        self.name, self.OFF, self.N = name, offensive, n_off
        self.UNIVERSE = sorted(set(offensive + self.CANARY + self.DEFENSIVE) - {self.CASH})

    def weights(self, closes, date):
        m = month_px(closes, date, self.UNIVERSE + [self.CASH])
        if len(m) < 13: return {self.CASH: 1.0}
        rel = m.iloc[-1] / m.iloc[-13:].mean(); w = {}
        if all(m13612w(m[c]) > 0 for c in self.CANARY):
            for a in rel[self.OFF].nlargest(self.N).index: w[a] = w.get(a, 0) + 1 / self.N
        else:
            for a in rel[self.DEFENSIVE].nlargest(3).index:
                k = a if rel[a] >= rel[self.CASH] else self.CASH; w[k] = w.get(k, 0) + 1 / 3
        return w


class VAA:
    """Keller & Keuning (2017) VAA-G4: if all offensive 13612W > 0 hold the best offensive,
    else the best defensive (100%)."""
    name, OFF, DEF, CASH = "vaa", ["SPY", "EFA", "EEM", "AGG"], ["LQD", "IEF"], "SHY"
    UNIVERSE = OFF + DEF

    def weights(self, closes, date):
        m = month_px(closes, date, self.UNIVERSE + [self.CASH])
        if len(m) < 13: return {self.CASH: 1.0}
        s = {a: m13612w(m[a]) for a in self.UNIVERSE + [self.CASH]}
        pool = self.OFF if all(s[a] > 0 for a in self.OFF) else self.DEF + [self.CASH]
        return {max(pool, key=s.get): 1.0}


class GEM:
    """Antonacci Global Equities Momentum: 12m return; SPY vs T-bills (abs), SPY vs EFA (rel); else AGG."""
    name, UNIVERSE, CASH = "gem", ["SPY", "EFA", "AGG"], "BIL"

    def weights(self, closes, date):
        m = month_px(closes, date, self.UNIVERSE + [self.CASH])
        if len(m) < 13: return {self.CASH: 1.0}
        r = m.iloc[-1] / m.iloc[-13] - 1
        if r["SPY"] <= r["BIL"]: return {"AGG": 1.0}
        return {"SPY" if r["SPY"] >= r["EFA"] else "EFA": 1.0}


class Static:
    """Fixed balanced sleeve, no timing: 40% SPY / 40% IEF / 20% GLD, rebalanced monthly."""
    name, CASH, W = "static", "BIL", {"SPY": 0.4, "IEF": 0.4, "GLD": 0.2}
    UNIVERSE = list(W)

    def weights(self, closes, date):
        return dict(self.W)


G12 = ["SPY", "QQQ", "IWM", "VGK", "EWJ", "EEM", "VNQ", "DBC", "GLD", "TLT", "HYG", "LQD"]
STRATEGIES = {s.name: s for s in (Trend(), GTAAAgg(), BAA("baa_bal", G12, 6),
                                  BAA("baa_agg", ["QQQ", "EEM", "EFA", "AGG"], 1), VAA(), GEM(), Static())}
ALL_SYMBOLS = sorted({x for s in STRATEGIES.values() for x in s.UNIVERSE + [s.CASH]})
