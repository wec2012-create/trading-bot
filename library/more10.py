"""Ten more library strategies (added 2026-12-29). Rules fixed from their published sources BEFORE any backtest; no tuning.
Each function returns daily weights W: W.loc[d] = share of the account in each fund during session d (decided at the
close before d, or known in advance for calendar rules). The rest is in T-bills. Shared by backtest.py and paper.py.
  gtaa     Faber GTAA 5 (2007): 20% each in SPY, EFA, IEF, VNQ, DBC, each only while its month-end close is above its
           10-month average (of month-end closes); otherwise that 20% sits in T-bills. Monthly.
  sector   Sector momentum (Faber 2010 / Quantpedia): the 3 strongest of XLB XLE XLF XLI XLK XLP XLU XLV XLY VNQ by
           12-month return, a third each, monthly.
  adm      Accelerating Dual Momentum (Engineered Portfolio 2018): score = 1+3+6-month returns of SPY and SCZ
           (international small caps). Hold the higher one if its score is above 0, else TLT. Monthly.
  haa      Hybrid Asset Allocation, balanced (Keller & Keuning 2023): momentum = average of 1, 3, 6, 12-month returns.
           If TIP's momentum is above 0, hold the top 4 of SPY IWM VEA VWO VNQ DBC IEF TLT (25% each), replacing any with
           momentum <= 0 by the cash asset; otherwise 100% cash asset. Cash asset = the better of BIL / IEF. Monthly.
  aaa      Adaptive Asset Allocation (Butler, Philbrick & Gordillo 2012): the top 5 of SPY VGK EWJ EEM VNQ RWX IEF TLT DBC GLD
           by 6-month (126-day) return, weighted for minimum variance (60-day covariance, long only). Monthly.
  ibs      IBS mean reversion (Quantified Strategies' classic rule): IBS = (close-low)/(high-low). Buy QQQ at the close
           when IBS < 0.2; sell at the close when it closes above the previous day's high.
  tom      Turn of the month (McConnell & Xu 2008): hold SPY for the last trading day of the month and the first 3 of
           the next (buy at the close 2 sessions before month-end, sell at the close of the 3rd session).
  paired   Paired switching (Maewal & Bock 2011): at each quarter-end hold whichever of SPY / TLT did better that quarter.
  double7  Connors & Alvarez Double 7s: only while SPY is above its 200-day average, buy at a 7-day closing low;
           sell at a 7-day closing high.
  tltme    Treasury month-end effect (Schwarz et al.; index-extension buying): hold TLT for the last 5 sessions of each
           month (buy at the close 6 sessions before month-end, sell at the last close). T-bills otherwise."""
import numpy as np, pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

KEYS = ["gtaa", "sector", "adm", "haa", "aaa", "ibs", "tom", "paired", "double7", "tltme"]
U = {"gtaa": ["SPY", "EFA", "IEF", "VNQ", "DBC"],
     "sector": ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY", "VNQ"],
     "adm": ["SPY", "SCZ", "TLT"],
     "haa": ["SPY", "IWM", "VEA", "VWO", "VNQ", "DBC", "IEF", "TLT", "TIP", "BIL"],
     "aaa": ["SPY", "VGK", "EWJ", "EEM", "VNQ", "RWX", "IEF", "TLT", "DBC", "GLD"],
     "ibs": ["QQQ", "QQQ_HIGH", "QQQ_LOW"], "tom": ["SPY"], "paired": ["SPY", "TLT"], "double7": ["SPY"], "tltme": ["TLT"]}
HOLD = {k: [t for t in v if not t.endswith(("_HIGH", "_LOW")) and t not in ("TIP", "BIL")] for k, v in U.items()}  # funds actually bought
CAL = {"tom", "tltme"}  # calendar rules: known in advance, trade on the day
MONTHLY = {"gtaa", "sector", "adm", "haa", "aaa"}


def period_ends(idx, freq="M"):
    p = idx.to_period(freq); return idx[:-1][p[:-1] != p[1:]]


def _apply(px, picks):
    """picks: {decision date: {fund: weight}} -> daily weights, each pick held from the session after its date."""
    cols = HOLD_COLS = sorted({t for w in picks.values() for t in w})
    W = pd.DataFrame(np.nan, index=px.index, columns=cols)
    for d, w in picks.items():
        i = px.index.get_loc(d) + 1
        if i < len(px.index): W.iloc[i] = [w.get(c, 0.0) for c in HOLD_COLS]
    first = W.dropna(how="all").index
    return W.loc[first[0]:].ffill().fillna(0.0) if len(first) else W.iloc[0:0].fillna(0.0)


def _mret(M, n): return M / M.shift(n) - 1


def gtaa(px):
    M = px.loc[period_ends(px.index), U["gtaa"]]; on = M > M.rolling(10).mean()
    ok = M.notna().rolling(10).sum().eq(10).all(axis=1)  # all five funds have 10 month-ends of history
    return _apply(px, {d: {t: 0.2 for t in U["gtaa"] if on.at[d, t]} for d in M.index[ok.values]})


def sector(px):
    M = px.loc[period_ends(px.index), U["sector"]]; r12 = _mret(M, 12).dropna()
    return _apply(px, {d: {t: 1 / 3 for t in x.nlargest(3).index} for d, x in r12.iterrows()})


def adm(px):
    M = px.loc[period_ends(px.index), U["adm"]]; s = (_mret(M, 1) + _mret(M, 3) + _mret(M, 6))[["SPY", "SCZ"]].dropna()
    return _apply(px, {d: {x.idxmax(): 1.0} if x.max() > 0 else {"TLT": 1.0} for d, x in s.iterrows()})


def haa(px):
    M = px.loc[period_ends(px.index), U["haa"]]; m = ((_mret(M, 1) + _mret(M, 3) + _mret(M, 6) + _mret(M, 12)) / 4).dropna()
    picks = {}
    for d, x in m.iterrows():
        cash = "IEF" if x.IEF > x.BIL else "BIL"  # BIL = T-bills (left as cash)
        if x.TIP <= 0: w = {cash: 1.0}
        else:
            w = {}
            for t in x[["SPY", "IWM", "VEA", "VWO", "VNQ", "DBC", "IEF", "TLT"]].nlargest(4).index:
                k = t if x[t] > 0 else cash; w[k] = w.get(k, 0.0) + 0.25
        w.pop("BIL", None); picks[d] = w
    return _apply(px, picks)


def minvar(S):
    """Long-only minimum-variance weights (active set: drop the most negative weight until none is negative)."""
    keep = list(range(len(S)))
    while True:
        x = np.linalg.solve(S[np.ix_(keep, keep)] + 1e-10 * np.eye(len(keep)), np.ones(len(keep))); w = x / x.sum()
        if (w >= 0).all(): out = np.zeros(len(S)); out[keep] = w; return out
        keep.pop(int(np.argmin(w)))


def aaa(px):
    P = px[U["aaa"]]; r = P.pct_change(fill_method=None); picks = {}
    for d in period_ends(px.index):
        i = px.index.get_loc(d)
        if i < 126 or P.iloc[i - 126:i + 1].isna().any().any(): continue
        top = (P.iloc[i] / P.iloc[i - 126] - 1).nlargest(5).index
        w = minvar(r[top].iloc[i - 59:i + 1].cov().values); picks[d] = {t: float(v) for t, v in zip(top, w) if v > 1e-6}
    return _apply(px, picks)


def _state(entry, exit_, idx):
    pos, inn = [], False
    for e, x in zip(entry.values, exit_.values):
        if not inn and e: inn = True
        elif inn and x: inn = False
        pos.append(float(inn))
    return pd.Series(pos, idx)


def ibs(px):
    c, h, l = px.QQQ, px.QQQ_HIGH, px.QQQ_LOW; v = ((c - l) / (h - l)).where(h > l, 0.5)
    pos = _state(v < 0.2, c > h.shift(1), px.index)
    return pd.DataFrame({"QQQ": pos.shift(1)}).iloc[1:]


def double7(px):
    c = px.SPY; up = c > c.rolling(200).mean()
    pos = _state(up & (c <= c.rolling(7).min()), c >= c.rolling(7).max(), px.index).iloc[199:]
    return pd.DataFrame({"SPY": pos.shift(1)}).iloc[1:]


def paired(px):
    Q = px.loc[period_ends(px.index, "Q"), ["SPY", "TLT"]]; rq = _mret(Q, 1).dropna()
    return _apply(px, {d: {x.idxmax(): 1.0} for d, x in rq.iterrows()})


def sessions(idx, ahead=30):
    """Real sessions plus estimated future ones (weekdays minus US federal holidays), for calendar rules."""
    fut = pd.bdate_range(idx[-1] + pd.Timedelta(days=1), periods=ahead + 10, freq=pd.offsets.CustomBusinessDay(calendar=USFederalHolidayCalendar()))
    return idx.append(fut[:ahead])


def calendar(idx, k):
    """Weights per session of the extended calendar (so the next session's weight is known today)."""
    S = sessions(idx); p = S.to_period("M"); g = pd.Series(range(len(S)), S).groupby(p)
    first = g.cumcount() + 1; last = g.cumcount(ascending=False) + 1  # 1 = first / last session of the month
    if k == "tom": on = (last == 1) | (first <= 3)
    else: on = last <= 5
    return pd.DataFrame({"SPY" if k == "tom" else "TLT": on.astype(float).values}, index=S)


def weights(k, px):
    if k in CAL: return calendar(px.index, k)
    return {"gtaa": gtaa, "sector": sector, "adm": adm, "haa": haa, "aaa": aaa, "ibs": ibs, "paired": paired, "double7": double7}[k](px)
