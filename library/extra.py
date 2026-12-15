"""Three library strategies added later; the rules are shared by library/backtest.py and library/paper.py (no tuning).
  vaa     Vigilant Asset Allocation G4 (Keller & Keuning 2017, T=1 B=1): month-end momentum score 12*r1 + 4*r3 + 2*r6 + r12.
          If SPY, EFA, EEM and AGG are all positive hold the best one, otherwise the best of LQD / IEF / SHY.
  sig9    Jason Kelly's 9Sig: start 60% TQQQ / 40% AGG. Each quarter the TQQQ balance should be 1.09x last quarter's:
          sell the surplus, or buy the shortfall with at most 90% of the bonds. "30 Down": after a quarterly close 30%+ below
          the 2-year high, skip the next two sells, then reset to 60/40. Spike reset to 60/40 after a +100% quarter.
  volman  Volatility-managed stocks (Moreira & Muir 2017): stock weight each month = c / last month's variance, at most 1.5x.
          c makes the managed and plain versions equally volatile, using only data known at the time (S&P 500 since 1927)."""
import numpy as np, pandas as pd

RISKY, SAFE, CAP = ["SPY", "EFA", "EEM", "AGG"], ["LQD", "IEF", "SHY"], 1.5


def month_ends(idx, quarter=False):
    """Completed month (or quarter) ends: the last session before the period changes."""
    p = idx.to_period("Q" if quarter else "M"); return idx[:-1][p[:-1] != p[1:]]


def vaa(px):
    """Weights per session; a month-end pick applies from the next session."""
    M = px.loc[month_ends(px.index), RISKY + SAFE]
    s = 12 * (M / M.shift(1) - 1) + 4 * (M / M.shift(3) - 1) + 2 * (M / M.shift(6) - 1) + (M / M.shift(12) - 1)
    w = pd.DataFrame(0.0, index=px.index, columns=RISKY + SAFE)
    for d, x in s.dropna().iterrows():
        pick = x[RISKY].idxmax() if (x[RISKY] > 0).all() else x[SAFE].idxmax(); i = px.index.get_loc(d) + 1
        w.iloc[i:] = 0.0; w.iloc[i:, w.columns.get_loc(pick)] = 1.0
    return w


def volman(gspc, idx):
    """Stock weight per session of idx; a month-end weight applies from the next session."""
    r = gspc.pct_change(fill_method=None).dropna(); p = r.index.to_period("M")
    rv = r.groupby(p).apply(lambda x: ((x - x.mean()) ** 2).sum()); f = (1 + r).groupby(p).prod() - 1
    done = pd.Series(r.index, r.index).groupby(p).last().iloc[:-1]  # the current month is not complete
    man = f / rv.shift(1); c = f.expanding(120).std() / man.expanding(120).std()
    w = (c / rv).clip(upper=CAP).loc[done.index]; w.index = pd.DatetimeIndex(done.values)
    s = w.reindex(w.index.union(idx)).ffill().shift(1)  # shift: from the session after the month-end
    return s.reindex(idx)


def sig9(st, stock, bond, q):
    """One quarterly 9Sig decision. st = {"base": last quarter's TQQQ balance, "skip": None or sells still to skip};
    q = quarterly TQQQ closes up to now. Returns (new TQQQ share of the account, reason) and updates st["skip"]."""
    tot, line = stock + bond, st["base"] * 1.09
    if st["skip"] is None and q.iloc[-1] <= 0.7 * q.iloc[-9:].max(): st["skip"] = 2
    if stock < line: new, why = stock + min(line - stock, 0.9 * bond), "below the 9% line"
    elif st["skip"] is None: new, why = line, "above the 9% line"
    elif st["skip"] > 0: st["skip"] -= 1; new, why = stock, "sell skipped (30 Down rule)"
    else: st["skip"] = None; new, why = 0.6 * tot, "30 Down over: reset to 60/40"
    if st["skip"] is None and len(q) > 1 and q.iloc[-1] >= 2 * q.iloc[-2] and new > 0.6 * tot: new, why = 0.6 * tot, "spike reset to 60/40"
    return new / tot, why


def tqqq_sim(px, rf, spread):
    """TQQQ daily returns; before the fund existed (Feb 2010) 3x QQQ minus borrowing and the 0.86% fee."""
    r = px.pct_change(fill_method=None); sim = 3 * r.QQQ - 2 * (rf + spread / 252) - 0.0086 / 252
    return r.TQQQ.where(r.TQQQ.notna(), sim), sim


def sig9_backtest(px, rf, spread, cost):
    rs, _ = tqqq_sim(px, rf, spread); rs = rs.loc[px.QQQ.first_valid_index():].iloc[1:]
    rb = px.AGG.pct_change(fill_method=None).reindex(rs.index); rb = rb.where(rb.notna(), rf.reindex(rs.index))  # T-bills before AGG (2003)
    lvl = (1 + rs).cumprod(); qe = month_ends(rs.index, True); st, out, share, n = None, [], [], 0
    for d in rs.index[rs.index >= qe[0]]:
        if st:
            b0 = S + B; S *= 1 + rs[d]; B *= 1 + rb[d]; ret = (S + B) / b0 - 1
        else: S, B, st, ret = 0.6, 0.4, {"base": 0.6, "skip": None}, 0.0
        if d in qe and d > qe[0]:
            tot = S + B; w, _ = sig9(st, S, B, lvl.loc[qe[qe <= d]]); moved = abs(w * tot - S)
            n += moved > 1e-9; fee = moved * cost * 2; tot -= fee; ret = (1 + ret) * (1 - fee / (tot + fee)) - 1; S, B = w * tot, (1 - w) * tot; st["base"] = S
        out.append(ret); share.append(S / (S + B))
    i = rs.index[rs.index >= qe[0]]
    return pd.Series(out, i).iloc[1:], pd.Series(share, i), n / (len(i) / 252), st
