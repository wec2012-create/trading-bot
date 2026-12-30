"""Best bot (Dec 2026): the five bots with a real edge after costs, run side by side and weighted by risk.
ETF bot, crypto bot, Nasdaq opening-range, futures bot and crypto trend. Each gets a share inversely proportional to how much it
swings (weekly volatility over the whole backtest), so each adds about the same risk; nothing is fitted to returns. Back to those
shares every month (0.1% cost on what moves). Leverage was tested and lowered return per unit of risk once borrowing costs counted.
The paper account follows the five bots' own paper accounts day by day. Called by dashboard.py: D["best"] = build(D, tbill).
Dec 30 update: the opening-range bot's $10,000 account sits in cash between its intraday trades; here that cash earns T-bill
interest, as it would in a real futures account (a realism fix, not judged by score). Three changes were then tested under a rule
set before running (Sharpe up on both 2016-22 and 2023 on, worst drop at most 1 point deeper) and none passed: see TESTS."""
import numpy as np
import pandas as pd

KEYS = {"cmp_etf": ("etf", "ETF bot (v5)"), "cmp_crypto": ("crypto", "Crypto bot"), "cmp_orb": ("orb", "Nasdaq opening-range"),
        "cmp_fut": ("fut", "Futures bot"), "ctrend": ("ctrend", "Crypto trend")}
START, COST, SPREAD = "2026-12-29", 0.001, 0.015


def _st(x):
    e = (1 + x).cumprod(); y = len(x) / 52.18
    return {"cagr": round(float(e.iloc[-1] ** (1 / y) - 1), 4), "sh": round(float(x.mean() / x.std() * 52 ** .5), 2), "dd": round(float((e / e.cummax() - 1).min()), 4), "end": round(float(e.iloc[-1] * 1e5))}


def _win(x): return {"all": _st(x), "train": _st(x[:"2022"]), "test": _st(x["2023":]), "y1": _st(x[x.index > x.index[-1] - pd.DateOffset(years=1)])}


def _mix(r, w, tb, L=1.0, rolling=False):
    """weekly returns r (columns = bots), target shares w (sum 1), leverage L; monthly rebalance; borrowing at T-bill + 1.5%."""
    vol = r.rolling(52, min_periods=26).std().shift(1); out, cur = [], None
    for t, d in enumerate(r.index):
        if cur is None or d.month != r.index[t - 1].month:
            tw = w
            if rolling and vol.loc[d].notna().all(): tw = (1 / vol.loc[d]) / (1 / vol.loc[d]).sum()
            new = tw * L; tc = COST * (new - (cur if cur is not None else 0)).abs().sum(); cur = new
        else: tc = 0.0
        g = float((cur * r.loc[d]).sum()); lev = float(cur.sum())
        out.append(g - max(0, lev - 1) * (tb.loc[d] + SPREAD / 52) + max(0, 1 - lev) * tb.loc[d] - tc)
        cur = cur * (1 + r.loc[d]) / (1 + g)  # shares drift with the bots until the next rebalance
    return pd.Series(out, r.index)


def _band(r, w, band):
    """Back to target only when a share is more than `band` (relative) away from it."""
    out, cur = [], None
    for d in r.index:
        if cur is None or ((cur / w - 1).abs() > band).any(): tc = COST * (w - (cur if cur is not None else 0)).abs().sum(); cur = w.copy()
        else: tc = 0.0
        g = float((cur * r.loc[d]).sum()); out.append(g - tc); cur = cur * (1 + r.loc[d]) / (1 + g)
    return pd.Series(out, r.index)


def build(D, tbill):
    c = D["cmp"]; S = pd.DataFrame(c["series"], index=pd.to_datetime(c["dates"]))
    S["ctrend"] = pd.Series(D["ctrend"]["series"]["bot"], pd.to_datetime(D["ctrend"]["dates"])).resample("W-FRI").last()
    fi = (D.get("imp") or {}).get("fut")
    if fi: S["fut_imp"] = pd.Series(fi["i"], pd.to_datetime(fi["dates"])).reindex(S.index)
    R = S.pct_change(); R = R[R[list(KEYS)].notna().all(axis=1)]
    tb = (tbill.resample("W-FRI").last().pct_change() if tbill is not None else R.iloc[:, 0] * 0).reindex(R.index).fillna(0)
    R0 = R.copy(); R["cmp_orb"] = R["cmp_orb"] + tb  # its idle $10,000 earns T-bill interest
    v = R[list(KEYS)].std(); w = (1 / v) / (1 / v).sum()
    best = _mix(R[list(KEYS)], w, tb); roll = _mix(R[list(KEYS)], w, tb, rolling=True)
    mix = _mix(R[["cmp_etf", "ctrend"]], pd.Series({"cmp_etf": .7, "ctrend": .3}), tb)
    lev = {L: _mix(R[list(KEYS)], w, tb, L) for L in (1.5, 2.0)}
    rows = [["The best bot: all five, weighted by risk", _win(best)], ["Same, shares re-estimated each month from the past year", _win(roll)]] + \
           [[f"Best bot with {L:g}× leverage (borrowing at T-bill + 1.5%)", _win(x)] for L, x in lev.items()] + \
           [["Combined bot: four main bots, 25% each", _win(R["cmp_all"])], ["70% ETF bot, 30% crypto trend", _win(mix)]] + \
           [[KEYS[k][1] + " alone", _win(R[k])] for k in KEYS] + [["Holding SPY", _win(R["SPY"])]]
    g = lambda x: [round(float(z) * 1e5, 1) for z in (1 + x).cumprod()]
    out = {"from": f"{R.index[0]:%Y-%m-%d}", "to": f"{R.index[-1]:%Y-%m-%d}", "weights": [[KEYS[k][1], round(float(w[k]), 3), round(float(v[k] * 52 ** .5), 3)] for k in KEYS],
           "rows": rows, "corr": {"keys": [KEYS[k][1] for k in KEYS], "m": [[round(float(R[a].corr(R[b])), 2) for b in KEYS] for a in KEYS]},
           "dates": [f"{d:%Y-%m-%d}" for d in R.index], "series": {"best": g(best), "mix": g(mix), "combo": g(R["cmp_all"]), "spy": g(R["SPY"])}}
    v0 = R0[list(KEYS)].std(); old = _mix(R0[list(KEYS)], (1 / v0) / (1 / v0).sum(), tb); tests = [["Before this update", _win(old)], ["With interest on the opening-range bot's cash (kept)", _win(best)]]
    if "fut_imp" in R and R["fut_imp"].notna().all():
        K2 = [k if k != "cmp_fut" else "fut_imp" for k in KEYS]; v2 = R[K2].std(); tests.append(["…and the improved futures bot instead", _win(_mix(R[K2], (1 / v2) / (1 / v2).sum(), tb))])
    tests.append(["…and equal shares (20% each)", _win(_mix(R[list(KEYS)], pd.Series(0.2, list(KEYS)), tb))])
    tests.append(["…and rebalancing only when a share drifts 25% from target", _win(_band(R[list(KEYS)], w, 0.25))])
    out["tests"] = tests
    out["paper"] = paper(D, {KEYS[k][0]: float(w[k]) for k in KEYS}, tbill)
    return out


def paper(D, W, tbill=None):
    """$100k simulated: each share follows its bot's paper account day by day, back to the target shares at each month's first update."""
    src = {"etf": (D.get("paper") or {}).get("hist")}
    for k in ("crypto", "orb", "fut", "ctrend"): src[k] = ((D.get(k) or {}).get("paper") or {}).get("hist")
    S0 = pd.Timestamp(START); eqs = {}
    for k, h in src.items():
        if h and h["dates"]: x = pd.Series(h["equity"], index=pd.to_datetime(h["dates"])); eqs[k] = x[~x.index.duplicated(keep="last")].sort_index()
    idx = sorted({d for x in eqs.values() for d in x.index if d > S0}); V = {k: 1e5 * w for k, w in W.items()}
    def tg(a, b):  # T-bill growth from day a to day b; past the data's last day, at its latest daily rate
        if tbill is None or len(tbill) < 7: return 1.0
        z = tbill.index[-1]; rate = float((tbill.iloc[-1] / tbill.iloc[-6]) ** (1 / max(1, (z - tbill.index[-6]).days)) - 1)
        g = float(tbill.asof(min(b, z)) / tbill.asof(min(a, z))) if a < z else 1.0
        return g * (1 + rate) ** max(0, (b - max(a, z)).days)
    out_d, out_e, last_m = [f"{S0:%Y-%m-%d}"], [1e5], S0.month
    for d in idx:
        for k, x in eqs.items():
            prev = x[x.index < d]
            if len(prev) and d in x.index and prev.iloc[-1] > 0 and prev.index[-1] >= S0 - pd.Timedelta(days=7):
                V[k] *= x[d] / prev.iloc[-1]
                if k == "orb": V[k] *= tg(prev.index[-1], d)  # its idle cash earns T-bills
        tot = sum(V.values())
        if d.month != last_m and d.date() < pd.Timestamp.now().date():
            tot -= sum(abs(V[k] - tot * w) for k, w in W.items()) / 2 * COST; V = {k: tot * w for k, w in W.items()}; last_m = d.month
        if f"{d:%Y-%m-%d}" == out_d[-1]: out_e[-1] = round(tot, 2)
        else: out_d.append(f"{d:%Y-%m-%d}"); out_e.append(round(tot, 2))
    ups = [x for x in [(D.get("paper") or {}).get("updated")] + [((D.get(k) or {}).get("paper") or {}).get("updated") for k in ("crypto", "orb", "fut", "ctrend")] if x]
    return {"start": START, "dates": out_d, "equity": out_e, "parts": {k: round(v, 2) for k, v in V.items()}, "have": list(eqs), "updated": max(ups) if ups else None}
