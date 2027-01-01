"""Build site/index.html (interactive, self-contained) from equity.csv + data/. Run after backtest.py."""
import json, os
import numpy as np
import pandas as pd
import backtest as bt
from strategy import STRATEGIES

E = pd.read_csv("equity.csv", index_col=0, parse_dates=True).dropna(how="all")
src = open("equity.meta").read().strip() if os.path.exists("equity.meta") else "synthetic"
LEV, BORROW = 1.25, 0.015  # recommended: BAA-aggressive, 4 tranches, 1.25x exposure, borrow at BIL+1.5%
_bd = bt.synthetic() if src == "synthetic" else bt.load(["BIL"])
_bil = bt.total_return(pd.DataFrame({"BIL": _bd["BIL"]["close"]}), None if src == "synthetic" else bt.load_divs())["BIL"]
rf = _bil.pct_change().reindex(E.index).fillna(0)
if "baa_agg_t" in E:
    r = E["baa_agg_t"].pct_change().fillna(0)
    E.insert(0, "baa_lev", (1 + LEV * r - (LEV - 1) * (rf + BORROW / 252)).cumprod() * E["baa_agg_t"].iloc[0])
    ret = lambda c: E[c].pct_change().fillna(0)
    E.insert(0, "prev", (1 + 0.5 * ret("baa_lev") + 0.5 * ret("gtaa6")).cumprod() * E["gtaa6"].iloc[0])  # previous bot
    if "static" in E:  # the bot (bot_signal.SLEEVES x TOTAL_LEV), daily-rebalanced approximation of the sleeves
        mix = (ret("baa_lev") + ret("gtaa6") + ret("static")) / 3
        E.insert(0, "blend", (1 + 1.25 * mix - 0.25 * (rf + BORROW / 252)).cumprod() * E["gtaa6"].iloc[0])
VMAP = [("v5", "blend"), ("v4", "prev"), ("v3", "baa_lev"), ("v2", "gtaa6"), ("v1", "trend"), ("SPY", "SPY")]
E = E[[c for _, c in VMAP if c in E]].rename(columns={c: v for v, c in VMAP}).ffill().bfill()

# Every iteration of the bot (newest first). rules/why are shown on each version's tab.
VERSIONS = [
    {"id": "v5", "name": "v5 · Three sleeves ×1.25 (live)", "short": "v5 (live)",
     "rules": ["1.25 × [⅓ BAA Aggressive ×1.25 + ⅓ GTAA Agg-6 + ⅓ balanced 40% SPY / 40% IEF / 20% GLD].",
               "BAA sleeve split into 4 tranches that refresh 0/5/10/15 trading days after month-end (≈ weekly small trades); GTAA and balanced sleeves update at month-end.",
               "Borrowing (margin) only when risky assets exceed 100%; cash is netted first.",
               "Round-2 test (improve2.py): adding a trend sleeve or risk-weighting the sleeves did not beat this in ≥5 of 6 periods, so it stays."],
     "why": "Added a no-timing balanced sleeve (correlation ≈0.55) to smooth the momentum sleeves: Sharpe 0.87 → 0.91, CAGR 10.1% → 11.0% over 2008–26."},
    {"id": "v4", "name": "v4 · 50/50 BAA ×1.25 + GTAA", "short": "v4",
     "rules": ["50% BAA Aggressive ×1.25 (4 tranches) + 50% GTAA Agg-6."],
     "why": "BAA alone had a weak 2023–26 (≈5%/yr); mixing with GTAA (correlation ≈0.66) raised Sharpe 0.77 → 0.87."},
    {"id": "v3", "name": "v3 · BAA Aggressive ×1.25", "short": "v3",
     "rules": ["Keller (2022) Bold Asset Allocation, aggressive: canary SPY/EFA/EEM/AGG; if all have positive 13612W momentum hold the strongest of QQQ/EEM/EFA/AGG, else the top 3 of TIP/DBC/BIL/IEF/TLT/LQD/AGG (weaker than BIL → BIL).",
               "4 staggered tranches; 1.25× exposure, borrowing at T-bill + 1.5%."],
     "why": "Hit ≈10.5%/yr in both halves of 2008–26, but its last 3–5 years were weak, so it was blended in v4."},
    {"id": "v2", "name": "v2 · GTAA Agg-6", "short": "v2",
     "rules": ["Faber GTAA Aggressive: each month hold the top 6 of 12 ETFs (SPY QQQ IWM VGK EWJ EEM VNQ DBC GLD TLT HYG LQD) by average 1/3/6/12-month return.",
               "A pick below its 10-month average or with negative momentum goes to BIL."],
     "why": "Picked by the deep-research agent: more return than v1 with the same trend filter (9.4%/yr), but below 10%."},
    {"id": "v1", "name": "v1 · Trend 200-day", "short": "v1",
     "rules": ["Hold SPY, EFA, IEF, TLT, GLD, VNQ only while above their 200-day average; inverse-volatility weights, max 35%; rest in SHY."],
     "why": "First version from the quick research pass: very smooth, but only ≈5%/yr."},
]

# Monthly + calendar-year returns per series
mon = {}
for c in E:
    s = E[c]; m = pd.concat([s.iloc[[0]], s.resample("ME").last()]); m = m[~m.index.duplicated()]
    y = pd.concat([s.iloc[[0]], s.resample("YE").last()]); y = y[~y.index.duplicated()]
    r, yr = m.pct_change().iloc[1:], y.pct_change().iloc[1:]
    rows = {}
    for d, v in r.items(): rows.setdefault(d.year, [None] * 12)[d.month - 1] = round(float(v), 5)
    mon[c] = [{"y": k, "m": v, "t": round(float(yr[yr.index.year == k].iloc[0]), 5)} for k, v in sorted(rows.items(), reverse=True)]

# Current signal + recent month-end allocations for the recommended strategy
alloc = hist = None
try:
    import bot_signal as bs
    sig = bs.load_signals(); idx = sig.index
    me = idx[:-1][idx.month[:-1] != idx.month[1:]]
    W = lambda d, m=False: [[k, round(v, 4)] for k, v in bs.targets(sig, d, m).items() if abs(v) > 1e-6]
    alloc = {"date": f"{idx[-1]:%Y-%m-%d}", "w": W(idx[-1])}
    hist = [{"date": f"{d:%Y-%m-%d}", "w": W(d, True)} for d in me[-12:][::-1]]
except Exception as ex:
    print("allocation skipped:", ex)

D = {"src": src, "dates": [f"{d:%Y-%m-%d}" for d in E.index],
     "series": {c: [round(float(v), 2) for v in E[c]] for c in E}, "mon": mon, "alloc": alloc, "hist": hist,
     "cash": "BIL", "lev": LEV, "versions": VERSIONS}
if os.environ.get("EMBED_PAPER") and os.path.exists("site/paper.json"):  # GitHub build: page is encrypted as one file
    D["paper"] = json.load(open("site/paper.json"))
if os.path.exists("crypto_equity.csv"):  # crypto bot: backtest (weekly points) + simulated paper account
    C = pd.read_csv("crypto_equity.csv", index_col=0, parse_dates=True)
    Cw = C.resample("W-SUN").last().dropna()
    def _st(x):
        r = x.pct_change().dropna(); yrs = (x.index[-1] - x.index[0]).days / 365.25
        return {"cagr": round(float((x.iloc[-1] / x.iloc[0]) ** (1 / yrs) - 1), 4), "sh": round(float(r.mean() / r.std() * 365 ** .5), 2),
                "dd": round(float((x / x.cummax() - 1).min()), 4)}
    end = C.index[-1]
    D["crypto"] = {"dates": [f"{d:%Y-%m-%d}" for d in Cw.index], "series": {k: [round(float(v), 2) for v in Cw[k]] for k in C},
                   "stats": [[n] + [_st(C[k].loc[end - pd.DateOffset(years=y) if y else None:]) for k in C]
                             for n, y in [("All (since 2015)", 0), ("5 years", 5), ("3 years", 3), ("1 year", 1)]]}
    if os.path.exists("crypto_paper.json"): D["crypto"]["paper"] = json.load(open("crypto_paper.json"))
if os.path.exists("orb_backtest.csv"):  # MNQ opening-range bot: backtest ($ per 1 contract) + simulated paper account
    T = pd.read_csv("orb_backtest.csv", parse_dates=["day"])
    cum = T.pnl.fillna(0).cumsum()
    yr = T.assign(y=T.day.dt.year).groupby("y")
    D["orb"] = {"dates": [f"{d:%Y-%m-%d}" for d in T.day], "cum": [round(float(v), 2) for v in cum],
                "years": [{"y": int(y), "trades": int(g.pnl.notna().sum()), "risk": int((g.skip == "risk").sum()),
                           "news": int((g.skip == "news").sum()), "win": round(float((g.pnl > 0).sum() / max(g.pnl.notna().sum(), 1)), 3),
                           "pnl": round(float(g.pnl.sum()), 0)} for y, g in yr]}
    if os.path.exists("orb_paper.json"): D["orb"]["paper"] = json.load(open("orb_paper.json"))
if os.path.exists("futbot_equity.csv"):  # 40-market futures bot: backtest (weekly points) + simulated paper account
    F = pd.read_csv("futbot_equity.csv", index_col=0, parse_dates=True)
    TB = F.pop("tbill").pct_change() if "tbill" in F else None  # Sharpe = return over T-bills (collateral earns them)
    F = F[["fut_v2", "ES_hold"]]
    Fw = F.resample("W-FRI").last().dropna()
    def _fs(x):
        r = x.pct_change().dropna(); yrs = (x.index[-1] - x.index[0]).days / 365.25
        return {"cagr": round(float((x.iloc[-1] / x.iloc[0]) ** (1 / yrs) - 1), 4), "sh": round(float((r - (0 if TB is None else TB.reindex(r.index).fillna(0))).mean() / r.std() * 252 ** .5), 2),
                "dd": round(float((x / x.cummax() - 1).min()), 4)}
    fend = F.index[-1]
    D["fut"] = {"dates": [f"{d:%Y-%m-%d}" for d in Fw.index], "series": {k: [round(float(v), 2) for v in Fw[k]] for k in F},
                "stats": [[n] + [_fs(F[k].loc[fend - pd.DateOffset(years=y) if y else None:]) for k in F]
                          for n, y in [(f"All (since {F.index[0].year})", 0), ("10 years", 10), ("5 years", 5), ("3 years", 3), ("1 year", 1)]]}
    if os.path.exists("futbot_paper.json"): D["fut"]["paper"] = json.load(open("futbot_paper.json"))
try:  # Compare all bots: weekly growth of $100k over the common period (ORB: 1 MNQ contract on a $10,000 account)
    wk = lambda x: x.resample("W-FRI").last()
    cs_ = {"cmp_etf": wk(E["v5"])}
    if os.path.exists("crypto_equity.csv"): cs_["cmp_crypto"] = wk(pd.read_csv("crypto_equity.csv", index_col=0, parse_dates=True)["crypto_bot"])
    if os.path.exists("orb_backtest.csv"):
        _o = pd.read_csv("orb_backtest.csv", parse_dates=["day"]); cs_["cmp_orb"] = wk((10_000 + _o.pnl.fillna(0).cumsum()).set_axis(_o.day))
    _f = pd.read_csv("futbot_equity.csv", index_col=0, parse_dates=True) if os.path.exists("futbot_equity.csv") else None
    if _f is not None: cs_["cmp_fut"] = wk(_f["fut_v2"])
    cs_["SPY"] = wk(E["SPY"])
    X = pd.DataFrame(cs_).ffill().dropna()
    X = X.loc[X.index <= min(v.dropna().index[-1] for v in cs_.values())]
    R = X.pct_change().dropna()
    bots = [c for c in X if c.startswith("cmp_")]
    R.insert(len(bots), "cmp_all", R[bots].mean(axis=1))  # equal split across the bots, rebalanced weekly
    G = (1 + R).cumprod() * 100_000; G.loc[X.index[0]] = 100_000.0; G = G.sort_index()
    tb = wk(_f["tbill"]).pct_change().reindex(R.index).fillna(0) if _f is not None and "tbill" in _f else R.iloc[:, 0] * 0
    def _cs(r):
        g = (1 + r).prod(); yrs = len(r) / 52.18; ex = r - tb.reindex(r.index).fillna(0); eq = (1 + r).cumprod()
        return {"cagr": round(float(g ** (1 / yrs) - 1), 4), "sh": round(float(ex.mean() / r.std() * 52.18 ** .5), 2),
                "dd": round(float((eq / eq.cummax() - 1).min()), 4), "vol": round(float(r.std() * 52.18 ** .5), 4)}
    end = R.index[-1]
    D["cmp"] = {"dates": [f"{d:%Y-%m-%d}" for d in G.index], "series": {k: [round(float(v), 2) for v in G[k]] for k in G},
                "windows": [{"name": n, "s": {k: _cs(R[k].loc[end - pd.DateOffset(years=y) if y else None:]) for k in R}}
                            for n, y in [(f"Since {R.index[0].year}", 0), ("5 years", 5), ("3 years", 3), ("1 year", 1)]],
                "corr": {"keys": bots, "m": [[round(float(R[a].corr(R[b])), 2) for b in bots] for a in bots]}}
except Exception as ex:
    print("compare skipped:", ex)
COMBO_START, COMBO_CASH, COMBO_COST = "2026-12-14", 100_000.0, 0.0005
try:  # Combined bot: $100k simulated, 25% in each bot's paper account, rebalanced to equal weights every Friday
    sl = {}
    if D.get("paper") and D["paper"].get("hist"): sl["etf"] = D["paper"]["hist"]
    for k in ("crypto", "orb", "fut"):
        pp = (D.get(k) or {}).get("paper")
        if pp and pp["hist"]["dates"]: sl[k] = pp["hist"]
    S0 = pd.Timestamp(COMBO_START); eqs = {}
    for k, h in sl.items():
        x = pd.Series(h["equity"], index=pd.to_datetime(h["dates"])); eqs[k] = x[~x.index.duplicated(keep="last")].sort_index()
    idx = sorted({d for x in eqs.values() for d in x.index if d > S0})
    names = ["etf", "crypto", "orb", "fut"]
    V = {k: COMBO_CASH / len(names) for k in names}; out_d, out_e = [f"{S0:%Y-%m-%d}"], [COMBO_CASH]
    for i, d in enumerate(idx):
        for k in names:
            if k not in eqs: continue
            x = eqs[k]; prev = x[x.index < d]
            if len(prev) and d in x.index and prev.iloc[-1] > 0: V[k] *= x[d] / prev.iloc[-1]
        tot = sum(V.values())
        if d.day_of_week == 4 and d.date() < pd.Timestamp.now().date():  # Friday: back to 25% each
            moved = sum(abs(v - tot / len(V)) for v in V.values()) / 2
            tot -= moved * COMBO_COST; V = {k: tot / len(V) for k in V}
        out_d.append(f"{d:%Y-%m-%d}"); out_e.append(round(tot, 2))
    spy = None
    if "etf" in sl and D["paper"].get("spy"):
        sp = pd.Series(D["paper"]["spy"], index=pd.to_datetime(D["paper"]["hist"]["dates"]))
        base = sp.asof(S0) if (sp.index <= S0).any() else sp.iloc[0]
        spy = [round(float(COMBO_CASH * sp.asof(pd.Timestamp(d)) / base), 2) if (sp.index <= pd.Timestamp(d)).any() else COMBO_CASH for d in out_d]
    D["combo"] = {"start": COMBO_START, "dates": out_d, "equity": out_e, "spy": spy, "have": list(eqs),
                  "sleeves": {k: round(v, 2) for k, v in V.items()}}
except Exception as ex:
    print("combined bot skipped:", ex)
try:  # Prop-firm strategies: ten published short-term strategies (propbot/backtest.py)
    if os.path.exists("prop_stats.json"):
        PS = json.load(open("prop_stats.json")); PE = pd.read_csv("prop_equity.csv", index_col=0, parse_dates=True)
        def _wk(cols, start):
            Y = PE.loc[start:, cols].dropna(); X = Y.resample("W-FRI").last(); X.iloc[-1] = Y.iloc[-1]
            X = X / X.bfill().iloc[0] * 100_000
            return {"dates": [f"{d:%Y-%m-%d}" for d in X.index], "series": {k: [None if pd.isna(v) else round(float(v), 2) for v in X[k]] for k in X}}
        kinds = {k: v["kind"] for k, v in PS["s"].items()}
        D["prop"] = {**PS, "intra": _wk([k for k in kinds if kinds[k] == "intraday"], "2016-01-01"),
                     "swing": _wk([k for k in kinds if kinds[k] == "swing"], "1994-01-01"), "zero": {"intraday": 0.28, "swing": 0.49}}
except Exception as ex:
    print("prop strategies skipped:", ex)
if os.path.exists("library_paper.json"): D["libp"] = json.load(open("library_paper.json"))  # simulated accounts for the library strategies
if os.path.exists("improved/site.json"):  # improved bots: test results + the two simulated accounts
    D["imp"] = json.load(open("improved/site.json"))
    if os.path.exists("improved/fast_detail.json"): D["imp"]["detail"] = json.load(open("improved/fast_detail.json"))
    if os.path.exists("improved/fut_detail.json"): D["imp"]["fdetail"] = json.load(open("improved/fut_detail.json"))
    for k, f in (("pfast", "fast_improved_paper.json"), ("pfut", "futbot_improved_paper.json")):
        if os.path.exists(f): D["imp"][k] = json.load(open(f))
if os.path.exists("fast_stats.json"): D["fast"] = json.load(open("fast_stats.json"))  # fast (4-6 h) strategies: backtest
if os.path.exists("fast_paper.json"): D["fastp"] = json.load(open("fast_paper.json"))  # and their simulated accounts
for k in ("sip", "zdte", "pivot", "ctrend", "carry", "small"):  # stocks-in-play opening-range bot, 0DTE options bot: backtest + simulated account
    if os.path.exists(f"{k}_stats.json"): D[k] = {**json.load(open(f"{k}_stats.json")), "paper": json.load(open(f"{k}_paper.json")) if os.path.exists(f"{k}_paper.json") else None}
if "ctrend" in D and "weekly" in D["ctrend"] and "v5" in E:  # crypto trend mixed with the ETF bot: weekly, rebalanced monthly
    try:
        _w = D["ctrend"].pop("weekly"); _c = pd.Series(_w["bot"], pd.to_datetime(_w["dates"]))
        _r = pd.concat([E["v5"].resample("W-FRI").last(), _c], axis=1, keys=["etf", "ct"]).dropna().pct_change().dropna()
        def _mix(k):
            out = []
            for _, g in _r.groupby(_r.index.to_period("M")):
                a_ = (1 + g).cumprod(); v_ = (1 - k) * a_.etf + k * a_.ct; out.append(v_ / np.r_[1, v_.values[:-1]] - 1)
            rr = pd.concat(out); eq = (1 + rr).cumprod(); y = (eq.index[-1] - eq.index[0]).days / 365.25; yr = eq.groupby(eq.index.year).last(); yr = yr / yr.shift(1).fillna(1) - 1
            if k == .3: D["ctrend"]["mixser"] = {"dates": [f"{d:%Y-%m-%d}" for d in eq.index], "v": [round(float(x) * 1e5, 1) for x in eq]}
            return {"k": k, "cagr": round(float(eq.iloc[-1] ** (1 / y) - 1), 4), "sh": round(float(rr.mean() / rr.std() * 52 ** .5), 2), "dd": round(float((eq / eq.cummax() - 1).min()), 4), "worst": round(float(yr.min()), 4), "end": round(float(eq.iloc[-1] * 1e5))}
        D["ctrend"]["mix"] = {"from": f"{_r.index[0]:%Y-%m-%d}", "to": f"{_r.index[-1]:%Y-%m-%d}", "corr": round(float(_r.corr().iloc[0, 1]), 2), "rows": [_mix(k) for k in (0, .1, .2, .3, .5, 1)]}
    except Exception as ex: print("crypto trend mix skipped:", ex)
if os.path.exists("moon_stats.json"):  # $150 moonshot: crypto trend with leverage (fattail/moon.py) + its simulated account
    D["moon"] = {**json.load(open("moon_stats.json")), "paper": json.load(open("moon_paper.json")) if os.path.exists("moon_paper.json") else None}
MIX_START, MIX_W, MIX_COST = "2026-12-27", {"etf": 0.7, "ctrend": 0.3}, 0.0005
try:  # Mixed paper account: $100k simulated, 70% in the ETF bot's Alpaca paper account, 30% in the crypto trend paper account,
    # each sleeve following its account's daily returns, set back to 70/30 at the first update of every month (0.05% cost on what moves)
    src = {"etf": (D.get("paper") or {}).get("hist"), "ctrend": ((D.get("ctrend") or {}).get("paper") or {}).get("hist")}
    S0 = pd.Timestamp(MIX_START); eqs = {}
    for k, h in src.items():
        if h and h["dates"]: x = pd.Series(h["equity"], index=pd.to_datetime(h["dates"])); eqs[k] = x[~x.index.duplicated(keep="last")].sort_index()
    idx = sorted({d for x in eqs.values() for d in x.index if d > S0}); V = {k: 1e5 * w for k, w in MIX_W.items()}
    out_d, out_e, last_m = [f"{S0:%Y-%m-%d}"], [1e5], S0.month
    for d in idx:
        for k, x in eqs.items():
            prev = x[x.index < d]
            if len(prev) and d in x.index and prev.iloc[-1] > 0 and prev.index[-1] >= S0 - pd.Timedelta(days=7): V[k] *= x[d] / prev.iloc[-1]
        tot = sum(V.values())
        if d.month != last_m and d.date() < pd.Timestamp.now().date():
            tot -= sum(abs(V[k] - tot * w) for k, w in MIX_W.items()) / 2 * MIX_COST; V = {k: tot * w for k, w in MIX_W.items()}; last_m = d.month
        if f"{d:%Y-%m-%d}" == out_d[-1]: out_e[-1] = round(tot, 2)
        else: out_d.append(f"{d:%Y-%m-%d}"); out_e.append(round(tot, 2))
    D["mixp"] = {"start": MIX_START, "dates": out_d, "equity": out_e, "have": list(eqs), "sleeves": {k: round(v, 2) for k, v in V.items()},
                 "updated": max([x for x in [(D.get("paper") or {}).get("updated"), ((D.get("ctrend") or {}).get("paper") or {}).get("updated")] if x] or [None])}
except Exception as ex:
    print("mixed paper account skipped:", ex)
if "cmp" in D and "ctrend" in D:  # Best bot: the five bots with an edge, weighted by risk (bestbot.py)
    try:
        import bestbot
        _tbf = pd.read_csv("futbot_equity.csv", index_col=0, parse_dates=True)["tbill"] if os.path.exists("futbot_equity.csv") else None
        D["best"] = bestbot.build(D, _tbf)
    except Exception as ex: print("best bot skipped:", ex)
if "carry" in D and "weekly" in D["carry"]:  # crypto carry: how it moves with the other bots (weekly returns)
    try:
        _w = D["carry"].pop("weekly"); _cr = pd.Series(_w["bot"], pd.to_datetime(_w["dates"])).pct_change()
        _o = {}
        if "best" in D: _o["Best bot"] = pd.Series(D["best"]["series"]["best"], pd.to_datetime(D["best"]["dates"])).pct_change()
        if "ctrend" in D: _o["Crypto trend"] = pd.Series(D["ctrend"]["series"]["bot"], pd.to_datetime(D["ctrend"]["dates"])).resample("W-FRI").last().pct_change()
        _o["Holding Bitcoin"] = pd.Series(D["carry"]["series"]["btc"], pd.to_datetime(D["carry"]["dates"])).resample("W-FRI").last().pct_change()
        if "v5" in E: _o["Holding SPY"] = E["SPY"].resample("W-FRI").last().pct_change()
        D["carry"]["corr"] = [[k, round(float(pd.concat([_cr, v], axis=1, sort=True).dropna().corr().iloc[0, 1]), 2)] for k, v in _o.items()]
    except Exception as ex: print("carry correlations skipped:", ex)
if all(k in D for k in ("sip", "zdte", "pivot")):  # "New bots compared": the three bots of Dec 2026 side by side
    try:
        def _ser(k, s): x = D[k]; return pd.Series(x["series"][s], pd.to_datetime(x["dates"]))
        Pv = D["pivot"]; pc = _ser("pivot", "main"); pf = _ser("pivot", "free")
        def _acct(c, a):  # 2-MNQ profit as a $100,000 account that stops trading once it is empty
            v = 1e5 + c - c[c.index <= a].iloc[-1]; e = v[v.index >= a]; hit = e[e <= 0]
            return v.where(v.index < hit.index[0], 0.0) if len(hit) else v, (f"{hit.index[0]:%Y-%m-%d}" if len(hit) else None)
        a0 = max(pd.Timestamp(D[k]["start"]) for k in ("sip", "zdte", "pivot")); a1 = min(pd.Timestamp(D[k]["asof"]) for k in ("sip", "zdte")); grid = pd.date_range(a0, a1, freq="W-FRI").union([a0, a1])
        def _on(s): s = s.sort_index(); return s.reindex(s.index.union(grid)).ffill().reindex(grid)
        com = {"sip": _on(_ser("sip", "net")), "zdte": _on(_ser("zdte", "both")), "spy": _on(_ser("zdte", "spy")), **({"ctrend": _on(_ser("ctrend", "bot"))} if "ctrend" in D else {}),
               **({"mix": _on(pd.Series(D["ctrend"]["mixser"]["v"], pd.to_datetime(D["ctrend"]["mixser"]["dates"])))} if "mixser" in D.get("ctrend", {}) else {})}
        com = {k: v / v.iloc[0] * 1e5 for k, v in com.items()}; com["pivot"], pe = _acct(pc, a0); com["pivot"] = _on(com["pivot"])
        def _cs(v):
            y = (v.index[-1] - v.index[0]).days / 365.25; z = float(v.iloc[-1])
            return {"cagr": round((z / 1e5) ** (1 / y) - 1, 4) if z > 0 else -1.0, "dd": round(float((v / v.cummax() - 1).min()), 4), "end": round(z)}
        fa, fe = _acct(pc, pc.index[0]); ff, _ = _acct(pf, pf.index[0])
        row = lambda st: {"cagr": st["cagr"], "dd": st["dd"], "end": st["end"]}
        kp = lambda k, i: D[k]["kpi"][i][1]
        D["newcmp"] = {"from": f"{a0:%Y-%m-%d}", "to": f"{a1:%Y-%m-%d}", "dates": [f"{d:%Y-%m-%d}" for d in grid], "series": {k: [round(float(x), 1) for x in v] for k, v in com.items()},
                       "common": {k: _cs(v) for k, v in com.items()}, "pivot_empty": pe,
                       "full": [{"k": "sip", "from": D["sip"]["start"], "to": D["sip"]["asof"], "trades": kp("sip", 0), "win": kp("sip", 1), "real": row(D["sip"]["rows"][0][1]["all"]), "free": row(D["sip"]["rows"][2][1]["all"]), "freelab": "perfect fills (no slippage)"},
                                {"k": "zdte", "from": D["zdte"]["start"], "to": D["zdte"]["asof"], "trades": kp("zdte", 0), "win": kp("zdte", 1), "real": row(D["zdte"]["rows"][0][1]["all"]), "free": row(D["zdte"]["rows"][4][1]["all"]), "freelab": "no costs"},
                                {"k": "pivot", "from": Pv["start"], "to": Pv["asof"], "trades": f"{Pv['kpi']['n']:,}", "win": f"{Pv['kpi']['win'] * 100:.0f}%", "real": {**_cs(fa), "empty": fe}, "free": {**_cs(ff), "empty": _acct(pf, pf.index[0])[1]}, "freelab": "no costs",
                                 "usd": [Pv["rows"][0][7], Pv["rows"][4][7]]}] + ([{"k": "ctrend", "from": D["ctrend"]["start"], "to": D["ctrend"]["asof"], "trades": f"{D['ctrend']['kpi']['n']:,}", "win": f"{D['ctrend']['kpi']['win'] * 100:.0f}%", "real": row(D["ctrend"]["rows"][0][1]["all"]), "free": row(D["ctrend"]["free"]), "freelab": "no fees"}] if "ctrend" in D and "free" in D["ctrend"] else []) + ([{"k": "mix", "from": D["ctrend"]["mix"]["from"], "to": D["ctrend"]["mix"]["to"], "trades": "—", "win": "—", "real": row(next(r for r in D["ctrend"]["mix"]["rows"] if r["k"] == .3)), "free": None}] if "mix" in D.get("ctrend", {}) else [])}
    except Exception as ex: print("new-bots comparison skipped:", ex)
if os.path.exists("prop_paper.json"): D["propp"] = json.load(open("prop_paper.json"))  # simulated prop-challenge accounts
LIB_ADDED = {"gem": "2026-12-14", "rsi2": "2026-12-14", "hfea": "2026-12-14",
             **{k: "2026-12-29" for k in ("gtaa", "sector", "adm", "haa", "aaa", "ibs", "tom", "paired", "double7", "tltme")}}  # others: added 2026-12-15 (forward record starts there)
try:  # Strategy library: 16 published strategies, each on its own page (library/backtest.py)
    Lq = pd.read_csv("library_equity.csv", index_col=0, parse_dates=True); tbr = Lq["tbill"].pct_change().fillna(0)
    LN = json.load(open("library_now.json")) if os.path.exists("library_now.json") else {"now": {}, "tpy": {}}
    def _st(x):
        r = x.pct_change().dropna(); ex = r - tbr.reindex(r.index).fillna(0); eq = (1 + r).cumprod()
        return {"cagr": round(float((1 + r).prod() ** (252 / len(r)) - 1), 4), "sh": round(float(ex.mean() / r.std() * 252 ** .5), 2) if r.std() else 0.0,
                "dd": round(float((eq / eq.cummax() - 1).min()), 4), "vol": round(float(r.std() * 252 ** .5), 4)}
    lib = {}
    for k in [c for c in Lq if c not in ("SPY", "tbill")]:
        x = Lq[k].dropna(); J = pd.DataFrame({"s": x, "SPY": Lq["SPY"].reindex(x.index)}).ffill().dropna(); end = J.index[-1]
        wins = [{"name": f"Since {J.index[0]:%Y}", "s": {c: _st(J[c]) for c in J}}] + \
               [{"name": f"{y} year" + "s" * (y > 1), "s": {c: _st(J[c].loc[end - pd.DateOffset(years=y):]) for c in J}}
                for y in (10, 5, 3, 1) if J.index[0] <= end - pd.DateOffset(years=y)]
        Wk = J.resample("W-FRI").last(); Wk.iloc[-1] = J.iloc[-1]; Wk = Wk / Wk.iloc[0] * 100_000
        dd = (J["s"] / J["s"].cummax() - 1).resample("W-FRI").min()
        a0 = pd.Timestamp(LIB_ADDED.get(k, "2026-12-15")); pre = x[x.index < a0]; post = x[x.index >= a0]
        lib[k] = {"dates": [f"{d:%Y-%m-%d}" for d in Wk.index], "s": [round(float(v), 2) for v in Wk["s"]], "spy": [round(float(v), 2) for v in Wk["SPY"]],
                  "dd": [round(float(v), 4) for v in dd.reindex(Wk.index).fillna(0)], "windows": wins, "now": LN["now"].get(k), "tpy": LN["tpy"].get(k),
                  "added": f"{a0:%Y-%m-%d}", "fwd": round(float(post.iloc[-1] / pre.iloc[-1] - 1), 4) if len(pre) and len(post) else None,
                  "asof": f"{x.index[-1]:%Y-%m-%d}"}
    D["lib"] = lib
    TEN = [k for k in ("gtaa", "sector", "adm", "haa", "aaa", "ibs", "tom", "paired", "double7", "tltme") if k in Lq]
    if TEN:  # the ten added 2026-12-29, side by side over the same years
        c0 = max(Lq[k].first_valid_index() for k in TEN); end = Lq.index[-1]; out = []
        for nm, a0 in ((f"Since {c0:%b %Y}", c0), ("Since 2017", pd.Timestamp("2017-01-01")), ("5 years", end - pd.DateOffset(years=5)), ("1 year", end - pd.DateOffset(years=1))):
            out.append({"name": nm, "s": {k: _st(Lq[k].loc[a0:]) for k in TEN + ["SPY"]}})
        D["lib10"] = {"keys": TEN, "windows": out}
except Exception as ex:
    print("strategy library skipped:", ex)
FWD_DAYS, FWD_REBAL = 91, 12  # recommended minimum forward test: 3 months, about 12 rebalance days
try:  # ETF bot forward-test tracker: is the paper account doing what the backtest says it should?
    P = D.get("paper") or (json.load(open("site/paper.json")) if os.path.exists("site/paper.json") else None)
    if P and P.get("hist") and P["hist"]["dates"]:
        import bot_signal as bs
        start = pd.Timestamp(P["hist"]["dates"][0]); today = pd.Timestamp.now(tz="America/New_York").tz_localize(None).normalize()
        spy_idx = pd.read_parquet("data/SPY.parquet").index; spy_idx = pd.DatetimeIndex(pd.to_datetime(spy_idx).date)
        days = spy_idx[spy_idx >= start]  # completed trading sessions since the start
        me = bs.month_end_positions(spy_idx); pos = {d: i for i, d in enumerate(spy_idx)}
        due = [d for d in days if any(pos[d] - j in bs.OFFSETS for j in me)]
        runs = pd.read_csv("etf_runs.csv", dtype=str).fillna("") if os.path.exists("etf_runs.csv") else pd.DataFrame(columns=["session", "status", "rebalance_day"])
        okr = runs[runs.status.str.startswith("ok")]
        ran = set(pd.to_datetime(okr.session)); bad = runs[~runs.status.str.startswith("ok")]
        missed = [d for d in days if d not in ran and pd.Timestamp(d) not in set(pd.to_datetime(bad.session))]
        reb_done = sum(1 for d in due if d in ran) + int(any((okr.rebalance_day == "1") & (pd.to_datetime(okr.session) == start)) and start not in due)
        # Fill prices vs. the backtest's assumption (that day's open): + = paid more than the backtest
        fl = []
        for x in P.get("fills", []):
            fp = f"data/{x['symbol']}.parquet"
            if not os.path.exists(fp) or not x.get("price"): continue
            o = pd.read_parquet(fp)["open"]; o.index = pd.to_datetime(o.index).date; ref = o.get(pd.Timestamp(x["date"]).date())
            if ref is None or not ref: continue
            sgn = 1 if x["side"] == "buy" else -1
            fl.append((sgn * (x["price"] / ref - 1), x["qty"] * x["price"]))
        slip = sum(a * w for a, w in fl) / sum(w for _, w in fl) if fl else None
        # Paper account vs. the v5 backtest over the same dates (backtest = daily-rebalanced v5, fills at next open)
        pe = pd.Series(P["hist"]["equity"], index=pd.to_datetime(P["hist"]["dates"]))
        bt5 = E["v5"]; common = pe.index[(pe.index >= bt5.index[0]) & (pe.index <= bt5.index[-1])]
        bts = bt5.reindex(common, method="ffill") if len(common) else None
        gap = corr = None; nret = max(len(common) - 1, 0)
        if bts is not None and len(common) >= 2:
            pr, br = pe[common].iloc[-1] / pe[common].iloc[0] - 1, bts.iloc[-1] / bts.iloc[0] - 1; gap = float(pr - br)
            if nret >= 10: corr = float(pe[common].pct_change().corr(bts.pct_change()))
        # Holdings vs. the bot's current target
        T = {k: v for k, v in (P.get("targets") or {}).items() if not k.startswith("BORROW")}
        W = {x["symbol"]: x["weight"] for x in P.get("positions", [])}
        drift = max((abs(W.get(k, 0) - T.get(k, 0)) for k in set(T) | set(W)), default=None) if T else None
        # Next rebalance day (approximate: weekdays, ignores holidays) and whether one has run since the last fill
        fut = spy_idx.append(pd.bdate_range(spy_idx[-1] + pd.Timedelta(days=1), periods=45))
        fme = bs.month_end_positions(fut); nxt = next((fut[i] for i in range(len(spy_idx), len(fut)) if any(i - j in bs.OFFSETS for j in fme)), None)
        last_fill = max((pd.Timestamp(x["date"]) for x in P.get("fills", [])), default=start)
        settled = any((okr.rebalance_day == "1") & (pd.to_datetime(okr.session) > last_fill))
        def lvl(v, good, warn):  # pass / warn / fail on an absolute value
            return "pass" if abs(v) <= good else "warn" if abs(v) <= warn else "fail"
        el = (today - start).days
        C = [{"k": "time", "name": "Time on paper", "state": "pass" if el >= FWD_DAYS else "pending",
              "val": f"{el} of {FWD_DAYS} days", "p": min(el / FWD_DAYS, 1),
              "note": "Three months covers three full monthly cycles. Six months (182 days) is better."},
             {"k": "rebal", "name": "Rebalance days completed", "state": "pass" if reb_done >= FWD_REBAL else "pending",
              "val": f"{reb_done} of {FWD_REBAL}", "p": min(reb_done / FWD_REBAL, 1),
              "note": "Rebalances happen at month-end and 5, 10 and 15 trading days later, about 4 a month."},
             {"k": "runs", "name": "Missed or failed daily runs",
              "state": "pass" if not (len(missed) + len(bad)) else "warn" if len(missed) + len(bad) <= 2 else "fail",
              "val": f"{len(missed)} missed, {len(bad)} failed of {len(days)} days",
              "note": ("Missed: " + ", ".join(f"{d:%b %d}" for d in missed[-5:]) + ". ") * bool(missed) +
                      ("Failed: " + ", ".join(f"{pd.Timestamp(d):%b %d}" for d in bad.session.tail(5)) + ". ") * len(bad) +
                      "The bot should run after every close; on most days it just checks and does nothing."},
             {"k": "fills", "name": "Fill prices vs. backtest",
              "state": "pending" if len(fl) < 10 else lvl(slip * 1e4, 20, 50),
              "val": "no fills yet" if slip is None else f"{slip * 1e4:+.1f} bp on {len(fl)} fills",
              "note": "The backtest assumes each trade fills at that day's opening price. + means the paper fills cost more. Under 20 bp is fine."},
             {"k": "orders", "name": "Rejected or expired orders", "state": "pass" if not P.get("unfilled") else "fail" if len(P["unfilled"]) > 2 else "warn",
              "val": str(len(P.get("unfilled", []))), "note": "Any here means an order never traded, so the account drifts from the plan."},
             {"k": "track", "name": "Paper return vs. backtest", "state": "pending" if gap is None or nret < 20 else lvl(gap * 100, 2, 5),
              "val": "—" if gap is None else f"{gap * 100:+.2f} pts" + (f" · daily correlation {corr:.2f}" if corr is not None else ""),
              "note": "Same dates, same strategy. Within 2 pts is normal (small fills, rounding, the 2% no-trade band). A big gap means something is off."},
             {"k": "hold", "name": "Holdings vs. target",
              "state": "pending" if drift is None else (lambda x: x if settled or x == "pass" else "warn")(lvl(drift * 100, 5, 10)),
              "val": "—" if drift is None else f"largest difference {drift * 100:.1f} pts",
              "note": "The bot skips changes under 2% of the account, so small differences are expected. Between rebalance days the "
                      "target can move away from what was bought; the next rebalance" + (f" (about {nxt:%b %d})" if nxt is not None else "") +
                      " should close the gap. It only counts as a problem if a gap is still there after a rebalance."}]
        st = [c["state"] for c in C]
        verdict = ("fail", "Something needs a look before going live") if "fail" in st else \
                  ("pass", "Ready to go live with a small amount") if all(x in ("pass", "warn") for x in st) else \
                  ("pending", f"Keep paper trading: about {max(FWD_DAYS - el, 0)} more days")
        D["fwd"] = {"start": f"{start:%Y-%m-%d}", "ready": f"{start + pd.Timedelta(days=FWD_DAYS):%Y-%m-%d}",
                    "verdict": verdict, "checks": C, "next": f"{nxt:%Y-%m-%d}" if nxt is not None else None,
                    "cmp": {"dates": [f"{d:%Y-%m-%d}" for d in common], "paper": [round(float(v), 2) for v in pe[common]],
                            "bt": [round(float(v / bts.iloc[0] * pe[common].iloc[0]), 2) for v in bts]} if bts is not None and len(common) else None,
                    "runs": runs.tail(10).iloc[::-1].to_dict("records")}
except Exception as ex:
    print("forward-test tracker skipped:", ex)
tpl = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard_template.html"), encoding="utf-8").read()
os.makedirs("site", exist_ok=True)
open("site/index.html", "w", encoding="utf-8").write(tpl.replace("__DATA__", json.dumps(D, separators=(",", ":"))))
print("wrote site/index.html")
