"""Round 3: try to improve the best strategy of every section. WRITTEN AND COMMITTED BEFORE THE FIRST RUN.
Rule: per project, pick the candidate with the best Sharpe (after costs, over T-bills) on the DEVELOPMENT years only.
It must beat the original there, then it gets ONE look at the HOLDOUT years. Accept only if its holdout Sharpe also beats
the original's. No retries, no parameter changes afterwards. Candidate settings are published/round defaults, not searched.
Originals = best risk-adjusted strategy of the section. python improved/test.py <folder with hourly coin files>

library  Permanent Portfolio (highest Sharpe)        dev 2005-2016   holdout 2017-
  L1 risk parity SPY/TLT/GLD sized to 8% volatility (max 1.5x)   L2 original weights, each asset only above its 10-month average
  L3 L1 + L2's filter                                            L4 L3 on six assets (adds EFA, IEF, DBC)
prop     RSI(2)                                       dev 2001-2014   holdout 2015-
  P1 same rule on SPY QQQ DIA IWM, a quarter each   P2 RSI(2), Double 7s, Cumulative RSI on SPY, a third each
  P3 all three rules on all four ETFs               P4 P3 sized by 15% / 20-day volatility (0.5x-1.5x)
fast     EMA crossover, hourly, 8 coins               dev 2018.7-2022 holdout 2023-
  F1 average of four speeds (20/50 40/100 80/200 160/400)   F2 F1 + only while BTC is above its 200-day average
  F3 F1 with hysteresis: in at 3 of 4 votes, out at 1 of 4  F4 F3 + F2's filter + volatility sizing (50%/yr per coin)
crypto   daily BTC/ETH trend                          dev 2015-2020   holdout 2021-
  C1 Donchian ensemble (5-360 days, mid-channel trailing stop; after Zarattini, Pagani & Barbon 2025)   C2 half C1, half original
futures  trend + risk parity                          dev 2000-2014   holdout 2015-
  U1 trend half also uses Carver's breakout rule (20-320 days)   U2 10%-of-risk no-trade buffer   U3 both
orb      MNQ opening range                            dev 2016-2021   holdout 2022-
  O1 stop limit of 1% of the price instead of a fixed 100 points (the index has grown about fivefold)   O2 O1 and no profit target
etf      v5                                           dev 2008-2016   holdout 2017-
  E1 scale down when 60-day volatility is above 12%   E2 scale both ways to 12% (0.5x-1.5x)
combined four bots, equal weights, weekly             dev 2016-2020   holdout 2021-
  M1 weights by 1 / trailing 26-week volatility"""
import importlib.util, json, os, sys
import numpy as np, pandas as pd, yfinance as yf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def mod(name, path):
    sys.path.insert(0, os.path.dirname(os.path.join(ROOT, path)))
    for m in ("strategy", "strategies", "fetch"): sys.modules.pop(m, None)
    s = importlib.util.spec_from_file_location(name, os.path.join(ROOT, path)); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


def yh(t, full=False):
    d = yf.Ticker(t).history(period="max", auto_adjust=True); d.index = d.index.tz_localize(None).normalize()
    d = d[["Open", "High", "Low", "Close"]].dropna().loc[:"2026-12-14"]; return d if full else d.Close


SPREAD = 0.0065
irx = yh("^IRX") / 100
def bills(idx, per=252): return (irx.reindex(irx.index.union(idx)).ffill().reindex(idx) / per).fillna(0)


# ---------- library ----------
def library():
    A = ["SPY", "TLT", "GLD", "EFA", "IEF", "DBC"]; px = pd.DataFrame({a: yh(a) for a in A}); px = px[px.SPY.notna()]; r = px.pct_change(fill_method=None); rf = bills(px.index)
    me = px.index[:-1][px.index.month[:-1] != px.index.month[1:]]; up = px > px.rolling(200).mean(); v = r.rolling(60).std() * 252 ** .5

    def book(weight, when=me):  # drifting weights between rebalances, 5 bp per dollar traded, rest in T-bills / borrowed
        w, eq, out = pd.Series(0.0, A), 1.0, []; R = r.fillna(0); tgt = None; first = px.GLD.first_valid_index()
        for d in px.index:
            if d < first: out.append(0.0); continue
            cash = 1 - w.sum(); g = float((w * R.loc[d]).sum() + cash * rf[d] + min(cash, 0) * SPREAD / 252); w = w * (1 + R.loc[d]) / (1 + g)
            if d in when or w.abs().sum() == 0:
                n = weight(d)
                if n is not None: g -= float((n - w).abs().sum()) * .0005; w = n
            out.append(g)
        return pd.Series(out, px.index) - rf

    def fixed(d): return pd.Series({"SPY": .25, "TLT": .25, "GLD": .25}).reindex(A).fillna(0)
    def filt(d): return fixed(d) * up.loc[d]

    def rp(names, trend):
        def f(d):
            iv = (1 / v.loc[d, names]).dropna()
            if len(iv) < 2: return None
            w = iv / iv.sum(); cov = r.loc[:d, iv.index].tail(60).cov() * 252; s = min(1.5, .08 / float(np.sqrt(w @ cov @ w))); w = w * s
            if trend: w = w * up.loc[d, w.index]
            return w.reindex(A).fillna(0)
        return f
    yr = px.index[1:][px.index.year[1:] != px.index.year[:-1]]
    return {"original": book(fixed, yr), "L1": book(rp(A[:3], False)), "L2": book(filt), "L3": book(rp(A[:3], True)), "L4": book(rp(A, True))}, "2005-03-01", "2017-01-01", 252


# ---------- prop ----------
def prop():
    S = mod("ps", "propbot/strategies.py"); H = {t: yh(t, True) for t in ("SPY", "QQQ", "DIA", "IWM")}; pos = {t: {k: v[2] for k, v in S.swing_all(d).items()} for t, d in H.items()}; idx = H["SPY"].index

    def one(parts):  # parts: list of (ticker, position series, share)
        tot = 0
        for t, p, sh in parts:
            c = H[t].Close; tot = tot + (p.shift(1).fillna(0) * (c.pct_change().fillna(0) - S.FIN / 252) - p.diff().abs().fillna(0) * S.SC).reindex(idx).fillna(0) * sh
        return tot
    K3 = ("rsi2", "d7", "crsi"); size = lambda t: (.15 / (H[t].Close.pct_change().rolling(20).std() * 252 ** .5)).clip(.5, 1.5)

    def sized(t, p):  # size fixed at entry
        s = size(t).where((p > 0) & (p.shift(1).fillna(0) == 0)).ffill(); return (p * s).fillna(0)
    return {"original": one([("SPY", pos["SPY"]["rsi2"], 1)]), "P1": one([(t, pos[t]["rsi2"], .25) for t in H]), "P2": one([("SPY", pos["SPY"][k], 1 / 3) for k in K3]),
            "P3": one([(t, pos[t][k], 1 / 12) for t in H for k in K3]), "P4": one([(t, sized(t, pos[t][k]), 1 / 12) for t in H for k in K3])}, "2001-03-01", "2015-01-01", 252


# ---------- fast ----------
def fast(folder):
    S = mod("fs", "fastbot/strategies.py"); C = pd.DataFrame({c: pd.read_parquet(f"{folder}/{c}.parquet").Close for c in S.COINS}).loc[:"2026-12-14"]; C = C.resample("h").last().ffill(); R = C.pct_change(fill_method=None)
    e = lambda n: C.ewm(span=n, adjust=False).mean(); vote = lambda a, b: (e(a) > e(b)).where(C.notna()).astype(float)
    v4 = sum(vote(a, b) for a, b in ((20, 50), (40, 100), (80, 200), (160, 400))) / 4; bull = C.BTC > C.BTC.rolling(4800, min_periods=2400).mean()
    hy = v4.copy() * np.nan; hy[v4 >= .75] = 1.0; hy[v4 <= .25] = 0.0; hy = hy.ffill().fillna(0); vol = R.ewm(span=720, min_periods=240).std() * 8760 ** .5

    def net(w):
        w = w.fillna(0); return ((w.shift(1) * R).sum(axis=1) - w.diff().abs().sum(axis=1).fillna(0) * S.COST).resample("D").sum()
    on = hy.mul(bull.astype(float), axis=0); sz = (.5 / vol).clip(upper=1.5).where((on > 0) & (on.shift(1).fillna(0) == 0)); sz = sz.ffill()
    return {"original": net(vote(20, 50) / 8), "F1": net(v4 / 8), "F2": net(v4.mul(bull.astype(float), axis=0) / 8), "F3": net(hy / 8), "F4": net(on * sz / 8)}, "2018-07-01", "2023-01-01", 365


# ---------- crypto ----------
def crypto():
    S = mod("cs", "cryptobot/strategy.py"); px = pd.DataFrame({c: yh(t) for c, t in S.COINS.items()}); r = px.pct_change(fill_method=None); rf = bills(px.index, 365); v = r.ewm(span=30, min_periods=30).std() * 365 ** .5

    def donch(c):
        tot = 0; x = c.values
        for n in (5, 10, 20, 30, 60, 90, 150, 250, 360):
            hi, lo = c.rolling(n).max().values, c.rolling(n).min().values; p, stop, o = 0, 0.0, np.zeros(len(x))
            for i in range(len(x)):
                if np.isnan(hi[i]): continue
                mid = (hi[i] + lo[i]) / 2
                if p: stop = max(stop, mid); p = int(x[i] > stop)
                elif x[i] >= hi[i]: p, stop = 1, mid
                o[i] = p
            tot = tot + o / 9
        return pd.Series(tot, c.index)
    D = pd.DataFrame({c: donch(px[c].dropna()) for c in px}).reindex(px.index); base = S.target_weights(px); dn = (D * S.COIN_VOL / v).clip(upper=S.CAP).fillna(0)
    f = lambda w: S.simulate(S.hold(w), px, rf) - rf
    return {"original": f(base), "C1": f(dn), "C2": f((base + dn) / 2)}, "2015-04-06", "2021-01-01", 365


# ---------- futures ----------
def futures():
    S = mod("fu", "futbot/strategy.py"); os.chdir(ROOT); px = S.load(); r, _ = S.returns(px); rf = bills(r.index); ew = S.forecast

    def brk(r_):
        p = (1 + r_.fillna(0)).cumprod().where(r_.notna().cumsum() > 0); f = 0
        for n, k in ((20, .67), (40, .70), (80, .73), (160, .74), (320, .74)):
            hi, lo = p.rolling(n).max(), p.rolling(n).min(); f = f + (40 * (p - (hi + lo) / 2) / (hi - lo)).ewm(span=n // 4, min_periods=n // 4).mean() * k / 5
        return f.clip(-20, 20)

    def book(fc, buf):
        S.forecast = fc; w, _, _ = S.target_weights(r); h = S.weekly_hold(w)
        if buf:
            V = S.vol(r).shift(1).reindex(h.index).values; H = h.values; cur = H[0].copy(); o = np.zeros_like(H)
            for i in range(len(H)):  # trade to the edge of a band worth 10% of an average position's risk
                b = np.where(np.isnan(V[i]), 0, .10 * .02 / V[i]); t = np.clip(cur, H[i] - b, H[i] + b); cur = np.where(H[i] == 0, 0, t); o[i] = cur
            h = pd.DataFrame(o, h.index, h.columns)
        S.forecast = ew; return S.simulate(h, r, rf) - rf.reindex(r.index).fillna(0)
    both = lambda x: ((ew(x) + brk(x)) / 2).clip(-20, 20)
    return {"original": book(ew, False), "U1": book(both, False), "U2": book(ew, True), "U3": book(both, True)}, "2000-03-01", "2015-01-01", 252


# ---------- opening range ----------
def orb():
    S = mod("os_", "orbbot/strategy.py"); os.chdir(ROOT); b, ratio, rel, fomc = S.load(); days = pd.DatetimeIndex(sorted(b.day.unique()))
    f = lambda **k: (lambda t: t.groupby("day").pnl.sum().reindex(days, fill_value=0.0) / 10_000)(S.run(b, ratio, rel, fomc, **k))
    return {"original": f(), "O1": f(max_risk_pct=.01), "O2": f(max_risk_pct=.01, target=None)}, "2016-01-04", "2022-01-01", 252


# ---------- ETF v5 and the combined bot ----------
def v5():
    E = pd.read_csv(os.path.join(ROOT, "equity.csv"), index_col=0, parse_dates=True); R = E.pct_change(fill_method=None).fillna(0); rf = bills(E.index); b = rf + .015 / 252
    baa = 1.25 * R.baa_agg_t - .25 * b; return 1.25 * (baa + R.gtaa6 + R.static) / 3 - .25 * b, rf


def etf():
    x, rf = v5(); v = x.rolling(60).std() * 252 ** .5
    def f(s):
        s = s.fillna(1.0); s = s.where(pd.Series(s.index.to_period("W"), s.index) != pd.Series(s.index.to_period("W"), s.index).shift(-1)).ffill().shift(1).fillna(1.0)  # weekly
        return s * (x - rf) - (s - 1).clip(lower=0) * .015 / 252 - s.diff().abs().fillna(0) * 1.25 * .0004
    return {"original": x - rf, "E1": f((.12 / v).clip(upper=1)), "E2": f((.12 / v).clip(.5, 1.5))}, "2008-09-01", "2017-01-01", 252


def combined():
    wk = lambda e: e.resample("W-FRI").last(); x, _ = v5(); g = lambda f, c: pd.read_csv(os.path.join(ROOT, f), index_col=0, parse_dates=True)[c]
    o = pd.read_csv(os.path.join(ROOT, "orb_backtest.csv"), parse_dates=["day"]); P = pd.DataFrame({"etf": wk((1 + x).cumprod()), "crypto": wk(g("crypto_equity.csv", "crypto_bot")), "orb": wk((10_000 + o.pnl.fillna(0).cumsum()).set_axis(o.day)), "fut": wk(g("futbot_equity.csv", "fut_v2"))})
    R = P.loc[:"2026-12-11"].pct_change(fill_method=None).loc["2015-04-10":]; rf = bills(R.index, 52.18); iv = 1 / R.rolling(26, min_periods=13).std(); w = iv.div(iv.sum(axis=1), axis=0).shift(1)
    R = R.loc["2016-01-15":]; w = w.reindex(R.index).fillna(0); w = w.div(w.sum(axis=1).replace(0, 1), axis=0)
    return {"original": R.mean(axis=1) - rf, "M1": (w * R).sum(axis=1) - w.diff().abs().sum(axis=1).fillna(0) * .0005 - rf}, "2016-07-01", "2021-01-01", 52.18


def st(x, per):
    e = (1 + x).cumprod(); return {"sh": x.mean() / x.std() * per ** .5, "ex": e.iloc[-1] ** (per / len(x)) - 1, "vol": x.std() * per ** .5, "dd": (e / e.cummax() - 1).min()}


if __name__ == "__main__":
    folder = sys.argv[1]; out = {}; keep = {}
    for name, f in {"library": library, "prop": prop, "fast": lambda: fast(folder), "crypto": crypto, "futures": futures, "orb": orb, "etf": etf, "combined": combined}.items():
        C, d0, h0, per = f(); dev = {k: st(x.loc[d0:pd.Timestamp(h0) - pd.Timedelta(days=1)], per) for k, x in C.items()}; best = max((k for k in C if k != "original"), key=lambda k: dev[k]["sh"])
        print(f"\n{name}: development {d0}..{h0}"); [print(f"   {k:9} Sharpe {s['sh']:5.2f}  excess {s['ex']:6.1%}  vol {s['vol']:5.1%}  worst {s['dd']:5.0%}") for k, s in dev.items()]
        out[name] = {"dev": dev, "best": best, "holdout_from": h0}; keep[name] = {k: C[k] for k in ("original", best)}
        if dev[best]["sh"] <= dev["original"]["sh"]: print("   -> REJECTED on development data, holdout not opened"); out[name]["ok"] = False; continue
        H = {k: st(C[k].loc[h0:], per) for k in ("original", best)}; ok = H[best]["sh"] > H["original"]["sh"]; out[name].update(hold=H, ok=bool(ok))
        x = pd.concat([C["original"].loc[h0:], C[best].loc[h0:]], axis=1).dropna().values; rng = np.random.default_rng(0); n, bl = len(x), 20; win = 0
        for _ in range(1000):  # block bootstrap: how often is the improvement ahead?
            i = (rng.integers(0, n, n // bl + 1)[:, None] + np.arange(bl)).ravel()[:n] % n; y = x[i]; m = y.mean(0) / y.std(0); win += m[1] > m[0]
        out[name]["p_better"] = win / 1000
        print(f"   holdout from {h0}:"); [print(f"   {k:9} Sharpe {s['sh']:5.2f}  excess {s['ex']:6.1%}  vol {s['vol']:5.1%}  worst {s['dd']:5.0%}") for k, s in H.items()]; print(f"   -> {best} {'ACCEPTED' if ok else 'REJECTED'} (ahead in {win / 10:.0f}% of resamples)")
    json.dump(out, open(os.path.join(ROOT, "improved", "results.json"), "w"), indent=1, default=float); pd.to_pickle(keep, os.path.join(folder, "improved_series.pkl"))
