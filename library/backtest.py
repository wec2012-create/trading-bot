"""Strategy library: 16 published strategies, each implemented as its source describes (no tuning), on free data.
The first three (gem, rsi2, hfea) come from popular/backtest.py; the ten below are new and unrelated to them.
  lrr        Leverage for the Long Run (Gayed & Bilello 2016): 2x S&P 500 above its 200-day average, else T-bills
  permanent  Harry Browne's Permanent Portfolio: 25% stocks / long Treasuries / gold / T-bills, rebalanced yearly
  allweather All Weather (Dalio, via Tony Robbins 2014): 30% stocks, 40% long bonds, 15% mid bonds, 7.5% gold, 7.5% commodities, yearly
  halloween  Sell in May (Bouman & Jacobsen 2002): stocks November-April, T-bills May-October
  shortvol   Short volatility (SVXY) only while VIX < VIX3M (futures curve in contango), else T-bills
  putwrite   Cboe S&P 500 PutWrite index: sell 1-month at-the-money puts against T-bills
  pairs      Pairs trading KO/PEP (Gatev, Goetzmann & Rouwenhorst 2006 style): open at a 2-sigma gap, close when it closes
  yieldcurve Stocks unless the 10-year/3-month Treasury curve is inverted (Estrella & Mishkin), then T-bills
  smallvalue Fama-French small-cap value portfolio (Ken French data library)
  overnight  The overnight effect: buy SPY at the close, sell at the next open, every day
Three more (vaa, sig9, volman) were added in December 2026; their rules are in library/extra.py.
Ten more (gtaa, sector, adm, haa, aaa, ibs, tom, paired, double7, tltme) were added on 2026-12-29: library/more10.py.
-> library_equity.csv (daily growth of $100,000 per strategy, plus SPY and T-bills) and library_now.json. python library/backtest.py"""
import importlib.util, io, json, os, zipfile
import numpy as np, pandas as pd, requests, yfinance as yf

_sp = importlib.util.spec_from_file_location("popbt", os.path.join(os.path.dirname(__file__), "..", "popular", "backtest.py"))
pop = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(pop)
_sx = importlib.util.spec_from_file_location("libextra", os.path.join(os.path.dirname(os.path.abspath(__file__)), "extra.py"))
X = importlib.util.module_from_spec(_sx); _sx.loader.exec_module(X)
_sm = importlib.util.spec_from_file_location("libmore10", os.path.join(os.path.dirname(os.path.abspath(__file__)), "more10.py"))
M10 = importlib.util.module_from_spec(_sm); _sm.loader.exec_module(M10)
COST = 0.0005  # 5 bp per unit of the account traded


def get(t, cols="Close"):
    d = yf.Ticker(t).history(period="max", auto_adjust=True)
    d.index = d.index.tz_localize(None).normalize()
    return d[cols].dropna(how="all") if isinstance(cols, list) else d[cols].dropna()


def fixed_mix(px, w, rf, start):
    """Fixed weights rebalanced at the first trading day of each year. 'CASH' = T-bills."""
    r = px.pct_change(fill_method=None); r["CASH"] = rf; r = r.loc[start:].fillna(0)
    V = dict(w); out = []; yr = None
    for d, row in r.iterrows():
        if yr is not None and d.year != yr:  # yearly rebalance at the first close of the year
            tot = sum(V.values()); moved = sum(abs(V[k] / tot - w[k]) for k in w) / 2
            tot *= 1 - moved * COST; V = {k: tot * w[k] for k in w}
        yr = d.year; before = sum(V.values()); V = {k: V[k] * (1 + row[k]) for k in V}; out.append(sum(V.values()) / before - 1)
    return pd.Series(out, r.index), {k: round(V[k] / sum(V.values()), 4) for k in V}


def switch(ret_in, ret_out, on, cost=COST):
    """Hold ret_in when yesterday's signal `on` is true, else ret_out; pay `cost` per switch."""
    h = on.shift(1).fillna(False).astype(float)
    return h * ret_in + (1 - h) * ret_out - h.diff().abs().fillna(0) * cost, h


def fama_french_small_value():
    z = zipfile.ZipFile(io.BytesIO(requests.get("https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/6_Portfolios_2x3_daily_CSV.zip", timeout=60).content))
    txt = z.read(z.namelist()[0]).decode("latin-1").splitlines()
    i = next(j for j, l in enumerate(txt) if l.strip().startswith(",SMALL LoBM") or "SMALL LoBM" in l)  # first table = value-weighted
    rows = []
    for l in txt[i + 1:]:
        p = [x.strip() for x in l.split(",")]
        if len(p) < 7 or not p[0].isdigit(): break
        rows.append((pd.Timestamp(p[0]), float(p[3]) / 100))  # SMALL HiBM
    return pd.Series(dict(rows))


if __name__ == "__main__":
    now = pd.Timestamp.now(tz="America/New_York")
    cut = now.normalize().tz_localize(None) - pd.Timedelta(days=0 if now.hour >= 16 else 1)  # completed sessions only
    T = ["SPY", "EFA", "AGG", "TLT", "IEF", "GLD", "DBC", "VTI", "UPRO", "TMF", "SVXY", "KO", "PEP", "EEM", "LQD", "SHY", "QQQ", "TQQQ"]
    T += sorted({t for k in M10.KEYS for t in M10.U[k] if not t.endswith(("_HIGH", "_LOW"))} - set(T))
    px = pd.DataFrame({t: get(t) for t in T}).sort_index().loc[:cut]
    spy_o = get("SPY", ["Open", "Close"]).loc[:cut]
    irx = get("^IRX"); tnx = get("^TNX"); vix = get("^VIX"); vix3m = get("^VIX3M"); putw = get("^PUT")
    idx = px.index[px.SPY.notna()]; px = px.loc[idx]
    rf = (irx.reindex(idx).ffill() / 100 / 252).fillna(0)
    r = px.pct_change(fill_method=None)
    R, NOW, TR = {}, {}, {}

    # --- the three popular ones (unchanged rules) ---
    R["gem"], wg = pop.gem(px, rf); R["rsi2"], hr = pop.rsi2(px, rf); R["hfea"], wh, _, _ = pop.hfea(px, rf)
    NOW["gem"] = "Holding " + ", ".join(wg.iloc[-1][wg.iloc[-1] > 0].index); NOW["rsi2"] = "Holding SPY" if hr.iloc[-1] else "In T-bills, waiting for a dip"
    NOW["hfea"] = f"UPRO {wh.iloc[-1].UPRO:.0%} / TMF {wh.iloc[-1].TMF:.0%}"
    TR["gem"] = (wg.diff().abs().sum(axis=1) > 0).sum() / (len(wg) / 252); TR["rsi2"] = (hr.diff().abs() > 0).sum() / 2 / (len(hr) / 252); TR["hfea"] = 4

    # --- ten new ones ---
    spy = px.SPY; up = spy > spy.rolling(200).mean()
    lev2 = 2 * r.SPY - rf - 0.0091 / 252  # 2x daily, borrowing at T-bills, 0.91%/yr fund fee (SSO)
    R["lrr"], h = switch(lev2, rf, up); R["lrr"] = R["lrr"].loc[spy.index[200]:]
    NOW["lrr"] = "Holding 2x S&P 500" if up.iloc[-1] else "In T-bills (S&P 500 below its 200-day average)"; TR["lrr"] = h.diff().abs().sum() / (len(h) / 252)

    R["permanent"], wp = fixed_mix(px[["SPY", "TLT", "GLD"]], {"SPY": .25, "TLT": .25, "GLD": .25, "CASH": .25}, rf, px.GLD.first_valid_index())
    NOW["permanent"] = " / ".join(f"{k.replace('CASH', 'T-bills')} {v:.0%}" for k, v in wp.items()); TR["permanent"] = 1
    R["allweather"], wa = fixed_mix(px[["VTI", "TLT", "IEF", "GLD", "DBC"]], {"VTI": .30, "TLT": .40, "IEF": .15, "GLD": .075, "DBC": .075}, rf, px.DBC.first_valid_index())
    NOW["allweather"] = " / ".join(f"{k} {v:.0%}" for k, v in wa.items()); TR["allweather"] = 1

    winter = pd.Series(idx.month.isin([11, 12, 1, 2, 3, 4]), idx)
    R["halloween"], h = switch(r.SPY.fillna(0), rf, winter.shift(-1).fillna(winter.iloc[-1]).astype(bool))  # switch at the month-end close
    NOW["halloween"] = "Holding SPY (November-April)" if winter.iloc[-1] else "In T-bills (May-October)"; TR["halloween"] = 2

    vv = pd.DataFrame({"v": vix, "v3": vix3m}).reindex(idx).ffill(); contango = (vv.v < vv.v3)
    sv = r.SVXY; R["shortvol"], h = switch(sv.fillna(0), rf, contango, cost=0.001)
    R["shortvol"] = R["shortvol"].loc[sv.first_valid_index():].iloc[1:]
    NOW["shortvol"] = "Holding SVXY (VIX below VIX3M)" if contango.iloc[-1] else "In T-bills (VIX above VIX3M: stress)"; TR["shortvol"] = h.loc[sv.first_valid_index():].diff().abs().sum() / (sv.notna().sum() / 252)

    pw = putw.reindex(idx).ffill(); R["putwrite"] = (pw.pct_change(fill_method=None) - 0.005 / 252).loc[pw.first_valid_index():].iloc[1:]
    NOW["putwrite"] = "Short 1-month at-the-money S&P 500 puts, cash in T-bills"; TR["putwrite"] = 12

    s = np.log(px.KO / px.PEP); z = (s - s.rolling(252).mean()) / s.rolling(252).std()
    pos = pd.Series(0.0, idx); p = 0.0
    for t in range(len(idx)):
        zt = z.iloc[t]
        if np.isnan(zt): continue
        if p == 0 and abs(zt) > 2: p = -np.sign(zt)  # z>2: KO rich -> short KO, long PEP
        elif p != 0 and np.sign(zt) == p: p = 0.0  # gap closed (z crossed zero)
        pos.iloc[t] = p
    hp = pos.shift(1).fillna(0)
    R["pairs"] = (hp * (r.KO - r.PEP).fillna(0) + rf - hp.abs() * 0.005 / 252 - pos.diff().abs().fillna(0) * 2 * COST).loc[z.first_valid_index():]
    NOW["pairs"] = "No position (KO/PEP gap within 2 sigma)" if pos.iloc[-1] == 0 else ("Long KO / short PEP" if pos.iloc[-1] > 0 else "Short KO / long PEP")
    TR["pairs"] = (pos.diff().abs() > 0).sum() / 2 / (len(pos) / 252)

    spread = (tnx.reindex(idx).ffill() - irx.reindex(idx).ffill()); normal = spread > 0
    R["yieldcurve"], h = switch(r.SPY.fillna(0), rf, normal); TR["yieldcurve"] = h.diff().abs().sum() / (len(h) / 252)
    NOW["yieldcurve"] = f"Holding SPY (10y-3m spread {spread.iloc[-1]:+.2f} pts)" if normal.iloc[-1] else f"In T-bills (curve inverted: {spread.iloc[-1]:+.2f} pts)"

    try:
        R["smallvalue"] = fama_french_small_value().loc["1993":] - 0.0025 / 252  # minus a typical small-value ETF fee
        NOW["smallvalue"] = f"Holding small-cap value stocks (data to {R['smallvalue'].index[-1]:%b %Y})"; TR["smallvalue"] = 1
    except Exception as ex:
        print("small value skipped:", ex)

    on = (spy_o.Open / spy_o.Close.shift(1) - 1).reindex(idx)
    R["overnight"] = (on - 2 * 0.0001).fillna(0).loc[idx[1]:]  # 1 bp per side (market-on-close in, market-on-open out)
    NOW["overnight"] = "Buys SPY at every close, sells at the next open"; TR["overnight"] = 252

    # --- three more (library/extra.py) ---
    w = X.vaa(px); w = w.loc[w.sum(axis=1).gt(0).idxmax():]; ch = w.diff().abs().sum(axis=1).fillna(0)
    R["vaa"] = (w * r[w.columns].fillna(0)).sum(axis=1) - ch * COST
    NOW["vaa"] = "Holding " + w.columns[w.iloc[-1] > 0][0]; TR["vaa"] = (ch > 0).sum() / (len(w) / 252)
    R["sig9"], sh, TR["sig9"], _ = X.sig9_backtest(px, rf, pop.SPREAD, COST); NOW["sig9"] = f"TQQQ {sh.iloc[-1]:.0%} / bonds {1 - sh.iloc[-1]:.0%}"
    v = X.volman(get("^GSPC").loc[:cut], idx); R["volman"] = (v * r.SPY.fillna(0) + (1 - v) * rf - (v - 1).clip(lower=0) * pop.SPREAD / 252 - v.diff().abs().fillna(0) * COST).iloc[1:]
    NOW["volman"] = f"{v.iloc[-1]:.0%} SPY" + (f" / {1 - v.iloc[-1]:.0%} T-bills" if v.iloc[-1] < 1 else ""); TR["volman"] = (v.diff().abs() > 1e-9).sum() / (len(v) / 252)

    # --- ten more (library/more10.py) ---
    qhl = get("QQQ", ["High", "Low"]).reindex(idx); P10 = px.assign(QQQ_HIGH=qhl.High, QQQ_LOW=qhl.Low)
    for k in M10.KEYS:
        W = M10.weights(k, P10[M10.U[k]]); fut = W.loc[W.index > idx[-1]]
        nxt = fut.iloc[0] if len(fut) else None  # calendar rules: the next session's holding is known today
        s0 = max(P10[t].first_valid_index() for t in M10.U[k])  # every fund the rule looks at exists
        W = W.loc[W.index.isin(idx)].loc[s0:].iloc[1:]
        if k not in M10.CAL: nxt = W.iloc[-1]
        ch = W.diff().abs().sum(axis=1); ch.iloc[0] = W.iloc[0].abs().sum()
        R[k] = (W * r[W.columns].reindex(W.index).fillna(0)).sum(axis=1) + (1 - W.sum(axis=1)) * rf.reindex(W.index) - ch * COST
        h = nxt[nxt > 1e-9]
        NOW[k] = ("Holding " + " / ".join(f"{t} {v:.0%}" for t, v in h.items()) if len(h) > 1 else f"Holding {h.index[0]}" if len(h) else "In T-bills") + \
                 (f" ({1 - h.sum():.0%} T-bills)" if len(h) and h.sum() < 0.999 else "")
        TR[k] = (ch > 1e-9).sum() / (len(W) / 252)

    R["SPY"] = r.SPY
    D = pd.DataFrame(R).loc["1993-02":]
    E = (1 + D.fillna(0)).cumprod() * 100_000
    for k in D: E.loc[:D[k].first_valid_index() - pd.Timedelta(days=1), k] = None
    E["tbill"] = (1 + rf.reindex(E.index).fillna(0)).cumprod() * 100_000
    E.index.name = "date"; E.round(2).to_csv("library_equity.csv")
    json.dump({"now": NOW, "tpy": {k: round(float(v), 1) for k, v in TR.items()}, "asof": f"{E.index[-1]:%Y-%m-%d}"}, open("library_now.json", "w"), indent=1)
    f = rf.reindex(D.index).fillna(0)
    for k in D:
        x = D[k].dropna(); ex = x - f.loc[x.index]; eq = (1 + x).cumprod(); y = len(x) / 252
        x5 = x.loc[x.index[-1] - pd.DateOffset(years=5):]; e5 = x5 - f.loc[x5.index]
        print(f"{k:10} from {x.index[0]:%Y-%m} {eq.iloc[-1] ** (1 / y) - 1:6.1%}/yr Sh {ex.mean() / x.std() * 252 ** .5:5.2f} "
              f"DD {(eq / eq.cummax() - 1).min():5.0%} | 5Y Sh {e5.mean() / x5.std() * 252 ** .5:5.2f} | {NOW.get(k, '')}")
