"""Three popular strategies from the internet, implemented exactly as published (no tuning) -> popular_equity.csv
  gem   Antonacci's Global Equities Momentum (dual momentum): month-end, 12-month returns. If SPY beats T-bills,
        hold the better of SPY / EFA (international stocks), else AGG (bonds).
  rsi2  Larry Connors' RSI(2): buy SPY at the close when it is above its 200-day average and RSI(2) < 10;
        sell at the close when it closes above its 5-day average. T-bill interest while in cash.
  hfea  Hedgefundie's Excellent Adventure (Bogleheads): 55% UPRO (3x S&P 500) / 45% TMF (3x long Treasuries),
        rebalanced quarterly. Before the real funds existed (2009) they are simulated from SPY/TLT at 3x daily,
        minus their fees and borrowing cost (checked against the real funds afterwards).
python popular/backtest.py"""
import pandas as pd, yfinance as yf

COST = 0.0005  # 5 bp per unit of the account traded (spread + slippage), all three strategies
SPREAD = 0.0065  # simulated UPRO/TMF borrowing spread over T-bills, set so the simulation matches the real funds since 2009
TICKERS = ["SPY", "EFA", "AGG", "TLT", "UPRO", "TMF"]


def get(t):
    d = yf.Ticker(t).history(period="max", auto_adjust=True)["Close"].dropna()  # total return (dividends reinvested)
    d.index = d.index.tz_localize(None).normalize(); return d


def rsi(c, n=2):  # Wilder's RSI
    d = c.diff(); up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean(); dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def gem(px, rf):
    me = px.index[:-1][px.index.month[:-1] != px.index.month[1:]]  # month-end closes
    tb = (1 + rf).cumprod()
    w = pd.DataFrame(0.0, index=px.index, columns=["SPY", "EFA", "AGG"])
    for d in me:
        i = px.index.get_loc(d); j = px.index.searchsorted(d - pd.DateOffset(months=12))
        if j == 0 or px[["SPY", "EFA", "AGG"]].iloc[j].isna().any(): continue
        r12 = px.iloc[i] / px.iloc[j] - 1; bill = tb.iloc[i] / tb.iloc[j] - 1
        pick = ("SPY" if r12.SPY >= r12.EFA else "EFA") if r12.SPY > bill else "AGG"
        w.loc[px.index[i + 1:], :] = 0.0; w.loc[px.index[i + 1:], pick] = 1.0  # held from the next day
    r = px[["SPY", "EFA", "AGG"]].pct_change(fill_method=None).fillna(0)
    start = w.sum(axis=1).gt(0).idxmax()
    ret = (w * r).sum(axis=1) - w.diff().abs().sum(axis=1).fillna(0) * COST
    return ret.loc[start:], w.loc[start:]


def rsi2(px, rf):
    c = px.SPY.dropna(); sma200, sma5, r2 = c.rolling(200).mean(), c.rolling(5).mean(), rsi(c)
    pos = pd.Series(0.0, index=c.index); inn = False
    for d in c.index[200:]:
        if not inn and c[d] > sma200[d] and r2[d] < 10: inn = True
        elif inn and c[d] > sma5[d]: inn = False
        pos[d] = float(inn)
    h = pos.shift(1).fillna(0)  # bought at today's close -> earns from tomorrow
    ret = h * c.pct_change().fillna(0) + (1 - h) * rf.reindex(c.index).fillna(0) - pos.diff().abs().fillna(0) * COST
    start = c.index[200]
    return ret.loc[start:], h.loc[start:]


def hfea(px, rf):
    r = px.pct_change(fill_method=None); f = rf.reindex(px.index).fillna(0)
    fin = 2 * (f + SPREAD / 252)  # borrowing for 2x extra exposure at T-bill + spread (calibrated to the real funds)
    sim = {"UPRO": 3 * r.SPY - fin - 0.0091 / 252, "TMF": 3 * r.TLT - fin - 0.0106 / 252}  # fees 0.91% / 1.06%
    lr = pd.DataFrame({k: r[k].where(px[k].notna().shift(1, fill_value=False), sim[k]) for k in sim}).dropna()
    lr = lr.loc[r.TLT.first_valid_index():].iloc[1:]
    W, V, out, qe = {"UPRO": .55, "TMF": .45}, None, [], lr.index[:-1][(lr.index.month[:-1] - 1) // 3 != (lr.index.month[1:] - 1) // 3]
    V = dict(W); tot = 1.0; wh = []
    for d, row in lr.iterrows():
        V = {k: V[k] * (1 + row[k]) for k in V}; new = sum(V.values()); out.append(new / tot - 1); tot = new
        wh.append({k: V[k] / tot for k in V})
        if d in qe:  # quarterly rebalance back to 55/45
            moved = sum(abs(V[k] / tot - W[k]) for k in W) / 2; tot *= 1 - moved * COST; V = {k: tot * W[k] for k in W}
    return pd.Series(out, index=lr.index), pd.DataFrame(wh, index=lr.index), sim, r


if __name__ == "__main__":
    px = pd.DataFrame({t: get(t) for t in TICKERS}).sort_index()
    now = pd.Timestamp.now(tz="America/New_York")  # only completed sessions: drop today's row until after the close
    px = px.loc[:now.normalize().tz_localize(None) - pd.Timedelta(days=0 if now.hour >= 16 else 1)]
    irx = get("^IRX"); rf = (irx.reindex(px.index).ffill() / 100 / 252).fillna(0)
    R = {}
    R["gem"], wg = gem(px, rf)
    R["rsi2"], hr = rsi2(px, rf)
    R["hfea"], wh, sim, r = hfea(px, rf)
    R["SPY"] = px.SPY.pct_change()
    R = pd.DataFrame(R).loc["1994":]
    E = (1 + R.fillna(0)).cumprod() * 100_000
    for k in R: E.loc[:R[k].first_valid_index() - pd.Timedelta(days=1), k] = None
    E["tbill"] = (1 + rf.reindex(E.index).fillna(0)).cumprod() * 100_000
    E.index.name = "date"; E.round(2).to_csv("popular_equity.csv")
    # simulation check: simulated vs real UPRO/TMF where both exist
    for k, b in (("UPRO", "SPY"), ("TMF", "TLT")):
        x = pd.DataFrame({"real": r[k], "sim": sim[k]}).dropna()
        print(f"{k}: real {((1 + x.real).prod() ** (252 / len(x)) - 1):.1%}/yr vs simulated {((1 + x.sim).prod() ** (252 / len(x)) - 1):.1%}/yr, daily corr {x.real.corr(x.sim):.3f}")
    end = R.index[-1]; f = rf.reindex(R.index).fillna(0)
    for k in R:
        x0 = R[k].dropna(); out = []
        for n, y in (("FULL", 0), ("10Y", 10), ("5Y", 5), ("3Y", 3), ("1Y", 1)):
            x = x0.loc[end - pd.DateOffset(years=y):] if y else x0; ex = x - f.loc[x.index]
            out.append(f"{n} {(1 + x).prod() ** (252 / len(x)) - 1:6.1%} Sh {ex.mean() / x.std() * 252 ** .5:5.2f}")
        eq = (1 + x0).cumprod()
        print(f"{k:5} from {x0.index[0]:%Y-%m} " + " | ".join(out) + f" | MaxDD {(eq / eq.cummax() - 1).min():.0%}")
    print("trades/yr: gem", round((wg.diff().abs().sum(axis=1) > 0).sum() / (len(wg) / 252), 1),
          "| rsi2", round((hr.diff().abs() > 0).sum() / (len(hr) / 252), 1), f"(in market {hr.mean():.0%})", "| hfea 4 rebalances")
    import json
    json.dump({"gem": wg.iloc[-1][wg.iloc[-1] > 0].index.tolist(), "rsi2": "SPY" if hr.iloc[-1] else "cash",
               "hfea": {k: round(float(v), 4) for k, v in wh.iloc[-1].items()}, "asof": f"{R.index[-1]:%Y-%m-%d}"}, open("popular_now.json", "w"))
    print("GEM now:", wg.iloc[-1][wg.iloc[-1] > 0].index.tolist(), "| RSI2 now:", "in SPY" if hr.iloc[-1] else "cash",
          "| HFEA now:", {k: round(v, 3) for k, v in wh.iloc[-1].items()})
