"""Small-coin experiment: backtest numbers for the dashboard tab -> small_stats.json. Run by hand (not in CI):
  python smallcoin/report.py                  downloads every Binance USDT coin's daily candles (a few minutes)
  python smallcoin/report.py allpairs.parquet  or uses a saved copy (columns (field, coin), fields c, l, o, qv)
The bot is fattail/crypto.py's trend rules with crypto.SMALL (coins ranked 21-100 by 30-day dollar volume, >= $2M a day, half risk,
10% cap per coin, 0.5% costs). It was chosen from six versions fixed before testing (Jan 1, 2027; TRIED below): pass rule = Sharpe
2020-22 >= 0.8 and 0.1 above holding all small coins, beat T-bills 2023+, win 8 of 10 random coin-half splits, worst drop better
than -60%. None passed; E came closest and is kept as a labelled experiment. Its numbers are recomputed here; TRIED is the record."""
import json, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "fattail"))
import crypto as C

SPLIT = "2023-01-01"
KW = {**json.load(open(os.path.join(ROOT, "fattail", "improve.json")))["final"], **C.SMALL}
# label, per year (all), per year 2020-22, per year 2023+, worst drop, coin-half splits won (of 10), from the research run
TRIED = [["A. Crypto trend rules on small coins", -0.048, 1.160, -0.417, -0.976, 8],
         ["B. Weekly rotation into the 10 strongest (4-week return), only while Bitcoin is above its 200-day average", -0.292, 1.059, -0.626, -0.993, 7],
         ["C. Faster breakout: 20-day high in, 10-day low out", -0.350, 0.695, -0.633, -0.998, 0],
         ["D. A, trading only in “alt season” (small-coin basket above its 100-day average)", 0.111, 1.259, -0.273, -0.879, 10],
         ["E. A with half the risk and no coin above 10% of the account", 0.129, 0.864, -0.164, -0.839, 10],
         ["F. A, buying only coins also at a 55-day high priced in Bitcoin", -0.129, 0.553, -0.384, -0.971, 0]]


def st(e):
    e = e[e > 0]; r = e.pct_change().dropna(); y = max((e.index[-1] - e.index[0]).days / 365.25, 1e-9)
    return {"cagr": round(float((e.iloc[-1] / e.iloc[0]) ** (1 / y) - 1), 4), "sh": round(float(r.mean() / r.std() * 365 ** .5), 2) if r.std() > 0 else 0.0,
            "dd": round(float((e / e.cummax() - 1).min()), 4), "end": int(round(float(e.iloc[-1] / e.iloc[0] * 1e5)))}


def main():
    if len(sys.argv) > 1:
        U = pd.read_parquet(sys.argv[1]); p, qv = C.clean(U["c"], U["qv"]); lo = C.split_luna(U["l"])[p.columns]
    else: p, qv, lo = C.load("2019-06-01", lows=True)
    rate = C.tbill("2019-06-01")
    a = qv.rolling(30, min_periods=30).mean().shift(1); rk = a.rank(axis=1, ascending=False); E = (rk > 20) & (rk <= 100) & (a >= 2e6)
    start = E.sum(axis=1)[lambda s: s >= 40].index[0]  # first day with at least 40 small coins to choose from
    e, T, _ = C.sim(p, start=start, qv=qv, lo=lo, rate=rate, **KW); e = e[e.index >= start]
    # benchmarks: every eligible small coin, equal weights, reset each Monday (0.5% on what moves); Bitcoin; T-bills
    ret = p.pct_change(fill_method=None).fillna(0.0).clip(upper=20); W = E.astype(float).div(E.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    W = W.where(pd.Series(W.index.weekday == 0, W.index), np.nan).ffill().fillna(0.0)
    tb = rate.reindex(p.index.union(rate.index)).ffill().reindex(p.index).fillna(0) / 100
    hold = W.shift(1).fillna(0.0); br = (hold * ret).sum(axis=1) + (1 - hold.sum(axis=1)) * tb / 365 - W.diff().abs().sum(axis=1).fillna(0) * 0.005
    ix = e.index; bask = (1 + br.reindex(ix).fillna(0)).cumprod(); bask = bask / bask.iloc[0] * 1e5
    btc = p.BTC.reindex(ix) / p.BTC.reindex(ix).iloc[0] * 1e5; tbl = (1 + tb.reindex(ix) / 365).cumprod(); tbl = tbl / tbl.iloc[0] * 1e5
    S = {"bot": e, "basket": bask, "btc": btc, "tbill": tbl}
    split = lambda s: {"all": st(s), "train": st(s[s.index < SPLIT]), "test": st(s[s.index >= pd.Timestamp(SPLIT) - pd.Timedelta(days=1)]), "1y": st(s[s.index >= s.index[-1] - pd.Timedelta(days=365)])}
    yr = {k: (lambda y: y / y.shift(1).fillna(v.iloc[0]) - 1)(v.groupby(v.index.year).last()) for k, v in S.items()}
    wk = {k: v.resample("W-SUN").last() for k, v in S.items()}
    T = T.assign(ret=T.pout / T.pin - 1); win = T[T.R > 0]
    corr = {}
    ct = json.load(open(os.path.join(ROOT, "ctrend_stats.json")))
    cts = pd.Series(ct["series"]["bot"], pd.to_datetime(ct["dates"]))
    wr = e.resample("W-FRI").last().pct_change()
    for k, v in (("Crypto trend bot", cts.resample("W-FRI").last().pct_change()), ("Holding Bitcoin", p.BTC.reindex(ix).resample("W-FRI").last().pct_change()),
                 ("Holding all small coins", bask.resample("W-FRI").last().pct_change())):
        corr[k] = round(float(pd.concat([wr, v], axis=1, sort=True).dropna().corr().iloc[0, 1]), 2)
    top = T.rename(columns={"in": "din"}).sort_values("R", ascending=False).head(8)
    out = {"start": f"{start:%Y-%m-%d}", "asof": f"{e.index[-1]:%Y-%m-%d}", "settings": KW,
           "dates": [f"{d:%Y-%m-%d}" for d in wk["bot"].index], "series": {k: [round(float(x), 1) for x in v] for k, v in wk.items()},
           "rows": [["The bot (E)", split(e)], ["Holding all small coins", split(bask)], ["Holding Bitcoin", split(btc)], ["T-bills", split(tbl)]],
           "years": [[int(y), round(float(yr["bot"][y]), 4), round(float(yr["basket"][y]), 4), round(float(yr["btc"][y]), 4)] for y in yr["bot"].index],
           "kpi": {"n": len(T), "win": round(float((T.R > 0).mean()), 3), "coins": int(T.coin.nunique()), "worst": round(float(T.R.min()), 1),
                   "worst_row": [f"{T.loc[T.R.idxmin(), 'out']:%Y-%m-%d}", T.loc[T.R.idxmin(), "coin"]], "elig": int(E.loc[start:].sum(axis=1).median())},
           "best": [[t.coin, f"{t.din:%Y-%m-%d}", f"{t.out:%Y-%m-%d}", round(float(t.R), 1), round(float(t.ret), 3)] for t in top.itertuples()],
           "tried": TRIED, "corr": [[k, v] for k, v in corr.items()]}
    json.dump(out, open(os.path.join(ROOT, "small_stats.json"), "w"), indent=0)
    r = out["rows"][0][1]; print(f"small coins {out['start']}..{out['asof']}: {r['all']['cagr']:.1%}/yr Sh {r['all']['sh']} dd {r['all']['dd']:.1%} | train {r['train']['cagr']:.1%} | test {r['test']['cagr']:.1%} | {len(T)} trades | corr {corr}")


if __name__ == "__main__": main()
