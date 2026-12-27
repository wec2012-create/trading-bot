"""Crypto trend bot ("let winners run"): long-only breakout trend following on 8 coins, daily closes (Binance, 00:00 UTC).
Start: the Turtle traders' long-term rules (fattail/strategy.py), which worked on crypto but failed on 40 futures markets.
Improvements were chosen in three rounds on 2017-08 to 2022-12 ONLY (rule: keep a change if it raises the Sharpe ratio there by
at least 0.1); 2023 on was left untouched as the test. See fattail/improve.py for every candidate tried and its numbers.
Trading: decisions on each daily close, filled at that close (the bot runs minutes later) with 0.25% fees+slippage each way.
Long only, no borrowing: all positions together at most 100% of the account; idle cash earns nothing."""
import numpy as np, pandas as pd

COINS = ["BTC", "ETH", "XRP", "LTC", "ADA", "XLM", "NEO", "TRX"]  # the first, hand-picked list (kept for comparison)
# Round 4: the bot now picks its coins by rule from this wider list: each day it may only open trades in the 8 coins with the most
# Binance dollar volume over the last 30 days. The list includes coins that later collapsed or were delisted (LUNA, FTT, SRM, WAVES,
# BTT, ...), so the backtest does not only contain the survivors. LUNA is split at its May 2022 collapse: the coin that trades
# as LUNA since 2022-05-31 is a different coin ("LUNA2").
UNIVERSE = COINS + ["BNB", "DOGE", "LINK", "BCH", "ETC", "ATOM", "SOL", "DOT", "AVAX", "MATIC", "EOS", "XMR", "FIL", "UNI", "LUNA", "LUNC", "FTT", "WAVES", "OMG",
                    "SRM", "ICX", "IOTA", "ONT", "QTUM", "ZEC", "DASH", "XTZ", "VET", "BAT", "ZIL", "ALGO", "WAN", "HOT", "BTT", "MKR", "COMP"]
LUNA_END = pd.Timestamp("2022-05-13")
BASE = dict(systems=((55, 20),), risk=0.005, stopn=2.0, nlen=20, trail=None, pyramid=0, step=0.5, btc=None, cost=0.0025, cap=1.0, volsize=None, wcap=None, istop=None, top=None)


def sim(p, start=None, lo=None, op=None, qv=None, **kw):
    """p: daily closes (columns = coins); lo/op: daily lows/opens, only needed with istop (stop orders that fill during the day).
    qv: daily dollar volume, only needed with top (new entries only in the top-N coins by 30-day average volume, known the day before).
    Returns (equity Series, closed trades DataFrame, open positions list)."""
    P = {**BASE, **kw}; cols = list(p.columns); X = p.to_numpy(float); days = p.index; n, m = X.shape
    d = p.diff(); live = d.ne(0) & d.notna(); N = d.abs().where(live).rolling(P["nlen"], min_periods=P["nlen"] // 2).mean().to_numpy()
    sysl = P["systems"]; HI = {e: p.rolling(e).max().shift(1).to_numpy() for e, _ in sysl}; LO = {x: p.rolling(x).min().shift(1).to_numpy() for _, x in sysl}
    vol = p.pct_change().rolling(30).std().to_numpy() * np.sqrt(365)
    ok = np.ones(n, bool)
    if P["btc"]:
        b = p["BTC"]; ok = (b > b.rolling(P["btc"]).mean()).to_numpy()
    if P["istop"]: L = lo.reindex(columns=cols).to_numpy(float); O = op.reindex(columns=cols).to_numpy(float)
    elig = np.ones((n, m), bool)
    if P["top"]:
        a = qv.reindex(index=days, columns=cols).rolling(30, min_periods=30).mean().shift(1)
        elig = (a.rank(axis=1, ascending=False) <= P["top"]).to_numpy()
    miss = np.zeros(m, int)
    eq, pos, out, curve = 1.0, {}, [], []
    s0 = 0 if start is None else int(np.searchsorted(days, pd.Timestamp(start)))
    for t in range(1, n):
        for k, q in pos.items():  # mark to market
            j = k[0]
            if np.isfinite(X[t, j]) and np.isfinite(X[t - 1, j]): eq += q["units"] * (X[t, j] - X[t - 1, j])
        acts = []
        miss = np.where(np.isfinite(X[t]), 0, miss + 1)
        for k, q in list(pos.items()):  # no price for 3 days running (trading halted / delisted): out at the last price
            if miss[k[0]] >= 3: acts.append(("exit", k, "halted", q["lp"]))
            elif np.isfinite(X[t, k[0]]): q["lp"] = X[t, k[0]]
        for k, q in list(pos.items()):  # exits and pyramid adds on today's close
            j, e = k; px = X[t, j]
            if not np.isfinite(px) or miss[j] >= 3: continue
            if P["istop"] and np.isfinite(L[t, j]) and L[t, j] <= q["stop"]:  # resting stop order hit during the day
                f = min(O[t, j], q["stop"]) * (1 - P["istop"])
                if L[t, j] > f: f = min(O[t, j], q["stop"])
                if L[t, j] < 0.9 * q["stop"]: f = min(f, (q["stop"] + L[t, j]) / 2)  # crash day: assume a fill halfway to the low
                eq += q["units"] * (f - px); acts.append(("exit", k, "stop", f)); continue
            q["hi"] = max(q["hi"], px); xl = LO[dict(sysl)[e]][t, j]
            tr = q["hi"] - P["trail"] * q["n"] if P["trail"] else -np.inf
            if px <= q["stop"] or px < xl or px <= tr: acts.append(("exit", k, "stop" if px <= q["stop"] else "trail"))
            elif P["pyramid"] and q["adds"] < P["pyramid"] and px >= q["last"] + P["step"] * q["n"]: acts.append(("add", k, ""))
        for j in range(m):  # new entries
            px = X[t, j]
            if not np.isfinite(px) or not ok[t] or not elig[t, j] or t < s0: continue
            for e, x in sysl:
                if (j, e) not in pos and np.isfinite(HI[e][t, j]) and px > HI[e][t, j] and np.isfinite(N[t, j]) and N[t, j] > 0: acts.append(("enter", (j, e), ""))
        for a in acts:
            kind, k, why = a[:3]; j, e = k; px = a[3] if len(a) > 3 else X[t, j]
            if kind == "exit":
                q = pos.pop(k); c = q["units"] * px * P["cost"]; eq -= c; pl = q["units"] * (px - q["avg"]) - q["cost"] - c
                out.append({"coin": cols[j], "sys": e, "in": days[q["t"]], "out": days[t], "pin": q["p0"], "pout": px, "units": q["units"], "adds": q["adds"], "pl": pl * 1e5, "R": pl / q["risk"], "days": t - q["t"], "why": why, "eq_in": q["eq"] * 1e5})
                continue
            nn = N[t, j] if kind == "enter" else pos[k]["n"]
            r = P["risk"] / len(sysl)
            if P["volsize"]: r *= min(2.0, P["volsize"] / max(vol[t, j], 1e-9)) if np.isfinite(vol[t, j]) else 1.0
            units = r * eq / (P["stopn"] * nn); gross = sum(q["units"] * X[t, kk[0]] for kk, q in pos.items() if np.isfinite(X[t, kk[0]]))
            units = min(units, max(0.0, P["cap"] * eq - gross) / px)
            if P["wcap"]: units = min(units, max(0.0, P["wcap"] * eq / px - (pos[k]["units"] if k in pos else 0.0)))
            if units * px < 1e-4 * eq: continue
            c = units * px * P["cost"]; eq -= c
            if kind == "enter":
                pos[k] = {"units": units, "avg": px, "p0": px, "t": t, "n": nn, "stop": px - P["stopn"] * nn, "risk": units * P["stopn"] * nn, "cost": c, "hi": px, "lp": px, "last": px, "adds": 0, "eq": eq}
            else:
                q = pos[k]; q["avg"] = (q["avg"] * q["units"] + px * units) / (q["units"] + units); q["units"] += units; q["cost"] += c; q["risk"] += units * P["stopn"] * nn
                q["last"] = px; q["adds"] += 1; q["stop"] = max(q["stop"], px - P["stopn"] * nn)
        if t < s0: eq, pos, out = 1.0, {}, []
        curve.append(eq)
    opn = [{"coin": cols[k[0]], "sys": k[1], "in": days[q["t"]], "pin": q["p0"], "avg": q["avg"], "units": q["units"] * 1e5, "stop": q["stop"], "adds": q["adds"], "value": q["units"] * X[-1, k[0]] * 1e5, "R": (q["units"] * (X[-1, k[0]] - q["avg"]) - q["cost"]) / q["risk"]} for k, q in pos.items()]
    return pd.Series(curve, days[1:]) * 1e5, pd.DataFrame(out), opn




def fetch(coin, since, full=False):
    """Finished daily candles (UTC) from Binance's public market-data mirror: close prices indexed by day
    (full=True: a DataFrame with o, l, c and qv = dollar volume)."""
    import requests, time
    t, rows = int(pd.Timestamp(since).timestamp() * 1000), []
    while True:
        for k in range(4):
            try:
                r = requests.get("https://data-api.binance.vision/api/v3/klines", params={"symbol": coin + "USDT", "interval": "1d", "startTime": t, "limit": 1000}, timeout=30); r.raise_for_status(); j = r.json(); break
            except Exception:
                if k == 3: raise
                time.sleep(3)
        rows += j
        if len(j) < 1000: break
        t = j[-1][0] + 1
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    ix = pd.to_datetime([x[0] for x in rows], unit="ms")
    s = pd.DataFrame({"o": [float(x[1]) for x in rows], "l": [float(x[3]) for x in rows], "c": [float(x[4]) for x in rows], "qv": [float(x[7]) for x in rows]}, ix)
    s = s[s.index + pd.Timedelta(days=1) <= now]  # finished days only
    return s if full else s["c"]


def split_luna(f):
    """f: DataFrame with a column per coin. The old LUNA ends at its collapse; what Binance lists as LUNA from 2022-05-31 becomes LUNA2."""
    f = f.copy()
    if "LUNA" in f: f["LUNA2"] = f["LUNA"].where(f.index > LUNA_END); f["LUNA"] = f["LUNA"].where(f.index <= LUNA_END)
    return f


def load(since):
    """Closes and dollar volumes of every coin in UNIVERSE (a coin Binance no longer serves, or not listed yet, is skipped)."""
    d = {}
    for c in UNIVERSE:
        try: f = fetch(c, since, full=True)
        except Exception: continue
        if len(f): d[c] = f
    if not d: return pd.DataFrame(), pd.DataFrame()
    a = pd.concat(d, axis=1).sort_index()
    p, v = split_luna(a.xs("c", axis=1, level=1)), split_luna(a.xs("qv", axis=1, level=1))
    return p, v.where(p.notna())
