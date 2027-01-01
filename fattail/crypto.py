"""Crypto trend bot ("let winners run"): long-only breakout trend following on 8 coins, daily closes (Binance, 00:00 UTC).
Start: the Turtle traders' long-term rules (fattail/strategy.py), which worked on crypto but failed on 40 futures markets.
Improvements were chosen in three rounds on 2017-08 to 2022-12 ONLY (rule: keep a change if it raises the Sharpe ratio there by
at least 0.1); 2023 on was left untouched as the test. See fattail/improve.py for every candidate tried and its numbers.
Trading: decisions on each daily close, filled at that close (the bot runs minutes later) with 0.25% fees+slippage each way.
Long only, no borrowing: all positions together at most 100% of the account; idle cash earns nothing."""
import re
import numpy as np, pandas as pd

COINS = ["BTC", "ETH", "XRP", "LTC", "ADA", "XLM", "NEO", "TRX"]  # the first, hand-picked list (kept for comparison)
# Since round 4 the bot picks its coins by rule from every coin Binance has listed against USDT (including ones that collapsed or were
# delisted: LUNA, FTT, SRM, ...): each day it may only open trades in the 8 with the most dollar volume over the last 30 days.
# Not coins: stablecoins, fiat, gold and wrapped copies of other coins (NOT, plus anything whose price moved under 3% in 30 days),
# and Binance's leveraged tokens (BTCUP, ETHDOWN, ...). LUNA is split at its May 2022 collapse: the coin that trades as LUNA since
# 2022-05-31 is a different coin ("LUNA2").
NOT = {"USDC", "BUSD", "TUSD", "USDP", "PAX", "DAI", "FDUSD", "USD1", "RLUSD", "U", "AEUR", "EUR", "EURI", "GBP", "AUD", "USDE", "PYUSD", "XUSD", "BFUSD", "USDS",
       "SUSD", "USDSB", "UST", "USTC", "WBTC", "WBETH", "BETH", "PAXG", "XAUT", "BTCST", "BKRW", "BIDR", "IDRT", "BVND", "TRY", "BRL", "NGN", "RUB", "UAH", "ZAR"}
LEVERED = re.compile(r"(UP|DOWN|BULL|BEAR)$"); NOT_LEVERED = {"JUP", "SYRUP", "CETUS"}
LUNA_END = pd.Timestamp("2022-05-13")
# Tokenized stocks and ETFs (NVDAB, TSLAB, SPYB, ...): Binance lists them as coins named with a "B" on the end, all first listed from
# June 2026 on. They are not crypto, so any name ending in B (3+ letters) first seen on or after this date is left out (SHIB is older).
STOCKS_FROM = pd.Timestamp("2026-06-01")
BASE = dict(systems=((55, 20),), risk=0.005, stopn=2.0, nlen=20, trail=None, pyramid=0, step=0.5, btc=None, cost=0.0025, cap=1.0, volsize=None, wcap=None, istop=None, top=None, cash=None, rs=None, borrow=None, liq=None, switch=None,
            ddcut=None, mvol=None, bexit=None, bma=200, bearrisk=None, bcoin=False, rank=None, minqv=None)
# Round 5 options (off by default): ddcut = Turtle drawdown rule (size new trades as if the account were 20% smaller for every
# `ddcut` it is below its peak); mvol = (lo, hi): risk x BTC's median 30-day volatility so far / its current one, kept within
# lo..hi; bexit = n: while BTC is below its `bma`-day average, exit on an n-day low instead of the system's exit (kept in round 5).
# rank / minqv: see SMALL below.
# Round 6 options: bearrisk = risk multiplier for new trades while BTC is below that average; bcoin = also use the n-day exit
# when the coin itself is below its own `bma`-day average.


# Moonshot ($150 paper account, Dec 2026): the same bot with leverage, aimed at turning $150 into $1,000 fast. Phase 1: risk 15% of the
# account per trade, positions up to 10x the account, borrowing at 10% a year, liquidated if at the day's lows the account falls to 1%
# of the positions. Once it reaches 6.67x its start ($1,000), phase 2: 1.5% risk and at most 2x, about half the growth-optimal leverage
# in the backtest (fattail/moon.py has the numbers). Most months it loses; it is a lottery ticket, not an investment.
# Small coins (experiment, Jan 2027): the same rules on the coins ranked 21st-100th by 30-day dollar volume (at least $2M a day), half
# the risk, no coin above 10% of the account, 0.5% costs each way. Picked from six versions on 2020-22; all six lost money from 2023
# on in the backtest (see smallcoin/report.py). rank needs top >= its upper end.
SMALL = dict(risk=0.00375, wcap=0.10, top=100, rank=[20, 100], minqv=2e6, cash=0.003, bexit=10, bcoin=True, cost=0.005)
MOON = dict(bexit=None, bcoin=False, risk=0.15, cap=10, borrow=0.10, liq=0.01, switch=(6.67, {"risk": 0.015, "cap": 2}))  # bexit/bcoin off: the moonshot keeps the rules it was tested with


def sim(p, start=None, lo=None, op=None, qv=None, rate=None, **kw):
    """p: daily closes (columns = coins); lo/op: daily lows/opens, only needed with istop (stop orders that fill during the day).
    qv: daily dollar volume, only needed with top (new entries only in the top-N coins by 30-day average volume, known the day before).
    rate: annual T-bill yield in % by day (only needed with cash): idle cash earns it minus the cash setting (fund fees, a cash buffer).
    borrow / liq (leverage, when cap > 1): the borrowed part (positions above the account's value) costs `borrow` a year, and the
    account is liquidated (all lost) if at the day's lows its value falls to `liq` x the positions (the exchange's maintenance margin).
    switch: (multiple, settings): once the account reaches `multiple` x its start, change to `settings` (e.g. lower risk and leverage)
    and cut every open position so the total is within the new cap.
    Returns (equity Series, closed trades DataFrame, open positions list)."""
    P = {**BASE, **kw}; cols = list(p.columns); X = p.to_numpy(float); days = p.index; n, m = X.shape
    d = p.diff(); live = d.ne(0) & d.notna(); N = d.abs().where(live).rolling(P["nlen"], min_periods=P["nlen"] // 2).mean().to_numpy()
    sysl = P["systems"]; HI = {e: p.rolling(e).max().shift(1).to_numpy() for e, _ in sysl}; LO = {x: p.rolling(x).min().shift(1).to_numpy() for _, x in sysl}
    vol = p.pct_change().rolling(30).std().to_numpy() * np.sqrt(365)
    ok = np.ones(n, bool)
    if P["mvol"] or P["bexit"] or P["bearrisk"]:
        bv = p["BTC"].pct_change().rolling(30).std(); bmed = bv.expanding(180).median()
        MV = (bmed / bv).clip(*P["mvol"]).fillna(1.0).to_numpy() if P["mvol"] else None
        BEAR = (p["BTC"] < p["BTC"].rolling(P["bma"]).mean()).to_numpy()
        CBEAR = (p < p.rolling(P["bma"]).mean()).to_numpy() if P["bcoin"] else None
        if P["bexit"]: LOB = p.rolling(P["bexit"]).min().shift(1).to_numpy()
    pk = 1.0
    if P["btc"]:
        b = p["BTC"]; ok = (b > b.rolling(P["btc"]).mean()).to_numpy()
    if P["istop"] or P["liq"] is not None: L = lo.reindex(index=days, columns=cols).to_numpy(float)
    if P["istop"]: O = op.reindex(index=days, columns=cols).to_numpy(float)
    dead = False
    elig = np.ones((n, m), bool)
    if P["top"]:
        a = qv.reindex(index=days, columns=cols).rolling(30, min_periods=30).mean().shift(1)
        rk = a.rank(axis=1, ascending=False)
        elig = ((rk > P["rank"][0]) & (rk <= P["rank"][1]) if P["rank"] else rk <= P["top"]).to_numpy()  # rank=(lo, hi): only coins ranked lo+1..hi (small-coin bot)
        if P["minqv"]: elig = elig & (a >= P["minqv"]).to_numpy()
    if P["rs"]:  # relative strength: a coin other than BTC may only be bought when its price in BTC is also at a new rs-day high
        rb = p.div(p["BTC"], axis=0); rsok = (rb > rb.rolling(P["rs"]).max().shift(1)).to_numpy(); rsok[:, cols.index("BTC")] = True
        elig = elig & rsok
    miss = np.zeros(m, int); idle = 0.0
    ry = (rate.reindex(days.union(rate.index)).ffill().reindex(days).fillna(0).to_numpy() / 100 - P["cash"]).clip(min=0) if P["cash"] is not None else np.zeros(n)
    eq, pos, out, curve = 1.0, {}, [], []
    s0 = 0 if start is None else int(np.searchsorted(days, pd.Timestamp(start)))
    for t in range(1, n):
        eq += idle * ry[t - 1] * (days[t] - days[t - 1]).days / 365  # interest on yesterday's idle cash, at yesterday's known yield
        if dead and t >= s0: curve.append(0.0); continue
        if P["borrow"] and pos:
            g = sum(q["units"] * X[t - 1, kk[0]] for kk, q in pos.items() if np.isfinite(X[t - 1, kk[0]]))
            if g > eq: eq -= (g - eq) * P["borrow"] * (days[t] - days[t - 1]).days / 365
        if P["liq"] is not None and pos:  # liquidation check at the day's lows
            lw = [(q["units"], L[t, kk[0]] if np.isfinite(L[t, kk[0]]) else X[t - 1, kk[0]], X[t - 1, kk[0]]) for kk, q in pos.items() if np.isfinite(X[t - 1, kk[0]])]
            if eq + sum(u * (l - c) for u, l, c in lw) <= P["liq"] * sum(u * l for u, l, c in lw):
                for kk, q in pos.items(): out.append({"coin": cols[kk[0]], "sys": kk[1], "in": days[q["t"]], "out": days[t], "pin": q["p0"], "pout": np.nan, "units": q["units"], "adds": q["adds"], "pl": -q["eq"] * 1e5 / max(len(pos), 1), "R": np.nan, "days": t - q["t"], "why": "liquidated", "eq_in": q["eq"] * 1e5})
                eq, pos, dead = 0.0, {}, True
                if t < s0: eq, out, dead = 1.0, [], False
                curve.append(eq); continue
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
            if P["bexit"] and (BEAR[t] or (P["bcoin"] and CBEAR[t, j])) and P["bexit"] < dict(sysl)[e] and np.isfinite(LOB[t, j]): xl = LOB[t, j]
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
            if P["mvol"]: r *= MV[t]
            if P["bearrisk"] and BEAR[t]: r *= P["bearrisk"]
            base = eq
            if P["ddcut"] and pk > 0: base = eq * max(0.2, 1 - 0.2 * int((1 - eq / pk) / P["ddcut"]))
            units = r * base / (P["stopn"] * nn); gross = sum(q["units"] * X[t, kk[0]] for kk, q in pos.items() if np.isfinite(X[t, kk[0]]))
            units = min(units, max(0.0, P["cap"] * eq - gross) / px)
            if P["wcap"]: units = min(units, max(0.0, P["wcap"] * eq / px - (pos[k]["units"] if k in pos else 0.0)))
            if units * px < 1e-4 * eq: continue
            c = units * px * P["cost"]; eq -= c
            if kind == "enter":
                pos[k] = {"units": units, "avg": px, "p0": px, "t": t, "n": nn, "stop": px - P["stopn"] * nn, "risk": units * P["stopn"] * nn, "cost": c, "hi": px, "lp": px, "last": px, "adds": 0, "eq": eq}
            else:
                q = pos[k]; q["avg"] = (q["avg"] * q["units"] + px * units) / (q["units"] + units); q["units"] += units; q["cost"] += c; q["risk"] += units * P["stopn"] * nn
                q["last"] = px; q["adds"] += 1; q["stop"] = max(q["stop"], px - P["stopn"] * nn)
        if t < s0: eq, pos, out, dead = 1.0, {}, [], False
        pk = 1.0 if t < s0 else max(pk, eq)
        if P["switch"] and t >= s0 and not P.get("_sw") and eq >= P["switch"][0]:
            P.update(P["switch"][1]); P["_sw"] = days[t]; g = sum(q["units"] * X[t, kk[0]] for kk, q in pos.items() if np.isfinite(X[t, kk[0]]))
            f = min(1.0, P["cap"] * eq / g) if g > 0 else 1.0
            for kk, q in pos.items():
                if f < 1 and np.isfinite(X[t, kk[0]]): c = q["units"] * (1 - f) * X[t, kk[0]] * P["cost"]; eq -= c; q["cost"] = q["cost"] * f + c; q["units"] *= f; q["risk"] *= f
        idle = max(0.0, eq - sum(q["units"] * X[t, kk[0]] for kk, q in pos.items() if np.isfinite(X[t, kk[0]])))
        curve.append(eq)
    opn = [{"coin": cols[k[0]], "sys": k[1], "in": days[q["t"]], "pin": q["p0"], "avg": q["avg"], "units": q["units"] * 1e5, "stop": q["stop"], "adds": q["adds"], "value": q["units"] * X[-1, k[0]] * 1e5, "R": (q["units"] * (X[-1, k[0]] - q["avg"]) - q["cost"]) / q["risk"]} for k, q in pos.items()]
    E = pd.Series(curve, days[1:]) * 1e5; E.attrs["switched"] = P.get("_sw")
    return E, pd.DataFrame(out), opn




def fetch(coin, since, full=False):
    """Finished daily candles (UTC) from Binance's public market-data mirror: close prices indexed by day
    (full=True: a DataFrame with o, l, c and qv = dollar volume)."""
    import requests, time
    t, rows = int(pd.Timestamp(since).timestamp() * 1000), []
    while True:
        for k in range(4):
            try:
                r = requests.get("https://data-api.binance.vision/api/v3/klines", params={"symbol": coin + "USDT", "interval": "1d", "startTime": t, "limit": 1000}, timeout=30)
                if r.status_code == 400: j = []; break  # symbol not served
                r.raise_for_status(); j = r.json(); break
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


def clean(p, v):
    """Daily closes p and dollar volumes v of all coins -> (closes, volumes) without the non-coins (incl. tokenized stocks); volume is blanked on days a coin
    is too calm to be a real coin (price range under 3% over 30 days), so it cannot rank among the 8."""
    p = split_luna(p); v = split_luna(v).where(p.notna())
    fv = p.apply(lambda s: s.first_valid_index())
    cols = [c for c in p.columns if c not in NOT and not (LEVERED.search(c) and c not in NOT_LEVERED) and not (len(c) >= 3 and c.endswith("B") and pd.notna(fv[c]) and fv[c] >= STOCKS_FROM)]
    p, v = p[cols], v[cols]; calm = p.rolling(30).max() / p.rolling(30).min() < 1.03
    return p, v.where(~calm)


def symbols():
    """Every coin Binance lists (or once listed and still serves) against USDT."""
    import requests
    ex = requests.get("https://data-api.binance.vision/api/v3/exchangeInfo", timeout=60).json()["symbols"]
    return sorted({s["baseAsset"] for s in ex if s["quoteAsset"] == "USDT"})


def load(since, extra=(), lows=False):
    """Closes and dollar volumes of every Binance USDT coin from `since` (coins with no candles then are left out).
    Raises if any download keeps failing, so a run never replays with a coin missing."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(6) as ex: got = list(ex.map(lambda c: (c, fetch(c, since, full=True)), sorted(set(symbols()) | set(extra))))
    d = {c: f for c, f in got if len(f)}
    if not d: return pd.DataFrame(), pd.DataFrame()
    a = pd.concat(d, axis=1).sort_index()
    p, v = clean(a.xs("c", axis=1, level=1), a.xs("qv", axis=1, level=1))
    return (p, v, split_luna(a.xs("l", axis=1, level=1))[p.columns]) if lows else (p, v)


def tbill(since):
    """13-week US T-bill yield in % by day (Yahoo ^IRX), for interest on idle cash."""
    import yfinance as yf
    r = yf.download("^IRX", start=f"{pd.Timestamp(since) - pd.Timedelta(days=10):%Y-%m-%d}", progress=False, auto_adjust=False)["Close"].squeeze().dropna()
    if not len(r): raise RuntimeError("no T-bill data")
    return r
