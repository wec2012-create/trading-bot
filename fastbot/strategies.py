"""Fast strategies: six well-known chart rules on 8 coins, each trading about every 4-6 hours (all 8 coins together).
Textbook settings, no tuning. The bar size (1, 2 or 4 h) was picked only so the trade frequency is as close as possible
to one trade per 5 hours, never by return. Coins: big ones from January 2018, not today's winners. Long or cash, 1/8 of the
account per coin. A signal at a bar's close fills at the next hour's open. Prices: Binance public hourly data (USDT pairs)."""
import time
import numpy as np, pandas as pd, requests

COINS = ["BTC", "ETH", "XRP", "LTC", "ADA", "XLM", "NEO", "TRX"]
BAR = {"ema": 1, "supertrend": 1, "donchian": 1, "macd": 4, "rsi2h": 2, "bollinger": 2}  # hours
COST, CHEAP = 0.0025, 0.001  # per dollar traded: Alpaca-like taker fee + spread (as the crypto bot), and a low-fee exchange


def fetch(coin, since):
    """Completed hourly bars (index = bar open, UTC) from `since`."""
    t, rows = int(pd.Timestamp(since).timestamp() * 1000), []
    while True:
        for k in range(4):
            try:
                r = requests.get("https://data-api.binance.vision/api/v3/klines", params={"symbol": coin + "USDT", "interval": "1h", "startTime": t, "limit": 1000}, timeout=30)
                r.raise_for_status(); j = r.json(); break
            except Exception:
                if k == 3: raise
                time.sleep(3)
        rows += [x[:5] for x in j]
        if len(j) < 1000: break
        t = j[-1][0] + 3_600_000
    d = pd.DataFrame(rows, columns=["t", "Open", "High", "Low", "Close"]).astype(float); d.index = pd.to_datetime(d.pop("t"), unit="ms")
    return d[d.index + pd.Timedelta(hours=1) <= pd.Timestamp.now(tz="UTC").tz_localize(None)]


def rsi(c, n):
    d = c.diff(); u = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean(); v = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + u / v)


def machine(enter, leave):
    e, x, p, o = enter.values, leave.values, 0, np.zeros(len(enter))
    for i in range(len(e)):
        if p and x[i]: p = 0
        elif not p and e[i]: p = 1
        o[i] = p
    return pd.Series(o, enter.index)


def ema(b):
    c = b.Close; return (c.ewm(span=20, adjust=False).mean() > c.ewm(span=50, adjust=False).mean()).astype(float)


def macd(b):
    c = b.Close; m = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean(); return (m > m.ewm(span=9, adjust=False).mean()).astype(float)


def supertrend(b, n=10, k=3):
    h, l, c = b.High.values, b.Low.values, b.Close.values
    tr = np.r_[h[0] - l[0], np.maximum(h[1:] - l[1:], np.maximum(abs(h[1:] - c[:-1]), abs(l[1:] - c[:-1])))]
    a = pd.Series(tr).ewm(alpha=1 / n, adjust=False).mean().values; u, d, t, o = (h + l) / 2 + k * a, (h + l) / 2 - k * a, 1, np.ones(len(c))
    for i in range(1, len(c)):
        if c[i - 1] <= u[i - 1]: u[i] = min(u[i], u[i - 1])
        if c[i - 1] >= d[i - 1]: d[i] = max(d[i], d[i - 1])
        if t == 1 and c[i] < d[i]: t = 0
        elif t == 0 and c[i] > u[i]: t = 1
        o[i] = t
    return pd.Series(o, b.index)


def donchian(b): return machine(b.Close > b.High.rolling(20).max().shift(1), b.Close < b.Low.rolling(10).min().shift(1))


def bollinger(b):
    c = b.Close; m = c.rolling(20).mean(); return machine(c < m - 2 * c.rolling(20).std(ddof=0), c >= m)


def rsi2h(b):
    c = b.Close; return machine((c > c.rolling(200).mean()) & (rsi(c, 2) < 10), c > c.rolling(5).mean())


RULE = {"ema": ema, "supertrend": supertrend, "donchian": donchian, "macd": macd, "rsi2h": rsi2h, "bollinger": bollinger}


def targets(k, H):
    """1 = long, 0 = cash, per coin, indexed by the hour at whose OPEN the position is taken."""
    out, n = {}, BAR[k]
    for c, d in H.items():
        g = d.resample(f"{n}h"); b = g.agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
        s = RULE[k](b); s.index = s.index + pd.Timedelta(hours=n)  # known once the bar has closed
        if len(s) and s.index[-1] > d.index[-1] + pd.Timedelta(hours=1): s = s.iloc[:-1]  # last bar still open
        out[c] = s
    return pd.DataFrame(out).ffill()


def run(a, hours, opens, closes, tgt, cost, log=None):
    """Advance account a = {cash, pos{coin: units}} through `hours`. Returns the balance at each hour's close."""
    cols = list(closes.columns); O, C, T = opens.values, closes.values, tgt.reindex(hours, method="ffill").reindex(columns=cols).values
    cash, u, eq = a["cash"], np.array([a["pos"].get(c, 0.0) for c in cols]), np.zeros(len(hours))
    for i in range(len(hours)):
        o, t = O[i], T[i]; sells = (u > 0) & (t == 0) & ~np.isnan(o); buys = (u == 0) & (t > 0) & ~np.isnan(o)
        if sells.any():
            for j in np.flatnonzero(sells):
                v = u[j] * o[j]; cash += v * (1 - cost); u[j] = 0.0
                if log: log(hours[i], cols[j], "sell", v, o[j])
        if buys.any():
            tot = cash + np.nansum(u * o)
            for j in np.flatnonzero(buys):
                v = min(tot / len(cols) * t[j], cash / (1 + cost))  # t = size of the slot (1 = an eighth of the account)
                if v <= 0: continue
                cash -= v * (1 + cost); u[j] = v / o[j]
                if log: log(hours[i], cols[j], "buy", v, o[j])
        eq[i] = cash + np.nansum(u * C[i])
    a["cash"] = float(cash); a["pos"] = {c: float(x) for c, x in zip(cols, u) if x > 0}
    return pd.Series(eq, hours)


def improved(H):
    """The improved EMA bot (improved/test.py, F4). Four EMA speeds vote; in at 3 of 4, out at 1 of 4; only while BTC is above its
    200-day average; each slot is sized at entry to 50%/yr volatility (at most 1.5 slots). Needs 200+ days of hourly bars."""
    C = pd.DataFrame({c: d.Close for c, d in H.items()}).resample("h").last().ffill(); R = C.pct_change(fill_method=None)
    e = lambda n: C.ewm(span=n, adjust=False).mean()
    v = sum((e(a) > e(b)).where(C.notna()).astype(float) for a, b in ((20, 50), (40, 100), (80, 200), (160, 400))) / 4
    hy = v * np.nan; hy[v >= .75] = 1.0; hy[v <= .25] = 0.0; hy = hy.ffill().fillna(0)
    on = hy.mul((C.BTC > C.BTC.rolling(4800, min_periods=2400).mean()).astype(float), axis=0)
    size = (.5 / (R.ewm(span=720, min_periods=240).std() * 8760 ** .5)).clip(upper=1.5)
    size = size.where((on > 0) & (on.shift(1).fillna(0) == 0)).ffill(); t = (on * size).fillna(0)
    t.index = t.index + pd.Timedelta(hours=1); return t  # known at the bar's close = the next hour's open
