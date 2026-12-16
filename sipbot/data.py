"""Alpaca market data (free plan, SIP feed, read only). python sipbot/data.py <folder> downloads the backtest data, resumable."""
import json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, requests

H = {"APCA-API-KEY-ID": os.environ.get("ALPACA_API_KEY", ""), "APCA-API-SECRET-KEY": os.environ.get("ALPACA_SECRET_KEY", "")}
PACE = float(os.environ.get("DATA_PACE", "0.32"))  # seconds between requests: at most ~190 a minute
_L, _next, loc = threading.Lock(), [0.0], threading.local()


def get(url, q):
    for k in range(8):
        with _L: t = max(_next[0], time.time()); _next[0] = t + PACE
        time.sleep(max(0, t - time.time()))
        try:
            if not hasattr(loc, "s"): loc.s = requests.Session(); loc.s.headers.update(H)
            r = loc.s.get(url, params=q, timeout=90)
            if r.status_code == 200: return r.json()
            if r.status_code in (400, 401, 403, 422): raise SystemExit(f"{r.status_code} {r.text[:200]}")
        except requests.RequestException: pass
        time.sleep(2 * (k + 1))
    raise RuntimeError("data request failed: " + str({k: str(v)[:40] for k, v in q.items()}))


def bars(syms, tf, start, end):
    """Raw bars. asof "-": no ticker mapping, so a price belongs to whoever had the ticker that day (no duplicates after a rename)."""
    out, tok = [], None
    while True:
        j = get("https://data.alpaca.markets/v2/stocks/bars", {"symbols": ",".join(syms), "timeframe": tf, "start": start, "end": end, "feed": "sip", "limit": 10000, "adjustment": "raw", "asof": "-", **({"page_token": tok} if tok else {})})
        for s, b in (j.get("bars") or {}).items(): out += [(s, x["t"], x["o"], x["h"], x["l"], x["c"], x["v"]) for x in b]
        tok = j.get("next_page_token")
        if not tok: return pd.DataFrame(out, columns=["s", "t", "o", "h", "l", "c", "v"])


BADC = set("ZTUILWBCGHMNPQRV4579")  # late, out-of-sequence, odd-lot, average-price... prints: they do not trigger stops or make bar highs/lows


def ticks(s, day, m):
    """Prices of the regular trades of one minute, in time order."""
    t0 = pd.Timestamp(et(day, f"{int(m) // 60:02d}:{int(m) % 60:02d}")); q = {"symbols": s, "start": t0.isoformat(), "end": (t0 + pd.Timedelta(seconds=59.999)).isoformat(), "feed": "sip", "limit": 10000}; out, tok = [], None
    while True:
        j = get("https://data.alpaca.markets/v2/stocks/trades", {**q, "asof": "-", **({"page_token": tok} if tok else {})})
        out += [x["p"] for x in (j.get("trades") or {}).get(s, []) if not BADC & set("".join(x.get("c") or []))]; tok = j.get("next_page_token")
        if not tok: return np.array(out, float)


def assets(): return [x for s in ("active", "inactive") for x in get("https://paper-api.alpaca.markets/v2/assets", {"status": s, "asset_class": "us_equity"})]


def splits(start, end):
    out, tok = [], None
    while True:
        j = get("https://data.alpaca.markets/v1/corporate-actions", {"types": "forward_split,reverse_split,unit_split", "start": start, "end": end, "limit": 1000, **({"page_token": tok} if tok else {})})
        for k, v in j["corporate_actions"].items(): out += [(x.get("symbol") or x.get("old_symbol"), x.get("ex_date") or x.get("effective_date")) for x in v]
        tok = j.get("next_page_token")
        if not tok: return pd.DataFrame(out, columns=["s", "d"]).assign(d=lambda x: pd.to_datetime(x.d))


def et(day, hm): return pd.Timestamp(f"{day:%Y-%m-%d} {hm}", tz="America/New_York").isoformat()


if __name__ == "__main__":
    import strategy as S
    D, END = sys.argv[1], sys.argv[2]; os.makedirs(D + "/open", exist_ok=True); os.makedirs(D + "/d", exist_ok=True); pool = ThreadPoolExecutor(10); f = D + "/assets.json"
    if not os.path.exists(f): json.dump(assets(), open(f, "w"))
    # Alpaca's asset list leaves out many delisted tickers (TWTR, SIVB...), but their prices exist: so ask for every possible 1-4 letter ticker
    import itertools, string
    named = {a["symbol"] for a in json.load(open(f)) if len(a["symbol"]) > 4 and S.is_stock(a)}
    syms = ["".join(x) for n in (1, 2, 3, 4) for x in itertools.product(string.ascii_uppercase, repeat=n)] + sorted(named)
    ch = lambda x, n: [x[i:i + n] for i in range(0, len(x), n)]; print(len(syms), "possible tickers", flush=True); f = D + "/liquid2.json"
    if not os.path.exists(f):
        m = pd.concat(pool.map(lambda c: bars(c, "1Month", "2015-11-01", END), ch(syms, 2500))); m.to_parquet(D + "/monthly.parquet")
        json.dump(sorted(m[(m.v >= 7e6) & (m.h >= 5)].s.unique()), open(f, "w"))
    liq = json.load(open(f)); print(len(liq), "ever liquid", flush=True)
    f = D + "/splits.parquet"
    if not os.path.exists(f): pd.concat(splits(f"{y}-01-01", f"{y}-12-31") for y in range(2015, 2027)).to_parquet(f)

    def dl(i, c):
        p = f"{D}/d/{i}.parquet"
        if not os.path.exists(p): bars(c, "1Day", "2015-11-20", END).to_parquet(p)
    list(pool.map(lambda x: dl(*x), enumerate(ch(liq, 60)))); print("daily done", flush=True)
