"""Free data for the carry bot (no keys):
  - perpetual futures daily candles and funding: Binance's public archive data.binance.vision (the live futures API is blocked
    in the US). Funding comes only in monthly files, published after the month ends.
  - funding for the days after the last monthly file: OKX's public API (same coins, same 8-hour schedule); replaced by Binance's
    numbers once its monthly file is out.
  - spot daily closes: Binance's public market-data mirror (same source as the other crypto bots)."""
import io, os, sys, zipfile
from concurrent.futures import ThreadPoolExecutor
import pandas as pd, requests

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fattail"))  # after carrybot/, which has its own strategy.py
import crypto as CR

ARC = "https://data.binance.vision/data/futures/um"


def _zip(url):
    for _ in range(3):
        try:
            r = requests.get(url, timeout=60)
            if r.status_code == 404: return None
            r.raise_for_status(); z = zipfile.ZipFile(io.BytesIO(r.content)); return z.read(z.namelist()[0]).decode()
        except requests.RequestException: continue
    raise RuntimeError(f"archive not reachable: {url}")


def _rows(txt):
    rows = [l.split(",") for l in txt.strip().splitlines()]
    return rows[1:] if rows and not rows[0][0].isdigit() else rows


def archive(coins, since, until):
    """-> (perp closes, mark-price highs, raw funding payments, last month with a funding file). Binance liquidates on the mark
    price (a fair price from spot markets), not the last trade, so a brief wick in the futures does not liquidate anyone."""
    months = pd.period_range(pd.Timestamp(since).to_period("M"), pd.Timestamp(until).to_period("M"), freq="M")
    last_full = pd.Timestamp(until).to_period("M") - 1; jobs = []
    for c in coins:
        s = c + "USDT"
        for m in months:
            jobs.append((c, "f", f"{ARC}/monthly/fundingRate/{s}/{s}-fundingRate-{m}.zip"))
            if m <= last_full: jobs += [(c, "k", f"{ARC}/monthly/klines/{s}/1d/{s}-1d-{m}.zip"), (c, "m", f"{ARC}/monthly/markPriceKlines/{s}/1d/{s}-1d-{m}.zip")]
        for d in pd.date_range(max(pd.Timestamp(since), (last_full + 1).start_time), pd.Timestamp(until)):
            jobs += [(c, "k", f"{ARC}/daily/klines/{s}/1d/{s}-1d-{d:%Y-%m-%d}.zip"), (c, "m", f"{ARC}/daily/markPriceKlines/{s}/1d/{s}-1d-{d:%Y-%m-%d}.zip")]
    with ThreadPoolExecutor(8) as ex: got = list(ex.map(lambda j: (j[0], j[1], _zip(j[2])), jobs))
    K, MK, F, fm = {}, {}, {}, None
    for c, kind, txt in got:
        if txt is None: continue
        for r in _rows(txt):
            t = pd.to_datetime(int(r[0]), unit="ms")
            if kind == "k": K.setdefault(c, {})[t.floor("D")] = float(r[4])
            elif kind == "m": MK.setdefault(c, {})[t.floor("D")] = float(r[2])
            else: F.setdefault(c, {})[t] = float(r[-1])
    for (c, kind, txt), j in zip(got, jobs):
        if kind == "f" and txt is not None and c == coins[0]: fm = max(fm, j[2][-11:-4]) if fm else j[2][-11:-4]
    close = pd.DataFrame({c: pd.Series(K[c]) for c in coins}).sort_index()
    high = pd.DataFrame({c: pd.Series(MK[c]) for c in coins}).sort_index().reindex(close.index)
    fund = pd.DataFrame({c: pd.Series(F.get(c, {}), dtype=float) for c in coins}).sort_index()
    return close, high, fund, fm


def okx_funding(coins, since):
    """Funding payments from OKX since `since` (its API keeps about 3 months)."""
    out = {}
    for c in coins:
        rows, after = [], ""
        for _ in range(10):
            r = requests.get("https://www.okx.com/api/v5/public/funding-rate-history", params={"instId": f"{c}-USDT-SWAP", "limit": 100, **({"after": after} if after else {})}, timeout=30)
            r.raise_for_status(); j = r.json().get("data", [])
            if not j: break
            rows += j; after = j[-1]["fundingTime"]
            if pd.to_datetime(int(after), unit="ms") < pd.Timestamp(since): break
        out[c] = pd.Series({pd.to_datetime(int(x["fundingTime"]), unit="ms"): float(x.get("realizedRate") or x["fundingRate"]) for x in rows}, dtype=float)
    return pd.DataFrame(out).sort_index()


def spot(coins, since):
    return pd.DataFrame({c: CR.fetch(c, since) for c in coins}).sort_index()


def tbill(since):
    return CR.tbill(since)
