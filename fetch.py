"""Fetch daily bars from Databento (ohlcv-1d) and cache to data/{symbol}.parquet."""
import argparse, os, sys
import pandas as pd
import databento as db

from strategy import ALL_SYMBOLS as SYMBOLS  # union of all strategies' tickers
DATASETS = ["ARCX.PILLAR", "XNYS.PILLAR", "EQUS.MINI", "DBEQ.BASIC"]
# NOTE: ETF prices are NOT adjusted for dividends. Optional data/dividends.csv
# (symbol, ex_date, amount) is applied by backtest.py when present.


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--confirm", action="store_true", help="actually download")
    a = ap.parse_args()
    key = os.environ.get("DATABENTO_API_KEY")
    if not key:
        sys.exit("ERROR: DATABENTO_API_KEY environment variable is not set. Set it and retry.")
    client = db.Historical(key)
    start = pd.Timestamp(a.start)
    ds = end = None
    for d in DATASETS:
        try:
            r = client.metadata.get_dataset_range(d)
        except Exception as e:
            print(f"{d}: range lookup failed ({e})"); continue
        s, e = pd.Timestamp(r["start"]), pd.Timestamp(r["end"])
        print(f"{d}: {s.date()} -> {e.date()}")
        if s.tz_localize(None) <= start:
            ds, end = d, r["end"]; break
    if ds is None:
        sys.exit("ERROR: no dataset covers the start date.")
    print(f"Chosen dataset: {ds} (range end {end})")
    kw = dict(dataset=ds, symbols=SYMBOLS, schema="ohlcv-1d", stype_in="raw_symbol",
              start=a.start, end=end)
    print(f"Estimated cost: ${client.metadata.get_cost(**kw):.4f} USD")
    if not a.confirm:
        print("Not downloading. Re-run with --confirm to download."); return
    df = client.timeseries.get_range(**kw).to_df()
    os.makedirs("data", exist_ok=True)
    for sym, g in df.groupby("symbol"):
        g = g[["open", "high", "low", "close", "volume"]]
        g.index = pd.to_datetime(g.index).tz_localize(None).normalize()
        g[~g.index.duplicated(keep="last")].sort_index().to_parquet(f"data/{sym}.parquet")
        print(f"saved data/{sym}.parquet ({len(g)} rows)")


if __name__ == "__main__":
    main()
