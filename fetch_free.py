"""Free alternative to fetch.py: Yahoo Finance via yfinance.
Writes data/{SYM}.parquet (open, close: split-adjusted, NOT dividend-adjusted)
and data/dividends.csv (symbol, ex_date, amount) so backtest.py credits dividends.
python fetch_free.py [--start 2007-06-01]"""
import argparse, os
import pandas as pd
import yfinance as yf
from strategy import ALL_SYMBOLS

ap = argparse.ArgumentParser(); ap.add_argument("--start", default="2007-06-01")
start = ap.parse_args().start
os.makedirs("data", exist_ok=True)
divs = []
for s in ALL_SYMBOLS:
    df = yf.Ticker(s).history(start=start, auto_adjust=False, actions=True)
    if df.empty: raise SystemExit(f"no data for {s}")
    df.index = df.index.tz_localize(None).normalize()
    df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].to_parquet(f"data/{s}.parquet")
    d = df.loc[df["Dividends"] > 0, "Dividends"]
    divs += [(s, i.date(), v) for i, v in d.items()]
    print(f"{s}: {df.index[0]:%Y-%m-%d} -> {df.index[-1]:%Y-%m-%d}  {len(df)} bars, {len(d)} dividends")
pd.DataFrame(divs, columns=["symbol", "ex_date", "amount"]).to_csv("data/dividends.csv", index=False)
open("data/SOURCE", "w").write("yahoo")
