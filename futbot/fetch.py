"""Download daily continuous front-month futures closes from Yahoo Finance (free) into data/fut/.
Caveat: Yahoo's continuous series are NOT roll-adjusted; roll-day jumps are filtered in futbot/strategy.py.
python futbot/fetch.py"""
import os
import pandas as pd
import yfinance as yf

# symbol: (name, asset class, Yahoo ticker, micro contract, micro multiplier)
MARKETS = {
    "ES": ("S&P 500", "equity", "ES=F", "MES", 5), "NQ": ("Nasdaq-100", "equity", "NQ=F", "MNQ", 2),
    "YM": ("Dow", "equity", "YM=F", "MYM", 0.5), "RTY": ("Russell 2000", "equity", "RTY=F", "M2K", 5),
    "ZT": ("2Y T-Note", "rates", "ZT=F", "ZT", 2000), "ZF": ("5Y T-Note", "rates", "ZF=F", "ZF", 1000),
    "ZN": ("10Y T-Note", "rates", "ZN=F", "ZN", 1000), "ZB": ("30Y T-Bond", "rates", "ZB=F", "ZB", 1000),
    "GC": ("Gold", "metals", "GC=F", "MGC", 10), "SI": ("Silver", "metals", "SI=F", "SIL", 1000),
    "HG": ("Copper", "metals", "HG=F", "MHG", 2500), "CL": ("Crude oil", "energy", "CL=F", "MCL", 100),
    "ZC": ("Corn", "ags", "ZC=F", "XC", 10), "ZW": ("Wheat", "ags", "ZW=F", "XW", 10),
    "ZS": ("Soybeans", "ags", "ZS=F", "XK", 10),
    "6E": ("Euro FX", "fx", "6E=F", "M6E", 12500), "6J": ("Japanese yen", "fx", "6J=F", "6J", 12500000),
    "6B": ("British pound", "fx", "6B=F", "M6B", 6250), "6A": ("Australian dollar", "fx", "6A=F", "M6A", 10000),
    "6C": ("Canadian dollar", "fx", "6C=F", "MCD", 10000),
    # added for the v2 bot: every other liquid US-listed future Yahoo carries (rule fixed before testing: take them all)
    "NKD": ("Nikkei 225 (USD)", "equity", "NKD=F", "NKD", 5),
    "NG": ("Natural gas", "energy", "NG=F", "QG", 2500), "HO": ("Heating oil", "energy", "HO=F", "HO", 42000),
    "RB": ("Gasoline", "energy", "RB=F", "RB", 42000), "BZ": ("Brent crude", "energy", "BZ=F", "BZ", 1000),
    "PL": ("Platinum", "metals", "PL=F", "PL", 50), "PA": ("Palladium", "metals", "PA=F", "PA", 100),
    "ZL": ("Soybean oil", "ags", "ZL=F", "ZL", 600), "ZM": ("Soybean meal", "ags", "ZM=F", "ZM", 100),
    "KE": ("KC wheat", "ags", "KE=F", "KE", 50), "LE": ("Live cattle", "ags", "LE=F", "LE", 400),
    "HE": ("Lean hogs", "ags", "HE=F", "HE", 400), "GF": ("Feeder cattle", "ags", "GF=F", "GF", 500),
    "KC": ("Coffee", "ags", "KC=F", "KC", 375), "SB": ("Sugar", "ags", "SB=F", "SB", 1120),
    "CC": ("Cocoa", "ags", "CC=F", "CC", 10), "CT": ("Cotton", "ags", "CT=F", "CT", 500),
    "6S": ("Swiss franc", "fx", "6S=F", "6S", 125000), "6N": ("New Zealand dollar", "fx", "6N=F", "6N", 100000),
    "6M": ("Mexican peso", "fx", "6M=F", "6M", 500000),
}

if __name__ == "__main__":
    os.makedirs("data/fut", exist_ok=True)
    for s, (name, cls, tk, *_ ) in MARKETS.items():
        df = yf.Ticker(tk).history(period="max", auto_adjust=False)
        if df.empty: print(f"{s}: NO DATA"); continue
        df.index = df.index.tz_localize(None).normalize()
        df = df[["Close"]].rename(columns={"Close": "close"}); df = df[df.close > 0]
        df.to_parquet(f"data/fut/{s}.parquet")
        print(f"{s:4} {name:18} {df.index[0]:%Y-%m-%d} -> {df.index[-1]:%Y-%m-%d} {len(df)} bars")
