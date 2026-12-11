# Trend-following ETF bot + backtester

Monthly inverse-vol weighted trend strategy (close > SMA200) over SPY EFA IEF TLT GLD VNQ, capped at 35% each, remainder in SHY.

## Setup
    pip install databento pandas numpy pyarrow matplotlib   # matplotlib optional
    set DATABENTO_API_KEY=...

## Usage
    python fetch.py --start 2018-06-01            # prints dataset, range, USD cost; exits
    python fetch.py --start 2018-06-01 --confirm  # downloads to data/{symbol}.parquet
    python backtest.py                            # real cached data
    python backtest.py --synthetic                # GBM test data
Outputs: equity.csv, equity.png (if matplotlib is installed).

Notes: signals use month-end close, trades fill at next open, 2 bp slippage per side (5 bp EFA/VNQ), trades under 2% weight change skipped.
Prices are not dividend-adjusted; optionally supply data/dividends.csv (symbol,ex_date,amount), credited as cash in the backtest.

Past performance does not guarantee 10% a year (or any return). This is not investment advice.
