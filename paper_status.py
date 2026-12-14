"""Snapshot the Alpaca PAPER account into site/paper.json for the dashboard (keys never reach the page).
python paper_status.py   (scheduled every 15 min on weekdays)"""
import datetime as dt, json, os
import pandas as pd
from alpaca.trading.enums import QueryOrderStatus
from alpaca.trading.requests import GetOrdersRequest, GetPortfolioHistoryRequest
from alpaca_trade import client
import bot_signal as bs

c = client(); a = c.get_account()
f = lambda x: None if x is None else round(float(x), 2)
out = {"updated": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
       "account": {"number": a.account_number, "equity": f(a.equity), "last_equity": f(a.last_equity),
                   "cash": f(a.cash), "buying_power": f(a.buying_power), "status": str(a.status.value)}}

# Daily equity history (drop days before the account was funded) + today's live equity
h = c.get_portfolio_history(GetPortfolioHistoryRequest(period="1A", timeframe="1D"))
hist = {dt.datetime.fromtimestamp(t, dt.timezone.utc).date(): float(e) for t, e in zip(h.timestamp, h.equity) if e}
hist[dt.date.today()] = float(a.equity)
d = sorted(hist); out["hist"] = {"dates": [str(x) for x in d], "equity": [round(hist[x], 2) for x in d]}

# SPY benchmark over the same dates (last daily close available), same starting value
spy = pd.read_parquet("data/SPY.parquet")["close"]; spy.index = pd.to_datetime(spy.index).date
s = pd.Series(spy).reindex(d, method="ffill").bfill()
out["spy"] = [round(float(v / s.iloc[0] * hist[d[0]]), 2) for v in s]

pos = c.get_all_positions(); eq = float(a.equity)
out["positions"] = [{"symbol": p.symbol, "qty": float(p.qty), "avg": f(p.avg_entry_price), "price": f(p.current_price),
                     "value": f(p.market_value), "weight": round(float(p.market_value) / eq, 4), "pl": f(p.unrealized_pl),
                     "plpc": round(float(p.unrealized_plpc), 4), "day": round(float(p.change_today or 0), 4)} for p in pos]
try:
    sig = bs.load_signals(); out["targets"] = {k: round(v, 4) for k, v in bs.targets(sig, sig.index[-1]).items()}
except Exception as ex:
    out["targets"] = {}; print("targets skipped:", ex)
o = c.get_orders(GetOrdersRequest(status=QueryOrderStatus.ALL, limit=15))
out["orders"] = [{"time": (x.filled_at or x.submitted_at).isoformat(timespec="minutes"), "symbol": x.symbol,
                  "side": x.side.value, "qty": float(x.qty or 0), "filled": float(x.filled_qty or 0),
                  "price": f(x.filled_avg_price), "status": x.status.value} for x in o]
# Every closed order since the account started (forward-test tracker: fill prices vs. the backtest's next-open fills)
t0 = dt.datetime.combine(d[0] - dt.timedelta(days=1), dt.time(), dt.timezone.utc)
co = c.get_orders(GetOrdersRequest(status=QueryOrderStatus.CLOSED, after=t0, limit=500))
ny = lambda t: pd.Timestamp(t).tz_convert("America/New_York").date().isoformat()
out["fills"] = [{"date": ny(x.filled_at), "symbol": x.symbol, "side": x.side.value, "qty": float(x.filled_qty),
                 "price": f(x.filled_avg_price)} for x in co if x.filled_at and float(x.filled_qty or 0) > 0]
out["unfilled"] = [{"date": ny(x.submitted_at), "symbol": x.symbol, "status": x.status.value}
                   for x in co if not float(x.filled_qty or 0) and x.status.value in ("rejected", "expired", "canceled")]
os.makedirs("site", exist_ok=True)
json.dump(out, open("site/paper.json.tmp", "w")); os.replace("site/paper.json.tmp", "site/paper.json")
print(f"paper.json: equity ${eq:,.2f}, {len(pos)} positions, {len(o)} orders")
