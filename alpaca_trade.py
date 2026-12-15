"""Rebalance an Alpaca PAPER account to the bot's target portfolio (bot_signal.py).

  python alpaca_trade.py                       # dry run: show account, targets and the orders it WOULD send
  python alpaca_trade.py --execute             # send the orders (market, day; queued for next open if closed)
  python alpaca_trade.py --only-if-rebalance-day --execute   # for scheduling: acts only after the close on\n                                                             # month-end and +5/+10/+15 trading days (BAA tranches)
Keys: env ALPACA_API_KEY / ALPACA_SECRET_KEY (paper keys from app.alpaca.markets -> Paper -> API Keys).
Paper-only: the client is hard-wired to paper=True; there is no live-trading switch."""
import argparse, csv, datetime as dt, math, os, sys
import pandas as pd
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.requests import GetCalendarRequest, MarketOrderRequest
import bot_signal as bs

MIN_CHG = 0.02  # same no-trade band as the backtest: skip changes under 2% of equity
RUN = {}  # what the scheduled run did, appended to etf_runs.csv (forward-test tracker; no account data)


def client():
    k, s = os.getenv("ALPACA_API_KEY"), os.getenv("ALPACA_SECRET_KEY")
    if not (k and s): sys.exit("Set ALPACA_API_KEY and ALPACA_SECRET_KEY (paper keys) and retry.")
    return TradingClient(k, s, paper=True)


def schedule_today(c):
    """(is_rebalance_day, is_month_end, session, reason) for the most recent COMPLETED trading session, so a
    late-running job (e.g. a delayed GitHub run after midnight) still acts on the right day. Rebalance days =
    month-end and 5/10/15 trading days after it (BAA tranche refreshes), from Alpaca's market calendar."""
    if c.get_clock().is_open: return False, False, None, "market still open: run after the close"
    now = dt.datetime.now(dt.timezone.utc); today = dt.date.today()
    cal = c.get_calendar(GetCalendarRequest(start=today - dt.timedelta(days=45), end=today + dt.timedelta(days=10)))
    closed = [x.date for x in cal if pd.Timestamp(x.close).tz_localize("America/New_York") <= now] \
        if pd.Timestamp(cal[0].close).tzinfo is None else [x.date for x in cal if x.close <= now]
    if not closed: return False, False, None, "no completed session found"
    days = [x.date for x in cal]; session = closed[-1]; i = days.index(session)
    if (today - session).days > 3: return False, False, session, f"last session {session} is too old to act on"
    me = [j for j in range(len(days) - 1) if days[j].month != days[j + 1].month]
    is_me = i in me; hit = [i - j for j in me if (i - j) in bs.OFFSETS]
    why = f"session {session}: " + (f"rebalance day (month-end +{hit[0]} trading days)" if hit else "no tranche refreshes")
    return bool(hit), is_me, session, why


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--only-if-rebalance-day", "--only-if-month-end", dest="sched", action="store_true")
    a = ap.parse_args(); c = client(); is_me = False; session = None
    if a.sched:
        ok, is_me, session, why = schedule_today(c); print("Schedule check:", why)
        RUN.update(session=session, rebalance=ok)
        if not ok: return
    sig = bs.load_signals(); asof = sig.index[-1]
    if session is not None and asof.date() != session:
        sys.exit(f"Price data ends {asof:%Y-%m-%d} but the session to trade is {session}. Run fetch_free.py first.")
    if (pd.Timestamp.today().normalize() - asof).days > 4:
        sys.exit(f"Price data is stale (last close {asof:%Y-%m-%d}). Run fetch_free.py first.")
    if a.execute:  # never stack a second set of orders on top of ones still waiting to fill (e.g. a re-run after the close)
        from alpaca.trading.requests import GetOrdersRequest
        from alpaca.trading.enums import QueryOrderStatus
        pend = c.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN))
        if pend:
            print(f"{len(pend)} orders from an earlier run are still pending ({', '.join(o.symbol for o in pend)}): not trading again.")
            RUN["sent"] = 0; RUN["failed"] = 0; return
    tgt = {k: v for k, v in bs.targets(sig, asof, is_me).items() if k != bs.BORROW}
    acct = c.get_account(); eq = float(acct.equity)
    pos = {p.symbol: float(p.qty) for p in c.get_all_positions()}
    px = {s: float(pd.read_parquet(f"data/{s}.parquet")["close"].iloc[-1]) for s in set(tgt) | set(pos)
          if os.path.exists(f"data/{s}.parquet")}
    print(f"Paper account {acct.account_number}: equity ${eq:,.2f}, cash ${float(acct.cash):,.2f}, "
          f"buying power ${float(acct.buying_power):,.2f}\nSignal as of {asof:%Y-%m-%d} close:")
    orders = []
    for s in sorted(set(tgt) | set(pos)):
        if s not in px: print(f"  {s}: no price data, skipped"); continue
        cur, want = pos.get(s, 0.0), tgt.get(s, 0.0)
        q = 0.0 if want == 0 else math.floor(want * eq / px[s])
        dq = q - cur; chg = abs(dq) * px[s] / eq
        print(f"  {s:<5} now {cur * px[s] / eq:6.1%}  target {want:6.1%}  -> {dq:+,.0f} sh")
        if dq and (chg >= MIN_CHG or q == 0): orders.append((s, dq, px[s]))
    orders.sort(key=lambda o: o[1])  # sells first, freeing cash for buys
    RUN["sent"] = 0; RUN["failed"] = 0
    if not orders: print("No trades needed."); return
    print(("SENDING" if a.execute else "DRY RUN, would send") + f" {len(orders)} orders:")
    os.makedirs("logs", exist_ok=True); new = not os.path.exists("logs/trades.csv")
    with open("logs/trades.csv", "a", newline="") as f:
        w = csv.writer(f)
        if new: w.writerow(["time", "symbol", "side", "qty", "ref_price", "status", "order_id"])
        for s, dq, p in orders:
            side = OrderSide.BUY if dq > 0 else OrderSide.SELL
            print(f"  {side.value.upper():4} {abs(dq):,.4g} {s} (~${abs(dq) * p:,.0f})")
            if not a.execute: continue
            try:
                o = c.submit_order(MarketOrderRequest(symbol=s, qty=abs(dq), side=side, time_in_force=TimeInForce.DAY))
                w.writerow([dt.datetime.now().isoformat(timespec="seconds"), s, side.value, abs(dq), p, o.status, o.id])
                RUN["sent"] += 1
            except Exception as ex:
                RUN["failed"] += 1
                print(f"    FAILED: {ex}"); w.writerow([dt.datetime.now().isoformat(timespec="seconds"), s, side.value, abs(dq), p, f"error: {ex}", ""])
    if not a.execute: print("Nothing sent. Re-run with --execute to place these paper orders.")


def log_run(status):
    """One row per scheduled run, so the site can spot missed or failed days."""
    new = not os.path.exists("etf_runs.csv")
    with open("etf_runs.csv", "a", newline="") as f:
        w = csv.writer(f)
        if new: w.writerow(["session", "run_utc", "rebalance_day", "orders_sent", "orders_failed", "status"])
        w.writerow([RUN.get("session") or dt.date.today(), dt.datetime.now(dt.timezone.utc).isoformat(timespec="minutes"),
                    int(bool(RUN.get("rebalance"))), RUN.get("sent", 0), RUN.get("failed", 0), status])


if __name__ == "__main__":
    scheduled = "--execute" in sys.argv and any(x.startswith("--only-if") for x in sys.argv)
    try:
        main(); status = "ok" if not RUN.get("failed") else "order errors"
    except SystemExit as e:
        status = "ok" if e.code in (None, 0) else f"error: {e.code}"[:120]; raise
    except Exception as e:
        status = f"error: {e!r}"[:120]; raise
    finally:
        if scheduled: log_run(status.replace(",", ";"))
