"""Simulated crypto paper account (no exchange account needed). State lives in crypto_paper.json.
  python cryptobot/paper.py --trade   once per UTC day: apply the bot's rules at current prices, then mark
  python cryptobot/paper.py --mark    only revalue at current prices (no trades)
Fills at Yahoo's latest BTC-USD / ETH-USD price, minus 0.25% cost per dollar traded. Cash earns 0."""
import argparse, datetime as dt, json, os, sys
import pandas as pd, yfinance as yf
sys.path.insert(0, os.path.dirname(__file__))
import strategy as cs

STATE, START_CASH = "crypto_paper.json", 100_000.0


def prices():
    """Completed daily closes (UTC days) and the latest price for each coin."""
    today = pd.Timestamp(dt.datetime.now(dt.timezone.utc).date())
    close, last = {}, {}
    for c, tk in cs.COINS.items():
        h = yf.Ticker(tk).history(period="400d")["Close"].dropna()
        h.index = h.index.tz_localize(None).normalize()
        last[c] = float(h.iloc[-1]); close[c] = h[h.index < today]
    return pd.DataFrame(close).dropna(), last, today


def main():
    ap = argparse.ArgumentParser(); g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--trade", action="store_true"); g.add_argument("--mark", action="store_true")
    a = ap.parse_args()
    px, last, today = prices(); day = f"{today:%Y-%m-%d}"
    S = json.load(open(STATE)) if os.path.exists(STATE) else {
        "start": day, "cash": START_CASH, "pos": {c: 0.0 for c in cs.COINS}, "btc0": last["BTC"],
        "hist": {"dates": [], "equity": [], "btc": []}, "trades": [], "last_trade_day": None}
    eq = lambda: S["cash"] + sum(S["pos"][c] * last[c] for c in cs.COINS)
    tgt = {c: round(float(v), 4) for c, v in cs.target_weights(px).iloc[-1].items()}
    S["targets"], S["signal_date"] = tgt, f"{px.index[-1]:%Y-%m-%d}"
    if a.trade and S["last_trade_day"] != day:
        E = eq()
        for c in sorted(cs.COINS, key=lambda c: tgt[c] - S["pos"][c] * last[c] / E):  # sells first
            cur = S["pos"][c] * last[c] / E
            if abs(tgt[c] - cur) > cs.BAND or (tgt[c] == 0 and S["pos"][c] > 0):
                dq = tgt[c] * E / last[c] - S["pos"][c]; usd = dq * last[c]
                S["pos"][c] += dq; S["cash"] -= usd + abs(usd) * cs.COST
                S["trades"].insert(0, {"time": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "symbol": c,
                                       "side": "buy" if dq > 0 else "sell", "qty": round(abs(dq), 6), "price": last[c],
                                       "fee": round(abs(usd) * cs.COST, 2)})
                print(f"{'BUY ' if dq > 0 else 'SELL'} {abs(dq):.6f} {c} @ ${last[c]:,.2f} (${abs(usd):,.0f})")
        S["last_trade_day"] = day; S["trades"] = S["trades"][:50]
    h = S["hist"]; E = round(eq(), 2); b = round(START_CASH * last["BTC"] / S["btc0"], 2)
    if h["dates"] and h["dates"][-1] == day: h["equity"][-1], h["btc"][-1] = E, b
    else: h["dates"].append(day); h["equity"].append(E); h["btc"].append(b)
    S["last"] = last; S["updated"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    json.dump(S, open(STATE, "w"), indent=1)
    print(f"equity ${E:,.2f}  cash ${S['cash']:,.2f}  targets {tgt}  positions {S['pos']}")


if __name__ == "__main__":
    main()
