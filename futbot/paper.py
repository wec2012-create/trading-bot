"""Simulated futures paper account for the 40-market futures bot (no broker account needed). State: futbot_paper.json.
Each completed trading day (after the 5 pm ET settle): P&L = contracts x multiplier x prior close x that day's
(roll-filtered) return, plus T-bill interest on the balance. On each week's last trading day (Friday), it rebalances to
the bot's target in WHOLE contracts (micro contracts where they exist), paying 3 bp of notional traded.
python futbot/paper.py"""
import datetime as dt, json, os, sys
import numpy as np, pandas as pd, yfinance as yf
sys.path.insert(0, os.path.dirname(__file__))
import strategy as fs
from fetch import MARKETS

STATE, START = "futbot_paper.json", 1_000_000.0  # 40 markets in whole contracts needs ~$1M; at $100k most round to 0


def load_px():
    tk = {m[2]: s for s, m in MARKETS.items()}
    d = yf.download(list(tk), period="3y", interval="1d", auto_adjust=False, progress=False, threads=True)["Close"]
    d.index = pd.to_datetime(d.index).tz_localize(None).normalize()
    px = d.rename(columns=tk)[list(MARKETS)].sort_index()
    return px[px.index.dayofweek < 5].dropna(how="all")


def main(STATE=STATE, improved=False):
    now = pd.Timestamp.now(tz="UTC")
    px = load_px()
    px = px[[now >= d.tz_localize("UTC") + pd.Timedelta(hours=22, minutes=30) for d in px.index]]  # settled days only
    r, _ = fs.returns(px); w, _, _ = fs.target_weights(r, fs.forecast_improved if improved else None); vol = fs.vol(r)
    irx = yf.Ticker("^IRX").history(period="1mo")["Close"]; rf_d = float(irx.iloc[-1]) / 100 / 252
    S = json.load(open(STATE)) if os.path.exists(STATE) else {
        "start": f"{(now.tz_convert('America/New_York') + pd.Timedelta(days=1)).normalize():%Y-%m-%d}",
        "equity": START, "pos": {}, "last_day": None, "hist": {"dates": [], "equity": [], "es": []}, "trades": [], "es0": None}
    days = [d for d in px.index if f"{d:%Y-%m-%d}" >= S["start"] and (S["last_day"] is None or f"{d:%Y-%m-%d}" > S["last_day"])]
    for d in days:
        i = px.index.get_loc(d); prev = px.index[i - 1]
        pnl = sum(n * MARKETS[s][4] * px.at[prev, s] * (0 if np.isnan(r.at[d, s]) else r.at[d, s]) for s, n in S["pos"].items())
        S["equity"] += pnl + S["equity"] * rf_d
        last_of_week = d.dayofweek == 4 or (i + 1 < len(px.index) and px.index[i + 1].to_period("W") != d.to_period("W"))
        if last_of_week or not S["pos"]:  # weekly rebalance (and the first day: open the initial positions)
            new, cost = {}, 0.0
            for s in MARKETS:
                p = px.at[d, s]; tgt = w.at[d, s] if d in w.index else 0.0
                if not (p > 0) or np.isnan(tgt): continue
                old = S["pos"].get(s, 0)
                if improved and tgt and vol.at[d, s] > 0:  # only trade to the edge of the buffer around the target
                    b = fs.BUFFER / vol.at[d, s]; tgt = min(max(old * p * MARKETS[s][4] / S["equity"], tgt - b), tgt + b)
                n = int(round(tgt * S["equity"] / (p * MARKETS[s][4])))
                if n: new[s] = n
                if n != old:
                    cost += abs(n - old) * p * MARKETS[s][4] * fs.COST
                    S["trades"].insert(0, {"day": f"{d:%Y-%m-%d}", "symbol": MARKETS[s][3], "market": MARKETS[s][0],
                                           "side": "buy" if n > old else "sell", "qty": abs(n - old), "price": round(float(p), 6)})
            S["pos"] = new; S["equity"] -= cost; S["trades"] = S["trades"][:60]
            S["targets"] = {s: round(float(w.at[d, s]), 4) for s in MARKETS if d in w.index and abs(w.at[d, s]) > 1e-4}
            S["rebalanced"] = f"{d:%Y-%m-%d}"
        if S["es0"] is None: S["es0"] = float(px.at[d, "ES"])
        S["hist"]["dates"].append(f"{d:%Y-%m-%d}"); S["hist"]["equity"].append(round(S["equity"], 2))
        S["hist"]["es"].append(round(START * float(px.at[d, "ES"]) / S["es0"], 2)); S["last_day"] = f"{d:%Y-%m-%d}"
    last = px.index[-1]
    S["positions"] = [{"symbol": MARKETS[s][3], "market": MARKETS[s][0], "cls": MARKETS[s][1], "qty": n,
                       "notional": round(n * MARKETS[s][4] * float(px.at[last, s])),
                       "weight": round(n * MARKETS[s][4] * float(px.at[last, s]) / S["equity"], 4),
                       "target": S.get("targets", {}).get(s, 0)} for s, n in sorted(S["pos"].items())]
    S["updated"] = now.isoformat(timespec="seconds"); S["equity"] = round(S["equity"], 2)
    json.dump(S, open(STATE, "w"), indent=1)
    print(f"futures paper{' (improved)' if improved else ''}: equity ${S['equity']:,.2f}, {len(S['pos'])} positions, {len(days)} new day(s)")


if __name__ == "__main__":
    main("futbot_improved_paper.json", True) if "--improved" in sys.argv else main()
