"""Simulated paper accounts for the three best prop-firm strategies (no broker account: state lives in prop_paper.json).
Each is its own FTMO-style $100,000 challenge: pass at +10%, fail at -10% from the start or a -5% day.
Sized like the backtest's challenge test (10%/yr volatility). Trades at the daily close (as the strategies are
published: a market-on-close order), 5 bp per side + 3%/yr financing while holding, like the backtest.
Processes every completed session since the last run, so a missed run catches up. python propbot/paper.py"""
import json, os, sys
import pandas as pd, yfinance as yf
sys.path.insert(0, os.path.dirname(__file__))
import strategies as S

BOTS = ["rsi2", "d7", "crsi"]
START, CASH, TARGET, MAXLOSS, DAYLOSS = "2026-12-14", 100_000.0, 0.10, 0.10, 0.05
F = "prop_paper.json"

d = yf.Ticker("SPY").history(period="2y", auto_adjust=True)[["Open", "High", "Low", "Close"]].dropna()
d.index = d.index.tz_localize(None).normalize()
now = pd.Timestamp.now(tz="America/New_York")
d = d.loc[:now.normalize().tz_localize(None) - pd.Timedelta(days=0 if now.hour >= 16 else 1)]  # completed sessions only
sig = S.swing_all(d)
c = d["Close"]; r2 = S.rsi(c, 2); sma200 = c.rolling(200).mean()

st = json.load(open(F)) if os.path.exists(F) else {}
lev = json.load(open("prop_stats.json"))["s"] if os.path.exists("prop_stats.json") else {}
for k in BOTS:
    a = st.get(k) or {"start": START, "lev": round(lev.get(k, {}).get("chal", {}).get("lev", 1.0), 2), "equity": CASH,
                      "units": 0.0, "entry": None, "entry_date": None, "last": START, "status": "in challenge", "status_date": None,
                      "hist": {"dates": [START], "equity": [CASH]}, "trades": []}
    pos = sig[k][2]  # 1 = hold SPY after that day's close
    for day in [x for x in c.index if x > pd.Timestamp(a["last"])]:
        px = float(c[day]); prev = float(c[c.index < day].iloc[-1]); eq0 = a["equity"]
        if a["units"]:
            a["equity"] += a["units"] * (px - prev) - a["units"] * prev * S.FIN / 252  # mark to market + financing
        want = bool(pos.get(day, 0))
        if want and not a["units"]:  # buy at the close
            a["units"] = a["lev"] * a["equity"] / px; a["equity"] -= a["units"] * px * S.SC
            a["entry"], a["entry_date"] = px, f"{day:%Y-%m-%d}"
        elif not want and a["units"]:  # sell at the close
            a["equity"] -= a["units"] * px * S.SC
            a["trades"].append({"in": a["entry_date"], "out": f"{day:%Y-%m-%d}", "entry": round(a["entry"], 2), "exit": round(px, 2),
                                "ret": round(px / a["entry"] - 1, 5), "pnl": round(a["units"] * (px - a["entry"]), 2)})
            a["units"], a["entry"], a["entry_date"] = 0.0, None, None
        a["last"] = f"{day:%Y-%m-%d}"; a["hist"]["dates"].append(a["last"]); a["hist"]["equity"].append(round(a["equity"], 2))
        if a["status"] == "in challenge":  # challenge rules (checked on closing balances)
            if a["equity"] <= eq0 * (1 - DAYLOSS): a["status"], a["status_date"] = "failed: lost 5% in a day", a["last"]
            elif a["equity"] <= CASH * (1 - MAXLOSS): a["status"], a["status_date"] = "failed: down 10%", a["last"]
            elif a["equity"] >= CASH * (1 + TARGET): a["status"], a["status_date"] = "passed", a["last"]
    last = c.index[-1]
    a["now"] = {"date": f"{last:%Y-%m-%d}", "close": round(float(c[last]), 2), "rsi2": round(float(r2[last]), 1),
                "sma200": round(float(sma200[last]), 2), "low7": round(float(c.rolling(7).min()[last]), 2),
                "high7": round(float(c.rolling(7).max()[last]), 2), "crsi": round(float(r2[last] + r2.shift(1)[last]), 1),
                "sma5": round(float(c.rolling(5).mean()[last]), 2)}
    a["updated"] = pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")
    st[k] = a
    print(f"{k:5} {a['status']:22} equity ${a['equity']:,.0f} {'IN SPY since ' + a['entry_date'] if a['units'] else 'flat'} "
          f"| {len(a['trades'])} trades | last {a['last']}")
json.dump(st, open(F + ".tmp", "w"), indent=1); os.replace(F + ".tmp", F)
