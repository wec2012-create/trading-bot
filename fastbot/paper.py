"""Simulated $100,000 paper accounts for the fast strategies (no exchange account; state in fast_paper.json).
Every run replays all completed hours since the last one with the backtest's own engine, so late or missed runs change nothing.
"gross" is the same account with no trading costs. A new account starts in cash at the latest hour. python fastbot/paper.py
--improved: the improved EMA bot instead (state in fast_improved_paper.json)."""
import json, os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import strategies as S

F, CASH, KEEP = "fast_paper.json", 100_000.0, 40


def update(st, H, start=None, rules=None):
    end = min(d.index[-1] for d in H.values()); closes = pd.DataFrame({c: d["Close"] for c, d in H.items()}).loc[:end].ffill(); opens = pd.DataFrame({c: d["Open"] for c, d in H.items()}).reindex(closes.index)
    for k in rules or S.RULE:
        s0 = pd.Timestamp(start) if start else end
        a = st.get(k) or {"start": f"{s0:%Y-%m-%d}", "last": f"{s0:%Y-%m-%d %H:%M}", "cash": CASH, "pos": {}, "gross": {"cash": CASH, "pos": {}}, "btc0": float(closes.BTC.asof(s0)),
                          "n": 0, "trades": [], "hist": {"dates": [f"{s0:%Y-%m-%d}"], "equity": [CASH], "gross": [CASH], "btc": [CASH]}}
        hrs = closes.index[closes.index > pd.Timestamp(a["last"])]; t = rules[k](H) if rules else S.targets(k, H)

        def log(h, c, side, v, p):
            a["n"] += 1; a["trades"] = (a["trades"] + [{"t": f"{h:%Y-%m-%d %H:%M}", "side": side, "coin": c, "value": round(v, 2), "price": p}])[-KEEP:]
        if len(hrs):
            e = S.run(a, hrs, opens.loc[hrs], closes.loc[hrs], t, S.COST, log); g = S.run(a["gross"], hrs, opens.loc[hrs], closes.loc[hrs], t, 0.0); h = a["hist"]
            for d, i in pd.Series(range(len(hrs)), hrs).groupby(hrs.normalize()).last().items():  # one point per UTC day
                row = {"equity": round(float(e.iloc[i]), 2), "gross": round(float(g.iloc[i]), 2), "btc": round(float(CASH * closes.BTC[hrs[i]] / a["btc0"]), 2)}
                if h["dates"][-1] == f"{d:%Y-%m-%d}" and len(h["dates"]) > 1: [h[x].__setitem__(-1, v) for x, v in row.items()]
                else: h["dates"].append(f"{d:%Y-%m-%d}"); [h[x].append(v) for x, v in row.items()]
            a["last"] = f"{hrs[-1]:%Y-%m-%d %H:%M}"
        a["price"] = {c: float(closes[c].iloc[-1]) for c in a["pos"]}; a["updated"] = pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"); st[k] = a
    return st


if __name__ == "__main__":
    imp = "--improved" in sys.argv; F = "fast_improved_paper.json" if imp else F
    st = json.load(open(F)) if os.path.exists(F) else {}
    since = min([pd.Timestamp(a["last"]) for a in st.values()] + [pd.Timestamp.now(tz="UTC").tz_localize(None)]) - pd.Timedelta(days=300 if imp else 100)  # long enough for every indicator
    update(st, {c: S.fetch(c, since.floor("4h")) for c in S.COINS}, rules={"ema": S.improved} if imp else None)
    for k, a in st.items(): print(f"{k:11} ${a['hist']['equity'][-1]:,.2f} (before costs ${a['hist']['gross'][-1]:,.2f}) holding {list(a['pos']) or 'cash'} | {a['n']} trades | last hour {a['last']} UTC")
    json.dump(st, open(F + ".tmp", "w"), indent=1); os.replace(F + ".tmp", F)
