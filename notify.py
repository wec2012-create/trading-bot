"""Phone alerts for the bots, sent with ntfy (https://ntfy.sh): one alert per trade; for bots that rebalance a whole portfolio at once
(futures, strategy library, ETF) and for stocks in play (a day's trades are replayed together after the close), one alert per batch.
Also: prop-challenge pass/fail, and ETF order failures.
python notify.py            reads every bot's state file, sends what is new, remembers it in notify_seen.json
Needs NTFY_TOPIC (a GitHub secret: the private topic name the phone app subscribes to). Without it, nothing is sent.
notify_seen.json holds only short hashes of what was already sent, so no trade details are added to the repo.
The first run (no notify_seen.json yet) marks everything that exists as seen and sends one "alerts are on" message."""
import csv, hashlib, json, os, sys, time
import requests

SEEN, SITE, MAX = "notify_seen.json", "https://wec2012-create.github.io/trading-bot/", 40
FAST = {"ema": "EMA crossover", "supertrend": "Supertrend", "donchian": "Donchian breakout", "macd": "MACD (4-hour)", "rsi2h": "RSI(2) on 2-hour candles", "bollinger": "Bollinger Band bounce"}
LIB = {"gem": "Dual Momentum (GEM)", "hfea": "Hedgefundie's Excellent Adventure", "lrr": "Leverage for the Long Run", "permanent": "Permanent Portfolio", "allweather": "All Weather",
       "halloween": "Sell in May (Halloween)", "shortvol": "Short volatility", "putwrite": "Put-writing", "pairs": "Pairs trading: Coke vs Pepsi", "yieldcurve": "Yield-curve recession signal",
       "smallvalue": "Small-cap value", "overnight": "The overnight effect", "vaa": "Vigilant Asset Allocation", "sig9": "9Sig", "volman": "Volatility-managed stocks",
       "gtaa": "Faber GTAA 5", "sector": "Sector momentum", "adm": "Accelerating Dual Momentum", "haa": "Hybrid Asset Allocation",
       "aaa": "Adaptive Asset Allocation", "ibs": "IBS mean reversion (QQQ)", "tom": "Turn of the month", "paired": "Paired switching",
       "double7": "Double 7s", "tltme": "Treasury month-end"}
PROP = {"rsi2": "RSI(2)", "d7": "Double 7s", "crsi": "Cumulative RSI"}


def load(f):
    try: return json.load(open(f))
    except (OSError, ValueError): return None


def usd(v, sign=False):
    s = f"${abs(v):,.2f}" if abs(v) < 1000 else f"${abs(v):,.0f}"
    return ("−" if v < 0 else "+" if sign and v > 0 else "") + s


def num(v): return f"{v:,.0f}" if abs(v) >= 1e5 else f"{v:,.6g}"


def px(v): return "$" + num(v) if abs(v) < 100 else usd(v)


def events():
    """(sort key, id, title, message, tags) for everything the bots have recorded."""
    E = []
    add = lambda key, i, title, msg, tag="": E.append((str(key), i, title, msg, tag))
    c = load("crypto_paper.json")
    if c:
        eq = c["cash"] + sum(q * c.get("last", {}).get(s, 0) for s, q in c.get("pos", {}).items())
        for t in c.get("trades", []):
            add(t["time"], f"crypto|{t['time']}|{t['symbol']}|{t['side']}", f"Crypto bot: {t['side'].upper()} {t['symbol']}",
                f"{t['side'].capitalize()} {num(t['qty'])} {t['symbol']} at {px(t['price'])} = {usd(t['qty'] * t['price'])} (fee {usd(t['fee'])}).\nAccount now about {usd(eq)}.", "moneybag")
    for f, pre in (("fast_paper.json", ""), ("fast_improved_paper.json", "Improved ")):
        for k, a in (load(f) or {}).items():
            n = pre + FAST.get(k, k)
            for t in a.get("trades", []):
                add(t["t"], f"{f}|{k}|{t['t']}|{t['coin']}|{t['side']}", f"{n}: {t['side'].upper()} {t['coin']}",
                    f"{t['side'].capitalize()} {usd(t['value'])} of {t['coin']} at {px(t['price'])} ({t['t']} UTC).\nAccount now {usd(a['hist']['equity'][-1]) if a.get('hist', {}).get('equity') else 'n/a'}.", "zap")
    for f, n in (("futbot_paper.json", "Futures bot"), ("futbot_improved_paper.json", "Improved futures bot")):
        a = load(f)
        if not a: continue
        by = {}
        for t in a.get("trades", []): by.setdefault(t["day"], []).append(t)
        for d, ts in by.items():
            lines = [f"{t['side'].capitalize()} {t['qty']} {t['symbol']} ({t['market']}) at {num(t['price'])}" for t in ts]
            add(d + "T21", f"{f}|{d}|{len(ts)}", f"{n}: rebalanced, {len(ts)} orders", "\n".join(lines) + f"\nAccount now {usd(a['equity'])}.", "arrows_counterclockwise")
    for k, a in (load("library_paper.json") or {}).items():
        by = {}
        for t in a.get("trades", []): by.setdefault(t["date"], []).append(t)
        for d, ts in by.items():
            lines = [f"{t['side'].capitalize()} {usd(t['value'])} of {t['symbol']} at {usd(t['price'])}" + (f" ({t['why']})" if t.get("why") else "") for t in ts]
            add(d + "T21", f"lib|{k}|{d}|{len(ts)}", f"Library, {LIB.get(k, k)}: {len(ts)} trade{'s' * (len(ts) > 1)}", "\n".join(lines) + f"\nAccount now {usd(a['hist']['equity'][-1])}." if a.get("hist", {}).get("equity") else "\n".join(lines), "books")
    for k, a in (load("prop_paper.json") or {}).items():
        n = f"Prop bot {PROP.get(k, k)}"
        if a.get("entry_date"):
            add(a["entry_date"] + "T21", f"prop|{k}|in|{a['entry_date']}", f"{n}: BUY SPY", f"Bought SPY at the close, {a['entry']:.2f}, with {a['lev']}x size.\nAccount {usd(a['equity'])}, {a['status']}.", "moneybag")
        for t in a.get("trades", []):
            add(t["in"] + "T21", f"prop|{k}|in|{t['in']}", f"{n}: BUY SPY", f"Bought SPY at the close, {t['entry']:.2f}, with {a['lev']}x size.", "moneybag")
            add(t["out"] + "T21", f"prop|{k}|out|{t['out']}", f"{n}: SELL SPY, {usd(t['pnl'], True)}", f"Sold SPY at {t['exit']:.2f} (bought {t['in']} at {t['entry']:.2f}): {t['ret'] * 100:+.2f}%, {usd(t['pnl'], True)}.\nAccount {usd(a['equity'])}, {a['status']}.", "chart_with_upwards_trend" if t["pnl"] > 0 else "chart_with_downwards_trend")
        if a.get("status") != "in challenge" and a.get("status_date"):
            add(a["status_date"] + "T22", f"prop|{k}|status|{a['status']}", f"{n}: challenge {a['status'].split(':')[0]}", f"The simulated prop challenge ended on {a['status_date']}: {a['status']}.\nAccount {usd(a['equity'])}.", "trophy" if a["status"] == "passed" else "x")
    o = load("orb_paper.json")
    for d in (o or {}).get("days", []):
        if "pnl" in d:
            add(d["day"] + "T20", f"orb|{d['day']}", f"Nasdaq opening-range: {'LONG' if d.get('side', 0) > 0 else 'SHORT'} 1 MNQ, {usd(d['pnl'], True)}",
                f"{d['day']}: {'bought' if d.get('side', 0) > 0 else 'sold'} at {d.get('entry')}, stop {d.get('stop')}, out at {d.get('exit')} ({d.get('why')}): {usd(d['pnl'], True)}.\nAccount {usd(o['equity'])}.", "chart_with_upwards_trend" if d["pnl"] > 0 else "chart_with_downwards_trend")
    s = load("sip_paper.json")
    for d in (s or {}).get("days", []):
        f = [x for x in d["orders"] if "n" in x]
        if not f: continue
        lines = [f"{x['s']} {'long' if x['side'] > 0 else 'short'} {x['n']} sh: {x['ent']} → {x['ex']} ({x['why']}) {usd(x['pnl'], True)}" for x in f]
        add(d["day"] + "T21", f"sip|{d['day']}", f"Stocks in play: {len(f)} trades, {usd(d['pnl'], True)}", "\n".join(lines) + f"\nAccount {usd(s['equity'])}.", "chart_with_upwards_trend" if d["pnl"] > 0 else "chart_with_downwards_trend")
    z = load("zdte_paper.json")
    hm = lambda m: f"{int(m) // 60}:{int(m) % 60:02d}"
    for d in (z or {}).get("days", []):
        for t in d.get("trades", []):
            add(f"{d['day']}T{int(t['mi']):04d}", f"zdte|{d['day']}|{t['mi']}|{t['cp']}|{t['strike']}", f"0DTE: SPY {t['strike']} {'call' if t['cp'] == 'C' else 'put'}, {usd(t['pnl'], True)}",
                f"{d['day']}: bought {t['n']} at ${t['buy']:.2f} at {hm(t['mi'])}, sold at ${t['sell']:.2f} at {hm(t['mo'])} ({ {'signal': 'signal faded', 'stop': 'stop', 'time': '3:45 pm'}.get(t['why'], t['why'])}): {usd(t['pnl'], True)}.\nAccount {usd(z['equity'])}.", "chart_with_upwards_trend" if t["pnl"] > 0 else "chart_with_downwards_trend")
    p = load("pivot_paper.json")
    if p:
        for t in p.get("trades", []):
            add(t["out"], f"pivot|{t['in']}|{t['out']}|{t['dir']}", f"NQ pivot: {'LONG' if t['dir'] > 0 else 'SHORT'} closed, {usd(t['pnl'], True)}",
                f"2 MNQ {'long' if t['dir'] > 0 else 'short'} {t['entry']} → {t['exit']} ({t['in'][5:]} to {t['out'][5:]} NY time, {t['why']}): {t['pts']:+.1f} pts, {usd(t['pnl'], True)}.\nAccount {usd(p['equity'])}.", "chart_with_upwards_trend" if t["pnl"] > 0 else "chart_with_downwards_trend")
        o = p.get("open")
        if o:
            add(o["since"], f"pivot|open|{o['since']}|{o['dir']}", f"NQ pivot: {'LONG' if o['dir'] > 0 else 'SHORT'} 2 MNQ opened",
                f"Entry {o['entry']} ({o['since'][5:]} NY time), stop {o['stop']}" + (f", first target {o['tp']}." if o.get("tp") else ", runner trailing."), "hourglass")
    ct = load("ctrend_paper.json")
    if ct:
        f = lambda v: f"${v:,.2f}" if v >= 1 else f"${v:.4g}"
        for t in ct.get("trades", []):
            add(t["out"] + "T24", f"ctrend|{t['coin']}|{t['in']}|out", f"Crypto trend: SELL {t['coin']}, {t['R']:+.1f}R, {usd(t['pl'], True)}",
                f"Sold {t['coin']} at {f(t['pout'])} ({'stop' if t['why'] == 'stop' else 'trend exit: 20- or 10-day low'}); bought {t['in']} at {f(t['pin'])}: {t['R']:+.1f}R, {usd(t['pl'], True)}.\nAccount {usd(ct['equity'])}.", "chart_with_upwards_trend" if t["pl"] > 0 else "chart_with_downwards_trend")
            add(t["in"] + "T24", f"ctrend|{t['coin']}|{t['in']}|in", f"Crypto trend: BUY {t['coin']}", f"Bought {t['coin']} at {f(t['pin'])} on a 55-day high ({t['in']} close).", "rocket")
        for o in ct.get("open", []):
            add(o["in"] + "T24", f"ctrend|{o['coin']}|{o['in']}|in", f"Crypto trend: BUY {o['coin']}", f"Bought {usd(o['value'])} of {o['coin']} at {f(o['pin'])} on a 55-day high ({o['in']} close). Stop {f(o['stop'])}.\nAccount {usd(ct['equity'])}.", "rocket")
    sm = load("small_paper.json")
    if sm:  # small-coin experiment: same alerts as crypto trend
        f = lambda v: "n/a" if v is None else f"${v:,.2f}" if v >= 1 else f"${v:.4g}"
        why = {"stop": "stop", "trail": "trend exit: 20- or 10-day low", "halted": "trading halted or delisted", "liquidated": "liquidated"}
        for t in sm.get("trades", []):
            add(t["out"] + "T24", f"small|{t['coin']}|{t['in']}|out", f"Small coins: SELL {t['coin']}, {t['R']:+.1f}R, {usd(t['pl'], True)}" if t.get("R") is not None else f"Small coins: SELL {t['coin']}",
                f"Sold {t['coin']} ({why.get(t['why'], t['why'])}), bought {t['in']} at {f(t['pin'])}, sold {t['out']} at {f(t['pout'])}: {usd(t['pl'], True)}.\nAccount {usd(sm['equity'])}.", "game_die")
            add(t["in"] + "T24", f"small|{t['coin']}|{t['in']}|in", f"Small coins: BUY {t['coin']}", f"Bought {t['coin']} at {f(t['pin'])} on a 55-day high ({t['in']} close).", "game_die")
        for o in sm.get("open", []):
            add(o["in"] + "T24", f"small|{o['coin']}|{o['in']}|in", f"Small coins: BUY {o['coin']}", f"Bought {usd(o['value'])} of {o['coin']} at {f(o['pin'])} on a 55-day high ({o['in']} close). Stop {f(o['stop'])}.\nAccount {usd(sm['equity'])}.", "game_die")
    ca = load("carry_paper.json")
    if ca:  # crypto carry: one alert when a coin's trade opens, one when it closes
        for t in ca.get("trades", []):
            add(t["in"] + "T24", f"carry|{t['coin']}|{t['in']}|in", f"Crypto carry: OPEN {t['coin']}", f"Bought {t['coin']} and shorted the same amount of its perpetual future ({t['in']} close).", "moneybag")
            add(t["out"] + "T24", f"carry|{t['coin']}|{t['in']}|out", f"Crypto carry: CLOSE {t['coin']}, {usd(t['pl'], True)}",
                f"Closed the {t['coin']} carry trade opened {t['in']} ({t['why']}): {usd(t['pl'], True)}, of which {usd(t['funding'])} was funding.\nAccount {usd(ca['equity'])}.", "moneybag")
        for c, h in ca.get("halves", {}).items():
            if h.get("on") and h.get("since"):
                add(h["since"] + "T24", f"carry|{c}|{h['since']}|in", f"Crypto carry: OPEN {c}", f"Bought {usd(h['position'])} of {c} and shorted the same amount of its perpetual future ({h['since']} close)."
                    + (f" Funding over the last 7 days: {h['funding_7d'] * 100:.1f}% a year." if h.get("funding_7d") is not None else "") + f"\nAccount {usd(ca['equity'])}.", "moneybag")
    mo = load("moon_paper.json")
    if mo and mo.get("hist", {}).get("dates"):  # moonshot: only the big moments
        if mo.get("switched"):
            add(mo["switched"] + "T24", f"moon|hit|{mo['start']}", "Moonshot hit $1,000!", f"The $150 moonshot account reached $1,000 on {mo['switched']} and has switched to the safer scaling settings (1.5% risk, at most 2x).\nAccount {usd(mo['equity'])}.", "tada")
        if mo.get("phase") == "liquidated":
            add(mo["hist"]["dates"][-1] + "T24", f"moon|dead|{mo['start']}", "Moonshot liquidated", f"The $150 moonshot account was wiped out on {mo['hist']['dates'][-1]} (leverage 10x). In the backtest this happened in about 1 month in 5.", "skull")
    return E + etf()


def etf():
    """ETF bot: filled orders in the Alpaca paper account (read only), one alert per day; plus failed runs from etf_runs.csv."""
    E = []; k, s = os.environ.get("ALPACA_API_KEY"), os.environ.get("ALPACA_SECRET_KEY")
    if k and s:
        try:
            r = requests.get("https://paper-api.alpaca.markets/v2/orders", headers={"APCA-API-KEY-ID": k, "APCA-API-SECRET-KEY": s}, timeout=30,
                             params={"status": "closed", "limit": 100, "direction": "desc", "after": time.strftime("%Y-%m-%dT00:00:00Z", time.gmtime(time.time() - 10 * 86400))})
            r.raise_for_status(); by = {}
            for o in r.json():
                if o.get("status") == "filled" and o.get("filled_at"): by.setdefault(o["filled_at"][:10], []).append(o)
            for d, os_ in by.items():
                lines = [f"{o['side'].capitalize()} {num(float(o['filled_qty']))} {o['symbol']} at {usd(float(o['filled_avg_price']))} = {usd(float(o['filled_qty']) * float(o['filled_avg_price']))}" for o in os_]
                E.append((d + "T20", "etf|" + "|".join(sorted(o["id"] for o in os_)), f"ETF bot: {len(os_)} order{'s' * (len(os_) > 1)} filled", "\n".join(lines) + "\n(Alpaca paper account)", "moneybag"))
        except Exception as ex: print("ETF orders not checked:", ex)
    if os.path.exists("etf_runs.csv"):
        for r in csv.DictReader(open("etf_runs.csv")):
            if (r.get("orders_failed") or "0") not in ("", "0") or not (r.get("status") or "").startswith("ok"):
                E.append((r["session"] + "T22", f"etffail|{r['session']}|{r['status']}", "ETF bot: problem", f"Session {r['session']}: {r['status']} ({r.get('orders_failed') or 0} orders failed). See etf_runs.csv.", "warning"))
    return E


def send(topic, title, msg, tag):
    r = requests.post("https://ntfy.sh/", json={"topic": topic, "title": title, "message": msg, "tags": [tag] if tag else [], "click": SITE}, timeout=20); r.raise_for_status()


def main():
    topic = os.environ.get("NTFY_TOPIC", "").strip()
    if not topic: print("alerts: NTFY_TOPIC not set, nothing sent"); return
    h = lambda i: hashlib.sha1(i.encode()).hexdigest()[:16]
    E = sorted(events()); first = not os.path.exists(SEEN); seen = set(load(SEEN) or [])
    new = [e for e in E if h(e[1]) not in seen]
    if first:
        send(topic, "Trading bot alerts are on", f"You'll get an alert here for each new trade by any of the bots (checked every 4 hours, and after the daily run).\n{len(E)} earlier trades were skipped.", "bell")
        seen |= {h(e[1]) for e in E}; new = []
    sent = 0
    for e in new[:MAX]:
        try: send(topic, *e[2:]); seen.add(h(e[1])); sent += 1; time.sleep(1)
        except Exception as ex: print("alert not sent (retries next run):", ex); break
    if len(new) > MAX and sent == MAX:
        try: send(topic, f"…and {len(new) - MAX} more trades", "Too many to send one by one this time; see the site for the rest.", "information_source"); seen |= {h(e[1]) for e in new[MAX:]}
        except Exception as ex: print("summary not sent:", ex)
    json.dump(sorted(seen), open(SEEN, "w"))
    print(f"alerts: {sent} sent, {len(new) - sent if not first else 0} waiting, {len(E)} known")


if __name__ == "__main__": main()
