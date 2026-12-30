"""Improvement rounds for the crypto trend bot, decided on 2017-08 .. 2022-12 only; 2023 on was the untouched test for rounds 1-3.
Rule (set before running): in each round, keep the candidate with the best training Sharpe if it beats the current version by >= 0.1.
Rounds 1-3 used the 8 hand-picked coins. Then the coin list itself was fixed (see COINLIST below), and round 4 tried fixes for the weak
spots found in the backtest and ideas from published research, under the same rule. By round 4 the 2023+ years had been seen, so the
extra check there is coins the bot never traded.
python fattail/improve.py <allpairs.parquet: columns (field o/l/c/qv, coin), every Binance USDT coin> <irx.parquet: T-bill yield>  -> fattail/improve.json"""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import crypto as C

U = pd.read_parquet(sys.argv[1]); PA, QV = C.clean(U["c"], U["qv"]); LO, OP = C.split_luna(U["l"])[PA.columns], C.split_luna(U["o"])[PA.columns]
RATE = pd.read_parquet(sys.argv[2]).iloc[:, 0]; p = PA[C.COINS].dropna(how="all"); SPLIT = "2023-01-01"


def st(e):
    r = e.pct_change().dropna(); y = (e.index[-1] - e.index[0]).days / 365.25
    return {"cagr": round(float((e.iloc[-1] / e.iloc[0]) ** (1 / y) - 1), 4), "sh": round(float(r.mean() / r.std() * 365 ** .5), 2), "dd": round(float((e / e.cummax() - 1).min()), 4)}


def score(kw):
    e, T, _ = C.sim(PA, qv=QV, lo=LO, op=OP, rate=RATE, **kw) if kw.get("top") else C.sim(p, lo=LO, op=OP, rate=RATE, **kw); tr, te = e[e.index < SPLIT], e[e.index >= pd.Timestamp(SPLIT) - pd.Timedelta(days=1)]
    yr = e.groupby(e.index.year).last(); yr = yr / yr.shift(1).fillna(1e5) - 1
    return {"train": st(tr), "test": st(te), "all": st(e), "up": f"{int((yr > 0).sum())}/{len(yr)}", "n": len(T), "win": round(float((T.R > 0).mean()), 3), "r10": int((T.R >= 10).sum()), "r20": int((T.R >= 20).sum()), "maxR": round(float(T.R.max()), 1)}


ROUNDS = [("Round 1: entries and exits", [("Three breakout speeds (20/10, 55/20, 100/50 days), risk split", {"systems": ((20, 10), (55, 20), (100, 50))}),
                                          ("Trailing stop 3 N under the highest close", {"trail": 3.0}),
                                          ("Slower: 100-day breakout, 50-day exit", {"systems": ((100, 50),)})]),
          ("Round 2: position size", [("Add to winners: up to 3 more units, every 0.5 N (Turtle pyramiding)", {"pyramid": 3}),
                                      ("Size by volatility: risk x 80% / the coin's 30-day volatility (at most 2x)", {"volsize": 0.8}),
                                      ("Risk 1% per trade instead of 0.5%", {"risk": 0.01})]),
          ("Round 3: filters", [("Only buy while Bitcoin is above its 200-day average", {"btc": 200}),
                                ("Only buy while Bitcoin is above its 100-day average", {"btc": 100}),
                                ("Wider first stop: 3 N instead of 2 N", {"stopn": 3.0})])]
cur, log = {}, {"base": score({}), "rounds": []}; best = log["base"]; print("base", best)
for title, cands in ROUNDS:
    res = [(lab, kw, score({**cur, **kw})) for lab, kw in cands]
    for lab, kw, s in res: print(f"  {title[:7]} {lab[:60]:60s} train sh {s['train']['sh']:5.2f} cagr {s['train']['cagr']:7.1%} | test sh {s['test']['sh']:5.2f} cagr {s['test']['cagr']:7.1%} dd {s['all']['dd']:.0%} up {s['up']} 10R {s['r10']}")
    lab, kw, s = max(res, key=lambda x: x[2]["train"]["sh"]); keep = s["train"]["sh"] >= best["train"]["sh"] + 0.1
    if keep: cur = {**cur, **kw}; best = s
    log["rounds"].append({"title": title, "cands": [{"label": l, "kw": {k: v for k, v in k_.items()}, **s_} for l, k_, s_ in res], "kept": lab if keep else None, "after": best})
    print(title, "->", lab if keep else "nothing kept", best["train"]["sh"], best["test"]["sh"])
# The coin list. The 8 coins above were picked in 2026 with hindsight (coins that are still big today), which flatters any backtest.
# Fix, decided for honesty and not by score: same number of coins, but chosen by rule each day = the 8 with the most dollar volume
# over the last 30 days, out of every coin Binance has listed against USDT, including ones that later collapsed or were delisted.
COINLIST = (f"Coin list: the 8 coins with the most trading volume each day, out of all {PA.shape[1]} coins Binance has listed (instead of 8 picked by hand)", {"top": 8})
old = best; cur = {**cur, **COINLIST[1]}; best = score(cur)
log["coinlist"] = {"label": COINLIST[0], "kw": COINLIST[1], "before": old, "after": best}; print("coin list", best["train"]["sh"], best["test"]["sh"])
# Idle cash: the bot is mostly in cash, which earned nothing in the backtest. Not a trading rule, so not judged by score: parked in
# T-bills it earns the 13-week T-bill yield; 0.3% a year is taken off for fund fees and keeping some cash on hand.
CASH = ("Idle cash earns the T-bill yield minus 0.3% a year", {"cash": 0.003})
old = best; cur = {**cur, **CASH[1]}; best = score(cur)
log["cash"] = {"label": CASH[0], "kw": CASH[1], "before": old, "after": best}; print("cash", best["train"]["sh"], best["test"]["sh"])
R4 = ("Round 4: weak spots and research ideas", [("Cap each coin at 25% of the account (big losses came from oversized positions)", {"wcap": 0.25}),
                                                ("Cap each coin at 33% of the account", {"wcap": 0.33}),
                                                ("Stop orders that sell during the day instead of at the close (smaller gap losses)", {"istop": 0.005}),
                                                ("Size by volatility: risk x 80% / the coin's 30-day volatility (research: volatility targeting)", {"volsize": 0.8}),
                                                ("Three breakout speeds 20/55/100 days (research: an ensemble of lookbacks)", {"systems": ((20, 10), (55, 20), (100, 50))}),
                                                ("Top 20 coins instead of top 8 (research: up to 20 coins)", {"top": 20}),
                                                ("Top 12 coins", {"top": 12}),
                                                ("Risk 0.75% per trade", {"risk": 0.0075}),
                                                ("Only buy while Bitcoin is above its 200-day average (fewer bear-market losses)", {"btc": 200})])
ROUNDS = [R4]
for title, cands in ROUNDS:
    res = [(lab, kw, score({**cur, **kw})) for lab, kw in cands]
    for lab, kw, s in res: print(f"  {title[:7]} {lab[:60]:60s} train sh {s['train']['sh']:5.2f} cagr {s['train']['cagr']:7.1%} | test sh {s['test']['sh']:5.2f} cagr {s['test']['cagr']:7.1%} dd {s['all']['dd']:.0%} up {s['up']} 10R {s['r10']}")
    lab, kw, s = max(res, key=lambda x: x[2]["train"]["sh"]); keep = s["train"]["sh"] >= best["train"]["sh"] + 0.1
    if keep: cur = {**cur, **kw}; best = s
    log["rounds"].append({"title": title, "cands": [{"label": l, "kw": {k: v for k, v in k_.items()}, **s_} for l, k_, s_ in res], "kept": lab if keep else None, "after": best})
    print(title, "->", lab if keep else "nothing kept", best["train"]["sh"], best["test"]["sh"])
# Rounds 5-6 (Dec 30, 2026). Every year had been seen by now, so the main check is coins: 10 random splits of all coins into two
# halves (BTC in both), the bot run on each half; a split is won if the two halves' average Sharpe beats the current version's.
# Round 5 rule, set before running: training Sharpe +0.1, training worst drop not deeper, and at least 7 of 10 splits won.
# Nothing passed. The user chose to keep C anyway: it missed only the Sharpe bar (training Sharpe unchanged) and won all 10 splits.
# Round 6 rule, set before running, on top of C: at least 8 of 10 splits won, training Sharpe not lower, worst drop not deeper, and
# at most 2 points a year less return. The neighbor check (C with nearby numbers) is shown only; nothing is picked from it.
rng = np.random.default_rng(2026); _o = [c for c in PA.columns if c != "BTC"]; HALVES = []
for _ in range(10):
    _s = list(rng.permutation(_o)); _h = len(_s) // 2; HALVES.append((["BTC"] + _s[:_h], ["BTC"] + _s[_h:]))


def hsh(kw):
    return [np.mean([st(C.sim(PA[h], qv=QV[h], lo=LO[h], op=OP[h], rate=RATE, **kw)[0])["sh"] for h in pair]) for pair in HALVES]


def wyr(kw):
    e = C.sim(PA, qv=QV, lo=LO, op=OP, rate=RATE, **kw)[0]; y = e.groupby(e.index.year).last(); return round(float((y / y.shift(1).fillna(1e5) - 1).min()), 4)


R56 = [("Round 5: protect against big drops", [("A. Turtle drawdown rule: trade as if the account were 20% smaller for every 10% below its peak", {"ddcut": 0.10}),
                                               ("B. Market volatility: risk x Bitcoin's usual volatility / its last 30 days' (0.5x to 1.5x)", {"mvol": (0.5, 1.5)}),
                                               ("C. While Bitcoin is below its 200-day average, sell on a 10-day low instead of a 20-day low", {"bexit": 10})],
        lambda s, b, w: s["train"]["sh"] >= b["train"]["sh"] + 0.1 and s["train"]["dd"] >= b["train"]["dd"] and w >= 7, "C"),
       ("Round 6: building on C", [("D. C plus the Turtle drawdown rule", {"ddcut": 0.10}),
                                   ("E. Half the risk on new trades while Bitcoin is below its 200-day average", {"bearrisk": 0.5}),
                                   ("F. Also sell on a 10-day low when the coin itself is below its own 200-day average", {"bcoin": True})],
        lambda s, b, w: w >= 8 and s["train"]["sh"] >= b["train"]["sh"] and s["all"]["dd"] >= b["all"]["dd"] and s["all"]["cagr"] >= b["all"]["cagr"] - 0.02, None)]
r56 = []; hb = hsh(cur); before = {**best, "worst_year": wyr(cur)}
for title, cands, rule, chosen in R56:
    res = []
    for lab, kw in cands:
        s = score({**cur, **kw}); h = hsh({**cur, **kw}); w = int(sum(a > b for a, b in zip(h, hb)))
        res.append({"label": lab, "kw": kw, **s, "worst_year": wyr({**cur, **kw}), "splits": w, "pass": bool(rule(s, best, w))})
        print(f"  {title[:7]} {lab[:60]:60s} train sh {s['train']['sh']:5.2f} | all {s['all']['cagr']:.1%} sh {s['all']['sh']:.2f} dd {s['all']['dd']:.1%} | test sh {s['test']['sh']:.2f} | splits {w}/10 {'PASS' if res[-1]['pass'] else 'fail'}")
    ok = [x for x in res if x["pass"]]; kept = max(ok, key=lambda x: x["train"]["sh"]) if ok else (next(x for x in res if x["label"].startswith(chosen + ".")) if chosen else None)
    if kept: cur = {**cur, **kept["kw"]}; best = score(cur); hb = hsh(cur)
    r56.append({"title": title, "cands": res, "kept": kept["label"] if kept else None, "by_rule": bool(ok), "after": {**best, "worst_year": wyr(cur)}})
    print(title, "->", kept["label"] if kept else "nothing kept")
NEIGH = [("10-day exit, 200-day average (kept)", {}), ("7-day exit", {"bexit": 7}), ("14-day exit", {"bexit": 14}), ("150-day average", {"bma": 150}), ("250-day average", {"bma": 250})]
log["r56"] = {"before": before, "rounds": r56, "neighbors": [{"label": lab, **score({**cur, **kw}), "worst_year": wyr({**cur, **kw})} for lab, kw in NEIGH]}
log["final"] = cur; json.dump(log, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "improve.json"), "w"), indent=1, default=list); print("final", cur)
