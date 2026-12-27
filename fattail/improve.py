"""Three improvement rounds for the crypto trend bot, decided on 2017-08 .. 2022-12 only; 2023 on is the untouched test.
Rule (set before running): in each round, keep the candidate with the best training Sharpe if it beats the current version by >= 0.1.
python fattail/improve.py <daily.parquet of closes>  -> fattail/improve.json"""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import crypto as C

p = pd.read_parquet(sys.argv[1])[C.COINS]; SPLIT = "2023-01-01"


def st(e):
    r = e.pct_change().dropna(); y = (e.index[-1] - e.index[0]).days / 365.25
    return {"cagr": round(float((e.iloc[-1] / e.iloc[0]) ** (1 / y) - 1), 4), "sh": round(float(r.mean() / r.std() * 365 ** .5), 2), "dd": round(float((e / e.cummax() - 1).min()), 4)}


def score(kw):
    e, T, _ = C.sim(p, **kw); tr, te = e[e.index < SPLIT], e[e.index >= pd.Timestamp(SPLIT) - pd.Timedelta(days=1)]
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
log["final"] = cur; json.dump(log, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "improve.json"), "w"), indent=1, default=list); print("final", cur)
