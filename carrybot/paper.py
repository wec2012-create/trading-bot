"""Simulated $100,000 paper account for the crypto carry bot (no orders) -> carry_paper.json. python carrybot/paper.py
Every run replays, from 14 days before the start (for the 7-day funding average), every day that is complete: spot close, perpetual
close and mark-price high (Binance's public archive, which posts a day's file the next day) and all of that day's funding payments.
Funding: Binance's monthly files where published, OKX's public API for the days after (the same 8-hour payments on the same coins);
when Binance's file for a month comes out it replaces OKX's numbers, which can move the balance slightly (shown as "funding source").
The first run sets the start to the current UTC day: nothing is backfilled."""
import json, os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data as DA, strategy as S

F = "carry_paper.json"; CASH = 100_000.0


def main():
    now = pd.Timestamp.now(tz="UTC").tz_localize(None); st = json.load(open(F)) if os.path.exists(F) else {"start": f"{now.normalize():%Y-%m-%d}"}
    s0 = pd.Timestamp(st["start"]); a0 = s0 - pd.Timedelta(days=14); C = S.COINS
    pc, ph, fr, fm = DA.archive(C, a0, now.normalize() - pd.Timedelta(days=1))
    src = pd.Series("Binance", index=fr.index, dtype=object)
    try:
        ok = DA.okx_funding(C, a0); ok = ok[ok.index > (fr.index[-1] if len(fr) else a0)]
        if len(ok): fr = pd.concat([fr, ok]).sort_index(); src = pd.concat([src, pd.Series("OKX", index=ok.index, dtype=object)])
    except Exception as ex: print("OKX funding not reachable:", ex)
    cnt = fr.groupby(fr.index.floor("D")).count(); full = cnt[(cnt >= 3).all(axis=1)].index  # all three 8-hour payments, both coins
    fd = S.daily_funding(fr).loc[full]; sp = DA.spot(C, a0)
    days = pd.date_range(a0, now.normalize() - pd.Timedelta(days=1)); have = days[days.isin(fd.index) & days.isin(pc.dropna().index) & days.isin(ph.dropna().index) & days.isin(sp.dropna().index)]
    last = have[-1] if len(have) else None; days = days[days <= last] if last is not None else days[:0]
    rate = DA.tbill(a0); idle = ((rate.reindex(days.union(rate.index)).ffill().reindex(days) / 100 - 0.003).clip(lower=0) / 365).fillna(0)
    if len(days) and days[-1] >= s0 and len(days) > 8:
        E, T, H = S.sim(sp.reindex(days).ffill(), pc.reindex(days).ffill(), ph.reindex(days).ffill(), fd.reindex(days).fillna(0.0), idle, start=s0)
        E = E[E.index >= s0] * CASH; T = [t for t in T if t["in"] >= f"{s0:%Y-%m-%d}"]
    else: E, T, H = pd.Series(dtype=float), [], {c: {"on": False, "v": 0.5, "S": 0.0, "fsum": 0.0} for c in C}
    ann = (fd.reindex(days).fillna(0).rolling(7).mean() * 365).iloc[-1] if len(days) else pd.Series(dtype=float)
    btc = sp.BTC.reindex(E.index)
    st.update({"equity": round(float(E.iloc[-1]), 2) if len(E) else CASH, "last_day": f"{days[-1]:%Y-%m-%d}" if len(days) else None,
               "hist": {"dates": [f"{d:%Y-%m-%d}" for d in E.index], "equity": [round(float(v), 2) for v in E], "btc": [round(CASH * float(v) / float(btc.iloc[0]), 2) for v in btc] if len(E) else []},
               "halves": {c: {"on": bool(H[c]["on"]), "value": round(H[c]["v"] * CASH, 2), "position": round(H[c]["S"] * CASH, 2), "since": H[c].get("tin") if H[c]["on"] else None,
                              "funding_so_far": round(H[c]["fsum"] * CASH, 2) if H[c]["on"] else 0.0, "funding_7d": round(float(ann[c]), 4) if c in ann and pd.notna(ann[c]) else None,
                              "price": round(float(sp[c].dropna().iloc[-1]), 2)} for c in C},
               "trades": [{"coin": t["coin"], "in": t["in"], "out": t["out"], "why": t["why"], "pl": round(t["pl"] * CASH, 2), "funding": round(t["funding"] * CASH, 2)} for t in T][::-1],
               "funding_source": {"binance_to": fm, "okx_days": sorted({f"{d:%Y-%m-%d}" for d in src[src == "OKX"].index.floor("D") if d >= s0})},
               "updated": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")})
    json.dump(st, open(F + ".tmp", "w"), indent=1); os.replace(F + ".tmp", F)
    print(f"carry: ${st['equity']:,.2f}, last day {st['last_day']}, " + ", ".join(f"{c} {'IN' if h['on'] else 'out'} (7-day funding {h['funding_7d']})" for c, h in st["halves"].items()) + f", funding Binance to {fm}, OKX days {len(st['funding_source']['okx_days'])}")


if __name__ == "__main__": main()
