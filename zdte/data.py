"""Option data for the 0DTE bot (Alpaca, read only). Reuses the stock-data client in sipbot/data.py."""
import importlib.util, os
import numpy as np, pandas as pd


def _load(name, *path):
    s = importlib.util.spec_from_file_location(name, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), *path)); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


A, S = _load("alpaca_data", "sipbot", "data.py"), _load("zdte_strategy", "zdte", "strategy.py")  # by path: several folders have a data.py


def obars(syms, tf, start, end):
    out, tok = [], None
    for i in range(0, len(syms), 100):
        while True:
            j = A.get("https://data.alpaca.markets/v1beta1/options/bars", {"symbols": ",".join(syms[i:i + 100]), "timeframe": tf, "start": start, "end": end, "limit": 10000, **({"page_token": tok} if tok else {})})
            for s, b in (j.get("bars") or {}).items(): out += [(s, x["t"], x["c"], x["vw"], x["v"]) for x in b]
            tok = j.get("next_page_token")
            if not tok: break
    d = pd.DataFrame(out, columns=["s", "t", "c", "vw", "v"]); t = pd.to_datetime(d.t, utc=True).dt.tz_convert("America/New_York"); d["m"] = t.dt.hour * 60 + t.dt.minute; return d.drop(columns="t")


def strikes(px): return list(range(int(np.ceil(px * (1 - S.BAND))), int(np.floor(px * (1 + S.BAND))) + 1))


def flow(day, opens):
    """Call and put dollars per 5-min bar for each fund's same-day options. opens: {fund: opening price}."""
    sy = [S.occ(f, day, cp, k) for f, px in opens.items() if px == px for k in strikes(px) for cp in "CP"]; d = obars(sy, "5Min", A.et(day, "09:30"), A.et(day, "15:29"))
    d["sym"], d["cp"], d["usd"] = d.s.str[:3], d.s.str[9], d.v * d.vw * 100
    p = d.pivot_table(index=["sym", "m"], columns="cp", values="usd", aggfunc="sum").reindex(columns=["C", "P"]).fillna(0).reset_index(); p.columns = ["sym", "m", "call", "put"]
    p["m"] += 5; p["day"] = day; return p


def contract(day, cp, k):
    d = obars([S.occ("SPY", day, cp, k)], "1Min", A.et(day, "09:30"), A.et(day, "15:59")); return d.set_index("m")[["c", "vw"]].sort_index() if len(d) else None
