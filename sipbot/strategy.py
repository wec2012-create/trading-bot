"""Opening-range breakout on "stocks in play" (Zarattini, Barbon & Aziz, Feb 2024, SSRN 4729284), as published.
PLAN, written before any result was seen (nothing here is tuned):
  Stocks: NYSE / Nasdaq / AMEX shares incl. delisted ones; no ETFs, warrants, units, preferreds. Raw (unadjusted) prices.
  Each day keep stocks with: open > $5, average volume of the last 14 days >= 1,000,000, 14-day ATR > $0.50,
    opening volume (9:30-9:35 ET) at least 100% of its own 14-day average; trade the 20 with the highest ratio.
    A stock is skipped for 14 sessions from a split, when raw volume and ATR do not compare.
  First 5-min candle up: buy stop at its high. Down: sell-short stop at its low. Unchanged: no trade.
  Stop loss 10% of the ATR from the fill; otherwise out at the close. One entry per stock per day.
  Size: each of the 20 slots has 1/20 of the account, loses 1% of that slot at the stop, at most 4x the slot.
  Fills on 1-min bars from 9:35: entry at the trigger, or the bar's open if it gapped through; same for stops. If the entry bar
    also reaches the stop, the trade-by-trade record decides which came first.
    (Changed after the first run: it first assumed the stop, but that minute decides half of all trades.)
  Costs: $0.0035 a share (the paper) + slippage on every fill. The paper has NO slippage; the main result here uses slippage
    measured from real quotes (spread.py), and the as-published version is shown next to it.
  Test: 2016-2023 = the paper's sample (replication). 2024 on = out of sample, the number that counts."""
import re
import numpy as np, pandas as pd

TOP, LOOK, RISK, LEV, STOP, COMM = 20, 14, 0.01, 4.0, 0.10, 0.0035
MINPX, MINVOL, MINATR, MINREL = 5.0, 1e6, 0.5, 1.0
SLIP = 0.0013  # measured by spread.py on 1,175 sampled backtest fills: the quote 0.5 s after the trigger traded averaged 12.7 bp worse on entries
              # and 13.3 bp on stop exits (18 bp since 2024). Charged on entries and stops; exits at the close use the closing auction price.
BAD = re.compile(r"\b(ETF|ETN|ETNs|ETFs|Fund|iShares|ProShares|Direxion|SPDR|GraniteShares|Tradr|Defiance|T-Rex|YieldMax|Leverage Shares|WisdomTree|Invesco QQQ|VelocityShares|iPath|2X|3X|1\.5X|Ultra|UltraPro|UltraShort|Bull|Bear|Warrants?|Units?|Rights?|Preferred|Preference|Notes|Debentures)\b", re.I)


def is_stock(a):
    return bool(re.fullmatch(r"[A-Z]{1,5}(\.[AB])?", a["symbol"])) and a["exchange"] in ("NYSE", "NASDAQ", "AMEX", "OTC") and not (a["exchange"] == "OTC" and a["status"] == "active") and not BAD.search(a["name"] or "")


def simulate(bars, side, trig, atr, ticks=None):
    """bars: 1-min array [minute, o, h, l, c] from 9:35. Returns (entry minute, entry, exit minute, exit, why) before costs, or None.
    If the entry minute also touches the stop, ticks(minute) -> prices in time order settles what came first; without it, a stop is assumed."""
    m, o, h, l, c = bars.T; hit = np.flatnonzero(h >= trig if side > 0 else l <= trig)
    if not len(hit): return None
    i = hit[0]; ent = max(o[i], trig) if side > 0 else min(o[i], trig); st = ent - side * STOP * atr
    if (l[i] <= st) if side > 0 else (h[i] >= st):
        p = ticks(m[i]) if ticks else np.array([]); k = np.flatnonzero((p - trig) * side >= 0)
        if not len(k) or ((p[k[0]:] - st) * side <= 0).any(): return m[i], ent, m[i], st, "stop"
    s = np.flatnonzero(l[i + 1:] <= st if side > 0 else h[i + 1:] >= st)
    if len(s): j = i + 1 + s[0]; return m[i], ent, m[j], (min(o[j], st) if side > 0 else max(o[j], st)), "stop"
    return m[i], ent, m[-1], c[-1], "close"


def leverage(ent, atr): return min(RISK / (STOP * atr / ent), LEV)  # position value / slot


def net(side, ent, ex, atr, why, slip=SLIP, comm=COMM):
    """Return on the slot (1/20 of the account). slip = fraction of price lost on the entry and on a stop exit (not on the close)."""
    return leverage(ent, atr) * (side * (ex / ent - 1) - slip * (1 + (ex / ent) * (why == "stop")) - 2 * comm / ent)


def drop_funds(d, assets):
    """d: daily bars (s, day). Removes ETFs etc. by today's name, but only since the ticker last changed hands (FB is an ETF now, not in 2019)."""
    bad = {a["symbol"] for a in assets if BAD.search(a["name"] or "") or a["exchange"] in ("ARCA", "BATS")} - {a["symbol"] for a in assets if is_stock(a)}
    d = d.sort_values(["s", "day"]); seg = (d.groupby("s").day.diff().dt.days > 20).astype(int).groupby(d.s).cumsum()
    return d[~(d.s.isin(bad) & (seg == seg.groupby(d.s).transform("max")))]
