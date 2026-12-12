"""Build data/orb/fomc.csv: FOMC decision days (last day of each scheduled or unscheduled meeting), 2016-present,
parsed from federalreserve.gov (current calendar page + historical year pages). python orbbot/fomc.py"""
import re, requests, pandas as pd
UA = {"User-Agent": "Mozilla/5.0"}
M = {m: i + 1 for i, m in enumerate("January February March April May June July August September October November December".split())}
M.update({m[:3]: v for m, v in list(M.items())})
days = set()
def add(y, mon, dd):
    mon = mon.split("/")[-1]; d = int(re.findall(r"\d+", dd)[-1]); days.add(pd.Timestamp(int(y), M[mon[:3]], d))
for y in range(2016, 2021):
    h = requests.get(f"https://www.federalreserve.gov/monetarypolicy/fomchistorical{y}.htm", headers=UA, timeout=30).text
    for mon, dd in re.findall(r"<h5[^>]*>\s*([A-Za-z/]+)\s+([\d\-]+)\s*(?:\(unscheduled\)\s*)?Meeting", h): add(y, mon, dd)
s = requests.get("https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm", headers=UA, timeout=30).text
for blk in re.split(r"(?=\d{4} FOMC Meetings)", s)[1:]:
    y = blk[:4]
    for mon, dd in re.findall(r'fomc-meeting__month[^>]*>\s*<strong>([A-Za-z/]+)</strong>.*?fomc-meeting__date[^>]*>([\d\-]+)', blk, re.S): add(y, mon, dd)
out = pd.Series(sorted(days), name="date"); out.to_csv("data/orb/fomc.csv", index=False)
print(len(out), "FOMC days", out.iloc[0].date(), "->", out.iloc[-1].date()); print(out.dt.year.value_counts().sort_index().to_dict())
