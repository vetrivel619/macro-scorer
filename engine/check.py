"""Macro Scorer(TM) v2 - sanity checks on each build.  Idea and concept by Vetrivj."""
import pandas as pd

from .fetch import TODAY

STALE_BUSINESS_DAYS = 2


def run(D, rows, today):
    warn = []
    asof = pd.Timestamp(today["asof"])
    lag = len(pd.bdate_range(asof, TODAY)) - 1
    if lag > STALE_BUSINESS_DAYS:
        warn.append(f"Data is {lag} business days old (last {today['asof']}).")
    for r in rows:
        if r["state"] is None and r["id"] not in ("etf", "fii"):
            warn.append(f"{r['signal']}: no data.")
        elif r["as_of"] and r["id"] not in ("etf", "fii"):
            age = len(pd.bdate_range(pd.Timestamp(r["as_of"]), TODAY)) - 1
            if age > 4:
                warn.append(f"{r['signal']}: last reading {r['as_of']} ({age} business days old).")
    n = int(today["coverage"].split("/")[0])
    if n < 10:
        warn.append(f"Coverage {today['coverage']}: fewer than 10 automatic signals have data.")
    for k in ("etf", "fii"):
        r = next(x for x in rows if x["id"] == k)
        if r["state"] is None:
            warn.append(f"{r['signal']}: no data (feed down and no stand-in); tick by hand if needed.")
        elif "stand-in" in (r["detail"] or ""):
            warn.append(f"{r['signal']}: {r['detail']}.")
    for name in ("vix", "spx", "nifty", "btc"):
        s = D.get(name)
        if s is not None and len(s) > 30:
            r = s.pct_change(fill_method=None).iloc[-1]
            sd = s.pct_change(fill_method=None).iloc[-250:].std()
            if sd and abs(r) > 5 * sd:
                warn.append(f"{name}: last move {r:+.1%} is over 5 standard deviations; check the source.")
    return warn
