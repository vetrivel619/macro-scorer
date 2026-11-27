"""Macro Scorer(TM) v2 - M5 rotation map.  Idea and concept by Vetrivj.

1. Playbook, measured (spec chapter 8 + Gate 1): for each asset and phase, the average forward 1-month
   return in that phase is compared with the asset's own average, separately on 2008-2019 and 2020-today.
   Above in both periods -> Favour, below in both -> Avoid, mixed -> Neutral.
   Cash (LIQUIDBEES): Favour where most risk assets are Avoid, Avoid where most are Favour.
2. Live board: phase stance + the asset's own trend and 4-week strength -> a plain verdict.

    python -m engine.rotation       rebuild out/playbook.json and print today's board
"""
import json
import sys

import numpy as np
import pandas as pd

from .fetch import load, OUT
from .rules import CONFIRM_DAYS
from .score import compute, LOOP
from .signals import build, daily_states, calendar
from .backtest import asset_prices, fwd, DESIGN_END

ASSETS = [("LIQUIDBEES", "Cash (overnight money)"), ("GILT5YBEES", "Indian govt bonds, 5Y"), ("GOLDBEES", "Gold"),
          ("SILVERBEES", "Silver"), ("NIFTYBEES", "Nifty 50"), ("PSUBNKBEES", "PSU banks"), ("ITBEES", "Indian IT"),
          ("CPSEETF", "Energy and PSU stocks"), ("MON100", "US Nasdaq-100"), ("BTC", "Bitcoin")]
RISK = [a for a, _ in ASSETS if a != "LIQUIDBEES"]
CASH_4W = 0.5            # % per 4 weeks: LIQUIDBEES earns about the overnight rate (Yahoo's price for it is not usable)
VERDICT = {("Favour", "up"): "Act / hold", ("Favour", "down"): "Wait for trend",
           ("Neutral", "up"): "Hold size", ("Neutral", "down"): "Hold size",
           ("Avoid", "up"): "Trim on strength", ("Avoid", "down"): "Stay out"}
EASING_ORDER = ["GILT5YBEES", "GOLDBEES", "SILVERBEES", "BTC", "NIFTYBEES", "ITBEES"]
PREPARE = {"up": "Expansion", "down": "Tightening"}     # the phase each alarm points to


# ---------------------------------------------------------------- measured playbook
def measure_playbook(df, px):
    f21 = fwd(px, 21)
    ph = df["phase"]
    periods = {"2008-2019": ph.index <= DESIGN_END, "2020-now": ph.index > DESIGN_END}
    table, evidence = {}, {}
    for a in RISK:
        table[a], evidence[a] = {}, {}
        for p in LOOP:
            signs, ev = [], {}
            for name, mask in periods.items():
                r = f21[a][mask]
                avg = r.mean()
                m = r[ph[mask] == p].mean()
                n = int((ph[mask] == p).sum() & r.notna().sum()) if False else int(((ph[mask] == p) & r.notna()).sum())
                ev[name] = dict(phase_avg=None if np.isnan(m) else round(m * 100, 2),
                                asset_avg=None if np.isnan(avg) else round(avg * 100, 2), days=n)
                if not np.isnan(m) and n >= 40:
                    signs.append(1 if m > avg else -1)
            stance = "Favour" if signs == [1, 1] else "Avoid" if signs == [-1, -1] else "Neutral"
            table[a][p] = stance
            evidence[a][p] = ev
    table["LIQUIDBEES"] = {}
    for p in LOOP:
        fav = sum(table[a][p] == "Favour" for a in RISK)
        avo = sum(table[a][p] == "Avoid" for a in RISK)
        table["LIQUIDBEES"][p] = "Favour" if avo > len(RISK) / 2 else "Avoid" if fav > len(RISK) / 2 else "Neutral"
    return table, evidence


# ---------------------------------------------------------------- live board
def live_prices(D):
    out = {a: D[a] for a in RISK if a != "BTC"}
    btc, inr = D["btc"], D["usdinr"]
    out["BTC"] = (btc * inr.reindex(btc.index, method="ffill")).dropna()      # BTC in rupees
    return out


def board(today, table, D):
    """Rows for the dashboard. `today` is score.today() output."""
    ph = today["phase"]["name"]
    confirmed = today["phase"]["days"] >= CONFIRM_DAYS
    prices = live_prices(D)
    rows = []
    for a, desc in ASSETS:
        if a == "LIQUIDBEES":
            r4, trend, vs50, last, asof = CASH_4W, "up", None, None, None
        else:
            s = prices[a].dropna()
            last, asof = float(s.iloc[-1]), s.index[-1].strftime("%Y-%m-%d")
            m50 = s.rolling(50).mean().iloc[-1]
            w = s[s.index <= s.index[-1] - pd.Timedelta(days=28)]
            r4 = float((last / w.iloc[-1] - 1) * 100) if len(w) else None
            trend = "up" if last > m50 else "down"
            vs50 = round((last / m50 - 1) * 100, 2)
        stance = table[a][ph] if ph else "Neutral"
        prep = None
        for side, st in today["alarms"].items():
            if st["status"] in ("Watch", "Fired"):
                prep = table[a][PREPARE[side]]
        rows.append(dict(asset=a, what=desc, stance=stance, trend=trend, vs_50d=vs50,
                         ret_4w=None if r4 is None else round(r4, 2), price=None if last is None else round(last, 2),
                         as_of=asof, verdict=VERDICT[(stance, trend)], prepare=prep, confirmed=confirmed))
    ranked = sorted([r for r in rows if r["ret_4w"] is not None], key=lambda r: -r["ret_4w"])
    for i, r in enumerate(ranked, 1):
        r["rank"] = i
    money_in = [r["asset"] for r in ranked[:3]]
    money_out = [r["asset"] for r in ranked[-3:]]
    easing = [dict(asset=a, trend_up=next(r["trend"] == "up" for r in rows if r["asset"] == a)) for a in EASING_ORDER]
    return dict(phase=ph, confirmed=confirmed, rows=rows, money_in=money_in, money_out=money_out,
                easing_order=easing, cash_note=f"Cash shown at about {CASH_4W}% per 4 weeks (overnight rate).")


def build_playbook(S=None, D=None):
    D = D or load()
    cal = calendar()
    S = S if S is not None else daily_states(build(D), cal)
    df, _, _ = compute(S=S)
    table, evidence = measure_playbook(df, asset_prices(D, cal))
    (OUT / "playbook.json").write_text(json.dumps(dict(table=table, evidence=evidence,
        method="Favour if the phase's average forward 1-month return beats the asset's own average in BOTH 2008-2019 "
               "and 2020-now (at least 40 days each); Avoid if below in both; otherwise Neutral. Cash: Favour where most "
               "risk assets are Avoid, Avoid where most are Favour."), indent=1), encoding="utf-8")
    return table, evidence


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    from .score import today as score_today
    D = load()
    cal = calendar()
    S = daily_states(build(D), cal)
    table, ev = build_playbook(S, D)
    print(f"{'asset':11}" + "".join(f"{p:>12}" for p in LOOP))
    for a, _ in ASSETS:
        print(f"{a:11}" + "".join(f"{table[a][p]:>12}" for p in LOOP))
    df, S2, starts = compute(S=S)
    t = score_today(df, S2, starts)
    b = board(t, table, D)
    print(f"\nToday: {b['phase']} ({'confirmed' if b['confirmed'] else 'unconfirmed'})   money in {b['money_in']}   out {b['money_out']}")
    for r in b["rows"]:
        print(f"  {r['asset']:11} {r['stance']:8} trend {r['trend']:4} 4w {r['ret_4w']:+6.2f}%  rank {r.get('rank', '-'):>2}  → {r['verdict']}"
              + (f"   prepare: {r['prepare']}" if r["prepare"] else ""))
