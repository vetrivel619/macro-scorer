"""Macro Scorer(TM) v2 - M4 backtest.  Idea and concept by Vetrivj.

Replays the engine on every trading day since 2008 and scores it against the pass marks fixed in
Design Specification chapter 10, on all years, design years (2008-2019) and test years (2020-today).
Signals use only data up to each day; forward returns are used only to grade, never as inputs.

    python -m engine.backtest          run the spec rules and the logged candidate fixes
"""
import json
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from .fetch import load, OUT
from .score import compute, LOOP
from .signals import build, daily_states, calendar

DESIGN_END = pd.Timestamp("2019-12-31")
EPISODE_DD = 0.15          # a 15%+ fall in the S&P 500 or Nifty
T1_LEAD = 20               # trading days before the fall began
T2_WINDOW = 30             # trading days either side of the low
PLAYBOOK = {  # Expansion, Tightening, Squeeze, Easing   (spec chapter 8, starting version)
    "GILT5YBEES": ("Neutral", "Avoid", "Neutral", "Favour"),
    "GOLDBEES":   ("Neutral", "Avoid", "Neutral", "Favour"),
    "SILVERBEES": ("Favour", "Avoid", "Avoid", "Neutral"),
    "NIFTYBEES":  ("Favour", "Neutral", "Avoid", "Neutral"),
    "PSUBNKBEES": ("Favour", "Neutral", "Avoid", "Neutral"),
    "ITBEES":     ("Favour", "Avoid", "Avoid", "Neutral"),
    "CPSEETF":    ("Neutral", "Favour", "Neutral", "Avoid"),
    "MON100":     ("Favour", "Avoid", "Avoid", "Neutral"),
    "BTC":        ("Favour", "Avoid", "Avoid", "Favour"),
}   # LIQUIDBEES (cash) is the 0% line: it cannot beat its own average, so T6 leaves it out


# ---------------------------------------------------------------- prices
def on_cal(s, cal):
    return s.reindex(s.index.union(cal)).ffill(limit=5).reindex(cal)


def asset_prices(D, cal):
    """INR-investor price index per asset: proxy returns until the ETF's own history starts, then the ETF."""
    inr = on_cal(D["usdinr"], cal)
    proxy = {"GILT5YBEES": on_cal(D["ief"], cal) * inr, "GOLDBEES": on_cal(D["gold"], cal) * inr,
             "SILVERBEES": on_cal(D["silver"], cal) * inr, "NIFTYBEES": on_cal(D["nifty"], cal),
             "PSUBNKBEES": on_cal(D["cnx_psubank"], cal), "ITBEES": on_cal(D["cnx_it"], cal),
             "CPSEETF": on_cal(D["cnx_energy"], cal), "MON100": on_cal(D["ndx"], cal) * inr,
             "BTC": on_cal(D["btc"], cal)}
    out = {}
    for a, px in proxy.items():
        etf = on_cal(D[a], cal) if a in D and D[a] is not None and a != "BTC" else None
        r = px.pct_change(fill_method=None)
        if etf is not None:
            r_etf = etf.pct_change(fill_method=None)
            first = etf.first_valid_index()
            r = r.where(r.index <= first, r_etf)
        out[a] = (1 + r.fillna(0)).cumprod().where(px.notna() | (etf.notna() if etf is not None else False))
    out["SPX"] = on_cal(D["spx"], cal)
    out["NIFTY"] = on_cal(D["nifty"], cal)
    out["GOLD"] = on_cal(D["gold"], cal)
    return pd.DataFrame(out)


def fwd(px, h):
    return px.shift(-h) / px - 1


# ---------------------------------------------------------------- episodes
def drawdowns(s, dd=EPISODE_DD):
    """Peak -> trough falls of `dd` or more, separated by new highs."""
    s = s.dropna()
    eps, peak_i, peak_v, trough_i, trough_v, active = [], s.index[0], s.iloc[0], None, None, False
    for d, v in s.items():
        if v >= peak_v:
            if active:
                eps.append((peak_i, trough_i, trough_v / peak_v - 1))
            peak_i, peak_v, active, trough_i, trough_v = d, v, False, None, None
        else:
            if trough_v is None or v < trough_v:
                trough_i, trough_v = d, v
            if v / peak_v - 1 <= -dd:
                active = True
    if active:
        eps.append((peak_i, trough_i, trough_v / peak_v - 1))
    return eps


def episodes(D):
    raw = [("S&P 500", *e) for e in drawdowns(D["spx"])] + [("Nifty", *e) for e in drawdowns(D["nifty"])]
    raw.sort(key=lambda e: e[1])
    merged = []
    for idx, pk, tr, depth in raw:
        if merged and pk <= merged[-1]["low_last"]:
            m = merged[-1]
            m["who"].append(f"{idx} {depth:.0%}")
            m["lows"].append(tr)
            m["low_last"] = max(m["low_last"], tr)
        else:
            merged.append(dict(start=pk, lows=[tr], low_last=tr, who=[f"{idx} {depth:.0%}"]))
    return merged


# ---------------------------------------------------------------- tests
def window_has(ph, center, before, after, phases):
    i = ph.index.searchsorted(center)
    seg = ph.iloc[max(0, i - before): i + after + 1]
    return bool(seg.isin(phases).any()) if len(seg) else None


def luck(ph, before, after, phases, step=5):
    """Share of all windows of the same size that pass by chance (the baseline to beat)."""
    p = ph.dropna()
    hits = [window_has(p, d, before, after, phases) for d in p.index[before::step]]
    return float(np.mean(hits)) if hits else None


def run_tests(df, px, eps, span=None):
    ph = df["phase"]
    if span:
        a, b = span
        ph = ph[(ph.index >= a) & (ph.index <= b)]
    res = {}
    first_ph = ph.first_valid_index()
    # T1, T2
    t1, t2 = [], []
    for e in eps:
        if span and not (span[0] <= e["start"] <= span[1]):
            continue
        ok1 = window_has(ph, e["start"], T1_LEAD, 0, ["Tightening", "Squeeze"]) if e["start"] >= first_ph else None
        ok2 = any(window_has(ph, low, T2_WINDOW, T2_WINDOW, ["Easing", "Expansion"]) for low in e["lows"])
        t1.append(dict(start=e["start"].strftime("%Y-%m-%d"), who=", ".join(e["who"]), pass_=ok1))
        t2.append(dict(low=min(e["lows"]).strftime("%Y-%m-%d"), who=", ".join(e["who"]), pass_=ok2))
    def score(rows):
        ev = [r["pass_"] for r in rows if r["pass_"] is not None]
        return sum(ev), len(ev)
    p1, n1 = score(t1)
    p2, n2 = score(t2)
    res["T1"] = dict(name="Warning before falls", result=f"{p1}/{n1}", pass_=n1 > 0 and p1 / n1 >= 0.75, rows=t1,
                     luck=luck(ph, T1_LEAD, 0, ["Tightening", "Squeeze"]))
    res["T2"] = dict(name="Easing near lows", result=f"{p2}/{n2}", pass_=n2 > 0 and p2 / n2 >= 0.75, rows=t2,
                     luck=luck(ph, T2_WINDOW, T2_WINDOW, ["Easing", "Expansion"]))
    # T3, T4
    p = ph.dropna()
    ch = p[p != p.shift()]
    changes = len(ch) - 1
    yrs = (p.index[-1] - p.index[0]).days / 365.25
    order = sum(1 for a, b in zip(ch.values[:-1], ch.values[1:]) if LOOP[(LOOP.index(a) + 1) % 4] == b)
    res["T3"] = dict(name="Phase changes per year", result=round(changes / yrs, 1), pass_=changes / yrs <= 8)
    res["T4"] = dict(name="Changes in loop order", result=f"{order / max(changes, 1):.0%}", pass_=order / max(changes, 1) >= 0.70)
    # T5, T6 on forward returns
    f63 = fwd(px, 63).reindex(p.index)
    f21 = fwd(px, 21).reindex(p.index)
    t5 = {}
    for a in ("SPX", "NIFTY", "BTC", "GOLD"):
        e_ = f63[a][p == "Expansion"].mean()
        s_ = f63[a][p == "Squeeze"].mean()
        t5[a] = dict(expansion=None if np.isnan(e_) else round(e_ * 100, 1), squeeze=None if np.isnan(s_) else round(s_ * 100, 1),
                     pass_=None if np.isnan(e_) or np.isnan(s_) else bool(e_ > s_))
    ev = [v["pass_"] for v in t5.values() if v["pass_"] is not None]
    res["T5"] = dict(name="Risk assets earn more in Expansion than Squeeze (3-month fwd)", result=f"{sum(ev)}/{len(ev)}",
                     pass_=len(ev) > 0 and all(ev), rows=t5)
    matrix, cells = {}, []
    for a, stances in PLAYBOOK.items():
        avg = f21[a].mean()
        row = {}
        for phase_name, stance in zip(LOOP, stances):
            m = f21[a][p == phase_name].mean()
            row[phase_name] = None if np.isnan(m) else round(m * 100, 2)
            if stance != "Neutral" and not np.isnan(m):
                ok = m > avg if stance == "Favour" else m < avg
                cells.append(dict(asset=a, phase=phase_name, stance=stance, ok=bool(ok)))
        row["all"] = None if np.isnan(avg) else round(avg * 100, 2)
        matrix[a] = row
    good = sum(c["ok"] for c in cells)
    res["T6"] = dict(name="Playbook cells agree with returns", result=f"{good}/{len(cells)}",
                     pass_=len(cells) > 0 and good / len(cells) >= 0.75, cells=cells)
    # T7 (report only)
    t7 = []
    up = df["alarm2_up"].reindex(p.index)
    for e in eps:
        if span and not (span[0] <= e["start"] <= span[1]):
            continue
        low = min(e["lows"])
        i = up.index.searchsorted(low)
        seg = up.iloc[max(0, i - 40): i + 41]
        t7.append(dict(low=low.strftime("%Y-%m-%d"), fired=bool((seg == "Fired").any()) if len(seg) else None))
    fired = (df["alarm2_up"] == "Fired") & (df["alarm2_up"].shift() != "Fired")
    res["T7"] = dict(name="Turn-up alarm within 40 days of the low", result=f"{sum(1 for x in t7 if x['fired'])}/{len(t7)}",
                     pass_=None, rows=t7, fires_per_year=round(fired.reindex(p.index).sum() / yrs, 1))
    res["share"] = {k: f"{(p == k).mean():.0%}" for k in LOOP}
    return res, matrix


def evidence(df, px):
    """Extra diagnostics shown in the Blueprint (not pass/fail): score buckets and confirmed-phase returns."""
    f63, f21 = fwd(px, 63), fwd(px, 21)
    labels = ["≤ −4", "−4 to −1", "−1 to +1", "+1 to +4", "≥ +4"]
    b = pd.cut(df["s5"], [-13, -4, -1, 1, 4, 13], labels=labels)
    out = {"buckets": {}, "confirmed": {}, "direction": {}}
    for per, (a, z) in {"2008-2019": ("2008-01-01", "2019-12-31"), "2020-now": ("2020-01-01", "2100-01-01")}.items():
        rows = {}
        for k in labels:
            i = (b == k) & (df.index >= a) & (df.index <= z)
            rows[k] = dict(days=int(i.sum()), **{x: round(float(f63[x][i].mean() * 100), 1) for x in ("SPX", "NIFTY", "BTC")})
        out["buckets"][per] = rows
    conf = df["phase"].where(df["days_in_phase"] >= 10)
    for p in LOOP:
        i = conf == p
        out["confirmed"][p] = dict(days=int(i.sum()), **{x: round(float(f21[x][i].mean() * 100), 2) for x in ("SPX", "NIFTY", "GOLD", "BTC")})
    for lab, i in [("rising", df["d20"] >= 2), ("flat", df["d20"].abs() < 2), ("falling", df["d20"] <= -2)]:
        out["direction"][lab] = dict(days=int(i.sum()), **{x: round(float(f63[x][i].mean() * 100), 1) for x in ("SPX", "NIFTY", "BTC")})
    ph = df["phase"].dropna()
    g = (ph != ph.shift()).cumsum()
    runs = ph.groupby(g.values).size()
    out["short_runs"] = dict(runs=int(len(runs)), under_10=int((runs < 10).sum()), share_days=round(float(runs[runs < 10].sum() / runs.sum()), 3))
    return out


# ---------------------------------------------------------------- candidates
CANDIDATES = [
    dict(id="spec", label="Spec rules (as approved)", kw={}),
    dict(id="A", label="A · direction band ±2 → ±3", kw=dict(dir_band=3.0)),
    dict(id="B", label="B · direction band ±3 + level band ±1 → ±2", kw=dict(dir_band=3.0, level_band=2.0)),
    dict(id="C", label="C · stress override (VIX and credit both −1: panic 'easers' count 0)", kw=dict(stress_override=True)),
    dict(id="A+C", label="A + C", kw=dict(dir_band=3.0, stress_override=True)),
    # Added after the first run showed the 4-week direction (D20) carries no return information
    # while the score level does: slower direction measures, chosen on design years only.
    dict(id="D", label="D · direction over 60 days (20-day avg score vs 60 days ago), band ±2",
         kw=dict(smooth=20, lookback=60, dir_band=2.0)),
    dict(id="E", label="E · direction over 60 days, band ±2, level band ±2",
         kw=dict(smooth=20, lookback=60, dir_band=2.0, level_band=2.0)),
]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    D = load()
    sigs = build(D)
    cal = calendar()
    S = daily_states(sigs, cal)
    px = asset_prices(D, cal)
    eps = episodes(D)
    spans = {"all": None, "design": (pd.Timestamp("2008-01-01"), DESIGN_END), "test": (DESIGN_END + pd.Timedelta(days=1), cal[-1])}
    report = dict(built=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                  episodes=[dict(start=e["start"].strftime("%Y-%m-%d"), lows=[l.strftime("%Y-%m-%d") for l in e["lows"]],
                                 who=e["who"]) for e in eps], candidates=[])
    print("Episodes (15%+ falls, S&P 500 or Nifty, merged when overlapping):")
    for e in eps:
        print(f"  {e['start'].date()}  low {min(e['lows']).date()}  {', '.join(e['who'])}")
    for c in CANDIDATES:
        df, _, _ = compute(S=S, **c["kw"])
        out = dict(id=c["id"], label=c["label"], kw=c["kw"], results={})
        for sp_name, sp in spans.items():
            res, matrix = run_tests(df, px, eps, sp)
            out["results"][sp_name] = res
            if sp_name == "all":
                out["matrix"] = matrix
        report["candidates"].append(out)
        print(f"\n=== {c['label']}")
        for t in ("T1", "T2", "T3", "T4", "T5", "T6", "T7"):
            line = []
            for sp_name in spans:
                r = out["results"][sp_name][t]
                mark = "" if r["pass_"] is None else (" ✓" if r["pass_"] else " ✗")
                extra = f" (luck {r['luck']:.0%})" if r.get("luck") is not None else ""
                line.append(f"{sp_name}: {r['result']}{mark}{extra}")
            print(f"  {t} {out['results']['all'][t]['name'][:42]:42} " + " | ".join(line))
        print(f"  phase share (all): {out['results']['all']['share']}")
    report["evidence"] = evidence(compute(S=S)[0], px)
    OUT.mkdir(exist_ok=True)
    (OUT / "backtest.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    print(f"\nwrote {OUT / 'backtest.json'}")
    return report


if __name__ == "__main__":
    main()
