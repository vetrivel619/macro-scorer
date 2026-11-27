"""Macro Scorer(TM) v2 - M3 score, phase and alarms.  Idea and concept by Vetrivj.

Implements Design Specification chapters 4 (scoring), 6 (phase engine) and 7 (alarms):
    S      daily core score from the 12 automatic signals, scaled to 12 when some are missing (n >= 7)
    S5     5-day average of S                      D20   S5 today - S5 20 trading days ago
    Level  '+' if S5 >= +1, '-' if S5 <= -1, else keep yesterday's
    Dir    'up' if D20 >= +2, 'down' if D20 <= -2, else keep yesterday's
    Phase  (-,down) Squeeze  (-,up) Easing  (+,up) Expansion  (+,down) Tightening

    python -m engine.score          today's reading + history summary
"""
import sys

import numpy as np
import pandas as pd

from .fetch import OUT
from .rules import CORE_AUTO, INDIA_AUTO
from .signals import build, daily_states, calendar

MIN_COVERAGE = 7
LEVEL_BAND, DIR_BAND = 1.0, 2.0
SMOOTH, LOOKBACK = 5, 20
ALARM_LEGS = ["us2y", "dxy", "etf"]
ALARM_WINDOW = 14                       # calendar days between the earliest and latest leg 'since'
LOOP = ["Expansion", "Tightening", "Squeeze", "Easing"]
PHASE_OF = {("+", "up"): "Expansion", ("+", "down"): "Tightening", ("-", "down"): "Squeeze", ("-", "up"): "Easing"}


def strength(s5):
    a = abs(s5)
    if np.isnan(a):
        return None
    return "dead band" if a < 1 else "mild" if a < 4 else "firm" if a < 8 else "strong"


def run_start(col):
    """For each day, the date the current value (+1/0/-1) of this state column began."""
    c = col.copy()
    key = c.fillna(-9)
    grp = (key != key.shift()).cumsum()
    start = pd.Series(c.index, index=c.index).groupby(grp.values).transform("first")
    start[c.isna()] = pd.NaT
    return start


def phases(s5, d20, level_band=LEVEL_BAND, dir_band=DIR_BAND):
    """Phase series with the dead bands (hysteresis). None until both level and direction are known."""
    L = R = None
    out_l, out_r, out_p = [], [], []
    for a, d in zip(s5.values, d20.values):
        if not np.isnan(a):
            if a >= level_band:
                L = "+"
            elif a <= -level_band:
                L = "-"
        if not np.isnan(d):
            if d >= dir_band:
                R = "up"
            elif d <= -dir_band:
                R = "down"
        out_l.append(L)
        out_r.append(R)
        out_p.append(PHASE_OF.get((L, R)))
    return pd.Series(out_l, s5.index), pd.Series(out_r, s5.index), pd.Series(out_p, s5.index, dtype="object")


def days_in(phase):
    key = phase.fillna("none")
    grp = (key != key.shift()).cumsum()
    return phase.groupby(grp.values).cumcount() + 1


def next_step(ph, s5, d20):
    """Next phase in the loop and what must happen to reach it."""
    if ph is None:
        return None, None
    nxt = LOOP[(LOOP.index(ph) + 1) % 4]
    need = {"Expansion": ("4-week change", -DIR_BAND, d20, "fall to"),
            "Tightening": ("5-day score", -LEVEL_BAND, s5, "fall to"),
            "Squeeze": ("4-week change", DIR_BAND, d20, "rise to"),
            "Easing": ("5-day score", LEVEL_BAND, s5, "rise to")}[ph]
    what, target, now, verb = need
    return nxt, dict(measure=what, verb=verb, target=target, now=round(float(now), 2),
                     gap=round(abs(float(now) - target), 2),
                     text=f"{nxt} needs the {what} to {verb} {target:+g} (now {now:+.1f})")


def alarm(states, side, legs, starts):
    """Status per day for one side (+1 turn up, -1 turn down): Off / Watch / Fired (+ legs on)."""
    on = pd.concat([(states[l] == side) for l in legs], axis=1)
    on.columns = legs
    n_on = on.sum(axis=1)
    st = pd.DataFrame({l: starts[l].where(on[l]) for l in legs})
    spread = (st.max(axis=1) - st.min(axis=1)).dt.days
    full = n_on == len(legs)
    fired = full & (spread <= ALARM_WINDOW)
    status = pd.Series("Off", index=states.index)
    status[n_on >= len(legs) - 1] = "Watch"
    status[fired] = "Fired"
    return status, n_on


# Candidate rule for the backtest only (off in the live spec): during acute stress (VIX and credit both -1)
# the signals that also 'ease' in a panic count 0 instead of +1.
PANIC_EASERS = ["us2y", "hike", "real10", "wti", "funding", "stable", "cbprem"]


def compute(sigs=None, cal=None, level_band=LEVEL_BAND, dir_band=DIR_BAND, smooth=SMOOTH,
            stress_override=False, S=None, lookback=LOOKBACK):
    """Daily frame since 2008 with every score, phase and alarm field.
    Defaults are the Design Specification rules; the other arguments exist for backtest candidates."""
    if S is None:
        sigs = sigs or build()
        cal = cal if cal is not None else calendar()
        S = daily_states(sigs, cal)
    S_raw = S
    S = S.copy()
    if stress_override:
        acute = (S["vix"] == -1) & (S["credit"] == -1)
        for c in PANIC_EASERS:
            S.loc[acute & (S[c] == 1), c] = 0.0
    core = S[CORE_AUTO]
    n = core.notna().sum(axis=1)
    s_auto = core.sum(axis=1, min_count=1)
    s_adj = (s_auto * 12 / n).where(n >= MIN_COVERAGE)
    s5 = s_adj.rolling(smooth, min_periods=smooth).mean()
    d20 = s5 - s5.shift(lookback)
    L, R, ph = phases(s5, d20, level_band, dir_band)
    df = pd.DataFrame({"s_auto": s_auto, "n": n, "s": s_adj, "s5": s5, "d20": d20, "level": L, "dir": R, "phase": ph})
    df["days_in_phase"] = days_in(ph).where(ph.notna())
    df["strength"] = s5.map(strength)
    df["s_core"] = s_adj + S["etf"].fillna(0)                 # live score incl. ETF tick (history: no ticks)
    india = S[INDIA_AUTO + ["fii"]]
    df["india"] = india.sum(axis=1, min_count=1)
    df["india_n"] = india.notna().sum(axis=1)
    starts = {c: run_start(S_raw[c]) for c in S_raw}          # alarms always use the raw signal states
    for side, name in ((1, "up"), (-1, "down")):
        df[f"alarm_{name}"], df[f"alarm_{name}_legs"] = alarm(S_raw, side, ALARM_LEGS, starts)
        df[f"alarm2_{name}"], _ = alarm(S_raw, side, ALARM_LEGS[:2], starts)   # backtest version: 2Y + DXY
    return df, S_raw, starts


def today(df, S, starts):
    """Today's reading as a dict (for state.json)."""
    r = df.dropna(subset=["s5"]).iloc[-1]
    d = r.name
    nxt, how = next_step(r["phase"], r["s5"], r["d20"])
    since = df.loc[df["phase"] == r["phase"]].index
    ph_start = d - pd.Timedelta(days=0)
    if r["phase"] is not None:
        grp = (df["phase"] != df["phase"].shift()).cumsum()
        ph_start = df.index[grp == grp.loc[d]][0]
    legs = lambda side: [dict(id=l, state=None if pd.isna(S.loc[d, l]) else int(S.loc[d, l]),
                              on=bool(S.loc[d, l] == side),
                              since=None if pd.isna(starts[l].loc[d]) else starts[l].loc[d].strftime("%Y-%m-%d"))
                         for l in ALARM_LEGS]
    cadence = "weekly" if r["phase"] == "Expansion" and r["strength"] in ("firm", "strong") else "every morning"
    return dict(
        asof=d.strftime("%Y-%m-%d"), coverage=f"{int(r['n'])}/12",
        score=dict(s=round(float(r["s"]), 2), s_auto=int(r["s_auto"]), s_core=round(float(r["s_core"]), 2),
                   s5=round(float(r["s5"]), 2), d20=round(float(r["d20"]), 2), strength=r["strength"]),
        phase=dict(name=r["phase"], since=ph_start.strftime("%Y-%m-%d"), days=int(r["days_in_phase"]),
                   level=r["level"], dir=r["dir"], next=nxt, next_needs=how, cadence=cadence),
        alarms={"up": dict(status=r["alarm_up"], legs=legs(1)), "down": dict(status=r["alarm_down"], legs=legs(-1))},
        india=dict(score=None if pd.isna(r["india"]) else int(r["india"]), coverage=f"{int(r['india_n'])}/4"),
    )


def summary(df):
    ph = df["phase"].dropna()
    ch = ph[ph != ph.shift()].iloc[1:]
    years = (ph.index[-1] - ph.index[0]).days / 365.25
    order_ok = sum(1 for a, b in zip(ph[ph != ph.shift()].values[:-1], ch.values)
                   if LOOP[(LOOP.index(a) + 1) % 4] == b)
    return dict(first_phase_day=ph.index[0].strftime("%Y-%m-%d"), changes=len(ch),
                changes_per_year=round(len(ch) / years, 1),
                in_loop_order=f"{order_ok}/{len(ch)} ({order_ok / max(len(ch), 1):.0%})",
                share={p: f"{(ph == p).mean():.0%}" for p in LOOP})


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    df, S, starts = compute()
    t = today(df, S, starts)
    p, sc = t["phase"], t["score"]
    print(f"As of {t['asof']}  coverage {t['coverage']}")
    print(f"  Score S {sc['s']:+.2f} (raw {sc['s_auto']:+d})   S5 {sc['s5']:+.2f}   D20 {sc['d20']:+.2f}   strength {sc['strength']}")
    print(f"  Phase {p['name']}  since {p['since']} ({p['days']} trading days)  level {p['level']} dir {p['dir']}")
    print(f"  Next: {p['next_needs']['text'] if p['next_needs'] else '-'}   check {p['cadence']}")
    for k, a in t["alarms"].items():
        print(f"  Turn-{k} alarm: {a['status']:5}  " + "  ".join(
            f"{l['id']}={'·' if l['state'] is None else l['state']:+}" if l['state'] is not None else f"{l['id']}=·" for l in a["legs"]))
    print(f"  India {t['india']['score']:+d} ({t['india']['coverage']})")
    print("\nHistory:", summary(df))
    print("\nPhase runs since 2008 (start, phase, trading days):")
    ph = df["phase"]
    grp = (ph != ph.shift()).cumsum()
    runs = df.groupby(grp.values).agg(start=("phase", lambda x: x.index[0]), phase=("phase", "first"),
                                      days=("phase", "size")).dropna()
    for _, r in runs.iterrows():
        print(f"  {r['start'].date()}  {r['phase']:10} {r['days']:4}")
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "score_history.csv", date_format="%Y-%m-%d", float_format="%.3f")
