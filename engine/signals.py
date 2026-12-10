"""Macro Scorer(TM) v2 - M2 signals.  Idea and concept by Vetrivj.

Each signal turns raw series into a daily state: +1 easing, 0 neutral, -1 tightening,
or NaN when the inputs are not yet available (missing history or averages still warming up).
Every rolling window uses only data up to and including that day: no look-ahead.

    python -m engine.signals          print today's 17 signals and the history check
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .fetch import load, ROOT
from .rules import R, META, ALL, rule_text

MANUAL = ROOT / "data" / "manual.csv"
CAL_START = pd.Timestamp("2008-01-01")
FFILL_DAYS = 5          # a business-day series may be carried forward at most this many days


def sma(s, n):
    return s.rolling(n, min_periods=n).mean()


def tri(up, down, *inputs):
    """+1 where `up`, -1 where `down`, 0 otherwise; NaN where any input is NaN.
    Raises if any day passes both tests (the rules are built so this can never happen)."""
    up, down = up.fillna(False).astype(bool), down.fillna(False).astype(bool)
    both = up & down
    if both.any():
        raise AssertionError(f"rule passes +1 and -1 on {both.sum()} days, first {both.idxmax().date()}")
    state = pd.Series(0.0, index=up.index)
    state[up] = 1.0
    state[down] = -1.0
    valid = pd.concat([x.reindex(up.index) for x in inputs], axis=1).notna().all(axis=1)
    state[~valid] = np.nan
    return state


def align(a, b):
    """Two series on their common dates."""
    df = pd.concat([a.rename("a"), b.rename("b")], axis=1, sort=True).dropna()
    return df["a"], df["b"]


def asof(base, other):
    """`other` carried onto `base` dates using the latest value on or before each date."""
    return other.reindex(base.index.union(other.index)).ffill().reindex(base.index)


# ---------------------------------------------------------------- the signals
# each returns (value series, state series, detail(i) -> str for the reading at index i)
def s_us2y(D, p=R["us2y"]):
    s = D["ust_2y"]
    hi, lo, m = s.rolling(p["win"]).max(), s.rolling(p["win"]).min(), sma(s, p["win"])
    st = tri((s <= hi - p["step"]) & (s < m), (s >= lo + p["step"]) & (s > m), s, hi, m)
    return s, st, lambda i: f"20-day high {hi.iloc[i]:.2f}%, low {lo.iloc[i]:.2f}%, avg {m.iloc[i]:.2f}%"


def s_real10(D, p=R["real10"]):
    s = D["real_10y"]
    hi, lo, m = s.rolling(p["win"]).max(), s.rolling(p["win"]).min(), sma(s, p["win"])
    st = tri((s <= hi - p["step"]) & (s < m), (s >= lo + p["step"]) & (s > m), s, hi, m)
    return s, st, lambda i: f"20-day high {hi.iloc[i]:.2f}%, low {lo.iloc[i]:.2f}%, avg {m.iloc[i]:.2f}%"


def s_hike(D, p=R["hike"]):
    bill = D["ust_3m"]
    ff = asof(bill, D["effr"])
    gap = ((bill - ff) * 100).dropna()
    st = tri(gap < p["cut_bp"], gap > p["hike_bp"], gap)
    return gap, st, lambda i: f"3M bill {bill.reindex(gap.index).iloc[i]:.2f}% vs Fed funds {ff.reindex(gap.index).iloc[i]:.2f}%"


def s_dxy(D, p=R["dxy"]):
    s = D["dxy"]
    m, hi, lo = sma(s, p["avg"]), s.rolling(p["win"]).max(), s.rolling(p["win"]).min()
    st = tri((s < m) & (s <= hi * (1 - p["pct"])), (s > m) & (s >= lo * (1 + p["pct"])), s, m, hi)
    return s, st, lambda i: f"50-day avg {m.iloc[i]:.2f}, 60-day high {hi.iloc[i]:.2f}, low {lo.iloc[i]:.2f}"


def s_wti(D, p=R["wti"]):
    s = D["wti"]
    m = sma(s, p["avg"])
    st = tri(s < m * (1 - p["band"]), s > m * (1 + p["band"]), s, m)
    return s, st, lambda i: f"50-day avg ${m.iloc[i]:.2f} ({(s.iloc[i] / m.iloc[i] - 1) * 100:+.1f}%)"


def s_credit(D, p=R["credit"]):
    hyg, ief = align(D["hyg"], D["ief"])
    r = hyg / ief
    hi = r.rolling(p["win"]).max()
    dd = r / hi - 1
    worst = dd.rolling(p["look"]).min()
    m = sma(r, p["avg"])
    st = tri((worst <= -p["dd"]) & (r > m), (dd <= -p["dd"]) & (r < m), r, worst, m)
    return r, st, lambda i: f"{dd.iloc[i] * 100:+.1f}% vs 60-day high; deepest in 30 days {worst.iloc[i] * 100:.1f}%"


def s_vix(D, p=R["vix"]):
    s = D["vix"]
    pk = s.rolling(p["look"]).max()
    st = tri((pk >= p["spike"]) & (s <= p["fade"] * pk), (s >= p["spike"]) & (s > p["fade"] * pk), s, pk)
    return s, st, lambda i: f"30-day peak {pk.iloc[i]:.2f}"


def s_funding(D, p=R["funding"]):
    f = D["funding"]
    s = f.rolling(p["avg"], min_periods=p["avg"]).mean()
    st = tri(s < 0, s > p["froth"], s)
    return s, st, lambda i: f"latest day {f.reindex(s.index).iloc[i]:.4f}% per 8h"


def s_stable(D, p=R["stable"]):
    s = D["stable"]
    daily = s.asfreq("D").ffill(limit=3)
    c = (daily / daily.shift(p["days"]) - 1).reindex(s.index)
    st = tri(c > p["pct"], c < -p["pct"], c)
    return s, st, lambda i: f"30-day change {c.iloc[i] * 100:+.2f}%"


def s_btc155(D, p=R["btc155"]):
    s = D["btc"]
    m = sma(s, p["avg"])
    slope = m - m.shift(p["slope"])
    st = tri((s > m) & (slope > 0), (s < m) & (slope < 0), s, m, slope)
    return s, st, lambda i: f"155-day avg ${m.iloc[i]:,.0f}, {'rising' if slope.iloc[i] > 0 else 'falling'}"


def s_cbprem(D, p=R["cbprem"]):
    cb, off = align(D["btc_cb"], D["btc_off"])
    prem = ((cb - off) / off * 100).rolling(p["avg"], min_periods=p["avg"]).mean()
    st = tri(prem > p["band"], prem < -p["band"], prem)
    return prem, st, lambda i: f"Coinbase ${cb.iloc[i]:,.0f} vs offshore ${off.iloc[i]:,.0f}"


def _trend(s, avg, slope_n):
    m = sma(s, avg)
    slope = m - m.shift(slope_n)
    return tri((s > m) & (slope > 0), (s < m) & (slope < 0), s, m, slope), m, slope


def s_breadth(D, p=R["breadth"]):
    rsp, spy = align(D["rsp"], D["spy"])
    r = rsp / spy
    st, m, slope = _trend(r, p["avg"], p["slope"])
    return r, st, lambda i: f"50-day avg {m.iloc[i]:.4f}, {'rising' if slope.iloc[i] > 0 else 'falling'}"


def s_usdinr(D, p=R["usdinr"]):
    s = D["usdinr"]
    f, sl = sma(s, p["fast"]), sma(s, p["slow"])
    st = tri((s < f) & (f < sl), (s > f) & (f > sl), s, f, sl)
    return s, st, lambda i: f"20-day avg ₹{f.iloc[i]:.2f}, 50-day avg ₹{sl.iloc[i]:.2f}"


def s_indiavix(D, p=R["indiavix"]):
    s = D["indiavix"]
    m = sma(s, p["avg"])
    st = tri(s < p["low"] * m, s > p["high"] * m, s, m)
    return s, st, lambda i: f"20-day avg {m.iloc[i]:.2f} ({(s.iloc[i] / m.iloc[i] - 1) * 100:+.0f}%)"


def s_nifty(D, p=R["nifty"]):
    s = D["nifty"]
    st, m, slope = _trend(s, p["avg"], p["slope"])
    return s, st, lambda i: f"50-day avg {m.iloc[i]:,.0f}, {'rising' if slope.iloc[i] > 0 else 'falling'}"


# ---------------------------------------------------------------- hand checks
def read_manual():
    """data/manual.csv: date,signal,value  (value -1 / 0 / +1, one row per tick)."""
    if not MANUAL.exists():
        return pd.DataFrame(columns=["date", "signal", "value"])
    df = pd.read_csv(MANUAL, parse_dates=["date"])
    df = df[df["signal"].isin(["etf", "fii"]) & df["value"].isin([-1, 0, 1])]
    return df.sort_values("date")


# ---------------------------------------------------------------- flows (automatic, tick = optional override)
def _three(x, need=3):
    """+1 if the last `need` values are all > 0, -1 if all < 0, else 0 (on x's own dates)."""
    up = (x > 0).astype(int).rolling(need).sum() == need
    dn = (x < 0).astype(int).rolling(need).sum() == need
    return tri(up, dn, x.rolling(need).mean())


def _band(x, b):
    return tri(x > b, x < -b, x)


def _onto(cal, s, limit=FFILL_DAYS):
    return s.reindex(s.index.union(cal)).ffill(limit=limit).reindex(cal)


def s_flow(sid):
    """Daily state from the real flow series; if that source is down, a stand-in fills the days after its
    last reading; a hand tick within its valid days overrides both. Returns states on business days."""
    def f(D, p=R[sid]):
        real = D.get(p["series"])
        cal = pd.bdate_range(CAL_START, pd.Timestamp.today().normalize())
        if real is None or real.empty:
            st_real, last = pd.Series(np.nan, index=cal), None
        else:
            st_real, last = _onto(cal, _three(real, p["days"]), p["stale_days"]), real.index[-1]
        # stand-in (only after the real series ends; history keeps the real data only)
        if sid == "etf":
            px = _onto(cal, D["btc"], 3)
            prem = _onto(cal, (D["btc_cb"] / D["btc_off"] - 1) * 100, 3)
            a, b = _band(px.pct_change(3, fill_method=None) * 100, p["px_band"]), _three(prem, p["days"])
        else:
            n = _onto(cal, D["nifty"], 3).shift(1)             # NSDL reporting day = trades up to the day before
            u = _onto(cal, D["usdinr"], 3).shift(1)
            a = _band(n.pct_change(3, fill_method=None) * 100, p["px_band"])
            b = _band(-u.pct_change(3, fill_method=None) * 100, p["fx_band"])
        proxy = a.where(a == b, 0.0).where(a.notna() & b.notna())
        after = cal > (last if last is not None else pd.Timestamp.min)
        st = st_real.copy()
        src = pd.Series("real", index=cal)
        fill = st.isna() & after
        st[fill], src[fill] = proxy[fill], "stand-in"
        # hand tick override
        ticks = read_manual()
        ticks = ticks[ticks["signal"] == sid]
        if not ticks.empty:
            t = ticks.drop_duplicates("date", keep="last").set_index("date")["value"].astype(float)
            days = pd.date_range(t.index.min(), cal[-1], freq="D")
            t = t.reindex(days).ffill(limit=p["valid_days"] - 1).reindex(cal)
            st[t.notna()], src[t.notna()] = t[t.notna()], "your tick"
        src[st.isna()] = "no data"
        value = real.reindex(cal) if real is not None else pd.Series(np.nan, index=cal)
        value = value.where(value.index <= (last or cal[0]))
        unit = "$m" if sid == "etf" else "₹ cr"

        def detail(i):
            d = cal[min(i, len(cal) - 1)]
            s = src.iloc[-1]
            if s == "real" and real is not None:
                tail = real[real.index <= d].tail(p["days"])
                vals = ", ".join(f"{v:+,.0f}" for v in tail)
                return f"last {p['days']} days {vals} {unit} ({p['source']})"
            if s == "stand-in":
                return (f"{p['source']} not updated since {last.date() if last is not None else '-'}: "
                        f"stand-in ({p['proxy']}); weak, see Blueprint")
            if s == "your tick":
                return "your hand tick (overrides the automatic reading for 7 days)"
            return "no data"
        st = st.where(st.notna())
        st.attrs["source"] = src
        return value, st, detail
    return f


FUNCS = {"us2y": s_us2y, "hike": s_hike, "dxy": s_dxy, "real10": s_real10, "wti": s_wti, "credit": s_credit,
         "vix": s_vix, "funding": s_funding, "stable": s_stable, "btc155": s_btc155, "cbprem": s_cbprem,
         "breadth": s_breadth, "etf": s_flow("etf"), "usdinr": s_usdinr, "indiavix": s_indiavix,
         "nifty": s_nifty, "fii": s_flow("fii")}


# ---------------------------------------------------------------- since + build
def since(state):
    """(start date, days) of the current state run on the series' own dates."""
    s = state.dropna()
    if s.empty:
        return None, None
    cur = s.iloc[-1]
    changed = s[s != cur]
    start = s[s.index > changed.index[-1]].index[0] if len(changed) else s.index[0]
    return start.strftime("%Y-%m-%d"), int((s.index[-1] - start).days)


def build(D=None):
    """All 17 signals. Returns {id: dict(value, state, detail, ...)} on each signal's native dates."""
    D = D or load()
    out = {}
    for sid in ALL:
        value, state, detail = FUNCS[sid](D)
        g, name, unit, nd = META[sid]
        up, down, zero = rule_text(sid)
        out[sid] = dict(id=sid, group=g, name=name, unit=unit, nd=nd, value=value, state=state, detail=detail,
                        rule_up=up, rule_down=down, rule_zero=zero)
    return out


def calendar(end=None):
    """Business-day calendar the engine scores on."""
    return pd.bdate_range(CAL_START, end or pd.Timestamp.today().normalize())


def daily_states(sigs, cal=None):
    """DataFrame (calendar x signal) of states, each carried forward at most FFILL_DAYS days."""
    cal = cal if cal is not None else calendar()
    cols = {}
    for sid, x in sigs.items():
        s = x["state"]
        if s.empty:
            cols[sid] = pd.Series(np.nan, index=cal)
            continue
        if sid in ("etf", "fii"):          # already daily, expiry handled by valid_days
            cols[sid] = s.reindex(cal)
            continue
        full = s.reindex(s.index.union(cal)).ffill(limit=FFILL_DAYS)
        cols[sid] = full.reindex(cal)
    return pd.DataFrame(cols)


def latest_row(x):
    """Today's reading of one signal as a plain dict (for state.json)."""
    v, st = x["value"].dropna(), x["state"].dropna()
    if st.empty:
        return dict(id=x["id"], group=x["group"], signal=x["name"], state=None, value=None, unit=x["unit"],
                    as_of=None, since=None, days_in_state=None, chg_1w=None, detail="no data",
                    rule_up=x["rule_up"], rule_down=x["rule_down"], rule_zero=x["rule_zero"])
    i = len(x["value"]) - 1 if not v.empty else None
    week = v[v.index <= v.index[-1] - pd.Timedelta(days=7)] if not v.empty else v
    sd, days = since(x["state"])
    try:
        det = x["detail"](x["value"].index.get_loc(v.index[-1]))
    except Exception:  # noqa: BLE001
        det = ""
    return dict(id=x["id"], group=x["group"], signal=x["name"], state=int(st.iloc[-1]),
                value=round(float(v.iloc[-1]), x["nd"]) if not v.empty else None, unit=x["unit"],
                as_of=st.index[-1].strftime("%Y-%m-%d"), since=sd, days_in_state=days,
                chg_1w=round(float(v.iloc[-1] - week.iloc[-1]), x["nd"]) if len(week) else None,
                detail=det, rule_up=x["rule_up"], rule_down=x["rule_down"], rule_zero=x["rule_zero"])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sigs = build()
    print(f"{'signal':38} {'value':>10}  state  since       detail")
    for sid, x in sigs.items():
        r = latest_row(x)
        stt = {1: "+1", 0: " 0", -1: "-1", None: " ·"}[r["state"]]
        print(f"{x['name'][:38]:38} {str(r['value']):>10}  {stt}    {r['since'] or '-':10}  {r['detail']}")
    df = daily_states(sigs)
    print("\nShare of days since 2008 (+1 / 0 / -1 / no data):")
    for sid in df:
        c = df[sid]
        n = len(c)
        print(f"  {sid:9} +1 {(c == 1).sum() / n:5.0%}   0 {(c == 0).sum() / n:5.0%}   -1 {(c == -1).sum() / n:5.0%}   "
              f"n/a {c.isna().sum() / n:5.0%}")
