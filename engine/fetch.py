"""Macro Scorer(TM) v2 - M1 data layer.  Idea and concept by Vetrivj.

Downloads every series the engine needs, keeps a CSV cache per series in data/cache/,
and on later runs only fetches recent days (with an overlap so revised values are refreshed).
A failed fetch never overwrites the cache.

    python -m engine.fetch            update all series (backfills to 2008 on first run)
    python -m engine.fetch --full     ignore cache, refetch everything
"""
import io
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "cache"
OUT = ROOT / "out"
START = pd.Timestamp("2007-06-01")      # backtest starts Jan 2008; extra months warm up 155-day averages
OVERLAP_DAYS = 14                       # refetch this many recent days on every update
UA = {"User-Agent": "Mozilla/5.0"}
UA_TOOL = {"User-Agent": "macro-scorer/1.0 (once-a-day research build)"}   # honest name; DefiLlama and NSDL refuse the bare "Mozilla/5.0"
TODAY = pd.Timestamp(datetime.now(timezone.utc).date())


# ---------------------------------------------------------------- http
def get(url, params=None, tries=3, timeout=45, headers=None):
    last = None
    for i in range(tries):
        try:
            r = requests.get(url, params=params, headers=headers or UA, timeout=timeout)
            r.raise_for_status()
            return r
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(2 * (i + 1))
    raise RuntimeError(f"{url}: {last}")


def post(url, body, tries=3):
    last = None
    for i in range(tries):
        try:
            r = requests.post(url, json=body, headers=UA, timeout=45)
            r.raise_for_status()
            return r.json()
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(2 * (i + 1))
    raise RuntimeError(f"{url}: {last}")


def ms(ts):
    return int(pd.Timestamp(ts).tz_localize("UTC").timestamp() * 1000)


def clean(s):
    s = pd.to_numeric(s, errors="coerce").dropna()
    s.index = pd.to_datetime(s.index).normalize()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s.astype("float64")


# ---------------------------------------------------------------- source fetchers (start -> Series)
def yahoo(sym, adjusted=False):
    def f(start):
        p1 = int(pd.Timestamp(start).tz_localize("UTC").timestamp())
        p2 = int(time.time()) + 86400
        d = get(f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}",
                {"period1": p1, "period2": p2, "interval": "1d", "includeAdjustedClose": "true",
                 "events": "div,split"}).json()["chart"]["result"][0]
        if not d.get("timestamp"):
            return pd.Series(dtype="float64")
        # convert with the exchange's real time zone (handles summer time); a fixed gmtoffset
        # shifts midnight-stamped futures/FX bars one day early during DST
        tz = d["meta"].get("exchangeTimezoneName") or "UTC"
        idx = (pd.to_datetime(d["timestamp"], unit="s", utc=True).tz_convert(tz)
               .normalize().tz_localize(None))
        if adjusted and d["indicators"].get("adjclose"):
            vals = d["indicators"]["adjclose"][0]["adjclose"]
        else:
            vals = d["indicators"]["quote"][0]["close"]
        return clean(pd.Series(vals, index=idx))
    return f


_TSY = {}


def _treasury_year(kind, yr):
    key = (kind, yr)
    if key not in _TSY:
        url = ("https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
               f"daily-treasury-rates.csv/{yr}/all?type={kind}&field_tdr_date_value={yr}&page&_format=csv")
        df = pd.read_csv(io.StringIO(get(url, timeout=90).text))
        df["Date"] = pd.to_datetime(df["Date"], format="%m/%d/%Y")
        _TSY[key] = df.set_index("Date").sort_index()
    return _TSY[key]


def treasury(kind, col):
    def f(start):
        frames = [_treasury_year(kind, y) for y in range(pd.Timestamp(start).year, TODAY.year + 1)]
        df = pd.concat(frames)
        if col not in df:
            raise RuntimeError(f"column {col!r} missing from Treasury {kind}")
        return clean(df[col])
    return f


def effr(start):
    rows = {}
    s = pd.Timestamp(start)
    while s <= TODAY:
        e = min(s + pd.DateOffset(years=2), TODAY)
        j = get("https://markets.newyorkfed.org/api/rates/unsecured/effr/search.json",
                {"startDate": s.strftime("%Y-%m-%d"), "endDate": e.strftime("%Y-%m-%d")}).json()
        for r in j.get("refRates", []):
            rows[r["effectiveDate"]] = r["percentRate"]
        s = e + pd.Timedelta(days=1)
    return clean(pd.Series(rows))


def binance_funding(start):
    """BTCUSDT perpetual funding, daily mean in % per 8h. Binance began Sep 2019."""
    t0 = max(ms(start), ms("2019-09-01"))
    rows = []
    while True:
        j = get("https://fapi.binance.com/fapi/v1/fundingRate",
                {"symbol": "BTCUSDT", "startTime": t0, "limit": 1000}).json()
        if not j:
            break
        rows += j
        last = j[-1]["fundingTime"]
        if len(j) < 1000 or last <= t0:
            break
        t0 = last + 1
    df = pd.DataFrame(rows)
    df["d"] = pd.to_datetime(df["fundingTime"], unit="ms").dt.normalize()
    df["r"] = df["fundingRate"].astype(float) * 100
    return clean(df.groupby("d")["r"].mean())


def hyperliquid_funding(start):
    """Fallback: Hyperliquid BTC hourly funding x8 -> % per 8h (history from 2023)."""
    t0 = max(ms(start), ms("2023-05-01"))
    rows = []
    while True:
        batch = post("https://api.hyperliquid.xyz/info", {"type": "fundingHistory", "coin": "BTC", "startTime": t0})
        if not batch:
            break
        rows += batch
        nxt = batch[-1]["time"] + 1
        if nxt <= t0 or len(batch) < 2 or nxt > time.time() * 1000:
            break
        t0 = nxt
    df = pd.DataFrame(rows)
    df["d"] = pd.to_datetime(df["time"], unit="ms").dt.normalize()
    df["r"] = df["fundingRate"].astype(float) * 100 * 8
    return clean(df.groupby("d")["r"].mean())


def binance_btc(start):
    """BTCUSDT spot daily close (Binance began Aug 2017)."""
    t0 = max(ms(start), ms("2017-08-01"))
    rows = {}
    while True:
        j = get("https://api.binance.com/api/v3/klines",
                {"symbol": "BTCUSDT", "interval": "1d", "startTime": t0, "limit": 1000}).json()
        if not j:
            break
        for k in j:
            rows[pd.to_datetime(k[0], unit="ms")] = float(k[4])
        if len(j) < 1000:
            break
        t0 = j[-1][0] + 86400000
    return clean(pd.Series(rows))


def hyperliquid_btc(start):
    t0 = max(ms(start), ms("2023-05-01"))
    j = post("https://api.hyperliquid.xyz/info",
             {"type": "candleSnapshot", "req": {"coin": "BTC", "interval": "1d", "startTime": t0}})
    return clean(pd.Series({pd.to_datetime(c["t"], unit="ms"): float(c["c"]) for c in j}))


def coinbase_btc(start):
    """Coinbase BTC-USD daily close, 300 candles per request (history from Jul 2015)."""
    s = max(pd.Timestamp(start), pd.Timestamp("2015-07-20"))
    rows = {}
    while s <= TODAY:
        e = min(s + pd.Timedelta(days=299), TODAY + pd.Timedelta(days=1))
        j = get("https://api.exchange.coinbase.com/products/BTC-USD/candles",
                {"granularity": 86400, "start": s.strftime("%Y-%m-%dT00:00:00Z"),
                 "end": e.strftime("%Y-%m-%dT00:00:00Z")}).json()
        for c in j:
            rows[pd.to_datetime(c[0], unit="s")] = float(c[4])
        s = e + pd.Timedelta(days=1)
        time.sleep(0.35)
    return clean(pd.Series(rows))


def stablecoins(start):
    j = get("https://stablecoins.llama.fi/stablecoincharts/all").json()
    s = pd.Series({pd.to_datetime(int(r["date"]), unit="s"): r.get("totalCirculatingUSD", {}).get("peggedUSD")
                   for r in j}) / 1e9
    return clean(s)


def defillama_etf_flows(start):
    """US spot Bitcoin ETF daily net flow, $ million (all funds; DefiLlama ETF page, history from Jan 2024).
    The page embeds its full flow table as JSON; no key needed."""
    import re
    t = get("https://defillama.com/etfs", headers=UA_TOOL).text
    m = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', t, re.S)
    if not m:
        raise RuntimeError("DefiLlama ETF page: data block not found (page layout changed?)")
    flows = json.loads(m.group(1))["props"]["pageProps"]["flows"]["data"]["flows"]
    s = pd.Series({pd.to_datetime(int(r["date"]), unit="s"): r.get("Bitcoin") for r in flows.values()}) / 1e6
    return clean(s)


NSDL_ARCHIVE = "https://www.fpi.nsdl.co.in/web/Reports/Archive.aspx"


def _nsdl_num(x):
    x = x.replace(",", "").strip()
    v = float(x.strip("()"))
    return -v if x.startswith("(") else v


def _nsdl_month(sess, day):
    """Daily FPI equity net (Rs crore) for the month of `day`, reporting dates 1st..day (NSDL Archive report).
    From 2012-ish NSDL splits equity into 'Stock Exchange' and 'Primary market & others': the exchange line is used.
    Earlier months have one 'Equity' line (exchange + primary together)."""
    import html
    import re
    t = sess.get(NSDL_ARCHIVE, headers=UA_TOOL, timeout=45)
    t.raise_for_status()
    f = {m.group(1): html.unescape(m.group(2)) for m in
         re.finditer(r'<input type="hidden" name="([^"]+)" id="[^"]*" value="([^"]*)"', t.text)}
    d = pd.Timestamp(day).strftime("%d-%b-%Y")
    f.update(__EVENTTARGET="btnSubmit1", __EVENTARGUMENT="", hdnDate=d, txtDate=d)
    r = sess.post(NSDL_ARCHIVE, data=f, headers=UA_TOOL, timeout=45)
    r.raise_for_status()
    txt = re.sub(r"<script.*?</script>", "", r.text, flags=re.S)
    txt = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", txt)))
    if "Daily Trends in FPI Investments" not in txt:
        raise RuntimeError(f"NSDL {d}: report table not found")
    n = r"([\d,.()]+)"
    rows = re.findall(rf"(\d{{2}}-[A-Z][a-z]{{2}}-\d{{4}}) Equity Stock Exchange {n} {n} {n}", txt)
    if not rows:
        rows = re.findall(rf"(\d{{2}}-[A-Z][a-z]{{2}}-\d{{4}}) Equity {n} {n} {n}", txt)
    return {pd.to_datetime(a, format="%d-%b-%Y"): _nsdl_num(net) for a, _, _, net in rows}


def nsdl_fii(start):
    """FPI net investment in Indian equity via the stock exchanges, Rs crore per reporting day (NSDL, official).
    One request per month; a reporting date covers FPI trades up to the previous trading day."""
    sess = requests.Session()
    rows = {}
    m = pd.Timestamp(start).to_period("M")
    while m <= TODAY.to_period("M"):
        day = min(m.to_timestamp(how="end").normalize(), TODAY)
        rows.update(_nsdl_month(sess, day))
        m += 1
        time.sleep(1.0)
    return clean(pd.Series(rows))


def despike(s, window=11, limit=3.0):
    """Drop isolated bad prints: points more than `limit`x away from the centred rolling median.
    Used on ETF prices, where Yahoo leaves 1-2 unadjusted days around unit splits."""
    if len(s) < window:
        return s
    med = s.rolling(window, center=True, min_periods=3).median()
    ratio = s / med
    bad = (ratio > limit) | (ratio < 1 / limit)
    return s[~bad]


def first_ok(*fns):
    """Try sources in order; returns (series, name of source used)."""
    def f(start):
        errs = []
        for name, fn in fns:
            try:
                s = fn(start)
                if len(s):
                    return s, name
                errs.append(f"{name}: empty")
            except Exception as e:  # noqa: BLE001
                errs.append(f"{name}: {e}")
        raise RuntimeError(" | ".join(errs))
    return f


# ---------------------------------------------------------------- the series registry
# name: (fetcher, kind, used_for, expected_start)
#   kind 'b' = business-day series, 'c' = 7-day (crypto) series
TS_NOM, TS_REAL = "daily_treasury_yield_curve", "daily_treasury_real_yield_curve"
SERIES = {
    # --- core macro
    "ust_2y":    (treasury(TS_NOM, "2 Yr"), "b", "signal us2y", "1990"),
    "ust_3m":    (treasury(TS_NOM, "3 Mo"), "b", "signal hike", "1990"),
    "effr":      (effr, "b", "signal hike", "2000"),
    "dxy":       (yahoo("DX-Y.NYB"), "b", "signal dxy", "1985"),
    "real_10y":  (treasury(TS_REAL, "10 YR"), "b", "signal real10", "2003"),
    "wti":       (yahoo("CL=F"), "b", "signal wti", "2000"),
    # --- stress
    "hyg":       (yahoo("HYG", adjusted=True), "b", "signal credit", "2007-04"),
    "ief":       (yahoo("IEF", adjusted=True), "b", "signal credit / bond proxy", "2002"),
    "vix":       (yahoo("^VIX"), "b", "signal vix", "1990"),
    # --- crypto
    "funding":   (first_ok(("Binance", binance_funding), ("Hyperliquid", hyperliquid_funding)), "c", "signal funding", "2019-09"),
    "stable":    (stablecoins, "c", "signal stable", "2017"),
    "btc":       (yahoo("BTC-USD"), "c", "signal btc155 / asset BTC", "2014-09"),
    "btc_cb":    (coinbase_btc, "c", "signal cbprem", "2015-07"),
    "btc_off":   (first_ok(("Binance", binance_btc), ("Hyperliquid", hyperliquid_btc)), "c", "signal cbprem", "2017-08"),
    "etf_flows": (defillama_etf_flows, "b", "signal etf (auto, replaces hand check)", "2024-01"),
    # --- breadth
    "rsp":      (yahoo("RSP", adjusted=True), "b", "signal breadth", "2003"),
    "spy":       (yahoo("SPY", adjusted=True), "b", "signal breadth", "1993"),
    # --- India
    "usdinr":    (yahoo("INR=X"), "b", "signal usdinr / INR conversion", "2003"),
    "indiavix":  (yahoo("^INDIAVIX"), "b", "signal indiavix", "2008-03"),
    "nifty":     (yahoo("^NSEI"), "b", "signal nifty / proxy NIFTYBEES", "2007-09"),
    "fii_flows": (nsdl_fii, "b", "signal fii (auto, replaces hand check)", "2007-06"),
    # --- reference prices (test episodes, overlays)
    "spx":       (yahoo("^GSPC"), "b", "backtest episodes", "1985"),
    "gold":      (yahoo("GC=F"), "b", "proxy GOLDBEES / overlay", "2000"),
    "silver":    (yahoo("SI=F"), "b", "proxy SILVERBEES", "2000"),
    "ndx":       (yahoo("^NDX"), "b", "proxy MON100", "1985"),
    "cnx_psubank": (yahoo("^CNXPSUBANK"), "b", "proxy PSUBNKBEES", "2011"),
    "cnx_it":    (yahoo("^CNXIT"), "b", "proxy ITBEES", "2007-09"),
    "cnx_energy": (yahoo("^CNXENERGY"), "b", "proxy CPSEETF", "2011"),
    # --- your ETFs (adjusted for splits and dividends)
    "LIQUIDBEES": (yahoo("LIQUIDBEES.NS", adjusted=True), "b", "asset", "2008"),
    "GILT5YBEES": (yahoo("GILT5YBEES.NS", adjusted=True), "b", "asset", "2021"),
    "GOLDBEES":  (yahoo("GOLDBEES.NS", adjusted=True), "b", "asset", "2008"),
    "SILVERBEES": (yahoo("SILVERBEES.NS", adjusted=True), "b", "asset", "2022"),
    "NIFTYBEES": (yahoo("NIFTYBEES.NS", adjusted=True), "b", "asset", "2008"),
    "PSUBNKBEES": (yahoo("PSUBNKBEES.NS", adjusted=True), "b", "asset", "2008"),
    "ITBEES":    (yahoo("ITBEES.NS", adjusted=True), "b", "asset", "2020"),
    "CPSEETF":   (yahoo("CPSEETF.NS", adjusted=True), "b", "asset", "2014"),
    "MON100":    (yahoo("MON100.NS", adjusted=True), "b", "asset", "2011"),
}


DESPIKE = {"GILT5YBEES", "GOLDBEES", "SILVERBEES", "NIFTYBEES", "PSUBNKBEES", "ITBEES", "CPSEETF", "MON100",
           "LIQUIDBEES", "cnx_psubank", "cnx_it", "cnx_energy"}
# Data before these dates is incomplete at the source and is not used.
VALID_FROM = {"stable": "2020-01-01"}   # DefiLlama adds chains through 2018-19; totals undercount until then


# ---------------------------------------------------------------- cache
def cache_path(name):
    return CACHE / f"{name}.csv"


def read_cache(name):
    p = cache_path(name)
    if not p.exists():
        return None
    df = pd.read_csv(p, parse_dates=["date"])
    return clean(df.set_index("date")["value"])


def write_cache(name, s):
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = cache_path(name).with_suffix(".tmp")
    s.rename("value").rename_axis("date").to_csv(tmp, date_format="%Y-%m-%d")
    tmp.replace(cache_path(name))


def update(name, full=False):
    """Fetch new days for one series and merge into its cache. Returns (series, info dict)."""
    fn, kind, used, _ = SERIES[name]
    old = None if full else read_cache(name)
    start = START if old is None or old.empty else old.index[-1] - pd.Timedelta(days=OVERLAP_DAYS)
    info = {"name": name, "source": None, "error": None, "new_rows": 0}
    try:
        res = fn(start)
        new, src = res if isinstance(res, tuple) else (res, None)
        info["source"] = src
        if old is not None and not old.empty:
            merged = pd.concat([old[old.index < new.index.min()] if len(new) else old, new]) if len(new) else old
        else:
            merged = new
        merged = clean(merged)
        merged = merged[merged.index >= pd.Timestamp(VALID_FROM.get(name, START))]
        if name in DESPIKE:
            merged = despike(merged)
        info["new_rows"] = int(len(merged) - (0 if old is None else len(old)))
        if len(merged):
            write_cache(name, merged)
        return merged, info
    except Exception as e:  # noqa: BLE001
        info["error"] = str(e)[:300]
        return old, info


def gaps(s, kind):
    """Largest gap and count of unusual gaps (business: > 5 days, crypto: > 2 days)."""
    if s is None or len(s) < 2:
        return None, 0
    d = s.index.to_series().diff().dt.days.dropna()
    limit = 5 if kind == "b" else 2
    big = d[d > limit]
    worst = d.idxmax() if len(d) else None
    return ({"days": int(d.max()), "ending": worst.strftime("%Y-%m-%d")} if worst is not None else None), int(len(big))


def load(names=None):
    """Read cached series (no network). Used by the rest of the engine."""
    return {n: read_cache(n) for n in (names or SERIES)}


def run(full=False):
    report = []
    for name, (_, kind, used, expected) in SERIES.items():
        s, info = update(name, full)
        worst, nbig = gaps(s, kind)
        stale = None
        if s is not None and len(s):
            stale = int((TODAY - s.index[-1]).days)
        row = {**info, "used_for": used, "kind": kind, "expected_start": expected,
               "first": s.index[0].strftime("%Y-%m-%d") if s is not None and len(s) else None,
               "last": s.index[-1].strftime("%Y-%m-%d") if s is not None and len(s) else None,
               "rows": int(len(s)) if s is not None else 0, "days_old": stale,
               "largest_gap": worst, "unusual_gaps": nbig}
        report.append(row)
        flag = "ERR " if info["error"] else ("OLD " if stale is not None and stale > 5 else "ok  ")
        print(f"{flag}{name:12} {row['first'] or '-':10} → {row['last'] or '-':10} rows={row['rows']:5}  "
              f"gap={worst['days'] if worst else '-':>4}d  odd_gaps={nbig:3}  {info['source'] or ''} "
              f"{('ERROR ' + info['error']) if info['error'] else ''}")
    OUT.mkdir(exist_ok=True)
    (OUT / "data_report.json").write_text(json.dumps(
        {"built": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "series": report}, indent=1), encoding="utf-8")
    errs = [r for r in report if r["error"]]
    print(f"\n{len(report)} series, {len(errs)} errors. Report: {OUT / 'data_report.json'}")
    return report


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    run(full="--full" in sys.argv)
