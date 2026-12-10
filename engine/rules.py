"""Macro Scorer(TM) v2 - every threshold in one place (single source of truth).  Idea and concept by Vetrivj.

Values are the judgement calls fixed in the Design Specification (chapter 5), before any backtest.
Any later change must be logged in CHANGES below with the reason and the before/after test results.
The rule text shown on the dashboard and in the Blueprint is generated from these numbers.
"""

R = {
    # ---- Macro
    "us2y":   dict(win=20, step=0.15),                      # 20-day high/low, 0.15 pt step, 20-day avg
    "hike":   dict(cut_bp=-10, hike_bp=15),                 # 3M bill - EFFR, in basis points
    "dxy":    dict(avg=50, win=60, pct=0.02),               # 50-day avg, 2% from 60-day high/low
    "real10": dict(win=20, step=0.15),
    "wti":    dict(avg=50, band=0.02),                      # +/-2% around the 50-day avg
    # ---- Stress
    "credit": dict(win=60, dd=0.02, look=30, avg=10),       # HYG/IEF: 2% off 60-day high, within 30 days, 10-day avg
    "vix":    dict(spike=25, look=30, fade=0.75),
    # ---- Crypto
    "funding": dict(avg=7, froth=0.03),                     # % per 8h
    "stable": dict(days=30, pct=0.01),
    "btc155": dict(avg=155, slope=20),
    "cbprem": dict(avg=7, band=0.02),                       # % premium
    # ---- Breadth
    "breadth": dict(avg=50, slope=20),
    # ---- India
    "usdinr": dict(fast=20, slow=50),
    "indiavix": dict(avg=20, low=0.95, high=1.10),
    "nifty":  dict(avg=50, slope=20),
    # ---- Flows (read automatically since 2026-12; a hand tick still overrides for valid_days)
    "etf":    dict(days=3, valid_days=7, series="etf_flows", stale_days=3, px_band=3,
                   source="DefiLlama", proxy="BTC 3-day move beyond 3% and Coinbase premium agree"),
    "fii":    dict(days=3, valid_days=7, series="fii_flows", stale_days=3, px_band=1.5, fx_band=0.5,
                   source="NSDL", proxy="Nifty 3-day move beyond 1.5% and rupee 3-day move beyond 0.5% agree"),
}

# id -> (group, name, unit, decimals)
META = {
    "us2y":    ("Macro", "US 2-year yield", "%", 2),
    "hike":    ("Macro", "Fed path pricing (3M bill − Fed funds)", "bp", 0),
    "dxy":     ("Macro", "Dollar index (DXY)", "", 2),
    "real10":  ("Macro", "10-year real yield", "%", 2),
    "wti":     ("Macro", "WTI crude oil", "$", 2),
    "credit":  ("Stress", "Credit stress (HYG ÷ IEF)", "", 4),
    "vix":     ("Stress", "VIX spike and fade", "", 2),
    "funding": ("Crypto", "BTC funding rate (7-day avg)", "% / 8h", 4),
    "stable":  ("Crypto", "Stablecoin supply", "$bn", 1),
    "btc155":  ("Crypto", "BTC vs 155-day average", "$", 0),
    "cbprem":  ("Crypto", "Coinbase premium (7-day avg)", "%", 3),
    "breadth": ("Breadth", "Equal-weight vs S&P 500 (RSP ÷ SPY)", "", 4),
    "etf":     ("Flows", "BTC spot ETF flows (daily net)", "$m", 0),
    "usdinr":  ("India", "USD / INR", "₹", 2),
    "indiavix": ("India", "India VIX", "", 2),
    "nifty":   ("India", "Nifty 50 trend", "", 0),
    "fii":     ("India", "FII flows into India (equity net)", "₹ cr", 0),
}

CORE_AUTO = ["us2y", "hike", "dxy", "real10", "wti", "credit", "vix", "funding", "stable", "btc155", "cbprem", "breadth"]
CORE_HAND = ["etf"]          # name kept: the ETF signal sits outside the 12-signal score (s_core + alarm only)
INDIA_AUTO = ["usdinr", "indiavix", "nifty"]
INDIA_HAND = ["fii"]
ALL = CORE_AUTO + CORE_HAND + INDIA_AUTO + INDIA_HAND


def rule_text(sid):
    """(+1 rule, -1 rule, 0 meaning) generated from the thresholds."""
    t = _TEXT
    p = R[sid]
    return tuple(x.format(**p) for x in t[sid])


_TEXT = {
    "us2y": ("2Y ≤ {win}-day high − {step} and below its {win}-day avg",
             "2Y ≥ {win}-day low + {step} and above its {win}-day avg",
             "Range-bound: the Fed is not being repriced"),
    "hike": ("Gap below {cut_bp} bp (a cut is priced)", "Gap above +{hike_bp} bp (a hike is priced)",
             "{cut_bp} to +{hike_bp} bp: the Fed is expected to hold"),
    "dxy": ("Below its {avg}-day avg and ≥ {pct:.0%} under its {win}-day high",
            "Above its {avg}-day avg and ≥ {pct:.0%} over its {win}-day low",
            "No break either way"),
    "real10": ("Real 10Y ≤ {win}-day high − {step} and below its {win}-day avg",
               "Real 10Y ≥ {win}-day low + {step} and above its {win}-day avg", "Flat real yields"),
    "wti": ("More than {band:.0%} below its {avg}-day avg", "More than {band:.0%} above its {avg}-day avg",
            "Within {band:.0%} of its {avg}-day avg"),
    "credit": ("Fell ≥ {dd:.0%} off its {win}-day high within {look} days and now above its {avg}-day avg (healing)",
               "Now ≥ {dd:.0%} below its {win}-day high and below its {avg}-day avg (stress building)",
               "No stress in the last {look} days"),
    "vix": ("{look}-day peak ≥ {spike} and VIX ≤ {fade} × that peak (fade)",
            "VIX ≥ {spike} and above {fade} × its {look}-day peak (spike active)",
            "No spike to {spike} in the last {look} days"),
    "funding": ("{avg}-day avg below 0 (shorts crowded)", "{avg}-day avg above +{froth}% per 8h (froth)",
                "0 to +{froth}%: normal positioning"),
    "stable": ("{days}-day change above +{pct:.0%}", "{days}-day change below −{pct:.0%}",
               "Between −{pct:.0%} and +{pct:.0%}"),
    "btc155": ("Above its {avg}-day avg and the avg is higher than {slope} days ago",
               "Below its {avg}-day avg and the avg is lower than {slope} days ago",
               "Price and slope disagree: trend in transition"),
    "cbprem": ("{avg}-day avg premium above +{band}%", "{avg}-day avg premium below −{band}%",
               "Within ±{band}%"),
    "breadth": ("Ratio above its {avg}-day avg and the avg is higher than {slope} days ago",
                "Ratio below its {avg}-day avg and the avg is lower than {slope} days ago",
                "Mixed: participation not clearly widening or narrowing"),
    "usdinr": ("Below its {fast}-day avg and the {fast}-day avg is below the {slow}-day avg",
               "Above its {fast}-day avg and the {fast}-day avg is above the {slow}-day avg",
               "Short and medium trends disagree"),
    "indiavix": ("Below {low} × its {avg}-day avg", "Above {high} × its {avg}-day avg",
                 "Near its normal level"),
    "nifty": ("Above its {avg}-day avg and the avg is higher than {slope} days ago",
              "Below its {avg}-day avg and the avg is lower than {slope} days ago", "Price and slope disagree"),
    "etf": ("Last {days} US trading days all net inflow (all US spot BTC ETFs, {source})",
            "Last {days} US trading days all net outflow", "Mixed days"),
    "fii": ("Last {days} reporting days all FPI net buying of equity on the exchanges ({source})",
            "Last {days} reporting days all FPI net selling", "Mixed days"),
}



# Rule changes after the spec (rule, old -> new, reason, test evidence).
CHANGES = [
    dict(date="2026-11-21", gate="Gate 1", rule="scoring and phase rules", old="spec", new="spec (unchanged)",
         reason="No candidate fix (A-E) beat the spec rules on the design years (2008-2019); see out/backtest.json. "
                "V chose Option 1: keep the scoring, change its use.",
         evidence="Spec rules: T5 passed in every period; T1 4/7, T3 15.2 changes/yr, T4 57%, T6 14/23 failed. "
                  "4-week direction carries no return information; confirmed Easing is followed by negative returns."),
    dict(date="2026-11-21", gate="Gate 1", rule="presentation", old="phase-first", new="score-first",
         reason="Score level is the evidenced part; phases under 10 trading days are labelled 'unconfirmed'; "
                "India score shown as the warning for India-led falls (T1 misses: Nifty 2010, 2024-25, 2026).",
         evidence="Short phase runs = 38% of runs but 9% of days."),
    dict(date="2026-11-21", gate="Gate 1", rule="playbook", old="spec chapter 8 hypothesis", new="measured (M5)",
         reason="Spec chapter 8: cells the data contradicts are changed before go-live. T6 was 14/23.",
         evidence="See out/playbook.json."),
    dict(date="2026-12-10", gate="Ops", rule="etf, fii hand checks", old="hand tick (Farside / NSE)",
         new="automatic: DefiLlama ETF flows / NSDL FPI equity (stock exchange route); tick = optional override",
         reason="V could not tick every day. Same 3-day all-in / all-out rule, read from a daily feed. "
                "If a feed fails, a stand-in fills the days after its last reading.",
         evidence="Scoring and phases use only the 12 automatic core signals, so the backtest tests T1-T7 are "
                  "unchanged. Stand-ins vs the real call: ETF agree 54% (always-0 50%), opposite 0.1%; "
                  "FII agree 50% (always-0 46%), opposite 0.9%. Weak, so used only as a fallback."),
]
CONFIRM_DAYS = 10      # a phase younger than this is shown as 'unconfirmed'
PARKED = "Option 3 (phase redesign) parked by V; to be tested later on live data the engine has not seen."
