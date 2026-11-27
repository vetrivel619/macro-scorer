"""Macro Scorer(TM) v2 - record a hand check.  Idea and concept by Vetrivj.

    python tick.py etf +1            BTC spot ETF flows: 3 days all inflow
    python tick.py fii -1            FII cash flows: 3 sessions all net selling
    python tick.py etf 0 2026-11-20  with an explicit date (default: today)
    python tick.py show              list the last ticks

A tick counts for 7 calendar days, then the signal shows 'no data' until you tick again.
"""
import csv
import sys
from datetime import date
from pathlib import Path

MANUAL = Path(__file__).resolve().parent / "data" / "manual.csv"
RULES = {"etf": "Farside 'Total' column, last 3 completed US days: all + -> +1, all - -> -1, mixed -> 0",
         "fii": "NSE FII/FPI cash net, last 3 sessions: all buying -> +1, all selling -> -1, mixed -> 0"}


def main(argv):
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    if argv[0] == "show":
        if not MANUAL.exists():
            print("no ticks yet")
            return 0
        rows = list(csv.reader(MANUAL.open(encoding="utf-8")))[1:]
        for r in rows[-12:]:
            print("  ".join(r))
        return 0
    sig = argv[0].lower()
    if sig not in RULES or len(argv) < 2:
        print("usage: python tick.py etf|fii -1|0|+1 [YYYY-MM-DD]")
        return 2
    try:
        val = int(argv[1].replace("+", ""))
        assert val in (-1, 0, 1)
    except (ValueError, AssertionError):
        print("value must be -1, 0 or +1")
        return 2
    d = argv[2] if len(argv) > 2 else date.today().isoformat()
    date.fromisoformat(d)
    new = not MANUAL.exists()
    MANUAL.parent.mkdir(parents=True, exist_ok=True)
    with MANUAL.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["date", "signal", "value"])
        w.writerow([d, sig, val])
    print(f"saved {sig} {val:+d} for {d}   ({RULES[sig]})")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
