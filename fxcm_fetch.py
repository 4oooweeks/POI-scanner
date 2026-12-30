"""
FXCM prices for the scanner (Dec 30, Otto): the same feed as his TradingView FXCM charts.
Runs in a Python 3.7 container (FXCM's ForexConnect library only supports old Pythons), logs in with his
FXCM demo account and writes 1H bid candles to fxcm/<SYMBOL>.csv. scanner.fetch_market reads them first and
falls back to the usual feed for anything missing.

  env: FXCM_USER, FXCM_PASS, FXCM_CONN (Demo or Real)
"""
import csv
import datetime as dt
import os
import sys
from pathlib import Path

from forexconnect import ForexConnect

OUT = Path(os.environ.get("FXCM_DIR", "fxcm"))
DAYS = 120


def symbols():
    out, group = [], None
    for line in Path("markets.txt").read_text().splitlines():
        s = line.strip()
        if s.startswith("["):
            group = s[1:-1]
        elif s and not s.startswith("#") and group in ("fx", "side"):
            out.append(s)
    return out


def main():
    user, pwd, conn = os.environ.get("FXCM_USER"), os.environ.get("FXCM_PASS"), os.environ.get("FXCM_CONN") or "Demo"
    if not (user and pwd):
        print("[fxcm] no FXCM_USER / FXCM_PASS: skipped")
        return
    OUT.mkdir(exist_ok=True)
    end = dt.datetime.utcnow()
    start = end - dt.timedelta(days=DAYS)
    ok = 0
    with ForexConnect() as fx:
        fx.login(user, pwd, os.environ.get("FXCM_URL") or "https://www.fxcorporate.com/Hosts.jsp", conn)
        for sym in symbols():
            inst = sym.replace("_", "/")
            try:
                rows = fx.get_history(inst, "H1", start, end)
                with open(OUT / f"{sym}.csv", "w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["time", "open", "high", "low", "close"])
                    for r in rows:
                        w.writerow([str(r["Date"]), r["BidOpen"], r["BidHigh"], r["BidLow"], r["BidClose"]])
                ok += 1
                print(f"[fxcm] {sym}: {len(rows)} candles")
            except Exception as e:
                print(f"[fxcm] {sym}: failed ({e})")
        fx.logout()
    print(f"[fxcm] {ok} markets saved")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:   # never block the scan: the scanner falls back to its usual feed
        print(f"[fxcm] could not log in or fetch: {e}")
        sys.exit(0)
