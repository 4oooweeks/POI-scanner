"""
Logs every scanner zone Otto calls Take or Skip in Omentis into Notion (4H POIs Backtest > Backtested zones,
Taken = Scanner) and follows it as if it were traded (Dec 30). Skips are tracked too: comparing what you
took with what you skipped is how you find out whether your judgement adds to the scanner.

The trade, the same for every zone:
  entry  = the zone's near edge (short: bottom, long: top)
  stop   = the far edge (short: top, long: bottom), so 1R = the zone's height
  Status = Waiting   until price touches the entry
           Open      after the touch
           Stopped   price went through the stop
           Done      5 trading days (30 4H candles) without the stop: Max R is final, same rule as your backtest
           Never filled  no touch within 10 trading days
  Max R / MAE (R) = furthest in your favour / against you, in R. Max R is NOT capped at a target, so it shows
  how far these zones really run (your backtest data was capped at the target).
  RR is left empty: the target is yours to choose. The DB's formulas work from Max R.

Runs after each scan (scan.yml). Needs the Omentis secrets: it reads your calls and writes the rows through Omentis.
"""
from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

import learn
import scanner

ZONES_DS = os.environ.get("NOTION_ZONES_DS", "43954e4d-9822-815b-9911-000bbac69341")
HOLD = 30        # 4H candles after the fill = 5 trading days (backtest rule for Max R)
WAIT = 60        # 4H candles to wait for a touch before "Never filled"
CONF = {"sweep": "Sweep zone", "chain": "Chain Zone", "extreme": "Extreme"}


def markets() -> dict[str, tuple[str, str]]:
    """EURUSD -> ("EUR_USD", "fx"), from markets.txt."""
    out, group = {}, None
    for line in Path(__file__).with_name("markets.txt").read_text().splitlines():
        s = line.strip()
        if s.startswith("[") and s.endswith("]"):
            group = s[1:-1]
        elif s and not s.startswith("#") and group:
            out[s.replace("_", "")] = (s, group)
    return out


def key_of(r: dict) -> str:
    return f"{str(r.get('pair', '')).replace('/', '')}|{r.get('dir')}|{r.get('lo')}|{r.get('hi')}"


def follow(df: pd.DataFrame, r: dict) -> dict:
    """Simulate the zone from the moment it was sent."""
    lo, hi, short = float(r["lo"]), float(r["hi"]), r.get("dir") == "bearish"
    risk = hi - lo
    if risk <= 0:
        return {"status": "Never filled"}
    entry, stop = (lo, hi) if short else (hi, lo)
    t0 = pd.Timestamp(r.get("sent") or df.index[0])
    if t0.tzinfo is None:
        t0 = t0.tz_localize("UTC")
    if df.index.tz is not None:
        t0 = t0.tz_convert(df.index.tz)
    after = df[df.index > t0]
    fill = None
    for i, (_, c) in enumerate(after.iterrows()):
        if i >= WAIT:
            return {"status": "Never filled"}
        if (c["high"] >= entry) if short else (c["low"] <= entry):
            fill = i
            break
    if fill is None:
        return {"status": "Waiting"}
    run = after.iloc[fill:fill + HOLD]
    best = worst = 0.0
    for j, (_, c) in enumerate(run.iterrows()):
        fav = (entry - c["low"]) / risk if short else (c["high"] - entry) / risk
        adv = (c["high"] - entry) / risk if short else (entry - c["low"]) / risk
        hit = adv >= 1.0
        # the fill candle: only count favourable movement after a touch we can't order inside the candle
        if not (j == 0 and hit):
            best = max(best, fav)
        worst = max(worst, min(adv, 1.0))
        if hit:
            return {"status": "Stopped", "filled": run.index[0], "max_r": float(round(best, 2)), "mae": 1.0}
    done = len(run) >= HOLD
    return {"status": "Done" if done else "Open", "filled": run.index[0], "max_r": float(round(best, 2)), "mae": float(round(worst, 2))}


def props(r: dict, res: dict) -> dict:
    pair = str(r.get("pair", "")).replace("/", "")
    p = {
        "Zone": {"title": [{"text": {"content": f"{pair} {'Shorts' if r.get('dir') == 'bearish' else 'Longs'}"}}]},
        "Taken": {"select": {"name": "Scanner"}},
        "Call": {"select": {"name": r["review"]}},
        "Status": {"select": {"name": res["status"]}},
        "Pair": {"select": {"name": pair}},
        "Direction": {"select": {"name": "Short" if r.get("dir") == "bearish" else "Long"}},
        "Trend": {"select": {"name": "Pro Trend" if str(r.get("kind", "")).startswith("pro") else "Counter Trend"}} if r.get("kind") else {"select": None},
        "Confluences": {"multi_select": [{"name": CONF[t]} for t in r.get("tags") or [] if t in CONF]},
        "Scanner key": {"rich_text": [{"text": {"content": key_of(r)}}]},
        "Updated": {"date": {"start": datetime.now(timezone.utc).isoformat(timespec="minutes")}},
        "Notes": {"rich_text": [{"text": {"content": (
            f"Scanner zone {r['lo']}–{r['hi']} sent {str(r.get('sent', ''))[:16]}. Tags: {', '.join(r.get('tags') or [])}. "
            f"Entry at the near edge, stop at the far edge." + (f" Your note: {r['why']}" if r.get("why") else ""))[:1900]}}]},
    }
    if res.get("filled") is not None:
        p["Date"] = {"date": {"start": pd.Timestamp(res["filled"]).tz_convert("UTC").isoformat()}}
    if "max_r" in res:
        p["Max R"] = {"number": res["max_r"]}
        p["MAE (R)"] = {"number": res["mae"]}
    if res["status"] == "Stopped" and "max_r" in res:
        p["RR"] = {"number": -1}
    return p


def main() -> None:
    """Reads your calls from Omentis, follows each zone, and writes the rows back through Omentis
    (Omentis has access to Edge Lab in Notion; the scanner's own Notion connection doesn't)."""
    url, key = os.environ.get("EDGELAB_URL"), os.environ.get("EDGELAB_KEY")
    if not (url and key):
        print("[track] no Omentis secrets: skipped")
        return
    import requests
    r0 = requests.get(url, headers={"x-scanner-key": key}, timeout=90)
    r0.raise_for_status()
    j = r0.json()
    calls = [r for r in j.get("reviews") or [] if not r.get("missed") and r.get("review") in ("Take", "Skip") and r.get("lo") is not None]
    have = {k: (v.get("id"), v.get("status")) for k, v in (j.get("tracked") or {}).items()}
    if not calls:
        print("[track] no reviewed zones yet")
        return
    M, frames, rows, seen = markets(), {}, [], set()
    td = os.environ.get("TWELVEDATA_KEY")
    for r in calls:
        k = key_of(r)
        if k in seen:
            continue   # the same zone sent twice on one chart is logged once
        seen.add(k)
        page_id, st = have.get(k, (None, None))
        if st in ("Stopped", "Done", "Never filled"):
            continue   # finished: nothing to update
        sym = M.get(str(r.get("pair", "")).replace("/", ""))
        if not sym:
            print(f"[track] {r.get('pair')}: not in markets.txt, skipped")
            continue
        if sym[0] not in frames:
            if frames:
                time.sleep(8)   # Twelve Data free plan: 8 requests a minute
            try:
                frames[sym[0]] = scanner.fetch_market(sym[0], sym[1], "utc" if sym[1] == "crypto" else "ny", td)
            except Exception as e:
                print(f"[track] {sym[0]}: no prices ({e})")
                frames[sym[0]] = None
        df = frames[sym[0]]
        if df is None:
            continue
        res = follow(df, r)
        rows.append({"id": page_id, "properties": props(r, res)})
        print(f"[track] {k}: {res['status']} {res.get('max_r', '')}")
    if rows:
        out = requests.post(url, json={"type": "track", "rows": rows}, headers={"x-scanner-key": key}, timeout=120)
        print(f"[track] Omentis: {out.status_code} {out.text[:200]}")


if __name__ == "__main__":
    main()
