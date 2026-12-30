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

Runs after each scan (scan.yml). Needs NOTION_TOKEN (already set) and the Omentis secrets (reviews).
"""
from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

import learn
import scanner
from notion_reviews import Notion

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
    token = os.environ.get("NOTION_TOKEN")
    if not token:
        print("[track] no NOTION_TOKEN: skipped")
        return
    model = learn.load()
    calls = [r for r in model.reviews if not r.get("missed") and r.get("review") in ("Take", "Skip") and r.get("lo") is not None]
    if not calls:
        print("[track] no reviewed zones yet")
        return
    n = Notion(token)
    have = {}
    for page in n.query(ZONES_DS, {"property": "Taken", "select": {"equals": "Scanner"}}):
        k = "".join(t["plain_text"] for t in page["properties"].get("Scanner key", {}).get("rich_text", []))
        st = (page["properties"].get("Status", {}).get("select") or {}).get("name")
        have[k] = (page["id"], st)
    M, frames = markets(), {}
    td = os.environ.get("TWELVEDATA_KEY")
    made = updated = 0
    for r in calls:
        k = key_of(r)
        page_id, st = have.get(k, (None, None))
        if st in ("Stopped", "Done", "Never filled"):
            continue   # finished: nothing to update
        sym = M.get(str(r.get("pair", "")).replace("/", ""))
        if not sym:
            print(f"[track] {r.get('pair')}: not in markets.txt, skipped")
            continue
        if sym[0] not in frames:
            try:
                frames[sym[0]] = scanner.fetch_market(sym[0], sym[1], "utc" if sym[1] == "crypto" else "ny", td)
            except Exception as e:
                print(f"[track] {sym[0]}: no prices ({e})")
                frames[sym[0]] = None
        df = frames[sym[0]]
        if df is None:
            continue
        res = follow(df, r)
        body = props(r, res)
        if page_id:
            n.call("PATCH", f"/pages/{page_id}", {"properties": body})
            updated += 1
        else:
            page = n.call("POST", "/pages", {"parent": {"type": "data_source_id", "data_source_id": ZONES_DS}, "properties": body})
            have[k] = (page["id"], res["status"])   # the same zone sent twice on one chart is logged once
            made += 1
        print(f"[track] {k}: {res['status']} {res.get('max_r', '')}")
    print(f"[track] {made} new, {updated} updated")


if __name__ == "__main__":
    main()
