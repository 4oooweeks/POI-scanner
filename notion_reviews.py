"""Keeps Otto's Notion monthly reviews up to date. Runs on GitHub Actions.

1. Makes sure this month's review page exists in "Monthly Reports" (from its default template).
2. Links every trade in "Trading" that has a Time but no Monthly Review to the review of its month.
3. Writes a Pareto section at the top of this month's and last month's review: for each input
   (pair, entry type, confluences, phase, session, ...) which few made ~80% of the R, and which to review.
All other stats (R, win rate, proven vs live test, scanner trades) are rollups in Notion, so they update
themselves once the trade is linked. Otto only writes the reflections.

Needs the NOTION_TOKEN secret (an internal integration connected to the 4oooweeks page).
"""
import calendar
import os
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

import requests

API = "https://api.notion.com/v1"
VERSION = "2025-09-03"
TRADES = "1d654e4d-9822-803d-ba03-000b8b31cbf0"    # Trading data source
REVIEWS = "37054e4d-9822-8083-bf7c-000ba167203f"   # Monthly Reports data source
TZ = ZoneInfo("Australia/Sydney")


def month_key(date_str):
    """'2026-12-05T09:30:00.000+11:00' or '2026-12-05' -> '2026-12'."""
    return date_str[:7] if date_str else None


def review_name(key):
    year, month = int(key[:4]), int(key[5:7])
    return f"{calendar.month_name[month]} Review" + ("" if year == datetime.now(TZ).year else f" {year}")


class Notion:
    def __init__(self, token):
        self.s = requests.Session()
        self.s.headers.update({"Authorization": f"Bearer {token}", "Notion-Version": VERSION,
                               "Content-Type": "application/json"})

    def call(self, method, path, body=None):
        r = self.s.request(method, API + path, json=body, timeout=30)
        if r.status_code >= 400:
            raise RuntimeError(f"{method} {path} -> {r.status_code}: {r.text[:300]}")
        return r.json()

    def query(self, ds, flt=None):
        body, out = {"page_size": 100}, []
        if flt:
            body["filter"] = flt
        while True:
            res = self.call("POST", f"/data_sources/{ds}/query", body)
            out += res["results"]
            if not res.get("has_more"):
                return out
            body["start_cursor"] = res["next_cursor"]


def existing_reviews(n):
    found = {}
    for page in n.query(REVIEWS):
        d = (page["properties"].get("Month") or {}).get("date")
        if d and d.get("start"):
            found.setdefault(month_key(d["start"]), page["id"])
    return found


def create_review(n, key):
    props = {"Name": {"title": [{"text": {"content": review_name(key)}}]},
             "Month": {"date": {"start": f"{key}-01"}}}
    body = {"parent": {"type": "data_source_id", "data_source_id": REVIEWS}, "properties": props,
            "icon": {"type": "emoji", "emoji": "🗓️"}}
    try:
        page = n.call("POST", "/pages", {**body, "template": {"type": "default"}})
    except RuntimeError as e:      # template not allowed: write the same headings ourselves
        print("template failed, writing headings:", e)
        blocks = []
        for h in ["Comments", "What went right", "What went wrong", "Next Month"]:
            blocks += [{"heading_2": {"rich_text": [{"text": {"content": h}}]}}, {"divider": {}},
                       {"paragraph": {"rich_text": []}}]
        page = n.call("POST", "/pages", {**body, "children": blocks})
    print(f"created {review_name(key)}")
    return page["id"]


NY = ZoneInfo("America/New_York")
PARETO_TITLE = "Pareto (auto-updated)"
# Input name -> how to read it from a trade's properties
DIMENSIONS = ["Pair", "Edge", "Source", "Entry Type", "Confluences", "Phase", "4H", "Setup Confidence",
              "Session", "Day"]


def _names(prop):
    t = prop.get("type")
    if t == "select":
        return [prop["select"]["name"]] if prop.get("select") else []
    if t == "multi_select":
        return [o["name"].strip() for o in prop["multi_select"] if any(ch.isalnum() for ch in o["name"])]
    return []


def session_of(start):
    """FX session of the entry time, in New York time. None when only a date was logged."""
    if not start or "T" not in start:
        return None
    h = datetime.fromisoformat(start).astimezone(NY).hour
    return "Asia" if h >= 19 or h < 3 else "London" if h < 8 else "New York" if h < 17 else "After hours"


def trade_inputs(props):
    """{dimension: [values]} for one trade, from the Notion properties."""
    out = {d: _names(props[d]) for d in ["Pair", "Entry Type", "Confluences", "Phase", "4H",
                                         "Setup Confidence"] if d in props}
    edge = (props.get("Edge Status", {}).get("formula") or {}).get("string")
    if edge:
        out["Edge"] = [edge]
    out["Source"] = ["POI scanner alert" if (props.get("POI Scanner Alert") or {}).get("checkbox")
                     else "Own idea"]
    start = ((props.get("Time") or {}).get("date") or {}).get("start")
    if session_of(start):
        out["Session"] = [session_of(start)]
    if start:
        out["Day"] = [datetime.fromisoformat(start[:10]).strftime("%A")]
    return out


def pareto(trades, share=0.8):
    """trades: list of (R, {dimension: [values]}).
    Returns {dimension: (vital, rest, losing)} where vital = the few values that together make
    `share` of the positive R, rest = small positive contributors, losing = values with R <= 0.
    Each value is (name, total R, trade count)."""
    result = {}
    for dim in DIMENSIONS:
        tot = {}
        for r, inputs in trades:
            for v in inputs.get(dim, []):
                R, c = tot.get(v, (0.0, 0))
                tot[v] = (R + r, c + 1)
        if len(tot) < 2:
            continue
        ranked = sorted(((v, round(R, 2), c) for v, (R, c) in tot.items()), key=lambda x: -x[1])
        positive = sum(R for _, R, _ in ranked if R > 0)
        vital, run_sum = [], 0.0
        for v, R, c in ranked:
            if R <= 0 or (positive and run_sum >= share * positive):
                break
            vital.append((v, R, c))
            run_sum += R
        rest = [x for x in ranked if x not in vital and x[1] > 0]
        losing = [x for x in ranked if x[1] <= 0]
        result[dim] = (vital, rest, losing)
    return result


def pareto_blocks(trades):
    def txt(s, bold=False):
        return {"text": {"content": s}, "annotations": {"bold": bold}}

    def fmt(items):
        return ", ".join(f"{v} ({R:+g}R, {c} trades)" for v, R, c in items)

    total = round(sum(r for r, _ in trades), 2)
    blocks = [{"paragraph": {"rich_text": [txt(
        f"{len(trades)} trades, {total:+g}R. For each input: the few that made ~80% of your R "
        "(keep and do more), the small ones (review), and the ones that lost R (cut or fix).")]}}]
    for dim, (vital, rest, losing) in pareto(trades).items():
        lines = [[txt("Keep: ", True), txt(fmt(vital) or "nothing positive yet")]]
        if rest:
            lines.append([txt("Review (small share): ", True), txt(fmt(rest))])
        if losing:
            lines.append([txt("Losing R: ", True), txt(fmt(losing))])
        blocks.append({"toggle": {"rich_text": [txt(dim, True)], "children": [
            {"bulleted_list_item": {"rich_text": l}} for l in lines]}})
    return blocks


def write_pareto(n, review_id, trades):
    """Replace the Pareto section at the top of the review page. Otto's own text is never touched."""
    kids = n.call("GET", f"/blocks/{review_id}/children?page_size=100")["results"]
    head, after = None, None
    for i, b in enumerate(kids):
        if b["type"] == "heading_2" and "".join(
                t["plain_text"] for t in b["heading_2"]["rich_text"]) == PARETO_TITLE:
            head = b
            for b2 in kids[i + 1:]:
                if b2["type"] in ("heading_1", "heading_2"):
                    break
                n.call("DELETE", f"/blocks/{b2['id']}")
            break
    new = pareto_blocks(trades) + [{"divider": {}}]
    if head is None:
        body = {"children": [{"heading_2": {"rich_text": [{"text": {"content": PARETO_TITLE}}]}}] + new,
                "position": {"type": "start"}}
        try:
            n.call("PATCH", f"/blocks/{review_id}/children", body)
        except RuntimeError:       # older API without "position": append at the end instead
            body.pop("position")
            n.call("PATCH", f"/blocks/{review_id}/children", body)
    else:
        n.call("PATCH", f"/blocks/{review_id}/children", {"children": new, "after": head["id"]})


def month_trades(n, review_id):
    rows = n.query(TRADES, {"property": "Monthly Reviews", "relation": {"contains": review_id}})
    out = []
    for t in rows:
        r = (t["properties"].get("RR") or {}).get("number")
        if r is not None:
            out.append((r, trade_inputs(t["properties"])))
    return out


def run(n, now=None):
    now = now or datetime.now(TZ)
    reviews = existing_reviews(n)
    this_month = now.strftime("%Y-%m")
    if this_month not in reviews:
        reviews[this_month] = create_review(n, this_month)

    unlinked = n.query(TRADES, {"and": [
        {"property": "Monthly Reviews", "relation": {"is_empty": True}},
        {"property": "Time", "date": {"is_not_empty": True}}]})
    first = now.replace(day=1)
    last_month = (first.replace(year=first.year - 1, month=12) if first.month == 1
                  else first.replace(month=first.month - 1)).strftime("%Y-%m")
    linked = 0
    for trade in unlinked:
        key = month_key(trade["properties"]["Time"]["date"]["start"])
        if key < last_month:       # only new trades: never touch old history or backtests
            continue
        if key not in reviews:
            reviews[key] = create_review(n, key)
        n.call("PATCH", f"/pages/{trade['id']}",
               {"properties": {"Monthly Reviews": {"relation": [{"id": reviews[key]}]}}})
        linked += 1
    print(f"linked {linked} trade(s); {len(reviews)} monthly reviews")

    for key in (last_month, this_month):
        if key in reviews:
            trades = month_trades(n, reviews[key])
            if trades:
                write_pareto(n, reviews[key], trades)
                print(f"pareto written for {key} ({len(trades)} trades)")
    return linked


if __name__ == "__main__":
    token = os.environ.get("NOTION_TOKEN")
    if not token:
        sys.exit("NOTION_TOKEN secret is missing: nothing to do")
    run(Notion(token))
