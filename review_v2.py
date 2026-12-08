"""Monthly review v2 (trial from Dec 8 2026). Used when REVIEW_STYLE is not "v1".

Computes Otto's review numbers from the Trading database and writes them to the month's review page:
- properties: Expectancy R, Expectancy 3M, Adherence, R lost to mistakes, Max drawdown R, Losing streak,
  Risk consistency
- collapsed sections at the top of the page: Scorecard (R equity curve, last month's checks to grade),
  Discipline, Edge (this month vs rolling 3 months), Risk (incl. prop account room), Replays.
Otto's own Decisions (Keep / Fix / Test) below them are never touched.
"""
import hashlib
import io
import json
import statistics
from datetime import datetime

MIN_TRADES = 10          # fewer trades than this in a group = "too few trades"
CUT_AT = 20              # cut a segment only at 20+ trades with negative expectancy
PROMOTE_AT = 30          # promote a live-test pair at 30 trades ...
PROMOTE_SHARE = 0.8      # ... with at least 80% of proven expectancy and no worse drawdown
ADHERENCE_MIN = 0.9      # under this, the Fix decision must be about discipline
EXCLUDE_ACCOUNTS = ("backtest", "hindsight")   # trades only on these accounts are not live trades
TITLES = ("Scorecard", "Discipline", "Edge", "Risk", "Replays")
RULES_PREFIX = "Rule check"
DECISIONS = ["Keep", "Fix", "Test"]


# ---------- reading trades ----------
def _sel(p):
    return (p.get("select") or {}).get("name") if p else None


def _multi(p):
    return [o["name"].strip() for o in (p or {}).get("multi_select", []) if any(c.isalnum() for c in o["name"])]


def trade_record(page, session_of):
    p = page["properties"]
    start = ((p.get("Time") or {}).get("date") or {}).get("start")
    title = "".join(t.get("plain_text", "") for t in next(
        (v["title"] for v in p.values() if v.get("type") == "title"), []))
    return {"id": page["id"], "title": title.strip(), "time": start, "month": start[:7] if start else None,
            "r": (p.get("RR") or {}).get("number"),
            "pair": _sel(p.get("Pair")),
            "edge": ((p.get("Edge Status") or {}).get("formula") or {}).get("string"),
            "plan": _sel(p.get("Followed plan")), "mistake": _sel(p.get("Mistake")),
            "emotion": _sel(p.get("Emotion")), "grade": _sel(p.get("Setup grade")),
            "risk": (p.get("Risk %") or {}).get("number"),
            "setups": _multi(p.get("Entry Type")), "session": session_of(start),
            "accounts": [a["id"] for a in (p.get("Accounts") or {}).get("relation", [])]}


def is_live(trade, account_names):
    """False when every linked account is a backtest/hindsight account."""
    names = [account_names.get(a, "").lower() for a in trade["accounts"]]
    return not names or not all(any(x in n for x in EXCLUDE_ACCOUNTS) for n in names)


# ---------- numbers ----------
def expectancy(trades):
    return round(sum(t["r"] for t in trades) / len(trades), 2) if trades else None


def max_drawdown(trades):
    peak = run = dd = 0.0
    for t in sorted(trades, key=lambda t: t["time"] or ""):
        run += t["r"]
        peak = max(peak, run)
        dd = max(dd, peak - run)
    return round(dd, 2)


def losing_streak(trades):
    best = cur = 0
    for t in sorted(trades, key=lambda t: t["time"] or ""):
        cur = cur + 1 if t["r"] < 0 else 0
        best = max(best, cur)
    return best


def adherence(trades):
    logged = [t for t in trades if t["plan"] in ("Yes", "No")]
    if not logged:
        return None, 0
    return round(sum(t["plan"] == "Yes" for t in logged) / len(logged), 3), len(logged)


def r_lost_to_mistakes(trades):
    return round(sum(t["r"] for t in trades if t["plan"] == "No" and t["r"] < 0), 2)


def risk_consistency(trades):
    risks = [t["risk"] for t in trades if t["risk"] is not None]
    if not risks:
        return ""
    avg = statistics.mean(risks)
    spread = statistics.pstdev(risks)
    word = "Steady" if avg and spread / avg <= 0.2 else "Uneven"
    return f"{word}: {avg:.2g}% avg, {min(risks):g} to {max(risks):g}%"


def on_plan(trades):
    """Evidence about the edge: trades not marked off-plan (blank counts as on-plan)."""
    return [t for t in trades if t["plan"] != "No"]


def segments(trades):
    """{segment name: [trades]} for Proven/Live test, pair, setup, session, grade."""
    out = {}
    for t in trades:
        keys = [t["edge"], t["pair"], t["session"], t["grade"] and f"Grade {t['grade']}"]
        keys += [f"Setup {s}" for s in t["setups"]]
        for k in keys:
            if k:
                out.setdefault(k, []).append(t)
    return out


def verdict(name, three, proven3):
    n = len(three)
    if n < MIN_TRADES:
        return "too few trades"
    exp = expectancy(three)
    if n >= CUT_AT and exp < 0:
        return "cut candidate"
    if (n >= PROMOTE_AT and proven3 and name not in ("Proven", "Live test") and three[0]["edge"] == "Live test"
            and all(t["pair"] == name for t in three)):
        pe = expectancy(proven3)
        if pe and exp >= PROMOTE_SHARE * pe and max_drawdown(three) <= max_drawdown(proven3):
            return "promote candidate"
    return "keep watching"


def edge_rows(month, three):
    """[(segment, month n, month exp, 3M n, 3M exp, verdict)] on on-plan trades, biggest groups first."""
    m_seg, t_seg = segments(on_plan(month)), segments(on_plan(three))
    proven3 = t_seg.get("Proven", [])
    order = ["Proven", "Live test"] + sorted((k for k in t_seg if k not in ("Proven", "Live test")),
                                             key=lambda k: -len(t_seg[k]))
    rows = []
    for k in order:
        if k not in t_seg:
            continue
        m = m_seg.get(k, [])
        rows.append((k, len(m), expectancy(m), len(t_seg[k]), expectancy(t_seg[k]), verdict(k, t_seg[k], proven3)))
    return rows


def metrics(month, three):
    adh, logged = adherence(month)
    return {"n": len(month), "total": round(sum(t["r"] for t in month), 2),
            "exp": expectancy(on_plan(month)), "exp3": expectancy(on_plan(three)), "adh": adh, "logged": logged,
            "lost": r_lost_to_mistakes(month), "dd": max_drawdown(month), "streak": losing_streak(month),
            "risk": risk_consistency(month)}


def rule_alerts(m, rows):
    out = []
    if m["adh"] is not None and m["adh"] < ADHERENCE_MIN:
        out.append(f"Adherence is {m['adh']:.0%}, under 90%: this month's Fix must be about discipline.")
    out += [f"{k}: {n3} trades, {e3:+g}R expectancy over 3 months. Cut candidate." for k, _, _, n3, e3, v in rows
            if v == "cut candidate"]
    out += [f"{k}: {n3} trades at {e3:+g}R. Ready to promote to Proven?" for k, _, _, n3, e3, v in rows
            if v == "promote candidate"]
    return out


def account_lines(accounts):
    """accounts: [{name, status, size, pnl, max_loss}] for active prop accounts, None when unreachable."""
    if accounts is None:
        return ["Connect POI Scanner to your Tracked Accounts database (••• > Connections) to see how far "
                "each prop account is from its drawdown limit, and to leave Backtesting trades out."]
    lines = []
    for a in accounts:
        if not a["size"] or not a["max_loss"]:
            lines.append(f"{a['name']} ({a['status']}): add Account Size and Max loss % to see the room left.")
            continue
        room = a["size"] * a["max_loss"] / 100 + (a["pnl"] or 0)
        lines.append(f"{a['name']} ({a['status']}): ${room:,.0f} left before the {a['max_loss']:g}% max loss "
                     f"({room / a['size']:.1%} of the account).")
    return lines or ["Add your prop accounts in Tracked Accounts (Status, Account Size, Max loss %) "
                     "to see how far each is from its drawdown limit."]


# ---------- charts ----------
def equity_png(trades):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ts = sorted(trades, key=lambda t: t["time"] or "")
    ys, run = [0.0], 0.0
    for t in ts:
        run += t["r"]
        ys.append(run)
    fig, ax = plt.subplots(figsize=(7, 2.6), dpi=150)
    ax.plot(range(len(ys)), ys, color="#3b82f6", lw=2, marker="o", ms=3)
    ax.axhline(0, color="#9ca3af", lw=0.8)
    ax.set_xlabel("trade", color="#6b7280")
    ax.set_ylabel("R", color="#6b7280")
    ax.set_title("R equity curve", loc="left", color="#6b7280", fontsize=10)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors="#6b7280")
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#9ca3af")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", transparent=True, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def setup_png(three):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    seg = {k[6:]: v for k, v in segments(on_plan(three)).items() if k.startswith("Setup ")}
    if not seg:
        return None
    items = sorted(seg.items(), key=lambda kv: expectancy(kv[1]))
    fig, ax = plt.subplots(figsize=(7, 0.5 + 0.45 * len(items)), dpi=150)
    vals = [expectancy(v) for _, v in items]
    ax.barh([f"{k} ({len(v)})" for k, v in items], vals,
            color=["#3b82f6" if x >= 0 else "#ef4444" for x in vals], height=0.6)
    ax.axvline(0, color="#9ca3af", lw=0.8)
    ax.set_title("Expectancy by setup, rolling 3 months (R per trade, trade count)", loc="left",
                 color="#6b7280", fontsize=10)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors="#6b7280")
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#9ca3af")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", transparent=True, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


# ---------- Notion blocks ----------
def _t(text, bold=False, color=None):
    rt = {"type": "text", "text": {"content": text}}
    ann = {}
    if bold:
        ann["bold"] = True
    if color:
        ann["color"] = color
    if ann:
        rt["annotations"] = ann
    return rt


def _mention(page_id):
    return {"type": "mention", "mention": {"page": {"id": page_id}}}


def bullet(*parts):
    return {"bulleted_list_item": {"rich_text": list(parts)}}


def para(*parts):
    return {"paragraph": {"rich_text": list(parts)}}


def toggle(title, note, children):
    return {"heading_2": {"is_toggleable": True, "children": children,
                          "rich_text": [_t(title), _t(f"  {note}", color="gray")]}}


def table(header, rows):
    def row(cells):
        return {"table_row": {"cells": [[_t(str(c))] for c in cells]}}
    return {"table": {"table_width": len(header), "has_column_header": True, "has_row_header": True,
                      "children": [row(header)] + [row(r) for r in rows]}}


def _fmt(x):
    return "–" if x is None else f"{x:+g}R"


def build_sections(month, three, m, rows, accounts, checks, images):
    """Returns the list of blocks to put at the top of the review page."""
    blocks = []
    alerts = rule_alerts(m, rows)
    if alerts:
        blocks.append({"callout": {"icon": {"type": "emoji", "emoji": "⚠️"}, "color": "yellow_background",
                                   "rich_text": [_t(f"{RULES_PREFIX}: ", bold=True), _t(" ".join(alerts))]}})

    # Scorecard
    kids = []
    if images.get("equity"):
        kids.append({"image": {"type": "file_upload", "file_upload": {"id": images["equity"]}}})
    if checks:
        kids.append(para(_t("Grade last month's checks first:", bold=True)))
        kids += [bullet(_t(f"{k}: ", bold=True), _t(c)) for k, c in checks]
    kids.append(para(_t(f"{m['n']} trades · {m['total']:+g}R · on-plan expectancy {_fmt(m['exp'])} per trade "
                        f"(3 months {_fmt(m['exp3'])})", color="gray")))
    blocks.append(toggle("Scorecard", f"{m['total']:+g}R, {m['n']} trades", kids))

    # Discipline
    off = [t for t in month if t["plan"] == "No"]
    onp = [t for t in month if t["plan"] == "Yes"]
    kids = []
    if m["adh"] is None:
        kids.append(para(_t("Fill in Followed plan on each trade to see your adherence.")))
    else:
        kids.append(bullet(_t("Adherence: ", bold=True),
                           _t(f"{m['adh']:.0%} ({sum(t['plan'] == 'Yes' for t in month)} of {m['logged']} trades)")))
        kids.append(bullet(_t("On plan vs off plan: ", bold=True),
                           _t(f"{_fmt(expectancy(onp))} vs {_fmt(expectancy(off))} per trade")))
        kids.append(bullet(_t("R lost to mistakes: ", bold=True), _t(f"{m['lost']:+g}R")))
    tags = {}
    for t in off:
        if t["mistake"]:
            n, r = tags.get(t["mistake"], (0, 0.0))
            tags[t["mistake"]] = (n + 1, r + t["r"])
    if tags:
        kids.append(bullet(_t("Mistakes: ", bold=True), _t(", ".join(
            f"{k} ×{n} ({r:+g}R)" for k, (n, r) in sorted(tags.items(), key=lambda kv: kv[1][1])))))
    emo = {}
    for t in month:
        if t["emotion"]:
            emo.setdefault(t["emotion"], []).append(t)
    if emo:
        kids.append(bullet(_t("Emotion: ", bold=True), _t(", ".join(
            f"{k} {_fmt(expectancy(v))}/trade ({len(v)})" for k, v in emo.items()))))
    note = "not logged yet" if m["adh"] is None else f"{m['adh']:.0%} on plan"
    blocks.append(toggle("Discipline", note, kids))

    # Edge
    kids = [para(_t("On-plan trades only (blank Followed plan counts as on plan). Under 10 trades = too few "
                    "to judge.", color="gray"))]
    if rows:
        kids.append(table(["Segment", "Month", "Exp/trade", "3 months", "Exp/trade", "Verdict"],
                          [(k, n, _fmt(e), n3, _fmt(e3), v) for k, n, e, n3, e3, v in rows]))
    if images.get("setup"):
        kids.append({"image": {"type": "file_upload", "file_upload": {"id": images["setup"]}}})
    kids.append(para(_t("Rules: cut a segment only at 20+ trades with negative expectancy. Promote a live-test "
                        "pair at 30 trades with at least 80% of proven expectancy and no worse drawdown.",
                        color="gray")))
    proven = next((r for r in rows if r[0] == "Proven"), None)
    blocks.append(toggle("Edge", f"proven {_fmt(proven[4]) if proven else '–'} per trade over 3 months", kids))

    # Risk
    kids = [bullet(_t("Max drawdown: ", bold=True), _t(f"{m['dd']:g}R")),
            bullet(_t("Longest losing streak: ", bold=True), _t(f"{m['streak']} trades")),
            bullet(_t("Risk per trade: ", bold=True), _t(m["risk"] or "fill in Risk % on each trade"))]
    kids += [bullet(_t(line)) for line in account_lines(accounts)]
    blocks.append(toggle("Risk", f"max drawdown {m['dd']:g}R", kids))

    # Replays
    kids = []
    if month:
        best = max(month, key=lambda t: t["r"])
        worst = min(month, key=lambda t: t["r"])
        kids.append(bullet(_t("Best: ", bold=True), _mention(best["id"]), _t(f"  {best['r']:+g}R")))
        kids.append(bullet(_t("Worst: ", bold=True), _mention(worst["id"]), _t(f"  {worst['r']:+g}R")))
        if off:
            mis = min(off, key=lambda t: t["r"])
            kids.append(bullet(_t("Biggest mistake: ", bold=True), _mention(mis["id"]),
                               _t(f"  {mis['r']:+g}R, {mis['mistake'] or 'off plan'}")))
        else:
            kids.append(bullet(_t("Biggest mistake: ", bold=True), _t("no off-plan trades logged")))
        kids.append(para(_t("Rewatch these 3 before writing your decisions.", color="gray")))
    blocks.append(toggle("Replays", "best, worst, biggest mistake", kids))
    return blocks


def signature(month, three, accounts, checks):
    raw = json.dumps([month, three, accounts, checks], sort_keys=True, default=str)
    return hashlib.sha1(raw.encode()).hexdigest()[:10]


def read_checks(n, review_id):
    """Otto's Keep / Fix / Test 'Check:' lines from a review page."""
    out, current = [], None
    try:
        kids = n.call("GET", f"/blocks/{review_id}/children?page_size=100")["results"]
    except RuntimeError:
        return out
    for b in kids:
        t = b["type"]
        text = "".join(x.get("plain_text", "") for x in b.get(t, {}).get("rich_text", []))
        if t.startswith("heading_"):
            current = text.strip() if text.strip() in DECISIONS else None
        elif current and text.lower().startswith("check:") and text[6:].strip():
            out.append((current, text[6:].strip()))
    return out


def date_month(dt):
    return dt.strftime("%Y-%m")


def months_back(key, k):
    y, m = int(key[:4]), int(key[5:7]) - k
    while m < 1:
        y, m = y - 1, m + 12
    return f"{y}-{m:02d}"


def load(n, trades_ds, accounts_ds, session_of, since):
    """All live trades with an R from `since` (YYYY-MM-01), and active prop accounts."""
    try:
        acc_pages = n.query(accounts_ds)
    except RuntimeError as e:     # Tracked Accounts not connected to the integration yet
        print("accounts unreachable:", str(e)[:120])
        acc_pages = None
    if acc_pages is None:
        pages = n.query(trades_ds, {"property": "Time", "date": {"on_or_after": since}})
        trades = [trade_record(p, session_of) for p in pages]
        return [t for t in trades if t["r"] is not None and t["month"]], None
    names = {a["id"]: "".join(x.get("plain_text", "") for x in next(
        (v["title"] for v in a["properties"].values() if v.get("type") == "title"), [])) for a in acc_pages}
    pages = n.query(trades_ds, {"property": "Time", "date": {"on_or_after": since}})
    trades = [trade_record(p, session_of) for p in pages]
    trades = [t for t in trades if t["r"] is not None and t["month"] and is_live(t, names)]
    accounts = []
    for a in acc_pages:
        p = a["properties"]
        status = _sel(p.get("Status"))
        if status in ("Phase 1", "Phase 2", "Funded"):
            pnl = (p.get("Net PNL") or {}).get("rollup", {}).get("number")
            accounts.append({"name": names[a["id"]], "status": status,
                             "size": (p.get("Account Size") or {}).get("number"),
                             "max_loss": (p.get("Max loss %") or {}).get("number"), "pnl": pnl})
    return trades, accounts


def properties(m):
    num = lambda x: {"number": x}
    return {"Expectancy R": num(m["exp"]), "Expectancy 3M": num(m["exp3"]), "Adherence": num(m["adh"]),
            "R lost to mistakes": num(m["lost"]), "Max drawdown R": num(m["dd"]),
            "Losing streak": num(m["streak"]),
            "Risk consistency": {"rich_text": [_t(m["risk"])] if m["risk"] else []}}


def write_review(n, review_id, key, all_trades, accounts, checks, pareto_title):
    month = [t for t in all_trades if t["month"] == key]
    three = [t for t in all_trades if months_back(key, 2) <= t["month"] <= key]
    m = metrics(month, three)
    rows = edge_rows(month, three)
    sig = signature(month, three, accounts, checks)

    kids = n.call("GET", f"/blocks/{review_id}/children?page_size=100")["results"]
    old = []
    for b in kids:
        t = b["type"]
        text = "".join(x.get("plain_text", "") for x in b.get(t, {}).get("rich_text", []))
        if (t == "heading_2" and text.startswith(TITLES + (pareto_title,))) or \
                (t == "callout" and text.startswith(RULES_PREFIX)):
            old.append((b, text))
    if any(sig in text for _, text in old):
        print(f"{key}: no changes")
        return m
    n.call("PATCH", f"/pages/{review_id}", {"properties": properties(m)})

    images = {}
    if month:
        try:
            images["equity"] = n.upload(equity_png(month), f"equity-{key}.png")
            png = setup_png(three)
            if png:
                images["setup"] = n.upload(png, f"setups-{key}.png")
        except Exception as e:      # a chart must never stop the review
            print("chart upload failed:", e)
    blocks = build_sections(month, three, m, rows, accounts, checks, images)
    # signature hides in the Replays heading note so unchanged months are not rewritten every 3 hours
    blocks[-1]["heading_2"]["rich_text"].append(_t(f" ·{sig}", color="gray"))
    for b, _ in old:
        n.call("DELETE", f"/blocks/{b['id']}")
    body = {"children": blocks, "position": {"type": "start"}}
    n.call("PATCH", f"/blocks/{review_id}/children", body)
    print(f"{key}: review v2 written ({m['n']} trades)")
    return m
