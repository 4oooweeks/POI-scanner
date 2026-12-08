from datetime import datetime
import notion_reviews as nr
import review_v2 as v2

nr.STYLE = "v1"   # the run() tests below cover linking; v2 numbers are tested separately


class FakeNotion:
    def __init__(self, reviews, trades):
        self.reviews, self.trades, self.patched, self.created = reviews, trades, {}, []

    def query(self, ds, flt=None):
        return self.reviews if ds == nr.REVIEWS else self.trades

    def call(self, method, path, body=None):
        if method == "POST" and path == "/pages":
            pid = f"new-{len(self.created)}"
            self.created.append(body["properties"]["Month"]["date"]["start"])
            return {"id": pid}
        self.patched[path.split("/")[-1]] = body["properties"]["Monthly Reviews"]["relation"][0]["id"]
        return {}


def review(pid, start):
    return {"id": pid, "properties": {"Month": {"date": {"start": start}}}}


def trade(pid, start):
    return {"id": pid, "properties": {"Time": {"date": {"start": start}}}}


def test_month_key_and_name():
    assert nr.month_key("2026-12-05T09:30:00.000+11:00") == "2026-12"
    assert nr.review_name("2026-12").startswith("December Review")


def test_links_trades_and_creates_missing_months():
    n = FakeNotion([review("dec", "2026-12-01")],
                   [trade("t1", "2026-12-03T10:00:00.000+11:00"), trade("t2", "2027-01-02")])
    linked = nr.run(n, now=datetime(2026, 12, 8, 11, tzinfo=nr.TZ))
    assert linked == 2
    assert n.patched == {"t1": "dec", "t2": "new-0"}
    assert n.created == ["2027-01-01"]


def test_new_month_review_is_created_even_without_trades():
    n = FakeNotion([review("dec", "2026-12-01")], [])
    nr.run(n, now=datetime(2027, 1, 1, 8, tzinfo=nr.TZ))
    assert n.created == ["2027-01-01"]


def test_pareto_finds_the_vital_few():
    trades = [(5, {"Pair": ["EUR/USD"]}), (4, {"Pair": ["EUR/USD"]}), (1, {"Pair": ["GBP/USD"]}),
              (0.5, {"Pair": ["USD/CAD"]}), (-1, {"Pair": ["EUR/CHF"]})]
    vital, rest, losing = nr.pareto(trades)["Pair"]
    assert [v for v, _, _ in vital] == ["EUR/USD"]          # 9R of 10.5R positive
    assert [v for v, _, _ in rest] == ["GBP/USD", "USD/CAD"]
    assert losing == [("EUR/CHF", -1, 1)]


def test_trade_inputs_reads_notion_properties():
    props = {"Pair": {"type": "select", "select": {"name": "GBP/USD"}},
             "Confluences": {"type": "multi_select", "multi_select": [{"name": "4H LQ Sweep"}, {"name": " ‎ "}]},
             "Edge Status": {"type": "formula", "formula": {"string": "Proven"}},
             "POI Scanner Alert": {"type": "checkbox", "checkbox": True},
             "Time": {"type": "date", "date": {"start": "2026-12-03T09:30:00.000-05:00"}}}
    got = nr.trade_inputs(props)
    assert got["Pair"] == ["GBP/USD"] and got["Confluences"] == ["4H LQ Sweep"]
    assert got["Edge"] == ["Proven"] and got["Source"] == ["POI scanner alert"]
    assert got["Session"] == ["New York"] and got["Day"] == ["Thursday"]


def test_old_trades_are_left_alone():
    n = FakeNotion([review("dec", "2026-12-01")], [trade("old", "2023-06-02"), trade("t1", "2026-11-20")])
    assert nr.run(n, now=datetime(2026, 12, 8, tzinfo=nr.TZ)) == 1
    assert n.created == ["2026-11-01"] and "old" not in n.patched


def test_pareto_lines_are_short():
    trades = [(2, {"Pair": ["GER40"]}), (-1, {"Pair": ["EUR/CHF"]})]
    assert nr.pareto_lines(trades) == [("Pair", "Keep GER40 (+2R) · Losing R EUR/CHF (-1R)")]
    block = nr.pareto_block(trades)["heading_2"]
    assert block["is_toggleable"] and len(block["children"]) == 1


def T(r, month="2026-12", day=1, plan=None, pair="EUR/USD", edge="Proven", mistake=None, risk=None,
      setups=("15M RE",), accounts=()):
    return {"id": f"id{r}{day}", "title": "", "time": f"{month}-{day:02d}T10:00:00+11:00", "month": month, "r": r,
            "pair": pair, "edge": edge, "plan": plan, "mistake": mistake, "emotion": None, "grade": None,
            "risk": risk, "setups": list(setups), "session": "London", "accounts": list(accounts)}


def test_v2_core_numbers():
    trades = [T(2, day=1, plan="Yes", risk=0.5), T(-1, day=2, plan="No", mistake="FOMO", risk=1),
              T(-1, day=3, plan="Yes", risk=0.5), T(3, day=4)]
    m = v2.metrics(trades, trades)
    assert m["exp"] == 1.33 and m["total"] == 3
    assert m["adh"] == round(2 / 3, 3) and m["logged"] == 3
    assert m["lost"] == -1
    assert m["dd"] == 2 and m["streak"] == 2
    assert m["risk"].startswith("Uneven")


def test_v2_too_few_trades_and_cut_rule():
    few = [T(1, day=d) for d in range(1, 6)]
    assert v2.edge_rows(few, few)[0][-1] == "too few trades"
    bad = [T(-0.5, month="2026-11", day=d, pair="EUR/CHF", edge="Live test") for d in range(1, 22)]
    rows = {r[0]: r for r in v2.edge_rows([], bad)}
    assert rows["EUR/CHF"][-1] == "cut candidate"
    alerts = v2.rule_alerts({"adh": 0.8}, list(rows.values()))
    assert any("discipline" in a for a in alerts) and any("EUR/CHF" in a for a in alerts)


def test_v2_promote_rule():
    proven = [T(1 if d % 2 else -0.5, month="2026-11", day=d % 28 + 1) for d in range(40)]
    live = [T(1 if d % 2 else -0.5, month="2026-12", day=d % 28 + 1, pair="AUD/USD", edge="Live test")
            for d in range(30)]
    rows = {r[0]: r for r in v2.edge_rows(live, proven + live)}
    assert rows["AUD/USD"][-1] == "promote candidate"


def test_v2_backtest_accounts_are_excluded():
    names = {"a": "Backtesting", "b": "FTMO 200k"}
    assert not v2.is_live(T(1, accounts=["a"]), names)
    assert v2.is_live(T(1, accounts=["a", "b"]), names) and v2.is_live(T(1), names)


def test_v2_sections_and_accounts():
    month = [T(2, day=1, plan="Yes"), T(-1, day=2, plan="No", mistake="Revenge")]
    m = v2.metrics(month, month)
    blocks = v2.build_sections(month, month, m, v2.edge_rows(month, month), [], [("Fix", "adherence >= 90%")], {})
    titles = [b["heading_2"]["rich_text"][0]["text"]["content"] for b in blocks if "heading_2" in b]
    assert titles == list(v2.TITLES)
    assert blocks[0]["callout"]          # 50% adherence -> discipline rule alert
    lines = v2.account_lines([{"name": "FTMO 200k", "status": "Phase 2", "size": 200000, "max_loss": 10,
                               "pnl": -5000}])
    assert "$15,000 left" in lines[0]
    assert v2.months_back("2026-01", 2) == "2025-11"
