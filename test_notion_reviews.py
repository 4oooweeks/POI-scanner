from datetime import datetime
import notion_reviews as nr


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
