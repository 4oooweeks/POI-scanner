"""Hand-built candle scenarios that check each rule. Run: python -m pytest -q"""
import pandas as pd

import detector as d


def make(rows):
    idx = pd.date_range("2026-11-02 01:00", periods=len(rows), freq="4h")
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx)


# Bearish story: swing low at 1.0950, liquidity high 1.1010, C1 sweeps it,
# C2 dumps, C3 leaves a gap, a close breaks the swing low, price drifts back up.
BEAR = [
    (1.0980, 1.0995, 1.0970, 1.0990),
    (1.0990, 1.1005, 1.0985, 1.1000),
    (1.1000, 1.1010, 1.0990, 1.0995),  # 2: liquidity high 1.1010
    (1.0995, 1.1000, 1.0960, 1.0965),
    (1.0965, 1.0970, 1.0950, 1.0955),  # 4: low 1.0950
    (1.0955, 1.0985, 1.0952, 1.0980),
    (1.0980, 1.0998, 1.0975, 1.0995),  # 6: body closes above candle 4 high -> swing low confirmed
    (1.0995, 1.1020, 1.0990, 1.1000),  # 7: C1 sweeps 1.1010
    (1.1000, 1.1002, 1.0940, 1.0945),  # 8: C2
    (1.0945, 1.0985, 1.0930, 1.0935),  # 9: C3 high 1.0985 < C1 low 1.0990 -> FVG; close < 1.0950 -> BOS
    (1.0935, 1.0940, 1.0900, 1.0910),
    (1.0910, 1.0930, 1.0905, 1.0925),
    (1.0925, 1.0950, 1.0920, 1.0945),
    (1.0945, 1.0960, 1.0940, 1.0955),  # last close 1.0955, 35 pips under the zone
]


def bear_zone(zones):
    return next(z for z in zones if z.direction == "bearish" and z.idx == 7)


def test_fvg_zone_is_c1():
    z = bear_zone(d.detect(make(BEAR)))
    assert (z.top, z.bottom) == (1.1020, 1.0990)


def test_sweep_and_bos():
    z = bear_zone(d.detect(make(BEAR)))
    assert z.sweep and z.bos  # chain is also true: candle 2 is an earlier supply zone it taps
    assert z.mitigated_idx is None


def test_alert_in_range():
    hits = d.alerts(make(BEAR))
    assert any(z.idx == 7 and k == "refined" for z, k, _ in hits)


def test_mitigation_kills_zone():
    """Dec 30 PM (Otto): a single wick into the zone mitigates it."""
    z0 = bear_zone(d.detect(make(BEAR)))
    hgt = z0.top - z0.bottom
    shallow = z0.bottom + hgt * 0.2
    rows = BEAR + [(1.0955, shallow, 1.0950, 1.0960)]
    df = make(rows)
    assert bear_zone(d.detect(df)).mitigated_idx == len(rows) - 1
    assert not any(a.idx == 7 for a, _, _ in d.alerts(df))
    below = z0.bottom - hgt * 0.1
    rows = BEAR + [(1.0955, below, 1.0950, 1.0960)]
    assert bear_zone(d.detect(make(rows))).mitigated_idx is None


def test_bullish_shallow_wick_mitigates():
    """Dec 31 (Otto, USDCAD): a wick into the top of a demand zone mitigates it."""
    import types
    n = 12
    df = pd.DataFrame({"open": [1.10] * n, "high": [1.11] * n, "low": [1.10] * n, "close": [1.105] * n})
    z = types.SimpleNamespace(direction="bullish", top=1.0950, bottom=1.0900, end_idx=2, mitigated_idx=None)
    df.loc[8, "low"] = 1.0945  # shallow wick: 10% into the zone
    d.mark_mitigation(df, [z])
    assert z.mitigated_idx == 8
    z2 = types.SimpleNamespace(direction="bullish", top=1.0950, bottom=1.0900, end_idx=2, mitigated_idx=None)
    df.loc[8, "low"] = 1.0955  # stays above the zone
    d.mark_mitigation(df, [z2])
    assert z2.mitigated_idx is None


def test_no_alert_without_confluence():
    # Same gap but no sweep, no BOS possible, no older zone.
    rows = [
        (1.1000, 1.1010, 1.0995, 1.1005),
        (1.1005, 1.1008, 1.1000, 1.1002),
        (1.1002, 1.1004, 1.0990, 1.0992),  # C1
        (1.0992, 1.0993, 1.0950, 1.0955),  # C2
        (1.0955, 1.0980, 1.0945, 1.0960),  # C3
        (1.0960, 1.0975, 1.0955, 1.0970),
    ]
    zones = d.detect(make(rows))
    assert all(z.score == 0 for z in zones if z.idx <= 2 <= z.end_idx)  # candles 1 and 2 merge into one zone
    assert not d.alerts(make(rows))
    assert d.alerts(make(rows)) == []


def test_chain():
    # Old supply zone, price taps it, new supply zone forms overlapping it.
    rows = [
        (1.1000, 1.1010, 1.0995, 1.1005),
        (1.1005, 1.1030, 1.1000, 1.1020),  # 1: old C1 (1.1000-1.1030)
        (1.1020, 1.1022, 1.0960, 1.0965),
        (1.0965, 1.0990, 1.0950, 1.0960),  # 3: gap 1.0990 < 1.1000
        (1.0960, 1.0980, 1.0955, 1.0975),
        (1.0975, 1.1005, 1.0970, 1.1000),  # 5: taps old zone; new C1 (1.0970-1.1005)
        (1.1000, 1.1001, 1.0930, 1.0935),
        (1.0935, 1.0960, 1.0920, 1.0925),  # 7: gap 1.0960 < 1.0970
        (1.0925, 1.0940, 1.0915, 1.0930),
    ]
    zones = d.detect(make(rows))
    new = next(z for z in zones if z.idx == 5 and z.direction == "bearish")
    assert new.chain


def test_stacked_gaps_merge_into_first_candle():
    # Otto's 24 Nov EURUSD example: base candle 21:00, then 01:00, both start gaps.
    rows = [
        (1.0905, 1.0915, 1.0900, 1.0912),
        (1.0915, 1.0921, 1.0897, 1.0915),
        (1.0915, 1.0917, 1.0906, 1.0908),  # 2: first C1 (bearish candle before the move)
        (1.0908, 1.0937, 1.0896, 1.0934),  # 3: second C1, lowest wick
        (1.0934, 1.0969, 1.0928, 1.0965),
        (1.0965, 1.0980, 1.0958, 1.0973),
        (1.0973, 1.0975, 1.0963, 1.0965),
    ]
    zones = d.detect(make(rows))
    z = next(z for z in zones if z.direction == "bullish")
    assert (z.idx, z.end_idx) == (2, 3)
    assert (z.top, z.bottom) == (1.0917, 1.0896)


def test_tiny_zone_ignored():
    rows = [(1.10, 1.1030, 1.0990, 1.1000)] * 5 + [
        (1.1000, 1.1002, 1.0999, 1.1000),  # 5: 3-pip candle, average is ~40 pips
        (1.1000, 1.1001, 1.0960, 1.0965),
        (1.0965, 1.0990, 1.0950, 1.0960),
        (1.0960, 1.0975, 1.0955, 1.0970),
    ]
    zones = d.detect(make(rows))
    # Dec 10: a tiny C1 at a swing extreme grows to Otto's box (up to the swing high); otherwise dropped
    assert all(z.extreme and z.top == 1.1030 for z in zones if z.idx == 5)


def test_refined_covers_gap_candle_wick_and_range_covers_push():
    # Otto's 25 Nov GBPUSD demand: the big green gap candle wicks below C1, so the
    # refined bottom moves down to that wick; the range zone adds the push into it.
    rows = [
        (1.3080, 1.3085, 1.3050, 1.3082),
        (1.3082, 1.3088, 1.3055, 1.3086),
        (1.3086, 1.3089, 1.3080, 1.3084),  # 2: swing high 1.3089
        (1.3084, 1.3086, 1.3062, 1.3064),
        (1.3064, 1.3066, 1.3056, 1.3057),
        (1.3057, 1.3070, 1.3054, 1.3062),  # 5: C1
        (1.3062, 1.3101, 1.3046, 1.3098),  # 6: gap candle, lower wick 1.3046
        (1.3098, 1.3109, 1.3092, 1.3105),  # 7: C3 low 1.3092 > C1 high 1.3070
        (1.3105, 1.3110, 1.3095, 1.3100),
    ]
    zones = d.detect(make(rows))
    z = next(z for z in zones if z.direction == "bullish" and z.idx == 5)
    assert (z.bottom, z.top) == (1.3046, 1.3070)
    assert z.range_top == 1.3089  # back to the swing high the push started from


def test_refined_alerts_only():
    # Otto, Dec 7 review: range alerts not interesting -> only the refined zone alerts
    hits = d.alerts(make(BEAR))
    kinds = {k for z, k, _ in hits if z.idx == 7}
    assert kinds == {"refined"}


def test_scanner_sends_each_alert_once(tmp_path):
    import scanner
    sent = []
    state = {}
    df = make(BEAR)
    scanner.scan("EUR_USD", df, state, lambda text, png, *z: sent.append(text))
    first = len(sent)
    scanner.scan("EUR_USD", df, state, lambda text, png, *z: sent.append(text))
    assert first >= 1 and len(sent) == first


def test_run_kind_follows_new_york_closes():
    from datetime import datetime, timezone
    import scanner
    assert scanner.run_kind(datetime(2026, 12, 7, 22, 5, tzinfo=timezone.utc)) == "daily"  # 17:05 NY winter
    assert scanner.run_kind(datetime(2026, 7, 7, 21, 5, tzinfo=timezone.utc)) == "daily"   # 17:05 NY summer
    assert scanner.run_kind(datetime(2026, 12, 7, 2, 5, tzinfo=timezone.utc)) == "4h"      # 21:05 NY
    assert scanner.run_kind(datetime(2026, 12, 7, 1, 5, tzinfo=timezone.utc)) is None     # 20:05 NY


def test_no_runs_over_the_weekend():
    from datetime import datetime, timezone
    import scanner
    assert scanner.run_kind(datetime(2026, 12, 5, 22, 5, tzinfo=timezone.utc)) is None    # Sat 17:05 NY
    assert scanner.run_kind(datetime(2026, 12, 7, 2, 5, tzinfo=timezone.utc)) == "4h"      # Sun 21:05 NY
    assert scanner.run_kind(datetime(2026, 12, 4, 22, 5, tzinfo=timezone.utc)) == "daily"  # Fri 17:05 NY


def test_4h_candles_built_from_1h_on_new_york_closes():
    import scanner
    # Winter (EST, UTC-5): 4H opens at 17,21,01,05,09,13 NY = 22,02,06,10,14,18 UTC
    idx = pd.date_range("2026-12-01 22:00", periods=12, freq="1h", tz="UTC")
    h1 = pd.DataFrame({"open": range(12), "high": [x + 1 for x in range(12)],
                       "low": [x - 1 for x in range(12)], "close": [x + 0.5 for x in range(12)]},
                      index=idx).astype(float)
    now = pd.Timestamp("2026-12-02 09:30", tz="UTC")  # third 4H candle not finished yet
    out = scanner.to_4h(h1, now)
    assert [t.hour for t in out.index] == [17, 21]
    assert out.iloc[0].to_dict() == {"open": 0, "high": 4, "low": -1, "close": 3.5}
    # Summer (EDT, UTC-4): 17:00 NY = 21:00 UTC
    idx = pd.date_range("2026-07-01 21:00", periods=4, freq="1h", tz="UTC")
    out = scanner.to_4h(h1.iloc[:4].set_axis(idx), pd.Timestamp("2026-07-02 03:00", tz="UTC"))
    assert [t.hour for t in out.index] == [17]


def test_markets_file_groups_and_crypto_schedule():
    from datetime import datetime, timezone
    import scanner
    g = scanner.read_markets()
    assert g["fx"] == ["EUR_USD", "GBP_USD", "XAU_USD", "USD_CAD"] and "US500" in g["indices"] and "BTC_USD" in g["crypto"]
    assert scanner.GROUPS["side"][0] == scanner.GROUPS["crypto"][0] == "TELEGRAM_TOKEN_CRYPTO"   # Dec 11
    assert scanner.run_kind_crypto(datetime(2026, 12, 5, 0, 5, tzinfo=timezone.utc)) == "daily"  # Saturday too
    assert scanner.run_kind_crypto(datetime(2026, 12, 5, 8, 5, tzinfo=timezone.utc)) == "4h"
    assert scanner.run_kind_crypto(datetime(2026, 12, 5, 9, 5, tzinfo=timezone.utc)) is None


def test_crypto_candles_on_utc_and_weekends_kept():
    import scanner
    idx = pd.date_range("2026-12-05 00:00", periods=9, freq="1h", tz="UTC")  # Saturday
    h1 = pd.DataFrame({"open": 1.0, "high": 2.0, "low": 0.5, "close": 1.5}, index=idx)
    out = scanner.to_4h(h1, pd.Timestamp("2026-12-05 09:00", tz="UTC"), calendar="utc")
    assert [t.hour for t in out.index] == [0, 4]


def test_alert_text_is_short():
    import scanner
    assert scanner.caption("BTC_USD", None, "range", 0, 0) == "BTCUSD 4H POI spotted."


def test_tiny_zone_under_0_8_avg_candle_ignored():
    # Otto, Dec 7 review: "too minor" zones (under 0.8x the average 4H candle) are not alerts
    assert d.MIN_ZONE_RATIO == 0.8


def test_closest_list_sorted_by_distance():
    import scanner
    rows = [("EUR_USD", d.Zone(idx=1, time=None, direction="bearish", top=1.2, bottom=1.1, end_idx=1), 3.0),
            ("GBP_USD", d.Zone(idx=1, time=None, direction="bullish", top=1.3, bottom=1.2, end_idx=1), 0.0)]
    text = scanner.closest_text(rows)
    assert text.index("GBPUSD") < text.index("EURUSD") and "price inside" in text


def test_late_github_runs_still_handle_the_close():
    # GitHub started the 17:05 NY run at 17:58 and every scan was skipped (Dec 7).
    import scanner
    from datetime import datetime, timezone
    t, k = scanner.latest_close("ny", datetime(2026, 12, 7, 22, 58, tzinfo=timezone.utc))  # 17:58 NY
    assert (t.hour, k) == (22, "daily")
    t, k = scanner.latest_close("ny", datetime(2026, 12, 8, 4, 40, tzinfo=timezone.utc))   # 23:40 NY
    assert (t.hour, k) == (2, "4h")                                                       # 21:00 NY close
    assert scanner.latest_close("ny", datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc)) is None  # Saturday
    t, k = scanner.latest_close("utc", datetime(2026, 12, 5, 0, 55, tzinfo=timezone.utc))
    assert (t.hour, k) == (0, "daily")


def test_pair_groups_eur_then_usd():
    import scanner
    items = [("GBPUSD", 1), ("EURJPY", 2), ("AUDNZD", 3), ("EURUSD", 4), ("XAUUSD", 5)]
    assert scanner.pair_groups(items) == [("EUR", [("EURJPY", 2), ("EURUSD", 4)]),
                                          ("USD", [("GBPUSD", 1), ("XAUUSD", 5)]), ("Other", [("AUDNZD", 3)])]


def test_lq_in_front_of_supply_zone():
    # down move from a supply zone, small pullback high just under the zone, then lower
    highs = [10, 10.2, 10.4, 10.6, 10.5, 9.6, 9.0, 9.3, 9.8, 9.4, 8.9, 8.6, 8.4, 8.3]
    rows = [(h - 0.3, h, h - 0.6, h - 0.4) for h in highs]
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"],
                      index=pd.date_range("2026-12-01", periods=len(rows), freq="4h"))
    z = d.Zone(4, df.index[4], "bearish", 10.5, 9.9, end_idx=4)
    d.mark_lq_front(df, [z], d.liquidity_levels(df))
    assert z.lq and z.lq_price == 9.8
    assert "LQ" in z.confluences


# Otto's ground truth, Dec 9 NY close (screenshots): invalidation, extremes, 2 per side
def test_zone_dies_only_past_far_edge():
    rows = [(1.10, 1.1030, 1.0990, 1.1000)] * 3 + [
        (1.1000, 1.1040, 1.0995, 1.1035),  # 3: swing high
        (1.1035, 1.1038, 1.0990, 1.0992),  # 4: C1
        (1.0992, 1.0994, 1.0960, 1.0962),
        (1.0962, 1.0975, 1.0940, 1.0950),  # 6: C3 high 1.0975 < C1 low 1.0990
        (1.0950, 1.1030, 1.0945, 1.0990),  # 7: wicks deep into the zone: still alive
        (1.0990, 1.0995, 1.0950, 1.0955),
    ]
    z = next(z for z in d.detect(make(rows)) if z.direction == "bearish")
    assert z.extreme and z.top == 1.1040 and z.invalid_idx is None
    z2 = next(z for z in d.detect(make(rows + [(1.0955, 1.1041, 1.0950, 1.1000)])) if z.direction == "bearish")
    assert z2.invalid_idx == 9      # traded 1 pip past the top


# Otto's own 4H boxes on Dec 9 2026 NY close (his screenshots). Each daily correction adds rows here.
GROUND_TRUTH = {
    "EUR_USD": [("bearish", "2026-12-01")],
    "GBP_USD": [("bearish", "2026-11-27"), ("bearish", "2026-12-01"), ("bullish", "2026-12-04")],
    "XAU_USD": [("bearish", "2026-11-17"), ("bullish", "2026-12-01")],
    "US500": [("bearish", "2026-11-14"), ("bullish", "2026-11-25")],
    "US100": [("bearish", "2026-12-03"), ("bullish", "2026-11-25")],
    "US30": [("bearish", "2026-12-05"), ("bullish", "2026-11-25")],
    "USD_CAD": [("bearish", "2026-11-23")],   # Dec 10 (Otto): sweep supply at the 23 Nov swing high, missed before
}
KNOWN_MISSES = {("US500", "2026-11-14")}   # feed differs from Otto's broker
# Dec 11 (Otto): "only send unmitigated zones". These Dec 9 boxes had already been touched by then, so they drop out.
TOUCHED_BY_DEC9 = {("EUR_USD", "2026-12-01"), ("GBP_USD", "2026-11-27"), ("GBP_USD", "2026-12-01"), ("XAU_USD", "2026-11-17")}


def test_ground_truth_dec9():
    import scanner
    from pathlib import Path
    here = Path(__file__).parent / "tests_data" / "gt_2026-12-09"
    if not here.exists():   # the CSVs are gitignored: never let a missing folder stop the live scan
        import pytest
        pytest.skip("Dec 9 ground-truth candles not in the repo")
    found = 0
    for sym, boxes in GROUND_TRUTH.items():
        df = pd.read_csv(here / f"{sym}.csv", index_col=0, parse_dates=True)
        df.index = pd.to_datetime(df.index, utc=True).tz_convert("America/New_York")
        df = df[df.index < "2026-12-09 21:00-05:00"]
        picks = scanner.daily_pois(df)
        for dirn, day in boxes:
            hit = any(z.direction == dirn and abs((z.time.tz_localize(None).normalize() - pd.Timestamp(day)).days) <= 3
                      for z in picks)
            found += hit
            if (sym, day) in TOUCHED_BY_DEC9:
                assert not hit, f"{sym} {dirn} {day} was touched: should not be sent"
            elif (sym, day) not in KNOWN_MISSES:
                assert hit, f"{sym} {dirn} {day} not found"
    assert found >= 8


def test_side_feed_shows_the_same_zones_as_main():
    """Dec 30 (Otto): the Dec 10 sweep + chain only rule is gone; side and crypto get every confluence zone."""
    import scanner
    g = scanner.read_markets()
    assert "USD_CHF" in g["side"] and "CAD_CHF" in g["side"]
    assert not set(g["side"]) & set(g["fx"])          # main pairs never doubled up
    z = d.Zone(idx=0, time=pd.Timestamp("2026-12-10"), direction="bullish", top=1.0, bottom=0.9)
    z.sweep, z.chain, z.lq = False, False, True
    assert scanner.side_zone(z)


def test_daily_trend_marks_pro_and_counter():
    """Dec 11 (Otto): zones with the daily trend are 'pro' (green), against it 'counter' (grey)."""
    idx = pd.date_range("2026-09-01 17:00", periods=6 * 60, freq="4h", tz="America/New_York")
    import numpy as np
    base = np.concatenate([np.linspace(1.0, 1.2, 120), np.linspace(1.2, 1.1, 60), np.linspace(1.1, 1.35, 180)])
    wig = 0.004 * np.sin(np.arange(len(base)) / 3)
    c = base + wig
    df = pd.DataFrame({"open": np.r_[c[0], c[:-1]], "close": c}, index=idx)
    df["high"] = df[["open", "close"]].max(axis=1) + 0.002
    df["low"] = df[["open", "close"]].min(axis=1) - 0.002
    assert d.daily_trend(df) == "bullish"
    assert d.daily_trend(df.assign(open=2.5 - df["open"], close=2.5 - df["close"],
                                   high=2.5 - df["low"], low=2.5 - df["high"])) == "bearish"
    for z in d.detect(df):
        assert z.trend == ("pro" if z.direction == "bullish" else "counter")


def test_daily_internal_structure_matches_otto_eurusd():
    """Dec 11 (Otto's EURUSD daily): 'previous daily internal strong' = 25 Nov high ~1.0990,
    set when 1 Dec closed below the 23 Nov low. Wicks below that low did not move it."""
    from pathlib import Path
    f = Path(__file__).parent / "tests_data" / "gt_2026-12-09" / "EUR_USD.csv"
    if not f.exists():
        import pytest
        pytest.skip("ground-truth candles not in the repo")
    df = pd.read_csv(f, index_col=0)
    df.index = pd.to_datetime(df.index, utc=True).tz_convert("America/New_York")
    day = d.to_daily(df[["open", "high", "low", "close"]].astype(float))
    j, trend, level, k, _ = d.internal_structure(day)[-1]
    assert trend == "bearish" and abs(level - 1.0990) < 0.0010
    assert f"{day.index[k]:%Y-%m-%d}" == "2026-11-25" and f"{day.index[j]:%Y-%m-%d}" == "2026-12-01"
    assert d.daily_trend(df) == "bearish"


def test_daily_internal_xauusd_dec10():
    """Dec 11 (Otto's XAUUSD daily): internal strong = 9 Nov high ~4149 (a 1-candle blip on 17 Nov is
    not structure), daily swing strong ~4696 (25 Aug). EURUSD: internal strong moves to ~1.0900 on 10 Dec."""
    import scanner
    from pathlib import Path
    here = Path(__file__).parent / "tests_data" / "gt_2026-12-10"
    if not here.exists():
        import pytest
        pytest.skip("Dec 10 candles not in the repo")
    def days(sym):
        h1 = pd.read_csv(here / f"{sym}_1h.csv", index_col=0)
        h1.index = pd.to_datetime(h1.index, utc=True)
        return d.to_daily(scanner.to_4h(h1, now=pd.Timestamp("2026-12-11 03:00", tz="UTC"))[["open", "high", "low", "close"]])
    xau = days("XAU_USD")
    ev = d.internal_structure(xau)
    assert ev[-1][1] == "bearish" and abs(ev[-1][2] - 4149) < 5
    assert any(abs(e[2] - 4696) < 5 for e in ev)
    eur = d.internal_structure(days("EUR_USD"))
    assert eur[-1][1] == "bearish" and abs(eur[-1][2] - 1.0900) < 0.0010


def test_date_header():
    """Dec 11 (Otto): the briefing starts with the date."""
    import scanner, datetime as dt
    assert scanner.date_header(dt.date(2026, 12, 11)) == "POIs for 11th of December"
    assert scanner.date_header(dt.date(2026, 12, 1)) == "POIs for 1st of December"
    assert scanner.date_header(dt.date(2026, 12, 22)) == "POIs for 22nd of December"


def test_zone_that_did_its_job_is_dropped():
    """Dec 11 (Otto): EURUSD 1 Dec supply was mitigated on 9-10 Dec and price then broke the 4 Dec low:
    job done, no longer a zone of interest. The fresh 10 Dec supply stays."""
    import scanner
    from pathlib import Path
    f = Path(__file__).parent / "tests_data" / "gt_2026-12-10" / "EUR_USD_1h.csv"
    if not f.exists():
        import pytest
        pytest.skip("Dec 10 candles not in the repo")
    h1 = pd.read_csv(f, index_col=0)
    h1.index = pd.to_datetime(h1.index, utc=True)
    df = scanner.to_4h(h1, now=pd.Timestamp("2026-12-11 03:00", tz="UTC")).tail(500)
    days = {f"{z.time:%m-%d}" for z in scanner.daily_pois(df) if z.direction == "bearish"}
    assert "12-01" not in days and "12-10" in days


def test_hp_rank_orders_most_hp_first():
    """Dec 11 (Otto): screenshots go out from most HP to least HP."""
    import scanner
    def zone(conf, trend):
        z = d.Zone(idx=0, time=pd.Timestamp("2026-12-10"), direction="bearish", top=1.1, bottom=1.0)
        z.sweep, z.chain, z.lq, z.bos = ("sweep" in conf), ("chain" in conf), ("LQ" in conf), ("BOS" in conf)
        z.trend = trend
        return z
    a = scanner.hp_rank([zone({"BOS"}, "pro")])
    b = scanner.hp_rank([zone({"sweep", "chain", "LQ"}, "counter")])
    c = scanner.hp_rank([zone({"sweep", "chain", "LQ"}, "pro")])
    assert c > b > a


def test_audcad_dec10_perfect_example():
    """Dec 11 (Otto: "This is perfect"): AUDCAD 1 Dec supply, sweep + chain, reacting off the
    25 Nov zone, shown on the side feed."""
    import scanner
    from pathlib import Path
    f = Path(__file__).parent / "tests_data" / "gt_2026-12-10" / "AUD_CAD_4h.csv"
    if not f.exists():
        import pytest
        pytest.skip("Dec 10 candles not in the repo")
    df = pd.read_csv(f, index_col=0)
    df.index = pd.to_datetime(df.index, utc=True).tz_convert("America/New_York")
    hits = [z for z in scanner.daily_pois(df) if f"{z.time:%m-%d}" == "12-01" and z.direction == "bearish"]
    assert hits and scanner.side_zone(hits[0])


def test_cadchf_dec10_sweep_chain_demand():
    """Dec 14 (Otto, missed zone worth 2.79R): CADCHF 10 Dec demand swept the 3 Dec pullback low
    (0.59606) and chained off the 3 Dec demand. Must be a side-feed zone at Thursday's NY close."""
    import scanner
    from pathlib import Path
    f = Path(__file__).parent / "tests_data" / "gt_2026-12-14" / "CAD_CHF_4h.csv"
    if not f.exists():
        import pytest
        pytest.skip("Dec 14 candles not in the repo")
    df = pd.read_csv(f, index_col=0)
    df.index = pd.to_datetime(df.index, utc=True).tz_convert("America/New_York")
    df = df[df.index <= pd.Timestamp("2026-12-10 17:00", tz="America/New_York")]
    z = [z for z in scanner.daily_pois(df) if z.direction == "bullish" and f"{z.time:%m-%d}" in ("12-09", "12-10")]
    assert z and z[0].sweep and z[0].chain and scanner.side_zone(z[0])
    assert abs(z[0].bottom - 0.5955) < 0.0003


def test_brief_day_midnight_new_york_never_early():
    """Dec 23 (Otto): notifications at midnight NY; too early and he ignores them."""
    from datetime import datetime, timezone
    import scanner
    u = lambda *a: datetime(*a, tzinfo=timezone.utc)
    assert scanner.brief_day("ny", u(2026, 12, 23, 4, 5)) is None             # 23:05 NY winter: too early
    assert scanner.brief_day("ny", u(2026, 12, 23, 5, 5)) == "2026-12-23"     # 00:05 NY winter
    assert scanner.brief_day("ny", u(2026, 7, 7, 4, 5)) == "2026-07-07"       # 00:05 NY summer
    assert scanner.brief_day("ny", u(2026, 7, 7, 3, 5)) is None               # 23:05 NY summer
    assert scanner.brief_day("ny", u(2026, 12, 23, 9, 5)) == "2026-12-23"     # late backup run, 04:05 NY
    assert scanner.brief_day("ny", u(2026, 12, 23, 12, 5)) is None            # 07:05 NY: window over
    assert scanner.brief_day("ny", u(2026, 12, 26, 5, 5)) is None             # Saturday: FX shut
    assert scanner.brief_day("utc", u(2026, 12, 26, 5, 5)) == "2026-12-26"    # crypto every day
    assert scanner.brief_day("ny", u(2026, 12, 28, 5, 5)) == "2026-12-28"     # Monday


def test_large_zone_is_refined_to_the_candle_at_its_extreme():
    """Dec 26 (Otto, EURJPY/ETH): a zone far taller than an average 4H candle is cut down to the cleaner
    zone inside it (the extreme candle), keeping the invalidation; the big box stays as the range."""
    idx = pd.date_range("2026-12-01", periods=40, freq="4h", tz="America/New_York")
    o = [1.0] * 40
    df = pd.DataFrame({"open": o, "high": [1.001] * 40, "low": [0.999] * 40, "close": o}, index=idx)
    z = d.Zone(idx=20, time=idx[20], direction="bearish", top=1.010, bottom=1.000)
    z.end_idx, z.range_top, z.range_bottom, z.extreme_idx = 20, 1.010, 1.000, 19
    df.iloc[19, df.columns.get_loc("high")] = 1.010
    df.iloc[19, df.columns.get_loc("low")] = 1.0068
    d.refine_large(df, [z])
    assert z.refined and not z.large
    assert z.top == 1.010 and abs(z.bottom - 1.0068) < 1e-9
    assert z.range_bottom == 1.000


def test_large_zone_with_no_clean_inner_zone_is_marked_large():
    idx = pd.date_range("2026-12-01", periods=40, freq="4h", tz="America/New_York")
    o = [1.0] * 40
    df = pd.DataFrame({"open": o, "high": [1.001] * 40, "low": [0.999] * 40, "close": o}, index=idx)
    z = d.Zone(idx=20, time=idx[20], direction="bearish", top=1.010, bottom=1.000)
    z.end_idx = 20
    df.iloc[20, df.columns.get_loc("high")] = 1.010
    df.iloc[20, df.columns.get_loc("low")] = 1.000
    d.refine_large(df, [z])
    assert z.large and not z.refined and z.bottom == 1.000


def test_learns_otto_takes_pro_trend_lq_zones():
    """Dec 26: the model learns from Otto's Take/Skip calls and ranks new zones like he would."""
    import learn, random
    random.seed(1)
    rev = []
    for i in range(90):
        pro, lq = random.random() < .5, random.random() < .5
        take = (pro and lq) or (pro and random.random() < .3)
        rev.append({"review": "Take" if take else "Skip", "kind": "pro trend" if pro else "counter trend",
                    "tags": ["sweep"] + (["lq"] if lq else []), "dist": 2, "height": 1.2, "group": "fx"})
    m = learn.Model(rev)
    assert m.active and m.quiet and m.agree > 0.7
    good = m.prob({"kind": "pro trend", "tags": ["sweep", "lq"], "dist": 2, "height": 1.2, "group": "fx"})
    bad = m.prob({"kind": "counter trend", "tags": ["sweep"], "dist": 2, "height": 1.2, "group": "fx"})
    assert good > 0.7 and bad < 0.15
    assert m.low_odds([{"fit": bad}]) and not m.low_odds([{"fit": bad}, {"fit": good}])


def test_learning_stays_off_with_few_calls():
    import learn
    m = learn.Model([{"review": "Take", "kind": "pro trend", "tags": []}] * 10)
    assert not m.active and m.prob({"kind": "pro trend"}) is None and not m.low_odds([{"fit": None}])


def test_one_zone_per_leg_extreme():
    """Dec 29 (Otto, LINKUSD): two supplies listed where there is only one. Gaps in the same leg that
    extend to the same swing extreme must come out as a single zone."""
    import glob
    from pathlib import Path
    import pytest
    files = glob.glob(str(Path(__file__).parent / "tests_data/gt_2026-12-22/*.csv"))
    if not files:
        pytest.skip("test candles not in the repo")
    for f in files:
        df = pd.read_csv(f, index_col=0)
        df.index = pd.to_datetime(df.index, utc=True)
        zs = d.detect(df)
        for i, a in enumerate(zs):
            for b in zs[i + 1:]:
                same = a.direction == b.direction and a.extreme_idx == b.extreme_idx
                assert not (same and min(a.top, b.top) > max(a.bottom, b.bottom)), f"{f}: duplicate zone {a.idx}/{b.idx}"


def test_track_follows_a_called_zone():
    """Dec 30: zones Otto calls are followed like a trade: entry at the near edge, stop at the far edge."""
    import track
    idx = pd.date_range("2026-12-28", periods=40, freq="4h", tz="America/New_York")
    df = pd.DataFrame({"open": 1.0, "high": 1.001, "low": 0.999, "close": 1.0}, index=idx)
    r = {"dir": "bearish", "lo": 1.004, "hi": 1.006, "sent": "2026-12-28T05:00:00Z"}
    assert track.follow(df, r)["status"] == "Waiting"
    df.iloc[5, df.columns.get_loc("high")] = 1.0045
    df.iloc[8, df.columns.get_loc("low")] = 0.998
    df.iloc[12, df.columns.get_loc("high")] = 1.0065
    out = track.follow(df, r)
    assert out["status"] == "Stopped" and out["max_r"] == 3.0 and isinstance(out["max_r"], float)


def test_pullback_chain_shows_only_newer_zone():
    """Dec 31 (Otto, USDCAD): a new demand gap whose C1 trades back into the zone just below chains off it."""
    rows = [
        (1.1000, 1.1005, 1.0990, 1.1000),
        (1.1000, 1.1004, 1.0985, 1.0990),  # 1: C1 of the first gap
        (1.0990, 1.1040, 1.0988, 1.1035),  # 2: push
        (1.1035, 1.1045, 1.1010, 1.1040),  # 3: C3 low > C1 high
        (1.1040, 1.1042, 1.1001, 1.1005),  # 4: pulls back into the first zone = C1 of the second gap
        (1.1005, 1.1070, 1.1004, 1.1065),  # 5: push
        (1.1065, 1.1080, 1.1050, 1.1075),  # 6: C3 low > C1 high
        (1.1075, 1.1085, 1.1060, 1.1080),
    ]
    zones = [z for z in d.detect(make(rows)) if z.direction == "bullish"]
    assert [z.idx for z in zones] == [4]
    assert zones[0].chain and zones[0].bottom == 1.1004   # C2 wick low
