import math

import numpy as np
import pandas as pd

import walls as w


def frame(weeks=6, start="2026-11-01 17:00", seed=1, px=1.17):
    """FX-hours 4H candles (Sun 17:00 to Fri 17:00 New York) with a random walk."""
    idx = pd.date_range(start, periods=weeks * 7 * 6, freq="4h", tz="America/New_York")
    wd, hr = idx.dayofweek, idx.hour
    idx = idx[~((wd == 5) | ((wd == 4) & (hr >= 17)) | ((wd == 6) & (hr < 17)))]
    r = np.random.default_rng(seed).normal(0, 0.0012, len(idx))
    close = px * np.exp(np.cumsum(r))
    open_ = np.r_[px, close[:-1]]
    return pd.DataFrame({"open": open_, "high": np.maximum(open_, close) * 1.0005,
                         "low": np.minimum(open_, close) * 0.9995, "close": close}, index=idx)


def test_anchor_is_sunday_open():
    df = frame()
    t0, anchor = w.week_anchor(df)
    assert t0.weekday() == 6 and t0.hour == 17
    assert anchor == df.loc[t0, "open"]
    assert t0 <= df.index[-1] < t0 + pd.Timedelta(days=7)


def test_rv_move_matches_weekly_std():
    df = frame()
    wl = w.weekly_walls("EUR_USD", df, iv=None)
    assert wl.source == "RV"
    std = np.log(df["close"]).diff().dropna().tail(w.RV_CANDLES).std()
    assert math.isclose(wl.move, wl.anchor * std * math.sqrt(30), rel_tol=1e-9)


def test_iv_uses_trading_days():
    df = frame()
    wl = w.weekly_walls("XAU_USD", df, iv=0.20)
    assert wl.source == "IV"
    assert math.isclose(wl.move, wl.anchor * 0.20 * math.sqrt(5 / 252))


def test_eurusd_worked_example():
    # 1.0850 at 7.5% IV: one trading day ~51 pips (not 42.6 with /365)
    assert round(1.0850 * 0.075 * math.sqrt(1 / 252) * 1e4, 1) == 51.3


def test_zone_tag_uses_near_edge():
    df = frame()
    wl = w.weekly_walls("EUR_USD", df, iv=None)
    lo, hi = wl.level(1.7), wl.level(2.0)
    assert "beyond 90% wall" in w.zone_tag(wl, "bearish", lo, hi)    # supply fills at its bottom
    lo, hi = wl.level(-1.4), wl.level(-1.2)
    assert "between 1σ and 90% wall" in w.zone_tag(wl, "bullish", lo, hi)  # demand fills at its top
    assert "inside 1σ" in w.zone_tag(wl, "bullish", wl.level(-0.5), wl.level(-0.2))
